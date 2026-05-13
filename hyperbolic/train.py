"""
Train the hyperbolic projection on Hetionet.

Trains an MLP to project Euclidean embeddings (Qwen3, 4096-dim) into
a Poincaré ball (32-dim) using edge-type-weighted contrastive learning.

After training, visualizes the learned hierarchy to verify quality.
"""

import sys
import pickle
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm
import wandb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.hetionet_graph import HetionetGraph
from hyperbolic.projection import (
    HyperbolicProjection, ContrastiveLoss,
    CONTAINMENT_EDGES, CONTAINER_NODE_TYPES, CONTENT_NODE_TYPES,
)
from hyperbolic.poincare_ops import poincare_distance


class EdgeData:
    """Pre-loads all data to GPU for fast batch sampling.

    Holds both node embeddings and edge (fact) embeddings.
    """

    def __init__(self, graph, node_embeddings, edge_embeddings=None, device="cuda"):
        embedded_nodes = set(node_embeddings.keys())

        # Pre-convert node embeddings to a single tensor on GPU
        self.node_ids = sorted(embedded_nodes)
        self.id_to_idx = {nid: i for i, nid in enumerate(self.node_ids)}
        self.node_emb_tensor = torch.tensor(
            np.stack([node_embeddings[nid] for nid in self.node_ids]),
            dtype=torch.float32,
        ).to(device)

        # Collect edges + metadata
        edge_u, edge_v, is_cont, cont_is_u = [], [], [], []
        edge_emb_list = []  # Euclidean embedding per edge
        has_edge_emb = edge_embeddings is not None

        for u, v, data in graph.G.edges(data=True):
            if u not in embedded_nodes or v not in embedded_nodes:
                continue

            # If we have edge embeddings, only include edges that have one
            if has_edge_emb and (u, v) not in edge_embeddings and (v, u) not in edge_embeddings:
                continue

            edge_u.append(self.id_to_idx[u])
            edge_v.append(self.id_to_idx[v])

            metaedge = data["metaedge"]
            is_containment = metaedge in CONTAINMENT_EDGES
            is_cont.append(is_containment)

            u_type = graph.id_to_type.get(u, "")
            v_type = graph.id_to_type.get(v, "")
            if is_containment and u_type in CONTAINER_NODE_TYPES:
                cont_is_u.append(True)
            elif is_containment and v_type in CONTAINER_NODE_TYPES:
                cont_is_u.append(False)
            else:
                cont_is_u.append(True)

            if has_edge_emb:
                emb = edge_embeddings.get((u, v))
                if emb is None:
                    emb = edge_embeddings.get((v, u))
                edge_emb_list.append(emb)

        self.edge_u = torch.tensor(edge_u, dtype=torch.long, device=device)
        self.edge_v = torch.tensor(edge_v, dtype=torch.long, device=device)
        self.is_containment = torch.tensor(is_cont, dtype=torch.bool, device=device)
        self.container_is_u = torch.tensor(cont_is_u, dtype=torch.bool, device=device)
        self.num_edges = len(edge_u)
        self.num_nodes = len(self.node_ids)
        self.device = device

        # Edge embedding tensor (same dim as node embeddings)
        self.has_edge_emb = has_edge_emb
        if has_edge_emb and edge_emb_list:
            self.edge_emb_tensor = torch.tensor(
                np.stack(edge_emb_list), dtype=torch.float32
            ).to(device)
            print(f"  Edge embeddings loaded: {self.edge_emb_tensor.shape}")
        else:
            self.edge_emb_tensor = None

        n_cont = self.is_containment.sum().item()
        print(f"EdgeData: {self.num_edges} edges, {self.num_nodes} nodes, "
              f"{n_cont} containment edges ({n_cont/self.num_edges:.1%}), on {device}")

    def sample_batch(self, batch_size):
        """Sample a random batch with node + edge embeddings."""
        idx = torch.randint(0, self.num_edges, (batch_size,), device=self.device)

        u_idx = self.edge_u[idx]
        v_idx = self.edge_v[idx]
        is_cont = self.is_containment[idx]
        cont_is_u = self.container_is_u[idx]

        # Node embeddings
        emb_u = self.node_emb_tensor[u_idx]
        emb_v = self.node_emb_tensor[v_idx]

        # Negative node
        neg_node_idx = torch.randint(0, self.num_nodes, (batch_size,), device=self.device)
        emb_neg_node = self.node_emb_tensor[neg_node_idx]

        # Edge embeddings (if available)
        emb_edge = None
        emb_neg_edge = None
        if self.edge_emb_tensor is not None:
            emb_edge = self.edge_emb_tensor[idx]
            # Negative edge: random edge embedding
            neg_edge_idx = torch.randint(0, self.num_edges, (batch_size,), device=self.device)
            emb_neg_edge = self.edge_emb_tensor[neg_edge_idx]

        return emb_u, emb_v, emb_neg_node, is_cont, cont_is_u, emb_edge, emb_neg_edge

    def num_batches(self, batch_size):
        return self.num_edges // batch_size


def train(
    graph,
    node_embeddings,
    output_dir,
    edge_embeddings=None,
    input_dim=4096,
    hidden_dim=256,
    output_dim=32,
    curvature=1.0,
    margin=1.0,
    containment_weight=2.0,
    lr=1e-3,
    epochs=20,
    batch_size=1024,
    device="cuda",
):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Init wandb
    wandb.init(
        project="hypercausal",
        name=f"projection_d{output_dim}_c{curvature}_cw{containment_weight}",
        config={
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "output_dim": output_dim,
            "curvature": curvature,
            "margin": margin,
            "containment_weight": containment_weight,
            "lr": lr,
            "epochs": epochs,
            "batch_size": batch_size,
        },
    )

    # Data (all on GPU)
    data = EdgeData(graph, node_embeddings, edge_embeddings=edge_embeddings, device=device)
    steps_per_epoch = data.num_batches(batch_size)

    # Model
    model = HyperbolicProjection(input_dim, hidden_dim, output_dim, curvature).to(device)
    criterion = ContrastiveLoss(margin=margin, containment_weight=containment_weight)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Training loop
    print(f"\nTraining: {epochs} epochs, batch_size={batch_size}, "
          f"dim={input_dim}→{output_dim}, curvature={curvature}")
    print(f"Containment edges weight: {containment_weight}, other: 1.0")
    print(f"Containment edge types: {CONTAINMENT_EDGES}\n")

    best_loss = float('inf')
    global_step = 0
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        n_batches = 0

        pbar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch+1}/{epochs}")
        for step in pbar:
            emb_u, emb_v, emb_neg, is_cont, cont_is_u, emb_edge, emb_neg_edge = data.sample_batch(batch_size)

            # Forward: project nodes to Poincaré ball
            z_u, d_u = model(emb_u)
            z_v, d_v = model(emb_v)
            z_neg, d_neg = model(emb_neg)

            # Forward: project edges to Poincaré ball (same model)
            z_edge, d_edge, z_neg_edge = None, None, None
            if emb_edge is not None:
                z_edge, d_edge = model(emb_edge)
                z_neg_edge, _ = model(emb_neg_edge)

            # Loss
            loss, loss_dict = criterion(
                z_u, z_v, z_neg,
                d_u, d_v,
                is_cont, cont_is_u,
                z_edge=z_edge, z_neg_edge=z_neg_edge, d_edge=d_edge,
                c=curvature,
            )

            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1
            global_step += 1
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                contr=f"{loss_dict['contrastive']:.3f}",
                depth=f"{loss_dict['depth_order']:.3f}",
                edge=f"{loss_dict['edge_align']:.3f}",
            )

            # Log batch loss
            log_dict = {
                "train/total_loss": loss.item(),
                "train/contrastive_loss": loss_dict["contrastive"],
                "train/depth_order_loss": loss_dict["depth_order"],
                "train/edge_align_loss": loss_dict["edge_align"],
                "train/pos_dist": poincare_distance(z_u, z_v, curvature).mean().item(),
                "train/neg_dist": poincare_distance(z_u, z_neg, curvature).mean().item(),
                "train/avg_norm": z_u.norm(dim=-1).mean().item(),
                "train/avg_depth_pred": d_u.mean().item(),
                "train/depth_std": d_u.std().item(),
            }
            if z_edge is not None:
                log_dict["train/edge_node_dist"] = poincare_distance(z_u, z_edge, curvature).mean().item()
            wandb.log(log_dict, step=global_step)

        scheduler.step()
        avg_loss = total_loss / n_batches

        wandb.log({
            "epoch/loss": avg_loss,
            "epoch/lr": scheduler.get_last_lr()[0],
            "epoch": epoch + 1,
        }, step=global_step)

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), output_path / "best_model.pt")

        print(f"  Epoch {epoch+1}: avg_loss={avg_loss:.4f}, "
              f"lr={scheduler.get_last_lr()[0]:.6f}")

    # Load best model
    model.load_state_dict(torch.load(output_path / "best_model.pt", weights_only=True))
    print(f"\nBest loss: {best_loss:.4f}")

    # Generate hyperbolic embeddings for all nodes
    print("\nGenerating hyperbolic embeddings for all nodes...")
    model.eval()
    hyp_node_embeddings = {}
    node_ids = list(node_embeddings.keys())

    with torch.no_grad():
        for i in tqdm(range(0, len(node_ids), batch_size), desc="Node embeddings"):
            batch_ids = node_ids[i:i+batch_size]
            batch_emb = torch.tensor(
                np.stack([node_embeddings[nid] for nid in batch_ids]),
                dtype=torch.float32
            ).to(device)
            z_H, d_v = model(batch_emb)
            z_H = z_H.cpu().numpy()
            for nid, emb in zip(batch_ids, z_H):
                hyp_node_embeddings[nid] = emb

    # Generate hyperbolic embeddings for all edges
    hyp_edge_embeddings = {}
    if edge_embeddings is not None:
        print("Generating hyperbolic embeddings for edges...")
        edge_keys = list(edge_embeddings.keys())
        with torch.no_grad():
            for i in tqdm(range(0, len(edge_keys), batch_size), desc="Edge embeddings"):
                batch_keys = edge_keys[i:i+batch_size]
                batch_emb = torch.tensor(
                    np.stack([edge_embeddings[k] for k in batch_keys]),
                    dtype=torch.float32
                ).to(device)
                z_H, d_v = model(batch_emb)
                z_H = z_H.cpu().numpy()
                for key, emb in zip(batch_keys, z_H):
                    hyp_edge_embeddings[key] = emb

    # Save
    with open(output_path / "hyperbolic_node_embeddings.pkl", "wb") as f:
        pickle.dump(hyp_node_embeddings, f)
    print(f"Saved {len(hyp_node_embeddings)} node hyperbolic embeddings")

    if hyp_edge_embeddings:
        with open(output_path / "hyperbolic_edge_embeddings.pkl", "wb") as f:
            pickle.dump(hyp_edge_embeddings, f)
        print(f"Saved {len(hyp_edge_embeddings)} edge hyperbolic embeddings")

    # Also save with old name for backward compatibility
    with open(output_path / "hyperbolic_embeddings.pkl", "wb") as f:
        pickle.dump(hyp_node_embeddings, f)

    torch.save(model.state_dict(), output_path / "final_model.pt")

    return model, hyp_node_embeddings, hyp_edge_embeddings


def analyze_hierarchy(hyp_embeddings, graph):
    """Analyze whether the learned embeddings have meaningful hierarchy."""

    print("\n" + "=" * 60)
    print("HIERARCHY ANALYSIS")
    print("=" * 60)

    # Compute depth (norm) per node type
    type_depths = defaultdict(list)
    type_norms = defaultdict(list)
    for nid, emb in hyp_embeddings.items():
        kind = graph.id_to_type.get(nid, "Unknown")
        norm = np.linalg.norm(emb)
        type_norms[kind].append(norm)
        # depth in Poincaré ball ≈ 2 * atanh(norm) for c=1
        depth = 2.0 * np.arctanh(min(norm, 0.999))
        type_depths[kind].append(depth)

    print("\nAverage depth (distance from origin) by node type:")
    print("  (Lower = more general/near origin, Higher = more specific/near boundary)")
    print(f"  {'Type':25s} {'Avg Depth':>10s} {'Avg Norm':>10s} {'Count':>8s}")
    print("  " + "-" * 55)

    sorted_types = sorted(type_depths.items(), key=lambda x: np.mean(x[1]))
    for kind, depths in sorted_types:
        avg_depth = np.mean(depths)
        avg_norm = np.mean(type_norms[kind])
        count = len(depths)
        print(f"  {kind:25s} {avg_depth:10.4f} {avg_norm:10.4f} {count:8d}")

    # Check if containment hierarchy is present
    print("\n\nHierarchy quality checks:")

    general_types = {"Disease", "Biological Process", "Pathway",
                     "Molecular Function", "Cellular Component",
                     "Anatomy", "Pharmacologic Class"}
    specific_types = {"Gene", "Compound", "Side Effect", "Symptom"}

    # Iterate over edges (not nodes) to avoid double-counting
    container_correct = 0
    container_total = 0
    seen_edges = set()

    for u, v, data in graph.G.edges(data=True):
        if u not in hyp_embeddings or v not in hyp_embeddings:
            continue
        if data.get("metaedge") not in CONTAINMENT_EDGES:
            continue
        edge_key = (min(u, v), max(u, v))
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)

        u_kind = graph.id_to_type.get(u, "")
        v_kind = graph.id_to_type.get(v, "")

        # Determine which is general and which is specific
        if u_kind in general_types and v_kind in specific_types:
            general_node, specific_node = u, v
        elif v_kind in general_types and u_kind in specific_types:
            general_node, specific_node = v, u
        else:
            continue  # both same category, skip

        container_total += 1
        general_norm = np.linalg.norm(hyp_embeddings[general_node])
        specific_norm = np.linalg.norm(hyp_embeddings[specific_node])
        if general_norm < specific_norm:
            container_correct += 1

    if container_total > 0:
        ratio = container_correct / container_total
        print(f"  Containment hierarchy preserved: {container_correct}/{container_total} "
              f"({ratio:.1%})")
        if ratio > 0.6:
            print("  ✓ Hierarchy looks meaningful (>60% correct ordering)")
        elif ratio > 0.5:
            print("  ~ Hierarchy is weak (50-60% correct ordering)")
        else:
            print("  ✗ Hierarchy is not meaningful (<50% correct ordering)")
    else:
        print("  No containment edges found for analysis")

    # Distance statistics
    print("\n\nDistance statistics (sampled):")
    sample_size = min(5000, len(hyp_embeddings))
    sample_ids = random.sample(list(hyp_embeddings.keys()), sample_size)

    connected_dists = []
    random_dists = []
    for nid in sample_ids[:1000]:
        emb = torch.tensor(hyp_embeddings[nid])
        # Connected neighbors
        for neighbor in list(graph.G.neighbors(nid))[:5]:
            if neighbor in hyp_embeddings:
                n_emb = torch.tensor(hyp_embeddings[neighbor])
                d = poincare_distance(emb.unsqueeze(0), n_emb.unsqueeze(0)).item()
                connected_dists.append(d)
        # Random nodes
        for _ in range(5):
            rand_id = random.choice(sample_ids)
            if rand_id != nid:
                r_emb = torch.tensor(hyp_embeddings[rand_id])
                d = poincare_distance(emb.unsqueeze(0), r_emb.unsqueeze(0)).item()
                random_dists.append(d)

    if connected_dists and random_dists:
        print(f"  Connected node pairs: avg dist = {np.mean(connected_dists):.4f} "
              f"(std={np.std(connected_dists):.4f})")
        print(f"  Random node pairs:    avg dist = {np.mean(random_dists):.4f} "
              f"(std={np.std(random_dists):.4f})")
        if np.mean(connected_dists) < np.mean(random_dists):
            print("  ✓ Connected nodes are closer than random (embedding preserves graph structure)")
        else:
            print("  ✗ Connected nodes NOT closer than random (embedding failed)")


def visualize_2d(hyp_embeddings, graph, output_path):
    """Project to 2D and save Poincaré disk visualization."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from sklearn.decomposition import PCA
    except ImportError:
        print("matplotlib/sklearn not available, skipping visualization")
        return

    # Collect embeddings and types
    ids = list(hyp_embeddings.keys())
    embs = np.stack([hyp_embeddings[nid] for nid in ids])
    types = [graph.id_to_type.get(nid, "Unknown") for nid in ids]

    # PCA to 2D
    pca = PCA(n_components=2)
    embs_2d = pca.fit_transform(embs)

    # Normalize to fit in unit disk (preserve relative structure)
    max_norm = np.max(np.linalg.norm(embs_2d, axis=1))
    embs_2d = embs_2d / (max_norm + 1e-8) * 0.95

    # Color map for node types
    unique_types = sorted(set(types))
    cmap = plt.colormaps['tab20']
    type_to_color = {t: cmap(i) for i, t in enumerate(unique_types)}

    # Plot
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))

    # Draw unit circle
    theta = np.linspace(0, 2 * np.pi, 100)
    ax.plot(np.cos(theta), np.sin(theta), 'k-', linewidth=1)

    # Plot each type
    for node_type in unique_types:
        mask = [t == node_type for t in types]
        pts = embs_2d[mask]
        if len(pts) > 2000:
            # Subsample for readability
            idx = np.random.choice(len(pts), 2000, replace=False)
            pts = pts[idx]
        ax.scatter(pts[:, 0], pts[:, 1], s=3, alpha=0.3,
                  color=type_to_color[node_type], label=f"{node_type} ({sum(mask)})")

    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect('equal')
    ax.legend(loc='upper left', fontsize=8, markerscale=5)
    ax.set_title("Poincaré Ball Embeddings (PCA to 2D)\n"
                 "Center = General, Boundary = Specific")
    ax.grid(True, alpha=0.3)

    save_path = Path(output_path) / "poincare_visualization.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved visualization to {save_path}")

    # Also plot depth histogram by type
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    type_norms = defaultdict(list)
    for nid, emb in hyp_embeddings.items():
        kind = graph.id_to_type.get(nid, "Unknown")
        type_norms[kind].append(np.linalg.norm(emb))

    sorted_types = sorted(type_norms.items(), key=lambda x: np.mean(x[1]))
    positions = range(len(sorted_types))
    means = [np.mean(v) for _, v in sorted_types]
    stds = [np.std(v) for _, v in sorted_types]
    labels = [f"{k}\n(n={len(v)})" for k, v in sorted_types]

    ax.barh(positions, means, xerr=stds, height=0.6, color='steelblue', alpha=0.7)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Average Norm (→ boundary = more specific)")
    ax.set_title("Node Type Depth Distribution in Poincaré Ball")
    ax.axvline(x=np.mean(means), color='red', linestyle='--', alpha=0.5, label='Overall mean')
    ax.legend()

    save_path = Path(output_path) / "depth_distribution.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved depth distribution to {save_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--hetionet_dir", type=str,
                        default="/home/yz0392@unt.ad.unt.edu/EMNLP_RCL/hetionet_data")
    parser.add_argument("--embeddings_dir", type=str,
                        default="/home/yz0392@unt.ad.unt.edu/EMNLP_RCL/Hyperbolic_GraphRAG/embeddings/cached")
    parser.add_argument("--output_dir", type=str,
                        default="/home/yz0392@unt.ad.unt.edu/EMNLP_RCL/Hyperbolic_GraphRAG/hyperbolic/trained")
    parser.add_argument("--output_dim", type=int, default=32)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--curvature", type=float, default=1.0)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--containment_weight", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    # Reproducibility
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # Load KG
    print("Loading Hetionet...")
    graph = HetionetGraph(args.hetionet_dir).load()

    # Load Euclidean embeddings
    print("Loading Euclidean node embeddings...")
    with open(Path(args.embeddings_dir) / "node_embeddings.pkl", "rb") as f:
        node_embeddings = pickle.load(f)
    print(f"Loaded {len(node_embeddings)} node embeddings, "
          f"dim={next(iter(node_embeddings.values())).shape[0]}")

    edge_embeddings = None
    edge_emb_path = Path(args.embeddings_dir) / "edge_embeddings.pkl"
    if edge_emb_path.exists():
        print("Loading Euclidean edge embeddings...")
        with open(edge_emb_path, "rb") as f:
            edge_embeddings = pickle.load(f)
        if len(edge_embeddings) > 0:
            print(f"Loaded {len(edge_embeddings)} edge embeddings")
        else:
            edge_embeddings = None
            print("Edge embeddings file is empty, skipping")

    input_dim = next(iter(node_embeddings.values())).shape[0]

    # Train
    model, hyp_node_emb, hyp_edge_emb = train(
        graph=graph,
        node_embeddings=node_embeddings,
        edge_embeddings=edge_embeddings,
        output_dir=args.output_dir,
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        curvature=args.curvature,
        margin=args.margin,
        containment_weight=args.containment_weight,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
    )

    # Analyze hierarchy
    analyze_hierarchy(hyp_node_emb, graph)

    # Visualize
    try:
        visualize_2d(hyp_node_emb, graph, args.output_dir)
        # Log images to wandb
        vis_path = Path(args.output_dir) / "poincare_visualization.png"
        depth_path = Path(args.output_dir) / "depth_distribution.png"
        if vis_path.exists():
            wandb.log({"viz/poincare_disk": wandb.Image(str(vis_path))})
        if depth_path.exists():
            wandb.log({"viz/depth_distribution": wandb.Image(str(depth_path))})
    except Exception as e:
        print(f"Visualization failed: {e}")

    wandb.finish()