"""
Step 2: Encode Hetionet nodes and edges into dense Euclidean vectors.

Uses a pretrained sentence transformer to encode:
- Nodes: "{NodeType}: {NodeName}" → 768-dim vector
- Edges: "{SourceName} {relation} {TargetName}" → 768-dim vector
"""

import pickle
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.hetionet_graph import HetionetGraph, METAEDGE_TO_TEXT


def collect_relevant_nodes(graph: HetionetGraph, dataset_dir: str, k_hop: int = 1) -> set:
    """Collect nodes relevant to the downstream task datasets.

    Includes:
    1. All nodes appearing in metapaths across task datasets
    2. Their k-hop neighbors in the KG

    Args:
        graph: Loaded HetionetGraph
        dataset_dir: Path to path-to-causality/datasets/
        k_hop: Number of hops to expand neighborhood
    """
    relevant_nodes = set()
    dataset_path = Path(dataset_dir)

    # Collect nodes from all task datasets
    for task in ["ade", "comagc", "gene"]:
        for split in ["train_full.jsonl", "test_truth.jsonl", "test_sim.jsonl"]:
            filepath = dataset_path / task / split
            if not filepath.exists():
                continue

            with open(filepath, "r") as f:
                for line in f:
                    instance = json.loads(line)

                    # Resolve entity pair
                    for entity_key in ["e1", "e2"]:
                        nid = graph.resolve_name(instance[entity_key])
                        if nid:
                            relevant_nodes.add(nid)

                    # Resolve metapath nodes
                    for mp in instance.get("metapaths", []):
                        node_ids = graph.resolve_metapath(mp["stops"])
                        if node_ids:
                            relevant_nodes.update(node_ids)

    print(f"Found {len(relevant_nodes)} nodes from task datasets")

    # Expand with k-hop neighbors
    if k_hop > 0:
        expanded = set(relevant_nodes)
        frontier = set(relevant_nodes)
        for hop in range(k_hop):
            next_frontier = set()
            for node in frontier:
                for neighbor in graph.G.neighbors(node):
                    if neighbor not in expanded:
                        next_frontier.add(neighbor)
                        expanded.add(neighbor)
            frontier = next_frontier
            print(f"  Hop {hop + 1}: expanded to {len(expanded)} nodes "
                  f"(+{len(next_frontier)})")
        relevant_nodes = expanded

    print(f"Total relevant nodes: {len(relevant_nodes)}")
    return relevant_nodes


def encode_nodes(
    graph: HetionetGraph,
    relevant_nodes: set,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 256,
    device: str = None,
) -> dict:
    """Encode node names into dense vectors.

    Args:
        graph: Loaded HetionetGraph
        relevant_nodes: Set of node IDs to encode
        model_name: Sentence transformer model name
        batch_size: Encoding batch size
        device: Device for encoding

    Returns:
        dict: node_id → np.ndarray embedding
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading encoder: {model_name} (device={device})")
    encoder = SentenceTransformer(model_name, device=device)

    # Prepare texts
    node_ids = sorted(relevant_nodes)
    texts = []
    for nid in node_ids:
        kind = graph.id_to_type.get(nid, "Unknown")
        name = graph.id_to_name.get(nid, "Unknown")
        texts.append(f"{kind}: {name}")

    print(f"Encoding {len(texts)} nodes...")
    embeddings = encoder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    node_embeddings = {}
    for nid, emb in zip(node_ids, embeddings):
        node_embeddings[nid] = emb

    print(f"Node embeddings: {len(node_embeddings)} vectors, "
          f"dim={embeddings.shape[1]}")
    return node_embeddings


def encode_edges(
    graph: HetionetGraph,
    relevant_nodes: set,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 256,
    device: str = None,
) -> dict:
    """Encode edges (facts) into dense vectors.

    Only encodes edges where BOTH endpoints are in relevant_nodes.

    Args:
        graph: Loaded HetionetGraph
        relevant_nodes: Set of relevant node IDs
        model_name: Sentence transformer model name

    Returns:
        dict: (src_id, tgt_id) → np.ndarray embedding
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading encoder: {model_name} (device={device})")
    encoder = SentenceTransformer(model_name, device=device)

    # Collect relevant edges
    edge_keys = []
    texts = []
    for src, tgt, data in graph.G.edges(data=True):
        if src in relevant_nodes and tgt in relevant_nodes:
            metaedge = data.get("metaedge", "relates to")
            rel_text = METAEDGE_TO_TEXT.get(metaedge, "relates to")
            src_name = graph.id_to_name.get(src, src)
            tgt_name = graph.id_to_name.get(tgt, tgt)

            edge_keys.append((src, tgt))
            texts.append(f"{src_name} {rel_text} {tgt_name}")

    print(f"Encoding {len(texts)} edges...")
    embeddings = encoder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    edge_embeddings = {}
    for key, emb in zip(edge_keys, embeddings):
        edge_embeddings[key] = emb

    print(f"Edge embeddings: {len(edge_embeddings)} vectors, "
          f"dim={embeddings.shape[1]}")
    return edge_embeddings


def save_embeddings(node_emb: dict, edge_emb: dict, output_dir: str):
    """Save embeddings to disk."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    node_path = output_path / "node_embeddings.pkl"
    edge_path = output_path / "edge_embeddings.pkl"

    with open(node_path, "wb") as f:
        pickle.dump(node_emb, f)
    print(f"Saved node embeddings to {node_path}")

    with open(edge_path, "wb") as f:
        pickle.dump(edge_emb, f)
    print(f"Saved edge embeddings to {edge_path}")


def load_embeddings(output_dir: str) -> tuple[dict, dict]:
    """Load cached embeddings from disk."""
    output_path = Path(output_dir)
    with open(output_path / "node_embeddings.pkl", "rb") as f:
        node_emb = pickle.load(f)
    with open(output_path / "edge_embeddings.pkl", "rb") as f:
        edge_emb = pickle.load(f)
    return node_emb, edge_emb


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Encode Hetionet nodes and edges")
    parser.add_argument("--hetionet_dir", type=str,
                        default="/home/yz0392@unt.ad.unt.edu/EMNLP_RCL/hetionet_data")
    parser.add_argument("--dataset_dir", type=str,
                        default="/home/yz0392@unt.ad.unt.edu/EMNLP_RCL/path-to-causality/datasets")
    parser.add_argument("--output_dir", type=str,
                        default="/home/yz0392@unt.ad.unt.edu/EMNLP_RCL/Hyperbolic_GraphRAG/embeddings/cached")
    parser.add_argument("--model_name", type=str, default="all-MiniLM-L6-v2",
                        help="Sentence transformer model (default: all-MiniLM-L6-v2)")
    parser.add_argument("--k_hop", type=int, default=1,
                        help="Number of hops for neighborhood expansion")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--skip_edges", action="store_true",
                        help="Skip edge encoding (faster, edges encoded on-demand later)")
    args = parser.parse_args()

    # Step 1: Load KG
    print("=" * 60)
    print("Step 1: Loading Hetionet KG")
    print("=" * 60)
    graph = HetionetGraph(args.hetionet_dir).load()

    # Collect relevant nodes
    print("\n" + "=" * 60)
    print("Step 2a: Collecting relevant nodes from task datasets")
    print("=" * 60)
    relevant_nodes = collect_relevant_nodes(graph, args.dataset_dir, k_hop=args.k_hop)

    # Encode nodes
    print("\n" + "=" * 60)
    print("Step 2b: Encoding nodes")
    print("=" * 60)
    node_emb = encode_nodes(graph, relevant_nodes, model_name=args.model_name,
                            batch_size=args.batch_size)

    # Encode edges (optional)
    edge_emb = {}
    if not args.skip_edges:
        print("\n" + "=" * 60)
        print("Step 2c: Encoding edges")
        print("=" * 60)
        edge_emb = encode_edges(graph, relevant_nodes, model_name=args.model_name,
                                batch_size=args.batch_size)

    # Save
    print("\n" + "=" * 60)
    print("Saving embeddings")
    print("=" * 60)
    save_embeddings(node_emb, edge_emb, args.output_dir)

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    sample_key = next(iter(node_emb))
    print(f"  Node embeddings: {len(node_emb)} vectors, dim={node_emb[sample_key].shape[0]}")
    if edge_emb:
        sample_key_e = next(iter(edge_emb))
        print(f"  Edge embeddings: {len(edge_emb)} vectors, dim={edge_emb[sample_key_e].shape[0]}")
    print(f"  Model: {args.model_name}")
    print(f"  K-hop expansion: {args.k_hop}")

    # Show embedding stats by node type
    print("\n  Embeddings per node type:")
    type_counts = defaultdict(int)
    for nid in node_emb:
        type_counts[graph.id_to_type.get(nid, "Unknown")] += 1
    for kind, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"    {kind:25s} {count:>6d}")
