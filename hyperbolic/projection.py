"""
Step 3: Hyperbolic Projection Module.

Projects Euclidean embeddings (4096-dim) into the Poincaré ball (32-dim)
with learned hierarchical depth, following HyperbolicRAG's architecture:

    z_E → hierarchy_MLP → u_v → depth_predictor → d_v ∈ [0,1]
    z_E + u_v → gated_fusion → z*
    z* → radial_alignment(||z*|| = α + β·d_v) → exp_map → z_H

The radial alignment is the key: it forces the model to explicitly control
each node's distance from the origin based on predicted depth.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import geoopt

from .poincare_ops import exp_map_zero, poincare_distance


class HyperbolicProjection(nn.Module):
    """Projects Euclidean embeddings into the Poincaré ball with learned depth."""

    def __init__(self, input_dim=4096, hidden_dim=256, output_dim=32,
                 curvature=1.0, alpha=0.1, beta=0.8):
        super().__init__()
        self.c = curvature
        self.output_dim = output_dim
        self.alpha = alpha  # min radius (general nodes)
        self.beta = beta    # radius range (alpha + beta should be < 1)

        # 1. Hierarchy feature extractor: z_E → u_v
        self.hierarchy_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 2. Depth predictor: u_v → d_v ∈ [0, 1]
        #    Single predictor (type info is in the embedding itself)
        self.depth_predictor = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        # 3. Gated fusion: combine z_E with hierarchy features u_v
        self.fusion_proj = nn.Sequential(
            nn.Linear(input_dim + hidden_dim, input_dim),
            nn.GELU(),
        )
        self.gate = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.Sigmoid(),
        )

        # 4. Final projection to output_dim
        self.output_proj = nn.Linear(input_dim, output_dim)

    def forward(self, z_E):
        """
        Args:
            z_E: Euclidean embeddings, shape (batch, input_dim)
        Returns:
            z_H: Poincaré ball embeddings, shape (batch, output_dim)
            d_v: predicted depth scores, shape (batch, 1)
        """
        # 1. Extract hierarchy features
        u_v = self.hierarchy_mlp(z_E)

        # 2. Predict depth
        d_v = self.depth_predictor(u_v)  # (batch, 1)

        # 3. Gated fusion of original embedding + hierarchy features
        z_cat = torch.cat([z_E, u_v], dim=-1)
        z_tilde = self.fusion_proj(z_cat)
        m = self.gate(z_tilde)
        z_star = m * z_E + (1 - m) * z_tilde

        # 4. Project to output dimension
        z_out = self.output_proj(z_star)

        # 5. Radial depth alignment: ||z_out|| = alpha + beta * d_v
        #    This is the KEY step that creates hierarchical differentiation
        target_norm = self.alpha + self.beta * d_v  # (batch, 1), range [alpha, alpha+beta]
        current_norm = z_out.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        z_aligned = z_out * (target_norm / current_norm)

        # 6. Exponential map to Poincaré ball
        z_H = exp_map_zero(z_aligned, self.c)

        return z_H, d_v

    def get_depth(self, z_H):
        """Compute depth (distance from origin) for points already in the Poincaré ball."""
        ball = geoopt.PoincareBall(c=self.c)
        origin = torch.zeros_like(z_H)
        return ball.dist(origin, z_H)


# Edge types in Hetionet that represent containment-like relationships
# (one-to-many, abstract-to-specific)
CONTAINMENT_EDGES = {
    "DaG",   # Disease associates Gene
    "GpBP",  # Gene participates in Biological Process
    "GpPW",  # Gene in Pathway
    "GpMF",  # Gene has Molecular Function
    "GpCC",  # Gene in Cellular Component
    "AeG",   # Anatomy expresses Gene
    "PCiC",  # Pharmacologic Class includes Compound
    "DpS",   # Disease presents Symptom
    "DlA",   # Disease localizes Anatomy
}

# For containment edges, which side is the "container" (general, should be near origin)?
# In Hetionet edge format: source → metaedge → target
# Container is the node type that encompasses many specific nodes.
CONTAINER_NODE_TYPES = {
    "Disease", "Biological Process", "Pathway", "Molecular Function",
    "Cellular Component", "Anatomy", "Pharmacologic Class",
}
CONTENT_NODE_TYPES = {
    "Gene", "Compound", "Side Effect", "Symptom",
}


class ContrastiveLoss(nn.Module):
    """Edge-type-weighted contrastive loss + depth ordering loss + node↔edge alignment."""

    def __init__(self, margin=1.0, depth_margin=0.1,
                 containment_weight=2.0, other_weight=1.0,
                 depth_weight=1.0, edge_align_weight=1.0):
        super().__init__()
        self.margin = margin
        self.depth_margin = depth_margin
        self.containment_weight = containment_weight
        self.other_weight = other_weight
        self.depth_weight = depth_weight
        self.edge_align_weight = edge_align_weight

    def forward(self, z_pos_u, z_pos_v, z_neg_v,
                d_u, d_v,
                is_containment, container_is_u,
                z_edge=None, z_neg_edge=None, d_edge=None,
                c=1.0):
        """
        Args:
            z_pos_u, z_pos_v, z_neg_v: node hyperbolic embeddings (batch, dim)
            d_u, d_v: node depth predictions (batch, 1)
            is_containment: bool tensor (batch,)
            container_is_u: bool tensor (batch,)
            z_edge: edge (fact) hyperbolic embedding for this (u,v) pair (batch, dim)
            z_neg_edge: negative edge embedding (batch, dim)
            d_edge: edge depth prediction (batch, 1)
            c: curvature
        """
        # --- 1. Node-node contrastive loss ---
        d_pos = poincare_distance(z_pos_u, z_pos_v, c)
        d_neg = poincare_distance(z_pos_u, z_neg_v, c)

        raw_loss = F.relu(d_pos - d_neg + self.margin)

        weights = torch.where(
            is_containment,
            torch.tensor(self.containment_weight, device=raw_loss.device),
            torch.tensor(self.other_weight, device=raw_loss.device),
        )
        contrastive_loss = (weights * raw_loss).mean()

        # --- 2. Depth ordering loss ---
        d_u_sq = d_u.squeeze(-1)
        d_v_sq = d_v.squeeze(-1)

        depth_diff = torch.where(
            container_is_u,
            d_u_sq - d_v_sq,
            d_v_sq - d_u_sq,
        )
        depth_order_loss_raw = F.relu(depth_diff + self.depth_margin)
        depth_order_loss = (depth_order_loss_raw * is_containment.float()).sum() / (is_containment.sum().clamp(min=1))

        # --- 3. Node↔Edge alignment loss (like HyperbolicRAG's passage↔fact) ---
        # Edge should be close to BOTH its endpoint nodes, far from random edges
        edge_align_loss = torch.tensor(0.0, device=z_pos_u.device)
        if z_edge is not None and z_neg_edge is not None:
            # Edge ↔ source node: edge close to u, far from neg_edge
            d_edge_u = poincare_distance(z_pos_u, z_edge, c)
            d_neg_edge_u = poincare_distance(z_pos_u, z_neg_edge, c)
            loss_u = F.relu(d_edge_u - d_neg_edge_u + self.margin)

            # Edge ↔ target node: edge close to v, far from neg_edge
            d_edge_v = poincare_distance(z_pos_v, z_edge, c)
            d_neg_edge_v = poincare_distance(z_pos_v, z_neg_edge, c)
            loss_v = F.relu(d_edge_v - d_neg_edge_v + self.margin)

            edge_align_loss = (loss_u + loss_v).mean()

        # --- Total ---
        total_loss = (contrastive_loss
                      + self.depth_weight * depth_order_loss
                      + self.edge_align_weight * edge_align_loss)

        loss_dict = {
            "contrastive": contrastive_loss.item(),
            "depth_order": depth_order_loss.item(),
            "edge_align": edge_align_loss.item(),
            "total": total_loss.item(),
        }
        return total_loss, loss_dict