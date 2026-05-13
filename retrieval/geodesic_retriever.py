"""
Geodesic-guided path retrieval on the Poincaré ball.

Given an entity pair (e1, e2), navigates the KG by following the
hyperbolic geodesic between their embeddings. Each step picks the
neighbor that best aligns with the geodesic direction while staying
close in hyperbolic distance.

This replaces the PPR + brute-force enumeration approach with a
geometry-driven beam search that produces semantically coherent
paths (specific → abstract → specific).

v2: batch scoring + relaxed constraints for better coverage.
"""

import torch
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hyperbolic.poincare_ops import (
    batch_geodesic_direction_score,
    poincare_distance,
    get_ball,
)


class GeodesicPathRetriever:
    """Retrieves KG paths by navigating along hyperbolic geodesics."""

    def __init__(self, graph, hyp_node_emb,
                 alpha=0.5, beta=1.0, curvature=1.0, device="cuda"):
        """
        Args:
            graph: HetionetGraph
            hyp_node_emb: dict node_id → numpy array (Poincaré ball embeddings)
            alpha: balance between direction alignment and distance in scoring
            beta: distance decay rate in scoring
            curvature: Poincaré ball curvature
            device: torch device
        """
        self.graph = graph
        self.hyp_node = hyp_node_emb
        self.alpha = alpha
        self.beta = beta
        self.c = curvature
        self.device = device

        # Pre-load all embeddings to GPU
        self.embedded_nodes = set(hyp_node_emb.keys())
        self._emb_cache = {}
        for nid, emb in hyp_node_emb.items():
            self._emb_cache[nid] = torch.tensor(
                emb, dtype=torch.float32, device=device
            )

        # Pre-build neighbor lists for faster access
        self._neighbor_cache = {}
        for nid in self.embedded_nodes:
            neighbors = [
                n for n in graph.G.neighbors(nid)
                if n in self.embedded_nodes
            ]
            self._neighbor_cache[nid] = neighbors

        print(f"GeodesicPathRetriever ready: {len(self.embedded_nodes)} nodes, "
              f"alpha={alpha}, beta={beta}, c={curvature}, device={device}")

    def _get_emb(self, node_id):
        """Get cached embedding tensor for a node."""
        return self._emb_cache.get(node_id)

    def _score_neighbors_batch(self, v_curr_id, v_target_id, visited):
        """Score all KG neighbors of v_curr in a single batched GPU call.

        Returns:
            list of (neighbor_id, score) sorted by score descending
        """
        v_curr = self._get_emb(v_curr_id)
        v_target = self._get_emb(v_target_id)
        if v_curr is None or v_target is None:
            return []

        # Collect unvisited embedded neighbors
        neighbor_ids = [
            n for n in self._neighbor_cache.get(v_curr_id, [])
            if n not in visited
        ]
        if not neighbor_ids:
            return []

        # Stack embeddings → single GPU tensor
        neighbor_embs = torch.stack([self._emb_cache[n] for n in neighbor_ids])

        # Batch score
        with torch.no_grad():
            scores = batch_geodesic_direction_score(
                v_curr, v_target, neighbor_embs,
                c=self.c, alpha=self.alpha, beta=self.beta,
            )

        # Sort by score descending
        sorted_idx = scores.argsort(descending=True)
        return [(neighbor_ids[i], scores[i].item()) for i in sorted_idx.tolist()]

    def _beam_search(self, e1_id, e2_id, beam_width=20, max_hops=5,
                     min_cos_threshold=-0.5):
        """Beam search along geodesic from e1 to e2.

        Args:
            e1_id: start node ID
            e2_id: end node ID
            beam_width: number of paths to maintain at each step
            max_hops: maximum path length
            min_cos_threshold: fallback threshold (relaxed from -0.3)

        Returns:
            list of (path, total_score) where path is list of node IDs
        """
        # Each beam: (path_so_far, visited_set, cumulative_score)
        active_beams = [([e1_id], {e1_id}, 0.0)]
        completed_paths = []

        for hop in range(max_hops):
            next_beams = []

            for path, visited, cum_score in active_beams:
                v_curr_id = path[-1]

                # Already reached target
                if v_curr_id == e2_id:
                    completed_paths.append((path, cum_score))
                    continue

                # Batch score all neighbors
                scored = self._score_neighbors_batch(v_curr_id, e2_id, visited)
                if not scored:
                    continue

                # Check if target is a direct neighbor
                for nid, sc in scored:
                    if nid == e2_id:
                        completed_paths.append((path + [e2_id], cum_score + sc))
                        break

                # Fallback: if top score is very low, use pure distance
                if scored[0][1] < min_cos_threshold:
                    v_curr = self._get_emb(v_curr_id)
                    n_ids = [nid for nid, _ in scored[:beam_width * 2]]
                    n_embs = torch.stack([self._emb_cache[n] for n in n_ids])
                    v_exp = v_curr.unsqueeze(0).expand(len(n_ids), -1)
                    with torch.no_grad():
                        dists = get_ball(self.c).dist(v_exp, n_embs)
                    scored = [(n_ids[i], -dists[i].item()) for i in range(len(n_ids))]
                    scored.sort(key=lambda x: x[1], reverse=True)

                # Expand top candidates
                for nid, sc in scored[:beam_width]:
                    next_beams.append((path + [nid], visited | {nid}, cum_score + sc))

            if not next_beams:
                break

            # Prune to beam_width best beams
            next_beams.sort(key=lambda x: x[2], reverse=True)
            active_beams = next_beams[:beam_width]

        # Sort completed paths by score
        completed_paths.sort(key=lambda x: x[1], reverse=True)
        return completed_paths

    def _format_metapath(self, path, rank, score):
        """Format a path as a Path-to-Causality metapath dict."""
        stops = " - ".join(
            self.graph.id_to_name.get(n, n) for n in path
        )

        reltypes_list = []
        for j in range(len(path) - 1):
            edge_data = self.graph.G.get_edge_data(path[j], path[j + 1])
            if edge_data:
                reltypes_list.append(edge_data.get("metaedge", "UNK"))
            else:
                reltypes_list.append("UNK")
        reltypes = " - ".join(reltypes_list)

        nodelabels = " - ".join(
            self.graph.id_to_type.get(n, "Unknown") for n in path
        )

        return {
            "pathid": rank,
            "rel_score": float(score),
            "prob_score": float(score),
            "relevant": "1" if rank < 3 else "0",
            "stops": stops,
            "reltypes": reltypes,
            "nodelabels": nodelabels,
        }

    def retrieve_subgraphs(self, e1_id, e2_id, beam_width=20,
                           max_hops=5, top_k_paths=10):
        """Retrieve top-k metapaths for an entity pair via geodesic navigation.

        Args:
            e1_id: Hetionet node ID for entity 1
            e2_id: Hetionet node ID for entity 2
            beam_width: beam search width
            max_hops: maximum path length
            top_k_paths: number of paths to return

        Returns:
            list of metapath dicts in Path-to-Causality format
        """
        if e1_id not in self.embedded_nodes or e2_id not in self.embedded_nodes:
            return []

        # Run beam search
        completed = self._beam_search(
            e1_id, e2_id,
            beam_width=beam_width,
            max_hops=max_hops,
        )

        if not completed:
            return []

        # Deduplicate paths (same node sequence)
        seen = set()
        unique_paths = []
        for path, score in completed:
            key = tuple(path)
            if key not in seen:
                seen.add(key)
                unique_paths.append((path, score))

        # Take top-k
        unique_paths = unique_paths[:top_k_paths]

        # Format output
        metapaths = []
        for rank, (path, score) in enumerate(unique_paths):
            metapaths.append(self._format_metapath(path, rank, score))

        return metapaths
