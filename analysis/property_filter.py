"""
Bootstrap-based property filtering for Wikidata expansion.

Idea:
  - Each metapath in the JSONL has a relevance score (rel_score) and
    a binary 'relevant' label, both produced by SRE in the original paper.
  - For each Wikidata property p, we measure how useful paths containing p
    are for causal discovery.
  - We use bootstrap resampling to keep only properties whose utility
    is stable across resamples (i.e., not artifacts of a few samples).

Usage:
    python analysis/property_filter.py [data_dir] [output_path]
"""

import json
import random
from pathlib import Path
from collections import defaultdict

import numpy as np


def load_paths(data_dir: Path):
    """Load all (qid, properties_in_path, rel_score, relevant) tuples."""
    samples = []  # one entry per sample (qid)
    paths = []   # one entry per path

    for fname in ["train_full.jsonl", "test_truth.jsonl"]:
        fpath = data_dir / fname
        if not fpath.exists():
            continue
        with open(fpath) as f:
            for line in f:
                d = json.loads(line)
                qid = d["qid"]
                samples.append(qid)
                for mp in d.get("metapaths", []):
                    rel_ids = [r.strip() for r in mp["reltypes_id"].split(" - ")]
                    rel_score = float(mp.get("rel_score", 0))
                    relevant = int(mp.get("relevant", 0))
                    paths.append({
                        "qid": qid,
                        "props": [p for p in rel_ids if p],
                        "rel_score": rel_score,
                        "relevant": relevant,
                    })
    return samples, paths


def compute_utility(paths, prop_count_min=5):
    """Compute utility metrics per property over a (sub)set of paths.

    Returns dict: prop -> {n, mean_score, relevant_rate}
    """
    bucket = defaultdict(lambda: {"scores": [], "relevants": []})
    for p in paths:
        for prop in set(p["props"]):  # dedup props within a path
            bucket[prop]["scores"].append(p["rel_score"])
            bucket[prop]["relevants"].append(p["relevant"])

    util = {}
    for prop, b in bucket.items():
        n = len(b["scores"])
        if n < prop_count_min:
            continue
        util[prop] = {
            "n": n,
            "mean_score": float(np.mean(b["scores"])),
            "relevant_rate": float(np.mean(b["relevants"])),
        }
    return util


def bootstrap_filter(paths, samples, B=200, score_threshold=0.0,
                     relevant_threshold=0.5, seed=42):
    """Run bootstrap resampling and compute stability per property.

    Args:
        paths: List of path dicts (output of load_paths).
        samples: List of qids (used as resampling unit).
        B: Number of bootstrap iterations.
        score_threshold: Threshold on mean_score to call a property "useful".
        relevant_threshold: Threshold on relevant_rate.
        seed: RNG seed.

    Returns:
        dict: prop -> {
            'n': total path count,
            'mean_score': overall mean rel_score,
            'relevant_rate': overall relevant rate,
            'stab_score': fraction of bootstraps where mean_score > threshold,
            'stab_relevant': fraction where relevant_rate > threshold,
        }
    """
    rng = random.Random(seed)

    # Index paths by qid for fast resampling
    paths_by_qid = defaultdict(list)
    for p in paths:
        paths_by_qid[p["qid"]].append(p)

    # Overall utility (single pass)
    overall = compute_utility(paths)

    # Bootstrap counters
    score_hits = defaultdict(int)
    relevant_hits = defaultdict(int)

    for b in range(B):
        # Resample qids with replacement
        sampled_qids = [rng.choice(samples) for _ in range(len(samples))]
        sampled_paths = []
        for qid in sampled_qids:
            sampled_paths.extend(paths_by_qid.get(qid, []))

        util_b = compute_utility(sampled_paths, prop_count_min=3)
        for prop, m in util_b.items():
            if m["mean_score"] > score_threshold:
                score_hits[prop] += 1
            if m["relevant_rate"] > relevant_threshold:
                relevant_hits[prop] += 1

    result = {}
    for prop, m in overall.items():
        result[prop] = {
            **m,
            "stab_score": score_hits[prop] / B,
            "stab_relevant": relevant_hits[prop] / B,
        }
    return result


def main(data_dir: str, output_path: str, B: int = 200):
    data_dir = Path(data_dir)
    samples, paths = load_paths(data_dir)
    print(f"Loaded {len(samples)} samples, {len(paths)} paths")

    print(f"Running {B} bootstrap iterations...")
    stats = bootstrap_filter(paths, samples, B=B)

    # Sort by stab_score descending, then by mean_score
    ranked = sorted(stats.items(),
                    key=lambda x: (-x[1]["stab_score"], -x[1]["mean_score"]))

    # Optional: load property labels from the seed graph if available
    prop_labels = {}
    label_pkl = data_dir / "wikidata_graph.pkl"
    if label_pkl.exists():
        try:
            from data.wikidata_graph import WikidataGraph
            g = WikidataGraph.load_cached(str(label_pkl))
            prop_labels = g.prop_to_text
        except Exception as e:
            print(f"(Could not load property labels: {e})")

    # Print top properties
    print(f"\n{'Rank':4s} {'PID':8s} {'N':>4s} {'AvgScore':>9s} "
          f"{'RelRate':>7s} {'StabSc':>6s} {'StabRel':>7s} | Property")
    print("-" * 90)
    for i, (prop, m) in enumerate(ranked[:50]):
        label = prop_labels.get(prop, "")
        print(f"{i+1:4d} {prop:8s} {m['n']:>4d} {m['mean_score']:>9.3f} "
              f"{m['relevant_rate']:>7.3f} {m['stab_score']:>6.3f} "
              f"{m['stab_relevant']:>7.3f} | {label}")

    # Save full ranked list to JSON
    output = {
        "config": {"B": B},
        "n_samples": len(samples),
        "n_paths": len(paths),
        "ranking": [
            {"prop": p, "label": prop_labels.get(p, ""), **m}
            for p, m in ranked
        ],
    }
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved full ranking to {output_path}")


if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "../wiki_data"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "../wiki_data/property_ranking.json"
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    main(data_dir, output_path, B)
