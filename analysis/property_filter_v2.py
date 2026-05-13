"""
Property filtering v2: differential analysis using ground_truth labels.

Idea:
  For each property p, compare its occurrence rate in causal (gt=1) vs
  non-causal (gt=0) samples. Properties that are TRULY causally
  meaningful should appear more often in gt=1 paths.

  delta(p) = P(p in path | gt=1) - P(p in path | gt=0)

  Bootstrap is used to assess the stability/significance of delta.
"""

import json
import random
from pathlib import Path
from collections import defaultdict

import numpy as np


def load_paths(data_dir: Path):
    """Load samples + paths along with ground_truth label."""
    samples = []  # [(qid, ground_truth)]
    paths = []   # [{qid, gt, props, ...}]

    for fname in ["train_full.jsonl", "test_truth.jsonl"]:
        fpath = data_dir / fname
        if not fpath.exists():
            continue
        with open(fpath) as f:
            for line in f:
                d = json.loads(line)
                qid = d["qid"]
                gt = int(d["ground_truth"])
                samples.append((qid, gt))
                for mp in d.get("metapaths", []):
                    rel_ids = [r.strip() for r in mp["reltypes_id"].split(" - ")]
                    paths.append({
                        "qid": qid,
                        "gt": gt,
                        "props": [p for p in rel_ids if p],
                    })
    return samples, paths


def compute_differential(paths, prop_count_min=5):
    """For each property compute occurrence rate in gt=1 vs gt=0 paths.

    Returns dict: prop -> {n, n_pos, n_neg, rate_pos, rate_neg, delta}
    """
    n_pos_paths = sum(1 for p in paths if p["gt"] == 1)
    n_neg_paths = sum(1 for p in paths if p["gt"] == 0)

    occurrence = defaultdict(lambda: {"pos": 0, "neg": 0})
    for p in paths:
        for prop in set(p["props"]):
            if p["gt"] == 1:
                occurrence[prop]["pos"] += 1
            else:
                occurrence[prop]["neg"] += 1

    out = {}
    for prop, c in occurrence.items():
        n = c["pos"] + c["neg"]
        if n < prop_count_min:
            continue
        rate_pos = c["pos"] / n_pos_paths if n_pos_paths > 0 else 0
        rate_neg = c["neg"] / n_neg_paths if n_neg_paths > 0 else 0
        out[prop] = {
            "n": n,
            "n_pos": c["pos"],
            "n_neg": c["neg"],
            "rate_pos": rate_pos,
            "rate_neg": rate_neg,
            "delta": rate_pos - rate_neg,
        }
    return out


def bootstrap_differential(paths, samples, B=200, seed=42, prop_count_min=5):
    """Bootstrap resample samples and compute delta stability."""
    rng = random.Random(seed)
    paths_by_qid = defaultdict(list)
    for p in paths:
        paths_by_qid[p["qid"]].append(p)

    overall = compute_differential(paths, prop_count_min=prop_count_min)

    deltas_per_prop = defaultdict(list)
    for b in range(B):
        sampled = [rng.choice(samples) for _ in range(len(samples))]
        sampled_paths = []
        for qid, _ in sampled:
            sampled_paths.extend(paths_by_qid.get(qid, []))
        diff_b = compute_differential(sampled_paths, prop_count_min=3)
        for prop, m in diff_b.items():
            deltas_per_prop[prop].append(m["delta"])

    result = {}
    for prop, m in overall.items():
        deltas = deltas_per_prop[prop]
        if not deltas:
            continue
        deltas = np.array(deltas)
        result[prop] = {
            **m,
            "delta_mean": float(np.mean(deltas)),
            "delta_std": float(np.std(deltas)),
            "ci_low": float(np.percentile(deltas, 2.5)),
            "ci_high": float(np.percentile(deltas, 97.5)),
            "frac_positive": float((deltas > 0).mean()),  # P(delta > 0 across resamples)
        }
    return result


def main(data_dir: str, output_path: str, B: int = 200):
    data_dir = Path(data_dir)
    samples, paths = load_paths(data_dir)
    n_pos_samples = sum(1 for _, gt in samples if gt == 1)
    n_neg_samples = len(samples) - n_pos_samples
    n_pos_paths = sum(1 for p in paths if p["gt"] == 1)
    n_neg_paths = len(paths) - n_pos_paths
    print(f"Samples: {len(samples)} (gt=1: {n_pos_samples}, gt=0: {n_neg_samples})")
    print(f"Paths:   {len(paths)} (gt=1: {n_pos_paths}, gt=0: {n_neg_paths})")

    print(f"Running {B} bootstrap iterations...")
    stats = bootstrap_differential(paths, samples, B=B)

    # Try to load property labels
    prop_labels = {}
    label_pkl = data_dir / "wikidata_graph.pkl"
    if label_pkl.exists():
        try:
            import sys
            sys.path.insert(0, str(Path(__file__).parent.parent))
            from data.wikidata_graph import WikidataGraph
            g = WikidataGraph.load_cached(str(label_pkl))
            prop_labels = g.prop_to_text
        except Exception as e:
            print(f"(Could not load property labels: {e})")

    # Sort by delta_mean (most positive = most causal-indicative)
    ranked = sorted(stats.items(), key=lambda x: -x[1]["delta_mean"])

    print(f"\n--- Top 25 (most causal-indicative: gt=1 >> gt=0) ---")
    print(f"{'Rank':4s} {'PID':8s} {'N':>4s} {'+':>3s} {'-':>3s} "
          f"{'rate+':>6s} {'rate-':>6s} {'delta':>7s} "
          f"{'CI(2.5)':>8s} {'CI(97.5)':>8s} {'P(>0)':>6s} | Property")
    print("-" * 110)
    for i, (prop, m) in enumerate(ranked[:25]):
        label = prop_labels.get(prop, "")
        print(f"{i+1:4d} {prop:8s} {m['n']:>4d} {m['n_pos']:>3d} {m['n_neg']:>3d} "
              f"{m['rate_pos']:>6.3f} {m['rate_neg']:>6.3f} {m['delta_mean']:>7.3f} "
              f"{m['ci_low']:>8.3f} {m['ci_high']:>8.3f} {m['frac_positive']:>6.3f} "
              f"| {label}")

    print(f"\n--- Bottom 25 (most non-causal-indicative: gt=0 >> gt=1) ---")
    for i, (prop, m) in enumerate(ranked[-25:]):
        label = prop_labels.get(prop, "")
        print(f"{len(ranked)-24+i:4d} {prop:8s} {m['n']:>4d} {m['n_pos']:>3d} {m['n_neg']:>3d} "
              f"{m['rate_pos']:>6.3f} {m['rate_neg']:>6.3f} {m['delta_mean']:>7.3f} "
              f"{m['ci_low']:>8.3f} {m['ci_high']:>8.3f} {m['frac_positive']:>6.3f} "
              f"| {label}")

    # Distribution summary
    deltas = [m["delta_mean"] for m in stats.values()]
    print(f"\n--- Delta distribution summary (n={len(deltas)} properties) ---")
    print(f"  Min:   {min(deltas):.3f}")
    print(f"  Q25:   {np.percentile(deltas, 25):.3f}")
    print(f"  Median:{np.median(deltas):.3f}")
    print(f"  Mean:  {np.mean(deltas):.3f}")
    print(f"  Q75:   {np.percentile(deltas, 75):.3f}")
    print(f"  Max:   {max(deltas):.3f}")
    print(f"  Std:   {np.std(deltas):.3f}")
    n_signif = sum(1 for m in stats.values()
                   if m["ci_low"] > 0 or m["ci_high"] < 0)
    print(f"  Properties with 95% CI not crossing 0: {n_signif}/{len(stats)}")

    # Save full ranking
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
    output_path = sys.argv[2] if len(sys.argv) > 2 else "../wiki_data/property_diff.json"
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    main(data_dir, output_path, B)
