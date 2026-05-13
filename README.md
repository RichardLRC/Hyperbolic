# EMNLP_Code

Hyperbolic-geometry-based retrieval of **causal evidence paths** over
Wikidata, for the EMNLP causal relation discovery submission.

## 1. The task this code is solving

We are given the SemEval-style causal-discovery dataset in
`../wiki_data/` (`train_full.jsonl`, `test_truth.jsonl`,
`test_sim.jsonl`, `test_gpt_s.jsonl`). Each instance is a triple

```
(e1, e2, ground_truth ∈ {0, 1})
```

— two Wikidata entities and a binary label indicating whether `e1`
causes / is causally related to `e2`. To classify a pair, a downstream
model needs **multi-hop paths in Wikidata** (called *metapaths*) as
evidence: e.g.
*"smoking — causes — lung cancer — symptom — coughing"*.

The bottleneck is **path retrieval quality**: for a pair `(e1, e2)`,
which Wikidata paths should be presented as evidence?
Naive choices (shortest paths, random walk, PPR) tend to surface
generic, non-causal connectors.

**Our hypothesis.** Causal reasoning is *hierarchical*: a useful path
moves from a specific entity up to abstract intermediates (causes,
mechanisms, categories) and back down to another specific entity.
Hyperbolic space natively encodes hierarchy — general concepts live
near the origin, specific concepts near the boundary, and the **geodesic
between two specific points passes through their common abstraction**.
So we:

1. embed every Wikidata node and edge in a Poincaré ball with a
   learned *depth* (general vs. specific),
2. for each pair `(e1, e2)`, retrieve paths by **beam search along the
   geodesic** from `z_{e1}` to `z_{e2}`, scoring each candidate
   neighbor by how well it aligns with the geodesic direction.

The retrieved paths are written in the existing
*path-to-causality* metapath schema, so they drop into the downstream
classifier unchanged.

## 2. Pipeline at a glance

```
  ┌──────────────────────────────────────────────────────────────┐
  │  ../wiki_data/*.jsonl     ←  SemEval (e1, e2, gt, metapaths) │
  └──────────────────────────────────────────────────────────────┘
                  │
                  ▼
  ┌──────────────────────────────────────────────────────────────┐
  │  data/wikidata_graph.py                                      │
  │     Phase A: parse JSONL → seed nodes/edges                   │
  │     Phase B: SPARQL 1-hop expansion (×N rounds)               │
  │  → wikidata_graph.pkl                                         │
  └──────────────────────────────────────────────────────────────┘
                  │
                  ▼
  ┌──────────────────────────────────────────────────────────────┐
  │  analysis/property_filter*.py                                 │
  │     Which Wikidata properties (P-ids) actually carry          │
  │     causal signal? Bootstrap + differential analysis.         │
  │  → property_ranking.json, property_diff.json                  │
  └──────────────────────────────────────────────────────────────┘
                  │
                  ▼
  ┌──────────────────────────────────────────────────────────────┐
  │  embeddings/node_encoder.py                                   │
  │     Sentence-transformer encoding of nodes and edges          │
  │  → node_embeddings.pkl, edge_embeddings.pkl                   │
  └──────────────────────────────────────────────────────────────┘
                  │
                  ▼
  ┌──────────────────────────────────────────────────────────────┐
  │  hyperbolic/{poincare_ops,projection,train}.py                │
  │     Learn Euclidean → Poincaré projection with                │
  │       • radial depth alignment                                │
  │       • containment-weighted contrastive loss                 │
  │       • depth-ordering loss                                   │
  │       • node ↔ edge alignment loss                            │
  │  → hyperbolic_node_embeddings.pkl, hyperbolic_edge_…pkl       │
  └──────────────────────────────────────────────────────────────┘
                  │
                  ▼
  ┌──────────────────────────────────────────────────────────────┐
  │  retrieval/geodesic_retriever.py                              │
  │     Beam search along the geodesic z_{e1} → z_{e2}            │
  │     scoring neighbors by tangent-direction + distance         │
  │  → metapaths in path-to-causality format                      │
  └──────────────────────────────────────────────────────────────┘
                  │
                  ▼
  ┌──────────────────────────────────────────────────────────────┐
  │  pipeline/   (end-to-end orchestration; not written yet)      │
  └──────────────────────────────────────────────────────────────┘
```

## 3. What's in each folder

### `data/` — Knowledge-graph construction
- **`wikidata_graph.py`** — Builds a local Wikidata subgraph that
  covers every entity in the SemEval JSONL files. **Phase A** parses
  JSONL `metapaths` to extract seed nodes and edges with their
  property IDs. **Phase B** queries the public Wikidata SPARQL
  endpoint to add 1-hop neighbors of every seed node, repeated for N
  rounds with rate-limiting, retries and per-round checkpoints. The
  resulting `WikidataGraph` object stores `id_to_name`, `id_to_type`
  (inferred from `P31` *instance of* and `P279` *subclass of* edges),
  edge labels, and per-edge causal weights (e.g. `P1542` *has effect*
  = 2.0, `P407` *language* = 0.3). Output: `wikidata_graph.pkl`.

### `analysis/` — Wikidata property selection
- **`property_filter.py`** — For each Wikidata property *p*, computes
  the average `rel_score` and `relevant`-rate of metapaths containing
  *p*, then bootstrap-resamples the data to estimate how *stable*
  these utility measures are (`stab_score`, `stab_relevant`).
- **`property_filter_v2.py`** — Differential analysis:
  `Δ(p) = P(p ∈ path | gt = 1) − P(p ∈ path | gt = 0)`,
  with bootstrap-derived 95 % confidence intervals. Properties with
  `Δ > 0` reliably across resamples are the ones whose presence
  actually distinguishes causal pairs from non-causal ones.
- Both produce ranked JSON files that feed the hyperbolic training
  step (which up-weights edges of "containment-like" properties).

### `embeddings/` — Euclidean text encoding
- **`node_encoder.py`** — Wraps a sentence transformer
  (default `all-MiniLM-L6-v2`) to encode
  - nodes as `"{Type}: {Name}"`,
  - edges as `"{src_name} {relation} {tgt_name}"`,
  and produces dense vectors. Restricts encoding to nodes appearing
  in the task JSONL plus their *k-hop* neighborhood.
  *Currently this file's KG-loader import points at a Hetionet API*
  — it needs a small Wikidata adapter to consume `WikidataGraph`;
  see "Status" below.

### `hyperbolic/` — Geometry & training
- **`poincare_ops.py`** — Thin wrapper over **geoopt**'s
  `PoincareBall`: exp/log maps, Möbius addition, geodesic interpolation,
  point-to-geodesic distance. Implements the **direction-scoring
  primitives** used by the retriever:
  - `tangent_cosine(x, y, z)` — at a point *x*, the cosine angle
    between geodesics toward *y* (target) and toward *z* (candidate);
  - `batch_geodesic_direction_score` — batched
    `α · cos θ + (1 − α) · exp(−β · d_𝕂)` over many neighbors at once.
- **`projection.py`** — `HyperbolicProjection`: MLP that maps
  Euclidean → Poincaré ball with explicit **radial depth alignment**
  (`‖z‖ = α + β · d_v` where `d_v ∈ [0, 1]` is a learned depth).
  Also defines `ContrastiveLoss`:
  containment-weighted pairwise contrastive + depth-ordering +
  node↔edge alignment.
- **`train.py`** — Training loop with Adam + cosine LR + grad clip,
  wandb logging, hierarchy self-evaluation
  (`container.norm < content.norm` agreement rate over containment
  edges), and 2-D PCA visualization onto the Poincaré disk.
  Outputs: `best_model.pt`, `hyperbolic_node_embeddings.pkl`,
  `hyperbolic_edge_embeddings.pkl`, two PNG diagnostics.

### `retrieval/` — Geodesic-guided path search
- **`geodesic_retriever.py`** — `GeodesicPathRetriever`. Given
  `(e1, e2)`, runs a beam search that at each hop scores every KG
  neighbor `n` of the current node by
  ```
  score(n) = α · cos(log_z(z_{e2}), log_z(z_n))
           + (1 − α) · exp(−β · d_𝕂(z, z_n))
  ```
  (batched on GPU). Falls back to pure hyperbolic distance when the
  best alignment falls below a threshold. Emits paths directly in
  the *path-to-causality* metapath schema
  (`stops`, `reltypes`, `nodelabels`, `rel_score`, …).

### `pipeline/` — Empty
Reserved for the end-to-end orchestration script that loops over a
JSONL split, calls the retriever, and writes the output JSONL.
**Not written yet.**

## 4. External data layout

```
EMNLP_RCL/
├── EMNLP_Code/         ← you are here
└── wiki_data/
    ├── train_full.jsonl       SemEval training split
    ├── test_truth.jsonl       held-out ground-truth pairs
    ├── test_sim.jsonl         similarity-based test split
    ├── test_gpt_s.jsonl       GPT-perturbed test split
    ├── wikidata_graph.pkl     ← produced by data/wikidata_graph.py
    ├── property_ranking.json  ← produced by analysis/property_filter.py
    └── property_diff.json     ← produced by analysis/property_filter_v2.py
```

Each JSONL line has the shape:
```json
{
  "qid": "...",
  "e1": "...",          // Wikidata Q-id or label
  "e2": "...",
  "ground_truth": 0 or 1,
  "metapaths": [
    {
      "stops":        "name1 - name2 - name3",
      "stops_id":     "Q1 - Q2 - Q3",
      "reltypes":     "has effect - subclass of",
      "reltypes_id":  "P1542 - P279",
      "rel_score":    0.83,
      "relevant":     1
    },
    ...
  ]
}
```

## 5. Installation

```bash
pip install torch geoopt networkx sentence-transformers tqdm wandb numpy
```

(There is no pinned `requirements.txt` yet.)

## 6. Usage

```bash
# 1. Build the Wikidata subgraph (Phase A + B)
python -m data.wikidata_graph ../wiki_data ../wiki_data/wikidata_graph.pkl

# 2. Score the causal utility of each Wikidata property
python -m analysis.property_filter    ../wiki_data ../wiki_data/property_ranking.json
python -m analysis.property_filter_v2 ../wiki_data ../wiki_data/property_diff.json

# 3. Encode nodes / edges into Euclidean vectors
#    (needs a Wikidata-side adapter — see Status below)
python -m embeddings.node_encoder --output_dir embeddings/cached

# 4. Train the hyperbolic projection
python -m hyperbolic.train \
    --embeddings_dir embeddings/cached \
    --output_dir     hyperbolic/trained \
    --output_dim 32 --curvature 1.0 \
    --containment_weight 2.0 \
    --epochs 20 --batch_size 1024

# 5. Retrieve paths (programmatic API, end-to-end script TODO)
python -c "
from retrieval.geodesic_retriever import GeodesicPathRetriever
# load graph, hyp_node_emb, then:
# retriever = GeodesicPathRetriever(graph, hyp_node_emb)
# paths = retriever.retrieve_subgraphs(e1_id, e2_id, beam_width=20, max_hops=5)
"
```

## 7. Status

| Step | File | Status |
|---|---|---|
| 1. Wikidata subgraph | `data/wikidata_graph.py` | ✅ done, Wikidata-native |
| 2. Property analysis | `analysis/property_filter{,_v2}.py` | ✅ done, Wikidata-native |
| 3. Euclidean encoding | `embeddings/node_encoder.py` | ⚠️ inherited from Hetionet prototype; needs a Wikidata adapter so it loads `WikidataGraph` instead of `HetionetGraph` |
| 4. Hyperbolic geometry | `hyperbolic/poincare_ops.py` | ✅ KG-agnostic |
| 4. Projection model | `hyperbolic/projection.py` | ⚠️ algorithm is generic, but `CONTAINMENT_EDGES` and `CONTAINER_NODE_TYPES` are still hard-coded to Hetionet metaedge codes. To train on Wikidata, replace them with top-ranked P-ids from `analysis/property_filter_v2.py` (e.g. `P279` *subclass of*, `P361` *part of*, `P31` *instance of*) and the corresponding Wikidata type set inferred during graph construction |
| 4. Training | `hyperbolic/train.py` | ⚠️ same as above — needs `WikidataGraph` plumbing |
| 5. Geodesic retrieval | `retrieval/geodesic_retriever.py` | ✅ KG-agnostic (uses only `graph.G`, `id_to_name`, `id_to_type`) |
| 6. End-to-end driver | `pipeline/` | ❌ not written |

In short: **the data and geometry layers are Wikidata-ready; the
training/encoding layers still carry Hetionet-specific constants and
need a small adapter pass before the full Wikidata pipeline runs
end-to-end.**
