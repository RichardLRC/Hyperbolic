"""
Step 1: Build a local Wikidata subgraph from SemEval JSONL data.

Two-phase construction:
  Phase A — Parse JSONL metapaths to extract seed nodes and edges.
  Phase B — Expand the graph by querying Wikidata SPARQL for 1-hop
            neighbors of every node (repeated for N rounds).
"""

import json
import time
import pickle
import urllib.request
import urllib.parse
from pathlib import Path
from collections import defaultdict

import networkx as nx


SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"

# Wikidata properties with causal / mechanistic semantics get higher weight.
# Others default to 0.5.
CAUSAL_WEIGHT = {
    "P1542": 2.0,   # has effect
    "P828":  2.0,   # has cause
    "P1479": 1.5,   # has contributing factor
    "P780":  1.5,   # symptoms and signs
    "P2176": 1.5,   # drug or therapy used for treatment
    "P2175": 1.5,   # medical condition treated
    "P279":  1.0,   # subclass of
    "P31":   1.0,   # instance of
    "P361":  1.0,   # part of
    "P527":  1.0,   # has part(s)
    "P1382": 1.0,   # partially coincident with
    "P461":  0.8,   # opposite of
    "P460":  0.8,   # said to be the same as
    "P136":  0.5,   # genre
    "P495":  0.5,   # country of origin
    "P407":  0.3,   # language of work or name
    "P364":  0.3,   # original language of film or TV show
    "P437":  0.3,   # distribution format
}

# Max neighbors to keep per entity during expansion (prevents hub explosion)
MAX_NEIGHBORS_PER_NODE = 100


class WikidataGraph:
    """Builds and manages a local Wikidata subgraph for SemEval experiments."""

    def __init__(self, data_dir: str):
        """
        Args:
            data_dir: Path to the directory containing SemEval JSONL files
                      (train_full.jsonl, test_truth.jsonl, etc.)
        """
        self.data_dir = Path(data_dir)
        self.G = nx.Graph()

        # Lookup tables
        self.id_to_name = {}        # Q-id  -> label
        self.id_to_type = {}        # Q-id  -> type label (from P31, best effort)
        self.name_to_ids = defaultdict(list)  # lower(label) -> [Q-ids]

        # Property label cache
        self.prop_to_text = {}      # P-id  -> human-readable text

        # Track which nodes have been expanded already
        self._expanded = set()

    # ------------------------------------------------------------------
    # Phase A: seed graph from JSONL
    # ------------------------------------------------------------------

    def load_from_jsonl(self):
        """Parse JSONL files and build seed graph from metapaths."""
        jsonl_files = ["train_full.jsonl", "test_truth.jsonl",
                       "test_sim.jsonl", "test_gpt_s.jsonl"]

        for fname in jsonl_files:
            fpath = self.data_dir / fname
            if not fpath.exists():
                continue
            with open(fpath) as f:
                for line in f:
                    d = json.loads(line)
                    self._parse_metapaths(d.get("metapaths", []))

        print(f"[Phase A] Seed graph from JSONL: "
              f"{self.G.number_of_nodes()} nodes, "
              f"{self.G.number_of_edges()} edges")
        return self

    def _parse_metapaths(self, metapaths: list):
        """Extract nodes and edges from a list of metapath dicts."""
        for mp in metapaths:
            stops = [s.strip() for s in mp["stops"].split(" - ")]
            ids = [s.strip() for s in mp["stops_id"].split(" - ")]
            rels = [s.strip() for s in mp["reltypes"].split(" - ")]
            rel_ids = [s.strip() for s in mp["reltypes_id"].split(" - ")]

            # Register nodes
            for name, qid in zip(stops, ids):
                self._add_node(qid, name)

            # Register edges
            for i in range(len(ids) - 1):
                if i < len(rel_ids):
                    self._add_edge(ids[i], ids[i + 1], rel_ids[i], rels[i])

    def _add_node(self, qid: str, name: str):
        if qid not in self.id_to_name:
            self.id_to_name[qid] = name
            self.name_to_ids[name.lower()].append(qid)
            self.G.add_node(qid, name=name)

    def _add_edge(self, src: str, tgt: str, prop_id: str, rel_text: str):
        weight = CAUSAL_WEIGHT.get(prop_id, 0.5)
        self.prop_to_text[prop_id] = rel_text
        if not self.G.has_edge(src, tgt):
            self.G.add_edge(src, tgt, prop=prop_id, rel=rel_text, weight=weight)

    # ------------------------------------------------------------------
    # Phase B: expand via Wikidata SPARQL
    # ------------------------------------------------------------------

    def expand_neighbors(self, rounds: int = 2, batch_size: int = 20):
        """Query Wikidata SPARQL to add 1-hop neighbors, repeated for N rounds.

        Args:
            rounds: Number of expansion rounds.
            batch_size: Number of entities per SPARQL query.
        """
        for r in range(rounds):
            # Nodes that haven't been expanded yet
            to_expand = [n for n in self.G.nodes() if n not in self._expanded]
            if not to_expand:
                print(f"[Phase B] Round {r + 1}: nothing to expand.")
                break

            total_batches = (len(to_expand) + batch_size - 1) // batch_size
            print(f"[Phase B] Round {r + 1}: expanding {len(to_expand)} nodes "
                  f"({total_batches} batches)...")
            new_edges = 0

            for i in range(0, len(to_expand), batch_size):
                batch_idx = i // batch_size + 1
                batch = to_expand[i:i + batch_size]

                # Retry up to 3 times on failure
                triples = []
                for attempt in range(3):
                    triples = self._sparql_one_hop_batch(batch)
                    if triples:
                        break
                    print(f"    Retry {attempt + 1}/3 for batch {batch_idx}...",
                          flush=True)
                    time.sleep(5)

                for src, tgt, prop_id, rel_text, tgt_label in triples:
                    if tgt not in self.id_to_name:
                        self._add_node(tgt, tgt_label)
                    if not self.G.has_edge(src, tgt):
                        self._add_edge(src, tgt, prop_id, rel_text)
                        new_edges += 1

                self._expanded.update(batch)

                print(f"  [{batch_idx}/{total_batches}] "
                      f"+{len(triples)} triples | "
                      f"graph: {self.G.number_of_nodes()} nodes, "
                      f"{self.G.number_of_edges()} edges",
                      flush=True)

                # Rate-limit: Wikidata asks for ≤ 1 req/s for bots
                time.sleep(2)

            print(f"  Round {r + 1} done: +{new_edges} new edges. "
                  f"Graph now: {self.G.number_of_nodes()} nodes, "
                  f"{self.G.number_of_edges()} edges")

            # Checkpoint save after each round
            ckpt_path = str(self.data_dir / f"wikidata_graph_round{r + 1}.pkl")
            self.save(ckpt_path)

        return self

    def _sparql_one_hop_batch(self, entity_ids: list[str]) -> list[tuple]:
        """Query 1-hop neighbors for a batch of entities.

        Returns list of (src_qid, tgt_qid, prop_id, rel_text, tgt_label).
        """
        # Query each entity individually to avoid overloading SPARQL
        all_triples = []
        for idx, qid in enumerate(entity_ids):
            for attempt in range(3):
                triples = self._sparql_one_hop_single(qid)
                if triples is not None:
                    break
                print(f"      Retry {attempt + 1}/3 for {qid}...", flush=True)
                time.sleep(5)
            else:
                triples = []
            all_triples.extend(triples)
            time.sleep(0.5)
        return all_triples

    def _sparql_one_hop_single(self, qid: str) -> list[tuple]:
        """Query 1-hop outgoing neighbors for a single entity."""
        query = f"""
        SELECT ?neighbor ?neighborLabel ?prop ?propLabel WHERE {{
          wd:{qid} ?p ?neighbor .
          ?prop wikibase:directClaim ?p .
          FILTER(ISIRI(?neighbor))
          FILTER(STRSTARTS(STR(?neighbor), "http://www.wikidata.org/entity/Q"))
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }}
        LIMIT {MAX_NEIGHBORS_PER_NODE}
        """
        results = self._run_sparql(query)
        if results is None:
            return None  # None = query failed; [] = no results

        triples = []
        for row in results.get("results", {}).get("bindings", []):
            neighbor_uri = row["neighbor"]["value"]
            prop_uri = row["prop"]["value"]

            tgt_qid = neighbor_uri.rsplit("/", 1)[-1]
            prop_id = prop_uri.rsplit("/", 1)[-1]

            tgt_label = row.get("neighborLabel", {}).get("value", tgt_qid)
            rel_text = row.get("propLabel", {}).get("value", prop_id)

            self.prop_to_text[prop_id] = rel_text
            triples.append((qid, tgt_qid, prop_id, rel_text, tgt_label))

        return triples

    def _run_sparql(self, query: str) -> dict | None:
        """Execute a SPARQL query against Wikidata endpoint."""
        params = urllib.parse.urlencode({
            "query": query,
            "format": "json",
        })
        url = f"{SPARQL_ENDPOINT}?{params}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "HyperbolicGraphRAG/1.0 (research project)"}
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode())
        except Exception as e:
            print(f"  SPARQL error: {e}")
            return None

    # ------------------------------------------------------------------
    # Node type inference (best-effort from P31 "instance of")
    # ------------------------------------------------------------------

    def infer_node_types(self):
        """Use P31 edges in the graph to assign node types."""
        for src, tgt, data in self.G.edges(data=True):
            if data.get("prop") == "P31":
                # src is instance of tgt
                type_label = self.id_to_name.get(tgt, tgt)
                self.id_to_type[src] = type_label
            elif data.get("prop") == "P279":
                # src is subclass of tgt — mark src's type as tgt
                if src not in self.id_to_type:
                    self.id_to_type[src] = self.id_to_name.get(tgt, tgt)

        # Nodes without type get "Entity"
        for nid in self.G.nodes():
            if nid not in self.id_to_type:
                self.id_to_type[nid] = "Entity"

        type_counts = defaultdict(int)
        for t in self.id_to_type.values():
            type_counts[t] += 1
        top_types = sorted(type_counts.items(), key=lambda x: -x[1])[:15]
        print(f"[Types] Inferred {len(set(self.id_to_type.values()))} unique types. "
              f"Top: {top_types}")

    # ------------------------------------------------------------------
    # Interface (compatible with HetionetGraph)
    # ------------------------------------------------------------------

    def resolve_name(self, name: str, kind: str = None) -> str | None:
        candidates = self.name_to_ids.get(name.lower(), [])
        if not candidates:
            return None
        if kind:
            filtered = [c for c in candidates if self.id_to_type.get(c) == kind]
            return filtered[0] if filtered else candidates[0]
        return candidates[0]

    def get_edge_text(self, src: str, tgt: str) -> str:
        edge_data = self.G.get_edge_data(src, tgt)
        if edge_data is None:
            return ""
        rel = edge_data.get("rel", "relates to")
        src_name = self.id_to_name.get(src, src)
        tgt_name = self.id_to_name.get(tgt, tgt)
        return f"{src_name} {rel} {tgt_name}"

    def get_node_stats(self, node_id: str) -> dict:
        return {
            "degree": self.G.degree(node_id),
            "type": self.id_to_type.get(node_id, "Entity"),
            "name": self.id_to_name.get(node_id, "Unknown"),
            "neighbor_types": set(
                self.id_to_type.get(n, "Entity")
                for n in self.G.neighbors(node_id)
            ),
        }

    def get_type_stats(self) -> dict:
        stats = defaultdict(int)
        for t in self.id_to_type.values():
            stats[t] += 1
        return dict(sorted(stats.items(), key=lambda x: -x[1]))

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"Saved graph to {path}")

    @staticmethod
    def load_cached(path: str) -> "WikidataGraph":
        with open(path, "rb") as f:
            return pickle.load(f)

    # ------------------------------------------------------------------
    # Convenience: full build pipeline
    # ------------------------------------------------------------------

    def build(self, expand_rounds: int = 2, batch_size: int = 20):
        """Run the full pipeline: parse JSONL -> expand -> infer types."""
        self.load_from_jsonl()
        self.expand_neighbors(rounds=expand_rounds, batch_size=batch_size)
        self.infer_node_types()
        return self


if __name__ == "__main__":
    import sys

    data_dir = sys.argv[1] if len(sys.argv) > 1 else "../../wiki_data"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "../../wiki_data/wikidata_graph.pkl"

    graph = WikidataGraph(data_dir).build(expand_rounds=2)

    print(f"\nFinal graph: {graph.G.number_of_nodes()} nodes, "
          f"{graph.G.number_of_edges()} edges")

    print(f"\nTop node types:")
    for kind, count in list(graph.get_type_stats().items())[:15]:
        print(f"  {kind:30s} {count:>6d}")

    print(f"\nEdge property distribution:")
    prop_counts = defaultdict(int)
    for _, _, data in graph.G.edges(data=True):
        prop_counts[data.get("prop", "?")] += 1
    for prop, count in sorted(prop_counts.items(), key=lambda x: -x[1])[:15]:
        rel = graph.prop_to_text.get(prop, "?")
        print(f"  {prop:8s} ({rel:30s}) {count:>6d}")

    graph.save(out_path)
