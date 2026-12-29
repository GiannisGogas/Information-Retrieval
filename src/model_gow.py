"""Graph of Words (TW-IDF / graph-degree & binary overlap) retrieval model."""
import math
from collections import Counter, defaultdict

from model_utils import rank_scores
from preprocessing import preprocess_text


def _extract_text(doc) -> str:
    if isinstance(doc, dict):
        return str(doc.get("full_text", "") or doc.get("text", "") or "")
    return str(doc or "")


class GraphOfWordsModel:
    def __init__(
        self,
        documents: dict,
        window_size: int = 4,
        directed: bool = True,
        b: float = 0.003,
        query_mode: str = "graph",
        precomputed: dict | None = None,
    ):
        self.window_size = max(2, int(window_size))
        self.directed = bool(directed)
        self.b = float(b)
        self.query_mode = query_mode
        self.name = f"GoW ({query_mode}, w={self.window_size})"

        if precomputed is not None:
            self.doc_terms = precomputed["doc_terms"]
            self.doc_deg = precomputed["doc_deg"]
            self.doc_edges = precomputed["doc_edges"]
            self.df = precomputed["df"]
            self.avg_deg = precomputed["avg_deg"]
            self.N = precomputed["N"]
        else:
            self._build_graphs(documents)

    def _build_graphs(self, documents: dict) -> None:
        self.doc_terms: dict[str, Counter] = {}
        self.doc_deg: dict[str, dict[str, float]] = {}
        self.doc_edges: dict[str, set[tuple[str, str]]] = {}
        self.df: Counter = Counter()

        total_deg_sum = 0.0
        total_nodes = 0

        for doc_id, doc in documents.items():
            did = str(doc_id)
            tokens = preprocess_text(_extract_text(doc))
            tf = Counter(tokens)
            self.doc_terms[did] = tf

            for term in tf:
                self.df[term] += 1

            adj_weight: dict[str, defaultdict[str, float]] = defaultdict(lambda: defaultdict(float))
            edges: set[tuple[str, str]] = set()

            n_tok = len(tokens)
            for i in range(n_tok):
                u = tokens[i]
                limit = min(n_tok, i + self.window_size)
                for j in range(i + 1, limit):
                    v = tokens[j]
                    if u == v:
                        continue
                    if self.directed:
                        adj_weight[u][v] += 1.0
                        edges.add((u, v))
                    else:
                        adj_weight[u][v] += 1.0
                        adj_weight[v][u] += 1.0
                        pair = (u, v) if u < v else (v, u)
                        edges.add(pair)

            deg: dict[str, float] = {}
            for term in tf:
                if self.directed:
                    out_w = sum(adj_weight[term].values())
                    in_w = sum(adj_weight[src][term] for src in adj_weight if term in adj_weight[src])
                    d = out_w + in_w
                else:
                    d = sum(adj_weight[term].values())
                deg[term] = max(1.0, d)
                total_deg_sum += deg[term]
                total_nodes += 1

            self.doc_deg[did] = deg
            self.doc_edges[did] = edges

        self.N = len(self.doc_terms)
        self.avg_deg = (total_deg_sum / total_nodes) if total_nodes > 0 else 1.0

    def share_fit(self) -> dict:
        return {
            "doc_terms": self.doc_terms,
            "doc_deg": self.doc_deg,
            "doc_edges": self.doc_edges,
            "df": self.df,
            "avg_deg": self.avg_deg,
            "N": self.N,
        }

    def search(self, query: dict, top_k: int = 1000) -> list[tuple[str, float]]:
        q_tokens = query.get("tokens") or preprocess_text(query.get("raw_text", ""))
        if not q_tokens or self.N == 0:
            return []

        q_set = set(q_tokens)
        q_edges: set[tuple[str, str]] = set()
        for i in range(len(q_tokens)):
            u = q_tokens[i]
            limit = min(len(q_tokens), i + self.window_size)
            for j in range(i + 1, limit):
                v = q_tokens[j]
                if u == v:
                    continue
                if self.directed:
                    q_edges.add((u, v))
                else:
                    q_edges.add((u, v) if u < v else (v, u))

        scores: dict[str, float] = {}

        if self.query_mode == "binary":
            for did, tf in self.doc_terms.items():
                term_overlap = len(q_set & tf.keys())
                edge_overlap = len(q_edges & self.doc_edges[did])
                score = float(term_overlap + edge_overlap)
                if score > 0.0:
                    scores[did] = score
        else:
            # TW-IDF style scoring using graph term degree and document-length/degree normalization
            q_counts = Counter(q_tokens)
            for did, tf in self.doc_terms.items():
                deg_map = self.doc_deg[did]
                doc_norm = sum(deg_map.values()) or 1.0
                score = 0.0
                for term, qtf in q_counts.items():
                    if term not in tf:
                        continue
                    df_t = self.df.get(term, 0)
                    if df_t <= 0:
                        continue
                    idf = math.log((self.N + 1.0) / (df_t + 0.5))
                    tw = deg_map.get(term, 1.0)
                    denom = (1.0 - self.b) + self.b * (doc_norm / max(self.avg_deg, 1.0))
                    score += qtf * (tw / denom) * idf
                if score > 0.0:
                    scores[did] = score

        return rank_scores(scores, top_k)