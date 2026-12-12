"""Δική μας υλοποίηση του Okapi BM25 πάνω στο ανεστραμμένο ευρετήριο της Elasticsearch."""
import math
from collections import Counter, defaultdict

from model_utils import rank_scores


class BM25Custom:
    """
    Okapi BM25:
        score(q, d) = sum_{t in q} qtf(t) * idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))

    Το qtf (πόσες φορές εμφανίζεται ο όρος στο ερώτημα) πολλαπλασιάζει τον όρο, όπως ακριβώς
    συμβαίνει στην rank_bm25 που διατρέχει όλα τα tokens του ερωτήματος (διπλός όρος = διπλή συνεισφορά).

    idf_variant:
      "lucene"    : ln(1 + (N - df + 0.5) / (df + 0.5))   (πάντα >= 0, όπως στο Lucene/Elasticsearch)
      "robertson" : ln((N - df + 0.5) / (df + 0.5)) με αρνητικές τιμές αντικατεστημένες από
                    epsilon * μέσο idf (ό,τι κάνει η rank_bm25) -> χρήσιμο για έλεγχο ισοδυναμίας.
    """

    name = "BM25 (own)"

    def __init__(
        self,
        inverted_index: dict[str, dict[str, int]],
        stats: dict,
        k1: float = 1.5,
        b: float = 0.75,
        idf_variant: str = "lucene",
        epsilon: float = 0.25,
    ):
        self.index = inverted_index
        self.N = stats["N"]
        self.avgdl = stats["avgdl"]
        self.doc_lengths = stats["doc_lengths"]
        self.k1 = k1
        self.b = b
        self.idf = self._compute_idf(idf_variant, epsilon)

    def _compute_idf(self, variant: str, epsilon: float) -> dict[str, float]:
        N = self.N
        if variant == "lucene":
            return {
                t: math.log(1.0 + (N - len(p) + 0.5) / (len(p) + 0.5))
                for t, p in self.index.items()
            }
        if variant == "robertson":
            raw = {t: math.log(N - len(p) + 0.5) - math.log(len(p) + 0.5) for t, p in self.index.items()}
            floor = epsilon * (sum(raw.values()) / len(raw))
            return {t: (v if v >= 0 else floor) for t, v in raw.items()}
        raise ValueError(f"Άγνωστο idf_variant: {variant}")

    def score_all(self, tokens: list[str]) -> dict[str, float]:
        scores: dict[str, float] = defaultdict(float)
        k1, b, avgdl = self.k1, self.b, self.avgdl
        for term, qtf in Counter(tokens).items():
            postings = self.index.get(term)
            if not postings:
                continue  # όρος που δεν υπάρχει στη συλλογή
            idf = self.idf[term]
            for doc_id, tf in postings.items():
                norm = k1 * (1.0 - b + b * self.doc_lengths[doc_id] / avgdl)
                scores[doc_id] += qtf * idf * tf * (k1 + 1.0) / (tf + norm)
        return scores

    def search(self, query: dict, top_k: int = 1000) -> list[tuple[str, float]]:
        scores = self.score_all(query["tokens"])
        return rank_scores({d: s for d, s in scores.items() if s > 0}, top_k)
