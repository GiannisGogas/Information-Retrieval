"""Δική μας υλοποίηση του Vector Space Model (tf-idf + cosine) πάνω στο ευρετήριο της Elasticsearch."""
import math
from collections import Counter, defaultdict

from model_utils import rank_scores


class VSMCustom:
    """
    Vector Space Model με tf-idf βάρη και ομοιότητα συνημιτόνου (SMART: ltc.ltc):
        w(t,d) = (1 + ln tf(t,d)) * ln(N / df(t))
        w(t,q) = (1 + ln qtf(t))  * ln(N / df(t))
        score(q,d) = sum_t w(t,q) * w(t,d) / (|q| * |d|)

    Οι νόρμες των εγγράφων |d| υπολογίζονται μία φορά από το ανεστραμμένο ευρετήριο.
    Επειδή τα βάρη αθροίζονται όρο-ανά-όρο πάνω στα postings, δεν δημιουργείται ποτέ πυκνό διάνυσμα.
    """

    name = "VSM tf-idf (own)"

    def __init__(self, inverted_index: dict[str, dict[str, int]], stats: dict):
        self.index = inverted_index
        self.N = stats["N"]
        self.idf = {t: math.log(self.N / len(p)) for t, p in inverted_index.items()}
        self.doc_norm = self._compute_doc_norms()

    @staticmethod
    def _tf_weight(tf: int) -> float:
        return 1.0 + math.log(tf)

    def _compute_doc_norms(self) -> dict[str, float]:
        sq: dict[str, float] = defaultdict(float)
        for term, postings in self.index.items():
            idf = self.idf[term]
            for doc_id, tf in postings.items():
                w = self._tf_weight(tf) * idf
                sq[doc_id] += w * w
        return {d: math.sqrt(v) for d, v in sq.items()}

    def search(self, query: dict, top_k: int = 1000) -> list[tuple[str, float]]:
        qtf = Counter(query["tokens"])
        q_weights = {}
        for term, c in qtf.items():
            if term in self.index:
                q_weights[term] = self._tf_weight(c) * self.idf[term]
        q_norm = math.sqrt(sum(w * w for w in q_weights.values()))
        if q_norm == 0.0:
            return []

        dots: dict[str, float] = defaultdict(float)
        for term, wq in q_weights.items():
            idf = self.idf[term]
            for doc_id, tf in self.index[term].items():
                dots[doc_id] += wq * self._tf_weight(tf) * idf

        scores = {}
        for doc_id, dot in dots.items():
            dn = self.doc_norm.get(doc_id, 0.0)
            if dn > 0.0 and dot > 0.0:
                scores[doc_id] = dot / (dn * q_norm)
        return rank_scores(scores, top_k)
