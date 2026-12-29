from rank_bm25 import BM25Okapi
from model_utils import rank_scores
from preprocessing import preprocess_text


class BM25Library:
    name = "BM25 (rank_bm25)"

    def __init__(self, documents: dict, k1: float = 1.5, b: float = 0.75):
        self.doc_ids = list(documents.keys())
        corpus = [
            preprocess_text(
                documents[d].get("full_text", "")
                if isinstance(documents[d], dict)
                else str(documents[d])
            )
            for d in self.doc_ids
        ]
        self.bm25 = BM25Okapi(corpus, k1=k1, b=b)

    def search(self, query: dict, top_k: int = 1000) -> list[tuple[str, float]]:
        scores_arr = self.bm25.get_scores(query["tokens"])
        scores = {
            self.doc_ids[i]: float(s)
            for i, s in enumerate(scores_arr)
            if s > 0
        }
        return rank_scores(scores, top_k)