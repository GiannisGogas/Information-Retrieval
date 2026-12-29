from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from model_utils import rank_scores
from preprocessing import preprocess_text


class VSMLibrary:
    name = "VSM tf-idf (sklearn)"

    def __init__(self, documents: dict):
        self.doc_ids = list(documents.keys())
        corpus = [
            " ".join(
                preprocess_text(
                    documents[d].get("full_text", "")
                    if isinstance(documents[d], dict)
                    else str(documents[d])
                )
            )
            for d in self.doc_ids
        ]
        self.vectorizer = TfidfVectorizer(
            tokenizer=str.split,
            token_pattern=None,
            preprocessor=None,
            lowercase=False,
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: dict, top_k: int = 1000) -> list[tuple[str, float]]:
        q_str = " ".join(query["tokens"])
        if not q_str:
            return []
        q_vec = self.vectorizer.transform([q_str])
        sims = cosine_similarity(q_vec, self.tfidf_matrix).ravel()
        scores = {
            self.doc_ids[i]: float(s)
            for i, s in enumerate(sims)
            if s > 0
        }
        return rank_scores(scores, top_k)