"""Dense / contextual embeddings retrieval model using SentenceTransformers."""
import numpy as np
from sentence_transformers import SentenceTransformer

from model_utils import rank_scores


def _extract_text(doc) -> str:
    if isinstance(doc, dict):
        title = str(doc.get("title", "") or "")
        body = str(doc.get("full_text", "") or doc.get("abstract", "") or doc.get("text", "") or "")
        combined = f"{title} {body}".strip() if title and title not in body else body
        return combined
    return str(doc or "")


class DenseModel:
    def __init__(
        self,
        documents: dict,
        model_name: str = "sentence-transformers/msmarco-MiniLM-L6-v3",
        cache_dir: str = "cache",
        batch_size: int = 64,
    ):
        self.model_name = model_name
        self.name = f"Dense ({model_name.split('/')[-1]})"

        self.doc_ids = [str(k) for k in documents.keys()]
        texts = [_extract_text(documents[k]) for k in documents.keys()]

        self.encoder = SentenceTransformer(model_name, cache_folder=cache_dir)
        doc_embeddings = self.encoder.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.doc_embeddings = np.asarray(doc_embeddings, dtype=np.float32)

    def search(self, query: dict, top_k: int = 1000) -> list[tuple[str, float]]:
        if not self.doc_ids:
            return []
        q_text = str(query.get("raw_text") or " ".join(query.get("tokens") or [])).strip()
        if not q_text:
            return []

        q_emb = self.encoder.encode(
            [q_text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        q_vec = np.asarray(q_emb[0], dtype=np.float32)
        sims = self.doc_embeddings @ q_vec

        scores = {
            self.doc_ids[i]: float(sims[i])
            for i in range(len(self.doc_ids))
            if float(sims[i]) > 0.0
        }
        return rank_scores(scores, top_k)