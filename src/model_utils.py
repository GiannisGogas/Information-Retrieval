"""
Κοινά βοηθητικά για όλα τα μοντέλα ανάκτησης.

Κάθε μοντέλο (model_*.py) έχει την ίδια διεπαφή:
    model.name                   -> όνομα για τους πίνακες αποτελεσμάτων
    model.search(query, top_k)   -> [(doc_id, score), ...] φθίνουσα ως προς score
όπου query είναι το λεξικό που επιστρέφει ο query_parser (έχει 'tokens' και 'raw_text').
"""
import numpy as np


def rank_scores(scores: dict[str, float], top_k: int) -> list[tuple[str, float]]:
    """Φθίνουσα ταξινόμηση με σταθερό tie-breaking ως προς doc_id (αναπαραγώγιμα αποτελέσματα)."""
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked[:top_k]


def top_k_from_array(
    doc_ids: list[str], scores: np.ndarray, top_k: int, positive_only: bool
) -> list[tuple[str, float]]:
    """Ταξινόμηση πίνακα scores. Σταθερό tie-breaking (τα doc_ids είναι ήδη ταξινομημένα)."""
    order = np.argsort(-scores, kind="stable")
    out = []
    for i in order:
        if positive_only and scores[i] <= 0.0:
            break
        out.append((doc_ids[i], float(scores[i])))
        if len(out) >= top_k:
            break
    return out
