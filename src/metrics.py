import math


def _is_relevant(doc_id: str, relevant_map: dict[str, int]) -> bool:
    if doc_id in relevant_map:
        return relevant_map[doc_id] > 0
    stripped = doc_id.lstrip("0") or "0"
    if stripped in relevant_map:
        return relevant_map[stripped] > 0
    padded = doc_id.zfill(5)
    return relevant_map.get(padded, 0) > 0


def _rel_grade(doc_id: str, relevant_map: dict[str, int]) -> float:
    if doc_id in relevant_map:
        return float(max(0, relevant_map[doc_id]))
    stripped = doc_id.lstrip("0") or "0"
    if stripped in relevant_map:
        return float(max(0, relevant_map[stripped]))
    padded = doc_id.zfill(5)
    return float(max(0, relevant_map.get(padded, 0)))


def precision_at_k(ranked_doc_ids: list[str], relevant_map: dict[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = ranked_doc_ids[:k]
    hits = sum(1 for d in top_k if _is_relevant(d, relevant_map))
    return hits / k


def recall_at_k(ranked_doc_ids: list[str], relevant_map: dict[str, int], k: int) -> float:
    unique_pos = {
        (k_id.lstrip("0") or "0")
        for k_id, v in relevant_map.items()
        if v > 0
    }
    total_rel = len(unique_pos)
    if total_rel == 0 or k <= 0:
        return 0.0
    top_k = ranked_doc_ids[:k]
    hits = len({
        (d.lstrip("0") or "0")
        for d in top_k
        if _is_relevant(d, relevant_map)
    })
    return hits / total_rel


def f1_at_k(ranked_doc_ids: list[str], relevant_map: dict[str, int], k: int) -> float:
    p = precision_at_k(ranked_doc_ids, relevant_map, k)
    r = recall_at_k(ranked_doc_ids, relevant_map, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def average_precision(ranked_doc_ids: list[str], relevant_map: dict[str, int]) -> float:
    unique_pos = {
        (k_id.lstrip("0") or "0")
        for k_id, v in relevant_map.items()
        if v > 0
    }
    if not unique_pos:
        return 0.0

    seen: set[str] = set()
    rel_count = 0
    prec_sum = 0.0

    for idx, doc_id in enumerate(ranked_doc_ids, start=1):
        norm_id = doc_id.lstrip("0") or "0"
        if norm_id in seen:
            continue
        seen.add(norm_id)
        if _is_relevant(doc_id, relevant_map):
            rel_count += 1
            prec_sum += rel_count / idx

    return prec_sum / len(unique_pos)


def reciprocal_rank(ranked_doc_ids: list[str], relevant_map: dict[str, int]) -> float:
    for idx, doc_id in enumerate(ranked_doc_ids, start=1):
        if _is_relevant(doc_id, relevant_map):
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_doc_ids: list[str], relevant_map: dict[str, int], k: int) -> float:
    if k <= 0:
        return 0.0

    dcg = 0.0
    for idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        rel = _rel_grade(doc_id, relevant_map)
        if rel > 0:
            gain = (2**rel) - 1
            denom = math.log2(idx + 1)
            dcg += gain / denom

    unique_grades: dict[str, float] = {}
    for k_id, v in relevant_map.items():
        norm_id = k_id.lstrip("0") or "0"
        if v > 0:
            unique_grades[norm_id] = max(unique_grades.get(norm_id, 0.0), float(v))

    ideal_rels = sorted(unique_grades.values(), reverse=True)[:k]
    idcg = 0.0
    for idx, rel in enumerate(ideal_rels, start=1):
        gain = (2**rel) - 1
        denom = math.log2(idx + 1)
        idcg += gain / denom

    if idcg == 0.0:
        return 0.0
    return dcg / idcg