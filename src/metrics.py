import math


def _normalize_id(doc_id: str) -> str:
    """Κανονικοποιώ το doc_id αφαιρώντας αρχικά μηδενικά (π.χ. '00045' -> '45')."""
    return doc_id.lstrip("0") or "0"


def _is_relevant(doc_id: str, relevant_map: dict[str, int]) -> bool:
    """Ελέγχω αν το έγγραφο θεωρείται σχετικό (βαθμός σχετικότητας > 0)."""
    if doc_id in relevant_map:
        return relevant_map[doc_id] > 0
    stripped = _normalize_id(doc_id)
    if stripped in relevant_map:
        return relevant_map[stripped] > 0
    padded = doc_id.zfill(5)
    return relevant_map.get(padded, 0) > 0


def _rel_grade(doc_id: str, relevant_map: dict[str, int]) -> float:
    """Επιστρέφω τον βαθμό σχετικότητας του εγγράφου (ή 0.0 αν δεν είναι σχετικό)."""
    if doc_id in relevant_map:
        return float(max(0, relevant_map[doc_id]))
    stripped = _normalize_id(doc_id)
    if stripped in relevant_map:
        return float(max(0, relevant_map[stripped]))
    padded = doc_id.zfill(5)
    return float(max(0, relevant_map.get(padded, 0)))


def precision_at_k(ranked_doc_ids: list[str], relevant_map: dict[str, int], k: int) -> float:
    """
    Υπολογίζω το Precision@k: ποσοστό σχετικών εγγράφων μέσα στα πρώτα k αποτελέσματα.
    """
    if k <= 0:
        return 0.0
    top_k = ranked_doc_ids[:k]
    hits = sum(1 for d in top_k if _is_relevant(d, relevant_map))
    return hits / k


def recall_at_k(ranked_doc_ids: list[str], relevant_map: dict[str, int], k: int) -> float:
    """
    Υπολογίζω το Recall@k: ποσοστό των συνολικών σχετικών εγγράφων που βρέθηκαν στα πρώτα k.
    """
    # Μετράω τα μοναδικά σχετικά έγγραφα που αντιστοιχούν στο ερώτημα
    unique_pos = {
        _normalize_id(k_id)
        for k_id, v in relevant_map.items()
        if v > 0
    }
    total_rel = len(unique_pos)
    if total_rel == 0 or k <= 0:
        return 0.0

    top_k = ranked_doc_ids[:k]
    hits = len({
        _normalize_id(d)
        for d in top_k
        if _is_relevant(d, relevant_map)
    })
    return hits / total_rel


def f1_at_k(ranked_doc_ids: list[str], relevant_map: dict[str, int], k: int) -> float:
    """
    Υπολογίζω το F1@k ως αρμονικό μέσο των Precision@k και Recall@k.
    """
    p = precision_at_k(ranked_doc_ids, relevant_map, k)
    r = recall_at_k(ranked_doc_ids, relevant_map, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def average_precision(ranked_doc_ids: list[str], relevant_map: dict[str, int]) -> float:
    """
    Υπολογίζω το Average Precision (AP) για ένα ερώτημα (ο μέσος όρος σε όλα τα ερωτήματα είναι το MAP).
    """
    unique_pos = {
        _normalize_id(k_id)
        for k_id, v in relevant_map.items()
        if v > 0
    }
    if not unique_pos:
        return 0.0

    seen: set[str] = set()
    rel_count = 0
    prec_sum = 0.0

    # Ελέγχω τη λίστα κατάταξης από την 1η θέση μέχρι το τέλος
    for idx, doc_id in enumerate(ranked_doc_ids, start=1):
        norm_id = _normalize_id(doc_id)
        # Προσπερνάω τυχόν διπλότυπο id ώστε να μη μετρήσει δεύτερη φορά
        if norm_id in seen:
            continue
        seen.add(norm_id)

        if _is_relevant(doc_id, relevant_map):
            rel_count += 1
            # Προσθέτω την ακρίβεια στη θέση idx όπου εντοπίστηκε σχετικό έγγραφο
            prec_sum += rel_count / idx

    return prec_sum / len(unique_pos)


def reciprocal_rank(ranked_doc_ids: list[str], relevant_map: dict[str, int]) -> float:
    """
    Υπολογίζω το Reciprocal Rank (RR): 1 / θέση πρώτου σχετικού εγγράφου (ο μέσος όρος δίνει το MRR).
    """
    for idx, doc_id in enumerate(ranked_doc_ids, start=1):
        if _is_relevant(doc_id, relevant_map):
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_doc_ids: list[str], relevant_map: dict[str, int], k: int) -> float:
    """
    Υπολογίζω το nDCG@k λαμβάνοντας υπόψη τη θέση κατάταξης και τον βαθμό σχετικότητας κάθε εγγράφου.
    """
    if k <= 0:
        return 0.0

    # Υπολογίζω το DCG για τα πρώτα k έγγραφα της κατάταξης
    dcg = 0.0
    for idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        rel = _rel_grade(doc_id, relevant_map)
        if rel > 0:
            gain = (2**rel) - 1
            denom = math.log2(idx + 1)
            dcg += gain / denom

    # Φτιάχνω την ιδανική λίστα βαθμών σχετικότητας για να υπολογίσω το IDCG
    unique_grades: dict[str, float] = {}
    for k_id, v in relevant_map.items():
        norm_id = _normalize_id(k_id)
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