"""
Ερώτημα 2 — Πειραματική αξιολόγηση των μοντέλων ανάκτησης.

Τρέχει όλα τα μοντέλα στην ίδια συλλογή και με τα ίδια 100 ερωτήματα, υπολογίζει τις μετρικές του
metrics.py και αποθηκεύει τα αποτελέσματα στον φάκελο results/.

Χρήση:
    python indexing.py                       # μία φορά: αποθήκευση εγγράφων + ευρετηρίου στην ES
    python evaluate.py                       # όλα τα μοντέλα
    python evaluate.py --skip dense          # χωρίς το μοντέλο embeddings (π.χ. χωρίς internet)
    python evaluate.py --only bm25_own,bm25_lib

Κλειδιά μοντέλων: bm25_own, vsm_own, bm25_lib, vsm_lib, gow_graph, gow_binary, dense
Κύριες μετρικές για την αναφορά: MAP (σύνοψη όλης της κατάταξης, δυαδική σχετικότητα) και nDCG@10
(αξιοποιεί τους βαθμούς σχετικότητας και τη θέση). Οι υπόλοιπες δίνουν συμπληρωματική εικόνα.
"""
import argparse
import csv
import json
import os
import statistics
import time

from es_loader import get_client, load_corpus_stats, load_documents, load_inverted_index
from metrics import average_precision, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from query_parser import find_cfquery_file, parse_cfquery

METRIC_NAMES = ["P@10", "R@100", "MAP", "MRR", "nDCG@10"]


def evaluate_ranking(ranked_ids: list[str], relevant: dict[str, int]) -> dict[str, float]:
    return {
        "P@10": precision_at_k(ranked_ids, relevant, 10),
        "R@100": recall_at_k(ranked_ids, relevant, 100),
        "MAP": average_precision(ranked_ids, relevant),  # AP ανά ερώτημα, ο μέσος όρος είναι το MAP
        "MRR": reciprocal_rank(ranked_ids, relevant),  # RR ανά ερώτημα, ο μέσος όρος είναι το MRR
        "nDCG@10": ndcg_at_k(ranked_ids, relevant, 10),
    }


def build_models(args, documents, inverted_index, stats) -> dict:
    """
    Δημιουργώ τα μοντέλα με timing. Τα imports γίνονται μέσα στις συναρτήσεις, ώστε ένα μοντέλο
    που λείπει (ή του οποίου η βιβλιοθήκη δεν είναι εγκατεστημένη) να παραλείπεται χωρίς να σπάει τα υπόλοιπα.
    """
    shared_gow = {}

    def bm25_own():
        from model_bm25_own import BM25Custom
        return BM25Custom(inverted_index, stats, k1=args.k1, b=args.b, idf_variant=args.bm25_idf)

    def vsm_own():
        from model_vsm_own import VSMCustom
        return VSMCustom(inverted_index, stats)

    def bm25_lib():
        from model_bm25_lib import BM25Library
        return BM25Library(documents, k1=args.k1, b=args.b)

    def vsm_lib():
        from model_vsm_lib import VSMLibrary
        return VSMLibrary(documents)

    def gow(mode):
        def make():
            from model_gow import GraphOfWordsModel
            m = GraphOfWordsModel(
                documents,
                window_size=args.gow_window,
                directed=not args.gow_undirected,
                b=args.gow_b,
                query_mode=mode,
                precomputed=shared_gow.get("fit"),
            )
            shared_gow["fit"] = m.share_fit()
            return m
        return make

    def dense():
        from model_dense import DenseModel
        return DenseModel(documents, model_name=args.dense_model, cache_dir=args.cache_dir)

    factories = {
        "bm25_own": bm25_own,
        "vsm_own": vsm_own,
        "bm25_lib": bm25_lib,
        "vsm_lib": vsm_lib,
        "gow_graph": gow("graph"),
        "gow_binary": gow("binary"),
        "dense": dense,
    }

    selected = list(factories)
    if args.only:
        selected = [k for k in selected if k in args.only.split(",")]
    if args.skip:
        selected = [k for k in selected if k not in args.skip.split(",")]

    models = {}
    for key in selected:
        print(f"Δημιουργία μοντέλου '{key}'...")
        t0 = time.perf_counter()
        try:
            model = factories[key]()
        except Exception as exc:  # noqa: BLE001
            print(f"  !! Το '{key}' απέτυχε και παραλείπεται: {type(exc).__name__}: {exc}")
            continue
        model.build_time = time.perf_counter() - t0
        models[key] = model
        print(f"  ok ({model.build_time:.1f}s) -> {model.name}")
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", help="φάκελος με το αρχείο cfquery (ερωτήματα + qrels)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--top-k", type=int, default=1000, help="βάθος κατάταξης ανά ερώτημα")
    ap.add_argument("--k1", type=float, default=1.5)
    ap.add_argument("--b", type=float, default=0.75)
    ap.add_argument("--bm25-idf", default="lucene", choices=["lucene", "robertson"],
                    help="τύπος idf του δικού μας BM25 (το robertson ταυτίζεται με της rank_bm25)")
    ap.add_argument("--gow-window", type=int, default=4)
    ap.add_argument("--gow-b", type=float, default=0.003)
    ap.add_argument("--gow-undirected", action="store_true")
    ap.add_argument("--dense-model", default="sentence-transformers/msmarco-MiniLM-L6-v3")
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # 1) Δεδομένα: ΜΟΝΟ από την Elasticsearch (εκτός από ερωτήματα/qrels, που επιτρέπεται να είναι σε αρχείο)
    es = get_client()
    documents = load_documents(es)
    inverted_index = load_inverted_index(es)
    stats = load_corpus_stats(es)
    print(f"Φορτώθηκαν από ES: {len(documents)} έγγραφα, {len(inverted_index)} όροι, "
          f"N={stats['N']}, avgdl={stats['avgdl']:.1f}")

    queries = parse_cfquery(find_cfquery_file(args.data_dir))
    queries = {qid: q for qid, q in queries.items() if q["relevant"] and any(v > 0 for v in q["relevant"].values())}
    print(f"Ερωτήματα με τουλάχιστον ένα σχετικό έγγραφο: {len(queries)}")

    # 2) Μοντέλα
    models = build_models(args, documents, inverted_index, stats)

    # 3) Εκτέλεση + αξιολόγηση
    runs: dict[str, dict[str, list[tuple[str, float]]]] = {}
    per_query: dict[str, dict[str, dict[str, float]]] = {}
    latency: dict[str, float] = {}

    for key, model in models.items():
        runs[key], per_query[key] = {}, {}
        t0 = time.perf_counter()
        for qid, q in queries.items():
            ranking = model.search(q, top_k=args.top_k)
            runs[key][qid] = ranking
            per_query[key][qid] = evaluate_ranking([d for d, _ in ranking], q["relevant"])
        latency[key] = (time.perf_counter() - t0) / len(queries) * 1000.0

    # 4) Συγκεντρωτικός πίνακας
    summary = {
        key: {m: statistics.mean(per_query[key][qid][m] for qid in queries) for m in METRIC_NAMES}
        for key in models
    }
    width = max(len(models[k].name) for k in models) + 2
    header = f"{'Μοντέλο':<{width}}" + "".join(f"{m:>9}" for m in METRIC_NAMES) + f"{'ms/query':>10}"
    print("\n" + header)
    print("-" * len(header))
    for key in models:
        row = f"{models[key].name:<{width}}" + "".join(f"{summary[key][m]:>9.4f}" for m in METRIC_NAMES)
        print(row + f"{latency[key]:>10.2f}")

    # 5) Σύγκριση δικών μας υλοποιήσεων με βιβλιοθήκες: επικάλυψη top-10 και έλεγχος Wilcoxon
    print("\nΔικές μας υλοποιήσεις vs βιβλιοθήκες")
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None

    for own, lib in [("bm25_own", "bm25_lib"), ("vsm_own", "vsm_lib")]:
        if own not in models or lib not in models:
            continue
        jac = []
        for qid in queries:
            a = {d for d, _ in runs[own][qid][:10]}
            b = {d for d, _ in runs[lib][qid][:10]}
            jac.append(len(a & b) / len(a | b) if (a | b) else 1.0)
        line = f"  {models[own].name} vs {models[lib].name}: μέση επικάλυψη top-10 (Jaccard) = {statistics.mean(jac):.3f}"
        for metric in ("MAP", "nDCG@10"):
            x = [per_query[own][q][metric] for q in queries]
            y = [per_query[lib][q][metric] for q in queries]
            if wilcoxon is None:
                continue
            try:
                p = wilcoxon(x, y).pvalue
            except ValueError:  # όλες οι διαφορές μηδενικές -> ταυτόσημα αποτελέσματα
                p = 1.0
            line += f" | Wilcoxon {metric} p={p:.3f}"
        print(line)

    if wilcoxon is not None and len(models) > 1:
        best = max(summary, key=lambda k: summary[k]["MAP"])
        print(f"\nΈλεγχος Wilcoxon (paired, ανά ερώτημα, μετρική AP) του καλύτερου κατά MAP "
              f"({models[best].name}) απέναντι στα υπόλοιπα:")
        for key in models:
            if key == best:
                continue
            x = [per_query[best][q]["MAP"] for q in queries]
            y = [per_query[key][q]["MAP"] for q in queries]
            try:
                p = wilcoxon(x, y).pvalue
            except ValueError:
                p = 1.0
            print(f"  vs {models[key].name:<{width}} p={p:.4f}" + ("  (στατιστικά σημαντική διαφορά)" if p < 0.05 else ""))

    # 6) Αποθήκευση αποτελεσμάτων
    with open(os.path.join(args.out, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model_key", "model"] + METRIC_NAMES + ["build_s", "ms_per_query"])
        for key in models:
            w.writerow([key, models[key].name] + [f"{summary[key][m]:.4f}" for m in METRIC_NAMES]
                       + [f"{models[key].build_time:.2f}", f"{latency[key]:.2f}"])

    with open(os.path.join(args.out, "per_query.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model_key", "query_id"] + METRIC_NAMES)
        for key in models:
            for qid in queries:
                w.writerow([key, qid] + [f"{per_query[key][qid][m]:.4f}" for m in METRIC_NAMES])

    with open(os.path.join(args.out, "runs_top100.json"), "w", encoding="utf-8") as f:
        json.dump({k: {q: r[:100] for q, r in v.items()} for k, v in runs.items()}, f)

    print(f"\nΑποθηκεύτηκαν: {args.out}/summary.csv, per_query.csv, runs_top100.json")


if __name__ == "__main__":
    main()
