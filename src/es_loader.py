"""
Φόρτωση δεδομένων από την Elasticsearch.

Σύμφωνα με την εκφώνηση, η Elasticsearch είναι η κοινή πηγή δεδομένων (έγγραφα + ευρετήριο)
για όλα τα μοντέλα. Τα αρχεία της συλλογής διαβάζονται ΜΟΝΟ στο indexing.py.
Όλα τα μοντέλα του Ερωτήματος 2 παίρνουν τα δεδομένα τους από τις συναρτήσεις αυτού του αρχείου.
"""
from elasticsearch import Elasticsearch, helpers

from indexing import DOCS_INDEX, ES_URL, INV_INDEX, STATS_INDEX


def get_client(url: str = ES_URL) -> Elasticsearch:
    es = Elasticsearch(url)
    if not es.ping():
        raise RuntimeError(f"Δεν είναι δυνατή η σύνδεση στην Elasticsearch στο {url}")
    return es


def load_documents(es: Elasticsearch) -> dict[str, str]:
    """Επιστρέφω {doc_id: full_text} (τίτλος + περίληψη) από το index των εγγράφων."""
    docs: dict[str, str] = {}
    for hit in helpers.scan(es, index=DOCS_INDEX, query={"query": {"match_all": {}}}):
        src = hit["_source"]
        docs[str(src["doc_id"])] = src.get("full_text", "")
    # Ταξινομώ για αναπαραγώγιμη σειρά (και σταθερό tie-breaking στα rankings)
    return dict(sorted(docs.items()))


def load_inverted_index(es: Elasticsearch) -> dict[str, dict[str, int]]:
    """Επιστρέφω το ανεστραμμένο ευρετήριο {term: {doc_id: tf}} από το index των postings."""
    index: dict[str, dict[str, int]] = {}
    for hit in helpers.scan(es, index=INV_INDEX, query={"query": {"match_all": {}}}):
        src = hit["_source"]
        index[src["term"]] = {str(d): int(tf) for d, tf in src["postings"].items()}
    return index


def load_corpus_stats(es: Elasticsearch) -> dict:
    """Επιστρέφω {'N': int, 'avgdl': float, 'doc_lengths': {doc_id: int}}."""
    src = es.get(index=STATS_INDEX, id="global")["_source"]
    return {
        "N": int(src["N"]),
        "avgdl": float(src["avgdl"]),
        "doc_lengths": {str(d): int(l) for d, l in src["doc_lengths"].items()},
    }
