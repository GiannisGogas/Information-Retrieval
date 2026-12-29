import glob
import os
import re
from collections import defaultdict
from elasticsearch import Elasticsearch, helpers
from elasticsearch.helpers import BulkIndexError
from preprocessing import preprocess_text

ES_URL = "http://localhost:9200"
DOCS_INDEX = "cf_documents"
INV_INDEX = "cf_inverted_index"
STATS_INDEX = "cf_corpus_stats"


def parse_cf_documents(data_dir: str) -> list[dict]:
    documents = []
    filepaths = sorted(glob.glob(os.path.join(data_dir, "cf7[4-9]")))

    for filepath in filepaths:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        records = re.split(r"\n(?=PN\s)", content.strip())
        for rec in records:
            rn_match = re.search(r"^RN\s+(\d+)", rec, re.MULTILINE)
            if not rn_match:
                continue

            doc_id = rn_match.group(1).strip()
            fields: dict[str, str] = {}
            current_tag: str | None = None

            for line in rec.split("\n"):
                if (
                    len(line) >= 2
                    and line[:2].isupper()
                    and (len(line) == 2 or line[2] in (" ", "\t"))
                ):
                    current_tag = line[:2]
                    fields[current_tag] = line[2:].strip()
                elif current_tag and (line.startswith("   ") or line.startswith("\t")):
                    fields[current_tag] += " " + line.strip()

            title = fields.get("TI", "")
            abstract = fields.get("AB", fields.get("EX", ""))
            full_text = f"{title} {abstract}".strip()

            documents.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "abstract": abstract,
                    "full_text": full_text,
                }
            )

    return documents


def recreate_index(es: Elasticsearch, index_name: str, mappings: dict | None = None):
    if es.indices.exists(index=index_name):
        es.indices.delete(index=index_name)
    if mappings:
        es.indices.create(index=index_name, mappings=mappings)
    else:
        es.indices.create(index=index_name)


def index_documents(es: Elasticsearch, documents: list[dict]):
    recreate_index(es, DOCS_INDEX)
    actions = [
        {
            "_index": DOCS_INDEX,
            "_id": str(doc["doc_id"]),
            "_source": {
                **doc,
                "doc_id": str(doc["doc_id"]),
            },
        }
        for doc in documents
    ]
    try:
        helpers.bulk(es, actions, chunk_size=500, request_timeout=60)
    except BulkIndexError as exc:
        print(f"Σφάλμα bulk στο '{DOCS_INDEX}': {len(exc.errors)} εγγραφές απέτυχαν.")
        print("Πρώτο σφάλμα:", exc.errors[0])
        raise

    es.indices.refresh(index=DOCS_INDEX)
    print(f"Αποθηκεύτηκαν {len(documents)} έγγραφα στο '{DOCS_INDEX}'.")


def build_inverted_index_from_es(es: Elasticsearch):
    # Ανάκτηση όλων των εγγράφων αποκλειστικά από την Elasticsearch μέσω scan
    inverted_index: dict[str, dict[str, int]] = defaultdict(dict)
    doc_lengths: dict[str, int] = {}

    for hit in helpers.scan(
        es,
        index=DOCS_INDEX,
        query={"query": {"match_all": {}}},
        request_timeout=60,
    ):
        doc = hit["_source"]
        doc_id = str(doc["doc_id"])
        tokens = preprocess_text(doc.get("full_text", ""))

        doc_lengths[doc_id] = len(tokens)
        for token in tokens:
            inverted_index[token][doc_id] = inverted_index[token].get(doc_id, 0) + 1

    total_docs = len(doc_lengths)
    avgdl = sum(doc_lengths.values()) / total_docs if total_docs > 0 else 0.0

    inv_mappings = {
        "properties": {
            "term": {"type": "keyword"},
            "df": {"type": "integer"},
            "postings": {"type": "object", "enabled": False},
        }
    }
    recreate_index(es, INV_INDEX, mappings=inv_mappings)

    inv_actions = []
    skipped_terms = 0
    for term, postings in inverted_index.items():
        if len(term.encode("utf-8")) > 512:
            skipped_terms += 1
            continue
        inv_actions.append(
            {
                "_index": INV_INDEX,
                "_id": term,
                "_source": {
                    "term": term,
                    "df": len(postings),
                    "postings": postings,
                },
            }
        )

    try:
        helpers.bulk(es, inv_actions, chunk_size=1000, request_timeout=120)
    except BulkIndexError as exc:
        print(f"Σφάλμα bulk στο '{INV_INDEX}': {len(exc.errors)} εγγραφές απέτυχαν.")
        print("Πρώτο σφάλμα:", exc.errors[0])
        raise

    es.indices.refresh(index=INV_INDEX)

    stats_mappings = {
        "properties": {
            "N": {"type": "integer"},
            "avgdl": {"type": "float"},
            "doc_lengths": {"type": "object", "enabled": False},
        }
    }
    recreate_index(es, STATS_INDEX, mappings=stats_mappings)
    es.index(
        index=STATS_INDEX,
        id="global",
        document={
            "N": total_docs,
            "avgdl": avgdl,
            "doc_lengths": doc_lengths,
        },
    )
    es.indices.refresh(index=STATS_INDEX)

    msg = (
        f"Ολοκληρώθηκε το '{INV_INDEX}' με {len(inv_actions)} όρους "
        f"και το '{STATS_INDEX}' (N={total_docs}, avgdl={avgdl:.2f})."
    )
    if skipped_terms:
        msg += f" (Παραλείφθηκαν {skipped_terms} όροι >512 bytes)."
    print(msg)


if __name__ == "__main__":
    es_client = Elasticsearch(ES_URL)
    if not es_client.ping():
        raise RuntimeError(
            "Δεν είναι δυνατή η σύνδεση στην Elasticsearch στο http://localhost:9200"
        )

    docs = parse_cf_documents("data")
    print(f"Διαβάστηκαν {len(docs)} έγγραφα από τα αρχεία.")
    index_documents(es_client, docs)
    build_inverted_index_from_es(es_client)