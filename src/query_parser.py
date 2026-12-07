import os
import re
from preprocessing import preprocess_text


def find_cfquery_file(data_dir: str = "data") -> str:
    direct = os.path.join(data_dir, "cfquery")
    if os.path.isfile(direct):
        return direct
    for root, _, files in os.walk(data_dir):
        for fname in files:
            if "cfquery" in fname.lower() or "query" in fname.lower():
                return os.path.join(root, fname)
    raise FileNotFoundError(f"Δεν βρέθηκε αρχείο ερωτημάτων μέσα στο '{data_dir}'.")


def parse_cfquery(filepath: str) -> dict[str, dict]:
    """
    Επιστρέφει λεξικό:
    {
        query_id: {
            "query_id": str,
            "raw_text": str,
            "tokens": list[str],
            "relevant": dict[str, int],  # doc_id -> relevance score
        }
    }
    """
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    blocks = re.split(r"\n(?=QN\s+)", content.strip())
    queries: dict[str, dict] = {}

    for block in blocks:
        qn_match = re.search(r"^QN\s+(\S+)", block, re.MULTILINE)
        if not qn_match:
            continue

        qid = qn_match.group(1).strip()
        fields: dict[str, str] = {}
        current_tag: str | None = None

        for line in block.split("\n"):
            if (
                len(line) >= 2
                and line[:2].isupper()
                and (len(line) == 2 or line[2] in (" ", "\t"))
            ):
                current_tag = line[:2]
                fields[current_tag] = line[2:].strip()
            elif current_tag and (line.startswith("   ") or line.startswith("\t")):
                fields[current_tag] += " " + line.strip()

        raw_query = fields.get("QU", "").strip()
        tokens = preprocess_text(raw_query)

        nr_text = fields.get("NR", "")
        nums = re.findall(r"\d+", nr_text)
        relevant: dict[str, int] = {}

        if len(nums) >= 2 and len(nums) % 2 == 0:
            for i in range(0, len(nums), 2):
                doc_id = str(int(nums[i])) if nums[i].isdigit() else nums[i]
                rel_score = int(nums[i + 1])
                relevant[nums[i]] = rel_score
                relevant[doc_id] = rel_score
        else:
            for n in nums:
                relevant[n] = 1
                relevant[str(int(n))] = 1

        queries[qid] = {
            "query_id": qid,
            "raw_text": raw_query,
            "tokens": tokens,
            "relevant": relevant,
        }

    return queries


if __name__ == "__main__":
    qpath = find_cfquery_file("data")
    parsed = parse_cfquery(qpath)
    print(f"Αρχείο: {qpath}")
    print(f"Πλήθος ερωτημάτων: {len(parsed)}")
    first_qid = next(iter(parsed))
    print(f"Παράδειγμα ερωτήματος [{first_qid}]: {parsed[first_qid]['raw_text']}")
    print(f"Tokens: {parsed[first_qid]['tokens']}")
    print(f"Πλήθος εγγραφών στο relevant map: {len(parsed[first_qid]['relevant'])}")