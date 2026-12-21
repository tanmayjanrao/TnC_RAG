import json
import re
import sys
from pathlib import Path

from index import db, ef, PREFIX, BANK

TOP = 4
CATEGORIES = json.load(open(Path(__file__).parent / "categories.json", encoding="utf-8"))


def key(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())[:100]


def search(col, query, kind, bank):
    where = {"$and": [{"type": kind}, {"bank": bank}]}
    res = col.query(query_texts=[PREFIX + query], n_results=20, where=where)
    return zip(res["documents"][0], res["metadatas"][0])


def retrieve(query, with_terms, bank, top=TOP):
    col = db.get_collection("hsbc", embedding_function=ef)
    kinds = ["term", "prose"] if with_terms else ["prose"]
    seen, out = set(), []
    for kind in kinds:
        count = 0
        for text, m in search(col, query, kind, bank):
            if key(text) in seen:
                continue
            seen.add(key(text))
            out.append({"doc": m["doc"], "page": m["page"], "type": m["type"], "text": text})
            count += 1
            if count == top:
                break
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    bank = sys.argv[1] if len(sys.argv) > 1 else BANK
    result = {}
    for cat, c in CATEGORIES.items():
        result[cat] = retrieve(c["query"], c["tables"], bank, c.get("top", TOP))
        print(f"\n##### {cat}")
        for r in result[cat]:
            print(f"[{r['doc']} p{r['page']} {r['type']}] {r['text'][:200]}")
    with open("data/retrieved.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)