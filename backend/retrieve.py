import json
import re
import sys

from index import db, ef, PREFIX

TOP = 4
TABLE_CATEGORIES = {"fees_and_charges", "interest_rates"}

QUERIES = {
    "fees_and_charges": "fees and charges payable by the customer such as late payment fee, annual fee, joining fee and cheque return charge",
    "interest_rates": "interest rate or finance charge on the outstanding balance and when the bank can change the rate",
    "change_of_terms": "bank may change the terms and conditions or fees at its discretion and the notice period given to the customer",
    "closure_and_freezing": "bank may close, suspend, block or freeze the account or card and the circumstances for doing so",
    "unauthorized_transactions": "customer liability for unauthorized electronic transactions and the number of days to report them to the bank",
    "data_sharing": "bank may share customer information or data with third parties, affiliates or credit bureaus",
    "complaints_and_disputes": "complaint or dispute resolution timelines and escalation to the banking ombudsman",
    "minimum_balance": "minimum balance requirement and the charges for not maintaining it",
}


def key(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())[:100]


def search(col, query, kind):
    res = col.query(query_texts=[PREFIX + query], n_results=20, where={"type": kind})
    return zip(res["documents"][0], res["metadatas"][0])


def retrieve(query, with_terms):
    col = db.get_collection("hsbc", embedding_function=ef)
    kinds = ["term", "prose"] if with_terms else ["prose"]
    seen, out = set(), []
    for kind in kinds:
        count = 0
        for text, m in search(col, query, kind):
            if key(text) in seen:
                continue
            seen.add(key(text))
            out.append({"doc": m["doc"], "page": m["page"], "type": m["type"], "text": text})
            count += 1
            if count == TOP:
                break
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    result = {}
    for cat, q in QUERIES.items():
        result[cat] = retrieve(q, cat in TABLE_CATEGORIES)
        print(f"\n##### {cat}")
        for r in result[cat]:
            print(f"[{r['doc']} p{r['page']} {r['type']}] {r['text'][:200]}")
    with open("data/retrieved.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)