import glob
import json
import re
import sys

import chromadb
from chromadb.utils import embedding_functions

BANK = "hsbc_in"
CLAUSE = re.compile(r"^\d+(\.\d+)*[.)]?\s")
MAX_CHARS = 1200
OVERLAP = 250
PREFIX = "Represent this sentence for searching relevant passages: "

ef = embedding_functions.SentenceTransformerEmbeddingFunction("BAAI/bge-base-en-v1.5")
db = chromadb.PersistentClient("data/chroma")


def prose_chunks(blocks):
    """Merge text blocks into clause-sized chunks: (text, page).
    A chunk cut for size starts with the tail of the previous one, so no sentence is lost."""
    chunks, text, page, tail = [], "", 0, ""
    for b in blocks:
        t = b["text"]
        if len(t) < 20:
            continue
        if text and (CLAUSE.match(t) or len(text) + len(t) > MAX_CHARS):
            chunks.append((text.strip(), page))
            tail = "" if CLAUSE.match(t) else text[-OVERLAP:].split(" ", 1)[-1]
            text = ""
        if not text:
            page = b["page"]
            text = tail
            tail = ""
        text += " " + t
    if text:
        chunks.append((text.strip(), page))
    return chunks


def build():
    try:
        db.delete_collection("hsbc")
    except Exception:
        pass
    col = db.create_collection("hsbc", embedding_function=ef, metadata={"hnsw:space": "cosine"})
    for path in sorted(glob.glob("data/extracted/*.json")):
        d = json.load(open(path, encoding="utf-8"))
        ids, docs, metas = [], [], []
        for i, (text, page) in enumerate(prose_chunks(d["prose"])):
            ids.append(f"{BANK}-{d['doc']}-p{i}")
            docs.append(text)
            metas.append({"bank": BANK, "doc": d["doc"], "page": page, "type": "prose"})
        for i, r in enumerate(d["rows"]):
            if r["kind"] != "terms" or r["warn"]:
                continue
            ids.append(f"{BANK}-{d['doc']}-t{i}")
            docs.append(r["text"])
            metas.append({"bank": BANK, "doc": d["doc"], "page": r["page"], "type": "term",
                          "source": r["source"]})
        for s in range(0, len(ids), 500):
            col.add(ids=ids[s:s + 500], documents=docs[s:s + 500], metadatas=metas[s:s + 500])
        print(f"{d['doc']}: {len(ids)} chunks")


def query(q):
    col = db.get_collection("hsbc", embedding_function=ef)
    res = col.query(query_texts=[PREFIX + q], n_results=10)
    for doc, m in zip(res["documents"][0], res["metadatas"][0]):
        print(f"\n[{m['doc']} p{m['page']} {m['type']}] {doc[:300]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1:
        query(" ".join(sys.argv[1:]))
    else:
        build()