import traceback

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import chat
import scan

app = FastAPI(title="TnC_RAG")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Scan(BaseModel):
    url: str
    refresh: bool = False


class Ask(BaseModel):
    question: str
    history: list[list[str]] = []
    url: str = ""
    scope: str = "document"      # "document" = only the page the user is on, "all" = every HSBC document


@app.post("/scan")
def scan_page(body: Scan):
    try:
        return scan.scan_url(body.url.strip(), body.refresh)
    except Exception:
        traceback.print_exc()
        return {"status": "error", "message": "Could not scan this page."}


@app.post("/chat")
def ask(body: Ask):
    q = body.question.strip()[:500]
    doc = scan.load_doc(body.url) if body.url and body.scope == "document" else None
    pool = [t["starter"] for t in doc["topics"] if t["starter"]] if doc else chat.STARTERS
    scope = "document" if doc else "all"
    if not q or chat.SMALL_TALK.match(q):
        return {"answer": chat.HELLO, "sources": [], "followups": pool[:3], "scope": scope}

    history = [(h[0], h[1]) for h in body.history[-6:] if len(h) == 2]
    asked = [t for who, t in history if who == "User"]
    standalone, query = chat.prepare(q, history)
    chunks = scan.search_doc(doc, query) if doc else chat.search(query)
    ans, used, followups = chat.answer(standalone, chunks, asked, pool,
                                       chat.NOT_FOUND_DOC if doc else chat.NOT_FOUND)
    if doc:
        followups = scan.filter_questions(doc, followups)
        seen = {a.lower() for a in asked} | {q.lower()}
        for s in pool:
            if len(followups) >= 3:
                break
            if s.lower() not in seen and s not in followups:
                followups.append(s)

    sources, seen_src = [], set()
    for i in used:
        s = (chunks[i]["doc"], chunks[i]["page"])
        if s not in seen_src:
            seen_src.add(s)
            sources.append({"doc": s[0], "page": s[1]})
    return {"answer": ans, "sources": sources[:3], "followups": followups[:3], "scope": scope,
            "offer_all": bool(doc) and ans == chat.NOT_FOUND_DOC}