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


@app.post("/scan")
def scan_page(body: Scan):
    try:
        return scan.scan_url(body.url.strip(), body.refresh)
    except ValueError as e:
        return {"status": "error", "message": str(e)}
    except Exception:
        traceback.print_exc()
        return {"status": "error", "message": "Could not scan this page."}


@app.post("/chat")
def ask(body: Ask):
    q = body.question.strip()[:500]
    if not q or chat.SMALL_TALK.match(q):
        return {"answer": chat.HELLO, "sources": [], "followups": chat.STARTERS}
    history = [(h[0], h[1]) for h in body.history[-6:] if len(h) == 2]
    asked = [t for who, t in history if who == "User"]
    standalone, query = chat.prepare(q, history)
    chunks = chat.search(query)
    ans, used, followups = chat.answer(standalone, chunks, asked)
    sources, seen = [], set()
    for i in used:
        s = (chunks[i]["doc"], chunks[i]["page"])
        if s not in seen:
            seen.add(s)
            sources.append({"doc": s[0], "page": s[1]})
    return {"answer": ans, "sources": sources[:3], "followups": followups}