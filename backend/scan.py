import copy
import hashlib
import html
import json
import re
import sys
import threading
import time
import traceback
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urljoin, urlparse

import numpy as np
import requests

import analyze
import highlight
from extract import extract, apply_overrides
from index import ef, PREFIX, prose_chunks

try:
    import pymupdf as fitz
except ImportError:
    import fitz

HOST = re.compile(r"(^|\.)hsbc\.(co\.in|bank\.in)$")
UA = {"User-Agent": "Mozilla/5.0 (TnC_RAG)"}
MAX_BYTES = 25_000_000
MAX_PAGES = 150
CHUNK, OVERLAP = 1100, 200
TOP = 4
TABLE_TOP = 6       # extra table rows for topics with "tables" set
REL = 0.10          # keep only chunks close to the best match for the topic
MIN_SIM = 0.45      # below this a topic is treated as absent from the document
FOLLOW_SIM = 0.50   # a suggested question must match the document at least this well
TTL = 24 * 3600
PIPELINE = 4        # bump when extraction or prompts change
CATS = json.load(open(Path(__file__).parent / "categories.json", encoding="utf-8"))
CACHE = Path("data/scans")
JOBS = {}
_guard = threading.RLock()


def canon(url):
    p = urlparse(url.split("#")[0])
    host = (p.hostname or "").removeprefix("www.")
    return f"{p.scheme}://{host}{p.path}" + (f"?{p.query}" if p.query else "")


def key_of(url):
    return hashlib.sha1(canon(url).encode()).hexdigest()[:16]


def fetch(url):
    for _ in range(4):
        p = urlparse(url)
        if p.scheme not in ("http", "https") or not HOST.search(p.hostname or ""):
            raise ValueError("Only HSBC India pages can be scanned.")
        r = requests.get(url, headers=UA, timeout=25, allow_redirects=False)
        if r.is_redirect:
            url = urljoin(url, r.headers["location"])
            continue
        r.raise_for_status()
        if len(r.content) > MAX_BYTES:
            raise ValueError("Document is too large to scan.")
        return r
    raise ValueError("Too many redirects.")


def clean(t):
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"`(?=\s?\d)", "₹", t)      # HSBC PDFs write the rupee sign as a backtick
    return " ".join(t.split())


def is_pdf(r):
    return "pdf" in r.headers.get("content-type", "").lower() or r.content[:5] == b"%PDF-"


def read_pages(r):
    """Return (pages, total_pages): pages is a list of (page_no, text)."""
    if is_pdf(r):
        doc = fitz.open(stream=r.content, filetype="pdf")
        pages = [(i + 1, clean(p.get_text())) for i, p in enumerate(doc) if i < MAX_PAGES]
        return pages, len(doc)
    text = re.sub(r"<(script|style|noscript)[\s\S]*?</\1>", " ", r.text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return [(1, clean(html.unescape(text)))], 1


def chunk_pages(pages):
    out = []
    for n, t in pages:
        i = 0
        while i < len(t):
            end = min(i + CHUNK, len(t))
            if end < len(t):
                cut = t.rfind(". ", i + CHUNK // 2, end)
                if cut != -1:
                    end = cut + 1
            piece = t[i:end].strip()
            if len(piece) > 40:
                out.append((n, piece))
            if end >= len(t):
                break
            i = max(end - OVERLAP, i + 1)
    return out


def make_chunks(r, pages, name):
    """Return (chunks, table_row_texts). PDFs use the table extractor, one row per chunk."""
    if is_pdf(r):
        try:
            prose, rows = extract(r.content, MAX_PAGES)
            apply_overrides(name, rows)
            table = [(x["page"], x["text"]) for x in rows if x["kind"] == "terms" and not x["warn"]]
            chunks = [(p, t) for t, p in prose_chunks(prose)] + table
            if chunks:
                return chunks, {t for _, t in table}
        except Exception:
            traceback.print_exc()
            print("  table extraction failed, using plain text")
    return chunk_pages(pages), set()


def embed(texts):
    v = np.array(ef(texts), dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# ---------- saved document (text + vectors), used by chat ----------

def save_doc(key, url, name, chunks, vecs, topics):
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / f"{key}.npy", vecs)
    (CACHE / f"{key}.doc.json").write_text(
        json.dumps({"url": url, "doc": name, "chunks": [[p, t] for p, t in chunks], "topics": topics},
                   ensure_ascii=False), encoding="utf-8")


def doc_ok(key):
    return (CACHE / f"{key}.doc.json").exists() and (CACHE / f"{key}.npy").exists()


def load_doc(url):
    key = key_of(url)
    if not doc_ok(key):
        return None
    d = json.loads((CACHE / f"{key}.doc.json").read_text(encoding="utf-8"))
    d["vecs"] = np.load(CACHE / f"{key}.npy")
    return d


def search_doc(doc, query, top=10):
    q = embed([PREFIX + query])[0]
    sims = doc["vecs"] @ q
    out, seen = [], set()
    for i in np.argsort(-sims)[: top * 2]:
        page, text = doc["chunks"][int(i)]
        k = re.sub(r"[^a-z0-9]", "", text.lower())[:100]
        if k in seen:
            continue
        seen.add(k)
        out.append({"doc": doc["doc"], "page": page, "type": "prose", "text": text})
        if len(out) == top:
            break
    return out


def filter_questions(doc, questions):
    """Keep only suggested questions that this document can actually answer."""
    if not questions:
        return []
    qv = embed([PREFIX + q for q in questions])
    best = (qv @ doc["vecs"].T).max(axis=1)
    return [q for q, s in zip(questions, best) if s >= FOLLOW_SIM]


# ---------- scanning ----------

def starters_for(flags, topics):
    out = []
    for f in flags:
        s = CATS.get(f["category"], {}).get("starter")
        if s and s not in out:
            out.append(s)
    for t in topics:
        if t["starter"] and t["starter"] not in out:
            out.append(t["starter"])
    return out[:3]


def snapshot(job):
    s = {k: v for k, v in job.items() if k != "raw"}
    flags = analyze.dedupe(copy.deepcopy(job.get("raw", [])))
    flags.sort(key=lambda f: analyze.RANK[f["severity"]])
    sev = Counter(f["severity"] for f in flags)
    s["flags"] = flags
    s["counts"] = {k: sev.get(k, 0) for k in ("critical", "notable", "info")}
    s["starters"] = starters_for(flags, job.get("topics", []))
    return s


def work(job):
    cat, chunks = job
    flags, dropped = [], 0
    for f in analyze.ask(cat, chunks, strict=True):
        ok, _ = analyze.check(f, chunks)
        if ok:
            ok["category"] = cat
            flags.append(ok)
        else:
            dropped += 1
    return flags, dropped


def prepare(chunks, table, name):
    vecs = embed([c[1] for c in chunks])
    qvecs = embed([PREFIX + c["query"] for c in CATS.values()])
    jobs, topics = [], []
    for (cat, c), q in zip(CATS.items(), qvecs):
        sims = vecs @ q
        ranked = [int(i) for i in np.argsort(-sims)]
        order = ranked[: c.get("top", TOP)]
        best = float(sims[ranked[0]])
        print(f"  {cat}: best similarity {best:.2f}")
        if best >= MIN_SIM:
            topics.append({"cat": cat, "starter": c.get("starter", ""), "sim": round(best, 3)})
        picked = [i for i in order if sims[i] >= MIN_SIM and sims[i] >= best - REL]
        if c.get("tables"):
            # short table rows score lower, so they only need to pass MIN_SIM
            picked += [i for i in ranked
                       if i not in picked and chunks[i][1] in table and sims[i] >= MIN_SIM][:TABLE_TOP]
        if picked:
            jobs.append((cat, [{"doc": name, "page": chunks[i][0], "type": "prose",
                                "text": chunks[i][1]} for i in picked]))
    topics.sort(key=lambda t: -t["sim"])
    return vecs, topics, jobs


def final(key, result):
    result["final"] = True
    with _guard:
        JOBS[key] = result


def add_highlight(result, chunks, name):
    done, found = highlight.find(result.get("flags", []), chunks, name)
    if done:                      # a failed call leaves no key, so it is retried next time
        result["highlight"] = found


def run(key, url, cached, refresh):
    job = JOBS[key]
    try:
        r = fetch(url)
        h = hashlib.sha256(r.content).hexdigest()
        pages, total_pages = read_pages(r)
        name = Path(urlparse(r.url).path).stem or urlparse(r.url).hostname
        chars = sum(len(t) for _, t in pages)
        read = {"pages": len(pages), "total_pages": total_pages, "chars": chars,
                "unreadable_pages": [n for n, t in pages if len(t) < 40]}
        with _guard:
            job["doc"], job["read"] = name, read
        if chars < 500:
            final(key, {"status": "unreadable", "url": url, "doc": name, "read": read,
                        "scanned_at": time.time()})
            return

        chunks, table = make_chunks(r, pages, name)
        vecs, topics, jobs = prepare(chunks, table, name)
        save_doc(key, url, name, chunks, vecs, topics)

        if (cached and cached.get("pipeline") == PIPELINE
                and cached.get("content_hash") == h and not refresh):
            if "highlight" not in cached:
                add_highlight(cached, chunks, name)
            cached["scanned_at"] = time.time()          # document unchanged: reuse the flags
            cached["starters"] = starters_for(cached.get("flags", []), topics)
            (CACHE / f"{key}.json").write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
            final(key, cached)
            return

        with _guard:
            job["topics"] = topics
            job["progress"] = {"done": 0, "total": len(jobs)}
        with ThreadPoolExecutor(max_workers=analyze.WORKERS) as ex:
            futs = {ex.submit(work, j): j[0] for j in jobs}
            for fut in as_completed(futs):
                cat = futs[fut]
                try:
                    f, d = fut.result()
                    with _guard:
                        job["raw"] += f
                        job["dropped"] += d
                except Exception as e:
                    print(f"  failed {cat}: {e}")
                    with _guard:
                        job["failed"].append(cat)
                with _guard:
                    job["progress"]["done"] += 1

        with _guard:
            result = snapshot(job)
        status = analyze.status(result["flags"])
        if job["failed"] and status == "green":
            status = "incomplete"          # never show green when a topic could not be checked
        result.update({"status": status, "model": analyze.MODEL, "prompt_version": analyze.PROMPT_VERSION,
                       "content_hash": h, "pipeline": PIPELINE, "scanned_at": time.time()})
        add_highlight(result, chunks, name)
        if not job["failed"]:
            (CACHE / f"{key}.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        final(key, result)
    except ValueError as e:
        final(key, {"status": "error", "message": str(e), "url": url, "scanned_at": time.time()})
    except Exception:
        traceback.print_exc()
        final(key, {"status": "error", "message": "Could not scan this page.", "url": url,
                    "scanned_at": time.time()})


def scan_url(url, refresh=False):
    """Return the current state at once. A slow scan runs in the background; call again to see progress."""
    url = url.split("#")[0]
    key = key_of(url)
    with _guard:
        job = JOBS.get(key)
        if job and job["status"] == "scanning":
            return snapshot(job)
        if job and job.get("final") and not refresh and time.time() - job["scanned_at"] < 30:
            return job
        path = CACHE / f"{key}.json"
        cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if (cached and cached.get("pipeline") == PIPELINE and "highlight" in cached and not refresh
                and doc_ok(key) and time.time() - cached["scanned_at"] < TTL):
            return cached
        JOBS[key] = {"status": "scanning", "url": url, "doc": "", "progress": {"done": 0, "total": 0},
                     "read": None, "topics": [], "raw": [], "dropped": 0, "failed": [],
                     "scanned_at": time.time()}
        threading.Thread(target=run, args=(key, url, cached, refresh), daemon=True).start()
        return snapshot(JOBS[key])


def scan_wait(url, refresh=False):
    d = scan_url(url, refresh)
    while d["status"] == "scanning":
        time.sleep(2)
        d = scan_url(url)
    return d


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "--warm":
        urls = [u.strip() for u in open("data/warm_urls.txt", encoding="utf-8")
                if u.strip() and not u.startswith("#")]
        for u in urls:
            d = scan_wait(u)
            print(d["status"], d.get("counts"), u)
    else:
        d = scan_wait(sys.argv[1], refresh=True)
        print(d["status"], d.get("counts"), d.get("read"))
        for f in d.get("flags", []):
            print(f["severity"], "|", f["headline"])
        print("highlight:", (d.get("highlight") or {}).get("line"))