import hashlib
import html
import json
import re
import sys
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin, urlparse

import numpy as np
import requests

import analyze
from index import ef, PREFIX

try:
    import pymupdf as fitz
except ImportError:
    import fitz

HOST = re.compile(r"(^|\.)hsbc\.(co\.in|bank\.in)$")
UA = {"User-Agent": "Mozilla/5.0 (TnC_RAG)"}
MAX_BYTES = 25_000_000
MAX_PAGES = 150
CHUNK, OVERLAP = 1100, 200
TOP = 5
MIN_SIM = 0.45          # below this a topic is treated as absent from the document
TTL = 24 * 3600
CATS = json.load(open(Path(__file__).parent / "categories.json", encoding="utf-8"))
CACHE = Path("data/scans")
_locks = defaultdict(threading.Lock)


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


def read_pages(r):
    """Return (pages, total_pages): pages is a list of (page_no, text)."""
    if "pdf" in r.headers.get("content-type", "").lower() or r.content[:5] == b"%PDF-":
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


def embed(texts):
    v = np.array(ef(texts), dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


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


def scan_url(url, refresh=False):
    url = url.split("#")[0]
    key = hashlib.sha1(url.encode()).hexdigest()[:16]
    path = CACHE / f"{key}.json"
    with _locks[key]:
        cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if cached and not refresh and time.time() - cached["scanned_at"] < TTL:
            return cached

        r = fetch(url)
        h = hashlib.sha256(r.content).hexdigest()
        if cached and not refresh and cached["content_hash"] == h:
            cached["scanned_at"] = time.time()          # document unchanged, reuse result
            path.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
            return cached

        pages, total_pages = read_pages(r)
        name = Path(urlparse(r.url).path).stem or urlparse(r.url).hostname
        chars = sum(len(t) for _, t in pages)
        read = {"pages": len(pages), "total_pages": total_pages, "chars": chars,
                "unreadable_pages": [n for n, t in pages if len(t) < 40]}
        if chars < 500:
            return {"status": "unreadable", "url": url, "doc": name, "read": read}

        chunks = chunk_pages(pages)
        vecs = embed([c[1] for c in chunks])
        qvecs = embed([PREFIX + c["query"] for c in CATS.values()])
        jobs = []
        for (cat, c), q in zip(CATS.items(), qvecs):
            sims = vecs @ q
            order = np.argsort(-sims)[: c.get("top", TOP)]
            print(f"  {cat}: best similarity {sims[order[0]]:.2f}")
            picked = [int(i) for i in order if sims[i] >= MIN_SIM]
            if picked:
                jobs.append((cat, [{"doc": name, "page": chunks[i][0], "type": "prose",
                                    "text": chunks[i][1]} for i in picked]))

        flags, dropped, failed = [], 0, []
        with ThreadPoolExecutor(max_workers=4) as ex:
            futures = [(job[0], ex.submit(work, job)) for job in jobs]
        for cat, fut in futures:
            try:
                f, d = fut.result()
                flags += f
                dropped += d
            except Exception as e:
                print(f"  failed {cat}: {e}")
                failed.append(cat)

        flags = analyze.dedupe(flags)
        flags.sort(key=lambda f: analyze.RANK[f["severity"]])
        sev = Counter(f["severity"] for f in flags)
        status = analyze.status(flags)
        if failed and status == "green":
            status = "incomplete"          # never show green when a topic could not be checked
        starters = []
        for f in flags:
            s = CATS[f["category"]].get("starter")
            if s and s not in starters:
                starters.append(s)
        result = {"url": url, "doc": name, "status": status,
                  "counts": {k: sev.get(k, 0) for k in ("critical", "notable", "info")},
                  "flags": flags, "starters": starters[:3], "failed": failed,
                  "read": read, "dropped": dropped, "model": analyze.MODEL,
                  "prompt_version": analyze.PROMPT_VERSION, "content_hash": h,
                  "scanned_at": time.time()}
        if not failed:
            CACHE.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    d = scan_url(sys.argv[1], refresh=True)
    print(d["status"], d.get("counts"), d.get("read"))
    for f in d.get("flags", []):
        print(f["severity"], "|", f["headline"])