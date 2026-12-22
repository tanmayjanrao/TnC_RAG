import json
import os
import re
import sys
import time
import threading
from collections import deque

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BANK = "hsbc_in"
PROMPT_VERSION = "v2"
RANK = {"critical": 0, "notable": 1, "info": 2}

client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ["LLM_BASE_URL"])
MODEL = os.environ["LLM_MODEL"]
REASONING = os.environ.get("LLM_REASONING")


TPM = int(os.environ.get("LLM_TPM", "7000"))        # tokens per minute budget, 0 = no limit
WORKERS = int(os.environ.get("LLM_WORKERS", "1"))   # parallel calls during a scan
_win, _lock = deque(), threading.Lock()


def _wait(tokens):
    """Block until this call fits inside the per-minute token budget."""
    if not TPM:
        return
    while True:
        with _lock:
            now = time.time()
            while _win and now - _win[0][0] > 60:
                _win.popleft()
            if not _win or sum(t for _, t in _win) + tokens <= TPM:
                _win.append((now, tokens))
                return
            pause = 60 - (now - _win[0][0]) + 0.5
        time.sleep(max(pause, 1))


def _retry_after(e):
    m = re.search(r"try again in ([\d.]+)(ms|s)", str(e))
    if not m:
        return 2
    v = float(m.group(1))
    return (v / 1000 if m.group(2) == "ms" else v) + 1

SYSTEM = """You help bank customers understand legal documents. You get numbered chunks (C1, C2, ...) from a bank's documents for ONE topic.

Return JSON only: {"flags": [ ... ]}. Each flag:
- "chunks": list of chunk ids that contain this same clause
- "severity": "critical" (customer can lose money or rights, e.g. large liability, bank acts without notice), "notable" (fees, interest rates, notice periods, deadlines), or "info" (useful to know, low risk)
- "headline": short, starts with the key number if the clause has one, e.g. "Rs 1,200 maximum late fee per month"
- "summary": 1-2 plain-English sentences
- "quote": text copied EXACTLY, character for character, from ONE chunk. Keep it short (one sentence or one table value)
- "figures": the numbers or amounts that appear in the quote

Rules:
- Every number in headline and figures must appear in the quote. Never estimate or calculate.
- Numbers in the summary must appear in the chunk. Never estimate or calculate.
- The quote must contain every number used in the headline. For a fee, quote the amounts themselves, not only the fee name.
- One flag per distinct clause. If the same clause appears in several chunks, list all of them in "chunks" and quote once.
- Skip chunks that do not really match the topic. If nothing matches, return {"flags": []}.
- Skip definitions, procedures and housekeeping (what a term means, returning cards, and so on). Flag only clauses about money, deadlines, liability, customer rights or data use.
- A "(applies to: ...)" note lists the products a value covers. It is not part of the quote.
- Do not give advice. Describe what the document says.
- If a rule has several cases or time windows (for example different reporting deadlines, or different outcomes depending on who is at fault), state every case that appears in the excerpts. Do not turn a condition that earns a benefit into an obligation.

"""


def collapse(text):
    """Table rows repeat one value for many cards. Show each value once."""
    parts = text.split(" | ")
    if len(parts) < 3:
        return text
    groups = {}
    for p in parts[1:]:
        name, sep, val = p.partition(": ")
        if not sep:
            return text
        k = re.sub(r"[^a-z0-9₹%.]", "", val.lower())
        groups.setdefault(k, [val.strip(), []])[1].append(name)
    if len(groups) == len(parts) - 1:
        return text
    return " | ".join([parts[0]] + [f"{v} (applies to: {', '.join(n)})" for v, n in groups.values()])


def norm(s):
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'),
                 ("–", "-"), ("—", "-"), ("‑", "-")):
        s = s.replace(a, b)
    return " ".join(s.split()).lower()


def numbers(s):
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", s)}


def ask(category, chunks, strict=False):
    body = "\n\n".join(f"C{i + 1} [{c['type']}]: {collapse(c['text'])}" for i, c in enumerate(chunks))
    kwargs = {"extra_body": {"reasoning_effort": REASONING}} if REASONING else {}
    tokens = (len(SYSTEM) + len(body)) // 3 + 800
    for attempt in range(3):
        _wait(tokens)
        try:
            r = client.chat.completions.create(
                model=MODEL, temperature=0, max_tokens=3000,
                response_format={"type": "json_object"}, **kwargs,
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": f"Topic: {category}\n\n{body}"}])
            return json.loads(r.choices[0].message.content)["flags"]
        except Exception as e:
            print(f"  retry {category}: {str(e)[:90]}")
            time.sleep(_retry_after(e))
    if strict:
        raise RuntimeError(f"LLM failed for {category}")
    return []


def check(flag, chunks):
    """Return (clean_flag, None) or (None, reason)."""
    quote = norm(flag.get("quote", ""))
    pieces = [p.strip() for p in re.split(r"\.\.\.|…", quote) if len(p.strip()) > 8]
    if not pieces:
        return None, "no usable quote"
    ids = [int(c[1:]) - 1 for c in flag.get("chunks", []) if re.fullmatch(r"C\d+", str(c))]
    ids = [i for i in ids if 0 <= i < len(chunks)]
    sources = [i for i in ids if all(p in norm(chunks[i]["text"]) for p in pieces)]
    if not sources:
        return None, "quote not found in listed chunks"
    allowed = numbers(quote)
    if numbers(flag.get("headline", "")) - allowed:
        return None, "headline has numbers not in quote"
    if numbers(" ".join(map(str, flag.get("figures", [])))) - allowed:
        return None, "figures not in quote"
    chunk_nums = numbers(" ".join(chunks[i]["text"] for i in sources))
    if numbers(flag.get("summary", "")) - chunk_nums:
        return None, "summary has numbers not in the source chunk"
    if flag.get("severity") not in RANK:
        return None, "bad severity"
    return {
        "severity": flag["severity"], "headline": flag["headline"], "summary": flag["summary"],
        "quote": flag["quote"], "figures": flag.get("figures", []),
        "sources": [{"doc": chunks[i]["doc"], "page": chunks[i]["page"]} for i in sources],
    }, None


def status(flags):
    sev = {f["severity"] for f in flags}
    return "red" if "critical" in sev else "amber" if "notable" in sev else "green"


def dedupe(flags):
    """Merge flags that quote the same text; keep all their sources."""
    by_key, out = {}, []
    for f in flags:
        k = re.sub(r"[^a-z0-9]", "", f["quote"].lower())[:80]
        if k in by_key:
            first = by_key[k]
            for s in f["sources"]:
                if s not in first["sources"]:
                    first["sources"].append(s)
        else:
            by_key[k] = f
            out.append(f)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    data = json.load(open("data/retrieved.json", encoding="utf-8"))
    only = sys.argv[1:] or list(data)
    flags, dropped = [], []
    for cat in only:
        raw = ask(cat, data[cat])
        kept = 0
        for f in raw:
            ok, why = check(f, data[cat])
            if ok:
                ok["category"] = cat
                flags.append(ok)
                kept += 1
            else:
                dropped.append({"category": cat, "reason": why, "flag": f})
        print(f"{cat}: {kept} kept, {len(raw) - kept} dropped")
    flags = dedupe(flags)
    flags.sort(key=lambda f: RANK[f["severity"]])
    out = {"bank": BANK, "model": MODEL, "prompt_version": PROMPT_VERSION,
           "status": status(flags), "flags": flags, "dropped": dropped}
    with open("data/flags.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"\nStatus: {out['status']} | {len(flags)} flags | {len(dropped)} dropped -> data/flags.json")