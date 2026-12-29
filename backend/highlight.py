import json
import re
import time

import analyze

SMALL_PRINT = re.compile(r"over\s?limit|cash advance|foreign currency|mark-?up|GST|"
                         r"expir|foreclos|late payment|auto-?debit", re.I)

SYSTEM = """You pick the ONE finding in a bank document that an ordinary customer would most likely miss or be hurt by.
F items are checked findings. C items are raw small print.
Pick only: a hidden or surprising fee, a high rate, a short deadline, a one-sided bank right with a figure, or a large penalty.
Routine terms are not worth it. The default answer is none. Never use worked calculation examples.
Return JSON only: {"id": "F2", "line": "...", "quote": "..."} or {"id": null}.
line: one factual sentence, max 110 characters, that makes sense to someone who has not read the document.
- Include the condition that makes the figure true: the amount, time window, action, card or account type, or case it applies to.
- Keep limit words such as "up to", "minimum", "maximum", "per month" and "a year". Never turn "may" or "could" into "will".
- Use only numbers that appear in the item's quote. Never calculate, convert or round.
- If the line cannot be true without leaving out a condition, pick another item or none.
- No alarm words, emojis or advice.
quote: needed only for a C item. Copy exactly from it, including every number and condition used in the line."""


def _verify(pick, flags, extra, name):
    """Return the highlight if it passes every check, else None."""
    ref, line = str(pick.get("id")), str(pick.get("line", "")).strip()
    if not re.fullmatch(r"[FC]\d+", ref):
        return None
    i = int(ref[1:]) - 1
    if ref[0] == "F" and 0 <= i < len(flags):
        quote, sources = flags[i]["quote"], flags[i]["sources"]
    elif ref[0] == "C" and 0 <= i < len(extra):
        page, text = extra[i]
        quote = str(pick.get("quote", ""))
        if len(quote) < 9 or analyze.norm(quote) not in analyze.norm(text):
            return None
        sources = [{"doc": name, "page": page}]
    else:
        return None
    nums = analyze.numbers(line)
    if not nums or nums - analyze.numbers(quote):
        return None
    if len(line) > 120 or "\n" in line or "!" in line:
        return None
    return {"line": line, "quote": quote, "sources": sources}


def find(flags, chunks, name):
    """Return (done, highlight). done=False means the call failed, so retry later."""
    flags = flags[:12]
    quoted = " ".join(analyze.norm(f["quote"]) for f in flags)
    extra = [(p, t[:600]) for p, t in chunks
             if SMALL_PRINT.search(t[:600]) and re.search(r"\d", t[:600])
             and analyze.norm(t[:100]) not in quoted][:3]
    body = "\n".join([f"F{i + 1} [{f['severity']}]: {f['quote']}" for i, f in enumerate(flags)] +
                     [f"C{i + 1}: {t}" for i, (_, t) in enumerate(extra)])
    if not body:
        return True, None

    kwargs = {"extra_body": {"reasoning_effort": analyze.REASONING}} if analyze.REASONING else {}
    answered = False
    for _ in range(2):
        analyze._wait((len(SYSTEM) + len(body)) // 3 + 500)
        try:
            r = analyze.client.chat.completions.create(
                model=analyze.MODEL, temperature=0, max_tokens=1000,
                response_format={"type": "json_object"}, **kwargs,
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": body}])
            pick = json.loads(r.choices[0].message.content)
            answered = True
            if pick.get("id") is None:
                print("  highlight: none")
                return True, None
            found = _verify(pick, flags, extra, name)
            if found:
                print(f"  highlight: {found['line']}")
                return True, found
            print(f"  highlight rejected: {pick.get('line')}")
        except Exception as e:
            print(f"  highlight failed: {str(e)[:90]}")
            time.sleep(analyze._retry_after(e))
    return answered, None