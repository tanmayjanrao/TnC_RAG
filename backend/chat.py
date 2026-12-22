import json
import re
import sys

from analyze import client, MODEL, REASONING, collapse, numbers, _wait
from index import db, ef, PREFIX, BANK

TOP = 10
NOT_FOUND = "I could not find this in the HSBC India documents I have read."
NOT_FOUND_DOC = "I could not find this in the document you are reading."
UNVERIFIED = "I could not verify an answer from the documents. Please check the source documents directly."
HELLO = "Hi! I can answer questions about HSBC India's terms, fees and charges. What would you like to know?"
SMALL_TALK = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|ok|okay|bye|how are you)\b[\s\w?!.,']{0,25}$", re.I)
STARTERS = ["What fees and charges can I be charged?",
            "What if someone makes a fraudulent transaction?",
            "Can the bank change my terms or close my account?"]

SYSTEM = """You answer questions about a bank's legal documents for ordinary customers. Use ONLY the numbered excerpts provided.

Return JSON only: {"found": true or false, "answer": "...", "used": [excerpt numbers], "followups": ["...", "...", "..."]}

Rules:
- Plain, simple English. At most 4 short sentences. No lists, no markdown.
- Use an excerpt only if it is about the same subject as the question. Ignore look-alike excerpts about a different subject (for example, billing statement disputes are not unauthorised transactions).
- Never combine numbers from excerpts about different subjects.
- Give figures exactly as written. Never estimate, calculate or add a number that is not in the excerpts.
- If rules differ by product (credit card, savings account, debit card) or by card name, say which product each rule applies to.
- If the excerpt says an amount or rule is set elsewhere (for example in RBI guidelines or a policy), say that instead of guessing the amount.
- If a rule has several cases or time windows (for example different reporting deadlines, or different outcomes depending on who is at fault), state every case that appears in the excerpts. Do not turn a condition that earns a benefit into an obligation.
- If the excerpts do not answer the question, return found=false with an empty answer.
- Describe what the documents say. Do not recommend or advise.
- "used" lists only the excerpts that support your answer.
- "followups": exactly 3 short questions (max 10 words each) that a worried customer would logically ask NEXT, in plain words. The first must be about the biggest cost or risk connected to your answer (for example, what happens if they pay late or report late). Each must be something the excerpts above can answer. Never repeat the question just asked. Empty list if found is false."""

PREP = """Return JSON only: {"question": "...", "search": "..."}
- "question": the user's last question as one standalone question, using the conversation for context. Drop greetings and chit-chat.
- "search": one descriptive sentence written the way a bank's legal document would phrase the topic, with key terms and synonyms (for example: unauthorised electronic banking transaction customer liability reporting period). No question words."""


def llm(messages, as_json=True):
    _wait(2500)
    kw = {"extra_body": {"reasoning_effort": REASONING}} if REASONING else {}
    if as_json:
        kw["response_format"] = {"type": "json_object"}
    r = client.chat.completions.create(model=MODEL, temperature=0, max_tokens=1500,
                                       messages=messages, **kw)
    return r.choices[0].message.content


def prepare(question, history):
    recent = "\n".join(f"{who}: {text}" for who, text in history[-4:]) or "(none)"
    try:
        d = json.loads(llm([{"role": "system", "content": PREP},
                            {"role": "user", "content": f"Conversation:\n{recent}\n\nLast question: {question}"}]))
        return d["question"], d["search"]
    except Exception:
        return question, question


def search(q):
    col = db.get_collection("hsbc", embedding_function=ef)
    res = col.query(query_texts=[PREFIX + q], n_results=TOP * 2, where={"bank": BANK})
    seen, out = set(), []
    for text, m in zip(res["documents"][0], res["metadatas"][0]):
        k = re.sub(r"[^a-z0-9]", "", text.lower())[:100]
        if k in seen:
            continue
        seen.add(k)
        out.append({"doc": m["doc"], "page": m["page"], "text": text})
        if len(out) == TOP:
            break
    return out


def clean_followups(items, asked):
    out = []
    for q in items if isinstance(items, list) else []:
        q = str(q).strip()
        if 5 < len(q) <= 90 and q.lower() not in asked and q not in out:
            out.append(q)
    return out[:3]


def fallback(asked, pool=None):
    pool = pool or STARTERS
    return [s for s in pool if s.lower() not in asked][:3] or pool[:3]


def answer(q, chunks, asked=(), pool=None, not_found=NOT_FOUND):
    """Return (answer, used chunk indexes, follow-up questions)."""
    seen = {a.lower() for a in asked} | {q.lower()}
    body = "\n\n".join(f"[{i + 1}] ({c['doc']} p{c['page']}) {collapse(c['text'])}"
                       for i, c in enumerate(chunks))
    for _ in range(2):
        try:
            data = json.loads(llm([{"role": "system", "content": SYSTEM},
                                   {"role": "user", "content": f"Question: {q}\n\nExcerpts:\n{body}"}]))
        except Exception as e:
            print(f"  (retry: {e})")
            continue
        if not data.get("found"):
            return not_found, [], fallback(seen, pool)
        used = [i - 1 for i in data.get("used", []) if isinstance(i, int) and 1 <= i <= len(chunks)]
        ans = data.get("answer", "")
        if used and ans and not (numbers(ans) - numbers(" ".join(chunks[i]["text"] for i in used))):
            return ans, used, clean_followups(data.get("followups"), seen) or fallback(seen, pool)
    return UNVERIFIED, [], fallback(seen, pool)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print("HSBC India terms chat. Type 'quit' to exit, or a number to pick a suggested question.\n")
    history, asked, nxt = [], [], []
    while True:
        q = input("You: ").strip()
        if q.lower() in ("quit", "exit", ""):
            break
        if q.isdigit() and 1 <= int(q) <= len(nxt):
            q = nxt[int(q) - 1]
            print(f"You: {q}")
        if SMALL_TALK.match(q):
            print(f"\nBot: {HELLO}\n")
            nxt = STARTERS
        else:
            standalone, query = prepare(q, history)
            chunks = search(query)
            ans, used, nxt = answer(standalone, chunks, asked)
            asked.append(q)
            print(f"\nBot: {ans}")
            labels = []
            for i in used:
                lab = f"{chunks[i]['doc']} p{chunks[i]['page']}"
                if lab not in labels:
                    labels.append(lab)
            if labels:
                print("Sources: " + ", ".join(labels[:3]))
            print()
            history += [("User", q), ("Assistant", ans)]
        print("Next: " + "  ".join(f"{i + 1}) {t}" for i, t in enumerate(nxt)) + "\n")