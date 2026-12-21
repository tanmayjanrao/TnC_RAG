import json
import re
import sys

from analyze import client, MODEL, REASONING, collapse, numbers
from index import db, ef, PREFIX, BANK

TOP = 10
NOT_FOUND = "I could not find this in the HSBC India documents I have read."
UNVERIFIED = "I could not verify an answer from the documents. Please check the source documents directly."
HELLO = "Hi! I can answer questions about HSBC India's terms, fees and charges. What would you like to know?"
SMALL_TALK = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|ok|okay|bye|how are you)\b[\s\w?!.,']{0,25}$", re.I)

SYSTEM = """You answer questions about a bank's legal documents for ordinary customers. Use ONLY the numbered excerpts provided.

Return JSON only: {"found": true or false, "answer": "...", "used": [excerpt numbers]}

Rules:
- Plain, simple English. At most 4 short sentences. No lists, no markdown.
- Use an excerpt only if it is about the same subject as the question. Ignore look-alike excerpts about a different subject (for example, billing statement disputes are not unauthorised transactions).
- Never combine numbers from excerpts about different subjects.
- Give figures exactly as written. Never estimate, calculate or add a number that is not in the excerpts.
- If rules differ by product (credit card, savings account, debit card) or by card name, say which product each rule applies to.
- If the excerpt says an amount or rule is set elsewhere (for example in RBI guidelines or a policy), say that instead of guessing the amount.
- If the excerpts do not answer the question, return found=false with an empty answer.
- Describe what the documents say. Do not recommend or advise.
- "used" lists only the excerpts that support your answer."""

PREP = """Return JSON only: {"question": "...", "search": "..."}
- "question": the user's last question as one standalone question, using the conversation for context. Drop greetings and chit-chat.
- "search": one descriptive sentence written the way a bank's legal document would phrase the topic, with key terms and synonyms (for example: unauthorised electronic banking transaction customer liability reporting period). No question words."""


def llm(messages, as_json=True):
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


def answer(q, chunks):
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
            return NOT_FOUND, []
        used = [i - 1 for i in data.get("used", []) if isinstance(i, int) and 1 <= i <= len(chunks)]
        ans = data.get("answer", "")
        if used and ans and not (numbers(ans) - numbers(" ".join(chunks[i]["text"] for i in used))):
            return ans, used
    return UNVERIFIED, []


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print("HSBC India terms chat. Type 'quit' to exit. Not legal or financial advice.\n")
    history = []
    while True:
        q = input("You: ").strip()
        if q.lower() in ("quit", "exit", ""):
            break
        if SMALL_TALK.match(q):
            print(f"\nBot: {HELLO}\n")
            continue
        standalone, query = prepare(q, history)
        chunks = search(query)
        ans, used = answer(standalone, chunks)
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