# TnC_RAG

A Chrome extension that reads HSBC India's legal documents, hooks the user with
one real figure from the page, and lets them chat with a bot about the terms.
Retrieval-augmented generation (RAG). Free tool, no accounts.

Last updated: 23 December 2026

## Product vision

- The hook: when a user opens an HSBC India legal page, the extension scans it in
  the background. If the document contains something an ordinary customer would
  likely miss or be hurt by (a hidden or surprising fee, a high rate, a short
  deadline, a one-sided right, a large penalty), the extension shows ONE
  attention-grabbing line with a real figure from the document, for example
  "₹1,200 maximum late fee per month" or "45% a year on cash advances". It can be
  about any topic, not only late fees. The Groq LLM decides what is worth showing.
  Never counts like "4 critical, 15 notable".
- If nothing stands out, the extension stays quiet: no line, no badge number, plain
  icon. The chat is still there if the user opens it.
- The product: a small floating chat bubble (bottom right). The user asks anything
  in their own words and gets a short plain-English answer with its source.
  Suggested next questions are clickable. Small when closed, compact when open, it
  never covers the document and can be minimized.
- No flag list on top of the panel. Flags are the engine (hook line, status,
  suggested questions), not the interface.
- Scans and chats keep running when the user switches tabs.

## Scope

- Bank: HSBC India only. Other banks come after this one works well.
- Documents: all legal documents for the chosen products.
- Initial products: personal accounts and credit cards. To be confirmed.

## How it works

1. The extension detects an HSBC India legal page locally, with no LLM.
2. The backend (`POST /scan`) downloads the page or PDF, reads the text, chunks it,
   embeds it and saves it per document.
3. For each topic in `categories.json` it retrieves the best chunks and asks the
   LLM for flags. Code checks every flag. Flags stream in as each topic finishes.
4. Highlight pass: one more LLM call reads the verified flags (and extra small-print
   chunks) and picks the one finding worth interrupting the user for, or none. It
   writes the single hook line. Code checks that every number in the line appears in
   that flag's quote. No finding, or a failed check, means the extension stays quiet.
5. Chat searches the document the user is on, shows sources, and can widen to all
   HSBC documents.
6. Status is computed in code from flag severities, never chosen by the LLM.

## Status

| Status | Meaning |
|---|---|
| Grey | Not an HSBC legal page, unreadable, or error |
| Green | Nothing serious found. The extension stays quiet |
| Amber | Notable clauses found |
| Red | Critical clauses found |
| Incomplete | A topic could not be checked. Never shown as green |

## Flag format

Category, severity (critical, notable, info), number-led headline, plain-English
summary, exact quote, figures in the clause, source document and page.

## Rules

- Every number in a headline and in figures must appear in the quote. Numbers in the
  summary must appear in the source chunk. Chat answers get the same number check.
  Never estimated.
- The quote must be found in a source chunk (quotes and dashes normalized).
- Always show which documents and pages were read and which could not be read.
- Never show green when a topic failed to check.
- Quiet unless something is worth showing. The hook line appears only when the
  highlight pass finds something an ordinary customer would likely miss; otherwise
  no line and no badge number.
- The hook line is written by the LLM but verified by code: it is tied to one flag,
  every number in it must appear in that flag's quote, factual wording only, no
  alarmist language, no emojis, one line.
- Professional tone, no emojis, no letter grades. Not legal or financial advice.
- Rows the extractor cannot read with confidence are excluded from flags and listed
  as unreadable. Worked examples in documents are never used as terms.

## Topics

Defined in `backend/categories.json`: name, search query, `tables` (also search
table rows), optional `top`, and a `starter` question. Adding a topic is one entry,
no code change. Current 8: fees and charges, interest rates, change of terms,
closure and freezing, unauthorized transactions, data sharing, complaints and
disputes, minimum balance.

## Tech

- Backend: Python, PyMuPDF, Chroma (cosine), sentence-transformers
  (BAAI/bge-base-en-v1.5), FastAPI + uvicorn, numpy. LangGraph and LangSmith later.
- Extension: Manifest V3, side panel, `chrome.storage`.
- LLM: Groq free tier, `openai/gpt-oss-120b`, through one OpenAI-style call so the
  provider can be swapped. Free limit is 8,000 tokens per minute, so calls are
  throttled in code (`LLM_TPM=7000`, `LLM_WORKERS=1`). A new document takes 2 to 3
  minutes to scan; saved results open instantly. Groq paid later: `LLM_TPM=0`,
  `LLM_WORKERS=4` (about 1 cent per scan). Cerebras needs a card, not used.
- Private user chat later needs a provider that does not train on prompts.
- Anthropic API only for the optional vision repair of unreadable table rows.
- One scan is 8 topic calls plus 1 highlight call, all throttled together.

## Structure

```
TnC_RAG/
├── backend/
│   ├── categories.json    # topics: query, tables, top, starter
│   ├── download_docs.py   # downloads HSBC PDFs into data/hsbc/
│   ├── extract.py         # PDF extraction: prose and tables
│   ├── index.py           # chunking (with overlap), bank tag, Chroma indexing
│   ├── retrieve.py        # one query per topic, saves data/retrieved.json
│   ├── analyze.py         # LLM flags, number and quote checks, token throttle
│   ├── scan.py            # live page scan, per-document index, background jobs
│   ├── chat.py            # chat logic, number check, follow-up questions
│   ├── server.py          # FastAPI: POST /scan, POST /chat
│   ├── view.py            # dev tool: data/flags.json to data/flags.html
│   ├── hnsw_viz.py        # 3D viewer of the HNSW graph
│   └── requirements.txt
├── extension/             # manifest, background.js, sidepanel.html/css/js
├── data/
│   ├── hsbc/              # source PDFs (git-ignored), overrides.json
│   ├── extracted/         # extract.py output (git-ignored)
│   ├── chroma/            # vector store (git-ignored)
│   ├── scans/             # saved scans: flags, text, vectors (git-ignored)
│   └── warm_urls.txt      # documents to pre-scan
├── notebook/
└── README.md
```

## Progress

### Done

- 16 HSBC India PDFs in `data/hsbc/`. Extraction, indexing and retrieval work
  (details below).
- Bank tag (`hsbc_in`) on every chunk. Topics moved to `categories.json`.
- Chunk overlap so clauses are not cut mid-sentence.
- `analyze.py`: flags with quote, number and severity checks, near-duplicate merge,
  token throttle for the free tier. First full run: 25 to 26 flags, checks pass.
- `chat.py`: answers only from retrieved text, refuses off-topic questions, rewrites
  follow-ups into a search sentence, three clickable next questions per answer.
- `scan.py` + `server.py`: live scan of any HSBC India page or PDF, cached 24 hours
  by canonical URL and content hash. Seven documents pre-scanned with
  `python backend/scan.py --warm`.
- Extension: detects legal pages, badge, side panel with chat.
- Built on 23 Dec but NOT yet tested: scan that streams flags per topic, chat scoped
  to the document being viewed (with a "search all documents" button), follow-up
  questions filtered to what the document can answer (`FOLLOW_SIM = 0.50`).

### Extraction decisions

- Tables are handled separately from prose and indexed one row per chunk.
- Each cell is read from the characters inside its bounding box, joined in column
  order (label first, then value). Rotated side labels become a section prefix.
- Footnote markers and `*`/`#` marks are removed from the text and stored as
  metadata; matching page footnotes are attached to the row.
- The rupee symbol appears as a backtick in HSBC PDFs and is normalized to ₹ when
  followed by a digit or "value/amount/equivalent". Any other backtick marks the row
  unreadable. Text is NFKC-normalized.
- Two-column tables are label/value tables. A label with no value is a section
  heading if its cell spans the full row, has a shaded band, or the next row is a
  short card-name variant. Otherwise it is unreadable (value missing).
- In tables with three or more columns, a label with empty value cells is always a
  section heading.
- A row is also unreadable if a number sits in its area but not in its text.
- `data/hsbc/overrides.json` is applied after extraction (`source: "manual"`).
- Tables with several date rows or "i.e./hence" wording are tagged `example` and
  excluded from flags.
- Each row has `figures`, `warn`, `source` (text, vision, manual) and its bounding box.
- Output is `data/extracted/<name>.json` (UTF-8). On Windows, open files with
  `encoding="utf-8"`.

### Known gaps

- A value missing from a PDF stays missing and is listed as unreadable. A value
  visible on the page but missing from the text layer is filled by hand in
  `overrides.json`. Done for 9 rows.
- 7 rows left unreadable on purpose: 4 in `cc_kfs_mitc`, 3 in the welcome brochure.
- Vision repair (`--vision`) is written but untested.
- `pb_account_terms` is a 2021 summary with garbled layout. Find a newer version or
  drop it. `debit_card_tnc` has no tables.
- Not yet downloaded: privacy notice, schedule of fees and charges, mobile banking
  terms. Some download links may move as HSBC shifts to hsbc.bank.in.
- The HSBC documents do not contain the limited-liability rupee caps (they point to
  RBI guidelines). The bot must say so, not guess.
- Live scans read plain page text, not the table extractor, so fee tables may come
  out garbled.

## Tomorrow (24 Dec), in this order

1. Test the untested build: flags appearing during a scan, chat scoped to one
   document, follow-up questions staying on topic, "search all documents" button.
2. Highlight pass (the hook). After the topic flags finish, one extra Groq call
   reads the verified flags plus extra small-print chunks (overlimit and cash advance
   fees, foreign currency markup, GST, reward expiry, EMI foreclosure, and similar)
   and returns the single most attention-worthy finding as one line, or none. Prompt:
   none by default; pick only hidden or surprising fees, high rates, short deadlines,
   one-sided rights, large penalties. Any category, not only late fees. Code check:
   every number in the line must appear in the chosen flag's quote; on failure retry
   once, then stay quiet. Saved in the scan result as `highlight` (line, flag,
   source). If the call fails (free-tier limit), the flags still show and the line is
   retried on the next scan. Test on all seven pre-scanned documents: some should
   come out quiet, and no line should be trivial. Tune the prompt from that test.
3. Remove from the panel: the top banner, the title row, Rescan (rescans happen
   automatically when the document hash changes), and the Flagged clauses list. Flags
   become clickable follow-up questions inside the chat ("Why is interest 45% a
   year?") and feed the hook line and the badge. With a hook line: badge on the icon
   and the line in the bubble. Without: no badge text, no line.
4. Floating chat bubble, bottom right. Closed: small, and shows the hook line only
   when there is one. Open: compact chat that does not cover the document, with
   minimize and close. Built as a content script in a shadow DOM. Constraint:
   Chrome's PDF viewer does not allow content scripts, so for PDF tabs either keep
   the side panel or open a small chat window. Decide first.
5. Tab switching. Scan and chat are kept per URL and never reset: store the
   conversation per URL in `chrome.storage.session`, restore it when the user comes
   back. MV3 service workers are killed when idle, so move scan polling out of the
   worker (alarms or the open page). A non-HSBC tab shows an idle state, not an
   error-looking message.
6. More general chat. Today a question like "tell me something about this document
   I don't know" returns "could not find". Needed:
   - an intent step: specific lookup, discovery ("hidden fees", "what should I watch
     out for", "something I don't know"), summary, small talk, off-topic;
   - discovery questions answer from all flags including info plus extra retrieval on
     small-print topics (overlimit and cash advance fees, foreign currency markup,
     GST, reward expiry, auto-debit, EMI foreclosure, interest-free period
     conditions), picking items with figures that most users miss;
   - never a flat "not found" first: try several search phrasings, then widen to all
     HSBC documents automatically (label the source), and only then say not found;
   - short friendly replies to chit-chat, but stay on HSBC;
   - keep sources and the number check on every answer.
7. Severity is too eager: all seven pre-scanned documents came out red. Tighten the
   critical rule in the analyze prompt, then repeat the warm run.

## Later

- Table text in live scans: reuse `extract.py` for PDFs.
- JavaScript-built pages: the extension sends the visible page text.
- Merge near-duplicate flags that share the same figures.
- `data/hsbc/manifest.json` (URL, download date, hash) for the "documents read"
  display and change alerts. Add the missing documents above.
- Per-product status using the page the user is on.
- Before launch: hosting (bge-base is about 440 MB), HTTPS (the extension calls
  127.0.0.1 now), rate limits on `/scan` and `/chat`, a no-training provider for chat.
- Chat answers on which card or account the user holds, once product pages are known.

## Roadmap

1. Collect HSBC India documents. Done.
2. Retrieval: extraction, chunking, retrieval check. Done.
3. Structured analysis: flags, number check, status logic. Done.
4. FastAPI backend. Done. LangGraph flow later.
5. Chrome extension: detection, scan, chat. Built; redesign above.
6. Change alerts ("terms changed since you last agreed").
7. Other banks.

## Setup

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
pip install openai python-dotenv fastapi uvicorn numpy requests
```

`.env` in the project root (never commit):

```
LLM_API_KEY=your_groq_key
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-120b
LLM_REASONING=low
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_key
LANGSMITH_PROJECT=tnc-rag
ANTHROPIC_API_KEY=your_key   # only for vision repair
```

Run:

```
python backend/extract.py            # extract PDFs
python backend/index.py              # build the index
python backend/retrieve.py           # data/retrieved.json
python backend/analyze.py            # data/flags.json
python backend/view.py               # data/flags.html
python backend/chat.py               # terminal chat
python backend/scan.py <url>         # scan one page
python backend/scan.py --warm        # pre-scan data/warm_urls.txt
uvicorn server:app --app-dir backend --port 8000
```

Load the extension: `chrome://extensions`, Developer mode, Load unpacked, choose
`extension/`. After changing extension files click Reload, then refresh the tab.
After changing PDFs, `extract.py` or chunking, rebuild in order: `extract.py`,
`index.py`, then `retrieve.py` or `analyze.py`.
