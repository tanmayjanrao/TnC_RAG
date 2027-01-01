# TnC_RAG

A Chrome extension that reads HSBC India's legal documents, hooks the user with
one real figure from the page, and lets them chat with a bot about the terms.
Retrieval-augmented generation (RAG). Free tool, no accounts.

Last updated: 31 December 2026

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
- LLM: Gemini free tier, `gemini-3.8-flash`, through one OpenAI-style call so the
  provider can be swapped. Its limits show in AI Studio (not checked yet). Calls
  are still throttled in code (`LLM_TPM=7000`, `LLM_WORKERS=1`). Free-tier prompts
  may be used by Google, so public documents only.
- Groq (`gpt-oss-120b`, key still in `.env`) is the old provider. Free limits: 8,000
  tokens/min, 200,000 tokens/day, 100 requests/day. A Groq fallback was skipped.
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
│   ├── highlight.py       # one LLM call that picks the hook line, verified by code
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
- Built on 23 Dec (test status below): scan that streams flags per topic, chat scoped
  to the document being viewed (with a "search all documents" button), follow-up
  questions filtered to what the document can answer (`FOLLOW_SIM = 0.50`).

### 24 to 30 Dec

Confirmed working:

- Chat answers from the open document with source pages; follow-ups made sense.
- Highlight pass (`highlight.py`, `scan.py`) runs and prints a hook line. Seen on the
  Taj "key things" PDF (9-year repayment) and the Premier tariff PDF.
- Hook line shows in the side panel.

Delivered but not yet confirmed by testing:

- Panel cleanup: banner, title row and flag list removed; up to two flags shown as
  clickable questions; badge is "!" only when there is a hook line.
- Hook line shown when hovering over the extension icon.
- Rescan button restored (decision: keep it; it redoes the whole scan).
- `chat.py`: two follow-ups on the same topic plus one from another topic; "hidden or
  interesting" questions use a fixed small-print search.
- Stricter highlight prompt that keeps conditions and limit words (check that it was
  pasted into `highlight.py`).
- "Search all documents" button.

### 30 Dec, later

- Live PDF scans now use the table extractor (`extract.py`, `scan.py`). The scan runs;
  figures not yet checked against the PDF.
- `PIPELINE` in `scan.py`: bump it when extraction or prompts change, so old results
  are rescanned.
- `sidepanel.js`: one chat per document, last document stays visible on other tabs.
  Not yet tested.

### 31 Dec

- Switched to Gemini. Taj "key things" PDF: 3 of 3 pages read, 2 critical and 4
  notable flags, hook line keeps the ₹5,000 condition. Chat shows sources.
- `analyze.py` and `chat.py`: `max_tokens=8000`.
- `chat.py`, delivered but not tested: labelled general explanation when the document
  has no answer; rules so minimum balance is not mixed up with Minimum Payment Due,
  and an amount owed is not called a monthly payment.
- `sidepanel.js` reviewed: tab switching logic looks right, not tested.

### Open issues

- Gemini daily limit unknown.
- `_retry_after` in `analyze.py` only reads Groq's "try again in" message.
- The general answer may affect the "Search all documents" button (check `server.py`).
- Duplicate flags (cancel credit limit appears twice).
- Some flags get the wrong topic label (shown as complaints and disputes).
- A toll code answer did not say why the code matters.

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

## Failure log (for interviews)

Reminder: note every new failure here (problem, cause, fix, how it was checked).

Fixed:

| Problem | Fix |
|---|---|
| Clauses cut mid-sentence | Added chunk overlap |
| Fee tables lost their structure | Separate table extraction, one row per chunk |
| Rupee symbol read as a backtick | Normalized to ₹, unclear rows marked unreadable |
| Some visible values missing from the PDF text | Filled 9 rows by hand in `overrides.json` |
| Free tier limit of 8,000 tokens/min | Token throttle in code |
| Groq daily limit hit | Switched to Gemini (its limit not checked yet) |
| Hook line dropped the ₹5,000 condition | Stricter prompt; kept in the 31 Dec scan |

Fix written, not tested:

| Problem | Fix |
|---|---|
| Chat mixed up minimum balance and minimum payment | Prompt rule |
| Amount owed described as a monthly payment | Prompt rule |
| "Not found" left the user with nothing | Labelled general explanation |

Still open: duplicate flags, wrong topic labels, too many critical flags.

## Evaluation (planned, not run yet)

No RAG metrics have been measured.

- Test set: 30 questions, about 20 answered by the documents (note the correct page)
  and 10 not answered.
- First metrics: Recall@5, faithfulness, refusal accuracy, flag precision.
- Later: MRR, flag recall, severity accuracy, table accuracy, latency and tokens.
- Hybrid search (BM25) and a reranker: not built. Try after a baseline exists.

| Metric | Result |
|---|---|
| Recall@5 | not measured |
| Faithfulness | not measured |
| Refusal accuracy | not measured |
| Flag precision | not measured |

## Next, in this order

1. Test the new `chat.py` (minimum balance and total interest questions).
2. Test tab switching and Rescan.
3. Check Gemini limits in AI Studio; then warm the seven documents.
4. Check live PDF figures and flags against the PDF.
5. Fix duplicates, wrong topic labels and severity.
6. Floating chat bubble (suggested, not agreed: bubble on web pages, side panel for PDFs).

## Later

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
5. Chrome extension: detection, scan, chat. Built; redesign in progress.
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
LLM_API_KEY=your_gemini_key
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-3.8-flash
GROQ_API_KEY=your_groq_key   # not used now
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
