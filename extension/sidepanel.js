const API = "http://127.0.0.1:8000";
const $ = id => document.getElementById(id);
const DEFAULTS = ["What fees and charges can I be charged?",
  "What if someone makes a fraudulent transaction?",
  "Can the bank change my terms or close my account?"];
let chats = {};          // url -> { messages, history, at }
let lastDoc = "";        // last legal document, shown while you are on other tabs
let current = { url: "", kind: "other", scan: null, pinned: false };
let rendered = "";

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function chatFor(url) {
  return chats[url] || (chats[url] = { messages: [], history: [], at: Date.now() });
}

function save() {
  Object.keys(chats).sort((a, b) => chats[b].at - chats[a].at)
    .slice(20).forEach(k => delete chats[k]);
  chrome.storage.session.set({ chats, lastDoc });
}

function statusLine({ kind, scan, pinned }) {
  if (kind !== "legal") return "";
  const pre = pinned ? "Last document. " : "";
  if (!scan || scan.status === "scanning") {
    const p = scan && scan.progress;
    return pre + (p && p.total ? "Reading this document: " + p.done + " of " + p.total + " topics checked" : "Reading this document");
  }
  if (scan.status === "error") return pre + (scan.message || "Could not scan this page.");
  if (scan.status === "unreadable") return pre + "Too little readable text on this page. You can still ask questions.";
  if (!scan.read) return pre;
  let t = pre + "Read " + scan.read.pages + " of " + scan.read.total_pages + " pages of " + scan.doc + ".";
  if (scan.read.unreadable_pages.length) t += " Could not read pages: " + scan.read.unreadable_pages.join(", ") + ".";
  if (scan.status === "incomplete") t += " Some topics could not be checked.";
  return t;
}

// Each chip is a label shown to the user and the question it sends.
function addChips(parent, list, label) {
  if (!list || !list.length) return;
  const wrap = el("div", "chips");
  wrap.append(el("div", "chiplabel", label));
  list.forEach(item => {
    const [text, question] = Array.isArray(item) ? item : [item, item];
    const b = el("button", "chip", text);
    b.type = "button";
    b.onclick = () => ask(question);
    wrap.append(b);
  });
  parent.append(wrap);
}

function addMsg(role, text, sources, scope) {
  const m = el("div", "msg " + role, text);
  if (sources && sources.length) {
    m.append(el("div", "src", "Sources: " + sources.map(s => s.doc + " p" + s.page).join(", ")
      + (scope === "all" ? " (all HSBC documents)" : "")));
  }
  $("log").append(m);
  return m;
}

function renderWelcome() {
  const scan = current.kind === "legal" ? current.scan : null;
  const starters = (scan && scan.starters) || [];
  const flagged = ((scan && scan.flags) || [])
    .filter(f => f.severity !== "info")
    .slice(0, 2)
    .map(f => [f.headline, "Explain in simple words: " + f.headline]);
  const own = starters.length || flagged.length;
  const welcome = addMsg("bot", own
    ? "Ask me anything about this document. I answer only from it and show where each answer comes from."
    : "Ask me anything about HSBC India's terms. I answer only from the bank's documents and show where each answer comes from.");
  return [welcome, own ? [...flagged, ...starters.slice(0, 4 - flagged.length)] : DEFAULTS];
}

// Rebuilds the panel from saved data, so nothing is lost on a tab switch.
function draw() {
  const chat = chatFor(current.url);
  $("log").replaceChildren();
  $("readline").textContent = statusLine(current);
  $("rescan").disabled = current.pinned;

  const h = current.scan && current.scan.highlight;
  if (current.kind === "legal" && h) {
    const hook = el("button", "hook", h.line);
    hook.type = "button";
    hook.onclick = () => ask("Explain in simple words: " + h.line);
    $("log").append(hook);
  }

  if (!chat.messages.length) {
    const [welcome, list] = renderWelcome();
    addChips(welcome, list, "Try asking");
  }

  chat.messages.forEach((msg, i) => {
    const m = addMsg(msg.role, msg.text, msg.sources, msg.scope);
    if (i !== chat.messages.length - 1) return;
    addChips(m, msg.followups, "You could ask next");
    if (msg.offerAll) {
      const extra = el("div", "chips");
      const b = el("button", "chip", "Search all HSBC documents instead");
      b.type = "button";
      b.onclick = () => ask(msg.offerAll, "all", true);
      extra.append(b);
      m.append(extra);
    }
  });

  $("send").disabled = chat.messages.some(m => m.pending);
  $("log").scrollTop = chat.messages.length ? $("log").scrollHeight : 0;
}

function render() {
  const { kind, scan, url, pinned } = current;
  const h = scan && scan.highlight;
  const key = JSON.stringify([url, kind, pinned, scan && [scan.status, h && h.line,
    scan.progress && scan.progress.done, (scan.flags || []).length, (scan.starters || []).length]]);
  if (key === rendered) return;
  rendered = key;
  draw();
}

async function ask(question, scope = "document", repeat = false) {
  // Fix the document now: the answer belongs to it even if you switch tabs while waiting.
  const url = current.url;
  const docUrl = current.kind === "legal" ? url : "";
  const chat = chatFor(url);
  if (chat.messages.some(m => m.pending)) return;

  if (!repeat) chat.messages.push({ role: "user", text: question });
  const reply = { role: "bot", pending: true,
    text: scope === "all" ? "Searching all HSBC documents" : "Searching the document" };
  chat.messages.push(reply);
  chat.at = Date.now();
  draw();

  try {
    const r = await fetch(API + "/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history: chat.history, scope, url: docUrl })
    });
    const d = await r.json();
    if (!d.answer) throw new Error("bad response");
    Object.assign(reply, { text: d.answer, sources: d.sources, scope: d.scope,
      followups: d.followups, offerAll: d.offer_all ? question : "" });
    if (!repeat) chat.history.push(["User", question]);
    chat.history.push(["Assistant", d.answer]);
  } catch {
    reply.text = "Cannot reach the TnC_RAG server. Start it and try again.";
  }
  reply.pending = false;
  save();
  if (current.url === url) draw();
}

async function loadState() {
  const { state, scans = {} } = await chrome.storage.local.get(["state", "scans"]);
  const s = state || { kind: "other", url: "" };
  if (s.kind === "legal" && s.url !== lastDoc) {
    lastDoc = s.url;
    save();
  }
  const pinned = s.kind !== "legal" && !!lastDoc;
  const url = pinned ? lastDoc : s.url;
  current = { url, kind: pinned ? "legal" : s.kind, scan: scans[url] || null, pinned };
  render();
}

$("form").addEventListener("submit", e => {
  e.preventDefault();
  const q = $("q").value.trim();
  if (!q || $("send").disabled) return;
  $("q").value = "";
  ask(q);
});

$("rescan").onclick = () => chrome.runtime.sendMessage({ type: "refresh", force: true });

async function init() {
  const saved = await chrome.storage.session.get(["chats", "lastDoc"]);
  chats = saved.chats || {};
  lastDoc = saved.lastDoc || "";
  // A question left unanswered when the panel was closed will never finish.
  Object.values(chats).forEach(c => { c.messages = c.messages.filter(m => !m.pending); });
  chrome.storage.onChanged.addListener((changes, area) => { if (area === "local") loadState(); });
  await loadState();
  chrome.runtime.sendMessage({ type: "refresh" });
}

init();