const API = "http://127.0.0.1:8000";
const $ = id => document.getElementById(id);
const DEFAULTS = ["What fees and charges can I be charged?",
  "What if someone makes a fraudulent transaction?",
  "Can the bank change my terms or close my account?"];
const history = [];
let current = { url: "", kind: "other", scan: null };
let rendered = "", lastUrl = null, welcome = null, hook = null, started = false;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function statusLine({ kind, scan }) {
  if (kind !== "legal") return "";
  if (!scan || scan.status === "scanning") {
    const p = scan && scan.progress;
    return p && p.total ? "Reading this document: " + p.done + " of " + p.total + " topics checked" : "Reading this document";
  }
  if (scan.status === "error") return scan.message || "Could not scan this page.";
  if (scan.status === "unreadable") return "Too little readable text on this page. You can still ask questions.";
  if (!scan.read) return "";
  let t = "Read " + scan.read.pages + " of " + scan.read.total_pages + " pages of " + scan.doc + ".";
  if (scan.read.unreadable_pages.length) t += " Could not read pages: " + scan.read.unreadable_pages.join(", ") + ".";
  if (scan.status === "incomplete") t += " Some topics could not be checked.";
  return t;
}

function render() {
  const { kind, scan } = current;
  const h = scan && scan.highlight;
  const key = JSON.stringify([current.url, kind, scan && [scan.status, h && h.line,
    scan.progress && scan.progress.done, (scan.flags || []).length, (scan.starters || []).length]]);
  if (key === rendered) return;
  rendered = key;

  if (current.url !== lastUrl) {          // new page: start a fresh conversation about it
    lastUrl = current.url;
    $("log").replaceChildren();
    history.length = 0;
    started = false;
    welcome = hook = null;
  }

  $("readline").textContent = statusLine(current);
  if (!started) renderWelcome();

  if (hook) hook.remove();
  hook = null;
  if (kind === "legal" && h) {
    hook = el("button", "hook", h.line);
    hook.type = "button";
    hook.onclick = () => ask("Explain in simple words: " + h.line);
    $("log").prepend(hook);
  }
}

// Each chip is a label shown to the user and the question it sends.
function addChips(parent, list, label) {
  document.querySelectorAll(".chips").forEach(c => c.remove());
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
  $("log").scrollTop = $("log").scrollHeight;
  return m;
}

function renderWelcome() {
  if (welcome) welcome.remove();
  const scan = current.kind === "legal" ? current.scan : null;
  const starters = (scan && scan.starters) || [];
  const flagged = ((scan && scan.flags) || [])
    .filter(f => f.severity !== "info")
    .slice(0, 2)
    .map(f => [f.headline, "Explain in simple words: " + f.headline]);
  const own = starters.length || flagged.length;
  welcome = addMsg("bot", own
    ? "Ask me anything about this document. I answer only from it and show where each answer comes from."
    : "Ask me anything about HSBC India's terms. I answer only from the bank's documents and show where each answer comes from.");
  addChips(welcome, own ? [...flagged, ...starters.slice(0, 4 - flagged.length)] : DEFAULTS, "Try asking");
}

async function ask(question, scope = "document", repeat = false) {
  started = true;
  document.querySelectorAll(".chips").forEach(c => c.remove());
  if (!repeat) addMsg("user", question);
  const wait = addMsg("bot", scope === "all" ? "Searching all HSBC documents" : "Searching the document");
  $("send").disabled = true;
  try {
    const r = await fetch(API + "/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history, scope, url: current.kind === "legal" ? current.url : "" })
    });
    const d = await r.json();
    if (!d.answer) throw new Error("bad response");
    wait.remove();
    const m = addMsg("bot", d.answer, d.sources, d.scope);
    addChips(m, d.followups, "You could ask next");
    if (d.offer_all) {
      const extra = el("div", "chips");
      const b = el("button", "chip", "Search all HSBC documents instead");
      b.type = "button";
      b.onclick = () => ask(question, "all", true);
      extra.append(b);
      m.append(extra);
    }
    $("log").scrollTop = $("log").scrollHeight;
    if (!repeat) history.push(["User", question]);
    history.push(["Assistant", d.answer]);
  } catch {
    wait.textContent = "Cannot reach the TnC_RAG server. Start it and try again.";
  }
  $("send").disabled = false;
}

async function loadState() {
  const { state, scans = {} } = await chrome.storage.local.get(["state", "scans"]);
  const s = state || { kind: "other", url: "" };
  current = { url: s.url, kind: s.kind, scan: scans[s.url] || null };
  render();
}

$("form").addEventListener("submit", e => {
  e.preventDefault();
  const q = $("q").value.trim();
  if (!q) return;
  $("q").value = "";
  ask(q);
});

$("rescan").onclick = () => chrome.runtime.sendMessage({ type: "refresh", force: true });

chrome.storage.onChanged.addListener(loadState);
loadState();
chrome.runtime.sendMessage({ type: "refresh" });