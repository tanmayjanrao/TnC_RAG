const API = "http://127.0.0.1:8000";
const $ = id => document.getElementById(id);
const DEFAULTS = ["What fees and charges can I be charged?",
  "What if someone makes a fraudulent transaction?",
  "Can the bank change my terms or close my account?"];
const history = [];
let current = { url: "", kind: "other", scan: null };
let rendered = "", lastUrl = null, welcome = null, started = false;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function bannerFor({ kind, scan }) {
  if (kind !== "legal") return ["grey", "Not an HSBC India legal page"];
  if (!scan || scan.status === "scanning") {
    const p = scan && scan.progress;
    if (!p || !p.total) return ["scan", "Scanning this document"];
    const c = scan.counts || {};
    const found = (c.critical || 0) + (c.notable || 0);
    return ["scan", "Scanning: " + p.done + " of " + p.total + " topics checked" + (found ? ", " + found + " flagged so far" : "")];
  }
  if (scan.status === "error") return ["grey", scan.message || "Could not scan this page"];
  if (scan.status === "unreadable") return ["grey", "Too little readable text on this page. You can still ask questions."];
  const c = scan.counts || {};
  const parts = [];
  if (c.critical) parts.push(c.critical + " critical");
  if (c.notable) parts.push(c.notable + " notable");
  if (scan.status === "incomplete") {
    return ["grey", "Scan incomplete: some topics could not be checked. Try Rescan." + (parts.length ? " Found so far: " + parts.join(", ") + "." : "")];
  }
  return [scan.status, parts.length ? parts.join(", ") + " clauses found" : "Nothing serious found"];
}

function flagItem(f, openNow) {
  const d = el("details", "flag " + f.severity);
  d.open = openNow.has(f.headline);
  d.append(el("summary", "", f.headline));
  d.append(el("div", "tag", f.severity + " / " + f.category.replace(/_/g, " ")));
  d.append(el("div", "", f.summary));
  d.append(el("blockquote", "", f.quote));
  const src = [...new Set(f.sources.map(s => s.doc + " p" + s.page))].join(", ");
  d.append(el("div", "meta", "Source: " + src));
  const b = el("button", "explain", "Explain this in simple words");
  b.type = "button";
  b.onclick = () => ask("Explain in simple words: " + f.headline);
  d.append(b);
  return d;
}

function render() {
  const { kind, scan } = current;
  const key = JSON.stringify([current.url, kind, scan && [scan.status,
    scan.progress && scan.progress.done, (scan.flags || []).length, (scan.starters || []).length]]);
  if (key === rendered) return;
  rendered = key;

  if (current.url !== lastUrl) {          // new page: start a fresh conversation about it
    lastUrl = current.url;
    $("log").replaceChildren();
    history.length = 0;
    started = false;
    welcome = null;
    $("flagsBox").open = false;
  }

  const [cls, text] = bannerFor(current);
  $("banner").className = "banner " + cls;
  $("banner").textContent = text;

  const box = $("flagsBox"), list = $("flags");
  const openNow = new Set([...list.querySelectorAll("details.flag[open] > summary")].map(s => s.textContent));
  list.replaceChildren();
  const flags = (scan && scan.flags) || [];
  const main = flags.filter(f => f.severity !== "info");
  const info = flags.filter(f => f.severity === "info");
  box.hidden = !main.length;
  $("flagsSummary").textContent = "Flagged clauses (" + main.length + ")";
  main.forEach(f => list.append(flagItem(f, openNow)));
  if (info.length) {
    const more = el("details");
    more.append(el("summary", "", "Other notes (" + info.length + ")"));
    info.forEach(f => more.append(flagItem(f, openNow)));
    list.append(more);
  }

  let read = "";
  if (kind === "legal" && scan && scan.read) {
    read = "Read: " + scan.doc + ", " + scan.read.pages + " of " + scan.read.total_pages + " pages. Answers use this document only.";
    if (scan.read.unreadable_pages.length) read += " Could not read pages: " + scan.read.unreadable_pages.join(", ") + ".";
  }
  $("readline").textContent = read;
  if (!started) renderWelcome();
}

function addChips(parent, list, label) {
  document.querySelectorAll(".chips").forEach(c => c.remove());
  if (!list || !list.length) return;
  const wrap = el("div", "chips");
  wrap.append(el("div", "chiplabel", label));
  list.forEach(t => {
    const b = el("button", "chip", t);
    b.type = "button";
    b.onclick = () => ask(t);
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
  const own = current.kind === "legal" && current.scan && current.scan.starters && current.scan.starters.length;
  welcome = addMsg("bot", own
    ? "Ask me anything about this document. I answer only from it and show where each answer comes from."
    : "Ask me anything about HSBC India's terms. I answer only from the bank's documents and show where each answer comes from.");
  addChips(welcome, own ? current.scan.starters : DEFAULTS, own ? "Popular questions for this document" : "Try asking");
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