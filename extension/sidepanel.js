const API = "http://127.0.0.1:8000";
const $ = id => document.getElementById(id);
const LABEL = { red: "Critical clauses found", amber: "Notable clauses found", green: "Nothing serious found" };
const history = [];

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

async function loadState() {
  const { state } = await chrome.storage.local.get("state");
  const s = state || { kind: "other" };
  const legal = s.kind === "legal" && s.status;
  $("banner").className = "banner " + (legal ? s.status : "grey");
  $("banner").textContent = legal
    ? LABEL[s.status] + (s.count ? " (" + s.count + ")" : "")
    : "Not an HSBC India legal page";
  $("flagsBox").open = !!legal;
}

function flagCard(f) {
  const c = el("div", "flag " + f.severity);
  c.append(el("div", "tag", f.severity + " / " + f.category.replace(/_/g, " ")));
  c.append(el("div", "head", f.headline));
  c.append(el("div", "", f.summary));
  c.append(el("blockquote", "", f.quote));
  const src = [...new Set(f.sources.map(s => s.doc + " p" + s.page))].join(", ");
  c.append(el("div", "meta", "Source: " + src));
  return c;
}

async function loadFlags() {
  const box = $("flags");
  try {
    const d = await (await fetch(API + "/flags")).json();
    box.replaceChildren();
    d.flags.filter(f => f.severity !== "info").forEach(f => box.append(flagCard(f)));
    const info = d.flags.filter(f => f.severity === "info");
    if (info.length) {
      const more = el("details");
      more.append(el("summary", "", "Other notes (" + info.length + ")"));
      info.forEach(f => more.append(flagCard(f)));
      box.append(more);
    }
    const docs = [...new Set(d.flags.flatMap(f => f.sources.map(s => s.doc)))];
    $("docs").textContent = "Documents referenced: " + docs.join(", ");
  } catch {
    box.textContent = "Cannot reach the TnC_RAG server. Start it, then reopen this panel.";
  }
}

function addMsg(role, text, sources) {
  const m = el("div", "msg " + role, text);
  if (sources && sources.length) {
    m.append(el("div", "src", "Sources: " + sources.map(s => s.doc + " p" + s.page).join(", ")));
  }
  $("log").append(m);
  $("log").scrollTop = $("log").scrollHeight;
  return m;
}

async function ask(question) {
  addMsg("user", question);
  const wait = addMsg("bot", "Searching the documents");
  $("send").disabled = true;
  try {
    const r = await fetch(API + "/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history })
    });
    const d = await r.json();
    wait.remove();
    addMsg("bot", d.answer, d.sources);
    history.push(["User", question], ["Assistant", d.answer]);
  } catch {
    wait.textContent = "Cannot reach the TnC_RAG server. Start it and try again.";
  }
  $("send").disabled = false;
}

function welcome() {
  const m = addMsg("bot", "Ask me about HSBC India fees, interest, notice periods, fraud liability or data sharing. I answer only from the bank's documents and show the source.");
  const chips = el("div", "chips");
  ["What is the late payment fee?", "How long do I have to report a fraudulent transaction?", "Can the bank change my fees?"]
    .forEach(t => {
      const b = el("button", "chip", t);
      b.type = "button";
      b.onclick = () => { chips.remove(); ask(t); };
      chips.append(b);
    });
  m.append(chips);
}

$("form").addEventListener("submit", e => {
  e.preventDefault();
  const q = $("q").value.trim();
  if (!q) return;
  $("q").value = "";
  document.querySelector(".chips")?.remove();
  ask(q);
});

chrome.storage.onChanged.addListener(loadState);
loadState();
loadFlags();
welcome();