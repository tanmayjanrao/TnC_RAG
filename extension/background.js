const API = "http://127.0.0.1:8000";
const HOSTS = /(^|\.)hsbc\.(co\.in|bank\.in)$/;
const LEGAL = /terms|conditions|tnc|fees|charges|tariff|privacy|mitc|agreement|policy|sign-?up|apply|key-?fact|kfs|charter|fair-practices|\.pdf/i;
const COLORS = { red: "#c62828", amber: "#ef8f00", green: "#2e7d32", grey: "#7b8794" };
const FRESH = 6 * 60 * 60 * 1000;
const pending = new Set();

chrome.runtime.onInstalled.addListener(() => {
  chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true });
});

function classify(url, title) {
  try {
    const u = new URL(url);
    if (!HOSTS.test(u.hostname)) return "other";
    return LEGAL.test(u.pathname + " " + (title || "")) ? "legal" : "hsbc";
  } catch {
    return "other";
  }
}

async function patchScan(url, value) {
  const { scans = {} } = await chrome.storage.local.get("scans");
  scans[url] = value;
  const keys = Object.keys(scans);
  if (keys.length > 20) {
    keys.sort((a, b) => (scans[a].at || 0) - (scans[b].at || 0))
      .slice(0, keys.length - 20).forEach(k => delete scans[k]);
  }
  await chrome.storage.local.set({ scans });
}

function badge(tabId, scan) {
  let text = "", color = COLORS.grey;
  if (scan) {
    if (scan.status === "scanning") text = "...";
    else if (["error", "unreadable", "incomplete"].includes(scan.status) && !scan.counts) text = "!";
    else if (scan.counts) {
      color = COLORS[scan.status] || COLORS.grey;
      const n = scan.counts.critical + scan.counts.notable;
      text = scan.status === "incomplete" ? "!" : n ? String(n) : "OK";
    }
  }
  chrome.action.setBadgeBackgroundColor({ tabId, color });
  chrome.action.setBadgeText({ tabId, text });
}

async function update(tabId, force = false) {
  let tab;
  try { tab = await chrome.tabs.get(tabId); } catch { return; }
  const url = (tab.url || "").split("#")[0];
  const kind = classify(url, tab.title);
  if (tab.active) await chrome.storage.local.set({ state: { kind, url } });
  if (kind !== "legal") { chrome.action.setBadgeText({ tabId, text: "" }); return; }

  const { scans = {} } = await chrome.storage.local.get("scans");
  const c = scans[url];
  const age = c ? Date.now() - c.at : Infinity;
  const usable = c && (c.status === "scanning" ? age < 180000 : !["error", "incomplete"].includes(c.status) && age < FRESH);
  if (!force && usable) { badge(tabId, c); return; }
  if (pending.has(url)) return;

  pending.add(url);
  await patchScan(url, { status: "scanning", at: Date.now() });
  badge(tabId, { status: "scanning" });
  let result;
  try {
    const r = await fetch(API + "/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, refresh: force })
    });
    result = await r.json();
  } catch {
    result = { status: "error", message: "Cannot reach the TnC_RAG server." };
  }
  result.at = Date.now();
  await patchScan(url, result);
  pending.delete(url);
  badge(tabId, result);
}

chrome.tabs.onUpdated.addListener((id, info) => {
  if (info.status === "complete" || info.url) update(id);
});
chrome.tabs.onActivated.addListener(({ tabId }) => update(tabId));
chrome.runtime.onMessage.addListener(msg => {
  if (msg.type === "refresh") {
    chrome.tabs.query({ active: true, lastFocusedWindow: true })
      .then(([t]) => t && update(t.id, !!msg.force));
  }
});