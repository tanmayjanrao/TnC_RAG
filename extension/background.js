const API = "http://127.0.0.1:8000";
const HOSTS = /(^|\.)hsbc\.(co\.in|bank\.in)$/;
const LEGAL = /terms|conditions|tnc|fees|charges|tariff|privacy|mitc|agreement|policy|sign-?up|apply|key-?fact|kfs|charter|fair-practices|\.pdf/i;
const COLORS = { red: "#c62828", amber: "#ef8f00", green: "#2e7d32" };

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

async function getFlags() {
  const { cache } = await chrome.storage.local.get("cache");
  if (cache && Date.now() - cache.at < 10 * 60 * 1000) return cache.data;
  try {
    const data = await (await fetch(API + "/flags")).json();
    await chrome.storage.local.set({ cache: { at: Date.now(), data } });
    return data;
  } catch {
    return cache ? cache.data : null;
  }
}

async function update(tabId) {
  let tab;
  try { tab = await chrome.tabs.get(tabId); } catch { return; }
  const kind = classify(tab.url || "", tab.title);
  let state = { kind, url: tab.url || "" };
  let text = "";
  if (kind === "legal") {
    const flags = await getFlags();
    if (flags) {
      const count = flags.flags.filter(f => f.severity !== "info").length;
      state = { ...state, status: flags.status, count };
      text = flags.status === "green" ? "OK" : String(count);
      chrome.action.setBadgeBackgroundColor({ tabId, color: COLORS[flags.status] });
    }
  }
  chrome.action.setBadgeText({ tabId, text });
  chrome.action.setTitle({ tabId, title: kind === "legal" ? "TnC_RAG: HSBC India legal page" : "TnC_RAG" });
  if (tab.active) chrome.storage.local.set({ state });
}

chrome.tabs.onUpdated.addListener((id, info) => {
  if (info.status === "complete" || info.url) update(id);
});
chrome.tabs.onActivated.addListener(({ tabId }) => update(tabId));