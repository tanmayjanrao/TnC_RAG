import heapq
import json
import math
import random
import sys

import numpy as np

M, M0, EFC, EFS = 16, 32, 100, 10   # Chroma's defaults: M=16, construction_ef=100, search_ef=10
ML = 1 / math.log(M)


class HNSW:
    """Small HNSW index. Vectors must be unit length, distance = 1 - cosine."""

    def __init__(self, vecs):
        self.v = vecs
        self.links = []   # links[node][layer] = list of neighbour ids
        self.level = []   # top layer of each node
        self.entry, self.top = None, -1

    def dist(self, q, ids):
        return 1 - self.v[ids] @ q

    def search_layer(self, q, entry, ef, layer):
        """Greedy best-first search on one layer. Returns (nearest sorted, visited ids)."""
        seen = set(entry)
        cand = [(float(d), i) for d, i in zip(self.dist(q, entry), entry)]
        best = [(-d, i) for d, i in cand]
        heapq.heapify(cand)
        heapq.heapify(best)
        while cand:
            d, i = heapq.heappop(cand)
            if len(best) >= ef and d > -best[0][0]:
                break
            nb = [n for n in self.links[i][layer] if n not in seen]
            seen.update(nb)
            if not nb:
                continue
            for dn, n in zip(self.dist(q, nb), nb):
                dn = float(dn)
                if len(best) < ef or dn < -best[0][0]:
                    heapq.heappush(cand, (dn, n))
                    heapq.heappush(best, (-dn, n))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-d, i) for d, i in best), seen

    def add(self, i):
        lvl = int(-math.log(1 - random.random()) * ML)   # most nodes 0, few reach higher layers
        self.level.append(lvl)
        self.links.append([[] for _ in range(lvl + 1)])
        if self.entry is None:
            self.entry, self.top = i, lvl
            return
        q, ep = self.v[i], [self.entry]
        for layer in range(self.top, lvl, -1):          # drop down to the node's own layer
            ep = [self.search_layer(q, ep, 1, layer)[0][0][1]]
        for layer in range(min(lvl, self.top), -1, -1):  # connect on every layer it lives on
            found, _ = self.search_layer(q, ep, EFC, layer)
            cap = M0 if layer == 0 else M
            self.links[i][layer] = [n for _, n in found[:M]]
            for n in self.links[i][layer]:
                self.links[n][layer].append(i)
                if len(self.links[n][layer]) > cap:      # keep only the nearest `cap`
                    nl = self.links[n][layer]
                    order = np.argsort(self.dist(self.v[n], nl))[:cap]
                    self.links[n][layer] = [nl[k] for k in order]
            ep = [n for _, n in found]
        if lvl > self.top:
            self.entry, self.top = i, lvl

    def search(self, q, k=5, ef=EFS):
        ep, trail = [self.entry], {}
        for layer in range(self.top, -1, -1):
            found, seen = self.search_layer(q, ep, ef if layer == 0 else 1, layer)
            trail[layer] = {"visited": sorted(seen), "pick": found[0][1]}
            ep = [found[0][1]]
        return found[:k], trail


def build_page(V, docs, metas, qvec, query, out):
    random.seed(1)
    n = len(V)
    h = HNSW(V)
    for i in range(n):
        h.add(i)
        if i % 250 == 0:
            print(f"building graph: {i}/{n}")

    # 3-D positions: project every vector onto its three main directions (PCA)
    mean = V.mean(0)
    _, _, vt = np.linalg.svd(V - mean, full_matrices=False)
    xyz = (V - mean) @ vt[:3].T
    qxyz = (qvec - mean) @ vt[:3].T
    scale = 100 / np.abs(xyz).max(0)
    xyz, qxyz = xyz * scale, qxyz * scale

    found, trail = h.search(qvec)
    data = {
        "nodes": [{"x": round(float(xyz[i][0]), 2), "y": round(float(xyz[i][1]), 2),
                   "z": round(float(xyz[i][2]), 2),
                   "doc": metas[i]["doc"], "page": metas[i]["page"], "type": metas[i]["type"],
                   "level": h.level[i], "s": round(float(V[i] @ qvec), 3),
                   "text": docs[i][:320]} for i in range(n)],
        "edges": [[[a, b, round(float(V[a] @ V[b]), 3)] for a, b in sorted(
                      {(min(a, b), max(a, b)) for a in range(n) if h.level[a] >= L
                       for b in h.links[a][L]})] for L in range(h.top + 1)],
        "entry": h.entry, "top": h.top, "query": query,
        "q": [round(float(v), 2) for v in qxyz],
        "result": [i for _, i in found],
        "trail": {str(L): t for L, t in trail.items()},
    }
    page = HTML.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"saved {out}: {n} nodes, layers 0-{h.top}, "
          + ", ".join(f"L{L}: {len(e)} edges" for L, e in enumerate(data["edges"])))


def main():
    from index import db, ef, PREFIX   # loads the embedding model
    query = " ".join(sys.argv[1:]) or "late payment fee"
    col = db.get_collection("hsbc", embedding_function=ef)
    d = col.get(include=["embeddings", "documents", "metadatas"])
    V = np.array(d["embeddings"], dtype=np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    q = np.array(ef([PREFIX + query])[0], dtype=np.float32)
    q /= np.linalg.norm(q)
    build_page(V, d["documents"], d["metadatas"], q, query, "data/hnsw_graph_3d.html")


HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>HNSW graph 3D</title>
<style>
html,body{margin:0;height:100%;overflow:hidden;background:#02030a;color:#cfe0ff;font-family:ui-monospace,Consolas,monospace}
canvas{display:block}
.panel{position:fixed;background:rgba(8,12,28,.72);border:1px solid #24365f;border-radius:10px;padding:12px 14px;backdrop-filter:blur(6px);font-size:12px}
#ui{top:12px;left:12px;width:310px}
#res{top:12px;right:12px;width:340px;max-height:calc(100vh - 44px);overflow:auto}
#card{left:12px;bottom:12px;width:350px;max-height:46vh;overflow:auto;display:none;border-color:#5cf}
h1{margin:0 0 6px;font-size:20px;letter-spacing:2px;color:#fff}
h1 span{color:#5cf}
h2{margin:0 0 8px;font-size:13px;color:#8fb4ff}
button{margin:6px 6px 0 0;padding:6px 10px;background:#0d1a3a;color:#cfe0ff;border:1px solid #3a5aa8;border-radius:6px;cursor:pointer;font-family:inherit;font-size:12px}
button:hover{background:#1a2f66}
button.on{background:#5cf;color:#001;border-color:#5cf}
#status{margin-top:10px;color:#ffb74d;min-height:34px}
#hint{margin-top:8px;color:#6f86b8;line-height:1.5}
#stats div{margin:2px 0}
ol{margin:0;padding-left:18px}
li{margin-bottom:8px;line-height:1.4}
li b{color:#39ff7a}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}
#docs{margin-top:10px;border-top:1px solid #24365f;padding-top:8px;line-height:1.7}
#tip{position:fixed;display:none;max-width:400px;padding:8px 10px;background:rgba(8,12,28,.92);border:1px solid #5cf;border-radius:6px;font-size:12px;pointer-events:none;color:#fff}
.lab{position:fixed;display:none;padding:2px 6px;background:rgba(0,40,20,.8);border:1px solid #39ff7a;border-radius:4px;color:#9fffc0;font-size:11px;pointer-events:none;white-space:nowrap}
.lab.nb{background:rgba(0,30,40,.85);border-color:#33ffff;color:#b8ffff}
.nbrow{margin:3px 0;padding:4px 6px;border:1px solid #24365f;border-radius:5px;cursor:pointer;line-height:1.35}
.nbrow:hover{background:#12254d;border-color:#5cf}
.sim{color:#33ffff;font-weight:bold}
.big{color:#fff;font-size:13px}
</style></head><body>
<div id="ui" class="panel">
  <h1>HNSW <span>GRAPH 3D</span></h1>
  <div id="stats"></div>
  <button id="bView"></button><button id="bReplay">Replay search</button>
  <button id="bRide">Ride the search</button><button id="bHeat">Heatmap</button>
  <button id="bSpin"></button><button id="bL0"></button><button id="bReset">Reset view</button>
  <div id="status"></div>
  <div id="hint">drag = orbit &middot; right-drag or shift-drag = pan &middot; scroll = zoom<br>W A S D = fly &middot; Q / E = down / up &middot; hold Shift = fast<br>click a chunk = fly to it &middot; Esc = reset</div>
</div>
<div id="res" class="panel"><h2>Query: <span id="q" style="color:#fff"></span></h2><ol id="rl"></ol><div id="docs"></div></div>
<div id="card" class="panel"></div>
<div id="tip"></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const FLOOR_GAP = 80, FLOOR_SQ = 0.12, R = 112;
let gap = 0, squash = 1, tGap = FLOOR_GAP, tSq = FLOOR_SQ, floors = true, spin = true;
let az = 0.6, pol = 1.15, dist = 340, tDist = 340;
const tgt = { x: 0, y: 0, z: 0 }, tTgt = { x: 0, y: 0, z: 0 };
let focus = null, sel = null, ride = false, heat = 0, tHeat = 0;
const U = { uGap: { value: 0 }, uSquash: { value: 1 }, uMid: { value: 0 }, uScale: { value: 600 }, uTime: { value: 0 }, uHeat: { value: 0 } };

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
document.body.prepend(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(55, innerWidth / innerHeight, 0.5, 5000);

// ---------- colours and shaders ----------
const docs = [...new Set(D.nodes.map(n => n.doc))];
const cache = {};
const C = d => cache[d] || (cache[d] = new THREE.Color().setHSL(docs.indexOf(d) / docs.length, 0.85, 0.62));
const sims = D.nodes.map(n => n.s), sMin = Math.min(...sims), sMax = Math.max(...sims);
D.nodes.forEach(n => { n.h = (n.s - sMin) / (sMax - sMin || 1); });

const PLACE = `uniform float uGap; uniform float uSquash; uniform float uMid;
vec3 place(vec3 p, float L){ return vec3(p.x, p.y * uSquash + L * uGap - uMid, p.z); }
float fog(float z){ return clamp(1.5 - z / 800.0, 0.12, 1.0); }`;
const VP = PLACE + `attribute float aLayer; attribute float aSize; attribute vec3 aColor; attribute float aAlpha; attribute float aSim;
uniform float uScale; uniform float uTime; uniform float uHeat; varying vec3 vC; varying float vA;
vec3 ramp(float t){ vec3 a = vec3(0.1, 0.25, 1.0), b = vec3(1.0, 0.2, 0.6), c = vec3(1.0, 0.9, 0.3);
  return mix(mix(a, b, clamp(t * 2.0, 0.0, 1.0)), c, clamp(t * 2.0 - 1.0, 0.0, 1.0)); }
void main(){
  vec3 p = place(position, aLayer);
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * mv;
  float on = uHeat * step(0.0, aSim);
  float s = pow(max(aSim, 0.0), 2.5);
  float tw = 1.0 + 0.18 * sin(uTime * 2.2 + position.x * 0.31 + position.z * 0.23);
  gl_PointSize = min(aSize * tw * (1.0 + on * s * 3.0) * uScale / (-mv.z), 60.0);
  vC = mix(aColor, ramp(pow(max(aSim, 0.0), 0.7)), on);
  vA = aAlpha * fog(-mv.z) * mix(1.0, 0.25 + 0.75 * s, on);
}`;
const FP = `varying vec3 vC; varying float vA;
void main(){ float d = length(gl_PointCoord - 0.5) * 2.0; if (d > 1.0) discard;
float g = pow(1.0 - d, 1.7); float core = pow(1.0 - d, 6.0);
gl_FragColor = vec4(mix(vC, vec3(1.0), core * 0.7), g * vA); }`;
const VL = PLACE + `attribute float aLayer; attribute vec3 aColor; attribute float aAlpha; varying vec3 vC; varying float vA;
void main(){ vec4 mv = modelViewMatrix * vec4(place(position, aLayer), 1.0);
gl_Position = projectionMatrix * mv; vC = aColor; vA = aAlpha * fog(-mv.z); }`;
const FL = `varying vec3 vC; varying float vA; void main(){ gl_FragColor = vec4(vC, vA); }`;
const mat = (vs, fs) => new THREE.ShaderMaterial({ uniforms: U, vertexShader: vs, fragmentShader: fs, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false });
function geo(P, L, Col, A, S, H) {
  const g = new THREE.BufferGeometry();
  const add = (n, arr, k) => g.setAttribute(n, new THREE.BufferAttribute(new Float32Array(arr), k));
  add('position', P, 3); add('aLayer', L, 1); add('aColor', Col, 3); add('aAlpha', A, 1);
  if (S) { add('aSize', S, 1); add('aSim', H || new Array(L.length).fill(-1), 1); }
  return g;
}
function put(obj) { obj.frustumCulled = false; scene.add(obj); return obj; }

// ---------- nodes: one glowing point per (chunk, layer) ----------
const slot = [];
{
  const P = [], L = [], Cc = [], A = [], S = [], H = [];
  D.nodes.forEach((n, i) => {
    const c = C(n.doc);
    for (let l = 0; l <= n.level; l++) {
      P.push(n.x, n.y, n.z); L.push(l); Cc.push(c.r, c.g, c.b);
      S.push(l ? 10 + l * 4 : 3 + n.level * 1.5); A.push(l ? 1 : 0.85); H.push(n.h); slot.push([i, l]);
    }
  });
  put(new THREE.Points(geo(P, L, Cc, A, S, H), mat(VP, FP)));
}

// ---------- edges ----------
function edgeGeo(layers) {
  const P = [], L = [], Cc = [], A = [];
  for (const l of layers) {
    const a = l === 0 ? 0.08 : (l === 1 ? 0.4 : 0.7);
    for (const e of D.edges[l]) for (const id of [e[0], e[1]]) {
      const n = D.nodes[id], c = C(n.doc);
      P.push(n.x, n.y, n.z); L.push(l); Cc.push(c.r, c.g, c.b); A.push(a);
    }
  }
  return geo(P, L, Cc, A);
}
const lines0 = put(new THREE.LineSegments(edgeGeo([0]), mat(VL, FL)));
if (D.top > 0) put(new THREE.LineSegments(edgeGeo([...Array(D.top).keys()].map(i => i + 1)), mat(VL, FL)));
{
  const P = [], L = [], Cc = [], A = [];
  D.nodes.forEach(n => { for (let l = 0; l < n.level; l++) for (const ll of [l, l + 1]) { P.push(n.x, n.y, n.z); L.push(ll); Cc.push(0.6, 0.8, 1); A.push(0.3); } });
  if (P.length) put(new THREE.LineSegments(geo(P, L, Cc, A), mat(VL, FL)));
}
{
  const P = [], L = [], Cc = [], A = [], cs = [[-R, -R], [R, -R], [R, R], [-R, R]];
  for (let l = 0; l <= D.top; l++) for (let k = 0; k < 4; k++) for (const q of [cs[k], cs[(k + 1) % 4]]) { P.push(q[0], 0, q[1]); L.push(l); Cc.push(0.35, 0.55, 1); A.push(0.45); }
  put(new THREE.LineSegments(geo(P, L, Cc, A), mat(VL, FL)));
}

// ---------- labels, stars, sprites ----------
function textSprite(txt) {
  const c = document.createElement('canvas'); c.width = 1024; c.height = 96;
  const g = c.getContext('2d'); g.font = 'bold 30px monospace'; g.fillStyle = '#8fb4ff'; g.fillText(txt, 8, 60);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false }));
  s.scale.set(220, 20.6, 1); scene.add(s); return s;
}
const layerLabels = [];
for (let l = 0; l <= D.top; l++) layerLabels.push(textSprite(`LAYER ${l}  |  ${D.nodes.filter(n => n.level >= l).length} nodes  |  ${D.edges[l].length} links`));
{
  const P = [];
  for (let i = 0; i < 1400; i++) { const r = 900 + Math.random() * 2200, a = Math.random() * 6.283, b = Math.acos(2 * Math.random() - 1); P.push(r * Math.sin(b) * Math.cos(a), r * Math.cos(b), r * Math.sin(b) * Math.sin(a)); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(P), 3));
  scene.add(new THREE.Points(g, new THREE.PointsMaterial({ size: 2, color: 0x8899cc, transparent: true, opacity: 0.6, sizeAttenuation: false })));
}
const glow = (() => {
  const c = document.createElement('canvas'); c.width = c.height = 128; const g = c.getContext('2d');
  const gr = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.25, 'rgba(255,255,255,.6)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = gr; g.fillRect(0, 0, 128, 128); return new THREE.CanvasTexture(c);
})();
function sprite(col, size, opacity) {
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: glow, color: col, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, opacity: opacity === undefined ? 1 : opacity }));
  s.scale.set(size, size, 1); scene.add(s); return s;
}
// a soft coloured cloud over each document's cluster on layer 0
const nebulae = docs.map(d => {
  const ns = D.nodes.filter(n => n.doc === d);
  const m = ns.reduce((a, n) => [a[0] + n.x / ns.length, a[1] + n.y / ns.length, a[2] + n.z / ns.length], [0, 0, 0]);
  const s = sprite(C(d), 130, 0.1); return { s, m };
});

// ---------- positions ----------
const mid = () => D.top * gap / 2;
function worldXYZ(x, y, z, l, out) { return out.set(x, y * squash + l * gap - mid(), z); }
function world(i, l, out) { const n = D.nodes[i]; return worldXYZ(n.x, n.y, n.z, l, out); }
const adj = D.edges.map(es => {
  const m = new Map(), add = (a, b, s) => { if (!m.has(a)) m.set(a, []); m.get(a).push([b, s]); };
  for (const e of es) { add(e[0], e[1], e[2]); add(e[1], e[0], e[2]); }
  return m;
});

// ---------- the search, replayed as an animation ----------
const visited = {}, picks = {};
for (let l = 0; l <= D.top; l++) {
  const P = [], L = [], Cc = [], A = [], S = [];
  for (const id of D.trail[l].visited) { const n = D.nodes[id]; P.push(n.x, n.y, n.z); L.push(l); Cc.push(1, 0.55, 0.1); A.push(1); S.push(l ? 22 + l * 4 : 9); }
  visited[l] = put(new THREE.Points(geo(P, L, Cc, A, S), mat(VP, FP))); visited[l].visible = false;
  picks[l] = sprite(0xff2d2d, 16); picks[l].visible = false;
}
const res = D.result.map(() => sprite(0x39ff7a, 14));
const qs = sprite(0xffffff, 22);
const probe = sprite(0xffffff, 30);
function makeLab(cls) { const d = document.createElement('div'); d.className = cls; document.body.appendChild(d); return d; }
const labs = D.result.map((id, r) => { const d = makeLab('lab'); d.textContent = `${r + 1} | ${D.nodes[id].doc} p${D.nodes[id].page}`; return d; });
const TR = new Float32Array(3 * 4000); let trN = 0;
const trGeo = new THREE.BufferGeometry(); trGeo.setAttribute('position', new THREE.BufferAttribute(TR, 3)); trGeo.setDrawRange(0, 0);
put(new THREE.Line(trGeo, new THREE.LineBasicMaterial({ color: 0x9fe8ff, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending })));

const wp = [];
{
  let prev = D.entry;
  for (let l = D.top; l >= 0; l--) { wp.push({ id: prev, L: l, reveal: l }); const p = D.trail[l].pick; wp.push({ id: p, L: l, pick: l }); prev = p; }
  D.result.slice(1).forEach(id => wp.push({ id, L: 0 }));
}
let seg = 0, segT = 0, running = false;
const A = new THREE.Vector3(), B = new THREE.Vector3(), V = new THREE.Vector3();
function arrive(k) {
  const w = wp[k];
  if (w.reveal !== undefined) { visited[w.reveal].visible = true; $('status').textContent = `Layer ${w.reveal}: greedy search, checked ${D.trail[w.reveal].visited.length} nodes (orange)`; }
  if (w.pick !== undefined) picks[w.pick].visible = true;
}
function startSearch() {
  for (const l in visited) { visited[l].visible = false; picks[l].visible = false; }
  res.forEach(s => { s.visible = false; }); labs.forEach(d => { d.style.display = 'none'; });
  trN = 0; trGeo.setDrawRange(0, 0); seg = 0; segT = 0; running = true; arrive(0);
}
function finish() {
  res.forEach(s => { s.visible = true; }); labs.forEach(d => { d.style.display = 'block'; });
  $('status').textContent = 'Done: green = the 5 closest chunks found in layer 0';
  if (ride) { ride = false; $('bRide').classList.remove('on'); tTgt.x = tTgt.y = tTgt.z = 0; tDist = 340; }
}
function stepSearch(dt) {
  if (!running) return;
  segT += dt / 1.15;
  if (segT >= 1) { seg++; segT = 0; arrive(seg); if (seg >= wp.length - 1) { running = false; finish(); return; } }
  const a = wp[seg], b = wp[seg + 1], t = segT * segT * (3 - 2 * segT);
  world(a.id, a.L, A); world(b.id, b.L, B);
  probe.position.lerpVectors(A, B, t);
  if (a.L === b.L) probe.position.y += Math.sin(Math.PI * t) * 10;
  if (trN < 4000) { TR[3 * trN] = probe.position.x; TR[3 * trN + 1] = probe.position.y; TR[3 * trN + 2] = probe.position.z; trN++; trGeo.setDrawRange(0, trN); trGeo.attributes.position.needsUpdate = true; }
}

// ---------- selecting a chunk: halos, pulses, labels and a detail card ----------
let nbPts = null, pulse = null, pulseData = null;
const selDot = sprite(0x33ffff, 26); selDot.visible = false;
const nbLabs = [0, 1, 2, 3].map(() => makeLab('lab nb'));
let nbShown = [];
const esc = s => s.replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
function clearSel() {
  for (const o of [nbPts, pulse]) if (o) scene.remove(o);
  nbPts = pulse = pulseData = null; nbShown = []; nbLabs.forEach(d => { d.style.display = 'none'; });
}
function select(h) {
  clearSel(); sel = h; selDot.visible = !!h;
  if (!h) { $('card').style.display = 'none'; return; }
  const [i, l] = h, n = D.nodes[i];
  const nb = (adj[l].get(i) || []).slice().sort((a, b) => b[1] - a[1]);
  if (nb.length) {
    const P = [], Ls = [], Cc = [], Al = [], S = [], pp = [], pl = [], pc = [], pa = [], ps = [];
    pulseData = [];
    nb.forEach(([b, s]) => {
      const m = D.nodes[b]; P.push(m.x, m.y, m.z); Ls.push(l); Cc.push(0.2, 1, 1); Al.push(1); S.push(l ? 16 : 9);
      for (let k = 0; k < 3; k++) { pulseData.push([n, m, k / 3 + Math.random() * 0.1]); pp.push(n.x, n.y, n.z); pl.push(l); pc.push(0.7, 1, 1); pa.push(1); ps.push(5); }
    });
    nbPts = put(new THREE.Points(geo(P, Ls, Cc, Al, S), mat(VP, FP)));
    pulse = put(new THREE.Points(geo(pp, pl, pc, pa, ps), mat(VP, FP)));
    nbShown = nb.slice(0, 4).map(x => x[0]);
    nbShown.forEach((id, k) => { nbLabs[k].textContent = `${D.nodes[id].doc} p${D.nodes[id].page}`; nbLabs[k].style.display = 'block'; });
  }
  const avg = nb.length ? (nb.reduce((a, x) => a + x[1], 0) / nb.length).toFixed(3) : '-';
  const card = $('card');
  card.innerHTML = `<h2>Chunk #${i}</h2><div class="big"><b>${esc(n.doc)}</b> p${n.page} (${n.type})</div>
    <div>on layers 0-${n.level} &middot; you are on layer <b>${l}</b></div>
    <div>${nb.length} links here, average similarity ${avg}</div>
    <div>similarity to your query: <span class="sim">${n.s.toFixed(3)}</span></div>
    <div style="margin:8px 0;color:#fff">${esc(n.text)}</div>
    ${l < n.level ? `<button data-go="${i},${l + 1}">go up to layer ${l + 1}</button>` : ''}
    ${l > 0 ? `<button data-go="${i},${l - 1}">go down to layer ${l - 1}</button>` : ''}
    <div style="margin-top:8px;color:#8fb4ff">Closest linked chunks (click to fly there):</div>
    ${nb.slice(0, 6).map(([b, s]) => `<div class="nbrow" data-go="${b},${l}"><span class="sim">${s.toFixed(3)}</span> <b>${esc(D.nodes[b].doc)}</b> p${D.nodes[b].page}<br>${esc(D.nodes[b].text.slice(0, 90))}...</div>`).join('')}`;
  card.style.display = 'block';
}
function flyTo(h) { focus = h; ride = false; select(h); tDist = 55; }
$('card').onclick = e => { const t = e.target.closest('[data-go]'); if (t) { const [a, b] = t.dataset.go.split(',').map(Number); flyTo([a, b]); } };
function resetView() {
  focus = null; ride = false; select(null);
  tTgt.x = tTgt.y = tTgt.z = 0; tDist = 340; pol = 1.15; $('bRide').classList.remove('on');
}

// ---------- panels and buttons ----------
$('q').textContent = '"' + D.query + '"';
$('rl').innerHTML = D.result.map(id => { const n = D.nodes[id]; return `<li><b>${esc(n.doc)}</b> p${n.page} (${n.type}) &middot; sim ${n.s.toFixed(3)}<br>${esc(n.text.slice(0, 130))}...</li>`; }).join('');
$('docs').innerHTML = docs.map(d => { const c = C(d); return `<div><span class="dot" style="background:#${c.getHexString()}"></span>${d}</div>`; }).join('');
$('stats').innerHTML = `<div>${D.nodes.length} chunks &middot; ${D.top + 1} layers</div>` +
  D.edges.map((e, l) => `<div>layer ${l}: ${D.nodes.filter(n => n.level >= l).length} nodes, ${e.length} links</div>`).join('');
const setView = () => { $('bView').textContent = 'View: ' + (floors ? 'floors' : 'cloud'); };
$('bView').onclick = () => { floors = !floors; tGap = floors ? FLOOR_GAP : 0; tSq = floors ? FLOOR_SQ : 1; setView(); };
$('bReplay').onclick = startSearch;
$('bRide').onclick = () => { focus = null; select(null); startSearch(); ride = true; tDist = 120; $('bRide').classList.add('on'); };
$('bHeat').onclick = () => { tHeat = tHeat ? 0 : 1; $('bHeat').classList.toggle('on', !!tHeat); };
$('bSpin').onclick = () => { spin = !spin; $('bSpin').textContent = 'Auto-rotate: ' + (spin ? 'on' : 'off'); };
$('bL0').onclick = () => { lines0.visible = !lines0.visible; $('bL0').textContent = 'Layer 0 links: ' + (lines0.visible ? 'on' : 'off'); };
$('bReset').onclick = resetView;
setView(); $('bSpin').textContent = 'Auto-rotate: on'; $('bL0').textContent = 'Layer 0 links: on';

// ---------- camera, mouse and keyboard ----------
function cam() {
  const k = 0.08;
  tgt.x += (tTgt.x - tgt.x) * k; tgt.y += (tTgt.y - tgt.y) * k; tgt.z += (tTgt.z - tgt.z) * k;
  dist += (tDist - dist) * k;
  camera.position.set(tgt.x + dist * Math.sin(pol) * Math.sin(az), tgt.y + dist * Math.cos(pol), tgt.z + dist * Math.sin(pol) * Math.cos(az));
  camera.lookAt(tgt.x, tgt.y, tgt.z);
}
function nearest(mx, my) {
  let best = null, bd = 160;
  for (const [i, l] of slot) {
    world(i, l, V); V.project(camera); if (V.z > 1) continue;
    const x = (V.x * 0.5 + 0.5) * innerWidth, y = (-V.y * 0.5 + 0.5) * innerHeight, d = (x - mx) ** 2 + (y - my) ** 2;
    if (d < bd) { bd = d; best = [i, l]; }
  }
  return best;
}
const cv = renderer.domElement;
let drag = null;
cv.oncontextmenu = e => e.preventDefault();
cv.onmousedown = e => { drag = { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY, pan: e.button === 2 || e.shiftKey }; };
window.onmouseup = e => {
  if (drag && Math.abs(e.clientX - drag.sx) + Math.abs(e.clientY - drag.sy) < 4) { const h = nearest(e.clientX, e.clientY); if (h) flyTo(h); else { focus = null; select(null); } }
  drag = null;
};
cv.onmousemove = e => {
  if (drag) {
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
    if (drag.pan) {
      const k = dist * 0.0018; focus = null; ride = false;
      tTgt.x -= Math.cos(az) * dx * k; tTgt.z += Math.sin(az) * dx * k; tTgt.y += dy * k;
      tgt.x = tTgt.x; tgt.y = tTgt.y; tgt.z = tTgt.z;
    } else { az -= dx * 0.006; pol = Math.min(3, Math.max(0.15, pol - dy * 0.006)); }
    return;
  }
  const h = nearest(e.clientX, e.clientY), tip = $('tip');
  if (!h) { tip.style.display = 'none'; return; }
  const n = D.nodes[h[0]];
  tip.innerHTML = `<b>${esc(n.doc)}</b> p${n.page} (${n.type})<br>layer ${h[1]} of 0-${n.level} | ${(adj[h[1]].get(h[0]) || []).length} links here | query sim ${n.s.toFixed(3)}<br>${esc(n.text)}`;
  tip.style.display = 'block'; tip.style.left = e.clientX + 14 + 'px'; tip.style.top = e.clientY + 14 + 'px';
};
cv.onwheel = e => { e.preventDefault(); tDist = Math.min(1200, Math.max(12, tDist * Math.exp(e.deltaY * 0.001))); };
const keys = {};
window.onkeydown = e => { keys[e.key.toLowerCase()] = true; if (e.key === 'Escape') resetView(); };
window.onkeyup = e => { keys[e.key.toLowerCase()] = false; };
window.onresize = () => { renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); };
function fly(dt) {
  const f = (keys['w'] ? 1 : 0) - (keys['s'] ? 1 : 0), r = (keys['d'] ? 1 : 0) - (keys['a'] ? 1 : 0), u = (keys['e'] ? 1 : 0) - (keys['q'] ? 1 : 0);
  if (!f && !r && !u) return;
  const sp = dt * (0.9 + (keys['shift'] ? 2.4 : 0)) * Math.max(dist, 30);
  focus = null; ride = false;
  tTgt.x += (-Math.sin(az) * f + Math.cos(az) * r) * sp;
  tTgt.z += (-Math.cos(az) * f - Math.sin(az) * r) * sp;
  tTgt.y += u * sp;
}

// ---------- loop ----------
let last = 0;
function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  gap += (tGap - gap) * 0.05; squash += (tSq - squash) * 0.05; heat += (tHeat - heat) * 0.06;
  U.uGap.value = gap; U.uSquash.value = squash; U.uMid.value = mid(); U.uScale.value = innerHeight * 0.6;
  U.uTime.value = now / 1000; U.uHeat.value = heat;
  fly(dt);
  if (focus) { world(focus[0], focus[1], V); tTgt.x = V.x; tTgt.y = V.y; tTgt.z = V.z; }
  if (ride && running) { tTgt.x = probe.position.x; tTgt.y = probe.position.y; tTgt.z = probe.position.z; }
  if (spin && !drag && !focus) az += dt * 0.12; else if (focus && !drag) az += dt * 0.05;
  cam();
  layerLabels.forEach((s, l) => { s.position.set(-R + 110, l * gap - mid() + 8, R + 4); s.visible = gap > 10; });
  nebulae.forEach(o => worldXYZ(o.m[0], o.m[1], o.m[2], 0, o.s.position));
  stepSearch(dt);
  for (let l = 0; l <= D.top; l++) world(D.trail[l].pick, l, picks[l].position);
  D.result.forEach((id, r) => {
    world(id, 0, res[r].position);
    if (labs[r].style.display === 'block') { V.copy(res[r].position).project(camera); labs[r].style.left = (V.x * 0.5 + 0.5) * innerWidth + 12 + 'px'; labs[r].style.top = (-V.y * 0.5 + 0.5) * innerHeight - 8 + 'px'; }
  });
  worldXYZ(D.q[0], D.q[1], D.q[2], 0, qs.position);
  if (sel) {
    world(sel[0], sel[1], selDot.position);
    nbShown.forEach((id, k) => { world(id, sel[1], V).project(camera); nbLabs[k].style.left = (V.x * 0.5 + 0.5) * innerWidth + 12 + 'px'; nbLabs[k].style.top = (-V.y * 0.5 + 0.5) * innerHeight - 8 + 'px'; });
    if (pulse) {
      const pos = pulse.geometry.attributes.position.array, t = now / 1000 * 0.45;
      pulseData.forEach(([a, b, off], k) => { const ph = (t + off) % 1; pos[3 * k] = a.x + (b.x - a.x) * ph; pos[3 * k + 1] = a.y + (b.y - a.y) * ph; pos[3 * k + 2] = a.z + (b.z - a.z) * ph; });
      pulse.geometry.attributes.position.needsUpdate = true;
    }
  }
  if (!running && !trN) probe.position.copy(qs.position);
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
setTimeout(startSearch, 2500);
</script></body></html>
"""

if __name__ == "__main__":
    main()