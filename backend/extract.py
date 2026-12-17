import base64
import glob
import json
import os
import re
import sys
import unicodedata

import pymupdf

RS = re.compile(r"`\s*(?=\d)")
NUM = re.compile(r"\d[\d,]*\.?\d*")
DATE = re.compile(r"\b\d{1,2}(?:st|nd|rd|th)?[\s-]+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b")
ILLUSTRATIVE = re.compile(r"\bi\.e\.|\bhence\b|\bfor example\b", re.I)
VARIANT_RE = re.compile(r"card|add-on|primary|platinum|premier|smart value", re.I)


def is_variant(t):
    return len(t) < 45 and bool(VARIANT_RE.search(t))
FIG = re.compile(r"₹\s?\d[\d,]*(?:\.\d+)?|\d+(?:\.\d+)?\s?%|\d+\s?(?:days?|months?|years?)", re.I)
MARK = re.compile(r"[*#†‡]+")
FOOTNOTE = re.compile(r"^([*#†‡]+|\d{1,2})[\s.):]+(\S.{14,})$")

VISION_MODEL = "claude-sonnet-5-5"
VISION_CACHE = "data/hsbc/vision_cache.json"


def clean(s):
    s = unicodedata.normalize("NFKC", s or "")
    s = RS.sub("₹", s)
    return re.sub(r"\s+", " ", s).strip()


def nums(s):
    return {n.rstrip(".,").replace(",", "") for n in NUM.findall(s)}


def figures(s):
    return [re.sub(r"\s+", " ", f).strip() for f in FIG.findall(s)]


def has_header(first, ncols):
    return (ncols >= 3 and all(c and c.strip() for c in first)
            and not any(re.search(r"\d", c) for c in first))


def col_starts(t):
    """x positions where columns start, keeping only those seen in at least 40% of rows."""
    xs = []
    for r in t.rows:
        xs += [c[0] for c in r.cells if c]
    xs.sort()
    clusters = []
    for x in xs:
        if clusters and x - clusters[-1][-1] <= 4:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    need = max(1, int(0.4 * len(t.rows)))
    return [min(c) for c in clusters if len(c) >= need]


def row_text(page, bbox, starts=None):
    """Row text in column order (left column first), superscripts removed and returned apart."""
    x0, y0, x1, y1 = bbox
    d = page.get_text("dict", clip=pymupdf.Rect(x0 - 2, y0 - 2, x1 + 2, y1 + 2))
    lines, sups = [], []
    for blk in d["blocks"]:
        for line in blk.get("lines", []):
            spans = line["spans"]
            if not spans:
                continue
            big = max(sp["size"] for sp in spans)
            parts = []
            for sp in spans:
                t = sp["text"]
                if t.strip() and (sp["flags"] & 1 or (sp["size"] < 0.75 * big and len(t.strip()) <= 2)):
                    sups.append(t.strip())
                else:
                    parts.append(t)
            lx, ly = line["bbox"][0], line["bbox"][1]
            col = 0
            if starts:
                col = max([i for i, st in enumerate(starts) if lx >= st - 6] or [0])
            lines.append((col, round(ly), lx, "".join(parts)))
    lines.sort()
    return clean(" ".join(l[3] for l in lines)), sups


def page_footnotes(blocks):
    notes = {}
    for b in blocks:
        m = FOOTNOTE.match(b["text"])
        if m:
            notes.setdefault(m.group(1), m.group(2))
    return notes


def extract(pdf_path):
    doc = pymupdf.open(pdf_path)
    prose, rows = [], []
    headers = {}
    carry = {"label": "", "section": ""}
    for pno, page in enumerate(doc, 1):
        found = page.find_tables()
        tables = found.tables
        bboxes = [pymupdf.Rect(t.bbox) for t in tables]
        page_prose = []
        for b in page.get_text("blocks"):
            if not any(pymupdf.Rect(b[:4]).intersects(bb) for bb in bboxes):
                page_prose.append({"page": pno, "text": clean(b[4])})
        prose.extend(page_prose)
        notes = page_footnotes(page_prose)

        for ti, t in enumerate(tables):
            data = t.extract()
            if not data or len(data) != len(t.rows):
                continue
            ncols = max(len(r) for r in data)
            header, start = None, 0
            if has_header(data[0], ncols):
                header = [clean(h) for h in data[0]]
                headers[ncols] = header
                start = 1
            elif ncols >= 3:
                header = headers.get(ncols)

            flat = [" ".join(clean(c) for c in r if c) for r in data]
            kind = "example" if (sum(bool(DATE.search(f)) for f in flat) >= 2
                                 or sum(bool(ILLUSTRATIVE.search(f)) for f in flat) >= 2) else "terms"

            # carry label/section across pages only if this table starts at the top
            is_lv = not (header and ncols >= 3)
            starts = col_starts(t) if is_lv else None
            at_top = t.bbox[1] < page.rect.height * 0.15
            if is_lv and not (at_top and not clean(data[0][0])):
                carry = {"label": "", "section": ""}
            section, label = carry["section"], carry["label"]

            def add(text, warn, bbox, sups, tbl_header=False):
                markers = set(MARK.findall(text)) | set(sups)
                text = clean(re.sub(r"(?<!\S)[*#†‡]+(?!\S)", "", text))
                attached = [notes[m] for m in sorted(markers) if m in notes]
                rows.append({
                    "page": pno, "table": ti, "kind": kind, "text": text,
                    "figures": figures(text), "footnotes": attached,
                    "warn": bool(kind == "terms" and (warn or "`" in text)),
                    "bbox": [round(v, 1) for v in bbox], "source": "text",
                })

            for ri in range(start, len(data)):
                cells = [clean(c) for c in data[ri]]
                bbox = t.rows[ri].bbox
                rt, sups = row_text(page, bbox, starts)
                if not rt:
                    continue
                if header and ncols >= 3:
                    text = " | ".join(f"{h}: {c}" for h, c in zip(header, cells) if c)
                    add(text, nums(" ".join(cells)) != nums(rt), bbox, sups)
                    continue
                nxt = clean(data[ri + 1][0]) if ri + 1 < len(data) else ""
                if cells[0] and not any(cells[1:]):
                    if is_variant(nxt):
                        section = cells[0]
                    else:
                        section = ""
                        if len(cells[0]) >= 50:
                            add(cells[0], False, bbox, sups)
                        else:
                            add(f"{cells[0]}: [value not extracted]", True, bbox, sups)
                    continue
                if cells[0]:
                    label = cells[0]
                    if section and not is_variant(label):
                        section = ""
                    add(f"{section} > {rt}" if section else rt, False, bbox, sups)
                else:
                    add(f"{label}: {rt}" if label else rt, False, bbox, sups)
            if is_lv:
                carry = {"label": label, "section": section}
    return prose, rows


# ---------- optional: repair flagged rows by reading an image of just that row ----------

def vision_read(pdf_path, page_no, bbox):
    import anthropic
    page = pymupdf.open(pdf_path)[page_no - 1]
    x0, y0, x1, y1 = bbox
    png = page.get_pixmap(clip=pymupdf.Rect(x0 - 4, y0 - 4, x1 + 4, y1 + 4), dpi=220).tobytes("png")
    msg = anthropic.Anthropic().messages.create(
        model=VISION_MODEL, max_tokens=400,
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.b64encode(png).decode()}},
            {"type": "text", "text": "Transcribe all text in this image exactly as one line. "
                                     "Do not add, infer, summarise or correct anything. "
                                     "Keep the rupee symbol. Output only the text."}]}])
    return clean(msg.content[0].text)


def repair(pdf_path, rows):
    cache = json.load(open(VISION_CACHE, encoding="utf-8")) if os.path.exists(VISION_CACHE) else {}
    for r in rows:
        if not r["warn"]:
            continue
        key = f"{os.path.basename(pdf_path)}|p{r['page']}|{r['bbox']}"
        if key not in cache:
            cache[key] = vision_read(pdf_path, r["page"], r["bbox"])
        v = cache[key]
        base = r["text"].replace("[value not extracted]", "").strip(": ")
        # accept only if vision keeps every number the text layer had AND adds at least one
        if nums(base) <= nums(v) and len(nums(v)) > len(nums(base)):
            r.update(text=v, figures=figures(v), warn=False, source="vision")
    with open(VISION_CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=1, ensure_ascii=False)


def save(name, prose, rows):
    os.makedirs("data/extracted", exist_ok=True)
    unread = [r for r in rows if r["warn"]]
    with open(f"data/extracted/{name}.json", "w", encoding="utf-8") as f:
        json.dump({"doc": name, "prose": prose, "rows": rows,
                   "unreadable": [{"page": r["page"], "text": r["text"][:120]} for r in unread]},
                  f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    names = args or [os.path.basename(p)[:-4] for p in sorted(glob.glob("data/hsbc/*.pdf"))]
    for name in names:
        path = f"data/hsbc/{name}.pdf"
        prose, rows = extract(path)
        if "--vision" in sys.argv:
            repair(path, rows)
        save(name, prose, rows)
        terms = [r for r in rows if r["kind"] == "terms"]
        bad = [r for r in terms if r["warn"]]
        print(f"\n=== {name}: {len(prose)} prose | {len(terms)} term rows "
              f"({sum(r['source']=='vision' for r in terms)} via vision) | "
              f"{sum(r['kind']=='example' for r in rows)} example rows | {len(bad)} unreadable")
        for r in bad:
            print(f"  UNREADABLE p{r['page']}: {r['text'][:140]}")
        if "--show" in sys.argv:
            for r in terms:
                if not r["warn"]:
                    print(f"  p{r['page']} {r['text'][:150]}  {r['figures']}"
                          + (f"  NOTE:{r['footnotes']}" if r["footnotes"] else ""))