import base64
import glob
import json
import os
import re
import sys
import unicodedata
import warnings

import pymupdf

# pymupdf.layout emits harmless log(0) warnings from numpy
warnings.filterwarnings("ignore", category=RuntimeWarning)

# HSBC fonts map the rupee sign to a backtick
RS = re.compile(r"`\s*(?=\d)")
RS_WORD = re.compile(r"`(?=\s*(?:value|amount|equivalent)\b)", re.I)  # "0.50% of ` value"
NUM = re.compile(r"\d[\d,]*\.?\d*")
DATE = re.compile(r"\b\d{1,2}(?:st|nd|rd|th)?[\s-]+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b")
ILLUSTRATIVE = re.compile(r"\bi\.e\.|\bhence\b|\bfor example\b", re.I)
VARIANT_RE = re.compile(r"card|add-on|primary|platinum|premier|smart value", re.I)
FIG = re.compile(r"₹\s?\d[\d,]*(?:\.\d+)?|\d+(?:\.\d+)?\s?%|\d+\s?(?:days?|months?|years?)", re.I)
MARK = re.compile(r"[*#†‡]+")
FOOTNOTE = re.compile(r"^([*#†‡]+|\d{1,2})[\s.):]+(\S.{14,})$")

VISION_MODEL = "claude-sonnet-5-5"
VISION_CACHE = "data/hsbc/vision_cache.json"
OVERRIDES = "data/hsbc/overrides.json"


def is_variant(t):
    return len(t) < 45 and bool(VARIANT_RE.search(t))


def clean(s):
    s = unicodedata.normalize("NFKC", s or "")
    s = RS.sub("₹", s)
    s = RS_WORD.sub("₹", s)
    return re.sub(r"\s+", " ", s).strip()


def nums(s):
    return {n.rstrip(".,").replace(",", "") for n in NUM.findall(s)}


def figures(s):
    return [re.sub(r"\s+", " ", f).strip() for f in FIG.findall(s)]


def has_header(first, ncols):
    # the first header cell may be blank (label column), the rest must be text
    return (ncols >= 3 and all(c and c.strip() for c in first[1:])
            and not any(re.search(r"\d", c or "") for c in first))


# ---------- cell-level reading ----------

def cell_text(page, bbox):
    """Text of one cell, read from characters whose centre lies inside it.
    Returns (text, superscripts, rotated_lines)."""
    r = pymupdf.Rect(bbox)
    d = page.get_text("rawdict", clip=pymupdf.Rect(r.x0 - 2, r.y0 - 2, r.x1 + 2, r.y1 + 2))
    out, sups, rot = [], [], []
    for blk in d["blocks"]:
        for line in blk.get("lines", []):
            spans = line["spans"]
            if not spans:
                continue
            big = max(sp["size"] for sp in spans)
            parts = []
            for sp in spans:
                s = "".join(c["c"] for c in sp["chars"]
                            if r.contains(pymupdf.Point((c["bbox"][0] + c["bbox"][2]) / 2,
                                                        (c["bbox"][1] + c["bbox"][3]) / 2)))
                t = s.strip()
                if t and (sp["flags"] & 1 or (sp["size"] < 0.75 * big and len(t) <= 2)):
                    sups.append(t)
                else:
                    parts.append(s)
            txt = "".join(parts)
            if not txt.strip():
                continue
            if abs(line["dir"][0]) < 0.7:
                rot.append(clean(txt))
            else:
                out.append((round(line["bbox"][1]), line["bbox"][0], txt))
    out.sort()
    return clean(" ".join(o[2] for o in out)), sups, rot


def read_row(page, row):
    cells, sups, rot = [], [], []
    for c in row.cells:
        if c is None:
            cells.append(None)
            continue
        tx, sp, ro = cell_text(page, c)
        cells.append(tx)
        sups += sp
        rot += ro
    boxes = [c for c in row.cells if c is not None]
    rb = pymupdf.Rect(row.bbox)
    # one cell covering the whole row width = merged cell = section heading
    span = (len(row.cells) > 1 and len(boxes) == 1
            and pymupdf.Rect(boxes[0]).width >= 0.9 * rb.width)
    return {"bbox": row.bbox, "cells": cells, "sups": sups, "rot": rot, "span": span}


def fill_rects(page):
    out = []
    for d in page.get_drawings():
        f = d.get("fill")
        if f and sum(f) < 2.85 and d["rect"].width > 20:
            out.append(d["rect"])
    return out


def is_filled(rects, bbox):
    """True if a coloured band about the size of this row sits behind it."""
    r = pymupdf.Rect(bbox)
    a = r.get_area()
    if a <= 0:
        return False
    for x in rects:
        i = r & x
        if i.is_valid and not i.is_empty and i.get_area() >= 0.8 * a and x.get_area() <= 3 * a:
            return True
    return False


def band_missing(page, bbox, text, sups):
    """True if the row's area holds a number that never made it into the row text."""
    r = pymupdf.Rect(bbox)
    words = page.get_text("words", clip=pymupdf.Rect(r.x0 - 3, r.y0 - 3, r.x1 + 3, r.y1 + 3))
    inside = [w[4] for w in words
              if r.contains(pymupdf.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))]
    seen = nums(clean(" ".join(inside)))
    return bool(seen - nums(text) - nums(" ".join(sups)))


def page_footnotes(blocks):
    notes = {}
    for b in blocks:
        m = FOOTNOTE.match(b["text"])
        if m:
            notes.setdefault(m.group(1), m.group(2))
    return notes


# ---------- main extraction ----------

def extract(src, max_pages=None):
    """src is a file path or the PDF's bytes."""
    doc = (pymupdf.open(stream=src, filetype="pdf") if isinstance(src, bytes)
           else pymupdf.open(src))
    prose, rows = [], []
    headers = {}
    prev = {"label": "", "section": "", "sec_kind": "", "header": None}
    for pno, page in enumerate(doc, 1):
        if max_pages and pno > max_pages:
            break
        tables = page.find_tables().tables
        bboxes = [pymupdf.Rect(t.bbox) for t in tables]
        page_prose = []
        for b in page.get_text("blocks"):
            if not any(pymupdf.Rect(b[:4]).intersects(bb) for bb in bboxes):
                page_prose.append({"page": pno, "text": clean(b[4])})
        prose.extend(page_prose)
        notes = page_footnotes(page_prose)
        bands = fill_rects(page) if tables else []

        for ti, t in enumerate(tables):
            grid = [read_row(page, r) for r in t.rows]
            if not grid:
                continue
            ncols = max(len(r.cells) for r in t.rows)
            at_top = t.bbox[1] < page.rect.height * 0.15
            texts = lambda g: [c or "" for c in g["cells"]]

            header, start, own = None, 0, None
            if has_header(texts(grid[0]), ncols):
                own = [clean(h) for h in texts(grid[0])]
                headers[ncols] = own
                header, start = own, 1
            elif ncols >= 3:
                header = headers.get(ncols)
            is_multi = bool(header and ncols >= 3)

            flat = [" ".join(c for c in texts(g) if c) for g in grid]
            kind = "example" if (sum(bool(DATE.search(f)) for f in flat) >= 2
                                 or sum(bool(ILLUSTRATIVE.search(f)) for f in flat) >= 2) else "terms"

            # carry label/section across pages only for a genuine continuation
            if is_multi:
                cont = at_top and (own is None or own == prev["header"])
            else:
                cont = at_top and not texts(grid[0])[0]
            if cont:
                section, label, sec_kind = prev["section"], prev["label"], prev["sec_kind"]
            else:
                section, label, sec_kind = "", "", ""

            def add(text, warn, bbox, sups):
                markers = set(MARK.findall(text)) | set(sups)
                text = clean(MARK.sub("", text))
                attached = [notes[m] for m in sorted(markers) if m in notes]
                bad = warn or "`" in text or band_missing(page, bbox, text, sups)
                rows.append({
                    "page": pno, "table": ti, "kind": kind, "text": text,
                    "figures": figures(text), "footnotes": attached,
                    "warn": bool(kind == "terms" and bad),
                    "bbox": [round(v, 1) for v in bbox], "source": "text",
                })

            for ri in range(start, len(grid)):
                g = grid[ri]
                cells, bbox, sups = texts(g), g["bbox"], g["sups"]
                if g["rot"]:  # rotated side label, applies to the rows below it
                    section, sec_kind = clean(" ".join(g["rot"])), "heading"
                if not any(cells):
                    continue
                label_only = bool(cells[0]) and not any(cells[1:])
                nxt = texts(grid[ri + 1])[0] if ri + 1 < len(grid) else ""

                if label_only:
                    # in a table with 3+ columns, an all-empty value row is a heading
                    strong = ncols >= 3 or g["span"] or is_filled(bands, bbox)
                    if len(cells[0]) >= 50:            # a note row, keep as text
                        add(cells[0], False, bbox, sups)
                    elif strong or is_variant(nxt):    # section heading
                        section = cells[0]
                        sec_kind = "heading" if strong else "variant"
                    else:                              # label whose value is really missing
                        add(f"{cells[0]}: [value not extracted]", True, bbox, sups)
                    continue

                row = " ".join(c for c in cells if c)
                if is_multi:
                    body = " | ".join(f"{h}: {c}" if h else c
                                      for h, c in zip(header, cells) if c)
                    add(f"{section} > {body}" if section else body, False, bbox, sups)
                elif cells[0]:
                    label = cells[0]
                    if section and sec_kind == "variant" and not is_variant(label):
                        section = ""
                    add(f"{section} > {row}" if section else row, False, bbox, sups)
                else:
                    add(f"{label}: {row}" if label else row, False, bbox, sups)

            prev = {"label": label, "section": section, "sec_kind": sec_kind, "header": header}
    return prose, rows


# ---------- manual overrides for values missing from the text layer ----------

def apply_overrides(name, rows):
    """overrides.json: [{"doc","page","match","text"}]. 'match' must hit exactly one row."""
    if not os.path.exists(OVERRIDES):
        return
    with open(OVERRIDES, encoding="utf-8") as f:
        overrides = json.load(f)
    for o in overrides:
        if o["doc"] != name or not o.get("text"):
            continue
        key = o["match"].lower()
        hits = [r for r in rows if r["page"] == o["page"] and key in r["text"].lower()]
        if len(hits) != 1:
            print(f"  OVERRIDE NOT APPLIED ({len(hits)} rows match): "
                  f"{o['doc']} p{o['page']} {o['match']!r}")
            continue
        text = clean(MARK.sub("", f"{o['match']}: {o['text']}"))
        hits[0].update(text=text, figures=figures(text), warn=False, source="manual")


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
        apply_overrides(name, rows)
        save(name, prose, rows)
        terms = [r for r in rows if r["kind"] == "terms"]
        bad = [r for r in terms if r["warn"]]
        print(f"\n=== {name}: {len(prose)} prose | {len(terms)} term rows "
              f"({sum(r['source']=='vision' for r in terms)} vision, "
              f"{sum(r['source']=='manual' for r in terms)} manual) | "
              f"{sum(r['kind']=='example' for r in rows)} example rows | {len(bad)} unreadable")
        for r in bad:
            print(f"  UNREADABLE p{r['page']}: {r['text'][:140]}")
        if "--show" in sys.argv:
            for r in terms:
                if not r["warn"]:
                    print(f"  p{r['page']} {r['text'][:150]}  {r['figures']}"
                          + (f"  NOTE:{r['footnotes']}" if r["footnotes"] else ""))