import html
import json
import sys

d = json.load(open("data/flags.json", encoding="utf-8"))
e = html.escape
colors = {"critical": "#c62828", "notable": "#ef8f00", "info": "#607d8b"}
banner = {"red": "#c62828", "amber": "#ef8f00", "green": "#2e7d32"}[d["status"]]

cards = ""
for f in d["flags"]:
    src = ", ".join(sorted({f"{s['doc']} p{s['page']}" for s in f["sources"]}))
    cards += f"""<div class="card" style="border-left:6px solid {colors[f['severity']]}">
<div class="meta">{e(f['severity'].upper())} &middot; {e(f['category'])}</div>
<h3>{e(f['headline'])}</h3><p>{e(f['summary'])}</p>
<blockquote>{e(f['quote'])}</blockquote>
<div class="meta">Figures: {e(', '.join(map(str, f['figures'])) or 'none')}<br>Source: {e(src)}</div></div>"""

drops = "".join(
    f"<li><b>{e(x['category'])}</b>: {e(x['reason'])}<br><i>{e(str(x['flag'].get('headline', '')))}</i></li>"
    for x in d["dropped"])

page = f"""<meta charset="utf-8"><title>TnC_RAG flags</title>
<style>body{{font-family:Segoe UI,sans-serif;max-width:820px;margin:24px auto;padding:0 16px;color:#222}}
.banner{{background:{banner};color:#fff;padding:14px 18px;border-radius:8px;font-size:18px}}
.card{{border:1px solid #ddd;border-radius:8px;padding:12px 16px;margin:14px 0}}
.card h3{{margin:4px 0}}.meta{{font-size:12px;color:#666}}
blockquote{{margin:8px 0;padding:6px 12px;background:#f5f5f5;font-size:13px}}</style>
<div class="banner">Status: {d['status'].upper()} &middot; {len(d['flags'])} flags &middot; {len(d['dropped'])} dropped
&middot; {e(d['model'])}</div>
{cards}<h2>Dropped by the checks</h2><ul>{drops}</ul>
<p class="meta">Not legal or financial advice.</p>"""

open("data/flags.html", "w", encoding="utf-8").write(page)
print("written data/flags.html")