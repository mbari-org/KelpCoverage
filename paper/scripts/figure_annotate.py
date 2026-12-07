#!/usr/bin/env python3
"""Box the target in each Fig. 5 panel and paste a magnified inset beside it.

An otter, a Velella or a seal is a few hundred pixels of a 42 MP frame, which
vanishes at column width. Each panel keeps its full frame, the target is boxed,
and a magnified copy is pasted in a corner with leader lines back to the box.
Both panels of a row show the same scene, so they share one set of boxes.

    panels  browser UI over separate panel files; --group links files of one scene
    pick    browser UI over every image in --figures
    render  render from the saved boxes, no browser

Boxes are saved to <figures>/annotations.json, normalised to the image, so a
render is reproducible from that file alone. The paper's boxes are in
paper/data/fig5_annotations.json:

  cp paper/data/fig5_annotations.json results/figures/fig5_panels/annotations.json
  python paper/scripts/figure_annotate.py render --figures results/figures/fig5_panels \
      --image a_otter_scientific.jpg --replicate none      # writes the row's two _annotated files

For one image holding a grid of panels, --grid ROWSxCOLS divides it into cells
and --replicate copies a box into sibling cells (all, cols, rows, none). The
reported magnification is the one drawn: --inset-frac caps the share of a
panel an inset may cover.
"""

import argparse
import json
import math
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, unquote, urlparse

from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None

EXTS = (".jpg", ".jpeg", ".png")
ANN = "annotations.json"
GROUPS = "_groups"
RGB = Tuple[int, int, int]
Placed = Tuple[int, int, float, float, float, float, Optional[float], Optional[float]]

# Not red: the mask overlays are red, so a red marker would read as part of a detection.
COLORS: Dict[str, RGB] = {
    "yellow": (255, 215, 0), "white": (255, 255, 255), "cyan": (0, 229, 255), "magenta": (255, 0, 255),
    "black": (0, 0, 0), "lime": (118, 255, 3), "orange": (255, 145, 0),
}

def color_of(spec: Any) -> RGB:
    """A name from COLORS, '#rrggbb' / '#rgb', or an [r, g, b] list; yellow otherwise."""
    if isinstance(spec, (list, tuple)):
        return int(spec[0]), int(spec[1]), int(spec[2])
    s = str(spec or "").strip().lstrip("#")
    if len(s) in (3, 6) and all(ch in "0123456789abcdefABCDEF" for ch in s):
        s = "".join(ch * 2 for ch in s) if len(s) == 3 else s
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return COLORS.get(str(spec or "").strip().lower(), COLORS["yellow"])


def list_figures(figdir: Path) -> List[Path]:
    return sorted(p for p in figdir.iterdir() if p.suffix.lower() in EXTS and "_annotated" not in p.stem)


def load_ann(figdir: Path) -> Dict[str, Any]:
    p = figdir / ANN
    return json.loads(p.read_text()) if p.exists() else {}


def save_ann(figdir: Path, data: Dict[str, Any]) -> None:
    (figdir / ANN).write_text(json.dumps(data, indent=2))


def group_map(ann: Dict[str, Any]) -> Dict[str, str]:
    """{filename: record key}; grouped files share their group's record."""
    return {f: key for key, files in (ann.get(GROUPS) or {}).items() for f in files}


def group_members(ann: Dict[str, Any], name: str) -> List[str]:
    key = group_map(ann).get(name)
    return list(ann[GROUPS][key]) if key else [name]


def parse_grid(spec: str) -> Tuple[int, int]:
    if not spec:
        return 1, 1
    try:
        r, c = spec.lower().split("x")
        return int(r), int(c)
    except ValueError:
        sys.exit(f"--grid wants ROWSxCOLS, e.g. 2x2 - got {spec!r}")


def edges(splits: Optional[Sequence[float]], n: int) -> List[float]:
    """Interior divider positions -> cell boundaries [0, ..., 1]; an even split when none are saved."""
    inner = sorted(float(s) for s in splits if 0.0 < float(s) < 1.0) if splits else [i / n for i in range(1, n)]
    return [0.0, *inner, 1.0]


def find_cell(v: float, bounds: List[float]) -> int:
    for i in range(len(bounds) - 1):
        if v < bounds[i + 1]:
            return i
    return len(bounds) - 2


def targets(r: int, c: int, rows: int, cols: int, how: str) -> List[Tuple[int, int]]:
    if how == "none":
        return [(r, c)]
    if how == "cols":
        return [(r, cc) for cc in range(cols)]
    if how == "rows":
        return [(rr, c) for rr in range(rows)]
    return [(rr, cc) for rr in range(rows) for cc in range(cols)]


def replicate(box: Sequence[float], xs: List[float], ys: List[float], how: str) -> List[Placed]:
    """A normalised box [x0, y0, x1, y1 (, inset x, inset y)] -> the same box in the sibling cells.

    The box keeps its offset from its cell's top-left corner, the anchor of the
    panel content, and is clipped to the target cell if it would spill over.
    """
    x0, y0, x1, y1 = box[:4]
    ins = box[4:6] if len(box) >= 6 else None
    c, r = find_cell((x0 + x1) / 2, xs), find_cell((y0 + y1) / 2, ys)
    off = [x0 - xs[c], y0 - ys[r], x1 - xs[c], y1 - ys[r]]
    out: List[Placed] = []
    for rr, cc in targets(r, c, len(ys) - 1, len(xs) - 1, how):
        bx0, by0 = max(xs[cc] + off[0], xs[cc]), max(ys[rr] + off[1], ys[rr])
        bx1, by1 = min(xs[cc] + off[2], xs[cc + 1]), min(ys[rr] + off[3], ys[rr + 1])
        if (bx0, by0, bx1, by1) != (xs[cc] + off[0], ys[rr] + off[1], xs[cc] + off[2], ys[rr] + off[3]):
            print("  ! a replicated box fell outside its panel and was clipped - check the divider lines")
        ix = xs[cc] + ins[0] - xs[c] if ins else None
        iy = ys[rr] + ins[1] - ys[r] if ins else None
        out.append((rr, cc, bx0, by0, bx1, by1, ix, iy))
    return out


# -- render ------------------------------------------------------------------

def _leaders(d: ImageDraw.ImageDraw, box: Tuple[float, ...], inset: Tuple[float, ...], color: RGB, w: int) -> None:
    """Two lines from the box to the inset, on the sides facing each other."""
    x0, y0, x1, y1 = box
    px, py, qx, qy = inset
    dx, dy = (px + qx) / 2 - (x0 + x1) / 2, (py + qy) / 2 - (y0 + y1) / 2
    if abs(dx) >= abs(dy):
        bx, ix = (x1, px) if dx > 0 else (x0, qx)
        pairs = [((bx, y0), (ix, py)), ((bx, y1), (ix, qy))]
    else:
        by, iy = (y1, py) if dy > 0 else (y0, qy)
        pairs = [((x0, by), (px, iy)), ((x1, by), (qx, iy))]
    for a, b in pairs:
        d.line([a, b], fill=color, width=max(1, round(w * 0.6)))


def _arrow(d: ImageDraw.ImageDraw, p0: Tuple[float, float], p1: Tuple[float, float], color: RGB, w: int) -> None:
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    hl = max(10, w * 6)
    head = [p1, (p1[0] - hl * math.cos(ang - 0.4), p1[1] - hl * math.sin(ang - 0.4)),
            (p1[0] - hl * math.cos(ang + 0.4), p1[1] - hl * math.sin(ang + 0.4))]
    d.line([p0, p1], fill=color, width=w)
    d.polygon(head, fill=color)


def _inset_origin(cell: Tuple[float, float, float, float], box: Tuple[float, ...], size: Tuple[float, float],
                  corner: str, pad: int) -> Tuple[float, float]:
    """Top-left of an auto-placed inset: the chosen corner, or the corner farthest from the box."""
    cx0, cy0, cw, ch = cell
    iw, ih = size
    corners = {"tl": (cx0, cy0), "tr": (cx0 + cw - iw, cy0), "bl": (cx0, cy0 + ch - ih),
               "br": (cx0 + cw - iw, cy0 + ch - ih)}
    if corner != "auto":
        px, py = corners[corner]
    else:
        bcx, bcy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        px, py = max(corners.values(), key=lambda p: math.hypot(p[0] + iw / 2 - bcx, p[1] + ih / 2 - bcy))
    return min(max(px + pad, cx0 + pad), cx0 + cw - iw - pad), min(max(py + pad, cy0 + pad), cy0 + ch - ih - pad)


def draw_insets(im: Image.Image, boxes: List[Placed], xs: List[float], ys: List[float], opt: Dict[str, Any],
                col: RGB) -> Tuple[Image.Image, float, bool]:
    """Boxes, insets and leader lines over a copy of im. Returns (image, mean magnification, capped)."""
    w_img, h_img = im.size
    lw = max(2, round(min(w_img, h_img) * 0.0025))
    out = im.copy()
    d = ImageDraw.Draw(out)
    eff, capped = [], False
    for r, c, nx0, ny0, nx1, ny1, nix, niy in boxes:
        box = (nx0 * w_img, ny0 * h_img, nx1 * w_img, ny1 * h_img)
        d.rectangle(box, outline=col, width=lw)
        if opt["mode"] != "inset":
            continue
        cell = (xs[c] * w_img, ys[r] * h_img, (xs[c + 1] - xs[c]) * w_img, (ys[r + 1] - ys[r]) * h_img)
        bw, bh = box[2] - box[0], box[3] - box[1]
        iw, ih = bw * opt["zoom"], bh * opt["zoom"]
        if iw > opt["frac"] * cell[2]:
            iw, ih, capped = opt["frac"] * cell[2], bh * (opt["frac"] * cell[2] / bw), True
        eff.append(iw / bw)
        px, py = ((nix * w_img, niy * h_img) if nix is not None and niy is not None
                  else _inset_origin(cell, box, (iw, ih), opt["corner"], lw * 2))
        if opt["leaders"]:
            _leaders(d, box, (px, py, px + iw, py + ih), col, lw)
        patch = im.crop((round(box[0]), round(box[1]), round(box[2]), round(box[3])))
        patch = patch.resize((max(1, round(iw)), max(1, round(ih))), Image.Resampling.LANCZOS)
        out.paste(patch, (round(px), round(py)))
        d.rectangle((px, py, px + iw, py + ih), outline=col, width=lw)
    return out, (sum(eff) / len(eff) if eff else opt["zoom"]), capped


def render_options(ann: Dict[str, Any], kw: Dict[str, Any]) -> Dict[str, Any]:
    """Explicit arguments win, then the browser's saved settings, then defaults."""
    opt = {"mode": "inset", "grid": "", "replicate_how": "all", "corner": "auto", "leaders": True,
           "color": None, "suffix": "_annotated"}
    opt.update({k: v for k, v in kw.items() if v is not None})
    opt["zoom"] = float(kw.get("zoom") or ann.get("zoom") or 4.0)
    opt["frac"] = float(kw.get("inset_frac") or ann.get("frac") or 0.40)
    return opt


def render_image(figdir: Path, name: str, **kw: Any) -> Tuple[Path, float]:
    """Write <name>_annotated from the saved boxes. Returns (path, effective magnification)."""
    src = figdir / name
    if not src.exists():
        raise FileNotFoundError(f"{src} not found")
    saved = load_ann(figdir)
    ann = saved.get(group_map(saved).get(name, name)) or {}
    if not (ann.get("boxes") or ann.get("arrows")):
        raise ValueError(f"no saved regions for {name} - mark it first")
    opt = render_options(ann, kw)
    rows, cols = parse_grid(opt["grid"])
    splits = ann.get("splits") or {}
    xs, ys = edges(splits.get("x"), cols), edges(splits.get("y"), rows)
    col = color_of(opt["color"] or ann.get("color"))
    im = Image.open(src).convert("RGB")
    boxes = [p for b in ann.get("boxes", []) for p in replicate(b, xs, ys, opt["replicate_how"])]
    out, mag, capped = draw_insets(im, boxes, xs, ys, opt, col)
    lw = max(2, round(min(im.size) * 0.0025))
    d = ImageDraw.Draw(out)
    for a in ann.get("arrows", []):
        for _r, _c, ax0, ay0, ax1, ay1, _i, _j in replicate(a[:4], xs, ys, opt["replicate_how"]):
            _arrow(d, (ax0 * im.width, ay0 * im.height), (ax1 * im.width, ay1 * im.height), col, lw)
    if capped:
        print(f"  ! zoom {opt['zoom']:g}x was capped to {mag:.1f}x by --inset-frac {opt['frac']:g}")
    dst = src.with_name(f"{src.stem}{opt['suffix']}{src.suffix}")
    out.save(dst, quality=95)
    return dst, mag


def render_group(figdir: Path, name: str, **kw: Any) -> List[Tuple[Path, float]]:
    """Render every file that shares name's record of boxes."""
    out = []
    for member in group_members(load_ann(figdir), name):
        if (figdir / member).exists():
            out.append(render_image(figdir, member, **kw))
        else:
            print(f"  ! {member} is in the group but not in {figdir}")
    return out


# -- browser -----------------------------------------------------------------

_PAGE = r"""<!doctype html><meta charset=utf-8>
<title>Figure fixes</title>
<style>
 body{font:14px system-ui,sans-serif;margin:0;background:#111;color:#eee;
      display:flex;flex-direction:column;height:100vh}
 header{padding:8px 14px;background:#1b1b1b;display:flex;gap:9px;
        align-items:center;flex-wrap:wrap}
 select,button{font:14px system-ui;padding:7px 12px;border:0;border-radius:5px;
        cursor:pointer;color:#fff;background:#444}
 input[type=color]{width:38px;height:32px;padding:2px;border:0;border-radius:5px;
        background:#444;cursor:pointer}
 input[type=number]{width:62px;font:14px system-ui;padding:6px 4px;border:0;
        border-radius:5px;background:#444;color:#fff}
 button.on{background:#2e7d32} button.go{background:#1565c0}
 button.render{background:#6a1b9a;font-weight:600}
 #brief{padding:9px 14px;background:#182430;border-bottom:1px solid #263847;
        max-height:30vh;overflow:auto}
 #brief h3{margin:0 0 4px;font-size:15px;color:#8ecdf7}
 #brief .why{color:#9fb3c8;margin:0 0 6px}
 #brief .todo{color:#ffd54f;white-space:pre-wrap;margin:0}
 #brief .cfg{color:#6f8ba3;font-size:12px;margin-top:5px}
 #brief .link{color:#80cbc4;margin:0 0 6px}
 main{flex:1;overflow:auto;display:flex;align-items:flex-start;
      justify-content:center;padding:10px}
 #wrap{position:relative;line-height:0}
 #im{max-width:100%;height:auto} canvas{position:absolute;left:0;top:0;
      cursor:crosshair}
 #msg{padding:6px 14px;background:#222;color:#8bc34a;min-height:18px}
</style>
<header>
  <span style="color:#bbb">Figure</span>
  <button onclick="step(-1)" title="previous (p)">&larr;</button>
  <select id=file></select>
  <button onclick="step(1)" title="next (n)">&rarr;</button>
  <button id=mbox class=on onclick="setMode('box')">Box (b)</button>
  <button id=marrow onclick="setMode('arrow')">Arrow (a)</button>
  <button onclick=undo()>Undo (u)</button>
  <button id=mlines onclick=toggleLines()>Panel lines (l)</button>
  <button onclick="addLine('x')" title="add a vertical divider">+|</button>
  <button onclick="addLine('y')" title="add a horizontal divider">+&#8212;</button>
  <button onclick=dropLine() title="remove the last divider added">&#8722;</button>
  <button onclick=clearAll()>Clear</button>
  <span style="color:#bbb">Colour</span>
  <input type=color id=col value="#ffd700" title="marker colour for this figure">
  <span style="color:#bbb" title="how many times bigger the inset is than the box">Zoom</span>
  <input type=number id=zoom step=0.5 min=1 max=12>
  <span style="color:#bbb" title="largest share of a panel an inset may cover">Max</span>
  <input type=number id=frac step=0.05 min=0.10 max=0.95>
  <button class=go onclick=save()>Save</button>
  <button class=render onclick=render()>Render this figure</button>
  <span id=count></span>
</header>
<div id=brief></div>
<main><div id=wrap><img id=im><canvas id=cv></canvas></div></main>
<div id=msg></div>
<script>
let DATA = __DATA__, FILES = __FILES__, PLAN = __PLAN__;
let GROUPS = __GROUPS__, DEF = __DEF__;
let cur = FILES[0], mode = 'box', drag = null, showLines = true, lastAxis = 'x';
const im = document.getElementById('im'), cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const sel = document.getElementById('file');
// Grouped files share one record, so everything below keys on keyOf(), never
// on the filename. pl() is the same story for the render settings: a loose
// panel file has no PLAN entry and falls back to the defaults the subcommand
// supplied.
function keyOf(f){ return GROUPS[f] || f; }
function pl(){ return PLAN[cur] || DEF; }
function siblings(f){ const k = GROUPS[f];
  return k ? FILES.filter(g => GROUPS[g] === k) : [f]; }
FILES.forEach(f => { const o = document.createElement('option');
  o.value = f; o.textContent = (PLAN[f] ? PLAN[f].fig + ' — ' : '')
    + (GROUPS[f] ? '[' + GROUPS[f] + '] ' : '') + f;
  sel.appendChild(o); });
sel.onchange = () => { cur = sel.value; load(); };
function step(d){ save();
  sel.selectedIndex = (sel.selectedIndex + d + FILES.length) % FILES.length;
  cur = sel.value; load(); }
function rec(){ const k = keyOf(cur);
  const r = DATA[k] = DATA[k] || {boxes:[], arrows:[]};
  if(!r.splits){
    const p = pl(), g = (p.grid || '1x1').split('x');
    const rows = +g[0] || 1, cols = +g[1] || 1;
    r.splits = {x:[], y:[]};
    for(let i=1;i<cols;i++) r.splits.x.push(i/cols);
    for(let i=1;i<rows;i++) r.splits.y.push(i/rows);
  }
  return r; }
// Inset size. Whatever is set here is what render_image() uses, so the ghost
// on screen is the inset that gets written -- including the cap, which is the
// part that surprises: past a certain zoom the inset stops growing because it
// would swallow the panel, and nothing says so unless you look for it.
function cfg(){ const p = pl(), r = rec();
  return {zoom: r.zoom || p.zoom || 4, frac: r.frac || 0.40}; }
function annColor(){ return rec().color || '#ffd700'; }
function hexA(a){ const h = annColor().replace('#','');
  const r = parseInt(h.slice(0,2),16), g = parseInt(h.slice(2,4),16),
        b = parseInt(h.slice(4,6),16);
  return 'rgba(' + r + ',' + g + ',' + b + ',' + a + ')'; }
// Cell boundaries from the (adjustable) divider lines.
function bounds(a){ return [0].concat(a.slice().sort((p,q)=>p-q), [1]); }
function cellOf(v, b){ for(let i=0;i<b.length-1;i++) if(v < b[i+1]) return i;
  return b.length-2; }
// Inset geometry, in canvas pixels. Mirrors render_image() so what is dragged
// here is what is written to the file.
function panelOf(b){
  const s = rec().splits, bx = bounds(s.x), by = bounds(s.y);
  return {bx:bx, by:by, c:cellOf((b[0]+b[2])/2, bx),
          r:cellOf((b[1]+b[3])/2, by)}; }
function insetRect(b){
  const C = cfg(), W = cv.width, H = cv.height;
  const {bx, by, c, r} = panelOf(b);
  const cw = (bx[c+1]-bx[c])*W, ch = (by[r+1]-by[r])*H;
  const x0 = b[0]*W, y0 = b[1]*H, x1 = b[2]*W, y1 = b[3]*H;
  let iw = (x1-x0) * C.zoom, ih = (y1-y0) * C.zoom;
  const cap = C.frac * cw;
  if(iw > cap){ ih = (y1-y0) * (cap/(x1-x0)); iw = cap; }
  if(b.length >= 6) return [b[4]*W, b[5]*H, iw, ih];
  // no hand-placed position yet: farthest corner of this box's own panel
  const cx = bx[c]*W, cy = by[r]*H;
  const cand = [[cx,cy],[cx+cw-iw,cy],[cx,cy+ch-ih],[cx+cw-iw,cy+ch-ih]];
  const bcx = (x0+x1)/2, bcy = (y0+y1)/2;
  let best = cand[0], bd = -1;
  cand.forEach(p => { const d = Math.hypot(p[0]+iw/2-bcx, p[1]+ih/2-bcy);
                      if(d > bd){ bd = d; best = p; } });
  return [best[0], best[1], iw, ih];
}
function setInset(b, px, py){
  const W = cv.width, H = cv.height;
  b[4] = Math.max(0, Math.min(1, px / W));
  b[5] = Math.max(0, Math.min(1, py / H));
}
function setMode(m){ mode = m;
  document.getElementById('mbox').className = m=='box' ? 'on' : '';
  document.getElementById('marrow').className = m=='arrow' ? 'on' : ''; }
function linkNote(){
  const sib = siblings(cur);
  if(sib.length < 2) return '';
  return '<p class=link>Linked (' + GROUPS[cur] + '): one set of boxes shared '
    + 'with ' + sib.filter(f => f !== cur).join(', ')
    + '. Draw once — Render writes all ' + sib.length + '.</p>';
}
function brief(){
  const p = PLAN[cur], el = document.getElementById('brief');
  if(!p){ el.innerHTML = '<h3>' + cur + '</h3>' + linkNote() +
    '<p class=why>No plan entry — mark it however you like; Render uses '
    + 'mode=' + DEF.mode + ', grid=' + (DEF.grid || '1x1') + '.</p>'; return; }
  el.innerHTML = '<h3>' + p.fig + ' — ' + p.title + '</h3>' + linkNote() +
    '<p class=why>' + p.why + '</p><p class=todo>' + p.todo + '</p>' +
    '<p class=cfg>render: mode=' + p.mode + '  grid=' + (p.grid||'1x1') +
    '  replicate=' + (p.replicate||'all') +
    (p.zoom ? '  zoom=' + p.zoom + 'x' : '') +
    (p.keep_header ? '  keep-header=' + p.keep_header + 'px' : '') + '</p>';
  setMode(p.mode === 'arrow' ? 'arrow' : 'box');
}
const colIn = document.getElementById('col');
colIn.oninput = () => { rec().color = colIn.value; draw(); };
colIn.onchange = () => { rec().color = colIn.value; draw(); autosave(); };
const zoomIn = document.getElementById('zoom'),
      fracIn = document.getElementById('frac');
zoomIn.oninput = () => { const v = parseFloat(zoomIn.value);
  if(v > 0){ rec().zoom = v; draw(); autosave(); } };
fracIn.oninput = () => { const v = parseFloat(fracIn.value);
  if(v > 0){ rec().frac = v; draw(); autosave(); } };
function load(){ brief(); document.getElementById('msg').textContent = '';
  colIn.value = annColor();
  const C = cfg(); zoomIn.value = C.zoom; fracIn.value = C.frac;
  im.src = '/image/' + encodeURIComponent(cur) + '?t=' + Date.now(); }
im.onload = () => { fit(); draw(); };
addEventListener('resize', () => { fit(); draw(); });
function fit(){ cv.width = im.clientWidth; cv.height = im.clientHeight; }
function draw(){
  ctx.clearRect(0,0,cv.width,cv.height);
  const r = rec(), W = cv.width, H = cv.height;
  // panel dividers first, so boxes draw over them
  const s = r.splits;
  ctx.font = '13px system-ui';
  ctx.setLineDash([9,6]); ctx.lineWidth = 2;
  ctx.strokeStyle = showLines ? '#00e5ff' : 'rgba(0,229,255,.28)';
  s.x.forEach(v => { ctx.beginPath(); ctx.moveTo(v*W,0); ctx.lineTo(v*W,H);
                     ctx.stroke(); });
  s.y.forEach(v => { ctx.beginPath(); ctx.moveTo(0,v*H); ctx.lineTo(W,v*H);
                     ctx.stroke(); });
  ctx.setLineDash([]);
  if(showLines){
    ctx.fillStyle = '#00e5ff';
    s.x.forEach(v => ctx.fillRect(v*W-4, H/2-14, 8, 28));
    s.y.forEach(v => ctx.fillRect(W/2-14, v*H-4, 28, 8));
  }
  const AC = annColor();
  ctx.lineWidth = 2; ctx.strokeStyle = AC;
  const showIn = pl().mode !== 'arrow';
  r.boxes.forEach((b,i) => {
    ctx.strokeStyle = AC; ctx.lineWidth = 2;
    ctx.strokeRect(b[0]*W, b[1]*H, (b[2]-b[0])*W, (b[3]-b[1])*H);
    ctx.fillStyle = AC; ctx.fillText('B'+(i+1), b[0]*W+3, b[1]*H-4);
    if(!showIn) return;
    const [px,py,iw,ih] = insetRect(b);
    // leader lines, same rule as the renderer
    const dx = px+iw/2 - (b[0]+b[2])/2*W, dy = py+ih/2 - (b[1]+b[3])/2*H;
    ctx.strokeStyle = hexA(.55); ctx.lineWidth = 1;
    ctx.beginPath();
    if(Math.abs(dx) >= Math.abs(dy)){
      const bx = dx>0 ? b[2]*W : b[0]*W, ix = dx>0 ? px : px+iw;
      ctx.moveTo(bx,b[1]*H); ctx.lineTo(ix,py);
      ctx.moveTo(bx,b[3]*H); ctx.lineTo(ix,py+ih);
    } else {
      const by = dy>0 ? b[3]*H : b[1]*H, iy = dy>0 ? py : py+ih;
      ctx.moveTo(b[0]*W,by); ctx.lineTo(px,iy);
      ctx.moveTo(b[2]*W,by); ctx.lineTo(px+iw,iy);
    }
    ctx.stroke();
    ctx.fillStyle = hexA(.13); ctx.fillRect(px,py,iw,ih);
    ctx.strokeStyle = AC; ctx.lineWidth = 2;
    ctx.setLineDash([5,4]); ctx.strokeRect(px,py,iw,ih); ctx.setLineDash([]);
    ctx.fillStyle = AC;
    ctx.fillText('drag  ↕', px+5, py+15);
  });
  ctx.strokeStyle = AC;
  r.arrows.forEach(a => {
    ctx.beginPath(); ctx.moveTo(a[0]*W,a[1]*H); ctx.lineTo(a[2]*W,a[3]*H);
    ctx.stroke();
    const g = Math.atan2((a[3]-a[1])*H,(a[2]-a[0])*W), L = 11;
    ctx.beginPath(); ctx.moveTo(a[2]*W,a[3]*H);
    ctx.lineTo(a[2]*W-L*Math.cos(g-0.4), a[3]*H-L*Math.sin(g-0.4));
    ctx.lineTo(a[2]*W-L*Math.cos(g+0.4), a[3]*H-L*Math.sin(g+0.4));
    ctx.closePath(); ctx.fillStyle = AC; ctx.fill(); });
  if(drag && drag.kind === 'new'){ ctx.strokeStyle = '#fff'; ctx.lineWidth = 2;
    ctx.setLineDash([4,4]);
    if(mode=='box') ctx.strokeRect(drag.x0,drag.y0,drag.x-drag.x0,drag.y-drag.y0);
    else { ctx.beginPath(); ctx.moveTo(drag.x0,drag.y0);
           ctx.lineTo(drag.x,drag.y); ctx.stroke(); }
    ctx.setLineDash([]); }
  let txt = rec().boxes.length + ' box(es), ' + rec().arrows.length + ' arrow(s)';
  if(showIn && r.boxes.length){
    const b0 = r.boxes[0], C = cfg();
    const eff = insetRect(b0)[2] / ((b0[2]-b0[0]) * W);
    txt += ' · inset ' + eff.toFixed(1) + 'x';
    if(eff < C.zoom - 0.05) txt += ' (capped by Max ' + C.frac + ')';
  }
  document.getElementById('count').textContent = txt;
}
const HIT = 7;   // px tolerance for grabbing a divider line
function nearLine(mx, my){
  const s = rec().splits, W = cv.width, H = cv.height;
  for(let i=0;i<s.x.length;i++) if(Math.abs(mx - s.x[i]*W) <= HIT)
    return {axis:'x', i:i};
  for(let i=0;i<s.y.length;i++) if(Math.abs(my - s.y[i]*H) <= HIT)
    return {axis:'y', i:i};
  return null;
}
cv.onmousedown = e => {
  const b = cv.getBoundingClientRect();
  const mx = e.clientX-b.left, my = e.clientY-b.top;
  // Dividers take priority while the lines are shown, so a line lying over a
  // box is still grabbable.
  if(showLines){
    const h = nearLine(mx, my);
    if(h){ drag = {kind:'line', axis:h.axis, i:h.i}; return; }
  }
  // Pressing inside an inset moves that inset; anywhere else draws a new
  // box. Topmost first, so overlapping insets pick the one you can see.
  if(pl().mode !== 'arrow'){
    const bs = rec().boxes;
    for(let i = bs.length-1; i >= 0; i--){
      const [px,py,iw,ih] = insetRect(bs[i]);
      if(mx>=px && mx<=px+iw && my>=py && my<=py+ih){
        drag = {kind:'inset', i:i, ox:mx-px, oy:my-py, x:mx, y:my};
        cv.style.cursor = 'move'; return;
      }
    }
  }
  drag = {kind:'new', x0:mx, y0:my, x:mx, y:my};
};
cv.onmousemove = e => {
  const b = cv.getBoundingClientRect();
  const mx = e.clientX-b.left, my = e.clientY-b.top;
  if(!drag){
    let cur_ = 'crosshair';
    const h = showLines ? nearLine(mx, my) : null;
    if(h) cur_ = h.axis === 'x' ? 'col-resize' : 'row-resize';
    else if(pl().mode !== 'arrow')
      rec().boxes.forEach(bb => { const [px,py,iw,ih] = insetRect(bb);
        if(mx>=px && mx<=px+iw && my>=py && my<=py+ih) cur_ = 'move'; });
    cv.style.cursor = cur_;
    return;
  }
  drag.x = mx; drag.y = my;
  if(drag.kind === 'line'){
    const s = rec().splits;
    s[drag.axis][drag.i] = drag.axis === 'x'
      ? Math.max(.01, Math.min(.99, mx/cv.width))
      : Math.max(.01, Math.min(.99, my/cv.height));
  }
  else if(drag.kind === 'inset') setInset(rec().boxes[drag.i], mx-drag.ox, my-drag.oy);
  draw();
};
cv.onmouseup = () => { if(!drag) return;
  const W = cv.width, H = cv.height, r = rec();
  if(drag.kind === 'inset' || drag.kind === 'line'){
    drag = null; cv.style.cursor = 'crosshair'; draw(); autosave(); return; }
  if(Math.abs(drag.x-drag.x0) > 4 && Math.abs(drag.y-drag.y0) > 4){
    if(mode=='box'){
      const nb = [Math.min(drag.x0,drag.x)/W, Math.min(drag.y0,drag.y)/H,
                  Math.max(drag.x0,drag.x)/W, Math.max(drag.y0,drag.y)/H];
      // Store the auto position immediately, so the ghost you see is
      // literally the coordinates that get written.
      const g = insetRect(nb); setInset(nb, g[0], g[1]);
      r.boxes.push(nb);
    } else r.arrows.push([drag.x0/W, drag.y0/H, drag.x/W, drag.y/H]); }
  drag = null; draw(); autosave(); };
function undo(){ const r = rec();
  if(mode=='box') r.boxes.pop(); else r.arrows.pop(); draw(); autosave(); }
function toggleLines(){ showLines = !showLines;
  document.getElementById('mlines').className = showLines ? 'on' : '';
  draw(); }
function addLine(axis){ const s = rec().splits;
  // drop it in the widest existing gap, so a fresh line never lands on top
  // of one that is already there
  const b = bounds(s[axis]); let best = 0, bw = -1;
  for(let i=0;i<b.length-1;i++){ const w = b[i+1]-b[i];
    if(w > bw){ bw = w; best = (b[i]+b[i+1])/2; } }
  s[axis].push(best); lastAxis = axis;
  showLines = true; document.getElementById('mlines').className = 'on';
  draw(); autosave(); }
function dropLine(){ const s = rec().splits;
  if(s[lastAxis].length) s[lastAxis].pop();
  else if(s.x.length) s.x.pop(); else if(s.y.length) s.y.pop();
  draw(); autosave(); }
function clearAll(){ DATA[keyOf(cur)] = {boxes:[], arrows:[]};
  draw(); autosave(); }
let t = null;
function autosave(){ clearTimeout(t); t = setTimeout(save, 1000); }
function save(){ return fetch('/save',{method:'POST',
  headers:{'Content-Type':'application/json'}, body:JSON.stringify(DATA)}); }
function render(){
  const m = document.getElementById('msg');
  m.style.color = '#ffd54f'; m.textContent = 'rendering…';
  save().then(() => fetch('/render?file=' + encodeURIComponent(cur)))
        .then(r => r.text())
        .then(txt => { m.style.color = txt.startsWith('ERROR') ? '#ef5350'
                                                              : '#8bc34a';
                       m.textContent = txt; });
}
addEventListener('keydown', e => {
  if(e.target.tagName === 'SELECT') return;
  const k = e.key.toLowerCase();
  if(k=='n') step(1); else if(k=='p') step(-1);
  else if(k=='b') setMode('box'); else if(k=='a') setMode('arrow');
  else if(k=='u') undo(); else if(k=='r') render();
  else if(k=='l') toggleLines();
});
document.getElementById('mlines').className = 'on';
load();
</script>"""


def render_from_browser(figdir: Path, name: str, defaults: Dict[str, Any]) -> str:
    """Render the file (and its group) the browser asked for; returns the status line it shows."""
    cfg = defaults
    try:
        done = render_group(figdir, name, mode=cfg.get("mode", "inset"), grid=cfg.get("grid", ""),
                            replicate_how=cfg.get("replicate", "none"))
        if not done:
            raise ValueError("nothing rendered")
        msg = f"wrote {', '.join(d.name for d, _ in done)}  ({done[0][1]:.1f}x - put this in the caption)"
    except (OSError, ValueError) as e:
        msg = f"ERROR: {e}"
    print("  " + msg, flush=True)
    return msg


def handler(figdir: Path, page: bytes, defaults: Dict[str, Any]) -> type:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send(self, body: bytes, ctype: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            u = urlparse(self.path)
            image = figdir / unquote(u.path[len("/image/"):])
            if u.path in ("/", "/index.html"):
                self._send(page, "text/html; charset=utf-8")
            elif u.path.startswith("/image/") and image.parent == figdir and image.exists():
                self._send(image.read_bytes(), "image/png" if image.suffix.lower() == ".png" else "image/jpeg")
            elif u.path == "/render":
                name = parse_qs(u.query).get("file", [""])[0]
                self._send(render_from_browser(figdir, name, defaults).encode(), "text/plain")
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", 0))
            save_ann(figdir, json.loads(self.rfile.read(n) or b"{}"))
            self.send_response(204)
            self.end_headers()

    return Handler


def serve(figdir: Path, files: List[str], host: str, port: int, defaults: Optional[Dict[str, Any]] = None) -> None:
    """Browser UI over files; defaults are the render settings the Render button uses."""
    data = load_ann(figdir)
    defaults = defaults or dict(mode="inset", grid="", replicate="none")
    page = (_PAGE.replace("__DATA__", json.dumps(data)).replace("__FILES__", json.dumps(files))
            .replace("__PLAN__", "{}").replace("__GROUPS__", json.dumps(group_map(data)))
            .replace("__DEF__", json.dumps(defaults))).encode()
    srv = HTTPServer((host, port), handler(figdir, page, defaults))
    url = f"http://localhost:{port}/"
    print(f"\n  {url}\n\n  {len(files)} figure(s) queued. Mark each, then press 'Render this figure' (r);"
          " n / p move between figures. Ctrl-C when done.\n")
    webbrowser.open_new_tab(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")


def cmd_pick(args: argparse.Namespace) -> None:
    files = [p.name for p in list_figures(Path(args.figures))]
    if not files:
        sys.exit(f"No images in {args.figures}")
    serve(Path(args.figures), files, args.host, args.port)


def cmd_panels(args: argparse.Namespace) -> None:
    """Separate panel files; boxes are shared within each --group."""
    figdir = Path(args.figures)
    files = [p.name for p in list_figures(figdir)] if figdir.is_dir() else []
    if not files:
        sys.exit(f"No images in {figdir}")
    ann = load_ann(figdir)
    if args.group:
        spec = {}
        for i, g in enumerate(args.group, 1):
            members = [m.strip() for m in g.split(",") if m.strip()]
            missing = [m for m in members if m not in files]
            if missing or len(members) < 2:
                sys.exit(f"--group {g!r}: needs two or more files from {figdir}; missing: {missing}")
            spec[args.group_name[i - 1] if i <= len(args.group_name) else f"g{i}"] = members
        ann[GROUPS] = spec      # old records stay, so regrouping does not lose drawn boxes
        save_ann(figdir, ann)
    gm = group_map(ann)
    for f in files:
        print(f"  {gm.get(f, '-'):>6}  {f}")
    serve(figdir, files, args.host, args.port, dict(mode="inset", grid="", replicate="none", zoom=args.zoom))


def cmd_render(args: argparse.Namespace) -> None:
    try:
        done = render_group(Path(args.figures), args.image, mode=args.mode, grid=args.grid,
                            replicate_how=args.replicate, zoom=args.zoom, inset_frac=args.inset_frac,
                            corner=args.inset_corner, leaders=not args.no_leaders, color=args.color,
                            suffix=args.suffix)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    for dst, _ in done:
        print(f"wrote {dst}")
    if done:
        print(f"magnification about {done[0][1]:.1f}x - state it in the caption")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick", help="browser UI over every image in the directory")
    p.add_argument("--figures", required=True, metavar="DIR")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--host", default="127.0.0.1")
    q = sub.add_parser("panels", help="separate panel files that share boxes")
    q.add_argument("--figures", required=True, metavar="DIR")
    q.add_argument("--group", action="append", default=[], metavar="F1,F2[,...]",
                   help="repeatable; files showing the same scene, which share one set of boxes")
    q.add_argument("--group-name", action="append", default=[], metavar="NAME", help="label per --group")
    q.add_argument("--zoom", type=float, default=3.0, help="starting inset magnification")
    q.add_argument("--port", type=int, default=8766)
    q.add_argument("--host", default="127.0.0.1")
    r = sub.add_parser("render", help="render one image (and its group) from saved regions")
    r.add_argument("--figures", required=True, metavar="DIR")
    r.add_argument("--image", required=True)
    r.add_argument("--mode", choices=("inset", "arrow"), default="inset", help="arrow: boxes only, no insets")
    r.add_argument("--grid", default="", metavar="ROWSxCOLS")
    r.add_argument("--replicate", choices=("all", "cols", "rows", "none"), default="all")
    r.add_argument("--zoom", type=float, default=None, help="default: the saved zoom, else 4.0")
    r.add_argument("--inset-frac", type=float, default=None, help="largest share of a panel an inset may cover")
    r.add_argument("--inset-corner", choices=("auto", "tl", "tr", "bl", "br"), default="auto")
    r.add_argument("--no-leaders", action="store_true")
    r.add_argument("--color", default=None, help=f"#rrggbb or one of {', '.join(COLORS)}")
    r.add_argument("--suffix", default="_annotated")
    args = ap.parse_args()
    {"pick": cmd_pick, "panels": cmd_panels, "render": cmd_render}[args.cmd](args)


if __name__ == "__main__":
    main()
