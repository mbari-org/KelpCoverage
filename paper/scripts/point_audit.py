#!/usr/bin/env python3
"""Point- and frame-level accuracy audit against human labels (paper Table IV).

  sample    pick frames and stratified points, cut a crop around each point
  label     browser UI: pass 1 labels whole frames, pass 2 labels points
  compute   score every method against the labels

Frames: a seeded random sample of the frames where some method found canopy,
plus a sample of those where none did. Each frame carries the weight
(frames in its group / frames sampled from it), so frame-level rates are
estimates for the whole survey rather than for the sample.

Points: every pixel of a sampled frame falls in one stratum, the set of
methods whose mask covers it (none, sam3, hab, sam3+hab, ...). Uniform points
would land almost entirely on open water, so each stratum gets a floor of
--min-per-stratum points, the rest are shared in proportion to area, and each
point carries weight = stratum area / points drawn from it.

A point is judged over a --support x --support window, and a method's call is
the majority of its mask over the same window, so human and machine answer the
same question. "Unsure" labels are left out of the rates and reported.

  python paper/scripts/point_audit.py sample \\
      --method sam3=results/site_20250319/sam3 --method hab=kom_masks_site \\
      --images-root images/trinity-2/20250319T181643 \\
      --per-image paper/data/agreement_per_image.csv \\
      --frames 25 --include-empty 15 --points 150 --out results/point_audit
  python paper/scripts/point_audit.py label --out results/point_audit
  python paper/scripts/point_audit.py compute --out results/point_audit

compute reads each method's mask at every labelled point and frame, and writes
those readings to predictions.csv. Given --predictions instead, it scores from
that file and needs no masks, which is how the committed labels in
paper/data/point_audit reproduce the paper's table.
"""

import argparse
import csv
import io
import json
import math
import random
import sys
import webbrowser
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

import common

RED = (255, 40, 40)
PRED_FIELDS = ["kind", "key", "method", "value"]


# -- sample ------------------------------------------------------------------

def frame_pools(per_image: Optional[str]) -> Tuple[List[str], List[str]]:
    """(frames some method detected, frames none did), from the per-image agreement CSV."""
    seen: Dict[str, bool] = defaultdict(bool)
    if per_image:
        with open(per_image, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    iou = float(r["iou"])
                except (KeyError, ValueError):
                    iou = float("nan")
                seen[r["image"]] |= not math.isnan(iou)
    return sorted(k for k, v in seen.items() if v), sorted(k for k, v in seen.items() if not v)


def choose_frames(args: argparse.Namespace, methods: Dict[str, Dict[str, Path]],
                  rng: random.Random) -> Dict[str, Tuple[str, float]]:
    """{stem: (group, weight)} for the sampled, empty-sampled and forced frames."""
    pool, empty_pool = frame_pools(args.per_image)
    if args.scenes_file:
        pool, empty_pool = common.read_stems(args.scenes_file), []
    if not pool:
        pool = sorted(set.intersection(*(set(m) for m in methods.values())))
    forced = [s for s in common.read_stems(args.force_frames) if all(s in m for m in methods.values())]
    # Forced frames are enumerated, not sampled, so they leave the pools and carry weight 1.0.
    pool = [s for s in pool if all(s in m for m in methods.values()) and s not in forced]
    empty_pool = [s for s in empty_pool if all(s in m for m in methods.values()) and s not in forced]
    if not pool:
        sys.exit("No frames have a mask for every --method.")
    det = sorted(rng.sample(pool, min(args.frames, len(pool))))
    emp = sorted(rng.sample(empty_pool, min(args.include_empty, len(empty_pool))))
    print(f"{len(det)} frame(s) from {len(pool)} where some method detected canopy")
    print(f"{len(emp)} frame(s) from {len(empty_pool)} where none did")
    meta = {s: ("detected_by_some", len(pool) / max(1, len(det))) for s in det}
    meta.update({s: ("detected_by_none", len(empty_pool) / max(1, len(emp))) for s in emp})
    meta.update({s: ("forced", 1.0) for s in forced})
    return meta


def stratum_codes(stems: List[str], methods: Dict[str, Dict[str, Path]], outdir: Path) -> Dict[str, Dict[int, int]]:
    """Per frame, a uint8 code map (bit i = method i covers the pixel) saved to disk, and its histogram."""
    names = list(methods)
    hist: Dict[str, Dict[int, int]] = {}
    for idx, stem in enumerate(stems):
        print(f"Pass 1, frame {idx + 1}/{len(stems)}: {stem}")
        masks = [common.read_mask(methods[n][stem]) for n in names]
        if len({m.shape for m in masks}) > 1:
            print(f"  ! {stem}: mask shapes differ - frame skipped")
            continue
        code = np.zeros(masks[0].shape, dtype=np.uint8)
        for i, m in enumerate(masks):
            code |= m.astype(np.uint8) << i
        np.save(outdir / "frames" / f"{stem}_code.npy", code)
        vals, counts = np.unique(code, return_counts=True)
        hist[stem] = dict(zip(vals.tolist(), counts.tolist()))
    return hist


def distribute(total: int, weights: Dict[str, int]) -> Dict[str, int]:
    """Split total across keys in proportion to weights, by largest remainder.

    Plain integer division would floor a stratum's share in every frame to zero
    whenever it gets fewer points than there are frames.
    """
    tot = sum(weights.values())
    if tot <= 0 or total <= 0:
        return {k: 0 for k in weights}
    exact = {k: total * w / tot for k, w in weights.items()}
    base = {k: int(v) for k, v in exact.items()}
    for k in sorted(weights, key=lambda k: -(exact[k] - base[k]))[:total - sum(base.values())]:
        base[k] += 1
    return base


def allocate(area: Dict[int, int], points: int, floor_pts: int) -> Dict[int, int]:
    floor = min(floor_pts, max(1, points // max(1, len(area))))
    left = max(0, points - floor * len(area))
    tot = sum(area.values())
    return {v: floor + int(round(left * a / tot)) for v, a in area.items()}


def draw_crop(im: Image.Image, x: int, y: int, args: argparse.Namespace) -> Image.Image:
    """Crop centred on the point, scaled for display, with the support window marked."""
    c = args.crop // 2
    box = (max(0, x - c), max(0, y - c), min(im.width, x + c), min(im.height, y + c))
    crop = im.crop(box).resize((args.display, args.display), Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(crop)
    k = args.display / (box[2] - box[0])
    cx, cy, r = (x - box[0]) * k, (y - box[1]) * k, max(3, args.support * k / 2)
    d.rectangle([cx - r, cy - r, cx + r, cy + r], outline=RED, width=2)
    for x0, y0, x1, y1 in ((cx - r * 3, cy, cx - r * 1.4, cy), (cx + r * 1.4, cy, cx + r * 3, cy),
                           (cx, cy - r * 3, cx, cy - r * 1.4), (cx, cy + r * 1.4, cx, cy + r * 3)):
        d.line([x0, y0, x1, y1], fill=RED, width=2)
    return crop


def cut_points(stem: str, code: np.ndarray, plan: Dict[int, Dict[str, int]], im: Image.Image, start_id: int,
               rng: random.Random, args: argparse.Namespace, names: List[str]) -> List[Dict[str, Any]]:
    half = args.support // 2
    h, w = code.shape
    rows: List[Dict[str, Any]] = []
    for v, per_frame in plan.items():
        n_here = per_frame.get(stem, 0)
        ys, xs = np.nonzero(code == v)
        if len(ys) == 0 or n_here <= 0:
            continue
        for j in rng.sample(range(len(ys)), min(n_here, len(ys))):
            y, x = int(ys[j]), int(xs[j])
            if not (half <= x < w - half and half <= y < h - half):
                continue
            pid = start_id + len(rows)
            buf = io.BytesIO()
            draw_crop(im, x, y, args).save(buf, "JPEG", quality=82)
            (Path(args.out) / "crops" / f"p{pid:05d}.jpg").write_bytes(buf.getvalue())
            on = [names[i] for i in range(len(names)) if v >> i & 1]
            rows.append({"id": pid, "image": stem, "x": x, "y": y, "stratum": "+".join(on) or "none",
                         "stratum_code": v, "label": "", "notes": ""})
    return rows


def write_sample(outdir: Path, rows: List[Dict[str, Any]], previewed: List[str],
                 meta: Dict[str, Tuple[str, float]], area: Dict[int, int], args: argparse.Namespace) -> None:
    drawn: Dict[int, int] = defaultdict(int)
    for r in rows:
        drawn[r["stratum_code"]] += 1
    for r in rows:
        r["weight"] = area[r["stratum_code"]] / drawn[r["stratum_code"]]
    with open(outdir / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "stratum", "weight", "label", "notes"])
        w.writeheader()
        for s in sorted(previewed):
            grp, wt = meta.get(s, ("detected_by_some", 1.0))
            w.writerow({"image": s, "stratum": grp, "weight": f"{wt:.6f}", "label": "", "notes": ""})
    with open(outdir / "points.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "image", "x", "y", "stratum", "stratum_code", "weight", "label",
                                          "notes"])
        w.writeheader()
        w.writerows(rows)
    (outdir / "config.json").write_text(json.dumps({
        "methods": dict(zip([common.split_spec(s)[0] for s in args.method], args.method)),
        "support": args.support, "crop": args.crop, "seed": args.seed, "frames": sorted(previewed),
        "strata_area": {str(k): v for k, v in area.items()}}, indent=2))


def cmd_sample(args: argparse.Namespace) -> None:
    methods = dict(common.index_masks(s) for s in args.method)
    if len(methods) > 8:
        sys.exit("At most 8 methods: the stratum code is one bit per method in a uint8.")
    rng = random.Random(args.seed)
    meta = choose_frames(args, methods, rng)
    outdir = Path(args.out)
    (outdir / "crops").mkdir(parents=True, exist_ok=True)
    (outdir / "frames").mkdir(parents=True, exist_ok=True)

    hist = stratum_codes(list(meta), methods, outdir)
    if not hist:
        sys.exit("No usable frames (mask shapes disagreed).")
    area: Dict[int, int] = defaultdict(int)
    for counts in hist.values():
        for v, c in counts.items():
            area[v] += c
    alloc = allocate(area, args.points, args.min_per_stratum)
    plan = {v: distribute(alloc[v], {s: hist[s].get(v, 0) for s in hist}) for v in area}

    rows: List[Dict[str, Any]] = []
    previewed: List[str] = []
    for stem in hist:
        code = np.load(outdir / "frames" / f"{stem}_code.npy")
        orig = common.find_original(args.images_root, stem)
        if orig is None:
            print(f"  ! no original frame for {stem} - skipped")
            continue
        with Image.open(orig) as src:
            im = src.convert("RGB")
        if im.size != (code.shape[1], code.shape[0]):
            print(f"  ! {stem}: frame size differs from the mask - skipped")
            continue
        prev = im.copy()
        prev.thumbnail((args.frame_preview, args.frame_preview), Image.Resampling.LANCZOS)
        prev.save(outdir / "frames" / f"{stem}.jpg", quality=85)
        previewed.append(stem)
        rows += cut_points(stem, code, plan, im, len(rows), rng, args, list(methods))
    for stem in hist:
        (outdir / "frames" / f"{stem}_code.npy").unlink(missing_ok=True)
    if not rows:
        sys.exit("No points sampled.")
    write_sample(outdir, rows, previewed, meta, area, args)
    print(f"\n{len(rows)} point(s) and {len(previewed)} frame(s) in {outdir}")
    print(f"Now run:  python paper/scripts/point_audit.py label --out {outdir}")


# -- label -------------------------------------------------------------------

_PAGE = """<!doctype html><meta charset=utf-8>
<title>Point audit</title>
<style>
 body{font:15px system-ui,sans-serif;margin:0;background:#111;color:#eee;
      display:flex;flex-direction:column;height:100vh}
 header{padding:10px 16px;background:#1b1b1b;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
 #bar{flex:1;height:8px;background:#333;border-radius:4px;overflow:hidden;min-width:120px}
 #fill{height:100%;background:#4caf50;width:0}
 #q{padding:8px 16px;background:#222;color:#ffd54f;font-weight:600}
 main{flex:1;display:flex;align-items:center;justify-content:center;padding:12px}
 img{max-width:min(92vw,900px);max-height:70vh;border:1px solid #444}
 img.pt{image-rendering:pixelated}
 footer{padding:12px 16px;background:#1b1b1b;display:flex;gap:10px;justify-content:center;flex-wrap:wrap}
 button{font:15px system-ui;padding:10px 18px;border:0;border-radius:6px;cursor:pointer;color:#fff}
 .y{background:#2e7d32}.n{background:#c62828}.u{background:#f9a825;color:#222}.b{background:#444}
 small{color:#bbb}
 #phase{padding:3px 9px;border-radius:10px;background:#37474f;font-size:13px}
</style>
<header>
  <b>Point audit</b><span id=phase></span>
  <span id=pos></span><div id=bar><div id=fill></div></div>
  <span id=meta></span>
  <button class=b onclick=save()>Save</button>
</header>
<div id=q></div>
<main><img id=im></main>
<footer>
  <button class=y onclick=mark('kelp')>Kelp &nbsp;<small>Y</small></button>
  <button class=n onclick=mark('not')>Not kelp &nbsp;<small>N</small></button>
  <button class=u onclick=mark('unsure')>Unsure &nbsp;<small>U</small></button>
  <button class=b onclick=back()>&larr; Back</button>
</footer>
<script>
let F=__FRAMES__, P=__POINTS__;
let phase = F.length ? 0 : 1, i = 0;
const L = () => phase ? P : F;
function show(){
  const l = L();
  while(i < l.length && l[i].label) i++;
  if(i >= l.length){
    if(phase === 0){ phase = 1; i = 0; return show(); }
    document.getElementById('im').removeAttribute('src');
    document.getElementById('q').textContent = 'All done - press Save.';
    document.getElementById('pos').textContent = '';
    document.getElementById('fill').style.width = '100%';
    return;
  }
  const c = l[i], im = document.getElementById('im');
  if(phase === 0){
    im.className = ''; im.src = '/frames/' + c.image + '.jpg';
    document.getElementById('q').textContent = 'Is there ANY kelp canopy anywhere in this frame?';
    document.getElementById('meta').textContent = c.image.slice(-26);
  } else {
    im.className = 'pt';
    im.src = '/crops/p' + String(c.id).padStart(5,'0') + '.jpg';
    document.getElementById('q').textContent = 'Is the area inside the RED BOX kelp?  (ignore the rest of the crop)';
    document.getElementById('meta').textContent = 'predicted: ' + c.stratum;
  }
  document.getElementById('phase').textContent = phase ? 'pass 2 of 2 - points' : 'pass 1 of 2 - whole frames';
  document.getElementById('pos').textContent = (i+1) + ' / ' + l.length;
  const done = l.filter(x => x.label).length;
  document.getElementById('fill').style.width = (100*done/l.length) + '%';
}
function mark(v){ const l=L(); if(i<l.length){ l[i].label=v; i++; show(); autosave(); } }
function back(){ i = Math.max(0, i-1); L()[i].label=''; show(); }
let t=null;
function autosave(){ clearTimeout(t); t=setTimeout(save, 1500); }
function save(){
  fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},
    body: JSON.stringify({frames:F, points:P})})
   .then(r => { if(r.ok) document.getElementById('meta').textContent += '  \\u2713'; });
}
addEventListener('keydown', e => {
  const k = e.key.toLowerCase();
  if(k=='y') mark('kelp'); else if(k=='n') mark('not');
  else if(k=='u') mark('unsure'); else if(k=='arrowleft') back();
});
show();
</script>"""


def read_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: List[Dict[str, str]]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def apply_labels(outdir: Path, data: Dict[str, Any], pts: List[Dict[str, str]],
                 frms: List[Dict[str, str]]) -> None:
    """Merge labels posted by the browser into points.csv / frames.csv."""
    by_id = {int(d["id"]): d.get("label", "") for d in data.get("points", [])}
    for r in pts:
        r["label"] = by_id.get(int(r["id"]), r["label"])
    write_rows(outdir / "points.csv", pts)
    if frms:
        by_img = {d["image"]: d.get("label", "") for d in data.get("frames", [])}
        for r in frms:
            r["label"] = by_img.get(r["image"], r["label"])
        write_rows(outdir / "frames.csv", frms)
    print(f"  saved - frames {sum(1 for r in frms if r['label'])}/{len(frms)}, "
          f"points {sum(1 for r in pts if r['label'])}/{len(pts)}", flush=True)


def label_handler(outdir: Path, page: bytes, pts: List[Dict[str, str]],
                  frms: List[Dict[str, str]]) -> type:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body, ctype = page, "text/html; charset=utf-8"
            elif self.path.startswith(("/crops/", "/frames/")) and (outdir / self.path.lstrip("/")).exists():
                body, ctype = (outdir / self.path.lstrip("/")).read_bytes(), "image/jpeg"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", 0))
            apply_labels(outdir, json.loads(self.rfile.read(n) or b"{}"), pts, frms)
            self.send_response(204)
            self.end_headers()

    return Handler


def cmd_label(args: argparse.Namespace) -> None:
    outdir = Path(args.out)
    pts, frms = read_rows(outdir / "points.csv"), read_rows(outdir / "frames.csv")
    if not pts:
        sys.exit(f"{outdir / 'points.csv'} not found - run `sample` first.")
    page = (_PAGE.replace("__POINTS__", json.dumps([{"id": int(r["id"]), "stratum": r["stratum"],
                                                     "label": r["label"]} for r in pts]))
                 .replace("__FRAMES__", json.dumps([{"image": r["image"], "label": r["label"]} for r in frms]))
                 .encode())
    srv = HTTPServer((args.host, args.port), label_handler(outdir, page, pts, frms))
    url = f"http://localhost:{args.port}/"
    print(f"Labelling UI: {url}\n  pass 1 - {len(frms)} whole frames: is there ANY canopy?\n"
          f"  pass 2 - {len(pts)} points: is the RED BOX canopy?\n"
          "  Y = kelp   N = not kelp   U = unsure   <- = back.  Autosaves; Ctrl-C when finished.")
    webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")


# -- compute -----------------------------------------------------------------

def mask_predictions(points: List[Dict[str, str]], frames: List[Dict[str, str]], specs: List[str],
                     half: int) -> List[List[str]]:
    """Each method's reading at every labelled point (window fraction) and frame (coverage %)."""
    methods = dict(common.index_masks(s) for s in specs)
    stems = sorted({r["image"] for r in points} | {r["image"] for r in frames})
    out = []
    for stem in stems:
        for name, idx in methods.items():
            if stem not in idx:
                continue
            m = common.read_mask(idx[stem])
            out.append(["frame", stem, name, f"{m.sum() / m.size * 100.0:.6f}"])
            for r in (p for p in points if p["image"] == stem):
                x, y = int(r["x"]), int(r["y"])
                window = m[max(0, y - half):y + half + 1, max(0, x - half):x + half + 1]
                out.append(["point", r["id"], name, f"{window.mean():.6f}"])
    return out


def read_predictions(path: Path) -> Dict[str, Dict[Tuple[str, str], float]]:
    """{method: {(kind, key): value}}"""
    out: Dict[str, Dict[Tuple[str, str], float]] = defaultdict(dict)
    for r in read_rows(path):
        out[r["method"]][(r["kind"], r["key"])] = float(r["value"])
    return out


def tally(items: List[Tuple[str, bool, float]], preds: Dict[Tuple[str, str], float], kind: str,
          cutoff: float) -> Tuple[Dict[str, float], Dict[str, int]]:
    """Weighted and raw confusion counts; a method says canopy when its reading exceeds cutoff."""
    acc: Dict[str, float] = defaultdict(float)
    raw: Dict[str, int] = defaultdict(int)
    for key, truth, weight in items:
        if (kind, key) not in preds:
            continue
        said = preds[(kind, key)] > cutoff
        cell = ("t" if truth == said else "f") + ("p" if said else "n")
        acc[cell] += weight
        raw[cell] += 1
    return acc, raw


def rates(a: Dict[str, float]) -> List[float]:
    """precision, recall, F1, accuracy from (weighted) confusion counts."""
    tp, fp, fn, tn = a["tp"], a["fp"], a["fn"], a["tn"]
    pr = tp / (tp + fp) if tp + fp else float("nan")
    rc = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * pr * rc / (pr + rc) if not (math.isnan(pr) or math.isnan(rc)) and pr + rc else float("nan")
    total = tp + fp + fn + tn
    return [pr, rc, f1, (tp + tn) / total if total else float("nan")]


def write_table(outdir: Path, stem: str, rows: List[List[Any]]) -> None:
    with open(outdir / f"{stem}.csv", "w", newline="") as f, open(outdir / f"{stem}_table.tex", "w") as t:
        w = csv.writer(f)
        w.writerow(["method", "precision", "recall", "f1", "accuracy", "n_tp", "n_fp", "n_fn", "n_tn"])
        w.writerows(rows)
        t.write("% method & precision & recall & F1 & accuracy\\\\\n")
        for r in rows:
            t.write(f"{r[0]} & {float(r[1]):.2f} & {float(r[2]):.2f} & {float(r[3]):.2f} & {float(r[4]):.2f}\\\\\n")
    print(f"wrote {outdir}/{stem}.csv and {stem}_table.tex")


def score_level(title: str, items: List[Tuple[str, bool, float]], preds: Dict[str, Dict[Tuple[str, str], float]],
                kind: str, cutoff: float) -> List[List[Any]]:
    hdr = f"{'method':<10} {'precision':>9} {'recall':>7} {'F1':>6} {'accuracy':>9}   (unweighted: tp/fp/fn/tn)"
    print(f"\n-- {title} --\n{hdr}\n{'-' * len(hdr)}")
    rows = []
    for name, p in preds.items():
        acc, raw = tally(items, p, kind, cutoff)
        pr, rc, f1, ov = rates(acc)
        print(f"{name:<10} {pr:>9.3f} {rc:>7.3f} {f1:>6.3f} {ov:>9.3f}   "
              f"{raw['tp']}/{raw['fp']}/{raw['fn']}/{raw['tn']}")
        rows.append([name, f"{pr:.4f}", f"{rc:.4f}", f"{f1:.4f}", f"{ov:.4f}",
                     raw["tp"], raw["fp"], raw["fn"], raw["tn"]])
    return rows


def cmd_compute(args: argparse.Namespace) -> None:
    outdir = Path(args.out)
    cfg = json.loads((outdir / "config.json").read_text())
    points = read_rows(outdir / "points.csv")
    scored = [r for r in points if r["label"] in ("kelp", "not")]
    unsure = sum(1 for r in points if r["label"] == "unsure")
    frames = [r for r in read_rows(outdir / "frames.csv") if r["label"] in ("kelp", "not")]
    if not scored:
        sys.exit("No labelled points - run `label` first.")

    if args.predictions:
        preds = read_predictions(Path(args.predictions))
    else:
        rows = mask_predictions(scored, frames, args.method or list(cfg["methods"].values()), cfg["support"] // 2)
        dst = outdir / "predictions.csv"
        with open(dst, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(PRED_FIELDS)
            w.writerows(rows)
        print(f"wrote {dst}")
        preds = read_predictions(dst)

    print(f"\n{len(scored)} labelled point(s) ({sum(1 for r in scored if r['label'] == 'kelp')} kelp), "
          f"{unsure} unsure ({100 * unsure / max(1, len(scored) + unsure):.1f}%), "
          f"support window {cfg['support']}x{cfg['support']} px")
    items = [(r["id"], r["label"] == "kelp", float(r["weight"])) for r in scored]
    write_table(outdir, "point_audit", score_level("point level", items, preds, "point", 0.5))
    if frames:
        f_items = [(r["image"], r["label"] == "kelp", float(r.get("weight") or 1.0)) for r in frames]
        write_table(outdir, "frame_audit", score_level(f"frame level - {len(frames)} frame(s)", f_items, preds,
                                                       "frame", args.frame_min_coverage))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--method", action="append", required=True, metavar="NAME=DIR")
    s.add_argument("--images-root", action="append", required=True, metavar="DIR")
    s.add_argument("--per-image", default=None, help="agreement_per_image.csv; defines the frame pools")
    s.add_argument("--scenes-file", action="append", default=[], help="sample from these stems instead")
    s.add_argument("--frames", type=int, default=12)
    s.add_argument("--include-empty", type=int, default=8)
    s.add_argument("--force-frames", action="append", default=[], metavar="TXT",
                   help="repeatable; stems always included, weight 1.0")
    s.add_argument("--frame-preview", type=int, default=1400)
    s.add_argument("--points", type=int, default=150)
    s.add_argument("--min-per-stratum", type=int, default=15)
    s.add_argument("--support", type=int, default=5)
    s.add_argument("--crop", type=int, default=512)
    s.add_argument("--display", type=int, default=512)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="results/point_audit")
    lab = sub.add_parser("label")
    lab.add_argument("--out", default="results/point_audit")
    lab.add_argument("--port", type=int, default=8765)
    lab.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach the UI from another machine")
    c = sub.add_parser("compute")
    c.add_argument("--out", default="results/point_audit")
    c.add_argument("--method", action="append", default=None, metavar="NAME=DIR",
                   help="mask directories; default: the ones recorded by `sample`")
    c.add_argument("--predictions", default=None, metavar="CSV",
                   help="score from a predictions.csv written by an earlier compute, without masks")
    c.add_argument("--frame-min-coverage", type=float, default=0.0)
    args = ap.parse_args()
    {"sample": cmd_sample, "label": cmd_label, "compute": cmd_compute}[args.cmd](args)


if __name__ == "__main__":
    main()
