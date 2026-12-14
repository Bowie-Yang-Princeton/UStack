"""The lab's MATTG batch 2 flakes and layouts against UStack's graphene layer identification and auto design.

Inputs (read only):

* ``Gr device training/Layer OM Image/Stack k/`` — the lab's flake photos, labelled: ``… graphene 3 cut.png`` (one monolayer
  cut in three pieces, one per graphene layer), ``… top hBN.png``, ``… bottom hBN.png`` (user, 2026-12-09);
* ``Gr device training/2026-09-26/MATTG2.pptx`` — the lab's layouts: the same photos placed and turned over each other, and
  the three graphene pieces drawn as free-form outlines at their stacked places.

This tool:

1. **identifies the layers** in each graphene photo (``ustack.graphene_layers``: light corrected over the field, layer
   count per pixel, the cut pieces, each piece's monolayer border, its folds / thicker graphite / tears) and compares each
   piece with the outline the lab drew for it (rigid fit, IoU; how much of the lab's outline is monolayer, how much of the
   non-monolayer parts it includes);
2. **places the lab's layout from the images**: each piece's monolayer border (with its non-monolayer parts) moved where the
   lab drew it (the fit above), the hBN photos traced and placed as on the slide, each with its role from the file name;
3. measures the lab's layout (twisted region of monolayer, what survives the misalignment ``stack.alignment_shift_um``, how
   far each hBN reaches past it) and runs the auto design from a scrambled start (``ustack/autolayout_gr.py``);
4. writes ``docs/mattg_layout_report.md``, ``docs/training/mattg_layers_stack<k>.jpg`` (identification) and
   ``docs/training/mattg_layout_stack<k>.jpg`` (lab left, UStack right).

The run uses a temporary copy of config/ (values the lab has not entered are stand-ins for this report only, as in
``tools/learn_graphene_designs.py``)::

    python tools/learn_graphene_layouts.py
"""

from __future__ import annotations

import glob
import itertools
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from ustack import autolayout as al  # noqa: E402
from ustack import ebl_flow as ef  # noqa: E402
from ustack import geometry as geo  # noqa: E402
from ustack import graphene_layers as gl  # noqa: E402
from ustack import imaging  # noqa: E402
from ustack import lab_designs as ld  # noqa: E402
from ustack import templates  # noqa: E402
from ustack.config import LabConfig  # noqa: E402

PPTX = ROOT / "Gr device training" / "2026-09-26" / "MATTG2.pptx"
LAYER_OM = ROOT / "Gr device training" / "Layer OM Image"
REPORT = ROOT / "docs" / "mattg_layout_report.md"
OUT_IMG = ROOT / "docs" / "training"
FOV_100X = 143.28
#: Stand-ins for values the lab has not entered (this report only; the same as tools/learn_graphene_designs.py).
STAND_INS = {"gr.twisted_margin_um": 0.0, "gr.tg_exit_clearance_um": 1.0}
STAND_IN_RULES = {"ebl.contact_overlap_um": 1.0}
#: How the scrambled start moves each graphene piece (µm) and the hBN (°, µm): far from the lab's places.
SCRAMBLE = [(0.0, 0.0), (45.0, -30.0), (-40.0, 35.0), (60.0, 50.0)]
FIT_RES = 0.17          # µm per raster pixel of the outline ↔ piece fit
FIT_TURN = 15.0         # ± turn searched (°)


# ---------------------------------------------------------------------- the slides and the labelled photos
def _labelled(stack: int) -> dict[str, np.ndarray]:
    """role ("graphene" | "top hBN" | "bottom hBN") → the lab's labelled photo of stack ``stack``."""
    out = {}
    for f in glob.glob(str(LAYER_OM / f"Stack {stack}" / "*.png")):
        name = Path(f).stem.lower()
        role = "graphene" if "graphene" in name else ("top hBN" if "top hbn" in name else ("bottom hBN" if "bottom hbn" in name else None))
        if role:
            out[role] = cv2.imread(f)
    return out


def _slide_picture(slide: dict, image: np.ndarray) -> dict:
    """The slide picture that is ``image`` (same photo, any size), with ``image`` in its place (its own pixels)."""
    best, pic = None, None
    for p in slide["pictures"]:
        a = cv2.resize(p["image"], (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
        d = float(np.abs(a.astype(int) - image.astype(int)).mean())
        if best is None or d < best:
            best, pic = d, p
    if best is None or best > 6.0:
        raise ValueError("a labelled photo is not on the slide")
    return dict(pic, image=image)


def _to_um(k: float, pts) -> list[tuple[float, float]]:
    return [(x * k, -y * k) for x, y in pts]


def _image_record(pic: dict, k: float) -> dict:
    """The image record (px → µm, ``canvas.image_transform``) that places a slide picture as on the slide (y up)."""
    H, W = pic["image"].shape[:2]
    cx, cy = pic["ext"]
    ox, oy = pic["off"]
    s = k * cx / W
    a = -pic["rot"]                                  # clockwise on the slide (y down) → counter-clockwise, y up
    # the picture's middle stays at the box's middle
    mid = (k * (ox + cx / 2), -k * (oy + cy / 2))
    c, sn = math.cos(math.radians(a)) * s, math.sin(math.radians(a)) * s
    tx = mid[0] - (c * W / 2 + sn * H / 2)
    ty = mid[1] - (sn * W / 2 - c * H / 2)
    return {"um_per_px": s, "angle_deg": a, "x": tx, "y": ty, "mirror": False}


def lab_slides(pptx: Path = PPTX) -> dict[int, dict]:
    out = {}
    for slide in ld.read_layout_slides(pptx):
        title = next((t for t in slide["texts"] if t.lower().startswith("stack")), None)
        if title is None or not slide["pictures"] or len(slide["shapes"]) < 2:
            continue
        out[int("".join(ch for ch in title if ch.isdigit()))] = slide
    return out


# ---------------------------------------------------------------------- 1. identification
def _fit(outline: list, target: list, res: float = FIT_RES):
    """Rigid fit (turn ± ``FIT_TURN``°, shift) of ``outline`` onto ``target`` (µm): (IoU, turn °, placed outline)."""
    box = al._union_box(al._bbox([target]), al._bbox([outline]))
    pad = 30.0
    x0, y0 = box[0] - pad, box[1] - pad
    shape = (int((box[3] - box[1] + 2 * pad) / res) + 1, int((box[2] - box[0] + 2 * pad) / res) + 1)
    T = al._mask([target], x0, y0, res, shape).astype(np.float32)
    tc = geo.centroid(target)
    oc = geo.centroid(outline)
    best = (-1.0, 0.0, outline)
    for a in np.arange(-FIT_TURN, FIT_TURN + 1e-9, 0.5):
        q = al._moved(al._turn(outline, float(a), oc), tc[0] - oc[0], tc[1] - oc[1])
        bb = al._bbox([q])
        m = al._mask([q], bb[0] - res, bb[1] - res, res, (int((bb[3] - bb[1]) / res) + 3, int((bb[2] - bb[0]) / res) + 3))
        if m.shape[0] >= T.shape[0] or m.shape[1] >= T.shape[1]:
            continue
        cc = cv2.matchTemplate(T, m.astype(np.float32), cv2.TM_CCORR)
        _, mx, _, loc = cv2.minMaxLoc(cc)
        iou = mx / (m.sum() + T.sum() - mx)
        if iou > best[0]:
            dx = x0 + loc[0] * res - (bb[0] - res)
            dy = y0 + loc[1] * res - (bb[1] - res)
            best = (float(iou), float(a), al._moved(q, dx, dy))
    return best


def _rigid(src: list, dst: list) -> tuple[np.ndarray, np.ndarray]:
    """Rotation + shift (m, t) taking the points ``src`` to ``dst`` (least squares, no mirror)."""
    A, B = np.asarray(src, float), np.asarray(dst, float)
    ca, cb = A.mean(0), B.mean(0)
    U, _s, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    R = (U @ Vt).T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = (U @ Vt).T
    return R, cb - R @ ca


def identify(stack: int, slide: dict) -> dict:
    """The pieces of stack ``stack``'s graphene photo against the lab's outlines: {"pieces" (Piece, image px), "record"
    (image record placing the photo as on the slide), "match" [lab outline k → piece index], "iou", "turn", "lab" (lab
    outlines, µm), "poses" [(m, t) piece → where the lab drew it], "on_mono", "parts_in"}."""
    photos = _labelled(stack)
    im = photos["graphene"]
    pic = _slide_picture(slide, im)
    k = FOV_100X / pic["ext"][0]
    rec = _image_record(pic, k)
    lm = gl.layer_map(im, rec["um_per_px"])
    cut, _rest = gl.find_pieces(lm)
    borders = [gl.px_to_design(rec, p.border) for p in cut]
    lab = [_to_um(k, s["points"]) for s in slide["shapes"]]
    F = {(g, p): _fit(lab[g], borders[p]) for g in range(len(lab)) for p in range(len(borders))}
    perm = max(itertools.permutations(range(len(borders)), len(lab)), key=lambda pm: sum(F[(g, pm[g])][0] for g in range(len(lab))))
    out = {"pieces": cut, "record": rec, "match": list(perm), "iou": [], "turn": [], "lab": lab, "poses": [], "on_mono": [],
           "parts_in": [], "borders": borders, "lm": lm, "pic": pic, "k": k}
    for g, p in enumerate(perm):
        iou, a, placed = F[(g, p)]
        out["iou"].append(iou)
        out["turn"].append(a)
        # where the lab drew piece p: the inverse of the fit (lab outline → piece)
        m, t = _rigid(placed, lab[g])
        out["poses"].append((m, t))
        L = geo.region(placed)
        out["on_mono"].append(geo.area(L & geo.region(borders[p])) / max(geo.area(L), 1e-9))
        parts = [gl.px_to_design(rec, q["px"]) for q in cut[p].parts if q["layers"] >= 2]
        pa = geo.area(geo.regions(parts).merged()) if parts else 0.0
        out["parts_in"].append(geo.area(L & geo.regions(parts).merged()) / pa if pa > 0 else None)
    return out


def identify_all() -> dict[int, dict]:
    slides = lab_slides()
    return {s: identify(s, slides[s]) for s in sorted(slides) if (LAYER_OM / f"Stack {s}").is_dir()}


# ---------------------------------------------------------------------- 2. the lab's layout from the images
def _hbn(stack: int, slide: dict) -> dict[str, list]:
    """role → traced hBN border placed as on the slide (µm)."""
    out = {}
    for role, im in _labelled(stack).items():
        if role == "graphene":
            continue
        pic = _slide_picture(slide, im)
        k = FOV_100X / pic["ext"][0]
        poly, _seed = imaging.auto_trace(im)
        out[role] = _to_um(k, ld.picture_to_slide(pic, poly))
    return out


def _device(ident: dict, hbn: dict, name: str, scramble: bool):
    """A MATTG device with the pieces (monolayer borders, their parts) where the lab drew them — or moved away — and the
    hBN by role."""
    spec = templates.new_device_from(templates.load_template("mattg_metal_gates"), name)
    devs = [l for l in spec.layers if l.function == "device_layer"]
    for g, (layer, p) in enumerate(zip(devs, ident["match"])):
        piece = ident["pieces"][p]
        rec = dict(ident["record"], path=f"piece{p + 1}.png", trace={"how": "cut", "mode": "monolayer", "parts": piece.parts})
        if scramble:
            dx, dy = SCRAMBLE[g % len(SCRAMBLE)]
            m, t = np.eye(2), np.array([dx, dy])
        else:
            m, t = ident["poses"][g]
        layer.image = ef._image_after(rec, m, t)
        layer.image["trace"] = rec["trace"]
        layer.outline = [list(m @ np.asarray(q) + t) for q in ident["borders"][p]]
    for uid, role in (("BBN", "bottom hBN"), ("TBN", "top hBN")):
        poly = hbn[role]
        if scramble:
            c = geo.centroid(poly)
            j = 0 if uid == "BBN" else 1
            poly = al._moved(al._turn(poly, 35.0 + 50 * j, c), 30.0 - 70 * j, 20.0)
        spec.layer(uid).outline = [list(q) for q in poly]
    return spec


def _usable(spec) -> list:
    """Each device layer's border without its non-monolayer parts (regions)."""
    out = []
    for l in spec.layers:
        if l.function == "device_layer":
            r = geo.region(l.outline)
            holes = gl.not_monolayer(l)
            out.append(r - geo.regions(holes).merged() if holes else r)
    return out


def _margin(inner: list, outer: list) -> float:
    """The largest d (µm, 0.05 steps) with ``inner`` grown by d inside ``outer`` (negative: sticks out)."""
    I, O = geo.regions(inner).merged(), geo.regions(outer).merged()
    if not (I - O).is_empty():
        return -1.0
    lo, hi = 0.0, 40.0
    while hi - lo > 0.05:
        mid = (lo + hi) / 2
        if (geo.sized(I, mid) - O).is_empty():
            lo = mid
        else:
            hi = mid
    return lo


def _draw_ident(path: Path, ident: dict) -> None:
    lm, rec = ident["lm"], ident["record"]
    im = cv2.resize(ident["pic"]["image"], (lm.counts.shape[1], lm.counts.shape[0]), interpolation=cv2.INTER_AREA)
    s = rec["um_per_px"] / lm.f                       # µm per working px
    inv = lambda pts: np.round([((x - rec["x"]) / s, -(y - rec["y"]) / s) for x, y in pts]).astype(np.int32)   # noqa: E731
    for i, p in enumerate(ident["pieces"]):
        cv2.polylines(im, [np.round(np.array(p.border) * lm.f).astype(np.int32)], True, (40, 170, 40), 2, cv2.LINE_AA)
        for q in p.parts:
            col = (30, 30, 220) if q["layers"] >= 2 else (0, 160, 230)
            cv2.polylines(im, [np.round(np.array(q["px"]) * lm.f).astype(np.int32)], True, col, 1, cv2.LINE_AA)
        cx, cy = np.array(p.centre) * lm.f
        cv2.putText(im, str(i + 1), (int(cx) - 6, int(cy) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 90, 0), 2, cv2.LINE_AA)
    for g, p in enumerate(ident["match"]):
        m, t = ident["poses"][g]
        back = [list(np.linalg.solve(m, np.asarray(q) - t)) for q in ident["lab"][g]]     # the lab's outline on its piece
        cv2.polylines(im, [inv(back)], True, (200, 40, 200), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, 88])


def _draw(path: Path, panels: list[tuple[str, dict, list, list]]) -> None:
    tiles = []
    for title, outl, metal, usable in panels:
        polys = [q for q in outl.values()] + [q for v in metal for q in v[1]]
        pts = np.array([q for p in polys for q in p], float)
        x0, y0 = pts.min(0) - 4
        x1, y1 = pts.max(0) + 4
        s = 620 / max(x1 - x0, y1 - y0)
        im = np.full((680, 660, 3), 255, np.uint8)
        P = lambda p: np.round([((x - x0) * s + 20, (y1 - y) * s + 50) for x, y in p]).astype(np.int32)   # noqa: E731
        tw = None
        for r in usable:
            tw = r if tw is None else tw & r
        for q in geo.to_polys(tw) if tw is not None else []:
            cv2.fillPoly(im, [P(q)], (120, 220, 120))
        for key, poly in outl.items():
            col = (60, 60, 60) if key.startswith("G") else ((255, 130, 0) if key == "BBN" else (200, 0, 200))
            cv2.polylines(im, [P(poly)], True, col, 1 if key.startswith("G") else 2, cv2.LINE_AA)
        for col, polys in metal:
            for q in polys:
                cv2.polylines(im, [P(q)], True, col, 1, cv2.LINE_AA)
        cv2.putText(im, title, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2, cv2.LINE_AA)
        tiles.append(im)
    cv2.imwrite(str(path), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])


def _spec_with(spec, outlines: dict):
    s = spec.copy()
    for u, p in outlines.items():
        L = s.layer(u)
        if L.function == "device_layer" and L.outline:
            m, t = _rigid(L.outline, p)
            L.image = ef._image_after(L.image, m, t) | {"trace": L.image.get("trace")}
        L.outline = [list(q) for q in p]
    return s


def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    shutil.copytree(ROOT / "config", tmp / "config")
    cfg = LabConfig(tmp / "config")
    used = {}
    for k, v in STAND_INS.items():
        if cfg.preset(k) is None:
            cfg.set_preset(k, v)
            used[k] = v
    for k, v in STAND_IN_RULES.items():
        if cfg.value(k) is None:
            cfg.rules[k].value, cfg.rules[k].status = v, "approved"
            used[k] = v
    shift = float(cfg.value("stack.alignment_shift_um") or 0.0)
    slides = lab_slides()
    md = ["# MATTG batch 2: the lab's graphene layers and flake layouts, and UStack", "",
          "Written by `tools/learn_graphene_layouts.py` from the lab's labelled flake photos (`Gr device training/Layer OM "
          "Image/Stack k/`: the cut monolayer graphene, the top hBN, the bottom hBN) and the lab's layouts of the same photos "
          "(`Gr device training/2026-09-26/MATTG2.pptx`: the photos placed and turned over each other, the three graphene pieces "
          f"drawn at their stacked places). Scale = the 100x field of view ({FOV_100X:g} µm). Misalignment used: {shift:g} µm "
          "(`stack.alignment_shift_um`)"
          + (f"; stand-ins for values not in config/ (this report only): {', '.join(f'{k} = {v:g}' for k, v in used.items())}"
             if used else "") + ".", "",
          "## 1. The graphene layers found in the photos", "",
          "`ustack/graphene_layers.py` counts the graphene layers of every pixel (light corrected over the field; contrast ÷ "
          "the monolayer's, split half-way between the thin-film model's levels), splits the cut monolayer into its pieces and "
          "gives each piece its **monolayer border** (folds, thicker graphite and tears left out). Each piece is compared with "
          "the outline the lab drew for it, fitted on it by a turn and a shift.", "",
          "| stack | piece | monolayer (µm²) | not monolayer | IoU with the lab's outline | lab's outline on monolayer | of the 2+ layer parts inside the lab's outline |",
          "|---|---|---|---|---|---|---|"]
    idents, hbns = {}, {}
    for stack in sorted(slides):
        if not (LAYER_OM / f"Stack {stack}").is_dir():
            continue
        ident = idents[stack] = identify(stack, slides[stack])
        hbns[stack] = _hbn(stack, slides[stack])
        for g, p in enumerate(ident["match"]):
            pc = ident["pieces"][p]
            pin = ident["parts_in"][g]
            md.append(f"| {stack} | {p + 1} (lab's outline {g + 1}) | {pc.area_um2:.0f} | {gl.parts_text(pc.parts)} | "
                      f"{ident['iou'][g]:.2f} | {100 * ident['on_mono'][g]:.0f} % | "
                      f"{'—' if pin is None else f'{100 * pin:.0f} %'} |")
        _draw_ident(OUT_IMG / f"mattg_layers_stack{stack}.jpg", ident)
        print(md[-1], flush=True)
    md += ["", "Overlays: `docs/training/mattg_layers_stack<k>.jpg` — the graphene photo with each piece's monolayer border "
           "(green, numbered along the flake), its bilayer folds / thicker graphite (red) and tears (orange), and the lab's "
           "outline moved back onto its piece (magenta).", "",
           "## 2. The layouts", "",
           "The lab's layout rebuilt from the images: each piece's monolayer border (and its non-monolayer parts) placed where "
           "the lab drew it; the hBN photos traced and placed as on the slide, each by its label. **Twisted region** = overlap "
           "of the monolayer of all three pieces; *after misalignment* = the overlap of the pieces each shrunk by the "
           "misalignment — what the auto design maximises. **UStack** starts from the pieces as they lie in the photo, moved "
           "45–60 µm apart, both hBN turned and moved, and keeps the twist (shift only).", "",
           "| stack | lab: twisted region (after misalignment) | UStack (after misalignment) | probe arms: lab layout / UStack | bottom hBN past the twisted region: lab / UStack (µm) | top hBN past it: lab / UStack (µm) | time |",
           "|---|---|---|---|---|---|---|"]
    for stack, ident in idents.items():
        hbn = hbns[stack]
        spec_lab = _device(ident, hbn, f"lab stack {stack}", False)
        us = _usable(spec_lab)
        tw = us[0]
        for r in us[1:]:
            tw = tw & r
        rob = None
        for r in us:
            g = geo.sized(r, -shift) if shift else r
            rob = g if rob is None else rob & g
        tw_p = geo.to_polys(tw)
        lab_m = [_margin(tw_p, [hbn["bottom hBN"]]), _margin(tw_p, [hbn["top hBN"]])]
        devs = {l.uid for l in spec_lab.layers if l.function == "device_layer"}
        lab_c = al.auto_design(spec_lab, cfg, ef.Flow.of(spec_lab), movable={"BBN", "TBN"}, level_gate=False, longer=False)[0]   # the lab's placement rated with a free drop
        spec = _device(ident, hbn, f"stack {stack}", True)
        t0 = time.time()
        c = al.auto_design(spec, cfg, ef.Flow.of(spec), longer=False)[0]
        dt = time.time() - t0
        sp = _spec_with(spec, c.outlines)
        us_u = _usable(sp)
        tw_u = us_u[0]
        for r in us_u[1:]:
            tw_u = tw_u & r
        u_m = [_margin(geo.to_polys(tw_u), [c.outlines["BBN"]]), _margin(geo.to_polys(tw_u), [c.outlines["TBN"]])]
        md.append(f"| {stack} | {geo.area(tw):.0f} µm² ({geo.area(rob):.0f}) | {c.twisted_area:.0f} µm² ({c.robust_area:.0f}) | "
                  f"{lab_c.pairs} / {c.pairs} | {lab_m[0]:.1f} / {u_m[0]:.1f} | {lab_m[1]:.1f} / {u_m[1]:.1f} | {dt:.1f} s |")
        lab_outl = {l.uid: [tuple(q) for q in l.outline] for l in spec_lab.layers if l.outline and (l.uid in devs or l.uid in ("BBN", "TBN"))}
        metal = lambda cand: [((0, 140, 255), cand.metal.get("bottom_gate", [])), ((255, 160, 0), cand.metal.get("top_gate", [])),   # noqa: E731
                              ((0, 0, 0), cand.metal.get("arms", [])), ((0, 170, 0), cand.metal.get("kept", []))]
        _draw(OUT_IMG / f"mattg_layout_stack{stack}.jpg",
              [(f"stack {stack}: the lab's layout", lab_outl, [], us),
               (f"UStack: {c.twisted_area:.0f} um2, {c.pairs} arms", {u: p for u, p in c.outlines.items() if u in devs or u in ("BBN", "TBN")},
                metal(c), us_u)])
        print(md[-1], flush=True)
    md += ["", "Overlays: `docs/training/mattg_layout_stack<k>.jpg` — left the lab's layout (graphene pieces thin grey, the "
           "monolayer twisted region filled green, bottom hBN blue, top hBN magenta), right UStack's (with the bottom gate "
           "orange, the top gate light blue, the arms black and the window the board etch keeps green).", "",
           "## Findings", "",
           "- **The lab's graphene outlines are the monolayer of each cut piece.** UStack's pieces match them (IoU column); "
           "90–99 % of each lab outline lies on monolayer and the lab leaves the folds and thicker graphite out (stack 6's "
           "3–7+ layer graphite along the pieces' side: ≤ 1 % inside the lab's outlines; stack 5's 54 µm² bilayer strip: 16 %).",
           "- **Order along the flake:** in every stack the lab drew one end piece where it was cut, the middle piece one "
           "piece-spacing away and the far end two — the pieces were picked up one after another along the flake. The slides do "
           "not say which end is the top layer (the lab's outline numbering runs one way in stacks 5 and 6, the other in stack 4); "
           "UStack gives piece 1 to the lowest graphene layer by default and Find cut pieces › Reverse turns it round.",
           "- **Twisted region:** counted on monolayer only, the lab's layouts are close to the largest overlap the pieces allow; "
           "UStack from a scrambled start puts the longest Hall bar first (user, 2026-12-10): at least the lab's probe arms (stack 6: 6 against 5, for slightly less twisted region after misalignment), and at equal arms the lab's twisted region or slightly more (the twist kept); layouts with a smaller misalignment margin and more arms are offered after them, labelled.",
           "- **hBN (by role, from the labelled photos):** the lab's bottom hBN reaches 4.0–7.9 µm past the twisted region "
           "all round, its top hBN 2.7–3.8 µm. The bottom hBN holds the window the board etch keeps and every graphene part "
           "over the metal bottom gate (user, 2026-12-09: the graphene never touches the gate), and wants rings round the "
           "twisted region (`autolayout_gr.HBN_ROOM_UM`, the near ones most): UStack's reaches the lab's except stack 5 "
           "(7.0 vs 7.9 µm — the graphene along the gate pulls it there). The lab's layouts are rated with a free drop on "
           "the gate (`level_gate=False`); UStack's own are turned whole so the gate is horizontal in Flake layout. The top hBN "
           "(user, 2026-12-09) need not encapsulate the graphene: it lies under the whole top gate and under its lead until the "
           "lead is out of the graphene (`gr_hallbar.tg_cover_region`, by the misalignment) and otherwise covers as much "
           "graphene as it can (the Hall bar most) — so its reach past the twisted region is not a target any more."]
    REPORT.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", REPORT.relative_to(ROOT))


if __name__ == "__main__":
    main()
