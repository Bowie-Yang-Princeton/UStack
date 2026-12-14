"""Graphene layer counts in an optical image, and the cut pieces of one monolayer (user, 2026-12-09).

The lab's twisted graphene devices start from **one monolayer flake cut into pieces** (``Gr device training/Layer OM
Image/Stack k/… graphene 3 cut.png``): the pieces lie side by side, separated by thin straight cuts, and each becomes one
graphene layer of the stack. Folds (a bilayer strip), thicker graphite attached to the monolayer, tears and wrinkles are
not usable twisted region; the lab's own outlines (MATTG2.pptx) are the monolayer part of each piece (``docs/
graphene_layers_report.md``: the lab's outlines cover 94–100 % of the monolayer found here and 0–4 % of the thicker parts).

How (Qt-free numpy / OpenCV):

1. **Illumination.** The lab's images have a bright halo larger than the flakes, varying more across the field than a
   monolayer's contrast (~13 % in green). Sharp steps are layer edges and cuts; the light varies slowly. So the image is
   cut into regions at its sharp edges (gradient of log linear RGB > ``EDGE_GRAD``), and log(intensity) is fitted as a
   smooth polynomial (``POLY_DEG``) + one constant per region (the largest region = substrate, the reference). Contrast
   per channel = 1 − intensity / illumination.
2. **Monolayer level.** The main peak of the green contrast is a layer count N: the one for which peak / (model contrast of
   N layers × ``CAMERA_GAIN``) is nearest 1 (thin-film model of ``ustack.optics``; ``CAMERA_GAIN`` measured on the lab's
   three images: 1.42–1.48). Glare at the halo's centre lowers every contrast there by up to ~20 %, so the monolayer
   level is a smooth fit over the monolayer pixels (``LOCAL_DEG``), and each pixel's layer count is its contrast ÷ that
   level, split half-way between the model's levels (1, 1.90, 2.71, 3.44, … × the monolayer's contrast).
3. **Classes**: 0 substrate (and the cuts), 1–6 layers, ``THICK`` (7 or more: graphite), ``BETWEEN`` (−1: weaker than a
   monolayer — tears, wrinkles narrower than the light resolves, and the blurred edges).
4. **Pieces**: connected parts of ≥ 1 layer (the cuts separate them); edge pixels within ``ATTACH_UM`` join them. The
   pieces within ``CUT_GAP_UM`` of the largest are the cut flake, ordered along it. Each piece's **border** = its
   monolayer part (largest connected part, holes filled); its folds / thicker parts / tears are kept as parts inside the
   border (``inside``: the auto design leaves them out of the twisted region) or attached to it (shown, reported).

Every polygon is in the image's own pixels (x right, y down), so it follows the image wherever it is placed or turned.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import optics

WORK_UM = 0.17          # working resolution (µm per pixel): a 100x field at half the lab's 3729-px width
EDGE_GRAD = 0.012       # a sharp step: gradient of log intensity per working pixel (the halo changes ~0.003 / px)
MIN_REGION_PX = 60      # regions smaller than this are left out of the illumination fit
POLY_DEG = 6            # illumination: polynomial degree over the field
LOCAL_DEG = 2           # monolayer level: polynomial degree over the field (glare at the halo's centre)
CAMERA_GAIN = 1.45      # measured contrast ÷ the thin-film model's (the lab's camera; 1.42–1.48 on its three images)
GAIN_RANGE = (0.9, 2.2)  # a main peak whose gain is outside this for every N is not graphene
#: Graphene darkens green most: red / green and blue / green contrast of the main colour (the lab's monolayers: 0.54–0.77
#: and −0.09–0.22; the model 0.46 and 0.36). Outside: not graphene (a coloured hBN, residue).
RED_GREEN = (0.2, 1.2)
BLUE_GREEN = (-0.4, 0.7)
BETWEEN_LO = 0.25       # contrast ÷ monolayer: below = substrate …
MONO_LO = 0.70          # … between this and BETWEEN_LO: weaker than a monolayer (tear, wrinkle, edge)
BETWEEN = -1
THICK = 7               # 7 layers or more
ATTACH_UM = 1.0         # edge pixels this close to a piece belong to it
MIN_PART_UM2 = 1.0      # folds / thicker parts / tears smaller than this are ignored (edges)
PART_OPEN_UM = 0.35     # … and thinner than this (the blurred ring along every edge)
TEAR_OPEN_UM = 0.7      # tears / wrinkles: at least this wide (the blurred rim along a cut is ~0.5 µm)
MIN_PIECE_UM2 = 20.0    # smaller pieces are dust / stray flakes
CUT_GAP_UM = 8.0        # pieces of one cut flake lie this close to each other at most
SIMPLIFY_PX = 0.6       # polygon simplification (working pixels)

KIND_TEXT = {BETWEEN: "tear / wrinkle", 2: "bilayer (fold)", THICK: "7+ layers (graphite)"}


def kind_text(n: int) -> str:
    return KIND_TEXT.get(n, f"{n} layers")


# ---------------------------------------------------------------------- the layer map
@dataclass
class LayerMap:
    counts: np.ndarray          # int8 per working pixel: 0 substrate, 1–6, THICK, BETWEEN
    contrast: np.ndarray        # float32 (h, w, 3): 1 − intensity / illumination
    level: np.ndarray           # float32 (h, w): the monolayer's green contrast there
    f: float                    # working pixels per image pixel
    um_per_px: float            # of the working image
    c1: float                   # the monolayer's green contrast (median)
    main_layers: int            # layer count of the main colour
    gain: float                 # measured / model contrast
    model_rel: list             # the model's contrast of N layers ÷ one layer's (N = 1 …)

    def area(self, mask: np.ndarray) -> float:
        return float(mask.sum()) * self.um_per_px ** 2

    def polygon(self, mask: np.ndarray) -> list[tuple[float, float]]:
        """Outer border of the largest part of ``mask`` (image pixels)."""
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            return []
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, SIMPLIFY_PX, True)[:, 0].astype(float)
        return [(float(x + 0.5) / self.f, float(y + 0.5) / self.f) for x, y in c]

    def polygons(self, mask: np.ndarray, min_um2: float = 0.0) -> list[list[tuple[float, float]]]:
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out = []
        for c in cs:
            if cv2.contourArea(c) * self.um_per_px ** 2 < min_um2 or len(c) < 3:
                continue
            c = cv2.approxPolyDP(c, SIMPLIFY_PX, True)[:, 0].astype(float)
            if len(c) >= 3:
                out.append([(float(x + 0.5) / self.f, float(y + 0.5) / self.f) for x, y in c])
        return out

    def mask_of(self, polygon_px) -> np.ndarray:
        m = np.zeros(self.counts.shape, np.uint8)
        pts = np.round(np.asarray(polygon_px, float) * self.f - 0.5).astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
        return m.astype(bool)


def _poly_terms(x, y, deg):
    return np.stack([x ** i * y ** j for i in range(deg + 1) for j in range(deg + 1 - i)], -1)


def model_contrast(sio2_nm: float = 285.0, na: float = 0.0, n_max: int = 8) -> np.ndarray:
    """The thin-film model's green contrast (1 − flake / substrate) of 1 … ``n_max`` graphene layers."""
    _d, rat = optics.ratio_table("graphite", sio2_nm, na)
    return 1.0 - rat[:n_max, 1]


def layer_map(image: np.ndarray, um_per_px: float, sio2_nm: float = 285.0, na: float = 0.0) -> LayerMap:
    """Layer count of every pixel of a bright-field image of graphene on SiO2/Si (see the module docstring). Raises
    ValueError when no graphene is found."""
    if not um_per_px or um_per_px <= 0:
        raise ValueError("The image's scale (µm per pixel) is needed to count graphene layers")
    h0, w0 = image.shape[:2]
    f = min(1.0, um_per_px / WORK_UM)
    work = cv2.resize(image, (max(1, int(round(w0 * f))), max(1, int(round(h0 * f)))), interpolation=cv2.INTER_AREA) \
        if f < 1.0 else image.copy()
    f = work.shape[1] / w0
    upx = um_per_px / f
    h, w = work.shape[:2]
    sm = cv2.bilateralFilter(work, 7, 10, 5)
    L = np.log(np.maximum(optics.srgb_to_linear(sm[..., ::-1]), 1e-4)).astype(np.float32)
    # 1. regions bounded by sharp steps; illumination = smooth polynomial, one constant per region
    g = cv2.GaussianBlur(L, (0, 0), 1.2)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8
    edge = (np.sqrt((gx ** 2 + gy ** 2).sum(2)) > EDGE_GRAD).astype(np.uint8)
    edge = cv2.dilate(edge, np.ones((3, 3), np.uint8))
    free = cv2.erode(1 - edge, np.ones((5, 5), np.uint8))     # breaks narrow leaks through soft stretches of an edge
    n, lbl, st, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    big = [i for i in range(1, n) if st[i, 4] >= MIN_REGION_PX]
    if not big:
        raise ValueError("The image has no even area to measure the light on")
    ref = max(big, key=lambda i: st[i, 4])
    yy, xx = np.mgrid[0:h, 0:w]
    X, Y = (xx / w - 0.5) * 2, (yy / h - 0.5) * 2
    step = max(1, int(round(math.sqrt(h * w / 60000))))
    sel = np.zeros((h, w), bool)
    sel[::step, ::step] = True
    model = model_contrast(sio2_nm, na)
    rel = model / model[0]
    contrast = _fit_light(L, X, Y, np.where(np.isin(lbl, big), lbl, 0), sel, ref)
    cls, level, c1, N, gain = _classify(contrast, X, Y, model, rel)
    # 4. refit the light with one constant per layer class (interiors only), then classify again: a region that leaked
    #    into another through a soft stretch of its edge in step 1 is put right here
    lab2 = np.zeros((h, w), np.int32)
    for v in range(0, THICK + 1):
        m = cv2.erode((cls == v).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        lab2[m] = v + 1
    contrast = _fit_light(L, X, Y, lab2, sel, 1)
    cls, level, c1, N, gain = _classify(contrast, X, Y, model, rel)
    return LayerMap(cls, contrast, level, f, upx, float(c1), N, float(gain), [float(v) for v in rel])


def _fit_light(L, X, Y, labels: np.ndarray, sel: np.ndarray, ref: int) -> np.ndarray:
    """Contrast (1 − intensity / illumination, per channel) with log intensity = polynomial over the field + one constant
    per label (label 0: not used; ``ref``: the substrate, constant 0)."""
    use = sel & (labels > 0)
    labs = np.unique(labels[use])
    others = [int(v) for v in labs if v != ref]
    idx = np.full(int(labels.max()) + 1, -1, np.int64)
    idx[others] = np.arange(len(others))
    P = _poly_terms(X[use], Y[use], POLY_DEG)
    D = np.zeros((int(use.sum()), len(others)), np.float32)
    k = idx[labels[use]]
    D[np.nonzero(k >= 0)[0], k[k >= 0]] = 1.0
    coef = np.linalg.lstsq(np.hstack([P, D]), L[use], rcond=None)[0]
    illum = _poly_terms(X, Y, POLY_DEG) @ coef[:P.shape[1]]
    return (1.0 - np.exp(L - illum)).astype(np.float32)


def _classify(contrast, X, Y, model, rel):
    """(classes, monolayer level map, its median, the main colour's layer count, gain) — module docstring, steps 2–3."""
    h, w = contrast.shape[:2]
    gc = cv2.GaussianBlur(contrast[..., 1], (0, 0), 0.8)
    hist, edges = np.histogram(gc, bins=230, range=(0.04, 0.50))
    if hist.max() < 20:
        raise ValueError("no graphene found in the image (nothing darker than the oxide)")
    peak = float(edges[np.argmax(hist)] + (edges[1] - edges[0]) / 2)
    gains = peak / (model * CAMERA_GAIN)
    N = int(np.argmin(np.abs(np.log(gains)))) + 1
    gain = peak / model[N - 1]
    if not (GAIN_RANGE[0] <= gain <= GAIN_RANGE[1]):
        raise ValueError(f"the main colour of the image (green contrast {peak:.3f}) is not graphene on the oxide as the model "
                         "predicts it")
    c1 = peak / rel[N - 1]
    main = np.abs(gc - peak) < 0.3 * peak
    main = cv2.erode(main.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if main.sum() > 30:
        cm = np.median(contrast[main], axis=0)
        rg, bg = cm[0] / max(cm[1], 1e-6), cm[2] / max(cm[1], 1e-6)
        if not (RED_GREEN[0] <= rg <= RED_GREEN[1] and BLUE_GREEN[0] <= bg <= BLUE_GREEN[1]):
            raise ValueError(f"the main colour of the image is not graphene on the oxide (it darkens red {rg:.2f}× and blue "
                             f"{bg:.2f}× as much as green; graphene darkens green most)")
    pts = np.nonzero(main)
    if len(pts[0]) > 30:
        s = slice(None, None, max(1, len(pts[0]) // 20000))
        Pm = _poly_terms(X[pts][s], Y[pts][s], LOCAL_DEG)
        km = np.linalg.lstsq(Pm, gc[pts][s] / rel[N - 1], rcond=None)[0]
        level = np.clip(_poly_terms(X, Y, LOCAL_DEG) @ km, 0.5 * c1, 1.5 * c1).astype(np.float32)
    else:
        level = np.full((h, w), c1, np.float32)
    nrel = gc / level
    cls = np.zeros((h, w), np.int8)
    cls[nrel >= BETWEEN_LO] = BETWEEN
    cls[nrel >= MONO_LO] = 1
    for k in range(2, THICK):
        cls[nrel >= (rel[k - 2] + rel[k - 1]) / 2] = k
    cls[nrel >= (rel[THICK - 2] + rel[THICK - 1]) / 2] = THICK
    vals = np.array([BETWEEN, 0] + list(range(1, THICK + 1)), np.int8)
    votes = np.stack([cv2.blur((cls == v).astype(np.float32), (5, 5)) for v in vals], 0)
    return vals[votes.argmax(0)], level, float(c1), N, float(gain)


# ---------------------------------------------------------------------- pieces
@dataclass
class Piece:
    border: list                     # monolayer border (image px)
    area_um2: float                  # the monolayer inside the border
    total_um2: float                 # the whole piece (every layer count)
    parts: list = field(default_factory=list)    # [{"layers", "kind", "area_um2", "inside", "px"}]
    centre: tuple = (0.0, 0.0)       # image px

    def to_json(self) -> dict:
        return {"border": [[round(x, 2), round(y, 2)] for x, y in self.border], "area_um2": round(self.area_um2, 1),
                "total_um2": round(self.total_um2, 1), "parts": self.parts}

    def text(self) -> str:
        out = f"monolayer {self.area_um2:.0f} µm²"
        if self.parts:
            out += " · not monolayer: " + parts_text(self.parts)
        return out


def _parts(lm: LayerMap, piece: np.ndarray, border_fill: np.ndarray) -> list[dict]:
    out = []
    r = max(1, int(round(PART_OPEN_UM / lm.um_per_px / 2)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    rt = max(1, int(round(TEAR_OPEN_UM / lm.um_per_px / 2)))
    ker_t = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rt + 1, 2 * rt + 1))
    for v in [BETWEEN] + list(range(2, THICK + 1)):
        m = piece & (lm.counts == v)
        if not m.any():
            continue
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, ker_t if v == BETWEEN else ker)
        n, lbl, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            a = st[i, 4] * lm.um_per_px ** 2
            if a < MIN_PART_UM2:
                continue
            mi = lbl == i
            poly = lm.polygon(mi)
            if len(poly) < 3:
                continue
            inside = float((mi & border_fill).sum()) / max(1, int(mi.sum())) > 0.5
            out.append({"layers": int(v), "kind": kind_text(int(v)), "area_um2": round(float(a), 1), "inside": bool(inside),
                        "px": [[round(x, 2), round(y, 2)] for x, y in poly]})
    out.sort(key=lambda p: -p["area_um2"])
    return out


def find_pieces(lm: LayerMap, max_pieces: int | None = None) -> tuple[list[Piece], list[Piece]]:
    """(the cut flake's pieces ordered along it, the other graphene pieces in the image). Each piece's border is its
    monolayer part; folds / thicker parts / tears are its ``parts``."""
    cls = lm.counts
    gr = cv2.morphologyEx((cls >= 1).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, _st, _ = cv2.connectedComponentsWithStats(gr, connectivity=4)
    if n <= 1:
        return [], []
    dist, near = cv2.distanceTransformWithLabels((lbl == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(lbl > 0)
    lab_of = np.zeros(int(near.max()) + 1, np.int32)
    lab_of[near[ys, xs]] = lbl[ys, xs]
    lbl = np.where((cls == BETWEEN) & (dist < ATTACH_UM / lm.um_per_px), lab_of[near], lbl)
    notmono_any = (cls >= 2) | (cls == BETWEEN)
    pieces, masks = [], []
    for i in range(1, n):
        m = lbl == i
        mono = m & (cls == 1)
        if lm.area(mono) < MIN_PIECE_UM2:
            continue
        # border: the monolayer part (+ the thin edge ring), without the folds / thicker parts, holes filled
        ring = m & (cls == BETWEEN)
        r = max(1, int(round(PART_OPEN_UM / lm.um_per_px / 2)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        blobs = cv2.morphologyEx(ring.astype(np.uint8), cv2.MORPH_OPEN, ker).astype(bool)
        keep = mono | (ring & ~blobs)
        keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        nk, lk, sk, _ = cv2.connectedComponentsWithStats(keep, connectivity=4)
        if nk <= 1:
            continue
        main = lk == (1 + int(np.argmax(sk[1:, 4])))
        cs, _ = cv2.findContours(main.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        fill = np.zeros(cls.shape, np.uint8)
        cv2.drawContours(fill, cs, -1, 1, -1)
        fill = fill.astype(bool)
        border = lm.polygon(main)
        if len(border) < 3:
            continue
        parts = _parts(lm, m & notmono_any, fill)
        yy, xx = np.nonzero(main)
        pieces.append(Piece(border, lm.area(main & (cls == 1)), lm.area(m), parts,
                            (float(xx.mean()) / lm.f, float(yy.mean()) / lm.f)))
        masks.append(m)
    if not pieces:
        return [], []
    # the cut flake: the largest piece and those close to it (in a chain)
    order = sorted(range(len(pieces)), key=lambda k: -pieces[k].area_um2)
    group = [order[0]]
    gap = CUT_GAP_UM / lm.um_per_px
    grown = cv2.dilate(masks[order[0]].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                                                   (2 * int(gap) + 1, 2 * int(gap) + 1)))
    changed = True
    while changed:
        changed = False
        for k in order:
            if k in group or not (grown.astype(bool) & masks[k]).any():
                continue
            group.append(k)
            grown = np.maximum(grown, cv2.dilate(masks[k].astype(np.uint8), cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * int(gap) + 1, 2 * int(gap) + 1))))
            changed = True
    cut = [pieces[k] for k in group]
    if max_pieces:
        cut = sorted(cut, key=lambda p: -p.area_um2)[:max_pieces]
    rest = [pieces[k] for k in order if pieces[k] not in cut]
    return order_along(cut), rest


def order_along(pieces: list[Piece]) -> list[Piece]:
    """The pieces in order along the cut flake (its long axis through their centres)."""
    if len(pieces) < 2:
        return list(pieces)
    c = np.array([p.centre for p in pieces], float)
    d = c - c.mean(0)
    _u, _s, vt = np.linalg.svd(d, full_matrices=False)
    t = d @ vt[0]
    return [pieces[k] for k in np.argsort(t)]


def counts_in(lm: LayerMap, polygon_px) -> dict:
    """Area (µm²) of each layer count inside a polygon (image px): {"monolayer", "parts": {kind: µm²}, "total", "summary",
    "main_layers"}."""
    m = lm.mask_of(polygon_px)
    tot = lm.area(m & (lm.counts != 0))
    mono = lm.area(m & (lm.counts == 1))
    parts = {}
    for v in [2, 3, 4, 5, 6, THICK, BETWEEN]:
        a = lm.area(m & (lm.counts == v))
        if a >= MIN_PART_UM2:
            parts[kind_text(v)] = round(a, 1)
    main = 1 if mono >= max(parts.values(), default=0.0) else None
    if main is None:
        best = max(parts.items(), key=lambda kv: kv[1])[0]
        main = next((v for v in [2, 3, 4, 5, 6, THICK, BETWEEN] if kind_text(v) == best), None)
    text = f"monolayer {mono:.0f} µm² ({100 * mono / max(tot, 1e-9):.0f} %)"
    if parts:
        text += "; " + ", ".join(f"{k} {a:.0f} µm²" for k, a in parts.items())
    return {"monolayer": round(mono, 1), "parts": parts, "total": round(tot, 1), "summary": text, "main_layers": main}


# ---------------------------------------------------------------------- image px → design µm (canvas.image_transform)
def px_to_design(image: dict, pts) -> list[list[float]]:
    """Image pixels → the design frame through a layer's image record (as ``ui.canvas.image_transform``, without Qt)."""
    s = float(image.get("um_per_px") or 0.0)
    a = math.radians(float(image.get("angle_deg", 0.0)))
    c, sn = math.cos(a) * s, math.sin(a) * s
    mx = -1.0 if image.get("mirror") else 1.0
    tx, ty = float(image.get("x", 0.0)), float(image.get("y", 0.0))
    return [[c * mx * x + sn * y + tx, sn * mx * x - c * y + ty] for x, y in pts]


def parts_text(parts: list) -> str:
    """'bilayer (fold) 54 µm², 3 layers 4 µm²' — the parts of a piece by kind."""
    by: dict = {}
    for p in parts or []:
        by[p["kind"]] = by.get(p["kind"], 0.0) + float(p["area_um2"])
    return ", ".join(f"{k} {v:.0f} µm²" for k, v in by.items()) or "none"


def not_monolayer(layer) -> list[list[list[float]]]:
    """The parts of a graphene layer's border that are not monolayer (folds, thicker parts, tears inside it), in the
    design frame — from its image's trace (``trace["parts"]``, Trace flake › Find cut pieces)."""
    img = layer.image or {}
    parts = (img.get("trace") or {}).get("parts") or []
    if not parts or not img.get("um_per_px"):
        return []
    return [px_to_design(img, p["px"]) for p in parts if p.get("inside") and len(p.get("px") or []) >= 3]
