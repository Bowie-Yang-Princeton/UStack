"""LUT images of a graphene stack (user, 2026-12-09): the twisted region, not each layer.

In a finished graphene stack the layers cannot be told apart reliably in bright field, but the microscope's LUT image (a
contrast look-up table on one channel, taken at 50x or 100x) shows the graphene pieces as shades of one colour. The lab
takes it at the same place as the bright-field image of the same objective (the lab's MATTG images: the same frame at half
the resolution), so it is placed on the chip by that image's alignment (``same_field``); otherwise it is chained onto the
step's finest aligned image on edge maps (the LUT's colours have nothing in common with bright field).

The twisted region is then found by a click (``find_region``: a flood fill that follows the slow light fall-off but stops
at a step in shade — a layer edge; Shift-click in the window adds a piece, e.g. the other side of the bottom gate, whose
metal shifts every shade over it) or drawn by hand. On the lab's images the edges between graphene layers are faint (a few
grey levels); the fill often runs past them, so the window shows the image contrast-stretched (``stretched``) and the
region stays editable. ``stack_outline`` = everything on the chip that is not bare substrate (the LUT makes the substrate
black) — what the board etch must clear when the flakes are not located.

Everything here is Qt-free (numpy / OpenCV)."""

from __future__ import annotations

import cv2
import numpy as np

from .alignment import Similarity

LUT_OBJECTIVES = ("50x", "100x")
#: Program choices (not lab values).
WORK_PX = 1500             # working width (px) of the find / outline maps
SAME_FIELD_MIN = 0.35      # edge-map correlation above which the LUT is the bright-field image's own frame
FIND_STEP = 1.0            # default flood tolerance (grey levels between neighbours, on the smoothed main channel)
MIN_PIECE_UM2 = 4.0        # pieces of a found region smaller than this are dropped
JOIN_UM = 1.0              # pieces added to each other (Shift-click) are joined across gaps this narrow: the few pixels where
                           # the shade changes at the bottom gate's edges belong to neither side


def main_channel(img: np.ndarray) -> int:
    """The channel the LUT spreads its shades over (the widest range)."""
    return int(np.argmax([np.percentile(img[:, :, i], 99) - np.percentile(img[:, :, i], 1) for i in range(3)]))


def _work(img: np.ndarray) -> tuple[np.ndarray, float]:
    f = min(1.0, WORK_PX / img.shape[1])
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else img
    return small, f


def _smooth(ch: np.ndarray) -> np.ndarray:
    g = cv2.bilateralFilter(ch.astype(np.float32), 9, 10, 5)
    return cv2.GaussianBlur(g, (0, 0), 1.0)


def stretched(img: np.ndarray, low: float = 2.0, high: float = 99.7) -> np.ndarray:
    """The main channel stretched over the stack's grey levels (substrate excluded), as a grey BGR image: the faint graphene
    edges become visible."""
    ch = img[:, :, main_channel(img)].astype(np.float32)
    on = ch > max(20.0, float(np.percentile(ch, 30)))
    lo, hi = (np.percentile(ch[on], [low, high]) if on.any() else (0.0, 255.0))
    out = np.clip((ch - lo) / max(hi - lo, 1.0) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def _edges(img: np.ndarray, width: int = 600, grey: bool = False) -> np.ndarray:
    """Edge strength (z-scored) of a grey image (``grey``) or of a colour image's grey level, ``width`` px wide."""
    f = width / img.shape[1]
    g = img if grey else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g.astype(np.float32), (width, int(round(img.shape[0] * f))), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    m = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return (m - m.mean()) / (m.std() + 1e-6)


def same_field_score(lut: np.ndarray, ref: np.ndarray) -> float:
    """How well the LUT image's edges line up with ``ref``'s in the same frame (correlation of the edge maps): high when the
    LUT was taken at the same place as ``ref``. Different aspect ratios → 0."""
    if abs(lut.shape[0] / lut.shape[1] - ref.shape[0] / ref.shape[1]) > 0.01:
        return 0.0
    a = _edges(lut[:, :, main_channel(lut)], grey=True)
    b = _edges(ref)
    h = min(a.shape[0], b.shape[0])
    return float((a[:h] * b[:h]).mean())


def same_field(lut: np.ndarray, ref: np.ndarray, ref_sim: Similarity) -> Similarity:
    """The LUT placed by ``ref``'s alignment (the same frame, another resolution)."""
    k = ref.shape[1] / lut.shape[1]
    return Similarity(ref_sim.scale * k, ref_sim.angle_deg, ref_sim.tx, ref_sim.ty, ref_sim.mirror)


def place(lut: np.ndarray, um_per_px: float, refs: list[tuple[str, np.ndarray, Similarity]]) -> tuple[Similarity, str]:
    """Place the LUT on the chip from the step's aligned images ``refs`` [(objective, image, similarity)], finest first:
    the same frame as one of them when its edges agree (``SAME_FIELD_MIN``), else chained onto the finest on edge maps.
    Raises ValueError saying what to do."""
    if not refs:
        raise ValueError("No aligned image at this step: load the bright-field images (one of 5x / 10x / 20x, and the 50x or "
                         "100x taken with the LUT image) and Align to bond pads first — the LUT image takes its place from them.")
    best = max(((same_field_score(lut, img), o, img, sim) for o, img, sim in refs), key=lambda t: t[0])
    if best[0] >= SAME_FIELD_MIN:
        return same_field(lut, best[2], best[3]), f"the same frame as the {best[1]} image (edges agree {best[0]:.2f})"
    from . import registration
    o, img, sim = refs[0]
    feat = lambda a, grey: cv2.cvtColor(np.clip(_edges(a, a.shape[1], grey) * 40 + 128, 0, 255).astype(np.uint8),  # noqa: E731
                                        cv2.COLOR_GRAY2BGR)
    try:
        got = registration.align_to_image(feat(lut[:, :, main_channel(lut)], True), um_per_px, feat(img, False), sim,
                                          angle_range_deg=10.0, mirror=sim.mirror)
    except ValueError as exc:
        raise ValueError(f"The LUT image is not the frame of any aligned image here (best: {best[1]}, edges agree "
                         f"{best[0]:.2f} < {SAME_FIELD_MIN}) and chaining it onto the {o} image failed ({exc}). Load the "
                         "bright-field image taken at the same place with the same objective and align it.") from exc
    return got, f"chained onto the {o} image (match {got.score:.2f})" if hasattr(got, "score") else f"chained onto the {o} image"


def find_region(img: np.ndarray, seed_px: tuple[float, float], step: float = FIND_STEP,
                um_per_px: float | None = None) -> list[list[tuple[float, float]]]:
    """The region of the shade under ``seed_px`` (image px): a flood fill on the smoothed main channel that goes on while
    neighbouring pixels differ by at most ``step`` grey levels (slow light fall-off passes, a layer edge stops it), small
    gaps closed, holes (bubbles) filled. Polygons in image px (largest first)."""
    small, f = _work(img)
    g = _smooth(small[:, :, main_channel(small)])
    x, y = int(round(seed_px[0] * f)), int(round(seed_px[1] * f))
    if not (0 <= x < g.shape[1] and 0 <= y < g.shape[0]):
        return []
    mask = np.zeros((g.shape[0] + 2, g.shape[1] + 2), np.uint8)
    cv2.floodFill(g.copy(), mask, (x, y), 0, step, step, 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
    m = (mask[1:-1, 1:-1] > 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return _polys(m, f, um_per_px)


def stack_outline(img: np.ndarray, um_per_px: float | None = None) -> list[list[tuple[float, float]]]:
    """Every flake in the LUT image (image px): what is not black substrate and not metal (markers and gates read yellow /
    orange — red as strong as the main channel)."""
    small, f = _work(img)
    c = main_channel(small)
    ch = small[:, :, c].astype(np.float32)
    others = np.max(np.delete(small, c, axis=2).astype(np.float32), axis=2)
    t, _ = cv2.threshold(ch.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = ((ch > max(float(t) * 0.5, 12.0)) & (ch > 1.6 * others)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return _polys(m, f, um_per_px, min_um2=25.0)


def _polys(m: np.ndarray, f: float, um_per_px: float | None, min_um2: float = MIN_PIECE_UM2) -> list[list[tuple[float, float]]]:
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    px_um = (um_per_px / f) if um_per_px else None
    for cnt in sorted(cs, key=cv2.contourArea, reverse=True):
        if px_um is not None and cv2.contourArea(cnt) * px_um ** 2 < min_um2:
            continue
        cnt = cv2.approxPolyDP(cnt, 0.8, True)
        if len(cnt) >= 3:
            out.append([(float(p[0][0]) / f, float(p[0][1]) / f) for p in cnt])
    return out


def join(polys, gap_um: float = JOIN_UM) -> list[list[tuple[float, float]]]:
    """The union of ``polys`` (chip µm) with gaps up to ``gap_um`` closed (grown by half of it, then shrunk back)."""
    from . import geometry as geo
    reg = geo.regions([list(map(tuple, p)) for p in polys]).merged()
    if gap_um > 0:
        reg = geo.sized(geo.sized(reg, gap_um / 2), -gap_um / 2)
    return [[(float(x), float(y)) for x, y in p] for p in geo.to_polys(reg)]


def to_chip(sim: Similarity, polys) -> list[list[tuple[float, float]]]:
    return [[(float(x), float(y)) for x, y in sim.apply(np.asarray(p, float))] for p in polys]


def area_um2(polys) -> float:
    tot = 0.0
    for p in polys:
        a = np.asarray(p, float)
        tot += 0.5 * abs(np.dot(a[:, 0], np.roll(a[:, 1], 1)) - np.dot(a[:, 1], np.roll(a[:, 0], 1)))
    return tot

