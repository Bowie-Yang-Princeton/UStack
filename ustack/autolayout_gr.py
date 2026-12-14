"""Flake layout › Auto design for graphene with metal gates and a 1D Hall bar (user, 2026-12-08; the stack learned from the
lab's MATTG batch 2: a metal bottom gate written on the chip first, the stack dropped on it, board etch, metal top gate,
Hall-bar etch, contacts — ``gr_hallbar``).

What is designed (turn + shift of each traced border, never a change of shape or size, never mirrored):

1. **Device layers** (any number of graphene layers; one layer = no twist) — placed so their overlap, *the twisted region*,
   is as large as possible (the user's aim: "just maximise the twisted region"). The twist is kept: each device layer lies
   as in its picture turned by its twist (Stack tab), so only its shift is chosen; with "Keep the twist angle" off they
   are turned too. What is maximised is the region that survives the lab's stacking misalignment
   (``stack.alignment_shift_um``): every device layer shrunk by it, then overlapped — a layer can land that far from its
   planned place. Search (any number of layers): an FFT overlap correlation of each layer against the overlap of the
   others on a ``RES_UM`` raster; the best ``SEEDS`` distinct shifts of the second layer against the first start a greedy
   placement of the rest, then coordinate ascent (each layer re-placed against the overlap of all the others) until
   nothing moves; the final area is exact (KLayout).
2. **Where the stack is dropped on the bottom gate** (one turn + shift of the whole stack relative to the gate, which is on
   the chip before the stack): the Hall bar is fitted on the twisted region over the gate — the arms cross the gate, so
   the gate must run along the region's longest stretch that is as tall as the gate plus the arms' contacted ends on both
   sides (``ebl.device_etch_beyond_bg_um`` + ``ebl.contact_overlap_um`` + ``gr.twisted_margin_um``). Estimate: the region
   turned in ``POSE_STEP_DEG`` steps (refined at ``POSE_FINE_DEG``), eroded across by that height per gate width, the
   longest run along the gate; the best few poses are fitted exactly by Stage 2's own fit (``gr_hallbar.fit_hall_bar`` +
   ``plan_top_gate``). When a flake is already on the chip the pose is the one Stage 2 has (not searched).
3. **hBN and the other insulating flakes** — the top hBN first (user, 2026-12-09): it need not encapsulate the graphene
   (what lies outside the kept window is etched away) but must lie under the whole metal top gate and under its lead until
   the lead is out of the graphene (``gr_hallbar.tg_cover_region``) — the one place where no graphene sticks out from it,
   so the top gate is wired out without touching graphene — by the misalignment, and covers as much graphene as it can
   (the Hall bar most, then the twisted region); the lead leaves by the shorter end, else the other. The bottom hBN (and
   any insulator below the graphene) holds the window the board etch keeps (the Hall-bar square and the strip under the
   top-gate lead, ``gr_hallbar.kept_region``) and every graphene part over the metal bottom gate (the graphene never
   touches it) by the misalignment, and wants room round the twisted region. The two metal gates are parallel strips, the
   top one over the bottom one (the Hall bar's frame is the bottom gate's; checked); the top-gate lead leaves the gate
   steeply and turns away from it (``gr_hallbar.plan_top_gate``).
4. **The bottom gate horizontal in Flake layout**: every flake free → the whole layout turned so it is (``_level``); a
   flake fixed by hand → only drops that leave it so (what a free drop would give is said).

The layouts are ranked by the twisted region (after misalignment), then the probe arms, then the top gate's width. Every
lab value is read from config/ and asked when missing (``required_values``); the constants below are program choices."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import autolayout as al
from . import ebl_flow as ef
from . import ebl_steps
from . import geometry as geo
from . import gr_hallbar as gh
from . import graphene_layers as gl
from .cancel import poll, set_check
from .config import LabConfig, MissingItem, MissingValues
from .model import DeviceSpec

Poly = list[tuple[float, float]]

RES_UM = 0.25          # raster of the overlap search (µm per pixel)
SEEDS = 6              # distinct starts of the overlap search (the second layer against the first)
ASCENT_ROUNDS = 8      # coordinate-ascent rounds at most
SEED_APART_UM = 2.0    # seeds at least this far apart
POSE_STEP_DEG = 5.0    # drop turns tried by the Hall-bar estimate …
POSE_FINE_DEG = 1.0    # … refined in these steps (± one coarse step)
POSES_EXACT = 6        # poses fitted exactly per device placement
STATES_KEPT = 3        # device placements carried to the later stages (5 with a thorough search)
DISTINCT_UM = 1.0      # device placements differ by this shift of some layer
HB_KEEP = 9             # longest-Hall-bar placements tried per margin, one per direction …
HB_APART_DEG = 20.0     # … at least this far from the others (the longest can fail on the top hBN: the lead's way out)
LONGER_MARGINS = (0.75, 0.5, 0.25, 0.0)   # fractions of the lab's misalignment margin tried for a longer Hall bar (offered,
                                          # labelled, beside the layouts with the full margin; user, 2026-12-10)
#: The hBN reach as far round the twisted region as they can, all round: rings this far past it (µm) are wanted with these
#: weights (each ring's area counts, the near ones most, so a thin side is not traded for reach elsewhere). The lab's
#: layouts (MATTG2.pptx with the labelled photos, 2026-12-09): the bottom hBN reaches 4.0–7.9 µm past the twisted region
#: all round, the top hBN 2.7–3.8 µm (docs/mattg_layout_report.md).
HBN_ROOM_UM = ((1.0, 3.0), (2.0, 2.0), (3.0, 1.5), (4.0, 1.0), (6.0, 1.0), (8.0, 1.0))
HBN_GRAPHENE_WANT = 0.5  # covering the graphene pieces elsewhere (etched away outside the kept window anyway) counts less
#: The top hBN (user, 2026-12-09) need not encapsulate the graphene — what lies outside the kept window is etched away — but
#: covers as much of it as it can: weights of the graphene it covers (each µm² counts once per set it lies in: the Hall bar
#: is also twisted region and graphene, so it counts 1 + 1 + 2).
TBN_GRAPHENE_WANT = 1.0
TBN_TWISTED_WANT = 1.0
TBN_HALLBAR_WANT = 2.0


# ====================================================================== which stacks, roles, values
def applies(spec: DeviceSpec, config: LabConfig) -> bool:
    """The graphene metal-gate workflow (a metal top gate written before the Hall-bar etch) with a metal bottom gate."""
    steps = ebl_steps.steps_of(spec, config)
    return ebl_steps.gr_workflow(steps) and any(l.function == "bottom_gate" and ebl_steps.is_metal(l, config)
                                                for l in spec.layers)


@dataclass
class GrRoles:
    devices: list            # device layers (bottom → top): their overlap is the twisted region
    insulators: list         # hBN and other insulating flakes: hold the kept window (below the device) …
    flakes: list             # every flake (bottom → top)
    bg: object               # the metal bottom gate layer
    tg: object | None        # the metal top gate layer
    config: LabConfig = None
    top: set = field(default_factory=set)       # … above it: cover the top gate and its lead's exit, else the most graphene
    under_tg: set = field(default_factory=set)  # those of ``top`` between the device and the top gate (the gate dielectric)


def roles(spec: DeviceSpec, config: LabConfig) -> GrRoles:
    devices = [spec.layer(u) for u in ef.device_layer_uids(spec)]
    if not devices:
        raise ValueError("The stack has no device layer (the graphene layers whose overlap is the twisted region).")
    flakes = [l for l in spec.layers if al._is_flake(config, l)]
    dev_ids = {d.uid for d in devices}
    conducting = [l for l in flakes if l.uid not in dev_ids and al._conducting(config, l)]
    if conducting:
        raise ValueError("Auto design for graphene with metal gates places the graphene device layers and insulating flakes "
                         "(hBN); " + ", ".join(l.label for l in conducting) + " conducts — a graphite gate or contact is not "
                         "handled in this workflow (both gates are metal). Place it by hand, or use metal for it.")
    bg = next(l for l in spec.layers if l.function == "bottom_gate" and ebl_steps.is_metal(l, config))
    tg = next((l for l in spec.layers if l.function == "top_gate" and ebl_steps.is_metal(l, config)), None)
    insulators = [l for l in flakes if l.uid not in dev_ids]
    idx = {l.uid: i for i, l in enumerate(spec.layers)}
    top_dev = max(idx[d.uid] for d in devices)
    tg_at = idx[tg.uid] if tg is not None else len(spec.layers)
    top = {l.uid for l in insulators if idx[l.uid] > top_dev}
    under_tg = {u for u in top if idx[u] < tg_at}
    return GrRoles(devices, insulators, flakes, bg, tg, config, top, under_tg)


def top_hbn_uids(spec: DeviceSpec, config: LabConfig) -> list[str]:
    """The insulating flakes between the graphene and the metal top gate (Stage 2's Check: the gate lies on them)."""
    try:
        r = roles(spec, config)
    except (ValueError, StopIteration):
        return []
    return [l.uid for l in r.insulators if l.uid in r.under_tg]


def required_values(spec: DeviceSpec, config: LabConfig) -> list[MissingItem]:
    """Every lab value the design needs and config/ does not have (asked all at once)."""
    roles(spec, config)
    items = []
    rule = config.rules.get("stack.alignment_shift_um")
    if rule is not None and rule.is_missing:
        items.append(config.missing_item("stack.alignment_shift_um"))
    try:
        gh.GrParams.from_config(config, ("twisted_margin", "tg_exit_clearance"))
    except MissingValues as exc:
        items += [i for i in exc.items if i.key not in {j.key for j in items}]
    return items


# ====================================================================== 1. the device layers: the largest overlap
@dataclass
class _Layer:
    uid: str
    src: Poly                # traced border (turned by its twist)
    movable: bool
    masks: dict = field(default_factory=dict)       # angle → (mask, fx0, fy0) of the shrunk, turned border
    holes: list = field(default_factory=list)       # parts of the border that are not monolayer (folds, thicker graphite)

    def usable(self, angle: float, erode: float, shift=(0.0, 0.0)) -> list[Poly]:
        """The border without its holes, turned by ``angle`` about the border's centroid, moved, shrunk by ``erode``."""
        c = geo.centroid(self.src)
        B = al._moved(al._turn(self.src, angle, c), *shift)
        if not self.holes:
            return al._grown([B], -erode) if erode > 1e-9 else [B]
        reg = geo.region(B) - geo.regions([al._moved(al._turn(h, angle, c), *shift) for h in self.holes]).merged()
        return al._polys(geo.sized(reg.merged(), -erode) if erode > 1e-9 else reg.merged())

    def mask(self, angle: float, erode: float):
        if angle not in self.masks:
            Bs = self.usable(angle, erode)
            if not Bs:
                self.masks[angle] = None
            else:
                bb = al._bbox(Bs)
                h = int(math.ceil((bb[3] - bb[1]) / RES_UM)) + 3
                w = int(math.ceil((bb[2] - bb[0]) / RES_UM)) + 3
                fx0, fy0 = bb[0] - RES_UM, bb[1] - RES_UM
                self.masks[angle] = (al._mask(Bs, fx0, fy0, RES_UM, (h, w)).astype(np.float32), fx0, fy0)
        return self.masks[angle]


def _corr(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Overlap (pixels) of B with its top-left corner at (i, j) of A, for every (i, j) where B lies wholly inside A's frame."""
    H, W = A.shape
    h, w = B.shape
    return cv2.filter2D(A, cv2.CV_32F, B, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)[:H - h + 1, :W - w + 1]


def overlap_search(polys: list[Poly], movable: list[bool], erode: float, turns: bool = False, seeds: int = SEEDS,
                   check=None, holes: list | None = None, must: list[Poly] | None = None,
                   start: list[tuple[float, float]] | None = None) -> list[dict]:
    """Shifts (and, with ``turns``, turns) of the movable polygons that maximise the area of the overlap of all of them,
    each shrunk by ``erode`` first; the fixed ones stay. Any number of polygons. ``holes[k]``: parts of polygon k left out
    (not monolayer: folds, thicker graphite; they move with it). Returns distinct placements, best first:
    [{"area" (exact µm²), "poses": [(angle, dx, dy) about each polygon's centroid], "placed": [Poly], "usable": [[Poly]]
    (each placed polygon without its holes)}].``must``: only placements where every layer (shrunk) holds this area (e.g. the Hall-bar strip of
    :func:`hallbar_search`); ``start``: the (dx, dy) of each polygon to start the ascent from (no seeding)."""
    n = len(polys)
    holes = holes or [[] for _ in polys]
    layers = [_Layer(str(k), [tuple(map(float, q)) for q in p], bool(m),
                     holes=[[tuple(map(float, q)) for q in h] for h in (holes[k] or []) if len(h) >= 3])
              for k, (p, m) in enumerate(zip(polys, movable))]
    if n == 0:
        return []
    angles_all = list(np.arange(0.0, 360.0, 10.0)) if turns else [0.0]
    for L in layers:
        if L.mask(0.0, erode) is None:
            return []
    # common raster frame: everything fixed + room for any movable layer round them
    fixed = [L for L in layers if not L.movable] or [layers[0]]
    ref_box = al._union_box(*[al._bbox([L.src]) for L in fixed])
    reach = max(max(L.mask(0.0, erode)[0].shape) for L in layers) * RES_UM + 2.0
    if turns:
        reach = max(reach, max(2 * max(math.dist(geo.centroid(L.src), q) for q in L.src) for L in layers) + 2.0)
    X0, Y0 = ref_box[0] - reach, ref_box[1] - reach
    Wf = int(math.ceil((ref_box[2] + reach - X0) / RES_UM)) + 1
    Hf = int(math.ceil((ref_box[3] + reach - Y0) / RES_UM)) + 1

    def placed_mask(L, pos):
        """Full-frame mask of layer L at pos = (angle, i, j) (top-left of its mask at row i, column j)."""
        a, i, j = pos
        m, _fx, _fy = L.mask(a, erode)
        F = np.zeros((Hf, Wf), np.float32)
        h, w = m.shape
        i0, j0 = max(i, 0), max(j, 0)
        i1, j1 = min(i + h, Hf), min(j + w, Wf)
        if i1 > i0 and j1 > j0:
            F[i0:i1, j0:j1] = m[i0 - i:i1 - i, j0 - j:j1 - j]
        return F

    def at_rest(L):
        m, fx0, fy0 = L.mask(0.0, erode)
        return (0.0, int(round((fy0 - Y0) / RES_UM)), int(round((fx0 - X0) / RES_UM)))

    def best_for(L, others: np.ndarray, angles, top: int = 1):
        """Best positions of L against the overlap ``others`` (full-frame float mask): [(px area, (a, i, j))]."""
        got = []
        for a in angles:
            mk = L.mask(a, erode)
            if mk is None:
                continue
            ov = _corr(others, mk[0])
            if must_full is not None:                    # only where the layer holds the required area
                ov = np.where(_corr(must_full, mk[0]) >= must_px - 0.5, ov, -1.0)
            if top == 1:
                k = int(np.argmax(ov))
                i, j = divmod(k, ov.shape[1])
                got.append((float(ov[i, j]), (a, i, j)))
            else:
                flat = ov.ravel()
                idx = np.argpartition(-flat, min(top * 40, flat.size - 1))[:top * 40]
                idx = idx[np.argsort(-flat[idx])]
                sep = SEED_APART_UM / RES_UM
                picked = []
                for k in idx:
                    i, j = divmod(int(k), ov.shape[1])
                    if all(abs(i - q[1][1]) + abs(j - q[1][2]) > sep for q in picked):
                        picked.append((float(flat[k]), (a, i, j)))
                    if len(picked) >= top:
                        break
                got += picked
        got.sort(key=lambda t: -t[0])
        return got[:top]

    pos = {k: at_rest(L) for k, L in enumerate(layers)}
    fixed_idx = [k for k, L in enumerate(layers) if not L.movable]
    mov_idx = [k for k, L in enumerate(layers) if L.movable]
    if not fixed_idx and mov_idx:                       # nothing fixed: the first device layer is the reference
        fixed_idx, mov_idx = [mov_idx[0]], mov_idx[1:]
    base = np.ones((Hf, Wf), np.float32)
    for k in fixed_idx:
        base *= placed_mask(layers[k], pos[k])
    must_full, must_px = None, 0.0
    if must:
        must_full = al._mask(must, X0, Y0, RES_UM, (Hf, Wf)).astype(np.float32)
        must_px = float(must_full.sum())
    if start is not None:                                # from a given placement (shift only)
        for k, L in enumerate(layers):
            m_, fx0, fy0 = L.mask(0.0, erode)
            pos[k] = (0.0, int(round((fy0 + start[k][1] - Y0) / RES_UM)), int(round((fx0 + start[k][0] - X0) / RES_UM)))
        base = np.ones((Hf, Wf), np.float32)
        for k in fixed_idx:
            base *= placed_mask(layers[k], pos[k])
        starts = [dict(pos)]
    elif not mov_idx:
        starts = [dict(pos)]
    else:
        first = mov_idx[0]
        starts = []
        for _s, p0 in best_for(layers[first], base, angles_all, top=seeds):
            st = dict(pos)
            st[first] = p0
            starts.append(st)
        if check:
            check()
    results = []
    for st in starts:
        cur = dict(st)
        for k in (mov_idx[1:] if start is None else []):  # greedy: each next layer on the overlap so far
            poll()
            acc = base.copy()
            for q in mov_idx:
                if q == k:
                    break
                acc *= placed_mask(layers[q], cur[q])
            got = best_for(layers[k], acc, angles_all)
            if got:
                cur[k] = got[0][1]
        for _round in range(ASCENT_ROUNDS):              # coordinate ascent: each layer against all the others
            poll()
            moved = False
            for k in mov_idx:
                acc = base.copy()
                for q in mov_idx:
                    if q != k:
                        acc *= placed_mask(layers[q], cur[q])
                a0 = cur[k][0]
                angs = [a0] if not turns else [a0 + d for d in (-2.0, -1.0, 0.0, 1.0, 2.0)]
                got = best_for(layers[k], acc, angs)
                if got:
                    now = float((acc * placed_mask(layers[k], cur[k])).sum())
                    if got[0][0] > now + 0.5 and got[0][1] != cur[k]:
                        cur[k] = got[0][1]
                        moved = True
            if check:
                check()
            if not moved:
                break
        acc = base.copy()
        for q in mov_idx:
            acc *= placed_mask(layers[q], cur[q])
        area = float(acc.sum()) * RES_UM * RES_UM
        poses, placed, usable = [], [], []
        for k, L in enumerate(layers):
            a, i, j = cur[k]
            _m, fx0, fy0 = L.mask(a, erode)
            dx, dy = X0 + j * RES_UM - fx0, Y0 + i * RES_UM - fy0
            if not L.movable and k in fixed_idx and a == 0.0 and (i, j) == pos[k][1:]:
                dx = dy = 0.0                            # exactly where it is (no raster rounding)
            c = geo.centroid(L.src)
            poses.append((math.remainder(a, 360.0), dx, dy))
            placed.append(al._moved(al._turn(L.src, a, c), dx, dy))
            usable.append(L.usable(a, 0.0, (dx, dy)))
        exact = _area(_overlap_sets(usable, erode))     # the raster ranks; the area said is exact
        results.append({"area": exact if exact > 0 else area, "poses": poses, "placed": placed, "usable": usable})
    results.sort(key=lambda r: -r["area"])
    uniq = []
    for r_ in results:
        if all(any(math.dist(geo.centroid(a), geo.centroid(b)) > DISTINCT_UM for a, b in zip(r_["placed"], u["placed"]))
               for u in uniq):
            uniq.append(r_)
    return uniq


def _longest_strip(polys: list[Poly], angle: float, height: float):
    """The longest strip ``height`` µm high lying inside ``polys`` with its long side along ``angle`` (deg, Flake-layout
    frame): (length µm, its middle point in the Flake-layout frame) or None."""
    if not polys:
        return None
    T = [al._turn(p, -angle, (0.0, 0.0)) for p in polys]
    bb = al._bbox(T)
    x0, y0 = bb[0] - RES_UM, bb[1] - RES_UM
    W = int(math.ceil((bb[2] - x0) / RES_UM)) + 2
    H = int(math.ceil((bb[3] - y0) / RES_UM)) + 2
    kh = int(math.ceil(height / RES_UM)) + 1
    if kh > H:
        return None
    M = al._mask(T, x0, y0, RES_UM, (H, W))
    E = cv2.erode(M, np.ones((kh, 1), np.uint8), anchor=(0, kh // 2), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    ra = al._runs_arrays(E)
    if ra is None:
        return None
    lengths, rows, starts = ra
    k = int(np.argmax(lengths))
    mid = (x0 + (starts[k] + lengths[k] / 2) * RES_UM, y0 + (rows[k] + 0.5) * RES_UM)
    return float(lengths[k]) * RES_UM, al._turn([mid], angle, (0.0, 0.0))[0]


def hallbar_search(polys: list[Poly], movable: list[bool], erode: float, height: float, angles,
                   holes: list | None = None, keep: int = 2) -> list[dict]:
    """Placements of the device layers for the LONGEST Hall bar (user, 2026-12-10: the overlap with the largest area can
    lie with its short side along the bottom gate): the Hall bar needs a strip ``height`` µm across (the gate + the arm
    ends beyond it) in the twisted region; for each direction in ``angles`` (Flake layout, where the gate would run) each
    movable layer's longest such strip (shrunk by ``erode``, without its holes) is found, and the layers are shifted so the
    strips' middles coincide — the common strip is as long as the shortest. The fixed layers (or, with none, the first) are
    the reference. Same records as :func:`overlap_search`, plus "strip" (µm) and "angle"; best ``keep`` directions."""
    n = len(polys)
    if n == 0:
        return []
    holes = holes or [[] for _ in polys]
    layers = [_Layer(str(k), [tuple(map(float, q)) for q in p], bool(m),
                     holes=[[tuple(map(float, q)) for q in h] for h in (holes[k] or []) if len(h) >= 3])
              for k, (p, m) in enumerate(zip(polys, movable))]
    use = [L.usable(0.0, erode) for L in layers]
    fixed_idx = [k for k, L in enumerate(layers) if not L.movable] or [0]
    ref = use[fixed_idx[0]]
    for k in fixed_idx[1:]:
        ref = _overlap_sets([ref, use[k]])
    mov_idx = [k for k in range(n) if k not in fixed_idx]
    found = []
    for a in angles:
        poll()
        r0 = _longest_strip(ref, a, height)
        if r0 is None:
            continue
        L, mids = r0[0], {k: None for k in mov_idx}
        for k in mov_idx:
            rk = _longest_strip(use[k], a, height)
            if rk is None:
                L = 0.0
                break
            L = min(L, rk[0])
            mids[k] = rk[1]
        if L > 0:
            found.append((L, float(a), r0[1], mids))
    found.sort(key=lambda t: -t[0])
    out = []
    for L, a, m0, mids in found:
        if any(abs(math.remainder(a - o["angle"], 180.0)) < HB_APART_DEG for o in out):
            continue
        poses, placed, usable = [], [], []
        for k, Ly in enumerate(layers):
            dx, dy = (m0[0] - mids[k][0], m0[1] - mids[k][1]) if k in mids else (0.0, 0.0)
            poses.append((0.0, dx, dy))
            placed.append(al._moved(Ly.src, dx, dy))
            usable.append(Ly.usable(0.0, 0.0, (dx, dy)))
        xc, yc = al._turn([m0], -a, (0.0, 0.0))[0]
        hl, hh = max(L / 2 - 2 * RES_UM, 0.1), max(height / 2 - 2 * RES_UM, 0.1)
        rect = al._turn([(xc - hl, yc - hh), (xc + hl, yc - hh), (xc + hl, yc + hh), (xc - hl, yc + hh)], a, (0.0, 0.0))
        out.append({"area": _area(_overlap_sets(usable, erode)), "poses": poses, "placed": placed, "usable": usable,
                    "strip": L, "angle": a, "rect": [tuple(map(float, q)) for q in rect]})
        if len(out) >= keep:
            break
    return out


def _overlap(polys: list[Poly], erode: float = 0.0) -> list[Poly]:
    reg = None
    for p in polys:
        g = geo.region(p)
        if erode > 1e-9:
            g = geo.sized(g, -erode)
        reg = g if reg is None else reg & g
    return al._polys(reg.merged()) if reg is not None else []


def _overlap_sets(sets: list[list[Poly]], erode: float = 0.0) -> list[Poly]:
    """Overlap of several layers, each given as polygons (a border without its holes), each shrunk by ``erode``."""
    reg = None
    for polys in sets:
        g = geo.regions(polys).merged() if polys else geo.regions([]).merged()
        if erode > 1e-9:
            g = geo.sized(g, -erode)
        reg = g if reg is None else reg & g
    return al._polys(reg.merged()) if reg is not None else []


def _area(polys: list[Poly]) -> float:
    return geo.area(geo.regions(polys).merged()) if polys else 0.0


# ====================================================================== 2. the stack on the bottom gate
def _gate_segments(bg_loc_polys: list[Poly], e: float) -> list[dict]:
    """The gate in its local frame (u along it) cut into stretches of one width: [{u0, u1, lo, hi, height}] with
    ``height`` = the gate's width + 2·``e`` (what the twisted region must span across it)."""
    bb = al._bbox(bg_loc_polys)
    res = RES_UM
    W = int(math.ceil((bb[2] - bb[0]) / res)) + 2
    H = int(math.ceil((bb[3] - bb[1]) / res)) + 2
    M = al._mask(bg_loc_polys, bb[0] - res, bb[1] - res, res, (H, W))
    segs = []
    cur = None
    for c in range(W):
        rows = np.nonzero(M[:, c])[0]
        key = (int(rows.min()), int(rows.max())) if rows.size else None
        if cur is not None and key is not None and abs(key[0] - cur["k"][0]) <= 1 and abs(key[1] - cur["k"][1]) <= 1:
            cur["c1"] = c
            continue
        if cur is not None:
            segs.append(cur)
        cur = {"k": key, "c0": c, "c1": c} if key is not None else None
    if cur is not None:
        segs.append(cur)
    out = []
    for s in segs:
        u0, u1 = bb[0] - res + (s["c0"] + 0.5) * res, bb[0] - res + (s["c1"] + 0.5) * res
        if u1 - u0 < 2.0:
            continue
        lo = bb[1] - res + s["k"][0] * res
        hi = bb[1] - res + (s["k"][1] + 1) * res
        out.append({"u0": u0, "u1": u1, "lo": lo, "hi": hi, "height": hi - lo + 2 * e})
    return out


def _pose_estimates(tw: list[Poly], segs: list[dict], angles) -> list[tuple]:
    """For each turn of the twisted region ``tw`` (Flake-layout frame) and gate stretch: the longest stretch along the gate
    the region spans across it → [(length µm, angle, seg index, point of ``tw``-turned that lands on the stretch's
    middle line, run middle)]."""
    c = geo.centroid([q for p in tw for q in p])
    out = []
    for a in angles:
        T = [al._turn(p, a, c) for p in tw]
        bb = al._bbox(T)
        x0, y0 = bb[0] - RES_UM, bb[1] - RES_UM
        W = int(math.ceil((bb[2] - x0) / RES_UM)) + 2
        H = int(math.ceil((bb[3] - y0) / RES_UM)) + 2
        M = al._mask(T, x0, y0, RES_UM, (H, W))
        for si, s in enumerate(segs):
            kh = int(math.ceil(s["height"] / RES_UM)) + 1
            if kh > H:
                continue
            E = cv2.erode(M, np.ones((kh, 1), np.uint8), anchor=(0, kh // 2), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            ra = al._runs_arrays(E)
            if ra is None:
                continue
            lengths, rows, starts = ra
            k = int(np.argmax(lengths))
            L = min(float(lengths[k]) * RES_UM, s["u1"] - s["u0"])
            mid = (x0 + (starts[k] + lengths[k] / 2) * RES_UM, y0 + (rows[k] + 0.5) * RES_UM)
            out.append((L, float(a), si, mid, c))
    out.sort(key=lambda t: -t[0])
    return out


def _frame_of(a: float, c, mid, seg: dict, gate_angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Flake layout → chip: the twisted region turned by ``a`` about ``c``, its point ``mid`` on the stretch's middle line
    at the stretch's middle (gate frame at the chip origin turned by ``gate_angle``)."""
    fr = gh.Frame(0.0, 0.0, gate_angle)
    target = ((seg["u0"] + seg["u1"]) / 2, (seg["lo"] + seg["hi"]) / 2)

    def f(p):
        q = al._turn([p], a, c)[0]
        loc = (q[0] - mid[0] + target[0], q[1] - mid[1] + target[1])
        return np.array(fr.to_chip([loc])[0])
    o = f((0.0, 0.0))
    m = np.column_stack([f((1.0, 0.0)) - o, f((0.0, 1.0)) - o])
    return m, o


def _to_chip(frame, poly) -> Poly:
    m, t = frame
    return [(float(x), float(y)) for x, y in np.asarray(poly, float) @ m.T + t]


def _fit(tw_chip, graphene_chip, bg, gp, cap):
    """Stage 2's fit on the stack as placed: (GrLayout, None) or (None, reason)."""
    try:
        lay = gh.fit_hall_bar(tw_chip, bg, gp, None, cap)
        gh.plan_top_gate(lay, graphene_chip + tw_chip, gp, bg)
        return lay, None
    except ValueError as exc:
        return None, str(exc)


def _fit_key(lay) -> tuple:
    a, b = lay.tg_band
    return (len(lay.probes), (b - a) >= lay.params.get("tg_width_target", 0.0) - 1e-6 if lay.params else True, b - a)


# ====================================================================== candidates
@dataclass
class GrCandidate(al.Candidate):
    """A layout of the graphene metal-gate stack. ``pairs`` = probe arms; ``fingers`` = the arms and ``comb`` = the top
    gate (Flake-layout frame) for the window's preview; ``metal`` = every planned metal / etch part (Flake-layout frame)."""
    kind: str = "gr"
    twisted_area: float = 0.0       # overlap of the device layers as placed (µm²)
    robust_area: float = 0.0        # … that survives the misalignment (µm²)
    tg_width: float = 0.0
    shift_used: float = 0.0
    metal: dict = field(default_factory=dict)       # bottom_gate, top_gate, arms, kept, contacts → [Poly]
    chip_frame: list | None = None                  # Flake layout → chip: [[m00, m01], [m10, m11], [tx, ty]]
    layout: dict | None = None                      # the Hall-bar plan (GrLayout.to_json, chip frame)
    full_shift: float = 0.0                         # the lab's misalignment margin (stack.alignment_shift_um) at design time

    def to_json(self) -> dict:
        d = super().to_json()
        P = lambda poly: [[float(x), float(y)] for x, y in poly]     # noqa: E731
        d.update({"kind": "gr", "twisted_area": self.twisted_area, "robust_area": self.robust_area, "tg_width": self.tg_width,
                  "shift_used": self.shift_used, "metal": {k: [P(q) for q in v] for k, v in self.metal.items()},
                  "chip_frame": self.chip_frame, "layout": self.layout, "full_shift": self.full_shift})
        return d

    @classmethod
    def from_json(cls, d: dict) -> "GrCandidate":
        base = al.Candidate.from_json(d)
        T = lambda poly: [tuple(q) for q in poly]                      # noqa: E731
        return cls(base.outlines, base.poses, base.pairs, base.errors, base.blocked, base.notes, base.score, base.fingers,
                   base.comb, base.zones, base.gate_angle, base.axis, base.array, base.reach, "gr",
                   float(d.get("twisted_area", 0.0)), float(d.get("robust_area", 0.0)), float(d.get("tg_width", 0.0)),
                   float(d.get("shift_used", 0.0)), {k: [T(q) for q in v] for k, v in (d.get("metal") or {}).items()},
                   d.get("chip_frame"), d.get("layout"), float(d.get("full_shift", d.get("shift_used", 0.0))))

    def summary(self) -> str:
        bits = [f"twisted region {self.twisted_area:.0f} µm²" + (f" ({self.robust_area:.0f} after misalignment)"
                                                                 if self.shift_used > 0 else "")]
        bits.append(f"{self.pairs} probe arms" if self.pairs else "no Hall bar")
        if self.tg_width:
            n = _tg_length(self)
            bits.append(f"top gate {n:.1f} µm long, {self.tg_width:.2f} µm wide" if n else f"top gate {self.tg_width:.2f} µm")
        if self.full_shift > 0 and self.shift_used < self.full_shift - 1e-9:
            bits.insert(0, f"misalignment margin {self.shift_used:g} µm (lab {self.full_shift:g})")
        bits.append(f"{len(self.errors)} rule error(s)" if self.errors else "rules met")
        return " · ".join(bits)

    def frame(self):
        if not self.chip_frame:
            return None
        (a, b), (c, d), (tx, ty) = self.chip_frame
        return np.array([[a, b], [c, d]], float), np.array([tx, ty], float)


def _layout_polys(frame, polys_chip) -> list[Poly]:
    return [ef.to_layout(frame, q) for q in polys_chip]


def _check_on_chip_near_gate(on_chip: dict, bg: list[Poly], spec, flow) -> None:
    """Flakes found on the chip set where the stack lies; when none of them comes near the bottom gate no Hall bar can be
    placed — say so plainly (user, 2026-12-10: flakes located on another bond-pad preset lay 7.8 mm from the gate)."""
    pts = np.asarray([q for _k, polys in on_chip.values() for p in polys for q in p], float)
    g = np.asarray([q for p in bg for q in p], float)
    if not len(pts) or not len(g):
        return
    stack = geo.regions([p for _k, polys in on_chip.values() for p in polys]).merged()
    gate = geo.regions(bg).merged()
    if not (geo.sized(gate, 50.0) & stack).is_empty():
        return
    c, cg = pts.mean(0), g.mean(0)
    names = ", ".join(f"{spec.layer(u).label} ({k.replace('_', ' ')})" for u, (k, _p) in on_chip.items())
    raise ValueError(f"The flakes already on the chip — {names} — lie at ({c[0]:.0f}, {c[1]:.0f}) µm, "
                     f"{math.hypot(*(c - cg)) / 1000:.2f} mm from the bottom gate at ({cg[0]:.0f}, {cg[1]:.0f}) µm: the stack "
                     "is not on the gate, so no Hall bar can be placed. If they were located on another bond-pad preset, "
                     "Locate the flakes again (or Clear them) in Stage 2; if the bottom gate is in the wrong place, move it "
                     "(Draw bottom gate…).")


def _bottom_gate(flow: ef.Flow | None) -> tuple[list[Poly], str]:
    """The bottom gate on the chip: Stage 2's metal bottom-gate step as generated (as written, if found), else the lab's
    strip at the bond-pad site (what that step generates)."""
    if flow is not None:
        st = flow.steps.get("metal_bottom_gate")
        if st is not None and st.shapes.get("bottom_gate"):
            last = flow.order[-1] if flow.order else "metal_bottom_gate"
            polys = ef.pattern_shapes(flow, last, "metal_bottom_gate").get("bottom_gate", st.shapes["bottom_gate"])
            return [[tuple(map(float, q)) for q in p] for p in polys], "the bottom gate generated in Stage 2"
    data = gh.builtin_bottom_gate()
    bp = ef.bondpads_for(flow) if flow is not None else None
    sx, sy = bp.site if bp is not None else (0.0, 0.0)
    return [[(x + sx, y + sy) for x, y in q] for q in data["polygons"]], \
        f"{data['name']} at the bond-pad site ({sx:g}, {sy:g}) µm"


def _contacts(lay, gp) -> list[Poly]:
    out = []
    for t in gh.terminals(lay, gp):
        for key in ("box", "polygon", "landing"):
            poly = t.get(key)
            if poly and len(poly) >= 3:
                out.append([tuple(map(float, q)) for q in poly])
                break
    return out


# ====================================================================== entry point
def auto_design(spec: DeviceSpec, config: LabConfig, flow: ef.Flow | None = None, movable: set | None = None,
                keep_twist: bool = True, thorough: bool = False, progress=None, cancelled=None,
                pairs: int | None = None, debug=None, fixed: dict | None = None, level_gate: bool = True,
                longer: bool = True) -> list[GrCandidate]:
    """Layouts of the graphene metal-gate stack, best first (at most 3): see the module docstring. ``pairs`` = probe arms
    at most (default: Stage 2's "Arms at most", else what the bond-pad leads take). ``level_gate`` False: the drop on the
    gate is not restricted to the turns that leave the gate horizontal in Flake layout (to rate a given layout).
    ``longer`` (default): where a smaller misalignment margin holds more probe arms, only those layouts are returned
    (labelled, one per margin); False: the layouts at the lab's margin only (the report tool, tests of the lab's margin)."""
    t0 = time.time()
    r = roles(spec, config)
    missing = required_values(spec, config)
    if missing:
        raise MissingValues(missing)
    gp = gh.GrParams.from_config(config, ("twisted_margin", "tg_exit_clearance"))
    full_shift = float(config.value("stack.alignment_shift_um") or 0.0)
    if movable is None:
        movable = {l.uid for l in r.flakes}
    untraced = [l.label for l in r.flakes if not (l.outline and len(l.outline) >= 3)]
    if untraced:
        raise ValueError("Trace every flake first (Flake images): " + ", ".join(untraced) + " has no traced border.")

    def check():
        if cancelled is not None and cancelled():
            raise al.Cancelled()
    set_check(check)
    al._MEMO.clear()
    try:
        cands = _run(spec, config, r, gp, full_shift, flow, movable, keep_twist, thorough, progress, pairs, check, t0,
                     level_gate, longer)
    finally:
        set_check(None)
    return cands


def _run(spec, config, r, gp, full_shift, flow, movable, keep_twist, thorough, progress, pairs, check, t0, level_gate=True,
         longer=True):
    # progress (user, 2026-12-10: it went past 100 %): each margin tried is one slot of the bar; never back, never past 100 %
    shifts = [full_shift] + ([full_shift / 2, 0.0] if full_shift > 0 else [])
    extra = [round(full_shift * f, 3) for f in LONGER_MARGINS] if longer else []
    extra = [x for x in extra if x < full_shift - 1e-9]
    bar = {"slot": 0, "slots": 1 + len(extra), "at": 0.0}

    def say(f, text):
        g = (bar["slot"] + min(max(f, 0.0), 1.0)) / max(bar["slots"], 1)
        bar["at"] = max(bar["at"], min(g, 0.99))
        if progress is not None:
            progress(text, bar["at"])
        check()
    # the device layers as in their pictures, each turned by its twist (as the finger-array design does)
    s0 = spec.copy()
    devs = [d.uid for d in r.devices]
    tied = set(ef.twist_layer_uids(s0))
    pre = ef.apply_device_twist(s0, ref_image_angle=0.0 if devs and devs[0] in movable else None,
                                skip={u for u in tied if u not in movable})
    outlines = {l.uid: [tuple(map(float, q)) for q in s0.layer(l.uid).outline] for l in r.flakes}
    # parts of each graphene layer that are not monolayer (Trace flake › Find cut pieces): never twisted region
    holes = {d.uid: [[tuple(map(float, q)) for q in h] for h in gl.not_monolayer(s0.layer(d.uid))] for d in r.devices}
    locked = {u for u in tied if u not in devs}
    on_chip = ef.on_chip_outlines(spec, flow) if flow is not None else {}
    movable = {u for u in movable if u not in on_chip}
    frame_fixed = ef._plan_frame(spec, flow) if (flow is not None and on_chip) else None
    bg, bg_text = _bottom_gate(flow)
    gate_angle = gh.gate_axis(bg)
    if on_chip:
        _check_on_chip_near_gate(on_chip, bg, spec, flow)
    cap = pairs
    cap_text = "your limit" if pairs else ""
    if cap is None and flow is not None:
        cap, cap_text = ef._gr_max_probes(spec, flow.step("board_etch"), ef.bondpads_for(flow))
    notes0 = [f"Bottom gate: {bg_text}."]
    # the bottom gate horizontal in Flake layout (user, 2026-12-09): with every flake free the whole layout is turned so it
    # is (_level); with a flake fixed by hand only the drops that leave it so are tried; a flake on the chip sets the frame
    level = level_gate and frame_fixed is None and all(l.uid in movable for l in r.flakes)
    if frame_fixed is not None:
        notes0.append("The bottom gate is drawn as the flakes on the chip set the frame (not turned horizontal).")
    reasons = []
    # what the Hall bar needs across the gate (per stretch of the gate) and the directions the gate may take in Flake layout
    loc0 = gh.Frame(0.0, 0.0, gate_angle)
    hb_heights = sorted({round(sg["height"], 2) for sg in _gate_segments([loc0.to_local(p) for p in bg],
                                                                          gp.tip_beyond_bg + gp.twisted_margin)
                         if sg["u1"] - sg["u0"] >= 5.0})
    if frame_fixed is not None:                         # the stack lies as the flakes on the chip say: the gate's way in it
        m_, _t = frame_fixed
        d_ = np.linalg.solve(np.asarray(m_, float), [math.cos(math.radians(gate_angle)), math.sin(math.radians(gate_angle))])
        hb_angles = [math.degrees(math.atan2(d_[1], d_[0]))]
    elif level_gate and not level:                      # a flake fixed by hand: only drops that keep the gate horizontal
        hb_angles = [gate_angle]
    else:
        hb_angles = list(np.arange(0.0, 180.0, 1.0))
    def attempt(shift, reasons):
        """Layouts with ``shift`` µm of misalignment margin, best first (≤ 3); why none in ``reasons``."""
        polys = [outlines[d.uid] for d in r.devices]
        mov = [d.uid in movable for d in r.devices]
        hl = [holes[d.uid] for d in r.devices]
        # the longest Hall bar only (user, 2026-12-10: "remove the old design scheme"): placements whose twisted region holds
        # the longest strip as high as the Hall bar must be across the gate, each grown to as much area as keeps that strip;
        # the largest-overlap search only when nothing can move or the gate has no stretch to measure the Hall bar on
        states = []
        if any(mov) and hb_heights:
            say(0.05, "Device layers: the longest Hall bar" + (f" that survives {shift:g} µm of misalignment" if shift else "") + " …")
            long_states = []
            for h in hb_heights:
                long_states += hallbar_search(polys, mov, shift, h, hb_angles, holes=hl, keep=HB_KEEP)
            long_states.sort(key=lambda t: -t["strip"])
            long_states = [x for k, x in enumerate(long_states)
                           if all(abs(math.remainder(x["angle"] - y["angle"], 180.0)) >= HB_APART_DEG for y in long_states[:k])]
            long_states = long_states[:HB_KEEP]
            for k_x, x in enumerate(long_states):       # then as much area as keeps that strip in every layer
                say(0.1 + 0.15 * k_x / len(long_states), "Device layers: the longest Hall bar, as much overlap round it …")
                got = overlap_search(polys, mov, shift, check=check, holes=hl, must=[x["rect"]],
                                     start=[p_[1:] for p_ in x["poses"]])
                states.append(dict(got[0], strip=x["strip"], angle=x["angle"]) if got and got[0]["area"] > x["area"] else x)
        if not states:
            say(0.05, "Device layers: the largest overlap" + (f" that survives {shift:g} µm of misalignment" if shift else "") + " …")
            states = overlap_search(polys, mov, shift, turns=not keep_twist, seeds=SEEDS * (2 if thorough else 1),
                                    check=check, holes=hl)[:STATES_KEPT + (2 if thorough else 0)]
        if not states:
            small = [d.label for d in r.devices if not al._grown([outlines[d.uid]], -shift)]
            reasons.append(f"with {shift:g} µm of misalignment (stack.alignment_shift_um) "
                           + (f"{', '.join(small)} is narrower than twice that" if small else "the device layers do not overlap at all"))
            return []
        cands = []
        for k_st, st in enumerate(states):
            poll()
            placed = {d.uid: st["placed"][i] for i, d in enumerate(r.devices)}
            poses = {d.uid: st["poses"][i] for i, d in enumerate(r.devices) if d.uid in movable}
            tw_nom = _overlap_sets(st["usable"])
            tw = _overlap_sets(st["usable"], shift)
            lost = _area(_overlap(list(placed.values()))) - _area(tw_nom)
            if not tw:
                continue
            say(0.25 + 0.75 * k_st / len(states), f"Device placement {k_st + 1}: the stack on the bottom gate (Hall-bar fit) …")
            restrict = level_gate and frame_fixed is None and not level
            fits = _place_on_gate(tw, list(placed.values()), bg, gate_angle, gp, cap, frame_fixed, check, level_turns=restrict)
            cost = ""
            if restrict:                                # what keeping the gate horizontal costs, said
                free = _place_on_gate(tw, list(placed.values()), bg, gate_angle, gp, cap, frame_fixed, check)
                if free and (not fits or _fit_key(free[0][1]) > _fit_key(fits[0][1])):
                    fl = free[0][1]
                    turn = math.remainder(math.degrees(math.atan2(free[0][0][0][1, 0], free[0][0][0][0, 0])), 180.0)
                    have = f"{len(fits[0][1].probes)} probe arms" if fits else "no Hall bar"
                    cost = (f"With a flake fixed by hand the stack cannot be turned, so only drops that leave the bottom gate "
                            f"horizontal in Flake layout are used: {have}. Turned {turn:.0f}° on the gate the Hall bar would have "
                            f"{len(fl.probes)} probe arms, top gate {fl.tg_band[1] - fl.tg_band[0]:.2f} µm — free the fixed "
                            "flakes (tick them) to get both.")
                    if not fits:
                        reasons.append(cost)
            if not fits:
                reasons.append(_no_hall_bar(tw, gp, bg, shift))
                continue
            for frame, lay in fits:
                c = _finish(spec, config, r, gp, shift, full_shift, outlines, movable, locked, placed, poses, tw, tw_nom,
                            frame, lay, bg, notes0, cap, cap_text, check)
                if c is not None and level:
                    _level(c)
                if c is not None and cost:
                    c.notes.append(cost)
                if c is not None:
                    if lost > 0.5:
                        who = [d.label for d in r.devices if holes[d.uid]]
                        c.notes.insert(1, f"Left out of the twisted region: {lost:.0f} µm² where the pieces overlap but "
                                          f"{', '.join(who)} is not monolayer there (folds, thicker graphite, tears — "
                                          "Trace flake › Find cut pieces).")
                    cands.append(c)
        if not cands:
            return []
        cands.sort(key=lambda c: c.score, reverse=True)
        out = []
        for c in cands:
            if all(not _same(c, o) for o in out):
                out.append(c)
            if len(out) >= 3:
                break
        return out

    out, n_try, shift = [], 0, full_shift
    for n_try, shift in enumerate(shifts):
        if n_try:
            bar["slots"] += 1                           # a fallback margin: one more slot of the bar
        out = attempt(shift, reasons)
        bar["slot"] += 1
        if out:
            break
    if out:
        for c in out:
            if n_try:
                c.notes.insert(0, f"Misalignment margin {shift:g} µm of the lab's {full_shift:g} µm (stack.alignment_shift_um): "
                                  "no layout holds the Hall bar with the full margin — " + reasons[0] + ".")
        # the longest Hall bar (user, 2026-12-10): where a smaller misalignment margin holds more probe arms, those layouts
        # (one per margin, each longer than the last, labelled) replace the ones at the margin above
        most = base = max(c.pairs for c in out)
        longer_out = []
        for s_ in extra:
            if s_ >= shift - 1e-9:
                bar["slot"] += 1
                continue
            got = attempt(s_, [])
            bar["slot"] += 1
            if got and got[0].pairs > most:
                g = got[0]
                when = f"only if the stack is aligned to within {s_:g} µm" if s_ > 0 else "only with no misalignment at all"
                g.notes.insert(0, f"Longer Hall bar with less margin: {g.pairs} probe arms (top gate {_tg_length(g):.1f} µm long) "
                                  f"instead of {base} with {shift:g} µm of margin — {when} (the lab's misalignment margin, "
                                  f"stack.alignment_shift_um, is {full_shift:g} µm).")
                longer_out.append(g)
                most = g.pairs
        if longer_out:
            out = longer_out
        for c in out:
            for u, d in pre.items():                     # poses from the borders as they are (the twist turn first)
                deg, dx, dy = c.poses.get(u, (0.0, 0.0, 0.0))
                c.poses[u] = (deg + d, dx, dy)
            c.full_shift = full_shift
            c.notes.append(f"Designed in {time.time() - t0:.0f} s.")
        if progress is not None:
            progress("Done.", 1.0)
        return out
    # the reason once, at the smallest margin tried (the binding case), then the margins tried
    last = [x for x in reasons if f"{shifts[-1]:g} µm of misalignment" in x] or reasons[-1:]
    tried = ", ".join(f"{s:g}" for s in shifts)
    raise ValueError("No layout found: " + "; ".join(dict.fromkeys(last)) + "."
                     + (f" (Tried with {tried} µm of misalignment, stack.alignment_shift_um.)" if len(shifts) > 1 else ""))


def _tg_length(c) -> float:
    """The top gate's length along the bottom gate (µm), from the candidate's Hall-bar plan."""
    tu = (c.layout or {}).get("tg_u")
    return float(tu[1] - tu[0]) if tu else 0.0


def _level(c: GrCandidate) -> None:
    """Turn the whole layout (every flake, its pose, the planned metal) about the twisted region's middle so that Flake
    layout → chip is a shift only: the bottom gate lies in Flake layout as on the chip (horizontal)."""
    m, t = c.frame()
    th = math.degrees(math.atan2(m[1, 0], m[0, 0]))
    if abs(math.remainder(th, 360.0)) < 1e-9:
        return
    pts = [q for poly in c.outlines.values() for q in poly]
    c0 = np.array(geo.centroid(pts), float)
    a = math.radians(th)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    turn = lambda poly: [tuple(map(float, R @ (np.asarray(q, float) - c0) + c0)) for q in poly]      # noqa: E731
    for u, poly in list(c.outlines.items()):
        pc = np.array(geo.centroid(poly), float)
        if u in c.poses:
            deg, dx, dy = c.poses[u]
            src_c = pc - (dx, dy)
            npc = R @ (pc - c0) + c0
            c.poses[u] = (deg + th, float(npc[0] - src_c[0]), float(npc[1] - src_c[1]))
        c.outlines[u] = turn(poly)
    c.metal = {k: [turn(q) for q in v] for k, v in c.metal.items()}
    c.fingers, c.comb = c.metal.get("arms", []), c.metal.get("top_gate", [])
    m2 = m @ R.T                                         # chip = m·R⁻¹·(p' − c0) + m·c0 + t
    t2 = t + m @ c0 - m2 @ c0
    c.chip_frame = [[float(m2[0, 0]), float(m2[0, 1])], [float(m2[1, 0]), float(m2[1, 1])], [float(t2[0]), float(t2[1])]]
    c.gate_angle = 0.0
    c.notes = [n[:n.index(" turned ")] + n[n.index("from Flake layout") + len("from Flake layout"):]
               if n.startswith("Stack dropped on the bottom gate turned") and "from Flake layout" in n else n for n in c.notes]
    c.notes.append(f"Every flake turned {math.remainder(th, 360.0):.1f}° together so the bottom gate lies horizontal in Flake layout "
                   "(the twist between the layers kept).")


def _same(a: GrCandidate, b: GrCandidate) -> bool:
    """The same flake layout (every flake within ``DISTINCT_UM`` and 2° of the other's): only the better drop on the gate
    is listed."""
    return all(math.dist(geo.centroid(a.outlines[u]), geo.centroid(b.outlines[u])) < DISTINCT_UM
               and abs(math.remainder(a.poses.get(u, (0,))[0] - b.poses.get(u, (0,))[0], 360)) < 2.0
               for u in a.outlines if u in b.outlines)


def _no_hall_bar(tw, gp, bg, shift) -> str:
    L, W = al._size(tw)
    segs = _gate_segments([gh.Frame(0, 0, gh.gate_axis(bg)).to_local(p) for p in bg], gp.tip_beyond_bg + gp.twisted_margin)
    need = min(s["height"] for s in segs) if segs else 0.0
    return (f"the twisted region (after {shift:g} µm of misalignment) is {L:.1f} × {W:.1f} µm; a Hall bar across the bottom gate "
            f"needs it at least {need:.1f} µm across (the gate's narrowest stretch + twice ebl.device_etch_beyond_bg_um + "
            f"ebl.contact_overlap_um + gr.twisted_margin_um) along a few arm pitches (gr.strip_pitch_um)")


def _place_on_gate(tw, devices, bg, gate_angle, gp, cap, frame_fixed, check, level_turns: bool = False) -> list:
    """The drop poses (Flake layout → chip) that hold the best Hall bars: [(frame, GrLayout)], best first.
    ``level_turns``: only the turns that leave the bottom gate horizontal in Flake layout (a flake fixed there: the stack
    cannot be turned afterwards)."""
    if frame_fixed is not None:                         # a flake is on the chip: the stack is where Stage 2 has it
        lay, _why = _fit([_to_chip(frame_fixed, p) for p in tw], [_to_chip(frame_fixed, p) for p in devices], bg, gp, cap)
        return [(frame_fixed, lay)] if lay is not None else []
    loc = gh.Frame(0.0, 0.0, gate_angle)
    segs = _gate_segments([loc.to_local(p) for p in bg], gp.tip_beyond_bg + gp.twisted_margin)
    if not segs:
        return []
    if level_turns:                                     # chip turn = a + gate_angle ≡ 0 (mod 180)
        coarse = _pose_estimates(tw, segs, [(-gate_angle) % 180.0])
        fine = list(coarse)
    else:
        coarse = _pose_estimates(tw, segs, np.arange(0.0, 180.0, POSE_STEP_DEG))
        fine = []
        seen = []
        for L, a, si, mid, c in coarse:
            if any(abs(math.remainder(a - q, 180.0)) < POSE_STEP_DEG / 2 for q in seen):
                continue
            seen.append(a)
            more = _pose_estimates(tw, [segs[si]], np.arange(a - POSE_STEP_DEG, a + POSE_STEP_DEG + 1e-9, POSE_FINE_DEG))
            fine += [(x[0], x[1], si, x[3], x[4]) for x in more]
            if len(seen) >= 3:
                break
    if not coarse:
        return []
    fine.sort(key=lambda t: -t[0])
    got = []
    tried = 0
    for L, a, si, mid, c in fine:
        if tried >= POSES_EXACT:
            break
        if any(abs(math.remainder(a - q[2], 360.0)) < 0.5 and q[3] == si for q in got):
            continue
        for flip in (0.0, 180.0):                       # either end of the stack toward either end of the gate
            poll()
            frame = _frame_of(a + flip, c, mid if not flip else _rot_point(mid, c, 180.0), segs[si], gate_angle)
            lay, _why = _fit([_to_chip(frame, p) for p in tw], [_to_chip(frame, p) for p in devices], bg, gp, cap)
            tried += 1
            if lay is not None:
                got.append((frame, lay, a + flip, si))
        if check:
            check()
    got.sort(key=lambda g: _fit_key(g[1]), reverse=True)
    return [(f, l) for f, l, _a, _s in got[:3]]


def _rot_point(p, c, deg):
    return al._turn([p], deg, c)[0]


def _finish(spec, config, r, gp, shift, full_shift, outlines, movable, locked, placed, poses, tw, tw_nom, frame, lay, bg,
            notes0, cap, cap_text, check) -> GrCandidate | None:
    """The insulating flakes placed round the kept window, the candidate scored."""
    lay.params = dict(lay.params or {}, tg_width_target=gp.tg_width_target)
    kept = _layout_polys(frame, lay.frame.polys_chip(gh.kept_region(lay, gp)))
    graphene = list(placed.values())
    outl = dict(placed)
    poses = dict(poses)
    notes = list(notes0)
    errors = []
    for layer in r.devices:
        if layer.uid not in movable:
            outl[layer.uid] = outlines[layer.uid]
    # the top hBN first: it must lie under the top gate and its lead until the lead is out of the graphene, so the end the
    # lead leaves by is chosen with it (the shorter one first, else the other)
    tops = [l for l in r.insulators if l.uid in r.top]
    if tops:
        lay, kept, top_place, top_err = _place_top(r, tops, lay, frame, graphene, tw_nom, bg, gp, shift, outlines, movable,
                                                   locked, check)
        for u, (poly, pose) in top_place.items():
            outl[u] = poly
            if pose is not None:
                poses[u] = pose
        errors += top_err
        hb = _layout_polys(frame, lay.frame.polys_chip(_hall_bar(lay, gp)))
        for layer in tops:
            cg = geo.area(geo.regions(graphene).merged() & geo.region(outl[layer.uid])) / max(_area(graphene), 1e-9)
            ch = geo.area(geo.regions(hb).merged() & geo.region(outl[layer.uid])) / max(_area(hb), 1e-9)
            notes.append(f"{layer.label} covers {100 * ch:.0f} % of the Hall bar and {100 * cg:.0f} % of the graphene layers "
                         "(as much as it can; it need not encapsulate them — outside the kept window they are etched away)"
                         + (", and lies under the whole top gate and under its lead until the lead is out of the graphene."
                            if layer.uid in r.under_tg else "."))
    bg_l = _layout_polys(frame, bg)
    on_bg = geo.to_polys((geo.regions(graphene).merged() & geo.sized(geo.regions(bg_l).merged(), shift)).merged()) \
        if graphene and bg_l else []
    for layer in r.insulators:
        if layer.uid in r.top:
            continue
        poll()
        src = outlines[layer.uid]
        room = [(al._grown(tw_nom, d), w) for d, w in HBN_ROOM_UM] if tw_nom else []
        # the graphene never touches the metal bottom gate (user, 2026-12-09): wherever a graphene layer lies over the gate
        # (grown by the misalignment) this hBN lies between them, by the misalignment
        T = al.Targets(must=kept + on_bg, margin=shift, want=room + [(graphene, HBN_GRAPHENE_WANT)])
        if layer.uid not in movable:
            outl[layer.uid] = src
            if not al._exact_ok([tuple(q) for q in src], al.Targets(must=kept, margin=shift)):
                errors.append(f"{layer.label} (fixed) does not hold the window the board etch keeps (the Hall-bar square and "
                              f"the strip under the top-gate lead) by {shift:g} µm (stack.alignment_shift_um).")
            elif on_bg and not al._exact_ok([tuple(q) for q in src], T):
                errors.append(_bg_touch_text(layer, src, on_bg, shift, fixed=True))
            continue
        got = al.search_flake(src, T, 1, angles=[0.0] if layer.uid in locked else None, check=check)
        if not got:
            L, W = al._size([src])
            kL, kW = al._size(kept)
            if on_bg and al.search_flake(src, al.Targets(must=kept, margin=shift), 1,
                                         angles=[0.0] if layer.uid in locked else None, check=check):
                errors.append(_bg_touch_text(layer, src, on_bg, shift))
            else:
                errors.append(f"{layer.label} ({L:.1f} × {W:.1f} µm) cannot hold the window the board etch keeps ({kL:.1f} × "
                              f"{kW:.1f} µm: the Hall-bar square and the strip under the top-gate lead) with {shift:g} µm to spare "
                              "(stack.alignment_shift_um) at any turn; a larger flake is needed.")
            outl[layer.uid] = src
            continue
        _s, pose, poly = got[0]
        outl[layer.uid] = poly
        poses[layer.uid] = pose
        cover = geo.area(geo.regions(graphene).merged() & geo.region(poly)) / max(_area(graphene), 1e-9)
        if cover < 0.995:
            notes.append(f"{layer.label} covers {100 * cover:.0f} % of the graphene layers (outside the kept window the board "
                         "etch removes them anyway).")
    from .validation import validate_stage1
    s, _flow = al._scratch(spec, outl)
    rep = validate_stage1(s, config)
    errors += [i.message for i in rep.errors]
    a, b = lay.tg_band
    n = len(lay.probes)
    ang_tg = _parallel_gates(lay, gp, bg)
    if ang_tg is not None:
        errors.append(ang_tg)
    if cap and n == cap and cap_text:
        notes.append(f"Probe arms {cap_text}.")
    area_nom, area_rob = _area(tw_nom), _area(tw)
    notes.insert(0, f"Device layers: twisted region {area_nom:.0f} µm²" + (f", {area_rob:.0f} µm² of it sure to survive "
                    f"{shift:g} µm of misalignment" if shift else "") + f" — the largest overlap these flakes give"
                    + (" with the twist kept." if True else "."))
    ang = math.degrees(math.atan2(frame[0][1, 0], frame[0][0, 0]))
    notes.append(f"Stack dropped on the bottom gate turned {math.remainder(ang, 360):.1f}° from Flake layout: {n} probe arms + source "
                 f"and drain, top gate {b - a:.2f} µm wide (gr.tg_width_target_um {gp.tg_width_target:g}).")
    notes += [x for x in lay.notes if x not in notes]
    fr = lay.frame
    metal = {"bottom_gate": _layout_polys(frame, bg),
             "top_gate": _layout_polys(frame, fr.polys_chip(gh.top_gate_region(lay, gp))),
             "arms": _layout_polys(frame, fr.polys_chip(gh.arms_region(lay, gp))),
             "kept": kept,
             # the Hall-bar etch exposure (square − arms): Flake layout's etch borders, the Structure tab after etch
             "hallbar_etch": _layout_polys(frame, fr.polys_chip(gh.hallbar_etch(lay, gp)))}
    try:
        metal["contacts"] = _layout_polys(frame, _contacts(lay, gp))
    except (ValueError, KeyError, TypeError):
        metal["contacts"] = []
    m, t = frame
    hb_all = _layout_polys(frame, lay.frame.polys_chip(_hall_bar(lay, gp)))
    tcov = sum(geo.area(geo.regions(hb_all).merged() & geo.region(outl[l.uid])) for l in r.insulators if l.uid in r.top)
    # the longest Hall bar first (most probe arms, so the longest top gate; user, 2026-12-10), then the twisted region
    score = (not errors, n, (b - a) >= gp.tg_width_target - 1e-6, round(area_rob, 0), round(b - a, 2), round(tcov, 0))
    return GrCandidate(outl, {u: p for u, p in poses.items() if u in movable}, n, errors, [], notes, score,
                       metal["arms"], metal["top_gate"], {}, None, math.remainder(ang, 360.0), None, [],
                       twisted_area=area_nom, robust_area=area_rob, tg_width=b - a, shift_used=shift, metal=metal,
                       chip_frame=[[float(m[0, 0]), float(m[0, 1])], [float(m[1, 0]), float(m[1, 1])], [float(t[0]), float(t[1])]],
                       layout=lay.to_json())


def _bg_touch_text(layer, src, on_bg, shift, fixed=False) -> str:
    gL, gW = al._size(on_bg)
    L, W = al._size([src])
    return (f"{layer.label} ({L:.1f} × {W:.1f} µm)" + (" (fixed)" if fixed else "") + " does not lie under all the graphene "
            f"that is over the metal bottom gate ({gL:.1f} × {gW:.1f} µm of it, with {shift:g} µm to spare — "
            "stack.alignment_shift_um): a graphene layer would touch the bottom gate. A larger bottom hBN, or graphene pieces "
            "that lie less along the gate, is needed.")


def bottom_hbn_uids(spec: DeviceSpec, config: LabConfig) -> list[str]:
    """The insulating flakes between the metal bottom gate and the graphene (Stage 2's Check: graphene off the bare gate)."""
    try:
        r = roles(spec, config)
    except (ValueError, StopIteration):
        return []
    return [l.uid for l in r.insulators if l.uid not in r.top]


def _hall_bar(lay, gp):
    """The arms and the channel under the top gate (local frame): what is left of the graphene after the Hall-bar etch."""
    a, b = lay.tg_band
    return (gh.arms_region(lay, gp, False) + geo.region(geo.rect(lay.tg_u[0], a, lay.tg_u[1], b))).merged()


def _parallel_gates(lay, gp, bg) -> str | None:
    """The top gate's strip lies along the bottom gate's and on it (user, 2026-12-09): None when it does, else the problem."""
    a, b = lay.tg_band
    body = lay.frame.polys_chip(geo.region(geo.rect(lay.tg_u[0], a, lay.tg_u[1], b)))
    over = geo.regions(body).merged() & geo.regions(bg).merged()
    if over.is_empty():
        return "The top gate does not lie over the bottom gate: the two metal strips must overlap (the channel is between them)."
    turn = abs(math.remainder(lay.frame.angle - gh.gate_axis(bg), 180.0))
    if turn > 0.5:
        return (f"The top gate's strip is turned {turn:.1f}° from the bottom gate's: the two metal strips must be parallel.")
    return None


def _replan(lay, graphene_chip, bg, gp, direction):
    """A copy of the Hall-bar plan with the top-gate lead leaving by the other end (``direction`` ±1)."""
    other = gh.GrLayout.from_json(lay.to_json())
    other.notes = [n for n in other.notes if not n.startswith("Top-gate lead")]
    gh.plan_top_gate(other, graphene_chip, gp, bg, direction=direction)
    return other


def _place_top(r, tops, lay, frame, graphene, tw_nom, bg, gp, shift, outlines, movable, locked, check):
    """The insulating flakes above the graphene: the gate dielectric (between the graphene and the top gate) must lie under
    the top gate's body and under its lead until the lead is out of the graphene (``gr_hallbar.tg_cover_region``) by the
    misalignment; every one wants to cover as much graphene as it can (the Hall bar most, then the twisted region). The
    lead's end is chosen with them: the shorter lead first, else the other end. → (layout, kept window, {uid: (outline,
    pose)}, errors)."""
    m, t = frame
    graphene_chip = [[tuple(map(float, q)) for q in (np.asarray(p, float) @ m.T + t)] for p in graphene]
    tw_chip = [[tuple(map(float, q)) for q in (np.asarray(p, float) @ m.T + t)] for p in tw_nom]
    options = [lay]
    try:
        options.append(_replan(lay, graphene_chip + tw_chip, bg, gp, -lay.lead_dir))
    except (ValueError, MissingValues):
        pass
    first_fail = None
    for L in options:
        poll()
        cover = _layout_polys(frame, L.frame.polys_chip(gh.tg_cover_region(L, gp)))
        hb = _layout_polys(frame, L.frame.polys_chip(_hall_bar(L, gp)))
        want = [(hb, TBN_HALLBAR_WANT), (graphene, TBN_GRAPHENE_WANT)] + ([(tw_nom, TBN_TWISTED_WANT)] if tw_nom else [])
        placed, errs = {}, []
        for layer in tops:
            src = outlines[layer.uid]
            must = cover if layer.uid in r.under_tg else []
            T = al.Targets(must=must, margin=shift if must else 0.0, want=want)
            if layer.uid not in movable:
                placed[layer.uid] = (src, None)
                if must and not al._exact_ok([tuple(q) for q in src], T):
                    errs.append(f"{layer.label} (fixed) does not lie under the whole top gate and under its lead until the lead "
                                f"is out of the graphene, by {shift:g} µm (stack.alignment_shift_um): the top gate would touch "
                                "the graphene.")
                continue
            got = al.search_flake(src, T, 1, angles=[0.0] if layer.uid in locked else None, check=check)
            if not got:
                Lf, Wf = al._size([src])
                cL, cW = al._size(cover)
                errs.append(f"{layer.label} ({Lf:.1f} × {Wf:.1f} µm) cannot lie under the top gate and the start of its lead "
                            f"({cL:.1f} × {cW:.1f} µm: the gate body and its lead up to {gp.tg_exit_clearance:g} µm "
                            "(gr.tg_exit_clearance_um) out of the graphene, from either end) with "
                            f"{shift:g} µm to spare (stack.alignment_shift_um) at any turn: the top gate would touch the "
                            "graphene; a larger top hBN is needed.")
                placed[layer.uid] = (src, None)
                continue
            _s, pose, poly = got[0]
            placed[layer.uid] = (poly, pose)
        if not errs:
            if L is not lay:
                L.notes.append("Top-gate lead leaves by the longer way: only there does the top hBN cover the graphene up to "
                               "the lead's exit.")
            return L, _layout_polys(frame, L.frame.polys_chip(gh.kept_region(L, gp))), placed, []
        if first_fail is None:
            first_fail = (placed, errs)
    placed, errs = first_fail
    return lay, _layout_polys(frame, lay.frame.polys_chip(gh.kept_region(lay, gp))), placed, errs


# ====================================================================== apply
def apply_candidate(spec: DeviceSpec, cand: GrCandidate, cands: list | None = None) -> list[str]:
    """As ``autolayout.apply_candidate``; the planned metal (bottom gate, top gate, contacts, arms, kept window) and the
    drop pose (Flake layout → chip) are kept in ``spec.stage2["auto_design"]["gr"]``: Flake layout's metal parts, the
    Structure tab and Stage 2's "Not on the chip yet" use them until Stage 2 has the stack on the chip."""
    moved = al.apply_candidate(spec, cand, cands, _base=True)
    plan = spec.stage2[ef.AUTO_PLAN_KEY]
    plan["fingers"], plan["comb"], plan["zones"] = [], [], {}
    plan["gr"] = {"metal": {k: [[list(map(float, q)) for q in poly] for poly in v] for k, v in cand.metal.items()},
                  "chip_frame": cand.chip_frame, "layout": cand.layout, "twisted_area": cand.twisted_area,
                  "robust_area": cand.robust_area}
    return moved
