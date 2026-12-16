"""Graphene devices with metal gates and a 1D Hall bar etched out of the twisted region (the lab's MATTG batch 2 process,
user 2026-12-07). Qt-free.

Process (user): the metal bottom gate is written on the chip; the stack is dropped on it; the **board etch** removes every
flake round the device but a kept window; the **metal top gate** is written along the bottom gate over the channel; the
**Hall-bar etch** exposes the whole window except the Hall-bar arms (the top gate protects the graphene under it, so the
channel is the graphene under the top gate); the **electrodes** land on the arm ends (1D edge contacts) and go to the bond
pads, with the top-gate and bottom-gate electrodes.

Geometry, as in the lab's four drawings (``docs/mattg_design_report.md``), in a local frame: u along the bottom gate, v across
it (origin on the gate's centre line).

* **Arms** ("strips"): straight graphene strips across the gate, ``gr.strip_width_um`` wide at ``gr.strip_pitch_um``. A probe
  arm crosses the whole gate; its two ends lie beyond the gate edges so that the contacted end (the last
  ``ebl.contact_overlap_um``) keeps ``ebl.device_etch_beyond_bg_um`` from the gate (the lab's rule for 1D contacts). The
  first arm is the source, going +v from the top gate's far edge; the last is the drain, going −v (one electrode each). The
  ends are serrated (``gr.serration_*``: a longer edge for the 1D contact).
* **Top gate**: a band along u over every arm, inside the bottom gate by ``gr.tg_inside_bg_um``, as wide as the twisted region
  allows (at least ``ebl.metal_tg_width_min_um``; the fit first keeps it ≥ ``gr.tg_width_target_um``, the lab's narrowest
  channel, then fits as many arms as it can), ``gr.tg_overhang_um`` past the source / drain arms; a lead
  (``gr.tg_lead_width_um``) leaves one end, turns 45° away from that end's source / drain arm, clears the bottom gate and runs
  on until it is out of the graphene by ``gr.tg_exit_clearance_um``; the electrode lands on its end.
* **Kept window** (board etch): the Hall-bar square (arms + top gate grown by ``gr.hb_square_margin_um``) shrunk by
  ``gr.square_beyond_kept_um`` — the Hall-bar etch then reaches past the board etch's edge — plus a strip
  ``gr.kept_around_tg_lead_um`` round the top-gate lead up to where it leaves the graphene, so the lead never climbs a
  graphene edge (a short). The board etch exposes every flake on the chip (and every stray flake) grown by
  ``ebl.etch_mask_overhang_um``, minus the kept window.
* **Hall-bar etch**: the Hall-bar square minus the arms.

Everything the arms, the top gate and the window must hold: the arms and the top gate lie in the twisted region shrunk by
``gr.twisted_margin_um`` (the Hall bar is etched out of the twisted region only, user); bubbles / cracks: an arm bends round
one (``fingers.max_bend_deg``, keeping the arm spacing), else that place is not used.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import klayout.db as kdb
import numpy as np

from . import cancel
from . import geometry as geo
from .config import LabConfig, MissingItem, MissingValues

Poly = list[tuple[float, float]]

RES_UM = 0.05            # raster step of the fit (µm)
MIN_PROBES = 1           # a Hall bar needs at least one probe arm between source and drain
BEND_STEP_UM = 0.05      # lateral steps tried when an arm bends round a bubble


# ====================================================================== parameters
@dataclass
class GrParams:
    strip_width: float
    pitch: float
    serr_depth: float
    serr_pitch: float
    tg_inside_bg: float
    tg_overhang: float
    tg_width_target: float
    tg_lead_width: float
    tg_lead_exit_deg: float
    tg_lead_diverge_deg: float
    kept_around_lead: float
    square_margin: float
    square_beyond_kept: float
    contact_width: float
    electrode_width: float
    tg_contact_overlap: float
    bg_contact_overlap: float
    contact_overlap: float          # ebl.contact_overlap_um
    beyond_bg: float                # ebl.device_etch_beyond_bg_um
    tg_min_width: float             # ebl.metal_tg_width_min_um
    spacing: float                  # arm / electrode spacing target
    spacing_min: float              # arm spacing hard minimum
    spacing_min_el: float           # electrode spacing hard minimum (ebl.contact_spacing_min_um)
    max_bend: float
    twisted_margin: float | None = None
    tg_exit_clearance: float | None = None
    etch_overhang: float | None = None
    defect_clearance: float = 0.0

    PRESETS = {"strip_width": "gr.strip_width_um", "pitch": "gr.strip_pitch_um", "serr_depth": "gr.serration_depth_um",
               "serr_pitch": "gr.serration_pitch_um", "tg_inside_bg": "gr.tg_inside_bg_um", "tg_overhang": "gr.tg_overhang_um",
               "tg_width_target": "gr.tg_width_target_um",
               "tg_lead_width": "gr.tg_lead_width_um", "tg_lead_exit_deg": "gr.tg_lead_exit_deg",
               "tg_lead_diverge_deg": "gr.tg_lead_diverge_deg", "kept_around_lead": "gr.kept_around_tg_lead_um",
               "square_margin": "gr.hb_square_margin_um", "square_beyond_kept": "gr.square_beyond_kept_um",
               "contact_width": "gr.contact_width_um", "electrode_width": "gr.electrode_width_um",
               "tg_contact_overlap": "gr.tg_contact_overlap_um",
               "bg_contact_overlap": "gr.bg_contact_overlap_um"}

    @classmethod
    def from_config(cls, config: LabConfig, need: tuple[str, ...] = ()) -> "GrParams":
        """The parameters from the lab's presets and rules. ``need`` names the values the caller cannot do without
        (twisted_margin, tg_exit_clearance, etch_overhang): missing ones raise :class:`MissingValues` (asked once)."""
        missing: list[MissingItem] = []
        vals = {}
        for attr, key in cls.PRESETS.items():
            v = config.preset(key)
            if v is None:
                missing.append(_preset_item(key))
            vals[attr] = v
        rules = {"contact_overlap": "ebl.contact_overlap_um", "beyond_bg": "ebl.device_etch_beyond_bg_um",
                 "tg_min_width": "ebl.metal_tg_width_min_um"}
        for attr, rid in rules.items():
            v = config.value(rid)
            if v is None:
                missing.append(MissingItem(f"rule:{rid}", config.rules[rid].description if rid in config.rules else rid, "µm"))
            vals[attr] = v
        target = config.value("ebl.electrode_spacing_target_um")
        hard = config.value("ebl.arm_spacing_min_um") or config.value("ebl.contact_spacing_min_um")
        vals["spacing"] = float(target or hard or 0.0)
        vals["spacing_min"] = float(hard or target or 0.0)
        vals["spacing_min_el"] = float(config.value("ebl.contact_spacing_min_um") or target or 0.0)
        vals["max_bend"] = float(config.preset("fingers.max_bend_deg") or 0.0)
        vals["defect_clearance"] = float(config.value("ebl.defect_clearance_um") or 0.0)
        vals["twisted_margin"] = config.preset("gr.twisted_margin_um")
        vals["tg_exit_clearance"] = config.preset("gr.tg_exit_clearance_um")
        vals["etch_overhang"] = config.value("ebl.etch_mask_overhang_um")
        for n in need:
            if vals.get(n) is None:
                if n == "etch_overhang":
                    missing.append(MissingItem("rule:ebl.etch_mask_overhang_um", "Etch mask beyond the flake edge it clears", "µm",
                                               hint="The board etch exposes every flake round the device (and every stray flake) "
                                                    "this far past its edge, minus the kept window (lab rule)."))
                else:
                    missing.append(_preset_item({"twisted_margin": "gr.twisted_margin_um",
                                                 "tg_exit_clearance": "gr.tg_exit_clearance_um"}[n]))
        if missing:
            raise MissingValues(missing)
        return cls(**{k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in vals.items()})

    @property
    def tip_beyond_bg(self) -> float:
        """Arm tip past the bottom-gate edge: the contacted end (last ``contact_overlap``) keeps ``beyond_bg`` from it."""
        return self.beyond_bg + self.contact_overlap


def _preset_item(key: str) -> MissingItem:
    from .config import PRESET_DEFAULTS
    d = PRESET_DEFAULTS.get(key, {})
    return MissingItem(f"preset:{key}", d.get("label", key), d.get("unit", "µm"),
                       hint=d.get("description", "") + " (saved as a preset, editable in Preset dimensions)")


# ====================================================================== frame
@dataclass
class Frame:
    """Local frame: chip = origin + R(angle)·(u, v)."""
    ox: float
    oy: float
    angle: float

    def to_chip(self, pts) -> Poly:
        a = math.radians(self.angle)
        c, s = math.cos(a), math.sin(a)
        return [(self.ox + c * u - s * v, self.oy + s * u + c * v) for u, v in pts]

    def to_local(self, pts) -> Poly:
        a = math.radians(self.angle)
        c, s = math.cos(a), math.sin(a)
        return [(c * (x - self.ox) + s * (y - self.oy), -s * (x - self.ox) + c * (y - self.oy)) for x, y in pts]

    def reg_local(self, polys) -> kdb.Region:
        return geo.regions([self.to_local(p) for p in polys]).merged() if polys else kdb.Region()

    def polys_chip(self, reg: kdb.Region) -> list[Poly]:
        return [self.to_chip(p) for p in geo.to_polys(reg)]


def gate_axis(bg_polys: list[Poly], near: tuple[float, float] | None = None) -> float:
    """Direction (deg, [−90, 90)) of the bottom gate: its longest edge (near ``near`` when given: the piece holding it)."""
    best, bl = 0.0, -1.0
    for p in bg_polys:
        for a, b in zip(p, p[1:] + p[:1]):
            L = math.dist(a, b)
            if L > bl:
                bl, best = L, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    return (best + 90.0) % 180.0 - 90.0


# ====================================================================== layout
@dataclass
class Strip:
    name: str            # "S", "D", "A1" … (probe arms, left to right)
    kind: str            # source | drain | probe
    u: float             # centre at the tips
    v0: float            # lower end (local v)
    v1: float            # upper end
    path: list = field(default_factory=list)   # centre line [(u, v)] from v0 to v1 (bends included)
    tips: tuple = ()     # which ends carry an electrode: ("bottom", "top")

    def tip_point(self, end: str) -> tuple[float, float]:
        return tuple(self.path[0] if end == "bottom" else self.path[-1])


@dataclass
class GrLayout:
    frame: Frame
    strips: list[Strip]
    tg_band: tuple[float, float]             # (a, b): local v of the top gate's edges
    tg_u: tuple[float, float]                # body ends (local u)
    lead: list = field(default_factory=list) # top-gate lead centre line (local), from the body end to its end
    lead_dir: float = 1.0                    # +1: the lead leaves the +u end
    kept_end: float = 0.0                    # local u where the kept strip round the lead ends
    bg_band: tuple[float, float] = (0.0, 0.0)
    notes: list = field(default_factory=list)
    params: dict = field(default_factory=dict)

    # -------------------------------------------------------------- JSON
    def to_json(self) -> dict:
        return {"frame": asdict(self.frame), "strips": [asdict(s) for s in self.strips], "tg_band": list(self.tg_band),
                "tg_u": list(self.tg_u), "lead": [list(p) for p in self.lead], "lead_dir": self.lead_dir, "kept_end": self.kept_end,
                "bg_band": list(self.bg_band), "notes": list(self.notes), "params": dict(self.params)}

    @classmethod
    def from_json(cls, d: dict) -> "GrLayout":
        strips = [Strip(s["name"], s["kind"], s["u"], s["v0"], s["v1"], [tuple(p) for p in s["path"]], tuple(s["tips"]))
                  for s in d["strips"]]
        return cls(Frame(**d["frame"]), strips, tuple(d["tg_band"]), tuple(d["tg_u"]), [tuple(p) for p in d.get("lead", [])],
                   d.get("lead_dir", 1.0), d.get("kept_end", 0.0), tuple(d.get("bg_band", (0.0, 0.0))), list(d.get("notes", [])),
                   dict(d.get("params", {})))

    @property
    def probes(self) -> list[Strip]:
        return [s for s in self.strips if s.kind == "probe"]


# ====================================================================== raster helpers
class _Raster:
    def __init__(self, box, res=RES_UM):
        self.u0, self.v0 = box[0], box[1]
        self.res = res
        self.nu = int(math.ceil((box[2] - box[0]) / res)) + 1
        self.nv = int(math.ceil((box[3] - box[1]) / res)) + 1

    def mask(self, reg: kdb.Region) -> np.ndarray:
        import cv2
        m = np.zeros((self.nv, self.nu), np.uint8)
        for p in geo.to_polys(reg):
            pts = np.array([[(u - self.u0) / self.res, (v - self.v0) / self.res] for u, v in p], np.float64)
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
        # holes: to_polys resolves holes into the hull, so take them out again
        for poly in reg.each():
            for h in range(poly.holes()):
                pts = np.array([[(q.x * 0.001 - self.u0) / self.res, (q.y * 0.001 - self.v0) / self.res]
                                for q in poly.each_point_hole(h)], np.float64)
                cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 0)
        return m.astype(bool)

    def u(self, c):
        return self.u0 + c * self.res

    def v(self, r):
        return self.v0 + r * self.res

    def row(self, v):
        return int(round((v - self.v0) / self.res))


def _run_through(col: np.ndarray, r: int) -> tuple[int, int] | None:
    """The run of True in ``col`` holding row ``r`` (inclusive bounds), or None."""
    if not (0 <= r < len(col)) or not col[r]:
        return None
    lo = r
    while lo > 0 and col[lo - 1]:
        lo -= 1
    hi = r
    while hi < len(col) - 1 and col[hi + 1]:
        hi += 1
    return lo, hi


# ====================================================================== the fit
def fit_hall_bar(twisted: list[Poly], bg_polys: list[Poly], p: GrParams, avoid: list[Poly] | None = None,
                 max_probes: int | None = None, angle: float | None = None) -> GrLayout:
    """Place the 1D Hall bar: as many probe arms as fit on the twisted region over the bottom gate (source and drain at the
    ends), the top gate as wide as the region allows. Raises ValueError saying what does not fit."""
    if not twisted:
        raise ValueError("No twisted region at this step: locate the graphene layers (or draw the twisted region) first.")
    if not bg_polys:
        raise ValueError("No bottom gate at this step: generate the metal bottom gate step (or locate the graphite bottom gate).")
    if p.twisted_margin is None:
        raise MissingValues([_preset_item("gr.twisted_margin_um")])
    tw_chip = geo.regions(twisted).merged()
    tb = tw_chip.bbox()
    centre = ((tb.left + tb.right) / 2 * 0.001, (tb.bottom + tb.top) / 2 * 0.001)
    ang = gate_axis(bg_polys) if angle is None else angle
    # origin: the twisted region's centre projected on the gate's centre line (v = 0 at the gate's middle there)
    fr = Frame(centre[0], centre[1], ang)
    bg_loc = fr.reg_local(bg_polys)
    tw_loc = fr.reg_local(twisted)
    free = geo.sized(tw_loc, -p.twisted_margin) if p.twisted_margin else tw_loc
    if free.is_empty():
        raise ValueError(f"The twisted region is narrower than twice gr.twisted_margin_um ({p.twisted_margin:g} µm): nothing of it "
                         "is usable.")
    bb = tw_loc.bbox()
    box = (bb.left * 0.001 - 3, bb.bottom * 0.001 - 12, bb.right * 0.001 + 3, bb.top * 0.001 + 12)
    ras = _Raster(box)
    M = ras.mask(free)
    B = ras.mask(bg_loc & geo.region(geo.rect(*box)))
    if not B.any():
        raise ValueError("The bottom gate does not pass under the twisted region: the Hall bar needs both (the channel is gated "
                         "by the bottom gate).")
    nu = ras.nu
    blo = np.full(nu, -1)
    bhi = np.full(nu, -1)
    for c in range(nu):
        rows = np.nonzero(B[:, c])[0]
        if len(rows):
            blo[c], bhi[c] = rows.min(), rows.max()
    has_bg = blo >= 0
    # the probe arms' ends past the gate edges (contacted end ≥ ebl.device_etch_beyond_bg_um from the gate)
    ext = int(math.ceil(p.tip_beyond_bg / ras.res))
    inset = int(math.ceil(p.tg_inside_bg / ras.res))
    # per column: the twisted run through the gate's middle; the top-gate room inside the gate (inset) within it
    mlo = np.full(nu, 10**6)
    mhi = np.full(nu, -1)
    tlo = np.full(nu, 10**6)
    thi = np.full(nu, -1)
    for c in range(nu):
        if not has_bg[c]:
            continue
        mid = (blo[c] + bhi[c]) // 2
        run = _run_through(M[:, c], mid)
        if run is None:
            # the twisted region may cover only one side of the gate's middle: the longest run inside the inset band
            band = M[blo[c] + inset: bhi[c] - inset + 1, c]
            best, start = None, None
            for i, val in enumerate(list(band) + [False]):
                if val and start is None:
                    start = i
                if not val and start is not None:
                    if best is None or i - start > best[1] - best[0]:
                        best = (start, i - 1)
                    start = None
            if best is not None:
                tlo[c], thi[c] = blo[c] + inset + best[0], blo[c] + inset + best[1]
            continue
        mlo[c], mhi[c] = run
        tlo[c], thi[c] = max(run[0], blo[c] + inset), min(run[1], bhi[c] - inset)
    Mcum = np.vstack([np.zeros((1, nu), int), np.cumsum(M, axis=0)])

    def covered(c0, c1, r0, r1) -> bool:
        """Every pixel of columns c0..c1, rows r0..r1 is free (twisted, inside the margin)."""
        if c0 < 0 or c1 >= nu or r0 < 0 or r1 >= ras.nv or r0 > r1:
            return False
        return bool(np.all(Mcum[r1 + 1, c0:c1 + 1] - Mcum[r0, c0:c1 + 1] == r1 - r0 + 1))

    hw = int(round(p.strip_width / ras.res / 2))
    oh = int(math.ceil(p.tg_overhang / ras.res))
    min_tg = int(math.ceil(p.tg_min_width / ras.res))
    A = ras.mask(geo.regions([fr.to_local(q) for q in avoid]).merged()) if avoid else None
    Acum = np.cumsum(np.concatenate([[0], A.sum(axis=0)])) if A is not None else None

    def probe_ok(c) -> tuple[int, int] | None:
        cs = slice(c - hw, c + hw + 1)
        if c - hw < 0 or c + hw >= nu or not np.all(has_bg[cs]):
            return None
        r0, r1 = int(blo[cs].min()) - ext, int(bhi[cs].max()) + ext
        return (r0, r1) if covered(c - hw, c + hw, r0, r1) else None

    pitch_c = p.pitch / ras.res
    best = None
    blocked: set[int] = set()
    for attempt in range(40):
        best = None
        for phase in np.arange(0.0, pitch_c, 1.0):
            cancel.poll()
            K = int((nu - 1 - phase) // pitch_c) + 1
            cols = [int(round(phase + k * pitch_c)) for k in range(K)]
            pok = [probe_ok(c) if c not in blocked else None for c in cols]
            for i in range(K):
                for j in range(i + 2, K):
                    if pok[j - 1] is None:
                        break
                    n = j - i - 1
                    if max_probes is not None and n > max_probes:
                        break
                    c0, c1 = cols[i] - hw - oh, cols[j] + hw + oh
                    if c0 < 0 or c1 >= nu or not np.all(has_bg[c0:c1 + 1]):
                        continue
                    a, b = int(tlo[c0:c1 + 1].max()), int(thi[c0:c1 + 1].min())
                    if b - a < min_tg:
                        continue
                    # source (+v from the gate band's lower edge), drain (−v from its upper edge)
                    si, di = cols[i], cols[j]
                    s_top = int(bhi[si - hw:si + hw + 1].max()) + ext
                    d_bot = int(blo[di - hw:di + hw + 1].min()) - ext
                    if si in blocked or di in blocked:
                        continue
                    if not covered(si - hw, si + hw, a, s_top) or not covered(di - hw, di + hw, d_bot, b):
                        continue
                    bub = 0
                    if A is not None:
                        bub = int(A[a:b + 1, c0:c1 + 1].sum())
                    mid = (cols[i] + cols[j]) / 2 * ras.res + ras.u0
                    # the channel (top gate) at least the lab's narrowest first, then as many arms, then fewer bubbles under it,
                    # then wider, then central
                    wide = (b - a) * ras.res >= p.tg_width_target - 1e-9
                    score = (wide, n, -bub, b - a, -abs(mid))
                    if best is None or score > best[0]:
                        best = (score, cols[i:j + 1], a, b, pok[i + 1:j])
        if best is None:
            break
        lay = _build(best, ras, fr, blo, bhi, hw, ext, p, bg_loc)
        # exact check (the raster rounds): an arm sticking out of the region is not used; the gate band is trimmed
        out = [k for k, s_ in enumerate(lay.strips) if not (_flat_wire(s_.path, p.strip_width) - free).is_empty()]
        if out:
            blocked |= {best[1][k] for k in out}
            continue
        for _trim in range(4):
            a_, b_ = lay.tg_band
            if (geo.region(geo.rect(lay.tg_u[0], a_, lay.tg_u[1], b_)) - free).is_empty():
                break
            lay.tg_band = (a_ + ras.res, b_ - ras.res)
        a_, b_ = lay.tg_band
        if b_ - a_ < p.tg_min_width or not (geo.region(geo.rect(lay.tg_u[0], a_, lay.tg_u[1], b_)) - free).is_empty():
            blocked |= {best[1][0], best[1][-1]}
            continue
        if not avoid:
            return _finish(lay, best, ras, p)
        bad = _bend_round(lay, fr, free, avoid, p)
        if not bad:
            return _finish(lay, best, ras, p)
        blocked |= {best[1][k] for k in bad}           # those places cannot be used: fit again without them
    if best is None:
        raise ValueError(_no_fit_reason(ras, M, B, has_bg, blo, bhi, ext, p, max_probes))
    raise ValueError("Bubbles / cracks cross every place a Hall bar fits on the twisted region, even with the arms bent round them.")


def _gate_span(bg_loc: kdb.Region, u0: float, u1: float) -> tuple[float, float] | None:
    """Lowest bottom edge and highest top edge (local v) of the bottom gate over u0..u1, exactly."""
    piece = bg_loc & geo.region(geo.rect(u0, -1e4, u1, 1e4))
    if piece.is_empty():
        return None
    lo, hi = [], []
    for k in range(5):
        u = u0 + (u1 - u0) * k / 4
        sl = piece & geo.region(geo.rect(u - 0.001, -1e4, u + 0.001, 1e4))
        if not sl.is_empty():
            b = sl.bbox()
            lo.append(b.bottom * 0.001)
            hi.append(b.top * 0.001)
    return (min(lo), max(hi)) if lo else None


def _build(best, ras, fr, blo, bhi, hw, ext, p, bg_loc) -> GrLayout:
    """The layout from the raster fit, its sizes taken from the exact gate geometry (no raster rounding)."""
    _score, cols, a, b, _pok = best
    hw_um = p.strip_width / 2
    strips = []
    us = [ras.u(c) for c in cols]
    span = _gate_span(bg_loc, us[0] - hw_um, us[-1] + hw_um)
    ga, gb = ras.v(a), ras.v(b)
    if span is not None:                        # the top-gate band inside the gate by gr.tg_inside_bg_um, exactly
        inner = [(_gate_span(bg_loc, u - hw_um, u + hw_um)) for u in us]
        lo_in = max(x[0] for x in inner if x) + p.tg_inside_bg
        hi_in = min(x[1] for x in inner if x) - p.tg_inside_bg
        ga, gb = max(ga + ras.res, lo_in), min(gb - ras.res, hi_in)
    for k, u in enumerate(us):
        # the contacted end keeps ebl.device_etch_beyond_bg_um from the gate in every direction: the gate within that distance
        # on either side of the arm counts (where the gate widens next to an arm, the end goes farther out)
        reach = hw_um + p.beyond_bg
        g = _gate_span(bg_loc, u - reach, u + reach) or (ras.v(int(blo[cols[k]])), ras.v(int(bhi[cols[k]])))
        top, bot = g[1] + p.tip_beyond_bg, g[0] - p.tip_beyond_bg
        if k == 0:
            s = Strip("S", "source", u, ga, top, [(u, ga), (u, top)], ("top",))
        elif k == len(us) - 1:
            s = Strip("D", "drain", u, bot, gb, [(u, bot), (u, gb)], ("bottom",))
        else:
            s = Strip(f"A{k}", "probe", u, bot, top, [(u, bot), (u, top)], ("bottom", "top"))
        strips.append(s)
    tg_u = (us[0] - hw_um - p.tg_overhang, us[-1] + hw_um + p.tg_overhang)
    mid = _gate_span(bg_loc, (us[0] + us[-1]) / 2 - 0.01, (us[0] + us[-1]) / 2 + 0.01) or (ras.v(int(blo[cols[0]])), ras.v(int(bhi[cols[0]])))
    return GrLayout(fr, strips, (ga, gb), tg_u, bg_band=mid)


def _finish(lay: GrLayout, best, ras, p: GrParams) -> GrLayout:
    n = len(lay.probes)
    lay.notes.insert(0, f"{n} probe arm{'s' if n != 1 else ''} + source and drain fit on the twisted region over the bottom gate "
                        f"(arms {p.strip_width:g} µm at {p.pitch:g} µm pitch; ends {p.tip_beyond_bg:g} µm past the gate edges: the "
                        f"contacted {p.contact_overlap:g} µm keep ebl.device_etch_beyond_bg_um = {p.beyond_bg:g} µm from it).")
    a, b = lay.tg_band
    lay.notes.append(f"Top gate {b - a:.2f} µm wide over the channel (inside the bottom gate by ≥ {p.tg_inside_bg:g} µm, on the "
                     f"twisted region by gr.twisted_margin_um = {p.twisted_margin:g} µm).")
    if not best[0][0]:
        lay.notes.append(f"The channel is narrower than gr.tg_width_target_um = {p.tg_width_target:g} µm (the narrowest top gate of the "
                         f"lab's drawings): the twisted region over the gate allows no wider one with any arms.")
    if best[0][2] < 0:
        lay.notes.append(f"A bubble / crack lies in the channel under the top gate ({-best[0][2] * ras.res ** 2:.2f} µm²): no "
                         "placement of this many arms avoids it.")
    return lay


def _no_fit_reason(ras, M, B, has_bg, blo, bhi, ext, p: GrParams, max_probes) -> str:
    """Why no Hall bar fits, in sizes (rule 6)."""
    cols = np.nonzero(has_bg & M.any(axis=0))[0]
    if not len(cols):
        return "The twisted region (inside gr.twisted_margin_um) does not overlap the bottom gate."
    need = (int(np.median(bhi[cols] - blo[cols])) + 2 * ext) * ras.res
    across = []
    for c in cols:
        run = _run_through(M[:, c], (blo[c] + bhi[c]) // 2)
        across.append((run[1] - run[0]) * ras.res if run else 0.0)
    have = max(across) if across else 0.0
    length = 3 * p.pitch + p.strip_width
    if have < need:
        return (f"The twisted region is at most {have:.1f} µm across the bottom gate (inside gr.twisted_margin_um = "
                f"{p.twisted_margin:g} µm), but a probe arm needs {need:.1f} µm: the gate is {need - 2 * ext * ras.res:.1f} µm wide "
                f"and each end must reach {p.tip_beyond_bg:g} µm past it (ebl.device_etch_beyond_bg_um = {p.beyond_bg:g} µm + "
                f"ebl.contact_overlap_um = {p.contact_overlap:g} µm). A twisted region ≥ {need:.1f} µm wide across the gate is needed.")
    return (f"No source, probe and drain fit in a row: the twisted region over the bottom gate must hold at least "
            f"{length:.1f} µm along the gate (three arms at gr.strip_pitch_um = {p.pitch:g} µm) with a top gate ≥ "
            f"ebl.metal_tg_width_min_um = {p.tg_min_width:g} µm wide inside the gate by gr.tg_inside_bg_um = {p.tg_inside_bg:g} µm.")


# ====================================================================== bending round bubbles
def strip_region(s: Strip, p: GrParams, serrated: bool = True) -> kdb.Region:
    """One arm (local frame): its centre line ``width`` wide, flat ends; serrated ends where it has an electrode."""
    from .router import wire
    reg = _flat_wire(s.path, p.strip_width)
    if serrated and p.serr_depth > 0:
        for end in s.tips:
            reg = _serrate(reg, s, end, p)
    return reg


def _flat_wire(path, w) -> kdb.Region:
    """A strip ``w`` wide along ``path``: flat ends, mitred bends (a graphene arm, no round blobs)."""
    pts = [kdb.Point(geo.to_dbu(x), geo.to_dbu(y)) for x, y in path]
    return kdb.Region(kdb.Path(pts, geo.to_dbu(w))).merged()


def _serrate(reg: kdb.Region, s: Strip, end: str, p: GrParams) -> kdb.Region:
    (u, v) = s.tip_point(end)
    sign = 1 if end == "top" else -1
    w, d = p.strip_width, p.serr_depth
    n = max(1, int(round(w / p.serr_pitch)))
    base = v - sign * d
    # the last ``d`` of the arm becomes n teeth: peaks at the tip, valleys (and the corners) ``d`` back, as the lab draws them
    cut = geo.region(geo.rect(u - w, base, u + w, v + 0.01) if sign > 0 else geo.rect(u - w, v - 0.01, u + w, base))
    pts = [(u - w / 2, base)]
    for k in range(n):
        pts.append((u - w / 2 + (k + 0.5) * w / n, v))
        pts.append((u - w / 2 + (k + 1) * w / n, base))
    return ((reg - cut) + geo.region(pts)).merged()


def _bend_round(lay: GrLayout, fr: Frame, free: kdb.Region, avoid: list[Poly], p: GrParams) -> list[int]:
    """Bend the arms round the bubbles / cracks (outside the top-gate band and the contacted ends); returns the indices of the
    arms that cannot avoid one."""
    av = geo.regions([fr.to_local(q) for q in avoid]).merged()
    if av.is_empty():
        return []
    a, b = lay.tg_band
    bad = []
    tan = math.tan(math.radians(p.max_bend)) if p.max_bend > 0 else 0.0
    for k, s in enumerate(lay.strips):
        reg = _flat_wire(s.path, p.strip_width)
        hit = reg & av
        if hit.is_empty():
            continue
        others = kdb.Region()
        for j, o in enumerate(lay.strips):
            if j != k:
                others.insert(_flat_wire(o.path, p.strip_width))
        new = None
        for spacing in (p.spacing, p.spacing_min):
            new = _try_bend(s, hit, av, others.merged(), free, (a, b), p, spacing, tan)
            if new is not None:
                if spacing < p.spacing:
                    lay.notes.append(f"Arm {s.name} bent round a bubble / crack: {spacing:g} µm from its neighbour "
                                     f"(ebl.arm_spacing_min_um; the {p.spacing:g} µm target leaves no room).")
                break
        if new is None:
            bad.append(k)
        else:
            s.path = new
            lay.notes.append(f"Arm {s.name} bends round a bubble / crack (at most {p.max_bend:g}°, fingers.max_bend_deg).")
    return bad


def _try_bend(s: Strip, hit: kdb.Region, av: kdb.Region, others: kdb.Region, free: kdb.Region, band, p: GrParams,
              spacing: float, tan: float):
    """A centre line for arm ``s`` that clears ``av``: shifted sideways over the blocked stretch (ramps at the bend angle),
    straight through the top-gate band and over the contacted ends. None when no shift works."""
    if tan <= 0:
        return None
    a, b = band
    bb = hit.bbox()
    h0, h1 = bb.bottom * 0.001 - p.strip_width, bb.top * 0.001 + p.strip_width
    u = s.u
    lo_end, hi_end = s.v0, s.v1
    # the stretch may not reach into the top-gate band nor the contacted ends
    top_side = h0 >= b
    bottom_side = h1 <= a
    if not (top_side or bottom_side):
        return None
    if top_side:
        lim_lo, lim_hi = b, hi_end - p.contact_overlap
    else:
        lim_lo, lim_hi = lo_end + p.contact_overlap, a
    clear = geo.sized(others, spacing) if not others.is_empty() else kdb.Region()
    for step in range(1, int((p.pitch) / BEND_STEP_UM) + 1):
        for du in (step * BEND_STEP_UM, -step * BEND_STEP_UM):
            ramp = abs(du) / tan
            r0, r1 = h0 - ramp, h1 + ramp
            if r0 < lim_lo or r1 > lim_hi:
                # run the shift on to the tip (the electrode lands on the shifted end) when the stretch nears it
                if top_side and r0 >= lim_lo:
                    path = [(u, lo_end), (u, r0), (u + du, h0), (u + du, hi_end)]
                elif bottom_side and r1 <= lim_hi:
                    path = [(u + du, lo_end), (u + du, h1), (u, r1), (u, hi_end)]
                else:
                    continue
            else:
                path = [(u, lo_end), (u, r0), (u + du, h0), (u + du, h1), (u, r1), (u, hi_end)]
            reg = _flat_wire(path, p.strip_width)
            if not (reg & av).is_empty():
                continue
            if not (reg - free).is_empty():
                continue
            if not clear.is_empty() and not (reg & clear).is_empty():
                continue
            return path
    return None


# ====================================================================== top gate, windows, etches
def plan_top_gate(lay: GrLayout, graphene: list[Poly], p: GrParams, bg_polys: list[Poly], direction: float | None = None) -> None:
    """The top-gate lead, drawn as in the lab's MATTG batch 2 drawings (user, 2026-12-09: never along the bottom gate). From
    one end of the body it leaves the gate steeply (``gr.tg_lead_exit_deg`` to the gate, away from that end's source /
    drain arm) until its kept strip is clear of the bottom gate by the spacing, then runs on straight, turning away from the
    gate by ``gr.tg_lead_diverge_deg`` (so it only gets farther from it), until it is out of the graphene by
    ``gr.tg_exit_clearance_um`` (+ the kept strip). The end that leaves the graphene sooner (``direction`` +1 / −1 forces
    the +u / −u end). Sets ``lay.lead``, ``lay.lead_dir``, ``lay.kept_end`` (the local u where the kept strip ends)."""
    if p.tg_exit_clearance is None:
        raise MissingValues([_preset_item("gr.tg_exit_clearance_um")])
    fr = lay.frame
    gr_loc = fr.reg_local(graphene) if graphene else kdb.Region()
    bg_loc = fr.reg_local(bg_polys)
    a, b = lay.tg_band
    vc = (a + b) / 2
    lw = p.tg_lead_width
    half = lw / 2 + p.kept_around_lead + p.tg_exit_clearance
    exit_rad = math.radians(min(max(p.tg_lead_exit_deg, 10.0), 89.0))
    div_rad = math.radians(min(max(p.tg_lead_diverge_deg, 0.0), 80.0))
    clear = p.kept_around_lead + lw / 2 + p.spacing          # the kept strip off the gate by the spacing
    options = []
    for d in (1.0, -1.0):
        end_u = lay.tg_u[1] if d > 0 else lay.tg_u[0]
        # away from this end's source / drain arm: the drain (+u end) goes −v, so turn +v; the source (−u end) goes +v
        side = 1.0 if d > 0 else -1.0
        edge = (lay.bg_band[1] if side > 0 else lay.bg_band[0])
        start = (end_u - d * lw / 2, vc)
        p1 = (end_u + d * lw, vc)
        dirv = (d * math.cos(div_rad), side * math.sin(div_rad))
        dv = abs(edge + side * clear - vc)
        path = None
        for _ in range(40):                                  # deeper until the run is clear of the gate (it may widen)
            p2 = (p1[0] + d * dv / math.tan(exit_rad), vc + side * dv)
            run = _flat_wire([p2, (p2[0] + 400 * dirv[0], p2[1] + 400 * dirv[1])], lw + 2 * p.kept_around_lead)
            if bg_loc.is_empty() or (run & geo.sized(bg_loc, p.spacing)).is_empty():
                path = (p2, run)
                break
            dv += 0.5
        if path is None:
            continue
        p2, _run = path
        # along the run until the lead and its kept strip are out of the graphene
        s_out = 0.0
        if not gr_loc.is_empty():
            ray = _flat_wire([p2, (p2[0] + 1000 * dirv[0], p2[1] + 1000 * dirv[1])], 2 * half)
            g = gr_loc & ray
            for poly in geo.to_polys(g):
                for x, y in poly:
                    s_out = max(s_out, (x - p2[0]) * dirv[0] + (y - p2[1]) * dirv[1])
            s_out += half
        s_kept = _strip_out(gr_loc, p2, dirv, lw + 2 * p.kept_around_lead) + p.kept_around_lead
        far = (p2[0] + s_kept * dirv[0], p2[1] + s_kept * dirv[1])
        ext = max(s_out, 0.0) + p.tg_contact_overlap + p.spacing
        end = (p2[0] + ext * dirv[0], p2[1] + ext * dirv[1])
        path = [start, p1, p2, end]
        length = sum(math.dist(x, y) for x, y in zip(path, path[1:]))
        options.append((length, d, path, far[0]))
    if direction is not None:
        options = [o for o in options if o[1] * direction > 0]
    if not options:
        raise ValueError("The top-gate lead cannot get clear of the bottom gate from "
                         + ("that end" if direction is not None else "either end of the gate body") + ".")
    length, d, path, kept_end_u = min(options, key=lambda t: t[0])
    lay.lead, lay.lead_dir = path, d
    lay.kept_end = kept_end_u
    if not gr_loc.is_empty():
        lay.notes.append(f"Top-gate lead {p.tg_lead_width:g} µm wide leaves the {'+u' if d > 0 else '−u'} end at "
                         f"{p.tg_lead_exit_deg:g}° off the bottom gate (gr.tg_lead_exit_deg), then runs on turned "
                         f"{p.tg_lead_diverge_deg:g}° away from it (gr.tg_lead_diverge_deg) until it is {p.tg_exit_clearance:g} µm "
                         f"out of the graphene (gr.tg_exit_clearance_um): {length:.1f} µm long; the board etch keeps the stack under "
                         "it until it has left the graphene (+ gr.kept_around_tg_lead_um), so it never climbs a graphene edge.")
    else:
        lay.notes.append("Top-gate lead: no graphene layer located — it ends just past the bottom gate; locate the graphene "
                         "layers so it runs out of them before it leaves the stack.")


def _strip_out(gr_loc: kdb.Region, p2, dirv, width: float) -> float:
    """How far along ``dirv`` from ``p2`` a strip ``width`` wide (the kept strip round the lead) still has graphene under
    it (0 when none past ``p2``). The kept strip ends there + ``gr.kept_around_tg_lead_um`` (user, 2026-12-14: before, it
    ran on until the lead was ``gr.tg_exit_clearance_um`` out of every graphene in a band that wide — a thin hBN strip
    tens of µm long left by the board etch, far from the device)."""
    if gr_loc.is_empty():
        return 0.0
    g = gr_loc & _flat_wire([p2, (p2[0] + 1000 * dirv[0], p2[1] + 1000 * dirv[1])], width)
    s = 0.0
    for poly in geo.to_polys(g):
        for x, y in poly:
            s = max(s, (x - p2[0]) * dirv[0] + (y - p2[1]) * dirv[1])
    return s


def kept_end_for(lay: GrLayout, graphene: list[Poly], p: GrParams) -> float | None:
    """The local u where the kept strip round ``lay``'s lead ends for these graphene outlines (chip frame), by the rule of
    :func:`plan_top_gate` — for a layout planned before 2026-12-14 (its strip ran on far past the graphene). None without a
    lead."""
    if len(lay.lead) < 3:
        return None
    p2, end = lay.lead[2], lay.lead[-1]
    L = math.dist(p2, end)
    if L < 1e-9:
        return None
    dirv = ((end[0] - p2[0]) / L, (end[1] - p2[1]) / L)
    gr_loc = lay.frame.reg_local(graphene) if graphene else kdb.Region()
    s = min(_strip_out(gr_loc, p2, dirv, p.tg_lead_width + 2 * p.kept_around_lead) + p.kept_around_lead, L)
    return p2[0] + s * dirv[0]


def _cut_at_u(path, u_end, d) -> list:
    """``path`` (u monotonic in direction ``d``) up to local u = ``u_end``."""
    pts = [path[0]]
    for q0, q1 in zip(path, path[1:]):
        if (q1[0] - u_end) * d <= 1e-9:
            pts.append(q1)
            continue
        du = q1[0] - q0[0]
        t = 0.0 if abs(du) < 1e-12 else max(0.0, min(1.0, (u_end - q0[0]) / du))
        pts.append((q0[0] + t * du, q0[1] + t * (q1[1] - q0[1])))
        break
    out = [pts[0]]
    for q in pts[1:]:
        if math.dist(q, out[-1]) > 1e-9:
            out.append(q)
    return out


def top_gate_region(lay: GrLayout, p: GrParams) -> kdb.Region:
    a, b = lay.tg_band
    body = geo.region(geo.rect(lay.tg_u[0], a, lay.tg_u[1], b))
    if lay.lead:
        from .router import wire                     # round joints: no notch where the lead turns
        body = (body + wire(lay.lead, p.tg_lead_width)).merged()
    return body


def arms_region(lay: GrLayout, p: GrParams, serrated: bool = True) -> kdb.Region:
    reg = kdb.Region()
    for s in lay.strips:
        reg.insert(strip_region(s, p, serrated))
    return reg.merged()


def hallbar_square(lay: GrLayout, p: GrParams) -> kdb.Region:
    a, b = lay.tg_band
    core = (arms_region(lay, p, False) + geo.region(geo.rect(lay.tg_u[0], a, lay.tg_u[1], b))).merged()
    bb = core.bbox()
    m = p.square_margin
    return geo.region(geo.rect(bb.left * 0.001 - m, bb.bottom * 0.001 - m, bb.right * 0.001 + m, bb.top * 0.001 + m))


def lead_strip(lay: GrLayout, p: GrParams) -> kdb.Region:
    """The strip round the top-gate lead (``gr.kept_around_tg_lead_um`` each side) from the gate body until the strip has
    left the graphene, + ``gr.kept_around_tg_lead_um`` (local frame); empty without a lead."""
    if not lay.lead:
        return kdb.Region()
    pts = _cut_at_u(lay.lead, lay.kept_end, lay.lead_dir)
    return _flat_wire(pts, p.tg_lead_width + 2 * p.kept_around_lead) if len(pts) >= 2 else kdb.Region()


def kept_region(lay: GrLayout, p: GrParams) -> kdb.Region:
    """What the board etch keeps (local frame): the Hall-bar square shrunk by ``gr.square_beyond_kept_um``, plus the strip
    round the top-gate lead up to where it leaves the graphene."""
    sq = hallbar_square(lay, p)
    kept = geo.sized(sq, -p.square_beyond_kept) if p.square_beyond_kept else sq
    strip = lead_strip(lay, p)
    return (kept + strip).merged() if not strip.is_empty() else kept


def tg_cover_region(lay: GrLayout, p: GrParams) -> kdb.Region:
    """Where the top hBN must lie (local frame; user, 2026-12-09): under the top gate's body and under the strip of its lead
    until the lead is out of the graphene — the one place where no graphene sticks out from the top hBN, so the lead
    leaves the device without touching graphene. Elsewhere the top hBN need not cover the graphene (etched anyway)."""
    a, b = lay.tg_band
    body = geo.region(geo.rect(lay.tg_u[0], a, lay.tg_u[1], b))
    return (body + lead_strip(lay, p)).merged()


def hallbar_etch(lay: GrLayout, p: GrParams) -> kdb.Region:
    """The Hall-bar etch exposure (local): the square minus the arms (the top gate's metal protects the channel)."""
    return (hallbar_square(lay, p) - arms_region(lay, p)).merged()


def board_etch(lay: GrLayout, flakes: list[Poly], strays: list[Poly], p: GrParams) -> kdb.Region:
    """The board etch exposure (chip frame): every flake on the chip and every stray flake, grown by
    ``ebl.etch_mask_overhang_um``, minus the kept window."""
    if p.etch_overhang is None:
        raise MissingValues([MissingItem("rule:ebl.etch_mask_overhang_um", "Etch mask beyond the flake edge it clears", "µm")])
    reg = geo.regions(list(flakes) + list(strays)).merged()
    if reg.is_empty():
        raise ValueError("No flake located at this step: locate the stack's flakes, or load the LUT image in this step's card "
                         "(the stack's outline is taken from it), so the board etch knows what to remove.")
    grown = geo.sized(reg, p.etch_overhang) if p.etch_overhang else reg
    kept = geo.regions(lay.frame.polys_chip(kept_region(lay, p)))
    return (grown - kept).merged()


# ====================================================================== electrodes
#: Fan-out of the contacts (program choices): electrodes leave the arms straight, then spread at most this far from
#: straight (deg) until neighbours are ``electrode width + spacing + FAN_ROOM_UM`` apart, where the router takes over (its grid
#: needs that much room to pass between them).
FAN_MAX_DEG = 55.0
FAN_ROOM_UM = 1.0


def terminals(lay: GrLayout, p: GrParams) -> list[dict]:
    """Where the Hall-bar electrodes land (chip frame): one per contacted arm end — a box ``gr.contact_width_um`` wide over
    the last ``ebl.contact_overlap_um`` of the arm — then a fixed fan-out: straight off the arm, then spread away from the
    Hall bar's middle until the electrodes are far enough apart for the router. ``fixed`` = the centre line of that part."""
    fr = lay.frame
    ends = []
    for s in lay.strips:
        for end in s.tips:
            (u, v) = s.tip_point(end)
            ends.append((s, end, u, v, 1.0 if end == "top" else -1.0))
    out = []
    for sgn in (1.0, -1.0):
        side = sorted([e for e in ends if e[4] == sgn], key=lambda e: e[2])
        if not side:
            continue
        uc = sum(e[2] for e in side) / len(side)
        gaps = [b[2] - a[2] for a, b in zip(side, side[1:])]
        pitch = min(gaps) if gaps else p.pitch
        want = p.electrode_width + p.spacing + FAN_ROOM_UM
        k = max(1.0, want / max(pitch, 1e-6))
        reach = max((abs(e[2] - uc) for e in side), default=0.0) * (k - 1.0)
        # neighbours running diagonally side by side are pitch·cos(angle) − width apart: never below the hard minimum
        room = (p.electrode_width + p.spacing_min_el + 0.02) / max(pitch, 1e-6)
        max_deg = min(FAN_MAX_DEG, math.degrees(math.acos(room))) if room < 1 else 0.0
        rise = max(2 * p.electrode_width, reach / math.tan(math.radians(max_deg)) if max_deg > 1 else 0.0)
        if max_deg <= 1:
            k = 1.0                                     # no room to spread: straight out, the router does the rest
        vfar = max(e[3] for e in side) + p.contact_width / 2 + rise if sgn > 0 else min(e[3] for e in side) - p.contact_width / 2 - rise
        for s, end, u, v, _ in side:
            cw = p.contact_width
            box = [(u - cw / 2, v - sgn * p.contact_overlap), (u + cw / 2, v - sgn * p.contact_overlap),
                   (u + cw / 2, v + sgn * cw / 2), (u - cw / 2, v + sgn * cw / 2)]
            name = s.name if s.kind != "probe" else f"{s.name}{'T' if end == 'top' else 'B'}"
            # straight a little past the landing box before turning (no acute notch between the box and the turned wire)
            off = v + sgn * (cw / 2 + max(p.spacing, p.electrode_width))
            far = (uc + (u - uc) * k, vfar + sgn * max(p.spacing, p.electrode_width))
            pts = [(u, v), (u, off)] + ([far] if math.dist((u, off), far) > 1e-6 else [])
            chip = fr.to_chip(pts)
            dx, dy = chip[-1][0] - chip[-2][0], chip[-1][1] - chip[-2][1]
            L = math.hypot(dx, dy) or 1.0
            out.append({"name": name, "fixed": chip, "start": chip[-1], "box": fr.to_chip(box), "direction": (dx / L, dy / L)})
    return out


def tg_terminal(lay: GrLayout, p: GrParams) -> dict | None:
    if not lay.lead:
        return None
    fr = lay.frame
    end, prev = lay.lead[-1], lay.lead[-2]
    L = math.dist(end, prev) or 1.0
    du, dv = (end[0] - prev[0]) / L, (end[1] - prev[1]) / L          # along the lead's last stretch
    inner = (end[0] - du * p.tg_contact_overlap, end[1] - dv * p.tg_contact_overlap)
    i_c, e_c = fr.to_chip([inner, end])
    a_ = math.radians(fr.angle)
    return {"name": "TG", "fixed": [i_c, e_c], "start": e_c,
            "direction": (math.cos(a_) * du - math.sin(a_) * dv, math.sin(a_) * du + math.cos(a_) * dv)}


def local_shapes(lay: GrLayout, reg: kdb.Region) -> list[Poly]:
    return lay.frame.polys_chip(reg)


def builtin_bottom_gate() -> dict:
    """The lab's pre-patterned bottom gate (MATTG batch 2, the same on all four chips), relative to the bond-pad site:
    {name, polygons, contact_end, contact_dir, source} (``tools/learn_graphene_designs.py`` writes it)."""
    import json
    from pathlib import Path
    path = Path(__file__).parent / "data" / "gr_bottom_gate.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    d["polygons"] = [[tuple(q) for q in p] for p in d["polygons"]]
    return d
