"""Stage 2 as a workflow of EBL steps on one chip (Qt-free).

Steps (``STEPS``): Hall bars (the lab's finger array, pre-patterned), contact gate (comb), bottom
gate (contacts on the back-gate flake), top gate (contact on the top-gate flake, or a metal top
gate), electrodes to the bond pads. Each step keeps its own state (:class:`FlowStep`): images of
the sample up to this point at several magnifications, their alignment to the bond-pad preset
(px → chip µm, :mod:`ustack.registration`), the flake outlines in the chip frame, the generated
pattern (editable) and where it was exported. The whole flow is stored in the device spec under
``stage2["flow"]``.

Flakes: the outlines traced in the *Flake images* tab are in the design frame (µm, relative
positions set in *Flake layout*). The flakes on the chip at a step are located in that step's
highest-magnification aligned image (``registration.locate_outline``); the design-frame → chip
similarity fitted on the located flakes then places every other traced flake (planned ones, not
yet on the chip, are shown dashed). The **twisted region** is the overlap of the device-layer
outlines (two TMD halves) in the chip frame, or a region the user draws.

Output layers: each step's purposes go on the GDS layer config/layers.json gives them; missing
ones are asked for (with the layer the lab's tWSe2 batch 1 drawings use as a suggestion — never
written without the user's answer).
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import klayout.db as kdb
import numpy as np

from . import ebl_steps
from . import fingers as fg
from . import gr_hallbar as gh
from . import geometry as geo
from .bondpads import BondPads
from .config import LabConfig, MissingItem, MissingValues
from .model import DeviceSpec

Poly = list[tuple[float, float]]


#: The electrodes, all evaporated together at the end (user, 2026-11-19: for TMD-like samples the top and bottom gates
#: are graphite flakes, so their "gate step" is only an electrode to the flake — merged into the Electrodes step).
#: group → (title, purpose, function of the stack layer it connects). Every purpose goes on the one GDS layer
#: ``electrodes`` (:data:`GDS_PURPOSE`); a group shows only when the stack has that layer (:func:`electrode_groups`).
ELECTRODE_GROUPS: dict[str, tuple[str, str, str]] = {
    "fingers": ("Hall bar electrodes", "el_fingers", "hall_bar_contacts"),
    "contact_gate": ("Contact gate electrodes", "el_cg", "contact_gate"),
    "top_gate": ("Top gate electrodes", "el_tg", "top_gate"),
    "bottom_gate": ("Bottom gate electrodes", "el_bg", "bottom_gate"),
}
ELECTRODE_PURPOSES = tuple(v[1] for v in ELECTRODE_GROUPS.values())
#: purpose of a shape → purpose of its GDS layer (the electrode groups share ``electrodes``).
GDS_PURPOSE = {p: "electrodes" for p in ELECTRODE_PURPOSES}
#: Steps removed on 2026-11-19 (merged into the electrodes); a saved flow's images / outlines of them carry over.
OLD_GATE_STEPS = ("top_gate", "bottom_gate")

#: Every kind of EBL step (``ustack.ebl_steps``); a device shows only its own (``Flow.order`` = ``ebl_steps.steps_of``).
STEPS = ebl_steps.STEPS
StepKind = ebl_steps.StepKind
assert ELECTRODE_PURPOSES == ebl_steps.ELECTRODE_PURPOSES

#: GDS layers the lab's tWSe2 batch 1 drawings use (user, 2026-11-16; made the suggested output layers by the user,
#: 2026-11-18) — offered as suggestions only, the user confirms them in the dialog.
LAYER_SUGGEST = {"prepattern_contacts": (5, 0), "contact_gates": (6, 0), "electrodes": (7, 0), "bg_contacts": (7, 0),
                 "tg_contacts": (7, 0)}
PURPOSE_NAMES = {"prepattern_contacts": "Fingers (pre-patterned contacts)", "contact_gates": "Contact gate",
                 "electrodes": "Electrodes", "bg_contacts": "Back-gate contacts", "tg_contacts": "Top-gate contact",
                 "top_gate": "Metal top gate", "bottom_gate": "Metal bottom gate", "hallbar_etch": "Hall-bar etch",
                 "board_etch": "Board etch",
                 "contacts": "Hall-bar contacts", "split_gates": "Split gates",
                 **{v[1]: v[0] for v in ELECTRODE_GROUPS.values()}}


class BlockedByElectrodes(ValueError):
    """A gate contact finds no room only because other electrode groups cross its flake (``groups``): drawing the gate
    electrode first and those groups after it makes room (what Generate all does)."""

    def __init__(self, message: str, groups: list[str]):
        super().__init__(message)
        self.groups = groups


def electrode_groups(spec: DeviceSpec) -> list[str]:
    """The electrode groups this sample needs: those whose structure (fingers, contact gate, gates) is in the stack."""
    fns = {l.function for l in spec.layers}
    return [g for g, (_t, _p, fn) in ELECTRODE_GROUPS.items() if fn in fns]


def gds_shapes(shapes: dict[str, list]) -> dict[str, list]:
    """Shapes keyed by their GDS purpose (the electrode groups merged into ``electrodes``)."""
    out: dict[str, list] = {}
    for purpose, polys in shapes.items():
        out.setdefault(GDS_PURPOSE.get(purpose, purpose), []).extend(polys)
    return out
OBJECTIVE_KEYS = ("5x", "10x", "20x", "50x", "100x")


def mag(key: str) -> float:
    m = re.match(r"(\d+(?:\.\d+)?)x", key)
    return float(m.group(1)) if m else 0.0


# ====================================================================== state
@dataclass
class FlowStep:
    key: str
    images: dict[str, str] = field(default_factory=dict)          # objective → file
    transforms: dict[str, dict] = field(default_factory=dict)     # objective → Similarity json (px → chip µm)
    align_notes: dict[str, str] = field(default_factory=dict)
    outlines: dict[str, list[Poly]] = field(default_factory=dict) # layer uid → chip µm polygons
    located: dict[str, dict] = field(default_factory=dict)        # uid → {"how": located|projected|drawn|edited, "score"}
    twisted: list[Poly] = field(default_factory=list)             # chip µm
    twisted_how: str = ""
    overrides: dict[str, float] = field(default_factory=dict)     # FingerParams field → value (this step only)
    fixed_angle: float | None = None
    max_pairs: int | None = None
    shapes: dict[str, list[Poly]] = field(default_factory=dict)   # purpose → polygons (editable)
    debris: list[dict] = field(default_factory=list)              # bubbles, cracks, stray flakes: {kind, polygon, score, how}
    accepted: list[dict] = field(default_factory=list)            # errors accepted by the user: {code, x, y, message}
    debris_looked: bool = False                                   # this step's own bubbles / cracks / flakes (else inherited)
    found_patterns: dict = field(default_factory=dict)            # earlier step → {dx, dy, angle, cx, cy, ...}: where its
                                                                  # written pattern lies in this step's images
    array: dict | None = None
    routes: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    issues: list[dict] = field(default_factory=list)
    show_image: str | None = None
    exported: str | None = None
    plan: dict[str, dict] = field(default_factory=dict)          # uid → {"cx", "cy", "angle"}: a device layer planned from its traced border
    comb: dict | None = None                                      # contact gate: {"skip", "dirs", "extension"} (fingers.fit_contact_gate)
    group_notes: dict[str, list[str]] = field(default_factory=dict)  # electrodes: group → its notes (each group generated alone)
    leads: dict | None = None             # electrodes: the bond-pad lead check (check_leads) — shorts, leads not to use
    use_fingers: list[str] | None = None  # electrodes: the Hall-bar fingers to connect ("T1", "B3", …); None = all
    gr: dict | None = None                # graphene metal-gate workflow: {"layout": GrLayout json} (the Hall-bar plan) or,
                                          # at the metal bottom gate, {"contact_end", "contact_dir"} (ustack/gr_hallbar.py)
    lut: dict | None = None               # graphene: the LUT image {"path", "objective" (50x / 100x), "transform" (Similarity
                                          # json, px → chip µm) | None, "how", "stack" (chip µm: every flake in it)} (ustack/lut.py)

    FIELDS = ("images", "transforms", "align_notes", "outlines", "located", "twisted", "twisted_how", "overrides", "fixed_angle",
              "max_pairs", "shapes", "array", "routes", "notes", "issues", "show_image", "exported", "plan", "comb", "group_notes", "debris",
              "accepted", "debris_looked", "found_patterns", "leads", "use_fingers", "gr", "lut")

    def to_json(self) -> dict:
        return {"key": self.key, **{k: copy.deepcopy(getattr(self, k)) for k in self.FIELDS}}

    @classmethod
    def from_json(cls, d: dict) -> "FlowStep":
        st = cls(d["key"])
        for k in cls.FIELDS:
            if k in d:
                setattr(st, k, copy.deepcopy(d[k]))
        if "debris_looked" not in d:                     # saved before 2026-11-20: a list it has is its own
            st.debris_looked = bool(st.debris)
        return st

    @property
    def status(self) -> str:
        if self.exported:
            return "exported"
        if self.shapes:
            return "generated"
        if self.images:
            return "images"
        return "not started"


@dataclass
class Flow:
    bondpads: str | None = None
    steps: dict[str, FlowStep] = field(default_factory=dict)
    selected: list[str] = field(default_factory=list)       # the steps shown (expanded) in the Stage 2 tab
    order: list[str] = field(default_factory=lambda: list(ebl_steps.FINGER_STEPS))   # the device's steps, process order
    canvas_image: list | None = None                          # [step key, objective]: the image on the EBL canvas
    ui: dict = field(default_factory=dict)                    # as saved: {"current", "collapsed", "hidden", "view", "tab"}
    bondpads_file: str | None = None      # the device's own bond pads (a description file in its folder), else a preset

    def step(self, key: str) -> FlowStep:
        if key not in self.steps:
            self.steps[key] = FlowStep(key)
        return self.steps[key]

    def ordered(self, keys) -> list[str]:
        """``keys`` in process order."""
        keys = set(keys)
        return [k for k in self.order if k in keys]

    def move(self, key: str, delta: int) -> bool:
        """Move a step earlier (−1) or later (+1) in the process order."""
        if key not in self.order:
            return False
        i = self.order.index(key)
        j = i + delta
        if not 0 <= j < len(self.order):
            return False
        self.order[i], self.order[j] = self.order[j], self.order[i]
        return True

    def to_json(self) -> dict:
        return {"bondpads": self.bondpads, "bondpads_file": self.bondpads_file, "steps": {k: s.to_json() for k, s in self.steps.items()}, "selected": list(self.selected),
                "order": list(self.order), "canvas_image": list(self.canvas_image) if self.canvas_image else None,
                "ui": copy.deepcopy(self.ui)}

    @classmethod
    def from_json(cls, d: dict | None) -> "Flow":
        d = d or {}
        order = [k for k in d.get("order", []) if k in STEPS] if "order" in d else list(ebl_steps.FINGER_STEPS)
        ci = d.get("canvas_image")
        raw = d.get("steps", {})
        steps = {k: FlowStep.from_json(v) for k, v in raw.items() if k in STEPS}
        selected = [k for k in d.get("selected", []) if k in STEPS]
        # the old top / bottom gate steps (merged into the electrodes, 2026-11-19): their images, alignment and flake
        # outlines carry over to the electrodes step when it has none (their tiny contact squares are dropped)
        for old in OLD_GATE_STEPS:
            if old not in raw:
                continue
            if old in d.get("selected", []) and "electrodes" not in selected:
                selected.append("electrodes")
            o = FlowStep.from_json(raw[old])
            el = steps.get("electrodes")
            if o.images and (el is None or not el.images):
                el = steps.setdefault("electrodes", FlowStep("electrodes"))
                for f in ("images", "transforms", "align_notes", "outlines", "located", "show_image"):
                    setattr(el, f, copy.deepcopy(getattr(o, f)))
        el = steps.get("electrodes")
        if el is not None and "electrodes" in el.shapes:          # before the groups: one purpose for every electrode
            el.shapes.setdefault("el_fingers", []).extend(el.shapes.pop("electrodes"))
        if ci and ci[0] not in STEPS:
            ci = None
        f = cls(d.get("bondpads"), steps, selected, order, list(ci) if ci else None, dict(d.get("ui") or {}))
        f.bondpads_file = d.get("bondpads_file")
        return f

    @classmethod
    def of(cls, spec: DeviceSpec) -> "Flow":
        saved = spec.stage2.get("flow")
        flow = cls.from_json(saved)
        steps = ebl_steps.steps_of(spec)
        if spec.ebl_steps is None and saved and saved.get("order"):
            # saved before the device kept its own steps (2026-11-23): its order kept for the steps it needs
            mine = [k for k in flow.order if k in steps]
            steps = mine + [k for k in steps if k not in mine]
        flow.order = steps
        flow.selected = [k for k in flow.selected if k in steps]
        settle_plans(spec, flow)
        return flow

    def set_steps(self, spec: DeviceSpec, steps: list[str]) -> None:
        """The device's EBL steps (process order); a step dropped keeps its data (it comes back with it)."""
        self.order = [k for k in steps if k in STEPS]
        self.selected = [k for k in self.selected if k in self.order]
        if self.canvas_image and self.canvas_image[0] not in self.order:
            self.canvas_image = None
        self.store(spec)

    def store(self, spec: DeviceSpec) -> None:
        spec.stage2["flow"] = self.to_json()
        spec.ebl_steps = list(self.order)


# ====================================================================== stack helpers
def step_layer(spec: DeviceSpec, key: str):
    fn = STEPS[key].layer_function
    return next((l for l in spec.layers if l.function == fn), None)


def present_layers(spec: DeviceSpec, key: str) -> list[str]:
    """Flakes on the chip when step ``key`` is written: every layer below the step's own layer."""
    own = step_layer(spec, key)
    if own is None:
        # a step with no layer of its own (the etch): every layer but the metal of the steps after it
        later = ebl_steps.later_functions(spec, key)
        return [l.uid for l in spec.layers[1:] if not (l.function in later and ebl_steps._metal_part(l))]
    idx = spec.layers.index(own)
    return [l.uid for l in spec.layers[1:idx]]


#: A flake carried from an earlier step where it was only planned (or projected): by this step it is on
#: the chip (it lies below the step's own layer in the stack), so it needs locating; the earlier
#: position is shown as the starting guess.
EXPECTED_HOW = "expected"


def settle_plans(spec: DeviceSpec, flow: "Flow") -> bool:
    """A layer can only be planned at a step where it is not on the chip yet (above the step's own
    layer). Plans left on layers that are already there (e.g. copied when ticked steps shared their
    state, before v0.5's per-step cards) become "needs locating", their planned outline kept as the
    starting guess. Returns whether anything changed."""
    changed = False
    for key, st in flow.steps.items():
        if key not in STEPS:
            continue
        present = set(present_layers(spec, key))
        for uid in [u for u in st.plan if u in present]:
            st.plan.pop(uid)
            st.located[uid] = dict(st.located.get(uid) or {}, how=EXPECTED_HOW, score=None)
            changed = True
        for uid in [u for u, v in st.located.items() if v.get("how") == "projected" and u not in present]:
            st.located.pop(uid)                  # not on the chip yet at this step: nothing to show (no auto projection)
            st.outlines.pop(uid, None)
            changed = True
        if changed and not st.plan and st.twisted_how == PLAN_HOW:
            st.twisted_how = "planned at an earlier step"
    return changed


def flake_state(spec: DeviceSpec, st: "FlowStep", key: str, uid: str) -> tuple[str, bool]:
    """What the step knows about flake ``uid``: (text for the list, on the chip at this step?).
    The stack decides: every layer below the step's own layer is done when the step is written."""
    on_chip = uid in present_layers(spec, key)
    info = st.located.get(uid) or {}
    how = info.get("how")
    if not on_chip:
        if how == IDENTIFIED_LATER and info.get("at") in STEPS:
            return f"identified at {STEPS[info['at']].name.split(' (')[0]} (dropped after this step)", False
        return ("planned (projected)" if how == "projected" else "planned"), False
    if how is None or how in (EXPECTED_HOW, "planned") or (how == "projected" and info.get("inherited")):
        return ("needs locating" + (" (earlier position shown)" if st.outlines.get(uid) else "")), True
    text = how + (f" ({info['score']:.2f})" if info.get("score") is not None else "")
    if info.get("inherited") in STEPS:
        text += f" · from {STEPS[info['inherited']].name.split(' (')[0]}"
    return text, True


def bottom_hbn_under(spec: DeviceSpec, st: "FlowStep", hbn=None) -> list | None:
    """The bottom hBN's outline at this step (the hBN under the fingers; not the one the comb is written on), or None."""
    b = spec.by_role("bottom_hbn") or next((l for l in spec.layers if l.function == "bottom_gate_dielectric"), None)
    if b is None or (hbn is not None and b.uid == hbn.uid):
        return None
    return st.outlines.get(b.uid) or None


def hbn_under(spec: DeviceSpec, key: str):
    """The hBN a step's metal is written on: the nearest hBN layer below the step's own layer (the
    middle hBN under the contact gate)."""
    own = step_layer(spec, key)
    if own is None:
        return None
    for layer in reversed(spec.layers[:spec.layers.index(own)]):
        if layer.material.lower().startswith("hbn"):
            return layer
    return None


def tmd_outlines(spec: DeviceSpec, st: "FlowStep") -> list[Poly]:
    """The device layers' (TMD) outlines at a step, every piece (the contact-gate bus keeps off them)."""
    return [q for u in device_layer_uids(spec) for q in (st.outlines.get(u) or [])]


#: The contact gate covers every finger, the source / drain ones too (user, 2026-11-22: "source and drain fingers also need
#: contact gates" — replaces leaving the outer finger of each column ungated). False restores the old behaviour.
GATE_SOURCE_DRAIN = True


def _top_gate_keepaway(spec: DeviceSpec, flow: "Flow", key: str, st: "FlowStep", config: LabConfig):
    """The top gate's place on the chip at step ``key`` — its outline there, else where Flake layout plans it
    (``not_yet_on_chip``) — grown by the contact-gate electrode overlap + the contact-to-graphite clearance; None when it
    is not known. The contact-gate bus leads are sent where it is not (user, 2026-11-22)."""
    tg = next((l for l in spec.layers if l.function == "top_gate"), None)
    if tg is None:
        return None
    polys = st.outlines.get(tg.uid) or ([not_yet_on_chip(spec, flow, key)[tg.uid]] if tg.uid in not_yet_on_chip(spec, flow, key)
                                        else None)
    if not polys:
        return None
    grow = float(config.preset("electrodes.cg_overlap_um") or 0.0) + float(config.value("ebl.contact_to_graphite_gate_min_um") or 0.0)
    return geo.sized(geo.regions(polys).merged(), grow)


def has_source_drain(spec: DeviceSpec) -> bool:
    """Whether the stack plans source / drain contacts of its own (else two fingers serve as them)."""
    return any(l.function == "source_drain" for l in spec.layers)


def previous_imaged_step(flow: "Flow", key: str) -> str | None:
    """The latest step before ``key`` (process order) with an aligned image: the chip as it was
    before the flakes of this step were dropped (change detection, ``registration.change_map``)."""
    order = flow.order
    if key not in order:
        return None
    for k in reversed(order[:order.index(key)]):
        st = flow.steps.get(k)
        if st is not None and st.transforms:
            return k
    return None


def new_layers(spec: DeviceSpec, key: str, earlier: str | None) -> list[str]:
    """Layers on the chip at step ``key`` that were not yet there at step ``earlier`` (the stack decides)."""
    if earlier is None:
        return []
    before = set(present_layers(spec, earlier))
    return [u for u in present_layers(spec, key) if u not in before]


def device_layer_uids(spec: DeviceSpec) -> list[str]:
    tmds = [l.uid for l in spec.layers if l.role == "tmd"]
    return tmds or [l.uid for l in spec.device_layers()]


def twisted_region(spec: DeviceSpec, outlines: dict[str, list[Poly]]) -> list[Poly]:
    """Overlap of the device-layer outlines (chip µm); the one outline when there is a single piece."""
    pieces = [outlines.get(u) for u in device_layer_uids(spec)]
    pieces = [p for p in pieces if p]
    if not pieces:
        return []
    reg = geo.regions(pieces[0]).merged()
    for p in pieces[1:]:
        reg = reg & geo.regions(p).merged()
    return geo.to_polys(reg)


#: How the twisted region was set: these follow the device-layer outlines automatically
#: (:func:`refresh_twisted`); drawn / edited / cleared by the user, it stays as it is.
TWISTED_AUTO = "overlap of the device-layer outlines"
TWISTED_MANUAL = ("drawn", "edited", "cleared")
#: A twisted region taken from the step's LUT image (found by a click or drawn on it; user, 2026-12-09): kept as it is.
LUT_HOW = "LUT image"


IDENTIFIED_LATER = "identified"


def adopt_identified(spec: DeviceSpec, flow: "Flow") -> bool:
    """A layer planned at a step (not on the chip yet there: the WSe2 halves at the Hall-bar step)
    and since found on the chip at a later step takes that actual border there too: the plan is
    dropped, the outline replaced (``how`` = ``IDENTIFIED_LATER``, ``at`` = the step) and the twisted
    region follows the actual overlap. Returns whether anything changed."""
    changed = False
    order = flow.order
    found = {}                                      # uid → (step key, polygons) of the latest step that identified it
    for k in order:
        st = flow.steps.get(k)
        if st is None:
            continue
        present = set(present_layers(spec, k))
        for uid, info in st.located.items():
            if uid in present and info.get("how") in ("located", "edited", "placed", "drawn", "traced") and st.outlines.get(uid):
                found[uid] = (k, st.outlines[uid])
    for k in order:
        st = flow.steps.get(k)
        if st is None:
            continue
        present = set(present_layers(spec, k))
        for uid, (src, polys) in found.items():
            if uid in present or src == k:
                continue
            new = [[tuple(map(float, q)) for q in poly] for poly in polys]
            info = st.located.get(uid) or {}
            if info.get("how") == IDENTIFIED_LATER and info.get("at") == src and st.outlines.get(uid) == new:
                continue
            st.plan.pop(uid, None)
            st.outlines[uid] = new
            st.located[uid] = {"how": IDENTIFIED_LATER, "at": src, "score": None}
            if st.twisted_how in ("", PLAN_HOW, "cleared", TWISTED_AUTO) or st.twisted_how.startswith("from "):
                st.twisted_how = ""                 # the twisted region follows the actual layers (refresh_twisted)
            changed = True
    # copies whose source outline is gone (cleared / deleted there, user 2026-12-16): gone too
    for k in order:
        st = flow.steps.get(k)
        if st is None:
            continue
        for uid, info in list(st.located.items()):
            if info.get("how") == IDENTIFIED_LATER and (found.get(uid) or (None,))[0] != info.get("at"):
                st.located.pop(uid, None)
                st.outlines.pop(uid, None)
                changed = True
    return changed


def refresh_twisted(spec: DeviceSpec, st: "FlowStep") -> bool:
    """The twisted region = the overlap of the device layers' outlines at this step (both WSe2
    halves), kept up to date whenever they change (located, planned, moved, reshaped) — unless the
    user drew, edited or cleared it. Needs an outline of every device layer. Returns whether it changed."""
    if st.twisted_how in TWISTED_MANUAL or st.twisted_how.startswith(LUT_HOW):
        return False
    uids = device_layer_uids(spec)
    if not uids or any(not st.outlines.get(u) for u in uids):
        return False
    region = twisted_region(spec, st.outlines)
    if not region:
        return False
    how = PLAN_HOW if any(u in st.plan for u in uids) else TWISTED_AUTO
    new = [[tuple(map(float, q)) for q in poly] for poly in region]
    old = [[tuple(map(float, q)) for q in poly] for poly in st.twisted]
    if new == old and how == st.twisted_how:
        return False
    st.twisted, st.twisted_how = new, how
    return True


# ====================================================================== planning the device layers
PLAN_HOW = "planned from the flake images"


def plan_layers(spec: DeviceSpec) -> list[str]:
    """The layers a Hall-bar step plans before they are on the chip: the device layers (both halves
    of a twisted TMD)."""
    return device_layer_uids(spec)


def default_plan(spec: DeviceSpec, uid: str, site: tuple[float, float]) -> dict:
    """Where a planned layer starts: its traced border's middle at the device site (the middle of the
    bond pads), shifted by where it sits in the design frame — flakes placed on each other in Flake
    layout keep their relative positions; flakes never placed all start on the site."""
    layer = spec.layer(uid)
    c = geo.centroid(layer.outline) if layer is not None and layer.outline else (0.0, 0.0)
    placed = bool((layer.image or {}).get("placed")) if layer is not None else False
    return {"cx": float(site[0] + (c[0] if placed else 0.0)), "cy": float(site[1] + (c[1] if placed else 0.0)), "angle": 0.0}


def planned_outline(outline: Poly, entry: dict) -> Poly:
    """The traced border (design frame) turned by ``entry['angle']`` (degrees, counter-clockwise) about
    its middle (area centroid) and moved so the middle is at (cx, cy) — chip µm. Shape and size are
    the traced ones."""
    pts = np.asarray(outline, float)
    c = np.asarray(geo.centroid(outline), float)
    a = math.radians(float(entry.get("angle", 0.0)))
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    out = (pts - c) @ R.T + [float(entry["cx"]), float(entry["cy"])]
    return [(float(x), float(y)) for x, y in out]


def apply_plan(spec: DeviceSpec, st: "FlowStep") -> None:
    """Planned layers → their chip outlines, and the twisted region (their overlap) unless it was set
    another way (drawn, edited, from located flakes)."""
    present = set(present_layers(spec, st.key)) if st.key in STEPS else set()
    for uid, entry in st.plan.items():
        layer = spec.layer(uid)
        if uid in present:                       # on the chip already at this step: not planned here
            continue
        if layer is None or not layer.outline:
            continue
        st.outlines[uid] = [planned_outline(layer.outline, entry)]
        st.located[uid] = {"how": "planned", "score": None}
    if st.plan and st.twisted_how in ("", PLAN_HOW):
        st.twisted = twisted_region(spec, st.outlines)
        st.twisted_how = PLAN_HOW if st.twisted else ""


def translation_of(old: Poly, new: Poly, tol: float = 1e-6) -> tuple[float, float] | None:
    """(dx, dy) when ``new`` is ``old`` moved as a whole, else None."""
    if len(old) != len(new) or not old:
        return None
    d = np.asarray(new, float) - np.asarray(old, float)
    if np.abs(d - d[0]).max() > tol * max(1.0, float(np.abs(np.asarray(old)).max())):
        return None
    return float(d[0][0]), float(d[0][1])


# ====================================================================== design frame → chip
def fit_design_to_chip(pairs: list[tuple[Poly, Poly]]) -> dict:
    """Similarity (rotation, uniform scale, translation, optional reflection) taking design-frame
    outlines to their located chip polygons (same vertex order). Returns
    {"m": 2×2, "t": 2, "mirror", "angle_deg", "scale", "rms_um"}."""
    src = np.concatenate([np.asarray(a, float) for a, _ in pairs])
    dst = np.concatenate([np.asarray(b, float) for _, b in pairs])
    best = None
    for mirror in (False, True):
        s_ = src * ([-1.0, 1.0] if mirror else [1.0, 1.0])
        ms, md = s_.mean(0), dst.mean(0)
        zs = (s_ - ms) @ [1, 1j]
        zd = (dst - md) @ [1, 1j]
        k = np.vdot(zs, zd) / np.vdot(zs, zs)
        a = float(np.angle(k))
        R = abs(k) * np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        m = R @ (np.diag([-1.0, 1.0]) if mirror else np.eye(2))
        t = md - (R @ ms)
        res = (src @ m.T + t) - dst
        rms = float(np.sqrt((res ** 2).sum(1).mean()))
        if best is None or rms < best["rms_um"]:
            best = {"m": m.tolist(), "t": t.tolist(), "mirror": mirror, "angle_deg": math.degrees(a), "scale": float(abs(k)), "rms_um": rms}
    return best


def apply_design_to_chip(T: dict, poly: Poly) -> Poly:
    m, t = np.asarray(T["m"]), np.asarray(T["t"])
    return [tuple(map(float, q)) for q in (np.asarray(poly, float) @ m.T + t)]


#: The located flakes must agree with their Flake-layout positions to this RMS (µm) before the
#: others are placed through it (program choice).
PROJECTION_MAX_RMS_UM = 3.0


def project_flakes(spec: DeviceSpec, st: FlowStep, uids: list[str] | None = None) -> dict | None:
    # (the Stage 2 panel passes ``uids`` = the layers on the chip at the step: nothing above it is projected)
    """Place every traced flake not located/drawn at this step through the design → chip similarity
    of the located ones. Only flakes placed on each other in Flake layout (``image["placed"]``)
    share one design frame, so only those take part. Returns the similarity (None when no placed
    flake is located; ``T["rejected"]`` when the located ones disagree by more than
    ``PROJECTION_MAX_RMS_UM``)."""
    pairs = []
    placed = lambda l: bool((l.image or {}).get("placed")) or not l.image     # drawn outlines (no image) share the design frame
    for uid, info in st.located.items():
        layer = spec.layer(uid)
        if info.get("how") == "located" and layer is not None and layer.outline and st.outlines.get(uid) and placed(layer):
            poly = st.outlines[uid][0]
            if len(poly) == len(layer.outline):
                pairs.append((layer.outline, poly))
    if not pairs:
        return None
    T = fit_design_to_chip(pairs) if len(pairs) > 1 else _single_pair(pairs[0])
    if T["rms_um"] > PROJECTION_MAX_RMS_UM:
        T["rejected"] = True                    # the located flakes disagree with the Flake layout: place nothing
        return T
    for layer in spec.layers:
        if uids is not None and layer.uid not in uids:
            continue
        if layer.outline and placed(layer) and st.located.get(layer.uid, {}).get("how") not in ("located", "drawn", "edited"):
            st.outlines[layer.uid] = [apply_design_to_chip(T, layer.outline)]
            st.located[layer.uid] = {"how": "projected", "score": None}
    return T


def _single_pair(pair) -> dict:
    return fit_design_to_chip([pair])


# ====================================================================== one shape everywhere
#: Chip outlines that are the traced border moved (vertex for vertex): a reshape of either one is
#: carried to the other (drawn outlines and wand traces on a chip image are shapes of their own).
FOLLOW_HOW = ("located", "projected", "planned", "placed", "edited", "expected", "identified")


def is_rigid_move(old: Poly | None, new: Poly | None, tol: float = 1e-6) -> bool:
    """``new`` is ``old`` moved / turned / mirrored as a whole (same shape and size)."""
    if not old or not new or len(old) != len(new):
        return False
    T = fit_design_to_chip([(old, new)])
    span = max(1.0, float(np.ptp(np.asarray(old, float), axis=0).max()))
    return abs(T["scale"] - 1.0) < tol * 10 and T["rms_um"] < tol * span


def _follows(st: FlowStep, uid: str, design: Poly | None) -> bool:
    polys = st.outlines.get(uid)
    how = (st.located.get(uid) or {}).get("how")
    return bool(design and polys and len(polys[0]) == len(design) and (how in FOLLOW_HOW or uid in st.plan))


def follow_design_edit(spec: DeviceSpec, st: FlowStep, uid: str, old_design: Poly) -> bool:
    """The traced border of ``uid`` was reshaped (Flake images, Flake layout): its chip outline at
    this step takes the new shape through the design → chip similarity of the old pair (the outline
    stays where it is on the chip). Returns whether the step changed."""
    layer = spec.layer(uid)
    if layer is None or not layer.outline or not _follows(st, uid, old_design):
        return False
    T = fit_design_to_chip([(old_design, st.outlines[uid][0])])
    new = apply_design_to_chip(T, layer.outline)
    if uid in st.plan:                    # the plan's middle follows, so the planned outline is exactly ``new``
        cx, cy = geo.centroid(new)
        st.plan[uid]["cx"], st.plan[uid]["cy"] = float(cx), float(cy)
        apply_plan(spec, st)
    else:
        st.outlines[uid] = [new] + list(st.outlines[uid][1:])
        if st.twisted_how == "overlap of the device-layer outlines" and uid in device_layer_uids(spec):
            st.twisted = twisted_region(spec, st.outlines)      # the overlap follows its layers
    return True


def design_from_chip_edit(spec: DeviceSpec, st: FlowStep, uid: str, old_chip: Poly, new_chip: Poly) -> Poly | None:
    """The chip outline of ``uid`` was reshaped (EBL canvas, Draw outline window): the traced border
    (design frame) that takes the same shape, through the chip → design similarity of the old pair;
    None when the outline is not the traced border moved."""
    layer = spec.layer(uid)
    if layer is None or not layer.outline or not old_chip or len(old_chip) != len(layer.outline):
        return None
    how = (st.located.get(uid) or {}).get("how")
    if how not in FOLLOW_HOW and uid not in st.plan:
        return None
    T = fit_design_to_chip([(old_chip, layer.outline)])
    return [list(p) for p in apply_design_to_chip(T, new_chip)]


# ====================================================================== chip → Flake layout
#: Located outlines that still carry the traced border's vertices (one per design vertex, same order).
IDENTIFIED_HOW = ("located", "edited", "placed")


def _rigid(design: Poly, chip: Poly) -> tuple[np.ndarray, np.ndarray]:
    """Rotation (+ reflection) and translation taking a traced border onto its chip outline; the
    scale is kept at 1 (the traced size is the flake's size)."""
    T = fit_design_to_chip([(design, chip)])
    a = math.radians(T["angle_deg"])
    m = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ (np.diag([-1.0, 1.0]) if T["mirror"] else np.eye(2))
    src, dst = np.asarray(design, float), np.asarray(chip, float)
    return m, dst.mean(0) - m @ src.mean(0)


def identified_flakes(spec: DeviceSpec, st: FlowStep) -> list[str]:
    """Flakes of the step found on the chip whose outline is still the traced border moved (bottom → top)."""
    out = []
    for layer in spec.layers:
        info, polys = st.located.get(layer.uid) or {}, st.outlines.get(layer.uid)
        if info.get("how") in IDENTIFIED_HOW and layer.outline and polys and len(polys[0]) == len(layer.outline):
            out.append(layer.uid)
    return out


def _image_after(image: dict, m: np.ndarray, t: np.ndarray) -> dict:
    """``image`` placement (px → design µm, ``canvas.image_transform``) followed by x ↦ m·x + t."""
    s, a = float(image.get("um_per_px") or 0.0), math.radians(float(image.get("angle_deg", 0.0)))
    mx = -1.0 if image.get("mirror") else 1.0
    c, sn = math.cos(a) * s, math.sin(a) * s
    M = m @ np.array([[c * mx, sn], [sn * mx, -c]])
    t2 = m @ np.array([float(image.get("x", 0.0)), float(image.get("y", 0.0))]) + t
    sn2, c2 = M[0, 1], -M[1, 1]
    mirror = (M[0, 0] * c2 + M[1, 0] * sn2) < 0
    out = dict(image)
    out.update({"angle_deg": math.degrees(math.atan2(sn2, c2)), "x": float(t2[0]), "y": float(t2[1]), "mirror": bool(mirror), "placed": True})
    return out


# ====================================================================== twist of the device layers (user, 2026-11-22)
def layout_turns(spec: DeviceSpec) -> dict:
    """Turn (°) of traced borders that have no image, kept with the device (an image's own angle is the turn otherwise)."""
    return spec.stage2.setdefault("layout_turns", {})


def border_turn(layer, spec: DeviceSpec | None = None) -> float:
    """How far ``layer``'s traced border is turned from the way it lies in its picture (counter-clockwise, °): its image's
    angle in the Flake-layout frame; without an image, the turn kept in ``layout_turns`` (0 = as traced)."""
    img = layer.image or {}
    if img.get("um_per_px"):
        return float(img.get("angle_deg", 0.0))
    return float(((spec.stage2.get("layout_turns") or {}) if spec is not None else {}).get(layer.uid, 0.0))


def turn_layer(layer, deg: float, spec: DeviceSpec | None = None) -> None:
    """Turn ``layer``'s traced border by ``deg``° about its middle; its image turns with it (else the kept turn)."""
    if not layer.outline:
        return
    a = math.radians(deg)
    m = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    ctr = np.asarray(geo.centroid(layer.outline), float)
    t = ctr - m @ ctr
    layer.outline = [[float(x), float(y)] for x, y in np.asarray(layer.outline, float) @ m.T + t]
    if (layer.image or {}).get("um_per_px"):
        layer.image = _image_after(layer.image, m, t)
    else:
        if spec is not None:
            layout_turns(spec)[layer.uid] = border_turn(layer, spec) + deg
        if layer.image is not None:
            layer.image["placed"] = True


def lattice_turn(layer, spec: DeviceSpec | None = None, image_angle: float | None = None) -> float:
    """Direction of the flake's crystal lattice in the Flake-layout frame (°, counter-clockwise; user, 2026-11-22): the
    border's turn plus the image's reference angle (``image["ref_angle_deg"]``: the lattice direction measured from the
    image's long side, e.g. by AFM; 0 = along it). A mirrored image reverses the reference angle. ``image_angle`` = the
    turn to evaluate at (default: the border's own)."""
    img = layer.image or {}
    turn = border_turn(layer, spec) if image_angle is None else float(image_angle)
    ref = float(img.get("ref_angle_deg") or 0.0)
    return turn + (180.0 - ref if img.get("mirror") else ref)


def twist_layer_uids(spec: DeviceSpec) -> list[str]:
    """Layers whose turn the twist sets: the device layers, and any other traced flake given a twist (relative to the
    nearest device layer in the stack, e.g. an hBN aligned to graphene for a moiré)."""
    devs = device_layer_uids(spec)
    out = list(devs)
    for layer in spec.layers[1:]:
        if layer.uid not in devs and layer.twist_deg.value is not None and layer.outline and devs:
            out.append(layer.uid)
    return out


def device_twist_targets(spec: DeviceSpec, anchor: str | None = None, ref_turn: float | None = None,
                         ref_image_angle: float | None = None) -> dict[str, float]:
    """The lattice direction (``lattice_turn``) each twist-tied traced layer must have (user, 2026-11-22): the device
    layers as their lattices lie, each turned by its twist (``twist_deg``: relative to the device layer below,
    counter-clockwise; empty = 0) — device layer k at base + Σ twists up to k; any other flake with a twist at the
    nearest device layer's direction + its twist. ``base`` keeps ``anchor`` (default: the lowest traced device layer)
    where it is, or puts the lowest one's lattice at ``ref_turn`` / its image at ``ref_image_angle``."""
    devs = [spec.layer(u) for u in device_layer_uids(spec)]
    devs = [l for l in devs if l is not None]
    offs, all_offs, acc = {}, {}, 0.0
    for i, l in enumerate(devs):
        if i:
            acc += float(l.twist_deg.value or 0.0)
        all_offs[l.uid] = acc
        if l.outline and len(l.outline) >= 3:
            offs[l.uid] = acc
    if devs:
        index = {l.uid: i for i, l in enumerate(spec.layers)}
        for uid in twist_layer_uids(spec):
            if uid in all_offs:
                continue
            layer = spec.layer(uid)
            near = min(devs, key=lambda d: (abs(index[d.uid] - index[uid]), index[d.uid] > index[uid]))
            offs[uid] = all_offs[near.uid] + float(layer.twist_deg.value or 0.0)
    if not offs:
        return {}
    first = next((u for u in offs if u in all_offs), next(iter(offs)))
    if ref_image_angle is not None:
        base = lattice_turn(spec.layer(first), spec, ref_image_angle) - offs[first]
    elif ref_turn is not None:
        base = float(ref_turn) - offs[first]
    else:
        a = anchor if anchor in offs else first
        base = lattice_turn(spec.layer(a), spec) - offs[a]
    return {u: base + o for u, o in offs.items()}


def apply_device_twist(spec: DeviceSpec, anchor: str | None = None, skip=(), ref_turn: float | None = None,
                       ref_image_angle: float | None = None) -> dict[str, float]:
    """Turn the twist-tied traced layers (borders and images, about their middles) so their lattices lie at
    ``device_twist_targets``; layers in ``skip`` (on the chip: their place comes from Stage 2) are left alone. Returns
    uid → the turn applied (°)."""
    out = {}
    for u, target in device_twist_targets(spec, anchor, ref_turn, ref_image_angle).items():
        if u in skip:
            continue
        layer = spec.layer(u)
        d = math.remainder(target - lattice_turn(layer, spec), 360.0)
        if abs(d) > 1e-6:
            turn_layer(layer, d, spec)
            out[u] = d
    return out


def orientation_from_chip(spec: DeviceSpec, st: FlowStep, key: str = "") -> dict | None:
    """The flakes found on the chip at this step → their relative positions and orientations in the
    design frame (Flake layout, the Structure tab's 3D stack).

    Needs two or more identified flakes. The reference is the lowest identified flake already placed
    in Flake layout (else the lowest identified one): it stays where it is; every other identified
    flake is moved and turned (rigidly — its traced shape and size are kept) so that it sits relative
    to the reference as on the chip; its image follows and counts as placed. Flakes not identified
    keep their positions relative to the reference. Returns the record also stored in
    ``spec.stage2["orientation"]`` (None when fewer than two flakes are identified)."""
    uids = identified_flakes(spec, st)
    if len(uids) < 2:
        return None
    placed = [u for u in uids if (spec.layer(u).image or {}).get("placed") or not spec.layer(u).image]
    ref = (placed or uids)[0]
    m0, t0 = _rigid(spec.layer(ref).outline, st.outlines[ref][0])
    inv = np.linalg.inv(m0)
    layers = {}
    for uid in uids:
        layer = spec.layer(uid)
        mi, ti = _rigid(layer.outline, st.outlines[uid][0])
        m, t = inv @ mi, inv @ (ti - t0)                # design → design: T0⁻¹ ∘ Ti
        turned = math.degrees(math.atan2(m[1, 0], m[0, 0]))
        mirrored = bool(np.linalg.det(m) < 0)
        pts = np.asarray(layer.outline, float)
        new = pts @ m.T + t
        moved = float(np.linalg.norm(new.mean(0) - pts.mean(0)))
        changed = uid != ref and (moved > 1e-3 or abs(turned) > 1e-3 or mirrored)
        if changed:
            layer.outline = [[float(x), float(y)] for x, y in new]
            if layer.image and layer.image.get("um_per_px"):
                layer.image = _image_after(layer.image, m, t)
        layers[uid] = {"turned_deg": 0.0 if uid == ref else turned, "moved_um": 0.0 if uid == ref else moved,
                       "mirrored": mirrored and uid != ref, "changed": changed}
    record = {"step": key, "reference": ref, "layers": layers}
    spec.stage2["orientation"] = record
    return record


# ====================================================================== generate
def params_for(st: FlowStep, config: LabConfig) -> fg.FingerParams:
    return fg.FingerParams.from_config(config, st.overrides)


def _array_of(flow: Flow, key: str | None = None) -> fg.FingerArray | None:
    """The finger array; at step ``key`` where it was found written (Locate the fingers), moved there."""
    st = flow.steps.get("hall_bars")
    if st is None or not st.array:
        return None
    arr = fg.FingerArray.from_json(st.array)
    off = pattern_offset(flow, key, "hall_bars") if key else None
    if off:
        (cx, cy), = move_points([arr.center], off)
        arr = fg.FingerArray((float(cx), float(cy)), arr.angle_deg + off["angle"], arr.n, arr.params)
    return arr


# ====================================================================== patterns as written (found at a later step)
#: Which earlier pattern a step can look for in its images (user, 2026-11-20): the fingers at the contact-gate step, the
#: contact gate at the electrodes step.
LOCATABLE = {"contact_gate": ("hall_bars",), "electrodes": ("contact_gate",)}
PATTERN_TITLES = {"hall_bars": "fingers", "contact_gate": "contact gate"}


def move_points(points, off: dict) -> list[tuple[float, float]]:
    """Points moved as a written pattern was found: turned ``angle`` about (cx, cy), then shifted (dx, dy)."""
    a = math.radians(off.get("angle", 0.0))
    ca, sa = math.cos(a), math.sin(a)
    cx, cy = off.get("cx", 0.0), off.get("cy", 0.0)
    return [(cx + (x - cx) * ca - (y - cy) * sa + off.get("dx", 0.0), cy + (x - cx) * sa + (y - cy) * ca + off.get("dy", 0.0))
            for x, y in points]


def pattern_offset(flow: Flow, key: str | None, source: str) -> dict | None:
    """Where step ``source``'s pattern was found written, as seen by step ``key``: the latest step from ``key`` back (process
    order, after ``source``) that located it; None = as designed."""
    order = flow.order
    if key not in order or source not in order:
        return None
    i, j = order.index(key), order.index(source)
    for k in reversed(order[j + 1:i + 1]):
        s_ = flow.steps.get(k)
        if s_ is not None and s_.found_patterns.get(source):
            r = s_.found_patterns[source]
            return None if r.get("as_designed") else r     # "Use as designed": the design is where it is (user, 2026-11-20)
    return None


def pattern_shapes(flow: Flow, key: str, source: str) -> dict[str, list[Poly]]:
    """Step ``source``'s shapes as step ``key`` sees them: where they were found written, else as designed."""
    st = flow.steps.get(source)
    if st is None:
        return {}
    off = pattern_offset(flow, key, source)
    if not off:
        return st.shapes
    return {purpose: [move_points(q, off) for q in polys] for purpose, polys in st.shapes.items()}


def locate_written(flow: Flow, key: str, source: str, images: list) -> dict:
    """Find step ``source``'s written pattern in step ``key``'s aligned ``images`` [(objective, image, Similarity)] —
    the finest image that holds all of it — and keep where it lies (``FlowStep.found_patterns``). Raises ValueError."""
    from . import registration
    src = flow.steps.get(source)
    polys = [q for polys in (src.shapes.values() if src else []) for q in polys]
    if not polys:
        raise ValueError(f"The {PATTERN_TITLES.get(source, source)} are not generated (or drawn) yet.")
    xs = [q[0] for p in polys for q in p]
    ys = [q[1] for p in polys for q in p]
    box = [(min(xs), min(ys)), (max(xs), min(ys)), (max(xs), max(ys)), (min(xs), max(ys))]
    errors = []
    for obj, img, sim in sorted(images, key=lambda t: t[2].scale):
        h, w = img.shape[:2]
        frame = [tuple(map(float, q)) for q in sim.apply([(0, 0), (w, 0), (w, h), (0, h)])]
        if not all(geo.point_in_poly(x, y, frame) for x, y in box):
            continue
        try:
            r = registration.locate_pattern(img, sim, polys)
        except ValueError as exc:
            errors.append(f"{obj}: {exc}")
            continue
        r["image"] = obj
        flow.step(key).found_patterns[source] = r
        return r
    raise ValueError("; ".join(errors) or "No aligned image of this step holds the whole pattern.")


def generate(spec: DeviceSpec, flow: Flow, key: str, config: LabConfig, bondpads: BondPads | None,
             group: str | None = None, run_check: bool = True) -> FlowStep:
    """Draw step ``key``'s pattern into its :class:`FlowStep` (shapes, notes, issues). Raises
    ValueError with a message when it cannot (nothing is changed to make it fit). For the electrodes,
    ``group`` (an :data:`ELECTRODE_GROUPS` key) draws that group only, keeping the others; None draws all."""
    if not ebl_steps.generated(key, flow.order):
        if key in ebl_steps.GR_STEPS:
            raise ValueError(f"'{STEPS[key].name}' is generated in the graphene workflow with a metal top gate written before the "
                             "Hall-bar etch (the lab's MATTG process); this device's steps are different: draw its pattern by hand "
                             "with the Draw button, then Check and Export GDS.")
        raise ValueError(f"'{STEPS[key].name}' has no generator yet (it comes once the lab's designs for it are learned): "
                         "draw its pattern by hand with the Draw button, then Check and Export GDS.")
    if key == "metal_bottom_gate" or (key in ebl_steps.GR_STEPS and ebl_steps.gr_workflow(flow.order)):
        return _generate_gr(spec, flow, key, config, bondpads, group, run_check)
    st = flow.step(key)
    if key != "electrodes":
        st.notes, st.routes = [], []
    p = params_for(st, config)
    if key == "hall_bars":
        region = st.twisted or twisted_region(spec, st.outlines)
        if not region:
            raise ValueError("No twisted region at this step: locate the flakes (both device-layer halves) or draw the region.")
        bbn = spec.by_role("bottom_hbn")
        bbn_polys = st.outlines.get(bbn.uid) if bbn is not None else None
        if bbn_polys and p.bbn_margin is None:
            raise MissingValues([MissingItem("preset:fingers.bbn_margin_um", "Finger ends inside the bottom hBN by", "µm",
                                             hint="Each finger column runs as far as the bottom hBN allows, ending this far inside "
                                                  "its boundary (saved as a preset, editable in Preset dimensions).")])
        if not st.twisted:
            st.twisted, st.twisted_how = region, "overlap of the device-layer outlines"
        avoid = defect_region(flow, key, config)
        res = fg.fit_finger_array(region, p, st.fixed_angle, st.max_pairs)
        avoid_notes = []
        if avoid is not None:
            # bubbles / cracks (user, 2026-11-20): the array off as many as it can while as many finger pairs fit
            reg0 = geo.regions(region).merged()

            def fit_without(r):
                clean = geo.to_polys((reg0 - r).merged())
                try:
                    return fg.fit_finger_array(clean, p, st.fixed_angle, st.max_pairs) if clean else None
                except ValueError:
                    return None
            near = [(d, r) for d, r in defect_pieces(flow, key, config) if not (r & reg0).is_empty()]
            if near:
                best = fit_without(avoid)
                skipped = []
                if best is None or best.array.n < res.array.n:   # one at a time
                    kept, best = kdb.Region(), None
                    for d, r in near:
                        trial = fit_without((kept + r).merged())
                        if trial is not None and trial.array.n >= res.array.n:
                            kept, best = (kept + r).merged(), trial
                        else:
                            skipped.append(d)
                if best is not None:
                    res = best
                avoid_notes.append("The finger array keeps off the bubbles and cracks on the twisted region" + (
                    f", but for {len(skipped)} (off them, fewer finger pairs fit: {_kinds_text(skipped)}; see the canvas)."
                    if skipped else "."))
        arr = res.array
        length_notes = []
        if bbn_polys:
            # each finger as long as it can be on its own (user, 2026-11-20: they need not be the same length)
            lengths, length_notes = fg.fit_finger_lengths(arr, bbn_polys, p.bbn_margin)
            per = dict(lengths["fingers"])
            if avoid is not None:
                # first bend the fingers round the bubbles / cracks (user, 2026-11-24: route round them, the neighbours
                # moving aside too, at a gentle angle); what still lies across one stops before it
                arr.params.lengths = dict(per)
                bend_notes = []
                max_bend = config.preset("fingers.max_bend_deg")
                if max_bend:
                    spacing = config.value("ebl.electrode_spacing_target_um") or config.value("ebl.contact_spacing_min_um") \
                        or (p.pitch - p.width)
                    bends, bend_notes = fg.fit_bends(arr, avoid, float(spacing), float(max_bend),
                                                     _straight_to(arr, region, p))
                    arr.params.bends = bends or None
                avoid_notes += bend_notes
                # each finger ends before a bubble / crack if that still leaves room
                clean, _n = fg.fit_finger_lengths(arr, bbn_polys, p.bbn_margin, avoid=avoid)
                shortened, kept = [], []
                for k, L in per.items():
                    Lc = clean["fingers"].get(k)
                    if Lc is not None and Lc < L - 1e-9:
                        if Lc >= p.land_from_tip + p.width:
                            per[k] = Lc
                            shortened.append(k)
                        else:
                            kept.append(k)
                if shortened:
                    avoid_notes.append(f"{len(shortened)} finger(s) end before a bubble / crack ({_finger_names(shortened)}).")
                if kept:
                    avoid_notes.append(f"{len(kept)} finger(s) cross a bubble / crack: ending before it leaves no room for the "
                                       f"electrodes, so they run on ({_finger_names(kept)}).")
            arr.params.lengths = per
            col_max = {c: max((v for k, v in per.items() if k.startswith(c + ":")), default=None) for c in ("top", "bottom")}
            arr.params.length_top, arr.params.length_bottom = col_max["top"], col_max["bottom"]
            short = [k for k, v in per.items() if v < p.land_from_tip]
            if short:
                length_notes.append(f"{len(short)} finger(s) shorter than where the electrodes land ({p.land_from_tip:g} µm from "
                                    f"the tip): they land on the far ends ({_finger_names(short)}).")
            rng = {c: [v for k, v in per.items() if k.startswith(c + ":")] for c in ("top", "bottom")}
            how = ("each finger as long as the bottom hBN allows, ending " + f"{p.bbn_margin:g} µm inside it: "
                   + ", ".join(f"{c} {min(v):.2f}–{max(v):.2f} µm" if v and max(v) - min(v) > 1e-6 else f"{c} {v[0]:.2f} µm"
                               for c, v in rng.items() if v))
        else:
            how = f"{p.length:g} µm long (preset; locate the bottom hBN to make each column as long as it allows)"
        st.array = arr.to_json()
        fs = arr.fingers()
        st.shapes = {"prepattern_contacts": [f.polygon for f in fs]}
        st.notes = [f"{arr.n} finger pairs fit on the twisted region ({2 * arr.n} fingers), array axis {arr.angle_deg:.2f}°, "
                    f"centre ({arr.center[0]:.2f}, {arr.center[1]:.2f}) µm, smallest margin {res.margin_um:.2f} µm.",
                    f"Finger {p.width:g} µm wide, pitch {p.pitch:g} µm, gap {p.gap:g} µm; straight {p.straight:g} µm, then fanned "
                    f"at the angle that gives {p.far_pitch:g} µm pitch at {p.length:g} µm (a longer finger keeps spreading); "
                    f"{how}."] + res.notes + length_notes + avoid_notes
    else:
        arr = _array_of(flow, key)
        if arr is None and key == "contact_gate":
            raise ValueError("Generate the Hall bars (finger array) step first: the other patterns are placed relative to it.")
        if arr is not None:
            fitted = {a: getattr(arr.params, a) for a in fg.FingerParams.FITTED}
            arr.params = p
            # keep the finger geometry of the Hall-bar step; this step's own parameters change only its own shapes
            hb = params_for(flow.step("hall_bars"), config)
            for attr in ("width", "pitch", "gap", "straight", "length", "far_pitch", "far_width"):
                setattr(arr.params, attr, getattr(hb, attr))
            for attr, v in fitted.items():                 # the finger lengths fitted to the bottom hBN
                setattr(arr.params, attr, v)
        if key == "contact_gate":
            hbn = hbn_under(spec, key)
            hbn_polys = st.outlines.get(hbn.uid) if hbn is not None else None
            # the comb also lies on the bottom hBN (user, 2026-11-22: a lead over the middle hBN where it reaches past the
            # bottom hBN sat on bare back-gate graphite — only the thin middle hBN between them, a gate leak; and a step edge)
            bottom = bottom_hbn_under(spec, st, hbn)
            if hbn_polys and bottom:
                both = geo.to_polys((geo.regions(hbn_polys).merged() & geo.regions(bottom).merged()).merged())
                hbn_polys = both or hbn_polys
            if hbn_polys and p.cg_hbn_margin is None:
                raise MissingValues([MissingItem("preset:cg.hbn_margin_um", "Contact gate inside its hBN by", "µm",
                                                 hint="The whole contact gate stays this far inside the hBN it is written on (saved as a "
                                                      "preset, editable in Preset dimensions).")])
            tmd_polys = tmd_outlines(spec, st)
            if tmd_polys and p.cg_tmd_gap is None:
                raise MissingValues([MissingItem("preset:cg.bus_tmd_gap_um", "Contact-gate bus from the TMD by", "µm",
                                                 hint="The bus joining the teeth runs this far from the TMD (both device layers); each "
                                                      "column's teeth are as short as that allows (saved as a preset, editable in Preset "
                                                      "dimensions).")])
            keepout = fg.tmd_keepout(tmd_polys, p.cg_tmd_gap)
            leave_sd = not GATE_SOURCE_DRAIN and not has_source_drain(spec)   # every finger gated (user, 2026-11-22)
            avoid_note = []
            wmin = config.value("ebl.contact_width_min_um")

            away = _top_gate_keepaway(spec, flow, key, st, config)     # the bus leads go where the top gate is not

            def fits(av):
                try:
                    return fg.fit_contact_gate(arr, hbn_polys, p.cg_hbn_margin, leave_sd, min_width=wmin, keepout=keepout, avoid=av,
                                               away=away)
                except ValueError:
                    return None
            pieces = defect_pieces(flow, key, config)
            avoid = None
            if pieces:                                 # bubbles / cracks (user, 2026-11-20): the comb keeps off as many as it can
                every = kdb.Region()
                for _d, r in pieces:
                    every = (every + r).merged()
                skipped = []
                if fits(every) is not None:
                    avoid = every
                else:                                  # one at a time: each kept if a comb still fits round it
                    avoid = kdb.Region()
                    for d, r in pieces:
                        trial = (avoid + r).merged()
                        if fits(trial) is not None:
                            avoid = trial
                        else:
                            skipped.append(d)
                avoid_note = ["The comb and its bus leads keep off the bubbles and cracks" + (
                    f", but for {len(skipped)} it cannot fit round ({_kinds_text(skipped)}; see the canvas)." if skipped else ".")]
            layout, cg_notes = fg.fit_contact_gate(arr, hbn_polys, p.cg_hbn_margin, leave_sd, min_width=wmin, keepout=keepout,
                                                   avoid=avoid, away=away)
            if away is not None and layout["dirs"].get("top") == layout["dirs"].get("bottom"):
                cg_notes = cg_notes + ["Both bus leads go to the same side, away from the top gate (their electrodes must not "
                                       "land under it or its hBN)."]
            cg_notes = cg_notes + avoid_note
            st.comb = layout
            comb = fg.contact_gate_comb(arr, skip=layout["skip"], dirs=layout["dirs"], extension=layout["extension"],
                                        n_skip=layout.get("n_skip", 1), tooth=layout.get("tooth"))
            comb = fg.apply_trim(arr, comb, layout, hbn_polys, avoid)
            # each bus led on, slightly turned, to the far corner of its hBN (opposite corners for the two columns): a stretch
            # of bus outside where the top hBN goes, for the electrodes (user, 2026-11-20)
            spacing = config.value("ebl.contact_spacing_min_um") or 0.0
            lead_keepout = keepout if avoid is None or avoid.is_empty() else ((keepout + avoid).merged() if keepout is not None
                                                                                else avoid)
            comb, reach = fg.extend_buses(arr, comb, layout, hbn_polys, p.cg_hbn_margin, lead_keepout, float(spacing),
                                          min_width=config.value("ebl.contact_width_min_um"))
            layout["reach"] = {c: list(q[:2]) for c, q in reach.items()}
            layout["lead_width"] = {c: q[2] for c, q in reach.items()}
            st.comb = layout
            st.shapes = {"contact_gates": [c["polygon"] for c in comb.values()]}
            sd = ""
            if leave_sd:
                k = layout.get("n_skip", 1)
                sd = (" No source / drain in the stack: the " + " and the ".join(
                    f"{'left' if (layout['skip'][c] == 'first') else 'right'}-most {k if k > 1 else ''} {c} finger{'s' if k > 1 else ''}".replace("  ", " ")
                    for c in ("top", "bottom")) + " are left ungated (source and drain).")
            teeth = ", ".join(f"{c} {v['tooth']:.2f} µm" for c, v in comb.items())
            how_long = (f"teeth {teeth} long from the tips (as short as puts the bus {p.cg_tmd_gap:g} µm from the TMD)" if keepout is not None
                        else f"teeth {p.cg_tooth:g} µm long from the tips (preset; locate the TMD to bring the bus close to it)")
            long_teeth = [c for c, v in comb.items() if v["tooth"] > arr.params.straight_of(c) + 1e-9]
            if long_teeth:
                cg_notes = cg_notes + [f"The {' and '.join(long_teeth)} teeth reach past the straight part of the fingers "
                                       f"({arr.params.straight:g} µm): the TMD reaches far out there — check the comb on the fanned fingers."]
            if reach:
                tbn = spec.by_role("top_hbn") or next((l for l in spec.layers if l.function == "top_gate_dielectric"), None)
                tb = next((flow.steps[k].outlines.get(tbn.uid) for k in reversed(flow.order)
                           if tbn is not None and flow.steps.get(k) and flow.steps[k].outlines.get(tbn.uid)), None)
                under = [c for c, q in reach.items() if tb and any(geo.point_in_poly(q[0], q[1], poly) for poly in tb)]
                cg_notes = cg_notes + [
                    "Bus led on to the far corners of " + (hbn.label if hbn is not None else "its hBN") + ", "
                    + ", ".join(f"{c} to ({q[0]:.1f}, {q[1]:.1f})" + (f", {p.cg_bus_width:g} µm wide except where tight (down to {q[2]:.2f} µm)" if q[2] < p.cg_bus_width - 1e-6 else "")
                                for c, q in reach.items())
                    + f" ({p.cg_hbn_margin:g} µm inside it), so the electrodes can land outside the top hBN"
                    + (f"; the {' and '.join(under)} end lies under {tbn.label} as planned — move it" if under else "") + "."]
            st.notes = [f"Contact-gate comb: {sum(len(c['gated']) for c in comb.values())} teeth, {how_long}; "
                        f"bus {p.cg_bus_width:g} µm wide behind the teeth, leading out "
                        + ", ".join(f"{c} {'+u' if layout['dirs'][c] > 0 else '−u'} {layout['extension'][c]:g} µm" for c in comb)
                        + (f"; on {hbn.label}" + (f", ≥ {p.cg_hbn_margin:g} µm inside it" if hbn_polys else " (not located: not checked)")
                           if hbn is not None else "") + "." + sd] + cg_notes
        elif key == "electrodes":
            if bondpads is None:
                raise ValueError("Choose the bond-pad preset first (the electrodes end on its leads).")
            present = electrode_groups(spec)
            if group is not None and group not in present:
                raise ValueError(f"The stack has no layer for the {ELECTRODE_GROUPS[group][0].lower()}.")
            if not present:
                raise ValueError("Nothing to connect: the stack has no Hall-bar contacts, contact gate or gate.")
            landing = config.preset("electrodes.pad_landing_um")
            if landing is None:
                ends = bondpads.pad_ends()
                about = ""
                if ends:
                    wd = sorted(e["width"] for e in ends)[len(ends) // 2]
                    gap = min((math.dist(a["mid"], b["mid"]) for i, a in enumerate(ends) for b in ends[i + 1:]), default=0.0)
                    about = f" On '{bondpads.name}' the leads end {wd:.3g} µm wide, their ends {gap:.3g} µm apart at the closest."
                raise MissingValues([MissingItem("preset:electrodes.pad_landing_um", "Landing square on the bond-pad lead", "µm",
                                                 hint="Each electrode ends in a square this wide, centred on the end of its "
                                                      "bond-pad lead (half of it over the lead) for a good contact; saved as a "
                                                      "preset, editable in Preset dimensions." + about)])
            if debris_at(flow, key) and config.value("ebl.defect_clearance_um") is None:
                config.require("ebl.defect_clearance_um")      # how far from bubbles, cracks, stray flakes: asked
            if group is None:                          # all: start clean
                st.shapes, st.routes, st.group_notes = {}, [], {}
            groups = [group] if group else list(present)
            st.group_notes.pop("_router", None)
            for g in groups:
                st.group_notes.pop(g, None)
            # the gate contacts first (they need a free stretch of uncovered flake), then every lead routed round the
            # others, the gate flakes and the device (user, 2026-11-20: no crossing, no leakage)
            _route_electrodes(spec, flow, st, groups, arr, p, config, bondpads, float(landing))
            st.notes = ([f"Electrodes routed to the bond-pad leads without crossing each other, the gate flakes or the device "
                         f"(straight pieces, bent only to go round); each ends in a {float(landing):g} µm square on its lead."]
                        + st.group_notes.get("_router", [])
                        + [n for g in ELECTRODE_GROUPS for n in st.group_notes.get(g, [])])
            if group is None and not any(st.shapes.get(ELECTRODE_GROUPS[g][1]) for g in present):
                raise ValueError("\n".join(n for g in present for n in st.group_notes.get(g, [])))
    st.exported = None
    if run_check:                                      # (the auto design checks its finalists itself)
        check(spec, flow, key, config)
    return st


# ====================================================================== graphene, metal gates, 1D Hall bar (user, 2026-12-07)
#: Etch masks: no metal, so no electrode width / spacing rules and no obstacle to the electrodes.
ETCH_PURPOSES = ("board_etch", "hallbar_etch")


def gr_mode(flow: Flow) -> bool:
    """The graphene metal-gate workflow (``ebl_steps.gr_workflow``): board etch, metal top gate, Hall-bar etch, contacts."""
    return ebl_steps.gr_workflow(flow.order)


def gr_plan_owner(flow: Flow, key: str | None = None) -> str | None:
    """The step holding the Hall-bar plan step ``key`` uses: the earliest (process order, up to ``key``) that has one."""
    order = flow.order
    upto = order[:order.index(key) + 1] if key in order else order
    for k in upto:
        s_ = flow.steps.get(k)
        if s_ is not None and s_.gr and s_.gr.get("layout"):
            return k
    return None


def gr_layout(flow: Flow, key: str | None = None) -> gh.GrLayout | None:
    """The Hall-bar plan (arms, top gate, lead) as step ``key`` sees it, or None."""
    k = gr_plan_owner(flow, key)
    return gh.GrLayout.from_json(flow.steps[k].gr["layout"]) if k else None


def bottom_gate_polys(spec: DeviceSpec, flow: Flow, key: str, st: FlowStep) -> list[Poly]:
    """The bottom gate at step ``key``: the metal gate's pattern (as written, if found), else the graphite gate's outline."""
    bgs = flow.steps.get("metal_bottom_gate")
    if "metal_bottom_gate" in flow.order and bgs is not None and bgs.shapes.get("bottom_gate"):
        return pattern_shapes(flow, key, "metal_bottom_gate").get("bottom_gate", bgs.shapes["bottom_gate"])
    bg = next((l for l in spec.layers if l.function == "bottom_gate"), None)
    return list(st.outlines.get(bg.uid) or []) if bg is not None else []


def graphene_polys(spec: DeviceSpec, st: FlowStep) -> list[Poly]:
    """Every device-layer outline at the step (the graphene the top-gate lead must leave before it steps off the stack)."""
    return [q for l in spec.layers if l.function == "device_layer" for q in (st.outlines.get(l.uid) or [])]


def flakes_on_chip(spec: DeviceSpec, st: FlowStep, key: str, config: LabConfig) -> tuple[list[Poly], list[str]]:
    """Outlines of the flakes on the chip at step ``key`` (not the metal): (polygons, labels not located)."""
    present = set(present_layers(spec, key))
    polys, missing = [], []
    for l in spec.layers[1:]:
        if l.uid not in present or ebl_steps.is_metal(l, config):
            continue
        out = st.outlines.get(l.uid)
        how = (st.located.get(l.uid) or {}).get("how")
        if out and how not in NOT_ON_CHIP_HOW:
            polys += [list(map(tuple, q)) for q in out]
        else:
            missing.append(l.label)
    return polys, missing


def _gr_max_probes(spec: DeviceSpec, st: FlowStep, bondpads: BondPads | None) -> tuple[int | None, str]:
    """Probe arms at most: the step's own limit (Pairs at most), else what the bond-pad leads can take (two electrodes per
    probe arm, one each for source, drain and every gate)."""
    if st.max_pairs:
        return int(st.max_pairs), f"at most {st.max_pairs} (your limit)"
    if bondpads is None:
        return None, ""
    leads = len(bondpads.pad_ends())
    gates = sum(1 for l in spec.layers if l.function in ("top_gate", "bottom_gate"))
    n = (leads - 2 - gates) // 2
    return (n, f"at most {n}: the {leads} bond-pad leads take 2 per probe arm + source, drain and {gates} gate(s)") if n > 0 else (None, "")


def gr_fit(spec: DeviceSpec, flow: Flow, key: str, config: LabConfig, bondpads: BondPads | None) -> gh.GrLayout:
    """Fit the Hall-bar plan at step ``key`` and keep it there (``FlowStep.gr["layout"]``)."""
    st = flow.step(key)
    gp = gh.GrParams.from_config(config, ("twisted_margin", "tg_exit_clearance"))
    twisted = st.twisted or twisted_region(spec, st.outlines)
    if not twisted:
        raise ValueError("No twisted region at this step: load the LUT image (50x or 100x) in this step's card and find or draw "
                         "the twisted region on it (Twisted region on the LUT image…), or locate the graphene layers (their "
                         "overlap is the twisted region), or draw it on the canvas.")
    if not st.twisted:
        st.twisted, st.twisted_how = twisted, TWISTED_AUTO
    bgp = bottom_gate_polys(spec, flow, key, st)
    if not bgp:
        raise ValueError("No bottom gate at this step: generate the Metal bottom gate step first (or locate the graphite bottom "
                         "gate). The Hall bar runs along it.")
    reg = defect_region(flow, key, config)
    avoid = geo.to_polys(reg) if reg is not None else None
    cap, why = _gr_max_probes(spec, st, bondpads)
    lay = gh.fit_hall_bar(twisted, bgp, gp, avoid, cap)
    if why and cap is not None and len(lay.probes) == cap:
        lay.notes.append(f"Probe arms {why}.")
    gr_polys = graphene_polys(spec, st)
    gh.plan_top_gate(lay, gr_polys + [list(map(tuple, q)) for q in twisted], gp, bgp)
    if not gr_polys:
        lay.notes.append("No graphene layer located at this step: the top-gate lead runs out of the twisted region only — locate "
                         "the graphene layers so it also leaves every graphene flake before the stack ends.")
    st.gr = {"layout": lay.to_json()}
    return lay


def _generate_gr(spec: DeviceSpec, flow: Flow, key: str, config: LabConfig, bondpads: BondPads | None, group: str | None,
                 run_check: bool) -> FlowStep:
    st = flow.step(key)
    st.notes, st.routes = [], ([] if key not in ("contacts", "electrodes") else st.routes)
    if key == "metal_bottom_gate":
        data = gh.builtin_bottom_gate()
        sx, sy = bondpads.site if bondpads is not None else (0.0, 0.0)
        st.shapes = {"bottom_gate": [[(x + sx, y + sy) for x, y in q] for q in data["polygons"]]}
        ce = data["contact_end"]
        st.gr = {"contact_end": [ce[0] + sx, ce[1] + sy], "contact_dir": list(data["contact_dir"])}
        st.notes = [f"{data['name']}: {data['source']}, placed on the bond-pad site ({sx:g}, {sy:g}) µm"
                    + ("" if bondpads is not None else " (no bond-pad preset chosen: at the chip origin)") + ". Its electrode lands on "
                    "the wide end (Hall-bar contacts step)."]
    elif key in ("contacts", "electrodes"):
        _gr_contacts(spec, flow, key, config, bondpads, group)
    else:
        owner = gr_plan_owner(flow, key)
        if owner is None or owner == key:
            lay = gr_fit(spec, flow, key, config, bondpads)
            plan_note = []
        else:
            lay = gr_layout(flow, key)
            plan_note = [f"The Hall-bar plan of the {STEPS[owner].name} step (Generate there to fit it again)."]
        gp = gh.GrParams.from_config(config, ("etch_overhang",) if key == "board_etch" else ())
        fr = lay.frame
        if key == "board_etch":
            flakes, missing = flakes_on_chip(spec, st, key, config)
            strays = [[tuple(q) for q in d["polygon"]] for d in debris_at(flow, key)
                      if d.get("kind") == "flake" and len(d.get("polygon") or []) >= 3]
            from_lut = [[tuple(q) for q in p] for p in ((st.lut or {}).get("stack") or [])]
            if from_lut:                                  # the stack as the LUT image shows it (no flake need be located)
                flakes = flakes + from_lut
            reg = gh.board_etch(lay, flakes, strays, gp)
            st.shapes = {"board_etch": geo.to_polys(reg)}
            st.notes = [f"Board etch: every flake on the chip at this step{' and ' + str(len(strays)) + ' stray flake(s)' if strays else ''}, "
                        f"{gp.etch_overhang:g} µm past its edge (ebl.etch_mask_overhang_um), but the kept window: the Hall-bar square "
                        f"({gp.square_beyond_kept:g} µm inside it) and a {gp.kept_around_lead:g} µm strip round the top-gate lead."]
            if from_lut:
                st.notes.append(f"The stack's outline from the {st.lut.get('objective', '')} LUT image is etched too (every flake "
                                "in it, located or not; outside that image's field only the located flakes).")
            elif missing:
                st.notes.append(f"Not located at this step, so not etched by design: {', '.join(missing)} — locate them "
                                "(or load the LUT image: the stack's outline is taken from it).")
        elif key == "metal_top_gate":
            st.shapes = {"top_gate": fr.polys_chip(gh.top_gate_region(lay, gp))}
            a, b = lay.tg_band
            st.notes = [f"Metal top gate: {b - a:.2f} µm wide along the channel, {lay.tg_u[1] - lay.tg_u[0]:.1f} µm long, and its lead."]
        elif key == "stack_etch":
            st.shapes = {"hallbar_etch": fr.polys_chip(gh.hallbar_etch(lay, gp))}
            st.notes = [f"Hall-bar etch: the square round the arms and the top gate ({gp.square_margin:g} µm "
                        f"past them) but the {len(lay.strips)} arms; the top gate protects the channel under it."]
        st.notes = st.notes + plan_note + list(lay.notes)
    st.exported = None
    if run_check:
        check(spec, flow, key, config)
    return st


def gr_plan_shapes(flow: Flow, key: str, config: LabConfig) -> dict[str, list[Poly]]:
    """The Hall-bar plan step ``key`` uses, for the canvas (chip µm): arms, top gate, kept window."""
    lay = gr_layout(flow, key)
    if lay is None:
        return {}
    try:
        gp = gh.GrParams.from_config(config)
    except MissingValues:
        return {}
    fr = lay.frame
    return {"arms": fr.polys_chip(gh.arms_region(lay, gp)), "top gate": fr.polys_chip(gh.top_gate_region(lay, gp)),
            "kept window": fr.polys_chip(gh.kept_region(lay, gp))}


def _gr_contacts(spec: DeviceSpec, flow: Flow, key: str, config: LabConfig, bondpads: BondPads | None, group: str | None) -> None:
    """The Hall-bar contacts (1D edge contacts on the arm ends) and the gate electrodes, routed to the bond-pad leads."""
    st = flow.step(key)
    if bondpads is None:
        raise ValueError("Choose the bond-pad preset first (the electrodes end on its leads).")
    if gr_layout(flow, key) is None:
        raise ValueError("No Hall-bar plan yet: generate the Board etch (or Metal top gate / Hall-bar etch) step first — the arms "
                         "the contacts land on are fitted there.")
    present = electrode_groups(spec)
    if group is not None and group not in present:
        raise ValueError(f"The stack has no layer for the {ELECTRODE_GROUPS[group][0].lower()}.")
    landing = config.preset("electrodes.pad_landing_um")
    if landing is None:
        raise MissingValues([MissingItem("preset:electrodes.pad_landing_um", "Landing square on the bond-pad lead", "µm",
                                         hint="Each electrode ends in a square this wide, centred on the end of its bond-pad lead.")])
    if debris_at(flow, key) and config.value("ebl.defect_clearance_um") is None:
        config.require("ebl.defect_clearance_um")
    contacts_step = key == "contacts"
    if contacts_step:                                  # one GDS purpose ("contacts"): the groups are drawn together
        st.shapes, st.routes, st.group_notes = {}, [], {}
        groups = list(present)
    else:
        if group is None:
            st.shapes, st.routes, st.group_notes = {}, [], {}
        groups = [group] if group else list(present)
    st.group_notes.pop("_router", None)
    for g in groups:
        st.group_notes.pop(g, None)
    p = params_for(st, config)
    gp = gh.GrParams.from_config(config)
    p.electrode_width = gp.electrode_width            # the lab's graphene electrodes (narrower than the finger array's)
    _route_electrodes(spec, flow, st, groups, None, p, config, bondpads, float(landing))
    st.notes = ([f"Contacts on the arm ends ({gp.contact_width:g} µm wide over the last ebl.contact_overlap_um = {gp.contact_overlap:g} µm "
                 f"of each serrated end) and the gate electrodes, routed to the bond-pad leads without crossing each other, the arms, "
                 f"the gates or the kept stack under the top-gate lead; each ends in a {float(landing):g} µm square on its lead."]
                + st.group_notes.get("_router", []) + [n for g in ELECTRODE_GROUPS for n in st.group_notes.get(g, [])])
    if contacts_step:
        merged = [q for g in present for q in st.shapes.pop(ELECTRODE_GROUPS[g][1], [])]
        st.shapes = {"contacts": merged}
    if not any(st.shapes.values()):
        raise ValueError("\n".join(n for g in present for n in st.group_notes.get(g, [])) or "No electrode could be routed.")


def _gr_terminals(spec: DeviceSpec, flow: Flow, st: FlowStep, g: str, config: LabConfig) -> tuple[list[dict], list[str]] | None:
    """The graphene workflow's terminals of group ``g`` (None: not this workflow's, use the finger / gate-flake ones)."""
    if not gr_mode(flow):
        return None
    lay = gr_layout(flow, st.key)
    if lay is None:
        return None
    gp = gh.GrParams.from_config(config)
    title = ELECTRODE_GROUPS[g][0]
    if g == "fingers":
        out = [{"name": t["name"], "group": g, "fixed": [tuple(q) for q in t["fixed"]], "start": tuple(t["start"]),
                "extra": [t["box"]], "direction": tuple(t["direction"])} for t in gh.terminals(lay, gp)
               if st.use_fingers is None or t["name"] in st.use_fingers]
        return out, [f"{title}: {len(out)} — 1D contacts on the serrated arm ends (source, drain, two per probe arm)."]
    if g == "top_gate" and "metal_top_gate" in flow.order:
        t = gh.tg_terminal(lay, gp)
        if t is None:
            raise ValueError("The top-gate plan has no lead.")
        tg = flow.steps.get("metal_top_gate")
        note = [f"{title}: on the end of the top-gate lead, {gp.tg_contact_overlap:g} µm along it (gr.tg_contact_overlap_um)."]
        if tg is None or not tg.shapes.get("top_gate"):
            note.append("The metal top gate is not generated (or drawn) yet: its electrode lands where the plan puts the lead's end.")
        return [{"name": "TG", "group": g, "fixed": [tuple(t["fixed"][0]), tuple(t["fixed"][1])], "start": tuple(t["start"]),
                 "extra": [], "direction": tuple(t["direction"])}], note
    if g == "bottom_gate" and "metal_bottom_gate" in flow.order:
        bgs = flow.steps.get("metal_bottom_gate")
        if bgs is None or not (bgs.gr or {}).get("contact_end"):
            raise ValueError("Generate the Metal bottom gate step first (its electrode lands on the gate's wide end).")
        (ex, ey), (dx, dy) = bgs.gr["contact_end"], bgs.gr["contact_dir"]
        inner = (ex - dx * gp.bg_contact_overlap, ey - dy * gp.bg_contact_overlap)
        return [{"name": "BG", "group": g, "fixed": [inner, (ex, ey)], "start": (ex, ey), "extra": [], "direction": (dx, dy)}], \
            [f"{title}: on the bottom gate's wide end, {gp.bg_contact_overlap:g} µm along it (gr.bg_contact_overlap_um)."]
    return None


def gate_surroundings(spec: DeviceSpec, flow: Flow, st: FlowStep, g: str, config: LabConfig):
    """For a gate electrode: (gate layer, its outline region, the part of it no insulating flake above covers,
    the conductors it must keep away from, the covering flakes not located). The stack decides: a flake above
    the gate covers it when it is on the chip at the electrodes step; conducting flakes above it, the fingers,
    the contact gate, the twisted region and the other electrode groups are kept clear of."""
    gate = next((l for l in spec.layers if l.function == ELECTRODE_GROUPS[g][2]), None)
    if gate is None:
        raise ValueError(f"The stack has no {ELECTRODE_GROUPS[g][2].replace('_', ' ')} layer.")
    outline = st.outlines.get(gate.uid)
    if not outline:
        raise ValueError(f"{gate.label} is not located at this step: locate it (or draw its outline) first.")
    present = set(present_layers(spec, "electrodes"))
    cover, conductors, unlocated = kdb.Region(), kdb.Region(), []
    for l in spec.layers[spec.layers.index(gate) + 1:]:
        mat = config.material(l.material) if l.material else None
        found_here = bool(st.outlines.get(l.uid)) and (st.located.get(l.uid) or {}).get("how") not in NOT_ON_CHIP_HOW
        if (l.uid not in present and not found_here) or mat is None or mat.category in ("metal", "substrate"):
            continue                                   # patterned metal comes from the steps' shapes
        out = st.outlines.get(l.uid)
        if not out:
            unlocated.append(l.label)
            continue
        (conductors if mat.conducting == "yes" else cover).insert(geo.regions(out))
    keep = conductors.merged()
    for k, other in flow.steps.items():
        for purpose, polys in (pattern_shapes(flow, "electrodes", k) if k != "electrodes" else other.shapes).items():
            if k == "electrodes" and purpose == ELECTRODE_GROUPS[g][1]:
                continue
            keep.insert(geo.regions(polys))
    twisted = st.twisted or twisted_region(spec, st.outlines)
    if twisted:
        keep.insert(geo.regions(twisted))
    for d in debris_at(flow, st.key):                               # bubbles, cracks, stray flakes: no contact on them
        if len(d.get("polygon") or []) >= 3:
            dclr = config.value("ebl.defect_clearance_um") or 0.0
            keep.insert(geo.sized(geo.region([tuple(q) for q in d["polygon"]]), float(dclr)))
    gate_reg = geo.regions(outline).merged()
    return gate, gate_reg, gate_reg - cover.merged(), keep.merged(), unlocated


def _nearest_in(polys: list[Poly], pt) -> tuple[float, float] | None:
    best, bd = None, float("inf")
    for poly in polys:
        if geo.point_in_poly(pt[0], pt[1], poly):
            return float(pt[0]), float(pt[1])
        for a, b in zip(poly, poly[1:] + poly[:1]):
            ax, ay, bx, by = a[0], a[1], b[0], b[1]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((pt[0] - ax) * dx + (pt[1] - ay) * dy) / L2))
            q = (ax + t * dx, ay + t * dy)
            d = math.dist(q, pt)
            if d < bd:
                best, bd = q, d
    return best


GATE_NET = {"top_gate": "TG", "bottom_gate": "BG"}
#: An accepted error place matches a later one within this distance (µm): a pattern moved more is checked again.
ACCEPT_TOL_UM = 0.05
#: A finger's electrode leaves along the finger for this many electrode widths before it is routed (program choice).
EXIT_STUB = 2.5
#: Extra length (µm) charged for a bond-pad lead whose landing square lies on a stray flake / bubble / crack (program choice).
PAD_ON_DEBRIS_COST = 2000.0
from .router import RELAX_NEAR_UM  # noqa: E402


def flakes_over_fingers(spec: DeviceSpec, st: FlowStep, config: LabConfig) -> tuple[list[tuple[str, list[Poly], bool]], list[str]]:
    """The flakes above the fingers' layer on the chip when the electrodes are written (top hBN, middle hBN, the device
    layers, a graphite top gate): ([(label, outline, conducting)], labels of those not located)."""
    fl = step_layer(spec, "hall_bars")
    if fl is None:
        return [], []
    present = set(present_layers(spec, "electrodes"))
    out, unlocated = [], []
    for l in spec.layers[spec.layers.index(fl) + 1:]:
        mat = config.material(l.material) if l.material else None
        if mat is None or mat.category in ("metal", "substrate"):
            continue                                   # patterned metal comes from the steps' shapes
        polys = st.outlines.get(l.uid) or []
        how = (st.located.get(l.uid) or {}).get("how")
        if l.uid not in present and not (polys and how not in NOT_ON_CHIP_HOW):
            continue                                   # not on the chip yet
        if not polys or how in NOT_ON_CHIP_HOW:
            unlocated.append(l.label)
            continue
        out.append((l.label, [list(map(tuple, q)) for q in polys], mat.conducting == "yes"))
    return out, unlocated


def finger_keepout(flakes, config: LabConfig, clearance: float) -> "kdb.Region":
    """The flakes above the fingers grown by the clearance (a conducting one by at least the contact-to-graphite rule)."""
    graphite = float(config.value("ebl.contact_to_graphite_gate_min_um") or 0.0)
    keep = kdb.Region()
    for _label, polys, conducting in flakes:
        d = max(clearance, graphite) if conducting else clearance
        keep.insert(geo.sized(geo.regions(polys).merged(), d) if d > 0 else geo.regions(polys))
    return keep.merged()


def _straight_to(arr: fg.FingerArray, twisted: list[Poly], p: fg.FingerParams) -> dict[str, float]:
    """How far from the tips each column must stay straight (bends round bubbles start beyond): past the twisted region
    and the contact-gate teeth and bus, + 1 µm."""
    out = {}
    pts = [q for poly in twisted for q in arr.to_local(poly)]
    for column, sgn in (("top", 1.0), ("bottom", -1.0)):
        reach = max([sgn * v - p.gap / 2 for _u, v in pts if sgn * v > 0], default=0.0)
        out[column] = max(reach, p.cg_tooth + p.cg_bus_width, p.min_overlap) + 1.0
    return out


def finger_landings(spec: DeviceSpec, flow: Flow, st: FlowStep, arr: fg.FingerArray, p: fg.FingerParams,
                    config: LabConfig) -> tuple[dict[str, float], list[str]]:
    """Where each Hall-bar electrode starts on its finger (distance from the tip) (user, 2026-11-20: overlap the finger a
    bit, never reach onto the top hBN): at most ``electrodes.finger_overlap_um`` back from the finger's far end, never
    nearer the tip than ``electrodes.land_from_tip_um``, and only where the electrode's metal (its width, flat end) lies
    ``electrodes.flake_clearance_um`` outside every flake above the fingers (``flakes_over_fingers``). A finger with no
    such stretch gets an electrode on its last electrode width (reported; Check flags it)."""
    from .router import wire
    title = ELECTRODE_GROUPS["fingers"][0]
    flakes, unlocated = flakes_over_fingers(spec, st, config)
    clearance = config.preset("electrodes.flake_clearance_um")
    if flakes and clearance is None:
        raise MissingValues([MissingItem("preset:electrodes.flake_clearance_um", "Electrode clearance from the flakes above the "
                                         "fingers", "µm", hint="Each Hall-bar electrode starts on its finger only where its "
                                         "metal is this far outside " + ", ".join(sorted({f[0] for f in flakes})) + " (so no "
                                         "gold lands on the top hBN); saved as a preset, editable in Preset dimensions.")])
    overlap = config.preset("electrodes.finger_overlap_um")
    w = p.electrode_width
    keep = finger_keepout(flakes, config, float(clearance or 0.0)) if flakes else kdb.Region()
    land, blocked, lengths = {}, [], []

    def clear(f, d):
        return keep.is_empty() or (wire(fg.finger_path(arr, f, d), w) & keep).is_empty()

    for f in arr.fingers():
        L = p.length_at(f.column, f.index)
        last = max(L - w, 0.0)                         # the shortest electrode: one width on the finger's end
        d0 = min(max(p.land_from_tip, L - float(overlap) if overlap else p.land_from_tip), last)
        if clear(f, d0):
            d = d0
        else:                                          # walk out to where the metal clears the flakes, then bisect
            lo, d = d0, None
            x = d0
            while x < last:
                x = min(x + 0.5, last)
                if clear(f, x):
                    d = x
                    break
                lo = x
            if d is None:
                blocked.append(f.name)
                d = last
            else:
                while d - lo > 0.05:
                    m = (lo + d) / 2
                    lo, d = (lo, m) if clear(f, m) else (m, d)
        land[f.name] = round(d, 4)
        lengths.append(L - d)
    above = ", ".join(sorted({f[0] for f in flakes}))
    notes = [f"{title}: {len(land)}, {w:g} µm wide, each on its finger's last {min(lengths):.1f}–{max(lengths):.1f} µm "
             f"(at most {float(overlap):g} µm: electrodes.finger_overlap_um" if lengths and overlap else
             f"{title}: {len(land)}, {w:g} µm wide, landing {p.land_from_tip:g} µm from each finger tip"]
    if lengths and overlap:
        notes[0] += (f"; ≥ {float(clearance):g} µm outside {above}" if flakes else "") + "), then along it to its far end."
    else:
        notes[0] += (f", ≥ {float(clearance):g} µm outside {above}" if flakes else "") + ", then along the finger to its far end."
    if blocked:
        notes.append(f"{title}: finger(s) {', '.join(blocked)} — no stretch of the finger is clear of {above}: the electrode lands on its "
                     f"last {w:g} µm, on the flake (Check flags it).")
    if unlocated:
        notes.append(f"{title}: {', '.join(unlocated)} not located at this step — the electrodes may lie on "
                     f"{'it' if len(unlocated) == 1 else 'them'}; locate (or draw) {'it' if len(unlocated) == 1 else 'them'} and "
                     "Generate again.")
    return land, notes


def _group_terminals(spec: DeviceSpec, flow: Flow, st: FlowStep, g: str, arr: fg.FingerArray | None, p: fg.FingerParams,
                     config: LabConfig, mids: list, used: set) -> tuple[list[dict], list[str]]:
    """The electrodes one group needs, before routing: [{name, group, fixed (points of the part that is not routed: along
    the finger, or the contact), start, extra (metal of its own beyond the wire: a gate contact)}], notes."""
    title = ELECTRODE_GROUPS[g][0]
    gr = _gr_terminals(spec, flow, st, g, config)
    if gr is not None:
        return gr
    if g in ("fingers", "contact_gate") and arr is None:
        raise ValueError("Generate the Hall bars (finger array) step first.")
    if g == "fingers":
        land, notes = finger_landings(spec, flow, st, arr, p, config)
        out = [{"name": t["name"], "group": g, "fixed": [tuple(q) for q in t["path"]], "start": tuple(t["path"][-1]), "extra": [],
                "direction": tuple(t["direction"])} for t in fg.finger_terminals(arr, land=land)
               if st.use_fingers is None or t["name"] in st.use_fingers]
        if st.use_fingers is not None:
            notes = notes + [f"{ELECTRODE_GROUPS['fingers'][0]}: {len(out)} of {2 * arr.n} fingers connected (your choice: "
                             f"{', '.join(t['name'] for t in out) or 'none'})."]
        return out, notes
    if g == "contact_gate":
        cg = flow.steps.get("contact_gate")
        if cg is None or not cg.shapes.get("contact_gates"):
            raise ValueError("Generate (or draw) the contact gate first.")
        # on the contact gate as it is (generated, edited or drawn): the end of each bus lead
        cg_polys = pattern_shapes(flow, "electrodes", "contact_gate").get("contact_gates", cg.shapes["contact_gates"])
        overlap = float(config.preset("electrodes.cg_overlap_um") or 0.0)
        comb = geo.regions(cg_polys).merged()
        out = []
        for t in fg.cg_terminals(arr, cg_polys, p.electrode_width):
            start = tuple(t["start"])
            dx, dy = t["direction"]
            inner = (fg.back_along(comb, start, overlap - p.electrode_width / 2, (-dx, -dy))
                     if overlap > p.electrode_width / 2 else None)
            fixed = [inner, start] if inner is not None else [start]
            out.append({"name": t["name"], "group": g, "fixed": fixed, "start": start, "extra": []})
        return out, [f"{title}: {len(out)}, one at the end of each bus lead, running {overlap:g} µm back along it "
                     "(electrodes.cg_overlap_um)."]
    c, square, notes = gate_contact(spec, flow, st, g, p, config, mids, used)
    # while routing, the contact counts as the disk any turn of it fits in; it is turned along its wire afterwards
    r = p.contact_size / math.sqrt(2)
    disk = [(c[0] + r * math.cos(2 * math.pi * k / 16), c[1] + r * math.sin(2 * math.pi * k / 16)) for k in range(16)]
    return [{"name": GATE_NET[g], "group": g, "fixed": [c], "start": c, "extra": [disk], "contact": p.contact_size}], notes


def _moved(polys, dx: float, dy: float) -> list:
    return [[(float(q[0]) + dx, float(q[1]) + dy) for q in poly] for poly in polys]


def shift_chip(spec: DeviceSpec, flow: Flow, dx: float, dy: float) -> None:
    """Everything this device has on the chip moved by (dx, dy) µm (user, 2026-12-10: another bond-pad preset chosen — the
    flakes, patterns, plans and image alignments keep their place relative to the bond-pad site, so they land on the new
    one). The bond-pad lead check is dropped (other leads) and the checks are to be run again."""
    if not (dx or dy):
        return
    for st in flow.steps.values():
        for t in st.transforms.values():
            t["tx_um"] = float(t["tx_um"]) + dx
            t["ty_um"] = float(t["ty_um"]) + dy
            for pr in t.get("pairs") or []:
                if pr.get("um") is not None:
                    pr["um"] = [float(pr["um"][0]) + dx, float(pr["um"][1]) + dy]
        st.outlines = {u: _moved(p, dx, dy) for u, p in st.outlines.items()}
        st.twisted = _moved(st.twisted, dx, dy)
        st.shapes = {k: _moved(p, dx, dy) for k, p in st.shapes.items()}
        st.debris = [dict(d, polygon=_moved([d["polygon"]], dx, dy)[0]) for d in st.debris if d.get("zone") != "leads"]
        st.leads = None
        st.accepted = [dict(a, x=float(a["x"]) + dx, y=float(a["y"]) + dy) for a in st.accepted]
        for r in st.found_patterns.values():
            if "cx" in r:
                r["cx"], r["cy"] = float(r["cx"]) + dx, float(r["cy"]) + dy
        if st.array and st.array.get("center"):
            c = st.array["center"]
            st.array["center"] = [float(c[0]) + dx, float(c[1]) + dy]
        for r in st.routes:
            if r.get("points_um"):
                r["points_um"] = [[float(q[0]) + dx, float(q[1]) + dy] for q in r["points_um"]]
        for pl in st.plan.values():
            pl["cx"], pl["cy"] = float(pl["cx"]) + dx, float(pl["cy"]) + dy
        if st.comb and st.comb.get("reach"):
            st.comb["reach"] = {k: [float(q[0]) + dx, float(q[1]) + dy] for k, q in st.comb["reach"].items()}
        if st.gr:
            lay = st.gr.get("layout")
            if lay and lay.get("frame"):
                lay["frame"]["ox"] = float(lay["frame"]["ox"]) + dx
                lay["frame"]["oy"] = float(lay["frame"]["oy"]) + dy
            if st.gr.get("contact_end"):
                ce = st.gr["contact_end"]
                st.gr["contact_end"] = [float(ce[0]) + dx, float(ce[1]) + dy]
        if st.lut:
            t = st.lut.get("transform")
            if t:
                t["tx_um"], t["ty_um"] = float(t["tx_um"]) + dx, float(t["ty_um"]) + dy
            if st.lut.get("stack"):
                st.lut["stack"] = _moved(st.lut["stack"], dx, dy)
        st.issues = []
        st.exported = None
    plan = (spec.stage2 or {}).get(AUTO_PLAN_KEY)
    fr = (plan or {}).get("gr", {}).get("chip_frame") if isinstance(plan, dict) else None
    if fr:
        fr[2] = [float(fr[2][0]) + dx, float(fr[2][1]) + dy]
    view = (flow.ui or {}).get("view")
    if view:
        view["cx"], view["cy"] = float(view["cx"]) + dx, float(view["cy"]) + dy


def chip_offset(flow: Flow, bp: "BondPads | None", only=None) -> tuple[float, float] | None:
    """How far this device's flakes and patterns (``only``: of what kind — "outlines", "shapes", "twisted") lie from the
    bond pads' site when they are clearly on another chip (more than the site's radius + 1 mm away), else None."""
    if bp is None:
        return None
    kinds = only or ("outlines", "shapes", "twisted")
    pts = []
    for st in flow.steps.values():
        if "outlines" in kinds:
            pts += [q for polys in st.outlines.values() for p in polys for q in p]
        if "shapes" in kinds:
            pts += [q for polys in st.shapes.values() for p in polys for q in p]
        if "twisted" in kinds:
            pts += [q for p in st.twisted for q in p]
    if not pts:
        return None
    a = np.asarray([q[:2] for q in pts], float)
    cx, cy = float(np.median(a[:, 0])), float(np.median(a[:, 1]))
    sx, sy = bp.site
    if math.hypot(cx - sx, cy - sy) <= (bp.site_radius_um or 400.0) + 1000.0:
        return None
    return cx - sx, cy - sy


def _far(poly, site, reach: float) -> bool:
    if not poly:
        return False
    a = np.asarray([q[:2] for q in poly], float)
    return math.hypot(float(a[:, 0].mean()) - site[0], float(a[:, 1].mean()) - site[1]) > reach


def stranded(flow: Flow, bp: "BondPads | None", presets=()) -> dict | None:
    """Flakes / patterns / plans of this device lying on another chip's device site (left there by a bond-pad switch before
    2026-12-10): {"count", "far" (median point), "dx", "dy" (the move onto this chip: from the preset whose site they lie on,
    else from their median to this site), "from" (that preset's name or None)} — or None."""
    if bp is None:
        return None
    reach = (bp.site_radius_um or 400.0) + 1000.0
    polys = [p for st in flow.steps.values() for p in (*[q for ps in st.outlines.values() for q in ps], *st.twisted,
                                                         *[q for ps in st.shapes.values() for q in ps])]
    far = [p for p in polys if _far(p, bp.site, reach)]
    if not far:
        return None
    pts = np.asarray([geo.centroid(p) for p in far], float)
    mx, my = float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))
    src = None
    for b in presets:                                    # the chip they were placed on: its device site holds them
        if b.name != bp.name and math.hypot(mx - b.site[0], my - b.site[1]) <= (b.site_radius_um or 400.0) + 200.0:
            src = b
            break
    ox, oy = (src.site if src is not None else (mx, my))
    return {"count": len(far), "far": (mx, my), "dx": bp.site[0] - ox, "dy": bp.site[1] - oy,
            "from": src.name if src is not None else None}


def move_stranded(spec: DeviceSpec, flow: Flow, bp: "BondPads", dx: float, dy: float) -> int:
    """Move what lies far from ``bp``'s device site (outlines, twisted regions, patterns, bubbles, plans, the graphene
    layout) by (dx, dy) — what is already on this chip (aligned images, the bottom gate written here) stays. Returns the
    number of polygons moved; the step findings are dropped (Check again)."""
    reach = (bp.site_radius_um or 400.0) + 1000.0
    site = bp.site
    n = 0

    def mv(polys):
        nonlocal n
        out = []
        for p in polys:
            if _far(p, site, reach):
                n += 1
                out.append(_moved([p], dx, dy)[0])
            else:
                out.append(p)
        return out
    for st in flow.steps.values():
        st.outlines = {u: mv(p) for u, p in st.outlines.items()}
        st.twisted = mv(st.twisted)
        st.shapes = {k: mv(p) for k, p in st.shapes.items()}
        st.debris = [dict(d, polygon=mv([d["polygon"]])[0]) for d in st.debris]
        for pl in st.plan.values():
            if math.hypot(pl["cx"] - site[0], pl["cy"] - site[1]) > reach:
                pl["cx"], pl["cy"] = float(pl["cx"]) + dx, float(pl["cy"]) + dy
        lay = (st.gr or {}).get("layout")
        if lay and lay.get("frame") and math.hypot(lay["frame"]["ox"] - site[0], lay["frame"]["oy"] - site[1]) > reach:
            lay["frame"]["ox"] += dx
            lay["frame"]["oy"] += dy
        st.issues = []
    plan = (spec.stage2 or {}).get(AUTO_PLAN_KEY)
    fr = (plan or {}).get("gr", {}).get("chip_frame") if isinstance(plan, dict) else None
    if fr and math.hypot(fr[2][0] - site[0], fr[2][1] - site[1]) > reach:
        fr[2] = [float(fr[2][0]) + dx, float(fr[2][1]) + dy]
    view = (flow.ui or {}).get("view")
    if view and math.hypot(view["cx"] - site[0], view["cy"] - site[1]) > reach:
        view["cx"], view["cy"] = float(view["cx"]) + dx, float(view["cy"]) + dy
    return n


def bondpads_for(flow: Flow) -> BondPads | None:
    """The flow's bond pads: the device's own (``bondpads_file``) when set, else its preset (by name), or None."""
    from . import bondpads as _bp
    if flow.bondpads_file:
        own = _bp.read_file(flow.bondpads_file)
        if own is not None and own.gds.is_file():
            return own
    if not flow.bondpads:
        return None
    try:
        return _bp.load_preset(flow.bondpads)
    except KeyError:
        return None


def debris_inputs(spec: DeviceSpec, flow: Flow, key: str, bondpads: BondPads | None):
    """What finding bubbles, cracks and stray flakes needs at step ``key``: (known metal, the stack's outlines, the region
    to look in). Known metal = the bond pads and markers and every earlier step's pattern; the stack = every flake on the
    chip at the step (below its own layer, or found there); the region = inside the bond-pad leads' ends."""
    st = flow.step(key)
    metal: list[Poly] = []
    region = None
    if bondpads is not None:
        metal += bondpads.layer_polys("pads") + bondpads.layer_polys("markers", near=True)
        mids = np.array([e["mid"] for e in bondpads.pad_ends()], float)
        if len(mids) >= 3:
            import cv2
            hull = cv2.convexHull(mids.astype(np.float32)).reshape(-1, 2)
            region = [[tuple(map(float, q)) for q in hull]]
    order = flow.order
    for k in order[:order.index(key)] if key in order else []:
        other = flow.steps.get(k)
        if other is not None:
            metal += [q for polys in pattern_shapes(flow, key, k).values() for q in polys]
    present = set(present_layers(spec, key))
    stack = []
    for l in spec.layers[1:]:
        how = (st.located.get(l.uid) or {}).get("how")
        if st.outlines.get(l.uid) and (l.uid in present or how not in NOT_ON_CHIP_HOW):
            stack += [list(q) for q in st.outlines[l.uid]]
    return metal, stack, region


def set_debris(st: FlowStep, cands: list, zone: str | None = None) -> None:
    """Found features replace the earlier automatic ones of the same zone (None = round the device; "leads" = the bond-pad
    region, check_leads); those drawn or edited by hand are kept."""
    new = [c.to_json() if hasattr(c, "to_json") else dict(c) for c in cands]
    if zone:
        for d in new:
            d["zone"] = zone
    st.debris = [d for d in st.debris if d.get("how") != "auto" or d.get("zone") != zone] + new
    st.debris_looked = True


#: Bubbles and cracks are what the Hall bars and the contact gate keep off (stray flakes and particles lie off the stack).
AVOID_KINDS = ("bubble", "crack")
#: Stray pieces that may conduct (graphite, metal dust): two electrodes over one would short (user, 2026-11-20).
CONDUCTING_DEBRIS = ("flake", "particle")
#: A stray flake's material from its colour (user, 2026-11-24): graphite (red), hBN (blue), anything else (green).
FLAKE_MATERIALS = ("graphite", "hbn", "other")
MATERIAL_NAMES = {"graphite": "graphite", "hbn": "hBN", "other": "other"}


def conducting(d: dict) -> bool:
    """A stray piece that may conduct: a particle, or a flake that is not hBN (graphite, or not known: a TMD, residue)."""
    return d.get("kind") == "particle" or (d.get("kind") == "flake" and d.get("material") != "hbn")


def objective_key(name: str) -> str | None:
    """'20x' for an image key like '20x' or '20x#2'."""
    m = re.match(r"(\d+)x", name or "")
    return f"{m.group(1)}x" if m else None


def label_materials(spec: DeviceSpec, config: LabConfig, items: list[dict]) -> int:
    """Graphite / hBN / other for every stray flake with a colour reading (user, 2026-11-24): the thin-film model
    (``ustack.thickness``). Flakes whose material was set by hand are kept. Returns how many were labelled."""
    from . import thickness
    n = 0
    for d in items:
        col = d.get("colour")
        if d.get("kind") != "flake" or not col or d.get("material_how") == "hand":
            continue
        r = thickness.classify_rgb(col["rgb"], col["substrate"], col.get("saturated", 0.0), config,
                                   objective_key(d.get("image", "")), spec)
        d["material"], d["material_text"], d["material_sure"] = r.material, r.text(), bool(r.sure)
        n += 1
    return n


def defect_region(flow: Flow, key: str, config: LabConfig, kinds: tuple[str, ...] = AVOID_KINDS):
    """The bubbles / cracks holding at step ``key``, grown by ``ebl.defect_clearance_um`` (asked when there are any), or
    None when there are none."""
    items = [d for d in debris_at(flow, key) if d.get("kind") in kinds and len(d.get("polygon") or []) >= 3]
    if not items:
        return None
    clr = config.require("ebl.defect_clearance_um")[0]
    return geo.sized(geo.regions([[tuple(q) for q in d["polygon"]] for d in items]).merged(), float(clr)).merged()


def _finger_names(keys: list[str]) -> str:
    """'top 2, 3 · bottom 7' for finger keys 'top:1', 'top:2', 'bottom:6' (numbered from 1 along the array)."""
    by: dict[str, list[int]] = {}
    for k in keys:
        c, i = k.split(":")
        by.setdefault(c, []).append(int(i) + 1)
    return " · ".join(f"{c} {', '.join(map(str, sorted(v)))}" for c, v in by.items())


def defect_pieces(flow: Flow, key: str, config: LabConfig, kinds: tuple[str, ...] = AVOID_KINDS) -> list[tuple[dict, "kdb.Region"]]:
    """Each bubble / crack holding at step ``key`` with its region grown by the clearance (asked when there are any),
    largest first (kept first when they are added one at a time)."""
    items = [d for d in debris_at(flow, key) if d.get("kind") in kinds and len(d.get("polygon") or []) >= 3]
    if not items:
        return []
    clr = float(config.require("ebl.defect_clearance_um")[0])
    items.sort(key=lambda d: -abs(geo.poly_area([tuple(q) for q in d["polygon"]])))
    return [(d, geo.sized(geo.region([tuple(q) for q in d["polygon"]]), clr).merged()) for d in items]


def _kinds_text(items: list[dict]) -> str:
    from collections import Counter
    n = Counter(d.get("kind") for d in items)
    return " and ".join(f"{v} {k}{'s' if v > 1 else ''}" for k, v in n.items())


def _defects_under(flow: Flow, key: str, polys: list[Poly], kinds: tuple[str, ...] = AVOID_KINDS) -> str:
    """'2 bubbles and 1 crack' under ``polys`` (or '')."""
    reg = geo.regions(polys).merged()
    from collections import Counter
    n = Counter(d["kind"] for d in debris_at(flow, key) if d.get("kind") in kinds and len(d.get("polygon") or []) >= 3
                and not (geo.region([tuple(q) for q in d["polygon"]]) & reg).is_empty())
    return " and ".join(f"{v} {k}{'s' if v > 1 else ''}" for k, v in n.items())


def debris_source(flow: Flow, key: str) -> str | None:
    """The step whose bubbles / cracks / stray flakes hold at step ``key`` (user, 2026-11-20: those found at a later step
    replace the earlier ones): ``key`` itself once it has looked, else the latest earlier step (process order) that has."""
    st = flow.steps.get(key)
    if st is not None and st.debris_looked:
        return key
    order = flow.order
    for k in reversed(order[:order.index(key)] if key in order else []):
        s_ = flow.steps.get(k)
        if s_ is not None and s_.debris_looked:
            return k
    return None


def debris_at(flow: Flow, key: str) -> list[dict]:
    """The bubbles / cracks / stray flakes that hold at step ``key`` (its own, else the latest earlier step's)."""
    src = debris_source(flow, key)
    return flow.steps[src].debris if src else []


# ====================================================================== bond-pad leads (user, 2026-11-24)
#: The bond-pad region is read at this scale (µm/px; the 5x image's own is ~0.5); the metal is masked this many px round.
LEAD_WORK_UM = 0.6
LEAD_MASK_PX = 2
#: A flake within this of a lead touches it (the mask above + the 5x alignment error; program choice).
LEAD_TOUCH_UM = 2.5
#: Pieces smaller than this are not looked at in the bond-pad region (µm²; dust between leads ~10 µm apart cannot bridge them).
LEAD_MIN_AREA_UM2 = 4.0


def lead_nets(bondpads: BondPads) -> tuple[list[dict], list[int], list]:
    """The bond-pad leads round the site (``pad_ends`` order = the leads electrodes are routed to) and the metal piece each
    belongs to (a lead and its pad: one net): (ends, net index per end, net regions)."""
    ends = bondpads.pad_ends()
    nets = geo.to_polys(geo.regions(bondpads.layer_polys("pads")).merged())
    regs = [geo.region(q) for q in nets]
    of = []
    for e in ends:
        r = geo.sized(geo.region(e["poly"]), -0.05)
        hit = [i for i, rg in enumerate(regs) if not (rg & r).is_empty()]
        of.append(hit[0] if hit else -1)
    return ends, of, regs


def lead_region(bondpads: BondPads, frame: Poly | None = None) -> list[Poly]:
    """Where to look for stray flakes on the bond-pad leads: the hull of the pads round the site (∩ the image's frame),
    outside the inner hull the device's Find looks in."""
    import cv2
    pts = np.array([q for poly in bondpads.layer_polys("pads") for q in poly], float)
    if len(pts) < 3:
        return []
    hull = geo.region([tuple(map(float, q)) for q in cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)])
    if frame:
        hull &= geo.region(frame)
    return geo.to_polys(hull.merged())


def check_leads(spec: DeviceSpec, flow: Flow, key: str, config: LabConfig, bondpads: BondPads, images: list) -> dict:
    """Stray flakes on the bond-pad leads (user, 2026-11-24): in the step's lowest-magnification aligned image (the 5x:
    it holds the whole fan-out) every piece off the metal in the bond-pad region is found and its material read from its
    colour (graphite / hBN / other); they join the step's bubbles / cracks / stray flakes as zone "leads" (the device's
    own Find keeps them; Draw / edit… corrects them). ``images`` = [(objective, image, Similarity)]. Returns the record
    kept in ``FlowStep.leads``; :func:`lead_status` then says which leads graphite joins."""
    from . import debris
    if not images:
        raise ValueError("Align the step's 5x image to the bond pads first: it holds the whole bond-pad region.")
    name, img, sim = min(images, key=lambda t: mag(t[0]) or 1e9)
    h, w = img.shape[:2]
    frame = [tuple(map(float, q)) for q in sim.apply([(0, 0), (w, 0), (w, h), (0, h)])]
    region = lead_region(bondpads, frame)
    if not region:
        raise ValueError(f"The {name} image does not show the bond-pad leads round the site.")
    metal, stack, _inner = debris_inputs(spec, flow, key, bondpads)
    metal = metal + bondpads.layer_polys("pads") + bondpads.layer_polys("markers") + bondpads.layer_polys("landing")
    cands = debris.find_in_image(img, sim, metal, stack, region, image_name=name, min_area_um2=LEAD_MIN_AREA_UM2,
                                 work_um=LEAD_WORK_UM, grow_px=LEAD_MASK_PX, on_stack=False)
    for c in cands:
        c.kind, c.score = "flake", 0.5
    st = flow.step(key)
    set_debris(st, cands, zone="leads")
    label_materials(spec, config, [d for d in st.debris if d.get("zone") == "leads"])
    import datetime as _dt
    ends, _of, _r = lead_nets(bondpads)
    covered = geo.regions(region).merged()
    seen = sum(1 for e in ends if not (geo.region(e["poly"]) & covered).is_empty())
    st.leads = {"image": name, "date": _dt.date.today().isoformat(), "found": len(cands), "leads_seen": seen, "leads": len(ends)}
    return st.leads


def lead_status(flow: Flow, key: str, bondpads: BondPads | None) -> dict:
    """Which bond-pad leads are joined by stray flakes (from the step's bubbles / cracks / stray flakes, both zones): a
    graphite flake touching two leads' metal shorts them — neither may be used; a flake of unknown material (or an hBN
    that graphite fits almost as well) doing so is a *possible* short (said, the leads kept). Leads are numbered from 1
    in ``pad_ends`` order. Returns {"unavailable": [i…], "shorts": [{"leads", "where", "material"}], "possible": [...],
    "total": n}."""
    out = {"unavailable": [], "shorts": [], "possible": [], "total": 0}
    if bondpads is None:
        return out
    items = [d for d in debris_at(flow, key) if d.get("kind") == "flake" and len(d.get("polygon") or []) >= 3]
    ends, of, regs = lead_nets(bondpads)
    out["total"] = len(ends)
    if not items:
        return out
    ends_of_net: dict[int, list[int]] = {}
    for i, n in enumerate(of):
        ends_of_net.setdefault(n, []).append(i)
    parent = list(range(len(regs)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    boxes = [r.bbox() for r in regs]
    for d in items:
        poly = [tuple(q) for q in d["polygon"]]
        grown = geo.sized(geo.region(poly), LEAD_TOUCH_UM)
        gb = grown.bbox()
        touch = [i for i, (r, b) in enumerate(zip(regs, boxes)) if b.overlaps(gb) and not (r & grown).is_empty()]
        leads = sorted({e for n in touch for e in ends_of_net.get(n, [])})
        if len(touch) < 2 or len(leads) < 1:
            continue
        mat = d.get("material") or "other"
        rec = {"leads": [e + 1 for e in leads], "where": list(geo.centroid(poly)), "material": mat}
        if mat == "graphite":
            out["shorts"].append(rec)
            for a in touch[1:]:
                parent[find(a)] = find(touch[0])
        elif mat == "other" or not d.get("material_sure", True):
            out["possible"].append(rec)
    groups: dict[int, list[int]] = {}
    for n in range(len(regs)):
        groups.setdefault(find(n), []).append(n)
    bad = set()
    for members in groups.values():
        if len(members) > 1:
            for n in members:
                bad |= set(ends_of_net.get(n, []))
    out["unavailable"] = sorted(bad)
    return out


def electrodes_needed(spec: DeviceSpec, flow: Flow, config: LabConfig) -> dict[str, int]:
    """How many bond-pad leads the electrodes need, by group: the Hall-bar fingers chosen, the contact-gate bus ends, one
    per gate."""
    need: dict[str, int] = {}
    st = flow.step("electrodes")
    arr = _array_of(flow, "electrodes")
    for g in electrode_groups(spec):
        if g == "fingers" and arr is not None:
            names = [f.name for f in arr.fingers()]
            need[g] = len([n for n in names if st.use_fingers is None or n in st.use_fingers])
        elif g == "contact_gate":
            cg = flow.steps.get("contact_gate")
            if arr is not None and cg is not None and cg.shapes.get("contact_gates"):
                try:
                    need[g] = len(fg.cg_terminals(arr, cg.shapes["contact_gates"], arr.params.electrode_width))
                except Exception:
                    need[g] = 2
        elif g in GATE_NET:
            need[g] = 1
    return need


def leads_text(flow: Flow, key: str, bondpads: BondPads | None, config: LabConfig, spec: DeviceSpec) -> tuple[str, bool]:
    """The lead check said in words, and whether there are enough leads for the electrodes."""
    if bondpads is None:
        return "No bond pads chosen.", True
    stat = lead_status(flow, key, bondpads)
    st = flow.step(key)
    need = electrodes_needed(spec, flow, config)
    n_need = sum(need.values())
    free = stat["total"] - len(stat["unavailable"])
    parts = []
    if st.leads:
        parts.append(f"Checked in the {st.leads['image']} image ({st.leads.get('found', 0)} pieces in the bond-pad region"
                     + (f"; it shows {st.leads['leads_seen']} of the {st.leads['leads']} leads" if st.leads.get("leads_seen", 0)
                        < st.leads.get("leads", 0) else "") + ").")
    else:
        parts.append("Not checked yet (only the flakes round the device are known).")
    if stat["shorts"]:
        parts.append("Shorted by graphite: " + "; ".join("leads " + ", ".join(map(str, r["leads"])) for r in stat["shorts"])
                     + f" — not used ({len(stat['unavailable'])}).")
    if stat["possible"]:
        parts.append("Possibly joined (a flake of uncertain material): " + "; ".join(
            "leads " + ", ".join(map(str, r["leads"])) for r in stat["possible"]) + " — kept; check them (Draw / edit… sets the material).")
    parts.append(f"{free} of {stat['total']} leads usable; the electrodes need {n_need}"
                 + (" (" + ", ".join(f"{ELECTRODE_GROUPS[g][0].lower()} {v}" for g, v in need.items()) + ")" if need else "") + ".")
    enough = free >= n_need
    if not enough:
        parts.append(f"Not enough bond-pad leads: {n_need - free} short. Choose fewer Hall-bar fingers (Fingers to connect…).")
    return " ".join(parts), enough


def landing_square(end: dict, side: float) -> Poly:
    """The square an electrode ends in: ``side`` µm, centred on the end of its bond-pad lead, along the lead."""
    (mx, my), (dx, dy) = end["mid"], end["dir"]
    h = side / 2
    return [(mx + a * dx * h - b * dy * h, my + a * dy * h + b * dx * h) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _route_obstacles(spec: DeviceSpec, flow: Flow, st: FlowStep, config: LabConfig, bondpads: BondPads, ends: list[dict],
                     owner_of_end: dict[int, str], groups: list[str], spacing: float, gclr: float):
    from .router import Obstacle
    obs: list[Obstacle] = []
    gr_on = gr_mode(flow) and gr_layout(flow, st.key) is not None
    gate_owner = {"top_gate": "TG" if "top_gate" in groups else None, "bottom_gate": "BG" if "bottom_gate" in groups else None}
    for k, other in flow.steps.items():                # the patterned metal: fingers, contact-gate combs, metal gates (one piece each)
        if k in ("electrodes", st.key) or k not in flow.order:
            continue
        for purpose, polys in pattern_shapes(flow, st.key, k).items():
            if purpose in ETCH_PURPOSES:               # etch masks are not metal
                continue
            obs += [Obstacle([q], True, spacing, gate_owner.get(purpose)) for q in polys]
    if gr_on:                                          # the graphene left after the etches: the arms, the kept strip under
        lay = gr_layout(flow, st.key)                  # the top-gate lead (a 1D contact on either would short)
        gp = gh.GrParams.from_config(config)
        fr = lay.frame
        obs += [Obstacle([q], True, spacing) for s_ in lay.strips for q in fr.polys_chip(gh.strip_region(s_, gp))]
        strip = (gh.kept_region(lay, gp) - gh.hallbar_square(lay, gp)).merged()
        if not strip.is_empty():
            obs.append(Obstacle(fr.polys_chip(strip), True, spacing, gate_owner.get("top_gate")))
        if not any((flow.steps.get(k) and flow.steps[k].shapes.get("top_gate")) for k in flow.order):
            obs.append(Obstacle(fr.polys_chip(gh.top_gate_region(lay, gp)), True, spacing, gate_owner.get("top_gate")))
    for o, (_t, purpose, _f) in ELECTRODE_GROUPS.items():     # the electrodes of the groups kept
        if o not in groups:
            obs += [Obstacle([q], True, spacing) for q in st.shapes.get(purpose, [])]
    for i, e in enumerate(ends):                       # the bond-pad leads (its own one for each electrode)
        obs.append(Obstacle([e["poly"]], True, spacing, owner_of_end.get(i)))
    obs += [Obstacle([q], True, spacing) for q in bondpads.layer_polys("markers", near=True)]
    # conducting flakes (graphite gates …): not crossed where an insulating flake covers them (leakage), never touched where
    # nothing covers them (a short); the gate's own electrode may
    present = set(present_layers(spec, "electrodes"))
    gate_of = {ELECTRODE_GROUPS[g][2]: g for g in GATE_NET}
    def on_chip(uid):                                  # below the electrodes in the stack, or found on the chip at this step
        how = (st.located.get(uid) or {}).get("how")
        return bool(st.outlines.get(uid)) and (uid in present or how not in NOT_ON_CHIP_HOW)
    for i, l in enumerate(spec.layers):
        mat = config.material(l.material) if l.material else None
        out = st.outlines.get(l.uid)
        if not on_chip(l.uid) or mat is None or mat.conducting != "yes" or mat.category in ("metal", "substrate"):
            continue
        if gr_on and l.function == "device_layer":      # etched: only the arms and the kept strip are left (above)
            continue
        cover = kdb.Region()
        for above in spec.layers[i + 1:]:
            ma = config.material(above.material) if above.material else None
            if on_chip(above.uid) and ma is not None and ma.conducting != "yes":
                cover.insert(geo.regions(st.outlines[above.uid]))
        g = gate_of.get(l.function)
        owner = GATE_NET[g] if g in groups else None
        obs.append(Obstacle([list(q) for q in out], False, gclr, owner))
        exposed = geo.to_polys((geo.regions(out).merged() - cover.merged()).merged())
        if exposed:
            obs.append(Obstacle(exposed, True, gclr, owner))
    device = [q for q in (st.twisted or twisted_region(spec, st.outlines) or [])] + tmd_outlines(spec, st)
    if device:
        obs.append(Obstacle(device, False, spacing))
    # the insulating flakes above the fingers (top hBN, middle hBN): no gold on them where a lead can go round (user,
    # 2026-11-20); the leads that must start on them (the contact gate's) cross them at the soft cost
    fclr = float(config.preset("electrodes.flake_clearance_um") or 0.0)
    insul = [q for _label, polys, conducting in flakes_over_fingers(spec, st, config)[0] if not conducting for q in polys]
    if insul:
        obs.append(Obstacle(insul, False, fclr))
    # bubbles, cracks, stray flakes (user, 2026-11-20): no electrode lands on them
    dclr = config.value("ebl.defect_clearance_um")
    for d in debris_at(flow, st.key):
        if len(d.get("polygon") or []) >= 3 and d.get("zone") != "leads":
            # a particle (dust, residue) is avoided where there is room; stray flakes, bubbles and cracks are not crossed
            # (but for a lead with no other way)
            hard = d.get("kind") != "particle"
            obs.append(Obstacle([[tuple(q) for q in d["polygon"]]], hard, float(dclr or 0.0), relax=hard, ownable=False,
                                exclusive=conducting(d)))   # a flake that may conduct: one lead at most (two would short)
    return obs


def _route_electrodes(spec: DeviceSpec, flow: Flow, st: FlowStep, groups: list[str], arr: fg.FingerArray | None,
                      p: fg.FingerParams, config: LabConfig, bondpads: BondPads, landing: float) -> None:
    """Terminals of ``groups`` → bond-pad leads (order-preserving round the device), routed without crossings
    (:mod:`ustack.router`); the other groups' electrodes are kept and avoided."""
    from .router import Net, route_nets, wire
    from .stage2 import assign_tips
    ends = bondpads.pad_ends()
    mids = [e["mid"] for e in ends]
    used = {r["pad_tip"] for r in st.routes if r.get("group") not in groups and r.get("pad_tip") is not None}
    terms, errors = [], {}
    for g in sorted(groups, key=lambda g: g not in GATE_NET):          # the gate contacts first: they need free flake
        try:
            ts, notes = _group_terminals(spec, flow, st, g, arr, p, config, mids, used)
            terms += ts
            st.group_notes[g] = notes
        except ValueError as exc:
            if isinstance(exc, BlockedByElectrodes) or len(groups) == 1:
                raise
            errors[g] = str(exc)
            st.group_notes[g] = [f"{ELECTRODE_GROUPS[g][0]}: not drawn — {exc}"]
    shorted = set(lead_status(flow, st.key, bondpads)["unavailable"])      # leads joined by graphite: never used
    free = [i for i in range(len(ends)) if i not in used and i not in shorted]
    if len(terms) > len(free):
        raise ValueError(
            f"Not enough bond-pad leads: {len(terms)} electrodes need one each, but only {len(free)} of the {len(ends)} leads "
            "are free (" + ", ".join(x for x in (f"{len(used)} used by the other electrode groups" if used else "",
                                                 f"{len(shorted)} shorted by graphite" if shorted else "") if x)
            + "). Connect fewer Hall-bar fingers: Electrodes card › Fingers to connect….")
    centre = arr.center if arr is not None else (float(np.mean([t["start"][0] for t in terms])) if terms else 0.0,
                                                  float(np.mean([t["start"][1] for t in terms])) if terms else 0.0)
    # a pad whose landing square would lie on a stray flake / bubble / crack is used only when there is no other
    blocked = kdb.Region()
    dclr = float(config.value("ebl.defect_clearance_um") or 0.0)
    for d in debris_at(flow, st.key):
        if d.get("kind") != "particle" and len(d.get("polygon") or []) >= 3:
            blocked.insert(geo.sized(geo.region([tuple(q) for q in d["polygon"]]), dclr))
    cost = [PAD_ON_DEBRIS_COST if not blocked.is_empty() and not (geo.region(landing_square(ends[i], landing)) & blocked).is_empty()
            else 0.0 for i in free]
    mapping = assign_tips([t["start"] for t in terms], [mids[i] for i in free], centre, cost) if terms else []
    owner_of_end, nets, extra = {}, [], {}
    w = p.electrode_width
    for t, m in zip(terms, mapping):
        t["pad_tip"] = free[m] if m is not None else None
        if t.get("direction"):                         # leave along the finger first (no acute notch at the joint; the
            dx, dy = t["direction"]                    # stub keeps the exit free of the neighbours' wires)
            t["fixed"] = list(t["fixed"]) + [(t["start"][0] + dx * EXIT_STUB * w, t["start"][1] + dy * EXIT_STUB * w)]
            t["start"] = t["fixed"][-1]
        own = [q for q in geo.to_polys(wire(t["fixed"], w))] if len(t["fixed"]) > 1 else [
            geo.rect(t["start"][0] - w / 2, t["start"][1] - w / 2, t["start"][0] + w / 2, t["start"][1] + w / 2)]
        if t["pad_tip"] is None:
            continue
        e = ends[t["pad_tip"]]
        owner_of_end[t["pad_tip"]] = t["name"]
        t["square"] = landing_square(e, landing)
        # the wire enters its landing square straight along the lead, from just outside it
        t["approach"] = (e["mid"][0] - e["dir"][0] * (landing / 2 + w), e["mid"][1] - e["dir"][1] * (landing / 2 + w))
        extra[t["name"]] = [t["square"]] + t["extra"]
        stub = [q for q in geo.to_polys(wire(t["fixed"], w))] if len(t["fixed"]) > 1 else []
        nets.append(Net(t["name"], t["start"], t["approach"], w, own + t["extra"], t["group"], stub))
    target = config.value("ebl.electrode_spacing_target_um")
    hard_min = config.value("ebl.contact_spacing_min_um")
    spacing = float(target or hard_min or 0.0)
    gclr = float(config.value("ebl.contact_to_graphite_gate_min_um") or spacing)
    paths, crossed, notes = {}, {}, []
    spacings = [spacing] + ([float(hard_min)] if hard_min and target and hard_min < target else [])
    relaxed: set[str] = set()
    used = spacing
    every = {n.name for n in nets}
    for sp in spacings:
        obs = _route_obstacles(spec, flow, st, config, bondpads, ends, owner_of_end, groups, sp, max(gclr, 0.0))
        radius = RELAX_NEAR_UM
        paths, crossed, notes = route_nets(nets, obs, sp, extra=extra, relax_nets=relaxed or None, relax_radius=radius)
        used = sp
        # last resort, only for the leads with no way round them: over a bubble / stray flake near where they start or end
        # (at a cost: as little as possible) rather than not at all; the set grows while leads still have no way, then
        # every lead may, then anywhere
        for _round in range(5):
            if not notes or not debris_at(flow, st.key) or (relaxed == every and radius == math.inf):
                break
            failed = {n for n, p_ in paths.items() if p_ is None}
            if failed <= relaxed:
                if relaxed == every:
                    radius = math.inf
                relaxed = every
            else:
                relaxed |= failed
            paths, crossed, notes = route_nets(nets, obs, sp, extra=extra, relax_nets=relaxed, relax_radius=radius)
        if not notes:
            break
    if used < spacing and not notes:
        st.group_notes.setdefault("_router", []).append(
            f"Spacing between electrodes relaxed to the hard minimum {hard_min:g} µm (the {spacing:g} µm target leaves no way through).")
    if relaxed and not notes:
        st.group_notes.setdefault("_router", []).append(
            f"{', '.join(sorted(relaxed))}: no way round the bubbles, cracks or stray flakes — routed over the fewest (see Check).")
    by_group: dict[str, list[Poly]] = {g: [] for g in groups}
    routes = []
    for t in terms:
        pts = paths.get(t["name"])
        full = list(t["fixed"]) + (list(pts[1:]) + [tuple(ends[t["pad_tip"]]["mid"])] if pts else [])
        reg = kdb.Region()
        if len(full) > 1:
            reg.insert(wire(full, w))                  # one wire, round joints (also where the routed part starts)
        if t.get("contact"):                           # the gate contact: a square turned along its wire
            c, h = t["start"], t["contact"] / 2
            nxt = full[1] if len(full) > 1 else (c[0] + 1.0, c[1])
            L = math.dist(c, nxt) or 1.0
            ux, uy = (nxt[0] - c[0]) / L, (nxt[1] - c[1]) / L
            reg.insert(geo.region([(c[0] + a * ux * h - b * uy * h, c[1] + a * uy * h + b * ux * h)
                                   for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
        else:
            for q in t["extra"]:
                reg.insert(geo.region(q))
        if pts:
            reg.insert(geo.region(t["square"]))
        by_group[t["group"]] += geo.to_polys(reg.merged())
        routes.append({"terminal": t["name"], "group": t["group"], "points_um": [[round(x, 4), round(y, 4)] for x, y in full],
                       "pad_tip": t.get("pad_tip") if pts else None, "routed_to_pad": bool(pts),
                       "soft_crossing_um": round(crossed.get(t["name"], 0.0), 2)})
    for g in groups:
        if g in errors:
            continue
        st.shapes[ELECTRODE_GROUPS[g][1]] = by_group[g]
        mine = [r for r in routes if r["group"] == g]
        bad = [r["terminal"] for r in mine if not r["routed_to_pad"]]
        over = [r["terminal"] for r in mine if r["soft_crossing_um"] > 0]
        st.group_notes[g] = st.group_notes.get(g, []) + (
            [f"{len(mine) - len(bad)} of {len(mine)} routed to a bond-pad lead without crossing another electrode."]
            + ([f"Not routed (no way through): {', '.join(bad)} — draw them (Draw electrodes…) or move the others."] if bad else [])
            + ([f"Crossing a covered gate flake or the device (no way around): {', '.join(over)}."] if over else []))
    st.routes = [r for r in st.routes if r.get("group") not in groups] + routes


def gate_contact(spec: DeviceSpec, flow: Flow, st: FlowStep, g: str, p: fg.FingerParams, config: LabConfig,
                 tips: list, used: set) -> tuple[tuple[float, float], Poly, list[str]]:
    """The contact of a gate's electrode: a square (``electrodes.bg_contact_um``) on the exposed part of the gate (no
    insulating flake above covers it), ≥ ``electrodes.gate_contact_clearance_um`` from everything it must not touch,
    as close as allowed to the nearest free bond-pad lead. Returns (centre, square, notes)."""
    gate, _gate_reg, exposed, keep, unlocated = gate_surroundings(spec, flow, st, g, config)
    s, clr, w = p.contact_size, p.contact_clearance, p.electrode_width
    allowed = exposed - (geo.sized(keep, clr) if not keep.is_empty() else kdb.Region())
    centres = geo.sized(allowed, -(s / math.sqrt(2) + 0.01)).merged()      # a square of any orientation fits round a centre here
    if centres.is_empty():
        msg = (f"No {s:g} µm contact fits on the exposed part of {gate.label} (the part no hBN above covers), "
               f"≥ {clr:g} µm from the device, the fingers, the contact gate and the other electrodes.")
        others = [o for o in ELECTRODE_GROUPS if o != g and st.shapes.get(ELECTRODE_GROUPS[o][1])]
        if others:                                     # would it fit without the other electrodes?
            own = kdb.Region()
            for o in others:
                own.insert(geo.regions(st.shapes[ELECTRODE_GROUPS[o][1]]))
            rest = geo.regions([q for k in flow.steps if k != "electrodes" for polys in pattern_shapes(flow, "electrodes", k).values()
                                for q in polys])
            twisted = st.twisted or twisted_region(spec, st.outlines)
            base = (keep - own.merged()) if not own.is_empty() else keep
            base = (base + rest + (geo.regions(twisted) if twisted else kdb.Region())).merged()
            free = exposed - (geo.sized(base, clr) if not base.is_empty() else kdb.Region())
            if not geo.sized(free, -(s / math.sqrt(2) + 0.01)).is_empty():
                names = ", ".join(ELECTRODE_GROUPS[o][0].lower() for o in others)
                raise BlockedByElectrodes(msg + f" The {names} cross it: draw this gate electrode first and those after it "
                                                 "(Generate all does), or move them.", others)
        raise ValueError(msg)
    free = [i for i in range(len(tips)) if i not in used]
    if not free:
        raise ValueError("No free bond-pad lead left.")
    cpolys = geo.to_polys(centres)
    d, i, c = min(((math.dist(q, tips[i]), i, q) for i in free for q in [_nearest_in(cpolys, tips[i])] if q is not None),
                  key=lambda t: t[0])
    tip = tuple(tips[i])
    ux, uy = (tip[0] - c[0]) / max(d, 1e-9), (tip[1] - c[1]) / max(d, 1e-9)
    h = s / 2
    square = [(c[0] + a * ux * h - b * uy * h, c[1] + a * uy * h + b * ux * h) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    name = GATE_NET[g]
    notes = [f"{ELECTRODE_GROUPS[g][0]}: a {s:g} µm contact on the exposed part of {gate.label}, ≥ {clr:g} µm from the device, "
             f"fingers, contact gate and other electrodes, near the bond-pad lead {d:.0f} µm away; its electrode is routed ({name})."]
    if unlocated:
        notes.append(f"Not located at this step, so not taken into account: {', '.join(unlocated)} — locate them so the contact "
                     "is checked against them.")
    return (float(c[0]), float(c[1])), square, notes


# ====================================================================== Flake layout and the Structure tab from Stage 2
#: Outlines that are not (yet) the flake on the chip: a plan, a projection through Flake layout, an earlier position.
NOT_ON_CHIP_HOW = ("planned", "projected", "expected")
#: Patterned metal layers drawn in the Structure tab from Stage 2: stack layer function → (step, purposes).
PATTERN_LAYERS = {"hall_bar_contacts": ("hall_bars", ("prepattern_contacts",)),
                  "contact_gate": ("contact_gate", ("contact_gates",)),
                  "leads": ("electrodes", ELECTRODE_PURPOSES)}
#: Display only (program choice): patterns are shown within the flakes' box grown by this fraction of its size + 5 µm
#: (the electrodes run hundreds of µm to the bond pads).
STRUCTURE_WINDOW = 0.3


def located_here(st: "FlowStep", uid: str) -> bool:
    """Flake ``uid`` has its outline on the chip at this step (found, drawn, edited, placed …; not a plan, a projection, an
    earlier position, or cleared to be looked for again)."""
    info = st.located.get(uid) or {}
    return bool(st.outlines.get(uid)) and info.get("how") not in NOT_ON_CHIP_HOW + (None,) and not info.get("relocate")


#: Set by hand at a step: kept there even when an earlier step has the flake.
HAND_HOW = ("drawn", "edited", "placed", "traced")


def reuse_earlier_locations(spec: DeviceSpec, flow: "Flow", key: str) -> list[str]:
    """Locate flakes at step ``key`` (user, 2026-11-20): a flake on the chip here that was already found at an earlier step
    (process order; there below that step's own layer, its outline the flake) takes that outline — buried under later
    flakes it may no longer be visible. Flakes set by hand at this step, or cleared here to be looked for again, are left
    alone. Returns the uids taken over (their located record says from which step)."""
    st = flow.step(key)
    order = flow.order
    earlier = order[:order.index(key)] if key in order else []
    out = []
    for uid in present_layers(spec, key):
        info = st.located.get(uid) or {}
        if info.get("relocate") or (st.outlines.get(uid) and info.get("how") in HAND_HOW and not info.get("inherited")):
            continue
        src = None
        for k in reversed(earlier):
            s_ = flow.steps.get(k)
            if s_ is not None and uid in present_layers(spec, k) and located_here(s_, uid):
                src = k
                break
        if src is None:
            continue
        s_ = flow.steps[src]
        st.outlines[uid] = [[tuple(map(float, q)) for q in poly] for poly in s_.outlines[uid]]
        rec = {k_: v for k_, v in (s_.located.get(uid) or {}).items() if k_ != "inherited"}
        st.located[uid] = dict(rec, inherited=src)
        st.plan.pop(uid, None)
        out.append(uid)
    return out


def on_chip_outlines(spec: DeviceSpec, flow: Flow) -> dict[str, tuple[str, list[Poly]]]:
    """Flakes already fabricated, as Stage 2 found them (user, 2026-11-20): uid → (step, chip outline) at the latest step
    (process order) where the layer is on the chip (below the step's own layer) and its outline is the flake there
    (located, edited, placed, drawn …), not a plan, a projection or an earlier position."""
    out: dict[str, tuple[str, list[Poly]]] = {}
    for k in flow.order:
        st = flow.steps.get(k)
        if st is None:
            continue
        present = set(present_layers(spec, k))
        for uid, polys in st.outlines.items():
            how = (st.located.get(uid) or {}).get("how")
            if polys and uid in present and how not in NOT_ON_CHIP_HOW and spec.layer(uid) is not None:
                out[uid] = (k, [[tuple(map(float, q)) for q in poly] for poly in polys])
    return out


def layout_frame(spec: DeviceSpec, fixed: dict[str, tuple[str, list[Poly]]]) -> tuple[np.ndarray, np.ndarray] | None:
    """The Flake-layout frame → chip map (rotation ± reflection, translation; scale 1) set by the fabricated flakes: the
    lowest one whose chip outline is its traced border moved (same points) keeps its Flake-layout place; else the lowest
    one with a traced border keeps its middle; else the lowest one sits at the origin."""
    order = [l for l in spec.layers[1:] if l.uid in fixed]
    if not order:
        return None
    for layer in order:
        polys = fixed[layer.uid][1]
        if layer.outline and len(polys) == 1 and len(polys[0]) == len(layer.outline) >= 3:
            return _rigid([tuple(q) for q in layer.outline], polys[0])
    for layer in order:
        if layer.outline:
            c, d = geo.centroid(fixed[layer.uid][1][0]), geo.centroid(layer.outline)
            return np.eye(2), np.array([c[0] - d[0], c[1] - d[1]])
    c = geo.centroid(fixed[order[0].uid][1][0])
    return np.eye(2), np.array(c, float)


def to_layout(frame: tuple[np.ndarray, np.ndarray], poly) -> Poly:
    m, t = frame
    pts = (np.asarray(poly, float) - t) @ np.linalg.inv(m).T
    return [(float(x), float(y)) for x, y in pts]


def layout_view(spec: DeviceSpec, flow: Flow) -> dict:
    """What Flake layout and the Structure tab show of Stage 2: {"fixed": {uid: [polys in the Flake-layout frame]},
    "step": {uid: step}, "frame": (m, t) | None}. Fabricated flakes are fixed there — shape and place from the chip —
    while the flakes still to come stay where the user puts them in Flake layout."""
    fixed = on_chip_outlines(spec, flow)
    frame = layout_frame(spec, fixed)
    if frame is None:
        return {"fixed": {}, "step": {}, "frame": None}
    return {"fixed": {u: [to_layout(frame, poly) for poly in polys] for u, (_k, polys) in fixed.items()},
            "step": {u: k for u, (k, _p) in fixed.items()}, "frame": frame}


def _follow_image(layer, old: Poly | None, new: Poly) -> None:
    """The layer's image follows its border from ``old`` to ``new``: the rigid part (same points: rotation ± reflection
    and shift; else the shift of the middle)."""
    if not (layer.image or {}).get("um_per_px") or not old:
        return
    if len(old) == len(new):
        m, t = _rigid([tuple(q) for q in old], [tuple(q) for q in new])
    else:
        a, b = geo.centroid(old), geo.centroid(new)
        m, t = np.eye(2), np.array([b[0] - a[0], b[1] - a[1]])
    layer.image = _image_after(layer.image, m, t)


#: ``spec.stage2[BEFORE_CHIP][uid]`` = a flake's traced border and its image's place before the chip shape replaced them
#: (user, 2026-12-14: an outline drawn at a step, then deleted → the flake goes back to its own shape and planned place).
BEFORE_CHIP = "before_chip"
IMAGE_PLACE_KEYS = ("x", "y", "angle_deg", "mirror", "placed", "trace")


def sync_layout_from_chip(spec: DeviceSpec, flow: Flow, config: LabConfig | None = None) -> list[str]:
    """Flakes found on the chip → their traced borders (Flake layout, Flake images, the Structure tab) take the shape and
    place they have on the chip, in the Flake-layout frame (user, 2026-11-20: overwrite with the identified shape). The
    image follows (it stays under the border). Returns the layers changed — the caller marks them as synced, so the
    change is not carried back onto the chip (it came from there)."""
    view = layout_view(spec, flow)
    changed = []
    kept = spec.stage2.setdefault(BEFORE_CHIP, {}) if isinstance(spec.stage2, dict) else {}
    # a flake no longer on the chip at any step (its outline drawn, then deleted): back to its own traced border and place
    for uid in [u for u in kept if u not in view["fixed"]]:
        rec, layer = kept.pop(uid), spec.layer(uid)
        if layer is None or (layer.image or {}).get("trace", {}).get("how") not in ("chip", None):
            continue                                       # traced again by hand since: that border stands
        layer.outline = [list(map(float, q)) for q in rec["outline"]] if rec.get("outline") else None
        if layer.image is not None:
            for k in IMAGE_PLACE_KEYS:
                if k in (rec.get("image") or {}):
                    layer.image[k] = copy.deepcopy(rec["image"][k])
                else:
                    layer.image.pop(k, None)
        changed.append(uid)
    # … and one whose border the chip replaced before that was kept (no record): traced again from its own image
    if config is not None:
        from . import thickness
        for layer in spec.layers[1:]:
            if (layer.uid in view["fixed"] or layer.uid in kept
                    or ((layer.image or {}).get("trace") or {}).get("how") != "chip"):
                continue
            got = thickness.retrace_from_image(spec, layer, config)
            if got is None:
                continue
            layer.outline = [[float(x), float(y)] for x, y in got[0]]
            layer.image["trace"] = got[1]
            changed.append(layer.uid)
    for uid, polys in view["fixed"].items():
        layer = spec.layer(uid)
        new = max(polys, key=lambda q: abs(geo.poly_area(q)))
        old = layer.outline
        if old and len(old) == len(new) and np.allclose(np.asarray(old, float), np.asarray(new, float), atol=1e-6):
            continue
        if uid not in kept:                                # the traced border and its image's place, before the chip's
            kept[uid] = {"outline": [list(map(float, q)) for q in old] if old else None,
                         "image": {k: copy.deepcopy(v) for k, v in (layer.image or {}).items() if k in IMAGE_PLACE_KEYS}}
        _follow_image(layer, old, new)
        layer.outline = [[float(x), float(y)] for x, y in new]
        if layer.image is not None:
            layer.image.setdefault("trace", {})["how"] = "chip"
        changed.append(uid)
    return changed


def _plan_frame(spec: DeviceSpec, flow: Flow) -> tuple[np.ndarray, np.ndarray] | None:
    frame = layout_frame(spec, on_chip_outlines(spec, flow)) or auto_chip_frame(spec, flow)
    if frame is None or np.linalg.det(frame[0]) < 0:      # a mirrored frame cannot be a plan (turn + shift)
        return None
    return frame


def plan_from_layout(spec: DeviceSpec, flow: Flow, uid: str, skip: "FlowStep | None" = None) -> bool:
    """A flake not fabricated yet, moved / turned in Flake layout → its plan at every step that has one (user, 2026-11-20:
    the two are linked): the planned outline = the Flake-layout border through the frame the fabricated flakes set."""
    layer = spec.layer(uid)
    frame = _plan_frame(spec, flow)
    if layer is None or not layer.outline or frame is None or uid in on_chip_outlines(spec, flow):
        return False
    m, t = frame
    c = np.asarray(geo.centroid(layer.outline), float)
    cx, cy = m @ c + t
    angle = math.degrees(math.atan2(m[1, 0], m[0, 0]))
    done = False
    for st in flow.steps.values():
        if st is skip or uid not in st.plan:
            continue
        e = st.plan[uid]
        same = (abs(e["cx"] - cx) < 1e-9 and abs(e["cy"] - cy) < 1e-9
                and abs(math.remainder(e.get("angle", 0.0) - angle, 360.0)) < 1e-9)
        e.update({"cx": float(cx), "cy": float(cy), "angle": float(angle)})
        apply_plan(spec, st)
        done = done or not same
    return done


def layout_from_plan(spec: DeviceSpec, flow: Flow, st: "FlowStep", uid: str) -> bool:
    """A plan moved / turned on the EBL canvas → the flake's border in Flake layout (and the Structure tab) moves with it;
    the plans at the other steps follow. Shape kept (rigid)."""
    layer = spec.layer(uid)
    frame = _plan_frame(spec, flow)
    if layer is None or not layer.outline or frame is None or uid not in st.plan:
        return False
    new = to_layout(frame, planned_outline(layer.outline, st.plan[uid]))
    old = layer.outline
    if np.allclose(np.asarray(old, float), np.asarray(new, float), atol=1e-9):
        return False
    _follow_image(layer, old, new)
    layer.outline = [[float(x), float(y)] for x, y in new]
    if layer.image is not None:
        layer.image["placed"] = True
    # the plan here, rebuilt from the moved border, is the same outline: express it through the frame
    plan_from_layout(spec, flow, uid)
    return True


#: Flake layout › Auto design's planned metal (user, 2026-11-21), kept in ``spec.stage2["auto_design"]`` in the Flake-layout
#: frame: stack-layer function → the plan's key. Shown in Flake layout and the Structure tab until Stage 2 generates that
#: step's pattern (which then takes its place).
AUTO_PLAN_KEY = "auto_design"
AUTO_PLAN_PATTERNS = {"hall_bar_contacts": "fingers", "contact_gate": "comb", "leads": "zones"}
#: The graphene metal-gate workflow's planned metal (user, 2026-12-08; ``autolayout_gr``): metal layer function → the key in
#: ``plan["gr"]["metal"]``, and the Stage 2 step / purposes that replace it once generated.
GR_PLAN_PATTERNS = {"bottom_gate": "bottom_gate", "top_gate": "top_gate", "hall_bar_contacts": "contacts"}
GR_PATTERN_LAYERS = {"bottom_gate": ("metal_bottom_gate", ("bottom_gate",)), "top_gate": ("metal_top_gate", ("top_gate",)),
                     "hall_bar_contacts": ("contacts", ("contacts",))}


def auto_chip_frame(spec: DeviceSpec, flow: "Flow | None") -> tuple[np.ndarray, np.ndarray] | None:
    """Flake layout → chip as the graphene auto design planned the drop of the stack on the bottom gate (only while no flake
    is on the chip: then the fabricated flakes set the frame)."""
    plan = (spec.stage2 or {}).get(AUTO_PLAN_KEY)
    fr = (plan or {}).get("gr", {}).get("chip_frame") if isinstance(plan, dict) else None
    if not fr or (flow is not None and not gr_mode(flow)):
        return None
    (a, b), (c, d), (tx, ty) = fr
    return np.array([[a, b], [c, d]], float), np.array([tx, ty], float)


def _gr_plan_frames(spec: DeviceSpec, flow: "Flow", view: dict | None = None):
    """(plan frame, current frame): Flake layout → chip as the graphene auto design planned it, and as the flakes on the
    chip set it now (the plan's own while none is). None without a graphene plan."""
    plan_fr = auto_chip_frame(spec, flow)
    if plan_fr is None:
        return None
    view = view or layout_view(spec, flow)
    return plan_fr, (view["frame"] if view.get("frame") is not None else plan_fr)


def plan_to_view(spec: DeviceSpec, flow: "Flow", polys: list[Poly], view: dict | None = None) -> list[Poly]:
    """The graphene auto design's metal (Flake-layout frame as planned) where it goes now (user, 2026-12-16: the bottom gate
    always aligned with the top gate). The plan sits on the bottom gate: through the plan's frame onto the chip, then back
    through the frame the flakes on the chip set — when the stack was found turned or shifted against the plan, the planned
    top gate, arms and etches follow the real bottom gate (they are written after the drop, on it)."""
    fr = _gr_plan_frames(spec, flow, view)
    if fr is None or not polys:
        return polys
    (pm, pt), cur = fr
    if np.allclose(pm, cur[0], atol=1e-9) and np.allclose(pt, cur[1], atol=1e-6):
        return polys
    return [to_layout(cur, [(float(x), float(y)) for x, y in np.asarray(q, float) @ pm.T + pt]) for q in polys]


def _pattern_layer(layer, flow: "Flow | None"):
    """(step, purposes) of a patterned metal layer for Flake layout / the Structure tab, or None."""
    if layer.function in GR_PATTERN_LAYERS and (flow is None or gr_mode(flow)) and ebl_steps.is_metal(layer):
        if flow is not None or layer.function != "hall_bar_contacts":
            return GR_PATTERN_LAYERS[layer.function]
    return PATTERN_LAYERS.get(layer.function)


def auto_plan(spec: DeviceSpec) -> dict | None:
    """The metal parts the auto design planned when its layout was applied (fingers, contact gate, gate-contact places),
    or None."""
    plan = (spec.stage2 or {}).get(AUTO_PLAN_KEY)
    return plan if isinstance(plan, dict) and (plan.get("fingers") or plan.get("comb") or plan.get("zones") or plan.get("gr")) \
        else None


def auto_plan_polys(plan: dict | None, function: str) -> list[Poly]:
    if plan and plan.get("gr"):
        got = (plan["gr"].get("metal") or {}).get(GR_PLAN_PATTERNS.get(function, ""), [])
        return [[(float(x), float(y)) for x, y in poly] for poly in got if len(poly) >= 3]
    if not plan or function not in AUTO_PLAN_PATTERNS:
        return []
    got = plan.get(AUTO_PLAN_PATTERNS[function]) or []
    if isinstance(got, dict):
        got = list(got.values())
    return [[(float(x), float(y)) for x, y in poly] for poly in got if len(poly) >= 3]


def _pattern_frame(spec: DeviceSpec, flow: Flow, view: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """Flake-layout frame → chip for the patterns: the fabricated flakes' frame, else one from the outlines Stage 2 has at
    all (a plan is the traced border turned and moved, so it fixes the frame too)."""
    if view["frame"] is not None:
        return view["frame"]
    af = auto_chip_frame(spec, flow)
    if af is not None:
        return af
    every: dict[str, tuple[str, list[Poly]]] = {}
    for k in flow.order:
        st = flow.steps.get(k)
        for uid, polys in ((st.outlines.items()) if st is not None else ()):
            if polys and spec.layer(uid) is not None:
                every[uid] = (k, [[tuple(map(float, q)) for q in poly] for poly in polys])
    return layout_frame(spec, every)


def layout_patterns(spec: DeviceSpec, flow: Flow, view: dict | None = None,
                    sources: dict | None = None) -> dict[str, list[Poly]]:
    """The patterned metal in the Flake-layout frame, per stack layer: Stage 2's fingers, contact gate and electrodes where
    that step has generated them (clipped to a window round the flakes, ``STRUCTURE_WINDOW``), else the auto design's
    planned metal (``auto_plan``). For the Structure tab and Flake layout's metal parts. ``sources`` (if given) gets
    uid → "stage2" | "plan"."""
    view = view or layout_view(spec, flow)
    plan = auto_plan(spec)
    frame = _pattern_frame(spec, flow, view)
    if frame is None and plan is None:
        return {}
    window = None
    if frame is not None:
        flakes = [poly for polys in view["fixed"].values() for poly in polys]
        flakes += [[tuple(q) for q in l.outline] for l in spec.layers[1:]
                   if l.uid not in view["fixed"] and l.outline and l.function not in PATTERN_LAYERS]
        pts = [q for poly in flakes for q in poly]
        if pts:
            xs, ys = [q[0] for q in pts], [q[1] for q in pts]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            m = STRUCTURE_WINDOW * max(x1 - x0, y1 - y0) + 5.0
            window = geo.region(geo.rect(x0 - m, y0 - m, x1 + m, y1 + m))
    out: dict[str, list[Poly]] = {}
    for layer in spec.layers[1:]:
        kp = _pattern_layer(layer, flow)
        if kp is None:
            continue
        k, purposes = kp
        st = flow.steps.get(k)
        raw = [q for purpose in purposes for q in ((st.shapes.get(purpose) or []) if st else [])]
        if raw:                                         # generated in Stage 2: replaces the plan
            if frame is not None and window is not None:
                polys = geo.to_polys(geo.regions([to_layout(frame, q) for q in raw]).merged() & window)
                if polys:
                    out[layer.uid] = polys
                    if sources is not None:
                        sources[layer.uid] = "stage2"
            continue
        polys = auto_plan_polys(plan, layer.function)
        if plan and plan.get("gr"):
            polys = plan_to_view(spec, flow, polys, view)
        if polys:
            out[layer.uid] = polys
            if sources is not None:
                sources[layer.uid] = "plan"
    return out


def not_yet_on_chip(spec: DeviceSpec, flow: Flow, key: str) -> dict[str, Poly]:
    """Flakes not on the chip at step ``key`` (above its own layer) with no outline there, at the place Flake layout gives
    them on the chip (through the frame the fabricated flakes set): for the EBL canvas's "planned" layers."""
    st = flow.steps.get(key)
    frame = layout_frame(spec, on_chip_outlines(spec, flow)) or auto_chip_frame(spec, flow)
    if st is None or frame is None:
        return {}
    present = set(present_layers(spec, key))
    m, t = frame
    out = {}
    for layer in spec.layers[1:]:
        if layer.uid in present or st.outlines.get(layer.uid) or not layer.outline or layer.function in PATTERN_LAYERS:
            continue
        out[layer.uid] = [(float(x), float(y)) for x, y in np.asarray(layer.outline, float) @ m.T + t]
    return out


# ====================================================================== etches in Flake layout and the Structure tab
#: The etch steps (no layer of their own) → the purpose of their exposure (user, 2026-12-10: "for all stacks requiring
#: etch, show the etching border in Flake layout; in Structure, the stack before or after etch").
ETCH_STEPS = {"board_etch": "board_etch", "stack_etch": "hallbar_etch"}


def etch_patterns(spec: DeviceSpec, flow: Flow, view: dict | None = None, config: LabConfig | None = None) -> list[dict]:
    """The device's etches in process order, in the Flake-layout frame: [{"step", "name", "mask" (the exposure: what the
    etch removes), "source": "stage2" | "plan"}]. Stage 2's exposure where that step has one (generated or drawn), else
    the graphene auto design's plan (the Hall-bar etch it planned; the board etch = the flakes there, grown by
    ``ebl.etch_mask_overhang_um`` when set, minus the kept window). An etch with neither is left out."""
    view = view or layout_view(spec, flow)
    plan = auto_plan(spec)
    gr = (plan or {}).get("gr") or {}
    frame = None
    out = []
    for k in flow.order:
        purpose = ETCH_STEPS.get(k)
        if purpose is None:
            continue
        st = flow.steps.get(k)
        raw = [q for q in ((st.shapes.get(purpose) or []) if st else []) if len(q) >= 3]
        mask, src = [], ""
        if raw:
            frame = frame or _pattern_frame(spec, flow, view)
            if frame is not None:
                mask, src = [to_layout(frame, q) for q in raw], "stage2"
        if not mask and gr:
            mask, src = _planned_etch(spec, flow, k, gr, view, config), "plan"
        if mask:
            e = {"step": k, "name": STEPS[k].name, "mask": mask, "source": src}
            if src == "plan" and k == "board_etch":        # what it keeps: nothing else of the stack is left after it
                e["keep"] = _planned_kept(spec, flow, gr, view, config) or plan_to_view(spec, flow, [
                    [(float(x), float(y)) for x, y in q] for q in ((gr.get("metal") or {}).get("kept") or []) if len(q) >= 3], view)
            out.append(e)
    return out


def _planned_etch(spec: DeviceSpec, flow: Flow, key: str, gr: dict, view: dict, config: LabConfig | None) -> list[Poly]:
    """The exposure of etch step ``key`` as the graphene auto design planned it (Flake-layout frame, on the real bottom
    gate: ``plan_to_view``), or []."""
    metal = gr.get("metal") or {}
    P = lambda v: plan_to_view(spec, flow, [[(float(x), float(y)) for x, y in poly] for poly in (v or []) if len(poly) >= 3],   # noqa: E731
                               view)
    frames = _gr_plan_frames(spec, flow, view)
    if key == "stack_etch":
        got = P(metal.get("hallbar_etch"))
        if got or config is None or not gr.get("layout") or frames is None:
            return got
        try:                                            # a plan applied before 2026-12-10: rebuilt from its Hall bar
            lay = gh.GrLayout.from_json(gr["layout"])
            gp = gh.GrParams.from_config(config)
            return [to_layout(frames[1], q) for q in lay.frame.polys_chip(gh.hallbar_etch(lay, gp))]
        except (MissingValues, KeyError, TypeError, ValueError):
            return []
    if key == "board_etch":
        kept = _planned_kept(spec, flow, gr, view, config) or P(metal.get("kept"))
        if not kept:
            return []
        present = set(present_layers(spec, key))
        flakes = []
        for layer in spec.layers[1:]:
            if layer.uid not in present or ebl_steps._metal_part(layer):
                continue
            flakes += view["fixed"].get(layer.uid) or ([[tuple(q) for q in layer.outline]] if layer.outline else [])
        if not flakes:
            return []
        over = config.value("ebl.etch_mask_overhang_um") if config is not None else None
        reg = geo.regions(flakes).merged()
        if over:
            reg = geo.sized(reg, float(over))
        return geo.to_polys(reg - geo.regions(kept).merged())
    return []


def _planned_kept(spec: DeviceSpec, flow: Flow, gr: dict, view: dict, config: LabConfig | None) -> list[Poly]:
    """The window the planned board etch keeps (Flake-layout frame), rebuilt from the plan's Hall bar with the strip round
    the top-gate lead ending where it leaves the graphene as it lies now (``gh.kept_end_for``; plans before 2026-12-14 kept
    it on ``gr.tg_exit_clearance_um`` past every graphene nearby). [] when it cannot be rebuilt (the stored window is used)."""
    frames = _gr_plan_frames(spec, flow, view)
    if config is None or not gr.get("layout") or frames is None:
        return []
    fr = frames[1]                                     # the Hall bar lies on the chip's bottom gate: chip ↔ layout as now
    try:
        lay = gh.GrLayout.from_json(gr["layout"])
        gp = gh.GrParams.from_config(config)
    except (MissingValues, KeyError, TypeError, ValueError):
        return []
    graphene = []
    for layer in spec.layers:
        if layer.function != "device_layer":
            continue
        polys = view["fixed"].get(layer.uid) or ([[tuple(q) for q in layer.outline]] if layer.outline else [])
        graphene += [[(float(x), float(y)) for x, y in np.asarray(q, float) @ fr[0].T + fr[1]] for q in polys]
    end = gh.kept_end_for(lay, graphene, gp)
    if end is not None:
        lay.kept_end = end
    return [to_layout(fr, q) for q in lay.frame.polys_chip(gh.kept_region(lay, gp))]


def _solid(reg) -> list[Poly]:
    """``reg``'s pieces without the slivers a boolean leaves along shared edges (narrower than 20 nm)."""
    keep = kdb.Region()
    for poly in reg.each_merged():
        r = kdb.Region(poly)
        if not geo.sized(r, -0.01).is_empty():
            keep.insert(poly)
    return geo.to_polys(keep)


def etched_footprints(spec: DeviceSpec, flakes: dict[str, list[Poly]], pats: dict[str, list[Poly]],
                      etches: list[dict]) -> dict[str, list[Poly]]:
    """The flakes after every etch (Flake-layout frame): each etch removes its exposure from every flake on the chip at that
    step, but where metal written before it lies over the flake (a metal top gate protects the channel under it). Metal is
    not etched."""
    out = {u: list(p) for u, p in flakes.items()}
    for e in etches:
        present = set(present_layers(spec, e["step"]))
        mask = geo.regions(e["mask"]).merged()
        for uid, polys in list(out.items()):
            layer = spec.layer(uid)
            if uid not in present or layer is None or ebl_steps._metal_part(layer) or not polys:
                continue
            idx = spec.layers.index(layer)
            guard = [q for u2, ps in pats.items() if u2 in present and spec.layer(u2) is not None
                     and spec.layers.index(spec.layer(u2)) > idx and ebl_steps._metal_part(spec.layer(u2)) for q in ps]
            cut = (mask - geo.regions(guard).merged()) if guard else mask
            left = geo.regions(polys).merged() - cut
            if e.get("keep"):                              # the board etch: only its kept window is left of the stack
                left = left & (geo.regions(e["keep"]).merged() + geo.regions(guard).merged())
            out[uid] = _solid(left)
    return out


def structure_footprints(spec: DeviceSpec, flow: Flow, etched: bool = False,
                         config: LabConfig | None = None) -> tuple[dict[str, list[Poly]], str] | None:
    """The 3D stack of the Structure tab once a flake is on the chip (user, 2026-11-19 / 20) or the auto design has planned
    the metal (2026-11-21), in the Flake-layout frame: fabricated flakes as Stage 2 found them, the flakes still to come
    where Flake layout has them, and the patterned metal (fingers, contact gate, electrodes) as Stage 2 generated it, else
    as the auto design planned it (``layout_patterns``; neither = nothing drawn). Centred on the twisted region (else the
    flakes). None while there is neither. ``etched`` (user, 2026-12-10): the flakes after the device's etches
    (``etch_patterns`` / ``etched_footprints``)."""
    view = layout_view(spec, flow)
    frame = view["frame"]
    sources: dict[str, str] = {}
    pats = layout_patterns(spec, flow, view, sources)
    if frame is None and not pats:
        return None
    flakes: dict[str, list[Poly]] = dict(view["fixed"])
    for layer in spec.layers[1:]:
        if layer.uid not in flakes and layer.outline and layer.function not in PATTERN_LAYERS:
            flakes[layer.uid] = [[tuple(q) for q in layer.outline]]
    etches = etch_patterns(spec, flow, view, config) if etched else []
    if etches:
        flakes = etched_footprints(spec, flakes, pats, etches)
    pts = [q for polys in flakes.values() for poly in polys for q in poly] or \
          [q for polys in pats.values() for poly in polys for q in poly]
    xs, ys = [q[0] for q in pts], [q[1] for q in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    tw = next((flow.steps[k].twisted for k in reversed(flow.order) if flow.steps.get(k) and flow.steps[k].twisted), None)
    plan = auto_plan(spec)
    if tw and frame is not None:
        bx0, by0, bx1, by1 = geo.bbox(geo.regions([to_layout(frame, q) for q in tw]).merged())
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    elif plan and (plan.get("fingers") or plan.get("comb")):
        bx0, by0, bx1, by1 = geo.bbox(geo.regions(auto_plan_polys(plan, "hall_bar_contacts")
                                                  + auto_plan_polys(plan, "contact_gate")).merged())
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    elif plan and plan.get("gr") and (plan["gr"].get("metal") or {}).get("arms"):
        bx0, by0, bx1, by1 = geo.bbox(geo.regions(plan_to_view(spec, flow, [[tuple(q) for q in p] for p in plan["gr"]["metal"]["arms"]],
                                                            view)).merged())
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    else:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    out: dict[str, list[Poly]] = {}
    patterns, planned = [], []
    for layer in spec.layers[1:]:
        kp = _pattern_layer(layer, flow)
        if kp is not None:
            polys = pats.get(layer.uid) or []
            if not polys:
                out[layer.uid] = []                    # not designed yet: nothing drawn
                continue
            (planned if sources.get(layer.uid) == "plan" else patterns).append(STEPS[kp[0]].name)
        elif layer.uid in flakes:
            polys = flakes[layer.uid]
        else:
            continue
        out[layer.uid] = [[(x - cx, y - cy) for x, y in poly] for poly in polys]
    on = [spec.layer(u).label for u in view["fixed"]]
    bits = [f"On the chip (from Stage 2): {', '.join(on)}; the others where Flake layout has them" if on
            else "The flakes where Flake layout has them"]
    if patterns:
        bits.append(f"patterns: {', '.join(patterns)}")
    if planned:
        bits.append(f"planned by the auto design: {', '.join(planned)}")
    if etches:
        bits.append("after " + ", ".join(e["name"] + (" (planned)" if e["source"] == "plan" else "") for e in etches))
    return out, "; ".join(bits)


# ====================================================================== the rule report (Check)
def _row(rule, required, found, status, where=None, key=None, unit="", label=None, rule_id=None):
    return {"rule": rule, "required": required, "found": found, "status": status, "where": list(where or []), "key": key,
            "unit": unit, "label": label or rule, "rule_id": rule_id or key}


#: Check rows → the lab value behind them (a MissingItem key: "rule:<id>" / "preset:<key>"), for "Change rule" on an error.
ROW_RULES = (("Fingers inside the bottom hBN", "preset:fingers.bbn_margin_um"),
             ("Contact-gate bus off the TMD", "preset:cg.bus_tmd_gap_um"),
             ("Contact gate on ", "preset:cg.hbn_margin_um"),
             (" off the other conductors", "preset:electrodes.gate_contact_clearance_um"),
             ("Electrodes off bubbles, cracks and stray flakes", "rule:ebl.defect_clearance_um"),
             ("Electrodes land on their bond-pad leads", "preset:electrodes.pad_landing_um"))


def _limit_rows(purpose: str, reg, config: LabConfig) -> list[dict]:
    rows = []
    name = PURPOSE_NAMES.get(purpose, purpose.replace("_", " "))
    for rid, kind, sev in (("ebl.contact_width_min_um", "width", "violated"), ("ebl.electrode_width_target_um", "width", "warning"),
                           ("ebl.contact_spacing_min_um", "space", "violated"), ("ebl.electrode_spacing_target_um", "space", "warning")):
        rule = config.rules.get(rid)
        limit = config.value(rid)
        what = f"{name}: {'width' if kind == 'width' else 'spacing'} ≥ {'hard minimum' if sev == 'violated' else 'design target'}"
        if limit is None:
            rows.append(_row(what, "not set", "—", "missing", key=f"rule:{rid}", unit="µm", label=rule.description if rule else rid))
            continue
        pts = geo.width_violations(reg, limit) if kind == "width" else geo.space_violations(reg, limit)
        rows.append(_row(what, f"{limit:g} µm" + (f" ({rule.status})" if rule and rule.status not in ("approved",) else ""),
                         f"{len(pts)} place(s) below" if pts else "all above", sev if pts else "met", pts[:5], rule_id=f"rule:{rid}"))
    return rows


def rule_report(spec: DeviceSpec, flow: Flow, key: str, config: LabConfig) -> list[dict]:
    """Every rule the step's pattern is held to, with what is required, what was found and a status:
    "met", "violated" (an error), "warning" (below a design target), "missing" (a value nobody gave:
    ``key`` is its MissingItem key) or "unchecked" (an input such as an outline is not there)."""
    st = flow.step(key)
    rows: list[dict] = []
    if not st.shapes:
        return [_row("Pattern generated", "Generate first", "nothing drawn", "unchecked")]
    for purpose, polys in gds_shapes(st.shapes).items():          # the electrode groups together: one GDS layer
        if polys and not purpose.startswith("ref_") and purpose not in ETCH_PURPOSES:      # (etch masks are not metal)
            rows += _limit_rows(purpose, geo.regions(polys).merged(), config)
    p = params_for(st, config)
    arr = _array_of(flow, key)
    hb = flow.steps.get("hall_bars")
    fingers = geo.regions(pattern_shapes(flow, key, "hall_bars").get("prepattern_contacts", []) if key != "hall_bars"
                          else hb.shapes.get("prepattern_contacts", [])).merged() if hb is not None else kdb.Region()
    if key == "hall_bars" and arr is not None:
        n_drawn = len(st.shapes.get("prepattern_contacts", []))
        rows.append(_row("Finger pairs on the twisted region", f"≥ 1 pair, each tip ≥ {p.min_overlap:g} µm on it",
                         f"{arr.n} pairs" if n_drawn == 2 * arr.n else f"{n_drawn} fingers (edited by hand; the fit had {arr.n} pairs)",
                         "met" if arr.n and n_drawn >= 2 else "violated"))
        bbn = spec.by_role("bottom_hbn")
        polys = st.outlines.get(bbn.uid) if bbn is not None else None
        if p.bbn_margin is None:
            rows.append(_row("Fingers inside the bottom hBN", "margin not set", "—", "missing", key="preset:fingers.bbn_margin_um", unit="µm",
                             label="Finger ends inside the bottom hBN by"))
        elif not polys:
            rows.append(_row("Fingers inside the bottom hBN", f"≥ {p.bbn_margin:g} µm inside", "bottom hBN not located", "unchecked"))
        else:
            out = fingers - geo.sized(geo.regions(polys).merged(), -p.bbn_margin)
            rows.append(_row("Fingers inside the bottom hBN", f"≥ {p.bbn_margin:g} µm inside",
                             "all inside" if out.is_empty() else f"{geo.area(out):.2f} µm² outside", "met" if out.is_empty() else "violated",
                             [geo.centroid(q) for q in geo.to_polys(out)][:5]))
        bg = next((l for l in spec.layers if l.function == "bottom_gate"), None)
        if bg is not None:
            if st.outlines.get(bg.uid):
                gap = geo.region(arr.channel()) - geo.regions(st.outlines[bg.uid]).merged()
                rows.append(_row("Back gate under the whole channel", "channel ⊂ back gate", "covered" if gap.is_empty() else "partly outside",
                                 "met" if gap.is_empty() else "warning", [arr.center] if not gap.is_empty() else []))
            else:
                rows.append(_row("Back gate under the whole channel", "channel ⊂ back gate", "back gate not located", "unchecked"))
    if key == "contact_gate" and arr is None:
        rows.append(_row("Contact gate against the fingers", "the Hall-bar fingers", "Hall bars not generated", "unchecked"))
    if key == "contact_gate" and arr is not None:
        # everything from the contact gate as it is now (generated, edited on the canvas or drawn by hand)
        cg_polys = st.shapes.get("contact_gates", [])
        cg = geo.regions(cg_polys).merged()
        gated = fg.gated_fingers(arr, cg_polys)
        ungated = kdb.Region()
        for f in arr.fingers():
            if f.index not in gated[f.column]:
                ungated.insert(geo.polygon(f.polygon))
        touch = cg & ungated
        if GATE_SOURCE_DRAIN:
            # every finger under the comb, the source / drain ones too (user, 2026-11-22)
            free = [f"{c} {i + 1}" for c in ("top", "bottom") for i in range(arr.n) if i not in gated[c]]
            rows.append(_row("Every finger gated (source / drain too)", f"all {arr.n} fingers of both columns",
                             f"top {len(gated['top'])} of {arr.n}, bottom {len(gated['bottom'])} of {arr.n}"
                             + (f" (not: {', '.join(free[:6])}{' …' if len(free) > 6 else ''})" if free else ""),
                             "met" if not free else "violated",
                             [geo.centroid(f.polygon) for f in arr.fingers() if f.index not in gated[f.column]][:5]))
        else:
            rows.append(_row("Contact gate off the ungated (source / drain) fingers", "no overlap",
                             "clear" if touch.is_empty() else f"{geo.area(touch):.2f} µm² on them", "met" if touch.is_empty() else "violated",
                             [geo.centroid(q) for q in geo.to_polys(touch)][:5]))
            rows.append(_row("Gated fingers", "the fingers between the source / drain ones",
                             f"top {len(gated['top'])} of {arr.n}, bottom {len(gated['bottom'])} of {arr.n}",
                             "met" if gated["top"] or gated["bottom"] else "violated"))
        if not GATE_SOURCE_DRAIN and not has_source_drain(spec):
            ends = {}
            for column in ("top", "bottom"):
                free = sorted(set(range(arr.n)) - gated[column])
                if free and free == list(range(len(free))):
                    ends[column] = ("first", len(free))
                elif free and free == list(range(arr.n - len(free), arr.n)):
                    ends[column] = ("last", len(free))
                else:
                    ends[column] = (None, len(free))
            ok = all(e[0] for e in ends.values()) and ends["top"][0] != ends["bottom"][0]
            found = ", ".join(f"{c}: {n} ungated at the {('left' if e == 'first' else 'right') if e else 'middle / none'}"
                              for c, (e, n) in ends.items())
            rows.append(_row("Source and drain fingers left ungated", "outer finger(s) of each column, at opposite ends", found,
                             "met" if ok else "violated"))
        bottom = bottom_hbn_under(spec, st, hbn_under(spec, "contact_gate"))
        if bottom:
            off = cg - geo.regions(bottom).merged()
            rows.append(_row("Contact gate on the bottom hBN", "inside it (no bare back gate or step edge under the comb)",
                             "inside" if off.is_empty() else f"{geo.area(off):.2f} µm² off it", "met" if off.is_empty() else "violated",
                             [geo.centroid(q) for q in geo.to_polys(off)][:5]))
        on_gap = cg & geo.sized(geo.region(arr.channel()), -0.01)    # 10 nm: grid rounding of rotated shapes, not an overlap
        depth = 0.0
        if not on_gap.is_empty():
            loc = [q for poly in geo.to_polys(on_gap) for q in arr.to_local(poly)]
            depth = max(arr.params.gap / 2 - abs(v) for _, v in loc)
        rows.append(_row("Contact gate off the channel between the tips", "no overlap",
                         "clear" if on_gap.is_empty() else f"reaches {depth + 0.01:.2f} µm into the gap", "met" if on_gap.is_empty() else "violated",
                         [geo.centroid(q) for q in geo.to_polys(on_gap)][:5]))
        tmd = tmd_outlines(spec, st)
        rule = "Contact-gate bus off the TMD"
        if p.cg_tmd_gap is None:
            rows.append(_row(rule, "gap not set", "—", "missing", key="preset:cg.bus_tmd_gap_um", unit="µm",
                             label="Contact-gate bus from the TMD by"))
        elif not tmd:
            rows.append(_row(rule, f"≥ {p.cg_tmd_gap:g} µm from it", "TMD not located", "unchecked"))
        else:
            # the bus = the comb off the fingers and outside the channel (the teeth lie on the fingers, over the TMD on purpose)
            on_fingers = kdb.Region()
            for f in arr.fingers():
                on_fingers.insert(geo.polygon(f.polygon))
            bus = cg - on_fingers.merged() - geo.region(arr.channel())
            bus = geo.sized(geo.sized(bus, -0.01), 0.01).merged()     # hairlines along the finger edges (grid rounding) are no bus
            near = bus & geo.grown_round(geo.regions(tmd).merged(), p.cg_tmd_gap - 0.01)
            gap = geo.region_distance(bus, geo.regions(tmd).merged())
            found = (f"closer in {geo.area(near):.2f} µm²" if not near.is_empty()
                     else ("no bus" if bus.is_empty() else f"{gap:.2f} µm"))
            rows.append(_row(rule, f"≥ {p.cg_tmd_gap:g} µm from it (as close as that)", found, "met" if near.is_empty() else "warning",
                             [geo.centroid(q) for q in geo.to_polys(near)][:5]))
        hbn = hbn_under(spec, key)
        hp = st.outlines.get(hbn.uid) if hbn is not None else None
        name = f"Contact gate on {hbn.label}" if hbn is not None else "Contact gate on its hBN"
        if p.cg_hbn_margin is None:
            rows.append(_row(name, "margin not set", "—", "missing", key="preset:cg.hbn_margin_um", unit="µm",
                             label="Contact gate inside its hBN by"))
        elif not hp:
            rows.append(_row(name, f"≥ {p.cg_hbn_margin:g} µm inside", "hBN not located", "unchecked"))
        else:
            out = cg - geo.sized(geo.regions(hp).merged(), -(p.cg_hbn_margin - 0.01))     # 10 nm: grid rounding of the trimmed bus
            rows.append(_row(name, f"≥ {p.cg_hbn_margin:g} µm inside", "all inside" if out.is_empty() else f"{geo.area(out):.2f} µm² outside",
                             "met" if out.is_empty() else "violated", [geo.centroid(q) for q in geo.to_polys(out)][:5]))
    if key == "electrodes":
        for g in electrode_groups(spec):
            title, purpose, _fn = ELECTRODE_GROUPS[g]
            polys = st.shapes.get(purpose, [])
            rows.append(_row(f"{title} drawn", "generated (or drawn)", f"{len(polys)} shape(s)", "met" if polys else "violated"))
            if g not in ("top_gate", "bottom_gate") or not polys:
                continue
            try:
                gate, _gr, exposed, keep, unlocated = gate_surroundings(spec, flow, st, g, config)
            except ValueError as exc:
                rows.append(_row(f"{title} on the exposed gate", "touches the gate where no hBN covers it", str(exc), "unchecked"))
                continue
            mine = geo.regions(polys).merged()
            on = mine & exposed
            rows.append(_row(f"{title} on the exposed {gate.label}", "touches the gate where no hBN covers it",
                             f"{geo.area(on):.2f} µm² of contact" if not on.is_empty() else "not on the exposed gate",
                             "met" if not on.is_empty() else "violated", [] if not on.is_empty() else [geo.centroid(polys[0])]))
            touch = mine & keep
            near = (mine & geo.sized(keep, p.contact_clearance)) - touch if not keep.is_empty() else kdb.Region()
            rows.append(_row(f"{title} off the other conductors", f"no contact; ≥ {p.contact_clearance:g} µm wanted",
                             "touches " + f"{geo.area(touch):.2f} µm²" if not touch.is_empty() else
                             ("closer than wanted" if not near.is_empty() else "clear"),
                             "violated" if not touch.is_empty() else ("warning" if not near.is_empty() else "met"),
                             [geo.centroid(q) for q in geo.to_polys(touch if not touch.is_empty() else near)][:5]))
            if unlocated:
                rows.append(_row(f"{title}: flakes above {gate.label}", "located", "not located: " + ", ".join(unlocated), "unchecked"))
        # an electrode over a gate's uncovered flake touches it: a short to that gate
        for g in ("top_gate", "bottom_gate"):
            if g not in electrode_groups(spec):
                continue
            try:
                gate, _gr, exposed, _keep, _u = gate_surroundings(spec, flow, st, g, config)
            except ValueError:
                continue
            others = geo.regions([q for o, (_t, purpose, _f) in ELECTRODE_GROUPS.items() if o != g
                                  for q in st.shapes.get(purpose, [])]).merged()
            short = others & exposed
            rows.append(_row(f"Other electrodes off the exposed {gate.label}", "no contact (it would short to the gate)",
                             "clear" if short.is_empty() else f"{len(geo.to_polys(short))} crossing(s), {geo.area(short):.2f} µm²",
                             "met" if short.is_empty() else "violated", [geo.centroid(q) for q in geo.to_polys(short)][:5]))
    if key == "electrodes":
        # every electrode a separate piece of metal: none may touch another (user, 2026-11-20: crossings leak)
        pieces = [(g, q) for g, (_t, purpose, _f) in ELECTRODE_GROUPS.items() for q in st.shapes.get(purpose, [])]
        regs = [geo.region(q) for _g, q in pieces]
        hits = []
        for i in range(len(regs)):
            for j in range(i + 1, len(regs)):
                if not (regs[i] & regs[j]).is_empty():
                    hits.append(geo.centroid(geo.to_polys(regs[i] & regs[j])[0]))
        if pieces:
            rows.append(_row("Electrodes do not cross each other", "no two electrodes touch", "none touch" if not hits else
                             f"{len(hits)} crossing(s)", "met" if not hits else "violated", hits[:5]))
        # over a gate flake under an hBN: no short, but leakage through the hBN (routed round it when there is a way)
        for g in ("top_gate", "bottom_gate"):
            if g not in electrode_groups(spec):
                continue
            try:
                gate, gate_reg, exposed, _keep, _u = gate_surroundings(spec, flow, st, g, config)
            except ValueError:
                continue
            others = geo.regions([q for o, (_t, purpose, _f) in ELECTRODE_GROUPS.items() if o != g
                                  for q in st.shapes.get(purpose, [])]).merged()
            over = (others & gate_reg) - exposed
            rows.append(_row(f"Other electrodes off the covered {gate.label}", "not over it (leakage through the hBN)",
                             "clear" if over.is_empty() else f"{geo.area(over):.2f} µm² over it",
                             "met" if over.is_empty() else "warning", [geo.centroid(q) for q in geo.to_polys(over)][:5]))
        if debris_at(flow, st.key) and pieces:
            metal = geo.regions([q for _g, q in pieces]).merged()
            dclr = config.value("ebl.defect_clearance_um")
            on, near = [], []
            for d in debris_at(flow, st.key):
                r = geo.region([tuple(q) for q in d["polygon"]])
                if not (metal & r).is_empty():
                    on.append(geo.centroid(d["polygon"]))
                elif dclr and not (metal & geo.sized(r, float(dclr) - 0.01)).is_empty():
                    near.append(geo.centroid(d["polygon"]))
            shared = []                                # one electrode at most over each flake (two would short through it)
            for d in [d for d in debris_at(flow, st.key) if conducting(d)]:
                r = geo.region([tuple(q) for q in d["polygon"]])
                if sum(1 for _g, q in pieces if not (geo.region(q) & r).is_empty()) > 1:
                    shared.append(geo.centroid(d["polygon"]))
            rows.append(_row("No two electrodes over the same stray flake", "at most one each (it may conduct)",
                             "none shared" if not shared else f"{len(shared)} shared", "met" if not shared else "violated",
                             shared[:5]))
            rows.append(_row("Electrodes off bubbles, cracks and stray flakes",
                             f"≥ {dclr:g} µm away" if dclr else "not on them",
                             "clear" if not on and not near else (f"{len(on)} on" if on else "") + (", " if on and near else "")
                             + (f"{len(near)} closer than {dclr:g} µm" if near else ""),
                             "violated" if on else ("warning" if near else "met"), (on + near)[:5]))
        landing = config.preset("electrodes.pad_landing_um")
        if bondpads_for(flow) is not None and st.routes and landing:
            ends = bondpads_for(flow).pad_ends()
            metal = geo.regions([q for _g, q in pieces]).merged()
            thin = []
            for r in st.routes:
                i = r.get("pad_tip")
                if i is None or i >= len(ends):
                    continue
                e = ends[i]
                need = 0.9 * min(landing, e["width"]) * landing / 2
                if geo.area(metal & geo.region(e["poly"])) < need:
                    thin.append(tuple(e["mid"]))
            rows.append(_row("Electrodes land on their bond-pad leads", f"{landing:g} µm square over each lead's end",
                             "all" if not thin else f"{len(thin)} with too little overlap", "met" if not thin else "violated", thin[:5]))
    if key == "electrodes" and bondpads_for(flow) is not None and (st.leads or any(d.get("kind") == "flake" for d in debris_at(flow, key))):
        bp = bondpads_for(flow)
        stat = lead_status(flow, key, bp)
        ends = bp.pad_ends()
        in_use = [r["pad_tip"] for r in st.routes if r.get("pad_tip") is not None]
        bad = [i for i in in_use if i in stat["unavailable"]]
        rows.append(_row("Electrodes off bond-pad leads shorted by graphite", "none on a shorted lead",
                         "none" if not bad else "leads " + ", ".join(str(i + 1) for i in bad), "met" if not bad else "violated",
                         [tuple(ends[i]["mid"]) for i in bad][:5]))
        _txt, enough = leads_text(flow, key, bp, config, spec)
        need = sum(electrodes_needed(spec, flow, config).values())
        free = stat["total"] - len(stat["unavailable"])
        rows.append(_row("Enough usable bond-pad leads", f"{need} (one per electrode)", f"{free} usable of {stat['total']}",
                         "met" if enough else "violated"))
    if key == "electrodes" and st.shapes.get(ELECTRODE_GROUPS["fingers"][1]):
        flakes, unlocated = flakes_over_fingers(spec, st, config)
        if flakes:
            clr = config.preset("electrodes.flake_clearance_um")
            metal = geo.regions(st.shapes[ELECTRODE_GROUPS["fingers"][1]]).merged()
            above = ", ".join(sorted({f[0] for f in flakes}))
            bare = finger_keepout(flakes, config, 0.0)
            on = [tuple(map(float, geo.centroid(q))) for q in geo.to_polys((metal & bare).merged())]
            near = [] if clr is None else [tuple(map(float, geo.centroid(q))) for q in geo.to_polys(
                ((metal & finger_keepout(flakes, config, max(float(clr) - 0.01, 0.0))) - bare).merged())]
            rows.append(_row(f"Hall-bar electrodes off {above}", f"≥ {float(clr):g} µm outside" if clr is not None else "not on them",
                             "clear" if not on and not near else ", ".join(t for t in (f"{len(on)} place(s) on" if on else "",
                                                                                         f"{len(near)} closer" if near else "") if t),
                             "violated" if on else "warning" if near else "met", (on + near)[:5],
                             rule_id="preset:electrodes.flake_clearance_um"))
        if unlocated:
            rows.append(_row("Flakes above the fingers located", "all", "not located: " + ", ".join(unlocated), "unchecked"))
    if st.routes:
        bad = [r for r in st.routes if not r.get("routed_to_pad")]
        rows.append(_row("Every electrode reaches a bond-pad lead", "all routed", f"{len(st.routes) - len(bad)} of {len(st.routes)}",
                         "met" if not bad else "violated", [tuple(r["points_um"][0]) for r in bad][:5]))
    if key in ("hall_bars", "contact_gate") and st.shapes:
        items = [d for d in debris_at(flow, key) if d.get("kind") in AVOID_KINDS and len(d.get("polygon") or []) >= 3]
        if items:
            metal = geo.regions([q for polys in st.shapes.values() for q in polys]).merged()
            clr = config.value("ebl.defect_clearance_um")
            on = [geo.centroid(d["polygon"]) for d in items if not (metal & geo.region([tuple(q) for q in d["polygon"]])).is_empty()]
            near = [geo.centroid(d["polygon"]) for d in items if clr and not (metal & geo.sized(
                geo.region([tuple(q) for q in d["polygon"]]), float(clr) - 0.01)).is_empty()]
            near = [q for q in near if q not in on]
            name = "Fingers" if key == "hall_bars" else "Contact gate"
            rows.append(_row(f"{name} off bubbles and cracks", f"≥ {clr:g} µm away, where they can be" if clr else "not on them",
                             "clear" if not on and not near else (f"{len(on)} on" if on else "")
                             + (", " if on and near else "") + (f"{len(near)} closer" if near else ""),
                             "warning" if on or near else "met", (on + near)[:5], rule_id="rule:ebl.defect_clearance_um"))
    if gr_mode(flow) and key in ebl_steps.GR_STEPS:
        rows += _gr_rows(spec, flow, key, config)
    for r in rows:
        if not r.get("rule_id"):
            r["rule_id"] = next((k for text, k in ROW_RULES if text in r["rule"]), None)
    return rows


def _gr_top_gate_rows(spec, flow, key, st, config, tg, bg_loc, chip) -> list[dict]:
    """The metal top gate as drawn (user, 2026-12-09): a strip parallel to the bottom gate and over it; on the top hBN
    wherever graphene lies under it (the top hBN need not cover the rest of the graphene)."""
    rows = []
    if tg.is_empty():
        return rows
    bg = chip(bg_loc) if not bg_loc.is_empty() else kdb.Region()
    if not bg.is_empty():
        over = (tg & bg).merged()
        if over.is_empty():
            rows.append(_row("Top gate parallel to the bottom gate, over it", "the two metal strips overlap", "no overlap", "violated"))
        else:
            big = max(geo.to_polys(over), key=lambda q: geo.area(geo.region(q)))
            turn = abs(math.remainder(gh.gate_axis([big]) - gh.gate_axis(geo.to_polys(bg)), 180.0))   # longest edges
            rows.append(_row("Top gate parallel to the bottom gate, over it", "along the bottom gate (± 2°)", f"{turn:.1f}° off",
                             "met" if turn <= 2.0 else "violated", [tuple(geo.centroid(big))]))
    try:
        from .autolayout_gr import top_hbn_uids
        tops = top_hbn_uids(spec, config)
    except Exception:                       # noqa: BLE001 — a stack the graphene auto design does not take
        tops = []
    gr = graphene_polys(spec, st)
    if tops and gr:
        hbn = [q for u in tops for q in (st.outlines.get(u) or [])]
        if not hbn:
            rows.append(_row("Top gate on the top hBN wherever graphene is under it", "the top hBN located", "not located", "unchecked"))
        else:
            bare = ((tg & geo.regions(gr).merged()) - geo.regions(hbn).merged()).merged()
            bare = geo.sized(geo.sized(bare, -0.01), 0.01)
            rows.append(_row("Top gate on the top hBN wherever graphene is under it", "no metal on bare graphene",
                             "on the hBN" if bare.is_empty() else f"{geo.area(bare):.2f} µm² on bare graphene",
                             "met" if bare.is_empty() else "violated", [geo.centroid(q) for q in geo.to_polys(bare)][:5]))
    return rows


def _gr_rows(spec: DeviceSpec, flow: Flow, key: str, config: LabConfig) -> list[dict]:
    """Check rows of the graphene metal-gate workflow (the Hall-bar plan, and the step's pattern as it is now)."""
    st = flow.step(key)
    lay = gr_layout(flow, key)
    if key == "metal_bottom_gate":
        return []
    if lay is None:
        return [_row("Hall-bar plan", "fitted at the board etch (or top gate / Hall-bar etch)", "none yet", "unchecked")]
    try:
        gp = gh.GrParams.from_config(config)
    except MissingValues:
        return [_row("Hall-bar plan", "the graphene presets", "some not set", "unchecked")]
    fr = lay.frame
    rows: list[dict] = []
    arms = gh.arms_region(lay, gp, False)
    a, b = lay.tg_band
    body = geo.region(geo.rect(lay.tg_u[0], a, lay.tg_u[1], b))
    chip = lambda reg: geo.regions(fr.polys_chip(reg)).merged()
    where = lambda reg: [tuple(geo.centroid(q)) for q in fr.polys_chip(reg)][:5]
    twisted = st.twisted or twisted_region(spec, st.outlines)
    if twisted:
        m = gp.twisted_margin or 0.0
        tw = fr.reg_local(twisted)
        inside = geo.sized(tw, -m) if m else tw
        out = ((arms + body).merged() - inside).merged()
        rows.append(_row("Hall bar etched out of the twisted region only", f"arms and channel ≥ {m:g} µm inside it",
                         "inside" if out.is_empty() else f"{geo.area(out):.2f} µm² outside", "met" if out.is_empty() else "violated",
                         where(out), rule_id="preset:gr.twisted_margin_um"))
    else:
        rows.append(_row("Hall bar etched out of the twisted region only", "inside the twisted region", "no twisted region", "unchecked"))
    bg = fr.reg_local(bottom_gate_polys(spec, flow, key, st))
    if not bg.is_empty():
        zones = kdb.Region()
        for s_ in lay.strips:
            for end in s_.tips:
                u, v = s_.tip_point(end)
                sg = 1 if end == "top" else -1
                zones.insert(geo.region(geo.rect(u - gp.strip_width / 2, min(v, v - sg * gp.contact_overlap), u + gp.strip_width / 2,
                                                 max(v, v - sg * gp.contact_overlap))))
        close = zones & geo.sized(bg, gp.beyond_bg - 0.001)
        rows.append(_row("Contacted arm ends past the bottom gate (1D contacts)",
                         f"last {gp.contact_overlap:g} µm of each arm ≥ {gp.beyond_bg:g} µm from it",
                         "all clear" if close.is_empty() else f"{len(geo.to_polys(close))} too close", "met" if close.is_empty() else "violated",
                         where(close), rule_id="rule:ebl.device_etch_beyond_bg_um"))
        inset = (body - geo.sized(bg, -gp.tg_inside_bg + 0.001)).merged()
        rows.append(_row("Top gate inside the bottom gate", f"≥ {gp.tg_inside_bg:g} µm from its edges", "inside" if inset.is_empty()
                         else f"{geo.area(inset):.2f} µm² closer", "met" if inset.is_empty() else "warning", where(inset),
                         rule_id="preset:gr.tg_inside_bg_um"))
        gr_here = graphene_polys(spec, st)
        if gr_here:                         # user, 2026-12-09: the graphene never touches the metal bottom gate
            try:
                from .autolayout_gr import bottom_hbn_uids
                under = [q for u in bottom_hbn_uids(spec, config) for q in (st.outlines.get(u) or [])]
            except Exception:               # noqa: BLE001 — a stack the graphene auto design does not take
                under = []
            touch = (geo.regions(gr_here).merged() & chip(bg)) - (geo.regions(under).merged() if under else kdb.Region())
            touch = geo.sized(geo.sized(touch.merged(), -0.01), 0.01)
            rows.append(_row("Graphene off the bare bottom gate", "the bottom hBN under the graphene wherever it is over the gate",
                             "on the hBN" if touch.is_empty() else f"{geo.area(touch):.2f} µm² on the bare gate",
                             "met" if touch.is_empty() else "violated", [geo.centroid(q) for q in geo.to_polys(touch)][:5]))
    gaps = [(t.u - s_.u) - gp.strip_width for s_, t in zip(lay.strips, lay.strips[1:])]
    spacing = geo.space_violations(arms, gp.spacing_min) if gp.spacing_min else []
    target = geo.space_violations(arms, gp.spacing) if gp.spacing else []
    rows.append(_row("Hall-bar arm spacing", f"≥ {gp.spacing_min:g} µm (ebl.arm_spacing_min_um), target {gp.spacing:g} µm",
                     f"{min(gaps):.2f} µm at the ends" if gaps else "—", "violated" if spacing else ("warning" if target else "met"),
                     (spacing or target)[:5], rule_id="rule:ebl.arm_spacing_min_um" if spacing else "rule:ebl.electrode_spacing_target_um"))
    rows.append(_row("Metal top gate width", f"≥ {gp.tg_min_width:g} µm", f"{b - a:.2f} µm", "met" if b - a >= gp.tg_min_width - 1e-9 else "violated",
                     rule_id="rule:ebl.metal_tg_width_min_um"))
    if lay.lead:
        gr = graphene_polys(spec, st) + [list(map(tuple, q)) for q in (twisted or [])]
        lead = (gh.top_gate_region(lay, gp) - gh.kept_region(lay, gp)).merged()
        if gr and gp.tg_exit_clearance is not None:
            near = lead & geo.sized(fr.reg_local(gr), gp.tg_exit_clearance - 0.001)
            rows.append(_row("Top-gate lead leaves the stack out of the graphene", f"≥ {gp.tg_exit_clearance:g} µm from every graphene flake",
                             "clear" if near.is_empty() else f"{geo.area(near):.2f} µm² closer", "met" if near.is_empty() else "violated",
                             where(near), rule_id="preset:gr.tg_exit_clearance_um"))
        bare = lead & geo.sized(bg, gp.spacing) if not bg.is_empty() else kdb.Region()
        rows.append(_row("Top-gate lead off the bare bottom gate", "where the stack is etched away, never over the gate",
                         "clear" if bare.is_empty() else f"{geo.area(bare):.2f} µm² over it", "met" if bare.is_empty() else "violated",
                         where(bare)))
    if key == "board_etch":
        etch = geo.regions(st.shapes.get("board_etch", [])).merged()
        hit = (chip((arms + body).merged()) & etch)
        rows.append(_row("Board etch keeps the whole Hall bar", "the arms and the channel in the kept window",
                         "kept" if hit.is_empty() else f"{geo.area(hit):.2f} µm² etched", "met" if hit.is_empty() else "violated",
                         [geo.centroid(q) for q in geo.to_polys(hit)][:5], rule_id="rule:stack.board_etch_keep_contains_device"))
        flakes, _missing = flakes_on_chip(spec, st, key, config)
        if flakes:
            kept = chip(gh.kept_region(lay, gp))
            left = (geo.regions(flakes).merged() - etch - kept).merged()
            left = geo.sized(geo.sized(left, -0.05), 0.05)
            rows.append(_row("Board etch clears every flake round the window", "nothing left outside the kept window",
                             "all exposed" if left.is_empty() else f"{geo.area(left):.2f} µm² not exposed", "met" if left.is_empty() else "warning",
                             [geo.centroid(q) for q in geo.to_polys(left)][:5]))
    if key == "metal_top_gate":
        tg = geo.regions(st.shapes.get("top_gate", [])).merged()
        miss = (chip(body) - tg).merged()
        rows.append(_row("Top gate over the whole channel", "the plan's band, source to drain", "covered" if miss.is_empty()
                         else f"{geo.area(miss):.2f} µm² not covered", "met" if miss.is_empty() else "violated",
                         [geo.centroid(q) for q in geo.to_polys(miss)][:5]))
        rows += _gr_top_gate_rows(spec, flow, key, st, config, tg, bg, chip)
    if key == "stack_etch":
        etch = geo.regions(st.shapes.get("hallbar_etch", [])).merged()
        hit = chip(gh.arms_region(lay, gp)) & etch
        rows.append(_row("Hall-bar etch keeps the arms", "no exposure on an arm", "kept" if hit.is_empty() else f"{geo.area(hit):.2f} µm² exposed",
                         "met" if hit.is_empty() else "violated", [geo.centroid(q) for q in geo.to_polys(hit)][:5]))
        kept = chip(gh.kept_region(lay, gp) & gh.hallbar_square(lay, gp))
        tgr = geo.regions([q for k in flow.order for q in (flow.steps[k].shapes.get("top_gate", []) if flow.steps.get(k) else [])]).merged()
        if tgr.is_empty():
            tgr = chip(gh.top_gate_region(lay, gp))
        left = (kept - etch - chip(gh.arms_region(lay, gp)) - tgr).merged()
        left = geo.sized(geo.sized(left, -0.02), 0.02)
        rows.append(_row("No graphene left round the arms", "the kept window exposed but the arms and the top gate",
                         "all exposed" if left.is_empty() else f"{geo.area(left):.2f} µm² left", "met" if left.is_empty() else "violated",
                         [geo.centroid(q) for q in geo.to_polys(left)][:5]))
    if key in ("contacts", "electrodes"):
        polys = st.shapes.get("contacts") or [q for g in ELECTRODE_GROUPS for q in st.shapes.get(ELECTRODE_GROUPS[g][1], [])]
        armc = [chip(gh.strip_region(s_, gp)) for s_ in lay.strips]
        tgr = geo.regions([q for k in flow.order for q in (flow.steps[k].shapes.get("top_gate", []) if flow.steps.get(k) else [])]).merged()
        bgr = geo.regions(bottom_gate_polys(spec, flow, key, st)).merged()
        shorts = []
        for q in geo.to_polys(geo.regions(polys).merged()):
            r = geo.region(q)
            n = sum(1 for x in armc if not (x & r).is_empty()) + (not (tgr & r).is_empty()) + (not (bgr & r).is_empty())
            if n > 1:
                shorts.append(geo.centroid(q))
        rows.append(_row("Each contact on one arm end or one gate only", "no electrode joins two of them", "none joined" if not shorts
                         else f"{len(shorts)} electrode(s) join two", "met" if not shorts else "violated", shorts[:5]))
        n_ends = sum(len(s_.tips) for s_ in lay.strips)
        routed = [r for r in st.routes if r.get("group") == "fingers" and r.get("routed_to_pad")]
        rows.append(_row("Every arm end contacted", f"{n_ends} (source, drain, two per probe arm)", f"{len(routed)} routed",
                         "met" if len(routed) >= n_ends else "warning"))
    return rows


def check(spec: DeviceSpec, flow: Flow, key: str, config: LabConfig) -> list[dict]:
    st = flow.step(key)
    others: dict[str, list[Poly]] = {}
    for k, s in flow.steps.items():
        if k != key:
            for purpose, polys in pattern_shapes(flow, key, k).items():         # where they were found written, if found
                others.setdefault(f"{purpose} ({STEPS[k].name if k in STEPS else k})", []).extend(polys)
    metal = {p_: q for p_, q in gds_shapes(st.shapes).items() if p_ not in ETCH_PURPOSES}      # etch masks: their own rows
    others = {k_: q for k_, q in others.items() if not any(k_.startswith(e + " ") for e in ETCH_PURPOSES)}
    issues = fg.check_pattern(metal, config, others)
    if key == "hall_bars" and st.array:
        arr = fg.FingerArray.from_json(st.array)
        bg = next((l for l in spec.layers if l.function == "bottom_gate"), None)
        if bg is not None and st.outlines.get(bg.uid):
            gap = geo.region(arr.channel())
            if (gap - geo.regions(st.outlines[bg.uid]).merged()).is_empty():
                issues.append({"severity": "info", "code": "bg_under_gap", "where": [], "message": "The back gate covers the whole channel between the tips."})
            else:
                issues.append({"severity": "warning", "code": "bg_not_under_gap", "where": [arr.center],
                               "message": f"{bg.label} does not cover the whole channel between the finger tips."})
    if key in ("contact_gate", "electrodes") or (gr_mode(flow) and key in ebl_steps.GR_STEPS):
        for row in rule_report(spec, flow, key, config):
            if row["status"] == "violated" and not (": width" in row["rule"] or ": spacing" in row["rule"]):   # (those are check_pattern's)
                issues.append({"severity": "error", "code": "cg_rule", "where": row["where"], "rule": row.get("rule_id"),
                               "message": f"{row['rule']}: {row['found']} (required: {row['required']})."})
    for r in st.routes:
        if not r.get("routed_to_pad"):
            issues.append({"severity": "error", "code": "unrouted", "where": [tuple(r["points_um"][0])],
                           "message": f"Electrode {r['terminal']} has no bond-pad lead."})
    st.issues = _apply_accepted(st, issues)
    return st.issues


def _accepted_at(st: FlowStep, code: str, pt) -> bool:
    return any(a.get("code") == code and math.hypot(a["x"] - pt[0], a["y"] - pt[1]) < ACCEPT_TOL_UM for a in st.accepted)


def _apply_accepted(st: FlowStep, issues: list[dict]) -> list[dict]:
    """Places of an error the user accepted (the red circle's pop-up) are taken out of it; an error with none left becomes
    "accepted" (kept in the list, not an error: no red circle, export not stopped)."""
    if not st.accepted:
        return issues
    out = []
    for i in issues:
        where = [tuple(p) for p in (i.get("where") or [])]
        if i.get("severity") == "error" and where:
            left = [p for p in where if not _accepted_at(st, i["code"], p)]
            if len(left) < len(where):
                i = dict(i, where=left, accepted=len(where) - len(left))
                if not left:
                    i["severity"] = "accepted"
                    i["message"] = "Accepted: " + i["message"]
        out.append(i)
    return out


def accept_issue(st: FlowStep, issue: dict, pt) -> None:
    """Accept one place of an error (the user's choice: it is fine there)."""
    st.accepted.append({"code": issue["code"], "x": float(pt[0]), "y": float(pt[1]), "message": issue.get("message", "")})
    st.issues = _apply_accepted(st, st.issues)


# ====================================================================== export
#: Purposes of the traced flake outlines in an exported GDS: ``flake:<layer uid>``, one GDS layer per
#: stack layer, asked once and kept in config/layers.json (user, 2026-11-17: export the borders too).
FLAKE_PREFIX = "flake:"


def flake_shapes(spec: DeviceSpec, flow: Flow, keys: list[str]) -> dict[str, list[Poly]]:
    """The flakes' outlines on the chip for a GDS: each layer's outline at the latest of ``keys``
    (process order) that has one, keyed ``flake:<uid>`` (bottom → top)."""
    order = [k for k in flow.order if k in keys and k in flow.steps]
    out: dict[str, list[Poly]] = {}
    for layer in spec.layers[1:]:
        for k in reversed(order):
            polys = flow.steps[k].outlines.get(layer.uid)
            if polys:
                out[FLAKE_PREFIX + layer.uid] = [list(map(tuple, q)) for q in polys]
                break
    return out


def _purpose_name(spec: DeviceSpec | None, purpose: str) -> str:
    if purpose.startswith(FLAKE_PREFIX):
        layer = spec.layer(purpose[len(FLAKE_PREFIX):]) if spec is not None else None
        return f"flake outline: {layer.label if layer is not None else purpose[len(FLAKE_PREFIX):]}"
    return PURPOSE_NAMES.get(purpose, purpose)


def _check_flake_layers(config: LabConfig, purposes) -> None:
    """A flake outline on a layer another purpose uses would merge with it: refuse."""
    used: dict[tuple, list[str]] = {}
    for p in purposes:
        used.setdefault(config.gds_layer(p), []).append(p)
    clash = [ps for ps in used.values() if len(ps) > 1 and any(p.startswith(FLAKE_PREFIX) for p in ps)]
    if clash:
        raise ValueError("A flake outline shares a GDS layer with another purpose (Rules › GDS layers, or config/layers.json): "
                         + "; ".join(" = ".join(ps) for ps in clash))


#: First GDS layer suggested for the traced flake outlines (program choice, 2026-11-18): 100 + the layer's place in the
#: stack (substrate = 100), moved up past any layer already in use — far from the lab's pattern layers 1–8.
FLAKE_LAYER_BASE = 100
LAYER_HINTS = {"prepattern_contacts": "The lab's tWSe2 batch 1 drawings use 5/0 (InnerContacts)",
               "contact_gates": "The lab's tWSe2 batch 1 drawings use 6/0 (CG)",
               "electrodes": "The lab's tWSe2 batch 1 drawings use 7/0 (OuterContacts)",
               "bg_contacts": "The lab's tWSe2 batch 1 drawings put the back-gate contacts on 7/0, with the electrodes",
               "tg_contacts": "Suggested with the electrodes, 7/0, as the lab's drawings do for the back-gate contacts"}


def _used_layers(config: LabConfig) -> set[tuple[int, int]]:
    return {(g.layer, g.datatype) for g in config.layers.values() if not g.is_missing and g.layer is not None}


def suggested_layer(config: LabConfig, purpose: str, spec: DeviceSpec | None = None,
                    taken: set | None = None) -> tuple[tuple[int, int] | None, str]:
    """(layer, datatype) offered for ``purpose`` when it has none, and why. The lab's tWSe2 batch 1 numbers for the
    fingers / contact gate / electrodes (+ gate contacts with the electrodes); the first free layer for the metal top
    gate; 100 + stack position for a flake outline. Suggestions only: the user confirms them in the dialog."""
    used = _used_layers(config) | set(taken or ())
    if purpose in LAYER_SUGGEST:
        return LAYER_SUGGEST[purpose], LAYER_HINTS.get(purpose, "")
    if purpose.startswith(FLAKE_PREFIX):
        uid = purpose[len(FLAKE_PREFIX):]
        idx = next((i for i, l in enumerate(spec.layers) if l.uid == uid), 0) if spec is not None else 0
        n = FLAKE_LAYER_BASE + idx
        while (n, 0) in used:
            n += 1
        return (n, 0), "Program suggestion: 100 + the flake's place in the stack (no lab number for flake outlines)"
    if purpose == "top_gate":
        busy = used | set(LAYER_SUGGEST.values())
        n = 1
        while (n, 0) in busy:
            n += 1
        return (n, 0), "Program suggestion: the first layer no other purpose uses (no lab number for a metal top gate)"
    return None, ""


def _missing_layers(config: LabConfig, purposes, spec: DeviceSpec | None = None) -> list[MissingItem]:
    out, taken = [], set()
    for purpose in purposes:
        lay = config.layers.get(purpose)
        if lay is None or lay.is_missing:
            sug, hint = suggested_layer(config, purpose, spec, taken)
            if sug is not None and (purpose.startswith(FLAKE_PREFIX) or purpose == "top_gate"):
                taken.add(sug)                       # two flakes asked together get different layers
            out.append(MissingItem(f"layer:{purpose}", f"GDS layer/datatype for {_purpose_name(spec, purpose)}", "", "layer",
                                   hint=hint, suggested=list(sug) if sug else None))
    return out


def _with_flakes(spec: DeviceSpec, flow: Flow, keys: list[str], config: LabConfig, sets: list, flakes: bool) -> list:
    """``sets`` plus the flake outlines (asking for their layers) when ``flakes``."""
    if not flakes:
        return sets
    fl = flake_shapes(spec, flow, keys)
    if not fl:
        raise ValueError("No flake outline on the chip at these steps (locate or draw them first), or untick the flake outlines.")
    return sets + [(fl, config)]


def _prepare(spec: DeviceSpec, sets: list, config: LabConfig) -> None:
    purposes = sorted({p for shapes, _c in sets for p, polys in shapes.items() if polys})
    missing = _missing_layers(config, purposes, spec)
    if missing:
        raise MissingValues(missing)
    _check_flake_layers(config, purposes)


def export_step(spec: DeviceSpec, flow: Flow, key: str, config: LabConfig, out_dir: Path, flakes: bool = False,
                file_name: str | None = None) -> Path:
    """One step's pattern as a GDS (its purposes on their configured layers, chip frame); with
    ``flakes`` also the traced flake outlines at that step, each on its own layer (:func:`flake_shapes`)."""
    st = flow.step(key)
    if not st.shapes:
        raise ValueError("Generate the pattern first.")
    sets = _with_flakes(spec, flow, [key], config, [(gds_shapes(st.shapes), config)], flakes)
    _prepare(spec, sets, config)
    name = f"{_safe(spec.name)}_{key}"
    path = _write(Path(out_dir) / (file_name or f"{name}.gds"), name, sets, None)
    st.exported = str(path)
    return path


def export_steps(spec: DeviceSpec, flow: Flow, keys: list[str], config: LabConfig, out_dir: Path, flakes: bool = False,
                 file_name: str | None = None) -> Path:
    """Several steps written in the same EBL exposure: their patterns in one GDS (no bond pads)."""
    keys = [k for k in STEPS if k in keys]
    if len(keys) == 1:
        return export_step(spec, flow, keys[0], config, out_dir, flakes, file_name)
    chosen = [flow.step(k) for k in keys]
    if not any(s.shapes for s in chosen):
        raise ValueError("Generate the patterns first.")
    sets = _with_flakes(spec, flow, keys, config, [(gds_shapes(s.shapes), config) for s in chosen], flakes)
    _prepare(spec, sets, config)
    name = f"{_safe(spec.name)}_{'+'.join(keys)}"
    path = _write(Path(out_dir) / (file_name or f"{name}.gds"), name, sets, None)
    for s in chosen:
        s.exported = str(path)
    return path


def export_merged(spec: DeviceSpec, flow: Flow, keys: list[str], config: LabConfig, bondpads: BondPads | None, out_path: Path,
                  flakes: bool = False) -> Path:
    """The chosen steps' patterns and the bond-pad preset (its own layers) in one GDS; with ``flakes``
    also the traced flake outlines (each layer's latest outline among the chosen steps)."""
    chosen = [flow.steps[k] for k in keys if k in flow.steps and flow.steps[k].shapes]
    if not chosen:
        raise ValueError("No generated step selected.")
    sets = _with_flakes(spec, flow, keys, config, [(gds_shapes(s.shapes), config) for s in chosen], flakes)
    _prepare(spec, sets, config)
    purposes = sorted({p for shapes, _c in sets for p, polys in shapes.items() if polys})
    if bondpads is not None:
        clash = [p for p in purposes if config.gds_layer(p) in {tuple(v) for v in bondpads.layers.values()}]
        if clash:
            raise ValueError("These purposes use a bond-pad layer: " + ", ".join(f"{p} ({config.gds_layer(p)[0]}/{config.gds_layer(p)[1]})"
                                                                                 for p in clash))
    return _write(out_path, f"{_safe(spec.name)}_merged", sets, bondpads)


def _write(path: Path, top_name: str, sets: list, bondpads: BondPads | None) -> Path:
    layout = kdb.Layout()
    layout.dbu = geo.DBU
    top = layout.create_cell(top_name)
    for shapes, config in sets:
        for purpose, polys in shapes.items():
            if not polys:
                continue
            ln, dt = config.gds_layer(purpose)
            li = layout.layer(kdb.LayerInfo(ln, dt, config.layers[purpose].name if purpose in config.layers else purpose))
            reg = geo.regions(polys)
            top.shapes(li).insert(reg)
    if bondpads is not None:
        src = kdb.Layout()
        src.read(str(bondpads.gds))
        st = src.top_cell()
        scale = src.dbu / layout.dbu
        for li in src.layer_indexes():
            info = src.get_info(li)
            dst = layout.layer(kdb.LayerInfo(info.layer, info.datatype, info.name))
            reg = kdb.Region(st.begin_shapes_rec(li))
            if abs(scale - 1.0) > 1e-12:
                reg = reg.transformed(kdb.ICplxTrans(scale))
            top.shapes(dst).insert(reg)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    layout.write(str(path))
    return path


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip() or "device")
