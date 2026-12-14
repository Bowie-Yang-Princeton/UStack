"""The EBL steps a device needs, in process order (user, 2026-11-23).

Every metal part of the stack is written in an EBL step. A template keeps its own sequence of steps
(``DeviceSpec.ebl_steps``); a device takes it when it is created and can change it then (add, drop,
reorder — New device › Edit Template, Library › Edit template, or Stage 2 › Edit steps…). Stage 2
shows only the device's steps, in that sequence. A stack without a saved sequence gets
:func:`default_steps`: what its layers need.

Steps with a generator: the finger array (Hall bars), the contact gate and the electrodes (the tWSe2
workflow); and (user, 2026-12-07, learned from the lab's MATTG batch 2 drawings: ``ustack/gr_hallbar.py``) the graphene
workflow with metal gates — metal bottom gate, board etch, metal top gate, Hall-bar etch, Hall-bar contacts — when the
top gate is metal and written before the Hall-bar etch (:func:`gr_workflow`). The others (split gates, an etch without a
metal top gate before it) have the same card — images, alignment, flakes, Draw, Check, Export GDS — but no generator
yet: their patterns are drawn by hand.

Qt-free and light (no KLayout): templates and the New device dialog use it.
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import CONTACT_FUNCTIONS, DeviceSpec, Layer


@dataclass(frozen=True)
class StepKind:
    key: str
    name: str
    purposes: tuple[str, ...]
    layer_function: str | None      # the spec layer this step makes (its position in the stack = when it is done)
    blurb: str
    makes: tuple[str, ...] = ()     # every layer function whose metal this step writes (default: its own layer's)


#: The electrode groups' purposes (one GDS layer, ``electrodes``): ``ebl_flow.ELECTRODE_GROUPS``.
ELECTRODE_PURPOSES = ("el_fingers", "el_cg", "el_tg", "el_bg")

#: Every kind of EBL step, in the order the step editor lists them.
STEPS: dict[str, StepKind] = {s.key: s for s in (
    StepKind("metal_bottom_gate", "Metal bottom gate", ("bottom_gate",), "bottom_gate",
             "The metal bottom gate, written on the chip before the stack is built: the lab's MATTG batch 2 gate strip at the "
             "bond-pad site."),
    StepKind("hall_bars", "Hall bars (finger array)", ("prepattern_contacts",), "hall_bar_contacts",
             "Two facing columns of fingers on the twisted region; the number of pairs is what fits."),
    StepKind("contact_gate", "Contact gate", ("contact_gates",), "contact_gate",
             "A comb over the fingers: one tooth per finger from its tip, joined by a bus bar."),
    StepKind("board_etch", "Board etch", ("board_etch",), None,
             "Etch away every flake round the device but a kept window (the Hall-bar square and a strip under the top-gate "
             "lead), and the stray flakes the electrodes cross."),
    StepKind("stack_etch", "Hall-bar etch", ("hallbar_etch",), None,
             "Etch the Hall bar out of the stack: the whole Hall-bar square but the arms (a metal top gate written before "
             "protects the channel under it)."),
    StepKind("metal_top_gate", "Metal top gate", ("top_gate",), "top_gate",
             "The metal top gate along the channel, with its lead out of the graphene."),
    StepKind("contacts", "Hall-bar contacts", ("contacts",), "hall_bar_contacts",
             "Metal contacts to the etched Hall bar (1D edge contacts on the arm ends), the top- and bottom-gate electrodes, "
             "and their leads to the bond pads.", ("hall_bar_contacts", "source_drain")),
    StepKind("split_gate", "Split gates", ("split_gates",), "split_gate",
             "The split gates. No generator yet: draw them by hand."),
    StepKind("electrodes", "Electrodes to the bond pads", ELECTRODE_PURPOSES, "leads",
             "Every electrode in one evaporation at the end, on one GDS layer: from the Hall-bar fingers, the contact gate, the "
             "top gate and the bottom gate to the bond-pad leads (each group generated on its own).", ("leads",)),
)}

#: Steps whose pattern the program draws (Generate) in every device; the others are drawn by hand for now, but for
#: :data:`GR_STEPS` in the graphene metal-gate workflow (:func:`generated`).
GENERATED = ("hall_bars", "contact_gate", "electrodes", "metal_bottom_gate")
#: The graphene workflow with metal gates and a 1D Hall bar (user, 2026-12-07; ``ustack/gr_hallbar.py``).
GR_STEPS = ("metal_bottom_gate", "board_etch", "metal_top_gate", "stack_etch", "contacts", "electrodes")
#: Of those, the steps that hold (or reuse) the Hall-bar plan: the first one generated fits it.
GR_PLAN_STEPS = ("board_etch", "metal_top_gate", "stack_etch", "contacts", "electrodes")


def gr_workflow(steps: list[str]) -> bool:
    """The graphene metal-gate workflow: a metal top gate written before the Hall-bar etch (it protects the channel), no
    finger array."""
    steps = list(steps)
    return ("metal_top_gate" in steps and "stack_etch" in steps and "hall_bars" not in steps
            and steps.index("metal_top_gate") < steps.index("stack_etch"))


def generated(key: str, steps: list[str]) -> bool:
    """Whether step ``key`` of a device with ``steps`` (process order) has a generator."""
    if key in GENERATED:
        return True
    return key in GR_STEPS and gr_workflow(steps)
#: The tWSe2 workflow (a Flow made without a device).
FINGER_STEPS = ["hall_bars", "contact_gate", "electrodes"]

#: Metal components (a material id like "Ti/Au" is metal when all its parts are) — used only when no lab
#: configuration is at hand; with one, the material's category decides.
_METALS = {"Au", "Pt", "Ti", "Cr", "Pd", "PdAu", "Al", "Ni", "Cu", "Ag", "W", "Mo", "Nb", "Ta"}


def is_metal(layer: Layer, config=None) -> bool:
    if config is not None:
        mat = config.material(layer.material) if layer.material else None
        if mat is not None:
            return mat.category == "metal"
    parts = [p.strip() for p in (layer.material or "").split("/") if p.strip()]
    return bool(parts) and all(p in _METALS for p in parts)


def _metal_part(layer: Layer, config=None) -> bool:
    """A layer written by EBL: a metal, or a pattern layer with no material chosen yet (contact / split gate, leads)."""
    if layer.function in ("substrate", "device_layer") or layer.function.endswith("dielectric") or layer.function == "encapsulation":
        return False
    return is_metal(layer, config) or (not layer.material and layer.function not in ("bottom_gate", "top_gate"))


def makes(key: str) -> tuple[str, ...]:
    k = STEPS[key]
    return k.makes or ((k.layer_function,) if k.layer_function else ())


def default_steps(spec: DeviceSpec, config=None) -> list[str]:
    """The steps the stack needs, in process order: a step per metal part (at its place in the stack), the etch after the
    last flake when the contacts are etched-edge or top contacts, the electrodes last."""
    layers = spec.layers
    devs = [i for i, l in enumerate(layers) if l.function == "device_layer"]
    first_dev = devs[0] if devs else len(layers)
    at: dict[str, float] = {}
    for i, l in enumerate(layers):
        if not _metal_part(l, config):
            continue
        fn = l.function
        if fn == "bottom_gate":
            at.setdefault("metal_bottom_gate", i)
        elif fn == "hall_bar_contacts" and i < first_dev:
            at.setdefault("hall_bars", i)                     # written before the device layers: the finger array
        elif fn in CONTACT_FUNCTIONS:
            at.setdefault("contacts", i)
        elif fn == "contact_gate":
            at.setdefault("contact_gate", i)
        elif fn == "top_gate":
            at.setdefault("metal_top_gate", i)
        elif fn == "split_gate":
            at.setdefault("split_gate", i)
        elif fn == "leads":
            at.setdefault("electrodes", i)
    if "hall_bars" in at:
        at.setdefault("electrodes", len(layers) + 1)          # the fingers need their electrodes to the bond pads
    if spec.contact_scheme in ("edge_1d", "top_2d") and devs and "hall_bars" not in at:
        flakes = [i for i, l in enumerate(layers) if i > 0 and not _metal_part(l, config)]
        last = max(flakes) if flakes else first_dev
        tg = at.get("metal_top_gate")
        if tg is not None and tg > last:
            # a metal top gate on the finished stack (the lab's DRC notes; MATTG batch 2): board etch → top gate → Hall-bar
            # etch (the gate protects the channel) → contacts
            at["board_etch"] = last + 0.5
            at["stack_etch"] = tg + 0.5
        else:
            at["stack_etch"] = last + 0.5
    order = list(STEPS)
    return sorted(at, key=lambda k: (at[k], order.index(k)))


def steps_of(spec: DeviceSpec, config=None) -> list[str]:
    """The device's EBL steps in process order: as saved with it (or its template), else :func:`default_steps`."""
    if spec.ebl_steps is not None:
        return [k for k in spec.ebl_steps if k in STEPS]
    return default_steps(spec, config)


def unassigned_metal(spec: DeviceSpec, steps: list[str], config=None) -> list[Layer]:
    """Metal parts of the stack no step writes (each metal part needs its EBL step)."""
    covered = {fn for k in steps if k in STEPS for fn in makes(k)}
    return [l for l in spec.layers if _metal_part(l, config) and l.function not in covered]


def later_functions(spec: DeviceSpec, key: str, config=None) -> set[str]:
    """Layer functions made by the steps after ``key`` (not on the chip yet when ``key`` is written)."""
    steps = steps_of(spec, config)
    if key not in steps:
        return set()
    return {fn for k in steps[steps.index(key) + 1:] for fn in makes(k)}
