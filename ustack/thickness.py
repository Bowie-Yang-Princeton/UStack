"""Check thickness (user, 2026-11-24): the material and thickness of a traced flake from its bright-field image, and the
material of stray flakes (graphite / hBN / other) — :mod:`ustack.optics` with the lab's settings.

Settings: the oxide under the flakes (the device's substrate material's ``sio2_thickness_nm`` in materials.csv, else the
preset ``optics.sio2_thickness_nm``), the objective's NA (``optics.na_<mag>x``, asked once per objective — the objective
is read from the image scale and the 100x field of view) and the camera response (``optics.camera_*``).

Qt-free."""

from __future__ import annotations

import datetime as _dt

import numpy as np

from . import imaging, optics
from .config import LabConfig, MissingItem, MissingValues

#: Graphite or graphene layers in the stack (the colour model's "graphite"); hBN.
GRAPHITE_MATERIALS = ("graphite", "graphene")
HBN_MATERIALS = ("hBN",)


def sio2_of(spec, config: LabConfig) -> float:
    """The oxide thickness under the flakes (nm)."""
    if spec is not None and spec.layers:
        mat = config.material(spec.layers[0].material) if spec.layers[0].material else None
        if mat is not None and mat.sio2_thickness_nm:
            return float(mat.sio2_thickness_nm)
    v = config.preset("optics.sio2_thickness_nm")
    if v is None:
        raise MissingValues([MissingItem("preset:optics.sio2_thickness_nm", "Oxide (SiO2) thickness on the chips", "nm",
                                         hint="The thermal oxide under the flakes, e.g. 285 nm.")])
    return float(v)


def na_for(config: LabConfig, objective: str | None, ask: bool = True) -> float:
    """The NA of ``objective`` ('50x'); asked (MissingValues) when not set and ``ask``, else 0 (normal incidence)."""
    if not objective:
        return 0.0
    key = f"optics.na_{objective}"
    v = config.preset(key)
    if v is None:
        if ask:
            raise MissingValues([MissingItem(f"preset:{key}", f"Numerical aperture of the {objective} objective", "",
                                             hint="Printed on the objective (e.g. 0.80 for a 50x, 0.15 for a 5x). The colours of "
                                                  "the flakes depend on it a little; saved as a preset.")])
        return 0.0
    return float(v)


def expected_material(layer, config: LabConfig | None = None) -> str | None:
    """'graphite' / 'hbn' for a stack layer the colour model knows, else None."""
    m = (layer.material or "")
    if m in GRAPHITE_MATERIALS:
        return "graphite"
    if m in HBN_MATERIALS:
        return "hbn"
    return None


def check_flake(image: np.ndarray, polygon_px, um_per_px: float | None, config: LabConfig, spec=None,
                expected: str | None = None) -> dict:
    """Check thickness of one traced flake: every colour group of it (terraces) identified. Returns {"objective", "na",
    "sio2_nm", "groups": [{"frac", "rgb", "seed_px", "result": Identification.to_json()}], "summary", "date"}. Raises
    MissingValues for a setting not given (the NA of the objective)."""
    if expected not in ("graphite", "hbn"):
        raise ValueError("the colour model knows graphite / graphene and hBN only; this flake's material is not modelled")
    h, w = image.shape[:2]
    objective = optics.objective_of(um_per_px, w, config)
    na = na_for(config, objective)
    sio2 = sio2_of(spec, config)
    cam = optics.Camera.from_config(config)
    col = imaging.flake_colours(image, polygon_px)
    groups = []
    for g in col["groups"]:
        r = optics.identify(g["rgb"], col["substrate"], sio2, na, cam, g["saturated"], material=expected)
        groups.append({"frac": round(g["frac"], 3), "rgb": [int(round(v)) for v in g["rgb"]],
                       "seed_px": [round(v, 1) for v in g["seed"]], "result": r.to_json(), "_id": r})
    if not groups:
        raise ValueError("No even part of the flake is large enough to read its colour")
    lines = []
    for g in groups:
        lines.append(f"{g['frac'] * 100:.0f} % of it: {g['_id'].text()}")
    summary = "; ".join(lines)       # only the layer's own material is compared (user, 2026-11-25)
    for g in groups:
        g.pop("_id")
    return {"objective": objective, "na": na, "sio2_nm": sio2, "groups": groups, "summary": summary,
            "camera": [cam.lightness, cam.chroma, cam.hue_deg], "date": _dt.date.today().isoformat()}


# ---------------------------------------------------------------------- graphene: layer counts (user, 2026-12-09)
def is_graphene(layer) -> bool:
    """A graphene layer (a monolayer or a few layers): its layers are counted (``ustack.graphene_layers``), not fitted
    as a thickness of graphite."""
    if (layer.material or "") == "graphene":
        return True
    n = getattr(getattr(layer, "layer_count", None), "value", None)
    return (layer.material or "") == "graphite" and layer.function == "device_layer" and n is not None and n <= 3


def graphene_map(image: np.ndarray, um_per_px: float | None, config: LabConfig, spec=None):
    """Layer count of every pixel of a graphene image (``graphene_layers.layer_map``) with the lab's oxide and the
    objective's NA (0 when not set: the counts hardly depend on it)."""
    from . import graphene_layers as gl
    if not um_per_px:
        raise ValueError("the image has no scale (µm per pixel): set it first")
    objective = optics.objective_of(um_per_px, image.shape[1], config)
    na = na_for(config, objective, ask=False) * optics.Camera.from_config(config).fill
    return gl.layer_map(image, float(um_per_px), sio2_of(spec, config), na)


def check_graphene(image: np.ndarray, polygon_px, um_per_px: float | None, config: LabConfig, spec=None) -> dict:
    """Check thickness of a graphene layer: the area of each layer count inside its border (monolayer, bilayer folds,
    thicker parts, tears). Same keys as ``check_flake`` plus "graphene"."""
    from . import graphene_layers as gl
    lm = graphene_map(image, um_per_px, config, spec)
    got = gl.counts_in(lm, polygon_px)
    n = got["main_layers"] if isinstance(got["main_layers"], int) and got["main_layers"] > 0 else None
    return {"objective": optics.objective_of(um_per_px, image.shape[1], config), "groups": [], "graphene": got,
            "main_layers": n, "summary": got["summary"], "date": _dt.date.today().isoformat()}


def thickness_value(result: dict) -> tuple[float | None, int | None]:
    """(thickness nm, graphite layers) of the main colour group of a check, or (None, None) when it gave no number."""
    if result and result.get("graphene"):
        n = result.get("main_layers")
        return (round(n * optics.LAYER_NM, 3), n) if n and n < 7 else (None, None)
    if not result or not result.get("groups"):
        return None, None
    best = result["groups"][0]["result"].get("best") or {}
    if result["groups"][0]["result"].get("material") == "other" or best.get("thick"):
        return None, None
    return best.get("thickness_nm"), best.get("layers") if best.get("material") == "graphite" else None


# ---------------------------------------------------------------------- stray flakes
def classify_rgb(rgb, substrate_rgb, saturated: float, config: LabConfig, objective: str | None, spec=None) -> optics.Identification:
    """Graphite / hBN / other of a stray piece on the bare oxide (no question asked: an NA not set counts as 0)."""
    try:
        sio2 = sio2_of(spec, config)
    except MissingValues:
        return optics.Identification("other", None, {}, "the oxide thickness (optics.sio2_thickness_nm) is not set")
    return optics.identify(rgb, substrate_rgb, sio2, na_for(config, objective, ask=False), optics.Camera.from_config(config),
                           saturated)


# ---------------------------------------------------------------------- the lab's corrections
def material_examples_path():
    from .paths import library_dir
    return library_dir() / "training" / "materials.json"


def save_material_example(colour: dict, material: str, objective: str | None, source: str = "") -> None:
    """A stray flake's material set by hand (Draw / edit…): kept with its colour reading, for
    ``tools/thickness_training.py`` to refit the camera response on the lab's own images."""
    import json
    p = material_examples_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        old = json.loads(p.read_text(encoding="utf-8")).get("examples", [])
    except (OSError, ValueError):
        old = []
    old.append({"material": material, "rgb": list(colour["rgb"]), "substrate": list(colour["substrate"]),
                "saturated": colour.get("saturated", 0.0), "objective": objective, "source": source,
                "date": _dt.date.today().isoformat()})
    p.write_text(json.dumps({"schema": "ustack.material_examples/1", "examples": old}, indent=1), encoding="utf-8")


def load_material_examples() -> list[dict]:
    import json
    try:
        return json.loads(material_examples_path().read_text(encoding="utf-8")).get("examples", [])
    except (OSError, ValueError):
        return []


# ====================================================================== a layer's border from its own image again
def image_to_design(img: dict, poly_px) -> list[list[float]]:
    """Image px → the layer's design µm through its image record (as ``ui.canvas.image_transform``)."""
    import math
    a = math.radians(img.get("angle_deg", 0.0))
    s = float(img["um_per_px"])
    c, sn = math.cos(a) * s, math.sin(a) * s
    mx = -1.0 if img.get("mirror") else 1.0
    tx, ty = img.get("x", 0.0), img.get("y", 0.0)
    return [[c * mx * x + sn * y + tx, sn * mx * x - c * y + ty] for x, y in poly_px]


def graphene_piece(spec, layer, image: np.ndarray, config: LabConfig, skip: int = 0):
    """A graphene layer's own monolayer piece of its image (user, 2026-12-16: Auto trace on Graphene 2 picked a piece of glue
    at the photo's edge — the monolayer is too faint for the colour tracer): the piece its last trace named (piece k of n,
    when the image still holds n), else the one at its place among this material's layers (the cut pieces lie in order
    along the flake), else the largest; ``skip`` steps on to the next. (Piece, k (1-based), n) or None (no piece)."""
    from . import graphene_layers as gl
    lm = graphene_map(image, (layer.image or {}).get("um_per_px"), config, spec)
    cut, _rest = gl.find_pieces(lm)
    if not cut:
        return None
    tr = (layer.image or {}).get("trace") or {}
    n = len(cut)
    if tr.get("piece") and tr.get("of") == n:
        k = int(tr["piece"]) - 1
    else:
        same = [l.uid for l in spec.layers if l.material == layer.material and l.function == layer.function]
        k = same.index(layer.uid) if layer.uid in same and same.index(layer.uid) < n else \
            max(range(n), key=lambda i: cut[i].area_um2)
    k = (k + skip) % n
    return cut[k], k + 1, n


def retrace_from_image(spec, layer, config: LabConfig, image: np.ndarray | None = None) -> tuple[list, dict] | None:
    """The layer's border traced again from its own image as its trace record says (graphene: its monolayer piece; else the
    flake at the recorded seed, else the best candidate), in the design frame where the image lies now: (outline, trace
    record) or None (no image / nothing found)."""
    img = layer.image or {}
    if not img.get("path") or not img.get("um_per_px"):
        return None
    try:
        arr = image if image is not None else imaging.load_image(img["path"])
    except Exception:                                    # noqa: BLE001 - a missing file: nothing to trace
        return None
    tr = dict(img.get("trace") or {})
    if is_graphene(layer):
        try:
            got = graphene_piece(spec, layer, arr, config)
        except (ValueError, MissingValues):
            got = None
        if got is not None:
            piece, k, n = got
            tr.update({"how": "auto", "mode": "monolayer", "parts": piece.parts, "piece": k, "of": n})
            return image_to_design(img, piece.border), tr
    mode = tr.get("mode") if tr.get("mode") in imaging.TRACE_MODES else "flake"
    try:
        if tr.get("seed_px"):
            poly = imaging.detect_flake(arr, tuple(tr["seed_px"]), mode=mode)
        else:
            poly, seed = imaging.auto_trace(arr, "any", mode)
            tr["seed_px"] = [round(float(v), 1) for v in seed]
    except ValueError:
        return None
    tr.update({"how": "auto", "mode": mode})
    return image_to_design(img, poly), tr
