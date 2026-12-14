"""Fit the camera's colour response (``optics.Camera``) and the objective's numerical aperture on the lab's labelled flake
images (user, 2026-11-24: thickness of graphite / hBN from bright-field images, graphite vs hBN for stray flakes).

The labelled set: 'WSe2 device training/Layer OM Image' — one image per flake, the material known from its name (bottom /
middle / top hBN, graphite back / top gate, WSe2), clicked in ``tools/trace_benchmark_seeds.json``; dark-field images are
left out. Each flake is traced (imaging.detect_flake), its colour groups read (imaging.flake_colours), and the thin-film
model (``ustack.optics``, 285 nm oxide — user) fitted with the camera response (lightness gain, chroma gain, hue turn) and
the illumination fill (effective NA = fill × the objective's NA) as free parameters; the objective's NA itself is the
lab's (``optics.na_100x`` — these images are 100x: the lab's devices load them at 0.0845 µm/px over 1695 px = the 100x
field). Score: the sum over flakes of the ΔE of the right material's best thickness, plus a penalty when the wrong
material is not at least ``MARGIN`` ΔE worse (2026-11-25: the NA was a free parameter before; with the lab's 0.9 the
bottom hBN of Stack 1 read as graphite). No thicknesses were measured: only the materials are labels.

The lab's own corrections join the fit: stray flakes whose material was set by hand in Stage 2 › Bubbles, cracks and
stray flakes › Draw / edit… (``library/training/materials.json``), each with the NA of its objective from config/presets.json
(examples from an objective whose NA is not set are left out).

    python tools/thickness_training.py           # writes docs/thickness_training.md and prints the fitted presets
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ustack import imaging, optics  # noqa: E402

DATA = ROOT / "WSe2 device training" / "Layer OM Image"
SEEDS = ROOT / "tools" / "trace_benchmark_seeds.json"
SIO2 = 285.0
RANGE = {"hbn": (2.0, 400.0), "graphite": (0.3, 400.0)}
TRAIN_OBJECTIVE = "100x"
MARGIN = 4.0          # ΔE the wrong material must be worse by
MARGIN_WEIGHT = 1.0


def material_of(name: str) -> str:
    return "graphite" if "graphite" in name else "hbn" if "hBN" in name else "wse2"


def measure() -> list[dict]:
    out = []
    for it in json.loads(SEEDS.read_text())["images"]:
        if "black field" in it["file"]:
            continue
        img = imaging.load_image(DATA / it["file"])
        poly = imaging.detect_flake(img, tuple(it["seeds"][0]), mode=it["mode"])
        c = imaging.flake_colours(img, poly)
        for g in c["groups"][:2]:
            out.append({"file": it["file"], "material": material_of(it["file"]), "rgb": np.asarray(g["rgb"]),
                        "substrate": np.asarray(c["substrate"]), "frac": g["frac"], "saturated": g["saturated"]})
    return out


def lab_config():
    from ustack.config import LabConfig
    try:
        return LabConfig(ROOT / "config")
    except Exception:
        return None


def lab_examples() -> list[dict]:
    from ustack import thickness
    config = lab_config()
    if config is None:
        return []
    out = []
    for e in thickness.load_material_examples():
        na = config.preset(f"optics.na_{e.get('objective')}") if e.get("objective") else None
        if na is None or e.get("material") not in ("graphite", "hbn"):
            continue
        out.append({"file": f"lab: {e.get('source', '')}", "material": e["material"], "rgb": np.asarray(e["rgb"], float),
                    "substrate": np.asarray(e["substrate"], float), "frac": 1.0, "saturated": e.get("saturated", 0.0),
                    "na": float(na)})
    return out


_TAB = {}


def _tables(na):
    na = round(float(na), 3)
    got = _TAB.get(na)
    if got is None:
        got = {}
        for m in ("graphite", "hbn"):
            d, r = optics.ratio_table(m, SIO2, na)
            lo, hi = RANGE[m]
            k = (d >= lo) & (d <= hi)
            got[m] = (d[k], r[k])
        _TAB[na] = got
    return got


def _best(tab, sub, meas_lab, cam):
    d, ratios = tab
    sl = optics.srgb_to_linear(sub)
    pred = cam.apply(optics.linear_to_lab(sl[None] * ratios), optics.linear_to_lab(sl))
    de = np.linalg.norm(pred - meas_lab, axis=1)
    i = int(de.argmin())
    return float(de[i]), float(d[i])


def score(data, cam):
    tot, ok = 0.0, 0
    for m in data:
        if m["material"] == "wse2":
            continue
        lab = optics.linear_to_lab(optics.srgb_to_linear(m["rgb"]))
        tb = _tables(m["na"] * cam.fill)
        res = {k: _best(tb[k], m["substrate"], lab, cam) for k in tb}
        other = "hbn" if m["material"] == "graphite" else "graphite"
        tot += res[m["material"]][0] + MARGIN_WEIGHT * max(0.0, res[m["material"]][0] - res[other][0] + MARGIN)
        ok += res[m["material"]][0] < res[other][0]
    return tot, ok


def fit(data):
    best = None
    for fill in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0):
        for kl, kc, hue in itertools.product(np.arange(0.8, 2.01, 0.2), np.arange(1.0, 3.01, 0.25), np.arange(-30, 31, 7.5)):
            cam = optics.Camera(kl, kc, hue, fill)
            t, ok = score(data, cam)
            if best is None or t < best[0]:
                best = (t, ok, cam)
    c = best[2]
    for fill2, kl2, kc2, hue2 in itertools.product(c.fill + np.arange(-0.04, 0.041, 0.02), c.lightness + np.arange(-0.15, 0.16, 0.05),
                                                   c.chroma + np.arange(-0.2, 0.21, 0.05), c.hue_deg + np.arange(-6, 6.1, 2)):
        cam = optics.Camera(kl2, kc2, hue2, min(1.0, fill2))
        t2, ok2 = score(data, cam)
        if t2 < best[0]:
            best = (t2, ok2, cam)
    return best


def main():
    config = lab_config()
    na_obj = config.preset(f"optics.na_{TRAIN_OBJECTIVE}") if config is not None else None
    if na_obj is None:
        raise SystemExit(f"Set the NA of the {TRAIN_OBJECTIVE} objective (preset optics.na_{TRAIN_OBJECTIVE}) first.")
    data = [dict(m, na=float(na_obj)) for m in measure()] + lab_examples()
    t, ok, c = fit(data)
    cam = optics.Camera(round(c.lightness, 2), round(c.chroma, 2), round(c.hue_deg, 1), round(c.fill, 2))
    na = round(cam.fill * float(na_obj), 3)
    n_lab = sum(m["material"] != "wse2" for m in data)
    rows = []
    for m in data:
        r = optics.identify(m["rgb"], m["substrate"], SIO2, m["na"], cam, m["saturated"])
        g, h = r.fits["graphite"], r.fits["hbn"]
        right = "—" if m["material"] == "wse2" else ("yes" if r.material == m["material"] else "no")
        gap = (g.de - h.de) if m["material"] == "hbn" else (h.de - g.de)
        rows.append(f"| {m['file']} | {m['material']} | {m['frac']:.2f} | {tuple(int(v) for v in m['rgb'])} | "
                    f"{tuple(int(v) for v in m['substrate'])} | {g.thickness_nm:.1f} nm, ΔE {g.de:.1f} | "
                    f"{h.thickness_nm:.0f} nm, ΔE {h.de:.1f} | {'—' if m['material'] == 'wse2' else f'{gap:+.1f}'} | "
                    f"{r.text()} | {right} |")
    doc = f"""# Thickness from colour: fit on the lab's flake images

Written by `tools/thickness_training.py` (user, 2026-11-24). Model: `ustack/optics.py` (thin-film interference,
{SIO2:g} nm SiO2 on Si, the objective's light cone, a colour camera), fitted on {n_lab} labelled colour groups of the lab's
bright-field flake images ('WSe2 device training/Layer OM Image'; materials from the file names; no measured thicknesses).

The images are {TRAIN_OBJECTIVE}; the lab's NA for it (`optics.na_{TRAIN_OBJECTIVE}`) is {na_obj:g}. Fitted: illumination fill
**{cam.fill:g}** (effective NA {na:g}), camera lightness gain **{cam.lightness:g}**, chroma gain **{cam.chroma:g}**, hue turn
**{cam.hue_deg:g}°** (presets `optics.illumination_fill`, `optics.camera_*`, status *pending*). Right material (both
materials compared, as for stray flakes): **{ok} / {n_lab}** (objective {t:.1f}). "Margin" = how much worse the wrong
material fits (ΔE; ≥ 3 = sure). A traced flake of a stack layer is compared with its own material only (Check thickness,
2026-11-25).

| image | label | share | flake RGB | substrate RGB | best graphite | best hBN | margin | result | right |
|---|---|---|---|---|---|---|---|---|---|
""" + "\n".join(rows) + """

WSe2 rows are not labels for this model (neither graphite nor hBN): they show how near a TMD comes to each.

Limits: no thickness in this set was measured (AFM), so the thicknesses are the model's; the hBN colours repeat about
every 140 nm (the alternatives are listed); flakes on other flakes are not modelled.
"""
    (ROOT / "docs" / "thickness_training.md").write_text(doc, encoding="utf-8")
    print(f"objective NA {na_obj}, camera {cam}, effective NA {na}, right {ok}/{n_lab}, objective {t:.1f}")


if __name__ == "__main__":
    main()
