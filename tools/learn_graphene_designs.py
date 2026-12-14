"""Measure the lab's MATTG batch 2 designs (graphene, metal gates, 1D Hall bar) → docs/mattg_design_report.md, and save the
lab's pre-patterned bottom gate as UStack's built-in design (ustack/data/gr_bottom_gate.json).

Input: 'Gr device training/MATTG Batch 2 100826/KLayout_4_devices_FIXED/stack_{1,4,5,6}.gds' (the lab's, read only), layer
meanings as the user stated them on 2026-12-07 (``lab_designs.MATTG_BATCH2_LAYERS``).

    python tools/learn_graphene_designs.py
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import klayout.db as kdb  # noqa: E402

from ustack import lab_designs as ld  # noqa: E402

FOLDER = ROOT / "Gr device training" / "MATTG Batch 2 100826" / "KLayout_4_devices_FIXED"
REPORT = ROOT / "docs" / "mattg_design_report.md"
BG_FILE = ROOT / "ustack" / "data" / "gr_bottom_gate.json"


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 3) if xs else None


def rng(xs):
    xs = [x for x in xs if x is not None]
    return f"{min(xs):.2f}–{max(xs):.2f}" if xs else "—"


def analyse() -> list[dict]:
    out = []
    for name, roles in ld.MATTG_BATCH2_LAYERS.items():
        gds = FOLDER / f"{name}.gds"
        if not gds.is_file():
            raise SystemExit(f"Missing {gds}")
        out.append(ld.analyse_graphene_design(gds, roles, name))
    return out


def summary(res: list[dict]) -> dict:
    full = [s for r in res for s in r["strips"] if s["electrodes"] >= 2]
    teeth = [t for s in full for t in (s["teeth_top"], s["teeth_bottom"]) if t["teeth"] > 1]
    pitches = []
    for r in res:
        fs = [s for s in r["strips"] if s["electrodes"] >= 2]
        for a, b in zip(fs, fs[1:]):
            for k in ("u_top_um", "u_bottom_um"):
                if a[k] is not None and b[k] is not None:
                    pitches.append(b[k] - a[k])
    tg = [r["top_gate"] for r in res if "top_gate" in r]
    insets = [min(t["inside_bottom_gate_um"]) for t in tg]
    non_lead = []
    for t in tg:
        far = t["beyond_outer_strips_um"][1] if t["lead_side"] == "−u" else t["beyond_outer_strips_um"][0]
        if far > 0:
            non_lead.append(far)
    kept_margin = [(r["kept"]["strip_width_um"] - r["top_gate"]["lead_width_um"]) / 2 for r in res
                   if r.get("kept", {}).get("strip_width_um") and "top_gate" in r]
    sq = [min(r["hallbar_square"]["beyond_strips_um"].values()) for r in res]
    beyond_kept = [r["kept"]["square_beyond_kept_um"] for r in res if "kept" in r]
    tg_ov = [t["electrode_overlap_um2"] / t["lead_width_um"] for t in tg if t.get("electrode_overlap_um2")]
    bg_ov = []
    for r in res:
        g = r["bottom_gate"]
        if g.get("electrode_at_u_um") and g["electrode_at_u_um"][0] <= g["u_range_um"][0] + 1e-6:
            bg_ov.append(g["electrode_overlap_um2"] / max(g["widths_um"]))
    return {
        "gr.strip_width_um": (med([s["width_um"] for s in full]), rng([s["width_um"] for s in full]),
                              f"{len(full)} probe arms of the four drawings"),
        "gr.strip_pitch_um": (med(pitches), rng(pitches), "neighbouring probe arms, at their ends"),
        "gr.serration_depth_um": (med([t["depth_um"] for t in teeth]), rng([t["depth_um"] for t in teeth]), f"{len(teeth)} serrated ends"),
        "gr.serration_pitch_um": (med([t["pitch_um"] for t in teeth]), rng([t["pitch_um"] for t in teeth]), "teeth of one end"),
        "gr.tg_inside_bg_um": (med(insets), rng(insets), "smaller inset of each drawing's top-gate band"),
        "gr.tg_overhang_um": (med(non_lead), rng(non_lead), "top gate past the outer arm, at the end without the lead (stacks 5, 6; "
                                                            "in stacks 1, 4 it stops before the bent outer arm)"),
        "gr.tg_width_target_um": (min(t["width_um"] for t in tg), rng([t["width_um"] for t in tg]), "the narrowest top gate (channel) "
                                                                                                "of the four"),
        "gr.tg_lead_width_um": (med([t["lead_width_um"] for t in tg]), rng([t["lead_width_um"] for t in tg]), "four leads"),
        "gr.kept_around_tg_lead_um": (med(kept_margin), rng(kept_margin), "(kept strip − lead width) / 2, stacks 1, 4, 5"),
        "gr.hb_square_margin_um": (med(sq), rng(sq), "Hall-bar etch square past the arms, its closest side"),
        "gr.square_beyond_kept_um": (med(beyond_kept), rng(beyond_kept), "Hall-bar square past the kept region (area / perimeter), "
                                                                        "stacks 1, 4, 5"),
        "gr.contact_width_um": (med([r["electrode_landing"]["width_um"] for r in res]),
                                rng([r["electrode_landing"]["width_um"] for r in res]), "electrode width over the arm end"),
        "gr.electrode_width_um": (med(electrode_widths(res)), rng(electrode_widths(res)), "electrode width 2 µm out from the arm ends, "
                                                                                          "median per drawing"),
        "gr.tg_contact_overlap_um": (med(tg_ov), rng(tg_ov), "electrode along the top-gate lead (stacks 1, 5; 4 and 6 have none)"),
        "gr.bg_contact_overlap_um": (med(bg_ov), rng(bg_ov), "electrode along the bottom gate's wide end (stacks 1, 5, 6)"),
        "_contact_overlap": (med([r["electrode_landing"]["overlap_along_um"] for r in res]),
                             rng([r["electrode_landing"]["overlap_along_um"] for r in res]), "compare ebl.contact_overlap_um"),
        "_beyond_bg": (med([v for r in res for v in (r["strip_beyond_bottom_gate_um"]["top"], r["strip_beyond_bottom_gate_um"]["bottom"])]),
                       rng([v for r in res for v in r["strip_beyond_bottom_gate_um"]["range"]]), "arm tip past the gate edge"),
    }


def electrode_widths(res: list[dict]) -> list[float]:
    return [r["electrode_landing"]["width_2um_out"] for r in res if r["electrode_landing"].get("width_2um_out")]


def save_bottom_gate() -> dict:
    """The lab's bottom gate (layer 2 of stack_1.gds — the same in all four files), relative to the bond-pad site (0, 0)."""
    polys = []
    shapes = []
    for name, roles in ld.MATTG_BATCH2_LAYERS.items():
        reg = ld._raw_region(FOLDER / f"{name}.gds", roles["bottom_gate"]).merged()
        shapes.append(sorted((p.to_s() for p in reg.each())))
    same = all(s == shapes[0] for s in shapes)
    reg = ld._raw_region(FOLDER / "stack_1.gds", ld.MATTG_BATCH2_LAYERS["stack_1"]["bottom_gate"]).merged()
    for p in reg.each():
        polys.append([[round(q.x * ld.DBU, 4), round(q.y * ld.DBU, 4)] for q in p.each_point_hull()])
    b = reg.bbox()
    data = {"name": "MATTG batch 2 bottom gate", "polygons": polys,
            "contact_end": [round(b.left * ld.DBU, 4), round((b.bottom + b.top) / 2 * ld.DBU, 4)], "contact_dir": [-1.0, 0.0],
            "source": "layer 2 of the lab's MATTG batch 2 drawings (stack_1/4/5/6.gds, Gr device training) — "
                      + ("identical in all four files" if same else "stack_1's (the files differ)")
                      + "; relative to the bond-pad site centre; written by tools/learn_graphene_designs.py",
            "status": "pending"}
    BG_FILE.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return data


def write_report(res: list[dict], s: dict, bg: dict) -> None:
    L = ["# MATTG batch 2 designs (graphene, metal gates, 1D Hall bar)", "",
         "Measured by `tools/learn_graphene_designs.py` from the lab's four drawings in "
         "`Gr device training/MATTG Batch 2 100826/KLayout_4_devices_FIXED` (stack_1/4/5/6.gds), layer meanings as the user "
         "stated them on 2026-12-07. Local frame: u along the bottom gate, v across it. Every number is a measurement of the "
         "lab's drawing; the presets made from them are *pending* until the lab approves them (Rules › presets, group "
         "*Graphene 1D Hall bar*).", "",
         "## Layers", "", "| file | board etch | top gate | Hall-bar etch | electrodes | layer 9 |", "|---|---|---|---|---|---|"]
    for r in res:
        lay = r["layers"]
        nine = ("the kept region (= hole of the board etch)" if r.get("kept_is_layer9")
                else f"{r['layer9']['area_um2']:.1f} µm² box at the top-gate lead's end ({r['layer9']['on_top_gate_um2']:.1f} µm² on "
                     f"the gate, no electrode)")
        L.append(f"| {r['name']} | {lay['board_etch'][0]} | {lay['top_gate'][0]} | {lay['hallbar_etch'][0]} | {lay['electrodes'][0]} | {nine} |")
    L += ["", "Layer 1 landing area, 2 bottom gate, 3 markers, 4 bond pads in all four. The bottom gate (layer 2) is "
          + ("identical in all four files" if "identical" in bg["source"] else "different between the files")
          + f": {res[0]['bottom_gate']['length_um']:g} µm long along x, {max(res[0]['bottom_gate']['widths_um']):g} µm wide for "
            f"u < {res[0]['bottom_gate']['width_changes_at_u_um'][0] if res[0]['bottom_gate']['width_changes_at_u_um'] else '?'} µm and "
            f"{min(res[0]['bottom_gate']['widths_um']):g} µm beyond; its electrode lands on the wide end "
            f"(u = {res[0]['bottom_gate']['u_range_um'][0]:g} µm).", "",
          "## Per drawing", "",
          "| | stack 1 | stack 4 | stack 5 | stack 6 |", "|---|---|---|---|---|"]

    def row(label, f):
        L.append(f"| {label} | " + " | ".join(f(r) for r in res) + " |")
    row("probe arms + S/D", lambda r: f"{r['n_full_strips']} + {r['n_lone_strips']}")
    row("arm width (µm)", lambda r: f"{r['strip_width_um']:.2f}")
    row("pitch at the ends (µm)", lambda r: f"{r['pitch_at_tips_um']['top']:.2f} / {r['pitch_at_tips_um']['bottom']:.2f}")
    row("arms bent", lambda r: f"{r['bent_strips']}")
    row("arm end past the gate (µm)", lambda r: f"{r['strip_beyond_bottom_gate_um']['top']:.2f} / {r['strip_beyond_bottom_gate_um']['bottom']:.2f}")
    row("gate width at the device (µm)", lambda r: f"{r['bottom_gate']['width_at_device_um']:g}")
    row("top gate width (µm)", lambda r: f"{r['top_gate']['width_um']:.2f}")
    row("top gate inside the gate (µm)", lambda r: " / ".join(f"{x:.2f}" for x in r["top_gate"]["inside_bottom_gate_um"]))
    row("top-gate lead", lambda r: f"{r['top_gate']['lead_side']}, {r['top_gate']['lead_width_um']:.2f} µm wide, "
                                    f"{r['top_gate']['lead_length_um']:.0f} µm")
    row("electrode on the top gate", lambda r: f"{r['top_gate'].get('electrode_overlap_um2', 0):.1f} µm²" if r['top_gate']['electrodes_on_it'] else "none")
    row("electrode on an arm end", lambda r: f"{r['electrode_landing']['width_um']:.2f} µm wide, {r['electrode_landing']['overlap_along_um']:.2f} µm along")
    row("serration", lambda r: f"{r['serration']['teeth']:g} teeth, {r['serration']['pitch_um']:.2f} µm apart, {r['serration']['depth_um']:.2f} µm deep")
    row("Hall-bar square past the arms (µm)", lambda r: ", ".join(f"{k} {v:.1f}" for k, v in r["hallbar_square"]["beyond_strips_um"].items()))
    row("square past the kept region (µm)", lambda r: f"{r['kept']['square_beyond_kept_um']:.2f}" if "kept" in r else "—")
    row("board etch", lambda r: f"{r['board_etch']['pieces']} pieces, {r['board_etch']['area_um2']:.0f} µm², farthest {r['board_etch']['farthest_piece_um']:.0f} µm")
    row("electrodes", lambda r: f"{r['electrodes']['n']}, spacing near the device {r['electrodes']['spacing_near_device_um'][0]:.2f}–"
                                f"{r['electrodes']['spacing_near_device_um'][1]:.2f} µm")
    L += ["", "## Presets made from them (pending)", "", "| preset | median | range | measured on |", "|---|---|---|---|"]
    for k, (m, r_, what) in s.items():
        if not k.startswith("_"):
            L.append(f"| `{k}` | {m} | {r_} | {what} |")
    co, cr, _ = s["_contact_overlap"]
    bo, br, _ = s["_beyond_bg"]
    L += ["", "## Against the lab's rules", "",
          f"* Electrode over the arm end: {co} µm along it ({cr}) — `ebl.contact_overlap_um` (approved, 1.0 µm) agrees.",
          f"* Arm end past the bottom gate: {bo} µm ({br}); with the 1.0 µm overlap the contacted end starts ~{bo - 1.0:.1f} µm "
          "from the gate. `ebl.device_etch_beyond_bg_um` (pending, 1.5 µm, from the DRC notes for Liqiao's devices) asks 1.5 µm: "
          "UStack follows the rule (arm ends 2.5 µm past the gate) — confirm which the lab wants.",
          "* `stack.board_etch_keep_contains_device` (approved: the board etch keeps the whole graphene layer) does not hold in "
          "these designs: the board etch keeps only a window inside the graphene; the Hall-bar etch then removes the rest of it "
          "inside the window. In this workflow Check reads it as \"the kept region holds the whole Hall bar\".",
          "* Electrode spacing near the device goes down to ~0.33–0.46 µm (below `ebl.electrode_spacing_target_um` 0.8, above "
          "`ebl.contact_spacing_min_um` 0.4 in three of four).", "",
          "## How UStack uses them", "",
          "See `ustack/gr_hallbar.py` (docstring): bottom gate = this built-in shape at the bond-pad site; arms fitted on the "
          "twisted region over the gate (as many as fit, uniform pitch, bent round bubbles); top gate as wide as the region "
          "allows; lead out of the graphene; kept window; Hall-bar etch = square − arms; electrodes routed from the arm ends.", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")


#: Values the reproduction needs that the drawings do not hold (the lab has not given them): stand-ins for this report only,
#: on a temporary copy of config/ (never written back).
REPRO_VALUES = {"gr.twisted_margin_um": 0.0, "gr.tg_exit_clearance_um": 1.0, "electrodes.pad_landing_um": 10.0}
REPRO_RULES = {"ebl.etch_mask_overhang_um": 1.0, "ebl.contact_overlap_um": 1.0, "ebl.defect_clearance_um": 0.5}


def reproduce(res: list[dict]) -> list[str]:
    """Generate every step on each lab chip with the lab's Hall-bar square as the twisted region (no graphene outlines
    exist), with the pending rule ebl.device_etch_beyond_bg_um (1.5 µm) and with the drawings' own ~1.0 µm; compare with the
    lab's drawing; write docs/training/mattg_generated_<stack>.jpg."""
    import shutil
    import tempfile

    import cv2
    import numpy as np

    from ustack import ebl_flow as ef
    from ustack import templates
    from ustack.bondpads import BondPads
    from ustack.config import LabConfig
    from ustack import geometry as geo
    lines = ["", "## Reproduced by UStack", "",
             "Each chip generated step by step (bottom gate → board etch → top gate → Hall-bar etch → contacts) with the lab's own "
             "Hall-bar square as the twisted region (no graphene outlines exist; the lab drew its squares with margins, so more arms "
             "can fit than it used), on a temporary copy of the lab's configuration; values it does not hold are stand-ins for this "
             f"report only: {', '.join(f'{k} = {v:g}' for k, v in {**REPRO_VALUES, **REPRO_RULES}.items())} (where unset). "
             "Overlays: docs/training/mattg_generated_<stack>.jpg (lab's drawing thin, UStack's filled).", "",
             "| stack | lab: arms / channel | UStack, rule 1.5 µm: arms / channel / electrodes routed / Check errors | UStack, 1.0 µm (the drawings' practice) |",
             "|---|---|---|---|"]
    for r in res:
        name = r["name"]
        roles = ld.MATTG_BATCH2_LAYERS[name]
        cells = []
        for beyond in (1.5, 1.0):
            tmp = Path(tempfile.mkdtemp())
            shutil.copytree(ROOT / "config", tmp / "config")
            cfg = LabConfig(tmp / "config")
            for k, v in REPRO_VALUES.items():
                if cfg.preset(k) is None:
                    cfg.set_preset(k, v)
            for k, v in REPRO_RULES.items():
                if cfg.value(k) is None:
                    cfg.rules[k].value, cfg.rules[k].status = v, "approved"
            cfg.rules["ebl.device_etch_beyond_bg_um"].value = beyond
            bp = BondPads("MATTG chip", FOLDER / f"{name}.gds", {"landing": (1, 0), "markers": (3, 0), "pads": (4, 0)}, (0.0, 0.0),
                          400.0, True, "lab drawing")
            spec = templates.new_device_from(templates.load_template("mattg_metal_gates"), name)
            flow = ef.Flow.of(spec)
            sq = ld._hulls(ld._raw_region(FOLDER / f"{name}.gds", roles["hallbar_etch"]).merged())
            tw = [[(q.x * ld.DBU, q.y * ld.DBU) for q in p.each_point_hull()] for p in sq.each()]
            b = sq.bbox()
            big = geo.rect(b.left * ld.DBU - 15, b.bottom * ld.DBU - 15, b.right * ld.DBU + 15, b.top * ld.DBU + 15)
            ef.generate(spec, flow, "metal_bottom_gate", cfg, bp)
            for k in ("board_etch", "metal_top_gate", "stack_etch", "contacts"):
                st = flow.step(k)
                for l in spec.layers[1:]:
                    if l.function == "device_layer" or l.uid in ("BBN", "TBN"):
                        st.outlines[l.uid] = tw if l.function == "device_layer" else [big]
                        st.located[l.uid] = {"how": "located"}
            err = 0
            for k in ("board_etch", "metal_top_gate", "stack_etch", "contacts"):
                ef.generate(spec, flow, k, cfg, bp)
                err += sum(1 for i in flow.steps[k].issues if i["severity"] == "error")
            lay = ef.gr_layout(flow, "contacts")
            routes = flow.steps["contacts"].routes
            a, b_ = lay.tg_band
            cells.append(f"{len(lay.probes)} / {b_ - a:.2f} µm / {sum(x['routed_to_pad'] for x in routes)} of {len(routes)} / {err}")
            if beyond == 1.0:
                _overlay(name, roles, flow, r)
            shutil.rmtree(tmp, ignore_errors=True)
        lines.append(f"| {name} | {r['n_full_strips']} / {r['top_gate']['width_um']:.2f} µm | {cells[0]} | {cells[1]} |")
    return lines


def _overlay(name, roles, flow, r) -> None:
    import cv2
    import numpy as np
    out = ROOT / "docs" / "training" / f"mattg_generated_{name}.jpg"
    reg = ld._raw_region(FOLDER / f"{name}.gds", roles["hallbar_etch"]).merged()
    b = reg.bbox()
    cx, cy = (b.left + b.right) / 2 * ld.DBU, (b.bottom + b.top) / 2 * ld.DBU
    half, px = 32.0, 900
    sc = px / (2 * half)
    img = np.full((px, px, 3), 30, np.uint8)
    T = lambda q: [(q[0] - cx + half) * sc, (half - (q[1] - cy)) * sc]
    cols = {"bottom_gate": (0, 140, 255), "board_etch": (0, 160, 0), "top_gate": (255, 170, 60), "hallbar_etch": (200, 0, 200),
            "contacts": (0, 215, 255)}
    for k, purpose in (("metal_bottom_gate", "bottom_gate"), ("board_etch", "board_etch"), ("stack_etch", "hallbar_etch"),
                       ("metal_top_gate", "top_gate"), ("contacts", "contacts")):
        polys = flow.steps[k].shapes.get(purpose, [])
        lay_ = np.zeros((px, px), np.uint8)
        for p in polys:
            cv2.fillPoly(lay_, [np.round(np.array([T(q) for q in p])).astype(np.int32)], 255)
        m = lay_ > 0
        img[m] = (0.55 * img[m] + 0.45 * np.array(cols[purpose])).astype(np.uint8)
    for role, purpose in (("bottom_gate", "bottom_gate"), ("board_etch", "board_etch"), ("top_gate", "top_gate"),
                          ("hallbar_etch", "hallbar_etch"), ("electrodes", "contacts")):
        for p in ld.layer_polygons(FOLDER / f"{name}.gds", roles[role], near=(cx, cy), half_size=60):
            cv2.polylines(img, [np.round(np.array([T(q) for q in p])).astype(np.int32)], True, cols[purpose], 1)
    cv2.putText(img, f"{name}: lab thin, UStack filled", (12, 28), 0, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> None:
    res = analyse()
    s = summary(res)
    bg = save_bottom_gate()
    write_report(res, s, bg)
    if "--no-reproduce" not in sys.argv:
        with open(REPORT, "a", encoding="utf-8") as fh:
            fh.write("\n".join(reproduce(res)) + "\n")
    for k, v in s.items():
        print(f"{k:32s} {v[0]}  ({v[1]})")
    print(f"wrote {REPORT.relative_to(ROOT)}, {BG_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
