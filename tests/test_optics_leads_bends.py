"""User, 2026-11-24: thickness / material of graphite and hBN from their colour (Check thickness; stray flakes graphite /
hBN / other), the bond-pad leads joined by stray graphite (Check leads, fingers to connect), rules ignored for one
auto-design session, and fingers bent round bubbles."""

import math
from pathlib import Path

import numpy as np
import pytest

from ustack import bondpads, ebl_flow as ef, fingers as fg, geometry as geo, optics, thickness
from ustack.config import MissingValues, apply_answers

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "WSe2 device training" / "Layer OM Image"


# ---------------------------------------------------------------------- optics
def test_thin_film_model_physics():
    # bare 285 nm oxide: dark in the green (the purple chips)
    R0 = optics.reflectance([(optics.n_sio2(optics.WL), 285.0)])
    i450, i550, i650 = (int(np.argmin(abs(optics.WL - w))) for w in (450, 550, 650))
    assert R0[i550] < R0[i450] and R0[i550] < R0[i650]
    # graphene darkens it in the green, more with each layer up to a few layers; thick graphite is brighter (bulk)
    d, r = optics.ratio_table("graphite", 285.0)
    g = r[:, 1]
    assert g[0] < 1.0 and g[2] < g[0]
    assert g[-1] > 1.0
    # hBN colours repeat (interference orders): some thickness pairs ~140 nm apart look alike
    dh, rh = optics.ratio_table("hbn", 285.0)
    a = rh[np.argmin(abs(dh - 30))]
    b = rh[np.argmin(abs(dh - 160))]
    assert np.abs(a - b).max() < 0.35 * np.abs(a).max()
    # oblique light (the objective's NA) shifts the colours only a little at 5x
    d5, r5 = optics.ratio_table("hbn", 285.0, 0.15)
    assert np.abs(r5 - rh).max() < 0.15 * np.abs(rh).max()


def test_identify_recovers_the_thickness_it_was_made_from():
    cam = optics.Camera(1.3, 1.6, 2.0)
    sub = np.array([131.0, 122.0, 126.0])
    for mat, t in (("graphite", 6 * optics.LAYER_NM), ("graphite", 25 * optics.LAYER_NM), ("hbn", 12.0), ("hbn", 25.0)):
        d, lab = optics.predicted_lab(mat, sub, 285.0, 0.15, cam)
        k = int(np.argmin(abs(d - t)))
        rgb = optics.linear_to_srgb(_lab_to_linear(lab[k]))
        assert rgb.max() <= 255 and rgb.min() >= 0                              # a colour the camera can show
        r = optics.identify(rgb, sub, 285.0, 0.15, cam)
        assert r.material == mat, (mat, t, r.text())
        assert r.best.thickness_nm == pytest.approx(t, abs=max(2.0, 0.12 * t)) or any(
            abs(a - t) < max(2.0, 0.12 * t) for a, _d in r.best.alternatives)
    # a clipped, bright, yellowish piece: very thick graphite (no number)
    r = optics.identify([250, 250, 120], sub, 285.0, 0.15, cam, saturated=0.6)
    assert r.material == "graphite" and r.best.thick and "thick graphite" in r.text()
    # a colour neither fits: other
    r = optics.identify([200, 40, 40], sub, 285.0, 0.15, cam)
    assert r.material == "other"


def test_a_layer_is_checked_against_its_own_material_only():
    """A traced flake's material is known from its layer (user, 2026-11-25): an hBN layer whose colour is graphite's is
    still read as hBN (a poor fit said), never as graphite."""
    cam = optics.Camera(1.25, 1.55, 2.0, 0.85)
    sub = np.array([131.0, 122.0, 126.0])
    d, lab = optics.predicted_lab("graphite", sub, 285.0, 0.9, cam)
    rgb = optics.linear_to_srgb(_lab_to_linear(lab[int(np.argmin(abs(d - 9.0)))]))
    assert optics.identify(rgb, sub, 285.0, 0.9, cam).material == "graphite"
    r = optics.identify(rgb, sub, 285.0, 0.9, cam, material="hbn")
    assert r.material == "hbn" and set(r.fits) == {"hbn"} and r.best.material == "hbn"
    assert not r.sure and "hBN" in r.note
    r = optics.identify(rgb, sub, 285.0, 0.9, cam, material="graphite")
    assert r.material == "graphite" and set(r.fits) == {"graphite"} and r.sure
    with pytest.raises(ValueError):                                             # WSe2 etc.: not modelled
        thickness.check_flake(np.zeros((40, 40, 3), np.uint8), [(5, 5), (30, 5), (30, 30)], None, None, None, None)


def _lab_to_linear(lab):
    L, a, b = lab
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200

    def inv(f):
        return f ** 3 if f ** 3 > 0.008856 else (f - 16 / 116) / 7.787
    xyz = np.array([inv(fx) * 0.9505, inv(fy), inv(fz) * 1.089])
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    return np.linalg.solve(M, xyz)


@pytest.mark.skipif(not LAB.is_dir(), reason="the lab's flake images are not here")
def test_lab_flakes_graphite_and_hbn_told_apart(cfg):
    import json
    from ustack import imaging
    apply_answers(cfg, {"preset:optics.na_100x": 0.9})                        # TEST VALUE (the lab's 100x NA, 2026-11-25)
    seeds = json.loads((ROOT / "tools" / "trace_benchmark_seeds.json").read_text())["images"]
    right = n = 0
    for it in seeds:
        if "black field" in it["file"] or "WSe2" in it["file"]:
            continue
        img = imaging.load_image(LAB / it["file"])
        poly = imaging.detect_flake(img, tuple(it["seeds"][0]), mode=it["mode"])
        # the scale that makes these images "100x" for the objective lookup
        um = 143.28 / img.shape[1]
        res = thickness.check_flake(img, poly, um, cfg, None, "graphite" if "graphite" in it["file"] else "hbn")
        want = "graphite" if "graphite" in it["file"] else "hbn"
        assert res["groups"][0]["result"]["material"] == want                  # its own material only
        # as a stray flake (both materials compared): right with the lab's NA × the fitted illumination fill
        col = imaging.flake_colours(img, poly)
        g = col["groups"][0]
        got = thickness.classify_rgb(g["rgb"], col["substrate"], g["saturated"], cfg, "100x").material
        n += 1
        right += got == want
        if want == "graphite":                                                 # gates: a few nm (layers counted)
            assert 0.6 < res["groups"][0]["result"]["best"]["thickness_nm"] < 15
    assert right == n


def test_check_thickness_asks_the_na_once_and_writes_the_layer(cfg, monkeypatch, tmp_path):
    """Flake images › Check thickness: the NA of the objective asked (saved as a preset), the result kept with the image,
    "Use … as the layer's thickness" writes it (marked measured)."""
    import cv2
    from ustack import templates
    from ustack.app import make_app
    from ustack.ui import flake_images as fi
    from ustack.ui.main_window import MainWindow
    from ustack.ui.style import setup_application
    cam = optics.Camera.from_config(cfg)
    sub = np.array([131.0, 122.0, 126.0])
    d, lab = optics.predicted_lab("hbn", sub, 285.0, 0.8, cam)
    col = np.clip(optics.linear_to_srgb(_lab_to_linear(lab[int(np.argmin(abs(d - 20)))])), 0, 255)
    img = np.zeros((400, 600, 3), np.uint8)
    img[:] = sub[::-1]
    cv2.rectangle(img, (200, 120), (420, 300), tuple(int(v) for v in col[::-1]), -1)
    path = tmp_path / "bbn.png"
    cv2.imwrite(str(path), img)
    app = make_app()
    setup_application(app)
    w = MainWindow(cfg)
    spec = templates.new_device_from(templates.load_template("xu_tmd"), "t")
    w.adopt_spec(spec, "new")
    layer = w.spec.by_role("bottom_hbn")
    um = cfg.um_per_px("50x", 600)
    layer.image = {"path": str(path), "um_per_px": um, "angle_deg": 0.0, "x": -300 * um, "y": 200 * um, "mirror": False}
    layer.outline = [[(-300 + x) * um, (200 - y) * um] for x, y in ((205, 125), (415, 125), (415, 295), (205, 295))]

    class FakeDialog:
        asked = []

        def __init__(self, items, *a, **k):
            self.items = items
            FakeDialog.asked += [i.key for i in items]

        def exec(self):
            return True

        def answers(self):
            return {i.key: 0.8 for i in self.items}                           # TEST VALUE (50x NA)
    monkeypatch.setattr(fi, "MissingValuesDialog", FakeDialog)
    res = w.flake_panel.check_thickness(layer.uid)
    assert FakeDialog.asked == ["preset:optics.na_50x"]
    assert res["objective"] == "50x" and res["groups"][0]["result"]["material"] == "hbn"
    t = res["groups"][0]["result"]["best"]["thickness_nm"]
    assert abs(t - 20) < 3 or any(abs(a - 20) < 3 for a, _d in res["groups"][0]["result"]["best"]["alternatives"])
    assert layer.image["thickness"]["summary"]
    w.flake_panel.check_thickness(layer.uid)                                  # asked once
    assert FakeDialog.asked == ["preset:optics.na_50x"]
    w.flake_panel.use_thickness(layer.uid)
    assert layer.thickness_nm.source == "measured" and layer.thickness_nm.value == pytest.approx(t, abs=0.1)
    w.dirty = False
    w.close()


# ---------------------------------------------------------------------- stray flakes, bond-pad leads
def _two_flakes_image(cfg):
    """A synthetic 20x image of bare oxide with an hBN and a graphite stray flake (their model colours)."""
    import cv2
    from ustack.alignment import Similarity
    cam = optics.Camera.from_config(cfg)
    sub = np.array([131.0, 122.0, 126.0])
    img = np.zeros((500, 700, 3), np.uint8)
    img[:] = sub[::-1]
    for mat, t, (x, y) in (("hbn", 15.0, (150, 250)), ("graphite", 8 * optics.LAYER_NM, (500, 250))):
        d, lab = optics.predicted_lab(mat, sub, 285.0, 0.0, cam)
        col = np.clip(optics.linear_to_srgb(_lab_to_linear(lab[int(np.argmin(abs(d - t)))])), 0, 255)
        cv2.circle(img, (x, y), 40, tuple(int(v) for v in col[::-1]), -1)
    um = cfg.um_per_px("20x", 700)
    return img, Similarity(um, 0.0, 0.0, 0.0)


def test_stray_flakes_get_their_material(cfg):
    from ustack import debris, templates
    img, sim = _two_flakes_image(cfg)
    cands = debris.find_in_image(img, sim, [], [], None, image_name="20x")
    big = [c for c in cands if c.features["area_um2"] > 50]
    assert len(big) == 2 and all("colour" in c.extra for c in big)
    items = []
    for c in big:
        c.kind = "flake"
        items.append(c.to_json())
    spec = templates.new_device_from(templates.load_template("xu_tmd"))
    assert ef.label_materials(spec, cfg, items) == 2
    by_x = sorted(items, key=lambda d: geo.centroid(d["polygon"])[0])
    assert [d["material"] for d in by_x] == ["hbn", "graphite"]
    assert not ef.conducting(by_x[0]) and ef.conducting(by_x[1])               # an hBN flake does not short leads
    # a material set by hand is kept
    by_x[0]["material"], by_x[0]["material_how"] = "graphite", "hand"
    ef.label_materials(spec, cfg, items)
    assert by_x[0]["material"] == "graphite"


def test_graphite_joining_two_leads_takes_them_out(cfg):
    from test_fingers_flow import _flow_spec
    apply_answers(cfg, {"preset:fingers.bbn_margin_um": 0.5, "preset:electrodes.flake_clearance_um": 1.0,
                        "preset:electrodes.pad_landing_um": 10.0, "rule:ebl.defect_clearance_um": 0.5})   # TEST VALUES
    spec, flow = _flow_spec()
    bp = bondpads.default_preset()
    ends = bp.pad_ends()
    st = flow.step("electrodes")
    assert ef.lead_status(flow, "electrodes", bp)["unavailable"] == []
    # a graphite flake across the ends of leads 1 and 2 (bridging the gap between them)
    a, b = np.array(ends[0]["mid"]), np.array(ends[1]["mid"])
    m = (a + b) / 2
    span = np.linalg.norm(b - a) / 2 + 1.0
    d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    n = np.array([-d[1], d[0]])
    poly = [list(m + sx * span * d + sy * 2.0 * n) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    st.debris = [{"kind": "flake", "polygon": poly, "how": "drawn", "material": "graphite", "zone": "leads"}]
    st.debris_looked = True
    stat = ef.lead_status(flow, "electrodes", bp)
    assert set(stat["unavailable"]) == {0, 1} and stat["shorts"][0]["leads"] == [1, 2]
    # the same flake as hBN: no short
    st.debris[0]["material"] = "hbn"
    assert ef.lead_status(flow, "electrodes", bp)["unavailable"] == []
    # of unknown material: a possible short, the leads kept
    st.debris[0]["material"] = "other"
    stat = ef.lead_status(flow, "electrodes", bp)
    assert stat["unavailable"] == [] and stat["possible"]
    st.debris[0]["material"] = "graphite"
    # the electrodes never land on the shorted leads
    ef.generate(spec, flow, "hall_bars", cfg, bp)
    flow.steps["hall_bars"].debris_looked = False
    ef.generate(spec, flow, "electrodes", cfg, bp, group="fingers")
    used = {r["pad_tip"] for r in st.routes if r.get("pad_tip") is not None}
    assert used and not used & {0, 1}
    rows = {r["rule"]: r for r in ef.rule_report(spec, flow, "electrodes", cfg)}
    assert rows["Electrodes off bond-pad leads shorted by graphite"]["status"] == "met"
    # too few leads: neighbouring leads (round the site) joined pair by pair until fewer are free than the fingers need
    arr = fg.FingerArray.from_json(flow.step("hall_bars").array)
    total = len(ends)
    sx, sy = bp.site
    order = sorted(range(total), key=lambda i: math.atan2(ends[i]["mid"][1] - sy, ends[i]["mid"][0] - sx))
    order = [i for i in order if i not in (0, 1)]
    m = math.ceil((total - 2 - (2 * arr.n - 2)) / 2)
    st.debris += [{"kind": "flake", "material": "graphite", "how": "drawn", "zone": "leads",
                   "polygon": _bridge(ends[order[2 * k]], ends[order[2 * k + 1]])} for k in range(m)]
    assert total - len(ef.lead_status(flow, "electrodes", bp)["unavailable"]) < 2 * arr.n
    txt, enough = ef.leads_text(flow, "electrodes", bp, cfg, spec)
    assert not enough and "Not enough bond-pad leads" in txt and "Fingers to connect" in txt
    with pytest.raises(ValueError, match="Not enough bond-pad leads"):
        ef.generate(spec, flow, "electrodes", cfg, bp, group="fingers")
    free = total - len(ef.lead_status(flow, "electrodes", bp)["unavailable"])
    st.use_fingers = [f.name for f in arr.fingers()][: max(1, free - 3)]
    ef.generate(spec, flow, "electrodes", cfg, bp, group="fingers")
    assert {r["terminal"] for r in st.routes if r["group"] == "fingers"} <= set(st.use_fingers)


def _bridge(e1, e2):
    a, b = np.array(e1["mid"]), np.array(e2["mid"])
    m = (a + b) / 2
    d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    n = np.array([-d[1], d[0]])
    span = np.linalg.norm(b - a) / 2 + 1.0
    return [list(m + sx * span * d + sy * 2.0 * n) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


# ---------------------------------------------------------------------- rules ignored for one auto-design session
def test_session_copy_ignores_rules_without_touching_config(cfg, tmp_path):
    apply_answers(cfg, {"rule:stack.alignment_shift_um": 2.0, "preset:cg.hbn_margin_um": 1.0})   # TEST VALUES
    before = (Path(cfg.root) / "rules.json").read_text()
    assert cfg.ignorable("rule:stack.alignment_shift_um") and cfg.ignorable("preset:cg.hbn_margin_um")
    assert not cfg.ignorable("preset:electrodes.bg_contact_um")                # a size, not a margin
    cp = cfg.session_copy(["rule:stack.alignment_shift_um", "preset:cg.hbn_margin_um", "preset:electrodes.bg_contact_um"])
    assert cp.value("stack.alignment_shift_um") == 0.0 and cp.preset("cg.hbn_margin_um") == 0.0
    assert cp.preset("electrodes.bg_contact_um") == cfg.preset("electrodes.bg_contact_um")
    assert cp.session_ignored == ("rule:stack.alignment_shift_um", "preset:cg.hbn_margin_um")
    assert not cp.rules["stack.alignment_shift_um"].applies("xu_tmd")
    cp.save()                                                                   # never written
    assert (Path(cfg.root) / "rules.json").read_text() == before
    assert cfg.value("stack.alignment_shift_um") == 2.0 and cfg.preset("cg.hbn_margin_um") == 1.0


def test_an_ignored_requirement_rule_is_dropped_completely(cfg):
    """An ignored rule that states a requirement is left out, not set to 0 (user, 2026-11-25): the Xu middle-hBN rule
    ignored → the auto design no longer asks the middle hBN to hold the TMD at all."""
    from ustack import autolayout as al, templates
    for k, val in {"rule:stack.alignment_shift_um": 2.0, "rule:xu.middle_hbn_edge_margin_um": 1.0,   # TEST VALUES
                   "preset:fingers.bbn_margin_um": 0.5, "preset:cg.hbn_margin_um": 0.5, "preset:cg.bus_tmd_gap_um": 0.5,
                   "preset:electrodes.flake_clearance_um": 1.0, "preset:electrodes.gate_contact_clearance_um": 1.0,
                   "preset:electrodes.bg_contact_um": 3.0}.items():
        if (cfg.preset(k[7:]) if k.startswith("preset:") else cfg.value(k[5:])) is None:
            apply_answers(cfg, {k: val})
    spec = templates.new_device_from(templates.load_template(next(t for t in templates.list_templates() if t.id == "xu_tmd")), "d")
    r = al.roles(spec, cfg)
    assert al._values(spec, cfg, r, None).xu_margin is not None
    cp = cfg.session_copy(["rule:xu.middle_hbn_edge_margin_um"])
    assert al._values(spec, cp, r, None).xu_margin is None


def test_auto_design_window_offers_to_ignore_the_rules_a_failure_names(cfg):
    from ustack import templates
    from ustack.app import make_app
    from ustack.ui.auto_design_window import AutoDesignDialog
    from ustack.ui.main_window import MainWindow
    from ustack.ui.style import CheckBox, setup_application
    app = make_app()
    setup_application(app)
    w = MainWindow(cfg)
    w.adopt_spec(templates.new_device_from(templates.load_template("xu_tmd"), "t"), "new")
    apply_answers(cfg, {"rule:stack.alignment_shift_um": 2.0})                 # TEST VALUE
    dlg = AutoDesignDialog(w)
    dlg._failed("The graphite top gate is 6.7 µm wide and the twisted region 8.9 µm across: it cannot cover it with the "
                "misalignment margin (stack.alignment_shift_um, 2 µm).")
    boxes = [b for b in dlg.ignore_box.findChildren(CheckBox)]
    assert boxes and "stack.alignment_shift_um" in boxes[0].property("caption")
    boxes[0].setChecked(True)
    assert "rule:stack.alignment_shift_um" in w.auto_design_ignored
    run_cfg = dlg._run_config()
    assert run_cfg is not cfg and run_cfg.value("stack.alignment_shift_um") == 0.0
    assert cfg.value("stack.alignment_shift_um") == 2.0
    dlg2 = AutoDesignDialog(w)                                                 # kept for the session (until UStack closes)
    assert dlg2.ignore_box.isVisibleTo(dlg2) and dlg2._offered == ["rule:stack.alignment_shift_um"]
    # the top gate too small even with no margin (user, 2026-11-30): the cover requirement itself can be dropped
    from ustack import autolayout as al
    from ustack.ui.style import QtWidgets
    msg = (f"No layout: Graphite top gate is too small to cover the twisted region: {al.TG_COVER_PHRASE}, and this flake "
           "does not, even with no misalignment margin (stack.alignment_shift_um = 2 µm).")
    for _ in range(3):                                                         # failing again and again: one button, not more
        dlg._failed(msg)
        app.processEvents()
    app.sendPostedEvents(None, 0)
    app.processEvents()
    btns = [b for b in dlg.ignore_box.findChildren(QtWidgets.QPushButton) if b.text() == "Run again ignoring them"]
    assert len(btns) == 1
    req = [b for b in dlg.ignore_box.findChildren(CheckBox) if "twisted region" in (b.property("caption") or "")]
    assert len(req) == 1
    req[0].setChecked(True)
    assert "req:tg_covers_twisted" in w.auto_design_ignored
    rc = dlg._run_config()
    assert "req:tg_covers_twisted" in rc.session_ignored
    dlg.close()
    dlg2.close()
    w.dirty = False
    w.close()


# ---------------------------------------------------------------------- fingers bent round bubbles
def test_fingers_bend_round_a_bubble_and_the_neighbours_move_aside():
    p = fg.FingerParams(length=30.0)
    arr = fg.FingerArray((0.0, 0.0), 30.0, 8, p)
    (cx, cy), = arr.to_chip([(0.5, p.gap / 2 + 22.0)])
    bub = geo.sized(geo.region([(cx + 1.2 * math.cos(a), cy + 1.2 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 20,
                                                                                                    endpoint=False)]), 0.5)
    straight = fg.FingerArray((0.0, 0.0), 30.0, 8, fg.FingerParams(length=30.0))
    top0 = geo.regions([f.polygon for f in straight.fingers() if f.column == "top"]).merged()
    assert not (top0 & bub).is_empty()                                          # straight, they cross it
    bends, notes = fg.fit_bends(arr, bub, 0.8, 20.0, {"top": 12.0, "bottom": 12.0})
    assert len(bends) >= 2 and all(k.startswith("top:") for k in bends) and "bend round" in notes[0]
    arr.params.bends = bends
    fs = arr.fingers()
    top = geo.regions([f.polygon for f in fs if f.column == "top"]).merged()
    assert (top & bub).is_empty()
    assert not geo.space_violations(top, 0.79) and not geo.width_violations(top, 0.79)
    for k, b in bends.items():                                                  # ≤ 20° from the finger's own way
        b = np.asarray(b)
        assert np.all(np.abs(np.diff(b[:, 1]) / np.diff(b[:, 0])) <= math.tan(math.radians(20)) + 1e-3)
        assert b[0, 0] >= 12.0                                                  # straight over the twisted region
    # the tips (and so the twisted region's part) are where they were
    for f0, f1 in zip(straight.fingers(), fs):
        assert math.dist(f0.tip, f1.tip) < 1e-6
    # the electrodes follow the bent centre line
    t = fg.finger_terminals(arr)
    assert all(len(x["path"]) >= 2 for x in t)
    # saved and read back
    again = fg.FingerArray.from_json(arr.to_json())
    assert again.params.bends == arr.params.bends
    # a bubble that would need more than the bend allows: they stop before it (said)
    big = geo.sized(bub, 6.0)
    _b, notes = fg.fit_bends(fg.FingerArray((0.0, 0.0), 30.0, 8, fg.FingerParams(length=30.0)), big, 0.8, 20.0,
                             {"top": 12.0, "bottom": 12.0})
    assert any("stop before" in n for n in notes)


def test_hall_bar_generate_bends_fingers_round_a_bubble(cfg):
    from test_fingers_flow import _flow_spec
    apply_answers(cfg, {"preset:fingers.bbn_margin_um": 0.5, "rule:ebl.defect_clearance_um": 0.5})   # TEST VALUES
    spec, flow = _flow_spec()
    bp = bondpads.default_preset()
    bbn = spec.by_role("bottom_hbn")
    flow.step("hall_bars").outlines[bbn.uid] = [geo.rect(-60, -60, 60, 60)]
    hb = ef.generate(spec, flow, "hall_bars", cfg, bp)
    arr = fg.FingerArray.from_json(hb.array)
    i = arr.n // 2
    f = arr.finger("top", i)
    L = arr.params.length_at("top", i)
    x, y = arr.point_at(f, L * 0.75)                                            # well out on the fan, a small bubble
    st = flow.step("hall_bars")
    st.debris = [{"kind": "bubble", "polygon": [list(q) for q in geo.rect(x - 0.4, y - 0.4, x + 0.4, y + 0.4)], "how": "drawn"}]
    st.debris_looked = True
    hb = ef.generate(spec, flow, "hall_bars", cfg, bp)
    arr2 = fg.FingerArray.from_json(hb.array)
    assert arr2.params.bends and any(k.startswith("top:") for k in arr2.params.bends)
    assert arr2.params.lengths[f"top:{i}"] == pytest.approx(arr.params.lengths[f"top:{i}"], abs=0.1)   # not shortened
    assert any("bend round" in n for n in hb.notes)
    metal = geo.regions(hb.shapes["prepattern_contacts"]).merged()
    assert (metal & geo.sized(geo.region(st.debris[0]["polygon"]), 0.5)).is_empty()
    rows = {r["rule"]: r for r in ef.rule_report(spec, flow, "hall_bars", cfg)}
    assert rows["Fingers off bubbles and cracks"]["status"] == "met"
    assert not [x for x in hb.issues if x["severity"] == "error"]
