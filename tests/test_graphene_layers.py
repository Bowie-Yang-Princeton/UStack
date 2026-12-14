"""Graphene layer counts and the cut pieces of one monolayer (user, 2026-12-09; ustack/graphene_layers.py): monolayer told
apart from folds (bilayer), thicker graphite and tears under an uneven light; each piece's border = its monolayer; Trace
flake › Find cut pieces gives the pieces to the graphene layers; the graphene auto design leaves the non-monolayer parts out
of the twisted region; and — with the lab's data — the lab's own outlines (MATTG2.pptx) found from its images."""

import glob
import itertools
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from ustack import autolayout as al
from ustack import autolayout_gr as ag
from ustack import ebl_flow as ef
from ustack import geometry as geo
from ustack import graphene_layers as gl
from ustack import optics, templates, thickness

ROOT = Path(__file__).resolve().parent.parent
LAYER_OM = ROOT / "Gr device training" / "Layer OM Image"
PPTX = ROOT / "Gr device training" / "2026-09-26" / "MATTG2.pptx"
UM_PX = 0.12


def _synthetic(seed=0):
    """A 144 × 96 µm field: substrate under a bright halo (and a little glare), one monolayer strip cut in three pieces
    by two 1.5 µm cuts, a 4 µm bilayer fold inside piece 3, a 6-layer graphite patch on piece 2's side, a thin tear in
    piece 1. Contrasts = the thin-film model × the camera gain."""
    w, h = 1200, 800
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    r2 = ((xx - 560) ** 2 + (yy - 380) ** 2) / (420.0 ** 2)
    light = 0.55 * (1.0 + 0.35 * np.exp(-r2))
    sub = optics.srgb_to_linear(np.array([140, 146, 150], float))[::-1]          # BGR
    _d, rat = optics.ratio_table("graphite", 285.0, 0.0)
    c = lambda n: (1 - rat[n - 1]) * gl.CAMERA_GAIN                               # noqa: E731
    N = np.zeros((h, w), int)
    um = lambda x: int(round(x / UM_PX))                                          # noqa: E731
    x0, x1, y0, y1 = um(25), um(115), um(30), um(62)
    N[y0:y1, x0:x1] = 1
    for xc in (55, 85):                                                           # the cuts
        N[y0:y1, um(xc - 0.75):um(xc + 0.75)] = 0
    N[um(52):um(56), um(90):um(112)] = 2                                          # fold inside piece 3
    N[um(62):um(72), um(60):um(80)] = 6                                           # graphite on piece 2's side
    tear = np.zeros((h, w), np.uint8)
    cv2.line(tear, (um(30), um(40)), (um(48), um(46)), 1, um(1.0))               # a tear in piece 1
    N[(tear > 0) & (N == 1)] = -1
    lin = np.empty((h, w, 3))
    for ch in range(3):
        refl = np.ones((h, w))
        for n in (1, 2, 6):
            refl[N == n] = 1 - c(n)[2 - ch]
        refl[N == -1] = 1 - 0.45 * c(1)[2 - ch]
        lin[..., ch] = sub[ch] * refl * light + 0.01
    img = optics.linear_to_srgb(lin)
    img = cv2.GaussianBlur(img, (0, 0), 1.0) + np.random.default_rng(seed).normal(0, 1.2, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_layer_counts_and_cut_pieces_on_a_synthetic_image():
    im = _synthetic()
    lm = gl.layer_map(im, UM_PX)
    assert lm.main_layers == 1 and 0.9 * gl.CAMERA_GAIN < lm.gain < 1.1 * gl.CAMERA_GAIN
    cut, rest = gl.find_pieces(lm)
    assert len(cut) == 3 and not rest
    # in order along the strip (x), each border its monolayer: piece areas 30×32, 30×32, 30×32 µm minus the parts
    xs = [p.centre[0] * UM_PX for p in cut]
    assert xs == sorted(xs) and abs(xs[0] - 40) < 3 and abs(xs[2] - 100) < 3
    kinds = [{q["kind"]: q for q in p.parts} for p in cut]
    fold = kinds[2].get("bilayer (fold)")
    assert fold and fold["inside"] and 70 <= fold["area_um2"] <= 110             # 4 × 22 µm
    thick = kinds[1].get("6 layers")
    assert thick and not thick["inside"] and 150 <= thick["area_um2"] <= 230       # 10 × 20 µm, attached
    assert kinds[0].get("tear / wrinkle")
    for p in cut:
        b = geo.region([(x * UM_PX, y * UM_PX) for x, y in p.border])
        assert 820 <= geo.area(b) <= 1000, geo.area(b)                             # ≤ 30 × 32 µm, ≥ minus the fold
    g6 = geo.region([(x * UM_PX, y * UM_PX) for x, y in thick["px"]])
    assert geo.area(g6 & geo.region([(x * UM_PX, y * UM_PX) for x, y in cut[1].border])) < 0.05 * geo.area(g6)
    got = gl.counts_in(lm, cut[2].border)
    assert got["main_layers"] == 1 and got["parts"].get("bilayer (fold)", 0) > 60


def test_not_graphene_is_said():
    im = np.full((600, 900, 3), (150, 146, 140), np.uint8)
    cv2.rectangle(im, (300, 200), (600, 400), (40, 140, 60), -1)                   # a green (thick hBN-like) flake
    with pytest.raises(ValueError):
        gl.layer_map(im, UM_PX)


def test_find_cut_pieces_gives_each_graphene_layer_its_piece(cfg, tmp_path):
    pytest.importorskip("PyQt6")
    from ustack.app import make_app
    from ustack.ui.main_window import MainWindow
    from ustack.ui.style import setup_application
    app = make_app()
    setup_application(app)
    path = tmp_path / "cut.png"
    cv2.imwrite(str(path), _synthetic())
    cfg.set_preset("optics.sio2_thickness_nm", 285.0)                              # TEST VALUE
    win = MainWindow(cfg)
    win.adopt_spec(templates.new_device_from(templates.load_template("mattg_metal_gates"), "gr cut"), "new")
    panel = win.flake_panel
    panel.objective.setCurrentIndex(panel.objective.findData("100x"))
    devs = [l.uid for l in win.spec.layers if l.function == "device_layer"]
    assert panel.upload(devs[0], str(path))
    win.spec.layer(devs[0]).image["um_per_px"] = UM_PX
    done = panel.find_cut_pieces(devs[0], targets=panel.default_assignment(devs[0], 3, by_stack=True))
    assert done and len(done) == 3
    for k, u in enumerate(devs):
        L = win.spec.layer(u)
        assert L.outline and L.image["trace"]["how"] == "cut" and L.image["trace"]["mode"] == "monolayer"
        assert L.image["path"] == win.spec.layer(devs[0]).image["path"]
    parts = win.spec.layer(devs[2]).image["trace"]["parts"]
    assert any(p["kind"] == "bilayer (fold)" and p["inside"] for p in parts)
    holes = gl.not_monolayer(win.spec.layer(devs[2]))
    assert holes and abs(geo.area(geo.regions(holes).merged()) - 88) < 25
    # Check thickness on a graphene layer counts its layers
    res = panel.check_thickness(devs[1])
    assert res and res["graphene"]["main_layers"] == 1 and thickness.thickness_value(res) == (0.335, 1)
    # Trace all keeps the pieces (hand-made: cut)
    panel.trace_all()
    assert win.spec.layer(devs[2]).image["trace"]["mode"] == "monolayer"


def test_the_auto_design_leaves_non_monolayer_parts_out(cfg):
    cfg.set_preset("gr.twisted_margin_um", 0.5)                                    # TEST VALUE
    cfg.set_preset("gr.tg_exit_clearance_um", 1.0)                                 # TEST VALUE
    for rid, v in (("ebl.contact_overlap_um", 1.0), ("stack.alignment_shift_um", 1.0)):
        cfg.rules[rid].value, cfg.rules[rid].status = v, "approved"                 # TEST VALUE
    spec = templates.new_device_from(templates.load_template("mattg_metal_gates"), "holes")
    devs = [l for l in spec.layers if l.function == "device_layer"]
    rect = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]       # noqa: E731
    for k, l in enumerate(devs):
        l.outline = rect(100 * k, 0, 100 * k + 40, 30)
    # G2 has a 6 µm wide bilayer fold across its middle (image record: 1 µm per px; px (x, y) → (x, 30 − y) µm)
    devs[1].image = {"path": "x.png", "um_per_px": 1.0, "angle_deg": 0.0, "x": 0.0, "y": 30.0,
                     "trace": {"how": "cut", "parts": [{"layers": 2, "kind": "bilayer (fold)", "area_um2": 180.0, "inside": True,
                                                        "px": [[117, 1], [123, 1], [123, 29], [117, 29]]}]}}
    hole = gl.not_monolayer(devs[1])
    assert hole and geo.area(geo.regions(hole).merged()) == pytest.approx(6 * 28, rel=0.01)    # x 117–123, y 1–29
    spec.layer("BBN").outline = rect(300, 300, 400, 380)
    spec.layer("TBN").outline = rect(-300, -300, -200, -220)
    c = al.auto_design(spec, cfg, ef.Flow.of(spec))[0]
    assert isinstance(c, ag.GrCandidate) and not c.errors
    # three equal 40 × 30 µm pieces: the best overlap is all of them stacked, less G2's 6 × 28 µm fold
    assert c.twisted_area == pytest.approx(40 * 30 - 6 * 28, abs=2), c.twisted_area
    assert any("not monolayer" in n and "G2" in n.replace("Graphene 2", "G2") for n in c.notes) or \
        any("not monolayer" in n for n in c.notes), c.notes
    deg, dx, dy = c.poses[devs[1].uid]                                             # G2's move (the layout may turn as a whole)
    src = [tuple(q) for q in rect(100, 0, 140, 30)]
    fold = geo.region(al._turn([(x + dx, y + dy) for x, y in [(117, 1), (123, 1), (123, 29), (117, 29)]], deg,
                               (geo.centroid(src)[0] + dx, geo.centroid(src)[1] + dy)))
    g2 = al._turn([(x + dx, y + dy) for x, y in src], deg, (geo.centroid(src)[0] + dx, geo.centroid(src)[1] + dy))
    assert geo.area(geo.region(g2) ^ geo.region(c.outlines[devs[1].uid])) < 0.01   # the pose maps G2 onto its outline
    assert geo.area(geo.regions(c.metal["arms"]).merged() & fold) < 1e-6


# ---------------------------------------------------------------------- the lab's images (skipped without them)
def _lab(stack):
    f = glob.glob(str(LAYER_OM / f"Stack {stack}" / "*raphene*"))
    return cv2.imread(f[0]) if f else None


@pytest.mark.skipif(not LAYER_OM.is_dir() or not PPTX.is_file(), reason="the lab's Layer OM Image / MATTG2.pptx are not here")
def test_the_lab_pieces_match_the_lab_outlines():
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import learn_graphene_layouts as lgl
    got = lgl.identify_all()
    assert sorted(got) == [4, 5, 6]
    for stack, g in got.items():
        assert len(g["pieces"]) == 3
        assert min(g["iou"]) >= 0.85, (stack, g["iou"])
    def kinds(s):
        out = {}
        for p in got[s]["pieces"]:
            for q in p.parts:
                out[q["kind"]] = out.get(q["kind"], 0.0) + q["area_um2"]
        return out
    assert kinds(5).get("bilayer (fold)", 0) >= 40                    # the strip on stack 5's third piece
    assert sum(a for k, a in kinds(6).items() if k not in ("bilayer (fold)", "tear / wrinkle")) >= 250   # stack 6's graphite
    for s in (4, 5, 6):
        for name in ("top hBN", "bottom hBN"):
            f = glob.glob(str(LAYER_OM / f"Stack {s}" / f"*{name}*"))[0]
            with pytest.raises(ValueError):
                gl.layer_map(cv2.imread(f), 143.28 / cv2.imread(f).shape[1])
