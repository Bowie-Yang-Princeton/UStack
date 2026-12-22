"""LUT images of a graphene stack (user, 2026-12-09; ustack/lut.py): placed on the chip by the bright-field image of the
same frame (or chained), the stack's outline, the twisted region found by clicks (Shift adds) or drawn in its own window,
and the graphene Hall bar generated on it with no layer located; the metal bottom gate drawn with no image; the MATTG chip
among the bond-pad presets. With the lab's data: the LUT placed as the lab placed it."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from ustack import ebl_flow as ef
from ustack import geometry as geo
from ustack import lut
from ustack import templates
from ustack.alignment import Similarity

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Gr device training"
S_BF = 143.28 / 2400                     # a 100x bright-field image 2400 px wide …
S_LUT = 143.28 / 1200                    # … and its LUT image at half the resolution
BF_SIM = Similarity(S_BF, 0.0, -20.0 - 71.64, 47.76)      # field centred on chip (-20, 0)


def _px(sim, x, y):
    p = sim.inverse([[x, y]])[0]
    return int(round(p[0])), int(round(p[1]))


def _rect_px(sim, x0, y0, x1, y1):
    a, b = _px(sim, x0, y1), _px(sim, x1, y0)
    return a, b


def _images(rng=0):
    """LUT (black substrate, the stack green, the twisted region a darker shade, the bottom gate across: orange off the
    stack, a darker shade on it; light falling off to the right) and the bright-field image of the same frame."""
    lsim = Similarity(S_LUT, 0.0, BF_SIM.tx, BF_SIM.ty)
    L = np.zeros((800, 1200, 3), np.float32)
    level = np.zeros((800, 1200), np.float32)
    (a, b) = _rect_px(lsim, -55, -20, 15, 20)
    level[a[1]:b[1], a[0]:b[0]] = 210                                   # the stack
    (a, b) = _rect_px(lsim, -40, -15, 0, 15)
    level[a[1]:b[1], a[0]:b[0]] = 170                                   # the twisted region
    (g0, g1) = _rect_px(lsim, -90, -2.5, 50, 2.5)
    band = np.zeros_like(level, bool)
    band[g0[1]:g1[1], :] = True
    level = np.where(band & (level > 0), level * 0.8, level)            # every shade over the gate darker
    fall = 1.0 - 0.15 * np.linspace(0, 1, 1200)[None, :]
    L[..., 1] = level * fall
    L[band & (level == 0)] = (10, 90, 200)                              # the gate off the stack: orange
    L += np.random.default_rng(rng).normal(0, 1.0, L.shape)
    L = np.clip(L, 0, 255).astype(np.uint8)
    B = np.full((1600, 2400, 3), (120, 140, 135), np.float32)
    big = cv2.resize((level > 0).astype(np.uint8), (2400, 1600), interpolation=cv2.INTER_NEAREST) > 0
    tw = cv2.resize((np.abs(level / np.maximum(fall, 1e-6) - 170) < 30).astype(np.uint8), (2400, 1600),
                    interpolation=cv2.INTER_NEAREST) > 0
    B[big] = (200, 210, 120)
    B[tw & big] = (190, 200, 115)
    bandB = cv2.resize(band.astype(np.uint8), (2400, 1600), interpolation=cv2.INTER_NEAREST) > 0
    B[bandB] = (60, 200, 220)
    B = np.clip(B + np.random.default_rng(rng + 1).normal(0, 1.5, B.shape), 0, 255).astype(np.uint8)
    return L, B


def test_placed_by_the_same_frame_and_found_by_clicks():
    L, B = _images()
    assert lut.same_field_score(L, B) > lut.SAME_FIELD_MIN
    shifted = np.roll(B, (300, 300), axis=(0, 1))
    assert lut.same_field_score(L, shifted) < lut.SAME_FIELD_MIN
    sim, how = lut.place(L, S_LUT, [("100x", B, BF_SIM)])
    assert "same frame" in how and sim.scale == pytest.approx(2 * S_BF) and (sim.tx, sim.ty) == (BF_SIM.tx, BF_SIM.ty)
    # the twisted region: the shade under a click above the gate, below it, and over it (Shift-click adds)
    pieces = []
    for y in (9.0, -9.0, 0.0):
        px = sim.inverse([[-20.0, y]])[0]
        got = lut.find_region(L, tuple(px), lut.FIND_STEP, sim.scale)
        assert got, y
        pieces += lut.to_chip(sim, got[:1])
    region = geo.regions(lut.join(pieces)).merged()
    assert len(geo.to_polys(region)) == 1
    truth = geo.region(geo.rect(-40, -15, 0, 15))
    assert geo.area(region & truth) / geo.area(truth) > 0.93 and geo.area(region - truth) < 0.07 * geo.area(truth)
    # the stack's outline: every flake, not the gate's metal off it
    st = geo.regions(lut.to_chip(sim, lut.stack_outline(L, sim.scale))).merged()
    stack = geo.region(geo.rect(-55, -20, 15, 20))
    assert geo.area(st & stack) / geo.area(stack) > 0.95 and geo.area(st - stack) < 0.05 * geo.area(stack)
    # nothing in common with any aligned image: said, with what to do
    with pytest.raises(ValueError, match="bright-field image taken at the same place"):
        lut.place(L, S_LUT, [("100x", np.full_like(B, 128), BF_SIM)])


def test_graphene_hall_bar_from_the_lut_alone(cfg, tmp_path):
    """The LUT loaded at the board etch, the twisted region found on it by clicks, Generate fits the Hall bar and the board
    etch clears the stack's outline — no flake located. The metal bottom gate's Draw window needs no image."""
    pytest.importorskip("PyQt6")
    from ustack.app import make_app
    from ustack.ui.main_window import MainWindow
    from ustack.ui.style import setup_application
    from ustack.ui.shape_window import ShapeDialog
    app = make_app()
    setup_application(app)
    cfg.set_preset("gr.twisted_margin_um", 0.5)                  # TEST VALUE
    cfg.set_preset("gr.tg_exit_clearance_um", 1.0)               # TEST VALUE
    for rid, v in (("ebl.contact_overlap_um", 1.0), ("ebl.etch_mask_overhang_um", 1.0)):
        cfg.rules[rid].value, cfg.rules[rid].status = v, "approved"   # TEST VALUE
    L, B = _images()
    cv2.imwrite(str(tmp_path / "bf100.png"), B)
    cv2.imwrite(str(tmp_path / "lut100.png"), L)
    win = MainWindow(cfg)
    win.adopt_spec(templates.new_device_from(templates.load_template("mattg_metal_gates"), "gr lut"), "new")
    p = win.ebl_flow
    assert p.flow.bondpads == "MATTG batch 2 chip"                # graphene devices start on the MATTG chip
    p.select_step("metal_bottom_gate")
    d = ShapeDialog(p, "metal_bottom_gate")                       # no image: the bond-pad pattern to draw on
    assert d.image_combo.currentText() == "none" and d.canvas.overlays and "no image" in d.hint.text().lower()
    d.close()
    ef.generate(win.spec, p.flow, "metal_bottom_gate", cfg, p.bondpads())
    p.select_step("board_etch")
    assert p.load_image("100x", str(tmp_path / "bf100.png"))
    p.step.transforms["100x"] = BF_SIM.to_json()                   # aligned (as Align to bond pads would)
    assert p.load_lut(str(tmp_path / "lut100.png"), "100x")
    st = p.step
    assert st.lut["transform"] and "same frame" in st.lut["how"] and st.lut["stack"]
    p.open_lut_window()
    sim = Similarity.from_json(st.lut["transform"])
    for k, y in enumerate((9.0, -9.0, 0.0)):
        px = sim.inverse([[-20.0, y]])[0]
        p.lut_dialog.find_at(px[0], px[1], add=k > 0)
    assert st.twisted_how.startswith(ef.LUT_HOW) and 1000 < geo.area(geo.regions(st.twisted).merged()) < 1300
    # the graphene outlines go off in the EBL canvas's Layers card once the region is on the LUT; the others stay ticked
    grs = [l.uid for l in win.spec.layers if l.material == "graphene"]
    assert grs and all(not p.layer_shown(f"flake:{u}") for u in grs)
    assert all(p.layer_shown(f"flake:{l.uid}") for l in win.spec.layers if l.uid not in grs)
    regions = [list(map(list, q)) for q in st.twisted]
    p.set_twisted_from_lut("board_etch", [], "cleared")            # cleared: ticked again
    assert all(p.layer_shown(f"flake:{u}") for u in grs)
    p.set_twisted_from_lut("board_etch", regions, "found")
    assert all(not p.layer_shown(f"flake:{u}") for u in grs)
    ef.refresh_twisted(win.spec, st)                               # the LUT's region is kept
    assert st.twisted_how.startswith(ef.LUT_HOW)
    assert len(st.twisted) == 1                                    # the three pieces joined across the gate's edges
    ef.generate(win.spec, p.flow, "board_etch", cfg, p.bondpads())
    lay = ef.gr_layout(p.flow, "board_etch")
    assert lay is not None and len(lay.probes) >= 2
    etch = geo.regions(st.shapes["board_etch"]).merged()
    assert not (etch & geo.region(geo.rect(-54, -19, -50, -16))).is_empty()   # the stack's corner, cleared
    assert any("LUT image" in n for n in st.notes)
    p.lut_dialog.close()


def test_the_mattg_chip_is_a_preset():
    from ustack import bondpads
    bp = bondpads.load_preset("MATTG batch 2 chip")
    assert len(bp.pad_ends()) == 48 and len(bp.layer_polys("markers")) == 236


LAB = DATA / "2026-09-28"


@pytest.mark.skipif(not LAB.is_dir(), reason="the lab's MATTG images are not here")
def test_the_lab_lut_is_placed_as_the_lab_placed_it():
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import mattg_registration as mr
    from ustack import registration as reg
    from ustack.gds_io import read_polygons
    pat = "MATTG device_Stack5_Alternating_1.22_-2.44_Washed_Left_0_Bottom_1_{}.jpg"
    truth = mr.session_truth(5).get("stack_5_100x_LUT.jpg")
    if truth is None:
        pytest.skip("no lab session")
    ims = {}
    for m, fov in (("5x", 2865.6), ("20x", 716.4), ("100x", 143.28)):
        im = cv2.imread(str(LAB / pat.format(m + "_BF")))
        ims[m] = (im, fov / im.shape[1])
    res = reg.align_images(ims, read_polygons(mr.SESS / "stack_5.gds"), mr.LAYERS, site=(0.0, 0.0), search_radius_um=1500.0)
    L = cv2.imread(str(LAB / pat.format("100x_LUT")))
    sim, how = lut.place(L, 143.28 / L.shape[1], [(m, ims[m][0], res[m]) for m in ("100x", "20x", "5x") if m in res])
    assert "same frame" in how
    c = mr.device_centre(5)
    px = sim.inverse([c])[0]
    tc = np.array(truth.px_to_chip(np.array([px[0]]), np.array([px[1]]), L.shape[1], L.shape[0])).ravel()
    assert np.hypot(tc[0] - c[0], tc[1] - c[1]) < 0.3
