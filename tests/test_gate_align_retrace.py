"""User requests of 2026-12-16: the planned top gate follows the real bottom gate in Flake layout / Structure (when the stack
was found on the chip turned against the plan); a flake whose border the chip replaced goes back to the border traced from
its own image once its chip outline is deleted (also when the original border was not kept); Auto trace on a graphene
layer takes its monolayer piece, and the colour tracer never prefers a piece cut off by the photo's edge."""

import math

import cv2
import numpy as np
import pytest

from ustack import ebl_flow as ef
from ustack import geometry as geo
from ustack import gr_hallbar as gh
from ustack import imaging
from ustack import templates

from test_graphene_layers import UM_PX, _synthetic


def _rot(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def test_planned_metal_follows_the_real_bottom_gate():
    spec = templates.new_device_from(templates.load_template("mattg_metal_gates"), "gr")
    flow = ef.Flow.of(spec)
    tg_plan = [geo.rect(-10, -1, 10, 1)]                                   # planned along the gate (Flake layout = chip)
    spec.stage2[ef.AUTO_PLAN_KEY] = {"gr": {"chip_frame": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], "metal": {"top_gate": tg_plan}}}
    bg_chip = [geo.rect(-60, -2.5, 60, 2.5)]
    # the stack was found on the chip turned 32° against the plan: Flake layout → chip is that turn now
    view = {"fixed": {}, "frame": (_rot(32.0), np.array([5.0, -3.0]))}
    bg_layout = [ef.to_layout(view["frame"], q) for q in bg_chip]
    tg_now = ef.plan_to_view(spec, flow, tg_plan, view)
    assert gh.gate_axis(tg_now) == pytest.approx(gh.gate_axis(bg_layout), abs=1e-6)
    assert gh.gate_axis(bg_layout) == pytest.approx(-32.0, abs=1e-6)
    # over the gate, not beside it
    assert geo.area(geo.regions(tg_now).merged() & geo.regions(bg_layout).merged()) > 0.99 * geo.area(geo.regions(tg_now).merged())
    # as planned: nothing moves
    same = {"fixed": {}, "frame": (np.eye(2), np.zeros(2))}
    assert ef.plan_to_view(spec, flow, tg_plan, same) == tg_plan


def _same_shape(a, b, tol=0.02):
    """The same border up to a shift (an image not placed yet re-centres its border on the origin)."""
    ca, cb = geo.centroid(a), geo.centroid(b)
    ra = geo.region([(x - ca[0], y - ca[1]) for x, y in a])
    rb = geo.region([(x - cb[0], y - cb[1]) for x, y in b])
    return geo.area(ra ^ rb) < tol * geo.area(rb)


def _photo_with_glue(path):
    """The synthetic cut monolayer plus a piece of tape glue (darker, coloured) cut off by the photo's left edge."""
    im = _synthetic()
    cv2.rectangle(im, (0, 520), (70, 700), (90, 120, 160), -1)
    cv2.imwrite(str(path), im)


def test_graphene_auto_trace_takes_its_piece_and_a_deleted_chip_shape_is_retraced(cfg, tmp_path):
    pytest.importorskip("PyQt6")
    from ustack.app import make_app
    from ustack.ui.main_window import MainWindow
    from ustack.ui.style import setup_application
    app = make_app()
    setup_application(app)
    path = tmp_path / "cut.png"
    _photo_with_glue(path)
    cfg.set_preset("optics.sio2_thickness_nm", 285.0)                              # TEST VALUE
    win = MainWindow(cfg)
    win.adopt_spec(templates.new_device_from(templates.load_template("mattg_metal_gates"), "gr cut"), "new")
    panel = win.flake_panel
    panel.objective.setCurrentIndex(panel.objective.findData("100x"))
    devs = [l.uid for l in win.spec.layers if l.function == "device_layer"]
    assert panel.upload(devs[0], str(path))
    win.spec.layer(devs[0]).image["um_per_px"] = UM_PX
    panel.find_cut_pieces(devs[0], targets=panel.default_assignment(devs[0], 3, by_stack=True))
    g2 = win.spec.layer(devs[1])
    traced = [tuple(q) for q in g2.outline]
    # Auto trace on the graphene layer: its own monolayer piece (piece 2), never the glue at the edge
    g2.outline = [[0.0, 0.0], [5.0, 0.0], [5.0, 5.0]]
    assert panel.auto_trace(devs[1])
    assert g2.image["trace"]["piece"] == 2 and g2.image["trace"]["mode"] == "monolayer"
    assert _same_shape(g2.outline, traced)
    # the chip shape replaced the border before the original was kept (devices saved before 2026-12-14): once the flake
    # has no outline on the chip, the border is traced again from its own image
    g2.outline = [[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0]]
    g2.image["trace"]["how"] = "chip"
    flow = ef.Flow.of(win.spec)
    assert devs[1] in ef.sync_layout_from_chip(win.spec, flow, cfg)
    assert _same_shape(g2.outline, traced)
    assert g2.image["trace"]["how"] == "auto" and g2.image["trace"]["piece"] == 2
    win.dirty = False


def test_the_colour_tracer_prefers_a_flake_inside_the_field():
    im = np.full((600, 900, 3), (150, 146, 140), np.uint8)
    cv2.rectangle(im, (0, 0), (260, 600), (60, 90, 150), -1)                      # big glue patch along the left edge
    cv2.rectangle(im, (520, 250), (640, 330), (120, 150, 110), -1)                # the flake, inside the field
    poly, seed = imaging.auto_trace(im, "any", "flake")
    xs = [p[0] for p in poly]
    assert min(xs) > 480 and 520 <= seed[0] <= 640
