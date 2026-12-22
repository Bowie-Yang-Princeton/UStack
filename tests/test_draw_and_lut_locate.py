"""User requests of 2026-12-14: the stack after etch keeps only the device region (no long hBN strip under the top-gate lead);
the LUT image comes before the flakes in a step card and graphene layers are located on it (TMD devices never need it); a
polygon being drawn closes on its first point; several flakes chosen are drawn one after the other (Next layer ›); Delete
removes the chosen shape in the drawing windows."""

import cv2
import pytest

from ustack import ebl_flow as ef
from ustack import geometry as geo
from ustack import gr_hallbar as gh
from ustack import templates
from ustack.alignment import Similarity

from test_lut import BF_SIM, S_LUT

import numpy as np

#: The graphene layer to find: an L (no symmetry, so its place and turn are unique), chip µm.
G_L = [(-40.0, -15.0), (0.0, -15.0), (0.0, 0.0), (-20.0, 0.0), (-20.0, 15.0), (-40.0, 15.0)]


def _l_images():
    """A LUT image (black substrate, the stack one shade, the graphene L a darker one) and the bright-field image of the
    same frame, where the L barely shows."""
    lsim = Similarity(S_LUT, 0.0, BF_SIM.tx, BF_SIM.ty)
    L = np.zeros((800, 1200, 3), np.uint8)
    stack = np.array(lsim.inverse(geo.rect(-55, -22, 15, 22)), np.int32)
    ell = np.array(lsim.inverse(G_L), np.int32)
    cv2.fillPoly(L, [stack], (0, 210, 0))
    cv2.fillPoly(L, [ell], (0, 160, 0))
    L = np.clip(L + np.random.default_rng(0).normal(0, 1.0, L.shape), 0, 255).astype(np.uint8)
    B = np.full((1600, 2400, 3), (120, 140, 135), np.uint8)
    cv2.fillPoly(B, [np.array(BF_SIM.inverse(geo.rect(-55, -22, 15, 22)), np.int32)], (200, 210, 120))
    cv2.fillPoly(B, [np.array(BF_SIM.inverse(G_L), np.int32)], (197, 207, 118))
    B = np.clip(B + np.random.default_rng(1).normal(0, 1.5, B.shape), 0, 255).astype(np.uint8)
    return L, B


def _app():
    pytest.importorskip("PyQt6")
    from ustack.app import make_app
    from ustack.ui.style import setup_application
    app = make_app()
    setup_application(app)
    return app


# ---------------------------------------------------------------------- the kept strip round the top-gate lead
def test_the_kept_strip_ends_where_it_leaves_the_graphene(cfg):
    """The strip the board etch keeps round the top-gate lead runs only until the strip has left the graphene (+ its own
    margin), however far the lead itself goes on (``gr.tg_exit_clearance_um``)."""
    from test_graphene_hallbar import BG, _values
    p = _values(cfg)
    cfg.set_preset("gr.tg_exit_clearance_um", 20.0)                       # TEST VALUE (the lab's 20 µm)
    p = gh.GrParams.from_config(cfg, ("twisted_margin", "tg_exit_clearance", "etch_overhang"))
    twisted = [geo.rect(-30, -9, -5, 8)]
    graphene = [geo.rect(-36, -14, 2, 13)]
    lay = gh.fit_hall_bar(twisted, BG, p)
    gh.plan_top_gate(lay, graphene + twisted, p, BG)
    strip = geo.regions(lay.frame.polys_chip(gh.lead_strip(lay, p))).merged()
    gr_reg = geo.regions(graphene).merged()
    lead_end = lay.frame.to_chip([lay.lead[-1]])[0]
    # the lead still leaves the graphene by the clearance …
    assert geo.distance_to_region(lead_end[0], lead_end[1], gr_reg) > 15
    # … but its kept strip stops just past the graphene
    assert not (strip - gr_reg).is_empty()
    assert (strip - geo.sized(gr_reg, p.kept_around_lead + p.tg_lead_width + 0.1)).is_empty(), \
        geo.bbox(strip - geo.sized(gr_reg, p.kept_around_lead + p.tg_lead_width))
    # a layout planned before (strip to the lead's end) is cut back the same way
    old = gh.GrLayout.from_json(lay.to_json())
    old.kept_end = lay.lead[-1][0]
    assert gh.kept_end_for(old, graphene + twisted, p) == pytest.approx(lay.kept_end, abs=1e-6)


# ---------------------------------------------------------------------- the LUT before the flakes; graphene located on it
def test_graphene_is_located_on_the_lut_image_tmd_never_asks(cfg, tmp_path):
    app = _app()
    from ustack.ui.main_window import MainWindow
    from ustack.ui.style import QtWidgets
    warned = []
    L, B = _l_images()
    cv2.imwrite(str(tmp_path / "bf100.png"), B)
    cv2.imwrite(str(tmp_path / "lut100.png"), L)
    win = MainWindow(cfg)
    win.warn = lambda title, text, rules=(): warned.append(text)
    # a TMD device: no LUT section on any step
    win.adopt_spec(templates.new_device_from(templates.load_template("xu_tmd"), "tmd"), "new")
    p = win.ebl_flow
    assert not any(p._needs_lut(k) for k in p.flow.order)
    # a graphene device: the LUT section after the alignment, before the flakes
    spec = templates.new_device_from(templates.load_template("mattg_metal_gates"), "gr")
    spec.layer("G1").outline = [[x + 25.0, y] for x, y in G_L]           # traced in Flake images (its own frame)
    win.adopt_spec(spec, "new")
    p = win.ebl_flow
    assert not p._needs_lut("metal_bottom_gate") and p._needs_lut("board_etch")
    p.select_step("board_etch")
    win.resize(1400, 900)
    win.show()
    win.center_tabs.setCurrentWidget(win.ebl_page)
    app.processEvents()
    card = p.cards["board_etch"]["step_card"]
    labels = {w.text(): w for w in card.findChildren(QtWidgets.QLabel)}
    ys = [labels[t].mapTo(card, labels[t].rect().topLeft()).y()
          for t in ("Alignment To The Bond Pads", "LUT Image", "Flakes On The Chip")]
    assert ys == sorted(ys)
    assert p.load_image("100x", str(tmp_path / "bf100.png"))
    p.step.transforms["100x"] = BF_SIM.to_json()
    # no LUT image: the graphene layer is not looked for in bright field, the LUT is asked for
    p.locate()
    assert "G1" not in p.step.outlines and warned and "LUT image" in warned[-1] and "Graphene 1" in warned[-1]
    # with it: found on the LUT image
    assert p.load_lut(str(tmp_path / "lut100.png"), "100x")
    p.locate()
    rec = p.step.located.get("G1") or {}
    assert rec.get("how") == "located" and rec.get("method") == "LUT image", warned[-1:]
    got = geo.regions(p.step.outlines["G1"]).merged()
    truth = geo.region(G_L)
    assert geo.area(got ^ truth) < 0.05 * geo.area(truth)
    # Draw outline offers the LUT image, and opens on it for a graphene layer
    p._fill_step()
    p.flake_list.setCurrentItem(next(p.flake_list.topLevelItem(i) for i in range(p.flake_list.topLevelItemCount())
                                     if p.flake_list.topLevelItem(i).data(0, 256) == "G1"))
    p.draw_outline()
    d = p.outline_dialog
    assert d.image_combo.findData("lut") >= 0 and d.obj == "lut" and "step:lut" in d.canvas.images
    d.close()
    win.dirty = False


# ---------------------------------------------------------------------- drawing: close on the first point; Delete
def test_a_polygon_closes_on_its_first_point_and_delete_removes_the_shape():
    app = _app()
    from PyQt6.QtTest import QTest
    from ustack.ui.canvas import Canvas
    from ustack.ui.style import QtCore
    Qt = QtCore.Qt
    c = Canvas()
    c.resize(600, 500)
    c.show()
    c.fit_rect(QtCore.QRectF(-50, -50, 100, 100))
    app.processEvents()
    got = []
    c.polygonDrawn.connect(got.append)
    c.set_tool("draw")
    pts = [(-20.0, -20.0), (20.0, -20.0), (20.0, 20.0)]
    for x, y in pts:
        QTest.mouseClick(c.viewport(), Qt.MouseButton.LeftButton, pos=c.mapFromScene(QtCore.QPointF(x, y)))
    near = c.mapFromScene(QtCore.QPointF(*pts[0])) + QtCore.QPoint(4, -3)      # a few px off the first point
    from ustack.ui.style import QtGui
    move = QtGui.QMouseEvent(QtCore.QEvent.Type.MouseMove, QtCore.QPointF(near), QtCore.QPointF(c.viewport().mapToGlobal(near)),
                             Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    app.sendEvent(c.viewport(), move)
    assert c._snap_item is not None                                         # the ring on the first point
    QTest.mouseClick(c.viewport(), Qt.MouseButton.LeftButton, pos=near)
    assert len(got) == 1 and len(got[0]) == 3 and got[0][0] == pytest.approx(pts[0], abs=0.2)
    assert not c._draft and c._snap_item is None
    # Delete with an outline chosen and no point selected: the window is told to delete the shape
    c.set_tool("pointer")
    c.set_polygon("shape:0", got[0], "#3355aa", True, 100, 0.1)
    c.set_active_polygon("shape:0")
    asked = []
    c.deletePressed.connect(lambda: asked.append(1))
    QTest.keyClick(c.viewport(), Qt.Key.Key_Delete)
    assert asked == [1] and len(c.polys["shape:0"].points) == 3
    c.close()


def test_several_flakes_drawn_one_after_the_other_and_delete_in_the_windows(cfg):
    app = _app()
    from PyQt6.QtTest import QTest
    from ustack.ui.shape_window import ShapeDialog
    from ustack.ui.style import QtCore
    from test_fingers_flow import FLAKES, _ui_with_traced_tmds
    Qt = QtCore.Qt
    app, w, spec = _ui_with_traced_tmds(cfg)
    p = w.ebl_flow
    p.select_step("hall_bars")
    p.step.outlines = {"TMD1": [list(map(tuple, FLAKES["TMD1"][0]))]}
    p.step.located = {"TMD1": {"how": "located"}}
    p._fill_step()
    items = {p.flake_list.topLevelItem(i).data(0, 256): p.flake_list.topLevelItem(i) for i in range(p.flake_list.topLevelItemCount())}
    for uid in ("TMD2", "TMD1"):
        items[uid].setSelected(True)
    p.draw_outline()
    d = p.outline_dialog
    assert d.queue == ["TMD1", "TMD2"] and d.uid == "TMD1"
    assert d.next_btn.isVisible() and "TMD2" in d.next_btn.text() or spec.layer("TMD2").label in d.next_btn.text()
    assert d.queue_label.text() == "Layer 1 of 2" and not d.prev_btn.isEnabled()
    d.next_layer()
    assert d.uid == "TMD2" and d.queue_label.text() == "Layer 2 of 2" and not d.next_btn.isEnabled()
    d.previous_layer()
    assert d.uid == "TMD1"
    # Delete: this flake's outline goes
    d.canvas.set_active_polygon("outline:TMD1#0")
    QTest.keyClick(d.canvas.viewport(), Qt.Key.Key_Delete)
    assert not p.step.outlines.get("TMD1")
    d.close()
    # the pattern windows: Delete removes the chosen shape
    s = ShapeDialog(p, "hall_bars")
    p.step.shapes[s.purpose] = [geo.rect(-5, -5, 5, 5), geo.rect(10, 10, 15, 15)]
    s.redraw()
    key = next(k for k in s.canvas.polys if k.startswith("shape:"))
    s.canvas.set_active_polygon(key)
    QTest.keyClick(s.canvas.viewport(), Qt.Key.Key_Delete)
    assert len(p.step.shapes.get(s.purpose) or []) == 1
    s.close()
    w.dirty = False


# ---------------------------------------------------------------------- drawn, then deleted: back to the traced border
def test_a_flake_drawn_then_deleted_goes_back_to_its_traced_border(cfg):
    app = _app()
    from test_fingers_flow import _ui_with_traced_tmds
    app, w, spec = _ui_with_traced_tmds(cfg)
    p = w.ebl_flow
    layer = spec.layer("TMD1")
    original = [list(q) for q in layer.outline]
    p.select_step("contact_gate")
    assert "TMD1" in ef.present_layers(spec, "contact_gate")
    drawn = [(300.0, 200.0), (330.0, 200.0), (330.0, 215.0), (310.0, 230.0)]          # another shape, elsewhere
    p.set_outline("TMD1", drawn, "drawn")
    assert layer.outline != original                                            # Flake layout / Structure take the chip shape
    p.clear_outline("TMD1")
    assert layer.outline == original                                            # deleted: its own shape and place again
    assert "TMD1" not in spec.stage2.get(ef.BEFORE_CHIP, {})
    w.dirty = False


# ---------------------------------------------------------------------- descriptions behind an ⓘ next to the title
def test_descriptions_under_titles_become_info_icons(cfg):
    app = _app()
    from ustack.ui.style import Card, InfoIcon, QtWidgets, label
    from ustack.ui.widgets import modernize
    root = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(root)
    lay.addWidget(label("Images", "cardTitle"))
    desc = label("Load what you have; one of 5x / 10x / 20x is needed.", "hint", wrap=True)
    lay.addWidget(desc)
    status = label("No LUT image.", "faint", wrap=True)                         # a status line stays
    lay.addWidget(status)
    card = Card("Bond Pads", "The chip pattern every step is written on.")
    card.layout.addWidget(label("Upload one image per flake, then trace.", "hint", wrap=True))
    lay.addWidget(card)
    modernize(root)
    icons = root.findChildren(InfoIcon)
    texts = sorted(i.description for i in icons)
    assert len(icons) == 2 and desc.isHidden() and not status.isHidden()
    assert texts[0].startswith("Load what you have") and "Upload one image" in texts[1] and "chip pattern" in texts[1]
    modernize(root)                                                              # twice: nothing folded again
    assert len(root.findChildren(InfoIcon)) == 2


def test_the_info_box_stays_inside_the_window(cfg):
    app = _app()
    from ustack.ui.style import InfoIcon, QtCore, QtWidgets, info_popup
    win = QtWidgets.QWidget()
    win.setGeometry(100, 100, 500, 400)
    lay = QtWidgets.QHBoxLayout(win)
    lay.addStretch(1)
    icon = InfoIcon("A long description of the section. " * 12)
    lay.addWidget(icon)                                                         # at the window's right edge
    win.show()
    app.processEvents()
    info_popup().show_for(icon, icon.description)
    box = info_popup().frameGeometry()
    area = win.frameGeometry()
    assert box.width() <= 320 and box.right() <= area.right() and box.left() >= area.left()
    assert box.height() > 3 * info_popup().text.fontMetrics().height()          # wrapped, not one long line
    icon.leaveEvent(QtCore.QEvent(QtCore.QEvent.Type.Leave))
    assert not info_popup().isVisible()
    win.close()
