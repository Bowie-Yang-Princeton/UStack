"""User report 2026-12-10 on MATTG stack 4 test: (1) switching to the MATTG chip left the flakes, plans and patterns at the
old preset's device site, out of view (and the image aligned on the new chip was not shown, the canvas fitting the old
flakes); (2) the auto design then failed with a misleading message (the flakes on the chip lay 7.8 mm from the gate);
(3) text must be copyable; (4) the auto design window's left column narrow, its messages not wrapping."""

import pytest

from ustack import ebl_flow as ef
from ustack import geometry as geo
from ustack import templates


def _app():
    pytest.importorskip("PyQt6")
    from ustack.app import make_app
    from ustack.ui.style import setup_application
    app = make_app()
    setup_application(app)
    return app


def test_switching_bond_pads_moves_what_is_on_the_chip(cfg):
    app = _app()
    from ustack import bondpads as bpads
    from ustack.ui.main_window import MainWindow
    mattg = bpads.load_preset("MATTG batch 2 chip")
    other = bpads.save_preset("Far pattern", mattg.gds, dict(mattg.layers), site=(-7000.0, 3500.0))
    win = MainWindow(cfg)
    win.adopt_spec(templates.new_device_from(templates.load_template("mattg_metal_gates"), "switch"), "new")
    p = win.ebl_flow
    p.flow.bondpads = other.name
    st = p.flow.step("board_etch")
    bbn = [(-7030.0, 3490.0), (-7010.0, 3490.0), (-7010.0, 3510.0), (-7030.0, 3510.0)]
    st.outlines["BBN"] = [bbn]
    st.located["BBN"] = {"how": "located", "score": 0.8}
    st.transforms["100x"] = {"um_per_px": 0.06, "angle_deg": 0.0, "tx_um": -7090.0, "ty_um": 3550.0, "mirror": False}
    p.flow.step("metal_bottom_gate").shapes["bottom_gate"] = [[(-7040.0, 3498.0), (-6960.0, 3498.0), (-6960.0, 3502.0),
                                                                (-7040.0, 3502.0)]]
    p.build()
    p.bp_combo.setCurrentIndex(p.bp_combo.findData(mattg.name))
    p._choose_bondpads()
    assert p.flow.bondpads == mattg.name
    c = geo.centroid(st.outlines["BBN"][0])
    assert abs(c[0] + 20) < 1e-6 and abs(c[1]) < 1e-6                         # same place relative to the new site
    assert st.transforms["100x"]["tx_um"] == pytest.approx(-90.0) and st.transforms["100x"]["ty_um"] == pytest.approx(50.0)
    assert abs(geo.centroid(p.flow.step("metal_bottom_gate").shapes["bottom_gate"][0])[0]) < 1e-6
    assert ef.chip_offset(p.flow, mattg) is None
    win.dirty = False
    app.processEvents()


def test_auto_design_says_when_the_flakes_on_the_chip_are_off_the_gate(cfg):
    from ustack import autolayout_gr as ag
    spec = templates.new_device_from(templates.load_template("mattg_metal_gates"), "off gate")
    far = {"BBN": ("board_etch", [[(-7030.0, 3490.0), (-7010.0, 3490.0), (-7010.0, 3510.0), (-7030.0, 3510.0)]])}
    bg = [[(-40.0, -2.0), (40.0, -2.0), (40.0, 2.0), (-40.0, 2.0)]]
    with pytest.raises(ValueError, match=r"mm from the bottom gate.*Locate the flakes again"):
        ag._check_on_chip_near_gate(far, bg, spec, None)
    near = {"BBN": ("board_etch", [[(-30.0, -10.0), (-10.0, -10.0), (-10.0, 10.0), (-30.0, 10.0)]])}
    ag._check_on_chip_near_gate(near, bg, spec, None)                     # on the gate: no complaint


def test_messages_and_lists_can_be_copied(cfg):
    app = _app()
    from ustack.ui import copytext
    from ustack.ui.style import QtCore, QtWidgets, label
    from ustack.ui.panels import IssueList
    w = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(w)
    msg = label("No layout found: the twisted region is too small.", "muted", wrap=True)
    title = label("Bond pads", "fieldLabel")
    issues = IssueList(cfg)
    issues.add("error", "Top gate too narrow")
    issues.add("warning", "Spacing below target")
    for x in (msg, title, issues):
        lay.addWidget(x)
    w.show()
    app.processEvents()
    assert msg.textInteractionFlags() & QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
    assert not (title.textInteractionFlags() & QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
    issues.selectAll()
    assert copytext.copy_view(issues) == "ERROR · Top gate too narrow\nWARNING · Spacing below target"
    assert QtWidgets.QApplication.clipboard().text().startswith("ERROR · Top gate")
    w.close()


def test_auto_design_window_wraps_long_messages(cfg):
    app = _app()
    from ustack.ui.auto_design_window import AutoDesignDialog
    from ustack.ui.main_window import MainWindow
    win = MainWindow(cfg)
    win.adopt_spec(templates.new_device_from(templates.load_template("mattg_metal_gates"), "wrap"), "new")
    d = AutoDesignDialog(win)
    d.resize(1100, 800)
    d.show()
    long = ("No layout found: " + "the twisted region is too small for the Hall bar; " * 6 + "stack.alignment_shift_um, "
            "ebl.device_etch_beyond_bg_um, ebl.contact_overlap_um, gr.twisted_margin_um, gr.strip_pitch_um, "
            "gr.tg_exit_clearance_um.")
    d._failed(long)
    for _ in range(5):
        app.processEvents()
    area = d.state.parentWidget()
    while area is not None and not hasattr(area, "viewport"):
        area = area.parentWidget()
    assert area is not None and area.width() >= 340
    inner = area.widget()
    assert inner.width() <= area.viewport().width() + 1                     # nothing wider than the column: it wraps
    assert d.state.height() > 2 * d.state.fontMetrics().height()
    d.close()
    win.dirty = False


def test_flakes_left_on_another_chip_are_found_and_moved(cfg):
    """A device saved before the fix: its flakes still on the old preset's site, the bottom gate and images on the new
    chip — the Bond Pads card offers to move only what lies far away, by the old site → new site offset."""
    from ustack import bondpads as bpads
    mattg = bpads.load_preset("MATTG batch 2 chip")
    other = bpads.save_preset("Far pattern", mattg.gds, dict(mattg.layers), site=(-7000.0, 3500.0))
    spec = templates.new_device_from(templates.load_template("mattg_metal_gates"), "stranded")
    flow = ef.Flow.of(spec)
    flow.bondpads = mattg.name
    st = flow.step("board_etch")
    st.outlines["BBN"] = [[(-7030.0, 3490.0), (-7010.0, 3490.0), (-7010.0, 3510.0), (-7030.0, 3510.0)]]
    st.transforms["100x"] = {"um_per_px": 0.06, "angle_deg": 0.0, "tx_um": -90.0, "ty_um": 50.0, "mirror": False}
    gate = [[(-40.0, -2.0), (40.0, -2.0), (40.0, 2.0), (-40.0, 2.0)]]
    flow.step("metal_bottom_gate").shapes["bottom_gate"] = gate
    lost = ef.stranded(flow, mattg, bpads.list_presets())
    assert lost["from"] == other.name and (lost["dx"], lost["dy"]) == (7000.0, -3500.0) and lost["count"] == 1
    assert ef.move_stranded(spec, flow, mattg, lost["dx"], lost["dy"]) == 1
    assert geo.centroid(st.outlines["BBN"][0]) == pytest.approx((-20.0, 0.0))
    assert flow.step("metal_bottom_gate").shapes["bottom_gate"] == gate and st.transforms["100x"]["tx_um"] == -90.0
    assert ef.stranded(flow, mattg, bpads.list_presets()) is None
