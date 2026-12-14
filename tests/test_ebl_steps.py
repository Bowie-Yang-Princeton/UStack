"""A device's own EBL steps (user, 2026-11-23): only the steps the sample needs, in sequence, from its template (changed
when the device is made, or in Stage 2 › Edit steps…); the classic graphene step is gone. And the Structure view:
Separate Parts and Export to image."""

import pytest

from ustack import ebl_flow as ef
from ustack import ebl_steps as es
from ustack import scene3d, templates


def _graphene(metal_bg: bool):
    spec = templates.new_device_from(templates.load_template("xia_graphene"), "gr")
    if metal_bg:
        spec.by_function("bottom_gate")[0].material = "Ti/Au"
    return spec


def test_templates_keep_their_steps_and_the_stack_decides_the_default(cfg):
    want = {"xu_tmd": ["hall_bars", "contact_gate", "electrodes"],
            "xia_graphene": ["board_etch", "metal_top_gate", "stack_etch", "contacts"],     # the DRC notes' order (2026-12-07)
            "ju_rhombohedral": ["stack_etch", "contacts"],
            "mattg_metal_gates": ["metal_bottom_gate", "board_etch", "metal_top_gate", "stack_etch", "contacts"]}
    for tid, steps in want.items():
        tpl = templates.load_template(tid)
        assert tpl.ebl_steps == steps                              # kept in the template file
        assert es.default_steps(tpl, cfg) == steps
        assert templates.new_device_from(tpl).ebl_steps == steps
        assert not es.unassigned_metal(tpl, steps, cfg)
    # the user's example: a metal back gate first, the stack, the etch, a metal top gate, the Hall-bar contacts
    spec = _graphene(True)
    assert es.default_steps(spec, cfg) == ["metal_bottom_gate", "board_etch", "metal_top_gate", "stack_etch", "contacts"]
    # the template's own sequence does not write the metal bottom gate: said
    assert [l.uid for l in es.unassigned_metal(spec, spec.ebl_steps, cfg)] == ["BG"]
    spec.ebl_steps = es.default_steps(spec, cfg)
    again = type(spec).from_json(spec.to_json())
    assert again.ebl_steps == spec.ebl_steps


def test_flow_shows_only_the_devices_steps(cfg):
    spec = _graphene(True)
    spec.ebl_steps = es.default_steps(spec, cfg)
    flow = ef.Flow.of(spec)
    assert flow.order == ["metal_bottom_gate", "board_etch", "metal_top_gate", "stack_etch", "contacts"]
    labels = lambda k: [spec.layer(u).uid for u in ef.present_layers(spec, k)]
    assert labels("metal_bottom_gate") == []                         # written on the bare chip
    assert labels("board_etch") == ["BG", "BBN", "GR", "TBN"]         # the stack built, the later metal not yet
    assert labels("stack_etch") == ["BG", "BBN", "GR", "TBN", "TG"]   # the top gate protects the channel
    assert labels("contacts") == ["BG", "BBN", "GR", "TBN", "TG"]
    # the graphene metal-gate workflow has generators (ustack/gr_hallbar.py); without a plan, the top gate asks / says why
    from ustack.config import MissingValues
    with pytest.raises((ValueError, MissingValues)):
        ef.generate(spec, flow, "metal_top_gate", cfg, None)
    flow.step("metal_top_gate").shapes["top_gate"] = [[(0, 0), (10, 0), (10, 3), (0, 3)]]   # drawn by hand
    rows = ef.rule_report(spec, flow, "metal_top_gate", cfg)
    assert rows and all(r["status"] in ("met", "unchecked") for r in rows)
    # a step dropped keeps its data; the order is stored with the device
    flow.set_steps(spec, ["stack_etch", "metal_top_gate", "contacts"])
    assert spec.ebl_steps == ["stack_etch", "metal_top_gate", "contacts"]
    assert ef.Flow.of(spec).order == spec.ebl_steps and "top_gate" in ef.Flow.of(spec).step("metal_top_gate").shapes
    # a device saved before the steps were kept (no ebl_steps): its saved order, for the steps it needs
    xu = templates.new_device_from(templates.load_template("xu_tmd"))
    xu.ebl_steps = None
    xu.stage2 = {"flow": {"order": ["hall_bars", "electrodes", "contact_gate"]}}
    assert ef.Flow.of(xu).order == ["hall_bars", "electrodes", "contact_gate"]


def test_stage2_panel_lists_the_devices_steps_and_edits_them(cfg):
    from ustack.app import make_app
    from ustack.ui.style import setup_application
    from ustack.ui.main_window import MainWindow
    from ustack.ui.template_editor import TemplateEditor
    app = make_app()
    setup_application(app)
    w = MainWindow(cfg)
    spec = _graphene(True)
    w.adopt_spec(spec, "new")
    p = w.ebl_flow
    rows = lambda: [p.step_list.topLevelItem(i).data(0, 0x0100) for i in range(p.step_list.topLevelItemCount())]
    assert rows() == ["board_etch", "metal_top_gate", "stack_etch", "contacts"]   # no classic step, only what the device has
    p.edit_steps(["metal_bottom_gate", "stack_etch", "metal_top_gate", "contacts"])
    assert rows() == ["metal_bottom_gate", "stack_etch", "metal_top_gate", "contacts"]
    assert w.spec.ebl_steps == rows()
    p.select_step("metal_top_gate")
    card = p.cards["metal_top_gate"]["step_card"]
    from ustack.ui.style import QtWidgets
    gen = [b for b in card.findChildren(QtWidgets.QPushButton) if b.text().strip() == "Generate"]
    assert gen and not gen[0].isEnabled()             # a top gate after the etch: not the metal-gate workflow, drawn by hand
    p.edit_steps(["metal_bottom_gate", "board_etch", "metal_top_gate", "stack_etch", "contacts"])
    p.select_step("metal_top_gate")
    card = p.cards["metal_top_gate"]["step_card"]
    gen = [b for b in card.findChildren(QtWidgets.QPushButton) if b.text().strip() == "Generate"]
    assert gen and gen[0].isEnabled()                 # the graphene workflow (top gate before the Hall-bar etch): generated
    assert p.add_shape("metal_top_gate", "top_gate", [(0, 0), (10, 0), (10, 3), (0, 3)]) == 0
    # the template editor carries the template's steps
    tpl = templates.load_template("xu_tmd")
    ed = TemplateEditor(cfg, tpl)
    assert ed.steps.steps() == ["hall_bars", "contact_gate", "electrodes"]
    ed.steps.list.setCurrentRow(1)
    ed.steps.drop()
    assert tpl.ebl_steps == ["hall_bars", "electrodes"]
    ed.steps.list.setCurrentRow(0)                                     # added after the selected step
    ed.steps.add("contact_gate")
    assert tpl.ebl_steps == ["hall_bars", "contact_gate", "electrodes"]
    ed.close()
    w.dirty = False
    w.close()


def test_separate_parts_and_export_the_structure_view(cfg, tmp_path):
    parts = lambda spec: [[l.uid for l, g in zip(spec.layers, scene3d.part_groups(spec, cfg)) if g == k]
                          for k in sorted(set(scene3d.part_groups(spec, cfg)))]
    # tWSe2: the device on the fingers on the bottom hBN; the contact gate on the middle hBN; the top gate on its hBN
    # (the built-in Xu template has the leads right after the contact gate: they sit on it)
    assert parts(templates.load_template("xu_tmd")) == [["S0"], ["BG"], ["BBN", "PT", "TMD1", "TMD2"], ["MBN", "CG", "LEADS"],
                                                        ["TBN", "TG"], ["CAP"]]
    # graphene with no metal touching it: on its own; the metal top gate on its hBN, the contacts with it
    assert parts(templates.load_template("xia_graphene")) == [["S0"], ["BG"], ["BBN"], ["GR"], ["TBN", "TG", "CT"]]
    from ustack.app import make_app
    from ustack.ui.style import setup_application
    from ustack.ui.main_window import MainWindow
    app = make_app()
    setup_application(app)
    w = MainWindow(cfg)
    w.resize(1400, 900)
    w.show()
    w.adopt_spec(templates.new_device_from(templates.load_template("xu_tmd"), "x"), "new")
    v = w.view3d
    v.set_explode(4.0)
    v.set_separate("parts")
    h = v._heights()
    gaps = [round(h[i][0] - h[i - 1][1], 6) for i in range(1, len(h))]
    assert gaps[2] == 0 and gaps[3] == 0 and gaps[1] > 0             # BBN → PT → TMD1 together, BG → BBN apart
    v.set_separate("layers")
    h = v._heights()
    assert all(h[i][0] - h[i - 1][1] > 0 for i in range(1, len(h)))
    v.set_separate("parts")
    out = w.save_structure_image(tmp_path / "s.jpg")
    assert out is not None and out.stat().st_size > 1000
    from ustack.ui.style import QtGui
    img = QtGui.QImage(str(out))
    assert img.width() <= 2 * v.width() and img.height() <= 2 * v.height()   # the view at 2×, cropped to the stack
    full = v.render_image()
    v.set_hidden({s.uid for s in v.slabs if s.uid != "BG"})          # only the layers shown
    small = v.render_image()
    assert small is not None

    def substrate_px(im):                                             # pixels of the substrate's colour (top face)
        c = QtGui.QColor(scene3d.MATERIAL_COLORS["substrate"])
        n = 0
        for y in range(0, im.height(), 6):
            for x in range(0, im.width(), 6):
                q = im.pixelColor(x, y)
                n += abs(q.red() - c.red()) + abs(q.green() - c.green()) + abs(q.blue() - c.blue()) < 40
        return n
    assert substrate_px(full) > 50 * max(substrate_px(small), 1)       # the hidden substrate is not in it
    w.dirty = False
    w.close()
