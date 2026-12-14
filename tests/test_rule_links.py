"""Every error links to its rule (user, 2026-11-22): the lab values an error message is about (``LabConfig.rule_refs``),
the Rules window opened on one (``RulesDialog.show_rule``), the links under issue rows, and the auto design's top-gate
message saying what is wrong."""

import os

import pytest

from ustack import autolayout as al, ebl_flow as ef, templates
from ustack.config import apply_answers

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_rule_refs_finds_the_lab_values_in_a_message(cfg):
    text = ("Spacing 0.3 µm below ebl.contact_spacing_min_um; margin cg.hbn_margin_um (preset), output layer:electrodes, "
            "not a value: e.g. x.y or 1.5 µm")
    keys = cfg.rule_refs(text, ["ebl.contact_width_min_um", None, "rule:no.such_rule"])
    assert keys == ["rule:ebl.contact_width_min_um", "rule:ebl.contact_spacing_min_um", "preset:cg.hbn_margin_um",
                    "layer:electrodes"]
    assert cfg.ref_key("stack.alignment_shift_um") == "rule:stack.alignment_shift_um"
    assert cfg.ref_key("nothing") is None


def _app():
    from ustack.app import make_app
    from ustack.ui.style import setup_application
    app = make_app()
    setup_application(app)
    return app


def test_rules_window_opens_on_the_rule_and_issue_rows_link_to_it(cfg, monkeypatch):
    from PyQt6.QtTest import QTest
    from ustack.ui import widgets
    from ustack.ui.dialogs import RulesDialog
    from ustack.ui.main_window import MainWindow
    from ustack.ui.panels import IssueList
    from ustack.ui.style import QtCore
    app = _app()
    dlg = RulesDialog(cfg)
    dlg.search.setText("electrode")
    dlg.search.apply()
    assert dlg.show_rule("rule:stack.alignment_shift_um")
    assert dlg.tabs.currentIndex() == 0 and dlg.search.text() == ""
    rows = {i.row() for i in dlg.rules_table.selectedIndexes()}
    assert [dlg.rules_table.item(r, 0).text() for r in rows] == ["stack.alignment_shift_um"]
    assert dlg.show_rule("cg.hbn_margin_um") and dlg.tabs.currentIndex() == 3
    assert dlg.presets_table.keys[dlg.presets_table.currentRow()] == "cg.hbn_margin_um"
    assert dlg.show_rule("layer:electrodes") and dlg.tabs.currentIndex() == 1
    assert dlg.layers_table.item(dlg.layers_table.currentRow(), 0).text() == "electrodes"
    assert not dlg.show_rule("rule:no.such_rule")
    # the main window opens it there (exec stubbed)
    w = MainWindow(cfg)
    shown = []
    monkeypatch.setattr(RulesDialog, "exec", lambda self: shown.append(getattr(self, "focus_key", None)) or 0)
    widgets.open_rule(w, cfg, "rule:ebl.contact_width_min_um")
    assert shown == ["rule:ebl.contact_width_min_um"]
    # an issue row: its rule (and those named in its text) as links under it; a click opens the Rules window there
    lst = IssueList(cfg)
    lst.resize(600, 300)
    lst.show()
    it = lst.add("error", "Electrode spacing 0.3 µm (ebl.contact_spacing_min_um)", rules=["ebl.contact_width_min_um"])
    note = lst.add("note", "cg.hbn_margin_um was used")                  # notes: no links
    assert it.data(widgets.RULE_ROLE) == ["rule:ebl.contact_width_min_um", "rule:ebl.contact_spacing_min_um"]
    assert not note.data(widgets.RULE_ROLE)
    app.processEvents()
    opened = []
    monkeypatch.setattr(widgets, "open_rule", lambda parent, config, key: opened.append(key))
    rect = lst.visualItemRect(it)
    pos = QtCore.QPoint(rect.left() + 12, rect.bottom() - 6)            # on the first link
    QTest.mouseClick(lst.viewport(), QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier, pos)
    assert opened == ["rule:ebl.contact_width_min_um"]
    # a links row (auto design window, check window, pop-ups)
    links = widgets.RuleLinks(cfg)
    assert links.set_text("No layout: … stack.alignment_shift_um = 2 µm …") == ["rule:stack.alignment_shift_um"]
    btn = links.findChildren(widgets.QtWidgets.QPushButton)[0]
    assert btn.text() == "Rule › stack.alignment_shift_um"
    btn.click()
    assert opened[-1] == "rule:stack.alignment_shift_um"
    assert links.set_text("nothing here") == [] and links.isHidden()


def test_top_gate_too_narrow_says_so(cfg):
    """User, 2026-11-22: "cannot cover the twisted region by 2 µm, by 1 µm, by 0 µm" did not say what is wrong — a top gate
    narrower than the twisted region is said to be too small, with both sizes and the width needed."""
    from test_autolayout import TEST_VALUES, _spec
    apply_answers(cfg, dict(TEST_VALUES, **{"rule:stack.alignment_shift_um": 1.0}))     # TEST VALUE
    spec = _spec(scramble=2)
    spec.layer("TG").outline = [[-60.0, -2.0], [60.0, -2.0], [60.0, 2.0], [-60.0, 2.0]]    # a 4 µm wide strip
    with pytest.raises(ValueError) as exc:
        al.auto_design(spec, cfg, ef.Flow(), pairs=4)
    msg = str(exc.value)
    assert "too small to cover the twisted region" in msg and "4.0 µm wide" in msg
    assert "stack.alignment_shift_um = 1 µm" in msg and "even with no misalignment margin" in msg
    assert msg.count("too small to cover") == 1                         # said once, not once per margin tried
    assert cfg.rule_refs(msg) == ["rule:stack.alignment_shift_um"]
