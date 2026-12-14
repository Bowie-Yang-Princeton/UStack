"""Bond pads (user, 2026-11-22): one preset per pattern of a multi-pattern substrate, the lab's default preset, a device's
own bond-pad file (in its folder); and the search boxes on the long lists (templates, presets, rules). Synthetic GDS only."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _two_pattern_gds(path):
    """Two patterns 6 mm apart: each a 400 µm landing square and a 6 mm frame (layer 1), a marker (3) and 8 leads (4)."""
    import math
    import klayout.db as kdb
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    L1, L3, L4 = ly.layer(1, 0), ly.layer(3, 0), ly.layer(4, 0)
    um = lambda v: int(round(v * 1000))                                  # noqa: E731
    for cx in (-3500.0, 3500.0):
        top.shapes(L1).insert(kdb.Box(um(cx - 200), um(-200), um(cx + 200), um(200)))
        top.shapes(L1).insert(kdb.Box(um(cx - 3000), um(-3000), um(cx + 3000), um(3000)))
        top.shapes(L3).insert(kdb.Box(um(cx + 600), um(600), um(cx + 620), um(620)))
        for k in range(8):                                               # leads from 150 µm out to 1500 µm
            a = 2 * math.pi * k / 8
            c, s = math.cos(a), math.sin(a)
            w = 10.0
            pts = [(150 * c - w * s, 150 * s + w * c), (1500 * c - 4 * w * s, 1500 * s + 4 * w * c),
                   (1500 * c + 4 * w * s, 1500 * s - 4 * w * c), (150 * c + w * s, 150 * s - w * c)]
            top.shapes(L4).insert(kdb.Polygon([kdb.Point(um(cx + x), um(y)) for x, y in pts]))
    ly.write(str(path))
    return path


def test_multi_pattern_presets_default_and_device_file(cfg, tmp_path):
    from ustack import bondpads as b, ebl_flow as ef
    g = _two_pattern_gds(tmp_path / "two.gds")
    pats = b.find_patterns(g, (1, 0))
    assert [p["site"] for p in pats] == [(-3500.0, 0.0), (3500.0, 0.0)]
    assert pats[0]["region"] == (-6500.0, -3000.0, -500.0, 3000.0)
    layers = {"landing": (1, 0), "markers": (3, 0), "pads": (4, 0)}
    saved = b.save_patterns("Two", g, layers, pats)
    assert len(saved) == 2 and {p.name for p in b.list_presets()} >= {s.name for s in saved}
    one = b.load_preset(saved[1].name)
    assert len(one.polys[(4, 0)]) == 8 and len(one.pad_tips()) == 8        # only its own pattern
    assert all(abs(x - 3500) < 3100 for x, _y in (q for poly in one.polys[(4, 0)] for q in poly))
    assert b.find_patterns(g, None) == []
    # the lab's default preset: new devices start with it
    first = b.list_presets()[0].name
    assert b.default_preset().name == first
    b.set_default(saved[1].name)
    assert b.default_name() == saved[1].name and b.default_preset().name == saved[1].name
    # a device's own bond pads, in its folder; the flow uses them over its preset
    dev = tmp_path / "dev"
    own = b.save_for_device(dev, g, layers, pats[0]["site"], pats[0]["region"], name="mine")
    assert own.json_path.parent == dev / "bondpads" and (dev / "bondpads" / "two.gds").is_file()
    flow = ef.Flow(bondpads=first)
    flow.bondpads_file = str(own.json_path)
    got = ef.bondpads_for(ef.Flow.from_json(flow.to_json()))
    assert got.name == "mine" and got.site == (-3500.0, 0.0) and len(got.pad_tips()) == 8


def test_stage2_panel_upload_for_this_device_and_set_default(cfg, tmp_path):
    from ustack.app import make_app
    from ustack.ui.main_window import MainWindow
    from ustack.ui.style import setup_application
    from ustack import bondpads as b, templates
    app = make_app()
    setup_application(app)
    w = MainWindow(cfg)
    w.adopt_spec(templates.new_device_from(templates.load_template("xu_tmd"), "bp test"), "new")
    p = w.ebl_flow
    p.build()
    assert p.flow.bondpads == b.default_preset().name                    # a new device starts with the default preset
    g = _two_pattern_gds(tmp_path / "two.gds")
    bp = p.save_bondpad_preset(str(g), {"layers": {"landing": (1, 0), "markers": (3, 0), "pads": (4, 0)}, "pattern": 1,
                                        "name": "Two", "preset": True})
    assert bp is not None and p.flow.bondpads_file == str(bp.json_path)
    assert bp.json_path.parent == w.device_dir() / "bondpads" and p.bondpads().site == (3500.0, 0.0)
    assert any(x.name.startswith("Two · pattern 2") for x in b.list_presets())     # also saved as a lab preset
    assert p.bp_combo.currentData() == "__device__"
    # back to a preset, then make it the default
    k = next(i for i in range(p.bp_combo.count()) if str(p.bp_combo.itemData(i)).startswith("Two · pattern 2"))
    p.bp_combo.setCurrentIndex(k)
    p._choose_bondpads()
    assert p.flow.bondpads_file is None and p.flow.bondpads.startswith("Two · pattern 2")
    p.set_default_bondpads()
    assert b.default_name() == p.flow.bondpads
    assert any("· default" in p.bp_combo.itemText(i) for i in range(p.bp_combo.count()))
    w.dirty = False
    w.close()


def test_search_boxes_on_the_long_lists(cfg):
    from ustack.app import make_app
    from ustack.ui.dialogs import PresetsDialog, RulesDialog
    from ustack.ui.main_window import MainWindow
    from ustack.ui.style import setup_application
    app = make_app()
    setup_application(app)
    w = MainWindow(cfg)
    lib = w.library
    n = lib.tpl.topLevelItemCount()
    lib.tpl_search.setText("mak")
    shown = [lib.tpl.topLevelItem(i) for i in range(n) if not lib.tpl.topLevelItem(i).isHidden()]
    assert 0 < len(shown) < n and all("mak" in it.text(0).lower() or "mak" in it.toolTip(0).lower() for it in shown)
    lib.refresh()                                                        # refilled: the filter still applies
    assert sum(not lib.tpl.topLevelItem(i).isHidden() for i in range(n)) == len(shown)
    lib.tpl_search.setText("")
    assert all(not lib.tpl.topLevelItem(i).isHidden() for i in range(n))
    d = PresetsDialog(cfg, w)
    d.search.setText("finger")
    rows = [r for r in range(d.table.rowCount()) if not d.table.isRowHidden(r)]
    assert 0 < len(rows) < d.table.rowCount()
    d.close()
    r = RulesDialog(cfg, w)
    r.search.setText("electrode")
    vis = [i for i in range(r.rules_table.rowCount()) if not r.rules_table.isRowHidden(i)]
    assert 0 < len(vis) < r.rules_table.rowCount()
    r.tabs.setCurrentIndex(1)                                            # the GDS layers tab: the box filters it now
    assert r.search.view is r.layers_table and all(not r.rules_table.isRowHidden(i) for i in range(r.rules_table.rowCount()))
    r.close()
    w.dirty = False
    w.close()


def test_lab_copy_replaces_the_builtin_and_download_writes_one_pattern(cfg, tmp_path):
    import json, shutil
    from ustack import bondpads as b
    from ustack.gds_io import read_polygons
    built = b.list_presets()[0]
    assert built.builtin
    # a lab copy in library/bondpads with the built-in's name takes its place in the list (user, 2026-11-22)
    folder = b.user_dir() / "copy"
    folder.mkdir()
    shutil.copy2(built.gds, folder / built.gds.name)
    (folder / "bondpads.json").write_text(json.dumps(built.to_json()), encoding="utf-8")
    names = [p.name for p in b.list_presets()]
    assert names.count(built.name) == 1 and not b.load_preset(built.name).builtin
    # download: only the chosen pattern of a multi-pattern file, on its own layers
    g = _two_pattern_gds(tmp_path / "two.gds")
    layers = {"landing": (1, 0), "markers": (3, 0), "pads": (4, 0)}
    pat = b.save_patterns("Two", g, layers, b.find_patterns(g, (1, 0)))[0]
    out = b.export_gds(pat, tmp_path / "out" / "pattern1.gds")
    polys = read_polygons(out)
    assert len(polys[(4, 0)]) == 8 and all(x < 0 for poly in polys[(4, 0)] for x, _y in poly)


def test_bond_pad_card_buttons_and_download(cfg, tmp_path):
    from ustack.app import make_app
    from ustack.ui.main_window import MainWindow
    from ustack.ui.style import QtWidgets, setup_application
    from ustack.gds_io import read_polygons
    from ustack import templates
    app = make_app()
    setup_application(app)
    w = MainWindow(cfg)
    w.adopt_spec(templates.new_device_from(templates.load_template("xu_tmd"), "bp buttons"), "new")
    p = w.ebl_flow
    p.build()
    texts = [b.text() for b in p.findChildren(QtWidgets.QPushButton)]
    assert "Show on canvas" not in texts
    assert texts.index("Set as default") < texts.index("Upload bond pads…")
    out = p.download_bondpads(str(tmp_path / "chip.gds"))
    assert out is not None and read_polygons(out).get((4, 0))
    w.dirty = False
    w.close()
