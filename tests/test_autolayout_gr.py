"""Flake layout › Auto design for graphene with metal gates (user, 2026-12-08; ustack/autolayout_gr.py): the twisted region
made as large as possible for any number of device layers (twist kept), the stack dropped on the bottom gate where the Hall
bar has the most arms, the hBN holding the window the board etch keeps, Apply and the plan in Flake layout / Stage 2, and —
with the lab's data — the lab's own layouts (MATTG2.pptx) matched or beaten."""

import math
from pathlib import Path

import pytest

from ustack import autolayout as al
from ustack import autolayout_gr as ag
from ustack import ebl_flow as ef
from ustack import geometry as geo
from ustack import gr_hallbar as gh
from ustack import templates
from ustack.config import MissingValues
from ustack.model import Layer

ROOT = Path(__file__).resolve().parent.parent
PPTX = ROOT / "Gr device training" / "2026-09-26" / "MATTG2.pptx"


def _values(cfg, shift=1.0):
    cfg.set_preset("gr.twisted_margin_um", 0.5)           # TEST VALUE
    cfg.set_preset("gr.tg_exit_clearance_um", 1.0)        # TEST VALUE
    for rid, v in (("ebl.contact_overlap_um", 1.0), ("stack.alignment_shift_um", shift)):
        cfg.rules[rid].value, cfg.rules[rid].status = v, "approved"      # TEST VALUE


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _device(n_graphene=3):
    spec = templates.new_device_from(templates.load_template("mattg_metal_gates"), "gr auto")
    devs = [l for l in spec.layers if l.function == "device_layer"]
    while len(devs) > n_graphene:                      # fewer graphene layers
        spec.layers.remove(devs.pop())
    while len(devs) < n_graphene:                      # more: copies of the top one
        extra = Layer.from_json(devs[-1].to_json())
        extra.uid, extra.name = f"G{len(devs) + 1}", f"Graphene {len(devs) + 1}"
        spec.layers.insert(spec.layers.index(devs[-1]) + 1, extra)
        devs.append(extra)
    # pieces of different shapes, far apart: the largest overlap is the 26 × 16 µm cross of the first two
    shapes = [_rect(0, 0, 40, 16), _rect(100, 50, 126, 90), _rect(-80, 60, -40, 100), _rect(60, -90, 100, -50)]
    for k, layer in enumerate(devs):
        layer.outline = shapes[k % len(shapes)]
    spec.layer("BBN").outline = _rect(200, 200, 260, 250)
    spec.layer("TBN").outline = _rect(-200, -200, -150, -140)
    return spec


def test_the_largest_overlap_for_any_number_of_layers():
    for n in (1, 2, 3, 4):
        polys = [[tuple(q) for q in p] for p in ([_rect(0, 0, 30, 10), _rect(50, 50, 60, 80), _rect(-40, 0, -20, 25),
                                                  _rect(0, 100, 25, 125)][:n])]
        got = ag.overlap_search(polys, [False] + [True] * (n - 1), 0.0)
        best = {1: 300.0, 2: 100.0, 3: 100.0, 4: 100.0}[n]       # the 10 µm widths cross: 10 × 10 µm
        assert got and got[0]["area"] >= best * 0.97, (n, got[0]["area"] if got else None)
        # shift only: every placed piece is its border moved
        for src, out, pose in zip(polys, got[0]["placed"], got[0]["poses"]):
            assert pose[0] == 0.0
            d = (out[0][0] - src[0][0], out[0][1] - src[0][1])
            assert all(math.isclose(a[0] - b[0], d[0], abs_tol=1e-6) and math.isclose(a[1] - b[1], d[1], abs_tol=1e-6)
                       for a, b in zip(out, src))
    # shrunk by the misalignment first: 10 × 10 µm crosses → (10 − 2)²
    got = ag.overlap_search([[tuple(q) for q in _rect(0, 0, 30, 10)], [tuple(q) for q in _rect(50, 50, 60, 80)]],
                            [False, True], 1.0)
    assert got[0]["area"] == pytest.approx(64.0, rel=0.06)


def test_graphene_stacks_go_to_their_own_auto_design(cfg):
    spec = _device()
    assert ag.applies(spec, cfg) and al._gr(spec, cfg)
    r = al.roles(spec, cfg)
    assert [l.uid for l in r.devices] == ["G1", "G2", "G3"] and {l.uid for l in r.insulators} == {"BBN", "TBN"}
    keys = {i.key for i in al.required_values(spec, cfg)}
    assert {"preset:gr.twisted_margin_um", "preset:gr.tg_exit_clearance_um"} <= keys
    with pytest.raises(MissingValues):
        al.auto_design(spec, cfg, ef.Flow.of(spec))
    xu = templates.new_device_from(templates.load_template("xu_tmd"), "xu")
    assert not ag.applies(xu, cfg)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_auto_design_on_a_graphene_stack(cfg, n):
    _values(cfg, shift=1.0)
    spec = _device(n)
    flow = ef.Flow.of(spec)
    cands = al.auto_design(spec, cfg, flow)
    assert cands
    c = cands[0]
    assert isinstance(c, ag.GrCandidate) and c.pairs >= 1 and not c.errors, c.notes
    devs = [l.uid for l in spec.layers if l.function == "device_layer"]
    best = 640.0 if n == 1 else 416.0          # one layer: the flake; else the 26 × 16 µm cross of the first two
    assert c.twisted_area >= best * 0.97, c.twisted_area
    for u in devs:                                                    # twist kept: shift only
        src = spec.layer(u).outline
        out = c.outlines[u]
        d = (out[0][0] - src[0][0], out[0][1] - src[0][1])
        assert all(math.isclose(a[0] - b[0], d[0], abs_tol=1e-6) for a, b in zip(out, src))
    # every hBN holds the window the board etch keeps, by the misalignment
    kept = geo.regions(c.metal["kept"]).merged()
    for u in ("BBN", "TBN"):
        assert (geo.sized(kept, 1.0) - geo.region(c.outlines[u])).is_empty(), u
    # the Hall bar lies in the twisted region (after misalignment) over the bottom gate
    tw = None
    for u in devs:
        g = geo.sized(geo.region(c.outlines[u]), -1.0)
        tw = g if tw is None else tw & g
    assert (geo.regions(c.metal["arms"]).merged() - tw).is_empty()
    assert not (geo.regions(c.metal["top_gate"]).merged() & geo.regions(c.metal["bottom_gate"]).merged()).is_empty()


def test_apply_keeps_the_plan_for_flake_layout_and_stage2(cfg):
    _values(cfg)
    spec = _device()
    flow = ef.Flow.of(spec)
    cands = al.auto_design(spec, cfg, flow)
    c = cands[0]
    moved = al.apply_candidate(spec, c, cands)
    assert set(moved) >= {"G2", "G3", "BBN", "TBN"}
    for u, poly in c.outlines.items():
        assert spec.layer(u).outline == [list(q) for q in poly] or \
            all(math.isclose(a[0], b[0], abs_tol=1e-6) for a, b in zip(spec.layer(u).outline, poly))
    plan = ef.auto_plan(spec)
    assert plan and plan["gr"]["chip_frame"]
    assert ef.auto_plan_polys(plan, "bottom_gate") and ef.auto_plan_polys(plan, "top_gate")
    pats = ef.layout_patterns(spec, flow)
    assert "BG" in pats and "TG" in pats                         # Flake layout › Show metal parts, the Structure tab
    # Stage 2 sees where to drop the stack: the flakes not on the chip yet, through the planned frame
    frame = ef.auto_chip_frame(spec, flow)
    assert frame is not None
    flow.step("metal_bottom_gate")                               # the step as the Stage 2 panel has it
    ny = ef.not_yet_on_chip(spec, flow, "metal_bottom_gate")
    assert set(ny) >= {"G1", "G2", "G3", "BBN", "TBN"}
    bg = geo.regions([[tuple(q) for q in p] for p in gh.builtin_bottom_gate()["polygons"]]).merged()
    tw = geo.region(ny["G1"]) & geo.region(ny["G2"]) & geo.region(ny["G3"])
    assert not (tw & bg).is_empty()                              # the twisted region lands on the gate
    # the window lists the run again
    saved, applied = al.saved_candidates(spec)
    assert saved and isinstance(saved[0], ag.GrCandidate) and saved[applied].summary() == c.summary()


def test_a_flake_too_small_for_the_kept_window_is_said_with_sizes(cfg):
    _values(cfg)
    spec = _device()
    spec.layer("TBN").outline = _rect(0, 0, 6, 6)
    c = al.auto_design(spec, cfg, ef.Flow.of(spec))[0]
    msg = " ".join(c.errors)
    assert "Top hBN (6.0 × 6.0 µm) cannot lie under the top gate and the start of its lead" in msg
    assert "stack.alignment_shift_um" in msg and "gr.tg_exit_clearance_um" in msg
    spec = _device()
    spec.layer("BBN").outline = _rect(0, 0, 6, 6)
    c = al.auto_design(spec, cfg, ef.Flow.of(spec))[0]
    msg = " ".join(c.errors)
    assert "Bottom hBN (6.0 × 6.0 µm) cannot hold the window the board etch keeps" in msg and "stack.alignment_shift_um" in msg


def test_the_window_opens_on_a_graphene_stack(cfg):
    pytest.importorskip("PyQt6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from ustack.ui.style import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from ustack.ui.auto_design_window import AutoDesignDialog

    class _Win(QtWidgets.QWidget):
        pass
    win = _Win()
    win.config = cfg
    win.spec = _device()
    win.ebl_flow = None
    dlg = AutoDesignDialog(win)
    assert dlg.gr
    texts = [w.text() for w in dlg.findChildren(QtWidgets.QLabel)]
    assert any("Probe arms at most" in t for t in texts)
    _values(cfg)
    cands = al.auto_design(win.spec, cfg, ef.Flow.of(win.spec))
    dlg._list_candidates(cands)
    dlg.preview()
    assert "board etch" in dlg.detail.text()
    dlg.close()
    app.processEvents()


@pytest.mark.skipif(not PPTX.is_file() or not (ROOT / "Gr device training" / "Layer OM Image").is_dir(),
                    reason="the lab's MATTG2.pptx / Layer OM Image are not here")
def test_the_lab_layouts_are_matched_or_beaten(cfg):
    """The lab's layouts rebuilt from its labelled photos (each piece's monolayer border where the lab drew it, the hBN by
    label): from a scrambled start the auto design's Hall bar has at least the lab's probe arms (and, at equal arms, at least
    its twisted region after misalignment)."""
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import learn_graphene_layouts as lgl
    _values(cfg, shift=2.0)
    slides = lgl.lab_slides()
    assert sorted(slides) == [4, 5, 6]
    for stack, slide in slides.items():
        ident = lgl.identify(stack, slide)
        hbn = lgl._hbn(stack, slide)
        assert len(ident["pieces"]) == 3 and set(hbn) == {"top hBN", "bottom hBN"}
        lab = lgl._device(ident, hbn, f"lab {stack}", False)
        rob = None
        for r in lgl._usable(lab):
            g = geo.sized(r, -2.0)
            rob = g if rob is None else rob & g
        spec = lgl._device(ident, hbn, f"stack {stack}", True)
        c = al.auto_design(spec, cfg, ef.Flow.of(spec), longer=False)[0]     # at the lab's margin, as the lab's layout
        # the longest Hall bar first (user, 2026-12-10): at least the lab's probe arms; at equal arms, at least its area
        lab_arms = al.auto_design(lab, cfg, ef.Flow.of(lab), movable=set(), level_gate=False,
                                  longer=False)[0].pairs
        assert c.pairs >= lab_arms, (stack, c.pairs, lab_arms)
        assert c.pairs > lab_arms or c.robust_area >= geo.area(rob) * 0.99, (stack, c.robust_area, geo.area(rob))
        assert c.pairs >= 3 and not c.errors, (stack, c.errors)


def test_the_top_hbn_covers_the_top_gate_and_its_exit_not_all_the_graphene(cfg):
    """User, 2026-12-09: the top hBN need not encapsulate the graphene (etched away round the Hall bar anyway) — it covers as
    much as it can, lies under the whole top gate and under its lead until the lead is out of the graphene; the two metal
    gates are parallel strips, one over the other."""
    _values(cfg)
    spec = _device(1)
    spec.layer("G1").outline = _rect(0, 0, 60, 40)                 # one big graphene piece (twisted region = it)
    spec.layer("BBN").outline = _rect(200, 200, 290, 270)
    spec.layer("TBN").outline = _rect(-200, -200, -120, -184)      # 80 × 16 µm: half the graphene's area
    c = al.auto_design(spec, cfg, ef.Flow.of(spec))[0]
    assert isinstance(c, ag.GrCandidate) and not c.errors, c.errors
    lay = gh.GrLayout.from_json(c.layout)
    gp = gh.GrParams.from_config(cfg)
    m, t = c.frame()
    to_layout = lambda reg: [ef.to_layout((m, t), q) for q in lay.frame.polys_chip(reg)]     # noqa: E731
    tbn = geo.region(c.outlines["TBN"])
    cover = geo.regions(to_layout(gh.tg_cover_region(lay, gp))).merged()
    assert (cover - tbn).is_empty()                                 # under the whole gate and the lead's exit …
    kept = geo.regions(to_layout(gh.kept_region(lay, gp))).merged()
    assert not (kept - tbn).is_empty()                              # … though not over the whole kept window
    g = geo.region(c.outlines["G1"])
    lead_end = geo.regions(to_layout(gh.lead_strip(lay, gp))).merged()
    assert not (lead_end - g).is_empty()                            # the lead's strip reaches past the graphene, on the hBN
    assert geo.area(g & tbn) / geo.area(g) < 0.5
    assert any("covers" in n and "Top hBN" in n for n in c.notes)
    assert ag._parallel_gates(lay, gp, ag._bottom_gate(None)[0]) is None


def _rot_deg(c):
    m, _t = c.frame()
    return math.degrees(math.atan2(m[1, 0], m[0, 0]))


def test_lead_leaves_the_gate_steeply_then_turns_away_from_it(cfg):
    """User, 2026-12-09: the top-gate lead never runs along the bottom gate — steep off it, then turning away (the lab's
    MATTG drawings: gr.tg_lead_exit_deg, gr.tg_lead_diverge_deg)."""
    _values(cfg)
    c = al.auto_design(_device(), cfg, ef.Flow.of(_device()))[0]
    lay = gh.GrLayout.from_json(c.layout)
    gp = gh.GrParams.from_config(cfg)
    start, p1, p2, end = lay.lead
    steep = math.degrees(math.atan2(abs(p2[1] - p1[1]), abs(p2[0] - p1[0])))
    run = math.degrees(math.atan2(abs(end[1] - p2[1]), abs(end[0] - p2[0])))
    assert steep == pytest.approx(gp.tg_lead_exit_deg, abs=0.01) and run == pytest.approx(gp.tg_lead_diverge_deg, abs=0.01)
    assert abs(end[1]) > abs(p2[1])                                   # farther from the gate's middle line as it goes
    bg = lay.frame.reg_local(ag._bottom_gate(None)[0])
    tail = gh._flat_wire([p2, end], gp.tg_lead_width + 2 * gp.kept_around_lead)
    assert (tail & geo.sized(bg, gp.spacing)).is_empty()              # the run and its kept strip clear of the gate
    t = gh.tg_terminal(lay, gp)                                       # the electrode lands along the run
    d = (end[0] - p2[0], end[1] - p2[1])
    a = math.radians(lay.frame.angle)
    dc = (math.cos(a) * d[0] - math.sin(a) * d[1], math.sin(a) * d[0] + math.cos(a) * d[1])
    assert t["direction"][0] * dc[1] - t["direction"][1] * dc[0] == pytest.approx(0, abs=1e-6)


def test_the_gate_is_horizontal_and_the_graphene_never_on_it(cfg):
    """User, 2026-12-09: the bottom gate horizontal in Flake layout (the layout turned as a whole; with a flake fixed only the
    drops that keep it so); the bottom hBN under every graphene layer wherever it lies over the gate."""
    _values(cfg)
    spec = _device()
    c = al.auto_design(spec, cfg, ef.Flow.of(spec))[0]
    assert not c.errors, c.errors
    assert abs(math.remainder(_rot_deg(c), 360.0)) < 1e-6
    bgl = c.metal["bottom_gate"][0]
    assert gh.gate_axis([bgl]) == pytest.approx(0.0, abs=1e-6)
    # the twist kept: the layers' turns differ as before
    g = geo.regions([c.outlines[u] for u in ("G1", "G2", "G3")]).merged()
    on = (g & geo.regions(c.metal["bottom_gate"]).merged()) - geo.region(c.outlines["BBN"])
    assert on.is_empty()
    lay = gh.GrLayout.from_json(c.layout)          # the chip frame and the layout agree: the top gate maps onto the metal kept
    m, t = c.frame()
    tg = [ef.to_layout((m, t), q) for q in lay.frame.polys_chip(gh.top_gate_region(lay, gh.GrParams.from_config(cfg)))]
    assert geo.area(geo.regions(tg).merged() ^ geo.regions(c.metal["top_gate"]).merged()) < 0.05
    # a flake fixed by hand: only drops that leave the gate horizontal
    c2 = al.auto_design(spec, cfg, ef.Flow.of(spec), movable={"G2", "G3", "BBN", "TBN"})[0]
    assert abs(math.remainder(_rot_deg(c2), 180.0)) < 1e-6
    assert c2.outlines["G1"] == [tuple(map(float, q)) for q in spec.layer("G1").outline]


def test_a_bottom_hbn_leaving_graphene_on_the_gate_is_said(cfg):
    _values(cfg)
    spec = _device(1)
    spec.layer("G1").outline = _rect(0, 0, 160, 40)                 # a long graphene piece: lies along the gate far out
    spec.layer("BBN").outline = _rect(200, 200, 260, 250)           # holds the kept window, not the graphene on the gate
    spec.layer("TBN").outline = _rect(-300, -300, -100, -240)
    c = al.auto_design(spec, cfg, ef.Flow.of(spec), pairs=3)[0]          # a short Hall bar: the window fits the hBN
    msg = " ".join(c.errors)
    assert "would touch the bottom gate" in msg and "stack.alignment_shift_um" in msg, c.errors


def test_the_longest_hall_bar_placement():
    """User, 2026-12-10: the Hall bar as long as possible — each layer's longest strip as high as the Hall bar must be across
    the gate, the layers shifted so the strips coincide."""
    polys = [[tuple(q) for q in _rect(0, 0, 40, 16)], [tuple(q) for q in _rect(100, 50, 126, 90)]]
    got = ag.hallbar_search(polys, [False, True], 0.0, 10.0, range(0, 180, 5))
    assert got and got[0]["strip"] == pytest.approx(26.0, abs=0.5) and got[0]["angle"] % 180 in (0.0, 175.0, 5.0)
    over = ag._overlap_sets(got[0]["usable"])
    assert ag._longest_strip(over, got[0]["angle"], 10.0)[0] >= 25.5
    assert geo.area(geo.sized(geo.region(geo.rect(0, 0, 1, 1)), 0.0)) == pytest.approx(1.0)   # no margin: a copy (crashed)


def test_longer_hall_bars_replace_the_shorter_ones(cfg):
    """User, 2026-12-10: the longest Hall bar only — where a smaller margin holds more arms, those layouts (labelled, one per
    margin, each longer than the last) are returned instead of the shorter ones at the lab's margin; progress <= 100 %."""
    _values(cfg, shift=2.5)
    spec = _device(2)
    seen = []
    lab = al.auto_design(spec, cfg, ef.Flow.of(spec), longer=False)
    cands = al.auto_design(spec, cfg, ef.Flow.of(spec), progress=lambda t, f: seen.append(f))
    assert lab and all(c.shift_used == 2.5 for c in lab)
    assert cands and all(c.shift_used < 2.5 for c in cands)
    assert all(c.pairs > max(x.pairs for x in lab) for c in cands)
    assert [c.pairs for c in cands] == sorted(c.pairs for c in cands) and len({c.pairs for c in cands}) == len(cands)
    for c in cands:
        assert c.notes[0].startswith("Longer Hall bar with less margin") and "stack.alignment_shift_um" in c.notes[0]
        assert "misalignment margin" in c.summary() and "top gate" in c.summary() and "µm long" in c.summary()
        assert ag.GrCandidate.from_json(c.to_json()).full_shift == 2.5
    assert seen and all(0.0 <= f <= 1.0 for f in seen) and seen == sorted(seen) and seen[-1] == 1.0


def test_etch_borders_and_the_stack_after_etch(cfg):
    """User, 2026-12-10: for stacks with an etch, Flake layout shows the etch borders and the Structure tab the stack before
    or after etch. From the auto design's plan: the board etch keeps only the kept window, the Hall-bar etch leaves the arms
    (and the channel under the metal top gate); metal is not etched."""
    _values(cfg)
    spec = _device()
    flow = ef.Flow.of(spec)
    cands = al.auto_design(spec, cfg, flow, longer=False)
    c = cands[0]
    assert c.metal.get("hallbar_etch")
    al.apply_candidate(spec, c, cands)
    etches = ef.etch_patterns(spec, flow, config=cfg)
    assert [e["step"] for e in etches] == ["board_etch", "stack_etch"] and all(e["source"] == "plan" for e in etches)
    before, _t = ef.structure_footprints(spec, flow, config=cfg)
    after, text = ef.structure_footprints(spec, flow, etched=True, config=cfg)
    assert "after Board etch (planned), Hall-bar etch (planned)" in text
    area = lambda polys: geo.area(geo.regions(polys).merged()) if polys else 0.0        # noqa: E731
    kept = geo.area(geo.regions(c.metal["kept"]).merged())
    for u in ("G1", "G2", "G3", "BBN", "TBN"):
        assert area(after[u]) < area(before[u]) and area(after[u]) <= kept + 1.0, u
    assert area(after["BG"]) == pytest.approx(area(before["BG"]))          # metal is not etched
    # the graphene left ⊂ the kept window minus the Hall-bar etch, but under the top gate (the arms, the channel, the strip
    # under the lead) — centred frame: compare areas
    left = geo.regions(c.metal["kept"]).merged() - (geo.regions(c.metal["hallbar_etch"]).merged()
                                                     - geo.regions(c.metal["top_gate"]).merged())
    assert area(after["G1"]) <= geo.area(left) + 1.0
    assert area(after["G1"]) < kept - 1.0
    # a Stage 2 etch pattern replaces the plan
    fr = ef._pattern_frame(spec, flow, ef.layout_view(spec, flow))
    m, t = fr
    sq = [tuple(map(float, m @ q + t)) for q in ((0, 0), (5, 0), (5, 5), (0, 5))]
    flow.step("board_etch").shapes["board_etch"] = [sq]
    e0 = ef.etch_patterns(spec, flow, config=cfg)[0]
    assert e0["source"] == "stage2" and geo.area(geo.region(e0["mask"][0])) == pytest.approx(25.0, abs=0.01)


def test_flake_layout_and_structure_offer_the_etch(cfg):
    from ustack.ui.style import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from ustack.ui.main_window import MainWindow
    _values(cfg)
    win = MainWindow(cfg)
    spec = _device()
    win.adopt_spec(spec, "new")
    cands = al.auto_design(win.spec, cfg, win.ebl_flow.flow, longer=False)
    al.apply_candidate(win.spec, cands[0], cands)
    win.refresh_layout_canvas()
    win.refresh_structure()
    assert not win.layout_etch.isHidden() and not win.etch_mode.isHidden()
    n_on = len(win.layout_canvas.overlays)
    win.layout_etch.setChecked(False)
    assert len(win.layout_canvas.overlays) < n_on
    win.etch_mode.setCurrentIndex(win.etch_mode.findData("after"))
    win.refresh_structure()
    assert "after Board etch" in win.title_label.toolTip()
    win.dirty = False
    app.processEvents()


def test_shapes_with_holes_are_drawn_without_cut_lines():
    """User, 2026-12-10: stray lines across the arms' tips and out of the top-gate lead — an etch mask with holes is stored
    with cut lines joining each hole to the outline (KLayout's resolved holes); the canvases draw its rings instead."""
    pytest.importorskip("PyQt6")
    from ustack.ui.canvas import cut_rings
    reg = geo.region(geo.rect(0, 0, 20, 10))
    for h in ((2, 2, 4, 8), (6, 2, 8, 8), (10, 2, 12, 8)):
        reg = reg - geo.region(geo.rect(*h))
    poly = geo.to_polys(reg)[0]
    rings = cut_rings(poly)
    assert rings and len(rings) == 4                                   # the outline and the three holes, no cut
    assert geo.area(geo.region(rings[0])) - sum(geo.area(geo.region(r)) for r in rings[1:]) == pytest.approx(geo.area(reg))
    assert cut_rings([(0, 0), (1, 0), (1, 1), (0, 1)]) is None         # a plain outline is left alone


def test_structure_bar_holds_etch_separation_slider_and_export(cfg):
    """User, 2026-12-10: no device name, no "Show all layers"; left to right Before / After Etch, Separate Layers / Parts,
    the slider, Export."""
    from ustack.ui.style import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from ustack.ui.main_window import MainWindow
    win = MainWindow(cfg)
    win.adopt_spec(_device(), "new")
    win.refresh_structure()
    bar = win.etch_mode.parentWidget().layout().itemAt(0).layout()
    shown = [bar.itemAt(i).widget() for i in range(bar.count()) if bar.itemAt(i).widget() is not None]
    assert shown[:3] == [win.etch_mode, win.separate_mode, win.explode]
    assert shown[3].text().startswith("Export")
    assert len(shown) == 4 and win.title_label.isHidden()
    assert not any(b.text() == "Show all layers" for b in win.findChildren(QtWidgets.QPushButton))
    win.dirty = False
    app.processEvents()
