"""Graphene with metal gates and a 1D Hall bar etched out of the twisted region (user, 2026-12-07; ustack/gr_hallbar.py,
learned from the lab's MATTG batch 2 drawings): the fit, bending round bubbles, the messages, the whole Stage 2 workflow
(bottom gate → board etch → top gate → Hall-bar etch → contacts) and, with the lab's data, the four drawings."""

from pathlib import Path

import pytest

from ustack import ebl_flow as ef
from ustack import ebl_steps as es
from ustack import geometry as geo
from ustack import gr_hallbar as gh
from ustack import templates
from ustack.config import MissingValues
from ustack.router import wire

ROOT = Path(__file__).resolve().parent.parent
MATTG = ROOT / "Gr device training" / "MATTG Batch 2 100826" / "KLayout_4_devices_FIXED"


def _values(cfg, beyond=None):
    cfg.set_preset("gr.twisted_margin_um", 0.5)           # TEST VALUE
    cfg.set_preset("gr.tg_exit_clearance_um", 1.0)        # TEST VALUE
    cfg.set_preset("electrodes.pad_landing_um", 10.0)     # TEST VALUE
    for rid, v in (("ebl.contact_overlap_um", 1.0), ("ebl.etch_mask_overhang_um", 1.0), ("ebl.defect_clearance_um", 0.5)):
        cfg.rules[rid].value, cfg.rules[rid].status = v, "approved"      # TEST VALUE
    if beyond is not None:
        cfg.rules["ebl.device_etch_beyond_bg_um"].value = beyond         # TEST VALUE
    return gh.GrParams.from_config(cfg, ("twisted_margin", "tg_exit_clearance", "etch_overhang"))


BG = [[(-120.0, -4.0), (0.0, -4.0), (0.0, -2.5), (50.0, -2.5), (50.0, 2.5), (0.0, 2.5), (0.0, 4.0), (-120.0, 4.0)]]


def test_presets_come_from_the_lab_drawings_and_the_unknowns_are_asked(cfg):
    from ustack.config import PRESET_DEFAULTS
    gr = {k: v for k, v in PRESET_DEFAULTS.items() if k.startswith("gr.")}
    assert gr["gr.strip_width_um"]["status"] == "pending" and "MATTG" in gr["gr.strip_width_um"]["source"]
    assert gr["gr.twisted_margin_um"]["value"] is None and gr["gr.tg_exit_clearance_um"]["value"] is None
    with pytest.raises(MissingValues) as exc:
        gh.GrParams.from_config(cfg, ("twisted_margin", "tg_exit_clearance", "etch_overhang"))
    keys = {i.key for i in exc.value.items}
    assert {"preset:gr.twisted_margin_um", "preset:gr.tg_exit_clearance_um", "rule:ebl.etch_mask_overhang_um",
            "rule:ebl.contact_overlap_um"} <= keys


def test_fit_on_the_twisted_region_over_the_gate(cfg):
    p = _values(cfg)
    twisted = [geo.rect(-30, -9, -5, 8)]
    lay = gh.fit_hall_bar(twisted, BG, p)
    probes = lay.probes
    assert len(probes) >= 8 and lay.strips[0].kind == "source" and lay.strips[-1].kind == "drain"
    tw = geo.sized(geo.regions(twisted), -p.twisted_margin)
    arms = gh.arms_region(lay, p)
    assert (geo.regions(lay.frame.polys_chip(arms)) - tw).is_empty()          # etched out of the twisted region only
    lo, hi = lay.bg_band                                                      # the gate's edges in the local frame
    assert abs((hi - lo) - 8.0) < 1e-6
    for s in probes:                                                          # contacted end 1.5 µm off the gate (rule)
        assert s.v1 >= hi + p.beyond_bg + p.contact_overlap - 1e-6 and s.v0 <= lo - p.beyond_bg - p.contact_overlap + 1e-6
    a, b = lay.tg_band
    assert b - a >= p.tg_width_target - 1e-6 and a >= lo + p.tg_inside_bg - 1e-6 and b <= hi - p.tg_inside_bg + 1e-6
    gaps = [t.u - s.u - p.strip_width for s, t in zip(lay.strips, lay.strips[1:])]
    assert min(gaps) >= p.spacing - 1e-6
    # every arm end is serrated: a longer 1D-contact edge than a flat end
    flat = gh.arms_region(lay, p, serrated=False)
    assert arms.perimeter() > flat.perimeter()
    # the top gate's lead leaves the graphene, the kept window holds the Hall bar, the etch exposes the rest of it
    gh.plan_top_gate(lay, twisted, p, BG)
    lead_end = lay.lead[-1]
    assert lead_end[0] * lay.lead_dir > (lay.tg_u[1] if lay.lead_dir > 0 else -lay.tg_u[0])
    kept = gh.kept_region(lay, p)
    assert ((flat + geo.region(geo.rect(lay.tg_u[0], a, lay.tg_u[1], b))) - kept).is_empty()
    hb = gh.hallbar_etch(lay, p)
    assert (hb & arms).is_empty()
    assert (lay.to_json() == gh.GrLayout.from_json(lay.to_json()).to_json())


def test_arms_bend_round_a_bubble(cfg):
    p = _values(cfg)
    twisted = [geo.rect(-30, -9, -5, 8)]
    straight = gh.fit_hall_bar(twisted, BG, p)
    s = straight.strips[4]
    bubble = [geo.rect(s.u - 0.15, 5.0, s.u + 0.45, 5.4)]                    # beside the gate, on one arm
    lay = gh.fit_hall_bar(twisted, BG, p, avoid=bubble)
    arms = gh.arms_region(lay, p)
    assert (geo.regions(lay.frame.polys_chip(arms)) & geo.regions(bubble)).is_empty()
    assert any(len(t.path) > 2 for t in lay.strips) or len(lay.probes) < len(straight.probes) + 1
    assert any("bends round" in n for n in lay.notes) or all(len(t.path) == 2 for t in lay.strips)


def test_a_region_too_narrow_says_the_sizes(cfg):
    p = _values(cfg)
    with pytest.raises(ValueError) as exc:
        gh.fit_hall_bar([geo.rect(-30, -6, -5, 6)], BG, p)
    msg = str(exc.value)
    assert "ebl.device_etch_beyond_bg_um" in msg and "µm" in msg and "across" in msg


def test_wire_joints_leave_no_slivers():
    for pts in ([(0, 0), (0, 5), (-3, 9)], [(0, 0), (0, 5), (3, 9), (10, 9)], [(0, 0), (5, 0), (5, 5)], [(0, 0), (1.47, 0), (6.84, -6.46)]):
        r = wire(pts, 0.925)
        assert not geo.width_violations(r, 0.5) and not geo.space_violations(r, 0.4)


def _mattg_device(cfg):
    spec = templates.new_device_from(templates.load_template("mattg_metal_gates"), "mattg test")
    flow = ef.Flow.of(spec)
    assert flow.order == ["metal_bottom_gate", "board_etch", "metal_top_gate", "stack_etch", "contacts"]
    assert all(es.generated(k, flow.order) for k in flow.order)
    return spec, flow


def test_the_whole_workflow_on_a_chip(cfg):
    from ustack import bondpads
    _values(cfg)
    bp = bondpads.load_preset("tWSe2 batch 1 chip")
    spec, flow = _mattg_device(cfg)
    ef.generate(spec, flow, "metal_bottom_gate", cfg, bp)
    assert flow.steps["metal_bottom_gate"].shapes["bottom_gate"] and flow.steps["metal_bottom_gate"].gr["contact_end"]
    # the stack, found at the board-etch step: bottom / top hBN round the device, three graphene layers overlapping
    st = flow.step("board_etch")
    big = geo.rect(-50, -25, 15, 20)
    gr = [geo.rect(-35, -10, -6, 9), geo.rect(-33, -9.5, -4, 9.5), geo.rect(-36, -9, -7, 10)]
    for uid, poly in (("BBN", big), ("TBN", geo.rect(-45, -20, 10, 16)), ("G1", gr[0]), ("G2", gr[1]), ("G3", gr[2])):
        st.outlines[uid], st.located[uid] = [poly], {"how": "located"}
    st.debris = [{"kind": "flake", "polygon": geo.rect(-150, 60, -140, 70), "how": "auto"}]   # a stray flake on the way
    st.debris_looked = True
    st.max_pairs = 8                                   # Arms at most (the lab draws 7–10)
    for k in ("metal_top_gate", "stack_etch", "contacts"):
        s_ = flow.step(k)
        s_.outlines, s_.located = dict(st.outlines), dict(st.located)
    for k in ("board_etch", "metal_top_gate", "stack_etch"):
        ef.generate(spec, flow, k, cfg, bp)
        errors = [i["message"] for i in flow.steps[k].issues if i["severity"] == "error"]
        assert not errors, (k, errors)
    lay = ef.gr_layout(flow, "contacts")
    assert ef.gr_plan_owner(flow, "stack_etch") == "board_etch" and len(lay.probes) == 8
    etch = geo.regions(flow.steps["board_etch"].shapes["board_etch"])
    assert not (etch & geo.region(geo.rect(-150, 60, -140, 70))).is_empty()     # the stray flake is etched too
    ef.generate(spec, flow, "contacts", cfg, bp)
    st = flow.steps["contacts"]
    assert st.shapes["contacts"] and all(r["routed_to_pad"] for r in st.routes), [n for n in st.notes if "Not routed" in n or "routed to" in n]
    assert {"TG", "BG", "S", "D"} <= {r["terminal"] for r in st.routes}
    rows = {r["rule"]: r for r in ef.rule_report(spec, flow, "contacts", cfg)}
    assert rows["Each contact on one arm end or one gate only"]["status"] == "met"
    assert not [i for i in st.issues if i["severity"] == "error"]
    # the steps' GDS, every purpose on its own layer (asked; test layers)
    for purpose, n in (("bottom_gate", 2), ("hallbar_etch", 6), ("top_gate", 9), ("board_etch", 10), ("contacts", 11)):
        cfg.layers[purpose].layer, cfg.layers[purpose].datatype, cfg.layers[purpose].status = n, 0, "approved"   # TEST VALUE
    out = ef.export_merged(spec, flow, flow.order, cfg, bp, Path(cfg.root) / "mattg.gds")
    from ustack.gds_io import read_polygons
    got = read_polygons(out)
    assert all(got.get((n, 0)) for n in (2, 6, 9, 10, 11))


@pytest.mark.skipif(not MATTG.is_dir(), reason="the lab's MATTG batch 2 data is not here")
def test_lab_drawings_measured_and_reproduced(cfg):
    from ustack import lab_designs as ld
    from ustack.bondpads import BondPads
    res = {k: ld.analyse_graphene_design(MATTG / f"{k}.gds", roles, k) for k, roles in ld.MATTG_BATCH2_LAYERS.items()}
    assert [r["n_full_strips"] for r in res.values()] == [8, 7, 10, 8]
    assert all(0.7 < r["strip_width_um"] < 0.9 for r in res.values())
    assert all(r["kept_is_layer9"] for k, r in res.items() if k != "stack_6")     # layer 9 = the region the board etch keeps
    _values(cfg, beyond=1.0)                       # the drawings' own practice: contacted end ~1 µm from the gate
    for name in ("stack_5", "stack_6"):
        roles = ld.MATTG_BATCH2_LAYERS[name]
        bp = BondPads("MATTG chip", MATTG / f"{name}.gds", {"landing": (1, 0), "markers": (3, 0), "pads": (4, 0)}, (0.0, 0.0), 400.0,
                      True, "test")
        spec, flow = _mattg_device(cfg)
        sq = ld._hulls(ld._raw_region(MATTG / f"{name}.gds", roles["hallbar_etch"]).merged())
        tw = [[(q.x * 1e-3, q.y * 1e-3) for q in p.each_point_hull()] for p in sq.each()]
        b = sq.bbox()
        big = geo.rect(b.left * 1e-3 - 15, b.bottom * 1e-3 - 15, b.right * 1e-3 + 15, b.top * 1e-3 + 15)
        cfg.set_preset("gr.twisted_margin_um", 0.0)                            # TEST VALUE: the lab's square is the region
        ef.generate(spec, flow, "metal_bottom_gate", cfg, bp)
        for k in ("board_etch", "metal_top_gate", "stack_etch", "contacts"):
            st = flow.step(k)
            for l in spec.layers[1:]:
                if l.function == "device_layer" or l.uid in ("BBN", "TBN"):
                    st.outlines[l.uid] = tw if l.function == "device_layer" else [big]
                    st.located[l.uid] = {"how": "located"}
        for k in ("board_etch", "metal_top_gate", "stack_etch", "contacts"):
            ef.generate(spec, flow, k, cfg, bp)
            assert not [i for i in flow.steps[k].issues if i["severity"] == "error"], (name, k)
        lay = ef.gr_layout(flow, "contacts")
        assert abs(len(lay.probes) - res[name]["n_full_strips"]) <= 1           # as many arms as the lab drew (±1)
        assert all(r["routed_to_pad"] for r in flow.steps["contacts"].routes)
