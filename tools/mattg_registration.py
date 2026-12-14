"""Alignment of the lab's MATTG batch 2 stage images to their chips (``Gr device training/``, read only).

For each stack (1, 4, 5, 6) and stage — stack dropped on the bottom gate (2026-09-28), after the board etch (2026-10-06),
after the top gate (2026-10-12), finished — Hall-bar etch and contacts (2026-10-19; the images show the electrodes) — every magnification is placed with
``registration.align_images`` on the stack's GDS (markers 3/0, bond pads 4/0, the pre-patterned bottom gate 2/0; from the
board etch on, the etched window is not metal and is left out). Ground truth where the lab has one: the KLayout sessions
place the 2026-09-28 20x / 100x images (and one 2026-10-06 100x image of stacks 5 and 6); the error is measured at the
device. The other stages: the score, and an overlay (docs/training/mattg_reg_*.jpg) of the lab's patterns of that stage on
the aligned 100x image, to judge by eye.

    python tools/mattg_registration.py
"""

from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ustack import registration as reg  # noqa: E402
from ustack.config import LabConfig  # noqa: E402
from ustack.gds_io import read_polygons  # noqa: E402
from ustack.lab_designs import MATTG_BATCH2_LAYERS, load_session  # noqa: E402

DATA = ROOT / "Gr device training"
SESS = DATA / "MATTG Batch 2 100826" / "KLayout_4_devices_FIXED"
OUT_MD = ROOT / "docs" / "mattg_registration.md"
OUT_IMG = ROOT / "docs" / "training"
#: The images of each stage, by stack (file-name patterns; on 2026-09-28 the lab's "Stack4 … Left_0_Bottom_0" files are
#: stack 6 — the KLayout session of stack 6 uses them, checked by checksum).
STAGES = {
    "1 dropped on the bottom gate (2026-09-28)": {
        1: "2026-09-28/MATTG device_Stack1_Alternating_1.22_-2.44_Washed_Left_1_Bottom_1_{m}_BF.jpg",
        4: "2026-09-28/MATTG device_Stack4_Alternating_1.22_-2.44_Washed_Left_0_Bottom_1_{m}_BF.jpg",
        5: "2026-09-28/MATTG device_Stack5_Alternating_1.22_-2.44_Washed_Left_0_Bottom_1_{m}_BF.jpg",
        6: "2026-09-28/MATTG device_Stack4_Alternating_1.22_-2.44_Washed_Left_0_Bottom_0_{m}_BF.jpg"},
    "2 after the board etch (2026-10-06)": {
        1: "2026-10-06/MATTG_device_Stack1_after_BE_{m}_BF.jpg", 4: "2026-10-06/MATTG_device_Stack4_after_BE_{m}_BF.jpg",
        5: "2026-10-06/MATTG_device_Stack5_after_BE_{m}_BF.jpg", 6: "2026-10-06/MATTG_device_Stack6_after_BE_{m}_BF.jpg"},
    "3 after the top gate (2026-10-12)": {
        k: f"2026-10-12/MATTG_device_Stack{k}_TG_EBL_{{m}}_BF.jpg" for k in (1, 4, 5, 6)},
    "4 finished: Hall-bar etch and contacts (2026-10-19)": {
        k: f"2026-10-19/MATTG_device_1.22-2.44_AL_Batch2_Stack_{k}_{{m}}_BF.jpg" for k in (1, 4, 6)},
}
MAGS = ("5x", "10x", "20x", "50x", "100x")
LAYERS = [(3, 0), (4, 0), (2, 0)]          # markers, bond pads, the pre-patterned bottom gate (metal from the start)


def session_truth(stack: int) -> dict[str, tuple]:
    """file name → (SessionImage) of the lab's own placements in the stack's session."""
    views = load_session(SESS / f"stack_{stack}.lys")
    return {im.path.name: im for v in views for im in v.images if im.exists}


def device_centre(stack: int) -> tuple[float, float]:
    roles = MATTG_BATCH2_LAYERS[f"stack_{stack}"]
    polys = read_polygons(SESS / f"stack_{stack}.gds").get(roles["hallbar_etch"], [])
    xs = [x for p in polys for x, _y in p]
    ys = [y for p in polys for _x, y in p]
    return ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2) if xs else (0.0, 0.0)


def main() -> None:
    cfg = LabConfig(ROOT / "config")
    md = ["# MATTG batch 2: stage images aligned to the chip", "",
          "Written by `tools/mattg_registration.py`. Every magnification of a stage is placed with `registration.align_images` "
          "on the stack's GDS (markers 3/0, bond pads 4/0, the pre-patterned bottom gate 2/0; scale from the 100x field of "
          f"view, {cfg.preset('microscope.fov_100x_width_um')} µm). Error = distance at the device between UStack's placement "
          "and the lab's own (KLayout session) where it has one.", "",
          "| stage | stack | images placed | 100x placed by | 100x score | error at the device vs the lab (µm) | time |",
          "|---|---|---|---|---|---|---|"]
    truths = {k: session_truth(k) for k in (1, 4, 5, 6)}
    import hashlib
    def h(p):
        return hashlib.md5(p.read_bytes()).hexdigest()
    sess_by_hash = {h(im.path): im for k in truths for im in truths[k].values()}
    OUT_IMG.mkdir(parents=True, exist_ok=True)
    for stage, files in STAGES.items():
        for stack, pattern in files.items():
            gds = read_polygons(SESS / f"stack_{stack}.gds")
            ims = {}
            for m in MAGS:
                p = DATA / pattern.format(m=m)
                if p.is_file():
                    img = cv2.imread(str(p))
                    fov = cfg.field_of_view_um(m)
                    ims[m] = (img, fov[0] / img.shape[1])
            if not ims:
                continue
            t0 = time.time()
            centre = device_centre(stack)
            try:
                res = reg.align_images(ims, gds, LAYERS, site=(0.0, 0.0), search_radius_um=1500.0)
            except ValueError as exc:
                md.append(f"| {stage} | {stack} | none | — | — | {exc} | {time.time() - t0:.0f} s |")
                continue
            placed = [k for k in MAGS if k in res]
            errs = []
            for k in placed:
                p = DATA / pattern.format(m=k)
                truth = sess_by_hash.get(h(p))
                if truth is None:
                    continue
                img = ims[k][0]
                H, W = img.shape[:2]
                cu, cv_ = truth.chip_to_px([centre[0]], [centre[1]], W, H)
                ux, uy = res[k].apply([[float(cu[0]), float(cv_[0])]])[0]
                errs.append(f"{k} {math.hypot(ux - centre[0], uy - centre[1]):.2f}")
            best = "100x" if "100x" in res else (placed[-1] if placed else None)
            log = res.log.get(best, {}) if best else {}
            score = log.get("gds_score") or log.get("score")
            md.append(f"| {stage} | {stack} | {', '.join(placed)} | {log.get('method', '—')} | "
                      + (f"{score:.2f}" if isinstance(score, (int, float)) else "—")
                      + f" | {', '.join(errs) or 'no lab placement'} | {time.time() - t0:.0f} s |")
            # overlay: the lab's patterns on the finest placed image, near the device
            if best:
                img = ims[best][0].copy()
                sim = res[best]
                inv = sim.inverse
                roles = MATTG_BATCH2_LAYERS[f"stack_{stack}"]
                for role, col in (("bottom_gate", (0, 140, 255)), ("board_etch", (0, 200, 0)), ("top_gate", (255, 160, 0)),
                                  ("hallbar_etch", (255, 0, 255)), ("electrodes", (0, 215, 255))):
                    for poly in gds.get(roles[role], []):
                        pts = np.array(inv(np.array(poly, float)), np.float64)
                        cv2.polylines(img, [np.round(pts).astype(np.int32)], True, col, max(1, img.shape[1] // 1500))
                cx, cy = inv(np.array([centre], float))[0]
                half = int(min(img.shape[:2]) * 0.45)
                x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
                crop = img[y0:y0 + 2 * half, x0:x0 + 2 * half]
                if crop.size:
                    crop = cv2.resize(crop, (900, int(900 * crop.shape[0] / max(crop.shape[1], 1))))
                    name = f"mattg_reg_stack{stack}_{re.sub(r'[^0-9a-z]+', '_', stage.split(' (')[0].lower())}.jpg"
                    cv2.imwrite(str(OUT_IMG / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
            print(md[-1], flush=True)
    md += ["", "Overlays (the lab's patterns of every step on the aligned finest image, by stage): "
           "`docs/training/mattg_reg_stack<k>_<stage>.jpg` — bottom gate orange, board etch green, top gate blue, Hall-bar "
           "etch magenta, electrodes yellow.", ""]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print("wrote", OUT_MD.relative_to(ROOT))


if __name__ == "__main__":
    main()
