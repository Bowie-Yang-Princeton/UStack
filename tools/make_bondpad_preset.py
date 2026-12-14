"""Write the built-in bond-pad presets from the lab's KLayout sessions (and their lab copies in library/bondpads).

* **tWSe2 batch 1 chip** — layers 1/0 (landing square, chip and write field), 3/0 (alignment markers) and 4/0 (bond pads
  and fan-out) of ``WSe2 device training/tWSe2-1_KLayout_session/Design/Stack 4.gds``, identical in Stack 1/3/4; layer
  meanings: the user's message of 2026-11-16.
* **MATTG batch 2 chip** (the graphene test devices; user, 2026-12-09) — the same layers of
  ``Gr device training/MATTG Batch 2 100826/KLayout_4_devices_FIXED/stack_1.gds``, identical in stacks 1/4/5/6
  (``lab_designs.MATTG_BATCH2_LAYERS``: 1 landing, 3 markers, 4 pads). The same pad frame as the tWSe2 chip but other
  markers (236 shapes against 201).

The shapes are copied unchanged into ``ustack/data/bondpads/<file>.gds`` (only those three layers: the devices' own
patterns are not part of a preset), and the same files into ``library/bondpads/<folder>/`` (``--no-lab`` skips that).

    python tools/make_bondpad_preset.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import klayout.db as kdb

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "ustack" / "data" / "bondpads"
KEEP = {(1, 0): "Landing", (3, 0): "Markers", (4, 0): "BondPads"}
PRESETS = [
    {"src": ROOT / "WSe2 device training" / "tWSe2-1_KLayout_session" / "Design" / "Stack 4.gds",
     "file": "tWSe2_batch1", "cell": "BondPads_tWSe2_batch1", "name": "tWSe2 batch 1 chip", "lab_dir": "tWSe2_batch1_chip",
     "source": "Layers 1/3/4 of tWSe2-1_KLayout_session/Design/Stack 4.gds (identical in Stack 1/3/4); layer meanings "
               "stated by the user on 2026-11-16.",
     "lab_note": " Lab copy in library/bondpads (user, 2026-11-22), the same file as the built-in."},
    {"src": ROOT / "Gr device training" / "MATTG Batch 2 100826" / "KLayout_4_devices_FIXED" / "stack_1.gds",
     "file": "mattg_batch2", "cell": "BondPads_MATTG_batch2", "name": "MATTG batch 2 chip", "lab_dir": "mattg_batch2_chip",
     "source": "Layers 1/3/4 of MATTG Batch 2 100826/KLayout_4_devices_FIXED/stack_1.gds (identical in stacks 1/4/5/6) — the "
               "graphene test devices' chip; layer meanings as the user gave them for these files (2026-12-07).",
     "lab_note": " Lab copy in library/bondpads (user, 2026-12-09), the same file as the built-in."},
]


def write(p: dict, lab: bool) -> bool:
    if not p["src"].is_file():
        print(f"missing {p['src']}")
        return False
    src = kdb.Layout()
    src.read(str(p["src"]))
    top = src.top_cell()
    out = kdb.Layout()
    out.dbu = src.dbu
    cell = out.create_cell(p["cell"])
    for li in src.layer_indexes():
        info = src.get_info(li)
        if (info.layer, info.datatype) not in KEEP:
            continue
        reg = kdb.Region(top.begin_shapes_rec(li))
        dst = out.layer(kdb.LayerInfo(info.layer, info.datatype, KEEP[(info.layer, info.datatype)]))
        cell.shapes(dst).insert(reg)
    OUT.mkdir(parents=True, exist_ok=True)
    gds = OUT / f"{p['file']}.gds"
    out.write(str(gds))
    meta = {"schema": "ustack.bondpads/1", "name": p["name"], "gds": gds.name,
            "layers": {"landing": [1, 0], "markers": [3, 0], "pads": [4, 0]}, "site": [0.0, 0.0], "site_radius_um": 400.0,
            "source": p["source"]}
    (OUT / f"{p['file']}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {gds}")
    if lab:
        from ustack.bondpads import user_dir
        d = user_dir() / p["lab_dir"]
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(gds, d / gds.name)
        (d / "bondpads.json").write_text(json.dumps(dict(meta, source=p["source"] + p["lab_note"]), indent=2) + "\n",
                                         encoding="utf-8")
        print(f"wrote {d}")
    return True


def main() -> int:
    sys.path.insert(0, str(ROOT))
    lab = "--no-lab" not in sys.argv
    ok = [write(p, lab) for p in PRESETS]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
