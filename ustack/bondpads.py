"""Bond-pad presets: the chip pattern every EBL step is written onto (bond pads + fan-out, alignment
markers, landing square), saved once and reused by every device.

A preset is a GDS file plus a small JSON description: which GDS layer holds what, and where the
device site is (chip µm). Built-in presets live in ``ustack/data/bondpads/`` (regenerate with
``tools/make_bondpad_preset.py``); the lab's own are saved in ``library/bondpads/<name>/``.

The built-in preset is the chip of the lab's tWSe2 batch 1 (layers 1/3/4 of
``tWSe2-1_KLayout_session/Design/Stack 4.gds``, identical in Stack 1/3/4), with the layer meanings
the user gave on 2026-11-16: 1 landing square, 3 markers, 4 bond pads and fan-out.
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from . import geometry as geo
from .gds_io import lead_tips, read_polygons
from .paths import PACKAGE, library_dir, safe_name

Poly = list[tuple[float, float]]
ROLES = {"landing": "Landing square", "markers": "Alignment markers", "pads": "Bond pads and fan-out"}


def builtin_dir() -> Path:
    return PACKAGE / "data" / "bondpads"


def user_dir() -> Path:
    path = library_dir() / "bondpads"
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass
class BondPads:
    name: str
    gds: Path
    layers: dict[str, tuple[int, int]]            # role (landing / markers / pads) → (layer, datatype)
    site: tuple[float, float] = (0.0, 0.0)        # device site, chip µm
    site_radius_um: float = 400.0                 # markers / pad tips used around the site
    builtin: bool = False
    source: str = ""
    json_path: Path | None = None
    region: tuple[float, float, float, float] | None = None   # one pattern of a multi-pattern file: shapes inside it only
    _polys: dict | None = field(default=None, repr=False)

    @property
    def polys(self) -> dict[tuple[int, int], list[Poly]]:
        if self._polys is None:
            polys = read_polygons(self.gds)
            if self.region is not None:               # a file with several patterns: only this one (user, 2026-11-22)
                x0, y0, x1, y1 = self.region
                polys = {ld: [q for q in ps if x0 <= geo.centroid(q)[0] <= x1 and y0 <= geo.centroid(q)[1] <= y1
                              and _box_inside(q, self.region)] for ld, ps in polys.items()}
                polys = {ld: ps for ld, ps in polys.items() if ps}
            self._polys = polys
        return self._polys

    def layer_polys(self, role: str, near: bool = False) -> list[Poly]:
        ld = self.layers.get(role)
        polys = self.polys.get(tuple(ld), []) if ld else []
        if near:
            polys = [p for p in polys if math.dist(geo.centroid(p), self.site) <= self.site_radius_um
                     and geo.poly_area(p) < (2 * self.site_radius_um) ** 2]
        return polys

    def pad_tips(self, radius: float | None = None) -> list[tuple[float, float]]:
        """Inner ends of the fan-out leads around the device site (where EBL electrodes connect)."""
        return lead_tips(self.layer_polys("pads"), self.site, radius or self.site_radius_um)

    def pad_ends(self, radius: float | None = None) -> list[dict]:
        """The inner end of each fan-out lead (same order as :meth:`pad_tips`): tip, mid, dir (into the lead), width, poly."""
        from .gds_io import lead_ends
        return lead_ends(self.layer_polys("pads"), self.site, radius or self.site_radius_um)

    def to_json(self) -> dict:
        d = {"schema": "ustack.bondpads/1", "name": self.name, "gds": self.gds.name,
             "layers": {k: list(v) for k, v in self.layers.items()}, "site": list(self.site),
             "site_radius_um": self.site_radius_um, "source": self.source}
        if self.region is not None:
            d["region"] = list(self.region)
        return d


def _box_inside(poly, box, tol: float = 1.0) -> bool:
    xs, ys = [q[0] for q in poly], [q[1] for q in poly]
    return min(xs) >= box[0] - tol and max(xs) <= box[2] + tol and min(ys) >= box[1] - tol and max(ys) <= box[3] + tol


def _read(path: Path, builtin: bool) -> BondPads | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return BondPads(d["name"], path.parent / d["gds"], {k: tuple(v) for k, v in d["layers"].items()},
                        tuple(d.get("site", (0.0, 0.0))), float(d.get("site_radius_um", 400.0)), builtin, d.get("source", ""), path,
                        tuple(d["region"]) if d.get("region") else None)
    except (OSError, KeyError, ValueError):
        return None


def list_presets() -> list[BondPads]:
    """Built-in presets, then the lab's; a lab preset with a built-in's name takes its place (the lab's copy in
    ``library/bondpads/``, user 2026-11-22)."""
    out = []
    for folder, builtin in ((builtin_dir(), True), (user_dir(), False)):
        if folder.is_dir():
            for p in sorted(folder.glob("**/*.json")):
                if p.name == "default.json":
                    continue
                bp = _read(p, builtin)
                if bp is not None and bp.gds.is_file():
                    same = next((k for k, q in enumerate(out) if q.builtin and q.name == bp.name), None)
                    if same is not None and not builtin:
                        out[same] = bp
                    else:
                        out.append(bp)
    return out


def export_gds(bp: BondPads, path: str | Path) -> Path:
    """The preset's pattern as its own GDS file (user, 2026-11-22: download a preset): its shapes on their own layers —
    only its pattern's when the file has several (``region``)."""
    import klayout.db as kdb
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell(safe_name(bp.name)[:60] or "BONDPADS")
    for (layer, datatype), polys in sorted(bp.polys.items()):
        li = ly.layer(int(layer), int(datatype))
        for poly in polys:
            top.shapes(li).insert(kdb.Polygon([kdb.Point(int(round(x * 1000)), int(round(y * 1000))) for x, y in poly]))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ly.write(str(path))
    return path


def load_preset(name: str) -> BondPads:
    for bp in list_presets():
        if bp.name == name:
            return bp
    raise KeyError(f"No bond-pad preset named {name!r}")


def default_name() -> str | None:
    """The lab's default bond-pad preset (``library/bondpads/default.json``; Stage 2 › Set as default), or None."""
    path = user_dir() / "default.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("name") or None
    except (OSError, ValueError):
        return None


def set_default(name: str) -> None:
    (user_dir() / "default.json").write_text(json.dumps({"name": name}, indent=2) + "\n", encoding="utf-8")


def default_preset() -> BondPads | None:
    """The default preset: the one the lab set (Set as default), else the first (the built-in chip)."""
    presets = list_presets()
    name = default_name()
    return next((b for b in presets if b.name == name), presets[0] if presets else None)


def read_file(path: str | Path) -> BondPads | None:
    """A preset description file (``*.json``) read directly — e.g. a device's own bond pads in its folder."""
    return _read(Path(path), False)


def find_patterns(gds_path: str | Path, landing: tuple[int, int] | None) -> list[dict]:
    """The device sites of a bond-pad file with several patterns (user, 2026-11-22: a substrate with 6): one per small
    square on the landing layer (each pattern's landing square), with its region = the smallest larger square on that
    layer around it (the pattern's frame), else a box half-way to the next site. [{"site", "region"}], left to right, top
    to bottom; [] when the file has one pattern or no landing layer."""
    if landing is None:
        return []
    polys = read_polygons(gds_path).get(tuple(landing), [])
    if not polys:
        return []
    def box(q):
        xs, ys = [p[0] for p in q], [p[1] for p in q]
        return min(xs), min(ys), max(xs), max(ys)
    boxes = [box(q) for q in polys]
    sizes = [max(b[2] - b[0], b[3] - b[1]) for b in boxes]
    small = min(sizes)
    sites = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b, sz in zip(boxes, sizes) if sz <= small * 1.5]
    if len(sites) < 2:
        return []
    out = []
    for (x, y) in sites:
        frames = [b for b, sz in zip(boxes, sizes) if sz > small * 1.5 and b[0] < x < b[2] and b[1] < y < b[3]
                  and sum(1 for (sx, sy) in sites if b[0] < sx < b[2] and b[1] < sy < b[3]) == 1]
        if frames:
            region = min(frames, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        else:
            d = min(math.dist((x, y), q) for q in sites if q != (x, y)) / 2
            region = (x - d, y - d, x + d, y + d)
        out.append({"site": (x, y), "region": tuple(map(float, region))})
    out.sort(key=lambda e: (-round(e["site"][1], 3), e["site"][0]))
    return out


def save_patterns(name: str, gds_path: str | Path, layers: dict[str, tuple[int, int]], patterns: list[dict],
                  site_radius_um: float = 400.0, source: str = "") -> list[BondPads]:
    """One lab preset per pattern of a multi-pattern file (the GDS copied once into ``library/bondpads/<name>/``)."""
    folder = user_dir() / safe_name(name)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / Path(gds_path).name
    if Path(gds_path).resolve() != dest.resolve():
        shutil.copy2(gds_path, dest)
    out = []
    for k, pat in enumerate(patterns, 1):
        (x, y) = pat["site"]
        bp = BondPads(f"{name} · pattern {k} ({x:g}, {y:g})", dest, {r: tuple(v) for r, v in layers.items()}, (float(x), float(y)),
                      site_radius_um, False, source, region=tuple(pat["region"]))
        bp.json_path = folder / f"pattern_{k}.json"
        bp.json_path.write_text(json.dumps(bp.to_json(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        out.append(bp)
    return out


def save_for_device(device_dir: str | Path, gds_path: str | Path, layers: dict[str, tuple[int, int]],
                    site: tuple[float, float] = (0.0, 0.0), region=None, name: str | None = None,
                    site_radius_um: float = 400.0, source: str = "") -> BondPads:
    """Bond pads for one device only (user, 2026-11-22): the GDS copied into ``<device>/bondpads/`` with its description
    (``bondpads.json``); the Stage 2 flow refers to that file."""
    folder = Path(device_dir) / "bondpads"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / Path(gds_path).name
    if Path(gds_path).resolve() != dest.resolve():
        shutil.copy2(gds_path, dest)
    bp = BondPads(name or f"{Path(gds_path).stem} (this device)", dest, {r: tuple(v) for r, v in layers.items()},
                  (float(site[0]), float(site[1])), site_radius_um, False, source, region=tuple(region) if region else None)
    bp.json_path = folder / "bondpads.json"
    bp.json_path.write_text(json.dumps(bp.to_json(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return bp


def save_preset(name: str, gds_path: str | Path, layers: dict[str, tuple[int, int]], site: tuple[float, float] = (0.0, 0.0),
                site_radius_um: float = 400.0, source: str = "", region=None) -> BondPads:
    """Save a bond-pad GDS as a lab preset (copied into ``library/bondpads/<name>/``)."""
    folder = user_dir() / safe_name(name)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / Path(gds_path).name
    if Path(gds_path).resolve() != dest.resolve():
        shutil.copy2(gds_path, dest)
    bp = BondPads(name, dest, {k: tuple(v) for k, v in layers.items()}, tuple(site), site_radius_um, False, source,
                  region=tuple(region) if region else None)
    bp.json_path = folder / "bondpads.json"
    bp.json_path.write_text(json.dumps(bp.to_json(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return bp
