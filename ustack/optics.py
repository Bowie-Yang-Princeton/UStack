"""Thickness and material of graphite / graphene and hBN flakes from their colour in a bright-field optical image
(user, 2026-11-24: "Check thickness" on a traced flake; graphite vs hBN for stray flakes; very thick graphite recognised).

**Model** — the colour of a flake on the substrate is thin-film interference, computed with the transfer-matrix method at
normal incidence (an air | flake | SiO2 | Si stack): the reflectance spectrum R(λ) of the flake on the oxide and R₀(λ) of the
bare oxide, 400–720 nm. The camera sees ∫ R(λ)·S(λ)·c̄(λ) dλ per colour channel (S = the lamp, a 3200 K halogen; c̄ = the
CIE 1931 colour matching functions taken to linear sRGB). What is compared is the **ratio flake / substrate per channel in
linear RGB**: the camera's white balance and exposure cancel (the lab's images are white-balanced on the substrate, which
then looks grey, not purple). Measured: the mean colour inside the flake and the substrate right round it, both linearised
(sRGB curve). Fit: the thickness whose predicted colour (the measured substrate × the simulated ratios) is nearest the
measured flake colour in CIELab (ΔE).

**Materials** (refractive index n + ik; literature, not lab values):

* SiO2 — Malitson (1965) Sellmeier.
* Si — Green (2008), tabulated.
* hBN — in-plane index, Lee et al. (2019) Sellmeier: n² = 1 + 3.263 λ² / (λ² − 164.4²) (λ in nm); thickness in nm.
* Graphite / graphene — n = 2.6 + 1.3i, wavelength-independent (Blake et al. 2007; it reproduces the contrast of 1 to
  tens of layers); 0.335 nm per layer, thickness given in layers.

**Very thick graphite** (user: shiny gold or black-ish depending on the light; no thickness needed): beyond
:data:`THICK_GRAPHITE_NM` the colour no longer changes with thickness (the bulk graphite limit) — such a fit, or a piece
that is saturated bright and yellowish (specular glint) or near black and neutral, is "thick graphite" with no number.

The substrate oxide is ``optics.sio2_thickness_nm`` (preset; 285 nm, the lab's usual chips: user, 2026-11-24).
The light comes over a cone: the objective's NA (asked per objective) × ``optics.illumination_fill`` (the illumination
aperture is narrower; fitted on the lab's images, 2026-11-25), s and p averaged. Limits: the camera's tone curve is taken as sRGB; a flake on another flake (on the stack) is not modelled — only flakes
on the bare oxide. Results are estimates: the program says how sure it is (ΔE of the fit, the second-best thickness).

Pure numpy (no Qt, no OpenCV)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: Wavelength grid (nm).
WL = np.arange(400.0, 722.0, 4.0)
LAYER_NM = 0.335                    # graphene interlayer spacing (literature)
GRAPHITE_N = 2.6 + 1.3j             # Blake et al. 2007
LAMP_K = 3200.0                     # halogen lamp colour temperature (program choice; cancels to first order in the ratios)
#: Graphite thicker than this (nm) gives the bulk colour (within ~2 ΔE): reported as "thick graphite", no number.
THICK_GRAPHITE_NM = 60.0
HBN_MAX_NM = 1000.0
#: Colour camera channels R, G, B: centre and width (nm) of a typical CMOS Bayer filter (program choice; the camera's
#: own colour processing is the fitted :data:`CAMERA` response below).
CAMERA_BANDS = ((605.0, 32.0), (535.0, 32.0), (460.0, 26.0))
#: Fit quality (ΔE, CIELab): below GOOD a fit is trusted, above BAD the colour is neither graphite nor hBN.
GOOD_DE = 6.0
BAD_DE = 14.0
#: hBN thicker than this is unlikely (program choice): its fit counts PRIOR_DE worse when graphite and hBN are compared —
#: a uniform gold piece is bulk graphite rather than 400–600 nm of hBN (whose colour changes every few tens of nm).
HBN_PRIOR_NM = 300.0
PRIOR_DE = 3.0
#: Other thicknesses whose fit is within this of the best are said too (ΔE).
ALT_DE = 3.0

# Si, Green (2008): λ (nm), n, k
_SI = np.array([
    (400, 5.570, 0.387), (410, 5.340, 0.302), (420, 5.120, 0.226), (430, 4.957, 0.175), (440, 4.817, 0.149),
    (450, 4.674, 0.134), (460, 4.580, 0.115), (470, 4.497, 0.099), (480, 4.420, 0.087), (490, 4.355, 0.078),
    (500, 4.298, 0.073), (520, 4.196, 0.058), (540, 4.118, 0.048), (560, 4.051, 0.038), (580, 3.994, 0.031),
    (600, 3.947, 0.025), (620, 3.906, 0.021), (640, 3.870, 0.018), (660, 3.838, 0.015), (680, 3.810, 0.013),
    (700, 3.784, 0.011), (720, 3.762, 0.009), (740, 3.742, 0.008)])


def n_si(wl):
    return np.interp(wl, _SI[:, 0], _SI[:, 1]) + 1j * np.interp(wl, _SI[:, 0], _SI[:, 2])


def n_sio2(wl):
    l2 = (np.asarray(wl) / 1000.0) ** 2
    return np.sqrt(1 + 0.6961663 * l2 / (l2 - 0.0684043 ** 2) + 0.4079426 * l2 / (l2 - 0.1162414 ** 2)
                   + 0.8974794 * l2 / (l2 - 9.896161 ** 2)) + 0j


def n_hbn(wl):
    l2 = np.asarray(wl) ** 2
    return np.sqrt(1 + 3.263 * l2 / (l2 - 164.4 ** 2)) + 0j


def n_material(material: str, wl):
    if material == "hbn":
        return n_hbn(wl)
    if material == "graphite":
        return np.full(np.shape(wl), GRAPHITE_N, complex)
    raise ValueError(f"unknown material {material!r}")


def _reflectance_at(films, wl, sin0: float, pol: str) -> np.ndarray:
    """Reflectance at one angle of incidence (sin θ in air) and polarisation ("s" | "p"), characteristic-matrix method
    (Macleod): every index taken as N = n − ik."""
    n_sub = np.conj(n_si(wl))

    def eta(n):
        cos = np.sqrt(1 - (sin0 / n) ** 2 + 0j)
        return (n * cos if pol == "s" else n / cos), cos

    shape = np.broadcast_shapes(*[np.shape(d) for _n, d in films]) if films else ()
    M = np.zeros(shape + (len(wl), 2, 2), complex)
    M[..., 0, 0] = 1
    M[..., 1, 1] = 1
    for n, d in films:
        n = np.conj(np.asarray(n))
        e, cos = eta(n)
        d = np.asarray(d, float)[..., None]
        delta = 2 * np.pi * n * cos * d / wl
        c, s_ = np.cos(delta), np.sin(delta)
        L = np.empty(np.shape(delta) + (2, 2), complex)
        L[..., 0, 0] = c
        L[..., 0, 1] = 1j * s_ / e
        L[..., 1, 0] = 1j * e * s_
        L[..., 1, 1] = c
        M = M @ L
    e_sub, _c = eta(n_sub)
    cos0 = math.sqrt(1 - sin0 * sin0)
    e0 = cos0 if pol == "s" else 1 / cos0
    B = M[..., 0, 0] + M[..., 0, 1] * e_sub
    C = M[..., 1, 0] + M[..., 1, 1] * e_sub
    r = (e0 * B - C) / (e0 * B + C)
    return np.abs(r) ** 2


def reflectance(films: list[tuple[np.ndarray, np.ndarray]], wl=WL, na: float = 0.0) -> np.ndarray:
    """Reflectance of air | films (top first: (index over wl, thickness nm — scalar or a vector of thicknesses,
    broadcast)) | Si. ``na`` = the objective's numerical aperture: the light comes in over a cone up to that angle (Köhler
    illumination filling the aperture: weight sin θ cos θ, both polarisations); 0 = normal incidence. Returns R over
    (thicknesses…, wl)."""
    wl = np.asarray(wl, float)
    if na <= 1e-3:
        return _reflectance_at(films, wl, 0.0, "s")
    th_max = math.asin(min(na, 0.99))
    xs, ws = np.polynomial.legendre.leggauss(6)
    th = (xs + 1) / 2 * th_max
    w = ws * np.sin(th) * np.cos(th)
    w = w / w.sum()
    out = 0.0
    for t, wt in zip(th, w):
        st = math.sin(t)
        out = out + wt * 0.5 * (_reflectance_at(films, wl, st, "s") + _reflectance_at(films, wl, st, "p"))
    return out


# ---------------------------------------------------------------------- colour
def _g(x, mu, s1, s2):
    s = np.where(x < mu, s1, s2)
    return np.exp(-0.5 * ((x - mu) / s) ** 2)


def cmf(wl=WL) -> np.ndarray:
    """CIE 1931 2° colour matching functions (Wyman, Sloan & Shirley 2013 fit), shape (wl, 3)."""
    x = 1.056 * _g(wl, 599.8, 37.9, 31.0) + 0.362 * _g(wl, 442.0, 16.0, 26.7) - 0.065 * _g(wl, 501.1, 20.4, 26.2)
    y = 0.821 * _g(wl, 568.8, 46.9, 40.5) + 0.286 * _g(wl, 530.9, 16.3, 31.1)
    z = 1.217 * _g(wl, 437.0, 11.8, 36.0) + 0.681 * _g(wl, 459.0, 26.0, 13.8)
    return np.stack([x, y, z], -1)


_XYZ2RGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])


def lamp(wl=WL, T=LAMP_K) -> np.ndarray:
    h, c, k = 6.626e-34, 2.998e8, 1.381e-23
    lam = np.asarray(wl) * 1e-9
    return 1.0 / (lam ** 5 * (np.exp(h * c / (lam * k * T)) - 1.0))


_SENS = None


def sensitivities() -> np.ndarray:
    """Per channel (R, G, B) weight over wl: lamp × a colour camera's filter (positive Gaussians, :data:`CAMERA_BANDS`),
    each channel normalised to a perfect mirror = 1 (white balance on the light itself). The CIE curves taken to sRGB
    have negative lobes: over the purple oxide (little green reflected) the channel ratios blow up — a sensor's raw
    channels do not."""
    global _SENS
    if _SENS is None:
        s = lamp()[:, None] * np.stack([np.exp(-0.5 * ((WL - mu) / sd) ** 2) for mu, sd in CAMERA_BANDS], -1)
        _SENS = s / s.sum(0, keepdims=True)
    return _SENS


def channels(R: np.ndarray) -> np.ndarray:
    """Linear RGB response (…, 3) of reflectance spectra (…, wl)."""
    return R @ sensitivities()


def srgb_to_linear(c):
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, float), 0, None)
    return 255.0 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def linear_to_lab(rgb):
    """Linear sRGB (0–1, D65) → CIELab."""
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = np.asarray(rgb, float) @ M.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(np.clip(xyz, 0, None)), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


# ---------------------------------------------------------------------- tables
_TABLES: dict = {}


def ratio_table(material: str, sio2_nm: float, na: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(thicknesses in nm, ratios flake / substrate per channel (len, 3)) for a material on ``sio2_nm`` of oxide, seen
    through an objective of numerical aperture ``na``."""
    key = (material, round(float(sio2_nm), 2), round(float(na), 3), CAMERA_BANDS)
    got = _TABLES.get(key)
    if got is None:
        if material == "graphite":
            layers = np.r_[np.arange(1, 60), np.round(np.geomspace(60, 900, 70))]
            d = np.unique(layers) * LAYER_NM
        else:
            d = np.r_[np.arange(1.0, 100.0, 0.5), np.arange(100.0, HBN_MAX_NM + 1, 1.0)]
        R = reflectance([(n_material(material, WL), d), (n_sio2(WL), float(sio2_nm))], na=na)
        R0 = reflectance([(n_sio2(WL), float(sio2_nm))], na=na)
        got = (d, channels(R) / channels(R0)[None, :])
        _TABLES[key] = got
    return got


# ---------------------------------------------------------------------- camera
@dataclass
class Camera:
    """The camera's own colour processing, relative to the substrate (which white balance makes grey): the lightness
    difference × ``lightness``, the colour difference (a*, b*) × ``chroma`` and turned by ``hue_deg``. Fitted on the lab's
    labelled flake images (``tools/thickness_training.py``; presets ``optics.camera_*``)."""
    lightness: float = 1.0
    chroma: float = 1.0
    hue_deg: float = 0.0
    #: The light reaching the sample comes over a cone narrower than the objective's NA (the illumination aperture is
    #: partly closed): effective NA = ``fill`` × the objective's NA (``optics.illumination_fill``, fitted; 2026-11-25).
    fill: float = 1.0

    @classmethod
    def from_config(cls, config) -> "Camera":
        def get(k, d):
            v = config.preset(k) if config is not None else None
            return float(v) if v is not None else d
        return cls(get("optics.camera_lightness_gain", 1.0), get("optics.camera_chroma_gain", 1.0), get("optics.camera_hue_deg", 0.0),
                   get("optics.illumination_fill", 1.0))

    def apply(self, lab: np.ndarray, lab0: np.ndarray) -> np.ndarray:
        d = lab - lab0
        c, s = math.cos(math.radians(self.hue_deg)), math.sin(math.radians(self.hue_deg))
        return np.stack([lab0[0] + self.lightness * d[..., 0], lab0[1] + self.chroma * (d[..., 1] * c - d[..., 2] * s),
                         lab0[2] + self.chroma * (d[..., 1] * s + d[..., 2] * c)], -1)


def predicted_lab(material: str, substrate_rgb, sio2_nm: float = 285.0, na: float = 0.0, camera: Camera | None = None):
    """(thicknesses nm, the colour (CIELab) a flake of each thickness has in the image) for the measured substrate."""
    camera = camera or Camera()
    d, ratios = ratio_table(material, sio2_nm, round(na * camera.fill, 3))
    sl = srgb_to_linear(np.asarray(substrate_rgb, float))
    lab0 = linear_to_lab(sl)
    lab = linear_to_lab(sl[None, :] * ratios)
    return d, camera.apply(lab, lab0)


# ---------------------------------------------------------------------- fitting
@dataclass
class Fit:
    material: str                 # "hbn" | "graphite"
    thickness_nm: float
    de: float                     # ΔE of the best fit (CIELab)
    layers: int | None = None     # graphite: number of layers
    thick: bool = False           # graphite beyond THICK_GRAPHITE_NM (no number)
    alternatives: list[tuple[float, float]] = field(default_factory=list)   # other thicknesses that fit almost as well (nm, ΔE)

    def text(self) -> str:
        if self.material == "graphite":
            if self.thick:
                return f"thick graphite (> {THICK_GRAPHITE_NM:g} nm)"
            n = self.layers or max(1, round(self.thickness_nm / LAYER_NM))
            if n == 1:
                return "graphene, 1 layer (0.34 nm)"
            if n <= 10:
                return f"{n}-layer graphene (~{self.thickness_nm:.1f} nm)"
            return f"graphite, ~{n} layers (~{self.thickness_nm:.0f} nm)"
        return f"hBN ~{self.thickness_nm:.0f} nm"

    def to_json(self) -> dict:
        return {"material": self.material, "thickness_nm": round(self.thickness_nm, 2), "de": round(self.de, 2), "layers": self.layers,
                "thick": self.thick, "alternatives": [[round(a, 1), round(b, 2)] for a, b in self.alternatives]}


@dataclass
class Identification:
    material: str                 # "graphite" | "hbn" | "other"
    best: Fit | None
    fits: dict                    # material → Fit
    note: str = ""
    sure: bool = False

    def text(self) -> str:
        if self.material == "other":
            return "neither graphite nor hBN" + (f" ({self.note})" if self.note else "")
        t = self.best.text() if self.best else self.material
        if self.note:
            t += f" ({self.note})"
        if self.best is not None and self.best.alternatives:
            alt = ", ".join(f"{a:.0f} nm" if self.best.material == "hbn" else f"{a / LAYER_NM:.0f} layers"
                            for a, _d in self.best.alternatives[:2])
            t += f"; the colour also fits {alt}"
        return t + ("" if self.sure else " — uncertain")

    def to_json(self) -> dict:
        return {"material": self.material, "text": self.text(), "sure": self.sure, "note": self.note,
                "best": self.best.to_json() if self.best else None, "fits": {k: v.to_json() for k, v in self.fits.items()}}


def _fit_material(material: str, meas_lab: np.ndarray, sub8: np.ndarray, sio2_nm: float, na: float, camera: Camera) -> Fit:
    d, pred = predicted_lab(material, sub8, sio2_nm, na, camera)
    de = np.linalg.norm(pred - meas_lab, axis=1)
    i = int(np.argmin(de))
    alts = []
    # other local minima within ALT_DE (hBN colours repeat every ~140 nm)
    for j in range(1, len(de) - 1):
        if de[j] <= de[j - 1] and de[j] <= de[j + 1] and j != i and de[j] < de[i] + ALT_DE and abs(d[j] - d[i]) > 15:
            alts.append((float(d[j]), float(de[j])))
    alts.sort(key=lambda t: t[1])
    t = float(d[i])
    if material == "graphite":
        thick = t >= THICK_GRAPHITE_NM
        alts = [a for a in alts if a[0] < THICK_GRAPHITE_NM]
        return Fit("graphite", t, float(de[i]), layers=int(round(t / LAYER_NM)), thick=thick, alternatives=[] if thick else alts)
    return Fit("hbn", t, float(de[i]), alternatives=alts)


def identify(flake_rgb, substrate_rgb, sio2_nm: float = 285.0, na: float = 0.0, camera: Camera | None = None,
             saturated: float = 0.0, material: str | None = None) -> Identification:
    """Material and thickness of a flake on the bare oxide from its colour and the substrate's right round it (8-bit
    sRGB, R G B order). ``na`` = the objective's numerical aperture; ``camera`` = the camera's colour response;
    ``saturated`` = the share of the flake's pixels clipped at 255 (a specular glint).

    ``material`` ('graphite' / 'hbn'): the flake's material is known (a stack layer, user 2026-11-25) — only its own
    colours are compared (the thickness), never the other material's; a poor fit is said, the material kept."""
    camera = camera or Camera()
    f8, s8 = np.asarray(flake_rgb, float), np.asarray(substrate_rgb, float)
    meas = linear_to_lab(srgb_to_linear(f8))
    lab_s = linear_to_lab(srgb_to_linear(s8))
    known = material if material in ("graphite", "hbn") else None
    fits = {m: _fit_material(m, meas, s8, sio2_nm, na, camera) for m in ((known,) if known else ("graphite", "hbn"))}
    chroma = math.hypot(meas[1] - lab_s[1], meas[2] - lab_s[2])
    # very thick graphite seen as a glint (gold / white, clipped) or near black and grey (user, 2026-11-24)
    if known != "hbn":
        if saturated > 0.3 and meas[0] > lab_s[0] + 10 and meas[2] >= lab_s[2] - 5:
            g = Fit("graphite", THICK_GRAPHITE_NM, fits["graphite"].de, thick=True)
            return Identification("graphite", g, fits, "a shiny glint", sure=True)
        if meas[0] < 0.45 * lab_s[0] and chroma < 12:
            g = Fit("graphite", THICK_GRAPHITE_NM, fits["graphite"].de, thick=True)
            return Identification("graphite", g, fits, "near black and grey", sure=False)
    if known != "graphite":
        h = fits["hbn"]
        if h.thickness_nm > HBN_PRIOR_NM:              # a thinner hBN that fits almost as well is the likelier one
            thin = [a for a in h.alternatives if a[0] <= HBN_PRIOR_NM]
            if thin and thin[0][1] <= h.de + PRIOR_DE:
                fits["hbn"] = Fit("hbn", thin[0][0], thin[0][1], alternatives=[(h.thickness_nm, h.de)])
    if known:
        f = fits[known]
        name = "graphite" if known == "graphite" else "hBN"
        if f.de > BAD_DE:
            note = (f"the colour is far from every {name} thickness (ΔE {f.de:.0f}): check that the image shows this flake on "
                    "the bare oxide")
        elif f.de > GOOD_DE:
            note = f"the nearest {name} colour is ΔE {f.de:.0f} off"
        else:
            note = ""
        return Identification(known, f, fits, note, sure=f.de <= GOOD_DE)
    g, h = fits["graphite"], fits["hbn"]
    h_cost = h.de + (PRIOR_DE if h.thickness_nm > HBN_PRIOR_NM else 0.0)
    best = g if g.de <= h_cost else h
    other = h if best is g else g
    other_cost = h_cost if best is g else g.de
    if best.de > BAD_DE:
        return Identification("other", best, fits, f"the nearest, {best.text()}, is ΔE {best.de:.0f} off")
    sure = best.de <= GOOD_DE and other_cost - (h_cost if best is h else best.de) >= 3.0
    note = "" if sure or best.de > GOOD_DE else f"{other.text()} fits almost as well"
    return Identification(best.material, best, fits, note, sure=sure)


def objective_of(um_per_px: float | None, width_px: int, config) -> str | None:
    """The objective an image was taken with ('5x' … '100x'), from its scale and the 100x field of view."""
    if not um_per_px or not width_px or config is None:
        return None
    w100 = config.preset("microscope.fov_100x_width_um")
    if not w100:
        return None
    mag = 100.0 * float(w100) / (float(um_per_px) * width_px)
    best = min(OBJECTIVES, key=lambda m: abs(math.log(mag / m)))
    return f"{best}x" if abs(math.log(mag / best)) < 0.35 else None


OBJECTIVES = (5, 10, 20, 50, 100)
