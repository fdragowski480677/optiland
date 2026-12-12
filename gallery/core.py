"""Registry, builder and analysis helpers shared by all gallery systems."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from optiland.optic import Optic

INF = np.inf
D_LINE, F_LINE, C_LINE = 0.5876, 0.4861, 0.6563     # um, the usual visible trio

REGISTRY: dict[str, "Spec"] = {}


@dataclass
class Spec:
    key: str
    title: str
    category: str
    concept: str                       # what physics / design idea it shows
    build: Callable[[], Optic]
    note: str = ""                     # how to read the figure, caveats
    fields: tuple = ()                 # filled in from the built system
    tags: tuple = ()
    kind: str = "optic"                # "optic": build() -> Optic; "figure": build() -> (Figure, checks)


def register(key, title, category, concept, note="", tags=(), kind="optic"):
    """Decorator: register a zero-argument builder.

    kind="optic": the builder returns an ``Optic`` (analysed and drawn by the gallery).
    kind="figure": the builder returns ``(matplotlib Figure, checks)`` where ``checks`` maps a
    quantity to ``(simulated, analytic)`` so every wave-optics figure is validated.
    """
    def deco(fn):
        if key in REGISTRY:
            raise ValueError(f"duplicate gallery key {key!r}")
        REGISTRY[key] = Spec(key, title, category, concept, fn, note, tags=tuple(tags), kind=kind)
        return fn
    return deco


def make(surfaces, *, epd=None, fno=None, fields=(0.0,), field_type="angle",
         wavelengths=(F_LINE, D_LINE, C_LINE), object_distance=INF, focus=True):
    """Build a sequential system from a list of surface dicts.

    surfaces: kwargs for ``surfaces.add`` for surfaces 1..N (the last one is the image).
    object_distance: INF for collimated input, else a finite distance in mm.
    focus: move the image plane to the paraxial focus (set False for folded layouts).
    """
    o = Optic()
    o.surfaces.add(index=0, radius=INF, thickness=object_distance)
    for i, s in enumerate(surfaces, 1):
        o.surfaces.add(index=i, **s)
    if epd is not None:
        o.set_aperture(aperture_type="EPD", value=epd)
    else:
        o.set_aperture(aperture_type="imageFNO", value=fno)
    o.fields.set_type(field_type=field_type)
    for f in fields:
        o.fields.add(y=f)
    for i, w in enumerate(wavelengths):
        o.wavelengths.add(value=w, is_primary=(w == D_LINE or (D_LINE not in wavelengths and i == 0)))
    if focus:
        o.image_solve()          # put the image plane at the paraxial focus
    return o


# ─── analysis ────────────────────────────────────────────────────────────────

def _image_axes(o):
    """Columns = the image surface's local x, y, z axes in global coordinates."""
    try:
        return np.asarray(o.surfaces[-1].geometry.cs.rotation_matrix(), float)
    except Exception:
        return np.eye(3)


def _spot_rms_um(o, hy, wl, n=24, ref=None):
    """Trace one field/wavelength and return (rms_um, (x_um, y_um), centroid).

    The RMS radius is always about the spot's own centroid. Coordinates are expressed in
    the image plane's axes about ``ref`` (a global point) or, if None, the own centroid.
    """
    r = o.trace(Hx=0, Hy=hy, wavelength=wl, num_rays=n, distribution="hexapolar")
    x, y, z = (np.asarray(a, float) for a in (r.x, r.y, r.z))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (np.asarray(r.i) > 0)
    if ok.sum() < 3:
        return float("nan"), None, None
    pts = np.c_[x, y, z][ok]
    own = pts.mean(axis=0)
    axes = _image_axes(o)
    q_own = (pts - own) @ axes
    rms = float(np.sqrt(np.mean(q_own[:, 0]**2 + q_own[:, 1]**2)) * 1e3)
    q = (pts - (own if ref is None else ref)) @ axes
    return rms, (q[:, 0] * 1e3, q[:, 1] * 1e3), own


def analyse(o):
    """EFL, f-number, EPD, per-field RMS spot radius and the Airy radius, all in mm/um."""
    out = {"efl": float("nan"), "fno": float("nan"), "epd": float("nan")}
    for name, fn in (("efl", o.paraxial.f2), ("fno", o.paraxial.FNO), ("epd", o.paraxial.EPD)):
        try:
            v = float(np.asarray(fn()).ravel()[0])
            out[name] = v
        except Exception:
            pass
    wl = float(o.wavelengths.primary_wavelength.value)
    fno = out["fno"]
    out["airy_um"] = 1.22 * wl * abs(fno) if np.isfinite(fno) else float("nan")
    out["fields"] = [float(f.y) for f in o.fields.fields]
    out["rms_um"] = []
    for f in o.fields.fields:
        hy = float(f.y) / max(float(max(abs(np.asarray(g.y)) for g in o.fields.fields)), 1e-12)
        rms, _, _ = _spot_rms_um(o, hy, wl)
        out["rms_um"].append(rms)
    return out
