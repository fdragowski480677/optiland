"""Reproduce the numeric constants hard-coded in the gallery (run: python -m gallery.tune).

Each constant is found by minimising an on-axis RMS spot with a bounded scalar search, so the
gallery itself stays deterministic and fast.
"""
from __future__ import annotations

import warnings

from scipy.optimize import minimize_scalar

from . import telescopes as T
from .core import D_LINE, INF, _spot_rms_um, make


def scan(build, lo, hi, brackets=1, xatol=1e-6):
    """Bounded scalar minimisation of the on-axis RMS spot; split [lo, hi] into sub-brackets
    when the landscape is narrow and keep the best result."""
    f = lambda v: _spot_rms_um(build(v), 0.0, D_LINE, n=10)[0]
    edges = [lo + (hi - lo) * i / brackets for i in range(brackets + 1)]
    best = None
    for a, b in zip(edges[:-1], edges[1:]):
        r = minimize_scalar(f, bounds=(a, b), method="bounded", options=dict(xatol=xatol))
        if best is None or r.fun < best.fun:
            best = r
    return float(best.x), float(best.fun)


def afocal_gaps():
    K = T.K
    out = {}
    out["keplerian"] = scan(lambda g: T._afocal((K * 200, -K * 200, 4), (K * 50, -K * 50, 4), g, 20, (0,)), 235, 260)
    out["galilean"] = scan(lambda g: T._afocal((K * 200, -K * 200, 4), (-K * 50, K * 50, 3), g, 12, (0,), eye_gap=15), 135, 160)
    return out


def expander_gap():
    K = T.K

    def build(g):
        return make([dict(radius=-K * 20, thickness=2, material="N-BK7", is_stop=True),
                     dict(radius=K * 20, thickness=g),
                     dict(radius=K * 100, thickness=5, material="N-BK7"),
                     dict(radius=-K * 100, thickness=40),
                     dict(f=200, thickness=200, surface_type="paraxial"), dict()],
                    epd=6, fields=(0,), focus=False)
    return scan(build, 70, 90)


def schmidt_coefficient():
    def build(a):
        return make([dict(radius=INF, surface_type="even_asphere", coefficients=[0.0, a], z=-400,
                          is_stop=True, material="N-BK7"),
                     dict(radius=INF, z=-397),
                     dict(radius=-400, z=0, material="mirror"),
                     dict(radius=-200, z=-200)], epd=60, fields=(0,), wavelengths=(D_LINE,), focus=False)
    return scan(build, -2e-8, 0, brackets=8, xatol=1e-14)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    print("afocal gaps (mm, rms um):", afocal_gaps())
    print("beam expander gap:", expander_gap())
    print("schmidt r^4 coefficient:", schmidt_coefficient())
