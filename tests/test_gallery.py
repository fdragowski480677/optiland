"""Physics checks for the gallery. Optic systems are analysed without drawing (fast);
wave and thin-film figures are checked against their closed forms."""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from gallery.core import REGISTRY, analyse
from gallery.run import load_all

warnings.filterwarnings("ignore")
load_all()
OPTICS = [k for k, s in REGISTRY.items() if s.kind == "optic"]
FIGURES = [k for k, s in REGISTRY.items() if s.kind == "figure"]

# relative tolerance for every (simulated, closed-form) pair of the figure checks; keys not listed
# use DEFAULT. Pairs whose closed form is 0 use an absolute tolerance instead.
DEFAULT = 2e-3
TOL = {
    "em_fresnel": {"critical angle (deg)": 1e-2, "Brewster angle (deg)": 1e-3,
                   "TIR phase difference at its maximum (deg)": 2e-3},
    "em_frustrated_tir": {"decay rate 2κ (1/µm)": 1.5e-2},
    "em_spr": {"plasmon dip angle (deg)": 5e-3},
    "em_bandpass_filter": {"peak position (nm, k=3)": 1e-3},
    "em_gaussian_beam": {"Gouy phase at 3 z_R (rad)": 5e-3},
    "em_airy_disk": {"first dark ring radius (mm)": 5e-3},
    "em_double_slit": {"fringe period (mm)": 3e-2, "max |sim − closed form| (< 0.02)": 0.03},
    "em_talbot": {"self-image distance (mm)": 1e-2,
                  "correlation at z_T/2 after half-period shift": 0.08,
                  "correlation at z_T/2 without the shift (< shifted)": 0.08},
    "em_slab_waveguide": {"TE2 cutoff thickness (µm)": 5e-3},
    "em_resonator": {"max relative ABCD vs closed form": 1e-9},
}


def test_keys_unique_and_documented():
    assert len(REGISTRY) >= 50
    for s in REGISTRY.values():
        assert s.title and len(s.concept) > 40, s.key


@pytest.mark.parametrize("key", OPTICS)
def test_optic_builds_and_traces(key):
    o = REGISTRY[key].build()
    m = analyse(o)
    assert len(m["rms_um"]) == len(o.fields.fields)
    assert np.all(np.isfinite(m["rms_um"])), m
    assert m["epd"] > 0 or not np.isfinite(m["epd"])


@pytest.mark.parametrize("key", FIGURES)
def test_figure_checks_match_closed_forms(key):
    import matplotlib.pyplot as plt
    fig, checks = REGISTRY[key].build()
    plt.close(fig)
    assert checks
    for name, (sim, ref) in checks.items():
        tol = TOL.get(key, {}).get(name, DEFAULT)
        err = abs(sim - ref) if ref == 0 else abs(sim / ref - 1)
        assert err <= tol, f"{key}: {name}: {sim} vs {ref} (err {err:.3g} > {tol})"


# ─── individual designs with a known answer ──────────────────────────────────

def rms0(key):
    return analyse(REGISTRY[key].build())["rms_um"][0]


def test_hyperbolic_lens_has_no_spherical_aberration():
    assert rms0("singlet_aspheric") < 0.01          # um; the sphere of the same lens has ~60 um
    assert rms0("singlet_convex_first") > 20


def test_lens_orientation_matters():
    assert rms0("singlet_flat_first") > 2 * rms0("singlet_convex_first")


def test_spherical_aberration_scales_with_aperture():
    ratio = rms0("singlet_fast") / rms0("singlet_convex_first")       # f/2 vs f/5
    assert 8 < ratio < 30                                              # ~ (5/2)^3 = 15.6


def test_ball_lens_focal_lengths():
    n = 1.5
    assert analyse(REGISTRY["ball_lens_15"].build())["efl"] == pytest.approx(n * 10 / (4 * (n - 1)), rel=0.01)
    assert analyse(REGISTRY["ball_lens_20"].build())["efl"] == pytest.approx(5.0, rel=0.01)


@pytest.mark.parametrize("key,efl,tol", [("newtonian", 200, 1e-6), ("cassegrain", 1000, 1e-6),
                                         ("singlet_biconvex", 100, 0.03)])
def test_focal_lengths(key, efl, tol):
    assert abs(analyse(REGISTRY[key].build())["efl"]) == pytest.approx(efl, rel=tol)


@pytest.mark.parametrize("key", ["newtonian", "cassegrain", "schmidt_camera"])
def test_mirror_telescopes_are_sharp_on_axis(key):
    assert rms0(key) < 1.0


def test_prism_matches_minimum_deviation_formula():
    from gallery.spectral import _prism
    from optiland.materials import Material
    o, dev = _prism("N-BK7", focus_lens=False)
    n = float(np.asarray(Material("N-BK7").n(0.5876)).ravel()[0])
    assert dev == pytest.approx(np.degrees(2 * np.arcsin(n * np.sin(np.radians(30))) - np.radians(60)), abs=1e-9)
    r = o.trace(0, 0, 0.5876, 1, "hexapolar")
    d = np.array([float(np.mean(np.asarray(getattr(r, k)))) for k in "LMN"])
    assert np.degrees(np.arccos(d[2])) == pytest.approx(dev, abs=0.02)


def test_prism_disperses_blue_more_than_red():
    from gallery.spectral import _prism
    o, _ = _prism("N-BK7")
    ys = []
    for wl in (0.45, 0.65):
        r = o.trace(0, 0, wl, 5, "hexapolar")
        ys.append(float(np.mean(np.asarray(r.y))))
    assert abs(ys[0] - ys[1]) > 0.5                  # mm between the colours on the focal screen
    assert ys[0] < ys[1]                             # blue bends more (normal dispersion)


def test_grating_equation():
    o = REGISTRY["grating_spectrometer"].build()
    pos = []
    for wl in (0.45, 0.65):
        r = o.trace(0, 0, wl, 3, "hexapolar")
        pos.append(float(np.mean(np.asarray(r.y))))
    f, period = 100.0, 2.0
    want = [f * np.tan(np.arcsin(wl / period)) for wl in (0.45, 0.65)]
    assert abs(pos[1] - pos[0]) == pytest.approx(abs(want[1] - want[0]), rel=0.01)


def test_own_tmm_agrees_with_library_when_it_should():
    """The gallery's TMM and optiland's agree for propagating substrates and for lossless films."""
    from gallery.emwave import _R, _stack, tmm_reflectance
    th = np.linspace(0, 80, 9)
    for pol in ("s", "p"):
        a = tmm_reflectance([1.5, 2.0, 1.33], [80.0], th, 633.0, pol)
        b = _R(_stack(1.5, 1.33, [(2.0, 80.0)]), [633.0], th, pol)
        assert np.allclose(a, b, atol=1e-9)
        a = tmm_reflectance([1.515, 0.18 + 3.43j, 1.8], [50.0], th, 633.0, pol)
        b = _R(_stack(1.515, 1.8, [(0.18 + 3.43j, 50.0)]), [633.0], th, pol)
        assert np.allclose(a, b, atol=1e-9)
