"""Dispersion: prisms and diffraction gratings."""
import numpy as np

from optiland.materials import Material

from .core import D_LINE, INF, make, register

WL = (0.450, D_LINE, 0.650)


def _prism(glass, apex_deg=60.0, epd=4.0, f=100.0, d_lens=60.0, focus_lens=True):
    """Equilateral-style prism in minimum deviation for the primary wavelength."""
    n = float(np.asarray(Material(glass).n(D_LINE)).ravel()[0])
    A = np.radians(apex_deg)
    i = np.arcsin(n * np.sin(A / 2))                      # incidence angle at min. deviation
    dev = 2 * i - A
    beta = i - A / 2                                      # ray angle inside, from the z axis
    L = 30.0                                              # distance between the two faces' reference points
    y2, z2 = L * np.sin(beta), L * np.cos(beta)
    # an ideal lens and the screen, both perpendicular to the exit ray of the primary wavelength
    yl, zl = y2 - d_lens * np.sin(dev), z2 + d_lens * np.cos(dev)
    yi, zi = yl - f * np.sin(dev), zl + f * np.cos(dev)
    surfaces = [dict(radius=INF, z=0, rx=i, material=glass, is_stop=True),
                dict(radius=INF, y=y2, z=z2, rx=i - A)]
    if focus_lens:
        surfaces += [dict(surface_type="paraxial", f=f, radius=INF, y=yl, z=zl, rx=dev),
                     dict(radius=INF, y=yi, z=zi, rx=dev)]
    else:                                   # bare prism: a screen across the collimated exit beam
        surfaces += [dict(radius=INF, y=yl, z=zl, rx=dev)]
    return make(surfaces, epd=epd, fields=(0,), wavelengths=WL, focus=False), np.degrees(dev)


@register("prism_bk7", "Dispersing prism, N-BK7, 60° apex (minimum deviation)", "Dispersion",
          "At minimum deviation D = 2 asin(n sin(A/2)) − A, and the colours fan out because n(λ) "
          "decreases with wavelength (normal dispersion): blue bends more than red.",
          note="Simulated deviation at 588 nm is 38.65°, equal to the formula. An ideal lens "
               "(f = 100 mm) focuses the three colours (450/588/650 nm) onto a screen.",
          tags=("snell", "dispersion"))
def _():
    return _prism("N-BK7")[0]


@register("prism_sf11", "Dispersing prism, N-SF11 flint, 60° apex", "Dispersion",
          "A dense flint has larger n and a steeper n(λ), so the same prism disperses the "
          "spectrum several times more than crown glass.",
          note="Compare the colour separation with the N-BK7 prism.", tags=("dispersion",))
def _():
    return _prism("N-SF11")[0]


@register("grating_spectrometer", "Transmission-grating spectrometer (500 lines/mm)", "Dispersion",
          "A grating sends wavelength λ into angle sin θ = mλ/Λ: the spectrum is linear in "
          "sin θ, unlike a prism, and the image distance f·tan θ maps wavelength to position.",
          note="Period Λ = 2 µm, first order, an ideal lens f = 100 mm as camera. Spots at 450/588/650 nm "
               "are separated by ≈ 10 mm: the field of view in this plot is deliberately large.",
          tags=("diffraction",))
def _():
    return make([dict(radius=INF, thickness=20, surface_type="grating", grating_order=1,
                      grating_period=2.0, groove_orientation_angle=0, is_stop=True),
                 dict(surface_type="paraxial", f=100, thickness=100, radius=INF),
                 dict()], epd=6, fields=(0,), wavelengths=WL, focus=False)


@register("grating_resolving", "Grating resolving power: two close lines", "Dispersion",
          "Resolving power R = λ/Δλ = mN: a 2 mm wide beam on a 2 µm grating covers N = 1000 "
          "periods so the 588.0/588.6 nm sodium-like doublet (R = 980) is just resolved.",
          tags=("diffraction",),
          note="The two wavelengths are about one Airy radius apart in the image.")
def _():
    return make([dict(radius=INF, thickness=20, surface_type="grating", grating_order=1,
                      grating_period=2.0, groove_orientation_angle=0, is_stop=True),
                 dict(surface_type="paraxial", f=200, thickness=200, radius=INF),
                 dict()], epd=2, fields=(0,), wavelengths=(0.5890, 0.5896), focus=False)
