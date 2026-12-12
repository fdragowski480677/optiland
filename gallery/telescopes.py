"""Afocal telescopes, beam expanders and reflecting telescopes."""
import numpy as np

from .core import D_LINE, INF, make, register

BK7 = "N-BK7"
K = 2 * (1.5168 - 1)                      # biconvex thin-lens radius = K * f
EYE = dict(surface_type="paraxial")        # ideal 'eye/camera' lens used to focus afocal output


def _afocal(l1, l2, gap, epd, fields, f_cam=100.0, eye_gap=30.0):
    """Two thick singlets + an ideal camera lens, so spots show how collimated the output is."""
    return make([dict(radius=l1[0], thickness=l1[2], material=BK7, is_stop=True),
                 dict(radius=l1[1], thickness=gap),
                 dict(radius=l2[0], thickness=l2[2], material=BK7),
                 dict(radius=l2[1], thickness=eye_gap),
                 dict(f=f_cam, thickness=f_cam, **EYE), dict()],
                epd=epd, fields=fields, focus=False)


@register("keplerian", "Keplerian telescope ×4 (two positive lenses)", "Telescopes",
          "Objective f1 = 200 mm and eyepiece f2 = 50 mm with separation f1 + f2: angular "
          "magnification -f1/f2 = -4, the image is inverted, and there is a real intermediate "
          "image where a field stop or reticle can sit.",
          note="An ideal lens (f = 100 mm) after the eyepiece stands in for the eye/camera; "
               "fields are angles of the object in degrees (the output angle is 4× larger).")
def _():
    return _afocal((K * 200, -K * 200, 4), (K * 50, -K * 50, 4), 247.94, 20, (0, 1, 2))   # gap from gallery.tune


@register("galilean", "Galilean telescope ×4 (positive objective, negative eyepiece)", "Telescopes",
          "A negative eyepiece placed before the objective's focus gives an erect image and a "
          "short tube (f1 + f2 = 150 mm) but no real intermediate image and a small field.",
          note="Same convention as the Keplerian telescope.")
def _():
    return _afocal((K * 200, -K * 200, 4), (-K * 50, K * 50, 3), 148.69, 12, (0, 0.5, 1),
                   eye_gap=15)


@register("beam_expander", "Laser beam expander ×5 (Galilean, f = -20 / +100)", "Telescopes",
          "A negative-then-positive pair magnifies a collimated beam by f2/|f1| = 5 while keeping "
          "it collimated, reducing divergence by the same factor (etendue conservation).",
          note="A 6 mm beam becomes a 30 mm beam; the camera lens shows it stays collimated.")
def _():
    return make([dict(radius=-K * 20, thickness=2, material=BK7, is_stop=True),
                 dict(radius=K * 20, thickness=76.61),
                 dict(radius=K * 100, thickness=5, material=BK7),
                 dict(radius=-K * 100, thickness=40),
                 dict(f=200, thickness=200, **EYE), dict()],
                epd=6, fields=(0, 0.2), focus=False)


@register("newtonian", "Newtonian reflector (parabolic primary + 45° flat)", "Telescopes",
          "A paraboloid has no spherical aberration for an on-axis star at any aperture; the "
          "off-axis blur is pure coma, growing linearly with field angle.",
          note="Folded geometry: the flat sends the beam sideways to the eyepiece position.",
          tags=("coma", "mirror"))
def _():
    return make([dict(radius=-400, conic=-1, z=0, material="mirror", is_stop=True),
                 dict(radius=INF, z=-150, rx=-np.pi / 4, material="mirror"),
                 dict(radius=INF, y=50, z=-150, rx=np.pi / 2)],
                epd=60, fields=(0, 0.15, 0.3), wavelengths=(D_LINE,), focus=False)


@register("cassegrain", "Classical Cassegrain (parabola + convex hyperbola)", "Telescopes",
          "A paraboloid and a hyperboloid share a focus pair: the system is free of spherical "
          "aberration, the secondary triples the focal length (f = 1000 mm from a 500 mm primary) "
          "in a tube only 300 mm long, with the focus behind the primary.",
          note="Hyperbola k = -((m+1)/(m-1))² with m = 2; coma remains in the field.",
          tags=("mirror", "coma"))
def _():
    return make([dict(radius=-1000, conic=-1, z=0, material="mirror", is_stop=True),
                 dict(radius=-800, conic=-9, z=-300, material="mirror"),
                 dict(radius=INF, z=100)],
                epd=100, fields=(0, 0.1, 0.2), wavelengths=(D_LINE,), focus=False)


@register("schmidt_camera", "Schmidt camera (spherical mirror + aspheric corrector plate)", "Telescopes",
          "A spherical mirror with the stop at its centre of curvature has no coma or astigmatism, "
          "only spherical aberration; a thin aspheric plate (r⁴ profile) cancels it, giving a "
          "very wide, flat-field (curved-focal-surface) camera.",
          note="The image surface is a sphere of radius R/2; corrector sag = -7.6e-9 mm⁻³ · r⁴ "
               "(found by minimising the on-axis RMS spot, see gallery/tune.py).",
          tags=("mirror", "aspheric"))
def _():
    return make([dict(radius=INF, surface_type="even_asphere", coefficients=[0.0, -7.64e-9],
                      z=-400, is_stop=True, material=BK7),
                 dict(radius=INF, z=-397),
                 dict(radius=-400, z=0, material="mirror"),
                 dict(radius=-200, z=-200)],
                epd=60, fields=(0, 3, 5), focus=False)
