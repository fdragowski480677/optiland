"""Singlets, stop-position effects, aspherics and simple finite-conjugate imaging."""
import numpy as np

from optiland.materials import IdealMaterial

from .core import D_LINE, INF, make, register

BK7 = "N-BK7"
N_BK7 = 1.5168
F100 = 100.0                                    # target focal length for the singlets, mm
R_PC = F100 * (N_BK7 - 1)                       # plano-convex radius for f = 100 mm


@register("singlet_convex_first", "Plano-convex singlet, curved side first (f/5)", "Singlets",
          "Spherical aberration depends on lens orientation: with the curved face toward the "
          "collimated beam the ray bending is shared between both surfaces.",
          note="Compare with 'flat side first': same lens, several times larger blur.")
def _():
    return make([dict(radius=R_PC, thickness=5, material=BK7, is_stop=True),
                 dict(radius=INF, thickness=95), dict()], epd=20, fields=(0, 3))


@register("singlet_flat_first", "Plano-convex singlet, flat side first (f/5)", "Singlets",
          "The wrong way round: all refraction happens at the last surface, so the marginal rays "
          "meet the steep curved face at a large angle and spherical aberration grows.",
          note="Spot is much larger than the Airy disc: the lens is far from diffraction-limited.")
def _():
    return make([dict(radius=INF, thickness=5, material=BK7, is_stop=True),
                 dict(radius=-R_PC, thickness=95), dict()], epd=20, fields=(0, 3))


@register("singlet_fast", "Fast plano-convex singlet (f/2): spherical aberration ~ aperture^3", "Singlets",
          "Transverse spherical aberration scales with the cube of the aperture. Opening the "
          "same lens from f/5 to f/2 inflates the blur by roughly (5/2)^3 ≈ 16.",
          note="The spot is dominated by the spherical aberration; the Airy circle is tiny.")
def _():
    return make([dict(radius=R_PC, thickness=8, material=BK7, is_stop=True),
                 dict(radius=INF, thickness=90), dict()], epd=50, fields=(0,))


@register("singlet_biconvex", "Symmetric bi-convex singlet (f/5)", "Singlets",
          "A bi-convex lens is near the best form for equal object/image conjugates; for an "
          "infinite object it is slightly worse than plano-convex but has symmetric coma.",
          tags=("coma",))
def _():
    return make([dict(radius=2 * (N_BK7 - 1) * F100, thickness=6, material=BK7, is_stop=True),
                 dict(radius=-2 * (N_BK7 - 1) * F100, thickness=90), dict()], epd=20, fields=(0, 3))


@register("singlet_meniscus", "Positive meniscus singlet (f/5)", "Singlets",
          "Bending the lens into a meniscus moves the stop-conjugate coma and spherical "
          "aberration; a meniscus with the stop at the lens is the classic camera-lens shape.")
def _():
    return make([dict(radius=60, thickness=4, material=BK7, is_stop=True),
                 dict(radius=150, thickness=170), dict()], epd=25, fields=(0, 4))


@register("singlet_aspheric", "Hyperbolic plano-convex lens: no spherical aberration", "Singlets",
          "A hyperboloid with conic constant k = -n² focuses a collimated beam entering the flat "
          "face to a perfect point (Descartes' result for refraction at a conic).",
          note="On axis the monochromatic blur is zero; the remaining spot is chromatic and off-axis.")
def _():
    return make([dict(radius=INF, thickness=7, material=BK7, is_stop=True),
                 dict(radius=-R_PC, conic=-N_BK7**2, thickness=90), dict()],
                epd=25, fields=(0, 2), wavelengths=(D_LINE,))


@register("singlet_stop_front", "Stop shift: aperture 30 mm in front of the lens", "Singlets",
          "Moving the stop changes which part of the lens each field uses, so coma and "
          "distortion change while the on-axis spherical aberration does not.",
          note="Compare with the same lens with the stop on the lens (meniscus entry).")
def _():
    return make([dict(radius=INF, thickness=30, is_stop=True),
                 dict(radius=60, thickness=4, material=BK7),
                 dict(radius=150, thickness=170), dict()], epd=20, fields=(0, 8))


@register("ball_lens_15", "Ball lens, n = 1.5 (D = 10 mm)", "Singlets",
          "A sphere focuses at f = nD / (4(n-1)) measured from its centre. For n = 1.5 the focus "
          "is outside the ball (back focal distance D/4 = 2.5 mm).",
          note="A standard way to couple light into a fibre or onto a detector.")
def _():
    return make([dict(radius=5, thickness=10, material=IdealMaterial(n=1.5), is_stop=True),
                 dict(radius=-5, thickness=2.5), dict()], epd=2, fields=(0,), wavelengths=(D_LINE,))


@register("ball_lens_20", "Ball lens, n = 2: focus on the back surface", "Singlets",
          "For n = 2 the focal point lies exactly on the rear surface of the sphere (f = D), "
          "the principle behind high-index microsphere lenses.")
def _():
    return make([dict(radius=5, thickness=10, material=IdealMaterial(n=2.0), is_stop=True),
                 dict(radius=-5, thickness=0.0), dict()], epd=2, fields=(0,), wavelengths=(D_LINE,),
                focus=False)


@register("relay_1to1", "Unit-magnification imaging, 2f–2f (single lens)", "Imaging",
          "Object and image at twice the focal length: magnification -1. The image is inverted "
          "and the field blur grows with object height (field curvature + coma).",
          note="Fields are object heights in mm.")
def _():
    return make([dict(radius=52, thickness=5, material=BK7, is_stop=True),
                 dict(radius=-52, thickness=100), dict()], epd=15, fields=(0, 5, 10),
                field_type="object_height", object_distance=100, focus=True)


@register("relay_4f", "4f relay with a Fourier plane (two plano-convex lenses)", "Imaging",
          "Two lenses a distance 2f apart: the plane between them holds the Fourier transform of "
          "the object, the output is an inverted copy: the basis of spatial filtering.",
          note="Object heights in mm; the middle space is collimated.")
def _():
    return make([dict(radius=INF, thickness=5, material=BK7),
                 dict(radius=-R_PC, thickness=2 * F100 - 5, is_stop=True),
                 dict(radius=R_PC, thickness=5, material=BK7),
                 dict(radius=INF, thickness=F100 - 5 + 0.0), dict()],
                epd=12, fields=(0, 2, 4), field_type="object_height", object_distance=F100 - 0.0,
                focus=False)
