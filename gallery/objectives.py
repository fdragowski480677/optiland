"""Classic photographic, microscope, telescope, infrared and eye designs.

The prescriptions come from optiland's ``samples`` package; what this module adds is the
physics each design illustrates and a uniform analysis (spots, f/#, Airy limit).
"""
from importlib import import_module

from .core import REGISTRY, Spec

# (key, title, category, module, class, concept)
CATALOGUE = [
    ("achromat_cemented", "Cemented achromatic doublet", "Doublets & triplets", "simple", "CementedAchromat",
     "A crown/flint pair brings two wavelengths to the same focus and, with the right radii, "
     "cancels spherical aberration: the secondary spectrum remains."),
    ("telescope_doublet", "Telescope doublet objective", "Doublets & triplets", "simple", "TelescopeDoublet",
     "A Fraunhofer-type crown-in-front doublet: corrects chromatic and spherical aberration "
     "for the small field of a refracting telescope."),
    ("aspheric_sample", "Even-asphere singlet", "Doublets & triplets", "simple", "AsphericSinglet",
     "Higher-order aspheric terms r⁴, r⁶ … reshape the wavefront so one element can replace a "
     "doublet at a single wavelength."),
    ("cooke_triplet", "Cooke triplet", "Doublets & triplets", "objectives", "CookeTriplet",
     "Positive–negative–positive: seven Seidel sums can be zeroed with the six curvatures, "
     "three spacings and three glasses, the minimal anastigmat (Taylor, 1893)."),
    ("tessar", "Tessar", "Photographic", "objectives", "TessarLens",
     "A Cooke triplet whose rear element is cemented: the extra surface corrects higher-order "
     "zonal spherical aberration, still the basis of many compact cameras."),
    ("heliar", "Heliar", "Photographic", "objectives", "HeliarLens",
     "A near-symmetric Cooke-triplet derivative (Voigtländer, 1900) with cemented groups, "
     "corrected for high resolution over a moderate field (f/5)."),
    ("double_gauss", "Double Gauss", "Photographic", "objectives", "DoubleGauss",
     "Near-symmetric about the stop, so coma, distortion and lateral colour cancel by symmetry: "
     "the standard fast normal lens (f/2 and brighter)."),
    ("petzval", "Petzval portrait lens", "Photographic", "objectives", "PetzvalLens",
     "A Petzval-type design at f/1.4: the two-group construction gives excellent on-axis sharpness "
     "but a strong Petzval sum (field curvature), so the blur grows quickly off axis."),
    ("telephoto", "Telephoto", "Photographic", "objectives", "Telephoto",
     "A positive front group and a negative rear group make the focal length longer than the "
     "tube: telephoto ratio < 1."),
    ("reverse_telephoto", "Reverse telephoto (retrofocus)", "Photographic", "objectives", "ReverseTelephoto",
     "Negative group first gives a back focal length longer than f, needed to clear the mirror of "
     "an SLR with a wide-angle lens."),
    ("wide_angle_100", "Wide-angle lens, 100° field", "Photographic", "objectives", "WideAngle100FOV",
     "At half-fields up to 50° distortion, lateral colour and oblique aberrations dominate the "
     "design, which therefore needs many elements."),
    ("fisheye_170", "Fisheye-type lens, 170° field", "Photographic", "objectives", "WideAngle170FOV",
     "Above 160° the rectilinear mapping y = f·tan θ is impossible (tan θ diverges at 90°), so "
     "strong distortion is inherent; this f/1.8 design images 170° onto the sensor."),
    ("projection_120", "Projection lens, 120° field", "Photographic", "objectives", "ProjectionLens120FOV",
     "An ultra-wide-field design for projection or imaging onto a flat sensor."),
    ("triplet_telescope", "Triplet telescope objective", "Telescopes (refractors)", "objectives",
     "TripletTelescopeObjective", "Three elements with extra-low-dispersion glass suppress the "
     "secondary spectrum of a doublet: an apochromat."),
    ("objective_48in", "Large (48-inch) telescope objective", "Telescopes (refractors)", "objectives",
     "TelescopeObjective48Inch", "A long-focus (f ≈ 48 in the prescription's units) refracting objective, where "
     "the secondary spectrum and zonal aberrations of a few glass elements set the limit."),
    ("hubble", "Hubble Space Telescope (Ritchey–Chrétien)", "Telescopes (reflectors)", "telescopes",
     "HubbleTelescope", "Both mirrors are hyperboloids, cancelling spherical aberration and "
     "coma together: the standard research-telescope form."),
    ("microscope_20x", "Microscope 20×", "Microscopes & eyepieces", "microscopes", "Microscope20x",
     "A high-NA objective: the diffraction limit (Airy radius 0.61 λ / NA) is only reached with "
     "very small residual wavefront error."),
    ("objective_60x", "Objective 60×", "Microscopes & eyepieces", "microscopes", "Objective60x",
     "Higher magnification and NA shrink the Airy disc and tighten every aberration tolerance."),
    ("microscope_uv", "UV reflecting microscope", "Microscopes & eyepieces", "microscopes",
     "UVReflectingMicroscope", "A 53× reflecting objective designed for 270 nm: mirrors have no chromatic aberration "
     "and UV-transparent glass is scarce, so reflective designs are used in the deep UV."),
    ("erfle", "Erfle eyepiece", "Microscopes & eyepieces", "eyepieces", "EyepieceErfle",
     "A wide-field eyepiece with long eye relief (Erfle, US patent 1,479,229), used in "
     "binoculars and telescopes; the 20° half-field is the apparent field seen by the eye."),
    ("uv_lithography", "UV projection (lithography) lens", "Specialised", "lithography",
     "UVProjectionLens", "Wavelength-limited imaging: resolution ∝ λ/NA, which is why chips are "
     "patterned at 248/193 nm and now 13.5 nm."),
    ("infrared_triplet", "Infrared triplet (Ge/ZnSe-type)", "Specialised", "infrared", "InfraredTriplet",
     "An air-spaced triplet for 10.6 µm (CO₂ laser): the Airy disc is about 20× larger than in "
     "the visible, so the same blur in µm is a far better image."),
    ("eye_navarro", "Navarro wide-angle model eye", "Specialised", "miscellaneous", "NavarroWideAngleEye",
     "The Escudero-Sanz–Navarro schematic eye at 543 nm: aspheric cornea and lens image "
     "a field up to 60° onto the curved retina."),
    ("field_corrector", "Lens with field corrector", "Specialised", "objectives", "LensWithFieldCorrector",
     "A field-flattening element near the image cancels Petzval curvature without changing the "
     "focal length much."),
]


def _register_all():
    for key, title, cat, mod, cls, concept in CATALOGUE:
        def build(mod=mod, cls=cls):
            return getattr(import_module(f"optiland.samples.{mod}"), cls)()
        REGISTRY[key] = Spec(key, title, cat, concept, build,
                             note=f"Prescription: optiland.samples.{mod}.{cls}.")


_register_all()
