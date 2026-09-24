# %%
import matplotlib.pyplot as plt
import numpy as np

from optiland.analysis import RayFan, RmsSpotSizeVsField, SpotDiagram
from optiland.diagnostics import check_system
from optiland.optic import Optic

WAVELENGTHS = (0.4861, 0.5876, 0.6563)  # F, d, C
EPD = 20.0
HALF_FOV = 2.0


def apply_system_spec(lens: Optic) -> Optic:
    """Apply the aperture, fields and wavelengths from the requirements."""
    lens.set_aperture(aperture_type="EPD", value=EPD)
    lens.fields.set_type("angle")
    for y in (0.0, 0.7 * HALF_FOV, HALF_FOV):
        lens.fields.add(y=y)
    for value in WAVELENGTHS:
        lens.wavelengths.add(value=value, is_primary=(value == 0.5876))
    return lens


def rms_by_field(lens: Optic) -> list[float]:
    """Polychromatic RMS spot radius per field, in microns."""
    spot = SpotDiagram(lens)
    return [
        1000.0 * float(np.mean([float(w) for w in field]))
        for field in spot.rms_spot_radius()
    ]

# %%
singlet = Optic(name="f/5 Singlet (baseline)")
singlet.surfaces.add(index=0, thickness=np.inf)                                   # object
singlet.surfaces.add(index=1, radius=51.68, thickness=8.0,
                     material="N-BK7", is_stop=True)                              # front
singlet.surfaces.add(index=2, radius=np.inf, thickness=95.0)                      # back
singlet.surfaces.add(index=3)                                                     # image
apply_system_spec(singlet)

# Before tracing anything, check the system is fully specified.
check_system(singlet)

# %%
singlet.updater.image_solve()
print(f"EFL:  {float(singlet.paraxial.f2()):.2f} mm")
print(f"f/#:  {float(singlet.paraxial.FNO()):.2f}")
singlet.draw(num_rays=7)

# %%
print("Singlet RMS spot radius by field (um):")
for y, r in zip((0.0, 1.4, 2.0), rms_by_field(singlet)):
    print(f"  {y:4.1f} deg : {r:7.2f}")

# %%
SpotDiagram(singlet).view()

# %%
def build_doublet(r1=61.0, r2=-44.0, r3=-129.0, back=95.0) -> Optic:
    lens = Optic(name="Achromatic Doublet, f/5, EFL 100 mm")
    lens.surfaces.add(index=0, thickness=np.inf)                                  # object
    lens.surfaces.add(index=1, radius=r1, thickness=8.0,
                      material="N-BK7", is_stop=True)                             # crown
    lens.surfaces.add(index=2, radius=r2, thickness=3.0, material="N-SF5")        # cement
    lens.surfaces.add(index=3, radius=r3, thickness=back)                         # flint back
    lens.surfaces.add(index=4)                                                    # image
    return apply_system_spec(lens)


lens = build_doublet()
lens.updater.image_solve()
print(f"EFL:  {float(lens.paraxial.f2()):.2f} mm")
print(f"f/#:  {float(lens.paraxial.FNO()):.2f}")
lens.draw(num_rays=7)

# %%
print("Doublet RMS spot radius by field (um):")
for y, r in zip((0.0, 1.4, 2.0), rms_by_field(lens)):
    print(f"  {y:4.1f} deg : {r:7.2f}")

# %%
SpotDiagram(lens).view()

# %%
RayFan(lens).view()

# %%
RmsSpotSizeVsField(lens, num_fields=16).view()

# %%
from optiland.optimization import OptimizationProblem, OptimizerGeneric

problem = OptimizationProblem()

# 1. Variables: the three radii.
for surface_number in (1, 2, 3):
    problem.add_variable(lens, "radius", surface_number=surface_number)

# 2. Operands: hold the focal length, minimize the polychromatic spot.
problem.add_operand("f2", target=100.0, weight=10.0, input_data={"optic": lens})
for Hy in (0.0, 0.7, 1.0):
    for wavelength in WAVELENGTHS:
        problem.add_operand(
            "rms_spot_size",
            target=0.0,
            weight=1.0,
            input_data={
                "optic": lens,
                "Hx": 0.0,
                "Hy": Hy,
                "num_rings": 6,
                "wavelength": wavelength,
                "surface_number": -1,  # the image surface
            },
        )

print(f"Merit function before: {float(problem.sum_squared()):.6f}")

# %%
OptimizerGeneric(problem).optimize(maxiter=200)
lens.updater.image_solve()  # optimization moved the focus; refocus the image plane

print(f"Merit function after:  {float(problem.sum_squared()):.6f}")
print(f"EFL: {float(lens.paraxial.f2()):.3f} mm")
print("Radii:", [round(float(lens.surfaces.radii[i]), 3) for i in (1, 2, 3)])

# %%
print("Optimized RMS spot radius by field (um):")
for y, r in zip((0.0, 1.4, 2.0), rms_by_field(lens)):
    print(f"  {y:4.1f} deg : {r:7.2f}")

# %%
SpotDiagram(lens).view()

# %%
from optiland.tolerancing import RangeSampler, SensitivityAnalysis, Tolerancing

tolerancing = Tolerancing(lens)

r1 = float(lens.surfaces.radii[1])
tolerancing.add_perturbation(
    "radius", RangeSampler(start=r1 - 0.5, end=r1 + 0.5, steps=21), surface_number=1
)
tolerancing.add_perturbation(
    "thickness", RangeSampler(start=7.9, end=8.1, steps=21), surface_number=1
)
tolerancing.add_perturbation(
    "tilt", RangeSampler(start=-0.002, end=0.002, steps=21), surface_number=1, axis="x"
)

tolerancing.add_operand("f2", {"optic": lens})
tolerancing.add_operand(
    "rms_spot_size",
    {
        "optic": lens,
        "surface_number": -1,
        "Hx": 0.0,
        "Hy": 0.0,
        "wavelength": 0.5876,
        "num_rays": 6,
    },
    target=0.0,
)

sensitivity = SensitivityAnalysis(tolerancing)
sensitivity.run()
sensitivity.view()

# %%
from optiland.tolerancing.monte_carlo import MonteCarlo
from optiland.tolerancing.perturbation import DistributionSampler

mc_tolerancing = Tolerancing(lens)

for surface_number in (1, 2, 3):
    # Radius: 0.1% of nominal, 1-sigma
    nominal = float(lens.surfaces.radii[surface_number])
    mc_tolerancing.add_perturbation(
        "radius",
        DistributionSampler("normal", loc=nominal, scale=abs(nominal) * 0.001),
        surface_number=surface_number,
    )
    # Element tilt: 1 arcmin, 1-sigma (radians)
    for axis in ("x", "y"):
        mc_tolerancing.add_perturbation(
            "tilt",
            DistributionSampler("normal", loc=0.0, scale=0.0003),
            surface_number=surface_number,
            axis=axis,
        )

mc_tolerancing.add_operand(
    "rms_spot_size",
    {
        "optic": lens,
        "surface_number": -1,
        "Hx": 0.0,
        "Hy": 0.0,
        "wavelength": 0.5876,
        "num_rays": 6,
    },
    target=0.0,
)

mc = MonteCarlo(mc_tolerancing)
mc.run(num_iterations=100)
mc.view_histogram()

# %%
results = mc.get_results()
results.describe()

# %%
from optiland.prescription import Prescription

Prescription(lens).view()

# %%
