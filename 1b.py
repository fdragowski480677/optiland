# %%
from optiland.samples.objectives import CookeTriplet

lens = CookeTriplet()
lens.draw()

# %%
print(f"Front focal length: {lens.paraxial.f1():.1f} mm")
print(f"Focal length: {lens.paraxial.f2():.1f} mm")
print(f"Front focal point: {lens.paraxial.F1():.1f} mm")
print(f"Back focal point: {lens.paraxial.F2():.1f} mm")
print(f"Front principal plane: {lens.paraxial.P1():.1f} mm")
print(f"Back principal plane: {lens.paraxial.P2():.1f} mm")
print(f"Front nodal plane: {lens.paraxial.N1():.1f} mm")
print(f"Back nodal plane: {lens.paraxial.N2():.1f} mm")

# %%
print(f"Entrance pupil diameter: {lens.paraxial.EPD():.1f} mm")
print(f"Exit pupil diameter: {lens.paraxial.XPD():.1f} mm")

# %%
print(f"Entrance pupil position: {lens.paraxial.EPL():.1f} mm")
print(f"Exit pupil position: {lens.paraxial.XPL():.1f} mm")

# %%
print(f"Image-space F-Number: {lens.paraxial.FNO():.1f}")
print(f"Magnification: {lens.paraxial.magnification():.1f}")
print(f"Invariant: {lens.paraxial.invariant():.3f}")

# %%
print("Marginal Ray: ")

ya, ua = lens.paraxial.marginal_ray()
for k in range(len(ya)):
    print(f"\tSurface {k}: y = {ya[k, 0]:.3f}, u = {ua[k, 0]:.3f}")

# %%
print("Chief Ray: ")

yb, ub = lens.paraxial.chief_ray()
for k in range(len(yb)):
    print(f"\tSurface {k}: y = {yb[k, 0]:.3f}, u = {ub[k, 0]:.3f}")

# %%
from optiland.prescription import Prescription
from optiland.samples.objectives import CookeTriplet

lens = CookeTriplet()

p = Prescription(lens)
p.view()

# %%
doc = p.build()

print("Document title  :", doc.title)
print("Generated at    :", doc.generated_at)
print("Number of sections:", len(doc.sections))

for section in doc.sections:
    print(f"  Section: {section.title!r}")

# %%
first_order_section = doc.sections[1]
print(f"Section: {first_order_section.title}")
for block in first_order_section.blocks:
    if hasattr(block, "rows"):
        for label, value in block.rows:
            print(f" {label}: {value}")

# %%
p.save("cooke_triplet.txt")

with open("cooke_triplet.txt", "r", encoding="utf-8") as f:
    content = f.read()

print(content[:800])

# %%
try:
    p.save("cooke_triplet.pdf")
    print("PDF saved to cooke_triplet.pdf")
except ImportError:
    print("reportlab not installed — skipping PDF export.")
    print("Install with: pip install reportlab")

# %%
from optiland.prescription import (
    FirstOrderSection,
    SurfaceGeometryTableSection,
    SystemOverviewSection,
)


p_minimal = Prescription(
    lens,
    sections=[SystemOverviewSection(), FirstOrderSection(), SurfaceGeometryTableSection()],
)
p_minimal.view()

# %%
from optiland.optic import Optic

doublet = Optic(name="Achromatic Doublet f/4")
doublet.surfaces.add(index=0, radius=float("inf"), thickness=float("inf"))
doublet.surfaces.add(index=1, radius=61.5, thickness=6.0, material="N-BK7", is_stop=True)
doublet.surfaces.add(index=2, radius=-44.6, thickness=2.5, material="N-F2")
doublet.surfaces.add(index=3, radius=-129.0, thickness=0.0)
doublet.surfaces.add(index=4)  # image plane
doublet.set_aperture(aperture_type="EPD", value=25.0)
doublet.fields.set_type("angle")
doublet.fields.add(y=0.0)
doublet.wavelengths.add(value=0.4861)
doublet.wavelengths.add(value=0.5876, is_primary=True)
doublet.wavelengths.add(value=0.6563)
doublet.updater.image_solve()

Prescription(doublet).view()

# %%
doc = Prescription(doublet).build()
fo_section = doc.sections[1]

print(f"Section: {fo_section.title}")
for block in fo_section.blocks:
    if hasattr(block, "rows"):
        for label, value in block.rows:
            print(f"  {label:30s}: {value}")

# %%
