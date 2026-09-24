# %%
import matplotlib.pyplot as plt
import numpy as np

from optiland.materials import AbbeMaterial, AbbeMaterialE, IdealMaterial, Material

# %%
ideal_material = IdealMaterial(n=1.5, k=0)

wavelengths = [0.48, 0.55, 0.65]

for wavelength in wavelengths:
    print(f"Refractive Index at {wavelength} µm: {ideal_material.n(wavelength)}")
    print(
        f"Extinction Coefficient at {wavelength} µm: {ideal_material.k(wavelength)}",
        end="\n\n",
    )

# %%
abbe_buchdahl = AbbeMaterial(n=1.5, abbe=65.0, model="buchdahl")

abbe_poly = AbbeMaterial(n=1.5, abbe=65.0, model="polynomial")

abbe_e = AbbeMaterialE(n=1.5, abbe=65.0)

wavelengths = np.linspace(0.4, 0.75, 500)

n_buchdahl = abbe_buchdahl.n(wavelengths)
n_poly = abbe_poly.n(wavelengths)
n_e = abbe_e.n(wavelengths)

plt.figure(figsize=(10, 6))
plt.plot(wavelengths, n_buchdahl, label='Buchdahl (d-line: 587nm, F/C)', linestyle='-')
plt.plot(wavelengths, n_poly, label='Polynomial (Legacy)', linestyle='--')
plt.plot(wavelengths, n_e, label='Buchdahl (e-line: 546nm, F\'/C\')', linestyle='-.')

plt.xlabel("Wavelength (µm)")
plt.ylabel("Refractive Index")
plt.title("Comparison of Abbe Material Models (n=1.5, V=65.0)")
plt.legend()
plt.grid(alpha=0.25)
plt.show()

# %%
glass = Material("N-SF5")

n_sf5 = glass.n(wavelengths)

plt.plot(wavelengths, n_sf5, "C1")
plt.xlabel("Wavelength (µm)")
plt.ylabel("Refractive Index")
plt.title("Refractive Index of N-SF5 vs. Wavelength")
plt.grid(alpha=0.25)
plt.show()

# %%
DNA = Material("DNA")

wavelength = 0.26

# call `.item()` to get the value as a scalar
print(f"Refractive Index of DNA at {wavelength} µm: {DNA.n(wavelength).item():.5f}")

# %%
silver_chloride = Material("AgCl")
toluene = Material("toluene")

wavelength = 0.55

print(
    f"Refractive Index of AgCl at {wavelength} µm: {silver_chloride.n(wavelength).item():.5f}",
)
print(
    f"Refractive Index of toluene at {wavelength} µm: {toluene.n(wavelength).item():.5f}"
)

# %%
he = Material("He")

wavelength = 0.612

print(f"Refractive Index of He at {wavelength} µm: {he.n(wavelength).item():.7f}")

# %%
from optiland.materials import (
    MaterialCatalog,
    MaterialRegistry,
    MaterialSpec,
    MatchPolicy,
)

# %%
catalogs = MaterialCatalog.available()
print(f"{len(catalogs)} glass catalogs available:")
print(catalogs)

# %%
schott = MaterialCatalog("schott")
schott_glasses = schott.list()
print(f"Schott catalog: {len(schott_glasses)} glasses")
print("Firsrt 15:", schott_glasses[:15])

# %%
nbk7 = schott.get("N-BK7")
print(nbk7)
print(f"n at 587.6 nm (d-line): {nbk7.n(0.5876).item():.5f}")
print(f"n at 486.1 nm (F-line): {nbk7.n(0.4861).item():.5f}")
print(f"n at 656.3 nm (C-line): {nbk7.n(0.6563).item():.5f}")

# %%
results = schott.search("bk7", n=5)
print("Search 'bk7' in Schott:", results)

# %%
from optiland.materials import Material

# BEST: silent best match
mat_best = Material("N-BK7", catalog="schott", match_policy=MatchPolicy.BEST)
print("BEST  :", mat_best)

# STRICT: exact match only — raises ValueError if not found
mat_strict = Material("N-BK7", catalog="schott", match_policy=MatchPolicy.STRICT)
print("STRICT:", mat_strict)

# STRICT with a typo — will raise ValueError
try:
    bad = Material("N-BK77", catalog="schott", match_policy=MatchPolicy.STRICT)
except ValueError as exc:
    print("Caught expected error:", exc)

# %%
# Define a custom glass using Sellmeier-style tabulated data
custom_glass_data = {
    "REFERENCE": "Internal Lab, 2025",
    "DATA": [
        {
            "type": "tabulated n",
            "data": "0.40 1.535\n0.45 1.528\n0.50 1.523\n0.55 1.519\n0.60 1.516\n0.65 1.514\n0.70 1.512\n",
        }
    ],
}

registry = MaterialRegistry.instance()
registry.register("LabCrown-1", "internal", custom_glass_data)

# Retrieve from the custom catalog
lab_glass = MaterialCatalog("internal").get("LabCrown-1", match_policy=MatchPolicy.STRICT)
print(lab_glass)
print(f"n at 550 nm: {lab_glass.n(0.55).item():.4f}")

# %%
from optiland.optic import Optic

# Resolve materials deterministically via MaterialSpec
mat_crown = MaterialSpec(name="N-BK7", catalog="schott", match_policy=MatchPolicy.STRICT).to_material()
mat_flint = MaterialSpec(name="N-F2", catalog="schott", match_policy=MatchPolicy.STRICT).to_material()

# Build a cemented doublet
doublet = Optic(name="Cemented Doublet")
doublet.surfaces.add(index=0, radius=float("inf"), thickness=float("inf"))
doublet.surfaces.add(index=1, radius=61.5, thickness=6.0, material=mat_crown, is_stop=True)
doublet.surfaces.add(index=2, radius=-44.6, thickness=2.5, material=mat_flint)
doublet.surfaces.add(index=3, radius=-129.0, thickness=0.0)
doublet.surfaces.add(index=4)  # image plane
doublet.set_aperture(aperture_type="EPD", value=25.0)
doublet.fields.set_type("angle")
doublet.fields.add(y=0.0)
doublet.wavelengths.add(value=0.5876, is_primary=True)
doublet.updater.image_solve()

doublet.info()
print(f"\nEFL: {doublet.paraxial.f2():.2f} mm")

# %%
from optiland.materials import glasses_selection, get_nd_vd

# All Schott glasses valid across the visible spectrum
visible_schott = glasses_selection(0.4, 0.7, catalogs=["schott"])
print(f"Schott glasses valid from 400-700 nm: {len(visible_schott)}")
print("Sample:", visible_schott[:8])

# %%
# Filter to crown glasses: Vd > 50, nd between 1.45 and 1.70
crown_glasses = [
    g for g in visible_schott
    if (
        (nd_vd := get_nd_vd(g)) != (0, 0)  # skip glasses without SPECS data
        and 1.45 <= nd_vd[0] <= 1.70
        and nd_vd[1] > 50
    )
]
print(f"Crown glasses (nd 1.45-1.70, Vd > 50): {len(crown_glasses)}")
print(crown_glasses[:10])

# %%
from optiland.materials import plot_glass_map

# Plot the glass map for visible Schott glasses, highlighting the crowns
plot_glass_map(visible_schott, highlights=crown_glasses, title="Schott Glass Map (crowns highlighted)")

# %%
