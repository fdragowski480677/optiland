# %%
import numpy as np

from optiland import optic

# %%
singlet = optic.Optic()

singlet.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
singlet.surfaces.add(index=1, radius=20, thickness=7, is_stop=True, material="N-SF11")
singlet.surfaces.add(index=2, radius=np.inf, thickness=18)
singlet.surfaces.add(index=3)

singlet.set_aperture(aperture_type="EPD", value=25)

singlet.fields.set_type(field_type="angle")
singlet.fields.add(y=0)

singlet.wavelengths.add(value=0.5, is_primary=True)

singlet.draw(num_rays=20)

# %%
lens = optic.Optic()

lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
lens.surfaces.add(index=1, thickness=7, radius=20, is_stop=True, material="N-SF11")
lens.surfaces.add(index=2, radius=np.inf, thickness=18)
lens.surfaces.add(index=3)

lens.set_aperture(aperture_type="EPD", value=25)

lens.fields.set_type(field_type="angle")
lens.fields.add(y=0)

lens.wavelengths.add(value=0.5, is_primary=True)

# %%
from optiland.diagnostics import check_system

report = check_system(lens)
report

# %%
lens.draw(num_rays=10)

# %%
lens.draw3D()
