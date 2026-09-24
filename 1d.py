# %%
from optiland.fileio import load_optiland_file, save_optiland_file
from optiland.samples.microscopes import UVReflectingMicroscope

system = UVReflectingMicroscope()

_ = system.draw()

# %%
save_optiland_file(system, "uv_reflecting_microscope.json")

new_system = load_optiland_file("uv_reflecting_microscope.json")

_ = new_system.draw()

# %%
