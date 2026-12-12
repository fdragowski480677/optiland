# %%
import os

from optiland.samples.objectives import CookeTriplet

lens = CookeTriplet()

# %%
# draw3D opens an interactive VTK window; without a display (SSH, WSL without WSLg, CI)
# fall back to the 2D layout and save it instead of hanging.
if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
    lens.draw3D()
else:
    fig, ax = lens.draw(show=False)
    fig.savefig("cooke_triplet.png", dpi=120)
    print("no display: saved cooke_triplet.png")
