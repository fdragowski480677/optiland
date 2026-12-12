"""Figure for one gallery system: layout, spot diagrams, and a metrics strip."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from .core import _spot_rms_um, analyse

COLORS = ["#4C9BE8", "#3DD68C", "#F2545B", "#F5B841", "#B28DFF"]


def render(spec, o, path, num_rays=7):
    m = analyse(o)
    nf = len(o.fields.fields)
    ncol = max(nf, 1)
    fig = plt.figure(figsize=(max(10, 2.6 * ncol + 1), 7.2), facecolor="white")
    gs = fig.add_gridspec(2, ncol, height_ratios=[1.35, 1], hspace=0.28, wspace=0.25)
    ax = fig.add_subplot(gs[0, :])
    try:
        o.draw(num_rays=num_rays, show=False, ax=ax, title="")
    except Exception as exc:                       # drawing must never block the metrics
        ax.text(0.5, 0.5, f"layout not drawn: {exc}", ha="center")
    ax.set_title(f"{spec.title}", fontsize=13, fontweight="bold", loc="left")

    wls = [float(w.value) for w in o.wavelengths.wavelengths]
    primary = float(o.wavelengths.primary_wavelength.value)
    hmax = max([abs(float(f.y)) for f in o.fields.fields] + [1e-12])
    lim = 0.0
    spots = []
    for f in o.fields.fields:
        per = []
        _, _, ref = _spot_rms_um(o, float(f.y) / hmax, primary)
        for wl in wls:
            _, xy, _ = _spot_rms_um(o, float(f.y) / hmax, wl, ref=ref)
            per.append((wl, xy))
            if xy is not None:
                lim = max(lim, np.nanpercentile(np.hypot(*xy), 99))
        spots.append(per)
    lim = max(lim * 1.15, 1.5 * m["airy_um"] if np.isfinite(m["airy_um"]) else 1.0, 1e-3)
    for k, (f, per) in enumerate(zip(o.fields.fields, spots)):
        a = fig.add_subplot(gs[1, k])
        for ci, (wl, xy) in enumerate(per):
            if xy is not None:
                a.scatter(xy[0], xy[1], s=4, color=COLORS[ci % len(COLORS)], label=f"{wl*1e3:.0f} nm", alpha=0.8)
        if np.isfinite(m["airy_um"]):
            a.add_patch(plt.Circle((0, 0), m["airy_um"], fill=False, ls="--", lw=1, color="0.35"))
        a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect("equal")
        a.set_title(f"field {float(f.y):g}\nRMS {m['rms_um'][k]:.3g} µm", fontsize=9)
        a.tick_params(labelsize=7); a.grid(alpha=0.25)
        if k == 0:
            a.set_ylabel("µm"); a.legend(fontsize=6, loc="upper right", markerscale=2)
    info = (f"f = {m['efl']:.4g} mm   f/# = {m['fno']:.3g}   EPD = {m['epd']:.4g} mm   "
            f"Airy radius = {m['airy_um']:.3g} µm (dashed)   primary λ = {primary*1e3:.0f} nm")
    fig.text(0.01, 0.005, info, fontsize=8, color="0.25")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return m
