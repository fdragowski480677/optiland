"""Build every registered system: figures, metrics table and the catalogue."""
from __future__ import annotations

import argparse
import csv
import importlib
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")

from .core import REGISTRY
from .render import render

MODULES = ["lenses", "telescopes", "objectives", "spectral", "emwave"]


def load_all():
    for m in MODULES:
        try:
            importlib.import_module(f"gallery.{m}")
        except ModuleNotFoundError as exc:
            if exc.name != f"gallery.{m}":
                raise


def _shrink(path):
    """256-colour palette + zlib optimisation: ~3x smaller PNGs, visually identical for plots."""
    from PIL import Image
    im = Image.open(path).convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    im.save(path, optimize=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", help="keys (or category names) to build")
    ap.add_argument("--out", default="docs/gallery")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    load_all()
    specs = [s for s in REGISTRY.values()
             if not a.only or s.key in a.only or s.category in a.only]
    if a.list:
        for s in specs:
            print(f"{s.category:12s} {s.key:28s} {s.title}")
        return
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for s in specs:
        t0 = time.time()
        try:
            if s.kind == "figure":
                fig, checks = s.build()
                fig.savefig(os.path.join(a.out, f"{s.key}.png"), dpi=110, bbox_inches="tight")
                import matplotlib.pyplot as plt
                plt.close(fig)
                _shrink(os.path.join(a.out, f"{s.key}.png"))
                m = {"checks": checks}
                rows.append((s, m, time.time() - t0, ""))
                txt = "; ".join(f"{k}: {v[0]:.5g} vs {v[1]:.5g}" for k, v in checks.items())
                print(f"ok   {s.key:28s} {txt}  ({time.time()-t0:.1f}s)")
                continue
            o = s.build()
            m = render(s, o, os.path.join(a.out, f"{s.key}.png"))
            _shrink(os.path.join(a.out, f"{s.key}.png"))
            rows.append((s, m, time.time() - t0, ""))
            print(f"ok   {s.key:28s} f={m['efl']:.4g} rms={['%.3g' % v for v in m['rms_um']]} um  ({time.time()-t0:.1f}s)")
        except Exception as exc:                         # report and keep going
            rows.append((s, None, time.time() - t0, repr(exc)))
            print(f"FAIL {s.key:28s} {exc!r}")
    with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "category", "title", "efl_mm", "fno", "epd_mm", "airy_um", "fields", "rms_um", "error"])
        for s, m, _, err in rows:
            if m and "checks" in m:
                w.writerow([s.key, s.category, s.title, "", "", "", "", "",
                            "; ".join(f"{k}={v[0]:.6g}(analytic {v[1]:.6g})" for k, v in m["checks"].items()), ""])
            elif m:
                w.writerow([s.key, s.category, s.title, f"{m['efl']:.6g}", f"{m['fno']:.4g}", f"{m['epd']:.4g}",
                            f"{m['airy_um']:.4g}", " ".join(f"{v:g}" for v in m["fields"]),
                            " ".join(f"{v:.4g}" for v in m["rms_um"]), ""])
            else:
                w.writerow([s.key, s.category, s.title, "", "", "", "", "", "", err])
    from .catalog import write
    write(rows, os.path.join(a.out, "CATALOG.md"))
    return rows


if __name__ == "__main__":
    main()
