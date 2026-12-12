# optiland sandbox

Tutorial scripts for [optiland](https://github.com/HarrisonKramer/optiland) plus a **gallery of 58 optical and
electrodynamic systems**, each with a figure, the physics it shows and numbers checked against closed-form
results.

![gallery overview](docs/gallery/schmidt_camera.png)

## Setup

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## The gallery

```bash
python -m gallery.run --list              # all systems
python -m gallery.run                     # rebuild docs/gallery/*.png, metrics.csv and CATALOG.md (~1.5 min)
python -m gallery.run --only newtonian "Electrodynamics"      # by key or category
python -m pytest                          # 70+ checks of the physics
```

Browse **[docs/gallery/CATALOG.md](docs/gallery/CATALOG.md)** for every system with its figure and explanation.

| category | systems |
|---|---|
| Singlets (9) | plano-convex both ways round, f/2 spherical aberration, bi-convex, meniscus, hyperbolic lens with zero spherical aberration, stop shift, two ball lenses |
| Imaging (2) | 2f–2f unit magnification, 4f relay with a Fourier plane |
| Doublets & triplets (4) | cemented achromat, telescope doublet, even asphere, Cooke triplet |
| Photographic (9) | Tessar, Heliar, Double Gauss, Petzval, telephoto, reverse telephoto, wide-angle 100°, 170° fisheye-type, 120° projection lens |
| Telescopes (9) | Keplerian, Galilean, beam expander, Newtonian, Cassegrain, Schmidt camera, triplet refractor, 48-inch objective, Hubble (Ritchey–Chrétien) |
| Microscopes, eyepieces, specialised (8) | 20× and 60× objectives, UV reflecting objective, Erfle eyepiece, 248 nm lithography lens, 10.6 µm triplet, Navarro eye, field corrector |
| Dispersion (4) | BK7 and SF11 prisms at minimum deviation, grating spectrometer, grating resolving power |
| Electrodynamics (13) | Fresnel/Brewster/TIR, anti-reflection coatings, Bragg mirror, Fabry–Perot filter, frustrated TIR, surface plasmon resonance, Gaussian beam + Gouy phase, Airy pattern, double slit, Talbot effect, polarisation + Poincaré sphere, slab waveguide, resonator stability |

Ray-traced systems are analysed with real rays (RMS spot per field, three wavelengths, Airy radius); the wave and
thin-film figures use the angular-spectrum propagator and the transfer-matrix solver of optiland and are asserted
against the closed form (Brewster angle, critical angle, Airy first zero, Talbot distance, Rayleigh range,
quarter-wave reflectance, slab cutoffs, …); the full list is in `tests/test_gallery.py`.

### Adding a system

```python
# gallery/lenses.py
@register("my_lens", "My lens", "Singlets", "One sentence on the physics it shows.")
def _():
    return make([dict(radius=50, thickness=5, material="N-BK7", is_stop=True),
                 dict(radius=INF, thickness=95), dict()], epd=20, fields=(0, 3))
```

`make()` adds the object surface and puts the image at the paraxial focus; for folded or tilted layouts give each
surface absolute `x`, `y`, `z` and `rx`, and `focus=False`. Remember that in optiland `material` is the medium
**after** the surface.

Constants found by optimisation (afocal spacings, the Schmidt corrector coefficient) are reproduced by
`python -m gallery.tune`.

## Tutorial scripts

`1a.py` – `1e.py` follow the optiland tutorial (singlet, paraxial data, glass catalogue, drawing, aberrations);
`1_over_f.py` is a larger exercise that ends with importing a Thorlabs `.zar` lens file (the file itself is not in
the repository). `hello_world.py` draws the Cooke triplet in 3D, or saves a 2D picture when there is no display.

## Known issues

* `optiland.thin_film.ThinFilmStack` returns a different reflectance than an independent transfer-matrix
  calculation when an **absorbing film** lies on an **evanescent substrate** (e.g. a gold film in a
  Kretschmann geometry beyond the substrate's critical angle). Lossless stacks and propagating substrates agree to
  1e-9 (`test_own_tmm_agrees_with_library_when_it_should`), so the surface-plasmon figure uses
  `gallery.emwave.tmm_reflectance`, which picks the decaying branch of k_z explicitly.
* Paraxial first-order data (`f2()` etc.) can be unavailable for some decentred/tilted layouts; `analyse()` then
  reports NaN for the focal length and the figures still show the real-ray spots.
