"""Electrodynamics and wave optics: thin films, evanescent waves, beams, diffraction, modes.

Every figure returns ``checks``: {quantity: (simulated, analytic)}, so the numbers shown
are validated against closed-form results (see tests/test_gallery.py).
"""
import numpy as np
import matplotlib.pyplot as plt

from optiland.materials import IdealMaterial
from optiland.thin_film import ThinFilmStack

from .core import register

C = ["#2563eb", "#16a34a", "#dc2626", "#d97706", "#7c3aed"]


def _fig(*shape, size=(11, 4.2), title=None, **kw):
    fig, ax = plt.subplots(*shape, figsize=size, squeeze=False, **kw)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    return fig, ax.ravel()


def _arr(x):
    return np.asarray(x).ravel()


def _stack(n_in, n_sub, layers=(), k_sub=0.0):
    s = ThinFilmStack(IdealMaterial(n_in), IdealMaterial(*([n_sub] if not k_sub else [n_sub, k_sub])))
    for n, d_nm in layers:
        mat = IdealMaterial(n.real, n.imag) if isinstance(n, complex) else IdealMaterial(n)
        s.add_layer_nm(mat, d_nm)
    return s


def tmm_reflectance(n_list, d_nm, theta_deg, wavelength_nm, pol="p"):
    """Independent transfer-matrix reflectance (convention exp(-iωt), n = n + ik, k > 0).

    n_list = [incident, layers..., substrate]; d_nm = layer thicknesses. The decaying branch
    of kz is chosen explicitly in every medium, so evanescent substrates are handled even
    when the layers absorb (see the note of em_spr).
    """
    n = np.asarray(n_list, complex)
    k0 = 2 * np.pi / wavelength_nm
    kx = n[0].real * np.sin(np.radians(np.asarray(theta_deg, float)))[..., None]
    kz = np.sqrt(n ** 2 - kx ** 2 + 0j)
    kz = np.where(kz.imag < 0, -kz, kz)
    q = kz / n ** 2 if pol == "p" else kz                 # tilted admittance of the polarisation
    M = np.broadcast_to(np.eye(2, dtype=complex), kx.shape[:-1] + (2, 2)).copy()
    for j, d in enumerate(d_nm, start=1):
        ph = k0 * kz[..., j] * d
        c, s = np.cos(ph), np.sin(ph)
        L = np.empty_like(M)
        L[..., 0, 0], L[..., 0, 1] = c, -1j * s / q[..., j]
        L[..., 1, 0], L[..., 1, 1] = -1j * q[..., j] * s, c
        M = M @ L
    q0, qs = q[..., 0], q[..., -1]
    B = M[..., 0, 0] + M[..., 0, 1] * qs
    Cc = M[..., 1, 0] + M[..., 1, 1] * qs
    return np.abs((q0 * B - Cc) / (q0 * B + Cc)) ** 2


def _R(s, wl_nm, th_deg, pol):
    return _arr(s.reflectance_nm_deg(wl_nm, th_deg, polarization=pol))


# ─── Fresnel equations ───────────────────────────────────────────────────────

@register("em_fresnel", "Fresnel equations: Brewster angle and total internal reflection", "Electrodynamics",
          "Boundary conditions on E and H give r_s and r_p. p-polarised light is not reflected at "
          "tan θ_B = n2/n1; beyond sin θ_c = n2/n1 (going into the rarer medium) reflection is total "
          "and p and s acquire different phases: the Fresnel-rhomb retarder.",
          note="Computed with a transfer-matrix solver and checked against the closed forms.",
          kind="figure", tags=("polarisation", "boundary-conditions"))
def _():
    n = 1.5
    th = np.linspace(0, 89.9, 1800)
    s_in = _stack(1.0, n)
    Rs, Rp = _R(s_in, [550.0], th, "s"), _R(s_in, [550.0], th, "p")
    th_b = th[np.argmin(Rp)]
    s_out = _stack(n, 1.0)
    th2 = np.linspace(0, 89.99, 3600)
    Rs2, Rp2 = _R(s_out, [550.0], th2, "s"), _R(s_out, [550.0], th2, "p")
    th_c = th2[np.argmax(Rs2 > 1 - 1e-9)]
    # relative phase of r_p and r_s in total internal reflection
    rs = _arr(s_out.compute_rtRTA(0.55, np.radians(th2), "s")["r"])
    rp = _arr(s_out.compute_rtRTA(0.55, np.radians(th2), "p")["r"])
    delta = np.angle(-rs / rp)           # sign convention of the library's r_p; matches the closed form
    th_tir = np.linspace(np.degrees(np.arcsin(1 / n)) + 0.05, 89.9, 400)
    nn = 1 / n
    t = np.radians(th_tir)
    delta_an = 2 * np.arctan(np.cos(t) * np.sqrt(np.sin(t) ** 2 - nn ** 2) / np.sin(t) ** 2)
    i_max = np.argmin(np.abs(th2 - th_tir[np.argmax(delta_an)]))

    fig, ax = _fig(1, 3, title="Fresnel equations, n = 1.5")
    ax[0].plot(th, Rs, C[0], label="R_s"); ax[0].plot(th, Rp, C[2], label="R_p")
    ax[0].axvline(np.degrees(np.arctan(n)), color="0.5", ls="--", lw=1)
    ax[0].set(xlabel="angle of incidence (°)", ylabel="reflectance", title="air → glass: Brewster dip")
    ax[0].annotate(f"θ_B = {np.degrees(np.arctan(n)):.2f}°", (np.degrees(np.arctan(n)), 0.02),
                   (20, 0.25), arrowprops=dict(arrowstyle="->", color="0.4"))
    ax[1].plot(th2, Rs2, C[0], label="R_s"); ax[1].plot(th2, Rp2, C[2], label="R_p")
    ax[1].axvline(np.degrees(np.arcsin(1 / n)), color="0.5", ls="--", lw=1)
    ax[1].set(xlabel="angle of incidence (°)", title="glass → air: critical angle")
    ax[2].plot(th2[th2 > th_c], np.degrees(delta[th2 > th_c]), C[1], label="simulated")
    ax[2].plot(th_tir, np.degrees(delta_an), "k--", lw=1, label="2·atan[cosθ√(sin²θ−n²)/sin²θ]")
    ax[2].set(xlabel="angle of incidence (°)", ylabel="phase(r_p / r_s) (°)", title="phase in TIR")
    for a in ax:
        a.grid(alpha=0.25); a.legend(fontsize=8)
    fig.tight_layout()
    return fig, {"Brewster angle (deg)": (th_b, np.degrees(np.arctan(n))),
                 "critical angle (deg)": (th_c, np.degrees(np.arcsin(1 / n))),
                 "TIR phase difference at its maximum (deg)": (float(np.degrees(delta[i_max])),
                                                               float(np.degrees(delta_an.max())))}


# ─── anti-reflection coatings ────────────────────────────────────────────────

@register("em_ar_coating", "Anti-reflection coatings: bare glass, MgF₂ quarter-wave, two-layer V-coat",
          "Electrodynamics",
          "A film of index n_f and thickness λ/4n_f makes the two reflected waves interfere "
          "destructively; the reflection vanishes if n_f = √n_s. Two quarter-wave layers can reach "
          "zero for a real glass because n2 = n1·√n_s is available.",
          note="Glass n = 1.52; design wavelength 550 nm.", kind="figure", tags=("interference",))
def _():
    ns, l0 = 1.52, 550.0
    wl = np.linspace(400, 800, 400)
    bare = _stack(1.0, ns)
    mgf2 = _stack(1.0, ns, [(1.38, l0 / 4 / 1.38)])
    n2 = 1.38 * np.sqrt(ns)
    vcoat = _stack(1.0, ns, [(1.38, l0 / 4 / 1.38), (n2, l0 / 4 / n2)])
    fig, ax = _fig(1, 2, title="Anti-reflection coatings on glass (n = 1.52)")
    curves = {}
    for lab, st, c in (("bare glass", bare, "0.4"), ("MgF₂ λ/4", mgf2, C[0]),
                       (f"V-coat: 1.38 | {n2:.2f}, both λ/4", vcoat, C[2])):
        R = 100 * _R(st, wl, [0.0], "u")
        curves[lab] = R
        ax[0].plot(wl, R, color=c, label=lab)
    ax[0].set(xlabel="wavelength (nm)", ylabel="reflectance (%)", ylim=(0, 5))
    th = np.linspace(0, 80, 200)
    for lab, st, c in (("bare glass", bare, "0.4"), ("MgF₂ λ/4", mgf2, C[0]), ("V-coat", vcoat, C[2])):
        ax[1].plot(th, 100 * _R(st, [l0], th, "u"), color=c, label=lab)
    ax[1].set(xlabel="angle of incidence (°)", ylabel="reflectance at 550 nm (%)")
    for a in ax:
        a.grid(alpha=0.25); a.legend(fontsize=8)
    fig.tight_layout()
    i0 = np.argmin(np.abs(wl - l0))
    return fig, {"bare R at 550 nm": (curves["bare glass"][i0] / 100, ((ns - 1) / (ns + 1)) ** 2),
                 "MgF2 R at 550 nm": (curves["MgF₂ λ/4"][i0] / 100, ((1.38 ** 2 - ns) / (1.38 ** 2 + ns)) ** 2),
                 "V-coat R at 550 nm": (curves[f"V-coat: 1.38 | {n2:.2f}, both λ/4"][i0] / 100, 0.0)}


# ─── Bragg mirror ────────────────────────────────────────────────────────────

@register("em_bragg_mirror", "Dielectric Bragg mirror: reflectance grows as (n_H/n_L)^2N", "Electrodynamics",
          "Alternating quarter-wave layers of high (TiO₂) and low (SiO₂) index add the reflections "
          "in phase. The stop band is a one-dimensional photonic band gap of relative width "
          "(4/π) asin[(n_H − n_L)/(n_H + n_L)].",
          note="N = 2, 4, 8 periods on glass; design wavelength 550 nm.", kind="figure",
          tags=("photonic crystal", "interference"))
def _():
    nH, nL, ns, l0 = 2.35, 1.46, 1.52, 550.0
    wl = np.linspace(380, 900, 700)
    fig, ax = _fig(1, 2, title="Quarter-wave dielectric stack (HL)^N")
    checks = {}
    peaks = []
    for N, c in zip((2, 4, 8), (C[0], C[1], C[2])):
        layers = [(nH, l0 / 4 / nH), (nL, l0 / 4 / nL)] * N
        R = _R(_stack(1.0, ns, layers), wl, [0.0], "u")
        ax[0].plot(wl, 100 * R, color=c, label=f"N = {N}")
        Rpk = float(R[np.argmin(np.abs(wl - l0))])
        Y = (nH / nL) ** (2 * N) * ns
        checks[f"R_peak, N = {N}"] = (Rpk, ((1 - Y) / (1 + Y)) ** 2)
        peaks.append(Rpk)
    ax[0].set(xlabel="wavelength (nm)", ylabel="reflectance (%)")
    bw = 4 / np.pi * np.arcsin((nH - nL) / (nH + nL)) * l0
    ax[0].axvspan(l0 - bw / 2, l0 + bw / 2, color="0.85", zorder=0, label=f"band gap ≈ {bw:.0f} nm")
    # R_peak vs N
    Ns = np.arange(1, 11)
    Rn = [float(_R(_stack(1.0, ns, [(nH, l0 / 4 / nH), (nL, l0 / 4 / nL)] * N), [l0], [0.0], "u")[0]) for N in Ns]
    ax[1].semilogy(Ns, 1 - np.array(Rn), "o-", color=C[3], label="1 − R (simulated)")
    ax[1].set(xlabel="number of periods N", ylabel="1 − R at 550 nm")
    for a in ax:
        a.grid(alpha=0.25); a.legend(fontsize=8)
    fig.tight_layout()
    return fig, checks


# ─── Fabry–Perot band-pass filter ────────────────────────────────────────────

@register("em_bandpass_filter", "Fabry–Perot band-pass interference filter", "Electrodynamics",
          "Two Bragg mirrors around a half-wave spacer form a resonant cavity: the transmission "
          "is ≈ 1 only where the round-trip phase is a multiple of 2π, a passband a fraction of a "
          "nanometre wide inside the high-reflection stop band.",
          note="(HL)^k H · 2L · H (LH)^k with k = 3, 5 mirror periods between glass; "
               "the more mirror periods, the narrower the line (finesse).",
          kind="figure", tags=("interference", "cavity"))
def _():
    nH, nL, ng, l0 = 2.35, 1.46, 1.52, 550.0
    wl = np.linspace(500, 600, 3000)
    fig, ax = _fig(1, 2, title="Fabry–Perot filter: mirrors (HL)^k H, spacer L (λ/2), mirrors H (LH)^k")
    out = {}
    for k, c in zip((3, 5), (C[0], C[2])):
        mirror = [(nH, l0 / 4 / nH), (nL, l0 / 4 / nL)] * k + [(nH, l0 / 4 / nH)]
        stack = mirror + [(nL, l0 / 2 / nL)] + mirror[::-1]
        T = 1 - _R(_stack(ng, ng, stack), wl, [0.0], "u")
        ax[0].plot(wl, T, color=c, label=f"k = {k}")
        half = wl[T > T.max() / 2]
        out[k] = (T.max(), half.max() - half.min(), wl[np.argmax(T)])
    wl2 = np.linspace(380, 900, 1500)
    k = 3
    mirror = [(nH, l0 / 4 / nH), (nL, l0 / 4 / nL)] * k + [(nH, l0 / 4 / nH)]
    T2 = 1 - _R(_stack(ng, ng, mirror + [(nL, l0 / 2 / nL)] + mirror[::-1]), wl2, [0.0], "u")
    ax[1].plot(wl2, T2, color=C[0])
    ax[0].set(xlabel="wavelength (nm)", ylabel="transmittance", title="passband")
    ax[1].set(xlabel="wavelength (nm)", title="inside the stop band (k = 3)")
    for a in ax:
        a.grid(alpha=0.25)
    ax[0].legend(fontsize=8)
    ax[0].text(0.02, 0.55, "FWHM  k=3: %.2f nm\n          k=5: %.3f nm" % (out[3][1], out[5][1]),
               transform=ax[0].transAxes, fontsize=9)
    fig.tight_layout()
    return fig, {"peak transmittance (k=3)": (out[3][0], 1.0),
                 "peak position (nm, k=3)": (out[3][2], l0)}


# ─── frustrated total internal reflection ────────────────────────────────────

@register("em_frustrated_tir", "Frustrated total internal reflection: the evanescent wave tunnels", "Electrodynamics",
          "Beyond the critical angle the field in the rarer gap decays as exp(−κz), "
          "κ = k0 √(n² sin²θ − 1), yet if a second prism is brought within a few wavelengths, "
          "power tunnels across: the optical analogue of quantum-mechanical barrier penetration.",
          note="Two n = 1.5 prisms, 45° incidence, λ = 633 nm. Slope of ln T at large gaps → 2κ.",
          kind="figure", tags=("evanescent", "tunnelling"))
def _():
    n, th, lam = 1.5, 45.0, 633.0
    d = np.linspace(0, 1500, 600)
    Ts, Tp = [], []
    for dd in d:
        st = _stack(n, n, [(1.0, dd)]) if dd > 0 else _stack(n, n)
        Ts.append(1 - _R(st, [lam], [th], "s")[0]); Tp.append(1 - _R(st, [lam], [th], "p")[0])
    Ts, Tp = np.array(Ts), np.array(Tp)
    kappa = 2 * np.pi / lam * np.sqrt(n ** 2 * np.sin(np.radians(th)) ** 2 - 1)      # 1/nm
    sel = (d > 400) & (d < 900)
    slope = np.polyfit(d[sel], np.log(Ts[sel]), 1)[0]
    fig, ax = _fig(1, 2, title="Frustrated TIR across an air gap (n = 1.5, 45°, 633 nm)")
    ax[0].plot(d, Ts, C[0], label="T_s"); ax[0].plot(d, Tp, C[2], label="T_p")
    ax[0].set(xlabel="gap thickness (nm)", ylabel="transmittance")
    ax[1].semilogy(d, Ts, C[0], label="T_s"); ax[1].semilogy(d, Tp, C[2], label="T_p")
    ax[1].semilogy(d[sel], np.exp(np.polyval(np.polyfit(d[sel], np.log(Ts[sel]), 1), d[sel])), "k--",
                   lw=1, label=f"slope −2κ = {-2 * kappa * 1e3:.2f} /µm")
    ax[1].set(xlabel="gap thickness (nm)", ylabel="transmittance (log)", ylim=(1e-5, 1.5))
    for a in ax:
        a.grid(alpha=0.25); a.legend(fontsize=8)
    fig.tight_layout()
    return fig, {"decay rate 2κ (1/µm)": (-slope * 1e3, 2 * kappa * 1e3)}


# ─── surface plasmon resonance ───────────────────────────────────────────────

@register("em_spr", "Surface plasmon resonance (Kretschmann configuration)", "Electrodynamics",
          "p-polarised light in a prism couples through a thin gold film to a surface plasmon "
          "polariton when the in-plane wavevector n_p sinθ matches k_SPP = k0 Re√[ε_m ε_d/(ε_m+ε_d)]: "
          "a sharp dip in R_p at an angle that moves with the refractive index of the analyte.",
          note="BK7 prism (n = 1.515), 50 nm gold (ñ = 0.18 + 3.43i at 633 nm), water (n = 1.33) and a "
               "slightly different analyte (n = 1.34): the dip shifts, the principle of an SPR biosensor. "
               "Uses the gallery's own TMM (tmm_reflectance): optiland's thin_film returns a different "
               "R for an absorbing film on an evanescent substrate (see README, 'Known issues').",
          kind="figure", tags=("plasmon", "evanescent"))
def _():
    n_p, au, lam = 1.515, 0.18 + 3.43j, 633.0
    th = np.linspace(40, 80, 2000)
    fig, ax = _fig(1, 2, title="Kretschmann SPR: prism | 50 nm Au | analyte")
    dips = {}
    for nd, c in ((1.33, C[0]), (1.34, C[2])):
        Rp = tmm_reflectance([n_p, au, nd], [50.0], th, lam, "p")
        ax[0].plot(th, Rp, color=c, label=f"analyte n = {nd}")
        dips[nd] = th[np.argmin(Rp)]
    Rs = tmm_reflectance([n_p, au, 1.33], [50.0], th, lam, "s")
    ax[0].plot(th, Rs, "0.5", lw=1, label="R_s (no plasmon)")
    ax[0].set(xlabel="angle of incidence (°)", ylabel="reflectance"); ax[0].legend(fontsize=8)
    eps_m = au ** 2
    k_spp = lambda nd: np.real(np.sqrt(eps_m * nd ** 2 / (eps_m + nd ** 2)))
    th_an = np.degrees(np.arcsin(k_spp(1.33) / n_p))
    ax[0].axvline(th_an, color="k", ls=":", lw=1)
    ax[0].text(th_an + 0.3, 0.1, f"θ_SPP = {th_an:.2f}°\n(semi-infinite Au)", fontsize=8)
    ax[1].plot(dips.keys(), [dips[k] for k in dips], "o-", color=C[3])
    ax[1].set(xlabel="analyte refractive index", ylabel="dip angle (°)",
              title=f"sensitivity ≈ {(dips[1.34] - dips[1.33]) / 0.01:.0f} °/RIU")
    for a in ax:
        a.grid(alpha=0.25)
    fig.tight_layout()
    return fig, {"plasmon dip angle (deg)": (dips[1.33], th_an)}


# ─── wave optics with the angular-spectrum propagator ────────────────────────
# All lengths below are in millimetres.

def _field(data, dx, wl):
    from optiland.physical_optics import ScalarField
    return ScalarField(np.asarray(data, complex), dx, wl)


def _lens(field, f):
    """Thin-lens phase exp(-i k r² / 2f) applied to a ScalarField."""
    ny, nx = field.shape
    x = (np.arange(nx) - nx // 2) * field.dx
    y = (np.arange(ny) - ny // 2) * field.dy
    r2 = x[None, :] ** 2 + y[:, None] ** 2
    return _field(field.data * np.exp(-1j * np.pi * r2 / (field.wavelength * f)), field.dx, field.wavelength)


def _rms_width(intensity, x, axis=-1):
    """Beam radius w = 2σ from the second moment of the intensity along x."""
    prof = np.asarray(intensity).sum(axis=0 if axis == -1 else 1)
    prof = prof / prof.sum()
    mu = (prof * x).sum()
    return 2 * np.sqrt((prof * (x - mu) ** 2).sum())


@register("em_gaussian_beam", "Gaussian beam: Rayleigh range, Gouy phase and focusing by a lens", "Electrodynamics",
          "The paraxial wave equation has the exact solution w(z) = w0 √(1 + (z/z_R)²), "
          "z_R = π w0²/λ, with an extra on-axis phase atan(z/z_R) (Gouy). A lens of focal length f "
          "focuses a collimated beam of radius w to the waist w_f = λf/(πw).",
          note="Angular-spectrum propagation of a sampled field, compared with the closed forms. "
               "λ = 633 nm, w0 = 0.2 mm.", kind="figure", tags=("paraxial", "diffraction"))
def _():
    from optiland.physical_optics import gaussian_field
    lam, w0, n, dx = 633e-6, 0.2, 1024, 0.02
    zR = np.pi * w0 ** 2 / lam
    f0 = gaussian_field((n, n), dx, lam, w0)
    x = (np.arange(n) - n // 2) * dx
    zs = np.linspace(0, 3 * zR, 13)
    w_num, ph_num = [], []
    for z in zs:
        fz = f0.propagate(z)
        w_num.append(_rms_width(np.asarray(fz.intensity), x))
        ph_num.append(np.angle(fz.data[n // 2, n // 2]))
    w_num = np.array(w_num)
    w_an = w0 * np.sqrt(1 + (zs / zR) ** 2)
    k = 2 * np.pi / lam
    gouy_num = -np.unwrap(np.array(ph_num) - k * zs % (2 * np.pi)) if False else None
    ph_rel = np.unwrap(np.array(ph_num))
    gouy = np.arctan(zs / zR)
    # the library keeps the carrier phase k z; remove it (mod 2π) and compare with -Gouy
    resid = np.angle(np.exp(1j * (np.array(ph_num) - k * zs)))
    # lens focusing: collimated beam of radius w, thin lens f
    w, f, n2, dx2 = 0.6, 200.0, 1024, 0.005
    x2 = (np.arange(n2) - n2 // 2) * dx2
    g = gaussian_field((n2, n2), dx2, lam, w)
    foc = _lens(g, f).propagate(f)
    prof = np.asarray(foc.intensity)[n2 // 2]
    w_f_num = _rms_width(np.asarray(foc.intensity), x2)
    w_f_an = lam * f / (np.pi * w)

    fig, ax = _fig(1, 3, size=(13, 4.0), title="Gaussian beam (λ = 633 nm)")
    zz = np.linspace(0, 3 * zR, 200)
    ax[0].plot(zz, w0 * np.sqrt(1 + (zz / zR) ** 2), "k--", lw=1, label="w0√(1+(z/z_R)²)")
    ax[0].plot(zs, w_num, "o", color=C[0], label="propagated field")
    ax[0].axvline(zR, color="0.6", ls=":"); ax[0].text(zR, w_an.min(), " z_R", color="0.4")
    ax[0].set(xlabel="z (mm)", ylabel="beam radius w (mm)", title="free propagation")
    ax[1].plot(zz, -np.arctan(zz / zR), "k--", lw=1, label="−atan(z/z_R)")
    ax[1].plot(zs, resid, "o", color=C[2], label="phase of E(0,0,z) − kz")
    ax[1].set(xlabel="z (mm)", ylabel="phase (rad)", title="Gouy phase")
    ax[2].plot(x2 * 1e3, prof / prof.max(), color=C[1], label="simulated")
    gx = np.exp(-2 * x2 ** 2 / w_f_an ** 2)
    ax[2].plot(x2 * 1e3, gx, "k--", lw=1, label=f"Gaussian, w_f = {w_f_an * 1e3:.1f} µm")
    ax[2].set(xlim=(-0.3 * 1e3 / 2, 0.3 * 1e3 / 2), xlabel="x at the focus (µm)", ylabel="intensity",
              title=f"lens f = {f:g} mm, w = {w} mm")
    for a in ax:
        a.grid(alpha=0.25); a.legend(fontsize=8)
    fig.tight_layout()
    return fig, {"w(3 z_R) (mm)": (w_num[-1], w_an[-1]), "Gouy phase at 3 z_R (rad)": (-resid[-1], gouy[-1]),
                 "focused waist (mm)": (w_f_num, w_f_an)}


@register("em_airy_disk", "Circular aperture: the Airy pattern and the 1.22 λf/D diffraction limit", "Electrodynamics",
          "Fraunhofer diffraction by a circular aperture (the field in a lens's focal plane is "
          "the aperture's Fourier transform) is I ∝ [2J₁(x)/x]², x = πDr/(λf); its first dark ring "
          "at r = 1.22 λ f/D is what sets the 'Airy radius' drawn in the spot diagrams.",
          note="D = 2 mm, f = 100 mm, λ = 633 nm: first zero predicted at 38.6 µm.",
          kind="figure", tags=("diffraction", "resolution"))
def _():
    from scipy.special import j1
    lam, D, f, n, dx = 633e-6, 2.0, 100.0, 2048, 0.004
    x = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(x, x)
    ap = (X ** 2 + Y ** 2 <= (D / 2) ** 2).astype(float)
    foc = _lens(_field(ap, dx, lam), f).propagate(f)
    I = np.asarray(foc.intensity)
    row = I[n // 2] / I.max()
    r = x
    arg = np.pi * D * np.abs(r) / (lam * f)
    arg[arg == 0] = 1e-12
    airy = (2 * j1(arg) / arg) ** 2
    mid = n // 2
    # amplitude along the row, phase referenced to the centre: it changes sign at the dark ring,
    # so linear interpolation of the zero crossing is far more accurate than the intensity minimum
    U = np.asarray(foc.data)[n // 2]
    A = np.real(U[mid:mid + 400] / U[mid])
    i0 = int(np.argmax(A < 0)) - 1
    r_min = (i0 + A[i0] / (A[i0] - A[i0 + 1])) * dx
    fig, ax = _fig(1, 2, title="Airy pattern, D = 2 mm, f = 100 mm, λ = 633 nm")
    ax[0].semilogy(r * 1e3, row, color=C[0], label="angular-spectrum simulation")
    ax[0].semilogy(r * 1e3, airy, "k--", lw=1, label="[2J₁(x)/x]²")
    ax[0].axvline(1.22 * lam * f / D * 1e3, color=C[2], ls=":", label="1.22 λf/D")
    ax[0].set(xlim=(-150, 150), ylim=(1e-5, 1.5), xlabel="x (µm)", ylabel="relative intensity")
    ax[1].imshow(np.sqrt(I[n // 2 - 100:n // 2 + 100, n // 2 - 100:n // 2 + 100] / I.max()),
                 extent=[-100 * dx * 1e3, 100 * dx * 1e3] * 2, cmap="magma")
    ax[1].set(xlabel="x (µm)", ylabel="y (µm)", title="√I (rings visible)")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.25)
    fig.tight_layout()
    return fig, {"first dark ring radius (mm)": (r_min, 1.2197 * lam * f / D)}


@register("em_double_slit", "Young's double slit: fringes under a single-slit envelope", "Electrodynamics",
          "Two slits of width a and separation d give I ∝ sinc²(πax/λf)·cos²(πdx/λf): "
          "fringes of period λf/d modulated by the single-slit diffraction envelope.",
          note="a = 0.05 mm, d = 0.2 mm, f = 200 mm, λ = 633 nm: fringe period 0.633 mm.",
          kind="figure", tags=("interference", "diffraction"))
def _():
    lam, a, d, f, n, dx = 633e-6, 0.05, 0.2, 200.0, 16384, 0.002
    x = (np.arange(n) - n // 2) * dx
    edge = 0.004        # 4 µm tanh edges keep the spectrum inside the window (no wrap-around)
    slit = lambda c: 0.5 * (np.tanh((x - c + a / 2) / edge) - np.tanh((x - c - a / 2) / edge))
    slits = slit(d / 2) + slit(-d / 2)
    data = np.tile(slits, (4, 1))
    foc = _lens(_field(data, dx, lam), f).propagate(f)
    I = np.asarray(foc.intensity)[2]
    I = I / I.max()
    an = (np.sinc(a * x / (lam * f)) ** 2) * np.cos(np.pi * d * x / (lam * f)) ** 2
    from scipy.signal import find_peaks
    pk, _ = find_peaks(I, height=0.2 * I.max())
    c = pk[np.argmin(np.abs(x[pk]))]
    nbr = pk[np.argsort(np.abs(pk - c))[1:3]]
    period = float(np.mean(np.abs(x[nbr] - x[c])))
    fig, ax = _fig(1, 2, title="Double slit, a = 50 µm, d = 200 µm")
    ax[0].plot(x, I, color=C[0], label="simulation")
    ax[0].plot(x, an, "k--", lw=0.8, label="sinc²·cos² (closed form)")
    ax[0].plot(x, np.sinc(a * x / (lam * f)) ** 2, color=C[2], lw=1, label="single-slit envelope")
    ax[0].set(xlim=(-4, 4), xlabel="x in the focal plane (mm)", ylabel="relative intensity")
    ax[1].plot(x, I, color=C[0]); ax[1].plot(x, an, "k--", lw=0.8)
    ax[1].set(xlim=(-1.5, 1.5), xlabel="x (mm)", title="zoom on the central fringes")
    for q in ax:
        q.grid(alpha=0.25)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    return fig, {"fringe period (mm)": (period, lam * f / d),
                 "max |sim − closed form| (< 0.02)": (float(np.max(np.abs(I - an)[np.abs(x) < 4])), 0.0)}


@register("em_talbot", "Talbot effect: a grating images itself without a lens", "Electrodynamics",
          "A periodic field reproduces itself at multiples of the Talbot distance z_T = 2p²/λ "
          "(exactly λ/(1 − √(1 − λ²/p²))), is shifted by half a period at z_T/2 and halves its "
          "period at z_T/4: an exact consequence of the discrete set of plane waves in a grating.",
          note="Binary amplitude grating, period 50 µm, λ = 633 nm, z_T ≈ 7.9 mm.",
          kind="figure", tags=("diffraction", "periodicity"))
def _():
    lam, p, n, nper = 633e-6, 0.05, 4096, 64
    dx = p / (n // nper)
    x = (np.arange(n) - n // 2) * dx
    grating = ((((x / p) % 1.0) < 0.5)).astype(float)
    f0 = _field(np.tile(grating, (2, 1)), dx, lam)
    zT = lam / (1 - np.sqrt(1 - (lam / p) ** 2))
    zs = np.linspace(0, 1.25 * zT, 300)
    carpet = np.array([np.asarray(f0.propagate(z).intensity)[0] for z in zs])
    I0 = carpet[0]
    corr = np.array([np.corrcoef(I0, ci)[0, 1] for ci in carpet])
    win = (zs > 0.5 * zT) & (zs < 1.2 * zT)
    z_self = zs[win][np.argmax(corr[win])]
    i_half = np.argmin(np.abs(zs - zT / 2))
    shift = np.roll(I0, n // nper // 2)
    c_half_shift = np.corrcoef(shift, carpet[i_half])[0, 1]
    c_half_noshift = np.corrcoef(I0, carpet[i_half])[0, 1]
    sel = np.abs(x) < 2 * p
    fig, ax = _fig(1, 2, size=(12, 4.6), title="Talbot carpet (period p = 50 µm)")
    ax[0].imshow(carpet[:, sel].T, aspect="auto", origin="lower", cmap="inferno",
                 extent=[0, zs[-1], x[sel][0] * 1e3, x[sel][-1] * 1e3])
    for z, lab in ((zT / 4, "z_T/4"), (zT / 2, "z_T/2"), (zT, "z_T")):
        ax[0].axvline(z, color="w", lw=0.6, ls="--"); ax[0].text(z, x[sel][-1] * 1e3 * 0.9, lab, color="w", fontsize=8)
    ax[0].set(xlabel="propagation distance z (mm)", ylabel="x (µm)")
    ax[1].plot(zs, corr, color=C[0])
    ax[1].axvline(zT, color=C[2], ls=":", label=f"z_T = {zT:.2f} mm"); ax[1].axvline(zT / 2, color="0.5", ls=":")
    ax[1].set(xlabel="z (mm)", ylabel="correlation with the grating plane", ylim=(-1, 1.05))
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.25)
    fig.tight_layout()
    return fig, {"self-image distance (mm)": (z_self, zT),
                 "correlation at z_T/2 after half-period shift": (c_half_shift, 1.0),
                 "correlation at z_T/2 without the shift (< shifted)": (c_half_noshift, -1.0)}


# ─── polarisation (Jones calculus) ───────────────────────────────────────────

def _rot(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def _linear_polariser(t):
    return _rot(t) @ np.array([[1, 0], [0, 0]]) @ _rot(-t)


def _retarder(t, delta):
    """Wave plate with fast axis at angle t and retardance delta."""
    return _rot(t) @ np.diag([np.exp(-1j * delta / 2), np.exp(1j * delta / 2)]) @ _rot(-t)


def _stokes(E):
    ex, ey = E
    s0 = abs(ex) ** 2 + abs(ey) ** 2
    return np.array([(abs(ex) ** 2 - abs(ey) ** 2) / s0, 2 * np.real(ex * np.conj(ey)) / s0,
                     -2 * np.imag(ex * np.conj(ey)) / s0])


@register("em_polarisation", "Polarisation: Malus's law, three polarisers and the Poincaré sphere", "Electrodynamics",
          "A polariser projects the field: E → (E·p̂)p̂, so T = cos²θ. Putting a 45° polariser between "
          "two crossed ones lets 25 % through; a wave plate rotates the Stokes vector on the Poincaré "
          "sphere about its fast-axis direction by its retardance.",
          note="Jones calculus. Right: linear 45° light through a quarter-wave plate whose retardance "
               "is increased from 0 to 2π (a great circle through the circular poles).",
          kind="figure", tags=("polarisation", "jones"))
def _():
    th = np.linspace(0, np.pi, 361)
    E0 = np.array([1.0, 0.0])
    T_two = np.array([np.sum(np.abs(_linear_polariser(t) @ E0) ** 2) for t in th])
    T_three = np.array([np.sum(np.abs(_linear_polariser(np.pi / 2) @ _linear_polariser(t) @ E0) ** 2) for t in th])
    fig = plt.figure(figsize=(13, 4.3))
    fig.suptitle("Polarisation optics (Jones calculus)", x=0.01, ha="left", fontsize=13, fontweight="bold")
    a0 = fig.add_subplot(1, 3, 1)
    a0.plot(np.degrees(th), T_two, color=C[0], label="polariser at θ (Malus)")
    a0.plot(np.degrees(th), np.cos(th) ** 2, "k--", lw=0.8, label="cos²θ")
    a0.plot(np.degrees(th), T_three, color=C[2], label="θ between crossed polarisers")
    a0.plot(np.degrees(th), 0.25 * np.sin(2 * th) ** 2, "k:", lw=0.8, label="¼ sin²2θ")
    a0.set(xlabel="middle polariser angle θ (°)", ylabel="transmitted fraction"); a0.legend(fontsize=7); a0.grid(alpha=0.25)
    a1 = fig.add_subplot(1, 3, 2)
    t = np.linspace(0, 2 * np.pi, 200)
    for k, ang in enumerate(np.radians([0, 22.5, 45, 67.5, 90])):
        E = _retarder(ang, np.pi / 2) @ (np.array([1, 1]) / np.sqrt(2))
        a1.plot(np.real(E[0] * np.exp(-1j * t)) + 2.4 * k, np.real(E[1] * np.exp(-1j * t)), color=C[k % 5])
        a1.text(2.4 * k, -1.15, f"{np.degrees(ang):g}°", ha="center", fontsize=8)
    a1.set(title="45° light after a QWP with fast axis at ψ", aspect="equal", xticks=[], yticks=[])
    a1.set_xlabel("QWP fast axis ψ")
    a2 = fig.add_subplot(1, 3, 3, projection="3d")
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 40), np.linspace(0, np.pi, 20))
    a2.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="0.85", lw=0.4)
    deltas = np.linspace(0, 2 * np.pi, 200)
    path = np.array([_stokes(_retarder(0.0, d) @ (np.array([1, 1]) / np.sqrt(2))) for d in deltas])
    a2.plot(path[:, 0], path[:, 1], path[:, 2], color=C[2], lw=2)
    a2.set(title="Poincaré sphere (S1, S2, S3)", xlabel="S1", ylabel="S2", zlabel="S3")
    fig.tight_layout()
    E45 = _stokes(_retarder(0.0, np.pi / 2) @ (np.array([1, 1]) / np.sqrt(2)))
    return fig, {"three polarisers at 45°": (float(T_three[len(th) // 4]), 0.25),
                 "QWP turns 45° into circular (|S3|)": (abs(E45[2]), 1.0),
                 "path stays on the unit sphere": (float(np.max(np.abs(np.linalg.norm(path, axis=1) - 1))), 0.0)}


# ─── dielectric slab waveguide ───────────────────────────────────────────────

def slab_te_neff(d_um, n1, n2, lam_um, m):
    """Effective index of TE_m in a symmetric slab, or None below cutoff.

    Transverse resonance: with u = (kd/2)√(n1²−neff²) and w = (kd/2)√(neff²−n2²), u² + w² = V²,
    even modes obey w = u tan u, odd modes w = −u cot u; mode m lives on u ∈ (mπ/2, (m+1)π/2).
    """
    from scipy.optimize import brentq
    V = 2 * np.pi / lam_um * d_um / 2 * np.sqrt(n1 ** 2 - n2 ** 2)
    if V <= m * np.pi / 2:
        return None
    w_of = lambda u: np.sqrt(max(V ** 2 - u ** 2, 0.0))
    h = (lambda u: u * np.tan(u) - w_of(u)) if m % 2 == 0 else (lambda u: -u / np.tan(u) - w_of(u))
    lo, hi = m * np.pi / 2 + 1e-9, min((m + 1) * np.pi / 2 - 1e-9, V)
    try:
        u0 = brentq(h, lo, hi)
    except ValueError:
        return None
    b = (V ** 2 - u0 ** 2) / V ** 2
    return float(np.sqrt(n2 ** 2 + b * (n1 ** 2 - n2 ** 2)))


def slab_neff_fd(d_um, n1, n2, lam_um, width=24.0, n=4000):
    """Fundamental TE effective index from a finite-difference solve of ψ'' + (k0²n² − β²)ψ = 0."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import eigsh
    x = np.linspace(-width / 2, width / 2, n)
    h = x[1] - x[0]
    k0 = 2 * np.pi / lam_um
    nx = np.where(np.abs(x) <= d_um / 2, n1, n2)
    H = diags([np.full(n - 1, -1 / h ** 2), 2 / h ** 2 - (k0 * nx) ** 2, np.full(n - 1, -1 / h ** 2)], [-1, 0, 1])
    beta2 = -eigsh(H.tocsc(), k=1, sigma=-(k0 * n1) ** 2 * 1.0001, which="LM")[0][0]
    return float(np.sqrt(beta2) / k0)


@register("em_slab_waveguide", "Dielectric slab waveguide: guided TE modes and cutoff", "Electrodynamics",
          "Matching E and H at the core/cladding boundaries quantises the transverse wavevector: "
          "u tan u = w (even modes), −u cot u = w (odd), with u² + w² = V². Mode m exists when "
          "V > mπ/2, i.e. above the cutoff thickness d_m = mλ / (2√(n1² − n2²)).",
          note="n_core = 1.50, n_clad = 1.46, λ = 1.55 µm. The right panel shows E_y(x) of the first three modes.",
          kind="figure", tags=("waveguide", "boundary-conditions", "modes"))
def _():
    n1, n2, lam = 1.50, 1.46, 1.55
    ds = np.linspace(0.2, 8, 400)
    fig, ax = _fig(1, 2, title="Symmetric slab waveguide (TE modes)", size=(11.5, 4.3))
    cut = {}
    for m, c in zip(range(4), C):
        neff = np.array([slab_te_neff(d, n1, n2, lam, m) or np.nan for d in ds])
        ax[0].plot(ds, neff, color=c, label=f"TE{m}")
        valid = ds[np.isfinite(neff)]
        cut[m] = valid.min() if valid.size else np.nan
        ax[0].axvline(m * lam / (2 * np.sqrt(n1 ** 2 - n2 ** 2)), color=c, ls=":", lw=0.8)
    ax[0].axhline(n2, color="0.5", ls="--", lw=1); ax[0].axhline(n1, color="0.5", ls="--", lw=1)
    ax[0].set(xlabel="core thickness d (µm)", ylabel="effective index", ylim=(n2 - 0.003, n1 + 0.003),
              title="dispersion (dotted: analytic cutoffs)")
    # mode profiles at d = 4 µm
    d = 4.0
    x = np.linspace(-d, d, 801)
    k0 = 2 * np.pi / lam
    for m, c in zip(range(3), C):
        ne = slab_te_neff(d, n1, n2, lam, m)
        if ne is None:
            continue
        u = k0 * np.sqrt(n1 ** 2 - ne ** 2) * d / 2
        kap = k0 * np.sqrt(n1 ** 2 - ne ** 2)
        gam = k0 * np.sqrt(ne ** 2 - n2 ** 2)
        core = np.abs(x) <= d / 2
        trig = np.cos if m % 2 == 0 else np.sin
        edge = trig(kap * d / 2)
        Ey = np.where(core, trig(kap * x), np.sign(x) ** (m % 2) * edge * np.exp(-gam * (np.abs(x) - d / 2)))
        ax[1].plot(x, Ey / np.abs(Ey).max(), color=c, label=f"TE{m}, n_eff = {ne:.4f}")
    ax[1].axvspan(-d / 2, d / 2, color="0.92", zorder=0)
    ax[1].set(xlabel="x (µm)", ylabel="E_y (normalised)", title="field at d = 4 µm (shaded: core)")
    for a in ax:
        a.grid(alpha=0.25); a.legend(fontsize=8)
    fig.tight_layout()
    # cutoff check for TE1: smallest thickness with a guided mode
    d1 = 1 * lam / (2 * np.sqrt(n1 ** 2 - n2 ** 2))
    return fig, {"TE1 cutoff thickness (µm)": (cut[1], d1), "TE2 cutoff thickness (µm)": (cut[2], 2 * d1),
                 "TE0 n_eff, d = 4 µm (finite-difference Helmholtz solve)": (slab_te_neff(4.0, n1, n2, lam, 0),
                                                                           slab_neff_fd(4.0, n1, n2, lam))}


# ─── optical resonator ───────────────────────────────────────────────────────

def cavity_mode(R1, R2, L, lam):
    """Eigenmode of a two-mirror cavity from the round-trip ABCD matrix.

    Returns (waist radius, waist position from mirror 1, mirror-1 spot radius) in the units of
    the inputs, or None if the cavity is unstable.
    """
    g1, g2 = 1 - L / R1, 1 - L / R2
    if not 0 < g1 * g2 < 1:
        return None
    # round trip starting at mirror 1: free flight, mirror 2, flight back, mirror 1
    fl = lambda d: np.array([[1, d], [0, 1]])
    mir = lambda R: np.array([[1, 0], [-2 / R, 1]])
    M = mir(R1) @ fl(L) @ mir(R2) @ fl(L)
    A, B, Cc, D = M.ravel()
    q_inv = (D - A) / (2 * B) - 1j * np.sqrt(1 - ((A + D) / 2) ** 2) / abs(B)
    q1 = 1 / q_inv                                   # beam parameter at mirror 1
    w1 = np.sqrt(-lam / (np.pi * np.imag(q_inv)))
    z_from_waist = -np.real(q1)                      # q = z + i zR
    zR = np.imag(q1)
    w0 = np.sqrt(lam * zR / np.pi)
    return w0, -z_from_waist, w1


@register("em_resonator", "Optical resonator: stability diagram and mode size", "Electrodynamics",
          "A two-mirror cavity is stable when 0 ≤ g1g2 ≤ 1, g = 1 − L/R. The self-consistent Gaussian "
          "mode follows from the round-trip ABCD matrix; for a symmetric cavity the mirror spot is "
          "w² = (λL/π)/√(1 − g²), diverging at the stability limits.",
          note="Left: stability region with textbook cavities. Right: mirror spot vs mirror separation "
               "for R = 1 m mirrors, λ = 1064 nm (ABCD eigenmode vs the closed form).",
          kind="figure", tags=("cavity", "gaussian beam", "abcd"))
def _():
    lam, R = 1.064e-3, 1000.0                 # mm
    g = np.linspace(-2, 2, 400)
    G1, G2 = np.meshgrid(g, g)
    stable = (G1 * G2 >= 0) & (G1 * G2 <= 1)
    fig, ax = _fig(1, 2, title="Two-mirror resonator", size=(11.5, 4.4))
    ax[0].contourf(G1, G2, stable, levels=[0.5, 1.5], colors=["#bfdbfe"])
    gg = np.linspace(0.02, 2, 200)
    for s in (1, -1):
        ax[0].plot(s * gg, s / gg, "k", lw=1)
    ax[0].axhline(0, color="k", lw=0.5); ax[0].axvline(0, color="k", lw=0.5)
    for name, p in {"plane–plane": (1, 1), "confocal": (0, 0), "concentric": (-1, -1),
                    "hemispherical": (1, 0), "R=2L": (0.5, 0.5)}.items():
        ax[0].plot(*p, "o", color=C[2]); ax[0].annotate(name, p, (p[0] + 0.05, p[1] + 0.12), fontsize=8)
    ax[0].set(xlim=(-2, 2), ylim=(-2, 2), xlabel="g1 = 1 − L/R1", ylabel="g2 = 1 − L/R2", aspect="equal",
              title="stability: 0 ≤ g1g2 ≤ 1")
    Ls = np.linspace(20, 1990, 300)
    w_abcd, w_cf = [], []
    for L in Ls:
        m = cavity_mode(R, R, L, lam)
        w_abcd.append(m[2] if m else np.nan)
        g_ = 1 - L / R
        w_cf.append(np.sqrt(lam * L / np.pi / np.sqrt(1 - g_ ** 2)) if abs(g_) < 1 else np.nan)
    w_abcd, w_cf = np.array(w_abcd), np.array(w_cf)
    ax[1].plot(Ls, w_abcd * 1e3, color=C[0], label="round-trip ABCD eigenmode")
    ax[1].plot(Ls, w_cf * 1e3, "k--", lw=1, label="(λL/π)^½ (1−g²)^−¼")
    ax[1].axvline(R, color="0.6", ls=":"); ax[1].text(R, 0.2e3 * w_cf[np.isfinite(w_cf)].min() * 1e-3, " confocal L = R", fontsize=8)
    ax[1].axvline(2 * R, color="0.6", ls=":")
    ax[1].set(xlabel="mirror separation L (mm)", ylabel="mirror spot radius (µm)", ylim=(0, 1500))
    for a in ax:
        a.grid(alpha=0.25)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    ok = np.isfinite(w_abcd) & np.isfinite(w_cf)
    L_t = 0.5 * R
    m_t = cavity_mode(R, R, L_t, lam)
    return fig, {"max relative ABCD vs closed form": (float(np.max(np.abs(w_abcd[ok] / w_cf[ok] - 1))), 0.0),
                 "waist w0 at L = R/2 (mm), w0² = (λ/2π)√(L(2R−L))": (m_t[0], np.sqrt(lam / (2 * np.pi) * np.sqrt(L_t * (2 * R - L_t))) ** 1)}
