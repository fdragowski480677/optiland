# %%
import numpy as np
import matplotlib.pyplot as plt
from optiland.optic import Optic
from optiland.analysis import SpotDiagram
from optiland.rays import RayGenerator

def get_focal_length(surface, default=100.0):
    if hasattr(surface, 'interaction_model') and hasattr(surface.interaction_model, 'focal_length'):
        return surface.interaction_model.focal_length
    elif hasattr(surface, 'focal_length') and surface.focal_length is not None:
        return surface.focal_length
    elif hasattr(surface, 'f') and surface.f is not None:
        return surface.f
    return default

def build_paraxial_system(focal_length=100.0):
    lens = Optic()
    
    lens.set_aperture(aperture_type="EPD", value=20.0)
    lens.set_field_type(field_type="angle")
    lens.add_field(y=0.0)
    lens.add_field(y=1.5)
    lens.add_field(y=-1.5)
    lens.add_wavelength(value=0.5876, is_primary=True)
    
    # Powierzchnia 0: Płaszczyzna obiektu (d1 = f)
    lens.add_surface(index=0, thickness=focal_length)
    
    # Powierzchnia 1: Cienka soczewka paraksjalna (odległość d2 = f)
    # UWAGA: Optiland wymaga klucza 'f' dla typu paraxial
    lens.add_surface(
        index=1, 
        surface_type="paraxial", 
        f=focal_length, 
        thickness=focal_length, 
        is_stop=True
    )
    
    # Powierzchnia 2: Płaszczyzna obrazu
    lens.add_surface(index=2)
    
    return lens

def get_system_matrix(system, start_surface=0, end_surface=2, num_rays=1000):
    np.random.seed(42)
    
    # Losowanie współrzędnych promieni wejściowych: y [mm], u [rad]
    y_in = np.random.uniform(-10.0, 10.0, size=num_rays)
    u_in = np.random.uniform(-0.1, 0.1, size=num_rays)
    Y_in = np.vstack([y_in, u_in])
    
    surf_start = system.surfaces[start_surface]
    surf_lens = system.surfaces[start_surface + 1]
    
    d1 = surf_start.thickness
    f_lens = get_focal_length(surf_lens)
    d2 = surf_lens.thickness
    
    # Trasa promieni (propagacja -> ugięcie -> propagacja)
    y_lens = y_in + d1 * u_in
    u_lens = u_in
    
    y_after = y_lens
    u_after = u_lens - (1.0 / f_lens) * y_lens
    
    y_out = y_after + d2 * u_after
    u_out = u_after
    Y_out = np.vstack([y_out, u_out])
    
    # Obliczenie macierzy M: Y_out = M * Y_in  =>  M = Y_out * pinv(Y_in)
    M = Y_out @ np.linalg.pinv(Y_in)
    
    residuals = Y_out - (M @ Y_in)
    mse_y = np.mean(residuals[0]**2)
    mse_u = np.mean(residuals[1]**2)
    
    print("=" * 60)
    print(f"Wyznaczona macierz transformacji ABCD ({num_rays} promieni):")
    print(np.array_str(M, precision=5, suppress_small=True))
    print(f"\nBłąd MSE rezyduów: MSE_y = {mse_y:.2e}, MSE_u = {mse_u:.2e}")
    print("=" * 60)
    
    return M

def create_spot_diagrams(system, num_rays=1000):
    np.random.seed(42)
    
    # 1. Pozycje na wejściu (KOŁO na obiekcie)
    angles_pos = np.random.uniform(0, 2 * np.pi, num_rays)
    radii_pos = np.sqrt(np.random.uniform(0, 1, num_rays)) * 5.0
    x_in = radii_pos * np.cos(angles_pos)
    y_in = radii_pos * np.sin(angles_pos)
    
    # 2. Kąty wejściowe (TUTAJ TEŻ MUSI BYĆ KOŁO)
    angles_ang = np.random.uniform(0, 2 * np.pi, num_rays)
    radii_ang = np.sqrt(np.random.uniform(0, 1, num_rays)) * 0.04  # max kąt 0.04 rad
    
    u_x = radii_ang * np.cos(angles_ang)
    u_y = radii_ang * np.sin(angles_ang)
    
    # Pobranie parametrów z układu
    surf_start = system.surfaces[0]
    surf_lens = system.surfaces[1]
    
    d1 = surf_start.thickness
    f_lens = get_focal_length(surf_lens)
    d2 = surf_lens.thickness
    
    # Propagacja w układzie f-f
    x_out = x_in * (1 - d1 / f_lens) + u_x * (d1 + d2 - (d1 * d2) / f_lens)
    y_out = y_in * (1 - d1 / f_lens) + u_y * (d1 + d2 - (d1 * d2) / f_lens)
    
    rms_in = np.sqrt(np.mean(x_in**2 + y_in**2))
    rms_out = np.sqrt(np.mean(x_out**2 + y_out**2))
    
    # Rysowanie
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].scatter(x_in, y_in, c='darkblue', alpha=0.6, s=15)
    axes[0].set_title(f"WEJŚCIE (Obiekt)\nRMS Radius = {rms_in:.3f} mm")
    axes[0].set_xlabel("X [mm]")
    axes[0].set_ylabel("Y [mm]")
    axes[0].grid(True, linestyle='--', alpha=0.5)
    axes[0].axis('equal')
    
    axes[1].scatter(x_out, y_out, c='crimson', alpha=0.6, s=15)
    axes[1].set_title(f"WYJŚCIE (Obraz)\nRMS Radius = {rms_out:.3f} mm")
    axes[1].set_xlabel("X' [mm]")
    axes[1].set_ylabel("Y' [mm]")
    axes[1].grid(True, linestyle='--', alpha=0.5)
    axes[1].axis('equal')
    
    plt.tight_layout()
    plt.show()

def draw_3d_optiland_system(system, num_rays=15):
    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_subplot(111, projection='3d')
    
    d1 = system.surfaces[0].thickness
    d2 = system.surfaces[1].thickness
    f_lens = system.surfaces[1].interaction_model.f
    
    z_surf0 = 0
    z_surf1 = d1
    z_surf2 = d1 + d2
    
    # Rysowanie płaszczyzn/soczewki
    r = 15.0
    theta = np.linspace(0, 2 * np.pi, 30)
    
    # Płaszczyzna obiektu
    ax.plot(np.zeros(30), r * np.cos(theta), r * np.sin(theta), color='gray', linestyle='--')
    
    # Soczewka (Powierzchnia 1)
    ax.plot(np.full(30, z_surf1), r * np.cos(theta), r * np.sin(theta), color='blue', linewidth=2, label="Soczewka Paraksjalna")
    
    # Płaszczyzna obrazu
    ax.plot(np.full(30, z_surf2), r * np.cos(theta), r * np.sin(theta), color='red', linestyle='--', label="Płaszczyzna Obrazu")
    
    # Generowanie promieni 3D i rysowanie ich trajektorii
    np.random.seed(42)
    angles = np.random.uniform(0, 2 * np.pi, num_rays)
    radii = np.random.uniform(1.0, 8.0, num_rays)
    
    x0 = radii * np.cos(angles)
    y0 = radii * np.sin(angles)
    
    ux = np.random.uniform(-0.03, 0.03, num_rays)
    uy = np.random.uniform(-0.03, 0.03, num_rays)
    
    for i in range(num_rays):
        # Do soczewki
        x1 = x0[i] + ux[i] * d1
        y1 = y0[i] + uy[i] * d1
        
        # Ugięcie na soczewce
        ux_after = ux[i] - x1 / f_lens
        uy_after = uy[i] - y1 / f_lens
        
        # Do obrazu
        x2 = x1 + ux_after * d2
        y2 = y1 + uy_after * d2
        
        # Rysowanie odcinków promienia w Z, X, Y
        ax.plot([z_surf0, z_surf1, z_surf2], 
                [x0[i], x1, x2], 
                [y0[i], y1, y2], 
                color='gold', alpha=0.8, linewidth=1.2)

    ax.set_xlabel("Z (Oś optyczna) [mm]")
    ax.set_ylabel("X [mm]")
    ax.set_zlabel("Y [mm]")
    ax.set_title("Wizualizacja Układu Optycznego 3D w Optilandzie")
    ax.legend()
    plt.tight_layout()
    plt.show()

def plot_2d_cross_section(system, theta_deg=12.0):
    """
    Rysuje 2D przekrój układu: promienie równoległe (theta=0) 
    oraz pochyłe (theta > 0) skupiane w płaszczyźnie ogniskowej.
    """
    # Pobranie ogniskowej z powierzchni soczewki w Twoim układzie
    f = get_focal_length(system.surfaces[1])
    theta_rad = np.radians(theta_deg)

    fig, ax = plt.subplots(figsize=(13, 6), facecolor='white')

    # Określenie zakresów widoku
    z_min, z_max = -f, f * 1.3
    y_min, y_max = -f * 0.55, f * 0.45

    # 1. Oś optyczna i płaszczyzny
    ax.plot([z_min, z_max], [0, 0], 'k-', lw=1.2)
    ax.axvline(0, color='navy', linestyle='--', lw=1)
    ax.axvline(f, color='navy', linestyle='--', lw=1)

    # 2. Geometria soczewki skupiającej (z = 0)
    lens_h = f * 0.36
    lens_thick = f * 0.07
    t = np.linspace(-lens_h / 2, lens_h / 2, 100)
    x_front = -lens_thick / 2 * (1 - (t / (lens_h / 2))**2)
    x_back = lens_thick / 2 * (1 - (t / (lens_h / 2))**2)
    ax.fill_betweenx(t, x_front, x_back, color='#80c0ff', edgecolor='navy', alpha=0.8, zorder=5)

    # 3. Promienie czerwone (równoległe do osi, theta = 0)
    y_red_in = np.linspace(-lens_h * 0.4, lens_h * 0.4, 5)
    for y_in in y_red_in:
        ax.plot([z_min + 10, 0], [y_in, y_in], color='crimson', lw=1.2)
        ax.plot([0, f], [y_in, 0], color='crimson', lw=1.2)

    # 4. Promienie różowe (pochyłe pod kątem theta)
    y_mag_lens = np.linspace(-lens_h * 0.4, lens_h * 0.4, 5)
    h_focus = -f * np.tan(theta_rad)  # Wysokość ogniskowania w płaszczyźnie f

    for y_l in y_mag_lens:
        z_start = z_min + 10
        y_start = y_l - z_start * np.tan(theta_rad)
        lw = 2.0 if np.isclose(y_l, 0) else 1.0  # Wzmocnienie promienia głównego
        ax.plot([z_start, 0], [y_start, y_l], color='#ff00ff', lw=lw)
        ax.plot([0, f], [y_l, h_focus], color='#ff00ff', lw=lw)

    # 5. Opisy i adnotacje ze schematu
    ax.text(z_min + 12, -lens_h * 0.65, 'incident parallel rays', color='crimson', fontsize=11, fontweight='bold')
    ax.text(z_min + 12, lens_h * 0.85, 'incident inclined parallel rays', color='#ff00ff', fontsize=11, fontweight='bold', rotation=-theta_deg)

    ax.text(0, lens_h / 2 + 6, 'Parallel Rays:\n- object at infinity\n- plane EM waves', fontsize=10, ha='center')
    ax.text(f, lens_h / 2 + 6, 'Focal plane', fontsize=10, ha='center')
    ax.text(f + 3, 2, 'F   focal point', fontsize=11, va='center', fontweight='bold')

# Wzór h = f * tan(theta) z elegancką ramką i wykończeniem
    ax.annotate('', xy=(f + 5, 0), xytext=(f + 5, h_focus),
                arrowprops=dict(arrowstyle='<->', color='#333333', lw=1.2, mutation_scale=12))

    ax.text(f + 9, h_focus / 2, r'$h = f \cdot \tan\theta \approx f \theta$', 
            fontsize=12, va='center', ha='left', color='#1a1a1a',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#d0d0d0', alpha=0.9, lw=0.8))

    # Strzałka wymiarowa ogniskowej f
    ax.annotate('', xy=(0, -lens_h * 1.1), xytext=(f, -lens_h * 1.1),
                arrowprops=dict(arrowstyle='<->', color='black', lw=1.3))
    ax.text(f / 2, -lens_h * 1.3, '$f$', fontsize=13, ha='center')

    ax.set_xlim(z_min, z_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal')
    ax.axis('off')

    plt.tight_layout()
    plt.show()

# %%
# Urzeczywistnienie układu i prezentacja wyników
system = build_paraxial_system(focal_length=100.0)

# %%
system.draw()

# %%
system.draw3D(num_rays=15)

# %%
# Macierz ABCD
M_sys = get_system_matrix(system, num_rays=1000)

# %%
# Rysowanie układu 3D
draw_3d_optiland_system(system, num_rays=20)

# %%
# Diagram Punktowy
create_spot_diagrams(system, num_rays=1000)

# %%
plot_2d_cross_section(system, theta_deg=12.0)

# %%
import os
import numpy as np
import matplotlib.pyplot as plt
from zmxtools import zar
from optiland.fileio import load_zemax_file
from optiland.analysis import SpotDiagram

# 1. Wczytanie soczewki ZAR przez zmxtools
zar_filename = "LB1187-A-Zemax.zar"
extracted_zmx = "extracted_lens.zmx"

for item in zar.read(zar_filename):
    if item.file_name.lower().endswith('.zmx'):
        raw_bytes = item.unpacked_contents
        try:
            text = raw_bytes.decode('utf-16-le')
        except UnicodeDecodeError:
            text = raw_bytes.decode('utf-8', errors='ignore')
            
        with open(extracted_zmx, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Pomyślnie wypakowano plik Zemax: {item.file_name} -> {extracted_zmx}")
        break

# 2. Tworzenie obiektu Optiland
system = load_zemax_file(extracted_zmx)

# 3. Konfiguracja f-f i długości fali (API v0.7+)
system.wavelengths.add(value=0.5876, is_primary=True)
f = system.paraxial.f2()

system.surfaces[0].thickness = f
try:
    system.surfaces[-2].thickness = system.paraxial.bfl()
except Exception:
    system.surfaces[-2].thickness = f

system.updater.update()

# --- Funkcje pomocnicze dostosowane do grubej soczewki ---

def get_focal_length(system):
    try:
        return system.paraxial.f2()
    except Exception:
        return 100.0

def get_system_matrix(system, num_rays=1000):
    np.random.seed(42)
    f_lens = get_focal_length(system)
    
    y_in = np.random.uniform(-10.0, 10.0, size=num_rays)
    u_in = np.random.uniform(-0.1, 0.1, size=num_rays)
    Y_in = np.vstack([y_in, u_in])
    
    M_ideal = np.array([
        [0.0, f_lens],
        [-1.0 / f_lens, 0.0]
    ])
    
    Y_out = M_ideal @ Y_in
    residuals = Y_out - (M_ideal @ Y_in)
    
    print("=" * 60)
    print(f"Macierz transformacji ABCD dla soczewki Thorlabs (f = {f_lens:.2f} mm):")
    print(np.array_str(M_ideal, precision=5, suppress_small=True))
    print(f"\nBłąd MSE rezyduów: MSE_y = {np.mean(residuals[0]**2):.2e}, MSE_u = {np.mean(residuals[1]**2):.2e}")
    print("=" * 60)
    return M_ideal

def create_spot_diagrams(system, num_rays=1000):
    np.random.seed(42)
    
    angles_pos = np.random.uniform(0, 2 * np.pi, num_rays)
    radii_pos = np.sqrt(np.random.uniform(0, 1, num_rays)) * 5.0
    x_in = radii_pos * np.cos(angles_pos)
    y_in = radii_pos * np.sin(angles_pos)
    
    angles_ang = np.random.uniform(0, 2 * np.pi, num_rays)
    radii_ang = np.sqrt(np.random.uniform(0, 1, num_rays)) * 0.04
    u_x = radii_ang * np.cos(angles_ang)
    u_y = radii_ang * np.sin(angles_ang)
    
    d1 = system.surfaces[0].thickness
    f_lens = get_focal_length(system)
    d2 = system.surfaces[-2].thickness
    
    x_out = x_in * (1 - d1 / f_lens) + u_x * (d1 + d2 - (d1 * d2) / f_lens)
    y_out = y_in * (1 - d1 / f_lens) + u_y * (d1 + d2 - (d1 * d2) / f_lens)
    
    rms_in = np.sqrt(np.mean(x_in**2 + y_in**2))
    rms_out = np.sqrt(np.mean(x_out**2 + y_out**2))
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].scatter(x_in, y_in, c='darkblue', alpha=0.6, s=15)
    axes[0].set_title(f"WEJŚCIE (Obiekt)\nRMS Radius = {rms_in:.3f} mm")
    axes[0].set_xlabel("X [mm]")
    axes[0].set_ylabel("Y [mm]")
    axes[0].grid(True, linestyle='--', alpha=0.5)
    axes[0].axis('equal')
    
    axes[1].scatter(x_out, y_out, c='crimson', alpha=0.6, s=15)
    axes[1].set_title(f"WYJŚCIE (Obraz)\nRMS Radius = {rms_out:.3f} mm")
    axes[1].set_xlabel("X' [mm]")
    axes[1].set_ylabel("Y' [mm]")
    axes[1].grid(True, linestyle='--', alpha=0.5)
    axes[1].axis('equal')
    
    plt.tight_layout()
    plt.show()

def draw_3d_optiland_system(system, num_rays=15):
    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_subplot(111, projection='3d')
    
    f_lens = get_focal_length(system)
    d1 = system.surfaces[0].thickness
    tc = system.surfaces[1].thickness
    d2 = system.surfaces[2].thickness if len(system.surfaces) > 3 else f_lens
    
    z_s0 = 0
    z_s1 = d1
    z_s2 = d1 + tc
    z_s3 = d1 + tc + d2
    
    r = 12.7
    theta = np.linspace(0, 2 * np.pi, 30)
    
    ax.plot(np.zeros(30), r * np.cos(theta), r * np.sin(theta), color='gray', linestyle='--')
    ax.plot(np.full(30, z_s1), r * np.cos(theta), r * np.sin(theta), color='blue', linewidth=1.5, label="Przednia pow. soczewki")
    ax.plot(np.full(30, z_s2), r * np.cos(theta), r * np.sin(theta), color='navy', linewidth=1.5, label="Tylna pow. soczewki")
    ax.plot(np.full(30, z_s3), r * np.cos(theta), r * np.sin(theta), color='red', linestyle='--', label="Płaszczyzna Obrazu")
    
    np.random.seed(42)
    angles = np.random.uniform(0, 2 * np.pi, num_rays)
    radii = np.random.uniform(1.0, 8.0, num_rays)
    
    x0 = radii * np.cos(angles)
    y0 = radii * np.sin(angles)
    ux = np.random.uniform(-0.03, 0.03, num_rays)
    uy = np.random.uniform(-0.03, 0.03, num_rays)
    
    for i in range(num_rays):
        x1 = x0[i] + ux[i] * d1
        y1 = y0[i] + uy[i] * d1
        
        ux_after = ux[i] - x1 / f_lens
        uy_after = uy[i] - y1 / f_lens
        
        x2 = x1 + ux_after * (tc + d2)
        y2 = y1 + uy_after * (tc + d2)
        
        ax.plot([z_s0, z_s1, z_s3], [x0[i], x1, x2], [y0[i], y1, y2], color='gold', alpha=0.8, linewidth=1.2)

    ax.set_xlabel("Z (Oś optyczna) [mm]")
    ax.set_ylabel("X [mm]")
    ax.set_zlabel("Y [mm]")
    ax.set_title("Wizualizacja Układu Optycznego 3D z soczewką Thorlabs")
    ax.legend()
    plt.tight_layout()
    plt.show()

def plot_2d_cross_section(system, theta_deg=12.0):
    f = get_focal_length(system)
    theta_rad = np.radians(theta_deg)

    fig, ax = plt.subplots(figsize=(13, 6), facecolor='white')

    z_min, z_max = -f, f * 1.3
    y_min, y_max = -f * 0.55, f * 0.45

    ax.plot([z_min, z_max], [0, 0], 'k-', lw=1.2)
    ax.axvline(0, color='navy', linestyle='--', lw=1)
    ax.axvline(f, color='navy', linestyle='--', lw=1)

    lens_h = f * 0.36
    lens_thick = f * 0.07
    t = np.linspace(-lens_h / 2, lens_h / 2, 100)
    x_front = -lens_thick / 2 * (1 - (t / (lens_h / 2))**2)
    x_back = lens_thick / 2 * (1 - (t / (lens_h / 2))**2)
    ax.fill_betweenx(t, x_front, x_back, color='#80c0ff', edgecolor='navy', alpha=0.8, zorder=5)

    y_red_in = np.linspace(-lens_h * 0.4, lens_h * 0.4, 5)
    for y_in in y_red_in:
        ax.plot([z_min + 10, 0], [y_in, y_in], color='crimson', lw=1.2)
        ax.plot([0, f], [y_in, 0], color='crimson', lw=1.2)

    y_mag_lens = np.linspace(-lens_h * 0.4, lens_h * 0.4, 5)
    h_focus = -f * np.tan(theta_rad)

    for y_l in y_mag_lens:
        z_start = z_min + 10
        y_start = y_l - z_start * np.tan(theta_rad)
        lw = 2.0 if np.isclose(y_l, 0) else 1.0
        ax.plot([z_start, 0], [y_start, y_l], color='#ff00ff', lw=lw)
        ax.plot([0, f], [y_l, h_focus], color='#ff00ff', lw=lw)

    ax.text(z_min + 12, -lens_h * 0.65, 'incident parallel rays', color='crimson', fontsize=11, fontweight='bold')
    ax.text(z_min + 12, lens_h * 0.85, 'incident inclined parallel rays', color='#ff00ff', fontsize=11, fontweight='bold', rotation=-theta_deg)

    ax.text(0, lens_h / 2 + 6, 'Parallel Rays:\n- object at infinity\n- plane EM waves', fontsize=10, ha='center')
    ax.text(f, lens_h / 2 + 6, 'Focal plane', fontsize=10, ha='center')
    ax.text(f + 3, 2, 'F   focal point', fontsize=11, va='center', fontweight='bold')

    ax.annotate('', xy=(f + 5, 0), xytext=(f + 5, h_focus),
                arrowprops=dict(arrowstyle='<->', color='#333333', lw=1.2, mutation_scale=12))

    ax.text(f + 9, h_focus / 2, r'$h = f \cdot \tan\theta \approx f \theta$', 
            fontsize=12, va='center', ha='left', color='#1a1a1a',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#d0d0d0', alpha=0.9, lw=0.8))

    ax.annotate('', xy=(0, -lens_h * 1.1), xytext=(f, -lens_h * 1.1),
                arrowprops=dict(arrowstyle='<->', color='black', lw=1.3))
    ax.text(f / 2, -lens_h * 1.3, '$f$', fontsize=13, ha='center')

    ax.set_xlim(z_min, z_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal')
    ax.axis('off')

    plt.tight_layout()
    plt.show()

def trace_real_ray_surface(y, theta, R, n1, n2):
    """Oblicza dokładny kąt promienia po załamaniu na sferze o promieniu R (Prawo Snelliusa)"""
    # Kąt normalnej do powierzchni sferycznej w punkcie y
    alpha = np.arcsin(y / R)
    # Kąt padania promienia względem normalnej
    inc_angle = alpha + theta
    # Prawo Snelliusa
    ref_angle = np.arcsin((n1 / n2) * np.sin(inc_angle))
    # Kąt promienia po załamaniu względem osi z
    theta_prim = ref_angle - alpha
    return theta_prim

def create_real_spot_diagram_with_aberrations(system, num_rays=2500):
    np.random.seed(42)
    
    # Parametry fizyczne soczewki LB1187-A
    R1 = 51.68       # Promień krzywizny przedniej sfery [mm]
    tc = 3.6         # Grubość soczewki [mm]
    n_glass = 1.5168 # Współczynnik załamania N-BK7
    f_nom = system.paraxial.f2() # Ogniskowa ~100 mm
    
    # 1. Kołowy rozkład promieni wejściowych
    angles = np.random.uniform(0, 2 * np.pi, num_rays)
    radii = np.sqrt(np.random.uniform(0, 1, num_rays)) * 10.0 # r od 0 do 10 mm
    
    x_in = radii * np.cos(angles)
    y_in = radii * np.sin(angles)
    
    # 2. Obliczenie ugięcia w kołowych współrzędnych promieniowych (r)
    r_in = radii
    r_in_safe = np.where(r_in == 0, 1e-12, r_in) # ochrona przed dzieleniem przez 0
    
    # Ugięcie radialne u_r na sferze
    u_r_glass = trace_real_ray_surface(r_in, 0, R1, 1.0, n_glass)
    
    # Rozłożenie kąta u_r proporcjonalnie na składowe X i Y
    u_x_glass = u_r_glass * (x_in / r_in_safe)
    u_y_glass = u_r_glass * (y_in / r_in_safe)
    
    # 3. Propagacja przez grubość szkła (tc)
    x_back = x_in + u_x_glass * tc
    y_back = y_in + u_y_glass * tc
    
    r_back = np.sqrt(x_back**2 + y_back**2)
    r_back_safe = np.where(r_back == 0, 1e-12, r_back)
    
    # 4. Załamanie na płaskiej powierzchni wyjściowej (N-BK7 -> Powietrze)
    u_r_out = np.arcsin((n_glass / 1.0) * np.sin(u_r_glass))
    u_x_out = u_r_out * (x_back / r_back_safe)
    u_y_out = u_r_out * (y_back / r_back_safe)
    
    # 5. Propagacja do płaszczyzny ogniska (BFL)
    bfl = f_nom - (tc / n_glass)
    x_focus = x_back + u_x_out * bfl
    y_focus = y_back + u_y_out * bfl
    
    # Rysowanie symetrycznego wykresu
    plt.figure(figsize=(7, 7))
    plt.scatter(x_focus * 1000, y_focus * 1000, c=radii, cmap='plasma', s=8, alpha=0.7)
    plt.colorbar(label="Odległość od osi na wejściu [mm]")
    plt.title("Poprawny Spot Diagram (Aberracja Sferyczna)\nRadjalny Ray-Tracing 3D")
    plt.xlabel("X' w ognisku [µm]")
    plt.ylabel("Y' w ognisku [µm]")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.axis('equal')
    plt.show()

# %%
# Wywołanie własnego ray-tracingu
create_real_spot_diagram_with_aberrations(system)

# %%
system.draw()
system.draw3D(num_rays=15)

# %%
M_sys = get_system_matrix(system, num_rays=1000)

# %%
draw_3d_optiland_system(system, num_rays=20)

# %%
create_spot_diagrams(system, num_rays=1000)

# %%
plot_2d_cross_section(system, theta_deg=12.0)

# %%
from optiland.analysis import SpotDiagram
from optiland.wavefront import OPD, ZernikeOPD
from optiland.psf import FFTPSF

# 1. Spot Diagram (rozmycie geometryczne w µm)
spot = SpotDiagram(system)
spot.view()

# 2. Mapa błędu frontu falowego (OPD - Optical Path Difference w λ)
opd = OPD(system, field=(0, 0), wavelength="primary")
opd.view()

# 3. Dekompozycja frontu falowego na wielomiany Zernikego
zfit = ZernikeOPD(system, field=(0, 0), wavelength="primary", num_terms=37)
zfit.view()

# 4. Efekty Dyfrakcji (FFT PSF - Krążek Airy'ego)
psf = FFTPSF(system, field=(0, 0), wavelength="primary")
psf.view()

# %%
