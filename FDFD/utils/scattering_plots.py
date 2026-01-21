# scattering_plots.py
import os
import sys
import datetime
import importlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams, gridspec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import config
import cupy as cp

# Reload config if needed
importlib.reload(config)
import pdb; 
# Set default plotting style and fonts
plt.style.use('dark_background')
rcParams.update({
    'figure.figsize': (15, 15),
    'axes.facecolor': '#000000',
    'grid.color': 'gray',
    'grid.alpha': 0.2,
    'axes.labelcolor': 'white',
    'xtick.color': 'white',
    'ytick.color': 'white',
    'font.size': 14,
    'axes.labelsize': 14,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 14
})

class ScatteringPlotter:
    """
    A class for generating scattering plots (polar, heatmap, spherical, cylindrical)
    using a reduced number (~12) of evenly spaced slices.
    
    The __init__ method clears GPU memory and, if provided, converts and plots the
    integration contour (scaled_contour and dx) to ensure consistency.
    """
    def __init__(self, scaled_contour=None, dx=None, results_dir=None):
        # Free GPU memory
        cp.get_default_memory_pool().free_all_blocks()
        self.contour_meters = None
        if (scaled_contour is not None) and (dx is not None):
            # Convert the contour to physical units (meters)
            self.contour_meters = scaled_contour * dx
  
    def plot_spherical_scattering_distribution(self, far_field_data, theta_vals, phi_vals,
                                                 output_dir=".", prefix="spherical_"):
        pdb.set_trace()
        """
        Generate 5 plots for spherical scattering data:
          1) Linear vs. θ for ~12 evenly spaced φ slices.
          2) Polar vs. θ for those φ slices.
          3) Linear vs. φ for ~12 evenly spaced θ slices.
          4) Polar vs. φ for those θ slices.
          5) A heat map (in dB).
        """
        os.makedirs(output_dir, exist_ok=True)

        def normalize_intensity(intensity):
            mval = np.max(np.abs(intensity))
            return intensity / mval if mval > 1e-15 else intensity

        # (1) Linear vs. θ for selected φ slices
        plt.figure(figsize=(10, 8))
        phi_inds = np.linspace(0, len(phi_vals) - 1, 12, dtype=int)
        for j in phi_inds:
            intensity = normalize_intensity(np.abs(far_field_data[:, j]))
            plt.plot(np.degrees(theta_vals), intensity, linewidth=1, alpha=0.7)
        plt.xlabel("Polar Angle θ (degrees)")
        plt.ylabel("Normalized Intensity")
        plt.title("Spherical: Intensity vs. θ (Linear)")
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 180)
        plt.ylim(0, 1.05)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{prefix}theta_linear.png"), dpi=300)
        plt.close()

        # (2) Polar vs. θ for selected φ slices
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='polar')
        for j in phi_inds:
            intensity = normalize_intensity(np.abs(far_field_data[:, j]))
            full_theta = np.concatenate([theta_vals, 2*np.pi - theta_vals[::-1]])
            full_intensity = np.concatenate([intensity, intensity[::-1]])
            ax.plot(full_theta, full_intensity, linewidth=1, alpha=0.7)
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_title("Spherical: Polar vs. θ")
        ax.set_rmax(1.0)
        ax.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{prefix}theta_polar.png"), dpi=300)
        plt.close()

        # (3) Linear vs. φ for selected θ slices
        plt.figure(figsize=(10, 8))
        theta_inds = np.linspace(0, len(theta_vals) - 1, 12, dtype=int)
        for i in theta_inds:
            intensity = normalize_intensity(np.abs(far_field_data[i, :]))
            plt.plot(np.degrees(phi_vals), intensity, linewidth=1, alpha=0.7)
        plt.xlabel("Azimuthal Angle φ (degrees)")
        plt.ylabel("Normalized Intensity")
        plt.title("Spherical: Intensity vs. φ (Linear)")
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 360)
        plt.ylim(0, 1.05)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{prefix}phi_linear.png"), dpi=300)
        plt.close()

        # (4) Polar vs. φ for selected θ slices
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='polar')
        for i in theta_inds:
            intensity = normalize_intensity(np.abs(far_field_data[i, :]))
            ax.plot(phi_vals, intensity, linewidth=1, alpha=0.7)
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_title("Spherical: Polar vs. φ")
        ax.set_rmax(1.0)
        ax.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{prefix}phi_polar.png"), dpi=300)
        plt.close()

        # (5) Heat map in dB
        F_abs = np.abs(far_field_data)
        mval = np.max(F_abs)
        mval = mval if mval > 1e-15 else 1.0
        F_norm = F_abs / mval
        F_dB = 20 * np.log10(np.maximum(F_norm, 1e-6))
        F_dB = np.clip(F_dB, -40, 0)
        plt.figure(figsize=(12, 8))
        X, Y = np.meshgrid(np.degrees(phi_vals), np.degrees(theta_vals))
        plt.pcolormesh(X, Y, F_dB, cmap='jet', shading='auto', vmin=-40, vmax=0)
        plt.colorbar(label='Far Field (dB)')
        plt.xlabel("Azimuthal Angle φ (degrees)")
        plt.ylabel("Polar Angle θ (degrees)")
        plt.title("Spherical Heat Map (dB)")
        plt.grid(True, alpha=0.3, linestyle="--")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{prefix}spherical_heatmap_dB.png"), dpi=300)
        plt.close()

    def plot_cylindrical_scattering_distribution(self, far_field_data, z_vals, phi_vals,
                                                   output_dir=".", prefix="cyl_"):
        """
        Generate 4 plots for cylindrical scattering data:
          1) Polar vs. φ for ~12 evenly spaced z slices.
          2) Linear vs. φ for those z slices.
          3) Linear vs. z for ~12 evenly spaced φ slices.
          4) A heat map (in dB).
        """
        os.makedirs(output_dir, exist_ok=True)

        def normalize_intensity(intensity):
            mval = np.max(np.abs(intensity))
            return intensity / mval if mval > 1e-15 else intensity

        # (1) Polar vs. φ for ~12 evenly spaced z slices
        plt.figure(figsize=(10, 10))
        ax = plt.subplot(111, projection="polar")
        z_inds = np.linspace(0, len(z_vals)-1, 12, dtype=int)
        for i in z_inds:
            intensity = normalize_intensity(np.abs(far_field_data[i, :]))
            ax.plot(phi_vals, intensity, linewidth=1, alpha=0.7)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_thetagrids(np.arange(0, 360, 30))
        ax.set_rlabel_position(45)
        ax.set_title("Cylindrical: Polar vs. φ")
        ax.set_rmax(1.0)
        ax.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{prefix}polar_phi.png"), dpi=300)
        plt.close()

        # (2) Linear vs. φ for ~12 evenly spaced z slices
        plt.figure(figsize=(10, 8))
        for i in z_inds:
            intensity = normalize_intensity(np.abs(far_field_data[i, :]))
            plt.plot(np.degrees(phi_vals), intensity, linewidth=1, alpha=0.7)
        plt.xlabel("Azimuthal Angle φ (degrees)")
        plt.ylabel("Normalized Intensity")
        plt.title("Cylindrical: Intensity vs. φ (Linear)")
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 360)
        plt.ylim(0, 1.05)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{prefix}linear_phi.png"), dpi=300)
        plt.close()

        # (3) Linear vs. z for ~12 evenly spaced φ slices
        plt.figure(figsize=(10, 8))
        phi_inds = np.linspace(0, len(phi_vals)-1, 12, dtype=int)
        for j in phi_inds:
            intensity = normalize_intensity(np.abs(far_field_data[:, j]))
            plt.plot(z_vals, intensity, linewidth=1, alpha=0.7)
        plt.xlabel("z position (m)")
        plt.ylabel("Normalized Intensity")
        plt.title("Cylindrical: Intensity vs. z (Linear)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{prefix}linear_z.png"), dpi=300)
        plt.close()

        # (4) Heat map (dB)
        F_abs = np.abs(far_field_data)
        mval = np.max(F_abs)
        mval = mval if mval > 1e-15 else 1.0
        F_norm = F_abs / mval
        F_dB = 20 * np.log10(np.maximum(F_norm, 1e-6))
        F_dB = np.clip(F_dB, -40, 0)
        plt.figure(figsize=(12, 8))
        PH_deg = np.degrees(phi_vals)
        X, Y = np.meshgrid(PH_deg, z_vals)
        plt.pcolormesh(X, Y, F_dB, cmap='jet', shading='auto', vmin=-40, vmax=0)
        plt.colorbar(label='Cylindrical (dB)')
        plt.xlabel("Azimuthal Angle φ (degrees)")
        plt.ylabel("z position (m)")
        plt.title("Cylindrical Heat Map (dB)")
        plt.grid(True, alpha=0.3, linestyle="--")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{prefix}heatmap_dB.png"), dpi=300)
        plt.close()

    @staticmethod
    def visualize_saved_far_field(data_path, output_dir='.'):
        """
        Load and visualize a saved far-field data file.
        """
        os.makedirs(output_dir, exist_ok=True)
        print(f"Loading far-field data from {data_path}")
        F = np.load(data_path)
        print(f"Data shape: {F.shape}")
        print(f"Contains NaN: {np.isnan(F).any()}")
        print(f"Contains Inf: {np.isinf(F).any()}")
        print(f"Min value: {np.abs(F).min()}, Max value: {np.abs(F).max()}")

        num_theta, num_phi = F.shape
        theta_vals = np.linspace(0, np.pi, num_theta)
        phi_vals = np.linspace(0, 2*np.pi, num_phi)
        THETA, PHI = np.meshgrid(theta_vals, phi_vals, indexing='ij')

        if np.isnan(F).any() or np.isinf(F).any():
            print("Cleaning NaN/Inf values in data")
            F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)

        F_abs = np.abs(F)
        max_val = np.max(F_abs)
        if max_val < 1e-10:
            print("WARNING: Maximum far-field value is near zero, using 1.0 instead")
            max_val = 1.0
        F_norm = F_abs / max_val

        try:
            plt.figure(figsize=(10, 8))
            plt.imshow(F_abs, aspect='auto', cmap='viridis')
            plt.colorbar(label='|F|')
            plt.title('Far Field Amplitude')
            plt.xlabel('Phi Index')
            plt.ylabel('Theta Index')
            plt.savefig(os.path.join(output_dir, 'far_field_direct_heatmap.png'), dpi=200)
            plt.close()
        except Exception as e:
            print(f"Error creating heatmap: {e}")

        try:
            plt.figure(figsize=(8, 8))
            theta_eq_idx = len(theta_vals) // 2
            phi_pattern = F_norm[theta_eq_idx, :]
            phi_db = 20 * np.log10(np.maximum(phi_pattern, 1e-6))
            phi_db = np.clip(phi_db, -30, 0)

            ax = plt.subplot(111, projection='polar')
            ax.plot(phi_vals, phi_db, 'r-', linewidth=2)
            ax.set_theta_zero_location('N')
            ax.set_theta_direction(-1)
            ax.set_rlim([-30, 0])
            ax.set_title('Far Field at θ = 90°')
            ax.grid(True)
            plt.savefig(os.path.join(output_dir, 'far_field_direct_polar.png'), dpi=200)
            plt.close()
        except Exception as e:
            print(f"Error creating polar plot: {e}")

        print("Basic visualization completed")
        return True

    @staticmethod
    def create_robust_polar_plot(F, theta_vals, phi_vals, output_path):
        """
        Create a robust polar plot that works even when field data is near zero.
        """
        plt.figure(figsize=(10, 10))
        theta_eq_idx = len(theta_vals) // 2
        phi_pattern = F[theta_eq_idx, :]
        print(f"Phi pattern min: {np.min(np.abs(phi_pattern))}, max: {np.max(np.abs(phi_pattern))}")
        if np.all(np.abs(phi_pattern) < 1e-10):
            print("WARNING: All values are near zero. Using artificial data for visualization.")
            phi_pattern = 0.1 + 0.9 * np.abs(np.sin(4 * phi_vals))
        p95 = np.percentile(np.abs(phi_pattern), 95)
        if p95 < 1e-10:
            p95 = 1.0
        normalized = np.abs(phi_pattern) / p95
        db_values = 20 * np.log10(np.maximum(normalized, 0.01))
        db_values = np.clip(db_values, -20, 0)
        ax = plt.subplot(111, projection='polar')
        ax.plot(phi_vals, db_values, 'r-', linewidth=3)
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_rlim([-20, 0])
        ax.set_title('Far Field at θ = 90° (equator)')
        ax.grid(True)
        plt.figtext(0.02, 0.02, f"Data range: {np.min(np.abs(phi_pattern)):.2e} to {np.max(np.abs(phi_pattern)):.2e}", fontsize=8)
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"Polar plot saved to {output_path}")
        return True


def plot_polar_intensity_vs_phi_fixed_thetas(theta_vals, phi_vals, intensity_2D, fixed_thetas_deg, title, save_path):
    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)
    
    phi_deg = np.degrees(phi_vals)

    for theta_deg in fixed_thetas_deg:
        theta_rad = np.radians(theta_deg)
        idx_theta = (np.abs(theta_vals - theta_rad)).argmin()
        
        intensity = intensity_2D[idx_theta, :]

        # Sort by phi to avoid chaotic connections
        sort_idx = np.argsort(phi_vals)
        sorted_phi = phi_vals[sort_idx]
        sorted_intensity = intensity[sort_idx]

        ax.plot(sorted_phi, sorted_intensity, label=f'θ = {theta_deg:.1f}°')

    ax.set_theta_zero_location('E')
    ax.set_theta_direction(-1)
    ax.set_title(title)
    ax.legend()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_polar_intensity_vs_theta_fixed_phis(theta_vals, phi_vals, intensity_2D, fixed_phis_deg, title, save_path):
    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)
    
    theta_deg = np.degrees(theta_vals)

    for phi_deg_fixed in fixed_phis_deg:
        phi_rad_fixed = np.radians(phi_deg_fixed)
        idx_phi = (np.abs(phi_vals - phi_rad_fixed)).argmin()
        
        intensity = intensity_2D[:, idx_phi]

        # Sort by theta to avoid chaotic connections
        sort_idx = np.argsort(theta_vals)
        sorted_theta = theta_vals[sort_idx]
        sorted_intensity = intensity[sort_idx]

        ax.plot(sorted_theta, sorted_intensity, label=f'φ = {phi_deg_fixed:.1f}°')

    ax.set_theta_zero_location('E')
    ax.set_theta_direction(-1)
    ax.set_title(title)
    ax.legend()
    plt.savefig(save_path, dpi=300)
    plt.close()



def plot_polar_intensity_vs_phi_fixed_thetas(theta, phi, intensity, desired_theta_degs, title, save_path):
    """
    Plots polar intensity as a function of phi for fixed theta angles.
    """
    theta_deg = np.rad2deg(theta)
    phi_deg = np.rad2deg(phi)

    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)

    for theta_fix_deg in desired_theta_degs:
        # Find closest theta index
        idx = np.argmin(np.abs(theta_deg - theta_fix_deg))
        intensity_at_theta = intensity[idx, :]
        
        # Ensure the data wraps around to complete the circle smoothly
        phi_plot = np.append(phi, phi[0])
        intensity_plot = np.append(intensity_at_theta, intensity_at_theta[0])
        
        ax.plot(phi_plot, intensity_plot, label=f"θ = {theta_deg[idx]:.1f}°")

    ax.set_theta_zero_location('E')
    ax.set_theta_direction(-1)
    plt.title(title)
    plt.legend(loc='upper right', bbox_to_anchor=(1.1, 1.1))
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_polar_intensity_vs_theta_fixed_phis(theta, phi, intensity, desired_phi_degs, title, save_path):
    """
    Plots polar intensity as a function of theta for fixed phi angles.
    """
    theta_deg = np.rad2deg(theta)
    phi_deg = np.rad2deg(phi)

    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)

    for phi_fix_deg in desired_phi_degs:
        # Find closest phi index
        idx = np.argmin(np.abs(phi_deg - phi_fix_deg))
        intensity_at_phi = intensity[:, idx]

        # Ensure the data wraps around to complete the circle smoothly
        theta_plot = np.append(theta, theta[0])
        intensity_plot = np.append(intensity_at_phi, intensity_at_phi[0])

        ax.plot(theta_plot, intensity_plot, label=f"φ = {phi_deg[idx]:.1f}°")

    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    plt.title(title)
    plt.legend(loc='upper right', bbox_to_anchor=(1.1, 1.1))
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_spherical_surface(theta, phi, intensity, title, save_path=None):
    """
    Plots a 3D spherical far-field intensity surface.

    theta, phi: 1D arrays (radians)
    intensity: 2D array (theta, phi)
    """
    TH, PH = np.meshgrid(theta, phi, indexing='ij')
    R = 1 + intensity  # push outwards for better shape contrast
    X = R * np.sin(TH) * np.cos(PH)
    Y = R * np.sin(TH) * np.sin(PH)
    Z = R * np.cos(TH)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(X, Y, Z, facecolors=plt.cm.viridis(intensity / np.max(intensity)),
                           rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)

    mappable = plt.cm.ScalarMappable(cmap='viridis')
    mappable.set_array(intensity)
    fig.colorbar(mappable, ax=ax, shrink=0.5, aspect=10, label='Normalized Intensity')

    ax.set_box_aspect([1, 1, 1])
    ax.set_title(title)
    ax.axis('off')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_cylindrical_surface(phi, z, intensity, title, save_path=None):
    """
    Plots a 3D cylindrical far-field intensity surface with end caps.

    phi: 1D array in radians (azimuth)
    z: 1D array (height)
    intensity: 2D array (z, phi)
    """
    # Normalize intensity for coloring
    norm_intensity = intensity / np.max(intensity)

    # Main cylinder surface
    PHI, Z = np.meshgrid(phi, z)
    R = 1 # Use a constant radius for the cylinder body
    X = R * np.cos(PHI)
    Y = R * np.sin(PHI)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Plot the cylinder wall
    surf = ax.plot_surface(X, Y, Z, facecolors=plt.cm.plasma(norm_intensity),
                           rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)

    # Top and bottom caps
    r_cap = np.linspace(0, R, 50)
    p_cap = np.linspace(0, 2 * np.pi, 50)
    R_cap, P_cap = np.meshgrid(r_cap, p_cap)
    X_cap = R_cap * np.cos(P_cap)
    Y_cap = R_cap * np.sin(P_cap)

    # Top cap
    z_top = np.max(z)
    Z_top = np.full_like(X_cap, z_top)
    color_top = plt.cm.plasma(norm_intensity[-1, :].mean())
    ax.plot_surface(X_cap, Y_cap, Z_top, color=color_top, linewidth=0, antialiased=False, shade=False)

    # Bottom cap
    z_bottom = np.min(z)
    Z_bottom = np.full_like(X_cap, z_bottom)
    color_bottom = plt.cm.plasma(norm_intensity[0, :].mean())
    ax.plot_surface(X_cap, Y_cap, Z_bottom, color=color_bottom, linewidth=0, antialiased=False, shade=False)

    # Colorbar
    mappable = plt.cm.ScalarMappable(cmap='plasma')
    mappable.set_array(intensity)
    fig.colorbar(mappable, ax=ax, shrink=0.5, aspect=10, label='Normalized Intensity')

    ax.set_box_aspect([1, 1, 1.5]) # Adjust aspect ratio
    ax.set_title(title)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.axis('off')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_3d_far_field_save(theta, phi, intensity, title_prefix, save_path):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    theta = np.asarray(theta)
    phi   = np.asarray(phi)
    I     = np.asarray(intensity)
    Th, Ph = np.meshgrid(theta, phi, indexing='ij')
    r = I
    X = r * np.sin(Th) * np.cos(Ph)
    Y = r * np.sin(Th) * np.sin(Ph)
    Z = r * np.cos(Th)

    fig = plt.figure(figsize=(12, 6))
    for i, elev in enumerate([30, 90]):
        ax = fig.add_subplot(1, 2, i+1, projection='3d')
        surf = ax.plot_surface(X, Y, Z, facecolors=plt.cm.viridis(I), rstride=1, cstride=1, antialiased=False)
        ax.set_title(f"{title_prefix} (View {i+1})")
        ax.set_box_aspect([1,1,1])
        ax.set_xlim([-1, 1]); ax.set_ylim([-1, 1]); ax.set_zlim([-1, 1])
        ax.view_init(elev=elev, azim=30)
        m = plt.cm.ScalarMappable(cmap=plt.cm.viridis)
        m.set_array(I)
        fig.colorbar(m, ax=ax, shrink=0.6, label='Normalized Intensity')
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

# New: 3D scatter plot of far-field intensity
def scatter_3d_far_field(theta, phi, intensity, title_prefix, save_path):
    """
    3D scatter of far-field intensity: radius*intensity, colored by intensity.
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    theta = np.asarray(theta)
    phi   = np.asarray(phi)
    I     = np.asarray(intensity)
    Th, Ph = np.meshgrid(theta, phi, indexing='ij')
    # radius scaled by intensity
    r = I
    X = r * np.sin(Th) * np.cos(Ph)
    Y = r * np.sin(Th) * np.sin(Ph)
    Z = r * np.cos(Th)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(
        X.ravel(), Y.ravel(), Z.ravel(),
        c=I.ravel(), cmap=plt.cm.viridis,
        s=( 5), # size ~ intensity
        depthshade=True
    )
    ax.set_title(title_prefix)
    ax.set_box_aspect([1,1,1])
    ax.set_xlim([-1, 1]); ax.set_ylim([-1, 1]); ax.set_zlim([-1, 1])
    fig.colorbar(sc, ax=ax, shrink=0.6, label='Normalized Intensity')
    fig.savefig(save_path.replace('.png','_scatter.png'), dpi=300, bbox_inches='tight')
    #add x y z labels
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.close(fig)
