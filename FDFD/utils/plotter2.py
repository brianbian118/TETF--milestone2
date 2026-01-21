import math
import os
import re
from matplotlib import cm
from matplotlib.lines import Line2D
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.patches import Circle, Patch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from . import config
import importlib
import gc
from scipy.interpolate import RegularGridInterpolator, griddata
import os
import matplotlib as mpl


# Reload config in case SAVE_DIR has changed
importlib.reload(config) if 'importlib' in globals() else None

# Force non-interactive backend
mpl.use('Agg')

# =============================================================================
# Helper: compute_figsize
# =============================================================================

def compute_figsize(nrows: int,
                    ncols: int,
                    base_size: float = 6.0) -> tuple[float, float]:
    """
    Return a figure size (width, height) so that each subplot cell is
    approximately `base_size x base_size` inches.
    """
    return (base_size * ncols + 1, base_size * nrows)

# Default size per subplot (in inches)
BASE_SIZE = 8.0

# =============================================================================
# Utility Functions
# =============================================================================

def sanitize_filename(name: str) -> str:
    """
    Remove characters invalid in file names.
    """
    return re.sub(r'[<>:\\"/\\|?*]', '', name)

def get_save_path(title: str, save_path: str = None) -> str:
    """
    Determine final save path: if save_path is provided, use it;
    otherwise build from config.SAVE_DIR and sanitized title.
    """
    if save_path:
        return save_path
    safe = sanitize_filename(title)
    return os.path.join(config.SAVE_DIR, safe + ".png")

def _normalize(array: np.ndarray) -> np.ndarray:
    """
    Normalize an array by its maximum absolute value.
    """
    maxv = np.max(np.abs(array))
    return array / maxv if maxv > 1e-15 else array

def compute_slice_vlims_2d(slice_2d: np.ndarray,
                           pml_lo_x: int, pml_hi_x: int,
                           pml_lo_y: int, pml_hi_y: int) -> tuple:
    """
    Compute vmin/vmax for a 2D slice ignoring PML margins.
    """
    Ny, Nx = slice_2d.shape
    x_start = max(pml_lo_x, 0)
    x_end   = min(Nx - pml_hi_x, Nx)
    y_start = max(pml_lo_y, 0)
    y_end   = min(Ny - pml_hi_y, Ny)
    region = slice_2d[y_start:y_end, x_start:x_end]
    # Handle potential empty region (e.g., if the PML spans the entire slice)
    if region.size == 0:
        # Fall back to the whole slice to avoid zero‐size reduction errors
        m = np.max(np.abs(np.real(slice_2d))) if slice_2d.size else 0.0
    else:
        m = np.max(np.abs(np.real(region)))

    # Ensure m is positive and non-zero to avoid identical vmin/vmax
    if m < 1e-15:
        m = 1e-15
    return (-m, m)

def handle_masked_data(data, fill_value=None):
    """
    If `data` is a NumPy MaskedArray, replace masked entries with `fill_value` (or NaN).
    Otherwise, just return `data` unchanged.
    """
    if isinstance(data, np.ma.MaskedArray):
        if fill_value is not None:
            return data.filled(fill_value)
        # For floating‐point arrays, default to NaN; for ints, default to 0
        if np.issubdtype(data.dtype, np.floating):
            return data.filled(np.nan)
        elif np.issubdtype(data.dtype, np.integer):
            return data.filled(0)
        else:
            return data.filled(0)
    else:
        return data
    
# =============================================================================
# Plot Style Management
# =============================================================================
class PlotStyle:
    """
    Manage global plot styles across all plotter classes.
    """
    STYLES = {
        'dark': {
            'mpl_style':        'dark_background',
            'axes.facecolor':   'none',
            'figure.facecolor': '#000000',
            'axes.labelcolor':  'white',
            'xtick.color':      'white',
            'ytick.color':      'white',
            'grid.color':       'gray',
            'grid.alpha':       0.2,
            'axes3d.grid':      True,
        },
        'light': {
            'mpl_style': 'default',
            'axes.facecolor': 'white',
            'figure.facecolor': 'white',
            'axes.labelcolor': 'black',
            'xtick.color': 'black',
            'ytick.color': 'black',
            'grid.color': 'black',
            'grid.alpha': 0.4,
            'axes3d.grid': True,
        },
        'neutral': {
            'mpl_style': 'seaborn-v0_8-muted',
            'axes.facecolor': 'none',
            'figure.facecolor': '#F0F0F0',
            'axes.labelcolor': 'black',
            'xtick.color': 'black',
            'ytick.color': 'black',
            'grid.color': 'gray',
            'grid.alpha': 0.3,
        },
        'clean': {
            'mpl_style': 'default',
            'axes.facecolor': 'none',
            'figure.facecolor': 'none',
            'axes.labelcolor': 'none',
            'xtick.color': 'none',
            'ytick.color': 'none',
            'grid.color': 'none',
            'grid.alpha': 0.0,
            'axes3d.grid': False,
            'xtick.major.size': 0,
            'ytick.major.size': 0,
            'xtick.minor.size': 0,
            'ytick.minor.size': 0,
        }
    }

    @staticmethod
    def apply(style_name: str = 'dark', font_size: int = 24):
        """
        Apply the selected style and font sizing to all plots.
        """
        style = PlotStyle.STYLES.get(style_name, PlotStyle.STYLES['light'])
        plt.style.use(style['mpl_style'])
        mpl.rcParams['font.size'] = font_size
        mpl.rcParams['axes.labelsize'] = font_size
        mpl.rcParams['xtick.labelsize'] = font_size 
        mpl.rcParams['ytick.labelsize'] = font_size 
        mpl.rcParams['legend.fontsize'] = font_size 
        mpl.rcParams['figure.titlesize'] = font_size
        for key, val in style.items():
            if key == 'mpl_style':
                continue
            mpl.rcParams[key] = val
        mpl.rcParams['axes.prop_cycle'] = mpl.cycler(color=plt.cm.tab10.colors)

# =============================================================================
# Base Plotter Class
# =============================================================================

class BasePlotter:
    """
    Base class for plotters that handles style application and result directory.
    """
    def __init__(self, results_dir: str = None,
                 style: str = 'light', font_size: int = 24):
        self.results_dir = results_dir or config.SAVE_DIR
        os.makedirs(self.results_dir, exist_ok=True)
        self.style = style
        self.font_size = font_size
        PlotStyle.apply(self.style, self.font_size)

# =============================================================================
# EM Wave Triad Plotting
# =============================================================================
def compute_triad_vectors(theta_deg, phi_deg, pol_angle_deg=0.0):
    """
    Computes and returns the mutually orthogonal unit vectors (k̂, Ê, Ĥ)
    for a Transverse Electro-Magnetic (TEM) plane wave.
    """
    θ, ϕ, α = np.deg2rad([theta_deg, phi_deg, pol_angle_deg])

    k_hat = np.array([
        np.sin(θ) * np.cos(ϕ),
        np.sin(θ) * np.sin(ϕ),
        np.cos(θ)
    ], dtype=float)
    k_hat /= np.linalg.norm(k_hat)

    x_hat = np.array([1.0, 0.0, 0.0])
    y_hat = np.array([0.0, 1.0, 0.0])
    p1 = x_hat - np.dot(x_hat, k_hat) * k_hat
    if np.linalg.norm(p1) < 1e-8:
        p1 = y_hat - np.dot(y_hat, k_hat) * k_hat
    p1 /= np.linalg.norm(p1)

    p2 = np.cross(k_hat, p1)
    p2 /= np.linalg.norm(p2)

    E_hat = np.cos(α) * p1 + np.sin(α) * p2
    H_hat = np.cross(k_hat, E_hat)
    H_hat /= np.linalg.norm(H_hat)

    return k_hat, E_hat, H_hat

def plot_em_wave_triad(
        k_hat, E_hat, H_hat,
        wavelength=1.0, length=1.0, n_points=300,
        amp_ratio=0.15, phase_offset=-360,
        view_elev=20, view_azim=45,
        show_orthogonality=True,
        shape=None,               # 'cylinder' or 'sphere'
        pol_angle_deg=0.0,
        theta_deg=0.0,
        phi_deg=0.0,
        results_dir="results/ortho_triads"
    ):
    """
    Draw a 3-D TEM wave and optionally a shape (cylinder or sphere) at the origin,
    with multiple transparent wavefronts to show incidence on the shape,
    displayed in three side-by-side views.
    """
    PlotStyle.apply('light')

    # Normalize direction vectors
    k = k_hat / np.linalg.norm(k_hat)
    e = E_hat / np.linalg.norm(E_hat)
    h = H_hat / np.linalg.norm(H_hat)

    # Compute wave data
    s = np.linspace(0, length, n_points)
    phase_offset_rad = np.deg2rad(phase_offset)
    phase = 2 * np.pi * s / wavelength + phase_offset_rad
    E_amp = amp_ratio * wavelength * np.sin(phase)
    H_amp = amp_ratio * wavelength * np.sin(phase) / 3
    origins = np.outer(s, k)                      # (n_points, 3)
    tips_E = origins + E_amp[:, None] * e         # (n_points, 3)
    tips_H = origins + H_amp[:, None] * h         # (n_points, 3)

    # collect all coordinates for axis‐limit calculation
    all_x = np.hstack([tips_E[:,0], tips_H[:,0], origins[:,0]])
    all_y = np.hstack([tips_E[:,1], tips_H[:,1], origins[:,1]])
    all_z = np.hstack([tips_E[:,2], tips_H[:,2], origins[:,2]])

    # Setup figure with three 3D subplots
    fig = plt.figure(figsize=compute_figsize(1, 3, base_size=BASE_SIZE))
    views = [
        (30, 45),   # wave‐current perspective
        (100, 0),   # top‐down
        (10, 90)    # front‐on
    ]
    axes = [fig.add_subplot(1, 3, i + 1, projection='3d') for i in range(3)]

    for ax, (elev, azim) in zip(axes, views):
        ax.view_init(elev=elev, azim=azim)

        # ---------------------------------------
        # 1) Draw wavefront planes (if requested)
        # ---------------------------------------
        if show_orthogonality:
            u = np.linspace(-length * 0.5, length * 0.5, 15)
            U, V = np.meshgrid(u, u)
            Xp = U * e[0] + V * h[0]
            Yp = U * e[1] + V * h[1]
            Zp = U * e[2] + V * h[2]
            fronts = np.linspace(-0.5 * length, 0.5 * length, 3)
            for s0 in fronts:
                Xw = Xp + k[0] * s0
                Yw = Yp + k[1] * s0
                Zw = Zp + k[2] * s0
                ax.plot_surface(
                    Xw, Yw, Zw,
                    color="#14C8F9", alpha=0.125, linewidth=0,
                    zorder=0  # lowest zorder so everything else goes on top
                )
                all_x = np.hstack([all_x, Xw.ravel()])
                all_y = np.hstack([all_y, Yw.ravel()])
                all_z = np.hstack([all_z, Zw.ravel()])

        # ---------------------------------------
        # 2) Draw shape at origin (sphere or cylinder)
        # ---------------------------------------
        if shape == 'cylinder':
            z = np.linspace(-1, 1, 50)
            theta = np.linspace(0, 2*np.pi, 50)
            Theta, Zc = np.meshgrid(theta, z)
            R = 0.1
            Xc = R * np.cos(Theta)
            Yc = R * np.sin(Theta)
            ax.plot_surface(
                Xc, Yc, Zc,
                color="#F2F21B", alpha=0.5, linewidth=0, zorder=1
            )
            all_x = np.hstack([all_x, Xc.ravel()])
            all_y = np.hstack([all_y, Yc.ravel()])
            all_z = np.hstack([all_z, Zc.ravel()])

        elif shape == 'sphere':
            u2 = np.linspace(0, 2 * np.pi, 50)
            v2 = np.linspace(0, np.pi, 50)
            U2, V2 = np.meshgrid(u2, v2)
            R = 0.1
            Xs = R * np.cos(U2) * np.sin(V2)
            Ys = R * np.sin(U2) * np.sin(V2)
            Zs = R * np.cos(V2)
            ax.plot_surface(
                Xs, Ys, Zs,
                color="#F2F21B", alpha=0.5, linewidth=0, zorder=1
            )
            all_x = np.hstack([all_x, Xs.ravel()])
            all_y = np.hstack([all_y, Ys.ravel()])
            all_z = np.hstack([all_z, Zs.ravel()])

        # ---------------------------------------
        # 3) Draw E and H curves (moderate zorder)
        # ---------------------------------------
        ax.plot(
            *tips_E.T, 'r-', lw=2,
            zorder=5
        )
        ax.plot(
            *tips_H.T, 'b-', lw=2,
            zorder=5
        )

        # ---------------------------------------
        # 4) Draw quiver arrows (slightly above curves)
        # ---------------------------------------
        stride = max(1, n_points // 15)
        mask = (np.abs(E_amp) + np.abs(H_amp)) > amp_ratio * wavelength * 0.1
        for j in range(0, n_points, stride):
            if not mask[j]:
                continue
            ax.quiver(
                *(origins[j]),
                *(tips_E[j] - origins[j]),
                color='r', lw=1.5,
                arrow_length_ratio=0.1,
                zorder=6
            )
            ax.quiver(
                *(origins[j]),
                *(tips_H[j] - origins[j]),
                color='b', lw=1.5,
                arrow_length_ratio=0.1,
                zorder=6
            )

        # ---------------------------------------
        # 5) Draw triad unit vectors at origin (slightly above arrows)
        # ---------------------------------------
        ax.quiver(
            0, 0, 0,
            *(k * length),
            color='k', lw=2.5,
            arrow_length_ratio=0.08,
            zorder=7
        )
        ax.plot(
            [0, e[0] * amp_ratio * wavelength],
            [0, e[1] * amp_ratio * wavelength],
            [0, e[2] * amp_ratio * wavelength],
            'r--', lw=2, alpha=0.7,
            zorder=7
        )
        ax.plot(
            [0, h[0] * amp_ratio * wavelength],
            [0, h[1] * amp_ratio * wavelength],
            [0, h[2] * amp_ratio * wavelength],
            'b--', lw=2, alpha=0.7,
            zorder=7
        )

        # ---------------------------------------
        # 6) Draw text labels last (highest zorder)
        # ---------------------------------------
        text_z = 8
        ax.text(
            *(k * length * 1.05),
            'k̂', color='k', fontsize=12, fontweight='bold',
            zorder=text_z
        )
        ax.text(
            *(e * amp_ratio * wavelength * 1.05),
            'Ê', color='r', fontsize=12, fontweight='bold',
            zorder=text_z
        )
        ax.text(
            *(h * amp_ratio * wavelength * 1.05),
            'Ĥ', color='b', fontsize=12, fontweight='bold',
            zorder=text_z
        )

        # If showing orthogonality, add θ, φ, α arcs with labels
        if show_orthogonality:
            # θ arc
            θ = np.deg2rad(theta_deg)
            z_hat = np.array([0, 0, 1.0])
            proj = np.array([k[0], k[1], 0.0])
            if np.linalg.norm(proj) > 1e-8:
                proj /= np.linalg.norm(proj)
                t = np.linspace(0, θ, 100)
                arcθ = np.cos(t)[:, None] * z_hat + np.sin(t)[:, None] * proj
                arcθ *= (wavelength * 0.3)
                ax.plot(
                    arcθ[:, 0], arcθ[:, 1], arcθ[:, 2],
                    color='orange', linestyle='--', lw=1.5,
                    zorder=6
                )
                mid = len(arcθ) // 2
                ax.text(
                    *(arcθ[mid] * 1.1),
                    'θ', color='orange', fontsize=10, fontweight='bold',
                    zorder=text_z
                )

            # φ arc
            ϕ = np.deg2rad(phi_deg)
            if phi_deg > 0.5:
                r = wavelength * 0.3
                t2 = np.linspace(0, ϕ, 100)
                arcφ = np.vstack((
                    np.cos(t2) * r,
                    np.sin(t2) * r,
                    np.zeros_like(t2)
                )).T
                ax.plot(
                    arcφ[:, 0], arcφ[:, 1], arcφ[:, 2],
                    color='yellow', linestyle='--', lw=1.5,
                    zorder=6
                )
                mid = len(arcφ) // 2
                ax.text(
                    *(arcφ[mid] * 1.2),
                    'φ', color='yellow', fontsize=10, fontweight='bold',
                    zorder=text_z
                )

            # α arc (polarization)
            α = np.deg2rad(pol_angle_deg)
            if pol_angle_deg > 0.5:
                base = np.array([1.0, 0.0, 0.0])
                tmp = base - (base.dot(k)) * k
                if np.linalg.norm(tmp) < 1e-8:
                    base = np.array([0.0, 1.0, 0.0])
                    tmp = base - (base.dot(k)) * k
                p1 = tmp / np.linalg.norm(tmp)
                p2 = np.cross(k, p1)
                p2 /= np.linalg.norm(p2)
                t3 = np.linspace(0, α, 100)
                arcα = (np.outer(np.cos(t3), p1) + np.outer(np.sin(t3), p2)) * (wavelength * 0.3)
                arcα += k * (wavelength * 0.15)
                ax.plot(
                    arcα[:, 0], arcα[:, 1], arcα[:, 2],
                    color='purple', linestyle='--', lw=1.5,
                    zorder=6
                )
                mid = len(arcα) // 2
                ax.text(
                    *(arcα[mid] * 1.1),
                    'α', color='purple', fontsize=10, fontweight='bold',
                    zorder=text_z
                )

        # ---------------------------------------
        # 7) Enforce 1:1:1 aspect ratio and symmetric limits
        # ---------------------------------------
        ax.set_box_aspect([1, 1, 1])
        lim = max(abs(all_x).max(), abs(all_y).max(), abs(all_z).max()) * 1.05
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)

        # ---------------------------------------
        # 8) Axes formatting
        # ---------------------------------------
        ax.set_xlabel('X', fontsize=12)
        ax.set_ylabel('Y', fontsize=12)
        ax.set_zlabel('Z', fontsize=12)
        ax.grid(True)
        ax.set_xticks([-lim, 0, lim])
        ax.set_yticks([-lim, 0, lim])
        ax.set_zticks([-lim, 0, lim])
        ax.set_xticklabels(['-', '0', '+'], fontsize=10)
        ax.set_yticklabels(['-', '0', '+'], fontsize=10)
        ax.set_zticklabels(['-', '0', '+'], fontsize=10)
        ax.tick_params(length=5)

        if ax is axes[-1]:
            handles = [
                Line2D([0], [0], color='r', lw=2, label='E'),
                Line2D([0], [0], color='b', lw=2, label='H'),
                Line2D([0], [0], color='k', lw=2, label='k')
            ]
            if show_orthogonality:
                handles.append(Patch(facecolor='#14C8F9', alpha=0.3, label='Incident Plane'))
            if shape:
                handles.append(Patch(facecolor='#F2F21B', alpha=0.5, label=shape.capitalize()))

            ax.legend(
                handles=handles,
                loc='center left',
                bbox_to_anchor=(1.02, 0.5),
                bbox_transform=ax.transAxes,
                frameon=False,
                fontsize=12
            )

    # ---------------------------------------
    # Save full "wave + triad" figure
    # ---------------------------------------
    os.makedirs(results_dir, exist_ok=True)
    filename = f"triad_wave_{theta_deg:.0f}_{phi_deg:.0f}_{pol_angle_deg:.0f}_{shape or 'none'}.png"
    fig.savefig(os.path.join(results_dir, filename), dpi=400, bbox_inches='tight')
    plt.close(fig)

def plot_incident_triad(
    theta_deg, phi_deg, pol_angle_deg=0.0,
    scale=1.0,
    title: str = None,
    results_dir="results",
    view_angles=None, arc_resolution=100
):
    """
    Plot the E–H–k triad for an incident plane wave from one or more camera views,
    then call `plot_em_wave_triad` to overlay the full wave on a sphere.

    - `title`: if not None, will be used as the figure's suptitle and as
      the base filename for saving the "triad‐only" plot. Otherwise, a
      default name (based on θ, φ, α) is used.
    - The "full wave" plot is still saved by `plot_em_wave_triad` under its own
      auto‐generated filename.
    """
    os.makedirs(results_dir, exist_ok=True)
    PlotStyle.apply('light')

    # Compute k̂, Ê, Ĥ
    k_hat, E_hat, H_hat = compute_triad_vectors(theta_deg, phi_deg, pol_angle_deg)

    if view_angles is None:
        view_angles = [(45, 45)]

    n_views = len(view_angles)
    fig = plt.figure(figsize=compute_figsize(1, n_views, base_size=BASE_SIZE + 2))
    axes = []
    for i, (elev, azim) in enumerate(view_angles, start=1):
        ax = fig.add_subplot(1, n_views, i, projection='3d')
        ax.view_init(elev=elev, azim=azim)

        # Draw triad at origin
        O = np.zeros(3)
        ax.quiver(*O, *(k_hat * scale), color='k', lw=2.5, arrow_length_ratio=0.08, zorder=5)
        ax.quiver(*O, *(E_hat * scale), color='r', lw=1.5, arrow_length_ratio=0.1, zorder=5)
        ax.quiver(*O, *(H_hat * scale), color='b', lw=1.5, arrow_length_ratio=0.1, zorder=5)

        # Label the tips
        ax.text(*(k_hat * scale * 1.05), 'k̂', color='k', fontsize=12, fontweight='bold', zorder=10)
        ax.text(*(E_hat * scale * 1.05), 'Ê', color='r', fontsize=12, fontweight='bold', zorder=10)
        ax.text(*(H_hat * scale * 1.05), 'Ĥ', color='b', fontsize=12, fontweight='bold', zorder=10)

        # Dashed reference lines for E and H directions
        ax.plot(
            [0, E_hat[0] * scale],
            [0, E_hat[1] * scale],
            [0, E_hat[2] * scale],
            'r--', lw=1, alpha=0.7, zorder=4
        )
        ax.plot(
            [0, H_hat[0] * scale],
            [0, H_hat[1] * scale],
            [0, H_hat[2] * scale],
            'b--', lw=1, alpha=0.7, zorder=4
        )

        # θ arc
        θ = np.deg2rad(theta_deg)
        z_hat = np.array([0, 0, 1.0])
        proj = np.array([k_hat[0], k_hat[1], 0.0])
        if np.linalg.norm(proj) > 1e-8:
            proj /= np.linalg.norm(proj)
            t = np.linspace(0, θ, arc_resolution)
            arcθ = np.cos(t)[:, None] * z_hat + np.sin(t)[:, None] * proj
            arcθ *= scale * 0.3  # shrink
            ax.plot(arcθ[:, 0], arcθ[:, 1], arcθ[:, 2], color='orange', linestyle='--', lw=1.5, zorder=6)
            mid = len(arcθ) // 2
            ax.text(*(arcθ[mid] * 1.1), 'θ', color='orange', fontsize=10, fontweight='bold', zorder=10)

        # φ arc
        ϕ = np.deg2rad(phi_deg)
        if phi_deg > 0.5:
            r = scale * 0.3
            t2 = np.linspace(0, ϕ, arc_resolution)
            arcφ = np.vstack((np.cos(t2) * r, np.sin(t2) * r, np.zeros_like(t2))).T
            ax.plot(arcφ[:, 0], arcφ[:, 1], arcφ[:, 2], color='yellow', linestyle='--', lw=1.5, zorder=6)
            mid = len(arcφ) // 2
            ax.text(*(arcφ[mid] * 1.2), 'φ', color='yellow', fontsize=10, fontweight='bold', zorder=10)

        # α arc
        α = np.deg2rad(pol_angle_deg)
        if pol_angle_deg > 0.5:
            base = np.array([1.0, 0.0, 0.0])
            tmp = base - (base.dot(k_hat)) * k_hat
            if np.linalg.norm(tmp) < 1e-8:
                base = np.array([0.0, 1.0, 0.0])
                tmp = base - (base.dot(k_hat)) * k_hat
            p1 = tmp / np.linalg.norm(tmp)
            p2 = np.cross(k_hat, p1)
            p2 /= np.linalg.norm(p2)
            t3 = np.linspace(0, α, arc_resolution)
            arcα = (np.outer(np.cos(t3), p1) + np.outer(np.sin(t3), p2)) * (scale * 0.3)
            arcα += k_hat * (scale * 0.15)
            ax.plot(arcα[:, 0], arcα[:, 1], arcα[:, 2], color='purple', linestyle='--', lw=1.5, zorder=6)
            mid = len(arcα) // 2
            ax.text(*(arcα[mid] * 1.1), 'α', color='purple', fontsize=10, fontweight='bold', zorder=10)

        # Enforce 1:1:1 aspect
        ax.set_box_aspect([1, 1, 1])

        # Centered limits
        lim = scale * 1.3
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)

        # Tick labels
        ax.set_xticks([-lim, 0, lim])
        ax.set_yticks([-lim, 0, lim])
        ax.set_zticks([-lim, 0, lim])
        ax.set_xticklabels(['-', '0', '+'], fontsize=10)
        ax.set_yticklabels(['-', '0', '+'], fontsize=10)
        ax.set_zticklabels(['-', '0', '+'], fontsize=10)
        ax.grid(True)
        ax.set_xlabel('X', fontsize=12)
        ax.set_ylabel('Y', fontsize=12)
        ax.set_zlabel('Z', fontsize=12)

        axes.append(ax)

    # If a title was provided, use it as suptitle
    if title is not None:
        fig.suptitle(title, fontsize=14)

    # Save the "triad‐only" figure
    if title:
        base = sanitize_filename(title)
        out_fname = base + ".png"
    else:
        out_fname = f"triad_only_{theta_deg:.0f}_{phi_deg:.0f}_{pol_angle_deg:.0f}.png"

    fig.savefig(os.path.join(results_dir, out_fname), dpi=400, bbox_inches='tight')
    plt.close(fig)

    # Now call the "full EM wave" version, using the first view from view_angles
    elev0, azim0 = view_angles[0]
    plot_em_wave_triad(
        k_hat, E_hat, H_hat,
        wavelength=1.0,
        length=scale,
        n_points=300,
        amp_ratio=0.15,
        phase_offset=-360,
        view_elev=elev0,
        view_azim=azim0,
        show_orthogonality=True,
        shape="sphere",
        pol_angle_deg=pol_angle_deg,
        theta_deg=theta_deg,
        phi_deg=phi_deg,
        results_dir=results_dir
    )

# =============================================================================
# Plot2D: 2D Scattering and Field Slices
# =============================================================================
class Plot2D(BasePlotter):
    """
    Generate 2D scattering/field slices: polar, linear, heatmap, cylindrical, etc.
    """

    def __init__(self, results_dir: str = None,
                 style: str = 'light', font_size: int = 18):
        super().__init__(results_dir, style, font_size)

    def _apply_style(self):
        PlotStyle.apply(self.style, self.font_size)

    def plot_spherical(self, data: np.ndarray, theta: np.ndarray,
                       phi: np.ndarray, title: str) -> None:
        """
        Generate:
          1) Equatorial polar plot (θ = 90°),
          2) Principal‐plane (φ=0°) linear plot,
          3) Heatmap overview (dB).
        """
        base = sanitize_filename(title)
        data = np.array(data)
        theta = np.array(theta)
        phi = np.array(phi)
        # Equatorial polar plot
        try:
            self._apply_style()
            fig, ax = plt.subplots(figsize=compute_figsize(1, 1, base_size=BASE_SIZE), subplot_kw={'projection':'polar'})
            theta_90_idx = np.argmin(np.abs(theta - np.pi/2))
            I = _normalize(np.abs(data[theta_90_idx, :]))
            phi_ext = np.concatenate([phi, [phi[0] + 2*np.pi]])
            I_ext   = np.concatenate([I,   [I[0]]])
            ax.plot(phi_ext, I_ext, linewidth=2.5, color='blue')
            ax.grid(True, alpha=0.7)
            ax.set_rticks([0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_rlabel_position(45)
            save_path = os.path.join(self.results_dir, f"{base}_equatorial.png")
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.plot_spherical – equatorial] Error: {e!r}")
        finally:
            plt.close('all')
        # Principal‐plane linear plot
        try:
            self._apply_style()
            fig, ax = plt.subplots(figsize=compute_figsize(1, 1, base_size=BASE_SIZE))
            phi_0_idx = np.argmin(np.abs(phi))
            I_0 = _normalize(np.abs(data[:, phi_0_idx]))
            ax.plot(np.degrees(theta), I_0, linewidth=2.5, color='red')
            ax.set_xlabel('θ (deg)', fontsize=self.font_size)
            ax.set_ylabel('Normalized Intensity', fontsize=self.font_size)
            ax.grid(True, alpha=0.7)
            ax.set_xlim(0, 180)
            ax.set_ylim(0, 1.05)
            save_path = os.path.join(self.results_dir, f"{base}_principal_plane.png")
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.plot_spherical – principal] Error: {e!r}")
        finally:
            plt.close('all')
        # Full Heatmap Overview
        try:
            self._apply_style()
            F = np.abs(data)
            Fn = _normalize(F)
            FdB = 20 * np.log10(np.clip(Fn, 1e-6, 1.0))
            theta_deg = np.degrees(theta)
            phi_deg   = np.degrees(phi)
            mask = theta_deg <= 180
            TH = theta_deg[mask]
            fig, ax = plt.subplots(figsize=compute_figsize(1, 1, base_size=BASE_SIZE))
            pcm = ax.pcolormesh(phi_deg, TH, FdB[mask, :], cmap='jet', vmin=-40, vmax=0, shading='auto')
            cbar = fig.colorbar(pcm, ax=ax, label='Normalized Intensity (dB)', pad=0.02)
            ax.set_xlabel('φ (deg)', fontsize=self.font_size)
            ax.set_ylabel('θ (deg)', fontsize=self.font_size)
            phi_0_deg   = phi_deg[np.argmin(np.abs(phi))]
            phi_180_deg = phi_deg[np.argmin(np.abs(phi - np.pi))]
            theta_90_deg = TH[np.argmin(np.abs(theta[mask] - np.pi/2))]
            ax.axhline(y=theta_90_deg,   color='blue', linestyle='--', alpha=0.7)
            ax.axvline(x=phi_0_deg,      color='red',  linestyle='--', alpha=0.7)
            ax.axvline(x=phi_180_deg,    color='red',  linestyle='-.', alpha=0.7)
            ax.grid(True, linestyle='--', alpha=0.5)
            fig.tight_layout(pad=1.0)
            save_path = os.path.join(self.results_dir, f"{base}_overview.png")
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.plot_spherical – heatmap] Error: {e!r}")
        finally:
            plt.close('all')

    def plot_cylindrical(self, data: np.ndarray,
                         z: np.ndarray, phi: np.ndarray,
                         title: str) -> None:
        """
        Generate cylindrical polar cuts:
          1) Midplane polar (z=0),
          2) z-profile at φ=0°,
          3) Heatmap overview (z vs φ).
        """
        base = sanitize_filename(title)
        data  = np.array(data)
        z_arr = np.array(z)
        phi_arr = np.array(phi)
        n_z, n_phi = len(z_arr), len(phi_arr)
        if data.shape == (n_phi, n_z):
            data = data.T
        elif data.shape != (n_z, n_phi):
            raise ValueError(f"Data shape {data.shape} mismatch with z ({n_z}) and phi ({n_phi})")
        # Midplane polar
        try:
            self._apply_style()
            fig, ax = plt.subplots(figsize=compute_figsize(1, 1, base_size=BASE_SIZE), subplot_kw={'projection':'polar'})
            if 0 in z_arr:
                z0_idx = np.where(z_arr == 0)[0][0]
            else:
                z0_idx = len(z_arr)//2
            I = _normalize(np.abs(data[z0_idx, :]))
            phi_ext = np.concatenate([phi_arr, [phi_arr[0] + 2*np.pi]])
            I_ext   = np.concatenate([I, [I[0]]])
            ax.plot(phi_ext, I_ext, linewidth=2.5, color='blue')
            ax.grid(True, alpha=0.7)
            ax.set_rticks([0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_rlabel_position(45)
            save_path = os.path.join(self.results_dir, f"{base}_midplane.png")
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.plot_cylindrical – midplane] Error: {e!r}")
        finally:
            plt.close('all')
        # Z-profile at φ=0°
        try:
            self._apply_style()
            fig, ax = plt.subplots(figsize=compute_figsize(1, 1, base_size=BASE_SIZE))
            phi_0_idx = np.argmin(np.abs(phi_arr))
            I_0 = _normalize(np.abs(data[:, phi_0_idx]))
            ax.plot(z_arr, I_0, linewidth=2.5, color='red')
            ax.set_xlabel('z (m)', fontsize=self.font_size)
            ax.set_ylabel('Normalized Intensity', fontsize=self.font_size)
            ax.grid(True, alpha=0.7)
            save_path = os.path.join(self.results_dir, f"{base}_axial_profile.png")
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.plot_cylindrical – axial] Error: {e!r}")
        finally:
            plt.close('all')
        # Heatmap overview (z vs φ)
        try:
            self._apply_style()
            fig, ax = plt.subplots(figsize=compute_figsize(1, 1, base_size=BASE_SIZE))
            data_norm = _normalize(np.abs(data))
            data_db = 20 * np.log10(np.clip(data_norm, 1e-6, 1.0))
            pcm = ax.pcolormesh(np.degrees(phi_arr), z_arr, data_db, cmap='jet', vmin=-40, vmax=0, shading='auto')
            cbar = fig.colorbar(pcm, ax=ax, label='Normalized Intensity (dB)', pad=0.02)
            ax.set_xlabel('φ (deg)', fontsize=self.font_size)
            ax.set_ylabel('z (m)', fontsize=self.font_size)
            phi_0_deg = np.degrees(phi_arr[np.argmin(np.abs(phi_arr))])
            phi_180_deg = np.degrees(phi_arr[np.argmin(np.abs(phi_arr - np.pi))])
            z0 = z_arr[np.argmin(np.abs(z_arr))] if np.min(np.abs(z_arr)) < 1e-10 else z_arr[len(z_arr)//2]
            ax.axhline(y=z0,       color='blue', linestyle='--', alpha=0.7)
            ax.axvline(x=phi_0_deg,   color='red',  linestyle='--', alpha=0.7)
            ax.axvline(x=phi_180_deg, color='red',  linestyle='-.', alpha=0.7)
            ax.grid(True, linestyle='--', alpha=0.5)
            fig.tight_layout(pad=1.0)
            save_path = os.path.join(self.results_dir, f"{base}_cylindrical_overview.png")
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.plot_cylindrical – heatmap] Error: {e!r}")
        finally:
            plt.close('all')
    def plot_slices_with_pml(self,
                            field3d, xvals, yvals, zvals,
                            pml_x_lo, pml_x_hi,
                            pml_y_lo, pml_y_hi,
                            pml_z_lo, pml_z_hi,
                            cmap='seismic_r',
                            title="",
                            x_slice=None, y_slice=None, z_slice=None,
                            pml_geometry='cartesian',
                            BC=(0,0,0),
                            alpha=1.0):
        """
        Plot 3 orthogonal slices of a 3D field, highlighting PML boundaries.
        """
        base = sanitize_filename(title)

        def find_slice_index(vals, target=None):
            if target is None:
                return np.argmin(np.abs(vals))
            return np.argmin(np.abs(vals - target))

        # Validate input arrays
        if field3d is None or not isinstance(field3d, np.ndarray) or field3d.ndim != 3:
            print(f"Warning: Invalid field3d data for {title}, skipping plot")
            return
        
        if len(xvals) == 0 or len(yvals) == 0 or len(zvals) == 0:
            print(f"Warning: Empty coordinate arrays for {title}, skipping plot")
            return

        # Find slice indices
        ix0 = find_slice_index(xvals, x_slice)
        iy0 = find_slice_index(yvals, y_slice)
        iz0 = find_slice_index(zvals, z_slice)

        # Validate slice indices
        Nx, Ny, Nz = field3d.shape
        ix0 = max(0, min(ix0, Nx-1))
        iy0 = max(0, min(iy0, Ny-1))
        iz0 = max(0, min(iz0, Nz-1))

        # Extract slices before any operations
        try:
            slice_xy = np.real(field3d[:, :, iz0]).T
            slice_xz = np.real(field3d[:, iy0, :]).T
            slice_yz = np.real(field3d[ix0, :, :]).T
        except (IndexError, MemoryError) as e:
            print(f"Error extracting slices for {title}: {e}")
            return

        # Now we can safely delete field3d if needed for memory
        del field3d

        # Validate PML parameters and fix negative indexing issues
        pml_x_lo = max(0, min(pml_x_lo, Nx-1))
        pml_x_hi = max(0, min(pml_x_hi, Nx-1))
        pml_y_lo = max(0, min(pml_y_lo, Ny-1))
        pml_y_hi = max(0, min(pml_y_hi, Ny-1))
        pml_z_lo = max(0, min(pml_z_lo, Nz-1))
        pml_z_hi = max(0, min(pml_z_hi, Nz-1))

        # Create figure
        fig, axs = plt.subplots(1, 3, figsize=compute_figsize(1, 3, base_size=BASE_SIZE))

        try:
            # XY slice
            vmin_xy, vmax_xy = compute_slice_vlims_2d(slice_xy, pml_x_lo, pml_x_hi, pml_y_lo, pml_y_hi)
            ax_xy = axs[0]
            im0 = ax_xy.imshow(slice_xy, origin='lower', cmap=cmap, vmin=vmin_xy, vmax=vmax_xy, alpha=alpha,
                            extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]])
            ax_xy.set_xlabel("x (m)", fontsize=self.font_size)
            ax_xy.set_ylabel("y (m)", fontsize=self.font_size)
            divider0 = make_axes_locatable(ax_xy)
            cax0 = divider0.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(im0, cax=cax0)
            
            # Add PML boundaries for XY slice
            if pml_geometry.lower() == 'cartesian':
                if BC[0] == 0 and pml_x_lo < len(xvals) and (len(xvals) - pml_x_hi - 1) >= 0:
                    ax_xy.axvline(xvals[pml_x_lo], color='k', linestyle='--', alpha=alpha)
                    if len(xvals) - pml_x_hi - 1 < len(xvals):
                        ax_xy.axvline(xvals[len(xvals) - pml_x_hi - 1], color='k', linestyle='--', alpha=alpha)
                if BC[1] == 0 and pml_y_lo < len(yvals) and (len(yvals) - pml_y_hi - 1) >= 0:
                    ax_xy.axhline(yvals[pml_y_lo], color='k', linestyle='--', alpha=alpha)
                    if len(yvals) - pml_y_hi - 1 < len(yvals):
                        ax_xy.axhline(yvals[len(yvals) - pml_y_hi - 1], color='k', linestyle='--', alpha=alpha)
            elif pml_geometry.lower() in ['cylindrical', 'spherical']:
                center_x = (xvals[0] + xvals[-1]) / 2.0
                center_y = (yvals[0] + yvals[-1]) / 2.0
                # Safe boundary calculation
                left = xvals[pml_x_lo] if BC[0] == 0 and pml_x_lo < len(xvals) else xvals[0]
                right_idx = len(xvals) - pml_x_hi - 1
                right = xvals[right_idx] if BC[0] == 0 and right_idx >= 0 and right_idx < len(xvals) else xvals[-1]
                bottom = yvals[pml_y_lo] if BC[1] == 0 and pml_y_lo < len(yvals) else yvals[0]
                top_idx = len(yvals) - pml_y_hi - 1
                top = yvals[top_idx] if BC[1] == 0 and top_idx >= 0 and top_idx < len(yvals) else yvals[-1]
                
                r_boundary = min(abs(center_x - left), abs(right - center_x), abs(center_y - bottom), abs(top - center_y))
                if r_boundary > 0:
                    circ = Circle((center_x, center_y), r_boundary, edgecolor='k', facecolor='none', linestyle='--', linewidth=2, alpha=alpha)
                    ax_xy.add_patch(circ)

            # XZ slice
            vmin_xz, vmax_xz = compute_slice_vlims_2d(slice_xz, pml_x_lo, pml_x_hi, pml_z_lo, pml_z_hi)
            ax_xz = axs[1]
            im1 = ax_xz.imshow(slice_xz, origin='lower', cmap=cmap, vmin=vmin_xz, vmax=vmax_xz, alpha=alpha,
                            extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]])
            ax_xz.set_xlabel("x (m)", fontsize=self.font_size)
            ax_xz.set_ylabel("z (m)", fontsize=self.font_size)
            divider1 = make_axes_locatable(ax_xz)
            cax1 = divider1.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(im1, cax=cax1)
            
            # Add PML boundaries for XZ slice
            if BC[0] == 0 and pml_x_lo < len(xvals):
                ax_xz.axvline(xvals[pml_x_lo], color='k', linestyle='--', alpha=alpha)
                right_idx = len(xvals) - pml_x_hi - 1
                if right_idx >= 0 and right_idx < len(xvals):
                    ax_xz.axvline(xvals[right_idx], color='k', linestyle='--', alpha=alpha)
            if BC[2] == 0 and pml_z_lo < len(zvals):
                ax_xz.axhline(y=zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
                top_idx = len(zvals) - pml_z_hi - 1
                if top_idx >= 0 and top_idx < len(zvals):
                    ax_xz.axhline(y=zvals[top_idx], color='k', linestyle='--', alpha=alpha)

            # YZ slice
            vmin_yz, vmax_yz = compute_slice_vlims_2d(slice_yz, pml_y_lo, pml_y_hi, pml_z_lo, pml_z_hi)
            ax_yz = axs[2]
            im2 = ax_yz.imshow(slice_yz, origin='lower', cmap=cmap, vmin=vmin_yz, vmax=vmax_yz, alpha=alpha,
                            extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]])
            ax_yz.set_xlabel("y (m)", fontsize=self.font_size)
            ax_yz.set_ylabel("z (m)", fontsize=self.font_size)
            divider2 = make_axes_locatable(ax_yz)
            cax2 = divider2.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(im2, cax=cax2)
            
            # Add PML boundaries for YZ slice
            if BC[1] == 0 and pml_y_lo < len(yvals):
                ax_yz.axvline(x=yvals[pml_y_lo], color='k', linestyle='--', alpha=alpha)
                right_idx = len(yvals) - pml_y_hi - 1
                if right_idx >= 0 and right_idx < len(yvals):
                    ax_yz.axvline(x=yvals[right_idx], color='k', linestyle='--', alpha=alpha)
            if BC[2] == 0 and pml_z_lo < len(zvals):
                ax_yz.axhline(y=zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
                top_idx = len(zvals) - pml_z_hi - 1
                if top_idx >= 0 and top_idx < len(zvals):
                    ax_yz.axhline(y=zvals[top_idx], color='k', linestyle='--', alpha=alpha)

            # Save the plot
            out_path = os.path.join(self.results_dir, f"{base}.png")
            # fig.tight_layout(pad=1.0)
            plt.savefig(out_path, dpi=300, bbox_inches='tight')
            
        except Exception as e:
            print(f"Error during plotting {title}: {e}")
        finally:
            plt.close(fig)
            plt.close('all')

# =============================================================================
# Plot3D: 3D Scattering Visualizations
# =============================================================================
class Plot3D(BasePlotter):
    """
    Generate 3D far‐field surfaces (sphere/cylinder) in three canonical views.
    """

    def __init__(self, results_dir: str = None,
                 style: str = 'light', font_size: int = 18):
        super().__init__(results_dir, style, font_size)

    def plot_3d_spherical(self, theta, phi, intensity,
                           title="3d_spherical"):
        """
        Plot intensity on the surface of a unit sphere (r ∝ I).
        Uses three canonical views: perspective, front, top.
        """
        θ = np.asarray(theta)
        ϕ = np.asarray(phi)
        I = np.asarray(intensity)
        Th, Ph = np.meshgrid(θ, ϕ, indexing='ij')
        r = I
        X = r * np.sin(Th) * np.cos(Ph)
        Y = r * np.sin(Th) * np.sin(Ph)
        Z = r * np.cos(Th)
        view_angles = [(30, 45), (0, 0), (90, 0)]
        fig = plt.figure(figsize=compute_figsize(1, 3, base_size=BASE_SIZE))
        norm = Normalize(vmin=I.min(), vmax=I.max())
        cmap = cm.inferno
        for i, (elev, azim) in enumerate(view_angles):
            ax = fig.add_subplot(1, 3, i+1, projection='3d')
            surf = ax.plot_surface(
                X, Y, Z,
                facecolors=cmap(norm(I)),
                rcount=Th.shape[0], ccount=Ph.shape[1],
                linewidth=0, antialiased=False, shade=False
            )
            ax.view_init(elev=elev, azim=azim)
            ax.set_xlabel('X', fontsize=self.font_size)
            ax.set_ylabel('Y', fontsize=self.font_size)
            ax.set_zlabel('Z', fontsize=self.font_size)
            ax.set_box_aspect([1, 1, 1])
            ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
        cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        m = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
        m.set_array(I)
        fig.colorbar(m, cax=cax, label="Intensity (a.u.)")
        # fig.tight_layout(rect=[0, 0, 0.9, 1], pad=1.0)
        out_path = os.path.join(self.results_dir, f"{sanitize_filename(title)}.png")
        fig.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close(fig)

    def plot_3d_cylindrical_with_caps(self, side_data, cap_data,
                                      R, title="3d_cylindrical"):
        """
        Plot a cylinder surface (radius R) + full‐disc end caps (z=±R).
        Three canonical views only.
        """
        (z, phi, I_side) = side_data
        (r, phi2, I_top, I_bot) = cap_data
        def _unmask(arr, fill_val=0.0):
            return arr.filled(fill_val) if isinstance(arr, np.ma.MaskedArray) else arr
        I_side = _unmask(I_side)
        I_top  = _unmask(I_top)
        I_bot  = _unmask(I_bot)
        z      = np.asarray(z)
        phi    = np.asarray(phi)
        phi2   = np.asarray(phi2)
        r      = np.asarray(r)
        R      = np.asarray(R)
        if phi.size == 0 or z.size == 0:
            fig = plt.figure(figsize=compute_figsize(1, 1, base_size=BASE_SIZE))
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "No data available for plotting", ha='center', va='center')
            fig.subplots_adjust(top=0.85)
            out_path = os.path.join(self.results_dir, f"{sanitize_filename(title)}_error.png")
            fig.savefig(out_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            return
        if not np.allclose(phi, phi2):
            phi2 = phi
        view_angles = [(30, 45), (0, 0), (90, 0)]
        fig = plt.figure(figsize=compute_figsize(1, 3, base_size=BASE_SIZE))
        norm = Normalize(vmin=0.0, vmax=1.0)
        cmap = plt.cm.viridis
        for i, (elev, azim) in enumerate(view_angles):
            ax = fig.add_subplot(1, 3, i+1, projection='3d')
            if phi.size and z.size and I_side.size:
                if phi.size > 1 and not np.isclose(phi[0], phi[-1]):
                    phi_closed = np.append(phi, phi[0])
                    I_side_closed = np.vstack([I_side, I_side[0:1, :]])
                else:
                    phi_closed = phi
                    I_side_closed = I_side
                Phi_s, Z_s = np.meshgrid(phi_closed, z, indexing='ij')
                X_s = R * np.cos(Phi_s)
                Y_s = R * np.sin(Phi_s)
                ax.plot_surface(
                    X_s, Y_s, Z_s,
                    facecolors=cmap(norm(I_side_closed)),
                    rstride=1, cstride=1, antialiased=False, shade=False
                )
            if phi2.size and r.size:
                if phi2.size > 1 and not np.isclose(phi2[0], phi2[-1]):
                    phi2_closed = np.append(phi2, phi2[0])
                    I_top_closed = np.vstack([I_top, I_top[0:1, :]])
                    I_bot_closed = np.vstack([I_bot, I_bot[0:1, :]])
                else:
                    phi2_closed = phi2
                    I_top_closed = I_top
                    I_bot_closed = I_bot
                Phi_c, Rg = np.meshgrid(phi2_closed, r, indexing='ij')
                X_c = Rg * np.cos(Phi_c)
                Y_c = Rg * np.sin(Phi_c)
                ax.plot_surface(
                    X_c, Y_c, np.full_like(X_c, +R),
                    facecolors=cmap(norm(I_top_closed)),
                    rstride=1, cstride=1, antialiased=False, shade=False
                )
                ax.plot_surface(
                    X_c, Y_c, np.full_like(X_c, -R),
                    facecolors=cmap(norm(I_bot_closed)),
                    rstride=1, cstride=1, antialiased=False, shade=False
                )
            ax.view_init(elev=elev, azim=azim)
            ax.set_xlabel('X', fontsize=self.font_size)
            ax.set_ylabel('Y', fontsize=self.font_size)
            ax.set_zlabel('Z', fontsize=self.font_size)
            ax.set_box_aspect([1, 1, (z.max() - z.min()) / R if R != 0 else 1])
        cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax, label='Normalized intensity')
        # fig.tight_layout(rect=[0, 0, 0.9, 1], pad=1.0)
        out_path = os.path.join(self.results_dir, f"{sanitize_filename(title)}.png")
        fig.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close(fig)

    def plot_3d_cylindrical_annular_caps(self, side_data, cap_data,
                                         R, title="3d_cylindrical_rim"):
        """
        Plot a cylinder + thin annular rim on end caps (radius R).
        Three canonical views only.
        """
        (z, phi_side, I_side) = side_data
        (r_cap, phi_cap, I_top, I_bot) = cap_data
        assert np.allclose(phi_side, phi_cap)
        I_side    = np.asarray(I_side)
        I_top     = np.asarray(I_top)
        I_bot     = np.asarray(I_bot)
        z         = np.asarray(z)
        phi_side  = np.asarray(phi_side)
        r_cap     = np.asarray(r_cap)
        R         = np.asarray(R)
        norm = Normalize(vmin=0, vmax=1)
        cmap = plt.cm.viridis
        view_angles = [(30, 45), (0, 0), (90, 0)]
        fig = plt.figure(figsize=compute_figsize(1, 3, base_size=BASE_SIZE))
        for i, (elev, azim) in enumerate(view_angles):
            ax = fig.add_subplot(1, 3, i+1, projection='3d')
            if phi_side.size and z.size and I_side.size:
                if phi_side.size > 1 and not np.isclose(phi_side[0], phi_side[-1] % (2*np.pi)):
                    phi_side_closed = np.append(phi_side, phi_side[0])
                    I_side_closed = np.vstack([I_side, I_side[0:1, :]])
                else:
                    phi_side_closed = phi_side
                    I_side_closed = I_side
                Phi_s, Z_s = np.meshgrid(phi_side_closed, z, indexing='ij')
                X_s = R * np.cos(Phi_s)
                Y_s = R * np.sin(Phi_s)
                ax.plot_surface(
                    X_s, Y_s, Z_s,
                    facecolors=cmap(norm(I_side_closed)),
                    rstride=1, cstride=1, antialiased=False, shade=False
                )
            I_ring_top = I_top[:, -1]
            I_ring_bot = I_bot[:, -1]
            if phi_cap.size > 1 and not np.isclose(phi_cap[0], phi_cap[-1] % (2*np.pi)):
                phi_cap_closed = np.append(phi_cap, phi_cap[0])
                I_ring_top_closed = np.append(I_ring_top, I_ring_top[0])
                I_ring_bot_closed = np.append(I_ring_bot, I_ring_bot[0])
            else:
                phi_cap_closed = phi_cap
                I_ring_top_closed = I_ring_top
                I_ring_bot_closed = I_ring_bot
            dr = R * 0.01
            Rs = np.array([R - dr, R])
            Phi_c, Rg = np.meshgrid(phi_cap_closed, Rs, indexing='ij')
            X_c = Rg * np.cos(Phi_c)
            Y_c = Rg * np.sin(Phi_c)
            I_top_grid = np.tile(I_ring_top_closed[:, None], (1, 2))
            face_t = cmap(norm(I_top_grid))
            Z_t = np.full_like(X_c, +R)
            ax.plot_surface(
                X_c, Y_c, Z_t,
                facecolors=face_t,
                rstride=1, cstride=1, antialiased=False, shade=False
            )
            I_bot_grid = np.tile(I_ring_bot_closed[:, None], (1, 2))
            face_b = cmap(norm(I_bot_grid))
            Z_b = np.full_like(X_c, -R)
            ax.plot_surface(
                X_c, Y_c, Z_b,
                facecolors=face_b,
                rstride=1, cstride=1, antialiased=False, shade=False
            )
            ax.view_init(elev=elev, azim=azim)
            ax.set_xlabel('X', fontsize=self.font_size)
            ax.set_ylabel('Y', fontsize=self.font_size)
            ax.set_zlabel('Z', fontsize=self.font_size)
            z_range = (z.max() - z.min()) if z.size else (2 * R)
            ax.set_box_aspect([1, 1, z_range / R if R != 0 else 1])
        cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax, label='Normalized intensity')
        # fig.tight_layout(rect=[0, 0, 0.9, 1], pad=1.0)
        out_path = os.path.join(self.results_dir, f"{sanitize_filename(title)}.png")
        fig.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close(fig)

    def scatter_3d(self, theta: np.ndarray, phi: np.ndarray,
                   intensity: np.ndarray,
                   title: str = "3d_spherical_lobe",
                   shrink: float = 0.0, bump: float = 0.0):
        """
        3D spherical lobe: three canonical views only.
        radius = shrink + bump * I_norm
        """
        title_safe = sanitize_filename(title)
        save_path = os.path.join(self.results_dir, f"{title_safe}.png")
        theta = np.asarray(theta)
        phi   = np.asarray(phi)
        I     = np.asarray(intensity)
        if I.ndim == 2 and I.shape == (theta.size, phi.size):
            Th, Ph = np.meshgrid(theta, phi, indexing='ij')
            I_norm = I / np.max(I)
        else:
            raise ValueError(f"scatter_3d: expected intensity shape (len(theta),len(phi)), got {I.shape}")
        R_surface = shrink + bump * I_norm
        X = R_surface * np.sin(Th) * np.cos(Ph)
        Y = R_surface * np.sin(Th) * np.sin(Ph)
        Z = R_surface * np.cos(Th)
        norm = Normalize(vmin=0.0, vmax=1.0)
        cmap = cm.viridis
        views = [(30, 45), (0, 0), (90, 0)]
        fig = plt.figure(figsize=compute_figsize(1, 3, base_size=BASE_SIZE))
        for i, (el, az) in enumerate(views):
            ax = fig.add_subplot(1, 3, i+1, projection='3d')
            ax.plot_surface(
                X, Y, Z,
                facecolors=cmap(norm(I_norm)),
                rcount=theta.size, ccount=phi.size,
                linewidth=0, antialiased=False, shade=False
            )
            ax.view_init(elev=el, azim=az)
            ax.set_xlabel('X', fontsize=self.font_size)
            ax.set_ylabel('Y', fontsize=self.font_size)
            ax.set_zlabel('Z', fontsize=self.font_size)
            ax.set_box_aspect([1, 1, 1])
        cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        cb = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax)
        cb.set_label('Normalized Intensity', fontsize=self.font_size)
        # fig.tight_layout(rect=[0, 0, 0.9, 1], pad=1.0)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)

# =============================================================================
# PlotPML: PML Absorption Visualizer
# =============================================================================
class PlotPML(BasePlotter):
    """
    PlotPML — visualize 3 orthogonal slices (XY, XZ, YZ) of PML absorption.
    """

    def __init__(self, results_dir: str = None,
                 style: str = 'light', font_size: int = 18):
        super().__init__(results_dir, style, font_size)

    def visualize(self, pml_obj, force_cartesian=False) -> str:
        """
        Render |sx|, |sy|, |sz| on XY, XZ and YZ mid-planes with PML boundaries.
        """
        required_attrs_base = ['Nx', 'Ny', 'Nz', 'dx', 'dy', 'dz', 'geometry',
                               'NXLO', 'NXHI', 'NYLO', 'NYHI', 'NZLO', 'NZHI']
        required_attrs_cyl = ['R_phys']
        for attr in required_attrs_base:
             if not hasattr(pml_obj, attr):
                 raise AttributeError(f"pml_obj is missing required base/PML attribute: {attr}")
        is_cylindrical = pml_obj.geometry.lower() == 'cylindrical' and not force_cartesian
        is_cartesian = pml_obj.geometry.lower() == 'cartesian' or force_cartesian
        is_spherical = pml_obj.geometry.lower() == 'spherical' and not force_cartesian
        if is_cylindrical:
             for attr in required_attrs_cyl:
                 if not hasattr(pml_obj, attr):
                      raise AttributeError(f"pml_obj (Cylindrical) is missing required attribute: {attr}")
        elif not is_cartesian and not is_spherical:
             raise ValueError(f"Unsupported pml_obj.geometry: {pml_obj.geometry}")
        x = np.linspace(0, (pml_obj.Nx-1)*pml_obj.dx, pml_obj.Nx)
        y = np.linspace(0, (pml_obj.Ny-1)*pml_obj.dy, pml_obj.Ny)
        z = np.linspace(0, (pml_obj.Nz-1)*pml_obj.dz, pml_obj.Nz)
        mid_x_idx = pml_obj.Nx // 2
        mid_y_idx = pml_obj.Ny // 2
        mid_z_idx = pml_obj.Nz // 2
        mid_x = x[mid_x_idx]
        mid_y = y[mid_y_idx]
        mid_z = z[mid_z_idx]
        cx = 0.5 * (x[0] + x[-1])
        cy = 0.5 * (y[0] + y[-1])
        sx_abs = np.abs(pml_obj.sx) if hasattr(pml_obj, 'sx') else np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz))
        sy_abs = np.abs(pml_obj.sy) if hasattr(pml_obj, 'sy') else np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz))
        sz_abs = np.abs(pml_obj.sz) if hasattr(pml_obj, 'sz') else np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz))
        if sx_abs.ndim != 3: sx_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz)) * sx_abs.mean()
        if sy_abs.ndim != 3: sy_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz)) * sy_abs.mean()
        if sz_abs.ndim != 3: sz_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz)) * sz_abs.mean()
        all_abs = np.concatenate([a.ravel() for a in [sx_abs, sy_abs, sz_abs]])
        vmin = all_abs.min()
        vmax = all_abs.max()
        if vmin == vmax:
            if vmax > 0:
                 vmin = vmax * 0.9
                 vmax = vmax * 1.1
            else:
                 vmax = vmin + 1
        fig, axs = plt.subplots(1, 3, figsize=compute_figsize(1, 3, base_size=BASE_SIZE))
        inner_boundary_color = 'k'
        inner_boundary_style = '--'
        inner_boundary_width = 1.5
        alpha = 0.9
        x_lo_idx = pml_obj.NXLO
        x_hi_idx = pml_obj.Nx - pml_obj.NXHI - 1
        y_lo_idx = pml_obj.NYLO
        y_hi_idx = pml_obj.Ny - pml_obj.NYHI - 1
        z_lo_idx = pml_obj.NZLO
        z_hi_idx = pml_obj.Nz - pml_obj.NZHI - 1
        x_pml_start = x[x_lo_idx] if x_lo_idx > 0 else None
        x_pml_end   = x[x_hi_idx] if x_hi_idx < pml_obj.Nx - 1 else None
        y_pml_start = y[y_lo_idx] if y_lo_idx > 0 else None
        y_pml_end   = y[y_hi_idx] if y_hi_idx < pml_obj.Ny - 1 else None
        z_pml_start = z[z_lo_idx] if z_lo_idx > 0 else None
        z_pml_end   = z[z_hi_idx] if z_hi_idx < pml_obj.Nz - 1 else None
        plane_xy = sx_abs[:, :, mid_z_idx]
        ax = axs[0]
        im = ax.imshow(plane_xy.T, origin='lower', extent=[x[0], x[-1], y[0], y[-1]],
                       cmap='viridis', vmin=vmin, vmax=vmax, aspect='equal', alpha=alpha)
        ax.set_xlabel("x (m)", fontsize=self.font_size)
        ax.set_ylabel("y (m)", fontsize=self.font_size)
        cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax, label="|s|")
        x_grid = np.linspace(x[0], x[-1], 6)[1:-1]
        y_grid = np.linspace(y[0], y[-1], 6)[1:-1]
        for x_val in x_grid:
            ax.axvline(x=x_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)
        for y_val in y_grid:
            ax.axhline(y=y_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)
        if is_cylindrical:
            if pml_obj.R_phys is not None:
                R_in = pml_obj.R_phys
                circ1 = Circle((cx, cy), R_in, edgecolor=inner_boundary_color, facecolor='none',
                               linestyle=inner_boundary_style, linewidth=inner_boundary_width, alpha=alpha)
                ax.add_patch(circ1)
        else:
            if x_pml_start is not None:
                ax.axvline(x=x_pml_start, color=inner_boundary_color, linestyle=inner_boundary_style,
                           linewidth=inner_boundary_width, alpha=alpha)
            if x_pml_end is not None:
                ax.axvline(x=x_pml_end, color=inner_boundary_color, linestyle=inner_boundary_style,
                           linewidth=inner_boundary_width, alpha=alpha)
            if y_pml_start is not None:
                ax.axhline(y=y_pml_start, color=inner_boundary_color, linestyle=inner_boundary_style,
                           linewidth=inner_boundary_width, alpha=alpha)
            if y_pml_end is not None:
                ax.axhline(y=y_pml_end, color=inner_boundary_color, linestyle=inner_boundary_style,
                           linewidth=inner_boundary_width, alpha=alpha)
        plane_xz_data = sz_abs
        plane_xz = plane_xz_data[:, mid_y_idx, :]
        ax = axs[1]
        im = ax.imshow(plane_xz.T, origin='lower', extent=[x[0], x[-1], z[0], z[-1]],
                       cmap='viridis', vmin=vmin, vmax=vmax, aspect='auto', alpha=alpha)
        ax.set_xlabel("x (m)", fontsize=self.font_size)
        ax.set_ylabel("z (m)", fontsize=self.font_size)
        cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax, label="|s|")
        z_grid = np.linspace(z[0], z[-1], 6)[1:-1]
        for x_val in x_grid:
            ax.axvline(x=x_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)
        for z_val in z_grid:
            ax.axhline(y=z_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)
        if x_pml_start is not None:
            ax.axvline(x=x_pml_start, color=inner_boundary_color, linestyle=inner_boundary_style,
                      linewidth=inner_boundary_width, alpha=alpha)
        if x_pml_end is not None:
            ax.axvline(x=x_pml_end, color=inner_boundary_color, linestyle=inner_boundary_style,
                      linewidth=inner_boundary_width, alpha=alpha)
        if z_pml_start is not None:
            ax.axhline(y=z_pml_start, color=inner_boundary_color, linestyle=inner_boundary_style,
                      linewidth=inner_boundary_width, alpha=alpha)
        if z_pml_end is not None:
            ax.axhline(y=z_pml_end, color=inner_boundary_color, linestyle=inner_boundary_style,
                      linewidth=inner_boundary_width, alpha=alpha)
        plane_yz_data = sz_abs
        plane_yz = plane_yz_data[mid_x_idx, :, :]
        ax = axs[2]
        im = ax.imshow(plane_yz.T, origin='lower', extent=[y[0], y[-1], z[0], z[-1]],
                       cmap='viridis', vmin=vmin, vmax=vmax, aspect='auto', alpha=alpha)
        ax.set_xlabel("y (m)", fontsize=self.font_size)
        ax.set_ylabel("z (m)", fontsize=self.font_size)
        cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax, label="|s|")
        for y_val in y_grid:
            ax.axvline(x=y_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)
        for z_val in z_grid:
            ax.axhline(y=z_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)
        if y_pml_start is not None:
            ax.axvline(x=y_pml_start, color=inner_boundary_color, linestyle=inner_boundary_style,
                      linewidth=inner_boundary_width, alpha=alpha)
        if y_pml_end is not None:
            ax.axvline(x=y_pml_end, color=inner_boundary_color, linestyle=inner_boundary_style,
                      linewidth=inner_boundary_width, alpha=alpha)
        if z_pml_start is not None:
            ax.axhline(y=z_pml_start, color=inner_boundary_color, linestyle=inner_boundary_style,
                      linewidth=inner_boundary_width, alpha=alpha)
        if z_pml_end is not None:
            ax.axhline(y=z_pml_end, color=inner_boundary_color, linestyle=inner_boundary_style,
                      linewidth=inner_boundary_width, alpha=alpha)
        fig.tight_layout(pad=1.0)
        geom_str = pml_obj.geometry.capitalize()
        if force_cartesian and pml_obj.geometry.lower() != 'cartesian':
            filename = f"pml_absorption_{geom_str}_cart.png"
        else:
            filename = f"pml_absorption_{geom_str}.png"
        out = os.path.join(self.results_dir, filename)
        try:
            fig.savefig(out, dpi=300, bbox_inches='tight')
            print(f"PML absorption plot saved to: {out}")
        except Exception as e:
            print(f"Error saving PML plot: {e}")
            out = None
        finally:
            plt.close(fig)
        return out

# =============================================================================
# DevicePlotter: Permittivity Slices
# =============================================================================
class DevicePlotter(BasePlotter):
    """
    Plot utility for drawing 3 orthogonal slices of permittivity (ε) on the device grid.
    """
    def __init__(self, results_dir: str = None,
                 style: str = 'light', font_size: int = 18):
        BasePlotter.__init__(self, results_dir, style, font_size)

    def plot_epsilon(self,
                     eps: np.ndarray,
                     xvals: np.ndarray,
                     yvals: np.ndarray,
                     zvals: np.ndarray,
                     title: str = "epsilon_slices") -> None:
        """
        Plot three orthogonal slices of the real part of the permittivity.
        """
        Nx, Ny, Nz = eps.shape
        mid = Nz // 2
        fig, axs = plt.subplots(1, 3, figsize=compute_figsize(1, 3, base_size=BASE_SIZE))
        slice_xy = np.real(eps[:, :, mid]).T
        vmin0, vmax0 = slice_xy.min(), slice_xy.max()
        im0 = axs[0].imshow(slice_xy,
                            origin='lower',
                            extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]],
                            cmap='viridis', vmin=vmin0, vmax=vmax0)
        axs[0].set_xlabel("x (m)", fontsize=self.font_size)
        axs[0].set_ylabel("y (m)", fontsize=self.font_size)
        cax0 = make_axes_locatable(axs[0]).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im0, cax=cax0, label='Re(ε)')
        slice_xz = np.real(eps[:, Ny//2, :]).T
        vmin1, vmax1 = slice_xz.min(), slice_xz.max()
        im1 = axs[1].imshow(slice_xz,
                            origin='lower',
                            extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]],
                            cmap='viridis', vmin=vmin1, vmax=vmax1)
        axs[1].set_xlabel("x (m)", fontsize=self.font_size)
        axs[1].set_ylabel("z (m)", fontsize=self.font_size)
        cax1 = make_axes_locatable(axs[1]).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im1, cax=cax1, label='Re(ε)')
        slice_yz = np.real(eps[Nx//2, :, :]).T
        vmin2, vmax2 = slice_yz.min(), slice_yz.max()
        im2 = axs[2].imshow(slice_yz,
                            origin='lower',
                            extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]],
                            cmap='viridis', vmin=vmin2, vmax=vmax2)
        axs[2].set_xlabel("y (m)", fontsize=self.font_size)
        axs[2].set_ylabel("z (m)", fontsize=self.font_size)
        cax2 = make_axes_locatable(axs[2]).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im2, cax=cax2, label='Re(ε)')
        fig.tight_layout(pad=1.0)
        save_path = os.path.join(self.results_dir, sanitize_filename(title) + ".png")
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)

# =============================================================================
# plot_field_slices: General 3D Field Slices Function
# =============================================================================
def plot_field_slices(Ex, Ey, Ez, xvals, yvals, zvals,
                      pml_x_lo, pml_x_hi, pml_y_lo, pml_y_hi, pml_z_lo, pml_z_hi,
                      cmap='seismic_r', title="", 
                      x_slice=None, y_slice=None, z_slice=None,
                      pml_geometry='cartesian', BC=(0,0,0),
                      alpha=1.0, font_size=12,
                      save_path=None,
                      same_scale=False,
                      plot_type='intensity'):
    """
    Plot three orthogonal slices (XY, XZ, YZ) of 3D electromagnetic fields with markers
    showing PML boundaries.
    """
    Nx, Ny, Nz = Ex.shape

    def find_slice_index(vals, target=None):
        if target is None:
            return np.argmin(np.abs(vals))
        return np.argmin(np.abs(vals - target))
    ix0 = find_slice_index(xvals, x_slice)
    iy0 = find_slice_index(yvals, y_slice)
    iz0 = find_slice_index(zvals, z_slice)
    if plot_type == 'intensity':
        field_data = np.abs(Ex)**2 + np.abs(Ey)**2 + np.abs(Ez)**2
        plot_title = ""
    elif plot_type == 'magnitude':
        field_data = np.sqrt(np.abs(Ex)**2 + np.abs(Ey)**2 + np.abs(Ez)**2)
        plot_title = ""
    elif plot_type == 'real':
        field_data = np.real(Ex)
        plot_title = ""
    elif plot_type == 'components':
        plot_title = ""
    elif plot_type == 'vector':
        plot_title = ""
    else:
        field_data = np.abs(Ex)**2 + np.abs(Ey)**2 + np.abs(Ez)**2
        plot_title = ""
    if plot_type not in ['components', 'vector']:
        slice_xy = field_data[:, :, iz0].T
        slice_xz = field_data[:, iy0, :].T
        slice_yz = field_data[ix0, :, :].T
        if same_scale:
            vmin = min(np.min(slice_xy), np.min(slice_xz), np.min(slice_yz))
            vmax = max(np.max(slice_xy), np.max(slice_xz), np.max(slice_yz))
        fig, axs = plt.subplots(1, 3, figsize=compute_figsize(1, 3, base_size=BASE_SIZE))
        def compute_slice_vlims_local(slice_data, x_lo, x_hi, y_lo, y_hi):
            Ny2, Nx2 = slice_data.shape
            non_pml_data = slice_data[
                y_lo:-(y_hi+1) if y_hi > 0 else None,
                x_lo:-(x_hi+1) if x_hi > 0 else None
            ]
            return np.min(non_pml_data), np.max(non_pml_data)
        ax_xy = axs[0]
        if not same_scale:
            vmin_xy, vmax_xy = compute_slice_vlims_local(slice_xy, pml_x_lo, pml_x_hi, pml_y_lo, pml_y_hi)
        else:
            vmin_xy, vmax_xy = vmin, vmax
        im0 = ax_xy.imshow(slice_xy, origin='lower', cmap=cmap, vmin=vmin_xy, vmax=vmax_xy, alpha=alpha,
                           extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]])
        ax_xy.set_xlabel("x (m)", fontsize=font_size)
        ax_xy.set_ylabel("y (m)", fontsize=font_size)
        divider0 = make_axes_locatable(ax_xy)
        cax0 = divider0.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im0, cax=cax0)
        if pml_geometry.lower() == 'cartesian':
            if BC[0] == 0:
                ax_xy.axvline(xvals[pml_x_lo], color='k', linestyle='--', alpha=alpha)
                ax_xy.axvline(xvals[-(pml_x_hi+1)], color='k', linestyle='--', alpha=alpha)
            if BC[1] == 0:
                ax_xy.axhline(yvals[pml_y_lo], color='k', linestyle='--', alpha=alpha)
                ax_xy.axhline(yvals[-(pml_y_hi+1)], color='k', linestyle='--', alpha=alpha)
        elif pml_geometry.lower() in ['cylindrical', 'spherical']:
            center_x = (xvals[0] + xvals[-1]) / 2.0
            center_y = (yvals[0] + yvals[-1]) / 2.0
            left = xvals[pml_x_lo] if BC[0] == 0 else xvals[0]
            right = xvals[-(pml_x_hi+1)] if BC[0] == 0 else xvals[-1]
            bottom = yvals[pml_y_lo] if BC[1] == 0 else yvals[0]
            top = yvals[-(pml_y_hi+1)] if BC[1] == 0 else yvals[-1]
            r_boundary = min(center_x - left, right - center_x, center_y - bottom, top - center_y)
            circ = Circle((center_x, center_y), r_boundary, edgecolor='k', facecolor='none', linestyle='--', linewidth=2, alpha=alpha)
            ax_xy.add_patch(circ)
        ax_xz = axs[1]
        if not same_scale:
            vmin_xz, vmax_xz = compute_slice_vlims_local(slice_xz, pml_x_lo, pml_x_hi, pml_z_lo, pml_z_hi)
        else:
            vmin_xz, vmax_xz = vmin, vmax
        im1 = ax_xz.imshow(slice_xz, origin='lower', cmap=cmap, vmin=vmin_xz, vmax=vmax_xz, alpha=alpha,
                           extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]])
        ax_xz.set_xlabel("x (m)", fontsize=font_size)
        ax_xz.set_ylabel("z (m)", fontsize=font_size)
        divider1 = make_axes_locatable(ax_xz)
        cax1 = divider1.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im1, cax=cax1)
        if BC[0] == 0:
            ax_xz.axvline(xvals[pml_x_lo], color='k', linestyle='--', alpha=alpha)
            ax_xz.axvline(xvals[-(pml_x_hi+1)], color='k', linestyle='--', alpha=alpha)
        if BC[2] == 0:
            ax_xz.axhline(y=zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
            ax_xz.axhline(y=zvals[-(pml_z_hi+1)], color='k', linestyle='--', alpha=alpha)
        ax_yz = axs[2]
        if not same_scale:
            vmin_yz, vmax_yz = compute_slice_vlims_local(slice_yz, pml_y_lo, pml_y_hi, pml_z_lo, pml_z_hi)
        else:
            vmin_yz, vmax_yz = vmin, vmax
        im2 = ax_yz.imshow(slice_yz, origin='lower', cmap=cmap, vmin=vmin_yz, vmax=vmax_yz, alpha=alpha,
                           extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]])
        ax_yz.set_xlabel("y (m)", fontsize=font_size)
        ax_yz.set_ylabel("z (m)", fontsize=font_size)
        divider2 = make_axes_locatable(ax_yz)
        cax2 = divider2.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im2, cax=cax2)
        if BC[1] == 0:
            ax_yz.axvline(yvals[pml_y_lo], color='k', linestyle='--', alpha=alpha)
            ax_yz.axvline(yvals[-(pml_y_hi+1)], color='k', linestyle='--', alpha=alpha)
        if BC[2] == 0:
            ax_yz.axhline(y=zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
            ax_yz.axhline(y=zvals[-(pml_z_hi+1)], color='k', linestyle='--', alpha=alpha)
        plt.tight_layout(pad=1.0)
        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            results_dir_default = os.getcwd()
            save_path = os.path.join(results_dir_default, f"{sanitize_filename(title)}_{plot_type}.png")
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close('all')
        return fig, axs
    elif plot_type == 'components':
        field_components = [Ex, Ey, Ez]
        component_names = ['Ex', 'Ey', 'Ez']
        fig, axs = plt.subplots(3, 3, figsize=compute_figsize(3, 3, base_size=BASE_SIZE))
        for comp_idx, (field, name) in enumerate(zip(field_components, component_names)):
            comp_slice_xy = np.abs(field[:, :, iz0]).T
            comp_slice_xz = np.abs(field[:, iy0, :]).T
            comp_slice_yz = np.abs(field[ix0, :, :]).T
            row_axs = axs[comp_idx]
            row_axs[0].imshow(comp_slice_xy, origin='lower', cmap=cmap, extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]])
            row_axs[0].set_xlabel("x (m)", fontsize=font_size)
            row_axs[0].set_ylabel("y (m)", fontsize=font_size)
            row_axs[1].imshow(comp_slice_xz, origin='lower', cmap=cmap, extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]])
            row_axs[1].set_xlabel("x (m)", fontsize=font_size)
            row_axs[1].set_ylabel("z (m)", fontsize=font_size)
            row_axs[2].imshow(comp_slice_yz, origin='lower', cmap=cmap, extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]])
            row_axs[2].set_xlabel("y (m)", fontsize=font_size)
            row_axs[2].set_ylabel("z (m)", fontsize=font_size)
            for ax in row_axs:
                if ax == row_axs[0]:
                    if BC[0] == 0:
                        ax.axvline(xvals[pml_x_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axvline(xvals[-(pml_x_hi+1)], color='k', linestyle='--', alpha=alpha)
                    if BC[1] == 0:
                        ax.axhline(yvals[pml_y_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axhline(yvals[-(pml_y_hi+1)], color='k', linestyle='--', alpha=alpha)
                elif ax == row_axs[1]:
                    if BC[0] == 0:
                        ax.axvline(xvals[pml_x_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axvline(xvals[-(pml_x_hi+1)], color='k', linestyle='--', alpha=alpha)
                    if BC[2] == 0:
                        ax.axhline(y=zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axhline(y=zvals[-(pml_z_hi+1)], color='k', linestyle='--', alpha=alpha)
                elif ax == row_axs[2]:
                    if BC[1] == 0:
                        ax.axvline(yvals[pml_y_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axvline(yvals[-(pml_y_hi+1)], color='k', linestyle='--', alpha=alpha)
                    if BC[2] == 0:
                        ax.axhline(y=zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axhline(y=zvals[-(pml_z_hi+1)], color='k', linestyle='--', alpha=alpha)
        plt.tight_layout(pad=1.0)
        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            results_dir_default = os.getcwd()
            save_path = os.path.join(results_dir_default, f"{sanitize_filename(title)}_components.png")
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close('all')
        return fig, axs
    elif plot_type == 'vector':
        fig, axs = plt.subplots(1, 3, figsize=compute_figsize(1, 3, base_size=BASE_SIZE))
        skip = max(1, min(Nx, Ny, Nz) // 20)
        Ex_xy = Ex[:, :, iz0]
        Ey_xy = Ey[:, :, iz0]
        X, Y = np.meshgrid(xvals, yvals, indexing='ij')
        E_mag_xy = np.sqrt(np.abs(Ex_xy)**2 + np.abs(Ey_xy)**2)
        with np.errstate(divide='ignore', invalid='ignore'):
            Ex_norm = np.real(Ex_xy) / E_mag_xy
            Ey_norm = np.real(Ey_xy) / E_mag_xy
            Ex_norm = np.nan_to_num(Ex_norm)
            Ey_norm = np.nan_to_num(Ey_norm)
        im0 = axs[0].imshow(E_mag_xy.T, origin='lower', cmap='viridis',
                            extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]])
        axs[0].quiver(X[::skip, ::skip], Y[::skip, ::skip].T,
                      Ex_norm[::skip, ::skip].T, Ey_norm[::skip, ::skip].T,
                      scale=20, color='w', alpha=0.7)
        axs[0].set_xlabel("x (m)", fontsize=font_size)
        axs[0].set_ylabel("y (m)", fontsize=font_size)
        divider0 = make_axes_locatable(axs[0])
        cax0 = divider0.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im0, cax=cax0, label="Field Magnitude")
        Ex_xz = Ex[:, iy0, :]
        Ez_xz = Ez[:, iy0, :]
        X, Z = np.meshgrid(xvals, zvals, indexing='ij')
        E_mag_xz = np.sqrt(np.abs(Ex_xz)**2 + np.abs(Ez_xz)**2)
        with np.errstate(divide='ignore', invalid='ignore'):
            Ex_norm = np.real(Ex_xz) / E_mag_xz
            Ez_norm = np.real(Ez_xz) / E_mag_xz
            Ex_norm = np.nan_to_num(Ex_norm)
            Ez_norm = np.nan_to_num(Ez_norm)
        im1 = axs[1].imshow(E_mag_xz.T, origin='lower', cmap='viridis',
                            extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]])
        axs[1].quiver(X[::skip, ::skip], Z[::skip, ::skip].T,
                      Ex_norm[::skip, ::skip].T, Ez_norm[::skip, ::skip].T,
                      scale=20, color='w', alpha=0.7)
        axs[1].set_xlabel("x (m)", fontsize=font_size)
        axs[1].set_ylabel("z (m)", fontsize=font_size)
        divider1 = make_axes_locatable(axs[1])
        cax1 = divider1.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im1, cax=cax1, label="Field Magnitude")
        Ey_yz = Ey[ix0, :, :]
        Ez_yz = Ez[ix0, :, :]
        Y, Z = np.meshgrid(yvals, zvals, indexing='ij')
        E_mag_yz = np.sqrt(np.abs(Ey_yz)**2 + np.abs(Ez_yz)**2)
        with np.errstate(divide='ignore', invalid='ignore'):
            Ey_norm = np.real(Ey_yz) / E_mag_yz
            Ez_norm = np.real(Ez_yz) / E_mag_yz
            Ey_norm = np.nan_to_num(Ey_norm)
            Ez_norm = np.nan_to_num(Ez_norm)
        im2 = axs[2].imshow(E_mag_yz.T, origin='lower', cmap='viridis',
                            extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]])
        axs[2].quiver(Y[::skip, ::skip], Z[::skip, ::skip].T,
                      Ey_norm[::skip, ::skip].T, Ez_norm[::skip, ::skip].T,
                      scale=20, color='w', alpha=0.7)
        axs[2].set_xlabel("y (m)", fontsize=font_size)
        axs[2].set_ylabel("z (m)", fontsize=font_size)
        divider2 = make_axes_locatable(axs[2])
        cax2 = divider2.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im2, cax=cax2, label="Field Magnitude")
        plt.tight_layout(pad=1.0)
        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            results_dir_default = os.getcwd()
            save_path = os.path.join(results_dir_default, f"{sanitize_filename(title)}_vector.png")
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close('all')
        return fig, axs

# =============================================================================
# Helpers for 3D Far-Field Plots in visualize_all
# =============================================================================
def set_equal_aspect_3d_plot(ax, all_x, all_y, all_z):
    """
    Given lists of arrays for x, y, z, force equal bounding box and aspect.
    """
    if not all_x or not all_y or not all_z:
        ax.set_box_aspect([1,1,1])
        return
    xs = np.concatenate([x.ravel() for x in all_x if x is not None and x.size>0])
    ys = np.concatenate([y.ravel() for y in all_y if y is not None and y.size>0])
    zs = np.concatenate([z.ravel() for z in all_z if z is not None and z.size>0])
    if xs.size==0 or ys.size==0 or zs.size==0:
        ax.set_box_aspect([1,1,1])
        return
    minx, maxx = xs.min(), xs.max()
    miny, maxy = ys.min(), ys.max()
    minz, maxz = zs.min(), zs.max()
    rx = maxx - minx
    ry = maxy - miny
    rz = maxz - minz
    R = max(rx, ry, rz, 1e-6)
    cx = 0.5*(maxx+minx)
    cy = 0.5*(maxy+miny)
    cz = 0.5*(maxz+minz)
    ax.set_xlim(cx - R/2, cx + R/2)
    ax.set_ylim(cy - R/2, cy + R/2)
    ax.set_zlim(cz - R/2, cz + R/2)
    ax.set_box_aspect([1,1,1])
    
def _sanitize(fname: str) -> str:
    """Make a filesystem‐safe filename."""
    return "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in fname)

def plot_combined_pml_epsilon(
    pml_obj,
    epsilon: np.ndarray,
    xvals: np.ndarray,
    yvals: np.ndarray,
    zvals: np.ndarray,
    results_dir: str = None,
    title: str = "combined_pml_epsilon",
    style: str = "light",
    font_size: int = 14,
) -> str:
    """
    Creates a 3‐panel figure showing:
      • real(ε) on three orthogonal slices (XY @ mid‐Z, XZ @ mid‐Y, YZ @ mid‐X),
        with a built‐in Z‐direction blend to background = 1.0 exactly in the PML Z‐layers.
      • |s| (max of |sx|, |sy|, |sz|) on the same slices,
      • dashed white lines marking the exact PML‐interior boundaries (no white contour around the device).

    Parameters
    ----------
    pml_obj : object
        Must have integer attributes:
            Nx, Ny, Nz,
            NXLO, NXHI, NYLO, NYHI, NZLO, NZHI
        and optionally arrays `sx, sy, sz` of shape (Nx,Ny,Nz).  
        If `pml_obj.sx` (etc.) exist, we take abs(sx), abs(sy), abs(sz);
        otherwise we assume no PML absorption (all ones).
    epsilon : np.ndarray
        3D array of shape (Nx,Ny,Nz) containing complex permittivity.
        We will plot real(epsilon) but first force a linear blend to ε=1.0 inside
        any Z‐index that lies within the PML (so the Z‐taper is visible).
    xvals, yvals, zvals : np.ndarray
        1D coordinate arrays (length Nx, Ny, Nz) giving physical positions.
    results_dir : str, optional
        Directory to save the PNG file (defaults to cwd).
    title : str, optional
        Base filename (no extension) for the saved PNG.
    style : str, optional
        (Unused placeholder in this version; kept for signature compatibility.)
    font_size : int, optional
        Base font size for axis labels and colorbar labels.

    Returns
    -------
    out_path : str
        Full path to the saved PNG.
    """

    # 1) Prepare results directory
    if results_dir is None:
        results_dir = os.getcwd()
    os.makedirs(results_dir, exist_ok=True)

    mpl.rcParams.update({"font.size": font_size})

    Nx, Ny, Nz = pml_obj.Nx, pml_obj.Ny, pml_obj.Nz

    # 2) Extract or build |sx|, |sy|, |sz|
    def _ensure3d(arr):
        if arr.ndim == 3:
            return arr
        else:
            return np.ones((Nx, Ny, Nz), dtype=float) * np.mean(arr)

    sx = np.abs(getattr(pml_obj, "sx", np.ones((Nx, Ny, Nz), dtype=float)))
    sy = np.abs(getattr(pml_obj, "sy", np.ones((Nx, Ny, Nz), dtype=float)))
    sz = np.abs(getattr(pml_obj, "sz", np.ones((Nx, Ny, Nz), dtype=float)))

    sx = _ensure3d(sx)
    sy = _ensure3d(sy)
    sz = _ensure3d(sz)

    # Combined PML absorption array:
    pml_abs = np.maximum.reduce([sx, sy, sz])  # shape (Nx, Ny, Nz)

    # 3) Build a simple Z‐direction taper of real(ε) → 1.0 in PML Z‐layers
    eps_real = np.real(epsilon)  # shape (Nx, Ny, Nz)
    eps_bg = 1.0                 # background permittivity

    xi_z = np.zeros(Nz, dtype=float)
    NZLO = pml_obj.NZLO
    NZHI = pml_obj.NZHI
    # ramp down from 1→0 in lower PML (indices 0..NZLO-1)
    if NZLO > 0:
        xi_z[0:NZLO] = np.linspace(1.0, 0.0, NZLO, endpoint=False)
    # ramp up from 0→1 in upper PML (indices Nz−NZHI..Nz−1)
    if NZHI > 0:
        start = Nz - NZHI
        xi_z[start:Nz] = np.linspace(0.0, 1.0, NZHI, endpoint=False)
    # broadcast into full 3D
    Xi_z_3d = np.broadcast_to(xi_z[np.newaxis, np.newaxis, :], (Nx, Ny, Nz))
    # linear blend:
    eps_tapered = (1.0 - Xi_z_3d) * eps_real + Xi_z_3d * eps_bg

    # 4) Compute midplane & PML cut‐indices
    mid_x, mid_y, mid_z = Nx // 2, Ny // 2, Nz // 2
    x_lo, x_hi = pml_obj.NXLO, pml_obj.Nx - pml_obj.NXHI - 1
    y_lo, y_hi = pml_obj.NYLO, pml_obj.Ny - pml_obj.NYHI - 1
    z_lo, z_hi = pml_obj.NZLO, pml_obj.Nz - pml_obj.NZHI - 1

    # 5) Extract 2D slices (all using eps_tapered for Z fade)
    # XY @ mid_z:
    pml_xy = pml_abs[:, :, mid_z].T    # (Ny, Nx)
    eps_xy = eps_tapered[:, :, mid_z].T

    # XZ @ mid_y:
    pml_xz = pml_abs[:, mid_y, :].T    # (Nz, Nx)
    eps_xz = eps_tapered[:, mid_y, :].T

    # YZ @ mid_x:
    pml_yz = pml_abs[mid_x, :, :].T    # (Nz, Ny)
    eps_yz = eps_tapered[mid_x, :, :].T

    # 6) Build Boolean masks of "PML‐region" (exactly by indices, not threshold)
    mask_xy = np.zeros_like(pml_xy, dtype=bool)
    for i in range(Nx):
        for j in range(Ny):
            if (i < x_lo) or (i > x_hi) or (j < y_lo) or (j > y_hi):
                mask_xy[j, i] = True

    mask_xz = np.zeros_like(pml_xz, dtype=bool)
    for i in range(Nx):
        for k in range(Nz):
            if (i < x_lo) or (i > x_hi) or (k < z_lo) or (k > z_hi):
                mask_xz[k, i] = True

    mask_yz = np.zeros_like(pml_yz, dtype=bool)
    for j in range(Ny):
        for k in range(Nz):
            if (j < y_lo) or (j > y_hi) or (k < z_lo) or (k > z_hi):
                mask_yz[k, j] = True

    # 7) Colour normalizations
    eps_min = 0.95
    eps_max = max(eps_xy.max(), eps_xz.max(), eps_yz.max(), 1.1)
    eps_norm = Normalize(vmin=eps_min, vmax=eps_max)

    all_pml = np.hstack([pml_xy.ravel(), pml_xz.ravel(), pml_yz.ravel()])
    pml_norm = Normalize(vmin=all_pml.min(), vmax=all_pml.max())

    eps_cmap = cm.cividis
    pml_cmap = cm.plasma

    # 8) Build a 1×3 subplot figure
    fig, axs = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=False)
    slice_info = [
        ("XY @ mid-Z", pml_xy, eps_xy, mask_xy, xvals, yvals, "x (m)", "y (m)", (x_lo, x_hi, y_lo, y_hi)),
        ("XZ @ mid-Y", pml_xz, eps_xz, mask_xz, xvals, zvals, "x (m)", "z (m)", (x_lo, x_hi, z_lo, z_hi)),
        ("YZ @ mid-X", pml_yz, eps_yz, mask_yz, yvals, zvals, "y (m)", "z (m)", (y_lo, y_hi, z_lo, z_hi)),
    ]

    for ax, (panel_title, p_slice, e_slice, m_slice, Xarr, Yarr, xlabel, ylabel, cuts) \
        in zip(axs, slice_info):

        lo1, hi1, lo2, hi2 = cuts
        h, w = e_slice.shape
        rgba = np.zeros((h, w, 4), dtype=np.float32)

        # interior = non‐PML — color by ε
        interior = ~m_slice
        rgba[interior] = eps_cmap(eps_norm(e_slice[interior]))
        # PML pixels — color by |s|
        rgba[m_slice] = pml_cmap(pml_norm(p_slice[m_slice]))

        ax.imshow(
            rgba,
            origin="lower",
            extent=(Xarr[0], Xarr[-1], Yarr[0], Yarr[-1]),
            interpolation="bilinear"
        )

        # ===== NO ε=1.05 CONTOUR ANYMORE: that block was removed =====

        # Draw dashed white lines for the PML boundaries (½-cell offset)
        dx = abs(Xarr[1] - Xarr[0])
        dy = abs(Yarr[1] - Yarr[0])

        if "XY" in panel_title:
            x_lo_line = Xarr[lo1] - dx/2
            x_hi_line = Xarr[hi1] + dx/2
            y_lo_line = Yarr[lo2] - dy/2
            y_hi_line = Yarr[hi2] + dy/2
            ax.axvline(x_lo_line, color="w", ls="--", lw=1.2)
            ax.axvline(x_hi_line, color="w", ls="--", lw=1.2)
            ax.axhline(y_lo_line, color="w", ls="--", lw=1.2)
            ax.axhline(y_hi_line, color="w", ls="--", lw=1.2)

        elif "XZ" in panel_title:
            x_lo_line = Xarr[lo1] - dx/2
            x_hi_line = Xarr[hi1] + dx/2
            z_lo_line = Yarr[lo2] - dy/2
            z_hi_line = Yarr[hi2] + dy/2
            ax.axvline(x_lo_line, color="w", ls="--", lw=1.2)
            ax.axvline(x_hi_line, color="w", ls="--", lw=1.2)
            ax.axhline(z_lo_line, color="w", ls="--", lw=1.2)
            ax.axhline(z_hi_line, color="w", ls="--", lw=1.2)

        else:  # "YZ"
            y_lo_line = Xarr[lo1] - dx/2
            y_hi_line = Xarr[hi1] + dx/2
            z_lo_line = Yarr[lo2] - dy/2
            z_hi_line = Yarr[hi2] + dy/2
            ax.axvline(y_lo_line, color="w", ls="--", lw=1.2)
            ax.axvline(y_hi_line, color="w", ls="--", lw=1.2)
            ax.axhline(z_lo_line, color="w", ls="--", lw=1.2)
            ax.axhline(z_hi_line, color="w", ls="--", lw=1.2)

        ax.set_title(panel_title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(linestyle=":", alpha=0.3)
        ax.xaxis.get_major_formatter().set_useOffset(False)
        ax.yaxis.get_major_formatter().set_useOffset(False)

    # 9) Two vertical colorbars on the right
    cax_eps = fig.add_axes([0.92, 0.55, 0.015, 0.35])
    cb1 = mpl.colorbar.ColorbarBase(cax_eps, cmap=eps_cmap, norm=eps_norm)
    cb1.set_label("real ε", labelpad=6)

    cax_pml = fig.add_axes([0.92, 0.10, 0.015, 0.35])
    cb2 = mpl.colorbar.ColorbarBase(cax_pml, cmap=pml_cmap, norm=pml_norm)
    cb2.set_label("|s| (PML)", labelpad=6)

    fig.subplots_adjust(left=0.05, right=0.90, top=0.92, bottom=0.10, wspace=0.25)

    outpath = os.path.join(results_dir, _sanitize(title) + ".png")
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[plot_combined_pml_epsilon] saved → {outpath}")
    return outpath


BASE_SIZE = 10

def visualize_all(
    Ex_total, Ey_total, Ez_total,
    Ex_sc, Ey_sc, Ez_sc,
    Ex_inc, Ey_inc, Ez_inc,
    Hx_total, Hy_total, Hz_total,
    Hx_sc, Hy_sc, Hz_sc,
    Hx_inc, Hy_inc, Hz_inc,
    GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS,
    GLOBAL_NPML,
    sim, meas, opts,
    results_dir,
    theta_i_rad, phi_i_rad,
    permutation_str,
    GLOBAL_BC,
    spherical_data=None,
    cylindrical_data=None,
    caps_data=None,
    contour_data=None,
    eps_data_for_contour_background=None,
    derived_config=None  # Add derived_config as an optional argument
):
    """
    Master visualization function that generates and saves all requested plots for a given simulation result.
    It can handle both live simulation data and pre-computed averaged data by using derived_config
    to reconstruct grid parameters when global ones are not supplied.
    """
    PlotStyle.apply('light', font_size=18)
    print(f"\n--- Running visualize_all for: {permutation_str} ---")

    # --- Determine Grid Parameters ---
    # If global grid parameters are not passed (e.g., for averaged plots),
    # extract them from the provided derived_config. This is the key fix.
    if GLOBAL_XVALS is None and derived_config is not None:
        print("  → Using derived_config for grid parameters.")
        xvals = np.array(derived_config.XVALS)
        yvals = np.array(derived_config.YVALS)
        zvals = np.array(derived_config.ZVALS)
        npml = derived_config.NPML
        bc = derived_config.PBC
    else:
        xvals, yvals, zvals = GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS
        npml, bc = GLOBAL_NPML, GLOBAL_BC

    # Ensure grid variables are valid even if all inputs are None
    if xvals is None: xvals = np.array([0])
    if yvals is None: yvals = np.array([0])
    if zvals is None: zvals = np.array([0])
    if npml is None: npml = (0,0,0,0,0,0)
    if bc is None: bc = (0,0,0)

    # Unmask any masked arrays passed in
    inputs = [
        Ex_total, Ey_total, Ez_total, Ex_sc, Ey_sc, Ez_sc, Hx_sc, Hy_sc, Hz_sc,
        Ex_inc, Ey_inc, Ez_inc, Hx_total, Hy_total, Hz_total, Hx_inc, Hy_inc, Hz_inc,
        contour_data, eps_data_for_contour_background
    ]
    unmasked = [handle_masked_data(arr) for arr in inputs]
    (Ex_total, Ey_total, Ez_total, Ex_sc, Ey_sc, Ez_sc, Hx_sc, Hy_sc, Hz_sc,
     Ex_inc, Ey_inc, Ez_inc, Hx_total, Hy_total, Hz_total, Hx_inc, Hy_inc, Hz_inc,
     contour_data_unmasked, eps_data_for_contour_background_unmasked
     ) = unmasked

    if spherical_data:
        spherical_data = tuple(handle_masked_data(sd) for sd in spherical_data)
        theta_r, phi_r, I_sph = spherical_data
        ff_sphere_radius = meas.get("far_field_radius")
    else:
        theta_r, phi_r, I_sph, ff_sphere_radius = None, None, None, None

    if cylindrical_data:
        cylindrical_data = tuple(handle_masked_data(cd) for cd in cylindrical_data)
        z_obs, phi_cyl, I_cyl = cylindrical_data
        ff_cyl_radius = meas.get("far_field_radius")
        ff_cyl_length = meas.get("far_field_length", 1.0)
    else:
        z_obs, phi_cyl, I_cyl, ff_cyl_radius, ff_cyl_length = None, None, None, None, None

    if caps_data:
        caps_data = tuple(handle_masked_data(cd) for cd in caps_data)

    obj_radius = sim.simulation.get("radius")
    print(f"  → Object radius: {obj_radius:.2e}" if obj_radius is not None else "  → Object radius: N/A")

    os.makedirs(results_dir, exist_ok=True)
    plot2d = Plot2D(results_dir=results_dir, font_size=18)
    viz_opts = opts.get("viz_options", {}) if isinstance(opts, dict) else {}

    # --- Plotting Section with Individual Error Handling ---

    # 1. Plot 2D Slices of 3D Fields
    # This section will only run if field data is actually provided.
    field_list = [
        ("Ex_total", Ex_total), ("Ey_total", Ey_total), ("Ez_total", Ez_total),
        ("Hx_total", Hx_total), ("Hy_total", Hy_total), ("Hz_total", Hz_total),
        ("Ex_sc", Ex_sc), ("Ey_sc", Ey_sc), ("Ez_sc", Ez_sc),
        ("Hx_sc", Hx_sc), ("Hy_sc", Hy_sc), ("Hz_sc", Hz_sc),
        ("Ex_inc", Ex_inc), ("Ey_inc", Ey_inc), ("Ez_inc", Ez_inc),
        ("Hx_inc", Hx_inc), ("Hy_inc", Hy_inc), ("Hz_inc", Hz_inc)
    ]

    for name, data3d in field_list:
        # Determine which plots to generate for this field
        should_plot = False
        if "total" in name and viz_opts.get('plot_total_fields_slices', False): should_plot = True
        if "sc" in name and viz_opts.get('plot_scattered_fields_slices', False): should_plot = True
        if "inc" in name and viz_opts.get('plot_incident_fields', False): should_plot = True
        
        if not should_plot:
            continue

        try:
            if data3d is None or not isinstance(data3d, np.ndarray) or data3d.ndim != 3:
                print(f"Skipping 2D slices for {name} (invalid or empty data).")
                continue
            
            plot2d.plot_slices_with_pml(
                data3d,
                xvals, yvals, zvals,
                *npml,
                cmap=('seismic_r' if "sc" in name else 'bwr'),
                title=f"{name}_slices_{permutation_str}",
                pml_geometry=sim.simulation.get("pml_geometry", "cartesian"),
                BC=bc
            )
        except Exception as e:
            print(f"*** DEBUG: Error plotting 2D slices for {name}. SKIPPING. Exception: {e!r}")
        finally:
            plt.close('all')

    # 2. Plot Spherical Polar Cuts
    try:
        if viz_opts.get("plot_spherical", False) and spherical_data and I_sph is not None and I_sph.size > 0:
            plot2d.plot_spherical(
                data=I_sph,
                theta=theta_r,
                phi=phi_r,
                title=f"Spherical Polar Cuts – {permutation_str}"
            )
    except Exception as e:
        print(f"*** DEBUG: Error plotting spherical polar cuts. SKIPPING. Exception: {e!r}")
        plt.close('all')

    # 3. Plot Cylindrical Polar Cuts
    try:
        if viz_opts.get("plot_cylindrical", False) and cylindrical_data and I_cyl is not None and I_cyl.size > 0:
            plot2d.plot_cylindrical(
                data=I_cyl,
                z=z_obs,
                phi=phi_cyl,
                title=f"Cylindrical Polar Cuts – {permutation_str}"
            )
    except Exception as e:
        print(f"*** DEBUG: Error plotting cylindrical polar cuts. SKIPPING. Exception: {e!r}")
        plt.close('all')

    # 4. Plot 3D Far-Field Surfaces
    plotter3d = Plot3D(results_dir=results_dir, font_size=18)
    try:
        if viz_opts.get("plot_far_field_surface", False) and spherical_data and I_sph is not None and I_sph.size > 0 and ff_sphere_radius is not None:
            print("  → Plotting spherical far-field surface...")
            plotter3d.plot_3d_spherical(
                theta=theta_r,
                phi=phi_r,
                intensity=I_sph,
                title=f"FarField_Sphere3D_{permutation_str}"
            )
    except Exception as e:
        print(f"*** DEBUG: Error plotting 3D spherical far-field surface. SKIPPING. Exception: {e!r}")
        plt.close('all')

    # 5. Plot Contour
    try:
        if viz_opts.get("plot_contour", False) and contour_data_unmasked is not None and contour_data_unmasked.size > 0:
            print("  → Plotting contour...")
            fig_contour, ax_contour = plt.subplots(figsize=(BASE_SIZE, BASE_SIZE))
            
            if eps_data_for_contour_background_unmasked is not None and eps_data_for_contour_background_unmasked.ndim == 3:
                Nz_eps_bg = eps_data_for_contour_background_unmasked.shape[2]
                eps_bg_slice = eps_data_for_contour_background_unmasked[:, :, Nz_eps_bg//2]
                
                dx_vis = xvals[1] - xvals[0] if len(xvals) > 1 else 1.0
                dy_vis = yvals[1] - yvals[0] if len(yvals) > 1 else 1.0
                extent_xy = [
                    xvals[0] - dx_vis/2, xvals[-1] + dx_vis/2,
                    yvals[0] - dy_vis/2, yvals[-1] + dy_vis/2
                ]
                
                ax_contour.imshow(np.real(eps_bg_slice.T), origin='lower', aspect='equal',
                                  cmap='Greys', extent=extent_xy, alpha=0.5)

            ax_contour.plot(contour_data_unmasked[:, 0], contour_data_unmasked[:, 1], 'r-', linewidth=1)
            ax_contour.set_title(f"Contour - {permutation_str}")
            ax_contour.set_xlabel("X (m)")
            ax_contour.set_ylabel("Y (m)")
            ax_contour.grid(True)
            ax_contour.set_aspect('equal', adjustable='box')
            plt.tight_layout()
            out_contour = os.path.join(results_dir, f"Contour_{permutation_str}.png")
            fig_contour.savefig(out_contour, dpi=150)
            plt.close(fig_contour)
    except Exception as e:
        print(f"*** DEBUG: Error plotting contour data. SKIPPING. Exception: {e!r}")
        plt.close('all')

    print(f"--- Finished visualize_all for: {permutation_str} ---")
