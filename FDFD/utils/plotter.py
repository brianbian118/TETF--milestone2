#!/usr/bin/env python3
"""
plotter.py: Unified plotting utilities with configurable styles for 2D, 3D, and PML visualizations.
Allows switching between 'dark', 'dark', and 'neutral' themes.
"""
import math
import os
import re
from matplotlib.lines import Line2D
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.patches import Circle, Patch
from mpl_toolkits.axes_grid1 import make_axes_locatable
import config
import importlib

# Reload config in case SAVE_DIR has changed
importlib.reload(config) if 'importlib' in globals() else None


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
    m = np.max(np.abs(np.real(region)))
    return (-m, m)


class PlotStyle:
    """
    Manage global plot styles across all plotter classes.
    """
    STYLES = {
        'dark': {
            'mpl_style':        'dark_background',
            # make 2D axes fully transparent
            'axes.facecolor':   'none',
            # keep figure black
            'figure.facecolor': '#000000',
            # text and ticks in white
            'axes.labelcolor':  'white',
            'xtick.color':      'white',
            'ytick.color':      'white',
            # light grid
            'grid.color':       'gray',
            'grid.alpha':       0.2,
            # 3D plot settings to prevent white lines
            'axes3d.grid':      True,
        },
        # 'light': {
        #     'mpl_style': 'default',  # Changed from 'ggplot' to avoid white 3D wireframes
        #     'axes.facecolor': '#FFFFFF',
        #     'figure.facecolor': '#FFFFFF',
        #     'axes.labelcolor': 'black',
        #     'xtick.color': 'black',
        #     'ytick.color': 'black',
        #     'grid.color': 'gray',
        #     'grid.alpha': 0.3,
        #     # 3D plot settings to prevent white lines
        #     'axes3d.grid': True,
        # },
        'light': {
            # New clean light style for 3D electromagnetic visualizations
            'mpl_style': 'default',
            'axes.facecolor': 'none',  # Transparent 2D backgrounds
            'figure.facecolor': 'none',  # Transparent figure background
            'axes.labelcolor': 'black',
            'xtick.color': 'black', 
            'ytick.color': 'black',
            'grid.color': 'black',  # Darker gray for better visibility
            'grid.alpha': 0.4,
            'axes3d.grid': True,
        },
        'neutral': {
            'mpl_style': 'seaborn-v0_8-muted',  # Updated seaborn style name
            'axes.facecolor': 'none',
            'figure.facecolor': '#F0F0F0',
            'axes.labelcolor': 'black',
            'xtick.color': 'black',
            'ytick.color': 'black',
            'grid.color': 'gray',
            'grid.alpha': 0.3,
        },
        'clean': {
            # Minimal style with no ticks or grid - pure focus on content
            'mpl_style': 'default',
            'axes.facecolor': 'none',  # Transparent 2D backgrounds
            'figure.facecolor': 'none',  # Transparent figure background
            'axes.labelcolor': 'none',
            'xtick.color': 'none',  # No tick colors
            'ytick.color': 'none',
            'grid.color': 'none',   # No grid
            'grid.alpha': 0.0,      # Completely transparent grid
            'axes3d.grid': False,   # No 3D grid
            'xtick.major.size': 0,  # No tick marks
            'ytick.major.size': 0,
            'xtick.minor.size': 0,
            'ytick.minor.size': 0,
        }
    }
    @staticmethod
    def apply(style_name: str = 'dark', font_size: int = 18):
        """
        Apply the selected style and font sizing to all plots.
        """
        style = PlotStyle.STYLES.get(style_name, PlotStyle.STYLES['light'])
        # Base style
        plt.style.use(style['mpl_style'])
        # Apply rcParams
        mpl.rcParams['font.size'] = font_size
        mpl.rcParams['axes.labelsize'] = font_size
        mpl.rcParams['xtick.labelsize'] = font_size //1.5
        mpl.rcParams['ytick.labelsize'] = font_size //1.5
        mpl.rcParams['legend.fontsize'] = font_size //1.5
        mpl.rcParams['figure.titlesize'] = font_size
        # Theme parameters
        for key, val in style.items():
            if key == 'mpl_style':
                continue
            mpl.rcParams[key] = val
        # Default color cycle
        mpl.rcParams['axes.prop_cycle'] = mpl.cycler(color=plt.cm.tab10.colors)


class BasePlotter:
    """
    Base class for plotters that handles style application and result directory.
    """
    def __init__(self, results_dir: str = None,
                 style: str = 'light', font_size: int = 18):
        self.results_dir = results_dir or config.SAVE_DIR
        os.makedirs(self.results_dir, exist_ok=True)
        self.style = style
        self.font_size = font_size
        PlotStyle.apply(self.style, self.font_size)

def compute_triad_vectors(theta_deg, phi_deg, pol_angle_deg=0.0):
    """
    Computes and returns the mutually orthogonal unit vectors (k̂, Ê, Ĥ)
    for a Transverse Electro-Magnetic (TEM) plane wave.

    k̂: Propagation direction vector.
    Ê: Electric field direction vector.
    Ĥ: Magnetic field direction vector.

    These vectors satisfy:
    1. Ê ⊥ k̂  (E-field is transverse)
    2. Ĥ ⊥ k̂  (H-field is transverse)
    3. Ê ⊥ Ĥ  (E and H fields are orthogonal)
    4. ||k̂|| = ||Ê|| = ||Ĥ|| = 1 (Unit vectors)
    5. (Ê, Ĥ, k̂) form a right-handed system (since Ĥ ~ k̂ × Ê).

    Parameters:
      θ (theta_deg): Polar angle from +Z axis (0 to 180 degrees).
      φ (phi_deg): Azimuthal angle from +X axis in the XY-plane (0 to 360 degrees).
      α (pol_angle_deg): Polarization angle of the E-field in the transverse plane.
    """
    # angles → radians
    θ, ϕ, α = np.deg2rad([theta_deg, phi_deg, pol_angle_deg])

    # 1) propagation unit vector
    k_hat = np.array([
        np.sin(θ) * np.cos(ϕ),
        np.sin(θ) * np.sin(ϕ),
        np.cos(θ)
    ], dtype=float)
    k_hat /= np.linalg.norm(k_hat)

    # 2) transverse basis: project global x̂
    x_hat = np.array([1.0, 0.0, 0.0])
    y_hat = np.array([0.0, 1.0, 0.0])
    p1 = x_hat - np.dot(x_hat, k_hat) * k_hat
    if np.linalg.norm(p1) < 1e-8:
        # fallback to ŷ if x̂ is nearly collinear
        p1 = y_hat - np.dot(y_hat, k_hat) * k_hat
    p1 /= np.linalg.norm(p1)

    # 3) second transverse vector
    p2 = np.cross(k_hat, p1)
    p2 /= np.linalg.norm(p2)

    # 4) construct E and H
    E_hat = np.cos(α) * p1 + np.sin(α) * p2
    H_hat = np.cross(k_hat, E_hat)
    H_hat /= np.linalg.norm(H_hat)

    return k_hat, E_hat, H_hat


def plot_em_wave_triad(
        k_hat, E_hat, H_hat,
        wavelength=1.0, length=1.0, n_points=300,
        amp_ratio=0.5, phase_offset=0.0,
        view_elev=20, view_azim=45,
        title=None,
        show_orthogonality=True,
        pol_angle_deg=0.0,
        theta_deg=0.0,
        phi_deg=0.0,
        results_dir="results/ortho_triads"  # Default results directory
    ):
    """
    Draw a 3-D TEM wave ensuring strict visualization of orthogonality.
    """
    PlotStyle.apply('light')
    k = k_hat
    e = E_hat / np.linalg.norm(E_hat)
    h = H_hat / np.linalg.norm(H_hat)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=view_elev, azim=view_azim)
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)

    s = np.linspace(0, length, n_points)
    phase = 2 * np.pi * s / wavelength + phase_offset
    E_amp = amp_ratio * wavelength * np.sin(phase)
    H_amp = amp_ratio * wavelength * np.sin(phase) / 3

    origins = np.outer(s, k)
    tips_E = origins + E_amp[:, None] * e
    tips_H = origins + H_amp[:, None] * h

    ax.plot(*tips_E.T, 'r-', lw=2, label='E')
    ax.plot(*tips_H.T, 'b-', lw=2, label='H')

    stride = max(1, n_points // 15)
    mask = (np.abs(E_amp) + np.abs(H_amp)) > amp_ratio * wavelength * 0.1
    for i in range(0, n_points, stride):
        if not mask[i]:
            continue
        ax.quiver(*origins[i], *(tips_E[i] - origins[i]), color='r', lw=1.5, arrow_length_ratio=0.1)
        ax.quiver(*origins[i], *(tips_H[i] - origins[i]), color='b', lw=1.5, arrow_length_ratio=0.1)

    ax.quiver(0, 0, 0, *(k * length), color='k', lw=2.5, arrow_length_ratio=0.08)
    ax.plot([0, e[0] * amp_ratio * wavelength],
            [0, e[1] * amp_ratio * wavelength],
            [0, e[2] * amp_ratio * wavelength], 'r--', lw=2, label='Ê')
    ax.plot([0, h[0] * amp_ratio * wavelength],
            [0, h[1] * amp_ratio * wavelength],
            [0, h[2] * amp_ratio * wavelength], 'b--', lw=2, label='Ĥ')

    plane_color = '#4285F4'
    plane_legend = Patch(facecolor=plane_color, alpha=0.3, label='Incident Plane')
    if show_orthogonality:
        u = np.linspace(-length * 0.5, length * 0.5, 15)
        U, V = np.meshgrid(u, u)
        Xp = U * e[0] + V * h[0]
        Yp = U * e[1] + V * h[1]
        Zp = U * e[2] + V * h[2]
        ax.plot_surface(Xp, Yp, Zp, color=plane_color, alpha=0.2,
                        edgecolor=plane_color, linewidth=0.2)

    all_pts = np.vstack([origins, tips_E, tips_H, [[0, 0, 0]], [k * length]])
    mins, maxs = all_pts.min(axis=0), all_pts.max(axis=0)
    center = (mins + maxs) / 2
    span = (maxs - mins).max()
    lo, hi = center - span / 2, center + span / 2
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])

    ticks = np.linspace(-span / 2, span / 2, 7)
    ax.set_xticks(ticks + center[0]); ax.set_yticks(ticks + center[1]); ax.set_zticks(ticks + center[2])
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.set_pane_color((1, 1, 1, 0))
    ax.grid(True)
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.tick_params(length=0)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')

    legend_handles = [
        Line2D([0], [0], color='r', lw=2, label='E'),
        Line2D([0], [0], color='b', lw=2, label='H'),
        Line2D([0], [0], color='k', lw=2, label='k'),
        Line2D([0], [0], color='orange', lw=1.5, linestyle='--', label='θ'),
        Line2D([0], [0], color='yellow', lw=1.5, linestyle='--', label='φ'),
        Line2D([0], [0], color='purple', lw=1.5, linestyle='--', label='α'),
        plane_legend
    ]
    leg = fig.legend(handles=legend_handles, loc='lower right', frameon=False, fontsize=10)
    leg.get_frame().set_alpha(0.0)

    if title is None:
        θ_val, φ_val = np.degrees(np.arccos(np.clip(k[2], -1, 1))), np.degrees(np.arctan2(k[1], k[0])) % 360
        # title = f"θ{θ_val:.0f}_φ{φ_val:.0f}_pol0"
        # pol should be alpha greek letter
        title = f"θ{theta_deg:.0f} φ{phi_deg:.0f} α{pol_angle_deg:.0f}"
    ax.set_title(title)
    #reduce padding around figure no tight_layout
    fig.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
    
    fig.savefig(os.path.join(results_dir, title + '.png'), dpi=400)
    plt.close(fig)

    return k, e, h

def plot_incident_triad(
    theta_deg, phi_deg, pol_angle_deg=0.0,
    scale=1.0, title=None, results_dir="results",
    view_angles=None, arc_resolution=100
):
    """
    Plot the E–H–k triad for an incident plane wave from multiple
    camera views, using the same style as plot_em_wave_triad.

    After plotting the triad arrows/arcs, it calls plot_em_wave_triad
    once using the first view in view_angles (or default) to overlay
    the full EM wave visualization.
    """
    os.makedirs(results_dir, exist_ok=True)
    
    # Apply consistent styling
    PlotStyle.apply('light')

    # Compute unit vectors
    k_hat, E_hat, H_hat = compute_triad_vectors(theta_deg, phi_deg, pol_angle_deg)

    # Default view angles if none provided
    if view_angles is None:
        view_angles = [(20, 30), (20, 150), (80, 45), (0, 0)]

    # Create multi-view figure with same size as wave plot
    n = len(view_angles)
    fig = plt.figure(figsize=(10, 8))  # Same size as wave plot
    fig.patch.set_alpha(0.0)

    # Plot each camera view
    for i, (elev, azim) in enumerate(view_angles, start=1):
        ax = fig.add_subplot(1, n, i, projection='3d')
        ax.view_init(elev=elev, azim=azim)
        ax.patch.set_alpha(0.0)

        # Draw triad vectors
        O = np.zeros(3)
        ax.quiver(*O, *(k_hat * scale), color='k', lw=2.5, arrow_length_ratio=0.08)
        ax.quiver(*O, *(E_hat * scale), color='r', lw=1.5, arrow_length_ratio=0.1)
        ax.quiver(*O, *(H_hat * scale), color='b', lw=1.5, arrow_length_ratio=0.1)
        
        # Add vector labels near the tips
        label_offset = 1.1  # Slightly beyond vector tips
        ax.text(*(k_hat * scale * label_offset), 'k̂', color='k', fontsize=12, fontweight='bold')
        ax.text(*(E_hat * scale * label_offset), 'Ê', color='r', fontsize=12, fontweight='bold')
        ax.text(*(H_hat * scale * label_offset), 'Ĥ', color='b', fontsize=12, fontweight='bold')
        
        # Add dashed reference lines
        ax.plot([0, E_hat[0] * scale], [0, E_hat[1] * scale], [0, E_hat[2] * scale], 
                'r--', lw=1, alpha=0.7)
        ax.plot([0, H_hat[0] * scale], [0, H_hat[1] * scale], [0, H_hat[2] * scale], 
                'b--', lw=1, alpha=0.7)

        # Add angular indicators
        # θ arc (polar angle)
        θ = np.deg2rad(theta_deg)
        z_hat = np.array([0,0,1])
        ref = np.array([k_hat[0], k_hat[1], 0.0])
        if np.linalg.norm(ref) > 0:
            ref /= np.linalg.norm(ref)
        t = np.linspace(0, θ, arc_resolution)
        arcθ = np.cos(t)[:,None]*z_hat + np.sin(t)[:,None]*ref
        ax.plot(arcθ[:,0]*scale*0.3, arcθ[:,1]*scale*0.3, arcθ[:,2]*scale*0.3,
                color='orange', linestyle='--', lw=1.5)
        # Label θ arc
        if θ > 0.1:  # Only label if angle is meaningful
            mid_idx = len(arcθ) // 2
            ax.text(arcθ[mid_idx,0]*scale*0.35, arcθ[mid_idx,1]*scale*0.35, arcθ[mid_idx,2]*scale*0.35,
                    'θ', color='orange', fontsize=10, fontweight='bold')

        # φ arc (azimuthal angle)
        ϕ = np.deg2rad(phi_deg)
        r = scale * 0.3
        if phi_deg > 1e-3:
            t2 = np.linspace(0, ϕ, arc_resolution)
            arcφ = np.vstack((np.cos(t2)*r, np.sin(t2)*r, np.zeros_like(t2))).T
            ax.plot(arcφ[:,0], arcφ[:,1], arcφ[:,2],
                    color='yellow', linestyle='--', lw=1.5)
            # Label φ arc
            mid_idx = len(arcφ) // 2
            ax.text(arcφ[mid_idx,0]*1.2, arcφ[mid_idx,1]*1.2, arcφ[mid_idx,2],
                    'φ', color='yellow', fontsize=10, fontweight='bold')

        # α arc (polarization angle)
        α = np.deg2rad(pol_angle_deg)
        if pol_angle_deg > 1e-3:
            tmp = np.array([1,0,0]) - np.dot(np.array([1,0,0]), k_hat) * k_hat
            if np.linalg.norm(tmp) < 1e-8:
                tmp = np.array([0,1,0]) - np.dot(np.array([0,1,0]), k_hat) * k_hat
            p1 = tmp / np.linalg.norm(tmp)
            p2 = np.cross(k_hat, p1)
            p2 /= np.linalg.norm(p2)
            t3 = np.linspace(0, α, arc_resolution)
            arcα = (np.outer(np.cos(t3), p1) + np.outer(np.sin(t3), p2)) * scale * 0.3
            arcα += k_hat * 0.15 * scale
            ax.plot(arcα[:,0], arcα[:,1], arcα[:,2],
                    color='purple', linestyle='--', lw=1.5)
            # Label α arc
            mid_idx = len(arcα) // 2
            ax.text(arcα[mid_idx,0]*1.1, arcα[mid_idx,1]*1.1, arcα[mid_idx,2]*1.1,
                    'α', color='purple', fontsize=10, fontweight='bold')

        # Set centered axis limits - triad should be centered at origin
        # Use scale to determine symmetric limits around origin
        lim = scale * 1.3  # Slightly larger than vectors for good visibility
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)

        # Use same tick generation as wave function but centered
        span = 2 * lim  # Total span for centered plot
        ticks = np.linspace(-lim, lim, 7)  # 7 ticks symmetric around origin
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_zticks(ticks)
        
        # APPLY EXACT SAME STYLING AS FIRST FUNCTION
        for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane.set_pane_color((1, 1, 1, 0))
        ax.grid(True)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        ax.tick_params(length=0)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
        # AGGRESSIVE WIREFRAME REMOVAL (same as enhanced PlotStyle method)
        try:
            ax.xaxis._axinfo["axisline"]["linewidth"] = 0
            ax.yaxis._axinfo["axisline"]["linewidth"] = 0
            ax.zaxis._axinfo["axisline"]["linewidth"] = 0
            ax.xaxis._axinfo["axisline"]["color"] = (0, 0, 0, 0)
            ax.yaxis._axinfo["axisline"]["color"] = (0, 0, 0, 0)
            ax.zaxis._axinfo["axisline"]["color"] = (0, 0, 0, 0)
        except:
            pass
        
        try:
            ax.xaxis.line.set_linewidth(0)
            ax.yaxis.line.set_linewidth(0)
            ax.zaxis.line.set_linewidth(0)
            ax.xaxis.line.set_color((0, 0, 0, 0))
            ax.yaxis.line.set_color((0, 0, 0, 0))
            ax.zaxis.line.set_color((0, 0, 0, 0))
        except:
            pass
        
        try:
            for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
                axis.line.set_visible(False)
                if hasattr(axis, '_axinfo'):
                    axis._axinfo['axisline']['linewidth'] = 0
                    axis._axinfo['axisline']['color'] = 'none'
        except:
            pass

    # No legend needed - vectors are directly labeled

    # Generate title if not provided
    if title is None:
        θ_val = np.degrees(np.arccos(np.clip(k_hat[2], -1, 1)))
        φ_val = np.degrees(np.arctan2(k_hat[1], k_hat[0])) % 360
        # title = f"θ{θ_val:.0f}_φ{φ_val:.0f}_pol{pol_angle_deg:.0f}"
        title = f"θ{theta_deg:.0f} φ{phi_deg:.0f} α{pol_angle_deg:.0f}"
    fig.suptitle(title)

    # Save with same settings as first function
    triad_filename = os.path.join(results_dir, f"triad_{title}.png")
    fig.savefig(triad_filename, dpi=400)
    plt.close(fig)

    # Generate companion EM wave plot
    elev0, azim0 = view_angles[0]
    plot_em_wave_triad(
        k_hat, E_hat, H_hat,
        view_elev=elev0, view_azim=azim0,
        title=title,
        show_orthogonality=True,
        pol_angle_deg=pol_angle_deg,
        theta_deg=theta_deg, phi_deg=phi_deg
    )
    
    return k_hat, E_hat, H_hat

class Plot2D(BasePlotter):
    """
    Class for generating 2D scattering and field slices: line, polar, heatmap, and PML slices.
    All methods safely wrap in try/except and ensure figures are closed.
    Legends are placed outside the plot area.
    """
    def __init__(self, results_dir: str = None, style: str = 'light', font_size: int = 18):
        super().__init__(results_dir, style, font_size)

    def _apply_style(self):
        """Applies the configured style and font size."""
        PlotStyle.apply(self.style, self.font_size)

    def plot_spherical(self, data: np.ndarray, theta: np.ndarray, phi: np.ndarray, title: str) -> None:
        """
        Generate essential plots for spherical data showing primary theta and phi distributions.
        """
        base = sanitize_filename(title)
        #to numpy
        data = np.array(data)
        theta = np.array(theta)
        phi = np.array(phi)
        # --- THETA = 90° POLAR PLOT (EQUATORIAL PLANE) ---
        try:
            self._apply_style()
            fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={'projection':'polar'})
            
            # Find index closest to 90 degrees (π/2 radians)
            theta_90_idx = np.argmin(np.abs(theta - np.pi/2))
            
            # Get data for equatorial plane
            I = _normalize(np.abs(data[theta_90_idx, :]))
            
            # Create a closed curve
            phi_ext = np.concatenate([phi, [phi[0] + 2*np.pi]])
            I_ext = np.concatenate([I, [I[0]]])
            
            # Plot without multiple lines - just the equatorial plane
            ax.plot(phi_ext, I_ext, linewidth=2.5, color='blue')
            
            # Configure plot
            ax.grid(True, alpha=0.7)
            ax.set_title(f"Equatorial Plane (θ=90°)\n{title}")
            ax.set_rticks([0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_rlabel_position(45)
            
            # Save figure
            fig.savefig(os.path.join(self.results_dir, f"{base}_equatorial.png"), dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.equatorial_plane] Error: {e!r}")
        finally:
            plt.close('all')

        # --- PHI_R = 0° LINEAR PLOT (PRINCIPAL PLANE) ---
        try:
            self._apply_style()
            fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={'projection':'polar'})
            
            # Find indices closest to phi = 0° and phi = 180°
            phi_0_idx = np.argmin(np.abs(phi))

            
            # Plot phi = 0° (forward-backward plane)
            I_0 = _normalize(np.abs(data[:, phi_0_idx]))
            ax.plot(np.degrees(theta), I_0, linewidth=2.5, 
                    label=f"φ=0° (Forward-Backward)", color='red')
            
            # Configure plot
            ax.set(xlabel='θ (deg)', ylabel='Normalized Intensity')
            ax.set_title(f"Principal Plane Cut\n{title}")
            ax.grid(True, alpha=0.7)
            ax.legend(loc='best')
            ax.set_xlim(0, 180)
            ax.set_ylim(0, 1.05)
            
            # Save figure
            fig.savefig(os.path.join(self.results_dir, f"{base}_principal_plane.png"), dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.principal_plane] Error: {e!r}")
        finally:
            plt.close('all')
            
        # --- HEATMAP (For reference) ---
        try:
            self._apply_style()
            F = np.abs(data)
            Fn = _normalize(F)
            FdB = 20 * np.log10(np.clip(Fn, 1e-6, 1.0))
            theta_deg = np.degrees(theta)
            phi_deg = np.degrees(phi)
            mask = theta_deg <= 180
            TH = theta_deg[mask]
            fig, ax = plt.subplots(figsize=(12, 8))
            pcm = ax.pcolormesh(phi_deg, TH, FdB[mask, :],
                            cmap='jet', vmin=-40, vmax=0, shading='auto')
            # Place colorbar with padding
            cbar = fig.colorbar(pcm, ax=ax, label='Normalized Intensity (dB)', pad=0.02)
            ax.set(xlabel='φ (deg)', ylabel='θ (deg)')
            
            # Add markers for principal cuts
            phi_0_deg = phi_deg[np.argmin(np.abs(phi))]
            phi_180_deg = phi_deg[np.argmin(np.abs(phi - np.pi))]
            theta_90_deg = TH[np.argmin(np.abs(theta[mask] - np.pi/2))]
            
            ax.axhline(y=theta_90_deg, color='blue', linestyle='--', alpha=0.7, 
                    label=f'Equatorial Plane (θ={theta_90_deg:.1f}°)')
            ax.axvline(x=phi_0_deg, color='red', linestyle='--', alpha=0.7, 
                    label=f'Principal Plane φ={phi_0_deg:.1f}°')
            ax.axvline(x=phi_180_deg, color='red', linestyle='-.', alpha=0.7, 
                    label=f'Principal Plane φ={phi_180_deg:.1f}°')
            
            ax.legend(loc='upper right')
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.set_title(f"Scattering Pattern Overview\n{title}")
            
            fig.tight_layout()
            fig.savefig(os.path.join(self.results_dir, f"{base}_overview.png"), dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.plot_spherical heatmap] Error: {e!r}")
        finally:
            plt.close('all')


    def plot_cylindrical(self, data: np.ndarray, z: np.ndarray, phi: np.ndarray, title: str) -> None:
        """
        Generate simplified cylindrical data plots focusing on principal planes.
        """
        base = sanitize_filename(title)
        #to numpy
        data = np.array(data)
        z = np.array(z)
        phi = np.array(phi)
        # Standardize data shape
        n_z_expected, n_phi_expected = len(z), len(phi)
        if data.shape == (n_phi_expected, n_z_expected):
            print(f"Warning: Transposing data from {data.shape} to ({n_z_expected}, {n_phi_expected})")
            data = data.T
        elif data.shape != (n_z_expected, n_phi_expected):
            raise ValueError(f"Data shape {data.shape} mismatch with z ({n_z_expected}) and phi ({n_phi_expected})")
        
        # --- CYLINDRICAL POLAR PLOT AT Z=0 (MID-PLANE) ---
        try:
            self._apply_style()
            fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={'projection':'polar'})
            
            # Find the index for z ≈ 0 (or mid-point if no exact match)
            if 0 in z:
                z_0_idx = np.where(z == 0)[0][0]
            else:
                z_0_idx = len(z) // 2  # Middle z value
            
            # Extract data for z=0 plane
            I = _normalize(np.abs(data[z_0_idx, :]))
            
            # Create a closed curve
            phi_ext = np.concatenate([phi, [phi[0] + 2*np.pi]])
            I_ext = np.concatenate([I, [I[0]]])
            
            # Plot the z=0 plane data
            ax.plot(phi_ext, I_ext, linewidth=2.5, color='blue')
            
            # Configure plot
            ax.grid(True, alpha=0.7)
            ax.set_title(f"Mid-plane Scattering (z={z[z_0_idx]:.2e}m)\n{title}")
            ax.set_rticks([0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_rlabel_position(45)
            
            # Save figure
            fig.savefig(os.path.join(self.results_dir, f"{base}_midplane.png"), dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.midplane_polar] Error: {e!r}")
        finally:
            plt.close('all')

        # --- Z-PROFILE AT PHI = 0° AND 180° ---
        try:
            self._apply_style()
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Find phi indices for 0° and 180°
            phi_0_idx = np.argmin(np.abs(phi))
            
            # Plot z-profile at phi = 0°
            I_0 = _normalize(np.abs(data[:, phi_0_idx]))
            ax.plot(z, I_0, linewidth=2.5, label=f"φ=0°", color='red')
            
            # Configure plot
            ax.set(xlabel='z (m)', ylabel='Normalized Intensity')
            ax.grid(True, alpha=0.7)
            ax.legend(loc='best')
            
            # Save figure
            fig.savefig(os.path.join(self.results_dir, f"{base}_axial_profile.png"), dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.axial_profile] Error: {e!r}")
        finally:
            plt.close('all')
            
        # --- HEATMAP OVERVIEW ---
        try:
            self._apply_style()
            # Create heatmap
            fig, ax = plt.subplots(figsize=(12, 8))
            data_norm = _normalize(np.abs(data))
            data_db = 20 * np.log10(np.clip(data_norm, 1e-6, 1.0))
            
            pcm = ax.pcolormesh(np.degrees(phi), z, data_db,
                            cmap='jet', vmin=-40, vmax=0, shading='auto')
            
            # Add colorbar
            cbar = fig.colorbar(pcm, ax=ax, label='Normalized Intensity (dB)', pad=0.02)
            
            # Configure plot
            ax.set(xlabel='φ (deg)', ylabel='z (m)')
            ax.set_title(f"Cylindrical Pattern Overview\n{title}")
            
            # Add markers for primary planes
            phi_0_deg = np.degrees(phi[np.argmin(np.abs(phi))])
            phi_180_deg = np.degrees(phi[np.argmin(np.abs(phi - np.pi))])
            z_0 = z[np.argmin(np.abs(z))] if np.min(np.abs(z)) < 1e-10 else z[len(z)//2]
            
            ax.axhline(y=z_0, color='blue', linestyle='--', alpha=0.7, 
                    label=f'Mid-plane (z={z_0:.2e}m)')
            ax.axvline(x=phi_0_deg, color='red', linestyle='--', alpha=0.7, 
                    label=f'Principal Plane φ={phi_0_deg:.1f}°')
            ax.axvline(x=phi_180_deg, color='red', linestyle='-.', alpha=0.7, 
                    label=f'Principal Plane φ={phi_180_deg:.1f}°')
            
            ax.legend(loc='best')
            ax.grid(True, linestyle='--', alpha=0.5)
            
            fig.tight_layout()
            fig.savefig(os.path.join(self.results_dir, f"{base}_cylindrical_overview.png"), dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.cylindrical_heatmap] Error: {e!r}")
        finally:
            plt.close('all')
    def plot_slices_with_pml(self, field3d, xvals, yvals, zvals,
                             pml_x_lo, pml_x_hi, pml_y_lo, pml_y_hi, pml_z_lo, pml_z_hi,
                             cmap='seismic_r', title="", 
                             x_slice=None, y_slice=None, z_slice=None,
                             pml_geometry='cartesian', BC=(0,0,0),
                             alpha=1.0, font_size=12,
                             save_path=None):
        """
        Plot three orthogonal slices (XY, XZ, YZ) of a 3D field with markers
        showing PML boundaries. Each slice has its own color range, ignoring PML.
        """
        Nx, Ny, Nz = field3d.shape
        # Default slices near 0
        def find_slice_index(vals, target=None):
            if target is None:
                return np.argmin(np.abs(vals))
            return np.argmin(np.abs(vals - target))
        
        ix0 = find_slice_index(xvals, x_slice)
        iy0 = find_slice_index(yvals, y_slice)
        iz0 = find_slice_index(zvals, z_slice)

        # Extract slices
        slice_xy = np.real(field3d[:, :, iz0]).T  # shape = (Ny, Nx)
        slice_xz = np.real(field3d[:, iy0, :]).T  # shape = (Nz, Nx)
        slice_yz = np.real(field3d[ix0, :, :]).T  # shape = (Nz, Ny)

        fig, axs = plt.subplots(1, 3, figsize=(18, 6))

        # 1) XY slice color range ignoring PML
        vmin_xy, vmax_xy = compute_slice_vlims_2d(slice_xy,
                                                  pml_x_lo, pml_x_hi,
                                                  pml_y_lo, pml_y_hi)
        ax_xy = axs[0]
        im0 = ax_xy.imshow(slice_xy, origin='lower', cmap=cmap,
                           vmin=vmin_xy, vmax=vmax_xy, alpha=alpha,
                           extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]])
        ax_xy.set_title(f"Z = {zvals[iz0]:.2e}", fontsize=font_size)
        ax_xy.set_xlabel("x (m)", fontsize=font_size)
        ax_xy.set_ylabel("y (m)", fontsize=font_size)
        divider0 = make_axes_locatable(ax_xy)
        cax0 = divider0.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im0, cax=cax0)

        # Draw PML boundaries in XY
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
            circ = Circle((center_x, center_y), r_boundary,
                          edgecolor='k', facecolor='none', linestyle='--', linewidth=2, alpha=alpha)
            ax_xy.add_patch(circ)

        # 2) XZ slice
        vmin_xz, vmax_xz = compute_slice_vlims_2d(slice_xz,
                                                  pml_x_lo, pml_x_hi,
                                                  pml_z_lo, pml_z_hi)
        ax_xz = axs[1]
        im1 = ax_xz.imshow(slice_xz, origin='lower', cmap=cmap,
                           vmin=vmin_xz, vmax=vmax_xz, alpha=alpha,
                           extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]])
        ax_xz.set_title(f"Y = {yvals[iy0]:.2e}", fontsize=font_size)
        ax_xz.set_xlabel("x (m)", fontsize=font_size)
        ax_xz.set_ylabel("z (m)", fontsize=font_size)
        divider1 = make_axes_locatable(ax_xz)
        cax1 = divider1.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im1, cax=cax1)

        if BC[0] == 0:
            ax_xz.axvline(xvals[pml_x_lo], color='k', linestyle='--', alpha=alpha)
            ax_xz.axvline(xvals[-(pml_x_hi+1)], color='k', linestyle='--', alpha=alpha)
        if BC[2] == 0:
            ax_xz.axhline(zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
            ax_xz.axhline(zvals[-(pml_z_hi+1)], color='k', linestyle='--', alpha=alpha)

        # 3) YZ slice
        vmin_yz, vmax_yz = compute_slice_vlims_2d(slice_yz,
                                                  pml_y_lo, pml_y_hi,
                                                  pml_z_lo, pml_z_hi)
        ax_yz = axs[2]
        im2 = ax_yz.imshow(slice_yz, origin='lower', cmap=cmap,
                           vmin=vmin_yz, vmax=vmax_yz, alpha=alpha,
                           extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]])
        ax_yz.set_title(f"X = {xvals[ix0]:.2e}", fontsize=font_size)
        ax_yz.set_xlabel("y (m)", fontsize=font_size)
        ax_yz.set_ylabel("z (m)", fontsize=font_size)
        divider2 = make_axes_locatable(ax_yz)
        cax2 = divider2.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im2, cax=cax2)

        if BC[1] == 0:
            ax_yz.axvline(yvals[pml_y_lo], color='k', linestyle='--', alpha=alpha)
            ax_yz.axvline(yvals[-(pml_y_hi+1)], color='k', linestyle='--', alpha=alpha)
        if BC[2] == 0:
            ax_yz.axhline(zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
            ax_yz.axhline(zvals[-(pml_z_hi+1)], color='k', linestyle='--', alpha=alpha)

        out =  os.path.join(self.results_dir, f"{title}.png")
        plt.savefig(out, dpi=300)
    



class Plot3D(BasePlotter):
    """
    Class for generating 3D scattering visualizations.
    """
    def __init__(self, results_dir: str = None,
                 style: str = 'light', font_size: int = 18):
        super().__init__(results_dir, style, font_size)


    def plot_3d_spherical(self, theta, phi, intensity, title="3d_spherical"):
        """
        Plot intensity on the surface of the unit sphere.
        theta: 1D [Nθ]
        phi:   1D [Nφ]
        intensity: 2D array shape (Nθ, Nφ)
        """
        from mpl_toolkits.mplot3d import Axes3D  # noqa
        θ = np.asarray(theta)
        ϕ = np.asarray(phi)
        I = np.asarray(intensity)
        Th, Ph = np.meshgrid(θ, ϕ, indexing='ij')
        r = I  # or r = I / I.max() to normalize

        # spherical→cartesian
        X = r * np.sin(Th) * np.cos(Ph)
        Y = r * np.sin(Th) * np.sin(Ph)
        Z = r * np.cos(Th)

        fig = plt.figure(figsize=(8,8))
        ax  = fig.add_subplot(111, projection='3d')
        surf = ax.plot_surface(
            X, Y, Z,
            facecolors=plt.cm.viridis((I - I.min())/(I.max() - I.min())),
            rcount=θ.size, ccount=ϕ.size,
            linewidth=0, antialiased=False, shade=False
        )

        ax.set_box_aspect([1,1,1])
        ax.set_xlim(-1,1); ax.set_ylim(-1,1); ax.set_zlim(-1,1)
        m = plt.cm.ScalarMappable(cmap='inferno')
        m.set_array(I)
        fig.colorbar(m, ax=ax, shrink=0.6, label="Intensity (a.u.)")
        fig.savefig(os.path.join(self.results_dir, f"{sanitize_filename(title)}.png"), dpi=300)
        plt.close(fig)


    def plot_3d_cylindrical_with_caps(self, side_data, cap_data, R, title="3d_cylindrical"):
        """
        Full-disc end caps at z = +-R plus cylindrical side, shown in six views.
        """
        (z, phi, I_side) = side_data
        (r, phi2, I_top, I_bot) = cap_data

        # Convert masked arrays to plain ndarrays
        def _unmask(arr, fill_val=0.0):
            return arr.filled(fill_val) if isinstance(arr, np.ma.MaskedArray) else arr
        I_side, I_top, I_bot = _unmask(I_side), _unmask(I_top), _unmask(I_bot)
        #r z etc to numpy arrays
        z = np.asarray(z)
        phi = np.asarray(phi)
        phi2 = np.asarray(phi2)
        R = np.asarray(R)
        
        r = np.asarray(r)
        # Early out if no data
        if phi.size == 0 or phi2.size == 0:
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "No data available for plotting",
                    ha='center', va='center')
            fig.subplots_adjust(top=0.85)
            out = os.path.join(self.results_dir, f"{sanitize_filename(title)}_error.png")
            fig.savefig(out, dpi=300)
            plt.close(fig)
            return

        # Ensure phi arrays match
        if not np.allclose(phi, phi2):
            phi2 = phi

        # Setup figure
        fig = plt.figure(figsize=(18, 12))
        view_angles = [(30, 45), (30, 225), (0, 0), (0, 180), (90, 0), (-90, 0)]
        view_titles = ["Perspective 1", "Perspective 2", "Front View",
                       "Back View", "Top View", "Bottom View"]
        norm = Normalize(vmin=0.0, vmax=1.0)

        for i, (elev, azim) in enumerate(view_angles):
            ax = fig.add_subplot(2, 3, i+1, projection='3d')

            # Plot side
            phi_closed = np.append(phi, phi[0]) if phi.size>1 and not np.isclose(phi[0], phi[-1]) else phi
            data_side = np.vstack([I_side, I_side[0:1,:]]) if phi_closed.size>phi.size else I_side
            Phi_s, Z_s = np.meshgrid(phi_closed, z, indexing='ij')
            X_s, Y_s = R*np.cos(Phi_s), R*np.sin(Phi_s)
            ax.plot_surface(X_s, Y_s, Z_s,
                            facecolors=plt.cm.viridis(norm(data_side)),
                            rstride=1, cstride=1, antialiased=False, shade=False)

            # Plot caps
            phi2_closed = np.append(phi2, phi2[0]) if phi2.size>1 and not np.isclose(phi2[0], phi2[-1]) else phi2
            I_top_closed = np.vstack([I_top, I_top[0:1,:]]) if phi2_closed.size>phi2.size else I_top
            I_bot_closed = np.vstack([I_bot, I_bot[0:1,:]]) if I_bot.size and phi2_closed.size>phi2.size else I_bot
            Phi_c, Rg = np.meshgrid(phi2_closed, r, indexing='ij')
            X_c, Y_c = Rg*np.cos(Phi_c), Rg*np.sin(Phi_c)
            ax.plot_surface(X_c, Y_c, np.full_like(X_c, +R),
                            facecolors=plt.cm.viridis(norm(I_top_closed)),
                            rstride=1, cstride=1, antialiased=False, shade=False)
            if I_bot_closed.size:
                ax.plot_surface(X_c, Y_c, np.full_like(X_c, -R),
                                facecolors=plt.cm.viridis(norm(I_bot_closed)),
                                rstride=1, cstride=1, antialiased=False, shade=False)

            ax.view_init(elev=elev, azim=azim)
            ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
            ax.set_box_aspect([1,1,(z.max()-z.min())/R if z.size else 1])

        # Adjust layout to prevent overlap
        fig.subplots_adjust(left=0.03, right=0.90, top=0.95, bottom=0.05, 
                    wspace=0.3, hspace=0.3)
        # Single colorbar
        cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        fig.colorbar(plt.cm.ScalarMappable(cmap='viridis', norm=norm), cax=cax,
                     label='Normalised intensity')

        # Save and close
        out = os.path.join(self.results_dir, f"{sanitize_filename(title)}.png")
        fig.savefig(out, dpi=300)
        plt.close(fig)

    def plot_3d_cylindrical_annular_caps(self, side_data, cap_data, R, title="3d_cylindrical_rim"):
        """
        Thin annulus end-caps (only outer phi-variation at r=R) plus side.
        Enhanced to show six different views of the structure.
        """
        (z, phi_side, I_side) = side_data
        (r_cap, phi_cap, I_top, I_bot) = cap_data
        assert np.allclose(phi_side, phi_cap)
        # I_top, I_bot : shape (n_phi, n_r)
        
        norm = Normalize(vmin=0, vmax=1)
        
        # Create a 2x3 grid of subplots for the six views
        fig = plt.figure(figsize=(18, 12))
        
        # Define the six different view angles
        view_angles = [
            (30, 45),   # Perspective view 1
            (30, 225),  # Perspective view 2 (opposite side)
            (0, 0),     # Front view
            (0, 180),   # Back view
            (90, 0),    # Top view
            (-90, 0)    # Bottom view
        ]
        view_titles = ["Perspective 1", "Perspective 2", "Front View", "Back View", "Top View", "Bottom View"]
        
        for i, (elev, azim) in enumerate(view_angles):
            # Create subplot (2 rows, 3 columns)
            ax = fig.add_subplot(2, 3, i+1, projection='3d')
            
            # 1) Side surface
            if len(phi_side) and len(z) and I_side.size:
                # Ensure the azimuthal coordinates close the circle by appending the first point
                if len(phi_side) > 1 and not np.isclose(phi_side[0], phi_side[-1] % (2*np.pi)):
                    phi_side_closed = np.append(phi_side, phi_side[0])
                    # Replicate the intensity data for the last point
                    I_side_closed = np.vstack([I_side, I_side[0:1, :]])
                else:
                    phi_side_closed = phi_side
                    I_side_closed = I_side
                    
                Phi_s, Z_s = np.meshgrid(phi_side_closed, z, indexing='ij')
                X_s = R * np.cos(Phi_s)
                Y_s = R * np.sin(Phi_s)
                ax.plot_surface(
                    X_s, Y_s, Z_s,
                    facecolors=plt.cm.viridis(norm(I_side_closed)),
                    rstride=1, cstride=1, antialiased=False, shade=False
                )

            # 2) Extract just the phi-ring at the outer radius
            I_ring_top = I_top[:, -1]   # shape (n_phi,)
            I_ring_bot = I_bot[:, -1]
            
            # Ensure the azimuthal coordinates close the circle for rings
            if len(phi_cap) > 1 and not np.isclose(phi_cap[0], phi_cap[-1] % (2*np.pi)):
                phi_cap_closed = np.append(phi_cap, phi_cap[0])
                I_ring_top_closed = np.append(I_ring_top, I_ring_top[0])
                I_ring_bot_closed = np.append(I_ring_bot, I_ring_bot[0])
            else:
                phi_cap_closed = phi_cap
                I_ring_top_closed = I_ring_top
                I_ring_bot_closed = I_ring_bot

            # 3) Build a tiny annulus [R-dr, R] so phi-variation shows up
            dr = R * 0.01
            Rs = np.array([R-dr, R])
            Phi_c, Rg = np.meshgrid(phi_cap_closed, Rs, indexing='ij')
            X_c = Rg * np.cos(Phi_c)
            Y_c = Rg * np.sin(Phi_c)

            # 4) Color each quad by the outer-ring intensity
            I_top_grid = np.tile(I_ring_top_closed[:, None], (1, 2))
            I_bot_grid = np.tile(I_ring_bot_closed[:, None], (1, 2))
            face_t = plt.cm.viridis(norm(I_top_grid))
            face_b = plt.cm.viridis(norm(I_bot_grid))

            # Top rim
            Z_t = np.full_like(X_c, +R)
            ax.plot_surface(
                X_c, Y_c, Z_t,
                facecolors=face_t,
                rstride=1, cstride=1, antialiased=False, shade=False
            )

            # Bottom rim
            Z_b = np.full_like(X_c, -R)
            ax.plot_surface(
                X_c, Y_c, Z_b,
                facecolors=face_b,
                rstride=1, cstride=1, antialiased=False, shade=False
            )

            # Set view angle for this subplot
            ax.view_init(elev=elev, azim=azim)
            
            # Labels & aspect
            ax.set_title(f"{view_titles[i]}")
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_box_aspect([1, 1, (z.max()-z.min())/R])
        
        # Add a single colorbar for the entire figure
        cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
        cbar = fig.colorbar(mpl.cm.ScalarMappable(cmap='viridis', norm=norm),
                        cax=cax, label='Normalized Intensity')
        
        # Save the plot
        out = os.path.join(self.results_dir, f"{sanitize_filename(title)}.png")
        try:
            fig.tight_layout(rect=[0, 0.03, 0.9, 0.95])  # Make room for suptitle and colorbar
            print(f"-> Saving {out}")
            fig.savefig(out, dpi=300)
        except Exception as e:
            print(f"Error saving plot: {e}")
        finally:
            plt.close(fig)
    def scatter_3d(self, theta: np.ndarray, phi: np.ndarray,
                   intensity: np.ndarray,
                   title: str = "3d_spherical_lobe",
                   shrink: float = 0.0,
                   bump: float = 0.0):
        """
        3D spherical lobe: a nearly-unit sphere whose radius is
        R = shrink + bump * normalized_intensity, colored by intensity.
        Displays six canonical views with axes and equal aspect.
        """
        import numpy as np
        import os
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize
        from matplotlib import cm
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        # Sanitize title and prepare save path
        title_safe = sanitize_filename(title)
        save_path = os.path.join(self.results_dir, f"{title_safe}.png")

        # Convert inputs
        theta = np.asarray(theta)
        phi   = np.asarray(phi)
        I     = np.asarray(intensity)

        # Validate and mesh
        if I.ndim == 2 and I.shape == (theta.size, phi.size):
            Th, Ph = np.meshgrid(theta, phi, indexing='ij')
            I_norm  = I / np.max(I)
        else:
            raise ValueError(f"scatter_3d: expected intensity shape (len(theta),len(phi)), got {I.shape}")

        # Compute surface radius
        # R_surface = shrink + bump * I_norm
        R_surface = I_norm
        # lim = shrink + bump

        # Spherical→cartesian coords
        X = R_surface * np.sin(Th) * np.cos(Ph)
        Y = R_surface * np.sin(Th) * np.sin(Ph)
        Z = R_surface * np.cos(Th)

        # Colormap setup
        norm = Normalize(vmin=0.0, vmax=1.0)
        cmap = cm.viridis

        # Six canonical views
        views = [(30,45),(30,225),(0,0),(0,180),(90,0),(-90,0)]
        titles = ["Persp1","Persp2","Front","Back","Top","Bottom"]
        I_norm = np.ma.filled(I_norm, fill_value=0.0)
        # Plot
        fig = plt.figure(figsize=(18,12))
        
        #unmask using unmasked function
        
        for i, (el, az) in enumerate(views):
            ax = fig.add_subplot(2,3,i+1, projection='3d')
            surf = ax.plot_surface(
                X, Y, Z,
                facecolors=cmap(norm(I_norm)),
                rcount=theta.size, ccount=phi.size,
                linewidth=0, antialiased=False, shade=False
            )
            ax.view_init(elev=el, azim=az)
            # show axes and labels
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            # ax.set_xlim(-lim, lim)
            # ax.set_ylim(-lim, lim)
            # ax.set_zlim(-lim, lim)
            # equal aspect
            ax.set_box_aspect([1,1,1])

        # Shared colorbar
        cax = fig.add_axes([0.92,0.15,0.02,0.7])
        cb = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax)
        cb.set_label('Normalized Intensity')
        cb.ax.yaxis.set_tick_params(color='white')
        plt.setp(plt.getp(cb.ax.axes, 'yticklabels'))

        plt.tight_layout(rect=[0,0.03,0.9,0.95])
        fig.savefig(save_path, dpi=300)
        plt.close(fig)

  
class PlotPML(BasePlotter):
    """
    PlotPML — visualize 3 orthogonal slices (XY, XZ, YZ) of PML absorption.
    Designed to work with CalcPML3D objects.
    """
    def __init__(self, results_dir: str = None,
                 style: str = 'light', font_size: int = 18):
        super().__init__(results_dir, style, font_size)

    def visualize(self, pml_obj, force_cartesian=False) -> str:
        """
        Render |sx|, |sy|, |sz| on XY, XZ and YZ mid-planes with PML boundaries.
        
        Parameters:
        -----------
        pml_obj: Object with PML attributes
            Must have Nx, Ny, Nz, dx, dy, dz, geometry, and PML parameters
        force_cartesian: bool, optional
            If True, always draw Cartesian PML boundaries even for cylindrical geometry
        """
        # --- Input Validation ---
        required_attrs_base = ['Nx', 'Ny', 'Nz', 'dx', 'dy', 'dz', 'geometry',
                               'NXLO', 'NXHI', 'NYLO', 'NYHI', 'NZLO', 'NZHI']
        # R_phys is only needed for cylindrical geometry XY plot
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

        # --- Coordinates ---
        x = np.linspace(0, (pml_obj.Nx-1)*pml_obj.dx, pml_obj.Nx)
        y = np.linspace(0, (pml_obj.Ny-1)*pml_obj.dy, pml_obj.Ny)
        z = np.linspace(0, (pml_obj.Nz-1)*pml_obj.dz, pml_obj.Nz)

        # --- Central Indices and Coordinates ---
        mid_x_idx = pml_obj.Nx // 2
        mid_y_idx = pml_obj.Ny // 2
        mid_z_idx = pml_obj.Nz // 2
        mid_x = x[mid_x_idx]
        mid_y = y[mid_y_idx]
        mid_z = z[mid_z_idx]
        cx = 0.5 * (x[0] + x[-1])  # Center X coordinate
        cy = 0.5 * (y[0] + y[-1])  # Center Y coordinate

        # --- Compute Magnitudes ---
        sx_abs = np.abs(pml_obj.sx) if hasattr(pml_obj, 'sx') else np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz))
        sy_abs = np.abs(pml_obj.sy) if hasattr(pml_obj, 'sy') else np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz))
        sz_abs = np.abs(pml_obj.sz) if hasattr(pml_obj, 'sz') else np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz))

        # Ensure they are 3D if they were somehow created as 1D (fallback)
        if sx_abs.ndim != 3: sx_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz)) * sx_abs.mean()
        if sy_abs.ndim != 3: sy_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz)) * sy_abs.mean()
        if sz_abs.ndim != 3: sz_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz)) * sz_abs.mean()

        all_abs = np.concatenate([a.ravel() for a in [sx_abs, sy_abs, sz_abs]])
        vmin = all_abs.min()
        vmax = all_abs.max()
        # Adjust vmin/vmax to prevent issues if all values are the same (e.g., 1.0)
        if vmin == vmax:
            if vmax > 0:
                 vmin = vmax * 0.9
                 vmax = vmax * 1.1
            else:
                 vmax = vmin + 1

        # --- Setup Plot ---
        fig, axs = plt.subplots(1, 3, figsize=(18, 6))

        # --- Define Line Style for INNER boundary ---
        inner_boundary_color = 'k'
        inner_boundary_style = '--'
        inner_boundary_width = 1.5
        alpha = 0.9

        # --- Get boundary indices (not coordinates) ---
        # Use the exact number of PML grid cells for drawing boundaries
        x_lo_idx = pml_obj.NXLO
        x_hi_idx = pml_obj.Nx - pml_obj.NXHI - 1
        y_lo_idx = pml_obj.NYLO
        y_hi_idx = pml_obj.Ny - pml_obj.NYHI - 1
        z_lo_idx = pml_obj.NZLO
        z_hi_idx = pml_obj.Nz - pml_obj.NZHI - 1
        
        # Convert to physical coordinates
        x_pml_start = x[x_lo_idx] if x_lo_idx > 0 else None
        x_pml_end = x[x_hi_idx] if x_hi_idx < pml_obj.Nx - 1 else None
        y_pml_start = y[y_lo_idx] if y_lo_idx > 0 else None
        y_pml_end = y[y_hi_idx] if y_hi_idx < pml_obj.Ny - 1 else None
        z_pml_start = z[z_lo_idx] if z_lo_idx > 0 else None
        z_pml_end = z[z_hi_idx] if z_hi_idx < pml_obj.Nz - 1 else None

        # =================== Plot 1: XY at z = mid_z ===================
        plane_xy = sx_abs[:, :, mid_z_idx]
        ax = axs[0]
        im = ax.imshow(plane_xy.T, origin='lower',
                       extent=[x[0], x[-1], y[0], y[-1]],
                       cmap='viridis', vmin=vmin, vmax=vmax, aspect='equal', alpha=alpha)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"XY Plane at z = {mid_z:.2e} m")
        cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax, label="|s|")

        # Draw grid lines for visualization
        # Add grid lines at every 20% of the domain
        x_grid = np.linspace(x[0], x[-1], 6)[1:-1]  # 20%, 40%, 60%, 80%
        y_grid = np.linspace(y[0], y[-1], 6)[1:-1]
        
        for x_val in x_grid:
            ax.axvline(x=x_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)
        for y_val in y_grid:
            ax.axhline(y=y_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)

        # --- Draw XY Boundaries ---
        if is_cylindrical:
            # Draw cylindrical boundary
            if pml_obj.R_phys is not None:
                R_in = pml_obj.R_phys
                circ1 = Circle((cx, cy), R_in,
                               edgecolor=inner_boundary_color, facecolor='none',
                               linestyle=inner_boundary_style, linewidth=inner_boundary_width,
                               alpha=alpha)
                ax.add_patch(circ1)
                
        else:
            # Draw Cartesian boundaries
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
                

        # =================== Plot 2: XZ at y = mid_y ===================
        plane_xz_data = sz_abs
        plane_xz = plane_xz_data[:, mid_y_idx, :]
        ax = axs[1]
        im = ax.imshow(plane_xz.T, origin='lower',
                       extent=[x[0], x[-1], z[0], z[-1]],
                       cmap='viridis', vmin=vmin, vmax=vmax, aspect='auto', alpha=alpha)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("z (m)")
        ax.set_title(f"XZ Plane at y = {mid_y:.2e} m")
        cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax, label="|s|")

        # Add grid lines
        z_grid = np.linspace(z[0], z[-1], 6)[1:-1]
        for x_val in x_grid:
            ax.axvline(x=x_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)
        for z_val in z_grid:
            ax.axhline(y=z_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)

        # --- Draw XZ Boundaries ---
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

        # =================== Plot 3: YZ at x = mid_x ===================
        plane_yz_data = sz_abs
        plane_yz = plane_yz_data[mid_x_idx, :, :]
        ax = axs[2]
        im = ax.imshow(plane_yz.T, origin='lower',
                       extent=[y[0], y[-1], z[0], z[-1]],
                       cmap='viridis', vmin=vmin, vmax=vmax, aspect='auto', alpha=alpha)
        ax.set_xlabel("y (m)")
        ax.set_ylabel("z (m)")
        ax.set_title(f"YZ Plane at x = {mid_x:.2e} m")
        cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax, label="|s|")

        # Add grid lines
        for y_val in y_grid:
            ax.axvline(x=y_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)
        for z_val in z_grid:
            ax.axhline(y=z_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)

        # --- Draw YZ Boundaries ---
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

        # =================== Finalize ===================
        geom_str = pml_obj.geometry.capitalize()
        if force_cartesian and pml_obj.geometry.lower() != 'cartesian':
            filename = f"pml_absorption_{geom_str}_cart.png"
        else:
            filename = f"pml_absorption_{geom_str}.png"
            
        out = os.path.join(self.results_dir, filename)

        try:
            fig.tight_layout()
            fig.savefig(out, dpi=300, bbox_inches='tight')
            print(f"PML absorption plot saved to: {out}")
        except Exception as e:
            print(f"Error saving PML plot: {e}")
            out = None
        finally:
            plt.close(fig)
        return out
    
class DevicePlotter(BasePlotter):
    """
    Plot utility for drawing 3 orthogonal slices of permittivity (ε) on the device grid.
    """
    def __init__(self, results_dir: str = None,
                 style: str = 'light', font_size: int = 18):
        # ensure BasePlotter init is called directly to avoid super resolution issues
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

        fig, axs = plt.subplots(1, 3, figsize=(18, 6))

        # XY plane at z = mid
        slice_xy = np.real(eps[:, :, mid]).T
        vmin, vmax = slice_xy.min(), slice_xy.max()
        im0 = axs[0].imshow(slice_xy,
                            origin='lower',
                            extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]],
                            cmap='viridis', vmin=vmin, vmax=vmax)
        axs[0].set_title(f"ε @ z={zvals[mid]:.2e} m")
        axs[0].set_xlabel("x (m)")
        axs[0].set_ylabel("y (m)")
        cax0 = make_axes_locatable(axs[0]).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im0, cax=cax0, label='Re(ε)')

        # XZ plane at y = mid
        slice_xz = np.real(eps[:, Ny//2, :]).T
        vmin, vmax = slice_xz.min(), slice_xz.max()
        im1 = axs[1].imshow(slice_xz,
                            origin='lower',
                            extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]],
                            cmap='viridis', vmin=vmin, vmax=vmax)
        axs[1].set_title(f"ε @ y={yvals[Ny//2]:.2e} m")
        axs[1].set_xlabel("x (m)")
        axs[1].set_ylabel("z (m)")
        cax1 = make_axes_locatable(axs[1]).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im1, cax=cax1, label='Re(ε)')

        # YZ plane at x = mid
        slice_yz = np.real(eps[Nx//2, :, :]).T
        vmin, vmax = slice_yz.min(), slice_yz.max()
        im2 = axs[2].imshow(slice_yz,
                            origin='lower',
                            extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]],
                            cmap='viridis', vmin=vmin, vmax=vmax)
        axs[2].set_title(f"ε @ x={xvals[Nx//2]:.2e} m")
        axs[2].set_xlabel("y (m)")
        axs[2].set_ylabel("z (m)")
        cax2 = make_axes_locatable(axs[2]).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im2, cax=cax2, label='Re(ε)')

        # fig.suptitle("Permittivity Slices (Real Part)", fontsize=self.font_size)
        plt.tight_layout()
        save_path = os.path.join(self.results_dir, sanitize_filename(title) + ".png")
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
        
   
# def compute_triad_vectors(theta_deg, phi_deg, pol_angle_deg=0.0):
#     """
#     Computes and returns the mutually orthogonal unit vectors (k̂, Ê, Ĥ)
#     for a Transverse Electro-Magnetic (TEM) plane wave.

#     k̂: Propagation direction vector.
#     Ê: Electric field direction vector.
#     Ĥ: Magnetic field direction vector.

#     These vectors satisfy:
#     1. Ê ⊥ k̂  (E-field is transverse)
#     2. Ĥ ⊥ k̂  (H-field is transverse)
#     3. Ê ⊥ Ĥ  (E and H fields are orthogonal)
#     4. ||k̂|| = ||Ê|| = ||Ĥ|| = 1 (Unit vectors)
#     5. (Ê, Ĥ, k̂) form a right-handed system (since Ĥ ~ k̂ × Ê, so k̂, Ê, Ĥ is also right-handed).

#     Parameters:
#       θ (theta_deg): Polar angle from +Z axis (0 to 180 degrees).
#       φ (phi_deg): Azimuthal angle from +X axis in the XY-plane (0 to 360 degrees).
#       α (pol_angle_deg): Polarization angle of the E-field in the transverse plane,
#                          measured from the primary transverse direction p₁.
#     """
#     # Convert angles from degrees to radians
#     θ, ϕ, α = map(np.deg2rad, (theta_deg, phi_deg, pol_angle_deg))

#     # 1. Calculate the propagation direction vector (k̂)
#     # Standard spherical to Cartesian conversion
#     k_hat_x = np.sin(θ) * np.cos(ϕ)
#     k_hat_y = np.sin(θ) * np.sin(ϕ)
#     k_hat_z = np.cos(θ)
#     k_hat = np.array([k_hat_x, k_hat_y, k_hat_z], dtype=float)

#     # Ensure k̂ is a unit vector (it should be by math, but normalize for precision)
#     k_norm = np.linalg.norm(k_hat)
#     if k_norm < 1e-12: # Avoid division by zero if k_hat is unexpectedly zero
#         # This case should ideally not be reached with valid theta, phi.
#         raise ValueError("k_hat magnitude is near zero.")
#     k_hat /= k_norm

#     # 2. Construct an orthonormal basis (p₁, p₂) for the plane transverse to k̂.
#     z_hat = np.array([0.0, 0.0, 1.0])
#     x_hat = np.array([1.0, 0.0, 0.0])

#     # Choose 'ref' = z_hat, unless k̂ is too close to z_hat, then choose 'ref' = x_hat.
#     # This ensures that k̂ × ref is not a zero vector.
#     # abs(dot_product) close to 1 means vectors are nearly collinear.
#     if abs(np.dot(k_hat, z_hat)) < 0.95: # If k̂ is not aligned with z_hat
#         ref = z_hat
#     else: # If k̂ is aligned or nearly aligned with z_hat
#         ref = x_hat

#     # Fallback: if the chosen 'ref' is *still* too collinear with k̂
#     if abs(np.dot(k_hat, ref)) > 0.99: # If ref is nearly collinear with k_hat
#         y_hat = np.array([0.0, 1.0, 0.0])
#         if abs(np.dot(k_hat, y_hat)) < 0.99: # Make sure y_hat itself isn't collinear
#              ref = y_hat
#         else: 
#              ref = np.array([0,1,0]) # Fallback to y_hat (original code's choice)
#              if abs(np.dot(k_hat, ref)) > 0.99: # If k_hat is y_hat, ref = x_hat works
#                  ref = x_hat

#     # p₁ is the first transverse vector, orthogonal to k̂.
#     # p₁ = k̂ × ref (normalized)
#     p1 = np.cross(k_hat, ref)
#     p1_norm = np.linalg.norm(p1)
#     if p1_norm < 1e-12:
#         raise ValueError("p1 magnitude is near zero. k̂ and ref might be collinear despite checks.")
#     p1 /= p1_norm

#     # p₂ is the second transverse vector, orthogonal to both k̂ and p₁.
#     # p₂ = k̂ × p₁ (normalized). (k̂, p₁, p₂) will form a right-handed orthonormal system.
#     p2 = np.cross(k_hat, p1)
#     p2_norm = np.linalg.norm(p2) # Should be 1 if k_hat, p1 are orthonormal. Normalize for safety.
#     if p2_norm < 1e-12:
#          raise ValueError("p2 magnitude is near zero.")
#     p2 /= p2_norm

#     # 3. Calculate the Electric Field direction vector (Ê)
#     E_hat_x = np.cos(α) * p1[0] + np.sin(α) * p2[0]
#     E_hat_y = np.cos(α) * p1[1] + np.sin(α) * p2[1]
#     E_hat_z = np.cos(α) * p1[2] + np.sin(α) * p2[2]
#     E_hat = np.array([E_hat_x, E_hat_y, E_hat_z], dtype=float)
#     H_hat = np.cross(k_hat, E_hat)
#     # H_hat is inherently a unit vector if k_hat and E_hat are orthonormal.
#     # Normalize for numerical precision.
#     H_norm = np.linalg.norm(H_hat)
#     if H_norm < 1e-12: # Should not happen if k_hat, E_hat are non-zero and not collinear
#         raise ValueError("H_hat magnitude is near zero.")
#     H_hat /= H_norm

#     # 5. Sanity checks - Assert the required orthogonality and unit vector properties.
#     atol = 1e-9 # Absolute tolerance for floating point comparisons

#     assert np.allclose(np.linalg.norm(k_hat), 1.0, atol=atol), f"k_hat is not a unit vector: {np.linalg.norm(k_hat)}"
#     assert np.allclose(np.linalg.norm(E_hat), 1.0, atol=atol), f"E_hat is not a unit vector: {np.linalg.norm(E_hat)}"
#     assert np.allclose(np.linalg.norm(H_hat), 1.0, atol=atol), f"H_hat is not a unit vector: {np.linalg.norm(H_hat)}"

#     assert np.allclose(np.dot(k_hat, E_hat), 0.0, atol=atol), f"k_hat is not orthogonal to E_hat. Dot product: {np.dot(k_hat, E_hat)}"
#     assert np.allclose(np.dot(k_hat, H_hat), 0.0, atol=atol), f"k_hat is not orthogonal to H_hat. Dot product: {np.dot(k_hat, H_hat)}"
#     assert np.allclose(np.dot(E_hat, H_hat), 0.0, atol=atol), f"E_hat is not orthogonal to H_hat. Dot product: {np.dot(E_hat, H_hat)}"

#     return k_hat, E_hat, H_hat


# def plot_em_wave_triad(
#         k_hat, E_hat, H_hat,
#         wavelength=1.0, length=2.0, n_points=300,
#         amp_ratio=0.5, phase_offset=0.0,
#         view_elev=20, view_azim=45,
#         title=None,
#         show_orthogonality=True,
#         pol_angle_deg=0.0,
#         theta_deg=0.0,
#         phi_deg=0.0
#     ):
#     """
#     Draw a 3-D TEM wave ensuring strict visualization of orthogonality.
#     Uses a completely different approach to visualize the triad.
#     """
#     PlotStyle.apply('light')

#     # 1) Verify / reconstruct perfect orthogonality
#     tol = 1e-12
#     if not (np.allclose(np.dot(k_hat, E_hat), 0, atol=tol) and
#             np.allclose(np.dot(k_hat, H_hat), 0, atol=tol) and
#             np.allclose(np.dot(E_hat, H_hat), 0, atol=tol)):
#         raise ValueError("Input vectors must be orthogonal")
#     k = k_hat.copy()
#     e = E_hat - np.dot(E_hat, k)*k
#     e /= np.linalg.norm(e)
#     h = np.cross(k, e)
#     h /= np.linalg.norm(h)

#     # 2) Set up figure + 3D axes
#     fig = plt.figure(figsize=(10,8))
#     ax  = fig.add_subplot(111, projection='3d')
#     ax.view_init(elev=view_elev, azim=view_azim)

#     # 3) Parameterize wave
#     s     = np.linspace(0, length, n_points)
#     phase = 2*np.pi*s/wavelength + phase_offset
#     E_amp = amp_ratio*wavelength * np.sin(phase)
#     H_amp = amp_ratio*wavelength * np.sin(phase)/3

#     origins = np.outer(s, k)
#     tips_E  = origins + E_amp[:,None]*e
#     tips_H  = origins + H_amp[:,None]*h

#     # 4) Plot the two field curves
#     ax.plot(*tips_E.T, 'r-', lw=2, label='E')
#     ax.plot(*tips_H.T, 'b-', lw=2, label='H')

#     # 5) Quivers
#     stride = max(1, n_points//15)
#     mask   = (np.abs(E_amp)+np.abs(H_amp))> amp_ratio*wavelength*0.1
#     for i in range(0, n_points, stride):
#         if not mask[i]:
#             continue
#         ax.quiver(*origins[i], *(tips_E[i]-origins[i]),
#                   color='r', lw=1.5, arrow_length_ratio=0.1)
#         ax.quiver(*origins[i], *(tips_H[i]-origins[i]),
#                   color='b', lw=1.5, arrow_length_ratio=0.1)

#     # 6) Propagation arrow + reference dashed lines
#     ax.quiver(0,0,0, *(k*length), color='k', lw=2.5, arrow_length_ratio=0.08)
#     ax.plot([0, e[0]*amp_ratio*wavelength],
#             [0, e[1]*amp_ratio*wavelength],
#             [0, e[2]*amp_ratio*wavelength],
#             'r--', lw=1, label='Ê')
#     ax.plot([0, h[0]*amp_ratio*wavelength],
#             [0, h[1]*amp_ratio*wavelength],
#             [0, h[2]*amp_ratio*wavelength],
#             'b--', lw=1, label='Ĥ')

#     # 7) Incident plane
#     plane_color = '#4285F4'
#     plane_legend = Patch(facecolor=plane_color, alpha=0.3, label='Incident Plane')
#     if show_orthogonality:
#         grid_pts = 15
#         size     = length*0.5
#         u = np.linspace(-size, size, grid_pts)
#         v = np.linspace(-size, size, grid_pts)
#         U, V = np.meshgrid(u, v)
#         Xp = U*e[0] + V*h[0]
#         Yp = U*e[1] + V*h[1]
#         Zp = U*e[2] + V*h[2]
#         ax.plot_surface(Xp, Yp, Zp,
#                         color=plane_color, alpha=0.2,
#                         edgecolor=plane_color, linewidth=0.2)

#     # 8) Compute uniform limits & ticks
#     all_pts = np.vstack([origins, tips_E, tips_H, [[0,0,0]], [k*length]])
#     mins = all_pts.min(axis=0)
#     maxs = all_pts.max(axis=0)
#     center = (mins+maxs)/2
#     span   = (maxs-mins).max()
#     lo = center - span/2
#     hi = center + span/2

#     ax.set_xlim(lo[0], hi[0])
#     ax.set_ylim(lo[1], hi[1])
#     ax.set_zlim(lo[2], hi[2])

#     # 9) identical tick positions on each axis
#     ticks = np.linspace(-span/2, span/2, 7)
#     ax.set_xticks(ticks + center[0])
#     ax.set_yticks(ticks + center[1])
#     ax.set_zticks(ticks + center[2])

#     # 10) Transparent panes + grids on all three faces
#     for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
#         axis.set_pane_color((1,1,1,0))
#     ax.grid(True)

#     # 11) Clean up tick labels & frame
#     ax.set_xticklabels([])
#     ax.set_yticklabels([])
#     ax.set_zticklabels([])
#     ax.tick_params(length=0)
#     ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')

#     # 12) Legend and title
#     handles, labels = ax.get_legend_handles_labels()
#     handles.append(plane_legend)
#     ax.legend(handles=handles, loc='lower right', bbox_to_anchor=(1.25,0.15),
#               framealpha=0.9, fontsize=10)

#     if title is None:
#         θ = np.degrees(np.arccos(np.clip(k[2],-1,1)))
#         φ = np.degrees(np.arctan2(k[1],k[0]))%360
#         title = f"θ{θ:.0f}_φ{φ:.0f}_pol0"
#     ax.set_title(title)

#     # 13) Save with transparent background
#     fig.patch.set_alpha(0.0)
#     ax.patch.set_alpha(0.0)
#     fn = title.replace(' ', '_')
#     fig.savefig(os.path.join("results", fn+'.png'), dpi=400)
#     plt.close(fig)

#     return k, e, h


# def plot_incident_triad(
#     theta_deg, phi_deg, pol_angle_deg=0.0,
#     scale=1.0, title=None, results_dir="results",
#     view_angles=None, arc_resolution=100
# ):
#     """
#     Plot the E–H–k triad for an incident plane wave from multiple
#     camera views, with colored θ, φ, α arcs, a shared legend,
#     and selective tick‐label removal.
    
#     Robustly handles edge cases where vectors might be parallel.
#     """
#     os.makedirs(results_dir, exist_ok=True)
#     PlotStyle.apply('light')
#     if view_angles is None:
#         view_angles = [
#             (20,  30),
#             (20, 150),
#             (80,  45),
#             (0,   0 ),
#         ]
#     n = len(view_angles)

#     # convert to radians
#     θ = np.deg2rad(theta_deg)
#     ϕ = np.deg2rad(phi_deg)
#     α = np.deg2rad(pol_angle_deg)

#     # unit‐vectors
#     z_hat = np.array([0, 0, 1], float)
#     x_hat = np.array([1, 0, 0], float)
#     y_hat = np.array([0, 1, 0], float)

#     # compute k̂
#     k = np.array([
#         np.sin(θ)*np.cos(ϕ),
#         np.sin(θ)*np.sin(ϕ),
#         np.cos(θ)
#     ])
#     k_hat = k / np.linalg.norm(k)

#     # *** IMPROVED: basis for plane of incidence that handles edge cases ***
#     # First, get v_plane as projection of k onto XY-plane
#     v_plane = np.array([k_hat[0], k_hat[1], 0.0])
#     v_plane_norm = np.linalg.norm(v_plane)
    
#     # Handle special cases: if k is along Z-axis, use X-axis as reference
#     if v_plane_norm < 1e-8:
#         v_plane = x_hat.copy()
#     else:
#         v_plane = v_plane / v_plane_norm

#     fig = plt.figure(figsize=(10*n, 10))
#     for i, (elev, azim) in enumerate(view_angles, start=1):
#         ax = fig.add_subplot(1, n, i, projection='3d')
#         ax.view_init(elev=elev, azim=azim)
#         O = np.zeros(3)

#         # Draw plane of incidence as a translucent rectangle
#         plane_radius = scale * 1.2
#         p1 = v_plane * plane_radius
#         p2 = z_hat * plane_radius

#         # ─── IMPROVED TRIAD CALCULATION ───────────────────────
#         # Calculate E and H vectors using more robust methods
        
#         # Get reference vector that is definitely not parallel to k_hat
#         # Choose between z_hat, x_hat, and y_hat based on which one is most orthogonal to k_hat
#         dot_products = [abs(np.dot(k_hat, v)) for v in [z_hat, x_hat, y_hat]]
#         ref_idx = np.argmin(dot_products)
#         ref = [z_hat, x_hat, y_hat][ref_idx]
        
#         # First transverse basis vector - always well-defined now
#         p1_pol = np.cross(k_hat, ref)
#         p1_pol = p1_pol / np.linalg.norm(p1_pol)
        
#         # Second transverse basis vector - perpendicular to both k_hat and p1_pol
#         p2_pol = np.cross(k_hat, p1_pol)
#         p2_pol = p2_pol / np.linalg.norm(p2_pol)
        
#         # Calculate E and H
#         E_hat = np.cos(α) * p1_pol + np.sin(α) * p2_pol
#         H_hat = np.cross(k_hat, E_hat)
#         H_hat = H_hat / np.linalg.norm(H_hat)

#         # Draw the three arrows
#         ax.quiver(*O, *(k_hat*scale), color='k', lw=2, arrow_length_ratio=0.1)
#         ax.quiver(*O, *(E_hat*scale), color='r', lw=2, arrow_length_ratio=0.1)
#         ax.quiver(*O, *(H_hat*scale), color='b', lw=2, arrow_length_ratio=0.1)

#         # Label the tips
#         ax.text(*(k_hat*scale*1.1), 'k', color='k')
#         ax.text(*(E_hat*scale*1.1), 'E', color='r')
#         ax.text(*(H_hat*scale*1.1), 'H', color='b')

#         # ─── IMPROVED θ‐arc CALCULATION ───────────────────────
#         # Properly calculate arc for theta
#         if abs(np.sin(θ)) < 1e-8:
#             # Edge case: θ close to 0 or 180 degrees
#             # Use v_plane as the reference direction for theta arc
#             arc_ref = v_plane
#         else:
#             # Normal case: project k onto xy-plane for theta arc reference
#             arc_ref = np.array([k_hat[0], k_hat[1], 0.0])
#             arc_ref = arc_ref / np.linalg.norm(arc_ref)
            
#         t = np.linspace(0, θ, arc_resolution)
#         arcθ = np.zeros((len(t), 3))
        
#         for j, angle in enumerate(t):
#             # Rotate from z_hat toward k_hat direction
#             arcθ[j] = np.cos(angle) * z_hat + np.sin(angle) * arc_ref
        
#         arcθ *= scale  # Scale to proper radius
        
#         # Draw theta arc
#         ax.plot(arcθ[:,0], arcθ[:,1], arcθ[:,2], color='orange', linestyle='--', lw=2.5)
        
#         # Position the theta label
#         if len(t) >= 2:
#             midθ = arcθ[arc_resolution//2]
#             ax.text(*midθ*1.05, r'$\theta$', color='orange')

#         # ─── φ‐arc (unchanged) ──────────────────────────────
#         phi_radius = np.linalg.norm([k_hat[0], k_hat[1]]) * scale
#         if phi_radius > 1e-8:  # Only draw if we're not along z-axis
#             t2 = np.linspace(0, ϕ, arc_resolution)
#             arcφ = np.vstack([
#                 np.cos(t2)*phi_radius,
#                 np.sin(t2)*phi_radius,
#                 np.zeros_like(t2)
#             ]).T
#             ax.plot(arcφ[:,0], arcφ[:,1], arcφ[:,2], color='yellow', linestyle='--', lw=2.5)
#             if len(t2) >= 2:
#                 midφ = arcφ[arc_resolution//2]
#                 ax.text(*midφ*1.05, r'$\phi$', color='yellow')

#         # ─── α‐arc (polarization angle) ───────────────────────
#         t3 = np.linspace(0, α, arc_resolution)
#         # Create polarization angle arc in the plane perpendicular to k
#         arcα = (np.outer(np.cos(t3), p1_pol) + np.outer(np.sin(t3), p2_pol)) * scale
#         # Offset it slightly along k to make it visible
#         arcα += np.outer(np.ones_like(t3), k_hat*0.15*scale)
#         ax.plot(arcα[:,0], arcα[:,1], arcα[:,2], color='purple', linestyle='--', lw=2.5)
#         if len(t3) >= 2:
#             midα = arcα[arc_resolution//2]
#             ax.text(*midα*1.05, r'$\alpha$', color='purple')

#         # ─── axes limits & labels ───────────────────────
#         m = scale*1.3
#         ax.set_xlim(-m, m); ax.set_ylim(-m, m); ax.set_zlim(-m, m)
#         ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')

#         # ─── remove tick‐labels on specific views ───
#         if i == 2:  # second subplot: drop Z ticks
#             ax.set_zticks([])
#         if i == 3:  # third subplot: drop X ticks
#             ax.set_xticks([])

#     # ─── shared legend ─────────────────────────────
#     legend_handles = [
#         Line2D([0],[0], color='r', lw=2, label='E'),
#         Line2D([0],[0], color='b', lw=2, label='H'),
#         Line2D([0],[0], color='k', lw=2, label='k'),
#         Line2D([0],[0], color='orange', lw=1.5, linestyle='--', label=r'$\theta$'),
#         Line2D([0],[0], color='yellow', lw=1.5, linestyle='--', label=r'$\phi$'),
#         Line2D([0],[0], color='purple', lw=1.5, linestyle='--', label=r'$\alpha$'),
#     ]
#     fig.legend(
#         handles=legend_handles,
#         loc='lower right',
#         ncol=6,
#         frameon=False
#     )

#     plt.tight_layout(pad=0.5, rect=[0, 0.03, 1, 0.95])
#     fn = (title.replace('°','deg').replace(':','').replace(' ','_')
#           if title else f"θ{theta_deg}_φ{phi_deg}_pol{pol_angle_deg}")
#     outpath = os.path.join(results_dir, f"triad_{fn}_multi.png")
#     fig.savefig(outpath, dpi=300)
#     plt.close(fig)
    
#     # Also plot the EM wave visualization
#     # First compute the vectors using robust methods
#     k_hat_EM, E_hat_EM, H_hat_EM = compute_triad_vectors(theta_deg, phi_deg, pol_angle_deg)
#     plot_em_wave_triad(k_hat_EM, E_hat_EM, H_hat_EM, title=title, show_orthogonality=True,
#                        pol_angle_deg=pol_angle_deg, theta_deg=theta_deg, phi_deg=phi_deg)
    
#     # Return the computed vectors for potential use elsewhere
#     return k_hat, E_hat, H_hat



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
    
    Parameters:
    -----------
    Ex, Ey, Ez : 3D complex arrays
        The three components of the electric field
    xvals, yvals, zvals : 1D arrays
        Spatial coordinates
    pml_x_lo, pml_x_hi, etc. : int
        PML boundary indices
    cmap : str
        Colormap name
    title : str
        Plot title
    x_slice, y_slice, z_slice : float or None
        Specific slice positions (if None, closest to 0 is used)
    pml_geometry : str
        'cartesian', 'cylindrical', or 'spherical'
    BC : tuple
        Boundary conditions (0 for PML, 1 for other)
    alpha : float
        Transparency level
    font_size : int
        Font size for text
    save_path : str or None
        Path to save the figure (if None, uses self.results_dir)
    same_scale : bool
        Whether to use the same color scale for all slices
    plot_type : str
        'intensity', 'magnitude', 'real', 'vector', or 'components'
    """
    
    Nx, Ny, Nz = Ex.shape
    
    # Default slices near 0
    def find_slice_index(vals, target=None):
        if target is None:
            return np.argmin(np.abs(vals))
        return np.argmin(np.abs(vals - target))
    
    ix0 = find_slice_index(xvals, x_slice)
    iy0 = find_slice_index(yvals, y_slice)
    iz0 = find_slice_index(zvals, z_slice)
    
    # Prepare field data based on plot_type
    if plot_type == 'intensity':
        # |E|² intensity
        field_data = np.abs(Ex)**2 + np.abs(Ey)**2 + np.abs(Ez)**2
        plot_title = "Field Intensity |E|²"
        
    elif plot_type == 'magnitude':
        # |E| magnitude
        field_data = np.sqrt(np.abs(Ex)**2 + np.abs(Ey)**2 + np.abs(Ez)**2)
        plot_title = "Field Magnitude |E|"
        
    elif plot_type == 'real':
        # Just the real part of one component (similar to original function)
        field_data = np.real(Ex)
        plot_title = "Real(Ex) Component"
        
    elif plot_type == 'components':
        # We'll handle this special case separately below
        plot_title = "Field Components"
        
    elif plot_type == 'vector':
        # We'll handle this special case separately below
        plot_title = "Vector Field"
    else:
        # Default to intensity
        field_data = np.abs(Ex)**2 + np.abs(Ey)**2 + np.abs(Ez)**2
        plot_title = "Field Intensity |E|²"
    
    # If not using 'components' or 'vector', extract slices as before but with the chosen field representation
    if plot_type not in ['components', 'vector']:
        # Extract slices
        slice_xy = field_data[:, :, iz0].T  # shape = (Ny, Nx)
        slice_xz = field_data[:, iy0, :].T  # shape = (Nz, Nx)
        slice_yz = field_data[ix0, :, :].T  # shape = (Nz, Ny)
        
        # Compute overall min/max if using same scale
        if same_scale:
            vmin = min(np.min(slice_xy), np.min(slice_xz), np.min(slice_yz))
            vmax = max(np.max(slice_xy), np.max(slice_xz), np.max(slice_yz))
        
        # Create figure for 3 slices
        fig, axs = plt.subplots(1, 3, figsize=(18, 6))
        
        # Helper function to compute value range ignoring PML
        def compute_slice_vlims_2d(slice_data, x_lo, x_hi, y_lo, y_hi):
            # Extract the non-PML region
            non_pml_data = slice_data[y_lo:-(y_hi+1) if y_hi > 0 else None, 
                                     x_lo:-(x_hi+1) if x_hi > 0 else None]
            return np.min(non_pml_data), np.max(non_pml_data)
            
        # 1) XY slice
        ax_xy = axs[0]
        if not same_scale:
            vmin_xy, vmax_xy = compute_slice_vlims_2d(slice_xy,
                                                     pml_x_lo, pml_x_hi,
                                                     pml_y_lo, pml_y_hi)
        else:
            vmin_xy, vmax_xy = vmin, vmax
            
        im0 = ax_xy.imshow(slice_xy, origin='lower', cmap=cmap,
                         vmin=vmin_xy, vmax=vmax_xy, alpha=alpha,
                         extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]])
        ax_xy.set_title(f"{plot_title}\nZ = {zvals[iz0]:.2e}", fontsize=font_size)
        ax_xy.set_xlabel("x (m)", fontsize=font_size)
        ax_xy.set_ylabel("y (m)", fontsize=font_size)
        divider0 = make_axes_locatable(ax_xy)
        cax0 = divider0.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im0, cax=cax0)
        
        # Draw PML boundaries in XY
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
            circ = Circle((center_x, center_y), r_boundary,
                        edgecolor='k', facecolor='none', linestyle='--', linewidth=2, alpha=alpha)
            ax_xy.add_patch(circ)
            
        # 2) XZ slice
        if not same_scale:
            vmin_xz, vmax_xz = compute_slice_vlims_2d(slice_xz,
                                                     pml_x_lo, pml_x_hi,
                                                     pml_z_lo, pml_z_hi)
        else:
            vmin_xz, vmax_xz = vmin, vmax
            
        ax_xz = axs[1]
        im1 = ax_xz.imshow(slice_xz, origin='lower', cmap=cmap,
                         vmin=vmin_xz, vmax=vmax_xz, alpha=alpha,
                         extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]])
        ax_xz.set_title(f"Y = {yvals[iy0]:.2e}", fontsize=font_size)
        ax_xz.set_xlabel("x (m)", fontsize=font_size)
        ax_xz.set_ylabel("z (m)", fontsize=font_size)
        divider1 = make_axes_locatable(ax_xz)
        cax1 = divider1.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im1, cax=cax1)
        
        # Draw PML boundaries in XZ
        if BC[0] == 0:
            ax_xz.axvline(xvals[pml_x_lo], color='k', linestyle='--', alpha=alpha)
            ax_xz.axvline(xvals[-(pml_x_hi+1)], color='k', linestyle='--', alpha=alpha)
        if BC[2] == 0:
            ax_xz.axhline(zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
            ax_xz.axhline(zvals[-(pml_z_hi+1)], color='k', linestyle='--', alpha=alpha)
            
        # 3) YZ slice
        if not same_scale:
            vmin_yz, vmax_yz = compute_slice_vlims_2d(slice_yz,
                                                     pml_y_lo, pml_y_hi,
                                                     pml_z_lo, pml_z_hi)
        else:
            vmin_yz, vmax_yz = vmin, vmax
            
        ax_yz = axs[2]
        im2 = ax_yz.imshow(slice_yz, origin='lower', cmap=cmap,
                         vmin=vmin_yz, vmax=vmax_yz, alpha=alpha,
                         extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]])
        ax_yz.set_title(f"X = {xvals[ix0]:.2e}", fontsize=font_size)
        ax_yz.set_xlabel("y (m)", fontsize=font_size)
        ax_yz.set_ylabel("z (m)", fontsize=font_size)
        divider2 = make_axes_locatable(ax_yz)
        cax2 = divider2.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im2, cax=cax2)
        
        # Draw PML boundaries in YZ
        if BC[1] == 0:
            ax_yz.axvline(yvals[pml_y_lo], color='k', linestyle='--', alpha=alpha)
            ax_yz.axvline(yvals[-(pml_y_hi+1)], color='k', linestyle='--', alpha=alpha)
        if BC[2] == 0:
            ax_yz.axhline(zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
            ax_yz.axhline(zvals[-(pml_z_hi+1)], color='k', linestyle='--', alpha=alpha)
    
    # Special case: Plot all components
    elif plot_type == 'components':
        field_components = [Ex, Ey, Ez]
        component_names = ['Ex', 'Ey', 'Ez']
        
        # Create a 3x3 figure (3 rows for components, 3 columns for slices)
        fig, axs = plt.subplots(3, 3, figsize=(18, 15))
        
        for comp_idx, (field, name) in enumerate(zip(field_components, component_names)):
            # Extract slices for this component
            comp_slice_xy = np.abs(field[:, :, iz0]).T  # Magnitude
            comp_slice_xz = np.abs(field[:, iy0, :]).T
            comp_slice_yz = np.abs(field[ix0, :, :]).T
            
            # Row of plots for this component
            row_axs = axs[comp_idx]
            
            # XY slice for this component
            row_axs[0].imshow(comp_slice_xy, origin='lower', cmap=cmap,
                             extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]])
            row_axs[0].set_title(f"{name} at Z = {zvals[iz0]:.2e}")
            row_axs[0].set_xlabel("x (m)")
            row_axs[0].set_ylabel("y (m)")
            
            # XZ slice for this component
            row_axs[1].imshow(comp_slice_xz, origin='lower', cmap=cmap,
                             extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]])
            row_axs[1].set_title(f"{name} at Y = {yvals[iy0]:.2e}")
            row_axs[1].set_xlabel("x (m)")
            row_axs[1].set_ylabel("z (m)")
            
            # YZ slice for this component
            row_axs[2].imshow(comp_slice_yz, origin='lower', cmap=cmap,
                             extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]])
            row_axs[2].set_title(f"{name} at X = {xvals[ix0]:.2e}")
            row_axs[2].set_xlabel("y (m)")
            row_axs[2].set_ylabel("z (m)")
            
            # Add PML boundaries to each plot in this row
            for ax in row_axs:
                # Add appropriate boundaries based on which slice
                if ax == row_axs[0]:  # XY slice
                    if BC[0] == 0:
                        ax.axvline(xvals[pml_x_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axvline(xvals[-(pml_x_hi+1)], color='k', linestyle='--', alpha=alpha)
                    if BC[1] == 0:
                        ax.axhline(yvals[pml_y_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axhline(yvals[-(pml_y_hi+1)], color='k', linestyle='--', alpha=alpha)
                elif ax == row_axs[1]:  # XZ slice
                    if BC[0] == 0:
                        ax.axvline(xvals[pml_x_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axvline(xvals[-(pml_x_hi+1)], color='k', linestyle='--', alpha=alpha)
                    if BC[2] == 0:
                        ax.axhline(zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axhline(zvals[-(pml_z_hi+1)], color='k', linestyle='--', alpha=alpha)
                elif ax == row_axs[2]:  # YZ slice
                    if BC[1] == 0:
                        ax.axvline(yvals[pml_y_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axvline(yvals[-(pml_y_hi+1)], color='k', linestyle='--', alpha=alpha)
                    if BC[2] == 0:
                        ax.axhline(zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axhline(zvals[-(pml_z_hi+1)], color='k', linestyle='--', alpha=alpha)
    
    # Special case: Vector field plots
    elif plot_type == 'vector':
        # Create a 1x3 figure for the three slice planes
        fig, axs = plt.subplots(1, 3, figsize=(18, 6))
        
        # For vector plot, we need to subsample to avoid overcrowding
        # Skip every N points for vector display
        skip = max(1, min(Nx, Ny, Nz) // 20)
        
        # XY slice (vectors will have x,y components)
        Ex_xy = Ex[:, :, iz0]
        Ey_xy = Ey[:, :, iz0]
        
        # Create coordinate meshgrids for quiver plot
        X, Y = np.meshgrid(xvals, yvals, indexing='ij')
        
        # Calculate field magnitude for color mapping
        E_mag_xy = np.sqrt(np.abs(Ex_xy)**2 + np.abs(Ey_xy)**2)
        
        # Normalize for directional quiver plot
        with np.errstate(divide='ignore', invalid='ignore'):
            Ex_norm = np.real(Ex_xy) / E_mag_xy
            Ey_norm = np.real(Ey_xy) / E_mag_xy
            
            # Replace NaNs with 0
            Ex_norm = np.nan_to_num(Ex_norm)
            Ey_norm = np.nan_to_num(Ey_norm)
        
        # Plot background intensity
        im0 = axs[0].imshow(E_mag_xy.T, origin='lower', cmap='viridis', 
                          extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]])
        
        # Add vector overlay
        axs[0].quiver(X[::skip, ::skip], Y[::skip, ::skip].T, 
                     Ex_norm[::skip, ::skip].T, Ey_norm[::skip, ::skip].T,
                     scale=20, color='w', alpha=0.7)
        
        axs[0].set_title(f"XY Plane at Z = {zvals[iz0]:.2e}")
        axs[0].set_xlabel("x (m)")
        axs[0].set_ylabel("y (m)")
        
        # Add colorbar
        divider0 = make_axes_locatable(axs[0])
        cax0 = divider0.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im0, cax=cax0, label="Field Magnitude")
        
        # XZ slice (vectors will have x,z components)
        Ex_xz = Ex[:, iy0, :]
        Ez_xz = Ez[:, iy0, :]
        
        # Create coordinate meshgrids
        X, Z = np.meshgrid(xvals, zvals, indexing='ij')
        
        # Calculate field magnitude
        E_mag_xz = np.sqrt(np.abs(Ex_xz)**2 + np.abs(Ez_xz)**2)
        
        # Normalize for directional quiver plot
        with np.errstate(divide='ignore', invalid='ignore'):
            Ex_norm = np.real(Ex_xz) / E_mag_xz
            Ez_norm = np.real(Ez_xz) / E_mag_xz
            
            # Replace NaNs with 0
            Ex_norm = np.nan_to_num(Ex_norm)
            Ez_norm = np.nan_to_num(Ez_norm)
        
        # Plot background intensity
        im1 = axs[1].imshow(E_mag_xz.T, origin='lower', cmap='viridis', 
                          extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]])
        
        # Add vector overlay
        axs[1].quiver(X[::skip, ::skip], Z[::skip, ::skip].T, 
                     Ex_norm[::skip, ::skip].T, Ez_norm[::skip, ::skip].T,
                     scale=20, color='w', alpha=0.7)
        
        axs[1].set_title(f"XZ Plane at Y = {yvals[iy0]:.2e}")
        axs[1].set_xlabel("x (m)")
        axs[1].set_ylabel("z (m)")
        
        # Add colorbar
        divider1 = make_axes_locatable(axs[1])
        cax1 = divider1.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im1, cax=cax1, label="Field Magnitude")
        
        # YZ slice (vectors will have y,z components)
        Ey_yz = Ey[ix0, :, :]
        Ez_yz = Ez[ix0, :, :]
        
        # Create coordinate meshgrids
        Y, Z = np.meshgrid(yvals, zvals, indexing='ij')
        
        # Calculate field magnitude
        E_mag_yz = np.sqrt(np.abs(Ey_yz)**2 + np.abs(Ez_yz)**2)
        
        # Normalize for directional quiver plot
        with np.errstate(divide='ignore', invalid='ignore'):
            Ey_norm = np.real(Ey_yz) / E_mag_yz
            Ez_norm = np.real(Ez_yz) / E_mag_yz
            
            # Replace NaNs with 0
            Ey_norm = np.nan_to_num(Ey_norm)
            Ez_norm = np.nan_to_num(Ez_norm)
        
        # Plot background intensity
        im2 = axs[2].imshow(E_mag_yz.T, origin='lower', cmap='viridis', 
                          extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]])
        
        # Add vector overlay
        axs[2].quiver(Y[::skip, ::skip], Z[::skip, ::skip].T, 
                     Ey_norm[::skip, ::skip].T, Ez_norm[::skip, ::skip].T,
                     scale=20, color='w', alpha=0.7)
        
        axs[2].set_title(f"YZ Plane at X = {xvals[ix0]:.2e}")
        axs[2].set_xlabel("y (m)")
        axs[2].set_ylabel("z (m)")
        
        # Add colorbar
        divider2 = make_axes_locatable(axs[2])
        cax2 = divider2.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im2, cax=cax2, label="Field Magnitude")
    
    # Set overall title and adjust layout
    # fig.suptitle(f"{title}", fontsize=font_size+2)
    plt.tight_layout()
    
    # Save the figure
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        # Use default path based on title
        results_dir = os.getcwd()
        if hasattr(plt, 'results_dir'):
            results_dir = plt.results_dir
        elif 'results_dir' in globals():
            results_dir = globals()['results_dir']
        
        save_path = os.path.join(results_dir, f"{title.replace(' ', '_')}_{plot_type}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig, axs

def create_standardized_views(ax, elev, azim, hide_ticks=True):
    """
    Set up standardized views for 3D axes with proper tick label handling.
    
    Parameters:
    -----------
    ax : matplotlib.axes.Axes
        The 3D axis to configure
    elev, azim : float
        Elevation and azimuth angles for the view
    hide_ticks : bool
        Whether to hide tick labels on axes pointing into/out of the screen
    """
    # Set the view angle
    ax.view_init(elev=elev, azim=azim)
    
    # Set labels
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    # Hide tick labels based on viewing angle
    if hide_ticks:
        # For front view (looking along y-axis), hide y-ticks
        if abs(azim % 360) < 10 or abs(azim % 360 - 180) < 10:
            ax.set_yticklabels([])
        
        # For side view (looking along x-axis), hide x-ticks
        if abs(azim % 360 - 90) < 10 or abs(azim % 360 - 270) < 10:
            ax.set_xticklabels([])
            
        # For top/bottom view, hide z-ticks
        if abs(elev % 360 - 90) < 10 or abs(elev % 360 - 270) < 10:
            ax.set_zticklabels([])
def plot_combined_pml_epsilon(pml_obj, epsilon, xvals, yvals, zvals, results_dir=None, title="combined_pml_epsilon"):
    """
    Creates a combined visualization of PML and epsilon on three orthogonal slices.
    Uses different colormaps to distinguish between PML regions (viridis) and 
    permittivity values in the computational domain (plasma).
    
    Parameters:
    -----------
    pml_obj : PML object
        Contains the PML absorption values and boundary definitions
    epsilon : 3D array
        The permittivity data
    xvals, yvals, zvals : 1D arrays
        Spatial coordinates
    results_dir : str or None
        Directory to save results
    title : str
        Title for the plot
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    from matplotlib.patches import Circle
    import os
    
    # Ensure results directory exists
    if results_dir is None:
        results_dir = os.getcwd()
    os.makedirs(results_dir, exist_ok=True)
    
    # Extract PML data
    if hasattr(pml_obj, 'sx'):
        sx_abs = np.abs(pml_obj.sx)
    else:
        sx_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz))
    
    if hasattr(pml_obj, 'sy'):
        sy_abs = np.abs(pml_obj.sy)
    else:
        sy_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz))
        
    if hasattr(pml_obj, 'sz'):
        sz_abs = np.abs(pml_obj.sz)
    else:
        sz_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz))
    
    # Ensure 3D shape
    if sx_abs.ndim != 3: sx_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz)) * sx_abs.mean()
    if sy_abs.ndim != 3: sy_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz)) * sy_abs.mean()
    if sz_abs.ndim != 3: sz_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz)) * sz_abs.mean()
    
    # Create combined PML data (max of the components)
    pml_data = np.maximum.reduce([sx_abs, sy_abs, sz_abs])
    
    # Extract epsilon data (real part)
    eps_data = np.real(epsilon)
    
    # Get PML boundary indices
    x_lo_idx = pml_obj.NXLO
    x_hi_idx = pml_obj.Nx - pml_obj.NXHI - 1
    y_lo_idx = pml_obj.NYLO
    y_hi_idx = pml_obj.Ny - pml_obj.NYHI - 1
    z_lo_idx = pml_obj.NZLO
    z_hi_idx = pml_obj.Nz - pml_obj.NZHI - 1
    
    # PML threshold - values above this are considered PML regions
    pml_threshold = 1.05  # Slightly above 1 to account for numerical precision
    
    # Create PML masks for each slice
    def create_pml_mask(slice_data):
        return slice_data > pml_threshold
    
    # Get middle slice indices
    mid_x_idx = pml_obj.Nx // 2
    mid_y_idx = pml_obj.Ny // 2
    mid_z_idx = pml_obj.Nz // 2
    
    # Extract slices
    # PML data
    pml_xy = pml_data[:, :, mid_z_idx].T
    pml_xz = pml_data[:, mid_y_idx, :].T
    pml_yz = pml_data[mid_x_idx, :, :].T
    
    # Epsilon data
    eps_xy = eps_data[:, :, mid_z_idx].T
    eps_xz = eps_data[:, mid_y_idx, :].T
    eps_yz = eps_data[mid_x_idx, :, :].T
    
    # Create masks
    mask_xy = create_pml_mask(pml_xy)
    mask_xz = create_pml_mask(pml_xz)
    mask_yz = create_pml_mask(pml_yz)
    
    # Setup figure
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    
    # pml_cmap = plt.cm.magma
    # eps_cmap = plt.cm.plasma

    pml_cmap = plt.cm.plasma
    eps_cmap = plt.cm.cividis
    
    # Find global min/max for epsilon (for consistent colorbar)
    eps_min = min(np.min(eps_xy), np.min(eps_xz), np.min(eps_yz))
    eps_max = max(np.max(eps_xy), np.max(eps_xz), np.max(eps_yz))
    
    # Find global min/max for PML
    pml_all = np.concatenate([pml_xy.flatten(), pml_xz.flatten(), pml_yz.flatten()])
    pml_min = np.min(pml_all)
    pml_max = np.max(pml_all)
    
    # Adjust ranges to prevent issues if all values are the same
    # if eps_min == eps_max:
    #     eps_min = eps_max * 0.9
    #     eps_max = eps_max * 1.1
    # if pml_min == pml_max:
    #     if pml_max > 0:
    #         pml_min = pml_max * 0.9
    #         pml_max = pml_max * 1.1
    #     else:
    #         pml_max = pml_min + 1
    
    # Normalize the data
    # eps_norm = Normalize(vmin=eps_min, vmax=eps_max)
    eps_norm = Normalize(vmin=1, vmax=eps_max)
    pml_norm = Normalize(vmin=pml_min, vmax=pml_max)
    
    # Process each orthogonal slice
    for i, (ax, pml_slice, eps_slice, mask, x_extent, y_extent, x_label, y_label, title_prefix) in enumerate([
        (axs[0], pml_xy, eps_xy, mask_xy, 
         [xvals[0], xvals[-1]], [yvals[0], yvals[-1]], 
         "x (m)", "y (m)", f"XY Plane at z = {zvals[mid_z_idx]:.2e}"),
        (axs[1], pml_xz, eps_xz, mask_xz, 
         [xvals[0], xvals[-1]], [zvals[0], zvals[-1]], 
         "x (m)", "z (m)", f"XZ Plane at y = {yvals[mid_y_idx]:.2e}"),
        (axs[2], pml_yz, eps_yz, mask_yz, 
         [yvals[0], yvals[-1]], [zvals[0], zvals[-1]], 
         "y (m)", "z (m)", f"YZ Plane at x = {xvals[mid_x_idx]:.2e}")
    ]):
        # Create a blank RGBA array
        h, w = eps_slice.shape
        rgb_slice = np.zeros((h, w, 4))
        
        # Fill non-PML regions with epsilon data
        non_pml_mask = ~mask
        rgb_slice[non_pml_mask] = eps_cmap(eps_norm(eps_slice[non_pml_mask]))
        
        # Fill PML regions with PML data
        rgb_slice[mask] = pml_cmap(pml_norm(pml_slice[mask]))
        
        # Plot the combined image
        ax.imshow(rgb_slice, origin='lower', extent=x_extent + y_extent)
        ax.set_title(title_prefix)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        
        # Draw PML boundaries based on geometry
        is_cylindrical = pml_obj.geometry.lower() == 'cylindrical'
        is_spherical = pml_obj.geometry.lower() == 'spherical'
        
        if i == 0 and (is_cylindrical or is_spherical):  # XY slice with circular boundary
            if hasattr(pml_obj, 'R_phys'):
                R_in = pml_obj.R_phys
                center_x = (xvals[0] + xvals[-1]) / 2.0
                center_y = (yvals[0] + yvals[-1]) / 2.0
                circ = Circle((center_x, center_y), R_in,
                              edgecolor='white', facecolor='none',
                              linestyle='--', linewidth=1.5)
                ax.add_patch(circ)
        else:  # Cartesian boundaries
            # Draw boundaries based on slice orientation
            if i == 0:  # XY slice
                if x_lo_idx > 0:
                    ax.axvline(x=xvals[x_lo_idx], color='white', linestyle='--', linewidth=1.5)
                if x_hi_idx < pml_obj.Nx - 1:
                    ax.axvline(x=xvals[x_hi_idx], color='white', linestyle='--', linewidth=1.5)
                if y_lo_idx > 0:
                    ax.axhline(y=yvals[y_lo_idx], color='white', linestyle='--', linewidth=1.5)
                if y_hi_idx < pml_obj.Ny - 1:
                    ax.axhline(y=yvals[y_hi_idx], color='white', linestyle='--', linewidth=1.5)
            elif i == 1:  # XZ slice
                if x_lo_idx > 0:
                    ax.axvline(x=xvals[x_lo_idx], color='white', linestyle='--', linewidth=1.5)
                if x_hi_idx < pml_obj.Nx - 1:
                    ax.axvline(x=xvals[x_hi_idx], color='white', linestyle='--', linewidth=1.5)
                if z_lo_idx > 0:
                    ax.axhline(y=zvals[z_lo_idx], color='white', linestyle='--', linewidth=1.5)
                if z_hi_idx < pml_obj.Nz - 1:
                    ax.axhline(y=zvals[z_hi_idx], color='white', linestyle='--', linewidth=1.5)
            else:  # YZ slice
                if y_lo_idx > 0:
                    ax.axvline(x=yvals[y_lo_idx], color='white', linestyle='--', linewidth=1.5)
                if y_hi_idx < pml_obj.Ny - 1:
                    ax.axvline(x=yvals[y_hi_idx], color='white', linestyle='--', linewidth=1.5)
                if z_lo_idx > 0:
                    ax.axhline(y=zvals[z_lo_idx], color='white', linestyle='--', linewidth=1.5)
                if z_hi_idx < pml_obj.Nz - 1:
                    ax.axhline(y=zvals[z_hi_idx], color='white', linestyle='--', linewidth=1.5)
    
    # Add colorbars
    # Create separate axes for the colorbars at the right edge of the figure
    cbar_ax1 = fig.add_axes([0.92, 0.55, 0.02, 0.35])  # [left, bottom, width, height]
    cbar_ax2 = fig.add_axes([0.92, 0.1, 0.02, 0.35])
    
    # Add colorbar for epsilon (plasma colormap)
    cbar1 = plt.colorbar(plt.cm.ScalarMappable(norm=eps_norm, cmap=eps_cmap), cax=cbar_ax1)
    cbar1.set_label('Permittivity (ε)')
    
    # Add colorbar for PML (viridis colormap)
    cbar2 = plt.colorbar(plt.cm.ScalarMappable(norm=pml_norm, cmap=pml_cmap), cax=cbar_ax2)
    cbar2.set_label('PML Absorption (|s|)')
    
    plt.tight_layout(rect=[0, 0, 0.9, 1])  # Adjust layout to make room for colorbars
    # Save figure
    filename = os.path.join(results_dir, f"{title}.png")
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Combined plot saved to: {filename}")
    return filename

def handle_masked_data(data, fill_value=None):
    """
    Properly handle masked arrays with appropriate fill values.
    
    Parameters:
    -----------
    data : ndarray or MaskedArray
        Input array to process
    fill_value : scalar or None
        Value to use for filling masked values. If None, uses NaN for float data
        and 0 for other types
        
    Returns:
    --------
    ndarray
        Array with masked values filled appropriately
    """
    if not isinstance(data, np.ma.MaskedArray):
        return data
        
    if fill_value is not None:
        return np.ma.filled(data, fill_value)
        
    # Choose appropriate fill value based on data type
    if np.issubdtype(data.dtype, np.floating):
        return np.ma.filled(data, np.nan)
    elif np.issubdtype(data.dtype, np.integer):
        return np.ma.filled(data, 0)
    elif np.issubdtype(data.dtype, np.complexfloating):
        return np.ma.filled(data, complex(np.nan, np.nan))
    else:
        return np.ma.filled(data, 0)


def visualize_all(
    # Total field components
    Ex_total, Ey_total, Ez_total,
    # Scattered field components
    Ex_sc, Ey_sc, Ez_sc,
    Hx_sc, Hy_sc, Hz_sc,
    # Grids & PML
    GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS,
    GLOBAL_NPML,
    # Simulation settings
    sim, meas, opts,
    results_dir,
    theta_i_rad, phi_i_rad,
    permutation_str,
    GLOBAL_BC,
    # Far‑field data
    spherical_data=None,
    cylindrical_data=None,
    caps_data=None
):
    """Visualizes total & scattered fields, plus far‑field plots with standardized views."""
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    import os
    import gc  # For garbage collection
    from mpl_toolkits.mplot3d import Axes3D

    # ——— strip any MaskedArray → ndarray(np.nan) ———
    def _unmask(a):
        return handle_masked_data(a)

    # Process field components
    Ex_total, Ey_total, Ez_total = map(_unmask, (Ex_total, Ey_total, Ez_total))
    Ex_sc,   Ey_sc,   Ez_sc   = map(_unmask, (Ex_sc,   Ey_sc,   Ez_sc))
    Hx_sc,   Hy_sc,   Hz_sc   = map(_unmask, (Hx_sc,   Hy_sc,   Hz_sc))
    GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS = map(_unmask,
        (GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS)
    )

    # Process far-field data
    if spherical_data is not None:
        th, ph, I = spherical_data
        spherical_data = (_unmask(th), _unmask(ph), _unmask(I))
    if cylindrical_data is not None:
        zc, pc, Ic = cylindrical_data
        cylindrical_data = (_unmask(zc), _unmask(pc), _unmask(Ic))
    if caps_data is not None:
        caps_data = tuple(_unmask(x) for x in caps_data)

    os.makedirs(results_dir, exist_ok=True)
    plot2d = Plot2D(results_dir=results_dir)
    plot3d = Plot3D(results_dir=results_dir)

    # Standard view angles for all 3D plots
    standard_views = [
        (30, 45),    # Perspective 1
        (30, 225),   # Perspective 2 (opposite side)
        (0, 0),      # Front view
        (0, 180),    # Back view
        (90, 0),     # Top view
        (-90, 0)     # Bottom view
    ]
    view_titles = ["Persp1", "Persp2", "Front", "Back", "Top", "Bottom"]

    # ——— Plot **total** fields (if requested) ———
    if opts["viz_options"].get("plot_total_fields", False):
        for name, field in zip(
            ("Ex_total","Ey_total","Ez_total"),
            (Ex_total, Ey_total, Ez_total)
        ):
            plot2d.plot_slices_with_pml(
                field,
                GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS,
                *GLOBAL_NPML,
                cmap='bwr',
                title=f"{name}_{permutation_str}",
                x_slice=0, y_slice=0, z_slice=0,
                pml_geometry=sim["pml_geometry"],
                BC=GLOBAL_BC
            )
            # Force garbage collection after each plot
            gc.collect()

    # ——— Plot **scattered** fields (as before) ———
    if opts["viz_options"].get("plot_3d_fields", False):
        for name, field in zip(
            ("Ex_sc","Ey_sc","Ez_sc","Hx_sc","Hy_sc","Hz_sc"),
            (Ex_sc, Ey_sc, Ez_sc, Hx_sc, Hy_sc, Hz_sc)
        ):
            plot2d.plot_slices_with_pml(
                field,
                GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS,
                *GLOBAL_NPML,
                cmap='seismic_r',
                title=f"{name}_{permutation_str}",
                x_slice=0, y_slice=0, z_slice=0,
                pml_geometry=sim["pml_geometry"],
                BC=GLOBAL_BC
            )
            # Force garbage collection after each plot
            gc.collect()

    # Far-field radius for reference (needed for titles)
    R_s = 1.25 * sim["radius"]
    n = 2
    #sample only every n points for plotting
    th_obs_rad = np.linspace(0, np.pi, num=100)[::n]
    ph_obs_rad = np.linspace(0, 2 * np.pi, num=100)[::n]
    
    # --- SPHERICAL VISUALIZATION ---
    if spherical_data is not None:
        th_obs_rad, ph_obs_rad, intensity = spherical_data
        
        # SPHERICAL 2D VISUALIZATION
        if opts["viz_options"].get("plot_spherical", False) and intensity.size > 0:
            try:
                plot2d.plot_spherical(
                    data=intensity,
                    theta=th_obs_rad,
                    phi=ph_obs_rad,
                    title=f"Spherical θi={np.degrees(theta_i_rad):.1f}deg, φi={np.degrees(phi_i_rad):.1f}deg_{permutation_str}",
                )
                # Force garbage collection
                gc.collect()
            except Exception as e:
                print(f"*** plot_spherical (2D slices) failed: {e!r}")
                try: plt.close('all')
                except: pass

        # SPHERICAL 3D VISUALIZATION - SCATTER PLOT
        if opts["viz_options"].get("plot_far_field_surface", False) and intensity.size > 0:
            try:
                # Create custom 3D plot with standardized views
                fig = plt.figure(figsize=(18, 12))
                # fig.suptitle(f"Far-field scatter points {permutation_str}", fontsize=14)
                
                # Shrink and bump parameters
                shrink = 0.3
                bump = 0.05
                
                # Process inputs
                theta = np.asarray(th_obs_rad)
                phi = np.asarray(ph_obs_rad)
                I = np.asarray(intensity)
                
                # Create meshgrid
                Th, Ph = np.meshgrid(theta, phi, indexing='ij')
                
                # Normalize intensity
                max_I = np.max(I)
                I_norm = I / max_I if max_I > 1e-8 else I
                
                # Compute surface radius and limits
                R_surface = shrink + bump * I_norm
                lim = shrink + bump
                
                # Convert to Cartesian
                X = R_surface * np.sin(Th) * np.cos(Ph)
                Y = R_surface * np.sin(Th) * np.sin(Ph)
                Z = R_surface * np.cos(Th)
                
                # Setup colormap
                norm = Normalize(vmin=0.0, vmax=1.0)
                cmap = plt.cm.viridis
                
                # Plot with standardized views
                for i, (elev, azim) in enumerate(standard_views):
                    ax = fig.add_subplot(2, 3, i+1, projection='3d')
                    
                    # Plot surface
                    surf = ax.plot_surface(
                        X, Y, Z,
                        facecolors=cmap(norm(I_norm)),
                        rcount=theta.size, ccount=phi.size,
                        linewidth=0, antialiased=False, shade=False
                    )
                    
                    # Apply standardized view settings
                    create_standardized_views(ax, elev, azim)
                    
                    # Set limits and aspect
                    ax.set_xlim(-lim, lim)
                    ax.set_ylim(-lim, lim)
                    ax.set_zlim(-lim, lim)
                    ax.set_box_aspect([1, 1, 1])
                    
                    # Add subtitle
                    ax.set_title(view_titles[i], fontsize=10)
                
                # Add colorbar
                cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
                cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax)
                cb.set_label('Normalized Intensity')
                
                # Save and close
                # plt.tight_layout(rect=[0, 0.03, 0.9, 0.95])
                save_path = os.path.join(results_dir, f"HC_Spherical3D_{permutation_str}.png")
                fig.savefig(save_path, dpi=300)
                plt.close(fig)
                
                print("→ custom 3D scatter_plot succeeded")
                
                # Force garbage collection
                gc.collect()
            except Exception as e:
                print(f"*** scatter_3d failed: {e!r}")
                try: plt.close('all')
                except: pass
                

    # --- CYLINDRICAL VISUALIZATION ---
    if cylindrical_data is not None:
        z_obs_cyl, phi_obs_rad_cyl, I_side_cyl = cylindrical_data
        
        # CYLINDRICAL PLOTTING
        print("→ entering cylindrical plotting attempts")
        # Cylindrical 2D Plot
        if opts["viz_options"].get("plot_cylindrical", False) and I_side_cyl.size > 0:
            try:
                plot2d.plot_cylindrical(
                    data=I_side_cyl,      # Use calculated side intensity
                    z=z_obs_cyl,          # Use calculated z coordinates
                    phi=phi_obs_rad_cyl,  # Use calculated phi coordinates
                    title=f"Cylindrical 2D {permutation_str}"
                )
                # Force garbage collection
                gc.collect()
            except Exception as e:
                print(f"*** plot_cylindrical (2D) failed: {e!r}")
                try: plt.close('all')
                except: pass
                
 #!/usr/bin/env python3
"""
plotter.py: Unified plotting utilities with configurable styles for 2D, 3D, and PML visualizations.
Allows switching between 'dark', 'dark', and 'neutral' themes.
"""
import math
import os
import re
from matplotlib.lines import Line2D
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.patches import Circle, Patch
from mpl_toolkits.axes_grid1 import make_axes_locatable
import config
import importlib

# Reload config in case SAVE_DIR has changed
importlib.reload(config) if 'importlib' in globals() else None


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
    m = np.max(np.abs(np.real(region)))
    return (-m, m)


class PlotStyle:
    """
    Manage global plot styles across all plotter classes.
    """
    STYLES = {
        'dark': {
            'mpl_style':        'dark_background',
            # make 2D axes fully transparent
            'axes.facecolor':   'none',
            # keep figure black
            'figure.facecolor': '#000000',
            # text and ticks in white
            'axes.labelcolor':  'white',
            'xtick.color':      'white',
            'ytick.color':      'white',
            # light grid
            'grid.color':       'gray',
            'grid.alpha':       0.2,
            # 3D plot settings to prevent white lines
            'axes3d.grid':      True,
        },
        # 'light': {
        #     'mpl_style': 'default',  # Changed from 'ggplot' to avoid white 3D wireframes
        #     'axes.facecolor': '#FFFFFF',
        #     'figure.facecolor': '#FFFFFF',
        #     'axes.labelcolor': 'black',
        #     'xtick.color': 'black',
        #     'ytick.color': 'black',
        #     'grid.color': 'gray',
        #     'grid.alpha': 0.3,
        #     # 3D plot settings to prevent white lines
        #     'axes3d.grid': True,
        # },
        'light': {
            # New clean light style for 3D electromagnetic visualizations
            'mpl_style': 'default',
            'axes.facecolor': 'none',  # Transparent 2D backgrounds
            'figure.facecolor': 'none',  # Transparent figure background
            'axes.labelcolor': 'black',
            'xtick.color': 'black', 
            'ytick.color': 'black',
            'grid.color': 'black',  # Darker gray for better visibility
            'grid.alpha': 0.4,
            'axes3d.grid': True,
        },
        'neutral': {
            'mpl_style': 'seaborn-v0_8-muted',  # Updated seaborn style name
            'axes.facecolor': 'none',
            'figure.facecolor': '#F0F0F0',
            'axes.labelcolor': 'black',
            'xtick.color': 'black',
            'ytick.color': 'black',
            'grid.color': 'gray',
            'grid.alpha': 0.3,
        },
        'clean': {
            # Minimal style with no ticks or grid - pure focus on content
            'mpl_style': 'default',
            'axes.facecolor': 'none',  # Transparent 2D backgrounds
            'figure.facecolor': 'none',  # Transparent figure background
            'axes.labelcolor': 'none',
            'xtick.color': 'none',  # No tick colors
            'ytick.color': 'none',
            'grid.color': 'none',   # No grid
            'grid.alpha': 0.0,      # Completely transparent grid
            'axes3d.grid': False,   # No 3D grid
            'xtick.major.size': 0,  # No tick marks
            'ytick.major.size': 0,
            'xtick.minor.size': 0,
            'ytick.minor.size': 0,
        }
    }
    @staticmethod
    def apply(style_name: str = 'dark', font_size: int = 18):
        """
        Apply the selected style and font sizing to all plots.
        """
        style = PlotStyle.STYLES.get(style_name, PlotStyle.STYLES['light'])
        # Base style
        plt.style.use(style['mpl_style'])
        # Apply rcParams
        mpl.rcParams['font.size'] = font_size
        mpl.rcParams['axes.labelsize'] = font_size
        mpl.rcParams['xtick.labelsize'] = font_size //1.5
        mpl.rcParams['ytick.labelsize'] = font_size //1.5
        mpl.rcParams['legend.fontsize'] = font_size //1.5
        mpl.rcParams['figure.titlesize'] = font_size
        # Theme parameters
        for key, val in style.items():
            if key == 'mpl_style':
                continue
            mpl.rcParams[key] = val
        # Default color cycle
        mpl.rcParams['axes.prop_cycle'] = mpl.cycler(color=plt.cm.tab10.colors)


class BasePlotter:
    """
    Base class for plotters that handles style application and result directory.
    """
    def __init__(self, results_dir: str = None,
                 style: str = 'light', font_size: int = 18):
        self.results_dir = results_dir or config.SAVE_DIR
        os.makedirs(self.results_dir, exist_ok=True)
        self.style = style
        self.font_size = font_size
        PlotStyle.apply(self.style, self.font_size)

def compute_triad_vectors(theta_deg, phi_deg, pol_angle_deg=0.0):
    """
    Computes and returns the mutually orthogonal unit vectors (k̂, Ê, Ĥ)
    for a Transverse Electro-Magnetic (TEM) plane wave.

    k̂: Propagation direction vector.
    Ê: Electric field direction vector.
    Ĥ: Magnetic field direction vector.

    These vectors satisfy:
    1. Ê ⊥ k̂  (E-field is transverse)
    2. Ĥ ⊥ k̂  (H-field is transverse)
    3. Ê ⊥ Ĥ  (E and H fields are orthogonal)
    4. ||k̂|| = ||Ê|| = ||Ĥ|| = 1 (Unit vectors)
    5. (Ê, Ĥ, k̂) form a right-handed system (since Ĥ ~ k̂ × Ê).

    Parameters:
      θ (theta_deg): Polar angle from +Z axis (0 to 180 degrees).
      φ (phi_deg): Azimuthal angle from +X axis in the XY-plane (0 to 360 degrees).
      α (pol_angle_deg): Polarization angle of the E-field in the transverse plane.
    """
    # angles → radians
    θ, ϕ, α = np.deg2rad([theta_deg, phi_deg, pol_angle_deg])

    # 1) propagation unit vector
    k_hat = np.array([
        np.sin(θ) * np.cos(ϕ),
        np.sin(θ) * np.sin(ϕ),
        np.cos(θ)
    ], dtype=float)
    k_hat /= np.linalg.norm(k_hat)

    # 2) transverse basis: project global x̂
    x_hat = np.array([1.0, 0.0, 0.0])
    y_hat = np.array([0.0, 1.0, 0.0])
    p1 = x_hat - np.dot(x_hat, k_hat) * k_hat
    if np.linalg.norm(p1) < 1e-8:
        # fallback to ŷ if x̂ is nearly collinear
        p1 = y_hat - np.dot(y_hat, k_hat) * k_hat
    p1 /= np.linalg.norm(p1)

    # 3) second transverse vector
    p2 = np.cross(k_hat, p1)
    p2 /= np.linalg.norm(p2)

    # 4) construct E and H
    E_hat = np.cos(α) * p1 + np.sin(α) * p2
    H_hat = np.cross(k_hat, E_hat)
    H_hat /= np.linalg.norm(H_hat)

    return k_hat, E_hat, H_hat


def plot_em_wave_triad(
        k_hat, E_hat, H_hat,
        wavelength=1.0, length=1.0, n_points=300,
        amp_ratio=0.5, phase_offset=0.0,
        view_elev=20, view_azim=45,
        title=None,
        show_orthogonality=True,
        pol_angle_deg=0.0,
        theta_deg=0.0,
        phi_deg=0.0,
        results_dir="results/ortho_triads"  # Default results directory
    ):
    """
    Draw a 3-D TEM wave ensuring strict visualization of orthogonality.
    """
    PlotStyle.apply('light')
    k = k_hat
    e = E_hat / np.linalg.norm(E_hat)
    h = H_hat / np.linalg.norm(H_hat)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=view_elev, azim=view_azim)
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)

    s = np.linspace(0, length, n_points)
    phase = 2 * np.pi * s / wavelength + phase_offset
    E_amp = amp_ratio * wavelength * np.sin(phase)
    H_amp = amp_ratio * wavelength * np.sin(phase) / 3

    origins = np.outer(s, k)
    tips_E = origins + E_amp[:, None] * e
    tips_H = origins + H_amp[:, None] * h

    ax.plot(*tips_E.T, 'r-', lw=2, label='E')
    ax.plot(*tips_H.T, 'b-', lw=2, label='H')

    stride = max(1, n_points // 15)
    mask = (np.abs(E_amp) + np.abs(H_amp)) > amp_ratio * wavelength * 0.1
    for i in range(0, n_points, stride):
        if not mask[i]:
            continue
        ax.quiver(*origins[i], *(tips_E[i] - origins[i]), color='r', lw=1.5, arrow_length_ratio=0.1)
        ax.quiver(*origins[i], *(tips_H[i] - origins[i]), color='b', lw=1.5, arrow_length_ratio=0.1)

    ax.quiver(0, 0, 0, *(k * length), color='k', lw=2.5, arrow_length_ratio=0.08)
    ax.plot([0, e[0] * amp_ratio * wavelength],
            [0, e[1] * amp_ratio * wavelength],
            [0, e[2] * amp_ratio * wavelength], 'r--', lw=2, label='Ê')
    ax.plot([0, h[0] * amp_ratio * wavelength],
            [0, h[1] * amp_ratio * wavelength],
            [0, h[2] * amp_ratio * wavelength], 'b--', lw=2, label='Ĥ')

    plane_color = '#4285F4'
    plane_legend = Patch(facecolor=plane_color, alpha=0.3, label='Incident Plane')
    if show_orthogonality:
        u = np.linspace(-length * 0.5, length * 0.5, 15)
        U, V = np.meshgrid(u, u)
        Xp = U * e[0] + V * h[0]
        Yp = U * e[1] + V * h[1]
        Zp = U * e[2] + V * h[2]
        ax.plot_surface(Xp, Yp, Zp, color=plane_color, alpha=0.2,
                        edgecolor=plane_color, linewidth=0.2)

    all_pts = np.vstack([origins, tips_E, tips_H, [[0, 0, 0]], [k * length]])
    mins, maxs = all_pts.min(axis=0), all_pts.max(axis=0)
    center = (mins + maxs) / 2
    span = (maxs - mins).max()
    lo, hi = center - span / 2, center + span / 2
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])

    ticks = np.linspace(-span / 2, span / 2, 7)
    ax.set_xticks(ticks + center[0]); ax.set_yticks(ticks + center[1]); ax.set_zticks(ticks + center[2])
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.set_pane_color((1, 1, 1, 0))
    ax.grid(True)
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.tick_params(length=0)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')

    legend_handles = [
        Line2D([0], [0], color='r', lw=2, label='E'),
        Line2D([0], [0], color='b', lw=2, label='H'),
        Line2D([0], [0], color='k', lw=2, label='k'),
        Line2D([0], [0], color='orange', lw=1.5, linestyle='--', label='θ'),
        Line2D([0], [0], color='yellow', lw=1.5, linestyle='--', label='φ'),
        Line2D([0], [0], color='purple', lw=1.5, linestyle='--', label='α'),
        plane_legend
    ]
    leg = fig.legend(handles=legend_handles, loc='lower right', frameon=False, fontsize=10)
    leg.get_frame().set_alpha(0.0)

    if title is None:
        θ_val, φ_val = np.degrees(np.arccos(np.clip(k[2], -1, 1))), np.degrees(np.arctan2(k[1], k[0])) % 360
        # title = f"θ{θ_val:.0f}_φ{φ_val:.0f}_pol0"
        # pol should be alpha greek letter
        title = f"θ{theta_deg:.0f} φ{phi_deg:.0f} α{pol_angle_deg:.0f}"
    ax.set_title(title)
    #reduce padding around figure no tight_layout
    fig.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
    
    fig.savefig(os.path.join(results_dir, title + '.png'), dpi=400)
    plt.close(fig)

    return k, e, h

def plot_incident_triad(
    theta_deg, phi_deg, pol_angle_deg=0.0,
    scale=1.0, title=None, results_dir="results",
    view_angles=None, arc_resolution=100
):
    """
    Plot the E–H–k triad for an incident plane wave from multiple
    camera views, using the same style as plot_em_wave_triad.

    After plotting the triad arrows/arcs, it calls plot_em_wave_triad
    once using the first view in view_angles (or default) to overlay
    the full EM wave visualization.
    """
    os.makedirs(results_dir, exist_ok=True)
    
    # Apply consistent styling
    PlotStyle.apply('light')

    # Compute unit vectors
    k_hat, E_hat, H_hat = compute_triad_vectors(theta_deg, phi_deg, pol_angle_deg)

    # Default view angles if none provided
    if view_angles is None:
        view_angles = [(20, 30), (20, 150), (80, 45), (0, 0)]

    # Create multi-view figure with same size as wave plot
    n = len(view_angles)
    fig = plt.figure(figsize=(10, 8))  # Same size as wave plot
    fig.patch.set_alpha(0.0)

    # Plot each camera view
    for i, (elev, azim) in enumerate(view_angles, start=1):
        ax = fig.add_subplot(1, n, i, projection='3d')
        ax.view_init(elev=elev, azim=azim)
        ax.patch.set_alpha(0.0)

        # Draw triad vectors
        O = np.zeros(3)
        ax.quiver(*O, *(k_hat * scale), color='k', lw=2.5, arrow_length_ratio=0.08)
        ax.quiver(*O, *(E_hat * scale), color='r', lw=1.5, arrow_length_ratio=0.1)
        ax.quiver(*O, *(H_hat * scale), color='b', lw=1.5, arrow_length_ratio=0.1)
        
        # Add vector labels near the tips
        label_offset = 1.1  # Slightly beyond vector tips
        ax.text(*(k_hat * scale * label_offset), 'k̂', color='k', fontsize=12, fontweight='bold')
        ax.text(*(E_hat * scale * label_offset), 'Ê', color='r', fontsize=12, fontweight='bold')
        ax.text(*(H_hat * scale * label_offset), 'Ĥ', color='b', fontsize=12, fontweight='bold')
        
        # Add dashed reference lines
        ax.plot([0, E_hat[0] * scale], [0, E_hat[1] * scale], [0, E_hat[2] * scale], 
                'r--', lw=1, alpha=0.7)
        ax.plot([0, H_hat[0] * scale], [0, H_hat[1] * scale], [0, H_hat[2] * scale], 
                'b--', lw=1, alpha=0.7)

        # Add angular indicators
        # θ arc (polar angle)
        θ = np.deg2rad(theta_deg)
        z_hat = np.array([0,0,1])
        ref = np.array([k_hat[0], k_hat[1], 0.0])
        if np.linalg.norm(ref) > 0:
            ref /= np.linalg.norm(ref)
        t = np.linspace(0, θ, arc_resolution)
        arcθ = np.cos(t)[:,None]*z_hat + np.sin(t)[:,None]*ref
        ax.plot(arcθ[:,0]*scale*0.3, arcθ[:,1]*scale*0.3, arcθ[:,2]*scale*0.3,
                color='orange', linestyle='--', lw=1.5)
        # Label θ arc
        if θ > 0.1:  # Only label if angle is meaningful
            mid_idx = len(arcθ) // 2
            ax.text(arcθ[mid_idx,0]*scale*0.35, arcθ[mid_idx,1]*scale*0.35, arcθ[mid_idx,2]*scale*0.35,
                    'θ', color='orange', fontsize=10, fontweight='bold')

        # φ arc (azimuthal angle)
        ϕ = np.deg2rad(phi_deg)
        r = scale * 0.3
        if phi_deg > 1e-3:
            t2 = np.linspace(0, ϕ, arc_resolution)
            arcφ = np.vstack((np.cos(t2)*r, np.sin(t2)*r, np.zeros_like(t2))).T
            ax.plot(arcφ[:,0], arcφ[:,1], arcφ[:,2],
                    color='yellow', linestyle='--', lw=1.5)
            # Label φ arc
            mid_idx = len(arcφ) // 2
            ax.text(arcφ[mid_idx,0]*1.2, arcφ[mid_idx,1]*1.2, arcφ[mid_idx,2],
                    'φ', color='yellow', fontsize=10, fontweight='bold')

        # α arc (polarization angle)
        α = np.deg2rad(pol_angle_deg)
        if pol_angle_deg > 1e-3:
            tmp = np.array([1,0,0]) - np.dot(np.array([1,0,0]), k_hat) * k_hat
            if np.linalg.norm(tmp) < 1e-8:
                tmp = np.array([0,1,0]) - np.dot(np.array([0,1,0]), k_hat) * k_hat
            p1 = tmp / np.linalg.norm(tmp)
            p2 = np.cross(k_hat, p1)
            p2 /= np.linalg.norm(p2)
            t3 = np.linspace(0, α, arc_resolution)
            arcα = (np.outer(np.cos(t3), p1) + np.outer(np.sin(t3), p2)) * scale * 0.3
            arcα += k_hat * 0.15 * scale
            ax.plot(arcα[:,0], arcα[:,1], arcα[:,2],
                    color='purple', linestyle='--', lw=1.5)
            # Label α arc
            mid_idx = len(arcα) // 2
            ax.text(arcα[mid_idx,0]*1.1, arcα[mid_idx,1]*1.1, arcα[mid_idx,2]*1.1,
                    'α', color='purple', fontsize=10, fontweight='bold')

        # Set centered axis limits - triad should be centered at origin
        # Use scale to determine symmetric limits around origin
        lim = scale * 1.3  # Slightly larger than vectors for good visibility
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)

        # Use same tick generation as wave function but centered
        span = 2 * lim  # Total span for centered plot
        ticks = np.linspace(-lim, lim, 7)  # 7 ticks symmetric around origin
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_zticks(ticks)
        
        # APPLY EXACT SAME STYLING AS FIRST FUNCTION
        for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane.set_pane_color((1, 1, 1, 0))
        ax.grid(True)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        ax.tick_params(length=0)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
        # AGGRESSIVE WIREFRAME REMOVAL (same as enhanced PlotStyle method)
        try:
            ax.xaxis._axinfo["axisline"]["linewidth"] = 0
            ax.yaxis._axinfo["axisline"]["linewidth"] = 0
            ax.zaxis._axinfo["axisline"]["linewidth"] = 0
            ax.xaxis._axinfo["axisline"]["color"] = (0, 0, 0, 0)
            ax.yaxis._axinfo["axisline"]["color"] = (0, 0, 0, 0)
            ax.zaxis._axinfo["axisline"]["color"] = (0, 0, 0, 0)
        except:
            pass
        
        try:
            ax.xaxis.line.set_linewidth(0)
            ax.yaxis.line.set_linewidth(0)
            ax.zaxis.line.set_linewidth(0)
            ax.xaxis.line.set_color((0, 0, 0, 0))
            ax.yaxis.line.set_color((0, 0, 0, 0))
            ax.zaxis.line.set_color((0, 0, 0, 0))
        except:
            pass
        
        try:
            for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
                axis.line.set_visible(False)
                if hasattr(axis, '_axinfo'):
                    axis._axinfo['axisline']['linewidth'] = 0
                    axis._axinfo['axisline']['color'] = 'none'
        except:
            pass

    # No legend needed - vectors are directly labeled

    # Generate title if not provided
    if title is None:
        θ_val = np.degrees(np.arccos(np.clip(k_hat[2], -1, 1)))
        φ_val = np.degrees(np.arctan2(k_hat[1], k_hat[0])) % 360
        # title = f"θ{θ_val:.0f}_φ{φ_val:.0f}_pol{pol_angle_deg:.0f}"
        title = f"θ{theta_deg:.0f} φ{phi_deg:.0f} α{pol_angle_deg:.0f}"
    fig.suptitle(title)

    # Save with same settings as first function
    triad_filename = os.path.join(results_dir, f"triad_{title}.png")
    fig.savefig(triad_filename, dpi=400)
    plt.close(fig)

    # Generate companion EM wave plot
    elev0, azim0 = view_angles[0]
    plot_em_wave_triad(
        k_hat, E_hat, H_hat,
        view_elev=elev0, view_azim=azim0,
        title=title,
        show_orthogonality=True,
        pol_angle_deg=pol_angle_deg,
        theta_deg=theta_deg, phi_deg=phi_deg
    )
    
    return k_hat, E_hat, H_hat

class Plot2D(BasePlotter):
    """
    Class for generating 2D scattering and field slices: line, polar, heatmap, and PML slices.
    All methods safely wrap in try/except and ensure figures are closed.
    Legends are placed outside the plot area.
    """
    def __init__(self, results_dir: str = None, style: str = 'light', font_size: int = 18):
        super().__init__(results_dir, style, font_size)

    def _apply_style(self):
        """Applies the configured style and font size."""
        PlotStyle.apply(self.style, self.font_size)

    def plot_spherical(self, data: np.ndarray, theta: np.ndarray, phi: np.ndarray, title: str) -> None:
        """
        Generate essential plots for spherical data showing primary theta and phi distributions.
        """
        base = sanitize_filename(title)
        #to numpy
        data = np.array(data)
        theta = np.array(theta)
        phi = np.array(phi)
        # --- THETA = 90° POLAR PLOT (EQUATORIAL PLANE) ---
        try:
            self._apply_style()
            fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={'projection':'polar'})
            
            # Find index closest to 90 degrees (π/2 radians)
            theta_90_idx = np.argmin(np.abs(theta - np.pi/2))
            
            # Get data for equatorial plane
            I = _normalize(np.abs(data[theta_90_idx, :]))
            
            # Create a closed curve
            phi_ext = np.concatenate([phi, [phi[0] + 2*np.pi]])
            I_ext = np.concatenate([I, [I[0]]])
            
            # Plot without multiple lines - just the equatorial plane
            ax.plot(phi_ext, I_ext, linewidth=2.5, color='blue')
            
            # Configure plot
            ax.grid(True, alpha=0.7)
            ax.set_title(f"Equatorial Plane (θ=90°)\n{title}")
            ax.set_rticks([0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_rlabel_position(45)
            
            # Save figure
            fig.savefig(os.path.join(self.results_dir, f"{base}_equatorial.png"), dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.equatorial_plane] Error: {e!r}")
        finally:
            plt.close('all')

        # --- PHI_R = 0° LINEAR PLOT (PRINCIPAL PLANE) ---
        try:
            self._apply_style()
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Find indices closest to phi = 0° and phi = 180°
            phi_0_idx = np.argmin(np.abs(phi))

            
            # Plot phi = 0° (forward-backward plane)
            I_0 = _normalize(np.abs(data[:, phi_0_idx]))
            ax.plot(np.degrees(theta), I_0, linewidth=2.5, 
                    label=f"φ=0° (Forward-Backward)", color='red')
            
            # Configure plot
            ax.set(xlabel='θ (deg)', ylabel='Normalized Intensity')
            ax.set_title(f"Principal Plane Cut\n{title}")
            ax.grid(True, alpha=0.7)
            ax.legend(loc='best')
            ax.set_xlim(0, 180)
            ax.set_ylim(0, 1.05)
            
            # Save figure
            fig.savefig(os.path.join(self.results_dir, f"{base}_principal_plane.png"), dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.principal_plane] Error: {e!r}")
        finally:
            plt.close('all')
            
        # --- HEATMAP (For reference) ---
        try:
            self._apply_style()
            F = np.abs(data)
            Fn = _normalize(F)
            FdB = 20 * np.log10(np.clip(Fn, 1e-6, 1.0))
            theta_deg = np.degrees(theta)
            phi_deg = np.degrees(phi)
            mask = theta_deg <= 180
            TH = theta_deg[mask]
            fig, ax = plt.subplots(figsize=(12, 8))
            pcm = ax.pcolormesh(phi_deg, TH, FdB[mask, :],
                            cmap='jet', vmin=-40, vmax=0, shading='auto')
            # Place colorbar with padding
            cbar = fig.colorbar(pcm, ax=ax, label='Normalized Intensity (dB)', pad=0.02)
            ax.set(xlabel='φ (deg)', ylabel='θ (deg)')
            
            # Add markers for principal cuts
            phi_0_deg = phi_deg[np.argmin(np.abs(phi))]
            phi_180_deg = phi_deg[np.argmin(np.abs(phi - np.pi))]
            theta_90_deg = TH[np.argmin(np.abs(theta[mask] - np.pi/2))]
            
            ax.axhline(y=theta_90_deg, color='blue', linestyle='--', alpha=0.7, 
                    label=f'Equatorial Plane (θ={theta_90_deg:.1f}°)')
            ax.axvline(x=phi_0_deg, color='red', linestyle='--', alpha=0.7, 
                    label=f'Principal Plane φ={phi_0_deg:.1f}°')
            ax.axvline(x=phi_180_deg, color='red', linestyle='-.', alpha=0.7, 
                    label=f'Principal Plane φ={phi_180_deg:.1f}°')
            
            ax.legend(loc='upper right')
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.set_title(f"Scattering Pattern Overview\n{title}")
            
            fig.tight_layout()
            fig.savefig(os.path.join(self.results_dir, f"{base}_overview.png"), dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.plot_spherical heatmap] Error: {e!r}")
        finally:
            plt.close('all')


    def plot_cylindrical(self, data: np.ndarray, z: np.ndarray, phi: np.ndarray, title: str) -> None:
        """
        Generate simplified cylindrical data plots focusing on principal planes.
        """
        base = sanitize_filename(title)
        #to numpy
        data = np.array(data)
        z = np.array(z)
        phi = np.array(phi)
        # Standardize data shape
        n_z_expected, n_phi_expected = len(z), len(phi)
        if data.shape == (n_phi_expected, n_z_expected):
            print(f"Warning: Transposing data from {data.shape} to ({n_z_expected}, {n_phi_expected})")
            data = data.T
        elif data.shape != (n_z_expected, n_phi_expected):
            raise ValueError(f"Data shape {data.shape} mismatch with z ({n_z_expected}) and phi ({n_phi_expected})")
        
        # --- CYLINDRICAL POLAR PLOT AT Z=0 (MID-PLANE) ---
        try:
            self._apply_style()
            fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={'projection':'polar'})
            
            # Find the index for z ≈ 0 (or mid-point if no exact match)
            if 0 in z:
                z_0_idx = np.where(z == 0)[0][0]
            else:
                z_0_idx = len(z) // 2  # Middle z value
            
            # Extract data for z=0 plane
            I = _normalize(np.abs(data[z_0_idx, :]))
            
            # Create a closed curve
            phi_ext = np.concatenate([phi, [phi[0] + 2*np.pi]])
            I_ext = np.concatenate([I, [I[0]]])
            
            # Plot the z=0 plane data
            ax.plot(phi_ext, I_ext, linewidth=2.5, color='blue')
            
            # Configure plot
            ax.grid(True, alpha=0.7)
            ax.set_title(f"Mid-plane Scattering (z={z[z_0_idx]:.2e}m)\n{title}")
            ax.set_rticks([0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_rlabel_position(45)
            
            # Save figure
            fig.savefig(os.path.join(self.results_dir, f"{base}_midplane.png"), dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.midplane_polar] Error: {e!r}")
        finally:
            plt.close('all')

        # --- Z-PROFILE AT PHI = 0° AND 180° ---
        try:
            self._apply_style()
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Find phi indices for 0° and 180°
            phi_0_idx = np.argmin(np.abs(phi))
            
            # Plot z-profile at phi = 0°
            I_0 = _normalize(np.abs(data[:, phi_0_idx]))
            ax.plot(z, I_0, linewidth=2.5, label=f"φ=0°", color='red')
            
            # Configure plot
            ax.set(xlabel='z (m)', ylabel='Normalized Intensity')
            ax.grid(True, alpha=0.7)
            ax.legend(loc='best')
            
            # Save figure
            fig.savefig(os.path.join(self.results_dir, f"{base}_axial_profile.png"), dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.axial_profile] Error: {e!r}")
        finally:
            plt.close('all')
            
        # --- HEATMAP OVERVIEW ---
        try:
            self._apply_style()
            # Create heatmap
            fig, ax = plt.subplots(figsize=(12, 8))
            data_norm = _normalize(np.abs(data))
            data_db = 20 * np.log10(np.clip(data_norm, 1e-6, 1.0))
            
            pcm = ax.pcolormesh(np.degrees(phi), z, data_db,
                            cmap='jet', vmin=-40, vmax=0, shading='auto')
            
            # Add colorbar
            cbar = fig.colorbar(pcm, ax=ax, label='Normalized Intensity (dB)', pad=0.02)
            
            # Configure plot
            ax.set(xlabel='φ (deg)', ylabel='z (m)')
            ax.set_title(f"Cylindrical Pattern Overview\n{title}")
            
            # Add markers for primary planes
            phi_0_deg = np.degrees(phi[np.argmin(np.abs(phi))])
            phi_180_deg = np.degrees(phi[np.argmin(np.abs(phi - np.pi))])
            z_0 = z[np.argmin(np.abs(z))] if np.min(np.abs(z)) < 1e-10 else z[len(z)//2]
            
            ax.axhline(y=z_0, color='blue', linestyle='--', alpha=0.7, 
                    label=f'Mid-plane (z={z_0:.2e}m)')
            ax.axvline(x=phi_0_deg, color='red', linestyle='--', alpha=0.7, 
                    label=f'Principal Plane φ={phi_0_deg:.1f}°')
            ax.axvline(x=phi_180_deg, color='red', linestyle='-.', alpha=0.7, 
                    label=f'Principal Plane φ={phi_180_deg:.1f}°')
            
            ax.legend(loc='best')
            ax.grid(True, linestyle='--', alpha=0.5)
            
            fig.tight_layout()
            fig.savefig(os.path.join(self.results_dir, f"{base}_cylindrical_overview.png"), dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"[Plot2D.cylindrical_heatmap] Error: {e!r}")
        finally:
            plt.close('all')
    def plot_slices_with_pml(self, field3d, xvals, yvals, zvals,
                             pml_x_lo, pml_x_hi, pml_y_lo, pml_y_hi, pml_z_lo, pml_z_hi,
                             cmap='seismic_r', title="", 
                             x_slice=None, y_slice=None, z_slice=None,
                             pml_geometry='cartesian', BC=(0,0,0),
                             alpha=1.0, font_size=12,
                             save_path=None):
        """
        Plot three orthogonal slices (XY, XZ, YZ) of a 3D field with markers
        showing PML boundaries. Each slice has its own color range, ignoring PML.
        """
        Nx, Ny, Nz = field3d.shape
        # Default slices near 0
        def find_slice_index(vals, target=None):
            if target is None:
                return np.argmin(np.abs(vals))
            return np.argmin(np.abs(vals - target))
        
        ix0 = find_slice_index(xvals, x_slice)
        iy0 = find_slice_index(yvals, y_slice)
        iz0 = find_slice_index(zvals, z_slice)

        # Extract slices
        slice_xy = np.real(field3d[:, :, iz0]).T  # shape = (Ny, Nx)
        slice_xz = np.real(field3d[:, iy0, :]).T  # shape = (Nz, Nx)
        slice_yz = np.real(field3d[ix0, :, :]).T  # shape = (Nz, Ny)

        fig, axs = plt.subplots(1, 3, figsize=(18, 6))

        # 1) XY slice color range ignoring PML
        vmin_xy, vmax_xy = compute_slice_vlims_2d(slice_xy,
                                                  pml_x_lo, pml_x_hi,
                                                  pml_y_lo, pml_y_hi)
        ax_xy = axs[0]
        im0 = ax_xy.imshow(slice_xy, origin='lower', cmap=cmap,
                           vmin=vmin_xy, vmax=vmax_xy, alpha=alpha,
                           extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]])
        ax_xy.set_title(f"Z = {zvals[iz0]:.2e}", fontsize=font_size)
        ax_xy.set_xlabel("x (m)", fontsize=font_size)
        ax_xy.set_ylabel("y (m)", fontsize=font_size)
        divider0 = make_axes_locatable(ax_xy)
        cax0 = divider0.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im0, cax=cax0)

        # Draw PML boundaries in XY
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
            circ = Circle((center_x, center_y), r_boundary,
                          edgecolor='k', facecolor='none', linestyle='--', linewidth=2, alpha=alpha)
            ax_xy.add_patch(circ)

        # 2) XZ slice
        vmin_xz, vmax_xz = compute_slice_vlims_2d(slice_xz,
                                                  pml_x_lo, pml_x_hi,
                                                  pml_z_lo, pml_z_hi)
        ax_xz = axs[1]
        im1 = ax_xz.imshow(slice_xz, origin='lower', cmap=cmap,
                           vmin=vmin_xz, vmax=vmax_xz, alpha=alpha,
                           extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]])
        ax_xz.set_title(f"Y = {yvals[iy0]:.2e}", fontsize=font_size)
        ax_xz.set_xlabel("x (m)", fontsize=font_size)
        ax_xz.set_ylabel("z (m)", fontsize=font_size)
        divider1 = make_axes_locatable(ax_xz)
        cax1 = divider1.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im1, cax=cax1)

        if BC[0] == 0:
            ax_xz.axvline(xvals[pml_x_lo], color='k', linestyle='--', alpha=alpha)
            ax_xz.axvline(xvals[-(pml_x_hi+1)], color='k', linestyle='--', alpha=alpha)
        if BC[2] == 0:
            ax_xz.axhline(zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
            ax_xz.axhline(zvals[-(pml_z_hi+1)], color='k', linestyle='--', alpha=alpha)

        # 3) YZ slice
        vmin_yz, vmax_yz = compute_slice_vlims_2d(slice_yz,
                                                  pml_y_lo, pml_y_hi,
                                                  pml_z_lo, pml_z_hi)
        ax_yz = axs[2]
        im2 = ax_yz.imshow(slice_yz, origin='lower', cmap=cmap,
                           vmin=vmin_yz, vmax=vmax_yz, alpha=alpha,
                           extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]])
        ax_yz.set_title(f"X = {xvals[ix0]:.2e}", fontsize=font_size)
        ax_yz.set_xlabel("y (m)", fontsize=font_size)
        ax_yz.set_ylabel("z (m)", fontsize=font_size)
        divider2 = make_axes_locatable(ax_yz)
        cax2 = divider2.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im2, cax=cax2)

        if BC[1] == 0:
            ax_yz.axvline(yvals[pml_y_lo], color='k', linestyle='--', alpha=alpha)
            ax_yz.axvline(yvals[-(pml_y_hi+1)], color='k', linestyle='--', alpha=alpha)
        if BC[2] == 0:
            ax_yz.axhline(zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
            ax_yz.axhline(zvals[-(pml_z_hi+1)], color='k', linestyle='--', alpha=alpha)

        out =  os.path.join(self.results_dir, f"{title}.png")
        plt.savefig(out, dpi=300)
    



class Plot3D(BasePlotter):
    """
    Class for generating 3D scattering visualizations.
    """
    def __init__(self, results_dir: str = None,
                 style: str = 'light', font_size: int = 18):
        super().__init__(results_dir, style, font_size)


    def plot_3d_spherical(self, theta, phi, intensity, title="3d_spherical"):
        """
        Plot intensity on the surface of the unit sphere.
        theta: 1D [Nθ]
        phi:   1D [Nφ]
        intensity: 2D array shape (Nθ, Nφ)
        """
        from mpl_toolkits.mplot3d import Axes3D  # noqa
        θ = np.asarray(theta)
        ϕ = np.asarray(phi)
        I = np.asarray(intensity)
        Th, Ph = np.meshgrid(θ, ϕ, indexing='ij')
        r = I  # or r = I / I.max() to normalize

        # spherical→cartesian
        X = r * np.sin(Th) * np.cos(Ph)
        Y = r * np.sin(Th) * np.sin(Ph)
        Z = r * np.cos(Th)

        fig = plt.figure(figsize=(8,8))
        ax  = fig.add_subplot(111, projection='3d')
        surf = ax.plot_surface(
            X, Y, Z,
            facecolors=plt.cm.viridis((I - I.min())/(I.max() - I.min())),
            rcount=θ.size, ccount=ϕ.size,
            linewidth=0, antialiased=False, shade=False
        )

        ax.set_box_aspect([1,1,1])
        ax.set_xlim(-1,1); ax.set_ylim(-1,1); ax.set_zlim(-1,1)
        m = plt.cm.ScalarMappable(cmap='inferno')
        m.set_array(I)
        fig.colorbar(m, ax=ax, shrink=0.6, label="Intensity (a.u.)")
        fig.savefig(os.path.join(self.results_dir, f"{sanitize_filename(title)}.png"), dpi=300)
        plt.close(fig)


    def plot_3d_cylindrical_with_caps(self, side_data, cap_data, R, title="3d_cylindrical"):
        """
        Full-disc end caps at z = +-R plus cylindrical side, shown in six views.
        """
        (z, phi, I_side) = side_data
        (r, phi2, I_top, I_bot) = cap_data

        # Convert masked arrays to plain ndarrays
        def _unmask(arr, fill_val=0.0):
            return arr.filled(fill_val) if isinstance(arr, np.ma.MaskedArray) else arr
        I_side, I_top, I_bot = _unmask(I_side), _unmask(I_top), _unmask(I_bot)
        #r z etc to numpy arrays
        z = np.asarray(z)
        phi = np.asarray(phi)
        phi2 = np.asarray(phi2)
        R = np.asarray(R)
        
        r = np.asarray(r)
        # Early out if no data
        if phi.size == 0 or phi2.size == 0:
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "No data available for plotting",
                    ha='center', va='center')
            fig.subplots_adjust(top=0.85)
            out = os.path.join(self.results_dir, f"{sanitize_filename(title)}_error.png")
            fig.savefig(out, dpi=300)
            plt.close(fig)
            return

        # Ensure phi arrays match
        if not np.allclose(phi, phi2):
            phi2 = phi

        # Setup figure
        fig = plt.figure(figsize=(18, 12))
        view_angles = [(30, 45), (30, 225), (0, 0), (0, 180), (90, 0), (-90, 0)]
        view_titles = ["Perspective 1", "Perspective 2", "Front View",
                       "Back View", "Top View", "Bottom View"]
        norm = Normalize(vmin=0.0, vmax=1.0)

        for i, (elev, azim) in enumerate(view_angles):
            ax = fig.add_subplot(2, 3, i+1, projection='3d')

            # Plot side
            phi_closed = np.append(phi, phi[0]) if phi.size>1 and not np.isclose(phi[0], phi[-1]) else phi
            data_side = np.vstack([I_side, I_side[0:1,:]]) if phi_closed.size>phi.size else I_side
            Phi_s, Z_s = np.meshgrid(phi_closed, z, indexing='ij')
            X_s, Y_s = R*np.cos(Phi_s), R*np.sin(Phi_s)
            ax.plot_surface(X_s, Y_s, Z_s,
                            facecolors=plt.cm.viridis(norm(data_side)),
                            rstride=1, cstride=1, antialiased=False, shade=False)

            # Plot caps
            phi2_closed = np.append(phi2, phi2[0]) if phi2.size>1 and not np.isclose(phi2[0], phi2[-1]) else phi2
            I_top_closed = np.vstack([I_top, I_top[0:1,:]]) if phi2_closed.size>phi2.size else I_top
            I_bot_closed = np.vstack([I_bot, I_bot[0:1,:]]) if I_bot.size and phi2_closed.size>phi2.size else I_bot
            Phi_c, Rg = np.meshgrid(phi2_closed, r, indexing='ij')
            X_c, Y_c = Rg*np.cos(Phi_c), Rg*np.sin(Phi_c)
            ax.plot_surface(X_c, Y_c, np.full_like(X_c, +R),
                            facecolors=plt.cm.viridis(norm(I_top_closed)),
                            rstride=1, cstride=1, antialiased=False, shade=False)
            if I_bot_closed.size:
                ax.plot_surface(X_c, Y_c, np.full_like(X_c, -R),
                                facecolors=plt.cm.viridis(norm(I_bot_closed)),
                                rstride=1, cstride=1, antialiased=False, shade=False)

            ax.view_init(elev=elev, azim=azim)
            ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
            ax.set_box_aspect([1,1,(z.max()-z.min())/R if z.size else 1])

        # Adjust layout to prevent overlap
        fig.subplots_adjust(left=0.03, right=0.90, top=0.95, bottom=0.05, 
                    wspace=0.3, hspace=0.3)
        # Single colorbar
        cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        fig.colorbar(plt.cm.ScalarMappable(cmap='viridis', norm=norm), cax=cax,
                     label='Normalised intensity')

        # Save and close
        out = os.path.join(self.results_dir, f"{sanitize_filename(title)}.png")
        fig.savefig(out, dpi=300)
        plt.close(fig)

    def plot_3d_cylindrical_annular_caps(self, side_data, cap_data, R, title="3d_cylindrical_rim"):
        """
        Thin annulus end-caps (only outer phi-variation at r=R) plus side.
        Enhanced to show six different views of the structure.
        """
        (z, phi_side, I_side) = side_data
        (r_cap, phi_cap, I_top, I_bot) = cap_data
        assert np.allclose(phi_side, phi_cap)
        # I_top, I_bot : shape (n_phi, n_r)
        
        norm = Normalize(vmin=0, vmax=1)
        
        # Create a 2x3 grid of subplots for the six views
        fig = plt.figure(figsize=(18, 12))
        
        # Define the six different view angles
        view_angles = [
            (30, 45),   # Perspective view 1
            (30, 225),  # Perspective view 2 (opposite side)
            (0, 0),     # Front view
            (0, 180),   # Back view
            (90, 0),    # Top view
            (-90, 0)    # Bottom view
        ]
        view_titles = ["Perspective 1", "Perspective 2", "Front View", "Back View", "Top View", "Bottom View"]
        
        for i, (elev, azim) in enumerate(view_angles):
            # Create subplot (2 rows, 3 columns)
            ax = fig.add_subplot(2, 3, i+1, projection='3d')
            
            # 1) Side surface
            if len(phi_side) and len(z) and I_side.size:
                # Ensure the azimuthal coordinates close the circle by appending the first point
                if len(phi_side) > 1 and not np.isclose(phi_side[0], phi_side[-1] % (2*np.pi)):
                    phi_side_closed = np.append(phi_side, phi_side[0])
                    # Replicate the intensity data for the last point
                    I_side_closed = np.vstack([I_side, I_side[0:1, :]])
                else:
                    phi_side_closed = phi_side
                    I_side_closed = I_side
                    
                Phi_s, Z_s = np.meshgrid(phi_side_closed, z, indexing='ij')
                X_s = R * np.cos(Phi_s)
                Y_s = R * np.sin(Phi_s)
                ax.plot_surface(
                    X_s, Y_s, Z_s,
                    facecolors=plt.cm.viridis(norm(I_side_closed)),
                    rstride=1, cstride=1, antialiased=False, shade=False
                )

            # 2) Extract just the phi-ring at the outer radius
            I_ring_top = I_top[:, -1]   # shape (n_phi,)
            I_ring_bot = I_bot[:, -1]
            
            # Ensure the azimuthal coordinates close the circle for rings
            if len(phi_cap) > 1 and not np.isclose(phi_cap[0], phi_cap[-1] % (2*np.pi)):
                phi_cap_closed = np.append(phi_cap, phi_cap[0])
                I_ring_top_closed = np.append(I_ring_top, I_ring_top[0])
                I_ring_bot_closed = np.append(I_ring_bot, I_ring_bot[0])
            else:
                phi_cap_closed = phi_cap
                I_ring_top_closed = I_ring_top
                I_ring_bot_closed = I_ring_bot

            # 3) Build a tiny annulus [R-dr, R] so phi-variation shows up
            dr = R * 0.01
            Rs = np.array([R-dr, R])
            Phi_c, Rg = np.meshgrid(phi_cap_closed, Rs, indexing='ij')
            X_c = Rg * np.cos(Phi_c)
            Y_c = Rg * np.sin(Phi_c)

            # 4) Color each quad by the outer-ring intensity
            I_top_grid = np.tile(I_ring_top_closed[:, None], (1, 2))
            I_bot_grid = np.tile(I_ring_bot_closed[:, None], (1, 2))
            face_t = plt.cm.viridis(norm(I_top_grid))
            face_b = plt.cm.viridis(norm(I_bot_grid))

            # Top rim
            Z_t = np.full_like(X_c, +R)
            ax.plot_surface(
                X_c, Y_c, Z_t,
                facecolors=face_t,
                rstride=1, cstride=1, antialiased=False, shade=False
            )

            # Bottom rim
            Z_b = np.full_like(X_c, -R)
            ax.plot_surface(
                X_c, Y_c, Z_b,
                facecolors=face_b,
                rstride=1, cstride=1, antialiased=False, shade=False
            )

            # Set view angle for this subplot
            ax.view_init(elev=elev, azim=azim)
            
            # Labels & aspect
            ax.set_title(f"{view_titles[i]}")
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_box_aspect([1, 1, (z.max()-z.min())/R])
        
        # Add a single colorbar for the entire figure
        cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
        cbar = fig.colorbar(mpl.cm.ScalarMappable(cmap='viridis', norm=norm),
                        cax=cax, label='Normalized Intensity')
        
        # Save the plot
        out = os.path.join(self.results_dir, f"{sanitize_filename(title)}.png")
        try:
            fig.tight_layout(rect=[0, 0.03, 0.9, 0.95])  # Make room for suptitle and colorbar
            print(f"-> Saving {out}")
            fig.savefig(out, dpi=300)
        except Exception as e:
            print(f"Error saving plot: {e}")
        finally:
            plt.close(fig)
    def scatter_3d(self, theta: np.ndarray, phi: np.ndarray,
                   intensity: np.ndarray,
                   title: str = "3d_spherical_lobe",
                   shrink: float = 0.0,
                   bump: float = 0.0):
        """
        3D spherical lobe: a nearly-unit sphere whose radius is
        R = shrink + bump * normalized_intensity, colored by intensity.
        Displays six canonical views with axes and equal aspect.
        """
        import numpy as np
        import os
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize
        from matplotlib import cm
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        # Sanitize title and prepare save path
        title_safe = sanitize_filename(title)
        save_path = os.path.join(self.results_dir, f"{title_safe}.png")

        # Convert inputs
        theta = np.asarray(theta)
        phi   = np.asarray(phi)
        I     = np.asarray(intensity)

        # Validate and mesh
        if I.ndim == 2 and I.shape == (theta.size, phi.size):
            Th, Ph = np.meshgrid(theta, phi, indexing='ij')
            I_norm  = I / np.max(I)
        else:
            raise ValueError(f"scatter_3d: expected intensity shape (len(theta),len(phi)), got {I.shape}")

        # Compute surface radius
        # R_surface = shrink + bump * I_norm
        R_surface = I_norm
        # lim = shrink + bump

        # Spherical→cartesian coords
        X = R_surface * np.sin(Th) * np.cos(Ph)
        Y = R_surface * np.sin(Th) * np.sin(Ph)
        Z = R_surface * np.cos(Th)

        # Colormap setup
        norm = Normalize(vmin=0.0, vmax=1.0)
        cmap = cm.viridis

        # Six canonical views
        views = [(30,45),(30,225),(0,0),(0,180),(90,0),(-90,0)]
        titles = ["Persp1","Persp2","Front","Back","Top","Bottom"]
        I_norm = np.ma.filled(I_norm, fill_value=0.0)
        # Plot
        fig = plt.figure(figsize=(18,12))
        
        #unmask using unmasked function
        
        for i, (el, az) in enumerate(views):
            ax = fig.add_subplot(2,3,i+1, projection='3d')
            surf = ax.plot_surface(
                X, Y, Z,
                facecolors=cmap(norm(I_norm)),
                rcount=theta.size, ccount=phi.size,
                linewidth=0, antialiased=False, shade=False
            )
            ax.view_init(elev=el, azim=az)
            # show axes and labels
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            # ax.set_xlim(-lim, lim)
            # ax.set_ylim(-lim, lim)
            # ax.set_zlim(-lim, lim)
            # equal aspect
            ax.set_box_aspect([1,1,1])

        # Shared colorbar
        cax = fig.add_axes([0.92,0.15,0.02,0.7])
        cb = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax)
        cb.set_label('Normalized Intensity')
        cb.ax.yaxis.set_tick_params(color='white')
        plt.setp(plt.getp(cb.ax.axes, 'yticklabels'))

        plt.tight_layout(rect=[0,0.03,0.9,0.95])
        fig.savefig(save_path, dpi=300)
        plt.close(fig)

  
class PlotPML(BasePlotter):
    """
    PlotPML — visualize 3 orthogonal slices (XY, XZ, YZ) of PML absorption.
    Designed to work with CalcPML3D objects.
    """
    def __init__(self, results_dir: str = None,
                 style: str = 'light', font_size: int = 18):
        super().__init__(results_dir, style, font_size)

    def visualize(self, pml_obj, force_cartesian=False) -> str:
        """
        Render |sx|, |sy|, |sz| on XY, XZ and YZ mid-planes with PML boundaries.
        
        Parameters:
        -----------
        pml_obj: Object with PML attributes
            Must have Nx, Ny, Nz, dx, dy, dz, geometry, and PML parameters
        force_cartesian: bool, optional
            If True, always draw Cartesian PML boundaries even for cylindrical geometry
        """
        # --- Input Validation ---
        required_attrs_base = ['Nx', 'Ny', 'Nz', 'dx', 'dy', 'dz', 'geometry',
                               'NXLO', 'NXHI', 'NYLO', 'NYHI', 'NZLO', 'NZHI']
        # R_phys is only needed for cylindrical geometry XY plot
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

        # --- Coordinates ---
        x = np.linspace(0, (pml_obj.Nx-1)*pml_obj.dx, pml_obj.Nx)
        y = np.linspace(0, (pml_obj.Ny-1)*pml_obj.dy, pml_obj.Ny)
        z = np.linspace(0, (pml_obj.Nz-1)*pml_obj.dz, pml_obj.Nz)

        # --- Central Indices and Coordinates ---
        mid_x_idx = pml_obj.Nx // 2
        mid_y_idx = pml_obj.Ny // 2
        mid_z_idx = pml_obj.Nz // 2
        mid_x = x[mid_x_idx]
        mid_y = y[mid_y_idx]
        mid_z = z[mid_z_idx]
        cx = 0.5 * (x[0] + x[-1])  # Center X coordinate
        cy = 0.5 * (y[0] + y[-1])  # Center Y coordinate

        # --- Compute Magnitudes ---
        sx_abs = np.abs(pml_obj.sx) if hasattr(pml_obj, 'sx') else np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz))
        sy_abs = np.abs(pml_obj.sy) if hasattr(pml_obj, 'sy') else np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz))
        sz_abs = np.abs(pml_obj.sz) if hasattr(pml_obj, 'sz') else np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz))

        # Ensure they are 3D if they were somehow created as 1D (fallback)
        if sx_abs.ndim != 3: sx_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz)) * sx_abs.mean()
        if sy_abs.ndim != 3: sy_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz)) * sy_abs.mean()
        if sz_abs.ndim != 3: sz_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz)) * sz_abs.mean()

        all_abs = np.concatenate([a.ravel() for a in [sx_abs, sy_abs, sz_abs]])
        vmin = all_abs.min()
        vmax = all_abs.max()
        # Adjust vmin/vmax to prevent issues if all values are the same (e.g., 1.0)
        if vmin == vmax:
            if vmax > 0:
                 vmin = vmax * 0.9
                 vmax = vmax * 1.1
            else:
                 vmax = vmin + 1

        # --- Setup Plot ---
        fig, axs = plt.subplots(1, 3, figsize=(18, 6))

        # --- Define Line Style for INNER boundary ---
        inner_boundary_color = 'k'
        inner_boundary_style = '--'
        inner_boundary_width = 1.5
        alpha = 0.9

        # --- Get boundary indices (not coordinates) ---
        # Use the exact number of PML grid cells for drawing boundaries
        x_lo_idx = pml_obj.NXLO
        x_hi_idx = pml_obj.Nx - pml_obj.NXHI - 1
        y_lo_idx = pml_obj.NYLO
        y_hi_idx = pml_obj.Ny - pml_obj.NYHI - 1
        z_lo_idx = pml_obj.NZLO
        z_hi_idx = pml_obj.Nz - pml_obj.NZHI - 1
        
        # Convert to physical coordinates
        x_pml_start = x[x_lo_idx] if x_lo_idx > 0 else None
        x_pml_end = x[x_hi_idx] if x_hi_idx < pml_obj.Nx - 1 else None
        y_pml_start = y[y_lo_idx] if y_lo_idx > 0 else None
        y_pml_end = y[y_hi_idx] if y_hi_idx < pml_obj.Ny - 1 else None
        z_pml_start = z[z_lo_idx] if z_lo_idx > 0 else None
        z_pml_end = z[z_hi_idx] if z_hi_idx < pml_obj.Nz - 1 else None

        # =================== Plot 1: XY at z = mid_z ===================
        plane_xy = sx_abs[:, :, mid_z_idx]
        ax = axs[0]
        im = ax.imshow(plane_xy.T, origin='lower',
                       extent=[x[0], x[-1], y[0], y[-1]],
                       cmap='viridis', vmin=vmin, vmax=vmax, aspect='equal', alpha=alpha)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"XY Plane at z = {mid_z:.2e} m")
        cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax, label="|s|")

        # Draw grid lines for visualization
        # Add grid lines at every 20% of the domain
        x_grid = np.linspace(x[0], x[-1], 6)[1:-1]  # 20%, 40%, 60%, 80%
        y_grid = np.linspace(y[0], y[-1], 6)[1:-1]
        
        for x_val in x_grid:
            ax.axvline(x=x_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)
        for y_val in y_grid:
            ax.axhline(y=y_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)

        # --- Draw XY Boundaries ---
        if is_cylindrical:
            # Draw cylindrical boundary
            if pml_obj.R_phys is not None:
                R_in = pml_obj.R_phys
                circ1 = Circle((cx, cy), R_in,
                               edgecolor=inner_boundary_color, facecolor='none',
                               linestyle=inner_boundary_style, linewidth=inner_boundary_width,
                               alpha=alpha)
                ax.add_patch(circ1)
                
        else:
            # Draw Cartesian boundaries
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
                

        # =================== Plot 2: XZ at y = mid_y ===================
        plane_xz_data = sz_abs
        plane_xz = plane_xz_data[:, mid_y_idx, :]
        ax = axs[1]
        im = ax.imshow(plane_xz.T, origin='lower',
                       extent=[x[0], x[-1], z[0], z[-1]],
                       cmap='viridis', vmin=vmin, vmax=vmax, aspect='auto', alpha=alpha)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("z (m)")
        ax.set_title(f"XZ Plane at y = {mid_y:.2e} m")
        cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax, label="|s|")

        # Add grid lines
        z_grid = np.linspace(z[0], z[-1], 6)[1:-1]
        for x_val in x_grid:
            ax.axvline(x=x_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)
        for z_val in z_grid:
            ax.axhline(y=z_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)

        # --- Draw XZ Boundaries ---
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

        # =================== Plot 3: YZ at x = mid_x ===================
        plane_yz_data = sz_abs
        plane_yz = plane_yz_data[mid_x_idx, :, :]
        ax = axs[2]
        im = ax.imshow(plane_yz.T, origin='lower',
                       extent=[y[0], y[-1], z[0], z[-1]],
                       cmap='viridis', vmin=vmin, vmax=vmax, aspect='auto', alpha=alpha)
        ax.set_xlabel("y (m)")
        ax.set_ylabel("z (m)")
        ax.set_title(f"YZ Plane at x = {mid_x:.2e} m")
        cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax, label="|s|")

        # Add grid lines
        for y_val in y_grid:
            ax.axvline(x=y_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)
        for z_val in z_grid:
            ax.axhline(y=z_val, color='k', linestyle=':', linewidth=0.5, alpha=0.5)

        # --- Draw YZ Boundaries ---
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

        # =================== Finalize ===================
        geom_str = pml_obj.geometry.capitalize()
        if force_cartesian and pml_obj.geometry.lower() != 'cartesian':
            filename = f"pml_absorption_{geom_str}_cart.png"
        else:
            filename = f"pml_absorption_{geom_str}.png"
            
        out = os.path.join(self.results_dir, filename)

        try:
            fig.tight_layout()
            fig.savefig(out, dpi=300, bbox_inches='tight')
            print(f"PML absorption plot saved to: {out}")
        except Exception as e:
            print(f"Error saving PML plot: {e}")
            out = None
        finally:
            plt.close(fig)
        return out
    
class DevicePlotter(BasePlotter):
    """
    Plot utility for drawing 3 orthogonal slices of permittivity (ε) on the device grid.
    """
    def __init__(self, results_dir: str = None,
                 style: str = 'light', font_size: int = 18):
        # ensure BasePlotter init is called directly to avoid super resolution issues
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

        fig, axs = plt.subplots(1, 3, figsize=(18, 6))

        # XY plane at z = mid
        slice_xy = np.real(eps[:, :, mid]).T
        vmin, vmax = slice_xy.min(), slice_xy.max()
        im0 = axs[0].imshow(slice_xy,
                            origin='lower',
                            extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]],
                            cmap='viridis', vmin=vmin, vmax=vmax)
        axs[0].set_title(f"ε @ z={zvals[mid]:.2e} m")
        axs[0].set_xlabel("x (m)")
        axs[0].set_ylabel("y (m)")
        cax0 = make_axes_locatable(axs[0]).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im0, cax=cax0, label='Re(ε)')

        # XZ plane at y = mid
        slice_xz = np.real(eps[:, Ny//2, :]).T
        vmin, vmax = slice_xz.min(), slice_xz.max()
        im1 = axs[1].imshow(slice_xz,
                            origin='lower',
                            extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]],
                            cmap='viridis', vmin=vmin, vmax=vmax)
        axs[1].set_title(f"ε @ y={yvals[Ny//2]:.2e} m")
        axs[1].set_xlabel("x (m)")
        axs[1].set_ylabel("z (m)")
        cax1 = make_axes_locatable(axs[1]).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im1, cax=cax1, label='Re(ε)')

        # YZ plane at x = mid
        slice_yz = np.real(eps[Nx//2, :, :]).T
        vmin, vmax = slice_yz.min(), slice_yz.max()
        im2 = axs[2].imshow(slice_yz,
                            origin='lower',
                            extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]],
                            cmap='viridis', vmin=vmin, vmax=vmax)
        axs[2].set_title(f"ε @ x={xvals[Nx//2]:.2e} m")
        axs[2].set_xlabel("y (m)")
        axs[2].set_ylabel("z (m)")
        cax2 = make_axes_locatable(axs[2]).append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im2, cax=cax2, label='Re(ε)')

        # fig.suptitle("Permittivity Slices (Real Part)", fontsize=self.font_size)
        plt.tight_layout()
        save_path = os.path.join(self.results_dir, sanitize_filename(title) + ".png")
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
        
   
# def compute_triad_vectors(theta_deg, phi_deg, pol_angle_deg=0.0):
#     """
#     Computes and returns the mutually orthogonal unit vectors (k̂, Ê, Ĥ)
#     for a Transverse Electro-Magnetic (TEM) plane wave.

#     k̂: Propagation direction vector.
#     Ê: Electric field direction vector.
#     Ĥ: Magnetic field direction vector.

#     These vectors satisfy:
#     1. Ê ⊥ k̂  (E-field is transverse)
#     2. Ĥ ⊥ k̂  (H-field is transverse)
#     3. Ê ⊥ Ĥ  (E and H fields are orthogonal)
#     4. ||k̂|| = ||Ê|| = ||Ĥ|| = 1 (Unit vectors)
#     5. (Ê, Ĥ, k̂) form a right-handed system (since Ĥ ~ k̂ × Ê, so k̂, Ê, Ĥ is also right-handed).

#     Parameters:
#       θ (theta_deg): Polar angle from +Z axis (0 to 180 degrees).
#       φ (phi_deg): Azimuthal angle from +X axis in the XY-plane (0 to 360 degrees).
#       α (pol_angle_deg): Polarization angle of the E-field in the transverse plane,
#                          measured from the primary transverse direction p₁.
#     """
#     # Convert angles from degrees to radians
#     θ, ϕ, α = map(np.deg2rad, (theta_deg, phi_deg, pol_angle_deg))

#     # 1. Calculate the propagation direction vector (k̂)
#     # Standard spherical to Cartesian conversion
#     k_hat_x = np.sin(θ) * np.cos(ϕ)
#     k_hat_y = np.sin(θ) * np.sin(ϕ)
#     k_hat_z = np.cos(θ)
#     k_hat = np.array([k_hat_x, k_hat_y, k_hat_z], dtype=float)

#     # Ensure k̂ is a unit vector (it should be by math, but normalize for precision)
#     k_norm = np.linalg.norm(k_hat)
#     if k_norm < 1e-12: # Avoid division by zero if k_hat is unexpectedly zero
#         # This case should ideally not be reached with valid theta, phi.
#         raise ValueError("k_hat magnitude is near zero.")
#     k_hat /= k_norm

#     # 2. Construct an orthonormal basis (p₁, p₂) for the plane transverse to k̂.
#     z_hat = np.array([0.0, 0.0, 1.0])
#     x_hat = np.array([1.0, 0.0, 0.0])

#     # Choose 'ref' = z_hat, unless k̂ is too close to z_hat, then choose 'ref' = x_hat.
#     # This ensures that k̂ × ref is not a zero vector.
#     # abs(dot_product) close to 1 means vectors are nearly collinear.
#     if abs(np.dot(k_hat, z_hat)) < 0.95: # If k̂ is not aligned with z_hat
#         ref = z_hat
#     else: # If k̂ is aligned or nearly aligned with z_hat
#         ref = x_hat

#     # Fallback: if the chosen 'ref' is *still* too collinear with k̂
#     if abs(np.dot(k_hat, ref)) > 0.99: # If ref is nearly collinear with k_hat
#         y_hat = np.array([0.0, 1.0, 0.0])
#         if abs(np.dot(k_hat, y_hat)) < 0.99: # Make sure y_hat itself isn't collinear
#              ref = y_hat
#         else: 
#              ref = np.array([0,1,0]) # Fallback to y_hat (original code's choice)
#              if abs(np.dot(k_hat, ref)) > 0.99: # If k_hat is y_hat, ref = x_hat works
#                  ref = x_hat

#     # p₁ is the first transverse vector, orthogonal to k̂.
#     # p₁ = k̂ × ref (normalized)
#     p1 = np.cross(k_hat, ref)
#     p1_norm = np.linalg.norm(p1)
#     if p1_norm < 1e-12:
#         raise ValueError("p1 magnitude is near zero. k̂ and ref might be collinear despite checks.")
#     p1 /= p1_norm

#     # p₂ is the second transverse vector, orthogonal to both k̂ and p₁.
#     # p₂ = k̂ × p₁ (normalized). (k̂, p₁, p₂) will form a right-handed orthonormal system.
#     p2 = np.cross(k_hat, p1)
#     p2_norm = np.linalg.norm(p2) # Should be 1 if k_hat, p1 are orthonormal. Normalize for safety.
#     if p2_norm < 1e-12:
#          raise ValueError("p2 magnitude is near zero.")
#     p2 /= p2_norm

#     # 3. Calculate the Electric Field direction vector (Ê)
#     E_hat_x = np.cos(α) * p1[0] + np.sin(α) * p2[0]
#     E_hat_y = np.cos(α) * p1[1] + np.sin(α) * p2[1]
#     E_hat_z = np.cos(α) * p1[2] + np.sin(α) * p2[2]
#     E_hat = np.array([E_hat_x, E_hat_y, E_hat_z], dtype=float)
#     H_hat = np.cross(k_hat, E_hat)
#     # H_hat is inherently a unit vector if k_hat and E_hat are orthonormal.
#     # Normalize for numerical precision.
#     H_norm = np.linalg.norm(H_hat)
#     if H_norm < 1e-12: # Should not happen if k_hat, E_hat are non-zero and not collinear
#         raise ValueError("H_hat magnitude is near zero.")
#     H_hat /= H_norm

#     # 5. Sanity checks - Assert the required orthogonality and unit vector properties.
#     atol = 1e-9 # Absolute tolerance for floating point comparisons

#     assert np.allclose(np.linalg.norm(k_hat), 1.0, atol=atol), f"k_hat is not a unit vector: {np.linalg.norm(k_hat)}"
#     assert np.allclose(np.linalg.norm(E_hat), 1.0, atol=atol), f"E_hat is not a unit vector: {np.linalg.norm(E_hat)}"
#     assert np.allclose(np.linalg.norm(H_hat), 1.0, atol=atol), f"H_hat is not a unit vector: {np.linalg.norm(H_hat)}"

#     assert np.allclose(np.dot(k_hat, E_hat), 0.0, atol=atol), f"k_hat is not orthogonal to E_hat. Dot product: {np.dot(k_hat, E_hat)}"
#     assert np.allclose(np.dot(k_hat, H_hat), 0.0, atol=atol), f"k_hat is not orthogonal to H_hat. Dot product: {np.dot(k_hat, H_hat)}"
#     assert np.allclose(np.dot(E_hat, H_hat), 0.0, atol=atol), f"E_hat is not orthogonal to H_hat. Dot product: {np.dot(E_hat, H_hat)}"

#     return k_hat, E_hat, H_hat


# def plot_em_wave_triad(
#         k_hat, E_hat, H_hat,
#         wavelength=1.0, length=2.0, n_points=300,
#         amp_ratio=0.5, phase_offset=0.0,
#         view_elev=20, view_azim=45,
#         title=None,
#         show_orthogonality=True,
#         pol_angle_deg=0.0,
#         theta_deg=0.0,
#         phi_deg=0.0
#     ):
#     """
#     Draw a 3-D TEM wave ensuring strict visualization of orthogonality.
#     Uses a completely different approach to visualize the triad.
#     """
#     PlotStyle.apply('light')

#     # 1) Verify / reconstruct perfect orthogonality
#     tol = 1e-12
#     if not (np.allclose(np.dot(k_hat, E_hat), 0, atol=tol) and
#             np.allclose(np.dot(k_hat, H_hat), 0, atol=tol) and
#             np.allclose(np.dot(E_hat, H_hat), 0, atol=tol)):
#         raise ValueError("Input vectors must be orthogonal")
#     k = k_hat.copy()
#     e = E_hat - np.dot(E_hat, k)*k
#     e /= np.linalg.norm(e)
#     h = np.cross(k, e)
#     h /= np.linalg.norm(h)

#     # 2) Set up figure + 3D axes
#     fig = plt.figure(figsize=(10,8))
#     ax  = fig.add_subplot(111, projection='3d')
#     ax.view_init(elev=view_elev, azim=view_azim)

#     # 3) Parameterize wave
#     s     = np.linspace(0, length, n_points)
#     phase = 2*np.pi*s/wavelength + phase_offset
#     E_amp = amp_ratio*wavelength * np.sin(phase)
#     H_amp = amp_ratio*wavelength * np.sin(phase)/3

#     origins = np.outer(s, k)
#     tips_E  = origins + E_amp[:,None]*e
#     tips_H  = origins + H_amp[:,None]*h

#     # 4) Plot the two field curves
#     ax.plot(*tips_E.T, 'r-', lw=2, label='E')
#     ax.plot(*tips_H.T, 'b-', lw=2, label='H')

#     # 5) Quivers
#     stride = max(1, n_points//15)
#     mask   = (np.abs(E_amp)+np.abs(H_amp))> amp_ratio*wavelength*0.1
#     for i in range(0, n_points, stride):
#         if not mask[i]:
#             continue
#         ax.quiver(*origins[i], *(tips_E[i]-origins[i]),
#                   color='r', lw=1.5, arrow_length_ratio=0.1)
#         ax.quiver(*origins[i], *(tips_H[i]-origins[i]),
#                   color='b', lw=1.5, arrow_length_ratio=0.1)

#     # 6) Propagation arrow + reference dashed lines
#     ax.quiver(0,0,0, *(k*length), color='k', lw=2.5, arrow_length_ratio=0.08)
#     ax.plot([0, e[0]*amp_ratio*wavelength],
#             [0, e[1]*amp_ratio*wavelength],
#             [0, e[2]*amp_ratio*wavelength],
#             'r--', lw=1, label='Ê')
#     ax.plot([0, h[0]*amp_ratio*wavelength],
#             [0, h[1]*amp_ratio*wavelength],
#             [0, h[2]*amp_ratio*wavelength],
#             'b--', lw=1, label='Ĥ')

#     # 7) Incident plane
#     plane_color = '#4285F4'
#     plane_legend = Patch(facecolor=plane_color, alpha=0.3, label='Incident Plane')
#     if show_orthogonality:
#         grid_pts = 15
#         size     = length*0.5
#         u = np.linspace(-size, size, grid_pts)
#         v = np.linspace(-size, size, grid_pts)
#         U, V = np.meshgrid(u, v)
#         Xp = U*e[0] + V*h[0]
#         Yp = U*e[1] + V*h[1]
#         Zp = U*e[2] + V*h[2]
#         ax.plot_surface(Xp, Yp, Zp,
#                         color=plane_color, alpha=0.2,
#                         edgecolor=plane_color, linewidth=0.2)

#     # 8) Compute uniform limits & ticks
#     all_pts = np.vstack([origins, tips_E, tips_H, [[0,0,0]], [k*length]])
#     mins = all_pts.min(axis=0)
#     maxs = all_pts.max(axis=0)
#     center = (mins+maxs)/2
#     span   = (maxs-mins).max()
#     lo = center - span/2
#     hi = center + span/2

#     ax.set_xlim(lo[0], hi[0])
#     ax.set_ylim(lo[1], hi[1])
#     ax.set_zlim(lo[2], hi[2])

#     # 9) identical tick positions on each axis
#     ticks = np.linspace(-span/2, span/2, 7)
#     ax.set_xticks(ticks + center[0])
#     ax.set_yticks(ticks + center[1])
#     ax.set_zticks(ticks + center[2])

#     # 10) Transparent panes + grids on all three faces
#     for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
#         axis.set_pane_color((1,1,1,0))
#     ax.grid(True)

#     # 11) Clean up tick labels & frame
#     ax.set_xticklabels([])
#     ax.set_yticklabels([])
#     ax.set_zticklabels([])
#     ax.tick_params(length=0)
#     ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')

#     # 12) Legend and title
#     handles, labels = ax.get_legend_handles_labels()
#     handles.append(plane_legend)
#     ax.legend(handles=handles, loc='lower right', bbox_to_anchor=(1.25,0.15),
#               framealpha=0.9, fontsize=10)

#     if title is None:
#         θ = np.degrees(np.arccos(np.clip(k[2],-1,1)))
#         φ = np.degrees(np.arctan2(k[1],k[0]))%360
#         title = f"θ{θ:.0f}_φ{φ:.0f}_pol0"
#     ax.set_title(title)

#     # 13) Save with transparent background
#     fig.patch.set_alpha(0.0)
#     ax.patch.set_alpha(0.0)
#     fn = title.replace(' ', '_')
#     fig.savefig(os.path.join("results", fn+'.png'), dpi=400)
#     plt.close(fig)

#     return k, e, h


# def plot_incident_triad(
#     theta_deg, phi_deg, pol_angle_deg=0.0,
#     scale=1.0, title=None, results_dir="results",
#     view_angles=None, arc_resolution=100
# ):
#     """
#     Plot the E–H–k triad for an incident plane wave from multiple
#     camera views, with colored θ, φ, α arcs, a shared legend,
#     and selective tick‐label removal.
    
#     Robustly handles edge cases where vectors might be parallel.
#     """
#     os.makedirs(results_dir, exist_ok=True)
#     PlotStyle.apply('light')
#     if view_angles is None:
#         view_angles = [
#             (20,  30),
#             (20, 150),
#             (80,  45),
#             (0,   0 ),
#         ]
#     n = len(view_angles)

#     # convert to radians
#     θ = np.deg2rad(theta_deg)
#     ϕ = np.deg2rad(phi_deg)
#     α = np.deg2rad(pol_angle_deg)

#     # unit‐vectors
#     z_hat = np.array([0, 0, 1], float)
#     x_hat = np.array([1, 0, 0], float)
#     y_hat = np.array([0, 1, 0], float)

#     # compute k̂
#     k = np.array([
#         np.sin(θ)*np.cos(ϕ),
#         np.sin(θ)*np.sin(ϕ),
#         np.cos(θ)
#     ])
#     k_hat = k / np.linalg.norm(k)

#     # *** IMPROVED: basis for plane of incidence that handles edge cases ***
#     # First, get v_plane as projection of k onto XY-plane
#     v_plane = np.array([k_hat[0], k_hat[1], 0.0])
#     v_plane_norm = np.linalg.norm(v_plane)
    
#     # Handle special cases: if k is along Z-axis, use X-axis as reference
#     if v_plane_norm < 1e-8:
#         v_plane = x_hat.copy()
#     else:
#         v_plane = v_plane / v_plane_norm

#     fig = plt.figure(figsize=(10*n, 10))
#     for i, (elev, azim) in enumerate(view_angles, start=1):
#         ax = fig.add_subplot(1, n, i, projection='3d')
#         ax.view_init(elev=elev, azim=azim)
#         O = np.zeros(3)

#         # Draw plane of incidence as a translucent rectangle
#         plane_radius = scale * 1.2
#         p1 = v_plane * plane_radius
#         p2 = z_hat * plane_radius

#         # ─── IMPROVED TRIAD CALCULATION ───────────────────────
#         # Calculate E and H vectors using more robust methods
        
#         # Get reference vector that is definitely not parallel to k_hat
#         # Choose between z_hat, x_hat, and y_hat based on which one is most orthogonal to k_hat
#         dot_products = [abs(np.dot(k_hat, v)) for v in [z_hat, x_hat, y_hat]]
#         ref_idx = np.argmin(dot_products)
#         ref = [z_hat, x_hat, y_hat][ref_idx]
        
#         # First transverse basis vector - always well-defined now
#         p1_pol = np.cross(k_hat, ref)
#         p1_pol = p1_pol / np.linalg.norm(p1_pol)
        
#         # Second transverse basis vector - perpendicular to both k_hat and p1_pol
#         p2_pol = np.cross(k_hat, p1_pol)
#         p2_pol = p2_pol / np.linalg.norm(p2_pol)
        
#         # Calculate E and H
#         E_hat = np.cos(α) * p1_pol + np.sin(α) * p2_pol
#         H_hat = np.cross(k_hat, E_hat)
#         H_hat = H_hat / np.linalg.norm(H_hat)

#         # Draw the three arrows
#         ax.quiver(*O, *(k_hat*scale), color='k', lw=2, arrow_length_ratio=0.1)
#         ax.quiver(*O, *(E_hat*scale), color='r', lw=2, arrow_length_ratio=0.1)
#         ax.quiver(*O, *(H_hat*scale), color='b', lw=2, arrow_length_ratio=0.1)

#         # Label the tips
#         ax.text(*(k_hat*scale*1.1), 'k', color='k')
#         ax.text(*(E_hat*scale*1.1), 'E', color='r')
#         ax.text(*(H_hat*scale*1.1), 'H', color='b')

#         # ─── IMPROVED θ‐arc CALCULATION ───────────────────────
#         # Properly calculate arc for theta
#         if abs(np.sin(θ)) < 1e-8:
#             # Edge case: θ close to 0 or 180 degrees
#             # Use v_plane as the reference direction for theta arc
#             arc_ref = v_plane
#         else:
#             # Normal case: project k onto xy-plane for theta arc reference
#             arc_ref = np.array([k_hat[0], k_hat[1], 0.0])
#             arc_ref = arc_ref / np.linalg.norm(arc_ref)
            
#         t = np.linspace(0, θ, arc_resolution)
#         arcθ = np.zeros((len(t), 3))
        
#         for j, angle in enumerate(t):
#             # Rotate from z_hat toward k_hat direction
#             arcθ[j] = np.cos(angle) * z_hat + np.sin(angle) * arc_ref
        
#         arcθ *= scale  # Scale to proper radius
        
#         # Draw theta arc
#         ax.plot(arcθ[:,0], arcθ[:,1], arcθ[:,2], color='orange', linestyle='--', lw=2.5)
        
#         # Position the theta label
#         if len(t) >= 2:
#             midθ = arcθ[arc_resolution//2]
#             ax.text(*midθ*1.05, r'$\theta$', color='orange')

#         # ─── φ‐arc (unchanged) ──────────────────────────────
#         phi_radius = np.linalg.norm([k_hat[0], k_hat[1]]) * scale
#         if phi_radius > 1e-8:  # Only draw if we're not along z-axis
#             t2 = np.linspace(0, ϕ, arc_resolution)
#             arcφ = np.vstack([
#                 np.cos(t2)*phi_radius,
#                 np.sin(t2)*phi_radius,
#                 np.zeros_like(t2)
#             ]).T
#             ax.plot(arcφ[:,0], arcφ[:,1], arcφ[:,2], color='yellow', linestyle='--', lw=2.5)
#             if len(t2) >= 2:
#                 midφ = arcφ[arc_resolution//2]
#                 ax.text(*midφ*1.05, r'$\phi$', color='yellow')

#         # ─── α‐arc (polarization angle) ───────────────────────
#         t3 = np.linspace(0, α, arc_resolution)
#         # Create polarization angle arc in the plane perpendicular to k
#         arcα = (np.outer(np.cos(t3), p1_pol) + np.outer(np.sin(t3), p2_pol)) * scale
#         # Offset it slightly along k to make it visible
#         arcα += np.outer(np.ones_like(t3), k_hat*0.15*scale)
#         ax.plot(arcα[:,0], arcα[:,1], arcα[:,2], color='purple', linestyle='--', lw=2.5)
#         if len(t3) >= 2:
#             midα = arcα[arc_resolution//2]
#             ax.text(*midα*1.05, r'$\alpha$', color='purple')

#         # ─── axes limits & labels ───────────────────────
#         m = scale*1.3
#         ax.set_xlim(-m, m); ax.set_ylim(-m, m); ax.set_zlim(-m, m)
#         ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')

#         # ─── remove tick‐labels on specific views ───
#         if i == 2:  # second subplot: drop Z ticks
#             ax.set_zticks([])
#         if i == 3:  # third subplot: drop X ticks
#             ax.set_xticks([])

#     # ─── shared legend ─────────────────────────────
#     legend_handles = [
#         Line2D([0],[0], color='r', lw=2, label='E'),
#         Line2D([0],[0], color='b', lw=2, label='H'),
#         Line2D([0],[0], color='k', lw=2, label='k'),
#         Line2D([0],[0], color='orange', lw=1.5, linestyle='--', label=r'$\theta$'),
#         Line2D([0],[0], color='yellow', lw=1.5, linestyle='--', label=r'$\phi$'),
#         Line2D([0],[0], color='purple', lw=1.5, linestyle='--', label=r'$\alpha$'),
#     ]
#     fig.legend(
#         handles=legend_handles,
#         loc='lower right',
#         ncol=6,
#         frameon=False
#     )

#     plt.tight_layout(pad=0.5, rect=[0, 0.03, 1, 0.95])
#     fn = (title.replace('°','deg').replace(':','').replace(' ','_')
#           if title else f"θ{theta_deg}_φ{phi_deg}_pol{pol_angle_deg}")
#     outpath = os.path.join(results_dir, f"triad_{fn}_multi.png")
#     fig.savefig(outpath, dpi=300)
#     plt.close(fig)
    
#     # Also plot the EM wave visualization
#     # First compute the vectors using robust methods
#     k_hat_EM, E_hat_EM, H_hat_EM = compute_triad_vectors(theta_deg, phi_deg, pol_angle_deg)
#     plot_em_wave_triad(k_hat_EM, E_hat_EM, H_hat_EM, title=title, show_orthogonality=True,
#                        pol_angle_deg=pol_angle_deg, theta_deg=theta_deg, phi_deg=phi_deg)
    
#     # Return the computed vectors for potential use elsewhere
#     return k_hat, E_hat, H_hat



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
    
    Parameters:
    -----------
    Ex, Ey, Ez : 3D complex arrays
        The three components of the electric field
    xvals, yvals, zvals : 1D arrays
        Spatial coordinates
    pml_x_lo, pml_x_hi, etc. : int
        PML boundary indices
    cmap : str
        Colormap name
    title : str
        Plot title
    x_slice, y_slice, z_slice : float or None
        Specific slice positions (if None, closest to 0 is used)
    pml_geometry : str
        'cartesian', 'cylindrical', or 'spherical'
    BC : tuple
        Boundary conditions (0 for PML, 1 for other)
    alpha : float
        Transparency level
    font_size : int
        Font size for text
    save_path : str or None
        Path to save the figure (if None, uses self.results_dir)
    same_scale : bool
        Whether to use the same color scale for all slices
    plot_type : str
        'intensity', 'magnitude', 'real', 'vector', or 'components'
    """
    
    Nx, Ny, Nz = Ex.shape
    
    # Default slices near 0
    def find_slice_index(vals, target=None):
        if target is None:
            return np.argmin(np.abs(vals))
        return np.argmin(np.abs(vals - target))
    
    ix0 = find_slice_index(xvals, x_slice)
    iy0 = find_slice_index(yvals, y_slice)
    iz0 = find_slice_index(zvals, z_slice)
    
    # Prepare field data based on plot_type
    if plot_type == 'intensity':
        # |E|² intensity
        field_data = np.abs(Ex)**2 + np.abs(Ey)**2 + np.abs(Ez)**2
        plot_title = "Field Intensity |E|²"
        
    elif plot_type == 'magnitude':
        # |E| magnitude
        field_data = np.sqrt(np.abs(Ex)**2 + np.abs(Ey)**2 + np.abs(Ez)**2)
        plot_title = "Field Magnitude |E|"
        
    elif plot_type == 'real':
        # Just the real part of one component (similar to original function)
        field_data = np.real(Ex)
        plot_title = "Real(Ex) Component"
        
    elif plot_type == 'components':
        # We'll handle this special case separately below
        plot_title = "Field Components"
        
    elif plot_type == 'vector':
        # We'll handle this special case separately below
        plot_title = "Vector Field"
    else:
        # Default to intensity
        field_data = np.abs(Ex)**2 + np.abs(Ey)**2 + np.abs(Ez)**2
        plot_title = "Field Intensity |E|²"
    
    # If not using 'components' or 'vector', extract slices as before but with the chosen field representation
    if plot_type not in ['components', 'vector']:
        # Extract slices
        slice_xy = field_data[:, :, iz0].T  # shape = (Ny, Nx)
        slice_xz = field_data[:, iy0, :].T  # shape = (Nz, Nx)
        slice_yz = field_data[ix0, :, :].T  # shape = (Nz, Ny)
        
        # Compute overall min/max if using same scale
        if same_scale:
            vmin = min(np.min(slice_xy), np.min(slice_xz), np.min(slice_yz))
            vmax = max(np.max(slice_xy), np.max(slice_xz), np.max(slice_yz))
        
        # Create figure for 3 slices
        fig, axs = plt.subplots(1, 3, figsize=(18, 6))
        
        # Helper function to compute value range ignoring PML
        def compute_slice_vlims_2d(slice_data, x_lo, x_hi, y_lo, y_hi):
            # Extract the non-PML region
            non_pml_data = slice_data[y_lo:-(y_hi+1) if y_hi > 0 else None, 
                                     x_lo:-(x_hi+1) if x_hi > 0 else None]
            return np.min(non_pml_data), np.max(non_pml_data)
            
        # 1) XY slice
        ax_xy = axs[0]
        if not same_scale:
            vmin_xy, vmax_xy = compute_slice_vlims_2d(slice_xy,
                                                     pml_x_lo, pml_x_hi,
                                                     pml_y_lo, pml_y_hi)
        else:
            vmin_xy, vmax_xy = vmin, vmax
            
        im0 = ax_xy.imshow(slice_xy, origin='lower', cmap=cmap,
                         vmin=vmin_xy, vmax=vmax_xy, alpha=alpha,
                         extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]])
        ax_xy.set_title(f"{plot_title}\nZ = {zvals[iz0]:.2e}", fontsize=font_size)
        ax_xy.set_xlabel("x (m)", fontsize=font_size)
        ax_xy.set_ylabel("y (m)", fontsize=font_size)
        divider0 = make_axes_locatable(ax_xy)
        cax0 = divider0.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im0, cax=cax0)
        
        # Draw PML boundaries in XY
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
            circ = Circle((center_x, center_y), r_boundary,
                        edgecolor='k', facecolor='none', linestyle='--', linewidth=2, alpha=alpha)
            ax_xy.add_patch(circ)
            
        # 2) XZ slice
        if not same_scale:
            vmin_xz, vmax_xz = compute_slice_vlims_2d(slice_xz,
                                                     pml_x_lo, pml_x_hi,
                                                     pml_z_lo, pml_z_hi)
        else:
            vmin_xz, vmax_xz = vmin, vmax
            
        ax_xz = axs[1]
        im1 = ax_xz.imshow(slice_xz, origin='lower', cmap=cmap,
                         vmin=vmin_xz, vmax=vmax_xz, alpha=alpha,
                         extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]])
        ax_xz.set_title(f"Y = {yvals[iy0]:.2e}", fontsize=font_size)
        ax_xz.set_xlabel("x (m)", fontsize=font_size)
        ax_xz.set_ylabel("z (m)", fontsize=font_size)
        divider1 = make_axes_locatable(ax_xz)
        cax1 = divider1.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im1, cax=cax1)
        
        # Draw PML boundaries in XZ
        if BC[0] == 0:
            ax_xz.axvline(xvals[pml_x_lo], color='k', linestyle='--', alpha=alpha)
            ax_xz.axvline(xvals[-(pml_x_hi+1)], color='k', linestyle='--', alpha=alpha)
        if BC[2] == 0:
            ax_xz.axhline(zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
            ax_xz.axhline(zvals[-(pml_z_hi+1)], color='k', linestyle='--', alpha=alpha)
            
        # 3) YZ slice
        if not same_scale:
            vmin_yz, vmax_yz = compute_slice_vlims_2d(slice_yz,
                                                     pml_y_lo, pml_y_hi,
                                                     pml_z_lo, pml_z_hi)
        else:
            vmin_yz, vmax_yz = vmin, vmax
            
        ax_yz = axs[2]
        im2 = ax_yz.imshow(slice_yz, origin='lower', cmap=cmap,
                         vmin=vmin_yz, vmax=vmax_yz, alpha=alpha,
                         extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]])
        ax_yz.set_title(f"X = {xvals[ix0]:.2e}", fontsize=font_size)
        ax_yz.set_xlabel("y (m)", fontsize=font_size)
        ax_yz.set_ylabel("z (m)", fontsize=font_size)
        divider2 = make_axes_locatable(ax_yz)
        cax2 = divider2.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im2, cax=cax2)
        
        # Draw PML boundaries in YZ
        if BC[1] == 0:
            ax_yz.axvline(yvals[pml_y_lo], color='k', linestyle='--', alpha=alpha)
            ax_yz.axvline(yvals[-(pml_y_hi+1)], color='k', linestyle='--', alpha=alpha)
        if BC[2] == 0:
            ax_yz.axhline(zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
            ax_yz.axhline(zvals[-(pml_z_hi+1)], color='k', linestyle='--', alpha=alpha)
    
    # Special case: Plot all components
    elif plot_type == 'components':
        field_components = [Ex, Ey, Ez]
        component_names = ['Ex', 'Ey', 'Ez']
        
        # Create a 3x3 figure (3 rows for components, 3 columns for slices)
        fig, axs = plt.subplots(3, 3, figsize=(18, 15))
        
        for comp_idx, (field, name) in enumerate(zip(field_components, component_names)):
            # Extract slices for this component
            comp_slice_xy = np.abs(field[:, :, iz0]).T  # Magnitude
            comp_slice_xz = np.abs(field[:, iy0, :]).T
            comp_slice_yz = np.abs(field[ix0, :, :]).T
            
            # Row of plots for this component
            row_axs = axs[comp_idx]
            
            # XY slice for this component
            row_axs[0].imshow(comp_slice_xy, origin='lower', cmap=cmap,
                             extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]])
            row_axs[0].set_title(f"{name} at Z = {zvals[iz0]:.2e}")
            row_axs[0].set_xlabel("x (m)")
            row_axs[0].set_ylabel("y (m)")
            
            # XZ slice for this component
            row_axs[1].imshow(comp_slice_xz, origin='lower', cmap=cmap,
                             extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]])
            row_axs[1].set_title(f"{name} at Y = {yvals[iy0]:.2e}")
            row_axs[1].set_xlabel("x (m)")
            row_axs[1].set_ylabel("z (m)")
            
            # YZ slice for this component
            row_axs[2].imshow(comp_slice_yz, origin='lower', cmap=cmap,
                             extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]])
            row_axs[2].set_title(f"{name} at X = {xvals[ix0]:.2e}")
            row_axs[2].set_xlabel("y (m)")
            row_axs[2].set_ylabel("z (m)")
            
            # Add PML boundaries to each plot in this row
            for ax in row_axs:
                # Add appropriate boundaries based on which slice
                if ax == row_axs[0]:  # XY slice
                    if BC[0] == 0:
                        ax.axvline(xvals[pml_x_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axvline(xvals[-(pml_x_hi+1)], color='k', linestyle='--', alpha=alpha)
                    if BC[1] == 0:
                        ax.axhline(yvals[pml_y_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axhline(yvals[-(pml_y_hi+1)], color='k', linestyle='--', alpha=alpha)
                elif ax == row_axs[1]:  # XZ slice
                    if BC[0] == 0:
                        ax.axvline(xvals[pml_x_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axvline(xvals[-(pml_x_hi+1)], color='k', linestyle='--', alpha=alpha)
                    if BC[2] == 0:
                        ax.axhline(zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axhline(zvals[-(pml_z_hi+1)], color='k', linestyle='--', alpha=alpha)
                elif ax == row_axs[2]:  # YZ slice
                    if BC[1] == 0:
                        ax.axvline(yvals[pml_y_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axvline(yvals[-(pml_y_hi+1)], color='k', linestyle='--', alpha=alpha)
                    if BC[2] == 0:
                        ax.axhline(zvals[pml_z_lo], color='k', linestyle='--', alpha=alpha)
                        ax.axhline(zvals[-(pml_z_hi+1)], color='k', linestyle='--', alpha=alpha)
    
    # Special case: Vector field plots
    elif plot_type == 'vector':
        # Create a 1x3 figure for the three slice planes
        fig, axs = plt.subplots(1, 3, figsize=(18, 6))
        
        # For vector plot, we need to subsample to avoid overcrowding
        # Skip every N points for vector display
        skip = max(1, min(Nx, Ny, Nz) // 20)
        
        # XY slice (vectors will have x,y components)
        Ex_xy = Ex[:, :, iz0]
        Ey_xy = Ey[:, :, iz0]
        
        # Create coordinate meshgrids for quiver plot
        X, Y = np.meshgrid(xvals, yvals, indexing='ij')
        
        # Calculate field magnitude for color mapping
        E_mag_xy = np.sqrt(np.abs(Ex_xy)**2 + np.abs(Ey_xy)**2)
        
        # Normalize for directional quiver plot
        with np.errstate(divide='ignore', invalid='ignore'):
            Ex_norm = np.real(Ex_xy) / E_mag_xy
            Ey_norm = np.real(Ey_xy) / E_mag_xy
            
            # Replace NaNs with 0
            Ex_norm = np.nan_to_num(Ex_norm)
            Ey_norm = np.nan_to_num(Ey_norm)
        
        # Plot background intensity
        im0 = axs[0].imshow(E_mag_xy.T, origin='lower', cmap='viridis', 
                          extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]])
        
        # Add vector overlay
        axs[0].quiver(X[::skip, ::skip], Y[::skip, ::skip].T, 
                     Ex_norm[::skip, ::skip].T, Ey_norm[::skip, ::skip].T,
                     scale=20, color='w', alpha=0.7)
        
        axs[0].set_title(f"XY Plane at Z = {zvals[iz0]:.2e}")
        axs[0].set_xlabel("x (m)")
        axs[0].set_ylabel("y (m)")
        
        # Add colorbar
        divider0 = make_axes_locatable(axs[0])
        cax0 = divider0.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im0, cax=cax0, label="Field Magnitude")
        
        # XZ slice (vectors will have x,z components)
        Ex_xz = Ex[:, iy0, :]
        Ez_xz = Ez[:, iy0, :]
        
        # Create coordinate meshgrids
        X, Z = np.meshgrid(xvals, zvals, indexing='ij')
        
        # Calculate field magnitude
        E_mag_xz = np.sqrt(np.abs(Ex_xz)**2 + np.abs(Ez_xz)**2)
        
        # Normalize for directional quiver plot
        with np.errstate(divide='ignore', invalid='ignore'):
            Ex_norm = np.real(Ex_xz) / E_mag_xz
            Ez_norm = np.real(Ez_xz) / E_mag_xz
            
            # Replace NaNs with 0
            Ex_norm = np.nan_to_num(Ex_norm)
            Ez_norm = np.nan_to_num(Ez_norm)
        
        # Plot background intensity
        im1 = axs[1].imshow(E_mag_xz.T, origin='lower', cmap='viridis', 
                          extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]])
        
        # Add vector overlay
        axs[1].quiver(X[::skip, ::skip], Z[::skip, ::skip].T, 
                     Ex_norm[::skip, ::skip].T, Ez_norm[::skip, ::skip].T,
                     scale=20, color='w', alpha=0.7)
        
        axs[1].set_title(f"XZ Plane at Y = {yvals[iy0]:.2e}")
        axs[1].set_xlabel("x (m)")
        axs[1].set_ylabel("z (m)")
        
        # Add colorbar
        divider1 = make_axes_locatable(axs[1])
        cax1 = divider1.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im1, cax=cax1, label="Field Magnitude")
        
        # YZ slice (vectors will have y,z components)
        Ey_yz = Ey[ix0, :, :]
        Ez_yz = Ez[ix0, :, :]
        
        # Create coordinate meshgrids
        Y, Z = np.meshgrid(yvals, zvals, indexing='ij')
        
        # Calculate field magnitude
        E_mag_yz = np.sqrt(np.abs(Ey_yz)**2 + np.abs(Ez_yz)**2)
        
        # Normalize for directional quiver plot
        with np.errstate(divide='ignore', invalid='ignore'):
            Ey_norm = np.real(Ey_yz) / E_mag_yz
            Ez_norm = np.real(Ez_yz) / E_mag_yz
            
            # Replace NaNs with 0
            Ey_norm = np.nan_to_num(Ey_norm)
            Ez_norm = np.nan_to_num(Ez_norm)
        
        # Plot background intensity
        im2 = axs[2].imshow(E_mag_yz.T, origin='lower', cmap='viridis', 
                          extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]])
        
        # Add vector overlay
        axs[2].quiver(Y[::skip, ::skip], Z[::skip, ::skip].T, 
                     Ey_norm[::skip, ::skip].T, Ez_norm[::skip, ::skip].T,
                     scale=20, color='w', alpha=0.7)
        
        axs[2].set_title(f"YZ Plane at X = {xvals[ix0]:.2e}")
        axs[2].set_xlabel("y (m)")
        axs[2].set_ylabel("z (m)")
        
        # Add colorbar
        divider2 = make_axes_locatable(axs[2])
        cax2 = divider2.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im2, cax=cax2, label="Field Magnitude")
    
    # Set overall title and adjust layout
    # fig.suptitle(f"{title}", fontsize=font_size+2)
    plt.tight_layout()
    
    # Save the figure
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        # Use default path based on title
        results_dir = os.getcwd()
        if hasattr(plt, 'results_dir'):
            results_dir = plt.results_dir
        elif 'results_dir' in globals():
            results_dir = globals()['results_dir']
        
        save_path = os.path.join(results_dir, f"{title.replace(' ', '_')}_{plot_type}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig, axs

def create_standardized_views(ax, elev, azim, hide_ticks=True):
    """
    Set up standardized views for 3D axes with proper tick label handling.
    
    Parameters:
    -----------
    ax : matplotlib.axes.Axes
        The 3D axis to configure
    elev, azim : float
        Elevation and azimuth angles for the view
    hide_ticks : bool
        Whether to hide tick labels on axes pointing into/out of the screen
    """
    # Set the view angle
    ax.view_init(elev=elev, azim=azim)
    
    # Set labels
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    # Hide tick labels based on viewing angle
    if hide_ticks:
        # For front view (looking along y-axis), hide y-ticks
        if abs(azim % 360) < 10 or abs(azim % 360 - 180) < 10:
            ax.set_yticklabels([])
        
        # For side view (looking along x-axis), hide x-ticks
        if abs(azim % 360 - 90) < 10 or abs(azim % 360 - 270) < 10:
            ax.set_xticklabels([])
            
        # For top/bottom view, hide z-ticks
        if abs(elev % 360 - 90) < 10 or abs(elev % 360 - 270) < 10:
            ax.set_zticklabels([])
def plot_combined_pml_epsilon(pml_obj, epsilon, xvals, yvals, zvals, results_dir=None, title="combined_pml_epsilon"):
    """
    Creates a combined visualization of PML and epsilon on three orthogonal slices.
    Uses different colormaps to distinguish between PML regions (viridis) and 
    permittivity values in the computational domain (plasma).
    
    Parameters:
    -----------
    pml_obj : PML object
        Contains the PML absorption values and boundary definitions
    epsilon : 3D array
        The permittivity data
    xvals, yvals, zvals : 1D arrays
        Spatial coordinates
    results_dir : str or None
        Directory to save results
    title : str
        Title for the plot
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    from matplotlib.patches import Circle
    import os
    
    # Ensure results directory exists
    if results_dir is None:
        results_dir = os.getcwd()
    os.makedirs(results_dir, exist_ok=True)
    
    # Extract PML data
    if hasattr(pml_obj, 'sx'):
        sx_abs = np.abs(pml_obj.sx)
    else:
        sx_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz))
    
    if hasattr(pml_obj, 'sy'):
        sy_abs = np.abs(pml_obj.sy)
    else:
        sy_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz))
        
    if hasattr(pml_obj, 'sz'):
        sz_abs = np.abs(pml_obj.sz)
    else:
        sz_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz))
    
    # Ensure 3D shape
    if sx_abs.ndim != 3: sx_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz)) * sx_abs.mean()
    if sy_abs.ndim != 3: sy_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz)) * sy_abs.mean()
    if sz_abs.ndim != 3: sz_abs = np.ones((pml_obj.Nx, pml_obj.Ny, pml_obj.Nz)) * sz_abs.mean()
    
    # Create combined PML data (max of the components)
    pml_data = np.maximum.reduce([sx_abs, sy_abs, sz_abs])
    
    # Extract epsilon data (real part)
    eps_data = np.real(epsilon)
    
    # Get PML boundary indices
    x_lo_idx = pml_obj.NXLO
    x_hi_idx = pml_obj.Nx - pml_obj.NXHI - 1
    y_lo_idx = pml_obj.NYLO
    y_hi_idx = pml_obj.Ny - pml_obj.NYHI - 1
    z_lo_idx = pml_obj.NZLO
    z_hi_idx = pml_obj.Nz - pml_obj.NZHI - 1
    
    # PML threshold - values above this are considered PML regions
    pml_threshold = 1.05  # Slightly above 1 to account for numerical precision
    
    # Create PML masks for each slice
    def create_pml_mask(slice_data):
        return slice_data > pml_threshold
    
    # Get middle slice indices
    mid_x_idx = pml_obj.Nx // 2
    mid_y_idx = pml_obj.Ny // 2
    mid_z_idx = pml_obj.Nz // 2
    
    # Extract slices
    # PML data
    pml_xy = pml_data[:, :, mid_z_idx].T
    pml_xz = pml_data[:, mid_y_idx, :].T
    pml_yz = pml_data[mid_x_idx, :, :].T
    
    # Epsilon data
    eps_xy = eps_data[:, :, mid_z_idx].T
    eps_xz = eps_data[:, mid_y_idx, :].T
    eps_yz = eps_data[mid_x_idx, :, :].T
    
    # Create masks
    mask_xy = create_pml_mask(pml_xy)
    mask_xz = create_pml_mask(pml_xz)
    mask_yz = create_pml_mask(pml_yz)
    
    # Setup figure
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    
    # pml_cmap = plt.cm.magma
    # eps_cmap = plt.cm.plasma

    pml_cmap = plt.cm.plasma
    eps_cmap = plt.cm.cividis
    
    # Find global min/max for epsilon (for consistent colorbar)
    eps_min = min(np.min(eps_xy), np.min(eps_xz), np.min(eps_yz))
    eps_max = max(np.max(eps_xy), np.max(eps_xz), np.max(eps_yz))
    
    # Find global min/max for PML
    pml_all = np.concatenate([pml_xy.flatten(), pml_xz.flatten(), pml_yz.flatten()])
    pml_min = np.min(pml_all)
    pml_max = np.max(pml_all)
    
    # Adjust ranges to prevent issues if all values are the same
    # if eps_min == eps_max:
    #     eps_min = eps_max * 0.9
    #     eps_max = eps_max * 1.1
    # if pml_min == pml_max:
    #     if pml_max > 0:
    #         pml_min = pml_max * 0.9
    #         pml_max = pml_max * 1.1
    #     else:
    #         pml_max = pml_min + 1
    
    # Normalize the data
    # eps_norm = Normalize(vmin=eps_min, vmax=eps_max)
    eps_norm = Normalize(vmin=1, vmax=eps_max)
    pml_norm = Normalize(vmin=pml_min, vmax=pml_max)
    
    # Process each orthogonal slice
    for i, (ax, pml_slice, eps_slice, mask, x_extent, y_extent, x_label, y_label, title_prefix) in enumerate([
        (axs[0], pml_xy, eps_xy, mask_xy, 
         [xvals[0], xvals[-1]], [yvals[0], yvals[-1]], 
         "x (m)", "y (m)", f"XY Plane at z = {zvals[mid_z_idx]:.2e}"),
        (axs[1], pml_xz, eps_xz, mask_xz, 
         [xvals[0], xvals[-1]], [zvals[0], zvals[-1]], 
         "x (m)", "z (m)", f"XZ Plane at y = {yvals[mid_y_idx]:.2e}"),
        (axs[2], pml_yz, eps_yz, mask_yz, 
         [yvals[0], yvals[-1]], [zvals[0], zvals[-1]], 
         "y (m)", "z (m)", f"YZ Plane at x = {xvals[mid_x_idx]:.2e}")
    ]):
        # Create a blank RGBA array
        h, w = eps_slice.shape
        rgb_slice = np.zeros((h, w, 4))
        
        # Fill non-PML regions with epsilon data
        non_pml_mask = ~mask
        rgb_slice[non_pml_mask] = eps_cmap(eps_norm(eps_slice[non_pml_mask]))
        
        # Fill PML regions with PML data
        rgb_slice[mask] = pml_cmap(pml_norm(pml_slice[mask]))
        
        # Plot the combined image
        ax.imshow(rgb_slice, origin='lower', extent=x_extent + y_extent)
        ax.set_title(title_prefix)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        
        # Draw PML boundaries based on geometry
        is_cylindrical = pml_obj.geometry.lower() == 'cylindrical'
        is_spherical = pml_obj.geometry.lower() == 'spherical'
        
        if i == 0 and (is_cylindrical or is_spherical):  # XY slice with circular boundary
            if hasattr(pml_obj, 'R_phys'):
                R_in = pml_obj.R_phys
                center_x = (xvals[0] + xvals[-1]) / 2.0
                center_y = (yvals[0] + yvals[-1]) / 2.0
                circ = Circle((center_x, center_y), R_in,
                              edgecolor='white', facecolor='none',
                              linestyle='--', linewidth=1.5)
                ax.add_patch(circ)
        else:  # Cartesian boundaries
            # Draw boundaries based on slice orientation
            if i == 0:  # XY slice
                if x_lo_idx > 0:
                    ax.axvline(x=xvals[x_lo_idx], color='white', linestyle='--', linewidth=1.5)
                if x_hi_idx < pml_obj.Nx - 1:
                    ax.axvline(x=xvals[x_hi_idx], color='white', linestyle='--', linewidth=1.5)
                if y_lo_idx > 0:
                    ax.axhline(y=yvals[y_lo_idx], color='white', linestyle='--', linewidth=1.5)
                if y_hi_idx < pml_obj.Ny - 1:
                    ax.axhline(y=yvals[y_hi_idx], color='white', linestyle='--', linewidth=1.5)
            elif i == 1:  # XZ slice
                if x_lo_idx > 0:
                    ax.axvline(x=xvals[x_lo_idx], color='white', linestyle='--', linewidth=1.5)
                if x_hi_idx < pml_obj.Nx - 1:
                    ax.axvline(x=xvals[x_hi_idx], color='white', linestyle='--', linewidth=1.5)
                if z_lo_idx > 0:
                    ax.axhline(y=zvals[z_lo_idx], color='white', linestyle='--', linewidth=1.5)
                if z_hi_idx < pml_obj.Nz - 1:
                    ax.axhline(y=zvals[z_hi_idx], color='white', linestyle='--', linewidth=1.5)
            else:  # YZ slice
                if y_lo_idx > 0:
                    ax.axvline(x=yvals[y_lo_idx], color='white', linestyle='--', linewidth=1.5)
                if y_hi_idx < pml_obj.Ny - 1:
                    ax.axvline(x=yvals[y_hi_idx], color='white', linestyle='--', linewidth=1.5)
                if z_lo_idx > 0:
                    ax.axhline(y=zvals[z_lo_idx], color='white', linestyle='--', linewidth=1.5)
                if z_hi_idx < pml_obj.Nz - 1:
                    ax.axhline(y=zvals[z_hi_idx], color='white', linestyle='--', linewidth=1.5)
    
    # Add colorbars
    # Create separate axes for the colorbars at the right edge of the figure
    cbar_ax1 = fig.add_axes([0.92, 0.55, 0.02, 0.35])  # [left, bottom, width, height]
    cbar_ax2 = fig.add_axes([0.92, 0.1, 0.02, 0.35])
    
    # Add colorbar for epsilon (plasma colormap)
    cbar1 = plt.colorbar(plt.cm.ScalarMappable(norm=eps_norm, cmap=eps_cmap), cax=cbar_ax1)
    cbar1.set_label('Permittivity (ε)')
    
    # Add colorbar for PML (viridis colormap)
    cbar2 = plt.colorbar(plt.cm.ScalarMappable(norm=pml_norm, cmap=pml_cmap), cax=cbar_ax2)
    cbar2.set_label('PML Absorption (|s|)')
    
    plt.tight_layout(rect=[0, 0, 0.9, 1])  # Adjust layout to make room for colorbars
    # Save figure
    filename = os.path.join(results_dir, f"{title}.png")
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Combined plot saved to: {filename}")
    return filename

def handle_masked_data(data, fill_value=None):
    """
    Properly handle masked arrays with appropriate fill values.
    
    Parameters:
    -----------
    data : ndarray or MaskedArray
        Input array to process
    fill_value : scalar or None
        Value to use for filling masked values. If None, uses NaN for float data
        and 0 for other types
        
    Returns:
    --------
    ndarray
        Array with masked values filled appropriately
    """
    if not isinstance(data, np.ma.MaskedArray):
        return data
        
    if fill_value is not None:
        return np.ma.filled(data, fill_value)
        
    # Choose appropriate fill value based on data type
    if np.issubdtype(data.dtype, np.floating):
        return np.ma.filled(data, np.nan)
    elif np.issubdtype(data.dtype, np.integer):
        return np.ma.filled(data, 0)
    elif np.issubdtype(data.dtype, np.complexfloating):
        return np.ma.filled(data, complex(np.nan, np.nan))
    else:
        return np.ma.filled(data, 0)


def visualize_all(
    # Total field components
    Ex_total, Ey_total, Ez_total,
    # Scattered field components
    Ex_sc, Ey_sc, Ez_sc,
    Hx_sc, Hy_sc, Hz_sc,
    # Grids & PML
    GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS,
    GLOBAL_NPML,
    # Simulation settings
    sim, meas, opts,
    results_dir,
    theta_i_rad, phi_i_rad,
    permutation_str,
    GLOBAL_BC,
    # Far‑field data
    spherical_data=None,
    cylindrical_data=None,
    caps_data=None
):
    """Visualizes total & scattered fields, plus far‑field plots with standardized views."""
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    import os
    import gc  # For garbage collection
    from mpl_toolkits.mplot3d import Axes3D

    # ——— strip any MaskedArray → ndarray(np.nan) ———
    def _unmask(a):
        return handle_masked_data(a)

    # Process field components
    Ex_total, Ey_total, Ez_total = map(_unmask, (Ex_total, Ey_total, Ez_total))
    Ex_sc,   Ey_sc,   Ez_sc   = map(_unmask, (Ex_sc,   Ey_sc,   Ez_sc))
    Hx_sc,   Hy_sc,   Hz_sc   = map(_unmask, (Hx_sc,   Hy_sc,   Hz_sc))
    GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS = map(_unmask,
        (GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS)
    )

    # Process far-field data
    if spherical_data is not None:
        th, ph, I = spherical_data
        spherical_data = (_unmask(th), _unmask(ph), _unmask(I))
    if cylindrical_data is not None:
        zc, pc, Ic = cylindrical_data
        cylindrical_data = (_unmask(zc), _unmask(pc), _unmask(Ic))
    if caps_data is not None:
        caps_data = tuple(_unmask(x) for x in caps_data)

    os.makedirs(results_dir, exist_ok=True)
    plot2d = Plot2D(results_dir=results_dir)
    plot3d = Plot3D(results_dir=results_dir)

    # Standard view angles for all 3D plots
    standard_views = [
        (30, 45),    # Perspective 1
        (30, 225),   # Perspective 2 (opposite side)
        (0, 0),      # Front view
        (0, 180),    # Back view
        (90, 0),     # Top view
        (-90, 0)     # Bottom view
    ]
    view_titles = ["Persp1", "Persp2", "Front", "Back", "Top", "Bottom"]

    # ——— Plot **total** fields (if requested) ———
    if opts["viz_options"].get("plot_total_fields", False):
        for name, field in zip(
            ("Ex_total","Ey_total","Ez_total"),
            (Ex_total, Ey_total, Ez_total)
        ):
            plot2d.plot_slices_with_pml(
                field,
                GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS,
                *GLOBAL_NPML,
                cmap='bwr',
                title=f"{name}_{permutation_str}",
                x_slice=0, y_slice=0, z_slice=0,
                pml_geometry=sim["pml_geometry"],
                BC=GLOBAL_BC
            )
            # Force garbage collection after each plot
            gc.collect()

    # ——— Plot **scattered** fields (as before) ———
    if opts["viz_options"].get("plot_3d_fields", False):
        for name, field in zip(
            ("Ex_sc","Ey_sc","Ez_sc","Hx_sc","Hy_sc","Hz_sc"),
            (Ex_sc, Ey_sc, Ez_sc, Hx_sc, Hy_sc, Hz_sc)
        ):
            plot2d.plot_slices_with_pml(
                field,
                GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS,
                *GLOBAL_NPML,
                cmap='seismic_r',
                title=f"{name}_{permutation_str}",
                x_slice=0, y_slice=0, z_slice=0,
                pml_geometry=sim["pml_geometry"],
                BC=GLOBAL_BC
            )
            # Force garbage collection after each plot
            gc.collect()

    # Far-field radius for reference (needed for titles)
    R_s = 1.25 * sim["radius"]
    n = 2
    #sample only every n points for plotting
    th_obs_rad = np.linspace(0, np.pi, num=100)[::n]
    ph_obs_rad = np.linspace(0, 2 * np.pi, num=100)[::n]
    
    # --- SPHERICAL VISUALIZATION ---
    if spherical_data is not None:
        th_obs_rad, ph_obs_rad, intensity = spherical_data
        
        # SPHERICAL 2D VISUALIZATION
        if opts["viz_options"].get("plot_spherical", False) and intensity.size > 0:
            try:
                plot2d.plot_spherical(
                    data=intensity,
                    theta=th_obs_rad,
                    phi=ph_obs_rad,
                    title=f"Spherical θi={np.degrees(theta_i_rad):.1f}deg, φi={np.degrees(phi_i_rad):.1f}deg_{permutation_str}",
                )
                # Force garbage collection
                gc.collect()
            except Exception as e:
                print(f"*** plot_spherical (2D slices) failed: {e!r}")
                try: plt.close('all')
                except: pass

        # SPHERICAL 3D VISUALIZATION - SCATTER PLOT
        if opts["viz_options"].get("plot_far_field_surface", False) and intensity.size > 0:
            try:
                # Create custom 3D plot with standardized views
                fig = plt.figure(figsize=(18, 12))
                # fig.suptitle(f"Far-field scatter points {permutation_str}", fontsize=14)
                
                # Shrink and bump parameters
                shrink = 0.3
                bump = 0.05
                
                # Process inputs
                theta = np.asarray(th_obs_rad)
                phi = np.asarray(ph_obs_rad)
                I = np.asarray(intensity)
                
                # Create meshgrid
                Th, Ph = np.meshgrid(theta, phi, indexing='ij')
                
                # Normalize intensity
                max_I = np.max(I)
                I_norm = I / max_I if max_I > 1e-8 else I
                
                # Compute surface radius and limits
                R_surface = shrink + bump * I_norm
                lim = shrink + bump
                
                # Convert to Cartesian
                X = R_surface * np.sin(Th) * np.cos(Ph)
                Y = R_surface * np.sin(Th) * np.sin(Ph)
                Z = R_surface * np.cos(Th)
                
                # Setup colormap
                norm = Normalize(vmin=0.0, vmax=1.0)
                cmap = plt.cm.viridis
                
                # Plot with standardized views
                for i, (elev, azim) in enumerate(standard_views):
                    ax = fig.add_subplot(2, 3, i+1, projection='3d')
                    
                    # Plot surface
                    surf = ax.plot_surface(
                        X, Y, Z,
                        facecolors=cmap(norm(I_norm)),
                        rcount=theta.size, ccount=phi.size,
                        linewidth=0, antialiased=False, shade=False
                    )
                    
                    # Apply standardized view settings
                    create_standardized_views(ax, elev, azim)
                    
                    # Set limits and aspect
                    ax.set_xlim(-lim, lim)
                    ax.set_ylim(-lim, lim)
                    ax.set_zlim(-lim, lim)
                    ax.set_box_aspect([1, 1, 1])
                    
                    # Add subtitle
                    ax.set_title(view_titles[i], fontsize=10)
                
                # Add colorbar
                cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
                cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax)
                cb.set_label('Normalized Intensity')
                
                # Save and close
                # plt.tight_layout(rect=[0, 0.03, 0.9, 0.95])
                save_path = os.path.join(results_dir, f"HC_Spherical3D_{permutation_str}.png")
                fig.savefig(save_path, dpi=300)
                plt.close(fig)
                
                print("→ custom 3D scatter_plot succeeded")
                
                # Force garbage collection
                gc.collect()
            except Exception as e:
                print(f"*** scatter_3d failed: {e!r}")
                try: plt.close('all')
                except: pass
                

    # --- CYLINDRICAL VISUALIZATION ---
    if cylindrical_data is not None:
        z_obs_cyl, phi_obs_rad_cyl, I_side_cyl = cylindrical_data
        
        # CYLINDRICAL PLOTTING
        print("→ entering cylindrical plotting attempts")
        # Cylindrical 2D Plot
        if opts["viz_options"].get("plot_cylindrical", False) and I_side_cyl.size > 0:
            try:
                plot2d.plot_cylindrical(
                    data=I_side_cyl,      # Use calculated side intensity
                    z=z_obs_cyl,          # Use calculated z coordinates
                    phi=phi_obs_rad_cyl,  # Use calculated phi coordinates
                    title=f"Cylindrical 2D {permutation_str}"
                )
                # Force garbage collection
                gc.collect()
            except Exception as e:
                print(f"*** plot_cylindrical (2D) failed: {e!r}")
                try: plt.close('all')
                except: pass
                
        # CYLINDRICAL 3D with improved performance
        if opts["viz_options"].get("plot_cylindrical_surface", False) and I_side_cyl.size > 0:
            try:
                print(f"→ Starting cylindrical 3D plot")
                print(f"   z_obs_cyl shape: {z_obs_cyl.shape}")
                print(f"   phi_obs_rad_cyl shape: {phi_obs_rad_cyl.shape}")
                print(f"   I_side_cyl shape: {I_side_cyl.shape}")
                
                # Subsample for performance
                phi_stride = max(1, len(phi_obs_rad_cyl) // 36)  # ~36 phi points
                z_stride = max(1, len(z_obs_cyl) // 20)          # ~20 z points
                
                phi_sub = phi_obs_rad_cyl[::phi_stride]
                z_sub = z_obs_cyl[::z_stride]
                
                print(f"   After subsampling: phi_sub={len(phi_sub)}, z_sub={len(z_sub)}")
                
                # Handle intensity array based on its shape
                if I_side_cyl.shape == (len(z_obs_cyl), len(phi_obs_rad_cyl)):
                    # [z, phi] layout - transpose to [phi, z] for plotting
                    I_side_sub = I_side_cyl[::z_stride, ::phi_stride].T
                elif I_side_cyl.shape == (len(phi_obs_rad_cyl), len(z_obs_cyl)):
                    # [phi, z] layout - use directly
                    I_side_sub = I_side_cyl[::phi_stride, ::z_stride]
                else:
                    print(f"   Warning: Unexpected intensity shape, using uniform values")
                    I_side_sub = np.ones((len(phi_sub), len(z_sub)))
                
                print(f"   I_side_sub shape: {I_side_sub.shape}")
                
                # Close the cylinder by duplicating first phi slice at phi+2π
                phi_closed = np.concatenate([phi_sub, [phi_sub[0] + 2*np.pi]])
                I_closed = np.concatenate([I_side_sub, I_side_sub[:1, :]], axis=0)
                
                print(f"   After closing: phi_closed={len(phi_closed)}, I_closed shape={I_closed.shape}")
                
                # Create figure
                fig = plt.figure(figsize=(18, 12))
                
                # Normalize intensity
                max_I = np.max(I_closed)
                if max_I > 1e-12:
                    norm = Normalize(vmin=0, vmax=max_I)
                    I_norm = I_closed / max_I
                else:
                    norm = Normalize(vmin=0, vmax=1)
                    I_norm = I_closed
                
                # Create meshgrid for cylindrical surface
                Phi_mesh, Z_mesh = np.meshgrid(phi_closed, z_sub, indexing='ij')
                X_mesh = R_s * np.cos(Phi_mesh)
                Y_mesh = R_s * np.sin(Phi_mesh)
                
                print(f"   Mesh shapes: X={X_mesh.shape}, Y={Y_mesh.shape}, Z={Z_mesh.shape}")
                
                # Plot with standardized views
                for i, (elev, azim) in enumerate(standard_views):
                    ax = fig.add_subplot(2, 3, i+1, projection='3d')
                    
                    # Plot cylindrical surface
                    surf = ax.plot_surface(
                        X_mesh, Y_mesh, Z_mesh,
                        facecolors=plt.cm.viridis(norm(I_norm)),
                        rstride=1, cstride=1,
                        linewidth=0, antialiased=True, shade=False
                    )
                    
                    # Add caps if available
                    if caps_data is not None:
                        try:
                            r_vals, phi_caps, I_top, I_bot = caps_data
                            
                            # Subsample caps for performance
                            r_stride = max(1, len(r_vals) // 10)
                            phi_cap_stride = max(1, len(phi_caps) // 20)
                            
                            r_sub_cap = r_vals[::r_stride]
                            phi_cap_sub = phi_caps[::phi_cap_stride]
                            
                            if len(r_sub_cap) > 0 and len(phi_cap_sub) > 0:
                                # Create cap meshgrid
                                Phi_cap, R_cap = np.meshgrid(phi_cap_sub, r_sub_cap, indexing='ij')
                                X_cap = R_cap * np.cos(Phi_cap)
                                Y_cap = R_cap * np.sin(Phi_cap)
                                
                                # Top cap
                                if I_top.size > 0:
                                    z_top = z_sub.max()
                                    if I_top.shape == (len(phi_caps), len(r_vals)):
                                        I_top_sub = I_top[::phi_cap_stride, ::r_stride]
                                    else:
                                        I_top_sub = np.ones_like(X_cap)
                                    
                                    ax.plot_surface(
                                        X_cap, Y_cap, np.full_like(X_cap, z_top),
                                        facecolors=plt.cm.viridis(norm(I_top_sub)),
                                        rstride=1, cstride=1,
                                        linewidth=0, antialiased=True, shade=False
                                    )
                                
                                # Bottom cap
                                if I_bot.size > 0:
                                    z_bot = z_sub.min()
                                    if I_bot.shape == (len(phi_caps), len(r_vals)):
                                        I_bot_sub = I_bot[::phi_cap_stride, ::r_stride]
                                    else:
                                        I_bot_sub = np.ones_like(X_cap)
                                    
                                    ax.plot_surface(
                                        X_cap, Y_cap, np.full_like(X_cap, z_bot),
                                        facecolors=plt.cm.viridis(norm(I_bot_sub)),
                                        rstride=1, cstride=1,
                                        linewidth=0, antialiased=True, shade=False
                                    )
                        except Exception as e:
                            print(f"   Warning: Cap plotting failed: {e}")
                    
                    # Apply standardized view settings
                    create_standardized_views(ax, elev, azim)
                    
                    # Set aspect ratio
                    z_range = np.ptp(z_sub) if len(z_sub) > 1 else R_s
                    ax.set_box_aspect([1, 1, z_range / R_s])
                    
                    # Add title
                    ax.set_title(view_titles[i], fontsize=10)
                
                # Add colorbar
                cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
                cb = fig.colorbar(plt.cm.ScalarMappable(cmap='viridis', norm=norm), cax=cax)
                cb.set_label('Normalized Intensity')
                
                # Save and close
                plt.tight_layout(rect=[0, 0, 0.9, 0.95])
                save_path = os.path.join(results_dir, f"HC_Cylindrical3D_{permutation_str}.png")
                fig.savefig(save_path, dpi=300, bbox_inches='tight')
                plt.close(fig)
                
                print("→ cylindrical 3D plot succeeded")
                gc.collect()
                
            except Exception as e:
                print(f"*** cylindrical_3d plot failed: {e!r}")
                import traceback
                traceback.print_exc()
                try: plt.close('all')
                except: pass