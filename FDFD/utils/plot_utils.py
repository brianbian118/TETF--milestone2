import os
import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.patches import Circle
import pdb
import config
import importlib
importlib.reload(config)

def sanitize_filename(filename):
    """
    Remove any characters that are not allowed in file names.
    """
    return re.sub(r'[<>:"/\\|?*]', '', filename)

def get_save_path(title):
    """
    Returns a complete, sanitized save path for the given title based on config.SAVE_DIR.
    """
    safe_title = sanitize_filename(title)
    return os.path.join(config.SAVE_DIR, safe_title + ".png")

def compute_slice_vlims_2d(slice_2d, 
                           pml_lo_x, pml_hi_x, 
                           pml_lo_y, pml_hi_y):
    """
    Given a 2D slice array (e.g., shape (Ny, Nx)) and the number of
    PML cells on each boundary (left/right in x, bottom/top in y),
    compute (vmin, vmax) from the real part ignoring the PML region.

    Note: We assume the 'slice_2d' is indexed as slice_2d[y, x].
          So pml_lo_x and pml_hi_x correspond to columns,
          pml_lo_y and pml_hi_y correspond to rows.
    """
    Ny, Nx = slice_2d.shape

    # Indices ignoring PML:
    x_start = pml_lo_x
    x_end   = Nx - pml_hi_x
    y_start = pml_lo_y
    y_end   = Ny - pml_hi_y

    # Clip bounds to valid range just in case
    x_start = max(x_start, 0)
    y_start = max(y_start, 0)
    x_end   = min(x_end, Nx)
    y_end   = min(y_end, Ny)

    # Extract the non-PML region
    slice_nopml = slice_2d[y_start:y_end, x_start:x_end]
    # Compute min/max from real part
    real_vals = np.real(slice_nopml)
    maxval = np.max(np.abs(real_vals))
    return -maxval, maxval

class PlotUtils:
    def __init__(self, style='dark_background', font_size=14):
        self.style = style
        self.font_size = font_size
        self._set_plot_style()

    def _set_plot_style(self):
        """
        Apply a consistent style and font sizing to all plots.
        """
        plt.style.use(self.style)
        plt.rcParams['figure.figsize'] = (15, 15)
        plt.rcParams['axes.facecolor'] = '#000000'
        plt.rcParams['grid.color'] = 'gray'
        plt.rcParams['grid.alpha'] = 0.2
        plt.rcParams['axes.labelcolor'] = 'white'
        plt.rcParams['xtick.color'] = 'white'
        plt.rcParams['ytick.color'] = 'white'
        plt.rcParams.update({'font.size': self.font_size})
        plt.rcParams.update({'axes.labelsize': self.font_size})
        plt.rcParams.update({'xtick.labelsize': self.font_size})
        plt.rcParams.update({'ytick.labelsize': self.font_size})
        plt.rcParams.update({'legend.fontsize': self.font_size})

    def plot_slices_3d(self, field3d, xvals, yvals, zvals, 
                       cmap='cet_CET_D4_r', title="",
                       pml_x_lo=0, pml_x_hi=0,
                       pml_y_lo=0, pml_y_hi=0,
                       pml_z_lo=0, pml_z_hi=0):
        """
        Plot real(field3d) slices in 3 orthogonal planes:
          - XY (at z=0)
          - XZ (at y=0)
          - YZ (at x=0)

        We compute individual (vmin,vmax) for each slice, ignoring
        PML in that slice's dimension.
        """
        Nx, Ny, Nz = field3d.shape

        # Indices near 0-plane
        ix0 = np.argmin(np.abs(xvals))
        iy0 = np.argmin(np.abs(yvals))
        iz0 = np.argmin(np.abs(zvals))

        # XY-plane @ z=0
        slice_xy = np.real(field3d[:, :, iz0]).T  # shape = (Ny, Nx)
        # XZ-plane @ y=0
        slice_xz = np.real(field3d[:, iy0, :]).T  # shape = (Nz, Nx)
        # YZ-plane @ x=0
        slice_yz = np.real(field3d[ix0, :, :]).T  # shape = (Nz, Ny)

        fig, axs = plt.subplots(1, 3, figsize=(18, 6))

        # ---------------------------
        # XY slice color scale
        vmin_xy, vmax_xy = compute_slice_vlims_2d(slice_xy, 
                                                  pml_x_lo, pml_x_hi, 
                                                  pml_y_lo, pml_y_hi)
        ax_xy = axs[0]
        im0 = ax_xy.imshow(slice_xy, origin='lower', cmap=cmap,
                           vmin=vmin_xy, vmax=vmax_xy,
                           extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]])
        ax_xy.set_title(f"{title}\nZ=0 slice", fontsize=self.font_size)
        ax_xy.set_xlabel('x (m)', fontsize=self.font_size)
        ax_xy.set_ylabel('y (m)', fontsize=self.font_size)
        divider0 = make_axes_locatable(ax_xy)
        cax0 = divider0.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im0, cax=cax0)

        # ---------------------------
        # XZ slice color scale
        vmin_xz, vmax_xz = compute_slice_vlims_2d(slice_xz,
                                                  pml_x_lo, pml_x_hi,
                                                  pml_z_lo, pml_z_hi)
        ax_xz = axs[1]
        im1 = ax_xz.imshow(slice_xz, origin='lower', cmap=cmap,
                           vmin=vmin_xz, vmax=vmax_xz,
                           extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]])
        ax_xz.set_title("Y=0 slice", fontsize=self.font_size)
        ax_xz.set_xlabel('x (m)', fontsize=self.font_size)
        ax_xz.set_ylabel('z (m)', fontsize=self.font_size)
        divider1 = make_axes_locatable(ax_xz)
        cax1 = divider1.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im1, cax=cax1)

        # ---------------------------
        # YZ slice color scale
        vmin_yz, vmax_yz = compute_slice_vlims_2d(slice_yz,
                                                  pml_y_lo, pml_y_hi,
                                                  pml_z_lo, pml_z_hi)
        ax_yz = axs[2]
        im2 = ax_yz.imshow(slice_yz, origin='lower', cmap=cmap,
                           vmin=vmin_yz, vmax=vmax_yz,
                           extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]])
        ax_yz.set_title("X=0 slice", fontsize=self.font_size)
        ax_yz.set_xlabel('y (m)', fontsize=self.font_size)
        ax_yz.set_ylabel('z (m)', fontsize=self.font_size)
        divider2 = make_axes_locatable(ax_yz)
        cax2 = divider2.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im2, cax=cax2)

        fig.suptitle(title, fontsize=self.font_size)
        plt.tight_layout()
        save_path = get_save_path(title)
        plt.savefig(save_path, dpi=300)
        plt.close()

    def scatter_3d_field(self, X, Y, Z, values, stride=1, title="", cmap="viridis", alpha=0.9,
                         radius=None, z_range=None):
        """
        Produce a 3D scatter plot of the given field.
        Points are subsampled and filtered based on optional radial or z-range criteria.
        An inset colorbar is added using inset_axes to match the plot height.
        """
        X_sub = X[::stride, ::stride, ::stride].ravel()
        Y_sub = Y[::stride, ::stride, ::stride].ravel()
        Z_sub = Z[::stride, ::stride, ::stride].ravel()
        vals_sub = values[::stride, ::stride, ::stride].ravel()

        mask = np.ones_like(X_sub, dtype=bool)
        if radius is not None:
            mask &= ((X_sub**2 + Y_sub**2) <= radius**2)
        if z_range is not None:
            z_min, z_max = z_range
            mask &= ((Z_sub >= z_min) & (Z_sub <= z_max))

        X_filt = X_sub[mask]
        Y_filt = Y_sub[mask]
        Z_filt = Z_sub[mask]
        vals_filt = vals_sub[mask]

        # For the scatter color range, compute from the filtered data
        real_vals = np.real(vals_filt)
        vmax_scatter = np.max(np.abs(real_vals))
        vmin_scatter = -vmax_scatter

        # Estimate marker size
        domain_width = X.max() - X.min()
        num_sub_x = max(2, len(np.unique(X[::stride])))
        dx_eff = domain_width / (num_sub_x - 1)
        points_per_meter = 1000 / domain_width
        marker_diameter = dx_eff * points_per_meter * 0.75
        s = (marker_diameter / 2)**2

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.set_title(title, fontsize=self.font_size)
        
        sc = ax.scatter(X_filt, Y_filt, Z_filt, 
                        c=np.real(vals_filt), s=s, cmap=cmap, alpha=alpha, marker='s',
                        vmin=vmin_scatter, vmax=vmax_scatter)
        # Use inset_axes for 3D colorbar
        cax = inset_axes(ax, width="5%", height="100%", loc='lower left',
                         bbox_to_anchor=(1.05, 0, 1, 1), bbox_transform=ax.transAxes, borderpad=0)
        fig.colorbar(sc, cax=cax)
        
        ax.set_xlabel("x (m)", fontsize=self.font_size)
        ax.set_ylabel("y (m)", fontsize=self.font_size)
        ax.set_zlabel("z (m)", fontsize=self.font_size)
        plt.tight_layout()
        ax.view_init(elev=90, azim=0)
        save_path = get_save_path(title)
        plt.savefig(save_path, dpi=300)
        plt.close()

    def plot_pml_slices(self, sx, sy, sz, title="pml_slices"):
        """
        Plot slices of the 3D PML arrays sx, sy, and sz along three planes:
          - XY (z=0)
          - YZ (x=0)
          - XZ (y=0)
        Arranged as a 3×3 grid (rows: sx, sy, sz; columns: different planes).
        """
        fig, axes = plt.subplots(3, 3, figsize=(15, 15))

        sx_xy = np.abs(sx[:, :, 0])
        sy_xy = np.abs(sy[:, :, 0])
        sz_xy = np.abs(sz[:, :, 0])
        sx_yz = np.abs(sx[0, :, :])
        sy_yz = np.abs(sy[0, :, :])
        sz_yz = np.abs(sz[0, :, :])
        sx_xz = np.abs(sx[:, 0, :])
        sy_xz = np.abs(sy[:, 0, :])
        sz_xz = np.abs(sz[:, 0, :])

        data_list_0 = [(sx_xy.T, "|sx| in XY (z=0)"),
                       (sx_yz.T, "|sx| in YZ (x=0)"),
                       (sx_xz.T, "|sx| in XZ (y=0)")]
        data_list_1 = [(sy_xy.T, "|sy| in XY (z=0)"),
                       (sy_yz.T, "|sy| in YZ (x=0)"),
                       (sy_xz.T, "|sy| in XZ (y=0)")]
        data_list_2 = [(sz_xy.T, "|sz| in XY (z=0)"),
                       (sz_yz.T, "|sz| in YZ (x=0)"),
                       (sz_xz.T, "|sz| in XZ (y=0)")]

        def fill_row(ax_row, data_list):
            for ax, (data, txt) in zip(ax_row, data_list):
                vmin = 0
                vmax = np.max(data)
                im = ax.imshow(data, origin='lower', aspect='auto',
                               vmin=vmin, vmax=vmax, cmap='viridis')
                ax.set_title(txt, fontsize=self.font_size)
                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="5%", pad=0.05)
                plt.colorbar(im, cax=cax)

        fill_row(axes[0], data_list_0)
        fill_row(axes[1], data_list_1)
        fill_row(axes[2], data_list_2)

        fig.suptitle(title, fontsize=self.font_size)
        plt.tight_layout()
        save_path = get_save_path(title)
        plt.savefig(save_path, dpi=300)
        plt.close()
        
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
        ax_xy.set_title(f"{title}\nZ = {zvals[iz0]:.2e}", fontsize=font_size)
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

        fig.suptitle(title, fontsize=font_size)
        plt.tight_layout()
        save_path = save_path + title if save_path else get_save_path(title)
        plt.savefig(save_path, dpi=300)
        plt.close()


    def plot_epsilon(self, eps, xvals, yvals, zvals, title="epsilon"):
        """
        Plot three orthogonal slices of the real part of the permittivity,
        each with its own color range (global ignoring PML not used here by default).
        """
        Nx, Ny, Nz = eps.shape
        slice_index = Nz // 2

        fig, axs = plt.subplots(1, 3, figsize=(18, 6))

        ax_xy = axs[0]
        slice_xy = np.real(eps[:, :, slice_index]).T  # shape = (Ny, Nx)
        vmin_xy = np.min(slice_xy)
        vmax_xy = np.max(slice_xy)
        im0 = ax_xy.imshow(slice_xy, origin='lower',
                           extent=[xvals[0], xvals[-1], yvals[0], yvals[-1]],
                           cmap='viridis', vmin=vmin_xy, vmax=vmax_xy)
        ax_xy.set_title("Epsilon slice at z mid", fontsize=self.font_size)
        divider0 = make_axes_locatable(ax_xy)
        cax0 = divider0.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im0, cax=cax0)

        ax_xz = axs[1]
        slice_xz = np.real(eps[:, Ny//2, :]).T  # shape = (Nz, Nx)
        vmin_xz = np.min(slice_xz)
        vmax_xz = np.max(slice_xz)
        im1 = ax_xz.imshow(slice_xz, origin='lower',
                           extent=[xvals[0], xvals[-1], zvals[0], zvals[-1]],
                           cmap='viridis', vmin=vmin_xz, vmax=vmax_xz)
        ax_xz.set_title("Epsilon slice at y mid", fontsize=self.font_size)
        divider1 = make_axes_locatable(ax_xz)
        cax1 = divider1.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im1, cax=cax1)

        ax_yz = axs[2]
        slice_yz = np.real(eps[Nx//2, :, :]).T  # shape = (Nz, Ny)
        vmin_yz = np.min(slice_yz)
        vmax_yz = np.max(slice_yz)
        im2 = ax_yz.imshow(slice_yz, origin='lower',
                           extent=[yvals[0], yvals[-1], zvals[0], zvals[-1]],
                           cmap='viridis', vmin=vmin_yz, vmax=vmax_yz)
        ax_yz.set_title("Epsilon slice at x mid", fontsize=self.font_size)
        divider2 = make_axes_locatable(ax_yz)
        cax2 = divider2.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im2, cax=cax2)

        fig.suptitle("Permittivity Slices (Real Part)", fontsize=self.font_size)
        plt.tight_layout()
        save_path = get_save_path(title)
        plt.savefig(save_path, dpi=300)
        plt.close()


def plot_3d_far_field(theta_obs, phi_obs, intensity, title_prefix="3D Far-Field"):
    """
    Plot two 3D surfaces of the far-field scattering and save the figure.

    Parameters:
      theta_obs : 1D array of scattering polar angles (radians).
      phi_obs   : 1D array of scattering azimuth angles (radians).
      intensity : 2D array of normalized intensity.
      title_prefix : Title text prefix.
    """
    Theta_2D, Phi_2D = np.meshgrid(theta_obs, phi_obs, indexing='ij')
    R_2D = intensity
    X = R_2D * np.sin(Theta_2D) * np.cos(Phi_2D)
    Y = R_2D * np.sin(Theta_2D) * np.sin(Phi_2D)
    Z = R_2D * np.cos(Theta_2D)

    fig = plt.figure(figsize=(12, 6))
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    norm = plt.Normalize(vmin=np.min(R_2D), vmax=np.max(R_2D))
    colors = plt.cm.jet(norm(R_2D))
    ax1.plot_surface(X, Y, Z, facecolors=colors, linewidth=0, antialiased=False)
    ax1.set_title(f"{title_prefix} (View 1)")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")
    ax1.view_init(elev=30, azim=-60)

    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    colors2 = plt.cm.viridis(norm(R_2D))
    ax2.plot_surface(X, Y, Z, facecolors=colors2, linewidth=0, antialiased=False)
    ax2.set_title(f"{title_prefix} (View 2)")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")
    ax2.view_init(elev=30, azim=60)

    mappable = plt.cm.ScalarMappable(cmap='jet', norm=norm)
    mappable.set_array(R_2D)
    fig.colorbar(mappable, ax=ax1, shrink=0.5, pad=0.1)

    mappable2 = plt.cm.ScalarMappable(cmap='viridis', norm=norm)
    mappable2.set_array(R_2D)
    fig.colorbar(mappable2, ax=ax2, shrink=0.5, pad=0.1)

    plt.tight_layout()
    save_path = get_save_path(title_prefix)
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_polar_intensity(theta, intensity, title):
    """
    Create a polar plot for intensity vs. angle and save the figure.

    Parameters:
      theta : Array of angles in radians.
      intensity : Corresponding intensity values.
      title : Plot title.
    """
    theta = np.array(theta, dtype=float)
    intensity = np.array(intensity, dtype=float)
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(6, 5))
    ax.plot(theta, intensity, 'o-', label="Intensity")
    ax.scatter(theta, intensity, c=intensity, cmap='viridis', edgecolors='k')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    save_path = get_save_path(title)
    plt.savefig(save_path, dpi=300)
    plt.close()

###############################################################################
# Plotting Helpers for Far Field
###############################################################################
def plot_3d_far_field_save(theta_obs, phi_obs, intensity, title_prefix, save_path,
                           vmin=None, vmax=None):
    pdb.set_trace() # Debugging breakpoint
    """
    Plot a 3D far-field surface, mapping intensity to color on a unit sphere.

    Parameters:
      theta_obs : 1D array of theta angles (rad) (size: ntheta).
      phi_obs   : 1D array of phi angles   (rad) (size: nphi).
      intensity : 2D array [ntheta, nphi] of far-field intensity values.
      title_prefix : Title prefix for the plot.
      save_path    : File path to save the figure.
      vmin, vmax   : Manual color scale limits for intensity; otherwise auto-detected.
    """
    print(f"Generating Corrected 3D plot: {title_prefix}") # Debug print
    fig = None # Initialize fig to None
    try:
        # Input validation
        if not isinstance(intensity, np.ndarray) or intensity.ndim != 2:
            raise ValueError(f"Input 'intensity' must be a 2D NumPy array, but got type {type(intensity)} and shape {getattr(intensity, 'shape', 'N/A')}")
        if intensity.shape[0] != len(theta_obs) or intensity.shape[1] != len(phi_obs):
             raise ValueError(f"Intensity shape {intensity.shape} mismatch with theta/phi lengths ({len(theta_obs)}, {len(phi_obs)})")

        # Create 2D coordinate arrays for angles
        Theta_2D, Phi_2D = np.meshgrid(theta_obs, phi_obs, indexing='ij')

        # *** FIX: Calculate X, Y, Z for a UNIT SPHERE based on angles ONLY ***
        X = 1.0 * np.sin(Theta_2D) * np.cos(Phi_2D)
        Y = 1.0 * np.sin(Theta_2D) * np.sin(Phi_2D)
        Z = 1.0 * np.cos(Theta_2D)

        # Use the input intensity array for COLOR mapping
        intensity_for_color = intensity

        # Auto-range color scale if needed
        if vmin is None: vmin = np.min(intensity_for_color)
        if vmax is None: vmax = np.max(intensity_for_color)
        # Avoid vmin=vmax issue which crashes colorbar/normalize
        if np.isclose(vmin, vmax): vmax = vmin + 1e-9 # Add small offset if range is zero

        fig = plt.figure(figsize=(12, 6))

        # --- Subplot 1 ---
        ax1 = fig.add_subplot(1, 2, 1, projection='3d')
        # Normalize the INTENSITY data for color mapping
        norm1 = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
        colors1 = plt.cm.jet(norm1(intensity_for_color)) # Map intensity to color
        # Plot the UNIT SPHERE surface, colored by intensity
        surf1 = ax1.plot_surface(X, Y, Z, facecolors=colors1, rstride=5, cstride=5,
                                 linewidth=0, antialiased=False, shade=False) # shade=False might help performance
        ax1.set_title(f"{title_prefix} (View 1)")
        ax1.set_xlabel("X"); ax1.set_ylabel("Y"); ax1.set_zlabel("Z")
        # Set limits appropriate for a unit sphere
        lim = 1.1
        ax1.set_xlim([-lim, lim]); ax1.set_ylim([-lim, lim]); ax1.set_zlim([-lim, lim])
        ax1.set_aspect('equal') # Ensure sphere looks spherical
        ax1.view_init(elev=30, azim=-60)

        # --- Subplot 2 ---
        ax2 = fig.add_subplot(1, 2, 2, projection='3d')
        norm2 = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
        colors2 = plt.cm.viridis(norm2(intensity_for_color)) # Use a different colormap
        surf2 = ax2.plot_surface(X, Y, Z, facecolors=colors2, rstride=5, cstride=5,
                                 linewidth=0, antialiased=False, shade=False)
        ax2.set_title(f"{title_prefix} (View 2)")
        ax2.set_xlabel("X"); ax2.set_ylabel("Y"); ax2.set_zlabel("Z")
        ax2.set_xlim([-lim, lim]); ax2.set_ylim([-lim, lim]); ax2.set_zlim([-lim, lim])
        ax2.set_aspect('equal')
        ax2.view_init(elev=30, azim=60) # Different view

        # --- Add Colorbars ---
        # Create ScalarMappable objects to link colorbars to data normalization
        mappable1 = mpl.cm.ScalarMappable(cmap=plt.cm.jet, norm=norm1)
        mappable1.set_array([]) # Necessary for ScalarMappable
        cbar1 = fig.colorbar(mappable1, ax=ax1, shrink=0.6, aspect=10)
        cbar1.set_label("Intensity")

        mappable2 = mpl.cm.ScalarMappable(cmap=plt.cm.viridis, norm=norm2)
        mappable2.set_array([])
        cbar2 = fig.colorbar(mappable2, ax=ax2, shrink=0.6, aspect=10)
        cbar2.set_label("Intensity")

        plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to prevent title overlap
        plt.savefig(save_path, dpi=150) # Slightly reduced DPI might help render speed
        print(f"Saved corrected 3D plot to: {save_path}")

    except ValueError as ve:
        print(f"ValueError during 3D plot generation: {ve}")
    except Exception as e:
        print(f"Error during 3D plot generation for {title_prefix}: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if fig is not None:
             plt.close(fig) # Ensure figure is closed

import numpy as np
import matplotlib.pyplot as plt

def plot_polar_intensity_vs_theta(theta_arr, phi_arr, intensity_2D, title, save_path):
    """
    Create a polar plot of I(φ) (intensity vs. φ) for a subset of fixed θ values.
    Only 3 evenly spaced θ values from theta_arr are used.
    
    Parameters:
      theta_arr   : 1D array of θ values in radians.
      phi_arr     : 1D array of φ values in radians.
      intensity_2D: 2D array with shape (len(theta_arr), len(phi_arr)).
      title       : Plot title.
      save_path   : File path to save the plot.
    """
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(8, 6))
    
    # Select 3 evenly spaced theta indices.
    num_theta = len(theta_arr)
    theta_indices = np.linspace(0, num_theta - 1, 3, dtype=int)
    
    # Use a colormap for different curves.
    colors = plt.cm.plasma(np.linspace(0, 1, len(theta_indices)))
    
    for idx, i in enumerate(theta_indices):
        # For fixed θ (i.e. a row in intensity_2D), plot intensity vs. φ.
        I_phi = intensity_2D[i, :].copy()
        # Normalize the curve (avoid division by zero)
        max_val = np.max(I_phi)
        if max_val != 0:
            I_phi = I_phi / max_val
        ax.plot(phi_arr, I_phi, marker='o', markersize=3,
                color=colors[idx], label=f"θ = {np.degrees(theta_arr[i]):.1f}°")
    
    ax.set_title(title, fontsize=10)
    ax.grid(True)
    ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1.0), fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_polar_intensity_vs_phi(theta_arr, phi_arr, intensity_2D, title, save_path):
    """
    Create a polar plot of I(θ) (intensity vs. θ) for a subset of fixed φ values.
    Only 3 evenly spaced φ values from phi_arr are used.
    
    Parameters:
      theta_arr   : 1D array of θ values in radians.
      phi_arr     : 1D array of φ values in radians.
      intensity_2D: 2D array with shape (len(theta_arr), len(phi_arr)).
      title       : Plot title.
      save_path   : File path to save the plot.
    """
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(8, 6))
    
    # Select 3 evenly spaced phi indices.
    num_phi = len(phi_arr)
    phi_indices = np.linspace(0, num_phi - 1, 3, dtype=int)
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(phi_indices)))
    
    for idx, j in enumerate(phi_indices):
        # For fixed φ (i.e. a column in intensity_2D), plot intensity vs. θ.
        I_theta = intensity_2D[:, j].copy()
        # Normalize the curve (avoid division by zero)
        max_val = np.max(I_theta)
        if max_val != 0:
            I_theta = I_theta / max_val
        ax.plot(theta_arr, I_theta, marker='o', markersize=4,
                color=colors[idx], label=f"φ = {np.degrees(phi_arr[j]):.1f}°")
    
    ax.set_title(title, fontsize=10)
    ax.grid(True)
    ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1.0), fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_polar_intensity_vs_theta_no_average(theta_arr, phi_arr, intensity_2D, title, save_path):
    """
    Create a polar plot of I(φ) for each fixed θ without performing any averaging 
    or smoothing. In this version only 3 θ values (evenly spaced) are plotted.
    
    Parameters:
      theta_arr   : 1D array of θ values in radians.
      phi_arr     : 1D array of φ values in radians.
      intensity_2D: 2D array with shape (len(theta_arr), len(phi_arr)).
      title       : Plot title.
      save_path   : File path to save the plot.
    """
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(8,6))
    
    num_theta = len(theta_arr)
    theta_indices = np.linspace(0, num_theta - 1, 3, dtype=int)
    colors = plt.cm.plasma(np.linspace(0, 1, len(theta_indices)))
    
    for idx, i in enumerate(theta_indices):
        # Plot the raw data from the row corresponding to fixed θ.
        I_phi = intensity_2D[i, :].copy()
        # In the "no_average" version we simply plot the data without extra processing.
        if np.max(I_phi) != 0:
            I_phi = I_phi / np.max(I_phi)
        ax.plot(phi_arr, I_phi, marker='o', markersize=3,
                color=colors[idx], label=f"θ = {np.degrees(theta_arr[i]):.1f}°")
    
    ax.set_title(title, fontsize=10)
    ax.grid(True)
    ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1.0), fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_polar_intensity_vs_phi_no_average(theta_arr, phi_arr, intensity_2D, title, save_path):
    """
    Create a polar plot of I(θ) for each fixed φ without performing any averaging 
    or smoothing. In this version only 3 φ values (evenly spaced) are plotted.
    
    Parameters:
      theta_arr   : 1D array of θ values in radians.
      phi_arr     : 1D array of φ values in radians.
      intensity_2D: 2D array with shape (len(theta_arr), len(phi_arr)).
      title       : Plot title.
      save_path   : File path to save the plot.
    """
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(8,6))
    
    num_phi = len(phi_arr)
    phi_indices = np.linspace(0, num_phi - 1, 3, dtype=int)
    colors = plt.cm.viridis(np.linspace(0, 1, len(phi_indices)))
    
    for idx, j in enumerate(phi_indices):
        # Plot the raw data from the column corresponding to fixed φ.
        I_theta = intensity_2D[:, j].copy()
        if np.max(I_theta) != 0:
            I_theta = I_theta / np.max(I_theta)
        ax.plot(theta_arr, I_theta, marker='o', markersize=4,
                color=colors[idx], label=f"φ = {np.degrees(phi_arr[j]):.1f}°")
    
    ax.set_title(title, fontsize=10)
    ax.grid(True)
    ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1.0), fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
import numpy as np
import matplotlib.pyplot as plt

def plot_polar_intensity_vs_phi_fixed_thetas(
    theta_arr, phi_arr, intensity_2D,
    desired_theta_degs,
    title, save_path
):
    """
    Create a polar plot of I(phi) for just those θ angles
    (in degrees) that exist among your incident angles.

    'intensity_2D' has shape [len(theta_arr), len(phi_arr)],
    so row i => θ_i, column j => φ_j.

    Parameters
    ----------
    theta_arr : 1D array of θ values in radians
    phi_arr   : 1D array of φ values in radians
    intensity_2D : 2D array of intensity, shape (nTheta, nPhi)
    desired_theta_degs : List of θ angles (in degrees) that you want to plot
    title     : Plot title (string)
    save_path : File path where figure is saved
    """
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(8, 6))

    # Convert your θ array to degrees for easy comparison
    theta_degs = np.degrees(theta_arr)
    
    # For each desired angle, find the closest match in theta_arr
    indices = []
    for angle_deg in desired_theta_degs:
        idx = np.argmin(np.abs(theta_degs - angle_deg))
        indices.append(idx)

    # Use a colormap for different curves
    colors = plt.cm.plasma(np.linspace(0, 1, len(indices)))

    for idx_c, irow in enumerate(indices):
        # Extract the row => fixed θ => intensity vs. φ
        I_phi = intensity_2D[irow, :].copy()

        # Optional: normalize each curve
        max_val = np.max(I_phi)
        if max_val > 0:
            I_phi /= max_val

        ax.plot(
            phi_arr, I_phi,
            marker='o', markersize=3,
            color=colors[idx_c],
            label=f"θ = {theta_degs[irow]:.1f}°"
        )

    ax.set_title(title, fontsize=10)
    ax.grid(True)
    ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1.0), fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_polar_intensity_vs_theta_fixed_phis(
    theta_arr, phi_arr, intensity_2D,
    desired_phi_degs,
    title, save_path
):
    """
    Create a polar plot of I(theta) for just those φ angles
    (in degrees) that exist among your incident angles.

    'intensity_2D' has shape [len(theta_arr), len(phi_arr)],
    so row i => θ_i, column j => φ_j.

    Parameters
    ----------
    theta_arr : 1D array of θ values in radians
    phi_arr   : 1D array of φ values in radians
    intensity_2D : 2D array of intensity, shape (nTheta, nPhi)
    desired_phi_degs : List of φ angles (in degrees) that you want to plot
    title     : Plot title (string)
    save_path : File path where figure is saved
    """
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(8, 6))

    # Convert φ array to degrees
    phi_degs = np.degrees(phi_arr)

    # Find the indices for each desired φ
    indices = []
    for angle_deg in desired_phi_degs:
        idx = np.argmin(np.abs(phi_degs - angle_deg))
        indices.append(idx)

    # Use a colormap
    colors = plt.cm.viridis(np.linspace(0, 1, len(indices)))

    for idx_c, jcol in enumerate(indices):
        # Extract the column => fixed φ => intensity vs. θ
        I_theta = intensity_2D[:, jcol].copy()

        # Optional: normalize each curve
        max_val = np.max(I_theta)
        if max_val > 0:
            I_theta /= max_val

        ax.plot(
            theta_arr, I_theta,
            marker='o', markersize=4,
            color=colors[idx_c],
            label=f"φ = {phi_degs[jcol]:.1f}°"
        )

    ax.set_title(title, fontsize=10)
    ax.grid(True)
    ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1.0), fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)

def plot_3d_cylindrical_surface(phi_vals, z_vals, intensity, title_prefix, save_path,
                            vmin=None, vmax=None):
    """
    Plot 3D cylindrical far-field intensity as a surface with φ as angle and z as axis.

    Parameters:
      phi_vals : 1D array of azimuthal angles φ (rad)
      z_vals   : 1D array of z coordinates (m)
      intensity: 2D array (n_phi, n_z) of normalized intensity
      title_prefix : Title of the plot
      save_path    : File path to save figure
      vmin, vmax   : Optional color limits
    """
    fig = None
    try:
        Phi_2D, Z_2D = np.meshgrid(phi_vals, z_vals, indexing='ij')  # shape = (n_phi, n_z)
        R = intensity

        X = R * np.cos(Phi_2D)
        Y = R * np.sin(Phi_2D)
        Z = Z_2D

        if vmin is None: vmin = np.min(R)
        if vmax is None: vmax = np.max(R)
        if np.isclose(vmin, vmax): vmax = vmin + 1e-9

        fig = plt.figure(figsize=(12, 6))
        ax = fig.add_subplot(111, projection='3d')
        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
        colors = plt.cm.plasma(norm(R))
        surf = ax.plot_surface(X, Y, Z, facecolors=colors, linewidth=0, antialiased=False)

        ax.set_title(title_prefix)
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=30, azim=60)

        mappable = mpl.cm.ScalarMappable(norm=norm, cmap='plasma')
        mappable.set_array([])
        fig.colorbar(mappable, ax=ax, shrink=0.6, pad=0.1).set_label("Intensity")

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"Saved 3D cylindrical surface plot to: {save_path}")
    except Exception as e:
        print(f"Error generating cylindrical surface plot: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if fig: plt.close(fig)
