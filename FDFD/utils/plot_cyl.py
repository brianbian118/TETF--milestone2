
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401 (for 3D plots)
import matplotlib
matplotlib.use('Agg')
# Base class for shared style
# ----------------------------
class PlotStyle:
    """
    Manage global plot styles across all plotter classes.
    """
    STYLES = {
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
        'dark': {
            'mpl_style': 'dark_background',
            'axes.facecolor': 'none',
            'figure.facecolor': '#000000',
            'axes.labelcolor': 'white',
            'xtick.color': 'white',
            'ytick.color': 'white',
            'grid.color': 'gray',
            'grid.alpha': 0.2,
            'axes3d.grid': True,
        }
    }

    @staticmethod
    def apply(style_name: str = 'light', font_size: int = 18):
        style = PlotStyle.STYLES.get(style_name, PlotStyle.STYLES['light'])
        plt.style.use(style['mpl_style'])
        mpl.rcParams['font.size'] = font_size
        mpl.rcParams['axes.labelsize'] = font_size
        mpl.rcParams['xtick.labelsize'] = font_size // 1.5
        mpl.rcParams['ytick.labelsize'] = font_size // 1.5
        mpl.rcParams['legend.fontsize'] = font_size // 1.5
        mpl.rcParams['figure.titlesize'] = font_size
        for key, val in style.items():
            if key == 'mpl_style':
                continue
            mpl.rcParams[key] = val
        mpl.rcParams['axes.prop_cycle'] = mpl.cycler(color=plt.cm.tab10.colors)


# -------------------------------
# Plot2D_Cylindrical: 2D routines
# -------------------------------
class Plot2D_Cylindrical:
    """
    2D plotting routines in cylindrical coordinates (r, phi, z).
    - plot_cylindrical_polar:    polar plot at a fixed z (e.g. z=0).
    - plot_axial_profile:        z-profile at a fixed phi (e.g. phi=0).
    - plot_cylindrical_heatmap:  heatmap in (phi,z) coordinates.
    """
    def __init__(self, results_dir: str = None, style='light', font_size=18):
        self.results_dir = results_dir or os.getcwd()
        os.makedirs(self.results_dir, exist_ok=True)
        self.style = style
        self.font_size = font_size
        PlotStyle.apply(self.style, self.font_size)

    @staticmethod
    def _normalize(array: np.ndarray) -> np.ndarray:
        """
        Normalize array by its maxima, for plotting.
        """
        maxv = np.max(np.abs(array))
        return array / maxv if maxv > 1e-15 else array

    def plot_cylindrical_polar(
        self,
        data: np.ndarray,
        r: np.ndarray,
        phi: np.ndarray,
        z: np.ndarray,
        target_z: float = 0.0,
        title: str = "Cylindrical Polar Plot",
        save_name: str = None
    ) -> None:
        """
        Make a polar plot (I vs. phi) at the z-layer closest to target_z.

        Parameters:
        -----------
        data : 3D array of shape (Nr, Nphi, Nz)
            e.g. data[r_idx, phi_idx, z_idx]
        r : 1D array of length Nr
        phi : 1D array of length Nphi (in radians)
        z : 1D array of length Nz
        target_z : float, desired z-level. Finds nearest z index.
        title : str, figure title.
        save_name : str or None. If None, uses sanitized(title)+"_polar.png".
        """
        PlotStyle.apply(self.style, self.font_size)

        # Convert to NumPy arrays
        data_arr = np.asarray(data)
        r_arr = np.asarray(r)
        phi_arr = np.asarray(phi)
        z_arr = np.asarray(z)

        # Find the z index nearest to target_z
        z_idx = np.argmin(np.abs(z_arr - target_z))

        # Extract 2D slice at that z: shape = (Nr, Nphi)
        slice2d = np.abs(data_arr[:, :, z_idx])   # magnitude
        # We want intensity around the circle: choose r=0 or average over r?
        # Typically for far-field, we only have I(phi) at fixed r. 
        # If data_arr is (Nr, Nphi, Nz) and data is independent of r for polar, pick r=closest-to-some reference
        # If data_arr is already (Nphi, Nz), just drop r dimension. We'll assume data_arr[r,phi,z] has r dimension 
        # but we want r=lowest index (r=0) or maybe r=first available. 
        # For now: pick the **outermost** r (highest r) slice if the user provided r dimension.
        #   (Often cylindrical far-field has shape (Nphi, Nz) already, so Nr=1.)
        if slice2d.ndim == 2:
            Nr, Nphi = slice2d.shape
            if Nr > 1:
                # pick the largest‐r index (Nr-1)
                I_vs_phi = self._normalize(slice2d[-1, :])
            else:
                I_vs_phi = self._normalize(slice2d[0, :])
        else:
            # If data was 2D already (phi,z), reshape so that slice2d[phi]
            slice2d = slice2d.reshape((slice2d.shape[-1],))  # fallback
            I_vs_phi = self._normalize(slice2d)

        # Extend phi so that the curve closes
        phi_ext = np.concatenate([phi_arr, phi_arr[0] + 2*np.pi])
        I_ext = np.concatenate([I_vs_phi, I_vs_phi[0:1]])

        # Plot
        fig, ax = plt.subplots(
            figsize=(8, 8),
            subplot_kw={'projection':'polar'}
        )
        ax.plot(phi_ext, I_ext, linewidth=2.5, color='blue')
        ax.set_title(f"{title}\n(z ≈ {z_arr[z_idx]:.2e})", fontsize=self.font_size)
        ax.set_rticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_rlabel_position(45)
        ax.grid(True, alpha=0.7)

        if save_name is None:
            safe = re.sub(r'[^\w\-\.]', '_', title)
            save_name = f"{safe}_polar.png"
        outpath = os.path.join(self.results_dir, save_name)
        fig.savefig(outpath, dpi=300, bbox_inches='tight')
        plt.close(fig)

    def plot_axial_profile(
        self,
        data: np.ndarray,
        r: np.ndarray,
        phi: np.ndarray,
        z: np.ndarray,
        target_phi: float = 0.0,
        title: str = "Axial (z) Profile",
        save_name: str = None
    ) -> None:
        """
        Plot intensity vs. z at ϕ ≈ target_phi (collapsing r dimension if needed).

        Parameters:
        -----------
        data : 3D array, shape (Nr, Nphi, Nz)
        r : 1D array of length Nr
        phi : 1D array of length Nphi (radians)
        z : 1D array of length Nz
        target_phi : float, desired phi (in radians). Finds nearest index in phi.
        title : str
        save_name : str or None
        """
        PlotStyle.apply(self.style, self.font_size)

        data_arr = np.asarray(data)
        r_arr = np.asarray(r)
        phi_arr = np.asarray(phi)
        z_arr = np.asarray(z)

        # Find phi index closest to target_phi
        phi_idx = np.argmin(np.abs(phi_arr - target_phi))

        # Extract 2D slice vs. z: shape (Nr, Nz)
        slice2d = np.abs(data_arr[:, phi_idx, :])

        # If Nr > 1, maybe we want r = largest radius (far-field). Otherwise collapse via sum/average
        Nr = slice2d.shape[0]
        if Nr > 1:
            # take r=outermost (index Nr-1)
            I_vs_z = self._normalize(slice2d[-1, :])
        else:
            I_vs_z = self._normalize(slice2d[0, :])

        # Plot I_vs_z vs. z
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(z_arr, I_vs_z, linewidth=2.5, color='red')
        ax.set_xlabel("z (m)", fontsize=self.font_size)
        ax.set_ylabel("Normalized Intensity", fontsize=self.font_size)
        ax.set_title(f"{title}  (ϕ ≈ {np.degrees(phi_arr[phi_idx]):.1f}°)", fontsize=self.font_size)
        ax.grid(True, alpha=0.7)

        if save_name is None:
            safe = re.sub(r'[^\w\-\.]', '_', title)
            save_name = f"{safe}_axial_profile.png"
        outpath = os.path.join(self.results_dir, save_name)
        fig.savefig(outpath, dpi=300, bbox_inches='tight')
        plt.close(fig)

    def plot_cylindrical_heatmap(
        self,
        data: np.ndarray,
        r: np.ndarray,
        phi: np.ndarray,
        z: np.ndarray,
        title: str = "Cylindrical Heatmap",
        save_name: str = None
    ) -> None:
        """
        Create a heatmap of |data| in (ϕ,z) space, collapsing r if Nr>1.

        Parameters:
        -----------
        data : 3D array, shape (Nr, Nphi, Nz)
        r : 1D array of length Nr
        phi : 1D array of length Nphi (radians)
        z : 1D array of length Nz
        title : str
        save_name : str or None
        """
        PlotStyle.apply(self.style, self.font_size)

        data_arr = np.asarray(data)
        phi_arr = np.asarray(phi)
        z_arr = np.asarray(z)

        # Collapse r-dimension by taking max over r (just as an example).
        # If data is already shape (Nphi,Nz), Nr=1 and this just squeezes.
        collapsed = np.max(np.abs(data_arr), axis=0)  # shape = (Nphi, Nz)

        # Convert to dB: 20*log10
        normed = self._normalize(collapsed)
        dB = 20 * np.log10(np.clip(normed, 1e-6, 1.0))

        # Convert phi from radians → degrees for labeling
        phi_deg = np.degrees(phi_arr)

        fig, ax = plt.subplots(figsize=(12, 8))
        pcm = ax.pcolormesh(
            phi_deg,
            z_arr,
            dB.T,  # note: pcolormesh expects [z, phi] if we want phi on x-axis
            cmap='jet',
            vmin=-40,
            vmax=0,
            shading='auto'
        )
        cbar = fig.colorbar(pcm, ax=ax, label='Normalized Intensity (dB)', pad=0.02)
        ax.set_xlabel("ϕ (deg)", fontsize=self.font_size)
        ax.set_ylabel("z (m)", fontsize=self.font_size)
        ax.set_title(title, fontsize=self.font_size)

        # Mark primary lines: ϕ=0°, ϕ=180°, z=0
        phi0_deg = phi_deg[np.argmin(np.abs(phi_arr))]
        phi180_deg = phi_deg[np.argmin(np.abs(phi_arr - np.pi))]
        z0 = 0.0 if np.min(np.abs(z_arr)) < 1e-8 else z_arr[len(z_arr)//2]

        ax.axvline(x=phi0_deg, color='red', linestyle='--', alpha=0.7,
                   label=f'ϕ={phi0_deg:.1f}°')
        ax.axvline(x=phi180_deg, color='red', linestyle='-.', alpha=0.7,
                   label=f'ϕ={phi180_deg:.1f}°')
        ax.axhline(y=z0, color='blue', linestyle='--', alpha=0.7,
                   label=f'z={z0:.2e} m')
        ax.legend(loc='upper right')
        ax.grid(True, linestyle='--', alpha=0.5)

        if save_name is None:
            safe = re.sub(r'[^\w\-\.]', '_', title)
            save_name = f"{safe}_heatmap.png"
        outpath = os.path.join(self.results_dir, save_name)
        fig.savefig(outpath, dpi=300, bbox_inches='tight')
        plt.close(fig)


# ---------------------------------
# Plot3D_Cylindrical: 3D routines
# ---------------------------------
class Plot3D_Cylindrical:
    """
    3D plotting routines in cylindrical coordinates:
    - plot_surface_with_caps:      full cylinder + top/bottom discs.
    - plot_surface_annular_caps:   cylinder + thin annular rim on end caps.
    - scatter_cylindrical_lobe:    a “lobe” surface where radius(r,ϕ)=shrink+bump·I(r,ϕ).
    """
    def __init__(self, results_dir: str = None, style='light', font_size=18):
        self.results_dir = results_dir or os.getcwd()
        os.makedirs(self.results_dir, exist_ok=True)
        self.style = style
        self.font_size = font_size
        PlotStyle.apply(self.style, self.font_size)

    def _set_equal_aspect_3d(self, ax, Xs, Ys, Zs):
        """
        Force equal aspect ratio for a 3D Axes, given lists of coordinate arrays.
        """
        all_x = np.concatenate([x.ravel() for x in Xs])
        all_y = np.concatenate([y.ravel() for y in Ys])
        all_z = np.concatenate([z.ravel() for z in Zs])
        if all_x.size == 0 or all_y.size == 0 or all_z.size == 0:
            ax.set_box_aspect([1, 1, 1])
            return

        x_min, x_max = all_x.min(), all_x.max()
        y_min, y_max = all_y.min(), all_y.max()
        z_min, z_max = all_z.min(), all_z.max()
        rx, ry, rz = x_max - x_min, y_max - y_min, z_max - z_min
        R = max(rx, ry, rz, 1e-6)
        x_mid = 0.5 * (x_max + x_min)
        y_mid = 0.5 * (y_max + y_min)
        z_mid = 0.5 * (z_max + z_min)
        ax.set_xlim(x_mid - R/2, x_mid + R/2)
        ax.set_ylim(y_mid - R/2, y_mid + R/2)
        ax.set_zlim(z_mid - R/2, z_mid + R/2)
        ax.set_box_aspect([1, 1, 1])

    def plot_surface_with_caps(
        self,
        z: np.ndarray,
        phi: np.ndarray,
        I_side: np.ndarray,
        r_cap: np.ndarray,
        phi_cap: np.ndarray,
        I_top: np.ndarray,
        I_bot: np.ndarray,
        R: float,
        title: str = "3D Cylinder + Caps",
        save_name: str = None
    ) -> None:
        """
        Plot a full cylinder of radius R, height = len(z) steps (provided in z),
        plus full‐disc end caps (I_top at z=+R, I_bot at z=−R).

        Parameters:
        -----------
        z : 1D array of length Nz (z-coordinate along cylinder axis)
        phi : 1D array of length Nphi (azimuthal angles in radians)
        I_side : 2D array shape (Nphi, Nz) of side-surface intensity
        r_cap : 1D array of length Nr_cap (radial positions for end caps)
        phi_cap : 1D array of length Nphi (must match phi)
        I_top : 2D array shape (Nr_cap, Nphi) for z=+R end cap
        I_bot : 2D array shape (Nr_cap, Nphi) for z=−R end cap
        R : float, radius of the cylinder
        title : str
        save_name : str or None
        """
        PlotStyle.apply(self.style, self.font_size)

        z_arr = np.asarray(z)
        phi_arr = np.asarray(phi)
        R_caps = np.asarray(r_cap)
        phi_cap_arr = np.asarray(phi_cap)

        I_side_arr = np.asarray(I_side)   # shape = (Nphi, Nz)
        I_top_arr  = np.asarray(I_top)    # shape = (Nr_cap, Nphi)
        I_bot_arr  = np.asarray(I_bot)

        # Raise an error if phi and phi_cap do not match
        if not np.allclose(phi_arr, phi_cap_arr):
            raise ValueError("phi (used for side) must match phi_cap (used for end caps).")

        # Convert masked arrays if any
        def _unmask(a):
            return a.filled(0) if isinstance(a, np.ma.MaskedArray) else a
        I_side_arr = _unmask(I_side_arr)
        I_top_arr = _unmask(I_top_arr)
        I_bot_arr = _unmask(I_bot_arr)

        # Build side‐surface coordinates (stitch phi seam)
        if not np.isclose(phi_arr[0], phi_arr[-1]):
            phi_closed = np.concatenate([phi_arr, phi_arr[0:1] + 2*np.pi])
            I_side_closed = np.concatenate([I_side_arr, I_side_arr[0:1, :]], axis=0)
        else:
            phi_closed = phi_arr
            I_side_closed = I_side_arr

        PHI_s, Z_s = np.meshgrid(phi_closed, z_arr, indexing='ij')
        X_s = R * np.cos(PHI_s)
        Y_s = R * np.sin(PHI_s)

        # Build full caps
        if not np.isclose(phi_cap_arr[0], phi_cap_arr[-1]):
            phi_cap_closed = np.concatenate([phi_cap_arr, phi_cap_arr[0:1] + 2*np.pi])
            I_top_closed = np.concatenate([I_top_arr, I_top_arr[:, 0:1]], axis=1)
            I_bot_closed = np.concatenate([I_bot_arr, I_bot_arr[:, 0:1]], axis=1)
        else:
            phi_cap_closed = phi_cap_arr
            I_top_closed = I_top_arr
            I_bot_closed = I_bot_arr

        # Mesh for end caps: (Phi_cap_closed, R_caps)
        PHI_c, Rg = np.meshgrid(phi_cap_closed, R_caps, indexing='ij')
        X_c = Rg * np.cos(PHI_c)
        Y_c = Rg * np.sin(PHI_c)
        Z_top = np.full_like(X_c, +R)
        Z_bot = np.full_like(X_c, -R)

        # Normalize color mapping from 0..1
        flat_side = np.nan_to_num(I_side_closed).ravel()
        vmin_side, vmax_side = flat_side.min(), flat_side.max()
        if vmax_side <= vmin_side:
            vmax_side = vmin_side + 1e-6
        norm_side = Normalize(vmin=vmin_side, vmax=vmax_side)

        flat_caps = np.concatenate([
            np.nan_to_num(I_top_closed).ravel(),
            np.nan_to_num(I_bot_closed).ravel()
        ])
        vmin_caps, vmax_caps = flat_caps.min(), flat_caps.max()
        if vmax_caps <= vmin_caps:
            vmax_caps = vmin_caps + 1e-6
        norm_caps = Normalize(vmin=vmin_caps, vmax=vmax_caps)

        cmap = plt.cm.viridis

        # Set up three‐view figure: Perspective, Front, Top
        views = [(30, 45), (0, 0), (90, 0)]
        view_titles = ["Perspective", "Front View", "Top View"]

        fig = plt.figure(figsize=(18, 6))
        fig.suptitle(title, fontsize=self.font_size + 2)

        for i, (elev, azim) in enumerate(views):
            ax = fig.add_subplot(1, 3, i+1, projection='3d')
            # Side surface
            ax.plot_surface(
                X_s, Y_s, Z_s,
                facecolors=cmap(norm_side(I_side_closed)),
                rstride=1, cstride=1, antialiased=False, shade=False
            )
            # Top cap
            ax.plot_surface(
                X_c, Y_c, Z_top,
                facecolors=cmap(norm_caps(I_top_closed.T)),
                rstride=1, cstride=1, antialiased=False, shade=False
            )
            # Bottom cap
            ax.plot_surface(
                X_c, Y_c, Z_bot,
                facecolors=cmap(norm_caps(I_bot_closed.T)),
                rstride=1, cstride=1, antialiased=False, shade=False
            )

            ax.view_init(elev=elev, azim=azim)
            ax.set_title(view_titles[i], fontsize=self.font_size - 2)
            ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
            self._set_equal_aspect_3d(ax, [X_s, X_c], [Y_s, Y_c], [Z_s, Z_top, Z_bot])

        # Shared colorbar on right
        cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        # We choose to show side‐colormap (you may also split into two colorbars)
        m_side = mpl.cm.ScalarMappable(cmap=cmap, norm=norm_side)
        m_side.set_array(flat_side)
        fig.colorbar(m_side, cax=cax, label='Side Intensity')

        fig.subplots_adjust(left=0.03, right=0.9, top=0.88, bottom=0.05, wspace=0.05)
        if save_name is None:
            safe = re.sub(r'[^\w\-\.]', '_', title)
            save_name = f"{safe}_3Dcylinder_caps.png"
        outpath = os.path.join(self.results_dir, save_name)
        fig.savefig(outpath, dpi=300)
        plt.close(fig)

    def plot_surface_annular_caps(
        self,
        z: np.ndarray,
        phi: np.ndarray,
        I_side: np.ndarray,
        r_cap: np.ndarray,
        phi_cap: np.ndarray,
        I_top: np.ndarray,
        I_bot: np.ndarray,
        R: float,
        title: str = "3D Cylinder + Annular Caps",
        save_name: str = None
    ) -> None:
        """
        Plot the same as plot_surface_with_caps, except each end cap is only a thin annulus
        at r=R (so that φ-variation is visible on a very thin ring). 
        """
        PlotStyle.apply(self.style, self.font_size)

        z_arr = np.asarray(z)
        phi_arr = np.asarray(phi)
        R_caps = np.asarray(r_cap)
        phi_cap_arr = np.asarray(phi_cap)

        I_side_arr = np.asarray(I_side)   # shape = (Nphi, Nz)
        I_top_arr  = np.asarray(I_top)    # shape = (Nr_cap, Nphi)
        I_bot_arr  = np.asarray(I_bot)

        if not np.allclose(phi_arr, phi_cap_arr):
            raise ValueError("phi (side) must match phi_cap (end caps).")

        def _unmask(a):
            return a.filled(0) if isinstance(a, np.ma.MaskedArray) else a
        I_side_arr = _unmask(I_side_arr)
        I_top_arr = _unmask(I_top_arr)
        I_bot_arr = _unmask(I_bot_arr)

        # Side surface (same as before)
        if not np.isclose(phi_arr[0], phi_arr[-1]):
            phi_closed = np.concatenate([phi_arr, phi_arr[0:1] + 2*np.pi])
            I_side_closed = np.concatenate([I_side_arr, I_side_arr[0:1, :]], axis=0)
        else:
            phi_closed = phi_arr
            I_side_closed = I_side_arr
        PHI_s, Z_s = np.meshgrid(phi_closed, z_arr, indexing='ij')
        X_s = R * np.cos(PHI_s)
        Y_s = R * np.sin(PHI_s)

        # Annular rim: we only take the **outermost** r‐value from R_caps → call it R
        # We build a tiny dr = 0.01*R to show a thin ring
        dr = R * 0.01
        Rs = np.array([R - dr, R])

        # Extract outer edge intensities for top/bottom
        I_ring_top = I_top_arr[-1, :]   # shape = (Nphi,)
        I_ring_bot = I_bot_arr[-1, :]   # shape = (Nphi,)

        if not np.isclose(phi_cap_arr[0], phi_cap_arr[-1]):
            phi_cap_closed = np.concatenate([phi_cap_arr, phi_cap_arr[0:1] + 2*np.pi])
            I_ring_top_closed = np.concatenate([I_ring_top, I_ring_top[0:1]], axis=0)
            I_ring_bot_closed = np.concatenate([I_ring_bot, I_ring_bot[0:1]], axis=0)
        else:
            phi_cap_closed = phi_cap_arr
            I_ring_top_closed = I_ring_top
            I_ring_bot_closed = I_ring_bot

        PHI_c, Rg = np.meshgrid(phi_cap_closed, Rs, indexing='ij')
        X_c = Rg * np.cos(PHI_c)
        Y_c = Rg * np.sin(PHI_c)
        Z_top = np.full_like(X_c, +R)
        Z_bot = np.full_like(X_c, -R)

        # Color‐mapping
        flat_side = np.nan_to_num(I_side_closed).ravel()
        vmin_side, vmax_side = flat_side.min(), flat_side.max()
        if vmax_side <= vmin_side:
            vmax_side = vmin_side + 1e-6
        norm_side = Normalize(vmin=vmin_side, vmax=vmax_side)

        flat_rings = np.concatenate([I_ring_top_closed, I_ring_bot_closed])
        vmin_ring, vmax_ring = flat_rings.min(), flat_rings.max()
        if vmax_ring <= vmin_ring:
            vmax_ring = vmin_ring + 1e-6
        norm_ring = Normalize(vmin=vmin_ring, vmax=vmax_ring)

        cmap = plt.cm.viridis

        views = [(30, 45), (0, 0), (90, 0)]
        view_titles = ["Perspective", "Front View", "Top View"]
        fig = plt.figure(figsize=(18, 6))
        fig.suptitle(title, fontsize=self.font_size + 2)

        for i, (elev, azim) in enumerate(views):
            ax = fig.add_subplot(1, 3, i+1, projection='3d')
            # Side
            ax.plot_surface(
                X_s, Y_s, Z_s,
                facecolors=cmap(norm_side(I_side_closed)),
                rstride=1, cstride=1, antialiased=False, shade=False
            )
            # Top ring
            I_top_grid = np.tile(I_ring_top_closed[:, None], (1, 2))  # shape (Nphi+1,2)
            face_t = cmap(norm_ring(I_top_grid))
            ax.plot_surface(
                X_c, Y_c, Z_top,
                facecolors=face_t,
                rstride=1, cstride=1, antialiased=False, shade=False
            )
            # Bottom ring
            I_bot_grid = np.tile(I_ring_bot_closed[:, None], (1, 2))
            face_b = cmap(norm_ring(I_bot_grid))
            ax.plot_surface(
                X_c, Y_c, Z_bot,
                facecolors=face_b,
                rstride=1, cstride=1, antialiased=False, shade=False
            )

            ax.view_init(elev=elev, azim=azim)
            ax.set_title(view_titles[i], fontsize=self.font_size - 2)
            ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
            self._set_equal_aspect_3d(ax, [X_s, X_c], [Y_s, Y_c], [Z_s, Z_top, Z_bot])

        # Colorbar on the right (for side only)
        cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        m_side = mpl.cm.ScalarMappable(cmap=cmap, norm=norm_side)
        m_side.set_array(flat_side)
        fig.colorbar(m_side, cax=cax, label='Side Intensity')

        fig.subplots_adjust(left=0.03, right=0.9, top=0.88, bottom=0.05, wspace=0.05)
        if save_name is None:
            safe = re.sub(r'[^\w\-\.]', '_', title)
            save_name = f"{safe}_3Dcylinder_annular_caps.png"
        outpath = os.path.join(self.results_dir, save_name)
        fig.savefig(outpath, dpi=300)
        plt.close(fig)

    def scatter_cylindrical_lobe(
        self,
        r: np.ndarray,
        phi: np.ndarray,
        I: np.ndarray,
        shrink: float = 0.0,
        bump: float = 1.0,
        title: str = "Cylindrical Lobe",
        save_name: str = None
    ) -> None:
        """
        Plot a “cylindrical lobe” surface: radius = shrink + bump·I(r,phi).

        Parameters:
        -----------
        r : 1D array of length Nr
        phi : 1D array of length Nphi (in radians)
        I : 2D array shape (Nr, Nphi), intensity values
        shrink : float, base radius
        bump : float, multiplier for the intensity
        title : str
        save_name : str or None
        """
        PlotStyle.apply(self.style, self.font_size)

        r_arr = np.asarray(r)
        phi_arr = np.asarray(phi)
        I_arr = np.asarray(I)

        # Ensure I has correct shape
        if I_arr.shape != (r_arr.size, phi_arr.size):
            raise ValueError("I must have shape (len(r), len(phi))")

        # Compute radius at each (r,phi)
        R_surface = shrink + bump * I_arr   # shape = (Nr, Nphi)

        # Spherical → Cartesian: 
        # Actually, for a cylindrical “lobe”, we treat (r,phi) as polar coords in the XY-plane. 
        # So X = R_surface * cos(phi), Y = R_surface * sin(phi), Z = ???  
        # Typically, one uses Z=r (if “r” was truly the cylinder axis) and R_surface is radial variation. 
        # But if the intent is that “r” is the radial coordinate and “phi” the azimuth, we must decide how to place Z. 
        # Common choice: interpret the first dimension of I_arr as “z” (height) and second as “phi”. If that’s the case, rename “r”→“z_arr”. 
        # We will assume:   r_arr  really is “z” axis (height), and phi_arr is the circular coordinate. 
        # Then: X = (shrink + bump·I_arr) * cos(phi), Y = (shrink + bump·I_arr) * sin(phi), Z = z_arr (broadcast).
        # In other words, r_arr is vertical axis, not radius. We just map “lobe” onto a cylindrical surface of varying radius. 
        # 
        # If this is correct, do:
        Z = np.repeat(r_arr[None, :], phi_arr.size, axis=0)    # shape = (Nphi, Nr)
        PHI, Z_mesh = np.meshgrid(phi_arr, r_arr, indexing='ij')  # PHI.shape=(Nphi, Nr), Z_mesh same
        R_surf = shrink + bump * I_arr   # shape = (Nr, Nphi)

        # Convert to Cartesian for plotting:
        X_surf = R_surf.T * np.cos(PHI.T)   # shape = (Nr, Nphi)
        Y_surf = R_surf.T * np.sin(PHI.T)   # shape = (Nr, Nphi)
        Z_surf = Z_mesh.T                    # shape = (Nr, Nphi)

        # Color‐norm
        I_flat = np.nan_to_num(I_arr).ravel()
        vmin, vmax = I_flat.min(), I_flat.max()
        if vmax <= vmin:
            vmax = vmin + 1e-6
        norm = Normalize(vmin=vmin, vmax=vmax)
        cmap = plt.cm.viridis

        # Three views: Perspective, Front, Top
        views = [(30, 45), (0, 0), (90, 0)]
        view_titles = ["Perspective", "Front View", "Top View"]

        fig = plt.figure(figsize=(18, 6))
        fig.suptitle(title, fontsize=self.font_size + 2)

        for i, (elev, azim) in enumerate(views):
            ax = fig.add_subplot(1, 3, i+1, projection='3d')
            ax.plot_surface(
                X_surf, Y_surf, Z_surf,
                facecolors=cmap(norm(I_arr)),
                rcount=max(2, Z_surf.shape[0]//2),
                ccount=max(2, Z_surf.shape[1]//2),
                linewidth=0, antialiased=False, shade=False
            )
            ax.view_init(elev=elev, azim=azim)
            ax.set_title(view_titles[i], fontsize=self.font_size - 2)
            ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
            self._set_equal_aspect_3d(ax, [X_surf], [Y_surf], [Z_surf])

        # Shared colorbar
        cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        mappable = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
        mappable.set_array(I_flat)
        fig.colorbar(mappable, cax=cax, label='Intensity')

        fig.subplots_adjust(left=0.03, right=0.9, top=0.88, bottom=0.05, wspace=0.05)
        if save_name is None:
            safe = re.sub(r'[^\w\-\.]', '_', title)
            save_name = f"{safe}_scatter_cylindrical.png"
        outpath = os.path.join(self.results_dir, save_name)
        fig.savefig(outpath, dpi=300)
        plt.close(fig)
def plot_cylindrical_device_xz(
    pml_obj,
    eps3d,
    r_vals,
    phi_vals,
    z_vals,
    results_dir=".",
    filename="cylinder_full_xz"
):
    """
    1) Assumes eps3d was already built with `mask_inside = (X^2+Y^2)<=r_phys^2`.
       (i.e. a straight‐wall cylinder in cylindrical coords).
    2) Extracts the phi=0 slice:  eps_slice(r,z) = Re{eps3d[:,0,:]}.
    3) Builds a PML mask at phi=0 (where |s_r-1|>threshold).
    4) Mirrors that r>=0 data into x<0 so that X runs from -R to +R.
    5) Draws a pcolormesh of Re{ε} over x vs. z, then overlays gray where PML is active.
    """

    import os
    from matplotlib import pyplot as plt
    import numpy as np

    # 1) Make sure output folder exists
    os.makedirs(results_dir, exist_ok=True)

    # 2) Grab shapes
    Nr, Nphi, Nz = eps3d.shape

    # 3) φ = 0 slice of ε (real part):
    eps_slice = np.real(eps3d[:, 0, :])    # (Nr, Nz)

    # 4) Build PML mask at φ=0
    s_r, s_phi, s_z = pml_obj.get_pml()
    s_r_slice = s_r[:, 0, :]               # (Nr, Nz)
    threshold = 1e-3
    pml_mask  = np.abs(s_r_slice - 1.0) > threshold

    # 5) Mirror “r≥0” → “x<0” so x spans [-R, +R].
    eps_left  = np.flipud(eps_slice)     # flip r-axis → (Nr, Nz)
    pml_left  = np.flipud(pml_mask)      # same shape
    eps_full  = np.vstack((eps_left, eps_slice))  # shape (2*Nr, Nz)
    pml_full  = np.vstack((pml_left, pml_mask))   # shape (2*Nr, Nz)

    # 6) Build x‐coordinates (cell centers) from -r_max to +r_max
    dr   = r_vals[1] - r_vals[0]
    x_neg_centers = -r_vals[::-1]    # e.g. [ -r_{Nr-1}, …, -r_1, -r_0 ]
    x_pos_centers =  r_vals[:]       # [ r_0, r_1, …, r_{Nr-1} ]
    x_centers     = np.concatenate((x_neg_centers, x_pos_centers))  # length = 2*Nr

    # 7) Build “cell edges” from x_centers
    x_edges = np.concatenate(([x_centers[0] - dr/2], x_centers + dr/2))  # length = 2*Nr + 1

    # 8) Build z edges
    dz      = z_vals[1] - z_vals[0]
    z_edges = np.concatenate(([z_vals[0] - dz/2], z_vals + dz/2))         # length = Nz + 1

    # 9) Plot Re{ε(x,z)} via pcolormesh
    fig, ax = plt.subplots(figsize=(6,5))

    pcm = ax.pcolormesh(
        x_edges,
        z_edges,
        eps_full.T,     # transpose → shape (Nz, 2*Nr)
        cmap="viridis",
        shading="auto"
    )
    cbar = fig.colorbar(pcm, ax=ax, pad=0.03)
    cbar.set_label("Re {ε(x,z)}", rotation=270, labelpad=12)

    # 10) Overlay the PML as semi‐transparent gray
    ax.imshow(
        pml_full.T,        # shape = (Nz, 2*Nr)
        origin="lower",
        cmap="gray",
        alpha=0.4,
        extent=(x_edges[0], x_edges[-1], z_edges[0], z_edges[-1]),
        aspect="auto"
    )

    # 11) Labels
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_title("Re{ε} + PML (full x–z slice)")

    # 12) Save + show
    outpath = os.path.join(results_dir, f"{filename}.png")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.show()

    print(f"[i] Saved combined ε+PML figure to:\n    {outpath}")

def plot_combined_pml_epsilon_cylindrical(
    pml_obj,
    eps3d,
    r_vals,
    phi_vals,
    z_vals,
    results_dir=".",
    title="combined_pml_epsilon_cylindrical"
):
    """
    Plot a single (r, z) slice (at φ = 0) of:
      1) the real part of ε(r,φ,z),
      2) a gray overlay wherever the PML is active (|s_r - 1| > threshold).

    Inputs:
       pml_obj    : instance of CalcPML3D
       eps3d      : complex‐valued array of shape (Nr, Nphi, Nz)
                    i.e. ε(r, φ, z)
       r_vals     : 1D array of length Nr (cell centers: (i+0.5)*dr)
       phi_vals   : 1D array of length Nphi
       z_vals     : 1D array of length Nz (centered around zero)
       results_dir: directory to save the PNG
       title      : base filename (PNG) and also the plot’s title

    Behavior:
      • Extracts φ_index = 0 (i.e. the φ = 0 slice).
      • Builds a colormap of Re{ε[:,0,:]} over r vs. z.
      • Pulls out s_r[:,0,:] from pml_obj.get_pml(), and flags any |s_r - 1| > 1e-3
        as “in PML.”
      • Overlays a semi‐transparent gray mask in all r–z cells where PML is active.
      • Saves “<results_dir>/<title>.png” and shows it on screen.
    """
    # 1) Make sure the results directory exists
    os.makedirs(results_dir, exist_ok=True)

    # 2) Extract shapes
    Nr, Nphi, Nz = eps3d.shape

    # 3) Take φ = 0 slice of ε(r, φ, z).  This is real‐part only:
    phi_index = 0
    eps_slice = np.real(eps3d[:, phi_index, :])   # shape = (Nr, Nz)

    # 4) Retrieve the PML scaling arrays (shape = Nr × Nphi × Nz each)
    s_r, s_phi, s_z = pml_obj.get_pml()

    #    At φ = 0:
    s_r_slice = s_r[:, phi_index, :]            # shape = (Nr, Nz)

    # 5) Build a boolean mask of where the PML is active.
    #    We say “PML is on” whenever |s_r - 1.0| > threshold.
    #    (In the “core” region, s_r ≈ 1 exactly, so this flags only the PML annulus.)
    threshold = 1e-3
    pml_mask = np.abs(s_r_slice - 1.0) > threshold   # shape = (Nr, Nz)

    # 6) Build edges for r and z so that pcolormesh will plot correctly.
    #    r_vals and z_vals are cell centers; we need edges of size (Nr+1) and (Nz+1).
    #
    #    dr = spacing in r,  dz = spacing in z
    dr = r_vals[1] - r_vals[0]
    dz = z_vals[1] - z_vals[0]

    #    r_edges goes from (r_vals[0] - dr/2) up to (r_vals[-1] + dr/2).
    r_edges = np.concatenate((
        [r_vals[0] - dr/2],
        r_vals + dr/2
    ))  # length = Nr + 1

    #    z_edges goes from (z_vals[0] - dz/2) up to (z_vals[-1] + dz/2).
    z_edges = np.concatenate((
        [z_vals[0] - dz/2],
        z_vals + dz/2
    ))  # length = Nz + 1

    # 7) Begin plotting
    fig, ax = plt.subplots(figsize=(6, 5))

    # 8) Draw the ε‐colormap (Re{ε(r,z)}).  We must transpose eps_slice so that
    #    rows correspond to z and columns correspond to r (so pcolormesh’s arguments
    #    line up with (x=r, y=z)).
    pcm = ax.pcolormesh(
        r_edges,         # x‐edges
        z_edges,         # y‐edges
        eps_slice.T,     # transpose → shape (Nz, Nr)
        cmap="viridis",
        shading="auto"
    )
    cbar = fig.colorbar(pcm, ax=ax, pad=0.03)
    cbar.set_label("Re {ε(r, φ=0, z)}", rotation=270, labelpad=12)

    # 9) Overlay PML in semi‐transparent gray.  Wherever pml_mask == True,
    #    we place a gray patch on top.  We can do this by an imshow of
    #    a 0/1 mask, with alpha < 1.0.  Because imshow expects (row, col) = (y, x),
    #    we transpose again.  Also, we set origin='lower' so that z increases upward.
    pml_overlay = np.zeros_like(eps_slice, dtype=float)
    pml_overlay[pml_mask] = 1.0  # 1 = “in PML”

    ax.imshow(
        pml_overlay.T,         # shape (Nz, Nr)
        origin="lower",
        cmap="gray",
        alpha=0.4,
        extent=(r_edges[0], r_edges[-1], z_edges[0], z_edges[-1]),
        aspect="auto"
    )

    # 10) Axis formatting
    ax.set_xlabel("r (m)")
    ax.set_ylabel("z (m)")
    ax.set_title("Re{ε} + PML (cylindrical r–z slice)")

    # 11) Save the figure
    outpath = os.path.join(results_dir, f"{title}.png")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.show()

    print(f"[i] Saved combined ε+PML figure to:\n    {outpath}")

# -------------------------------------------------------------------
# visualize_all_cylindrical: a single “all‐in‐one” cylindrical driver
# -------------------------------------------------------------------
def visualize_all_cylindrical(
    # Optional 3D fields: shape (Nx,Ny,Nz) in Cartesian originally,
    # but now we assume the user has passed us their fields already in
    # cylindrical grid form. So Ex_cyl, Ey_cyl, Ez_cyl must be functions
    # of (r,phi,z). We'll treat them exactly like data[r,phi,z].
    # If the user DID NOT provide these, pass None.
    Ex_cyl: np.ndarray = None,
    Ey_cyl: np.ndarray = None,
    Ez_cyl: np.ndarray = None,
    # 1D grids for cylindrical coordinates:
    r_vals: np.ndarray = None,    # length Nr
    phi_vals: np.ndarray = None,  # length Nphi
    z_vals: np.ndarray = None,    # length Nz
    # PML parameters: (Nz_lo, Nz_hi) for z; (Nr_lo,Nr_hi) for r; (Nphi_lo,Nphi_hi) for phi
    # For simplicity we bundle as a 6‐tuple:
    GLOBAL_NPML: tuple = (1, 1, 1, 1, 1, 1),
    BC: tuple = (0, 0, 0),   # boundary conditions in (r,phi,z)
    # Far‐field data (optional):
    far_cyl_data: tuple = None,  # (z_obs, phi_obs, I_cyl(ff)), where I_cyl shape = (Nphi_obs, Nz_obs)
    # “Caps” data (optional):
    cap_data: tuple = None,  # (r_cap, phi_cap, I_top, I_bot)
    # User‐provided options:
    viz_opts: dict = None,       # e.g. {'plot_2d_fields':True, 'plot_polar':True, ...}
    # Directory / title
    results_dir: str = None,
    title_prefix: str = "viz"
) -> None:
    """
    A lean, “cylindrical‐only” visualization driver.  

    1) If viz_opts.get('plot_2d_fields') is True and Ex_cyl/Ey_cyl/Ez_cyl are provided,
       calls Plot2D_Cylindrical.plot_cylindrical_heatmap (and/or polar & axial as requested).
    2) If far_cyl_data is provided and viz_opts.get('plot_farfield_heatmap') is True,
       calls Plot2D_Cylindrical.plot_cylindrical_heatmap on far_cyl_data.
    3) If viz_opts.get('plot_3d_surface') is True and far_cyl_data/cap_data are provided,
       uses Plot3D_Cylindrical to draw 3D surfaces.
    4) If viz_opts.get('scatter_cylindrical_lobe') is True and far_cyl_data is provided,
       calls Plot3D_Cylindrical.scatter_cylindrical_lobe on it.

    Parameters:
    -----------
    Ex_cyl, Ey_cyl, Ez_cyl : 3D arrays (Nr, Nphi, Nz). If None, skip 2D field‐slice plotting.
    r_vals : 1D array of Nr radial positions
    phi_vals : 1D array of Nphi azimuthal angles (in radians)
    z_vals : 1D array of Nz z positions
    GLOBAL_NPML : 6-tuple (Nr_lo, Nr_hi, Nphi_lo, Nphi_hi, Nz_lo, Nz_hi) of PML cell counts
    BC : 3-tuple of boundary condition flags (0 for PML, 1 for PEC, etc.) in (r,phi,z)
    far_cyl_data : (z_obs, phi_obs, I_cyl_ff) for far‐field, where
                   z_obs: 1D array, phi_obs: 1D array (rad), I_cyl_ff: shape=(Nphi_obs, Nz_obs)
    cap_data : (r_cap, phi_cap, I_top, I_bot) for end caps
    viz_opts : dict of booleans, e.g.
        {
          'plot_2d_fields': True,
          'plot_polar': True,
          'plot_axial': True,
          'plot_2d_heatmap': True,
          'plot_farfield_heatmap': True,
          'plot_3d_surface': True,
          'plot_annular_caps': True,
          'scatter_cylindrical_lobe': True
        }
    results_dir : str, where to save figures
    title_prefix : str, used in filenames to identify this run
    """
    if results_dir is None:
        results_dir = os.getcwd()
    os.makedirs(results_dir, exist_ok=True)

    if viz_opts is None:
        viz_opts = {}

    plot2d = Plot2D_Cylindrical(results_dir=results_dir, style='light', font_size=12)
    plot3d = Plot3D_Cylindrical(results_dir=results_dir, style='light', font_size=12)

    # 1) Plot 2D field slices if requested
    if viz_opts.get('plot_2d_fields', False) and Ex_cyl is not None:
        # e.g. polar (z=0), axial (phi=0), heatmap
        if viz_opts.get('plot_polar', False):
            plot2d.plot_cylindrical_polar(
                data=Ex_cyl,
                r=r_vals,
                phi=phi_vals,
                z=z_vals,
                target_z=0.0,
                title=f"{title_prefix} | Ex_cyl Polar",
                save_name=f"{title_prefix}_Ex_polar.png"
            )
        if viz_opts.get('plot_axial', False):
            plot2d.plot_axial_profile(
                data=Ex_cyl,
                r=r_vals,
                phi=phi_vals,
                z=z_vals,
                target_phi=0.0,
                title=f"{title_prefix} | Ex_cyl Axial",
                save_name=f"{title_prefix}_Ex_axial.png"
            )
        if viz_opts.get('plot_2d_heatmap', False):
            plot2d.plot_cylindrical_heatmap(
                data=Ex_cyl,
                r=r_vals,
                phi=phi_vals,
                z=z_vals,
                title=f"{title_prefix} | Ex_cyl Heatmap",
                save_name=f"{title_prefix}_Ex_heatmap.png"
            )

    # 2) Plot far-field heatmap if provided
    if viz_opts.get('plot_farfield_heatmap', False) and far_cyl_data is not None:
        z_obs, phi_obs, I_ff = far_cyl_data
        # We can directly call plot_cylindrical_heatmap, because that routine collapses
        # r‐dimension if needed. In far_cyl_data, shape(I_ff) should be (Nphi_obs, Nz_obs).
        # We'll just pass a dummy r‐array of length=1 so that data.shape=(1,Nphi_obs,Nz_obs).
        I_3d = np.expand_dims(I_ff, axis=0)  # shape = (1, Nphi_obs, Nz_obs)
        plot2d.plot_cylindrical_heatmap(
            data=I_3d,
            r=np.array([1.0]),  # dummy radius
            phi=phi_obs,
            z=z_obs,
            title=f"{title_prefix} | Far-Field Heatmap",
            save_name=f"{title_prefix}_farfield_heatmap.png"
        )

    # 3) Plot 3D cylinder + caps if requested
    if viz_opts.get('plot_3d_surface', False) and far_cyl_data is not None and cap_data is not None:
        z_obs, phi_obs, I_ff = far_cyl_data
        r_cap, phi_cap, I_top, I_bot = cap_data
        plot3d.plot_surface_with_caps(
            z=z_obs,
            phi=phi_obs,
            I_side=I_ff,
            r_cap=r_cap,
            phi_cap=phi_cap,
            I_top=I_top,
            I_bot=I_bot,
            R=np.max(r_cap),
            title=f"{title_prefix} | 3D Cylinder + Caps",
            save_name=f"{title_prefix}_3D_cylinder_caps.png"
        )
        if viz_opts.get('plot_annular_caps', False):
            plot3d.plot_surface_annular_caps(
                z=z_obs,
                phi=phi_obs,
                I_side=I_ff,
                r_cap=r_cap,
                phi_cap=phi_cap,
                I_top=I_top,
                I_bot=I_bot,
                R=np.max(r_cap),
                title=f"{title_prefix} | 3D Cylinder Annular Caps",
                save_name=f"{title_prefix}_3D_cylinder_annular_caps.png"
            )

    # 4) Scatter (cylindrical lobe) if requested
    if viz_opts.get('scatter_cylindrical_lobe', False) and far_cyl_data is not None:
        z_obs, phi_obs, I_ff = far_cyl_data
        # Again treat z_obs as “r” (vertical axis) to build a lobe. 
        # We need I shape = (Nr,Nphi). If I_ff was (Nphi,Nz), we transpose.
        Nr = len(z_obs)
        Nphi = len(phi_obs)
        if I_ff.shape == (Nphi, Nr):
            I_arr = I_ff.T
        else:
            I_arr = I_ff
        plot3d.scatter_cylindrical_lobe(
            r=z_obs,
            phi=phi_obs,
            I=I_arr,
            shrink=0.0,
            bump=1.0,
            title=f"{title_prefix} | Cylindrical Lobe",
            save_name=f"{title_prefix}_scatter_cylindrical_lobe.png"
        )

    print(f"Cylindrical visualization complete. All figures saved to '{results_dir}'.")
