import os
from matplotlib.patches import Circle
import numpy as np
import scipy.sparse as sp
import sys
import matplotlib.pyplot as plt
sys.path.append("utils")
from mpl_toolkits.axes_grid1 import make_axes_locatable

import config
import importlib
importlib.reload(config)
class CalcPML3D:
    """
    CalcPML3D - Computes 3D PML scaling factors for a Yee grid.
    
    This class supports three geometries:
      - 'cartesian'  : Standard Cartesian PML (applied independently in x, y, and z).
      - 'cylindrical': In the x–y plane the scaling factors depend on the radial coordinate,
                       with a user-defined radius R_phys and thickness L_pml_cyl. The PML
                       will be clamped if it extends beyond half the domain size.
      - 'spherical'  : All three directions are scaled using the full 3D radial coordinate.
    """

    def __init__(self,
                 NGRID,          # (Nx, Ny, Nz)
                 NPML,           # (NXLO, NXHI, NYLO, NYHI, NZLO, NZHI)
                 RES,            # (dx, dy, dz)
                 BC=(0,0,0),
                 kinc=None,
                 normalize=False,
                 geometry='cartesian',
                 amax=3.0,
                 cmax=1.0,
                 p=2.0,
                 R_phys=None,       # For cylindrical geometry
                 L_pml_cyl=None):   # For cylindrical geometry
        self.geometry = geometry.lower()
        self.Nx, self.Ny, self.Nz = NGRID
        (self.NXLO, self.NXHI,
         self.NYLO, self.NYHI,
         self.NZLO, self.NZHI) = NPML
        self.dx, self.dy, self.dz = RES
        self.BC = BC
        self.kinc = kinc  # ignored in this example

        # PML parameters
        self.amax = amax
        self.cmax = cmax
        self.p    = p
        self.eta0 = 377.0  # free-space impedance

        # Cylinder radius / PML thickness
        self.R_phys    = R_phys
        self.L_pml_cyl = L_pml_cyl

        # Allocate arrays for s-factors
        shape = (self.Nx, self.Ny, self.Nz)
        self.sx = np.ones(shape, dtype=np.complex128)
        self.sy = np.ones(shape, dtype=np.complex128)
        self.sz = np.ones(shape, dtype=np.complex128)

        self._build_pml()

    def _build_pml(self):
        """
        Build the PML for each geometry. In cylindrical geometry, we clamp
        R_phys + L_pml_cyl so it cannot exceed half the domain side.
        """
        Nx, Ny, Nz = self.Nx, self.Ny, self.Nz
        amax, cmax, p, eta0 = self.amax, self.cmax, self.p, self.eta0

        # For simplicity, no angle correction
        angle_corr_x = 1.0
        angle_corr_y = 1.0
        angle_corr_z = 1.0

        # ----------------------------------------------------------------
        # CARTESIAN GEOMETRY
        # ----------------------------------------------------------------
        if self.geometry == 'cartesian':
            # X-direction:
            if self.BC[0] == 0:
                if self.NXLO > 0:
                    for nx in range(1, self.NXLO + 1):
                        ax = 1 + (amax - 1)*((nx/self.NXLO)**p)
                        cx = cmax*(np.sin(0.5*np.pi*(nx/self.NXLO)))**2
                        i = self.NXLO - nx
                        self.sx[i, :, :] = ax*(1 - 1j*eta0*cx*angle_corr_x)
                if self.NXHI > 0:
                    for nx in range(1, self.NXHI + 1):
                        ax = 1 + (amax - 1)*((nx/self.NXHI)**p)
                        cx = cmax*(np.sin(0.5*np.pi*(nx/self.NXHI)))**2
                        i = (Nx - self.NXHI) + (nx - 1)
                        self.sx[i, :, :] = ax*(1 - 1j*eta0*cx*angle_corr_x)
            # Y-direction:
            if self.BC[1] == 0:
                if self.NYLO > 0:
                    for ny in range(1, self.NYLO + 1):
                        ay = 1 + (amax - 1)*((ny/self.NYLO)**p)
                        cy = cmax*(np.sin(0.5*np.pi*(ny/self.NYLO)))**2
                        j = self.NYLO - ny
                        self.sy[:, j, :] = ay*(1 - 1j*eta0*cy*angle_corr_y)
                if self.NYHI > 0:
                    for ny in range(1, self.NYHI + 1):
                        ay = 1 + (amax - 1)*((ny/self.NYHI)**p)
                        cy = cmax*(np.sin(0.5*np.pi*(ny/self.NYHI)))**2
                        j = (Ny - self.NYHI) + (ny - 1)
                        self.sy[:, j, :] = ay*(1 - 1j*eta0*cy*angle_corr_y)
            # Z-direction:
            if self.BC[2] == 0:
                if self.NZLO > 0:
                    for k in range(self.NZLO):
                        s_val = (self.NZLO - k)/self.NZLO
                        az = 1 + (amax - 1)*(s_val**p)
                        cz = cmax*(np.sin(0.5*np.pi*s_val))**2
                        self.sz[:, :, k] = az*(1 - 1j*eta0*cz*angle_corr_z)
                if self.NZHI > 0:
                    for k in range(self.NZHI):
                        s_val = (k + 1)/self.NZHI
                        az = 1 + (amax - 1)*(s_val**p)
                        cz = cmax*(np.sin(0.5*np.pi*s_val))**2
                        self.sz[:, :, (Nz - self.NZHI) + k] = az*(1 - 1j*eta0*cz*angle_corr_z)

        # ----------------------------------------------------------------
        # CYLINDRICAL GEOMETRY
        # ----------------------------------------------------------------
        elif self.geometry == 'cylindrical':
            if (self.R_phys is None) or (self.L_pml_cyl is None):
                raise ValueError("For 'cylindrical' geometry, you must supply R_phys and L_pml_cyl!")
            
            # Build coordinate arrays
            xvals = np.linspace(0, (Nx - 1)*self.dx, Nx)
            yvals = np.linspace(0, (Ny - 1)*self.dy, Ny)
            Lx = xvals[-1]  # domain size in x
            Ly = yvals[-1]  # domain size in y
            # We'll define R_dom as half the minimal side
            R_dom = 0.5*min(Lx, Ly)

            # If R_phys + L_pml_cyl is bigger than R_dom, clamp it
            # so the outer circle never exceeds the domain boundary
            total_r = self.R_phys + self.L_pml_cyl
            if total_r > R_dom:
                new_L_pml = max(0.0, R_dom - self.R_phys)
                self.L_pml_cyl = new_L_pml

            # Now compute the center and radial distances
            center_x = 0.5*(xvals[0] + xvals[-1])
            center_y = 0.5*(yvals[0] + yvals[-1])
            X, Y = np.meshgrid(xvals, yvals, indexing='ij')
            R = np.sqrt((X - center_x)**2 + (Y - center_y)**2)

            # Fill s-factors
            for i in range(Nx):
                for j in range(Ny):
                    r = R[i, j]
                    if r < self.R_phys:
                        s_val = 1.0
                    elif r <= self.R_phys + self.L_pml_cyl:
                        xi = (r - self.R_phys)/self.L_pml_cyl
                        xi = min(max(xi, 0.0), 1.0)
                        a_r = 1 + (amax - 1)*(xi**p)
                        c_r = cmax*(np.sin(0.5*np.pi*xi))**2
                        s_val = a_r*(1 - 1j*eta0*c_r)
                    else:
                        # beyond the outer radius => fully damp
                        s_val = (1 + (amax - 1))*(1 - 1j*eta0*cmax)
                    self.sx[i, j, :] = s_val
                    self.sy[i, j, :] = s_val

            # Z-direction (Cartesian-like)
            if self.BC[2] == 0:
                if self.NZLO > 0:
                    for k in range(self.NZLO):
                        s_val = (self.NZLO - k)/self.NZLO
                        az = 1 + (amax - 1)*(s_val**p)
                        cz = cmax*(np.sin(0.5*np.pi*s_val))**2
                        self.sz[:, :, k] = az*(1 - 1j*eta0*cz)
                if self.NZHI > 0:
                    for k in range(self.NZHI):
                        s_val = (k + 1)/self.NZHI
                        az = 1 + (amax - 1)*(s_val**p)
                        cz = cmax*(np.sin(0.5*np.pi*s_val))**2
                        self.sz[:, :, (Nz - self.NZHI) + k] = az*(1 - 1j*eta0*cz)

        # ----------------------------------------------------------------
        # SPHERICAL GEOMETRY
        # ----------------------------------------------------------------
        elif self.geometry == 'spherical':
            # (unchanged from your original)
            xvals = np.linspace(0, (Nx - 1)*self.dx, Nx)
            yvals = np.linspace(0, (Ny - 1)*self.dy, Ny)
            zvals = np.linspace(0, (Nz - 1)*self.dz, Nz)
            X, Y, Z = np.meshgrid(xvals, yvals, zvals, indexing='ij')
            center_x = 0.5*(xvals[0] + xvals[-1])
            center_y = 0.5*(yvals[0] + yvals[-1])
            center_z = 0.5*(zvals[0] + zvals[-1])
            R = np.sqrt((X - center_x)**2 + (Y - center_y)**2 + (Z - center_z)**2)
            L_pml = self.NZHI*self.dz
            r_max = np.max(R)
            r_pml_start = r_max - L_pml
            for i in range(Nx):
                for j in range(Ny):
                    for k in range(Nz):
                        r = R[i, j, k]
                        if (r >= r_pml_start) and (L_pml > 0):
                            xi = (r - r_pml_start)/L_pml
                            xi = min(xi, 1.0)
                            a_r = 1 + (amax - 1)*(xi**p)
                            c_r = cmax*(np.sin(0.5*np.pi*xi))**2
                            s_val = a_r*(1 - 1j*eta0*c_r)
                        else:
                            s_val = 1.0
                        self.sx[i, j, k] = s_val
                        self.sy[i, j, k] = s_val
                        self.sz[i, j, k] = s_val
        else:
            raise ValueError("Unknown geometry type. Choose 'cartesian', 'cylindrical', or 'spherical'.")

    def get_pml(self):
        """ Return (sx, sy, sz) arrays. """
        return self.sx, self.sy, self.sz
    def visualize_pml(self):
        """
        Plots the magnitude of sx in three planes (XY, XZ, YZ) with colorbars that match
        the height and font settings of other plots. In cylindrical geometry, draws two circles
        if R_phys and L_pml_cyl are known.
        """
        # Generate coordinate arrays.
        x = np.linspace(0, (self.Nx - 1)*self.dx, self.Nx)
        y = np.linspace(0, (self.Ny - 1)*self.dy, self.Ny)
        z = np.linspace(0, (self.Nz - 1)*self.dz, self.Nz)

        z_index = self.Nz // 2
        mid_x   = self.Nx // 2
        mid_y   = self.Ny // 2

        # Compute absolute values of the PML arrays.
        sx_abs = np.abs(self.sx)
        sy_abs = np.abs(self.sy)
        sz_abs = np.abs(self.sz)
        vmin = min(sx_abs.min(), sy_abs.min(), sz_abs.min())
        vmax = max(sx_abs.max(), sy_abs.max(), sz_abs.max())

        # Create a figure with 3 subplots.
        fig, axs = plt.subplots(1, 3, figsize=(18, 6))

        # --- XY-plane (z = constant) ---
        plane_xy = sx_abs[:, :, z_index]
        ax0 = axs[0]
        im0 = ax0.imshow(plane_xy.T, origin='lower',
                        extent=[x[0], x[-1], y[0], y[-1]],
                        cmap='viridis', vmin=vmin, vmax=vmax)
        ax0.set_xlabel("x (m)", fontsize=14)
        ax0.set_ylabel("y (m)", fontsize=14)
        ax0.set_title(f"z = {z[z_index]:.2e} m", fontsize=14)
        # Use a divider to create a colorbar that matches the axes height.
        divider0 = make_axes_locatable(ax0)
        cax0 = divider0.append_axes("right", size="5%", pad=0.05)
        cb0 = plt.colorbar(im0, cax=cax0)
        cb0.ax.tick_params(labelsize=14)

        # For cylindrical geometry, draw circles if available.
        if self.geometry.lower() == 'cylindrical':
            center = (0.5*(x[0] + x[-1]), 0.5*(y[0] + y[-1]))
            if (self.R_phys is not None) and (self.L_pml_cyl is not None):
                circ_phys = Circle(center, self.R_phys, edgecolor='w',
                                facecolor='none', linestyle='--', linewidth=2)
                circ_pml  = Circle(center, self.R_phys + self.L_pml_cyl,
                                edgecolor='k', facecolor='none', linestyle='--', linewidth=2)
                ax0.add_patch(circ_phys)
                ax0.add_patch(circ_pml)

        # --- XZ-plane (y = constant) ---
        plane_xz = sz_abs[:, mid_y, :]
        ax1 = axs[1]
        im1 = ax1.imshow(plane_xz.T, origin='lower',
                        extent=[x[0], x[-1], z[0], z[-1]],
                        cmap='viridis', vmin=vmin, vmax=vmax)
        ax1.set_xlabel("x (m)", fontsize=14)
        ax1.set_ylabel("z (m)", fontsize=14)
        ax1.set_title(f"y = {y[mid_y]:.2e} m", fontsize=14)
        divider1 = make_axes_locatable(ax1)
        cax1 = divider1.append_axes("right", size="5%", pad=0.05)
        cb1 = plt.colorbar(im1, cax=cax1)
        cb1.ax.tick_params(labelsize=14)

        # --- YZ-plane (x = constant) ---
        plane_yz = sz_abs[mid_x, :, :]
        ax2 = axs[2]
        im2 = ax2.imshow(plane_yz.T, origin='lower',
                        extent=[y[0], y[-1], z[0], z[-1]],
                        cmap='viridis', vmin=vmin, vmax=vmax)
        ax2.set_xlabel("y (m)", fontsize=14)
        ax2.set_ylabel("z (m)", fontsize=14)
        ax2.set_title(f"x = {x[mid_x]:.2e} m", fontsize=14)
        divider2 = make_axes_locatable(ax2)
        cax2 = divider2.append_axes("right", size="5%", pad=0.05)
        cb2 = plt.colorbar(im2, cax=cax2)
        cb2.ax.tick_params(labelsize=14)

        fig.suptitle(f"PML Absorption Profiles ({self.geometry.capitalize()})", fontsize=18)
        plt.tight_layout()
        save_path = os.path.join(config.SAVE_DIR, "pml_absorption.png")
        plt.savefig(save_path, dpi=300)
        plt.close()



# -----------------------------
# EXAMPLE USAGE
# -----------------------------
if __name__ == "__main__":
    # Example: We want a domain large enough to hold R_phys + L_pml_cyl in the x-y plane.
    # Let's say R_phys = 2.0e-6 and L_pml_cyl = 1.0e-6 => total radius = 3.0e-6
    # We'll build a 6x6 micron domain (0..6e-6 in x and y) with Nx=Ny=128 for resolution.
    Nx = 128
    Ny = 128
    Nz = 100  # Just an example
    dx = 6.0e-6 / (Nx - 1)
    dy = 6.0e-6 / (Ny - 1)
    dz = 1.0e-8             # Suppose a small thickness in z

    # Suppose we want 10 PML cells on each boundary in x and y
    NXLO, NXHI = 0, 0  # Not used for cylindrical in x,y
    NYLO, NYHI = 0, 0
    NZLO, NZHI = 10, 10
    NGRID = (Nx, Ny, Nz)
    NPML  = (NXLO, NXHI, NYLO, NYHI, NZLO, NZHI)
    RES   = (dx, dy, dz)

    # R_phys, L_pml_cyl
    R_phys_val    = 2.0e-6
    L_pml_cyl_val = 1.0e-6

    # Create the CalcPML3D object
    pml = CalcPML3D(
        NGRID, NPML, RES,
        BC=(0,0,1),
        geometry='cylindrical',
        amax=3.0, cmax=1.0, p=2.0,
        R_phys=R_phys_val,
        L_pml_cyl=L_pml_cyl_val
    )

    # Visualize the PML
    pml.visualize_pml()
