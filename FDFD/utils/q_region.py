import numpy as np
from scipy import sparse

# utils/q_region.py
import numpy as np
import scipy.sparse as sp

class RegionQCalculator:
    """
    Unified region selector + Q-matrix norms container.
    Computes TF/SF planes, builds region masks, holds norms R,T,A.
    """
    def __init__(self, sim, gstate, sf_normal: np.ndarray):
        self.sim = sim
        self.g = gstate
        self.n = np.asarray(sf_normal, dtype=float)
        self.n /= np.linalg.norm(self.n)
        # physical radius:
        R_obj = float(sim.simulation.radius)
        # read n_tf_length_radii:
        L_tf_radii = getattr(sim.measurement, 'n_tf_length_radii', None)
        if L_tf_radii is None:
            tfsf = getattr(sim.simulation, 'tf_sf', None)
            if tfsf is not None:
                L_tf_radii = tfsf.get('n_tf_length_radii', None) if isinstance(tfsf, dict) else getattr(tfsf, 'n_tf_length_radii', None)
        if L_tf_radii is None:
            raise AttributeError("No TF/SF length parameter found: please set SIM.measurement.n_tf_length_radii or SIM.simulation.tf_sf.n_tf_length_radii")
        self.L_tf = float(L_tf_radii) * R_obj
        # compute clean-region bounds in physical coords:
        pml = self.g.npml  # (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi) in grid points
        dx, dy, dz = self.g.dx, self.g.dy, self.g.dz
        xvals, yvals, zvals = self.g.xvals, self.g.yvals, self.g.zvals
        self.bounds = {
            'x': (xvals.min() + pml[0]*dx, xvals.max() - pml[1]*dx),
            'y': (yvals.min() + pml[2]*dy, yvals.max() - pml[3]*dy),
            'z': (zvals.min() + pml[4]*dz, zvals.max() - pml[5]*dz),
        }
        # Precompute dot(n,r) for all grid points when building mask:
        # We will do that in build_mask, since arrays may be large. Optionally store mesh dims.
        # Debug:
        print(f"[RegionQCalculator] L_tf (half-length) = {self.L_tf:.3e} m (radius * {L_tf_radii})")
        print(f"[RegionQCalculator] Clean bounds (x,y,z): {self.bounds}")

        # Norms (to be set later)
        self.R_norm = None
        self.T_norm = None
        self.A_norm = None
        # Save last computed planes
        self.plane_ref = None
        self.plane_tr = None

    def compute_planes(self):
        """
        Returns (plane_ref, plane_tr) along direction self.n,
        chosen as ± self.L_tf but clamped to lie within clean-region projections.
        """
        x0, x1 = self.bounds['x']
        y0, y1 = self.bounds['y']
        z0, z1 = self.bounds['z']
        # corners of clean box
        corners = np.array([
            [xi, yi, zi]
            for xi in (x0, x1)
            for yi in (y0, y1)
            for zi in (z0, z1)
        ], dtype=float)
        projs = corners.dot(self.n)  # physical projections
        lo, hi = projs.min(), projs.max()
        # desired planes at ±L_tf
        plane_ref = np.clip(-self.L_tf, lo, hi)
        plane_tr  = np.clip(+self.L_tf, lo, hi)
        self.plane_ref = plane_ref
        self.plane_tr = plane_tr
        print(f"[RegionQCalculator] Computed planes (physical) ref={plane_ref:.3e}, tr={plane_tr:.3e}, from projections lo={lo:.3e}, hi={hi:.3e}")
        return plane_ref, plane_tr

    def set_norms(self, R_norm, T_norm, A_norm):
        """Store normalized flux values."""
        self.R_norm, self.T_norm, self.A_norm = float(R_norm), float(T_norm), float(A_norm)

    def build_mask(self, method: str):
        """
        Build sparse diagonal mask for region selection:
        method in {"reflectance", "transmittance", "internal"}.
        Returns a scipy.sparse diagonal matrix of shape (N, N), where N = Nx*Ny*Nz.
        """
        if self.plane_ref is None or self.plane_tr is None:
            self.compute_planes()
        # Flattened dot(n,r) for each grid point:
        Nx, Ny, Nz = self.g.nx, self.g.ny, self.gstate.nz if False else (self.g.nx, self.g.ny, self.g.nz)[2]  # fix below
        # Actually:
        Nx, Ny, Nz = self.g.nx, self.g.ny, self.g.nz
        # Build 1D coordinate arrays:
        x1d = (np.arange(Nx) - Nx/2 + 0.5) * self.g.dx
        y1d = (np.arange(Ny) - Ny/2 + 0.5) * self.g.dy
        z1d = (np.arange(Nz) - Nz/2 + 0.5) * self.g.dz
        # Compute mesh:
        X, Y, Z = np.meshgrid(x1d, y1d, z1d, indexing='ij')
        D = (X*self.n[0] + Y*self.n[1] + Z*self.n[2]).ravel()  # shape (N,)
        # Determine mask boolean:
        mth = method.lower()
        if mth == "reflectance":
            mask_bool = (D <= self.plane_ref)
        elif mth == "transmittance":
            mask_bool = (D >= self.plane_tr)
        elif mth == "internal":
            mask_bool = ( (D > self.plane_ref) & (D < self.plane_tr) )
        else:
            raise ValueError(f"Unknown region_method {method!r}")
        # Optional PML taper: if desired, multiply by taper mask here. For now assume full mask.
        mask = mask_bool.astype(float)
        # Build sparse diagonal:
        N = Nx*Ny*Nz
        Qmask = sp.diags(mask, format='csr')
        print(f"[RegionQCalculator] Built mask for method='{method}': selected {mask_bool.sum()} / {N} points")
        return Qmask

    def compute_Q_matrix(self):
        """
        Example: combine region projectors into full Q-matrix weighted by norms:
        Q = R_norm * Q_ref + T_norm * Q_tr + A_norm * Q_int
        Returns a sparse matrix of shape (N,N).
        """
        if self.R_norm is None or self.T_norm is None or self.A_norm is None:
            raise RuntimeError("Norms not set before compute_Q_matrix()")
        Qr = self.build_mask("reflectance")
        Qt = self.build_mask("transmittance")
        Qi = self.build_mask("internal")
        Q = self.R_norm * Qr + self.T_norm * Qt + self.A_norm * Qi
        # Note: if you want a single diagonal mask combining regions, you might choose differently.
        return Q

    def summary(self):
        """Return a dict summarizing plane positions and stored norms."""
        return {
            'plane_ref': self.plane_ref,
            'plane_tr': self.plane_tr,
            'R_norm': self.R_norm,
            'T_norm': self.T_norm,
            'A_norm': self.A_norm
        }
