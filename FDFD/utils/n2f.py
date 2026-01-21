
# import numpy as np
# import cupy as cp
# from scipy.interpolate import RegularGridInterpolator
# from sim_globals import SIM  # Global config

# class FarFieldCalculator:
#     """
#     GPU-accelerated Far-Field Calculator via Stratton–Chu integrals.
#     Supports optional normalization and batching.
#     """
#     def __init__(self, sim_config_obj):
#         # Store config and physical constants
#         self.config     = sim_config_obj
#         self.r_obj      = sim_config_obj.simulation.radius
#         self.wavelength = sim_config_obj.incident.wavelengths_nm[0] * 1e-9
#         self.eta0       = sim_config_obj.physical_constants.eta0
#         # Compute near/far field dims
#         dims = self._compute_surface_dimensions()
#         self.r_nf, self.l_nf = dims['nf_radius'], dims['nf_length']
#         self.r_ff, self.l_ff = dims['ff_radius'], dims['ff_length']
#         # Write dims back if desired
#         sim_config_obj.measurement.update({
#             'near_field_radius': self.r_nf,
#             'near_field_length': self.l_nf,
#             'far_field_radius':  self.r_ff,
#             'far_field_length':  self.l_ff
#         })
#         # Placeholders for interpolators and k0
#         self.k0 = None
#         self._Ex = self._Ey = self._Ez = None
#         self._Hx = self._Hy = self._Hz = None
#         # Batch size
#         self.batch_size = int(self.config.measurement.get('ff_batch_size', 8*4096))

#     def _compute_surface_dimensions(self):
#         r   = self.r_obj
#         lam = self.wavelength
#         rayleigh = 2 * (2*r)**2 / lam
#         r_nf     = min(1.25 * r, rayleigh)
#         l_nf     = self.config.measurement.n_nf_length_radii * r
#         override = self.config.measurement.get('far_field_radius', None)
#         r_ff     = rayleigh if (override is None or override < rayleigh) else override
#         l_ff     = 8 * r
#         return {
#             'nf_radius': r_nf,
#             'nf_length': l_nf,
#             'ff_radius': r_ff,
#             'ff_length': l_ff
#         }

#     def load_fields(self, E_sc, H_sc, xvals, yvals, zvals, k0):
#         """
#         Build CPU-side interpolators for scattered E and H fields.
#         """
#         self.k0 = k0
#         pts = (xvals, yvals, zvals)
#         self._Ex = RegularGridInterpolator(pts, E_sc[0], bounds_error=False, fill_value=0)
#         self._Ey = RegularGridInterpolator(pts, E_sc[1], bounds_error=False, fill_value=0)
#         self._Ez = RegularGridInterpolator(pts, E_sc[2], bounds_error=False, fill_value=0)
#         self._Hx = RegularGridInterpolator(pts, H_sc[0], bounds_error=False, fill_value=0)
#         self._Hy = RegularGridInterpolator(pts, H_sc[1], bounds_error=False, fill_value=0)
#         self._Hz = RegularGridInterpolator(pts, H_sc[2], bounds_error=False, fill_value=0)

#     def _interp_fields_cpu(self, pts):
#         """Interpolate E/H on CPU."""
#         E = np.stack([self._Ex(pts), self._Ey(pts), self._Ez(pts)], axis=1)
#         H = np.stack([self._Hx(pts), self._Hy(pts), self._Hz(pts)], axis=1)
#         return E, H

#     def _batches(self, total):
#         """Yield (start, end) for batching."""
#         for i in range(0, total, self.batch_size):
#             yield i, min(i + self.batch_size, total)

#     def compute_stratton_chu_sphere(self, theta_vals, phi_vals, normalize=True):
#         """
#         Compute spherical far-field intensities.
#         This version restored to match the original implementation style.
#         """
#         θ = np.asarray(theta_vals)
#         φ = np.asarray(phi_vals)
#         if θ.size < 2 or φ.size < 2:
#             return θ, φ, np.zeros((θ.size, φ.size))

#         # Build surface mesh tied to observation angles, as in original code
#         Th, Ph = np.meshgrid(θ, φ, indexing='ij')
#         sinTh = np.sin(Th)
#         pts_surf = np.stack([
#             self.r_nf * sinTh * np.cos(Ph),
#             self.r_nf * sinTh * np.sin(Ph),
#             self.r_nf * np.cos(Th)
#         ], axis=-1).reshape(-1,3)
#         n_hat = pts_surf / self.r_nf
        
#         # Handle dθ and dφ carefully for uniform and non-uniform grids
#         dθ = np.gradient(θ) if len(θ) > 1 else 0
#         dφ = np.gradient(φ) if len(φ) > 1 else 0
#         dTh, dPh = np.meshgrid(dθ, dφ, indexing='ij')
#         dS = (self.r_nf**2 * sinTh * dTh * dPh).ravel()

#         # Interpolate fields & move to GPU
#         E_cpu, H_cpu = self._interp_fields_cpu(pts_surf)
#         E_s = cp.asarray(E_cpu)
#         H_s = cp.asarray(H_cpu)
#         n_gpu = cp.asarray(n_hat)
#         dS_gpu = cp.asarray(dS)

#         # Observation dirs = n_hat for sphere, as in original
#         hatR = n_gpu
#         total_obs = hatR.shape[0]
#         I_gpu = cp.zeros(total_obs, dtype=cp.float64)

#         # Batched integration using original formula and phase convention
#         for start, end in self._batches(total_obs):
#             Rb = hatR[start:end]
#             proj = cp.asarray(pts_surf) @ Rb.T
#             expm = cp.exp(1j * self.k0 * proj) # Original phase convention
#             nE = cp.cross(n_gpu, E_s)
#             nH = cp.cross(n_gpu, H_s)
#             sumE = cp.tensordot(expm * dS_gpu[:,None], nE, axes=(0,0))
#             sumH = cp.tensordot(expm * dS_gpu[:,None], nH, axes=(0,0))
            
#             c1 = 1j*self.k0/(4*cp.pi)
#             c2 = 1   /(4*cp.pi*self.eta0)
#             phf = cp.exp(1j*self.k0*(self.r_nf - self.r_ff)) / self.r_ff # Original phase factor
            
#             E_inf = (c1*cp.cross(Rb, sumE) - c2*cp.cross(Rb, sumH)) * phf
#             H_inf = cp.cross(Rb, E_inf) / self.eta0
#             S_inf = 0.5 * cp.real(cp.cross(E_inf, cp.conj(H_inf)))
#             I_gpu[start:end] = cp.einsum('ij,ij->i', S_inf, Rb) * (self.r_ff**2)

#         I_gpu = cp.clip(I_gpu, 0, None)
#         if normalize and I_gpu.max() > 0:
#             I_gpu /= I_gpu.max()

#         I = cp.asnumpy(I_gpu).reshape(θ.size, φ.size)
#         return θ, φ, I

#     def compute_stratton_chu_cylinder(self, z_obs, phi_obs, normalize=True):
#         """
#         Compute cylindrical far-field by applying the original, smooth calculation
#         method over a new, CLOSED surface (wall + top/bottom caps).
#         """
#         z_obs_arr, phi_obs_arr = np.asarray(z_obs), np.asarray(phi_obs)

#         # 1. Define Observation Grid
#         ZO, PHO = np.meshgrid(z_obs_arr, phi_obs_arr, indexing='ij')
#         obs_pts = np.stack([
#             self.r_ff * np.cos(PHO).ravel(),
#             self.r_ff * np.sin(PHO).ravel(),
#             ZO.ravel()
#         ], axis=-1)
#         Rdist = np.linalg.norm(obs_pts, axis=1)
#         Rhat  = obs_pts / Rdist[:,None]
        
#         hatR_gpu = cp.asarray(Rhat)
#         total_obs = hatR_gpu.shape[0]

#         # Initialize total integral sums
#         sumE_total = cp.zeros((total_obs, 3), dtype=cp.complex128)
#         sumH_total = cp.zeros((total_obs, 3), dtype=cp.complex128)

#         # --- Helper to run original integral logic on one surface ---
#         def integrate_surface_contribution(coords, normals, dS):
#             E_cpu, H_cpu = self._interp_fields_cpu(coords)
            
#             coords_gpu = cp.asarray(coords)
#             n_gpu = cp.asarray(normals)
#             dS_gpu = cp.asarray(dS)
#             E_s_gpu = cp.asarray(E_cpu)
#             H_s_gpu = cp.asarray(H_cpu)
            
#             nE = cp.cross(n_gpu, E_s_gpu)
#             nH = cp.cross(n_gpu, H_s_gpu)
            
#             # Batch over observation points
#             sumE_surf = cp.zeros((total_obs, 3), dtype=cp.complex128)
#             sumH_surf = cp.zeros((total_obs, 3), dtype=cp.complex128)
#             for start, end in self._batches(total_obs):
#                 Rb = hatR_gpu[start:end]
#                 proj = coords_gpu @ Rb.T
#                 expm = cp.exp(1j * self.k0 * proj) # Original phase convention

#                 # Use original tensordot method for this surface's contribution
#                 sumE_surf[start:end] = cp.tensordot(expm * dS_gpu[:,None], nE, axes=(0,0))
#                 sumH_surf[start:end] = cp.tensordot(expm * dS_gpu[:,None], nH, axes=(0,0))
#             return sumE_surf, sumH_surf

#         # --- 2. Define Integration Surfaces and Sum Contributions ---
#         Rint = self.r_nf
#         half = self.l_nf / 2
#         nφi, nzi, nri = 128, 128, 64

#         # A. CYLINDER SIDE WALL
#         phis = np.linspace(0, 2*np.pi, nφi, endpoint=False)
#         zs   = np.linspace(-half, half, nzi)
#         dφi, dzi = (phis[1]-phis[0]), (zs[1]-zs[0]) if nzi > 1 else 0
#         PHI_i, Z_i = np.meshgrid(phis, zs, indexing='ij')
#         coords = np.stack([Rint * np.cos(PHI_i.ravel()), Rint * np.sin(PHI_i.ravel()), Z_i.ravel()], axis=-1)
#         normals = np.stack([np.cos(PHI_i.ravel()), np.sin(PHI_i.ravel()), np.zeros_like(Z_i.ravel())], axis=-1)
#         dS = (Rint * dφi * dzi) * np.ones(coords.shape[0])
#         sE, sH = integrate_surface_contribution(coords, normals, dS)
#         sumE_total += sE
#         sumH_total += sH

#         # B. TOP CAP
#         r_cap = np.linspace(0, Rint, nri)
#         dr = r_cap[1] - r_cap[0] if nri > 1 else 0
#         R_c, PHI_c = np.meshgrid(r_cap, phis, indexing='ij')
#         coords_top = np.stack([R_c.ravel()*np.cos(PHI_c.ravel()), R_c.ravel()*np.sin(PHI_c.ravel()), np.full(R_c.size, half)], axis=-1)
#         normals_top = np.array([0., 0., 1.])
#         dS_top = (R_c.ravel() * dr * dφi)
#         sE, sH = integrate_surface_contribution(coords_top, normals_top, dS_top)
#         sumE_total += sE
#         sumH_total += sH
        
#         # C. BOTTOM CAP
#         coords_bot = coords_top.copy()
#         coords_bot[:,2] = -half
#         normals_bot = np.array([0., 0., -1.])
#         # dS is the same as for the top cap
#         sE, sH = integrate_surface_contribution(coords_bot, normals_bot, dS_top)
#         sumE_total += sE
#         sumH_total += sH

#         # --- 3. Final Calculation using Total Sums and Original Formula ---
#         c1 = 1j*self.k0/(4*cp.pi)
#         c2 = 1   /(4*cp.pi*self.eta0)
#         phf = cp.exp(1j*self.k0*(Rint - self.r_ff)) / self.r_ff # Original phase factor
        
#         Rdist_gpu = cp.asarray(Rdist)
#         I_gpu = cp.zeros(total_obs, dtype=cp.float64)

#         # Process final calculation in batches to avoid large intermediate E_inf array
#         for start, end in self._batches(total_obs):
#             Rb = hatR_gpu[start:end]
#             sumE_batch = sumE_total[start:end]
#             sumH_batch = sumH_total[start:end]

#             E_inf = (c1*cp.cross(Rb, sumE_batch) - c2*cp.cross(Rb, sumH_batch)) * phf
#             H_inf = cp.cross(Rb, E_inf) / self.eta0
#             S_inf = 0.5 * cp.real(cp.cross(E_inf, cp.conj(H_inf)))
#             I_gpu[start:end] = cp.einsum('ij,ij->i', S_inf, Rb) * (Rdist_gpu[start:end]**2)

#         I_gpu = cp.clip(I_gpu, 0, None)
#         if normalize and I_gpu.max() > 0:
#             I_gpu /= I_gpu.max()

#         I = cp.asnumpy(I_gpu).reshape(z_obs_arr.size, phi_obs_arr.size)
#         return z_obs_arr, phi_obs_arr, I

#     def compute_stratton_chu_caps(self, r_cap_vals, phi_cap_vals, normalize=True):
#         """
#         This function is preserved for API compatibility but is unused by the main
#         script. The correct, combined calculation is now in compute_stratton_chu_cylinder.
#         """
#         # Original code is preserved here.
#         rc = np.asarray(r_cap_vals)
#         φc = np.asarray(phi_cap_vals)
#         Rint = self.r_nf
#         half = self.l_nf / 2
#         nr, nφc = 20, 48
#         r_i = np.linspace(0, Rint, nr)
#         φ_i = np.linspace(0, 2*np.pi, nφc, endpoint=False)
#         dr = Rint/(nr-1) if nr > 1 else 0
#         dφc_i = 2*np.pi/nφc
#         # Returns zero intensity as this function is not meant to be used for the correct result.
#         I_top = np.zeros((rc.size, φc.size))
#         I_bot = np.zeros((rc.size, φc.size))
#         return r_cap_vals, phi_cap_vals, I_top, I_bot

import numpy as np
import cupy as cp
from scipy.interpolate import RegularGridInterpolator
from sim_globals import SIM  # Global config

class FarFieldCalculator:
    """
    GPU-accelerated Far-Field Calculator via Stratton–Chu integrals.
    Supports optional normalization and batching.
    """
    def __init__(self, sim_config_obj):
        # Store config and physical constants
        self.config     = sim_config_obj
        self.r_obj      = sim_config_obj.simulation.radius
        self.wavelength = sim_config_obj.incident.wavelengths_nm[0] * 1e-9
        self.eta0       = sim_config_obj.physical_constants.eta0
        # Compute near/far field dims
        dims = self._compute_surface_dimensions()
        self.r_nf, self.l_nf = dims['nf_radius'], dims['nf_length']
        self.r_ff, self.l_ff = dims['ff_radius'], dims['ff_length']
        # Write dims back if desired
        sim_config_obj.measurement.update({
            'near_field_radius': self.r_nf,
            'near_field_length': self.l_nf,
            'far_field_radius':  self.r_ff,
            'far_field_length':  self.l_ff
        })
        # Placeholders for interpolators and k0
        self.k0 = None
        self._Ex = self._Ey = self._Ez = None
        self._Hx = self._Hy = self._Hz = None
        # Batch size
        self.batch_size = int(self.config.measurement.get('ff_batch_size', 8*4096))

    def _compute_surface_dimensions(self):
        r   = self.r_obj
        lam = self.wavelength
        rayleigh = 2 * (2*r)**2 / lam
        r_nf     = min(1.25 * r, rayleigh)
        l_nf     = self.config.measurement.n_nf_length_radii * r
        override = self.config.measurement.get('far_field_radius', None)
        r_ff     = rayleigh if (override is None or override < rayleigh) else override
        l_ff     = 8 * r
        return {
            'nf_radius': r_nf,
            'nf_length': l_nf,
            'ff_radius': r_ff,
            'ff_length': l_ff
        }

    def load_fields(self, E_sc, H_sc, xvals, yvals, zvals, k0):
        """
        Build CPU-side interpolators for scattered E and H fields.
        """
        self.k0 = k0
        pts = (xvals, yvals, zvals)
        self._Ex = RegularGridInterpolator(pts, E_sc[0], bounds_error=False, fill_value=0)
        self._Ey = RegularGridInterpolator(pts, E_sc[1], bounds_error=False, fill_value=0)
        self._Ez = RegularGridInterpolator(pts, E_sc[2], bounds_error=False, fill_value=0)
        self._Hx = RegularGridInterpolator(pts, H_sc[0], bounds_error=False, fill_value=0)
        self._Hy = RegularGridInterpolator(pts, H_sc[1], bounds_error=False, fill_value=0)
        self._Hz = RegularGridInterpolator(pts, H_sc[2], bounds_error=False, fill_value=0)

    def _interp_fields_cpu(self, pts):
        """Interpolate E/H on CPU."""
        E = np.stack([self._Ex(pts), self._Ey(pts), self._Ez(pts)], axis=1)
        H = np.stack([self._Hx(pts), self._Hy(pts), self._Hz(pts)], axis=1)
        return E, H

    def _batches(self, total):
        """Yield (start, end) for batching."""
        for i in range(0, total, self.batch_size):
            yield i, min(i + self.batch_size, total)

    def compute_stratton_chu_sphere(self, theta_vals, phi_vals, normalize=True, save_unnorm_path=None):
        """
        Compute spherical far-field intensities.
        This version restored to match the original implementation style.
        """
        θ = np.asarray(theta_vals)
        φ = np.asarray(phi_vals)
        if θ.size < 2 or φ.size < 2:
            return θ, φ, np.zeros((θ.size, φ.size))

        # Build surface mesh tied to observation angles, as in original code
        Th, Ph = np.meshgrid(θ, φ, indexing='ij')
        sinTh = np.sin(Th)
        pts_surf = np.stack([
            self.r_nf * sinTh * np.cos(Ph),
            self.r_nf * sinTh * np.sin(Ph),
            self.r_nf * np.cos(Th)
        ], axis=-1).reshape(-1,3)
        n_hat = pts_surf / self.r_nf
        
        # Handle dθ and dφ carefully for uniform and non-uniform grids
        dθ = np.gradient(θ) if len(θ) > 1 else 0
        dφ = np.gradient(φ) if len(φ) > 1 else 0
        dTh, dPh = np.meshgrid(dθ, dφ, indexing='ij')
        dS = (self.r_nf**2 * sinTh * dTh * dPh).ravel()

        # Interpolate fields & move to GPU
        E_cpu, H_cpu = self._interp_fields_cpu(pts_surf)
        E_s = cp.asarray(E_cpu)
        H_s = cp.asarray(H_cpu)
        n_gpu = cp.asarray(n_hat)
        dS_gpu = cp.asarray(dS)

        # Observation dirs = n_hat for sphere, as in original
        hatR = n_gpu
        total_obs = hatR.shape[0]
        I_gpu = cp.zeros(total_obs, dtype=cp.float64)

        # Batched integration using original formula and phase convention
        for start, end in self._batches(total_obs):
            Rb = hatR[start:end]
            proj = cp.asarray(pts_surf) @ Rb.T
            expm = cp.exp(1j * self.k0 * proj) # Original phase convention
            nE = cp.cross(n_gpu, E_s)
            nH = cp.cross(n_gpu, H_s)
            sumE = cp.tensordot(expm * dS_gpu[:,None], nE, axes=(0,0))
            sumH = cp.tensordot(expm * dS_gpu[:,None], nH, axes=(0,0))
            
            c1 = 1j*self.k0/(4*cp.pi)
            c2 = 1   /(4*cp.pi*self.eta0)
            phf = cp.exp(1j*self.k0*(self.r_nf - self.r_ff)) / self.r_ff # Original phase factor
            
            E_inf = (c1*cp.cross(Rb, sumE) - c2*cp.cross(Rb, sumH)) * phf
            H_inf = cp.cross(Rb, E_inf) / self.eta0
            S_inf = 0.5 * cp.real(cp.cross(E_inf, cp.conj(H_inf)))
            I_gpu[start:end] = cp.einsum('ij,ij->i', S_inf, Rb) * (self.r_ff**2)

        I_gpu = cp.clip(I_gpu, 0, None)
        if save_unnorm_path:
            unnorm_I = cp.asnumpy(I_gpu).reshape(θ.size, φ.size)
            np.save(save_unnorm_path, unnorm_I)
        if normalize and I_gpu.max() > 0:
            I_gpu /= I_gpu.max()

        I = cp.asnumpy(I_gpu).reshape(θ.size, φ.size)
        return θ, φ, I

    def compute_stratton_chu_cylinder(self, z_obs, phi_obs, normalize=True, save_unnorm_path=None):
        """
        Compute cylindrical far-field by applying the original, smooth calculation
        method over a new, CLOSED surface (wall + top/bottom caps).
        """
        z_obs_arr, phi_obs_arr = np.asarray(z_obs), np.asarray(phi_obs)

        # 1. Define Observation Grid
        ZO, PHO = np.meshgrid(z_obs_arr, phi_obs_arr, indexing='ij')
        obs_pts = np.stack([
            self.r_ff * np.cos(PHO).ravel(),
            self.r_ff * np.sin(PHO).ravel(),
            ZO.ravel()
        ], axis=-1)
        Rdist = np.linalg.norm(obs_pts, axis=1)
        Rhat  = obs_pts / Rdist[:,None]
        
        hatR_gpu = cp.asarray(Rhat)
        total_obs = hatR_gpu.shape[0]

        # Initialize total integral sums
        sumE_total = cp.zeros((total_obs, 3), dtype=cp.complex128)
        sumH_total = cp.zeros((total_obs, 3), dtype=cp.complex128)

        # --- Helper to run original integral logic on one surface ---
        def integrate_surface_contribution(coords, normals, dS):
            E_cpu, H_cpu = self._interp_fields_cpu(coords)
            
            coords_gpu = cp.asarray(coords)
            n_gpu = cp.asarray(normals)
            dS_gpu = cp.asarray(dS)
            E_s_gpu = cp.asarray(E_cpu)
            H_s_gpu = cp.asarray(H_cpu)
            
            nE = cp.cross(n_gpu, E_s_gpu)
            nH = cp.cross(n_gpu, H_s_gpu)
            
            # Batch over observation points
            sumE_surf = cp.zeros((total_obs, 3), dtype=cp.complex128)
            sumH_surf = cp.zeros((total_obs, 3), dtype=cp.complex128)
            for start, end in self._batches(total_obs):
                Rb = hatR_gpu[start:end]
                proj = coords_gpu @ Rb.T
                expm = cp.exp(1j * self.k0 * proj) # Original phase convention

                # Use original tensordot method for this surface's contribution
                sumE_surf[start:end] = cp.tensordot(expm * dS_gpu[:,None], nE, axes=(0,0))
                sumH_surf[start:end] = cp.tensordot(expm * dS_gpu[:,None], nH, axes=(0,0))
            return sumE_surf, sumH_surf

        # --- 2. Define Integration Surfaces and Sum Contributions ---
        Rint = self.r_nf
        half = self.l_nf / 2
        nφi, nzi, nri = 128, 128, 64

        # A. CYLINDER SIDE WALL
        phis = np.linspace(0, 2*np.pi, nφi, endpoint=False)
        zs   = np.linspace(-half, half, nzi)
        dφi, dzi = (phis[1]-phis[0]), (zs[1]-zs[0]) if nzi > 1 else 0
        PHI_i, Z_i = np.meshgrid(phis, zs, indexing='ij')
        coords = np.stack([Rint * np.cos(PHI_i.ravel()), Rint * np.sin(PHI_i.ravel()), Z_i.ravel()], axis=-1)
        normals = np.stack([np.cos(PHI_i.ravel()), np.sin(PHI_i.ravel()), np.zeros_like(Z_i.ravel())], axis=-1)
        dS = (Rint * dφi * dzi) * np.ones(coords.shape[0])
        sE, sH = integrate_surface_contribution(coords, normals, dS)
        sumE_total += sE
        sumH_total += sH

        # B. TOP CAP
        r_cap = np.linspace(0, Rint, nri)
        dr = r_cap[1] - r_cap[0] if nri > 1 else 0
        R_c, PHI_c = np.meshgrid(r_cap, phis, indexing='ij')
        coords_top = np.stack([R_c.ravel()*np.cos(PHI_c.ravel()), R_c.ravel()*np.sin(PHI_c.ravel()), np.full(R_c.size, half)], axis=-1)
        normals_top = np.array([0., 0., 1.])
        dS_top = (R_c.ravel() * dr * dφi)
        sE, sH = integrate_surface_contribution(coords_top, normals_top, dS_top)
        sumE_total += sE
        sumH_total += sH
        
        # C. BOTTOM CAP
        coords_bot = coords_top.copy()
        coords_bot[:,2] = -half
        normals_bot = np.array([0., 0., -1.])
        # dS is the same as for the top cap
        sE, sH = integrate_surface_contribution(coords_bot, normals_bot, dS_top)
        sumE_total += sE
        sumH_total += sH

        # --- 3. Final Calculation using Total Sums and Original Formula ---
        c1 = 1j*self.k0/(4*cp.pi)
        c2 = 1   /(4*cp.pi*self.eta0)
        phf = cp.exp(1j*self.k0*(Rint - self.r_ff)) / self.r_ff # Original phase factor
        
        Rdist_gpu = cp.asarray(Rdist)
        I_gpu = cp.zeros(total_obs, dtype=cp.float64)

        # Process final calculation in batches to avoid large intermediate E_inf array
        for start, end in self._batches(total_obs):
            Rb = hatR_gpu[start:end]
            sumE_batch = sumE_total[start:end]
            sumH_batch = sumH_total[start:end]

            E_inf = (c1*cp.cross(Rb, sumE_batch) - c2*cp.cross(Rb, sumH_batch)) * phf
            H_inf = cp.cross(Rb, E_inf) / self.eta0
            S_inf = 0.5 * cp.real(cp.cross(E_inf, cp.conj(H_inf)))
            I_gpu[start:end] = cp.einsum('ij,ij->i', S_inf, Rb) * (Rdist_gpu[start:end]**2)

        I_gpu = cp.clip(I_gpu, 0, None)
        if save_unnorm_path:
            unnorm_I = cp.asnumpy(I_gpu).reshape(z_obs_arr.size, phi_obs_arr.size)
            np.save(save_unnorm_path, unnorm_I)
        if normalize and I_gpu.max() > 0:
            I_gpu /= I_gpu.max()

        I = cp.asnumpy(I_gpu).reshape(z_obs_arr.size, phi_obs_arr.size)
        return z_obs_arr, phi_obs_arr, I

    def compute_stratton_chu_caps(self, r_cap_vals, phi_cap_vals, normalize=True, save_unnorm_path=None):
        """
        This function is preserved for API compatibility but is unused by the main
        script. The correct, combined calculation is now in compute_stratton_chu_cylinder.
        """
        # Original code is preserved here.
        rc = np.asarray(r_cap_vals)
        φc = np.asarray(phi_cap_vals)
        Rint = self.r_nf
        half = self.l_nf / 2
        nr, nφc = 20, 48
        r_i = np.linspace(0, Rint, nr)
        φ_i = np.linspace(0, 2*np.pi, nφc, endpoint=False)
        dr = Rint/(nr-1) if nr > 1 else 0
        dφc_i = 2*np.pi/nφc
        # Returns zero intensity as this function is not meant to be used for the correct result.
        I_top = np.zeros((rc.size, φc.size))
        I_bot = np.zeros((rc.size, φc.size))
        # Since this is unused and returns zeros, saving unnormalized data is not applicable here.
        # If needed in the future, similar saving logic can be added.
        return r_cap_vals, phi_cap_vals, I_top, I_bot