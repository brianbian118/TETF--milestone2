# materials.py
# Registry of Mitsuba materials including a custom tabulated spectral BSDF.
# Works with both RGB and Spectral variants. The tabulated material is only
# offered when running a spectral variant (mi.variant() contains "spectral").

from __future__ import annotations
import csv, math, gc, os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple, Any
from pathlib import Path
import numpy as np
import mitsuba as mi
import drjit as dr

# Get the directory containing this script (Procedural_Yarn folder)
_SCRIPT_DIR = Path(__file__).parent.resolve()

# ---- Try to pick a sensible variant if the caller hasn't already ----
# We don't force a change if a variant is already set by the host app.
try:
    _v = mi.variant()
except Exception:
    _v = ""
if not _v:
    for v in (
        # prefer spectral so custom BSDF becomes available, then fall back
        "cuda_ad_spectral_polarized", "cuda_ad_spectral", "cuda_spectral",
        "llvm_ad_spectral_polarized", "llvm_ad_spectral", "llvm_spectral",
        "cuda_ad_rgb", "cuda_rgb", "llvm_ad_rgb", "llvm_rgb", "scalar_rgb"
    ):
        try:
            mi.set_variant(v)
            break
        except Exception:
            continue

# ------------------------ Utility BSDF builders (RGB) ------------------------

def _rgb_dielectric(color_rgb, alpha, ior):
    return {
        "type": "roughdielectric",
        "diffuse_reflectance": {"type": "rgb", "value": [0,0,0]},  # ignored; kept explicit
        "alpha": float(alpha), "int_ior": float(ior), "ext_ior": 1.0,
        "specular_reflectance": {"type": "rgb", "value": color_rgb},
    }

def _rgb_plastic(color_rgb, alpha, ior):
    return {
        "type": "plastic",
        "diffuse_reflectance": {"type": "rgb", "value": color_rgb},
        "specular_reflectance": {"type": "rgb", "value": [0.04, 0.04, 0.04]},
        "alpha": float(alpha), "int_ior": float(ior), "ext_ior": 1.0,
    }

def _rgb_metallic(color_rgb, alpha, ior):
    return {
        "type": "roughconductor",
        "specular_reflectance": {"type": "rgb", "value": color_rgb},
        "alpha": float(alpha), "int_ior": float(ior), "ext_ior": 1.0,
    }

def _rgb_diffuse(color_rgb):
    return {"type": "diffuse", "reflectance": {"type": "rgb", "value": color_rgb}}

def _rgb_hair(color_rgb, long_rough, azim_rough, tilt_deg, ior=1.55):
    # Classic (RGB) analytic hair. Your yarn engine often likes this for fast previews.
    def _rgb_to_sigma_a(rgb):
        beta_m = 0.3
        denom = 5.969 - 1.685 * beta_m + 0.653 * beta_m * beta_m
        return [(math.log(max(c, 1e-4)) / denom) ** 2 for c in rgb]
    return {
        "type": "hair", "int_ior": float(ior), "ext_ior": 1.0,
        "sigma_a": {"type": "rgb", "value": _rgb_to_sigma_a(color_rgb)},
        "longitudinal_roughness": float(long_rough),
        "azimuthal_roughness": float(azim_rough),
        "scale_tilt": float(tilt_deg)
    }

# ------------------------ Custom Tabulated Spectral BSDF ------------------------
# NOTE: This plugin requires a *spectral* Mitsuba variant. We register it
# unconditionally, but the GUI will only offer it if 'spectral' in mi.variant().

def _dr_fmod(a, b):
    return a - dr.floor(a / b) * b

def _n_cauchy(lam_um: mi.Float, ior_base: float, cauchy_b: float, cauchy_c: float) -> mi.Float:
    return ior_base + cauchy_b * dr.power(lam_um, -2) + cauchy_c * dr.power(lam_um, -4)

def _fresnel_dispersion(cos_theta_i: mi.Float, wl_nm: mi.Float,
                        ior_base: float, cauchy_b: float, cauchy_c: float) -> mi.Float:
    c = dr.clip(cos_theta_i, -1.0, 1.0)
    entering = c >= 0.0
    eta_i = mi.Float(1.0)
    lam_um = wl_nm * 1e-3
    eta_t = _n_cauchy(lam_um, ior_base, cauchy_b, cauchy_c)
    ei = dr.select(entering, eta_i, eta_t)
    et = dr.select(entering, eta_t, eta_i)
    sin_t2 = (ei / et) * (ei / et) * dr.maximum(0.0, 1.0 - c * c)
    total_internal = sin_t2 > 1.0
    cos_t = dr.sqrt(dr.maximum(0.0, 1.0 - sin_t2))

    den_s = ei * c + et * cos_t
    den_s = dr.select(dr.abs(den_s) < 1e-8, dr.copysign(1e-8, den_s), den_s)
    rs = (ei * c - et * cos_t) / den_s

    den_p = et * c + ei * cos_t
    den_p = dr.select(dr.abs(den_p) < 1e-8, dr.copysign(1e-8, den_p), den_p)
    rp = (et * c - ei * cos_t) / den_p

    Fr = 0.5 * (rs * rs + rp * rp)
    return dr.select(total_internal, 1.0, Fr)

class TabulatedSpectralBSDF(mi.BSDF):
    """
    CSV layout (uniform grids):
      lambda_nm, theta_i_deg, phi_i_deg, theta_o_deg, phi_o_deg, S
    Normalizes per (λ,θi,φi) over θo,φo separately for reflection vs transmission.
    """
    def __init__(self, props):
        mi.BSDF.__init__(self, props)

        csv_file = str(props['csv_filename'])
        # Tunable knobs (all optional)
        self.gain = float(props.get('gain', 1.0))
        self.longitudinal_roughness_R  = float(props.get('longitudinal_roughness_R',  0.02))
        self.longitudinal_roughness_TT = float(props.get('longitudinal_roughness_TT', 0.02))
        self.azimuthal_roughness_R     = float(props.get('azimuthal_roughness_R',     0.08))
        self.azimuthal_roughness_TT    = float(props.get('azimuthal_roughness_TT',    0.08))
        self.gain_reflect  = float(props.get('gain_reflect',  1.0))
        self.gain_transmit = float(props.get('gain_transmit', 1.0))
        self.base_multiple_ref = float(props.get('base_multiple_ref', 0.1))
        self.base_multiple_tra = float(props.get('base_multiple_tra', 0.1))
        self.ior_base = float(props.get('ior_base', 1.55))
        self.cauchy_b = float(props.get('cauchy_b', 0.006))
        self.cauchy_c = float(props.get('cauchy_c', -1.0e-5))
        self.absorption_kappa = float(props.get('absorption_kappa', 0.0))

        # ---- Discover uniform grids & row count (pass 0) ----
        wl_set, ti_set, pi_set, to_set, po_set, total_rows = set(), set(), set(), set(), set(), 0
        print(f"DEBUG: csv={csv}, csv.reader={csv.reader}, type(csv.reader)={type(csv.reader)}")
        with open(csv_file, 'r', encoding='utf-8', newline='') as f:
            rr = csv.reader(f); _ = next(rr, None)
            for row in rr:
                if len(row) < 6: continue
                wl, ti, pi, to_, po, _S = row
                wl_set.add(float(wl)); ti_set.add(float(ti)); pi_set.add(float(pi))
                to_set.add(float(to_)); po_set.add(float(po)); total_rows += 1

        self.wavelengths_nm = np.array(sorted(wl_set), dtype=np.float32)
        self.theta_i_grid_deg = np.array(sorted(ti_set), dtype=np.float32)
        self.phi_i_grid_deg   = np.array(sorted(pi_set), dtype=np.float32)
        self.theta_o_grid_deg = np.array(sorted(to_set), dtype=np.float32)
        self.phi_o_grid_deg   = np.array(sorted(po_set), dtype=np.float32)

        self.theta_i_grid = np.deg2rad(self.theta_i_grid_deg)
        self.phi_i_grid   = np.deg2rad(self.phi_i_grid_deg)
        self.theta_o_grid = np.deg2rad(self.theta_o_grid_deg)
        self.phi_o_grid   = np.deg2rad(self.phi_o_grid_deg)

        Wl, Ti, Pi = self.wavelengths_nm.size, self.theta_i_grid.size, self.phi_i_grid.size
        To, Po = self.theta_o_grid.size, self.phi_o_grid.size
        expected = int(Wl) * int(Ti) * int(Pi) * int(To) * int(Po)
        if total_rows != expected:
            raise ValueError(f"CSV grid mismatch: got {total_rows} rows, expected {expected}")

        def _step_uniform(arr: np.ndarray, name: str, atol: float = 1e-6) -> float:
            if arr.size < 2:
                raise ValueError(f"Grid '{name}' needs ≥ 2 samples")
            diffs = np.diff(arr.astype(np.float64))
            step = float(diffs[0])
            if not np.allclose(diffs, step, rtol=0, atol=atol):
                raise ValueError(f"Grid '{name}' must be uniformly sampled")
            return step

        self.wl_min   = float(self.wavelengths_nm[0]); self.wl_step   = _step_uniform(self.wavelengths_nm, "wavelengths")
        self.theta_i_min_deg = float(self.theta_i_grid_deg[0]); self.theta_i_step_deg = _step_uniform(self.theta_i_grid_deg, "theta_i_deg")
        self.phi_i_min_deg   = float(self.phi_i_grid_deg[0]);   self.phi_i_step_deg   = _step_uniform(self.phi_i_grid_deg, "phi_i_deg")
        self.theta_o_min_deg = float(self.theta_o_grid_deg[0]); self.theta_o_step_deg = _step_uniform(self.theta_o_grid_deg, "theta_o_deg")
        self.phi_o_min_deg   = float(self.phi_o_grid_deg[0]);   self.phi_o_step_deg   = _step_uniform(self.phi_o_grid_deg, "phi_o_deg")

        self.theta_i_min = float(self.theta_i_grid[0]); self.theta_i_step = float(self.theta_i_grid[1] - self.theta_i_grid[0])
        self.phi_i_min   = float(self.phi_i_grid[0]);   self.phi_i_step   = float(self.phi_i_grid[1]   - self.phi_i_grid[0])
        self.theta_o_min = float(self.theta_o_grid[0]); self.theta_o_step = float(self.theta_o_grid[1] - self.theta_o_grid[0])
        self.phi_o_min   = float(self.phi_o_grid[0]);   self.phi_o_step   = float(self.phi_o_grid[1]   - self.phi_o_grid[0])

        ref_edge_deg = 90.0 + 1e-6
        dtheta = math.radians(self.theta_o_step_deg)
        dphi   = math.radians(self.phi_o_step_deg)
        eps = 1e-8

        # ---- Build denominators for normalization (pass 1) ----
        denom_ref = np.zeros((Wl, Ti, Pi), dtype=np.float64)
        denom_tra = np.zeros((Wl, Ti, Pi), dtype=np.float64)

        def idx1(val, vmin, vstep, n):
            i = int(round((val - vmin) / vstep))
            return min(max(i, 0), n-1)

        print(f"DEBUG Pass 1: csv.reader={csv.reader}")
        with open(csv_file, 'r', encoding='utf-8', newline='') as f:
            rr = csv.reader(f); _ = next(rr, None)
            for row in rr:
                if len(row) < 6: continue
                wl, ti, pi, to_, _po, S = row
                wl = float(wl); ti = float(ti); pi = float(pi); to_ = float(to_); S = float(S)
                wi = idx1(wl, self.wl_min, self.wl_step, Wl)
                i0 = idx1(ti, self.theta_i_min_deg, self.theta_i_step_deg, Ti)
                i1 = idx1(pi, self.phi_i_min_deg, self.phi_i_step_deg, Pi)
                sin_to = math.sin(math.radians(to_))
                if to_ <= ref_edge_deg:
                    denom_ref[wi, i0, i1] += S * sin_to
                else:
                    denom_tra[wi, i0, i1] += S * sin_to

        denom_ref = denom_ref * dtheta * dphi + eps
        denom_tra = denom_tra * dtheta * dphi + eps

        # ---- Fill normalized table (pass 2) ----
        table_all = np.zeros((Wl, Ti, Pi, To, Po), dtype=np.float32)
        print(f"DEBUG Pass 2: csv.reader={csv.reader}")
        with open(csv_file, 'r', encoding='utf-8', newline='') as f:
            rr = csv.reader(f); _ = next(rr, None)
            for row in rr:
                if len(row) < 6: continue
                wl, ti, pi, to_, po, S = row
                wl = float(wl); ti = float(ti); pi = float(pi); to_ = float(to_); po = float(po); S = float(S)
                wi = idx1(wl, self.wl_min, self.wl_step, Wl)
                i0 = idx1(ti, self.theta_i_min_deg, self.theta_i_step_deg, Ti)
                i1 = idx1(pi, self.phi_i_min_deg, self.phi_i_step_deg, Pi)
                i2 = idx1(to_, self.theta_o_min_deg, self.theta_o_step_deg, To)
                i3 = idx1(po, self.phi_o_min_deg, self.phi_o_step_deg, Po)
                denom = denom_ref if to_ <= ref_edge_deg else denom_tra
                table_all[wi, i0, i1, i2, i3] = np.float32(S / denom[wi, i0, i1])

        if self.gain != 1.0:
            table_all *= self.gain

        # ---- Precompute multiple scattering gains vs wavelength ----
        num_quad = 90
        theta_quad = np.linspace(0, np.pi/2, num_quad)
        sin_theta = np.sin(theta_quad); cos_theta = np.cos(theta_quad)
        multiple_ref_wl = np.zeros(Wl, dtype=np.float32)
        multiple_tra_wl = np.zeros(Wl, dtype=np.float32)
        for w in range(Wl):
            wl_nm = self.wavelengths_nm[w]
            F_quad = self._fresnel_np(cos_theta, wl_nm)
            integ = np.trapz(F_quad * cos_theta * sin_theta, theta_quad)
            R_hem = 2 * integ
            T_hem = 1 - R_hem - self.absorption_kappa
            multiple_ref_wl[w] = self.base_multiple_ref * (T_hem ** 2)
            multiple_tra_wl[w] = self.base_multiple_tra * (T_hem ** 2)

        # ---- Upload to Dr.Jit buffers ----
        float_dtype = np.float32 if ('cuda' in mi.variant() or 'llvm' in mi.variant()) else np.float64
        all_data = np.ascontiguousarray(table_all.ravel().astype(float_dtype, copy=False))
        del table_all; gc.collect()

        self.table_all_buf = mi.Float(all_data)
        del all_data; gc.collect()

        self.multiple_ref_buf = mi.Float(multiple_ref_wl.astype(float_dtype))
        self.multiple_tra_buf = mi.Float(multiple_tra_wl.astype(float_dtype))

        # Strides & counts for 4D interpolation
        self.n_wl, self.n_theta_i, self.n_phi_i, self.n_theta_o, self.n_phi_o = Wl, Ti, Pi, To, Po
        self.s_wl = mi.UInt32(Ti * Pi * To * Po)
        self.s0 = mi.UInt32(Pi * To * Po)
        self.s1 = mi.UInt32(To * Po)
        self.s2 = mi.UInt32(Po)
        self.s3 = mi.UInt32(1)

        flags = (mi.BSDFFlags.GlossyReflection | mi.BSDFFlags.GlossyTransmission |
                 mi.BSDFFlags.Anisotropic | mi.BSDFFlags.FrontSide |
                 mi.BSDFFlags.BackSide | mi.BSDFFlags.NonSymmetric)
        self.m_components = [flags]
        self.m_flags = flags

    # Fresnel helper (numpy) for precomp
    def _fresnel_np(self, cos_theta_i, wl_nm):
        c = np.clip(cos_theta_i, -1.0, 1.0)
        entering = c >= 0.0
        eta_i = 1.0
        lam_um = wl_nm * 1e-3
        eta_t = (self.ior_base + self.cauchy_b * lam_um**(-2) + self.cauchy_c * lam_um**(-4))
        ei = np.where(entering, eta_i, eta_t)
        et = np.where(entering, eta_t, eta_i)
        sin_t2 = (ei / et)**2 * np.maximum(0.0, 1.0 - c**2)
        total_internal = sin_t2 > 1.0
        cos_t = np.sqrt(np.maximum(0.0, 1.0 - sin_t2))
        den_s = ei * c + et * cos_t
        den_s = np.where(np.abs(den_s) < 1e-8, np.copysign(1e-8, den_s), den_s)
        rs = (ei * c - et * cos_t) / den_s
        den_p = et * c + ei * cos_t
        den_p = np.where(np.abs(den_p) < 1e-8, np.copysign(1e-8, den_p), den_p)
        rp = (et * c - ei * cos_t) / den_p
        Fr = 0.5 * (rs**2 + rp**2)
        return np.where(total_internal, 1.0, Fr)

    # 4D angular interpolation; wavelength blend
    def _interp(self, buf, wl_idx, theta_i, phi_i, theta_o, phi_o):
        u0 = (theta_i - self.theta_i_min) / self.theta_i_step
        u1 = (phi_i   - self.phi_i_min)   / self.phi_i_step
        u2 = (theta_o - self.theta_o_min) / self.theta_o_step
        u3 = (phi_o   - self.phi_o_min)   / self.phi_o_step
        i0 = dr.clip(mi.UInt32(dr.floor(u0)), 0, mi.UInt32(self.n_theta_i - 2))
        i1 = dr.clip(mi.UInt32(dr.floor(u1)), 0, mi.UInt32(self.n_phi_i   - 2))
        i2 = dr.clip(mi.UInt32(dr.floor(u2)), 0, mi.UInt32(self.n_theta_o - 2))
        i3 = dr.clip(mi.UInt32(dr.floor(u3)), 0, mi.UInt32(self.n_phi_o   - 2))
        f0 = u0 - mi.Float(i0); f1 = u1 - mi.Float(i1); f2 = u2 - mi.Float(i2); f3 = u3 - mi.Float(i3)

        idx = wl_idx*self.s_wl + i0*self.s0 + i1*self.s1 + i2*self.s2 + i3*self.s3
        g = lambda off: dr.gather(mi.Float, buf, idx + off)

        v0000 = g(mi.UInt32(0)); v0001 = g(mi.UInt32(1))
        v0010 = g(self.s3); v0011 = g(self.s3 + mi.UInt32(1))
        v0100 = g(self.s2); v0101 = g(self.s2 + mi.UInt32(1))
        v0110 = g(self.s2 + self.s3); v0111 = g(self.s2 + self.s3 + mi.UInt32(1))
        v1000 = g(self.s1); v1001 = g(self.s1 + mi.UInt32(1))
        v1010 = g(self.s1 + self.s3); v1011 = g(self.s1 + self.s3 + mi.UInt32(1))
        v1100 = g(self.s1 + self.s2); v1101 = g(self.s1 + self.s2 + mi.UInt32(1))
        v1110 = g(self.s1 + self.s2 + self.s3); v1111 = g(self.s1 + self.s2 + self.s3 + mi.UInt32(1))

        v000 = v0000*(1-f3) + v0001*f3; v001 = v0010*(1-f3) + v0011*f3
        v010 = v0100*(1-f3) + v0101*f3; v011 = v0110*(1-f3) + v0111*f3
        v100 = v1000*(1-f3) + v1001*f3; v101 = v1010*(1-f3) + v1011*f3
        v110 = v1100*(1-f3) + v1101*f3; v111 = v1110*(1-f3) + v1111*f3
        v00 = v000*(1-f2) + v001*f2; v01 = v010*(1-f2) + v011*f2
        v10 = v100*(1-f2) + v101*f2; v11 = v110*(1-f2) + v111*f2
        v0 = v00*(1-f1) + v01*f1; v1 = v10*(1-f1) + v11*f1
        return v0*(1-f0) + v1*f0

    def eval(self, ctx, si, wo, active=True):
        # spectral-only: si.wavelengths exists
        theta_i = dr.acos(dr.clip(si.wi[2], -1.0, 1.0))
        phi_i   = _dr_fmod(dr.atan2(si.wi[1], si.wi[0]) + 2.0*np.pi, 2.0*np.pi)
        theta_o = dr.acos(dr.clip(wo[2], -1.0, 1.0))
        phi_o   = _dr_fmod(dr.atan2(wo[1], wo[0]) + 2.0*np.pi, 2.0*np.pi)

        wl = si.wavelengths[0]  # nm
        u_wl = (wl - self.wl_min) / self.wl_step
        i_wl = dr.clip(mi.UInt32(dr.floor(u_wl)), 0, mi.UInt32(self.n_wl - 2))
        f_wl = u_wl - mi.Float(i_wl)

        S0 = self._interp(self.table_all_buf, i_wl, theta_i, phi_i, theta_o, phi_o)
        S1 = self._interp(self.table_all_buf, i_wl + mi.UInt32(1), theta_i, phi_i, theta_o, phi_o)
        S  = (1.0 - f_wl) * S0 + f_wl * S1

        F = _fresnel_dispersion(dr.clip(si.wi[2], -1.0, 1.0), wl, self.ior_base, self.cauchy_b, self.cauchy_c)
        eta_real = _n_cauchy(wl * 1e-3, self.ior_base, self.cauchy_b, self.cauchy_c)
        eta_rel = dr.select(si.wi[2] >= 0, 1.0/eta_real, eta_real)
        trans_scale = eta_rel * eta_rel

        same_hem = dr.sign(si.wi[2]) == dr.sign(wo[2])
        lr = dr.select(same_hem, self.longitudinal_roughness_R,  self.longitudinal_roughness_TT)
        ar = dr.select(same_hem, self.azimuthal_roughness_R,     self.azimuthal_roughness_TT)
        gh = dr.select(same_hem, self.gain_reflect,              self.gain_transmit)

        S = dr.select(wo[2] >= 0.0, F * S, (1.0 - F) * trans_scale * S)
        S *= dr.exp(-lr * theta_i * theta_o - ar * dr.abs(phi_i - phi_o))
        S *= gh

        mr = (1.0 - f_wl) * dr.gather(mi.Float, self.multiple_ref_buf, i_wl) + f_wl * dr.gather(mi.Float, self.multiple_ref_buf, i_wl + 1)
        mt = (1.0 - f_wl) * dr.gather(mi.Float, self.multiple_tra_buf, i_wl) + f_wl * dr.gather(mi.Float, self.multiple_tra_buf, i_wl + 1)
        S += dr.select(same_hem, mr / dr.pi, mt / dr.pi)

        S = dr.select(dr.isfinite(S), S, mi.Float(0.0))
        valid = (dr.abs(si.wi[2]) > 0) & (dr.abs(wo[2]) > 0)
        return dr.select(valid, mi.Spectrum(S), mi.Spectrum(0.0))

    def pdf(self, ctx, si, wo, active=True):
        wl = si.wavelengths[0]
        F = _fresnel_dispersion(dr.clip(si.wi[2], -1.0, 1.0), wl, self.ior_base, self.cauchy_b, self.cauchy_c)
        pdf_up = mi.warp.square_to_cosine_hemisphere_pdf(dr.select(wo[2] >= 0, wo, -wo))
        return dr.maximum(dr.select(wo[2] >= 0, F * pdf_up, (1.0 - F) * pdf_up), 1e-6)

    def sample(self, ctx, si, sample1, sample2, active=True):
        bs = mi.BSDFSample3f()
        cos_i = dr.clip(si.wi[2], -1.0, 1.0)
        wl = si.wavelengths[0]
        F = _fresnel_dispersion(cos_i, wl, self.ior_base, self.cauchy_b, self.cauchy_c)
        reflect = sample1 < F
        wo_up = mi.warp.square_to_cosine_hemisphere(sample2)
        bs.wo = dr.select(reflect, wo_up, -wo_up)
        pdf_up = mi.warp.square_to_cosine_hemisphere_pdf(wo_up)
        bs.pdf = dr.maximum(dr.select(reflect, F * pdf_up, (1.0 - F) * pdf_up), 1e-6)
        eta_real = _n_cauchy(wl * 1e-3, self.ior_base, self.cauchy_b, self.cauchy_c)
        eta_rel = dr.select(si.wi[2] >= 0, 1.0/eta_real, eta_real)
        bs.sampled_type = mi.UInt32(dr.select(reflect, int(mi.BSDFFlags.GlossyReflection), int(mi.BSDFFlags.GlossyTransmission)))
        bs.eta = dr.select(reflect, 1.0, eta_rel)
        bs.sampled_component = 0
        value = self.eval(ctx, si, bs.wo, active) * dr.abs(bs.wo[2]) / bs.pdf
        return bs, value

# Register custom plugin
mi.register_bsdf("tabulated_spectral", lambda props: TabulatedSpectralBSDF(props))

# ------------------------ Material registry & API ------------------------

@dataclass
class ParamSpec:
    name: str
    label: str
    kind: str   # 'float', 'color', 'path'
    default: Any

@dataclass
class MaterialSpec:
    key: str
    label: str
    params: List[ParamSpec]
    builder: Callable[[Dict[str, Any]], Dict[str, Any]]
    available: Callable[[], bool] = field(default=lambda: True)

def _is_spectral() -> bool:
    try:
        return "spectral" in mi.variant()
    except Exception:
        return False

_REGISTRY: Dict[str, MaterialSpec] = {}

def register(spec: MaterialSpec):
    _REGISTRY[spec.key] = spec

# ---- Built-ins (RGB & Spectral-agnostic) ----

register(MaterialSpec(
    key="diffuse", label="Diffuse (RGB)",
    params=[ParamSpec("color", "Color (RGB)", "color", [0.75,0.75,0.75])],
    builder=lambda p: _rgb_diffuse(p.get("color", [0.75,0.75,0.75])),
))

register(MaterialSpec(
    key="plastic", label="Plastic (RGB)",
    params=[ParamSpec("color", "Color (RGB)", "color", [0.75,0.75,0.75]),
            ParamSpec("alpha", "Roughness α", "float", 0.08),
            ParamSpec("ior",   "IOR", "float", 1.55)],
    builder=lambda p: _rgb_plastic(p.get("color",[0.75,0.75,0.75]),
                                   p.get("alpha",0.08), p.get("ior",1.55)),
))

register(MaterialSpec(
    key="dielectric", label="Dielectric (RGB)",
    params=[ParamSpec("color", "Specular color (RGB)", "color", [0.75,0.75,0.75]),
            ParamSpec("alpha", "Roughness α", "float", 0.08),
            ParamSpec("ior",   "IOR", "float", 1.55)],
    builder=lambda p: _rgb_dielectric(p.get("color",[0.75,0.75,0.75]),
                                      p.get("alpha",0.08), p.get("ior",1.55)),
))

register(MaterialSpec(
    key="metallic", label="Metallic (RGB)",
    params=[ParamSpec("color", "Specular color (RGB)", "color", [0.8,0.8,0.8]),
            ParamSpec("alpha", "Roughness α", "float", 0.08),
            ParamSpec("ior",   "IOR (inner)", "float", 1.0)],
    builder=lambda p: _rgb_metallic(p.get("color",[0.8,0.8,0.8]),
                                    p.get("alpha",0.08), p.get("ior",1.0)),
))

register(MaterialSpec(
    key="hair", label="Hair (RGB)",
    params=[ParamSpec("color", "Absorption color (RGB)", "color", [0.9,0.8,0.7]),
            ParamSpec("long_rough", "Longitudinal roughness", "float", 0.1),
            ParamSpec("azim_rough", "Azimuthal roughness", "float", 0.3),
            ParamSpec("tilt", "Tilt (deg)", "float", 0.0)],
    builder=lambda p: _rgb_hair(p.get("color",[0.9,0.8,0.7]),
                                p.get("long_rough",0.1), p.get("azim_rough",0.3), p.get("tilt",0.0)),
))

# ---- Custom tabulated spectral ----

def _build_tabulated(p: Dict[str, Any]) -> Dict[str, Any]:
    # Only build the dict; Mitsuba loads the plugin by key
    d = {
        "type": "tabulated_spectral",
        "csv_filename": str(p["csv_filename"]),
        "gain": float(p.get("gain", 1.0)),
        "longitudinal_roughness_R":  float(p.get("long_R",  0.02)),
        "longitudinal_roughness_TT": float(p.get("long_TT", 0.02)),
        "azimuthal_roughness_R":     float(p.get("azi_R",   0.08)),
        "azimuthal_roughness_TT":    float(p.get("azi_TT",  0.08)),
        "gain_reflect":  float(p.get("gain_R",  1.0)),
        "gain_transmit": float(p.get("gain_TT", 1.0)),
        "base_multiple_ref": float(p.get("ms_R", 0.1)),
        "base_multiple_tra": float(p.get("ms_TT", 0.1)),
        "ior_base":  float(p.get("ior_base", 1.55)),
        "cauchy_b":  float(p.get("cauchy_b", 0.006)),
        "cauchy_c":  float(p.get("cauchy_c", -1.0e-5)),
        "absorption_kappa": float(p.get("abs_kappa", 0.0)),
    }
    return d

register(MaterialSpec(
    key="tabulated_spectral", label="Tabulated Spectral (CSV)",
    params=[
        ParamSpec("csv_filename", "CSV file", "path", str(_SCRIPT_DIR / "data/bsdf_table.csv")),
        ParamSpec("gain",   "Global gain", "float", 1.0),
        ParamSpec("long_R", "Long rough R", "float", 0.02),
        ParamSpec("long_TT","Long rough TT", "float", 0.02),
        ParamSpec("azi_R",  "Azim rough R", "float", 0.08),
        ParamSpec("azi_TT", "Azim rough TT","float", 0.08),
        ParamSpec("gain_R", "Gain Reflect", "float", 1.0),
        ParamSpec("gain_TT","Gain Transmit","float", 1.0),
        ParamSpec("ms_R",   "Multi-scatter R", "float", 0.1),
        ParamSpec("ms_TT",  "Multi-scatter TT","float", 0.1),
        ParamSpec("ior_base","IOR base", "float", 1.55),
        ParamSpec("cauchy_b","Cauchy B", "float", 0.006),
        ParamSpec("cauchy_c","Cauchy C", "float", -1.0e-5),
        ParamSpec("abs_kappa","Absorption κ", "float", 0.0),
    ],
    builder=_build_tabulated,
    available=_is_spectral,
))

# ------------------------ Public API ------------------------

def available_material_specs() -> List[MaterialSpec]:
    """Return specs filtered by availability (e.g., spectral-only hidden in RGB)."""
    return [s for s in _REGISTRY.values() if s.available()]

def get_spec(key: str) -> MaterialSpec:
    return _REGISTRY[key]

def build_bsdf(key: str, params: Dict[str, Any]) -> Dict[str, Any]:
    return get_spec(key).builder(params)
