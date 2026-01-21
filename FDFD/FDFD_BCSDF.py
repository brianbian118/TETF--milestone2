#!/usr/bin/env python3
"""
FDFD_BCSDF.py - Volumetric FDFD Scattering Simulation
Generates bidirectional cross-section distribution functions using FDFD simulation.
Uses wavelet-based geometry from BEM geometry.py module.

Key Features:
- Volumetric approach handles coatings, layers, and voids
- Subpixel-averaged permittivity distributions
- Z-invariant (cylindrical) geometry
- Compatible with BEM distribution files
- Saves tabular near/far field data, interference textures, etc.

Usage:
    cd FDFD
    conda activate scat_env
    
    # Define path to distribution
    $DIST = "..\\sim_io\\shape_distributions\\yarn_distribution"
    
    # Single fiber simulation (default)
    python FDFD_BCSDF.py --export-dir $DIST
    
    # Single + multi bundles
    python FDFD_BCSDF.py --export-dir $DIST --dist single multi
"""

import os
import sys
import argparse
import json
import shutil
import csv
import time
import itertools
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from tqdm import tqdm
import logging

# Import FDFD modules
import sim_globals
import importlib
importlib.reload(sim_globals)
from sim_globals import SIM

# Import config loader
from fdfd_config_loader import (
    load_fdfd_config, apply_fdfd_config, 
    compute_ior_from_cauchy, print_config_summary, SIM_CONFIG_FILENAME
)

# Import local geometry module (for Distribution, CompactFiber, FastCodec)
from utils.geometry import Distribution, CompactFiber, FastCodec, load_all_distributions

# Import FDFD core components
from utils.domain import PML, AnalyticShape, Device
from utils.yeeder import yeeder3d
from utils.fdfd_utils import curl_E_to_H, check_gpu_memory, aggressive_gpu_cleanup
from utils.source import build_tem_wave
from utils.n2f import FarFieldCalculator
from utils.preconditioners import PreconditionerFactory
from utils.plotter2 import visualize_all
from utils.io_utils import mkdir_if_needed, save_json_config

from utils.fiber_shapes import circle
# GPU imports
try:
    import cupy as cp
    import cupyx.scipy.sparse as cpsp
    import cupyx.scipy.sparse.linalg as cpx_linalg
    HAS_GPU = True
except ImportError:
    HAS_GPU = False
    print("Warning: CuPy not available. GPU acceleration disabled.")


class FDFDGlobalState:
    """Container for global state variables."""
    def __init__(self):
        self.dx = self.dy = self.dz = None
        self.ngrid = self.res = self.npml = self.bc = None
        self.xvals = self.yvals = self.zvals = None
        self.n_total = self.domain = None
        self.nx = self.ny = self.nz = None
        self.eps_3d = self.mask_3d = self.contours = None
        self.eps_big = self.eps_bg_big = None
        self.device = None
        self.ffc = None

GSTATE = FDFDGlobalState()


def setup_gpu():
    """Initialize GPU if available."""
    if not HAS_GPU:
        return np
    try:
        n_dev = cp.cuda.runtime.getDeviceCount()
        if n_dev:
            cp.cuda.Device(0).use()
            print(f"✅ CuPy active (device 0 of {n_dev})")
            return cp
        else:
            print("0 GPUs visible – falling back to NumPy")
            return np
    except Exception as e:
        print(f"GPU setup failed ({e!r}); using CPU")
        return np


def init_grid_and_globals(derived_config):
    """Initialize grid parameters from a given derived simulation configuration."""
    sim = SIM.simulation
    GSTATE.npml = derived_config.NPML
    GSTATE.bc = derived_config.PBC
    GSTATE.dx = derived_config.DX
    GSTATE.dy = derived_config.DY
    GSTATE.dz = derived_config.DZ
    r_obj = float(sim.radius)
    GSTATE.domain = derived_config.DOMAIN
    GSTATE.nx, GSTATE.ny, GSTATE.nz = derived_config.Nx, derived_config.Ny, derived_config.Nz
    GSTATE.ngrid = derived_config.NGRID
    GSTATE.res = derived_config.RES
    GSTATE.n_total = derived_config.N_TOTAL
    GSTATE.xvals = np.array(derived_config.XVALS)
    GSTATE.yvals = np.array(derived_config.YVALS)
    GSTATE.zvals = np.array(derived_config.ZVALS)
    print("\n" + "=" * 60)
    print(f"INITIALISING FOR WL = {derived_config.wl_nm:.1f} nm: Fiber (radius = {r_obj:.3e} m)")
    print(f" NPML = {GSTATE.npml}, BC = {GSTATE.bc}")
    print(f" Grid = {GSTATE.ngrid}, Δx = {GSTATE.dx:.3e} m (≈ {derived_config.ppw:.1f} pts/λ)")
    print(f" Domain side = {GSTATE.domain:.3e} m ({sim.n_radii_side} × {r_obj:.3e})")
    print("=" * 60 + "\n")


def init_device_from_distribution(wavelength_m: float, distribution: Distribution, 
                                  codec: FastCodec, n_fiber: complex, n_bg: float):
    """Initialize the Device object using a fiber distribution.
    
    Args:
        wavelength_m: Wavelength in meters
        distribution: Fiber distribution
        codec: FastCodec for shape decoding
        n_fiber: Complex refractive index of fiber
        n_bg: Background refractive index
    """
    sim = SIM.simulation
    
    # For single fiber, use the first fiber's shape parameters
    fiber = distribution.fibers[0]
    
    # Get effective radius from the fiber (decode wavelets to get profile)
    effective_radius = fiber.get_effective_radius(codec) * 1e-6  # Convert μm to meters
    
    # Use circular shape as approximation for FDFD
    # The wavelet-encoded shapes are approximated as circles with equivalent radius

    shape_obj = AnalyticShape(
        shape_fn=circle,
        shape_params={"a": 1.0, "b": 1.0},  # Unit circle
        radius_phys=effective_radius,
        sub_n=11
    )
    
    pml_opts = SIM.simulation.pml.to_dict()
    
    GSTATE.device = Device(
        Nx=GSTATE.nx, Ny=GSTATE.ny, Nz=GSTATE.nz,
        dx=GSTATE.dx, dy=GSTATE.dy, dz=GSTATE.dz,
        NPML=GSTATE.npml, PBC=GSTATE.bc,
        n_bg=n_bg,
        n_obj_real=float(n_fiber.real),
        n_obj_imag=float(n_fiber.imag),
        shape_obj=shape_obj,
        wavelength=wavelength_m,
        sub_n=11,
        pml_opts=pml_opts,
        eta0=SIM.physical_constants["eta0"],
        visualize=False,
        title_prefix=f"Fiber_{effective_radius*1e6:.2f}um",
        save_dir=SIM.simulation.paths.save_dir
    )
    
    GSTATE.eps_3d = GSTATE.device.eps3d.astype(np.complex128)
    GSTATE.contours = GSTATE.device.contour.copy()
    GSTATE.mask_3d = GSTATE.device.mask_xy
    GSTATE.eps_big = GSTATE.device.EPS_BIG
    GSTATE.eps_bg_big = GSTATE.device.EPS_BG_BIG


def init_far_field_calculator():
    """Initialize the FarFieldCalculator."""
    GSTATE.ffc = FarFieldCalculator(SIM)
    dims = GSTATE.ffc._compute_surface_dimensions()
    SIM.measurement.near_field_radius = dims["nf_radius"]
    SIM.measurement.near_field_length = dims["nf_length"]
    SIM.measurement.far_field_radius = dims["ff_radius"]
    SIM.measurement.far_field_length = dims["ff_length"]
    z_lin = np.linspace(
        -dims["ff_length"]/2,
        dims["ff_length"]/2,
        int(SIM.measurement.n_z_cyl)
    )
    SIM.measurement.z_cyl = z_lin.tolist()


def run_single_fdfd_simulation(args):
    """
    Run a single FDFD simulation with given parameters.
    Returns a dictionary with results.
    """
    start_time = time.perf_counter()
    phi_i_rad, theta_i_rad, wl, pol_deg, phase_deg, omega, eta0, mu0 = args
    
    # 1) Incident wavevector
    k0 = np.complex128(2*np.pi/wl)
    omega = 2*np.pi*SIM.physical_constants["c0"]/wl
    eta0 = SIM.physical_constants["eta0"]
    mu0 = SIM.physical_constants["mu0"]
    
    kinc = np.array([
        np.sin(theta_i_rad)*np.cos(phi_i_rad),
        np.sin(theta_i_rad)*np.sin(phi_i_rad),
        np.cos(theta_i_rad)
    ]) * k0
    sf_normal = kinc.real/np.linalg.norm(kinc.real)
    
    # 2) Build incident wave
    pad_thickness = 1.0 * wl
    fade_thickness = 2.0 * wl
    
    Einc = build_tem_wave(
        k0, GSTATE.nx, GSTATE.ny, GSTATE.nz, GSTATE.dx, GSTATE.dy, GSTATE.dz,
        wl, np.degrees(theta_i_rad), np.degrees(phi_i_rad),
        npml=GSTATE.npml,
        pad_thickness=pad_thickness,
        fade_thickness=fade_thickness,
        pol_angle_deg=pol_deg,
        phase_angle_deg=phase_deg,
        amplitude=1.0,
        phase_correct=False,
        longitudinal=None,
        long_ratio=0.0
    )
    
    # 3) Split E, compute Hinc
    Ex_inc = Einc[0:GSTATE.n_total].reshape(GSTATE.ngrid)
    Ey_inc = Einc[GSTATE.n_total:2*GSTATE.n_total].reshape(GSTATE.ngrid)
    Ez_inc = Einc[2*GSTATE.n_total:3*GSTATE.n_total].reshape(GSTATE.ngrid)
    
    # 4) Assemble + solve
    CE, CH = GSTATE.device.build_STRETCHED_CURL_MATRICES(kinc)
    A = CH @ CE - k0**2 * GSTATE.eps_big
    A_bg = CH @ CE - k0**2 * GSTATE.eps_bg_big
    rhs = -(A - A_bg) @ Einc
    
    if HAS_GPU:
        A_gpu = cpsp.csc_matrix(A)
        del A, A_bg
        rhs_gpu = cp.asarray(rhs)
        del rhs
        x0_gpu = cp.zeros_like(rhs_gpu)
        
        prec = SIM.simulation.get("preconditioner", {"type":"none"})
        if prec.get("type") != "none":
            M_obj = PreconditionerFactory.create(prec["type"], A_gpu, **prec.get("params", {}).to_dict())
            M_gpu = M_obj.as_linear_operator()
        else:
            M_gpu = None
        
        last_res = None
        iteration_counter = 0
        
        with tqdm(total=int(SIM.simulation["maxiters"]), desc="GMRES", leave=False) as ipb:
            def cb(res):
                nonlocal last_res, iteration_counter
                last_res = res
                iteration_counter += 1
                if iteration_counter % 100 == 0:
                    ipb.update(iteration_counter - ipb.n)
                    ipb.set_postfix_str(f"res={res:.4e}")
            
            x_sc_gpu, _ = cpx_linalg.gmres(
                A_gpu, rhs_gpu, x0=x0_gpu,
                tol=SIM.simulation["tol"],
                maxiter=int(SIM.simulation["maxiters"]),
                restart=1,
                M=M_gpu,
                callback=cb,
                callback_type='pr_norm'
            )
            if ipb.n < iteration_counter:
                ipb.update(iteration_counter - ipb.n)
        
        E_sc = x_sc_gpu.get()
        del x_sc_gpu
    else:
        # CPU fallback using scipy
        import scipy.sparse.linalg as sp_linalg
        import scipy.sparse as sp
        
        A_csc = sp.csc_matrix(A)
        del A, A_bg
        
        last_res = None
        iteration_counter = 0
        
        def cb(res):
            nonlocal last_res, iteration_counter
            last_res = res
            iteration_counter += 1
        
        E_sc, _ = sp_linalg.gmres(
            A_csc, rhs, x0=np.zeros_like(rhs),
            tol=SIM.simulation["tol"],
            maxiter=int(SIM.simulation["maxiters"]),
            callback=cb,
            callback_type='pr_norm'
        )
    
    if last_res is not None:
        print(f"GMRES finished after {iteration_counter} iterations with residual: {last_res:.2e}")
    
    # 5) Extract field components
    Ex_sc = E_sc[0:GSTATE.n_total].reshape(GSTATE.ngrid)
    Ey_sc = E_sc[GSTATE.n_total:2*GSTATE.n_total].reshape(GSTATE.ngrid)
    Ez_sc = E_sc[2*GSTATE.n_total:3*GSTATE.n_total].reshape(GSTATE.ngrid)
    
    Ex_tot = Ex_inc + Ex_sc
    Ey_tot = Ey_inc + Ey_sc
    Ez_tot = Ez_inc + Ez_sc
    
    Hx_inc_unscaled, Hy_inc_unscaled, Hz_inc_unscaled = curl_E_to_H(Ex_inc, Ey_inc, Ez_inc, GSTATE.dx, GSTATE.dy, GSTATE.dz, omega, mu0)
    Hx_sc_unscaled, Hy_sc_unscaled, Hz_sc_unscaled = curl_E_to_H(Ex_sc, Ey_sc, Ez_sc, GSTATE.dx, GSTATE.dy, GSTATE.dz, omega, mu0)
    
    Hx_tot_unscaled = Hx_inc_unscaled + Hx_sc_unscaled
    Hy_tot_unscaled = Hy_inc_unscaled + Hy_sc_unscaled
    Hz_tot_unscaled = Hz_inc_unscaled + Hz_sc_unscaled
    
    # 6) Calculate flux
    x1d = (np.arange(GSTATE.nx) - GSTATE.nx/2 + 0.5)*GSTATE.dx
    y1d = (np.arange(GSTATE.ny) - GSTATE.ny/2 + 0.5)*GSTATE.dy
    z1d = (np.arange(GSTATE.nz) - GSTATE.nz/2 + 0.5)*GSTATE.dz
    
    pml_x_lo, pml_x_hi, pml_y_lo, pml_y_hi, pml_z_lo, pml_z_hi = GSTATE.npml
    x1, x2 = x1d.min()+pml_x_lo*GSTATE.dx, x1d.max()-pml_x_hi*GSTATE.dx
    y1, y2 = y1d.min()+pml_y_lo*GSTATE.dy, y1d.max()-pml_y_hi*GSTATE.dy
    z1, z2 = z1d.min()+pml_z_lo*GSTATE.dz, z1d.max()-pml_z_hi*GSTATE.dz
    
    corners = np.array([[xi, yi, zi] for xi in (x1,x2) for yi in (y1,y2) for zi in (z1,z2)])
    projs = corners.dot(sf_normal)
    pref, ptr = projs.min(), projs.max()
    
    def flux(Ex, Ey, Ez, Hx, Hy, Hz, n, plane):
        Sx = 0.5*np.real(Ey*np.conj(Hz) - Ez*np.conj(Hy))
        Sy = 0.5*np.real(Ez*np.conj(Hx) - Ex*np.conj(Hz))
        Sz = 0.5*np.real(Ex*np.conj(Hy) - Ey*np.conj(Hx))
        X,Y,Z = np.meshgrid(x1d,y1d,z1d,indexing='ij')
        d = X*n[0] + Y*n[1] + Z*n[2]
        tol = 0.5*(abs(n[0])*GSTATE.dx+abs(n[1])*GSTATE.dy+abs(n[2])*GSTATE.dz)
        mask = np.abs(d - plane) <= tol
        Sn = Sx*n[0] + Sy*n[1] + Sz*n[2]
        area = GSTATE.dx*GSTATE.dy*GSTATE.dz / tol
        return np.sum(Sn[mask]) * area
    
    R = flux(Ex_tot, Ey_tot, Ez_tot, Hx_tot_unscaled, Hy_tot_unscaled, Hz_tot_unscaled, sf_normal, pref)
    T = flux(Ex_tot, Ey_tot, Ez_tot, Hx_tot_unscaled, Hy_tot_unscaled, Hz_tot_unscaled, sf_normal, ptr)
    P_Hx_inc_unscaled, P_Hy_inc_unscaled, P_Hz_inc_unscaled = curl_E_to_H(Ex_inc,Ey_inc,Ez_inc,GSTATE.dx,GSTATE.dy,GSTATE.dz,omega,mu0)
    P = flux(Ex_inc, Ey_inc, Ez_inc, P_Hx_inc_unscaled, P_Hy_inc_unscaled, P_Hz_inc_unscaled, sf_normal, pref)
    Rn, Tn = (R/P, T/P) if P!=0 else (0,0)
    An = 1.0 - (Rn + Tn)
    
    # 7) Scale H-fields for visualization
    scaling_factor = -1j * eta0
    Hx_inc = Hx_inc_unscaled * scaling_factor
    Hy_inc = Hy_inc_unscaled * scaling_factor
    Hz_inc = Hz_inc_unscaled * scaling_factor
    Hx_sc = Hx_sc_unscaled * scaling_factor
    Hy_sc = Hy_sc_unscaled * scaling_factor
    Hz_sc = Hz_sc_unscaled * scaling_factor
    Hx_tot = Hx_tot_unscaled * scaling_factor
    Hy_tot = Hy_tot_unscaled * scaling_factor
    Hz_tot = Hz_tot_unscaled * scaling_factor
    
    # 8) Far-field calculation
    GSTATE.ffc.load_fields(E_sc=(Ex_sc,Ey_sc,Ez_sc), H_sc=(Hx_sc,Hy_sc,Hz_sc), 
                           xvals=GSTATE.xvals, yvals=GSTATE.yvals, zvals=GSTATE.zvals, k0=k0)
    
    sph_theta, sph_phi, I_sph_norm = GSTATE.ffc.compute_stratton_chu_sphere(
        np.asarray(SIM.measurement.theta_r), np.asarray(SIM.measurement.phi_r), normalize=True)
    sph_theta, sph_phi, I_sph_unnorm = GSTATE.ffc.compute_stratton_chu_sphere(
        np.asarray(SIM.measurement.theta_r), np.asarray(SIM.measurement.phi_r), normalize=False)
    cyl_z, cyl_phi, I_cyl_norm = GSTATE.ffc.compute_stratton_chu_cylinder(
        np.asarray(SIM.measurement.z_cyl), np.asarray(SIM.measurement.phi_cyl), normalize=True)
    cyl_z, cyl_phi, I_cyl_unnorm = GSTATE.ffc.compute_stratton_chu_cylinder(
        np.asarray(SIM.measurement.z_cyl), np.asarray(SIM.measurement.phi_cyl), normalize=False)
    
    return {
        'wl': wl, 'theta_i': theta_i_rad, 'phi_i': phi_i_rad,
        'pol_angle': pol_deg, 'phase_angle': phase_deg,
        'theta_vals': sph_theta, 'phi_vals': sph_phi,
        'z_cyl_vals': cyl_z, 'phi_cyl_vals': cyl_phi,
        'I_sph_norm': I_sph_norm, 'I_sph_unnorm': I_sph_unnorm,
        'I_cyl_norm': I_cyl_norm, 'I_cyl_unnorm': I_cyl_unnorm,
        'reflectance_flux': R, 'transmittance_flux': T, 'P_incident': P,
        'R_norm': Rn, 'T_norm': Tn, 'A_norm': An,
        'Ex_sc': Ex_sc, 'Ey_sc': Ey_sc, 'Ez_sc': Ez_sc,
        'Ex_tot': Ex_tot, 'Ey_tot': Ey_tot, 'Ez_tot': Ez_tot,
        'Hx_sc': Hx_sc, 'Hy_sc': Hy_sc, 'Hz_sc': Hz_sc,
        'Hx_tot': Hx_tot, 'Hy_tot': Hy_tot, 'Hz_tot': Hz_tot,
        'Ex_inc': Ex_inc, 'Ey_inc': Ey_inc, 'Ez_inc': Ez_inc,
        'Hx_inc': Hx_inc, 'Hy_inc': Hy_inc, 'Hz_inc': Hz_inc,
        'residual': last_res,
        'compute_time': time.perf_counter() - start_time
    }


def save_fdfd_results(all_res, output_dir: str, label: str):
    """Save FDFD simulation results to CSV files.
    
    Args:
        all_res: List of result dictionaries
        output_dir: Directory to save results
        label: Label for this simulation set (e.g., 'single', 'bundle_0')
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Transfer/Reflection fluxes
    df_tf = pd.DataFrame([
        {'wl_nm': res['wl'] * 1e9, 'theta_i_deg': np.degrees(res['theta_i']), 'phi_i_deg': np.degrees(res['phi_i']),
         'pol_angle': res['pol_angle'], 'phase_angle': res['phase_angle'],
         'R_flux': res['reflectance_flux'], 'T_flux': res['transmittance_flux'], 'P_incident': res['P_incident'],
         'R_norm': res['R_norm'], 'T_norm': res['T_norm'], 'A_norm': res['A_norm'],
         'residual': res.get('residual', 'N/A'), 'compute_time_s': res.get('compute_time', 0)}
        for res in all_res
    ])
    df_tf.to_csv(os.path.join(output_dir, f'{label}_fluxes.csv'), index=False)
    
    # Spherical far-field data
    df_sph = pd.DataFrame([
        {'wl_nm': res['wl'] * 1e9, 'theta_i_deg': np.degrees(res['theta_i']), 'phi_i_deg': np.degrees(res['phi_i']),
         'pol_angle': res['pol_angle'],
         'theta_r': np.degrees(th), 'phi_r': np.degrees(ph), 
         'intensity_norm': intensity_norm, 'intensity_unnorm': intensity_unnorm}
        for res in all_res 
        for th, row_norm, row_unnorm in zip(res['theta_vals'], res['I_sph_norm'], res['I_sph_unnorm']) 
        for ph, intensity_norm, intensity_unnorm in zip(res['phi_vals'], row_norm, row_unnorm)
    ])
    df_sph.to_csv(os.path.join(output_dir, f'{label}_ff_spherical.csv'), index=False)
    
    # Cylindrical far-field data (near-field proxy for fiber)
    df_cyl = pd.DataFrame([
        {'wl_nm': res['wl'] * 1e9, 'theta_i_deg': np.degrees(res['theta_i']), 'phi_i_deg': np.degrees(res['phi_i']),
         'pol_angle': res['pol_angle'],
         'z_r': z, 'phi_r': np.degrees(ph), 'rho_r': SIM.measurement.far_field_radius,
         'intensity_norm': intensity_norm, 'intensity_unnorm': intensity_unnorm}
        for res in all_res 
        for z, row_norm, row_unnorm in zip(res['z_cyl_vals'], res['I_cyl_norm'], res['I_cyl_unnorm']) 
        for ph, intensity_norm, intensity_unnorm in zip(res['phi_cyl_vals'], row_norm, row_unnorm)
    ])
    df_cyl.to_csv(os.path.join(output_dir, f'{label}_ff_cylindrical.csv'), index=False)
    
    # Polarization-averaged data
    if len(all_res) > 1:
        df_avg_sph = df_sph.groupby(['wl_nm', 'theta_i_deg', 'phi_i_deg', 'theta_r', 'phi_r'])[['intensity_norm', 'intensity_unnorm']].mean().reset_index()
        df_avg_sph.rename(columns={'intensity_norm': 'intensity_norm_avg', 'intensity_unnorm': 'intensity_unnorm_avg'}, inplace=True)
        df_avg_sph.to_csv(os.path.join(output_dir, f'{label}_ff_spherical_avg.csv'), index=False)
        
        df_avg_cyl = df_cyl.groupby(['wl_nm', 'theta_i_deg', 'phi_i_deg', 'z_r', 'phi_r', 'rho_r'])[['intensity_norm', 'intensity_unnorm']].mean().reset_index()
        df_avg_cyl.rename(columns={'intensity_norm': 'intensity_norm_avg', 'intensity_unnorm': 'intensity_unnorm_avg'}, inplace=True)
        df_avg_cyl.to_csv(os.path.join(output_dir, f'{label}_ff_cylindrical_avg.csv'), index=False)
    
    print(f"  Saved results to {output_dir}")
    return df_sph, df_cyl


def save_nearfield_complex_data(all_res, output_dir: str, label: str, r_ref_m: float):
    """Save near-field complex amplitude data for Fresnel-regime propagation.
    
    This stores the complex E-field at a reference sphere, allowing accurate
    Fresnel propagation at render time for intermediate distances.
    
    Args:
        all_res: List of result dictionaries with scattered field data
        output_dir: Directory to save results
        label: Label for this simulation set
        r_ref_m: Reference sphere radius in meters
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Group results by wavelength and incident angle
    nf_data = {}
    for res in all_res:
        wl_nm = res['wl'] * 1e9
        theta_i = np.degrees(res['theta_i'])
        phi_i = np.degrees(res['phi_i'])
        pol = res['pol_angle']
        
        key = (wl_nm, theta_i, phi_i, pol)
        
        # Store complex scattered field components at grid points
        # These can be interpolated to any near-field surface
        nf_data[key] = {
            'Ex_sc': res['Ex_sc'],
            'Ey_sc': res['Ey_sc'],
            'Ez_sc': res['Ez_sc'],
            'Hx_sc': res['Hx_sc'],
            'Hy_sc': res['Hy_sc'],
            'Hz_sc': res['Hz_sc'],
        }
    
    # Extract unique parameters
    wavelengths_nm = sorted(set(k[0] for k in nf_data.keys()))
    theta_i_deg = sorted(set(k[1] for k in nf_data.keys()))
    phi_i_deg = sorted(set(k[2] for k in nf_data.keys()))
    pol_angles = sorted(set(k[3] for k in nf_data.keys()))
    
    # Save as HDF5 for efficient storage of complex arrays
    try:
        import h5py
        nf_path = os.path.join(output_dir, f'{label}_nearfield_complex.h5')
        with h5py.File(nf_path, 'w') as f:
            # Metadata
            f.attrs['r_ref_m'] = r_ref_m
            f.attrs['r_ref_um'] = r_ref_m * 1e6
            f.attrs['description'] = 'Complex near-field for Fresnel propagation'
            f.create_dataset('wavelengths_nm', data=wavelengths_nm)
            f.create_dataset('theta_i_deg', data=theta_i_deg)
            f.create_dataset('phi_i_deg', data=phi_i_deg)
            f.create_dataset('pol_angles_deg', data=pol_angles)
            
            # Store fields grouped by condition
            for key, fields in nf_data.items():
                wl, th, ph, pol = key
                grp_name = f"wl{int(wl)}_th{int(th)}_ph{int(ph)}_pol{int(pol)}"
                grp = f.create_group(grp_name)
                for fname, fdata in fields.items():
                    grp.create_dataset(fname, data=fdata, compression='gzip')
        
        print(f"  Saved near-field complex data: {nf_path}")
    except ImportError:
        # Fallback to npz (less efficient but works)
        nf_path = os.path.join(output_dir, f'{label}_nearfield_complex.npz')
        save_dict = {
            'r_ref_m': r_ref_m,
            'wavelengths_nm': wavelengths_nm,
            'theta_i_deg': theta_i_deg,
            'phi_i_deg': phi_i_deg,
            'pol_angles_deg': pol_angles,
        }
        # Flatten field data with descriptive keys
        for key, fields in nf_data.items():
            wl, th, ph, pol = key
            prefix = f"wl{int(wl)}_th{int(th)}_ph{int(ph)}_pol{int(pol)}"
            for fname, fdata in fields.items():
                save_dict[f"{prefix}_{fname}"] = fdata
        
        np.savez_compressed(nf_path, **save_dict)
        print(f"  Saved near-field complex data (npz): {nf_path}")


def save_coherence_data(output_dir: str, label: str, fiber_radius_m: float, 
                        wavelengths_nm: np.ndarray, n_fiber: complex = 1.55):
    """Save coherence length and EM regime boundary data.
    
    This provides wavelength-dependent distances for regime selection:
    - Rayleigh region (full wave coupling needed)
    - Fresnel region (near-field propagation)  
    - Fraunhofer region (far-field BCSDF lookup)
    
    Args:
        output_dir: Directory to save results
        label: Label for this simulation set
        fiber_radius_m: Fiber radius in meters
        wavelengths_nm: Array of wavelengths in nm
        n_fiber: Fiber refractive index (for birefringence estimation)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    wavelengths_m = wavelengths_nm * 1e-9
    D = 2 * fiber_radius_m  # Diameter
    
    # Compute regime boundaries for each wavelength
    coherence_data = {
        'wavelengths_nm': wavelengths_nm,
        'fiber_radius_um': fiber_radius_m * 1e6,
        'fiber_diameter_um': D * 1e6,
    }
    
    # Rayleigh distance: where near-field effects dominate
    # r < D (within one diameter)
    rayleigh_distance_m = D
    coherence_data['rayleigh_distance_um'] = np.full_like(wavelengths_nm, rayleigh_distance_m * 1e6)
    
    # Fresnel distance: D²/λ (phase errors become significant)
    fresnel_distance_m = D**2 / wavelengths_m
    coherence_data['fresnel_distance_um'] = fresnel_distance_m * 1e6
    
    # Fraunhofer distance: 2D²/λ (far-field pattern established)
    fraunhofer_distance_m = 2 * D**2 / wavelengths_m
    coherence_data['fraunhofer_distance_um'] = fraunhofer_distance_m * 1e6
    
    # Temporal coherence length (from spectral width - estimate)
    # L_c = λ²/Δλ, using bandwidth of ~10nm as typical
    delta_lambda_nm = 10.0  # Typical spectral bandwidth
    coherence_length_m = (wavelengths_nm**2 / delta_lambda_nm) * 1e-9
    coherence_data['temporal_coherence_um'] = coherence_length_m * 1e6
    
    # Save
    coh_path = os.path.join(output_dir, f'{label}_coherence_data.npz')
    np.savez_compressed(coh_path, **coherence_data)
    print(f"  Saved coherence/regime data: {coh_path}")
    
    return coherence_data


def save_structure_factor_data(distribution, codec, wavelengths_nm: np.ndarray,
                               theta_i_deg: np.ndarray, output_dir: str, label: str):
    """Save structure factor S(q) data for multi-fiber interference.
    
    Args:
        distribution: Fiber distribution with positions
        codec: FastCodec for geometry
        wavelengths_nm: Wavelengths array
        theta_i_deg: Incident angles array
        output_dir: Output directory
        label: Label for files
    """
    os.makedirs(output_dir, exist_ok=True)
    
    n_fibers = len(distribution.fibers)
    positions = np.array([[f.x, f.y] for f in distribution.fibers], dtype=np.float32)
    radii = np.array([f.get_effective_radius(codec) for f in distribution.fibers], dtype=np.float32)
    
    # Compute structure factor for scattering angles
    phi_scat_deg = np.linspace(0, 360, 360, endpoint=False)
    
    # S(q) = |sum_j exp(i q·r_j)|² / N
    # q = k_scat - k_inc = (2π/λ)(n_scat - n_inc)
    
    S_texture = np.zeros((len(wavelengths_nm), len(theta_i_deg), len(phi_scat_deg)))
    
    for iwl, wl_nm in enumerate(wavelengths_nm):
        k = 2 * np.pi / (wl_nm * 1e-3)  # k in 1/μm
        
        for ith, theta_i in enumerate(theta_i_deg):
            theta_rad = np.radians(theta_i)
            
            for iph, phi_scat in enumerate(phi_scat_deg):
                phi_rad = np.radians(phi_scat)
                
                # Scattering wavevector (2D projection)
                qx = k * (np.cos(phi_rad) - 1.0) * np.sin(theta_rad)
                qy = k * np.sin(phi_rad) * np.sin(theta_rad)
                
                # Structure factor
                phases = qx * positions[:, 0] + qy * positions[:, 1]
                S = np.abs(np.sum(np.exp(1j * phases)))**2 / n_fibers
                S_texture[iwl, ith, iph] = S
    
    # Save
    sf_path = os.path.join(output_dir, f'{label}_structure_factor.npz')
    np.savez_compressed(
        sf_path,
        structure_factor=S_texture,
        wavelengths_nm=wavelengths_nm,
        theta_i_deg=theta_i_deg,
        phi_scat_deg=phi_scat_deg,
        fiber_positions_um=positions,
        fiber_radii_um=radii,
        n_fibers=n_fibers,
        layout_type=distribution.metadata.get('layout', 'unknown'),
        domain_radius_um=distribution.domain_radius_um
    )
    print(f"  Saved structure factor: {sf_path}")


def run_simulation_suite(export_dir: str = None,
                        skip_single: bool = False,
                        skip_multi: bool = False,
                        bundle_filter: set = None,
                        visualize: bool = True):
    """Run FDFD simulation suite on fiber distributions.
    
    Args:
        export_dir: Directory containing distribution files and config
        skip_single: Skip single fiber simulation
        skip_multi: Skip multi-fiber simulations
        bundle_filter: Set of bundle names to simulate (None = all)
        visualize: Generate visualization plots
    """
    # Setup GPU
    xp = setup_gpu()
    
    # Load configuration
    if export_dir:
        config_path = Path(export_dir) / SIM_CONFIG_FILENAME
        if config_path.exists():
            config = load_fdfd_config(str(config_path))
            apply_fdfd_config(config)
            print_config_summary(config)
    
    # Base directory is the export directory (e.g., yarn_distribution)
    # FDFD outputs go to fdfd_out/ subdirectory within each distribution folder
    FDFD_OUT_DIR = "fdfd_out"
    PLOTS_SCAT_DIR = "plots/scat"
    PLOTS_FIELD_DIR = "plots/fields"
    
    if export_dir:
        base_dir = Path(export_dir)
    else:
        # Fallback to timestamped results folder
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir = Path("results") / f"fdfd_{timestamp}"
        base_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nBase directory: {base_dir}")
    
    # Save config snapshot
    try:
        cfg_path = base_dir / "config_master.json"
        save_json_config(SIM, str(cfg_path))
        print(f"Saved config to: {cfg_path}")
    except Exception as e:
        print(f"Warning: Could not save config: {e}")
    
    # Copy source config if exists (skip if same file)
    if export_dir:
        src_config = Path(export_dir) / SIM_CONFIG_FILENAME
        dst_config = base_dir / SIM_CONFIG_FILENAME
        if src_config.exists() and src_config.resolve() != dst_config.resolve():
            shutil.copy(src_config, dst_config)
    
    # Load distributions
    print(f"\n--- Loading Distributions from {export_dir} ---")
    all_dists = load_all_distributions(export_dir)
    
    dist_single = all_dists['single']
    dist_multi = all_dists['multi']
    
    if dist_single is None:
        raise FileNotFoundError(f"No distribution_single.json found in {export_dir}")
    
    # Create codec
    n_coeffs = SIM.simulation.get('n_coeffs', 64)
    codec = FastCodec(n_coeffs=n_coeffs)
    
    # Get simulation parameters
    wavelengths_nm = np.array(SIM.incident.get('wavelengths_nm', [550]))
    wavelengths_m = wavelengths_nm * 1e-9
    theta_angles = np.radians(SIM.incident.get('theta_i', [90]))
    phi_angles = np.radians(SIM.incident.get('phi_i', [0]))
    pol_angles = SIM.incident.get('pol_angles_deg', [-45, 45])
    phase_angles = SIM.incident.get('phase_angles_deg', [0])
    
    print(f"\nSimulation sweep:")
    print(f"  Wavelengths: {len(wavelengths_nm)} ({wavelengths_nm[0]:.0f} - {wavelengths_nm[-1]:.0f} nm)")
    print(f"  Theta angles: {len(theta_angles)}")
    print(f"  Phi angles: {len(phi_angles)}")
    print(f"  Polarizations: {len(pol_angles)}")
    total_configs = len(wavelengths_nm) * len(theta_angles) * len(phi_angles) * len(pol_angles)
    print(f"  Total configs per distribution: {total_configs}")
    
    # ========================================================================
    # Single fiber simulation
    # ========================================================================
    if not skip_single:
        print(f"\n{'='*60}")
        print(f"SINGLE FIBER SIMULATION")
        print(f"{'='*60}")
        
        # Distribution folder and FDFD output subdirectory
        single_dist_dir = base_dir / "single"
        single_dist_dir.mkdir(exist_ok=True)
        single_dir = single_dist_dir / FDFD_OUT_DIR
        single_dir.mkdir(exist_ok=True)
        
        # Create organized plot subdirectories
        plots_scat_dir = single_dir / PLOTS_SCAT_DIR
        plots_field_dir = single_dir / PLOTS_FIELD_DIR
        plots_scat_dir.mkdir(parents=True, exist_ok=True)
        plots_field_dir.mkdir(parents=True, exist_ok=True)
        
        SIM.simulation.paths.save_dir = str(single_dir)
        
        # Get fiber parameters
        fiber = dist_single.fibers[0]
        effective_radius = fiber.get_effective_radius(codec) * 1e-6
        SIM.simulation.radius = effective_radius
        
        all_permutations = list(itertools.product(
            zip(wavelengths_m, wavelengths_nm), phase_angles, pol_angles, phi_angles, theta_angles
        ))
        
        all_results = []
        
        # Process by wavelength groups (re-init grid per wavelength)
        with tqdm(total=len(all_permutations), desc="Single fiber", position=0, leave=True) as pbar:
            for wl_params, group in itertools.groupby(all_permutations, key=lambda p: p[0]):
                wl, wl_nm = wl_params
                
                # Get derived config for this wavelength
                cfg_key = f"wl_{int(round(wl_nm))}nm"
                if cfg_key not in SIM.simulation_configs:
                    print(f"Warning: No config for {cfg_key}, using default")
                    # Use first available config
                    cfg_key = list(SIM.simulation_configs.keys())[0]
                
                derived_config = SIM.simulation_configs[cfg_key]
                
                # Initialize grid and device
                init_grid_and_globals(derived_config)
                
                # Compute IOR at this wavelength
                if SIM.simulation.get('use_cauchy', False):
                    n_real = compute_ior_from_cauchy(wl_nm, SIM.simulation['cauchy_A'], SIM.simulation['cauchy_B'])
                else:
                    n_real = SIM.simulation.n_real
                n_imag = SIM.simulation.get('n_imag', 0.0)
                n_fiber = complex(n_real, n_imag)
                n_bg = SIM.simulation.n_bg
                
                init_device_from_distribution(wl, dist_single, codec, n_fiber, n_bg)
                init_far_field_calculator()
                
                eta0 = SIM.physical_constants["eta0"]
                mu0 = SIM.physical_constants["mu0"]
                
                for _, phase, pol, phi_i, theta_i in group:
                    perm_str = f"wl={wl*1e9:.1f}_thetai={np.degrees(theta_i):.1f}_phii={np.degrees(phi_i):.1f}_pol={pol:.1f}"
                    pbar.set_description(perm_str)
                    
                    try:
                        args = (phi_i, theta_i, wl, pol, phase, 
                               2*np.pi * SIM.physical_constants["c0"] / wl, eta0, mu0)
                        result = run_single_fdfd_simulation(args)
                        
                        if result:
                            all_results.append(result)
                            
                            # Save individual result
                            pd_dir = single_dir / perm_str
                            pd_dir.mkdir(exist_ok=True)
                            
                            # Save compressed result
                            save_r = {k: result[k] for k in result if not k.startswith(('Ex_', 'Ey_', 'Ez_', 'Hx_', 'Hy_', 'Hz_'))}
                            np.savez_compressed(pd_dir / "result.npz", **save_r)
                            
                            # Optionally visualize - save to plots/fields/ subdirectory
                            if visualize and np.degrees(phi_i) == 0 and np.degrees(theta_i) == 90:
                                try:
                                    sph_norm = (np.array(result['theta_vals']), np.array(result['phi_vals']), result.get('I_sph_norm'))
                                    cyl_norm = (np.array(result['z_cyl_vals']), np.array(result['phi_cyl_vals']), result.get('I_cyl_norm'))
                                    viz_options = {'plot_spherical': True, 'plot_cylindrical': True, 
                                                  'plot_total_fields_slices': True, 'plot_incident_fields': False}
                                    opts = {'viz_options': viz_options, 'save_options': {'format': 'png', 'dpi': 150}}
                                    # Save field visualizations to plots/fields/{perm_str}/
                                    viz_dir = plots_field_dir / perm_str
                                    viz_dir.mkdir(exist_ok=True)
                                    visualize_all(
                                        Ex_total=result['Ex_tot'], Ey_total=result['Ey_tot'], Ez_total=result['Ez_tot'],
                                        Ex_sc=result['Ex_sc'], Ey_sc=result['Ey_sc'], Ez_sc=result['Ez_sc'],
                                        Hx_total=result['Hx_tot'], Hy_total=result['Hy_tot'], Hz_total=result['Hz_tot'],
                                        Hx_sc=result['Hx_sc'], Hy_sc=result['Hy_sc'], Hz_sc=result['Hz_sc'],
                                        Ex_inc=result['Ex_inc'], Ey_inc=result['Ey_inc'], Ez_inc=result['Ez_inc'],
                                        Hx_inc=result['Hx_inc'], Hy_inc=result['Hy_inc'], Hz_inc=result['Hz_inc'],
                                        GLOBAL_XVALS=GSTATE.xvals, GLOBAL_YVALS=GSTATE.yvals, GLOBAL_ZVALS=GSTATE.zvals,
                                        GLOBAL_NPML=GSTATE.npml, GLOBAL_BC=GSTATE.bc,
                                        sim=SIM, meas=SIM.measurement, opts=opts,
                                        results_dir=str(viz_dir), theta_i_rad=theta_i, phi_i_rad=phi_i,
                                        permutation_str=perm_str, contour_data=GSTATE.contours,
                                        eps_data_for_contour_background=GSTATE.mask_3d,
                                        spherical_data=sph_norm, cylindrical_data=cyl_norm, caps_data=None
                                    )
                                except Exception as ve:
                                    print(f"Warning: Visualization failed: {ve}")
                        
                    except Exception as e:
                        logging.exception(f"Error in simulation {perm_str}: {e}")
                    finally:
                        aggressive_gpu_cleanup()
                        pbar.update(1)
        
        # Save aggregated results
        if all_results:
            save_fdfd_results(all_results, str(single_dir), "single")
            
            # Save near-field complex data for Fresnel propagation
            r_ref = SIM.measurement.get('near_field_radius', effective_radius * 1.25)
            save_nearfield_complex_data(all_results, str(single_dir), "single", r_ref)
            
            # Save coherence/regime boundary data
            save_coherence_data(str(single_dir), "single", effective_radius, 
                               wavelengths_nm, n_fiber)
            
            # Save structure factor (trivial for single fiber, but consistent)
            save_structure_factor_data(dist_single, codec, wavelengths_nm,
                                      np.degrees(theta_angles), str(single_dir), "single")
    
    # ========================================================================
    # Multi-fiber bundle simulations (optional, not default for FDFD)
    # ========================================================================
    if dist_multi and not skip_multi:
        bundles_to_run = dist_multi
        if bundle_filter:
            bundles_to_run = {k: v for k, v in dist_multi.items() if k in bundle_filter}
        
        print(f"\n{'='*60}")
        print(f"MULTI-FIBER BUNDLE SIMULATIONS ({len(bundles_to_run)} bundles)")
        print(f"{'='*60}")
        print(f"Note: Multi-fiber FDFD is computationally expensive.")
        print(f"Consider using BEM for multi-fiber simulations.")
        
        for bundle_name, bundle_dist in bundles_to_run.items():
            print(f"\nBundle: {bundle_name} ({len(bundle_dist.fibers)} fibers)")
            
            # Distribution folder and FDFD output subdirectory
            bundle_dist_dir = base_dir / "multi" / bundle_name
            bundle_dist_dir.mkdir(parents=True, exist_ok=True)
            bundle_dir = bundle_dist_dir / FDFD_OUT_DIR
            bundle_dir.mkdir(exist_ok=True)
            
            # Create organized plot subdirectories
            bundle_plots_scat = bundle_dir / PLOTS_SCAT_DIR
            bundle_plots_field = bundle_dir / PLOTS_FIELD_DIR
            bundle_plots_scat.mkdir(parents=True, exist_ok=True)
            bundle_plots_field.mkdir(parents=True, exist_ok=True)
            
            # For multi-fiber, run limited parameter sweep
            # Use single wavelength and limited angles
            limited_wls = wavelengths_nm[:3] if len(wavelengths_nm) > 3 else wavelengths_nm
            limited_thetas = theta_angles[:3] if len(theta_angles) > 3 else theta_angles
            
            print(f"  Using reduced sweep: {len(limited_wls)} wavelengths, {len(limited_thetas)} angles")
            
            # TODO: Implement multi-fiber FDFD with proper domain sizing
            print(f"  ⚠ Multi-fiber FDFD not fully implemented yet")
    
    print(f"\n{'='*60}")
    print(f"SIMULATION SUITE COMPLETE")
    print(f"{'='*60}")
    print(f"Output directory: {base_dir}")


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="FDFD BCSDF Generator - Volumetric Fiber Scattering Simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single fiber (default)
  python FDFD_BCSDF.py --export-dir ..\\sim_io\\shape_distributions\\yarn_distribution
  
  # Explicit single fiber
  python FDFD_BCSDF.py -e ..\\sim_io\\shape_distributions\\yarn_distribution --dist single
  
  # Single + multi (expensive!)
  python FDFD_BCSDF.py -e ..\\sim_io\\shape_distributions\\yarn_distribution --dist single multi

Output structure:
  sim_io/shape_distributions/yarn_distribution/single/fdfd_out/
    ├── single_fluxes.csv
    ├── single_ff_spherical.csv
    ├── single_nearfield_complex.h5
    └── plots/
        ├── scat/
        └── fields/
"""
    )
    
    parser.add_argument(
        "--export-dir", "-e", type=str, default=None,
        help="Path to exported directory containing sim_config.json and distribution files"
    )
    
    parser.add_argument(
        "--dist", "--distributions", nargs='+', type=str, default=None,
        help="Distributions to simulate: single, multi (default: single)"
    )
    
    parser.add_argument(
        "--bundle", "-b", nargs='+', type=str, default=None,
        help="Specific multi-fiber bundle(s) to simulate"
    )
    
    parser.add_argument(
        "--no-viz", action="store_true",
        help="Disable visualization plots"
    )
    
    return parser.parse_args()


if __name__ == "__main__":
    # Change to script's directory so imports work correctly
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    args = parse_arguments()
    
    # Determine export directory
    export_dir = args.export_dir
    
    if not export_dir:
        DEFAULT_PATH = r"C:\Users\Joel\Dropbox\Code\Wave Based Multi Scale Materials\sim_io\shape_distributions\yarn_distribution"
        if os.path.exists(DEFAULT_PATH):
            print(f"No export directory specified. Using default: {DEFAULT_PATH}")
            export_dir = DEFAULT_PATH
        else:
            print(f"Error: No export directory specified and default not found")
            sys.exit(1)
    
    # Determine which distributions to simulate
    if args.dist:
        distributions = set(args.dist)
    else:
        # Default: single fiber only (FDFD is expensive for multi-fiber)
        distributions = {'single'}
    
    skip_single = 'single' not in distributions
    skip_multi = 'multi' not in distributions
    
    bundle_filter = set(args.bundle) if args.bundle else None
    visualize = not args.no_viz
    
    print(f"Simulating distributions: {', '.join(sorted(distributions))}")
    
    run_simulation_suite(
        export_dir=export_dir,
        skip_single=skip_single,
        skip_multi=skip_multi,
        bundle_filter=bundle_filter,
        visualize=visualize
    )
