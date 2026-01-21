#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
3D FDFD solver for arbitrary dielectric cylinders with Gaussian beam excitation.
"""
# ─── cell 1: GLOBAL LOGGING SETUP ────────────────────────────────────────────
import os, sys, traceback, logging, time, csv
import numpy as np
import scipy.sparse as sp
import cupy as cp
import cupyx.scipy.sparse as cpsp
import cupyx.scipy.sparse.linalg as cpx_linalg
from tqdm import tqdm
import pandas as pd
import itertools
import importlib
import atexit
import signal
import sim_globals
importlib.reload(sim_globals)
from sim_globals import SIM
from utils.domain import PML, AnalyticShape, Device
from utils.yeeder import yeeder3d
from utils.fdfd_utils import curl_E_to_H
from utils.source import apply_stencil_mask, build_gaussian_beam, build_tem_wave, build_plane_wave, make_stencil_mask, optimal_stencil_mask, build_general_taper_mask, build_box_taper_mask
from utils.n2f import FarFieldCalculator
from utils.preconditioners import PreconditionerFactory
from utils.plotter2 import Plot2D, plot_incident_triad, visualize_all
from utils.io_utils import mkdir_if_needed, save_json_config
from utils.fdfd_utils import check_gpu_memory, aggressive_gpu_cleanup, cleanup_handler, signal_handler
atexit.register(cleanup_handler)
signal.signal(signal.SIGTERM, signal_handler)
signal.signal(signal.SIGINT, signal_handler)
# =============================================================================
#                                 GLOBALS
# =============================================================================
class GlobalState:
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
GSTATE = GlobalState()
def setup_gpu():
    """Initialize GPU if available, otherwise use CPU."""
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
    print(f"INITIALISING FOR WL = {derived_config.wl_nm:.1f} nm: Circle-Cyl (radius = {r_obj:.3e} m)")
    print(f" NPML = {GSTATE.npml}, BC = {GSTATE.bc}")
    print(f" Grid = {GSTATE.ngrid}, Δx = {GSTATE.dx:.3e} m (≈ {derived_config.ppw:.1f} pts/λ)")
    print(f" Domain side = {GSTATE.domain:.3e} m ({sim.n_radii_side} × {r_obj:.3e})")
    print("=" * 60 + "\n")
def init_device(wavelength_m):
    """Initialize the Device object for a specific wavelength."""
    sim = SIM.simulation
    shapec = SIM.shape
    sub_n = 11
    demo_params = shapec["shape_params"]
    shape_obj = AnalyticShape(
        shape_fn=shapec["shape_fn"],
        shape_params=demo_params,
        radius_phys=sim["radius"],
        sub_n=sub_n
    )
    pml_opts = SIM.simulation.pml.to_dict()
    GSTATE.device = Device(
        Nx=GSTATE.nx, Ny=GSTATE.ny, Nz=GSTATE.nz,
        dx=GSTATE.dx, dy=GSTATE.dy, dz=GSTATE.dz,
        NPML=GSTATE.npml, PBC=GSTATE.bc,
        n_bg=float(sim["n_bg"]),
        n_obj_real=float(sim["n_real"]),
        n_obj_imag=float(sim["n_imag"]),
        shape_obj=shape_obj,
        wavelength=wavelength_m,
        sub_n=sub_n,
        pml_opts=pml_opts,
        eta0=SIM.physical_constants["eta0"],
        visualize=True,
        title_prefix=f"Circle-Cyl_{sim['radius']:.1e}m",
        save_dir=sim["paths"]["save_dir"]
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
def run_single_simulation(args):
    """
    Run a single simulation with given parameters.
    Returns a dictionary with results, including residual and compute time.
    """
    start_time = time.perf_counter()
    phi_i_rad, theta_i_rad, wl, pol_deg, phase_deg, omega, eta0, mu0 = args
    # 1) Incident wavevector & TF/SF normal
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
    # 2) Build full-grid TF wave with explicit PML, padding, and fade
    radius = SIM.simulation.get("radius", 1.0e-6)
    beam_center = SIM.simulation.get("beam_center", (0.0, 0.0, 0.0))
    pad_thickness = 1.0 * wl # Padding between PML and source zero
    fade_thickness = 2.0 * wl # Cosine-squared taper length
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
    # 4) Assemble + GMRES → Esc
    CE, CH = GSTATE.device.build_STRETCHED_CURL_MATRICES(kinc)
    A = CH @ CE - k0**2 * GSTATE.eps_big
    A_bg = CH @ CE - k0**2 * GSTATE.eps_bg_big
    rhs = -(A - A_bg) @ Einc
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
    if last_res is not None:
        print(f"GMRES finished after {iteration_counter} iterations with residual: {last_res:.2e}")
    else:
        print("GMRES did not report a residual.")
    # 5) Calculate all remaining field components (unscaled)
    E_sc = x_sc_gpu.get()
    del x_sc_gpu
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
    # 6) Calculate flux using unscaled H-fields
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
    # 7) Scale H-fields for visualization and outputs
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
    # 8) Load into far-field calculator
    GSTATE.ffc.load_fields(E_sc=(Ex_sc,Ey_sc,Ez_sc), H_sc=(Hx_sc,Hy_sc,Hz_sc), xvals=GSTATE.xvals,yvals=GSTATE.yvals,zvals=GSTATE.zvals,k0=k0)
    # Compute far fields (unnormalized only for now, with debugging)
    sph_theta, sph_phi, I_sph_norm = GSTATE.ffc.compute_stratton_chu_sphere(np.asarray(SIM.measurement.theta_r), np.asarray(SIM.measurement.phi_r), normalize=True)
    sph_theta, sph_phi, I_sph_unnorm = GSTATE.ffc.compute_stratton_chu_sphere(np.asarray(SIM.measurement.theta_r), np.asarray(SIM.measurement.phi_r), normalize=False)
    cyl_z, cyl_phi, I_cyl_norm = GSTATE.ffc.compute_stratton_chu_cylinder(np.asarray(SIM.measurement.z_cyl), np.asarray(SIM.measurement.phi_cyl), normalize=True)
    cyl_z, cyl_phi, I_cyl_unnorm = GSTATE.ffc.compute_stratton_chu_cylinder(np.asarray(SIM.measurement.z_cyl), np.asarray(SIM.measurement.phi_cyl), normalize=False)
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
    
def save_results(all_res, SIM_DIR):
    df_tf = pd.DataFrame([
        {'wl_nm': res['wl'] * 1e9, 'theta_i_deg': np.degrees(res['theta_i']), 'phi_i_deg': np.degrees(res['phi_i']),
         'R_flux': res['reflectance_flux'], 'T_flux': res['transmittance_flux'], 'P_incident': res['P_incident'],
         'R_norm': res['R_norm'], 'T_norm': res['T_norm'], 'A_norm': res['A_norm']}
        for res in all_res
    ])
    df_tf.to_csv(os.path.join(SIM_DIR, 'tf_fluxes.csv'), index=False)
    # Spherical data
    df_sph = pd.DataFrame([
        {'theta_i_deg': np.degrees(res['theta_i']), 'phi_i_deg': np.degrees(res['phi_i']), 'wl_nm': res['wl'] * 1e9,
         'theta_r': np.degrees(th), 'phi_r': np.degrees(ph), 'intensity_norm': intensity_norm, 'intensity_unnorm': intensity_unnorm}
        for res in all_res for th, row_norm, row_unnorm in zip(res['theta_vals'], res['I_sph_norm'], res['I_sph_unnorm']) for ph, intensity_norm, intensity_unnorm in zip(res['phi_vals'], row_norm, row_unnorm)
    ])
    df_sph.to_csv(os.path.join(SIM_DIR, 'ff_sph.csv'), index=False)
    # Cylindrical data
    df_cyl = pd.DataFrame([
        {'theta_i_deg': np.degrees(res['theta_i']), 'phi_i_deg': np.degrees(res['phi_i']), 'wl_nm': res['wl'] * 1e9,
         'z_r': z, 'phi_r': np.degrees(ph), 'rho_r': SIM.measurement.far_field_radius, 'intensity_norm': intensity_norm, 'intensity_unnorm': intensity_unnorm}
        for res in all_res for z, row_norm, row_unnorm in zip(res['z_cyl_vals'], res['I_cyl_norm'], res['I_cyl_unnorm']) for ph, intensity_norm, intensity_unnorm in zip(res['phi_cyl_vals'], row_norm, row_unnorm)
    ])
    df_cyl.to_csv(os.path.join(SIM_DIR, 'ff_cyl.csv'), index=False)
    # Polarization-averaged spherical data
    df_avg_sph = df_sph.groupby(['wl_nm', 'theta_i_deg', 'phi_i_deg', 'theta_r', 'phi_r'])[['intensity_norm', 'intensity_unnorm']].mean().reset_index()
    df_avg_sph.rename(columns={'intensity_norm': 'intensity_norm_av', 'intensity_unnorm': 'intensity_unnorm_av'}, inplace=True)
    df_avg_sph.to_csv(os.path.join(SIM_DIR, 'ff_sph_av.csv'), index=False, header=['wl_nm', 'theta_i_deg', 'phi_i_deg', 'theta_r', 'phi_r', 'intensity_norm_av', 'intensity_unnorm_av'])
    # Polarization-averaged cylindrical data
    df_avg_cyl = df_cyl.groupby(['theta_i_deg', 'phi_i_deg', 'wl_nm', 'z_r', 'phi_r', 'rho_r'])[['intensity_norm', 'intensity_unnorm']].mean().reset_index()
    df_avg_cyl.rename(columns={'intensity_norm': 'intensity_norm_av', 'intensity_unnorm': 'intensity_unnorm_av'}, inplace=True)
    df_avg_cyl.to_csv(os.path.join(SIM_DIR, 'ff_cyl_av.csv'), index=False, header=['theta_i_deg', 'phi_i_deg', 'wl_nm', 'z_r', 'phi_r', 'rho_r', 'intensity_norm_av', 'intensity_unnorm_av'])
    return df_avg_sph, df_avg_cyl
    
def main():
    sim = SIM.simulation
    shape = SIM.shape
    BASE_RESULTS_DIR = 'results'
    os.makedirs(BASE_RESULTS_DIR, exist_ok=True)
    print(f"[save] base results dir:   {os.path.abspath(BASE_RESULTS_DIR)}")
    sim_name = f"{shape.shape_type}_r={sim.radius:.2e}_nr={sim.n_real:.3f}_ni={sim.n_imag:.3f}"
    SIM_DIR = os.path.join(BASE_RESULTS_DIR, sim_name)
    os.makedirs(SIM_DIR, exist_ok=True)
    SIM.simulation.paths.save_dir = SIM_DIR
    print(f"[save] simulation dir:     {os.path.abspath(SIM_DIR)}")
    try:
        cfg_path = os.path.join(SIM_DIR, "config_master.txt")
        save_json_config(SIM, cfg_path)
        print(f"[save] master config:      {os.path.abspath(cfg_path)}")
    except Exception as e:
        logging.exception("Error saving master config")
    log_filepath = os.path.join(SIM_DIR, "simulation_log.csv")
    log_header = ["permutation_string", "residual", "compute_time_s", "grid_size", "resolution_m", "status"]
    completed_perms = set()
    if os.path.exists(log_filepath):
        with open(log_filepath, 'r', newline='') as f_log:
            reader = csv.reader(f_log)
            next(reader, None)  # Skip header if present
            for row in reader:
                if row and row[-1] == 'success':
                    completed_perms.add(row[0])
    phases = SIM.incident.phase_angles_deg
    thetas = np.radians(SIM.incident.theta_i)
    phis = np.radians(SIM.incident.phi_i)
    pols = SIM.incident.pol_angles_deg
    wls_nm = np.array(SIM.incident.wavelengths_nm)
    wls_m = wls_nm * 1e-9
    all_permutations = list(itertools.product(zip(wls_m, wls_nm), phases, pols, phis, thetas))
    total_perms = len(all_permutations)
    print(f"Running {total_perms} total permutations...")
    all_res = []
    with tqdm(total=total_perms, desc="Waiting...", position=0, leave=True) as pbar, \
         open(log_filepath, 'a', newline='') as log_file:
        writer = csv.writer(log_file)
        if os.stat(log_filepath).st_size == 0:
            writer.writerow(log_header)
        for wl_params, group in itertools.groupby(all_permutations, key=lambda p: p[0]):
            wl, wl_nm = wl_params
            cfg_key = f"wl_{int(round(wl_nm))}nm"
            derived_config = SIM.simulation_configs[cfg_key]
            init_grid_and_globals(derived_config)
            init_device(wl)
            init_far_field_calculator()
            eta0 = SIM.physical_constants["eta0"]
            mu0 = SIM.physical_constants["mu0"]
            for _, phase, pol, phi_i, theta_i in group:
                perm_str = f"wl={wl*1e9:.1f}_thetai={np.degrees(theta_i):.1f}_phii={np.degrees(phi_i):.1f}_pol={pol:.1f}_phase={phase:.1f}"
                pbar.set_description(perm_str)
                if perm_str in completed_perms:
                    pbar.update(1)
                    continue
                try:
                    args = (phi_i, theta_i, wl, pol, phase, 2*np.pi * SIM.physical_constants["c0"] / wl, eta0, mu0)
                    r = run_single_simulation(args)
                    if r is None:
                        raise ValueError("Simulation returned None")
                    pd_dir = os.path.join(SIM_DIR, perm_str)
                    os.makedirs(pd_dir, exist_ok=True)
                    result_file = os.path.join(pd_dir, "result.npz")
                    phi_deg_check = int(round(np.degrees(phi_i)))
                    theta_deg_check = int(round(np.degrees(theta_i)))
                    wl_nm_check = int(round(wl_nm))
                    should_visualize = True
                    save_r = r.copy()
                    if not should_visualize:
                        keys_to_prune = ['Ex_sc', 'Ey_sc', 'Ez_sc', 'Ex_tot', 'Ey_tot', 'Ez_tot', 'Hx_sc', 'Hy_sc', 'Hz_sc', 'Hx_tot', 'Hy_tot', 'Hz_tot', 'Ex_inc', 'Ey_inc', 'Ez_inc', 'Hx_inc', 'Hy_inc', 'Hz_inc']
                        for key in keys_to_prune:
                            save_r.pop(key, None)
                    np.savez_compressed(result_file, **save_r)
                    summary_r = {k: r[k] for k in ('wl', 'theta_i', 'phi_i', 'pol_angle', 'phase_angle', 'theta_vals', 'phi_vals', 'z_cyl_vals', 'phi_cyl_vals', 'I_sph_norm', 'I_sph_unnorm', 'I_cyl_norm', 'I_cyl_unnorm', 'reflectance_flux', 'transmittance_flux', 'P_incident', 'R_norm', 'T_norm', 'A_norm', 'residual', 'compute_time') if k in r}
                    all_res.append(summary_r)
                    residual_val = r.get('residual', 'N/A')
                    residual_str = f"{residual_val:.4e}" if isinstance(residual_val, (int, float)) else residual_val
                    compute_time_val = r.get('compute_time', 'N/A')
                    compute_time_str = f"{compute_time_val:.2f}" if isinstance(compute_time_val, (int, float)) else compute_time_val
                    log_row = [perm_str, residual_str, compute_time_str, str(GSTATE.ngrid), f"{GSTATE.dx:.4e}", "success"]
                    writer.writerow(log_row)
                    log_file.flush()
                    if should_visualize:
                            tqdm.write(f"Visualizing: {perm_str}")
                            sph_norm = (np.array(r['theta_vals']), np.array(r['phi_vals']), r.get('I_sph_norm'))
                            cyl_norm = (np.array(r['z_cyl_vals']), np.array(r['phi_cyl_vals']), r.get('I_cyl_norm'))
                            # Ensure incident fields are plotted if visualization is enabled
                            viz_options = SIM.simulation.options.viz_options.to_dict()
                            viz_options['plot_incident_fields'] = True  # Force incident field plotting
                            opts = {'viz_options': viz_options, 'save_options': SIM.simulation.options.save_options.to_dict()}
                            visualize_all(
                                Ex_total=r['Ex_tot'], Ey_total=r['Ey_tot'], Ez_total=r['Ez_tot'],
                                Ex_sc=r['Ex_sc'], Ey_sc=r['Ey_sc'], Ez_sc=r['Ez_sc'],
                                Hx_total=r['Hx_tot'], Hy_total=r['Hy_tot'], Hz_total=r['Hz_tot'],
                                Hx_sc=r['Hx_sc'], Hy_sc=r['Hy_sc'], Hz_sc=r['Hz_sc'],
                                Ex_inc=r['Ex_inc'], Ey_inc=r['Ey_inc'], Ez_inc=r['Ez_inc'],
                                Hx_inc=r['Hx_inc'], Hy_inc=r['Hy_inc'], Hz_inc=r['Hz_inc'],
                                GLOBAL_XVALS=GSTATE.xvals, GLOBAL_YVALS=GSTATE.yvals, GLOBAL_ZVALS=GSTATE.zvals,
                                GLOBAL_NPML=GSTATE.npml, GLOBAL_BC=GSTATE.bc,
                                sim=SIM, meas=SIM.measurement,
                                opts=opts,
                                results_dir=pd_dir,
                                theta_i_rad=theta_i, phi_i_rad=phi_i,
                                permutation_str=perm_str,
                                contour_data=GSTATE.contours,
                                eps_data_for_contour_background=GSTATE.mask_3d,
                                spherical_data=sph_norm, cylindrical_data=cyl_norm, caps_data=None
                            )
                    del r, save_r, summary_r
                except Exception as e:
                    logging.exception(f"Error in permutation {perm_str}")
                    res_val = f"{GSTATE.dx:.4e}" if hasattr(GSTATE, 'dx') else "N/A"
                    log_row = [perm_str, "N/A", "-1", str(GSTATE.ngrid) if hasattr(GSTATE, 'ngrid') else "N/A", res_val, "failed"]
                    writer.writerow(log_row)
                    log_file.flush()
                finally:
                    aggressive_gpu_cleanup()
                    pbar.update(1)
    print(f"\nDone. Log file saved at {os.path.abspath(log_filepath)}")
    print(f"Individual results saved under {os.path.abspath(SIM_DIR)}")
    if all_res:
        print("Aggregating and saving master result tables...")
        df_avg_sph, df_avg_cyl = save_results(all_res, SIM_DIR)
        if not df_avg_sph.empty:
            print("Generating averaged spherical plots...")
            for (wl_nm, ti, pi), sub in df_avg_sph.groupby(['wl_nm', 'theta_i_deg', 'phi_i_deg']):
                th_vals = np.sort(sub['theta_r'].unique())
                ph_vals = np.sort(sub['phi_r'].unique())
                pivot_norm = sub.pivot(index='theta_r', columns='phi_r', values='intensity_norm_av').reindex(index=th_vals, columns=ph_vals)
                I_sph_norm = pivot_norm.values
                pivot_unnorm = sub.pivot(index='theta_r', columns='phi_r', values='intensity_unnorm_av').reindex(index=th_vals, columns=ph_vals)
                I_sph_unnorm = pivot_unnorm.values
                ph_plot = np.hstack([ph_vals, ph_vals[0] + 360])
                I_full_norm = np.concatenate([I_sph_norm, I_sph_norm[:, :1]], axis=1)
                I_full_unnorm = np.concatenate([I_sph_unnorm, I_sph_unnorm[:, :1]], axis=1)
                opts = {'viz_options': {'plot_spherical': True, 'plot_cylindrical': False, 'plot_total_fields_slices': False, 'plot_incident_fields': True},
                        'save_options': SIM.simulation.options.save_options.to_dict()}
                visualize_all(
                    Ex_total=None, Ey_total=None, Ez_total=None, Ex_sc=None, Ey_sc=None, Ez_sc=None, Hx_sc=None, Hy_sc=None, Hz_sc=None,
                    Ex_inc=None, Ey_inc=None, Ez_inc=None, Hx_total=None, Hy_total=None, Hz_total=None, Hx_inc=None, Hy_inc=None, Hz_inc=None,
                    GLOBAL_XVALS=GSTATE.xvals, GLOBAL_YVALS=GSTATE.yvals, GLOBAL_ZVALS=GSTATE.zvals, GLOBAL_NPML=GSTATE.npml,
                    sim=SIM, meas=SIM.measurement, opts=opts, results_dir=SIM_DIR, theta_i_rad=np.radians(ti), phi_i_rad=np.radians(pi),
                    permutation_str=f"avg_sph_wl={wl_nm:.1f}nm_ti={ti:.1f}_pi={pi:.1f}", GLOBAL_BC=GSTATE.bc, contour_data=None,
                    eps_data_for_contour_background=None, spherical_data=(np.deg2rad(th_vals), np.deg2rad(ph_plot), I_full_norm),
                    cylindrical_data=None, caps_data=None
                )
                # Uncomment below to visualize unnormalized if needed
                # visualize_all(
                #     Ex_total=None, Ey_total=None, Ez_total=None, Ex_sc=None, Ey_sc=None, Ez_sc=None, Hx_sc=None, Hy_sc=None, Hz_sc=None,
                #     Ex_inc=None, Ey_inc=None, Ez_inc=None, Hx_total=None, Hy_total=None, Hz_total=None, Hx_inc=None, Hy_inc=None, Hz_inc=None,
                #     GLOBAL_XVALS=GSTATE.xvals, GLOBAL_YVALS=GSTATE.yvals, GLOBAL_ZVALS=GSTATE.zvals, GLOBAL_NPML=GSTATE.npml,
                #     sim=SIM, meas=SIM.measurement, opts=opts, results_dir=SIM_DIR, theta_i_rad=np.radians(ti), phi_i_rad=np.radians(pi),
                #     permutation_str=f"avg_sph_wl={wl_nm:.1f}nm_ti={ti:.1f}_pi={pi:.1f}_unnorm", GLOBAL_BC=GSTATE.bc, contour_data=None,
                #     eps_data_for_contour_background=None, spherical_data=(np.deg2rad(th_vals), np.deg2rad(ph_plot), I_full_unnorm),
                #     cylindrical_data=None, caps_data=None
                # )
        if not df_avg_cyl.empty:
            print("Generating averaged cylindrical plots...")
            for (wl_nm, ti, pi), sub in df_avg_cyl.groupby(['wl_nm', 'theta_i_deg', 'phi_i_deg']):
                z_vals = np.sort(sub['z_r'].unique())
                ph_vals = np.sort(sub['phi_r'].unique())
                pivot_norm = sub.pivot(index='z_r', columns='phi_r', values='intensity_norm_av').reindex(index=z_vals, columns=ph_vals)
                I_cyl_norm = pivot_norm.values
                pivot_unnorm = sub.pivot(index='z_r', columns='phi_r', values='intensity_unnorm_av').reindex(index=z_vals, columns=ph_vals)
                I_cyl_unnorm = pivot_unnorm.values
                ph_plot = np.hstack([ph_vals, ph_vals[0] + 360])
                I_full_norm = np.concatenate([I_cyl_norm, I_cyl_norm[:, :1]], axis=1)
                I_full_unnorm = np.concatenate([I_cyl_unnorm, I_cyl_unnorm[:, :1]], axis=1)
                opts = {'viz_options': {'plot_spherical': False, 'plot_cylindrical': True, 'plot_total_fields_slices': False, 'plot_incident_fields': False},
                        'save_options': SIM.simulation.options.save_options.to_dict()}
                visualize_all(
                    Ex_total=None, Ey_total=None, Ez_total=None, Ex_sc=None, Ey_sc=None, Ez_sc=None, Hx_sc=None, Hy_sc=None, Hz_sc=None,
                    Ex_inc=None, Ey_inc=None, Ez_inc=None, Hx_total=None, Hy_total=None, Hz_total=None, Hx_inc=None, Hy_inc=None, Hz_inc=None,
                    GLOBAL_XVALS=GSTATE.xvals, GLOBAL_YVALS=GSTATE.yvals, GLOBAL_ZVALS=GSTATE.zvals, GLOBAL_NPML=GSTATE.npml,
                    sim=SIM, meas=SIM.measurement, opts=opts, results_dir=SIM_DIR, theta_i_rad=np.radians(ti), phi_i_rad=np.radians(pi),
                    permutation_str=f"avg_cyl_wl={wl_nm:.1f}nm_ti={ti:.1f}_pi={pi:.1f}", GLOBAL_BC=GSTATE.bc, contour_data=None,
                    eps_data_for_contour_background=None, spherical_data=None,
                    cylindrical_data=(z_vals, np.deg2rad(ph_plot), I_full_norm), caps_data=None
                )
                # Uncomment below to visualize unnormalized if needed
                # visualize_all(
                #     Ex_total=None, Ey_total=None, Ez_total=None, Ex_sc=None, Ey_sc=None, Ez_sc=None, Hx_sc=None, Hy_sc=None, Hz_sc=None,
                #     Ex_inc=None, Ey_inc=None, Ez_inc=None, Hx_total=None, Hy_total=None, Hz_total=None, Hx_inc=None, Hy_inc=None, Hz_inc=None,
                #     GLOBAL_XVALS=GSTATE.xvals, GLOBAL_YVALS=GSTATE.yvals, GLOBAL_ZVALS=GSTATE.zvals, GLOBAL_NPML=GSTATE.npml,
                #     sim=SIM, meas=SIM.measurement, opts=opts, results_dir=SIM_DIR, theta_i_rad=np.radians(ti), phi_i_rad=np.radians(pi),
                #     permutation_str=f"avg_cyl_wl={wl_nm:.1f}nm_ti={ti:.1f}_pi={pi:.1f}_unnorm", GLOBAL_BC=GSTATE.bc, contour_data=None,
                #     eps_data_for_contour_background=None, spherical_data=None,
                #     cylindrical_data=(z_vals, np.deg2rad(ph_plot), I_full_unnorm), caps_data=None
                # )
        print(f"Done. Averaged plots saved in {os.path.abspath(SIM_DIR)}")
    else:
        print("No new successful simulations were run. Check logs for details.")
if __name__ == '__main__':
    main()