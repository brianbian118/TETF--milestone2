import atexit
import signal
import time
import os, sys, importlib, shutil, warnings, gc
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import scipy.sparse as sp
import cupy as cp
import cupyx.scipy.sparse as cpsp
import cupyx.scipy.sparse.linalg as cpx_linalg
from cupyx.scipy.sparse.linalg import LinearOperator, gmres
import matplotlib
from tqdm import tqdm
import pandas as pd
import itertools

# Append utils directory to Python's import path
sys.path.append("utils")

# Helper modules
import fiber_shapes
from fiber_shapes import (lobular_shape, dogbone, ellipse, serrated_circle,
                          smooth_polygon, square_with_adjustable_voids ,
                          dogbone_data, ellipse_data, lobular_data, serrated_circle_data,
                          smooth_polygon_data, square_with_adjustable_voids_data)

import yeeder
import pml
import device
import source
import n2f
from preconditioners import PreconditionerFactory
import plotter2
# import plot_utils
# import scattering_plots
importlib.reload(yeeder)
importlib.reload(pml)
importlib.reload(device)
importlib.reload(source)
importlib.reload(n2f)
importlib.reload(plotter2)
# importlib.reload(plot_utils)
# importlib.reload(scattering_plots)
from plotter2 import plot_combined_pml_epsilon, plot_incident_triad, visualize_all
from yeeder import yeeder3d
from pml import CalcPML3D
from fdfd_utils import curl_E_to_H
from device import build_sphere_epsilon, create_uniform_z_epsilon_from_shape
from source import apply_stencil_mask_single, build_plane_wave, make_stencil_mask, build_tem_wave
from n2f import FarFieldCalculator
# from fdfd_utils import curl_E_to_H, poynting_vector
from plotter2 import DevicePlotter, Plot2D, Plot3D, PlotPML, plot_field_slices

# from scattering_plots import ScatteringPlotter
# from plot_utils import PlotUtils, plot_3d_cylindrical_surface, plot_3d_far_field_save
# Results directory
env_results = os.getcwd()
results_dir = os.path.join(env_results, "results")

# Global variables
GLOBAL_DX = GLOBAL_DY = GLOBAL_DZ = None
GLOBAL_NGRID = GLOBAL_RES = GLOBAL_NPML = GLOBAL_BC = None
GLOBAL_XVALS = GLOBAL_YVALS = GLOBAL_ZVALS = None
GLOBAL_N_total = GLOBAL_DOMAIN = GLOBAL_Nx = None
GLOBAL_EPS_3D = GLOBAL_MASK_3D = GLOBAL_CONTOURS = None
GLOBAL_ETA0 = GLOBAL_PML_VALUES = None
GLOBAL_EPS_MAT = GLOBAL_EPS_BIG = GLOBAL_EPS_BG_MAT = GLOBAL_EPS_BG_BIG = None
# physical constants
GLOBAL_MU0  = 4e-7 * np.pi        # vacuum permeability [H/m]
GLOBAL_EPS0 = 8.854187817e-12     # vacuum permittivity [F/m]
GLOBAL_C0   = 1/np.sqrt(GLOBAL_MU0*GLOBAL_EPS0)  # speed of light [m/s]

# Configuration dictionary
sim_config = {
    "simulation": {
        "resolution": 15,
        "npml": 15,
        "maxiters": 2000,
        "tol": 1e-6,
        "radius": 0.7e-6, # raleigh radius
        # "radius": 0.07e-6, # mie radius
        # "radius": 0.25e-6,  # mie radius
        "n_real": 1.56,
        "n_imag": 0.005,
        "n_bg": 1.0,
        "pml_geometry": "cartesian",
        "preconditioner": {"type": "none", "params": {}}
        # "preconditioner": {"type": "jacobi", "params": {}}
        # "preconditioner": {"type": "ilu", "params": {"drop_tol": 1e-1, "fill_factor": 2}}
        # "preconditioner": {"type": "ilu", "params": {"drop_tol": 1e-3, "fill_factor": 10}}
        # "preconditioner": {"type": "block_jacobi", "params": {"block_size": 512}}
        # "preconditioner": {"type": "schwarz", "params": {"block_size": 512, "overlap": 64}}
    },
    "shape": {
        "shape_fn": ellipse,
        "shape_type": "ellipse_shape",
        "shape_params": {
            "a": 1,
            "b": 1,
            "num_points": 1000
        }
    },
    
    # *** examples of other shapes ***
    # "shape": {
    # "shape_fn": lobular_shape,
    # "shape_type": "lobular_shape",
    # "shape_params": {
    #     "base_radius": 0.25,
    #     "lobe_depth": 0.2,
    #     "num_lobes": 3,
    #     "num_points": 1750
    #     }
    # },
    # "shape": {
    #     "shape_fn": smooth_polygon,
    #     "shape_params": {"sides": 5, "roundness": 0.5, "num_points": 1750}
    # },
    # "shape": {
    #     "shape_fn": dogbone,
    #     "shape_type": "dogbone_shape",
    #     "shape_params": {
    #         "base_radius": 0.75,
    #         "modulation": 0.5,
    #         "num_points": 1750
    #     }
    # },
    "incident": {
        # Wavelengths (nm)
        "wavelengths_nm": [700],  
        "theta_i": [90],          # Incident polar angles (deg)
        "phi_i": np.arange(0, 360, 45).tolist(),  # Incident azimuthal angles (deg)
        "pol_angles_deg": [3, 93],  # Incident polarization angles (deg)
        "phase_angles_deg": [0],
    },
    # "measurement": {
    #     "theta_r": np.linspace(np.deg2rad(0), np.deg2rad(180), 180//2, endpoint=False).tolist(),
    #     "phi_r":   np.linspace(np.deg2rad(0), np.deg2rad(360), 360//2, endpoint=False).tolist(),
    # },
    "measurement": {
        # spherical observation angles
        "theta_r": np.linspace(np.deg2rad(0), np.deg2rad(180), 90).tolist(),
        "phi_r": np.linspace(np.deg2rad(0), np.deg2rad(360), 180, endpoint=True).tolist(),  # Added endpoint=True
        # cylindrical observation
        "n_z_cyl": 90,
        "z_cyl":   None,
        "phi_cyl": np.linspace(0, 2*np.pi, 180, endpoint=True).tolist(),  # Added endpoint=True
        "far_field_radius": None,
        "far_field_length": None,
        "near_field_radius": None,
        "near_field_length": None
    },
    "physical_constants": {
        "mu0": 4e-7 * np.pi,                    # vacuum permeability [H/m]
        "eps0": 8.854187817e-12,               # vacuum permittivity [F/m]
        "c0": 1/np.sqrt((4e-7*np.pi)*8.854187817e-12),
        "eta0": np.sqrt((4e-7*np.pi)/8.854187817e-12)
    },
    "options": {
        "viz_options": {
            "visualize_all": True,
            "plot_epsilon": True,
            "plot_incident": True,
            "plot_far_field_surface": True,
            "plot_far_field_polar": True,
            "plot_contour": True,
            "plot_spherical": True,
            "plot_cylindrical": True,
            "plot_cylindrical_surface": True,
            "plot_3d_fields": True,
            "plot_pml": True
        },
        "save_options": {"save_bsdf": True, "save_brdf": True}
    },
    "paths": {"save_dir": results_dir}
}


def init_globals():
    """
    Initialize grid, PML, permittivity, masks, and static operators.
    """
    global GLOBAL_DX, GLOBAL_DY, GLOBAL_DZ, GLOBAL_NGRID, GLOBAL_RES, GLOBAL_NPML, GLOBAL_BC
    global GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS, GLOBAL_N_total, GLOBAL_DOMAIN, GLOBAL_Nx
    global GLOBAL_EPS_3D, GLOBAL_MASK_3D, GLOBAL_CONTOURS, GLOBAL_ETA0, GLOBAL_PML_VALUES
    global GLOBAL_EPS_MAT, GLOBAL_EPS_BIG, GLOBAL_EPS_BG_MAT, GLOBAL_EPS_BG_BIG
    cp.cuda.Device(0).use()

    sim = sim_config["simulation"]
    npml = sim["npml"]
    res = sim["resolution"]
    r = sim["radius"]
    wl_min = sim_config["incident"]["wavelengths_nm"][0] * 1e-9  # Convert to meters
    # Grid
    dx = wl_min / res
    GLOBAL_DX = GLOBAL_DY = GLOBAL_DZ = dx
    dom = 5.5 * r + 2 * npml * dx
    GLOBAL_DOMAIN = dom
    Nx = int(round(dom / dx))
    GLOBAL_Nx = Nx
    GLOBAL_NGRID = (Nx, Nx, Nx)
    GLOBAL_RES = (dx, dx, dx)
    GLOBAL_NPML = (npml,) * 6
    GLOBAL_BC = (0, 0, 0)
    print(f"GLOBAL_NGRID: {GLOBAL_NGRID}, GLOBAL_RES: {GLOBAL_RES}, GLOBAL_NPML: {GLOBAL_NPML}, GLOBAL_BC: {GLOBAL_BC}")
    coords = (np.arange(Nx) - Nx/2 + 0.5) * dx
    GLOBAL_XVALS = GLOBAL_YVALS = GLOBAL_ZVALS = coords
    GLOBAL_N_total = Nx**3
    
    # PML 
    amax, cmax, p = 4.0, 2.0, 3.0
    R_phys = dom/2 - npml*dx
    L_pml = npml*dx
    pml_obj = CalcPML3D(
        GLOBAL_NGRID, GLOBAL_NPML, GLOBAL_RES, BC=GLOBAL_BC,
        geometry=sim["pml_geometry"], amax=amax, cmax=cmax, p=p,
        R_phys=R_phys, L_pml_cyl=L_pml
    )

    # after you construct and build your PML:
    pml3d = CalcPML3D(GLOBAL_NGRID, GLOBAL_NPML, GLOBAL_RES, geometry='cartesian',
                    amax=amax, cmax=cmax, p=p, BC=GLOBAL_BC,
                    R_phys=R_phys, L_pml_cyl=L_pml)
    # plot_pml = PlotPML(results_dir=results_dir)
    # plot_pml.visualize(pml3d)
    # plot_pml = PlotPML(results_dir=results_dir)
    # plot_pml.visualize(pml_obj, force_cartesian=True)
    GLOBAL_PML_VALUES = pml_obj.get_pml()

    # Permittivity
    shape_conf = sim_config["shape"]
    shape_params = shape_conf["shape_params"].copy()
    shape_params["base_radius"] = r/dx
    # eps3d, masks, cont, _, _, _ = create_uniform_z_epsilon_from_shape(
    #     shape_fn=shape_conf["shape_fn"], shape_params=shape_params,
    #     Nx=Nx, Ny=Nx, Nz=Nx, dx=dx, dy=dx, dz=dx,
    #     n_bg=sim["n_bg"], n_obj_real=sim["n_real"], n_obj_imag=sim["n_imag"],
    #     NPML=GLOBAL_NPML, target_radius=shape_params["base_radius"],
    #     sub_n=5, amax=amax, cmax=cmax, p=p,
    #     eta0=np.sqrt(4e-7*np.pi/8.854187817e-12)
    # )
    """
    build_sphere_epsilon(Nx, Ny, Nz, dx, dy, dz,
                         radius, n_bg, n_sphere_real, n_sphere_imag, sub_n=4):
    """
    eps3d, mask_xy, contour_physical, xvals, yvals, zvals = build_sphere_epsilon(
        Nx, Nx, Nx, dx, dx, dx,
        radius=r/dx, n_bg=sim["n_bg"], n_sphere_real=sim["n_real"],
        n_sphere_imag=sim["n_imag"], sub_n=7
    )
    GLOBAL_EPS_3D = eps3d.astype(np.complex128)
    # dev_plot = DevicePlotter(results_dir=results_dir)
    # dev_plot.plot_epsilon(
    #     eps3d,
    #     GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS,
    #     title="epsilon_slices"
    # )
    cont = contour_physical.astype(np.complex128)/dx

    GLOBAL_CONTOURS = cont

    # Mask
    GLOBAL_MASK_3D = make_stencil_mask(
        Nx, Nx, Nx, dx, dx, dx,
        r_cut=(dom/2 - npml*dx), fade_thickness=npml*dx,
        z_pad_lo=0, z_taper_lo=npml*dx, z_taper_hi=npml*dx, z_pad_hi=0
    )

    # Constants
    mu0 = 4e-7 * np.pi
    eps0 = 8.854187817e-12
    GLOBAL_ETA0 = np.sqrt(mu0/eps0)

    # Static operators
    GLOBAL_EPS_MAT = sp.diags(GLOBAL_EPS_3D.ravel(), 0, format='csc')
    GLOBAL_EPS_BIG = sp.block_diag([GLOBAL_EPS_MAT]*3, format='csc')
    GLOBAL_EPS_BG_MAT = sp.diags(np.ones(GLOBAL_N_total, dtype=np.complex128), 0, format='csc')
    GLOBAL_EPS_BG_BIG = sp.block_diag([GLOBAL_EPS_BG_MAT]*3, format='csc')
    plot_combined_pml_epsilon(pml_obj, GLOBAL_EPS_3D, 
                            GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS,
                            results_dir=results_dir, 
                            title="combined_pml_epsilon")
    global FFC
    # 1) Instantiate the calculator (it only needs sim_config)
    FFC = FarFieldCalculator(sim_config)

    # 2) Compute the four dims (r_nf, l_nf, r_ff, l_ff)
    dims = FFC._compute_surface_dimensions()

    # 3) Update measurement dict in place
    meas = sim_config["measurement"]
    meas.update({
        "near_field_radius": dims["nf_radius"],
        "near_field_length": dims["nf_length"],
        "far_field_radius":  dims["ff_radius"],
        "far_field_length":  dims["ff_length"]
    })

    # 4) Build z_cyl dynamically from the forced far-field length
    #    using the user’s n_z_cyl setting
    n_z = meas.get("n_z_cyl", 90)
    Lff = dims["ff_length"]
    meas["z_cyl"] = np.linspace(-Lff/2, Lff/2, n_z).tolist()

def run_single_simulation(args):
    phi_i_rad, theta_i_rad, wl, pol_deg, phase_deg = args    # Unpack arguments 
    print(f"run_single_simulation input: "
        f"theta_i_rad={theta_i_rad}, phi_i_rad={phi_i_rad}, pol_deg={pol_deg}, phase_deg={phase_deg}")
    permutation_str = f"theta_i={np.degrees(theta_i_rad):.1f}_deg phi_i={np.degrees(phi_i_rad):.1f}_deg lambda={wl*1e9:.1f}nm pol={pol_deg}_deg phase={phase_deg}_deg"
    sim = sim_config["simulation"]
    meas = sim_config["measurement"]
    opts = sim_config["options"]
    save_dir = sim_config["paths"]["save_dir"]
    # Wave parameters
    k0 = np.complex128(2 * np.pi / wl)
    kinc = np.array([
        np.sin(theta_i_rad) * np.cos(phi_i_rad),
        np.sin(theta_i_rad) * np.sin(phi_i_rad),
        np.cos(theta_i_rad)
    ]) * k0
    # Build incident field with polarization and phase from args
    Einc = build_tem_wave(
        k0,
        *GLOBAL_NGRID,
        GLOBAL_DX, GLOBAL_DY, GLOBAL_DZ,
        wl,
        np.degrees(theta_i_rad),
        np.degrees(phi_i_rad),
        pol_angle_deg=pol_deg,
        phase_angle_deg=phase_deg,
        amplitude=1.0
        # longitudinal=False,
        # long_ratio=0.0
    )
    Ex_inc = Einc[0:GLOBAL_N_total].reshape(GLOBAL_NGRID)
    Ey_inc = Einc[GLOBAL_N_total:2*GLOBAL_N_total].reshape(GLOBAL_NGRID)
    Ez_inc = Einc[2*GLOBAL_N_total:3*GLOBAL_N_total].reshape(GLOBAL_NGRID)
    Hx_inc, Hy_inc, Hz_inc = curl_E_to_H(
        Ex_inc, Ey_inc, Ez_inc,
        GLOBAL_DX, GLOBAL_DY, GLOBAL_DZ,
        2 * np.pi / wl, GLOBAL_MU0
    )
    # for c in range(3):
    #     idx = c*GLOBAL_N_total
    #     Einc[idx:idx+GLOBAL_N_total] = apply_stencil_mask_single(
    #         Einc[idx:idx+GLOBAL_N_total].reshape(GLOBAL_NGRID), GLOBAL_MASK_3D
    #     ).ravel()

    # Operators
    DEX,DEY,DEZ,DHX,DHY,DHZ = yeeder3d(GLOBAL_NGRID, GLOBAL_RES, GLOBAL_BC, kinc=kinc)
    sx,sy,sz = GLOBAL_PML_VALUES
    Sx, Sy, Sz = sp.diags(sx.ravel()), sp.diags(sy.ravel()), sp.diags(sz.ravel())
    Sx_i, Sy_i, Sz_i = sp.diags(1/sx.ravel()), sp.diags(1/sy.ravel()), sp.diags(1/sz.ravel())

    DEX_s = Sx@DEX@Sx_i/k0; DEY_s = Sy@DEY@Sy_i/k0; DEZ_s = Sz@DEZ@Sz_i/k0
    CE = sp.bmat([[None,-DEZ_s,DEY_s],[DEZ_s,None,-DEX_s],[-DEY_s,DEX_s,None]], format='csc')*(-1/(1j*GLOBAL_ETA0))
    DHX_s = Sy@DHX@Sy_i/k0; DHY_s = Sz@DHY@Sz_i/k0; DHZ_s = Sx@DHZ@Sx_i/k0
    CH = sp.bmat([[None,-DHZ_s,DHY_s],[DHZ_s,None,-DHX_s],[-DHY_s,DHX_s,None]], format='csc')*(-1j*GLOBAL_ETA0)

    A = CH@CE - GLOBAL_EPS_BIG
    A_bg = CH@CE - GLOBAL_EPS_BG_BIG
    rhs = -(A - A_bg) @ Einc

    # GMRES & preconditioner
    A_gpu   = cpsp.csc_matrix(A)
    rhs_gpu = cp.asarray(rhs)
    x0_gpu  = cp.zeros_like(rhs_gpu)
    # Build preconditioner
    prec = sim.get("preconditioner",{"type":"none"})
    if prec.get("type", "none") != "none":
        # Create and convert to LinearOperator
        M_obj = PreconditionerFactory.create(prec["type"], A_gpu, **prec.get("params", {}))
        M_gpu = M_obj.as_linear_operator()
    else:
        M_gpu = None
    maxiters = int(sim["maxiters"])
    inner_pbar = tqdm(total=maxiters, desc="GMRES Iters", leave=False)
    gmres_iters = 0
    last_resid = None

    def gmres_callback(resid):
        nonlocal gmres_iters, last_resid
        gmres_iters += 1
        last_resid = resid
        # update on every iteration
        inner_pbar.update(1)
        inner_pbar.set_postfix_str(f"resid={resid:.8e}")

    x_sc_gpu, code = cpx_linalg.gmres(
        A_gpu, rhs_gpu, x0=x0_gpu,
        tol=sim["tol"], maxiter=sim["maxiters"], restart=1,
        M=M_gpu, callback=gmres_callback, callback_type='pr_norm'
    )
    inner_pbar.close()

    if code != 0:
        print(f"GMRES failed (code={code}) after {gmres_iters} iters, final resid={last_resid:.2e}, {permutation_str}")
    else:
        print(f"GMRES converged in {gmres_iters} iters, final resid={last_resid:.2e}")

    # 1) Grab the scattered E‐field from GPU, reshape, and threshold
    E_sc_vec = x_sc_gpu.get()
    Ex_sc = E_sc_vec[0:GLOBAL_N_total].reshape(GLOBAL_NGRID)
    Ey_sc = E_sc_vec[GLOBAL_N_total:2*GLOBAL_N_total].reshape(GLOBAL_NGRID)
    Ez_sc = E_sc_vec[2*GLOBAL_N_total:3*GLOBAL_N_total].reshape(GLOBAL_NGRID)

    # 3) Compute total field and threshold it
    Ex_tot = Ex_inc + Ex_sc
    Ey_tot = Ey_inc + Ey_sc
    Ez_tot = Ez_inc + Ez_sc

    # 4) Now compute scattered H from the scattered E
    omega = 2 * np.pi * GLOBAL_C0 / wl
    Hx_sc, Hy_sc, Hz_sc = curl_E_to_H(
        Ex_sc, Ey_sc, Ez_sc,
        GLOBAL_DX, GLOBAL_DY, GLOBAL_DZ,
        omega, GLOBAL_MU0
    )
    
    # 5) Normalize H field to get the physical H‐field rather than H~ 
    Hx_sc_norm = -1j * GLOBAL_ETA0 * Hx_sc
    Hy_sc_norm = -1j * GLOBAL_ETA0 * Hy_sc
    Hz_sc_norm = -1j * GLOBAL_ETA0 * Hz_sc
    plot2d = Plot2D(results_dir=save_dir)
    plot3d = Plot3D(results_dir=save_dir)

    # ------------------------------------------------------------------
    # near-to-far projection
    # ------------------------------------------------------------------
    # 1) load the scattered fields (this builds the interpolators)
    k0 = 2*np.pi / wl
    FFC.load_fields(
        E_sc=(Ex_sc, Ey_sc, Ez_sc),
        H_sc=(Hx_sc, Hy_sc, Hz_sc),
        xvals=GLOBAL_XVALS, yvals=GLOBAL_YVALS, zvals=GLOBAL_ZVALS,
        k0=k0
    )


    # 5) grab fresh observation arrays
    theta_r = np.asarray(meas["theta_r"])
    phi_r   = np.asarray(meas["phi_r"])
    z_cyl   = np.asarray(meas["z_cyl"])
    phi_cyl = np.asarray(meas["phi_cyl"])

    # 6) cap radii
    r_caps = np.linspace(0, sim["radius"], 50)

    # 7) now call the three Stratton–Chu integrals
    th_obs, ph_obs, I_sph = FFC.compute_stratton_chu_sphere(theta_r, phi_r)
    z_obs,  ph_cyl,  I_cyl = FFC.compute_stratton_chu_cylinder(z_cyl, phi_cyl)
    r_cap,  ph_cap,  I_top, I_bot = FFC.compute_stratton_chu_caps(r_caps, phi_cyl)

    spherical_data   = (th_obs, ph_obs, I_sph)
    cylindrical_data = (z_obs, ph_cyl, I_cyl)
    caps_data        = (r_cap, ph_cap, I_top, I_bot)

    # free GPU memory
    try:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass

    # ------------------------------------------------------------------
    # package & visualize
    # ------------------------------------------------------------------
    results = {
        "wl":          wl,
        "theta_i":     theta_i_rad,
        "phi_i":       phi_i_rad,
        "pol_angle":   pol_deg,
        "phase_angle": phase_deg,
        "theta_vals":  th_obs,
        "phi_vals":    ph_obs,
        "F_green":     I_sph,
    }

    print("Finished generating 4 specific plots.")

    try:
        visualize_all(
            Ex_tot, Ey_tot, Ez_tot,
            Ex_sc,  Ey_sc,  Ez_sc,
            Hx_sc,  Hy_sc,  Hz_sc,
            GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS,
            GLOBAL_NPML,
            sim, meas, opts,
            save_dir,
            theta_i_rad, phi_i_rad,
            permutation_str,
            GLOBAL_BC,
            spherical_data=spherical_data,
            cylindrical_data=cylindrical_data,
            caps_data=caps_data
        )
    except Exception as e:
        print(f"*** ERROR in visualization: {e!r}")

    return results
    
# def main():
#     # ------------------------------------------------------------------
#     # INITIAL SET-UP (remove old results directory)
#     # ------------------------------------------------------------------
#     # if os.path.exists(results_dir):
#     #     try:
#     #         shutil.rmtree(results_dir)
#     #     except PermissionError as e:
#     #         print("\n--- WARNING ---")
#     #         print(f"Could not delete old results directory: {results_dir}")
#     #         print(f"Error: {e} (Likely locked by another process).")
#     #         print("----------------\n")
#     #         time.sleep(1)
#     os.makedirs(results_dir, exist_ok=True)

#     # ------------------------------------------------------------------
#     # INITIALIZE GLOBALS
#     # ------------------------------------------------------------------
#     try:
#         init_globals()
#     except Exception as e:
#         print(f"[ERROR] init_globals failed: {e!r}")

#     # ------------------------------------------------------------------
#     # PLOT INCIDENT TRIADS
#     # ------------------------------------------------------------------
#     wls    = np.array(sim_config["incident"]["wavelengths_nm"]) * 1e-9
#     thetas = np.radians(sim_config["incident"]["theta_i"])
#     phis   = np.radians(sim_config["incident"]["phi_i"])
#     pols   = sim_config["incident"]["pol_angles_deg"]

#     unique_t = np.unique(thetas)
#     unique_p = np.unique(phis)
#     unique_pol = np.unique(pols)
#     views = [(45, 45)]
#     #sub dir for triads
#     triad_dir = os.path.join(results_dir, "ortho_triads")
#     os.makedirs(triad_dir, exist_ok=True)
#     for th in unique_t:
#         for ph in unique_p:
#             for pol in unique_pol:
                
#                 plot_incident_triad(
#                     theta_deg=np.degrees(th),
#                     phi_deg=np.degrees(ph),
#                     pol_angle_deg=pol,
#                     scale=1.0,
#                     title=f"θ{np.degrees(th):.0f}_φ{np.degrees(ph):.0f}_pol{pol:.0f}",
#                     results_dir=triad_dir,
#                     view_angles=views,
#                     arc_resolution=100
#                 )

#     # ------------------------------------------------------------------
#     # BUILD AND RUN SIMULATIONS
#     # ------------------------------------------------------------------
#     phases = sim_config["incident"]["phase_angles_deg"]
#     total_perms = len(phases) * len(pols) * len(phis) * len(thetas) * len(wls)
#     print(f"Running {total_perms} permutations...")

#     results = []
#     perm_iter = itertools.product(phases, pols, phis, thetas, wls)
#     with tqdm(total=total_perms, desc="Sim permutations") as pbar:
#         for idx, (phase_deg, pol_deg, phi_rad, theta_rad, wl) in enumerate(perm_iter, 1):
#             print(f"[{idx}/{total_perms}] λ={wl*1e9:.1f}nm θ={np.degrees(theta_rad):.1f}° φ={np.degrees(phi_rad):.1f}° pol={pol_deg}° phase={phase_deg}°")
#             try:
#                 results.append(run_single_simulation((phi_rad, theta_rad, wl, pol_deg, phase_deg)))
#             except Exception as e:
#                 print(f"*** ERROR in perm {idx}: {e!r}")
#             finally:
#                 pbar.update(1)
#                 cp.get_default_memory_pool().free_all_blocks()
#                 cp.get_default_pinned_memory_pool().free_all_blocks()

#     # ------------------------------------------------------------------
#     # CSV EXPORT & AVERAGING
#     # ------------------------------------------------------------------
#     rows = []
#     for r in results:
#         wl_nm = r.get("wl", np.nan) * 1e9
#         for i, th in enumerate(r.get("theta_vals", [])):
#             for j, ph in enumerate(r.get("phi_vals", [])):
#                 rows.append({
#                     "wl": wl_nm,
#                     "theta_i": r["theta_i"],
#                     "phi_i": r["phi_i"],
#                     "pol_angle": r["pol_angle"],
#                     "phase_angle": r["phase_angle"],
#                     "theta_r": th,
#                     "phi_r": ph,
#                     "intensity": r["F_green"][i][j]
#                 })
#     df_raw = pd.DataFrame(rows)
#     raw_csv = os.path.join(results_dir, "far_field_results.csv")
#     df_raw.to_csv(raw_csv, index=False)

#     df_avg = df_raw.groupby(
#         ["wl", "theta_i", "phi_i", "theta_r", "phi_r"], as_index=False
#     )["intensity"].mean()
#     df_avg.to_csv(os.path.join(results_dir, "far_field_results_avg.csv"), index=False)
#     # ------------------------------------------------------------------
#     # VISUALIZE AVERAGED RESULTS
#     # ------------------------------------------------------------------
#     theta_r = np.sort(df_avg["theta_r"].unique())
#     phi_r   = np.sort(df_avg["phi_r"].unique())
#     r_nf    = sim_config["measurement"]["near_field_radius"]

#     # reuse full viz options so far-field surfaces are plotted
#     avg_opts = sim_config["options"]

#     for (wl, theta_i, phi_i), sub in df_avg.groupby(["wl", "theta_i", "phi_i"]):
#         # pivot into 2D intensity grid
#         pivot_df = sub.pivot(
#             index="theta_r",
#             columns="phi_r",
#             values="intensity"
#         )
#         I_grid = pivot_df.loc[theta_r, phi_r].values

#         # cylindrical side data
#         z_vals = r_nf * np.cos(theta_r)
#         I_side = np.vstack([I_grid[i] for i in range(len(z_vals))])

#         # averaged tag
#         permutation_str = (
#             f"av_λ={wl:.1f}nm_θ={np.degrees(theta_i):.1f}deg_"
#             f"φ={np.degrees(phi_i):.1f}deg"
#         )

#         # call visualize_all with full viz_options
#         visualize_all(
#             # dummy 3D fields
#             np.zeros(GLOBAL_NGRID), np.zeros(GLOBAL_NGRID), np.zeros(GLOBAL_NGRID),
#             np.zeros(GLOBAL_NGRID), np.zeros(GLOBAL_NGRID), np.zeros(GLOBAL_NGRID),
#             np.zeros(GLOBAL_NGRID), np.zeros(GLOBAL_NGRID), np.zeros(GLOBAL_NGRID),
#             GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS,
#             GLOBAL_NPML,
#             sim_config["simulation"], sim_config["measurement"], avg_opts,
#             results_dir,
#             theta_i, phi_i,
#             permutation_str,
#             GLOBAL_BC,
#             spherical_data=(theta_r, phi_r, I_grid),
#             cylindrical_data=(z_vals, phi_r, I_side),
#             caps_data=None
#         )

#     # ------------------------------------------------------------------
#     # SAVE CONFIG
#     # ------------------------------------------------------------------
#     with open(os.path.join(results_dir, "config.txt"), "w") as f:
#         for key, val in sim_config.items():
#             f.write(f"{key}: {val}\n")
def main():
    # ------------------------------------------------------------------
    # INITIAL SET-UP (remove old results directory)
    # ------------------------------------------------------------------
    os.makedirs(results_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # INITIALIZE GLOBALS
    # ------------------------------------------------------------------
    try:
        init_globals()
    except Exception as e:
        print(f"[ERROR] init_globals failed: {e!r}")
        # return  # or handle as you wish

    # ------------------------------------------------------------------
    # Grab “opts” from sim_config so that visualize_all(...) can use it
    # ------------------------------------------------------------------
    opts = sim_config["options"]

    # ------------------------------------------------------------------
    # PLOT INCIDENT TRIADS
    # ------------------------------------------------------------------
    wls    = np.array(sim_config["incident"]["wavelengths_nm"]) * 1e-9
    thetas = np.radians(sim_config["incident"]["theta_i"])
    phis   = np.radians(sim_config["incident"]["phi_i"])
    pols   = sim_config["incident"]["pol_angles_deg"]

    unique_t = np.unique(thetas)
    unique_p = np.unique(phis)
    unique_pol = np.unique(pols)
    triad_dir = os.path.join(results_dir, "ortho_triads")
    os.makedirs(triad_dir, exist_ok=True)

    for th in unique_t:
        for ph in unique_p:
            for pol in unique_pol:
                try:
                    plot_incident_triad(
                        theta_deg=np.degrees(th),
                        phi_deg=np.degrees(ph),
                        pol_angle_deg=pol,
                        scale=1.0,
                        title=f"θ{np.degrees(th):.0f}_φ{np.degrees(ph):.0f}_pol{pol:.0f}",
                        results_dir=triad_dir,
                        view_angles=[(45, 45)],
                        arc_resolution=100
                    )
                except Exception as e:
                    print(f"*** WARNING: plot_incident_triad failed for θ={np.degrees(th):.1f}, φ={np.degrees(ph):.1f}, pol={pol}: {e!r}")

    # ------------------------------------------------------------------
    # BUILD AND RUN SIMULATIONS
    # ------------------------------------------------------------------
    phases = sim_config["incident"]["phase_angles_deg"]
    total_perms = len(phases) * len(pols) * len(phis) * len(thetas) * len(wls)
    print(f"Running {total_perms} permutations...")

    results = []
    perm_iter = itertools.product(phases, pols, phis, thetas, wls)

    with tqdm(total=total_perms, desc="Sim permutations") as pbar:
        for idx, (phase_deg, pol_deg, phi_rad, theta_rad, wl) in enumerate(perm_iter, 1):
            print(f"[{idx}/{total_perms}] λ={wl*1e9:.1f}nm θ={np.degrees(theta_rad):.1f}° φ={np.degrees(phi_rad):.1f}° pol={pol_deg}° phase={phase_deg}°")
            try:
                r = run_single_simulation((phi_rad, theta_rad, wl, pol_deg, phase_deg))
                results.append(r)
            except Exception as e:
                print(f"*** ERROR in perm {idx}: {e!r}")
            finally:
                pbar.update(1)
                try:
                    cp.get_default_memory_pool().free_all_blocks()
                    cp.get_default_pinned_memory_pool().free_all_blocks()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # CSV EXPORT & AVERAGING
    # ------------------------------------------------------------------
    rows = []
    for r in results:
        wl_nm = r.get("wl", np.nan) * 1e9
        for i, th in enumerate(r.get("theta_vals", [])):
            for j, ph in enumerate(r.get("phi_vals", [])):
                intensity = np.nan
                try:
                    intensity = r["F_green"][i][j]
                except Exception:
                    pass
                rows.append({
                    "wl": wl_nm,
                    "theta_i": r.get("theta_i", np.nan),
                    "phi_i":   r.get("phi_i", np.nan),
                    "pol_angle": r.get("pol_angle", np.nan),
                    "phase_angle": r.get("phase_angle", np.nan),
                    "theta_r": th,
                    "phi_r": ph,
                    "intensity": intensity
                })

    df_raw = pd.DataFrame(rows)
    raw_csv = os.path.join(results_dir, "far_field_results.csv")
    try:
        df_raw.to_csv(raw_csv, index=False)
    except Exception as e:
        print(f"*** WARNING: could not save raw CSV to {raw_csv}: {e!r}")

    try:
        df_avg = df_raw.groupby(
            ["wl", "theta_i", "phi_i", "theta_r", "phi_r"], as_index=False
        )["intensity"].mean()
    except Exception as e:
        print(f"*** WARNING: grouping/averaging failed: {e!r}")
        df_avg = None

    if df_avg is not None:
        avg_csv = os.path.join(results_dir, "far_field_results_avg.csv")
        try:
            df_avg.to_csv(avg_csv, index=False)
        except Exception as e:
            print(f"*** WARNING: could not save average CSV to {avg_csv}: {e!r}")

    # ------------------------------------------------------------------
    # VISUALIZE AVERAGED RESULTS
    # ------------------------------------------------------------------
    if df_avg is not None and not df_avg.empty:
        try:
            theta_r_vals = np.sort(df_avg["theta_r"].unique())
            phi_r_vals   = np.sort(df_avg["phi_r"].unique())
            r_nf         = sim_config["measurement"]["near_field_radius"]
        except Exception as e:
            print(f"*** WARNING: could not extract unique angles for average visualization: {e!r}")
            theta_r_vals = phi_r_vals = None

        if (theta_r_vals is not None) and (phi_r_vals is not None):
            for (wl_nm, theta_i, phi_i), sub in df_avg.groupby(["wl", "theta_i", "phi_i"]):
                try:
                    pivot_df = sub.pivot(
                        index="theta_r",
                        columns="phi_r",
                        values="intensity"
                    )
                    I_grid = pivot_df.loc[theta_r_vals, phi_r_vals].values
                except Exception as e:
                    print(f"*** WARNING: pivot failed for wl={wl_nm:.1f} nm, θ_i={theta_i:.3f}, φ_i={phi_i:.3f}: {e!r}")
                    continue

                try:
                    z_vals = r_nf * np.cos(theta_r_vals)
                    I_side = np.vstack([I_grid[i] for i in range(len(z_vals))])
                except Exception as e:
                    print(f"*** WARNING: constructing cylindrical data failed: {e!r}")
                    continue

                permutation_str = (
                    f"av_λ={wl_nm:.1f}nm_θ={np.degrees(theta_i):.1f}deg_"
                    f"φ={np.degrees(phi_i):.1f}deg"
                )

                try:
                    opts["viz_options"]["plot_cylindrical"] = True
                    opts["viz_options"]["plot_cylindrical_surface"] = True

                    visualize_all(
                        np.zeros(GLOBAL_NGRID), np.zeros(GLOBAL_NGRID), np.zeros(GLOBAL_NGRID),
                        np.zeros(GLOBAL_NGRID), np.zeros(GLOBAL_NGRID), np.zeros(GLOBAL_NGRID),
                        np.zeros(GLOBAL_NGRID), np.zeros(GLOBAL_NGRID), np.zeros(GLOBAL_NGRID),
                        GLOBAL_XVALS, GLOBAL_YVALS, GLOBAL_ZVALS,
                        GLOBAL_NPML,
                        sim_config["simulation"], sim_config["measurement"], opts,
                        results_dir,
                        theta_i, phi_i,
                        permutation_str,
                        GLOBAL_BC,
                        spherical_data=(theta_r_vals, phi_r_vals, I_grid),
                        cylindrical_data=(z_vals, phi_r_vals, I_side),
                        caps_data=None
                    )
                except Exception as e:
                    print(f"*** WARNING: averaged‐result visualization failed for {permutation_str}: {e!r}")

    # ------------------------------------------------------------------
    # SAVE CONFIG
    # ------------------------------------------------------------------
    cfg_path = os.path.join(results_dir, "config.txt")
    try:
        with open(cfg_path, "w") as f:
            for key, val in sim_config.items():
                f.write(f"{key}: {val}\n")
    except Exception as e:
        print(f"*** WARNING: could not save config.txt to {cfg_path}: {e!r}")

if __name__ == "__main__":
    main()