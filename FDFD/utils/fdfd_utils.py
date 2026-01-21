"""
utils/fdfd_utils.py

Core FDFD functions for 3D dielectric structure simulation.

Provides:
  - curl_E_to_H: Computes the curl of the E-field.
  - compute_far_field_on_sphere: Performs a Huygens near-to-far field transformation 
    over a spherical surface.
"""

import sys
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import cupy as cp
import os

def curl_E_to_H(Ex, Ey, Ez, dx, dy, dz, omega, mu0):
    dEx_dx, dEx_dy, dEx_dz = np.gradient(Ex, dx, dy, dz, edge_order=2)
    dEy_dx, dEy_dy, dEy_dz = np.gradient(Ey, dx, dy, dz, edge_order=2)
    dEz_dx, dEz_dy, dEz_dz = np.gradient(Ez, dx, dy, dz, edge_order=2)
    curlE_x = dEz_dy - dEy_dz
    curlE_y = dEx_dz - dEz_dx
    curlE_z = dEy_dx - dEx_dy
    Hx = (1/(1j * omega * mu0)) * curlE_x # Compute Hx from curl of E field and permittivity
    Hy = (1/(1j * omega * mu0)) * curlE_y # Compute Hy from curl of E field and permittivity
    Hz = (1/(1j * omega * mu0)) * curlE_z # Compute Hz from curl of E field and permittivity

    return Hx, Hy, Hz

def auto_vlims(*fields):
    maxval = 0
    for f in fields:
        maxval = max(maxval, np.max(np.abs(np.real(f))))
    return (-maxval, maxval)

def poynting_vector(Ex, Ey, Ez, Hx, Hy, Hz):
    Hx_conj = np.conj(Hx)
    Hy_conj = np.conj(Hy)
    Hz_conj = np.conj(Hz)
    Sx = 0.5 * np.real(Ey*Hz_conj - Ez*Hy_conj)
    Sy = 0.5 * np.real(Ez*Hx_conj - Ex*Hz_conj)
    Sz = 0.5 * np.real(Ex*Hy_conj - Ey*Hx_conj)
    return Sx, Sy, Sz

def compute_far_field_on_sphere(E_sc, xvals, yvals, zvals, R, wavelength, n_theta=181, n_phi=361):
    """
    Compute far-field scattering using a Huygens near-to-far field transformation on
    the surface of a sphere with radius R (centered at the origin).

    Parameters:
      E_sc      : The scattered E-field array (3D).
      xvals,yvals,zvals : 1D arrays of grid coordinates.
      R         : Radius of the spherical integration surface.
      wavelength: Wavelength of the incident light.
      n_theta   : Number of theta samples; default 181 for 1° increments (0°–180°).
      n_phi     : Number of phi samples; default 361 for 1° increments (0°–360°).

    Returns:
      theta_obs : 1D array of scattering polar angles (radians).
      phi_obs   : 1D array of scattering azimuth angles (radians).
      intensity : 2D array (n_theta x n_phi) of normalized far-field intensity.
    """
    theta_obs = np.linspace(0, np.pi, n_theta)
    phi_obs = np.linspace(0, 2*np.pi, n_phi, endpoint=True)
    Theta_s, Phi_s = np.meshgrid(theta_obs, phi_obs, indexing='ij')
    X_s = R * np.sin(Theta_s) * np.cos(Phi_s)
    Y_s = R * np.sin(Theta_s) * np.sin(Phi_s)
    Z_s = R * np.cos(Theta_s)
    dtheta = theta_obs[1] - theta_obs[0]
    dphi = phi_obs[1] - phi_obs[0]
    dS = (R**2) * np.sin(Theta_s) * dtheta * dphi
    interp_func = RegularGridInterpolator((xvals, yvals, zvals), E_sc, bounds_error=False, fill_value=0)
    pts = np.stack([X_s.ravel(), Y_s.ravel(), Z_s.ravel()], axis=-1)
    E_surface = interp_func(pts).reshape(Theta_s.shape)
    k = 2 * np.pi / wavelength
    F = np.zeros((n_theta, n_phi), dtype=complex)
    for i, th in enumerate(theta_obs):
        for j, ph in enumerate(phi_obs):
            rhat = np.array([np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)])
            phase = np.exp(-1j * k * (X_s*rhat[0] + Y_s*rhat[1] + Z_s*rhat[2]))
            F[i, j] = np.sum(E_surface * phase * dS)
    intensity = np.abs(F)**2
    max_val = np.max(intensity)
    if max_val > 0:
        intensity /= max_val
    return theta_obs, phi_obs, intensity

def cleanup_handler():
    """Called when program exits normally or abnormally."""
    print("*** Program is exiting - cleanup handler called ***")
    print(f"Current working directory: {os.getcwd()}")
    try:
        import threading
        print(f"Active threads: {threading.active_count()}")
    except:
        pass
    
    # Check GPU memory before cleanup
    try:
        check_gpu_memory("before cleanup")
    except Exception as e:
        print(f"Could not check GPU memory: {e}")
    
    # Perform aggressive GPU cleanup
    try:
        aggressive_gpu_cleanup()
    except Exception as e:
        print(f"GPU cleanup failed: {e}")

def signal_handler(signum, frame):
    """Handle termination signals."""
    print(f"*** Received signal {signum} ***")
    cleanup_handler()
    sys.exit(1)


def check_gpu_memory(stage=""):
    """Monitor GPU memory usage and print status."""
    try:
        mempool = cp.get_default_memory_pool()
        pinned_mempool = cp.get_default_pinned_memory_pool()
        
        used_bytes = mempool.used_bytes()
        total_bytes = mempool.total_bytes()
        
        print(f"GPU Memory {stage}:")
        print(f"  Used: {used_bytes / 1e9:.2f} GB")
        print(f"  Total: {total_bytes / 1e9:.2f} GB")
        print(f"  Free: {(total_bytes - used_bytes) / 1e9:.2f} GB")
        
        # Warning if memory usage is high
        if total_bytes > 0 and (used_bytes / total_bytes) > 0.8:
            print(f"  WARNING: GPU memory usage > 80%")
            
    except Exception as e:
        print(f"Could not check GPU memory: {e}")

def aggressive_gpu_cleanup():
    """Perform aggressive GPU memory cleanup."""
    try:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        
        # Force garbage collection
        import gc
        gc.collect()
        
        # Clear any cached data
        if hasattr(cp.cuda, 'Device'):
            cp.cuda.Device().synchronize()
            
        print("GPU cleanup completed")
        
    except Exception as e:
        print(f"GPU cleanup error: {e}")
        
        
#import check_gpu_memory and aggressive_gpu_cleanup in main_fdfd.py
# from utils.fdfd_utils import check_gpu_memory, aggressive_gpu_cleanup