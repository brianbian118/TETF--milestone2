import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
import cupy as cp
# import cupyx.scipy.sparse as cpsp        # Not used in this script directly
# import cupyx.scipy.sparse.linalg as cpx_linalg # Not used in this script directly
from tqdm import tqdm
from skimage import io
from skimage.draw import polygon
from scipy.ndimage import center_of_mass #, map_coordinates (Not used)
from skimage.util import view_as_blocks

# Optional import for cv2 - has NumPy compatibility issues
try:
    import cv2
except (ImportError, AttributeError, Exception):
    cv2 = None

# Assuming fiber_shapes provides necessary functions like lobular_shape etc.
from .fiber_shapes import lobular_shape, dogbone, ellipse, serrated_circle, smooth_polygon

# Assuming 'config' is a user module, reloading it.
try:
    import config
    import importlib
    importlib.reload(config)
except ImportError:
    print("Warning: 'config' module not found or reload failed.")
    pass

# Print CuPy and CUDA information (keeps original behavior)
try:
    print("CuPy version:", cp.__version__)
    print("CUDA device count:", cp.cuda.runtime.getDeviceCount())
except Exception as e:
    print(f"Could not get CuPy/CUDA info: {e}")


# =============================================================================
# Utility functions (mostly unchanged, added contour generation for circle)
# =============================================================================

def bilinear_interp(img, x_f, y_f):
    """Perform bilinear interpolation on a 2D image."""
    H, W = img.shape
    # Clip coordinates to ensure they are within the image bounds
    x_f = np.clip(x_f, 0, W - 1)
    y_f = np.clip(y_f, 0, H - 1)
    # Get integer and fractional parts
    x0 = int(np.floor(x_f))
    y0 = int(np.floor(y_f))
    x1 = min(x0 + 1, W - 1)
    y1 = min(y0 + 1, H - 1)
    fx = x_f - x0
    fy = y_f - y0
    # Perform interpolation
    val_y0 = (1 - fx) * img[y0, x0] + fx * img[y0, x1]
    val_y1 = (1 - fx) * img[y1, x0] + fx * img[y1, x1]
    return (1 - fy) * val_y0 + fy * val_y1

def create_pml_distance_arrays(Nx, Ny, Nz, NPML):
    """Create distance arrays for PML tapering (normalized distance)."""
    NXLO, NXHI, NYLO, NYHI, NZLO, NZHI = NPML
    # Ensure PML thickness isn't larger than grid halves
    NXLO = min(NXLO, Nx // 2)
    NXHI = min(NXHI, Nx - Nx // 2)
    NYLO = min(NYLO, Ny // 2)
    NYHI = min(NYHI, Ny - Ny // 2)
    NZLO = min(NZLO, Nz // 2)
    NZHI = min(NZHI, Nz - Nz // 2)

    # Create 1D tapering profiles (linear ramp from 1 at edge to 0 inside)
    xi_x = np.concatenate([
        np.linspace(1, 0, NXLO) if NXLO > 0 else np.array([]),
        np.zeros(max(0, Nx - NXLO - NXHI)), # Ensure non-negative size
        np.linspace(0, 1, NXHI) if NXHI > 0 else np.array([])
    ])
    xi_y = np.concatenate([
        np.linspace(1, 0, NYLO) if NYLO > 0 else np.array([]),
        np.zeros(max(0, Ny - NYLO - NYHI)),
        np.linspace(0, 1, NYHI) if NYHI > 0 else np.array([])
    ])
    xi_z = np.concatenate([
        np.linspace(1, 0, NZLO) if NZLO > 0 else np.array([]),
        np.zeros(max(0, Nz - NZLO - NZHI)),
        np.linspace(0, 1, NZHI) if NZHI > 0 else np.array([])
    ])

    # Ensure arrays have correct lengths if PMLs cover entire dimension
    if len(xi_x) != Nx: xi_x = np.zeros(Nx) # Fallback if calculation failed
    if len(xi_y) != Ny: xi_y = np.zeros(Ny)
    if len(xi_z) != Nz: xi_z = np.zeros(Nz)


    # Create 3D tapering profile using meshgrid and maximum
    Xi_x_3d, Xi_y_3d, Xi_z_3d = np.meshgrid(xi_x, xi_y, xi_z, indexing='ij')
    Xi_combined = np.maximum(np.maximum(Xi_x_3d, Xi_y_3d), Xi_z_3d)

    return Xi_combined


def calculate_taper_factor(xi, amax, cmax, p, eta0):
    """
    Calculate linear taper factor based on normalized distance xi.
    Note: Ignores amax, cmax, p, eta0 as per original specific implementation.
    """
    f_val = np.zeros_like(xi, dtype=np.float64)
    mask = xi > 0
    if np.any(mask):
        f_val[mask] = xi[mask]  # Linear transition factor (0=inside, 1=edge)
    return f_val


def apply_pml_taper(eps_3d, eps_bg_sq, Nx, Ny, Nz, NPML, amax, cmax, p, eta0):
    """Apply PML tapering by blending towards background permittivity."""
    # Create normalized distance arrays
    Xi_dist = create_pml_distance_arrays(Nx, Ny, Nz, NPML)
    # Calculate the blend factor (linear ramp in this case)
    F_blend = calculate_taper_factor(Xi_dist, amax, cmax, p, eta0)
    # Apply linear blending: (1-F)*eps + F*eps_bg
    eps_3d_tapered = (1.0 - F_blend) * eps_3d + F_blend * eps_bg_sq
    return eps_3d_tapered


def generate_grid_coordinates(Nx, Ny, Nz, dx, dy, dz):
    """Generate 1D coordinate arrays for the grid cell centers."""
    # Center grid at 0
    xvals = (np.arange(Nx) - (Nx / 2.0 - 0.5)) * dx
    yvals = (np.arange(Ny) - (Ny / 2.0 - 0.5)) * dy
    zvals = (np.arange(Nz) - (Nz / 2.0 - 0.5)) * dz
    return xvals, yvals, zvals


def generate_subpixel_offsets(sub_n):
    """Generate normalized subpixel sampling offsets relative to cell center."""
    # Offsets range from -0.5 to +0.5, centered within sub-intervals
    if sub_n < 1: sub_n = 1 # Safety check
    return (np.arange(sub_n) + 0.5) / sub_n - 0.5


def create_shape_mask(contours, resolution, oversample=4):
    """
    Anti-aliased mask: rasterize at (resolution×oversample) then downsample.

    Args:
      contours: either
        - a 2-tuple (x_arr, y_arr) for one contour, or
        - a list of such tuples [(x0,y0), (x1,y1), …] (first = fill, rest = holes)
      resolution: desired final mask size
      oversample: how many times larger to rasterize before downsampling

    Returns:
      mask: float32 array, shape (resolution, resolution), values in [0,1]
    """
    # 1) normalize to list of (x,y)
    if isinstance(contours, tuple) and len(contours)==2:
        contours = [contours]
    elif not isinstance(contours, list):
        raise ValueError(f"Expected tuple or list, got {type(contours)}")

    # 2) make a high-res mask
    R = resolution * oversample
    mask_hi = np.zeros((R, R), dtype=np.float32)

    for idx, (x_c, y_c) in enumerate(contours):
        # scale & shift into [0..R)
        x_pix = (np.asarray(x_c) * oversample) + R//2
        y_pix = (np.asarray(y_c) * oversample) + R//2
        rr, cc = polygon(y_pix, x_pix, mask_hi.shape)
        if idx==0:
            mask_hi[rr,cc] = 1.0   # fill outer
        else:
            mask_hi[rr,cc] = 0.0   # carve hole

    # 3) downsample by simple block-average
    #    reshape to (resolution, oversample, resolution, oversample)
    mask_blocks = mask_hi.reshape(
        resolution, oversample,
        resolution, oversample
    )
    mask = mask_blocks.mean(axis=(1,3))

    return mask

def generate_circle_contour(radius, num_points=100):
    """Generates contour points for a circle centered at (0,0)."""
    thetas = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    x_contour = radius * np.cos(thetas)
    y_contour = radius * np.sin(thetas)
    return np.column_stack((x_contour, y_contour))

# =============================================================================
# Modified Epsilon Generation Functions with Consistent Return Signature
# Target Signature: (eps_3d_final, mask_xy, contour_physical, xvals, yvals, zvals)
# =============================================================================
def generate_grid_coordinates(Nx, Ny, Nz, dx, dy, dz):
    """Generate 1D coordinate arrays for the grid cell centers."""
    xvals = (np.arange(Nx) - (Nx / 2.0 - 0.5)) * dx
    yvals = (np.arange(Ny) - (Ny / 2.0 - 0.5)) * dy
    zvals = (np.arange(Nz) - (Nz / 2.0 - 0.5)) * dz
    return xvals, yvals, zvals

def generate_subpixel_offsets(sub_n):
    """Generate normalized subpixel sampling offsets relative to cell center."""
    if sub_n < 1:
        sub_n = 1
    return (np.arange(sub_n) + 0.5) / sub_n - 0.5

def create_circle_contour(radius, num_points=100):
    """Generates contour points for a circle centered at (0,0)."""
    thetas = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    x_contour = radius * np.cos(thetas)
    y_contour = radius * np.sin(thetas)
    return np.column_stack((x_contour, y_contour))

def apply_pml_taper(eps_3d, eps_bg_sq, Nx, Ny, Nz, NPML, amax, cmax, p, eta0):
    """
    Apply PML tapering by blending towards background permittivity.
    (Unchanged from original—assumes it’s already imported in your module.)
    """
    # [ … existing implementation of create_pml_distance_arrays and calculate_taper_factor … ]
    # For brevity, assume create_pml_distance_arrays and calculate_taper_factor
    # are already defined in the namespace exactly as before.
    Xi_dist = create_pml_distance_arrays(Nx, Ny, Nz, NPML)
    F_blend = calculate_taper_factor(Xi_dist, amax, cmax, p, eta0)
    return (1.0 - F_blend) * eps_3d + F_blend * eps_bg_sq

# ----- Refactored build_cyl_epsilon (no taper) -----
def build_cyl_epsilon(Nx, Ny, Nz, dx, dy, dz,
                      radius, n_bg, n_cyl_real, n_cyl_imag, sub_n=4):
    """
    Builds cylindrical epsilon (NO TAPER) and returns consistent output.

    Exactly the same signature and return shape as before, but vectorized on GPU if available.
    """
    print(f"Building cylinder (No Taper): R={radius:.2e}, sub_n={sub_n}")

    # 1) Compute constants
    eps_bg_sq = n_bg**2
    n_cyl_complex = n_cyl_real + 1j * n_cyl_imag
    eps_cyl_sq = n_cyl_complex**2

    # 2) Generate grid coordinates (on CPU)
    xvals_cpu, yvals_cpu, zvals_cpu = generate_grid_coordinates(Nx, Ny, Nz, dx, dy, dz)

    # 3) Push to GPU (or CPU if CuPy import fails)
    try:
        xp = cp
        xvals = cp.asarray(xvals_cpu)
        yvals = cp.asarray(yvals_cpu)
        # zvals_cpu is not needed beyond the return tuple
    except Exception:
        xp = np
        xvals = xvals_cpu
        yvals = yvals_cpu

    # 4) Build 2D meshgrid for XY sampling
    X, Y = xp.meshgrid(xvals, yvals, indexing='ij')  # shape = (Nx, Ny)

    # 5) Subpixel offsets (on CPU, then to GPU if available)
    offsets_cpu = generate_subpixel_offsets(sub_n)
    try:
        offsets = cp.asarray(offsets_cpu)
    except Exception:
        offsets = offsets_cpu

    # 6) Compute mask_xy in one shot:
    #    mask_xy[i,j] = fraction of subpixels inside circle of radius
    radius_phys = radius
    radius_sq = radius_phys**2  # radius is already in physical units

    # We will accumulate a boolean array of shape (Nx, Ny, sub_n, sub_n)
    # and then average along the last two axes.
    # Pre-allocate:
    if xp is cp:
        mask_xy_sub = cp.zeros((Nx, Ny, sub_n, sub_n), dtype=cp.float32)
    else:
        mask_xy_sub = np.zeros((Nx, Ny, sub_n, sub_n), dtype=np.float32)

    # For each subpixel offset, check (X+ox*dx, Y+oy*dy) inside circle
    for i, ox in enumerate(offsets):
        for j, oy in enumerate(offsets):
            sub_X = X + ox * dx
            sub_Y = Y + oy * dy
            dist_sq = sub_X**2 + sub_Y**2
            mask_xy_sub[:, :, i, j] = (dist_sq <= radius_sq).astype(xp.float32)

    # Average over subpixel grid
    mask_xy = xp.mean(mask_xy_sub, axis=(2, 3))  # shape = (Nx, Ny)

    # 7) Build full 3D eps_3d array (constant along z for a cylinder)
    #    eps_3d[i,j,k] = mask_xy[i,j] * eps_cyl_sq + (1 - mask_xy[i,j]) * eps_bg_sq
    if xp is cp:
        eps_3d = mask_xy[:, :, None] * eps_cyl_sq + (1.0 - mask_xy[:, :, None]) * eps_bg_sq
        # Move back to CPU for return
        eps_3d = cp.asnumpy(eps_3d)
        mask_xy_cpu = cp.asnumpy(mask_xy)
    else:
        eps_3d = mask_xy[:, :, None] * eps_cyl_sq + (1.0 - mask_xy[:, :, None]) * eps_bg_sq
        mask_xy_cpu = mask_xy

    # 8) Generate physical contour (circle) in CPU coordinates
    contour_physical = generate_circle_contour(radius_phys, num_points=max(100, Nx))

    # 9) Return exactly as before
    return eps_3d, mask_xy_cpu, contour_physical, xvals_cpu, yvals_cpu, zvals_cpu


# ----- Refactored build_cyl_epsilon_tapered -----
def build_cyl_epsilon_tapered(Nx, Ny, Nz, dx, dy, dz,
                              radius, n_bg, n_cyl_real, n_cyl_imag, NPML,
                              sub_n=4, amax=3.0, cmax=1.0, p=2.0, eta0=377.0):
    """
    Builds TAPERED cylindrical epsilon and returns consistent output.

    Exactly same signature and return values as before, but vectorized + GPU‐accelerated.
    """
    print(f"Building Tapered Cylinder: R={radius:.2e}, sub_n={sub_n}")

    # 1) Compute constants
    eps_bg_sq = n_bg**2
    n_cyl_complex = n_cyl_real + 1j * n_cyl_imag
    eps_cyl_sq = n_cyl_complex**2

    # 2) Generate grid coordinates (CPU)
    xvals_cpu, yvals_cpu, zvals_cpu = generate_grid_coordinates(Nx, Ny, Nz, dx, dy, dz)

    # 3) Push to GPU if available
    try:
        xp = cp
        xvals = cp.asarray(xvals_cpu)
        yvals = cp.asarray(yvals_cpu)
    except Exception:
        xp = np
        xvals = xvals_cpu
        yvals = yvals_cpu

    # 4) Build 2D meshgrid for XY
    X, Y = xp.meshgrid(xvals, yvals, indexing='ij')  # shape = (Nx, Ny)

    # 5) Subpixel offsets
    offsets_cpu = generate_subpixel_offsets(sub_n)
    try:
        offsets = cp.asarray(offsets_cpu)
    except Exception:
        offsets = offsets_cpu

    radius_phys = radius
    radius_sq = radius_phys**2

    # 6) Compute mask_xy (same as in non‐tapered version)
    if xp is cp:
        mask_xy_sub = cp.zeros((Nx, Ny, sub_n, sub_n), dtype=cp.float32)
    else:
        mask_xy_sub = np.zeros((Nx, Ny, sub_n, sub_n), dtype=np.float32)

    for i, ox in enumerate(offsets):
        for j, oy in enumerate(offsets):
            sub_X = X + ox * dx
            sub_Y = Y + oy * dy
            dist_sq = sub_X**2 + sub_Y**2
            mask_xy_sub[:, :, i, j] = (dist_sq <= radius_sq).astype(xp.float32)

    mask_xy = xp.mean(mask_xy_sub, axis=(2, 3))  # shape = (Nx, Ny)

    # 7) Build untapered 3D epsilon (constant in z)
    if xp is cp:
        eps_3d_untapered = mask_xy[:, :, None] * eps_cyl_sq + (1.0 - mask_xy[:, :, None]) * eps_bg_sq
    else:
        eps_3d_untapered = mask_xy[:, :, None] * eps_cyl_sq + (1.0 - mask_xy[:, :, None]) * eps_bg_sq

    # 8) Apply PML taper along all three dimensions
    #    (apply_pml_taper is assumed to be exactly as before, taking a NumPy array)
    if xp is cp:
        # Move untapered to CPU for the existing apply_pml_taper (which works on NumPy)
        eps_3d_unt_cpu = cp.asnumpy(eps_3d_untapered)
        tapered_cpu = apply_pml_taper(eps_3d_unt_cpu, eps_bg_sq, Nx, Ny, Nz, NPML, amax, cmax, p, eta0)
        eps_3d_final = tapered_cpu
        mask_xy_cpu = cp.asnumpy(mask_xy)
    else:
        eps_3d_final = apply_pml_taper(eps_3d_untapered, eps_bg_sq, Nx, Ny, Nz, NPML, amax, cmax, p, eta0)
        mask_xy_cpu = mask_xy

    # 9) Generate physical contour (circle) in CPU coords
    contour_physical = generate_circle_contour(radius_phys, num_points=max(100, Nx))

    # 10) Return
    return eps_3d_final, mask_xy_cpu, contour_physical, xvals_cpu, yvals_cpu, zvals_cpu
#     # Return consistent tuple (eps_3d is NOT tapered here)
#     return eps_3d, mask_xy, contour_physical, xvals, yvals, zvals
def build_sphere_epsilon(Nx, Ny, Nz, dx, dy, dz,
                                    radius, n_bg, n_sphere_real, n_sphere_imag, sub_n=4):
    """
    Builds spherical epsilon (NO TAPER) using vectorization and GPU acceleration.
    Radius is expected in PIXEL units.
    Contour is returned in PHYSICAL units.
    """
    print(f"Building Sphere: R_pixels={radius:.2f}, sub_n={sub_n}")
    
    # Import here to make dependency optional
    try:
        import cupy as cp
        use_gpu = True
    except ImportError:
        import numpy as cp
        use_gpu = False
    
    # Constants
    eps_bg_sq = n_bg**2
    n_sphere_complex = n_sphere_real + 1j * n_sphere_imag
    eps_sphere_sq = n_sphere_complex**2
    
    # Initialize arrays
    if use_gpu:
        eps_3d = cp.full((Nx, Ny, Nz), eps_bg_sq, dtype=cp.complex128)
        mask_xy = cp.zeros((Nx, Ny), dtype=cp.float32)
    else:
        eps_3d = np.full((Nx, Ny, Nz), eps_bg_sq, dtype=np.complex128)
        mask_xy = np.zeros((Nx, Ny), dtype=np.float32)
    
    # Generate grid coordinates
    xvals_phys = (np.arange(Nx) - Nx/2 + 0.5) * dx
    yvals_phys = (np.arange(Ny) - Ny/2 + 0.5) * dy
    zvals_phys = (np.arange(Nz) - Nz/2 + 0.5) * dz
    
    # Prepare subpixel offsets
    offsets = np.linspace(-0.5 + 0.5/sub_n, 0.5 - 0.5/sub_n, sub_n)
    
    # Convert to device arrays if using GPU
    if use_gpu:
        xvals_phys_d = cp.asarray(xvals_phys)
        yvals_phys_d = cp.asarray(yvals_phys)
        zvals_phys_d = cp.asarray(zvals_phys)
        offsets_d = cp.asarray(offsets)
    else:
        xvals_phys_d = xvals_phys
        yvals_phys_d = yvals_phys
        zvals_phys_d = zvals_phys
        offsets_d = offsets
    
    # Create meshgrid of coordinates
    X, Y = cp.meshgrid(xvals_phys_d, yvals_phys_d, indexing='ij')
    
    # Physical radius and its square
    radius_phys = radius * dx
    radius_phys_sq = radius_phys**2
    
    # Calculate XY mask using vectorization
    mask_xy_temp = cp.zeros((Nx, Ny, sub_n, sub_n), dtype=cp.float32)
    for i, ox in enumerate(offsets_d):
        for j, oy in enumerate(offsets_d):
            sub_X = X + ox * dx
            sub_Y = Y + oy * dy
            dist_sq = sub_X**2 + sub_Y**2
            mask_xy_temp[:, :, i, j] = (dist_sq <= radius_phys_sq).astype(cp.float32)
    
    # Average over subpixels for XY mask
    mask_xy = cp.mean(mask_xy_temp, axis=(2, 3))
    
    # Calculate 3D epsilon using vectorization
    for k, z in enumerate(zvals_phys_d):
        # Skip cells far outside sphere for efficiency
        cell_half_diag_sq = (dx/2)**2 + (dy/2)**2 + (dz/2)**2
        max_dist_sq = (radius_phys + cp.sqrt(cell_half_diag_sq))**2
        
        # Initialize temporary array for this z-slice
        in_count_3d = cp.zeros((Nx, Ny, sub_n, sub_n, sub_n), dtype=cp.float32)
        
        # Process only if this z-plane potentially intersects with the sphere
        if abs(z) <= radius_phys + cp.sqrt(cell_half_diag_sq):
            for i, ox in enumerate(offsets_d):
                for j, oy in enumerate(offsets_d):
                    for l, oz in enumerate(offsets_d):
                        sub_X = X + ox * dx
                        sub_Y = Y + oy * dy
                        sub_Z = z + oz * dz
                        dist_sq = sub_X**2 + sub_Y**2 + sub_Z**2
                        in_count_3d[:, :, i, j, l] = (dist_sq <= radius_phys_sq).astype(cp.float32)
            
            # Calculate fraction inside sphere for each cell
            frac_3d = cp.mean(in_count_3d, axis=(2, 3, 4))
            
            # Update epsilon values using the fraction
            update_mask = (frac_3d > 0)
            eps_3d[:, :, k] = cp.where(update_mask, 
                                       frac_3d * eps_sphere_sq + (1.0 - frac_3d) * eps_bg_sq,
                                       eps_3d[:, :, k])
    
    # Generate physical contour (circle representing z=0 cross-section in PHYSICAL units)
    t = np.linspace(0, 2*np.pi, max(100, Nx), endpoint=False)
    contour_physical = np.stack([radius_phys * np.cos(t), radius_phys * np.sin(t)], axis=1)
    
    # Transfer back to CPU if on GPU
    if use_gpu:
        eps_3d = cp.asnumpy(eps_3d)
        mask_xy = cp.asnumpy(mask_xy)
    
    # Return consistent tuple (eps_3d is NOT tapered here)
    return eps_3d, mask_xy, contour_physical, xvals_phys, yvals_phys, zvals_phys

# def build_sphere_epsilon(Nx, Ny, Nz, dx, dy, dz,
#                          radius, n_bg, n_sphere_real, n_sphere_imag, sub_n=4):
#     """
#     Builds spherical epsilon (NO TAPER) and returns consistent output.
#     Radius is expected in PIXEL units.
#     Contour is returned in PHYSICAL units.
#     """
#     print(f"Building Sphere: R_pixels={radius:.2f}, sub_n={sub_n}")
#     eps_bg_sq = n_bg**2
#     n_sphere_complex = n_sphere_real + 1j * n_sphere_imag
#     eps_sphere_sq = n_sphere_complex**2

#     eps_3d = eps_bg_sq * np.ones((Nx, Ny, Nz), dtype=np.complex128)
#     mask_xy = np.zeros((Nx, Ny), dtype=np.float32) # XY mask at z=0

#     xvals_phys, yvals_phys, zvals_phys = generate_grid_coordinates(Nx, Ny, Nz, dx, dy, dz)
#     radius_phys = radius * dx # Convert pixel radius to physical radius for checks
#     radius_phys_sq = radius_phys**2
#     offsets_norm = generate_subpixel_offsets(sub_n)
#     num_sub_samples_xy = sub_n**2
#     num_sub_samples_3d = sub_n**3

#     for i, cx in enumerate(tqdm(xvals_phys, desc="Build Sphere", leave=False)):
#         for j, cy in enumerate(yvals_phys):
#             inside_count_xy = 0
#             # Check if this XY is even within the sphere's max physical radius
#             if cx**2 + cy**2 <= radius_phys_sq:
#                 for ox_norm in offsets_norm:
#                     sub_x = cx + ox_norm * dx
#                     for oy_norm in offsets_norm:
#                         sub_y = cy + oy_norm * dy
#                         if sub_x**2 + sub_y**2 <= radius_phys_sq: # check vs physical radius sq
#                             inside_count_xy += 1
#             frac_xy = inside_count_xy / num_sub_samples_xy
#             mask_xy[i, j] = frac_xy

#             for k, cz in enumerate(zvals_phys):
#                 cell_half_diag_sq = (dx/2)**2 + (dy/2)**2 + (dz/2)**2
#                 dist_sq_cell_center = cx**2 + cy**2 + cz**2
#                 if dist_sq_cell_center > (radius_phys + np.sqrt(cell_half_diag_sq))**2:
#                     continue

#                 inside_count_3d = 0
#                 for ox_norm in offsets_norm:
#                     sub_x = cx + ox_norm * dx
#                     for oy_norm in offsets_norm:
#                         sub_y = cy + oy_norm * dy
#                         for oz_norm in offsets_norm:
#                             sub_z = cz + oz_norm * dz
#                             if sub_x**2 + sub_y**2 + sub_z**2 <= radius_phys_sq: # check vs physical radius sq
#                                 inside_count_3d += 1

#                 frac_3d = inside_count_3d / num_sub_samples_3d
#                 if frac_3d > 0:
#                     eps_3d[i, j, k] = frac_3d * eps_sphere_sq + (1.0 - frac_3d) * eps_bg_sq

#     # Generate physical contour (circle representing z=0 cross-section in PHYSICAL units)
#     # Pass the PHYSICAL radius here
#     contour_physical = generate_circle_contour(radius_phys, num_points=max(100, Nx))

#     # Return consistent tuple (eps_3d is NOT tapered here)
#     # Return PHYSICAL coordinates
#     return eps_3d, mask_xy, contour_physical, xvals_phys, yvals_phys, zvals_phys

def create_uniform_z_epsilon_from_shape(
    shape_fn, shape_params,
    Nx, Ny, Nz,
    dx, dy, dz,
    n_bg, n_obj_real, n_obj_imag,
    NPML,
    target_radius,
    sub_n=8,
    amax=3.0, cmax=1.0, p=2.0,
    eta0=377.0
):
    """
    Create a permittivity distribution from an analytic shape function, extruded in Z.
    Now robustly handles shape_fn that returns either:
      - a 2-tuple (x_contour, y_contour), or
      - a list of 2-tuples [(x0,y0), (x1,y1), ...] for outer + holes.
    """
    # 1) get raw contour(s)
    raw = shape_fn(**shape_params)
    if isinstance(raw, tuple) and len(raw) == 2:
        contours = [raw]
    elif isinstance(raw, list) and all(isinstance(c, tuple) and len(c)==2 for c in raw):
        contours = raw
    else:
        raise ValueError(f"{shape_fn.__name__} must return (x,y) or list of (x,y) tuples")

    # 2) rasterize into mask (with holes)
    resolution = max(Nx, Ny)
    mask = create_shape_mask(contours, resolution)

    # 3) check for emptiness
    ys, xs = np.where(mask == 1)
    if xs.size == 0:
        raise ValueError(
            f"Rasterized mask is empty! "
            f"Contours extent = {[ (c[0].min(),c[0].max(),c[1].min(),c[1].max()) for c in contours ]}, "
            f"resolution = {resolution}"
        )

    # 4) compute center and scale factor (pixels → target_radius)
    com_row, com_col = center_of_mass(mask)
    max_dist = np.sqrt(np.max((xs - com_col)**2 + (ys - com_row)**2))
    scale_px = target_radius / max_dist

    # 5) build the 3D epsilon with subpixel sampling
    eps_bg_sq = n_bg**2
    obj_sq   = (n_obj_real + 1j*n_obj_imag)**2
    eps_3d   = eps_bg_sq * np.ones((Nx, Ny, Nz), dtype=np.complex128)

    xvals = (np.arange(Nx) - Nx/2 + 0.5)*dx
    yvals = (np.arange(Ny) - Ny/2 + 0.5)*dy
    zvals = (np.arange(Nz) - Nz/2 + 0.5)*dz

    offsets = (np.arange(sub_n)+0.5)/sub_n - 0.5
    for i, xv in enumerate(xvals):
        for j, yv in enumerate(yvals):
            frac = 0.0
            for ox in offsets:
                for oy in offsets:
                    mask_x = com_col + (xv + ox*dx)/(dx*scale_px)
                    mask_y = com_row - (yv + oy*dy)/(dy*scale_px)
                    frac += bilinear_interp(mask, mask_x, mask_y)
            frac /= sub_n**2
            if frac>0:
                eps_3d[i,j,:] = frac*obj_sq + (1-frac)*eps_bg_sq

    # 6) apply your PML taper (unchanged)
    eps_tapered = apply_pml_taper(eps_3d, eps_bg_sq, Nx, Ny, Nz,
                                  NPML, amax, cmax, p, eta0)

    # 7) for plotting or return, build a single “physical” contour (just the outer, scaled)
    outer = contours[0]
    phys_outer = (
      (np.asarray(outer[0]) - com_col)*dx*scale_px,
      (np.asarray(outer[1]) - com_row)*dy*scale_px
    )

    return eps_tapered, mask, phys_outer, xvals, yvals, zvals

def build_mask_epsilon_tapered_from_path(mask_path, Nx, Ny, Nz,
                                         dx, dy, dz,
                                         n_bg, n_obj_real, n_obj_imag,
                                         NPML, sub_n=7, amax=3.0, cmax=1.0,
                                         p=2.0, eta0=377.0, threshold=0.65,
                                         target_radius=0.80e-6): # Physical radius
    """
    Builds TAPERED epsilon from image mask file. Returns consistent output.
    """
    print(f"Building Tapered Epsilon from Mask: {os.path.basename(mask_path)}, target_R={target_radius:.2e}, sub_n={sub_n}")
    # Load and process mask
    try:
        mask_gray = io.imread(mask_path, as_gray=True)
    except FileNotFoundError: raise FileNotFoundError(f"Mask file not found: {mask_path}")
    if mask_gray is None or mask_gray.size == 0: raise ValueError(f"Could not load mask: {mask_path}")
    # Normalize if needed
    if mask_gray.dtype != np.float32 and mask_gray.dtype != np.float64:
        max_val = np.max(mask_gray)
        mask_gray = mask_gray.astype(np.float32) / max_val if max_val > 0 else mask_gray.astype(np.float32)

    # Binarize mask
    mask_binary = (mask_gray > threshold).astype(np.float32)
    mask_binary_uint8 = (mask_gray > threshold).astype(np.uint8) # For findContours

    if np.sum(mask_binary) == 0: raise ValueError("No object found in mask after thresholding.")

    # Find center of mass and scale factor (maps physical units to mask pixels)
    com_row, com_col = center_of_mass(mask_binary)
    ys_obj, xs_obj = np.where(mask_binary == 1)
    max_dist_pixels = np.sqrt(np.max((xs_obj - com_col)**2 + (ys_obj - com_row)**2))
    if max_dist_pixels < 1e-12: raise ValueError("Degenerate shape in mask.")
    scale_factor = target_radius / max_dist_pixels # meters / pixel

    # Extract contour from binary mask and scale to physical units
    contours_cv, _ = cv2.findContours(mask_binary_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_cv: raise ValueError("Could not find contours in binary mask.")
    largest_contour = max(contours_cv, key=cv2.contourArea).squeeze() # Shape (N, 2) in pixel coords [col, row]
    # Center contour at (0,0) in pixel coords, then scale to physical meters
    contour_physical = (largest_contour - np.array([com_col, com_row])) * scale_factor # meters
    # Swap columns if needed to get (x, y) order
    if largest_contour.shape[1] == 2: # Ensure it's (N,2)
         contour_physical = contour_physical[:, [0, 1]] # Assuming findContours gives x, y (col, row)? Check OpenCV docs. Often it's (col, row).
         # Let's assume OpenCV gives (col, row), so contour_physical columns are (x, y)
         # Apply y-axis inversion consistent with other functions? Physical should be standard Cartesian.
         # contour_physical[:, 1] *= -1 # Optional: If mask y-axis was inverted relative to simulation coords

    # Build epsilon using subpixel interpolation and generate XY mask
    eps_bg_sq = n_bg**2
    n_obj = n_obj_real + 1j * n_obj_imag
    eps_obj_sq = n_obj**2
    eps_3d_untapered = eps_bg_sq * np.ones((Nx, Ny, Nz), dtype=np.complex128)
    mask_xy = np.zeros((Nx, Ny), dtype=np.float32)

    xvals, yvals, zvals = generate_grid_coordinates(Nx, Ny, Nz, dx, dy, dz)
    offsets_norm = generate_subpixel_offsets(sub_n)

    for i, phys_x in enumerate(tqdm(xvals, desc="Build from Mask", leave=False)):
        for j, phys_y in enumerate(yvals):
            inside_fraction_sum = 0.0
            for ox_norm in offsets_norm:
                sub_phys_x = phys_x + ox_norm * dx
                for oy_norm in offsets_norm:
                    sub_phys_y = phys_y + oy_norm * dy
                    # Convert physical coords to source mask coords for interpolation
                    img_x = com_col + (sub_phys_x / scale_factor)
                    img_y = com_row - (sub_phys_y / scale_factor) # Inverted y relative to COM row
                    inside_fraction_sum += bilinear_interp(mask_binary, img_x, img_y)

            avg_frac = inside_fraction_sum / (sub_n**2)
            mask_xy[i, j] = avg_frac

            if avg_frac > 0:
                eps_3d_untapered[i, j, :] = avg_frac * eps_obj_sq + (1.0 - avg_frac) * eps_bg_sq

    # Apply PML tapering (using the distinct method from original)
    NXLO, NXHI, NYLO, NYHI, NZLO, NZHI = NPML
    xi_x = np.zeros(Nx); xi_y = np.zeros(Ny); xi_z = np.zeros(Nz)
    if NXLO > 0: xi_x[:NXLO] = np.linspace(1, 0, NXLO)
    if NXHI > 0: xi_x[Nx-NXHI:] = np.linspace(0, 1, NXHI)
    if NYLO > 0: xi_y[:NYLO] = np.linspace(1, 0, NYLO)
    if NYHI > 0: xi_y[Ny-NYHI:] = np.linspace(0, 1, NYHI)
    if NZLO > 0: xi_z[:NZLO] = np.linspace(1, 0, NZLO)
    if NZHI > 0: xi_z[Nz-NZHI:] = np.linspace(0, 1, NZHI)
    Xi_x_3d, Xi_y_3d, _ = np.meshgrid(xi_x, xi_y, np.arange(Nz), indexing='ij')
    Xi_z_3d = np.zeros((Nx, Ny, Nz));
    for z_idx in range(Nz): Xi_z_3d[:, :, z_idx] = xi_z[z_idx]
    Xi_combined = np.maximum(np.maximum(Xi_x_3d, Xi_y_3d), Xi_z_3d)
    F_blend = calculate_taper_factor(Xi_combined, amax, cmax, p, eta0)
    eps_3d_final = (1.0 - F_blend) * eps_3d_untapered + F_blend * eps_bg_sq

    return eps_3d_final, mask_xy, contour_physical, xvals, yvals, zvals


def create_epsilon_from_shape(shape_fn, shape_params,
                              Nx, Ny, Nz,
                              dx, dy, dz,
                              n_bg, n_obj_real, n_obj_imag,
                              NPML, sub_n=16, amax=3.0, cmax=1.0,
                              p=2.0, eta0=377.0, target_radius=1.5e-6): # Physical Radius
    """
    Creates TAPERED epsilon from an analytic shape function, extruded uniformly in Z.
    Uses rasterization + subpixel interpolation. Returns consistent output.
    NOTE: Assumes target_radius is PHYSICAL (meters), but shape_params might be pixels.
          Requires careful unit handling in shape_fn and scaling logic.
    """
    print(f"Building Uniform Z Shape (Alt): fn={shape_fn.__name__}, target_R={target_radius:.2e}, sub_n={sub_n}")
    # Step 1: Generate contour (assume pixels relative to center from shape_fn)
    x_contour_pix, y_contour_pix = shape_fn(**shape_params)
    resolution = max(Nx, Ny)

    # Step 2: Rasterize using skimage
    mask_raster = create_shape_mask(x_contour_pix, y_contour_pix, resolution)

    # Step 3: Calculate COM (pixels) and scaling factor (meters/pixel)
    com_row, com_col = center_of_mass(mask_raster)
    ys_obj, xs_obj = np.where(mask_raster == 1)
    if xs_obj.size == 0: raise ValueError("Rasterized mask is empty.")
    max_dist_pixels = np.sqrt(np.max((xs_obj - com_col)**2 + (ys_obj - com_row)**2))
    if max_dist_pixels < 1e-12: raise ValueError("Degenerate shape after rasterization.")
    scale_factor = target_radius / max_dist_pixels # meters / pixel

    # Step 4: Generate physical contour by scaling original pixel contour
    contour_physical = (np.column_stack((x_contour_pix, y_contour_pix)) - np.array([com_col, com_row])) * scale_factor # meters

    # Step 5: Build epsilon and XY mask
    eps_bg_sq = n_bg**2
    eps_obj_sq = (n_obj_real + 1j * n_obj_imag)**2
    eps_3d_untapered = eps_bg_sq * np.ones((Nx, Ny, Nz), dtype=np.complex128)
    mask_xy = np.zeros((Nx, Ny), dtype=np.float32)

    xvals, yvals, zvals = generate_grid_coordinates(Nx, Ny, Nz, dx, dy, dz)
    offsets_norm = generate_subpixel_offsets(sub_n)
    inv_scale = 1.0 / scale_factor if scale_factor != 0 else 0 # pixels / meter

    for i, phys_x in enumerate(tqdm(xvals, desc="Build Shape (Alt)", leave=False)):
        for j, phys_y in enumerate(yvals):
            inside_fraction_sum = 0.0
            for ox_norm in offsets_norm:
                sub_phys_x = phys_x + ox_norm * dx
                for oy_norm in offsets_norm:
                    sub_phys_y = phys_y + oy_norm * dy
                    # Original coordinate transformation - needs unit verification
                    img_x = com_col + inv_scale * (sub_phys_x) / dx
                    img_y = com_row - inv_scale * (sub_phys_y) / dy # Inverted y
                    inside_fraction_sum += bilinear_interp(mask_raster, img_x, img_y)

            avg_frac = inside_fraction_sum / (sub_n**2)
            mask_xy[i, j] = avg_frac

            if avg_frac > 0:
                eps_3d_untapered[i, j, :] = avg_frac * eps_obj_sq + (1.0 - avg_frac) * eps_bg_sq

    # Step 6: Apply PML tapering
    eps_3d_final = apply_pml_taper(eps_3d_untapered, eps_bg_sq, Nx, Ny, Nz, NPML, amax, cmax, p, eta0)

    # Return consistent tuple
    return eps_3d_final, mask_xy, contour_physical, xvals, yvals, zvals


def create_filled_z_epsilon_from_shape(
    shape_fn,
    shape_params,
    Nx, Ny, Nz,
    dx, dy, dz,
    n_bg, n_obj_real, n_obj_imag,
    NPML,
    target_radius, # Assumed PIXELS based on original context
    sub_n=4,
    amax=3.0, cmax=1.0, p=2.0,
    eta0=377.0
):
    """
    Creates TAPERED epsilon from analytic shape, rasterizes with OpenCV, fills
    uniformly in Z, and returns consistent output.
    NOTE: Assumes target_radius and shape_params use PIXEL units.
    """
    print(f"Building Filled Z Shape (OpenCV): fn={shape_fn.__name__}, target_px_R={target_radius:.1f}, sub_n={sub_n}")
    # Step 1: Generate 2D contour (pixel units relative to center)
    x_contour_pix, y_contour_pix = shape_fn(**shape_params)
    resolution = max(Nx, Ny)

    # Step 2: Convert contour to 2D binary mask using OpenCV
    mask_cv2 = np.zeros((resolution, resolution), dtype=np.uint8)
    pts_cv2 = np.round(np.column_stack((x_contour_pix + resolution // 2,
                                        y_contour_pix + resolution // 2))).astype(np.int32)
    try:
        cv2.fillPoly(mask_cv2, [pts_cv2], 1)
    except Exception as e: raise ValueError(f"OpenCV fillPoly failed: {e}.")
    mask_raster = mask_cv2.astype(np.float32) # Convert to float

    # Step 3: Compute COM and scale factor (pixels)
    com_row, com_col = center_of_mass(mask_raster)
    y_idx, x_idx = np.where(mask_raster == 1)
    if x_idx.size == 0: raise ValueError("Rasterized mask (OpenCV) is empty.")
    max_dist_pixels = np.sqrt(np.max((x_idx - com_col)**2 + (y_idx - com_row)**2))
    if max_dist_pixels < 1e-9: scale_factor = 1.0
    else: scale_factor = target_radius / max_dist_pixels # pixels/pixels

    # Step 4: Generate physical contour by scaling original pixel contour
    contour_physical = (np.column_stack((x_contour_pix, y_contour_pix)) - np.array([com_col, com_row])) * (dx * scale_factor) # meters

    # Step 5: Prepare 3D permittivity array and XY mask
    n_bg_sq = n_bg**2
    n_obj_sq = (n_obj_real + 1j * n_obj_imag)**2
    eps_3d_untapered = n_bg_sq * np.ones((Nx, Ny, Nz), dtype=np.complex128)
    mask_xy = np.zeros((Nx, Ny), dtype=np.float32)

    xvals, yvals, zvals = generate_grid_coordinates(Nx, Ny, Nz, dx, dy, dz)
    offsets_norm = generate_subpixel_offsets(sub_n)

    # Fill shape in XY using subpixel averaging
    for ix, phys_x in enumerate(tqdm(xvals, desc="Build Filled Z (OpenCV)", leave=False)):
        for iy, phys_y in enumerate(yvals):
            inside_fraction_sum = 0.0
            for ox_norm in offsets_norm:
                sub_phys_x = phys_x + ox_norm * dx
                for oy_norm in offsets_norm:
                    sub_phys_y = phys_y + oy_norm * dy
                    # Convert physical coords to intermediate mask coords
                    img_x = com_col + (sub_phys_x) / (dx * scale_factor)
                    img_y = com_row - (sub_phys_y) / (dy * scale_factor) # Inverted y
                    inside_fraction_sum += bilinear_interp(mask_raster, img_x, img_y)

            avg_frac_xy = inside_fraction_sum / (sub_n**2)
            mask_xy[ix, iy] = avg_frac_xy # Store fraction for mask output

            # Assign permittivity uniformly in z
            if avg_frac_xy > 0:
                local_eps = avg_frac_xy * n_obj_sq + (1.0 - avg_frac_xy) * n_bg_sq
                eps_3d_untapered[ix, iy, :] = local_eps

    # Step 6: Apply PML tapering
    eps_3d_final = apply_pml_taper(eps_3d_untapered, n_bg_sq, Nx, Ny, Nz, NPML, amax, cmax, p, eta0)

    # Return consistent tuple (discarding intermediate mask/contours)
    return eps_3d_final, mask_xy, contour_physical, xvals, yvals, zvals

