"""
Multi-Fiber BEM Solver
Boundary Element Method solver for electromagnetic scattering from fiber arrays.
Uses wavelet-based geometry from geometry.py module.
"""

import numpy as np
import gc
from scipy.special import hankel1 as scipy_hankel1
from tqdm import tqdm

# Configuration imports
from config import GeometryConfig, BemConfig, WaveletConfig

# Geometry imports
from geometry import (
    FastCodec, Distribution, CompactFiber,
    BEMGeometry, LayoutGenerator, GeometryFactory
)

# ==============================================================================
#  GPU BACKEND SELECTION
# ==============================================================================
try:
    import cupy as cp
    test_arr = cp.array([1.0])
    _ = test_arr + 1.0
    xp = cp
    use_gpu = True
    print(f"BEM Backend: GPU ({cp.cuda.Device()})")
except Exception as e:
    xp = np
    use_gpu = False
    print(f"BEM Backend: CPU (NumPy) - {e}")


def hankel1_backend(nu, z):
    """
    Wrapper to handle Hankel functions on GPU or CPU.
    SciPy's hankel1 is CPU-only, so we transfer data for GPU.
    """
    if use_gpu and hasattr(z, 'get'):
        z_np = z.get()
        result_np = scipy_hankel1(nu, z_np)
        return xp.asarray(result_np)
    else:
        return scipy_hankel1(nu, z)


# ==============================================================================
#  GEOMETRY INTERFACE (Backward Compatibility Layer)
# ==============================================================================
def get_shape_points(center_x, center_y, radius, num_points, shape_type='circle'):
    """
    Legacy interface: Generate boundary points using wavelet geometry.
    Maintains backward compatibility with original API.
    
    Returns:
        points: (N, 2) boundary coordinates
        normals: (N, 2) outward normal vectors
        ds: (N,) arc length elements
    """
    # Map legacy shape types to wavelet shapes
    shape_mapping = {
        'circle': 'circular',
        'ellipse': 'ellipse',
        'rounded_square': 'square',
        'trilobal': 'trilobal',
        'dog_bone': 'dog_bone',
        'scalloped': 'scalloped'
    }
    
    wavelet_shape = shape_mapping.get(shape_type, 'circular')
    
    # Create codec and fiber
    codec = FastCodec(n_coeffs=WaveletConfig.N_COEFFS)
    wavelets = codec.encode(wavelet_shape, WaveletConfig.SHAPE_PARAMS)
    
    fiber = CompactFiber(
        x=center_x,
        y=center_y,
        scale=radius,
        rotation=0.0,
        wavelets=wavelets
    )
    
    # Get boundary from BEM geometry interface
    bem_geom = BEMGeometry(codec)
    points, normals, ds = bem_geom.get_boundary_points(fiber, num_points)
    
    return points, normals, ds


def get_shape_points_from_fiber(fiber: CompactFiber, codec: FastCodec, num_points: int = 200):
    """
    Generate boundary points from a CompactFiber object.
    
    Args:
        fiber: CompactFiber instance
        codec: FastCodec for wavelet decoding
        num_points: Number of boundary points
    
    Returns:
        points: (N, 2) boundary coordinates
        normals: (N, 2) outward normal vectors
        ds: (N,) arc length elements
    """
    bem_geom = BEMGeometry(codec)
    return bem_geom.get_boundary_points(fiber, num_points)


# ==============================================================================
#  BEM SOLVER CORE
# ==============================================================================
def build_bem_matrix(k, pts, normals, ds):
    """
    Constructs the BEM interaction matrix for the system.
    Handles both scalar k and batched k (3D tensor).
    
    Args:
        k: Wavenumber (scalar or 1D array for batching)
        pts: (N, 2) boundary points
        normals: (N, 2) normal vectors
        ds: (N,) arc length elements
    
    Returns:
        G_mat: Green's function matrix
        H_mat: Normal derivative matrix
    """
    x = pts[:, 0]
    y = pts[:, 1]
    
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    r = xp.sqrt(dx**2 + dy**2)
    
    # Batched operation: k is (B, 1, 1), r is (N, N) -> z_arg is (B, N, N)
    z_arg = k * r
    
    # Hankel functions
    H0 = hankel1_backend(0, z_arg)
    H1 = hankel1_backend(1, z_arg)
    
    const_G = 1j / 4.0
    G = const_G * H0
    
    nx = normals[:, 0]
    ny = normals[:, 1]
    dot_val = dx * nx[None, :] + dy * ny[None, :]
    
    # Avoid division by zero on diagonal
    dGdn = (1j / 4.0) * (-k) * H1 * (dot_val / (r + 1e-12))
    
    # Diagonal term approximation for singular kernel
    gamma = 0.5772156649
    diag_G = (1j/4.0) * ds * (1 + 1j*(2/np.pi)*(xp.log(k*ds/4.0) + gamma - 1))
    
    G_mat = G * ds[None, :]
    H_mat = dGdn * ds[None, :]
    
    # Apply diagonal corrections
    if G_mat.ndim == 3:
        B_dim = G_mat.shape[0]
        N_dim = G_mat.shape[1]
        diag_vals = diag_G.reshape(B_dim, N_dim)
        rows, cols = xp.diag_indices(N_dim)
        G_mat[:, rows, cols] = diag_vals
        H_mat[:, rows, cols] = 0.0
    else:
        xp.fill_diagonal(G_mat, diag_G)
        xp.fill_diagonal(H_mat, 0.0)
    
    return G_mat, H_mat


def solve_bem(k_ext, centers, radii, incident_angle_rad, shape='circle', 
              num_nodes=200, pol='TM', distribution=None, codec=None):
    """
    Solves the electromagnetic scattering problem using BEM.
    
    Args:
        k_ext: External wavenumber (scalar or array for batching)
        centers: List of (x, y) center coordinates
        radii: List of fiber radii
        incident_angle_rad: Incident angle in radians
        shape: Shape type string (for backward compatibility)
        num_nodes: Number of boundary elements per fiber
        pol: Polarization ('TM' or 'TE')
        distribution: Optional Distribution object (overrides centers/radii)
        codec: Optional FastCodec (required if distribution is provided)
    
    Returns:
        (sol_u, sol_q): Surface field and normal derivative
        geoms: List of geometry dictionaries
    """
    # Convert inputs to backend arrays
    k_ext = xp.asarray(k_ext)
    incident_angle_rad = xp.asarray(incident_angle_rad)
    
    # Build geometry from Distribution or legacy parameters
    if distribution is not None and codec is not None:
        bem_geom = BEMGeometry(codec)
        pts_global, norms_global, ds_global, geoms = bem_geom.get_multi_fiber_boundary(
            distribution.fibers, num_nodes
        )
        n_fibers = len(distribution.fibers)
    else:
        # Legacy mode: build from centers/radii
        n_fibers = len(centers)
        all_pts, all_norms, all_ds = [], [], []
        geoms = []
        
        for i in range(n_fibers):
            pts, norms, ds = get_shape_points(
                centers[i][0], centers[i][1], radii[i], num_nodes, shape
            )
            all_pts.append(pts)
            all_norms.append(norms)
            all_ds.append(ds)
            geoms.append({
                'center': (centers[i][0], centers[i][1]),
                'points': pts,
                'radius': radii[i],
                'normals': norms,
                'num_points': num_nodes,
                'ds': ds
            })
        
        pts_global = np.vstack(all_pts)
        norms_global = np.vstack(all_norms)
        ds_global = np.concatenate(all_ds)
    
    total_nodes = n_fibers * num_nodes
    
    # Move geometry to backend
    pts_gpu = xp.asarray(pts_global)
    norms_gpu = xp.asarray(norms_global)
    ds_gpu = xp.asarray(ds_global)
    
    # Build system matrices
    if k_ext.ndim == 1 and k_ext.size > 1:
        # Batched k: (B, 1, 1) for broadcasting
        G_mat, H_mat = build_bem_matrix(k_ext[:, None, None], pts_gpu, norms_gpu, ds_gpu)
    else:
        G_mat, H_mat = build_bem_matrix(k_ext, pts_gpu, norms_gpu, ds_gpu)
    
    # Incident field computation
    if k_ext.ndim == 1 and k_ext.size > 1:
        # Batched k (W,)
        if incident_angle_rad.ndim == 1 and incident_angle_rad.size == k_ext.size:
            # Case 1: One angle per wavelength (W,) -> u_inc (W, N)
            inc_x = xp.cos(incident_angle_rad)
            inc_y = xp.sin(incident_angle_rad)
            term = pts_gpu[:,0:1] @ inc_x[None,:] + pts_gpu[:,1:2] @ inc_y[None,:]
            phase = k_ext[None, :] * term
            u_inc = xp.exp(1j * phase).T
        elif incident_angle_rad.ndim == 1 and incident_angle_rad.size > 1:
            # Case 2: Multiple angles for ALL wavelengths (P,) -> u_inc (W, N, P)
            # k_ext (W, 1, 1)
            # pts (N, 2)
            # angles (P,)
            inc_x = xp.cos(incident_angle_rad) # (P,)
            inc_y = xp.sin(incident_angle_rad) # (P,)
            
            # dot_prod: (N, 2) @ (2, P) -> (N, P)
            dot_prod = pts_gpu[:,0:1] @ inc_x[None,:] + pts_gpu[:,1:2] @ inc_y[None,:]
            
            # phase: (W, 1, 1) * (1, N, P) -> (W, N, P)
            phase = k_ext[:, None, None] * dot_prod[None, :, :]
            u_inc = xp.exp(1j * phase)
        else:
            # Case 3: Single angle broadcast to all wavelengths -> u_inc (W, N)
            # incident_angle_rad is scalar or size 1
            inc_x = xp.cos(incident_angle_rad)
            inc_y = xp.sin(incident_angle_rad)
            term = pts_gpu[:,0:1] * inc_x + pts_gpu[:,1:2] * inc_y
            phase = k_ext[:, None] * term.T
            u_inc = xp.exp(1j * phase)
            
    elif incident_angle_rad.size > 1:
        # Single k, multiple angles -> u_inc (N, P)
        inc_x = xp.cos(incident_angle_rad)
        inc_y = xp.sin(incident_angle_rad)
        phase = k_ext * (pts_gpu[:,0:1] @ inc_x[None,:] + pts_gpu[:,1:2] @ inc_y[None,:])
        u_inc = xp.exp(1j * phase)
    else:
        # Scalar k, scalar angle -> u_inc (N,)
        inc_x = xp.cos(incident_angle_rad)
        inc_y = xp.sin(incident_angle_rad)
        u_inc = xp.exp(1j * k_ext * (pts_gpu[:,0]*inc_x + pts_gpu[:,1]*inc_y))
    
    # Solve system based on polarization
    if pol == 'TM':
        # TM: u=0 on boundary. Solve G * q = u_inc
        if G_mat.ndim == 3:
            # Batched case: G (W, N, N)
            if u_inc.ndim == 3:
                # u_inc (W, N, P) -> solve returns (W, N, P)
                sol_q = xp.linalg.solve(G_mat, u_inc)
            else:
                # u_inc (W, N) -> needs (W, N, 1)
                sol_q = xp.linalg.solve(G_mat, u_inc[:, :, None]).squeeze(-1)
        else:
            sol_q = xp.linalg.solve(G_mat, u_inc)
        sol_u = xp.zeros_like(sol_q)
    else:  # TE
        # TE: q=0 on boundary. Solve (0.5 I + H) * u = u_inc
        if G_mat.ndim == 3:
            eye = xp.eye(total_nodes, dtype=G_mat.dtype)[None, :, :]
            A = eye * 0.5 + H_mat
            if u_inc.ndim == 3:
                # u_inc (W, N, P) -> solve returns (W, N, P)
                sol_u = xp.linalg.solve(A, u_inc)
            else:
                # u_inc (W, N) -> needs (W, N, 1)
                sol_u = xp.linalg.solve(A, u_inc[:, :, None]).squeeze(-1)
        else:
            A = xp.eye(total_nodes) * 0.5 + H_mat
            sol_u = xp.linalg.solve(A, u_inc)
        sol_q = xp.zeros_like(sol_u)
    
    return (sol_u, sol_q), geoms


def estimate_memory_gb(n_fibers, n_nodes, n_wavelengths, n_phi=1, batched=True):
    """
    Estimate GPU memory required for BEM solve.
    
    Args:
        n_fibers: Number of fibers
        n_nodes: Boundary nodes per fiber
        n_wavelengths: Number of wavelengths
        n_phi: Number of phi angles (if batched across phi)
        batched: If True, estimate batched mode; if False, sequential mode
    
    Returns:
        Estimated memory in GB
    """
    total_nodes = n_fibers * n_nodes
    bytes_per_complex = 16  # complex128
    
    if batched:
        # G_mat and H_mat: (W, N, N) each
        matrix_mem = 2 * n_wavelengths * total_nodes**2 * bytes_per_complex
        # u_inc and solutions: (W, N, P)
        vector_mem = 4 * n_wavelengths * total_nodes * n_phi * bytes_per_complex
    else:
        # Sequential: only (N, N) matrices
        matrix_mem = 2 * total_nodes**2 * bytes_per_complex
        # Vectors: (N, P) or (N,)
        vector_mem = 4 * total_nodes * n_phi * bytes_per_complex
    
    total_bytes = matrix_mem + vector_mem
    return total_bytes / (1024**3)


def solve_bem_sequential(k_ext_array, centers, radii, incident_angle_rad, shape='circle',
                         num_nodes=200, pol='TM', distribution=None, codec=None,
                         wavelengths_nm=None, desc="BEM"):
    """
    Memory-efficient BEM solver that processes wavelengths sequentially.
    
    This avoids allocating (W, N, N) matrices by processing one wavelength at a time.
    Useful for large fiber counts where batched mode exceeds GPU memory.
    
    Args:
        k_ext_array: Array of wavenumbers (W,)
        centers, radii, incident_angle_rad: Same as solve_bem
        shape, num_nodes, pol: Same as solve_bem
        distribution, codec: Same as solve_bem
        wavelengths_nm: Optional wavelengths for progress bar display
        desc: Description for progress bar
    
    Returns:
        (sol_u_list, sol_q_list): Lists of solutions for each wavelength
        geoms: Geometry dictionaries (computed once)
    """
    k_ext_array = np.atleast_1d(k_ext_array)
    n_wavelengths = len(k_ext_array)
    
    sol_u_list = []
    sol_q_list = []
    geoms = None
    
    # Create progress bar
    pbar = tqdm(enumerate(k_ext_array), total=n_wavelengths, 
                desc=f"    {desc}", unit="λ", leave=False,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
    
    for i, k_val in pbar:
        # Update progress bar with wavelength info
        if wavelengths_nm is not None and i < len(wavelengths_nm):
            pbar.set_postfix_str(f"{wavelengths_nm[i]:.0f}nm")
        
        # Solve for single wavelength (scalar k)
        (sol_u, sol_q), g = solve_bem(
            k_val, centers, radii, incident_angle_rad,
            shape=shape, num_nodes=num_nodes, pol=pol,
            distribution=distribution, codec=codec
        )
        
        # Move to CPU to free GPU memory before next iteration
        if use_gpu:
            sol_u_list.append(sol_u.get())
            sol_q_list.append(sol_q.get())
            # Force garbage collection of GPU arrays
            gc.collect()
            if hasattr(xp, 'get_default_memory_pool'):
                xp.get_default_memory_pool().free_all_blocks()
        else:
            sol_u_list.append(sol_u)
            sol_q_list.append(sol_q)
        
        if geoms is None:
            geoms = g
    
    pbar.close()
    
    # Stack into arrays matching batched output shape
    sol_u_stacked = np.stack(sol_u_list, axis=0)  # (W, N) or (W, N, P)
    sol_q_stacked = np.stack(sol_q_list, axis=0)
    
    return (sol_u_stacked, sol_q_stacked), geoms


def calculate_single_fiber_fraunhofer_radius(geom, wavelengths_nm, safety_factor=None):
    """
    Calculate far field radius for a single fiber based on Fraunhofer diffraction condition.
    
    Fraunhofer condition: R >= 2 * D^2 / lambda_min
    where D is the fiber diameter.
    
    Args:
        geom: Single geometry dictionary from solve_bem
        wavelengths_nm: Array of wavelengths in nm
        safety_factor: Multiplicative safety factor (defaults to BemConfig.FRAUNHOFER_MARGIN)
    
    Returns:
        far_field_radius: Required observation radius in micrometers
    """
    if safety_factor is None:
        safety_factor = BemConfig.FRAUNHOFER_MARGIN
    
    lambda_min_um = np.min(wavelengths_nm) / 1000.0
    
    # Single fiber: D is the fiber diameter
    D = 2.0 * geom['radius']
    
    # Fraunhofer condition: R >= 2 * D^2 / lambda
    R_min = safety_factor * D**2 / lambda_min_um
    
    return R_min


def calculate_multi_fiber_fraunhofer_radius(geoms, wavelengths_nm, safety_factor=None):
    """
    Calculate far field radius for multi-fiber distribution based on Fraunhofer diffraction.
    
    Uses a circular radius based on the farthest contour point from the center of mass
    of the fiber bunch. This ensures the far field always encompasses all fibers properly.
    
    Args:
        geoms: List of geometry dictionaries from solve_bem
        wavelengths_nm: Array of wavelengths in nm
        safety_factor: Multiplicative safety factor (defaults to BemConfig.FRAUNHOFER_MARGIN)
    
    Returns:
        far_field_radius: Required circular observation radius in micrometers
    """
    if safety_factor is None:
        safety_factor = BemConfig.FRAUNHOFER_MARGIN
    
    lambda_min_um = np.min(wavelengths_nm) / 1000.0
    
    # Collect all boundary points from all fibers
    all_x = []
    all_y = []
    for g in geoms:
        pts = g['points'] if isinstance(g['points'], np.ndarray) else np.array(g['points'])
        all_x.extend(pts[:, 0])
        all_y.extend(pts[:, 1])
    
    all_x = np.array(all_x)
    all_y = np.array(all_y)
    
    # Center of mass of all boundary points (approximate COM of fiber bunch)
    cx = np.mean(all_x)
    cy = np.mean(all_y)
    
    # Calculate distance from COM to every contour point on all fibers
    distances = np.sqrt((all_x - cx)**2 + (all_y - cy)**2)
    
    # The characteristic size is the maximum distance from COM to any contour point
    # This defines a circular envelope around the entire fiber distribution
    max_radius_from_com = np.max(distances)
    
    # D is the diameter of the circular envelope
    D = 2.0 * max_radius_from_com
    
    # Fraunhofer condition: R >= 2 * D^2 / lambda
    R_min = safety_factor * D**2 / lambda_min_um
    
    return R_min


def calculate_fraunhofer_radius(geoms, wavelengths_nm, n_fibers=1, safety_factor=None):
    """
    Calculate far field radius based on Fraunhofer diffraction condition.
    
    Dispatches to single or multi-fiber calculation based on n_fibers.
    Always returns a circular radius - never rectangular.
    
    Args:
        geoms: Geometry dictionaries from solve_bem
        wavelengths_nm: Array of wavelengths in nm
        n_fibers: Number of fibers (1 for single, >1 for multi)
        safety_factor: Multiplicative safety factor (defaults to BemConfig.FRAUNHOFER_MARGIN)
    
    Returns:
        far_field_radius: Required circular observation radius in micrometers
    """
    if n_fibers == 1:
        return calculate_single_fiber_fraunhofer_radius(geoms[0], wavelengths_nm, safety_factor)
    else:
        return calculate_multi_fiber_fraunhofer_radius(geoms, wavelengths_nm, safety_factor)


def calculate_quantities(sol_data, k_ext_list, geoms, n_fibers, N_far=360, far_field_radius=None, wavelengths_nm=None):
    """
    Calculates scattered field quantities using Stratton-Chu integral.
    
    Args:
        sol_data: (u, q) solution tuple from solve_bem
        k_ext_list: Array of wavenumbers
        geoms: Geometry dictionaries from solve_bem
        n_fibers: Number of fibers
        N_far: Number of far-field observation points
        far_field_radius: Observation circle radius (auto-calculated if None)
        wavelengths_nm: Wavelengths in nm (required if far_field_radius is None)
    
    Returns:
        theta_out: Observation angles
        I_s_total: Scattered intensity
        W_s_total: Scattering width
        W_a_total: Absorption width
        W_ext_total: Extinction width
        C_x_total: Extinction cross section
        cg_val: Geometric cross section
    """
    # Auto-calculate far field radius using Fraunhofer condition if not provided
    if far_field_radius is None:
        if wavelengths_nm is None:
            raise ValueError("wavelengths_nm must be provided when far_field_radius is None")
        far_field_radius = calculate_fraunhofer_radius(geoms, wavelengths_nm, n_fibers)
        print(f"far-field radius: {far_field_radius:.2f} μm")
    
    u_all, q_all = sol_data
    k_ext_list = xp.asarray(k_ext_list)
    k_len = k_ext_list.size
    
    # Align axes
    if u_all.ndim > 1 and u_all.shape[0] != k_len:
        if u_all.shape[1] == k_len:
            u_all = u_all.T
            q_all = q_all.T
    
    B = u_all.shape[0]
    
    # Observation circle
    theta_out = xp.linspace(0, 2*np.pi, N_far, endpoint=False)
    x_obs = far_field_radius * xp.cos(theta_out)
    y_obs = far_field_radius * xp.sin(theta_out)
    obs_pts = xp.stack([x_obs, y_obs], axis=1)
    
    # Reconstruct source geometry
    all_pts = []
    all_norms = []
    all_ds = []
    for g in geoms:
        all_pts.append(xp.asarray(g['points']))
        all_norms.append(xp.asarray(g['normals']))
        all_ds.append(xp.asarray(g['ds']))
    
    pts_src = xp.vstack(all_pts)
    norm_src = xp.vstack(all_norms)
    ds_src = xp.concatenate(all_ds)
    
    # Distance matrix
    dx = obs_pts[:, 0:1] - pts_src[None, :, 0]
    dy = obs_pts[:, 1:2] - pts_src[None, :, 1]
    dist = xp.sqrt(dx**2 + dy**2)
    rdotn = dx * norm_src[None, :, 0] + dy * norm_src[None, :, 1]
    
    # Vectorized Green's function
    k_broad = k_ext_list[:, None, None]
    dist_broad = dist[None, :, :]
    arg = k_broad * dist_broad
    
    H0 = hankel1_backend(0, arg)
    H1 = hankel1_backend(1, arg)
    
    G = (1j / 4.0) * H0
    dGdn = (1j / 4.0) * (-k_broad) * H1 * (rdotn[None, :, :] / (dist_broad + 1e-12))
    
    # Stratton-Chu integral
    # q_all, u_all can be (W, N) or (W, N, P)
    
    if q_all.ndim == 3:
        # Case: Multiple incident angles (W, N, P)
        # G: (W, N_obs, N_src)
        # q_all: (W, N_src, P)
        # We need output (W, N_obs, P)
        
        # Reshape for broadcasting or use matmul
        # G is (W, N_obs, N_src)
        # q_all is (W, N_src, P)
        # G @ q_all -> (W, N_obs, P)
        
        # ds_src is (N_src,)
        # We need to multiply q_all by ds_src before matmul
        # q_weighted = q_all * ds_src[None, :, None]
        
        ds_b = ds_src[None, :, None] # (1, N_src, 1)
        
        # Term 1: Integral(G * q)
        # G (W, N_obs, N_src) @ (q_all * ds) (W, N_src, P) -> (W, N_obs, P)
        term1 = xp.matmul(G, q_all * ds_b)
        
        # Term 2: Integral(dGdn * u)
        # dGdn (W, N_obs, N_src) @ (u_all * ds) (W, N_src, P) -> (W, N_obs, P)
        term2 = xp.matmul(dGdn, u_all * ds_b)
        
        u_scat = term1 - term2
        
        # Intensity
        # u_scat is (W, N_obs, P)
        # I_s_total is (W, N_obs, P)
        I_s_total = 2.0 * np.pi * far_field_radius * xp.abs(u_scat)**2
        
        # Width calculations
        dtheta = 2 * np.pi / N_far
        # Sum over observation angles (axis 1)
        W_s_total = xp.sum(I_s_total, axis=1) * dtheta / (2*np.pi) # (W, P)
        
        # Absorption
        # integrand = u * conj(q)
        # u_all (W, N_src, P), q_all (W, N_src, P)
        # integral over surface (axis 1)
        integrand_abs = u_all * xp.conj(q_all)
        integral_abs = xp.sum(integrand_abs * ds_b, axis=1) # (W, P)
        W_a_total = -xp.imag(integral_abs)
        
        # Extinction
        W_ext_total = W_s_total + W_a_total
        C_x_total = W_ext_total
        
        # Transpose to match expected output shape (W, P) -> (P, W) if needed?
        # The original code returned (W,) for single angle.
        # Here we return (W, P).
        
    else:
        # Case: Single incident angle (W, N)
        q_b = q_all[:, None, :]
        u_b = u_all[:, None, :]
        ds_b = ds_src[None, None, :]
        
        term = (G * q_b - dGdn * u_b) * ds_b
        u_scat = xp.sum(term, axis=2)
        
        # Intensity
        I_s_total = 2.0 * np.pi * far_field_radius * xp.abs(u_scat)**2
        
        # Width calculations
        dtheta = 2 * np.pi / N_far
        W_s_total = xp.sum(I_s_total, axis=1) * dtheta / (2*np.pi)
        
        # Absorption
        integrand_abs = u_all * xp.conj(q_all)
        integral_abs = xp.sum(integrand_abs * ds_src[None, :], axis=1)
        W_a_total = -xp.imag(integral_abs)
        
        # Extinction and cross sections
        W_ext_total = W_s_total + W_a_total
        C_x_total = W_ext_total
    
    # Geometric cross section
    cg_val = sum([2.0 * g['radius'] for g in geoms])
    
    # Transfer to CPU
    if use_gpu:
        return (theta_out.get(), I_s_total.get(), 
                W_s_total.get(), W_a_total.get(), W_ext_total.get(),
                C_x_total.get(), float(cg_val))
    else:
        return (theta_out, I_s_total, W_s_total, W_a_total, W_ext_total,
                C_x_total, float(cg_val))


# ==============================================================================
#  HIGH-LEVEL INTERFACE FOR DISTRIBUTION OBJECTS
# ==============================================================================
def solve_distribution(distribution: Distribution, codec: FastCodec,
                       wavelengths_nm: np.ndarray, incident_angle_deg: float,
                       polarization: str = 'TM', num_nodes: int = 200,
                       n_farfield: int = 360):
    """
    Solve scattering for a Distribution object.
    
    Args:
        distribution: Distribution object with fiber geometry
        codec: FastCodec for wavelet operations
        wavelengths_nm: Array of wavelengths in nm
        incident_angle_deg: Incident angle in degrees
        polarization: 'TM' or 'TE'
        num_nodes: BEM nodes per fiber
        n_farfield: Far-field resolution
    
    Returns:
        results: Dictionary with scattering quantities
    """
    # Convert wavelength to wavenumber
    wls_um = wavelengths_nm / 1000.0
    k_ext = 2 * np.pi / wls_um
    
    # Incident angle
    angle_rad = np.deg2rad(incident_angle_deg)
    ang_batch = np.full(len(k_ext), angle_rad)
    
    # Solve
    sol, geoms = solve_bem(
        k_ext=k_ext,
        centers=None,
        radii=None,
        incident_angle_rad=ang_batch,
        num_nodes=num_nodes,
        pol=polarization,
        distribution=distribution,
        codec=codec
    )
    
    # Calculate quantities with automatic Fraunhofer radius calculation
    theta_out, I_s, W_s, W_a, W_ext, C_x, C_g = calculate_quantities(
        sol, k_ext, geoms, len(distribution.fibers), 
        N_far=n_farfield, wavelengths_nm=wavelengths_nm
    )
    
    return {
        'theta_out_rad': theta_out,
        'intensity': I_s,
        'w_scatter': W_s,
        'w_absorb': W_a,
        'w_extinction': W_ext,
        'cx': C_x,
        'cg': C_g,
        'wavelengths_nm': wavelengths_nm,
        'incident_angle_deg': incident_angle_deg,
        'polarization': polarization
    }


# ==============================================================================
#  EXAMPLE / TEST
# ==============================================================================
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("MULTI-FIBER BEM SOLVER TEST")
    print("=" * 70)
    
    # Initialize test variables
    codec = FastCodec(n_coeffs=WaveletConfig.N_COEFFS)
    wavelengths = np.array([550.0])  # Single wavelength in nm
    
    # Create a simple test distribution with one circular fiber
    fiber_wavelets = codec.encode('circular', WaveletConfig.SHAPE_PARAMS)
    test_fiber = CompactFiber(
        x=0.0,
        y=0.0,
        scale=1.0,
        rotation=0.0,
        wavelets=fiber_wavelets
    )
    dist = Distribution(fibers=[test_fiber])
    
    results = solve_distribution(
        distribution=dist,
        codec=codec,
        wavelengths_nm=wavelengths,
        incident_angle_deg=0.0,
        polarization='TM',
        num_nodes=100,
        n_farfield=360
    )
    
    print(f"\nResults at λ={wavelengths[0]}nm:")
    print(f"  Scattering width: {results['w_scatter'][0]:.4f}")
    print(f"  Absorption width: {results['w_absorb'][0]:.4f}")
    print(f"  Extinction width: {results['w_extinction'][0]:.4f}")
    print(f"  Geometric cross section: {results['cg']:.4f}")
    
    # Test batched wavelength solve
    wavelengths_batch = np.arange(400, 701, 50, dtype=float)
    
    results_batch = solve_distribution(
        distribution=dist,
        codec=codec,
        wavelengths_nm=wavelengths_batch,
        incident_angle_deg=0.0,
        polarization='TM',
        num_nodes=100,
        n_farfield=360
    )
    
    print(f"\nBatched results ({len(wavelengths_batch)} wavelengths):")
    print(f"  W_ext range: [{results_batch['w_extinction'].min():.4f}, {results_batch['w_extinction'].max():.4f}]")
    
    print("\n" + "=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)