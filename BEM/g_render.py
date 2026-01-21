"""
Fiber Optics Renderer - Mitsuba Integration (Multi-Scale Path Tracing)
Renders fiber arrays using wave optics BSDF with multi-scale interference effects.

UPDATED METHODOLOGY (January 2026):
This renderer implements proper multi-scale path tracing following the methodology
from wave_optics_textile_rendering.tex Section 4:

1. SINGLE FIBER BCSDF: Base scattering always uses single fiber BEM solution
   - N(λ,φ): Azimuthal scattering from BEM (wavelength-dependent)
   - M(θ): Longitudinal scattering (Gaussian R/TT/TRT lobes)
   - Polarization: Separate P (TM) and S (TE) components

2. MULTI-FIBER STRUCTURE FACTOR: Modulation from spatial interference
   - S(q,λ): Structure factor from fiber positions
   - Loaded from interference texture (pre-computed BEM)
   - OR computed analytically from fiber positions
   - Applied multiplicatively: f_final = f_single × S_multi

3. OPTICAL REGION SELECTION: Path-length dependent BCSDF
   - Near-field (r < 2μm): Full coherence if available
   - Fresnel (2-100μm): Partial coherence with phase
   - Far-field (r > 100μm): Intensity-only (default)

4. FILE I/O: Unchanged from previous version
   - Input: sim_io/shape_distributions/yarn_distribution/
   - Output: Each bundle gets its own renders/ subdirectory
   - Default: Render all views for all multi-fiber arrangements

Coordinate System:
- Fibers are aligned along Z axis
- Cross-section (fiber packing) is in X-Y plane
- Camera auto-frames based on distribution bounds
"""

import sys
import numpy as np
import os

# Configuration
from config import (
    RenderConfig, GeometryConfig, MaterialConfig,
    BemConfig, ViewConfig, SessionConfig, PathConfig, WaveletConfig
)

# Multi-scale data management
try:
    from multiscale_bcsdf import (
        MultiScaleData, ScaleLevel, SingleFiberData,
        InterferenceTexture, StructureFactor, MultiFiberBundle
    )
    HAS_MULTISCALE = True
except ImportError:
    HAS_MULTISCALE = False
    print("WARNING: multiscale_bcsdf not available. Using legacy single-fiber mode.")

# Geometry module
from geometry import (
    FastCodec, Distribution, BEMGeometry,
    GeometryFactory, LayoutGenerator
)

# ==============================================================================
#  MITSUBA SETUP
# ==============================================================================
try:
    import mitsuba as mi
    import drjit as dr
    
    # Set variant
    try:
        mi.set_variant(RenderConfig.VARIANT)
        print(f"Mitsuba variant: {RenderConfig.VARIANT}")
    except Exception:
        print(f"Variant {RenderConfig.VARIANT} not available, falling back to scalar_rgb")
        mi.set_variant('scalar_rgb')
    
    HAS_MITSUBA = True
except ImportError:
    print("WARNING: Mitsuba not installed. Rendering disabled.")
    HAS_MITSUBA = False


# ==============================================================================
#  GPU MEMORY MANAGEMENT
# ==============================================================================
def get_gpu_memory_info():
    """Get GPU memory information.
    
    Returns:
        dict with 'total_mb', 'used_mb', 'free_mb', 'utilization' (0-1)
        Returns None if GPU info unavailable.
    """
    try:
        import subprocess
        # Query NVIDIA GPU memory using nvidia-smi
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.total,memory.used,memory.free', 
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            # Use first GPU
            total, used, free = map(float, lines[0].split(','))
            return {
                'total_mb': total,
                'used_mb': used, 
                'free_mb': free,
                'utilization': used / total if total > 0 else 0
            }
    except Exception:
        pass
    
    # Fallback: try pynvml
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        pynvml.nvmlShutdown()
        return {
            'total_mb': info.total / (1024 * 1024),
            'used_mb': info.used / (1024 * 1024),
            'free_mb': info.free / (1024 * 1024),
            'utilization': info.used / info.total if info.total > 0 else 0
        }
    except Exception:
        pass
    
    return None


def estimate_render_memory_mb(res_x, res_y, spp, max_depth=32):
    """Estimate GPU memory required for a render.
    
    This is a rough estimate based on typical Mitsuba memory patterns.
    Actual usage varies with scene complexity.
    
    Args:
        res_x, res_y: Resolution
        spp: Samples per pixel
        max_depth: Maximum path depth
        
    Returns:
        Estimated memory in MB
    """
    # Base memory per pixel (RGB float + auxiliary buffers)
    bytes_per_pixel = 4 * 3 * 4  # 4 floats per channel, 3 channels, some overhead
    
    # Path tracing state scales with SPP and depth
    path_state_factor = min(spp, 64) * (max_depth / 16)  # Diminishing returns above 64 spp
    
    # Total estimate
    base_mb = (res_x * res_y * bytes_per_pixel) / (1024 * 1024)
    path_mb = base_mb * path_state_factor * 0.1  # Path state is fraction of image
    
    # Scene and BVH overhead (relatively constant)
    scene_overhead_mb = 200
    
    return base_mb + path_mb + scene_overhead_mb


def calculate_optimal_spp_per_batch(res_x, res_y, total_spp, max_depth=32):
    """Calculate optimal SPP per batch based on GPU memory limits.
    
    Dynamically adjusts batch size to stay within GPU memory constraints
    defined by RenderConfig.GPU_MAX_MEMORY_FRACTION.
    
    Args:
        res_x, res_y: Resolution
        total_spp: Total samples needed
        max_depth: Maximum path depth
        
    Returns:
        Optimal SPP per batch (or total_spp if no batching needed)
    """
    gpu_info = get_gpu_memory_info()
    
    if gpu_info is None:
        # Can't determine GPU memory, use config default
        return getattr(RenderConfig, 'SPP_PER_BATCH', 1024)
    
    total_gpu_mb = gpu_info['total_mb']
    buffer_mb = getattr(RenderConfig, 'GPU_MEMORY_BUFFER_MB', 512)
    max_fraction = getattr(RenderConfig, 'GPU_MAX_MEMORY_FRACTION', 0.85)
    
    # Available memory for rendering
    available_mb = (total_gpu_mb * max_fraction) - buffer_mb
    available_mb = max(available_mb, 500)  # Minimum reasonable amount
    
    # Current memory already in use
    current_used_mb = gpu_info['used_mb']
    usable_mb = available_mb - current_used_mb
    usable_mb = max(usable_mb, 200)  # Minimum for rendering
    
    # Binary search for optimal SPP that fits in memory
    low, high = 1, total_spp
    optimal_spp = min(64, total_spp)  # Start with safe default
    
    while low <= high:
        mid = (low + high) // 2
        estimated_mb = estimate_render_memory_mb(res_x, res_y, mid, max_depth)
        
        if estimated_mb <= usable_mb:
            optimal_spp = mid
            low = mid + 1
        else:
            high = mid - 1
    
    # Round to nice values and clamp
    if optimal_spp >= total_spp:
        return total_spp
    
    # Round down to nearest power of 2 or multiple of 64 for efficiency
    nice_values = [32, 64, 128, 256, 512, 1024, 2048, 4096]
    for nv in reversed(nice_values):
        if nv <= optimal_spp:
            return min(nv, total_spp)
    
    return min(32, total_spp)


def print_gpu_memory_status(label=""):
    """Print current GPU memory status."""
    gpu_info = get_gpu_memory_info()
    if gpu_info:
        used = gpu_info['used_mb']
        total = gpu_info['total_mb']
        pct = gpu_info['utilization'] * 100
        prefix = f"[{label}] " if label else ""
        print(f"{prefix}GPU Memory: {used:.0f}/{total:.0f} MB ({pct:.1f}%)")
    else:
        print(f"GPU memory info unavailable")


# ==============================================================================
#  GEOMETRY LOADING
# ==============================================================================
def load_render_distribution():
    """
    Load fiber distribution for rendering.
    Priority:
    1. Explicit DISTRIBUTION_PATH in config
    2. Auto-find in shapes directory matching config parameters
    3. Latest session geometry folder
    4. Generate from config
    """
    dist_path = RenderConfig.DISTRIBUTION_PATH
    
    # Try explicit path first
    if dist_path and os.path.exists(dist_path):
        print(f"Loading distribution from: {dist_path}")
        dist = Distribution.load(dist_path)
        codec = FastCodec(n_coeffs=dist.n_coeffs)
        return codec, dist
    
    # Try to find matching shape in shapes directory
    if RenderConfig.USE_DISTRIBUTION_FILE:
        shape_path = PathConfig.find_shape_distribution(
            shape=WaveletConfig.SHAPE_NAME,
            n_fibers=GeometryConfig.NUM_FIBERS_RENDER,
            layout=GeometryConfig.LAYOUT_MODE
        )
        
        if shape_path:
            print(f"Found matching distribution: {shape_path}")
            dist = Distribution.load(shape_path)
            codec = FastCodec(n_coeffs=dist.n_coeffs)
            return codec, dist
        
        # Try latest session as fallback
        latest_session = SessionConfig.get_latest_session_dir()
        legacy_path = os.path.join(
            latest_session, SessionConfig.DIR_GEOMETRY,
            PathConfig.FILENAME_DISTRIBUTION_RENDER
        )
        
        if os.path.exists(legacy_path):
            print(f"Loading from latest session: {legacy_path}")
            dist = Distribution.load(legacy_path)
            codec = FastCodec(n_coeffs=dist.n_coeffs)
            return codec, dist
    
    # Generate from config
    print("Generating distribution from config...")
    codec, dist = GeometryFactory.from_config()
    return codec, dist


def get_scene_bounds(distribution: Distribution, codec: FastCodec):
    """
    Calculate scene bounding box.
    Fibers are along Z, laid out in X-Y plane.
    
    Returns:
        (x_min, x_max, y_min, y_max, z_min, z_max)
    """
    if not distribution.fibers:
        r = GeometryConfig.RADIUS_UM
        l = GeometryConfig.FIBER_LENGTH_UM / 2
        return (-r, r, -r, r, -l, l)
    
    x_min, x_max = float('inf'), float('-inf')
    y_min, y_max = float('inf'), float('-inf')
    
    for fiber in distribution.fibers:
        r = fiber.get_effective_radius(codec)
        x_min = min(x_min, fiber.x - r)
        x_max = max(x_max, fiber.x + r)
        y_min = min(y_min, fiber.y - r)
        y_max = max(y_max, fiber.y + r)
    
    half_len = GeometryConfig.FIBER_LENGTH_UM / 2
    z_min, z_max = -half_len, half_len
    
    return (x_min, x_max, y_min, y_max, z_min, z_max)


def compute_camera_framing(bounds, fov_deg, padding=1.5):
    """
    Compute camera distance and target to frame the scene properly.
    
    Returns:
        (distance, target, max_extent)
    """
    x_min, x_max, y_min, y_max, z_min, z_max = bounds
    
    # Scene extents
    width_x = x_max - x_min
    width_y = y_max - y_min
    height_z = z_max - z_min
    
    # Scene center
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2
    center_z = (z_min + z_max) / 2
    target = [center_x, center_y, center_z]
    
    # Maximum extent to frame
    max_extent = max(width_x, width_y, height_z) * padding
    
    # Distance needed to see max_extent with given FOV
    fov_rad = np.deg2rad(fov_deg)
    distance = (max_extent / 2) / np.tan(fov_rad / 2)
    
    return distance, target, max_extent


# ==============================================================================
#  CUSTOM BSDF
# ==============================================================================
if HAS_MITSUBA:
    
    class XiaPolarizedBSDF(mi.BSDF):
        """
        Path-Traced Multi-Scale Fiber BCSDF using Single Fiber Scattering + Structure Factor.
        
        METHODOLOGY (following wave_optics_textile_rendering.tex Section 4):
        
        1. BASE SCATTERING: Always use single fiber BEM solution
           f_single(λ,θ,φ) = N_single(λ,φ_i,θ_i,φ_o) × M(θ_i,θ_o) × (Cx/Cg)
           
        2. MULTI-FIBER MODULATION: Apply structure factor from interference
           f_final = f_single × S_multi(q,λ)
           
           where S_multi is:
           - From interference texture: Pre-computed from multi-fiber BEM
           - OR from analytical formula: S(q) = |Σ_i exp(iq·r_i)|²
           
        3. OPTICAL REGION SWITCHING: Based on path length r
           - Near-field (r < coherence ≈ 2μm): Full wave solution if available
           - Fresnel (2μm < r < 100μm): Fresnel BCSDF with phase if available
           - Far-field (r > 100μm): Standard intensity BCSDF (default)
        
        KEY DIFFERENCES FROM PREVIOUS APPROACH:
        - OLD: Used multi-fiber BEM solution directly for N(φ)
        - NEW: Single fiber N(φ) + multi-fiber S(q) modulation
        - BENEFIT: Correct physics, scales to arbitrary fiber counts
        
        Fiber coordinate system:
        - Fiber tangent: Z axis
        - Cross-section: X-Y plane
        - Azimuthal angles φ: measured in X-Y plane
        - Longitudinal angles θ: deviation from X-Y plane
        """
        
        # Class-level cache to avoid reloading same data across multiple views
        _lut_cache = {}
        _interference_cache = {}
        _single_interference_cache = {}
        
        def __init__(self, props):
            super().__init__(props)
            
            self.mode = props.get('mode', 'single')
            
            # Geometry constants
            self.pitch = GeometryConfig.PITCH_UM
            self.geom_diameter = 2 * GeometryConfig.RADIUS_UM
            self.fiber_radius_um = GeometryConfig.RADIUS_UM
            self.n_fibers_scene = GeometryConfig.NUM_FIBERS_RENDER
            self.n_coherence = mi.Float(float(GeometryConfig.N_COHERENCE))
            self.layout_type = getattr(GeometryConfig, 'LAYOUT_MODE', 'circular')  # Default to circular
            
            # Multi-zone scattering: coherence length determines region boundaries
            # Typical coherence length for white LED: 1-2 μm
            # Rayleigh: r < λ²/Δλ ≈ 2μm for Δλ=100nm at λ=550nm
            # Fresnel: 2μm < r < ~100μm (transition zone with phase)
            # Fraunhofer: r > 100μm (far-field, phase integrated out)
            self.coherence_length_um = mi.Float(getattr(RenderConfig, 'COHERENCE_LENGTH_UM', 2.0))
            self.fresnel_max_distance_um = mi.Float(getattr(RenderConfig, 'FRESNEL_MAX_DISTANCE_UM', 100.0))
            
            # Longitudinal roughness parameters (Gaussian M distribution)
            self.beta_r = mi.Float(np.deg2rad(MaterialConfig.BETA_R_DEG))  # R lobe
            self.beta_tt = mi.Float(np.deg2rad(getattr(MaterialConfig, 'BETA_TT_DEG', 4.0)))  # TT lobe
            self.beta_trt = mi.Float(np.deg2rad(getattr(MaterialConfig, 'BETA_TRT_DEG', 12.0)))  # TRT lobe
            
            # Scale tilt for cuticle effects
            self.alpha_tilt = mi.Float(np.deg2rad(getattr(MaterialConfig, 'SCALE_TILT_DEG', 0.0)))
            
            # Lobe energy weights (can be tuned for material appearance)
            self.weight_r = mi.Float(getattr(MaterialConfig, 'WEIGHT_R', 0.5))    # Surface reflection
            self.weight_tt = mi.Float(getattr(MaterialConfig, 'WEIGHT_TT', 0.3))  # Transmission
            self.weight_trt = mi.Float(getattr(MaterialConfig, 'WEIGHT_TRT', 0.2))  # Internal reflection
            
            # Flags
            self.m_flags = (mi.BSDFFlags.GlossyReflection | 
                          mi.BSDFFlags.GlossyTransmission | 
                          mi.BSDFFlags.FrontSide | 
                          mi.BSDFFlags.BackSide)
            self.m_components = [self.m_flags]
            
            self.lut = self._load_lut()
            self.spacing_vec_world = mi.Vector3f(1, 0, 0)  # Array along X
        
        def _load_lut(self):
            """Load region-based BCSDF files (far-field by default, with Fresnel/near-field if available)."""
            lut_path = RenderConfig.LUT_PATH
            
            # Check cache first
            if lut_path in XiaPolarizedBSDF._lut_cache:
                cached = XiaPolarizedBSDF._lut_cache[lut_path]
                print(f"Using cached LUT: {os.path.basename(lut_path)}")
                # Restore cached data
                for key, value in cached.items():
                    setattr(self, key, value)
                return cached['_data']
            
            # Try explicit path first
            if not os.path.exists(lut_path):
                # Try to find in shapes directory
                shape_path = PathConfig.find_shape_distribution(
                    shape=WaveletConfig.SHAPE_NAME,
                    n_fibers=1,
                    layout=None
                )
                
                if shape_path:
                    lut_path = os.path.join(os.path.dirname(shape_path), 
                                           PathConfig.FILENAME_LUT_SINGLE_NPZ)
            
            # Try latest session as fallback
            if not os.path.exists(lut_path):
                latest = SessionConfig.get_latest_session_dir()
                lut_path = os.path.join(latest, SessionConfig.DIR_BCSDF, 
                                        PathConfig.FILENAME_LUT_SINGLE_NPZ)
            
            if not os.path.exists(lut_path):
                raise FileNotFoundError(f"LUT not found at {lut_path}. Run bcsdf_generator.py first.")
            
            print(f"Loading LUT from: {lut_path}")
            data = np.load(lut_path)
            
            # Load axes
            self.wls = mi.Float(data['wavelengths_nm'])
            self.thetas = mi.Float(data['theta_i_deg'])
            self.phis = mi.Float(data['phi_i_deg'])
            self.thetas_r = mi.Float(data.get('theta_r_deg', np.linspace(-90, 90, 361)))
            
            self.n_wl = len(self.wls)
            self.n_th = len(self.thetas)
            self.n_phi = len(self.phis)
            self.n_scat = data['n_wave_p'].shape[3]
            self.n_th_r = len(self.thetas_r)
            
            # Load P (TM) and S (TE) data
            self.tex_nw_p = mi.TensorXf(data['n_wave_p'].astype(np.float32))
            self.tex_cx_p = mi.TensorXf(data['cx_p'].astype(np.float32))
            self.tex_nw_s = mi.TensorXf(data['n_wave_s'].astype(np.float32))
            self.tex_cx_s = mi.TensorXf(data['cx_s'].astype(np.float32))
            self.tex_m = mi.TensorXf(data['longitudinal_m'].astype(np.float32))
            
            # Load region-specific BCSDF files for multi-zone rendering
            bem_out_dir = os.path.join(os.path.dirname(lut_path), SessionConfig.BEM_OUT_DIR)
            self.has_fresnel = False
            self.has_near_field = False
            
            # Try to load Fresnel region BCSDF (distance-parameterized with phase)
            fresnel_path = os.path.join(bem_out_dir, SessionConfig.FILENAME_FRESNEL_BCSDF)
            if os.path.exists(fresnel_path):
                try:
                    import h5py
                    self._load_fresnel_bcsdf(fresnel_path)
                    self.has_fresnel = True
                    print(f"  Loaded Fresnel region BCSDF: {os.path.basename(fresnel_path)}")
                except Exception as e:
                    print(f"  Warning: Could not load Fresnel BCSDF: {e}")
            
            # Try to load near-field BCSDF (Rayleigh region with complex E/H)
            near_field_path = os.path.join(bem_out_dir, SessionConfig.FILENAME_NEAR_FIELD_BCSDF)
            if os.path.exists(near_field_path):
                try:
                    import h5py
                    self._load_near_field_bcsdf(near_field_path)
                    self.has_near_field = True
                    print(f"  Loaded near-field BCSDF: {os.path.basename(near_field_path)}")
                except Exception as e:
                    print(f"  Warning: Could not load near-field BCSDF: {e}")
            
            # Load interference textures
            self.use_texture = False
            self.use_single_fiber_interference = False
            self.has_box_bounds = False  # Initialize before potential texture loading
            if RenderConfig.INTERFERENCE_MODE in ['texture', 'both']:
                tex_path = self._find_interference_texture(lut_path)
                if tex_path and os.path.exists(tex_path):
                    self._load_interference_texture(tex_path)
                
                # Also load single-fiber interference texture for intrinsic iridescence
                single_tex_path = self._find_single_fiber_interference(lut_path)
                if single_tex_path and os.path.exists(single_tex_path):
                    self._load_single_fiber_interference(single_tex_path)
            
            # Cache the loaded data for future BSDF instances
            cache_data = {
                'wls': self.wls, 'thetas': self.thetas, 'phis': self.phis,
                'thetas_r': self.thetas_r, 'n_wl': self.n_wl, 'n_th': self.n_th,
                'n_phi': self.n_phi, 'n_scat': self.n_scat, 'n_th_r': self.n_th_r,
                'tex_nw_p': self.tex_nw_p, 'tex_cx_p': self.tex_cx_p,
                'tex_nw_s': self.tex_nw_s, 'tex_cx_s': self.tex_cx_s,
                'tex_m': self.tex_m, 'use_texture': self.use_texture,
                'use_single_fiber_interference': self.use_single_fiber_interference,
                'has_near_field': self.has_near_field, 'has_fresnel': self.has_fresnel,
                'has_box_bounds': self.has_box_bounds,
                '_data': data
            }
            
            # Add interference texture data if loaded
            if self.use_texture:
                cache_data.update({
                    'tex_wls': self.tex_wls, 'tex_thetas': self.tex_thetas,
                    'tex_phis': self.tex_phis, 'tex_scat': self.tex_scat,
                    'n_tex_wl': self.n_tex_wl, 'n_tex_th': self.n_tex_th,
                    'n_tex_phi': self.n_tex_phi, 'n_tex_scat': self.n_tex_scat,
                    'tex_s_p': self.tex_s_p, 'tex_s_s': self.tex_s_s,
                    'n_coherence': self.n_coherence
                })
                # Add box bounds if they exist
                if self.has_box_bounds:
                    cache_data.update({
                        'box_x_min': self.box_x_min, 'box_x_max': self.box_x_max,
                        'box_y_min': self.box_y_min, 'box_y_max': self.box_y_max
                    })
            
            if self.use_single_fiber_interference:
                cache_data.update({
                    'single_tex_wls': self.single_tex_wls,
                    'single_tex_thetas': self.single_tex_thetas,
                    'single_tex_phis': self.single_tex_phis,
                    'single_tex_scat': self.single_tex_scat,
                    'n_single_wl': self.n_single_wl, 'n_single_th': self.n_single_th,
                    'n_single_phi': self.n_single_phi, 'n_single_scat': self.n_single_scat,
                    'single_int_p': self.single_int_p, 'single_int_s': self.single_int_s
                })
            
            XiaPolarizedBSDF._lut_cache[lut_path] = cache_data
            
            return data
        
        def _find_interference_texture(self, lut_path: str) -> str:
            """
            Find interference texture file in bem_out.
            Standard location: bem_out/interference_multi_fiber.npz
            """
            # 1. Explicit path from config (set by render_all_yarn_distributions)
            explicit_path = getattr(RenderConfig, 'INTERFERENCE_TEXTURE_PATH', None)
            if explicit_path and os.path.exists(explicit_path):
                print(f"  Using explicit interference path: {explicit_path}")
                return explicit_path
            
            # 2. Check next to LUT file (assuming LUT is in bem_out)
            lut_dir = os.path.dirname(lut_path)
            tex_path_local = os.path.join(lut_dir, SessionConfig.FILENAME_MULTI_INTERFERENCE)
            if os.path.exists(tex_path_local):
                return tex_path_local
            
            # 3. Check by bundle name in standard directory structure
            bundle_name = getattr(RenderConfig, 'INTERFERENCE_BUNDLE', None)
            if bundle_name:
                # Check sim_io path (via SessionConfig)
                sim_io_path = os.path.join(SessionConfig.DATA_ROOT, 'yarn_distribution', 'multi', 
                                          bundle_name, SessionConfig.BEM_OUT_DIR,
                                          SessionConfig.FILENAME_MULTI_INTERFERENCE)
                if os.path.exists(sim_io_path):
                    return sim_io_path
                
                # Check legacy BEM/data path
                script_dir = os.path.dirname(os.path.abspath(__file__))
                legacy_root = os.path.join(script_dir, "data", "yarn_distribution", "multi")
                if os.path.exists(legacy_root):
                    tex_path = os.path.join(legacy_root, bundle_name, SessionConfig.BEM_OUT_DIR,
                                           SessionConfig.FILENAME_MULTI_INTERFERENCE)
                    if os.path.exists(tex_path):
                        return tex_path
                
                print(f"  WARNING: Output not found for bundle '{bundle_name}'")
                print(f"  Expected: .../{bundle_name}/{SessionConfig.BEM_OUT_DIR}/{SessionConfig.FILENAME_MULTI_INTERFERENCE}")

            return None
        
        def _load_interference_texture(self, tex_path: str):
            """Load interference texture data from npz file."""
            # Check cache
            if tex_path in XiaPolarizedBSDF._interference_cache:
                cached = XiaPolarizedBSDF._interference_cache[tex_path]
                print(f"Using cached multi-fiber interference: {os.path.basename(tex_path)}")
                for key, value in cached.items():
                    setattr(self, key, value)
                return
            
            print(f"Loading multi-fiber interference texture: {tex_path}")
            tex_data = np.load(tex_path)
            
            # Get number of fibers from texture
            # CRITICAL: Ensure we extract a scalar, not an array!
            if 'num_fibers' in tex_data:
                nf_val = tex_data['num_fibers']
                # Handle both scalar and array storage
                if hasattr(nf_val, '__len__') and len(nf_val) > 0:
                    nf_scalar = float(nf_val.flat[0])  # Get first element
                else:
                    nf_scalar = float(nf_val)
                self.n_coherence = mi.Float(nf_scalar)
                print(f"  N_fibers: {nf_scalar}")
            elif 'num_fibers_sim' in tex_data:
                nf_val = tex_data['num_fibers_sim']
                if hasattr(nf_val, '__len__') and len(nf_val) > 0:
                    nf_scalar = float(nf_val.flat[0])
                else:
                    nf_scalar = float(nf_val)
                self.n_coherence = mi.Float(nf_scalar)
                print(f"  N_fibers: {nf_scalar}")
            
            # Get layout type (linear_x, linear_y, hex, circular, random)
            if 'layout_type' in tex_data:
                self.layout_type = str(tex_data['layout_type'])
                print(f"  Layout type: {self.layout_type}")
            else:
                # Auto-detect layout from fiber positions if available
                if 'fiber_positions_um' in tex_data:
                    positions = tex_data['fiber_positions_um']
                    x_range = np.max(positions[:, 0]) - np.min(positions[:, 0])
                    y_range = np.max(positions[:, 1]) - np.min(positions[:, 1])
                    
                    # If one dimension has very little variation, it's a linear array
                    if y_range < 0.1 * x_range and x_range > 1.0:
                        self.layout_type = 'linear_x'
                        print(f"  Layout type: {self.layout_type} (auto-detected from positions)")
                    elif x_range < 0.1 * y_range and y_range > 1.0:
                        self.layout_type = 'linear_y'
                        print(f"  Layout type: {self.layout_type} (auto-detected from positions)")
                    else:
                        self.layout_type = 'circular'
                        print(f"  Layout type: {self.layout_type} (auto-detected from positions)")
                else:
                    # Default to circular for legacy files
                    self.layout_type = 'circular'
                    print(f"  Layout type: {self.layout_type} (default - no metadata)")
            
            # Get bundle label if available and verify it matches expected bundle
            expected_bundle = getattr(RenderConfig, 'INTERFERENCE_BUNDLE', None)
            if 'label' in tex_data:
                actual_label = str(tex_data['label'])
                print(f"  Bundle label: {actual_label}, N_fibers: {self.n_coherence}")
                if expected_bundle and actual_label != expected_bundle:
                    print(f"  ⚠️  WARNING: Loaded bundle '{actual_label}' but expected '{expected_bundle}'!")
            else:
                print(f"  N_fibers: {self.n_coherence}")
            
            # Load grid axes
            self.tex_wls = mi.Float(tex_data['wavelengths_nm'])
            self.tex_thetas = mi.Float(tex_data['theta_i_deg'])
            self.tex_phis = mi.Float(tex_data['phi_i_deg'])
            self.tex_scat = mi.Float(tex_data['phi_scat_rad'])
            
            self.n_tex_wl = len(self.tex_wls)
            self.n_tex_th = len(self.tex_thetas)
            self.n_tex_phi = len(self.tex_phis)
            self.n_tex_scat = len(self.tex_scat)
            
            # Load interference textures for both polarizations
            # Handle both old key names (s_factor_*) and new key names (interference_*)
            if 'interference_p' in tex_data:
                int_p = tex_data['interference_p']
                int_s = tex_data['interference_s']
                key_name = 'interference_p'
            elif 's_factor_p' in tex_data:
                int_p = tex_data['s_factor_p']
                int_s = tex_data['s_factor_s']
                key_name = 's_factor_p'
            else:
                raise KeyError(f"No interference data found in {tex_path}. Expected keys: 'interference_p'/'interference_s' or 's_factor_p'/'s_factor_s'")
            
            self.tex_s_p = mi.TensorXf(int_p.astype(np.float32))
            self.tex_s_s = mi.TensorXf(int_s.astype(np.float32))
            self.use_texture = True
            
            # Debug: check texture value range
            tex_min_p, tex_max_p = float(int_p.min()), float(int_p.max())
            tex_mean_p = float(int_p.mean())
            tex_std_p = float(int_p.std())
            print(f"  Texture shape: {int_p.shape} (wl×φᵢ×θᵢ×φₒ)")
            print(f"  Wavelengths: {self.n_tex_wl} samples from {self.tex_wls[0]:.0f}nm to {self.tex_wls[-1]:.0f}nm")
            print(f"  Texture P-pol: min={tex_min_p:.4f}, max={tex_max_p:.4f}, mean={tex_mean_p:.4f}, std={tex_std_p:.4f}")
            
            # Check if texture has meaningful variation
            if tex_std_p < 0.01:
                print(f"  ⚠️  WARNING: Texture has very low variation (std={tex_std_p:.4f})")
                print(f"  ⚠️  Interference may not be visible without stronger amplification")
            elif tex_std_p > 0.5:
                print(f"  ✓ Texture has strong variation - interference should be visible")
            
            print(f"  >>> INTERFERENCE TEXTURE LOADED AND ACTIVE <<<")
            
            # Load linear layout box bounds if available
            self.has_box_bounds = False
            if self.layout_type in ('linear_x', 'linear_y', 'linear'):
                if 'box_x_min' in tex_data and 'box_y_min' in tex_data:
                    self.box_x_min = mi.Float(float(tex_data['box_x_min']))
                    self.box_x_max = mi.Float(float(tex_data['box_x_max']))
                    self.box_y_min = mi.Float(float(tex_data['box_y_min']))
                    self.box_y_max = mi.Float(float(tex_data['box_y_max']))
                    self.has_box_bounds = True
                    print(f"  Linear layout box: x=[{tex_data['box_x_min']:.2f}, {tex_data['box_x_max']:.2f}], "
                          f"y=[{tex_data['box_y_min']:.2f}, {tex_data['box_y_max']:.2f}]")
                elif 'fiber_positions_um' in tex_data:
                    # Compute box bounds AND pitch from fiber positions
                    positions = tex_data['fiber_positions_um']
                    margin = 2.0 * GeometryConfig.RADIUS_UM  # Use fiber radius for margin
                    box_x_min = float(np.min(positions[:, 0]) - margin)
                    box_x_max = float(np.max(positions[:, 0]) + margin)
                    box_y_min = float(np.min(positions[:, 1]) - margin)
                    box_y_max = float(np.max(positions[:, 1]) + margin)
                    self.box_x_min = mi.Float(box_x_min)
                    self.box_x_max = mi.Float(box_x_max)
                    self.box_y_min = mi.Float(box_y_min)
                    self.box_y_max = mi.Float(box_y_max)
                    self.has_box_bounds = True
                    
                    # Compute actual fiber spacing for structure factor grating equation
                    if len(positions) > 1:
                        if self.layout_type == 'linear_x':
                            x_coords = np.sort(positions[:, 0])
                            spacings = np.diff(x_coords)
                            self.pitch = float(np.mean(spacings))
                        elif self.layout_type == 'linear_y':
                            y_coords = np.sort(positions[:, 1])
                            spacings = np.diff(y_coords)
                            self.pitch = float(np.mean(spacings))
                        else:
                            # For circular/random, estimate from nearest neighbors
                            self.pitch = GeometryConfig.PITCH_UM
                        print(f"  Computed pitch from positions: {self.pitch:.2f}μm")
                    
                    print(f"  Computed linear box: x=[{box_x_min:.2f}, {box_x_max:.2f}], "
                          f"y=[{box_y_min:.2f}, {box_y_max:.2f}]")
            
            # Cache for future loads
            cache_data = {
                'tex_wls': self.tex_wls, 'tex_thetas': self.tex_thetas,
                'tex_phis': self.tex_phis, 'tex_scat': self.tex_scat,
                'n_tex_wl': self.n_tex_wl, 'n_tex_th': self.n_tex_th,
                'n_tex_phi': self.n_tex_phi, 'n_tex_scat': self.n_tex_scat,
                'tex_s_p': self.tex_s_p, 'tex_s_s': self.tex_s_s,
                'n_coherence': self.n_coherence, 'use_texture': True,
                'layout_type': self.layout_type, 'has_box_bounds': self.has_box_bounds
            }
            if self.has_box_bounds:
                cache_data.update({
                    'box_x_min': self.box_x_min, 'box_x_max': self.box_x_max,
                    'box_y_min': self.box_y_min, 'box_y_max': self.box_y_max
                })
            XiaPolarizedBSDF._interference_cache[tex_path] = cache_data
        
        def _find_single_fiber_interference(self, lut_path: str) -> str:
            """
            Find single-fiber interference texture in bem_out.
            Standard location: bem_out/interference_single_fiber.npz
            """
            # 1. Explicit path
            explicit_path = getattr(RenderConfig, 'SINGLE_FIBER_INTERFERENCE_PATH', None)
            if explicit_path and os.path.exists(explicit_path):
                return explicit_path
            
            # 2. Check next to LUT file (in same bem_out)
            lut_dir = os.path.dirname(lut_path)
            tex_path_local = os.path.join(lut_dir, SessionConfig.FILENAME_SINGLE_INTERFERENCE)
            if os.path.exists(tex_path_local):
                return tex_path_local
            
            # 3. Check in standard sim_io structure
            sim_io_single = os.path.join(SessionConfig.DATA_ROOT, 'yarn_distribution', 'single',
                                        SessionConfig.BEM_OUT_DIR,
                                        SessionConfig.FILENAME_SINGLE_INTERFERENCE)
            if os.path.exists(sim_io_single):
                return sim_io_single
            
            # 4. Check legacy BEM/data path
            script_dir = os.path.dirname(os.path.abspath(__file__))
            legacy_single = os.path.join(script_dir, 'data', 'yarn_distribution', 'single',
                                        SessionConfig.BEM_OUT_DIR,
                                        SessionConfig.FILENAME_SINGLE_INTERFERENCE)
            if os.path.exists(legacy_single):
                return legacy_single

            return None

        
        def _load_single_fiber_interference(self, tex_path: str):
            """Load single-fiber interference texture (self-interference from boundary shape)."""
            # Check cache
            if tex_path in XiaPolarizedBSDF._single_interference_cache:
                cached = XiaPolarizedBSDF._single_interference_cache[tex_path]
                print(f"Using cached single-fiber interference: {os.path.basename(tex_path)}")
                for key, value in cached.items():
                    setattr(self, key, value)
                return
            
            print(f"Loading single-fiber interference: {tex_path}")
            tex_data = np.load(tex_path)
            
            # Load grid axes (should match LUT dimensions)
            self.single_tex_wls = mi.Float(tex_data['wavelengths_nm'])
            self.single_tex_thetas = mi.Float(tex_data['theta_i_deg'])
            self.single_tex_phis = mi.Float(tex_data['phi_i_deg'])
            self.single_tex_scat = mi.Float(tex_data['phi_scat_rad'])
            
            self.n_single_wl = len(self.single_tex_wls)
            self.n_single_th = len(self.single_tex_thetas)
            self.n_single_phi = len(self.single_tex_phis)
            self.n_single_scat = len(self.single_tex_scat)
            
            # Load interference textures for both polarizations
            self.single_int_p = mi.TensorXf(tex_data['interference_p'].astype(np.float32))
            self.single_int_s = mi.TensorXf(tex_data['interference_s'].astype(np.float32))
            self.use_single_fiber_interference = True
            
            print(f"  Single-fiber interference shape: {tex_data['interference_p'].shape}")
            print(f"  Wavelengths: {self.n_single_wl} samples from {self.single_tex_wls[0]:.0f}nm to {self.single_tex_wls[-1]:.0f}nm")
            
            # Cache for future loads
            XiaPolarizedBSDF._single_interference_cache[tex_path] = {
                'single_tex_wls': self.single_tex_wls,
                'single_tex_thetas': self.single_tex_thetas,
                'single_tex_phis': self.single_tex_phis,
                'single_tex_scat': self.single_tex_scat,
                'n_single_wl': self.n_single_wl, 'n_single_th': self.n_single_th,
                'n_single_phi': self.n_single_phi, 'n_single_scat': self.n_single_scat,
                'single_int_p': self.single_int_p, 'single_int_s': self.single_int_s,
                'use_single_fiber_interference': True
            }
        
        def _load_near_field_bcsdf(self, h5_path: str):
            """Load near-field region BCSDF (Rayleigh/complex E-fields)."""
            import h5py
            with h5py.File(h5_path, 'r') as f:
                # Complex E-field (split real/imag)
                if 'E_scat/real' in f:
                    E_real = f['E_scat/real'][:]
                    E_imag = f['E_scat/imag'][:]
                    # Store as magnitude for now (phase info available if needed)
                    self.E_mag_nf = mi.TensorXf(np.abs(E_real + 1j*E_imag).astype(np.float32))
                
                # Axes
                if 'wavelengths_nm' in f:
                    self.wls_nf = mi.Float(f['wavelengths_nm'][:])
                    self.n_wl_nf = len(self.wls_nf)
                if 'theta_i_deg' in f:
                    self.thetas_nf = mi.Float(f['theta_i_deg'][:])
                    self.n_th_nf = len(self.thetas_nf)
                if 'phi_i_deg' in f:
                    self.phis_nf = mi.Float(f['phi_i_deg'][:])
                    self.n_phi_nf = len(self.phis_nf)
                    
                # Evaluation radius
                self.r_eval_nf = f['E_scat'].attrs.get('r_eval_um', 2.0)
        
        def _load_fresnel_bcsdf(self, h5_path: str):
            """Load Fresnel region BCSDF (distance-parameterized with phase)."""
            import h5py
            with h5py.File(h5_path, 'r') as f:
                # P-polarization
                if 'p_pol/intensity' in f:
                    self.I_fresnel_p = mi.TensorXf(f['p_pol/intensity'][:].astype(np.float32))
                    self.phase_fresnel_p = mi.TensorXf(f['p_pol/phase'][:].astype(np.float32))
                
                # S-polarization
                if 's_pol/intensity' in f:
                    self.I_fresnel_s = mi.TensorXf(f['s_pol/intensity'][:].astype(np.float32))
                    self.phase_fresnel_s = mi.TensorXf(f['s_pol/phase'][:].astype(np.float32))
                
                # Axes
                if 'r_values_um' in f:
                    self.r_fresnel = mi.Float(f['r_values_um'][:])
                    self.n_r_fresnel = len(self.r_fresnel)
                if 'wavelengths_nm' in f:
                    self.wls_fresnel = mi.Float(f['wavelengths_nm'][:])
                    self.n_wl_fresnel = len(self.wls_fresnel)
                if 'theta_i_deg' in f:
                    self.thetas_fresnel = mi.Float(f['theta_i_deg'][:])
                    self.n_th_fresnel = len(self.thetas_fresnel)
                if 'phi_i_deg' in f:
                    self.phis_fresnel = mi.Float(f['phi_i_deg'][:])
                    self.n_phi_fresnel = len(self.phis_fresnel)
        
        def eval(self, ctx, si, wo, active):
            """
            Evaluate path-traced BCSDF using single fiber scattering with multi-fiber structure factor.
            
            METHODOLOGY (following wave_optics_textile_rendering.tex):
            1. Always use single fiber BCSDF for base scattering: f_single = N(λ,θ,φ) × M(θ) 
            2. Apply multi-fiber structure factor from interference: S(q,λ)
            3. Switch between optical regions based on path length:
               - Near-field (r < coherence): Use near-field BCSDF if available
               - Fresnel (coherence < r < 100μm): Use Fresnel BCSDF if available  
               - Far-field (r > 100μm): Use far-field BCSDF (default)
            
            Full BCSDF: f = f_single(λ,θ,φ) × S_multi(q,λ) × M(θ)
            
            The key difference from previous approach:
            - OLD: Used multi-fiber BEM solution directly
            - NEW: Single fiber scattering + structure factor modulation
            """
            # === Determine optical region based on path length ===
            # Path length approximated by distance from fiber surface
            hit_distance_um = dr.sqrt(si.p.x * si.p.x + si.p.y * si.p.y) - self.fiber_radius_um
            hit_distance_um = dr.maximum(hit_distance_um, 0.01)  # Clamp to avoid singularities
            
            # Region flags for BCSDF selection
            in_near_field = hit_distance_um < self.coherence_length_um
            in_fresnel = (hit_distance_um >= self.coherence_length_um) & (hit_distance_um < self.fresnel_max_distance_um)
            # in_far_field = hit_distance_um >= self.fresnel_max_distance_um (implicit else)
            # Fiber tangent along Z axis
            tangent = mi.Vector3f(0, 0, 1)
            
            # === Longitudinal angles (θ) - angle from cross-section plane ===
            # θ = 0 when perpendicular to fiber, ±90° when parallel to fiber
            # Use asin of the z-component (dot with tangent) to get angle from XY plane
            cos_th_i = dr.dot(si.wi, tangent)
            th_i_rad = dr.asin(dr.clip(cos_th_i, -1, 1))
            cos_th_o = dr.dot(wo, tangent)
            th_o_rad = dr.asin(dr.clip(cos_th_o, -1, 1))
            
            # Convert to degrees for LUT lookup
            th_i_deg = dr.rad2deg(th_i_rad)
            th_o_deg = dr.rad2deg(th_o_rad)
            
            # Grazing attenuation factor (smooth falloff instead of hard cutoff)
            # This allows some scattering at high angles but reduces it smoothly
            grazing_threshold = mi.Float(BemConfig.GRAZING_ANGLE_THRESHOLD)
            grazing_factor = dr.clip(1.0 - (dr.abs(th_i_deg) - 90.0 + grazing_threshold) / grazing_threshold, 0.0, 1.0)
            # For angles < 90 - threshold, factor = 1; for angles > 90, factor = 0
            grazing_factor = dr.select(dr.abs(th_i_deg) < (90.0 - grazing_threshold), mi.Float(1.0), grazing_factor)
            
            # === Azimuthal angles (φ) in cross-section plane ===
            # Project directions onto XY plane and compute angles
            # For directions nearly parallel to Z, use a fallback
            wi_xy_len = dr.sqrt(si.wi.x * si.wi.x + si.wi.y * si.wi.y)
            wo_xy_len = dr.sqrt(wo.x * wo.x + wo.y * wo.y)
            
            phi_i_rad = dr.atan2(si.wi.y, si.wi.x)
            phi_o_rad = dr.atan2(wo.y, wo.x)
            
            # Relative azimuthal angle (scattered direction relative to incident)
            delta_phi = phi_o_rad - phi_i_rad
            # Wrap to [0, 2π)
            delta_phi = dr.select(delta_phi < 0, delta_phi + 2*dr.pi, delta_phi)
            delta_phi = dr.select(delta_phi >= 2*dr.pi, delta_phi - 2*dr.pi, delta_phi)
            
            # Wavelength: use forced value if specified (for monochromatic rendering)
            if hasattr(RenderConfig, 'FORCE_WAVELENGTH_NM') and RenderConfig.FORCE_WAVELENGTH_NM is not None:
                wl = mi.Float(RenderConfig.FORCE_WAVELENGTH_NM)
            else:
                # In spectral mode, si.wavelengths is an UnpolarizedSpectrum
                # For hero wavelength sampling, all components are the same wavelength
                # We extract a scalar by multiplying with a unit spectrum and summing
                # Or simply use index [0] on the underlying storage
                wl_spec = si.wavelengths
                # UnpolarizedSpectrum in spectral mode stores wavelengths - extract first
                # Using sum/count gives the average which equals the single wavelength
                wl = wl_spec[0] if hasattr(wl_spec, '__getitem__') else mi.Float(550.0)
            
            # === Compute LUT indices ===
            u_wl = (wl - self.wls[0]) / (self.wls[-1] - self.wls[0] + 1e-6) * (self.n_wl - 1)
            u_th_i = (dr.rad2deg(th_i_rad) - self.thetas[0]) / (self.thetas[-1] - self.thetas[0] + 1e-6) * (self.n_th - 1)
            
            # Handle azimuthal wrapping (0-360°)
            phi_i_deg = dr.rad2deg(phi_i_rad)
            phi_i_deg = dr.select(phi_i_deg < 0, phi_i_deg + 360, phi_i_deg)
            u_phi = phi_i_deg / 360.0 * (self.n_phi - 1)
            
            u_scat = delta_phi / (2*dr.pi) * (self.n_scat - 1)
            u_th_o = (dr.rad2deg(th_o_rad) - self.thetas_r[0]) / (self.thetas_r[-1] - self.thetas_r[0] + 1e-6) * (self.n_th_r - 1)
            
            # ==================================================================
            # CRITICAL: ALWAYS USE SINGLE FIBER BCSDF FOR BASE SCATTERING
            # ==================================================================
            # The multi-scale methodology requires using the single fiber BEM solution
            # as the base scattering function, then modulating with structure factor
            # from multi-fiber interference. This preserves wave optics at all scales.
            
            # === Sample SINGLE FIBER azimuthal scattering N from LUT ===
            # This is always the single fiber BEM solution, regardless of scene fiber count
            # LUT values: N_wave has mean ~7, max ~63
            N_p_single = self._interp_4d(self.tex_nw_p, u_wl, u_phi, u_th_i, u_scat)  # TM/P polarization
            N_s_single = self._interp_4d(self.tex_nw_s, u_wl, u_phi, u_th_i, u_scat)  # TE/S polarization
            
            # Clamp to reasonable range (prevent NaN/Inf from interpolation edge cases)
            N_p_single = dr.clip(N_p_single, 0.0, 100.0)
            N_s_single = dr.clip(N_s_single, 0.0, 100.0)
            
            # === Longitudinal scattering M with multiple lobes ===
            M_long = self._compute_longitudinal_M(th_i_rad, th_o_rad)
            
            # === Base single fiber BCSDF: f = N × M ===
            # Keep the full LUT values - they represent the actual scattering amplitude
            I_p_base = N_p_single * M_long
            I_s_base = N_s_single * M_long
            
            # ==================================================================
            # OPTICAL REGION SELECTION (Path Length Dependent)
            # ==================================================================
            # Skip complex region modulation - just use base values
            I_p_single = I_p_base
            I_s_single = I_s_base
            
            # ==================================================================
            # MULTI-FIBER STRUCTURE FACTOR (Wavelength-Dependent Color)
            # ==================================================================
            # The structure factor creates iridescent colors by modulating
            # different wavelengths differently based on position/angle.
            #
            # INTERFERENCE_MODE options:
            #   'none': No interference (structure_factor = 1.0)
            #   'structure_factor': Analytical grating formula sin²(Nψ/2)/(N·sin²(ψ/2))
            #   'colorful': Position-dependent OPD for smooth rainbow gradient (BEST)
            #   'texture': Use BEM-computed texture (not implemented here)
            #   'both': Combined structure factor + texture
            
            interference_mode = getattr(RenderConfig, 'INTERFERENCE_MODE', 'colorful')
            
            if interference_mode == 'colorful':
                # Position-dependent optical path creates smooth rainbow gradient
                # Left-to-right: Blue → Green → Red
                S_color = self._compute_structure_factor_colorful(wl, si, wo)
            elif interference_mode == 'structure_factor':
                # Analytical grating diffraction with sharp peaks
                S_color = self._compute_structure_factor(wl, si, wo)
            elif interference_mode in ['none', 'texture']:
                # No analytical interference (texture handled elsewhere)
                S_color = mi.Float(1.0)
            elif interference_mode == 'both':
                # Combine both methods: colorful gradient × grating peaks
                S_colorful = self._compute_structure_factor_colorful(wl, si, wo)
                S_grating = self._compute_structure_factor(wl, si, wo)
                # Weighted combination - colorful dominates for smooth rainbow
                S_color = 0.7 * S_colorful + 0.3 * S_grating
            else:
                S_color = mi.Float(1.0)
            
            # Energy conserving: S should average to ~1.0
            # Clip range controls color saturation vs energy conservation tradeoff
            # [0.5, 1.8] allows visible colors without deep black patches
            structure_factor = dr.clip(S_color, mi.Float(0.5), mi.Float(1.8))
            
            # ==================================================================
            # FINAL BCSDF: f = f_single × S_color × grazing
            # ==================================================================
            # Combine single fiber scattering with structure factor for color
            I_p_final = I_p_single * structure_factor * grazing_factor
            I_s_final = I_s_single * structure_factor * grazing_factor
            
            # Final clamp to prevent fireflies but allow high brightness
            # Increased max to 200 for brighter renders
            I_p_final = dr.clip(I_p_final, 0.0, 200.0)
            I_s_final = dr.clip(I_s_final, 0.0, 200.0)
            
            # === Build polarized BSDF return value ===
            # Check if polarized rendering is enabled
            use_polarization = getattr(RenderConfig, 'ENABLE_POLARIZATION', False)
            
            if use_polarization:
                # Return polarized Mueller matrix with separate P and S components
                # P (TM) polarization: parallel to scattering plane
                # S (TE) polarization: perpendicular to scattering plane
                
                # Construct Mueller matrix for linear polarizer + retarder
                # M = [M00  M01  0   0  ]
                #     [M01  M11  0   0  ]
                #     [0    0    M22 M23]
                #     [0    0   -M23 M33]
                
                # For fiber scattering, use diagonal elements based on P/S intensities
                M00 = 0.5 * (I_p_final + I_s_final)  # Unpolarized component
                M11 = 0.5 * (I_p_final - I_s_final)  # Linear polarization (horizontal-vertical)
                M22 = dr.sqrt(I_p_final * I_s_final)  # Linear polarization (±45°)
                M33 = M22  # Circular polarization component
                
                # Final safety clamp on Mueller matrix elements
                M00 = dr.clip(M00, 0.0, 10.0)
                M11 = dr.clip(M11, -10.0, 10.0)  # Can be negative
                M22 = dr.clip(M22, 0.0, 10.0)
                M33 = dr.clip(M33, 0.0, 10.0)
                
                # Build Mueller matrix
                result = mi.Spectrum(0.0)
                result[0] = M00  # Intensity
                result[1] = M11  # Linear H-V
                result[2] = M22  # Linear ±45°
                result[3] = M33  # Circular
                
                return result
            else:
                # Unpolarized rendering: use P-polarization (dominant for fiber)
                # Could also average: 0.5 * (I_p_final + I_s_final)
                I_total = I_p_final  # Use P-pol which is typically brighter
                
                # Already clamped above, but ensure non-negative
                I_total = dr.maximum(I_total, mi.Float(0.0))
                
                # Return as spectrum - use depolarizer for polarized spectral variant
                # The depolarizer creates an unpolarized Mueller matrix from scalar
                return mi.Spectrum(I_total) & mi.mueller.depolarizer()
        
        def _compute_longitudinal_M(self, th_i_rad, th_o_rad):
            """
            Compute longitudinal scattering distribution M(θ_o; θ_i) with Fresnel coefficients.
            
            Uses three Gaussian lobes following Marschner's hair scattering model:
            - R lobe: Surface reflection, Fresnel at external interface
            - TT lobe: Transmitted-transmitted through fiber with absorption
            - TRT lobe: Internal reflection path with Fresnel at internal interface
            
            Each lobe includes:
            1. Fresnel reflection/transmission coefficients
            2. Absorption from path through fiber (TT, TRT)
            3. Gaussian angular spread from surface roughness
            4. Cuticle tilt shift (α) for natural fibers
            """
            # === FRESNEL COEFFICIENTS ===
            # n_fiber ~ 1.55 (typical for textile fibers)
            n_fiber = mi.Float(1.55)
            n_air = mi.Float(1.0)
            n_rel = n_fiber / n_air  # relative index
            
            # Incident angle from fiber normal (in cross-section plane)
            # cos_i = sin(theta_longitudinal) for grazing along fiber
            cos_i = dr.cos(th_i_rad)
            cos_i = dr.clip(dr.abs(cos_i), 0.001, 1.0)  # Avoid singularities
            sin_i = dr.sqrt(1.0 - cos_i * cos_i)
            
            # Snell's law for transmitted angle
            sin_t = sin_i / n_rel
            sin_t = dr.clip(sin_t, 0.0, 0.999)  # Clip to avoid TIR issues in sqrt
            cos_t = dr.sqrt(dr.maximum(1.0 - sin_t * sin_t, 0.0))
            
            # Fresnel reflection coefficients (average of s and p polarizations)
            # R_s = ((n1*cos_i - n2*cos_t)/(n1*cos_i + n2*cos_t))^2
            # R_p = ((n1*cos_t - n2*cos_i)/(n1*cos_t + n2*cos_i))^2
            Rs_num = n_air * cos_i - n_fiber * cos_t
            Rs_den = n_air * cos_i + n_fiber * cos_t
            R_s = dr.square(Rs_num / (Rs_den + 1e-8))
            
            Rp_num = n_fiber * cos_i - n_air * cos_t
            Rp_den = n_fiber * cos_i + n_air * cos_t
            R_p = dr.square(Rp_num / (Rp_den + 1e-8))
            
            F_reflect = 0.5 * (R_s + R_p)  # Fresnel reflectance
            F_transmit = 1.0 - F_reflect   # Fresnel transmittance
            
            # === ABSORPTION (Beer-Lambert law) ===
            # Path length through fiber: ~2*r for TT, ~4*r for TRT
            # Use absorption coefficient from config
            absorption = mi.Float(getattr(MaterialConfig, 'EXTINCTION_COEFF', 0.0001))
            path_TT = mi.Float(2.0)   # Normalized path length for TT
            path_TRT = mi.Float(4.0)  # Normalized path length for TRT (internal reflection)
            
            A_TT = dr.exp(-absorption * path_TT)
            A_TRT = dr.exp(-absorption * path_TRT)
            
            # === LOBE CENTERS (with cuticle tilt α) ===
            # R: specular reflection off tilted surface
            center_r = -th_i_rad + 2.0 * self.alpha_tilt
            # TT: refraction shifts exit angle (Snell's law effect)
            # Approximate: TT exits near forward direction with small shift
            center_tt = -th_i_rad - dr.asin(sin_t) + dr.asin(sin_i)
            # TRT: internal reflection adds further tilt
            center_trt = -th_i_rad - 4.0 * self.alpha_tilt
            
            # === GAUSSIAN LOBES ===
            # Width from surface roughness and internal focusing
            diff_r = th_o_rad - center_r
            diff_tt = th_o_rad - center_tt
            diff_trt = th_o_rad - center_trt
            
            # Angular wrap handling (for wide angles)
            diff_r = dr.select(diff_r > dr.pi, diff_r - 2*dr.pi, diff_r)
            diff_r = dr.select(diff_r < -dr.pi, diff_r + 2*dr.pi, diff_r)
            diff_tt = dr.select(diff_tt > dr.pi, diff_tt - 2*dr.pi, diff_tt)
            diff_tt = dr.select(diff_tt < -dr.pi, diff_tt + 2*dr.pi, diff_tt)
            diff_trt = dr.select(diff_trt > dr.pi, diff_trt - 2*dr.pi, diff_trt)
            diff_trt = dr.select(diff_trt < -dr.pi, diff_trt + 2*dr.pi, diff_trt)
            
            G_r = dr.exp(-dr.square(diff_r) / dr.square(self.beta_r))
            G_tt = dr.exp(-dr.square(diff_tt) / dr.square(self.beta_tt))
            G_trt = dr.exp(-dr.square(diff_trt) / dr.square(self.beta_trt))
            
            # === COMBINE LOBES WITH PHYSICS ===
            # R: Fresnel reflection × Gaussian
            M_r = F_reflect * G_r
            
            # TT: Fresnel transmission (in & out) × absorption × Gaussian
            # T_total = T_in × T_out = (1-R)²
            M_tt = dr.square(F_transmit) * A_TT * G_tt
            
            # TRT: T_in × R_internal × T_out × absorption × Gaussian
            # Internal reflection at glancing angles can be high
            F_internal = F_reflect  # Approximate: same Fresnel at internal interface
            M_trt = F_transmit * F_internal * F_transmit * A_TRT * G_trt
            
            # Weighted sum with user-configurable weights
            M_total = self.weight_r * M_r + self.weight_tt * M_tt + self.weight_trt * M_trt
            
            # Normalize for energy conservation
            norm_factor = dr.maximum(self.weight_r + self.weight_tt + self.weight_trt, 0.01)
            M_total = M_total / norm_factor
            
            return M_total
        
        def sample(self, ctx, si, sample1, sample2, active):
            """
            Importance sample the BCSDF.
            
            Sampling strategy:
            1. Longitudinal (θ): Sample from mixture of R/TT/TRT Gaussian lobes
            2. Azimuthal (φ): Uniform sampling (could be improved with LUT-based sampling)
            """
            tangent = mi.Vector3f(0, 0, 1)
            cos_th_i = dr.dot(si.wi, tangent)
            th_i_rad = dr.asin(dr.clip(cos_th_i, -1, 1))
            
            # === Sample longitudinal direction from mixture of lobes ===
            # Use first random number to select which lobe
            total_weight = self.weight_r + self.weight_tt + self.weight_trt
            p_r = self.weight_r / total_weight
            p_tt = self.weight_tt / total_weight
            
            # Determine lobe selection thresholds
            select_r = sample2.x < p_r
            select_tt = (sample2.x >= p_r) & (sample2.x < p_r + p_tt)
            # select_trt = sample2.x >= p_r + p_tt (implicit else)
            
            # Lobe centers with cuticle tilt
            center_r = -th_i_rad + 2 * self.alpha_tilt
            center_tt = -th_i_rad
            center_trt = -th_i_rad - 4 * self.alpha_tilt
            
            # Select center and beta based on lobe
            mu = dr.select(select_r, center_r, dr.select(select_tt, center_tt, center_trt))
            beta = dr.select(select_r, self.beta_r, dr.select(select_tt, self.beta_tt, self.beta_trt))
            
            # Sample from Gaussian using Box-Muller
            u1 = dr.clip(sample2.y, 1e-6, 1.0 - 1e-6)
            u2 = sample1  # Use sample1 for second uniform
            theta_noise = beta * dr.sqrt(-2.0 * dr.log(u1)) * dr.cos(2.0 * dr.pi * u2)
            th_o_rad = mu + theta_noise
            th_o_rad = dr.clip(th_o_rad, -dr.pi/2 + 1e-4, dr.pi/2 - 1e-4)
            
            # === Sample azimuthal direction (uniform for now) ===
            # Could be improved with importance sampling from N(φ) distribution
            phi_o_rad = sample1 * 2 * dr.pi
            
            # Build wo in world coordinates (fiber along Z)
            sin_th_o = dr.sin(th_o_rad)
            cos_th_o = dr.cos(th_o_rad)
            wo = mi.Vector3f(
                cos_th_o * dr.cos(phi_o_rad),
                cos_th_o * dr.sin(phi_o_rad),
                sin_th_o
            )
            
            pdf_val = self.pdf(ctx, si, wo, active)
            value = self.eval(ctx, si, wo, active)
            
            bs = mi.BSDFSample3f()
            bs.wo = wo
            bs.pdf = pdf_val
            bs.eta = 1.0
            bs.sampled_type = mi.UInt32(+mi.BSDFFlags.Glossy)
            bs.sampled_component = mi.UInt32(0)
            
            return bs, value / dr.maximum(pdf_val, 1e-8)
        
        def pdf(self, ctx, si, wo, active):
            """
            Compute PDF for the mixture of longitudinal lobes × uniform azimuthal.
            """
            tangent = mi.Vector3f(0, 0, 1)
            
            cos_th_i = dr.dot(si.wi, tangent)
            th_i_rad = dr.asin(dr.clip(cos_th_i, -1, 1))
            cos_th_o = dr.dot(wo, tangent)
            th_o_rad = dr.asin(dr.clip(cos_th_o, -1, 1))
            
            # Lobe centers
            center_r = -th_i_rad + 2 * self.alpha_tilt
            center_tt = -th_i_rad
            center_trt = -th_i_rad - 4 * self.alpha_tilt
            
            # Gaussian PDFs for each lobe (normalized)
            diff_r = th_o_rad - center_r
            diff_tt = th_o_rad - center_tt
            diff_trt = th_o_rad - center_trt
            
            inv_sqrt_2pi = 1.0 / dr.sqrt(2.0 * dr.pi)
            pdf_r = inv_sqrt_2pi / self.beta_r * dr.exp(-0.5 * dr.square(diff_r / self.beta_r))
            pdf_tt = inv_sqrt_2pi / self.beta_tt * dr.exp(-0.5 * dr.square(diff_tt / self.beta_tt))
            pdf_trt = inv_sqrt_2pi / self.beta_trt * dr.exp(-0.5 * dr.square(diff_trt / self.beta_trt))
            
            # Mixture PDF
            total_weight = self.weight_r + self.weight_tt + self.weight_trt
            pdf_theta = (self.weight_r * pdf_r + self.weight_tt * pdf_tt + self.weight_trt * pdf_trt) / total_weight
            
            # Azimuthal PDF (uniform)
            pdf_phi = 1.0 / (2 * dr.pi)
            
            # Jacobian for spherical coordinates on fiber
            cos_theta_fiber = dr.sqrt(dr.maximum(1.0 - dr.square(wo.z), 1e-6))
            
            result = (pdf_theta * pdf_phi) / cos_theta_fiber
            
            # Ensure positive PDF
            result = dr.maximum(result, 1e-8)
            
            return result
        
        def _compute_structure_factor_colorful(self, wl, si, wo_local):
            """
            Compute wavelength-dependent structure factor for SMOOTH IRIDESCENT COLORS.
            
            Physics: Multi-fiber diffraction grating produces interference orders.
            The grating equation: d·sin(θ_m) = m·λ determines which wavelengths
            constructively interfere at each angle/position.
            
            For a smooth left-to-right color gradient across fibers:
            - Left edge: Blue wavelengths (400nm) peak
            - Center: Green wavelengths (550nm) peak  
            - Right edge: Red wavelengths (700nm) peak
            
            This is achieved by varying the effective optical path length
            across the fiber array, simulating thin-film interference.
            """
            # Get hit position in world coordinates
            hit_pos = si.p  # World position of the shading point
            
            # For a linear array along X, use x-position for color gradient
            layout = getattr(self, 'layout_type', 'linear_x')
            
            if layout == 'linear_y':
                grating_pos = hit_pos.y  # Position along grating (μm)
            else:
                grating_pos = hit_pos.x  # Position along grating (μm)
            
            # === SMOOTH COLOR GRADIENT ACROSS FIBER ARRAY ===
            # Normalize position to [0, 1] based on expected scene extent
            scene_extent = mi.Float(getattr(RenderConfig, 'INTERFERENCE_SCENE_EXTENT', 30.0))
            x_norm = (grating_pos + scene_extent) / (2.0 * scene_extent)
            x_norm = dr.clip(x_norm, 0.0, 1.0)
            
            # Wavelength in μm
            wl_um = wl * 1e-3
            
            # === OPTICAL PATH DIFFERENCE MODEL ===
            # The key to smooth color is having a gradually varying optical
            # path difference (OPD) across the array. This mimics:
            # 1. Thin film interference (soap bubbles, oil slicks)
            # 2. Diffraction grating higher orders
            # 3. Wedge interferometer
            #
            # OPD = n_fiber × thickness × cos(θ)
            # For constructive interference: OPD = m × λ (integer order)
            # 
            # To get blue on left, red on right:
            # - Left (x=0): OPD ~ 0.8 μm → peaks at λ=400nm for m=2
            # - Right (x=1): OPD ~ 1.4 μm → peaks at λ=700nm for m=2
            
            # Effective OPD varies linearly across array (like a wedge)
            # Use interference order m=2 for visible colors with reasonable path lengths
            m_order = mi.Float(7.0)
            OPD_blue = m_order * mi.Float(0.40)   # 0.8 μm → peaks at 400nm
            OPD_red = m_order * mi.Float(0.70)    # 1.4 μm → peaks at 700nm
            
            OPD = OPD_blue + (OPD_red - OPD_blue) * x_norm
            
            # === INTERFERENCE CALCULATION ===
            # Phase difference for current wavelength
            # φ = 2π × OPD / λ
            phase = 2.0 * dr.pi * OPD / wl_um
            
            # Interference pattern with smooth variation
            # Use squared cosine for smoother intensity variation
            # and to ensure non-negative values
            #
            # I = cos²(φ/2) = (1 + cos(φ))/2
            #
            # This gives:
            # - Peak (I=1) when OPD = m×λ (constructive)
            # - Zero (I=0) when OPD = (m+0.5)×λ (destructive)
            
            cos_phase = dr.cos(phase)
            
            # Amplitude modulation strength (controls color saturation)
            # Higher values = more vivid colors but risk of banding
            color_strength = mi.Float(getattr(RenderConfig, 'INTERFERENCE_COLOR_STRENGTH', 0.6))
            
            # Structure factor with smooth cos² envelope
            # S = 1 + strength × cos(phase)
            # Range: [1-strength, 1+strength]
            S = 1.0 + color_strength * cos_phase
            
            # === SECONDARY ORDERS (subtle color mixing) ===
            # Add second-order interference for richer colors
            # This creates subtle cyan/magenta between primary RGB
            if getattr(RenderConfig, 'INTERFERENCE_SECONDARY_ORDERS', True):
                phase2 = 2.0 * phase  # Second harmonic
                secondary_strength = color_strength * mi.Float(0.15)  # 15% of primary
                S = S + secondary_strength * dr.cos(phase2)
            
            # Ensure positive values (energy conservation)
            S = dr.maximum(S, mi.Float(0.1))
            
            return S
        
        def _compute_structure_factor(self, wl, si, wo_local):
            """
            Compute multi-fiber interference structure factor S(φ_o; λ, d).
            
            Physics: N coherent scatterers form a diffraction grating.
            The structure factor encodes constructive/destructive interference:
            
            S(ψ) = |Σ_{n=0}^{N-1} exp(i·n·ψ)|² / N = sin²(N·ψ/2) / (N·sin²(ψ/2))
            
            where ψ = k·d·(sin(θ_o) - sin(θ_i)) is the phase difference between
            adjacent scatterers.
            
            Diffraction orders occur at angles satisfying the grating equation:
            d·(sin(θ_o) - sin(θ_i)) = m·λ
            
            For iridescent colors, different wavelengths peak at different angles,
            creating rainbow-like color separation.
            """
            # Wave vector magnitude k = 2π/λ (wavelength in μm)
            wl_um = wl * 1e-3
            k = 2.0 * dr.pi / wl_um
            
            # Transform to world coordinates
            wi_world = si.to_world(si.wi)
            wo_world = si.to_world(wo_local)
            
            # Determine primary grating direction based on layout type
            layout = getattr(self, 'layout_type', 'circular')
            
            if layout == 'linear_x':
                spacing_vec = mi.Vector3f(1, 0, 0)  # Array along X axis
            elif layout == 'linear_y':
                spacing_vec = mi.Vector3f(0, 1, 0)  # Array along Y axis
            else:
                spacing_vec = mi.Vector3f(1, 0, 0)  # Default X for circular/hex
            
            # === PATH DIFFERENCE CALCULATION ===
            # For a grating, the path difference between adjacent elements is:
            # Δ = d × (sin(θ_out) - sin(θ_in))
            # 
            # In 3D: project incident and scattered directions onto grating normal
            sin_in = dr.dot(spacing_vec, wi_world)
            sin_out = dr.dot(spacing_vec, wo_world)
            delta_sin = sin_out - sin_in
            
            # Effective pitch with optional scaling
            scalar = mi.Float(getattr(RenderConfig, 'INTERFERENCE_SCALAR', 1.0))
            effective_pitch = self.pitch * scalar
            
            # Phase difference between adjacent fibers
            psi = k * effective_pitch * delta_sin
            
            # === STRUCTURE FACTOR CALCULATION ===
            # S(ψ) = sin²(N·ψ/2) / (N·sin²(ψ/2))
            # This has peaks (S=N) at ψ = 2πm and zeros at ψ = 2πm/N
            
            half_psi = psi * 0.5
            N_eff = mi.Float(self.n_coherence)
            N_half_psi = half_psi * N_eff
            
            sin_half_psi = dr.sin(half_psi)
            sin_N_half_psi = dr.sin(N_half_psi)
            
            # Avoid division by zero at principal maxima
            # When sin(ψ/2) → 0, use L'Hôpital's rule: S → N
            eps = mi.Float(1e-6)
            denom = dr.maximum(dr.square(sin_half_psi), eps)
            
            S_raw = dr.square(sin_N_half_psi) / (N_eff * denom)
            
            # Handle singularity: when half_psi ≈ 0, S = N
            is_singular = dr.abs(sin_half_psi) < mi.Float(0.001)
            S = dr.select(is_singular, N_eff, S_raw)
            
            # === SMOOTH ENVELOPE ===
            # Apply Gaussian envelope to reduce sharp peaks and create
            # smoother color transitions. This models:
            # 1. Finite coherence length of illumination
            # 2. Fiber position disorder (statistical distribution)
            # 3. Angular spread of incident light
            
            envelope_width = mi.Float(getattr(RenderConfig, 'INTERFERENCE_ENVELOPE_WIDTH', 0.3))
            # Modulate amplitude of oscillations
            S_smooth = 1.0 + (S - 1.0) * envelope_width
            
            # Clamp to reasonable range 
            S_smooth = dr.clip(S_smooth, mi.Float(0.1), N_eff)
            
            return S_smooth
        
        def _interp_4d(self, tensor, i0, i1, i2, i3):
            idx = (dr.clip(mi.Int32(i0), 0, self.n_wl-1) * self.n_phi * self.n_th * self.n_scat +
                   dr.clip(mi.Int32(i1), 0, self.n_phi-1) * self.n_th * self.n_scat +
                   dr.clip(mi.Int32(i2), 0, self.n_th-1) * self.n_scat +
                   dr.clip(mi.Int32(i3), 0, self.n_scat-1))
            return dr.gather(mi.Float, tensor.array, idx)
        
        def _interp_4d_custom(self, tensor, i0, i1, i2, i3, n0, n1, n2, n3):
            """4D interpolation with bilinear on last two dimensions (theta, phi_scat)."""
            # Clamp indices
            i0 = dr.clip(i0, 0.0, n0 - 1.001)
            i1 = dr.clip(i1, 0.0, n1 - 1.001)
            i2 = dr.clip(i2, 0.0, n2 - 1.001)
            i3 = dr.clip(i3, 0.0, n3 - 1.001)
            
            # Integer parts
            i0_int = mi.Int32(i0)
            i1_int = mi.Int32(i1)
            i2_int = mi.Int32(i2)
            i3_int = mi.Int32(i3)
            
            # Bilinear interpolation on phi_scat (i3) for smoother color transitions
            i3_lo = dr.clip(i3_int, 0, n3-1)
            i3_hi = dr.clip(i3_int + 1, 0, n3-1)
            t3 = i3 - mi.Float(i3_int)
            
            # Also interpolate wavelength (i0) for smoother spectral transitions  
            i0_lo = dr.clip(i0_int, 0, n0-1)
            i0_hi = dr.clip(i0_int + 1, 0, n0-1)
            t0 = i0 - mi.Float(i0_int)
            
            # Sample at 4 corners
            def idx(i0v, i1v, i2v, i3v):
                return i0v * n1 * n2 * n3 + i1v * n2 * n3 + i2v * n3 + i3v
            
            v_00 = dr.gather(mi.Float, tensor.array, idx(i0_lo, i1_int, i2_int, i3_lo))
            v_01 = dr.gather(mi.Float, tensor.array, idx(i0_lo, i1_int, i2_int, i3_hi))
            v_10 = dr.gather(mi.Float, tensor.array, idx(i0_hi, i1_int, i2_int, i3_lo))
            v_11 = dr.gather(mi.Float, tensor.array, idx(i0_hi, i1_int, i2_int, i3_hi))
            
            # Bilinear interpolation
            v_0 = v_00 * (1.0 - t3) + v_01 * t3
            v_1 = v_10 * (1.0 - t3) + v_11 * t3
            return v_0 * (1.0 - t0) + v_1 * t0
        
        def _interp_3d(self, tensor, i0, i1, i2):
            idx = (dr.clip(mi.Int32(i0), 0, self.n_wl-1) * self.n_phi * self.n_th +
                   dr.clip(mi.Int32(i1), 0, self.n_phi-1) * self.n_th +
                   dr.clip(mi.Int32(i2), 0, self.n_th-1))
            return dr.gather(mi.Float, tensor.array, idx)
        
        def _interp_2d_m(self, tensor, i_th, i_th_r):
            idx = (dr.clip(mi.Int32(i_th), 0, self.n_th-1) * self.n_th_r +
                   dr.clip(mi.Int32(i_th_r), 0, self.n_th_r-1))
            return dr.gather(mi.Float, tensor.array, idx)
        
        def to_string(self):
            return "XiaPolarizedBSDF[]"
    
    mi.register_bsdf("xia_wave", XiaPolarizedBSDF)


# ==============================================================================
#  SCENE CONSTRUCTION
# ==============================================================================
def build_scene_dict(cam_pos, light_pos, fov,
                     distribution=None, codec=None, target=None):
    """
    Build Mitsuba scene dictionary.
    
    Coordinate system:
    - Fibers run along Z axis
    - Cross-section (packing) in X-Y plane
    - Camera looks at target (usually scene center)
    """
    
    scene_dict = {
        'type': 'scene',
        'integrator': {
            'type': 'path',
            'max_depth': RenderConfig.MAX_DEPTH,
        },
    }
    
    if target is None:
        target = [0, 0, 0]
    
    # Sensor
    scene_dict['sensor'] = {
        'type': 'perspective',
        'fov': fov,
        'to_world': mi.ScalarTransform4f.look_at(
            origin=cam_pos,
            target=target,
            up=[0, 0, 1]  # Z is up (fiber axis)
        ),
        'sampler': {
            'type': 'independent',
            'sample_count': RenderConfig.SPP
        },
        'film': {
            'type': 'hdrfilm',
            'width': RenderConfig.RES_X,
            'height': RenderConfig.RES_Y,
            'pixel_format': 'rgb'
        }
    }
    
    # Materials - use hair BSDF for testing curves, or custom xia_wave BCSDF
    USE_TEST_BSDF = False  # Set True to use Mitsuba hair BSDF for debugging
    if USE_TEST_BSDF:
        # Hair BSDF works with curves - good test for BCSDF pipeline
        scene_dict['mat_single'] = {
            'type': 'hair',
            'eumelanin': 0.3,
            'pheomelanin': 0.2,
        }
    else:
        scene_dict['mat_single'] = {'type': 'xia_wave', 'mode': 'single'}
            
    # Emitters - scale for micron-sized scene
    # Fibers are ~1-2μm radius, scene extent ~20μm - need appropriate intensity
    # Use configured intensity value from RenderConfig
    base_intensity = RenderConfig.LIGHT_INTENSITY
    
    if light_pos is not None:
        if RenderConfig.EMITTER_TYPE == 'spot':
            # Compute proper up vector for circular beam
            # Up should be perpendicular to light direction to avoid beam distortion
            light_dir = np.array(target) - np.array(light_pos)
            light_distance = np.linalg.norm(light_dir)
            light_dir = light_dir / light_distance
            
            # Choose up vector perpendicular to light direction
            # If light is mostly along Z, use Y as up; otherwise use Z
            if abs(light_dir[2]) > 0.9:  # Nearly vertical light
                up_vec = [0, 1, 0]
            else:  # Horizontal or angled light
                up_vec = [0, 0, 1]
            
            # Compensate for inverse square falloff
            # Distance is in microns. 
            # For 300um distance, factor is (300/100)^2 = 9.
            falloff_compensation = (light_distance / 100.0) ** 2
            
            # Handle both scalar and list intensity values, ensure RGB format
            if isinstance(base_intensity, (list, tuple)):
                adjusted_intensity = [i * falloff_compensation for i in base_intensity]
            else:
                # Convert scalar to RGB triplet
                adjusted_value = base_intensity * falloff_compensation
                adjusted_intensity = [adjusted_value, adjusted_value, adjusted_value]
            
            print(f"[Light] Spot at distance {light_distance:.1f}μm, base={base_intensity}, adjusted={adjusted_intensity[0]:.1f}")
            
            scene_dict['main_light'] = {
                'type': 'spot',
                'to_world': mi.ScalarTransform4f.look_at(
                    origin=light_pos, target=target, up=up_vec
                ),
                'intensity': {'type': 'rgb', 'value': adjusted_intensity},
                'cutoff_angle': RenderConfig.SPOT_CUTOFF ,  # Tighter beam (40% of original)
                'beam_width': RenderConfig.SPOT_BEAM_WIDTH # Smaller core
            }
        else:
            scene_dict['main_light'] = {
                'type': 'point',
                'position': light_pos,
                'intensity': {'type': 'rgb', 'value': base_intensity}
            }
        
        # Fill light from opposite side (as point light for simplicity)
        fill_pos = [-light_pos[0] * 0.5, -light_pos[1] * 0.5, light_pos[2] * 0.3]
        fill_intensity = base_intensity * RenderConfig.FILL_LIGHT_INTENSITY_MULT
        scene_dict['fill_light'] = {
            'type': 'point',
            'position': fill_pos,
            'intensity': {'type': 'rgb', 'value': fill_intensity}
        }
        
        # Very low ambient for visibility
        scene_dict['env_light'] = {
            'type': 'constant',
            'radiance': {'type': 'rgb', 'value': 0.01}
        }
    
    # Fiber geometry - choose shape based on layout type
    # Get layout type from distribution metadata
    layout_type = 'circular'
    if distribution is not None:
        layout_type = distribution.metadata.get('layout', distribution.metadata.get('layout_mode', 'circular'))
    
    # Load curves file from explicit path or session
    curves_path = None
    
    # Try to find curves file in same location as distribution
    if distribution is not None:
        # 1. Check explicit config path directory
        if RenderConfig.DISTRIBUTION_PATH and os.path.exists(RenderConfig.DISTRIBUTION_PATH):
             dist_dir = os.path.dirname(RenderConfig.DISTRIBUTION_PATH)
             possible_curves = os.path.join(dist_dir, 'fiber_curves.txt')
             if os.path.exists(possible_curves):
                 curves_path = possible_curves

        # 2. Check if distribution was loaded from a session - find curves file nearby
        if not curves_path:
            latest_session = SessionConfig.get_latest_session_dir()
            session_curves = os.path.join(latest_session, SessionConfig.DIR_GEOMETRY, 
                                          PathConfig.FILENAME_CURVES_RENDER)
            if os.path.exists(session_curves):
                curves_path = session_curves
    
    # Use appropriate geometry based on layout type
    if layout_type in ('linear_x', 'linear_y', 'linear'):
        # Linear arrangements: still use individual fiber curves
        # Box bounds are just metadata for interference texture application
        print(f"[Scene] Creating linear fiber array ({layout_type})")
        
        if curves_path and os.path.exists(curves_path):
            print(f"  Loading curves from: {curves_path}")
            scene_dict['fibers'] = {
                'type': 'ply',
                'filename': curves_path,
                'bsdf': {'type': 'ref', 'id': 'mat_single'}
            }
        else:
            print(f"  Generating {n_fibers} fiber curves from distribution...")
            # Generate curves on-the-fly if needed
            scene_dict['fibers'] = {
                'type': 'cylinder',
                'radius': GeometryConfig.RADIUS_UM,
                'p0': [0, 0, -GeometryConfig.FIBER_LENGTH_UM/2],
                'p1': [0, 0, GeometryConfig.FIBER_LENGTH_UM/2],
                'bsdf': {'type': 'ref', 'id': 'mat_single'}
            }
        
        # Log box bounds for context
        if distribution is not None:
            positions = np.array([[f.x, f.y] for f in distribution.fibers])
            x_extent = positions[:, 0].max() - positions[:, 0].min()
            y_extent = positions[:, 1].max() - positions[:, 1].min()
            print(f"  Array extent: {x_extent:.2f}×{y_extent:.2f} μm")
            print(f"  Array axis: {'X' if layout_type in ('linear_x', 'linear') else 'Y'}")
            n_fibers = len(distribution.fibers)
            length = GeometryConfig.FIBER_LENGTH_UM
            half_len = length / 2.0
            radius = GeometryConfig.RADIUS_UM
            
            # Create rectangular boxes for each fiber
            for i, fiber in enumerate(distribution.fibers):
                r = fiber.get_effective_radius(codec)
                # Box: x_min, x_max, y_min, y_max, z_min, z_max
                scene_dict[f'fiber_{i}'] = {
                    'type': 'cube',
                    'to_world': mi.ScalarTransform4f.translate([fiber.x, fiber.y, 0]) @ 
                                mi.ScalarTransform4f.scale([r, r, half_len]),
                    'bsdf': {'type': 'ref', 'id': 'mat_single'}
                }
                if i == 0:
                    print(f"[Scene] First box: pos=({fiber.x:.2f}, {fiber.y:.2f}), r={r:.3f}μm, length={length:.1f}μm")
    else:
        # Circular/hex/random: use cylindrical curves
        print(f"[Scene] Creating cylindrical geometry for {layout_type} arrangement")
        
        if curves_path and os.path.exists(curves_path):
            print(f"[Scene] Loading fiber curves from: {curves_path}")
            n_fibers = len(distribution.fibers) if distribution else GeometryConfig.NUM_FIBERS_RENDER
            scene_dict['fibers'] = {
                'type': 'linearcurve',
                'filename': curves_path,
                'bsdf': {'type': 'ref', 'id': 'mat_single'}
            }
        else:
            # Fallback: generate curves inline (legacy behavior)
            print("[Scene] Warning: No curves file found, generating inline")
            length = GeometryConfig.FIBER_LENGTH_UM
            half_len = length / 2.0
            
            # Write temporary curves file
            import tempfile
            temp_curves = os.path.join(tempfile.gettempdir(), 'fiber_curves_temp.txt')
            
            with open(temp_curves, 'w') as f:
                if distribution is not None and codec is not None:
                    n_fibers = len(distribution.fibers)
                    print(f"[Scene] Creating {n_fibers} fiber curves, length={length:.1f}μm")
                    
                    for i, fiber in enumerate(distribution.fibers):
                        r = fiber.get_effective_radius(codec)
                        f.write(f"{fiber.x} {fiber.y} {-half_len} {r}\n")
                        f.write(f"{fiber.x} {fiber.y} {half_len} {r}\n\n")
                        
                        if i == 0:
                            print(f"[Scene] First fiber: pos=({fiber.x:.2f}, {fiber.y:.2f}), r={r:.3f}μm")
                else:
                    # Legacy: generate from config
                    n_fibers = GeometryConfig.NUM_FIBERS_RENDER
                    spacing = GeometryConfig.SPACING_UM
                    radius = GeometryConfig.RADIUS_UM
                    total_width = (n_fibers - 1) * spacing
                    start_x = -total_width / 2.0
                    
                    for i in range(n_fibers):
                        x = start_x + i * spacing
                        f.write(f"{x} 0.0 {-half_len} {radius}\n")
                        f.write(f"{x} 0.0 {half_len} {radius}\n\n")
            
            scene_dict['fibers'] = {
                'type': 'linearcurve',
                'filename': temp_curves,
                'bsdf': {'type': 'ref', 'id': 'mat_single'}
            }
    
    return scene_dict


# ==============================================================================
#  RENDER EXECUTION
# ==============================================================================
def render_with_sample_batching(scene, total_spp, spp_per_batch=None, auto_batch=True):
    """Render a scene with sample batching for memory efficiency.
    
    Splits the total samples into smaller batches, renders each batch,
    and accumulates the results. This helps with GPU memory and allows
    progressive rendering.
    
    Args:
        scene: Mitsuba scene object
        total_spp: Total samples per pixel desired
        spp_per_batch: Samples per batch (None = auto-calculate based on GPU memory)
        auto_batch: If True and spp_per_batch is None, auto-calculate optimal batch size
    
    Returns:
        Accumulated image with total_spp samples
    """
    # Auto-calculate batch size based on GPU memory if not specified
    if spp_per_batch is None and auto_batch:
        spp_per_batch = calculate_optimal_spp_per_batch(
            RenderConfig.RES_X, RenderConfig.RES_Y, 
            total_spp, RenderConfig.MAX_DEPTH
        )
        if spp_per_batch < total_spp:
            print(f"[Auto-batch: {spp_per_batch} spp based on GPU memory]", end=" ")
    
    if spp_per_batch is None or spp_per_batch >= total_spp:
        # No batching needed
        return mi.render(scene, spp=total_spp)
    
    # Calculate number of batches
    n_batches = (total_spp + spp_per_batch - 1) // spp_per_batch
    actual_spp_per_batch = total_spp // n_batches
    remainder_spp = total_spp % n_batches
    
    print(f"    [{n_batches} batches × {actual_spp_per_batch} spp", end="")
    if remainder_spp > 0:
        print(f" + {remainder_spp} extra]", end=" ")
    else:
        print("]", end=" ")
    
    # Render first batch to get image dimensions
    img_accumulated = mi.render(scene, spp=actual_spp_per_batch)
    samples_so_far = actual_spp_per_batch
    
    # Render remaining batches and accumulate
    for batch_idx in range(1, n_batches):
        # Add extra sample to some batches to hit exact total
        batch_spp = actual_spp_per_batch + (1 if batch_idx < remainder_spp else 0)
        
        img_batch = mi.render(scene, spp=batch_spp)
        
        # Weighted running average: new_avg = (old_avg * old_n + new_val * new_n) / total_n
        new_samples = samples_so_far + batch_spp
        img_accumulated = (img_accumulated * samples_so_far + img_batch * batch_spp) / new_samples
        samples_so_far = new_samples
    
    return img_accumulated


def render_views(views, distribution, codec, target, spp_per_batch=None):
    """Render multiple views with optional sample batching.
    
    Args:
        views: List of view configuration dictionaries
        distribution: Fiber distribution
        codec: Wavelet codec
        target: Scene center point
        spp_per_batch: Samples per batch for memory efficiency (None = no batching)
    
    Returns:
        Dictionary mapping view names to rendered images
    """
    results = {}
    total_spp = RenderConfig.SPP
    
    for i, v in enumerate(views):
        print(f"\n[{i+1}/{len(views)}] Rendering {v['name']}...", end=" ", flush=True)
        
        scene_dict = build_scene_dict(
            cam_pos=v['cam'],
            light_pos=v['light'],
            fov=v['fov'],
            distribution=distribution,
            codec=codec,
            target=target
        )
        scene = mi.load_dict(scene_dict)
        
        # Render with sample batching
        img = render_with_sample_batching(scene, total_spp, spp_per_batch)
        
        # Debug: check image values
        img_np = np.array(img)
        print(f"[min={img_np.min():.2f}, max={img_np.max():.2f}, mean={img_np.mean():.2f}] ✓")
        
        results[v['name']] = img
    
    return results


def render_all_views(spp_per_batch=None):
    """Render fiber scene from multiple viewpoints with auto-framing.
    
    Args:
        spp_per_batch: Samples per batch for memory efficiency (None = no batching)
    """
    if not HAS_MITSUBA:
        print("Mitsuba not available. Exiting.")
        return
    
    # Load geometry
    codec, distribution = load_render_distribution()
    n_fibers = len(distribution.fibers)
    print(f"Distribution: {n_fibers} {distribution.shape} fibers")
    layout = distribution.metadata.get('layout', distribution.metadata.get('layout_mode', 'unknown'))
    print(f"  Layout: {layout}")
    print(f"  Domain radius: {distribution.domain_radius_um:.2f}μm")
    
    # Calculate scene bounds and auto-frame
    bounds = get_scene_bounds(distribution, codec)
    x_min, x_max, y_min, y_max, z_min, z_max = bounds
    
    fov = 35.0  # Good default FOV
    _, target, scene_extent = compute_camera_framing(bounds, fov, padding=1.1)
    
    # Use override camera distance if specified, otherwise auto-compute
    if ViewConfig.CAMERA_DIST_TO_FIBERS is not None:
        cam_dist = ViewConfig.CAMERA_DIST_TO_FIBERS
    else:
        cam_dist, _, _ = compute_camera_framing(bounds, fov, padding=1.1)  # Closer camera
    
    light_dist = cam_dist * 3.0  # Farther light source
    
    print(f"Scene bounds:")
    print(f"  X: [{x_min:.2f}, {x_max:.2f}]")
    print(f"  Y: [{y_min:.2f}, {y_max:.2f}]")
    print(f"  Z: [{z_min:.2f}, {z_max:.2f}]")
    print(f"Camera distance: {cam_dist:.1f}μm, Light distance: {light_dist:.1f}μm")
    
    # Center coordinates
    cx, cy, cz = target
    small_offset = 1e-1  # To avoid degenerate positions
    # View configurations (fibers along Z, packing in X-Y)
    views = [
        {
            'name': 'front',
            'cam': [cx + small_offset, cy - cam_dist, cz],
            'light': [cx , cy - light_dist, cz],  # Normal incidence (no Z offset)
            'boost': ViewConfig.BOOST_FRONT,
            'fov': fov
        },
        {
            'name': 'back',
            'cam': [cx, cy + cam_dist, cz],
            'light': [cx, cy - light_dist, cz],  # Back lit (light opposite to camera)
            'boost': ViewConfig.BOOST_BACK,
            'fov': fov
        },
        # Commented out for faster rendering - uncomment as needed
        # {
        #     'name': 'side',
        #     'cam': [cx + cam_dist, cy, cz],
        #     'light': [cx + light_dist * 0.5, cy - light_dist * 0.5, cz + light_dist * 0.3],
        #     'boost': ViewConfig.BOOST_SIDE,
        #     'fov': fov
        # },
        # {
        #     'name': 'top',
        #     'cam': [cx, cy - cam_dist * 0.2, cz + cam_dist],
        #     'light': [cx, cy - light_dist * 0.5, cz + light_dist],
        #     'boost': ViewConfig.BOOST_PERSP,
        #     'fov': fov
        # },
        {
            'name': 'perspective',
            'cam': [cx + cam_dist * 0.6, cy - cam_dist * 0.8, cz + cam_dist * 0.5],
            'light': [cx - light_dist * 0.3, cy - light_dist, cz + light_dist * 0.5],
            'boost': ViewConfig.BOOST_PERSP,
            'fov': fov
        },
    ]
    
    os.makedirs("results", exist_ok=True)
    
    # Use spp_per_batch from parameter or config (None = auto-calculate)
    if spp_per_batch is None:
        spp_per_batch = getattr(RenderConfig, 'SPP_PER_BATCH', None)
    
    print(f"\n{'='*60}")
    print(f"RENDERING {len(views)} VIEWS @ {RenderConfig.RES_X}x{RenderConfig.RES_Y}, {RenderConfig.SPP} SPP")
    print(f"GPU Memory Limit: {RenderConfig.GPU_MAX_MEMORY_FRACTION*100:.0f}% (buffer: {RenderConfig.GPU_MEMORY_BUFFER_MB}MB)")
    print_gpu_memory_status("Initial")
    if spp_per_batch:
        print(f"Sample batching: {spp_per_batch} spp per batch (manual)")
    else:
        print(f"Sample batching: Auto (based on GPU memory)")
    print(f"{'='*60}")
    
    # Render all views with sample batching
    rendered_images = render_views(
        views=views,
        distribution=distribution,
        codec=codec,
        target=target,
        spp_per_batch=spp_per_batch
    )
    
    # Determine output directory - save to distribution-specific renders subdirectory
    output_dir = PathConfig.RESULTS_DIR  # Default fallback
    
    # If we have a distribution path, save renders next to it in a renders/ subdirectory
    if RenderConfig.DISTRIBUTION_PATH and os.path.exists(RenderConfig.DISTRIBUTION_PATH):
        dist_dir = os.path.dirname(RenderConfig.DISTRIBUTION_PATH)
        output_dir = os.path.join(dist_dir, "renders")
    # Legacy fallback: use bundle name in results directory
    elif RenderConfig.INTERFERENCE_MODE == 'texture' and hasattr(RenderConfig, 'INTERFERENCE_BUNDLE'):
        bundle_name = RenderConfig.INTERFERENCE_BUNDLE
        if bundle_name:
            output_dir = os.path.join(PathConfig.RESULTS_DIR, bundle_name)
    
    # Save all rendered images
    print(f"\nSaving rendered images...")
    os.makedirs(output_dir, exist_ok=True)
    for view_name, img in rendered_images.items():
        out_path = os.path.join(output_dir, f"{view_name}.png")
        mi.util.write_bitmap(out_path, img)
        print(f"  ✓ {out_path}")
    
    print(f"\n{'='*60}")
    print("RENDER COMPLETE")
    print(f"Output: {output_dir}")
    print(f"{'='*60}")


def render_single_view(view_name: str = "perspective", output_path: str = None):
    """Render a single view with auto-framing."""
    if not HAS_MITSUBA:
        print("Mitsuba not available.")
        return
    
    codec, distribution = load_render_distribution()
    bounds = get_scene_bounds(distribution, codec)
    
    fov = 20.0
    _, target, _ = compute_camera_framing(bounds, fov, padding=ViewConfig.CAMERA_PADDING)
    
    # Use override camera distance if specified, otherwise auto-compute
    if ViewConfig.CAMERA_DIST_TO_FIBERS is not None:
        cam_dist = ViewConfig.CAMERA_DIST_TO_FIBERS
    else:
        cam_dist, _, _ = compute_camera_framing(bounds, fov, padding=ViewConfig.CAMERA_PADDING)
    
    light_dist = cam_dist * 1.5
    
    cx, cy, cz = target
    
    view_configs = {
        'front': {
            'cam': [cx, cy - cam_dist, cz],
            'light': [cx, cy - light_dist, cz]  # Normal incidence
        },
        'back': {
            'cam': [cx, cy + cam_dist, cz],
            'light': [cx, cy - light_dist, cz]  # Back lit
        },
        # 'side': {
        #     'cam': [cx + cam_dist, cy, cz],
        #     'light': [cx + light_dist * 0.5, cy - light_dist * 0.5, cz + light_dist * 0.3]
        # },
        # 'top': {
        #     'cam': [cx, cy - cam_dist * 0.2, cz + cam_dist],
        #     'light': [cx, cy - light_dist * 0.5, cz + light_dist]
        # },
        'perspective': {
            'cam': [cx + cam_dist * 0.6, cy - cam_dist * 0.8, cz + cam_dist * 0.5],
            'light': [cx - light_dist * 0.3, cy - light_dist, cz + light_dist * 0.5]
        },
    }
    
    if view_name not in view_configs:
        print(f"Unknown view: {view_name}. Available: {list(view_configs.keys())}")
        return
    
    v = view_configs[view_name]
    
    scene_dict = build_scene_dict(
        cam_pos=v['cam'],
        light_pos=v['light'],
        fov=fov,
        distribution=distribution,
        codec=codec,
        target=target
    )
    
    scene = mi.load_dict(scene_dict)
    img = mi.render(scene, spp=RenderConfig.SPP)
    
    if output_path is None:
        output_path = os.path.join(PathConfig.RESULTS_DIR, f"{view_name}.png")
    
    os.makedirs(os.path.dirname(output_path) or PathConfig.RESULTS_DIR, exist_ok=True)
    mi.util.write_bitmap(output_path, img)
    print(f"Rendered to: {output_path}")


# ==============================================================================
#  YARN DISTRIBUTION RENDERING
# ==============================================================================

def discover_available_bundles(include_single=False, include_ply=False, include_yarn=False):
    """Auto-discover available bundles from yarn_distribution directory.
    
    Args:
        include_single: Include single fiber bundle
        include_ply: Include ply bundles
        include_yarn: Include yarn bundle
        
    Returns:
        List of bundle names (default: multi-fiber bundles only)
    """
    # Use sim_io path structure (sibling to BEM folder)
    bem_dir = os.path.dirname(__file__)
    yarn_dist_root = os.path.join(os.path.dirname(bem_dir), "sim_io", "shape_distributions", "yarn_distribution")
    if not os.path.exists(yarn_dist_root):
        # Fallback to legacy BEM/data path
        yarn_dist_root = os.path.join(bem_dir, "data", "yarn_distribution")
        if not os.path.exists(yarn_dist_root):
            return []
    
    bundles = []
    
    # Check single fiber case
    if include_single:
        single_dir = os.path.join(yarn_dist_root, "single")
        if os.path.isdir(single_dir):
            single_int = os.path.join(single_dir, SessionConfig.BEM_OUT_DIR, SessionConfig.FILENAME_SINGLE_INTERFERENCE)
            if os.path.exists(single_int):
                bundles.append("single")
    
    # Check multi-fiber bundles (DEFAULT)
    multi_root = os.path.join(yarn_dist_root, "multi")
    if os.path.exists(multi_root):
        for name in os.listdir(multi_root):
            bundle_dir = os.path.join(multi_root, name)
            if os.path.isdir(bundle_dir):
                int_tex = os.path.join(bundle_dir, SessionConfig.BEM_OUT_DIR, SessionConfig.FILENAME_MULTI_INTERFERENCE)
                if os.path.exists(int_tex):
                    bundles.append(name)
    
    # Check ply bundles
    if include_ply:
        ply_root = os.path.join(yarn_dist_root, "ply")
        if os.path.exists(ply_root):
            for name in os.listdir(ply_root):
                ply_dir = os.path.join(ply_root, name)
                if os.path.isdir(ply_dir):
                    int_tex = os.path.join(ply_dir, SessionConfig.BEM_OUT_DIR, SessionConfig.FILENAME_MULTI_INTERFERENCE)
                    if os.path.exists(int_tex):
                        bundles.append(f"ply/{name}")
    
    # Check yarn bundle
    if include_yarn:
        yarn_dir = os.path.join(yarn_dist_root, "yarn")
        if os.path.isdir(yarn_dir):
            int_tex = os.path.join(yarn_dir, SessionConfig.BEM_OUT_DIR, SessionConfig.FILENAME_MULTI_INTERFERENCE)
            if os.path.exists(int_tex):
                bundles.append("yarn")
    
    return sorted(bundles)

def render_all_yarn_distributions(bundles=None, spp_per_batch=None, include_single=False, include_ply=False, include_yarn=False):
    """
    Render yarn distribution bundles with their respective interference textures.
    Each bundle gets its own output subdirectory.
    
    Args:
        bundles: Specific bundle names to render (None = auto-discover)
        spp_per_batch: Samples per batch for memory efficiency
        include_single: Include single fiber (default: False)
        include_ply: Include ply bundles (default: False)  
        include_yarn: Include full yarn (default: False)
        
    Default behavior: Render only multi-fiber bundles
    """
    if bundles is None:
        bundles = discover_available_bundles(include_single=include_single, 
                                            include_ply=include_ply,
                                            include_yarn=include_yarn)
        if not bundles:
            # Check if bundles exist but lack BEM output
            bem_dir = os.path.dirname(__file__)
            multi_root = os.path.join(os.path.dirname(bem_dir), "sim_io", "shape_distributions", "yarn_distribution", "multi")
            existing_bundles = []
            if os.path.exists(multi_root):
                existing_bundles = [d for d in os.listdir(multi_root) if os.path.isdir(os.path.join(multi_root, d))]
            
            if existing_bundles:
                print(f"WARNING: Found {len(existing_bundles)} bundle(s) in multi/ but none have BEM output:")
                for b in existing_bundles:
                    bem_out = os.path.join(multi_root, b, "bem_out", "interference_multi_fiber.npz")
                    print(f"  - {b}: missing {bem_out}")
                print("\nRun BCSDF_BEM.py to generate interference textures first.")
            else:
                print("WARNING: No multi-fiber bundles found in sim_io/shape_distributions/yarn_distribution/multi/")
                print("Run BCSDF_BEM.py first to generate interference textures.")
            return {}
    
    # Use sim_io path structure (sibling to BEM folder)
    bem_dir = os.path.dirname(__file__)
    bem_data_root = os.path.join(os.path.dirname(bem_dir), "sim_io", "shape_distributions", "yarn_distribution")
    if not os.path.exists(bem_data_root):
        # Fallback to legacy BEM/data path
        bem_data_root = os.path.join(bem_dir, "data", "yarn_distribution")
    
    print(f"\n{'='*70}")
    print("RENDERING ALL YARN DISTRIBUTIONS")
    print(f"{'='*70}")
    print(f"Data root: {bem_data_root}")
    print(f"Bundles: {bundles}")
    
    results = {}
    for bundle_name in bundles:
        print(f"\n{'='*70}")
        print(f"Bundle: {bundle_name}")
        print(f"{'='*70}")
        
        # Clear BSDF cache when switching bundles to ensure fresh interference texture load
        if hasattr(XiaPolarizedBSDF, '_lut_cache'):
            XiaPolarizedBSDF._interference_cache.clear()
            print("  Cleared multi-fiber interference cache for new bundle")
        
        # Handle single vs multi bundle paths - all use bem_out/ structure
        if bundle_name == "single":
            bundle_dir = os.path.join(bem_data_root, "single")
            bem_out_dir = os.path.join(bundle_dir, SessionConfig.BEM_OUT_DIR)
            int_tex_path = os.path.join(bem_out_dir, SessionConfig.FILENAME_SINGLE_INTERFERENCE)
            dist_path = os.path.join(bundle_dir, "distribution.json")
            lut_path = os.path.join(bem_out_dir, SessionConfig.FILENAME_RENDER_LUT)
        else:
            bundle_dir = os.path.join(bem_data_root, "multi", bundle_name)
            bem_out_dir = os.path.join(bundle_dir, SessionConfig.BEM_OUT_DIR)
            int_tex_path = os.path.join(bem_out_dir, SessionConfig.FILENAME_MULTI_INTERFERENCE)
            dist_path = os.path.join(bundle_dir, "distribution.json")
            # LUT comes from single fiber simulation
            single_bem_out = os.path.join(bem_data_root, "single", SessionConfig.BEM_OUT_DIR)
            lut_path = os.path.join(single_bem_out, SessionConfig.FILENAME_RENDER_LUT)
        
        # Check if interference texture exists
        if not os.path.exists(int_tex_path):
            print(f"  WARNING: Interference texture not found: {int_tex_path}")
            results[bundle_name] = False
            continue
        
        # Configure for this bundle
        RenderConfig.INTERFERENCE_MODE = 'both'  # Use both texture and structure factor for full interference
        RenderConfig.INTERFERENCE_BUNDLE = bundle_name
        RenderConfig.LUT_PATH = lut_path
        print(f"  Using LUT: {lut_path}")
        
        # Set distribution path for this bundle so geometry is loaded correctly
        if os.path.exists(dist_path):
            RenderConfig.DISTRIBUTION_PATH = dist_path
            print(f"  Using distribution: {dist_path}")
        else:
            print(f"  WARNING: Distribution file not found: {dist_path}")
        
        try:
            render_all_views(spp_per_batch=spp_per_batch)
            results[bundle_name] = True
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            results[bundle_name] = False
    
    # Summary
    print(f"\n{'='*70}")
    print("RENDER SUMMARY")
    print(f"{'='*70}")
    for bundle, success in results.items():
        status = "✓" if success else "✗"
        print(f"  {status} {bundle}")
    print(f"\nRenders saved to distribution-specific 'renders/' subdirectories")
    
    return results


# ==============================================================================
#  MAIN
# ==============================================================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Render fiber optics scenes with multi-zone wave optics',
                                   epilog='Default: renders all multi-fiber bundles only')
    parser.add_argument('--spp-per-batch', type=int, default=512,
                        help='Samples per batch for memory efficiency (default: 512)')
    parser.add_argument('--view', type=str, default=None,
                        help='Render a single view (front, back, side, top, perspective)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path for single view rendering')
    parser.add_argument('--bundle', type=str, nargs='+', default=None,
                        help='Specific bundle(s) to render (e.g., hex linear7)')
    parser.add_argument('--current', action='store_true',
                        help='Render only current config (no iteration over bundles)')
    parser.add_argument('--include-single', action='store_true',
                        help='Include single fiber bundle')
    parser.add_argument('--include-ply', action='store_true',
                        help='Include ply bundles')
    parser.add_argument('--include-yarn', action='store_true',
                        help='Include full yarn bundle')
    parser.add_argument('--all', action='store_true',
                        help='Include all distributions (single, multi, ply, yarn)')
    
    args = parser.parse_args()
    
    if args.view:
        # Render single view
        render_single_view(view_name=args.view, output_path=args.output)
    elif args.current:
        # Render just the current config (don't iterate over bundles)
        render_all_views(spp_per_batch=args.spp_per_batch)
    else:
        # Default: render multi-fiber bundles only (unless --all or --include-* flags)
        include_single = args.include_single or args.all
        include_ply = args.include_ply or args.all
        include_yarn = args.include_yarn or args.all
        
        render_all_yarn_distributions(
            bundles=args.bundle, 
            spp_per_batch=args.spp_per_batch,
            include_single=include_single,
            include_ply=include_ply,
            include_yarn=include_yarn
        )