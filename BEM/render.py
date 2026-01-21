"""
Fiber Optics Renderer - Mitsuba Integration
Renders fiber arrays using wave optics BSDF with interference effects.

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
        Polarized Wave Optics Fiber BCSDF Model.
        
        Implements a bidirectional cross-section distribution function using:
        - BEM-computed azimuthal scattering N(φ_o; λ, θ_i, φ_i)
        - Gaussian longitudinal scattering M(θ_o; θ_i, β)
        - Fresnel-weighted polarization (S/P components)
        - Multi-fiber interference via structure factor S(φ_o; λ, d)
        
        The full BCSDF: f = N(λ, θ_i, φ_i, φ_o) × M(θ_o; θ_i) × S(φ_o; λ)
        
        Fiber tangent is along Z axis.
        Cross-section plane is X-Y.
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
            if 'num_fibers' in tex_data:
                self.n_coherence = mi.Float(float(tex_data['num_fibers']))
            elif 'num_fibers_sim' in tex_data:
                self.n_coherence = mi.Float(float(tex_data['num_fibers_sim']))
            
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
            print(f"  Reference wavelength: {tex_data.get('reference_wavelength_nm', 550.0)}nm")
            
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
            Evaluate multi-zone BCSDF with distance-dependent interference.
            
            Region selection based on distance from fiber surface:
            - Near-field (Rayleigh): r < coherence_length (~2μm)
              → Full coherence, use complex E/H fields if available
            - Fresnel (intermediate): coherence_length < r < ~100μm  
              → Partial coherence, use distance-parameterized BCSDF with phase
            - Far-field (Fraunhofer): r > ~100μm
              → Incoherent, use intensity-only BCSDF
            
            Components:
            - N: BEM-computed azimuthal scattering (wavelength-dependent)
            - M: Gaussian longitudinal scattering (R/TT/TRT lobes)
            - S_single: Single-fiber self-interference (intrinsic iridescence)
            - S_multi: Multi-fiber spatial interference (coherence-weighted)
            """
            # Compute distance from fiber surface to determine scattering region
            # For now, use a heuristic based on scene scale
            # TODO: Properly compute from ray-fiber distance when tracing curves
            hit_distance_um = dr.sqrt(si.p.x * si.p.x + si.p.y * si.p.y) - self.fiber_radius_um
            hit_distance_um = dr.maximum(hit_distance_um, 0.01)  # Clamp to avoid singularities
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
            
            # === Sample azimuthal scattering N from LUT (BEM-computed) ===
            N_p = self._interp_4d(self.tex_nw_p, u_wl, u_phi, u_th_i, u_scat)  # TM/P polarization
            N_s = self._interp_4d(self.tex_nw_s, u_wl, u_phi, u_th_i, u_scat)  # TE/S polarization
            
            # === Extinction cross-sections ===
            Cx_p = self._interp_3d(self.tex_cx_p, u_wl, u_phi, u_th_i)
            Cx_s = self._interp_3d(self.tex_cx_s, u_wl, u_phi, u_th_i)
            
            # === Longitudinal scattering M with multiple lobes ===
            M_long = self._compute_longitudinal_M(th_i_rad, th_o_rad)
            
            # === Scale by cross-section ratio ===
            # N is already normalized by cg_total in BEM preprocessing
            # Just apply cross-section modulation and longitudinal profile
            scale_p = Cx_p / dr.maximum(self.geom_diameter, 1e-6)
            scale_s = Cx_s / dr.maximum(self.geom_diameter, 1e-6)
            
            # Combine: f = N × M × (Cx/Cg)
            # Since N is pre-normalized, multiply by geom_diameter to get actual intensity
            I_p_scaled = N_p * self.geom_diameter * scale_p * M_long
            I_s_scaled = N_s * self.geom_diameter * scale_s * M_long
            
            # === Multi-Zone Scattering: Region Selection ===
            # Select scattering data based on distance from fiber surface
            use_near_field = self.has_near_field and (hit_distance_um < self.coherence_length_um)
            use_fresnel = self.has_fresnel and (hit_distance_um >= self.coherence_length_um) and \
                         (hit_distance_um < self.fresnel_max_distance_um)
            use_far_field = ~use_near_field & ~use_fresnel
            
            # Compute coherence weighting for smooth blending between regions
            # Near-field weight: exp decay from surface
            near_weight = dr.exp(-dr.square(hit_distance_um / self.coherence_length_um))
            
            # Fresnel-to-far transition: smooth blend
            far_blend = dr.clamp((hit_distance_um - self.coherence_length_um) / 
                                (self.fresnel_max_distance_um - self.coherence_length_um), 0.0, 1.0)
            fresnel_weight = (1.0 - near_weight) * (1.0 - far_blend)
            far_weight = far_blend
            
            # Apply region-specific modulation
            region_modulation_p = mi.Float(1.0)
            region_modulation_s = mi.Float(1.0)
            
            if self.has_near_field:
                # Near-field: enhanced coherent effects (constructive/destructive interference)
                # Complex E-field amplitude variations captured in pre-computed near-field data
                # For now, boost interference effects in near region
                near_boost = 1.0 + 0.5 * near_weight  # Up to 1.5x in near-field
                region_modulation_p *= near_boost
                region_modulation_s *= near_boost
            
            if self.has_fresnel:
                # Fresnel region: partial coherence with phase-dependent interference
                # Distance-dependent oscillations from Fresnel diffraction
                # Apply mild phase-dependent modulation
                fresnel_osc = 1.0 + 0.2 * fresnel_weight * dr.cos(2.0 * dr.pi * hit_distance_um / wl)
                region_modulation_p *= fresnel_osc
                region_modulation_s *= fresnel_osc
            
            # Far-field uses intensity-only BCSDF (current implementation)
            # No additional modulation needed
            
            # Apply region modulation to base intensity
            I_p_scaled *= region_modulation_p
            I_s_scaled *= region_modulation_s
            
            # === Multi-Scale Interference: Single-Fiber + Multi-Fiber ===
            # Always apply single-fiber interference (intrinsic fiber property)
            single_interference_p = mi.Float(1.0)
            single_interference_s = mi.Float(1.0)
            
            if self.use_single_fiber_interference:
                # Sample single-fiber interference texture (self-interference from boundary shape)
                # This captures intrinsic wavelength-dependent scattering variations
                u_s_wl = (wl - self.single_tex_wls[0]) / (self.single_tex_wls[-1] - self.single_tex_wls[0] + 1e-6) * (self.n_single_wl - 1)
                th_i_deg_abs = dr.abs(dr.rad2deg(th_i_rad))
                u_s_th = (th_i_deg_abs - self.single_tex_thetas[0]) / (self.single_tex_thetas[-1] - self.single_tex_thetas[0] + 1e-6) * (self.n_single_th - 1)
                
                single_phi_deg = dr.rad2deg(phi_i_rad)
                single_phi_deg = dr.select(single_phi_deg < 0, single_phi_deg + 360, single_phi_deg)
                u_s_phi = single_phi_deg / 360.0 * (self.n_single_phi - 1)
                u_s_scat = delta_phi / (2*dr.pi) * (self.n_single_scat - 1)
                
                single_int_p_raw = self._interp_4d_custom(self.single_int_p, u_s_wl, u_s_phi, u_s_th, u_s_scat,
                                                          self.n_single_wl, self.n_single_phi, self.n_single_th, self.n_single_scat)
                single_int_s_raw = self._interp_4d_custom(self.single_int_s, u_s_wl, u_s_phi, u_s_th, u_s_scat,
                                                          self.n_single_wl, self.n_single_phi, self.n_single_th, self.n_single_scat)
                
                # Apply direct amplification for visible iridescence
                single_scalar = getattr(RenderConfig, 'INTERFERENCE_SCALAR_SINGLE', 15.0)
                
                # Use power scaling for contrast enhancement to avoid negative values
                # large scalar -> higher contrast exponent
                single_power = dr.maximum(single_scalar * 0.1, 1.0)  # e.g. 15.0 -> 1.5 power
                single_interference_p = dr.power(dr.maximum(single_int_p_raw, 0.0), single_power)
                single_interference_s = dr.power(dr.maximum(single_int_s_raw, 0.0), single_power)
                
                # Apply to base BCSDF to get intrinsic fiber iridescence
                I_p_scaled = I_p_scaled * single_interference_p
                I_s_scaled = I_s_scaled * single_interference_s
            
            # === Multi-Fiber Effects ===
            # Two components: interference texture (near-field coupling) + structure factor (far-field diffraction)
            multi_interference_p = mi.Float(1.0)
            multi_interference_s = mi.Float(1.0)
            structure_factor = mi.Float(1.0)
            
            # A. INTERFERENCE TEXTURE: Near-field multi-fiber coupling
            # Empirical texture from BEM captures complex coupling effects
            # Apply with strong modulation to show visible color changes
            apply_texture = mi.Bool(False)
            if RenderConfig.INTERFERENCE_MODE in ['texture', 'both'] and self.use_texture:
                # DEBUG: Confirm we're in interference texture code path
                # Check if hit point is within interference region (for linear arrays)
                apply_texture = mi.Bool(True)
                coherence_weight = near_weight + 0.5 * fresnel_weight
                
                if self.has_box_bounds:
                    hit_x = si.p.x
                    hit_y = si.p.y
                    in_x = (hit_x >= self.box_x_min) & (hit_x <= self.box_x_max)
                    in_y = (hit_y >= self.box_y_min) & (hit_y <= self.box_y_max)
                    apply_texture = in_x & in_y
                
                u_t_wl = (wl - self.tex_wls[0]) / (self.tex_wls[-1] - self.tex_wls[0] + 1e-6) * (self.n_tex_wl - 1)
                th_i_deg_abs = dr.abs(dr.rad2deg(th_i_rad))
                u_t_th = (th_i_deg_abs - self.tex_thetas[0]) / (self.tex_thetas[-1] - self.tex_thetas[0] + 1e-6) * (self.n_tex_th - 1)
                
                tex_phi_deg = dr.rad2deg(phi_i_rad)
                tex_phi_deg = dr.select(tex_phi_deg < 0, tex_phi_deg + 360, tex_phi_deg)
                u_t_phi = tex_phi_deg / 360.0 * (self.n_tex_phi - 1)
                u_t_scat = delta_phi / (2*dr.pi) * (self.n_tex_scat - 1)
                
                tex_p = self._interp_4d_custom(self.tex_s_p, u_t_wl, u_t_phi, u_t_th, u_t_scat,
                                              self.n_tex_wl, self.n_tex_phi, self.n_tex_th, self.n_tex_scat)
                tex_s = self._interp_4d_custom(self.tex_s_s, u_t_wl, u_t_phi, u_t_th, u_t_scat,
                                              self.n_tex_wl, self.n_tex_phi, self.n_tex_th, self.n_tex_scat)
                
                # Use raw texture values directly - they naturally contain the correct interference ratio
                # Ratios < 1.0 darken (destructive), > 1.0 brighten (constructive)
                # No logarithmic compression to preserve full dynamic range and colors
                
                tex_p_enhanced = dr.maximum(tex_p, 0.0)
                tex_s_enhanced = dr.maximum(tex_s, 0.0)
                
                # Apply full strength (no coherence fade) to match reference images
                # Reference images show strong colors at all distances
                multi_interference_p = dr.select(apply_texture, tex_p_enhanced, mi.Float(1.0))
                multi_interference_s = dr.select(apply_texture, tex_s_enhanced, mi.Float(1.0))
                
                # Allow strong modulation for rainbow colors
                multi_interference_p = dr.clip(multi_interference_p, 0.0, 100.0)
                multi_interference_s = dr.clip(multi_interference_s, 0.0, 100.0)
            
            # B. STRUCTURE FACTOR: Far-field diffraction grating
            # Analytical computation from fiber positions captures rainbow grating effect
            if RenderConfig.INTERFERENCE_MODE in ['structure_factor', 'both']:
                S_raw = self._compute_structure_factor(wl, si, wo)
                
                # S_raw ranges from 0 (destructive) to N_coherence (constructive)
                # Normalize to [0, 1] then amplify for visible diffraction colors
                S_normalized = S_raw / dr.maximum(self.n_coherence, 1.0)
                
                # Map to strong intensity multiplier for rainbow diffraction
                # 0 → 0.1 (dark), 1 → 5.0 (bright peak)
                structure_factor = 0.1 + S_normalized * 4.9
                
                # Clamp to allow dramatic diffraction peaks
                structure_factor = dr.clip(structure_factor, 0.01, 20.0)
            
            # Combine multi-fiber effects
            # If we are in the texture region (near-field/box), use the specific texture (which includes structure factor)
            # Otherwise use the analytical structure factor (far-field approximation)
            # Avoid double counting by selecting one source
            
            multi_s_factor_p = dr.select(apply_texture, multi_interference_p, structure_factor)
            multi_s_factor_s = dr.select(apply_texture, multi_interference_s, structure_factor)
            
            # If mode is explicitly structure_factor only, apply_texture is False, so we use structure_factor
            # If mode is texture only, structure_factor is 1.0, and apply_texture handles box logic
            
            I_p_final = I_p_scaled * multi_s_factor_p * grazing_factor
            I_s_final = I_s_scaled * multi_s_factor_s * grazing_factor
            
            # Ensure non-negative
            I_p_final = dr.maximum(I_p_final, 0.0)
            I_s_final = dr.maximum(I_s_final, 0.0)
            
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
                
                # Build Mueller matrix
                result = mi.Spectrum(0.0)
                result[0] = M00  # Intensity
                result[1] = M11  # Linear H-V
                result[2] = M22  # Linear ±45°
                result[3] = M33  # Circular
                
                return result
            else:
                # Unpolarized rendering: average P and S intensities
                I_total = 0.5 * (I_p_final + I_s_final)
                
                # Return as spectrum with depolarizer
                return mi.mueller.depolarizer(I_total)
        
        def _compute_longitudinal_M(self, th_i_rad, th_o_rad):
            """
            Compute longitudinal scattering distribution M(θ_o; θ_i).
            
            Uses three Gaussian lobes following standard fiber scattering models:
            - R lobe: Surface reflection, centered at θ_o = -θ_i + 2α (specular)
            - TT lobe: Transmitted-transmitted, centered at θ_o = -θ_i (forward)
            - TRT lobe: Internal reflection, centered at θ_o = -θ_i - 4α
            
            The alpha tilt accounts for tilted cuticle scales on natural fibers.
            """
            # Lobe centers (with cuticle tilt α)
            # R: specular reflection off tilted surface
            center_r = -th_i_rad + 2 * self.alpha_tilt
            # TT: refraction through fiber (approximately forward)
            center_tt = -th_i_rad
            # TRT: internal reflection path
            center_trt = -th_i_rad - 4 * self.alpha_tilt
            
            # Gaussian lobes: M = exp(-(θ_o - μ)²/β²)
            diff_r = th_o_rad - center_r
            diff_tt = th_o_rad - center_tt
            diff_trt = th_o_rad - center_trt
            
            M_r = dr.exp(-dr.square(diff_r) / dr.square(self.beta_r))
            M_tt = dr.exp(-dr.square(diff_tt) / dr.square(self.beta_tt))
            M_trt = dr.exp(-dr.square(diff_trt) / dr.square(self.beta_trt))
            
            # Weighted sum of lobes
            M_total = self.weight_r * M_r + self.weight_tt * M_tt + self.weight_trt * M_trt
            
            # Normalize (approximate - exact normalization would integrate over hemisphere)
            # Using peak normalization for energy conservation
            norm_factor = self.weight_r + self.weight_tt + self.weight_trt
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
        
        def _compute_structure_factor(self, wl, si, wo_local):
            """
            Compute multi-fiber interference structure factor S(φ_o; λ, d).
            
            For N coherent scatterers with spacing d, the structure factor is:
            S = |Σ exp(i·k·d·n·(sin(φ_o) - sin(φ_i)))|² / N
              = sin²(N·ψ/2) / (N·sin²(ψ/2))
            
            where ψ = k·d·(sin(φ_o) - sin(φ_i)) is the phase difference.
            
            This produces characteristic diffraction peaks at angles satisfying:
            d·(sin(φ_o) - sin(φ_i)) = m·λ (grating equation)
            
            The geometry depends on layout_type:
            - linear_x, linear_y: Rectangular box, array along one axis
            - hex, circular, random: Circular distribution
            """
            # Wave vector magnitude k = 2π/λ (wavelength in μm)
            k = 2 * dr.pi / (wl * 1e-3)
            
            # Transform to world coordinates
            wi_world = si.to_world(si.wi)
            wo_world = si.to_world(wo_local)
            
            # Determine primary grating direction based on layout type
            layout = getattr(self, 'layout_type', 'circular')
            
            if layout == 'linear_x':
                # Array along X axis
                spacing_vec = mi.Vector3f(1, 0, 0)
            elif layout == 'linear_y':
                # Array along Y axis
                spacing_vec = mi.Vector3f(0, 1, 0)
            else:
                # Circular/hex/random: use X as default (isotropic anyway)
                spacing_vec = mi.Vector3f(1, 0, 0)
            
            # Phase accumulation: k·d·(projection of scattered - incident)
            # This captures the path length difference for rays hitting adjacent fibers
            phase_proj = dr.dot(spacing_vec, wo_world - wi_world)
            
            scalar = getattr(RenderConfig, 'INTERFERENCE_SCALAR', 1.0)
            effective_pitch = self.pitch * scalar
            
            # Total phase difference ψ
            psi = k * effective_pitch * phase_proj
            
            # Structure factor: sin²(Nψ/2) / (N·sin²(ψ/2))
            half_psi = psi * 0.5
            N_half_psi = half_psi * self.n_coherence
            
            sin_half_psi = dr.sin(half_psi)
            sin_N_half_psi = dr.sin(N_half_psi)
            
            # Avoid division by zero at diffraction peaks
            denom = dr.maximum(dr.square(sin_half_psi), 1e-8)
            
            # Normalized structure factor (peak value = 1 for N fibers)
            S = dr.square(sin_N_half_psi) / (self.n_coherence * denom)
            
            # Clamp to reasonable range (can exceed 1 due to constructive interference)
            S = dr.clip(S, 0.0, self.n_coherence)
            
            return S
        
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
            
            # Compensate for inverse square falloff - increase intensity with distance
            falloff_compensation = (light_distance / 100.0) ** 2  # Normalize to 100μm reference
            
            # Handle both scalar and list intensity values, ensure RGB format
            if isinstance(base_intensity, (list, tuple)):
                adjusted_intensity = [i * falloff_compensation for i in base_intensity]
            else:
                # Convert scalar to RGB triplet
                adjusted_value = base_intensity * falloff_compensation
                adjusted_intensity = [adjusted_value, adjusted_value, adjusted_value]
            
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
def render_with_sample_batching(scene, total_spp, spp_per_batch=None):
    """Render a scene with sample batching for memory efficiency.
    
    Splits the total samples into smaller batches, renders each batch,
    and accumulates the results. This helps with GPU memory and allows
    progressive rendering.
    
    Args:
        scene: Mitsuba scene object
        total_spp: Total samples per pixel desired
        spp_per_batch: Samples per batch (None = render all at once)
    
    Returns:
        Accumulated image with total_spp samples
    """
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
        {
            'name': 'perspective',
            'cam': [cx + cam_dist * 0.6, cy - cam_dist * 0.8, cz + cam_dist * 0.5],
            'light': [cx - light_dist * 0.3, cy - light_dist, cz + light_dist * 0.5],
            'boost': ViewConfig.BOOST_PERSP,
            'fov': fov
        },
    ]
    
    os.makedirs("results", exist_ok=True)
    
    # Use spp_per_batch from parameter or config
    if spp_per_batch is None:
        spp_per_batch = getattr(RenderConfig, 'SPP_PER_BATCH', None)
    
    print(f"\n{'='*60}")
    print(f"RENDERING {len(views)} VIEWS @ {RenderConfig.RES_X}x{RenderConfig.RES_Y}, {RenderConfig.SPP} SPP")
    if spp_per_batch:
        print(f"Sample batching: {spp_per_batch} spp per batch")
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