"""
Unified Configuration for Fiber Optics Simulation Pipeline
Supports wavelet-based geometry specification and loading
"""

import numpy as np
import os
import json
from datetime import datetime

# Get the directory containing this config file (BEM folder)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Root directory for simulation I/O (sibling to BEM, FDFD, etc.)
_SIM_IO_ROOT = os.path.join(os.path.dirname(_SCRIPT_DIR), "sim_io")
_SHAPE_DIST_ROOT = os.path.join(_SIM_IO_ROOT, "shape_distributions")

# Try to load external JSON config from yarn_distribution (if it exists)
_EXTERNAL_CONFIG_PATH = os.path.join(
    _SHAPE_DIST_ROOT, 
    "yarn_distribution", 
    "sim_config.json"
)
_EXTERNAL_CONFIG = None
if os.path.exists(_EXTERNAL_CONFIG_PATH):
    try:
        with open(_EXTERNAL_CONFIG_PATH, 'r') as f:
            _EXTERNAL_CONFIG = json.load(f)
            print(f"Loaded external config from: {_EXTERNAL_CONFIG_PATH}")
    except Exception as e:
        print(f"Warning: Could not load external config: {e}")

# ==============================================================================
#  1. SESSION & PATH CONFIGURATION
# ==============================================================================
class SessionConfig:
    """Session and path configuration for BEM simulation outputs.
    
    Directory Structure (per distribution folder):
    ─────────────────────────────────────────────
    bem_out/
    ├── near_field_bcsdf.h5           # Rayleigh region: complex E/H, full coherence
    ├── fresnel_bcsdf.h5              # Fresnel region: distance-param with phase
    ├── far_field_bcsdf.h5            # Fraunhofer region: intensity only
    ├── structure_factor.h5           # S(q) momentum-space interference
    ├── modal_coefficients.h5         # T-matrix modal expansion
    ├── interference_single_fiber.npz # Self-interference texture
    ├── interference_multi_fiber.npz  # Spatial interference texture
    ├── fiber_bsdf.npz                # Render LUT for Mitsuba (NPZ format)
    │
    └── plots/
        ├── scat/                     # Scattering/BCSDF debug plots
        ├── interference_tex/         # RGB interference texture images
        ├── near_field/               # Near-field visualization
        └── fresnel/                  # Fresnel region visualization
    """
    
    # DATA_ROOT points to shape_distributions for organized output
    DATA_ROOT = _SHAPE_DIST_ROOT
    __TIMESTAMP = datetime.now().strftime("%m_%d_%H_%M")
    NEW_SESSION_DIR = os.path.join(DATA_ROOT, __TIMESTAMP)
    
    # BEM output subdirectory name (inside each distribution folder)
    BEM_OUT_DIR = "bem_out"
    
    # THREE SCATTERING REGIONS (Distance-based)
    FILENAME_NEAR_FIELD_BCSDF = "near_field_bcsdf.h5"           # Near-field (includes Rayleigh region, complex E/H, r < λ)
    FILENAME_FRESNEL_BCSDF = "fresnel_bcsdf.h5"                 # Fresnel region with phase (distance-parameterized)
    FILENAME_FAR_FIELD_BCSDF = "far_field_bcsdf.h5"             # Far-field intensity only (Fraunhofer, r >> λ)
    
    # SUPPORTING DATA
    FILENAME_STRUCTURE_FACTOR = "structure_factor.h5"           # S(q) momentum space
    FILENAME_MODAL_COEFFS = "modal_coefficients.h5"             # T-matrix coefficients
    FILENAME_SINGLE_INTERFERENCE = "interference_single_fiber.npz"  # Self-interference texture
    FILENAME_MULTI_INTERFERENCE = "interference_multi_fiber.npz"    # Spatial interference texture
    
    # BACKWARD COMPATIBILITY
    FILENAME_BCSDF_FRAUNHOFER_LEGACY = "bcsdf_fraunhofer_legacy.h5"  # Legacy far-field format
    FILENAME_RENDER_LUT = "bcsdf_render_lut.npz"                     # Render LUT for Mitsuba (legacy/render compatible)
    
    # Plot subdirectory names (inside bem_out)
    PLOTS_SCAT_DIR = "plots/scat"
    PLOTS_INTERFERENCE_DIR = "plots/interference_tex"
    PLOTS_NEAR_FIELD_DIR = "plots/near_field"
    PLOTS_FRESNEL_DIR = "plots/fresnel"
    
    # Resume capability
    RESUME = False  # If True, attempts to load intermediate results from latest session
    
    # Sub-folder names (legacy compatibility)
    DIR_PLOTS = "plots"
    DIR_BCSDF = "bcsdf"
    DIR_GEOMETRY = "geometry"
    
    @staticmethod
    def get_latest_session_dir():
        """Finds the most recently modified timestamped session directory in data/"""
        if not os.path.exists(SessionConfig.DATA_ROOT):
            return "results"
        subdirs = []
        for d in os.listdir(SessionConfig.DATA_ROOT):
            dirpath = os.path.join(SessionConfig.DATA_ROOT, d)
            if not os.path.isdir(dirpath):
                continue
            # Skip non-session directories (shapes, etc.)
            if d == 'shapes' or d.startswith('.'):
                continue
            # Session directories should match timestamp pattern (MM_DD_HH_MM)
            if len(d.split('_')) == 4:
                subdirs.append(dirpath)
        
        if not subdirs:
            return "results"
        return max(subdirs, key=os.path.getmtime)


class PathConfig:
    SIM_IO_DIR = _SIM_IO_ROOT  # Root sim_io directory for multi-scale data
    RESULTS_DIR = os.path.join(_SCRIPT_DIR, "results")
    SHAPES_DIR = os.path.join(_SHAPE_DIST_ROOT)  # Base directory for shape storage (now in sim_io)
    
    # LUT Filenames
    FILENAME_LUT_SINGLE_NPZ = "fiber_bsdf_single.npz"
    FILENAME_LUT_MULTI_NPZ = "fiber_bsdf_multi.npz"
    FILENAME_INTERFERENCE_NPZ = "interference_texture.npz"
    
    FILENAME_CSV_SINGLE = "bcsdf_single.csv"
    FILENAME_CSV_MULTI = "bcsdf_multi.csv"
    
    # Geometry Files (legacy - now stored in shape-specific subdirectories)
    FILENAME_DISTRIBUTION_SINGLE = "distribution_single.json"
    FILENAME_DISTRIBUTION_MULTI = "distribution_multi.json"
    FILENAME_DISTRIBUTION_RENDER = "distribution_render.json"
    FILENAME_DISTRIBUTION_DEFAULT = "distribution.json"  # Standard name in shape subdirs
    FILENAME_CURVES_RENDER = "fiber_curves.txt"  # Mitsuba linearcurve format
    
    # Default Paths
    LUT_SINGLE = os.path.join(RESULTS_DIR, FILENAME_LUT_SINGLE_NPZ)
    
    @staticmethod
    def find_shape_distribution(shape: str = None, n_fibers: int = None, 
                               layout: str = None, base_dir: str = None) -> str:
        """Find distribution file matching criteria in shapes directory
        
        Args:
            shape: Shape type (e.g., 'circular', 'trilobal')
            n_fibers: Number of fibers
            layout: Layout mode (e.g., 'random', 'linear_x')
            base_dir: Base directory to search (default: SHAPES_DIR)
        
        Returns:
            Path to matching distribution file, or None if not found
        """
        if base_dir is None:
            base_dir = PathConfig.SHAPES_DIR
        
        if not os.path.exists(base_dir):
            return None
        
        # Build search pattern
        matches = []
        for dirname in os.listdir(base_dir):
            dirpath = os.path.join(base_dir, dirname)
            if not os.path.isdir(dirpath):
                continue
            
            # Check if directory name matches criteria
            parts = dirname.split('_')
            if shape and not dirname.startswith(shape):
                continue
            if n_fibers and f"n{n_fibers}" not in dirname:
                continue
            if layout and not dirname.endswith(layout):
                continue
            
            # Check for distribution file
            dist_file = os.path.join(dirpath, PathConfig.FILENAME_DISTRIBUTION_DEFAULT)
            if os.path.exists(dist_file):
                matches.append((os.path.getmtime(dist_file), dist_file))
        
        # Return most recent match
        if matches:
            matches.sort(reverse=True)
            return matches[0][1]
        
        return None


# ==============================================================================
#  2. WAVELET GEOMETRY CONFIGURATION
# ==============================================================================
class WaveletConfig:
    """Wavelet-based fiber shape configuration"""
    
    # Shape Definition - load from external config if available
    if _EXTERNAL_CONFIG and 'wavelet' in _EXTERNAL_CONFIG:
        SHAPE_NAME = _EXTERNAL_CONFIG['wavelet'].get('shape_name', 'circular')
        N_COEFFS = _EXTERNAL_CONFIG['wavelet'].get('n_coeffs', 64)
        DECODE_RESOLUTION = _EXTERNAL_CONFIG['wavelet'].get('decode_resolution', 128)
    else:
        SHAPE_NAME = 'circular'
        N_COEFFS = 8
        DECODE_RESOLUTION = 128
    
    SHAPE_PARAMS = []  # Shape-specific parameters


class GeometryConfig:
    """Fiber layout and dimensional configuration.
    
    DEFAULT USE CASE: Random packing for realistic fiber-level ply and yarn modeling.
    Linear arrangements (linear_x, linear_y, grid) are specialized cases for studying
    diffraction and interference patterns.
    
    === IRIDESCENCE/RAINBOW CONFIGURATION ===
    For smooth left-to-right color gradients (rainbow effect), use:
    
    Physics: Multi-fiber diffraction grating produces wavelength-dependent
    interference peaks at different angles/positions. The grating equation:
    
        d·sin(θ_m) = m·λ
    
    For visible colors (400-700nm) with typical fiber spacing (d~3-6μm),
    the first few diffraction orders (m=1,2,3) fall at observable angles.
    
    Recommended settings for maximum color separation:
    - LAYOUT_MODE = 'linear_x': Creates 1D diffraction grating
    - PITCH_UM = 3.0-5.0: Optimal for visible wavelength separation
    - N_COHERENCE = 5-10: Number of fibers interfering coherently
    - NUM_FIBERS_RENDER = 15-25: Enough for clear gradient
    
    The effective path length varies across the array:
    - Left edge: OPD ~ 0.8μm → Blue (400nm) peaks for m=2
    - Right edge: OPD ~ 1.4μm → Red (700nm) peaks for m=2
    """
    
    # Load from external config if available
    if _EXTERNAL_CONFIG and 'geometry' in _EXTERNAL_CONFIG:
        _geom = _EXTERNAL_CONFIG['geometry']
        RADIUS_UM = _geom.get('radius_um', 1.0)
        FIBER_LENGTH_UM = _geom.get('fiber_length_um', 200.0)
        PACKING_DOMAIN_RADIUS_UM = _geom.get('packing_domain_radius_um', 4.0)
        LAYOUT_MODE = _geom.get('layout_mode', 'hex')
    else:
        RADIUS_UM = 1.0
        FIBER_LENGTH_UM = 200.0
        PACKING_DOMAIN_RADIUS_UM = 4.0
        # linear_x creates 1D diffraction grating for rainbow iridescence
        # Use 'hex' for realistic yarn cross-sections
        LAYOUT_MODE = 'linear_x'
    
    # Spacing controls (used differently based on layout mode)
    # For rainbow iridescence, PITCH_UM is critical:
    # Grating equation: d·sin(θ) = m·λ
    # d=4μm gives good separation for visible spectrum (400-700nm)
    EDGE_TO_EDGE_SPACING_UM = 2.0  # Larger spacing for interference effects
    SPACING_UM = EDGE_TO_EDGE_SPACING_UM + 2 * RADIUS_UM
    PITCH_UM = 4.0  # Optimal for 400-700nm separation (grating period)
    SPACING_JITTER = 0.02  # Relative jitter (0.0-1.0) for spacing variation - keep small for consistency
    
    # === Hexagonal Packing Configuration ===
    # Used when LAYOUT_MODE = 'hex'
    HEX_NUM_RINGS = 1           # Number of hexagonal rings (0=1 fiber, 1=7 fibers, 2=19 fibers)
    HEX_GAP_UM = 0.1            # Gap between fiber surfaces (constant spacing)
    HEX_USE_CONSTANT_SPACING = True  # True: all gaps exactly HEX_GAP_UM
    HEX_MIN_GAP_UM = 0.05       # Minimum gap for random spacing mode
    HEX_MAX_GAP_UM = 0.2        # Maximum gap for random spacing mode
    HEX_ROTATION_VARIATION_DEG = 15.0  # Rotation variation (std dev in degrees), 0 for aligned
    HEX_OPTIMIZE_ROTATION = True  # Optimize rotation to minimize overlap (for non-circular shapes)
    HEX_SEED = 42               # Random seed for reproducibility (rotations, spacing variation)
    
    # === Random Packing Configuration (Primary Mode) ===
    # PACKING_DOMAIN_RADIUS_UM: Radius of circular area for packing (NOT fiber radius)
    # This is the extent/boundary of the packing region, measured from center to edge
    PACKING_DOMAIN_RADIUS_UM = 4.0   # Packing area radius (sized to fit NUM_FIBERS_RENDER)
    
    # Spacing between fiber surfaces
    USE_CONSTANT_SPACING = True     # True: all gaps exactly TARGET_SPACING_UM, False: vary between min/max
    TARGET_SPACING_UM = 0.25          # Target gap for constant spacing mode
    MIN_SPACING_UM = 0.03             # Minimum gap between fiber surfaces (random mode)
    MAX_SPACING_UM = 0.19             # Maximum gap between fiber surfaces (random mode, None=unlimited)
    
    MAX_PACKING_ATTEMPTS = 10000     # Attempts before packing failure
    CUSTOM_SPACING_LIST = None       # Optional: List of (dx, dy) offsets for specific positions
    
    # === Fiber Counts ===
    NUM_MULTI_FIBER_BEM = 20
    NUM_FIBERS_RENDER = 20
    # N_COHERENCE: Number of fibers interfering coherently
    # Higher = sharper diffraction peaks, more distinct colors
    # 7-10 is good balance for clear rainbow gradient
    N_COHERENCE = 7
    
    # === Rotation Configuration ===
    # Default: Random rotations for realistic yarn modeling
    ROTATION_MODE = 'fixed'  # Options: random (default), fixed, specified
    ROTATION_FIXED_DEG = 0.0  # Used when ROTATION_MODE = 'fixed'
    CUSTOM_ROTATIONS_DEG = None  # Optional: List of rotation angles for each fiber
    
    # === Scale Variation ===
    # Add natural variation to fiber sizes for realism
    SCALE_MODE = 'fixed'    # Options: fixed, random, specified
    SCALE_VARIATION = 0.05   # Standard deviation for random scale (0.05 = 5% variation)
    
    # === Legacy Shape Config (for backward compatibility) ===
    SHAPE_TYPE = 'circle'    # Now mapped from WaveletConfig.SHAPE_NAME
    POLY_SIDES = 5
    POLY_ROUNDNESS = 0.2
    LOBES = 3
    LOBE_DEPTH = 0.2
    
    @staticmethod
    def get_shape_type():
        """Maps wavelet shape names to legacy shape types"""
        mapping = {
            'circular': 'circle',
            'trilobal': 'trilobal',
            'dog_bone': 'ellipse',
            'square': 'rounded_square',
            'scalloped': 'circle'
        }
        return mapping.get(WaveletConfig.SHAPE_NAME, 'circle')


# ==============================================================================
#  3. MATERIAL CONFIGURATION
# ==============================================================================
class MaterialConfig:
    IOR_EXT = 1.0
    
    # Load from external config if available
    if _EXTERNAL_CONFIG and 'material' in _EXTERNAL_CONFIG:
        _mat = _EXTERNAL_CONFIG['material']
        IOR_SOURCE = _mat.get('ior_source', 'cauchy')
        CAUCHY_A = _mat.get('cauchy_A', 1.53)
        CAUCHY_B = _mat.get('cauchy_B', 0.01)
        EXTINCTION_COEFF = _mat.get('extinction_coeff', 0.0001)
        BETA_R_DEG = _mat.get('beta_r_deg', 8.0)
        BETA_TT_DEG = _mat.get('beta_tt_deg', 4.0)
        BETA_TRT_DEG = _mat.get('beta_trt_deg', 12.0)
        WEIGHT_R = _mat.get('weight_r', 0.35)
        WEIGHT_TT = _mat.get('weight_tt', 0.45)
        WEIGHT_TRT = _mat.get('weight_trt', 0.2)
        SCALE_TILT_DEG = _mat.get('scale_tilt_deg', 0.0)
    else:
        IOR_SOURCE = 'cauchy'
        CAUCHY_A = 1.53
        CAUCHY_B = 0.01
        EXTINCTION_COEFF = 0.0001
        BETA_R_DEG = 8.0
        BETA_TT_DEG = 4.0
        BETA_TRT_DEG = 12.0
        WEIGHT_R = 0.35
        WEIGHT_TT = 0.45
        WEIGHT_TRT = 0.2
        SCALE_TILT_DEG = 0.0
    
    # Legacy single-lobe width
    BETA_M = 2.0

    @staticmethod
    def get_fiber_ior(wavelength_um):
        source = MaterialConfig.IOR_SOURCE
        if isinstance(source, (float, int, complex)):
            n_real = np.real(source)
            k_imag = np.imag(source) if np.iscomplexobj(source) else MaterialConfig.EXTINCTION_COEFF
            return n_real + 1j * k_imag
        if isinstance(source, str) and source.lower() == "cauchy":
            n_real = MaterialConfig.CAUCHY_A + MaterialConfig.CAUCHY_B / (wavelength_um**2)
            k_imag = MaterialConfig.EXTINCTION_COEFF
            return n_real + 1j * k_imag
        return 1.54 + 0.003j * MaterialConfig.EXTINCTION_COEFF


# ==============================================================================
#  4. BEM SIMULATION CONFIGURATION
# ==============================================================================
class BemConfig:
    # Load from external config if available
    if _EXTERNAL_CONFIG and 'bem' in _EXTERNAL_CONFIG:
        _bem = _EXTERNAL_CONFIG['bem']
        WAVELENGTHS_NM = np.array(_bem.get('wavelengths_nm', [400, 450, 500, 550, 600, 650, 700]))
        ALPHA_DEG = np.array(_bem.get('alpha_deg', [0, 90]))
        
        # Single fiber wavelengths (finer sampling for detailed BSDF)
        _single_wl = _bem.get('single_wavelengths_nm', {})
        if isinstance(_single_wl, dict):
            SINGLE_WAVELENGTHS_NM = np.arange(_single_wl.get('start', 400), _single_wl.get('end', 700) + 0.1, _single_wl.get('step', 25))
        elif _single_wl:
            SINGLE_WAVELENGTHS_NM = np.array(_single_wl)
        else:
            SINGLE_WAVELENGTHS_NM = WAVELENGTHS_NM  # Fall back to main wavelengths
        
        # Multi/Ply/Yarn angles (lower resolution for multi-fiber simulations)
        _theta = _bem.get('theta_i_deg', {})
        if isinstance(_theta, dict):
            THETA_I_DEG = np.arange(_theta.get('start', 0), _theta.get('end', 90) + 0.1, _theta.get('step', 5))
        else:
            THETA_I_DEG = np.array(_theta)
        
        _phi = _bem.get('phi_i_deg', {})
        if isinstance(_phi, dict):
            PHI_I_DEG = np.arange(_phi.get('start', 0), _phi.get('end', 180) + 0.1, _phi.get('step', 5))
        else:
            PHI_I_DEG = np.array(_phi)
        
        _theta_o = _bem.get('theta_o_deg', {})
        if isinstance(_theta_o, dict):
            THETA_O_DEG = np.arange(_theta_o.get('start', -90), _theta_o.get('end', 90) + 0.1, _theta_o.get('step', 1))
        else:
            THETA_O_DEG = np.array(_theta_o) if _theta_o else np.arange(-90, 91, 1)
        
        _phi_o = _bem.get('phi_o_deg', {})
        if isinstance(_phi_o, dict):
            PHI_O_DEG = np.arange(_phi_o.get('start', 0), _phi_o.get('end', 360) + 0.1, _phi_o.get('step', 1))
        else:
            PHI_O_DEG = np.array(_phi_o) if _phi_o else np.arange(0, 361, 1)
        
        # Single fiber high-resolution angles (for detailed BSDF lookup tables)
        _single_theta = _bem.get('single_theta_i_deg', _bem.get('theta_i_deg', {}))
        if isinstance(_single_theta, dict):
            SINGLE_THETA_I_DEG = np.arange(_single_theta.get('start', 0), _single_theta.get('end', 90) + 0.1, _single_theta.get('step', 5))
        else:
            SINGLE_THETA_I_DEG = np.array(_single_theta)
        
        _single_phi = _bem.get('single_phi_i_deg', _bem.get('phi_i_deg', {}))
        if isinstance(_single_phi, dict):
            SINGLE_PHI_I_DEG = np.arange(_single_phi.get('start', 0), _single_phi.get('end', 180) + 0.1, _single_phi.get('step', 5))
        else:
            SINGLE_PHI_I_DEG = np.array(_single_phi)
        
        _single_theta_o = _bem.get('single_theta_o_deg', _bem.get('theta_o_deg', {}))
        if isinstance(_single_theta_o, dict):
            SINGLE_THETA_O_DEG = np.arange(_single_theta_o.get('start', -90), _single_theta_o.get('end', 90) + 0.1, _single_theta_o.get('step', 1))
        else:
            SINGLE_THETA_O_DEG = np.array(_single_theta_o) if _single_theta_o else np.arange(-90, 91, 1)
        
        _single_phi_o = _bem.get('single_phi_o_deg', _bem.get('phi_o_deg', {}))
        if isinstance(_single_phi_o, dict):
            SINGLE_PHI_O_DEG = np.arange(_single_phi_o.get('start', 0), _single_phi_o.get('end', 360) + 0.1, _single_phi_o.get('step', 1))
        else:
            SINGLE_PHI_O_DEG = np.array(_single_phi_o) if _single_phi_o else np.arange(0, 361, 1)
        
        ALPHA_TM = _bem.get('alpha_tm', 0.0)
        ALPHA_TE = _bem.get('alpha_te', 90.0)
        N_NODES = _bem.get('n_nodes', 200)
        N_FARFIELD = _bem.get('n_farfield', 360)
        FRAUNHOFER_MARGIN = _bem.get('fraunhofer_margin', 1.25)
        GRAZING_ANGLE_THRESHOLD = _bem.get('grazing_angle_threshold', 1.0)
        SINGLE_SYM_X = _bem.get('single_sym_x', True)
        SINGLE_SYM_Y = _bem.get('single_sym_y', True)
        SINGLE_SYM_Z = _bem.get('single_sym_z', True)
        SINGLE_SYM_UNIFORM_PHI = _bem.get('single_sym_uniform_phi', False)
        MULTI_SYM_X = _bem.get('multi_sym_x', False)
        MULTI_SYM_Y = _bem.get('multi_sym_y', False)
        MULTI_SYM_Z = _bem.get('multi_sym_z', True)
        MULTI_SYM_UNIFORM_PHI = _bem.get('multi_sym_uniform_phi', False)
    else:
        # Finer wavelength sampling for smooth spectral rendering
        # 25nm steps give 13 wavelengths: sufficient for smooth color interpolation
        # without excessive computation time
        WAVELENGTHS_NM = np.arange(400.0, 701.0, 25.0)  # Finer sampling for colors
        SINGLE_WAVELENGTHS_NM = np.arange(400.0, 701.0, 25.0)  # Same default for single fiber
        ALPHA_DEG = np.array([0, 90])
        
        # Multi/Ply/Yarn angles
        THETA_I_DEG = np.arange(0.0, 91.0, 5.0)
        PHI_I_DEG = np.arange(0.0, 181.0, 5.0)
        THETA_O_DEG = np.arange(-90.0, 91.0, 1.0)
        PHI_O_DEG = np.arange(0.0, 361.0, 1.0)
        
        # Single fiber high-resolution (same defaults, but can be overridden)
        SINGLE_THETA_I_DEG = np.arange(0.0, 91.0, 5.0)
        SINGLE_PHI_I_DEG = np.arange(0.0, 181.0, 5.0)
        SINGLE_THETA_O_DEG = np.arange(-90.0, 91.0, 1.0)
        SINGLE_PHI_O_DEG = np.arange(0.0, 361.0, 1.0)
        
        ALPHA_TM = 0.0
        ALPHA_TE = 90.0
        N_NODES = 200
        N_FARFIELD = 360
        FRAUNHOFER_MARGIN = 1.25
        GRAZING_ANGLE_THRESHOLD = 5.0
        SINGLE_SYM_X = True
        SINGLE_SYM_Y = True
        SINGLE_SYM_Z = True
        SINGLE_SYM_UNIFORM_PHI = False
        MULTI_SYM_X = False
        MULTI_SYM_Y = True
        MULTI_SYM_Z = True
        MULTI_SYM_UNIFORM_PHI = False
    
    @staticmethod
    def get_angles_for_distribution(dist_type: str):
        """Get appropriate angle arrays for a distribution type.
        
        Args:
            dist_type: 'single', 'multi', 'ply', or 'yarn'
            
        Returns:
            tuple: (theta_i_deg, phi_i_deg, theta_o_deg, phi_o_deg)
        """
        if dist_type == 'single':
            return (BemConfig.SINGLE_THETA_I_DEG, BemConfig.SINGLE_PHI_I_DEG,
                    BemConfig.SINGLE_THETA_O_DEG, BemConfig.SINGLE_PHI_O_DEG)
        else:
            return (BemConfig.THETA_I_DEG, BemConfig.PHI_I_DEG,
                    BemConfig.THETA_O_DEG, BemConfig.PHI_O_DEG)
    
    @staticmethod
    def get_wavelengths_for_distribution(dist_type: str):
        """Get appropriate wavelength array for a distribution type.
        
        Args:
            dist_type: 'single', 'multi', 'ply', or 'yarn'
            
        Returns:
            np.ndarray: wavelengths in nm
        """
        if dist_type == 'single':
            return BemConfig.SINGLE_WAVELENGTHS_NM
        else:
            return BemConfig.WAVELENGTHS_NM
    
    @staticmethod
    def get_symmetry_for_distribution(dist_type: str):
        """Get symmetry settings for a distribution type.
        
        Args:
            dist_type: 'single', 'multi', 'ply', or 'yarn'
            
        Returns:
            dict with keys: sym_x, sym_y, sym_z, uniform_phi
        """
        if dist_type == 'single':
            return {
                'sym_x': BemConfig.SINGLE_SYM_X,
                'sym_y': BemConfig.SINGLE_SYM_Y,
                'sym_z': BemConfig.SINGLE_SYM_Z,
                'uniform_phi': BemConfig.SINGLE_SYM_UNIFORM_PHI
            }
        else:
            return {
                'sym_x': BemConfig.MULTI_SYM_X,
                'sym_y': BemConfig.MULTI_SYM_Y,
                'sym_z': BemConfig.MULTI_SYM_Z,
                'uniform_phi': BemConfig.MULTI_SYM_UNIFORM_PHI
            }
    
    @staticmethod
    def get_symmetry_from_metadata(dist_type: str, metadata: dict = None):
        """Get symmetry settings, allowing per-distribution overrides from metadata.
        
        Args:
            dist_type: 'single', 'multi', 'ply', or 'yarn'
            metadata: Optional distribution metadata dict that may contain
                     sym_x, sym_y, sym_z, uniform_phi overrides
            
        Returns:
            dict with keys: sym_x, sym_y, sym_z, uniform_phi
        """
        # Start with global defaults for this distribution type
        sym = BemConfig.get_symmetry_for_distribution(dist_type)
        
        # Override with per-distribution settings if present in metadata
        if metadata:
            if 'sym_x' in metadata:
                sym['sym_x'] = metadata['sym_x']
            if 'sym_y' in metadata:
                sym['sym_y'] = metadata['sym_y']
            if 'sym_z' in metadata:
                sym['sym_z'] = metadata['sym_z']
            if 'uniform_phi' in metadata:
                sym['uniform_phi'] = metadata['uniform_phi']
        
        return sym
    
    @staticmethod
    def get_effective_phi_range(dist_type: str, phi_i_deg: np.ndarray, metadata: dict = None):
        """Get effective phi range to simulate based on symmetry settings.
        
        Symmetry optimizations:
        - uniform_phi: Simulate only first phi, project to all others
        - sym_x AND sym_y: Simulate [0, 90°], mirror to 4 quadrants
        - sym_x OR sym_y: Simulate [0, 180°], mirror to 2 hemispheres
        - no symmetry: Simulate full range
        
        Args:
            dist_type: 'single', 'multi', 'ply', or 'yarn'
            phi_i_deg: Full phi array from config
            metadata: Optional distribution metadata for per-bundle overrides
            
        Returns:
            tuple: (effective_phi_to_simulate, mirror_mode)
                mirror_mode: 'none', 'uniform', 'quadrant', 'hemisphere'
        """
        sym = BemConfig.get_symmetry_from_metadata(dist_type, metadata)
        
        if sym['uniform_phi']:
            # Circular symmetry: simulate only first phi
            return np.array([phi_i_deg[0]]), 'uniform'
        
        if sym['sym_x'] and sym['sym_y']:
            # Both X and Y symmetry: only need [0, 90°]
            mask = phi_i_deg <= 90.0
            return phi_i_deg[mask], 'quadrant'
        
        if sym['sym_x'] or sym['sym_y']:
            # Single axis symmetry: only need [0, 180°]
            mask = phi_i_deg <= 180.0
            return phi_i_deg[mask], 'hemisphere'
        
        # No symmetry: simulate full range
        return phi_i_deg, 'none'
    
    @staticmethod
    def expand_phi_results(results: np.ndarray, phi_axis: int, 
                          simulated_phi: np.ndarray, full_phi: np.ndarray,
                          mirror_mode: str, scat_axis: int = -1):
        """Expand simulated phi results to full phi range using symmetry.
        
        Vectorized implementation for performance.
        
        Args:
            results: Array with simulated results (shape has phi_axis dimension)
            phi_axis: Which axis is the phi dimension
            simulated_phi: Phi values that were actually simulated
            full_phi: Full phi values needed
            mirror_mode: 'none', 'uniform', 'quadrant', 'hemisphere'
            scat_axis: Which axis contains scattering angles (for rotation in uniform mode)
                       Default -1 (last axis). Set to None to disable rotation.
            
        Returns:
            Array expanded to full phi range
        """
        if mirror_mode == 'none':
            return results
        
        simulated_phi = np.asarray(simulated_phi)
        full_phi = np.asarray(full_phi)
        n_sim = len(simulated_phi)
        n_full = len(full_phi)
        
        if mirror_mode == 'uniform':
            # For uniform phi symmetry (circular fiber), rotate the scattering pattern
            # by the incident angle offset. The pattern shape is the same, but rotated.
            
            # First, tile to get the right shape
            reps = [1] * results.ndim
            reps[phi_axis] = n_full
            expanded = np.tile(results, reps)
            
            # Now rotate each phi slice by the appropriate amount
            if scat_axis is not None and results.shape[scat_axis] > 1:
                # Normalize scat_axis to positive index
                actual_scat_axis = scat_axis if scat_axis >= 0 else results.ndim + scat_axis
                n_scat = expanded.shape[actual_scat_axis]
                
                # Reference phi (the one we simulated at)
                ref_phi = simulated_phi[0] if len(simulated_phi) > 0 else 0.0
                
                # For each target phi, compute rotation offset
                # Move phi_axis to front for easier iteration
                expanded = np.moveaxis(expanded, phi_axis, 0)
                
                for i, target_phi in enumerate(full_phi):
                    # Rotation amount in scattering angle indices
                    delta_phi = target_phi - ref_phi
                    # Convert degrees to index shift (scattering angles go 0-360)
                    shift = int(round(delta_phi / 360.0 * n_scat)) % n_scat
                    if shift != 0:
                        # Roll the scattering axis
                        # After moveaxis, scat_axis may have shifted
                        roll_axis = actual_scat_axis if actual_scat_axis < phi_axis else actual_scat_axis - 1
                        expanded[i] = np.roll(expanded[i], shift, axis=roll_axis)
                
                # Move phi_axis back
                expanded = np.moveaxis(expanded, 0, phi_axis)
            
            return expanded
        
        # Build index mapping: for each full_phi, which simulated_phi to use
        # This is fully vectorized - no Python loops
        
        if mirror_mode == 'quadrant':
            # Mirror [0,90] to all four quadrants
            # Map full_phi to equivalent angle in [0,90]
            phi_mod = full_phi % 360.0
            # Fold into [0, 180]
            phi_folded = np.where(phi_mod > 180.0, 360.0 - phi_mod, phi_mod)
            # Fold into [0, 90]
            phi_equiv = np.where(phi_folded > 90.0, 180.0 - phi_folded, phi_folded)
            
        elif mirror_mode == 'hemisphere':
            # Mirror [0,180] to [180,360]
            phi_mod = full_phi % 360.0
            phi_equiv = np.where(phi_mod > 180.0, 360.0 - phi_mod, phi_mod)
            
        else:
            return results
        
        # Find nearest simulated phi for each equivalent angle (vectorized)
        # Shape: (n_full, n_sim) -> argmin along axis 1
        diff = np.abs(phi_equiv[:, np.newaxis] - simulated_phi[np.newaxis, :])
        src_indices = np.argmin(diff, axis=1)
        
        # Use advanced indexing to gather results
        # Move phi_axis to position 0, gather, then move back
        results_moved = np.moveaxis(results, phi_axis, 0)
        expanded_moved = results_moved[src_indices]
        expanded = np.moveaxis(expanded_moved, 0, phi_axis)
        
        return expanded
    
    # Memory-efficient processing (for large fiber counts)
    # Sequential mode processes one wavelength at a time, reusing memory
    SEQUENTIAL_WAVELENGTHS = False  # True = process wavelengths one-by-one (slower but ~3x less memory)
    SEQUENTIAL_PHI = False          # True = process phi angles one-by-one (slower but less memory)
    
    # GPU Memory Management for BEM
    # Target maximum GPU memory usage as percentage (0.0 to 1.0)
    GPU_MAX_MEMORY_FRACTION = 0.90  # Use up to 90% of GPU memory
    GPU_MEMORY_BUFFER_MB = 512  # Reserve this much memory (MB) for system overhead
    
    # Checkpoint frequency (save every N theta iterations, 0 = disabled)
    # Higher values = less I/O overhead but more lost progress on interrupt
    CHECKPOINT_INTERVAL = 16  # Save checkpoint every 5 theta iterations

    # Backward compatibility: older code expects N_FAR
    # (number of far-field angular samples)
    N_FAR = N_FARFIELD


# ==============================================================================
#  4b. MULTI-ZONE SCATTERING CONFIGURATION
# ==============================================================================
class MultizoneConfig:
    """Configuration for multi-zone scattering data (near-field, Fresnel, far-field).
    
    The BEM solver computes scattering at multiple radial distances to capture
    the full transition from near-field to far-field behavior:
    
    1. PRIMARY DATA (expensive, source of truth):
       - Near-field: Complex E/H fields on surface close to fiber
       - Modal coefficients: T-matrix representation for re-expansion
       - Structure factor: S(q) before projection to infinity
       
    2. DERIVED DATA (lightweight, multiple views):
       - Fresnel BCSDF: Distance-parameterized, phase-preserving
       - Far-field BCSDF: Fraunhofer limit, intensity only (current format)
    """
    
    # Enable/disable multi-zone data generation (adds ~2x computation time)
    ENABLE_MULTIZONE = True
    
    # Near-field settings
    NEAR_FIELD_MARGIN = 1.2         # Near-field eval radius = fiber_radius * margin
    NEAR_FIELD_N_PHI = 360          # Angular resolution for near-field
    SAVE_COMPLEX_FIELDS = True      # Save complex E/H (larger files but full info)
    
    # Fresnel region settings
    FRESNEL_N_RADII = 8             # Number of radial samples in Fresnel zone
    FRESNEL_PRESERVE_PHASE = True   # Save phase information (for interference)
    FRESNEL_N_PHI = 360             # Angular resolution in Fresnel region
    
    # Far-field settings (Fraunhofer limit) - uses existing BemConfig.N_FARFIELD
    
    @staticmethod
    def get_fresnel_radii(fiber_radius_um: float, wavelength_nm: float) -> np.ndarray:
        """Calculate radial sampling points in Fresnel region.
        
        Fresnel region: r_near < r < r_fraunhofer
        where r_near ~ 2 * fiber_radius
        and r_fraunhofer ~ D^2 / λ (Fraunhofer criterion)
        """
        wl_um = wavelength_nm / 1000.0
        D = 2 * fiber_radius_um
        
        r_near = 2 * fiber_radius_um
        r_fraunhofer = D * D / wl_um  # Fraunhofer criterion
        
        # Geometric spacing from near to far
        return np.geomspace(r_near, r_fraunhofer, MultizoneConfig.FRESNEL_N_RADII)


# ==============================================================================
#  5. RENDER CONFIGURATION
# ==============================================================================
class RenderConfig:
    RES_X = 1024
    RES_Y = 1024
    SPP = 2048 # High SPP is needed to resolve the fine interference details
    MAX_DEPTH = 32
    FOV = 16.0
    VARIANT = "cuda_ad_spectral_polarized"
    
    # GPU Memory Management
    # Target maximum GPU memory usage as percentage (0.0 to 1.0)
    # Rendering will auto-batch to stay under this limit
    GPU_MAX_MEMORY_FRACTION = 0.85  # Use up to 85% of GPU memory
    GPU_MEMORY_BUFFER_MB = 512  # Reserve this much memory (MB) for system/driver overhead
    
    # Multi-scale LUT paths (yarn_distribution precomputed data)
    # Single fiber BEM data - ALWAYS in single/bem_out/ (used as base for all renders)
    LUT_PATH = os.path.join(PathConfig.SIM_IO_DIR, "shape_distributions", "yarn_distribution", "single", "bem_out", "bcsdf_render_lut.npz")
    
    # Batch rendering configuration
    BATCH_SIZE = 1  # Number of views to render in parallel on GPU
    SPP_PER_BATCH = 1024  # Memory-efficient batching for high-SPP renders
    
    # --- Main Light (Spot Beam for Fig 4d) ---
    # EMITTER_TYPE = 'spot'
    # LIGHT_INTENSITY = 40000.0   # Significantly boosted to account for d^2 falloff at ~300um distance
    # SPOT_CUTOFF = 3.0           # Tight beam angle for replicating Fig 4d spot
    # SPOT_BEAM_WIDTH = 1.0        # Sharp edge transition
    # LIGHT_DIST_MULT = 4.75        # Placement multiplier relative to camera
    EMITTER_TYPE = 'spot' 
    
    # OPTIMIZED FOR IRIDESCENCE VISUALIZATION
    # Key insight: Wider beam angle + proper distance = better color separation
    # Iridescence comes from wavelength-dependent interference, which varies with angle
    # Need sufficient angular range across the fiber array to see color gradients
    LIGHT_INTENSITY = 80000.0   # Reduced from 150k to avoid blown out highlights
    
    # Wider cutoff = more angular variation = better color gradients
    # 15° cutoff gives good coverage for typical fiber arrays (5-10μm width)
    SPOT_CUTOFF = 45.0  
    
    # Moderate beam width for smooth falloff (not too sharp, not too soft)
    SPOT_BEAM_WIDTH = 15.0 

    # Optimal light distance: 2-3x camera distance for oblique illumination
    # Oblique angles enhance interference effects through angle-dependent phase shifts
    LIGHT_DIST_MULT = 1.5   
    
    # Grazing angle attenuation - reduce but don't eliminate grazing scattering
    # Allows some scattering at extreme angles where color effects are strongest
    GRAZING_ANGLE_THRESHOLD = 0.0  # Degrees from ±90° where attenuation starts
    # --- Ambient/Env Lighting ---
    # Set to a small value to fill in dark patches and reduce noise
    ENV_LIGHT_RADIANCE = 0.05     
    
    # --- Fill Lighting (Usually 0.0 for Fig 4d high contrast) ---
    # Add some fill light to reduce black patches
    FILL_LIGHT_INTENSITY_MULT = 0.1
    FILL_LIGHT_SCALE = 1e-5      # Duplicate for script compatibility
    FILL_LIGHT_POS = [15*55, 10*55, 20*55]

    # --- Interference Controls (Required by render.py) ---
    # INTERFERENCE_MODE options:
    #   'none': No multi-fiber interference (single fiber only)
    #   'texture': Use empirical interference texture from BEM multi/single ratio
    #   'structure_factor': Use analytical structure factor from fiber positions (grating diffraction)
    #   'colorful': Position-dependent OPD for smooth rainbow gradient (RECOMMENDED)
    #   'both': Apply BOTH texture AND structure factor (most physically complete)
    INTERFERENCE_MODE = 'colorful'  # Position-dependent for smooth rainbow
    
    INTERFERENCE_SCALAR = 1.0   # Scale factor for pitch (1.0 = use actual pitch)
    INTERFERENCE_SCALAR_SINGLE = 200.0  # Boost for single-fiber self-interference
    INTERFERENCE_SCALAR_MULTI = 500.0  # Boost for multi-fiber interference
    
    # === SMOOTH RAINBOW GRADIENT CONTROLS ===
    # These control the appearance of the left-to-right color gradient
    #
    # INTERFERENCE_COLOR_STRENGTH: Controls color saturation (0.0 to 1.0)
    # Higher = more vivid colors, risk of banding at very high values
    # 0.6-0.8 gives rich colors without artifacts
    INTERFERENCE_COLOR_STRENGTH = 0.7
    
    # INTERFERENCE_SECONDARY_ORDERS: Enable higher-order interference
    # True = adds cyan/magenta between primary RGB for richer palette
    # False = purer but simpler red-green-blue transitions
    INTERFERENCE_SECONDARY_ORDERS = True
    
    # INTERFERENCE_SCENE_EXTENT: Expected width of fiber array (μm)
    # Used to normalize x-position for color mapping
    # Should match approximate (NUM_FIBERS_RENDER - 1) * PITCH_UM / 2
    INTERFERENCE_SCENE_EXTENT = 40.0  # For 20 fibers at 4μm pitch
    
    # INTERFERENCE_ENVELOPE_WIDTH: Smoothing for analytical structure factor
    # Higher = smoother but less distinct diffraction peaks
    # Lower = sharper peaks but may look artificial
    INTERFERENCE_ENVELOPE_WIDTH = 0.3
    
    # Legacy compatibility
    INTERFERENCE_STRENGTH = 10.0  # Amplification factor for structure factor deviations
    TEXTURE_BLEND_WEIGHT = 0.0  # Pure analytical for clean rainbow colors
    
    # Multi-scale interference texture settings
    # When rendering specific bundles, render_all_yarn_distributions() auto-discovers and sets these
    # Leave as None for auto-discovery of all available bundles in yarn_distribution/multi/
    INTERFERENCE_BUNDLE = None  # Auto-discovered from available bundles
    INTERFERENCE_TEXTURE_PATH = None  # Auto-discovered based on bundle

    # Multi-zone scattering regions
    COHERENCE_LENGTH_UM = 2.0  # Spatial coherence length (near-field boundary)
    FRESNEL_MAX_DISTANCE_UM = 100.0  # Fresnel region extent (far-field starts beyond this)
    
    # Polarization rendering
    ENABLE_POLARIZATION = True  # Enable polarized rendering (separate P/S channels)

    # Geometry Source - None for auto-discovery
    USE_DISTRIBUTION_FILE = True
    DISTRIBUTION_PATH = None  # Auto-discovered by render system based on current bundle


class ViewConfig:
    PERSP_CAM_POS = [15, -20, 15]  # Scaled down for micron fibers
    PERSP_LIGHT_POS = [10, -20, 25]  # Closer light
    PERSP_FOV = 35.0
    BOOST_FRONT = 25.0  # Increased lighting boost
    BOOST_BACK = 10.0  # Increased for visibility
    BOOST_SIDE = 6.0
    BOOST_PERSP = 5.0
    CAMERA_PADDING = 0.85  # Padding for auto-framing (<1.0 to crop ends)
    CAMERA_DIST_TO_FIBERS = 100.5  # Override auto-computed camera distance (μm), None for auto


# ==============================================================================
#  7. DEBUG CONFIGURATION
# ==============================================================================
class DebugConfig:
    ENABLE_PLOTS = True
    WLS_PLOT = [400.0, 700.0]  # Min and max wavelengths for comparison
    PHIS_PLOT = [0.0, 45.0, 90.0]
    THETAS_PLOT = [0.0, 45.0, 90.0]
    SAVE_INTERMEDIATE = False