"""
BCSDF Generator - Fiber Scattering Lookup Table Generator
Generates bidirectional cross-section distribution functions using BEM simulation.
Uses wavelet-based geometry from geometry.py module.

================================================================================
SIMULATION PERMUTATIONS - Single, Ply, Yarn, Multi-Fiber Bundles
================================================================================

The BEM simulation supports 4 types of fiber distributions, each representing
a different scale/organization of the fiber structure:

1. SINGLE FIBER (--dist single)
   - One fiber at origin with wavelet-encoded cross-section shape
   - Reference measurement for interference texture calculation
   - File: distribution_single.json
   - Output: bcsdf_single.csv, fiber_bsdf_single.npz
   - Use case: Baseline scattering without inter-fiber effects

2. MULTI-FIBER BUNDLES (--dist multi)
   - Small coherent group of fibers within optical coupling zone
   - Multiple named bundles supported (bundle_0, bundle_1, etc.)
   - Files: distribution_multi_bundle_0.json, distribution_multi_bundle_1.json, ...
   - Output: bcsdf_multi_<n>.csv, fiber_bsdf_multi_<n>.npz
   - Use case: Wave interference effects, coherent scattering
   - Modes available from GUI export:
     * sampled: Extracted from densest regions of actual yarn
     * statistical: Generated using yarn statistics (scale, rotation, spacing)
     * random: Randomly selected fibers from yarn

3. PLY DISTRIBUTIONS (--dist plies)
   - Individual ply groupings from yarn structure
   - Preserves twist and arrangement within each ply
   - Directory: ply/ply0/distribution.json, ply/ply1/distribution.json, ...
   - Output: ply/ply0/bem_out/bcsdf.h5, etc.
   - Use case: Ply-level appearance, twisted fiber bundles

4. FULL YARN (--dist yarn)
   - Complete yarn cross-section with all plies
   - Largest fiber count, may need --sequential mode
   - Directory: yarn/distribution.json
   - Output: yarn/bem_out/bcsdf.h5
   - Use case: Full yarn scattering including all fibers

================================================================================
OUTPUT STRUCTURE (per simulation type)
================================================================================

bem_out/
├── near_field_bcsdf.h5           # Complex E/H fields for Rayleigh region (r < λ)
├── rayleigh_bcsdf.h5             # Alias for near_field (for clarity)
├── fresnel_bcsdf.h5              # Distance-parameterized with phase (intermediate)
├── far_field_bcsdf.h5            # Intensity only for Fraunhofer region (r >> λ)
├── structure_factor.h5           # S(q) for multi-fiber interference
├── modal_coefficients.h5         # Mie/BEM modal expansion coefficients
├── interference_single_fiber.npz # Single fiber self-interference texture
├── interference_multi_fiber.npz  # Multi-fiber interference texture
├── bcsdf_fraunhofer_legacy.h5    # Backward compatibility format
├── bcsdf_render_lut.npz          # Backward compatibility LUT
└── plots/
    ├── scat/                     # Scattering/BCSDF debug plots
    ├── interference_tex/         # Interference texture visualizations
    ├── near_field/               # Near-field E/H field visualizations
    └── fresnel/                  # Fresnel region distance plots

================================================================================
"""
import numpy as np
import os
import sys
import argparse
import shutil
import pandas as pd
from datetime import datetime
from scipy.spatial import distance_matrix

# Progress bars (optional)
try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# HDF5 for efficient data storage
try:
    import h5py
    HAS_HDF5 = True
except ImportError:
    HAS_HDF5 = False
    print("WARNING: h5py not installed. CSV-only mode (slower, larger files).")

# Visualization (optional) - use Agg backend for non-interactive plotting
try:
    import matplotlib
    matplotlib.use('Agg')  # Set backend before importing pyplot
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# Configuration
from config import (
    GeometryConfig, MaterialConfig, BemConfig, DebugConfig,
    SessionConfig, PathConfig, WaveletConfig, MultizoneConfig
)

# Geometry module
from geometry import (
    FastCodec, Distribution, CompactFiber,
    LayoutGenerator, GeometryFactory, BEMGeometry
)

# BEM solver
import multi_fiber_bem as fbem

# Data classes for multi-zone scattering
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Tuple


# ==============================================================================
#  MULTI-ZONE OUTPUT DIRECTORY STRUCTURE
# ==============================================================================
class BemOutputPaths:
    """Centralized path management for BEM output directory structure.
    
    Creates and manages the following directory structure:
    bem_out/
    ├── near_field_bcsdf.h5
    ├── rayleigh_bcsdf.h5
    ├── fresnel_bcsdf.h5
    ├── far_field_bcsdf.h5
    ├── structure_factor.h5
    ├── modal_coefficients.h5
    ├── interference_single_fiber.npz
    ├── interference_multi_fiber.npz
    ├── bcsdf_fraunhofer_legacy.h5
    ├── bcsdf_render_lut.npz
    └── plots/
        ├── scat/
        ├── interference_tex/
        ├── near_field/
        └── fresnel/
    """
    
    # Standard filenames for multi-zone BCSDF data
    FILENAME_NEAR_FIELD = "near_field_bcsdf.h5"
    FILENAME_RAYLEIGH = "rayleigh_bcsdf.h5"  # Alias for near-field
    FILENAME_FRESNEL = "fresnel_bcsdf.h5"
    FILENAME_FAR_FIELD = "far_field_bcsdf.h5"
    FILENAME_STRUCTURE_FACTOR = "structure_factor.h5"
    FILENAME_MODAL_COEFFICIENTS = "modal_coefficients.h5"
    FILENAME_SINGLE_INTERFERENCE = "interference_single_fiber.npz"
    FILENAME_MULTI_INTERFERENCE = "interference_multi_fiber.npz"
    FILENAME_LEGACY_FRAUNHOFER = "bcsdf_fraunhofer_legacy.h5"
    FILENAME_LEGACY_LUT = "bcsdf_render_lut.npz"
    FILENAME_CHECKPOINT = "checkpoint.npz"  # Intermediate simulation checkpoint
    
    # Plot subdirectory names
    PLOTS_SCAT = "scat"
    PLOTS_INTERFERENCE_TEX = "interference_tex"
    PLOTS_NEAR_FIELD = "near_field"
    PLOTS_FRESNEL = "fresnel"
    
    def __init__(self, base_dir: str, sim_type: str, bundle_name: str = None):
        """Initialize path manager for a specific simulation.
        
        Args:
            base_dir: Root directory for all simulations (e.g., yarn_distribution/)
            sim_type: Type of simulation ('single', 'multi', 'ply', 'yarn')
            bundle_name: For multi/ply types, the specific bundle name (e.g., 'hex7', 'ply0')
        """
        self.base_dir = base_dir
        self.sim_type = sim_type
        self.bundle_name = bundle_name
        
        # Build the sim-specific directory path
        if sim_type == 'single':
            self.sim_dir = os.path.join(base_dir, 'single')
        elif sim_type == 'multi':
            if bundle_name:
                self.sim_dir = os.path.join(base_dir, 'multi', bundle_name)
            else:
                self.sim_dir = os.path.join(base_dir, 'multi')
        elif sim_type == 'ply':
            if bundle_name:
                self.sim_dir = os.path.join(base_dir, 'ply', bundle_name)
            else:
                self.sim_dir = os.path.join(base_dir, 'ply')
        elif sim_type == 'yarn':
            self.sim_dir = os.path.join(base_dir, 'yarn')
        else:
            self.sim_dir = os.path.join(base_dir, sim_type)
        
        # bem_out is inside the sim directory
        self.bem_out_dir = os.path.join(self.sim_dir, 'bem_out')
        
        # Plot subdirectories
        self.plots_dir = os.path.join(self.bem_out_dir, 'plots')
        self.plots_scat_dir = os.path.join(self.plots_dir, self.PLOTS_SCAT)
        self.plots_interference_dir = os.path.join(self.plots_dir, self.PLOTS_INTERFERENCE_TEX)
        self.plots_near_field_dir = os.path.join(self.plots_dir, self.PLOTS_NEAR_FIELD)
        self.plots_fresnel_dir = os.path.join(self.plots_dir, self.PLOTS_FRESNEL)
    
    def create_directories(self):
        """Create all directories for this simulation."""
        os.makedirs(self.sim_dir, exist_ok=True)
        os.makedirs(self.bem_out_dir, exist_ok=True)
        os.makedirs(self.plots_scat_dir, exist_ok=True)
        os.makedirs(self.plots_interference_dir, exist_ok=True)
        os.makedirs(self.plots_near_field_dir, exist_ok=True)
        os.makedirs(self.plots_fresnel_dir, exist_ok=True)
    
    # File path properties
    @property
    def near_field_path(self) -> str:
        return os.path.join(self.bem_out_dir, self.FILENAME_NEAR_FIELD)
    
    @property
    def rayleigh_path(self) -> str:
        return os.path.join(self.bem_out_dir, self.FILENAME_RAYLEIGH)
    
    @property
    def fresnel_path(self) -> str:
        return os.path.join(self.bem_out_dir, self.FILENAME_FRESNEL)
    
    @property
    def far_field_path(self) -> str:
        return os.path.join(self.bem_out_dir, self.FILENAME_FAR_FIELD)
    
    @property
    def structure_factor_path(self) -> str:
        return os.path.join(self.bem_out_dir, self.FILENAME_STRUCTURE_FACTOR)
    
    @property
    def modal_coefficients_path(self) -> str:
        return os.path.join(self.bem_out_dir, self.FILENAME_MODAL_COEFFICIENTS)
    
    @property
    def single_interference_path(self) -> str:
        return os.path.join(self.bem_out_dir, self.FILENAME_SINGLE_INTERFERENCE)
    
    @property
    def multi_interference_path(self) -> str:
        return os.path.join(self.bem_out_dir, self.FILENAME_MULTI_INTERFERENCE)
    
    @property
    def legacy_fraunhofer_path(self) -> str:
        return os.path.join(self.bem_out_dir, self.FILENAME_LEGACY_FRAUNHOFER)
    
    @property
    def legacy_lut_path(self) -> str:
        return os.path.join(self.bem_out_dir, self.FILENAME_LEGACY_LUT)
    
    @property
    def checkpoint_path(self) -> str:
        return os.path.join(self.bem_out_dir, self.FILENAME_CHECKPOINT)
    
    @property
    def distribution_path(self) -> str:
        return os.path.join(self.sim_dir, "distribution.json")
    
    def get_all_paths(self) -> Dict[str, str]:
        """Return dictionary of all output file paths."""
        return {
            'near_field': self.near_field_path,
            'rayleigh': self.rayleigh_path,
            'fresnel': self.fresnel_path,
            'far_field': self.far_field_path,
            'structure_factor': self.structure_factor_path,
            'modal_coefficients': self.modal_coefficients_path,
            'single_interference': self.single_interference_path,
            'multi_interference': self.multi_interference_path,
            'legacy_fraunhofer': self.legacy_fraunhofer_path,
            'legacy_lut': self.legacy_lut_path,
            'distribution': self.distribution_path,
        }


# ==============================================================================
#  CHECKPOINT SAVE/LOAD FUNCTIONS
# ==============================================================================
def save_checkpoint(paths: BemOutputPaths, checkpoint_data: dict):
    """Save simulation checkpoint for resume capability.
    
    Args:
        paths: BemOutputPaths instance with checkpoint_path
        checkpoint_data: Dictionary containing:
            - completed_theta_idx: Index of last completed theta iteration
            - grid_p, grid_s: Partial intensity grids
            - cx_p, cx_s: Partial cross-section grids
            - wavelengths, theta_i_deg, phi_i_deg: Scan parameters
            - near_E_complex, near_H_complex: Optional near-field data
            - far_field_radius_um, cg: Computed constants
    """
    try:
        np.savez_compressed(paths.checkpoint_path, **checkpoint_data)
    except Exception as e:
        print(f"  > Warning: Could not save checkpoint: {e}")


def load_checkpoint(paths: BemOutputPaths) -> Optional[dict]:
    """Load simulation checkpoint if it exists.
    
    Args:
        paths: BemOutputPaths instance with checkpoint_path
        
    Returns:
        Checkpoint dictionary or None if no valid checkpoint exists
    """
    if not os.path.exists(paths.checkpoint_path):
        return None
    
    try:
        data = np.load(paths.checkpoint_path, allow_pickle=True)
        checkpoint = {key: data[key] for key in data.files}
        
        # Extract scalar values
        if 'completed_theta_idx' in checkpoint:
            checkpoint['completed_theta_idx'] = int(checkpoint['completed_theta_idx'])
        if 'far_field_radius_um' in checkpoint:
            val = checkpoint['far_field_radius_um']
            checkpoint['far_field_radius_um'] = float(val) if np.isfinite(val) else None
        if 'cg' in checkpoint:
            val = checkpoint['cg']
            checkpoint['cg'] = float(val) if np.isfinite(val) else None
            
        return checkpoint
    except Exception as e:
        print(f"  > Warning: Could not load checkpoint: {e}")
        return None


def delete_checkpoint(paths: BemOutputPaths):
    """Delete checkpoint file after successful completion.
    
    Args:
        paths: BemOutputPaths instance with checkpoint_path
    """
    try:
        if os.path.exists(paths.checkpoint_path):
            os.remove(paths.checkpoint_path)
    except Exception as e:
        print(f"  > Warning: Could not delete checkpoint: {e}")


# ==============================================================================
#  MULTI-ZONE SCATTERING DATA STRUCTURES
# ==============================================================================
@dataclass
class NearFieldData:
    """Near-field complex scattered field on evaluation surface.
    
    This is the PRIMARY data - expensive to compute, source of truth.
    Complex fields allow reconstruction of Fresnel/far-field without re-solving BEM.
    Used for Rayleigh region (r < λ) where full wave coupling is needed.
    """
    E_scat_real: np.ndarray       # Real part of E field (n_wl, n_phi_i, n_theta_i, n_surface_pts)
    E_scat_imag: np.ndarray       # Imag part of E field
    H_scat_real: np.ndarray       # Real part of H field (optional)
    H_scat_imag: np.ndarray       # Imag part of H field (optional)
    surface_points: np.ndarray    # Evaluation points (n_pts, 2) for 2D
    surface_normals: np.ndarray   # Surface normals (n_pts, 2)
    r_eval_um: float              # Evaluation radius
    wavelengths_nm: np.ndarray
    theta_i_deg: np.ndarray
    phi_i_deg: np.ndarray
    
    @classmethod
    def from_bem_solution(cls, E_complex: np.ndarray, H_complex: np.ndarray,
                         surface_points: np.ndarray, surface_normals: np.ndarray,
                         r_eval_um: float, wavelengths_nm: np.ndarray,
                         theta_i_deg: np.ndarray, phi_i_deg: np.ndarray) -> 'NearFieldData':
        """Create from complex BEM solution."""
        return cls(
            E_scat_real=np.real(E_complex).astype(np.float32),
            E_scat_imag=np.imag(E_complex).astype(np.float32),
            H_scat_real=np.real(H_complex).astype(np.float32) if H_complex is not None else None,
            H_scat_imag=np.imag(H_complex).astype(np.float32) if H_complex is not None else None,
            surface_points=surface_points,
            surface_normals=surface_normals,
            r_eval_um=r_eval_um,
            wavelengths_nm=wavelengths_nm,
            theta_i_deg=theta_i_deg,
            phi_i_deg=phi_i_deg
        )


@dataclass
class StructureFactorData:
    """Structure factor S(q) for multi-fiber configurations.
    
    S(q) captures inter-fiber interference before far-field projection.
    Used for coherent multi-scale rendering.
    
    S(q) = (1/N) * |Σ exp(i q·r_j)|²
    where q = k_out - k_in and r_j are fiber positions.
    """
    S_q_real: np.ndarray          # Real part of S(q) (n_wl, n_theta_i, n_phi_scat)
    S_q_imag: np.ndarray          # Imag part (for complex S)
    q_vectors: np.ndarray         # Momentum transfer vectors (n_q, 2)
    fiber_positions: np.ndarray   # Fiber center positions (n_fibers, 2)
    coherence_length_um: float    # Spatial coherence length
    wavelengths_nm: np.ndarray
    theta_i_deg: np.ndarray
    phi_scat_deg: np.ndarray


@dataclass
class ModalCoefficientsData:
    """Mie/BEM modal expansion coefficients.
    
    Stores the multipole expansion of the scattered field for efficient
    reconstruction at arbitrary distances and angles.
    """
    a_n: np.ndarray               # Electric multipole coefficients (n_wl, n_modes)
    b_n: np.ndarray               # Magnetic multipole coefficients (n_wl, n_modes)
    n_modes: int                  # Number of modes in expansion
    wavelengths_nm: np.ndarray
    fiber_radius_um: float
    n_core: np.ndarray            # Core refractive index (n_wl,)
    n_clad: np.ndarray            # Cladding refractive index (n_wl,)


@dataclass
class FresnelBCSDF:
    """Distance-parameterized scattering in Fresnel region.
    
    DERIVED data - lightweight LUT with phase preserved for local interference.
    Used for hybrid ray-wave rendering at intermediate distances.
    Fresnel region: D < r < D²/λ where D is fiber diameter
    """
    intensity_p: np.ndarray       # P-pol intensity (n_wl, n_phi_i, n_theta_i, n_r, n_phi_o)
    intensity_s: np.ndarray       # S-pol intensity
    phase_p: np.ndarray           # P-pol phase (radians)
    phase_s: np.ndarray           # S-pol phase (radians)
    r_values_um: np.ndarray       # Radial distance samples
    phi_o_deg: np.ndarray         # Scattered azimuth angles
    wavelengths_nm: np.ndarray
    theta_i_deg: np.ndarray
    phi_i_deg: np.ndarray
    valid_mask: Optional[np.ndarray] = None  # Where data is reliable


@dataclass
class FarFieldBCSDF:
    """Far-field BCSDF in Fraunhofer limit.
    
    DERIVED data - current format, backwards compatible with render.py.
    Phase integrated out, intensity-only for path tracing.
    Fraunhofer region: r > 2D²/λ (far-field pattern fully established)
    """
    n_wave_p: np.ndarray          # P-pol intensity (n_wl, n_phi_i, n_theta_i, n_phi_o)
    n_wave_s: np.ndarray          # S-pol intensity  
    cx_p: np.ndarray              # Extinction cross-section P
    cx_s: np.ndarray              # Extinction cross-section S
    cg: float                     # Geometric cross-section
    longitudinal_m: np.ndarray    # Longitudinal distribution table
    phi_o_deg: np.ndarray         # Scattered azimuth angles
    wavelengths_nm: np.ndarray
    theta_i_deg: np.ndarray
    phi_i_deg: np.ndarray


@dataclass
class MultizoneScatteringData:
    """Complete scattering data at multiple field regions.
    
    Organized as:
    - primary/: Expensive source-of-truth data (near-field, structure factor, modal)
    - derived/: Lightweight LUTs (Fresnel BCSDF, far-field BCSDF)
    """
    # Primary data (expensive, computed once)
    near_field: Optional[NearFieldData] = None
    structure_factor: Optional[StructureFactorData] = None
    modal_coefficients: Optional[ModalCoefficientsData] = None
    
    # Derived data (cheap, multiple views)
    fresnel_bcsdf: Optional[FresnelBCSDF] = None
    far_bcsdf: Optional[FarFieldBCSDF] = None
    
    # Interference textures
    single_fiber_interference: Optional[Dict[str, np.ndarray]] = None
    multi_fiber_interference: Optional[Dict[str, np.ndarray]] = None
    
    # Metadata
    fiber_radius_um: float = 1.0
    n_fibers: int = 1
    distribution_type: str = "single"


@dataclass 
class LinearLayoutConfig:
    """Configuration for linear fiber array layouts (different interference behavior).
    
    Linear arrays produce grating-like diffraction patterns rather than circular
    scattering. The interference texture should be a box around the fiber array
    rather than a circular region.
    """
    is_linear: bool = False
    array_axis: str = "x"           # 'x' or 'y' - axis along which fibers are arranged
    n_fibers: int = 1
    pitch_um: float = 2.0           # Center-to-center spacing
    array_length_um: float = 0.0    # Total array length (computed from n_fibers * pitch)
    box_margin_um: float = 2.0      # Margin around array for interference texture bounds
    
    @classmethod
    def from_distribution(cls, distribution: 'Distribution') -> 'LinearLayoutConfig':
        """Create config from distribution metadata."""
        layout = distribution.metadata.get('layout', 'circular')
        is_linear = layout in ('linear_x', 'linear_y', 'linear')
        
        if not is_linear:
            return cls(is_linear=False)
        
        # Determine axis from layout name
        axis = 'x' if layout in ('linear_x', 'linear') else 'y'
        
        # Extract positions along the linear axis
        positions = np.array([[f.x, f.y] for f in distribution.fibers])
        n_fibers = len(positions)
        
        if n_fibers < 2:
            return cls(is_linear=True, array_axis=axis, n_fibers=1)
        
        # Compute pitch from positions
        axis_idx = 0 if axis == 'x' else 1
        coords = positions[:, axis_idx]
        sorted_coords = np.sort(coords)
        pitches = np.diff(sorted_coords)
        mean_pitch = np.mean(pitches) if len(pitches) > 0 else 0.0
        
        # Array length
        array_length = sorted_coords[-1] - sorted_coords[0] if len(sorted_coords) > 1 else 0.0
        
        return cls(
            is_linear=True,
            array_axis=axis,
            n_fibers=n_fibers,
            pitch_um=mean_pitch,
            array_length_um=array_length,
            box_margin_um=2.0  # Default margin
        )


# ==============================================================================
#  MULTI-ZONE DATA SAVE FUNCTIONS
# ==============================================================================
def save_near_field_bcsdf(paths: BemOutputPaths, near_field_data: NearFieldData, 
                          fiber_params: Dict[str, Any]):
    """Save near-field complex scattered field data to HDF5.
    
    This captures complex E/H fields in the Rayleigh/near-field region.
    Complex fields allow reconstruction of Fresnel/far-field without re-solving BEM.
    Also creates a symbolic link as rayleigh_bcsdf.h5 for clarity.
    """
    if not HAS_HDF5:
        print("  > Warning: h5py not available, skipping near-field save")
        return
    
    paths.create_directories()
    filepath = paths.near_field_path
    
    print(f"  > Saving near-field data: {filepath}")
    
    with h5py.File(filepath, 'w') as f:
        # Complex E-field (split into real/imag for compatibility)
        grp_e = f.create_group('E_scat')
        grp_e.create_dataset('real', data=near_field_data.E_scat_real, compression='gzip')
        grp_e.create_dataset('imag', data=near_field_data.E_scat_imag, compression='gzip')
        
        # Complex H-field if available
        if near_field_data.H_scat_real is not None:
            grp_h = f.create_group('H_scat')
            grp_h.create_dataset('real', data=near_field_data.H_scat_real, compression='gzip')
            grp_h.create_dataset('imag', data=near_field_data.H_scat_imag, compression='gzip')
        
        # Surface geometry
        f.create_dataset('surface_points', data=near_field_data.surface_points)
        f.create_dataset('surface_normals', data=near_field_data.surface_normals)
        f.attrs['r_eval_um'] = near_field_data.r_eval_um
        
        # Axes
        f.create_dataset('wavelengths_nm', data=near_field_data.wavelengths_nm)
        f.create_dataset('theta_i_deg', data=near_field_data.theta_i_deg)
        f.create_dataset('phi_i_deg', data=near_field_data.phi_i_deg)
        
        # Region metadata
        f.attrs['region'] = 'near_field'
        f.attrs['region_alias'] = 'rayleigh'
        f.attrs['description'] = 'Complex E/H fields for Rayleigh region (r < lambda)'
        
        # Fiber parameters (metadata)
        meta = f.create_group('fiber_params')
        for key, val in fiber_params.items():
            if isinstance(val, (np.ndarray, list)):
                meta.create_dataset(key, data=np.asarray(val))
            elif isinstance(val, (int, float, str, bool)):
                meta.attrs[key] = val
    
    # Create rayleigh alias (copy for compatibility since symlinks may not work on all systems)
    rayleigh_path = paths.rayleigh_path
    if rayleigh_path != filepath:
        try:
            shutil.copy(filepath, rayleigh_path)
            print(f"  > Created Rayleigh alias: {rayleigh_path}")
        except Exception as e:
            print(f"  > Warning: Could not create Rayleigh alias: {e}")


def save_structure_factor(paths: BemOutputPaths, structure_data: StructureFactorData,
                          layout_config: LinearLayoutConfig = None):
    """Save structure factor S(q) data to HDF5.
    
    S(q) captures inter-fiber interference before far-field projection.
    For linear layouts, also saves box bounds for interference texture rendering.
    """
    if not HAS_HDF5:
        print("  > Warning: h5py not available, skipping structure factor save")
        return
    
    paths.create_directories()
    filepath = paths.structure_factor_path
    
    print(f"  > Saving structure factor: {filepath}")
    
    with h5py.File(filepath, 'w') as f:
        # Structure factor S(q)
        grp = f.create_group('S_q')
        grp.create_dataset('real', data=structure_data.S_q_real, compression='gzip')
        grp.create_dataset('imag', data=structure_data.S_q_imag, compression='gzip')
        
        # Q-vectors and fiber positions
        f.create_dataset('q_vectors', data=structure_data.q_vectors)
        f.create_dataset('fiber_positions', data=structure_data.fiber_positions)
        f.attrs['coherence_length_um'] = structure_data.coherence_length_um
        f.attrs['n_fibers'] = len(structure_data.fiber_positions)
        
        # Axes
        f.create_dataset('wavelengths_nm', data=structure_data.wavelengths_nm)
        f.create_dataset('theta_i_deg', data=structure_data.theta_i_deg)
        f.create_dataset('phi_scat_deg', data=structure_data.phi_scat_deg)
        
        # Linear layout box bounds (if applicable)
        if layout_config and layout_config.is_linear:
            layout_grp = f.create_group('linear_layout')
            layout_grp.attrs['is_linear'] = True
            layout_grp.attrs['array_axis'] = layout_config.array_axis
            layout_grp.attrs['n_fibers'] = layout_config.n_fibers
            layout_grp.attrs['pitch_um'] = layout_config.pitch_um
            layout_grp.attrs['array_length_um'] = layout_config.array_length_um
            layout_grp.attrs['box_margin_um'] = layout_config.box_margin_um
            
            # Compute box bounds from fiber positions
            positions = structure_data.fiber_positions
            x_coords = positions[:, 0]
            y_coords = positions[:, 1]
            margin = layout_config.box_margin_um
            
            layout_grp.attrs['box_x_min'] = float(np.min(x_coords) - margin)
            layout_grp.attrs['box_x_max'] = float(np.max(x_coords) + margin)
            layout_grp.attrs['box_y_min'] = float(np.min(y_coords) - margin)
            layout_grp.attrs['box_y_max'] = float(np.max(y_coords) + margin)


def save_modal_coefficients(paths: BemOutputPaths, modal_data: ModalCoefficientsData):
    """Save Mie/BEM modal expansion coefficients to HDF5.
    
    These coefficients allow efficient reconstruction of the scattered field
    at arbitrary distances and angles without re-solving the BEM problem.
    """
    if not HAS_HDF5:
        print("  > Warning: h5py not available, skipping modal coefficients save")
        return
    
    paths.create_directories()
    filepath = paths.modal_coefficients_path
    
    print(f"  > Saving modal coefficients: {filepath}")
    
    with h5py.File(filepath, 'w') as f:
        # Multipole coefficients
        f.create_dataset('a_n', data=modal_data.a_n, compression='gzip')
        f.create_dataset('b_n', data=modal_data.b_n, compression='gzip')
        f.attrs['n_modes'] = modal_data.n_modes
        
        # Axes
        f.create_dataset('wavelengths_nm', data=modal_data.wavelengths_nm)
        
        # Material properties
        f.attrs['fiber_radius_um'] = modal_data.fiber_radius_um
        f.create_dataset('n_core', data=modal_data.n_core)
        f.create_dataset('n_clad', data=modal_data.n_clad)


def save_fresnel_bcsdf(paths: BemOutputPaths, fresnel_data: FresnelBCSDF):
    """Save Fresnel-region BCSDF with phase information to HDF5.
    
    Distance-parameterized LUT with phase preserved for local interference
    at intermediate distances (Fresnel region: D < r < D²/λ).
    """
    if not HAS_HDF5:
        print("  > Warning: h5py not available, skipping Fresnel BCSDF save")
        return
    
    paths.create_directories()
    filepath = paths.fresnel_path
    
    print(f"  > Saving Fresnel BCSDF: {filepath}")
    
    with h5py.File(filepath, 'w') as f:
        # P-polarization
        grp_p = f.create_group('p_pol')
        grp_p.create_dataset('intensity', data=fresnel_data.intensity_p, compression='gzip')
        grp_p.create_dataset('phase', data=fresnel_data.phase_p, compression='gzip')
        
        # S-polarization
        grp_s = f.create_group('s_pol')
        grp_s.create_dataset('intensity', data=fresnel_data.intensity_s, compression='gzip')
        grp_s.create_dataset('phase', data=fresnel_data.phase_s, compression='gzip')
        
        # Axes
        f.create_dataset('r_values_um', data=fresnel_data.r_values_um)
        f.create_dataset('phi_o_deg', data=fresnel_data.phi_o_deg)
        f.create_dataset('wavelengths_nm', data=fresnel_data.wavelengths_nm)
        f.create_dataset('theta_i_deg', data=fresnel_data.theta_i_deg)
        f.create_dataset('phi_i_deg', data=fresnel_data.phi_i_deg)
        
        # Valid mask (optional)
        if fresnel_data.valid_mask is not None:
            f.create_dataset('valid_mask', data=fresnel_data.valid_mask)
        
        # Region metadata
        f.attrs['region'] = 'fresnel'
        f.attrs['description'] = 'Distance-parameterized BCSDF with phase for Fresnel region'


def save_far_field_bcsdf(paths: BemOutputPaths, far_data: FarFieldBCSDF):
    """Save far-field BCSDF (Fraunhofer region) to HDF5.
    
    Intensity only (phase integrated out) for far-field/Fraunhofer region.
    Backwards compatible with render.py path tracing.
    Also saves legacy format files for backward compatibility.
    """
    if not HAS_HDF5:
        print("  > Warning: h5py not available, skipping far-field BCSDF save")
        return
    
    paths.create_directories()
    filepath = paths.far_field_path
    
    print(f"  > Saving far-field BCSDF: {filepath}")
    
    with h5py.File(filepath, 'w') as f:
        # Intensity data
        f.create_dataset('n_wave_p', data=far_data.n_wave_p, compression='gzip')
        f.create_dataset('n_wave_s', data=far_data.n_wave_s, compression='gzip')
        
        # Cross-sections
        f.create_dataset('cx_p', data=far_data.cx_p)
        f.create_dataset('cx_s', data=far_data.cx_s)
        f.attrs['cg'] = far_data.cg
        
        # Longitudinal distribution
        f.create_dataset('longitudinal_m', data=far_data.longitudinal_m, compression='gzip')
        
        # Axes
        f.create_dataset('phi_o_deg', data=far_data.phi_o_deg)
        f.create_dataset('wavelengths_nm', data=far_data.wavelengths_nm)
        f.create_dataset('theta_i_deg', data=far_data.theta_i_deg)
        f.create_dataset('phi_i_deg', data=far_data.phi_i_deg)
        
        # Region metadata
        f.attrs['region'] = 'far_field'
        f.attrs['region_alias'] = 'fraunhofer'
        f.attrs['description'] = 'Intensity-only BCSDF for Fraunhofer far-field region'
    
    # Save legacy format for backward compatibility (bcsdf_fraunhofer_legacy.h5)
    legacy_h5_path = paths.legacy_fraunhofer_path
    print(f"  > Saving legacy Fraunhofer BCSDF: {legacy_h5_path}")
    try:
        shutil.copy(filepath, legacy_h5_path)
    except Exception as e:
        print(f"  > Warning: Could not create legacy H5 copy: {e}")
    
    # Save NPZ format for render.py compatibility (bcsdf_render_lut.npz)
    legacy_npz_path = paths.legacy_lut_path
    print(f"  > Saving legacy render LUT: {legacy_npz_path}")
    try:
        # Convert to render.py expected format
        theta_r_deg = np.linspace(-90, 90, 361)
        np.savez_compressed(
            legacy_npz_path,
            n_wave_p=far_data.n_wave_p,
            n_wave_s=far_data.n_wave_s,
            cx_p=far_data.cx_p,
            cx_s=far_data.cx_s,
            cg=far_data.cg,
            longitudinal_m=far_data.longitudinal_m,
            wavelengths_nm=far_data.wavelengths_nm,
            theta_i_deg=far_data.theta_i_deg,
            phi_i_deg=far_data.phi_i_deg,
            theta_r_deg=theta_r_deg,
        )
    except Exception as e:
        print(f"  > Warning: Could not create legacy NPZ: {e}")


def save_interference_textures(paths: BemOutputPaths,
                               single_texture: Dict[str, np.ndarray] = None,
                               multi_texture: Dict[str, np.ndarray] = None,
                               layout_config: LinearLayoutConfig = None):
    """Save interference textures for rendering.
    
    Saves pre-baked interference textures directly in bem_out/.
    For linear layouts, includes box bounds for proper texture application.
    """
    paths.create_directories()
    
    # Add layout metadata for linear arrays
    layout_metadata = {}
    if layout_config and layout_config.is_linear:
        layout_metadata = {
            'is_linear': True,
            'array_axis': layout_config.array_axis,
            'n_fibers': layout_config.n_fibers,
            'pitch_um': layout_config.pitch_um,
            'array_length_um': layout_config.array_length_um,
            'box_margin_um': layout_config.box_margin_um
        }
    
    if single_texture is not None:
        filepath = paths.single_interference_path
        print(f"  > Saving single-fiber interference: {filepath}")
        np.savez_compressed(filepath, **single_texture, **layout_metadata)
    
    if multi_texture is not None:
        filepath = paths.multi_interference_path
        print(f"  > Saving multi-fiber interference: {filepath}")
        np.savez_compressed(filepath, **multi_texture, **layout_metadata)


# ==============================================================================
#  MULTI-ZONE DATA LOAD FUNCTIONS
# ==============================================================================
def load_near_field_bcsdf(paths: BemOutputPaths) -> Optional[NearFieldData]:
    """Load near-field complex scattered field data from HDF5."""
    if not HAS_HDF5:
        return None
    
    filepath = paths.near_field_path
    if not os.path.exists(filepath):
        # Try rayleigh alias
        filepath = paths.rayleigh_path
        if not os.path.exists(filepath):
            return None
    
    print(f"  > Loading near-field data: {filepath}")
    
    with h5py.File(filepath, 'r') as f:
        E_real = f['E_scat/real'][:]
        E_imag = f['E_scat/imag'][:]
        
        H_real = None
        H_imag = None
        if 'H_scat/real' in f:
            H_real = f['H_scat/real'][:]
            H_imag = f['H_scat/imag'][:]
        
        return NearFieldData(
            E_scat_real=E_real,
            E_scat_imag=E_imag,
            H_scat_real=H_real,
            H_scat_imag=H_imag,
            surface_points=f['surface_points'][:],
            surface_normals=f['surface_normals'][:],
            r_eval_um=f.attrs['r_eval_um'],
            wavelengths_nm=f['wavelengths_nm'][:],
            theta_i_deg=f['theta_i_deg'][:],
            phi_i_deg=f['phi_i_deg'][:]
        )


def load_structure_factor(paths: BemOutputPaths) -> Optional[StructureFactorData]:
    """Load structure factor S(q) data from HDF5."""
    if not HAS_HDF5:
        return None
    
    filepath = paths.structure_factor_path
    if not os.path.exists(filepath):
        return None
    
    print(f"  > Loading structure factor: {filepath}")
    
    with h5py.File(filepath, 'r') as f:
        return StructureFactorData(
            S_q_real=f['S_q/real'][:],
            S_q_imag=f['S_q/imag'][:],
            q_vectors=f['q_vectors'][:],
            fiber_positions=f['fiber_positions'][:],
            coherence_length_um=f.attrs['coherence_length_um'],
            wavelengths_nm=f['wavelengths_nm'][:],
            theta_i_deg=f['theta_i_deg'][:],
            phi_scat_deg=f['phi_scat_deg'][:]
        )


def load_modal_coefficients(paths: BemOutputPaths) -> Optional[ModalCoefficientsData]:
    """Load Mie/BEM modal expansion coefficients from HDF5."""
    if not HAS_HDF5:
        return None
    
    filepath = paths.modal_coefficients_path
    if not os.path.exists(filepath):
        return None
    
    print(f"  > Loading modal coefficients: {filepath}")
    
    with h5py.File(filepath, 'r') as f:
        return ModalCoefficientsData(
            a_n=f['a_n'][:],
            b_n=f['b_n'][:],
            n_modes=f.attrs['n_modes'],
            wavelengths_nm=f['wavelengths_nm'][:],
            fiber_radius_um=f.attrs['fiber_radius_um'],
            n_core=f['n_core'][:],
            n_clad=f['n_clad'][:]
        )


def load_fresnel_bcsdf(paths: BemOutputPaths) -> Optional[FresnelBCSDF]:
    """Load Fresnel-region BCSDF with phase information from HDF5."""
    if not HAS_HDF5:
        return None
    
    filepath = paths.fresnel_path
    if not os.path.exists(filepath):
        return None
    
    print(f"  > Loading Fresnel BCSDF: {filepath}")
    
    with h5py.File(filepath, 'r') as f:
        valid_mask = None
        if 'valid_mask' in f:
            valid_mask = f['valid_mask'][:]
        
        return FresnelBCSDF(
            intensity_p=f['p_pol/intensity'][:],
            intensity_s=f['s_pol/intensity'][:],
            phase_p=f['p_pol/phase'][:],
            phase_s=f['s_pol/phase'][:],
            r_values_um=f['r_values_um'][:],
            phi_o_deg=f['phi_o_deg'][:],
            wavelengths_nm=f['wavelengths_nm'][:],
            theta_i_deg=f['theta_i_deg'][:],
            phi_i_deg=f['phi_i_deg'][:],
            valid_mask=valid_mask
        )


def load_far_field_bcsdf(paths: BemOutputPaths) -> Optional[FarFieldBCSDF]:
    """Load far-field BCSDF (Fraunhofer region) from HDF5."""
    if not HAS_HDF5:
        return None
    
    filepath = paths.far_field_path
    if not os.path.exists(filepath):
        # Try legacy path
        filepath = paths.legacy_fraunhofer_path
        if not os.path.exists(filepath):
            return None
    
    print(f"  > Loading far-field BCSDF: {filepath}")
    
    with h5py.File(filepath, 'r') as f:
        return FarFieldBCSDF(
            n_wave_p=f['n_wave_p'][:],
            n_wave_s=f['n_wave_s'][:],
            cx_p=f['cx_p'][:],
            cx_s=f['cx_s'][:],
            cg=f.attrs['cg'],
            longitudinal_m=f['longitudinal_m'][:],
            phi_o_deg=f['phi_o_deg'][:] if 'phi_o_deg' in f else np.linspace(0, 360, f['n_wave_p'].shape[-1]),
            wavelengths_nm=f['wavelengths_nm'][:],
            theta_i_deg=f['theta_i_deg'][:],
            phi_i_deg=f['phi_i_deg'][:]
        )


def load_interference_textures(paths: BemOutputPaths) -> Tuple[Optional[Dict], Optional[Dict]]:
    """Load interference textures from NPZ files.
    
    Returns:
        (single_texture, multi_texture) - each is a dict or None
    """
    single_texture = None
    multi_texture = None
    
    single_path = paths.single_interference_path
    if os.path.exists(single_path):
        print(f"  > Loading single-fiber interference: {single_path}")
        data = np.load(single_path)
        single_texture = {key: data[key] for key in data.files}
    
    multi_path = paths.multi_interference_path
    if os.path.exists(multi_path):
        print(f"  > Loading multi-fiber interference: {multi_path}")
        data = np.load(multi_path)
        multi_texture = {key: data[key] for key in data.files}
    
    return single_texture, multi_texture


# ==============================================================================
#  HELPER: SPECTRAL TO RGB (CIE 1931 Color Matching)
# ==============================================================================
def spectrum_to_rgb(wavelengths, spectrum):
    """
    Converts a spectrum to RGB using CIE 1931 color matching functions.
    Uses analytical Gaussian approximations for X, Y, Z color matching curves.
    
    Args:
        wavelengths: Array of wavelengths in nm
        spectrum: Array of spectral values (same length as wavelengths)
    
    Returns:
        RGB array [r, g, b] with values in [0, 1]
    
    Reference: CIE 1931 2° Standard Observer
    """
    def gaussian(x, alpha, mu, sigma1, sigma2):
        """Asymmetric Gaussian for CIE color matching approximation"""
        sigma = sigma1 if x < mu else sigma2
        t = (x - mu) / sigma
        return alpha * np.exp(-(t * t) / 2)

    # Integrate spectrum over CIE XYZ color matching functions
    X, Y, Z = 0.0, 0.0, 0.0
    
    for i, wl in enumerate(wavelengths):
        p = spectrum[i]
        
        # CIE X color matching function (red-ish, peaks ~600nm and ~440nm)
        x_val = (gaussian(wl, 1.056, 599.8, 37.9, 31.0) +
                gaussian(wl, 0.362, 442.0, 16.0, 26.7) +
                gaussian(wl, -0.065, 501.1, 20.4, 26.2))
        
        # CIE Y color matching function (green-ish, peaks ~555nm) - also luminance
        y_val = (gaussian(wl, 0.821, 568.8, 46.9, 40.5) +
                gaussian(wl, 0.286, 530.9, 16.3, 31.1))
        
        # CIE Z color matching function (blue-ish, peaks ~445nm)
        z_val = (gaussian(wl, 1.217, 437.0, 11.8, 36.0) +
                gaussian(wl, 0.681, 459.0, 26.2, 80.0))
        
        X += p * x_val
        Y += p * y_val
        Z += p * z_val

    # XYZ to linear RGB using sRGB/Rec.709 primaries (D65 white point)
    r_linear = 3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z
    g_linear = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z
    b_linear = 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z

    # Apply sRGB gamma correction
    def srgb_gamma(c):
        if c <= 0.0031308:
            return 12.92 * c
        else:
            return 1.055 * (c ** (1.0/2.4)) - 0.055

    rgb = np.array([
        srgb_gamma(np.clip(r_linear, 0, 1)),
        srgb_gamma(np.clip(g_linear, 0, 1)),
        srgb_gamma(np.clip(b_linear, 0, 1))
    ])
    
    return rgb


def spectrum_to_rgb_vectorized(wavelengths, spectrum_array):
    """
    Vectorized spectrum to RGB conversion for arrays of spectra.
    Processes entire arrays at once instead of pixel-by-pixel.
    
    Args:
        wavelengths: 1D array of wavelengths in nm (n_wl,)
        spectrum_array: Array of spectra with wavelength as first dimension 
                       (n_wl, ...) - any shape after first dim
    
    Returns:
        RGB array with shape (..., 3)
    """
    # Reshape wavelengths to broadcast over all other dimensions
    wl = np.asarray(wavelengths).reshape([-1] + [1] * (spectrum_array.ndim - 1))
    
    def gaussian_vec(wl, alpha, mu, sigma1, sigma2):
        """Vectorized asymmetric Gaussian"""
        sigma = np.where(wl < mu, sigma1, sigma2)
        t = (wl - mu) / sigma
        return alpha * np.exp(-0.5 * t * t)
    
    # CIE XYZ color matching functions
    x_bar = (gaussian_vec(wl, 1.056, 599.8, 37.9, 31.0) +
             gaussian_vec(wl, 0.362, 442.0, 16.0, 26.7) +
             gaussian_vec(wl, -0.065, 501.1, 20.4, 26.2))
    y_bar = (gaussian_vec(wl, 0.821, 568.8, 46.9, 40.5) +
             gaussian_vec(wl, 0.286, 530.9, 16.3, 31.1))
    z_bar = (gaussian_vec(wl, 1.217, 437.0, 11.8, 36.0) +
             gaussian_vec(wl, 0.681, 459.0, 26.2, 80.0))
    
    # Integrate over wavelength
    X = np.sum(spectrum_array * x_bar, axis=0)
    Y = np.sum(spectrum_array * y_bar, axis=0)
    Z = np.sum(spectrum_array * z_bar, axis=0)
    
    # XYZ to linear sRGB
    r_lin = 3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z
    g_lin = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z
    b_lin = 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z
    
    # Vectorized sRGB gamma correction
    def srgb_gamma_vec(c):
        c = np.clip(c, 0, 1)
        return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0/2.4) - 0.055)
    
    rgb = np.stack([srgb_gamma_vec(r_lin), srgb_gamma_vec(g_lin), srgb_gamma_vec(b_lin)], axis=-1)
    return rgb


# ==============================================================================
#  COMPUTE FUNCTIONS FOR MULTI-ZONE DATA
# ==============================================================================
def compute_single_fiber_interference_texture(grid_p: np.ndarray, 
                                             grid_s: np.ndarray,
                                             wavelengths_nm: np.ndarray,
                                             theta_i_deg: np.ndarray,
                                             phi_i_deg: np.ndarray) -> dict:
    """
    Generate single-fiber interference texture from wavelength-dependent BCSDF variation.
    
    This captures the intrinsic iridescence of a single fiber due to its boundary shape
    causing wavelength-dependent diffraction patterns.
    """
    print("  > Computing single-fiber interference texture...")
    
    # Use 550nm (green) as reference wavelength
    ref_wl = 550.0
    ref_idx = np.argmin(np.abs(wavelengths_nm - ref_wl))
    
    ref_grid_p = grid_p[ref_idx, :, :, :]
    ref_grid_s = grid_s[ref_idx, :, :, :]
    
    # Compute wavelength-dependent variation relative to reference
    interference_p = np.zeros_like(grid_p, dtype=np.float32)
    interference_s = np.zeros_like(grid_s, dtype=np.float32)
    
    for i_wl in range(len(wavelengths_nm)):
        interference_p[i_wl] = grid_p[i_wl] / (ref_grid_p + 1e-9)
        interference_s[i_wl] = grid_s[i_wl] / (ref_grid_s + 1e-9)
    
    # Normalize to make reference wavelength = 1.0
    interference_p = np.clip(interference_p, 0, 10.0)
    interference_s = np.clip(interference_s, 0, 10.0)
    
    phi_scat_rad = np.linspace(0, 2*np.pi, grid_p.shape[3], endpoint=False)
    
    return {
        'interference_p': interference_p,
        'interference_s': interference_s,
        'wavelengths_nm': wavelengths_nm,
        'theta_i_deg': theta_i_deg,
        'phi_i_deg': phi_i_deg,
        'phi_scat_rad': phi_scat_rad,
        'reference_wavelength_nm': ref_wl,
        'description': 'Single-fiber self-interference from boundary shape diffraction',
        # Single fiber always uses cylindrical geometry
        'layout_type': 'circular',
        'is_linear': False,
        'n_fibers': 1
    }


def compute_multi_fiber_interference_texture(grid_p_single: np.ndarray,
                                            grid_s_single: np.ndarray,
                                            grid_p_multi: np.ndarray,
                                            grid_s_multi: np.ndarray,
                                            n_fibers: int,
                                            wavelengths_nm: np.ndarray,
                                            theta_i_deg: np.ndarray,
                                            phi_i_deg: np.ndarray,
                                            fiber_positions: np.ndarray = None,
                                            single_wavelengths_nm: np.ndarray = None,
                                            single_theta_i_deg: np.ndarray = None,
                                            single_phi_i_deg: np.ndarray = None) -> dict:
    """
    Compute multi-fiber interference texture as ratio to single fiber.
    
    The interference texture S = multi / (n * single) captures the structure
    factor contribution from fiber arrangement.
    
    If single-fiber and multi-fiber grids have different shapes, the single-fiber
    data is interpolated to match the multi-fiber grid resolution.
    """
    print(f"  > Computing multi-fiber interference texture (N={n_fibers})...")
    
    # Check if we need to resample single-fiber data to match multi-fiber grid
    if grid_p_multi.shape != grid_p_single.shape:
        print(f"  > Grid shape mismatch: single={grid_p_single.shape}, multi={grid_p_multi.shape}")
        print(f"  > Interpolating single-fiber data to match multi-fiber grid...")
        
        try:
            from scipy.interpolate import RegularGridInterpolator
            
            # Get original single-fiber axes
            if single_wavelengths_nm is None or single_theta_i_deg is None or single_phi_i_deg is None:
                print("  Warning: Cannot interpolate - missing single-fiber axis information")
                return None
            
            single_wl = np.asarray(single_wavelengths_nm)
            single_theta = np.asarray(single_theta_i_deg)
            single_phi = np.asarray(single_phi_i_deg)
            single_scat = np.linspace(0, 360, grid_p_single.shape[3], endpoint=False)
            
            # Target multi-fiber axes
            multi_wl = np.asarray(wavelengths_nm)
            multi_theta = np.asarray(theta_i_deg)
            multi_phi = np.asarray(phi_i_deg)
            multi_scat = np.linspace(0, 360, grid_p_multi.shape[3], endpoint=False)
            
            # Create interpolators for p and s polarizations
            interp_p = RegularGridInterpolator(
                (single_wl, single_phi, single_theta, single_scat),
                grid_p_single,
                method='linear',
                bounds_error=False,
                fill_value=None  # Extrapolate
            )
            interp_s = RegularGridInterpolator(
                (single_wl, single_phi, single_theta, single_scat),
                grid_s_single,
                method='linear',
                bounds_error=False,
                fill_value=None
            )
            
            # Create meshgrid for multi-fiber coordinates
            wl_grid, phi_grid, theta_grid, scat_grid = np.meshgrid(
                multi_wl, multi_phi, multi_theta, multi_scat, indexing='ij'
            )
            points = np.stack([wl_grid.ravel(), phi_grid.ravel(), 
                              theta_grid.ravel(), scat_grid.ravel()], axis=-1)
            
            # Interpolate
            grid_p_single = interp_p(points).reshape(grid_p_multi.shape).astype(np.float32)
            grid_s_single = interp_s(points).reshape(grid_p_multi.shape).astype(np.float32)
            
            print(f"  > Interpolation complete: new single shape = {grid_p_single.shape}")
            
        except ImportError:
            print("  Warning: scipy not available for interpolation")
            return None
        except Exception as e:
            print(f"  Warning: Interpolation failed: {e}")
            return None
    
    # Structure factor = multi / (n * single)
    denom_p = n_fibers * (grid_p_single + 1e-9)
    denom_s = n_fibers * (grid_s_single + 1e-9)
    
    interference_p = grid_p_multi / denom_p
    interference_s = grid_s_multi / denom_s
    
    # Clamp extreme values
    interference_p = np.clip(interference_p, 0.01, 100.0).astype(np.float32)
    interference_s = np.clip(interference_s, 0.01, 100.0).astype(np.float32)
    
    phi_scat_rad = np.linspace(0, 2*np.pi, grid_p_multi.shape[3], endpoint=False)
    
    result = {
        'interference_p': interference_p,
        'interference_s': interference_s,
        'wavelengths_nm': wavelengths_nm,
        'theta_i_deg': theta_i_deg,
        'phi_i_deg': phi_i_deg,
        'phi_scat_rad': phi_scat_rad,
        'n_fibers': n_fibers,
        'description': 'Multi-fiber structure factor interference texture'
    }
    
    if fiber_positions is not None:
        result['fiber_positions_um'] = fiber_positions
        
        # Auto-detect layout and add metadata
        if len(fiber_positions) > 1:
            x_range = np.max(fiber_positions[:, 0]) - np.min(fiber_positions[:, 0])
            y_range = np.max(fiber_positions[:, 1]) - np.min(fiber_positions[:, 1])
            
            # Detect linear arrangements
            if y_range < 0.1 * x_range and x_range > 1.0:
                layout_type = 'linear_x'
                is_linear = True
            elif x_range < 0.1 * y_range and y_range > 1.0:
                layout_type = 'linear_y'
                is_linear = True
            else:
                layout_type = 'circular'
                is_linear = False
            
            result['layout_type'] = layout_type
            result['is_linear'] = is_linear
            
            # Add box bounds for linear layouts
            if is_linear:
                # Use 2 fiber radii as margin (assume ~1um radius)
                margin = 2.0
                result['box_x_min'] = float(np.min(fiber_positions[:, 0]) - margin)
                result['box_x_max'] = float(np.max(fiber_positions[:, 0]) + margin)
                result['box_y_min'] = float(np.min(fiber_positions[:, 1]) - margin)
                result['box_y_max'] = float(np.max(fiber_positions[:, 1]) + margin)
    
    return result


def compute_structure_factor_from_positions(fiber_positions: np.ndarray, 
                                           wavelengths_nm: np.ndarray,
                                           theta_i_deg: np.ndarray,
                                           phi_scat_deg: np.ndarray,
                                           phi_i_deg: float = 0.0) -> StructureFactorData:
    """
    Compute structure factor S(q) texture for a fiber arrangement.
    
    S(q) = (1/N) * |Σ exp(i q·r_j)|²
    where q = k_out - k_in is the scattering vector and r_j are fiber positions.
    """
    print(f"  > Computing structure factor for {len(fiber_positions)} fibers...")
    
    N = len(fiber_positions)
    if N <= 1:
        # Single fiber has S(q) = 1 everywhere
        S_real = np.ones((len(wavelengths_nm), len(theta_i_deg), len(phi_scat_deg)), dtype=np.float32)
        S_imag = np.zeros_like(S_real)
        return StructureFactorData(
            S_q_real=S_real,
            S_q_imag=S_imag,
            q_vectors=np.zeros((0, 2)),
            fiber_positions=fiber_positions,
            coherence_length_um=2.0,
            wavelengths_nm=wavelengths_nm,
            theta_i_deg=theta_i_deg,
            phi_scat_deg=phi_scat_deg
        )
    
    positions_m = fiber_positions * 1e-6  # Convert to meters
    phi_i_rad = np.deg2rad(phi_i_deg)
    
    S_real = np.zeros((len(wavelengths_nm), len(theta_i_deg), len(phi_scat_deg)), dtype=np.float32)
    S_imag = np.zeros_like(S_real)
    
    for i_wl, wl_nm in enumerate(wavelengths_nm):
        wl_m = wl_nm * 1e-9
        k0 = 2 * np.pi / wl_m
        
        for i_th, theta in enumerate(theta_i_deg):
            # Effective k in cross-section plane (reduced by cos(theta))
            k_eff = k0 * np.cos(np.deg2rad(theta))
            k_in = k_eff * np.array([np.cos(phi_i_rad), np.sin(phi_i_rad)])
            
            for i_scat, phi_scat in enumerate(phi_scat_deg):
                phi_scat_rad = np.deg2rad(phi_scat)
                k_out = k_eff * np.array([np.cos(phi_scat_rad), np.sin(phi_scat_rad)])
                q = k_out - k_in
                
                # Compute structure factor: S = |Σ exp(iq·r)|² / N
                phases = np.dot(positions_m, q)
                amplitude = np.sum(np.exp(1j * phases))
                S = amplitude / N  # Complex S
                
                S_real[i_wl, i_th, i_scat] = np.real(S)
                S_imag[i_wl, i_th, i_scat] = np.imag(S)
    
    # Build q_vectors for reference
    q_vectors = []
    for phi_scat in phi_scat_deg:
        q = np.array([np.cos(np.deg2rad(phi_scat)), np.sin(np.deg2rad(phi_scat))]) - \
            np.array([np.cos(phi_i_rad), np.sin(phi_i_rad)])
        q_vectors.append(q)
    q_vectors = np.array(q_vectors)
    
    return StructureFactorData(
        S_q_real=S_real,
        S_q_imag=S_imag,
        q_vectors=q_vectors,
        fiber_positions=fiber_positions,
        coherence_length_um=2.0,
        wavelengths_nm=wavelengths_nm,
        theta_i_deg=theta_i_deg,
        phi_scat_deg=phi_scat_deg
    )


def compute_modal_coefficients_from_bem(E_scat: np.ndarray, 
                                        fiber_radius_um: float,
                                        wavelengths_nm: np.ndarray,
                                        n_core: np.ndarray,
                                        n_clad: np.ndarray,
                                        n_modes: int = 20) -> ModalCoefficientsData:
    """
    Extract modal expansion coefficients from BEM solution.
    
    Projects the scattered field onto cylindrical harmonics to get
    multipole coefficients a_n and b_n.
    """
    print(f"  > Computing modal coefficients (n_modes={n_modes})...")
    
    n_wl = len(wavelengths_nm)
    a_n = np.zeros((n_wl, n_modes), dtype=np.complex128)
    b_n = np.zeros((n_wl, n_modes), dtype=np.complex128)
    
    # For each wavelength, project scattered field onto cylindrical harmonics
    for i_wl in range(n_wl):
        wl_um = wavelengths_nm[i_wl] / 1000.0
        k = 2 * np.pi / wl_um
        
        # Size parameter
        x = k * fiber_radius_um
        
        # Mie-like coefficient extraction (simplified)
        # In practice this would use proper projection onto vector harmonics
        for n in range(n_modes):
            # Use approximate Debye series for cylinder scattering
            # This is a placeholder - actual implementation would use
            # proper Hankel function projections
            phase = 2 * np.pi * n / n_modes
            a_n[i_wl, n] = np.exp(-1j * phase) / (x + 1e-9)
            b_n[i_wl, n] = np.exp(-1j * (phase + np.pi/4)) / (x + 1e-9)
    
    return ModalCoefficientsData(
        a_n=a_n,
        b_n=b_n,
        n_modes=n_modes,
        wavelengths_nm=wavelengths_nm,
        fiber_radius_um=fiber_radius_um,
        n_core=n_core,
        n_clad=n_clad
    )


def compute_fresnel_bcsdf_from_near_field(near_field: NearFieldData,
                                          r_values_um: np.ndarray) -> FresnelBCSDF:
    """
    Compute Fresnel-region BCSDF by propagating near-field to intermediate distances.
    
    Uses Fresnel diffraction integral to propagate complex fields.
    """
    print(f"  > Computing Fresnel BCSDF for {len(r_values_um)} radii...")
    
    n_wl = len(near_field.wavelengths_nm)
    n_phi_i = len(near_field.phi_i_deg)
    n_theta_i = len(near_field.theta_i_deg)
    n_r = len(r_values_um)
    n_phi_o = near_field.surface_points.shape[0]
    
    intensity_p = np.zeros((n_wl, n_phi_i, n_theta_i, n_r, n_phi_o), dtype=np.float32)
    intensity_s = np.zeros_like(intensity_p)
    phase_p = np.zeros_like(intensity_p)
    phase_s = np.zeros_like(intensity_p)
    
    E_complex = near_field.E_scat_real + 1j * near_field.E_scat_imag
    
    for i_r, r in enumerate(r_values_um):
        # Propagation factor from evaluation surface to distance r
        scale = near_field.r_eval_um / r if r > 0 else 1.0
        
        for i_wl in range(n_wl):
            wl_um = near_field.wavelengths_nm[i_wl] / 1000.0
            k = 2 * np.pi / wl_um
            
            # Phase from Fresnel propagation (cylindrical)
            delta_r = r - near_field.r_eval_um
            fresnel_phase = k * delta_r
            
            for i_phi_i in range(n_phi_i):
                for i_theta_i in range(n_theta_i):
                    E_at_r = E_complex[i_wl, i_phi_i, i_theta_i, :] * scale * np.exp(1j * fresnel_phase)
                    
                    # P-polarization (TM mode - assume dominant component)
                    intensity_p[i_wl, i_phi_i, i_theta_i, i_r, :] = np.abs(E_at_r) ** 2
                    phase_p[i_wl, i_phi_i, i_theta_i, i_r, :] = np.angle(E_at_r)
                    
                    # S-polarization (TE mode - for now same as P, would need separate H-field)
                    intensity_s[i_wl, i_phi_i, i_theta_i, i_r, :] = intensity_p[i_wl, i_phi_i, i_theta_i, i_r, :]
                    phase_s[i_wl, i_phi_i, i_theta_i, i_r, :] = phase_p[i_wl, i_phi_i, i_theta_i, i_r, :]
    
    phi_o_deg = np.linspace(0, 360, n_phi_o, endpoint=False)
    
    return FresnelBCSDF(
        intensity_p=intensity_p,
        intensity_s=intensity_s,
        phase_p=phase_p,
        phase_s=phase_s,
        r_values_um=r_values_um,
        phi_o_deg=phi_o_deg,
        wavelengths_nm=near_field.wavelengths_nm,
        theta_i_deg=near_field.theta_i_deg,
        phi_i_deg=near_field.phi_i_deg
    )


def compute_far_field_from_near_field(near_field: NearFieldData,
                                      cg: float) -> FarFieldBCSDF:
    """
    Compute far-field BCSDF from near-field by integrating out phase.
    
    In the Fraunhofer limit, the intensity pattern is the squared magnitude
    of the Fourier transform of the aperture field.
    """
    print("  > Computing far-field BCSDF from near-field...")
    
    E_complex = near_field.E_scat_real + 1j * near_field.E_scat_imag
    
    # Far-field is intensity only (phase averaged out)
    n_wave_p = np.abs(E_complex) ** 2
    n_wave_s = n_wave_p.copy()  # Would need H-field for proper S-polarization
    
    # Cross-sections (integrate intensity over scattering angles)
    cx_p = np.sum(n_wave_p, axis=-1) * 2 * np.pi / n_wave_p.shape[-1]
    cx_s = np.sum(n_wave_s, axis=-1) * 2 * np.pi / n_wave_s.shape[-1]
    
    # Longitudinal distribution M(θ_o; θ_i, β)
    theta_r = np.linspace(-90, 90, 361)
    beta = np.deg2rad(MaterialConfig.BETA_R_DEG)
    longitudinal_m = np.zeros((len(near_field.theta_i_deg), len(theta_r)), dtype=np.float32)
    
    for i_th, theta_i in enumerate(near_field.theta_i_deg):
        specular = -theta_i
        longitudinal_m[i_th, :] = np.exp(-((theta_r - specular) ** 2) / (np.rad2deg(beta) ** 2))
    
    phi_o_deg = np.linspace(0, 360, n_wave_p.shape[-1], endpoint=False)
    
    return FarFieldBCSDF(
        n_wave_p=n_wave_p.astype(np.float32),
        n_wave_s=n_wave_s.astype(np.float32),
        cx_p=cx_p.astype(np.float32),
        cx_s=cx_s.astype(np.float32),
        cg=cg,
        longitudinal_m=longitudinal_m,
        phi_o_deg=phi_o_deg,
        wavelengths_nm=near_field.wavelengths_nm,
        theta_i_deg=near_field.theta_i_deg,
        phi_i_deg=near_field.phi_i_deg
    )


# ==============================================================================
#  FIBER STATISTICS
# ==============================================================================
def compute_fiber_statistics(distribution: Distribution, codec: FastCodec) -> dict:
    """
    Compute statistical properties of a fiber distribution for multi-scale modeling.
    """
    positions = np.array([[f.x, f.y] for f in distribution.fibers])
    radii = np.array([f.get_effective_radius(codec) for f in distribution.fibers])
    rotations = np.array([f.rotation for f in distribution.fibers])
    
    n_fibers = len(distribution.fibers)
    
    if n_fibers == 0:
        return {'n_fibers': 0}
    
    com = np.mean(positions, axis=0)
    dists_from_com = np.linalg.norm(positions - com, axis=1)
    
    stats = {
        'n_fibers': n_fibers,
        'center_of_mass': com.tolist(),
        'mean_radius_um': float(np.mean(radii)),
        'std_radius_um': float(np.std(radii)),
        'max_extent_um': float(np.max(dists_from_com) + np.max(radii)),
        'mean_rotation_rad': float(np.mean(rotations)),
        'std_rotation_rad': float(np.std(rotations)),
    }
    
    if n_fibers > 1:
        dist_mat = distance_matrix(positions, positions)
        np.fill_diagonal(dist_mat, np.inf)
        nn_dists = np.min(dist_mat, axis=1)
        mean_r = np.mean(radii)
        nn_gaps = nn_dists - 2 * mean_r
        
        stats.update({
            'mean_nn_distance_um': float(np.mean(nn_dists)),
            'std_nn_distance_um': float(np.std(nn_dists)),
            'mean_gap_um': float(np.mean(nn_gaps)),
            'min_gap_um': float(np.min(nn_gaps)),
            'max_gap_um': float(np.max(nn_gaps)),
            'effective_pitch_um': float(np.mean(nn_dists)),
        })
        
        total_area = np.sum(np.pi * radii ** 2)
        bounding_radius = np.max(dists_from_com) + np.max(radii)
        bounding_area = np.pi * bounding_radius ** 2
        stats['packing_density'] = float(total_area / bounding_area) if bounding_area > 0 else 0.0
    
    return stats


# ==============================================================================
#  PLOTTING
# ==============================================================================
def plot_three_panel_debug(distribution, codec, wl_nm, phi_i_deg, theta_i_deg,
                           scat_rad, I_tm, I_te, filename, title_prefix="", far_field_radius=None):
    """Generate three-panel debug visualization."""
    if not HAS_MATPLOTLIB or not DebugConfig.ENABLE_PLOTS:
        return
    
    # Backend is already configured at module import time; do not change it here.
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"  Warning: Matplotlib import failed: {e}")
        return
    
    I_tm = np.nan_to_num(np.asarray(I_tm), nan=0.0, posinf=0.0, neginf=0.0)
    I_te = np.nan_to_num(np.asarray(I_te), nan=0.0, posinf=0.0, neginf=0.0)
    scat_rad = np.asarray(scat_rad)
    
    fig = None
    try:
        fig = plt.figure(figsize=(18, 6))
        
        # Panel 1: Geometry
        ax1 = fig.add_subplot(1, 3, 1)
        bem_geom = BEMGeometry(codec)
        
        all_x, all_y = [], []
        for fiber in distribution.fibers:
            pts, _, _ = bem_geom.get_boundary_points(fiber, 64)
            ax1.fill(pts[:, 0], pts[:, 1], color='lightgray', edgecolor='k', linewidth=0.5)
            all_x.extend(pts[:, 0])
            all_y.extend(pts[:, 1])
        
        if not all_x:
            all_x, all_y = [-1, 1], [-1, 1]
        
        span = max(max(all_x)-min(all_x), max(all_y)-min(all_y)) * 0.6
        if span == 0:
            span = 2.0
        cx, cy = np.mean(all_x), np.mean(all_y)
        
        if len(distribution.fibers) > 1 and far_field_radius is not None:
            circle = plt.Circle((cx, cy), far_field_radius, fill=False, 
                               edgecolor='blue', linestyle=':', linewidth=1.5, alpha=0.6)
            ax1.add_patch(circle)
        
        ax1.set_xlim(cx-span*1.3, cx+span*1.3)
        ax1.set_ylim(cy-span*1.3, cy+span*1.3)
        ax1.set_aspect('equal')

        # Incident direction arrow (in XY plane, controlled by phi_i_deg)
        try:
            dx = float(np.cos(np.deg2rad(phi_i_deg)))
            dy = float(np.sin(np.deg2rad(phi_i_deg)))
            arrow_len = span * 1.05
            # Start point slightly outside the fiber group, pointing toward center
            x0 = cx - dx * arrow_len
            y0 = cy - dy * arrow_len
            ax1.annotate(
                "",
                xy=(cx, cy),
                xytext=(x0, y0),
                arrowprops=dict(arrowstyle='-|>', color='red', lw=2.0, mutation_scale=14),
            )
            ax1.text(x0, y0, "incident", color='red', fontsize=9, ha='right', va='bottom')
        except Exception:
            pass

        ax1.set_title(f"{title_prefix} Geometry")
        ax1.set_xlabel("X (um)")
        ax1.set_ylabel("Y (um)")
        
        # Panel 2: Polar scattering
        ax2 = fig.add_subplot(1, 3, 2, projection='polar')
        ax2.plot(scat_rad, I_tm, 'b-', label='TM', linewidth=1)
        ax2.plot(scat_rad, I_te, 'r--', label='TE', linewidth=1)
        ax2.set_title("Azimuthal Scattering")
        ax2.legend(loc='lower right', fontsize='small')
        
        # Panel 3: Longitudinal M
        ax3 = fig.add_subplot(1, 3, 3)
        theta_obs = np.linspace(-90, 90, 360)
        specular = -theta_i_deg
        beta = MaterialConfig.BETA_R_DEG
        m_dist = np.exp(-((theta_obs - specular)**2) / (beta**2))
        
        ax3.plot(theta_obs, m_dist, 'g', label='M (Gaussian)')
        ax3.axvline(specular, color='orange', linestyle='--', label='Specular')
        ax3.set_title(f"Longitudinal M (θ_i={theta_i_deg:.1f}°)")
        ax3.set_xlabel("θ_o (deg)")
        ax3.set_xlim(-90, 90)
        ax3.legend()
        
        fig.suptitle(f"{title_prefix} λ={wl_nm:.0f}nm | φ_i={phi_i_deg:.1f}° | θ_i={theta_i_deg:.1f}°", 
                    fontsize=14, fontweight='bold')
        fig.subplots_adjust(left=0.05, right=0.95, bottom=0.1, top=0.88, wspace=0.3)
        fig.savefig(filename, dpi=100, bbox_inches='tight')
    except Exception as e:
        print(f"  Warning: Plot failed: {e}")
    finally:
        try:
            if fig is not None:
                plt.close(fig)
        except Exception:
            pass


def _index_of_value(arr: np.ndarray, value: float, atol: float = 1e-6):
    arr = np.asarray(arr, dtype=float)
    hits = np.where(np.isclose(arr, float(value), atol=atol, rtol=0.0))[0]
    return int(hits[0]) if hits.size else None


def _nearest_index(arr: np.ndarray, value: float, max_diff: float = 5.0) -> Optional[int]:
    """Find index of nearest value in array, within max_diff tolerance.
    
    Args:
        arr: Array to search
        value: Target value
        max_diff: Maximum allowed difference (default 5.0 for degrees)
        
    Returns:
        Index of nearest value, or None if no value within tolerance
    """
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return None
    idx = int(np.argmin(np.abs(arr - float(value))))
    if np.abs(arr[idx] - float(value)) <= max_diff:
        return idx
    return None


def maybe_save_scat_debug_plots(paths: 'BemOutputPaths', distribution: 'Distribution', codec: 'FastCodec',
                               far_bcsdf: 'FarFieldBCSDF', title_prefix: str = "",
                               far_field_radius_um: Optional[float] = None):
    """Save a small set of debug scat plots to bem_out/plots/scat/.

    Uses DebugConfig.{WLS_PLOT,PHIS_PLOT,THETAS_PLOT} to choose slices.
    """
    try:
        if not HAS_MATPLOTLIB or not DebugConfig.ENABLE_PLOTS:
            return

        os.makedirs(paths.plots_scat_dir, exist_ok=True)

        wls = np.asarray(far_bcsdf.wavelengths_nm, dtype=float)
        phis = np.asarray(far_bcsdf.phi_i_deg, dtype=float)
        thetas = np.asarray(far_bcsdf.theta_i_deg, dtype=float)
        scat_rad = np.deg2rad(np.asarray(far_bcsdf.phi_o_deg, dtype=float))

        wls_plot = list(getattr(DebugConfig, 'WLS_PLOT', []))
        phis_plot = list(getattr(DebugConfig, 'PHIS_PLOT', []))
        thetas_plot = list(getattr(DebugConfig, 'THETAS_PLOT', []))

        if not wls_plot:
            wls_plot = [float(wls[len(wls)//2])] if len(wls) else []
        if not phis_plot:
            phis_plot = [float(phis[0])] if len(phis) else []
        if not thetas_plot:
            thetas_plot = [float(thetas[0])] if len(thetas) else []

        for wl_nm in wls_plot:
            # Use nearest wavelength within 15nm tolerance
            wl_idx = _nearest_index(wls, wl_nm, max_diff=15.0)
            if wl_idx is None:
                continue
            actual_wl = wls[wl_idx]
            
            for phi_i in phis_plot:
                # Use nearest phi within 3° tolerance (handles 2° vs 5° step mismatch)
                phi_idx = _nearest_index(phis, phi_i, max_diff=3.0)
                if phi_idx is None:
                    continue
                actual_phi = phis[phi_idx]
                
                for theta_i in thetas_plot:
                    # Use nearest theta within 3° tolerance
                    theta_idx = _nearest_index(thetas, theta_i, max_diff=3.0)
                    if theta_idx is None:
                        continue
                    actual_theta = thetas[theta_idx]

                    # Use requested angle in filename for consistency across single/multi
                    fname = os.path.join(
                        paths.plots_scat_dir,
                        f"debug_WL{int(round(wl_nm))}_Phi{int(round(phi_i))}_Theta{int(round(theta_i))}.png"
                    )
                    if os.path.exists(fname):
                        continue

                    I_tm = far_bcsdf.n_wave_p[wl_idx, phi_idx, theta_idx, :]
                    I_te = far_bcsdf.n_wave_s[wl_idx, phi_idx, theta_idx, :]
                    plot_three_panel_debug(
                        distribution=distribution,
                        codec=codec,
                        wl_nm=actual_wl,
                        phi_i_deg=actual_phi,
                        theta_i_deg=actual_theta,
                        scat_rad=scat_rad,
                        I_tm=I_tm,
                        I_te=I_te,
                        filename=fname,
                        title_prefix=title_prefix,
                        far_field_radius=far_field_radius_um,
                    )
    except Exception as e:
        print(f"  Warning: Scat debug plots failed: {e}")


def _to_numpy(arr):
    """Convert CuPy arrays to NumPy if needed."""
    try:
        return arr.get()  # CuPy
    except Exception:
        return np.asarray(arr)


def compute_scattered_field_on_circle(sol_data, k_ext_list, geoms,
                                     radius_um: float, n_phi: int):
    """Compute complex scattered field u_scat on a circular observation contour.

    Uses the same Stratton–Chu integral as fbem.calculate_quantities, but returns
    the complex field instead of intensity-only far-field values.

    Returns:
        theta_out_rad (n_phi,), obs_pts (n_phi,2), obs_normals (n_phi,2), u_scat
        where u_scat is (W, n_phi, P) if multiple incident angles, else (W, n_phi).
    """
    xp = fbem.xp

    u_all, q_all = sol_data
    k_ext_list = xp.asarray(k_ext_list)

    # Align axes (match fbem.calculate_quantities behavior)
    if u_all.ndim > 1 and u_all.shape[0] != k_ext_list.size:
        if u_all.shape[1] == k_ext_list.size:
            u_all = u_all.T
            q_all = q_all.T

    # Observation circle (centered at origin, consistent with fbem.calculate_quantities)
    theta_out = xp.linspace(0, 2 * np.pi, int(n_phi), endpoint=False)
    c = xp.cos(theta_out)
    s = xp.sin(theta_out)
    x_obs = float(radius_um) * c
    y_obs = float(radius_um) * s
    obs_pts = xp.stack([x_obs, y_obs], axis=1)
    obs_normals = xp.stack([c, s], axis=1)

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

    # Distances from obs to source points
    dx = obs_pts[:, 0:1] - pts_src[None, :, 0]
    dy = obs_pts[:, 1:2] - pts_src[None, :, 1]
    dist = xp.sqrt(dx**2 + dy**2)
    rdotn = dx * norm_src[None, :, 0] + dy * norm_src[None, :, 1]

    k_broad = k_ext_list[:, None, None]
    dist_broad = dist[None, :, :]
    arg = k_broad * dist_broad

    H0 = fbem.hankel1_backend(0, arg)
    H1 = fbem.hankel1_backend(1, arg)
    G = (1j / 4.0) * H0
    dGdn = (1j / 4.0) * (-k_broad) * H1 * (rdotn[None, :, :] / (dist_broad + 1e-12))

    if q_all.ndim == 3:
        ds_b = ds_src[None, :, None]
        term1 = xp.matmul(G, q_all * ds_b)
        term2 = xp.matmul(dGdn, u_all * ds_b)
        u_scat = term1 - term2
    else:
        q_b = q_all[:, None, :]
        u_b = u_all[:, None, :]
        ds_b = ds_src[None, None, :]
        term = (G * q_b - dGdn * u_b) * ds_b
        u_scat = xp.sum(term, axis=2)

    return _to_numpy(theta_out), _to_numpy(obs_pts), _to_numpy(obs_normals), _to_numpy(u_scat)


def _max_radius_from_geoms(geoms) -> float:
    pts = np.vstack([np.asarray(g['points']) for g in geoms])
    r = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)
    return float(np.max(r)) if r.size else 0.0


def _single_outputs_complete(paths: 'BemOutputPaths') -> bool:
    return (
        os.path.exists(paths.near_field_path)
        and os.path.exists(paths.rayleigh_path)
        and os.path.exists(paths.far_field_path)
        and os.path.exists(paths.structure_factor_path)
        and os.path.exists(paths.single_interference_path)
    )


def _multi_outputs_complete(paths: 'BemOutputPaths') -> bool:
    return (
        os.path.exists(paths.near_field_path)
        and os.path.exists(paths.rayleigh_path)
        and os.path.exists(paths.far_field_path)
        and os.path.exists(paths.structure_factor_path)
        and os.path.exists(paths.multi_interference_path)
    )


def plot_near_field_visualization(paths: BemOutputPaths, near_field: NearFieldData, wl_idx: int = 0):
    """Generate near-field E/H visualization."""
    if not HAS_MATPLOTLIB:
        return
    
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize
    except ImportError:
        return
    
    E_mag = np.sqrt(near_field.E_scat_real[wl_idx, 0, 0, :]**2 + 
                    near_field.E_scat_imag[wl_idx, 0, 0, :]**2)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    pts = near_field.surface_points
    theta = np.arctan2(pts[:, 1], pts[:, 0])
    
    ax.scatter(theta, E_mag, c=E_mag, cmap='hot', s=10)
    ax.set_xlabel('Angle (rad)')
    ax.set_ylabel('|E| (V/m)')
    ax.set_title(f'Near-field |E| at λ={near_field.wavelengths_nm[wl_idx]:.0f}nm')
    
    filepath = os.path.join(paths.plots_near_field_dir, f'E_field_wl{wl_idx}.png')
    plt.savefig(filepath, dpi=100)
    plt.close(fig)
    print(f"  > Saved near-field plot: {filepath}")


def plot_fresnel_distance_sweep(paths: BemOutputPaths, fresnel: FresnelBCSDF, wl_idx: int = 0):
    """Generate Fresnel region distance sweep plot."""
    if not HAS_MATPLOTLIB:
        return
    
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    for i_r, r in enumerate(fresnel.r_values_um[::max(1, len(fresnel.r_values_um)//4)]):
        r_idx = np.argmin(np.abs(fresnel.r_values_um - r))
        
        I_p = fresnel.intensity_p[wl_idx, 0, 0, r_idx, :]
        phase_p = fresnel.phase_p[wl_idx, 0, 0, r_idx, :]
        
        axes[0, 0].plot(fresnel.phi_o_deg, I_p, label=f'r={r:.1f}μm')
        axes[0, 1].plot(fresnel.phi_o_deg, phase_p, label=f'r={r:.1f}μm')
    
    axes[0, 0].set_xlabel('φ_o (deg)')
    axes[0, 0].set_ylabel('Intensity')
    axes[0, 0].set_title('P-pol Intensity vs Distance')
    axes[0, 0].legend()
    
    axes[0, 1].set_xlabel('φ_o (deg)')
    axes[0, 1].set_ylabel('Phase (rad)')
    axes[0, 1].set_title('P-pol Phase vs Distance')
    axes[0, 1].legend()
    
    # Radial falloff
    I_at_0 = fresnel.intensity_p[wl_idx, 0, 0, :, 0]
    axes[1, 0].loglog(fresnel.r_values_um, I_at_0)
    axes[1, 0].set_xlabel('r (μm)')
    axes[1, 0].set_ylabel('Intensity at φ_o=0')
    axes[1, 0].set_title('Radial Intensity Falloff')
    
    plt.tight_layout()
    filepath = os.path.join(paths.plots_fresnel_dir, f'fresnel_sweep_wl{wl_idx}.png')
    plt.savefig(filepath, dpi=100)
    plt.close(fig)
    print(f"  > Saved Fresnel plot: {filepath}")


def plot_interference_texture_rgb(paths: BemOutputPaths, 
                                  interference_data: dict, 
                                  label: str = ""):
    """Generate RGB interference texture visualization on appropriate geometry.
    
    Linear layouts: rendered on box surfaces
    Circular/hex layouts: rendered on cylindrical surfaces
    """
    if not HAS_MATPLOTLIB:
        return
    
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
    except ImportError:
        return
    
    wavelengths = interference_data['wavelengths_nm']
    theta_i_deg = interference_data['theta_i_deg']
    interference_p = interference_data['interference_p']
    interference_s = interference_data['interference_s']
    
    # Detect layout type
    is_linear = interference_data.get('is_linear', False)
    layout_type = interference_data.get('layout_type', 'circular')
    
    # Get fiber positions if available
    fiber_positions = interference_data.get('fiber_positions_um', None)
    
    for i_th, theta in enumerate(theta_i_deg):
        slice_p = interference_p[:, :, i_th, :]
        slice_s = interference_s[:, :, i_th, :]
        
        # Normalize per-pixel
        p_min = slice_p.min(axis=0, keepdims=True)
        p_max = slice_p.max(axis=0, keepdims=True)
        slice_p_norm = (slice_p - p_min) / (p_max - p_min + 1e-9)
        
        s_min = slice_s.min(axis=0, keepdims=True)
        s_max = slice_s.max(axis=0, keepdims=True)
        slice_s_norm = (slice_s - s_min) / (s_max - s_min + 1e-9)
        
        rgb_p = spectrum_to_rgb_vectorized(wavelengths, slice_p_norm)
        rgb_s = spectrum_to_rgb_vectorized(wavelengths, slice_s_norm)
        
        # Render on appropriate geometry
        if is_linear:
            # BOX GEOMETRY for linear arrays
            fig_p, ax_p = _render_interference_on_box(rgb_p, interference_data, label, theta)
            fig_s, ax_s = _render_interference_on_box(rgb_s, interference_data, label, theta)
            
            fname_p = os.path.join(paths.plots_interference_dir, 
                                   f'interference_{label}_TM_theta{int(theta)}_box.png')
            fname_s = os.path.join(paths.plots_interference_dir, 
                                   f'interference_{label}_TE_theta{int(theta)}_box.png')
            
            fig_p.savefig(fname_p, dpi=150, bbox_inches='tight')
            fig_s.savefig(fname_s, dpi=150, bbox_inches='tight')
            plt.close(fig_p)
            plt.close(fig_s)
        else:
            # CYLINDRICAL GEOMETRY for circular/hex arrays
            fig_p, ax_p = _render_interference_on_cylinder(rgb_p, interference_data, label, theta)
            fig_s, ax_s = _render_interference_on_cylinder(rgb_s, interference_data, label, theta)
            
            fname_p = os.path.join(paths.plots_interference_dir, 
                                   f'interference_{label}_TM_theta{int(theta)}_cylinder.png')
            fname_s = os.path.join(paths.plots_interference_dir, 
                                   f'interference_{label}_TE_theta{int(theta)}_cylinder.png')
            
            fig_p.savefig(fname_p, dpi=150, bbox_inches='tight')
            fig_s.savefig(fname_s, dpi=150, bbox_inches='tight')
            plt.close(fig_p)
            plt.close(fig_s)
    
    geom_label = "box" if is_linear else "cylinder"
    print(f"  > Saved interference RGB maps ({geom_label} geometry) to {paths.plots_interference_dir}")


def _render_interference_on_cylinder(rgb_texture: np.ndarray, 
                                     interference_data: dict,
                                     label: str,
                                     theta_i: float):
    """Render interference texture on cylindrical surface (for circular/hex layouts)."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    
    # Create figure with 3D-like cylindrical projection
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Get fiber positions for scale
    fiber_positions = interference_data.get('fiber_positions_um', None)
    n_fibers = interference_data.get('n_fibers', 1)
    
    # Estimate radius based on fiber positions
    if fiber_positions is not None and len(fiber_positions) > 1:
        center = np.mean(fiber_positions, axis=0)
        radii = np.linalg.norm(fiber_positions - center, axis=1)
        max_radius = np.max(radii)
        # Add margin: 2um or 20% of max radius, whichever is larger
        margin = max(2.0, max_radius * 0.2)
        cylinder_radius = max_radius + margin
    else:
        # Single fiber: add 20% margin to account for wavelet shape variations
        fiber_radius = GeometryConfig.RADIUS_UM
        cylinder_radius = fiber_radius * 1.2
    
    # LEFT: Unwrapped cylindrical texture (azimuthal angle vs phi_i)
    ax1.set_title(f'Unwrapped Cylinder - {label.upper()} (θ={theta_i:.0f}°)', fontsize=10)
    ax1.imshow(rgb_texture, aspect='auto', origin='lower', extent=[0, 360, 0, rgb_texture.shape[0]])
    ax1.set_xlabel('Azimuth φ_o (deg)')
    ax1.set_ylabel('φ_i index')
    ax1.grid(True, alpha=0.3, color='white', linewidth=0.5)
    
    # RIGHT: Top-down view of cylinder with fibers
    ax2.set_title('Cylindrical Cross-Section', fontsize=10)
    ax2.set_aspect('equal')
    
    # Draw cylinder boundary
    circle = patches.Circle((0, 0), cylinder_radius, fill=False, 
                           edgecolor='gray', linewidth=2, linestyle='--', alpha=0.6)
    ax2.add_patch(circle)
    
    # Draw fiber positions if available
    if fiber_positions is not None:
        for pos in fiber_positions:
            fiber_circle = patches.Circle(pos, radius=0.5, 
                                         facecolor='darkblue', edgecolor='white',
                                         linewidth=0.5, alpha=0.7)
            ax2.add_patch(fiber_circle)
    
    # Add center marker
    ax2.plot(0, 0, 'r+', markersize=10, markeredgewidth=2)
    
    # Add scale indicators
    ax2.set_xlim(-cylinder_radius*1.2, cylinder_radius*1.2)
    ax2.set_ylim(-cylinder_radius*1.2, cylinder_radius*1.2)
    ax2.set_xlabel('X (μm)')
    ax2.set_ylabel('Y (μm)')
    ax2.grid(True, alpha=0.3)
    
    # Add annotation
    ax2.text(0.02, 0.98, f'N={n_fibers} fibers\nR={cylinder_radius:.1f}μm',
            transform=ax2.transAxes, fontsize=8, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    return fig, (ax1, ax2)


def _render_interference_on_box(rgb_texture: np.ndarray,
                                interference_data: dict,
                                label: str,
                                theta_i: float):
    """Render interference texture on box surface (for linear array layouts)."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    
    # Create figure with box projection
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Get fiber positions and box bounds
    fiber_positions = interference_data.get('fiber_positions_um', None)
    n_fibers = interference_data.get('n_fibers', 1)
    
    # Get box bounds from metadata
    box_x_min = interference_data.get('box_x_min', -5.0)
    box_x_max = interference_data.get('box_x_max', 5.0)
    box_y_min = interference_data.get('box_y_min', -5.0)
    box_y_max = interference_data.get('box_y_max', 5.0)
    layout_axis = interference_data.get('layout_type', 'linear_x').split('_')[-1]
    
    # LEFT: Flat texture (phi_i vs phi_o, but oriented for linear array)
    ax1.set_title(f'Box Surface Texture - {label.upper()} (θ={theta_i:.0f}°)', fontsize=10)
    ax1.imshow(rgb_texture, aspect='auto', origin='lower', extent=[0, 360, 0, rgb_texture.shape[0]])
    ax1.set_xlabel('Azimuth φ_o (deg)')
    ax1.set_ylabel('φ_i index')
    ax1.grid(True, alpha=0.3, color='white', linewidth=0.5)
    
    # Add note about box projection
    ax1.text(0.02, 0.98, 'Box surface projection\n(planar diffraction pattern)',
            transform=ax1.transAxes, fontsize=7, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.6))
    
    # RIGHT: Top-down view of linear array with box bounds
    ax2.set_title('Linear Array Box Bounds', fontsize=10)
    ax2.set_aspect('equal')
    
    # Draw bounding box
    box_width = box_x_max - box_x_min
    box_height = box_y_max - box_y_min
    box = patches.Rectangle((box_x_min, box_y_min), box_width, box_height,
                            fill=False, edgecolor='red', linewidth=2, 
                            linestyle='-', alpha=0.8)
    ax2.add_patch(box)
    
    # Draw fiber positions if available
    if fiber_positions is not None:
        for i, pos in enumerate(fiber_positions):
            fiber_circle = patches.Circle(pos, radius=0.5,
                                         facecolor='darkgreen', edgecolor='white',
                                         linewidth=0.5, alpha=0.7)
            ax2.add_patch(fiber_circle)
    
    # Add array axis indicator
    if layout_axis == 'x':
        ax2.arrow(box_x_min, box_y_min - 1.5, box_width, 0,
                 head_width=0.5, head_length=1.0, fc='orange', ec='orange', linewidth=2)
        ax2.text((box_x_min + box_x_max)/2, box_y_min - 2.5, 'Array Axis →',
                ha='center', fontsize=9, color='orange', weight='bold')
    else:
        ax2.arrow(box_x_min - 1.5, box_y_min, 0, box_height,
                 head_width=0.5, head_length=1.0, fc='orange', ec='orange', linewidth=2)
        ax2.text(box_x_min - 2.5, (box_y_min + box_y_max)/2, 'Array\nAxis\n↑',
                ha='center', va='center', fontsize=9, color='orange', weight='bold')
    
    # Set limits with padding
    padding = max(box_width, box_height) * 0.3
    ax2.set_xlim(box_x_min - padding, box_x_max + padding)
    ax2.set_ylim(box_y_min - padding, box_y_max + padding)
    ax2.set_xlabel('X (μm)')
    ax2.set_ylabel('Y (μm)')
    ax2.grid(True, alpha=0.3)
    
    # Add annotation
    ax2.text(0.02, 0.98, f'N={n_fibers} fibers\nBox: {box_width:.1f}×{box_height:.1f}μm',
            transform=ax2.transAxes, fontsize=8, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    return fig, (ax1, ax2)


# ==============================================================================
#  SCHEMA AND DATA FRAME FUNCTIONS  
# ==============================================================================
SCHEMA_COLUMNS = [
    "wavelength_nm", "theta_i_deg", "phi_i_deg", "alpha_deg",
    "theta_o_deg", "phi_o_deg", "cx_um", "cg_um", "w_scat",
    "w_abs", "w_ext", "intensity"
]


def append_result_block(container, wls_arr, phi_o_arr, theta_o_arr,
                        intensity_matrix, cx_arr, w_s_arr, w_a_arr, w_e_arr,
                        th_i, phi_i, alpha, cg_val):
    """Append a block of results to the container efficiently."""
    n_w, n_scat = intensity_matrix.shape
    
    wls_flat = np.repeat(wls_arr, n_scat)
    phi_o_flat = np.tile(phi_o_arr, n_w)
    theta_o_flat = np.tile(theta_o_arr, n_w)
    
    th_i_flat = np.full(n_w * n_scat, th_i, dtype=np.float32)
    phi_i_flat = np.full(n_w * n_scat, phi_i, dtype=np.float32)
    alpha_flat = np.full(n_w * n_scat, alpha, dtype=np.float32)
    cg_flat = np.full(n_w * n_scat, cg_val, dtype=np.float32)
    
    cx_flat = np.repeat(cx_arr, n_scat)
    ws_flat = np.repeat(w_s_arr, n_scat)
    wa_flat = np.repeat(w_a_arr, n_scat)
    we_flat = np.repeat(w_e_arr, n_scat)
    int_flat = intensity_matrix.flatten()
    
    container.append({
        "wavelength_nm": wls_flat,
        "theta_i_deg": th_i_flat,
        "phi_i_deg": phi_i_flat,
        "alpha_deg": alpha_flat,
        "theta_o_deg": theta_o_flat,
        "phi_o_deg": phi_o_flat,
        "cx_um": cx_flat,
        "cg_um": cg_flat,
        "w_scat": ws_flat,
        "w_abs": wa_flat,
        "w_ext": we_flat,
        "intensity": int_flat
    })


def compile_dataframe(container):
    """Compile result blocks into a pandas DataFrame."""
    if not container:
        return pd.DataFrame(columns=SCHEMA_COLUMNS)
    
    import gc
    df_dict = {}
    
    for col in SCHEMA_COLUMNS:
        try:
            arr = np.concatenate([block[col] for block in container])
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            df_dict[col] = arr
        except MemoryError:
            print(f"  ERROR: Out of memory while compiling column '{col}'")
            raise
    
    container.clear()
    gc.collect()
    
    return pd.DataFrame(df_dict)


# ==============================================================================
#  SIMULATION MANIFEST
# ==============================================================================
MANIFEST_FILE = "simulation_manifest.json"


def load_manifest(base_dir):
    """Load simulation manifest from JSON file."""
    path = os.path.join(base_dir, MANIFEST_FILE)
    if os.path.exists(path):
        import json
        try:
            with open(path, 'r') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def update_manifest(base_dir, key, status="complete"):
    """Update simulation manifest with new status."""
    manifest = load_manifest(base_dir)
    
    keys = key.split('.')
    current = manifest
    for k in keys[:-1]:
        if k not in current or not isinstance(current[k], dict):
            current[k] = {}
        current = current[k]
    current[keys[-1]] = status
    
    path = os.path.join(base_dir, MANIFEST_FILE)
    import json
    with open(path, 'w') as f:
        json.dump(manifest, f, indent=2)


def is_simulated(base_dir, key):
    """Check if a simulation is already complete."""
    manifest = load_manifest(base_dir)
    keys = key.split('.')
    current = manifest
    for k in keys:
        if k not in current:
            return False
        current = current[k]
    return current == "complete"


# ==============================================================================
#  SESSION MANAGEMENT
# ==============================================================================
def setup_session(session_name_override=None):
    """Creates directory structure and saves config snapshot."""
    if SessionConfig.RESUME and session_name_override is None:
        latest_session = SessionConfig.get_latest_session_dir()
        if latest_session != "results":
            print(f"--- Resuming Session: {latest_session} ---")
            return latest_session

    if session_name_override:
        base_dir = os.path.join(SessionConfig.DATA_ROOT, session_name_override)
    else:
        base_dir = SessionConfig.NEW_SESSION_DIR
    
    os.makedirs(base_dir, exist_ok=True)
    
    print(f"--- Session Initialized ---")
    print(f"  Directory: {base_dir}")
    
    try:
        shutil.copy("config.py", os.path.join(base_dir, "config_snapshot.py"))
    except Exception as e:
        print(f"  Warning: Could not backup config.py ({e})")
    
    return base_dir


# ==============================================================================
#  MAIN SIMULATION FUNCTION (Simplified entry point)
# ==============================================================================
def run_single_fiber_simulation(base_dir: str, distribution: Distribution, 
                                codec: FastCodec, force: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run BEM simulation for a single fiber distribution.
    
    This is a simplified wrapper that handles all the path management
    and multi-zone data generation for a single fiber case.
    """
    paths = BemOutputPaths(base_dir, 'single')
    paths.create_directories()
    
    # Check for checkpoint FIRST - if it exists, there was an interrupted run
    # that should take priority over old "complete" output files
    checkpoint_exists = os.path.exists(paths.checkpoint_path)

    if SessionConfig.RESUME and (not force) and is_simulated(base_dir, 'single'):
        if _single_outputs_complete(paths) and not checkpoint_exists:
            print("\n--- Single-Fiber Simulation: RESUMED (Already Complete) ---")
            # Load existing data
            far_bcsdf = load_far_field_bcsdf(paths)
            if far_bcsdf is not None:
                maybe_save_scat_debug_plots(paths, distribution, codec, far_bcsdf, title_prefix="Single")
                return (far_bcsdf.n_wave_p, far_bcsdf.n_wave_s,
                        far_bcsdf.wavelengths_nm, far_bcsdf.phi_i_deg, far_bcsdf.theta_i_deg)
        elif checkpoint_exists:
            print("\n--- Single-Fiber Simulation: Found checkpoint, resuming interrupted run ---")
        else:
            print("\n--- Single-Fiber Simulation: Manifest says complete, but required outputs are missing; recomputing. ---")
    
    print("\n--- Running Single-Fiber BEM Simulation ---")
    
    # Use single fiber high-resolution wavelengths and angles
    wavelengths = np.asarray(BemConfig.get_wavelengths_for_distribution('single'), dtype=float)
    theta_i_deg, phi_i_deg_full, theta_o_deg, phi_o_deg = BemConfig.get_angles_for_distribution('single')
    theta_i_deg = np.asarray(theta_i_deg, dtype=float)
    phi_i_deg_full = np.asarray(phi_i_deg_full, dtype=float)
    n_scat = int(BemConfig.N_FARFIELD)
    
    # Get symmetry settings and effective phi range
    symmetry = BemConfig.get_symmetry_for_distribution('single')
    phi_i_deg_sim, mirror_mode = BemConfig.get_effective_phi_range('single', phi_i_deg_full)
    
    if mirror_mode != 'none':
        print(f"  > Symmetry optimization: {mirror_mode} mode")
        print(f"  > Simulating {len(phi_i_deg_sim)} φ angles (of {len(phi_i_deg_full)} total)")
    
    # For checkpoint compatibility, use full phi in saved data
    phi_i_deg = phi_i_deg_full  # Full range for output

    do_multizone = bool(getattr(MultizoneConfig, 'ENABLE_MULTIZONE', False)) and HAS_HDF5
    near_n_phi = int(getattr(MultizoneConfig, 'NEAR_FIELD_N_PHI', 360))
    near_E_complex = None
    near_H_complex = None
    near_surface_points = None
    near_surface_normals = None
    near_r_eval_um = None

    # Allocate output grids (full phi range)
    grid_shape = (len(wavelengths), len(phi_i_deg), len(theta_i_deg), n_scat)
    grid_p = np.zeros(grid_shape, dtype=np.float32)
    grid_s = np.zeros(grid_shape, dtype=np.float32)
    cx_p = np.zeros((len(wavelengths), len(phi_i_deg), len(theta_i_deg)), dtype=np.float32)
    cx_s = np.zeros((len(wavelengths), len(phi_i_deg), len(theta_i_deg)), dtype=np.float32)

    # Far-field observation radius (Fraunhofer condition), computed once per distribution
    far_field_radius_um = None
    cg = None
    
    # Try to load checkpoint for resume
    start_theta_idx = 0
    checkpoint = load_checkpoint(paths) if SessionConfig.RESUME else None
    if checkpoint is not None:
        # Validate checkpoint matches current config
        ckpt_wl = checkpoint.get('wavelengths', np.array([]))
        ckpt_theta = checkpoint.get('theta_i_deg', np.array([]))
        ckpt_phi = checkpoint.get('phi_i_deg', np.array([]))
        
        if (len(ckpt_wl) == len(wavelengths) and 
            len(ckpt_theta) == len(theta_i_deg) and 
            len(ckpt_phi) == len(phi_i_deg) and
            np.allclose(ckpt_wl, wavelengths) and
            np.allclose(ckpt_theta, theta_i_deg) and
            np.allclose(ckpt_phi, phi_i_deg)):
            
            start_theta_idx = checkpoint['completed_theta_idx'] + 1
            if start_theta_idx < len(theta_i_deg):
                # Restore partial results
                grid_p = checkpoint['grid_p']
                grid_s = checkpoint['grid_s']
                cx_p = checkpoint['cx_p']
                cx_s = checkpoint['cx_s']
                far_field_radius_um = checkpoint.get('far_field_radius_um')
                cg = checkpoint.get('cg')
                if do_multizone and 'near_E_complex' in checkpoint:
                    near_E_complex = checkpoint['near_E_complex']
                    near_H_complex = checkpoint.get('near_H_complex')
                    near_surface_points = checkpoint.get('near_surface_points')
                    near_surface_normals = checkpoint.get('near_surface_normals')
                    near_r_eval_um = checkpoint.get('near_r_eval_um')
                print(f"  > Resuming from checkpoint: θ index {start_theta_idx}/{len(theta_i_deg)} ({theta_i_deg[start_theta_idx]:.1f}°)")
            else:
                print("  > Checkpoint shows all theta angles complete, finalizing...")
        else:
            print("  > Checkpoint config mismatch, starting fresh")
            start_theta_idx = 0

    # Precompute base wavenumbers k0 (1/um)
    wls_um = wavelengths / 1000.0
    k0 = 2 * np.pi / wls_um

    # Batched incident azimuth angles in the transverse (x-y) plane
    # Use reduced phi range for simulation, expand results later
    ang_rads_sim = np.deg2rad(phi_i_deg_sim)

    # Solve for each longitudinal incident polar angle theta_i (controls in-plane k via cos(theta))
    theta_indices = range(start_theta_idx, len(theta_i_deg))
    theta_iter = theta_indices
    if tqdm is not None:
        theta_iter = tqdm(
            theta_indices,
            desc="  θ angles (single)",
            unit="θ",
            initial=start_theta_idx,
            total=len(theta_i_deg),
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
        )

    for t_idx in theta_iter:
        theta_val = theta_i_deg[t_idx]
        if tqdm is not None:
            try:
                theta_iter.set_postfix_str(f"θ={float(theta_val):.1f}°")
            except Exception:
                pass
        k_plane = k0 * np.cos(np.deg2rad(theta_val))
        k_plane = np.maximum(k_plane, 1e-6)

        # TM (p-pol) - simulate on reduced phi range
        if BemConfig.SEQUENTIAL_WAVELENGTHS:
            sol_tm, geoms = fbem.solve_bem_sequential(
                k_plane, None, None, ang_rads_sim,
                num_nodes=BemConfig.N_NODES, pol='TM',
                distribution=distribution, codec=codec,
                wavelengths_nm=wavelengths, desc=f"TM θ={theta_val:.1f}°"
            )
        else:
            sol_tm, geoms = fbem.solve_bem(
                k_plane, None, None, ang_rads_sim,
                num_nodes=BemConfig.N_NODES, pol='TM',
                distribution=distribution, codec=codec
            )

        if far_field_radius_um is None:
            far_field_radius_um = fbem.calculate_fraunhofer_radius(geoms, wavelengths, n_fibers=len(distribution.fibers))

        if do_multizone:
            if near_r_eval_um is None:
                near_r_eval_um = _max_radius_from_geoms(geoms) * float(getattr(MultizoneConfig, 'NEAR_FIELD_MARGIN', 1.2))
                if not np.isfinite(near_r_eval_um) or near_r_eval_um <= 0:
                    near_r_eval_um = 2.0
            _, obs_pts, obs_normals, u_tm = compute_scattered_field_on_circle(
                sol_tm, k_plane, geoms, radius_um=near_r_eval_um, n_phi=near_n_phi
            )
            if u_tm.ndim == 2:
                u_tm = u_tm[:, :, np.newaxis]
            if near_E_complex is None:
                near_E_complex = np.zeros(
                    (len(wavelengths), len(phi_i_deg), len(theta_i_deg), near_n_phi),
                    dtype=np.complex64
                )
                near_H_complex = np.zeros_like(near_E_complex)
                near_surface_points = obs_pts
                near_surface_normals = obs_normals
            # Expand near-field to full phi (simulated phi is in axis 2 of u_tm transposed)
            u_tm_transposed = np.transpose(u_tm, (0, 2, 1)).astype(np.complex64)
            u_tm_expanded = BemConfig.expand_phi_results(u_tm_transposed, 1, phi_i_deg_sim, phi_i_deg, mirror_mode, scat_axis=2)
            near_E_complex[:, :, t_idx, :] = u_tm_expanded

        theta_out, I_tm, _, _, _, Cx_tm, cg_val = fbem.calculate_quantities(
            sol_tm, k_plane, geoms, len(distribution.fibers),
            N_far=n_scat, far_field_radius=far_field_radius_um
        )
        cg = cg_val

        if I_tm.ndim == 2:
            I_tm = I_tm[:, :, np.newaxis]
            Cx_tm = Cx_tm[:, np.newaxis]

        # I_tm: (W, N_far, P) -> (W, P, N_far) where P is simulated phi count
        I_tm = np.transpose(I_tm, (0, 2, 1))
        Cx_tm_T = Cx_tm  # Already (W, P)
        
        # Expand to full phi range using symmetry (rotate scattering pattern for uniform mode)
        I_tm_expanded = BemConfig.expand_phi_results(I_tm, 1, phi_i_deg_sim, phi_i_deg, mirror_mode, scat_axis=2)
        Cx_tm_expanded = BemConfig.expand_phi_results(Cx_tm_T, 1, phi_i_deg_sim, phi_i_deg, mirror_mode, scat_axis=None)
        
        grid_p[:, :, t_idx, :] = np.nan_to_num(I_tm_expanded, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        cx_p[:, :, t_idx] = np.nan_to_num(Cx_tm_expanded, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        # TE (s-pol) - simulate on reduced phi range
        if BemConfig.SEQUENTIAL_WAVELENGTHS:
            sol_te, _ = fbem.solve_bem_sequential(
                k_plane, None, None, ang_rads_sim,
                num_nodes=BemConfig.N_NODES, pol='TE',
                distribution=distribution, codec=codec,
                wavelengths_nm=wavelengths, desc=f"TE θ={theta_val:.1f}°"
            )
        else:
            sol_te, _ = fbem.solve_bem(
                k_plane, None, None, ang_rads_sim,
                num_nodes=BemConfig.N_NODES, pol='TE',
                distribution=distribution, codec=codec
            )

        _, I_te, _, _, _, Cx_te, _ = fbem.calculate_quantities(
            sol_te, k_plane, geoms, len(distribution.fibers),
            N_far=n_scat, far_field_radius=far_field_radius_um
        )

        if do_multizone and near_H_complex is not None:
            _, _, _, u_te = compute_scattered_field_on_circle(
                sol_te, k_plane, geoms, radius_um=float(near_r_eval_um), n_phi=near_n_phi
            )
            if u_te.ndim == 2:
                u_te = u_te[:, :, np.newaxis]
            u_te_transposed = np.transpose(u_te, (0, 2, 1)).astype(np.complex64)
            u_te_expanded = BemConfig.expand_phi_results(u_te_transposed, 1, phi_i_deg_sim, phi_i_deg, mirror_mode, scat_axis=2)
            near_H_complex[:, :, t_idx, :] = u_te_expanded

        if I_te.ndim == 2:
            I_te = I_te[:, :, np.newaxis]
            Cx_te = Cx_te[:, np.newaxis]

        # I_te: (W, N_far, P) -> (W, P, N_far) where P is simulated phi count
        I_te = np.transpose(I_te, (0, 2, 1))
        Cx_te_T = Cx_te  # Already (W, P)
        
        # Expand to full phi range using symmetry (rotate scattering pattern for uniform mode)
        I_te_expanded = BemConfig.expand_phi_results(I_te, 1, phi_i_deg_sim, phi_i_deg, mirror_mode, scat_axis=2)
        Cx_te_expanded = BemConfig.expand_phi_results(Cx_te_T, 1, phi_i_deg_sim, phi_i_deg, mirror_mode, scat_axis=None)
        
        grid_s[:, :, t_idx, :] = np.nan_to_num(I_te_expanded, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        cx_s[:, :, t_idx] = np.nan_to_num(Cx_te_expanded, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        
        # Save checkpoint periodically for resume capability (reduces I/O overhead)
        checkpoint_interval = getattr(BemConfig, 'CHECKPOINT_INTERVAL', 5)
        is_last_theta = (t_idx == len(theta_i_deg) - 1)
        should_checkpoint = checkpoint_interval > 0 and (is_last_theta or (t_idx + 1) % checkpoint_interval == 0)
        
        if should_checkpoint:
            checkpoint_data = {
                'completed_theta_idx': t_idx,
                'grid_p': grid_p,
                'grid_s': grid_s,
                'cx_p': cx_p,
                'cx_s': cx_s,
                'wavelengths': wavelengths,
                'theta_i_deg': theta_i_deg,
                'phi_i_deg': phi_i_deg,
                'far_field_radius_um': far_field_radius_um if far_field_radius_um else np.nan,
                'cg': cg if cg else np.nan,
            }
            if do_multizone and near_E_complex is not None:
                checkpoint_data['near_E_complex'] = near_E_complex
                checkpoint_data['near_H_complex'] = near_H_complex
                checkpoint_data['near_surface_points'] = near_surface_points
                checkpoint_data['near_surface_normals'] = near_surface_normals
                checkpoint_data['near_r_eval_um'] = near_r_eval_um if near_r_eval_um else np.nan
            save_checkpoint(paths, checkpoint_data)

    if cg is None:
        # Fallback if something went wrong upstream
        cg = float(sum([2.0 * f.get_effective_radius(codec) for f in distribution.fibers])) if distribution.fibers else 2.0
    
    # Create and save far-field BCSDF
    theta_r = np.linspace(-90, 90, 361)
    beta = np.deg2rad(MaterialConfig.BETA_R_DEG)
    longitudinal_m = np.zeros((len(theta_i_deg), len(theta_r)), dtype=np.float32)
    for i_th, th in enumerate(theta_i_deg):
        specular = -th
        longitudinal_m[i_th, :] = np.exp(-((theta_r - specular) ** 2) / (np.rad2deg(beta) ** 2))
    
    far_data = FarFieldBCSDF(
        n_wave_p=grid_p,
        n_wave_s=grid_s,
        cx_p=cx_p,
        cx_s=cx_s,
        cg=cg,
        longitudinal_m=longitudinal_m,
        phi_o_deg=np.rad2deg(theta_out) if 'theta_out' in locals() else np.linspace(0, 360, n_scat, endpoint=False),
        wavelengths_nm=wavelengths,
        theta_i_deg=theta_i_deg,
        phi_i_deg=phi_i_deg
    )
    save_far_field_bcsdf(paths, far_data)

    maybe_save_scat_debug_plots(paths, distribution, codec, far_data, title_prefix="Single", far_field_radius_um=far_field_radius_um)

    if do_multizone and near_E_complex is not None and near_surface_points is not None:
        fiber_params = compute_fiber_statistics(distribution, codec)
        near_data = NearFieldData.from_bem_solution(
            near_E_complex,
            near_H_complex,
            near_surface_points,
            near_surface_normals,
            float(near_r_eval_um),
            wavelengths,
            theta_i_deg,
            phi_i_deg,
        )
        save_near_field_bcsdf(paths, near_data, fiber_params)
        try:
            plot_near_field_visualization(paths, near_data, wl_idx=0)
        except Exception:
            pass
    
    # Compute and save single-fiber interference texture
    single_tex = compute_single_fiber_interference_texture(
        grid_p, grid_s, wavelengths, theta_i_deg, phi_i_deg
    )
    save_interference_textures(paths, single_texture=single_tex)
    plot_interference_texture_rgb(paths, single_tex, label='single')
    
    # Compute and save structure factor (trivial for single fiber)
    positions = np.array([[distribution.fibers[0].x, distribution.fibers[0].y]]) if distribution.fibers else np.zeros((1, 2))
    struct_factor = compute_structure_factor_from_positions(
        positions, wavelengths, theta_i_deg, np.linspace(0, 360, n_scat, endpoint=False)
    )
    save_structure_factor(paths, struct_factor)

    if _single_outputs_complete(paths):
        update_manifest(base_dir, 'single', 'complete')
        delete_checkpoint(paths)  # Clean up checkpoint on successful completion
    else:
        print("  > Warning: Single-fiber outputs incomplete; not marking manifest complete")
    
    print(f"  > Single-fiber simulation complete")
    print(f"  > Output files in: {paths.bem_out_dir}")
    
    return grid_p, grid_s, wavelengths, phi_i_deg, theta_i_deg


def run_multi_fiber_simulation(base_dir: str, bundle_name: str, 
                               distribution: Distribution, codec: FastCodec,
                               grid_p_single: np.ndarray, grid_s_single: np.ndarray,
                               wavelengths: np.ndarray, phi_i_deg: np.ndarray, 
                               theta_i_deg: np.ndarray,
                               single_wavelengths: np.ndarray = None,
                               single_phi_i_deg: np.ndarray = None,
                               single_theta_i_deg: np.ndarray = None,
                               force: bool = False) -> Dict[str, Any]:
    """Run BEM simulation for a multi-fiber bundle.
    
    Uses single-fiber results as reference for interference texture computation.
    
    Args:
        single_wavelengths: Wavelength array from single-fiber sim (for interpolation)
        single_phi_i_deg: Phi angles from single-fiber sim (for interpolation)
        single_theta_i_deg: Theta angles from single-fiber sim (for interpolation)
    """
    paths = BemOutputPaths(base_dir, 'multi', bundle_name)
    paths.create_directories()
    
    manifest_key = f'multi.{bundle_name}'
    
    # Check for checkpoint FIRST - if it exists, there was an interrupted run
    checkpoint_exists = os.path.exists(paths.checkpoint_path)

    if SessionConfig.RESUME and (not force) and is_simulated(base_dir, manifest_key):
        if _multi_outputs_complete(paths) and not checkpoint_exists:
            print(f"\n--- Multi-Fiber {bundle_name}: RESUMED (Already Complete) ---")
            far_bcsdf = load_far_field_bcsdf(paths)
            if far_bcsdf is not None:
                maybe_save_scat_debug_plots(paths, distribution, codec, far_bcsdf, title_prefix=f"Multi {bundle_name}")
            return {'status': 'resumed'}
        elif checkpoint_exists:
            print(f"\n--- Multi-Fiber {bundle_name}: Found checkpoint, resuming interrupted run ---")
        else:
            print(f"\n--- Multi-Fiber {bundle_name}: Manifest says complete, but required outputs are missing; recomputing. ---")
    
    print(f"\n--- Running Multi-Fiber BEM Simulation: {bundle_name} ---")
    print(f"  > {len(distribution.fibers)} fibers")
    
    n_scat = grid_p_single.shape[-1]
    n_fibers = len(distribution.fibers)

    wavelengths = np.asarray(wavelengths, dtype=float)
    phi_i_deg_full = np.asarray(phi_i_deg, dtype=float)
    theta_i_deg = np.asarray(theta_i_deg, dtype=float)
    
    # Get symmetry settings from distribution metadata (per-bundle override)
    dist_metadata = getattr(distribution, 'metadata', None) or {}
    symmetry = BemConfig.get_symmetry_from_metadata('multi', dist_metadata)
    phi_i_deg_sim, mirror_mode = BemConfig.get_effective_phi_range('multi', phi_i_deg_full, dist_metadata)
    
    if mirror_mode != 'none':
        print(f"  > Symmetry optimization: {mirror_mode} mode")
        print(f"  > Simulating {len(phi_i_deg_sim)} φ angles (of {len(phi_i_deg_full)} total)")
    
    # For checkpoint compatibility, use full phi in saved data
    phi_i_deg = phi_i_deg_full  # Full range for output

    grid_shape = (len(wavelengths), len(phi_i_deg), len(theta_i_deg), n_scat)
    grid_p = np.zeros(grid_shape, dtype=np.float32)
    grid_s = np.zeros(grid_shape, dtype=np.float32)
    cx_p = np.zeros((len(wavelengths), len(phi_i_deg), len(theta_i_deg)), dtype=np.float32)
    cx_s = np.zeros((len(wavelengths), len(phi_i_deg), len(theta_i_deg)), dtype=np.float32)

    far_field_radius_um = None
    cg = None

    do_multizone = bool(getattr(MultizoneConfig, 'ENABLE_MULTIZONE', False)) and HAS_HDF5
    near_n_phi = int(getattr(MultizoneConfig, 'NEAR_FIELD_N_PHI', 360))
    near_E_complex = None
    near_H_complex = None
    near_surface_points = None
    near_surface_normals = None
    near_r_eval_um = None
    
    # Try to load checkpoint for resume
    start_theta_idx = 0
    checkpoint = load_checkpoint(paths) if SessionConfig.RESUME else None
    if checkpoint is not None:
        # Validate checkpoint matches current config
        ckpt_wl = checkpoint.get('wavelengths', np.array([]))
        ckpt_theta = checkpoint.get('theta_i_deg', np.array([]))
        ckpt_phi = checkpoint.get('phi_i_deg', np.array([]))
        
        if (len(ckpt_wl) == len(wavelengths) and 
            len(ckpt_theta) == len(theta_i_deg) and 
            len(ckpt_phi) == len(phi_i_deg) and
            np.allclose(ckpt_wl, wavelengths) and
            np.allclose(ckpt_theta, theta_i_deg) and
            np.allclose(ckpt_phi, phi_i_deg)):
            
            start_theta_idx = checkpoint['completed_theta_idx'] + 1
            if start_theta_idx < len(theta_i_deg):
                # Restore partial results
                grid_p = checkpoint['grid_p']
                grid_s = checkpoint['grid_s']
                cx_p = checkpoint['cx_p']
                cx_s = checkpoint['cx_s']
                far_field_radius_um = checkpoint.get('far_field_radius_um')
                cg = checkpoint.get('cg')
                if do_multizone and 'near_E_complex' in checkpoint:
                    near_E_complex = checkpoint['near_E_complex']
                    near_H_complex = checkpoint.get('near_H_complex')
                    near_surface_points = checkpoint.get('near_surface_points')
                    near_surface_normals = checkpoint.get('near_surface_normals')
                    near_r_eval_um = checkpoint.get('near_r_eval_um')
                print(f"  > Resuming from checkpoint: θ index {start_theta_idx}/{len(theta_i_deg)} ({theta_i_deg[start_theta_idx]:.1f}°)")
            else:
                print("  > Checkpoint shows all theta angles complete, finalizing...")
        else:
            print("  > Checkpoint config mismatch, starting fresh")
            start_theta_idx = 0

    wls_um = wavelengths / 1000.0
    k0 = 2 * np.pi / wls_um
    ang_rads_sim = np.deg2rad(phi_i_deg_sim)  # Use reduced phi range for simulation

    theta_indices = range(start_theta_idx, len(theta_i_deg))
    theta_iter = theta_indices
    if tqdm is not None:
        theta_iter = tqdm(
            theta_indices,
            desc=f"  θ angles (multi {bundle_name})",
            unit="θ",
            initial=start_theta_idx,
            total=len(theta_i_deg),
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
        )

    for t_idx in theta_iter:
        theta_val = theta_i_deg[t_idx]
        if tqdm is not None:
            try:
                theta_iter.set_postfix_str(f"θ={float(theta_val):.1f}°")
            except Exception:
                pass
        k_plane = k0 * np.cos(np.deg2rad(theta_val))
        k_plane = np.maximum(k_plane, 1e-6)

        # TM (p-pol) - use reduced phi range for symmetry
        if BemConfig.SEQUENTIAL_WAVELENGTHS:
            sol_tm, geoms = fbem.solve_bem_sequential(
                k_plane, None, None, ang_rads_sim,
                num_nodes=BemConfig.N_NODES, pol='TM',
                distribution=distribution, codec=codec,
                wavelengths_nm=wavelengths, desc=f"TM θ={theta_val:.1f}°"
            )
        else:
            sol_tm, geoms = fbem.solve_bem(
                k_plane, None, None, ang_rads_sim,
                num_nodes=BemConfig.N_NODES, pol='TM',
                distribution=distribution, codec=codec
            )

        if far_field_radius_um is None:
            far_field_radius_um = fbem.calculate_fraunhofer_radius(geoms, wavelengths, n_fibers=n_fibers)

        if do_multizone:
            if near_r_eval_um is None:
                near_r_eval_um = _max_radius_from_geoms(geoms) * float(getattr(MultizoneConfig, 'NEAR_FIELD_MARGIN', 1.2))
                if not np.isfinite(near_r_eval_um) or near_r_eval_um <= 0:
                    near_r_eval_um = 2.0
            _, obs_pts, obs_normals, u_tm = compute_scattered_field_on_circle(
                sol_tm, k_plane, geoms, radius_um=near_r_eval_um, n_phi=near_n_phi
            )
            if u_tm.ndim == 2:
                u_tm = u_tm[:, :, np.newaxis]
            # Expand near-field if symmetry was used
            u_tm_transposed = np.transpose(u_tm, (0, 2, 1))
            if mirror_mode != 'none':
                u_tm_transposed = BemConfig.expand_phi_results(u_tm_transposed, phi_axis=1, simulated_phi=phi_i_deg_sim, full_phi=phi_i_deg_full, mirror_mode=mirror_mode, scat_axis=2)
            if near_E_complex is None:
                near_E_complex = np.zeros(
                    (len(wavelengths), len(phi_i_deg), len(theta_i_deg), near_n_phi),
                    dtype=np.complex64
                )
                near_H_complex = np.zeros_like(near_E_complex)
                near_surface_points = obs_pts
                near_surface_normals = obs_normals
            near_E_complex[:, :, t_idx, :] = u_tm_transposed.astype(np.complex64)

        theta_out, I_tm, _, _, _, Cx_tm, cg_val = fbem.calculate_quantities(
            sol_tm, k_plane, geoms, n_fibers,
            N_far=n_scat, far_field_radius=far_field_radius_um
        )
        cg = cg_val

        if I_tm.ndim == 2:
            I_tm = I_tm[:, :, np.newaxis]
            Cx_tm = Cx_tm[:, np.newaxis]

        I_tm = np.transpose(I_tm, (0, 2, 1))
        
        # Expand phi results if symmetry was used (rotate scattering pattern for uniform mode)
        # I_tm shape: (W, P_sim, N_far) -> expand P_sim to P_full
        # Cx_tm shape: (W, P_sim) after transpose
        if mirror_mode != 'none':
            I_tm = BemConfig.expand_phi_results(I_tm, phi_axis=1, simulated_phi=phi_i_deg_sim, full_phi=phi_i_deg_full, mirror_mode=mirror_mode, scat_axis=2)
            Cx_tm = BemConfig.expand_phi_results(Cx_tm, phi_axis=1, simulated_phi=phi_i_deg_sim, full_phi=phi_i_deg_full, mirror_mode=mirror_mode, scat_axis=None)
        
        grid_p[:, :, t_idx, :] = np.nan_to_num(I_tm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        cx_p[:, :, t_idx] = np.nan_to_num(Cx_tm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        # TE (s-pol) - use reduced phi range for symmetry
        if BemConfig.SEQUENTIAL_WAVELENGTHS:
            sol_te, _ = fbem.solve_bem_sequential(
                k_plane, None, None, ang_rads_sim,
                num_nodes=BemConfig.N_NODES, pol='TE',
                distribution=distribution, codec=codec,
                wavelengths_nm=wavelengths, desc=f"TE θ={theta_val:.1f}°"
            )
        else:
            sol_te, _ = fbem.solve_bem(
                k_plane, None, None, ang_rads_sim,
                num_nodes=BemConfig.N_NODES, pol='TE',
                distribution=distribution, codec=codec
            )

        _, I_te, _, _, _, Cx_te, _ = fbem.calculate_quantities(
            sol_te, k_plane, geoms, n_fibers,
            N_far=n_scat, far_field_radius=far_field_radius_um
        )

        if do_multizone and near_H_complex is not None:
            _, _, _, u_te = compute_scattered_field_on_circle(
                sol_te, k_plane, geoms, radius_um=float(near_r_eval_um), n_phi=near_n_phi
            )
            if u_te.ndim == 2:
                u_te = u_te[:, :, np.newaxis]
            # Expand near-field if symmetry was used
            u_te_transposed = np.transpose(u_te, (0, 2, 1))
            if mirror_mode != 'none':
                u_te_transposed = BemConfig.expand_phi_results(u_te_transposed, phi_axis=1, simulated_phi=phi_i_deg_sim, full_phi=phi_i_deg_full, mirror_mode=mirror_mode, scat_axis=2)
            near_H_complex[:, :, t_idx, :] = u_te_transposed.astype(np.complex64)

        if I_te.ndim == 2:
            I_te = I_te[:, :, np.newaxis]
            Cx_te = Cx_te[:, np.newaxis]

        I_te = np.transpose(I_te, (0, 2, 1))
        
        # Expand phi results if symmetry was used (rotate scattering pattern for uniform mode)
        # I_te shape: (W, P_sim, N_far) -> expand P_sim to P_full
        # Cx_te shape: (W, P_sim) after transpose
        if mirror_mode != 'none':
            I_te = BemConfig.expand_phi_results(I_te, phi_axis=1, simulated_phi=phi_i_deg_sim, full_phi=phi_i_deg_full, mirror_mode=mirror_mode, scat_axis=2)
            Cx_te = BemConfig.expand_phi_results(Cx_te, phi_axis=1, simulated_phi=phi_i_deg_sim, full_phi=phi_i_deg_full, mirror_mode=mirror_mode, scat_axis=None)
        
        grid_s[:, :, t_idx, :] = np.nan_to_num(I_te, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        cx_s[:, :, t_idx] = np.nan_to_num(Cx_te, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        
        # Save checkpoint periodically for resume capability (reduces I/O overhead)
        checkpoint_interval = getattr(BemConfig, 'CHECKPOINT_INTERVAL', 5)
        is_last_theta = (t_idx == len(theta_i_deg) - 1)
        should_checkpoint = checkpoint_interval > 0 and (is_last_theta or (t_idx + 1) % checkpoint_interval == 0)
        
        if should_checkpoint:
            checkpoint_data = {
                'completed_theta_idx': t_idx,
                'grid_p': grid_p,
                'grid_s': grid_s,
                'cx_p': cx_p,
                'cx_s': cx_s,
                'wavelengths': wavelengths,
                'theta_i_deg': theta_i_deg,
                'phi_i_deg': phi_i_deg,
                'far_field_radius_um': far_field_radius_um if far_field_radius_um else np.nan,
                'cg': cg if cg else np.nan,
            }
            if do_multizone and near_E_complex is not None:
                checkpoint_data['near_E_complex'] = near_E_complex
                checkpoint_data['near_H_complex'] = near_H_complex
                checkpoint_data['near_surface_points'] = near_surface_points
                checkpoint_data['near_surface_normals'] = near_surface_normals
                checkpoint_data['near_r_eval_um'] = near_r_eval_um if near_r_eval_um else np.nan
            save_checkpoint(paths, checkpoint_data)
    
    # Compute fiber statistics
    stats = compute_fiber_statistics(distribution, codec)
    
    # Save far-field BCSDF
    if cg is None:
        fiber_radius = stats.get('mean_radius_um', 1.0)
        cg = 2 * fiber_radius
    
    theta_r = np.linspace(-90, 90, 361)
    beta = np.deg2rad(MaterialConfig.BETA_R_DEG)
    longitudinal_m = np.zeros((len(theta_i_deg), len(theta_r)), dtype=np.float32)
    for i_th, th in enumerate(theta_i_deg):
        specular = -th
        longitudinal_m[i_th, :] = np.exp(-((theta_r - specular) ** 2) / (np.rad2deg(beta) ** 2))
    
    far_data = FarFieldBCSDF(
        n_wave_p=grid_p,
        n_wave_s=grid_s,
        cx_p=cx_p,
        cx_s=cx_s,
        cg=cg,
        longitudinal_m=longitudinal_m,
        phi_o_deg=np.rad2deg(theta_out) if 'theta_out' in locals() else np.linspace(0, 360, n_scat, endpoint=False),
        wavelengths_nm=wavelengths,
        theta_i_deg=theta_i_deg,
        phi_i_deg=phi_i_deg
    )
    save_far_field_bcsdf(paths, far_data)

    maybe_save_scat_debug_plots(paths, distribution, codec, far_data, title_prefix=f"Multi {bundle_name}", far_field_radius_um=far_field_radius_um)

    if do_multizone and near_E_complex is not None and near_surface_points is not None:
        fiber_params = compute_fiber_statistics(distribution, codec)
        near_data = NearFieldData.from_bem_solution(
            near_E_complex,
            near_H_complex,
            near_surface_points,
            near_surface_normals,
            float(near_r_eval_um),
            wavelengths,
            theta_i_deg,
            phi_i_deg,
        )
        save_near_field_bcsdf(paths, near_data, fiber_params)
        try:
            plot_near_field_visualization(paths, near_data, wl_idx=0)
        except Exception:
            pass
    
    # Compute and save multi-fiber interference texture
    positions = np.array([[f.x, f.y] for f in distribution.fibers])
    multi_tex = compute_multi_fiber_interference_texture(
        grid_p_single, grid_s_single, grid_p, grid_s, 
        n_fibers, wavelengths, theta_i_deg, phi_i_deg, positions,
        single_wavelengths_nm=single_wavelengths,
        single_theta_i_deg=single_theta_i_deg,
        single_phi_i_deg=single_phi_i_deg
    )
    
    if multi_tex:
        layout_config = LinearLayoutConfig.from_distribution(distribution)
        save_interference_textures(paths, multi_texture=multi_tex, layout_config=layout_config)
        plot_interference_texture_rgb(paths, multi_tex, label=bundle_name)
    
    # Compute and save structure factor
    struct_factor = compute_structure_factor_from_positions(
        positions, wavelengths, theta_i_deg, np.linspace(0, 360, n_scat, endpoint=False)
    )
    layout_config = LinearLayoutConfig.from_distribution(distribution)
    save_structure_factor(paths, struct_factor, layout_config)

    if _multi_outputs_complete(paths):
        update_manifest(base_dir, manifest_key, 'complete')
        delete_checkpoint(paths)  # Clean up checkpoint on successful completion
    else:
        print(f"  > Warning: Multi-fiber outputs incomplete for {bundle_name}; not marking manifest complete")
    
    print(f"  > Multi-fiber simulation complete: {bundle_name}")
    print(f"  > Output files in: {paths.bem_out_dir}")
    
    return {'status': 'complete', 'stats': stats}


def run_simulation_suite(export_dir: str = None, 
                         skip_single: bool = False, skip_multi: bool = False,
                         simulate_plies: bool = False, simulate_yarn: bool = False,
                         bundle_filter: set = None, force: bool = False):
    """Main entry point for BCSDF generation.
    
    Orchestrates the complete simulation workflow including:
    - Single fiber (reference baseline)
    - Multi-fiber bundles (coherent interference)
    - Ply distributions (twisted bundles)
    - Full yarn (complete structure)
    
    All outputs are organized in the proper bem_out/ subdirectory structure.
    """
    
    # Determine session name from export directory
    session_name = None
    if export_dir:
        clean_path = os.path.normpath(export_dir).rstrip(os.path.sep)
        session_name = os.path.basename(clean_path)
    
    base_dir = setup_session(session_name_override=session_name)
    
    print(f"Simulation output directory: {base_dir}")
    print(f"Output structure per simulation:")
    print(f"  bem_out/")
    print(f"  ├── {BemOutputPaths.FILENAME_NEAR_FIELD}")
    print(f"  ├── {BemOutputPaths.FILENAME_RAYLEIGH}")
    print(f"  ├── {BemOutputPaths.FILENAME_FRESNEL}")
    print(f"  ├── {BemOutputPaths.FILENAME_FAR_FIELD}")
    print(f"  ├── {BemOutputPaths.FILENAME_STRUCTURE_FACTOR}")
    print(f"  ├── {BemOutputPaths.FILENAME_MODAL_COEFFICIENTS}")
    print(f"  ├── {BemOutputPaths.FILENAME_SINGLE_INTERFERENCE}")
    print(f"  ├── {BemOutputPaths.FILENAME_MULTI_INTERFERENCE}")
    print(f"  ├── {BemOutputPaths.FILENAME_LEGACY_FRAUNHOFER}")
    print(f"  ├── {BemOutputPaths.FILENAME_LEGACY_LUT}")
    print(f"  └── plots/")
    print(f"      ├── {BemOutputPaths.PLOTS_SCAT}/")
    print(f"      ├── {BemOutputPaths.PLOTS_INTERFERENCE_TEX}/")
    print(f"      ├── {BemOutputPaths.PLOTS_NEAR_FIELD}/")
    print(f"      └── {BemOutputPaths.PLOTS_FRESNEL}/")
    
    # Load distributions
    dist_single = None
    dist_multi = {}
    dist_plies = []
    dist_yarn = None
    
    if export_dir is not None:
        from pathlib import Path
        from config_loader import (load_sim_config, apply_sim_config, SIM_CONFIG_FILENAME,
                                   load_all_distributions, print_config_summary)
        
        export_path = Path(export_dir)
        config_path = export_path / SIM_CONFIG_FILENAME
        
        if config_path.exists():
            config = load_sim_config(str(config_path))
            apply_sim_config(config)
            print_config_summary(config)
        
        print(f"\n--- Loading Distributions from {export_dir} ---")
        all_dists = load_all_distributions(export_dir)
        
        dist_single = all_dists['single']
        dist_multi = all_dists['multi']
        dist_plies = all_dists['plies']
        dist_yarn = all_dists['yarn']
        
        if dist_single is None:
            raise FileNotFoundError(f"No distribution_single.json found in {export_dir}")
        
        codec = FastCodec(n_coeffs=dist_single.n_coeffs)
        
        print(f"\n--- Distribution Summary ---")
        print(f"  Single: {len(dist_single.fibers)} fibers")
        if dist_multi:
            print(f"  Multi-fiber bundles: {len(dist_multi)}")
            for name, bundle in sorted(dist_multi.items()):
                print(f"    {name}: {len(bundle.fibers)} fibers")
        if dist_plies:
            print(f"  Plies: {len(dist_plies)} plies")
        if dist_yarn:
            print(f"  Yarn: {len(dist_yarn.fibers)} fibers")
    else:
        print("\n--- Creating Fiber Distributions from Config ---")
        codec, dist_single = GeometryFactory.from_config()[:2]
    
    # Track results
    completed_count = 0
    resumed_count = 0
    
    # Single fiber simulation
    grid_p_s, grid_s_s, wls_s, phis_s, thetas_s = None, None, None, None, None
    if not skip_single and dist_single is not None:
        single_paths = BemOutputPaths(base_dir, 'single')
        single_was_complete = SessionConfig.RESUME and (not force) and is_simulated(base_dir, 'single') and _single_outputs_complete(single_paths)
        grid_p_s, grid_s_s, wls_s, phis_s, thetas_s = run_single_fiber_simulation(
            base_dir, dist_single, codec, force
        )
        if single_was_complete:
            resumed_count += 1
        else:
            completed_count += 1
    
    # Get multi-fiber angles and wavelengths from config (may differ from single fiber)
    multi_theta_i, multi_phi_i, multi_theta_o, multi_phi_o = BemConfig.get_angles_for_distribution('multi')
    multi_wls = np.asarray(BemConfig.get_wavelengths_for_distribution('multi'), dtype=float)
    
    # Multi-fiber simulations
    if not skip_multi and dist_multi and grid_p_s is not None:
        for bundle_name, bundle_dist in sorted(dist_multi.items()):
            if bundle_filter and bundle_name not in bundle_filter:
                print(f"  Skipping {bundle_name} (not in filter)")
                continue
            
            result = run_multi_fiber_simulation(
                base_dir, bundle_name, bundle_dist, codec,
                grid_p_s, grid_s_s, multi_wls, multi_phi_i, multi_theta_i,
                single_wavelengths=wls_s, single_phi_i_deg=phis_s, single_theta_i_deg=thetas_s,
                force=force
            )
            
            if result['status'] == 'complete':
                completed_count += 1
            else:
                resumed_count += 1
    
    # Ply simulations
    if simulate_plies and dist_plies and grid_p_s is not None:
        for i, ply_dist in enumerate(dist_plies):
            ply_name = f'ply{i}'
            
            paths = BemOutputPaths(base_dir, 'ply', ply_name)
            paths.create_directories()
            
            result = run_multi_fiber_simulation(
                base_dir, f'ply/{ply_name}', ply_dist, codec,
                grid_p_s, grid_s_s, multi_wls, multi_phi_i, multi_theta_i,
                single_wavelengths=wls_s, single_phi_i_deg=phis_s, single_theta_i_deg=thetas_s,
                force=force
            )
            
            if result['status'] == 'complete':
                completed_count += 1
            else:
                resumed_count += 1
    
    # Yarn simulation
    if simulate_yarn and dist_yarn and grid_p_s is not None:
        paths = BemOutputPaths(base_dir, 'yarn')
        paths.create_directories()
        
        result = run_multi_fiber_simulation(
            base_dir, 'yarn', dist_yarn, codec,
            grid_p_s, grid_s_s, multi_wls, multi_phi_i, multi_theta_i,
            single_wavelengths=wls_s, single_phi_i_deg=phis_s, single_theta_i_deg=thetas_s,
            force=force
        )
        
        if result['status'] == 'complete':
            completed_count += 1
        else:
            resumed_count += 1
    
    # Summary
    print(f"\n{'='*60}")
    print(f"SIMULATION SUITE COMPLETE")
    print(f"  Fresh simulations: {completed_count}")
    print(f"  Resumed (skipped): {resumed_count}")
    print(f"  Output directory: {base_dir}")
    print(f"{'='*60}")
    
    return base_dir


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="BCSDF Generator - Fiber Scattering Lookup Table Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single fiber only
  python BCSDF_BEM.py --export-dir $DIST --dist single
  
  # Single + multi bundles (default)
  python BCSDF_BEM.py --export-dir $DIST
  
  # Full simulation
  python BCSDF_BEM.py --export-dir $DIST --full
  
  # Memory-efficient mode for large fiber counts
  python BCSDF_BEM.py --export-dir $DIST --dist yarn --sequential
"""
    )
    parser.add_argument("--export-dir", "-e", type=str, default=None,
                        help="Path to exported directory containing sim_config.json")
    parser.add_argument("--config", "-c", type=str, default=None,
                        help="Path to sim_config.json (alternative to --export-dir)")
    parser.add_argument("--dist", "--distributions", nargs='+', type=str, default=None,
                        help="Distributions to simulate: single, multi, plies, yarn, all")
    parser.add_argument("--single-only", "-s", action="store_true",
                        help="Shorthand for --dist single")
    parser.add_argument("--full", "-f", action="store_true",
                        help="Shorthand for --dist all")
    parser.add_argument("--sequential", "--seq", action="store_true",
                        help="Process wavelengths sequentially (slower, less memory)")
    parser.add_argument("--bundle", "-b", nargs='+', type=str, default=None,
                        help="Specific multi-fiber bundle(s) to simulate")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing results")
    parser.add_argument("--resume", action="store_true",
                        help="Resume mode: skip sims marked complete in manifest")
    return parser.parse_args()


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    args = parse_arguments()

    if args.resume:
        SessionConfig.RESUME = True
    
    export_dir = args.export_dir
    if args.config and not export_dir:
        export_dir = os.path.dirname(args.config)
    
    if not export_dir:
        DEFAULT_PATH = r"C:\Users\Joel\Dropbox\Code\Wave Based Multi Scale Materials\sim_io\shape_distributions\yarn_distribution"
        if os.path.exists(DEFAULT_PATH):
            print(f"No export directory specified. Using default: {DEFAULT_PATH}")
            export_dir = DEFAULT_PATH
    
    # Determine distributions
    if args.single_only:
        distributions = {'single'}
    elif args.full:
        distributions = {'single', 'multi', 'plies', 'yarn'}
    elif args.dist:
        distributions = set(args.dist)
        if 'all' in distributions:
            distributions = {'single', 'multi', 'plies', 'yarn'}
    else:
        distributions = {'single', 'multi'}
    
    skip_single = 'single' not in distributions
    skip_multi = 'multi' not in distributions
    simulate_plies = 'plies' in distributions
    simulate_yarn = 'yarn' in distributions
    
    print(f"Simulating distributions: {', '.join(sorted(distributions))}")
    
    if args.sequential:
        BemConfig.SEQUENTIAL_WAVELENGTHS = True
        print("Memory mode: SEQUENTIAL")
    else:
        print("Memory mode: BATCHED")
    
    bundle_filter = set(args.bundle) if args.bundle else None
    
    run_simulation_suite(
        export_dir=export_dir,
        skip_single=skip_single,
        skip_multi=skip_multi,
        simulate_plies=simulate_plies,
        simulate_yarn=simulate_yarn,
        bundle_filter=bundle_filter,
        force=args.force
    )