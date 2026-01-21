"""
Multi-Scale BCSDF Material System

Implements the hierarchical wave-optical rendering methodology from the documentation:

1. Single Fiber (BEM): Full wave optics solution
   - Data: single/fiber_bsdf.npz (N(φ,λ,θ) azimuthal scattering)
   
2. Multi-Fiber Bundle (BEM + Structure Factor): Coherent interference
   - Data: multi/<bundle>/fiber_bsdf.npz + interference_texture_<bundle>.npz
   - S(q) structure factor modulates single-fiber scattering
   
3. Ply Level (MC Ray Tracing): Geometric optics with precomputed wave corrections
   - Data: MC/results/.../ply/<ply>/multi/*.csv
   
4. Yarn Level (MC Ray Tracing): Full yarn scattering
   - Data: MC/results/.../yarn/multi/*.csv

The methodology preserves wave effects in far-field rendering by encoding them as:
- Structure Factor S(q): Angular modulation from multi-fiber interference
- Interference Textures: Pre-computed RGB images of interference patterns
- Spectral N(λ): Wavelength-dependent azimuthal scattering from BEM

Reference: wave_optics_textile_rendering.tex, Section 4 (Multi-Scale Formulation)
"""

import os
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum

# ==============================================================================
#  SCALE LEVELS
# ==============================================================================
class ScaleLevel(Enum):
    """Hierarchical scale levels for multi-scale rendering"""
    SINGLE_FIBER = "single"      # Single fiber BEM (wave optics)
    MULTI_BUNDLE = "multi"       # Multi-fiber bundle (BEM + structure factor)
    PLY = "ply"                  # Ply level (MC ray tracing)
    YARN = "yarn"                # Yarn level (MC ray tracing)


# ==============================================================================
#  DATA LOADERS
# ==============================================================================
@dataclass
class SingleFiberData:
    """BEM-computed single fiber scattering data"""
    wavelengths_nm: np.ndarray
    theta_i_deg: np.ndarray
    phi_i_deg: np.ndarray
    phi_o_deg: np.ndarray
    n_wave_p: np.ndarray        # TM polarization azimuthal scattering (wl, phi_i, theta_i, phi_o)
    n_wave_s: np.ndarray        # TE polarization azimuthal scattering
    cx_p: np.ndarray            # TM extinction cross-section
    cx_s: np.ndarray            # TE extinction cross-section
    cg: float                   # Geometric cross-section
    longitudinal_m: np.ndarray  # Longitudinal scattering M(theta_i, theta_o)
    shape: str
    
    @classmethod
    def load(cls, npz_path: str) -> 'SingleFiberData':
        """Load from fiber_bsdf.npz file"""
        data = np.load(npz_path)
        return cls(
            wavelengths_nm=data['wavelengths_nm'],
            theta_i_deg=data['theta_i_deg'],
            phi_i_deg=data['phi_i_deg'],
            phi_o_deg=data.get('phi_o_deg', np.linspace(0, 360, 360, endpoint=False)),
            n_wave_p=data['n_wave_p'],
            n_wave_s=data['n_wave_s'],
            cx_p=data['cx_p'],
            cx_s=data['cx_s'],
            cg=float(data['cg']) if 'cg' in data else 2.0,
            longitudinal_m=data['longitudinal_m'],
            shape=str(data.get('shape', 'circular'))
        )


@dataclass
class InterferenceTexture:
    """Multi-fiber interference texture data"""
    s_factor_p: np.ndarray      # TM structure factor (wl, phi_i, theta_i, phi_o)
    s_factor_s: np.ndarray      # TE structure factor
    wavelengths_nm: np.ndarray
    theta_i_deg: np.ndarray
    phi_i_deg: np.ndarray
    phi_scat_rad: np.ndarray
    num_fibers: int
    label: str
    
    @classmethod
    def load(cls, npz_path: str) -> 'InterferenceTexture':
        """Load from interference_texture_<bundle>.npz file"""
        data = np.load(npz_path)
        return cls(
            s_factor_p=data['s_factor_p'],
            s_factor_s=data['s_factor_s'],
            wavelengths_nm=data['wavelengths_nm'],
            theta_i_deg=data['theta_i_deg'],
            phi_i_deg=data['phi_i_deg'],
            phi_scat_rad=data['phi_scat_rad'],
            num_fibers=int(data['num_fibers']),
            label=str(data['label'])
        )


@dataclass
class StructureFactor:
    """Structure factor from fiber positions"""
    structure_factor: np.ndarray  # S(q) array (wl, theta_i, phi_scat)
    wavelengths_nm: np.ndarray
    theta_i_deg: np.ndarray
    phi_scat_deg: np.ndarray
    fiber_positions_um: np.ndarray
    n_fibers: int
    effective_pitch_um: float
    packing_density: float
    
    @classmethod
    def load(cls, npz_path: str) -> 'StructureFactor':
        """Load from structure_factor_<bundle>.npz file"""
        data = np.load(npz_path)
        return cls(
            structure_factor=data['structure_factor'],
            wavelengths_nm=data['wavelengths_nm'],
            theta_i_deg=data['theta_i_deg'],
            phi_scat_deg=data['phi_scat_deg'],
            fiber_positions_um=data['fiber_positions_um'],
            n_fibers=int(data['n_fibers']),
            effective_pitch_um=float(data['effective_pitch_um']),
            packing_density=float(data['packing_density'])
        )


@dataclass
class MultiFiberBundle:
    """Complete multi-fiber bundle data"""
    label: str
    single_fiber: SingleFiberData
    interference: Optional[InterferenceTexture] = None
    structure_factor: Optional[StructureFactor] = None
    fiber_positions_um: Optional[np.ndarray] = None
    n_fibers: int = 1


@dataclass  
class MCScatteringData:
    """Monte Carlo ray tracing scattering data"""
    wavelengths_nm: np.ndarray
    theta_i_deg: np.ndarray
    phi_i_deg: np.ndarray
    alpha_deg: np.ndarray        # Polarization angle
    theta_o_deg: np.ndarray
    phi_o_deg: np.ndarray
    intensity: np.ndarray       # Full BCSDF table
    cx_um: np.ndarray           # Scattering cross-section
    cg_um: np.ndarray           # Geometric cross-section
    n_rays: int = 0             # Number of rays used in simulation
    
    @classmethod
    def load_csv(cls, csv_path: str) -> 'MCScatteringData':
        """Load from MC simulation CSV file"""
        import pandas as pd
        df = pd.read_csv(csv_path)
        
        # Extract unique grid values
        wavelengths = np.sort(df['wavelength_nm'].unique())
        theta_i = np.sort(df['theta_i_deg'].unique())
        phi_i = np.sort(df['phi_i_deg'].unique())
        alpha = np.sort(df['alpha_deg'].unique()) if 'alpha_deg' in df.columns else np.array([0.0])
        theta_o = np.sort(df['theta_o_deg'].unique())
        phi_o = np.sort(df['phi_o_deg'].unique())
        
        # Grid sizes
        n_wl = len(wavelengths)
        n_ti = len(theta_i)
        n_pi = len(phi_i)
        n_al = len(alpha)
        n_to = len(theta_o)
        n_po = len(phi_o)
        
        expected_rows = n_wl * n_ti * n_pi * n_al * n_to * n_po
        
        # Sort dataframe by all grid dimensions
        sort_cols = ['wavelength_nm', 'theta_i_deg', 'phi_i_deg']
        if 'alpha_deg' in df.columns:
            sort_cols.append('alpha_deg')
        sort_cols.extend(['theta_o_deg', 'phi_o_deg'])
        
        df_sorted = df.sort_values(sort_cols)
        
        # Reshape intensity to ND grid
        try:
            if n_al > 1:
                intensity = df_sorted['intensity'].values.reshape(n_wl, n_ti, n_pi, n_al, n_to, n_po)
            else:
                intensity = df_sorted['intensity'].values.reshape(n_wl, n_ti, n_pi, n_to, n_po)
        except ValueError as e:
            # If reshape fails, store as flat array with metadata
            print(f"    Warning: Could not reshape intensity to grid ({e})")
            intensity = df_sorted['intensity'].values
        
        # Get cross-sections (constant per incident angle)
        group_cols = ['wavelength_nm', 'theta_i_deg', 'phi_i_deg']
        if 'alpha_deg' in df.columns:
            group_cols.append('alpha_deg')
        
        cx = df_sorted.groupby(group_cols)['cx_um'].first().values
        cg = df_sorted.groupby(group_cols)['cg_um'].first().values
        
        return cls(
            wavelengths_nm=wavelengths,
            theta_i_deg=theta_i,
            phi_i_deg=phi_i,
            alpha_deg=alpha,
            theta_o_deg=theta_o,
            phi_o_deg=phi_o,
            intensity=intensity,
            cx_um=cx,
            cg_um=cg
        )


# ==============================================================================
#  MULTI-SCALE DATA MANAGER
# ==============================================================================
@dataclass
class MultiScaleData:
    """Container for all multi-scale precomputed data"""
    
    # Paths
    bem_root: Path
    mc_root: Path
    
    # BEM Data
    single_fiber: Optional[SingleFiberData] = None
    multi_bundles: Dict[str, MultiFiberBundle] = field(default_factory=dict)
    
    # MC Data  
    ply_data: Dict[str, MCScatteringData] = field(default_factory=dict)
    yarn_data: Optional[MCScatteringData] = None
    
    # Available bundles/levels
    available_bundles: List[str] = field(default_factory=list)
    available_plies: List[str] = field(default_factory=list)
    has_yarn: bool = False
    
    @classmethod
    def load_from_yarn_distribution(cls, 
                                     bem_data_dir: str,
                                     mc_results_dir: str) -> 'MultiScaleData':
        """
        Load all precomputed data for yarn_distribution dataset.
        
        Args:
            bem_data_dir: Path to BEM/data/yarn_distribution
            mc_results_dir: Path to MC/results/yarn_distribution
        """
        bem_root = Path(bem_data_dir)
        mc_root = Path(mc_results_dir)
        
        instance = cls(bem_root=bem_root, mc_root=mc_root)
        
        # Load BEM single fiber
        single_dir = bem_root / "single"
        if single_dir.exists():
            npz_path = single_dir / "fiber_bsdf.npz"
            if npz_path.exists():
                instance.single_fiber = SingleFiberData.load(str(npz_path))
                print(f"✓ Loaded single fiber BEM data: {npz_path.name}")
        
        # Load BEM multi-fiber bundles
        multi_dir = bem_root / "multi"
        if multi_dir.exists():
            for bundle_dir in multi_dir.iterdir():
                if bundle_dir.is_dir():
                    bundle_name = bundle_dir.name
                    instance._load_bundle(bundle_dir, bundle_name)
        
        # Load MC ply data
        ply_dir = mc_root / "ply"
        if ply_dir.exists():
            for ply_subdir in ply_dir.iterdir():
                if ply_subdir.is_dir():
                    ply_name = ply_subdir.name
                    instance._load_ply(ply_subdir, ply_name)
        
        # Load MC yarn data
        yarn_dir = mc_root / "yarn" / "multi"
        if yarn_dir.exists():
            csv_files = list(yarn_dir.glob("*.csv"))
            if csv_files:
                try:
                    instance.yarn_data = MCScatteringData.load_csv(str(csv_files[0]))
                    instance.has_yarn = True
                    print(f"✓ Loaded yarn MC data: {csv_files[0].name}")
                except Exception as e:
                    print(f"⚠ Failed to load yarn data: {e}")
        
        instance._print_summary()
        return instance
    
    def _load_bundle(self, bundle_dir: Path, bundle_name: str):
        """Load a multi-fiber bundle with interference data"""
        # Need single fiber as base
        if self.single_fiber is None:
            print(f"⚠ Cannot load bundle {bundle_name}: single fiber data not loaded")
            return
        
        bundle = MultiFiberBundle(
            label=bundle_name,
            single_fiber=self.single_fiber
        )
        
        # Load interference texture
        int_path = bundle_dir / f"interference_texture_{bundle_name}.npz"
        if int_path.exists():
            bundle.interference = InterferenceTexture.load(str(int_path))
            bundle.n_fibers = bundle.interference.num_fibers
            print(f"  ✓ Loaded interference texture: {bundle_name} ({bundle.n_fibers} fibers)")
        
        # Load structure factor
        sf_path = bundle_dir / f"structure_factor_{bundle_name}.npz"
        if sf_path.exists():
            bundle.structure_factor = StructureFactor.load(str(sf_path))
            bundle.fiber_positions_um = bundle.structure_factor.fiber_positions_um
            if bundle.n_fibers == 1:
                bundle.n_fibers = bundle.structure_factor.n_fibers
        
        # Load distribution for fiber positions
        dist_path = bundle_dir / "distribution.json"
        if dist_path.exists() and bundle.fiber_positions_um is None:
            import json
            with open(dist_path) as f:
                dist = json.load(f)
                if 'fibers' in dist:
                    positions = [[f.get('x', 0), f.get('y', 0)] for f in dist['fibers']]
                    bundle.fiber_positions_um = np.array(positions)
                    bundle.n_fibers = len(positions)
        
        self.multi_bundles[bundle_name] = bundle
        self.available_bundles.append(bundle_name)
    
    def _load_ply(self, ply_dir: Path, ply_name: str):
        """Load ply-level MC data"""
        # Try multi subfolder first (wave-corrected), then single
        multi_dir = ply_dir / "multi"
        single_dir = ply_dir / "single"
        
        csv_files = []
        if multi_dir.exists():
            csv_files = list(multi_dir.glob("*.csv"))
        if not csv_files and single_dir.exists():
            csv_files = list(single_dir.glob("*.csv"))
        
        if csv_files:
            try:
                self.ply_data[ply_name] = MCScatteringData.load_csv(str(csv_files[0]))
                self.available_plies.append(ply_name)
                print(f"  ✓ Loaded ply MC data: {ply_name}")
            except Exception as e:
                print(f"  ⚠ Failed to load ply {ply_name}: {e}")
    
    def _print_summary(self):
        """Print summary of loaded data"""
        print("\n" + "="*60)
        print("MULTI-SCALE DATA SUMMARY")
        print("="*60)
        print(f"Single Fiber (BEM):     {'✓' if self.single_fiber else '✗'}")
        print(f"Multi-Fiber Bundles:    {len(self.available_bundles)}")
        for b in self.available_bundles:
            bundle = self.multi_bundles[b]
            has_int = "interference" if bundle.interference else ""
            has_sf = "structure_factor" if bundle.structure_factor else ""
            features = ", ".join(filter(None, [has_int, has_sf]))
            print(f"  - {b}: {bundle.n_fibers} fibers [{features}]")
        print(f"Ply Levels (MC):        {len(self.available_plies)}")
        for p in self.available_plies:
            print(f"  - {p}")
        print(f"Yarn Level (MC):        {'✓' if self.has_yarn else '✗'}")
        print("="*60 + "\n")
    
    def get_bundle(self, name: str) -> Optional[MultiFiberBundle]:
        """Get a specific multi-fiber bundle"""
        return self.multi_bundles.get(name)
    
    def get_best_bundle_for_fiber_count(self, n_fibers: int) -> Optional[MultiFiberBundle]:
        """Find the bundle closest to the requested fiber count"""
        if not self.available_bundles:
            return None
        
        best_bundle = None
        best_diff = float('inf')
        
        for name in self.available_bundles:
            bundle = self.multi_bundles[name]
            diff = abs(bundle.n_fibers - n_fibers)
            if diff < best_diff:
                best_diff = diff
                best_bundle = bundle
        
        return best_bundle


# ==============================================================================
#  MITSUBA BSDF INTEGRATION
# ==============================================================================
def create_mitsuba_multiscale_bcsdf(multiscale_data: MultiScaleData,
                                     scale_level: ScaleLevel = ScaleLevel.MULTI_BUNDLE,
                                     bundle_name: str = None):
    """
    Create Mitsuba BSDF props dict for multi-scale material.
    
    This function returns configuration for the XiaMultiScaleBSDF plugin.
    """
    import mitsuba as mi
    
    config = {
        'type': 'xia_multiscale',
        'scale_level': scale_level.value,
    }
    
    # Add paths based on scale level
    if scale_level == ScaleLevel.SINGLE_FIBER:
        config['single_npz'] = str(multiscale_data.bem_root / "single" / "fiber_bsdf.npz")
        
    elif scale_level == ScaleLevel.MULTI_BUNDLE:
        config['single_npz'] = str(multiscale_data.bem_root / "single" / "fiber_bsdf.npz")
        if bundle_name and bundle_name in multiscale_data.multi_bundles:
            bundle_dir = multiscale_data.bem_root / "multi" / bundle_name
            config['interference_npz'] = str(bundle_dir / f"interference_texture_{bundle_name}.npz")
            config['structure_factor_npz'] = str(bundle_dir / f"structure_factor_{bundle_name}.npz")
            config['bundle_name'] = bundle_name
            
    elif scale_level == ScaleLevel.PLY:
        # TODO: Implement ply-level material from MC data
        pass
        
    elif scale_level == ScaleLevel.YARN:
        # TODO: Implement yarn-level material from MC data
        pass
    
    return config


# ==============================================================================
#  STANDALONE TESTING
# ==============================================================================
if __name__ == "__main__":
    import sys
    
    # Get script directory
    script_dir = Path(__file__).parent.resolve()
    
    # Default paths for yarn_distribution
    bem_data = script_dir / "data" / "yarn_distribution"
    mc_results = script_dir.parent / "MC" / "results" / "yarn_distribution"
    
    print("Loading multi-scale data...")
    data = MultiScaleData.load_from_yarn_distribution(str(bem_data), str(mc_results))
    
    # Test bundle retrieval
    if data.available_bundles:
        bundle = data.get_bundle(data.available_bundles[0])
        print(f"\nTest bundle '{bundle.label}':")
        print(f"  N fibers: {bundle.n_fibers}")
        print(f"  Interference shape: {bundle.interference.s_factor_p.shape if bundle.interference else 'N/A'}")
        print(f"  Structure factor shape: {bundle.structure_factor.structure_factor.shape if bundle.structure_factor else 'N/A'}")
