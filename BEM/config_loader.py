"""
BEM Configuration Loader
Loads simulation configuration from JSON files exported by Procedural Yarn GUI.

This provides an alternative to config.py for running simulations with settings
exported from the GUI. The JSON config contains all necessary parameters for
consistent simulation between BEM, FDFD, and Virtual Goniometer.

Usage:
    from config_loader import load_sim_config, apply_sim_config
    
    # Load and apply config from exported directory
    config = load_sim_config("path/to/export/sim_config.json")
    apply_sim_config(config)
    
    # Or load distribution directly
    from config_loader import load_distribution_from_json
    dist_single, dist_multi = load_distribution_from_json("path/to/export")
"""

import json
import os
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple, Optional


# Config filename - centralized for easy updates
SIM_CONFIG_FILENAME = "sim_config.json"


def load_sim_config(config_path: str) -> Dict[str, Any]:
    """Load simulation configuration from JSON file.
    
    Args:
        config_path: Path to sim_config.json
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


# Alias for backwards compatibility
load_bem_config = load_sim_config


def load_vg_config(config_path: str) -> Dict[str, Any]:
    """Load Virtual Goniometer configuration from JSON file.
    
    Args:
        config_path: Path to goniometer_config.json
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def load_gui_config(config_path: str) -> Dict[str, Any]:
    """Load full GUI configuration snapshot from JSON file.
    
    Args:
        config_path: Path to gui_config.json
        
    Returns:
        Configuration dictionary with metadata, material_properties, scan_config, geometry
    """
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def apply_sim_config(config: Dict[str, Any]):
    """Apply simulation configuration by updating config.py module variables.
    
    This modifies the in-memory config module so simulations use the loaded settings.
    
    Args:
        config: Configuration dictionary from load_sim_config()
    """
    import config as cfg
    
    # Update WaveletConfig
    if 'wavelet' in config:
        w = config['wavelet']
        cfg.WaveletConfig.SHAPE_NAME = w.get('shape_name', cfg.WaveletConfig.SHAPE_NAME)
        cfg.WaveletConfig.N_COEFFS = w.get('n_coeffs', cfg.WaveletConfig.N_COEFFS)
        cfg.WaveletConfig.DECODE_RESOLUTION = w.get('decode_resolution', cfg.WaveletConfig.DECODE_RESOLUTION)
    
    # Update GeometryConfig
    if 'geometry' in config:
        g = config['geometry']
        cfg.GeometryConfig.RADIUS_UM = g.get('radius_um', cfg.GeometryConfig.RADIUS_UM)
        cfg.GeometryConfig.FIBER_LENGTH_UM = g.get('fiber_length_um', cfg.GeometryConfig.FIBER_LENGTH_UM)
        cfg.GeometryConfig.PACKING_DOMAIN_RADIUS_UM = g.get('packing_domain_radius_um', cfg.GeometryConfig.PACKING_DOMAIN_RADIUS_UM)
        
        # Layout mode - if 'from_json', distributions are loaded from JSON files
        layout = g.get('layout_mode', 'hex')
        if layout != 'from_json':
            cfg.GeometryConfig.LAYOUT_MODE = layout
    
    # Update MaterialConfig
    if 'material' in config:
        m = config['material']
        cfg.MaterialConfig.IOR_EXT = m.get('ior_ext', cfg.MaterialConfig.IOR_EXT)
        cfg.MaterialConfig.CAUCHY_A = m.get('cauchy_A', cfg.MaterialConfig.CAUCHY_A)
        cfg.MaterialConfig.CAUCHY_B = m.get('cauchy_B', cfg.MaterialConfig.CAUCHY_B)
        cfg.MaterialConfig.EXTINCTION_COEFF = m.get('extinction_coeff', cfg.MaterialConfig.EXTINCTION_COEFF)
        cfg.MaterialConfig.BETA_R_DEG = m.get('beta_r_deg', cfg.MaterialConfig.BETA_R_DEG)
        cfg.MaterialConfig.BETA_TT_DEG = m.get('beta_tt_deg', cfg.MaterialConfig.BETA_TT_DEG)
        cfg.MaterialConfig.BETA_TRT_DEG = m.get('beta_trt_deg', cfg.MaterialConfig.BETA_TRT_DEG)
        cfg.MaterialConfig.WEIGHT_R = m.get('weight_r', cfg.MaterialConfig.WEIGHT_R)
        cfg.MaterialConfig.WEIGHT_TT = m.get('weight_tt', cfg.MaterialConfig.WEIGHT_TT)
        cfg.MaterialConfig.WEIGHT_TRT = m.get('weight_trt', cfg.MaterialConfig.WEIGHT_TRT)
        cfg.MaterialConfig.SCALE_TILT_DEG = m.get('scale_tilt_deg', cfg.MaterialConfig.SCALE_TILT_DEG)
        
        # IOR source
        ior_source = m.get('ior_source', 'cauchy')
        if ior_source == 'cauchy':
            cfg.MaterialConfig.IOR_SOURCE = 'cauchy'
        elif isinstance(ior_source, (int, float)):
            cfg.MaterialConfig.IOR_SOURCE = float(ior_source)
    
    # Update BemConfig
    if 'bem' in config:
        b = config['bem']
        
        # Wavelengths
        if 'wavelengths_nm' in b:
            cfg.BemConfig.WAVELENGTHS_NM = np.array(b['wavelengths_nm'], dtype=np.float64)
        
        # Incident angles
        if 'theta_i_deg' in b:
            ti = b['theta_i_deg']
            cfg.BemConfig.THETA_I_DEG = np.arange(ti['start'], ti['end'] + ti['step'], ti['step'])
        
        if 'phi_i_deg' in b:
            pi = b['phi_i_deg']
            cfg.BemConfig.PHI_I_DEG = np.arange(pi['start'], pi['end'] + pi['step'], pi['step'])
        
        # BEM parameters
        cfg.BemConfig.N_NODES = b.get('n_nodes', cfg.BemConfig.N_NODES)
        cfg.BemConfig.N_FARFIELD = b.get('n_farfield', cfg.BemConfig.N_FARFIELD)
        cfg.BemConfig.FRAUNHOFER_MARGIN = b.get('fraunhofer_margin', cfg.BemConfig.FRAUNHOFER_MARGIN)
        cfg.BemConfig.GRAZING_ANGLE_THRESHOLD = b.get('grazing_angle_threshold', cfg.BemConfig.GRAZING_ANGLE_THRESHOLD)
        
        # Symmetry settings
        cfg.BemConfig.SINGLE_SYM_X = b.get('single_sym_x', cfg.BemConfig.SINGLE_SYM_X)
        cfg.BemConfig.SINGLE_SYM_Y = b.get('single_sym_y', cfg.BemConfig.SINGLE_SYM_Y)
        cfg.BemConfig.SINGLE_SYM_Z = b.get('single_sym_z', cfg.BemConfig.SINGLE_SYM_Z)
        
        cfg.BemConfig.MULTI_SYM_X = b.get('multi_sym_x', cfg.BemConfig.MULTI_SYM_X)
        cfg.BemConfig.MULTI_SYM_Y = b.get('multi_sym_y', cfg.BemConfig.MULTI_SYM_Y)
        cfg.BemConfig.MULTI_SYM_Z = b.get('multi_sym_z', cfg.BemConfig.MULTI_SYM_Z)
        
        # Legacy support (map old keys if new ones missing)
        if 'single_circular_symmetry' in b:
            # Map circular to X+Y symmetry? No, circular is stronger. 
            # But we only have X/Y/Z checkboxes now.
            pass
    
    # Update RenderConfig
    if 'render' in config:
        r = config['render']
        cfg.RenderConfig.RES_X = r.get('res_x', cfg.RenderConfig.RES_X)
        cfg.RenderConfig.RES_Y = r.get('res_y', cfg.RenderConfig.RES_Y)
        cfg.RenderConfig.SPP = r.get('spp', cfg.RenderConfig.SPP)
        cfg.RenderConfig.MAX_DEPTH = r.get('max_depth', cfg.RenderConfig.MAX_DEPTH)
    
    # Update DebugConfig
    if 'debug' in config:
        d = config['debug']
        cfg.DebugConfig.ENABLE_PLOTS = d.get('enable_plots', cfg.DebugConfig.ENABLE_PLOTS)
        cfg.DebugConfig.WLS_PLOT = d.get('wls_plot', cfg.DebugConfig.WLS_PLOT)
        cfg.DebugConfig.PHIS_PLOT = d.get('phis_plot', cfg.DebugConfig.PHIS_PLOT)
        cfg.DebugConfig.THETAS_PLOT = d.get('thetas_plot', cfg.DebugConfig.THETAS_PLOT)
        cfg.DebugConfig.SAVE_INTERMEDIATE = d.get('save_intermediate', cfg.DebugConfig.SAVE_INTERMEDIATE)


# Alias for backwards compatibility
apply_bem_config = apply_sim_config


def load_distribution_from_json(export_dir: str) -> Tuple[Optional[Any], Optional[Any]]:
    """Load fiber distributions from exported JSON files.
    
    Args:
        export_dir: Path to export directory containing distribution_*.json files
        
    Returns:
        Tuple of (dist_single, dist_multi) Distribution objects
    """
    from geometry import Distribution, FastCodec
    
    export_path = Path(export_dir)
    dist_single = None
    dist_multi = None
    
    # Load single fiber distribution
    single_path = export_path / "distribution_single.json"
    if single_path.exists():
        dist_single = Distribution.load(str(single_path))
        print(f"Loaded single fiber distribution: {single_path}")
    
    # Load multi-fiber distribution
    multi_path = export_path / "distribution_multi.json"
    if multi_path.exists():
        dist_multi = Distribution.load(str(multi_path))
        print(f"Loaded multi-fiber distribution: {multi_path} ({len(dist_multi.fibers)} fibers)")
    
    return dist_single, dist_multi


def load_all_distributions(export_dir: str) -> Dict[str, Any]:
    """Load all fiber distributions from exported JSON files.
    
    This includes single, multi (multiple bundles), individual plies, and full yarn distributions.
    
    Args:
        export_dir: Path to export directory containing distribution_*.json files
        
    Returns:
        Dictionary with keys:
        - 'single': Single fiber distribution
        - 'multi': Dict of multi-fiber distributions keyed by name (e.g., 'default', 'bundle1')
        - 'plies': List of individual ply distributions
        - 'yarn': Full yarn distribution
        - 'em_regions': EM region data from yarn distribution
    """
    from geometry import Distribution
    import glob
    
    export_path = Path(export_dir)
    result = {
        'single': None,
        'multi': {},  # Dict of named multi-fiber bundles
        'plies': [],
        'yarn': None,
        'em_regions': None,
        'ply_assignments': None
    }
    
    # Load single fiber distribution
    # New structure: single/distribution.json
    # Legacy: distribution_single.json
    single_dir = export_path / "single"
    if single_dir.is_dir() and (single_dir / "distribution.json").exists():
        result['single'] = Distribution.load(str(single_dir / "distribution.json"))
        print(f"  Loaded single: {single_dir / 'distribution.json'}")
    else:
        # Legacy fallback
        single_path = export_path / "distribution_single.json"
        if single_path.exists():
            result['single'] = Distribution.load(str(single_path))
            print(f"  Loaded single: {single_path}")
    
    # Load multi-fiber distributions (support multiple bundles)
    # New structure: multi/{bundle_name}/distribution.json
    # Legacy: distribution_multi.json, distribution_multi_*.json, and subdirectories
    multi_dir = export_path / "multi"
    if multi_dir.is_dir():
        for subdir in sorted(multi_dir.iterdir()):
            if subdir.is_dir():
                dist_file = subdir / "distribution.json"
                if dist_file.exists():
                    try:
                        bundle_dist = Distribution.load(str(dist_file))
                        bundle_name = subdir.name
                        result['multi'][bundle_name] = bundle_dist
                        print(f"  Loaded multi[{bundle_name}]: {dist_file} ({len(bundle_dist.fibers)} fibers)")
                    except Exception as e:
                        print(f"  Warning: Failed to load {dist_file}: {e}")
    
    # Legacy: distribution_multi.json at root level
    multi_path = export_path / "distribution_multi.json"
    if multi_path.exists():
        result['multi']['default'] = Distribution.load(str(multi_path))
        print(f"  Loaded multi[default]: {multi_path} ({len(result['multi']['default'].fibers)} fibers)")
    
    # Load additional multi-fiber bundles (distribution_multi_*.json)
    for bundle_path in sorted(export_path.glob("distribution_multi_*.json")):
        bundle_name = bundle_path.stem.replace('distribution_multi_', '')
        result['multi'][bundle_name] = Distribution.load(str(bundle_path))
        print(f"  Loaded multi[{bundle_name}]: {bundle_path} ({len(result['multi'][bundle_name].fibers)} fibers)")
    
    # Load multi-fiber bundles from subdirectories (hex7, linear14, random, statistical, etc.)
    # Any subdirectory that contains a distribution.json and isn't single/ply/yarn
    for subdir in sorted(export_path.iterdir()):
        if not subdir.is_dir():
            continue
        
        # Skip special directories
        dir_name = subdir.name.lower()
        if dir_name in ['single', 'ply', 'yarn', 'plots', 'debug', '__pycache__']:
            continue
        if dir_name.startswith('ply') and dir_name[3:].isdigit():
            continue  # Skip ply0, ply1, etc. directories
        
        # Look for distribution.json in subdirectory
        dist_file = subdir / "distribution.json"
        if dist_file.exists():
            try:
                bundle_dist = Distribution.load(str(dist_file))
                bundle_name = subdir.name
                result['multi'][bundle_name] = bundle_dist
                print(f"  Loaded multi[{bundle_name}]: {dist_file} ({len(bundle_dist.fibers)} fibers)")
            except Exception as e:
                print(f"  Warning: Failed to load {dist_file}: {e}")
    
    # Load individual ply distributions 
    # New structure: ply/ply{n}/distribution.json
    # Legacy: distribution_ply0.json, distribution_ply1.json, etc.
    ply_dir = export_path / "ply"
    if ply_dir.is_dir():
        for subdir in sorted(ply_dir.iterdir()):
            if subdir.is_dir() and subdir.name.startswith('ply'):
                dist_file = subdir / "distribution.json"
                if dist_file.exists():
                    try:
                        ply_dist = Distribution.load(str(dist_file))
                        result['plies'].append(ply_dist)
                        ply_idx = subdir.name.replace('ply', '')
                        print(f"  Loaded ply {ply_idx}: {dist_file} ({len(ply_dist.fibers)} fibers)")
                    except Exception as e:
                        print(f"  Warning: Failed to load {dist_file}: {e}")
    
    # Legacy fallback: distribution_ply*.json at root level
    if not result['plies']:
        ply_files = sorted(export_path.glob("distribution_ply*.json"))
        for ply_path in ply_files:
            ply_dist = Distribution.load(str(ply_path))
            result['plies'].append(ply_dist)
            # Extract ply index from filename
            ply_idx = ply_path.stem.replace('distribution_ply', '')
            print(f"  Loaded ply {ply_idx}: {ply_path} ({len(ply_dist.fibers)} fibers)")
    
    # Load full yarn distribution
    # New structure: yarn/distribution.json
    # Legacy: distribution_yarn.json
    yarn_dir = export_path / "yarn"
    if yarn_dir.is_dir() and (yarn_dir / "distribution.json").exists():
        yarn_json_path = yarn_dir / "distribution.json"
        result['yarn'] = Distribution.load(str(yarn_json_path))
        print(f"  Loaded yarn: {yarn_json_path} ({len(result['yarn'].fibers)} fibers)")
        
        # Extract em_regions and ply_assignments from yarn metadata or file
        with open(yarn_json_path, 'r') as f:
            import json
            yarn_data = json.load(f)
            if 'em_regions' in yarn_data:
                result['em_regions'] = yarn_data['em_regions']
            if 'ply_assignments' in yarn_data:
                result['ply_assignments'] = yarn_data['ply_assignments']
    else:
        # Legacy fallback
        yarn_path = export_path / "distribution_yarn.json"
        if yarn_path.exists():
            result['yarn'] = Distribution.load(str(yarn_path))
            print(f"  Loaded yarn: {yarn_path} ({len(result['yarn'].fibers)} fibers)")
            
            # Extract em_regions and ply_assignments from yarn metadata or file
            with open(yarn_path, 'r') as f:
                import json
                yarn_data = json.load(f)
                if 'em_regions' in yarn_data:
                    result['em_regions'] = yarn_data['em_regions']
                if 'ply_assignments' in yarn_data:
                    result['ply_assignments'] = yarn_data['ply_assignments']
    
    return result


def get_em_region_info(em_regions: Dict[str, Any]) -> str:
    """Format EM region information for display.
    
    Args:
        em_regions: EM regions dictionary from distribution
        
    Returns:
        Formatted string with region information
    """
    if not em_regions:
        return "  No EM region data available"
    
    def fmt(val, suffix=""):
        """Format a value, handling missing/None gracefully."""
        if val is None or val == 'N/A':
            return 'N/A'
        try:
            return f"{float(val):.1f}{suffix}"
        except (ValueError, TypeError):
            return str(val)
    
    lines = []
    lines.append(f"  Rayleigh region: < {fmt(em_regions.get('rayleigh_um'), ' μm')}")
    lines.append(f"  Fresnel inner: {fmt(em_regions.get('fresnel_inner_um'), ' μm')}")
    lines.append(f"  Fraunhofer min: {fmt(em_regions.get('fraunhofer_min_um'), ' μm')}")
    lines.append(f"  Coupling zone: {fmt(em_regions.get('coupling_zone_um'), ' μm')}")
    lines.append(f"  Ply diameter: {fmt(em_regions.get('ply_diameter_um'), ' μm')}")
    lines.append(f"  Fiber diameter: {fmt(em_regions.get('diameter_um'), ' μm')}")
    lines.append(f"  Wavelength: {fmt(em_regions.get('wavelength_nm'), ' nm')}")
    
    if 'internal_coherence' in em_regions:
        ic = em_regions['internal_coherence']
        lines.append(f"  Material: {ic.get('material', 'N/A')}")
        lines.append(f"  Birefringence: {fmt(ic.get('birefringence'))}")
    
    return '\n'.join(lines)


def run_bem_with_json_config(export_dir: str, output_dir: str = None):
    """Run BEM simulation using configuration from exported JSON files.
    
    This is a convenience function that:
    1. Loads sim_config.json
    2. Applies configuration to config.py
    3. Loads distributions from JSON
    4. Runs BCSDF_BEM simulation
    
    Args:
        export_dir: Path to export directory with sim_config.json and distribution files
        output_dir: Optional override for output directory
    """
    export_path = Path(export_dir)
    
    # Load and apply config
    config_path = export_path / SIM_CONFIG_FILENAME
    if not config_path.exists():
        raise FileNotFoundError(f"{SIM_CONFIG_FILENAME} not found in {export_dir}")
    
    config = load_sim_config(str(config_path))
    apply_sim_config(config)
    print(f"Applied simulation configuration from {config_path}")
    
    # Load distributions
    dist_single, dist_multi = load_distribution_from_json(export_dir)
    
    if dist_single is None and dist_multi is None:
        raise FileNotFoundError(f"No distribution files found in {export_dir}")
    
    # Import and run simulation
    import BCSDF_BEM
    
    # Override session directory if output_dir specified
    if output_dir:
        import config as cfg
        cfg.SessionConfig.NEW_SESSION_DIR = output_dir
    
    print(f"\n{'='*60}")
    print(f"Running BEM simulation with exported configuration")
    print(f"  Export dir: {export_dir}")
    print(f"  Distributions: single={dist_single is not None}, multi={dist_multi is not None}")
    print(f"{'='*60}\n")
    
    # Run simulation (this would need adaptation based on BCSDF_BEM.py structure)
    # The actual run would depend on how BCSDF_BEM is structured
    # This is a placeholder showing the intended workflow
    
    return dist_single, dist_multi


def print_config_summary(config: Dict[str, Any]):
    """Print a summary of the loaded configuration.
    
    Args:
        config: Configuration dictionary
    """
    print("\n" + "="*60)
    print("Simulation Configuration Summary")
    print("="*60)
    
    if 'wavelet' in config:
        w = config['wavelet']
        print(f"\nWavelet/Shape:")
        print(f"  Shape: {w.get('shape_name', 'N/A')}")
        print(f"  Coefficients: {w.get('n_coeffs', 'N/A')}")
        print(f"  Decode resolution: {w.get('decode_resolution', 'N/A')}")
    
    if 'geometry' in config:
        g = config['geometry']
        print(f"\nGeometry:")
        print(f"  Fiber radius: {g.get('radius_um', 'N/A')} μm")
        print(f"  Fiber length: {g.get('fiber_length_um', 'N/A')} μm")
        print(f"  Domain radius: {g.get('packing_domain_radius_um', 'N/A')} μm")
    
    if 'material' in config:
        m = config['material']
        print(f"\nMaterial:")
        print(f"  External IOR: {m.get('ior_ext', 'N/A')}")
        print(f"  Cauchy A: {m.get('cauchy_A', 'N/A')}")
        print(f"  Cauchy B: {m.get('cauchy_B', 'N/A')}")
        print(f"  Extinction: {m.get('extinction_coeff', 'N/A')}")
    
    if 'bem' in config:
        b = config['bem']
        print(f"\nBEM Scan (Multi-fiber):")
        print(f"  Wavelengths: {b.get('wavelengths_nm', 'N/A')} nm")
        if 'theta_i_deg' in b:
            ti = b['theta_i_deg']
            print(f"  θ_i: {ti['start']}° to {ti['end']}° (step {ti['step']}°)")
        if 'phi_i_deg' in b:
            pi = b['phi_i_deg']
            print(f"  φ_i: {pi['start']}° to {pi['end']}° (step {pi['step']}°)")
        
        # Single fiber settings (if different)
        print(f"\nBEM Scan (Single-fiber):")
        if 'single_wavelengths_nm' in b:
            sw = b['single_wavelengths_nm']
            if isinstance(sw, dict):
                print(f"  Wavelengths: {sw['start']} to {sw['end']} nm (step {sw['step']})")
            else:
                print(f"  Wavelengths: {sw} nm")
        else:
            print(f"  Wavelengths: (same as multi)")
        if 'single_theta_i_deg' in b:
            sti = b['single_theta_i_deg']
            print(f"  θ_i: {sti['start']}° to {sti['end']}° (step {sti['step']}°)")
        else:
            print(f"  θ_i: (same as multi)")
        if 'single_phi_i_deg' in b:
            spi = b['single_phi_i_deg']
            print(f"  φ_i: {spi['start']}° to {spi['end']}° (step {spi['step']}°)")
        else:
            print(f"  φ_i: (same as multi)")
        
        # Symmetry settings
        print(f"\nSymmetry Settings:")
        print(f"  Single: X={b.get('single_sym_x', 'N/A')}, Y={b.get('single_sym_y', 'N/A')}, Z={b.get('single_sym_z', 'N/A')}, φ≡={b.get('single_sym_uniform_phi', False)}")
        print(f"  Multi:  X={b.get('multi_sym_x', 'N/A')}, Y={b.get('multi_sym_y', 'N/A')}, Z={b.get('multi_sym_z', 'N/A')}, φ≡={b.get('multi_sym_uniform_phi', False)}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python config_loader.py <export_dir>")
        print("       python config_loader.py <sim_config.json>")
        sys.exit(1)
    
    path = Path(sys.argv[1])
    
    if path.is_dir():
        # Load from export directory
        config_path = path / SIM_CONFIG_FILENAME
        if config_path.exists():
            config = load_sim_config(str(config_path))
            print_config_summary(config)
        else:
            print(f"No {SIM_CONFIG_FILENAME} found in {path}")
    elif path.suffix == '.json':
        # Load specific config file
        config = load_sim_config(str(path))
        print_config_summary(config)
    else:
        print(f"Invalid path: {path}")
        sys.exit(1)
