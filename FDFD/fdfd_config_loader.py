"""
FDFD Configuration Loader
Loads simulation configuration from JSON files exported by Procedural Yarn GUI.

This provides compatibility with the BEM workflow, allowing FDFD simulations
to use the same distribution files and configuration exported from the GUI.

Key differences from BEM:
- FDFD handles volumetric structures (coatings, layers, voids)
- Uses subpixel averaging for permittivity distributions
- Assumes z-invariance for 3D problems (cylinder/extrusion approach)
- Grid resolution set by wavelength and desired points-per-wavelength

Usage:
    from fdfd_config_loader import load_fdfd_config, apply_fdfd_config
    
    # Load and apply config from exported directory
    config = load_fdfd_config("path/to/export/sim_config.json")
    apply_fdfd_config(config)
    
    # Load distributions
    from utils.geometry import load_all_distributions
"""

import json
import os
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import sys
import importlib

# Import local geometry module
try:
    from utils.geometry import Distribution, CompactFiber, FastCodec
    HAS_GEOMETRY = True
except ImportError:
    print("Warning: Could not import geometry module. Distribution loading will not work.")
    HAS_GEOMETRY = False


# Config filename - centralized for easy updates
SIM_CONFIG_FILENAME = "sim_config.json"


def load_fdfd_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from simulation config JSON.
    
    Args:
        config_path: Path to sim_config.json
        
    Returns:
        Configuration dictionary with FDFD-relevant settings
    """
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def apply_fdfd_config(config: Dict[str, Any]):
    """Apply configuration to sim_globals.SIM.
    
    Updates the simulation configuration with settings from the JSON file.
    Converts BEM-style config to FDFD parameters.
    
    Args:
        config: Configuration dictionary from load_fdfd_config()
    """
    import sim_globals
    importlib.reload(sim_globals)
    from sim_globals import SIM
    
    # Update geometry parameters
    if 'geometry' in config:
        g = config['geometry']
        # FDFD uses radius in meters
        SIM.simulation['radius'] = g.get('radius_um', 1.0) * 1e-6
        # Domain size
        if 'packing_domain_radius_um' in g:
            domain_radius_um = g['packing_domain_radius_um']
            fiber_radius_um = g.get('radius_um', 1.0)
            SIM.simulation['n_radii_side'] = domain_radius_um / fiber_radius_um
    
    # Update material parameters
    if 'material' in config:
        m = config['material']
        SIM.simulation['n_bg'] = m.get('ior_ext', 1.0)
        
        # For FDFD, use Cauchy equation or constant IOR
        ior_source = m.get('ior_source', 'cauchy')
        if ior_source == 'cauchy':
            # Store Cauchy coefficients for wavelength-dependent IOR
            SIM.simulation['cauchy_A'] = m.get('cauchy_A', 1.55)
            SIM.simulation['cauchy_B'] = m.get('cauchy_B', 0.006)
            SIM.simulation['use_cauchy'] = True
        else:
            # Constant IOR
            SIM.simulation['n_real'] = float(ior_source) if isinstance(ior_source, (int, float)) else 1.55
            SIM.simulation['use_cauchy'] = False
        
        # Extinction coefficient (imaginary part of IOR)
        SIM.simulation['n_imag'] = m.get('extinction_coeff', 0.0)
    
    # Update scan parameters (wavelengths and angles)
    if 'bem' in config:
        b = config['bem']
        
        # Wavelengths
        if 'wavelengths_nm' in b:
            SIM.incident['wavelengths_nm'] = b['wavelengths_nm']
        
        # Incident angles (theta_i)
        if 'theta_i_deg' in b:
            ti = b['theta_i_deg']
            theta_deg = np.arange(ti['start'], ti['end'] + ti['step'], ti['step'])
            SIM.incident['theta_i'] = theta_deg.tolist()
        
        # Incident angles (phi_i)
        if 'phi_i_deg' in b:
            pi = b['phi_i_deg']
            phi_deg = np.arange(pi['start'], pi['end'] + pi['step'], pi['step'])
            SIM.incident['phi_i'] = phi_deg.tolist()
        
        # Polarization (default to both -45 and 45 for s/p coverage)
        SIM.incident['pol_angles_deg'] = [-45, 45]
        SIM.incident['phase_angles_deg'] = [0]
    
    # Update wavelet parameters
    if 'wavelet' in config:
        w = config['wavelet']
        SIM.simulation['n_coeffs'] = w.get('n_coeffs', 64)
        SIM.simulation['decode_resolution'] = w.get('decode_resolution', 128)
    
    print("\n" + "=" * 60)
    print("FDFD Configuration Applied from JSON")
    print("=" * 60)
    print(f"  Fiber radius: {SIM.simulation['radius'] * 1e6:.3f} μm")
    print(f"  Background IOR: {SIM.simulation['n_bg']:.4f}")
    if SIM.simulation.get('use_cauchy', False):
        print(f"  Fiber IOR: Cauchy (A={SIM.simulation['cauchy_A']:.4f}, B={SIM.simulation['cauchy_B']:.6f})")
    else:
        print(f"  Fiber IOR: {SIM.simulation['n_real']:.4f} + {SIM.simulation['n_imag']:.6f}j")
    print(f"  Wavelengths: {len(SIM.incident['wavelengths_nm'])} samples")
    print(f"  Theta_i: {len(SIM.incident['theta_i'])} angles")
    print(f"  Phi_i: {len(SIM.incident['phi_i'])} angles")
    print("=" * 60)


def load_distribution(json_path: str) -> Optional['Distribution']:
    """Load a single fiber distribution from JSON file.
    
    Args:
        json_path: Path to distribution JSON file
        
    Returns:
        Distribution object or None if file doesn't exist
    """
    if not HAS_GEOMETRY:
        raise RuntimeError("BEM geometry module not available. Cannot load distributions.")
    
    if not os.path.exists(json_path):
        return None
    
    return Distribution.load(json_path)


def load_all_distributions(export_dir: str) -> Dict[str, Any]:
    """Load all distributions from an export directory.
    
    Args:
        export_dir: Path to directory containing distribution JSON files
        
    Returns:
        Dictionary with keys:
            'single': Single fiber distribution
            'multi': Dict of multi-fiber bundle distributions
            'plies': List of ply distributions
            'yarn': Full yarn distribution
            'em_regions': EM region information
    """
    if not HAS_GEOMETRY:
        raise RuntimeError("BEM geometry module not available. Cannot load distributions.")
    
    export_path = Path(export_dir)
    
    result = {
        'single': None,
        'multi': {},
        'plies': [],
        'yarn': None,
        'em_regions': None
    }
    
    # Load single fiber
    single_path = export_path / "distribution_single.json"
    if single_path.exists():
        result['single'] = Distribution.load(str(single_path))
        print(f"  Loaded single: {single_path} ({len(result['single'].fibers)} fiber)")
    
    # Load multi-fiber bundles from subdirectories
    for subdir in export_path.iterdir():
        if subdir.is_dir():
            dist_file = subdir / "distribution.json"
            if dist_file.exists():
                dist = Distribution.load(str(dist_file))
                bundle_name = subdir.name
                result['multi'][bundle_name] = dist
                print(f"  Loaded multi[{bundle_name}]: {dist_file} ({len(dist.fibers)} fibers)")
    
    # Load plies
    ply_idx = 0
    while True:
        ply_path = export_path / f"distribution_ply{ply_idx}.json"
        if not ply_path.exists():
            break
        dist = Distribution.load(str(ply_path))
        result['plies'].append(dist)
        print(f"  Loaded ply {ply_idx}: {ply_path} ({len(dist.fibers)} fibers)")
        ply_idx += 1
    
    # Load full yarn
    yarn_path = export_path / "distribution_yarn.json"
    if yarn_path.exists():
        result['yarn'] = Distribution.load(str(yarn_path))
        print(f"  Loaded yarn: {yarn_path} ({len(result['yarn'].fibers)} fibers)")
    
    # Load EM region info if available
    gui_config_path = export_path / "gui_config.json"
    if gui_config_path.exists():
        with open(gui_config_path, 'r') as f:
            gui_config = json.load(f)
        result['em_regions'] = gui_config.get('em_regions', {})
    
    return result


def compute_ior_from_cauchy(wavelength_nm: float, cauchy_A: float, cauchy_B: float) -> float:
    """Compute refractive index using Cauchy's equation.
    
    n(λ) = A + B/λ²
    
    Args:
        wavelength_nm: Wavelength in nanometers
        cauchy_A: Cauchy A coefficient
        cauchy_B: Cauchy B coefficient (in μm²)
        
    Returns:
        Refractive index at the given wavelength
    """
    wavelength_um = wavelength_nm / 1000.0
    return cauchy_A + cauchy_B / (wavelength_um ** 2)


def print_config_summary(config: Dict[str, Any]):
    """Print a formatted summary of the configuration.
    
    Args:
        config: Configuration dictionary
    """
    print("\n" + "=" * 60)
    print("FDFD Configuration Summary")
    print("=" * 60)
    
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
        ior_source = m.get('ior_source', 'cauchy')
        if ior_source == 'cauchy':
            print(f"  Fiber IOR: Cauchy (A={m.get('cauchy_A', 'N/A')}, B={m.get('cauchy_B', 'N/A')})")
        else:
            print(f"  Fiber IOR: {ior_source}")
        print(f"  Extinction: {m.get('extinction_coeff', 0.0)}")
    
    if 'bem' in config:
        b = config['bem']
        print(f"\nScan Parameters:")
        wls = b.get('wavelengths_nm', [])
        print(f"  Wavelengths: {wls[0]:.0f} to {wls[-1]:.0f} nm ({len(wls)} samples)" if wls else "  Wavelengths: N/A")
        
        if 'theta_i_deg' in b:
            ti = b['theta_i_deg']
            theta_range = np.arange(ti['start'], ti['end'] + ti['step'], ti['step'])
            print(f"  θ_i: {ti['start']}° to {ti['end']}° (step {ti['step']}°, {len(theta_range)} angles)")
        
        if 'phi_i_deg' in b:
            pi = b['phi_i_deg']
            phi_range = np.arange(pi['start'], pi['end'] + pi['step'], pi['step'])
            print(f"  φ_i: {pi['start']}° to {pi['end']}° (step {pi['step']}°, {len(phi_range)} angles)")
    
    print("=" * 60 + "\n")
