"""
Generate missing single-fiber interference texture for existing single-fiber BCSDF data.
This captures the intrinsic wavelength-dependent iridescence from fiber boundary shape.
"""
import numpy as np
import os
import sys

# Add BEM directory to path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

def compute_single_fiber_interference_texture(grid_p: np.ndarray, 
                                             grid_s: np.ndarray,
                                             wavelengths_nm: np.ndarray,
                                             theta_i_deg: np.ndarray,
                                             phi_i_deg: np.ndarray) -> dict:
    """
    Generate single-fiber interference texture from wavelength-dependent BCSDF variation.
    
    This captures the intrinsic iridescence of a single fiber due to its boundary shape
    causing wavelength-dependent diffraction patterns.
    
    Args:
        grid_p, grid_s: Single-fiber BCSDF grids [n_wl, n_phi_i, n_theta_i, n_phi_scat]
        wavelengths_nm: Array of wavelengths
        theta_i_deg: Incident elevation angles
        phi_i_deg: Incident azimuthal angles
    
    Returns:
        Dictionary with interference texture data and metadata
    """
    print("  > Computing single-fiber interference texture (self-interference)...")
    
    # Use 550nm (green) as reference wavelength
    ref_wl = 550.0
    ref_idx = np.argmin(np.abs(wavelengths_nm - ref_wl))
    
    print(f"    Reference wavelength: {wavelengths_nm[ref_idx]:.1f}nm (index {ref_idx})")
    
    # Get reference grids
    ref_grid_p = grid_p[ref_idx, :, :, :]
    ref_grid_s = grid_s[ref_idx, :, :, :]
    
    print(f"    Reference grid P stats: min={ref_grid_p.min():.6f}, max={ref_grid_p.max():.6f}, mean={ref_grid_p.mean():.6f}")
    print(f"    Reference grid S stats: min={ref_grid_s.min():.6f}, max={ref_grid_s.max():.6f}, mean={ref_grid_s.mean():.6f}")
    
    # Compute wavelength-dependent variation relative to reference
    interference_p = np.zeros_like(grid_p, dtype=np.float32)
    interference_s = np.zeros_like(grid_s, dtype=np.float32)
    
    for i_wl in range(len(wavelengths_nm)):
        # Ratio to reference wavelength (captures wavelength-dependent diffraction)
        interference_p[i_wl] = grid_p[i_wl] / (ref_grid_p + 1e-9)
        interference_s[i_wl] = grid_s[i_wl] / (ref_grid_s + 1e-9)
    
    # Normalize to make reference wavelength = 1.0
    interference_p = np.clip(interference_p, 0, 10.0)  # Clamp extreme values
    interference_s = np.clip(interference_s, 0, 10.0)
    
    print(f"    Interference P stats: min={interference_p.min():.3f}, max={interference_p.max():.3f}, mean={interference_p.mean():.3f}")
    print(f"    Interference S stats: min={interference_s.min():.3f}, max={interference_s.max():.3f}, mean={interference_s.mean():.3f}")
    
    phi_scat_rad = np.linspace(0, 2*np.pi, grid_p.shape[3], endpoint=False)
    
    return {
        'interference_p': interference_p,
        'interference_s': interference_s,
        'wavelengths_nm': wavelengths_nm,
        'theta_i_deg': theta_i_deg,
        'phi_i_deg': phi_i_deg,
        'phi_scat_rad': phi_scat_rad,
        'reference_wavelength_nm': ref_wl,
        'description': 'Single-fiber self-interference from boundary shape diffraction'
    }


def generate_single_fiber_interference(single_dir: str):
    """Generate single-fiber interference texture from existing BCSDF data."""
    
    # Load existing single-fiber BCSDF
    lut_path = os.path.join(single_dir, 'fiber_bsdf.npz')
    if not os.path.exists(lut_path):
        print(f"ERROR: Single-fiber BCSDF not found at {lut_path}")
        return False
    
    print(f"Loading single-fiber BCSDF from: {lut_path}")
    data = np.load(lut_path)
    
    # Extract data
    wavelengths_nm = data['wavelengths_nm']
    theta_i_deg = data['theta_i_deg']
    phi_i_deg = data['phi_i_deg']
    
    # Load BCSDF grids
    grid_p = data['n_wave_p']
    grid_s = data['n_wave_s']
    
    print(f"  Grid shape: {grid_p.shape} (wl×φᵢ×θᵢ×φₒ)")
    print(f"  Wavelengths: {len(wavelengths_nm)} ({wavelengths_nm[0]:.0f}-{wavelengths_nm[-1]:.0f}nm)")
    print(f"  Theta_i: {len(theta_i_deg)} angles ({theta_i_deg[0]:.0f}° to {theta_i_deg[-1]:.0f}°)")
    print(f"  Phi_i: {len(phi_i_deg)} angles ({phi_i_deg[0]:.0f}° to {phi_i_deg[-1]:.0f}°)")
    
    # Compute interference texture
    single_interference = compute_single_fiber_interference_texture(
        grid_p, grid_s, wavelengths_nm, theta_i_deg, phi_i_deg
    )
    
    # Save to file
    output_path = os.path.join(single_dir, 'single_fiber_interference_single.npz')
    print(f"\nSaving single-fiber interference texture to: {output_path}")
    
    np.savez_compressed(
        output_path,
        **single_interference,
        label='single',
        shape='circular'  # Assuming circular, will be correct for most cases
    )
    
    print(f"✓ Successfully generated single-fiber interference texture")
    print(f"  File size: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")
    
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate missing single-fiber interference texture')
    parser.add_argument('--single-dir', type=str, 
                       default='data/yarn_distribution/single',
                       help='Path to single fiber directory')
    
    args = parser.parse_args()
    
    single_dir = os.path.join(SCRIPT_DIR, args.single_dir)
    
    print("="*70)
    print("SINGLE-FIBER INTERFERENCE TEXTURE GENERATOR")
    print("="*70)
    print(f"Single fiber directory: {single_dir}")
    print()
    
    if not os.path.exists(single_dir):
        print(f"ERROR: Directory not found: {single_dir}")
        sys.exit(1)
    
    success = generate_single_fiber_interference(single_dir)
    
    if success:
        print("\n" + "="*70)
        print("✓ COMPLETE - Single-fiber interference texture generated")
        print("="*70)
        sys.exit(0)
    else:
        print("\n" + "="*70)
        print("✗ FAILED - Could not generate interference texture")
        print("="*70)
        sys.exit(1)
