"""
Generate high-resolution interference maps from BEM simulation results.
GPU-accelerated version with vectorized operations.

Outputs:
- RGB preview (8-bit PNG)
- High-resolution spectral NPZ (float32, all wavelengths)
- Metadata JSON

Usage:
    python generate_interference_maps.py
"""

import numpy as np
from pathlib import Path
import json
from PIL import Image

# Try to import CuPy for GPU acceleration
try:
    import cupy as cp
    HAS_GPU = True
    print("GPU acceleration enabled (CuPy)")
except ImportError:
    cp = np  # Fallback to NumPy
    HAS_GPU = False
    print("Using CPU (NumPy) - install CuPy for GPU acceleration")


# ============================================================================
# COLOR SCIENCE - Wavelength to RGB Conversion
# ============================================================================

def wavelength_to_xyz_vectorized(wavelengths):
    """
    Convert wavelengths to CIE XYZ (vectorized).
    
    Args:
        wavelengths: array (N,) in nm
        
    Returns:
        xyz: array (N, 3)
    """
    wl = wavelengths
    
    # Gaussian approximation of CIE 1931 color matching functions
    x = (1.056 * cp.exp(-0.5 * ((wl - 599.8) / 37.9)**2) + 
         0.362 * cp.exp(-0.5 * ((wl - 442.0) / 16.0)**2) + 
        -0.065 * cp.exp(-0.5 * ((wl - 501.1) / 20.4)**2))
    
    y = (0.821 * cp.exp(-0.5 * ((wl - 568.8) / 46.9)**2) + 
         0.286 * cp.exp(-0.5 * ((wl - 530.9) / 31.1)**2))
    
    z = (1.217 * cp.exp(-0.5 * ((wl - 437.0) / 11.8)**2) + 
         0.681 * cp.exp(-0.5 * ((wl - 459.0) / 26.0)**2))
    
    return cp.stack([x, y, z], axis=-1)


def spectral_to_rgb_gpu(wavelengths, intensities):
    """
    Convert spectral data to RGB - RAW conversion with no color manipulation.
    
    Args:
        wavelengths: array (N_wl,) in nm
        intensities: array (N_wl, H, W)
        
    Returns:
        rgb: array (H, W, 3) normalized to [0, 1]
    """
    # Convert to GPU array
    if HAS_GPU and isinstance(wavelengths, np.ndarray):
        wavelengths = cp.array(wavelengths)
        intensities = cp.array(intensities)
    
    # Get XYZ color matching for all wavelengths: (N_wl, 3)
    xyz_match = wavelength_to_xyz_vectorized(wavelengths)
    
    # Weighted sum over wavelengths: (N_wl, H, W) @ (N_wl, 3) -> (H, W, 3)
    n_wl, h, w = intensities.shape
    xyz = cp.zeros((h, w, 3), dtype=cp.float32)
    
    for c in range(3):
        xyz[:, :, c] = cp.sum(intensities * xyz_match[:, c:c+1, cp.newaxis], axis=0)
    
    # XYZ to sRGB transformation matrix
    M = cp.array([
        [ 3.2404542, -1.5371385, -0.4985314],
        [-0.9692660,  1.8760108,  0.0415560],
        [ 0.0556434, -0.2040259,  1.0572252]
    ], dtype=cp.float32)
    
    # Apply transformation: (H, W, 3) @ (3, 3).T -> (H, W, 3)
    # old (WRONG): rgb = cp.einsum('hwc,cd->hwd', xyz, M)

    #CORRECT:
    rgb = cp.einsum('hwc,dc->hwd', xyz, M)
    # Clip negatives
    rgb = cp.clip(rgb, 0, None)
    
    # Only normalize by global maximum to fit in [0,1]
    rgb_max = cp.max(rgb)
    if rgb_max > 0:
        rgb = rgb / rgb_max
    
    # sRGB gamma correction
    rgb = cp.where(rgb <= 0.0031308, 
                   12.92 * rgb, 
                   1.055 * cp.power(rgb, 1/2.4) - 0.055)
    
    rgb = cp.clip(rgb, 0, 1)
    
    # Convert back to CPU if needed
    if HAS_GPU:
        rgb = cp.asnumpy(rgb)
    
    return rgb


# ============================================================================
# DATA LOADING
# ============================================================================

def load_interference_data(npz_path):
    """Load interference data from .npz file."""
    data = np.load(npz_path, allow_pickle=True)
    
    wavelengths = data['wavelengths_nm']
    theta_i = data['theta_i_deg']
    phi_i = data['phi_i_deg']
    phi_scat_rad = data['phi_scat_rad']
    phi_o = np.rad2deg(phi_scat_rad) % 360
    
    interference_p = data['interference_p']
    interference_s = data['interference_s']
    intensity = (interference_p + interference_s) / 2
    
    # Transpose to (n_wl, n_theta_i, n_phi_i, n_phi_scat)
    intensity = np.transpose(intensity, (0, 2, 1, 3))
    
    return {
        'wavelengths': wavelengths,
        'theta_i': theta_i,
        'phi_i': phi_i,
        'phi_o': phi_o,
        'intensity': intensity  # 4D: (n_wl, n_theta_i, n_phi_i, n_phi_o)
    }


def detect_layout_type(dist_path):
    """Detect if this is a linear or circular layout."""
    dist_json = dist_path / 'distribution.json'
    if dist_json.exists():
        with open(dist_json, 'r') as f:
            config = json.load(f)
            layout = config.get('layout', {})
            return layout.get('type', 'circular')
    return 'circular'


# ============================================================================
# SPECTRAL MAP GENERATION (GPU ACCELERATED)
# ============================================================================

def interpolate_phi_vectorized(pattern, phi_o_source, phi_o_target):
    """
    Vectorized linear interpolation for phi dimension.
    
    Args:
        pattern: (N_phi_source,) intensity pattern
        phi_o_source: (N_phi_source,) source phi angles
        phi_o_target: (H, W) target phi angles
        
    Returns:
        interpolated: (H, W) interpolated intensities
    """
    if HAS_GPU:
        pattern = cp.array(pattern)
        phi_o_source = cp.array(phi_o_source)
        phi_o_target = cp.array(phi_o_target)
    
    h, w = phi_o_target.shape
    phi_flat = phi_o_target.flatten() % 360
    
    # Find indices using searchsorted (vectorized)
    indices = cp.searchsorted(phi_o_source, phi_flat)
    indices = cp.clip(indices, 1, len(phi_o_source) - 1)
    
    # Get surrounding values
    phi_0 = phi_o_source[indices - 1]
    phi_1 = phi_o_source[indices]
    val_0 = pattern[indices - 1]
    val_1 = pattern[indices]
    
    # Linear interpolation (vectorized)
    delta_phi = phi_1 - phi_0
    alpha = cp.where(delta_phi > 0, (phi_flat - phi_0) / delta_phi, 0)
    result = val_0 + alpha * (val_1 - val_0)
    
    result = result.reshape(h, w)
    
    if HAS_GPU:
        result = cp.asnumpy(result)
    
    return result


def generate_spectral_maps(data, theta_i_val, phi_i_val, 
                          resolution=2048, layout_type='circular'):
    """
    Generate high-resolution spectral maps (GPU accelerated).
    
    Args:
        data: Loaded interference data
        theta_i_val, phi_i_val: Incident angles
        resolution: Base resolution (default 2048)
        layout_type: 'linear' or 'circular'
        
    Returns:
        dict with:
            - wavelengths: (N_wl,)
            - intensities: (N_wl, H, W) normalized float32
            - theta_o: (H,) output theta range
            - phi_o: (W,) output phi range
            - max_intensity: float
            - metadata: dict
    """
    wavelengths = data['wavelengths']
    phi_o_source = data['phi_o']
    theta_i = data['theta_i']
    phi_i = data['phi_i']
    
    # Find nearest incident angles
    ti_idx = np.argmin(np.abs(theta_i - theta_i_val))
    pi_idx = np.argmin(np.abs(phi_i - phi_i_val))
    
    # Determine output geometry
    if layout_type == 'linear':
        n_theta = resolution
        n_phi = resolution
        theta_o_range = (60, 120)
        phi_o_range = (0, 360)
    else:
        n_theta = resolution
        n_phi = resolution * 2
        theta_o_range = (0, 180)
        phi_o_range = (0, 360)
    
    theta_o_vals = np.linspace(theta_o_range[0], theta_o_range[1], n_theta)
    phi_o_vals = np.linspace(phi_o_range[0], phi_o_range[1], n_phi)
    
    # Create meshgrid
    theta_o_grid, phi_o_grid = np.meshgrid(theta_o_vals, phi_o_vals, indexing='ij')
    
    # Preallocate output array
    spectral_maps = np.zeros((len(wavelengths), n_theta, n_phi), dtype=np.float32)
    
    # Process all wavelengths with vectorized interpolation
    for w_idx in range(len(wavelengths)):
        pattern = data['intensity'][w_idx, ti_idx, pi_idx, :]  # (n_phi_o,)
        spectral_maps[w_idx] = interpolate_phi_vectorized(
            pattern, phi_o_source, phi_o_grid
        )
    
    # Normalize globally
    max_intensity = np.max(spectral_maps)
    if max_intensity > 0:
        spectral_maps = spectral_maps / max_intensity
    
    return {
        'wavelengths': wavelengths,
        'intensities': spectral_maps,
        'theta_o': theta_o_vals,
        'phi_o': phi_o_vals,
        'theta_o_range': theta_o_range,
        'phi_o_range': phi_o_range,
        'max_intensity': float(max_intensity),
        'layout_type': layout_type,
        'resolution': (n_theta, n_phi),
        'theta_i': float(theta_i_val),
        'phi_i': float(phi_i_val)
    }


# ============================================================================
# EXPORT FUNCTIONS
# ============================================================================

def save_rgb_preview(spectral_data, output_path, gamma=1.0):
    """
    Save RGB preview (8-bit PNG).
    
    Args:
        spectral_data: Dict from generate_spectral_maps()
        output_path: Path to save PNG
        gamma: Gamma correction (default 1.0)
    """
    wavelengths = spectral_data['wavelengths']
    intensities = spectral_data['intensities']
    
    # Convert to RGB
    rgb = spectral_to_rgb_gpu(wavelengths, intensities)
    
    # Gamma correction if needed
    if gamma != 1.0:
        rgb = np.power(rgb, 1/gamma)
    
    rgb = np.clip(rgb, 0, 1)
    
    # Convert to 8-bit
    rgb_8bit = (rgb * 255).astype(np.uint8)
    
    # Save with PIL
    img = Image.fromarray(rgb_8bit, mode='RGB')
    img.save(output_path, optimize=True)


def save_rgb_exr(spectral_data, output_path):
    """
    Save RGB as high dynamic range EXR bitmap for Mitsuba.
    
    Args:
        spectral_data: Dict from generate_spectral_maps()
        output_path: Path to save EXR
    """
    wavelengths = spectral_data['wavelengths']
    intensities = spectral_data['intensities']
    
    # Convert to RGB (no gamma correction for HDR)
    rgb = spectral_to_rgb_gpu(wavelengths, intensities)
    
    # Keep in float32 for HDR
    rgb = np.clip(rgb, 0, 10.0).astype(np.float32)
    
    # Try to save as EXR using OpenEXR or fallback methods
    try:
        import OpenEXR
        import Imath
        
        height, width = rgb.shape[:2]
        header = OpenEXR.Header(width, height)
        header['channels'] = {
            'R': Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT)),
            'G': Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT)),
            'B': Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
        }
        
        out = OpenEXR.OutputFile(str(output_path), header)
        out.writePixels({
            'R': rgb[:, :, 0].tobytes(),
            'G': rgb[:, :, 1].tobytes(),
            'B': rgb[:, :, 2].tobytes()
        })
        out.close()
    except ImportError:
        # Fallback: try imageio or save as high-bit PNG
        try:
            import imageio
            imageio.imwrite(output_path, rgb)
        except ImportError:
            # Last resort: save as 16-bit PNG
            rgb_16bit = (np.clip(rgb, 0, 1) * 65535).astype(np.uint16)
            img = Image.fromarray(rgb_16bit, mode='RGB')
            png_path = output_path.with_suffix('.png')
            img.save(png_path)
            print(f"    Note: Saved as 16-bit PNG instead of EXR: {png_path.name}")


def save_spectral_npz(spectral_data, output_path):
    """
    Save spectral maps as compressed NPZ.
    
    Args:
        spectral_data: Dict from generate_spectral_maps()
        output_path: Path to save NPZ
    """
    np.savez_compressed(
        output_path,
        wavelengths=spectral_data['wavelengths'],
        intensities=spectral_data['intensities'],
        theta_i=spectral_data['theta_i'],
        phi_i=spectral_data['phi_i'],
        theta_o=spectral_data['theta_o'],
        phi_o=spectral_data['phi_o'],
        max_intensity=spectral_data['max_intensity'],
        layout_type=spectral_data['layout_type'],
        resolution=spectral_data['resolution']
    )


def save_metadata(spectral_data, output_path):
    """
    Save metadata as JSON.
    
    Args:
        spectral_data: Dict from generate_spectral_maps()
        output_path: Path to save JSON
    """
    metadata = {
        'wavelengths_nm': spectral_data['wavelengths'].tolist(),
        'theta_i_deg': spectral_data['theta_i'],
        'phi_i_deg': spectral_data['phi_i'],
        'theta_o_range': spectral_data['theta_o_range'],
        'phi_o_range': spectral_data['phi_o_range'],
        'resolution': list(spectral_data['resolution']),
        'max_intensity': spectral_data['max_intensity'],
        'layout_type': spectral_data['layout_type'],
        'format': 'normalized_float32',
        'normalization': 'global_max'
    }
    
    with open(output_path, 'w') as f:
        json.dump(metadata, f, indent=2)


# ============================================================================
# BATCH PROCESSING
# ============================================================================

def process_simulation(bem_out_dir, resolution=2048):
    """
    Process a single simulation and generate all maps.
    
    Args:
        bem_out_dir: Path to bem_out directory
        resolution: Base resolution for maps
    """
    bem_out_dir = Path(bem_out_dir)
    dist_path = bem_out_dir.parent
    
    # Detect fiber type
    fiber_type = 'multi' if 'multi' in str(bem_out_dir) else 'single'
    
    # Find interference file
    npz_path = bem_out_dir / f"interference_{fiber_type}_fiber.npz"
    
    if not npz_path.exists():
        print(f"  No interference data: {npz_path}")
        return
    
    print(f"\n{'='*80}")
    print(f"Processing: {dist_path.name} ({fiber_type})")
    print(f"{'='*80}")
    
    # Detect layout
    layout_type = detect_layout_type(dist_path)
    print(f"  Layout: {layout_type}")
    
    # Load data
    print(f"  Loading data...")
    data = load_interference_data(npz_path)
    print(f"  Wavelengths: {len(data['wavelengths'])} ({data['wavelengths'].min():.0f}-{data['wavelengths'].max():.0f} nm)")
    print(f"  θ_i: {data['theta_i'].min():.1f}° to {data['theta_i'].max():.1f}° ({len(data['theta_i'])} samples)")
    print(f"  φ_i: {data['phi_i'].min():.1f}° to {data['phi_i'].max():.1f}° ({len(data['phi_i'])} samples)")
    
    # Create output directory
    output_dir = bem_out_dir / 'interference_maps'
    output_dir.mkdir(exist_ok=True)
    
    # Sample incident angles (subset for efficiency)
    theta_i_samples = data['theta_i'][::max(1, len(data['theta_i'])//3)][:3]
    phi_i_samples = data['phi_i'][::max(1, len(data['phi_i'])//3)][:3]
    
    print(f"\n  Generating maps for {len(theta_i_samples)} × {len(phi_i_samples)} angle combinations...")
    print(f"  Resolution: {resolution} ({'GPU' if HAS_GPU else 'CPU'})")
    
    count = 0
    for theta_i in theta_i_samples:
        for phi_i in phi_i_samples:
            prefix = f"ti{theta_i:.0f}_pi{phi_i:.0f}"
            
            # Generate spectral maps (GPU accelerated)
            spectral_data = generate_spectral_maps(
                data, theta_i, phi_i,
                resolution=resolution,
                layout_type=layout_type
            )
            
            # Save RGB preview (8-bit PNG)
            rgb_path = output_dir / f"rgb_{prefix}.png"
            save_rgb_preview(spectral_data, rgb_path, gamma=1.0)
            
            # Save RGB bitmap (HDR EXR for rendering)
            exr_path = output_dir / f"rgb_{prefix}.exr"
            save_rgb_exr(spectral_data, exr_path)
            
            # Save spectral NPZ (binary, high-res)
            npz_path = output_dir / f"spectral_{prefix}.npz"
            save_spectral_npz(spectral_data, npz_path)
            
            # Save metadata
            meta_path = output_dir / f"spectral_{prefix}_metadata.json"
            save_metadata(spectral_data, meta_path)
            
            count += 1
            print(f"    [{count}/{len(theta_i_samples) * len(phi_i_samples)}] θ_i={theta_i:.0f}°, φ_i={phi_i:.0f}° → {prefix}")
    
    print(f"\n  ✓ Generated {count} map sets")
    print(f"  ✓ Output: {output_dir}")


def find_all_simulations(base_dir):
    """Find all bem_out directories with interference data."""
    base_dir = Path(base_dir)
    bem_out_dirs = []
    
    for path in base_dir.rglob('bem_out'):
        if list(path.glob('interference_*.npz')):
            bem_out_dirs.append(path)
    
    return sorted(bem_out_dirs)


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main entry point."""
    base_dir = Path(r"C:\Users\Joel\Dropbox\Code\Wave Based Multi Scale Materials\sim_io\shape_distributions\yarn_distribution")
    
    print("=" * 80)
    print("BEM Interference Map Generator (GPU Accelerated)")
    print("=" * 80)
    print(f"Backend: {'CuPy (GPU)' if HAS_GPU else 'NumPy (CPU)'}")
    print(f"Scanning: {base_dir}")
    
    # Find simulations
    bem_out_dirs = find_all_simulations(base_dir)
    
    if not bem_out_dirs:
        print("\n✗ No simulations found with interference data")
        return
    
    print(f"\n✓ Found {len(bem_out_dirs)} simulation(s):")
    for path in bem_out_dirs:
        print(f"  • {path.parent.name}")
    
    # Process all simulations
    print("\n" + "=" * 80)
    print("Processing all simulations...")
    print("=" * 80)
    
    for bem_out_dir in bem_out_dirs:
        try:
            process_simulation(bem_out_dir, resolution=2048)
        except Exception as e:
            print(f"\n✗ Error processing {bem_out_dir}:")
            print(f"  {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("✓ All simulations processed!")
    print("=" * 80)


if __name__ == "__main__":
    main()
