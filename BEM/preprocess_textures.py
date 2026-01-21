"""
Interference Texture Preprocessing Utility
===========================================

This utility prepares interference textures for rendering by:
1. Analyzing raw BEM output statistics
2. Baking combined single-fiber envelope + multi-fiber interference
3. Applying proper normalization and gamma correction
4. Creating render-ready textures

Usage:
    # Analyze a bundle's data
    python preprocess_textures.py --analyze linear21
    
    # Preprocess all bundles
    python preprocess_textures.py --preprocess-all
    
    # Preprocess specific bundle with custom settings
    python preprocess_textures.py --preprocess linear21 --gamma 0.6 --boost 4.0
"""

import numpy as np
from pathlib import Path
import json
import argparse

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    print("WARNING: PIL not available")


# ==============================================================================
#  ANALYSIS FUNCTIONS
# ==============================================================================
def analyze_npz(npz_path: Path) -> dict:
    """Analyze NPZ file contents and statistics."""
    if not npz_path.exists():
        return {'error': f'File not found: {npz_path}'}
    
    data = np.load(npz_path, allow_pickle=True)
    
    result = {
        'path': str(npz_path),
        'keys': list(data.keys()),
        'arrays': {}
    }
    
    for key in data.keys():
        arr = data[key]
        if isinstance(arr, np.ndarray):
            result['arrays'][key] = {
                'shape': arr.shape,
                'dtype': str(arr.dtype),
                'min': float(arr.min()) if arr.size > 0 else None,
                'max': float(arr.max()) if arr.size > 0 else None,
                'mean': float(arr.mean()) if arr.size > 0 else None,
                'std': float(arr.std()) if arr.size > 0 else None
            }
        else:
            result['arrays'][key] = {'value': str(arr)}
    
    return result


def analyze_texture(texture_path: Path) -> dict:
    """Analyze RGB texture image."""
    if not HAS_PIL:
        return {'error': 'PIL not available'}
    
    if not texture_path.exists():
        return {'error': f'File not found: {texture_path}'}
    
    img = Image.open(texture_path)
    arr = np.array(img).astype(np.float32)
    
    # Normalize to 0-1
    if arr.max() > 1:
        arr = arr / 255.0
    
    result = {
        'path': str(texture_path),
        'size': img.size,
        'mode': img.mode,
        'overall': {
            'min': float(arr.min()),
            'max': float(arr.max()),
            'mean': float(arr.mean()),
            'std': float(arr.std())
        }
    }
    
    # Per-channel stats
    if len(arr.shape) == 3:
        channels = ['R', 'G', 'B'] if arr.shape[2] >= 3 else ['Gray']
        result['channels'] = {}
        for i, name in enumerate(channels):
            if i < arr.shape[2]:
                ch = arr[:, :, i]
                result['channels'][name] = {
                    'min': float(ch.min()),
                    'max': float(ch.max()),
                    'mean': float(ch.mean())
                }
    
    # Luminance
    if len(arr.shape) == 3 and arr.shape[2] >= 3:
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        result['luminance'] = {
            'min': float(lum.min()),
            'max': float(lum.max()),
            'mean': float(lum.mean())
        }
        
        # Darkness analysis
        dark_frac = np.sum(lum < 0.1) / lum.size
        result['dark_pixel_fraction'] = float(dark_frac)
    
    # Diagnostics
    result['diagnostics'] = []
    
    if result['overall']['mean'] < 0.1:
        result['diagnostics'].append(f"DARK: Mean intensity {result['overall']['mean']:.3f}")
        suggested_boost = 0.5 / (result['overall']['mean'] + 0.01)
        result['diagnostics'].append(f"Suggested boost: {suggested_boost:.1f}x")
    
    if result['overall']['max'] < 0.3:
        result['diagnostics'].append(f"LOW CONTRAST: Max intensity {result['overall']['max']:.3f}")
        result['diagnostics'].append("Suggested gamma: 0.5-0.7")
    
    if 'dark_pixel_fraction' in result and result['dark_pixel_fraction'] > 0.5:
        result['diagnostics'].append(f"Many dark pixels: {result['dark_pixel_fraction']*100:.1f}%")
    
    return result


def analyze_bundle(bundle_path: Path) -> dict:
    """Analyze all data for a bundle."""
    bem_out = bundle_path / "bem_out"
    
    result = {
        'bundle': bundle_path.name,
        'path': str(bundle_path)
    }
    
    # Check distribution
    dist_json = bundle_path / "distribution.json"
    if dist_json.exists():
        with open(dist_json) as f:
            dist = json.load(f)
        result['n_fibers'] = len(dist.get('fibers', []))
    
    # Analyze NPZ files
    npz_files = [
        ('multi_interference', bem_out / "interference_multi_fiber.npz"),
    ]
    
    result['npz_data'] = {}
    for name, path in npz_files:
        if path.exists():
            result['npz_data'][name] = analyze_npz(path)
    
    # Analyze textures
    maps_dir = bem_out / "interference_maps"
    if maps_dir.exists():
        textures = list(maps_dir.glob("rgb_*.png"))
        result['textures'] = {}
        for tex in textures:
            result['textures'][tex.name] = analyze_texture(tex)
    
    return result


# ==============================================================================
#  PREPROCESSING FUNCTIONS  
# ==============================================================================
def wavelength_to_rgb_approx(wl_nm):
    """Simple wavelength to RGB approximation."""
    if wl_nm < 380:
        return (0.5, 0, 0.5)
    elif wl_nm < 440:
        t = (wl_nm - 380) / (440 - 380)
        return (0.5 - 0.5*t, 0, 0.5 + 0.5*t)
    elif wl_nm < 490:
        t = (wl_nm - 440) / (490 - 440)
        return (0, t, 1)
    elif wl_nm < 510:
        t = (wl_nm - 490) / (510 - 490)
        return (0, 1, 1-t)
    elif wl_nm < 580:
        t = (wl_nm - 510) / (580 - 510)
        return (t, 1, 0)
    elif wl_nm < 645:
        t = (wl_nm - 580) / (645 - 580)
        return (1, 1-t, 0)
    elif wl_nm < 780:
        t = (wl_nm - 645) / (780 - 645)
        return (1-0.5*t, 0, 0)
    else:
        return (0.5, 0, 0)


def spectral_to_rgb_weighted(wavelengths, intensities):
    """
    Convert spectral intensity to RGB using weighted sum.
    
    Args:
        wavelengths: (n_wl,) array in nm
        intensities: (n_wl, n_phi) array
        
    Returns:
        (n_phi, 3) RGB array
    """
    n_phi = intensities.shape[1]
    rgb = np.zeros((n_phi, 3), dtype=np.float32)
    
    for i, wl in enumerate(wavelengths):
        r, g, b = wavelength_to_rgb_approx(wl)
        rgb[:, 0] += intensities[i, :] * r
        rgb[:, 1] += intensities[i, :] * g
        rgb[:, 2] += intensities[i, :] * b
    
    # Normalize
    if rgb.max() > 0:
        rgb = rgb / rgb.max()
    
    return rgb


def preprocess_bundle(
    bundle_path: Path,
    single_fiber_path: Path,
    theta_i: float = 0.0,
    phi_i: float = 0.0,
    gamma: float = 0.7,
    color_boost: float = 3.0,
    envelope_boost: float = 2.0,
    resolution: int = 2048,
    force: bool = False
) -> Path:
    """
    Preprocess bundle data into render-ready texture.
    
    Steps:
    1. Load single-fiber envelope
    2. Load multi-fiber interference
    3. Combine with proper normalization
    4. Apply gamma and boost
    5. Save as PNG
    """
    print(f"\n{'='*60}")
    print(f"PREPROCESSING: {bundle_path.name}")
    print(f"{'='*60}")
    
    output_dir = bundle_path / "render_textures"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / f"baked_ti{theta_i:.0f}_pi{phi_i:.0f}.png"
    
    if output_path.exists() and not force:
        print(f"  Output exists: {output_path.name} (use --force to overwrite)")
        return output_path
    
    # Load single-fiber envelope
    single_npz = single_fiber_path / "bem_out" / "interference_single_fiber.npz"
    envelope = None
    
    if single_npz.exists():
        print(f"  Loading single fiber: {single_npz.name}")
        data = np.load(single_npz, allow_pickle=True)
        int_p = data['interference_p']
        int_s = data['interference_s']
        
        # Average to get envelope
        envelope = np.mean((int_p + int_s) / 2.0, axis=(0, 1, 2))
        envelope = envelope / (envelope.max() + 1e-10)
        print(f"    Envelope: {len(envelope)} samples")
    else:
        print(f"  WARNING: No single fiber data")
    
    # Load multi-fiber interference
    multi_npz = bundle_path / "bem_out" / "interference_multi_fiber.npz"
    colors = None
    
    if multi_npz.exists():
        print(f"  Loading multi fiber: {multi_npz.name}")
        data = np.load(multi_npz, allow_pickle=True)
        int_p = data['interference_p']
        int_s = data['interference_s']
        wavelengths = data['wavelengths_nm']
        
        # Get spectral pattern for specific incident angle
        # Shape: (n_wl, n_phi_i, n_theta_i, n_phi_scat)
        intensity = (int_p + int_s) / 2.0
        
        # Use first incident angle
        spectral = intensity[:, 0, 0, :]  # (n_wl, n_phi_scat)
        
        # Convert to RGB
        colors = spectral_to_rgb_weighted(wavelengths, spectral)
        print(f"    Colors: {colors.shape}")
        print(f"    Wavelengths: {wavelengths.min():.0f}-{wavelengths.max():.0f} nm")
    else:
        print(f"  WARNING: No multi fiber data")
    
    # Try existing RGB texture as fallback
    rgb_texture_path = bundle_path / "bem_out" / "interference_maps" / f"rgb_ti{theta_i:.0f}_pi{phi_i:.0f}.png"
    
    if colors is None and rgb_texture_path.exists():
        print(f"  Using existing RGB texture: {rgb_texture_path.name}")
        img = Image.open(rgb_texture_path)
        arr = np.array(img).astype(np.float32) / 255.0
        mid_row = arr.shape[0] // 2
        colors = arr[mid_row, :, :]  # (n_phi, 3)
    
    # Build output texture
    tex_width = resolution
    tex_height = resolution // 4
    
    print(f"\n  Building texture: {tex_width}x{tex_height}")
    
    baked = np.ones((tex_height, tex_width, 3), dtype=np.float32) * 0.5
    
    if colors is not None:
        # Resample colors to target width
        n_src = colors.shape[0]
        indices = np.linspace(0, n_src - 1, tex_width).astype(int)
        color_row = colors[indices, :]
        
        # Apply envelope if available
        if envelope is not None:
            env_indices = np.linspace(0, len(envelope) - 1, tex_width).astype(int)
            env_row = envelope[env_indices]
            
            # Boost envelope
            env_row = np.clip(env_row * envelope_boost, 0, 1)
            
            # Apply envelope to colors
            for c in range(3):
                color_row[:, c] *= env_row
        
        # Apply gamma (brightens dark values)
        color_row = np.power(np.clip(color_row, 0, 1), gamma)
        
        # Boost colors
        color_row = np.clip(color_row * color_boost, 0, 1)
        
        # Fill texture
        for row in range(tex_height):
            baked[row, :, :] = color_row
    else:
        print("  WARNING: No color data, creating gradient")
        for col in range(tex_width):
            t = col / tex_width
            r = np.sin(t * 2 * np.pi) * 0.5 + 0.5
            g = np.sin(t * 2 * np.pi + 2.094) * 0.5 + 0.5
            b = np.sin(t * 2 * np.pi + 4.189) * 0.5 + 0.5
            for row in range(tex_height):
                baked[row, col, :] = [r, g, b]
    
    # Save
    baked_8bit = (np.clip(baked, 0, 1) * 255).astype(np.uint8)
    img = Image.fromarray(baked_8bit, mode='RGB')
    img.save(output_path)
    
    print(f"\n  Saved: {output_path}")
    print(f"  Settings: gamma={gamma}, color_boost={color_boost}, envelope_boost={envelope_boost}")
    
    # Statistics
    print(f"  Output stats:")
    print(f"    Min: {baked.min():.4f}")
    print(f"    Max: {baked.max():.4f}")
    print(f"    Mean: {baked.mean():.4f}")
    
    return output_path


# ==============================================================================
#  MAIN
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description='Interference Texture Preprocessor')
    
    parser.add_argument('--base-dir', type=str, default=None,
                       help='Base directory for distributions')
    parser.add_argument('--analyze', type=str, nargs='*',
                       help='Analyze bundle(s)')
    parser.add_argument('--preprocess', type=str, nargs='*',
                       help='Preprocess bundle(s)')
    parser.add_argument('--preprocess-all', action='store_true',
                       help='Preprocess all bundles')
    
    # Preprocessing parameters
    parser.add_argument('--theta_i', type=float, default=0.0)
    parser.add_argument('--phi_i', type=float, default=0.0)
    parser.add_argument('--gamma', type=float, default=0.7,
                       help='Gamma correction (lower = brighter darks)')
    parser.add_argument('--color-boost', type=float, default=3.0,
                       help='Color intensity multiplier')
    parser.add_argument('--envelope-boost', type=float, default=2.0,
                       help='Envelope intensity multiplier')
    parser.add_argument('--resolution', type=int, default=2048)
    parser.add_argument('--force', action='store_true',
                       help='Overwrite existing outputs')
    
    args = parser.parse_args()
    
    # Find base directory
    if args.base_dir:
        base_dir = Path(args.base_dir)
    else:
        candidates = [
            Path(r"C:\Users\Joel\Dropbox\Code\Wave Based Multi Scale Materials\sim_io\shape_distributions\yarn_distribution"),
            Path("./sim_io/shape_distributions/yarn_distribution"),
        ]
        base_dir = None
        for c in candidates:
            if c.exists():
                base_dir = c
                break
        
        if base_dir is None:
            print("ERROR: Could not find base directory")
            return
    
    print(f"Base directory: {base_dir}")
    
    single_path = base_dir / "single"
    multi_dir = base_dir / "multi"
    
    # Analyze mode
    if args.analyze is not None:
        bundles = args.analyze if args.analyze else [d.name for d in multi_dir.iterdir() if d.is_dir()]
        
        for name in bundles:
            bundle_path = multi_dir / name
            if not bundle_path.exists():
                print(f"Bundle not found: {name}")
                continue
            
            result = analyze_bundle(bundle_path)
            
            print(f"\n{'='*60}")
            print(f"ANALYSIS: {name}")
            print(f"{'='*60}")
            print(json.dumps(result, indent=2, default=str))
    
    # Preprocess mode
    if args.preprocess is not None or args.preprocess_all:
        if args.preprocess_all:
            bundles = [d.name for d in multi_dir.iterdir() if d.is_dir()]
        else:
            bundles = args.preprocess
        
        for name in bundles:
            bundle_path = multi_dir / name
            if not bundle_path.exists():
                print(f"Bundle not found: {name}")
                continue
            
            preprocess_bundle(
                bundle_path=bundle_path,
                single_fiber_path=single_path,
                theta_i=args.theta_i,
                phi_i=args.phi_i,
                gamma=args.gamma,
                color_boost=args.color_boost,
                envelope_boost=args.envelope_boost,
                resolution=args.resolution,
                force=args.force
            )


if __name__ == "__main__":
    main()
