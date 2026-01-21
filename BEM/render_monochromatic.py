"""
Render with proper wavelength separation for interference visualization

Renders separate wavelength bands and composites to RGB.
This preserves the wavelength-dependent interference patterns that
get washed out when Mitsuba averages its 4 spectral samples.
"""
import mitsuba as mi
import drjit as dr
import numpy as np
from pathlib import Path
import sys
import json

SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR))

# CIE 1931 Color Matching Functions (analytical Gaussian approximation)
def cie_color_matching_function(wavelength_nm: float) -> tuple:
    """
    CIE 1931 2° Standard Observer color matching functions.
    Returns (x_bar, y_bar, z_bar) for given wavelength.
    
    Uses analytical Gaussian approximations for fast computation.
    """
    def gaussian(x, alpha, mu, sigma1, sigma2):
        sigma = sigma1 if x < mu else sigma2
        t = (x - mu) / sigma
        return alpha * np.exp(-(t * t) / 2)
    
    wl = wavelength_nm
    
    # CIE X color matching (red-ish, peaks ~600nm and ~440nm)
    x_bar = (gaussian(wl, 1.056, 599.8, 37.9, 31.0) +
             gaussian(wl, 0.362, 442.0, 16.0, 26.7) +
             gaussian(wl, -0.065, 501.1, 20.4, 26.2))
    
    # CIE Y color matching (green-ish, peaks ~555nm) - also luminance
    y_bar = (gaussian(wl, 0.821, 568.8, 46.9, 40.5) +
             gaussian(wl, 0.286, 530.9, 16.3, 31.1))
    
    # CIE Z color matching (blue-ish, peaks ~445nm)
    z_bar = (gaussian(wl, 1.217, 437.0, 11.8, 36.0) +
             gaussian(wl, 0.681, 459.0, 26.2, 80.0))
    
    return (x_bar, y_bar, z_bar)


def xyz_to_srgb(X: float, Y: float, Z: float) -> tuple:
    """
    Convert CIE XYZ to sRGB with proper gamma correction.
    Uses sRGB/Rec.709 primaries with D65 white point.
    
    Returns: (r, g, b) in [0, 1] range
    """
    # XYZ to linear RGB transformation matrix (sRGB primaries)
    r_linear = 3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z
    g_linear = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z
    b_linear = 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z
    
    # sRGB gamma correction (inverse EOTF)
    def srgb_gamma(c):
        c = np.clip(c, 0, 1)
        if isinstance(c, np.ndarray):
            return np.where(c <= 0.0031308, 12.92 * c, 1.055 * (c ** (1.0/2.4)) - 0.055)
        else:
            return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0/2.4)) - 0.055
    
    return (srgb_gamma(r_linear), srgb_gamma(g_linear), srgb_gamma(b_linear))


# Spectral sampling for proper color integration
# Multiple resolution options for speed vs accuracy tradeoff

# ULTRA HIGH RESOLUTION (maximum color accuracy, very slow)
SPECTRAL_WAVELENGTHS_ULTRA = np.arange(400, 701, 5)  # 61 wavelengths, 5nm spacing

# HIGH RESOLUTION (excellent color accuracy, slow)
SPECTRAL_WAVELENGTHS_HIGH = np.arange(400, 701, 10)  # 31 wavelengths, 10nm spacing

# MEDIUM RESOLUTION (good balance) - DEFAULT
SPECTRAL_WAVELENGTHS_MEDIUM = np.array([
    400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700
])  # 16 wavelengths, ~20nm spacing

# LOW RESOLUTION (faster, acceptable quality)
SPECTRAL_WAVELENGTHS_LOW = np.array([
    400, 450, 500, 550, 600, 650, 700
])  # 7 wavelengths, 50nm spacing

# MINIMAL (very fast, rough approximation)
SPECTRAL_WAVELENGTHS_MINIMAL = np.array([
    450, 550, 650
])  # 3 wavelengths (R/G/B primaries)

# Resolution presets
SPECTRAL_RESOLUTIONS = {
    'ultra': SPECTRAL_WAVELENGTHS_ULTRA,
    'high': SPECTRAL_WAVELENGTHS_HIGH,
    'medium': SPECTRAL_WAVELENGTHS_MEDIUM,
    'low': SPECTRAL_WAVELENGTHS_LOW,
    'minimal': SPECTRAL_WAVELENGTHS_MINIMAL
}

# Default spectral sampling (medium resolution)
SPECTRAL_WAVELENGTHS_NM = SPECTRAL_WAVELENGTHS_MEDIUM

# RGB wavelengths (nm) - for legacy simplified mode
WL_BLUE = 450.0
WL_GREEN = 550.0
WL_RED = 650.0

# Auto-discover available bundles from sim_io/shape_distributions/yarn_distribution
def discover_bundles(include_single: bool = False, include_ply: bool = False, include_yarn: bool = False):
    """Discover all available bundles in yarn_distribution
    
    Args:
        include_single: Include single-fiber distributions
        include_ply: Include ply-level distributions
        include_yarn: Include yarn-level distributions
    
    Returns:
        List of (bundle_type, bundle_name) tuples
    """
    # Use sim_io path structure (sibling to BEM folder)
    yarn_dist = SCRIPT_DIR.parent / "sim_io" / "shape_distributions" / "yarn_distribution"
    if not yarn_dist.exists():
        # Fallback to legacy BEM/data path
        yarn_dist = SCRIPT_DIR / "data" / "yarn_distribution"
        if not yarn_dist.exists():
            return []
    
    bundles = []
    
    # Check single fiber (usually only one)
    if include_single:
        single_dir = yarn_dist / "single"
        if single_dir.exists() and (single_dir / "distribution.json").exists():
            bundles.append(('single', 'default'))
    
    # Check multi directory (always included by default)
    multi_dir = yarn_dist / "multi"
    if multi_dir.exists():
        for bundle_dir in sorted(multi_dir.iterdir()):
            if bundle_dir.is_dir():
                if (bundle_dir / "distribution.json").exists():
                    bundles.append(('multi', bundle_dir.name))
    
    # Check ply directory
    if include_ply:
        ply_dir = yarn_dist / "ply"
        if ply_dir.exists():
            # Check if distribution.json is directly in ply/
            if (ply_dir / "distribution.json").exists():
                bundles.append(('ply', 'default'))
            # Also check subdirectories
            for ply_subdir in sorted(ply_dir.iterdir()):
                if ply_subdir.is_dir() and (ply_subdir / "distribution.json").exists():
                    bundles.append(('ply', ply_subdir.name))
    
    # Check yarn directory
    if include_yarn:
        yarn_dir = yarn_dist / "yarn"
        if yarn_dir.exists():
            # Check if distribution.json is directly in yarn/
            if (yarn_dir / "distribution.json").exists():
                bundles.append(('yarn', 'default'))
            # Also check subdirectories
            for yarn_subdir in sorted(yarn_dir.iterdir()):
                if yarn_subdir.is_dir() and (yarn_subdir / "distribution.json").exists():
                    bundles.append(('yarn', yarn_subdir.name))
    
    return bundles

DEFAULT_BUNDLES = ['linear7', 'linear14', 'hex7', 'hex19']

def render_monochromatic_band(bundle_name: str, wavelength_nm: float, spp: int = 64, bundle_type: str = 'multi', camera_angle: int = 0, spp_per_batch: int = 512):
    """
    Render at a specific wavelength.
    
    Strategy: Modify the BCSDF to always use the specified wavelength
    instead of sampling from si.wavelengths.
    
    Args:
        bundle_name: Name of the bundle
        wavelength_nm: Wavelength to render (nm)
        spp: Samples per pixel (total)
        bundle_type: Type of bundle - 'multi', 'ply', or 'yarn'
        camera_angle: Camera rotation angle in degrees (0, 45, 90, etc.)
        spp_per_batch: Samples per batch (for memory management)
    """
    mi.set_variant('cuda_ad_spectral_polarized')
    
    # Load distribution from sim_io path structure
    bem_data = SCRIPT_DIR.parent / "sim_io" / "shape_distributions" / "yarn_distribution"
    if not bem_data.exists():
        # Fallback to legacy BEM/data path
        bem_data = SCRIPT_DIR / "data" / "yarn_distribution"
    
    # Handle 'default' name for top-level distributions (yarn/distribution.json, ply/distribution.json)
    if bundle_name == 'default':
        dist_path = bem_data / bundle_type / "distribution.json"
    else:
        dist_path = bem_data / bundle_type / bundle_name / "distribution.json"
    
    if not dist_path.exists():
        raise FileNotFoundError(f"Distribution not found: {dist_path}")
    
    with open(dist_path) as f:
        dist_data = json.load(f)
    
    fibers = dist_data['fibers']
    fiber_radius = dist_data.get('fiber_radius_um', 1.0)
    n_fibers = len(fibers)
    
    # Debug: Confirm geometry is loaded correctly for this bundle
    layout_type = dist_data.get('layout', 'unknown')
    print(f"  Loaded geometry: {n_fibers} fibers, layout={layout_type}, from {dist_path.name}")
    
    # Calculate array bounds
    x_coords = [f['x'] for f in fibers]
    y_coords = [f['y'] for f in fibers]
    
    x_min, x_max = min(x_coords) - fiber_radius, max(x_coords) + fiber_radius
    y_min, y_max = min(y_coords) - fiber_radius, max(y_coords) + fiber_radius
    
    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2
    cz = 0
    
    array_width = x_max - x_min
    fiber_length = 200.0
    
    # Camera setup - yarn needs tighter framing
    fov = 45.0
    fov_rad = np.deg2rad(fov)
    
    # Yarn scale adjustment: zoom in 3x closer for better framing
    scale_factor = 0.33 if bundle_type == 'yarn' else 1.2
    frame_size = max(array_width, fiber_length) * scale_factor
    cam_dist = (frame_size / 2) / np.tan(fov_rad / 2)
    cam_dist = min(cam_dist, 50.0)
    
    cam_tilt_deg = 30.0
    cam_tilt_rad = np.deg2rad(cam_tilt_deg)
    
    # Apply camera rotation angle (for multi-view rendering)
    cam_angle_rad = np.deg2rad(camera_angle)
    cam_x = cx + cam_dist * np.sin(cam_angle_rad) * np.cos(cam_tilt_rad)
    cam_y = cy - cam_dist * np.cos(cam_angle_rad) * np.cos(cam_tilt_rad)
    cam_z = cz + cam_dist * np.sin(cam_tilt_rad)
    cam_pos = [cam_x, cam_y, cam_z]
    target = [cx, cy, cz]
    
    # Light setup - offset from camera angle for oblique illumination
    # Oblique angles maximize angle-dependent interference effects
    light_dist = cam_dist * 2.5  # Farther light for better angle coverage
    light_offset_deg = 45.0  # Light offset from camera for oblique illumination
    light_angle = camera_angle + light_offset_deg
    light_angle_rad = np.deg2rad(light_angle)
    light_tilt_deg = 25.0  # Elevated for grazing angles that enhance interference
    light_tilt_rad = np.deg2rad(light_tilt_deg)
    light_x = cx + light_dist * np.sin(light_angle_rad) * np.cos(light_tilt_rad)
    light_y = cy - light_dist * np.cos(light_angle_rad) * np.cos(light_tilt_rad)
    light_z = cz + light_dist * np.sin(light_tilt_rad)
    light_pos = [light_x, light_y, light_z]
    
    # Build scene
    scene_dict = {
        'type': 'scene',
        'integrator': {
            'type': 'path',
            'max_depth': 32,
        },
        'sensor': {
            'type': 'perspective',
            'fov': fov,
            'to_world': mi.ScalarTransform4f.look_at(origin=cam_pos, target=target, up=[0, 0, 1]),
            'sampler': {'type': 'independent', 'sample_count': spp},
            'film': {
                'type': 'hdrfilm',
                'width': 2048,
                'height': 2048,
            }
        },
        'main_light': {
            'type': 'spot',
            'to_world': mi.ScalarTransform4f.look_at(origin=light_pos, target=target, up=[0, 0, 1]),
            'intensity': {'type': 'uniform', 'value': 25000.0},  # Optimized for iridescence
            'cutoff_angle': 15.0,   # Wider angle for better color gradients
            'beam_width': 10.0      # Smooth falloff
        },
        'env_light': {
            'type': 'constant',
            'radiance': {'type': 'uniform', 'value': 0.001}
        },
    }
    
    # Configure BCSDF - use NEW data structure
    # Single fiber LUT in single/bem_out/bcsdf_render_lut.npz
    # Multi-fiber bundles use single LUT + interference texture from multi/<bundle>/bem_out/
    from config import RenderConfig
    bem_out = "bem_out"  # BEM output subdirectory
    
    # Always use single fiber LUT (renamed to bcsdf_render_lut.npz)
    single_lut = bem_data / "single" / bem_out / "bcsdf_render_lut.npz"
    if not single_lut.exists():
        # Fallback to legacy name
        single_lut = bem_data / "single" / bem_out / "fiber_bsdf.npz"
    
    if single_lut.exists():
        RenderConfig.LUT_PATH = str(single_lut)
        print(f"  Using single-fiber LUT: {single_lut}")
    else:
        raise FileNotFoundError(f"Single fiber LUT not found at {single_lut}")
    
    # Set interference texture path for multi-fiber bundles
    if bundle_type == 'multi' and bundle_name != 'default':
        interference_path = bem_data / bundle_type / bundle_name / bem_out / "interference_multi_fiber.npz"
        single_interference_path = bem_data / "single" / bem_out / "interference_single_fiber.npz"
        
        RenderConfig.INTERFERENCE_TEXTURE_PATH = str(interference_path)
        RenderConfig.SINGLE_INTERFERENCE_TEXTURE_PATH = str(single_interference_path)
        RenderConfig.DISTRIBUTION_PATH = str(bem_data / bundle_type / bundle_name / "distribution.json")
        print(f"  Multi-fiber interference: {interference_path.name}")
    
    RenderConfig.INTERFERENCE_MODE = 'texture'
    RenderConfig.INTERFERENCE_BUNDLE = bundle_name
    RenderConfig.INTERFERENCE_BUNDLE_TYPE = bundle_type
    RenderConfig.FORCE_WAVELENGTH_NM = wavelength_nm
    
    from render import XiaPolarizedBSDF
    scene_dict['mat_single'] = {'type': 'xia_wave', 'mode': 'single'}
    
    # Create fiber curves
    import tempfile
    curves_file = tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False)
    half_len = fiber_length / 2
    
    for fiber in fibers:
        x, y = fiber['x'], fiber['y']
        r = fiber_radius * fiber.get('scale', 1.0)
        curves_file.write(f"{x} {y} {-half_len} {r}\n")
        curves_file.write(f"{x} {y} {half_len} {r}\n\n")
    
    curves_file.close()
    
    scene_dict['fibers'] = {
        'type': 'linearcurve',
        'filename': curves_file.name,
        'bsdf': {'type': 'ref', 'id': 'mat_single'}
    }
    
    # Batch rendering to manage GPU memory
    scene = mi.load_dict(scene_dict)
    
    # Calculate number of batches
    num_batches = max(1, (spp + spp_per_batch - 1) // spp_per_batch)
    spp_this_batch = min(spp, spp_per_batch)
    remaining_spp = spp
    
    accumulated_img = None
    
    for batch_idx in range(num_batches):
        batch_spp = min(remaining_spp, spp_per_batch)
        if batch_idx > 0:
            print(f"    Batch {batch_idx + 1}/{num_batches} ({batch_spp} SPP)...")
        
        img = mi.render(scene, spp=batch_spp)
        img_np = np.array(img)
        
        # Accumulate weighted average
        if accumulated_img is None:
            accumulated_img = img_np * batch_spp
        else:
            accumulated_img += img_np * batch_spp
        
        remaining_spp -= batch_spp
    
    # Average accumulated samples
    accumulated_img /= spp
    
    # Clean up NaN and inf values immediately after rendering
    accumulated_img = np.nan_to_num(accumulated_img, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Clamp extreme values before extraction (prevent overflow in downstream processing)
    # Values above 1000 are likely numerical errors or extreme specular highlights
    accumulated_img = np.clip(accumulated_img, 0.0, 1000.0)
    
    # Extract luminance (average of RGB channels from spectral conversion)
    if len(accumulated_img.shape) == 3:
        luminance = np.mean(accumulated_img, axis=2)
    else:
        luminance = accumulated_img
    
    # Final NaN cleanup and reasonable clamp
    luminance = np.nan_to_num(luminance, nan=0.0, posinf=0.0, neginf=0.0)
    luminance = np.clip(luminance, 0.0, 1000.0)
    
    return luminance


def render_rgb_composite(bundle_name: str, output_path: Path, spp: int = 64, bundle_type: str = 'multi', camera_angle: int = 0, spp_per_batch: int = 512, use_spectral_integration: bool = True):
    """Render with proper spectral to RGB conversion
    
    Args:
        bundle_name: Name of the bundle
        output_path: Path to save the composite image
        spp: Samples per pixel per wavelength
        bundle_type: Type of bundle - 'multi', 'ply', or 'yarn'
        camera_angle: Camera rotation angle in degrees
        spp_per_batch: Samples per batch (for GPU memory management)
        use_spectral_integration: If True, use full spectral integration with CIE color matching.
                                 If False, use simplified 3-wavelength mode (faster but less accurate)
    """
    
    angle_label = f" @ {camera_angle}°" if camera_angle != 0 else ""
    print(f"\n{'='*70}")
    print(f"RENDERING: {bundle_type}/{bundle_name}{angle_label}")
    mode_str = "Full Spectral Integration (CIE 1931)" if use_spectral_integration else "3-Wavelength Simplified"
    print(f"Mode: {mode_str}")
    print(f"{'='*70}")
    
    if use_spectral_integration:
        # === PROPER SPECTRAL TO RGB CONVERSION ===
        # Render at multiple wavelengths across visible spectrum
        # and integrate using CIE 1931 color matching functions
        
        wavelengths = SPECTRAL_WAVELENGTHS_NM
        n_wavelengths = len(wavelengths)
        
        num_batches = max(1, (spp + spp_per_batch - 1) // spp_per_batch)
        print(f"  Wavelengths: {n_wavelengths} ({wavelengths[0]:.0f}-{wavelengths[-1]:.0f}nm, Δλ={wavelengths[1]-wavelengths[0]:.0f}nm)")
        print(f"  SPP per wavelength: {spp} ({num_batches} batches)")
        print(f"  Total renders: {n_wavelengths}")
        
        # Initialize XYZ accumulators
        X_image = None
        Y_image = None
        Z_image = None
        
        # Render each wavelength and accumulate XYZ values
        for i, wl in enumerate(wavelengths):
            print(f"  [{i+1}/{n_wavelengths}] Rendering λ={wl:.0f}nm...", end=" ")
            
            # Render monochromatic image (intensity/luminance)
            intensity = render_monochromatic_band(bundle_name, wl, spp, bundle_type, camera_angle, spp_per_batch)
            
            # Clean up any NaN/inf values from render
            intensity = np.nan_to_num(intensity, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Get CIE color matching values for this wavelength
            x_bar, y_bar, z_bar = cie_color_matching_function(wl)
            
            print(f"CIE: x̄={x_bar:.3f}, ȳ={y_bar:.3f}, z̄={z_bar:.3f}")
            
            # Weight by wavelength interval for integration (rectangular rule)
            # Δλ is constant for uniform sampling
            delta_lambda = wavelengths[1] - wavelengths[0] if len(wavelengths) > 1 else 1.0
            
            # Accumulate XYZ tristimulus values
            if X_image is None:
                X_image = intensity * x_bar * delta_lambda
                Y_image = intensity * y_bar * delta_lambda
                Z_image = intensity * z_bar * delta_lambda
            else:
                X_image += intensity * x_bar * delta_lambda
                Y_image += intensity * y_bar * delta_lambda
                Z_image += intensity * z_bar * delta_lambda
        
        # Final NaN cleanup before statistics
        X_image = np.nan_to_num(X_image, nan=0.0, posinf=0.0, neginf=0.0)
        Y_image = np.nan_to_num(Y_image, nan=0.0, posinf=0.0, neginf=0.0)
        Z_image = np.nan_to_num(Z_image, nan=0.0, posinf=0.0, neginf=0.0)
        
        # AGGRESSIVE firefly/outlier clamping before statistics
        # Clip extreme values that break tonemapping (likely from BSDF errors)
        valid_Y = Y_image[Y_image > 0]
        if len(valid_Y) > 100:  # Need sufficient samples for percentile
            p95 = np.percentile(valid_Y, 95.0)
            p999 = np.percentile(valid_Y, 99.9)
            # Use tighter bounds: allow 10x the 95th percentile instead of 100x
            max_reasonable = max(p95 * 10, p999)
            X_image = np.clip(X_image, 0, max_reasonable * 1.5)
            Y_image = np.clip(Y_image, 0, max_reasonable)
            Z_image = np.clip(Z_image, 0, max_reasonable * 1.5)
            print(f"  Clamped extreme values: p95={p95:.2e}, max_reasonable={max_reasonable:.2e}")
        elif len(valid_Y) > 0:
            # Not enough samples for percentile - use simple max clamp
            max_val = np.max(valid_Y)
            max_reasonable = min(max_val, 100.0)  # Cap at 100 for safety
            X_image = np.clip(X_image, 0, max_reasonable * 1.5)
            Y_image = np.clip(Y_image, 0, max_reasonable)
            Z_image = np.clip(Z_image, 0, max_reasonable * 1.5)
            print(f"  Clamped to max_reasonable={max_reasonable:.2e} (few samples)")
        
        print(f"\n  XYZ integration complete")
        print(f"    X: min={X_image.min():.4f}, max={X_image.max():.4f}, mean={X_image.mean():.4f}")
        print(f"    Y: min={Y_image.min():.4f}, max={Y_image.max():.4f}, mean={Y_image.mean():.4f}")
        print(f"    Z: min={Z_image.min():.4f}, max={Z_image.max():.4f}, mean={Z_image.mean():.4f}")
        
        # Convert XYZ to sRGB using vectorized operations (much faster than pixel-by-pixel)
        height, width = X_image.shape
        print(f"  Converting XYZ to sRGB ({height}x{width} pixels)...")
        
        # XYZ to linear RGB transformation matrix (sRGB primaries with D65 white point)
        r_linear = 3.2404542 * X_image - 1.5371385 * Y_image - 0.4985314 * Z_image
        g_linear = -0.9692660 * X_image + 1.8760108 * Y_image + 0.0415560 * Z_image
        b_linear = 0.0556434 * X_image - 0.2040259 * Y_image + 1.0572252 * Z_image
        
        # sRGB gamma correction (inverse EOTF) - vectorized
        def srgb_gamma_vec(c):
            c = np.clip(c, 0, 1)
            return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0/2.4) - 0.055)
        
        rgb = np.stack([
            srgb_gamma_vec(r_linear),
            srgb_gamma_vec(g_linear),
            srgb_gamma_vec(b_linear)
        ], axis=2).astype(np.float32)
        
        print(f"  XYZ→sRGB conversion complete")
        
    else:
        # === SIMPLIFIED 3-WAVELENGTH MODE (Legacy) ===
        # Faster but less accurate - direct wavelength to RGB channel mapping
        
        num_batches = max(1, (spp + spp_per_batch - 1) // spp_per_batch)
        print(f"  SPP per band: {spp} ({num_batches} batches of {spp_per_batch} SPP)")
        
        # Render each band
        print(f"  Rendering RED band ({WL_RED}nm)...")
        R = render_monochromatic_band(bundle_name, WL_RED, spp, bundle_type, camera_angle, spp_per_batch)
        
        print(f"  Rendering GREEN band ({WL_GREEN}nm)...")
        G = render_monochromatic_band(bundle_name, WL_GREEN, spp, bundle_type, camera_angle, spp_per_batch)
        
        print(f"  Rendering BLUE band ({WL_BLUE}nm)...")
        B = render_monochromatic_band(bundle_name, WL_BLUE, spp, bundle_type, camera_angle, spp_per_batch)
        
        # Stack into RGB
        rgb = np.stack([R, G, B], axis=2)
    
    # Handle NaN and inf values
    rgb = np.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0)
    
    print(f"  RGB stats: min={rgb.min():.4f}, max={rgb.max():.4f}, mean={rgb.mean():.4f}")
    
    # Check if image is all black/zero
    if rgb.max() == 0:
        print(f"  ⚠️  WARNING: Image is all black (zero values)! Saving anyway...")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        from PIL import Image
        img_8bit = (rgb * 255).astype(np.uint8)
        Image.fromarray(img_8bit).save(output_path)
        print(f"  💾 Saved (black image): {output_path}")
        return
    
    # Robust tonemap with outlier rejection
    # Remove extreme outliers before computing percentiles
    valid_pixels = rgb[rgb > 0]
    if len(valid_pixels) > 0:
        # Use 99.9th percentile to ignore fireflies
        p999 = np.percentile(valid_pixels, 99.9)
        p99 = np.percentile(valid_pixels, 99)
        p50 = np.percentile(valid_pixels, 50)
        
        print(f"  Percentiles: p50={p50:.4f}, p99={p99:.4f}, p99.9={p999:.4f}")
        
        # Clamp extreme outliers before tonemapping
        rgb = np.clip(rgb, 0, p999 * 2)
        
        # Exposure to bring p99 to ~0.8 after Reinhard
        exposure = 4.0 / max(p99, 1e-6)
    else:
        exposure = 1.0
    
    print(f"  Using exposure: {exposure:.6f}")
    
    rgb = rgb * exposure
    rgb = rgb / (1.0 + rgb)  # Reinhard
    rgb = np.power(np.clip(rgb, 0, 1), 1.0/2.2)  # Gamma
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    img_8bit = (rgb * 255).astype(np.uint8)
    Image.fromarray(img_8bit).save(output_path)
    print(f"  💾 Saved: {output_path}")
    print(f"     Final image: {img_8bit.shape[1]}×{img_8bit.shape[0]} pixels")


def render_all_bundles(bundles: list = None, spp: int = 768, spp_per_batch: int = 512, output_root: Path = None, use_spectral_integration: bool = True, spectral_resolution: str = 'medium', include_single: bool = False, include_ply: bool = False, include_yarn: bool = False):
    """
    Render all specified bundles with wavelength separation.
    
    Args:
        bundles: List of (bundle_type, bundle_name) tuples or None to auto-discover
        spp: Samples per pixel per wavelength
        spp_per_batch: Samples per batch for memory management
        output_root: Output directory override
        use_spectral_integration: Use full spectral integration (True) or simplified 3-wavelength (False)
        spectral_resolution: Resolution preset ('ultra', 'high', 'medium', 'low', 'minimal')
        include_single: Include single-fiber distributions (default: False)
        include_ply: Include ply-level distributions (default: False)
        include_yarn: Include yarn-level distributions (default: False)
    """
    from datetime import datetime
    
    # Set spectral wavelengths based on resolution
    global SPECTRAL_WAVELENGTHS_NM
    if spectral_resolution in SPECTRAL_RESOLUTIONS:
        SPECTRAL_WAVELENGTHS_NM = SPECTRAL_RESOLUTIONS[spectral_resolution]
        print(f"Using spectral resolution: {spectral_resolution} ({len(SPECTRAL_WAVELENGTHS_NM)} wavelengths)")
    else:
        print(f"Warning: Unknown resolution '{spectral_resolution}', using medium")
        SPECTRAL_WAVELENGTHS_NM = SPECTRAL_WAVELENGTHS_MEDIUM
    
    # Auto-discover all available bundles if not specified
    if bundles is None:
        discovered = discover_bundles(include_single=include_single, include_ply=include_ply, include_yarn=include_yarn)
        if discovered:
            bundles = discovered
            print(f"Auto-discovered {len(bundles)} bundles (multi-fiber only by default)")
            for bundle_type, bundle_name in bundles:
                print(f"  - {bundle_type}/{bundle_name}")
        else:
            print(f"ERROR: No bundles found in sim_io/shape_distributions/yarn_distribution/")
            print(f"  Searched: multi{'/' if not include_single else ' (skipped), single/'}")
            print(f"  Ensure bundle directories contain distribution.json")
            return []
    
    # Use bundle-specific output directories (same as render.py)
    # Each bundle saves to its own renders/ subdirectory
    yarn_dist = SCRIPT_DIR.parent / "sim_io" / "shape_distributions" / "yarn_distribution"
    if not yarn_dist.exists():
        yarn_dist = SCRIPT_DIR / "data" / "yarn_distribution"
    
    use_bundle_specific_dirs = (output_root is None)
    
    print("\n" + "="*70)
    print("WAVELENGTH-SEPARATED IRIDESCENCE RENDERING")
    if use_spectral_integration:
        print("Mode: Full Spectral Integration with CIE 1931 Color Matching")
        print(f"  Resolution: {spectral_resolution.upper()}")
        print(f"  Wavelengths: {len(SPECTRAL_WAVELENGTHS_NM)} samples across {SPECTRAL_WAVELENGTHS_NM[0]:.0f}-{SPECTRAL_WAVELENGTHS_NM[-1]:.0f}nm")
        if len(SPECTRAL_WAVELENGTHS_NM) > 1:
            avg_spacing = np.mean(np.diff(SPECTRAL_WAVELENGTHS_NM))
            print(f"  Average spacing: {avg_spacing:.1f}nm")
    else:
        print("Mode: Simplified 3-Wavelength (R/G/B)")
    print("="*70)
    print(f"Bundles to render: {len(bundles)}")
    if not use_bundle_specific_dirs:
        print(f"Output root: {output_root}")
    else:
        print(f"Output: Bundle-specific renders/ subdirectories")
    print(f"SPP per wavelength: {spp}")
    if use_spectral_integration:
        print(f"Total SPP equivalent: {spp * len(SPECTRAL_WAVELENGTHS_NM)}")
        print(f"Estimated time per view: ~{len(SPECTRAL_WAVELENGTHS_NM) * 2:.0f}-{len(SPECTRAL_WAVELENGTHS_NM) * 5:.0f} minutes")
    else:
        print(f"Total SPP equivalent: {spp * 3} (R+G+B)")
    
    # Multiple view angles: Front, Back, Perspective (approx 45 deg)
    camera_angles = [0, 180, 45]
    angle_labels = ['front', 'back', 'perspective']
    
    results = []
    for bundle_info in bundles:
        # Handle both (type, name) tuples and simple names
        if isinstance(bundle_info, tuple):
            bundle_type, bundle_name = bundle_info
        else:
            bundle_type, bundle_name = 'multi', bundle_info
        
        # Clear multi-fiber interference cache when switching bundles
        # (LUT and single-fiber interference can be reused across bundles)
        from render import XiaPolarizedBSDF
        if hasattr(XiaPolarizedBSDF, '_interference_cache'):
            XiaPolarizedBSDF._interference_cache.clear()
        
        # Determine output directory for this bundle
        if use_bundle_specific_dirs:
            # Save to bundle's renders/ subdirectory (same as render.py)
            bundle_dir = yarn_dist / bundle_type / bundle_name
            bundle_output_dir = bundle_dir / "renders"
            bundle_output_dir.mkdir(parents=True, exist_ok=True)
        else:
            # Use specified output_root
            bundle_output_dir = output_root
            bundle_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Render from multiple perspectives
        for angle, label in zip(camera_angles, angle_labels):
            try:
                # Filename: monochromatic_view45.png (consistent with render.py pattern)
                mode_prefix = f"spectral_{spectral_resolution}" if use_spectral_integration else "mono3wl"
                output_path = bundle_output_dir / f"{mode_prefix}_{label}.png"
                render_rgb_composite(bundle_name, output_path, spp, bundle_type, angle, spp_per_batch, use_spectral_integration)
                results.append(f"{bundle_type}/{bundle_name}/{label}")
            except Exception as e:
                print(f"\n✗ ERROR rendering {bundle_type}/{bundle_name} ({label}): {e}")
                import traceback
                traceback.print_exc()
    
    # Summary
    print("\n" + "="*70)
    print("RENDER SUMMARY")
    print("="*70)
    for bundle in results:
        print(f"  ✓ {bundle}")
    if use_bundle_specific_dirs:
        print(f"\nOutputs saved to bundle-specific renders/ subdirectories")
    else:
        print(f"\nOutput directory: {output_root}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Render with wavelength separation for true interference colors',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This renderer produces better interference colors than standard spectral mode
by rendering separate R/G/B wavelength bands and compositing them.

Examples:
  # Render all discovered bundles
  python render_monochromatic.py
  
  # Render only multi-fiber bundles with high quality
  python render_monochromatic.py --type multi --spp 128
  
  # Render specific bundles
  python render_monochromatic.py --bundle linear7 hex19 --type multi
        """
    )
    
    parser.add_argument('--bundle', type=str, nargs='+', default=None,
                        help='Specific bundle(s) to render (default: auto-discover multi-fiber only)')
    parser.add_argument('--type', type=str, choices=['multi', 'ply', 'yarn', 'single', 'all'], default='multi',
                        help='Bundle type filter (default: multi)')
    parser.add_argument('--include-single', action='store_true',
                        help='Include single-fiber distributions')
    parser.add_argument('--include-ply', action='store_true',
                        help='Include ply-level distributions')
    parser.add_argument('--include-yarn', action='store_true',
                        help='Include yarn-level distributions')
    parser.add_argument('--all', action='store_true',
                        help='Include all bundle types (single, multi, ply, yarn)')
    parser.add_argument('--spp', type=int, default=1024,
                        help='Samples per pixel per wavelength band (default: 1024)')
    parser.add_argument('--spp-per-batch', type=int, default=512,
                        help='Samples per batch for GPU memory management (default: 512)')
    parser.add_argument('--resolution', type=str, 
                        choices=['ultra', 'high', 'medium', 'low', 'minimal'],
                        default='medium',
                        help='Spectral resolution: ultra=61wl/5nm, high=31wl/10nm, medium=16wl/20nm, low=7wl/50nm, minimal=3wl/100nm')
    parser.add_argument('--quick', action='store_true',
                        help='Quick render with 32 SPP, medium resolution (16 wavelengths)')
    parser.add_argument('--draft', action='store_true',
                        help='Draft render with 64 SPP, minimal resolution (3 wavelengths)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory')
    parser.add_argument('--simplified', action='store_true',
                        help='Use simplified 3-wavelength mode (faster, less accurate)')
    parser.add_argument('--spectral', action='store_true',
                        help='Use full spectral integration with CIE 1931 (slower, more accurate) - DEFAULT')
    
    args = parser.parse_args()
    
    # Handle --all flag
    if args.all:
        args.include_single = True
        args.include_ply = True
        args.include_yarn = True
        args.type = 'all'
    
    # Handle bundle specification
    if args.bundle:
        # Explicit bundles specified
        if args.type != 'all':
            bundles = [(args.type, b) for b in args.bundle]
        else:
            bundles = [('multi', b) for b in args.bundle]  # Default to multi
    else:
        # Auto-discover with filter flags
        discovered = discover_bundles(
            include_single=args.include_single,
            include_ply=args.include_ply,
            include_yarn=args.include_yarn
        )
        
        if args.type != 'all' and args.type != 'multi':
            # Filter by specific type
            bundles = [(t, n) for t, n in discovered if t == args.type]
        else:
            # Use discovered (multi-only by default unless flags set)
            bundles = discovered if discovered else None
    
    # Determine SPP and resolution based on quality mode
    if args.quick:
        spp = 128
        resolution = 'medium'  # 16 wavelengths
    elif args.draft:
        spp = 32
        resolution = 'minimal'  # 3 wavelengths
    else:
        spp = args.spp
        resolution = args.resolution
    
    spp_per_batch = args.spp_per_batch
    
    output = Path(args.output) if args.output else None
    
    # Determine rendering mode
    # Default to spectral integration unless simplified is explicitly requested
    use_spectral_integration = not args.simplified  # Default True unless --simplified
    if args.spectral:
        use_spectral_integration = True  # Explicit override
    
    render_all_bundles(bundles=bundles, spp=spp, spp_per_batch=spp_per_batch, 
                      output_root=output, use_spectral_integration=use_spectral_integration,
                      spectral_resolution=resolution,
                      include_single=args.include_single,
                      include_ply=args.include_ply,
                      include_yarn=args.include_yarn)
