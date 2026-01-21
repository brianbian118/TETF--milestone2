"""
Test script for geometry module - fiber cross-section shapes
Validates that shapes match expected fiber cross-sections from textile science literature.

Common fiber cross-sections (from textile science):
┌─────────────────┬──────────────────────────────────────┐
│ Material        │ Cross-Section Shape                  │
├─────────────────┼──────────────────────────────────────┤
│ Silk            │ Triangular with rounded edges        │
│ Cotton          │ Kidney/bean (collapsed tube, lumen)  │
│ Wool            │ Oval to circular                     │
│ Polyester/Nylon │ Circular, uniform diameter           │
│ Nylon Antron    │ Trilobal                             │
│ Rayon/Viscose   │ Circular serrated lengthwise         │
│ Acrylic/Spandex │ Dogbone / dumbbell shape             │
│ Flax            │ Polygonal with lumen                 │
│ Acetate         │ Lobular with lengthwise striations   │
│ Modified Nylon  │ Square with voids                    │
│ Modified Poly   │ Flat broad                           │
└─────────────────┴──────────────────────────────────────┘
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

# Output directory for test results
OUTPUT_DIR = Path("/home/claude/results")

from geometry import FastCodec


# ============================================================================
# FIBER SHAPE CATALOG - Matches textile science literature
# With optional voids and layers configuration
# ============================================================================
FIBER_CATALOG = {
    # Natural Fibers
    'Silk': {
        'shape': 'rounded_triangle',
        'params': [0.3, 1.0],  # rounding=0.3 for visible triangle, size=1.0
        'description': 'Triangular with\nrounded edges',
        'color': '#F4D03F',
        'category': 'Natural',
        'layers': [
            {'scale': 0.85, 'layer_type': 'core', 'thickness_um': 1.0, 'ior': 1.56}
        ]
    },
    'Cotton': {
        'shape': 'kidney',
        'params': [0.75, 1.5, 0.15],  # indent_depth, aspect, arm_curve - proper U shape
        'description': 'Kidney/U shape\n(collapsed tube)',
        'color': '#F5F5DC',
        'category': 'Natural',
        # Cotton has a central lumen (void) - kidney-shaped to match outer shape
        'voids': [
            {'x_offset': 0.08, 'y_offset': 0.0, 'scale': 0.22, 'shape': 'kidney', 'params': [0.7, 1.4, 0.1]}
        ],
        'layers': [
            {'scale': 0.92, 'layer_type': 'secondary_wall', 'color': '#EAE0C8'}
        ]
    },
    'Wool': {
        'shape': 'ellipse',
        'params': [1.3, 1.0],
        'description': 'Oval to round\noverlapping scales',
        'color': '#D4A574',
        'category': 'Natural',
        'layers': [
            {'scale': 0.6, 'layer_type': 'core', 'thickness_um': 8.0, 'ior': 1.55, 'material': 'medulla'},
            {'scale': 0.95, 'layer_type': 'cladding', 'thickness_um': 1.0, 'ior': 1.54, 'material': 'cuticle'}
        ]
    },
    'Flax': {
        'shape': 'polygonal',  # Proper polygon with flat sides
        'params': [6, 0.15],  # 6 sides, slight rounding
        'description': 'Polygonal\nwith lumen',
        'color': '#C4A35A',
        'category': 'Natural',
        # Flax has central lumen - polygonal to match parent shape
        'voids': [
            {'x_offset': 0.0, 'y_offset': 0.0, 'scale': 0.32, 'shape': 'polygonal', 'params': [6, 0.15]}
        ]
    },
    
    # Synthetic - Circular variants
    'Nylon/Polyester': {
        'shape': 'circular',
        'params': None,
        'description': 'Circular, uniform\ndiameter',
        'color': '#E8E8E8',
        'category': 'Synthetic',
        'layers': [
            {'scale': 0.98, 'layer_type': 'coating', 'thickness_um': 0.1, 'ior': 1.52}
        ]
    },
    'Lyocell': {
        'shape': 'circular',
        'params': None,
        'description': 'Circular, uniform\ndiameter',
        'color': '#C8E6C9',
        'category': 'Synthetic'
    },
    
    # Synthetic - Modified cross-sections
    'Antron (Trilobal)': {
        'shape': 'trilobal',
        'params': [0.9, 0.25],  # lobe depth, lobe thinness (lower = thinner lobes)
        'description': 'Trilobal\n(Y-shaped)',
        'color': '#B0BEC5',
        'category': 'Synthetic',
        'layers': [
            {'scale': 0.4, 'layer_type': 'core', 'color': '#9E9E9E'}
        ]
    },
    'Acrylic/Spandex': {
        'shape': 'dog_bone',  # Proper dogbone/dumbbell
        'params': [0.35, 2.2],  # waist_pinch, elongation
        'description': 'Dogbone /\ndumbbell shape',
        'color': '#FFCCBC',
        'category': 'Synthetic'
    },
    'Rayon/Viscose': {
        'shape': 'serrated_oval',
        'params': [0.1, 10, 1.15],
        'description': 'Circular serrated\nlengthwise',
        'color': '#B2DFDB',
        'category': 'Regenerated',
        'layers': [
            {'scale': 0.75, 'layer_type': 'core', 'thickness_um': 5.0, 'ior': 1.54}
        ]
    },
    'Acetate (Lobular)': {
        'shape': 'lobular',
        'params': [0.35, 4],  # lobe_depth, n_lobes
        'description': 'Lobular with\nstriations',
        'color': '#D1C4E9',
        'category': 'Regenerated'
    },
    
    # Special shapes
    'Lima Bean Smooth': {
        'shape': 'lima_bean_smooth',
        'params': [0.45, 1.6],  # indent_depth, plumpness (deeper indent for bean shape)
        'description': 'Lima bean\nsmooth fiber',
        'color': '#A5D6A7',
        'category': 'Synthetic'
    },
    'Collapsed Tube': {
        'shape': 'collapsed_tube',
        'params': [1.4],  # aspect_ratio - flattened oval
        'description': 'Collapsed tube\n(hollow center)',
        'color': '#BCAAA4',
        'category': 'Synthetic',
        # Centered oval void
        'voids': [
            {'x_offset': 0.0, 'y_offset': 0.0, 'scale': 0.28, 'shape': 'ellipse', 'params': [1.2, 1.0]}
        ]
    },
    'Square w/ Voids': {
        'shape': 'square',
        'params': [0.05],  # corner_rounding - sharp corners
        'description': 'Square with\nvoids (Nylon)',
        'color': '#90CAF9',
        'category': 'Synthetic',
        # Four internal square voids in 2x2 grid pattern
        'voids': [
            {'x_offset': 0.32, 'y_offset': 0.32, 'scale': 0.12, 'shape': 'square', 'params': [0.1]},
            {'x_offset': -0.32, 'y_offset': 0.32, 'scale': 0.12, 'shape': 'square', 'params': [0.1]},
            {'x_offset': 0.32, 'y_offset': -0.32, 'scale': 0.12, 'shape': 'square', 'params': [0.1]},
            {'x_offset': -0.32, 'y_offset': -0.32, 'scale': 0.12, 'shape': 'square', 'params': [0.1]},
        ]
    },
    'Flat Broad': {
        'shape': 'flat_broad',
        'params': [5.0],  # aspect ratio - very flat ribbon
        'description': 'Flat broad\n(Acetate)',
        'color': '#CE93D8',
        'category': 'Synthetic'
    },
    'Flat Broad (Acetate)': {
        'shape': 'ellipse',
        'params': [3.0, 1.0],  # elongated ellipse
        'description': 'Flat broad\n(Acetate)',
        'color': '#E1BEE7',
        'category': 'Synthetic'
    },
}


def create_fiber_catalog_plot():
    """Create a comprehensive fiber cross-section catalog with voids and layers"""
    codec = FastCodec(n_coeffs=32)
    t = np.linspace(0, 2 * np.pi, 256)
    
    # Organize by category
    categories = {}
    for name, info in FIBER_CATALOG.items():
        cat = info['category']
        if cat not in categories:
            categories[cat] = []
        categories[cat].append((name, info))
    
    n_fibers = len(FIBER_CATALOG)
    cols = 4
    rows = (n_fibers + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    axes = axes.flatten()
    
    # Plot all fibers
    idx = 0
    for cat_name in ['Natural', 'Regenerated', 'Synthetic']:
        if cat_name not in categories:
            continue
        for name, info in categories[cat_name]:
            if idx >= len(axes):
                break
            ax = axes[idx]
            
            shape_name = info['shape']
            params = info['params']
            color = info['color']
            desc = info['description']
            
            # Get optional voids and layers from catalog
            voids_spec = info.get('voids', [])
            layers_spec = info.get('layers', [])
            
            # Get shape
            max_extent = 2.0  # Default extent
            if shape_name not in codec.shapes:
                ax.text(0.5, 0.5, f'{shape_name}\nNOT FOUND', 
                       ha='center', va='center', color='red', fontsize=10)
            else:
                try:
                    shape_func = codec.shapes[shape_name]
                    r = shape_func(t, params)
                    r = r / np.mean(r)  # Normalize
                    
                    x = r * np.cos(t)
                    y = r * np.sin(t)
                    
                    # Calculate extent for proper axis limits
                    x_extent = max(abs(x.min()), abs(x.max()))
                    y_extent = max(abs(y.min()), abs(y.max()))
                    max_extent = max(x_extent, y_extent) * 1.4  # Add 40% padding
                    
                    # Fill main boundary with material color
                    ax.fill(x, y, color=color, edgecolor='#333333', linewidth=2, alpha=0.9)
                    
                    # Draw internal layers (core, cladding, etc.)
                    for layer in layers_spec:
                        layer_scale = layer.get('scale', 0.8)
                        layer_type = layer.get('layer_type', 'core')
                        layer_shape = layer.get('shape', shape_name)
                        
                        # Get layer shape (same as boundary by default)
                        if layer_shape in codec.shapes:
                            r_layer = codec.shapes[layer_shape](t, params)
                            r_layer = r_layer / np.mean(r_layer) * layer_scale
                        else:
                            r_layer = r * layer_scale
                        
                        x_layer = r_layer * np.cos(t)
                        y_layer = r_layer * np.sin(t)
                        
                        # Different styling for different layer types
                        if layer_type == 'core':
                            ax.fill(x_layer, y_layer, color='white', alpha=0.4,
                                   edgecolor='#666666', linewidth=1, linestyle='--')
                        elif layer_type == 'cladding':
                            ax.plot(x_layer, y_layer, color='#8B4513', linewidth=1.5, 
                                   linestyle='-', alpha=0.7)
                        elif layer_type == 'coating':
                            # Coating is outside - redraw main boundary inside it
                            ax.fill(x_layer, y_layer, color=color, 
                                   edgecolor='#333333', linewidth=1.5, alpha=0.95)
                    
                    # Draw voids (internal holes) - draw WHITE on top
                    for void in voids_spec:
                        void_shape = void.get('shape', 'circular')
                        void_scale = void.get('scale', 0.1)
                        x_off = void.get('x_offset', 0.0)
                        y_off = void.get('y_offset', 0.0)
                        void_params = void.get('params', None)
                        
                        # Handle different void shapes
                        if void_shape == 'ellipse':
                            # Ellipse void with aspect ratio
                            aspect = void_params[0] if void_params else void.get('aspect', 1.5)
                            r_void = 1.0 / np.sqrt((np.cos(t) / aspect)**2 + np.sin(t)**2)
                            r_void = r_void / np.mean(r_void) * void_scale
                        elif void_shape == 'circular':
                            r_void = np.ones_like(t) * void_scale
                        elif void_shape in codec.shapes:
                            r_void = codec.shapes[void_shape](t, void_params)
                            r_void = r_void / np.mean(r_void) * void_scale
                        else:
                            r_void = np.ones_like(t) * void_scale
                        
                        x_void = x_off + r_void * np.cos(t)
                        y_void = y_off + r_void * np.sin(t)
                        
                        # Draw void as white hole with dark border
                        ax.fill(x_void, y_void, color='white', 
                               edgecolor='#333333', linewidth=1.5, zorder=10)
                    
                except Exception as e:
                    ax.text(0.5, 0.5, f'ERROR:\n{e}', 
                           ha='center', va='center', color='red', fontsize=8,
                           transform=ax.transAxes)
            
            ax.set_aspect('equal')
            # Use dynamic limits based on shape extent, with minimum of 2.0
            lim = max(max_extent, 2.0)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.axis('off')
            
            # Title with material name
            ax.set_title(f'{name}', fontsize=11, fontweight='bold', pad=5)
            
            # Description below (position relative to axis limits)
            ax.text(0, -lim * 0.85, desc, ha='center', va='top', fontsize=9, 
                   style='italic', color='#555555')
            
            # Category badge (position relative to axis limits)
            cat_colors = {'Natural': '#8BC34A', 'Regenerated': '#03A9F4', 'Synthetic': '#9E9E9E'}
            ax.text(lim * 0.85, lim * 0.8, cat_name, ha='right', va='top', fontsize=7,
                   bbox=dict(boxstyle='round,pad=0.2', facecolor=cat_colors.get(cat_name, '#999'), 
                            edgecolor='none', alpha=0.7),
                   color='white', fontweight='bold')
            
            idx += 1
    
    # Hide unused axes
    for i in range(idx, len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('Fiber Cross-Section Shape Catalog\n(Textile Science Reference)', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    out_path = OUTPUT_DIR / 'fiber_catalog.png'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved: {out_path}")
    plt.show()


def test_raw_shape_functions():
    """Test the raw shape functions before wavelet encoding"""
    codec = FastCodec(n_coeffs=32)
    t = np.linspace(0, 2 * np.pi, 512)
    
    # Key shapes to test with expected characteristics
    test_shapes = {
        'circular': {
            'params': None,
            'expected': 'uniform radius ~1.0',
            'material': 'Polyester, Nylon'
        },
        'rounded_triangle': {
            'params': [0.5, 1.0],  # rounding=0.5, size=1.0
            'expected': '3 rounded lobes, smooth corners',
            'material': 'Silk'
        },
        'trilobal': {
            'params': [0.3],  # amplitude=0.3
            'expected': '3 distinct lobes',
            'material': 'Nylon Antron'
        },
        'kidney': {
            'params': [0.25, 1.0, 1.2],  # indent, asymmetry, elongation
            'expected': 'bean shape with indent on one side',
            'material': 'Cotton'
        },
        'serrated_oval': {
            'params': [0.08, 12, 1.1],  # amp, freq, elongation
            'expected': 'oval with ~12 small ridges',
            'material': 'Rayon/Viscose'
        },
        'dog_bone': {
            'params': [0.3],
            'expected': 'dumbbell shape with pinched middle',
            'material': 'Acrylic, Spandex'
        },
        'ellipse': {
            'params': [1.5, 1.0],  # aspect ratio
            'expected': 'elongated oval',
            'material': 'Wool'
        },
        'lobular': {
            'params': [0.2, 4],  # amplitude, n_lobes
            'expected': '4 distinct lobes',
            'material': 'Acetate'
        },
        'collapsed_tube': {
            'params': [0.4, 0.9],  # collapse_depth, asymmetry
            'expected': 'C-shape or ribbon',
            'material': 'Cotton (dry/collapsed)'
        },
    }
    
    n_shapes = len(test_shapes)
    cols = 3
    rows = (n_shapes + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = axes.flatten()
    
    for idx, (shape_name, info) in enumerate(test_shapes.items()):
        ax = axes[idx]
        
        # Get raw shape function
        if shape_name not in codec.shapes:
            ax.set_title(f'{shape_name}\nNOT FOUND', color='red')
            continue
            
        shape_func = codec.shapes[shape_name]
        
        try:
            r_raw = shape_func(t, info['params'])
        except Exception as e:
            ax.set_title(f'{shape_name}\nERROR: {e}', color='red')
            continue
        
        # Convert to cartesian
        x_raw = r_raw * np.cos(t)
        y_raw = r_raw * np.sin(t)
        
        # Plot raw shape
        ax.fill(x_raw, y_raw, alpha=0.3, color='blue', label='Raw shape')
        ax.plot(x_raw, y_raw, 'b-', linewidth=2)
        
        # Also test encoded/decoded
        coeffs = codec.encode(shape_name, info['params'])
        r_decoded = codec.decode(coeffs, resolution=256)
        x_dec = r_decoded * np.cos(np.linspace(0, 2*np.pi, 256))
        y_dec = r_decoded * np.sin(np.linspace(0, 2*np.pi, 256))
        ax.plot(x_dec, y_dec, 'r--', linewidth=1.5, label='Encoded/Decoded')
        
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=8)
        ax.set_title(f'{shape_name}\n{info["material"]}\nExpected: {info["expected"]}', fontsize=9)
        
        # Show min/max radius
        r_min, r_max = np.min(r_raw), np.max(r_raw)
        ax.set_xlabel(f'r: {r_min:.3f} - {r_max:.3f}')
    
    # Hide unused axes
    for idx in range(n_shapes, len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('Fiber Cross-Section Shapes: Raw vs Encoded/Decoded', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # Save figure
    out_path = OUTPUT_DIR / 'shape_test_raw_vs_encoded.png'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {out_path}")
    plt.show()


def test_wavelet_encoding_fidelity():
    """Test how well wavelet encoding preserves shape details at different n_coeffs"""
    t = np.linspace(0, 2 * np.pi, 512)
    t_decode = np.linspace(0, 2 * np.pi, 256)
    
    # Test with the problematic rounded_triangle
    test_shapes = ['rounded_triangle', 'kidney', 'trilobal', 'circular']
    n_coeffs_list = [4, 8, 16, 32, 64]
    
    fig, axes = plt.subplots(len(test_shapes), len(n_coeffs_list) + 1, 
                             figsize=(3 * (len(n_coeffs_list) + 1), 3 * len(test_shapes)))
    
    for row, shape_name in enumerate(test_shapes):
        # Get reference shape (high-res)
        codec_ref = FastCodec(n_coeffs=64)
        if shape_name in codec_ref.shapes:
            r_ref = codec_ref.shapes[shape_name](t, None)
        else:
            r_ref = np.ones_like(t)
        
        # Plot reference
        ax = axes[row, 0]
        x_ref = r_ref * np.cos(t)
        y_ref = r_ref * np.sin(t)
        ax.fill(x_ref, y_ref, alpha=0.4, color='green')
        ax.plot(x_ref, y_ref, 'g-', linewidth=2)
        ax.set_aspect('equal')
        ax.set_title(f'{shape_name}\nReference')
        ax.grid(True, alpha=0.3)
        
        # Test each n_coeffs
        for col, n_coeffs in enumerate(n_coeffs_list):
            ax = axes[row, col + 1]
            
            codec = FastCodec(n_coeffs=n_coeffs)
            coeffs = codec.encode(shape_name, None)
            r_decoded = codec.decode(coeffs, resolution=256)
            
            x_dec = r_decoded * np.cos(t_decode)
            y_dec = r_decoded * np.sin(t_decode)
            
            ax.fill(x_dec, y_dec, alpha=0.4, color='blue')
            ax.plot(x_dec, y_dec, 'b-', linewidth=2)
            ax.set_aspect('equal')
            ax.set_title(f'n_coeffs={n_coeffs}')
            ax.grid(True, alpha=0.3)
            
            # Calculate error
            r_ref_interp = np.interp(t_decode, t, r_ref)
            mse = np.mean((r_decoded - r_ref_interp)**2)
            ax.set_xlabel(f'MSE: {mse:.4f}')
    
    plt.suptitle('Wavelet Encoding Fidelity vs Number of Coefficients', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    out_path = OUTPUT_DIR / 'wavelet_encoding_fidelity.png'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {out_path}")
    plt.show()


if __name__ == '__main__':
    print("="*60)
    print("GEOMETRY MODULE SHAPE TESTS")
    print("="*60)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Run tests
    print("\n1. Creating fiber cross-section catalog...")
    create_fiber_catalog_plot()
    
    print("\n2. Testing raw shape functions...")
    test_raw_shape_functions()
    
    print("\n3. Testing wavelet encoding fidelity...")
    test_wavelet_encoding_fidelity()
    
    print("\n" + "="*60)
    print("TESTS COMPLETE - Check test_outputs folder")
    print("="*60)