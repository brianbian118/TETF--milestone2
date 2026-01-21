"""
Optical Zone Visualization for Wavelet-Based Non-Circular Fibers
==================================================================

Plots electromagnetic field regions (Near-field, Fresnel, Fraunhofer)
around wavelet-represented fiber cross-sections for BCSDF calculations.

Compatible with geometry.py wavelet distributions.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle
from matplotlib.collections import LineCollection
from typing import Optional, Tuple, List, Dict
from pathlib import Path

try:
    from optics import (
        calculate_all_zones,
        calculate_em_field_regions,
        EMFieldRegions,
        FiberGeometry,
        FiberOpticalProperties
    )
    OPTICS_AVAILABLE = True
except ImportError:
    OPTICS_AVAILABLE = False
    print("Warning: optics module not available")


def get_wavelet_fiber_boundary(
    wavelet_coeffs: Optional[np.ndarray] = None,
    shape_name: str = 'trilobal',
    radius: float = 7.5,
    n_points: int = 200
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get fiber boundary points for wavelet or parametric shape.
    
    Args:
        wavelet_coeffs: Wavelet coefficients (if None, use parametric)
        shape_name: Shape name for parametric generation
        radius: Characteristic radius
        n_points: Number of boundary points
    
    Returns:
        (x, y) arrays of boundary points
    """
    theta = np.linspace(0, 2*np.pi, n_points, endpoint=False)
    
    if wavelet_coeffs is not None:
        # Use wavelet representation
        # Placeholder: would integrate with actual wavelet reconstruction
        r = radius * (1.0 + 0.1 * np.cos(3*theta))  # Example modulation
        x = r * np.cos(theta)
        y = r * np.sin(theta)
    else:
        # Parametric shapes
        if shape_name == 'circular':
            x = radius * np.cos(theta)
            y = radius * np.sin(theta)
        
        elif shape_name == 'trilobal':
            # Three-lobed cross-section
            r = radius * (1.0 + 0.2 * np.cos(3 * theta))
            x = r * np.cos(theta)
            y = r * np.sin(theta)
        
        elif shape_name == 'kidney':
            # Kidney/collapsed tube shape
            r = radius * (0.9 + 0.3 * np.cos(theta) + 0.1 * np.cos(2*theta))
            angle_shift = np.pi/6 * np.sin(theta)
            x = r * np.cos(theta + angle_shift)
            y = r * np.sin(theta + angle_shift) * 0.8
        
        elif shape_name == 'serrated_oval':
            # Serrated oval (rayon-like)
            n_serrations = 12
            r = radius * (1.0 + 0.08 * np.sin(n_serrations * theta))
            x = r * np.cos(theta) * 1.1
            y = r * np.sin(theta) * 0.9
        
        elif shape_name == 'star_concertina':
            # Star shape with concertina folds
            n_points_star = 8
            r_base = radius * (1.0 + 0.4 * np.cos(n_points_star * theta))
            r = r_base * (1.0 + 0.05 * np.sin(20 * theta))
            x = r * np.cos(theta)
            y = r * np.sin(theta)
        
        elif shape_name == 'dog_bone':
            # Dog bone shape
            r = radius * (1.0 + 0.3 * np.cos(2 * theta))
            x = r * np.cos(theta) * 1.2
            y = r * np.sin(theta) * 0.8
        
        elif shape_name == 'rounded_triangle':
            # Rounded triangle shape
            r = radius * (1.0 + 0.15 * np.cos(3 * theta))
            x = r * np.cos(theta)
            y = r * np.sin(theta)
        
        elif shape_name == 'polygonal':
            # Polygonal shape (hexagonal-like)
            n_sides = 6
            r = radius * (1.0 + 0.1 * np.cos(n_sides * theta))
            x = r * np.cos(theta)
            y = r * np.sin(theta)
        
        elif shape_name == 'lobular':
            # Lobular shape (acetate-like)
            n_lobes = 4
            r = radius * (1.0 + 0.25 * np.cos(n_lobes * theta))
            x = r * np.cos(theta)
            y = r * np.sin(theta)
        
        else:
            # Default circular
            x = radius * np.cos(theta)
            y = radius * np.sin(theta)
    
    return x, y


def plot_em_regions_around_fiber(
    fiber_radius_um: float,
    shape_name: str = 'trilobal',
    wavelength_nm: float = 380.0,
    material: str = 'cotton',
    wavelet_coeffs: Optional[np.ndarray] = None,
    show_mesh_zone: bool = True,
    show_coupling_zone: bool = True,
    show_bcsdf_annotation: bool = True,
    save_path: Optional[Path] = None,
    figsize: Tuple[float, float] = (12, 12)
) -> plt.Figure:
    """
    Plot electromagnetic field regions around a wavelet-based fiber.
    
    Shows:
    - Fiber boundary (wavelet or parametric)
    - Near-field region
    - Fresnel region
    - Fraunhofer region (BCSDF integration)
    - Optional: Mesh coherence zone
    - Optional: Multi-fiber coupling zone
    
    Args:
        fiber_radius_um: Fiber radius in micrometers
        shape_name: Fiber shape name
        wavelength_nm: Wavelength in nm (default: 380 for conservative)
        material: Fiber material
        wavelet_coeffs: Optional wavelet coefficients
        show_mesh_zone: Show mesh discretization zone
        show_coupling_zone: Show multi-fiber coupling zone
        show_bcsdf_annotation: Annotate BCSDF integration region
        save_path: Path to save figure
        figsize: Figure size
    
    Returns:
        matplotlib Figure
    """
    if not OPTICS_AVAILABLE:
        raise ImportError("optics module required")
    
    # Calculate all zones
    zones = calculate_all_zones(
        fiber_radius_um=fiber_radius_um,
        shape_name=shape_name,
        wavelength_nm=wavelength_nm,
        material=material,
        quality='balanced'
    )
    
    em = zones['em_regions']
    
    # Get fiber boundary
    fiber_x, fiber_y = get_wavelet_fiber_boundary(
        wavelet_coeffs, shape_name, fiber_radius_um, n_points=500
    )
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_aspect('equal')
    
    # Determine plot limits (show up to Fraunhofer boundary or reasonable limit)
    max_radius = min(em['fraunhofer_min_um'] * 1.2, 2000)
    
    # Plot regions (from outermost to innermost)
    
    # 1. FRAUNHOFER REGION (lightest, far-field)
    fraunhofer_circle = Circle(
        (0, 0), em['fraunhofer_min_um'],
        fill=False, edgecolor='darkgreen', linewidth=3, linestyle='-',
        label=f'Fraunhofer (r ≥ {em["fraunhofer_min_um"]:.0f} μm)\n→ Ray optics valid\n→ BCSDF integration'
    )
    ax.add_patch(fraunhofer_circle)
    
    # Shade Fraunhofer region lightly
    if max_radius > em['fraunhofer_min_um']:
        fraunhofer_outer = Circle(
            (0, 0), max_radius,
            facecolor='lightgreen', alpha=0.1, edgecolor='none'
        )
        ax.add_patch(fraunhofer_outer)
    
    # 2. FRESNEL REGION (medium, diffractive)
    fresnel_outer = Circle(
        (0, 0), em['fresnel_outer_um'],
        facecolor='lightyellow', alpha=0.2, edgecolor='orange',
        linewidth=2.5, linestyle='--',
        label=f'Fresnel ({em["fresnel_inner_um"]:.0f}-{em["fresnel_outer_um"]:.0f} μm)\n→ Wave preferred (diffractive)'
    )
    ax.add_patch(fresnel_outer)
    
    fresnel_inner = Circle(
        (0, 0), em['fresnel_inner_um'],
        facecolor='white', edgecolor='orange', linewidth=2, linestyle=':'
    )
    ax.add_patch(fresnel_inner)
    
    # 3. NEAR-FIELD REGION (darkest, reactive)
    near_field = Circle(
        (0, 0), em['near_field_max_um'],
        facecolor='lightcoral', alpha=0.25, edgecolor='red',
        linewidth=3, linestyle='-.',
        label=f'Near-field (r < {em["near_field_max_um"]:.0f} μm)\n→ Wave required (evanescent)'
    )
    ax.add_patch(near_field)
    
    # 4. RAYLEIGH DISTANCE marker
    rayleigh_circle = Circle(
        (0, 0), em['rayleigh_distance_um'],
        fill=False, edgecolor='purple', linewidth=1.5, linestyle='-',
        alpha=0.7, label=f'Rayleigh distance ({em["rayleigh_distance_um"]:.0f} μm)'
    )
    ax.add_patch(rayleigh_circle)
    
    # 5. Optional: Multi-fiber coupling zone
    if show_coupling_zone:
        coupling_circle = Circle(
            (0, 0), zones['bundle_coherence_um'],
            fill=False, edgecolor='blue', linewidth=2, linestyle=(0, (5, 5)),
            alpha=0.8, label=f'Coupling zone ({zones["bundle_coherence_um"]:.1f} μm)\n→ Multi-fiber coherence'
        )
        ax.add_patch(coupling_circle)
    
    # 6. Optional: Mesh coherence zone (very small, near fiber)
    if show_mesh_zone:
        mesh_scale = zones['mesh_coherence_um'] * 10  # Scale up for visibility
        mesh_circle = Circle(
            (0, 0), fiber_radius_um * 2 + mesh_scale,
            fill=False, edgecolor='cyan', linewidth=1, linestyle=':',
            alpha=0.6, label=f'Mesh scale ({zones["mesh_coherence_um"]:.3f} μm)'
        )
        ax.add_patch(mesh_circle)
    
    # 7. FIBER BOUNDARY (thick, prominent)
    ax.fill(fiber_x, fiber_y, color='steelblue', alpha=0.7, 
            edgecolor='darkblue', linewidth=3, label=f'{shape_name.capitalize()} fiber')
    
    # Set limits
    ax.set_xlim(-max_radius, max_radius)
    ax.set_ylim(-max_radius, max_radius)
    
    # Grid
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    
    # Labels
    ax.set_xlabel('x (μm)', fontsize=12, fontweight='bold')
    ax.set_ylabel('y (μm)', fontsize=12, fontweight='bold')
    
    # Title
    title = (f'Electromagnetic Field Regions: {shape_name.capitalize()} Fiber\n'
            f'D = {zones["fiber_diameter_um"]:.1f} μm, λ = {wavelength_nm:.0f} nm, '
            f'{material.capitalize()}, x = {zones["mie_parameter"]:.1f}')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=20)
    
    # Legend
    ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
    
    # Annotations
    if show_bcsdf_annotation:
        # BCSDF integration region annotation
        ann_x = em['fraunhofer_min_um'] * 0.7
        ann_y = em['fraunhofer_min_um'] * 0.7
        ax.annotate(
            f'BCSDF Integration\nr ≥ 2D²/λ = {em["fraunhofer_min_um"]:.0f} μm',
            xy=(ann_x, ann_y),
            xytext=(ann_x * 1.5, ann_y * 1.5),
            fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.8),
            arrowprops=dict(arrowstyle='->', lw=2, color='darkgreen')
        )
    
    # Add scale bar
    scale_length = max_radius * 0.2
    scale_x = max_radius * 0.6
    scale_y = -max_radius * 0.9
    ax.plot([scale_x, scale_x + scale_length], [scale_y, scale_y],
           'k-', linewidth=3)
    ax.text(scale_x + scale_length/2, scale_y - max_radius*0.05,
           f'{scale_length:.0f} μm', ha='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    return fig


def plot_multi_wavelength_regions(
    fiber_radius_um: float,
    shape_name: str = 'trilobal',
    wavelengths_nm: List[float] = [380, 550, 700],
    material: str = 'cotton',
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot EM regions for multiple wavelengths to show spectral dependence.
    
    Args:
        fiber_radius_um: Fiber radius
        shape_name: Fiber shape
        wavelengths_nm: List of wavelengths to plot
        material: Fiber material
        save_path: Optional save path
    
    Returns:
        matplotlib Figure
    """
    if not OPTICS_AVAILABLE:
        raise ImportError("optics module required")
    
    n_wavelengths = len(wavelengths_nm)
    fig, axes = plt.subplots(1, n_wavelengths, figsize=(6*n_wavelengths, 6))
    
    if n_wavelengths == 1:
        axes = [axes]
    
    colors = ['violet', 'green', 'red']
    
    for idx, (ax, wl, color) in enumerate(zip(axes, wavelengths_nm, colors)):
        # Calculate zones
        zones = calculate_all_zones(
            fiber_radius_um, shape_name, wl, material, 'balanced'
        )
        em = zones['em_regions']
        
        # Get fiber boundary
        fiber_x, fiber_y = get_wavelet_fiber_boundary(
            None, shape_name, fiber_radius_um, n_points=300
        )
        
        ax.set_aspect('equal')
        
        # Plot regions
        max_r = em['fraunhofer_min_um'] * 1.2
        
        # Fraunhofer
        fraunhofer = Circle((0, 0), em['fraunhofer_min_um'],
                           fill=False, edgecolor='darkgreen', linewidth=2.5)
        ax.add_patch(fraunhofer)
        
        # Fresnel
        fresnel_outer = Circle((0, 0), em['fresnel_outer_um'],
                              facecolor='lightyellow', alpha=0.2,
                              edgecolor='orange', linewidth=2)
        ax.add_patch(fresnel_outer)
        
        fresnel_inner = Circle((0, 0), em['fresnel_inner_um'],
                              facecolor='white', edgecolor='orange', 
                              linewidth=1.5, linestyle=':')
        ax.add_patch(fresnel_inner)
        
        # Near-field
        near = Circle((0, 0), em['near_field_max_um'],
                     facecolor='lightcoral', alpha=0.25,
                     edgecolor='red', linewidth=2.5)
        ax.add_patch(near)
        
        # Fiber
        ax.fill(fiber_x, fiber_y, color=color, alpha=0.6,
               edgecolor='black', linewidth=2)
        
        # Limits and labels
        ax.set_xlim(-max_r, max_r)
        ax.set_ylim(-max_r, max_r)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('x (μm)', fontweight='bold')
        if idx == 0:
            ax.set_ylabel('y (μm)', fontweight='bold')
        
        # Title
        ax.set_title(f'λ = {wl:.0f} nm\nFraunhofer: {em["fraunhofer_min_um"]:.0f} μm',
                    fontweight='bold')
    
    fig.suptitle(f'Spectral Dependence of EM Regions\n{shape_name.capitalize()} Fiber, D = {2*fiber_radius_um:.1f} μm',
                fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    return fig


def plot_comparison_simple_vs_multilayer(
    fiber_radius_um: float = 6.5,
    wavelength_nm: float = 380.0,
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Compare EM regions for simple vs multi-layer fiber.
    
    Shows how layer structure affects field regions.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    for ax, shape, title in [(ax1, 'circular', 'Simple Fiber'),
                             (ax2, 'trilobal', 'Complex Shape (Trilobal)')]:
        zones = calculate_all_zones(fiber_radius_um, shape, wavelength_nm, 'cotton')
        em = zones['em_regions']
        
        fiber_x, fiber_y = get_wavelet_fiber_boundary(None, shape, fiber_radius_um, 400)
        
        ax.set_aspect('equal')
        
        max_r = em['fraunhofer_min_um'] * 1.1
        
        # Regions
        fraunhofer = Circle((0, 0), em['fraunhofer_min_um'],
                           fill=False, edgecolor='darkgreen', linewidth=3,
                           label='Fraunhofer (BCSDF)')
        ax.add_patch(fraunhofer)
        
        fresnel = Circle((0, 0), em['fresnel_outer_um'],
                        facecolor='lightyellow', alpha=0.2,
                        edgecolor='orange', linewidth=2.5, label='Fresnel')
        ax.add_patch(fresnel)
        
        near = Circle((0, 0), em['near_field_max_um'],
                     facecolor='lightcoral', alpha=0.25,
                     edgecolor='red', linewidth=3, label='Near-field')
        ax.add_patch(near)
        
        ax.fill(fiber_x, fiber_y, color='steelblue', alpha=0.7,
               edgecolor='darkblue', linewidth=3)
        
        ax.set_xlim(-max_r, max_r)
        ax.set_ylim(-max_r, max_r)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('x (μm)', fontsize=11, fontweight='bold')
        ax.set_ylabel('y (μm)', fontsize=11, fontweight='bold')
        ax.set_title(f'{title}\nFraunhofer: {em["fraunhofer_min_um"]:.0f} μm',
                    fontsize=12, fontweight='bold')
        ax.legend(loc='upper right', fontsize=9)
    
    fig.suptitle(f'EM Field Regions Comparison\nλ = {wavelength_nm:.0f} nm, Cotton',
                fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    return fig


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("OPTICAL ZONES VISUALIZATION - WAVELET FIBERS")
    print("="*80)
    
    if not OPTICS_AVAILABLE:
        print("ERROR: optics module required")
        exit(1)
    
    # Get script directory for saving outputs
    _SCRIPT_DIR = Path(__file__).parent.resolve()
    output_dir = _SCRIPT_DIR / 'results' / 'em_regions'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Example 1: Single fiber with all regions
    print("\nExample 1: Trilobal cotton fiber with EM regions")
    fig1 = plot_em_regions_around_fiber(
        fiber_radius_um=7.5,
        shape_name='trilobal',
        wavelength_nm=380,
        material='cotton',
        show_mesh_zone=True,
        show_coupling_zone=True,
        show_bcsdf_annotation=True,
        save_path=output_dir / 'em_regions_trilobal_cotton.png'
    )
    plt.close(fig1)
    
    # Example 2: Multi-wavelength comparison
    print("\nExample 2: Spectral dependence (380, 550, 700 nm)")
    fig2 = plot_multi_wavelength_regions(
        fiber_radius_um=7.5,
        shape_name='kidney',
        wavelengths_nm=[380, 550, 700],
        material='cotton',
        save_path=output_dir / 'em_regions_spectral.png'
    )
    plt.close(fig2)
    
    # Example 3: Shape comparison
    print("\nExample 3: Simple vs complex shape comparison")
    fig3 = plot_comparison_simple_vs_multilayer(
        fiber_radius_um=6.5,
        wavelength_nm=380,
        save_path=output_dir / 'em_regions_comparison.png'
    )
    plt.close(fig3)
    
    # Example 4: Star concertina (complex shape)
    print("\nExample 4: Star concertina fiber (complex geometry)")
    fig4 = plot_em_regions_around_fiber(
        fiber_radius_um=8.0,
        shape_name='star_concertina',
        wavelength_nm=380,
        material='polyester',
        show_mesh_zone=False,
        show_coupling_zone=True,
        show_bcsdf_annotation=True,
        save_path=output_dir / 'em_regions_star.png'
    )
    plt.close(fig4)
    
    print("\n" + "="*80)
    print(f"All visualizations saved to: {output_dir}")
    print("="*80)
