"""
Wavelet-Based Fiber Distribution - Random Packing
User can specify coordinates, rotations, and radii, or use random defaults

Multi-component fiber cross-sections:
- Main boundary: outer surface of fiber
- Voids: internal holes/cavities (e.g., lumen in cotton, voids in modified nylon)
- Layers: coatings, core-cladding, dye penetration zones
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
import pywt
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path
import json
import time

# Get the directory containing this script (Procedural_Yarn folder)
_SCRIPT_DIR = Path(__file__).parent.resolve()


# =============================================================================
# COMPREHENSIVE FIBER OPTICAL/MATERIAL PROPERTIES
# For both ray-based (Mitsuba) and wave-based (BEM/FDTD) simulations
# =============================================================================

@dataclass
class DyeProperties:
    """Dye/colorant properties for fiber absorption modeling.
    
    Used for both ray tracing (absorption coefficient) and wave optics
    (complex refractive index imaginary part).
    """
    dye_type: str = 'none'           # 'none', 'reactive', 'disperse', 'acid', 'vat', 'pigment'
    concentration_percent: float = 0.0  # Weight percent of dye (0-10 typical)
    depth_of_shade: float = 1.0      # DoS: 0.5=light, 1.0=standard, 2.0=dark, 4.0=very dark
    extinction_coeff: float = 0.01   # Molar extinction coefficient ε [L/(mg·cm)]
    peak_wavelength_nm: float = 550.0  # Peak absorption wavelength (color center)
    bandwidth_nm: float = 100.0      # FWHM of absorption band
    # RGB absorption for ray tracing (derived from spectral or user-specified)
    absorption_rgb: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Penetration depth for dye gradient modeling
    penetration_depth_um: float = 0.0  # 0 = uniform, >0 = gradient from surface
    
    def to_dict(self) -> dict:
        return {
            'dye_type': self.dye_type,
            'concentration_percent': float(self.concentration_percent),
            'depth_of_shade': float(self.depth_of_shade),
            'extinction_coeff': float(self.extinction_coeff),
            'peak_wavelength_nm': float(self.peak_wavelength_nm),
            'bandwidth_nm': float(self.bandwidth_nm),
            'absorption_rgb': list(self.absorption_rgb),
            'penetration_depth_um': float(self.penetration_depth_um),
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> 'DyeProperties':
        return cls(
            dye_type=d.get('dye_type', 'none'),
            concentration_percent=d.get('concentration_percent', 0.0),
            depth_of_shade=d.get('depth_of_shade', 1.0),
            extinction_coeff=d.get('extinction_coeff', 0.01),
            peak_wavelength_nm=d.get('peak_wavelength_nm', 550.0),
            bandwidth_nm=d.get('bandwidth_nm', 100.0),
            absorption_rgb=tuple(d.get('absorption_rgb', [0.0, 0.0, 0.0])),
            penetration_depth_um=d.get('penetration_depth_um', 0.0),
        )
    
    def absorption_coefficient_cm(self, density_g_cm3: float = 1.5) -> float:
        """Calculate absorption coefficient α in cm⁻¹.
        
        α = ε × κ where κ = ρ × DoS × concentration
        """
        if self.concentration_percent <= 0:
            return 0.0
        kappa = density_g_cm3 * 1000 * self.depth_of_shade * (self.concentration_percent / 100.0)
        return self.extinction_coeff * kappa


@dataclass
class CoatingProperties:
    """Surface coating/finish properties.
    
    Models surface treatments like:
    - Silk sericin coating
    - Fiber finishes (lubricants, softeners)
    - Anti-static treatments
    - UV protective coatings
    """
    coating_type: str = 'none'       # 'none', 'sericin', 'finish', 'lubricant', 'uv_protect'
    thickness_um: float = 0.0        # Coating thickness in micrometers
    ior: float = 1.5                 # Refractive index of coating
    ior_imaginary: float = 0.0       # Absorption (imaginary part of n)
    roughness_nm: float = 0.0        # Surface roughness RMS in nm
    coverage_fraction: float = 1.0   # 0-1, partial coverage for worn coatings
    
    def to_dict(self) -> dict:
        return {
            'coating_type': self.coating_type,
            'thickness_um': float(self.thickness_um),
            'ior': float(self.ior),
            'ior_imaginary': float(self.ior_imaginary),
            'roughness_nm': float(self.roughness_nm),
            'coverage_fraction': float(self.coverage_fraction),
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> 'CoatingProperties':
        return cls(
            coating_type=d.get('coating_type', 'none'),
            thickness_um=d.get('thickness_um', 0.0),
            ior=d.get('ior', 1.5),
            ior_imaginary=d.get('ior_imaginary', 0.0),
            roughness_nm=d.get('roughness_nm', 0.0),
            coverage_fraction=d.get('coverage_fraction', 1.0),
        )


@dataclass
class FiberSurfaceProperties:
    """Surface microstructure properties for fiber cuticle/scale modeling.
    
    Based on literature classifications of fiber surface features.
    Critical for accurate scattering in both ray and wave simulations.
    
    Scale/Cuticle margin types:
        'smooth', 'crenate', 'rippled', 'scalloped', 'dentate'
    
    Scale distance/spacing:
        'distant', 'near', 'close'
    
    Scale patterns:
        'none' - smooth synthetic fibers
        'simple_coronal' - simple ring pattern
        'diamond_petal', 'narrow_diamond_petal', 'broad_petal' - petal patterns
        'regular_mosaic', 'flattened_irregular_mosaic' - mosaic patterns  
        'regular_wave', 'irregular_wave' - wave patterns
        'single_chevron', 'double_chevron' - chevron patterns
        'streaked', 'transitional' - specialized patterns
    
    References:
        - Hausman (1920) - Mammalian hair scale patterns
        - Wildman (1954) - Textile fiber microscopy
        - Robbins (2012) - Chemical and physical behavior of human hair
        - Popescu & Höcker (2007) - Hair damage mechanisms
    """
    # Scale/cuticle pattern classification
    scale_pattern: str = 'none'          # Pattern type (see docstring)
    scale_margin: str = 'smooth'         # Margin shape at scale edges
    scale_distance: str = 'none'         # Spacing between scale margins
    
    # Physical scale dimensions (micrometers)
    scale_height_um: float = 0.0         # Height of scale edge above surface
    scale_length_um: float = 0.0         # Length of individual scale along fiber
    scale_width_um: float = 0.0          # Width of scale (for non-annular patterns)
    scale_angle_deg: float = 0.0         # Tilt angle of scale from fiber surface
    scale_overlap_percent: float = 0.0   # Overlap between adjacent scales
    
    # Surface roughness measurements
    roughness_rms_nm: float = 5.0        # RMS surface roughness
    roughness_ra_nm: float = 4.0         # Arithmetic mean roughness (Ra)
    roughness_rz_nm: float = 20.0        # Ten-point height (Rz)
    roughness_rsk: float = 0.0           # Skewness (-1 to 1, 0=symmetric)
    roughness_rku: float = 3.0           # Kurtosis (3=Gaussian)
    
    # Spatial frequency content
    correlation_length_um: float = 1.0   # Lateral correlation length
    fractal_dimension: float = 2.1       # Surface fractal dimension (2.0-2.5)
    
    # Spectral roughness for wave optics (PSD parameters)
    psd_amplitude: float = 1.0           # Power spectral density amplitude
    psd_exponent: float = -2.0           # PSD power law exponent
    
    def to_dict(self) -> dict:
        return {
            'scale_pattern': self.scale_pattern,
            'scale_margin': self.scale_margin,
            'scale_distance': self.scale_distance,
            'scale_height_um': float(self.scale_height_um),
            'scale_length_um': float(self.scale_length_um),
            'scale_width_um': float(self.scale_width_um),
            'scale_angle_deg': float(self.scale_angle_deg),
            'scale_overlap_percent': float(self.scale_overlap_percent),
            'roughness_rms_nm': float(self.roughness_rms_nm),
            'roughness_ra_nm': float(self.roughness_ra_nm),
            'roughness_rz_nm': float(self.roughness_rz_nm),
            'roughness_rsk': float(self.roughness_rsk),
            'roughness_rku': float(self.roughness_rku),
            'correlation_length_um': float(self.correlation_length_um),
            'fractal_dimension': float(self.fractal_dimension),
            'psd_amplitude': float(self.psd_amplitude),
            'psd_exponent': float(self.psd_exponent),
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> 'FiberSurfaceProperties':
        return cls(
            scale_pattern=d.get('scale_pattern', 'none'),
            scale_margin=d.get('scale_margin', 'smooth'),
            scale_distance=d.get('scale_distance', 'none'),
            scale_height_um=d.get('scale_height_um', 0.0),
            scale_length_um=d.get('scale_length_um', 0.0),
            scale_width_um=d.get('scale_width_um', 0.0),
            scale_angle_deg=d.get('scale_angle_deg', 0.0),
            scale_overlap_percent=d.get('scale_overlap_percent', 0.0),
            roughness_rms_nm=d.get('roughness_rms_nm', 5.0),
            roughness_ra_nm=d.get('roughness_ra_nm', 4.0),
            roughness_rz_nm=d.get('roughness_rz_nm', 20.0),
            roughness_rsk=d.get('roughness_rsk', 0.0),
            roughness_rku=d.get('roughness_rku', 3.0),
            correlation_length_um=d.get('correlation_length_um', 1.0),
            fractal_dimension=d.get('fractal_dimension', 2.1),
            psd_amplitude=d.get('psd_amplitude', 1.0),
            psd_exponent=d.get('psd_exponent', -2.0),
        )


# Surface property presets based on literature values
SURFACE_PRESETS: Dict[str, FiberSurfaceProperties] = {
    # Natural protein fibers with cuticle scales
    'wool_fine': FiberSurfaceProperties(
        scale_pattern='regular_wave',
        scale_margin='crenate',
        scale_distance='near',
        scale_height_um=0.8,
        scale_length_um=8.0,
        scale_angle_deg=4.0,
        scale_overlap_percent=15.0,
        roughness_rms_nm=180.0,
        roughness_ra_nm=140.0,
        roughness_rz_nm=800.0,
        correlation_length_um=3.0,
    ),
    'wool_coarse': FiberSurfaceProperties(
        scale_pattern='irregular_wave',
        scale_margin='rippled',
        scale_distance='distant',
        scale_height_um=1.2,
        scale_length_um=12.0,
        scale_angle_deg=6.0,
        scale_overlap_percent=10.0,
        roughness_rms_nm=250.0,
        roughness_ra_nm=200.0,
        roughness_rz_nm=1100.0,
        correlation_length_um=5.0,
    ),
    'cashmere': FiberSurfaceProperties(
        scale_pattern='regular_wave',
        scale_margin='smooth',
        scale_distance='near',
        scale_height_um=0.5,
        scale_length_um=7.0,
        scale_angle_deg=2.5,
        scale_overlap_percent=20.0,
        roughness_rms_nm=120.0,
        roughness_ra_nm=95.0,
        roughness_rz_nm=500.0,
        correlation_length_um=2.5,
    ),
    'mohair': FiberSurfaceProperties(
        scale_pattern='flattened_irregular_mosaic',
        scale_margin='smooth',
        scale_distance='distant',
        scale_height_um=0.4,
        scale_length_um=10.0,
        scale_angle_deg=2.0,
        scale_overlap_percent=8.0,
        roughness_rms_nm=80.0,
        roughness_ra_nm=65.0,
        roughness_rz_nm=350.0,
        correlation_length_um=4.0,
    ),
    'alpaca': FiberSurfaceProperties(
        scale_pattern='regular_wave',
        scale_margin='crenate',
        scale_distance='near',
        scale_height_um=0.6,
        scale_length_um=9.0,
        scale_angle_deg=3.0,
        scale_overlap_percent=12.0,
        roughness_rms_nm=100.0,
        roughness_ra_nm=80.0,
        roughness_rz_nm=450.0,
        correlation_length_um=3.5,
    ),
    'human_hair': FiberSurfaceProperties(
        scale_pattern='flattened_irregular_mosaic',
        scale_margin='crenate',
        scale_distance='near',
        scale_height_um=0.5,
        scale_length_um=6.0,
        scale_angle_deg=3.5,
        scale_overlap_percent=12.0,
        roughness_rms_nm=150.0,
        roughness_ra_nm=120.0,
        roughness_rz_nm=650.0,
        correlation_length_um=2.0,
    ),
    
    # Silk fibers (smooth with sericin coating)
    'silk_raw': FiberSurfaceProperties(
        scale_pattern='none',
        scale_margin='smooth',
        scale_distance='none',
        roughness_rms_nm=45.0,
        roughness_ra_nm=35.0,
        roughness_rz_nm=180.0,
        correlation_length_um=0.8,
        fractal_dimension=2.05,
    ),
    'silk_degummed': FiberSurfaceProperties(
        scale_pattern='none',
        scale_margin='smooth',
        scale_distance='none',
        roughness_rms_nm=25.0,
        roughness_ra_nm=20.0,
        roughness_rz_nm=100.0,
        correlation_length_um=0.5,
        fractal_dimension=2.02,
    ),
    
    # Plant/cellulose fibers (various surface structures)
    'cotton_mature': FiberSurfaceProperties(
        scale_pattern='none',
        scale_margin='smooth',
        scale_distance='none',
        roughness_rms_nm=35.0,
        roughness_ra_nm=28.0,
        roughness_rz_nm=140.0,
        roughness_rsk=0.2,  # Slightly positive skew
        correlation_length_um=1.2,
        fractal_dimension=2.15,
    ),
    'cotton_immature': FiberSurfaceProperties(
        scale_pattern='none',
        scale_margin='smooth',
        scale_distance='none',
        roughness_rms_nm=50.0,
        roughness_ra_nm=40.0,
        roughness_rz_nm=200.0,
        roughness_rsk=0.3,
        correlation_length_um=1.5,
        fractal_dimension=2.2,
    ),
    'linen_raw': FiberSurfaceProperties(
        scale_pattern='streaked',
        scale_margin='smooth',
        scale_distance='none',
        roughness_rms_nm=60.0,
        roughness_ra_nm=48.0,
        roughness_rz_nm=250.0,
        correlation_length_um=2.0,
        fractal_dimension=2.18,
    ),
    'hemp': FiberSurfaceProperties(
        scale_pattern='streaked',
        scale_margin='rippled',
        scale_distance='none',
        roughness_rms_nm=80.0,
        roughness_ra_nm=65.0,
        roughness_rz_nm=350.0,
        correlation_length_um=2.5,
        fractal_dimension=2.22,
    ),
    'jute': FiberSurfaceProperties(
        scale_pattern='streaked',
        scale_margin='rippled',
        scale_distance='none',
        roughness_rms_nm=100.0,
        roughness_ra_nm=80.0,
        roughness_rz_nm=450.0,
        correlation_length_um=3.0,
        fractal_dimension=2.25,
    ),
    
    # Regenerated cellulose fibers
    'rayon_viscose': FiberSurfaceProperties(
        scale_pattern='streaked',
        scale_margin='smooth',
        scale_distance='none',
        roughness_rms_nm=40.0,
        roughness_ra_nm=32.0,
        roughness_rz_nm=160.0,
        correlation_length_um=1.0,
        fractal_dimension=2.08,
    ),
    'lyocell': FiberSurfaceProperties(
        scale_pattern='none',
        scale_margin='smooth',
        scale_distance='none',
        roughness_rms_nm=15.0,
        roughness_ra_nm=12.0,
        roughness_rz_nm=60.0,
        correlation_length_um=0.6,
        fractal_dimension=2.03,
    ),
    'modal': FiberSurfaceProperties(
        scale_pattern='none',
        scale_margin='smooth',
        scale_distance='none',
        roughness_rms_nm=20.0,
        roughness_ra_nm=16.0,
        roughness_rz_nm=80.0,
        correlation_length_um=0.7,
        fractal_dimension=2.04,
    ),
    
    # Synthetic fibers (very smooth, process-dependent)
    'polyester_standard': FiberSurfaceProperties(
        scale_pattern='none',
        scale_margin='smooth',
        scale_distance='none',
        roughness_rms_nm=8.0,
        roughness_ra_nm=6.0,
        roughness_rz_nm=35.0,
        correlation_length_um=0.3,
        fractal_dimension=2.01,
    ),
    'polyester_textured': FiberSurfaceProperties(
        scale_pattern='none',
        scale_margin='smooth',
        scale_distance='none',
        roughness_rms_nm=25.0,
        roughness_ra_nm=20.0,
        roughness_rz_nm=100.0,
        correlation_length_um=0.5,
        fractal_dimension=2.05,
    ),
    'nylon_standard': FiberSurfaceProperties(
        scale_pattern='none',
        scale_margin='smooth',
        scale_distance='none',
        roughness_rms_nm=10.0,
        roughness_ra_nm=8.0,
        roughness_rz_nm=45.0,
        correlation_length_um=0.35,
        fractal_dimension=2.02,
    ),
    'acrylic': FiberSurfaceProperties(
        scale_pattern='none',
        scale_margin='smooth',
        scale_distance='none',
        roughness_rms_nm=12.0,
        roughness_ra_nm=10.0,
        roughness_rz_nm=50.0,
        correlation_length_um=0.4,
        fractal_dimension=2.03,
    ),
    'polypropylene': FiberSurfaceProperties(
        scale_pattern='none',
        scale_margin='smooth',
        scale_distance='none',
        roughness_rms_nm=6.0,
        roughness_ra_nm=5.0,
        roughness_rz_nm=25.0,
        correlation_length_um=0.25,
        fractal_dimension=2.01,
    ),
    
    # Specialty fibers
    'carbon_fiber': FiberSurfaceProperties(
        scale_pattern='streaked',
        scale_margin='smooth',
        scale_distance='none',
        roughness_rms_nm=30.0,
        roughness_ra_nm=24.0,
        roughness_rz_nm=120.0,
        correlation_length_um=0.8,
        fractal_dimension=2.1,
    ),
    'glass_fiber': FiberSurfaceProperties(
        scale_pattern='none',
        scale_margin='smooth',
        scale_distance='none',
        roughness_rms_nm=2.0,
        roughness_ra_nm=1.5,
        roughness_rz_nm=8.0,
        correlation_length_um=0.15,
        fractal_dimension=2.0,
    ),
}


@dataclass
class FiberOpticalParams:
    """Comprehensive optical parameters for a fiber material.
    
    Supports both isotropic and birefringent (anisotropic) materials.
    Used for ray tracing and wave optics simulations.
    """
    # Core optical properties
    n_parallel: float = 1.55         # IOR parallel to fiber axis (η∥)
    n_perpendicular: float = 1.55    # IOR perpendicular to fiber axis (η⊥)
    n_imaginary: float = 0.0         # Extinction coefficient k (absorption)
    
    # Dispersion (Cauchy model: n(λ) = A + B/λ² + C/λ⁴)
    cauchy_A: float = 1.55           # Base refractive index
    cauchy_B: float = 0.006          # First dispersion term (μm²)
    cauchy_C: float = -1e-5          # Second dispersion term (μm⁴)
    
    # Surface properties
    roughness_longitudinal: float = 0.1   # Along fiber axis
    roughness_azimuthal: float = 0.3      # Around fiber circumference
    roughness_rms_nm: float = 10.0        # Physical RMS roughness
    
    # Scattering
    subsurface_scattering: float = 0.0    # Internal scattering coefficient
    anisotropy_g: float = 0.0             # Henyey-Greenstein g parameter (-1 to 1)
    
    def to_dict(self) -> dict:
        return {
            'n_parallel': float(self.n_parallel),
            'n_perpendicular': float(self.n_perpendicular),
            'n_imaginary': float(self.n_imaginary),
            'cauchy_A': float(self.cauchy_A),
            'cauchy_B': float(self.cauchy_B),
            'cauchy_C': float(self.cauchy_C),
            'roughness_longitudinal': float(self.roughness_longitudinal),
            'roughness_azimuthal': float(self.roughness_azimuthal),
            'roughness_rms_nm': float(self.roughness_rms_nm),
            'subsurface_scattering': float(self.subsurface_scattering),
            'anisotropy_g': float(self.anisotropy_g),
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> 'FiberOpticalParams':
        return cls(
            n_parallel=d.get('n_parallel', 1.55),
            n_perpendicular=d.get('n_perpendicular', 1.55),
            n_imaginary=d.get('n_imaginary', 0.0),
            cauchy_A=d.get('cauchy_A', 1.55),
            cauchy_B=d.get('cauchy_B', 0.006),
            cauchy_C=d.get('cauchy_C', -1e-5),
            roughness_longitudinal=d.get('roughness_longitudinal', 0.1),
            roughness_azimuthal=d.get('roughness_azimuthal', 0.3),
            roughness_rms_nm=d.get('roughness_rms_nm', 10.0),
            subsurface_scattering=d.get('subsurface_scattering', 0.0),
            anisotropy_g=d.get('anisotropy_g', 0.0),
        )
    
    @property
    def n_average(self) -> float:
        """Average refractive index."""
        return (self.n_parallel + self.n_perpendicular) / 2.0
    
    @property
    def birefringence(self) -> float:
        """Birefringence Δn = n∥ - n⊥."""
        return self.n_parallel - self.n_perpendicular
    
    def n_at_wavelength(self, wavelength_um: float) -> float:
        """Calculate refractive index at given wavelength using Cauchy model."""
        return self.cauchy_A + self.cauchy_B / (wavelength_um**2) + self.cauchy_C / (wavelength_um**4)


@dataclass 
class FiberMaterialProperties:
    """Complete material specification for a fiber.
    
    Combines all optical, physical, and treatment properties needed
    for comprehensive simulation.
    """
    # Identity
    material_name: str = 'generic'   # e.g., 'cotton', 'silk', 'polyester'
    
    # Physical properties
    density_g_cm3: float = 1.5       # Fiber density
    diameter_um: float = 10.0        # Typical fiber diameter
    
    # Optical properties (core)
    optical: FiberOpticalParams = field(default_factory=FiberOpticalParams)
    
    # Surface microstructure
    surface: FiberSurfaceProperties = field(default_factory=FiberSurfaceProperties)
    
    # Dye/colorant
    dye: DyeProperties = field(default_factory=DyeProperties)
    
    # Surface coating
    coating: CoatingProperties = field(default_factory=CoatingProperties)
    
    # Color (for ray tracing preview)
    base_color_rgb: Tuple[float, float, float] = (0.8, 0.8, 0.8)
    
    def to_dict(self) -> dict:
        return {
            'material_name': self.material_name,
            'density_g_cm3': float(self.density_g_cm3),
            'diameter_um': float(self.diameter_um),
            'optical': self.optical.to_dict(),
            'surface': self.surface.to_dict(),
            'dye': self.dye.to_dict(),
            'coating': self.coating.to_dict(),
            'base_color_rgb': list(self.base_color_rgb),
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> 'FiberMaterialProperties':
        return cls(
            material_name=d.get('material_name', 'generic'),
            density_g_cm3=d.get('density_g_cm3', 1.5),
            diameter_um=d.get('diameter_um', 10.0),
            optical=FiberOpticalParams.from_dict(d.get('optical', {})),
            surface=FiberSurfaceProperties.from_dict(d.get('surface', {})),
            dye=DyeProperties.from_dict(d.get('dye', {})),
            coating=CoatingProperties.from_dict(d.get('coating', {})),
            base_color_rgb=tuple(d.get('base_color_rgb', [0.8, 0.8, 0.8])),
        )


# Preset material properties from literature
# Surface roughness values based on AFM/SEM studies in textile research
MATERIAL_PRESETS: Dict[str, FiberMaterialProperties] = {
    'cotton': FiberMaterialProperties(
        material_name='cotton',
        density_g_cm3=1.52,
        diameter_um=17.0,
        optical=FiberOpticalParams(
            n_parallel=1.578, n_perpendicular=1.532,
            cauchy_A=1.555, cauchy_B=0.006, cauchy_C=-1e-5,
            roughness_longitudinal=0.15, roughness_azimuthal=0.35,
            roughness_rms_nm=35.0,  # AFM: 30-45nm typical for mature cotton
        ),
        surface=FiberSurfaceProperties(
            scale_pattern='none',
            scale_margin='smooth',
            scale_distance='none',
            roughness_rms_nm=35.0,
            roughness_ra_nm=28.0,
            roughness_rz_nm=140.0,
            roughness_rsk=0.2,
            correlation_length_um=1.2,
            fractal_dimension=2.15,
        ),
        dye=DyeProperties(dye_type='reactive', extinction_coeff=0.01),
        base_color_rgb=(0.9, 0.88, 0.85),
    ),
    'silk': FiberMaterialProperties(
        material_name='silk',
        density_g_cm3=1.34,
        diameter_um=7.5,
        optical=FiberOpticalParams(
            n_parallel=1.591, n_perpendicular=1.538,
            cauchy_A=1.565, cauchy_B=0.008, cauchy_C=-1e-5,
            roughness_longitudinal=0.08, roughness_azimuthal=0.25,
            roughness_rms_nm=25.0,  # Degummed silk: 20-30nm
        ),
        surface=FiberSurfaceProperties(
            scale_pattern='none',
            scale_margin='smooth',
            scale_distance='none',
            roughness_rms_nm=25.0,
            roughness_ra_nm=20.0,
            roughness_rz_nm=100.0,
            correlation_length_um=0.5,
            fractal_dimension=2.02,
        ),
        coating=CoatingProperties(
            coating_type='sericin', thickness_um=0.8, ior=1.50,
            roughness_nm=45.0,  # Raw silk with sericin is rougher
        ),
        dye=DyeProperties(dye_type='reactive', extinction_coeff=0.01),
        base_color_rgb=(0.95, 0.93, 0.88),
    ),
    'polyester': FiberMaterialProperties(
        material_name='polyester',
        density_g_cm3=1.39,
        diameter_um=10.0,
        optical=FiberOpticalParams(
            n_parallel=1.73, n_perpendicular=1.54,
            cauchy_A=1.635, cauchy_B=0.01, cauchy_C=-2e-5,
            roughness_longitudinal=0.05, roughness_azimuthal=0.15,
            roughness_rms_nm=8.0,  # Very smooth melt-spun fiber: 5-12nm
        ),
        surface=FiberSurfaceProperties(
            scale_pattern='none',
            scale_margin='smooth',
            scale_distance='none',
            roughness_rms_nm=8.0,
            roughness_ra_nm=6.0,
            roughness_rz_nm=35.0,
            correlation_length_um=0.3,
            fractal_dimension=2.01,
        ),
        dye=DyeProperties(dye_type='disperse', extinction_coeff=0.15),
        base_color_rgb=(0.92, 0.92, 0.95),
    ),
    'wool': FiberMaterialProperties(
        material_name='wool',
        density_g_cm3=1.31,
        diameter_um=32.0,
        optical=FiberOpticalParams(
            n_parallel=1.553, n_perpendicular=1.542,
            cauchy_A=1.548, cauchy_B=0.005, cauchy_C=-1e-5,
            roughness_longitudinal=0.12, roughness_azimuthal=0.30,
            roughness_rms_nm=180.0,  # Scale edges dominate: 150-250nm
        ),
        surface=FiberSurfaceProperties(
            # Wool has prominent cuticle scales - key for scattering
            scale_pattern='regular_wave',
            scale_margin='crenate',
            scale_distance='near',
            scale_height_um=0.8,           # Scale edge height
            scale_length_um=8.0,           # Scale length along fiber
            scale_angle_deg=4.0,           # Tilt angle from surface
            scale_overlap_percent=15.0,    # Adjacent scale overlap
            roughness_rms_nm=180.0,
            roughness_ra_nm=140.0,
            roughness_rz_nm=800.0,
            correlation_length_um=3.0,
            fractal_dimension=2.2,
        ),
        dye=DyeProperties(dye_type='acid', extinction_coeff=0.012),
        base_color_rgb=(0.88, 0.85, 0.80),
    ),
    'nylon': FiberMaterialProperties(
        material_name='nylon',
        density_g_cm3=1.14,
        diameter_um=12.5,
        optical=FiberOpticalParams(
            n_parallel=1.58, n_perpendicular=1.52,
            cauchy_A=1.55, cauchy_B=0.007, cauchy_C=-1e-5,
            roughness_longitudinal=0.08, roughness_azimuthal=0.20,
            roughness_rms_nm=10.0,  # Smooth synthetic: 8-15nm
        ),
        surface=FiberSurfaceProperties(
            scale_pattern='none',
            scale_margin='smooth',
            scale_distance='none',
            roughness_rms_nm=10.0,
            roughness_ra_nm=8.0,
            roughness_rz_nm=45.0,
            correlation_length_um=0.35,
            fractal_dimension=2.02,
        ),
        dye=DyeProperties(dye_type='acid', extinction_coeff=0.012),
        base_color_rgb=(0.93, 0.93, 0.90),
    ),
    'rayon': FiberMaterialProperties(
        material_name='rayon',
        density_g_cm3=1.52,
        diameter_um=13.5,
        optical=FiberOpticalParams(
            n_parallel=1.54, n_perpendicular=1.52,
            cauchy_A=1.53, cauchy_B=0.006, cauchy_C=-1e-5,
            roughness_longitudinal=0.10, roughness_azimuthal=0.28,
            roughness_rms_nm=40.0,  # Viscose rayon: 35-50nm (striated surface)
        ),
        surface=FiberSurfaceProperties(
            scale_pattern='streaked',  # Longitudinal striations from spinning
            scale_margin='smooth',
            scale_distance='none',
            roughness_rms_nm=40.0,
            roughness_ra_nm=32.0,
            roughness_rz_nm=160.0,
            correlation_length_um=1.0,
            fractal_dimension=2.08,
        ),
        dye=DyeProperties(dye_type='reactive', extinction_coeff=0.01),
        base_color_rgb=(0.90, 0.88, 0.85),
    ),
    'linen': FiberMaterialProperties(
        material_name='linen',
        density_g_cm3=1.50,
        diameter_um=18.0,
        optical=FiberOpticalParams(
            n_parallel=1.596, n_perpendicular=1.528,
            cauchy_A=1.562, cauchy_B=0.007, cauchy_C=-1e-5,
            roughness_longitudinal=0.14, roughness_azimuthal=0.32,
            roughness_rms_nm=60.0,  # Bast fiber: 50-80nm
        ),
        surface=FiberSurfaceProperties(
            scale_pattern='streaked',
            scale_margin='smooth',
            scale_distance='none',
            roughness_rms_nm=60.0,
            roughness_ra_nm=48.0,
            roughness_rz_nm=250.0,
            correlation_length_um=2.0,
            fractal_dimension=2.18,
        ),
        dye=DyeProperties(dye_type='reactive', extinction_coeff=0.01),
        base_color_rgb=(0.87, 0.85, 0.78),
    ),
    'acrylic': FiberMaterialProperties(
        material_name='acrylic',
        density_g_cm3=1.18,
        diameter_um=15.0,
        optical=FiberOpticalParams(
            n_parallel=1.52, n_perpendicular=1.52,
            cauchy_A=1.52, cauchy_B=0.005, cauchy_C=-1e-5,
            roughness_longitudinal=0.06, roughness_azimuthal=0.18,
            roughness_rms_nm=12.0,  # Smooth acrylic: 10-15nm
        ),
        surface=FiberSurfaceProperties(
            scale_pattern='none',
            scale_margin='smooth',
            scale_distance='none',
            roughness_rms_nm=12.0,
            roughness_ra_nm=10.0,
            roughness_rz_nm=50.0,
            correlation_length_um=0.4,
            fractal_dimension=2.03,
        ),
        dye=DyeProperties(dye_type='disperse', extinction_coeff=0.08),
        base_color_rgb=(0.94, 0.94, 0.96),
    ),
    # Additional specialty materials with surface data
    'cashmere': FiberMaterialProperties(
        material_name='cashmere',
        density_g_cm3=1.30,
        diameter_um=16.0,  # Fine cashmere: 14-18μm
        optical=FiberOpticalParams(
            n_parallel=1.55, n_perpendicular=1.54,
            cauchy_A=1.545, cauchy_B=0.005, cauchy_C=-1e-5,
            roughness_longitudinal=0.10, roughness_azimuthal=0.25,
            roughness_rms_nm=120.0,
        ),
        surface=FiberSurfaceProperties(
            scale_pattern='regular_wave',
            scale_margin='smooth',
            scale_distance='near',
            scale_height_um=0.5,
            scale_length_um=7.0,
            scale_angle_deg=2.5,
            scale_overlap_percent=20.0,
            roughness_rms_nm=120.0,
            roughness_ra_nm=95.0,
            roughness_rz_nm=500.0,
            correlation_length_um=2.5,
        ),
        dye=DyeProperties(dye_type='acid', extinction_coeff=0.012),
        base_color_rgb=(0.92, 0.90, 0.86),
    ),
    'mohair': FiberMaterialProperties(
        material_name='mohair',
        density_g_cm3=1.32,
        diameter_um=30.0,  # Adult mohair: 25-40μm
        optical=FiberOpticalParams(
            n_parallel=1.55, n_perpendicular=1.54,
            cauchy_A=1.545, cauchy_B=0.005, cauchy_C=-1e-5,
            roughness_longitudinal=0.08, roughness_azimuthal=0.20,
            roughness_rms_nm=80.0,
        ),
        surface=FiberSurfaceProperties(
            scale_pattern='flattened_irregular_mosaic',
            scale_margin='smooth',
            scale_distance='distant',
            scale_height_um=0.4,
            scale_length_um=10.0,
            scale_angle_deg=2.0,
            scale_overlap_percent=8.0,
            roughness_rms_nm=80.0,
            roughness_ra_nm=65.0,
            roughness_rz_nm=350.0,
            correlation_length_um=4.0,
        ),
        dye=DyeProperties(dye_type='acid', extinction_coeff=0.012),
        base_color_rgb=(0.95, 0.94, 0.92),
    ),
    'alpaca': FiberMaterialProperties(
        material_name='alpaca',
        density_g_cm3=1.31,
        diameter_um=24.0,  # Baby alpaca: 20-23μm, standard: 24-30μm
        optical=FiberOpticalParams(
            n_parallel=1.55, n_perpendicular=1.54,
            cauchy_A=1.545, cauchy_B=0.005, cauchy_C=-1e-5,
            roughness_longitudinal=0.09, roughness_azimuthal=0.22,
            roughness_rms_nm=100.0,
        ),
        surface=FiberSurfaceProperties(
            scale_pattern='regular_wave',
            scale_margin='crenate',
            scale_distance='near',
            scale_height_um=0.6,
            scale_length_um=9.0,
            scale_angle_deg=3.0,
            scale_overlap_percent=12.0,
            roughness_rms_nm=100.0,
            roughness_ra_nm=80.0,
            roughness_rz_nm=450.0,
            correlation_length_um=3.5,
        ),
        dye=DyeProperties(dye_type='acid', extinction_coeff=0.012),
        base_color_rgb=(0.85, 0.80, 0.72),
    ),
    'lyocell': FiberMaterialProperties(
        material_name='lyocell',
        density_g_cm3=1.52,
        diameter_um=12.0,
        optical=FiberOpticalParams(
            n_parallel=1.54, n_perpendicular=1.52,
            cauchy_A=1.53, cauchy_B=0.006, cauchy_C=-1e-5,
            roughness_longitudinal=0.06, roughness_azimuthal=0.15,
            roughness_rms_nm=15.0,  # Very smooth regenerated cellulose
        ),
        surface=FiberSurfaceProperties(
            scale_pattern='none',
            scale_margin='smooth',
            scale_distance='none',
            roughness_rms_nm=15.0,
            roughness_ra_nm=12.0,
            roughness_rz_nm=60.0,
            correlation_length_um=0.6,
            fractal_dimension=2.03,
        ),
        dye=DyeProperties(dye_type='reactive', extinction_coeff=0.01),
        base_color_rgb=(0.92, 0.90, 0.88),
    ),
}


@dataclass
class FiberVoid:
    """Internal void/cavity within a fiber"""
    x_offset: float  # Offset from fiber center (fraction of radius, -1 to 1)
    y_offset: float
    scale: float     # Size relative to fiber radius (0-1)
    rotation: float  # Rotation angle
    wavelets: np.ndarray  # Shape coefficients
    # Optional: medium inside the void (air, water, etc.)
    void_medium_ior: float = 1.0  # IOR of medium filling the void
    
    def to_dict(self):
        return {
            'x_offset': float(self.x_offset),
            'y_offset': float(self.y_offset),
            'scale': float(self.scale),
            'rotation': float(self.rotation),
            'wavelets': self.wavelets.tolist(),
            'void_medium_ior': float(self.void_medium_ior),
        }
    
    @classmethod
    def from_dict(cls, d):
        return cls(
            x_offset=d['x_offset'],
            y_offset=d['y_offset'],
            scale=d['scale'],
            rotation=d['rotation'],
            wavelets=np.array(d['wavelets']),
            void_medium_ior=d.get('void_medium_ior', 1.0),
        )


@dataclass
class FiberLayer:
    """Concentric layer within a fiber (coating, core, cladding, dye zone)"""
    scale: float           # Size relative to outer boundary (0-1, 1=same as boundary)
    wavelets: np.ndarray   # Shape coefficients (can differ from boundary)
    layer_type: str        # 'coating', 'core', 'cladding', 'dye_zone', 'primary_wall', 'secondary_wall'
    thickness_um: float    # Physical thickness in micrometers
    material: str = ''     # Optional material identifier
    ior: float = 1.5       # Index of refraction for this layer
    ior_imaginary: float = 0.0  # Absorption (extinction coefficient)
    # Dye properties for dye_zone layers
    dye_concentration: float = 0.0  # Relative dye concentration (0-1)
    
    def to_dict(self):
        return {
            'scale': float(self.scale),
            'wavelets': self.wavelets.tolist(),
            'layer_type': self.layer_type,
            'thickness_um': float(self.thickness_um),
            'material': self.material,
            'ior': float(self.ior),
            'ior_imaginary': float(self.ior_imaginary),
            'dye_concentration': float(self.dye_concentration),
        }
    
    @classmethod
    def from_dict(cls, d):
        return cls(
            scale=d['scale'],
            wavelets=np.array(d['wavelets']),
            layer_type=d['layer_type'],
            thickness_um=d['thickness_um'],
            material=d.get('material', ''),
            ior=d.get('ior', 1.5),
            ior_imaginary=d.get('ior_imaginary', 0.0),
            dye_concentration=d.get('dye_concentration', 0.0),
        )


@dataclass
class CompactFiber:
    """Multi-component fiber representation with boundary, voids, layers, and material properties"""
    x: float
    y: float
    scale: float
    rotation: float
    wavelets: np.ndarray  # Main outer boundary
    voids: List[FiberVoid] = field(default_factory=list)    # Internal voids/cavities
    layers: List[FiberLayer] = field(default_factory=list)  # Concentric layers
    # Comprehensive material properties (optional, can be None for backwards compat)
    material_props: Optional[FiberMaterialProperties] = None
    
    def to_dict(self):
        d = {
            'x': float(self.x),
            'y': float(self.y),
            'scale': float(self.scale),
            'rotation': float(self.rotation),
            'wavelets': self.wavelets.tolist(),
            'voids': [v.to_dict() for v in self.voids],
            'layers': [l.to_dict() for l in self.layers],
        }
        if self.material_props is not None:
            d['material_props'] = self.material_props.to_dict()
        return d
    
    @classmethod
    def from_dict(cls, d):
        """Reconstruct CompactFiber from dictionary (for loading from JSON)"""
        voids = [FiberVoid.from_dict(v) for v in d.get('voids', [])]
        layers = [FiberLayer.from_dict(l) for l in d.get('layers', [])]
        material_props = None
        if 'material_props' in d:
            material_props = FiberMaterialProperties.from_dict(d['material_props'])
        return cls(
            x=d['x'],
            y=d['y'],
            scale=d['scale'],
            rotation=d['rotation'],
            wavelets=np.array(d['wavelets']),
            voids=voids,
            layers=layers,
            material_props=material_props,
        )


@dataclass
class Distribution:
    """Fiber distribution with comprehensive metadata for simulations."""
    shape: str
    radius: float
    fibers: List[CompactFiber] = field(default_factory=list)
    n_coeffs: int = 8
    ply_assignments: Optional[List[int]] = None  # Ply index for each fiber (-1 = flyaway)
    # Comprehensive simulation metadata
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Global material properties (used if fibers don't have individual props)
    global_material: Optional[FiberMaterialProperties] = None
    
    def save(self, path: str):
        data = {
            'shape': self.shape,
            'radius': float(self.radius),
            'n_coeffs': self.n_coeffs,
            'n_fibers': len(self.fibers),
            'fibers': [f.to_dict() for f in self.fibers]
        }
        if self.ply_assignments is not None:
            data['ply_assignments'] = list(self.ply_assignments)
        if self.metadata:
            data['metadata'] = self.metadata
        if self.global_material is not None:
            data['global_material'] = self.global_material.to_dict()
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: str):
        """Load distribution from JSON file"""
        with open(path, 'r') as f:
            data = json.load(f)
        fibers = [CompactFiber.from_dict(fd) for fd in data.get('fibers', [])]
        global_material = None
        if 'global_material' in data:
            global_material = FiberMaterialProperties.from_dict(data['global_material'])
        return cls(
            shape=data['shape'],
            radius=data['radius'],
            fibers=fibers,
            n_coeffs=data.get('n_coeffs', 8),
            ply_assignments=data.get('ply_assignments'),
            metadata=data.get('metadata', {}),
            global_material=global_material,
        )
    
    def bytes_total(self):
        return len(self.fibers) * (32 + self.n_coeffs * 8)


class FastCodec:
    """Fast wavelet encode/decode"""
    
    def __init__(self, n_coeffs=8):
        self.n_coeffs = n_coeffs
        self.shapes = {
            'circular': lambda t, p=None: np.ones_like(t),
            'ellipse': lambda t, p=None: 1.0 / np.sqrt(
                (np.cos(t) / max(p[0] if p else 1.5, 0.1))**2 + 
                (np.sin(t) / max(p[1] if p and len(p) > 1 else 1.0, 0.1))**2
            ),
            'trilobal': lambda t, p=None: self._trilobal_shape(t, p),
            'dog_bone': lambda t, p=None: self._dog_bone_shape(t, p),
            # Square: p[0] is corner_rounding (0-1), converted to superellipse exponent
            'square': lambda t, p=None: self._square_shape(t, p),
            'scalloped': lambda t, p=None: 1 + (p[0] if p else 0.15) * np.maximum(0, np.cos((p[1] if p and len(p)>1 else 8) * t))**0.6,
            # Kidney/Bean shape - asymmetric with indentation on one side
            'kidney': lambda t, p=None: self._kidney_shape(t, p),
            # Serrated/irregular oval - oval base with high-frequency noise
            'serrated_oval': lambda t, p=None: self._serrated_oval_shape(t, p),
            # Rounded triangle - for silk fibers
            'rounded_triangle': lambda t, p=None: self._rounded_triangle_shape(t, p),
            # Polygonal - adjustable number of sides
            'polygonal': lambda t, p=None: self._polygonal_shape(t, p),
            # Oval with scales - oval base with scale-like protrusions
            'oval_with_scales': lambda t, p=None: self._oval_with_scales_shape(t, p),
            # Flat oval convoluted - flattened oval with wavy edges
            'flat_oval_convoluted': lambda t, p=None: self._flat_oval_convoluted_shape(t, p),
            # Circular serrated - circular with serrations
            'circular_serrated': lambda t, p=None: self._circular_serrated_shape(t, p),
            # Lima bean smooth - kidney-like but more rounded
            'lima_bean_smooth': lambda t, p=None: self._lima_bean_smooth_shape(t, p),
            # Lima bean serrated - lima bean with serrated edges
            'lima_bean_serrated': lambda t, p=None: self._lima_bean_serrated_shape(t, p),
            # Lobular - multiple lobes
            'lobular': lambda t, p=None: self._lobular_shape(t, p),
            # Flat broad - very flat ellipse
            'flat_broad': lambda t, p=None: self._flat_broad_shape(t, p),
            # Star concertina - star with accordion folds
            'star_concertina': lambda t, p=None: self._star_concertina_shape(t, p),
            # Collapsed tube - C-shaped or collapsed circular
            'collapsed_tube': lambda t, p=None: self._collapsed_tube_shape(t, p),
            # Square with voids - square with indentations
            'square_with_voids': lambda t, p=None: self._square_with_voids_shape(t, p),
        }
    
    def _kidney_shape(self, t, p):
        """Kidney/bean shaped cross-section (cotton fibers)
        Cotton fibers are collapsed tubes creating characteristic U/C/bean shape.
        Deep concave indent on one side creates the kidney appearance.
        
        p[0]: indent_depth (0.5-0.9, default 0.7) - how deep the concave goes (0.9 = very deep U)
        p[1]: aspect (1.3-2.0, default 1.6) - width to height ratio
        p[2]: arm_curve (0.0-0.3, default 0.15) - how much arms curve inward
        """
        indent = p[0] if p else 0.7
        aspect = p[1] if p and len(p) > 1 else 1.6
        arm_curve = p[2] if p and len(p) > 2 else 0.15
        
        cos_t = np.cos(t)
        sin_t = np.sin(t)
        
        # Start with horizontally stretched ellipse
        a = aspect  # horizontal
        b = 1.0     # vertical
        ellipse = (a * b) / np.sqrt((b * cos_t)**2 + (a * sin_t)**2)
        
        # DEEP indent on left side using a power function for sharper cutout
        # The deeper the indent, the more U-shaped
        # Use raised cosine but with much stronger effect
        
        # Angle from the opening (t=pi is center of indent)
        angle_from_left = np.mod(t - np.pi + np.pi, 2*np.pi) - np.pi  # -pi to pi, 0 at left
        
        # Width of the indent region (in radians)
        indent_width = 1.8  # About 100 degrees each side
        
        # Indent profile - deeper and sharper
        # Use a smooth bump that goes deep
        normalized_angle = angle_from_left / indent_width
        in_indent_region = np.abs(normalized_angle) < 1.0
        
        # Raised cosine gives smooth U shape
        indent_profile = np.where(
            in_indent_region,
            0.5 + 0.5 * np.cos(normalized_angle * np.pi),
            0.0
        )
        
        # Apply deep indent - this is where the U shape comes from
        r = ellipse * (1.0 - indent * indent_profile)
        
        # Arm curving - tips of arms curve slightly inward
        arm_region = np.abs(sin_t)
        opening_side = np.maximum(0, -cos_t)  # 1 at left, 0 at right
        arm_tip_curl = arm_curve * arm_region**3 * opening_side
        r = r * (1.0 - arm_tip_curl)
        
        # Ensure no negative or zero values
        r = np.maximum(r, 0.05)
        
        # Normalize
        r = r / np.max(r)
        
        return r
    
    def _trilobal_shape(self, t, p):
        """Trilobal cross-section (Antron nylon fibers)
        Three elongated lobes with nearly parallel sides.
        Uses superellipse math for flat-sided lobes with rounded tips.
        
        p[0]: lobe_length (0.6-0.9, default 0.75) - how far lobes extend
        p[1]: lobe_width (0.12-0.25, default 0.18) - width of each lobe
        """
        lobe_length = p[0] if p else 0.75
        lobe_width = p[1] if p and len(p) > 1 else 0.18
        
        # Three lobes at 90°, 210°, 330°
        lobe_angles = [np.pi/2, np.pi/2 + 2*np.pi/3, np.pi/2 + 4*np.pi/3]
        
        # Compute radius for each lobe and take smooth max
        r_lobes = []
        
        for la in lobe_angles:
            # Rotate coordinates so lobe points along +x
            t_rot = t - la
            
            # Point direction in rotated frame
            px = np.cos(t_rot)
            py = np.sin(t_rot)
            
            # Superellipse with a=lobe_length, b=lobe_width, n=3 (rounded rectangle-ish)
            # |x/a|^n + |y/b|^n = 1
            # For a ray from origin at angle, find intersection:
            # r such that |r*px/a|^n + |r*py/b|^n = 1
            # r^n * (|px/a|^n + |py/b|^n) = 1
            # r = 1 / (|px/a|^n + |py/b|^n)^(1/n)
            
            n = 3.0  # Superellipse exponent (2=ellipse, higher=more rectangular)
            
            term = (np.abs(px) / lobe_length) ** n + (np.abs(py) / lobe_width) ** n
            r_super = 1.0 / (term ** (1.0/n) + 1e-10)
            
            # Only keep the forward half (px > 0)
            # Smooth transition using sigmoid
            forward_mask = 1.0 / (1.0 + np.exp(-20 * px))
            
            r_lobe = r_super * forward_mask
            r_lobes.append(r_lobe)
        
        # Smooth maximum using log-sum-exp
        r_array = np.array(r_lobes)
        softness = 15.0
        r_max = np.max(r_array, axis=0)
        r = np.log(np.sum(np.exp(softness * (r_array - r_max)), axis=0)) / softness + r_max
        
        # Add small center to ensure connectivity
        center_r = lobe_width * 0.8
        r = np.maximum(r, center_r)
        
        # Light smoothing to remove any remaining sharp bits
        kernel_size = max(5, len(t) // 80)
        kernel = np.hanning(kernel_size)
        kernel = kernel / kernel.sum()
        r_pad = np.concatenate([r[-kernel_size:], r, r[:kernel_size]])
        r_smooth = np.convolve(r_pad, kernel, mode='same')[kernel_size:-kernel_size]
        
        # Normalize
        r_smooth = r_smooth / np.max(r_smooth)
        
        return r_smooth
    
    def _dog_bone_shape(self, t, p):
        """Dog-bone/dumbbell shaped cross-section (acrylic/spandex fibers)
        Creates two bulbous ends connected by a pinched waist.
        
        p[0]: waist_pinch (0.2-0.5, default 0.35) - how much the middle is pinched
        p[1]: elongation (1.5-3.0, default 2.2) - length to width ratio
        """
        waist = p[0] if p else 0.35
        elong = p[1] if p and len(p) > 1 else 2.2
        
        # Elongated base ellipse
        base = 1.0 / np.sqrt((np.cos(t) / elong)**2 + np.sin(t)**2)
        
        # Pinch at the waist (top and bottom - 90° and 270°)
        # sin²(t) is maximum at 90° and 270°
        waist_profile = 1.0 - waist * np.sin(t)**2
        
        r = base * waist_profile
        
        return r
    
    def _serrated_oval_shape(self, t, p):
        """Serrated/irregular oval (rayon fibers)
        Uniform serrations around the perimeter.
        
        p[0]: serration_amplitude (0.05-0.15, default 0.08)
        p[1]: serration_frequency (8-16, default 12)
        p[2]: elongation (1.0-1.3, default 1.1)
        """
        amp = p[0] if p else 0.08
        freq = int(p[1]) if p and len(p) > 1 else 12
        elong = p[2] if p and len(p) > 2 else 1.1
        
        # Base oval
        base = 1.0 / np.sqrt((np.cos(t) / elong)**2 + np.sin(t)**2)
        
        # Uniform serrations - single clean frequency
        serration = amp * np.cos(freq * t)
        
        return base * (1 + serration)
    
    def _rounded_triangle_shape(self, t, p):
        """Rounded triangular cross-section (silk fibers)
        Uses Fourier series for proper 3-fold symmetry.
        Silk fibers have triangular cross-section with convex (rounded) sides.
        
        p[0]: rounding (0.0-1.0, default 0.5) - 0=sharp triangle, 1=circle
        p[1]: size_variation (0.9-1.1, default 1.0)
        """
        rounding = p[0] if p else 0.5
        size = p[1] if p and len(p) > 1 else 1.0
        
        # Fourier-based rounded triangle
        # cos(3t) gives 3-fold symmetry (triangle)
        # cos(6t) shapes the corners to be convex
        A = 0.22 * (1.0 - rounding)  # Primary triangular amplitude
        B = 0.05 * (1.0 - rounding)  # Corner convexity (positive = convex sides)
        
        r = 1.0 + A * np.cos(3 * t) + B * np.cos(6 * t)
        
        return r * size
    
    def _polygonal_shape(self, t, p):
        """Polygonal cross-section with flat sides (Flax/linen fibers)
        Creates a clean polygon with distinct flat faces and rounded corners.
        
        p[0]: n_sides (4-8, default 6) - number of sides
        p[1]: rounding (0.0-0.5, default 0.15) - corner rounding
        """
        n_sides = int(p[0]) if p else 6
        rounding = p[1] if p and len(p) > 1 else 0.15
        
        # Use the standard polygon formula based on cosine distance to edges
        # For a regular n-sided polygon: r = cos(pi/n) / cos((theta mod 2pi/n) - pi/n)
        
        # Compute angle within each sector
        sector_angle = 2 * np.pi / n_sides
        # Offset to put flat side at bottom
        t_offset = t + sector_angle / 2
        
        # Which sector are we in?
        sector = np.floor(t_offset / sector_angle) * sector_angle
        # Angle within sector, centered
        angle_in_sector = t_offset - sector - sector_angle / 2
        
        # Distance to edge (flat side)
        r_polygon = np.cos(np.pi / n_sides) / np.cos(angle_in_sector)
        
        # Apply corner rounding by blending with circle
        r = (1.0 - rounding) * r_polygon + rounding * 1.0
        
        # Normalize
        r = r / np.mean(r)
        
        return r
    
    def _oval_with_scales_shape(self, t, p):
        """Oval with scale-like protrusions
        p[0]: scale_amplitude (0.05-0.2, default 0.12)
        p[1]: n_scales (8-20, default 12)
        p[2]: elongation (1.0-1.5, default 1.2)
        """
        amp = p[0] if p else 0.12
        n_scales = int(p[1]) if p and len(p) > 1 else 12
        elong = p[2] if p and len(p) > 2 else 1.2
        
        # Base oval
        base = 1.0 / np.sqrt((np.cos(t) / elong)**2 + np.sin(t)**2)
        
        # Scale-like protrusions (asymmetric bumps)
        scales = amp * np.maximum(0, np.cos(n_scales * t)) ** 2
        
        return base * (1 + scales)
    
    def _flat_oval_convoluted_shape(self, t, p):
        """Flattened oval with wavy/convoluted edges
        p[0]: flatness (2.0-5.0, default 3.0) - higher = flatter
        p[1]: wave_amplitude (0.05-0.15, default 0.1)
        p[2]: wave_frequency (10-20, default 15)
        """
        flatness = p[0] if p else 3.0
        wave_amp = p[1] if p and len(p) > 1 else 0.1
        wave_freq = int(p[2]) if p and len(p) > 2 else 15
        
        # Very flat ellipse
        base = 1.0 / np.sqrt(np.cos(t)**2 + (flatness * np.sin(t))**2)
        
        # Convoluted edges (high-frequency waves)
        convolution = wave_amp * np.sin(wave_freq * t)
        
        return base * (1 + convolution)
    
    def _circular_serrated_shape(self, t, p):
        """Circular with serrated edges
        p[0]: serration_amplitude (0.08-0.2, default 0.12)
        p[1]: serration_frequency (8-16, default 12)
        """
        amp = p[0] if p else 0.12
        freq = int(p[1]) if p and len(p) > 1 else 12
        
        # Circular base
        base = 1.0
        
        # Serrations
        serration = amp * np.cos(freq * t)
        
        return base * (1 + serration)
    
    def _lima_bean_smooth_shape(self, t, p):
        """Lima bean - tall vertical bean shape with curved indent on one side.
        Taller than wide, like a kidney bean standing upright.
        
        p[0]: indent_depth (0.15-0.35, default 0.25) - depth of the concave indent
        p[1]: elongation (1.5-2.5, default 2.0) - height to width ratio
        """
        indent = p[0] if p else 0.25
        elong = p[1] if p and len(p) > 1 else 2.0
        
        # Tall ellipse: larger on vertical (y) axis
        # At t=0 (right): cos(t)=1, sin(t)=0 -> r relates to horizontal
        # At t=pi/2 (top): cos(t)=0, sin(t)=1 -> r relates to vertical
        
        cos_t = np.cos(t)
        sin_t = np.sin(t)
        
        # Ellipse formula in polar: r = ab / sqrt((b*cos)^2 + (a*sin)^2)
        # For tall ellipse: a=1 (x), b=elong (y)
        a = 1.0       # horizontal semi-axis (narrower)
        b = elong     # vertical semi-axis (taller)
        base = (a * b) / np.sqrt((b * cos_t)**2 + (a * sin_t)**2)
        
        # Indent on the LEFT side (at t = pi)
        # Use Gaussian profile centered at pi
        angle_from_left = t - np.pi
        # Wrap to [-pi, pi]
        angle_from_left = np.mod(angle_from_left + np.pi, 2*np.pi) - np.pi
        
        indent_width = 0.8  # Controls how wide the indent region is
        indent_profile = np.exp(-(angle_from_left / indent_width)**2)
        
        r = base * (1.0 - indent * indent_profile)
        
        return r
    
    def _lima_bean_serrated_shape(self, t, p):
        """Lima bean with serrated edges
        p[0]: indent_depth (0.1-0.25, default 0.18)
        p[1]: serration_amplitude (0.05-0.12, default 0.08)
        p[2]: serration_frequency (10-16, default 12)
        """
        indent = p[0] if p else 0.18
        serr_amp = p[1] if p and len(p) > 1 else 0.08
        serr_freq = int(p[2]) if p and len(p) > 2 else 12
        
        # Base lima bean shape (vertically elongated)
        base = self._lima_bean_smooth_shape(t, [indent, 1.8])
        
        # Add serrations
        serration = serr_amp * np.cos(serr_freq * t)
        
        return base * (1 + serration)
    
    def _lobular_shape(self, t, p):
        """Multiple lobes (acetate fibers have lobular cross-section)
        Creates distinct rounded lobes like a clover or cloud shape.
        
        p[0]: lobe_depth (0.2-0.5, default 0.35) - how pronounced the lobes are
        p[1]: n_lobes (3-5, default 4) - number of lobes
        """
        depth = p[0] if p else 0.35
        n_lobes = int(p[1]) if p and len(p) > 1 else 4
        
        # Create smooth bulging lobes using cos with power for rounded bumps
        # Use cos^2 for smoother, rounder lobes (not pointy)
        lobe_pattern = (1.0 + np.cos(n_lobes * t)) / 2.0  # Range 0-1
        
        # Apply power to round the lobes more
        lobe_pattern = lobe_pattern ** 0.6
        
        # Base with lobes
        r = 1.0 + depth * lobe_pattern
        
        return r
    
    def _flat_broad_shape(self, t, p):
        """Very flat, broad ribbon-like cross-section (acetate flat broad).
        
        p[0]: aspect_ratio (3.0-6.0, default 4.0) - width/height ratio
        """
        aspect = p[0] if p else 4.0
        
        # Flat ellipse - wide on x, thin on y
        r = 1.0 / np.sqrt((np.cos(t))**2 + (aspect * np.sin(t))**2)
        
        # Normalize
        r = r / np.mean(r)
        
        return r
    
    def _star_concertina_shape(self, t, p):
        """Star shape with accordion/concertina folds (high surface area fiber)
        Creates a star with pointed rays, good for moisture wicking.
        
        p[0]: point_depth (0.2-0.5, default 0.35) - how pointy the star
        p[1]: n_points (5-12, default 8) - number of star points
        """
        depth = p[0] if p else 0.35
        n_points = int(p[1]) if p and len(p) > 1 else 8
        
        # Star shape using absolute cosine for sharp points
        # This creates distinct rays/points
        star_pattern = np.abs(np.cos(n_points * t / 2))
        
        # Sharp points outward
        r = 1.0 + depth * star_pattern
        
        # Add small serrations for concertina effect
        serration = 0.04 * np.cos(n_points * 3 * t)
        r = r + serration
        
        return r
    
    def _collapsed_tube_shape(self, t, p):
        """Collapsed tube - flattened oval shape (the void is drawn separately).
        Based on reference: an oval/ellipse that represents a squished tube.
        
        p[0]: aspect_ratio (1.2-2.0, default 1.4) - width to height ratio
        p[1]: unused (for backwards compatibility)
        """
        aspect = p[0] if p else 1.4
        
        # Simple flattened ellipse
        r = 1.0 / np.sqrt((np.cos(t) / aspect)**2 + np.sin(t)**2)
        
        return r
    
    def _square_shape(self, t, p):
        """Square cross-section using superellipse.
        
        p[0]: corner_rounding (0.0-1.0, default 0.15) - how rounded corners are
              0.0 = sharp square corners
              1.0 = very rounded (almost circular)
        """
        rounding = p[0] if p else 0.15
        
        # Square base using superellipse
        # n=2 is circle, n→∞ is perfect square
        # rounding=0 → n=10 (sharp), rounding=1 → n=3 (very round)
        n_exp = 3.0 + 10.0 * (1.0 - rounding)
        
        cos_t = np.cos(t)
        sin_t = np.sin(t)
        # Add small epsilon to avoid division by zero
        base = 1.0 / (np.abs(cos_t)**n_exp + np.abs(sin_t)**n_exp + 1e-10)**(1.0/n_exp)
        
        # Normalize
        base = base / np.max(base)
        
        return base
    
    def _square_with_voids_shape(self, t, p):
        """Square cross-section (modified nylon)
        Creates a square cross-section. Internal voids are represented
        separately in visualization (cannot be encoded in radial coords).
        
        p[0]: corner_rounding (0.0-1.0, default 0.15) - how rounded corners are
        """
        rounding = p[0] if p else 0.15
        
        # Square base using superellipse
        # n=2 is circle, n→∞ is perfect square, n=4-8 gives rounded square
        n_exp = 4.0 + 6.0 * (1.0 - rounding)  # rounding=0 → n=10 (sharp), rounding=1 → n=4 (round)
        
        cos_t = np.cos(t)
        sin_t = np.sin(t)
        base = 1.0 / (np.abs(cos_t)**n_exp + np.abs(sin_t)**n_exp)**(1.0/n_exp)
        
        # Normalize
        base = base / np.max(base)
        
        return base
    
    def encode(self, shape_name, params=None):
        """Encode shape to wavelets"""
        t = np.linspace(0, 2*np.pi, 512)
        func = self.shapes.get(shape_name, self.shapes['circular'])
        try:
            radial = func(t, params)
        except TypeError:
             radial = func(t)
        
        # Determine level to get approx n_coeffs
        # 512 / 2^level = n_coeffs => 2^level = 512/n_coeffs
        if self.n_coeffs > 0:
            level = int(np.log2(512 / self.n_coeffs))
            level = max(1, min(level, 6)) # Clamp level
        else:
            level = 6 # Default to coarse

        # Use periodization to handle closed loop correctly and get exact sizes
        coeffs = pywt.wavedec(radial, 'db4', mode='periodization', level=level)
        
        # Keep only the approximation coefficients (cA)
        # This is effectively a low-pass filtered version of the shape
        cA = coeffs[0]
        
        # If we have more coeffs than needed, truncate (shouldn't happen with log2 calc usually)
        # If we have fewer, pad?
        # Actually, let's just force resize to n_coeffs to be safe
        if len(cA) != self.n_coeffs:
             # Resample cA to match n_coeffs exactly if power of 2 mismatch
             old_indices = np.linspace(0, 1, len(cA))
             new_indices = np.linspace(0, 1, self.n_coeffs)
             cA = np.interp(new_indices, old_indices, cA)

        return cA
    
    def decode(self, coeffs, resolution=128):
        """Decode wavelets to radial profile"""
        # coeffs is just cA at some level
        # We can just upsample it to resolution
        
        # Simple interpolation is equivalent to wavelet reconstruction with zero details
        # but let's do it properly with waverec if we want the wavelet basis shape
        
        # Reconstruct: [cA, zero_details...]
        # We need to know the level. 
        # If we assume coeffs IS cA, we need to append empty detail arrays
        
        # But actually, since we just want the shape, linear interpolation of the coefficients
        # (which are samples of the smoothed function) is often sufficient and faster.
        # However, to be "wavelet based", let's use waverec.
        
        # Determine level from length
        current_len = len(coeffs)
        target_len = 512 # Original encoding length
        
        if current_len == 0: return np.ones(resolution)
        
        level = int(np.log2(target_len / current_len))
        
        # Build coeff list for reconstruction: [cA, cD_n, ..., cD_1]
        # All details are zero
        rec_coeffs = [coeffs]
        for i in range(level):
            # Detail length at this level
            # For periodization, detail len = approx len
            d_len = len(coeffs) * (2**i) # Wait, no.
            # Level n (deepest): cA_n, cD_n. Len is same.
            # Level n-1: cD_{n-1}. Len is 2*len(cA_n).
            d_len = current_len * (2**i)
            rec_coeffs.append(np.zeros(d_len))
            
        try:
            reconstructed = pywt.waverec(rec_coeffs, 'db4', mode='periodization')
            
            # Resample to target resolution
            if len(reconstructed) != resolution:
                idx = np.linspace(0, len(reconstructed)-1, resolution)
                reconstructed = np.interp(idx, np.arange(len(reconstructed)), reconstructed)
            return reconstructed
        except Exception as e:
            print(f"Decode error: {e}")
            return np.ones(resolution)

    def compute_centroid(self, coeffs, resolution=128):
        """Compute the centroid (center of mass) of the shape defined by wavelets.
        
        Uses the shoelace formula to compute the centroid of the polygon.
        Returns (cx, cy) relative to the shape's origin (0, 0).
        
        For symmetric shapes, this will be (0, 0).
        For asymmetric shapes like kidney bean, this gives the true COM offset.
        """
        theta = np.linspace(0, 2 * np.pi, resolution, endpoint=False)
        r = self.decode(coeffs, resolution)
        
        # Convert to Cartesian coordinates
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        
        # Close the polygon
        x = np.append(x, x[0])
        y = np.append(y, y[0])
        
        # Compute signed area using shoelace formula
        n = len(x) - 1
        area = 0.0
        for i in range(n):
            area += x[i] * y[i + 1] - x[i + 1] * y[i]
        area *= 0.5
        
        if abs(area) < 1e-10:
            return 0.0, 0.0
        
        # Compute centroid
        cx = 0.0
        cy = 0.0
        for i in range(n):
            factor = x[i] * y[i + 1] - x[i + 1] * y[i]
            cx += (x[i] + x[i + 1]) * factor
            cy += (y[i] + y[i + 1]) * factor
        
        cx /= (6.0 * area)
        cy /= (6.0 * area)
        
        return cx, cy

    def get_centered_boundary(self, coeffs, resolution=128, scale=1.0, rotation=0.0):
        """Get boundary points centered on the shape's centroid.
        
        Returns (x, y) arrays where the centroid is at (0, 0).
        """
        theta = np.linspace(0, 2 * np.pi, resolution, endpoint=False)
        r = self.decode(coeffs, resolution)
        
        # Convert to Cartesian
        x = scale * r * np.cos(theta + rotation)
        y = scale * r * np.sin(theta + rotation)
        
        # Compute centroid
        cx, cy = self.compute_centroid(coeffs, resolution)
        cx *= scale
        cy *= scale
        
        # Center on centroid
        x_centered = x - cx
        y_centered = y - cy
        
        return x_centered, y_centered, cx, cy

    # =========================================================================
    # VOID AND LAYER CREATION METHODS
    # =========================================================================
    
    # Shape specifications for voids and layers per fiber type
    FIBER_COMPONENTS = {
        'square_with_voids': {
            'voids': [
                # 4 internal voids arranged in a grid pattern
                {'x_offset': 0.35, 'y_offset': 0.35, 'scale': 0.15, 'shape': 'circular'},
                {'x_offset': -0.35, 'y_offset': 0.35, 'scale': 0.15, 'shape': 'circular'},
                {'x_offset': 0.35, 'y_offset': -0.35, 'scale': 0.15, 'shape': 'circular'},
                {'x_offset': -0.35, 'y_offset': -0.35, 'scale': 0.15, 'shape': 'circular'},
            ],
            'layers': []
        },
        'kidney': {
            'voids': [
                # Cotton lumen (central cavity)
                {'x_offset': 0.0, 'y_offset': 0.0, 'scale': 0.25, 'shape': 'ellipse', 'params': [1.8, 1.0]},
            ],
            'layers': [
                # Primary wall, secondary wall
                {'scale': 0.92, 'layer_type': 'primary_wall', 'thickness_um': 0.1},
            ]
        },
        'collapsed_tube': {
            'voids': [
                # Hollow center
                {'x_offset': 0.0, 'y_offset': 0.0, 'scale': 0.5, 'shape': 'collapsed_tube', 'params': [0.3, 0.5]},
            ],
            'layers': []
        },
        'polygonal': {
            'voids': [
                # Flax lumen (central cavity)
                {'x_offset': 0.0, 'y_offset': 0.0, 'scale': 0.3, 'shape': 'polygonal', 'params': [5, 0.4]},
            ],
            'layers': []
        },
        'rounded_triangle': {
            'voids': [],
            'layers': [
                # Silk sericin coating
                {'scale': 1.08, 'layer_type': 'coating', 'thickness_um': 0.8, 'material': 'sericin'},
            ]
        },
        'circular': {
            'voids': [],
            'layers': [
                # Typical coating layer for synthetic fibers
                {'scale': 1.02, 'layer_type': 'coating', 'thickness_um': 0.05},
            ]
        },
        'trilobal': {
            'voids': [],
            'layers': []
        },
        'lobular': {
            'voids': [],
            'layers': [
                # Acetate has lengthwise striations which we represent as thin layer
                {'scale': 0.95, 'layer_type': 'core', 'thickness_um': 0.5},
            ]
        },
    }
    
    def create_voids(self, shape_name: str, fiber_scale: float = 1.0) -> List[FiberVoid]:
        """Create void objects for a given fiber shape"""
        if shape_name not in self.FIBER_COMPONENTS:
            return []
        
        void_specs = self.FIBER_COMPONENTS[shape_name].get('voids', [])
        voids = []
        
        for spec in void_specs:
            void_shape = spec.get('shape', 'circular')
            void_params = spec.get('params', None)
            void_wavelets = self.encode(void_shape, void_params)
            
            voids.append(FiberVoid(
                x_offset=spec['x_offset'],
                y_offset=spec['y_offset'],
                scale=spec['scale'],
                rotation=0.0,
                wavelets=void_wavelets
            ))
        
        return voids
    
    def create_layers(self, shape_name: str, boundary_wavelets: np.ndarray,
                      fiber_radius_um: float = 10.0) -> List[FiberLayer]:
        """Create layer objects for a given fiber shape"""
        if shape_name not in self.FIBER_COMPONENTS:
            return []
        
        layer_specs = self.FIBER_COMPONENTS[shape_name].get('layers', [])
        layers = []
        
        for spec in layer_specs:
            # Layers typically follow the boundary shape but scaled
            layer_wavelets = boundary_wavelets.copy()
            
            layers.append(FiberLayer(
                scale=spec['scale'],
                wavelets=layer_wavelets,
                layer_type=spec['layer_type'],
                thickness_um=spec['thickness_um'],
                material=spec.get('material', ''),
                ior=spec.get('ior', 1.5)
            ))
        
        return layers
    
    def create_fiber_with_components(self, x: float, y: float, scale: float, 
                                      rotation: float, shape_name: str,
                                      params: list = None,
                                      fiber_radius_um: float = 10.0,
                                      void_specs: list = None,
                                      layer_specs: list = None) -> CompactFiber:
        """Create a complete fiber with boundary, voids, and layers.
        
        Args:
            x, y: Position of fiber center
            scale: Scale factor for fiber size
            rotation: Rotation angle in radians
            shape_name: Name of the boundary shape
            params: Parameters for the boundary shape
            fiber_radius_um: Physical radius in micrometers
            void_specs: Optional list of void specifications, each dict with:
                - 'x_offset': float (-1 to 1, relative to fiber radius)
                - 'y_offset': float (-1 to 1, relative to fiber radius)
                - 'scale': float (0-1, size relative to fiber)
                - 'shape': str (shape name for void, default 'circular')
                - 'rotation': float (rotation angle, default 0)
            layer_specs: Optional list of layer specifications, each dict with:
                - 'scale': float (0-1, size relative to outer boundary)
                - 'layer_type': str ('coating', 'core', 'cladding', 'dye_zone')
                - 'thickness_um': float (physical thickness)
                - 'shape': str (shape name, default same as boundary)
                - 'material': str (optional material name)
                - 'ior': float (index of refraction, default 1.5)
        
        Returns:
            CompactFiber with all components
        """
        # Encode main boundary
        boundary_wavelets = self.encode(shape_name, params)
        
        # Create voids from user specs or shape defaults
        if void_specs is not None:
            voids = []
            for spec in void_specs:
                void_shape = spec.get('shape', 'circular')
                void_wavelets = self.encode(void_shape)
                voids.append(FiberVoid(
                    x_offset=spec.get('x_offset', 0.0),
                    y_offset=spec.get('y_offset', 0.0),
                    scale=spec.get('scale', 0.1),
                    rotation=spec.get('rotation', 0.0),
                    wavelets=void_wavelets
                ))
        else:
            # Use shape-specific defaults
            voids = self.create_voids(shape_name, scale)
        
        # Create layers from user specs or shape defaults
        if layer_specs is not None:
            layers = []
            for spec in layer_specs:
                layer_shape = spec.get('shape', shape_name)
                layer_wavelets = self.encode(layer_shape, params)
                layers.append(FiberLayer(
                    scale=spec.get('scale', 0.9),
                    wavelets=layer_wavelets,
                    layer_type=spec.get('layer_type', 'core'),
                    thickness_um=spec.get('thickness_um', 1.0),
                    material=spec.get('material', ''),
                    ior=spec.get('ior', 1.5)
                ))
        else:
            # Use shape-specific defaults
            layers = self.create_layers(shape_name, boundary_wavelets, fiber_radius_um)
        
        return CompactFiber(
            x=x, y=y, scale=scale, rotation=rotation,
            wavelets=boundary_wavelets,
            voids=voids,
            layers=layers
        )
    
    def decode_fiber_components(self, fiber: CompactFiber, resolution: int = 128):
        """Decode all components of a fiber for visualization or computation
        
        Returns dict with:
            'boundary': (x, y) arrays for main boundary
            'voids': list of (x, y) arrays for each void
            'layers': list of (x, y, layer_info) for each layer
        """
        theta = np.linspace(0, 2 * np.pi, resolution)
        
        # Decode main boundary
        r_boundary = self.decode(fiber.wavelets, resolution)
        x_boundary = fiber.x + fiber.scale * r_boundary * np.cos(theta + fiber.rotation)
        y_boundary = fiber.y + fiber.scale * r_boundary * np.sin(theta + fiber.rotation)
        
        result = {
            'boundary': (x_boundary, y_boundary),
            'voids': [],
            'layers': []
        }
        
        # Decode voids
        for void in fiber.voids:
            r_void = self.decode(void.wavelets, resolution)
            # Void position is relative to fiber center
            void_center_x = fiber.x + void.x_offset * fiber.scale
            void_center_y = fiber.y + void.y_offset * fiber.scale
            void_scale = void.scale * fiber.scale
            
            x_void = void_center_x + void_scale * r_void * np.cos(theta + void.rotation)
            y_void = void_center_y + void_scale * r_void * np.sin(theta + void.rotation)
            result['voids'].append((x_void, y_void))
        
        # Decode layers
        for layer in fiber.layers:
            r_layer = self.decode(layer.wavelets, resolution)
            layer_scale = layer.scale * fiber.scale
            
            x_layer = fiber.x + layer_scale * r_layer * np.cos(theta + fiber.rotation)
            y_layer = fiber.y + layer_scale * r_layer * np.sin(theta + fiber.rotation)
            result['layers'].append((x_layer, y_layer, {
                'type': layer.layer_type,
                'thickness_um': layer.thickness_um,
                'material': layer.material,
                'ior': layer.ior
            }))
        
        return result


class RandomPacker:
    """Random packing with user control over coordinates, rotations, radii"""
    
    def __init__(self, shape_name, radius, min_gap, n_coeffs=8):
        self.shape_name = shape_name
        self.radius = radius
        self.min_gap = min_gap
        self.codec = FastCodec(n_coeffs)
        self.wavelets = self.codec.encode(shape_name)
        self.profile = self.codec.decode(self.wavelets, 64)
        self.max_r = np.max(self.profile)
    
    def pack(self, 
             fiber_scale=None,
             coordinates=None, 
             rotations=None, 
             scales=None,
             max_fibers=500,
             max_attempts=5000):
        """
        Pack fibers with random positions (or user-specified)
        
        Args:
            fiber_scale: Default scale if scales not provided
            coordinates: List of (x,y) tuples, or None for random
            rotations: List of rotation angles, or None for random
            scales: List of scales, or None for constant
            max_fibers: Maximum fibers to place
            max_attempts: Maximum placement attempts
        
        Returns:
            List of CompactFiber instances
        """
        fibers = []
        
        # If user provides coordinates, use them
        if coordinates is not None:
            n_target = len(coordinates)
            use_random_pos = False
        else:
            n_target = max_fibers
            use_random_pos = True
        
        # Determine scales
        if scales is not None:
            scale_list = scales
        elif fiber_scale is not None:
            scale_list = [fiber_scale] * n_target
        else:
            raise ValueError("Must provide either fiber_scale or scales")
        
        # Determine rotations
        if rotations is not None:
            rotation_list = rotations
        else:
            rotation_list = [np.random.uniform(0, 2*np.pi) for _ in range(n_target)]
        
        attempts = 0
        placed = 0
        
        for i in range(n_target):
            if attempts >= max_attempts:
                break
            
            # Get scale and rotation for this fiber
            scale = scale_list[min(i, len(scale_list)-1)]
            rotation = rotation_list[min(i, len(rotation_list)-1)]
            
            eff_r = scale * self.max_r
            
            # Try to place fiber
            max_tries = 100 if use_random_pos else 1
            
            for attempt in range(max_tries):
                attempts += 1
                
                # Get position
                if use_random_pos:
                    # Random position in domain
                    if len(fibers) == 0:
                        # First fiber at origin
                        x, y = 0, 0
                    else:
                        # Near existing fibers for better packing
                        if np.random.random() < 0.7 and len(fibers) > 0:
                            # Pick random existing fiber
                            ref = fibers[np.random.randint(0, len(fibers))]
                            # Random angle and distance
                            angle = np.random.uniform(0, 2*np.pi)
                            dist = np.random.uniform(2*eff_r + self.min_gap, 
                                                   4*eff_r + self.min_gap)
                            x = ref.x + dist * np.cos(angle)
                            y = ref.y + dist * np.sin(angle)
                        else:
                            # Fully random in domain
                            r = np.sqrt(np.random.uniform(0, 1)) * (self.radius - eff_r)
                            theta = np.random.uniform(0, 2*np.pi)
                            x = r * np.cos(theta)
                            y = r * np.sin(theta)
                else:
                    # User-provided position
                    x, y = coordinates[i]
                
                # Check if in domain
                if np.sqrt(x**2 + y**2) + eff_r > self.radius:
                    if not use_random_pos:
                        break  # Can't place user-specified position
                    continue
                
                # Check collisions
                collision = False
                for other in fibers:
                    other_r = other.scale * self.max_r
                    dx = x - other.x
                    dy = y - other.y
                    dist = np.sqrt(dx**2 + dy**2)
                    if dist < eff_r + other_r + self.min_gap:
                        collision = True
                        break
                
                if not collision:
                    # Place fiber
                    fibers.append(CompactFiber(x, y, scale, rotation, self.wavelets.copy()))
                    placed += 1
                    break
            
            if placed >= max_fibers:
                break
        
        return fibers


class FastRenderer:
    """Fast rendering from wavelets"""
    
    def __init__(self, codec):
        self.codec = codec
    
    def render_all(self, fibers, resolution=96):
        """Batch render all fibers"""
        if not fibers:
            return []
        
        coords_list = []
        theta = np.linspace(0, 2*np.pi, resolution)
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        
        for fiber in fibers:
            radial = self.codec.decode(fiber.wavelets, resolution)
            r = radial * fiber.scale
            x = r * cos_t
            y = r * sin_t
            
            cos_r = np.cos(fiber.rotation)
            sin_r = np.sin(fiber.rotation)
            x_rot = cos_r * x - sin_r * y
            y_rot = sin_r * x + cos_r * y
            
            coords = np.column_stack([x_rot + fiber.x, y_rot + fiber.y])
            coords_list.append(coords)
        
        return coords_list
    
    # Ply color palette - distinct colors for different plies
    PLY_COLORS = [
        '#E74C3C',  # Red - Ply 0
        '#3498DB',  # Blue - Ply 1  
        '#2ECC71',  # Green - Ply 2
        '#F39C12',  # Orange - Ply 3
        '#9B59B6',  # Purple - Ply 4
        '#1ABC9C',  # Teal - Ply 5
        '#E91E63',  # Pink - Ply 6
        '#00BCD4',  # Cyan - Ply 7
    ]
    FLYAWAY_COLOR = '#7F8C8D'  # Gray for flyaway fibers
    
    def plot(self, dist, save_path=None, title_prefix=None, custom_ply_colors=None, circle_label='Coherence',
             extra_circles=None):
        """Plot distribution with optional ply coloring.
        
        Args:
            dist: Distribution object
            save_path: Optional path to save figure
            title_prefix: Optional prefix for title (e.g., "Yarn", "Ply 0")
            custom_ply_colors: Optional dict mapping ply_idx -> hex color string
                              (e.g., {-1: '#9E9E9E', 0: '#E57373', 1: '#64B5F6'})
            circle_label: Label for the domain circle ('Coherence' or 'Fraunhofer')
            extra_circles: Optional list of (radius, label, color) tuples for additional circles
        """
        fig = plt.figure(figsize=(14, 10))
        gs = fig.add_gridspec(2, 2, height_ratios=[2, 1])
        ax_main = fig.add_subplot(gs[0, :])
        ax_wave = fig.add_subplot(gs[1, 0])
        ax_stats = fig.add_subplot(gs[1, 1])
        
        # Render fibers
        start = time.time()
        all_coords = self.render_all(dist.fibers)
        render_time = time.time() - start
        
        # Determine if we have ply assignments for coloring
        has_ply_colors = dist.ply_assignments is not None and len(dist.ply_assignments) == len(dist.fibers)
        
        # Use custom colors if provided, otherwise use default palette
        def get_ply_color(ply_idx):
            if custom_ply_colors and ply_idx in custom_ply_colors:
                return custom_ply_colors[ply_idx]
            elif ply_idx == -1:
                return self.FLYAWAY_COLOR
            else:
                return self.PLY_COLORS[ply_idx % len(self.PLY_COLORS)]
        
        if has_ply_colors:
            # Plot with per-ply colors
            ply_arr = list(dist.ply_assignments)
            unique_plies = sorted(set(p for p in ply_arr if p >= 0))
            n_plies = len(unique_plies)
            
            # Group fibers by ply
            for ply_idx in [-1] + list(unique_plies):
                ply_indices = [i for i, p in enumerate(ply_arr) if p == ply_idx]
                if not ply_indices:
                    continue
                
                patches = [Polygon(all_coords[i], closed=True) for i in ply_indices]
                
                color = get_ply_color(ply_idx)
                label = 'Flyaway' if ply_idx == -1 else f'Ply {ply_idx}'
                
                collection = PatchCollection(patches, alpha=0.6, edgecolors='black', 
                                            linewidths=1.0, facecolors=color, label=label)
                ax_main.add_collection(collection)
            
            # Create legend handles manually (PatchCollection doesn't work with legend directly)
            from matplotlib.patches import Patch
            legend_handles = []
            if any(p == -1 for p in ply_arr):
                legend_handles.append(Patch(facecolor=get_ply_color(-1), edgecolor='black', 
                                           alpha=0.6, label='Flyaway'))
            for ply_idx in unique_plies:
                color = get_ply_color(ply_idx)
                legend_handles.append(Patch(facecolor=color, edgecolor='black', 
                                           alpha=0.6, label=f'Ply {ply_idx}'))
        else:
            # Single color for all fibers
            patches = [Polygon(c, closed=True) for c in all_coords]
            collection = PatchCollection(patches, alpha=0.6, edgecolors='black', 
                                        linewidths=1.5, facecolors='steelblue')
            ax_main.add_collection(collection)
            legend_handles = []
            n_plies = None
        
        # Domain circle (Coherence or Fraunhofer depending on context)
        from matplotlib.patches import Circle
        circle = Circle((0, 0), dist.radius, fill=False, edgecolor='red', 
                       linewidth=2, linestyle='--', alpha=0.7, label=circle_label)
        ax_main.add_patch(circle)
        
        # Add circle to legend
        legend_handles.append(plt.Line2D([0], [0], color='red', linestyle='--', 
                                         linewidth=2, label=circle_label))
        
        # Track max radius for axis limits
        max_radius = dist.radius
        
        # Draw extra circles if provided
        if extra_circles:
            for extra_r, extra_label, extra_color in extra_circles:
                extra_circle = Circle((0, 0), extra_r, fill=False, edgecolor=extra_color,
                                      linewidth=2, linestyle=':', alpha=0.7, label=extra_label)
                ax_main.add_patch(extra_circle)
                legend_handles.append(plt.Line2D([0], [0], color=extra_color, linestyle=':',
                                                 linewidth=2, label=extra_label))
                if extra_r > max_radius:
                    max_radius = extra_r
        
        lim = max_radius * 1.1
        ax_main.set_xlim(-lim, lim)
        ax_main.set_ylim(-lim, lim)
        ax_main.set_aspect('equal')
        ax_main.grid(True, alpha=0.3)
        ax_main.set_xlabel('x (μm)', fontsize=12)
        ax_main.set_ylabel('y (μm)', fontsize=12)
        ax_main.legend(handles=legend_handles, loc='upper right')
        
        kb = dist.bytes_total() / 1024
        if title_prefix:
            title = f'{title_prefix}: {dist.shape.upper()}\n'
        else:
            title = f'Random Wavelet Distribution: {dist.shape.upper()}\n'
        title += f'{len(dist.fibers)} fibers, Domain R={dist.radius:.0f}μm, {kb:.2f}KB'
        ax_main.set_title(title, fontsize=13, fontweight='bold')
        
        # Wavelet heatmap
        all_w = np.array([f.wavelets for f in dist.fibers])
        # Ensure 2D array for imshow (handle single fiber case)
        if all_w.ndim == 1:
            all_w = all_w.reshape(1, -1)
        im = ax_wave.imshow(all_w, aspect='auto', cmap='RdBu_r',
                           vmin=-np.abs(all_w).max(), vmax=np.abs(all_w).max())
        ax_wave.set_xlabel('Wavelet Coefficient', fontsize=11)
        ax_wave.set_ylabel('Fiber', fontsize=11)
        ax_wave.set_title(f'Wavelets ({dist.n_coeffs} coeffs)', fontsize=12)
        plt.colorbar(im, ax=ax_wave)
        
        # Statistics
        scales = [f.scale for f in dist.fibers]
        rotations = [f.rotation for f in dist.fibers]
        
        # Calculate actual physical radii
        if dist.fibers:
            # Decode first fiber to get shape factor
            # We assume all fibers use the same base shape/wavelets, just scaled
            profile = self.codec.decode(dist.fibers[0].wavelets, 64)
            mean_r_profile = np.mean(profile)  # Use mean for consistency with scale calculation
            radii = [s * mean_r_profile for s in scales]  # scale * mean_profile = actual radius
            radius_mean = np.mean(radii)
            radius_std = np.std(radii)
        else:
            radius_mean = 0.0
            radius_std = 0.0

        ax_stats.axis('off')
        stats_text = f"Statistics:\n\n"
        stats_text += f"Fibers: {len(dist.fibers)}\n"
        stats_text += f"Fiber Radius: {radius_mean:.2f} ± {radius_std:.2f} μm\n"
        stats_text += f"Domain Radius: {dist.radius:.0f} μm\n"
        stats_text += f"Rotation: random\n"
        stats_text += f"Positions: random\n"
        stats_text += f"Memory: {kb:.2f} KB\n"
        stats_text += f"Per fiber: {32 + dist.n_coeffs*8} bytes\n"
        stats_text += f"Compression: {512/dist.n_coeffs:.0f}x\n"
        stats_text += f"Render time: {render_time:.3f}s\n"
        if render_time > 0:
            stats_text += f"Throughput: {len(dist.fibers)/render_time:.0f} fibers/s"
        else:
            stats_text += f"Throughput: ∞ fibers/s"
        
        ax_stats.text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
                     verticalalignment='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        
        return fig


def example_random_packing():
    """Single example with random positions, rotations, constant size"""
    import os
    
    # Import optics module for coherence radius calculation
    try:
        import optics
        USE_OPTICS = True
        # Check for v2.0 EM regions
        try:
            from optics import calculate_all_zones
            OPTICS_V2 = True
        except ImportError:
            OPTICS_V2 = False
    except ImportError:
        USE_OPTICS = False
        OPTICS_V2 = False
        print("Warning: optics module not found, using hardcoded radius")
    
    shapes_dir = _SCRIPT_DIR / 'data/shapes'
    os.makedirs(shapes_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("RANDOM WAVELET-BASED FIBER PACKING")
    print("Random positions, random rotations, constant size")
    print("="*70)
    
    # Fiber parameters
    fiber_scale = 1.5  # μm
    shape_name = 'trilobal'
    wavelength_nm = 380.0  # Conservative: shortest visible wavelength
    material = 'polyester'  # Trilobal is common in polyester fibers
    
    # Calculate coherence radius and EM zones using optics module
    extra_circles = []
    if USE_OPTICS:
        coherence_radius = optics.calculate_multi_fiber_radius(
            fiber_radius_um=fiber_scale,
            shape_name=shape_name,
            wavelength_nm=wavelength_nm,
            material=material,
            n_fibers_target=None
        )
        print(f"\nCoherence radius from optics module:")
        print(f"  λ={wavelength_nm}nm, shape={shape_name}, material={material}")
        print(f"  → Domain radius: {coherence_radius:.2f} μm")
        
        # If v2.0 available, show EM field regions info
        if OPTICS_V2:
            zones = calculate_all_zones(
                fiber_radius_um=fiber_scale,
                shape_name=shape_name,
                wavelength_nm=wavelength_nm,
                material=material,
                quality='balanced'
            )
            em = zones['em_regions']
            print(f"\n  EM Field Regions (v2.0):")
            print(f"    Rayleigh distance: {em['rayleigh_distance_um']:.2f} μm")
            print(f"    Near-field: r < {em['fresnel_inner_um']:.2f} μm")
            print(f"    Fresnel: {em['fresnel_inner_um']:.2f} < r < {em['fresnel_outer_um']:.2f} μm")
            print(f"    Fraunhofer: r ≥ {em['fraunhofer_min_um']:.2f} μm (BCSDF)")
            print(f"    Regime: {zones['regime'].upper()} (x={zones['mie_parameter']:.1f})")
            
            # Add extra circles for visualization (only if they fit within reasonable scale)
            if em['fresnel_inner_um'] < coherence_radius * 5:
                extra_circles.append((em['fresnel_inner_um'], 'Near-field', 'red'))
            if em['fresnel_outer_um'] < coherence_radius * 10:
                extra_circles.append((em['fresnel_outer_um'], 'Fraunhofer', 'green'))
    else:
        # Fallback to hardcoded heuristic
        coherence_radius = 18.0  # Legacy value
        print(f"\nUsing hardcoded domain radius: {coherence_radius:.2f} μm")
    
    print(f"\nExample: {fiber_scale}μm {shape_name} fibers, {coherence_radius:.1f}μm domain, 8 coefficients")
    print("-"*70)
    
    # Create packer with calculated coherence radius
    packer = RandomPacker(shape_name, radius=coherence_radius, min_gap=0.3, n_coeffs=8)
    
    # Pack with random positions and rotations, constant size
    np.random.seed(42)
    start = time.time()
    fibers = packer.pack(
        fiber_scale=fiber_scale,  # Constant size for all fibers
        coordinates=None,          # Random positions
        rotations=None,            # Random rotations
        scales=None,               # Use constant fiber_scale
        max_fibers=500,
        max_attempts=5000
    )
    pack_time = time.time() - start
    
    print(f"\nResults:")
    print(f"  Packed {len(fibers)} fibers in {pack_time:.3f}s")
    print(f"  All fibers: {fiber_scale}μm scale (constant)")
    print(f"  All rotations: random")
    print(f"  All positions: random within {coherence_radius:.1f}μm domain")
    
    # Create distribution
    dist = Distribution(shape_name, coherence_radius, fibers, 8)
    
    kb = dist.bytes_total() / 1024
    print(f"  Memory: {kb:.2f} KB ({32+8*8} bytes/fiber)")
    print(f"  Compression: 64x (512 → 8 coeffs)")
    
    # Render and save
    renderer = FastRenderer(packer.codec)
    fig = renderer.plot(dist, save_path=str(shapes_dir / f'random_{shape_name}_{fiber_scale}um.png'),
                       extra_circles=extra_circles if extra_circles else None)
    dist.save(str(shapes_dir / f'random_{shape_name}_{fiber_scale}um.json'))
    plt.close(fig)
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print("✓ Random positions (greedy growth near existing fibers)")
    print("✓ Random rotations (uniform 0 to 2π)")
    print(f"✓ Constant size ({fiber_scale}μm for all fibers)")
    print("✓ Fast packing (<1 second)")
    print("✓ Ultra-compact: 96 bytes/fiber")
    print("✓ Wavelets for storage AND rendering")
    if USE_OPTICS:
        print("✓ Coherence radius calculated via optics module")
        if OPTICS_V2:
            print("✓ EM field regions (Near-field, Fresnel, Fraunhofer) for BCSDF")
    print("\nUser can override any parameter:")
    print("  - coordinates: list of (x,y) tuples")
    print("  - rotations: list of angles")
    print("  - scales: list of radii")
    print("="*70)


if __name__ == "__main__":
    example_random_packing()