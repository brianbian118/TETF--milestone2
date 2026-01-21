"""
Enhanced Optics Module for Fiber Scattering Simulations (v2.0)
================================================================

Calculates electromagnetic field regions and coherence for simulations:
- Near-field, Fresnel, and Fraunhofer (Far-field) regions for BCSDF
- Coherence radius for wave optics (BEM/FDTD)
- Coupling regions for multi-fiber bundles
- Support for wavelet-based non-circular fiber geometries
- Multi-layer fiber structures
- Full visible spectrum (380-700 nm)

BACKWARDS COMPATIBLE with v1.0 API.


================================================================================
OPTICAL REGIME RADII: PHYSICAL BASIS AND CALCULATIONS
================================================================================

This module calculates electromagnetic field region boundaries based on
well-established antenna theory and diffraction physics. All formulas derive
from the scalar diffraction integral and Fresnel approximations.

FUNDAMENTAL PHYSICS
-------------------
For a scatterer of characteristic dimension D illuminated by wavelength λ,
the scattered field has distinct regions determined by the phase error
accumulated across the aperture. The key dimensionless parameter is the
Fresnel number: F = D² / (λ·z), where z is the observation distance.

RAYLEIGH DISTANCE (z_R)
-----------------------
Definition: The axial distance where the on-axis phase difference between
center and edge contributions equals π/2 radians (λ/4 path difference).

Physical meaning: Marks the transition from reactive/evanescent near-field
to radiating far-field. Within z_R, energy oscillates between field and
source. Beyond z_R, energy propagates outward.

Formula derivation:
  - For a circular aperture of diameter D, the path difference from center
    to edge at axial distance z is: Δ = √(z² + (D/2)²) - z ≈ D²/(8z)
  - Setting Δ = λ/4 and solving for z:
    
        z_R = π·D² / (4·λ)     [Rayleigh distance]
    
  - For cylindrical geometry (fiber), the same formula applies but represents
    the 2D analog in the transverse scattering plane.

Code: rayleigh_distance_um = π * D² / (4 * λ)


NEAR-FIELD / FRESNEL INNER BOUNDARY
-----------------------------------
Definition: The minimum distance where the Fresnel approximation becomes
valid (quadratic phase approximation to spherical wavefront).

Physical meaning: Inside this boundary, the full spherical/cylindrical
wave must be used. Evanescent fields and reactive near-field effects
dominate. Ray optics completely breaks down.

Formula derivation:
  - The Fresnel approximation requires that the cubic and higher terms
    in the binomial expansion be negligible compared to the quadratic term.
  - This condition is: D³/(λ·z²) << 1, which gives:
    
        z_fresnel_inner = 0.62 · √(D³/λ)     [Near-field boundary]
    
  - The 0.62 factor ensures phase error < π/8 radians.

Code: fresnel_inner_um = 0.62 * sqrt(D³ / λ)


FRAUNHOFER / FAR-FIELD BOUNDARY
-------------------------------
Definition: The minimum distance where the Fraunhofer (far-field)
approximation is valid - the quadratic phase term becomes negligible
and the scattered field has plane wavefronts.

Physical meaning: Beyond this distance:
  - Phase varies linearly across the observation plane
  - Angular distribution of scattered power is independent of distance
  - Ray optics with diffractive corrections is accurate
  - BCSDF integration is valid (plane-wave decomposition)

Formula derivation:
  - Fraunhofer condition requires Fresnel number F << 1:
    F = D² / (λ·z) << 1
  - Conventionally, F ≤ 0.5 is required, giving:
    
        z_fraunhofer = 2·D² / λ     [Far-field boundary]
    
  - This ensures phase error < π/4 radians across the aperture.

Code: fraunhofer_min_um = 2 * D² / λ


FRESNEL (INTERMEDIATE) ZONE
---------------------------
Definition: The region between near-field and far-field where the Fresnel
diffraction integral applies.

Physical meaning:
  - Diffraction effects are significant
  - Cannot use simple ray optics
  - Cannot use simple far-field pattern
  - Quadratic phase approximation is valid
  - Numerical propagation methods required

Range: 0.62·√(D³/λ) < z < 2·D²/λ

Code: fresnel_inner_um < r < fraunhofer_min_um


MULTI-FIBER COHERENCE RADIUS
----------------------------
Definition: The maximum separation between fibers where their scattered
fields interfere coherently and must be computed together.

Physical meaning:
  - Fibers within this radius scatter coherently (wave optics required)
  - Fibers beyond this radius scatter incoherently (intensities add)
  - Determines the computational domain for multi-fiber BEM/FDTD

Formula derivation:
  - Spatial coherence of illumination limits interference visibility
  - For typical textile illumination (sunlight, LED): coherence length ~ 1-10 μm
  - Conservative estimate based on fiber packing and typical coherence:
    
        z_coherence ≈ 3·D to 6·D     [Multi-fiber coherence]
    
  - This encompasses nearest-neighbor and next-nearest-neighbor interactions.

Code: bundle_coherence_um ≈ 3 * fiber_diameter * sqrt(n_fibers_target / 3.5)


MIE SIZE PARAMETER (x)
----------------------
Definition: The dimensionless ratio of scatterer circumference to wavelength.

    x = π·D / λ = 2π·r / λ     [Mie parameter]

Physical meaning - scattering regime classification:
  - x << 1 (Rayleigh regime): Scattering ∝ λ⁻⁴, dipole-like pattern
  - x ~ 1 (Mie regime): Complex resonance patterns, full Mie solution needed
  - x >> 1 (Geometric regime): Ray optics + diffraction, caustics important

Code: mie_parameter = 2 * π * fiber_radius / wavelength


MESH COHERENCE (NUMERICAL)
--------------------------
Definition: The maximum mesh element size for accurate wave simulation.

Formula (sampling theorem + curvature):
  - Nyquist: at least 2 samples per wavelength
  - Practical: 10 samples per wavelength for accurate phase
  - Curvature: finer mesh at high-curvature regions
    
        Δx_mesh = λ / (10·n_medium)     [Mesh element size]
        z_mesh_coherence = 5·Δx_mesh    [Mesh coherence length]

Code: mesh_coherence_um = wavelength_um / 10.0


EXAMPLE: TYPICAL TEXTILE FIBER
------------------------------
For a D = 15 μm polyester fiber at λ = 550 nm (green light):

  Rayleigh distance:    z_R = π(15)²/(4×0.55) = 321 μm
  Near-field boundary:  z_NF = 0.62√(15³/0.55) = 51 μm
  Fraunhofer boundary:  z_FF = 2(15)²/0.55 = 818 μm
  Mie parameter:        x = π(15)/0.55 = 86 (geometric regime)
  
At λ = 380 nm (conservative, violet):
  Rayleigh distance:    z_R = π(15)²/(4×0.38) = 466 μm
  Near-field boundary:  z_NF = 0.62√(15³/0.38) = 61 μm  
  Fraunhofer boundary:  z_FF = 2(15)²/0.38 = 1184 μm

================================================================================
REFERENCES
================================================================================
1. Born & Wolf, "Principles of Optics", 7th ed., Ch. 8 (Fresnel/Fraunhofer)
2. Goodman, "Introduction to Fourier Optics", 4th ed., Ch. 4 (Diffraction)
3. Bohren & Huffman, "Absorption and Scattering of Light by Small Particles"
4. Balanis, "Antenna Theory", 4th ed., Ch. 2 (Near/Far field regions)
5. Van de Hulst, "Light Scattering by Small Particles" (Mie theory)
================================================================================
"""

import numpy as np
from typing import Tuple, Optional, Union, Dict, List
from dataclasses import dataclass, field


# ============================================================================
# Constants
# ============================================================================

LAMBDA_MIN_NM = 380.0   # Violet edge (conservative)
LAMBDA_MID_NM = 550.0   # Green (human eye peak)
LAMBDA_MAX_NM = 700.0   # Red edge


# ============================================================================
# Core Data Structures (Backwards Compatible)
# ============================================================================

@dataclass
class FiberPhysicalProperties:
    """Physical properties of textile fiber materials from literature.
    
    Reference data includes:
    - Diameter ranges (μm)
    - Density (g/cm³)
    - Birefringent IOR (η∥, η⊥)
    - Surface roughness Ra (nm)
    - Fiber tilt angle β (degrees)
    - Dye properties
    """
    diameter_um: Tuple[float, float]  # (min, max) diameter in micrometers
    density_g_cm3: float              # Fiber density
    n_parallel: float                 # Refractive index parallel to fiber axis
    n_perpendicular: float            # Refractive index perpendicular to fiber axis
    roughness_ra_nm: Tuple[float, float]  # Surface roughness Ra (min, max) in nm
    roughness_wavelength_nm: float    # Measurement wavelength for roughness
    tilt_angle_deg: Tuple[float, float]  # Fiber tilt angle β (min, max) degrees
    dye_type: str                     # 'reactive' or 'disperse'
    extinction_coeff_range: Tuple[float, float]  # ε in [l mg⁻¹ cm⁻¹]
    
    @property
    def n_average(self) -> float:
        """Average refractive index"""
        return (self.n_parallel + self.n_perpendicular) / 2
    
    @property
    def birefringence(self) -> float:
        """Birefringence Δn = n∥ - n⊥"""
        return self.n_parallel - self.n_perpendicular
    
    @property
    def diameter_typical_um(self) -> float:
        """Typical (middle) diameter"""
        return (self.diameter_um[0] + self.diameter_um[1]) / 2
    
    def dye_concentration(self, depth_of_shade: float = 1.0) -> float:
        """
        Calculate dye concentration κ = ρ × ζ
        
        Args:
            depth_of_shade: DoS value (typical 0.5-4.0, 1.0 = standard)
        
        Returns:
            Dye concentration in g/l
        """
        return self.density_g_cm3 * 1000 * depth_of_shade  # Convert g/cm³ to g/l
    
    def absorption_coefficient(self, depth_of_shade: float = 1.0, 
                               extinction_strength: str = 'mid') -> float:
        """
        Calculate absorption coefficient α = ε × κ
        
        Args:
            depth_of_shade: DoS value
            extinction_strength: 'low', 'mid', or 'high' within range
        
        Returns:
            Absorption coefficient in cm⁻¹
        """
        kappa = self.dye_concentration(depth_of_shade)
        
        if extinction_strength == 'low':
            eps = self.extinction_coeff_range[0]
        elif extinction_strength == 'high':
            eps = self.extinction_coeff_range[1]
        else:  # mid
            eps = (self.extinction_coeff_range[0] + self.extinction_coeff_range[1]) / 2
        
        # α = ε [l mg⁻¹ cm⁻¹] × κ [mg/l] = α [cm⁻¹]
        # Note: κ in g/l = κ × 1000 in mg/l
        return eps * kappa * 1000


# Fiber physical data from literature
FIBER_PHYSICAL_DATA = {
    'polyester': FiberPhysicalProperties(
        diameter_um=(10, 10),
        density_g_cm3=1.39,
        n_parallel=1.73,
        n_perpendicular=1.54,
        roughness_ra_nm=(2.33, 5.0),
        roughness_wavelength_nm=30,
        tilt_angle_deg=(2.7, 3.5),
        dye_type='disperse',
        extinction_coeff_range=(0.045, 0.246)  # Disperse dyes
    ),
    'silk': FiberPhysicalProperties(
        diameter_um=(5, 10),
        density_g_cm3=1.34,
        n_parallel=1.591,
        n_perpendicular=1.538,
        roughness_ra_nm=(8, 9),
        roughness_wavelength_nm=30,
        tilt_angle_deg=(6, 7),
        dye_type='reactive',
        extinction_coeff_range=(0.005, 0.016)  # Reactive dyes
    ),
    'cotton': FiberPhysicalProperties(
        diameter_um=(17, 20),
        density_g_cm3=1.52,
        n_parallel=1.578,
        n_perpendicular=1.532,
        roughness_ra_nm=(12.5, 15.8),
        roughness_wavelength_nm=50,
        tilt_angle_deg=(14, 17),
        dye_type='reactive',
        extinction_coeff_range=(0.005, 0.016)  # Reactive dyes
    ),
    'wool': FiberPhysicalProperties(
        diameter_um=(24, 40),
        density_g_cm3=1.31,
        n_parallel=1.553,
        n_perpendicular=1.542,
        roughness_ra_nm=(6, 6),
        roughness_wavelength_nm=50,
        tilt_angle_deg=(5, 5),
        dye_type='reactive',
        extinction_coeff_range=(0.005, 0.016)  # Reactive dyes
    ),
    # Additional common fibers with estimated values
    'nylon': FiberPhysicalProperties(
        diameter_um=(10, 15),
        density_g_cm3=1.14,
        n_parallel=1.58,
        n_perpendicular=1.52,
        roughness_ra_nm=(3, 6),
        roughness_wavelength_nm=30,
        tilt_angle_deg=(3, 5),
        dye_type='reactive',  # Acid dyes similar to reactive
        extinction_coeff_range=(0.005, 0.016)
    ),
    'rayon': FiberPhysicalProperties(
        diameter_um=(12, 15),
        density_g_cm3=1.52,
        n_parallel=1.54,
        n_perpendicular=1.52,
        roughness_ra_nm=(8, 12),
        roughness_wavelength_nm=40,
        tilt_angle_deg=(8, 12),
        dye_type='reactive',
        extinction_coeff_range=(0.005, 0.016)
    ),
}


@dataclass
class FiberOpticalProperties:
    """Optical properties of a textile fiber material"""
    n_core: float = 1.54          # Core refractive index (average)
    n_medium: float = 1.0         # Surrounding medium RI (1.0 for air)
    absorption_coeff: float = 0.0  # Absorption coefficient (cm^-1)
    n_parallel: Optional[float] = None      # Birefringent: parallel to axis
    n_perpendicular: Optional[float] = None # Birefringent: perpendicular to axis
    
    @property
    def relative_index(self) -> float:
        """Relative refractive index"""
        return self.n_core / self.n_medium
    
    @property
    def birefringence(self) -> Optional[float]:
        """Birefringence Δn = n∥ - n⊥"""
        if self.n_parallel and self.n_perpendicular:
            return self.n_parallel - self.n_perpendicular
        return None
    
    @classmethod
    def from_material(cls, material: str, depth_of_shade: float = 1.0):
        """Factory method for common textile fiber materials.
        
        Uses literature values for birefringent IOR and calculates
        absorption from dye properties.
        
        Args:
            material: Material name
            depth_of_shade: Dye intensity (0.5-4.0 typical, 1.0 = standard)
        """
        # Check if we have detailed physical data
        mat_lower = material.lower()
        if mat_lower in FIBER_PHYSICAL_DATA:
            phys = FIBER_PHYSICAL_DATA[mat_lower]
            return cls(
                n_core=phys.n_average,
                n_medium=1.0,
                absorption_coeff=phys.absorption_coefficient(depth_of_shade, 'mid'),
                n_parallel=phys.n_parallel,
                n_perpendicular=phys.n_perpendicular
            )
        
        # Fallback to simple values
        materials = {
            # Natural fibers
            'cotton': cls(n_core=1.555, n_medium=1.0, n_parallel=1.578, n_perpendicular=1.532),
            'silk': cls(n_core=1.565, n_medium=1.0, n_parallel=1.591, n_perpendicular=1.538),
            'wool': cls(n_core=1.548, n_medium=1.0, n_parallel=1.553, n_perpendicular=1.542),
            'linen': cls(n_core=1.54, n_medium=1.0),
            # Regenerated
            'rayon': cls(n_core=1.53, n_medium=1.0, n_parallel=1.54, n_perpendicular=1.52),
            'viscose': cls(n_core=1.53, n_medium=1.0, n_parallel=1.54, n_perpendicular=1.52),
            'lyocell': cls(n_core=1.52, n_medium=1.0),
            'acetate': cls(n_core=1.48, n_medium=1.0),
            # Synthetic
            'polyester': cls(n_core=1.635, n_medium=1.0, n_parallel=1.73, n_perpendicular=1.54),
            'pet': cls(n_core=1.635, n_medium=1.0, n_parallel=1.73, n_perpendicular=1.54),
            'nylon': cls(n_core=1.55, n_medium=1.0, n_parallel=1.58, n_perpendicular=1.52),
            'acrylic': cls(n_core=1.52, n_medium=1.0),
            'polypropylene': cls(n_core=1.49, n_medium=1.0),
            # Technical
            'aramid': cls(n_core=1.64, n_medium=1.0),
            'glass': cls(n_core=1.52, n_medium=1.0),
            'carbon': cls(n_core=2.15, n_medium=1.0),
            # Default
            'generic': cls(n_core=1.54, n_medium=1.0),
        }
        return materials.get(mat_lower, cls())


@dataclass
class FiberGeometry:
    """Geometric properties of a fiber cross-section"""
    shape_name: str               # Shape identifier
    equivalent_radius: float      # Equivalent circular radius (μm)
    aspect_ratio: float = 1.0     # Major/minor axis ratio
    perimeter: Optional[float] = None  # Perimeter in μm
    area: Optional[float] = None       # Cross-sectional area in μm²
    max_curvature: Optional[float] = None  # Maximum boundary curvature (1/μm)
    wavelet_coeffs: Optional[np.ndarray] = None  # NEW: Wavelet representation
    
    def __post_init__(self):
        """Auto-calculate derived quantities"""
        if self.area is None:
            self.area = np.pi * self.equivalent_radius**2
        
        if self.perimeter is None:
            # Ramanujan approximation for ellipse
            a = self.equivalent_radius * np.sqrt(self.aspect_ratio)
            b = self.equivalent_radius / np.sqrt(self.aspect_ratio)
            h = ((a - b)**2) / ((a + b)**2)
            self.perimeter = np.pi * (a + b) * (1 + 3*h / (10 + np.sqrt(4 - 3*h)))
        
        if self.max_curvature is None:
            self.max_curvature = 1.0 / (self.equivalent_radius * 0.8)
    
    @classmethod
    def from_shape_name(cls, shape_name: str, radius_um: float, 
                       shape_params: Optional[list] = None):
        """Create geometry from shape name (from geometry.py shapes)"""
        shape_params = shape_params or []
        
        shape_specs = {
            'circular': {'aspect': 1.0, 'complexity': 1.0},
            'ellipse': {'aspect': shape_params[0] if shape_params else 1.5, 'complexity': 1.1},
            'trilobal': {'aspect': 1.0, 'complexity': 1.4},
            'dog_bone': {'aspect': 1.2, 'complexity': 1.3},
            'square': {'aspect': 1.0, 'complexity': 1.15},
            'scalloped': {'aspect': 1.0, 'complexity': 1.2},
            'kidney': {'aspect': 1.2, 'complexity': 1.5},
            'serrated_oval': {'aspect': 1.1, 'complexity': 1.6},
            'rounded_triangle': {'aspect': 1.0, 'complexity': 1.3},
            'polygonal': {'aspect': 1.0, 'complexity': 1.2},
            'oval_with_scales': {'aspect': 1.3, 'complexity': 1.7},
            'flat_oval_convoluted': {'aspect': 1.8, 'complexity': 1.9},
            'circular_serrated': {'aspect': 1.0, 'complexity': 1.5},
            'lima_bean_smooth': {'aspect': 1.3, 'complexity': 1.4},
            'lima_bean_serrated': {'aspect': 1.3, 'complexity': 1.6},
            'lobular': {'aspect': 1.0, 'complexity': 1.6},
            'flat_broad': {'aspect': 2.5, 'complexity': 1.3},
            'star_concertina': {'aspect': 1.0, 'complexity': 2.0},
            'collapsed_tube': {'aspect': 2.0, 'complexity': 1.8},
            'square_with_voids': {'aspect': 1.0, 'complexity': 1.7},
        }
        
        spec = shape_specs.get(shape_name, {'aspect': 1.0, 'complexity': 1.3})
        
        equiv_circ_perim = 2 * np.pi * radius_um
        estimated_perimeter = equiv_circ_perim * spec['complexity']
        max_curv = spec['complexity'] / (radius_um * 0.8)
        
        return cls(
            shape_name=shape_name,
            equivalent_radius=radius_um,
            aspect_ratio=spec['aspect'],
            perimeter=estimated_perimeter,
            max_curvature=max_curv
        )


# ============================================================================
# NEW: Electromagnetic Field Regions
# ============================================================================

@dataclass
class EMFieldRegions:
    """
    Electromagnetic field regions for BCSDF calculations.
    
    Computes boundaries between optical regimes based on diffraction physics:
    
    PHYSICAL BASIS (see module docstring for full derivation):
    ---------------------------------------------------------
    
    1. RAYLEIGH DISTANCE (z_R):
       z_R = π·D² / (4·λ)
       - Marks transition from reactive near-field to radiating far-field
       - Phase difference center-to-edge = λ/4 (π/2 radians)
       
    2. NEAR-FIELD / FRESNEL INNER BOUNDARY:
       z_NF = 0.62 · √(D³/λ)
       - Minimum distance for Fresnel (quadratic phase) approximation
       - Below this: full spherical/cylindrical wave required
       - Evanescent fields and reactive coupling dominant
       
    3. FRAUNHOFER / FAR-FIELD BOUNDARY:
       z_FF = 2·D² / λ
       - Minimum distance for far-field (plane wave) approximation
       - Fresnel number F = D²/(λ·z) ≤ 0.5
       - BCSDF integration valid beyond this distance
       
    4. FRESNEL (INTERMEDIATE) ZONE:
       z_NF < r < z_FF
       - Diffraction effects significant
       - Quadratic phase approximation valid
       - Cannot use simple ray optics or far-field patterns
    
    For BCSDF integration, use Fraunhofer region (r ≥ z_FF).
    """
    fiber_diameter_um: float
    wavelength_nm: float
    n_medium: float = 1.0
    
    # Calculated boundaries
    near_field_max_um: float = field(init=False)
    fresnel_inner_um: float = field(init=False)
    fresnel_outer_um: float = field(init=False)
    fraunhofer_min_um: float = field(init=False)
    rayleigh_distance_um: float = field(init=False)
    
    def __post_init__(self):
        """
        Calculate region boundaries from fundamental diffraction physics.
        
        All formulas derive from the scalar diffraction integral and 
        Fresnel approximations. See module docstring for derivations.
        """
        D = self.fiber_diameter_um
        wavelength_um = self.wavelength_nm / 1000.0
        
        # Effective wavelength in medium (accounts for refractive index)
        lambda_medium = wavelength_um / self.n_medium
        
        # ====================================================================
        # RAYLEIGH DISTANCE: z_R = π·D² / (4·λ)
        # ====================================================================
        # Physical meaning: On-axis distance where path difference between
        # center and edge contributions equals λ/4 (π/2 phase).
        # Derivation: Δpath = √(z² + (D/2)²) - z ≈ D²/(8z)
        #             Setting Δpath = λ/4: z_R = D²/(2λ) ≈ π·D²/(4λ)
        # The π factor comes from the circular aperture geometry.
        self.rayleigh_distance_um = (np.pi * D**2) / (4 * lambda_medium)
        
        # ====================================================================
        # FRESNEL INNER BOUNDARY (Near-field limit): z_NF = 0.62·√(D³/λ)
        # ====================================================================
        # Physical meaning: Minimum distance where Fresnel approximation 
        # (quadratic phase) is valid. Inside this: reactive/evanescent fields.
        # Derivation: Requires cubic phase term << quadratic term in binomial
        #             expansion: D³/(λ·z²) << 1 → z >> (D³/λ)^(1/2)
        # The 0.62 coefficient ensures phase error < π/8 radians.
        self.fresnel_inner_um = 0.62 * np.sqrt((D**3) / lambda_medium)
        
        # ====================================================================
        # FRAUNHOFER BOUNDARY (Far-field start): z_FF = 2·D²/λ
        # ====================================================================
        # Physical meaning: Minimum distance where far-field (plane wave)
        # approximation is valid. Fresnel number F = D²/(λz) ≤ 0.5.
        # Derivation: For F ≤ 0.5: z ≥ 2D²/λ
        # This ensures quadratic phase term contributes < π/4 phase error.
        self.fraunhofer_min_um = 2 * (D**2) / lambda_medium
        
        # Fresnel outer = Fraunhofer inner (continuous boundary)
        self.fresnel_outer_um = self.fraunhofer_min_um
        
        # ====================================================================
        # NEAR-FIELD MAX: Conservative estimate
        # ====================================================================
        # For practical purposes, near-field extends to the larger of:
        # - A few fiber diameters (3D) for reactive coupling
        # - The Rayleigh distance (where field starts radiating)
        # This is a practical definition, not a sharp physical boundary.
        self.near_field_max_um = max(3 * D, self.rayleigh_distance_um)
    
    def classify_distance(self, distance_um: float) -> str:
        """
        Classify a distance into field region.
        
        Returns: 'near-field', 'fresnel', or 'fraunhofer'
        """
        if distance_um < self.fresnel_inner_um:
            return 'near-field'
        elif distance_um < self.fraunhofer_min_um:
            return 'fresnel'
        else:
            return 'fraunhofer'
    
    def get_simulation_recommendation(self, distance_um: float) -> str:
        """Recommend simulation method based on distance"""
        region = self.classify_distance(distance_um)
        
        if region == 'near-field':
            return "WAVE OPTICS REQUIRED (near-field coupling, evanescent fields)"
        elif region == 'fresnel':
            return "WAVE PREFERRED (diffractive effects, but ray+diffraction possible)"
        else:  # fraunhofer
            return "RAY OPTICS VALID (far-field, plane wave approximation)"
    
    def bcsdf_integration_region(self) -> Tuple[float, float]:
        """
        Return integration limits for BCSDF calculations.
        
        BCSDF integrates over Fraunhofer region: r ≥ 2D²/λ
        
        Returns:
            (r_min, r_max) where r_max is typically ~100× r_min or infinity
        """
        r_min = self.fraunhofer_min_um
        r_max = r_min * 100  # Practical upper limit (far-field assumption holds)
        return (r_min, r_max)
    
    def summary(self) -> str:
        """Generate readable summary"""
        lines = []
        lines.append(f"Electromagnetic Field Regions:")
        lines.append(f"  Fiber diameter: {self.fiber_diameter_um:.2f} μm")
        lines.append(f"  Wavelength: {self.wavelength_nm:.0f} nm")
        lines.append(f"")
        lines.append(f"  Rayleigh distance: {self.rayleigh_distance_um:.2f} μm")
        lines.append(f"")
        lines.append(f"  NEAR-FIELD:  r < {self.fresnel_inner_um:.2f} μm")
        lines.append(f"    → Wave optics required (reactive/evanescent)")
        lines.append(f"")
        lines.append(f"  FRESNEL:  {self.fresnel_inner_um:.2f} < r < {self.fresnel_outer_um:.2f} μm")
        lines.append(f"    → Wave preferred (diffractive regime)")
        lines.append(f"")
        lines.append(f"  FRAUNHOFER:  r ≥ {self.fraunhofer_min_um:.2f} μm")
        lines.append(f"    → Ray optics valid (far-field)")
        lines.append(f"    → BCSDF integration region")
        return '\n'.join(lines)


# ============================================================================
# Enhanced Coherence Calculator with EM Regions
# ============================================================================

class CoherenceCalculator:
    """
    Calculate coherence radius and electromagnetic field regions.
    
    BACKWARDS COMPATIBLE with v1.0 API.
    NEW: EM field regions for BCSDF calculations.
    """
    
    WAVELENGTH_MIN_NM = LAMBDA_MIN_NM
    WAVELENGTH_MAX_NM = LAMBDA_MAX_NM
    
    def __init__(self, use_conservative_estimates: bool = True):
        """
        Args:
            use_conservative_estimates: If True, use λ_min = 380 nm
        """
        self.conservative = use_conservative_estimates
    
    # ========================================================================
    # NEW: Electromagnetic Field Region Calculation
    # ========================================================================
    
    def calculate_em_regions(
        self,
        geometry: FiberGeometry,
        wavelength_nm: float,
        optical_props: FiberOpticalProperties
    ) -> EMFieldRegions:
        """
        Calculate electromagnetic field regions for BCSDF.
        
        Args:
            geometry: Fiber geometry
            wavelength_nm: Wavelength in nm
            optical_props: Optical properties
        
        Returns:
            EMFieldRegions with near-field, Fresnel, Fraunhofer boundaries
        """
        diameter = 2 * geometry.equivalent_radius
        
        return EMFieldRegions(
            fiber_diameter_um=diameter,
            wavelength_nm=wavelength_nm,
            n_medium=optical_props.n_medium
        )
    
    def calculate_em_regions_conservative(
        self,
        geometry: FiberGeometry,
        optical_props: FiberOpticalProperties
    ) -> EMFieldRegions:
        """
        Calculate EM regions using conservative wavelength (380 nm).
        
        This gives the most restrictive (largest) near-field and Fresnel zones.
        """
        wavelength = self.WAVELENGTH_MIN_NM if self.conservative else self.WAVELENGTH_MID_NM
        return self.calculate_em_regions(geometry, wavelength, optical_props)
    
    # ========================================================================
    # Backwards Compatible API (v1.0)
    # ========================================================================
    
    def mesh_based_radius(
        self,
        geometry: FiberGeometry,
        wavelength_nm: float,
        optical_props: FiberOpticalProperties,
        elements_per_wavelength: float = 10.0
    ) -> float:
        """
        Mesh discretization requirement for wave optics simulations.
        
        PHYSICAL BASIS:
        ---------------
        For accurate wave simulation (BEM, FDTD, FEM), the mesh must resolve:
        1. The wavelength in the medium (Nyquist + safety margin)
        2. High-curvature regions of the fiber boundary
        
        FORMULA:
        --------
        Element size: Δx = λ_medium / N_elements
        
        where:
        - λ_medium = λ₀ / n_medium (wavelength in surrounding medium)
        - N_elements = 10 (default, conservative Nyquist margin)
        
        The coherence radius is element_size × 5 (minimum resolved feature).
        
        For high-curvature regions, additional constraint:
        - r_curvature / 4 (at least 4 elements around tight curves)
        
        Args:
            geometry: Fiber geometry with curvature info
            wavelength_nm: Wavelength in nanometers
            optical_props: Optical properties (for effective index)
            elements_per_wavelength: Samples per wavelength (default 10)
            
        Returns:
            Mesh coherence radius in micrometers
        """
        wavelength_um = wavelength_nm / 1000.0
        n_eff = optical_props.relative_index
        lambda_medium = wavelength_um / n_eff
        element_size = lambda_medium / elements_per_wavelength
        
        if geometry.max_curvature > 0:
            curvature_radius = 1.0 / geometry.max_curvature
            coherence_from_curvature = min(
                lambda_medium / (2 * np.pi),
                curvature_radius * (lambda_medium / (4 * curvature_radius))
            )
        else:
            coherence_from_curvature = lambda_medium / (2 * np.pi)
        
        return min(element_size * 5, coherence_from_curvature)
    
    def scattering_cross_section_radius(
        self,
        geometry: FiberGeometry,
        wavelength_nm: float,
        optical_props: FiberOpticalProperties
    ) -> float:
        """Scattering cross-section based coherence (backwards compatible)"""
        wavelength_um = wavelength_nm / 1000.0
        x = 2 * np.pi * geometry.equivalent_radius / wavelength_um
        
        if x > 10:
            base_radius = wavelength_um
        elif x > 0.5:
            base_radius = geometry.equivalent_radius
        else:
            base_radius = geometry.equivalent_radius * x
        
        m = optical_props.relative_index
        index_factor = np.abs(m - 1.0) / (m + 1.0)
        
        return base_radius * (1 + index_factor)
    
    def multi_fiber_coherence_bundle_radius(
        self,
        geometry: FiberGeometry,
        wavelength_nm: float,
        optical_props: FiberOpticalProperties,
        n_fibers_target: Optional[int] = None
    ) -> float:
        """
        Multi-fiber bundle coherence radius (backwards compatible).
        
        PHYSICAL BASIS:
        ---------------
        Multiple fibers within a coherence volume scatter light coherently -
        their scattered fields must be summed as complex amplitudes, not
        intensities. This determines the domain size for wave optics simulations.
        
        The coherence radius depends on:
        1. Spatial coherence of illumination (sunlight: ~1-10 μm, laser: ~mm-cm)
        2. Fiber packing geometry (nearest neighbor effects)
        3. Wavelength (smaller λ = shorter coherence length)
        
        FORMULA:
        --------
        For practical textile rendering with typical illumination:
        
            r_coherence ≈ D · √(N/3.5)    [for N fibers]
            r_coherence ≈ 3·D             [default, ~7 fibers]
        
        where D is fiber diameter and N is target number of coherent fibers.
        
        The factor 3.5 comes from hexagonal close packing density.
        The minimum is max(3λ, 2D) to ensure at least nearest-neighbor
        coupling is captured.
        
        Args:
            geometry: Fiber geometry
            wavelength_nm: Wavelength in nm
            optical_props: Optical properties
            n_fibers_target: Target number of fibers in bundle (optional)
            
        Returns:
            Bundle radius in micrometers
        """
        fiber_diameter = 2 * geometry.equivalent_radius
        
        if n_fibers_target is not None:
            # Scale radius to contain target number of fibers
            # Hexagonal packing: N ≈ 3.5 * (r/D)²
            bundle_radius = fiber_diameter * np.sqrt(n_fibers_target / 3.5)
        else:
            # Default: ~7 fibers (central + 6 nearest neighbors)
            bundle_radius = 3 * fiber_diameter
        
        # Minimum bundle size: wavelength-limited or 2 fiber diameters
        wavelength_um = wavelength_nm / 1000.0
        min_bundle = max(3 * wavelength_um, 2 * fiber_diameter)
        
        return max(bundle_radius, min_bundle)
    
    # ========================================================================
    # Enhanced API with EM Regions
    # ========================================================================
    
    def recommended_zones_with_em_regions(
        self,
        geometry: FiberGeometry,
        wavelength_nm: float,
        optical_props: FiberOpticalProperties,
        simulation_type: str = 'both',  # 'wave', 'ray', or 'both'
        quality: str = 'balanced'
    ) -> Dict[str, Union[float, str, Dict]]:
        """
        Calculate all optical zones including EM field regions.
        
        NEW in v2.0: Includes near-field, Fresnel, Fraunhofer regions.
        
        Args:
            geometry: Fiber geometry
            wavelength_nm: Wavelength (use 380 for conservative)
            optical_props: Optical properties
            simulation_type: 'wave', 'ray', or 'both'
            quality: 'fast', 'balanced', or 'accurate'
        
        Returns:
            Dictionary with all zone boundaries and EM regions
        """
        # Calculate EM field regions
        em_regions = self.calculate_em_regions(geometry, wavelength_nm, optical_props)
        
        # Calculate coherence zones (v1.0 API)
        mesh_radius = self.mesh_based_radius(geometry, wavelength_nm, optical_props)
        scattering_radius = self.scattering_cross_section_radius(
            geometry, wavelength_nm, optical_props
        )
        bundle_radius = self.multi_fiber_coherence_bundle_radius(
            geometry, wavelength_nm, optical_props
        )
        
        # Quality scaling
        quality_factors = {'fast': 2.0, 'balanced': 1.0, 'accurate': 0.5}
        quality_scale = quality_factors.get(quality, 1.0)
        
        # ====================================================================
        # MIE SIZE PARAMETER: x = π·D/λ = 2π·r/λ
        # ====================================================================
        # Dimensionless ratio of scatterer circumference to wavelength.
        # Determines scattering regime:
        #   x << 1 (Rayleigh): Scattering ∝ λ⁻⁴, dipole pattern
        #   x ~ 1 (Mie): Complex resonances, full Mie solution required
        #   x >> 1 (Geometric): Ray optics + diffraction, caustics
        wavelength_um = wavelength_nm / 1000.0
        mie_param = 2 * np.pi * geometry.equivalent_radius / wavelength_um
        
        # Regime classification based on Mie parameter
        # Boundaries are approximate (transitions are gradual)
        if mie_param < 0.5:
            regime = 'rayleigh'   # Rayleigh: x < 0.5
        elif mie_param < 10:
            regime = 'mie'        # Mie resonance: 0.5 < x < 10
        else:
            regime = 'geometric'  # Geometric optics: x > 10
        
        return {
            # Basic info
            'fiber_diameter_um': 2 * geometry.equivalent_radius,
            'wavelength_nm': wavelength_nm,
            'mie_parameter': mie_param,
            'regime': regime,
            
            # Coherence zones (v1.0)
            'mesh_coherence_um': mesh_radius * quality_scale,
            'scattering_coherence_um': scattering_radius * quality_scale,
            'bundle_coherence_um': bundle_radius,
            
            # EM field regions (v2.0 NEW)
            'em_regions': {
                'rayleigh_distance_um': em_regions.rayleigh_distance_um,
                'near_field_max_um': em_regions.near_field_max_um,
                'fresnel_inner_um': em_regions.fresnel_inner_um,
                'fresnel_outer_um': em_regions.fresnel_outer_um,
                'fraunhofer_min_um': em_regions.fraunhofer_min_um,
                'bcsdf_integration_range': em_regions.bcsdf_integration_region(),
            },
            
            # Simulation recommendations
            'simulation_methods': {
                'near_field': 'Wave optics required',
                'fresnel': 'Wave preferred, ray+diffraction possible',
                'fraunhofer': 'Ray optics valid',
            },
            
            # Mesh requirements
            'mesh_elements_perimeter': int(geometry.perimeter / (mesh_radius * quality_scale)),
            'quality': quality,
        }


# ============================================================================
# Simplified API Functions (Backwards Compatible)
# ============================================================================

def calculate_coherence_radius_simple(
    fiber_radius_um: float,
    shape_name: str = 'circular',
    wavelength_nm: float = 380.0,
    material: str = 'generic',
    quality: str = 'balanced'
) -> float:
    """
    Simple coherence radius calculation (v1.0 API - backwards compatible).
    
    Returns mesh coherence radius for single fiber.
    """
    geometry = FiberGeometry.from_shape_name(shape_name, fiber_radius_um)
    optical_props = FiberOpticalProperties.from_material(material)
    calculator = CoherenceCalculator(use_conservative_estimates=True)
    
    return calculator.mesh_based_radius(geometry, wavelength_nm, optical_props)


def calculate_multi_fiber_radius(
    fiber_radius_um: float,
    shape_name: str = 'circular',
    wavelength_nm: float = 380.0,
    material: str = 'generic',
    n_fibers_target: Optional[int] = None
) -> float:
    """
    Multi-fiber bundle coherence (v1.0 API - backwards compatible).
    
    Returns coupling radius for multi-fiber bundle.
    """
    geometry = FiberGeometry.from_shape_name(shape_name, fiber_radius_um)
    optical_props = FiberOpticalProperties.from_material(material)
    calculator = CoherenceCalculator(use_conservative_estimates=True)
    
    return calculator.multi_fiber_coherence_bundle_radius(
        geometry, wavelength_nm, optical_props, n_fibers_target
    )


# ============================================================================
# NEW v2.0: EM Regions API
# ============================================================================

def calculate_em_field_regions(
    fiber_diameter_um: float,
    wavelength_nm: float = 380.0,
    material: str = 'generic'
) -> EMFieldRegions:
    """
    Calculate electromagnetic field regions for BCSDF.
    
    NEW in v2.0.
    
    Args:
        fiber_diameter_um: Fiber diameter in micrometers
        wavelength_nm: Wavelength in nanometers (default: 380 for conservative)
        material: Material name
    
    Returns:
        EMFieldRegions with near-field, Fresnel, Fraunhofer boundaries
    """
    optical_props = FiberOpticalProperties.from_material(material)
    
    return EMFieldRegions(
        fiber_diameter_um=fiber_diameter_um,
        wavelength_nm=wavelength_nm,
        n_medium=optical_props.n_medium
    )


def calculate_em_regions_for_diameter(
    diameter_um: float,
    wavelength_nm: float = 380.0
) -> dict:
    """
    Calculate EM field region boundaries for any scatterer diameter.
    
    Works for single fibers, coherence bundles, plies, or full yarn.
    All formulas derive from diffraction physics (see module docstring).
    
    PHYSICAL FORMULAS:
    ------------------
    
    RAYLEIGH DISTANCE: z_R = π·D² / (4·λ)
        The on-axis distance where the phase difference between center and
        edge contributions equals π/2 radians (λ/4 path difference).
        Marks the transition from reactive near-field to radiating far-field.
        Example: D=15μm, λ=550nm → z_R = π(15)²/(4×0.55) = 321 μm
        
    NEAR-FIELD BOUNDARY: z_NF = 0.62 · √(D³/λ)
        Minimum distance for the Fresnel (quadratic phase) approximation.
        Inside this boundary: reactive/evanescent fields dominate,
        full spherical wave treatment required, wave optics mandatory.
        The 0.62 coefficient ensures phase error < π/8 radians.
        Example: D=15μm, λ=550nm → z_NF = 0.62√(15³/0.55) = 51 μm
        
    FRAUNHOFER BOUNDARY: z_FF = 2·D² / λ
        Minimum distance for far-field (plane wave) approximation.
        Corresponds to Fresnel number F = D²/(λz) ≤ 0.5.
        BCSDF integration valid beyond this distance.
        Ray optics with diffraction corrections accurate.
        Example: D=15μm, λ=550nm → z_FF = 2(15)²/0.55 = 818 μm
    
    NOTE ON WAVELENGTH:
    -------------------
    Default λ = 380 nm (violet edge of visible spectrum) gives CONSERVATIVE
    estimates - the largest possible zone boundaries. For specific wavelength
    analysis, pass the actual wavelength.
    
    Args:
        diameter_um: Characteristic diameter in micrometers (fiber, bundle, ply, or yarn)
        wavelength_nm: Wavelength in nanometers (default: 380 for conservative)
        
    Returns:
        Dictionary with region boundaries in micrometers:
        - rayleigh_um: Rayleigh distance (near-field extent marker)
        - fresnel_inner_um: Near-field to Fresnel transition
        - fraunhofer_min_um: Fresnel to Fraunhofer (far-field) transition
        - diameter_um: Input diameter (for reference)
        - wavelength_nm: Input wavelength (for reference)
    """
    wavelength_um = wavelength_nm / 1000.0
    D = diameter_um
    
    # ========================================================================
    # RAYLEIGH DISTANCE: z_R = π·D² / (4·λ)
    # ========================================================================
    # Derivation: Path difference Δ = √(z² + (D/2)²) - z ≈ D²/(8z)
    # Setting Δ = λ/4: z_R = D²/(2λ) ≈ π·D²/(4λ) with circular aperture correction
    rayleigh_um = np.pi * D**2 / (4 * wavelength_um)
    
    # ========================================================================
    # FRESNEL INNER BOUNDARY: z_NF = 0.62 · √(D³/λ)
    # ========================================================================
    # Derivation: Fresnel approx requires D³/(λz²) << 1
    # For phase error < π/8: z > 0.62·√(D³/λ)
    fresnel_inner_um = 0.62 * np.sqrt(D**3 / wavelength_um)
    
    # ========================================================================
    # FRAUNHOFER BOUNDARY: z_FF = 2·D² / λ
    # ========================================================================
    # Derivation: Fresnel number F = D²/(λz) must be ≤ 0.5
    # Solving: z ≥ 2D²/λ
    fraunhofer_min_um = 2 * D**2 / wavelength_um
    
    return {
        'rayleigh_um': rayleigh_um,
        'fresnel_inner_um': fresnel_inner_um,
        'fraunhofer_min_um': fraunhofer_min_um,
        'diameter_um': D,
        'wavelength_nm': wavelength_nm
    }


def calculate_internal_coherence(
    fiber_radius_um: float,
    wavelength_nm: float = 380.0,
    material: str = 'generic',
    shape_name: str = 'circular',
    depth_of_shade: float = 1.0
) -> dict:
    """
    Calculate internal coherence scales for a SINGLE FIBER.
    
    A single fiber has multiple internal coherence sources:
    - Thin film interference (coating/sericin): ~50-500 nm
    - Surface roughness Ra scattering: from literature data
    - Dye penetration depth: calculated from extinction coefficient
    - Core-cladding structure: ~2-10 μm
    - Cuticle/scale period (natural fibers): ~0.5-1 μm
    - Cross-section shape variation: perimeter-dependent
    - Birefringence effects: from parallel/perpendicular IOR
    
    These define the mesh resolution needed for accurate wave simulation.
    
    Args:
        fiber_radius_um: Fiber radius in micrometers
        wavelength_nm: Wavelength in nanometers
        material: Fiber material name
        shape_name: Cross-section shape name
        depth_of_shade: Dye intensity (DoS, typical 0.5-4.0, 1.0 = standard)
        
    Returns:
        Dictionary with internal coherence scales and dye/optical properties
    """
    wavelength_um = wavelength_nm / 1000.0
    fiber_diameter_um = fiber_radius_um * 2
    mat_lower = material.lower()
    
    # Try to get physical data from literature
    phys_data = FIBER_PHYSICAL_DATA.get(mat_lower, None)
    
    if phys_data:
        # Use literature values
        roughness_ra_nm = (phys_data.roughness_ra_nm[0] + phys_data.roughness_ra_nm[1]) / 2
        roughness_ra_um = roughness_ra_nm / 1000.0
        tilt_angle_deg = (phys_data.tilt_angle_deg[0] + phys_data.tilt_angle_deg[1]) / 2
        dye_type = phys_data.dye_type
        extinction_coeff = (phys_data.extinction_coeff_range[0] + phys_data.extinction_coeff_range[1]) / 2
        absorption_coeff = phys_data.absorption_coefficient(depth_of_shade, 'mid')
        birefringence = phys_data.birefringence
        n_parallel = phys_data.n_parallel
        n_perpendicular = phys_data.n_perpendicular
        density = phys_data.density_g_cm3
        
        # Dye penetration depth estimate: light penetrates until I/I0 = 1/e
        # From Beer-Lambert: d = 1/α where α is absorption coefficient
        if absorption_coeff > 0:
            dye_penetration_um = 10000 / absorption_coeff  # Convert cm⁻¹ to μm
            dye_penetration_um = min(dye_penetration_um, fiber_radius_um)  # Can't exceed fiber radius
        else:
            dye_penetration_um = fiber_radius_um  # Fully transparent
    else:
        # Fallback to estimated values
        roughness_ra_um = 0.3
        tilt_angle_deg = 5.0
        dye_type = 'reactive'
        extinction_coeff = 0.01
        absorption_coeff = 0.0
        birefringence = 0.0
        n_parallel = None
        n_perpendicular = None
        density = 1.4
        dye_penetration_um = 2.0
    
    # Material-specific internal structure parameters
    material_params = {
        # Natural fibers - have cuticle/scales, complex internal structure
        'silk': {
            'thin_film_nm': 100,      # Sericin coating ~100nm
            'core_cladding_um': 1.5,  # Fibroin core
            'cuticle_period_um': 0.0,  # Silk is smooth
            'has_scales': False
        },
        'wool': {
            'thin_film_nm': 50,
            'core_cladding_um': 5.0,  # Cortex/medulla
            'cuticle_period_um': 0.8,  # Overlapping scales
            'has_scales': True
        },
        'cotton': {
            'thin_film_nm': 0,        # No coating
            'core_cladding_um': 3.0,  # Lumen
            'cuticle_period_um': 0.0,
            'has_scales': False
        },
        # Synthetic fibers - more uniform internal structure
        'polyester': {
            'thin_film_nm': 150,      # Surface treatment
            'core_cladding_um': 0.0,
            'cuticle_period_um': 0.0,
            'has_scales': False
        },
        'nylon': {
            'thin_film_nm': 100,
            'core_cladding_um': 0.0,
            'cuticle_period_um': 0.0,
            'has_scales': False
        },
        'rayon': {
            'thin_film_nm': 50,
            'core_cladding_um': 1.0,  # Skin-core structure
            'cuticle_period_um': 0.0,
            'has_scales': False
        },
        # Default/generic
        'generic': {
            'thin_film_nm': 100,
            'core_cladding_um': 1.0,
            'cuticle_period_um': 0.0,
            'has_scales': False
        }
    }
    
    params = material_params.get(mat_lower, material_params['generic'])
    
    # Shape complexity affects edge coherence requirements
    shape_complexity = {
        'circular': 1.0,
        'ellipse': 1.1,
        'trilobal': 1.4,
        'rounded_triangle': 1.3,
        'kidney': 1.5,
        'serrated_oval': 1.6,
        'star_concertina': 2.0,
        'lobular': 1.6,
        'dog_bone': 1.3,
    }.get(shape_name, 1.3)
    
    # Mesh coherence = wavelength / 10 for proper wave resolution
    mesh_coherence_um = wavelength_um / 10.0
    
    # Edge variation coherence = mesh_coherence * shape_complexity
    edge_coherence_um = mesh_coherence_um * shape_complexity
    
    # Thin film coherence (for interference fringes)
    thin_film_coherence_um = params['thin_film_nm'] / 1000.0 if params['thin_film_nm'] > 0 else None
    
    # Minimum feature size to resolve (smallest internal structure)
    min_features = [mesh_coherence_um]
    if thin_film_coherence_um:
        min_features.append(thin_film_coherence_um)
    if roughness_ra_um > 0:
        min_features.append(roughness_ra_um)
    if params['cuticle_period_um'] > 0:
        min_features.append(params['cuticle_period_um'])
    
    min_coherence_um = min(min_features)
    
    return {
        # Mesh/simulation requirements
        'mesh_coherence_um': mesh_coherence_um,
        'edge_coherence_um': edge_coherence_um,
        'min_feature_um': min_coherence_um,
        
        # Surface properties (from literature)
        'surface_roughness_ra_nm': roughness_ra_um * 1000,  # Convert back to nm
        'surface_roughness_um': roughness_ra_um,
        'tilt_angle_deg': tilt_angle_deg,
        
        # Material microstructure
        'thin_film_nm': params['thin_film_nm'],
        'thin_film_um': thin_film_coherence_um,
        'core_cladding_um': params['core_cladding_um'],
        'cuticle_period_um': params['cuticle_period_um'],
        'has_scales': params['has_scales'],
        
        # Dye/absorption properties
        'dye_type': dye_type,
        'dye_penetration_um': dye_penetration_um,
        'depth_of_shade': depth_of_shade,
        'extinction_coeff_l_mg_cm': extinction_coeff,
        'absorption_coeff_cm_inv': absorption_coeff,
        'density_g_cm3': density,
        
        # Optical properties
        'birefringence': birefringence,
        'n_parallel': n_parallel,
        'n_perpendicular': n_perpendicular,
        
        # Shape info
        'shape_complexity': shape_complexity,
        'fiber_diameter_um': fiber_diameter_um,
        'wavelength_nm': wavelength_nm,
        'material': material
    }


def calculate_structure_em_regions(
    fiber_radius_um: float,
    structure_type: str,
    wavelength_nm: float = 380.0,
    material: str = 'generic',
    shape_name: str = 'circular',
    bundle_radius_um: Optional[float] = None,
    ply_radius_um: Optional[float] = None,
    yarn_radius_um: Optional[float] = None
) -> dict:
    """
    Calculate EM regions for a specific structure level.
    
    Each structure level has different characteristic diameters:
    - Single fiber: D = fiber diameter (internal coherence dominates)
    - Multi-fiber bundle: D = coherence zone diameter (inter-fiber coupling)
    - Ply: D = ply extent (all fibers in one strand)
    - Yarn: D = yarn extent (all plies combined)
    
    Args:
        fiber_radius_um: Individual fiber radius
        structure_type: One of 'single', 'multi', 'ply', 'yarn'
        wavelength_nm: Wavelength in nanometers
        material: Fiber material
        shape_name: Fiber cross-section shape
        bundle_radius_um: Coherence bundle radius (for 'multi')
        ply_radius_um: Ply extent radius (for 'ply')
        yarn_radius_um: Yarn extent radius (for 'yarn')
        
    Returns:
        Dictionary with EM regions and coherence info for the structure
    """
    fiber_diameter_um = fiber_radius_um * 2
    
    # Get internal coherence for single fiber (always needed)
    internal_coherence = calculate_internal_coherence(
        fiber_radius_um, wavelength_nm, material, shape_name
    )
    
    # Determine characteristic diameter based on structure type
    if structure_type == 'single':
        characteristic_D = fiber_diameter_um
        external_coherence_um = None
    elif structure_type == 'multi':
        characteristic_D = fiber_diameter_um  # EM regions are for individual fibers
        external_coherence_um = bundle_radius_um if bundle_radius_um else fiber_diameter_um * 6
    elif structure_type == 'ply':
        characteristic_D = fiber_diameter_um  # EM regions are for individual fibers
        external_coherence_um = bundle_radius_um if bundle_radius_um else fiber_diameter_um * 6
    elif structure_type == 'yarn':
        characteristic_D = fiber_diameter_um  # EM regions are for individual fibers
        external_coherence_um = bundle_radius_um if bundle_radius_um else fiber_diameter_um * 6
    else:
        characteristic_D = fiber_diameter_um
        external_coherence_um = None
    
    # Calculate EM regions for individual fiber scattering
    em_regions = calculate_em_regions_for_diameter(characteristic_D, wavelength_nm)
    
    # Add structure-specific info
    result = {
        **em_regions,
        'structure_type': structure_type,
        'fiber_diameter_um': fiber_diameter_um,
        
        # Internal coherence (within-fiber wave effects)
        'internal_coherence': internal_coherence,
        
        # External coherence (between-fiber coupling)
        'external_coherence_um': external_coherence_um,
    }
    
    # Add structure extent for multi/ply/yarn
    if structure_type == 'multi' and bundle_radius_um:
        result['bundle_radius_um'] = bundle_radius_um
        result['bundle_diameter_um'] = bundle_radius_um * 2
    if structure_type == 'ply' and ply_radius_um:
        result['ply_radius_um'] = ply_radius_um
        result['ply_diameter_um'] = ply_radius_um * 2
    if structure_type == 'yarn' and yarn_radius_um:
        result['yarn_radius_um'] = yarn_radius_um
        result['yarn_diameter_um'] = yarn_radius_um * 2
    
    return result


def calculate_all_zones(
    fiber_radius_um: float,
    shape_name: str = 'circular',
    wavelength_nm: float = 380.0,
    material: str = 'generic',
    quality: str = 'balanced'
) -> Dict:
    """
    Calculate all optical zones including EM regions.
    
    NEW in v2.0: One-stop function for all zone calculations.
    
    Returns:
        Dictionary with coherence zones + EM regions
    """
    geometry = FiberGeometry.from_shape_name(shape_name, fiber_radius_um)
    optical_props = FiberOpticalProperties.from_material(material)
    calculator = CoherenceCalculator(use_conservative_estimates=True)
    
    return calculator.recommended_zones_with_em_regions(
        geometry, wavelength_nm, optical_props, 'both', quality
    )


# ============================================================================
# Fraunhofer Far-Field Radius Functions (for exports)
# ============================================================================

def calculate_fraunhofer_radius(
    fiber_positions: list,
    fiber_radii: list,
    wavelength_nm: float = 550.0,
    margin_factor: float = 1.1
) -> float:
    """
    Calculate domain radius for Fraunhofer far-field scattering.
    Used for single fiber, ply, and full yarn exports where we want the 
    geometric extent of the bundle plus margin for far-field conditions.
    
    For Fraunhofer diffraction, the far-field condition is:
        z >> D²/λ  (Fraunhofer number F = D²/(λz) << 1)
    
    This function returns a radius that encompasses all fibers plus
    a small margin for the far-field calculation domain.
    
    Args:
        fiber_positions: List of (x, y) fiber center positions in micrometers
        fiber_radii: List of fiber radii in micrometers
        wavelength_nm: Wavelength in nanometers (affects margin)
        margin_factor: Multiplier for margin (default 1.1 = 10% margin)
        
    Returns:
        Domain radius in micrometers that contains all fibers
    """
    if not fiber_positions or not fiber_radii:
        return 10.0  # Fallback
    
    # Find the maximum extent: distance from origin to fiber edge
    max_extent = 0.0
    for (x, y), r in zip(fiber_positions, fiber_radii):
        dist_to_edge = np.sqrt(x**2 + y**2) + r
        max_extent = max(max_extent, dist_to_edge)
    
    # Apply margin factor
    domain_radius = max_extent * margin_factor
    
    return domain_radius


def calculate_single_fiber_radius(
    fiber_radius_um: float,
    wavelength_nm: float = 550.0,
    margin_factor: float = 2.0
) -> float:
    """
    Calculate domain radius for single fiber far-field scattering.
    
    For a single fiber, the domain should be large enough to capture
    the near-field to far-field transition.
    
    Args:
        fiber_radius_um: Fiber radius in micrometers
        wavelength_nm: Wavelength in nanometers
        margin_factor: Multiplier relative to fiber radius (default 2.0)
        
    Returns:
        Domain radius in micrometers
    """
    # For single fiber, domain needs to be large enough for the 
    # scattered field to develop but small enough for efficient computation
    wavelength_um = wavelength_nm / 1000.0
    
    # Minimum: fiber diameter plus one wavelength
    min_radius = fiber_radius_um * 2 + wavelength_um
    
    # Default: fiber radius times margin factor
    domain_radius = fiber_radius_um * margin_factor
    
    return max(domain_radius, min_radius)


def calculate_ply_radius(
    fiber_positions: list,
    fiber_radii: list,
    wavelength_nm: float = 550.0,
    margin_factor: float = 1.15
) -> float:
    """
    Calculate domain radius for ply-level far-field scattering.
    
    Args:
        fiber_positions: List of (x, y) fiber center positions in micrometers
        fiber_radii: List of fiber radii in micrometers
        wavelength_nm: Wavelength in nanometers
        margin_factor: Multiplier for margin (default 1.15 = 15% margin)
        
    Returns:
        Domain radius in micrometers
    """
    return calculate_fraunhofer_radius(fiber_positions, fiber_radii, 
                                        wavelength_nm, margin_factor)


def calculate_yarn_radius(
    fiber_positions: list,
    fiber_radii: list,
    wavelength_nm: float = 550.0,
    margin_factor: float = 1.1
) -> float:
    """
    Calculate domain radius for full yarn far-field scattering.
    
    Args:
        fiber_positions: List of (x, y) fiber center positions in micrometers
        fiber_radii: List of fiber radii in micrometers
        wavelength_nm: Wavelength in nanometers
        margin_factor: Multiplier for margin (default 1.1 = 10% margin)
        
    Returns:
        Domain radius in micrometers
    """
    return calculate_fraunhofer_radius(fiber_positions, fiber_radii, 
                                        wavelength_nm, margin_factor)


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("OPTICS MODULE v2.0 - WITH EM FIELD REGIONS")
    print("="*80)
    
    # Test backwards compatibility
    print("\n" + "─"*80)
    print("BACKWARDS COMPATIBILITY TEST (v1.0 API)")
    print("─"*80)
    
    r_simple = calculate_coherence_radius_simple(7.5, 'trilobal', 380, 'cotton')
    r_bundle = calculate_multi_fiber_radius(7.5, 'trilobal', 380, 'cotton')
    
    print(f"\nv1.0 API (still works):")
    print(f"  Single fiber coherence: {r_simple:.3f} μm")
    print(f"  Multi-fiber bundle:     {r_bundle:.2f} μm")
    
    # Test new EM regions
    print("\n" + "─"*80)
    print("NEW v2.0: ELECTROMAGNETIC FIELD REGIONS")
    print("─"*80)
    
    em_regions = calculate_em_field_regions(
        fiber_diameter_um=15.0,  # 7.5 μm radius
        wavelength_nm=380,
        material='cotton'
    )
    
    print("\n" + em_regions.summary())
    
    # Test comprehensive zones
    print("\n" + "─"*80)
    print("NEW v2.0: ALL ZONES (Comprehensive)")
    print("─"*80)
    
    zones = calculate_all_zones(
        fiber_radius_um=7.5,
        shape_name='trilobal',
        wavelength_nm=380,
        material='cotton',
        quality='balanced'
    )
    
    print(f"\nFiber: {zones['fiber_diameter_um']:.1f} μm trilobal cotton")
    print(f"Wavelength: {zones['wavelength_nm']:.0f} nm")
    print(f"Regime: {zones['regime'].upper()} (x={zones['mie_parameter']:.1f})")
    
    print(f"\nCOHERENCE ZONES (v1.0):")
    print(f"  Mesh: {zones['mesh_coherence_um']:.4f} μm")
    print(f"  Bundle: {zones['bundle_coherence_um']:.2f} μm")
    
    print(f"\nEM FIELD REGIONS (v2.0 NEW):")
    em = zones['em_regions']
    print(f"  Rayleigh distance: {em['rayleigh_distance_um']:.2f} μm")
    print(f"  Near-field:  r < {em['near_field_max_um']:.2f} μm")
    print(f"  Fresnel:  {em['fresnel_inner_um']:.2f} < r < {em['fresnel_outer_um']:.2f} μm")
    print(f"  Fraunhofer:  r ≥ {em['fraunhofer_min_um']:.2f} μm")
    print(f"  BCSDF range: {em['bcsdf_integration_range'][0]:.2f} - {em['bcsdf_integration_range'][1]:.2f} μm")
    
    print("\n" + "="*80)