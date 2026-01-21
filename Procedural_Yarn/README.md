# Procedural Yarn - GUI for Yarn Generation and Simulation Export

A Tkinter-based GUI for generating procedural yarn structures and exporting them for electromagnetic simulation (BEM) and ray tracing (Virtual Goniometer).

## Quick Start

```powershell
cd Procedural_Yarn
python yarn_config_gui.py
```

## Features

- **Curve Loading**: Load fiber curve data from `.curves` files
- **Material Properties**: Configure fiber material (silk, cotton, polyester, etc.)
- **Shape Generation**: Generate fiber cross-sections (circular, trilobal, rounded triangle, etc.)
- **Ply/Yarn Structure**: Multi-ply yarn configuration with coupling zones
- **EM Region Calculation**: Physics-based electromagnetic region analysis
- **Scan Configuration**: Set wavelengths and angle ranges for simulation
- **Export for Simulation**: Generate all config files for BEM and Virtual Goniometer

## Workflow

### 1. Load Curve Data

1. Click **"Browse..."** in the Curve File section
2. Select a `.curves` file (e.g., `curves/silk1.curves`)
3. Curve data loads automatically with material properties

### 2. Configure Material Properties

**Material Tab:**
- Material type (silk, cotton, polyester, nylon, wool)
- Refractive index (Cauchy coefficients or constant)
- Extinction coefficient
- Birefringence parameters

### 3. Configure Yarn Structure

**Geometry Tab:**
- Fiber shape (circular, trilobal, rounded_triangle, kidney, etc.)
- Fiber radius (μm)
- Number of plies
- Fibers per ply
- Coupling zone radius

### 4. Configure Scan Parameters

**Scan Settings Tab:**
- Wavelengths (nm): Start, End, Step or custom list
- θ incident angles (degrees)
- φ incident angles (degrees)
- Number of far-field points

### 5. Export for Simulation

Click **"Export for Simulation"** to generate:

```
export_directory/
├── distribution_single.json      # Single fiber at origin
├── distribution_multi.json       # Multi-fiber coupling zone
├── distribution_ply0.json        # Ply 0 fibers
├── distribution_ply1.json        # Ply 1 fibers
├── distribution_ply2.json        # Ply 2 fibers
├── distribution_yarn.json        # Full yarn structure
├── sim_config.json               # BEM/FDFD simulation config
├── goniometer_config.json        # Virtual Goniometer config
├── gui_config.json               # GUI state snapshot
├── fiber_curves*.txt             # Mitsuba curve files
└── layout_*.png                  # Visualization images
```

## Configuration Files

### User Configs (`configs/`)

These files store persistent user preferences:

| File | Description |
|------|-------------|
| `user_global_configs.json` | Global settings, paths |
| `user_yarn_configs.json` | Yarn structure parameters |
| `user_weave_configs.json` | Weave pattern settings |
| `user_render_configs.json` | Render settings |
| `user_wavelet_configs.json` | Wavelet encoding parameters |
| `user_camera_configs.json` | Camera/view settings |
| `user_environment_configs.json` | Environment lighting |
| `user_generation_configs.json` | Generation parameters |

### Curve Files (`curves/`)

Pre-configured fiber curves with material properties:

| File | Material | Description |
|------|----------|-------------|
| `silk1.curves` | Silk | Fine silk fibers |
| `silk2.curves` | Silk | Coarser silk |
| `cotton1.curves` | Cotton | Standard cotton |
| `cotton2.curves` | Cotton | Fine cotton |
| `polyester1.curves` | Polyester | Synthetic fiber |

Each `.curves` file has a companion `.curves.meta.json` with metadata.

## Output Formats

### Distribution JSON

All distribution files use consistent unit-suffixed keys:

```json
{
  "shape": "rounded_triangle",
  "fiber_radius_um": 10.0,
  "domain_radius_um": 60.0,
  "coupling_zone_um": 60.0,
  "n_coeffs": 64,
  "n_fibers": 15,
  "ply_assignments": [0, 0, 0, 1, 1, 1, 2, 2, 2, ...],
  "em_regions": {
    "rayleigh_um": 826.7,
    "fresnel_inner_um": 89.9,
    "fraunhofer_min_um": 2105.3,
    "coupling_zone_um": 60.0,
    "ply_diameter_um": 523.1,
    "internal_coherence": {
      "material": "silk",
      "birefringence": 0.053,
      "n_parallel": 1.591,
      "n_perpendicular": 1.538
    }
  },
  "metadata": {
    "type": "procedural_yarn",
    "material": "silk",
    "n_plies": 3,
    "fibers_per_ply": 33,
    "physical_fiber_radius_um": 10.0
  },
  "fibers": [
    {
      "x": 0.0,
      "y": 0.0,
      "scale": 10.0,
      "rotation": 0.0,
      "wavelets": [1.0, 0.3, 0.1, ...]
    }
  ]
}
```

### BEM Config JSON

```json
{
  "wavelet": {
    "shape_name": "rounded_triangle",
    "n_coeffs": 64
  },
  "geometry": {
    "radius_um": 10.0,
    "fiber_length_um": 200.0,
    "packing_domain_radius_um": 60.0
  },
  "material": {
    "cauchy_A": 1.53,
    "cauchy_B": 0.01,
    "extinction_coeff": 0.0001
  },
  "bem": {
    "wavelengths_nm": [400.0, 550.0, 700.0],
    "theta_i_deg": {"start": 0.0, "end": 85.0, "step": 5.0},
    "phi_i_deg": {"start": 0.0, "end": 180.0, "step": 5.0}
  }
}
```

## EM Region Analysis

The GUI calculates physics-based electromagnetic field region boundaries based on
well-established antenna theory and diffraction physics. These boundaries determine
which simulation method is valid at different distances from the fiber.

### Physical Basis

For a scatterer of characteristic dimension D illuminated by wavelength λ,
the scattered field has distinct regions determined by the phase error
accumulated across the aperture. The key dimensionless parameter is the
**Fresnel number**: F = D² / (λ·z), where z is the observation distance.

### Region Definitions and Formulas

| Region | Formula | Physical Meaning |
|--------|---------|------------------|
| **Rayleigh Distance** | z_R = π·D² / (4·λ) | Near-field to far-field transition. Phase difference center-to-edge = λ/4 (π/2 radians). Within z_R, energy oscillates; beyond, it radiates. |
| **Near-field Boundary** | z_NF = 0.62·√(D³/λ) | Minimum distance for Fresnel (quadratic phase) approximation. Below: reactive/evanescent fields, full spherical wave required. The 0.62 ensures phase error < π/8. |
| **Fraunhofer Boundary** | z_FF = 2·D²/λ | Minimum distance for far-field (plane wave) approximation. Fresnel number F ≤ 0.5. BCSDF integration valid beyond this. |
| **Fresnel Zone** | z_NF < r < z_FF | Intermediate diffractive regime. Quadratic phase approximation valid, but not simple ray optics or far-field patterns. |

### Formula Derivations

#### Rayleigh Distance

The Rayleigh distance marks where the on-axis phase difference between center and edge contributions equals π/2 radians (λ/4 path difference):

```
Path difference: Δ = √(z² + (D/2)²) - z ≈ D²/(8z)  [binomial approximation]
Setting Δ = λ/4 and solving for z:

    z_R = π·D² / (4·λ)
```

#### Near-field Boundary

The Fresnel approximation requires cubic and higher terms in the binomial expansion to be negligible:

```
Condition: D³/(λ·z²) << 1
Solving for z with phase error < π/8:

    z_NF = 0.62 · √(D³/λ)
```

#### Fraunhofer Boundary

The far-field condition requires the Fresnel number F << 1:

```
F = D² / (λ·z) ≤ 0.5
Solving for z:

    z_FF = 2·D² / λ
```

### Mie Size Parameter

The **Mie parameter** x = π·D/λ determines the scattering regime:

| Mie Parameter | Regime | Scattering Behavior |
|---------------|--------|---------------------|
| x << 1 (x < 0.5) | **Rayleigh** | Scattering ∝ λ⁻⁴, dipole-like pattern (blue sky) |
| x ~ 1 (0.5 < x < 10) | **Mie** | Complex resonance patterns, full Mie solution needed |
| x >> 1 (x > 10) | **Geometric** | Ray optics + diffraction, caustics important |

### Example: Typical Textile Fiber

For a **D = 15 μm polyester fiber** at λ = 550 nm (green light):

```
Rayleigh distance:    z_R = π(15)²/(4×0.55) = 321 μm
Near-field boundary:  z_NF = 0.62√(15³/0.55) = 51 μm
Fraunhofer boundary:  z_FF = 2(15)²/0.55 = 818 μm
Mie parameter:        x = π(15)/0.55 = 86 (geometric regime)
```

At λ = 380 nm (conservative, violet - gives largest boundaries):

```
Rayleigh distance:    z_R = π(15)²/(4×0.38) = 466 μm
Near-field boundary:  z_NF = 0.62√(15³/0.38) = 61 μm  
Fraunhofer boundary:  z_FF = 2(15)²/0.38 = 1184 μm
```

### Simulation Method Recommendations

| Distance from Fiber | Method | Notes |
|---------------------|--------|-------|
| r < z_NF | **Wave Optics Required** | BEM, FDTD, or FDFD. Evanescent fields, reactive coupling. |
| z_NF < r < z_FF | **Wave Preferred** | Fresnel propagation or wave optics. Diffractive effects significant. |
| r > z_FF | **Ray Optics Valid** | BCSDF integration, ray tracing with phase-aware scattering. |

### Multi-Fiber Coherence Radius

For multiple fibers, the **coherence radius** determines the domain size where
wave interference must be computed:

```
r_coherence ≈ D · √(N/3.5)    [for N fibers in hexagonal packing]
r_coherence ≈ 3·D             [default, ~7 fibers]
```

The factor 3.5 comes from hexagonal close packing density.

**Physical meaning:**
- Fibers within this radius scatter **coherently** (complex amplitude summation)
- Fibers beyond scatter **incoherently** (intensity summation)
- Determined by spatial coherence of illumination (~1-10 μm for sunlight)

### Mesh Coherence (Numerical)

For accurate wave simulation (BEM, FDTD, FEM), the mesh must resolve:

```
Element size: Δx = λ / (10·n_medium)     [10 samples per wavelength]
Mesh coherence: ~5·Δx                     [minimum resolved feature]
```

This ensures proper phase resolution across the computational domain.

## Key Files

| File | Description |
|------|-------------|
| `yarn_config_gui.py` | Main GUI application |
| `geometry.py` | Fiber geometry utilities, Distribution class, wavelet codec |
| `optics.py` | Optical calculations, EM region analysis, coherence calculations |
| `materials.py` | Material property database with literature values |
| `optical_zones_visualization.py` | EM region plotting utilities |

## Dependencies

- Python 3.10+
- tkinter (usually included with Python)
- numpy
- matplotlib
- PIL/Pillow
- scipy (for wavelet encoding)
- mitsuba (optional, for rendering)

## References

1. Born & Wolf, "Principles of Optics", 7th ed., Ch. 8 (Fresnel/Fraunhofer diffraction)
2. Goodman, "Introduction to Fourier Optics", 4th ed., Ch. 4 (Diffraction theory)
3. Bohren & Huffman, "Absorption and Scattering of Light by Small Particles" (Mie theory)
4. Balanis, "Antenna Theory", 4th ed., Ch. 2 (Near/Far field regions)
5. Van de Hulst, "Light Scattering by Small Particles" (Mie scattering)

## See Also

- [Main Project README](../README.md) - Overview and workflow
- [BEM Solver](../BEM/README.md) - Electromagnetic simulation
- [MC (Virtual Goniometer)](../MC/README.md) - Ray tracing simulation
