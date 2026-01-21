# Wave-Based Multi-Scale Material Appearance Pipeline

A unified framework for predicting the appearance of fibrous materials (textiles, hair, fur) from first principles. This pipeline bridges microscopic physical parameters with macroscopic visual appearance through wavelet-based geometry, electromagnetic simulation (BEM), and GPU-accelerated ray tracing.

## Project Structure

```
Wave Based Multi Scale Materials/
├── Procedural_Yarn/          # GUI for yarn generation and export
│   ├── tk_yarn_weave_export_wavelets_EDITED.py  # Main GUI application
│   ├── geometry.py           # Fiber/yarn geometry utilities
│   ├── optics.py             # Optical calculations & EM regions
│   └── configs/              # User configuration files
│
├── BEM/                      # Boundary Element Method solver (Python/CUDA)
│   ├── BCSDF_BEM.py          # Main BEM simulation script
│   ├── geometry.py           # Distribution & wavelet codec
│   ├── config.py             # Configuration parameters
│   └── config_loader.py      # JSON config loading utilities
│
├── MC/       # OptiX/CUDA ray tracing goniometer
│   ├── src/                  # C++/CUDA source code
│   ├── configs/              # Runtime configuration files
│   └── scripts/              # Python plotting utilities
│
└── Simulation Inputs/        # Exported distributions for simulation
    └── shape_distributions/  # Fiber distribution JSON files
```

## Quick Start Workflow

### 1. Generate Yarn Geometry (Procedural_Yarn GUI)

```powershell
cd Procedural_Yarn
python tk_yarn_weave_export_wavelets_EDITED.py
```

1. Load a curve file (e.g., `curves/silk1.curves`)
2. Configure yarn parameters (material, shape, plies)
3. Set scan parameters (wavelengths, angles)
4. Click **"Export for Simulation"** to generate:
   - `distribution_single.json` - Single fiber reference
   - `distribution_multi.json` - Multi-fiber coupling zone
   - `distribution_ply*.json` - Individual ply distributions
   - `distribution_yarn.json` - Full yarn structure
   - `sim_config.json` - BEM/FDFD simulation config
   - `goniometer_config.json` - Virtual goniometer config

### 2. Run BEM Simulation

```powershell
cd BEM
conda activate scat_env

# Default: single + multi fiber
python BCSDF_BEM.py --export-dir "..\Simulation Inputs\shape_distributions\yarn_distribution"

# Specify distributions to simulate
python BCSDF_BEM.py -e "..\Simulation Inputs\shape_distributions\yarn_distribution" --dist single multi yarn
python BCSDF_BEM.py -e "..\Simulation Inputs\shape_distributions\yarn_distribution" --dist plies
python BCSDF_BEM.py -e "..\Simulation Inputs\shape_distributions\yarn_distribution" --full
```

**Distribution options:**
- `single` - Single fiber at origin (reference baseline)
- `multi` - Multi-fiber coupling zone bundle(s)
- `plies` - All individual ply distributions
- `yarn` - Full yarn structure
- `all` - All available distributions

### 3. Run Virtual Goniometer (Optional)

```powershell
cd MC

# Build (first time or after code changes)
cmake --build build --config Release

# Run simulation
.\build\Release\virtual_goniometer.exe --config "..\Simulation Inputs\shape_distributions\yarn_distribution\goniometer_config.json"
```

## Environment Setup

### BEM (Python)

```powershell
cd BEM
conda env create -f environment.yml
conda activate scat_env

# Optional: GPU acceleration
pip install cupy-cuda12x  # Match your CUDA version
```

### Virtual Goniometer (C++/CUDA)

**Prerequisites:**
- CUDA Toolkit 13.x
- OptiX SDK 9.1.0
- Visual Studio 2022 Build Tools
- vcpkg

See [Virtual_Goniometer/README.md](Virtual_Goniometer/README.md) for detailed build instructions.

## Distribution JSON Format

All distribution files use consistent unit-suffixed keys:

```json
{
  "shape": "rounded_triangle",
  "fiber_radius_um": 10.0,
  "domain_radius_um": 60.0,
  "coupling_zone_um": 60.0,
  "n_coeffs": 64,
  "n_fibers": 15,
  "ply_assignments": [0, 0, 0, 1, 1, 1, ...],
  "em_regions": {
    "rayleigh_um": 826.7,
    "fresnel_inner_um": 89.9,
    "fraunhofer_min_um": 2105.3,
    "coupling_zone_um": 60.0,
    "ply_diameter_um": 523.1
  },
  "metadata": {
    "material": "silk",
    "n_plies": 3,
    "fibers_per_ply": 33
  },
  "fibers": [
    {"x": 0.0, "y": 0.0, "scale": 10.0, "rotation": 0.0, "wavelets": [...]}
  ]
}
```

## Key Concepts

### Electromagnetic Field Regions

The pipeline calculates physics-based electromagnetic field region boundaries:

| Region | Formula | Physical Meaning |
|--------|---------|------------------|
| **Rayleigh Distance** | z_R = π·D²/(4·λ) | Near-field to far-field transition. Phase difference center-to-edge = λ/4. Energy oscillates within, radiates beyond. |
| **Near-field Boundary** | z_NF = 0.62·√(D³/λ) | Minimum distance for Fresnel approximation. Below: reactive/evanescent fields, wave optics required. |
| **Fraunhofer Boundary** | z_FF = 2·D²/λ | Far-field start. Fresnel number F ≤ 0.5. BCSDF integration and ray optics valid beyond. |
| **Fresnel Zone** | z_NF < r < z_FF | Diffractive regime. Wave optics preferred but not mandatory. |

**Example (D = 15 μm fiber, λ = 550 nm):**
- Rayleigh: 321 μm | Near-field: 51 μm | Fraunhofer: 818 μm | Mie x = 86 (geometric)

### Mie Size Parameter

The Mie parameter x = π·D/λ determines scattering regime:

| x Value | Regime | Behavior |
|---------|--------|----------|
| x < 0.5 | Rayleigh | Scattering ∝ λ⁻⁴, dipole pattern |
| 0.5 < x < 10 | Mie | Complex resonances, full Mie solution |
| x > 10 | Geometric | Ray optics + diffraction, caustics |

### Wavelet Representation

Fiber cross-sections are encoded as Haar wavelet coefficients, enabling:
- Compact multi-resolution shape representation
- Diverse shapes (circular, trilobal, kidney, etc.)
- Efficient GPU decoding

### Multi-Scale Coherence

- **Single Fiber**: Intrinsic iridescence, diffraction glints
- **Multi-Fiber Bundle**: Coherent interference, structure factor, speckle
- **Ply/Yarn**: Hierarchical scattering from fiber assemblies

## Output Files

### BEM Output (`BEM/data/{timestamp}/`)

```
bcsdf/
├── fiber_bsdf_single.npz    # Single fiber BCSDF
├── fiber_bsdf_multi.npz     # Multi-fiber BCSDF
├── fiber_bsdf_ply*.npz      # Per-ply BCSDF
├── fiber_bsdf_yarn.npz      # Full yarn BCSDF
├── interference_texture.npz # Structure factor
└── *.csv                    # Tabular BCSDF data

plots/
├── single/                  # Single fiber debug plots
├── multi/                   # Multi-fiber debug plots
├── ply/ply*/                # Per-ply debug plots
└── yarn/                    # Yarn debug plots
```

### Virtual Goniometer Output

```
results/{distribution_name}/
├── {name}_single.csv        # Single fiber scattering
├── {name}_multi.csv         # Multi-fiber scattering
├── {name}_mesh.obj          # Debug mesh
└── plots/                   # Scattering visualizations
```

## Configuration Files

### sim_config.json
Controls BEM/FDFD simulation parameters: wavelengths, angles, symmetry options, material properties.

### goniometer_config.json
Controls ray tracing simulation: SPP, bounces, detector geometry, output paths.

### gui_config.json
Snapshot of all GUI settings for reproducibility.

---

## Physics of Optical Regime Calculations

This section documents the physical formulas used to calculate electromagnetic
field region boundaries throughout the pipeline.

### Fundamental Physics

For a scatterer of characteristic dimension D illuminated by wavelength λ,
the scattered field has distinct regions determined by the phase error
accumulated across the aperture. The key parameter is the **Fresnel number**:

```
F = D² / (λ·z)
```

where z is the observation distance. Different regimes correspond to different
ranges of F.

### Rayleigh Distance

**Formula:** z_R = π·D² / (4·λ)

**Derivation:** The Rayleigh distance marks where the on-axis phase difference
between center and edge contributions equals π/2 radians (λ/4 path difference):

```
Path difference: Δ = √(z² + (D/2)²) - z ≈ D²/(8z)  [binomial approximation]
Setting Δ = λ/4: z_R = D²/(2λ) ≈ π·D²/(4λ)        [with aperture correction]
```

**Physical meaning:** Within z_R, energy oscillates between field and source
(reactive near-field). Beyond z_R, energy propagates outward (radiating field).

### Near-field (Fresnel Inner) Boundary

**Formula:** z_NF = 0.62 · √(D³/λ)

**Derivation:** The Fresnel approximation requires cubic and higher terms in
the binomial expansion to be negligible:

```
Condition: D³/(λ·z²) << 1
For phase error < π/8 radians: z > 0.62·√(D³/λ)
```

**Physical meaning:** Inside z_NF, the full spherical/cylindrical wave treatment
is required. Evanescent fields and reactive coupling dominate. Wave optics mandatory.

### Fraunhofer (Far-field) Boundary

**Formula:** z_FF = 2·D² / λ

**Derivation:** Far-field requires Fresnel number F << 1:

```
F = D²/(λ·z) ≤ 0.5
Solving: z ≥ 2D²/λ
```

**Physical meaning:** Beyond z_FF, the scattered field has plane wavefronts.
Angular distribution is distance-independent. BCSDF integration is valid.
Ray optics with diffractive corrections is accurate.

### Multi-Fiber Coherence Radius

**Formula:** r_coherence ≈ D · √(N/3.5) or ~3D for ~7 fibers

**Physical basis:** Fibers within the coherence radius scatter light coherently -
their fields must be summed as complex amplitudes. Beyond this radius, scattered
intensities add incoherently. The radius is determined by:

1. Spatial coherence of illumination (sunlight: ~1-10 μm)
2. Fiber packing geometry (3.5 factor from hexagonal packing)
3. Wavelength (shorter λ = shorter coherence length)

### Mesh Coherence

**Formula:** Δx = λ / (10·n_medium)

**Physical basis:** Proper wave simulation requires resolving phase variations:
- Nyquist: at least 2 samples per wavelength
- Practical: 10 samples for accurate phase (λ/10 elements)
- High curvature regions need finer resolution

---

## Command Reference

### BEM (BCSDF_BEM.py)

```
python BCSDF_BEM.py [OPTIONS]

Options:
  -e, --export-dir PATH    Directory with sim_config.json and distributions
  -c, --config PATH        Path to sim_config.json
  --dist DIST [DIST ...]   Distributions: single, multi, plies, yarn, all
  -s, --single-only        Shorthand for --dist single
  -f, --full               Shorthand for --dist all
```

### Virtual Goniometer

```
virtual_goniometer.exe [OPTIONS]

Options:
  --config PATH            Path to goniometer_config.json
  --optix-include PATH     OptiX SDK include directory
  --cuda-include PATH      CUDA include directory
```

## License

[Add license information]

## References

### Electromagnetic Scattering Theory
1. Born & Wolf, "Principles of Optics", 7th ed. (Fresnel/Fraunhofer diffraction)
2. Goodman, "Introduction to Fourier Optics", 4th ed. (Diffraction theory)
3. Bohren & Huffman, "Absorption and Scattering of Light by Small Particles" (Mie theory)
4. Van de Hulst, "Light Scattering by Small Particles" (Mie scattering)
5. Balanis, "Antenna Theory", 4th ed. (Near/Far field regions)

### Coherence and Polarization
6. Mandel & Wolf, "Optical Coherence and Quantum Optics"
7. Mishchenko et al., "Scattering, Absorption, and Emission of Light by Small Particles"

### Textile Rendering in Computer Graphics
8. Jakob et al., "A Radiative Transfer Framework for Rendering Materials with Anisotropic Structure"
9. Zhao et al., "Fitting Procedural Yarn Models for Realistic Cloth Rendering"
10. Khungurn et al., "Matching Real Fabrics with Micro-Appearance Models"
11. Schröder et al., "Recent Advances in Physical-Based Appearance Modeling of Cloth"
