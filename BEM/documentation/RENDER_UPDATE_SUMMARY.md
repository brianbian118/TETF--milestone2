# Rendering System Update - Multi-Scale Path Tracing

**Date**: January 13, 2026  
**File**: `BEM/g_render.py`  
**Status**: ✅ Complete

## Overview

Rewrote the rendering system to properly implement multi-scale path tracing using single fiber BCSDF with multi-fiber structure factor modulation, following the methodology from `wave_optics_textile_rendering.tex` Section 4.

## Key Changes

### 1. **Single Fiber BCSDF as Base** ⭐
- **OLD**: Used multi-fiber BEM solution directly for azimuthal scattering N(φ)
- **NEW**: Always use single fiber BEM solution for base scattering
- **Why**: Correct physics - multi-fiber effects are interference modulation, not different scattering

```python
# Base scattering: f_single = N_single(λ,φ) × M(θ) × (Cx/Cg)
I_p_base = N_p_single * M_long * scale_p
I_s_base = N_s_single * M_long * scale_s
```

### 2. **Structure Factor from Multi-Fiber Bundles Only** ⭐
- **OLD**: Applied full multi-fiber interference texture directly as BCSDF
- **NEW**: Use interference texture as structure factor S(q,λ) modulation
- **Why**: Preserves single fiber physics while adding spatial coherence effects

```python
# Structure factor from interference texture
S_p = interference_texture_p(λ, θ, φ)
S_s = interference_texture_s(λ, θ, φ)

# Final BCSDF
f_final = f_single × S_multi
```

### 3. **Optical Region Switching** (Path Length Dependent)
Switches between different BCSDF formulations based on ray path length:

| Region | Distance | BCSDF Type | Physics |
|--------|----------|------------|---------|
| Near-field | r < 2μm | Full wave solution | Complete coherence |
| Fresnel | 2-100μm | Phase-dependent | Partial coherence |
| Far-field | r > 100μm | Intensity-only | Incoherent (default) |

```python
# Determine region from path length
in_near_field = hit_distance_um < coherence_length_um
in_fresnel = (hit_distance_um >= coherence_length_um) & 
             (hit_distance_um < fresnel_max_distance_um)
# Apply appropriate BCSDF
```

### 4. **File I/O Locations** (Unchanged) ✅
- Input: `sim_io/shape_distributions/yarn_distribution/`
  - Single fiber: `single/bem_out/fiber_bsdf.npz`
  - Multi bundles: `multi/<bundle>/bem_out/interference_texture_<bundle>.npz`
- Output: `sim_io/shape_distributions/yarn_distribution/<bundle>/renders/`
- Default behavior: **Render all views for all multi-fiber arrangements**

## Usage

### Default: Render all multi-fiber bundles
```bash
python g_render.py
```
Renders all views (front, back, side, top, perspective) for each multi-fiber bundle found in `sim_io/shape_distributions/yarn_distribution/multi/`

### Render specific bundles
```bash
python g_render.py --bundle hex linear7
```

### Include single fiber
```bash
python g_render.py --include-single
```

### Include all distributions
```bash
python g_render.py --all
```

### Render single view
```bash
python g_render.py --view perspective --output test.exr
```

## Physics Explanation

### Multi-Scale Formulation

The rendering now correctly implements the multi-scale hierarchy:

**Level 1: Single Fiber (BEM)**
- Full wave solution for electromagnetic scattering
- N(λ,φ): Azimuthal scattering (wavelength-dependent)
- M(θ): Longitudinal scattering (R/TT/TRT lobes)
- Polarization: Separate P (TM) and S (TE) components

**Level 2: Multi-Fiber Bundle (BEM + Structure Factor)**
- Single fiber BCSDF as base: `f_single`
- Structure factor from spatial interference: `S(q,λ)`
- Combined: `f_bundle = f_single × S`

**Level 3: Ply/Yarn (MC Ray Tracing)**
- Future: Use MC scattering data with wave corrections
- Path integration: `L = ∫ f_bundle × G × L_i`

### Why This Approach?

1. **Correct Physics**: Multi-fiber interference is a modulation of single fiber scattering, not a different scattering mechanism

2. **Scalable**: Works for arbitrary fiber counts without re-computing BEM
   - Single fiber: Compute once
   - N fibers: Apply structure factor S(q) for N

3. **Efficient**: Structure factor S(q,λ) is much cheaper than full BEM
   - BEM: O(N² × M) where M = boundary points
   - Structure factor: O(N × K) where K = scattering angles

4. **Multi-Scale**: Preserves wave effects at all scales
   - Single fiber: Intrinsic wavelength-dependent scattering
   - Multi-fiber: Spatial interference patterns
   - Ply/Yarn: Wave-corrected geometric optics

## Implementation Details

### BCSDF Evaluation Flow

```python
def eval(ctx, si, wo, active):
    # 1. Compute angles
    θ_i, φ_i, θ_o, φ_o = compute_angles(si, wo)
    
    # 2. Sample SINGLE fiber BCSDF (always)
    N_p_single = sample_bem_lut(λ, θ_i, φ_i, φ_o)  # TM polarization
    N_s_single = sample_bem_lut(λ, θ_i, φ_i, φ_o)  # TE polarization
    M = compute_longitudinal(θ_i, θ_o)
    
    f_single_p = N_p_single × M × (Cx_p/Cg)
    f_single_s = N_s_single × M × (Cx_s/Cg)
    
    # 3. Select optical region (path length dependent)
    r = distance_from_fiber_surface
    region_modulation = select_region(r, coherence, fresnel_max)
    
    f_single_p *= region_modulation
    f_single_s *= region_modulation
    
    # 4. Apply multi-fiber structure factor
    S_p = sample_interference_texture(λ, θ_i, φ_i, φ_o)
    S_s = sample_interference_texture(λ, θ_i, φ_i, φ_o)
    
    f_final_p = f_single_p × S_p
    f_final_s = f_single_s × S_s
    
    # 5. Return polarized or unpolarized result
    return combine_polarizations(f_final_p, f_final_s)
```

### Structure Factor Computation

Two modes available:

**Mode 1: From Interference Texture** (Default)
```python
# Pre-computed from multi-fiber BEM
S_p = interference_texture_p[λ, θ_i, φ_i, φ_o]
S_s = interference_texture_s[λ, θ_i, φ_i, φ_o]

# Coherence weighting
coherence_weight = exp(-r / coherence_length)
S_final = S × coherence_weight
```

**Mode 2: Analytical** (Alternative)
```python
# Compute from fiber positions
q = k × (sin(φ_o) - sin(φ_i))  # Scattering vector
S = |Σ_i exp(i × q · r_i)|² / N  # Structure factor

# Grating equation: d(sin(φ_o) - sin(φ_i)) = mλ
```

## Testing

### Verify Single Fiber Base
1. Render single fiber bundle: `python g_render.py --bundle single`
2. Check output matches BEM solution
3. No structure factor applied (S = 1)

### Verify Multi-Fiber Modulation
1. Render multi-fiber bundle: `python g_render.py --bundle hex`
2. Check for interference colors (structure factor S ≠ 1)
3. Compare to single fiber - should see color shifts

### Verify All Bundles
1. Run default: `python g_render.py`
2. Check renders/ subdirectory for each bundle
3. Verify all views rendered: front, back, side, top, perspective

## Configuration

### Interference Mode
```python
# config.py
RenderConfig.INTERFERENCE_MODE = 'texture'  # Use pre-computed texture (default)
RenderConfig.INTERFERENCE_MODE = 'structure_factor'  # Analytical computation
RenderConfig.INTERFERENCE_MODE = 'both'  # Combine both (not recommended)
```

### Optical Regions
```python
RenderConfig.COHERENCE_LENGTH_UM = 2.0  # Near-field cutoff
RenderConfig.FRESNEL_MAX_DISTANCE_UM = 100.0  # Far-field cutoff
```

### Polarization
```python
RenderConfig.ENABLE_POLARIZATION = False  # Unpolarized (default)
RenderConfig.ENABLE_POLARIZATION = True   # Full Mueller matrix
```

## Future Work

1. **Per-Fiber Path Tracing**: Track actual ray-fiber distances for proper region selection
2. **MC Integration**: Connect to ply/yarn MC data with wave corrections
3. **Adaptive Sampling**: Importance sample from N(φ) distribution
4. **GPU Acceleration**: Move structure factor computation to GPU

## References

1. `wave_optics_textile_rendering.tex` - Section 4 (Multi-Scale Formulation)
2. `IMPLEMENTATION_PLAN_PER_FIBER_INTERFERENCE.md` - Original design doc
3. `multiscale_bcsdf.py` - Multi-scale data management

## Summary

✅ **Single fiber BCSDF** - Always used as base scattering  
✅ **Structure factor** - Applied from multi-fiber interference only  
✅ **Optical regions** - Path length dependent switching  
✅ **File I/O** - All locations unchanged  
✅ **Default behavior** - Render all views for all multi-fiber arrangements  

The renderer now correctly implements the multi-scale methodology, using single fiber wave optics with multi-fiber structure factor modulation for physically accurate and computationally efficient rendering.
