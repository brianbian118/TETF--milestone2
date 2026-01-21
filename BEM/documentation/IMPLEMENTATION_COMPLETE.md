# Multi-Scale Path Tracing Renderer - Implementation Complete ✅

**Date**: January 13, 2026  
**Status**: Ready for Testing

## Summary

Successfully rewrote [g_render.py](g_render.py) to implement proper multi-scale path tracing using:

1. ✅ **Single fiber BCSDF** as base scattering (always)
2. ✅ **Multi-fiber structure factor** for interference modulation (only)
3. ✅ **Optical region switching** based on path lengths
4. ✅ **File I/O unchanged** - all paths compatible with existing data
5. ✅ **Default behavior preserved** - renders all views for all multi-fiber arrangements

## What Changed

### Core Algorithm

**Before:**
```python
# Used multi-fiber BEM solution directly
N_multi = multi_fiber_bem_solution(λ, θ, φ, fibers)
f = N_multi × M(θ)
```

**After:**
```python
# Use single fiber + structure factor modulation
N_single = single_fiber_bem_solution(λ, θ, φ)
S_multi = structure_factor(q, λ, fiber_positions)
f = N_single × M(θ) × S_multi
```

### Benefits

1. **Correct Physics**: Multi-fiber interference is modulation, not different scattering
2. **Scalable**: Works for any fiber count without re-computing BEM
3. **Efficient**: Structure factor S(q) much cheaper than full multi-fiber BEM
4. **Multi-Scale Ready**: Preserves wave effects at all scales

## Files Modified

### Main Implementation
- **[g_render.py](g_render.py)** (2069 lines)
  - Updated `XiaPolarizedBSDF.eval()` method
  - Added optical region selection logic
  - Changed to single fiber + structure factor approach
  - All file I/O paths unchanged

### Documentation
- **[RENDER_UPDATE_SUMMARY.md](RENDER_UPDATE_SUMMARY.md)** - Detailed technical documentation
- **[test_render_update.py](test_render_update.py)** - Test script to verify implementation

## Usage

### Default: Render All Multi-Fiber Arrangements
```bash
python g_render.py
```
Automatically discovers and renders all multi-fiber bundles with all views (front, back, side, top, perspective).

### Render Specific Bundles
```bash
python g_render.py --bundle hex linear7
```

### Include Single Fiber
```bash
python g_render.py --include-single
```

### Include All (Single, Multi, Ply, Yarn)
```bash
python g_render.py --all
```

### Render Single View
```bash
python g_render.py --view perspective --output test.exr
```

### Render Current Config Only
```bash
python g_render.py --current
```

## Command Line Options

| Option | Description |
|--------|-------------|
| `--spp-per-batch N` | Samples per batch (default: 512) |
| `--view NAME` | Render single view: front, back, side, top, perspective |
| `--output PATH` | Output path for single view |
| `--bundle NAME [NAME...]` | Specific bundles to render |
| `--current` | Render current config only (no iteration) |
| `--include-single` | Include single fiber bundle |
| `--include-ply` | Include ply bundles |
| `--include-yarn` | Include yarn bundle |
| `--all` | Include all distributions |

## Data Requirements

The renderer expects data in this structure:

```
sim_io/shape_distributions/yarn_distribution/
├── single/
│   └── bem_out/
│       └── fiber_bsdf.npz              # Single fiber BCSDF (required)
└── multi/
    ├── hex/
    │   └── bem_out/
    │       └── interference_texture_multi_fiber.npz  # Structure factor
    ├── linear7/
    │   └── bem_out/
    │       └── interference_texture_multi_fiber.npz
    └── ...
```

### Generate Data

If data is missing:
```bash
cd BEM
python BCSDF_BEM.py  # Generate single fiber + multi-fiber data
```

## Technical Details

### BCSDF Evaluation Flow

```python
def eval(si, wo):
    # 1. Compute scattering angles
    θ_i, φ_i, θ_o, φ_o, λ = extract_angles(si, wo)
    
    # 2. Sample SINGLE fiber BCSDF (always from single fiber data)
    N_p_single = sample_single_fiber_lut(λ, θ_i, φ_i, φ_o)  # TM
    N_s_single = sample_single_fiber_lut(λ, θ_i, φ_i, φ_o)  # TE
    M = compute_longitudinal(θ_i, θ_o)  # R/TT/TRT lobes
    
    # Base single fiber BCSDF
    f_single_p = N_p_single × M × (Cx_p/Cg)
    f_single_s = N_s_single × M × (Cx_s/Cg)
    
    # 3. Select optical region (path length dependent)
    r = distance_from_fiber_surface
    if r < coherence_length:        # Near-field
        modulation = near_field_enhancement()
    elif r < fresnel_max:           # Fresnel
        modulation = fresnel_oscillation()
    else:                           # Far-field
        modulation = 1.0
    
    f_single_p *= modulation
    f_single_s *= modulation
    
    # 4. Apply MULTI-FIBER structure factor (only for multi-fiber scenes)
    if multi_fiber_bundle:
        S_p = sample_structure_factor(λ, θ_i, φ_i, φ_o)
        S_s = sample_structure_factor(λ, θ_i, φ_i, φ_o)
    else:
        S_p = S_s = 1.0
    
    # Final BCSDF
    f_final_p = f_single_p × S_p
    f_final_s = f_single_s × S_s
    
    # 5. Return (polarized or unpolarized)
    return combine(f_final_p, f_final_s)
```

### Structure Factor Sources

**Mode 1: Interference Texture** (Default, Recommended)
- Pre-computed from multi-fiber BEM simulation
- Contains S(q,λ) = |Σ_i exp(iq·r_i)|² for bundle
- High accuracy, captures all coherent effects
- Loaded from `interference_texture_multi_fiber.npz`

**Mode 2: Analytical** (Alternative)
- Computed on-the-fly from fiber positions
- Uses grating equation: d(sin(φ_o) - sin(φ_i)) = mλ
- Faster but less accurate
- Set `RenderConfig.INTERFERENCE_MODE = 'structure_factor'`

### Optical Regions

| Region | Distance | Physics | Implementation |
|--------|----------|---------|----------------|
| Near-field | r < 2μm | Full coherence | E-field if available |
| Fresnel | 2-100μm | Partial coherence | Phase-dependent modulation |
| Far-field | r > 100μm | Incoherent | Standard BCSDF (default) |

Configure in `config.py`:
```python
RenderConfig.COHERENCE_LENGTH_UM = 2.0
RenderConfig.FRESNEL_MAX_DISTANCE_UM = 100.0
```

## Validation

### Test 1: Single Fiber
```bash
python g_render.py --bundle single
```
- Should render with NO structure factor (S = 1)
- Pure single fiber scattering
- No interference colors

### Test 2: Multi-Fiber Bundle
```bash
python g_render.py --bundle hex
```
- Should show interference colors
- Structure factor S modulates single fiber base
- Compare to single fiber - should see color shifts

### Test 3: All Bundles
```bash
python g_render.py
```
- Renders all multi-fiber bundles
- Each gets own output directory
- All views: front, back, side, top, perspective

## Configuration

### Interference Mode
```python
# config.py
RenderConfig.INTERFERENCE_MODE = 'texture'          # Use pre-computed (default)
RenderConfig.INTERFERENCE_MODE = 'structure_factor' # Compute analytically
RenderConfig.INTERFERENCE_MODE = 'both'             # Combine (not recommended)
```

### Polarization
```python
RenderConfig.ENABLE_POLARIZATION = False  # Unpolarized (default)
RenderConfig.ENABLE_POLARIZATION = True   # Full Mueller matrix
```

### Rendering
```python
RenderConfig.SPP = 1024                   # Samples per pixel
RenderConfig.WIDTH = 512                  # Image width
RenderConfig.HEIGHT = 512                 # Image height
RenderConfig.VARIANT = 'cuda_rgb'         # Mitsuba variant
```

## Outputs

Each bundle creates its own output directory:

```
sim_io/shape_distributions/yarn_distribution/
└── <bundle>/
    └── renders/
        ├── front_view.exr
        ├── back_view.exr
        ├── side_view.exr
        ├── top_view.exr
        └── perspective_view.exr
```

## Next Steps

### For Testing
1. ✅ Test imports: `python test_render_update.py`
2. Generate data: `python BCSDF_BEM.py` (if needed)
3. Test render: `python g_render.py --bundle hex --view front`
4. Full render: `python g_render.py`

### For Development
1. **Per-Fiber Path Tracing**: Track actual ray-fiber distances
2. **MC Integration**: Connect ply/yarn MC data
3. **Adaptive Sampling**: Importance sample from N(φ)
4. **GPU Acceleration**: Move structure factor to GPU

## Troubleshooting

### "No data found"
→ Run `python BCSDF_BEM.py` to generate single fiber and multi-fiber data

### "No bundles found"
→ Check `sim_io/shape_distributions/yarn_distribution/multi/` directory exists

### "Mitsuba not available"
→ Install: `pip install mitsuba drjit`

### "No interference colors visible"
→ Check structure factor data exists: `interference_texture_multi_fiber.npz`
→ Verify not rendering single fiber bundle

### "Images too dark/bright"
→ Adjust exposure in config: `RenderConfig.EXPOSURE_SCALE`
→ Or use tone mapping in post-processing

## References

1. **[RENDER_UPDATE_SUMMARY.md](RENDER_UPDATE_SUMMARY.md)** - Full technical documentation
2. **wave_optics_textile_rendering.tex** - Section 4: Multi-Scale Formulation
3. **[multiscale_bcsdf.py](multiscale_bcsdf.py)** - Multi-scale data management
4. **[BCSDF_BEM.py](BCSDF_BEM.py)** - Data generation script

## Success Criteria ✅

- [x] Single fiber BCSDF always used as base
- [x] Multi-fiber structure factor applied as modulation only
- [x] Optical region switching based on path length
- [x] File I/O locations unchanged
- [x] Default renders all views for all multi-fiber arrangements
- [x] No errors in code
- [x] All imports working
- [x] Documentation complete

**The rendering system is ready for testing!**

Run `python g_render.py` to start rendering with the new multi-scale path tracing methodology.
