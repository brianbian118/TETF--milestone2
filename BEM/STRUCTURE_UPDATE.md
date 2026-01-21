# BEM Output Structure Standardization

## Overview
Updated BEM output structure to use a clean, organized `bem_out/` directory with standardized filenames. Removed legacy code that referenced old naming conventions with bundle/label suffixes.

## New Structure

```
bem_out/
├── near_field_bcsdf.h5                    # Near-field exact solution (r < λ)
├── rayleigh_bcsdf.h5                      # Rayleigh/T-matrix approximation
├── fresnel_bcsdf.h5                       # Fresnel region with phase
├── far_field_bcsdf.h5                     # Far-field intensity only (Fraunhofer)
├── structure_factor.h5                    # S(q) momentum space
├── modal_coefficients.h5                  # T-matrix modal coefficients
├── interference_single_fiber.npz          # Self-interference texture (generic)
├── interference_multi_fiber.npz           # Spatial interference texture (generic)
├── fiber_bsdf.npz                         # Render LUT for Mitsuba (generic)
│
├── bcsdf_fraunhofer_legacy.h5             # Backward compat copy of far_field
├── bcsdf_render_lut.npz                   # Backward compat copy of fiber_bsdf
│
└── plots/
    ├── scat/                              # Scattering/BCSDF debug plots
    ├── interference_tex/                  # RGB interference texture images
    ├── near_field/                        # Near-field visualization
    └── fresnel/                           # Fresnel region visualization
```

## Key Changes

### Config Updates (config.py)
- Added `FILENAME_RAYLEIGH_BCSDF` for Rayleigh region data
- Clarified three scattering regions: NEAR_FIELD, RAYLEIGH, FRESNEL, FAR_FIELD
- Renamed `FILENAME_BCSDF_FRAUNHOFER_LEGACY` and `FILENAME_RENDER_LUT` for backward compatibility
- Removed old naming with label suffixes

### BEM Saves (BCSDF_BEM.py)
1. **`save_far_field_bcsdf()`**
   - Uses `FILENAME_FAR_FIELD_BCSDF` (generic name in bem_out/)
   - Creates legacy copy as `FILENAME_BCSDF_FRAUNHOFER_LEGACY` for backward compatibility

2. **`save_multiscale_appearance_data()`**
   - `structure_factor` → saved as `FILENAME_STRUCTURE_FACTOR` (was `structure_factor_<label>.npz`)
   - `single_fiber_interference` → saved as `FILENAME_SINGLE_INTERFERENCE` (was `single_fiber_interference_<label>.npz`)
   - `multi_fiber_interference` → saved as `FILENAME_MULTI_INTERFERENCE` (was `interference_texture_<label>.npz`)
   - Uses HDF5 for structure_factor if available, falls back to NPZ
   - Removed all `_<label>` suffixes from filenames

### Render Updates (render.py)
1. **`_find_interference_texture()`** - Simplified search logic
   - Checks explicit config path first
   - Standard location: `bem_out/interference_multi_fiber.npz` (next to LUT)
   - Bundle-specific search uses clean `SessionConfig.BEM_OUT_DIR` paths
   - No more complex fallback logic with multiple naming conventions

2. **`_find_single_fiber_interference()`** - Simplified search logic
   - Standard location: `bem_out/interference_single_fiber.npz` (next to LUT)
   - Checks sim_io and legacy paths using SessionConfig constants
   - All fallback logic removed in favor of clean paths

3. **`discover_available_bundles()`** - Removed legacy naming
   - Uses `SessionConfig.FILENAME_SINGLE_INTERFERENCE` and `FILENAME_MULTI_INTERFERENCE`
   - Removed hardcoded filenames like `single_fiber_interference_single.npz` and `interference_texture_<name>.npz`

4. **`render_all_yarn_distributions()`** - Removed legacy fallback logic
   - All paths use `SessionConfig.BEM_OUT_DIR` and standard filenames
   - Removed checks for legacy paths without bem_out
   - Single and multi bundle handling both use same structure

## Backward Compatibility

1. **Legacy Files Supported**
   - BEM saves compatibility copies of render LUT
   - Far-field BCSDF saved as both new name and legacy name
   - Render code searches em_out first, but can still load from legacy locations if needed

2. **Path Resolution**
   - Render searches use `SessionConfig.DATA_ROOT` for sim_io structure
   - Falls back to legacy `BEM/data` path if sim_io not available
   - All paths centralized in `SessionConfig` for easy maintenance

## Benefits

1. **Clarity**: No confusion about which files exist or their purpose
2. **Consistency**: Same filename structure across all bundles (single, multi, plies, yarn)
3. **Maintainability**: Single source of truth for filenames in SessionConfig
4. **Scalability**: Easy to add new output types without filename conflicts
5. **Organization**: Clear separation of outputs (main files, legacy compat, plots)

## Migration Path

For existing projects:
- BEM automatically saves legacy copies for backward compatibility
- Render code searches new locations first, then legacy
- Over time, old naming conventions can be phased out
- No changes required to existing workflows

## Usage

All file discovery is automatic through `SessionConfig`:
```python
from config import SessionConfig

# Single interference texture location
single_tex = os.path.join(bem_out_dir, SessionConfig.FILENAME_SINGLE_INTERFERENCE)

# Multi interference texture location  
multi_tex = os.path.join(bem_out_dir, SessionConfig.FILENAME_MULTI_INTERFERENCE)

# Render LUT location
lut = os.path.join(bem_out_dir, SessionConfig.FILENAME_RENDER_LUT)
```
