# Virtual Goniometer - OptiX/CUDA Ray Tracing Project

A GPU-accelerated goniometer simulation using NVIDIA OptiX for ray tracing and NVRTC for runtime CUDA compilation. Simulates light scattering from solid dielectric fiber bundles with physically-based optics.

## Quick Start (Session Workflow)

The recommended workflow matches the BEM tool structure, using `simulate_session.py` to process an entire yarn distribution session (single, multi, plies, yarn) with state tracking.

### Build (first time or after code changes)

```powershell
cd "C:\Users\Joel\Dropbox\Code\Wave Based Multi Scale Materials\MC"

# Configure CMake (first time only)
& "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" -S . -B build `
    -DCMAKE_TOOLCHAIN_FILE="C:/vcpkg/scripts/buildsystems/vcpkg.cmake" `
    -DOptiX_ROOT="C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.1.0" `
    -DCUDA_PATH="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1"

# Build
& "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" --build build --config Release
```

### Run Simulations

```powershell
# Navigate to MC folder
cd "C:\Users\Joel\Dropbox\Code\Wave Based Multi Scale Materials\MC"

# Run yarn_distribution session (single, multi, plies, yarn)
conda run -n scat_env python scripts\simulate_session.py "..\Simulation Inputs\shape_distributions\yarn_distribution"
```

This script will:
1. Create `results/yarn_distribution/`
2. Simulate `single`, `multi`, `ply0`, `ply1`... and `yarn`
3. Generate plots for each
4. Track progress in `results/yarn_distribution/simulation_manifest.json` (skips completed tasks)

### Force Overwrite

Use `--force` to overwrite existing results:
```powershell
conda run -n scat_env python scripts\simulate_session.py "..\Simulation Inputs\shape_distributions\yarn_distribution" --force
```

### Clean Rebuild

To clean and rebuild from scratch:
```powershell
cd "C:\Users\Joel\Dropbox\Code\Wave Based Multi Scale Materials\MC"
Remove-Item -Recurse -Force build

# Reconfigure
& "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" -S . -B build `
    -DCMAKE_TOOLCHAIN_FILE="C:/vcpkg/scripts/buildsystems/vcpkg.cmake" `
    -DOptiX_ROOT="C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.1.0" `
    -DCUDA_PATH="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1"

# Build
& "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" --build build --config Release
```

## Quick Start (Manual / Single Config)

To run a specific config manually:

## Features

- **Solid Fiber Optics**: Full path-traced simulation through solid dielectric fibers
- **Physical Accuracy**: Snell's law refraction, Fresnel dielectric equations, Beer's law absorption
- **Multi-Bounce Tracing**: Configurable maximum bounces for internal reflections
- **Haar Wavelet Shapes**: Fiber cross-sections decoded from wavelet coefficients (circular, trilobal, etc.)
- **Single & Multi-Fiber**: Compare isolated fiber vs bundle scattering
- **Configurable Detector**: Adjustable acceptance angle for detector cone
- **Automatic Naming**: Output files named from distribution metadata (layout, shape, fiber count)
- **GPU Accelerated**: Batch processing with configurable SPP and batch size

---

## Prerequisites

### Required Software

| Software | Version | Installation Path |
|----------|---------|-------------------|
| CUDA Toolkit | 13.1 | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1` |
| OptiX SDK | 9.1.0 | `C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0` |
| Visual Studio Build Tools | 2022 (17.x) | Requires "Desktop development with C++" workload |
| vcpkg | latest | `C:\vcpkg` |

### Installing Prerequisites

#### 1. CUDA Toolkit
- Download from: https://developer.nvidia.com/cuda-downloads
- Install with default options
- Verify: `nvcc --version`

#### 2. OptiX SDK
- Download from: https://developer.nvidia.com/designworks/optix/download
- Requires NVIDIA Developer account
- Install to default location

#### 3. Visual Studio Build Tools 2022
- Download from: https://visualstudio.microsoft.com/downloads/ → "Tools for Visual Studio" → "Build Tools"
- **Critical**: Select "Desktop development with C++" workload
- This installs MSVC compiler, Windows SDK, and CMake

#### 4. vcpkg (Package Manager)
```powershell
cd C:\
git clone https://github.com/microsoft/vcpkg.git
cd vcpkg
.\bootstrap-vcpkg.bat
```

---

## Project Structure

```
virtual_goniometer/
├── CMakeLists.txt              # Build configuration
├── vcpkg.json                  # vcpkg manifest (dependencies)
├── configs/
│   └── goniometer_config.json  # Runtime configuration
├── shape_distributions/        # Input fiber data (distribution JSON files)
│   ├── distribution.json       # Generic fiber distribution
│   ├── hexagonal_circular_7fiber_r1/
│   │   ├── distribution_single.json
│   │   └── distribution_multi.json
│   ├── hexagonal_circular_19fiber_r1/
│   ├── hex_trilobal_7fiber_r1/
│   └── hex_trilobal_19fiber_r1/
├── results/                    # Output directory (auto-organized)
│   └── {layout}_{shape}_{n}fiber_r{radius}/
│       ├── {name}_single.csv
│       ├── {name}_multi.csv
│       ├── {name}_mesh.obj
│       └── plots/
├── scripts/
│   ├── batch_simulate.py       # Batch simulation runner
│   └── plot_scattering.py      # Generates scattering plots from CSV
└── src/
    └── virtual_goniometer_gpu_nvrtc.cu  # Main CUDA/OptiX source
```

---

## Build Instructions

### First Time Setup

#### 1. Install vcpkg dependencies
```powershell
cd virtual_goniometer
C:\vcpkg\vcpkg install --triplet x64-windows
```
This reads `vcpkg.json` and installs dependencies (nlohmann-json) to `build/vcpkg_installed/`.

#### 2. Configure CMake
```powershell
# Find your cmake.exe location (usually in VS installation)
$cmake = "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"

# Configure with vcpkg toolchain
& $cmake -S . -B build `
    -DCMAKE_TOOLCHAIN_FILE="C:/vcpkg/scripts/buildsystems/vcpkg.cmake" `
    -DOptiX_ROOT="C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.1.0" `
    -DCUDA_PATH="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1"
```

#### 3. Build
```powershell
& $cmake --build build --config Release
```

### Subsequent Builds (After Code Changes)

```powershell
# Just rebuild - no need to reconfigure
& "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" --build build --config Release
```

---

## VS Code Integration (Build, Run, Debug)

This project includes VS Code configuration files for building, running, and debugging without using the terminal.

### Setup

The `.vscode/` folder contains:
- `tasks.json` - Build and run tasks
- `launch.json` - Debug configurations

These files are pre-configured for the default installation paths. If your paths differ, edit these files accordingly.

### Building

**Keyboard Shortcut:** `Ctrl+Shift+B` (runs default build task)

Or use the Command Palette (`Ctrl+Shift+P`):
1. Type "Tasks: Run Task"
2. Select from:
   - **CMake: Build Release** - Build optimized executable (default)
   - **CMake: Build Debug** - Build with debug symbols
   - **CMake: Configure** - Reconfigure CMake (first time or after CMakeLists.txt changes)
   - **CMake: Clean** - Clean build artifacts

### Running

Use the Command Palette (`Ctrl+Shift+P`):
1. Type "Tasks: Run Task"
2. Select:
   - **Run Simulation** - Run with release build (builds first if needed)
   - **Build and Run** - Explicit build then run sequence

### Debugging

**Keyboard Shortcut:** `F5` (start debugging)

Or use the Run and Debug panel (`Ctrl+Shift+D`):
1. Select configuration from dropdown:
   - **Debug Simulation** - Debug with default config
   - **Run Simulation (Release)** - Run release build (limited debugging)
   - **Debug with Custom Config** - Prompts for config file path
2. Click green play button or press `F5`

#### Debug Features
- Set breakpoints by clicking left margin
- Step through code: `F10` (over), `F11` (into), `Shift+F11` (out)
- Watch variables in Debug panel
- View call stack
- Inspect CUDA/OptiX errors in Debug Console

### Plotting Results

Use the Command Palette → "Tasks: Run Task":
- **Plot Results (Single)** - Plot single fiber results (prompts for CSV path)
- **Plot Results (Multi)** - Plot multi fiber results (prompts for CSV path)

### Customizing Paths

If your installation paths differ, edit `.vscode/tasks.json` and `.vscode/launch.json`:

| Setting | Default Path |
|---------|--------------|
| CMake | `C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe` |
| CUDA | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1` |
| OptiX | `C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0` |
| vcpkg | `C:\vcpkg` |

### Recommended Extensions

Install these VS Code extensions for the best experience:
- **C/C++** (ms-vscode.cpptools) - IntelliSense, debugging
- **CMake Tools** (ms-vscode.cmake-tools) - CMake integration
- **NVIDIA Nsight Visual Studio Code Edition** (nvidia.nsight-vscode-edition) - CUDA debugging

---

## Running the Application

### Important: CUDA DLLs Path
CUDA 13.x puts DLLs in `bin\x64` not `bin`. You must add this to PATH:

```powershell
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64;$env:PATH"
```

### Run Command
```powershell
.\build\Release\virtual_goniometer.exe `
    --config configs\goniometer_config.json `
    --optix-include "C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0\include" `
    --cuda-include "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\include"
```

### One-liner (Build + Run)
```powershell
& "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" --build build --config Release; if ($?) { $env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64;$env:PATH"; .\build\Release\virtual_goniometer.exe --config configs\goniometer_config.json --optix-include "C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0\include" --cuda-include "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\include" }
```

---

## Configuration Reference

### goniometer_config.json

```json
{
  "output": {
    "base_name": "hexagonal",         // Base name prefix for outputs
    "output_dir": "results",          // Root output directory
    "auto_subdir": true,              // Create subdirectory from distribution metadata
    "save_plots": true,               // Enable plot generation after simulation
    "plot_script": "scripts/plot_scattering.py"
  },
  "paths": {
    "distribution_single_json": "shape_distributions\\hexagonal_circular_7fiber_r1\\distribution_single.json",
    "distribution_multi_json": "shape_distributions\\hexagonal_circular_7fiber_r1\\distribution_multi.json",
    "curves_txt": "",                 // Alternative: curves file instead of distribution
    "sim_multi": true                 // Run both single and multi-fiber simulations
  },
  "geometry": {
    "fiber_length_um": 100.0,         // Fiber length in micrometers
    "decode_resolution": 128,         // Cross-section angular resolution (Haar wavelet)
    "mesh_slices_z": 8,               // Slices along fiber length
    "use_caps": true                  // Cap fiber ends
  },
  "materials": {
    "ext_ior": 1.0,                   // External medium IOR (air = 1.0)
    "ior_source": "cauchy",           // "cauchy" or "constant"
    "cauchy_A": 1.53,                 // Cauchy equation A coefficient
    "cauchy_B": 0.01,                 // Cauchy equation B coefficient
    "extinction_k": 0.003,            // Absorption coefficient (Beer's law)
    "constant_n": 1.54                // Used when ior_source = "constant"
  },
  "scan": {
    "wavelengths_nm": [400, 700],     // Wavelengths to simulate
    "theta_i_deg": { "start": 0, "end": 1, "step": 45 },  // Incident polar angles (range format)
    "phi_i_deg": { "start": 0, "end": 1, "step": 45 },    // Incident azimuthal angles
    "alpha_deg": [0],                 // Fiber rotation angles (array format)
    "theta_o_deg": { "start": -90, "end": 90, "step": 2 },   // Output polar angles
    "phi_o_deg": { "start": 0, "end": 360, "step": 2 }       // Output azimuthal angles
  },
  "integrator": {
    "spp": 2048,                      // Samples per pixel (rays per thread/config)
    "batch_size": 512,                // GPU batch size for ray tracing
    "seed": 1337,                     // Random seed
    "max_bounces": 4                  // Maximum internal bounces per ray
  },
  "detector": {
    "mode": "farfield",               // Detection mode
    "radius_um": 5.0,                 // Detector radius (should be ~2-5x domain radius)
    "acceptance_angle_deg": 4.0       // Detector cone half-angle (should be ~step_size/2)
  }
}
```

### Angle Parameter Formats

Angle arrays (theta_i_deg, phi_i_deg, theta_o_deg, phi_o_deg, alpha_deg) support two formats:

**Array format** (explicit values):
```json
"alpha_deg": [0, 15, 30, 45]
```

**Range format** (start/end/step):
```json
"theta_o_deg": { "start": -90, "end": 90, "step": 2 }
```

### Detector Acceptance Angle

The `acceptance_angle_deg` controls the detector cone size. For accurate measurements:
- Set to approximately `step_size / 2` to avoid overlap between adjacent bins
- Example: With 2° step size, use 1.0° acceptance angle
- Slight overlap can smooth results but may double-count rays

### Output Directory Structure

When `auto_subdir: true`, outputs are automatically organized using distribution metadata:
```
results/
└── {layout}_{shape}_{n}fiber_r{radius}/   # From distribution metadata
    ├── {base_name}_single.csv             # Single fiber scattering data
    ├── {base_name}_multi.csv              # Multi fiber scattering data (if sim_multi=true)
    ├── {base_name}_mesh.obj               # Debug mesh for visualization
    └── plots/
        └── incident_theta0_phi0/
            ├── longitudinal_pdf.png       # θₒ vs intensity
            ├── azimuthal_pdf.png          # φₒ vs intensity  
            ├── polar_scattering.png       # Polar plot
            └── heatmap_2d.png             # 2D θₒ×φₒ heatmap
```

The naming convention extracts `layout_mode`, `fiber_shape`, `n_fibers`, and `domain_radius` from the distribution JSON metadata.

### distribution.json (Fiber Data)

Distribution files specify fiber geometry using Haar wavelet coefficients:

```json
{
  "shape": "circular",            // Shape name (circular, trilobal, etc.)
  "radius": 4.0,                  // Domain radius (μm)
  "n_coeffs": 8,                  // Number of wavelet coefficients
  "metadata": {
    "fiber_radius_um": 1.0,       // Base fiber radius
    "layout_mode": "hexagonal",   // Layout pattern (hexagonal, random, etc.)
    "n_fibers": 7                 // Number of fibers in bundle
  },
  "fibers": [
    {
      "x": 0.0, "y": 0.0,         // Fiber center position
      "scale": 1.0,               // Scale factor
      "rotation": 0.0,            // Rotation angle (radians)
      "wavelets": [8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0]  // Haar wavelet coefficients
    }
  ]
}
```

**Single vs Multi distributions:**
- `distribution_single.json` - Contains only the center fiber (for baseline)
- `distribution_multi.json` - Contains all fibers in the bundle

---

## Coordinate System & Physics

### Coordinate System
- **Z-axis**: Along fiber length (fiber extends in +Z direction)
- **XY-plane**: Fiber cross-section plane
- **θ (theta)**: Polar angle from Z-axis (0° = along fiber, 90° = perpendicular)
- **φ (phi)**: Azimuthal angle in XY-plane (0° = +X direction)

### Ray Tracing Physics
1. **Snell's Law**: Refraction angles at fiber surface
2. **Fresnel Equations**: Reflection/transmission coefficients (dielectric)
3. **Beer's Law**: Absorption during propagation through fiber material
4. **Multi-bounce**: Internal reflections up to `max_bounces` limit

### Detector Model
- Far-field detector captures rays exiting the simulation volume
- `acceptance_angle_deg` defines the detector cone half-angle
- Rays within acceptance cone of each (θₒ, φₒ) bin are counted
- Tip: Set acceptance ≈ step_size/2 for minimal overlap

---

## Troubleshooting

### Error: DLL not found (exit code -1073741515)
**Cause**: CUDA runtime DLLs not in PATH  
**Fix**: Add CUDA bin\x64 to PATH before running:
```powershell
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64;$env:PATH"
```

### Error: cmake not recognized
**Cause**: CMake not in PATH  
**Fix**: Use full path to cmake.exe from VS installation:
```powershell
& "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
```
Or find your cmake:
```powershell
Get-ChildItem -Path "C:\Program Files" -Filter cmake.exe -Recurse -ErrorAction SilentlyContinue | Select-Object FullName
```

### Error: optix.lib not found
**Cause**: OptiX 9.x is header-only (no .lib file)  
**Fix**: Remove `optix` from `target_link_libraries` in CMakeLists.txt

### Error: float3/uint3 redefinition
**Cause**: Custom struct definitions conflicting with CUDA built-in types  
**Fix**: Remove custom definitions, use `make_float3()`, `make_uint3()` from CUDA

### Error: optixModuleCreateFromPTX not found
**Cause**: API renamed in OptiX 8+  
**Fix**: Use `optixModuleCreate()` instead

### Error: NVRTC compilation failed
**Cause**: Device code has same issues as host code  
**Fix**: Ensure embedded CUDA device code also uses built-in types, not custom structs

### Output CSV is all zeros
**Possible causes**:
1. Rays not hitting geometry (check hit rate in stats output)
2. Wrong ray direction convention
3. Geometry too small relative to sampling area

**Fix**: Check `debug_mesh.obj` in a 3D viewer, adjust `detector.radius_um` to match geometry scale

---

## OptiX 9.x Compatibility Notes

OptiX 9.x has breaking changes from 7.x:

| OptiX 7.x | OptiX 9.x |
|-----------|-----------|
| `optixModuleCreateFromPTX()` | `optixModuleCreate()` |
| `optix.lib` required | Header-only (no lib) |
| `debugLevel` in pipeline options | Removed |

### Required include for stubs:
```cpp
#include <optix_function_table_definition.h>  // Required for optixInit()
```

---

## vcpkg Notes

### Manifest Mode (Recommended)
- `vcpkg.json` in project root specifies dependencies
- Dependencies installed per-project in `build/vcpkg_installed/`
- Use `-DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake`

### Check installed packages
```powershell
C:\vcpkg\vcpkg list
```

### This project's dependencies (vcpkg.json)
```json
{
  "dependencies": ["nlohmann-json"]
}
```

---

## Output Files

### {name}_single.csv / {name}_multi.csv
Bidirectional Scattering Distribution Function data:
- `wavelength_nm` - Light wavelength
- `theta_i_deg`, `phi_i_deg` - Incident direction
- `theta_o_deg`, `phi_o_deg` - Observation direction  
- `intensity` - Measured scattering intensity (hit count)

### {name}_mesh.obj
Standard OBJ mesh file of the fiber geometry. Open in:
- Blender
- MeshLab
- Windows 3D Viewer
- Any 3D modeling software

---

## Scripts

### plot_scattering.py
Generates scattering distribution plots from simulation CSV output.

```powershell
conda run -n scat_env python scripts\plot_scattering.py results\{subdir}\{name}_single.csv
```

Produces:
- `longitudinal_pdf.png` - θₒ vs intensity (polar angle distribution)
- `azimuthal_pdf.png` - φₒ vs intensity (azimuthal distribution)
- `polar_scattering.png` - Polar coordinates visualization
- `heatmap_2d.png` - 2D intensity map

### batch_simulate.py
Runs multiple simulation configurations in sequence (optional batch processing script).

---

## VS Code Integration (Optional)

### Recommended Extensions
- **CMake Tools** (`ms-vscode.cmake-tools`) - Build/run from status bar
- **C/C++** (`ms-vscode.cpptools`) - IntelliSense, debugging
- **NVIDIA Nsight** - CUDA debugging (advanced)

### CMake Tools Setup
1. Install extension
2. `Ctrl+Shift+P` → "CMake: Select a Kit" → Choose MSVC + CUDA
3. `Ctrl+Shift+P` → "CMake: Configure"
4. Use status bar buttons or `F7` to build

---

## Quick Reference

### Daily Workflow Commands

Copy and paste these commands directly into PowerShell:

#### 1. Build (after code changes)
```powershell
& "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" --build build --config Release
```

#### 2. Run Simulation
```powershell
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64;$env:PATH"; .\build\Release\virtual_goniometer.exe --config configs\goniometer_config.json --optix-include "C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0\include" --cuda-include "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\include"
```

#### 3. Generate Plots (using scat_env conda environment)
```powershell
# Single fiber results
conda run -n scat_env python scripts\plot_scattering.py "results\hexagonal_circular_7fiber_r1\hexagonal_single.csv"

# Multi fiber results  
conda run -n scat_env python scripts\plot_scattering.py "results\hexagonal_circular_7fiber_r1\hexagonal_multi.csv"
```

#### 4. Build + Run (all-in-one)
```powershell
& "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" --build build --config Release; if ($?) { $env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64;$env:PATH"; .\build\Release\virtual_goniometer.exe --config configs\goniometer_config.json --optix-include "C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0\include" --cuda-include "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\include" }
```

---

### Clean Rebuild (when CMake config changes)

Use this when you modify CMakeLists.txt or need a fresh build:

```powershell
# Close VS Code first if build folder is locked
Remove-Item -Recurse -Force build -ErrorAction SilentlyContinue
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1"
& "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" -S . -B build -G "Visual Studio 17 2022" -T cuda="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1" -DCMAKE_TOOLCHAIN_FILE="C:/vcpkg/scripts/buildsystems/vcpkg.cmake" -DOptiX_ROOT="C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.1.0"
& "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" --build build --config Release
```

---

### Generic Command Templates

For adapting to other systems/projects:

#### Build
```powershell
& "<path-to-cmake>" --build <build-dir> --config Release
```

#### Run
```powershell
$env:PATH = "<cuda-bin-path>;$env:PATH"
.\<build-dir>\Release\<exe-name>.exe --config <config-file> --optix-include "<optix-include>" --cuda-include "<cuda-include>"
```

#### Plot
```powershell
conda run -n <env-name> python <script-path> <csv-path>
```

#### Clean Rebuild
```powershell
Remove-Item -Recurse -Force <build-dir> -ErrorAction SilentlyContinue
$env:CUDA_PATH = "<cuda-path>"
& "<cmake-path>" -S . -B <build-dir> -G "Visual Studio 17 2022" -T cuda="<cuda-path>" -DCMAKE_TOOLCHAIN_FILE="<vcpkg-toolchain>" -DOptiX_ROOT="<optix-path>"
& "<cmake-path>" --build <build-dir> --config Release
```

---

### Path Reference for This Project

| Component | Path |
|-----------|------|
| CMake | `C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe` |
| CUDA Toolkit | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1` |
| CUDA DLLs | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64` |
| OptiX SDK | `C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0` |
| vcpkg Toolchain | `C:/vcpkg/scripts/buildsystems/vcpkg.cmake` |
| Python Environment | `scat_env` (conda) |
| Config File | `configs\goniometer_config.json` |
| Output Directory | `results\{layout}_{shape}_{n}fiber_r{radius}\` |
| Shape Distributions | `shape_distributions\` |

