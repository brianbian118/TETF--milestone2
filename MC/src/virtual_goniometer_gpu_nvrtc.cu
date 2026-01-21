// virtual_goniometer_gpu_nvrtc.cu
//
// GPU-accelerated Virtual Goniometer using OptiX ray tracing
// Simulates fiber scattering via geometric optics (ray tracing) as opposed to
// wave optics (BEM). Faster for large fiber counts, no interference effects.
//
// ================================================================================
// SIMULATION PERMUTATIONS - Single, Ply, Yarn, Multi-Fiber Bundles
// ================================================================================
//
// The Virtual Goniometer supports the same 4 distribution types as BEM,
// configured via the JSON config file:
//
// 1. SINGLE FIBER (paths.distribution_single_json)
//    - One fiber at origin for reference measurement
//    - Always required as baseline
//    - "sim_single": true (default)
//
// 2. MULTI-FIBER BUNDLES (paths.distribution_multi_json or paths.multi_bundles)
//    - Small coherent group within coupling zone
//    - Set "sim_multi": true to enable
//    - Multiple bundles: use "multi_bundles" array:
//      "multi_bundles": [
//        {"name": "bundle_0", "path": "distribution_multi_bundle_0.json"},
//        {"name": "bundle_1", "path": "distribution_multi_bundle_1.json"}
//      ]
//
// 3. PLY DISTRIBUTIONS (paths.ply_distributions)
//    - Individual ply groupings
//    - Set "sim_plies": true and provide ply paths:
//      "ply_distributions": [
//        "distribution_ply0.json",
//        "distribution_ply1.json"
//      ]
//
// 4. FULL YARN (paths.distribution_yarn_json)
//    - Complete yarn cross-section
//    - Set "sim_yarn": true
//    - "distribution_yarn_json": "distribution_yarn.json"
//
// ================================================================================
// CONFIG FILE EXAMPLES
// ================================================================================
//
// Example 1: Single + Multi only (most common)
// {
//   "paths": {
//     "distribution_single_json": "distribution_single.json",
//     "distribution_multi_json": "distribution_multi_bundle_0.json",
//     "sim_multi": true
//   }
// }
//
// Example 2: Multiple multi-fiber bundles
// {
//   "paths": {
//     "distribution_single_json": "distribution_single.json",
//     "sim_multi": true,
//     "multi_bundles": [
//       {"name": "dense", "path": "distribution_multi_bundle_0.json"},
//       {"name": "sparse", "path": "distribution_multi_bundle_1.json"}
//     ]
//   }
// }
//
// Example 3: Full simulation (single, multi, plies, yarn)
// {
//   "paths": {
//     "distribution_single_json": "distribution_single.json",
//     "distribution_multi_json": "distribution_multi_bundle_0.json",
//     "distribution_yarn_json": "distribution_yarn.json",
//     "sim_multi": true,
//     "sim_plies": true,
//     "sim_yarn": true,
//     "ply_distributions": [
//       "distribution_ply0.json",
//       "distribution_ply1.json"
//     ]
//   }
// }
//
// ================================================================================
// BEM vs VIRTUAL GONIOMETER COMPARISON
// ================================================================================
//
// | Feature           | BEM (BCSDF_BEM.py)      | Virtual Goniometer (this) |
// |-------------------|-------------------------|---------------------------|
// | Physics           | Wave optics (Maxwell)   | Geometric optics (rays)   |
// | Interference      | ✓ Full wave effects     | ✗ No interference         |
// | Speed             | Slower (O(n²) BEM)      | Faster (GPU ray tracing)  |
// | Fiber count       | <100 fibers typical     | 1000+ fibers possible     |
// | Best for          | Coherent bundles, silk  | Large yarns, validation   |
// | GPU memory        | High (matrices)         | Lower (geometry only)     |
//
// ================================================================================
// USAGE
// ================================================================================
//
// Build the executable first (see build instructions below), then:
//
// # Navigate to Virtual_Goniometer folder:
// cd Virtual_Goniometer
//
// # Run with the yarn_distribution config (paths already configured):
// ./build/virtual_goniometer --config configs/goniometer_config.json
//
// # Windows:
// .\build\Release\virtual_goniometer.exe --config configs\goniometer_config.json
//
// The goniometer_config.json file should have absolute paths to distribution files:
//   "distribution_single_json": "C:\\...\\yarn_distribution\\distribution_single.json"
//   "distribution_multi_json": "C:\\...\\yarn_distribution\\distribution_multi.json"
//   etc.
//
// ================================================================================
// OUTPUT STRUCTURE
// ================================================================================
//
// results/<output_name>/
// ├── <base_name>_single.csv         # Single fiber scattering
// ├── <base_name>_multi_bundle_0.csv # Multi-fiber bundle results
// ├── <base_name>_ply0.csv           # Per-ply results (if enabled)
// └── <base_name>_yarn.csv           # Full yarn results (if enabled)
//
// ================================================================================
//
// Fixes vs previous draft:
// - No external PTX file needed: uses NVRTC to compile embedded OptiX device code to PTX at runtime.
// - Uses standard nlohmann/json include (<nlohmann/json.hpp>) instead of "json.hpp".
// - Adds missing headers (<array>) and defines M_PI if needed.
// - Removes illegal attempt to write optixGetWorldRayOrigin/Direction in closest-hit.
// - Makes it explicit you must compile this file as CUDA (.cu) with NVCC, and you must point includes
//   to CUDA + OptiX SDK.
//
// Dependencies you must install:
// 1) NVIDIA CUDA Toolkit (provides cuda_runtime.h, nvrtc)
// 2) NVIDIA OptiX 7 SDK (provides optix.h, optix_stubs.h)
// 3) nlohmann/json (header-only). With vcpkg: vcpkg install nlohmann-json
//
// Windows + CMake build example:
//   cmake -S . -B build -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.x/bin/nvcc.exe" \
//         -DOptiX_ROOT="C:/ProgramData/NVIDIA Corporation/OptiX SDK 7.7.0" \
//         -DCMAKE_TOOLCHAIN_FILE="<vcpkg>/scripts/buildsystems/vcpkg.cmake"
//   cmake --build build --config Release
//
// Minimal CMakeLists.txt (place next to this file):
//   cmake_minimum_required(VERSION 3.24)
//   project(virtual_goniometer LANGUAGES CXX CUDA)
//   set(CMAKE_CUDA_STANDARD 17)
//   find_package(nlohmann_json CONFIG REQUIRED)
//   # OptiX include + lib
//   set(OptiX_INCLUDE_DIR "${OptiX_ROOT}/include")
//   set(OptiX_LIB_DIR "${OptiX_ROOT}/lib64")
//   add_executable(virtual_goniometer virtual_goniometer_gpu_nvrtc.cu)
//   target_include_directories(virtual_goniometer PRIVATE ${OptiX_INCLUDE_DIR})
//   target_link_directories(virtual_goniometer PRIVATE ${OptiX_LIB_DIR})
//   target_link_libraries(virtual_goniometer PRIVATE optix nlohmann_json::nlohmann_json cuda nvrtc)
//   if (WIN32)
//     target_link_libraries(virtual_goniometer PRIVATE cuda_driver)
//   endif()
//
// Run:
//   virtual_goniometer --config goniometer_config.json
//
// Output CSV schema matches bcsdf_generator.py.

#if !defined(__CUDACC__)
#error "Compile this file with NVCC as a .cu (CUDA) translation unit. In Visual Studio: create a CUDA project or enable CUDA build customization."
#endif

#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

#include <nlohmann/json.hpp>

#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <map>

namespace fs = std::filesystem;

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ------------------------------
// Error checking
// ------------------------------
#define CUDA_CHECK(x) do { cudaError_t rc=(x); if(rc!=cudaSuccess){\
    std::ostringstream oss; oss<<"CUDA error: "<<cudaGetErrorString(rc)<<" at "<<__FILE__<<":"<<__LINE__;\
    throw std::runtime_error(oss.str()); }} while(0)

#define CU_CHECK(x) do { CUresult rc=(x); if(rc!=CUDA_SUCCESS){\
    const char* s=nullptr; cuGetErrorString(rc,&s);\
    std::ostringstream oss; oss<<"CUDA driver error: "<<(s?s:"?")<<" at "<<__FILE__<<":"<<__LINE__;\
    throw std::runtime_error(oss.str()); }} while(0)

#define OPTIX_CHECK(x) do { OptixResult rc=(x); if(rc!=OPTIX_SUCCESS){\
    std::ostringstream oss; oss<<"OptiX error: "<<int(rc)<<" at "<<__FILE__<<":"<<__LINE__;\
    throw std::runtime_error(oss.str()); }} while(0)

#define NVRTC_CHECK(x) do { nvrtcResult rc=(x); if(rc!=NVRTC_SUCCESS){\
    std::ostringstream oss; oss<<"NVRTC error: "<<nvrtcGetErrorString(rc)<<" at "<<__FILE__<<":"<<__LINE__;\
    throw std::runtime_error(oss.str()); }} while(0)

// ------------------------------
// Math helpers (use CUDA built-in float3/uint3)
// ------------------------------
static inline float3 operator+(const float3&a,const float3&b){ return make_float3(a.x+b.x,a.y+b.y,a.z+b.z); }
static inline float3 operator-(const float3&a,const float3&b){ return make_float3(a.x-b.x,a.y-b.y,a.z-b.z); }
static inline float3 operator*(const float3&a,float s){ return make_float3(a.x*s,a.y*s,a.z*s); }
static inline float dot(const float3&a,const float3&b){ return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline float3 cross(const float3&a,const float3&b){
    return make_float3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}
static inline float length(const float3&a){ return std::sqrt(dot(a,a)); }
static inline float3 normalize(const float3&a){ float l=length(a); return (l>0)? a*(1.0f/l):a; }
static inline float deg2rad(float d){ return d * float(M_PI/180.0); }

// ------------------------------
// Config structures
// ------------------------------
struct OutputConfig {
    std::string base_name = "bcsdf";      // Base name for outputs (suffixed with _single/_multi)
    std::string output_dir = "results";   // Output directory
    bool auto_subdir = true;              // Create subdirectory with name
    bool save_plots = true;               // Generate plots after simulation
    std::string plot_script = "scripts/plot_scattering.py";
};

struct PathsConfig {
    std::string distribution_single_json; // Required: single fiber distribution
    std::string distribution_multi_json;  // Optional: multi fiber distribution
    std::string distribution_yarn_json;   // Optional: full yarn distribution
    std::vector<std::string> ply_distributions; // Optional: ply distributions
    
    // Support for multiple named bundles in multi mode (like BEM)
    struct MultiBundle {
        std::string name;
        std::string path;
    };
    std::vector<MultiBundle> multi_bundles;
    
    std::string curves_txt;               // Optional: curve paths for extrusion
    bool sim_multi = false;               // Whether to also simulate multi fiber
    bool sim_plies = false;               // Whether to simulate plies
    bool sim_yarn = false;                // Whether to simulate full yarn
};

struct GeometryConfig {
    float fiber_length_um = 100.0f;
    int decode_resolution = 128;
    int mesh_slices_z = 8;
    bool use_caps = true;
};

struct MaterialConfig {
    float ext_ior = 1.0f;
    std::string ior_source = "cauchy"; // "cauchy" | "constant"
    float cauchy_A = 1.53f;
    float cauchy_B = 0.01f;
    float extinction_k = 1e-4f;
    float constant_n = 1.54f;
    
    // Surface roughness (Marschner 2003, Aliaga 2017)
    struct Roughness {
        bool enabled = false;
        std::string type = "beckmann"; // "beckmann" | "ggx"
        float longitudinal = 0.15f;    // βₗ: along fiber axis
        float azimuthal = 0.25f;       // βₐ: around circumference  
        float eccentricity = 0.85f;    // 0=circular, 1=flat ellipse
        float scale_shift = 0.0f;      // scale tilt angle (degrees)
    } roughness;
};

struct PhiRange { float start=0, end=360, step=5; };

struct ScanConfig {
    std::vector<float> wavelengths_nm;
    std::vector<float> theta_i_deg;
    std::vector<float> phi_i_deg;
    std::vector<float> alpha_deg;
    std::vector<float> theta_o_deg;
    PhiRange phi_o;
};

struct IntegratorConfig {
    int spp = 256;
    int batch_size = 32;
    uint32_t seed = 1337;
    int max_bounces = 8;  // Maximum internal bounces for solid fibers
};

// Detector configuration:
// 
// The detector "acceptance cone" determines which scattered rays are counted for a given
// (theta_o, phi_o) bin. A ray is counted if its direction falls within a cone of half-angle
// "acceptance_deg" centered on the detector direction.
//
// Three modes are available:
//
// 1. "uniform" mode (DEFAULT - simple, works well for uniform step sizes):
//    acceptance_deg = step_size (uses the configured phi_o step size)
//    Best for uniform theta_o and phi_o step sizes. Simple and reliable.
//
// 2. "factor" mode (for non-uniform/adaptive sampling):
//    acceptance_deg = max(theta_o_step, phi_o_step) * acceptance_step_fraction
//    Use when theta_o has variable step sizes (e.g., finer near zero).
//
// 3. "fixed" mode (explicit control):
//    acceptance_deg = acceptance_angle_deg (constant for all bins)
//    Use when you want explicit control over acceptance angle.
//
struct DetectorConfig {
    std::string mode = "farfield";
    float radius_um = 5.0f;  // Should be larger than geometry (domain radius)
    
    // acceptance_mode: "uniform" (default), "factor", or "fixed"
    // If not specified in config, defaults to "uniform"
    std::string acceptance_mode = "uniform";
    
    // For acceptance_mode = "factor":
    // Acceptance half-angle = local_step_size * acceptance_step_fraction
    float acceptance_step_fraction = 2.0f;
    
    // For acceptance_mode = "fixed":
    // Acceptance half-angle is this constant value (degrees)
    float acceptance_angle_deg = 2.0f;
};

// Symmetry configuration for reducing simulation angles
// These match the BEM symmetry conventions:
// - sym_z: Reflection across XY plane (z->-z). Theta reciprocity: only need theta >= 0
// - sym_x: Reflection across YZ plane (x->-x). Phi symmetry: phi -> 180-phi  
// - sym_y: Reflection across XZ plane (y->-y). Phi symmetry: phi -> -phi (360-phi)
struct SymmetryConfig {
    // Single fiber symmetries (typically all true for circular fiber)
    bool single_sym_x = true;
    bool single_sym_y = true;
    bool single_sym_z = true;
    
    // Multi-fiber bundle symmetries (depends on arrangement)
    bool multi_sym_x = false;
    bool multi_sym_y = false;
    bool multi_sym_z = true;
};

struct AppConfig {
    OutputConfig output;
    PathsConfig paths;
    GeometryConfig geom;
    MaterialConfig mat;
    ScanConfig scan;
    IntegratorConfig integ;
    DetectorConfig detector;
    SymmetryConfig symmetry;
};

// ------------------------------
// Input geometry formats
// ------------------------------
struct CompactFiber {
    float x=0, y=0;
    float scale=1;
    float rotation=0;
    std::vector<float> wavelets;
};

struct Distribution {
    std::string shape;              // fiber cross-section shape (circular, trilobal, etc.)
    std::string layout_mode;        // bundle layout (hexagonal, random, etc.)
    std::string distribution_type;  // single_fiber, multi_fiber, ply, yarn
    float domain_radius_um=0;       // extent of fiber packing area (coupling zone)
    float fiber_radius_um=1.0f;     // individual fiber radius
    int n_coeffs=8;                 // wavelet coefficients per fiber
    int n_fibers=0;                 // number of fibers
    std::vector<CompactFiber> fibers;
};

struct TriangleMesh {
    std::vector<float3> vtx;
    std::vector<uint3> idx;
};

// ------------------------------
// Wavelet decode - Haar wavelet inverse transform
// ------------------------------

// Inverse Haar wavelet transform for a single level
// Takes approximation coefficients (cA) and detail coefficients (cD) to reconstruct signal
static void ihaar_single_level(const std::vector<float>& cA, const std::vector<float>& cD, std::vector<float>& out) {
    size_t n = cA.size();
    out.resize(n * 2);
    float sqrt2_inv = 1.0f / std::sqrt(2.0f);
    for (size_t i = 0; i < n; ++i) {
        float a = cA[i] * sqrt2_inv;
        float d = cD[i] * sqrt2_inv;
        out[2 * i]     = a + d;  // even sample
        out[2 * i + 1] = a - d;  // odd sample
    }
}

// Full inverse Haar wavelet transform
// Wavelets format: [cA0, cD0_0, cD1_0, cD1_1, cD2_0, cD2_1, cD2_2, cD2_3, ...]
// Or simpler packed format: [c0, c1, c2, ..., cN-1] where first is approx, rest are details at increasing resolution
static std::vector<float> decode_haar_wavelets(const std::vector<float>& coeffs, int target_resolution) {
    if (coeffs.empty()) return std::vector<float>(target_resolution, 1.0f);
    
    int n_coeffs = (int)coeffs.size();
    
    // Determine number of levels from coefficient count
    // For Haar: n_coeffs = 2^levels for complete decomposition
    // Or we have truncated coefficients
    
    // For our format: coeffs are stored as [approx_level0, detail_level0, detail_level1_0, detail_level1_1, ...]
    // Simplified: treat as packed Haar coefficients
    
    // Start with the approximation coefficient (first one)
    std::vector<float> signal(1, coeffs[0]);
    
    // Apply inverse transform level by level
    int coeff_idx = 1;
    while (coeff_idx < n_coeffs && (int)signal.size() < target_resolution) {
        int current_len = (int)signal.size();
        int details_at_level = current_len;  // number of detail coefficients at this level
        
        // Get detail coefficients for this level
        std::vector<float> cD(current_len, 0.0f);
        for (int i = 0; i < current_len && coeff_idx < n_coeffs; ++i, ++coeff_idx) {
            cD[i] = coeffs[coeff_idx];
        }
        
        // Inverse Haar transform
        std::vector<float> expanded;
        ihaar_single_level(signal, cD, expanded);
        signal = std::move(expanded);
    }
    
    // Linear interpolation to target resolution if needed
    if ((int)signal.size() < target_resolution) {
        std::vector<float> out(target_resolution);
        for (int i = 0; i < target_resolution; ++i) {
            float t = float(i) * float(signal.size() - 1) / float(target_resolution - 1);
            int i0 = (int)std::floor(t);
            int i1 = std::min(i0 + 1, (int)signal.size() - 1);
            float w = t - float(i0);
            out[i] = (1 - w) * signal[i0] + w * signal[i1];
        }
        return out;
    } else if ((int)signal.size() > target_resolution) {
        // Downsample by averaging
        std::vector<float> out(target_resolution);
        float ratio = float(signal.size()) / float(target_resolution);
        for (int i = 0; i < target_resolution; ++i) {
            float t = float(i) * ratio;
            int i0 = (int)std::floor(t);
            int i1 = std::min(i0 + 1, (int)signal.size() - 1);
            float w = t - float(i0);
            out[i] = (1 - w) * signal[i0] + w * signal[i1];
        }
        return out;
    }
    
    return signal;
}

// Alternative: Fourier-like radial perturbation interpretation
// Coefficients represent: [DC, cos(θ), cos(2θ), cos(3θ), ...]
// This is more intuitive for fiber cross-sections
static std::vector<float> decode_fourier_coeffs(const std::vector<float>& coeffs, int target_resolution) {
    std::vector<float> radii(target_resolution);
    
    for (int i = 0; i < target_resolution; ++i) {
        float theta = 2.0f * float(M_PI) * float(i) / float(target_resolution);
        float r = 0.0f;
        
        // DC component (average radius)
        if (!coeffs.empty()) {
            r = coeffs[0];
        }
        
        // Cosine harmonics for shape perturbation
        for (size_t k = 1; k < coeffs.size(); ++k) {
            r += coeffs[k] * std::cos(float(k) * theta);
        }
        
        radii[i] = r;
    }
    
    return radii;
}

// Main decode function - uses Haar wavelet inverse transform
static std::vector<float> decode_wavelet_profile(const CompactFiber& f, int decode_resolution, float base_radius) {
    const auto& wavelets = f.wavelets;
    
    if (wavelets.empty()) {
        // No wavelets = perfect circle
        return std::vector<float>(decode_resolution, base_radius);
    }
    
    // Check if all coefficients are equal (circular profile)
    bool all_equal = true;
    float first_val = wavelets[0];
    for (size_t i = 1; i < wavelets.size(); ++i) {
        if (std::fabs(wavelets[i] - first_val) > 1e-6f) {
            all_equal = false;
            break;
        }
    }
    
    std::vector<float> profile;
    
    if (all_equal) {
        // Circular profile: all coefficients equal means uniform radius
        // The value represents normalized radius (8.0 = 1.0 in reference scale)
        float ref_scale = 8.0f;
        float normalized = first_val / ref_scale;
        profile.assign(decode_resolution, base_radius * normalized);
    } else {
        // Non-uniform: use Haar wavelet inverse transform
        // Decode the wavelets to get the radial profile
        auto haar_profile = decode_haar_wavelets(wavelets, decode_resolution);
        
        // Normalize and scale to actual radius
        // The wavelet values are centered around ~8.0 as reference
        float ref_scale = 8.0f;
        profile.resize(decode_resolution);
        for (int i = 0; i < decode_resolution; ++i) {
            float normalized = haar_profile[i] / ref_scale;
            profile[i] = base_radius * std::max(0.01f, normalized);
        }
    }
    
    return profile;
}

// Build cross-section points in local coordinates (centered at origin)
static std::vector<float3> build_cross_section_local(const CompactFiber& f, int decode_resolution, float base_radius) {
    auto radial = decode_wavelet_profile(f, decode_resolution, base_radius);
    std::vector<float3> pts;
    pts.reserve(decode_resolution);
    for (int i = 0; i < decode_resolution; i++) {
        float theta = float(i) * float(2.0 * M_PI) / float(decode_resolution);
        float r = f.scale * radial[i];
        float ang = theta + f.rotation;
        float x = r * std::cos(ang);
        float y = r * std::sin(ang);
        pts.push_back(make_float3(x, y, 0));
    }
    return pts;
}

// Build cross-section points with fiber position offset (for straight extrusion)
static std::vector<float3> build_cross_section_xy(const CompactFiber& f, int decode_resolution, float base_radius) {
    auto local = build_cross_section_local(f, decode_resolution, base_radius);
    for (auto& p : local) {
        p.x += f.x;
        p.y += f.y;
    }
    return local;
}

static TriangleMesh extrude_fiber_mesh(const CompactFiber& f, int decode_resolution, float fiber_length_um,
                                      int slices_z, bool caps, float base_radius) {
    if (slices_z < 1) slices_z = 1;
    TriangleMesh mesh;

    const float z0 = -0.5f * fiber_length_um;
    const float z1 =  0.5f * fiber_length_um;
    auto ring0 = build_cross_section_xy(f, decode_resolution, base_radius);

    const int rings = slices_z + 1;
    mesh.vtx.reserve(rings * decode_resolution + (caps ? 2 : 0));

    for (int rz=0; rz<rings; ++rz) {
        float a = float(rz) / float(rings-1);
        float z = (1-a)*z0 + a*z1;
        for (int i=0;i<decode_resolution;i++) {
            float3 p = ring0[i];
            p.z = z;
            mesh.vtx.push_back(p);
        }
    }

    auto ringIndex = [&](int rz, int i)->uint32_t {
        return uint32_t(rz*decode_resolution + (i % decode_resolution));
    };

    for (int rz=0; rz<rings-1; ++rz) {
        for (int i=0;i<decode_resolution;i++) {
            uint32_t b0 = ringIndex(rz, i);
            uint32_t b1 = ringIndex(rz, i+1);
            uint32_t t0 = ringIndex(rz+1, i);
            uint32_t t1 = ringIndex(rz+1, i+1);
            mesh.idx.push_back(make_uint3(b0, b1, t1));
            mesh.idx.push_back(make_uint3(b0, t1, t0));
        }
    }

    if (caps) {
        uint32_t c0 = (uint32_t)mesh.vtx.size();
        mesh.vtx.push_back(make_float3(f.x, f.y, z0));
        uint32_t c1 = (uint32_t)mesh.vtx.size();
        mesh.vtx.push_back(make_float3(f.x, f.y, z1));

        int rz_bot = 0;
        int rz_top = rings-1;
        for (int i=0;i<decode_resolution;i++) {
            uint32_t v0 = ringIndex(rz_bot, i);
            uint32_t v1 = ringIndex(rz_bot, i+1);
            mesh.idx.push_back(make_uint3(c0, v1, v0));
            uint32_t u0 = ringIndex(rz_top, i);
            uint32_t u1 = ringIndex(rz_top, i+1);
            mesh.idx.push_back(make_uint3(c1, u0, u1));
        }
    }

    return mesh;
}

// ------------------------------
// Curve structures and loading
// ------------------------------

// A single control point on a curve
struct CurvePoint {
    float3 position;
    float radius;
};

// A fiber curve with multiple control points (supports straight or bent fibers)
struct FiberCurve {
    std::vector<CurvePoint> points;
    
    // Get position along curve by parameter t in [0, 1]
    float3 position_at(float t) const {
        if (points.size() < 2) return points.empty() ? make_float3(0,0,0) : points[0].position;
        
        // Linear interpolation between control points
        float segment_t = t * float(points.size() - 1);
        int seg = std::min((int)std::floor(segment_t), (int)points.size() - 2);
        float local_t = segment_t - float(seg);
        
        const float3& p0 = points[seg].position;
        const float3& p1 = points[seg + 1].position;
        return p0 * (1.0f - local_t) + p1 * local_t;
    }
    
    // Get radius along curve by parameter t in [0, 1]
    float radius_at(float t) const {
        if (points.size() < 2) return points.empty() ? 1.0f : points[0].radius;
        
        float segment_t = t * float(points.size() - 1);
        int seg = std::min((int)std::floor(segment_t), (int)points.size() - 2);
        float local_t = segment_t - float(seg);
        
        return points[seg].radius * (1.0f - local_t) + points[seg + 1].radius * local_t;
    }
    
    // Get tangent direction along curve
    float3 tangent_at(float t) const {
        if (points.size() < 2) return make_float3(0, 0, 1);
        
        float segment_t = t * float(points.size() - 1);
        int seg = std::min((int)std::floor(segment_t), (int)points.size() - 2);
        
        float3 dir = points[seg + 1].position - points[seg].position;
        return normalize(dir);
    }
    
    // Get curve length
    float total_length() const {
        float len = 0.0f;
        for (size_t i = 1; i < points.size(); ++i) {
            len += length(points[i].position - points[i-1].position);
        }
        return len;
    }
};

// Load curves from text file
// Format: x y z radius (one line per control point, blank line separates fibers)
// Supports 2+ control points per fiber
static std::vector<FiberCurve> load_curves_txt(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Failed to open curves file: " + path);

    std::vector<FiberCurve> fibers;
    FiberCurve current;

    std::string line;
    while (std::getline(in, line)) {
        // Trim whitespace
        auto isspace_ = [](unsigned char c){ return std::isspace(c); };
        line.erase(line.begin(), std::find_if(line.begin(), line.end(), [&](unsigned char c){return !isspace_(c);}));
        line.erase(std::find_if(line.rbegin(), line.rend(), [&](unsigned char c){return !isspace_(c);}).base(), line.end());

        if (line.empty()) {
            // Blank line = end of fiber
            if (current.points.size() >= 2) {
                fibers.push_back(std::move(current));
            }
            current = FiberCurve();
            continue;
        }

        // Parse control point: x y z radius
        std::istringstream iss(line);
        CurvePoint cp;
        float x, y, z, r;
        if (!(iss >> x >> y >> z >> r))
            throw std::runtime_error("Bad curves line (expected: x y z radius): " + line);
        
        cp.position = make_float3(x, y, z);
        cp.radius = r;
        current.points.push_back(cp);
    }

    // Handle last fiber if file doesn't end with blank line
    if (current.points.size() >= 2) {
        fibers.push_back(std::move(current));
    }

    return fibers;
}

// ------------------------------
// Curve-based mesh extrusion
// ------------------------------

// Build rotation frame along curve using parallel transport
struct Frame {
    float3 tangent;
    float3 normal;
    float3 binormal;
};

static Frame initial_frame(const float3& tangent) {
    Frame f;
    f.tangent = tangent;
    
    // Choose initial normal perpendicular to tangent
    float3 up = (std::fabs(tangent.y) < 0.99f) ? make_float3(0, 1, 0) : make_float3(1, 0, 0);
    f.binormal = normalize(cross(tangent, up));
    f.normal = cross(f.binormal, tangent);
    return f;
}

// Parallel transport frame from one tangent to another
static Frame transport_frame(const Frame& prev, const float3& new_tangent) {
    Frame f;
    f.tangent = new_tangent;
    
    // Rodrigues rotation to align prev tangent to new tangent
    float3 axis = cross(prev.tangent, new_tangent);
    float sin_angle = length(axis);
    float cos_angle = dot(prev.tangent, new_tangent);
    
    if (sin_angle < 1e-6f) {
        // Nearly parallel, just copy
        f.normal = prev.normal;
        f.binormal = prev.binormal;
    } else {
        axis = axis * (1.0f / sin_angle);  // normalize
        
        // Rotate normal and binormal
        auto rotate_vec = [&](const float3& v) -> float3 {
            float3 k_cross_v = cross(axis, v);
            return v * cos_angle + k_cross_v * sin_angle + axis * (dot(axis, v) * (1 - cos_angle));
        };
        
        f.normal = rotate_vec(prev.normal);
        f.binormal = rotate_vec(prev.binormal);
    }
    
    return f;
}

// Extrude cross-section along a curve
static TriangleMesh extrude_along_curve(const FiberCurve& curve, const CompactFiber& cross_section,
                                       int decode_resolution, int slices_along_curve, bool caps, float base_radius) {
    TriangleMesh mesh;
    if (slices_along_curve < 1) slices_along_curve = 1;
    
    // Get local cross-section (centered at origin)
    auto local_ring = build_cross_section_local(cross_section, decode_resolution, base_radius);
    
    const int rings = slices_along_curve + 1;
    mesh.vtx.reserve(rings * decode_resolution + (caps ? 2 : 0));
    
    // Generate frames along the curve
    std::vector<Frame> frames(rings);
    std::vector<float3> positions(rings);
    std::vector<float> radii(rings);
    
    for (int rz = 0; rz < rings; ++rz) {
        float t = float(rz) / float(rings - 1);
        positions[rz] = curve.position_at(t);
        radii[rz] = curve.radius_at(t);
        
        float3 tangent = curve.tangent_at(t);
        if (rz == 0) {
            frames[rz] = initial_frame(tangent);
        } else {
            frames[rz] = transport_frame(frames[rz - 1], tangent);
        }
    }
    
    // Generate vertices
    for (int rz = 0; rz < rings; ++rz) {
        const Frame& frame = frames[rz];
        const float3& pos = positions[rz];
        float radius_scale = radii[rz] / base_radius;  // Scale factor from curve radius
        
        for (int i = 0; i < decode_resolution; ++i) {
            // Transform local cross-section point to world space
            float3 local = local_ring[i] * radius_scale;
            float3 world = pos + frame.normal * local.x + frame.binormal * local.y;
            mesh.vtx.push_back(world);
        }
    }
    
    // Generate triangle indices (same as straight extrusion)
    auto ringIndex = [&](int rz, int i) -> uint32_t {
        return uint32_t(rz * decode_resolution + (i % decode_resolution));
    };
    
    for (int rz = 0; rz < rings - 1; ++rz) {
        for (int i = 0; i < decode_resolution; ++i) {
            uint32_t b0 = ringIndex(rz, i);
            uint32_t b1 = ringIndex(rz, i + 1);
            uint32_t t0 = ringIndex(rz + 1, i);
            uint32_t t1 = ringIndex(rz + 1, i + 1);
            mesh.idx.push_back(make_uint3(b0, b1, t1));
            mesh.idx.push_back(make_uint3(b0, t1, t0));
        }
    }
    
    // Generate caps
    if (caps) {
        float3 p0 = positions[0];
        float3 p1 = positions[rings - 1];
        
        uint32_t c0 = (uint32_t)mesh.vtx.size();
        mesh.vtx.push_back(p0);  // Center of bottom cap
        uint32_t c1 = (uint32_t)mesh.vtx.size();
        mesh.vtx.push_back(p1);  // Center of top cap
        
        for (int i = 0; i < decode_resolution; ++i) {
            // Bottom cap (winding order for outward normal)
            uint32_t v0 = ringIndex(0, i);
            uint32_t v1 = ringIndex(0, i + 1);
            mesh.idx.push_back(make_uint3(c0, v1, v0));
            
            // Top cap
            uint32_t u0 = ringIndex(rings - 1, i);
            uint32_t u1 = ringIndex(rings - 1, i + 1);
            mesh.idx.push_back(make_uint3(c1, u0, u1));
        }
    }
    
    return mesh;
}

static Distribution load_distribution_json(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Failed to open distribution JSON: " + path);

    nlohmann::json j; in >> j;

    Distribution d;
    d.shape = j.value("shape", "unknown");
    d.n_coeffs = j.value("n_coeffs", 8);
    d.n_fibers = j.value("n_fibers", 0);
    
    // Read domain radius - prefer unit-suffixed keys
    if (j.contains("domain_radius_um")) {
        d.domain_radius_um = j["domain_radius_um"].get<float>();
    } else if (j.contains("coupling_zone_um")) {
        d.domain_radius_um = j["coupling_zone_um"].get<float>();
    } else if (j.contains("radius")) {
        d.domain_radius_um = j["radius"].get<float>();  // Legacy
    }
    
    // Read fiber radius from top-level (preferred) or metadata
    if (j.contains("fiber_radius_um")) {
        d.fiber_radius_um = j["fiber_radius_um"].get<float>();
    }
    
    // Read metadata fields
    if (j.contains("metadata")) {
        auto& meta = j["metadata"];
        // Override fiber_radius_um from metadata if not set at top level
        if (d.fiber_radius_um <= 0) {
            if (meta.contains("fiber_radius_um")) {
                d.fiber_radius_um = meta["fiber_radius_um"].get<float>();
            } else if (meta.contains("physical_fiber_radius_um")) {
                d.fiber_radius_um = meta["physical_fiber_radius_um"].get<float>();
            }
        }
        // Layout mode
        if (meta.contains("layout_mode")) {
            d.layout_mode = meta["layout_mode"].get<std::string>();
        } else if (meta.contains("type")) {
            std::string type = meta["type"].get<std::string>();
            size_t underscore = type.find('_');
            d.layout_mode = (underscore != std::string::npos) ? type.substr(0, underscore) : type;
        }
        // Distribution type
        if (meta.contains("distribution_type")) {
            d.distribution_type = meta["distribution_type"].get<std::string>();
        }
    }
    
    // Defaults
    if (d.fiber_radius_um <= 0) d.fiber_radius_um = 1.0f;
    if (d.domain_radius_um <= 0) d.domain_radius_um = d.fiber_radius_um * 3.0f;
    if (d.layout_mode.empty()) d.layout_mode = "unknown";

    const auto& jf = j.at("fibers");
    d.fibers.reserve(jf.size());
    if (d.n_fibers == 0) d.n_fibers = (int)jf.size();

    for (const auto& e : jf) {
        CompactFiber f;
        f.x = e.at("x").get<float>();
        f.y = e.at("y").get<float>();
        f.scale = e.at("scale").get<float>();
        f.rotation = e.at("rotation").get<float>();
        f.wavelets = e.at("wavelets").get<std::vector<float>>();
        d.fibers.push_back(std::move(f));
    }

    return d;
}

// IOR model
struct ComplexF { float re, im; };
static ComplexF ior_cauchy_um(const MaterialConfig& mc, float wavelength_um) {
    float n = mc.cauchy_A + mc.cauchy_B / (wavelength_um * wavelength_um);
    return {n, mc.extinction_k};
}

// Direction conventions for fiber optics:
// Fiber axis is along z. Angles follow standard cylindrical scattering convention:
//   theta = 0°  → direction in xy plane (perpendicular to fiber, "transverse")
//   theta = 90° → direction along +z (parallel to fiber, "longitudinal")
//   theta = -90° → direction along -z
//   phi = azimuthal angle in xy plane, measured from +x toward +y
//
// For normal incidence (theta_i = 0°), scattered light concentrates near theta_o = 0°.
static float3 dir_from_theta_phi_deg(float theta_deg, float phi_deg) {
    float th = deg2rad(theta_deg);
    float ph = deg2rad(phi_deg);
    // cos(theta) is the component in xy plane, sin(theta) is the z component
    float r_xy = std::cos(th);  // radial component in xy plane
    return normalize(make_float3(r_xy*std::cos(ph), r_xy*std::sin(ph), std::sin(th)));
}

static std::vector<float> build_phi_steps(const PhiRange& pr) {
    std::vector<float> out;
    for (float p = pr.start; p < pr.end + 1e-6f; p += pr.step) out.push_back(p);
    // drop duplicate 360 if present
    if (out.size() >= 2 && std::fabs(out.front()) < 1e-6f && std::fabs(out.back() - 360.0f) < 1e-6f)
        out.pop_back();
    return out;
}

// ------------------------------
// Config loader
// ------------------------------

// Helper to create directories (cross-platform)
#ifdef _WIN32
#include <direct.h>
#include <io.h>
static void create_directories(const std::string& path) {
    std::string current;
    for (char c : path) {
        if (c == '/' || c == '\\') {
            if (!current.empty()) {
                _mkdir(current.c_str());
            }
            current += '/';
        } else {
            current += c;
        }
    }
    if (!current.empty()) {
        _mkdir(current.c_str());
    }
}

// Clear all files in a directory (Windows)
static void clear_directory(const std::string& dir_path) {
    std::string search_path = dir_path + "/*";
    _finddata_t file_info;
    intptr_t handle = _findfirst(search_path.c_str(), &file_info);
    if (handle == -1) return;  // Directory doesn't exist or is empty
    
    do {
        std::string name = file_info.name;
        if (name != "." && name != "..") {
            std::string full_path = dir_path + "/" + name;
            if (!(file_info.attrib & _A_SUBDIR)) {
                // It's a file, remove it
                if (std::remove(full_path.c_str()) == 0) {
                    std::cerr << "  Removed old file: " << full_path << "\n";
                }
            }
        }
    } while (_findnext(handle, &file_info) == 0);
    
    _findclose(handle);
}
#else
#include <sys/stat.h>
#include <dirent.h>
static void create_directories(const std::string& path) {
    std::string current;
    for (char c : path) {
        if (c == '/') {
            if (!current.empty()) {
                mkdir(current.c_str(), 0755);
            }
            current += '/';
        } else {
            current += c;
        }
    }
    if (!current.empty()) {
        mkdir(current.c_str(), 0755);
    }
}

// Clear all files in a directory (Unix/Linux/macOS)
static void clear_directory(const std::string& dir_path) {
    DIR* dir = opendir(dir_path.c_str());
    if (!dir) return;  // Directory doesn't exist
    
    struct dirent* entry;
    while ((entry = readdir(dir)) != nullptr) {
        std::string name = entry->d_name;
        if (name != "." && name != "..") {
            std::string full_path = dir_path + "/" + name;
            struct stat st;
            if (stat(full_path.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                // It's a file, remove it
                if (std::remove(full_path.c_str()) == 0) {
                    std::cerr << "  Removed old file: " << full_path << "\n";
                }
            }
        }
    }
    closedir(dir);
}
#endif

// Helper to parse angle array - supports:
// 1. Array of values: [0, 10, 20]
// 2. Single range object: {"start": 0, "end": 90, "step": 10}
// 3. Array of range objects: [{"start": -90, "end": -20, "step": 10}, {"start": -20, "end": 20, "step": 1}]
static std::vector<float> parse_angle_array(const nlohmann::json& j) {
    std::vector<float> result;
    
    auto parse_range = [](const nlohmann::json& obj) -> std::vector<float> {
        std::vector<float> r;
        float start = obj.value("start", 0.0f);
        float end = obj.value("end", 0.0f);
        float step = obj.value("step", 1.0f);
        if (step <= 0) step = 1.0f;
        for (float v = start; v <= end + 1e-6f; v += step) {
            r.push_back(v);
        }
        return r;
    };
    
    if (j.is_array()) {
        // Check if first element is an object (array of ranges) or number (array of values)
        if (!j.empty() && j[0].is_object()) {
            // Array of range objects
            for (const auto& range_obj : j) {
                auto range_vals = parse_range(range_obj);
                result.insert(result.end(), range_vals.begin(), range_vals.end());
            }
            // Remove duplicates at range boundaries (sort and unique)
            std::sort(result.begin(), result.end());
            result.erase(std::unique(result.begin(), result.end(), 
                [](float a, float b) { return std::fabs(a - b) < 1e-6f; }), result.end());
        } else {
            // Array of values
            result = j.get<std::vector<float>>();
        }
    } else if (j.is_object()) {
        // Single range object
        result = parse_range(j);
        // Remove duplicate at 360 if start was 0
        if (result.size() >= 2 && std::fabs(result.front()) < 1e-6f && std::fabs(result.back() - 360.0f) < 1e-6f) {
            result.pop_back();
        }
    } else {
        result.push_back(0.0f);  // Default single value
    }
    return result;
}

// Helper to resolve a path relative to config file directory if not absolute
static std::string resolve_path_relative_to_config(const std::string& config_path, const std::string& rel_path) {
    if (rel_path.empty()) return rel_path;
    
    fs::path p(rel_path);
    if (p.is_absolute()) return rel_path;
    
    // Get config file's directory and resolve relative path
    fs::path config_dir = fs::path(config_path).parent_path();
    fs::path resolved = config_dir / p;
    return resolved.string();
}

static AppConfig load_config_json(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Failed to open config: " + path);
    nlohmann::json j; in >> j;

    AppConfig cfg;
    
    // Load output config
    if (j.contains("output")) {
        cfg.output.base_name = j["output"].value("base_name", cfg.output.base_name);
        cfg.output.output_dir = j["output"].value("output_dir", cfg.output.output_dir);
        cfg.output.auto_subdir = j["output"].value("auto_subdir", cfg.output.auto_subdir);
        cfg.output.save_plots = j["output"].value("save_plots", cfg.output.save_plots);
        cfg.output.plot_script = j["output"].value("plot_script", cfg.output.plot_script);
    }
    
    // Load paths config - resolve relative to config file directory
    std::string single_path = j["paths"].value("distribution_single_json", "");
    std::string multi_path = j["paths"].value("distribution_multi_json", "");
    std::string yarn_path = j["paths"].value("distribution_yarn_json", "");
    std::string curves_path = j["paths"].value("curves_txt", "");
    
    cfg.paths.distribution_single_json = resolve_path_relative_to_config(path, single_path);
    cfg.paths.distribution_multi_json = resolve_path_relative_to_config(path, multi_path);
    cfg.paths.distribution_yarn_json = resolve_path_relative_to_config(path, yarn_path);
    cfg.paths.curves_txt = resolve_path_relative_to_config(path, curves_path);
    
    cfg.paths.sim_multi = j["paths"].value("sim_multi", false);
    cfg.paths.sim_plies = j["paths"].value("sim_plies", false);
    cfg.paths.sim_yarn = j["paths"].value("sim_yarn", false);

    // Parse array of ply distributions
    if (j["paths"].contains("ply_distributions") && j["paths"]["ply_distributions"].is_array()) {
        for (const auto& p : j["paths"]["ply_distributions"]) {
            cfg.paths.ply_distributions.push_back(resolve_path_relative_to_config(path, p.get<std::string>()));
        }
    }

    // Parse multi_bundles if present (supports named bundles like BEM)
    if (j["paths"].contains("multi_bundles") && j["paths"]["multi_bundles"].is_array()) {
        for (const auto& item : j["paths"]["multi_bundles"]) {
            PathsConfig::MultiBundle mb;
            mb.name = item.value("name", "unknown_bundle");
            std::string p = item.value("path", "");
            mb.path = resolve_path_relative_to_config(path, p);
            cfg.paths.multi_bundles.push_back(mb);
        }
    }

    cfg.geom.fiber_length_um = j["geometry"].value("fiber_length_um", cfg.geom.fiber_length_um);
    cfg.geom.decode_resolution = j["geometry"].value("decode_resolution", cfg.geom.decode_resolution);
    cfg.geom.mesh_slices_z = j["geometry"].value("mesh_slices_z", cfg.geom.mesh_slices_z);
    cfg.geom.use_caps = j["geometry"].value("use_caps", cfg.geom.use_caps);

    cfg.mat.ext_ior = j["materials"].value("ext_ior", cfg.mat.ext_ior);
    cfg.mat.ior_source = j["materials"].value("ior_source", cfg.mat.ior_source);
    cfg.mat.cauchy_A = j["materials"].value("cauchy_A", cfg.mat.cauchy_A);
    cfg.mat.cauchy_B = j["materials"].value("cauchy_B", cfg.mat.cauchy_B);
    cfg.mat.extinction_k = j["materials"].value("extinction_k", cfg.mat.extinction_k);
    cfg.mat.constant_n = j["materials"].value("constant_n", cfg.mat.constant_n);
    
    // Parse roughness parameters if present
    if (j["materials"].contains("roughness") && j["materials"]["roughness"].is_object()) {
        auto& r = j["materials"]["roughness"];
        cfg.mat.roughness.enabled = r.value("enabled", cfg.mat.roughness.enabled);
        cfg.mat.roughness.type = r.value("type", cfg.mat.roughness.type);
        cfg.mat.roughness.longitudinal = r.value("longitudinal_roughness", cfg.mat.roughness.longitudinal);
        cfg.mat.roughness.azimuthal = r.value("azimuthal_roughness", cfg.mat.roughness.azimuthal);
        cfg.mat.roughness.eccentricity = r.value("eccentricity", cfg.mat.roughness.eccentricity);
        cfg.mat.roughness.scale_shift = r.value("scale_shift", cfg.mat.roughness.scale_shift);
    }

    cfg.scan.wavelengths_nm = j["scan"].at("wavelengths_nm").get<std::vector<float>>();
    cfg.scan.theta_i_deg = parse_angle_array(j["scan"].at("theta_i_deg"));
    cfg.scan.phi_i_deg = parse_angle_array(j["scan"].at("phi_i_deg"));
    cfg.scan.alpha_deg = parse_angle_array(j["scan"].at("alpha_deg"));
    cfg.scan.theta_o_deg = parse_angle_array(j["scan"].at("theta_o_deg"));
    cfg.scan.phi_o.start = 0; cfg.scan.phi_o.end = 360; cfg.scan.phi_o.step = 5;  // defaults
    if (j["scan"].contains("phi_o_deg") && j["scan"]["phi_o_deg"].is_object()) {
        cfg.scan.phi_o.start = j["scan"]["phi_o_deg"].value("start", cfg.scan.phi_o.start);
        cfg.scan.phi_o.end   = j["scan"]["phi_o_deg"].value("end", cfg.scan.phi_o.end);
        cfg.scan.phi_o.step  = j["scan"]["phi_o_deg"].value("step", cfg.scan.phi_o.step);
    }

    cfg.integ.spp = j["integrator"].value("spp", cfg.integ.spp);
    cfg.integ.batch_size = j["integrator"].value("batch_size", cfg.integ.batch_size);
    cfg.integ.seed = j["integrator"].value("seed", cfg.integ.seed);
    cfg.integ.max_bounces = j["integrator"].value("max_bounces", cfg.integ.max_bounces);

    cfg.detector.mode = j["detector"].value("mode", cfg.detector.mode);
    cfg.detector.radius_um = j["detector"].value("radius_um", cfg.detector.radius_um);
    cfg.detector.acceptance_mode = j["detector"].value("acceptance_mode", cfg.detector.acceptance_mode);
    cfg.detector.acceptance_step_fraction = j["detector"].value("acceptance_step_fraction", cfg.detector.acceptance_step_fraction);
    cfg.detector.acceptance_angle_deg = j["detector"].value("acceptance_angle_deg", cfg.detector.acceptance_angle_deg);

    // Validate acceptance configuration (only for non-default modes)
    if (cfg.detector.acceptance_mode == "factor" && cfg.detector.acceptance_step_fraction <= 0) {
        throw std::runtime_error("detector.acceptance_step_fraction must be > 0 when acceptance_mode='factor'");
    }
    if (cfg.detector.acceptance_mode == "fixed" && cfg.detector.acceptance_angle_deg <= 0) {
        throw std::runtime_error("detector.acceptance_angle_deg must be > 0 when acceptance_mode='fixed'");
    }

    // Parse symmetry configuration (optional - defaults are set in struct)
    if (j.contains("symmetry") && j["symmetry"].is_object()) {
        auto& s = j["symmetry"];
        cfg.symmetry.single_sym_x = s.value("single_sym_x", cfg.symmetry.single_sym_x);
        cfg.symmetry.single_sym_y = s.value("single_sym_y", cfg.symmetry.single_sym_y);
        cfg.symmetry.single_sym_z = s.value("single_sym_z", cfg.symmetry.single_sym_z);
        cfg.symmetry.multi_sym_x = s.value("multi_sym_x", cfg.symmetry.multi_sym_x);
        cfg.symmetry.multi_sym_y = s.value("multi_sym_y", cfg.symmetry.multi_sym_y);
        cfg.symmetry.multi_sym_z = s.value("multi_sym_z", cfg.symmetry.multi_sym_z);
    }

    return cfg;
}

// ------------------------------
// Output CSV
// ------------------------------
static void write_csv_header(std::ofstream& out) {
    out << "wavelength_nm,theta_i_deg,phi_i_deg,alpha_deg,theta_o_deg,phi_o_deg,cx_um,cg_um,w_scat,w_abs,w_ext,intensity\n";
}

static void write_csv_row(std::ofstream& out,
                          float wl, float th_i, float phi_i, float alpha,
                          float th_o, float phi_o,
                          float intensity) {
    out << std::fixed << std::setprecision(6)
        << wl << "," << th_i << "," << phi_i << "," << alpha << ","
        << th_o << "," << phi_o << ","
        << 0.0f << "," << 0.0f << "," << 0.0f << "," << 0.0f << "," << 0.0f << ","
        << intensity << "\n";
}

// ------------------------------
// Symmetry-based angle filtering and mirroring
// ------------------------------

// Determine simulation angles based on symmetry
// Returns a vector of pairs (simulated_angle, [list of output angles to write])
struct AngleMapping {
    float sim_angle;                      // Angle to actually simulate
    std::vector<float> output_angles;     // All output angles this maps to
    std::vector<bool> needs_flip;         // Whether azimuthal output needs flipping
};

// Apply symmetry to reduce phi_i angles:
// - sym_x AND sym_y: only need 0-90° (quadrant symmetry)
// - sym_x OR sym_y: only need 0-180° (half-plane symmetry)
// - neither: need full 0-360°
static std::vector<AngleMapping> build_phi_mappings(
    const std::vector<float>& requested_phis,
    bool sym_x, bool sym_y
) {
    std::vector<AngleMapping> mappings;
    
    // Build map from all requested phis to their canonical form
    std::map<float, std::vector<std::pair<float, bool>>> canonical_to_outputs;
    
    for (float phi : requested_phis) {
        float canonical = phi;
        bool flip = false;
        
        if (sym_x && sym_y) {
            // Quadrant symmetry: map to [0, 90]
            float p = std::fmod(phi, 360.0f);
            if (p < 0) p += 360.0f;
            
            if (p > 270.0f) {
                canonical = 360.0f - p;
                flip = true;
            } else if (p > 180.0f) {
                canonical = p - 180.0f;
                flip = false;  // 180° rotation doesn't flip azimuthal output
            } else if (p > 90.0f) {
                canonical = 180.0f - p;
                flip = true;
            } else {
                canonical = p;
                flip = false;
            }
        } else if (sym_y) {
            // Y-symmetry: phi -> 360-phi, so map to [0, 180]
            float p = std::fmod(phi, 360.0f);
            if (p < 0) p += 360.0f;
            
            if (p > 180.0f) {
                canonical = 360.0f - p;
                flip = true;  // Y-mirror flips azimuthal output
            } else {
                canonical = p;
                flip = false;
            }
        } else if (sym_x) {
            // X-symmetry: phi -> 180-phi, so map to [0, 180] differently
            float p = std::fmod(phi, 360.0f);
            if (p < 0) p += 360.0f;
            
            if (p > 180.0f) {
                canonical = p - 180.0f;
                flip = false;
            } else {
                canonical = p;
                flip = false;
            }
        } else {
            canonical = phi;
            flip = false;
        }
        
        // Round to avoid floating point issues
        canonical = std::round(canonical * 1000.0f) / 1000.0f;
        canonical_to_outputs[canonical].push_back({phi, flip});
    }
    
    // Build final mappings
    for (const auto& [canonical, outputs] : canonical_to_outputs) {
        AngleMapping m;
        m.sim_angle = canonical;
        for (const auto& [out_phi, flip] : outputs) {
            m.output_angles.push_back(out_phi);
            m.needs_flip.push_back(flip);
        }
        mappings.push_back(m);
    }
    
    return mappings;
}

// Apply theta (longitudinal) symmetry:
// - sym_z: theta -> -theta, so only need theta >= 0
static std::vector<AngleMapping> build_theta_mappings(
    const std::vector<float>& requested_thetas,
    bool sym_z
) {
    std::vector<AngleMapping> mappings;
    
    std::map<float, std::vector<float>> canonical_to_outputs;
    
    for (float theta : requested_thetas) {
        float canonical = theta;
        
        if (sym_z && theta < 0) {
            canonical = -theta;
        }
        
        // Round to avoid floating point issues
        canonical = std::round(canonical * 1000.0f) / 1000.0f;
        canonical_to_outputs[canonical].push_back(theta);
    }
    
    for (const auto& [canonical, outputs] : canonical_to_outputs) {
        AngleMapping m;
        m.sim_angle = canonical;
        m.output_angles = outputs;
        m.needs_flip.resize(outputs.size(), false);  // Theta symmetry doesn't flip azimuthal
        mappings.push_back(m);
    }
    
    return mappings;
}

// Mirror azimuthal histogram for Y-symmetry (phi_o -> 360 - phi_o)
static void mirror_histogram_y(
    const std::vector<float>& src_histogram,
    std::vector<float>& dst_histogram,
    int n_theta_bins, int n_phi_bins
) {
    dst_histogram.resize(src_histogram.size());
    for (int ti = 0; ti < n_theta_bins; ++ti) {
        for (int pi = 0; pi < n_phi_bins; ++pi) {
            // Map phi index: pi -> (n_phi_bins - 1 - pi) for 360-phi
            int src_pi = (n_phi_bins - pi) % n_phi_bins;
            dst_histogram[ti * n_phi_bins + pi] = src_histogram[ti * n_phi_bins + src_pi];
        }
    }
}

// ------------------------------
// Debug OBJ export
// ------------------------------
static void export_mesh_to_obj(const std::string& path, const std::vector<float3>& vertices, const std::vector<uint3>& indices) {
    std::ofstream out(path);
    if (!out) {
        std::cerr << "Warning: Could not write debug mesh to " << path << "\n";
        return;
    }
    
    out << "# Virtual Goniometer Debug Mesh\n";
    out << "# Vertices: " << vertices.size() << ", Triangles: " << indices.size() << "\n\n";
    
    // Write vertices
    for (const auto& v : vertices) {
        out << "v " << std::fixed << std::setprecision(6) << v.x << " " << v.y << " " << v.z << "\n";
    }
    
    out << "\n";
    
    // Write faces (OBJ uses 1-based indexing)
    for (const auto& f : indices) {
        out << "f " << (f.x + 1) << " " << (f.y + 1) << " " << (f.z + 1) << "\n";
    }
    
    std::cerr << "Wrote debug mesh: " << path << " (" << vertices.size() << " verts, " << indices.size() << " tris)\n";
}

// ------------------------------
// Embedded OptiX device code (solid fiber with refraction)
// ------------------------------
static const char* kDeviceProgram = R"(
#include <optix.h>
#include <cuda_runtime.h>

// Use CUDA's built-in float3/uint3 from vector_types.h (included via cuda_runtime.h)
static __device__ __forceinline__ float3 operator+(const float3&a,const float3&b){ return make_float3(a.x+b.x,a.y+b.y,a.z+b.z); }
static __device__ __forceinline__ float3 operator-(const float3&a,const float3&b){ return make_float3(a.x-b.x,a.y-b.y,a.z-b.z); }
static __device__ __forceinline__ float3 operator*(const float3&a,float s){ return make_float3(a.x*s,a.y*s,a.z*s); }
static __device__ __forceinline__ float dot(const float3&a,const float3&b){ return a.x*b.x + a.y*b.y + a.z*b.z; }
static __device__ __forceinline__ float3 cross(const float3&a,const float3&b){
    return make_float3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}
static __device__ __forceinline__ float rsqrtf_safe(float x){ return rsqrtf(fmaxf(x, 1e-20f)); }
static __device__ __forceinline__ float3 normalize(const float3&a){ float inv=rsqrtf_safe(dot(a,a)); return a*inv; }
static __device__ __forceinline__ float lengthf(const float3&a){ return sqrtf(dot(a,a)); }

struct LaunchParams {
    OptixTraversableHandle gas;
    const float3* vertices;
    const uint3* indices;

    float ext_ior;      // External IOR (usually air = 1.0)
    float ior_n;        // Fiber IOR (material n)
    float extinction_k; // Absorption coefficient
    
    // Surface roughness parameters
    int roughness_enabled;
    int roughness_type; // 0=beckmann, 1=ggx
    float roughness_longitudinal;
    float roughness_azimuthal;
    float roughness_eccentricity;
    float roughness_scale_shift;

    float3 wi;             // incident direction (toward scene)
    float3 E_pol;          // Initial E-field polarization direction (perpendicular to wi)
    float detector_radius;
    float domain_radius;   // Fiber bundle domain radius for ray sampling

    unsigned int seed;
    int spp;
    int max_bounces;       // Maximum internal bounces

    // Histogram binning parameters
    float theta_o_min;     // Min theta_o in radians
    float theta_o_max;     // Max theta_o in radians
    float phi_o_min;       // Min phi_o in radians (usually 0)
    float phi_o_max;       // Max phi_o in radians (usually 2*pi)
    int n_theta_bins;      // Number of theta_o bins
    int n_phi_bins;        // Number of phi_o bins
    float acceptance_cos;  // Cosine of acceptance half-angle for detector cone
    
    float* out_histogram;  // 2D histogram: [theta_o_idx * n_phi_bins + phi_o_idx]
    int* out_hits;
};

extern "C" { __constant__ LaunchParams optixLaunchParams; }

static __device__ __forceinline__ unsigned int pcg_hash(unsigned int v) {
    v ^= v >> 17; v *= 0xed5ad4bbU;
    v ^= v >> 11; v *= 0xac4c1b51U;
    v ^= v >> 15; v *= 0x31848babU;
    v ^= v >> 14;
    return v;
}
static __device__ __forceinline__ float rnd(unsigned int& state) {
    state = pcg_hash(state);
    return (state & 0x00FFFFFF) / 16777216.0f;
}

static __device__ __forceinline__ void packPointer(void* ptr, unsigned int& i0, unsigned int& i1) {
    unsigned long long uptr = (unsigned long long)ptr;
    i0 = (unsigned int)(uptr >> 32);
    i1 = (unsigned int)(uptr & 0xFFFFFFFFull);
}
static __device__ __forceinline__ void* unpackPointer(unsigned int i0, unsigned int i1) {
    unsigned long long uptr = ((unsigned long long)i0 << 32) | (unsigned long long)i1;
    return (void*)uptr;
}

// Fresnel reflectance for dielectric (unpolarized)
static __device__ __forceinline__ float fresnel_dielectric(float cosi, float n1, float n2) {
    float eta = n1 / n2;
    float sin2t = eta * eta * (1.0f - cosi * cosi);
    
    // Total internal reflection
    if (sin2t > 1.0f) return 1.0f;
    
    float cost = sqrtf(fmaxf(0.0f, 1.0f - sin2t));
    float rs = (n1 * cosi - n2 * cost) / (n1 * cosi + n2 * cost);
    float rp = (n2 * cosi - n1 * cost) / (n2 * cosi + n1 * cost);
    return 0.5f * (rs * rs + rp * rp);
}

// Polarized Fresnel: returns Rs (s-polarized reflectance) and Rp (p-polarized reflectance)
// s-polarization: E perpendicular to plane of incidence (TE)
// p-polarization: E in plane of incidence (TM)
static __device__ __forceinline__ void fresnel_polarized(float cosi, float n1, float n2, float& Rs, float& Rp) {
    float eta = n1 / n2;
    float sin2t = eta * eta * (1.0f - cosi * cosi);
    
    // Total internal reflection
    if (sin2t > 1.0f) {
        Rs = 1.0f;
        Rp = 1.0f;
        return;
    }
    
    float cost = sqrtf(fmaxf(0.0f, 1.0f - sin2t));
    float rs = (n1 * cosi - n2 * cost) / (n1 * cosi + n2 * cost);
    float rp = (n2 * cosi - n1 * cost) / (n2 * cosi + n1 * cost);
    Rs = rs * rs;
    Rp = rp * rp;
}

// Compute s and p components of E-field relative to plane of incidence
// Returns: s_component = dot(E, s_dir), p_component = dot(E, p_in_dir)
// where s_dir is perpendicular to plane of incidence, p_in_dir is in-plane perpendicular to ray
static __device__ __forceinline__ void decompose_polarization(
    const float3& E, const float3& ray_dir, const float3& normal,
    float& s_component, float& p_component, float3& s_dir, float3& p_dir_in) 
{
    // Plane of incidence is defined by ray direction and surface normal
    // s-direction: perpendicular to plane of incidence (parallel to surface, perp to ray)
    s_dir = normalize(cross(ray_dir, normal));
    float s_len = lengthf(cross(ray_dir, normal));
    
    // Handle near-normal incidence (ray nearly parallel to normal)
    if (s_len < 1e-6f) {
        // At normal incidence, s and p are degenerate - use E as-is
        s_component = lengthf(E);
        p_component = 0.0f;
        s_dir = normalize(E);
        p_dir_in = normalize(cross(s_dir, ray_dir));
        return;
    }
    
    // p-direction for incident ray: in plane of incidence, perpendicular to ray
    p_dir_in = normalize(cross(s_dir, ray_dir));
    
    s_component = dot(E, s_dir);
    p_component = dot(E, p_dir_in);
}

// Beckmann microfacet distribution (Marschner 2003)
// D(θ_h) = exp(-tan²(θ_h)/β²) / (πβ²cos⁴(θ_h))
static __device__ __forceinline__ float beckmann_D(float cos_theta_h, float beta) {
    if (cos_theta_h <= 0.0f || beta <= 0.0f) return 0.0f;
    float tan2 = (1.0f - cos_theta_h * cos_theta_h) / fmaxf(cos_theta_h * cos_theta_h, 1e-10f);
    float beta2 = beta * beta;
    float cos4 = cos_theta_h * cos_theta_h * cos_theta_h * cos_theta_h;
    return expf(-tan2 / beta2) / (3.14159265f * beta2 * cos4);
}

// GGX (Trowbridge-Reitz) microfacet distribution (Walter 2007)
// D(θ_h) = α²/(π cos⁴(θ_h) (α² + tan²(θ_h))²)
static __device__ __forceinline__ float ggx_D(float cos_theta_h, float alpha) {
    if (cos_theta_h <= 0.0f || alpha <= 0.0f) return 0.0f;
    float tan2 = (1.0f - cos_theta_h * cos_theta_h) / fmaxf(cos_theta_h * cos_theta_h, 1e-10f);
    float alpha2 = alpha * alpha;
    float denom = alpha2 + tan2;
    float cos4 = cos_theta_h * cos_theta_h * cos_theta_h * cos_theta_h;
    return alpha2 / (3.14159265f * cos4 * denom * denom);
}

// Sample Beckmann distribution for roughness scattering
static __device__ __forceinline__ float3 sample_beckmann_normal(
    float beta_l, float beta_a, const float3& macro_normal, 
    const float3& tangent, unsigned int& rng)
{
    // Sample microfacet normal in local frame
    float xi1 = rnd(rng);
    float xi2 = rnd(rng);
    
    // Beckmann theta: tan²θ = -β²ln(ξ)
    float tan2_theta = -beta_l * beta_l * logf(fmaxf(xi1, 1e-10f));
    float cos_theta = 1.0f / sqrtf(1.0f + tan2_theta);
    float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));
    
    // Uniform azimuthal with anisotropic scaling
    float phi = 2.0f * 3.14159265f * xi2;
    
    // Local microfacet normal (in tangent space)
    float3 h_local = make_float3(
        sin_theta * cosf(phi) * beta_a / beta_l, // Scale by anisotropy
        sin_theta * sinf(phi),
        cos_theta
    );
    h_local = normalize(h_local);
    
    // Transform to world space
    float3 binormal = normalize(cross(macro_normal, tangent));
    return normalize(tangent * h_local.x + binormal * h_local.y + macro_normal * h_local.z);
}

// Snell's law refraction - returns false if TIR
static __device__ __forceinline__ bool refract(const float3& wi, const float3& n, float eta, float3& wt) {
    float cosi = -dot(wi, n);
    float sin2t = eta * eta * (1.0f - cosi * cosi);
    if (sin2t > 1.0f) return false;  // TIR
    float cost = sqrtf(1.0f - sin2t);
    wt = normalize(wi * eta + n * (eta * cosi - cost));
    return true;
}

// Reflect direction
static __device__ __forceinline__ float3 reflect(const float3& wi, const float3& n) {
    return normalize(wi - n * (2.0f * dot(wi, n)));
}

// Payload for multi-bounce tracing
struct PRD { 
    float contrib;       // Accumulated contribution
    float throughput;    // Remaining throughput
    unsigned int rng;
    int hit;
    int depth;           // Current bounce depth
    bool inside;         // Whether we're inside a fiber
    float3 ray_origin;   // For continuation
    float3 ray_dir;
    float3 E_field;      // Electric field polarization vector (perpendicular to ray_dir)
};

extern "C" __global__ void __miss__ms() {
    PRD* prd = (PRD*)unpackPointer(optixGetPayload_0(), optixGetPayload_1());
    
    // Ray escaped - bin it into the histogram based on exit direction
    if (prd->hit > 0) {  // Only count if we had at least one hit (traversed fiber)
        float3 rd = prd->ray_dir;
        
        // Convert direction to theta_o, phi_o (cylindrical coordinates)
        // theta_o: angle from xy plane, 0 = in xy plane, +90 = +z, -90 = -z
        // phi_o: azimuthal angle in xy plane from +x toward +y
        float r_xy = sqrtf(rd.x * rd.x + rd.y * rd.y);
        float theta_ray = atan2f(rd.z, r_xy);  // radians, range [-pi/2, pi/2]
        float phi_ray = atan2f(rd.y, rd.x);    // radians, range [-pi, pi]
        if (phi_ray < 0.0f) phi_ray += 2.0f * 3.14159265f;  // Shift to [0, 2*pi]
        
        float theta_range = optixLaunchParams.theta_o_max - optixLaunchParams.theta_o_min;
        float phi_range = optixLaunchParams.phi_o_max - optixLaunchParams.phi_o_min;
        float theta_step = theta_range / optixLaunchParams.n_theta_bins;
        float phi_step = phi_range / optixLaunchParams.n_phi_bins;
        
        // Center bin for this ray
        int theta_center = (int)((theta_ray - optixLaunchParams.theta_o_min) / theta_step);
        int phi_center = (int)((phi_ray - optixLaunchParams.phi_o_min) / phi_step);
        theta_center = max(0, min(theta_center, optixLaunchParams.n_theta_bins - 1));
        phi_center = max(0, min(phi_center, optixLaunchParams.n_phi_bins - 1));
        
        // Acceptance cone: spread contribution to nearby bins
        float acceptance_cos = optixLaunchParams.acceptance_cos;
        
        if (acceptance_cos >= 0.9999f) {
            // No spreading - single bin
            int bin_idx = theta_center * optixLaunchParams.n_phi_bins + phi_center;
            atomicAdd(&optixLaunchParams.out_histogram[bin_idx], prd->throughput);
        } else {
            // Two-pass: first count bins, then distribute
            // Use precomputed search radius from acceptance angle
            float acceptance_angle = 0.1745f; // ~10 degrees in radians (fallback)
            if (acceptance_cos > 0.0f && acceptance_cos < 1.0f) {
                // acos approximation: acos(x) ≈ sqrt(2*(1-x)) for x near 1
                acceptance_angle = sqrtf(2.0f * (1.0f - acceptance_cos));
            }
            int theta_radius = (int)(acceptance_angle / theta_step) + 1;
            
            // Adjust phi search radius based on latitude (theta) to account for coordinate singularity
            float max_theta_abs = fabsf(theta_ray) + acceptance_angle;
            if (max_theta_abs > 1.5707963f) max_theta_abs = 1.5707963f;
            float min_cos_theta = cosf(max_theta_abs);
            
            int phi_radius;
            if (min_cos_theta < 0.05f) {
                phi_radius = optixLaunchParams.n_phi_bins; 
            } else {
                phi_radius = (int)(acceptance_angle / (phi_step * min_cos_theta)) + 1;
            }
            if (phi_radius > optixLaunchParams.n_phi_bins / 2) phi_radius = optixLaunchParams.n_phi_bins / 2 + 1;

            // Pure Gaussian detector response (no hard cutoff)
            // Optimal sigma = 0.8° for 1° bins (provides smooth interpolation without over-smoothing)
            float sigma = 0.8f * (3.14159265f / 180.0f);  // 0.8 degrees in radians
            float inv_sigma2 = 1.0f / (sigma * sigma + 1e-10f);
            
            // Expand search radius to capture Gaussian tails (4*sigma = 99.99%)
            float search_angle = 4.0f * sigma;
            theta_radius = (int)(search_angle / theta_step) + 2;
            theta_radius = min(theta_radius, 30);  // Cap for performance
            
            // Recalculate phi_radius with wider search
            max_theta_abs = fabsf(theta_ray) + search_angle;
            if (max_theta_abs > 1.5707963f) max_theta_abs = 1.5707963f;
            min_cos_theta = cosf(max_theta_abs);
            
            if (min_cos_theta < 0.05f) {
                phi_radius = optixLaunchParams.n_phi_bins;
            } else {
                phi_radius = (int)(search_angle / (phi_step * min_cos_theta)) + 2;
            }
            if (phi_radius > optixLaunchParams.n_phi_bins / 2) phi_radius = optixLaunchParams.n_phi_bins / 2 + 1;

            // Analytical Gaussian normalization (2π·σ²) ensures constant energy per ray
            // Eliminates azimuthal noise from discrete bin boundary artifacts
            float total_weight = 2.0f * 3.14159265f * sigma * sigma;
            float base_contribution = prd->throughput / total_weight;
            
            // Distribute weighted contributions using analytical normalization
            for (int dt = -theta_radius; dt <= theta_radius; dt++) {
                int t_idx = theta_center + dt;
                if (t_idx < 0 || t_idx >= optixLaunchParams.n_theta_bins) continue;
                
                float theta_bin = optixLaunchParams.theta_o_min + (t_idx + 0.5f) * theta_step;
                float3 bin_dir_base;
                bin_dir_base.z = sinf(theta_bin);
                float cos_theta_bin = cosf(theta_bin);
                
                for (int dp = -phi_radius; dp <= phi_radius; dp++) {
                    int p_idx = phi_center + dp;
                    if (p_idx < 0) p_idx += optixLaunchParams.n_phi_bins;
                    if (p_idx >= optixLaunchParams.n_phi_bins) p_idx -= optixLaunchParams.n_phi_bins;
                    
                    float phi_bin = optixLaunchParams.phi_o_min + (p_idx + 0.5f) * phi_step;
                    float3 bin_dir = make_float3(cos_theta_bin * cosf(phi_bin),
                                                  cos_theta_bin * sinf(phi_bin),
                                                  bin_dir_base.z);
                    
                    float cos_angle = rd.x * bin_dir.x + rd.y * bin_dir.y + rd.z * bin_dir.z;
                    float angle_sq = 2.0f * (1.0f - cos_angle);
                    float weight = expf(-0.5f * angle_sq * inv_sigma2);
                    int bin_idx = t_idx * optixLaunchParams.n_phi_bins + p_idx;
                    atomicAdd(&optixLaunchParams.out_histogram[bin_idx], base_contribution * weight);
                }
            }
        }
    }
}

extern "C" __global__ void __closesthit__ch() {
    PRD* prd = (PRD*)unpackPointer(optixGetPayload_0(), optixGetPayload_1());
    prd->hit += 1;

    if (prd->depth >= optixLaunchParams.max_bounces) {
        prd->throughput = 0.0f;
        return;
    }

    // Get triangle geometry
    int primID = optixGetPrimitiveIndex();
    uint3 tri = optixLaunchParams.indices[primID];
    float3 v0 = optixLaunchParams.vertices[tri.x];
    float3 v1 = optixLaunchParams.vertices[tri.y];
    float3 v2 = optixLaunchParams.vertices[tri.z];

    // Compute hit point and normal
    float t = optixGetRayTmax();
    float3 ro = optixGetWorldRayOrigin();
    float3 rd = optixGetWorldRayDirection();
    float3 hitP = ro + rd * t;
    
    // Geometric normal
    float3 Ng = normalize(cross(v1-v0, v2-v0));
    
    // Ensure normal faces the incoming ray
    bool entering = dot(Ng, rd) < 0.0f;
    float3 n = entering ? Ng : Ng * -1.0f;
    
    // Determine IOR ratio based on whether entering or exiting fiber
    float n1, n2;
    if (entering) {
        n1 = optixLaunchParams.ext_ior;  // Air
        n2 = optixLaunchParams.ior_n;    // Fiber
    } else {
        n1 = optixLaunchParams.ior_n;    // Fiber
        n2 = optixLaunchParams.ext_ior;  // Air
    }
    
    float cosi = fmaxf(0.0f, -dot(rd, n));
    
    // Decompose E-field into s and p components relative to plane of incidence
    float s_comp, p_comp;
    float3 s_dir, p_dir_in;
    decompose_polarization(prd->E_field, rd, n, s_comp, p_comp, s_dir, p_dir_in);
    
    // Get polarized Fresnel coefficients
    float Rs, Rp;
    fresnel_polarized(cosi, n1, n2, Rs, Rp);
    
    // Effective reflectance weighted by polarization state
    float E_mag2 = s_comp * s_comp + p_comp * p_comp;
    float fresnel = (E_mag2 > 1e-12f) ? (Rs * s_comp * s_comp + Rp * p_comp * p_comp) / E_mag2 : 0.5f * (Rs + Rp);
    
    // Apply absorption if inside fiber
    if (!entering) {
        // Simplified Beer's law absorption based on path length inside
        float absorption = expf(-optixLaunchParams.extinction_k * t);
        prd->throughput *= absorption;
    }
    
    // Apply surface roughness if enabled (Marschner 2003, Aliaga 2017)
    float3 effective_normal = n;
    if (optixLaunchParams.roughness_enabled && entering) {  // Only apply roughness on entry
        // Build local coordinate frame on the cylindrical surface
        // For a fiber along z-axis:
        // - Longitudinal direction (tangent_z): parallel to z-axis
        // - Azimuthal direction (tangent_phi): circumferential around fiber
        // - Normal (n): radial outward
        
        // Project z-axis onto plane perpendicular to normal to get longitudinal direction
        float3 fiber_axis = make_float3(0.0f, 0.0f, 1.0f);
        float3 tangent_z = fiber_axis - n * dot(n, fiber_axis);
        float tangent_z_len = lengthf(tangent_z);
        if (tangent_z_len > 1e-6f) {
            tangent_z = tangent_z * (1.0f / tangent_z_len);
        } else {
            // Near the caps (normal nearly parallel to z), use x as fallback
            tangent_z = make_float3(1.0f, 0.0f, 0.0f);
        }
        
        // Azimuthal direction: perpendicular to both normal and longitudinal
        float3 tangent_phi = normalize(cross(n, tangent_z));
        
        // Sample Beckmann-like roughness perturbation
        // For small roughness, we can use a Gaussian approximation
        float xi1 = rnd(prd->rng);
        float xi2 = rnd(prd->rng);
        
        // Box-Muller transform to get Gaussian samples
        float r = sqrtf(-2.0f * logf(fmaxf(xi1, 1e-10f)));
        float theta_rand = 2.0f * 3.14159265f * xi2;
        float gauss1 = r * cosf(theta_rand);
        float gauss2 = r * sinf(theta_rand);
        
        // Scale by roughness parameters (β values represent slope standard deviation)
        float perturb_long = gauss1 * optixLaunchParams.roughness_longitudinal;
        float perturb_azi = gauss2 * optixLaunchParams.roughness_azimuthal;
        
        // Perturb the normal in tangent space
        // Small angle approximation: new_normal ≈ normal + perturb_long*tangent_z + perturb_azi*tangent_phi
        float3 perturbation = tangent_z * perturb_long + tangent_phi * perturb_azi;
        effective_normal = normalize(n + perturbation);
        
        // Ensure normal still faces the ray (reject if flipped)
        if (dot(effective_normal, rd) > 0.0f) {
            effective_normal = n;  // Fall back to geometric normal if perturbation flipped it
        }
    }
    
    // Russian roulette to choose reflection vs refraction
    float xi = rnd(prd->rng);
    
    float3 newDir;
    float3 newE;
    if (xi < fresnel) {
        // Reflection
        newDir = reflect(rd, effective_normal);
        
        // E-field for reflected ray: s-component unchanged, p-component reflects
        // p direction for reflected ray
        float3 p_dir_out = normalize(cross(s_dir, newDir));
        newE = s_dir * s_comp + p_dir_out * p_comp;
        
        prd->inside = !entering ? true : prd->inside;  // Stay on same side
    } else {
        // Refraction
        float eta = n1 / n2;
        if (!refract(rd, effective_normal, eta, newDir)) {
            // Total internal reflection
            newDir = reflect(rd, effective_normal);
            float3 p_dir_out = normalize(cross(s_dir, newDir));
            newE = s_dir * s_comp + p_dir_out * p_comp;
            prd->inside = !entering ? true : prd->inside;
        } else {
            prd->inside = entering;  // Now inside if we were entering
            
            // E-field for refracted ray: s-component unchanged, p-component in new plane
            float3 p_dir_out = normalize(cross(s_dir, newDir));
            // Fresnel transmission coefficients modify amplitudes
            float ts = 1.0f - sqrtf(Rs);  // Amplitude transmission for s
            float tp = 1.0f - sqrtf(Rp);  // Amplitude transmission for p
            newE = s_dir * (s_comp * ts) + p_dir_out * (p_comp * tp);
        }
        prd->throughput *= (1.0f - fresnel);
    }
    
    // Normalize E-field to maintain unit magnitude (energy is tracked in throughput)
    float newE_len = lengthf(newE);
    prd->E_field = (newE_len > 1e-12f) ? newE * (1.0f / newE_len) : s_dir;
    
    // Set up next ray
    prd->ray_origin = hitP + newDir * 0.001f;  // Offset to avoid self-intersection
    prd->ray_dir = newDir;
    prd->depth += 1;
}

extern "C" __global__ void __raygen__rg() {
    // Use launch index for thread-parallel execution
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    unsigned int thread_id = idx.x + dim.x * (idx.y + dim.y * idx.z);
    
    unsigned int base = optixLaunchParams.seed + thread_id * 12345u;
    int totalHits = 0;

    for (int s=0; s<optixLaunchParams.spp; ++s) {
        PRD prd;
        prd.rng = pcg_hash(base ^ (unsigned int)(s*9781u + 1u));
        prd.contrib = 0.0f;
        prd.throughput = 1.0f;
        prd.hit = 0;
        prd.depth = 0;
        prd.inside = false;
        prd.E_field = optixLaunchParams.E_pol;  // Initialize E-field from polarization
        
        unsigned int p0,p1;
        packPointer(&prd,p0,p1);

        // Shoot ray FROM the light source (wi direction) TOWARD the fiber
        // Sample random position on a disk perpendicular to wi
        // Use domain_radius to cover the appropriate area (single fiber vs bundle)
        float sample_radius = optixLaunchParams.domain_radius * 1.5f;  // Slightly larger to catch edge effects
        float r = sqrtf(rnd(prd.rng)) * sample_radius;
        float theta = rnd(prd.rng) * 2.0f * 3.14159265f;
        
        // Build orthonormal basis around wi
        float3 wi = optixLaunchParams.wi;
        float3 up = (fabsf(wi.y) < 0.99f) ? make_float3(0,1,0) : make_float3(1,0,0);
        float3 u = normalize(cross(up, wi));
        float3 v = cross(wi, u);
        
        // Start ray far enough back
        float start_dist = fmaxf(optixLaunchParams.detector_radius, sample_radius * 2.0f);
        float3 ro = (u * (r * cosf(theta))) + (v * (r * sinf(theta))) + (wi * (-start_dist));
        float3 rd = wi;  // Ray direction toward fiber

        prd.ray_origin = ro;
        prd.ray_dir = rd;

        // Multi-bounce trace loop
        for (int bounce = 0; bounce <= optixLaunchParams.max_bounces; ++bounce) {
            if (prd.throughput < 0.001f) break;  // Russian roulette termination
            
            optixTrace(optixLaunchParams.gas,
                       prd.ray_origin,
                       prd.ray_dir,
                       0.0f, 1e20f, 0.0f,
                       OptixVisibilityMask(255),
                       OPTIX_RAY_FLAG_DISABLE_ANYHIT,
                       0, 1, 0,
                       p0, p1);
            
            // Miss shader handles binning into histogram
            // Closest hit updated ray_origin/ray_dir for next bounce
            if (prd.depth >= optixLaunchParams.max_bounces) break;
            if (prd.hit == 0) break;  // Ray escaped without hitting anything
        }

        if (prd.hit > 0) totalHits++;
    }

    atomicAdd(optixLaunchParams.out_hits, totalHits);
}
)";

// Compile embedded device code -> PTX with NVRTC
static std::string compile_device_to_ptx(const std::vector<std::string>& include_dirs) {
    nvrtcProgram prog;
    NVRTC_CHECK(nvrtcCreateProgram(&prog, kDeviceProgram, "device.cu", 0, nullptr, nullptr));

    std::vector<std::string> opts;
    opts.push_back("--std=c++17");
    opts.push_back("--use_fast_math");
    opts.push_back("--device-as-default-execution-space");

    std::vector<std::string> inc;
    inc.reserve(include_dirs.size());
    for (auto& d : include_dirs) inc.push_back(std::string("-I") + d);

    std::vector<const char*> cstr;
    for (auto& o : opts) cstr.push_back(o.c_str());
    for (auto& o : inc)  cstr.push_back(o.c_str());

    nvrtcResult rc = nvrtcCompileProgram(prog, (int)cstr.size(), cstr.data());

    size_t logSize = 0;
    NVRTC_CHECK(nvrtcGetProgramLogSize(prog, &logSize));
    if (logSize > 1) {
        std::string log(logSize, '\0');
        NVRTC_CHECK(nvrtcGetProgramLog(prog, log.data()));
        std::cerr << "[NVRTC log]\n" << log << "\n";
    }

    if (rc != NVRTC_SUCCESS) {
        throw std::runtime_error("NVRTC compilation failed. See log above.");
    }

    size_t ptxSize = 0;
    NVRTC_CHECK(nvrtcGetPTXSize(prog, &ptxSize));
    std::string ptx(ptxSize, '\0');
    NVRTC_CHECK(nvrtcGetPTX(prog, ptx.data()));
    NVRTC_CHECK(nvrtcDestroyProgram(&prog));
    return ptx;
}

// ------------------------------
// OptiX pipeline scaffolding
// ------------------------------
static void optix_log_cb(unsigned int level, const char* tag, const char* msg, void*) {
    std::cerr << "[OptiX][" << level << "][" << tag << "] " << msg << "\n";
}

template <typename T>
struct __align__(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord {
    __align__(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};
struct EmptySbtData {};

struct OptixState {
    OptixDeviceContext context = nullptr;
    CUstream stream = 0;

    OptixPipeline pipeline = nullptr;
    OptixModule module = nullptr;
    OptixProgramGroup pg_raygen = nullptr;
    OptixProgramGroup pg_miss = nullptr;
    OptixProgramGroup pg_hit = nullptr;

    OptixShaderBindingTable sbt = {};

    CUdeviceptr d_params = 0;
    CUdeviceptr d_vertices = 0;
    CUdeviceptr d_indices = 0;
    CUdeviceptr d_gas_output = 0;
    OptixTraversableHandle gas = 0;

    CUdeviceptr d_out_histogram = 0;
    CUdeviceptr d_out_hits = 0;
    size_t histogram_size = 0;  // Size in bytes
};

struct LaunchParamsHost {
    OptixTraversableHandle gas;
    float3* vertices;
    uint3* indices;

    float ext_ior;
    float ior_n;
    float extinction_k;
    
    // Surface roughness parameters
    int roughness_enabled;
    int roughness_type; // 0=beckmann, 1=ggx
    float roughness_longitudinal;
    float roughness_azimuthal;
    float roughness_eccentricity;
    float roughness_scale_shift;

    float3 wi;
    float3 E_pol;          // Initial E-field polarization direction
    float detector_radius;
    float domain_radius;

    uint32_t seed;
    int spp;
    int max_bounces;

    // Histogram binning parameters
    float theta_o_min;
    float theta_o_max;
    float phi_o_min;
    float phi_o_max;
    int n_theta_bins;
    int n_phi_bins;
    float acceptance_cos;
    
    float* out_histogram;
    int* out_hits;
};

static void init_optix(OptixState& st) {
    CU_CHECK(cuInit(0));
    CUDA_CHECK(cudaFree(0));
    OPTIX_CHECK(optixInit());

    CUcontext cuCtx = 0;
    OptixDeviceContextOptions options = {};
    options.logCallbackFunction = &optix_log_cb;
    options.logCallbackLevel = 3;
    OPTIX_CHECK(optixDeviceContextCreate(cuCtx, &options, &st.context));
    CU_CHECK(cuStreamCreate(&st.stream, CU_STREAM_DEFAULT));
}

static void build_pipeline_from_ptx(OptixState& st, const std::string& ptx) {
    OptixModuleCompileOptions mopts = {};
    mopts.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    mopts.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
#if OPTIX_VERSION >= 70600
    mopts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;
#else
    mopts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_LINEINFO;
#endif

    OptixPipelineCompileOptions popts = {};
    popts.usesMotionBlur = 0;
    popts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    popts.numPayloadValues = 2;
    popts.numAttributeValues = 2;
    popts.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    popts.pipelineLaunchParamsVariableName = "optixLaunchParams";

    char log[8192]; size_t logSize = sizeof(log);
#if OPTIX_VERSION >= 70700
    OPTIX_CHECK(optixModuleCreate(
        st.context, &mopts, &popts,
        ptx.c_str(), ptx.size(),
        log, &logSize, &st.module
    ));
#else
    OPTIX_CHECK(optixModuleCreateFromPTX(
        st.context, &mopts, &popts,
        ptx.c_str(), ptx.size(),
        log, &logSize, &st.module
    ));
#endif

    OptixProgramGroupOptions pgopts = {};

    OptixProgramGroupDesc raygenDesc = {};
    raygenDesc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    raygenDesc.raygen.module = st.module;
    raygenDesc.raygen.entryFunctionName = "__raygen__rg";
    logSize = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(st.context, &raygenDesc, 1, &pgopts, log, &logSize, &st.pg_raygen));

    OptixProgramGroupDesc missDesc = {};
    missDesc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    missDesc.miss.module = st.module;
    missDesc.miss.entryFunctionName = "__miss__ms";
    logSize = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(st.context, &missDesc, 1, &pgopts, log, &logSize, &st.pg_miss));

    OptixProgramGroupDesc hitDesc = {};
    hitDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hitDesc.hitgroup.moduleCH = st.module;
    hitDesc.hitgroup.entryFunctionNameCH = "__closesthit__ch";
    logSize = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(st.context, &hitDesc, 1, &pgopts, log, &logSize, &st.pg_hit));

    std::vector<OptixProgramGroup> pgs = { st.pg_raygen, st.pg_miss, st.pg_hit };

    OptixPipelineLinkOptions linkOpts = {};
    linkOpts.maxTraceDepth = 16;  // Support multi-bounce for solid fibers
#if OPTIX_VERSION < 70600
    linkOpts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_LINEINFO;
#endif

    logSize = sizeof(log);
    OPTIX_CHECK(optixPipelineCreate(st.context, &popts, &linkOpts,
                                   pgs.data(), (int)pgs.size(),
                                   log, &logSize, &st.pipeline));

    // Set stack sizes for multi-bounce tracing
    // maxTraversableGraphDepth must be 1 when using OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS
    OPTIX_CHECK(optixPipelineSetStackSize(st.pipeline,
                                         4*1024, 4*1024, 4*1024,
                                         1));  // maxTraversableGraphDepth = 1 for single GAS
}

static void build_sbt(OptixState& st) {
    SbtRecord<EmptySbtData> rg = {};
    SbtRecord<EmptySbtData> ms = {};
    SbtRecord<EmptySbtData> hg = {};

    OPTIX_CHECK(optixSbtRecordPackHeader(st.pg_raygen, &rg));
    OPTIX_CHECK(optixSbtRecordPackHeader(st.pg_miss, &ms));
    OPTIX_CHECK(optixSbtRecordPackHeader(st.pg_hit, &hg));

    CUdeviceptr d_rg=0,d_ms=0,d_hg=0;
    CU_CHECK(cuMemAlloc(&d_rg, sizeof(rg)));
    CU_CHECK(cuMemAlloc(&d_ms, sizeof(ms)));
    CU_CHECK(cuMemAlloc(&d_hg, sizeof(hg)));

    CU_CHECK(cuMemcpyHtoDAsync(d_rg, &rg, sizeof(rg), st.stream));
    CU_CHECK(cuMemcpyHtoDAsync(d_ms, &ms, sizeof(ms), st.stream));
    CU_CHECK(cuMemcpyHtoDAsync(d_hg, &hg, sizeof(hg), st.stream));
    CU_CHECK(cuStreamSynchronize(st.stream));

    st.sbt.raygenRecord = d_rg;
    st.sbt.missRecordBase = d_ms;
    st.sbt.missRecordStrideInBytes = sizeof(ms);
    st.sbt.missRecordCount = 1;
    st.sbt.hitgroupRecordBase = d_hg;
    st.sbt.hitgroupRecordStrideInBytes = sizeof(hg);
    st.sbt.hitgroupRecordCount = 1;
}

static void build_gas_for_triangles(OptixState& st, const std::vector<float3>& vertices, const std::vector<uint3>& indices) {
    CU_CHECK(cuMemAlloc(&st.d_vertices, vertices.size()*sizeof(float3)));
    CU_CHECK(cuMemAlloc(&st.d_indices, indices.size()*sizeof(uint3)));
    CU_CHECK(cuMemcpyHtoDAsync(st.d_vertices, vertices.data(), vertices.size()*sizeof(float3), st.stream));
    CU_CHECK(cuMemcpyHtoDAsync(st.d_indices, indices.data(), indices.size()*sizeof(uint3), st.stream));

    OptixBuildInput buildInput = {};
    buildInput.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;

    CUdeviceptr d_vertices = st.d_vertices;
    CUdeviceptr d_indices  = st.d_indices;

    uint32_t flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    buildInput.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    buildInput.triangleArray.vertexStrideInBytes = sizeof(float3);
    buildInput.triangleArray.numVertices = (uint32_t)vertices.size();
    buildInput.triangleArray.vertexBuffers = &d_vertices;

    buildInput.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    buildInput.triangleArray.indexStrideInBytes = sizeof(uint3);
    buildInput.triangleArray.numIndexTriplets = (uint32_t)indices.size();
    buildInput.triangleArray.indexBuffer = d_indices;

    buildInput.triangleArray.flags = &flags;
    buildInput.triangleArray.numSbtRecords = 1;

    OptixAccelBuildOptions accelOpts = {};
    accelOpts.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    accelOpts.operation  = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes;
    OPTIX_CHECK(optixAccelComputeMemoryUsage(st.context, &accelOpts, &buildInput, 1, &sizes));

    CUdeviceptr d_temp = 0;
    CU_CHECK(cuMemAlloc(&d_temp, sizes.tempSizeInBytes));
    CU_CHECK(cuMemAlloc(&st.d_gas_output, sizes.outputSizeInBytes));

    CUdeviceptr d_compactedSize = 0;
    CU_CHECK(cuMemAlloc(&d_compactedSize, sizeof(uint64_t)));

    OptixAccelEmitDesc emitDesc = {};
    emitDesc.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emitDesc.result = d_compactedSize;

    OPTIX_CHECK(optixAccelBuild(st.context, st.stream,
                               &accelOpts,
                               &buildInput, 1,
                               d_temp, sizes.tempSizeInBytes,
                               st.d_gas_output, sizes.outputSizeInBytes,
                               &st.gas,
                               &emitDesc, 1));

    CU_CHECK(cuMemFree(d_temp));

    uint64_t compactedSize = 0;
    CU_CHECK(cuMemcpyDtoHAsync(&compactedSize, d_compactedSize, sizeof(uint64_t), st.stream));
    CU_CHECK(cuStreamSynchronize(st.stream));
    CU_CHECK(cuMemFree(d_compactedSize));

    if (compactedSize > 0 && compactedSize < sizes.outputSizeInBytes) {
        CUdeviceptr d_compacted = 0;
        CU_CHECK(cuMemAlloc(&d_compacted, compactedSize));
        OPTIX_CHECK(optixAccelCompact(st.context, st.stream, st.gas, d_compacted, compactedSize, &st.gas));
        CU_CHECK(cuStreamSynchronize(st.stream));
        CU_CHECK(cuMemFree(st.d_gas_output));
        st.d_gas_output = d_compacted;
    }
}

// ------------------------------
// CLI + main
// ------------------------------
static void usage() {
    std::cerr << "Usage: virtual_goniometer --config <path_to_json> [--optix-include <dir>] [--cuda-include <dir>]\n";
}

// Generate descriptive name from distribution metadata
// Format: {layout}_{shape}_{n_fibers}fiber_r{radius}
// Example: hex_circular_19fiber_r1p0, hex_trilobal_7fiber_r0p5
static std::string generate_sim_name(const Distribution& dist) {
    std::ostringstream oss;
    
    // Layout abbreviation
    std::string layout = dist.layout_mode;
    if (layout == "hexagonal") layout = "hex";
    else if (layout == "rectangular") layout = "rect";
    else if (layout == "random") layout = "rand";
    oss << layout << "_";
    
    // Shape (circular, trilobal, ellipse, etc.)
    oss << dist.shape << "_";
    
    // Number of fibers
    oss << dist.n_fibers << "fiber_";
    
    // Radius with decimal as 'p' (e.g., 1.5 -> r1p5)
    oss << "r";
    float r = dist.fiber_radius_um;
    int r_int = (int)r;
    int r_frac = (int)((r - r_int) * 10 + 0.5f);
    if (r_frac == 0) {
        oss << r_int;
    } else {
        oss << r_int << "p" << r_frac;
    }
    
    return oss.str();
}

// Build mesh from distribution
static void build_mesh_from_distribution(
    const Distribution& dist,
    const AppConfig& cfg,
    const std::string& curves_txt,
    std::vector<float3>& allV,
    std::vector<uint3>& allI
) {
    allV.clear();
    allI.clear();
    
    if (!curves_txt.empty()) {
        // Use curves for extrusion path
        auto curves = load_curves_txt(curves_txt);
        std::cerr << "  Loaded " << curves.size() << " fiber curves\n";
        
        int res = std::max(32, cfg.geom.decode_resolution);
        
        for (size_t ci = 0; ci < curves.size(); ++ci) {
            const FiberCurve& curve = curves[ci];
            
            CompactFiber cross_section;
            float base_radius = dist.fiber_radius_um;
            
            if (ci < dist.fibers.size()) {
                cross_section = dist.fibers[ci];
            } else if (!curve.points.empty()) {
                cross_section.x = 0;
                cross_section.y = 0;
                cross_section.scale = 1.0f;
                cross_section.rotation = 0.0f;
                cross_section.wavelets = std::vector<float>(8, 8.0f);
                base_radius = curve.points[0].radius;
            }
            
            float curve_length = curve.total_length();
            int slices = std::max(cfg.geom.mesh_slices_z, (int)(curve_length / base_radius));
            
            TriangleMesh m = extrude_along_curve(curve, cross_section, res, slices, 
                                                 cfg.geom.use_caps, base_radius);
            
            uint32_t base = (uint32_t)allV.size();
            allV.insert(allV.end(), m.vtx.begin(), m.vtx.end());
            for (auto t : m.idx) allI.push_back(make_uint3(t.x + base, t.y + base, t.z + base));
        }
    } else {
        // Straight extrusion with fiber_length_um
        for (const auto& f : dist.fibers) {
            TriangleMesh m = extrude_fiber_mesh(f, cfg.geom.decode_resolution, cfg.geom.fiber_length_um,
                                               cfg.geom.mesh_slices_z, cfg.geom.use_caps, dist.fiber_radius_um);
            uint32_t base = (uint32_t)allV.size();
            allV.insert(allV.end(), m.vtx.begin(), m.vtx.end());
            for (auto t : m.idx) allI.push_back(make_uint3(t.x + base, t.y + base, t.z + base));
        }
    }
    
    std::cerr << "  Built mesh: " << allV.size() << " vertices, " << allI.size() << " triangles\n";
}

// Run simulation for a single distribution
static void run_simulation(
    const AppConfig& cfg,
    const std::string& cfgPath,
    const Distribution& dist,
    const std::string& sim_name,
    const std::string& output_dir,
    const std::vector<std::string>& nvrtcIncludeDirs,
    bool is_single_fiber_sim = false  // Determines which symmetry flags to use
) {
    std::cerr << "\n=== Running simulation: " << sim_name << " ===\n";
    std::cerr << "  Fibers: " << dist.fibers.size() << ", base radius: " << dist.fiber_radius_um << " um\n";
    std::cerr << "  Domain radius: " << dist.domain_radius_um << " um\n";
    
    // Determine which symmetry flags to use
    bool sym_x = is_single_fiber_sim ? cfg.symmetry.single_sym_x : cfg.symmetry.multi_sym_x;
    bool sym_y = is_single_fiber_sim ? cfg.symmetry.single_sym_y : cfg.symmetry.multi_sym_y;
    bool sym_z = is_single_fiber_sim ? cfg.symmetry.single_sym_z : cfg.symmetry.multi_sym_z;
    
    std::string sym_mode;
    if (sym_x && sym_y) sym_mode = "quadrant(0-90)";
    else if (sym_x || sym_y) sym_mode = "half(0-180)";
    else sym_mode = "none(0-360)";
    std::cerr << "  Symmetry: sym_x=" << sym_x << ", sym_y=" << sym_y << ", sym_z=" << sym_z 
              << " [phi: " << sym_mode << ", theta_z: " << (sym_z ? "positive only" : "full") << "]\n";
    
    // Build symmetry mappings for angle reduction
    auto phi_mappings = build_phi_mappings(cfg.scan.phi_i_deg, sym_x, sym_y);
    auto theta_mappings = build_theta_mappings(cfg.scan.theta_i_deg, sym_z);
    
    // Extract unique simulation angles
    std::vector<float> sim_phi_i, sim_theta_i;
    for (const auto& m : phi_mappings) sim_phi_i.push_back(m.sim_angle);
    for (const auto& m : theta_mappings) sim_theta_i.push_back(m.sim_angle);
    
    size_t orig_combos = cfg.scan.theta_i_deg.size() * cfg.scan.phi_i_deg.size();
    size_t sym_combos = sim_theta_i.size() * sim_phi_i.size();
    std::cerr << "  Angle reduction: " << orig_combos << " -> " << sym_combos 
              << " (" << std::setprecision(1) << std::fixed << (100.0f * sym_combos / orig_combos) << "% of original)\n";
    
    // Build mesh
    std::vector<float3> allV;
    std::vector<uint3> allI;
    build_mesh_from_distribution(dist, cfg, cfg.paths.curves_txt, allV, allI);
    
    // Clear existing results in output directory before writing new ones
    clear_directory(output_dir);
    
    // Create output directory (in case it doesn't exist)
    create_directories(output_dir);
    
    // Output paths
    std::string output_csv = output_dir + "/" + sim_name + ".csv";
    std::string mesh_obj = output_dir + "/" + sim_name + "_mesh.obj";
    std::string config_json = output_dir + "/" + sim_name + "_config.json";
    
    // Export debug mesh
    export_mesh_to_obj(mesh_obj, allV, allI);
    
    // Save config alongside results for reproducibility
    {
        std::ifstream cfgIn(cfgPath);
        if (cfgIn) {
            std::ofstream cfgOut(config_json);
            cfgOut << cfgIn.rdbuf();
            std::cerr << "  Saved config: " << config_json << "\n";
        }
    }
    
    // OptiX init
    OptixState st;
    init_optix(st);
    
    // Compile device PTX via NVRTC
    std::string ptx = compile_device_to_ptx(nvrtcIncludeDirs);
    build_pipeline_from_ptx(st, ptx);
    build_sbt(st);
    build_gas_for_triangles(st, allV, allI);
    
    // Calculate histogram dimensions
    auto phi_o_steps = build_phi_steps(cfg.scan.phi_o);
    int n_theta_bins = (int)cfg.scan.theta_o_deg.size();
    int n_phi_bins = (int)phi_o_steps.size();
    size_t histogram_bins = (size_t)n_theta_bins * n_phi_bins;
    size_t histogram_bytes = histogram_bins * sizeof(float);
    
    // Query GPU memory
    size_t free_mem, total_mem;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    size_t target_mem = (size_t)(free_mem * 0.95);  // Use 95% of available
    
    std::cerr << "  GPU Memory: " << (free_mem / (1024*1024)) << " MB free / " 
              << (total_mem / (1024*1024)) << " MB total\n";
    std::cerr << "  Histogram: " << n_theta_bins << " x " << n_phi_bins << " = " 
              << histogram_bins << " bins (" << (histogram_bytes / 1024) << " KB)\n";
    
    // Allocate histogram buffer
    CU_CHECK(cuMemAlloc(&st.d_out_histogram, histogram_bytes));
    st.histogram_size = histogram_bytes;
    
    // Hit counter
    CU_CHECK(cuMemAlloc(&st.d_out_hits, sizeof(int)));
    
    // Launch params buffer
    CU_CHECK(cuMemAlloc(&st.d_params, sizeof(LaunchParamsHost)));
    
    // Host-side histogram buffer
    std::vector<float> h_histogram(histogram_bins);
    
    // CSV - open with explicit buffer size for large files
    std::ofstream out(output_csv, std::ios::out);
    if (!out) throw std::runtime_error("Failed to open output CSV: " + output_csv);
    
    // Set a large buffer (16 MB) to reduce I/O overhead for large CSV files
    const size_t buffer_size = 16 * 1024 * 1024;
    std::vector<char> write_buffer(buffer_size);
    out.rdbuf()->pubsetbuf(write_buffer.data(), buffer_size);
    
    write_csv_header(out);
    
    // Compute theta_o and phi_o ranges in radians
    float theta_o_min_deg = cfg.scan.theta_o_deg.front();
    float theta_o_max_deg = cfg.scan.theta_o_deg.back();
    float phi_o_min_deg = phi_o_steps.front();
    float phi_o_max_deg = phi_o_steps.back();
    
    // Add half bin width to ensure full coverage
    float theta_step = (n_theta_bins > 1) ? (theta_o_max_deg - theta_o_min_deg) / (n_theta_bins - 1) : 1.0f;
    float phi_step = (n_phi_bins > 1) ? (phi_o_max_deg - phi_o_min_deg) / (n_phi_bins - 1) : 1.0f;
    
    // Compute acceptance angle based on mode
    float acceptance_angle_deg;
    if (cfg.detector.acceptance_mode == "uniform") {
        // Use average step size (or max for safety)
        acceptance_angle_deg = std::max(theta_step, phi_step);
    } else if (cfg.detector.acceptance_mode == "factor") {
        acceptance_angle_deg = std::max(theta_step, phi_step) * cfg.detector.acceptance_step_fraction;
    } else {
        // "fixed" mode - use configured value
        acceptance_angle_deg = cfg.detector.acceptance_angle_deg;
    }
    std::cerr << "  Detector acceptance angle: " << acceptance_angle_deg << "° (mode: " << cfg.detector.acceptance_mode << ")\n";
    float acceptance_cos_value = std::cos(deg2rad(acceptance_angle_deg));
    std::cerr << "  Acceptance cos value: " << std::setprecision(10) << acceptance_cos_value << "\n";
    std::cerr << "  Will spread to bins: " << (acceptance_cos_value < 0.9999f ? "YES" : "NO (single bin only)") << "\n";
    
    float theta_o_min_rad = deg2rad(theta_o_min_deg - theta_step/2.0f);
    float theta_o_max_rad = deg2rad(theta_o_max_deg + theta_step/2.0f);
    float phi_o_min_rad = deg2rad(phi_o_min_deg - phi_step/2.0f);
    float phi_o_max_rad = deg2rad(phi_o_max_deg + phi_step/2.0f);
    
    long long totalSamples = 0;
    long long totalHits = 0;
    float maxIntensity = 0.0f;
    
    // Count incident angle combinations (using symmetry-reduced angles)
    size_t n_sim_incident = cfg.scan.wavelengths_nm.size() * sim_theta_i.size() * 
                            sim_phi_i.size() * cfg.scan.alpha_deg.size();
    size_t current_incident = 0;
    auto start_time = std::chrono::high_resolution_clock::now();
    
    // Compute domain radius for ray sampling based on Fraunhofer far-field criterion
    // Determine characteristic size of scatterer
    float characteristic_size_um;
    bool is_single_fiber = (dist.n_fibers == 1);
    
    if (is_single_fiber) {
        // Single fiber: characteristic size is the fiber diameter
        characteristic_size_um = 2.0f * dist.fiber_radius_um;
    } else {
        // Multi-fiber bundle: characteristic size is the bundle extent (2 * domain_radius)
        characteristic_size_um = 2.0f * dist.domain_radius_um;
    }
    
    // Fraunhofer far-field distance: R_ff = D^2 / lambda
    // Use the shortest wavelength for conservative estimate (worst case)
    float min_wl_um = cfg.scan.wavelengths_nm.front() / 1000.0f;
    for (float wl_nm : cfg.scan.wavelengths_nm) {
        float wl_um = wl_nm / 1000.0f;
        if (wl_um < min_wl_um) min_wl_um = wl_um;
    }
    
    float fraunhofer_distance = (characteristic_size_um * characteristic_size_um) / min_wl_um;
    
    // Set sampling domain radius with safety factor (use at least 5x Fraunhofer distance)
    // Also ensure it's at least the geometric extent to catch all rays
    float domain_r = std::max({
        dist.domain_radius_um,                    // Original geometric domain
        fraunhofer_distance * 5.0f,           // 5x Fraunhofer far-field distance
        characteristic_size_um * 2.0f         // At least 2x characteristic size
    });
    
    std::cerr << "  Characteristic size: " << characteristic_size_um << " um (" 
              << (is_single_fiber ? "single fiber" : "multi-fiber bundle") << ")\n";
    std::cerr << "  Min wavelength: " << (min_wl_um * 1000.0f) << " nm\n";
    std::cerr << "  Fraunhofer far-field distance: " << fraunhofer_distance << " um\n";
    std::cerr << "  Ray sampling domain radius: " << domain_r << " um (>= 5x far-field)\n";
    std::cerr << "  Simulation configs: " << n_sim_incident << " (symmetry-reduced), each fills " 
              << histogram_bins << " bins\n";
    
    // Buffer for mirrored histogram
    std::vector<float> h_histogram_mirrored(histogram_bins);
    
    for (float wl_nm : cfg.scan.wavelengths_nm) {
        float wl_um = wl_nm / 1000.0f;
        ComplexF eta = (cfg.mat.ior_source == "cauchy") ? ior_cauchy_um(cfg.mat, wl_um) : ComplexF{cfg.mat.constant_n, cfg.mat.extinction_k};
        
        // Loop over theta mappings (symmetry-reduced)
        for (const auto& th_map : theta_mappings) {
            float th_i = th_map.sim_angle;  // The angle we actually simulate
            
            // Loop over phi mappings (symmetry-reduced)  
            for (const auto& phi_map : phi_mappings) {
                float phi_i = phi_map.sim_angle;  // The angle we actually simulate
                float3 wi = dir_from_theta_phi_deg(th_i, phi_i);
                
                for (float alpha : cfg.scan.alpha_deg) {
                    // Compute polarization direction from alpha
                    // alpha=0: s-polarized (E perpendicular to plane of incidence defined by wi and z-axis)
                    // alpha=90: p-polarized (E in plane of incidence)
                    // Build basis vectors perpendicular to wi
                    float3 up = (fabsf(wi.y) < 0.99f) ? make_float3(0.0f,1.0f,0.0f) : make_float3(1.0f,0.0f,0.0f);
                    float3 u = normalize(cross(up, wi));  // s-direction (perpendicular to plane containing wi and up)
                    float3 v = cross(wi, u);              // p-direction (in plane, perpendicular to wi)
                    
                    // Rotate E-field by alpha around wi (k)
                    float alpha_rad = deg2rad(alpha);
                    float3 E_pol = u * std::cos(alpha_rad) + v * std::sin(alpha_rad);
                    
                    // Ensure stream is fully synchronized before starting new iteration
                    CU_CHECK(cuStreamSynchronize(st.stream));
                    
                    // Clear histogram
                    CU_CHECK(cuMemsetD32Async(st.d_out_histogram, 0, histogram_bins, st.stream));
                    int zeroInt = 0;
                    CU_CHECK(cuMemcpyHtoDAsync(st.d_out_hits, &zeroInt, sizeof(int), st.stream));
                    
                    // Setup launch params
                    LaunchParamsHost lp{};
                    lp.gas = st.gas;
                    lp.vertices = (float3*)st.d_vertices;
                    lp.indices  = (uint3*)st.d_indices;
                    lp.ext_ior = cfg.mat.ext_ior;
                    lp.ior_n = eta.re;
                    lp.extinction_k = cfg.mat.extinction_k;
                    
                    // Roughness parameters
                    lp.roughness_enabled = cfg.mat.roughness.enabled ? 1 : 0;
                    lp.roughness_type = (cfg.mat.roughness.type == "ggx") ? 1 : 0;
                    lp.roughness_longitudinal = cfg.mat.roughness.longitudinal;
                    lp.roughness_azimuthal = cfg.mat.roughness.azimuthal;
                    lp.roughness_eccentricity = cfg.mat.roughness.eccentricity;
                    lp.roughness_scale_shift = cfg.mat.roughness.scale_shift * M_PI / 180.0f;
                    
                    lp.wi = wi;
                    lp.E_pol = E_pol;
                    lp.detector_radius = cfg.detector.radius_um;
                    lp.domain_radius = domain_r;
                    lp.seed = cfg.integ.seed + (uint32_t)current_incident;
                    lp.spp  = cfg.integ.spp;
                    lp.max_bounces = cfg.integ.max_bounces;
                    
                    // Histogram parameters
                    lp.theta_o_min = theta_o_min_rad;
                    lp.theta_o_max = theta_o_max_rad;
                    lp.phi_o_min = phi_o_min_rad;
                    lp.phi_o_max = phi_o_max_rad;
                    lp.n_theta_bins = n_theta_bins;
                    lp.n_phi_bins = n_phi_bins;
                    lp.acceptance_cos = std::cos(deg2rad(acceptance_angle_deg));
                    lp.out_histogram = (float*)st.d_out_histogram;
                    lp.out_hits = (int*)st.d_out_hits;
                    
                    CU_CHECK(cuMemcpyHtoDAsync(st.d_params, &lp, sizeof(lp), st.stream));
                    
                    // Launch with batch_size threads
                    unsigned int batch = std::max(1, cfg.integ.batch_size);
                    OPTIX_CHECK(optixLaunch(st.pipeline, st.stream,
                                           st.d_params, sizeof(lp),
                                           &st.sbt,
                                           batch, 1, 1));
                    CU_CHECK(cuStreamSynchronize(st.stream));
                    
                    // Read back histogram and hits
                    CU_CHECK(cuMemcpyDtoH(h_histogram.data(), st.d_out_histogram, histogram_bytes));
                    int hits = 0;
                    CU_CHECK(cuMemcpyDtoH(&hits, st.d_out_hits, sizeof(int)));
                    
                    // Normalize histogram
                    float norm = 1.0f / (float)(batch * cfg.integ.spp);
                    for (size_t i = 0; i < histogram_bins; ++i) {
                        h_histogram[i] *= norm;
                        if (h_histogram[i] > maxIntensity) maxIntensity = h_histogram[i];
                    }
                    
                    // Write results for all output angles that map to this simulated angle
                    // For each output theta that maps to this simulated theta...
                    for (size_t ot = 0; ot < th_map.output_angles.size(); ++ot) {
                        float out_th_i = th_map.output_angles[ot];
                        
                        // For each output phi that maps to this simulated phi...
                        for (size_t op = 0; op < phi_map.output_angles.size(); ++op) {
                            float out_phi_i = phi_map.output_angles[op];
                            bool needs_flip = phi_map.needs_flip[op];
                            
                            // Get the appropriate histogram (original or Y-mirrored)
                            const std::vector<float>* hist_to_use = &h_histogram;
                            if (needs_flip) {
                                mirror_histogram_y(h_histogram, h_histogram_mirrored, n_theta_bins, n_phi_bins);
                                hist_to_use = &h_histogram_mirrored;
                            }
                            
                            // Write rows for this (theta_i, phi_i) combination
                            for (int ti = 0; ti < n_theta_bins; ++ti) {
                                float th_o = cfg.scan.theta_o_deg[ti];
                                for (int pi = 0; pi < n_phi_bins; ++pi) {
                                    float ph_o = phi_o_steps[pi];
                                    float intensity = (*hist_to_use)[ti * n_phi_bins + pi];
                                    write_csv_row(out, wl_nm, out_th_i, out_phi_i, alpha, th_o, ph_o, intensity);
                                }
                            }
                        }
                    }
                    
                    // Flush CSV after each configuration to prevent buffer overflow
                    out.flush();
                    if (!out.good()) {
                        std::cerr << "\n\nERROR: CSV output stream failed after incident configuration " 
                                  << (current_incident + 1) << "/" << n_sim_incident << "\n";
                        std::cerr << "  Parameters: wl=" << wl_nm << "nm, theta_i=" << th_i 
                                  << ", phi_i=" << phi_i << ", alpha=" << alpha << "\n";
                        std::cerr << "  Rows written this config: " << (n_theta_bins * n_phi_bins) << "\n";
                        std::cerr << "  Total rows so far: ~" << ((current_incident + 1) * n_theta_bins * n_phi_bins) << "\n";
                        if (out.bad()) std::cerr << "  Stream state: bad bit set (I/O error)\n";
                        if (out.fail()) std::cerr << "  Stream state: fail bit set (format/extraction error)\n";
                        throw std::runtime_error("CSV output stream failed - check disk space and file permissions");
                    }
                    
                    totalSamples += (long long)cfg.integ.spp * batch;
                    totalHits += (long long)hits;
                    
                    // Progress update
                    current_incident++;
                    int progress = (int)(100 * current_incident / n_sim_incident);
                    auto now = std::chrono::high_resolution_clock::now();
                    double elapsed_sec = std::chrono::duration<double>(now - start_time).count();
                    double eta_sec = (current_incident > 0) ? 
                        (elapsed_sec / current_incident) * (n_sim_incident - current_incident) : 0.0;
                    std::cerr << "\r  Progress: " << progress << "% (" << current_incident << "/" << n_sim_incident 
                              << ") wl=" << wl_nm << "nm th_i=" << th_i << " phi_i=" << phi_i 
                              << " ETA: " << std::fixed << std::setprecision(1) << eta_sec << "s     ";
                    std::cerr.flush();  // Ensure progress is visible immediately
                }
            }
        }
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    double total_sec = std::chrono::duration<double>(end_time - start_time).count();
    std::cerr << "\n  Completed in " << std::fixed << std::setprecision(2) << total_sec << "s\n";
    
    out.close();
    
    std::cerr << "  Wrote: " << output_csv << "\n";
    std::cerr << "  Stats: " << totalHits << "/" << totalSamples << " rays hit ("
              << (100.0 * (double)totalHits / (double)totalSamples) << "%)\n";
    std::cerr << "  Max intensity: " << maxIntensity << "\n";
    
    // Print plot command
    std::cerr << "  Plot: conda run -n scat_env python " << cfg.output.plot_script 
              << " \"" << output_csv << "\"\n";
}

int main(int argc, char** argv) {
    try {
        std::string cfgPath;
        std::vector<std::string> nvrtcIncludeDirs;

        for (int i=1;i<argc;i++) {
            std::string a = argv[i];
            if (a=="--config" && i+1<argc) cfgPath = argv[++i];
            else if (a=="--optix-include" && i+1<argc) nvrtcIncludeDirs.push_back(argv[++i]);
            else if (a=="--cuda-include" && i+1<argc) nvrtcIncludeDirs.push_back(argv[++i]);
            else if (a=="--help" || a=="-h") { usage(); return 0; }
        }
        if (cfgPath.empty()) { usage(); return 1; }

        AppConfig cfg = load_config_json(cfgPath);
        
        // Base experiment directory
        std::string experiment_dir = cfg.output.output_dir;
        if (cfg.output.auto_subdir && !cfg.output.base_name.empty()) {
            experiment_dir += "/" + cfg.output.base_name;
        }
        create_directories(experiment_dir);
        std::cerr << "Experiment Directory: " << experiment_dir << "\n";
        
        // Always load single fiber distribution (baseline)
        if (cfg.paths.distribution_single_json.empty()) {
            throw std::runtime_error("Must specify paths.distribution_single_json");
        }
        Distribution dist_single = load_distribution_json(cfg.paths.distribution_single_json);
        std::string single_name = generate_sim_name(dist_single);
        
        // 1. Run Single Fiber (use single fiber symmetry flags)
        // Output: output_dir/single/mc_out/single_name.csv
        std::string single_dir = experiment_dir + "/single/mc_out";
        run_simulation(cfg, cfgPath, dist_single, single_name, single_dir, nvrtcIncludeDirs, true);

        // 2. Run Multi-Fiber (use multi fiber symmetry flags)
        if (cfg.paths.sim_multi) {
            // Check for explicitly named bundles first
            if (!cfg.paths.multi_bundles.empty()) {
                for (const auto& mb : cfg.paths.multi_bundles) {
                    std::ifstream test_file(mb.path);
                    if (test_file.good()) {
                        Distribution d = load_distribution_json(mb.path);
                        std::string sim_name = generate_sim_name(d);
                        // Output: output_dir/multi/bundle_name/mc_out/sim_name.csv
                        std::string bundle_dir = experiment_dir + "/multi/" + mb.name + "/mc_out";
                        run_simulation(cfg, cfgPath, d, sim_name, bundle_dir, nvrtcIncludeDirs, false);
                    }
                }
            }
            // Fallback/Addition: generic distribution_multi_json
            else if (!cfg.paths.distribution_multi_json.empty()) {
                std::ifstream test_file(cfg.paths.distribution_multi_json);
                if (test_file.good()) {
                    Distribution d = load_distribution_json(cfg.paths.distribution_multi_json);
                    std::string sim_name = generate_sim_name(d);
                    std::string multi_dir = experiment_dir + "/multi/mc_out"; // Generic multi with mc_out subdirectory
                    run_simulation(cfg, cfgPath, d, sim_name, multi_dir, nvrtcIncludeDirs, false);
                }
            }
        }

        // 3. Run Plies (use multi fiber symmetry flags - plies are bundles)
        if (cfg.paths.sim_plies) {
            if (cfg.paths.ply_distributions.empty()) {
                std::cerr << "Warning: sim_plies=true but no ply_distributions provided\n";
            }
            for (size_t i = 0; i < cfg.paths.ply_distributions.size(); ++i) {
                const std::string& path = cfg.paths.ply_distributions[i];
                std::ifstream test_file(path);
                if (test_file.good()) {
                    Distribution d = load_distribution_json(path);
                    std::string sim_name = generate_sim_name(d);
                    // Output: output_dir/ply/plyX/mc_out/sim_name.csv
                    // Derive ply name from index or filename? Index for now.
                    std::string ply_subdir = "ply" + std::to_string(i);
                    std::string ply_dir = experiment_dir + "/ply/" + ply_subdir + "/mc_out";
                    run_simulation(cfg, cfgPath, d, sim_name, ply_dir, nvrtcIncludeDirs, false);
                }
            }
        }

        // 4. Run Yarn (use multi fiber symmetry flags - yarn is the full bundle)
        if (cfg.paths.sim_yarn) {
            if (!cfg.paths.distribution_yarn_json.empty()) {
                std::ifstream test_file(cfg.paths.distribution_yarn_json);
                if (test_file.good()) {
                    Distribution d = load_distribution_json(cfg.paths.distribution_yarn_json);
                    std::string sim_name = generate_sim_name(d);
                    std::string yarn_dir = experiment_dir + "/yarn/mc_out";
                    run_simulation(cfg, cfgPath, d, sim_name, yarn_dir, nvrtcIncludeDirs, false);
                }
            } else {
                std::cerr << "Warning: sim_yarn=true but distribution_yarn_json not provided\n";
            }
        }
        
        std::cerr << "\n=== All simulations complete ===\n";
        
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 2;
    }
}