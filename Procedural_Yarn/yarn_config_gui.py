# -*- coding: utf-8 -*-
# Tkinter UI for procedural yarn + weave authoring/rendering (Mitsuba)
# - GPU accel via Mitsuba CUDA variants when available
# - Parallel geometry build (ThreadPoolExecutor)
# - Dedicated single render thread + global lock (fixes drjit.custom crash on second render)
# - Camera distance controls (scale / override in cm)
# - Default layout favors bigger preview pane
# - Variant selector (defaults to cuda_rgb; auto-spectral for tabular BSDF)
# - Tooltips for every control/field (material-aware on the Render tab)

# Set matplotlib backend to Agg BEFORE any matplotlib imports (including from geometry module)
# This prevents conflicts with Tkinter's event loop and threading issues
import matplotlib
matplotlib.use('Agg')

import os
import shutil
import json
import math
import queue
import threading
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Callable, Optional, Dict, Any
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, Future, as_completed

# Get the directory containing this script (Procedural_Yarn folder)
_SCRIPT_DIR = Path(__file__).parent.resolve()

import scipy.signal as signal
from scipy.fft import fft2, ifft2

import materials as MAT
import geometry
import optics


# Check if optics module has v2.0 EM field region support
try:
    from optics import (calculate_all_zones, calculate_em_field_regions, 
                        calculate_em_regions_for_diameter, EMFieldRegions)
    OPTICS_V2_AVAILABLE = True
except ImportError:
    OPTICS_V2_AVAILABLE = False
    print("Warning: optics v2.0 EM field regions not available (backwards compatible v1.0 functions will work)")

# ---- Numeric backends ----
import numpy as np
try:
    import cupy as cp
    _CUPY_AVAILABLE = True
except Exception:
    cp = None
    _CUPY_AVAILABLE = False

# ---- Mitsuba / Dr.Jit ----
import mitsuba as mi
import drjit as dr

# ---- Imaging / GUI ----
from io import BytesIO
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# -------------------- Variant helpers --------------------
RGB_VARIANTS = [
    "cuda_ad_rgb", "scalar_rgb"
]
SPECTRAL_VARIANTS = [
    "cuda_ad_spectral_polarized", "cuda_ad_spectral",
    "scalar_spectral_polarized", "scalar_spectral"
]
ALL_VARIANTS = SPECTRAL_VARIANTS + RGB_VARIANTS

def _probe_supported_variants() -> List[str]:
    supported = []
    current = ""
    try:
        current = mi.variant()
    except Exception:
        pass
    for v in ALL_VARIANTS:
        try:
            mi.set_variant(v)
            supported.append(v)
        except Exception:
            pass
    # try restore
    try:
        if current:
            mi.set_variant(current)
    except Exception:
        pass
    return supported or ["scalar_rgb"]

def _first_available(cands: List[str], supported: List[str]) -> Optional[str]:
    for v in cands:
        if v in supported:
            return v
    return None

def _ensure_variant(v: str) -> str:
    try:
        mi.set_variant(v); return v
    except Exception:
        try:
            return mi.variant()
        except Exception:
            return ""

def _is_spectral(v: str) -> bool:
    return "spectral" in (v or "")

# Default to cuda_rgb if possible (before anything else uses Mitsuba)
_supported_variants_boot = _probe_supported_variants()
_default_rgb_boot = _first_available(["cuda_rgb"] + RGB_VARIANTS, _supported_variants_boot) or _supported_variants_boot[0]
_ensure_variant(_default_rgb_boot)

# ==================== Tooltips ====================
class _Tooltip:
    def __init__(self, widget, text: str, delay_ms: int = 350):
        self.widget = widget
        self.text = text or ""
        self.delay = delay_ms
        self._id = None
        self._tip = None
        
        # Singleton/Update Check
        if hasattr(widget, '_tooltip_mgr'):
            mgr = widget._tooltip_mgr
            mgr.text = self.text
            # If currently showing, find label and update text immediately
            if mgr._tip and mgr._tip.winfo_exists():
                for child in mgr._tip.winfo_children():
                    if isinstance(child, tk.Label):
                        child.config(text=mgr.text)
            return
        
        # Attach manager
        widget._tooltip_mgr = self
        
        widget.bind("<Enter>", self._schedule, add='+')
        widget.bind("<Leave>", self._hide, add='+')
        widget.bind("<ButtonPress>", self._hide, add='+')
        widget.bind("<Destroy>", self._hide, add='+') # Safety cleanup

    def _schedule(self, _=None):
        self._unschedule()
        self._id = self.widget.after(self.delay, self._show)

    def _unschedule(self):
        if self._id is not None:
            try: self.widget.after_cancel(self._id)
            except Exception: pass
            self._id = None

    def _show(self):
        if self._tip or not self.text:
            return
        try:
            # Check if widget still exists and is mapped
            if not self.widget.winfo_exists() or not self.widget.winfo_viewable():
                return
                
            x, y, *_ = self.widget.bbox("insert")
        except Exception:
            x = y = 0
            
        try:
            x = self.widget.winfo_rootx() + 24
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 8
        except Exception:
            return # Widget probably destroyed

        tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        try:
            tw.wm_geometry(f"+{x}+{y}")
        except:
            pass
            
        lbl = tk.Label(
            tw, text=self.text, justify=tk.LEFT, relief=tk.SOLID, borderwidth=1,
            background="#ffffe0", padx=6, pady=4
        )
        lbl.pack()
        self._tip = tw

    def _hide(self, _=None):
        self._unschedule()
        if self._tip is not None:
            try: self._tip.destroy()
            except Exception: pass
            self._tip = None

# Central tooltip dictionary (every visible label/button/control string is covered)
TOOLTIPS: Dict[str, str] = {
    # Top bar
    "Global preset:": "Load a previously saved configuration across all tabs.",
    "Save ALL tabs": "Save settings from every tab to a single named preset.",
    "Array backend:": "Choose NumPy or CuPy for array ops. CuPy uses CUDA if available.",
    "Variant:": "Mitsuba renderer variant (backend + color mode). Defaults to cuda_rgb. Tabulated Spectral requires a spectral variant.",
    
    # ========== YARN TAB ==========
    "Built-in family": "Pick a starting yarn family with calibrated defaults. Each family has specific fiber count, twist, and migration parameters.",
    "Reset Yarn": "Restore the Yarn tab to defaults for the selected family.",
    # Fiber parameters
    "beta": "Distribution sharpness for fiber migration radius sampling. Higher β = fibers cluster more tightly near nominal radius. Range: 0.5-5.0.",
    "eps": "Clamping factor for migration distribution tails. Prevents extreme radius values. Range: 0.01-0.5.",
    "fiber_radius(µm)": "Individual fiber radius in micrometers. Typical: cotton 6-11μm, silk 3-7μm, polyester 5-15μm, wool 16-40μm.",
    "m(fibers/ply)": "Number of fibers per ply. More fibers = denser yarn. Typical: 20-100 for staple yarns.",
    # Ply parameters
    "eX(cm)": "Fiber ellipse semi-axis along X (cm). Controls fiber cross-section shape. eX ≈ eY for circular fibers.",
    "eY(cm)": "Fiber ellipse semi-axis along Y (cm). Controls fiber cross-section shape.",
    "Rply(cm)": "Ply radius (cm). Distance from yarn center to ply center. Auto-packed if enabled in Generation tab.",
    "alpha_ply(cm/2π)": "Ply twist pitch: axial distance per full revolution of fibers around ply axis. Lower = tighter twist.",
    "nply": "Number of plies composing the yarn. 1-ply (singles), 2-ply, 3-ply common. More plies = stronger, rounder yarn.",
    # Yarn/helix parameters
    "alpha(cm/2π)": "Yarn twist pitch: axial distance per full revolution of plies around yarn axis. Lower = tighter twist.",
    "Rmin": "Minimum migration radius factor (0-1). How close fibers can migrate to the yarn core.",
    "s": "Migration spatial frequency along the yarn (1/cm). Higher = more frequent radial oscillation of fibers.",
    "Enable Migration": "Enable fiber migration (radial movement along yarn). Essential for realistic yarn appearance.",
    # Loop parameters
    "rho_loop(1/cm)": "Expected number of fiber loops per centimeter. Loops are fibers that protrude and return.",
    "Rloop_max(cm)": "Maximum radial expansion for loops (cm). How far loops extend from yarn surface.",
    "Enable Loops": "Enable fiber loop generation. Loops add fuzziness to yarn appearance.",
    # Flyaway/hair parameters
    "rho_hair(1/cm)": "Expected number of protruding hairs (flyaways) per centimeter of yarn length.",
    "Rhair_min(cm)": "Minimum hair radius at root (cm). Starting thickness of flyaway fibers.",
    "Rhair_span(cm)": "Hair radius growth along its length (cm). Controls how much flyaways taper.",
    "zhair_span(cm)": "Hair axial span along yarn (cm). How far along the yarn axis a flyaway extends.",
    "th_hair_span(rad)": "Hair azimuthal angle span (radians). Angular spread of flyaway directions.",
    "Enable Flyaways": "Enable flyaway hair generation. Flyaways are fibers protruding from the yarn surface.",
    # Yarn action buttons
    "Generate Yarn Curves": "Build yarn geometry and write a Mitsuba linearcurve file.",
    "Load Yarn Curves": "Load a previously saved yarn curves file.",
    "Preview Yarn (Low Res)": "Fast preview: quarter resolution and fewer samples.",
    "Full Render Yarn": "High-quality render using full resolution and samples.",
    "Save Image": "Save the most recent render as a PNG.",
    "Save Yarn Curves": "Save the generated yarn curves to a file.",
    # Generation tab
    "Reset Generation": "Restore generation defaults.",
    "length_cm": "Total length of the yarn segment to synthesize (cm).",
    "steps_per_rev": "Geometry tessellation along one fiber revolution. Higher = smoother curves.",
    "seed": "Random seed for stochastic components (migration, loops, hairs).",
    "auto_pack": "If enabled, compute ply radius to pack plies just touching.",
    "pack_scale": "Multiplier on auto-packed ply radius. <1 = tighter, >1 = looser.",
    "auto_fiber_radius": "Auto-calculate fiber radius from yarn cross-section and packing fraction.",
    "packing_fraction": "Target packing density (0-1). Cotton≈0.6, tightly spun≈0.85.",
    # Camera tab
    "Reset Camera": "Restore default camera parameters.",
    "fov(deg)": "Horizontal field of view in degrees.",
    "yaw(deg)": "Camera yaw around +Z (degrees).",
    "pitch(deg)": "Camera pitch around +X (degrees).",
    "distance scale ×": "Multiplier on auto-fit camera distance.",
    "distance override (cm, 0=auto)": "Manual camera distance in cm. 0 keeps auto-fit.",
    # Environment tab
    "Reset Environment": "Restore environment defaults.",
    "Pick HDRI...": "Choose an EXR/HDR environment map.",
    "HDRI path": "Path to an environment map (.exr or .hdr).",
    "HDRI scale": "Brightness multiplier for the environment map/constant env.",
    "HDRI rotate(deg)": "Rotate environment around world Z (degrees).",
    "rot X(deg)": "Rotate HDRI around X axis (degrees).",
    "rot Y(deg)": "Rotate HDRI around Y axis (degrees).",
    "rot Z(deg)": "Rotate HDRI around Z axis (degrees).",
    "Use directional lights": "Add key/fill/rim directional lights.",
    "Show HDRI background": "If off, env lights the scene but background is black.",
    # Directional lights
    "intensity": "Light intensity (radiance multiplier).\nTypical values: Key≈1.0, Fill≈0.3-0.5, Rim≈0.0-0.5.",
    "dir_x": "Light direction X component.\nPositive = from right, Negative = from left.\nForms direction vector with Y and Z.",
    "dir_y": "Light direction Y component.\nPositive = from below, Negative = from above.\nKey light typically has negative Y.",
    "dir_z": "Light direction Z component.\nPositive = from front, Negative = from behind.\nRim light typically has positive Z.",
    # Render tab
    "Reset Render": "Restore film size/spp and current material defaults.",
    "Save Scene": "Save the current scene to a new subfolder in scenes/ with Mitsuba scene, curves, and render commands.",
    "Material": "Shading model for fibers (populated from materials.py).",
    "width(px)": "Film width (pixels).",
    "height(px)": "Film height (pixels).",
    "spp": "Samples per pixel. Higher = less noise but slower render.",
    "batch": "Render batch size. Memory usage vs speed tradeoff.",
    # Weave tab
    "Reset Weave": "Restore weave builder defaults.",
    "Use Yarn tab as base": "Use the current Yarn tab as the weave's base yarn.",
    "Base yarn preset": "Alternatively, pick a stored yarn preset to tile.",
    "Nwarp": "Number of warp yarns.",
    "Nweft": "Number of weft yarns.",
    "EPC(1/cm)": "Ends per centimeter (warp density).",
    "PPC(1/cm)": "Picks per centimeter (weft density).",
    "warp spacing ×": "Scale for warp spacing (1/PPC).",
    "weft spacing ×": "Scale for weft spacing (1/EPC).",
    "yarn amplitude ×": "Extra multiplier applied to yarn crimp amplitude.",
    "Weave": "Weave family: plain, twill, satin, or basket.",
    "twill over": "Twill: count of overs.",
    "twill under": "Twill: count of unders.",
    "twill step": "Twill step between rows.",
    "harness": "Satin: harness count.",
    "satin step": "Satin: step between rows.",
    "warp group": "Basket: warp grouping size.",
    "weft group": "Basket: weft grouping size.",
    "Auto crimp/bend": "Derive crimp amplitude and min bend radius from yarn size.",
    "crimp × yarn_r": "Crimp amplitude as multiple of yarn radius.",
    "Rmin × (2·yarn_r)": "Min bend radius as multiple of yarn diameter.",
    "crimp_amp(cm)": "Manual crimp amplitude (cm).",
    "min_bend_R(cm)": "Manual minimum bend radius (cm).",
    "Build threads": "Parallel threads used to build the weave geometry.",
    # Tileability options
    "Tileable geometry": "Enable tileable weave geometry (seamless edges for repeating patterns).",
    "Use minimal unit cell": "Use smallest repeating unit cell instead of full weave.",
    "Periodic fibers (no migration/loops/hairs)": "Disable stochastic fiber features for exact periodicity.",
    "Phase-lock twist (k turns/cell)": "Lock twist phase to k full turns per unit cell.",
    "k": "Number of full twist turns per unit cell (for phase-locked tiling).",
    "axis": "Primary tiling axis: auto (detect from pattern), warp, or weft.",
    "Disable phase jitter": "Remove random phase offsets for deterministic tiling.",
    # Weave actions
    "Build Weave Curves": "Generate a tiled weave of yarn segments.",
    "Load Weave Curves": "Load a previously saved weave curves file.",
    "Preview Weave (Low Res)": "Fast preview render of the last built weave.",
    "Full Render Weave": "High-quality render of the last built weave.",
    "Save Weave Curves": "Save the built weave curves to a file.",
    
    # ========== WAVELET/EXPORT TAB ==========
    "Z location (cm)": "Z-coordinate along yarn axis to sample cross-section (0 = start of yarn)",
    "Fiber Shape": "Cross-sectional shape of individual fibers (circular, trilobal, kidney, etc.)",
    "Shape Params": "Shape-specific parameters (e.g., trilobal amplitude, ellipse aspect ratio)",
    "Wavelet Coeffs": "Number of wavelet coefficients for shape encoding (8 typical, higher = more detail)",
    "Render Res": "Resolution for cross-section preview rendering (pixels)",
    "Relax Overlaps": "Run iterative solver to push overlapping fibers apart",
    "Merge Overlaps": "Combine overlapping fibers into single wavelet shapes (union of boundaries).",
    "Relax Iters": "Maximum iterations for overlap relaxation solver",
    "Relax Gap (μm)": "Minimum gap between fibers after relaxation (micrometers)",
    "Compression": "Compression force pushing fibers toward center (0=none, higher=tighter packing)",
    "Coherence R (μm)": "Multi-fiber coherence radius (wave optics) - fibers within this radius scatter coherently. Leave empty to auto-calculate from optics module. Single/Ply/Yarn use Fraunhofer far-field radius instead.",
    "Placement": "Where to place origin: Center (0,0), Centroid (fiber centroid), Perimeter (yarn edge)",
    "Angle (deg)": "Angle for Perimeter placement mode (degrees around yarn circumference)",
    "Detected Fiber Radius (μm):": "Average fiber radius detected from loaded yarn curves (micrometers)",
    "Export for Simulation": "Export fiber distributions for wave optics simulation (BEM/FDTD).",
    # Multi-bundle settings
    "Bundle Count": "Number of multi-fiber bundles to export. Each samples different fibers from the yarn.",
    "Bundle Mode": "How bundles are generated: 'sampled' extracts from yarn, 'statistical' generates random distributions, 'random' picks random locations.",
    "Fiber Count Range": "Min/max fibers per bundle for statistical generation.",
    "Packing Density Range": "Min/max packing density (0-1) for statistical generation. Higher = tighter packing.",
    "Rotation Variation": "Standard deviation for random fiber rotations in statistical mode (degrees).",
    "Directory Name:": "Name of export directory (will be created).",
    "Base Path:": "Base path for export.",
    "Single Fiber": "Export distribution_single.json - one fiber at origin with Fraunhofer far-field domain.",
    "Multi-Fiber (Coherence)": "Export distribution_multi.json - fibers within wave coherence radius (coherent scattering).",
    "Ply": "Export distribution_ply.json - fibers from one ply with Fraunhofer far-field domain.",
    "Yarn": "Export distribution_yarn.json (all fibers in yarn cross-section).",
    "Wavelet preset:": "Load or save wavelet-only settings (fiber shape, material, optical params).",
    
    # ----- Optical Properties (Wavelet Tab) -----
    "Material Preset": "Select a fiber material to load literature-based optical and surface properties.",
    "Load Preset": "Apply optical and surface roughness values from the selected material preset.",
    "Wavelength (nm)": "Operating wavelength for wave optics calculations (visible: 400-700nm).",
    "λ (nm)": "Simulation wavelength in nanometers (380nm=violet, 550nm=green, 700nm=red).",
    "Refractive Index:": "Birefringent refractive index: n∥ (parallel to fiber axis), n⊥ (perpendicular).",
    "Dispersion (Cauchy):": "Cauchy dispersion model: n(λ) = A + B/λ² + C/λ⁴. Describes wavelength-dependent IOR.",
    "Roughness:": "Surface roughness parameters for fiber BSDF scattering.",
    "Scattering:": "Internal scattering properties (subsurface, anisotropy).",
    "Absorption RGB:": "Per-channel absorption coefficients for RGB dye model (0=transparent, 1=opaque).",
    "η∥ (n_parallel)": "Refractive index parallel to fiber axis. Birefringent fibers: η∥ ≠ η⊥.",
    "η⊥ (n_perpendicular)": "Refractive index perpendicular to fiber axis.",
    "κ (n_imaginary)": "Extinction coefficient (imaginary part of n). Higher = more absorption.",
    "n∥": "Refractive index parallel to fiber axis (birefringent). Cotton~1.58, silk~1.59, polyester~1.73.",
    "n⊥": "Refractive index perpendicular to fiber axis. Cotton~1.53, silk~1.54, polyester~1.54.",
    "κ (absorption)": "Extinction coefficient κ (imaginary part of IOR). Higher values = more absorption.",
    "Cauchy A": "Cauchy dispersion: base refractive index. n(λ) = A + B/λ² + C/λ⁴.",
    "Cauchy B": "Cauchy dispersion: first term coefficient (μm² units).",
    "Cauchy C": "Cauchy dispersion: second term coefficient (μm⁴ units).",
    "A": "Cauchy dispersion coefficient A (base IOR). n(λ) = A + B/λ² + C/λ⁴.",
    "B (μm²)": "Cauchy dispersion coefficient B (μm² units). Controls chromatic dispersion strength.",
    "C (μm⁴)": "Cauchy dispersion coefficient C (μm⁴ units). Higher-order dispersion term.",
    "Roughness ∥": "Surface roughness along fiber axis (0-1). For anisotropic fiber BSDFs.",
    "Roughness ⊥": "Surface roughness around fiber circumference (0-1).",
    "Longitudinal": "Longitudinal roughness (along fiber axis). 0=smooth, 1=rough. Typical 0.1-0.3.",
    "Azimuthal": "Azimuthal roughness (around fiber). 0=smooth, 1=rough. Typical 0.2-0.5.",
    "RMS (nm)": "Root-mean-square surface roughness in nanometers (AFM/profilometry).",
    "Subsurface": "Subsurface scattering coefficient. Higher = more internal light diffusion.",
    "Subsurface σ": "Subsurface scattering coefficient σ. Higher values = more internal light diffusion.",
    "Anisotropy g": "Henyey-Greenstein anisotropy parameter (-1 to 1). +1=forward, -1=back, 0=isotropic.",
    
    # ----- Dye Properties (Wavelet Tab) -----
    "Dye Type": "Type of dye: reactive, disperse, acid, vat, pigment. Affects absorption model.",
    "Concentration (%)": "Weight percent of dye in fiber (0-10% typical). Higher = darker.",
    "Depth of Shade": "Depth of shade factor: 0.5=light, 1.0=standard, 2.0=dark, 4.0=very dark.",
    "Extinction ε": "Molar extinction coefficient ε [L/(mg·cm)]. Determines absorption per concentration.",
    "Peak λ (nm)": "Peak absorption wavelength - determines dominant color absorbed.",
    "Bandwidth (nm)": "FWHM of absorption band. Narrow = saturated color, wide = muted.",
    "Absorption R": "Absorption coefficient for red channel (RGB absorption model).",
    "Absorption G": "Absorption coefficient for green channel.",
    "Absorption B": "Absorption coefficient for blue channel.",
    "R": "Red channel absorption coefficient (0=transparent, 1=fully absorbing).",
    "G": "Green channel absorption coefficient (0=transparent, 1=fully absorbing).",
    "B": "Blue channel absorption coefficient (0=transparent, 1=fully absorbing).",
    "Penetration (μm)": "Dye penetration depth from surface (0 = uniform distribution).",
    
    # ----- Coating Properties (Wavelet Tab) -----
    "Coating Type": "Surface coating: sericin (silk), finish, lubricant, UV protective, or custom.",
    "Thickness (μm)": "Coating thickness in micrometers. Silk sericin: ~0.5-1.0 μm.",
    "Coverage (0-1)": "Fraction of surface covered by coating (1.0 = complete coverage).",
    "Coating IOR n": "Refractive index of the coating layer.",
    "Coating κ": "Coating absorption (extinction coefficient).",
    "Surface Roughness (nm)": "RMS roughness of coating surface in nanometers.",
    
    # ----- Surface Microstructure (Wavelet Tab) - Scale/Cuticle -----
    "Scale Pattern": "Cuticle scale pattern type (wool/hair): wave, mosaic, petal, chevron, etc. Based on Wildman taxonomy.",
    "Scale Margin": "Shape of scale edges: smooth, crenate (scalloped), rippled, dentate (toothed).",
    "Scale Distance": "Spacing between scale margins: distant, near, close. Affects apparent roughness.",
    "Scale Height (μm)": "Height of scale edge above fiber surface. Wool: ~0.5-1.2 μm.",
    "Scale Length (μm)": "Length of individual scale along fiber axis. Wool: ~5-12 μm.",
    "Scale Angle (°)": "Tilt angle of scale from fiber surface in degrees. Affects directional friction.",
    "Overlap (%)": "Overlap between adjacent scales as percentage. Higher = smoother appearance.",
    "Rq/RMS (nm)": "Root-mean-square surface roughness Rq (nm). Key parameter for wave scattering.",
    "Ra (nm)": "Arithmetic mean roughness Ra (nm). Average deviation from mean surface.",
    "Rz (nm)": "Ten-point height Rz (nm). Average of 5 highest peaks and 5 lowest valleys.",
    "Rsk": "Roughness skewness Rsk. Negative = valleys dominate, positive = peaks dominate.",
    "Rku": "Roughness kurtosis Rku. 3.0 = Gaussian. Higher = more extreme features.",
    "Corr. Length (μm)": "Lateral correlation length. Spatial scale of surface features.",
    "Fractal Dim": "Surface fractal dimension (2.0-2.5). Higher = rougher at all scales.",
    "PSD Amplitude": "Power spectral density amplitude for wave optics roughness model.",
    "PSD Exponent": "PSD power-law exponent. Controls frequency distribution of roughness.",
    
    # ----- Internal Structure (Wavelet Tab) -----
    "Enable Shape-Default Voids": "Include shape-specific internal voids (e.g., cotton lumen, hollow fibers).",
    "Void Medium IOR": "Refractive index inside voids (1.0=air, 1.33=water-filled).",
    "Enable Custom Layers": "Define custom concentric layers (core, cladding, dye zones).",
    "Layer Count": "Number of custom internal layers to define.",
    "Edit Layers...": "Open dialog to configure custom fiber layer structure.",
    
    # ----- Physical Properties (Wavelet Tab) -----
    "Density (g/cm³)": "Fiber material density. Cotton: 1.52, silk: 1.34, polyester: 1.39, wool: 1.31.",
    "Diameter (μm)": "Typical fiber diameter. Used for reference; actual size from yarn curves.",
    
    # Bottom panes
    "Preview": "Last rendered image appears here.",
    "Log": "Status and diagnostic messages.",
}

def _tip(widget, key: str, fallback: str = ""):
    _Tooltip(widget, TOOLTIPS.get(key, fallback or " "))

# ---------- Material-specific tooltips (Render tab) ----------
def _norm_label(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = s.replace("κ", "k").replace("µ", "u")
    return re.sub(r"[^0-9a-zA-Z]+", "", s).lower()

COMMON_PARAM_TIPS = {
    "alpha": "Microfacet roughness (0=mirror sharp, higher = broader).",
    "ior": "Index of refraction n (real part). Typical: glass 1.5–1.6, water 1.33.",
    "intior": "Internal IOR n of the material (inside the object/fiber).",
    "extior": "External IOR n of the medium (usually 1.0 for air).",
    "reflectance": "Linear RGB reflectance 0–1 (sRGB converted if your loader handles it).",
    "diffusereflectance": "Base (diffuse) reflectance color, linear RGB 0–1.",
    "specularreflectance": "Specular tint/scale color. Keep near neutral unless you know why.",
    "color": "Linear RGB color triple 'r,g,b' with values 0–1.",
    "albedo": "Base color/albedo, linear RGB 0–1.",
    "eta": "Conductor refractive index n (real part).",
    "k": "Conductor extinction coefficient k (imaginary part). Larger k ⇒ stronger absorption.",
    "sigmaa": "Absorption coefficient per channel (hair model). Higher ⇒ darker/shorter penetration.",
    "longitudinalroughness": "Roughness along the fiber axis (longitudinal).",
    "azimuthalroughness": "Roughness around the fiber circumference (azimuthal).",
    "scaletilt": "Small tilt/shift of scattering lobes (radians or model-specific units).",
}

MATERIAL_PARAM_TIPS = {
    "diffuse": {
        "color": "Linear RGB diffuse reflectance 0–1 (albedo).",
        "reflectance": "Linear RGB diffuse reflectance 0–1 (albedo).",
        "albedo": "Linear RGB diffuse reflectance 0–1 (albedo).",
    },
    "plastic": {
        "diffusereflectance": "Base (diffuse) reflectance color (0–1).",
        "specularreflectance": "Specular tint/scale (0–1). Usually neutral gray.",
        "alpha": "Microfacet roughness for the plastic (clearcoat) lobe.",
        "ior": "Internal IOR n of the plastic layer (e.g., 1.45–1.55).",
        "intior": "Internal IOR n of the plastic layer (e.g., 1.45–1.55).",
        "extior": "External IOR n of the medium (air≈1.0).",
    },
    "dielectric": {
        "specularreflectance": "Optional tint/scale for specular. Neutral recommended.",
        "alpha": "Microfacet roughness (0=perfect smooth).",
        "ior": "Internal IOR n of the dielectric (e.g., glass ~1.5).",
        "intior": "Internal IOR n of the dielectric (e.g., glass ~1.5).",
        "extior": "External IOR (air≈1.0).",
    },
    "metallic": {
        "specularreflectance": "Optional specular tint (neutral recommended unless stylizing).",
        "alpha": "Microfacet roughness for the metal.",
        "eta": "Metal real index n. Use with k for physically-based metals.",
        "k": "Metal extinction coefficient k (imaginary part).",
        "ior": "If a simplified IOR is exposed, treat as effective n (stylized).",
        "intior": "Internal n of the conductor variant (if present).",
        "extior": "External IOR (air≈1.0).",
    },
    "hair": {
        "sigmaa": "Per-channel absorption (σ_a). Higher ⇒ darker/more absorption inside fiber.",
        "intior": "Hair internal IOR n (typically 1.46–1.56).",
        "extior": "External IOR (air≈1.0).",
        "longitudinalroughness": "Longitudinal roughness (along fiber axis).",
        "azimuthalroughness": "Azimuthal roughness (around fiber circumference).",
        "scaletilt": "Tilt parameter—shifts lobes; small values recommended.",
    },
    # Tabulated Spectral (CSV) – fiber BSDF table
    "tabulated_spectral": {
        "csvfile": "CSV table of angle-dependent fiber scattering (one sample/row).",
        "globalgain": "Uniform multiplier applied to all lobes (quick exposure/energy).",
        "longroughr": "Longitudinal roughness for the *reflection* lobe.",
        "longroughtt": "Longitudinal roughness for the *transmit-through* lobe.",
        "azimroughr": "Azimuthal roughness for the *reflection* lobe.",
        "azimroughtt": "Azimuthal roughness for the *transmit-through* lobe.",
        "gainreflect": "Extra gain applied to reflection energy only.",
        "gaintransmit": "Extra gain applied to transmission energy only.",
        "multiscatterr": "Empirical multiple-scattering contribution for reflection (0=off).",
        "multiscattertt": "Empirical multiple-scattering contribution for transmit-through (0=off).",
        "iorbase": "Base refractive index n at reference λ.",
        "cauchyb": "Cauchy dispersion B in n(λ)=n0 + B/λ² + C/λ⁴ (λ in µm).",
        "cauchyc": "Cauchy dispersion C in n(λ)=n0 + B/λ² + C/λ⁴ (λ in µm).",
        "absorptionk": "Imaginary index κ (absorption); larger ⇒ darker/more attenuation.",
        "absorption": "Imaginary index κ (absorption); larger ⇒ darker/more attenuation.",
    },
}

def _mat_tip(widget, mat_key: str, label: str, fallback: str = ""):
    key = (mat_key or "").lower().strip()
    nlab = _norm_label(label)
    tip = MATERIAL_PARAM_TIPS.get(key, {}).get(nlab, "") or COMMON_PARAM_TIPS.get(nlab, "") or TOOLTIPS.get(label, "")
    _Tooltip(widget, tip or (fallback or " "))

# ==================== Config store ====================
class ConfigStore:
    """Tiny JSON-backed key→config store."""
    def __init__(self, filename, external_fallback: Optional[str] = None):
        self.path = Path(filename) if not isinstance(filename, Path) else filename
        self.external_fallback = Path(external_fallback) if external_fallback else None
        self.data: Dict[str, dict] = {}
        self.refresh()

    def refresh(self):
        self.data = {}
        if self.external_fallback and self.external_fallback.exists():
            try:
                ext = json.loads(self.external_fallback.read_text(encoding="utf-8"))
                if isinstance(ext, dict):
                    self.data.update(ext)
            except Exception:
                pass
        if self.path.exists():
            try:
                loc = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loc, dict):
                    self.data.update(loc)
            except Exception:
                pass

    def names(self):
        # Filter out keys starting with $ (like $schema) - these are for dev tools only
        return sorted(k for k in self.data.keys() if not k.startswith('$'))

    def get(self, name: str, default=None):
        return self.data.get(name, default)

    def save(self, name: str, cfg: dict):
        self.data[name] = cfg
        try:
            self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
            return True, f"Saved '{name}' → {self.path.resolve()}"
        except Exception as e:
            return False, f"Could not save '{name}': {e}"

# Stores (per-tab + global)
yarn_store   = ConfigStore(_SCRIPT_DIR / "configs/user_yarn_configs.json", external_fallback="/mnt/data/user_yarn_configs.json")
gen_store    = ConfigStore(_SCRIPT_DIR / "configs/user_generation_configs.json")
cam_store    = ConfigStore(_SCRIPT_DIR / "configs/user_camera_configs.json")
env_store    = ConfigStore(_SCRIPT_DIR / "configs/user_environment_configs.json")
rnd_store    = ConfigStore(_SCRIPT_DIR / "configs/user_render_configs.json")
weave_store  = ConfigStore(_SCRIPT_DIR / "configs/user_weave_configs.json")
wavelet_store = ConfigStore(_SCRIPT_DIR / "configs/user_wavelet_configs.json")
global_store = ConfigStore(_SCRIPT_DIR / "configs/user_global_configs.json")


# ==================== Built-in reference data ====================
FIBER_RADIUS_UM_DEFAULT = {
    "cotton1": 6.5, "cotton2": 7.0,
    "rayon1": 7.5, "rayon2": 7.0, "rayon3": 6.5, "rayon4": 7.5,
    "silk1": 5.0, "silk2": 5.0,
    "polyester1": 6.5,
}
um_to_cm = lambda x_um: x_um * 1e-4

TABLE_DEFAULT = {
 "cotton1":   (0.148, 0.000, -0.369, 0.80, 1.1, 0.026, 0.020, 0.038, 0.453,  75, 22.17, 33.77, 0.024, 0.020, 0.016, -0.003, 0.377),
 "cotton2":   (0.430, 0.033, -0.436, 0.95, 1.9, 0.025, 0.018, 0.033, 0.336,  37, 13.34, 19.50, 0.026, 0.021, 0.014,  0.019, 0.480),
 "rayon1":    (0.682, 0.139,  0.710, 0.85, 1.9, 0.053, 0.036, 0.051,-0.639, 150, 62.40, 52.52, 0.050, 0.041, 0.020,  0.016, 0.403),
 "rayon2":    (0.293, 0.052, -0.381, 0.85, 1.6, 0.028, 0.021, 0.029, 0.372,  80, 39.08, 50.39, 0.026, 0.018, 0.012,  0.001, 0.439),
 "rayon3":    (0.640, 0.000,  0.609, 0.95, 1.9, 0.044, 0.034, 0.042,-0.638, 143, 44.51, 38.0, 0.041, 0.008, 0.045, 0.035, 1.2),
 "rayon4":    (0.671, 0.361,  0.560, 0.70, 1.7, 0.048, 0.034, 0.045,-0.498, 122, 59.40, 65.23, 0.043, 0.038, 0.021,  0.009, 0.326),
 "silk1":     (0.462, 0.000, -0.458, 0.95, 1.8, 0.025, 0.022, 0.038, 0.526,  33, 20.32, 23.82, 0.024, 0.021, 0.014,  0.010, 0.407),
 "silk2":     (0.554, 0.405, -0.556, 0.70, 1.2, 0.031, 0.025, 0.040, 0.773,  60, 18.89, 23.09, 0.027, 0.020, 0.012,  0.008, 0.417),
 "polyester1":(0.258, 0.202, -0.379, 0.75, 1.5, 0.029, 0.021, 0.029, 0.370,  60, 35.69, 33.44, 0.027, 0.021, 0.011,  0.003, 0.356),
}

NPLY_DEFAULT = {
 "cotton1": 3, "cotton2": 3,
 "rayon1": 2, "rayon2": 2, "rayon3": 2, "rayon4": 2,
 "silk1": 3, "silk2": 3,
 "polyester1": 2,
}

PRESET_DEFAULT = {
    "cotton1":    (32.0, 18.0, -8.0),
    "cotton2":    (32.0, 18.0, -8.0),
    "rayon1":     (30.0, 20.0, -7.0),
    "rayon2":     (30.0, 20.0, -7.0),
    "rayon3":     (30.0, 22.0, -7.0),
    "rayon4":     (30.0, 22.0, -7.0),
    "silk1":      (32.0, 20.0, -8.0),
    "silk2":      (32.0, 22.0, -8.0),
    "polyester1": (30.0, 20.0, -7.0),
}

COLORS_DEFAULT = {
    "cotton1": [0.9, 0.9, 0.93],       # White/cream - matches paper C_TT
    "cotton2": [0.93, 0.53, 0.01],     # Orange - from Table 3 C_TT
    "rayon1": [0.45, 0.82, 0.95],      # Cyan/light blue - from Table 3 C_TT
    "rayon2": [0.45, 0.86, 0.95],      # Cyan/light blue - from Table 3 C_TT
    "rayon3": [0.05, 0.05, 0.05],      # Dark gray/black - from Table 3 C_TT
    "rayon4": [0.95, 0.91, 0.60],      # Yellow - from Table 3 C_TT
    "silk1": [0.73, 0.50, 0.67],       # Pink/mauve - from Table 3 C_TT
    "silk2": [0.05, 0.55, 0.70],       # Teal/cyan - from Table 3 C_TT
    "polyester1": [0.88, 0.83, 0.01],  # Yellow-green/chartreuse - from Table 3 C_TT
}

# Yarn type to textile material mapping for coherence calculations
YARN_MATERIAL_MAP = {
    "cotton1": "cotton",
    "cotton2": "cotton",
    "rayon1": "rayon",
    "rayon2": "rayon",
    "rayon3": "rayon",
    "rayon4": "rayon",
    "silk1": "silk",
    "silk2": "silk",
    "polyester1": "polyester",
}

# Yarn type to typical fiber cross-section shape mapping
YARN_SHAPE_MAP = {
    "cotton1": "kidney",        # Cotton has kidney/collapsed tube shape
    "cotton2": "kidney",
    "rayon1": "serrated_oval",  # Rayon/viscose has serrated oval
    "rayon2": "serrated_oval",
    "rayon3": "serrated_oval",
    "rayon4": "serrated_oval",
    "silk1": "rounded_triangle", # Silk has triangular cross-section
    "silk2": "rounded_triangle",
    "polyester1": "circular",   # Polyester often circular or trilobal
}

# Shape default parameters: list of (param_name, default_value, range_hint, description)
SHAPE_PARAM_DEFS = {
    "circular": [],
    "ellipse": [
        ("aspect_x", 1.5, "0.5-3.0", "Horizontal stretch factor"),
        ("aspect_y", 1.0, "0.5-3.0", "Vertical stretch factor"),
    ],
    "trilobal": [
        ("lobe_amp", 0.4, "0.2-0.6", "How pronounced the 3 lobes are"),
    ],
    "dog_bone": [
        ("waist_pinch", 0.35, "0.2-0.5", "How much the middle is pinched"),
        ("elongation", 2.2, "1.5-3.0", "Length to width ratio"),
    ],
    "square": [
        ("corner_round", 0.15, "0.0-1.0", "Corner rounding (0=sharp, 1=circular)"),
    ],
    "scalloped": [
        ("amplitude", 0.15, "0.05-0.3", "Scallop depth"),
        ("frequency", 8, "4-12", "Number of scallops"),
    ],
    "kidney": [
        ("indent_depth", 0.5, "0.3-0.6", "Depth of the kidney indent"),
        ("aspect", 2.0, "1.5-3.0", "Width/height ratio"),
        ("asymmetry", 0.1, "0.0-0.3", "Slight twist for natural look"),
    ],
    "serrated_oval": [
        ("serr_amp", 0.08, "0.05-0.15", "Serration amplitude"),
        ("frequency", 12, "8-16", "Number of serrations"),
        ("elongation", 1.1, "1.0-1.3", "Oval stretch factor"),
    ],
    "rounded_triangle": [
        ("rounding", 0.5, "0.0-1.0", "Corner rounding (0=sharp, 1=circle)"),
        ("size_var", 1.0, "0.9-1.1", "Size variation factor"),
    ],
    "polygonal": [
        ("n_sides", 6, "4-8", "Number of polygon sides"),
        ("corner_round", 0.15, "0.0-0.5", "Corner rounding"),
    ],
    "oval_with_scales": [
        ("scale_amp", 0.12, "0.05-0.2", "Scale protrusion height"),
        ("n_scales", 12, "8-20", "Number of scales"),
        ("elongation", 1.2, "1.0-1.5", "Oval stretch factor"),
    ],
    "flat_oval_convoluted": [
        ("flatness", 3.0, "2.0-5.0", "How flat (higher=flatter)"),
        ("wave_amp", 0.1, "0.05-0.15", "Edge waviness amplitude"),
        ("wave_freq", 15, "10-20", "Number of edge waves"),
    ],
    "circular_serrated": [
        ("serr_amp", 0.12, "0.08-0.2", "Serration amplitude"),
        ("frequency", 12, "8-16", "Number of serrations"),
    ],
    "lima_bean_smooth": [
        ("indent_depth", 0.25, "0.15-0.35", "Depth of kidney indent"),
        ("elongation", 1.3, "1.1-1.5", "Bean stretch factor"),
    ],
    "lima_bean_serrated": [
        ("indent_depth", 0.18, "0.1-0.25", "Depth of kidney indent"),
        ("serr_amp", 0.08, "0.05-0.12", "Serration amplitude"),
        ("serr_freq", 12, "10-16", "Number of serrations"),
    ],
    "lobular": [
        ("lobe_depth", 0.35, "0.2-0.5", "How pronounced the lobes are"),
        ("n_lobes", 4, "3-5", "Number of lobes"),
    ],
    "flat_broad": [
        ("aspect_ratio", 4.0, "3.0-6.0", "Width/height ratio (ribbon-like)"),
    ],
    "star_concertina": [
        ("point_depth", 0.35, "0.2-0.5", "How pointy the star rays"),
        ("n_points", 8, "5-12", "Number of star points"),
    ],
    "collapsed_tube": [
        ("aspect_ratio", 1.4, "1.2-2.0", "Width/height of collapsed tube"),
    ],
    "square_with_voids": [
        ("corner_round", 0.15, "0.0-1.0", "Corner rounding"),
    ],
}

# ---------- Global defaults ----------
LENGTH_CM_DEFAULT = 3.6
STEPS_PER_REV_DEFAULT = 512
SEED_DEFAULT = 1
AUTO_PACK_DEFAULT = False  # Zao Table 2 gives fitted Rply; don't override by default
PACK_SCALE_DEFAULT = 1
AUTO_FIBER_RADIUS_DEFAULT = True  # derive representative fiber radius for Table-2 presets
PACKING_FRACTION_DEFAULT = 0.88  # target area fill inside ply ellipse

WIDTH_DEFAULT = 2048
HEIGHT_DEFAULT = 360
SPP_DEFAULT = 4096
IOR_DEFAULT = 1.55
ALPHA_DEFAULT = 0.08
HDRI_DEFAULT = str(_SCRIPT_DIR / "data/hdris/studio_small_03_2k.exr")
HDRI_SCALE_DEFAULT = 1.0
HDRI_ROT_DEG_DEFAULT = 0.0
SHOW_HDRI_BG_DEFAULT = False
USE_DIR_LIGHTS_DEFAULT = True
HAIR_ROUGH_LONG_DEFAULT = 0.1
HAIR_ROUGH_AZIM_DEFAULT = 0.3
HAIR_TILT_DEG_DEFAULT = 0.0

# Camera distance defaults
DIST_SCALE_DEFAULT = 1.18     # multiplier on auto-fit distance
DIST_OVERRIDE_DEFAULT = 0.0   # 0 => disabled (use auto*scale)

BUILTIN_YARN_TYPES = list(TABLE_DEFAULT.keys())

# ==================== Accel backend helper ====================
class Accel:
    """Route ndarray ops to numpy or cupy."""
    def __init__(self, prefer='auto'):
        self.set_backend(prefer)

    def set_backend(self, prefer='auto'):
        if prefer == 'cupy' and _CUPY_AVAILABLE:
            self.xp = cp; self.name = 'CuPy'
        elif prefer == 'auto' and _CUPY_AVAILABLE:
            self.xp = cp; self.name = 'CuPy'
        else:
            self.xp = np; self.name = 'NumPy'

    def to_cpu(self, arr):
        if _CUPY_AVAILABLE and isinstance(arr, cp.ndarray):
            return cp.asnumpy(arr)
        return arr

    def as_xp(self, arr):
        if self.xp is np:
            if isinstance(arr, np.ndarray): return arr
            if _CUPY_AVAILABLE and isinstance(arr, cp.ndarray): return cp.asnumpy(arr)
            return np.asarray(arr)
        else:
            if isinstance(arr, self.xp.ndarray): return arr
            return self.xp.asarray(arr)

ACCEL = Accel('auto')

# ==================== BSDF helpers (kept for simple materials) ====================
def _rgb_to_sigma_a(color_rgb):
    beta_m = 0.3
    denom = 5.969 - 1.685 * beta_m + 0.653 * beta_m * beta_m
    return [(math.log(max(r, 1e-4)) / denom) ** 2 for r in color_rgb]

def hair_bsdf(color_rgb, long_rough, azim_rough, tilt_deg):
    return {"type": "hair", "int_ior": IOR_DEFAULT, "ext_ior": 1.0,
            "sigma_a": {"type": "rgb", "value": _rgb_to_sigma_a(color_rgb)},
            "longitudinal_roughness": float(long_rough),
            "azimuthal_roughness": float(azim_rough),
            "scale_tilt": float(tilt_deg)}

def diffuse_bsdf(color_rgb):
    return {"type": "diffuse", "reflectance": {"type": "rgb", "value": color_rgb}}

def metallic_bsdf(color_rgb, alpha, ior):
    return {"type": "roughconductor", "specular_reflectance": {"type": "rgb", "value": color_rgb},
            "alpha": float(alpha), "int_ior": float(ior), "ext_ior": 1.0}

def dielectric_bsdf(color_rgb, alpha, ior):
    return {"type": "roughdielectric", "specular_reflectance": {"type": "rgb", "value": color_rgb},
            "alpha": float(alpha), "int_ior": float(ior), "ext_ior": 1.0}

def plastic_bsdf(color_rgb, alpha, ior):
    return {"type": "plastic", "diffuse_reflectance": {"type": "rgb", "value": color_rgb},
            "specular_reflectance": {"type": "rgb", "value": [0.04, 0.04, 0.04]},
            "alpha": float(alpha), "int_ior": float(ior), "ext_ior": 1.0}

# ==================== Yarn core ====================
@dataclass
class YarnParams:
    yarn: str
    beta: float
    eps: float
    alpha: float         # fiber pitch (cm per 2π)
    Rmin: float
    s: float
    eX: float
    eY: float
    Rply: float
    alpha_ply: float
    m: int
    nply: int
    r_fiber_cm: float
    rho_loop: float
    rho_hair: float
    Rloop_max: float
    Rhair_min: float
    Rhair_span: float
    zhair_span: float
    th_hair_span: float
    enable_loops: bool = True
    enable_hairs: bool = True
    enable_migration: bool = True

class YarnEngine:
    @staticmethod
    def p_R(R, eps, beta):
        return (1.0 - 2.0*eps) * (math.exp(-math.exp(R)) / (math.e - 1.0))**beta + eps

    @staticmethod
    def sample_R(beta, eps, n, rng):
        out = []
        while len(out) < n:
            x = rng.uniform(-1, 1); y = rng.uniform(-1, 1)
            if x*x + y*y >= 1.0:
                continue
            R = math.sqrt(x*x + y*y)
            if rng.uniform() < YarnEngine.p_R(R, eps, beta):
                out.append(R)
        return np.asarray(out, dtype=np.float32)

    @staticmethod
    def helix_u(z, pitch_cm):
        return (2.0 * math.pi / pitch_cm) * z

    @staticmethod
    def migration_radius(Ri, Rmin, s, z, alpha, theta0_mig, Rmax=1.0):
        arg = (s * 2.0 * math.pi / alpha) * z + theta0_mig
        R = Rmin * Ri + 0.5 * (Rmax - Rmin) * Ri * (np.cos(arg) + 1.0)
        return np.clip(R, Rmin * Ri, Rmax * Ri)

    @staticmethod
    def ply_center(z, Rply, alpha_ply, phase):
        u = (2.0 * math.pi / alpha_ply) * z + phase
        return np.stack([z, Rply*np.cos(u), Rply*np.sin(u)], axis=-1)

    @staticmethod
    def tangent_frames(z, alpha_ply, Rply, phase):
        u = (2.0 * math.pi / alpha_ply) * z + phase
        Nx = np.zeros_like(z); Ny = np.cos(u); Nz = np.sin(u)
        N = np.stack([Nx, Ny, Nz], axis=-1)
        B = np.stack([Nx, -np.sin(u), np.cos(u)], axis=-1)
        N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9
        B /= np.linalg.norm(B, axis=-1, keepdims=True) + 1e-9
        return N, B

    @staticmethod
    def linearcurve_write(path: Path, curves, ply_assignments=None):
        """Write curves to linearcurve format and optionally save ply metadata.
        
        Args:
            path: Output path for .curves file
            curves: List of curve arrays
            ply_assignments: Optional array of ply indices for each curve (-1 = flyaway)
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for V in curves:
                for x,y,z,r in V:
                    f.write(f"{x:.9g} {y:.9g} {z:.9g} {r:.9g}\n")
                f.write("\n")
        
        # Save ply metadata alongside curves file
        if ply_assignments is not None:
            meta_path = Path(str(path) + ".meta.json")
            ply_arr = ply_assignments.tolist() if hasattr(ply_assignments, 'tolist') else list(ply_assignments)
            n_plies = max(ply_arr) + 1 if ply_arr and max(ply_arr) >= 0 else 1
            meta = {
                "n_curves": len(curves),
                "n_plies": n_plies,
                "ply_assignments": ply_arr,
            }
            with open(meta_path, 'w') as f:
                json.dump(meta, f, indent=2)

    @staticmethod
    def split_curves_by_ply(curves_path: Path) -> dict:
        """Split curves into separate files by ply assignment.
        
        Reads the curves file and its .meta.json, splits curves by ply,
        writes separate .curves files for each ply into a temp directory.
        
        Args:
            curves_path: Path to the main .curves file
            
        Returns:
            dict mapping ply_idx -> Path to the temp curves file for that ply.
            ply_idx -1 means flyaway fibers.
            Returns empty dict if no metadata is available.
        """
        meta_path = Path(str(curves_path) + ".meta.json")
        if not meta_path.exists():
            return {}
        
        with open(meta_path, 'r') as f:
            meta = json.load(f)
        
        ply_assignments = meta.get("ply_assignments", [])
        if not ply_assignments:
            return {}
        
        # Read all curves
        curves = []
        with open(curves_path, 'r') as f:
            current_curve = []
            for line in f:
                line = line.strip()
                if not line:
                    if current_curve:
                        curves.append(current_curve)
                        current_curve = []
                else:
                    parts = line.split()
                    if len(parts) >= 4:
                        current_curve.append([float(x) for x in parts[:4]])
            if current_curve:
                curves.append(current_curve)
        
        if len(curves) != len(ply_assignments):
            print(f"[split_curves_by_ply] Warning: curve count {len(curves)} != assignment count {len(ply_assignments)}")
            return {}
        
        # Group curves by ply
        ply_curves = {}
        for i, ply_idx in enumerate(ply_assignments):
            if ply_idx not in ply_curves:
                ply_curves[ply_idx] = []
            ply_curves[ply_idx].append(curves[i])
        
        # Write to temp files
        temp_dir = curves_path.parent / "temp_ply_split"
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        result = {}
        for ply_idx, curves_list in ply_curves.items():
            ply_name = "flyaway" if ply_idx == -1 else f"ply{ply_idx}"
            temp_path = temp_dir / f"{curves_path.stem}_{ply_name}.curves"
            with open(temp_path, 'w') as f:
                for curve in curves_list:
                    for x, y, z, r in curve:
                        f.write(f"{x:.9g} {y:.9g} {z:.9g} {r:.9g}\n")
                    f.write("\n")
            result[ply_idx] = temp_path
        
        return result

    @staticmethod
    def make_yarn(y: YarnParams, length_cm=LENGTH_CM_DEFAULT, steps_per_rev=STEPS_PER_REV_DEFAULT,
                  seed=SEED_DEFAULT, auto_pack=AUTO_PACK_DEFAULT, pack_scale=PACK_SCALE_DEFAULT,
                  auto_fiber_radius=AUTO_FIBER_RADIUS_DEFAULT, packing_fraction=PACKING_FRACTION_DEFAULT,
                  rng=None):
        rng = rng or np.random.default_rng(seed)
        turns = max(1.0, abs(length_cm / (y.alpha if abs(y.alpha) > 1e-6 else 0.4)))
        n_seg = max(96, int(steps_per_rev * turns))
        z = np.linspace(0.0, length_cm, n_seg).astype(np.float32)
        length_cm = z[-1] - z[0]

        Rply_use = y.Rply
        if auto_pack:
            r_ply = max(y.eX, y.eY)
            # For single ply (nply=1), plies should be at center (Rply=0)
            # For multiple plies, compute tangent circle radius
            if y.nply == 1:
                Rply_use = 0.0
            else:
                R_tangent = r_ply / math.sin(math.pi / y.nply)
                Rply_use = pack_scale * R_tangent


        # ---- Zao et al. ply regime ----
        # Per Zhao et al. 2016 Table 2 and Figure 15:
        # 
        # CRITICAL INSIGHT: In Figure 15(b), ALL yarn types appear as COHESIVE yarns,
        # NOT as separated twisted ropes. The "n-ply" designation describes the fiber
        # generation structure (statistical groupings), not physical separation.
        # The plies heavily overlap spatially - Rply positions ply CENTERS, but fibers
        # extend via eX/eY which typically equals or exceeds Rply, causing full overlap.
        #
        # Per-material behavior based on Figure 15(b) visual inspection:
        # - Cotton (3-ply): Fuzzy, no visible ply structure -> Rply_geom = 0
        # - Rayon (2-ply): Cohesive yarn, slight internal structure -> minimal Rply_geom
        # - Silk (3-ply): Cohesive with some ply hints -> minimal Rply_geom  
        # - Polyester (2-ply): Cohesive, similar to rayon -> minimal Rply_geom
        #
        yarn_key = (y.yarn or "").lower().strip()
        
        if y.nply <= 1:
            # Single ply - no separation needed
            Rply_geom = 0.0
        elif yarn_key in ("cotton1", "cotton2") or yarn_key.startswith("cotton"):
            # Cotton: Very fuzzy appearance, plies completely intertwined
            # Figure 15 shows no visible ply separation at all
            Rply_geom = 0.0
        elif yarn_key.startswith("rayon"):
            # Rayon: Figure 15 shows cohesive yarn with subtle internal texture
            # NOT separate ropes - plies almost completely overlap
            # Small non-zero value creates statistical variation without visual separation
            Rply_geom = float(Rply_use) * 0.15
        elif yarn_key.startswith("polyester"):
            # Polyester: Very similar to rayon in Figure 15 - cohesive appearance
            Rply_geom = float(Rply_use) * 0.15
        elif yarn_key.startswith("silk"):
            # Silk: Slightly more ply definition than cotton, but still cohesive
            # 3-ply silk shows some helical structure but plies overlap
            Rply_geom = float(Rply_use) * 0.20
        else:
            # Unknown yarn type - default to minimal separation
            Rply_geom = float(Rply_use) * 0.15

        # ---- Zao et al. style "representative fibers" radius ----
        # Table 2 reports m(fibers/ply) but does not list per-filament radius. In the paper,
        # those fibers are effectively *representative bundles* inside the measured ply cross-section.
        # To match their visual density, optionally derive a radius that achieves a target packing fraction
        # inside the ply ellipse (eX,eY).
        # Base filament radius comes from UI in micrometers; convert to centimeters.
        r_fiber_cm_use = float(y.r_fiber_cm)
        if auto_fiber_radius and y.m > 0:
            # Auto-calculate fiber radius from ply cross-section and packing fraction
            # Assume eX/eY are ply ellipse semi-axes (cm)
            area_ellipse = math.pi * max(1e-12, float(y.eX)) * max(1e-12, float(y.eY))
            area_target = float(packing_fraction) * area_ellipse
            area_per_fiber = area_target / float(y.m)
            r_fiber_cm_use = math.sqrt(max(1e-18, area_per_fiber / math.pi))


        curves = []
        ply_assignments = []  # Track ply index for each curve (-1 = flyaway)
        
        for j in range(y.nply):
            phase_ply = 2.0 * math.pi * (j / y.nply)
            C = YarnEngine.ply_center(z, Rply_geom, y.alpha_ply, phase_ply)
            N, B = YarnEngine.tangent_frames(z, y.alpha_ply, Rply_geom, phase_ply)

            theta0 = rng.uniform(0, 2*math.pi, size=y.m).astype(np.float32)
            theta0_mig = rng.uniform(0, 2*math.pi, size=y.m).astype(np.float32)
            Ri     = YarnEngine.sample_R(y.beta, y.eps, y.m, rng)

            ply_core_curves = []
            for k in range(y.m):
                u_f = YarnEngine.helix_u(z, y.alpha) + theta0[k]
                if y.enable_migration:
                    Rm  = YarnEngine.migration_radius(Ri[k], y.Rmin, y.s, z, y.alpha, theta0_mig[k])
                else:
                    Rm = Ri[k] # Constant radius if migration disabled
                off = (y.eX * np.cos(u_f))[...,None]*N + (y.eY * np.sin(u_f))[...,None]*B
                P   = C + (Rm[...,None] * off)
                r   = np.full((P.shape[0],1), r_fiber_cm_use, dtype=np.float32)
                ply_core_curves.append(np.concatenate([P, r], axis=1))

            # Loops - flyaway fibers from this ply
            if y.enable_loops:
                num_loops = rng.poisson(y.rho_loop * length_cm)
                period_z = abs(y.alpha) / y.s if y.s > 0 else length_cm
                for _ in range(num_loops):
                    k = rng.integers(0, y.m)
                    th_mig = theta0_mig[k]
                    offset = - th_mig * y.alpha / (y.s * 2 * math.pi) if y.s != 0 else 0.0
                    num_periods_approx = length_cm / max(1e-8, period_z) + 1
                    k_period = rng.integers(0, max(1, int(num_periods_approx)))
                    z_peak = offset + k_period * period_z
                    if z_peak < 0 or z_peak > length_cm: continue
                    z_min = z_peak - 0.5 * period_z
                    z_max = z_peak + 0.5 * period_z
                    indices = np.where((z >= z_min) & (z <= z_max))[0]
                    if len(indices) < 2: continue

                    donor = ply_core_curves[k]
                    seg_P = donor[indices, :3]
                    seg_C = C[indices]
                    idx_peak = indices[np.argmin(np.abs(z[indices] - z_peak))]
                    current_rad = np.linalg.norm(donor[idx_peak, :3] - C[idx_peak])
                    if current_rad < 1e-6: continue
                    factor = y.Rloop_max / current_rad

                    t = (z[indices] - z_min) / max(1e-8, (z_max - z_min))
                    window = 0.5 * (1.0 - np.cos(np.clip(t, 0.0, 1.0) * np.pi))
                    window = window[..., None]
                    loop_P = seg_C + (1.0 + (factor - 1.0) * window) * (seg_P - seg_C)
                    loop_r = np.full((loop_P.shape[0], 1), r_fiber_cm_use, dtype=np.float32)
                    curves.append(np.concatenate([loop_P, loop_r], axis=1))
                    ply_assignments.append(-1)  # Flyaway

            # Hairs - flyaway fibers that stick out randomly, NOT following ply twist
            if y.enable_hairs:
                num_hairs = rng.poisson(y.rho_hair * length_cm)
                for _ in range(num_hairs):
                    # Starting point along yarn
                    z_start = rng.uniform(0, length_cm)
                    
                    # Random outward direction in world Y-Z plane (perpendicular to yarn axis X)
                    out_angle = rng.uniform(0, 2 * math.pi)
                    out_dir = np.array([0.0, np.cos(out_angle), np.sin(out_angle)], dtype=np.float32)
                    
                    # Random tilt: how much the hair bends along vs perpendicular to yarn
                    # Negative tilt = hair points backward, positive = forward
                    z_tilt = rng.uniform(-0.4, 0.4)  # slight random tilt along yarn axis
                    
                    # Hair length and curvature randomization
                    hair_length = abs(y.Rhair_span) * rng.uniform(0.6, 1.4)  # vary length
                    curvature = rng.uniform(-0.3, 0.3)  # random bend
                    
                    # Number of segments
                    n_hair_seg = max(6, int(hair_length * 200))
                    t_h = np.linspace(0.0, 1.0, n_hair_seg).astype(np.float32)
                    
                    # Get attachment point on ply surface
                    C_start = YarnEngine.ply_center(np.array([z_start]), Rply_geom, y.alpha_ply, phase_ply)[0]
                    N_start, B_start = YarnEngine.tangent_frames(np.array([z_start]), y.alpha_ply, Rply_geom, phase_ply)
                    attach_theta = rng.uniform(0, 2 * math.pi)
                    attach_offset = np.cos(attach_theta) * N_start[0] + np.sin(attach_theta) * B_start[0]
                    attach_point = C_start + y.Rhair_min * attach_offset
                    
                    # Build hair curve - starts at attachment, goes outward in world space
                    P_h = np.zeros((n_hair_seg, 3), dtype=np.float32)
                    for i, t in enumerate(t_h):
                        # Radial distance increases along hair
                        r = y.Rhair_min + hair_length * t
                        # Slight bend/curvature 
                        bend = curvature * t * t  
                        # Position: attachment + outward + tilt + bend
                        P_h[i] = attach_point + (r - y.Rhair_min) * out_dir
                        P_h[i, 0] += z_tilt * hair_length * t + y.zhair_span * t  # X is yarn axis
                        P_h[i, 1] += bend * 0.02  # slight Y bend
                        P_h[i, 2] += bend * 0.02 * rng.choice([-1, 1])  # slight Z bend
                    
                    # Clip to valid range
                    valid = (P_h[:, 0] >= -0.01) & (P_h[:, 0] <= length_cm + 0.01)
                    if np.sum(valid) < 2:
                        continue
                    P_h = P_h[valid]
                    
                    r_h_col = np.full((P_h.shape[0], 1), r_fiber_cm_use, dtype=np.float32)
                    curves.append(np.concatenate([P_h, r_h_col], axis=1))
                    ply_assignments.append(-1)  # Flyaway hair

            # Add core fibers for this ply
            for core_curve in ply_core_curves:
                curves.append(core_curve)
                ply_assignments.append(j)  # Assign to current ply

        center_offset = np.array([[length_cm * 0.5, 0, 0]], dtype=np.float32)
        for i in range(len(curves)):
            curves[i][:, :3] -= center_offset
        
        # Return curves and ply assignments as tuple
        return curves, np.array(ply_assignments, dtype=np.int32)

# ==================== Rendering helpers ====================
def parse_aabb(curves_path):
    mn = np.array([np.inf]*3, float); mx = -mn
    with open(curves_path, "r", encoding="utf-8", errors="ignore") as f:
        for s in f:
            s = s.strip()
            if not s: continue
            x,y,z,r = map(float, s.split())
            p = np.array([x,y,z], float)
            mn = np.minimum(mn, p); mx = np.maximum(mx, p)
    c = 0.5*(mn+mx); h = 0.5*(mx-mn)
    return c, h

def yaw_pitch_forward(yaw, pitch):
    f = np.array([0.0,-1.0,0.0], float)
    y = math.radians(yaw); p = math.radians(pitch)
    Rz = np.array([[math.cos(y), -math.sin(y), 0],
                   [math.sin(y), math.cos(y), 0],
                   [0, 0, 1]], float)
    Rx = np.array([[1, 0, 0],
                   [0, math.cos(p), -math.sin(p)],
                   [0, math.sin(p), math.cos(p)]], float)
    return (Rx @ (Rz @ f)) / np.linalg.norm(Rx @ (Rz @ f))

def dominant_axis(half):
    i = int(np.argmax(np.abs(half)))
    return np.array([1,0,0]) if i==0 else (np.array([0,1,0]) if i==1 else np.array([0,0,1]))

def level_up(forward, yarn_axis):
    f = forward / np.linalg.norm(forward); a = yarn_axis / np.linalg.norm(yarn_axis)
    a_proj = a - np.dot(a, f) * f
    if np.linalg.norm(a_proj) < 1e-8:
        return np.array([0,0,1], float)
    right = a_proj / np.linalg.norm(a_proj)
    return np.cross(f, right) / np.linalg.norm(np.cross(f, right))

def fit_distance(center, half, fov_x_deg, aspect, f, up):
    f = f / np.linalg.norm(f); up = up / np.linalg.norm(up); right = np.cross(up, f) / np.linalg.norm(np.cross(up, f))
    hx, hy, hz = map(float, half)
    hw = np.abs(right) @ np.array([hx, hy, hz]); hh = np.abs(up) @ np.array([hx, hy, hz])
    fx = math.radians(fov_x_deg)
    fy = 2.0 * math.atan(math.tan(0.5 * fx) / max(1e-6, aspect))
    return max(hw / max(1e-6, math.tan(0.5 * fx)),
               hh / max(1e-6, math.tan(0.5 * fy)))

def sensor_for(curves_path, fov, yaw, pitch, width, height, spp,
               dist_scale=DIST_SCALE_DEFAULT, dist_override_cm=DIST_OVERRIDE_DEFAULT):
    c, h = parse_aabb(curves_path)
    fwd = yaw_pitch_forward(yaw, pitch)
    up = level_up(fwd, dominant_axis(h))
    aspect = width / float(height)
    base_dist = fit_distance(c, h, fov, aspect, fwd, up)
    dist = base_dist * float(dist_scale)
    if dist_override_cm and float(dist_override_cm) > 0.0:
        dist = float(dist_override_cm)
    origin = (c - dist * fwd) + np.array([0, 0, 0.05 * float(h[2])])
    return {
        "type": "perspective",
        "fov_axis": "x",
        "fov": float(fov),
        "to_world": mi.ScalarTransform4f.look_at(
            origin=list(map(float, origin)),
            target=list(map(float, c)),
            up=list(map(float, up))
        ),
        "film": {"type": "hdrfilm", "width": width, "height": height,
                 "pixel_format": "rgb", "component_format": "float32",
                 "rfilter": {"type": "gaussian", "stddev": 0.7}, "sample_border": True},
        "sampler": {"type": "independent", "sample_count": int(spp)}
    }

def env_to_world(rot_x=0.0, rot_y=0.0, rot_z=0.0):
    """Build HDRI rotation transform. Rotations applied in order: X, Y, Z (degrees)."""
    try:
        # Start with no rotation, apply each axis if non-zero
        # Apply rotations in X, Y, Z order by chaining transforms
        t = None
        if rot_x != 0.0:
            t = mi.ScalarTransform4f.rotate([1, 0, 0], float(rot_x))
        if rot_y != 0.0:
            r = mi.ScalarTransform4f.rotate([0, 1, 0], float(rot_y))
            t = (t @ r) if t is not None else r
        if rot_z != 0.0:
            r = mi.ScalarTransform4f.rotate([0, 0, 1], float(rot_z))
            t = (t @ r) if t is not None else r
        # If no rotations applied, return a zero-angle rotation (identity)
        return t if t is not None else mi.ScalarTransform4f.rotate([0, 0, 1], 0.0)
    except Exception:
        return mi.ScalarTransform4f.rotate([0, 0, 1], 0.0)

def _variant_spw():
    try:
        v = mi.variant()
    except Exception:
        v = ""
    return 4 if "cuda" in v else 1

def scene_dict(curves_path, bsdf_dict, hdri, hdri_scale, use_dir_lights, show_hdri_bg, 
               hdri_rot_x, hdri_rot_y, hdri_rot_z,
               fov, yaw, pitch, width, height, spp, dist_scale, dist_override_cm,
               key_intensity=9.0, key_dir_x=-0.3, key_dir_y=-1.0, key_dir_z=-0.12,
               fill_intensity=2.0, fill_dir_x=0.6, fill_dir_y=1.0, fill_dir_z=0.18,
               rim_intensity=1.2, rim_dir_x=1.0, rim_dir_y=-0.25, rim_dir_z=0.30):
    import sys
    spw = _variant_spw()
    original_spp = spp
    spp = int(max(1, spp))
    if spp % spw != 0:
        spp = ((spp + spw - 1) // spw) * spw
        print(f"[scene_dict] Aligned spp from {original_spp} to {spp} (spw={spw})", flush=True)
        sys.stdout.flush()
    else:
        print(f"[scene_dict] spp={spp} already aligned to spw={spw}", flush=True)
        sys.stdout.flush()

    sensor = sensor_for(curves_path, fov, yaw, pitch, int(width), int(height), int(spp),
                        dist_scale=dist_scale, dist_override_cm=dist_override_cm)
    if isinstance(sensor.get("sampler"), dict):
        sensor["sampler"]["sample_count"] = int(spp)
        print(f"[scene_dict] Set sampler sample_count to {spp}", flush=True)
        sys.stdout.flush()

    # Resolve HDRI path - try as-is first, then relative to script dir
    hdri_path = Path(hdri)
    if not hdri_path.is_absolute() and not hdri_path.exists():
        hdri_path = _SCRIPT_DIR / hdri
    
    env = ({"type": "envmap",
            "filename": str(hdri_path),
            "scale": float(hdri_scale),
            "to_world": env_to_world(hdri_rot_x, hdri_rot_y, hdri_rot_z)}
           if hdri_path.exists() else
           {"type": "constant", "radiance": {"type": "rgb", "value": [0.7, 0.7, 0.7]}})

    sc = {
        "type": "scene",
        "integrator": {
            "type": "path",
            "max_depth": 10,
            "rr_depth": 5,
            "hide_emitters": (not show_hdri_bg)
        },
        "sensor": sensor,
        "env": env,
        "curves": {"type": "linearcurve", "filename": str(curves_path), "bsdf": bsdf_dict}
    }

    if use_dir_lights:
        sc.update({
            "key":  {"type": "directional", "direction": [key_dir_x, key_dir_y, key_dir_z],
                     "irradiance": {"type": "rgb", "value": [key_intensity, key_intensity, key_intensity]}},
            "fill": {"type": "directional", "direction": [fill_dir_x, fill_dir_y, fill_dir_z],
                     "irradiance": {"type": "rgb", "value": [fill_intensity, fill_intensity, fill_intensity]}},
            "rim":  {"type": "directional", "direction": [rim_dir_x, rim_dir_y, rim_dir_z],
                     "irradiance": {"type": "rgb", "value": [rim_intensity, rim_intensity, rim_intensity]}}
        })

    return sc


def hex_to_rgb(hex_color: str) -> list:
    """Convert hex color string to RGB list with values 0-1.
    
    Args:
        hex_color: Color string like '#E57373' or 'E57373'
        
    Returns:
        List of [r, g, b] with values 0.0-1.0
    """
    hex_color = hex_color.lstrip('#')
    if len(hex_color) != 6:
        return [0.75, 0.75, 0.75]  # default gray
    try:
        r = int(hex_color[0:2], 16) / 255.0
        g = int(hex_color[2:4], 16) / 255.0
        b = int(hex_color[4:6], 16) / 255.0
        return [r, g, b]
    except ValueError:
        return [0.75, 0.75, 0.75]


def scene_dict_ply_colors(ply_curves_paths: dict, ply_colors: dict,
                          hdri, hdri_scale, use_dir_lights, show_hdri_bg,
                          hdri_rot_x, hdri_rot_y, hdri_rot_z,
                          fov, yaw, pitch, width, height, spp, dist_scale, dist_override_cm,
                          key_intensity=9.0, key_dir_x=-0.3, key_dir_y=-1.0, key_dir_z=-0.12,
                          fill_intensity=2.0, fill_dir_x=0.6, fill_dir_y=1.0, fill_dir_z=0.18,
                          rim_intensity=1.2, rim_dir_x=1.0, rim_dir_y=-0.25, rim_dir_z=0.30):
    """Build a scene dict with multiple curve objects, each colored by ply.
    
    Args:
        ply_curves_paths: Dict mapping ply_idx -> Path to curves file
        ply_colors: Dict mapping ply_idx -> hex color string (e.g., '#E57373')
        (remaining args same as scene_dict)
        
    Returns:
        Mitsuba scene dict with multiple curve objects
    """
    import sys
    spw = _variant_spw()
    original_spp = spp
    spp = int(max(1, spp))
    if spp % spw != 0:
        spp = ((spp + spw - 1) // spw) * spw
        print(f"[scene_dict_ply_colors] Aligned spp from {original_spp} to {spp} (spw={spw})", flush=True)
        sys.stdout.flush()

    # Use first curves path for sensor positioning (they all come from same yarn)
    first_path = next(iter(ply_curves_paths.values()))
    sensor = sensor_for(first_path, fov, yaw, pitch, int(width), int(height), int(spp),
                        dist_scale=dist_scale, dist_override_cm=dist_override_cm)
    if isinstance(sensor.get("sampler"), dict):
        sensor["sampler"]["sample_count"] = int(spp)

    # Resolve HDRI path
    hdri_path = Path(hdri)
    if not hdri_path.is_absolute() and not hdri_path.exists():
        hdri_path = _SCRIPT_DIR / hdri
    
    env = ({"type": "envmap",
            "filename": str(hdri_path),
            "scale": float(hdri_scale),
            "to_world": env_to_world(hdri_rot_x, hdri_rot_y, hdri_rot_z)}
           if hdri_path.exists() else
           {"type": "constant", "radiance": {"type": "rgb", "value": [0.7, 0.7, 0.7]}})

    sc = {
        "type": "scene",
        "integrator": {
            "type": "path",
            "max_depth": 10,
            "rr_depth": 5,
            "hide_emitters": (not show_hdri_bg)
        },
        "sensor": sensor,
        "env": env,
    }
    
    # Default ply colors if not provided
    default_colors = {
        -1: '#9E9E9E',  # Flyaway - gray
        0: '#E57373',   # Ply 0 - coral/salmon
        1: '#64B5F6',   # Ply 1 - light blue
        2: '#81C784',   # Ply 2 - light green
        3: '#FFD54F',   # Ply 3 - amber
        4: '#BA68C8',   # Ply 4 - purple
        5: '#4DD0E1',   # Ply 5 - cyan
    }
    
    # Add each ply's curves with its own colored diffuse BSDF
    for ply_idx, curves_path in sorted(ply_curves_paths.items()):
        hex_color = (ply_colors or {}).get(ply_idx, default_colors.get(ply_idx, '#808080'))
        rgb = hex_to_rgb(hex_color)
        
        ply_name = "flyaway" if ply_idx == -1 else f"ply{ply_idx}"
        sc[f"curves_{ply_name}"] = {
            "type": "linearcurve",
            "filename": str(curves_path),
            "bsdf": {
                "type": "diffuse",
                "reflectance": {"type": "rgb", "value": rgb}
            }
        }

    if use_dir_lights:
        sc.update({
            "key":  {"type": "directional", "direction": [key_dir_x, key_dir_y, key_dir_z],
                     "irradiance": {"type": "rgb", "value": [key_intensity, key_intensity, key_intensity]}},
            "fill": {"type": "directional", "direction": [fill_dir_x, fill_dir_y, fill_dir_z],
                     "irradiance": {"type": "rgb", "value": [fill_intensity, fill_intensity, fill_intensity]}},
            "rim":  {"type": "directional", "direction": [rim_dir_x, rim_dir_y, rim_dir_z],
                     "irradiance": {"type": "rgb", "value": [rim_intensity, rim_intensity, rim_intensity]}}
        })

    return sc

# ==================== Weave helpers (RMF, crimp, patterns) ====================
@dataclass
class BaseYarn:
    curves: List[np.ndarray]
    length_cm: float

# --- NEW: analytic/numeric helpers for tileability ---
def approx_cell_arclen(period_cm: float, A_cm: float) -> float:
    """
    Small-amplitude arc length approximation for y(x) ≈ A sin(2πx/L):
        S ≈ L * (1 + π^2 A^2 / L^2)
    """
    L = max(1e-9, float(period_cm))
    A = float(A_cm)
    return L * (1.0 + (math.pi * A / L) ** 2)

def minimal_counts_for_family(family: str, params: dict) -> Tuple[int, int]:
    """
    Minimal unit-cell yarn counts for exact weave periodicity.
    We keep it conservative:
      - plain:   2 x 2
      - basket:  2*warp_group x 2*weft_group  (safe)
      - twill:   (o+u) x (o+u)
      - satin:   h x h
    """
    fam = (family or "plain").lower()
    if fam == "plain":
        return 2, 2
    if fam == "basket":
        w = max(1, int(params.get("basket_w", 2)))
        f = max(1, int(params.get("basket_f", 2)))
        return 2*w, 2*f
    if fam == "twill":
        o = max(1, int(params.get("twill_o", 2)))
        u = max(1, int(params.get("twill_u", 2)))
        p = o + u
        return p, p
    if fam == "satin":
        h = max(5, int(params.get("satin_h", 5)))
        return h, h
    return 2, 2

def rmf_double_reflection(P: np.ndarray):
    P = np.asarray(P, np.float32)
    N = len(P)
    T = np.zeros((N,3), np.float32)
    Nf = np.zeros((N,3), np.float32)
    Bf = np.zeros((N,3), np.float32)
    d = np.diff(P, axis=0); L = np.linalg.norm(d, axis=1) + 1e-12
    T[:-1] = d / L[:,None]; T[-1] = T[-2]
    up = np.array([0,0,1], np.float32)
    if abs(np.dot(T[0], up)) > 0.99: up = np.array([0,1,0], np.float32)
    Nf[0] = (up - np.dot(up, T[0]) * T[0]); Nf[0] /= np.linalg.norm(Nf[0]) + 1e-12
    Bf[0] = np.cross(T[0], Nf[0])
    for i in range(1, N):
        v1 = P[i]-P[i-1]; v1/= (np.linalg.norm(v1)+1e-12)
        r  = Nf[i-1] - 2*np.dot(v1, Nf[i-1])*v1
        t  = T[i]    - 2*np.dot(v1, T[i])   *v1
        v2 = T[i] - t; v2/= (np.linalg.norm(v2)+1e-12)
        Nf[i] = r - 2*np.dot(v2, r)*v2
        Nf[i] /= np.linalg.norm(Nf[i]) + 1e-12
        Bf[i] = np.cross(T[i], Nf[i])
    s = np.concatenate([[0.0], np.cumsum(L)])
    return s, T, Nf, Bf

def _interp_frame(s, P, N, B, x):
    i = np.clip(np.searchsorted(s, x, side="right")-1, 0, len(s)-2)
    t = 0 if s[i+1]==s[i] else (x - s[i])/(s[i+1]-s[i])
    Pc = (1-t)*P[i] + t*P[i+1]
    Ni = (1-t)*N[i] + t*N[i+1]; Ni/=np.linalg.norm(Ni)+1e-12
    Bi = (1-t)*B[i] + t*B[i+1]; Bi/=np.linalg.norm(Bi)+1e-12
    return Pc,Ni,Bi

def flow_along_path(base: BaseYarn, centerline: np.ndarray,
                    repeat=True, phase_jitter=True, jitter_deg=120.0,
                    strict_repeat: bool = False):
    """
    Map a base yarn segment (length = base.length_cm) along a centerline.
    - strict_repeat=True: snap the last arclength sample so that multiples of
      base.length_cm exactly cover the path (prevents subpixel drift at seams).
    """
    centerline = np.asarray(centerline, np.float32)
    s,T,N,B = rmf_double_reflection(centerline); L = s[-1]
    tileL = base.length_cm
    ntiles = max(1, int(math.floor(L / max(1e-9, tileL)) + (1 if (L % tileL) > 1e-6 else 0))) if repeat else 1
    out=[]
    rot_cached = None

    for t in range(ntiles):
        x0 = t*tileL
        x1 = min((t+1)*tileL, L) if strict_repeat else min((t+1)*tileL, L + 1e-7)
        if (x1-x0) < 1e-6: continue

        if phase_jitter:
            rng = np.random.default_rng(hash((t,int(L*10000))) & ((1<<63)-1))
            ang = math.radians(rng.uniform(-jitter_deg, jitter_deg))
            c,sn = math.cos(ang), math.sin(ang)
            rot_cached = np.array([[c,-sn],[sn,c]], np.float32)
        else:
            rot_cached = None

        for V in base.curves:
            x_shift = V[:,0] + t*tileL
            msk = (x_shift >= x0) & (x_shift <= x1)
            if msk.sum()<2: continue
            xsel = x_shift[msk]; yz = V[msk,1:3]
            if rot_cached is not None:
                yz = (rot_cached @ yz.T).T
            Pm = np.empty((len(xsel),3), np.float32)
            for i,xi in enumerate(xsel):
                C,Ni,Bi = _interp_frame(s, centerline, N, B, float(min(xi, L)))
                Pm[i] = C + yz[i,0]*Ni + yz[i,1]*Bi
            out.append(np.concatenate([Pm, V[msk,3:4]], axis=1))
    return out


class WeavePattern:
    def __init__(self, rule: Callable[[int,int], bool], name: str):
        self.rule = rule; self.name = name
    def warp_over(self, i:int, j:int) -> bool: return bool(self.rule(i,j))
    @staticmethod
    def plain():  return WeavePattern(lambda i,j: ((i + j) & 1) == 0, "plain")
    @staticmethod
    def basket(warp_group:int=2, weft_group:int=2):
        def rule(i,j):
            I=i//warp_group; J=j//weft_group
            return ((I+J)&1)==0
        return WeavePattern(rule, f"basket_w{warp_group}_f{weft_group}")
    @staticmethod
    def twill(o:int=2, u:int=2, step:int=1):
        period = o + u
        return WeavePattern(lambda i,j: ((i + step*j) % period) < o, f"twill_o{o}u{u}_s{step}")
    @staticmethod
    def satin(harness:int=5, step:int=2):
        return WeavePattern(lambda i,j: ((i + step*j) % harness) == 0, f"satin_h{harness}_s{step}")

# Band-limited (C^2) crimp
def _beta3(u):
    a = np.abs(u).astype(np.float32)
    out = np.zeros_like(a, np.float32)
    m1 = a < 1.0
    out[m1] = (4 - 6*a[m1]**2 + 3*a[m1]**3) / 6.0
    m2 = (a>=1.0) & (a<2.0)
    out[m2] = ((2.0 - a[m2])**3) / 6.0
    return out

def _square_over_under(xs, centers, signs, spacing):
    xs = np.asarray(xs, np.float32)
    s = np.zeros_like(xs)
    mids = np.empty(len(centers)+1, np.float32)
    mids[1:-1] = 0.5*(centers[:-1] + centers[1:])
    mids[0]  = centers[0]  - spacing*0.5
    mids[-1] = centers[-1] + spacing*0.5
    for j in range(len(centers)):
        a,b = mids[j], mids[j+1]
        m = (xs>=a) & (xs<b)
        s[m] = signs[j]
    return s

def bandlimited_crimp(xs, centers, signs, A, Rmin, spacing):
    xs = np.asarray(xs, np.float32)
    centers = np.asarray(centers, np.float32)
    signs = np.asarray(signs, np.float32)
    if len(xs) < 3:
        return A * np.sin(2*np.pi*(xs - xs[0]) / max(spacing, 1e-6))
    s = _square_over_under(xs, centers, signs, spacing)
    dx = float(xs[1] - xs[0]) if len(xs) > 1 else spacing
    desired_h = max(0.35*spacing, math.sqrt(max(A,1e-8)*max(Rmin,1e-8)))
    rad = int(math.ceil(2.0*desired_h/dx))
    max_rad = max(1, (len(xs)-1)//2)
    rad = min(rad, max_rad)
    h = max(desired_h, 1e-9)
    u = (np.arange(-rad, rad+1, dtype=np.float32)*dx)/h
    k = _beta3(u); k /= max(k.sum(), 1e-9)
    y = np.convolve(s, k, mode="same")
    if len(y) != len(xs): y = y[:len(xs)]
    y_cent = np.interp(centers, xs, y)
    denom = max(1e-6, float(np.median(np.abs(y_cent))))
    y *= (A / denom)
    return y

def weave_paths_for(pattern: WeavePattern, Nwarp:int, Nweft:int,
                    EPC:float, PPC:float,
                    crimp_amp_cm: float, min_bend_radius_cm: float,
                    spacing_scale_warp: float = 1.0, spacing_scale_weft: float = 1.0,
                    amp_mult: float = 1.0
                   ) -> Tuple[List[np.ndarray], List[np.ndarray], float, float]:
    pitch_x = spacing_scale_weft * (1.0 / max(PPC, 1e-6))   # weft spacing
    pitch_z = spacing_scale_warp * (1.0 / max(EPC, 1e-6))   # warp spacing
    Lx = Nweft * pitch_x
    Lz = Nwarp * pitch_z

    nx = max(64, int(240*Nweft));  xs = np.linspace(0, Lx, nx).astype(np.float32)
    nz = max(64, int(240*Nwarp));  zs = np.linspace(0, Lz, nz).astype(np.float32)
    x_centers = (np.arange(Nweft, dtype=np.float32) + 0.5) * pitch_x
    z_centers = (np.arange(Nwarp, dtype=np.float32) + 0.5) * pitch_z

    A_eff = crimp_amp_cm * amp_mult

    warp_paths=[]; weft_paths=[]
    for i, zc in enumerate(z_centers):
        signs = np.array([+1.0 if pattern.warp_over(i,j) else -1.0 for j in range(Nweft)], np.float32)
        y = bandlimited_crimp(xs, x_centers, signs, A=A_eff, Rmin=min_bend_radius_cm, spacing=pitch_x)
        warp_paths.append(np.stack([xs, y, np.full_like(xs, zc)], axis=-1))
    for j, xc in enumerate(x_centers):
        signs = np.array([+1.0 if pattern.warp_over(i,j) else -1.0 for i in range(Nwarp)], np.float32)
        y = -bandlimited_crimp(zs, z_centers, signs, A=A_eff, Rmin=min_bend_radius_cm, spacing=pitch_z)
        weft_paths.append(np.stack([np.full_like(zs, xc), y, zs], axis=-1))
    return warp_paths, weft_paths, Lx, Lz

class Renderer:
    """All Mitsuba/Dr.Jit work is serialized on a single dedicated thread with a global lock."""
    def __init__(self, app_log):
        self._last_render_pil: Optional[Image.Image] = None
        self._last_meta = {}
        self._log = app_log
        self._mi_lock = threading.Lock()  # serialize Mitsuba+Dr.Jit calls

        # progress state
        self._progress_installed = False
        self._progress_last_pct = -1
        self._progress_tag = ""
        self._t0 = None

    # ---------- logging helpers ----------
    def _fmt_params(self, d: dict, max_items: int = 6) -> str:
        """Short, readable dump of material params (truncates long values)."""
        items = []
        for k, v in list(d.items())[:max_items]:
            if isinstance(v, (list, tuple)) and len(v) > 4:
                v = list(v[:4]) + ["…"]
            if isinstance(v, str) and len(v) > 60:
                v = v[:57] + "…"
            items.append(f"{k}={v}")
        extra = "" if len(d) <= max_items else f", +{len(d)-max_items} more"
        return "{ " + ", ".join(items) + extra + " }"

    # ---------- progress wiring ----------
    def _install_progress(self, tag: str):
        """Attach a progress callback if Mitsuba exposes one."""
        self._progress_tag = tag
        self._progress_last_pct = -1
        self._t0 = __import__("time").perf_counter()

        try:
            def cb(*args, **kwargs):
                # Best-effort parse of Mitsuba's callback signature
                pct = 0.0
                if args:
                    try:
                        # common signatures: (progress_float, name, formatted, eta) or (int_percent, ...)
                        pct = float(args[0])
                        if pct > 1.0001:  # sometimes Mitsuba gives 0..100
                            pct *= 0.01
                    except Exception:
                        pass

                ip = max(0, min(100, int(pct * 100)))
                if ip != self._progress_last_pct and ip % 5 == 0:
                    elapsed = __import__("time").perf_counter() - self._t0
                    self._log(f"[{tag}] {ip}% — elapsed {elapsed:.1f}s")
                    self._progress_last_pct = ip

            # Mitsuba 3 usually has set_progress_callback; check if available
            if hasattr(mi, 'set_progress_callback'):
                mi.set_progress_callback(cb)  # type: ignore[attr-defined]
                self._progress_installed = True
            else:
                self._progress_installed = False
        except Exception:
            # Not fatal; just means we won't get mid-frame progress ticks
            self._progress_installed = False

    def _remove_progress(self):
        if not self._progress_installed:
            return
        try:
            if hasattr(mi, 'set_progress_callback'):
                mi.set_progress_callback(None)  # type: ignore[attr-defined]
        except Exception:
            pass
        self._progress_installed = False

    # ---------- spp alignment ----------
    def _align_spp(self, spp: int, spw: int = None) -> int:
        if spw is None:
            spw = _variant_spw()
        spp = int(max(1, spp))
        return ((spp + spw - 1) // spw) * spw

    def _get_actual_spw(self, scene) -> int:
        """Get the actual samples_per_wavefront from the scene's sampler."""
        try:
            params = mi.traverse(scene)
            # Try different possible parameter names
            for key in ["sensor.sampler.samples_per_wavefront", "sampler.samples_per_wavefront"]:
                if key in params:
                    spw = int(params[key])
                    if spw > 0:
                        return spw
            
            # Try to get it from the scene's sampler object directly
            if hasattr(scene, 'sensors') and len(scene.sensors()) > 0:
                sensor = scene.sensors()[0]
                if hasattr(sensor, 'sampler') and hasattr(sensor.sampler(), 'samples_per_wavefront'):
                    spw = int(sensor.sampler().samples_per_wavefront())
                    if spw > 0:
                        return spw
        except Exception as e:
            self._log(f"[_get_actual_spw] Could not query samples_per_wavefront: {e}")
        
        fallback = _variant_spw()
        self._log(f"[_get_actual_spw] Using fallback value: {fallback}")
        return fallback

    # ---------- render attempts with clearer logs ----------
    def _try_render(self, scene, base_spp: int):
        # Get the actual samples_per_wavefront from the scene
        actual_spw = self._get_actual_spw(scene)
        self._log(f"[render] detected samples_per_wavefront={actual_spw}, base_spp={base_spp}")
        
        # Check what spp the scene was actually created with
        try:
            params = mi.traverse(scene)
            
            # Debug: List all sampler-related parameters
            sampler_keys = [k for k in params.keys() if 'sampler' in k.lower() or 'sample' in k.lower()]
            if sampler_keys:
                self._log(f"[render] Available sampler parameters: {sampler_keys[:10]}")  # Show first 10
            else:
                # If no sampler keys found, show ALL parameter keys (first 20)
                all_keys = list(params.keys())[:20]
                self._log(f"[render] No sampler keys found. First 20 params: {all_keys}")
            
            # Try to find sample_count with different possible paths
            scene_spp = None
            for key in ["sensor.sampler.sample_count", "sampler.sample_count", "PerspectiveCamera.sampler.sample_count"]:
                if key in params:
                    scene_spp = int(params[key])
                    self._log(f"[render] Found sample_count={scene_spp} at key '{key}'")
                    break
            
            if scene_spp is None:
                scene_spp = base_spp
                self._log(f"[render] Could not find sample_count in scene, using base_spp={base_spp}")
            
            # Verify the scene's spp is aligned
            if scene_spp % actual_spw != 0:
                self._log(f"[render] ERROR: Scene sample_count {scene_spp} is not aligned to spw={actual_spw}!")
                self._log(f"[render] This is a bug - scene should have been created with aligned spp")
                # Try to fix it
                aligned_spp = self._align_spp(scene_spp, actual_spw)
                self._log(f"[render] Attempting to fix by setting sample_count to {aligned_spp}")
                params["sensor.sampler.sample_count"] = aligned_spp
                params.update()
                scene_spp = aligned_spp
        except Exception as e:
            self._log(f"[render] Could not query scene sample_count: {e}")
            scene_spp = base_spp
        
        # Just render with what the scene has
        try:
            self._install_progress(f"render spp={scene_spp}")
            t0 = __import__("time").perf_counter()
            
            # Don't pass spp parameter - let the scene use its configured sampler
            # Passing spp causes wavefront alignment issues with CUDA variants
            self._log(f"[render] Calling mi.render() using scene's configured sampler")
            img = mi.render(scene, seed=0)
            
            dt = __import__("time").perf_counter() - t0
            
            self._log(f"[render] finished in {dt:.2f}s")
            return img
            
        except RuntimeError as e:
            self._remove_progress()
            # Log diagnostic info
            try:
                check_params = mi.traverse(scene)
                actual_count = "NOT FOUND"
                for key in ["sensor.sampler.sample_count", "sampler.sample_count", "PerspectiveCamera.sampler.sample_count"]:
                    if key in check_params:
                        actual_count = check_params[key]
                        break
                self._log(f"[render] Render failed. Scene sample_count is: {actual_count}")
                
                # Also check for wavefront value
                actual_spw_val = "NOT FOUND"
                for key in ["sensor.sampler.samples_per_wavefront", "sampler.samples_per_wavefront"]:
                    if key in check_params:
                        actual_spw_val = check_params[key]
                        break
                self._log(f"[render] Scene samples_per_wavefront is: {actual_spw_val}")
                self._log(f"[render] Error: {e}")
            except Exception as ex:
                self._log(f"[render] Could not retrieve diagnostic info: {ex}")
            raise
        finally:
            self._remove_progress()

    # ---------- public API ----------
    def bsdf_from_material(self, render_cfg: dict):
        key = render_cfg["material_key"]
        params = render_cfg["params"]
        return MAT.build_bsdf(key, params)

    def render_curves_path(self, curves_path: Path, camera_cfg: dict, env_cfg: dict,
                           render_cfg: dict, low_res=False, label="yarn"):
        if not curves_path.exists():
            raise FileNotFoundError(f"Curves not found at {curves_path}.")

        # Film settings (with preview downscale)
        # Use fallback spw for initial alignment (will verify after scene creation)
        fallback_spw = _variant_spw()
        if low_res:
            curr_width  = max(1, render_cfg['width'] // 4)
            curr_height = max(1, render_cfg['height'] // 4)
            curr_spp    = self._align_spp(max(1, render_cfg['spp'] // 16), fallback_spw)
        else:
            curr_width  = int(render_cfg['width'])
            curr_height = int(render_cfg['height'])
            curr_spp    = self._align_spp(int(render_cfg['spp']), fallback_spw)

        # Scene summary (very helpful when debugging)
        v = ""
        try: v = mi.variant()
        except Exception: pass

        mat_key = render_cfg.get("material_key", "?")
        mat_params_short = self._fmt_params(render_cfg.get("params", {}))
        
        # Resolve HDRI path for logging
        hdri_path = Path(env_cfg['hdri'])
        if not hdri_path.is_absolute() and not hdri_path.exists():
            hdri_path = _SCRIPT_DIR / env_cfg['hdri']
        env_kind = "HDRI" if hdri_path.exists() else "constant"

        self._log(
            f"[start] {label} | variant={v} | film={curr_width}x{curr_height} | "
            f"spp={curr_spp} (spw={_variant_spw()}) | material={mat_key} {mat_params_short}"
        )
        self._log(
            f"[env] {env_kind} scale={env_cfg['hdri_scale']} rot=({env_cfg.get('hdri_rot_x',0)},{env_cfg.get('hdri_rot_y',0)},{env_cfg.get('hdri_rot_z',0)})° | "
            f"dir_lights={'on' if env_cfg['use_dir_lights'] else 'off'} | bg={'show' if env_cfg['show_hdri_bg'] else 'black'}"
        )
        self._log(
            f"[cam] fov={camera_cfg['fov']} yaw={camera_cfg['yaw']} pitch={camera_cfg['pitch']} | "
            f"dist_scale={camera_cfg.get('dist_scale', DIST_SCALE_DEFAULT)} "
            f"dist_override_cm={camera_cfg.get('dist_override_cm', DIST_OVERRIDE_DEFAULT)}"
        )

        bsdf = self.bsdf_from_material(render_cfg)

        sc_dict = scene_dict(
            curves_path, bsdf,
            env_cfg['hdri'], env_cfg['hdri_scale'],
            env_cfg['use_dir_lights'], env_cfg['show_hdri_bg'], 
            env_cfg.get('hdri_rot_x', 0), env_cfg.get('hdri_rot_y', 0), env_cfg.get('hdri_rot_z', 0),
            camera_cfg['fov'], camera_cfg['yaw'], camera_cfg['pitch'],
            curr_width, curr_height, curr_spp,
            camera_cfg.get('dist_scale', DIST_SCALE_DEFAULT),
            camera_cfg.get('dist_override_cm', DIST_OVERRIDE_DEFAULT),
            env_cfg.get('key_intensity', 9.0), env_cfg.get('key_dir_x', -0.3), 
            env_cfg.get('key_dir_y', -1.0), env_cfg.get('key_dir_z', -0.12),
            env_cfg.get('fill_intensity', 2.0), env_cfg.get('fill_dir_x', 0.6),
            env_cfg.get('fill_dir_y', 1.0), env_cfg.get('fill_dir_z', 0.18),
            env_cfg.get('rim_intensity', 1.2), env_cfg.get('rim_dir_x', 1.0),
            env_cfg.get('rim_dir_y', -0.25), env_cfg.get('rim_dir_z', 0.30)
        )

        self._log("[scene] building/compiling…")
        try:
            with self._mi_lock:
                scene = mi.load_dict(sc_dict)
            self._log("[scene] built. launching render…")
            img = self._try_render(scene, curr_spp)

            # Convert → PIL
            np_img = np.clip(mi.util.convert_to_bitmap(img), 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(np_img)
            self._last_render_pil = pil_img
            self._last_meta = {
                "label": label, "width": curr_width, "height": curr_height,
                "spp": curr_spp, "is_low_res": low_res, "path": str(curves_path)
            }
            self._log(f"[done] {label} | {curr_width}x{curr_height} @ spp={curr_spp}")
            return pil_img
        finally:
            # Ensure GPU/CPU allocator is cleaned between runs (prevents odd re-entry issues)
            try:
                dr.flush_malloc_cache()
            except Exception:
                pass

    def render_curves_path_ply_colors(self, curves_path: Path, camera_cfg: dict, env_cfg: dict,
                                      render_cfg: dict, ply_colors: dict, low_res=False, label="yarn"):
        """Render curves with per-ply coloring using diffuse materials.
        
        Args:
            curves_path: Path to the main .curves file (must have .meta.json with ply assignments)
            camera_cfg: Camera configuration dict
            env_cfg: Environment configuration dict
            render_cfg: Render configuration dict (material_key is ignored)
            ply_colors: Dict mapping ply_idx -> hex color string (e.g., '#E57373')
                       Use ply_idx=-1 for flyaway fibers
            low_res: If True, render at quarter resolution
            label: Label for logging
            
        Returns:
            PIL Image
        """
        if not curves_path.exists():
            raise FileNotFoundError(f"Curves not found at {curves_path}.")

        # Split curves by ply
        self._log("[ply_colors] Splitting curves by ply assignment...")
        ply_curves_paths = YarnEngine.split_curves_by_ply(curves_path)
        
        if not ply_curves_paths:
            self._log("[ply_colors] No ply metadata found. Falling back to normal render.")
            return self.render_curves_path(curves_path, camera_cfg, env_cfg, render_cfg, low_res, label)
        
        ply_info = ", ".join([f"ply{k}={v.name}" for k, v in sorted(ply_curves_paths.items())])
        self._log(f"[ply_colors] Split into {len(ply_curves_paths)} files: {ply_info}")

        # Film settings (with preview downscale)
        fallback_spw = _variant_spw()
        if low_res:
            curr_width  = max(1, render_cfg['width'] // 4)
            curr_height = max(1, render_cfg['height'] // 4)
            curr_spp    = self._align_spp(max(1, render_cfg['spp'] // 16), fallback_spw)
        else:
            curr_width  = int(render_cfg['width'])
            curr_height = int(render_cfg['height'])
            curr_spp    = self._align_spp(int(render_cfg['spp']), fallback_spw)

        v = ""
        try: v = mi.variant()
        except Exception: pass

        # Resolve HDRI path for logging
        hdri_path = Path(env_cfg['hdri'])
        if not hdri_path.is_absolute() and not hdri_path.exists():
            hdri_path = _SCRIPT_DIR / env_cfg['hdri']
        env_kind = "HDRI" if hdri_path.exists() else "constant"

        # Log ply colors
        color_info = ", ".join([f"{k}:{v}" for k, v in sorted(ply_colors.items())])
        self._log(
            f"[start] {label} (ply colors) | variant={v} | film={curr_width}x{curr_height} | "
            f"spp={curr_spp} (spw={_variant_spw()})"
        )
        self._log(f"[ply_colors] Colors: {color_info}")
        self._log(
            f"[env] {env_kind} scale={env_cfg['hdri_scale']} rot=({env_cfg.get('hdri_rot_x',0)},{env_cfg.get('hdri_rot_y',0)},{env_cfg.get('hdri_rot_z',0)})° | "
            f"dir_lights={'on' if env_cfg['use_dir_lights'] else 'off'} | bg={'show' if env_cfg['show_hdri_bg'] else 'black'}"
        )
        self._log(
            f"[cam] fov={camera_cfg['fov']} yaw={camera_cfg['yaw']} pitch={camera_cfg['pitch']} | "
            f"dist_scale={camera_cfg.get('dist_scale', DIST_SCALE_DEFAULT)} "
            f"dist_override_cm={camera_cfg.get('dist_override_cm', DIST_OVERRIDE_DEFAULT)}"
        )

        sc_dict = scene_dict_ply_colors(
            ply_curves_paths, ply_colors,
            env_cfg['hdri'], env_cfg['hdri_scale'],
            env_cfg['use_dir_lights'], env_cfg['show_hdri_bg'], 
            env_cfg.get('hdri_rot_x', 0), env_cfg.get('hdri_rot_y', 0), env_cfg.get('hdri_rot_z', 0),
            camera_cfg['fov'], camera_cfg['yaw'], camera_cfg['pitch'],
            curr_width, curr_height, curr_spp,
            camera_cfg.get('dist_scale', DIST_SCALE_DEFAULT),
            camera_cfg.get('dist_override_cm', DIST_OVERRIDE_DEFAULT),
            env_cfg.get('key_intensity', 9.0), env_cfg.get('key_dir_x', -0.3), 
            env_cfg.get('key_dir_y', -1.0), env_cfg.get('key_dir_z', -0.12),
            env_cfg.get('fill_intensity', 2.0), env_cfg.get('fill_dir_x', 0.6),
            env_cfg.get('fill_dir_y', 1.0), env_cfg.get('fill_dir_z', 0.18),
            env_cfg.get('rim_intensity', 1.2), env_cfg.get('rim_dir_x', 1.0),
            env_cfg.get('rim_dir_y', -0.25), env_cfg.get('rim_dir_z', 0.30)
        )

        self._log("[scene] building/compiling (ply colors)…")
        try:
            with self._mi_lock:
                scene = mi.load_dict(sc_dict)
            self._log("[scene] built. launching render…")
            img = self._try_render(scene, curr_spp)

            # Convert → PIL
            np_img = np.clip(mi.util.convert_to_bitmap(img), 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(np_img)
            self._last_render_pil = pil_img
            self._last_meta = {
                "label": label, "width": curr_width, "height": curr_height,
                "spp": curr_spp, "is_low_res": low_res, "path": str(curves_path),
                "ply_colors": True
            }
            self._log(f"[done] {label} (ply colors) | {curr_width}x{curr_height} @ spp={curr_spp}")
            return pil_img
        finally:
            # Clean temp files
            try:
                temp_dir = curves_path.parent / "temp_ply_split"
                if temp_dir.exists():
                    import shutil
                    shutil.rmtree(temp_dir)
            except Exception:
                pass
            # Ensure GPU/CPU allocator is cleaned between runs
            try:
                dr.flush_malloc_cache()
            except Exception:
                pass

    def save_last_image(self, outdir=None, label_override: str = None):
        if self._last_render_pil is None:
            raise RuntimeError("No image to save. Render first.")
        meta = self._last_meta
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Use label_override (global preset name) if provided, otherwise fall back to render label
        base = label_override if label_override else meta.get("label","render")
        fname = f"{base}_{ts}_{meta['width']}x{meta['height']}_spp{meta['spp']}.png"

        if outdir is None:
            # Default save location: Procedural_Yarn/results/renders/{yarn|weave}
            base_dir = _SCRIPT_DIR / "results" / "renders"
            # Determine subdirectory based on label
            # Weave renders are labeled "weave", yarn renders use the family name (e.g. "cotton")
            subdir = "weave" if meta.get("label") == "weave" else "yarn"
            outdir = base_dir / subdir
        else:
            outdir = Path(outdir)

        outdir.mkdir(parents=True, exist_ok=True)
        path = outdir / fname
        self._last_render_pil.save(path)
        self._log(f"[save] wrote {path.resolve()}")
        return path


# ==================== Tk helpers (tooltip-aware) ====================

def _safe_eval_number(val, default=0.0):
    """Safely evaluate a numeric value that may contain simple math expressions.
    
    Supports: +, -, *, /, parentheses, and numeric literals.
    Returns default if evaluation fails.
    """
    if isinstance(val, (int, float)):
        return float(val)
    if not isinstance(val, str):
        try:
            return float(val)
        except (ValueError, TypeError):
            return default
    
    s = val.strip()
    if not s:
        return default
    
    # Only allow safe characters: digits, operators, parentheses, decimal point, whitespace, 'e' for scientific notation
    import re
    if not re.match(r'^[\d\s\+\-\*/\.\(\)eE]+$', s):
        return default
    
    try:
        # Use Python's eval with restricted globals/locals for safety
        result = eval(s, {"__builtins__": {}}, {})
        return float(result)
    except Exception:
        return default

def _get_var_float(var, default=0.0):
    """Get float value from a tkinter variable, supporting math expressions."""
    try:
        return var.get()
    except (tk.TclError, ValueError):
        # Variable might contain an expression like "1/3" - try to evaluate it
        try:
            raw = var._tk.globalgetvar(var._name)
            return _safe_eval_number(raw, default)
        except Exception:
            return default

def _get_var_int(var, default=0):
    """Get int value from a tkinter variable, supporting math expressions."""
    return int(round(_get_var_float(var, float(default))))

class LabeledEntry(ttk.Frame):
    def __init__(self, parent, label, var, width=10):
        super().__init__(parent)
        lbl = ttk.Label(self, text=label)
        lbl.pack(side=tk.LEFT, padx=(0,6))
        e = ttk.Entry(self, textvariable=var, width=width)
        e.pack(side=tk.LEFT, fill=tk.X, expand=True)
        _tip(lbl, label); _tip(e, label)

class LabeledCombo(ttk.Frame):
    def __init__(self, parent, label, var, values, on_change=None):
        super().__init__(parent)
        lbl = ttk.Label(self, text=label)
        lbl.pack(side=tk.LEFT, padx=(0,6))
        self.cb = ttk.Combobox(self, textvariable=var, values=values, state="readonly")
        self.cb.pack(side=tk.LEFT, fill=tk.X, expand=True)
        if on_change:
            self.cb.bind("<<ComboboxSelected>>", on_change)
        _tip(lbl, label); _tip(self.cb, label)

class LabeledCheck(ttk.Frame):
    def __init__(self, parent, text, var):
        super().__init__(parent)
        chk = ttk.Checkbutton(self, text=text, variable=var)
        chk.pack(side=tk.LEFT)
        _tip(chk, text)

class PresetBar(ttk.Frame):
    def __init__(self, parent, store: ConfigStore, on_collect: Callable[[], dict], on_apply: Callable[[dict], None], title: str):
        super().__init__(parent)
        self.store = store
        self.on_collect = on_collect
        self.on_apply = on_apply
        self.title = title

        lbl = ttk.Label(self, text=f"{title} preset:")
        lbl.pack(side=tk.LEFT)
        _tip(lbl, "Global preset:")

        self.sel_var = tk.StringVar(value="")
        self.sel = ttk.Combobox(self, textvariable=self.sel_var, values=['<select>'] + self.store.names(), state="readonly", width=24)
        self.sel.pack(side=tk.LEFT, padx=6)
        self.sel.bind("<<ComboboxSelected>>", self._load)
        _tip(self.sel, "Global preset:")

        lbl2 = ttk.Label(self, text="Save as:")
        lbl2.pack(side=tk.LEFT, padx=(8,0))
        _tip(lbl2, "Save ALL tabs")

        self.save_var = tk.StringVar(value="")
        ent = ttk.Entry(self, textvariable=self.save_var, width=22)
        ent.pack(side=tk.LEFT, padx=6)
        _tip(ent, "Save ALL tabs")

        btn = ttk.Button(self, text="Save", command=self._save)
        btn.pack(side=tk.LEFT)
        _tip(btn, "Save ALL tabs")

        self.msg = ttk.Label(self, text="", foreground="green")
        self.msg.pack(side=tk.LEFT, padx=8)

    def refresh(self):
        self.store.refresh()
        self.sel.configure(values=['<select>'] + self.store.names())

    def _load(self, *_):
        name = self.sel_var.get()
        if not name or name == '<select>': return
        cfg = self.store.get(name, {})
        if isinstance(cfg, dict):
            self.on_apply(cfg)
            self.msg.configure(text=f"Loaded '{name}'")

    def _save(self):
        name = self.save_var.get().strip() or f"{self.title.lower()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        ok, text = self.store.save(name, self.on_collect())
        self.refresh()
        self.msg.configure(text=text, foreground=("green" if ok else "crimson"))

# ==================== Tabs ====================
class YarnTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app

        # Built-in family
        self.yarn_family = tk.StringVar(value=BUILTIN_YARN_TYPES[0])

        # Params
        def fvar(v): return tk.DoubleVar(value=v)
        def ivar(v): return tk.IntVar(value=v)

        # from table defaults
        self.beta=fvar(0); self.eps=fvar(0); self.alpha=fvar(0); self.Rmin=fvar(0); self.s=fvar(0)
        self.eX=fvar(0); self.eY=fvar(0); self.Rply=fvar(0); self.alpha_ply=fvar(0)
        self.m=ivar(0); self.nply=ivar(0)
        self.fiber_radius_um=fvar(0)
        self.rho_loop=fvar(0); self.rho_hair=fvar(0)
        self.Rloop_max=fvar(0); self.Rhair_min=fvar(0); self.Rhair_span=fvar(0)
        self.zhair_span=fvar(0); self.th_hair_span=fvar(0)
        
        # Feature toggles
        self.enable_loops = tk.BooleanVar(value=True)
        self.enable_hairs = tk.BooleanVar(value=True)
        self.enable_migration = tk.BooleanVar(value=True)

        top = ttk.Frame(self); top.pack(fill=tk.X, pady=(6,6))
        LabeledCombo(top, "Built-in family", self.yarn_family, BUILTIN_YARN_TYPES).pack(side=tk.LEFT, padx=6)
        btn = ttk.Button(top, text="Reset Yarn", command=self.reset_defaults)
        btn.pack(side=tk.LEFT, padx=6); _tip(btn, "Reset Yarn")

        grid = ttk.Frame(self); grid.pack(fill=tk.X, padx=6)
        
        def add_labeled_row(parent, label_text, widget_specs):
            """Add a row with a category label on the left.
            widget_specs: list of (widget_class, label, var) tuples or (widget_class, label, var, extra_args)
            Each widget gets a tooltip based on its label from TOOLTIPS.
            """
            row = ttk.Frame(parent); row.pack(fill=tk.X, pady=2)
            lbl = ttk.Label(row, text=label_text, width=10, anchor='e', font=('TkDefaultFont', 9, 'bold'))
            lbl.pack(side=tk.LEFT, padx=(0, 8))
            for spec in widget_specs:
                if spec[0] == "entry":
                    w = LabeledEntry(row, spec[1], spec[2])
                elif spec[0] == "check":
                    w = LabeledCheck(row, spec[1], spec[2])
                w.pack(side=tk.LEFT, padx=4)
                # Add tooltip for the label text
                _tip(w, spec[1])
            return row
        
        # Fiber parameters
        add_labeled_row(grid, "Fiber:", [
            ("entry", "beta", self.beta),
            ("entry", "eps", self.eps),
            ("entry", "fiber_radius(µm)", self.fiber_radius_um),
            ("entry", "m(fibers/ply)", self.m)])
        
        # Ply parameters  
        add_labeled_row(grid, "Ply:", [
            ("entry", "eX(cm)", self.eX),
            ("entry", "eY(cm)", self.eY),
            ("entry", "Rply(cm)", self.Rply),
            ("entry", "alpha_ply(cm/2π)", self.alpha_ply),
            ("entry", "nply", self.nply)])
        
        # Yarn/helix parameters
        add_labeled_row(grid, "Yarn:", [
            ("entry", "alpha(cm/2π)", self.alpha),
            ("entry", "Rmin", self.Rmin),
            ("entry", "s", self.s),
            ("check", "Enable Migration", self.enable_migration)])
        
        # Loop parameters
        add_labeled_row(grid, "Loops:", [
            ("entry", "rho_loop(1/cm)", self.rho_loop),
            ("entry", "Rloop_max(cm)", self.Rloop_max),
            ("check", "Enable Loops", self.enable_loops)])
        
        # Flyaway/hair parameters
        add_labeled_row(grid, "Flyaways:", [
            ("entry", "rho_hair(1/cm)", self.rho_hair),
            ("entry", "Rhair_min(cm)", self.Rhair_min),
            ("entry", "Rhair_span(cm)", self.Rhair_span),
            ("entry", "zhair_span(cm)", self.zhair_span),
            ("entry", "th_hair_span(rad)", self.th_hair_span),
            ("check", "Enable Flyaways", self.enable_hairs)])

        self.preset = PresetBar(self, yarn_store, self.collect, self.apply, "Yarn")
        self.preset.pack(fill=tk.X, pady=4)

        bar = ttk.Frame(self); bar.pack(fill=tk.X, pady=(6,2))
        b1 = ttk.Button(bar, text="Generate Yarn Curves", command=self.app.actions_generate_yarn); b1.pack(side=tk.LEFT, padx=4); _tip(b1, "Generate Yarn Curves")
        b2 = ttk.Button(bar, text="Load Yarn Curves", command=self.app.actions_load_yarn_curves); b2.pack(side=tk.LEFT, padx=4); _tip(b2, "Load Yarn Curves")
        b3 = ttk.Button(bar, text="Preview Yarn (Low Res)", command=lambda: self.app.actions_render_yarn(low_res=True)); b3.pack(side=tk.LEFT, padx=4); _tip(b3, "Preview Yarn (Low Res)")
        b4 = ttk.Button(bar, text="Full Render Yarn", command=lambda: self.app.actions_render_yarn(low_res=False)); b4.pack(side=tk.LEFT, padx=4); _tip(b4, "Full Render Yarn")
        b5 = ttk.Button(bar, text="Save Image", command=self.app.actions_save_image); b5.pack(side=tk.LEFT, padx=4); _tip(b5, "Save Image")
        b6 = ttk.Button(bar, text="Save Yarn Curves", command=self.app.actions_save_yarn_curves); b6.pack(side=tk.LEFT, padx=4); _tip(b6, "Save Yarn Curves")
        b7 = ttk.Button(bar, text="Save Scene", command=self.app.actions_save_yarn_scene); b7.pack(side=tk.LEFT, padx=4); _tip(b7, "Save Scene")

        self.yarn_family.trace_add("write", lambda *_: self.reset_defaults())
        self.reset_defaults()

    def reset_defaults(self):
        typ = self.yarn_family.get()
        t = TABLE_DEFAULT[typ]
        self.beta.set(t[0]); self.eps.set(t[1]); self.alpha.set(t[2]); self.Rmin.set(t[3]); self.s.set(t[4])
        self.eX.set(t[5]); self.eY.set(t[6]); self.Rply.set(t[7]); self.alpha_ply.set(t[8])
        self.m.set(int(t[9])); self.rho_loop.set(t[10]); self.rho_hair.set(t[11])
        self.Rloop_max.set(t[12]); self.Rhair_min.set(t[13]); self.Rhair_span.set(t[14])
        self.zhair_span.set(t[15]); self.th_hair_span.set(t[16])
        self.nply.set(NPLY_DEFAULT[typ]); self.fiber_radius_um.set(FIBER_RADIUS_UM_DEFAULT[typ])
        self.enable_loops.set(True); self.enable_hairs.set(True); self.enable_migration.set(True)
        # Set default save name to yarn type
        if hasattr(self, "preset"):
            self.preset.save_var.set(typ)
        if hasattr(self.app, "render_tab"):
            self.app.render_tab.set_default_color(COLORS_DEFAULT.get(typ, [0.75,0.75,0.75]))
        # Sync wavelet tab material and shape from yarn type
        if hasattr(self.app, "wavelet_tab"):
            self.app.wavelet_tab.sync_from_yarn(typ)
        # Update global preset save name to yarn type (but not if we're loading a global preset)
        if hasattr(self.app, "global_name") and not getattr(self.app, "_loading_global_preset", False):
            self.app.global_name.set(typ)

    def collect(self) -> dict:
        return {
            "yarn": self.yarn_family.get(),
            "beta": _get_var_float(self.beta), "eps": _get_var_float(self.eps), "alpha": _get_var_float(self.alpha), 
            "Rmin": _get_var_float(self.Rmin), "s": _get_var_float(self.s),
            "eX": _get_var_float(self.eX), "eY": _get_var_float(self.eY), "Rply": _get_var_float(self.Rply), 
            "alpha_ply": _get_var_float(self.alpha_ply),
            "m": _get_var_int(self.m), "nply": _get_var_int(self.nply), "fiber_radius_um": _get_var_float(self.fiber_radius_um),
            "rho_loop": _get_var_float(self.rho_loop), "rho_hair": _get_var_float(self.rho_hair), 
            "Rloop_max": _get_var_float(self.Rloop_max),
            "Rhair_min": _get_var_float(self.Rhair_min), "Rhair_span": _get_var_float(self.Rhair_span), 
            "zhair_span": _get_var_float(self.zhair_span),
            "th_hair_span": _get_var_float(self.th_hair_span),
            "enable_loops": self.enable_loops.get(), "enable_hairs": self.enable_hairs.get(), 
            "enable_migration": self.enable_migration.get()
        }

    def apply(self, cfg: dict):
        base = cfg.get("yarn", self.yarn_family.get())
        if base in BUILTIN_YARN_TYPES:
            self.yarn_family.set(base)
        for k,v in cfg.items():
            if hasattr(self, k):
                var = getattr(self, k)
                try: var.set(v)
                except Exception: pass

    def to_params(self) -> YarnParams:
        return YarnParams(
            yarn=self.yarn_family.get(), 
            beta=_get_var_float(self.beta), eps=_get_var_float(self.eps), alpha=_get_var_float(self.alpha), 
            Rmin=_get_var_float(self.Rmin), s=_get_var_float(self.s),
            eX=_get_var_float(self.eX), eY=_get_var_float(self.eY), Rply=_get_var_float(self.Rply), 
            alpha_ply=_get_var_float(self.alpha_ply), 
            m=_get_var_int(self.m), nply=_get_var_int(self.nply),
            r_fiber_cm=um_to_cm(_get_var_float(self.fiber_radius_um)), 
            rho_loop=_get_var_float(self.rho_loop), rho_hair=_get_var_float(self.rho_hair),
            Rloop_max=_get_var_float(self.Rloop_max), Rhair_min=_get_var_float(self.Rhair_min), 
            Rhair_span=_get_var_float(self.Rhair_span),
            zhair_span=_get_var_float(self.zhair_span), th_hair_span=_get_var_float(self.th_hair_span),
            enable_loops=self.enable_loops.get(), enable_hairs=self.enable_hairs.get(), 
            enable_migration=self.enable_migration.get()
        )

class GenerationTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.length_cm = tk.DoubleVar(value=LENGTH_CM_DEFAULT)
        self.steps_per_rev = tk.IntVar(value=STEPS_PER_REV_DEFAULT)
        self.seed = tk.IntVar(value=SEED_DEFAULT)
        self.auto_pack = tk.BooleanVar(value=AUTO_PACK_DEFAULT)
        self.pack_scale = tk.DoubleVar(value=PACK_SCALE_DEFAULT)
        self.auto_fiber_radius = tk.BooleanVar(value=AUTO_FIBER_RADIUS_DEFAULT)
        self.packing_fraction = tk.DoubleVar(value=PACKING_FRACTION_DEFAULT)

        row = ttk.Frame(self); row.pack(fill=tk.X, pady=(6,2))
        btn = ttk.Button(row, text="Reset Generation", command=self.reset_defaults); btn.pack(side=tk.LEFT, padx=6); _tip(btn, "Reset Generation")

        grid = ttk.Frame(self); grid.pack(fill=tk.X, padx=6)
        def add(*w):
            r = ttk.Frame(grid); r.pack(fill=tk.X, pady=2)
            for x in w: x.pack(side=tk.LEFT, padx=4)
        add(LabeledEntry(grid,"length_cm",self.length_cm), LabeledEntry(grid,"steps_per_rev",self.steps_per_rev), LabeledEntry(grid,"seed",self.seed))
        add(LabeledCheck(grid,"auto_pack",self.auto_pack), LabeledEntry(grid,"pack_scale",self.pack_scale))
        add(LabeledCheck(grid,"auto_fiber_radius",self.auto_fiber_radius), LabeledEntry(grid,"packing_fraction",self.packing_fraction))

        self.preset = PresetBar(self, gen_store, self.collect, self.apply, "Generation")
        self.preset.pack(fill=tk.X, pady=4)

    def reset_defaults(self):
        self.length_cm.set(LENGTH_CM_DEFAULT); self.steps_per_rev.set(STEPS_PER_REV_DEFAULT)
        self.seed.set(SEED_DEFAULT); self.auto_pack.set(AUTO_PACK_DEFAULT); self.pack_scale.set(PACK_SCALE_DEFAULT)
        self.auto_fiber_radius.set(AUTO_FIBER_RADIUS_DEFAULT); self.packing_fraction.set(PACKING_FRACTION_DEFAULT)

    def collect(self):
        return {"length_cm": _get_var_float(self.length_cm), "steps_per_rev": _get_var_int(self.steps_per_rev), 
                "seed": _get_var_int(self.seed),
                "auto_pack": self.auto_pack.get(), "pack_scale": _get_var_float(self.pack_scale),
                "auto_fiber_radius": self.auto_fiber_radius.get(), "packing_fraction": _get_var_float(self.packing_fraction)}
    def apply(self, cfg: dict):
        for k,v in cfg.items():
            if hasattr(self, k):
                getattr(self,k).set(v)

class CameraTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.fov = tk.DoubleVar(value=32.0)
        self.yaw = tk.DoubleVar(value=18.0)
        self.pitch = tk.DoubleVar(value=-8.0)
        # NEW: distance controls
        self.dist_scale = tk.DoubleVar(value=DIST_SCALE_DEFAULT)          # multiplier on auto-fit distance
        self.dist_override_cm = tk.DoubleVar(value=DIST_OVERRIDE_DEFAULT) # >0 => manual absolute distance

        row = ttk.Frame(self); row.pack(fill=tk.X, pady=(6,2))
        btn = ttk.Button(row, text="Reset Camera", command=self.reset_defaults); btn.pack(side=tk.LEFT, padx=6); _tip(btn, "Reset Camera")

        grid = ttk.Frame(self); grid.pack(fill=tk.X, padx=6)
        LabeledEntry(grid,"fov(deg)",self.fov).pack(side=tk.LEFT, padx=4)
        LabeledEntry(grid,"yaw(deg)",self.yaw).pack(side=tk.LEFT, padx=4)
        LabeledEntry(grid,"pitch(deg)",self.pitch).pack(side=tk.LEFT, padx=4)

        row2 = ttk.Frame(self); row2.pack(fill=tk.X, padx=6, pady=(4,2))
        LabeledEntry(row2,"distance scale ×", self.dist_scale).pack(side=tk.LEFT, padx=4)
        LabeledEntry(row2,"distance override (cm, 0=auto)", self.dist_override_cm).pack(side=tk.LEFT, padx=4)

        self.preset = PresetBar(self, cam_store, self.collect, self.apply, "Camera")
        self.preset.pack(fill=tk.X, pady=4)

    def reset_defaults(self):
        typ = self.app.yarn_tab.yarn_family.get()
        pr = PRESET_DEFAULT.get(typ, (32.0,20.0,-8.0))
        self.fov.set(pr[0]); self.yaw.set(pr[1]); self.pitch.set(pr[2])
        self.dist_scale.set(DIST_SCALE_DEFAULT)
        self.dist_override_cm.set(DIST_OVERRIDE_DEFAULT)

    def collect(self):
        return {
            "fov": _get_var_float(self.fov), "yaw": _get_var_float(self.yaw), "pitch": _get_var_float(self.pitch),
            "dist_scale": _get_var_float(self.dist_scale), "dist_override_cm": _get_var_float(self.dist_override_cm)
        }
    def apply(self, cfg: dict):
        for k,v in cfg.items():
            if hasattr(self, k):
                getattr(self,k).set(v)

class EnvironmentTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.hdri = tk.StringVar(value=HDRI_DEFAULT)
        self.hdri_scale = tk.DoubleVar(value=HDRI_SCALE_DEFAULT)
        self.hdri_rot_x = tk.DoubleVar(value=0.0)
        self.hdri_rot_y = tk.DoubleVar(value=0.0)
        self.hdri_rot_z = tk.DoubleVar(value=0.0)
        self.use_dir_lights = tk.BooleanVar(value=USE_DIR_LIGHTS_DEFAULT)
        self.show_hdri_bg = tk.BooleanVar(value=SHOW_HDRI_BG_DEFAULT)
        
        # Key light parameters
        self.key_intensity = tk.DoubleVar(value=9.0)
        self.key_dir_x = tk.DoubleVar(value=-0.3)
        self.key_dir_y = tk.DoubleVar(value=-1.0)
        self.key_dir_z = tk.DoubleVar(value=-0.12)
        
        # Fill light parameters
        self.fill_intensity = tk.DoubleVar(value=2.0)
        self.fill_dir_x = tk.DoubleVar(value=0.6)
        self.fill_dir_y = tk.DoubleVar(value=1.0)
        self.fill_dir_z = tk.DoubleVar(value=0.18)
        
        # Rim light parameters
        self.rim_intensity = tk.DoubleVar(value=1.2)
        self.rim_dir_x = tk.DoubleVar(value=1.0)
        self.rim_dir_y = tk.DoubleVar(value=-0.25)
        self.rim_dir_z = tk.DoubleVar(value=0.30)

        row = ttk.Frame(self); row.pack(fill=tk.X, pady=(6,2))
        b1 = ttk.Button(row, text="Reset Environment", command=self.reset_defaults); b1.pack(side=tk.LEFT, padx=6); _tip(b1, "Reset Environment")
        b2 = ttk.Button(row, text="Pick HDRI...", command=self._pick_hdri); b2.pack(side=tk.LEFT, padx=6); _tip(b2, "Pick HDRI...")

        grid = ttk.Frame(self); grid.pack(fill=tk.X, padx=6)
        def add(*w):
            r = ttk.Frame(grid); r.pack(fill=tk.X, pady=2)
            for x in w: x.pack(side=tk.LEFT, padx=4)
        add(LabeledEntry(grid,"HDRI path",self.hdri, width=48))
        add(LabeledEntry(grid,"HDRI scale",self.hdri_scale), 
            LabeledEntry(grid,"rot X(deg)",self.hdri_rot_x, width=6),
            LabeledEntry(grid,"rot Y(deg)",self.hdri_rot_y, width=6),
            LabeledEntry(grid,"rot Z(deg)",self.hdri_rot_z, width=6))
        add(LabeledCheck(grid,"Use directional lights",self.use_dir_lights), LabeledCheck(grid,"Show HDRI background",self.show_hdri_bg))
        
        # Directional lights group - 3-point lighting setup
        lights_frame = ttk.Labelframe(self, text="Directional Lights (3-Point Lighting)")
        lights_frame.pack(fill=tk.X, padx=6, pady=(6,2))
        
        # Key light row
        key_row = ttk.Frame(lights_frame); key_row.pack(fill=tk.X, padx=6, pady=4)
        key_lbl = ttk.Label(key_row, text="Key:", width=5, foreground="#B8860B", font=("TkDefaultFont", 9, "bold"))
        key_lbl.pack(side=tk.LEFT, padx=(0,4))
        _tip(key_lbl, "Key:", "KEY LIGHT - The Main Light\n"
             "━━━━━━━━━━━━━━━━━━━━━━━━━\n"
             "• Primary light source, highest intensity\n"
             "• Creates the main shadows and highlights\n"
             "• Usually positioned 45° above and to one side\n"
             "• Sets the overall mood and direction of lighting\n\n"
             "Typical intensity: 1.0 (reference for other lights)")
        LabeledEntry(key_row, "intensity", self.key_intensity, width=6).pack(side=tk.LEFT, padx=2)
        LabeledEntry(key_row, "dir_x", self.key_dir_x, width=6).pack(side=tk.LEFT, padx=2)
        LabeledEntry(key_row, "dir_y", self.key_dir_y, width=6).pack(side=tk.LEFT, padx=2)
        LabeledEntry(key_row, "dir_z", self.key_dir_z, width=6).pack(side=tk.LEFT, padx=2)
        
        # Fill light row
        fill_row = ttk.Frame(lights_frame); fill_row.pack(fill=tk.X, padx=6, pady=4)
        fill_lbl = ttk.Label(fill_row, text="Fill:", width=5, foreground="#4682B4", font=("TkDefaultFont", 9, "bold"))
        fill_lbl.pack(side=tk.LEFT, padx=(0,4))
        _tip(fill_lbl, "Fill:", "FILL LIGHT - Shadow Softener\n"
             "━━━━━━━━━━━━━━━━━━━━━━━━━\n"
             "• Secondary light to reduce harsh shadows\n"
             "• Usually opposite side from key light\n"
             "• Lower intensity than key (ratio 1:2 to 1:4)\n"
             "• Controls contrast and shadow darkness\n\n"
             "Typical intensity: 0.25-0.5 × key light")
        LabeledEntry(fill_row, "intensity", self.fill_intensity, width=6).pack(side=tk.LEFT, padx=2)
        LabeledEntry(fill_row, "dir_x", self.fill_dir_x, width=6).pack(side=tk.LEFT, padx=2)
        LabeledEntry(fill_row, "dir_y", self.fill_dir_y, width=6).pack(side=tk.LEFT, padx=2)
        LabeledEntry(fill_row, "dir_z", self.fill_dir_z, width=6).pack(side=tk.LEFT, padx=2)
        
        # Rim light row
        rim_row = ttk.Frame(lights_frame); rim_row.pack(fill=tk.X, padx=6, pady=4)
        rim_lbl = ttk.Label(rim_row, text="Rim:", width=5, foreground="#8B4513", font=("TkDefaultFont", 9, "bold"))
        rim_lbl.pack(side=tk.LEFT, padx=(0,4))
        _tip(rim_lbl, "Rim:", "RIM LIGHT - Edge Separator\n"
             "━━━━━━━━━━━━━━━━━━━━━━━━━\n"
             "• Back light creating edge highlights\n"
             "• Separates subject from background\n"
             "• Positioned behind and above subject\n"
             "• Creates a 'halo' or outline effect\n"
             "• Also called 'hair light' or 'back light'\n\n"
             "Typical intensity: 0.5-1.0 × key light")
        LabeledEntry(rim_row, "intensity", self.rim_intensity, width=6).pack(side=tk.LEFT, padx=2)
        LabeledEntry(rim_row, "dir_x", self.rim_dir_x, width=6).pack(side=tk.LEFT, padx=2)
        LabeledEntry(rim_row, "dir_y", self.rim_dir_y, width=6).pack(side=tk.LEFT, padx=2)
        LabeledEntry(rim_row, "dir_z", self.rim_dir_z, width=6).pack(side=tk.LEFT, padx=2)

        self.preset = PresetBar(self, env_store, self.collect, self.apply, "Environment")
        self.preset.pack(fill=tk.X, pady=4)

    def _pick_hdri(self):
        p = filedialog.askopenfilename(title="Select HDRI (.exr)", filetypes=[("EXR images","*.exr *.hdr"), ("All files","*.*")])
        if p: self.hdri.set(p)

    def reset_defaults(self):
        self.hdri.set(HDRI_DEFAULT); self.hdri_scale.set(HDRI_SCALE_DEFAULT)
        self.hdri_rot_x.set(0.0); self.hdri_rot_y.set(0.0); self.hdri_rot_z.set(0.0)
        self.use_dir_lights.set(USE_DIR_LIGHTS_DEFAULT); self.show_hdri_bg.set(SHOW_HDRI_BG_DEFAULT)
        self.key_intensity.set(9.0); self.key_dir_x.set(-0.3); self.key_dir_y.set(-1.0); self.key_dir_z.set(-0.12)
        self.fill_intensity.set(2.0); self.fill_dir_x.set(0.6); self.fill_dir_y.set(1.0); self.fill_dir_z.set(0.18)
        self.rim_intensity.set(1.2); self.rim_dir_x.set(1.0); self.rim_dir_y.set(-0.25); self.rim_dir_z.set(0.30)

    def collect(self):
        return {
            "hdri": self.hdri.get(), "hdri_scale": _get_var_float(self.hdri_scale), 
            "hdri_rot_x": _get_var_float(self.hdri_rot_x), "hdri_rot_y": _get_var_float(self.hdri_rot_y), 
            "hdri_rot_z": _get_var_float(self.hdri_rot_z),
            "use_dir_lights": self.use_dir_lights.get(), "show_hdri_bg": self.show_hdri_bg.get(),
            "key_intensity": _get_var_float(self.key_intensity), "key_dir_x": _get_var_float(self.key_dir_x),
            "key_dir_y": _get_var_float(self.key_dir_y), "key_dir_z": _get_var_float(self.key_dir_z),
            "fill_intensity": _get_var_float(self.fill_intensity), "fill_dir_x": _get_var_float(self.fill_dir_x),
            "fill_dir_y": _get_var_float(self.fill_dir_y), "fill_dir_z": _get_var_float(self.fill_dir_z),
            "rim_intensity": _get_var_float(self.rim_intensity), "rim_dir_x": _get_var_float(self.rim_dir_x),
            "rim_dir_y": _get_var_float(self.rim_dir_y), "rim_dir_z": _get_var_float(self.rim_dir_z)
        }
    def apply(self, cfg: dict):
        for k,v in cfg.items():
            if hasattr(self, k):
                getattr(self,k).set(v)

class RenderTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app

        # --- Dynamic materials (from materials.py) ---
        self.specs = MAT.available_material_specs()
        self.key_by_label = {s.label: s.key for s in self.specs}
        labels = [s.label for s in self.specs]

        self.material_label = tk.StringVar(value=(labels[0] if labels else "Diffuse (RGB)"))
        self.material_key   = self.key_by_label.get(self.material_label.get(), "diffuse")

        # Param state per material key -> dict(name->tk.Variable)
        self.param_vars: Dict[str, Dict[str, tk.Variable]] = {}

        # Top bar
        row = ttk.Frame(self); row.pack(fill=tk.X, pady=(6,2))
        b = ttk.Button(row, text="Reset Render", command=self.reset_defaults); b.pack(side=tk.LEFT, padx=6); _tip(b, "Reset Render")
        b2 = ttk.Button(row, text="Save Scene", command=self.app.actions_save_scene); b2.pack(side=tk.LEFT, padx=6); _tip(b2, "Save Scene")

        # Material selector
        grid = ttk.Frame(self); grid.pack(fill=tk.X, padx=6)
        lbl = ttk.Label(grid, text="Material"); lbl.pack(side=tk.LEFT, padx=(0,6)); _tip(lbl, "Material")
        self.cb = ttk.Combobox(grid, values=labels, state="readonly", width=32, textvariable=self.material_label)
        self.cb.pack(side=tk.LEFT, padx=(0,8)); _tip(self.cb, "Material")
        self.cb.bind("<<ComboboxSelected>>", self._on_mat_change)

        # Container for parameter widgets (rebuilt on change)
        self.params_container = ttk.Frame(self); self.params_container.pack(fill=tk.X, padx=6, pady=(6,4))

        # Film settings
        size = ttk.Frame(self); size.pack(fill=tk.X, padx=6, pady=(4,2))
        self.width = tk.IntVar(value=2048); self.height = tk.IntVar(value=360); self.spp = tk.IntVar(value=4096)
        self.batch_size = tk.IntVar(value=1)
        lblf = ttk.Label(size, text="Film"); lblf.pack(side=tk.LEFT, padx=(0,6)); _tip(lblf, "width(px)")
        LabeledEntry(size, "width(px)", self.width).pack(side=tk.LEFT, padx=4)
        LabeledEntry(size, "height(px)", self.height).pack(side=tk.LEFT, padx=4)
        LabeledEntry(size, "spp", self.spp).pack(side=tk.LEFT, padx=4)
        LabeledEntry(size, "batch", self.batch_size).pack(side=tk.LEFT, padx=4)
        
        # Ply color rendering option
        ply_row = ttk.Frame(self); ply_row.pack(fill=tk.X, padx=6, pady=(4,2))
        self.use_ply_colors = tk.BooleanVar(value=False)
        ply_cb = ttk.Checkbutton(ply_row, text="Render with Ply Colors (from Wavelets tab)", 
                                  variable=self.use_ply_colors)
        ply_cb.pack(side=tk.LEFT)
        _tip(ply_cb, "When enabled, each ply will be rendered with its custom color from the Wavelets tab")

        # Presets
        self.preset = PresetBar(self, rnd_store, self.collect, self.apply, "Render")
        self.preset.pack(fill=tk.X, pady=4)

        # Build initial param widgets
        self._rebuild_param_fields()

    # --- UI building helpers ---
    def _ensure_param_vars(self, key: str):
        if key in self.param_vars: return
        spec = MAT.get_spec(key)
        d: Dict[str, tk.Variable] = {}
        for p in spec.params:
            if p.kind == "color":
                d[p.name] = tk.StringVar(value="{}, {}, {}".format(*p.default))
            elif p.kind == "path":
                d[p.name] = tk.StringVar(value=str(p.default))
            else:  # float
                d[p.name] = tk.DoubleVar(value=float(p.default))
        self.param_vars[key] = d

    def _parse_color(self, s: str) -> List[float]:
        try:
            parts = [float(x) for x in s.replace(";",",").split(",")]
            if len(parts) >= 3:
                return parts[:3]
        except Exception:
            pass
        return [0.75,0.75,0.75]

    def _rebuild_param_fields(self):
        for c in self.params_container.winfo_children():
            c.destroy()
        self.material_key = self.key_by_label.get(self.material_label.get(), "diffuse")
        self._ensure_param_vars(self.material_key)
        spec = MAT.get_spec(self.material_key)
        # One row of widgets; simple and compact
        row = ttk.Frame(self.params_container); row.pack(fill=tk.X)
        for p in spec.params:
            if p.kind == "color":
                frm = ttk.Frame(row); frm.pack(side=tk.LEFT, padx=4)
                lab = ttk.Label(frm, text=p.label); lab.pack(side=tk.TOP, anchor="w"); _mat_tip(lab, self.material_key, p.label, "RGB color as 'r,g,b'")
                ent = ttk.Entry(frm, textvariable=self.param_vars[self.material_key][p.name], width=18); ent.pack(side=tk.TOP); _mat_tip(ent, self.material_key, p.label, "RGB color as 'r,g,b'")
            elif p.kind == "path":
                frm = ttk.Frame(row); frm.pack(side=tk.LEFT, padx=4)
                lab = ttk.Label(frm, text=p.label); lab.pack(side=tk.TOP, anchor="w"); _mat_tip(lab, self.material_key, p.label, "File path")
                ent = ttk.Entry(frm, textvariable=self.param_vars[self.material_key][p.name], width=40); ent.pack(side=tk.LEFT); _mat_tip(ent, self.material_key, p.label, "File path")
                def pick_path(var=self.param_vars[self.material_key][p.name]):
                    path = filedialog.askopenfilename(title="Select CSV", filetypes=[("CSV files","*.csv"),("All files","*.*")])
                    if path: var.set(path)
                btn = ttk.Button(frm, text="Browse…", command=pick_path); btn.pack(side=tk.LEFT, padx=(6,0)); _mat_tip(btn, self.material_key, p.label, "Pick a file")
            else:  # float
                w = LabeledEntry(row, p.label, self.param_vars[self.material_key][p.name])
                w.pack(side=tk.LEFT, padx=4)
                # rebind with material-aware tips
                lbl, ent = w.winfo_children()
                _mat_tip(lbl, self.material_key, p.label)
                _mat_tip(ent, self.material_key, p.label)

        # Auto-variant hint
        if ("spectral" not in mi.variant()) and self.material_key == "tabulated_spectral":
            warn = ttk.Label(self.params_container, foreground="crimson",
                             text="This material requires a spectral Mitsuba variant. The app will auto-switch.")
            warn.pack(fill=tk.X, pady=(6,0))

    def _on_mat_change(self, *_):
        self._rebuild_param_fields()
        # If tabular spectral, auto-switch the app variant to a spectral one
        if self.material_key == "tabulated_spectral":
            self.app.ensure_spectral_variant()

    def set_default_color(self, rgb):
        spec = MAT.get_spec(self.material_key)
        for p in spec.params:
            if p.kind == "color":
                self.param_vars[self.material_key][p.name].set("{}, {}, {}".format(*rgb))
                break

    def reset_defaults(self):
        self.width.set(2048); self.height.set(360); self.spp.set(4096)
        self.batch_size.set(1)
        self._rebuild_param_fields()

    def _collect_params(self) -> Dict[str, Any]:
        spec = MAT.get_spec(self.material_key)
        vals: Dict[str, Any] = {}
        for p in spec.params:
            v = self.param_vars[self.material_key][p.name].get()
            if p.kind == "color":
                vals[p.name] = self._parse_color(v)
            elif p.kind in ("float",):
                try: vals[p.name] = _safe_eval_number(v, float(p.default))
                except Exception: vals[p.name] = float(p.default)
            else:  # path
                vals[p.name] = str(v)
        return vals

    def collect(self) -> dict:
        return {
            "material_key": self.material_key,
            "params": self._collect_params(),
            "width": _get_var_int(self.width), "height": _get_var_int(self.height), "spp": _get_var_int(self.spp),
            "batch_size": _get_var_int(self.batch_size),
            "use_ply_colors": self.use_ply_colors.get(),
        }

    def apply(self, cfg: dict):
        key = cfg.get("material_key") or cfg.get("material") or "diffuse"
        label_new = MAT.get_spec(key).label if key in (s.key for s in self.specs) else self.material_label.get()
        self.material_label.set(label_new)
        self.material_key = self.key_by_label.get(label_new, "diffuse")
        self._ensure_param_vars(self.material_key)
        for k, v in (cfg.get("params") or {}).items():
            if k in self.param_vars[self.material_key]:
                var = self.param_vars[self.material_key][k]
                if isinstance(var, tk.DoubleVar):
                    try: var.set(float(v))
                    except Exception: pass
                else:
                    if isinstance(v, (list, tuple)) and len(v) >= 3:
                        var.set("{}, {}, {}".format(*v[:3]))
                    else:
                        var.set(str(v))
        self.width.set(int(cfg.get("width", self.width.get())))
        self.height.set(int(cfg.get("height", self.height.get())))
        self.spp.set(int(cfg.get("spp", self.spp.get())))
        self.batch_size.set(int(cfg.get("batch_size", 1)))
        self._rebuild_param_fields()

    def refresh_materials(self):
        # re-query the (possibly reloaded) materials module
        self.specs = MAT.available_material_specs()
        self.key_by_label = {s.label: s.key for s in self.specs}
        labels = [s.label for s in self.specs]

        # keep selection if still valid, else choose the first available
        current_key = self.material_key
        if current_key not in [s.key for s in self.specs]:
            new_label = labels[0] if labels else ""
            self.material_label.set(new_label)
            self.material_key = self.key_by_label.get(new_label, current_key)

        # update the combobox values and rebuild param widgets
        self.cb.configure(values=labels)
        self._rebuild_param_fields()

class WeaveTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.use_current_yarn = tk.BooleanVar(value=True)
        self.base_yarn_cfg = tk.StringVar(value='')
        self.Nwarp = tk.IntVar(value=5); self.Nweft = tk.IntVar(value=5)
        self.EPC = tk.DoubleVar(value=12.0); self.PPC = tk.DoubleVar(value=12.0)
        self.spacing_scale_warp = tk.DoubleVar(value=1.0)
        self.spacing_scale_weft = tk.DoubleVar(value=1.0)
        self.yarn_amp_mult = tk.DoubleVar(value=1.0)
        self.family = tk.StringVar(value='plain')
        self.twill_o = tk.IntVar(value=2); self.twill_u = tk.IntVar(value=2); self.twill_step = tk.IntVar(value=1)
        self.satin_h = tk.IntVar(value=5); self.satin_step = tk.IntVar(value=2)
        self.basket_w = tk.IntVar(value=2); self.basket_f = tk.IntVar(value=2)
        self.auto_crimp = tk.BooleanVar(value=True)
        self.crimp_scale = tk.DoubleVar(value=0.7); self.bend_diam_mult = tk.DoubleVar(value=4.0)
        self.crimp_amp_cm = tk.DoubleVar(value=0.02); self.min_bend_radius_cm = tk.DoubleVar(value=0.1)
        self.max_workers = tk.IntVar(value=max(2, os.cpu_count() or 4))

        # --- NEW: tileability controls ---
        self.tile_enable = tk.BooleanVar(value=False)
        self.tile_use_unit_cell = tk.BooleanVar(value=True)
        self.tile_periodic_fibers = tk.BooleanVar(value=True)     # s=0, Rmin=1, no hairs/loops
        self.tile_phaselock = tk.BooleanVar(value=False)          # lock twist pitch to k turns/cell
        self.tile_k_turns = tk.IntVar(value=1)
        self.tile_axis = tk.StringVar(value="auto")               # 'auto'|'warp'|'weft'
        self.tile_disable_jitter = tk.BooleanVar(value=True)      # stop per-tile random rotation

        row = ttk.Frame(self); row.pack(fill=tk.X, pady=(6,2))
        b = ttk.Button(row, text="Reset Weave", command=self.reset_defaults); b.pack(side=tk.LEFT, padx=6); _tip(b, "Reset Weave")

        src = ttk.Frame(self); src.pack(fill=tk.X, padx=6)
        w1 = LabeledCheck(src,"Use Yarn tab as base", self.use_current_yarn); w1.pack(side=tk.LEFT, padx=4); _tip(w1, "Use Yarn tab as base")
        names = ['<none>'] + yarn_store.names()
        w2 = LabeledCombo(src,"Base yarn preset", self.base_yarn_cfg, names); w2.pack(side=tk.LEFT, padx=6); _tip(w2, "Base yarn preset")

        counts = ttk.Frame(self); counts.pack(fill=tk.X, padx=6, pady=(2,2))
        w3 = LabeledEntry(counts,"Nwarp",self.Nwarp); w3.pack(side=tk.LEFT, padx=4); _tip(w3, "Nwarp")
        w4 = LabeledEntry(counts,"Nweft",self.Nweft); w4.pack(side=tk.LEFT, padx=4); _tip(w4, "Nweft")
        w5 = LabeledEntry(counts,"EPC(1/cm)",self.EPC); w5.pack(side=tk.LEFT, padx=4); _tip(w5, "EPC(1/cm)")
        w6 = LabeledEntry(counts,"PPC(1/cm)",self.PPC); w6.pack(side=tk.LEFT, padx=4); _tip(w6, "PPC(1/cm)")

        spacing = ttk.Frame(self); spacing.pack(fill=tk.X, padx=6, pady=(2,2))
        w7 = LabeledEntry(spacing,"warp spacing ×",self.spacing_scale_warp); w7.pack(side=tk.LEFT, padx=4); _tip(w7, "warp spacing ×")
        w8 = LabeledEntry(spacing,"weft spacing ×",self.spacing_scale_weft); w8.pack(side=tk.LEFT, padx=4); _tip(w8, "weft spacing ×")
        w9 = LabeledEntry(spacing,"yarn amplitude ×",self.yarn_amp_mult); w9.pack(side=tk.LEFT, padx=4); _tip(w9, "yarn amplitude ×")

        pat = ttk.Frame(self); pat.pack(fill=tk.X, padx=6, pady=(2,2))
        LabeledCombo(pat,"Weave",self.family, ['plain','twill','satin','basket']).pack(side=tk.LEFT, padx=4)
        self.family.trace_add("write", lambda *_: self._refresh_pattern_fields())

        self.pat_params = ttk.Frame(self); self.pat_params.pack(fill=tk.X, padx=6, pady=(2,2))
        self._refresh_pattern_fields()

        cr = ttk.Frame(self); cr.pack(fill=tk.X, padx=6, pady=(2,2))
        LabeledCheck(cr,"Auto crimp/bend",self.auto_crimp).pack(side=tk.LEFT, padx=4)
        self.auto_crimp.trace_add("write", lambda *_: self._refresh_crimp_fields())

        self.crimp_params = ttk.Frame(self); self.crimp_params.pack(fill=tk.X, padx=6, pady=(2,2))
        self._refresh_crimp_fields()

        # --- NEW: Tileability group ---
        til = ttk.Labelframe(self, text="Tileable / Unit-Cell"); til.pack(fill=tk.X, padx=6, pady=(6,2))
        LabeledCheck(til,"Tileable geometry", self.tile_enable).pack(side=tk.LEFT, padx=6)
        LabeledCheck(til,"Use minimal unit cell", self.tile_use_unit_cell).pack(side=tk.LEFT, padx=6)
        LabeledCheck(til,"Periodic fibers (no migration/loops/hairs)", self.tile_periodic_fibers).pack(side=tk.LEFT, padx=6)
        LabeledCheck(til,"Phase-lock twist (k turns/cell)", self.tile_phaselock).pack(side=tk.LEFT, padx=6)
        LabeledEntry(til,"k", self.tile_k_turns).pack(side=tk.LEFT, padx=6)
        LabeledCombo(til,"axis", self.tile_axis, ["auto","warp","weft"]).pack(side=tk.LEFT, padx=6)
        LabeledCheck(til,"Disable phase jitter", self.tile_disable_jitter).pack(side=tk.LEFT, padx=6)

        par = ttk.Frame(self); par.pack(fill=tk.X, padx=6, pady=(2,2))
        LabeledEntry(par,"Build threads", self.max_workers).pack(side=tk.LEFT, padx=4)

        self.preset = PresetBar(self, weave_store, self.collect, self.apply, "Weave")
        self.preset.pack(fill=tk.X, pady=4)

        bar = ttk.Frame(self); bar.pack(fill=tk.X, pady=(6,2))
        b1 = ttk.Button(bar, text="Build Weave Curves", command=self.app.actions_build_weave); b1.pack(side=tk.LEFT, padx=4); _tip(b1, "Build Weave Curves")
        b2 = ttk.Button(bar, text="Load Weave Curves", command=self.app.actions_load_weave_curves); b2.pack(side=tk.LEFT, padx=4); _tip(b2, "Load Weave Curves")
        b3 = ttk.Button(bar, text="Preview Weave (Low Res)", command=lambda: self.app.actions_render_weave(low_res=True)); b3.pack(side=tk.LEFT, padx=4); _tip(b3, "Preview Weave (Low Res)")
        b4 = ttk.Button(bar, text="Full Render Weave", command=lambda: self.app.actions_render_weave(low_res=False)); b4.pack(side=tk.LEFT, padx=4); _tip(b4, "Full Render Weave")
        b5 = ttk.Button(bar, text="Save Image", command=self.app.actions_save_image); b5.pack(side=tk.LEFT, padx=4); _tip(b5, "Save Image")
        b6 = ttk.Button(bar, text="Save Weave Curves", command=self.app.actions_save_weave_curves); b6.pack(side=tk.LEFT, padx=4); _tip(b6, "Save Weave Curves")
        b7 = ttk.Button(bar, text="Save Scene", command=self.app.actions_save_scene); b7.pack(side=tk.LEFT, padx=4); _tip(b7, "Save Scene")

    def _refresh_pattern_fields(self):
        for c in self.pat_params.winfo_children(): c.destroy()
        fam = self.family.get()
        if fam == 'twill':
            LabeledEntry(self.pat_params,"twill over",self.twill_o).pack(side=tk.LEFT, padx=4)
            LabeledEntry(self.pat_params,"twill under",self.twill_u).pack(side=tk.LEFT, padx=4)
            LabeledEntry(self.pat_params,"twill step",self.twill_step).pack(side=tk.LEFT, padx=4)
        elif fam == 'satin':
            LabeledEntry(self.pat_params,"harness",self.satin_h).pack(side=tk.LEFT, padx=4)
            LabeledEntry(self.pat_params,"satin step",self.satin_step).pack(side=tk.LEFT, padx=4)
        elif fam == 'basket':
            LabeledEntry(self.pat_params,"warp group",self.basket_w).pack(side=tk.LEFT, padx=4)
            LabeledEntry(self.pat_params,"weft group",self.basket_f).pack(side=tk.LEFT, padx=4)

    def _refresh_crimp_fields(self):
        for c in self.crimp_params.winfo_children(): c.destroy()
        if self.auto_crimp.get():
            LabeledEntry(self.crimp_params,"crimp × yarn_r",self.crimp_scale).pack(side=tk.LEFT, padx=4)
            LabeledEntry(self.crimp_params,"Rmin × (2·yarn_r)",self.bend_diam_mult).pack(side=tk.LEFT, padx=4)
        else:
            LabeledEntry(self.crimp_params,"crimp_amp(cm)",self.crimp_amp_cm).pack(side=tk.LEFT, padx=4)
            LabeledEntry(self.crimp_params,"min_bend_R(cm)",self.min_bend_radius_cm).pack(side=tk.LEFT, padx=4)

    def reset_defaults(self):
        self.use_current_yarn.set(True); self.base_yarn_cfg.set('')
        self.Nwarp.set(5); self.Nweft.set(5); self.EPC.set(12.0); self.PPC.set(12.0)
        self.spacing_scale_warp.set(1.0); self.spacing_scale_weft.set(1.0); self.yarn_amp_mult.set(1.0)
        self.family.set('plain')
        self.twill_o.set(2); self.twill_u.set(2); self.twill_step.set(1)
        self.satin_h.set(5); self.satin_step.set(2)
        self.basket_w.set(2); self.basket_f.set(2)
        self.auto_crimp.set(True); self.crimp_scale.set(0.7); self.bend_diam_mult.set(4.0)
        self.crimp_amp_cm.set(0.02); self.min_bend_radius_cm.set(0.1)
        self.max_workers.set(max(2, os.cpu_count() or 4))
        # tile defaults
        self.tile_enable.set(False)
        self.tile_use_unit_cell.set(True)
        self.tile_periodic_fibers.set(True)
        self.tile_phaselock.set(False)
        self.tile_k_turns.set(1)
        self.tile_axis.set("auto")
        self.tile_disable_jitter.set(True)

    def collect(self) -> dict:
        base = {
            "use_current_yarn": self.use_current_yarn.get(),
            "base_yarn_config": self.base_yarn_cfg.get(),
            "Nwarp": _get_var_int(self.Nwarp), "Nweft": _get_var_int(self.Nweft), 
            "EPC": _get_var_float(self.EPC), "PPC": _get_var_float(self.PPC),
            "family": self.family.get(),
            "auto_crimp": self.auto_crimp.get(),
            "crimp_scale": _get_var_float(self.crimp_scale), "bend_diam_mult": _get_var_float(self.bend_diam_mult),
            "crimp_amp_cm": _get_var_float(self.crimp_amp_cm), "min_bend_radius_cm": _get_var_float(self.min_bend_radius_cm),
            "spacing_scale_warp": _get_var_float(self.spacing_scale_warp), "spacing_scale_weft": _get_var_float(self.spacing_scale_weft),
            "yarn_amp_mult": _get_var_float(self.yarn_amp_mult),
            "max_workers": _get_var_int(self.max_workers),
            # NEW:
            "tile_enable": self.tile_enable.get(),
            "tile_use_unit_cell": self.tile_use_unit_cell.get(),
            "tile_periodic_fibers": self.tile_periodic_fibers.get(),
            "tile_phaselock": self.tile_phaselock.get(),
            "tile_k_turns": _get_var_int(self.tile_k_turns),
            "tile_axis": self.tile_axis.get(),
            "tile_disable_jitter": self.tile_disable_jitter.get()
        }
        if self.family.get() == 'twill':
            base.update({"twill_o":_get_var_int(self.twill_o),"twill_u":_get_var_int(self.twill_u),"twill_step":_get_var_int(self.twill_step)})
        elif self.family.get() == 'satin':
            base.update({"satin_h":_get_var_int(self.satin_h),"satin_step":_get_var_int(self.satin_step)})
        elif self.family.get() == 'basket':
            base.update({"basket_w":_get_var_int(self.basket_w),"basket_f":_get_var_int(self.basket_f)})
        return base

    def apply(self, cfg: dict):
        for k,v in cfg.items():
            if hasattr(self, k):
                try: getattr(self,k).set(v)
                except Exception: pass
        self._refresh_pattern_fields()
        self._refresh_crimp_fields()


class WaveletTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.location_cm = tk.DoubleVar(value=0.5)
        self.shape_name = tk.StringVar(value="circular")
        self.shape_param_vars = {}  # Dict mapping param_name -> tk.StringVar (populated dynamically)
        self.n_coeffs = tk.IntVar(value=8)
        self.resolution = tk.IntVar(value=96)
        self.relax = tk.BooleanVar(value=False)  # Default OFF - use exact positions from yarn generation
        self.merge_overlaps = tk.BooleanVar(value=False)  # Combine overlapping fibers into single shapes
        self.coherence_radius = tk.StringVar(value="")
        self.wavelength_nm = tk.DoubleVar(value=380.0)  # Shortest visible wavelength (conservative)
        self.fiber_material = tk.StringVar(value="cotton")  # Default - will sync with yarn tab
        self.relax_iters = tk.IntVar(value=100)
        self.relax_gap = tk.DoubleVar(value=0.0)
        self.compression = tk.DoubleVar(value=0.1)
        self.placement = tk.StringVar(value="Center")
        self.placement_angle = tk.DoubleVar(value=0.0)
        self.detected_fiber_radius = tk.StringVar(value="-")
        
        # ========== NEW: Comprehensive Optical Properties ==========
        # Core optical (birefringent)
        self.n_parallel = tk.DoubleVar(value=1.55)
        self.n_perpendicular = tk.DoubleVar(value=1.55)
        self.n_imaginary = tk.DoubleVar(value=0.0)
        # Dispersion (Cauchy model)
        self.cauchy_A = tk.DoubleVar(value=1.55)
        self.cauchy_B = tk.DoubleVar(value=0.006)
        self.cauchy_C = tk.DoubleVar(value=-1e-5)
        # Roughness
        self.roughness_longitudinal = tk.DoubleVar(value=0.1)
        self.roughness_azimuthal = tk.DoubleVar(value=0.3)
        self.roughness_rms_nm = tk.DoubleVar(value=10.0)
        # Scattering
        self.subsurface_scattering = tk.DoubleVar(value=0.0)
        self.anisotropy_g = tk.DoubleVar(value=0.0)
        
        # ========== NEW: Dye Properties ==========
        self.dye_type = tk.StringVar(value="none")
        self.dye_concentration = tk.DoubleVar(value=0.0)
        self.dye_depth_of_shade = tk.DoubleVar(value=1.0)
        self.dye_extinction = tk.DoubleVar(value=0.01)
        self.dye_peak_wavelength = tk.DoubleVar(value=550.0)
        self.dye_bandwidth = tk.DoubleVar(value=100.0)
        self.dye_absorption_r = tk.DoubleVar(value=0.0)
        self.dye_absorption_g = tk.DoubleVar(value=0.0)
        self.dye_absorption_b = tk.DoubleVar(value=0.0)
        self.dye_penetration_depth = tk.DoubleVar(value=0.0)
        
        # ========== NEW: Coating Properties ==========
        self.coating_type = tk.StringVar(value="none")
        self.coating_thickness = tk.DoubleVar(value=0.0)
        self.coating_ior = tk.DoubleVar(value=1.5)
        self.coating_ior_imaginary = tk.DoubleVar(value=0.0)
        self.coating_roughness_nm = tk.DoubleVar(value=0.0)
        self.coating_coverage = tk.DoubleVar(value=1.0)
        
        # ========== NEW: Surface Microstructure Properties ==========
        # Scale/cuticle pattern classification
        self.scale_pattern = tk.StringVar(value="none")
        self.scale_margin = tk.StringVar(value="smooth")
        self.scale_distance = tk.StringVar(value="none")
        # Physical scale dimensions (micrometers)
        self.scale_height_um = tk.DoubleVar(value=0.0)
        self.scale_length_um = tk.DoubleVar(value=0.0)
        self.scale_angle_deg = tk.DoubleVar(value=0.0)
        self.scale_overlap_percent = tk.DoubleVar(value=0.0)
        # Surface roughness measurements
        self.surface_roughness_rms_nm = tk.DoubleVar(value=10.0)
        self.surface_roughness_ra_nm = tk.DoubleVar(value=8.0)
        self.surface_roughness_rz_nm = tk.DoubleVar(value=40.0)
        self.surface_roughness_rsk = tk.DoubleVar(value=0.0)
        self.surface_roughness_rku = tk.DoubleVar(value=3.0)
        # Spatial frequency content
        self.correlation_length_um = tk.DoubleVar(value=1.0)
        self.fractal_dimension = tk.DoubleVar(value=2.1)
        # PSD parameters for wave optics
        self.psd_amplitude = tk.DoubleVar(value=1.0)
        self.psd_exponent = tk.DoubleVar(value=-2.0)
        
        # ========== NEW: Layer Properties (for custom layers) ==========
        self.enable_custom_layers = tk.BooleanVar(value=False)
        self.layer_count = tk.IntVar(value=0)
        self.layer_definitions = []  # Will hold layer parameter dicts
        
        # ========== NEW: Void Properties ==========
        self.enable_voids = tk.BooleanVar(value=True)  # Use shape-default voids
        self.void_medium_ior = tk.DoubleVar(value=1.0)  # Air inside voids by default
        
        # ========== NEW: Physical Properties ==========
        self.fiber_density = tk.DoubleVar(value=1.5)
        self.fiber_diameter_um = tk.DoubleVar(value=10.0)
        
        # Export settings
        self.export_dir_name = tk.StringVar(value="yarn_distribution")
        # Default to sim_io/shape_distributions
        default_export_path = Path(__file__).parent.parent / "sim_io" / "shape_distributions"
        self.export_base_path = tk.StringVar(value=str(default_export_path))
        self.export_single = tk.BooleanVar(value=True)
        self.export_multi = tk.BooleanVar(value=True)
        self.export_ply = tk.BooleanVar(value=True)
        self.export_yarn = tk.BooleanVar(value=True)
        
        # Multi-fiber bundle export settings - list of bundle configurations
        # Each bundle is a dict with: name, mode, fiber_count, packing_density, rotation_var, rotation_std
        self.bundle_list = []  # List of bundle config dicts
        self._init_default_bundle()  # Add one default bundle
        
        # Legacy vars for backward compatibility with config save/load
        self.multi_bundle_count = tk.IntVar(value=1)
        self.multi_bundle_mode = tk.StringVar(value="sampled")
        self.stat_fiber_count_min = tk.IntVar(value=5)
        self.stat_fiber_count_max = tk.IntVar(value=20)
        self.stat_packing_density_min = tk.DoubleVar(value=0.3)
        self.stat_packing_density_max = tk.DoubleVar(value=0.7)
        self.stat_include_rotation_var = tk.BooleanVar(value=True)
        self.stat_rotation_std_deg = tk.DoubleVar(value=15.0)
        
        # Create scrollable container for all the controls
        canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        self.scrollable_frame = ttk.Frame(canvas)
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Mouse wheel scrolling
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # ================== UI LAYOUT ==================
        # Use scrollable_frame as parent for all controls
        parent_frame = self.scrollable_frame
        
        # === Basic Settings Section ===
        basic_frame = ttk.LabelFrame(parent_frame, text="Basic Settings")
        basic_frame.pack(fill=tk.X, padx=8, pady=4)
        
        top = ttk.Frame(basic_frame); top.pack(fill=tk.X, padx=6, pady=4)
        lbl = ttk.Label(top, text="Z location (cm):")
        lbl.pack(side=tk.LEFT)
        _tip(lbl, "Z location (cm)")
        ent = ttk.Entry(top, textvariable=self.location_cm, width=10)
        ent.pack(side=tk.LEFT, padx=6)
        _tip(ent, "Z location (cm)")
        
        row2 = ttk.Frame(basic_frame); row2.pack(fill=tk.X, padx=6, pady=4)
        LabeledCombo(row2, "Fiber Shape", self.shape_name, [
            'circular', 'ellipse', 'trilobal', 'dog_bone', 'square', 'scalloped',
            'kidney', 'serrated_oval', 'rounded_triangle', 'polygonal', 'oval_with_scales',
            'flat_oval_convoluted', 'circular_serrated', 'lima_bean_smooth', 'lima_bean_serrated',
            'lobular', 'flat_broad', 'star_concertina', 'collapsed_tube', 'square_with_voids'
        ], on_change=self._on_shape_change).pack(side=tk.LEFT, padx=4)
        
        # Dynamic shape parameters frame - will be populated based on selected shape
        self.shape_params_frame = ttk.Frame(row2)
        self.shape_params_frame.pack(side=tk.LEFT, padx=4)
        self.shape_param_vars = {}  # Dict mapping param_name -> tk.StringVar
        self._rebuild_shape_params()
        
        LabeledEntry(row2, "Wavelet Coeffs", self.n_coeffs).pack(side=tk.LEFT, padx=4)
        LabeledEntry(row2, "Render Res", self.resolution).pack(side=tk.LEFT, padx=4)
        
        row3 = ttk.Frame(basic_frame); row3.pack(fill=tk.X, padx=6, pady=4)
        LabeledCheck(row3, "Relax Overlaps", self.relax).pack(side=tk.LEFT, padx=4)
        LabeledCheck(row3, "Merge Overlaps", self.merge_overlaps).pack(side=tk.LEFT, padx=4)
        LabeledEntry(row3, "Relax Iters", self.relax_iters).pack(side=tk.LEFT, padx=4)
        LabeledEntry(row3, "Relax Gap (μm)", self.relax_gap).pack(side=tk.LEFT, padx=4)
        LabeledEntry(row3, "Compression", self.compression).pack(side=tk.LEFT, padx=4)
        
        # Coherence Radius
        cr_frame = ttk.Frame(row3); cr_frame.pack(side=tk.LEFT, padx=4)
        cr_lbl = ttk.Label(cr_frame, text="Coherence R (μm)")
        cr_lbl.pack(side=tk.LEFT, padx=(0,6))
        _tip(cr_lbl, "Coherence R (μm)")
        cr_ent = ttk.Entry(cr_frame, textvariable=self.coherence_radius, width=10)
        cr_ent.pack(side=tk.LEFT)
        _tip(cr_ent, "Coherence R (μm)")
        
        row4 = ttk.Frame(basic_frame); row4.pack(fill=tk.X, padx=6, pady=4)
        LabeledCombo(row4, "Placement", self.placement, ['Center', 'Centroid', 'Perimeter']).pack(side=tk.LEFT, padx=4)
        LabeledEntry(row4, "Angle (deg)", self.placement_angle).pack(side=tk.LEFT, padx=4)
        
        row5 = ttk.Frame(basic_frame); row5.pack(fill=tk.X, padx=6, pady=4)
        dfr_lbl = ttk.Label(row5, text="Detected Fiber Radius (μm):")
        dfr_lbl.pack(side=tk.LEFT, padx=(0,6))
        _tip(dfr_lbl, "Detected Fiber Radius (μm):", "Average fiber radius detected from loaded yarn curves")
        dfr_val = ttk.Label(row5, textvariable=self.detected_fiber_radius, font=("Consolas", 10, "bold"))
        dfr_val.pack(side=tk.LEFT)
        _tip(dfr_val, "Detected Fiber Radius (μm):", "Fiber radius in micrometers (computed from yarn geometry)")
        
        # === Optical Properties Section ===
        optical_frame = ttk.LabelFrame(parent_frame, text="Optical Properties (Wave & Ray)")
        optical_frame.pack(fill=tk.X, padx=8, pady=4)
        _tip(optical_frame, "Optical properties for both wave-based (BEM/FDTD) and ray-based (Mitsuba) simulations")
        
        # Material preset + wavelength
        opt_row1 = ttk.Frame(optical_frame); opt_row1.pack(fill=tk.X, padx=6, pady=4)
        mat_lbl = ttk.Label(opt_row1, text="Material Preset")
        mat_lbl.pack(side=tk.LEFT, padx=(0,4))
        _tip(mat_lbl, "Select a material to load typical optical properties")
        mat_combo = ttk.Combobox(opt_row1, textvariable=self.fiber_material, 
                                 values=['cotton', 'silk', 'wool', 'linen', 'rayon', 
                                         'polyester', 'nylon', 'acrylic', 'cashmere',
                                         'mohair', 'alpaca', 'lyocell', 'generic'],
                                 width=12, state='readonly')
        mat_combo.pack(side=tk.LEFT)
        mat_combo.bind('<<ComboboxSelected>>', self._on_material_preset_changed)
        _tip(mat_combo, "Load preset optical + surface properties for this material")
        
        load_preset_btn = ttk.Button(opt_row1, text="Load Preset", command=self._load_material_preset)
        load_preset_btn.pack(side=tk.LEFT, padx=8)
        _tip(load_preset_btn, "Apply preset values for selected material")
        
        # Wavelength
        wl_lbl = ttk.Label(opt_row1, text="λ (nm)")
        wl_lbl.pack(side=tk.LEFT, padx=(16,4))
        _tip(wl_lbl, "Simulation wavelength (380nm=violet, 550nm=green, 700nm=red)")
        wl_ent = ttk.Entry(opt_row1, textvariable=self.wavelength_nm, width=6)
        wl_ent.pack(side=tk.LEFT)
        _tip(wl_ent, "Wavelength in nanometers (380-700nm visible range)")
        
        # Birefringent IOR
        opt_row2 = ttk.Frame(optical_frame); opt_row2.pack(fill=tk.X, padx=6, pady=4)
        ior_lbl = ttk.Label(opt_row2, text="Refractive Index:")
        ior_lbl.pack(side=tk.LEFT)
        _tip(ior_lbl, "Birefringent IOR: n∥ (parallel to fiber axis), n⊥ (perpendicular)")
        LabeledEntry(opt_row2, "n∥", self.n_parallel).pack(side=tk.LEFT, padx=4)
        LabeledEntry(opt_row2, "n⊥", self.n_perpendicular).pack(side=tk.LEFT, padx=4)
        LabeledEntry(opt_row2, "κ (absorption)", self.n_imaginary).pack(side=tk.LEFT, padx=4)
        
        # Dispersion (Cauchy)
        opt_row3 = ttk.Frame(optical_frame); opt_row3.pack(fill=tk.X, padx=6, pady=4)
        disp_lbl = ttk.Label(opt_row3, text="Dispersion (Cauchy):")
        disp_lbl.pack(side=tk.LEFT)
        _tip(disp_lbl, "Cauchy dispersion model: n(λ) = A + B/λ² + C/λ⁴")
        LabeledEntry(opt_row3, "A", self.cauchy_A).pack(side=tk.LEFT, padx=4)
        LabeledEntry(opt_row3, "B (μm²)", self.cauchy_B).pack(side=tk.LEFT, padx=4)
        LabeledEntry(opt_row3, "C (μm⁴)", self.cauchy_C).pack(side=tk.LEFT, padx=4)
        
        # Roughness
        opt_row4 = ttk.Frame(optical_frame); opt_row4.pack(fill=tk.X, padx=6, pady=4)
        rough_lbl = ttk.Label(opt_row4, text="Roughness:")
        rough_lbl.pack(side=tk.LEFT)
        _tip(rough_lbl, "Surface roughness for scattering")
        LabeledEntry(opt_row4, "Longitudinal", self.roughness_longitudinal).pack(side=tk.LEFT, padx=4)
        LabeledEntry(opt_row4, "Azimuthal", self.roughness_azimuthal).pack(side=tk.LEFT, padx=4)
        LabeledEntry(opt_row4, "RMS (nm)", self.roughness_rms_nm).pack(side=tk.LEFT, padx=4)
        
        # Scattering
        opt_row5 = ttk.Frame(optical_frame); opt_row5.pack(fill=tk.X, padx=6, pady=4)
        scat_lbl = ttk.Label(opt_row5, text="Scattering:")
        scat_lbl.pack(side=tk.LEFT)
        _tip(scat_lbl, "Internal scattering properties")
        LabeledEntry(opt_row5, "Subsurface σ", self.subsurface_scattering).pack(side=tk.LEFT, padx=4)
        LabeledEntry(opt_row5, "Anisotropy g", self.anisotropy_g).pack(side=tk.LEFT, padx=4)
        
        # === Dye/Colorant Properties Section ===
        dye_frame = ttk.LabelFrame(parent_frame, text="Dye/Colorant Properties")
        dye_frame.pack(fill=tk.X, padx=8, pady=4)
        _tip(dye_frame, "Dye absorption for colored fibers - affects both ray and wave simulations")
        
        dye_row1 = ttk.Frame(dye_frame); dye_row1.pack(fill=tk.X, padx=6, pady=4)
        LabeledCombo(dye_row1, "Dye Type", self.dye_type, 
                     ['none', 'reactive', 'disperse', 'acid', 'vat', 'pigment']).pack(side=tk.LEFT, padx=4)
        LabeledEntry(dye_row1, "Concentration (%)", self.dye_concentration).pack(side=tk.LEFT, padx=4)
        LabeledEntry(dye_row1, "Depth of Shade", self.dye_depth_of_shade).pack(side=tk.LEFT, padx=4)
        
        dye_row2 = ttk.Frame(dye_frame); dye_row2.pack(fill=tk.X, padx=6, pady=4)
        LabeledEntry(dye_row2, "Extinction ε", self.dye_extinction).pack(side=tk.LEFT, padx=4)
        LabeledEntry(dye_row2, "Peak λ (nm)", self.dye_peak_wavelength).pack(side=tk.LEFT, padx=4)
        LabeledEntry(dye_row2, "Bandwidth (nm)", self.dye_bandwidth).pack(side=tk.LEFT, padx=4)
        LabeledEntry(dye_row2, "Penetration (μm)", self.dye_penetration_depth).pack(side=tk.LEFT, padx=4)
        
        dye_row3 = ttk.Frame(dye_frame); dye_row3.pack(fill=tk.X, padx=6, pady=4)
        abs_lbl = ttk.Label(dye_row3, text="Absorption RGB:")
        abs_lbl.pack(side=tk.LEFT)
        _tip(abs_lbl, "Per-channel absorption for ray tracing (0-1, 0=transparent, 1=fully absorbing)")
        LabeledEntry(dye_row3, "R", self.dye_absorption_r).pack(side=tk.LEFT, padx=4)
        LabeledEntry(dye_row3, "G", self.dye_absorption_g).pack(side=tk.LEFT, padx=4)
        LabeledEntry(dye_row3, "B", self.dye_absorption_b).pack(side=tk.LEFT, padx=4)
        
        # === Coating/Surface Properties Section ===
        coating_frame = ttk.LabelFrame(parent_frame, text="Surface Coating/Finish")
        coating_frame.pack(fill=tk.X, padx=8, pady=4)
        _tip(coating_frame, "Surface treatments like sericin (silk), lubricants, finishes")
        
        coat_row1 = ttk.Frame(coating_frame); coat_row1.pack(fill=tk.X, padx=6, pady=4)
        LabeledCombo(coat_row1, "Coating Type", self.coating_type, 
                     ['none', 'sericin', 'finish', 'lubricant', 'uv_protect', 'custom']).pack(side=tk.LEFT, padx=4)
        LabeledEntry(coat_row1, "Thickness (μm)", self.coating_thickness).pack(side=tk.LEFT, padx=4)
        LabeledEntry(coat_row1, "Coverage (0-1)", self.coating_coverage).pack(side=tk.LEFT, padx=4)
        
        coat_row2 = ttk.Frame(coating_frame); coat_row2.pack(fill=tk.X, padx=6, pady=4)
        LabeledEntry(coat_row2, "Coating IOR n", self.coating_ior).pack(side=tk.LEFT, padx=4)
        LabeledEntry(coat_row2, "Coating κ", self.coating_ior_imaginary).pack(side=tk.LEFT, padx=4)
        LabeledEntry(coat_row2, "Surface Roughness (nm)", self.coating_roughness_nm).pack(side=tk.LEFT, padx=4)
        
        # === Surface Microstructure Section ===
        surface_frame = ttk.LabelFrame(parent_frame, text="Surface Microstructure (Scales/Cuticle)")
        surface_frame.pack(fill=tk.X, padx=8, pady=4)
        _tip(surface_frame, "Surface scale/cuticle pattern properties - critical for wool, hair, and animal fibers")
        
        # Scale pattern classification
        surf_row1 = ttk.Frame(surface_frame); surf_row1.pack(fill=tk.X, padx=6, pady=4)
        scale_patterns = ['none', 'simple_coronal', 'diamond_petal', 'narrow_diamond_petal', 
                         'broad_petal', 'regular_mosaic', 'flattened_irregular_mosaic',
                         'regular_wave', 'irregular_wave', 'single_chevron', 'double_chevron',
                         'streaked', 'transitional']
        scale_margins = ['smooth', 'crenate', 'rippled', 'scalloped', 'dentate']
        scale_distances = ['none', 'distant', 'near', 'close']
        
        LabeledCombo(surf_row1, "Scale Pattern", self.scale_pattern, scale_patterns).pack(side=tk.LEFT, padx=4)
        LabeledCombo(surf_row1, "Scale Margin", self.scale_margin, scale_margins).pack(side=tk.LEFT, padx=4)
        LabeledCombo(surf_row1, "Scale Distance", self.scale_distance, scale_distances).pack(side=tk.LEFT, padx=4)
        _tip(surf_row1, "Scale pattern types based on Wildman/Hausman classification")
        
        # Scale dimensions
        surf_row2 = ttk.Frame(surface_frame); surf_row2.pack(fill=tk.X, padx=6, pady=4)
        LabeledEntry(surf_row2, "Scale Height (μm)", self.scale_height_um).pack(side=tk.LEFT, padx=4)
        LabeledEntry(surf_row2, "Scale Length (μm)", self.scale_length_um).pack(side=tk.LEFT, padx=4)
        LabeledEntry(surf_row2, "Scale Angle (°)", self.scale_angle_deg).pack(side=tk.LEFT, padx=4)
        LabeledEntry(surf_row2, "Overlap (%)", self.scale_overlap_percent).pack(side=tk.LEFT, padx=4)
        _tip(surf_row2, "Physical dimensions of cuticle scales (wool: height~0.8μm, length~8μm)")
        
        # Surface roughness measurements
        surf_row3 = ttk.Frame(surface_frame); surf_row3.pack(fill=tk.X, padx=6, pady=4)
        LabeledEntry(surf_row3, "Rq/RMS (nm)", self.surface_roughness_rms_nm).pack(side=tk.LEFT, padx=4)
        LabeledEntry(surf_row3, "Ra (nm)", self.surface_roughness_ra_nm).pack(side=tk.LEFT, padx=4)
        LabeledEntry(surf_row3, "Rz (nm)", self.surface_roughness_rz_nm).pack(side=tk.LEFT, padx=4)
        LabeledEntry(surf_row3, "Rsk", self.surface_roughness_rsk).pack(side=tk.LEFT, padx=4)
        LabeledEntry(surf_row3, "Rku", self.surface_roughness_rku).pack(side=tk.LEFT, padx=4)
        _tip(surf_row3, "Surface roughness: RMS, arithmetic mean (Ra), 10-point height (Rz), skewness (Rsk), kurtosis (Rku)")
        
        # Spatial frequency parameters
        surf_row4 = ttk.Frame(surface_frame); surf_row4.pack(fill=tk.X, padx=6, pady=4)
        LabeledEntry(surf_row4, "Corr. Length (μm)", self.correlation_length_um).pack(side=tk.LEFT, padx=4)
        LabeledEntry(surf_row4, "Fractal Dim", self.fractal_dimension).pack(side=tk.LEFT, padx=4)
        LabeledEntry(surf_row4, "PSD Amplitude", self.psd_amplitude).pack(side=tk.LEFT, padx=4)
        LabeledEntry(surf_row4, "PSD Exponent", self.psd_exponent).pack(side=tk.LEFT, padx=4)
        _tip(surf_row4, "Spatial frequency parameters for wave optics scattering")
        
        # === Internal Structure (Voids/Layers) Section ===
        structure_frame = ttk.LabelFrame(parent_frame, text="Internal Structure (Voids & Layers)")
        structure_frame.pack(fill=tk.X, padx=8, pady=4)
        _tip(structure_frame, "Internal fiber structure: voids (lumen, cavities) and layers (core-cladding)")
        
        struct_row1 = ttk.Frame(structure_frame); struct_row1.pack(fill=tk.X, padx=6, pady=4)
        void_cb = ttk.Checkbutton(struct_row1, text="Enable Shape-Default Voids", variable=self.enable_voids)
        void_cb.pack(side=tk.LEFT, padx=4)
        _tip(void_cb, "Include shape-specific voids (e.g., cotton lumen, hollow fibers)")
        LabeledEntry(struct_row1, "Void Medium IOR", self.void_medium_ior).pack(side=tk.LEFT, padx=8)
        _tip(struct_row1, "Refractive index inside voids (1.0=air, 1.33=water)")
        
        struct_row2 = ttk.Frame(structure_frame); struct_row2.pack(fill=tk.X, padx=6, pady=4)
        layer_cb = ttk.Checkbutton(struct_row2, text="Enable Custom Layers", variable=self.enable_custom_layers)
        layer_cb.pack(side=tk.LEFT, padx=4)
        _tip(layer_cb, "Define custom concentric layers (core, cladding, dye zones)")
        LabeledEntry(struct_row2, "Layer Count", self.layer_count).pack(side=tk.LEFT, padx=4)
        layer_edit_btn = ttk.Button(struct_row2, text="Edit Layers...", command=self._edit_layers_dialog)
        layer_edit_btn.pack(side=tk.LEFT, padx=8)
        _tip(layer_edit_btn, "Open dialog to define custom layer structure")
        
        # === Physical Properties Section ===
        phys_frame = ttk.LabelFrame(parent_frame, text="Physical Properties")
        phys_frame.pack(fill=tk.X, padx=8, pady=4)
        _tip(phys_frame, "Physical fiber properties for density-dependent calculations")
        
        phys_row1 = ttk.Frame(phys_frame); phys_row1.pack(fill=tk.X, padx=6, pady=4)
        LabeledEntry(phys_row1, "Density (g/cm³)", self.fiber_density).pack(side=tk.LEFT, padx=4)
        LabeledEntry(phys_row1, "Diameter (μm)", self.fiber_diameter_um).pack(side=tk.LEFT, padx=4)
        
        # === Simulation Scan Settings Section (BEM & VG) ===
        scan_frame = ttk.LabelFrame(parent_frame, text="Simulation Scan Settings (BEM & Virtual Goniometer)")
        scan_frame.pack(fill=tk.X, padx=8, pady=4)
        _tip(scan_frame, "Configure scan parameters for both BEM and Virtual Goniometer simulations")
        
        # Initialize scan config variables
        # Wavelengths: start, end, step
        self.scan_wl_start = tk.DoubleVar(value=400.0)
        self.scan_wl_end = tk.DoubleVar(value=700.0)
        self.scan_wl_step = tk.DoubleVar(value=50.0)
        self.scan_theta_i_start = tk.DoubleVar(value=0.0)
        self.scan_theta_i_end = tk.DoubleVar(value=85.0)
        self.scan_theta_i_step = tk.DoubleVar(value=5.0)
        self.scan_phi_i_start = tk.DoubleVar(value=0.0)
        self.scan_phi_i_end = tk.DoubleVar(value=180.0)
        self.scan_phi_i_step = tk.DoubleVar(value=5.0)
        self.scan_theta_o_start = tk.DoubleVar(value=-90.0)
        self.scan_theta_o_end = tk.DoubleVar(value=90.0)
        self.scan_theta_o_step = tk.DoubleVar(value=1.0)
        self.scan_phi_o_start = tk.DoubleVar(value=0.0)
        self.scan_phi_o_end = tk.DoubleVar(value=360.0)
        self.scan_phi_o_step = tk.DoubleVar(value=1.0)
        self.scan_alpha_deg = tk.StringVar(value="0, 90")  # Polarization angles
        
        # Symmetry Assumptions
        self.sym_single_x = tk.BooleanVar(value=True)
        self.sym_single_y = tk.BooleanVar(value=True)
        self.sym_single_z = tk.BooleanVar(value=True)
        self.sym_single_uniform_phi = tk.BooleanVar(value=False)  # Circular: compute 1 phi, project to all
        self.sym_multi_x = tk.BooleanVar(value=False)
        self.sym_multi_y = tk.BooleanVar(value=False)
        self.sym_multi_z = tk.BooleanVar(value=True)
        self.sym_multi_uniform_phi = tk.BooleanVar(value=False)  # Circular bundle: compute 1 phi, project to all
        
        self.sim_spp = tk.IntVar(value=4096)
        self.sim_max_bounces = tk.IntVar(value=8)
        self.fiber_length_um = tk.DoubleVar(value=200.0)
        
        # GPU Memory Management
        self.gpu_max_memory_pct = tk.DoubleVar(value=85.0)  # Max GPU memory usage percentage
        self.gpu_memory_buffer_mb = tk.IntVar(value=512)  # Reserved memory buffer in MB
        
        # Single fiber high-resolution scan settings (separate from multi/ply/yarn)
        self.single_wl_start = tk.DoubleVar(value=400.0)
        self.single_wl_end = tk.DoubleVar(value=700.0)
        self.single_wl_step = tk.DoubleVar(value=25.0)  # Finer step for single fiber
        self.single_theta_i_start = tk.DoubleVar(value=0.0)
        self.single_theta_i_end = tk.DoubleVar(value=90.0)
        self.single_theta_i_step = tk.DoubleVar(value=2.0)
        self.single_phi_i_start = tk.DoubleVar(value=0.0)
        self.single_phi_i_end = tk.DoubleVar(value=180.0)
        self.single_phi_i_step = tk.DoubleVar(value=5.0)
        self.single_theta_o_start = tk.DoubleVar(value=-90.0)
        self.single_theta_o_end = tk.DoubleVar(value=90.0)
        self.single_theta_o_step = tk.DoubleVar(value=1.0)
        self.single_phi_o_start = tk.DoubleVar(value=0.0)
        self.single_phi_o_end = tk.DoubleVar(value=360.0)
        self.single_phi_o_step = tk.DoubleVar(value=1.0)
        
        # Debug plot settings (subset of scan values for visualization)
        self.debug_wavelengths = tk.StringVar(value="400, 550, 700")
        self.debug_phis = tk.StringVar(value="0, 45, 90")
        self.debug_thetas = tk.StringVar(value="0, 45, 90")
        
        scan_row1 = ttk.Frame(scan_frame); scan_row1.pack(fill=tk.X, padx=6, pady=4)
        wl_lbl = ttk.Label(scan_row1, text="Wavelengths (nm):")
        wl_lbl.pack(side=tk.LEFT)
        _tip(wl_lbl, "Wavelength range to simulate (visible: 400-700nm)")
        LabeledEntry(scan_row1, "start", self.scan_wl_start, width=6).pack(side=tk.LEFT, padx=2)
        LabeledEntry(scan_row1, "end", self.scan_wl_end, width=6).pack(side=tk.LEFT, padx=2)
        LabeledEntry(scan_row1, "step", self.scan_wl_step, width=6).pack(side=tk.LEFT, padx=2)
        
        pol_lbl = ttk.Label(scan_row1, text="Polarization α (°):")
        pol_lbl.pack(side=tk.LEFT, padx=(16, 0))
        _tip(pol_lbl, "Polarization angles (0°=s-pol, 90°=p-pol)")
        pol_ent = ttk.Entry(scan_row1, textvariable=self.scan_alpha_deg, width=12)
        pol_ent.pack(side=tk.LEFT, padx=4)
        _tip(pol_ent, "e.g., '0, 90' for both s and p polarization")
        
        # Symmetry Assumptions
        sym_frame = ttk.Frame(scan_frame)
        sym_frame.pack(fill=tk.X, padx=6, pady=4)
        
        ttk.Label(sym_frame, text="Single Sym:").pack(side=tk.LEFT)
        
        cb_sx = ttk.Checkbutton(sym_frame, text="X", variable=self.sym_single_x, command=self._update_scan_ranges)
        cb_sx.pack(side=tk.LEFT, padx=2)
        _tip(cb_sx, "X-Axis Geometric Symmetry", "Assume fiber shape is symmetric across YZ plane.\nReduces phi simulation range (if combined with Y, 0-90°).")
        
        cb_sy = ttk.Checkbutton(sym_frame, text="Y", variable=self.sym_single_y, command=self._update_scan_ranges)
        cb_sy.pack(side=tk.LEFT, padx=2)
        _tip(cb_sy, "Y-Axis Geometric Symmetry", "Assume fiber shape is symmetric across XZ plane.\nReduces phi simulation range (if combined with X, 0-90°).")
        
        cb_sz = ttk.Checkbutton(sym_frame, text="Z", variable=self.sym_single_z, command=self._update_scan_ranges)
        cb_sz.pack(side=tk.LEFT, padx=2)
        _tip(cb_sz, "Z-Axis Symmetry (Reciprocity)", "Assume infinite fiber length.\nValid for most extruded fibers. Reduces theta simulation to positive hemisphere.")
        
        cb_su = ttk.Checkbutton(sym_frame, text="φ≡", variable=self.sym_single_uniform_phi, command=self._update_scan_ranges)
        cb_su.pack(side=tk.LEFT, padx=2)
        _tip(cb_su, "Uniform Azimuthal (Circular)", "For circular cross-sections: compute ONE φ_i angle\nand project results to ALL other φ_i angles.\nMassive speedup for rotationally symmetric fibers.")

        ttk.Label(sym_frame, text="|  Multi Sym:").pack(side=tk.LEFT, padx=(10,0))
        
        cb_mx = ttk.Checkbutton(sym_frame, text="X", variable=self.sym_multi_x, command=self._update_scan_ranges)
        cb_mx.pack(side=tk.LEFT, padx=2)
        _tip(cb_mx, "Multi-Fiber X Symmetry", "Assume entire bundle is symmetric across YZ plane.")
        
        cb_my = ttk.Checkbutton(sym_frame, text="Y", variable=self.sym_multi_y, command=self._update_scan_ranges)
        cb_my.pack(side=tk.LEFT, padx=2)
        _tip(cb_my, "Multi-Fiber Y Symmetry", "Assume entire bundle is symmetric across XZ plane.")

        cb_mz = ttk.Checkbutton(sym_frame, text="Z", variable=self.sym_multi_z, command=self._update_scan_ranges)
        cb_mz.pack(side=tk.LEFT, padx=2)
        _tip(cb_mz, "Multi-Fiber Z Symmetry", "Assume infinite bundle length.")
        
        cb_mu = ttk.Checkbutton(sym_frame, text="φ≡", variable=self.sym_multi_uniform_phi, command=self._update_scan_ranges)
        cb_mu.pack(side=tk.LEFT, padx=2)
        _tip(cb_mu, "Uniform Azimuthal (Circular Bundle)", "For circular bundle arrangements: compute ONE φ_i\nand project to all others. Requires circular layout.")
        
        self.lbl_sym_range = ttk.Label(sym_frame, text="...", foreground="gray")
        self.lbl_sym_range.pack(side=tk.LEFT, padx=10)
        self._update_scan_ranges() # Initialize label text

        # Incident angles (Multi/Ply/Yarn - lower resolution for multi-fiber)
        scan_row2 = ttk.Frame(scan_frame); scan_row2.pack(fill=tk.X, padx=6, pady=4)
        inc_lbl = ttk.Label(scan_row2, text="θ_i (incident):")
        inc_lbl.pack(side=tk.LEFT)
        _tip(inc_lbl, "Incident polar angle range (0°=normal, 90°=grazing)")
        LabeledEntry(scan_row2, "start", self.scan_theta_i_start).pack(side=tk.LEFT, padx=2)
        LabeledEntry(scan_row2, "end", self.scan_theta_i_end).pack(side=tk.LEFT, padx=2)
        LabeledEntry(scan_row2, "step", self.scan_theta_i_step).pack(side=tk.LEFT, padx=2)
        
        phi_i_lbl = ttk.Label(scan_row2, text="  φ_i (azimuth):")
        phi_i_lbl.pack(side=tk.LEFT, padx=(12, 0))
        _tip(phi_i_lbl, "Incident azimuthal angle range (0-360°)")
        LabeledEntry(scan_row2, "start", self.scan_phi_i_start).pack(side=tk.LEFT, padx=2)
        LabeledEntry(scan_row2, "end", self.scan_phi_i_end).pack(side=tk.LEFT, padx=2)
        LabeledEntry(scan_row2, "step", self.scan_phi_i_step).pack(side=tk.LEFT, padx=2)
        
        # Output angles (Multi/Ply/Yarn)
        scan_row3 = ttk.Frame(scan_frame); scan_row3.pack(fill=tk.X, padx=6, pady=4)
        out_lbl = ttk.Label(scan_row3, text="θ_o (output):")
        out_lbl.pack(side=tk.LEFT)
        _tip(out_lbl, "Output polar angle bins (-90° to 90°)")
        LabeledEntry(scan_row3, "start", self.scan_theta_o_start).pack(side=tk.LEFT, padx=2)
        LabeledEntry(scan_row3, "end", self.scan_theta_o_end).pack(side=tk.LEFT, padx=2)
        LabeledEntry(scan_row3, "step", self.scan_theta_o_step).pack(side=tk.LEFT, padx=2)
        
        phi_o_lbl = ttk.Label(scan_row3, text="  φ_o (azimuth):")
        phi_o_lbl.pack(side=tk.LEFT, padx=(12, 0))
        _tip(phi_o_lbl, "Output azimuthal angle bins (0-360°)")
        LabeledEntry(scan_row3, "start", self.scan_phi_o_start).pack(side=tk.LEFT, padx=2)
        LabeledEntry(scan_row3, "end", self.scan_phi_o_end).pack(side=tk.LEFT, padx=2)
        LabeledEntry(scan_row3, "step", self.scan_phi_o_step).pack(side=tk.LEFT, padx=2)
        
        # Integrator settings
        scan_row4 = ttk.Frame(scan_frame); scan_row4.pack(fill=tk.X, padx=6, pady=4)
        LabeledEntry(scan_row4, "SPP (samples)", self.sim_spp).pack(side=tk.LEFT, padx=4)
        LabeledEntry(scan_row4, "Max Bounces", self.sim_max_bounces).pack(side=tk.LEFT, padx=4)
        LabeledEntry(scan_row4, "Fiber Length (μm)", self.fiber_length_um).pack(side=tk.LEFT, padx=4)
        _tip(scan_row4, "Ray tracing quality settings (higher SPP = less noise)")
        
        # GPU Memory settings
        gpu_row = ttk.Frame(scan_frame); gpu_row.pack(fill=tk.X, padx=6, pady=4)
        gpu_lbl = ttk.Label(gpu_row, text="GPU Memory:")
        gpu_lbl.pack(side=tk.LEFT)
        _tip(gpu_lbl, "GPU memory management for BEM and rendering")
        LabeledEntry(gpu_row, "Max %", self.gpu_max_memory_pct, width=5).pack(side=tk.LEFT, padx=2)
        _tip(gpu_row, "Maximum GPU memory usage percentage (0-100). Auto-batching will stay under this limit.")
        LabeledEntry(gpu_row, "Buffer (MB)", self.gpu_memory_buffer_mb, width=5).pack(side=tk.LEFT, padx=2)
        _tip(gpu_row, "Reserved memory buffer for system/driver overhead")
        
        # === Single Fiber High-Resolution Settings ===
        single_frame = ttk.LabelFrame(scan_frame, text="Single Fiber (High Resolution)")
        single_frame.pack(fill=tk.X, padx=6, pady=6)
        _tip(single_frame, "Higher resolution settings for single fiber BSDF (fast simulation)")
        
        # Single fiber wavelengths
        single_row0 = ttk.Frame(single_frame); single_row0.pack(fill=tk.X, padx=6, pady=4)
        single_wl_lbl = ttk.Label(single_row0, text="λ (nm):")
        single_wl_lbl.pack(side=tk.LEFT)
        _tip(single_wl_lbl, "Single fiber wavelength range (finer sampling for detailed BSDF)")
        LabeledEntry(single_row0, "start", self.single_wl_start, width=6).pack(side=tk.LEFT, padx=2)
        LabeledEntry(single_row0, "end", self.single_wl_end, width=6).pack(side=tk.LEFT, padx=2)
        LabeledEntry(single_row0, "step", self.single_wl_step, width=6).pack(side=tk.LEFT, padx=2)
        
        # Single fiber incident angles
        single_row1 = ttk.Frame(single_frame); single_row1.pack(fill=tk.X, padx=6, pady=4)
        single_inc_lbl = ttk.Label(single_row1, text="θ_i (incident):")
        single_inc_lbl.pack(side=tk.LEFT)
        _tip(single_inc_lbl, "Single fiber incident polar angle (higher resolution)")
        LabeledEntry(single_row1, "start", self.single_theta_i_start).pack(side=tk.LEFT, padx=2)
        LabeledEntry(single_row1, "end", self.single_theta_i_end).pack(side=tk.LEFT, padx=2)
        LabeledEntry(single_row1, "step", self.single_theta_i_step).pack(side=tk.LEFT, padx=2)
        
        single_phi_i_lbl = ttk.Label(single_row1, text="  φ_i (azimuth):")
        single_phi_i_lbl.pack(side=tk.LEFT, padx=(12, 0))
        _tip(single_phi_i_lbl, "Single fiber incident azimuthal angle")
        LabeledEntry(single_row1, "start", self.single_phi_i_start).pack(side=tk.LEFT, padx=2)
        LabeledEntry(single_row1, "end", self.single_phi_i_end).pack(side=tk.LEFT, padx=2)
        LabeledEntry(single_row1, "step", self.single_phi_i_step).pack(side=tk.LEFT, padx=2)
        
        # Single fiber output angles
        single_row2 = ttk.Frame(single_frame); single_row2.pack(fill=tk.X, padx=6, pady=4)
        single_out_lbl = ttk.Label(single_row2, text="θ_o (output):")
        single_out_lbl.pack(side=tk.LEFT)
        _tip(single_out_lbl, "Single fiber output polar angle bins")
        LabeledEntry(single_row2, "start", self.single_theta_o_start).pack(side=tk.LEFT, padx=2)
        LabeledEntry(single_row2, "end", self.single_theta_o_end).pack(side=tk.LEFT, padx=2)
        LabeledEntry(single_row2, "step", self.single_theta_o_step).pack(side=tk.LEFT, padx=2)
        
        single_phi_o_lbl = ttk.Label(single_row2, text="  φ_o (azimuth):")
        single_phi_o_lbl.pack(side=tk.LEFT, padx=(12, 0))
        _tip(single_phi_o_lbl, "Single fiber output azimuthal angle bins")
        LabeledEntry(single_row2, "start", self.single_phi_o_start).pack(side=tk.LEFT, padx=2)
        LabeledEntry(single_row2, "end", self.single_phi_o_end).pack(side=tk.LEFT, padx=2)
        LabeledEntry(single_row2, "step", self.single_phi_o_step).pack(side=tk.LEFT, padx=2)
        
        # Debug plot settings
        scan_row5 = ttk.Frame(scan_frame); scan_row5.pack(fill=tk.X, padx=6, pady=4)
        debug_lbl = ttk.Label(scan_row5, text="Debug Plots:")
        debug_lbl.pack(side=tk.LEFT)
        _tip(debug_lbl, "Debug Plot Subset", "Subset of scan values to plot for debugging.\nGenerates 3D polar plots for visual inspection.\nUse fewer values for faster simulation.")
        
        wl_debug_lbl = ttk.Label(scan_row5, text="λ (nm):")
        wl_debug_lbl.pack(side=tk.LEFT, padx=(8, 0))
        _tip(wl_debug_lbl, "Debug wavelengths (subset of scan wavelengths)")
        wl_debug_ent = ttk.Entry(scan_row5, textvariable=self.debug_wavelengths, width=18)
        wl_debug_ent.pack(side=tk.LEFT, padx=2)
        _tip(wl_debug_ent, "e.g., '400, 550, 700' for RGB corners")
        
        phi_debug_lbl = ttk.Label(scan_row5, text="φ (°):")
        phi_debug_lbl.pack(side=tk.LEFT, padx=(8, 0))
        _tip(phi_debug_lbl, "Debug phi angles (subset of scan range)")
        phi_debug_ent = ttk.Entry(scan_row5, textvariable=self.debug_phis, width=15)
        phi_debug_ent.pack(side=tk.LEFT, padx=2)
        _tip(phi_debug_ent, "e.g., '0, 45, 90' for cardinal directions")
        
        theta_debug_lbl = ttk.Label(scan_row5, text="θ (°):")
        theta_debug_lbl.pack(side=tk.LEFT, padx=(8, 0))
        _tip(theta_debug_lbl, "Debug theta angles (subset of scan range)")
        theta_debug_ent = ttk.Entry(scan_row5, textvariable=self.debug_thetas, width=15)
        theta_debug_ent.pack(side=tk.LEFT, padx=2)
        _tip(theta_debug_ent, "e.g., '0, 45, 90' for normal/oblique/grazing")
        
        # === Export Settings Section ===
        export_frame = ttk.LabelFrame(parent_frame, text="Export for Simulation")
        export_frame.pack(fill=tk.X, padx=8, pady=4)
        _tip(export_frame, "Export fiber distributions for wave optics simulation (BEM/FDTD)")
        
        # Directory settings
        dir_row = ttk.Frame(export_frame); dir_row.pack(fill=tk.X, padx=6, pady=4)
        dir_lbl = ttk.Label(dir_row, text="Directory Name:")
        dir_lbl.pack(side=tk.LEFT)
        _tip(dir_lbl, "Name of the subdirectory to create for this export")
        dir_ent = ttk.Entry(dir_row, textvariable=self.export_dir_name, width=30)
        dir_ent.pack(side=tk.LEFT, padx=6)
        _tip(dir_ent, "Name of export directory (will be created inside Base Path)")
        
        path_lbl = ttk.Label(dir_row, text="Base Path:")
        path_lbl.pack(side=tk.LEFT, padx=(12, 0))
        _tip(path_lbl, "Parent directory where export folder will be created")
        path_ent = ttk.Entry(dir_row, textvariable=self.export_base_path, width=50)
        path_ent.pack(side=tk.LEFT, padx=6)
        _tip(path_ent, "Base path for export")
        
        browse_btn = ttk.Button(dir_row, text="Browse...", command=self._browse_export_path)
        browse_btn.pack(side=tk.LEFT, padx=4)
        _tip(browse_btn, "Open directory picker to select base path")
        
        # Export type checkboxes
        types_row = ttk.Frame(export_frame); types_row.pack(fill=tk.X, padx=6, pady=4)
        types_lbl = ttk.Label(types_row, text="Export Types:")
        types_lbl.pack(side=tk.LEFT)
        _tip(types_lbl, "Select which fiber distribution scales to export")
        
        cb1 = ttk.Checkbutton(types_row, text="Single Fiber", variable=self.export_single)
        cb1.pack(side=tk.LEFT, padx=8)
        _tip(cb1, "Single fiber at origin (distribution_single.json) - for single-fiber scattering")
        
        cb2 = ttk.Checkbutton(types_row, text="Multi-Fiber (Coherence)", variable=self.export_multi)
        cb2.pack(side=tk.LEFT, padx=8)
        _tip(cb2, "Fibers within coherence radius bundle (distribution_multi.json) - for coherent scattering")
        
        cb3 = ttk.Checkbutton(types_row, text="Ply", variable=self.export_ply)
        cb3.pack(side=tk.LEFT, padx=8)
        _tip(cb3, "Fibers from one ply (distribution_ply.json) - for ply-level scattering")
        
        cb4 = ttk.Checkbutton(types_row, text="Yarn", variable=self.export_yarn)
        cb4.pack(side=tk.LEFT, padx=8)
        _tip(cb4, "All fibers in yarn cross-section (distribution_yarn.json) - for full yarn scattering")
        
        # === Multi-Fiber Bundle Settings (List-based) ===
        self._build_bundle_list_ui(export_frame)
        
        # Ply Color Settings
        color_frame = ttk.LabelFrame(parent_frame, text="Ply Colors for Cross-Section Plots")
        color_frame.pack(fill=tk.X, padx=8, pady=4)
        _Tooltip(color_frame, "Customize ply colors for cross-section visualization")
        
        self.use_custom_ply_colors = tk.BooleanVar(value=False)
        color_enable_row = ttk.Frame(color_frame); color_enable_row.pack(fill=tk.X, padx=6, pady=4)
        color_cb = ttk.Checkbutton(color_enable_row, text="Use Custom Ply Colors", variable=self.use_custom_ply_colors,
                                   command=self._on_color_enable_changed)
        color_cb.pack(side=tk.LEFT)
        _Tooltip(color_cb, "Enable custom colors for each ply (default: automatic palette)")
        
        # Default ply colors (matplotlib-friendly hex colors)
        self.ply_colors = [
            tk.StringVar(value="#E57373"),  # Ply 0 - Coral/salmon
            tk.StringVar(value="#64B5F6"),  # Ply 1 - Light blue
            tk.StringVar(value="#81C784"),  # Ply 2 - Light green
            tk.StringVar(value="#FFD54F"),  # Ply 3 - Amber
            tk.StringVar(value="#BA68C8"),  # Ply 4 - Purple
            tk.StringVar(value="#4DD0E1"),  # Ply 5 - Cyan
        ]
        self.flyaway_color = tk.StringVar(value="#9E9E9E")  # Gray for flyaways
        
        self.color_buttons = []
        color_row = ttk.Frame(color_frame); color_row.pack(fill=tk.X, padx=6, pady=4)
        
        # Flyaway color
        fly_lbl = ttk.Label(color_row, text="Flyaway:")
        fly_lbl.pack(side=tk.LEFT, padx=(0, 2))
        fly_btn = tk.Button(color_row, text="  ", bg=self.flyaway_color.get(), width=3,
                           command=lambda: self._pick_color(-1))
        fly_btn.pack(side=tk.LEFT, padx=(0, 12))
        self.flyaway_btn = fly_btn
        _tip(fly_btn, "Click to change flyaway fiber color")
        
        # Ply colors
        for i in range(6):
            lbl = ttk.Label(color_row, text=f"Ply {i}:")
            lbl.pack(side=tk.LEFT, padx=(0, 2))
            btn = tk.Button(color_row, text="  ", bg=self.ply_colors[i].get(), width=3,
                           command=lambda idx=i: self._pick_color(idx))
            btn.pack(side=tk.LEFT, padx=(0, 8))
            self.color_buttons.append(btn)
            _tip(btn, f"Click to change color for Ply {i}")
        
        # Action buttons
        btn_row = ttk.Frame(parent_frame); btn_row.pack(fill=tk.X, padx=8, pady=6)
        btn = ttk.Button(btn_row, text="Generate Wavelets", command=self.on_generate)
        btn.pack(side=tk.LEFT, padx=4)
        _tip(btn, "Generate wavelet representations (no files saved - use Export to save)")
        
        export_btn = ttk.Button(btn_row, text="Export for Simulation", command=self.on_export_goniometer)
        export_btn.pack(side=tk.LEFT, padx=4)
        _tip(export_btn, "Export JSON distributions + PNG layouts + fiber_curves.txt for simulation")
        
        # Wavelet preset bar for saving/loading wavelet-only configs
        self.preset = PresetBar(parent_frame, wavelet_store, self.collect, self.apply, "Wavelet")
        self.preset.pack(fill=tk.X, padx=8, pady=4)
        
        # Log text area (not scrollable, fixed height)
        log_frame = ttk.LabelFrame(parent_frame, text="Log")
        log_frame.pack(fill=tk.X, padx=8, pady=4)
        self.log_text = tk.Text(log_frame, height=8, state='disabled')
        self.log_text.pack(fill=tk.X, padx=6, pady=4)
    
    # ==================== NEW HELPER METHODS ====================
    
    def _on_shape_change(self, event=None):
        """Called when fiber shape dropdown selection changes.
        Rebuilds the shape parameter GUI fields with defaults for the new shape.
        """
        self._rebuild_shape_params()
    
    def _rebuild_shape_params(self):
        """Rebuild the shape parameter GUI elements based on the selected shape."""
        # Clear existing widgets
        for child in self.shape_params_frame.winfo_children():
            child.destroy()
        self.shape_param_vars.clear()
        
        shape = self.shape_name.get()
        param_defs = SHAPE_PARAM_DEFS.get(shape, [])
        
        if not param_defs:
            # No parameters - show a label indicating this
            lbl = ttk.Label(self.shape_params_frame, text="(no shape params)", foreground="gray")
            lbl.pack(side=tk.LEFT, padx=4)
            return
        
        for param_def in param_defs:
            # Support both 3-tuple (old) and 4-tuple (new with description)
            if len(param_def) == 4:
                param_name, default_val, range_hint, description = param_def
            else:
                param_name, default_val, range_hint = param_def
                description = param_name
            
            var = tk.StringVar(value=str(default_val))
            self.shape_param_vars[param_name] = var
            
            # Build rich tooltip
            tooltip_text = f"{description}\nRange: {range_hint}\nDefault: {default_val}"
            
            lbl = ttk.Label(self.shape_params_frame, text=param_name)
            lbl.pack(side=tk.LEFT, padx=(4, 2))
            _tip(lbl, tooltip_text)
            
            ent = ttk.Entry(self.shape_params_frame, textvariable=var, width=6)
            ent.pack(side=tk.LEFT, padx=(0, 4))
            _tip(ent, tooltip_text)
    
    def _collect_shape_params_string(self) -> str:
        """Collect shape params from individual GUI fields into comma-separated string."""
        shape = self.shape_name.get()
        param_defs = SHAPE_PARAM_DEFS.get(shape, [])
        values = []
        for param_def in param_defs:
            param_name = param_def[0]
            var = self.shape_param_vars.get(param_name)
            if var:
                values.append(var.get())
        return ", ".join(values)
    
    def _apply_shape_params_string(self, params_str: str):
        """Parse a comma-separated shape params string and apply to individual GUI fields."""
        if not params_str:
            return
        shape = self.shape_name.get()
        param_defs = SHAPE_PARAM_DEFS.get(shape, [])
        values = [v.strip() for v in params_str.split(',') if v.strip()]
        for i, param_def in enumerate(param_defs):
            param_name = param_def[0]
            var = self.shape_param_vars.get(param_name)
            if var and i < len(values):
                var.set(values[i])
    
    def _update_scan_ranges(self):
        """Update summary label based on selected symmetries."""
        if not hasattr(self, 'lbl_sym_range'): return
        
        # Determine effective reduction
        reductions = []
        
        # Single Fiber Symmetries
        s_phis = 360
        if self.sym_single_x.get() and self.sym_single_y.get():
            s_phis = 90
        elif self.sym_single_x.get() or self.sym_single_y.get():
            s_phis = 180
            
        if self.sym_single_z.get():
            reductions.append("Single: θ≥0")
        if s_phis < 360:
            reductions.append(f"Single: φ 0-{s_phis}°")
            
        # Update label
        if reductions:
            self.lbl_sym_range.config(text="Effective: " + ", ".join(reductions), foreground="#2E7D32") # Green
        else:
            self.lbl_sym_range.config(text="Full Simulation (No Symmetry)", foreground="gray")

    def _on_material_preset_changed(self, event=None):
        """Called when material dropdown selection changes."""
        # Optional: auto-load preset when material changes
        pass
    
    def _load_material_preset(self):
        """Load optical properties from material preset."""
        material = self.fiber_material.get()
        
        # Import material presets from geometry
        try:
            from geometry import MATERIAL_PRESETS
            if material in MATERIAL_PRESETS:
                preset = MATERIAL_PRESETS[material]
                # Optical properties
                self.n_parallel.set(preset.optical.n_parallel)
                self.n_perpendicular.set(preset.optical.n_perpendicular)
                self.n_imaginary.set(preset.optical.n_imaginary)
                self.cauchy_A.set(preset.optical.cauchy_A)
                self.cauchy_B.set(preset.optical.cauchy_B)
                self.cauchy_C.set(preset.optical.cauchy_C)
                self.roughness_longitudinal.set(preset.optical.roughness_longitudinal)
                self.roughness_azimuthal.set(preset.optical.roughness_azimuthal)
                self.roughness_rms_nm.set(preset.optical.roughness_rms_nm)
                self.subsurface_scattering.set(preset.optical.subsurface_scattering)
                self.anisotropy_g.set(preset.optical.anisotropy_g)
                # Physical properties
                self.fiber_density.set(preset.density_g_cm3)
                self.fiber_diameter_um.set(preset.diameter_um)
                # Dye
                self.dye_type.set(preset.dye.dye_type)
                self.dye_extinction.set(preset.dye.extinction_coeff)
                # Coating
                self.coating_type.set(preset.coating.coating_type)
                self.coating_thickness.set(preset.coating.thickness_um)
                self.coating_ior.set(preset.coating.ior)
                self.coating_roughness_nm.set(preset.coating.roughness_nm)
                # Surface microstructure properties
                self.scale_pattern.set(preset.surface.scale_pattern)
                self.scale_margin.set(preset.surface.scale_margin)
                self.scale_distance.set(preset.surface.scale_distance)
                self.scale_height_um.set(preset.surface.scale_height_um)
                self.scale_length_um.set(preset.surface.scale_length_um)
                self.scale_angle_deg.set(preset.surface.scale_angle_deg)
                self.scale_overlap_percent.set(preset.surface.scale_overlap_percent)
                self.surface_roughness_rms_nm.set(preset.surface.roughness_rms_nm)
                self.surface_roughness_ra_nm.set(preset.surface.roughness_ra_nm)
                self.surface_roughness_rz_nm.set(preset.surface.roughness_rz_nm)
                self.surface_roughness_rsk.set(preset.surface.roughness_rsk)
                self.surface_roughness_rku.set(preset.surface.roughness_rku)
                self.correlation_length_um.set(preset.surface.correlation_length_um)
                self.fractal_dimension.set(preset.surface.fractal_dimension)
                self.psd_amplitude.set(preset.surface.psd_amplitude)
                self.psd_exponent.set(preset.surface.psd_exponent)
                
                self.log(f"Loaded preset for '{material}' (optical + surface properties)")
            else:
                self.log(f"No preset found for '{material}'")
        except ImportError:
            self.log("Could not import material presets from geometry module")
    
    def _edit_layers_dialog(self):
        """Open dialog to edit custom fiber layers."""
        # Create a simple dialog for editing layers
        dialog = tk.Toplevel(self)
        dialog.title("Edit Fiber Layers")
        dialog.geometry("600x400")
        dialog.transient(self)
        
        ttk.Label(dialog, text="Custom Fiber Layers", font=("", 12, "bold")).pack(pady=8)
        ttk.Label(dialog, text="Define concentric layers from outside to inside.\n"
                  "Each layer has: scale (0-1), type, thickness, IOR, absorption").pack(pady=4)
        
        # Layer list frame
        list_frame = ttk.Frame(dialog)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)
        
        # Layer list with scrollbar
        layer_list = tk.Listbox(list_frame, height=10)
        layer_scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=layer_list.yview)
        layer_list.configure(yscrollcommand=layer_scrollbar.set)
        layer_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        layer_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Populate with current layers
        for i, layer_def in enumerate(self.layer_definitions):
            layer_list.insert(tk.END, f"Layer {i}: {layer_def.get('layer_type', 'core')} - scale={layer_def.get('scale', 0.9):.2f}")
        
        # Add/Edit/Remove buttons
        btn_frame = ttk.Frame(dialog)
        btn_frame.pack(fill=tk.X, padx=8, pady=4)
        
        def add_layer():
            new_layer = {
                'scale': 0.9, 'layer_type': 'core', 'thickness_um': 1.0,
                'ior': 1.5, 'ior_imaginary': 0.0, 'dye_concentration': 0.0
            }
            self.layer_definitions.append(new_layer)
            layer_list.insert(tk.END, f"Layer {len(self.layer_definitions)-1}: core - scale=0.90")
            self.layer_count.set(len(self.layer_definitions))
        
        def remove_layer():
            sel = layer_list.curselection()
            if sel:
                idx = sel[0]
                layer_list.delete(idx)
                del self.layer_definitions[idx]
                self.layer_count.set(len(self.layer_definitions))
        
        ttk.Button(btn_frame, text="Add Layer", command=add_layer).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_frame, text="Remove Layer", command=remove_layer).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_frame, text="Close", command=dialog.destroy).pack(side=tk.RIGHT, padx=4)
    
    def _browse_export_path(self):
        """Open directory browser for export base path."""
        path = filedialog.askdirectory(
            initialdir=self.export_base_path.get(),
            title="Select Export Base Directory"
        )
        if path:
            self.export_base_path.set(path)
    
    def _get_default_symmetry(self, mode):
        """Get default symmetry settings based on bundle mode."""
        # Structured modes: Symmetry destroys orientation unless perfectly aligned
        if mode in ['hex', 'linear']:
            return False, False, True  # sx=F, sy=F, sz=T
        
        # Stochastic modes: Symmetry helps denoise (Y-sym is generally safe for centered random distributions)
        # sampled, statistical, random
        return False, True, True  # sx=F, sy=T, sz=T

    def _init_default_bundle(self):
        """Initialize with one default bundle configuration."""
        mode = 'sampled'
        sx, sy, sz = self._get_default_symmetry(mode)
        
        self.bundle_list = [{
            'name': 'bundle_0',
            'mode': mode,
            'fiber_count': 10,
            'packing_density': 0.5,
            'rotation_var': False,
            'rotation_std': 15.0,
            'region': 'all',           # 'all', 'core', or 'edge' - fiber region selection
            'scale_var': True,         # Whether to apply scale variation from source
            'preserve_ply': True,      # Whether to maintain ply structure
            'sym_x': sx,            # Local symmetry X
            'sym_y': sy,             # Local symmetry Y (defaults to True for denoising)
            'sym_z': sz,             # Local symmetry Z (defaults to True for reciprocity)
            'uniform_phi': False,   # Azimuthal uniformity (circular: compute 1 phi, project to all)
        }]
    
    def _build_bundle_list_ui(self, parent_frame):
        """Build the list-based multi-fiber bundle configuration UI."""
        # Main frame
        multi_bundle_frame = ttk.LabelFrame(parent_frame, text="Multi-Fiber Bundle Settings")
        multi_bundle_frame.pack(fill=tk.X, padx=6, pady=4)
        
        # Tooltip definitions for bundle parameters
        self._bundle_tooltips = {
            'frame': "Configure multiple fiber bundles for export. Each bundle can have different generation settings.\nStatistics shown are computed from the loaded yarn curves.",
            'stats': "Current yarn statistics (computed from loaded curves after Preview/Generate):\n• Click 'Preview Wavelet' or 'Generate' to compute statistics\n• Values update automatically when yarn data changes",
            'add': "Add a new bundle configuration to the list",
            'remove': "Remove the selected bundle from the list",
            'duplicate': "Duplicate the selected bundle with same settings",
            'name': "Unique identifier for this bundle (used in filenames).\nExample: 'dense_core', 'edge_sample', 'statistical_1'",
            'mode': {
                'label': "Generation mode determines how fibers are selected:\n• sampled: Extract from actual yarn at ranked density locations\n• statistical: Generate using observed yarn statistics\n• random: Randomly select fibers from yarn",
                'sampled': "SAMPLED MODE:\n• Extracts fibers centered on the Nth densest location\n• Bundle 0 = densest region, Bundle 1 = 2nd densest, etc.\n• Fiber count determined by coherence radius\n• Uses actual fiber positions and rotations",
                'statistical': "STATISTICAL MODE:\n• Generates fiber positions using observed yarn statistics\n• Samples scale, rotation, spacing from actual yarn distribution\n• Fiber count is exactly as specified\n• Packing density controls fiber spacing",
                'random': "RANDOM MODE:\n• Randomly selects fibers from anywhere in yarn\n• Re-centers selection to origin\n• Preserves actual fiber shapes, scales, rotations\n• Optionally adds rotation variation",
            },
            'fiber_count': "Target number of fibers in bundle.\n• SAMPLED: Ignored (determined by coherence radius)\n• STATISTICAL: Auto-calculated from Density\n• RANDOM: Number of fibers to randomly select\nTypical range: 5-50 fibers",
            'packing': "Target packing density (area fraction 0.0-1.0).\n• STATISTICAL: Primary driver for fiber count.\n   Use Yarn Average (stats above) for realism.\n   Higher = Denser bundle.\n• RANDOM: Ignored.",
            'rotation_var': "Enable fiber rotation variation.\n• SAMPLED: Ignored (uses actual rotations)\n• STATISTICAL: Samples from observed rotation distribution\n• RANDOM: Adds Gaussian noise with specified std dev",
            'rotation_std': "Rotation variation standard deviation (degrees).\n• Used when 'Rot' checkbox is enabled\n• RANDOM mode: Gaussian noise σ\n• STATISTICAL: Uses observed yarn rotation σ\nTypical: 10-30° for natural yarns",
            'scale_var': "Enable fiber scale (size) variation.\n• Samples from observed yarn scale distribution\n• Mean and std shown in statistics above\n• Only affects STATISTICAL mode",
            'spacing_var': "Spacing randomness variance.\n• Checked: Random/Poisson spacing (Statistical Only)\n• Unchecked: Uniform Hexagonal Gridding\n• Only affects STATISTICAL mode",
            'use_core': "Prefer fibers from yarn core region.\n• Core = inner 50% of fibers by distance from center\n• Edge = outer 50%\n• Affects fiber selection in RANDOM mode\n• STATISTICAL uses regional statistics when enabled",
            'region': "Select region for fiber selection/generation:\n• All: Use entire yarn cross-section\n• Core: Inner 50% (denser, more aligned)\n• Edge: Outer 50% (looser, more varied)\n• Affects RANDOM selection and STATISTICAL generation",
            'preserve_ply': "Preserve ply structure in bundle.\n• When enabled, maintains ply groupings\n• When disabled, treats all fibers equally\n• Affects fiber coloring in plots",
        }
        
        _Tooltip(multi_bundle_frame, self._bundle_tooltips['frame'])
        
        # === Yarn Statistics Display (read-only) ===
        stats_frame = ttk.LabelFrame(multi_bundle_frame, text="Current Yarn Statistics")
        stats_frame.pack(fill=tk.X, padx=6, pady=4)
        _Tooltip(stats_frame, self._bundle_tooltips['stats'])
        
        # Initialize statistics variables
        self._yarn_stats_vars = {
            'n_fibers': tk.StringVar(value="--"),
            'n_plies': tk.StringVar(value="--"),
            'fiber_radius': tk.StringVar(value="--"),
            'yarn_radius': tk.StringVar(value="--"),
            'coherence_radius': tk.StringVar(value="--"),
            'packing_density': tk.StringVar(value="--"),
            'scale_mean': tk.StringVar(value="--"),
            'scale_std': tk.StringVar(value="--"),
            'rotation_std': tk.StringVar(value="--"),
            'nn_spacing_mean': tk.StringVar(value="--"),
            'nn_spacing_std': tk.StringVar(value="--"),
            'core_fibers': tk.StringVar(value="--"),
            'edge_fibers': tk.StringVar(value="--"),
        }
        
        # Row 1: Basic counts
        row1 = ttk.Frame(stats_frame)
        row1.pack(fill=tk.X, padx=4, pady=1)
        
        lbl = ttk.Label(row1, text="Fibers:", width=8)
        lbl.pack(side=tk.LEFT)
        _Tooltip(lbl, "Total number of fibers in loaded yarn cross-section")
        ttk.Label(row1, textvariable=self._yarn_stats_vars['n_fibers'], width=6).pack(side=tk.LEFT)
        
        lbl = ttk.Label(row1, text="Plies:", width=6)
        lbl.pack(side=tk.LEFT, padx=(8,0))
        _Tooltip(lbl, "Number of distinct plies in yarn structure")
        ttk.Label(row1, textvariable=self._yarn_stats_vars['n_plies'], width=4).pack(side=tk.LEFT)
        
        lbl = ttk.Label(row1, text="Core:", width=6)
        lbl.pack(side=tk.LEFT, padx=(8,0))
        _Tooltip(lbl, "Fibers in core region (inner 50% by distance from center)")
        ttk.Label(row1, textvariable=self._yarn_stats_vars['core_fibers'], width=4).pack(side=tk.LEFT)
        
        lbl = ttk.Label(row1, text="Edge:", width=6)
        lbl.pack(side=tk.LEFT, padx=(8,0))
        _Tooltip(lbl, "Fibers in edge region (outer 50% by distance from center)")
        ttk.Label(row1, textvariable=self._yarn_stats_vars['edge_fibers'], width=4).pack(side=tk.LEFT)
        
        # Row 2: Radii
        row2 = ttk.Frame(stats_frame)
        row2.pack(fill=tk.X, padx=4, pady=1)
        
        lbl = ttk.Label(row2, text="Fiber R:", width=8)
        lbl.pack(side=tk.LEFT)
        _Tooltip(lbl, "Physical fiber radius (μm)\nUsed for EM field calculations and coherence")
        ttk.Label(row2, textvariable=self._yarn_stats_vars['fiber_radius'], width=8).pack(side=tk.LEFT)
        
        lbl = ttk.Label(row2, text="Yarn R:", width=8)
        lbl.pack(side=tk.LEFT, padx=(4,0))
        _Tooltip(lbl, "Yarn bounding radius (μm)\nMaximum fiber distance from center + fiber radius")
        ttk.Label(row2, textvariable=self._yarn_stats_vars['yarn_radius'], width=8).pack(side=tk.LEFT)
        
        lbl = ttk.Label(row2, text="Coher R:", width=8)
        lbl.pack(side=tk.LEFT, padx=(4,0))
        _Tooltip(lbl, "Coherence radius (μm)\nFibers within this radius scatter coherently\nUsed for multi-fiber bundle domain size")
        ttk.Label(row2, textvariable=self._yarn_stats_vars['coherence_radius'], width=8).pack(side=tk.LEFT)
        
        # Row 3: Packing and spacing
        row3 = ttk.Frame(stats_frame)
        row3.pack(fill=tk.X, padx=4, pady=1)
        
        lbl = ttk.Label(row3, text="Packing:", width=8)
        lbl.pack(side=tk.LEFT)
        _Tooltip(lbl, "Packing density (area fraction)\nRatio of fiber area to convex hull area\n0.3-0.5 = loose, 0.5-0.7 = typical, >0.7 = tight")
        ttk.Label(row3, textvariable=self._yarn_stats_vars['packing_density'], width=6).pack(side=tk.LEFT)
        
        lbl = ttk.Label(row3, text="NN gap:", width=8)
        lbl.pack(side=tk.LEFT, padx=(4,0))
        _Tooltip(lbl, "Nearest-neighbor edge-to-edge gap (μm)\nMean ± std of minimum gap to closest fiber\nNegative = overlapping fibers")
        ttk.Label(row3, textvariable=self._yarn_stats_vars['nn_spacing_mean'], width=12).pack(side=tk.LEFT)
        
        # Row 4: Scale and rotation variation
        row4 = ttk.Frame(stats_frame)
        row4.pack(fill=tk.X, padx=4, pady=1)
        
        lbl = ttk.Label(row4, text="Scale:", width=8)
        lbl.pack(side=tk.LEFT)
        _Tooltip(lbl, "Fiber scale/size statistics (μm)\nMean ± std of fiber radii\nUsed for statistical bundle generation")
        ttk.Label(row4, textvariable=self._yarn_stats_vars['scale_mean'], width=12).pack(side=tk.LEFT)
        
        lbl = ttk.Label(row4, text="Rot σ:", width=6)
        lbl.pack(side=tk.LEFT, padx=(4,0))
        _Tooltip(lbl, "Rotation standard deviation (degrees)\nCircular std of fiber orientations\nUsed for statistical rotation variation")
        ttk.Label(row4, textvariable=self._yarn_stats_vars['rotation_std'], width=8).pack(side=tk.LEFT)
        
        # Button row: Add, Remove, Duplicate
        btn_row = ttk.Frame(multi_bundle_frame)
        btn_row.pack(fill=tk.X, padx=6, pady=4)
        
        add_btn = ttk.Button(btn_row, text="+ Add", width=8, command=self._add_bundle)
        add_btn.pack(side=tk.LEFT, padx=2)
        _Tooltip(add_btn, self._bundle_tooltips['add'])
        
        remove_btn = ttk.Button(btn_row, text="- Remove", width=8, command=self._remove_bundle)
        remove_btn.pack(side=tk.LEFT, padx=2)
        _Tooltip(remove_btn, self._bundle_tooltips['remove'])
        
        dup_btn = ttk.Button(btn_row, text="Duplicate", width=8, command=self._duplicate_bundle)
        dup_btn.pack(side=tk.LEFT, padx=2)
        _Tooltip(dup_btn, self._bundle_tooltips['duplicate'])
        
        # Info label
        self._bundle_count_label = ttk.Label(btn_row, text="1 bundle(s)")
        self._bundle_count_label.pack(side=tk.RIGHT, padx=8)
        
        # Scrollable list container
        list_container = ttk.Frame(multi_bundle_frame)
        list_container.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)
        
        # Canvas + scrollbar for bundle list
        self._bundle_canvas = tk.Canvas(list_container, height=140, highlightthickness=0)
        scrollbar = ttk.Scrollbar(list_container, orient="vertical", command=self._bundle_canvas.yview)
        self._bundle_list_frame = ttk.Frame(self._bundle_canvas)
        
        self._bundle_list_frame.bind(
            "<Configure>",
            lambda e: self._bundle_canvas.configure(scrollregion=self._bundle_canvas.bbox("all"))
        )
        
        self._bundle_canvas.create_window((0, 0), window=self._bundle_list_frame, anchor="nw")
        self._bundle_canvas.configure(yscrollcommand=scrollbar.set)
        
        self._bundle_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Track if mouse is over bundle area for mousewheel handling
        self._mouse_over_bundle_canvas = False
        
        def _on_bundle_mousewheel(event):
            """Handle mousewheel only if mouse is over bundle canvas."""
            if self._mouse_over_bundle_canvas:
                self._bundle_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
                return "break"  # Prevent propagation only when we handle it
            # Don't return "break" - let the event propagate to parent scrollable areas
        
        def _on_enter_bundle(event):
            self._mouse_over_bundle_canvas = True
        
        def _on_leave_bundle(event):
            self._mouse_over_bundle_canvas = False
        
        # Bind mousewheel to canvas (not bind_all which breaks other scrolling)
        self._bundle_canvas.bind("<MouseWheel>", _on_bundle_mousewheel)
        self._bundle_list_frame.bind("<MouseWheel>", _on_bundle_mousewheel)
        
        # Track mouse enter/leave
        self._bundle_canvas.bind("<Enter>", _on_enter_bundle)
        self._bundle_canvas.bind("<Leave>", _on_leave_bundle)
        self._bundle_list_frame.bind("<Enter>", _on_enter_bundle)
        self._bundle_list_frame.bind("<Leave>", _on_leave_bundle)
        
        # Store widget references for each bundle row
        self._bundle_row_widgets = []
        
        # Build initial rows
        self._rebuild_bundle_rows()
    
    def _rebuild_bundle_rows(self):
        """Rebuild all bundle row widgets from bundle_list."""
        # Clear existing rows
        for widget in self._bundle_list_frame.winfo_children():
            widget.destroy()
        self._bundle_row_widgets = []
        
        # Column widths for alignment (in characters)
        col_widths = {
            'sel': 3, 'name': 10, 'mode': 9, 'fibers': 5, 
            'pack': 5, 'radius': 8, 'region': 5, 'rot_cb': 3, 'rot_std': 5, 
            'scale_cb': 3, 'space_cb': 3, 'ply_cb': 3,
            'sym_x': 2, 'sym_y': 2, 'sym_z': 2, 'uniform_phi': 2, 'est': 15
        }
        
        # Header row (Row 0 of grid) (removed header frame to ensure column alignment)
        
        # Use grid for alignment directly in _bundle_list_frame
        h_sel = ttk.Label(self._bundle_list_frame, text="Sel", width=col_widths['sel'], anchor='center')
        h_sel.grid(row=0, column=0, padx=1, sticky='w')
        _Tooltip(h_sel, "Select bundles for Remove/Duplicate operations")
        
        h_name = ttk.Label(self._bundle_list_frame, text="Name", width=col_widths['name'], anchor='w')
        h_name.grid(row=0, column=1, padx=1, sticky='w')
        _Tooltip(h_name, self._bundle_tooltips['name'])
        
        h_mode = ttk.Label(self._bundle_list_frame, text="Mode", width=col_widths['mode'], anchor='w')
        h_mode.grid(row=0, column=2, padx=1, sticky='w')
        _Tooltip(h_mode, self._bundle_tooltips['mode']['label'])
        
        h_fibers = ttk.Label(self._bundle_list_frame, text="Count*", width=col_widths['fibers'], anchor='center')
        h_fibers.grid(row=0, column=3, padx=1, sticky='w')
        _Tooltip(h_fibers, "Target Fiber count.\n*Auto-calculated in Statistical mode based on Density.")
        
        h_pack = ttk.Label(self._bundle_list_frame, text="Dst/Spc", width=col_widths['pack'], anchor='center')
        h_pack.grid(row=0, column=4, padx=1, sticky='w')
        _Tooltip(h_pack, "Packing Density or Spacing.\n - Standard/Stat: Density (0.0-1.0)\n - Linear/Hex: Spacing (microns)")
        
        h_radius = ttk.Label(self._bundle_list_frame, text="Radius", width=col_widths['radius'], anchor='center')
        h_radius.grid(row=0, column=5, padx=1, sticky='w')
        _Tooltip(h_radius, "Bundle Radius (microns).\nDefines the area for fiber generation.\nDefault is Coherence Radius.")
        
        h_region = ttk.Label(self._bundle_list_frame, text="Region", width=col_widths['region'], anchor='w')
        h_region.grid(row=0, column=6, padx=1, sticky='w')
        _Tooltip(h_region, self._bundle_tooltips['region'])
        
        h_rot = ttk.Label(self._bundle_list_frame, text="Rot", width=col_widths['rot_cb'], anchor='center')
        h_rot.grid(row=0, column=7, padx=1, sticky='w')
        _Tooltip(h_rot, self._bundle_tooltips['rotation_var'])
        
        h_rot_std = ttk.Label(self._bundle_list_frame, text="Rot°", width=col_widths['rot_std'], anchor='center')
        h_rot_std.grid(row=0, column=8, padx=1, sticky='w')
        _Tooltip(h_rot_std, self._bundle_tooltips['rotation_std'])
        
        h_scale = ttk.Label(self._bundle_list_frame, text="Scl", width=col_widths['scale_cb'], anchor='center')
        h_scale.grid(row=0, column=9, padx=1, sticky='w')
        _Tooltip(h_scale, self._bundle_tooltips['scale_var'])
        
        h_space = ttk.Label(self._bundle_list_frame, text="Var", width=col_widths['space_cb'], anchor='center')
        h_space.grid(row=0, column=10, padx=1, sticky='w')
        _Tooltip(h_space, "Enable Spacing Variance (Statistical Mode only).\nChecked: Randomized positions (Poisson/Random).\nUnchecked: Uniform spacing (Hexagonal/Grid).")
        
        h_ply = ttk.Label(self._bundle_list_frame, text="Ply", width=col_widths['ply_cb'], anchor='center')
        h_ply.grid(row=0, column=11, padx=1, sticky='w')
        _Tooltip(h_ply, self._bundle_tooltips['preserve_ply'])

        h_symx = ttk.Label(self._bundle_list_frame, text="Sx", width=col_widths['sym_x'], anchor='center')
        h_symx.grid(row=0, column=12, padx=1, sticky='w')
        _Tooltip(h_symx, "Symmetry X\nUse X-axis reflection symmetry to reduce noise/cost.")

        h_symy = ttk.Label(self._bundle_list_frame, text="Sy", width=col_widths['sym_y'], anchor='center')
        h_symy.grid(row=0, column=13, padx=1, sticky='w')
        _Tooltip(h_symy, "Symmetry Y\nUse Y-axis reflection symmetry to reduce noise/cost.")

        h_symz = ttk.Label(self._bundle_list_frame, text="Sz", width=col_widths['sym_z'], anchor='center')
        h_symz.grid(row=0, column=14, padx=1, sticky='w')
        _Tooltip(h_symz, "Symmetry Z\nUse Z-axis reciprocity (always recommended).")
        
        h_uphi = ttk.Label(self._bundle_list_frame, text="φ≡", width=col_widths['uniform_phi'], anchor='center')
        h_uphi.grid(row=0, column=15, padx=1, sticky='w')
        _Tooltip(h_uphi, "Uniform Azimuthal (Circular)\nCompute 1 φ angle, project to all others.\nUse for circular cross-sections.")
        
        h_est = ttk.Label(self._bundle_list_frame, text="Est. Stats", width=col_widths['est'], anchor='w', foreground='gray')
        h_est.grid(row=0, column=16, padx=4, sticky='w')
        _Tooltip(h_est, "Estimated result stats based on current yarn statistics.\nShows expected fiber count or density for Sampled/Random modes.")
        
        # Store column widths for row creation
        self._bundle_col_widths = col_widths
        
        # Create row for each bundle
        for idx, bundle in enumerate(self.bundle_list):
            self._create_bundle_row(idx, bundle)
        
        # Update count label
        self._bundle_count_label.config(text=f"{len(self.bundle_list)} bundle(s)")
        
        # Update legacy vars for backward compat
        self.multi_bundle_count.set(len(self.bundle_list))
        if self.bundle_list:
            self.multi_bundle_mode.set(self.bundle_list[0]['mode'])
    
    def _snap_hex_count(self, idx):
        """Snap fiber count to nearest perfect hexagonal number."""
        if idx >= len(self.bundle_list): return
        
        try:
            current = int(self.bundle_list[idx].get('fiber_count', 7))
        except:
            current = 7
            
        # Perfect hex numbers: 1, 7, 19, 37, 61, 91, 127, 169, 217...
        # H_n = 3*n*(n-1) + 1  (n=1 is 1 layer/center)
        # Using n for layers rings (0..k)
        # Center counts as ring 0? No usually layer count.
        # Rings:
        # 0: 1
        # 1: 1+6=7
        # 2: 7+12=19
        # ... k: count = prev + 6*k
        
        hex_nums = [1]
        for k in range(1, 20):
            hex_nums.append(hex_nums[-1] + 6*k)
            
        # Find nearest
        nearest = min(hex_nums, key=lambda x: abs(x - current))
        
        # Update
        self._bundle_row_widgets[idx]['fiber_count'].set(nearest)
        self._on_bundle_field_change(idx, 'fiber_count', nearest)
        
    def _create_bundle_row(self, idx, bundle):
        """Create a single bundle configuration row with all options."""
        # Using the same parent frame (self._bundle_list_frame) rather than a new row frame
        # ensures proper column alignment across all rows and headers.
        
        # Row index starts at 1, because headers are at row 0
        grid_row = idx + 1
        
        cw = self._bundle_col_widths
        
        # Selection checkbox
        sel_var = tk.BooleanVar(value=False)
        sel_cb = ttk.Checkbutton(self._bundle_list_frame, variable=sel_var, width=cw['sel'])
        sel_cb.grid(row=grid_row, column=0, padx=1, sticky='w')
        _Tooltip(sel_cb, f"Select bundle {idx} for Remove/Duplicate")
        
        # Name entry
        name_var = tk.StringVar(value=bundle.get('name', f'bundle_{idx}'))
        name_entry = ttk.Entry(self._bundle_list_frame, textvariable=name_var, width=cw['name'])
        name_entry.grid(row=grid_row, column=1, padx=1, sticky='w')
        name_entry.bind('<FocusOut>', lambda e, i=idx: self._on_bundle_field_change(i, 'name', name_var.get()))
        _Tooltip(name_entry, self._bundle_tooltips['name'])
        
        # Mode combobox
        mode_var = tk.StringVar(value=bundle.get('mode', 'sampled'))
        mode_combo = ttk.Combobox(self._bundle_list_frame, textvariable=mode_var, width=cw['mode'], state='readonly',
                                   values=['sampled', 'statistical', 'random', 'linear', 'hex'])
        mode_combo.grid(row=grid_row, column=2, padx=1, sticky='w')
        mode_combo.bind('<<ComboboxSelected>>', lambda e, i=idx: self._on_bundle_mode_selected(i, mode_var.get()))
        self._update_mode_tooltip(mode_combo, mode_var.get())
        
        # Fiber count spinbox
        fiber_var = tk.IntVar(value=bundle.get('fiber_count', 10))
        fiber_spin = ttk.Spinbox(self._bundle_list_frame, from_=1, to=217, width=cw['fibers'], textvariable=fiber_var,
                                  command=lambda i=idx, v=fiber_var: self._on_bundle_field_change(i, 'fiber_count', v.get()))
        fiber_spin.grid(row=grid_row, column=3, padx=1, sticky='w')
        fiber_spin.bind('<FocusOut>', lambda e, i=idx, v=fiber_var: self._on_bundle_field_change(i, 'fiber_count', v.get()))
        
        # Add context menu for Hex snapping
        f_menu = tk.Menu(fiber_spin, tearoff=0)
        f_menu.add_command(label="Snap to Perfect Hex", command=lambda i=idx: self._snap_hex_count(i))
        fiber_spin.bind("<Button-3>", lambda e, m=f_menu: m.post(e.x_root, e.y_root))
        
        _Tooltip(fiber_spin, self._bundle_tooltips['fiber_count'])
        
        # Packing density entry
        packing_var = tk.DoubleVar(value=bundle.get('packing_density', 0.5))
        packing_entry = ttk.Entry(self._bundle_list_frame, textvariable=packing_var, width=cw['pack'])
        packing_entry.grid(row=grid_row, column=4, padx=1, sticky='w')
        packing_entry.bind('<FocusOut>', lambda e, i=idx, v=packing_var: self._on_bundle_field_change(i, 'packing_density', v.get()))
        _Tooltip(packing_entry, "Packing Density (0-1) OR Spacing (μm) depending on mode.")
        
        # Radius entry (New)
        # Default to current coherence radius if not set
        if 'radius' not in bundle:
            try:
                def_rad = self.coherence_radius.get()
            except:
                def_rad = "50.0"
        else:
            def_rad = bundle['radius']
            
        radius_var = tk.StringVar(value=str(def_rad))
        radius_entry = ttk.Entry(self._bundle_list_frame, textvariable=radius_var, width=cw['radius'])
        radius_entry.grid(row=grid_row, column=5, padx=1, sticky='w')
        radius_entry.bind('<FocusOut>', lambda e, i=idx, v=radius_var: self._on_bundle_field_change(i, 'radius', v.get()))
        _Tooltip(radius_entry, "Bundle Radius (microns).\nDefines the area for fiber generation.")
        
        # Region combobox
        region_var = tk.StringVar(value=bundle.get('region', 'all'))
        region_combo = ttk.Combobox(self._bundle_list_frame, textvariable=region_var, width=cw['region'], state='readonly',
                                     values=['all', 'core', 'edge'])
        region_combo.grid(row=grid_row, column=6, padx=1, sticky='w')
        region_combo.bind('<<ComboboxSelected>>', lambda e, i=idx: self._on_bundle_field_change(i, 'region', region_var.get()))
        _Tooltip(region_combo, self._bundle_tooltips['region'])
        
        # Rotation variation checkbox
        rot_var = tk.BooleanVar(value=bundle.get('rotation_var', False))
        rot_cb = ttk.Checkbutton(self._bundle_list_frame, variable=rot_var, width=cw['rot_cb'],
                                  command=lambda i=idx, v=rot_var: self._on_bundle_field_change(i, 'rotation_var', v.get()))
        rot_cb.grid(row=grid_row, column=7, padx=1, sticky='w')
        _Tooltip(rot_cb, self._bundle_tooltips['rotation_var'])
        
        # Rotation std entry
        rot_std_var = tk.DoubleVar(value=bundle.get('rotation_std', 15.0))
        rot_std_entry = ttk.Entry(self._bundle_list_frame, textvariable=rot_std_var, width=cw['rot_std'])
        rot_std_entry.grid(row=grid_row, column=8, padx=1, sticky='w')
        rot_std_entry.bind('<FocusOut>', lambda e, i=idx, v=rot_std_var: self._on_bundle_field_change(i, 'rotation_std', v.get()))
        _Tooltip(rot_std_entry, self._bundle_tooltips['rotation_std'])
        
        # Scale variation checkbox
        scale_var = tk.BooleanVar(value=bundle.get('scale_var', True))
        scale_cb = ttk.Checkbutton(self._bundle_list_frame, variable=scale_var, width=cw['scale_cb'],
                                    command=lambda i=idx, v=scale_var: self._on_bundle_field_change(i, 'scale_var', v.get()))
        scale_cb.grid(row=grid_row, column=9, padx=1, sticky='w')
        _Tooltip(scale_cb, self._bundle_tooltips['scale_var'])
        
        # Spacing variance checkbox
        space_var = tk.BooleanVar(value=bundle.get('spacing_var', True)) # Default to True (Random)
        space_cb = ttk.Checkbutton(self._bundle_list_frame, variable=space_var, width=cw['space_cb'],
                                    command=lambda i=idx, v=space_var: self._on_bundle_field_change(i, 'spacing_var', v.get()))
        space_cb.grid(row=grid_row, column=10, padx=1, sticky='w')
        _Tooltip(space_cb, "Spacing Variance (Statistical Only).\nChecked = Random spacing.\nUnchecked = Uniform/Hex spacing.")

        # Preserve ply checkbox
        ply_var = tk.BooleanVar(value=bundle.get('preserve_ply', True))
        ply_cb = ttk.Checkbutton(self._bundle_list_frame, variable=ply_var, width=cw['ply_cb'],
                                  command=lambda i=idx, v=ply_var: self._on_bundle_field_change(i, 'preserve_ply', v.get()))
        ply_cb.grid(row=grid_row, column=11, padx=1, sticky='w')
        _Tooltip(ply_cb, self._bundle_tooltips['preserve_ply'])
        
        # Sym X
        symx_var = tk.BooleanVar(value=bundle.get('sym_x', False))
        symx_cb = ttk.Checkbutton(self._bundle_list_frame, variable=symx_var, width=cw['sym_x'],
                                  command=lambda i=idx, v=symx_var: self._on_bundle_field_change(i, 'sym_x', v.get()))
        symx_cb.grid(row=grid_row, column=12, padx=1, sticky='w')
        _Tooltip(symx_cb, "Symmetry X\nUse X-axis reflection symmetry to reduce noise/cost.")

        # Sym Y
        symy_var = tk.BooleanVar(value=bundle.get('sym_y', True))
        symy_cb = ttk.Checkbutton(self._bundle_list_frame, variable=symy_var, width=cw['sym_y'],
                                  command=lambda i=idx, v=symy_var: self._on_bundle_field_change(i, 'sym_y', v.get()))
        symy_cb.grid(row=grid_row, column=13, padx=1, sticky='w')
        _Tooltip(symy_cb, "Symmetry Y\nUse Y-axis reflection symmetry to reduce noise/cost.")

        # Sym Z
        symz_var = tk.BooleanVar(value=bundle.get('sym_z', True))
        symz_cb = ttk.Checkbutton(self._bundle_list_frame, variable=symz_var, width=cw['sym_z'],
                                  command=lambda i=idx, v=symz_var: self._on_bundle_field_change(i, 'sym_z', v.get()))
        symz_cb.grid(row=grid_row, column=14, padx=1, sticky='w')
        _Tooltip(symz_cb, "Symmetry Z\nUse Z-axis reciprocity (always recommended).")

        # Uniform Phi (Circular symmetry)
        uphi_var = tk.BooleanVar(value=bundle.get('uniform_phi', False))
        uphi_cb = ttk.Checkbutton(self._bundle_list_frame, variable=uphi_var, width=cw['uniform_phi'],
                                  command=lambda i=idx, v=uphi_var: self._on_bundle_field_change(i, 'uniform_phi', v.get()))
        uphi_cb.grid(row=grid_row, column=15, padx=1, sticky='w')
        _Tooltip(uphi_cb, "Uniform Azimuthal (Circular)\nCompute 1 φ angle, project to all others.\nUse for circular cross-sections.")

        # Estimate Label
        est_lbl = ttk.Label(self._bundle_list_frame, text="--", width=cw['est'], foreground='gray', font=("Segoe UI", 8))
        est_lbl.grid(row=grid_row, column=16, padx=4, sticky='w')
        
        # Store widget references - now includes widget instances since they are in shared parent
        self._bundle_row_widgets.append({
            'row_idx': grid_row, # Helper for debug if needed
            'row': self._bundle_list_frame, # Parent container is now shared
            'subset_widgets': [ # Explicitly track children belonging to this row for enabling/disabling
                sel_cb, name_entry, mode_combo, fiber_spin, packing_entry, radius_entry,
                region_combo, rot_cb, rot_std_entry, scale_cb, space_cb, ply_cb,
                symx_cb, symy_cb, symz_cb, uphi_cb
            ],
            'selected': sel_var,
            'name': name_var,
            'mode': mode_var,
            'mode_combo': mode_combo,
            'fiber_count': fiber_var,
            'fiber_spin': fiber_spin, # Added explicit ref
            'packing': packing_var,
            'packing_entry': packing_entry, # Added explicit ref
            'radius': radius_var, # New
            'radius_entry': radius_entry, # New
            'region': region_var,
            'rotation_var': rot_var,
            'rotation_std': rot_std_var,
            'scale_var': scale_var,
            'spacing_var': space_var,
            'spacing_cb': space_cb, # Added explicit ref
            'preserve_ply': ply_var,
            'sym_x': symx_var,
            'sym_y': symy_var,
            'sym_z': symz_var,
            'uniform_phi': uphi_var,
            'est_label': est_lbl, # Added explicit ref
        })
        
        # Apply mode-specific widget states and update estimate
        self._update_bundle_row_states(idx, bundle.get('mode', 'sampled'))
        self._update_bundle_estimate(idx)

    def _get_bundle_radius_um(self, idx):
        """Get the effective radius in microns for a bundle."""
        if idx >= len(self.bundle_list): return 0.0
        
        # Get raw value
        val = self.bundle_list[idx].get('radius')
        
        try:
            return float(val)
        except:
            # Fallback (e.g. if empty or old '1.0x' format)
            # Return current coherence radius as a safe default
            try:
                return float(self.coherence_radius.get())
            except:
                return 50.0

    def _update_bundle_estimate(self, idx):
        """Update the estimate label for a specific bundle row."""
        if idx >= len(self._bundle_row_widgets) or idx >= len(self.bundle_list): return
        
        widgets = self._bundle_row_widgets[idx]
        bundle = self.bundle_list[idx]
        mode = bundle.get('mode', 'sampled')
        lbl = widgets.get('est_label')
        
        text = "--"
        
        try:
            # Need fiber radius and yarn packing for robust estimates
            # Defaults
            fiber_r = 0.0
            yarn_packing = 0.5
            
            if hasattr(self, '_yarn_stats_vars'):
                fr_str = self._yarn_stats_vars['fiber_radius'].get()
                if fr_str and fr_str != "--":
                     fiber_r = float(fr_str.replace('μm', ''))
                
                yp_str = self._yarn_stats_vars['packing_density'].get()
                if yp_str and yp_str != "--":
                    yarn_packing = float(yp_str)
            
            # Fallback fiber radius
            if fiber_r <= 0:
                fiber_r = self.fiber_diameter_um.get() / 2.0
            
            # Get bundle specific radius (replaces global coherence_r)
            radius_eff = self._get_bundle_radius_um(idx)
            
            if mode == 'sampled':
                # Estimate N based on yarn packing
                if radius_eff > 0 and fiber_r > 0:
                    # N = (R_coh / r_fib)^2 * packing
                    n_est = int((radius_eff**2 / fiber_r**2) * yarn_packing)
                    text = f"Est. N ≈ {n_est}"
                else:
                    text = "Need Radius"
                    
            elif mode == 'random':
                # Estimate Density based on user N
                n_user = bundle.get('fiber_count', 10)
                if radius_eff > 0 and fiber_r > 0:
                    # P = N * (r_fib / R_coh)^2
                    dens_est = n_user * (fiber_r**2 / radius_eff**2)
                    text = f"Est. ρ ≈ {dens_est:.2f}"
                else:
                    text = "Need Radius"
                    
            elif mode == 'statistical':
                # Show calculated N (redundant with box but confirms calculation)
                n_calc = widgets['fiber_count'].get()
                text = f"Calc N = {n_calc}"
            
            elif mode == 'linear':
                # Estimate total length: (N-1) * spacing
                try:
                    count = int(bundle.get('fiber_count', 10))
                    spacing = float(bundle.get('packing_density', 15.0)) # Reuse density field as spacing
                    length = (count - 1) * spacing if count > 0 else 0
                    text = f"L ≈ {length:.1f}μm"
                except:
                    text = "L = --"
                
            elif mode == 'hex':
                # Estimate diameter
                try:
                    count = int(bundle.get('fiber_count', 7))
                    spacing = float(bundle.get('packing_density', 15.0)) # Reuse density field as spacing
                    import math
                    # Rough approx for hex packing diameter
                    # Area ≈ N * spacing^2 * sin(60)
                    # Radius R ≈ spacing * sqrt(N) * c
                    # Better: diam = 2 * spacing * sqrt(N/pi) * 1.1 (packing factor)
                    # Simple approx: Layers ~ sqrt(N/3), Diam ~ 2*Layers*Spacing
                    layers = math.sqrt(count/3.0) if count > 0 else 0
                    diam = 2 * layers * spacing
                    text = f"D ≈ {diam:.1f}μm"
                except:
                    text = "D = --"
                
        except Exception:
            pass
            
        lbl.config(text=text)

    def _update_all_bundle_estimates(self):
        """Update estimates for all bundle rows."""
        for i in range(len(self.bundle_list)):
            self._update_bundle_estimate(i)

    def _update_mode_tooltip(self, widget, mode):
        """Update the tooltip for a mode combobox based on current mode."""
        mode_tips = self._bundle_tooltips['mode']
        
        # Add basic descriptions for new modes
        if mode == 'linear':
            tips = "Generate a single line of fibers.\nUses 'Dst/Spc' as spacing in microns.\nUses 'Rot' as line angle."
        elif mode == 'hex':
            tips = "Generate a hexagonal packed cluster.\nUses 'Dst/Spc' as center-to-center spacing in microns.\nTip: Use perfect hex counts (7, 19, 37, 61...) for full rings."
        else:
            tips = mode_tips.get(mode, mode_tips['label'])
            
        _Tooltip(widget, f"{mode_tips['label']}\n\nCurrent: {tips}")
    
    def _on_bundle_mode_selected(self, idx, mode):
        """Handle mode selection change for a bundle."""
        if idx < len(self.bundle_list):
            self.bundle_list[idx]['mode'] = mode
            
            # Update symmetry defaults for the new mode
            sx, sy, sz = self._get_default_symmetry(mode)
            self.bundle_list[idx]['sym_x'] = sx
            self.bundle_list[idx]['sym_y'] = sy
            self.bundle_list[idx]['sym_z'] = sz

            # Update tooltip and widgets
            if idx < len(self._bundle_row_widgets):
                widgets = self._bundle_row_widgets[idx]
                self._update_mode_tooltip(widgets['mode_combo'], mode)
                
                # Update symmetry checkboxes
                if 'sym_x' in widgets: widgets['sym_x'].set(sx)
                if 'sym_y' in widgets: widgets['sym_y'].set(sy)
                if 'sym_z' in widgets: widgets['sym_z'].set(sz)
                
                # Update widget states based on mode
                self._update_bundle_row_states(idx, mode)
                
                # If switching to statistical, update count from density immediately
                if mode == 'statistical':
                    self._recalc_statistical_count(idx)
                    
                # If switching to Linear/Hex, set default Spacing if value is small (<1.0)
                if mode in ['linear', 'hex']:
                     try:
                        curr_pack = float(self.bundle_list[idx].get('packing_density', 0.5))
                        if curr_pack <= 1.0:
                             # Likely a density value, switch to default microns (e.g. 15um)
                             # Ideally use fiber diameter + gap, but hard constant is safer than 0.5um
                             self._bundle_row_widgets[idx]['packing'].set("15.0")
                             self.bundle_list[idx]['packing_density'] = 15.0
                     except:
                         pass
                
                # Update estimates
                self._update_bundle_estimate(idx)

    def _update_bundle_row_states(self, idx, mode):
        """Update widget enabled/disabled states based on mode.
        
        Mode-specific behavior:
        - SAMPLED: Count ignored (uses coherence), packing ignored, region used, rot/scale from source
        - STATISTICAL: Count derived from packing, packing user-set, region affects stats, rot/scale generated
        - RANDOM: Count used, packing ignored, region used for selection, rot adds noise
        - LINEAR: Count used, Packing=Spacing(um), Radius ignored, Region ignored/all
        - HEX: Count used, Packing=Spacing(um), Radius ignored
        """
        if idx >= len(self._bundle_row_widgets):
            return
        
        widgets = self._bundle_row_widgets[idx]
        # Use stored subset widgets instead of traversing parent container
        target_widgets = widgets.get('subset_widgets', [])
        
        # Reset all to normal first
        for child in target_widgets:
            try:
                child.config(state='normal')
            except:
                pass
        
        if mode == 'sampled':
            # Sampled: fiber_count, packing, spacing_var ignored
            for child in target_widgets:
                grid_info = child.grid_info()
                col = grid_info.get('column', -1)
                if col == 3:  # fiber_count
                    try: child.config(state='disabled')
                    except: pass
                elif col == 4:  # packing
                    try: child.config(state='disabled')
                    except: pass
                elif col == 10:  # spacing_var (was 9)
                     try: child.config(state='disabled')
                     except: pass
                        
        elif mode == 'statistical':
            # Statistical: Count is derived from density
            # Disable fiber count input (it will be auto-calculated)
            for child in target_widgets:
                grid_info = child.grid_info()
                col = grid_info.get('column', -1)
                if col == 3:  # fiber_count
                    try: child.config(state='disabled')
                    except: pass
            
            # Helper to recalculate count
            self._recalc_statistical_count(idx)
            
        elif mode == 'random':
            # Random: packing and spacing_var ignored (always random)
            for child in target_widgets:
                grid_info = child.grid_info()
                col = grid_info.get('column', -1)
                if col == 4:  # packing column
                    try: child.config(state='disabled')
                    except: pass
                elif col == 10:  # spacing_var column (was 9)
                    try: child.config(state='disabled')
                    except: pass

        elif mode == 'linear' or mode == 'hex':
             # Linear/Hex: 
             # - Count: Enabled
             # - Packing: Enabled (repurposed as Spacing in microns)
             # - Radius: Disabled (defined by arrangement)
             # - Region: Disabled (usually explicit arrangements override region)
             # - Spacing Var: Disabled
             for child in target_widgets:
                grid_info = child.grid_info()
                col = grid_info.get('column', -1)
                if col == 5:  # Radius
                    try: child.config(state='disabled')
                    except: pass
                elif col == 6:  # Region
                    # Optional: maybe linear fits in a region? But usually explicit.
                    try: child.config(state='disabled')
                    except: pass
                elif col == 10: # Spacing Var
                    try: child.config(state='disabled')
                    except: pass
    
    def _recalc_statistical_count(self, idx):
        """Calculate and update fiber count based on packing density for statistical mode."""
        if idx >= len(self.bundle_list): return
        
        # Get parameters
        try:
            packing = float(self.bundle_list[idx].get('packing_density', 0.5))
            radius_eff = self._get_bundle_radius_um(idx)
            
            # Get fiber radius from stats if available, else use default
            fiber_r = 0.0
            if hasattr(self, '_yarn_stats_vars'): 
                fr_str = self._yarn_stats_vars['fiber_radius'].get()
                if fr_str and fr_str != "--":
                     fiber_r = float(fr_str.replace('μm', ''))
            
            # If default stats missing, use fiber_diameter_um / 2
            if fiber_r <= 0:
                fiber_r = self.fiber_diameter_um.get() / 2.0
            
            if fiber_r > 0 and radius_eff > 0:
                # N = (R_coh^2 / r_fib^2) * Packing
                # Area_bundle = pi * R_coh^2
                # Area_fibers = N * pi * r_fib^2
                # Packing = Area_fibers / Area_bundle = (N * r_fib^2) / R_coh^2
                count = int((radius_eff**2 / fiber_r**2) * packing)
                count = max(1, count) # Minimum 1 fiber
                
                # Update variable and list
                self._bundle_row_widgets[idx]['fiber_count'].set(count)
                self.bundle_list[idx]['fiber_count'] = count
        except Exception:
            pass # Ignore calc errors if fields are empty
            
    def _on_bundle_field_change(self, idx, field, value):
        """Handle field change for a bundle."""
        if idx < len(self.bundle_list):
            self.bundle_list[idx][field] = value
            
            # If packing density or radius changed in statistical mode, recalc count
            if (field == 'packing_density' or field == 'radius') and self.bundle_list[idx].get('mode') == 'statistical':
                self._recalc_statistical_count(idx)
            
            # Update estimates (e.g. if count changed in random mode, or packing in others)
            self._update_bundle_estimate(idx)
    
    def _add_bundle(self):
        """Add a new bundle to the list."""
        # Get default radius from coherence radius
        try:
            def_rad = float(self.coherence_radius.get()) if self.coherence_radius.get() else 50.0
        except:
            def_rad = 50.0

        new_idx = len(self.bundle_list)
        mode = 'sampled'
        sx, sy, sz = self._get_default_symmetry(mode)

        self.bundle_list.append({
            'name': f'bundle_{new_idx}',
            'mode': mode,
            'fiber_count': 10,
            'packing_density': 0.5,
            'radius': def_rad, 
            'rotation_var': False,
            'rotation_std': 15.0,
            'region': 'all',
            'scale_var': True,
            'spacing_var': True,
            'preserve_ply': True,
            'sym_x': sx,
            'sym_y': sy,
            'sym_z': sz,
            'uniform_phi': False,
        })
        self._rebuild_bundle_rows()
    
    def _remove_bundle(self):
        """Remove selected bundles from the list."""
        # Find selected rows
        to_remove = []
        for idx, widgets in enumerate(self._bundle_row_widgets):
            if widgets['selected'].get():
                to_remove.append(idx)
        
        # Remove in reverse order to preserve indices
        for idx in reversed(to_remove):
            if len(self.bundle_list) > 1:  # Keep at least one
                del self.bundle_list[idx]
        
        self._rebuild_bundle_rows()
    
    def _duplicate_bundle(self):
        """Duplicate selected bundles."""
        # Find selected rows
        to_duplicate = []
        for idx, widgets in enumerate(self._bundle_row_widgets):
            if widgets['selected'].get():
                to_duplicate.append(idx)
        
        # Duplicate each selected
        for idx in to_duplicate:
            if idx < len(self.bundle_list):
                new_bundle = self.bundle_list[idx].copy()
                new_bundle['name'] = f"{new_bundle['name']}_copy"
                self.bundle_list.append(new_bundle)
        
        self._rebuild_bundle_rows()
    
    def _get_bundle_settings(self):
        """Get bundle settings list for export."""
        if not hasattr(self, 'bundle_list') or self.bundle_list is None:
            # Return default bundle config if list is not initialized
            return [{
                'name': 'linear7',
                'mode': 'linear',
                'fiber_count': 7,
                'packing_density': 4.0,  # spacing in μm
                'rotation_var': False,
                'rotation_std': 0.0,
                'sym_x': False,
                'sym_y': False,
                'sym_z': False,
                'uniform_phi': False
            }]
        return self.bundle_list.copy() if self.bundle_list else []
    
    def _on_bundle_mode_change(self, event=None):
        """Legacy: kept for backward compatibility."""
        pass
    
    def _update_yarn_statistics_display(self, yarn_stats: dict = None):
        """Update the yarn statistics display labels from computed statistics.
        
        This method populates the statistics display in the bundle UI with
        values computed from the current yarn cross-section data.
        
        Args:
            yarn_stats: Dictionary from _analyze_yarn_statistics() containing:
                - n_fibers: Total fiber count
                - scale: {mean, std, min, max}
                - rotation: {mean, std, circular_mean, circular_std}
                - spacing: {nn_mean, nn_std, nn_min, nn_max, packing_density}
                - regional: {core: {...}, edge: {...}}
                - shape: {n_coeffs, coeff_means, coeff_stds}
                - ply: {n_plies, ply_counts}
        """
        if not hasattr(self, '_yarn_stats_vars') or not self._yarn_stats_vars:
            return
        
        if yarn_stats is None:
            # Set to defaults/unknown
            for key, var in self._yarn_stats_vars.items():
                var.set("--")
            return
        
        try:
            import math
            
            # Extract values from stats
            scale = yarn_stats.get('scale', {})
            rotation = yarn_stats.get('rotation', {})
            spacing = yarn_stats.get('spacing', {})
            regional = yarn_stats.get('regional', {})
            ply = yarn_stats.get('ply', {})
            
            # Get total fiber count directly
            n_fibers = yarn_stats.get('n_fibers', 0)
            
            # Get regional counts
            core_n = regional.get('core', {}).get('n_fibers', 0)
            edge_n = regional.get('edge', {}).get('n_fibers', 0)
            if n_fibers == 0:
                n_fibers = core_n + edge_n
            
            # Get detected fiber radius from UI if available
            detected_radius = 6.0  # default
            if hasattr(self, 'detected_fiber_radius'):
                try:
                    val = self.detected_fiber_radius.get()
                    if val and val != '--':
                        detected_radius = float(val)
                except:
                    pass
            
            # Scale statistics
            scale_mean = scale.get('mean', 1.0)
            scale_std = scale.get('std', 0.0)
            scaled_radius = detected_radius * scale_mean
            
            # Packing and spacing
            packing = spacing.get('packing_density', 0.5)
            nn_mean = spacing.get('nn_mean', 0.0)
            nn_std = spacing.get('nn_std', 0.0)
            
            # Estimate yarn radius from positions
            if packing > 0 and n_fibers > 0:
                fiber_area = math.pi * scaled_radius**2
                yarn_radius_est = math.sqrt(n_fibers * fiber_area / (packing * math.pi)) + scaled_radius
            else:
                yarn_radius_est = scaled_radius * 5  # Fallback
            
            # Coherence radius - use UI value if available
            coherence_r = yarn_radius_est  # default
            if hasattr(self, 'coherence_radius'):
                try:
                    val = self.coherence_radius.get()
                    if val and val.strip():
                        coherence_r = float(val)
                except:
                    pass
            
            # Get ply info
            n_plies = ply.get('n_plies', 1)
            
            # Rotation stats (convert from radians to degrees if needed)
            circ_std_rad = rotation.get('circular_std', 0.0)
            circ_std_deg = math.degrees(circ_std_rad) if circ_std_rad < 10 else circ_std_rad  # Check if already in degrees
            
            # Update display variables
            self._yarn_stats_vars['n_fibers'].set(str(n_fibers))
            self._yarn_stats_vars['n_plies'].set(str(n_plies))
            self._yarn_stats_vars['fiber_radius'].set(f"{scaled_radius:.1f}μm")
            self._yarn_stats_vars['yarn_radius'].set(f"{yarn_radius_est:.1f}μm")
            self._yarn_stats_vars['coherence_radius'].set(f"{coherence_r:.1f}μm")
            self._yarn_stats_vars['packing_density'].set(f"{packing:.2f}")
            self._yarn_stats_vars['scale_mean'].set(f"{scale_mean:.2f}±{scale_std:.2f}")
            self._yarn_stats_vars['scale_std'].set("")  # Merged with scale_mean
            self._yarn_stats_vars['rotation_std'].set(f"{circ_std_deg:.1f}°")
            self._yarn_stats_vars['nn_spacing_mean'].set(f"{nn_mean:.1f}±{nn_std:.1f}μm")
            self._yarn_stats_vars['nn_spacing_std'].set("")  # Merged with nn_mean
            self._yarn_stats_vars['core_fibers'].set(str(core_n))
            self._yarn_stats_vars['edge_fibers'].set(str(edge_n))
            
            # Recalculate bundle estimates when statistics update
            if hasattr(self, '_update_all_bundle_estimates'):
                self._update_all_bundle_estimates()
            
        except Exception as e:
            print(f"Error updating yarn statistics display: {e}")
            import traceback
            traceback.print_exc()
            # Set error state
            for key, var in self._yarn_stats_vars.items():
                var.set("err")

    def _on_color_enable_changed(self):
        """Called when custom color checkbox is toggled."""
        enabled = self.use_custom_ply_colors.get()
        state = tk.NORMAL if enabled else tk.DISABLED
        self.flyaway_btn.config(state=state)
        for btn in self.color_buttons:
            btn.config(state=state)

    def _pick_color(self, ply_idx: int):
        """Open color picker for a ply or flyaway (-1)."""
        from tkinter import colorchooser
        
        if ply_idx == -1:
            current = self.flyaway_color.get()
            title = "Choose Flyaway Color"
        else:
            current = self.ply_colors[ply_idx].get()
            title = f"Choose Ply {ply_idx} Color"
        
        color = colorchooser.askcolor(color=current, title=title)
        if color[1]:  # color[1] is hex string, color[0] is RGB tuple
            if ply_idx == -1:
                self.flyaway_color.set(color[1])
                self.flyaway_btn.config(bg=color[1])
            else:
                self.ply_colors[ply_idx].set(color[1])
                self.color_buttons[ply_idx].config(bg=color[1])

    def get_ply_color_dict(self) -> dict:
        """Get ply colors as a dict for passing to plotting functions.
        
        Returns None if custom colors are disabled, otherwise returns dict
        mapping ply_idx -> hex color string.
        """
        if not self.use_custom_ply_colors.get():
            return None
        
        return {
            -1: self.flyaway_color.get(),
            0: self.ply_colors[0].get(),
            1: self.ply_colors[1].get(),
            2: self.ply_colors[2].get(),
            3: self.ply_colors[3].get(),
            4: self.ply_colors[4].get(),
            5: self.ply_colors[5].get(),
        }

    def sync_from_yarn(self, yarn_type: str):
        """Update material and shape based on yarn type from Yarn tab.
        
        Args:
            yarn_type: Yarn family name (e.g., 'cotton1', 'silk1', 'polyester1')
        """
        # Update material dropdown
        material = YARN_MATERIAL_MAP.get(yarn_type, 'cotton')
        self.fiber_material.set(material)
        
        # Update shape dropdown
        shape = YARN_SHAPE_MAP.get(yarn_type, 'circular')
        self.shape_name.set(shape)
        
        # Rebuild shape params GUI with defaults for this shape
        self._rebuild_shape_params()
        
        self.log(f"Synced from yarn '{yarn_type}': material={material}, shape={shape}")

    def log(self, msg):
        self.log_text.configure(state='normal')
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state='disabled')

    def log(self, msg):
        self.log_text.configure(state='normal')
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state='disabled')
        self.app.log(msg)

    def on_generate(self):
        """Generate wavelet representations for fibers at specified Z location.
        
        This calculates fiber positions and wavelet coefficients, displaying results
        in the log. No files are saved - use "Export for Simulation" to save.
        
        Runs heavy processing in a background thread to prevent GUI freezing.
        """
        if not self.app._last_yarn_curves or not Path(self.app._last_yarn_curves).exists():
            messagebox.showerror("Error", "No yarn curves generated yet. Please go to Yarn tab and generate first.")
            return
            
        loc = self.location_cm.get()

        # Get yarn length from Generation tab (user-specified, not calculated)
        yarn_length = self.app.gen_tab.length_cm.get()
        self.log(f"Yarn length: {yarn_length} cm")
        
        # Validate location is within [0, yarn_length] and transform to curve coordinates
        # User enters 0 = start of yarn, but curves go from -length/2 to +length/2
        # So we transform: curve_z = user_z - (yarn_length / 2)
        if loc < 0 or loc > yarn_length:
            messagebox.showerror("Error", f"Z location {loc} cm is outside yarn range [0, {yarn_length}]")
            return
        
        # Transform to curve coordinate system
        curve_z = loc - (yarn_length / 2)
        self.log(f"Sampling at z={loc} cm (curve z={curve_z:.3f})")
        
        # Capture all tkinter variable values BEFORE background thread
        curves_path = self.app._last_yarn_curves
        shape_name = self.shape_name.get()
        shape_params_str = self._collect_shape_params_string()
        n_coeffs = self.n_coeffs.get()
        coherence_radius_str = self.coherence_radius.get().strip()
        wavelength_nm = self.wavelength_nm.get()
        fiber_material = self.fiber_material.get()
        relax = self.relax.get()
        relax_iters = self.relax_iters.get()
        relax_gap = self.relax_gap.get()
        compression = self.compression.get()
        placement = self.placement.get()
        placement_angle = self.placement_angle.get()
        custom_ply_colors = self.get_ply_color_dict()
        
        # Get yarn params for physical fiber radius
        yarn_params = self.app.yarn_tab.to_params()
        
        self.log("Starting wavelet generation in background thread...")
        
        def task():
            """Background task for multi-fiber bundle generation."""
            logs = []
            
            try:
                # Load curves with ply metadata
                logs.append("Loading curves...")
                curves, ply_assignments_curves = self.load_curves_with_ply_meta(curves_path)
                logs.append(f"Loaded {len(curves)} fibers")
                
                n_plies = yarn_params.nply
                fibers_per_ply = yarn_params.m
                
                # If no ply metadata, compute from yarn params
                if ply_assignments_curves is None:
                    ply_assignments_curves = self.get_ply_assignments(len(curves), n_plies, fibers_per_ply)
                
                # Parse shape params
                s_params = []
                if shape_params_str:
                    try:
                        s_params = [float(x.strip()) for x in shape_params_str.split(',') if x.strip()]
                    except ValueError:
                        logs.append("Warning: Invalid shape params, using defaults")

                # Pre-encode shape
                codec = geometry.FastCodec(n_coeffs)
                wavelets = codec.encode(shape_name, params=s_params)
                
                # Get fiber data at location
                logs.append(f"Processing z={loc} cm (curve z={curve_z:.2f})...")
                fibers_data, yarn_radius = self._get_fibers_at_location_threaded(
                    curves, curve_z, wavelets, codec,
                    relax, relax_iters, relax_gap, compression, 
                    placement, placement_angle, shape_name,
                    ply_assignments_curves
                )
                
                if not fibers_data:
                    logs.append(f"No fibers found at z={loc}")
                    return {'logs': logs, 'success': False,
                            'final_radius': None, 'detected_fiber_radius': None}
                
                logs.append(f"Found {len(fibers_data)} fibers")
                
                # Get physical fiber radius for wave optics calculations
                curves_fiber_radius_um = np.mean([f['r'] for f in fibers_data])
                user_fiber_radius_um = yarn_params.r_fiber_cm * 10000 if yarn_params.r_fiber_cm > 0 else None
                yarn_type = yarn_params.yarn
                default_physical_radius = FIBER_RADIUS_UM_DEFAULT.get(yarn_type, 5.0)
                
                if user_fiber_radius_um and user_fiber_radius_um > 0:
                    physical_fiber_radius_um = user_fiber_radius_um
                else:
                    physical_fiber_radius_um = default_physical_radius
                
                logs.append(f"Physical fiber radius: {physical_fiber_radius_um:.2f} μm")
                
                # Calculate coherence radius for multi-fiber bundle
                try:
                    if coherence_radius_str:
                        coherence_r = float(coherence_radius_str)
                        logs.append(f"Using user-specified coherence radius: {coherence_r:.2f} μm")
                    else:
                        coherence_r = optics.calculate_multi_fiber_radius(
                            fiber_radius_um=physical_fiber_radius_um,
                            shape_name=shape_name,
                            wavelength_nm=wavelength_nm,
                            material=fiber_material,
                            n_fibers_target=None
                        )
                        logs.append(f"Calculated coherence radius: {coherence_r:.2f} μm")
                except ValueError:
                    coherence_r = physical_fiber_radius_um * 6
                    logs.append(f"Using fallback coherence radius: {coherence_r:.2f} μm")
                
                # ========================================================================
                # FIND DENSEST FIBER REGION - center bundle on actual dense cluster
                # ========================================================================
                positions = np.array([[f['x'], f['y']] for f in fibers_data])
                n_fibers = len(fibers_data)
                
                # For each fiber, count how many other fibers are within coherence radius
                neighbor_counts = np.zeros(n_fibers, dtype=int)
                for i in range(n_fibers):
                    center_x, center_y = positions[i]
                    for j in range(n_fibers):
                        if i == j:
                            continue
                        dist = np.sqrt((positions[j, 0] - center_x)**2 + 
                                      (positions[j, 1] - center_y)**2)
                        if dist <= coherence_r:
                            neighbor_counts[i] += 1
                
                # Find the fiber with the most neighbors - this is the "densest" location
                densest_idx = np.argmax(neighbor_counts)
                center_fiber = fibers_data[densest_idx]
                center_x, center_y = center_fiber['x'], center_fiber['y']
                
                logs.append(f"Densest fiber index: {densest_idx} with {neighbor_counts[densest_idx]} neighbors")
                
                # ========================================================================
                # COLLECT FIBERS WITHIN COHERENCE RADIUS from densest center
                # ========================================================================
                bundle_fibers = []
                bundle_ply_indices = []
                
                # Always include center fiber at origin
                center_ply = center_fiber.get('ply_idx', -1)
                bundle_fibers.append({
                    'x': 0.0, 'y': 0.0,
                    'scale': center_fiber['scale'],
                    'rotation': center_fiber['rotation'],
                    'wavelets': center_fiber['wavelets'],
                    'r': center_fiber['r'],
                    'ply_idx': center_ply
                })
                bundle_ply_indices.append(center_ply)
                
                # Add all other fibers within coherence radius
                for i, f in enumerate(fibers_data):
                    if i == densest_idx:
                        continue
                    
                    new_x = f['x'] - center_x
                    new_y = f['y'] - center_y
                    dist_center = np.sqrt(new_x**2 + new_y**2)
                    
                    # Include fiber if edge is within coherence radius
                    if dist_center + f['r'] <= coherence_r:
                        ply_idx = f.get('ply_idx', -1)
                        bundle_fibers.append({
                            'x': new_x, 'y': new_y,
                            'scale': f['scale'],
                            'rotation': f['rotation'],
                            'wavelets': f['wavelets'],
                            'r': f['r'],
                            'ply_idx': ply_idx
                        })
                        bundle_ply_indices.append(ply_idx)
                
                logs.append(f"Multi-fiber bundle: {len(bundle_fibers)} fibers within coherence radius")
                
                # ========================================================================
                # CALCULATE EM FIELD REGIONS for INDIVIDUAL FIBER (not bundle)
                # EM regions describe single-fiber scattering physics (BCSDF validity)
                # The bundle/coherence radius describes multi-fiber wave interaction domain
                # ========================================================================
                fiber_diameter_um = physical_fiber_radius_um * 2  # Use FIBER diameter
                bundle_diameter_um = coherence_r * 2  # Bundle extent (for reference)
                em_regions = {}
                internal_coherence = {}
                extra_circles = []
                
                if OPTICS_V2_AVAILABLE:
                    try:
                        em_regions = optics.calculate_em_regions_for_diameter(
                            diameter_um=fiber_diameter_um,  # Use fiber diameter, not bundle!
                            wavelength_nm=wavelength_nm
                        )
                        logs.append(f"EM regions (fiber D={fiber_diameter_um:.1f}μm, λ={wavelength_nm}nm):")
                        logs.append(f"  Rayleigh distance: {em_regions['rayleigh_um']:.1f} μm")
                        logs.append(f"  Near-field: r < {em_regions['fresnel_inner_um']:.1f} μm")
                        logs.append(f"  Fresnel: {em_regions['fresnel_inner_um']:.1f} - {em_regions['fraunhofer_min_um']:.0f} μm")
                        logs.append(f"  Fraunhofer: r ≥ {em_regions['fraunhofer_min_um']:.0f} μm")
                        logs.append(f"Bundle extent: {bundle_diameter_um:.1f} μm diameter (external coherence)")
                        
                        # Calculate internal coherence (within-fiber microstructure)
                        internal_coherence = optics.calculate_internal_coherence(
                            fiber_radius_um=physical_fiber_radius_um,
                            wavelength_nm=wavelength_nm,
                            material=fiber_material,
                            shape_name=shape_name
                        )
                        logs.append(f"Internal coherence (within-fiber):")
                        logs.append(f"  Mesh: {internal_coherence['mesh_coherence_um']:.4f} μm (λ/10)")
                        logs.append(f"  Min feature: {internal_coherence['min_feature_um']:.4f} μm")
                        if internal_coherence['thin_film_nm'] > 0:
                            logs.append(f"  Thin film: {internal_coherence['thin_film_nm']:.0f} nm")
                        
                        # Add all EM region circles that fit in the plot
                        plot_limit = coherence_r * 50  # Show regions up to 50x coherence radius
                        if em_regions['rayleigh_um'] < plot_limit:
                            extra_circles.append((em_regions['rayleigh_um'], 'Rayleigh', 'purple'))
                        if em_regions['fresnel_inner_um'] < plot_limit:
                            extra_circles.append((em_regions['fresnel_inner_um'], 'Near-field', 'red'))
                        if em_regions['fraunhofer_min_um'] < plot_limit:
                            extra_circles.append((em_regions['fraunhofer_min_um'], 'Fraunhofer', 'green'))
                    except Exception as e:
                        logs.append(f"Note: EM regions calculation error: {e}")
                
                # Add internal coherence and bundle extent to em_regions for JSON
                em_regions['coherence_zone_um'] = float(coherence_r)
                em_regions['bundle_diameter_um'] = float(bundle_diameter_um)
                em_regions['internal_coherence'] = internal_coherence
                
                # ========================================================================
                # PREVIEW ONLY - No files saved. Log summary information.
                # ========================================================================
                fibers = [geometry.CompactFiber(f['x'], f['y'], f['scale'], f['rotation'], f['wavelets']) 
                          for f in bundle_fibers]
                
                # ========================================================================
                # COMPUTE YARN STATISTICS for UI display
                # ========================================================================
                yarn_stats = self._analyze_yarn_statistics(bundle_fibers, coherence_r)
                if yarn_stats:
                    logs.append(f"")
                    logs.append(f"=== Yarn Statistics ===")
                    logs.append(f"  Scale: mean={yarn_stats['scale']['mean']:.3f}, std={yarn_stats['scale']['std']:.3f}")
                    logs.append(f"  Scale range: [{yarn_stats['scale']['min']:.3f}, {yarn_stats['scale']['max']:.3f}]")
                    logs.append(f"  Rotation: std={np.rad2deg(yarn_stats['rotation']['circular_std']):.1f}°")
                    logs.append(f"  NN spacing: mean={yarn_stats['spacing']['nn_mean']:.2f}μm, std={yarn_stats['spacing']['nn_std']:.2f}μm")
                    logs.append(f"  Packing density: {yarn_stats['spacing']['packing_density']:.3f}")
                    logs.append(f"  Regional - Core: {yarn_stats['regional']['core']['n_fibers']} fibers, Edge: {yarn_stats['regional']['edge']['n_fibers']} fibers")
                    logs.append(f"  Plies: {yarn_stats['ply']['n_plies']}")
                
                logs.append(f"")
                logs.append(f"=== Preview Summary (no files saved) ===")
                logs.append(f"  Total fibers in bundle: {len(fibers)}")
                logs.append(f"  Physical fiber radius: {physical_fiber_radius_um:.2f} μm")
                logs.append(f"  Coherence radius: {coherence_r:.2f} μm")
                logs.append(f"  Bundle diameter: {bundle_diameter_um:.1f} μm")
                
                # Log ply distribution
                ply_counts = {}
                for p in bundle_ply_indices:
                    ply_counts[p] = ply_counts.get(p, 0) + 1
                logs.append(f"  Ply distribution: " + 
                           ", ".join([f"{'flyaway' if p == -1 else f'ply{p}'}={c}" 
                                     for p, c in sorted(ply_counts.items())]))
                
                logs.append(f"")
                logs.append(f"Use 'Export for Simulation' to save files.")
                
                logs.append("Wavelet generation complete!")
                return {'logs': logs, 'success': True,
                        'final_radius': coherence_r, 'detected_fiber_radius': physical_fiber_radius_um,
                        'yarn_stats': yarn_stats}
                
            except Exception as e:
                import traceback
                logs.append(f"Error: {e}")
                print(f"on_generate error:")
                traceback.print_exc()
                return {'logs': logs, 'success': False,
                        'final_radius': None, 'detected_fiber_radius': None, 'yarn_stats': None}
        
        def done(f: Future):
            """Callback when background task completes - only does GUI updates."""
            try:
                result = f.result()
                # Log all messages from the background thread
                for msg in result.get('logs', []):
                    self.log(msg)
                
                # Update Tkinter variables on main thread
                if result.get('final_radius') is not None and not coherence_radius_str:
                    self.coherence_radius.set(f"{result['final_radius']:.2f}")
                if result.get('detected_fiber_radius') is not None:
                    self.detected_fiber_radius.set(f"{result['detected_fiber_radius']:.2f}")
                
                # Update yarn statistics display
                yarn_stats = result.get('yarn_stats')
                if yarn_stats:
                    self._update_yarn_statistics_display(yarn_stats)
                    
            except Exception as e:
                self.log(f"Generation error: {e}")
                import traceback
                traceback.print_exc()
        
        self.app.executor.submit(task).add_done_callback(lambda f: self.app.after(0, done, f))
    
    def _export_location_threadsafe(self, z_loc, fibers_data, final_radius, out_dir, codec, shape_name, n_coeffs, logs):
        """Thread-safe export of a single location's data to JSON and PNG.
        
        Uses 'Agg' backend for matplotlib to avoid conflicts with Tkinter.
        All parameters are passed explicitly to avoid accessing Tkinter variables from threads.
        """
        fibers = []
        
        for f in fibers_data:
            dist_center = np.sqrt(f['x']**2 + f['y']**2)
            
            # Filter: fiber edge (center + radius) must be inside coherence radius
            if final_radius is not None:
                if dist_center + f['r'] > final_radius:
                    continue
            
            fibers.append(geometry.CompactFiber(f['x'], f['y'], f['scale'], f['rotation'], f['wavelets']))

        # Create distribution
        dist_obj = geometry.Distribution(
            shape=shape_name,
            radius=final_radius,
            fibers=fibers,
            n_coeffs=n_coeffs
        )
        
        # Save JSON
        json_path = out_dir / f"cross_section_z{z_loc:.2f}.json"
        dist_obj.save(str(json_path))
        logs.append(f"Saved JSON: {json_path.name}")
        
        # Render Image
        try:
            import matplotlib.pyplot as plt
            
            renderer = geometry.FastRenderer(codec)
            img_path = out_dir / f"cross_section_z{z_loc:.2f}.png"
            fig = renderer.plot(dist_obj, save_path=str(img_path))
            plt.close(fig)
            logs.append(f"Saved Image: {img_path.name}")
        except Exception as e:
            import traceback
            logs.append(f"Error rendering image: {e}")
            print(traceback.format_exc())

    def load_curves(self, path):
        curves = []
        current_curve = []
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    if current_curve:
                        curves.append(np.array(current_curve))
                        current_curve = []
                    continue
                parts = line.split()
                if len(parts) >= 4:
                    current_curve.append([float(p) for p in parts[:4]])
        if current_curve:
            curves.append(np.array(current_curve))
        return curves
    
    def load_curves_with_ply_meta(self, path):
        """Load curves and ply assignments from metadata file if available.
        
        Returns:
            curves: List of curve arrays
            ply_assignments: Array of ply indices, or None if not available
        """
        curves = self.load_curves(path)
        
        # Try to load metadata
        meta_path = Path(str(path) + ".meta.json")
        if meta_path.exists():
            try:
                with open(meta_path, 'r') as f:
                    meta = json.load(f)
                ply_assignments = np.array(meta.get('ply_assignments', []), dtype=int)
                if len(ply_assignments) == len(curves):
                    return curves, ply_assignments
            except Exception as e:
                print(f"Warning: Could not load ply metadata: {e}")
        
        return curves, None
    
    def get_ply_assignments(self, n_curves: int, n_plies: int, fibers_per_ply: int) -> np.ndarray:
        """Get ply assignment for each curve based on yarn generation structure.
        
        In make_yarn, curves are generated as:
        For each ply j in [0, n_plies):
            - Add flyaway loops (variable count)
            - Add flyaway hairs (variable count) 
            - Add core fibers (exactly fibers_per_ply)
        
        So the LAST (n_plies * fibers_per_ply) curves are the core fibers,
        organized as [ply_0_cores, ply_1_cores, ..., ply_(n_plies-1)_cores].
        Flyaway fibers (loops/hairs) come before and are harder to assign precisely.
        
        Returns:
            Array of shape (n_curves,) with ply index for each curve.
            Core fibers get exact ply assignment, flyaways get -1.
        """
        assignments = np.full(n_curves, -1, dtype=int)  # -1 = flyaway/unassigned
        
        total_core = n_plies * fibers_per_ply
        if total_core > n_curves:
            # Not enough curves, fall back to equal division
            for i in range(n_curves):
                assignments[i] = i % n_plies
            return assignments
        
        # Core fibers are at the end
        core_start = n_curves - total_core
        for j in range(n_plies):
            start_idx = core_start + j * fibers_per_ply
            end_idx = start_idx + fibers_per_ply
            assignments[start_idx:end_idx] = j
        
        return assignments

    def get_fibers_at_location(self, curves, z_loc, wavelets, codec):
        """Extract fiber positions at a given z location from procedural curves.
        
        The curve data already contains exact (x, y, r) - no calculation needed.
        """
        raw_fibers = []
        
        profile = codec.decode(wavelets, 64)
        mean_r_profile = np.mean(profile)  # Use mean for proper normalization
        
        for curve in curves:
            z_vals = curve[:, 0]
            
            if z_loc < z_vals.min() or z_loc > z_vals.max():
                continue
                
            idx = np.searchsorted(z_vals, z_loc)
            if idx == 0:
                pt = curve[0]
            elif idx == len(z_vals):
                pt = curve[-1]
            else:
                z0 = z_vals[idx-1]
                z1 = z_vals[idx]
                if z1 == z0:
                    pt = curve[idx]
                else:
                    t = (z_loc - z0) / (z1 - z0)
                    pt = (1-t) * curve[idx-1] + t * curve[idx]
            
            x, y, r = pt[1], pt[2], pt[3]
            
            # Convert to micrometers
            x_um = x * 10000
            y_um = y * 10000
            r_um = r * 10000
            
            # Scale for rendering: normalize by mean profile
            scale_um = r_um / mean_r_profile if mean_r_profile > 0 else r_um
            
            raw_fibers.append({'x': x_um, 'y': y_um, 'r': r_um, 'scale': scale_um, 'wavelets': wavelets})
            
        if not raw_fibers:
            return [], 0.0

        # Update detected fiber radius (just for UI feedback, might flicker if multiple locs)
        avg_r = np.mean([f['r'] for f in raw_fibers])
        self.detected_fiber_radius.set(f"{avg_r:.2f}")

        # Relax positions if enabled
        if self.relax.get():
            relaxed_coords = self.relax_positions(
                [(f['x'], f['y'], f['r']) for f in raw_fibers],
                iterations=self.relax_iters.get(),
                gap=self.relax_gap.get(),
                compression=self.compression.get()
            )
        else:
            relaxed_coords = np.array([[f['x'], f['y']] for f in raw_fibers])

        # Apply Placement Shift
        placement_mode = self.placement.get()
        shift_x, shift_y = 0.0, 0.0
        
        if placement_mode != "Center":
            cx = np.mean(relaxed_coords[:, 0])
            cy = np.mean(relaxed_coords[:, 1])
            
            if placement_mode == "Centroid":
                shift_x, shift_y = -cx, -cy
            elif placement_mode == "Perimeter":
                dists = np.sqrt((relaxed_coords[:, 0] - cx)**2 + (relaxed_coords[:, 1] - cy)**2)
                radii = np.array([f['r'] for f in raw_fibers])
                yarn_radius = np.max(dists + radii)
                
                angle_rad = np.radians(self.placement_angle.get())
                target_x = cx + yarn_radius * np.cos(angle_rad)
                target_y = cy + yarn_radius * np.sin(angle_rad)
                
                shift_x, shift_y = -target_x, -target_y
        
        relaxed_coords[:, 0] += shift_x
        relaxed_coords[:, 1] += shift_y

        # Calculate max dist for this location (before filtering)
        max_dist = 0.0
        fibers_data = []
        for i, f in enumerate(raw_fibers):
            new_x, new_y = relaxed_coords[i]
            dist_center = np.sqrt(new_x**2 + new_y**2)
            dist = dist_center + f['r']
            if dist > max_dist:
                max_dist = dist
            
            # Store data needed for CompactFiber
            fibers_data.append({
                'x': new_x, 
                'y': new_y, 
                'scale': f['scale'], 
                'wavelets': f['wavelets'],
                'r': f['r'], # physical radius for filtering
                'rotation': np.random.uniform(0, 2*np.pi) # Generate rotation here
            })
            
        return fibers_data, max_dist

    def export_location(self, z_loc, fibers_data, final_radius, out_dir, codec):
        """Export a single location's data to JSON and PNG.
        
        Uses 'Agg' backend for matplotlib to avoid conflicts with Tkinter.
        """
        # Capture Tkinter variable values at the start (main thread safe)
        shape_name = self.shape_name.get()
        n_coeffs = self.n_coeffs.get()
        
        fibers = []
        
        for f in fibers_data:
            dist_center = np.sqrt(f['x']**2 + f['y']**2)
            
            # Filter: fiber edge (center + radius) must be inside coherence radius
            if final_radius is not None:
                if dist_center + f['r'] > final_radius:
                    continue
            
            fibers.append(geometry.CompactFiber(f['x'], f['y'], f['scale'], f['rotation'], f['wavelets']))

        # Create distribution
        dist_obj = geometry.Distribution(
            shape=shape_name,
            radius=final_radius,
            fibers=fibers,
            n_coeffs=n_coeffs
        )
        
        # Save JSON
        json_path = out_dir / f"cross_section_z{z_loc:.2f}.json"
        dist_obj.save(str(json_path))
        self.log(f"Saved JSON: {json_path.name}")
        
        # Render Image
        try:
            import matplotlib.pyplot as plt
            
            renderer = geometry.FastRenderer(codec)
            img_path = out_dir / f"cross_section_z{z_loc:.2f}.png"
            fig = renderer.plot(dist_obj, save_path=str(img_path))
            plt.close(fig)
            self.log(f"Saved Image: {img_path.name}")
        except Exception as e:
            import traceback
            self.log(f"Error rendering image: {e}")
            print(traceback.format_exc()) # Print to console for debugging

    def on_export_goniometer(self):
        """Export distributions for simulation (BEM/FDTD compatible)."""
        if not self.app._last_yarn_curves or not Path(self.app._last_yarn_curves).exists():
            messagebox.showerror("Error", "No yarn curves generated yet. Please go to Yarn tab and generate first.")
            return
        
        # Validate export settings
        dir_name = self.export_dir_name.get().strip()
        if not dir_name:
            messagebox.showerror("Error", "Please specify a directory name for export.")
            return
        
        base_path = Path(self.export_base_path.get())
        if not base_path.exists():
            if messagebox.askyesno("Create Directory", f"Base path does not exist:\n{base_path}\n\nCreate it?"):
                try:
                    base_path.mkdir(parents=True, exist_ok=True)
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to create directory: {e}")
                    return
            else:
                return
        
        out_dir = base_path / dir_name
        
        # Clear directory if it exists
        if out_dir.exists():
            try:
                self.log(f"Clearing existing export directory: {out_dir}")
                for item in out_dir.iterdir():
                    if item.is_dir():
                        shutil.rmtree(item)
                    else:
                        item.unlink()
            except Exception as e:
                messagebox.showerror("Error", f"Failed to clear export directory: {e}")
                return

        out_dir.mkdir(parents=True, exist_ok=True)
        self.log(f"Export directory: {out_dir}")
        
        # Get yarn length from Generation tab (user-specified)
        yarn_length = self.app.gen_tab.length_cm.get()
        
        # Get z location
        user_z = self.location_cm.get()
        
        # Validate location is within [0, yarn_length]
        if user_z < 0 or user_z > yarn_length:
            messagebox.showerror("Error", f"Z location {user_z} cm is outside yarn range [0, {yarn_length}]")
            return
        
        curve_z = user_z - yarn_length / 2
        self.log(f"Using Z location: {user_z} cm (curve z={curve_z:.2f})")
        
        # Capture all settings before starting background task
        yarn_params = self.app.yarn_tab.to_params()
        curves_path = self.app._last_yarn_curves
        shape_name = self.shape_name.get()
        shape_params_str = self._collect_shape_params_string()
        n_coeffs = self.n_coeffs.get()
        coherence_radius_str = self.coherence_radius.get().strip()
        wavelength_nm = self.wavelength_nm.get()
        fiber_material = self.fiber_material.get()
        export_single = self.export_single.get()
        export_multi = self.export_multi.get()
        export_ply = self.export_ply.get()
        export_yarn = self.export_yarn.get()
        relax = self.relax.get()
        relax_iters = self.relax_iters.get()
        relax_gap = self.relax_gap.get()
        compression = self.compression.get()
        placement = self.placement.get()
        placement_angle = self.placement_angle.get()
        custom_ply_colors = self.get_ply_color_dict()  # None if disabled, dict if enabled
        
        # Multi-bundle export settings - use new list-based format
        bundle_list = self._get_bundle_settings()
        multi_bundle_settings = {
            'bundles': bundle_list,  # List of individual bundle configs
            'count': len(bundle_list),
            # Legacy fields for backward compat (use first bundle's settings)
            'mode': bundle_list[0]['mode'] if bundle_list else 'sampled',
            'fiber_count_min': self.stat_fiber_count_min.get(),
            'fiber_count_max': self.stat_fiber_count_max.get(),
            'packing_density_min': self.stat_packing_density_min.get(),
            'packing_density_max': self.stat_packing_density_max.get(),
            'include_rotation_var': self.stat_include_rotation_var.get(),
            'rotation_std_deg': self.stat_rotation_std_deg.get(),
        }
        
        # Capture comprehensive material properties from WaveletTab
        # This must be done in main thread before background task
        material_props_dict = None
        try:
            # Tabs are direct attributes on app, not in a dict
            # self is WaveletTab, so we can use it directly
            if hasattr(self, 'get_material_properties'):
                mat_props = self.get_material_properties()
                if mat_props:
                    material_props_dict = mat_props.to_dict()
        except Exception as e:
            self.log(f"Note: Could not capture material properties: {e}")
        
        # Capture scan configuration for simulation configs (BEM & VG)
        scan_config = self._collect_scan_config()
        fiber_length_um = self.fiber_length_um.get()
        
        self.log("Starting export in background thread...")
        
        def task():
            """Background task for export processing."""
            logs = []
            
            try:
                # Load curves with ply metadata
                curves, ply_assignments_curves = self.load_curves_with_ply_meta(curves_path)
                
                n_plies = yarn_params.nply
                fibers_per_ply = yarn_params.m
                
                # If no ply metadata, compute from yarn params
                if ply_assignments_curves is None:
                    ply_assignments_curves = self.get_ply_assignments(len(curves), n_plies, fibers_per_ply)
                    logs.append("Note: Computed ply assignments from yarn params (no metadata file)")
                else:
                    # Log curve-level ply distribution from metadata
                    curve_ply_counts = {}
                    for p in ply_assignments_curves:
                        curve_ply_counts[p] = curve_ply_counts.get(p, 0) + 1
                    logs.append(f"Loaded ply assignments from metadata: " +
                               ", ".join([f"{'flyaway' if p == -1 else f'ply{p}'}={c}" 
                                         for p, c in sorted(curve_ply_counts.items())]))
                
                # Parse shape params
                s_params = []
                if shape_params_str:
                    try:
                        s_params = [float(x.strip()) for x in shape_params_str.split(',') if x.strip()]
                    except ValueError:
                        pass

                # Pre-encode shape
                codec = geometry.FastCodec(n_coeffs)
                wavelets = codec.encode(shape_name, params=s_params)
                
                # Get all fiber data at the location (use curve_z for actual lookup)
                # Pass ply assignments to track which ply each fiber belongs to
                fibers_data, yarn_radius = self._get_fibers_at_location_threaded(
                    curves, curve_z, wavelets, codec,
                    relax, relax_iters, relax_gap, compression, placement, placement_angle,
                    shape_name, ply_assignments_curves  # Pass ply assignments
                )
                
                if not fibers_data:
                    return {'logs': [f"Error: No fibers found at z={user_z} cm"], 'success': False, 'out_dir': out_dir}
                
                # Log ply distribution in loaded fibers
                ply_counts_loaded = {}
                for f in fibers_data:
                    p = f.get('ply_idx', -1)
                    ply_counts_loaded[p] = ply_counts_loaded.get(p, 0) + 1
                logs.append(f"Ply distribution: " + 
                           ", ".join([f"{'flyaway' if p == -1 else f'ply{p}'}={c}" 
                                     for p, c in sorted(ply_counts_loaded.items())]))
                
                # Log ply centroids to verify spatial distribution
                for ply_num in range(n_plies):
                    ply_f = [f for f in fibers_data if f.get('ply_idx', -1) == ply_num]
                    if ply_f:
                        cx_ply = np.mean([f['x'] for f in ply_f])
                        cy_ply = np.mean([f['y'] for f in ply_f])
                        logs.append(f"  Ply {ply_num} centroid: ({cx_ply:.1f}, {cy_ply:.1f}) μm, {len(ply_f)} fibers")
                
                # Get fiber radius from curves (this may be auto-computed "representative" radius)
                # The auto-computed radius is for visualization density, NOT physical fiber size!
                curves_fiber_radius_um = np.mean([f['r'] for f in fibers_data])
                
                # For coherence calculations, we MUST use the PHYSICAL fiber radius, not the
                # auto-computed "representative" radius. The physical radius determines wave 
                # scattering behavior.
                # Priority: 1) User-specified in UI, 2) Default for yarn type, 3) Curves radius
                user_fiber_radius_um = yarn_params.r_fiber_cm * 10000 if yarn_params.r_fiber_cm > 0 else None
                
                # Get physical fiber radius from yarn type defaults if not user-specified
                yarn_type = yarn_params.yarn
                default_physical_radius = FIBER_RADIUS_UM_DEFAULT.get(yarn_type, 5.0)
                
                if user_fiber_radius_um and user_fiber_radius_um > 0:
                    physical_fiber_radius_um = user_fiber_radius_um
                    logs.append(f"Using user-specified physical fiber radius: {physical_fiber_radius_um:.2f} μm")
                else:
                    physical_fiber_radius_um = default_physical_radius
                    logs.append(f"Using default physical fiber radius for {yarn_type}: {physical_fiber_radius_um:.2f} μm")
                
                logs.append(f"Curves (rendered) fiber radius: {curves_fiber_radius_um:.2f} μm")
                
                # For COHERENCE calculations, use physical fiber radius
                # For RENDERING/POSITIONING, use curves fiber radius
                fiber_radius_um = physical_fiber_radius_um  # Used for coherence calculations
                
                # Determine coherence radius for multi-fiber export
                try:
                    if coherence_radius_str:
                        coherence_r = float(coherence_radius_str)
                    else:
                        coherence_r = optics.calculate_multi_fiber_radius(
                            fiber_radius_um=physical_fiber_radius_um,
                            shape_name=shape_name,
                            wavelength_nm=wavelength_nm,
                            material=fiber_material,
                            n_fibers_target=None
                        )
                        logs.append(f"Calculated coherence radius: {coherence_r:.2f} μm (based on physical fiber r={physical_fiber_radius_um:.2f} μm)")
                except ValueError:
                    coherence_r = physical_fiber_radius_um * 6
                
                # ========================================================
                # SINGLE SOURCE OF TRUTH: Compute all domain radii here
                # ========================================================
                # These use the same fiber_radius_um and wavelength_nm for consistency
                
                # Single fiber: Fraunhofer far-field domain
                single_domain_radius = optics.calculate_single_fiber_radius(
                    fiber_radius_um=fiber_radius_um,
                    wavelength_nm=wavelength_nm,
                    margin_factor=2.0
                )
                
                # Multi-fiber: coherence radius (wave optics boundary)
                multi_domain_radius = coherence_r
                
                # Ply: bounding radius of ply 0 fibers + margin (use ply_idx from fibers_data)
                ply_fibers_for_domain = [f for f in fibers_data if f.get('ply_idx', -1) == 0]
                if ply_fibers_for_domain:
                    ply_positions = [(f['x'], f['y']) for f in ply_fibers_for_domain]
                    ply_radii = [f['r'] for f in ply_fibers_for_domain]
                    ply_domain_radius = optics.calculate_ply_radius(
                        fiber_positions=ply_positions,
                        fiber_radii=ply_radii,
                        wavelength_nm=wavelength_nm,
                        margin_factor=1.15
                    )
                else:
                    ply_domain_radius = yarn_radius * 1.1
                
                # Yarn: bounding radius of all fibers + margin
                all_positions = [(f['x'], f['y']) for f in fibers_data]
                all_radii = [f['r'] for f in fibers_data]
                yarn_domain_radius = optics.calculate_yarn_radius(
                    fiber_positions=all_positions,
                    fiber_radii=all_radii,
                    wavelength_nm=wavelength_nm,
                    margin_factor=1.1
                )
                
                # Get metadata - shared across all exports
                # Include comprehensive fiber material properties
                metadata_base = {
                    "type": "procedural_yarn",
                    "source": "tk_yarn_weave_export_wavelets",
                    "version": "2.0",  # New comprehensive format
                    "yarn_type": yarn_params.yarn,
                    "physical_fiber_radius_um": float(physical_fiber_radius_um),
                    "curves_fiber_radius_um": float(curves_fiber_radius_um),
                    "shape": shape_name,
                    "shape_params": s_params if s_params else None,
                    "n_coeffs": n_coeffs,
                    "z_location_cm": user_z,  # Use user's coordinate (0 = start of yarn)
                    "n_plies": n_plies,
                    "fibers_per_ply": fibers_per_ply,
                    "wavelength_nm": wavelength_nm,
                    "material": fiber_material,
                }
                
                # Add comprehensive material properties from UI
                # These are captured in the main thread, passed via closure
                try:
                    mat_props = material_props_dict  # Captured from main thread
                    if mat_props:
                        metadata_base["material_properties"] = mat_props
                except Exception as e:
                    logs.append(f"Note: Could not include material properties: {e}")
                
                logs.append(f"Loaded {len(fibers_data)} fibers")
                logs.append(f"Yarn structure: {n_plies} plies × {fibers_per_ply} fibers/ply")
                logs.append(f"Physical fiber radius: {physical_fiber_radius_um:.2f} μm, curves (rendered) radius: {curves_fiber_radius_um:.2f} μm")
                logs.append(f"Domain radii - Single: {single_domain_radius:.1f}μm, Multi: {multi_domain_radius:.1f}μm, Ply: {ply_domain_radius:.1f}μm, Yarn: {yarn_domain_radius:.1f}μm")
                
                # Run all exports with PRE-COMPUTED domain radii for consistency
                if export_single:
                    export_logs = self._export_single_fiber_threadsafe(
                        out_dir, fibers_data, fiber_radius_um, single_domain_radius,
                        wavelets, metadata_base, codec, shape_name, n_coeffs,
                        custom_ply_colors
                    )
                    logs.extend(export_logs)
                
                if export_multi:
                    export_logs = self._export_multi_fiber_bundles_threadsafe(
                        out_dir, fibers_data, fiber_radius_um, multi_domain_radius,
                        wavelets, metadata_base, codec, shape_name, n_coeffs,
                        custom_ply_colors, multi_bundle_settings
                    )
                    logs.extend(export_logs)
                
                if export_ply:
                    export_logs = self._export_ply_threadsafe(
                        out_dir, fibers_data, fiber_radius_um, ply_domain_radius,
                        n_plies, fibers_per_ply, wavelets, metadata_base, codec,
                        shape_name, n_coeffs, custom_ply_colors
                    )
                    logs.extend(export_logs)
                
                if export_yarn:
                    export_logs = self._export_yarn_threadsafe(
                        out_dir, fibers_data, fiber_radius_um, yarn_domain_radius,
                        wavelets, metadata_base, codec, shape_name, n_coeffs,
                        custom_ply_colors
                    )
                    logs.extend(export_logs)
                
                # Write fiber curves (thread-safe, no GUI access)

                # Write fiber curve files for each distribution
                # Note: Multi-fiber curves are now exported per-bundle inside _export_multi_fiber_bundles_threadsafe
                if export_single:
                    # Single fiber curves go in single/ subdirectory
                    single_dir = out_dir / "single"
                    single_dir.mkdir(exist_ok=True)
                    self._write_fiber_curves(single_dir, fibers_data, suffix="")
                    logs.append(f"Saved: single/fiber_curves.txt ({len(fibers_data)} fibers)")
                # Multi curves are exported per-bundle inside the bundle export function
                if export_ply:
                    # Ply fiber curves go in ply/ subdirectory
                    ply_base_dir = out_dir / "ply"
                    ply_base_dir.mkdir(exist_ok=True)
                    self._write_fiber_curves(ply_base_dir, fibers_data, suffix="")
                    logs.append(f"Saved: ply/fiber_curves.txt ({len(fibers_data)} fibers)")
                if export_yarn:
                    # Yarn fiber curves go in yarn/ subdirectory
                    yarn_dir = out_dir / "yarn"
                    yarn_dir.mkdir(exist_ok=True)
                    self._write_fiber_curves(yarn_dir, fibers_data, suffix="")
                    logs.append(f"Saved: yarn/fiber_curves.txt ({len(fibers_data)} fibers)")
                
                # Generate simulation configuration files (BEM & Virtual Goniometer)
                config_logs = self._generate_simulation_configs(
                    out_dir=out_dir,
                    dir_name=out_dir.name if hasattr(out_dir, 'name') else str(out_dir),
                    metadata_base=metadata_base,
                    scan_config=scan_config,
                    material_props_dict=material_props_dict,
                    fiber_radius_um=fiber_radius_um,
                    domain_radius=multi_domain_radius,  # Use coherence radius as reference
                    shape_name=shape_name,
                    n_coeffs=n_coeffs,
                    fiber_length_um=fiber_length_um
                )
                logs.extend(config_logs)
                
                logs.append(f"Export complete! Files saved to: {out_dir}")
                
                return {'logs': logs, 'success': True, 'out_dir': out_dir}
                
            except Exception as e:
                import traceback
                logs.append(f"Error in export task: {e}")
                print(f"on_export_simulation error:")
                traceback.print_exc()
                # Also log to file
                log_file = _SCRIPT_DIR / "crash_log.txt"
                with open(log_file, 'a') as lf:
                    lf.write(f"\n{'='*50}\n")
                    lf.write(f"Export for simulation error at {datetime.now()}: {e}\n")
                    traceback.print_exc(file=lf)
                return {'logs': logs, 'success': False, 'out_dir': out_dir}
        
        def done(f: Future):
            """Callback when background task completes - only does GUI updates."""
            try:
                result = f.result()
                # Log all messages from the background thread
                for msg in result.get('logs', []):
                    self.log(msg)
                
                # Open directory on success
                if result.get('success'):
                    try:
                        os.startfile(result['out_dir'])
                    except:
                        pass
                    
            except Exception as e:
                self.log(f"Export error: {e}")
                import traceback
                traceback.print_exc()
        
        self.app.executor.submit(task).add_done_callback(lambda f: self.app.after(0, done, f))
    
    def _get_fibers_at_location_threaded(self, curves, z_loc, wavelets, codec,
                                          relax, relax_iters, relax_gap, compression,
                                          placement, placement_angle, shape_name,
                                          ply_assignments_curves=None):
        """Thread-safe version of get_fibers_at_location.
        
        Extracts fiber positions directly from procedurally generated curves.
        The curve data already contains exact (x, y, r) at each z location.
        
        Args:
            curves: List of curve arrays
            z_loc: Z location to extract
            wavelets: Encoded shape wavelets
            codec: FastCodec instance
            relax: Whether to relax overlapping fibers
            relax_iters: Relaxation iterations
            relax_gap: Gap for relaxation
            compression: Compression factor
            placement: Placement mode ("Center", "Centroid", "Perimeter")
            placement_angle: Angle for perimeter placement
            shape_name: Name of fiber shape
            ply_assignments_curves: Optional ply assignment per curve from metadata
            
        Returns:
            fibers_data: List of fiber dicts with position, scale, wavelets, ply_idx
            max_dist: Maximum distance from center to fiber edge (yarn radius)
        """
        # Decode wavelet to get normalization factor
        # The wavelet shape is normalized so that max(decode(wavelets)) gives shape variation
        # We need to compute scale such that when rendering: actual_radius = decode(wavelets) * scale
        # If decode gives shape centered around 1.0, then scale = fiber_radius gives correct size
        profile = codec.decode(wavelets, 64)
        # Normalize so mean radius is correct (shapes oscillate around 1.0)
        mean_r_profile = np.mean(profile)
        
        raw_fibers = []
        fiber_curve_indices = []  # Track which curve each fiber came from
        
        for curve_idx, curve in enumerate(curves):
            z_vals = curve[:, 0]
            
            # Skip curves where z_loc is outside valid range
            if z_loc < z_vals.min() or z_loc > z_vals.max():
                continue
            
            idx = np.searchsorted(z_vals, z_loc)
            if idx == 0:
                pt = curve[0]
            elif idx == len(z_vals):
                pt = curve[-1]
            else:
                z0 = z_vals[idx-1]
                z1 = z_vals[idx]
                if z1 == z0:
                    pt = curve[idx]
                else:
                    t = (z_loc - z0) / (z1 - z0)
                    pt = (1-t) * curve[idx-1] + t * curve[idx]
            
            # pt = [z, x, y, r] where x, y are position, r is fiber radius (all in cm)
            x, y, r = pt[1], pt[2], pt[3]
            
            # Convert to micrometers and ensure native Python floats (not DrJit arrays)
            x_um = float(x * 10000)
            y_um = float(y * 10000)
            r_um = float(r * 10000)  # Actual fiber radius in μm
            
            # Scale for rendering: divide by mean profile to normalize shape
            # Then when rendering: rendered_r = profile * scale = profile * (r_um / mean_profile)
            # This gives mean rendered radius = mean(profile) * (r_um / mean_profile) = r_um
            scale_um = float(r_um / mean_r_profile if mean_r_profile > 0 else r_um)
            
            raw_fibers.append({'x': x_um, 'y': y_um, 'r': r_um, 'scale': scale_um, 'wavelets': wavelets})
            fiber_curve_indices.append(curve_idx)
            
        if not raw_fibers:
            return [], 0.0

        # Start with exact positions from yarn generation
        coords = np.array([[f['x'], f['y']] for f in raw_fibers])

        # Optionally relax positions if enabled (OFF by default)
        if relax:
            # Ensure all values are native Python floats (not DrJit arrays)
            fibers_for_relax = [
                (float(f['x']), float(f['y']), float(f['r'])) 
                for f in raw_fibers
            ]
            coords = self.relax_positions(
                fibers_for_relax,
                iterations=relax_iters,
                gap=relax_gap,
                compression=compression
            )

        # Center fibers to yarn centroid for consistent reference frame
        cx = np.mean(coords[:, 0])
        cy = np.mean(coords[:, 1])
        coords[:, 0] -= cx
        coords[:, 1] -= cy
        
        # Apply Placement Shift if requested (only affects origin location, not fiber spacing)
        if placement == "Perimeter":
            dists = np.sqrt(coords[:, 0]**2 + coords[:, 1]**2)
            radii = np.array([f['r'] for f in raw_fibers])
            yarn_radius = np.max(dists + radii)
            
            angle_rad = np.radians(placement_angle)
            target_x = yarn_radius * np.cos(angle_rad)
            target_y = yarn_radius * np.sin(angle_rad)
            
            coords[:, 0] -= target_x
            coords[:, 1] -= target_y
        # Note: "Center" and "Centroid" both use centroid (already centered above)

        # Calculate max dist for this location (yarn bounding radius)
        max_dist = 0.0
        fibers_data = []
        for i, f in enumerate(raw_fibers):
            new_x, new_y = float(coords[i, 0]), float(coords[i, 1])
            dist_center = np.sqrt(new_x**2 + new_y**2)
            dist = dist_center + f['r']
            if dist > max_dist:
                max_dist = float(dist)
            
            # Get ply index from curve metadata if available
            curve_idx = fiber_curve_indices[i]
            if ply_assignments_curves is not None and curve_idx < len(ply_assignments_curves):
                ply_idx = int(ply_assignments_curves[curve_idx])
            else:
                ply_idx = -1  # Unknown/flyaway
            
            fibers_data.append({
                'x': new_x, 
                'y': new_y, 
                'scale': f['scale'], 
                'wavelets': f['wavelets'],
                'r': f['r'],
                'rotation': float(np.random.uniform(0, 2*np.pi)),
                'ply_idx': ply_idx
            })
            
        return fibers_data, max_dist

    def _export_single_fiber(self, out_dir, fibers_data, fiber_radius_um, wavelets, metadata_base, codec):
        """Export single fiber distribution (one fiber at origin).
        Uses Fraunhofer far-field radius for domain sizing.
        Creates a canonical single fiber centered on its geometric centroid (COM).
        """
        self.log("Exporting single fiber distribution...")
        
        # Use average scale from actual fibers for representative size
        avg_scale = np.mean([f['scale'] for f in fibers_data])
        
        # Compute centroid offset for this shape
        # The shape's COM may not be at (0,0) for asymmetric shapes
        cx, cy = codec.compute_centroid(wavelets, resolution=128)
        com_offset_x = cx * avg_scale
        com_offset_y = cy * avg_scale
        
        if abs(com_offset_x) > 1e-6 or abs(com_offset_y) > 1e-6:
            self.log(f"  Shape COM offset: ({com_offset_x:.4f}, {com_offset_y:.4f}) μm")
        
        # Create canonical single fiber with position adjusted so COM is at origin
        # The fiber position is the polar origin, so we offset it by -COM
        fiber = geometry.CompactFiber(
            x=-com_offset_x, y=-com_offset_y, 
            scale=avg_scale,
            rotation=0.0,  # Canonical orientation
            wavelets=wavelets  # Use the encoded shape wavelets
        )
        
        # Use optics module for Fraunhofer far-field radius
        radius = optics.calculate_single_fiber_radius(
            fiber_radius_um=fiber_radius_um,
            wavelength_nm=self.wavelength_nm.get(),
            margin_factor=2.0
        )
        self.log(f"  Fraunhofer domain radius: {radius:.2f} μm")
        
        metadata = {**metadata_base, "distribution_type": "single_fiber", 
                    "com_centered": True, "com_offset": [float(com_offset_x), float(com_offset_y)]}
        
        dist_data = {
            'shape': self.shape_name.get(),
            'radius': float(radius),
            'n_coeffs': self.n_coeffs.get(),
            'n_fibers': 1,
            'metadata': metadata,
            'fibers': [fiber.to_dict()]
        }
        
        json_path = out_dir / "distribution_single.json"
        with open(json_path, 'w') as f:
            json.dump(dist_data, f, indent=2)
        self.log(f"  Saved: {json_path.name}")
        
        # Render plot
        filename, error = self._render_distribution_plot(
            out_dir, "layout_single.png", [fiber], radius, codec,
            self.shape_name.get(), self.n_coeffs.get()
        )
        if error:
            self.log(f"  Warning: {error}")
        else:
            self.log(f"  Saved: {filename}")
    
    def _export_multi_fiber(self, out_dir, fibers_data, fiber_radius_um, coherence_r, wavelets, metadata_base, codec):
        """Export multi-fiber distribution (fibers within coherence radius).
        Uses wave-based coherence radius for bundle sizing - fibers within 
        this radius scatter coherently in wave optics simulations.
        """
        self.log("Exporting multi-fiber (coherence bundle) distribution...")
        self.log(f"  Coherence radius: {coherence_r:.2f} μm")
        
        # Filter fibers within coherence radius from center
        center_x = np.mean([f['x'] for f in fibers_data])
        center_y = np.mean([f['y'] for f in fibers_data])
        
        filtered = []
        for f in fibers_data:
            # Re-center first
            new_x = f['x'] - center_x
            new_y = f['y'] - center_y
            # Check if fiber CENTER is within coherence radius
            dist_center = np.sqrt(new_x**2 + new_y**2)
            if dist_center + f['r'] <= coherence_r:  # Fiber edge inside coherence
                filtered.append({
                    'x': new_x,
                    'y': new_y,
                    'scale': f['scale'],
                    'rotation': f['rotation'],
                    'wavelets': f['wavelets'],
                    'r': f['r']
                })
        
        if not filtered:
            # If no fibers fully inside coherence radius, pick the closest ones
            distances = [(np.sqrt((f['x'] - center_x)**2 + (f['y'] - center_y)**2), f) for f in fibers_data]
            distances.sort(key=lambda x: x[0])
            for dist, f in distances[:min(7, len(distances))]:  # Take up to 7 closest
                filtered.append({
                    'x': f['x'] - center_x,
                    'y': f['y'] - center_y,
                    'scale': f['scale'],
                    'rotation': f['rotation'],
                    'wavelets': f['wavelets'],
                    'r': f['r']
                })
        
        if not filtered:
            self.log("  Warning: No fibers found for multi-fiber export")
            return
        
        # Domain radius = coherence radius (for wave simulation boundary)
        radius = coherence_r
        
        fibers = [geometry.CompactFiber(f['x'], f['y'], f['scale'], f['rotation'], f['wavelets']) 
                  for f in filtered]
        
        self.log(f"  Fibers in coherence bundle: {len(fibers)}")
        
        metadata = {
            **metadata_base, 
            "distribution_type": "multi_fiber_coherence",
            "coherence_radius_um": float(coherence_r),
            "num_fibers": len(fibers)
        }
        
        dist_data = {
            'shape': self.shape_name.get(),
            'radius': float(radius),
            'n_coeffs': self.n_coeffs.get(),
            'n_fibers': len(fibers),
            'metadata': metadata,
            'fibers': [f.to_dict() for f in fibers]
        }
        
        json_path = out_dir / "distribution_multi.json"
        with open(json_path, 'w') as f:
            json.dump(dist_data, f, indent=2)
        self.log(f"  Saved: {json_path.name} ({len(fibers)} fibers)")
        
        # Render plot
        filename, error = self._render_distribution_plot(
            out_dir, "layout_multi.png", fibers, radius, codec,
            self.shape_name.get(), self.n_coeffs.get()
        )
        if error:
            self.log(f"  Warning: {error}")
        else:
            self.log(f"  Saved: {filename}")
    
    def _export_ply(self, out_dir, fibers_data, fiber_radius_um, n_plies, fibers_per_ply, wavelets, metadata_base, codec):
        """Export ply distribution (fibers from one ply).
        
        Uses known procedural generation structure to extract exact ply fibers.
        In make_yarn: last (n_plies * fibers_per_ply) curves are core fibers,
        organized as [ply_0, ply_1, ..., ply_(n_plies-1)].
        
        Note: fibers_data positions are already centered on yarn centroid, so 
        ply fibers retain their position within the yarn coordinate system.
        """
        self.log("Exporting ply distribution...")
        
        total_fibers = len(fibers_data)
        n_plies = max(1, n_plies)
        fibers_per_ply = max(1, fibers_per_ply)
        
        # Get ply assignments based on procedural generation structure
        ply_assignments = self.get_ply_assignments(total_fibers, n_plies, fibers_per_ply)
        
        # Count fibers per ply (core fibers only, -1 = flyaways)
        ply_counts = {j: np.sum(ply_assignments == j) for j in range(-1, n_plies)}
        self.log(f"  Fiber counts: flyaways={ply_counts.get(-1, 0)}, " + 
                 ", ".join([f"ply{j}={ply_counts.get(j, 0)}" for j in range(n_plies)]))
        
        # Extract fibers from ply 0 (core fibers only)
        target_ply = 0
        ply_indices = np.where(ply_assignments == target_ply)[0]
        ply_fibers = [fibers_data[i] for i in ply_indices]
        
        self.log(f"  Extracted {len(ply_fibers)} core fibers from ply {target_ply}")
        self.log(f"  Expected {fibers_per_ply} fibers/ply")
        
        if not ply_fibers:
            self.log("  Warning: No fibers found for ply export")
            return
        
        # DO NOT re-center ply fibers - they should stay in yarn coordinate system
        # This ensures ply distribution is consistent with yarn distribution
        
        # Use optics module for Fraunhofer far-field radius
        fiber_positions = [(f['x'], f['y']) for f in ply_fibers]
        fiber_radii = [f['r'] for f in ply_fibers]
        radius = optics.calculate_ply_radius(
            fiber_positions=fiber_positions,
            fiber_radii=fiber_radii,
            wavelength_nm=self.wavelength_nm.get(),
            margin_factor=1.15
        )
        self.log(f"  Fraunhofer ply radius: {radius:.2f} μm")
        
        fibers = [geometry.CompactFiber(f['x'], f['y'], f['scale'], f['rotation'], f['wavelets']) 
                  for f in ply_fibers]
        
        metadata = {
            **metadata_base, 
            "distribution_type": "single_ply",
            "ply_fibers": len(fibers)
        }
        
        dist_data = {
            'shape': self.shape_name.get(),
            'radius': float(radius),
            'n_coeffs': self.n_coeffs.get(),
            'n_fibers': len(fibers),
            'metadata': metadata,
            'fibers': [f.to_dict() for f in fibers]
        }
        
        json_path = out_dir / "distribution_ply.json"
        with open(json_path, 'w') as f:
            json.dump(dist_data, f, indent=2)
        self.log(f"  Saved: {json_path.name} ({len(fibers)} fibers)")
        
        # Render plot
        filename, error = self._render_distribution_plot(
            out_dir, "layout_ply.png", fibers, radius, codec,
            self.shape_name.get(), self.n_coeffs.get()
        )
        if error:
            self.log(f"  Warning: {error}")
        else:
            self.log(f"  Saved: {filename}")
    
    def _export_yarn(self, out_dir, fibers_data, yarn_radius, wavelets, metadata_base, codec):
        """Export full yarn distribution (all fibers).
        Uses Fraunhofer far-field radius for domain sizing.
        """
        self.log("Exporting yarn distribution...")
        
        if not fibers_data:
            self.log("  Warning: No fibers found for yarn export")
            return
        
        # Re-center all fibers around centroid
        cx = np.mean([f['x'] for f in fibers_data])
        cy = np.mean([f['y'] for f in fibers_data])
        
        centered_fibers = []
        for f in fibers_data:
            new_x = f['x'] - cx
            new_y = f['y'] - cy
            centered_fibers.append({
                'x': new_x,
                'y': new_y,
                'scale': f['scale'],
                'rotation': f['rotation'],
                'wavelets': f['wavelets'],
                'r': f['r']
            })
        
        # Use optics module for Fraunhofer far-field radius
        fiber_positions = [(f['x'], f['y']) for f in centered_fibers]
        fiber_radii = [f['r'] for f in centered_fibers]
        radius = optics.calculate_yarn_radius(
            fiber_positions=fiber_positions,
            fiber_radii=fiber_radii,
            wavelength_nm=self.wavelength_nm.get(),
            margin_factor=1.1
        )
        self.log(f"  Fraunhofer yarn radius: {radius:.2f} μm")
        
        fibers = [geometry.CompactFiber(f['x'], f['y'], f['scale'], f['rotation'], f['wavelets']) 
                  for f in centered_fibers]
        
        metadata = {
            **metadata_base, 
            "distribution_type": "full_yarn",
            "num_fibers": len(fibers)
        }
        
        dist_data = {
            'shape': self.shape_name.get(),
            'radius': float(radius),
            'n_coeffs': self.n_coeffs.get(),
            'n_fibers': len(fibers),
            'metadata': metadata,
            'fibers': [f.to_dict() for f in fibers]
        }
        
        json_path = out_dir / "distribution_yarn.json"
        with open(json_path, 'w') as f:
            json.dump(dist_data, f, indent=2)
        self.log(f"  Saved: {json_path.name} ({len(fibers)} fibers)")
        
        # Render plot
        filename, error = self._render_distribution_plot(
            out_dir, "layout_yarn.png", fibers, radius, codec,
            self.shape_name.get(), self.n_coeffs.get()
        )
        if error:
            self.log(f"  Warning: {error}")
        else:
            self.log(f"  Saved: {filename}")
    
    def _render_distribution_plot(self, out_dir, filename, fibers, radius, codec, shape_name, n_coeffs,
                                   ply_assignments=None, title_prefix=None, custom_ply_colors=None,
                                   circle_label='Coherence', extra_circles=None):
        """Render a distribution plot and save as PNG.
        
        Uses 'Agg' backend to avoid conflicts with Tkinter main loop.
        All parameters are passed explicitly to avoid accessing Tkinter variables from threads.
        
        Args:
            ply_assignments: Optional list of ply indices for each fiber (for coloring)
            title_prefix: Optional title prefix (e.g., "Yarn", "Ply 0", "Multi-Fiber Bundle")
            custom_ply_colors: Optional dict mapping ply_idx -> hex color string
            circle_label: Label for the domain circle ('Coherence' or 'Fraunhofer')
            extra_circles: Optional list of (radius, label, color) tuples for additional circles
        """
        try:
            import matplotlib.pyplot as plt
            
            # Create Distribution object for rendering
            dist_obj = geometry.Distribution(
                shape=shape_name,
                radius=radius,
                fibers=fibers,
                n_coeffs=n_coeffs,
                ply_assignments=ply_assignments
            )
            
            # Use FastRenderer from geometry
            renderer = geometry.FastRenderer(codec)
            img_path = out_dir / filename
            fig = renderer.plot(dist_obj, save_path=str(img_path), title_prefix=title_prefix,
                               custom_ply_colors=custom_ply_colors, circle_label=circle_label,
                               extra_circles=extra_circles)
            plt.close(fig)
            return filename, None  # Return success
        except Exception as e:
            import traceback
            return filename, f"Could not render {filename}: {e}\n{traceback.format_exc()}"
    
    def _render_multiview_fiber_plot(self, out_dir, filename, fiber, fiber_radius_um, 
                                      codec, shape_name, em_regions, internal_coherence,
                                      wavelength_nm, material):
        """Render a 3-panel multi-view plot showing close, middle, and far views.
        
        Shows:
        - LEFT: Close view - fiber internal structure (core, coating, surface roughness)
        - CENTER: Middle view - near-field/Fresnel region with fiber
        - RIGHT: Far view - full Fraunhofer region with all EM boundaries
        
        Args:
            fiber: CompactFiber object
            fiber_radius_um: Physical fiber radius
            em_regions: Dict with EM field region boundaries
            internal_coherence: Dict with internal coherence/material properties
            wavelength_nm: Wavelength in nanometers
            material: Fiber material name
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib.patches as patches
            from matplotlib.patches import Circle, FancyBboxPatch, Wedge
            import numpy as np
            
            # Extract key dimensions
            fiber_diameter = fiber_radius_um * 2
            near_field_r = em_regions.get('fresnel_inner_um', fiber_diameter * 5)
            fraunhofer_r = em_regions.get('fraunhofer_min_um', fiber_diameter * 100)
            rayleigh_r = em_regions.get('rayleigh_um', fiber_diameter * 50)
            
            # Internal structure from coherence data
            thin_film_nm = internal_coherence.get('thin_film_nm', 0)
            thin_film_um = thin_film_nm / 1000.0
            roughness_ra_nm = internal_coherence.get('surface_roughness_ra_nm', 5)
            roughness_um = roughness_ra_nm / 1000.0
            core_cladding = internal_coherence.get('core_cladding_um', 0)
            dye_penetration = internal_coherence.get('dye_penetration_um', 1.0)
            has_scales = internal_coherence.get('has_scales', False)
            birefringence = internal_coherence.get('birefringence', 0)
            
            # Decode fiber shape for rendering
            theta = np.linspace(0, 2*np.pi, 200)
            r_shape = codec.decode(fiber.wavelets, resolution=200)
            x_fiber = fiber.scale * r_shape * np.cos(theta)
            y_fiber = fiber.scale * r_shape * np.sin(theta)
            
            # Calculate actual fiber extent from rendered coordinates
            actual_fiber_extent = max(np.max(np.abs(x_fiber)), np.max(np.abs(y_fiber)))
            
            # Create 3-panel figure
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            
            # ================================================================
            # LEFT PANEL: CLOSE VIEW - Internal Structure
            # ================================================================
            ax1 = axes[0]
            ax1.set_aspect('equal')
            
            # View range: use actual fiber extent with margin
            close_range = actual_fiber_extent * 1.5
            ax1.set_xlim(-close_range, close_range)
            ax1.set_ylim(-close_range, close_range)
            
            # 1. Outer fiber boundary (dark blue edge)
            ax1.fill(x_fiber, y_fiber, color='steelblue', alpha=0.6, 
                    edgecolor='darkblue', linewidth=2, label='Fiber bulk')
            
            # 2. Coating/thin film layer (if present)
            if thin_film_um > 0:
                # Draw thin film as outer ring
                outer_scale = 1.0 + thin_film_um / fiber_radius_um
                x_coating = outer_scale * fiber.scale * r_shape * np.cos(theta)
                y_coating = outer_scale * fiber.scale * r_shape * np.sin(theta)
                ax1.fill(x_coating, y_coating, color='gold', alpha=0.4, 
                        edgecolor='orange', linewidth=1.5)
                ax1.fill(x_fiber, y_fiber, color='steelblue', alpha=0.7,
                        edgecolor='darkblue', linewidth=1)
                ax1.plot([], [], color='gold', linewidth=8, alpha=0.6,
                        label=f'Coating ({thin_film_nm:.0f} nm)')
            
            # 3. Core-cladding structure (if present)
            if core_cladding > 0:
                core_fraction = max(0.3, 1.0 - core_cladding / fiber_radius_um)
                x_core = core_fraction * x_fiber
                y_core = core_fraction * y_fiber
                ax1.fill(x_core, y_core, color='lightsteelblue', alpha=0.8,
                        edgecolor='navy', linewidth=1, linestyle='--',
                        label=f'Core (cladding {core_cladding:.1f} μm)')
            
            # 4. Dye penetration zone
            if dye_penetration > 0 and dye_penetration < fiber_radius_um:
                dye_fraction = 1.0 - dye_penetration / fiber_radius_um
                if dye_fraction > 0.1:
                    x_dye = dye_fraction * x_fiber
                    y_dye = dye_fraction * y_fiber
                    ax1.fill(x_dye, y_dye, color='white', alpha=0.4,
                            edgecolor='purple', linewidth=1, linestyle=':',
                            label=f'Undyed core ({dye_penetration:.2f} μm)')
            
            # 5. Surface roughness indication (exaggerated for visibility)
            if roughness_ra_nm > 1:
                # Add small serrations to show roughness concept
                n_bumps = 20
                bump_angles = np.linspace(0, 2*np.pi, n_bumps, endpoint=False)
                for angle in bump_angles[::4]:  # Every 4th position
                    bump_r = fiber_radius_um + roughness_um * 50  # Exaggerate for visibility
                    ax1.scatter(bump_r * np.cos(angle), bump_r * np.sin(angle),
                               color='brown', s=5, alpha=0.5)
                ax1.plot([], [], 'o', color='brown', markersize=3, alpha=0.5,
                        label=f'Roughness Ra={roughness_ra_nm:.1f} nm')
            
            # 6. Cuticle scales (if wool/hair)
            if has_scales:
                for i in range(8):
                    angle = i * np.pi / 4
                    arc = Wedge((0, 0), fiber_radius_um * 1.15, 
                               np.degrees(angle) - 15, np.degrees(angle) + 15,
                               width=fiber_radius_um * 0.1, color='tan', alpha=0.4)
                    ax1.add_patch(arc)
                ax1.plot([], [], color='tan', linewidth=8, alpha=0.5, label='Cuticle scales')
            
            ax1.set_xlabel('x (μm)', fontweight='bold')
            ax1.set_ylabel('y (μm)', fontweight='bold')
            ax1.set_title(f'CLOSE VIEW: Internal Structure\n{material.upper()} fiber, D={fiber_diameter:.1f} μm',
                         fontweight='bold', fontsize=11)
            ax1.legend(loc='upper right', fontsize=8)
            ax1.grid(True, alpha=0.3, linestyle='--')
            
            # Add scale bar
            scale_len = fiber_radius_um * 0.5
            ax1.plot([close_range*0.5, close_range*0.5 + scale_len], 
                    [-close_range*0.85, -close_range*0.85], 'k-', linewidth=3)
            ax1.text(close_range*0.5 + scale_len/2, -close_range*0.92, 
                    f'{scale_len:.1f} μm', ha='center', fontsize=9)
            
            # ================================================================
            # CENTER PANEL: MIDDLE VIEW - Near-field / Fresnel region
            # ================================================================
            ax2 = axes[1]
            ax2.set_aspect('equal')
            
            # View range: up to near-field boundary
            mid_range = min(near_field_r * 1.5, rayleigh_r)
            ax2.set_xlim(-mid_range, mid_range)
            ax2.set_ylim(-mid_range, mid_range)
            
            # Near-field region (shaded)
            near_circle = Circle((0, 0), near_field_r, facecolor='lightcoral', 
                                alpha=0.2, edgecolor='red', linewidth=2.5, linestyle='-.',
                                label=f'Near-field (r < {near_field_r:.0f} μm)')
            ax2.add_patch(near_circle)
            
            # Fiber at center
            ax2.fill(x_fiber, y_fiber, color='steelblue', alpha=0.8,
                    edgecolor='darkblue', linewidth=2, label=f'Fiber D={fiber_diameter:.1f} μm')
            
            # Coupling zone (if visible)
            coupling_r = em_regions.get('coupling_zone_um', fiber_diameter * 3)
            if coupling_r < mid_range:
                coupling_circle = Circle((0, 0), coupling_r, fill=False,
                                        edgecolor='blue', linewidth=2, linestyle='--',
                                        label=f'Coupling ({coupling_r:.0f} μm)')
                ax2.add_patch(coupling_circle)
            
            ax2.set_xlabel('x (μm)', fontweight='bold')
            ax2.set_ylabel('y (μm)', fontweight='bold')
            ax2.set_title(f'MIDDLE VIEW: Near-field Region\nWave optics required (evanescent)',
                         fontweight='bold', fontsize=11)
            ax2.legend(loc='upper right', fontsize=8)
            ax2.grid(True, alpha=0.3, linestyle='--')
            
            # Annotation
            ax2.annotate('WAVE OPTICS\nREQUIRED', xy=(0, 0), xytext=(mid_range*0.5, mid_range*0.7),
                        fontsize=10, fontweight='bold', color='red', ha='center',
                        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
            
            # ================================================================
            # RIGHT PANEL: FAR VIEW - Full Fraunhofer region
            # ================================================================
            ax3 = axes[2]
            ax3.set_aspect('equal')
            
            # View range: up to Fraunhofer boundary
            far_range = fraunhofer_r * 1.3
            ax3.set_xlim(-far_range, far_range)
            ax3.set_ylim(-far_range, far_range)
            
            # Fraunhofer region (outer, green)
            fraunhofer_circle = Circle((0, 0), fraunhofer_r, fill=False,
                                       edgecolor='darkgreen', linewidth=3,
                                       label=f'Fraunhofer (r ≥ {fraunhofer_r:.0f} μm)')
            ax3.add_patch(fraunhofer_circle)
            
            # Fresnel region (yellow band)
            fresnel_outer = Circle((0, 0), fraunhofer_r, facecolor='lightyellow', 
                                   alpha=0.3, edgecolor='none')
            ax3.add_patch(fresnel_outer)
            fresnel_inner = Circle((0, 0), near_field_r, facecolor='white',
                                   edgecolor='orange', linewidth=2, linestyle='--',
                                   label=f'Fresnel zone')
            ax3.add_patch(fresnel_inner)
            
            # Near-field (red, small at center)
            near_small = Circle((0, 0), near_field_r, facecolor='lightcoral',
                               alpha=0.3, edgecolor='red', linewidth=1.5)
            ax3.add_patch(near_small)
            
            # Rayleigh distance
            if rayleigh_r < far_range:
                rayleigh_circle = Circle((0, 0), rayleigh_r, fill=False,
                                        edgecolor='purple', linewidth=2, linestyle='-',
                                        alpha=0.7, label=f'Rayleigh ({rayleigh_r:.0f} μm)')
                ax3.add_patch(rayleigh_circle)
            
            # Fiber (small dot at center)
            fiber_vis_scale = max(5, fiber_radius_um)  # Minimum visible size
            ax3.fill(x_fiber * fiber_vis_scale / fiber_radius_um * 0.02 * far_range / fiber_diameter, 
                    y_fiber * fiber_vis_scale / fiber_radius_um * 0.02 * far_range / fiber_diameter,
                    color='steelblue', alpha=0.9, edgecolor='darkblue', linewidth=1)
            ax3.scatter(0, 0, s=50, c='darkblue', marker='o', zorder=10, label='Fiber (center)')
            
            ax3.set_xlabel('x (μm)', fontweight='bold')
            ax3.set_ylabel('y (μm)', fontweight='bold')
            ax3.set_title(f'FAR VIEW: All EM Regions\nλ = {wavelength_nm} nm, BCSDF valid in green zone',
                         fontweight='bold', fontsize=11)
            ax3.legend(loc='upper right', fontsize=8)
            ax3.grid(True, alpha=0.3, linestyle='--')
            
            # BCSDF annotation
            ax3.annotate('BCSDF\nVALID', xy=(fraunhofer_r*0.7, fraunhofer_r*0.7), 
                        xytext=(fraunhofer_r*0.9, fraunhofer_r*0.9),
                        fontsize=10, fontweight='bold', color='darkgreen', ha='center',
                        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8),
                        arrowprops=dict(arrowstyle='->', color='darkgreen'))
            
            # ================================================================
            # Overall title
            # ================================================================
            if birefringence:
                title_str = (f'Single Fiber Multi-Scale EM Analysis: {shape_name.upper()}\n'
                            f'D = {fiber_diameter:.1f} μm, {material}, λ = {wavelength_nm} nm, '
                            f'Birefringence Δn = {birefringence:.4f}')
            else:
                title_str = (f'Single Fiber Multi-Scale EM Analysis: {shape_name.upper()}\n'
                            f'D = {fiber_diameter:.1f} μm, {material}, λ = {wavelength_nm} nm')
            fig.suptitle(title_str, fontsize=13, fontweight='bold', y=1.02)
            
            plt.tight_layout()
            
            # Save
            img_path = out_dir / filename
            fig.savefig(str(img_path), dpi=150, bbox_inches='tight', facecolor='white')
            plt.close(fig)
            
            return filename, None
            
        except Exception as e:
            import traceback
            return filename, f"Could not render multi-view plot: {e}\n{traceback.format_exc()}"

    def _render_multiview_bundle_plot(self, out_dir, filename, fibers, fiber_radius_um,
                                       domain_radius, codec, shape_name, em_regions, 
                                       internal_coherence, wavelength_nm, material,
                                       structure_type='multi', ply_assignments=None,
                                       custom_ply_colors=None):
        """Render a 3-panel multi-view plot for multi-fiber, ply, or yarn structures."""
        try:
            import matplotlib.pyplot as plt
            from matplotlib.patches import Circle
            import numpy as np
            
            PLY_COLORS = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', 
                         '#9B59B6', '#1ABC9C', '#E91E63', '#00BCD4']
            FLYAWAY_COLOR = '#7F8C8D'
            
            fiber_diameter = fiber_radius_um * 2
            near_field_r = em_regions.get('fresnel_inner_um', fiber_diameter * 5)
            fraunhofer_r = em_regions.get('fraunhofer_min_um', fiber_diameter * 100)
            rayleigh_r = em_regions.get('rayleigh_um', fiber_diameter * 50)
            coupling_r = em_regions.get('coupling_zone_um', domain_radius)
            
            thin_film_nm = internal_coherence.get('thin_film_nm', 0)
            birefringence = internal_coherence.get('birefringence', 0)
            
            structure_labels = {
                'multi': ('Multi-Fiber Bundle', 'Coherence'),
                'ply': ('Single Ply', 'Ply extent'),
                'yarn': ('Full Yarn', 'Yarn extent')
            }
            main_title, domain_label = structure_labels.get(structure_type, ('Bundle', 'Domain'))
            
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            
            def get_fiber_color(idx):
                if ply_assignments and idx < len(ply_assignments):
                    ply_idx = ply_assignments[idx]
                    if ply_idx == -1:
                        return FLYAWAY_COLOR
                    if custom_ply_colors and ply_idx in custom_ply_colors:
                        return custom_ply_colors[ply_idx]
                    return PLY_COLORS[ply_idx % len(PLY_COLORS)]
                return 'steelblue'
            
            # LEFT: Close view - single fiber detail
            ax1 = axes[0]
            ax1.set_aspect('equal')
            
            # Pre-compute fiber shape for first fiber
            theta = np.linspace(0, 2*np.pi, 200)
            x_fiber = None
            y_fiber = None
            r_shape = None
            actual_fiber_extent = fiber_radius_um  # Default
            
            if fibers:
                f = fibers[0]
                r_shape = codec.decode(f.wavelets, resolution=200)
                x_fiber = f.scale * r_shape * np.cos(theta)
                y_fiber = f.scale * r_shape * np.sin(theta)
                
                # Use actual fiber extent for close view range
                actual_fiber_extent = max(np.max(np.abs(x_fiber)), np.max(np.abs(y_fiber)))
            
            close_range = actual_fiber_extent * 1.5
            ax1.set_xlim(-close_range, close_range)
            ax1.set_ylim(-close_range, close_range)
            
            if fibers and x_fiber is not None:
                f = fibers[0]
                
                if thin_film_nm > 0:
                    outer_scale = 1.0 + thin_film_nm / 1000.0 / actual_fiber_extent
                    x_coat = outer_scale * f.scale * r_shape * np.cos(theta)
                    y_coat = outer_scale * f.scale * r_shape * np.sin(theta)
                    ax1.fill(x_coat, y_coat, color='gold', alpha=0.4, edgecolor='orange', linewidth=1.5)
                    ax1.fill(x_fiber, y_fiber, color=get_fiber_color(0), alpha=0.7, edgecolor='darkblue', linewidth=1)
                    ax1.plot([], [], color='gold', linewidth=8, alpha=0.6, label=f'Coating ({thin_film_nm:.0f} nm)')
                else:
                    ax1.fill(x_fiber, y_fiber, color=get_fiber_color(0), alpha=0.7, edgecolor='darkblue', linewidth=2, label='Fiber')
                
                core_cladding = internal_coherence.get('core_cladding_um', 0)
                if core_cladding > 0:
                    core_frac = max(0.3, 1.0 - core_cladding / fiber_radius_um)
                    ax1.fill(core_frac * x_fiber, core_frac * y_fiber, color='lightsteelblue', alpha=0.8,
                            edgecolor='navy', linewidth=1, linestyle='--', label=f'Core ({core_cladding:.1f} μm)')
            
            ax1.set_xlabel('x (μm)', fontweight='bold')
            ax1.set_ylabel('y (μm)', fontweight='bold')
            ax1.set_title(f'CLOSE: Fiber Structure\n{material.upper()}, D={fiber_diameter:.1f} μm', fontweight='bold', fontsize=11)
            ax1.legend(loc='upper right', fontsize=8)
            ax1.grid(True, alpha=0.3, linestyle='--')
            
            # CENTER: Bundle arrangement
            ax2 = axes[1]
            ax2.set_aspect('equal')
            mid_range = domain_radius * 1.3
            ax2.set_xlim(-mid_range, mid_range)
            ax2.set_ylim(-mid_range, mid_range)
            
            domain_circle = Circle((0, 0), domain_radius, facecolor='lightyellow', alpha=0.2,
                                   edgecolor='darkorange', linewidth=2.5, linestyle='--',
                                   label=f'{domain_label} ({domain_radius:.0f} μm)')
            ax2.add_patch(domain_circle)
            
            for i, f in enumerate(fibers):
                theta = np.linspace(0, 2*np.pi, 64)
                r_shape = codec.decode(f.wavelets, resolution=64)
                x_f = f.x + f.scale * r_shape * np.cos(theta + f.rotation)
                y_f = f.y + f.scale * r_shape * np.sin(theta + f.rotation)
                ax2.fill(x_f, y_f, color=get_fiber_color(i), alpha=0.7, edgecolor='darkblue', linewidth=0.5)
            
            ax2.set_xlabel('x (μm)', fontweight='bold')
            ax2.set_ylabel('y (μm)', fontweight='bold')
            ax2.set_title(f'MIDDLE: {main_title}\n{len(fibers)} fibers', fontweight='bold', fontsize=11)
            ax2.legend(loc='upper right', fontsize=8)
            ax2.grid(True, alpha=0.3, linestyle='--')
            
            # RIGHT: Far view - EM regions
            ax3 = axes[2]
            ax3.set_aspect('equal')
            far_range = min(fraunhofer_r * 1.3, domain_radius * 50)
            ax3.set_xlim(-far_range, far_range)
            ax3.set_ylim(-far_range, far_range)
            
            if fraunhofer_r < far_range:
                ax3.add_patch(Circle((0, 0), fraunhofer_r, fill=False, edgecolor='darkgreen', linewidth=3,
                                    label=f'Fraunhofer ({fraunhofer_r:.0f} μm)'))
                ax3.add_patch(Circle((0, 0), fraunhofer_r, facecolor='lightyellow', alpha=0.2, edgecolor='none'))
            
            if near_field_r < far_range:
                ax3.add_patch(Circle((0, 0), near_field_r, facecolor='lightcoral', alpha=0.3,
                                    edgecolor='red', linewidth=2, linestyle='-.',
                                    label=f'Near-field ({near_field_r:.0f} μm)'))
            
            if rayleigh_r < far_range:
                ax3.add_patch(Circle((0, 0), rayleigh_r, fill=False, edgecolor='purple', linewidth=2,
                                    alpha=0.7, label=f'Rayleigh ({rayleigh_r:.0f} μm)'))
            
            ax3.add_patch(Circle((0, 0), domain_radius, facecolor='steelblue', alpha=0.5,
                                edgecolor='darkblue', linewidth=1.5, label=f'{domain_label}'))
            
            ax3.set_xlabel('x (μm)', fontweight='bold')
            ax3.set_ylabel('y (μm)', fontweight='bold')
            ax3.set_title(f'FAR: EM Regions\nλ = {wavelength_nm} nm', fontweight='bold', fontsize=11)
            ax3.legend(loc='upper right', fontsize=8)
            ax3.grid(True, alpha=0.3, linestyle='--')
            
            if fraunhofer_r < far_range:
                ax3.annotate('BCSDF\nVALID', xy=(fraunhofer_r*0.7, fraunhofer_r*0.7),
                            fontsize=9, fontweight='bold', color='darkgreen',
                            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
            
            title_str = f'{main_title} Multi-Scale EM: {shape_name.upper()}, {len(fibers)} fibers, {material}, λ={wavelength_nm} nm'
            if birefringence:
                title_str += f', Δn={birefringence:.4f}'
            fig.suptitle(title_str, fontsize=12, fontweight='bold', y=1.02)
            
            plt.tight_layout()
            fig.savefig(str(out_dir / filename), dpi=150, bbox_inches='tight', facecolor='white')
            plt.close(fig)
            return filename, None
        except Exception as e:
            import traceback
            return filename, f"Multi-view error: {e}\n{traceback.format_exc()}"

    def _export_single_fiber_threadsafe(self, out_dir, fibers_data, fiber_radius_um, domain_radius,
                                         wavelets, metadata_base, codec, shape_name, n_coeffs,
                                         custom_ply_colors=None):
        """Thread-safe export of single fiber distribution. Returns list of log messages.
        
        Creates a canonical single fiber centered on its geometric centroid (COM).
        Shows ALL EM regions: Near-field, Fresnel, Fraunhofer, Rayleigh, Coherence zone.
        Uses physical fiber_radius_um for scale so fiber appears at correct size.
        """
        logs = []
        logs.append("Exporting single fiber distribution...")
        
        # Use PHYSICAL fiber radius as scale so fiber appears at correct size in plots
        # The wavelets encode a unit-normalized shape, so scale = fiber_radius_um gives correct size
        fiber_scale = fiber_radius_um
        
        # Compute centroid offset for this shape
        # The shape's COM may not be at (0,0) for asymmetric shapes like kidney, lima bean
        cx, cy = codec.compute_centroid(wavelets, resolution=128)
        com_offset_x = cx * fiber_scale
        com_offset_y = cy * fiber_scale
        
        if abs(com_offset_x) > 1e-6 or abs(com_offset_y) > 1e-6:
            logs.append(f"  Shape COM offset: ({com_offset_x:.4f}, {com_offset_y:.4f}) μm - centering fiber")
        
        # Create canonical single fiber with position adjusted so COM is at origin
        # The fiber position is the polar origin, so we offset it by -COM
        # Using fiber_radius_um as scale so fiber appears at physical size
        fiber = geometry.CompactFiber(
            x=-com_offset_x, y=-com_offset_y, 
            scale=fiber_scale,
            rotation=0.0,  # Canonical orientation
            wavelets=wavelets  # Use the encoded shape wavelets
        )
        
        # Calculate both coherence and Fraunhofer radii for single fiber
        wavelength_nm = metadata_base.get('wavelength_nm', 550.0)
        material = metadata_base.get('material', 'cotton')
        
        # Coherence radius (wave interference domain)
        coherence_radius = optics.calculate_coherence_radius_simple(
            fiber_radius_um=fiber_radius_um,
            shape_name=shape_name,
            wavelength_nm=wavelength_nm,
            material=material,
            quality='balanced'
        )
        
        # Multi-fiber coupling zone
        coupling_radius = optics.calculate_multi_fiber_radius(
            fiber_radius_um=fiber_radius_um,
            shape_name=shape_name,
            wavelength_nm=wavelength_nm,
            material=material,
            n_fibers_target=None
        )
        
        logs.append(f"  Fiber radius: {fiber_radius_um:.2f} μm")
        logs.append(f"  Coherence radius: {coherence_radius:.4f} μm (mesh scale)")
        logs.append(f"  Coupling zone: {coupling_radius:.2f} μm (multi-fiber)")
        
        # Calculate FULL EM field regions for SINGLE FIBER
        fiber_diameter_um = fiber_radius_um * 2
        em_regions = {}
        internal_coherence = {}
        extra_circles = []
        
        if OPTICS_V2_AVAILABLE:
            try:
                em_regions = optics.calculate_em_regions_for_diameter(
                    diameter_um=fiber_diameter_um,
                    wavelength_nm=wavelength_nm
                )
                logs.append(f"  EM regions (D={fiber_diameter_um:.1f}μm, λ={wavelength_nm}nm):")
                logs.append(f"    Rayleigh distance: {em_regions['rayleigh_um']:.1f} μm")
                logs.append(f"    Near-field: r < {em_regions['fresnel_inner_um']:.1f} μm")
                logs.append(f"    Fresnel: {em_regions['fresnel_inner_um']:.1f} - {em_regions['fraunhofer_min_um']:.0f} μm")
                logs.append(f"    Fraunhofer: r ≥ {em_regions['fraunhofer_min_um']:.0f} μm")
                
                # Calculate internal coherence (within-fiber microstructure)
                internal_coherence = optics.calculate_internal_coherence(
                    fiber_radius_um=fiber_radius_um,
                    wavelength_nm=wavelength_nm,
                    material=material,
                    shape_name=shape_name
                )
                logs.append(f"  Internal coherence (within-fiber):")
                logs.append(f"    Mesh coherence: {internal_coherence['mesh_coherence_um']:.4f} μm (λ/10)")
                logs.append(f"    Edge coherence: {internal_coherence['edge_coherence_um']:.4f} μm")
                logs.append(f"    Min feature: {internal_coherence['min_feature_um']:.4f} μm")
                if internal_coherence['thin_film_nm'] > 0:
                    logs.append(f"    Thin film: {internal_coherence['thin_film_nm']:.0f} nm")
                logs.append(f"    Surface roughness: {internal_coherence['surface_roughness_um']:.2f} μm")
                logs.append(f"    Dye penetration: {internal_coherence['dye_penetration_um']:.2f} μm")
                
                # Use coupling zone as plot extent (shows fiber + immediate EM interaction region)
                plot_radius = coupling_radius * 1.1  # Slight margin around coupling zone
                
                # Add EM region circles that fit in the plot
                # Rayleigh distance (purple)
                if em_regions['rayleigh_um'] < plot_radius * 1.2:
                    extra_circles.append((em_regions['rayleigh_um'], 'Rayleigh', 'purple'))
                
                # Near-field boundary (red)
                if em_regions['fresnel_inner_um'] < plot_radius * 1.2:
                    extra_circles.append((em_regions['fresnel_inner_um'], 'Near-field', 'red'))
                
                # Fraunhofer boundary (green) - only if it fits
                if em_regions['fraunhofer_min_um'] < plot_radius * 1.2:
                    extra_circles.append((em_regions['fraunhofer_min_um'], 'Fraunhofer', 'green'))
                    
            except Exception as e:
                logs.append(f"  Note: EM regions not available: {e}")
                # Fallback: use coupling radius as plot extent
                plot_radius = coupling_radius * 1.1
        else:
            # Fallback: use coupling radius as plot extent
            plot_radius = coupling_radius * 1.1
        
        # Add coupling zone and internal coherence to em_regions dict for JSON
        em_regions['coupling_zone_um'] = float(coupling_radius)
        em_regions['coherence_mesh_um'] = float(coherence_radius)
        em_regions['internal_coherence'] = internal_coherence
        
        metadata = {
            **metadata_base, 
            "distribution_type": "single_fiber",
            "com_centered": True,
            "com_offset_um": [float(com_offset_x), float(com_offset_y)],
            "coherence_radius_um": float(coherence_radius),
            "coupling_zone_um": float(coupling_radius)
        }
        
        dist_data = {
            'shape': shape_name,
            'fiber_radius_um': float(fiber_radius_um),
            'coupling_zone_um': float(coupling_radius),
            'n_coeffs': n_coeffs,
            'n_fibers': 1,
            'em_regions': em_regions,
            'metadata': metadata,
            'fibers': [fiber.to_dict()]
        }
        
        # Create single subdirectory
        # Structure: out_dir/single/distribution.json
        single_dir = out_dir / "single"
        single_dir.mkdir(exist_ok=True)
        
        json_path = single_dir / "distribution.json"
        with open(json_path, 'w') as f:
            json.dump(dist_data, f, indent=2)
        logs.append(f"  Saved: single/distribution.json")
        
        # Render plot using coupling zone as outer boundary (physically meaningful)
        filename, error = self._render_distribution_plot(
            single_dir, "layout.png", [fiber], coupling_radius, codec, shape_name, n_coeffs,
            ply_assignments=None, title_prefix="Single Fiber", custom_ply_colors=custom_ply_colors,
            circle_label='Coupling', extra_circles=extra_circles if extra_circles else None
        )
        if error:
            logs.append(f"  Warning: {error}")
        else:
            logs.append(f"  Saved: single/layout.png")
        
        # Render MULTI-VIEW plot showing close/middle/far with internal structure
        multiview_filename, mv_error = self._render_multiview_fiber_plot(
            single_dir, "multiview.png", fiber, fiber_radius_um,
            codec, shape_name, em_regions, internal_coherence,
            wavelength_nm, material
        )
        if mv_error:
            logs.append(f"  Warning (multiview): {mv_error}")
        else:
            logs.append(f"  Saved: single/multiview.png")
        
        return logs
    
    def _export_multi_fiber_threadsafe(self, out_dir, fibers_data, fiber_radius_um, domain_radius,
                                        wavelets, metadata_base, codec, shape_name, n_coeffs,
                                        custom_ply_colors=None):
        """Thread-safe export of multi-fiber distribution. Returns list of log messages.
        
        Domain radius (coherence radius) is pre-computed in the calling function.
        Shows ALL EM regions: Near-field, Fresnel, Fraunhofer, Rayleigh, Coherence zone.
        
        Key improvements:
        1. Find the DENSEST region of fibers (most neighbors within coherence radius)
        2. Center on an actual fiber at the densest location
        3. Include all fibers within coherence radius from that center fiber
        4. Show all EM field regions on plot and in JSON
        """
        logs = []
        logs.append("Exporting multi-fiber (coherence bundle) distribution...")
        logs.append(f"  Domain radius (coherence): {domain_radius:.2f} μm")
        
        if not fibers_data:
            logs.append("  Warning: No fibers found for multi-fiber export")
            return logs
        
        wavelength_nm = metadata_base.get('wavelength_nm', 380.0)
        material = metadata_base.get('material', 'cotton')
        
        # ========================================================================
        # STEP 1: Find the densest fiber region by counting neighbors within 
        # the coherence radius for each fiber position
        # ========================================================================
        positions = np.array([[f['x'], f['y']] for f in fibers_data])
        radii = np.array([f['r'] for f in fibers_data])
        n_fibers = len(fibers_data)
        
        # For each fiber, count how many other fibers are within coherence radius
        # (considering fiber radii - we want fiber EDGES within the domain)
        neighbor_counts = np.zeros(n_fibers, dtype=int)
        
        for i in range(n_fibers):
            center_x, center_y = positions[i]
            for j in range(n_fibers):
                if i == j:
                    continue
                dist = np.sqrt((positions[j, 0] - center_x)**2 + 
                              (positions[j, 1] - center_y)**2)
                # Fiber j is "inside" if its center is within coherence radius
                if dist <= domain_radius:
                    neighbor_counts[i] += 1
        
        # Find the fiber with the most neighbors - this is the "densest" location
        densest_idx = np.argmax(neighbor_counts)
        center_fiber = fibers_data[densest_idx]
        center_x, center_y = center_fiber['x'], center_fiber['y']
        
        logs.append(f"  Densest fiber index: {densest_idx} with {neighbor_counts[densest_idx]} neighbors")
        
        # ========================================================================
        # STEP 2: Collect all fibers within coherence radius, centered on the
        # densest fiber location, ensuring the center fiber is at (0, 0)
        # ========================================================================
        filtered = []
        filtered_ply_indices = []
        
        # Always include the center fiber first (at origin)
        center_ply = center_fiber.get('ply_idx', -1)
        filtered.append({
            'x': 0.0, 'y': 0.0, 
            'scale': center_fiber['scale'],
            'rotation': center_fiber['rotation'], 
            'wavelets': center_fiber['wavelets'], 
            'r': center_fiber['r'],
            'ply_idx': center_ply
        })
        filtered_ply_indices.append(center_ply)
        
        # Add other fibers within coherence radius
        for i, f in enumerate(fibers_data):
            if i == densest_idx:
                continue  # Already added center fiber
            
            new_x = f['x'] - center_x
            new_y = f['y'] - center_y
            dist_center = np.sqrt(new_x**2 + new_y**2)
            
            # Include fiber if it's within the coherence radius
            if dist_center + f['r'] <= domain_radius:
                ply_idx = f.get('ply_idx', -1)
                filtered.append({
                    'x': new_x, 'y': new_y, 
                    'scale': f['scale'],
                    'rotation': f['rotation'], 
                    'wavelets': f['wavelets'], 
                    'r': f['r'],
                    'ply_idx': ply_idx
                })
                filtered_ply_indices.append(ply_idx)
        
        if len(filtered) < 2:
            # Fallback: just take closest fibers if radius too small
            logs.append("  Warning: Few fibers in coherence radius, using closest neighbors")
            distances = []
            for i, f in enumerate(fibers_data):
                if i == densest_idx:
                    continue
                dist = np.sqrt((f['x'] - center_x)**2 + (f['y'] - center_y)**2)
                distances.append((dist, i, f))
            distances.sort(key=lambda x: x[0])
            
            for dist, idx, f in distances[:min(6, len(distances))]:
                ply_idx = f.get('ply_idx', -1)
                filtered.append({
                    'x': f['x'] - center_x, 
                    'y': f['y'] - center_y, 
                    'scale': f['scale'],
                    'rotation': f['rotation'], 
                    'wavelets': f['wavelets'], 
                    'r': f['r'],
                    'ply_idx': ply_idx
                })
                filtered_ply_indices.append(ply_idx)
        
        fibers = [geometry.CompactFiber(f['x'], f['y'], f['scale'], f['rotation'], f['wavelets']) 
                  for f in filtered]
        
        logs.append(f"  Fibers in coherence bundle: {len(fibers)} (centered on fiber at densest location)")
        
        # ========================================================================
        # STEP 3: Calculate EM field regions for INDIVIDUAL FIBER (not bundle)
        # The EM regions describe single-fiber scattering physics (BCSDF validity)
        # The bundle/coherence radius describes multi-fiber wave interaction domain
        # ========================================================================
        fiber_diameter_um = fiber_radius_um * 2  # Use FIBER diameter for EM regions
        bundle_diameter_um = domain_radius * 2   # Bundle extent (for reference)
        em_regions = {}
        internal_coherence = {}
        extra_circles = []
        
        if OPTICS_V2_AVAILABLE:
            try:
                em_regions = optics.calculate_em_regions_for_diameter(
                    diameter_um=fiber_diameter_um,  # Use fiber diameter, not bundle!
                    wavelength_nm=wavelength_nm
                )
                logs.append(f"  EM regions (fiber D={fiber_diameter_um:.1f}μm, λ={wavelength_nm}nm):")
                logs.append(f"    Rayleigh distance: {em_regions['rayleigh_um']:.1f} μm")
                logs.append(f"    Near-field: r < {em_regions['fresnel_inner_um']:.1f} μm")
                logs.append(f"    Fresnel: {em_regions['fresnel_inner_um']:.1f} - {em_regions['fraunhofer_min_um']:.0f} μm")
                logs.append(f"    Fraunhofer: r ≥ {em_regions['fraunhofer_min_um']:.0f} μm")
                logs.append(f"  Bundle extent: {bundle_diameter_um:.1f} μm diameter (external coherence)")
                
                # Calculate internal coherence (within-fiber microstructure)
                internal_coherence = optics.calculate_internal_coherence(
                    fiber_radius_um=fiber_radius_um,
                    wavelength_nm=wavelength_nm,
                    material=material,
                    shape_name=metadata_base.get('shape', 'circular')
                )
                logs.append(f"  Internal coherence (within-fiber):")
                logs.append(f"    Mesh: {internal_coherence['mesh_coherence_um']:.4f} μm")
                logs.append(f"    Min feature: {internal_coherence['min_feature_um']:.4f} μm")
                
                # Add ALL regions that fit in the plot
                plot_limit = domain_radius * 50  # Show regions up to 50x coherence radius
                
                # Rayleigh distance (purple)
                if em_regions['rayleigh_um'] < plot_limit:
                    extra_circles.append((em_regions['rayleigh_um'], 'Rayleigh', 'purple'))
                
                # Near-field boundary (red)
                if em_regions['fresnel_inner_um'] < plot_limit:
                    extra_circles.append((em_regions['fresnel_inner_um'], 'Near-field', 'red'))
                
                # Fraunhofer boundary (green)
                if em_regions['fraunhofer_min_um'] < plot_limit:
                    extra_circles.append((em_regions['fraunhofer_min_um'], 'Fraunhofer', 'green'))
                    
            except Exception as e:
                logs.append(f"  Note: EM regions not available: {e}")
        
        # Add coherence zones (internal + external) and bundle extent to em_regions
        em_regions['coherence_zone_um'] = float(domain_radius)  # External (between-fiber)
        em_regions['bundle_diameter_um'] = float(bundle_diameter_um)
        em_regions['internal_coherence'] = internal_coherence  # Within-fiber microstructure
        
        metadata = {
            **metadata_base, 
            "distribution_type": "multi_fiber_coherence",
            "coherence_radius_um": float(domain_radius),
            "num_fibers": len(fibers),
            "center_fiber_idx": int(densest_idx),
            "neighbor_count": int(neighbor_counts[densest_idx])
        }
        
        dist_data = {
            'shape': shape_name,
            'radius': float(domain_radius),
            'n_coeffs': n_coeffs,
            'n_fibers': len(fibers),
            'ply_assignments': filtered_ply_indices,
            'em_regions': em_regions,
            'metadata': metadata,
            'fibers': [f.to_dict() for f in fibers]
        }
        
        json_path = out_dir / "distribution_multi.json"
        with open(json_path, 'w') as f:
            json.dump(dist_data, f, indent=2)
        logs.append(f"  Saved: {json_path.name} ({len(fibers)} fibers)")
        
        # Render plot with ply coloring and ALL EM region circles
        filename, error = self._render_distribution_plot(
            out_dir, "layout_multi.png", fibers, domain_radius, codec, shape_name, n_coeffs,
            ply_assignments=filtered_ply_indices, title_prefix="Multi-Fiber Coherence Bundle",
            custom_ply_colors=custom_ply_colors, circle_label='Coherence',
            extra_circles=extra_circles if extra_circles else None
        )
        if error:
            logs.append(f"  Warning: {error}")
        else:
            logs.append(f"  Saved: {filename}")
        
        # Render multi-view plot (close/middle/far)
        mv_filename, mv_error = self._render_multiview_bundle_plot(
            out_dir, "multiview_multi.png", fibers, fiber_radius_um,
            domain_radius, codec, shape_name, em_regions, internal_coherence,
            wavelength_nm, material, structure_type='multi',
            ply_assignments=filtered_ply_indices, custom_ply_colors=custom_ply_colors
        )
        if mv_error:
            logs.append(f"  Warning: {mv_error}")
        else:
            logs.append(f"  Saved: {mv_filename}")
        
        return logs
    
    def _export_multi_fiber_bundles_threadsafe(self, out_dir, fibers_data, fiber_radius_um, domain_radius,
                                                wavelets, metadata_base, codec, shape_name, n_coeffs,
                                                custom_ply_colors=None, bundle_settings=None):
        """Thread-safe export of multiple multi-fiber bundles. Returns list of log messages.
        
        Supports three modes per bundle:
        - 'sampled': Extract bundles from different locations in the actual yarn
        - 'statistical': Generate random bundles with statistical parameter ranges
        - 'random': Random fiber positions within coherence radius
        
        Args:
            bundle_settings: dict with keys:
                - bundles: List of individual bundle configs (new list-based format)
                - count: Number of bundles (legacy fallback)
                - mode: Default mode (legacy fallback)
                - fiber_count_min/max, packing_density_min/max, etc. (legacy)
        """
        logs = []
        
        if bundle_settings is None:
            bundle_settings = {'count': 1, 'mode': 'sampled', 'bundles': []}
        
        # Use new list-based format if available, otherwise fall back to count/mode
        bundle_list = bundle_settings.get('bundles', [])
        if not bundle_list:
            # Legacy format: create bundle configs from count/mode
            n_bundles = bundle_settings.get('count', 1)
            mode = bundle_settings.get('mode', 'sampled')
            for i in range(n_bundles):
                bundle_list.append({
                    'name': f'bundle_{i}' if n_bundles > 1 else 'default',
                    'mode': mode,
                    'fiber_count': bundle_settings.get('fiber_count_max', 10),
                    'packing_density': (bundle_settings.get('packing_density_min', 0.3) + 
                                        bundle_settings.get('packing_density_max', 0.7)) / 2,
                    'rotation_var': bundle_settings.get('include_rotation_var', False),
                    'rotation_std': bundle_settings.get('rotation_std_deg', 15.0),
                })
        
        n_bundles = len(bundle_list)
        logs.append(f"Exporting {n_bundles} multi-fiber bundle(s)...")
        logs.append(f"  Domain radius (coherence): {domain_radius:.2f} μm")
        
        if not fibers_data:
            logs.append("  Warning: No fibers found for multi-fiber export")
            return logs
        
        wavelength_nm = metadata_base.get('wavelength_nm', 380.0)
        material = metadata_base.get('material', 'cotton')
        
        # === Analyze yarn statistics for statistical/random generation ===
        yarn_stats = None
        needs_stats = any(b.get('mode') in ['statistical', 'random', 'linear', 'hex'] for b in bundle_list)
        if needs_stats:
            yarn_stats = self._analyze_yarn_statistics(fibers_data, domain_radius)
            if yarn_stats:
                logs.append(f"  Yarn statistics analyzed:")
                logs.append(f"    Scale: mean={yarn_stats['scale']['mean']:.2f}μm, std={yarn_stats['scale']['std']:.2f}μm")
                logs.append(f"    Rotation: std={np.rad2deg(yarn_stats['rotation']['circular_std']):.1f}°")
                logs.append(f"    Spacing: NN mean={yarn_stats['spacing']['nn_mean']:.2f}μm, packing={yarn_stats['spacing']['packing_density']:.2f}")
        
        # Precompute positions for sampling modes
        positions = np.array([[f['x'], f['y']] for f in fibers_data])
        n_fibers_total = len(fibers_data)
        
        # Calculate neighbor counts for each fiber (for 'sampled' mode ranking)
        neighbor_counts = np.zeros(n_fibers_total, dtype=int)
        for i in range(n_fibers_total):
            center_x, center_y = positions[i]
            for j in range(n_fibers_total):
                if i == j:
                    continue
                dist = np.sqrt((positions[j, 0] - center_x)**2 + 
                              (positions[j, 1] - center_y)**2)
                if dist <= domain_radius:
                    neighbor_counts[i] += 1
        
        # Sort fibers by density (most neighbors first)
        density_order = np.argsort(-neighbor_counts)
        sampled_count = 0  # Track how many sampled bundles for density stepping
        
        for bundle_idx, bundle_config in enumerate(bundle_list):
            bundle_name = bundle_config.get('name', f'bundle_{bundle_idx}')
            mode = bundle_config.get('mode', 'sampled')
            
            logs.append(f"\n  === Bundle {bundle_idx}: {bundle_name} (mode={mode}) ===")
            
            if mode == 'sampled':
                # Sample from actual yarn at different locations
                # Use fibers sorted by density, pick different center fibers
                n_sampled = sum(1 for b in bundle_list[:bundle_idx] if b.get('mode') == 'sampled')
                if n_sampled < len(density_order):
                    # Pick center from density-ranked list, spaced out
                    step = max(1, len(density_order) // max(1, sum(1 for b in bundle_list if b.get('mode') == 'sampled')))
                    center_idx = density_order[min(n_sampled * step, len(density_order) - 1)]
                else:
                    # Random fallback
                    center_idx = np.random.randint(0, n_fibers_total)
                
                center_fiber = fibers_data[center_idx]
                center_x, center_y = center_fiber['x'], center_fiber['y']
                
                # Collect fibers within coherence radius
                filtered = self._collect_fibers_in_radius(
                    fibers_data, center_x, center_y, domain_radius, center_idx
                )
                logs.append(f"    Sampled {len(filtered)} fibers centered on fiber {center_idx}")
                
            elif mode == 'statistical':
                # Generate random bundle with statistical parameters from bundle config
                fiber_count = bundle_config.get('fiber_count', 10)
                packing = bundle_config.get('packing_density', 0.5)
                
                # Build settings dict for statistical generation
                stat_settings = {
                    'include_rotation_var': bundle_config.get('rotation_var', False),
                    'rotation_std_deg': bundle_config.get('rotation_std', 15.0),
                }
                
                filtered = self._generate_statistical_bundle(
                    fiber_count, fiber_radius_um, domain_radius, packing,
                    wavelets, stat_settings, yarn_stats=yarn_stats, fibers_data=fibers_data
                )
                logs.append(f"    Generated {len(filtered)} fibers (target packing={packing:.2f})")
                if yarn_stats:
                    logs.append(f"      Using yarn stats: scale std={yarn_stats['scale']['std']:.2f}, NN gap={yarn_stats['spacing']['nn_mean']:.2f}μm")
                
            elif mode == 'random':
                # Random locations from yarn, preserving fiber properties
                fiber_count = bundle_config.get('fiber_count', 10)
                indices = np.random.choice(n_fibers_total, size=min(fiber_count, n_fibers_total), replace=False)
                
                # Center on centroid of selected fibers
                selected = [fibers_data[i] for i in indices]
                center_x = np.mean([f['x'] for f in selected])
                center_y = np.mean([f['y'] for f in selected])
                
                filtered = []
                for f in selected:
                    new_rot = f['rotation']
                    # Apply optional rotation variation based on bundle config
                    if bundle_config.get('rotation_var', False):
                        if yarn_stats:
                            rot_std = yarn_stats['rotation']['circular_std']
                        else:
                            rot_std = np.deg2rad(bundle_config.get('rotation_std', 15.0))
                        new_rot += np.random.normal(0, rot_std * 0.5)  # Half the observed variation
                    
                    filtered.append({
                        'x': f['x'] - center_x,
                        'y': f['y'] - center_y,
                        'scale': f['scale'],
                        'rotation': new_rot,
                        'wavelets': f['wavelets'],
                        'r': f['r'],
                        'ply_idx': f.get('ply_idx', -1)
                    })
                logs.append(f"    Random sampled {len(filtered)} fibers (preserving yarn properties)")
            
            elif mode == 'linear':
                # Linear arrangement
                fiber_count = int(bundle_config.get('fiber_count', 10))
                spacing = float(bundle_config.get('packing_density', 15.0))
                angle_deg = float(bundle_config.get('rotation_std', 0.0))
                angle_rad = np.deg2rad(angle_deg)
                
                # Center line at 0,0
                length = (fiber_count - 1) * spacing
                start_x = -length / 2.0
                
                # Sample random source fibers for properties (size, rotation, wavelets)
                indices = np.random.choice(n_fibers_total, size=fiber_count, replace=True)
                
                filtered = []
                for i in range(fiber_count):
                    # Position along X axis
                    lx = start_x + i * spacing
                    ly = 0.0
                    
                    # Rotate position
                    rx = lx * np.cos(angle_rad) - ly * np.sin(angle_rad)
                    ry = lx * np.sin(angle_rad) + ly * np.cos(angle_rad)
                    
                    source = fibers_data[indices[i]]
                    filtered.append({
                        'x': rx,
                        'y': ry,
                        'scale': source['scale'],
                        'rotation': source['rotation'], # Preserve source individual rotation or align? Prefer source naturalness
                        'wavelets': source['wavelets'],
                        'r': source['r'],
                        'ply_idx': source.get('ply_idx', -1)
                    })
                logs.append(f"    Generated Linear arrangement ({len(filtered)} fibers, L={length:.1f}μm)")

            elif mode == 'hex':
                # Hexagonal grid arrangement
                fiber_count = int(bundle_config.get('fiber_count', 7))
                spacing = float(bundle_config.get('packing_density', 15.0))
                
                # Generate hex grid positions (spiral outward)
                positions = [[0.0, 0.0]]
                layer = 1
                while len(positions) < fiber_count:
                    # For each layer, walk around the 6 sectors
                    # Hex basis vectors
                    # 1: (1, 0)
                    # 2: (cos 60, sin 60)
                    # etc.
                    # Simple approach: concentric rings
                    # Ring k has 6*k positions
                    
                    # Start at (k*spacing, 0)
                    cx, cy = layer * spacing, 0.0
                    
                    # 6 directions for walking the ring
                    # Directions: [2pi/3, pi, 4pi/3, 5pi/3, 0, pi/3] + offset?
                    # Correct sequence of moves for ring k:
                    # Move k steps in direction 2pi/3 (120 deg)
                    # Move k steps in direction pi (180 deg)
                    # ...
                    
                    # Standard axial coordinates algorithm is easier:
                    # for q, r in spiral_ring(0, 0, layer): ...
                    
                    # Explicit generation:
                    current_x, current_y = layer * spacing, 0.0
                    angles = [np.pi/3 * i + 2*np.pi/3 for i in range(6)] # 120, 180, 240, 300, 0, 60
                    
                    # First point in ring is (layer*spacing, 0) - wait, that's direction 0 from center
                    # We start at direction 0 and move in direction 2pi/3
                    
                    # Directions vector (unit length * spacing)
                    dirs = [
                        (spacing * np.cos(a), spacing * np.sin(a)) 
                        for a in angles
                    ]
                    
                    # Walk the hexagon
                    # Start point
                    px, py = layer * spacing, 0.0
                    for d_idx in range(6): # 6 edges
                        dx, dy = dirs[d_idx]
                        for _ in range(layer):
                            if len(positions) >= fiber_count: break
                            positions.append([px, py])
                            px += dx
                            py += dy
                        if len(positions) >= fiber_count: break
                    
                    layer += 1
                
                # Sample random source fibers
                indices = np.random.choice(n_fibers_total, size=fiber_count, replace=True)
                
                filtered = []
                for i in range(fiber_count):
                    px, py = positions[i]
                    source = fibers_data[indices[i]]
                    filtered.append({
                        'x': px,
                        'y': py,
                        'scale': source['scale'],
                        'rotation': source['rotation'],
                        'wavelets': source['wavelets'],
                        'r': source['r'],
                        'ply_idx': source.get('ply_idx', -1)
                    })
                logs.append(f"    Generated Hex arrangement ({len(filtered)} fibers)")

            else:
                logs.append(f"    Unknown mode '{mode}', skipping")
                continue
            
            if not filtered:
                logs.append(f"    Warning: No fibers in bundle {bundle_idx}")
                continue
            
            # Apply additional rotation variation if enabled (for non-statistical modes)
            if bundle_config.get('rotation_var', False) and mode == 'statistical':
                # Statistical mode already handles rotation in _generate_statistical_bundle
                pass
            
            # Create CompactFiber objects
            fibers = [geometry.CompactFiber(f['x'], f['y'], f['scale'], f['rotation'], f['wavelets']) 
                      for f in filtered]
            filtered_ply_indices = [f.get('ply_idx', -1) for f in filtered]
            
            # Build metadata for this bundle
            metadata = {
                **metadata_base,
                "distribution_type": "multi_fiber_coherence",
                "bundle_name": bundle_name,
                "bundle_index": bundle_idx,
                "bundle_mode": mode,
                "bundle_config": bundle_config,  # Store the full config
                "coherence_radius_um": float(domain_radius),
                "num_fibers": len(fibers)
            }
            
            # Bubble up symmetry flags to top-level metadata for easier BEM access
            if 'sym_x' in bundle_config: metadata['sym_x'] = bundle_config['sym_x']
            if 'sym_y' in bundle_config: metadata['sym_y'] = bundle_config['sym_y']
            if 'sym_z' in bundle_config: metadata['sym_z'] = bundle_config['sym_z']
            if 'uniform_phi' in bundle_config: metadata['uniform_phi'] = bundle_config['uniform_phi']
            
            # Include yarn statistics summary in metadata for statistical/random modes
            if yarn_stats and mode in ['statistical', 'random']:
                metadata['yarn_statistics'] = {
                    'source_fiber_count': yarn_stats['n_fibers'],
                    'scale_mean_um': yarn_stats['scale']['mean'],
                    'scale_std_um': yarn_stats['scale']['std'],
                    'rotation_std_deg': float(np.rad2deg(yarn_stats['rotation']['circular_std'])),
                    'nn_spacing_mean_um': yarn_stats['spacing']['nn_mean'],
                    'nn_spacing_std_um': yarn_stats['spacing']['nn_std'],
                    'packing_density': yarn_stats['spacing']['packing_density'],
                    'n_plies': yarn_stats['ply']['n_plies'],
                }
            
            # Calculate EM regions
            fiber_diameter_um = fiber_radius_um * 2
            em_regions = {}
            if OPTICS_V2_AVAILABLE:
                try:
                    em_regions = optics.calculate_em_regions_for_diameter(
                        diameter_um=fiber_diameter_um,
                        wavelength_nm=wavelength_nm
                    )
                except Exception as e:
                    logs.append(f"    Note: EM regions unavailable: {e}")
            
            # Build distribution data
            dist_data = {
                'fiber_radius_um': float(fiber_radius_um),
                'domain_radius_um': float(domain_radius),
                'coupling_zone_um': float(domain_radius),
                'shape': shape_name,
                'n_coeffs': n_coeffs,
                'n_fibers': len(fibers),
                'metadata': metadata,
                'em_regions': em_regions,
                'fibers': [f.to_dict() for f in fibers],
                'ply_assignments': filtered_ply_indices
            }
            
            # Create multi subdirectory, then bundle subdirectory inside it
            # Structure: out_dir/multi/{bundle_name}/distribution.json
            multi_dir = out_dir / "multi"
            multi_dir.mkdir(exist_ok=True)
            bundle_subdir = multi_dir / bundle_name
            bundle_subdir.mkdir(exist_ok=True)
            
            # Save JSON to bundle subdirectory
            json_path = bundle_subdir / "distribution.json"
            with open(json_path, 'w') as f:
                json.dump(dist_data, f, indent=2)
            logs.append(f"    Saved: multi/{bundle_name}/distribution.json ({len(fibers)} fibers)")
            
            # Render plot to bundle subdirectory
            png_filename = "layout.png"
            
            try:
                filename, error = self._render_distribution_plot(
                    bundle_subdir, png_filename, fibers, domain_radius, codec,
                    shape_name, n_coeffs,
                    ply_assignments=filtered_ply_indices, 
                    title_prefix=f"Multi-Fiber Bundle ({bundle_name})",
                    custom_ply_colors=custom_ply_colors,
                    circle_label='Coherence'
                )
                if error:
                    logs.append(f"    Warning: {error}")
                else:
                    logs.append(f"    Saved: multi/{bundle_name}/layout.png")
            except Exception as e:
                logs.append(f"    Warning: Plot failed: {e}")
            
            # Render multiview plot to bundle subdirectory
            mv_filename = "multiview.png"
            
            try:
                mv_result, mv_error = self._render_multiview_bundle_plot(
                    bundle_subdir, mv_filename, fibers, fiber_radius_um,
                    domain_radius, codec, shape_name, em_regions,
                    {}, wavelength_nm, material, structure_type='multi',
                    ply_assignments=filtered_ply_indices, 
                    custom_ply_colors=custom_ply_colors
                )
                if mv_error:
                    logs.append(f"    Warning (multiview): {mv_error}")
                else:
                    logs.append(f"    Saved: multi/{bundle_name}/multiview.png")
            except Exception as e:
                logs.append(f"    Warning: Multiview plot failed: {e}")
            
            # Write fiber curves TXT file to bundle subdirectory
            curves_filename = "fiber_curves.txt"
            
            try:
                # Convert filtered fibers to curves format
                curves_lines = []
                for f in filtered:
                    x = f['x']
                    y = f['y']
                    r = f['r']
                    # Two endpoints for each fiber (straight fiber along z)
                    curves_lines.append(f"{x:.10g} {y:.10g} -100.0 {r:.10g}")
                    curves_lines.append(f"{x:.10g} {y:.10g} 100.0 {r:.10g}")
                    curves_lines.append("")  # Empty line separator
                
                curves_path = bundle_subdir / curves_filename
                with open(curves_path, 'w') as f:
                    f.write('\n'.join(curves_lines))
                logs.append(f"    Saved: multi/{bundle_name}/fiber_curves.txt ({len(filtered)} fibers)")
            except Exception as e:
                logs.append(f"    Warning: Curves file failed: {e}")
        
        return logs
    
    def _collect_fibers_in_radius(self, fibers_data, center_x, center_y, radius, center_idx=None):
        """Helper to collect fibers within a radius, centered on given location."""
        filtered = []
        
        # Add center fiber first if specified
        if center_idx is not None:
            f = fibers_data[center_idx]
            filtered.append({
                'x': 0.0, 'y': 0.0,
                'scale': f['scale'],
                'rotation': f['rotation'],
                'wavelets': f['wavelets'],
                'r': f['r'],
                'ply_idx': f.get('ply_idx', -1)
            })
        
        # Add other fibers within radius
        for i, f in enumerate(fibers_data):
            if center_idx is not None and i == center_idx:
                continue
            
            new_x = f['x'] - center_x
            new_y = f['y'] - center_y
            dist = np.sqrt(new_x**2 + new_y**2)
            
            if dist + f['r'] <= radius:
                filtered.append({
                    'x': new_x, 'y': new_y,
                    'scale': f['scale'],
                    'rotation': f['rotation'],
                    'wavelets': f['wavelets'],
                    'r': f['r'],
                    'ply_idx': f.get('ply_idx', -1)
                })
        
        return filtered
    
    def _analyze_yarn_statistics(self, fibers_data, domain_radius):
        """Analyze fiber arrangement statistics from the actual yarn.
        
        Returns dict with:
        - scale_stats: mean, std of fiber scales
        - rotation_stats: mean, std, distribution of fiber rotations
        - spacing_stats: nearest neighbor distances, packing density
        - regional_stats: statistics for core vs edge regions
        - shape_stats: wavelet coefficient statistics
        """
        if not fibers_data:
            return None
        
        positions = np.array([[f['x'], f['y']] for f in fibers_data])
        scales = np.array([f['scale'] for f in fibers_data])
        rotations = np.array([f['rotation'] for f in fibers_data])
        radii = np.array([f['r'] for f in fibers_data])
        
        n_fibers = len(fibers_data)
        
        # === Scale (size) statistics ===
        scale_stats = {
            'mean': float(np.mean(scales)),
            'std': float(np.std(scales)),
            'min': float(np.min(scales)),
            'max': float(np.max(scales)),
        }
        
        # === Rotation statistics ===
        # Normalize rotations to [-pi, pi]
        rotations_norm = np.mod(rotations + np.pi, 2*np.pi) - np.pi
        rotation_stats = {
            'mean': float(np.mean(rotations_norm)),
            'std': float(np.std(rotations_norm)),
            'circular_mean': float(np.arctan2(np.mean(np.sin(rotations)), np.mean(np.cos(rotations)))),
            'circular_std': float(np.sqrt(-2 * np.log(np.abs(np.mean(np.exp(1j * rotations)))))),
        }
        
        # === Nearest neighbor spacing statistics ===
        nn_distances = []
        for i in range(n_fibers):
            min_dist = float('inf')
            for j in range(n_fibers):
                if i != j:
                    dist = np.sqrt((positions[i, 0] - positions[j, 0])**2 + 
                                  (positions[i, 1] - positions[j, 1])**2)
                    # Edge-to-edge distance
                    edge_dist = dist - radii[i] - radii[j]
                    if edge_dist < min_dist:
                        min_dist = edge_dist
            if min_dist < float('inf'):
                nn_distances.append(min_dist)
        
        nn_distances = np.array(nn_distances)
        spacing_stats = {
            'nn_mean': float(np.mean(nn_distances)) if len(nn_distances) > 0 else 0.0,
            'nn_std': float(np.std(nn_distances)) if len(nn_distances) > 0 else 0.0,
            'nn_min': float(np.min(nn_distances)) if len(nn_distances) > 0 else 0.0,
            'nn_max': float(np.max(nn_distances)) if len(nn_distances) > 0 else 0.0,
        }
        
        # Estimate packing density (area of fibers / area of convex hull)
        total_fiber_area = np.sum(np.pi * radii**2)
        if n_fibers >= 3:
            try:
                from scipy.spatial import ConvexHull
                hull = ConvexHull(positions)
                hull_area = hull.volume  # In 2D, volume is area
                spacing_stats['packing_density'] = float(total_fiber_area / hull_area) if hull_area > 0 else 0.5
            except:
                # Fallback: use bounding circle
                max_dist = np.max(np.sqrt(positions[:, 0]**2 + positions[:, 1]**2)) + np.max(radii)
                circle_area = np.pi * max_dist**2
                spacing_stats['packing_density'] = float(total_fiber_area / circle_area) if circle_area > 0 else 0.5
        else:
            spacing_stats['packing_density'] = 0.5
        
        # === Regional statistics (core vs edge) ===
        # Calculate distance from yarn center for each fiber
        center_x = np.mean(positions[:, 0])
        center_y = np.mean(positions[:, 1])
        distances_from_center = np.sqrt((positions[:, 0] - center_x)**2 + 
                                        (positions[:, 1] - center_y)**2)
        
        # Split into core (inner 50%) and edge (outer 50%)
        median_dist = np.median(distances_from_center)
        core_mask = distances_from_center <= median_dist
        edge_mask = ~core_mask
        
        regional_stats = {
            'core': {
                'n_fibers': int(np.sum(core_mask)),
                'scale_mean': float(np.mean(scales[core_mask])) if np.any(core_mask) else scale_stats['mean'],
                'scale_std': float(np.std(scales[core_mask])) if np.any(core_mask) else scale_stats['std'],
                'rotation_std': float(np.std(rotations_norm[core_mask])) if np.any(core_mask) else rotation_stats['std'],
                'nn_mean': float(np.mean(nn_distances[core_mask])) if np.any(core_mask) and len(nn_distances) == n_fibers else spacing_stats['nn_mean'],
            },
            'edge': {
                'n_fibers': int(np.sum(edge_mask)),
                'scale_mean': float(np.mean(scales[edge_mask])) if np.any(edge_mask) else scale_stats['mean'],
                'scale_std': float(np.std(scales[edge_mask])) if np.any(edge_mask) else scale_stats['std'],
                'rotation_std': float(np.std(rotations_norm[edge_mask])) if np.any(edge_mask) else rotation_stats['std'],
                'nn_mean': float(np.mean(nn_distances[edge_mask])) if np.any(edge_mask) and len(nn_distances) == n_fibers else spacing_stats['nn_mean'],
            },
        }
        
        # === Wavelet coefficient statistics ===
        # Sample wavelets from fibers to understand shape variation
        all_wavelets = [f['wavelets'] for f in fibers_data if 'wavelets' in f and f['wavelets'] is not None]
        if len(all_wavelets) > 0:
            wavelets_array = np.array(all_wavelets)
            shape_stats = {
                'n_coeffs': wavelets_array.shape[1] if wavelets_array.ndim > 1 else len(all_wavelets[0]),
                'coeff_means': wavelets_array.mean(axis=0).tolist() if wavelets_array.ndim > 1 else all_wavelets[0],
                'coeff_stds': wavelets_array.std(axis=0).tolist() if wavelets_array.ndim > 1 else [0.0] * len(all_wavelets[0]),
            }
        else:
            shape_stats = {'n_coeffs': 0, 'coeff_means': [], 'coeff_stds': []}
        
        # === Ply distribution statistics ===
        ply_indices = [f.get('ply_idx', -1) for f in fibers_data]
        unique_plies = list(set(ply_indices))
        ply_stats = {
            'n_plies': len([p for p in unique_plies if p >= 0]),
            'ply_counts': {p: ply_indices.count(p) for p in unique_plies},
        }
        
        return {
            'scale': scale_stats,
            'rotation': rotation_stats,
            'spacing': spacing_stats,
            'regional': regional_stats,
            'shape': shape_stats,
            'ply': ply_stats,
            'n_fibers': n_fibers,
        }
    
    def _generate_statistical_bundle(self, n_fibers, fiber_radius_um, domain_radius, 
                                      packing_density, wavelets, settings, 
                                      yarn_stats=None, fibers_data=None):
        """Generate a statistically random bundle based on actual yarn properties.
        
        Uses observed statistics from the yarn including:
        - Fiber size distribution (scale mean/std)
        - Rotation distribution (circular mean/std)
        - Nearest-neighbor spacing patterns
        - Regional variations (core vs edge)
        - Actual wavelet coefficients (shape variation)
        
        Args:
            n_fibers: Target number of fibers
            fiber_radius_um: Base fiber radius
            domain_radius: Bundle domain radius
            packing_density: Target packing density (0-1)
            wavelets: Default wavelet coefficients
            settings: User settings dict
            yarn_stats: Pre-computed yarn statistics (from _analyze_yarn_statistics)
            fibers_data: Original fiber data (for sampling wavelets/properties)
        """
        filtered = []
        
        # Use yarn statistics if available, otherwise use defaults
        if yarn_stats:
            scale_mean = yarn_stats['scale']['mean']
            scale_std = yarn_stats['scale']['std']
            rot_mean = yarn_stats['rotation']['circular_mean']
            rot_std = min(yarn_stats['rotation']['circular_std'], np.pi)  # Clamp to reasonable range
            nn_mean = yarn_stats['spacing']['nn_mean']
            nn_std = yarn_stats['spacing']['nn_std']
            actual_packing = yarn_stats['spacing']['packing_density']
        else:
            scale_mean = fiber_radius_um
            scale_std = fiber_radius_um * 0.1
            rot_mean = 0.0
            rot_std = np.deg2rad(settings.get('rotation_std_deg', 15.0))
            nn_mean = fiber_radius_um * 0.5  # Default gap
            nn_std = fiber_radius_um * 0.2
            actual_packing = 0.5
        
        # Blend user-specified packing with observed packing
        target_packing = (packing_density + actual_packing) / 2
        
        # Calculate minimum spacing based on target packing and observed spacing
        # Higher packing = smaller gaps
        min_gap = max(0, nn_mean - nn_std)  # Minimum observed gap
        target_gap = nn_mean * (1 - target_packing) / (1 - actual_packing + 0.01)
        target_gap = max(min_gap, target_gap)
        
        # Sample wavelets from actual fibers if available
        def sample_fiber_properties():
            """Sample scale, rotation, and wavelets from actual yarn fibers."""
            if fibers_data and len(fibers_data) > 0:
                # Sample from actual fibers
                source = fibers_data[np.random.randint(0, len(fibers_data))]
                sampled_wavelets = source['wavelets']
                sampled_scale = source['scale']
                sampled_ply = source.get('ply_idx', 0)
                
                # Add variation to scale
                if settings.get('include_rotation_var', True):
                    scale_var = np.random.normal(0, scale_std * 0.5)
                    sampled_scale = max(scale_mean * 0.5, sampled_scale + scale_var)
            else:
                sampled_wavelets = wavelets
                sampled_scale = np.random.normal(scale_mean, scale_std)
                sampled_scale = max(scale_mean * 0.5, sampled_scale)
                sampled_ply = 0
            
            # Generate rotation based on observed distribution
            if settings.get('include_rotation_var', True):
                sampled_rot = np.random.normal(rot_mean, rot_std)
            else:
                sampled_rot = rot_mean
            
            return sampled_scale, sampled_rot, sampled_wavelets, sampled_ply
        
        # Maximum attempts
        max_attempts = n_fibers * 200
        attempts = 0
        
        # Start with center fiber at origin (sampled from actual yarn)
        center_scale, center_rot, center_wavelets, center_ply = sample_fiber_properties()
        filtered.append({
            'x': 0.0, 'y': 0.0,
            'scale': center_scale,
            'rotation': center_rot,
            'wavelets': center_wavelets,
            'r': center_scale,  # r = scale for circular fibers
            'ply_idx': center_ply
        })
        
        while len(filtered) < n_fibers and attempts < max_attempts:
            attempts += 1
            
            # Sample properties for new fiber
            new_scale, new_rot, new_wavelets, new_ply = sample_fiber_properties()
            
            # Random position within domain (weighted toward observed spacing patterns)
            # Use rejection sampling to achieve target packing
            r = np.sqrt(np.random.uniform(0, 1)) * (domain_radius - new_scale)
            theta = np.random.uniform(0, 2 * np.pi)
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            
            # Check for overlaps with variable gap based on yarn statistics
            valid = True
            for f in filtered:
                dist = np.sqrt((x - f['x'])**2 + (y - f['y'])**2)
                # Required separation: sum of radii plus gap (sampled from observed distribution)
                required_gap = max(0, np.random.normal(target_gap, nn_std * 0.5))
                min_dist = new_scale + f['r'] + required_gap
                
                if dist < min_dist:
                    valid = False
                    break
            
            if valid:
                filtered.append({
                    'x': x, 'y': y,
                    'scale': new_scale,
                    'rotation': new_rot,
                    'wavelets': new_wavelets,
                    'r': new_scale,
                    'ply_idx': new_ply
                })
        
        return filtered

    def _export_ply_threadsafe(self, out_dir, fibers_data, fiber_radius_um, domain_radius,
                                n_plies, fibers_per_ply, wavelets, metadata_base, codec,
                                shape_name, n_coeffs, custom_ply_colors=None):
        """Thread-safe export of ply distributions for ALL plies. Returns list of log messages.
        
        Domain radius is pre-computed in the calling function (Fraunhofer far-field).
        Ply fibers are centered at origin for each ply export.
        Uses ply_idx from fibers_data (computed during extraction).
        Shows ALL EM regions: Near-field, Fresnel, Fraunhofer, Rayleigh, Coherence zone.
        Exports separate files for each ply: distribution_ply0.json, distribution_ply1.json, etc.
        """
        logs = []
        logs.append("Exporting ply distributions (all plies)...")
        
        n_plies = max(1, n_plies)
        wavelength_nm = metadata_base.get('wavelength_nm', 380.0)
        material = metadata_base.get('material', 'cotton')
        
        # Use ply_idx from fibers_data (already computed during extraction)
        ply_counts = {}
        for f in fibers_data:
            p = f.get('ply_idx', -1)
            ply_counts[p] = ply_counts.get(p, 0) + 1
        
        logs.append(f"  Fiber counts: " + 
                   ", ".join([f"{'flyaway' if p == -1 else f'ply{p}'}={c}" 
                             for p, c in sorted(ply_counts.items())]))
        
        # Get all valid ply indices (exclude flyaways with ply_idx=-1)
        all_ply_indices = sorted(set([f.get('ply_idx', -1) for f in fibers_data if f.get('ply_idx', -1) >= 0]))
        
        if not all_ply_indices:
            logs.append("  Warning: No valid plies found for export")
            return logs
        
        logs.append(f"  Exporting {len(all_ply_indices)} plies: {all_ply_indices}")
        
        # Export each ply separately
        for target_ply in all_ply_indices:
            ply_fibers = [f for f in fibers_data if f.get('ply_idx', -1) == target_ply]
            
            logs.append(f"  --- Ply {target_ply}: {len(ply_fibers)} fibers ---")
            
            if not ply_fibers:
                logs.append(f"    Warning: No fibers found for ply {target_ply}")
                continue
            
            # CENTER PLY FIBERS AT ORIGIN
            # Calculate ply centroid and shift all fibers so ply is centered at (0,0)
            ply_cx = np.mean([f['x'] for f in ply_fibers])
            ply_cy = np.mean([f['y'] for f in ply_fibers])
            logs.append(f"    Ply centroid before centering: ({ply_cx:.1f}, {ply_cy:.1f}) μm")
            
            # Create centered fibers
            fibers = [geometry.CompactFiber(
                f['x'] - ply_cx, 
                f['y'] - ply_cy, 
                f['scale'], 
                f['rotation'], 
                f['wavelets']
            ) for f in ply_fibers]
            
            # Recalculate domain radius for centered ply (Fraunhofer far-field)
            centered_positions = [(f['x'] - ply_cx, f['y'] - ply_cy) for f in ply_fibers]
            centered_radii = [f['r'] for f in ply_fibers]
            ply_domain_radius = optics.calculate_ply_radius(
                fiber_positions=centered_positions,
                fiber_radii=centered_radii,
                wavelength_nm=wavelength_nm,
                margin_factor=1.15
            )
            
            logs.append(f"    Fraunhofer domain radius: {ply_domain_radius:.2f} μm")
            
            # All fibers in this export are from the same ply
            ply_assignments_export = [target_ply] * len(fibers)
            
            # ========================================================================
            # Calculate EM field regions for INDIVIDUAL FIBER (not ply)
            # The EM regions describe single-fiber scattering physics (BCSDF validity)
            # The ply domain radius describes the spatial extent of the ply
            # ========================================================================
            fiber_diameter_um = fiber_radius_um * 2  # Use FIBER diameter for EM regions
            ply_diameter_um = ply_domain_radius * 2  # Ply extent (for reference)
            em_regions = {}
            extra_circles = []
            
            # Calculate coherence/coupling zone for multi-fiber interaction
            coupling_radius = optics.calculate_multi_fiber_radius(
                fiber_radius_um=fiber_radius_um,
                shape_name=shape_name,
                wavelength_nm=wavelength_nm,
                material=material,
                n_fibers_target=None
            )
            
            if OPTICS_V2_AVAILABLE:
                try:
                    em_regions = optics.calculate_em_regions_for_diameter(
                        diameter_um=fiber_diameter_um,  # Use fiber diameter, not ply!
                        wavelength_nm=wavelength_nm
                    )
                    logs.append(f"    EM regions (fiber D={fiber_diameter_um:.1f}μm, λ={wavelength_nm}nm):")
                    logs.append(f"      Rayleigh distance: {em_regions['rayleigh_um']:.1f} μm")
                    logs.append(f"      Near-field: r < {em_regions['fresnel_inner_um']:.1f} μm")
                    logs.append(f"      Fresnel: {em_regions['fresnel_inner_um']:.1f} - {em_regions['fraunhofer_min_um']:.0f} μm")
                    logs.append(f"      Fraunhofer: r ≥ {em_regions['fraunhofer_min_um']:.0f} μm")
                    logs.append(f"      Coupling zone: {coupling_radius:.1f} μm")
                    logs.append(f"    Ply extent: {ply_diameter_um:.1f} μm diameter")
                    
                    # Add ALL regions that fit in the plot
                    plot_limit = ply_domain_radius * 15
                    
                    # Rayleigh distance (purple)
                    if em_regions['rayleigh_um'] < plot_limit:
                        extra_circles.append((em_regions['rayleigh_um'], 'Rayleigh', 'purple'))
                    
                    # Near-field boundary (red)
                    if em_regions['fresnel_inner_um'] < plot_limit:
                        extra_circles.append((em_regions['fresnel_inner_um'], 'Near-field', 'red'))
                    
                    # Fraunhofer boundary (green)
                    if em_regions['fraunhofer_min_um'] < plot_limit:
                        extra_circles.append((em_regions['fraunhofer_min_um'], 'Fraunhofer', 'green'))
                    
                    # Coupling zone (blue)
                    if coupling_radius < plot_limit:
                        extra_circles.append((coupling_radius, 'Coupling', 'blue'))
                        
                except Exception as e:
                    logs.append(f"    Note: EM regions not available: {e}")
            
            # Calculate internal coherence (within-fiber microstructure)
            internal_coherence = {}
            if OPTICS_V2_AVAILABLE:
                try:
                    internal_coherence = optics.calculate_internal_coherence(
                        fiber_radius_um=fiber_radius_um,
                        wavelength_nm=wavelength_nm,
                        material=material,
                        shape_name=shape_name
                    )
                except Exception:
                    pass
            
            # Add coupling zone and internal coherence to em_regions
            em_regions['coupling_zone_um'] = float(coupling_radius)
            em_regions['ply_diameter_um'] = float(ply_diameter_um)
            em_regions['internal_coherence'] = internal_coherence
            
            metadata = {**metadata_base, "distribution_type": "single_ply", 
                       "ply_index": target_ply, "ply_fibers": len(fibers),
                       "domain_type": "fraunhofer_far_field",
                       "coupling_zone_um": float(coupling_radius)}
            
            dist_data = {
                'shape': shape_name,
                'radius': float(ply_domain_radius),
                'coupling_zone': float(coupling_radius),
                'n_coeffs': n_coeffs,
                'n_fibers': len(fibers),
                'ply_assignments': ply_assignments_export,
                'em_regions': em_regions,
                'metadata': metadata,
                'fibers': [f.to_dict() for f in fibers]
            }
            
            # Create ply subdirectory with ply index
            # Structure: out_dir/ply/ply{target_ply}/distribution.json
            ply_base_dir = out_dir / "ply"
            ply_base_dir.mkdir(exist_ok=True)
            ply_subdir = ply_base_dir / f"ply{target_ply}"
            ply_subdir.mkdir(exist_ok=True)
            
            json_path = ply_subdir / "distribution.json"
            with open(json_path, 'w') as f:
                json.dump(dist_data, f, indent=2)
            logs.append(f"    Saved: ply/ply{target_ply}/distribution.json ({len(fibers)} fibers)")
            
            # Render with ALL EM region circles
            filename, error = self._render_distribution_plot(
                ply_subdir, "layout.png", fibers, ply_domain_radius, codec, shape_name, n_coeffs,
                ply_assignments=ply_assignments_export, title_prefix=f"Ply {target_ply}",
                custom_ply_colors=custom_ply_colors, circle_label='Domain',
                extra_circles=extra_circles if extra_circles else None
            )
            if error:
                logs.append(f"    Warning: {error}")
            else:
                logs.append(f"    Saved: ply/ply{target_ply}/layout.png")
            
            # Render multi-view plot (close/middle/far)
            mv_filename, mv_error = self._render_multiview_bundle_plot(
                ply_subdir, "multiview.png", fibers, fiber_radius_um,
                ply_domain_radius, codec, shape_name, em_regions, internal_coherence,
                wavelength_nm, material, structure_type='ply',
                ply_assignments=ply_assignments_export, custom_ply_colors=custom_ply_colors
            )
            if mv_error:
                logs.append(f"    Warning: {mv_error}")
            else:
                logs.append(f"    Saved: ply/ply{target_ply}/multiview.png")
        
        logs.append(f"  Exported {len(all_ply_indices)} ply distributions")
        return logs
    
    def _export_yarn_threadsafe(self, out_dir, fibers_data, fiber_radius_um, domain_radius,
                                 wavelets, metadata_base, codec, shape_name, n_coeffs,
                                 custom_ply_colors=None):
        """Thread-safe export of yarn distribution. Returns list of log messages.
        
        Domain radius is pre-computed in the calling function for consistency.
        Note: fibers_data positions are already centered on yarn centroid in 
        _get_fibers_at_location_threaded, so no re-centering is needed here.
        Uses ply_idx from fibers_data for coloring.
        Shows ALL EM regions: Near-field, Fresnel, Fraunhofer, Rayleigh, Coherence zone.
        """
        logs = []
        logs.append("Exporting yarn distribution...")
        
        if not fibers_data:
            logs.append("  Warning: No fibers found for yarn export")
            return logs
        
        logs.append(f"  Fraunhofer domain radius: {domain_radius:.2f} μm")
        
        wavelength_nm = metadata_base.get('wavelength_nm', 380.0)
        material = metadata_base.get('material', 'cotton')
        
        fibers = [geometry.CompactFiber(f['x'], f['y'], f['scale'], f['rotation'], f['wavelets']) 
                  for f in fibers_data]
        
        # Extract ply assignments for coloring
        yarn_ply_assignments = [f.get('ply_idx', -1) for f in fibers_data]
        
        # Log ply distribution
        ply_counts = {}
        for p in yarn_ply_assignments:
            ply_counts[p] = ply_counts.get(p, 0) + 1
        logs.append(f"  Ply distribution: " + 
                   ", ".join([f"{'flyaway' if p == -1 else f'ply{p}'}={c}" 
                             for p, c in sorted(ply_counts.items())]))
        
        # ========================================================================
        # Calculate EM field regions for INDIVIDUAL FIBER (not yarn)
        # The EM regions describe single-fiber scattering physics (BCSDF validity)
        # The yarn domain radius describes the spatial extent of the yarn
        # ========================================================================
        fiber_diameter_um = fiber_radius_um * 2  # Use FIBER diameter for EM regions
        yarn_diameter_um = domain_radius * 2     # Yarn extent (for reference)
        em_regions = {}
        extra_circles = []
        
        # Calculate coherence/coupling zone for multi-fiber interaction
        coupling_radius = optics.calculate_multi_fiber_radius(
            fiber_radius_um=fiber_radius_um,
            shape_name=shape_name,
            wavelength_nm=wavelength_nm,
            material=material,
            n_fibers_target=None
        )
        
        if OPTICS_V2_AVAILABLE:
            try:
                em_regions = optics.calculate_em_regions_for_diameter(
                    diameter_um=fiber_diameter_um,  # Use fiber diameter, not yarn!
                    wavelength_nm=wavelength_nm
                )
                logs.append(f"  EM regions (fiber D={fiber_diameter_um:.1f}μm, λ={wavelength_nm}nm):")
                logs.append(f"    Rayleigh distance: {em_regions['rayleigh_um']:.1f} μm")
                logs.append(f"    Near-field: r < {em_regions['fresnel_inner_um']:.1f} μm")
                logs.append(f"    Fresnel: {em_regions['fresnel_inner_um']:.1f} - {em_regions['fraunhofer_min_um']:.0f} μm")
                logs.append(f"    Fraunhofer: r ≥ {em_regions['fraunhofer_min_um']:.0f} μm")
                logs.append(f"    Coupling zone: {coupling_radius:.1f} μm")
                logs.append(f"  Yarn extent: {yarn_diameter_um:.1f} μm diameter")
                
                # Add ALL regions that fit in the plot
                plot_limit = domain_radius * 15
                
                # Rayleigh distance (purple)
                if em_regions['rayleigh_um'] < plot_limit:
                    extra_circles.append((em_regions['rayleigh_um'], 'Rayleigh', 'purple'))
                
                # Near-field boundary (red)
                if em_regions['fresnel_inner_um'] < plot_limit:
                    extra_circles.append((em_regions['fresnel_inner_um'], 'Near-field', 'red'))
                
                # Fraunhofer boundary (green)
                if em_regions['fraunhofer_min_um'] < plot_limit:
                    extra_circles.append((em_regions['fraunhofer_min_um'], 'Fraunhofer', 'green'))
                
                # Coupling zone (blue) - useful for understanding wave coherence
                if coupling_radius < plot_limit:
                    extra_circles.append((coupling_radius, 'Coupling', 'blue'))
                    
            except Exception as e:
                logs.append(f"  Note: EM regions not available: {e}")
        
        # Calculate internal coherence (within-fiber microstructure)
        internal_coherence = {}
        if OPTICS_V2_AVAILABLE:
            try:
                internal_coherence = optics.calculate_internal_coherence(
                    fiber_radius_um=fiber_radius_um,
                    wavelength_nm=wavelength_nm,
                    material=material,
                    shape_name=shape_name
                )
            except Exception:
                pass
        
        # Add coupling zone, yarn extent, and internal coherence to em_regions
        em_regions['coupling_zone_um'] = float(coupling_radius)
        em_regions['yarn_diameter_um'] = float(yarn_diameter_um)
        em_regions['internal_coherence'] = internal_coherence
        
        metadata = {**metadata_base, "distribution_type": "full_yarn", "num_fibers": len(fibers),
                   "domain_type": "fraunhofer_far_field",
                   "coupling_zone_um": float(coupling_radius)}
        
        dist_data = {
            'shape': shape_name,
            'radius': float(domain_radius),
            'coupling_zone': float(coupling_radius),
            'n_coeffs': n_coeffs,
            'n_fibers': len(fibers),
            'ply_assignments': yarn_ply_assignments,
            'em_regions': em_regions,
            'metadata': metadata,
            'fibers': [f.to_dict() for f in fibers]
        }
        
        # Create yarn subdirectory
        # Structure: out_dir/yarn/distribution.json
        yarn_dir = out_dir / "yarn"
        yarn_dir.mkdir(exist_ok=True)
        
        json_path = yarn_dir / "distribution.json"
        with open(json_path, 'w') as f:
            json.dump(dist_data, f, indent=2)
        logs.append(f"  Saved: yarn/distribution.json ({len(fibers)} fibers)")
        
        # Render with ply coloring and ALL EM region circles
        filename, error = self._render_distribution_plot(
            yarn_dir, "layout.png", fibers, domain_radius, codec, shape_name, n_coeffs,
            ply_assignments=yarn_ply_assignments, title_prefix="Full Yarn Cross-Section",
            custom_ply_colors=custom_ply_colors, circle_label='Domain',
            extra_circles=extra_circles if extra_circles else None
        )
        if error:
            logs.append(f"  Warning: {error}")
        else:
            logs.append(f"  Saved: yarn/layout.png")
        
        # Render multi-view plot (close/middle/far)
        mv_filename, mv_error = self._render_multiview_bundle_plot(
            yarn_dir, "multiview.png", fibers, fiber_radius_um,
            domain_radius, codec, shape_name, em_regions, internal_coherence,
            wavelength_nm, material, structure_type='yarn',
            ply_assignments=yarn_ply_assignments, custom_ply_colors=custom_ply_colors
        )
        if mv_error:
            logs.append(f"  Warning: {mv_error}")
        else:
            logs.append(f"  Saved: yarn/multiview.png")
        
        return logs
    
    def _write_fiber_curves(self, out_dir, fibers_data, suffix=""):
        """Write fiber_curves.txt compatible with simulation solvers.
        Thread-safe - does not access GUI.
        Accepts a suffix for type-specific output files.
        """
        # Format: x y z r (one fiber = two lines with z=-100 and z=100)
        # Coordinates are in micrometers for simulation input
        lines = []
        for f in fibers_data:
            x = f['x']
            y = f['y']
            r = f['r']  # Already in micrometers
            # Two endpoints for each fiber (straight fiber along z)
            lines.append(f"{x:.10g} {y:.10g} -100.0 {r:.10g}")
            lines.append(f"{x:.10g} {y:.10g} 100.0 {r:.10g}")
            lines.append("")  # Empty line separator
        curves_path = out_dir / f"fiber_curves{suffix}.txt"
        with open(curves_path, 'w') as f:
            f.write('\n'.join(lines))

    def _generate_simulation_configs(self, out_dir, dir_name, metadata_base, scan_config, 
                                      material_props_dict, fiber_radius_um, domain_radius,
                                      shape_name, n_coeffs, fiber_length_um):
        """Generate simulation configuration files for VG and BEM/FDFD.
        
        Creates:
        - goniometer_config.json (Virtual Goniometer / OptiX)
        - sim_config.json (BEM/FDFD simulation config - general purpose)
        - gui_config.json (Full GUI state for reproducibility)
        
        Args:
            out_dir: Output directory path
            dir_name: Distribution directory name
            metadata_base: Base metadata dict with material, wavelength, etc.
            scan_config: Dict with scan parameters (wavelengths, angles, etc.)
            material_props_dict: Material properties dict
            fiber_radius_um: Physical fiber radius
            domain_radius: Domain/coherence radius
            shape_name: Fiber cross-section shape name
            n_coeffs: Number of wavelet coefficients
            fiber_length_um: Fiber length for simulation
            
        Returns:
            List of log messages
        """
        logs = []
        logs.append("Generating simulation configuration files...")
        
        # Extract material properties for simulation configs
        material = metadata_base.get('material', 'cotton')
        wavelength_nm = metadata_base.get('wavelength_nm', 550.0)
        
        # Get optical properties from material_props_dict
        cauchy_A = 1.53
        cauchy_B = 0.01
        extinction_k = 1e-4
        roughness_longitudinal = 0.15
        roughness_azimuthal = 0.25
        
        if material_props_dict:
            optical = material_props_dict.get('optical', {})
            cauchy_A = optical.get('cauchy_A', 1.53)
            cauchy_B = optical.get('cauchy_B', 0.01)
            extinction_k = optical.get('n_imaginary', 1e-4)
            roughness_longitudinal = optical.get('roughness_longitudinal', 0.15)
            roughness_azimuthal = optical.get('roughness_azimuthal', 0.25)
        
        # ==================================================================
        # Virtual Goniometer Config (OptiX-based ray tracing)
        # ==================================================================
        vg_config = {
            "$schema": "./goniometer_config.schema.json",
            
            "output": {
                "base_name": dir_name,
                "output_dir": "results",
                "auto_subdir": True,
                "save_plots": True,
                "plot_script": "scripts/plot_scattering.py"
            },
            
            "paths": {
                # Paths are relative to this config file's directory
                "distribution_single_json": "distribution_single.json",
                "distribution_multi_json": "distribution_multi.json",
                "curves_txt": "",
                "sim_multi": True
            },
            
            "geometry": {
                "fiber_length_um": float(fiber_length_um),
                "decode_resolution": 256,
                "mesh_slices_z": 16,
                "use_caps": True
            },
            
            "materials": {
                "ext_ior": 1.0,
                "ior_source": "cauchy",
                "cauchy_A": float(cauchy_A),
                "cauchy_B": float(cauchy_B),
                "extinction_k": float(extinction_k),
                "constant_n": float(cauchy_A),  # Fallback
                "roughness": {
                    "enabled": True,
                    "type": "beckmann",
                    "longitudinal_roughness": float(roughness_longitudinal),
                    "azimuthal_roughness": float(roughness_azimuthal),
                    "eccentricity": 0.85,
                    "scale_shift": 2.0
                }
            },
            
            "scan": {
                "wavelengths_nm": scan_config.get('wavelengths_nm', [400, 550, 700]),
                "theta_i_deg": {
                    "start": scan_config.get('theta_i_start', 0),
                    "end": scan_config.get('theta_i_end', 85),
                    "step": scan_config.get('theta_i_step', 5)
                },
                "phi_i_deg": {
                    "start": scan_config.get('phi_i_start', 0),
                    "end": scan_config.get('phi_i_end', 180),
                    "step": scan_config.get('phi_i_step', 5)
                },
                "alpha_deg": scan_config.get('alpha_deg', [0, 90]),
                "theta_o_deg": {
                    "start": scan_config.get('theta_o_start', -90),
                    "end": scan_config.get('theta_o_end', 90),
                    "step": scan_config.get('theta_o_step', 1)
                },
                "phi_o_deg": {
                    "start": scan_config.get('phi_o_start', 0),
                    "end": scan_config.get('phi_o_end', 360),
                    "step": scan_config.get('phi_o_step', 1)
                }
            },
            
            "integrator": {
                "spp": scan_config.get('spp', 4096),
                "batch_size": 1024,
                "seed": 1337,
                "max_bounces": scan_config.get('max_bounces', 8)
            },
            
            "detector": {
                "mode": "farfield",
                "radius_um": float(domain_radius * 1.5),
                "acceptance_mode": "fixed",
                "acceptance_angle_deg": 1.0
            }
        }
        
        vg_path = out_dir / "goniometer_config.json"
        with open(vg_path, 'w') as f:
            json.dump(vg_config, f, indent=2)
        logs.append(f"  Saved: goniometer_config.json (Virtual Goniometer)")
        
        # ==================================================================
        # Simulation Config (BEM, FDFD, and other wave simulations)
        # ==================================================================
        sim_config = {
            "_comment": "Simulation Configuration (BEM/FDFD) - generated by Procedural Yarn GUI",
            "_version": "2.1",
            
            "session": {
                "data_root": "data",
                "resume": False
            },
            
            "paths": {
                "distribution_dir": str(out_dir.name) if hasattr(out_dir, 'name') else dir_name,
                "distribution_single": "distribution_single.json",
                "distribution_multi": "distribution_multi.json",
                "results_dir": "results"
            },
            
            "wavelet": {
                "shape_name": shape_name,
                "n_coeffs": n_coeffs,
                "decode_resolution": 128
            },
            
            "geometry": {
                "radius_um": float(fiber_radius_um),
                "fiber_length_um": float(fiber_length_um),
                "layout_mode": "from_json",  # Load from distribution file
                "packing_domain_radius_um": float(domain_radius)
            },
            
            "material": {
                "ior_ext": 1.0,
                "ior_source": "cauchy",
                "cauchy_A": float(cauchy_A),
                "cauchy_B": float(cauchy_B),
                "extinction_coeff": float(extinction_k),
                "beta_r_deg": 8.0,
                "beta_tt_deg": 4.0,
                "beta_trt_deg": 12.0,
                "weight_r": 0.35,
                "weight_tt": 0.45,
                "weight_trt": 0.20,
                "scale_tilt_deg": 0.0
            },
            
            "bem": {
                "wavelengths_nm": scan_config.get('wavelengths_nm', [400, 550, 700]),
                "alpha_deg": scan_config.get('alpha_deg', [0, 90]),
                
                # Multi/Ply/Yarn scan settings (lower resolution for multi-fiber)
                "theta_i_deg": {
                    "start": scan_config.get('theta_i_start', 0),
                    "end": scan_config.get('theta_i_end', 85),
                    "step": scan_config.get('theta_i_step', 5)
                },
                "phi_i_deg": {
                    "start": scan_config.get('phi_i_start', 0),
                    "end": scan_config.get('phi_i_end', 180),
                    "step": scan_config.get('phi_i_step', 5)
                },
                "theta_o_deg": {
                    "start": scan_config.get('theta_o_start', -90),
                    "end": scan_config.get('theta_o_end', 90),
                    "step": scan_config.get('theta_o_step', 1)
                },
                "phi_o_deg": {
                    "start": scan_config.get('phi_o_start', 0),
                    "end": scan_config.get('phi_o_end', 360),
                    "step": scan_config.get('phi_o_step', 1)
                },
                
                # Single fiber high-resolution scan settings
                "single_wavelengths_nm": {
                    "start": scan_config.get('single_wl_start', 400),
                    "end": scan_config.get('single_wl_end', 700),
                    "step": scan_config.get('single_wl_step', 25)
                },
                "single_theta_i_deg": {
                    "start": scan_config.get('single_theta_i_start', 0),
                    "end": scan_config.get('single_theta_i_end', 90),
                    "step": scan_config.get('single_theta_i_step', 2)
                },
                "single_phi_i_deg": {
                    "start": scan_config.get('single_phi_i_start', 0),
                    "end": scan_config.get('single_phi_i_end', 180),
                    "step": scan_config.get('single_phi_i_step', 5)
                },
                "single_theta_o_deg": {
                    "start": scan_config.get('single_theta_o_start', -90),
                    "end": scan_config.get('single_theta_o_end', 90),
                    "step": scan_config.get('single_theta_o_step', 1)
                },
                "single_phi_o_deg": {
                    "start": scan_config.get('single_phi_o_start', 0),
                    "end": scan_config.get('single_phi_o_end', 360),
                    "step": scan_config.get('single_phi_o_step', 1)
                },
                
                "alpha_tm": 0.0,
                "alpha_te": 90.0,
                "n_nodes": 200,
                "n_farfield": 360,
                "fraunhofer_margin": 1.25,
                "grazing_angle_threshold": 1.0,
                "single_sym_x": scan_config.get('sym_single_x', True),
                "single_sym_y": scan_config.get('sym_single_y', True),
                "single_sym_z": scan_config.get('sym_single_z', True),
                "single_sym_uniform_phi": scan_config.get('sym_single_uniform_phi', False),
                "multi_sym_x": scan_config.get('sym_multi_x', False),
                "multi_sym_y": scan_config.get('sym_multi_y', False),
                "multi_sym_z": scan_config.get('sym_multi_z', True),
                "multi_sym_uniform_phi": scan_config.get('sym_multi_uniform_phi', False),
                # GPU Memory Management
                "gpu_max_memory_fraction": scan_config.get('gpu_max_memory_pct', 85.0) / 100.0,
                "gpu_memory_buffer_mb": scan_config.get('gpu_memory_buffer_mb', 512)
            },
            
            "render": {
                "res_x": 1500,
                "res_y": 1500,
                "spp": scan_config.get('spp', 4096),
                "max_depth": 32,
                # GPU Memory Management
                "gpu_max_memory_fraction": scan_config.get('gpu_max_memory_pct', 85.0) / 100.0,
                "gpu_memory_buffer_mb": scan_config.get('gpu_memory_buffer_mb', 512)
            },
            
            "debug": {
                "enable_plots": True,
                "wls_plot": self._parse_comma_list(self.debug_wavelengths.get(), [400.0, 550.0, 700.0]),
                "phis_plot": self._parse_comma_list(self.debug_phis.get(), [0.0, 45.0, 90.0]),
                "thetas_plot": self._parse_comma_list(self.debug_thetas.get(), [0.0, 45.0, 90.0]),
                "save_intermediate": False
            }
        }
        
        sim_config_path = out_dir / "sim_config.json"
        with open(sim_config_path, 'w') as f:
            json.dump(sim_config, f, indent=2)
        logs.append(f"  Saved: sim_config.json (BEM/FDFD simulation)")
        
        # ==================================================================
        # GUI Config (Full state for reproducibility)
        # ==================================================================
        gui_config = {
            "_comment": "Full GUI configuration snapshot - for reproducibility",
            "_generated": datetime.now().isoformat(),
            
            "metadata": metadata_base,
            "material_properties": material_props_dict,
            "scan_config": scan_config,
            
            "geometry": {
                "shape_name": shape_name,
                "n_coeffs": n_coeffs,
                "fiber_radius_um": float(fiber_radius_um),
                "domain_radius_um": float(domain_radius),
                "fiber_length_um": float(fiber_length_um)
            }
        }
        
        gui_path = out_dir / "gui_config.json"
        with open(gui_path, 'w') as f:
            json.dump(gui_config, f, indent=2)
        logs.append(f"  Saved: gui_config.json (GUI state snapshot)")
        
        return logs

    def _generate_debug_angles(self, start: float, end: float, target_count: int = 5) -> list:
        """Generate debug plot angles spanning the range with nice round values.
        
        Always includes start and end, with intermediate values spread evenly.
        Prefers round numbers (0, 10, 30, 45, 60, 90, etc.)
        
        Args:
            start: Start angle in degrees
            end: End angle in degrees  
            target_count: Approximate number of angles to generate
            
        Returns:
            List of debug angles including start and end
        """
        if target_count <= 2:
            return sorted(set([int(start), int(end)]))
        
        # Generate evenly spaced values
        step = (end - start) / (target_count - 1)
        angles = set([int(start), int(end)])  # Always include endpoints
        
        # Add intermediate values, snapping to nice round numbers
        nice_values = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90]
        for i in range(1, target_count - 1):
            target = start + i * step
            # Find nearest nice value within range
            closest = min(nice_values, key=lambda x: abs(x - target))
            if start <= closest <= end:
                angles.add(closest)
            else:
                angles.add(int(round(target)))  # Use raw value if no nice match
        
        return sorted(list(angles))

    def _parse_comma_list(self, value_str: str, default: list) -> list:
        """Parse comma-separated string into list of floats.
        
        Args:
            value_str: Comma-separated values (e.g., "400, 550, 700")
            default: Default list to return on parse error
            
        Returns:
            List of float values
        """
        try:
            return [float(x.strip()) for x in value_str.split(',') if x.strip()]
        except (ValueError, AttributeError):
            return default

    def _update_scan_ranges(self):
        """Update the displayed scan range text based on symmetry settings."""
        if not hasattr(self, 'sym_single_x'): return
        
        s_z = self.sym_single_z.get()
        s_x = self.sym_single_x.get()
        s_y = self.sym_single_y.get()
        s_u = self.sym_single_uniform_phi.get()
        
        m_z = self.sym_multi_z.get()
        m_x = self.sym_multi_x.get()
        m_y = self.sym_multi_y.get()
        m_u = self.sym_multi_uniform_phi.get()

        # Simple feedback string
        s_theta = "S:θ[0,90]" if s_z else "S:θ[-90,90]"
        m_theta = "M:θ[0,90]" if m_z else "M:θ[-90,90]"
        
        # Phi ranges based on symmetry
        if s_u:
            phi_s = "1φ→all"  # Uniform azimuthal
        elif s_x and s_y:
            phi_s = "90→4Q"  # Quadrant mirroring
        elif s_x or s_y:
            phi_s = "180→2H"  # Hemisphere mirroring
        else:
            phi_s = "360"
        
        if m_u:
            phi_m = "1φ→all"
        elif m_x and m_y:
            phi_m = "90→4Q"
        elif m_x or m_y:
            phi_m = "180→2H"
        else:
            phi_m = "360"

        txt = f"{s_theta},φ[{phi_s}] | {m_theta},φ[{phi_m}]"
        
        if hasattr(self, 'lbl_sym_range'):
            self.lbl_sym_range.configure(text=txt)

    def _collect_scan_config(self):
        """Collect scan configuration from UI variables.
        Must be called from main thread.
        
        Returns:
            Dict with all scan parameters
        """
        # Generate wavelengths from start/end/step
        wl_start = self.scan_wl_start.get()
        wl_end = self.scan_wl_end.get()
        wl_step = self.scan_wl_step.get()
        if wl_step > 0:
            wavelengths = list(np.arange(wl_start, wl_end + wl_step * 0.5, wl_step))
        else:
            wavelengths = [wl_start]
        
        # Parse polarization angles from comma-separated string
        alpha_str = self.scan_alpha_deg.get().strip()
        try:
            alpha_deg = [float(a.strip()) for a in alpha_str.split(',') if a.strip()]
        except ValueError:
            alpha_deg = [0, 90]
        
        return {
            'wavelengths_nm': wavelengths,
            'wl_start': wl_start,
            'wl_end': wl_end,
            'wl_step': wl_step,
            'theta_i_start': self.scan_theta_i_start.get(),
            'theta_i_end': self.scan_theta_i_end.get(),
            'theta_i_step': self.scan_theta_i_step.get(),
            'phi_i_start': self.scan_phi_i_start.get(),
            'phi_i_end': self.scan_phi_i_end.get(),
            'phi_i_step': self.scan_phi_i_step.get(),
            'theta_o_start': self.scan_theta_o_start.get(),
            'theta_o_end': self.scan_theta_o_end.get(),
            'theta_o_step': self.scan_theta_o_step.get(),
            'phi_o_start': self.scan_phi_o_start.get(),
            'phi_o_end': self.scan_phi_o_end.get(),
            'phi_o_step': self.scan_phi_o_step.get(),
            'alpha_deg': alpha_deg,
            'spp': self.sim_spp.get(),
            'max_bounces': self.sim_max_bounces.get(),
            'fiber_length_um': self.fiber_length_um.get(),
            # GPU Memory Management
            'gpu_max_memory_pct': self.gpu_max_memory_pct.get(),
            'gpu_memory_buffer_mb': self.gpu_memory_buffer_mb.get(),
            # Symmetry
            'sym_single_x': self.sym_single_x.get(),
            'sym_single_y': self.sym_single_y.get(),
            'sym_single_z': self.sym_single_z.get(),
            'sym_single_uniform_phi': self.sym_single_uniform_phi.get(),
            'sym_multi_x': self.sym_multi_x.get(),
            'sym_multi_y': self.sym_multi_y.get(),
            'sym_multi_z': self.sym_multi_z.get(),
            'sym_multi_uniform_phi': self.sym_multi_uniform_phi.get(),
            # Single fiber high-resolution settings
            'single_wl_start': self.single_wl_start.get(),
            'single_wl_end': self.single_wl_end.get(),
            'single_wl_step': self.single_wl_step.get(),
            'single_theta_i_start': self.single_theta_i_start.get(),
            'single_theta_i_end': self.single_theta_i_end.get(),
            'single_theta_i_step': self.single_theta_i_step.get(),
            'single_phi_i_start': self.single_phi_i_start.get(),
            'single_phi_i_end': self.single_phi_i_end.get(),
            'single_phi_i_step': self.single_phi_i_step.get(),
            'single_theta_o_start': self.single_theta_o_start.get(),
            'single_theta_o_end': self.single_theta_o_end.get(),
            'single_theta_o_step': self.single_theta_o_step.get(),
            'single_phi_o_start': self.single_phi_o_start.get(),
            'single_phi_o_end': self.single_phi_o_end.get(),
            'single_phi_o_step': self.single_phi_o_step.get(),
        }

    def relax_positions(self, fibers_data, iterations=100, gap=0.0, compression=0.0):
        # fibers_data: list of (x, y, radius)
        n = len(fibers_data)
        if n == 0: return np.array([]).reshape(0, 2)
        
        pos = np.array([[f[0], f[1]] for f in fibers_data], dtype=np.float64)
        radii = np.array([f[2] for f in fibers_data], dtype=np.float64)
        
        # Store original center of mass - we will preserve this throughout
        original_com = np.mean(pos, axis=0).copy()

        # Simple iterative solver
        for _ in range(iterations):
            # Calculate current center for compression force
            current_center = np.mean(pos, axis=0)
            
            # Apply compression force (towards current center)
            if compression > 0:
                vec = current_center - pos
                pos += vec * (compression * 0.01)

            max_overlap = 0.0
            
            for i in range(n):
                for j in range(i + 1, n):
                    dx = pos[i, 0] - pos[j, 0]
                    dy = pos[i, 1] - pos[j, 1]
                    d2 = dx*dx + dy*dy
                    min_dist = radii[i] + radii[j] + gap
                    min_dist_sq = min_dist * min_dist
                    
                    if d2 < min_dist_sq:
                        d = np.sqrt(d2)
                        if d < 1e-6:
                            # Coincident
                            angle = np.random.uniform(0, 2*np.pi)
                            nx, ny = np.cos(angle), np.sin(angle)
                            pen = min_dist
                        else:
                            nx, ny = dx/d, dy/d
                            pen = min_dist - d
                        
                        max_overlap = max(max_overlap, pen)
                        
                        # Move apart (symmetric push preserves COM)
                        factor = 0.5 * pen * 1.001
                        
                        pos[i, 0] += nx * factor
                        pos[i, 1] += ny * factor
                        pos[j, 0] -= nx * factor
                        pos[j, 1] -= ny * factor
            
            # CRITICAL: Restore original COM after each iteration
            # This ensures relaxation doesn't drift the fiber distribution
            current_com = np.mean(pos, axis=0)
            drift = original_com - current_com
            pos += drift
            
            if max_overlap < 0.01 and compression <= 0: # micron tolerance, only break if no compression active
                break
                
        return pos

    def collect(self) -> dict:
        """Collect Wavelet tab settings for saving - comprehensive version."""
        return {
            # Basic settings
            "location_cm": _get_var_float(self.location_cm),
            "material": self.fiber_material.get(),
            "fiber_shape": self.shape_name.get(),
            "shape_params": self._collect_shape_params_string(),
            "wavelength_nm": _get_var_float(self.wavelength_nm),
            "n_coeffs": _get_var_int(self.n_coeffs),
            "resolution": _get_var_int(self.resolution),
            "relax": self.relax.get(),
            "merge_overlaps": self.merge_overlaps.get(),
            "relax_iters": _get_var_int(self.relax_iters),
            "relax_gap": _get_var_float(self.relax_gap),
            "compression": _get_var_float(self.compression),
            "placement": self.placement.get(),
            "placement_angle": _get_var_float(self.placement_angle),
            "coherence_radius": self.coherence_radius.get(),
            # Optical properties
            "n_parallel": _get_var_float(self.n_parallel),
            "n_perpendicular": _get_var_float(self.n_perpendicular),
            "n_imaginary": _get_var_float(self.n_imaginary),
            "cauchy_A": _get_var_float(self.cauchy_A),
            "cauchy_B": _get_var_float(self.cauchy_B),
            "cauchy_C": _get_var_float(self.cauchy_C),
            "roughness_longitudinal": _get_var_float(self.roughness_longitudinal),
            "roughness_azimuthal": _get_var_float(self.roughness_azimuthal),
            "roughness_rms_nm": _get_var_float(self.roughness_rms_nm),
            "subsurface_scattering": _get_var_float(self.subsurface_scattering),
            "anisotropy_g": _get_var_float(self.anisotropy_g),
            # Dye properties
            "dye_type": self.dye_type.get(),
            "dye_concentration": _get_var_float(self.dye_concentration),
            "dye_depth_of_shade": _get_var_float(self.dye_depth_of_shade),
            "dye_extinction": _get_var_float(self.dye_extinction),
            "dye_peak_wavelength": _get_var_float(self.dye_peak_wavelength),
            "dye_bandwidth": _get_var_float(self.dye_bandwidth),
            "dye_absorption_rgb": [
                _get_var_float(self.dye_absorption_r),
                _get_var_float(self.dye_absorption_g),
                _get_var_float(self.dye_absorption_b),
            ],
            "dye_penetration_depth": _get_var_float(self.dye_penetration_depth),
            # Coating properties
            "coating_type": self.coating_type.get(),
            "coating_thickness": _get_var_float(self.coating_thickness),
            "coating_ior": _get_var_float(self.coating_ior),
            "coating_ior_imaginary": _get_var_float(self.coating_ior_imaginary),
            "coating_roughness_nm": _get_var_float(self.coating_roughness_nm),
            "coating_coverage": _get_var_float(self.coating_coverage),
            # Surface microstructure properties
            "scale_pattern": self.scale_pattern.get(),
            "scale_margin": self.scale_margin.get(),
            "scale_distance": self.scale_distance.get(),
            "scale_height_um": _get_var_float(self.scale_height_um),
            "scale_length_um": _get_var_float(self.scale_length_um),
            "scale_angle_deg": _get_var_float(self.scale_angle_deg),
            "scale_overlap_percent": _get_var_float(self.scale_overlap_percent),
            "surface_roughness_rms_nm": _get_var_float(self.surface_roughness_rms_nm),
            "surface_roughness_ra_nm": _get_var_float(self.surface_roughness_ra_nm),
            "surface_roughness_rz_nm": _get_var_float(self.surface_roughness_rz_nm),
            "surface_roughness_rsk": _get_var_float(self.surface_roughness_rsk),
            "surface_roughness_rku": _get_var_float(self.surface_roughness_rku),
            "correlation_length_um": _get_var_float(self.correlation_length_um),
            "fractal_dimension": _get_var_float(self.fractal_dimension),
            "psd_amplitude": _get_var_float(self.psd_amplitude),
            "psd_exponent": _get_var_float(self.psd_exponent),
            # Internal structure
            "enable_voids": self.enable_voids.get(),
            "void_medium_ior": _get_var_float(self.void_medium_ior),
            "enable_custom_layers": self.enable_custom_layers.get(),
            "layer_definitions": self.layer_definitions,
            # Physical properties
            "fiber_density": _get_var_float(self.fiber_density),
            "fiber_diameter_um": _get_var_float(self.fiber_diameter_um),
            # Ply colors
            "use_custom_ply_colors": self.use_custom_ply_colors.get(),
            "ply_colors": [c.get() for c in self.ply_colors],
            "flyaway_color": self.flyaway_color.get(),
            # Export settings
            "export_dir_name": self.export_dir_name.get(),
            "export_base_path": self.export_base_path.get(),
            "export_single": self.export_single.get(),
            "export_multi": self.export_multi.get(),
            "export_ply": self.export_ply.get(),
            "export_yarn": self.export_yarn.get(),
            # Multi-bundle export settings (new list-based format)
            "bundle_list": self.bundle_list,  # List of bundle config dicts
            # Legacy settings for backward compatibility
            "multi_bundle_count": _get_var_int(self.multi_bundle_count),
            "multi_bundle_mode": self.multi_bundle_mode.get(),
            "stat_fiber_count_min": _get_var_int(self.stat_fiber_count_min),
            "stat_fiber_count_max": _get_var_int(self.stat_fiber_count_max),
            "stat_packing_density_min": _get_var_float(self.stat_packing_density_min),
            "stat_packing_density_max": _get_var_float(self.stat_packing_density_max),
            "stat_include_rotation_var": self.stat_include_rotation_var.get(),
            "stat_rotation_std_deg": _get_var_float(self.stat_rotation_std_deg),
            # Simulation scan config
            "scan_wl_start": _get_var_float(self.scan_wl_start),
            "scan_wl_end": _get_var_float(self.scan_wl_end),
            "scan_wl_step": _get_var_float(self.scan_wl_step),
            "scan_theta_i_start": _get_var_float(self.scan_theta_i_start),
            "scan_theta_i_end": _get_var_float(self.scan_theta_i_end),
            "scan_theta_i_step": _get_var_float(self.scan_theta_i_step),
            "scan_phi_i_start": _get_var_float(self.scan_phi_i_start),
            "scan_phi_i_end": _get_var_float(self.scan_phi_i_end),
            "scan_phi_i_step": _get_var_float(self.scan_phi_i_step),
            "scan_theta_o_start": _get_var_float(self.scan_theta_o_start),
            "scan_theta_o_end": _get_var_float(self.scan_theta_o_end),
            "scan_theta_o_step": _get_var_float(self.scan_theta_o_step),
            "scan_phi_o_start": _get_var_float(self.scan_phi_o_start),
            "scan_phi_o_end": _get_var_float(self.scan_phi_o_end),
            "scan_phi_o_step": _get_var_float(self.scan_phi_o_step),
            "scan_alpha_deg": self.scan_alpha_deg.get(),
            
            # Symmetry settings
            "sym_single_x": self.sym_single_x.get(),
            "sym_single_y": self.sym_single_y.get(),
            "sym_single_z": self.sym_single_z.get(),
            "sym_single_uniform_phi": self.sym_single_uniform_phi.get(),
            "sym_multi_x": self.sym_multi_x.get(),
            "sym_multi_y": self.sym_multi_y.get(),
            "sym_multi_z": self.sym_multi_z.get(),
            "sym_multi_uniform_phi": self.sym_multi_uniform_phi.get(),
            
            "sim_spp": _get_var_int(self.sim_spp),
            "sim_max_bounces": _get_var_int(self.sim_max_bounces),
            "fiber_length_um": _get_var_float(self.fiber_length_um),
            
            # GPU Memory Management
            "gpu_max_memory_pct": _get_var_float(self.gpu_max_memory_pct),
            "gpu_memory_buffer_mb": _get_var_int(self.gpu_memory_buffer_mb),
            
            # Single fiber high-resolution scan settings
            "single_wl_start": _get_var_float(self.single_wl_start),
            "single_wl_end": _get_var_float(self.single_wl_end),
            "single_wl_step": _get_var_float(self.single_wl_step),
            "single_theta_i_start": _get_var_float(self.single_theta_i_start),
            "single_theta_i_end": _get_var_float(self.single_theta_i_end),
            "single_theta_i_step": _get_var_float(self.single_theta_i_step),
            "single_phi_i_start": _get_var_float(self.single_phi_i_start),
            "single_phi_i_end": _get_var_float(self.single_phi_i_end),
            "single_phi_i_step": _get_var_float(self.single_phi_i_step),
            "single_theta_o_start": _get_var_float(self.single_theta_o_start),
            "single_theta_o_end": _get_var_float(self.single_theta_o_end),
            "single_theta_o_step": _get_var_float(self.single_theta_o_step),
            "single_phi_o_start": _get_var_float(self.single_phi_o_start),
            "single_phi_o_end": _get_var_float(self.single_phi_o_end),
            "single_phi_o_step": _get_var_float(self.single_phi_o_step),
            
            # Debug plot settings
            "debug_wavelengths": self.debug_wavelengths.get(),
            "debug_phis": self.debug_phis.get(),
            "debug_thetas": self.debug_thetas.get(),
        }

    def apply(self, cfg: dict):
        """Apply Wavelet tab settings from config - comprehensive version."""
        if not isinstance(cfg, dict):
            return
        # Basic settings
        if "location_cm" in cfg:
            self.location_cm.set(cfg["location_cm"])
        if "material" in cfg:
            self.fiber_material.set(cfg["material"])
        if "fiber_shape" in cfg:
            self.shape_name.set(cfg["fiber_shape"])
            self._rebuild_shape_params()  # Rebuild GUI for new shape
        if "shape_params" in cfg:
            # Parse shape_params string and populate individual fields
            self._apply_shape_params_string(cfg["shape_params"])
        if "wavelength_nm" in cfg:
            self.wavelength_nm.set(cfg["wavelength_nm"])
        if "n_coeffs" in cfg:
            self.n_coeffs.set(cfg["n_coeffs"])
        if "resolution" in cfg:
            self.resolution.set(cfg["resolution"])
        if "relax" in cfg:
            self.relax.set(cfg["relax"])
        if "merge_overlaps" in cfg:
            self.merge_overlaps.set(cfg["merge_overlaps"])
        if "relax_iters" in cfg:
            self.relax_iters.set(cfg["relax_iters"])
        if "relax_gap" in cfg:
            self.relax_gap.set(cfg["relax_gap"])
        if "compression" in cfg:
            self.compression.set(cfg["compression"])
        if "placement" in cfg:
            self.placement.set(cfg["placement"])
        if "placement_angle" in cfg:
            self.placement_angle.set(cfg["placement_angle"])
        if "coherence_radius" in cfg:
            self.coherence_radius.set(cfg["coherence_radius"])
        # Optical properties
        if "n_parallel" in cfg:
            self.n_parallel.set(cfg["n_parallel"])
        if "n_perpendicular" in cfg:
            self.n_perpendicular.set(cfg["n_perpendicular"])
        if "n_imaginary" in cfg:
            self.n_imaginary.set(cfg["n_imaginary"])
        if "cauchy_A" in cfg:
            self.cauchy_A.set(cfg["cauchy_A"])
        if "cauchy_B" in cfg:
            self.cauchy_B.set(cfg["cauchy_B"])
        if "cauchy_C" in cfg:
            self.cauchy_C.set(cfg["cauchy_C"])
        if "roughness_longitudinal" in cfg:
            self.roughness_longitudinal.set(cfg["roughness_longitudinal"])
        if "roughness_azimuthal" in cfg:
            self.roughness_azimuthal.set(cfg["roughness_azimuthal"])
        if "roughness_rms_nm" in cfg:
            self.roughness_rms_nm.set(cfg["roughness_rms_nm"])
        if "subsurface_scattering" in cfg:
            self.subsurface_scattering.set(cfg["subsurface_scattering"])
        if "anisotropy_g" in cfg:
            self.anisotropy_g.set(cfg["anisotropy_g"])
        # Dye properties
        if "dye_type" in cfg:
            self.dye_type.set(cfg["dye_type"])
        if "dye_concentration" in cfg:
            self.dye_concentration.set(cfg["dye_concentration"])
        if "dye_depth_of_shade" in cfg:
            self.dye_depth_of_shade.set(cfg["dye_depth_of_shade"])
        if "dye_extinction" in cfg:
            self.dye_extinction.set(cfg["dye_extinction"])
        if "dye_peak_wavelength" in cfg:
            self.dye_peak_wavelength.set(cfg["dye_peak_wavelength"])
        if "dye_bandwidth" in cfg:
            self.dye_bandwidth.set(cfg["dye_bandwidth"])
        if "dye_absorption_rgb" in cfg:
            rgb = cfg["dye_absorption_rgb"]
            if len(rgb) >= 3:
                self.dye_absorption_r.set(rgb[0])
                self.dye_absorption_g.set(rgb[1])
                self.dye_absorption_b.set(rgb[2])
        if "dye_penetration_depth" in cfg:
            self.dye_penetration_depth.set(cfg["dye_penetration_depth"])
        # Coating properties
        if "coating_type" in cfg:
            self.coating_type.set(cfg["coating_type"])
        if "coating_thickness" in cfg:
            self.coating_thickness.set(cfg["coating_thickness"])
        if "coating_ior" in cfg:
            self.coating_ior.set(cfg["coating_ior"])
        if "coating_ior_imaginary" in cfg:
            self.coating_ior_imaginary.set(cfg["coating_ior_imaginary"])
        if "coating_roughness_nm" in cfg:
            self.coating_roughness_nm.set(cfg["coating_roughness_nm"])
        if "coating_coverage" in cfg:
            self.coating_coverage.set(cfg["coating_coverage"])
        # Surface microstructure properties
        if "scale_pattern" in cfg:
            self.scale_pattern.set(cfg["scale_pattern"])
        if "scale_margin" in cfg:
            self.scale_margin.set(cfg["scale_margin"])
        if "scale_distance" in cfg:
            self.scale_distance.set(cfg["scale_distance"])
        if "scale_height_um" in cfg:
            self.scale_height_um.set(cfg["scale_height_um"])
        if "scale_length_um" in cfg:
            self.scale_length_um.set(cfg["scale_length_um"])
        if "scale_angle_deg" in cfg:
            self.scale_angle_deg.set(cfg["scale_angle_deg"])
        if "scale_overlap_percent" in cfg:
            self.scale_overlap_percent.set(cfg["scale_overlap_percent"])
        if "surface_roughness_rms_nm" in cfg:
            self.surface_roughness_rms_nm.set(cfg["surface_roughness_rms_nm"])
        if "surface_roughness_ra_nm" in cfg:
            self.surface_roughness_ra_nm.set(cfg["surface_roughness_ra_nm"])
        if "surface_roughness_rz_nm" in cfg:
            self.surface_roughness_rz_nm.set(cfg["surface_roughness_rz_nm"])
        if "surface_roughness_rsk" in cfg:
            self.surface_roughness_rsk.set(cfg["surface_roughness_rsk"])
        if "surface_roughness_rku" in cfg:
            self.surface_roughness_rku.set(cfg["surface_roughness_rku"])
        if "correlation_length_um" in cfg:
            self.correlation_length_um.set(cfg["correlation_length_um"])
        if "fractal_dimension" in cfg:
            self.fractal_dimension.set(cfg["fractal_dimension"])
        if "psd_amplitude" in cfg:
            self.psd_amplitude.set(cfg["psd_amplitude"])
        if "psd_exponent" in cfg:
            self.psd_exponent.set(cfg["psd_exponent"])
        # Internal structure
        if "enable_voids" in cfg:
            self.enable_voids.set(cfg["enable_voids"])
        if "void_medium_ior" in cfg:
            self.void_medium_ior.set(cfg["void_medium_ior"])
        if "enable_custom_layers" in cfg:
            self.enable_custom_layers.set(cfg["enable_custom_layers"])
        if "layer_definitions" in cfg:
            self.layer_definitions = cfg["layer_definitions"]
            self.layer_count.set(len(self.layer_definitions))
        # Physical properties
        if "fiber_density" in cfg:
            self.fiber_density.set(cfg["fiber_density"])
        if "fiber_diameter_um" in cfg:
            self.fiber_diameter_um.set(cfg["fiber_diameter_um"])
        # Ply color settings
        if "use_custom_ply_colors" in cfg:
            self.use_custom_ply_colors.set(cfg["use_custom_ply_colors"])
            self._on_color_enable_changed()
        if "ply_colors" in cfg:
            for i, color in enumerate(cfg["ply_colors"][:6]):
                self.ply_colors[i].set(color)
                if i < len(self.color_buttons):
                    self.color_buttons[i].config(bg=color)
        if "flyaway_color" in cfg:
            self.flyaway_color.set(cfg["flyaway_color"])
            self.flyaway_btn.config(bg=cfg["flyaway_color"])
        # Export settings
        if "export_dir_name" in cfg:
            self.export_dir_name.set(cfg["export_dir_name"])
        if "export_base_path" in cfg:
            # Migrate old "Simulation Inputs" path to "sim_io"
            old_path = cfg["export_base_path"]
            if "Simulation Inputs" in old_path:
                new_path = old_path.replace("Simulation Inputs", "sim_io")
                self.export_base_path.set(new_path)
            else:
                self.export_base_path.set(old_path)
        if "export_single" in cfg:
            self.export_single.set(cfg["export_single"])
        if "export_multi" in cfg:
            self.export_multi.set(cfg["export_multi"])
        if "export_ply" in cfg:
            self.export_ply.set(cfg["export_ply"])
        if "export_yarn" in cfg:
            self.export_yarn.set(cfg["export_yarn"])
        # Multi-bundle export settings (new list-based format)
        if "bundle_list" in cfg and cfg["bundle_list"]:
            self.bundle_list = cfg["bundle_list"]
            if hasattr(self, '_rebuild_bundle_rows'):
                self._rebuild_bundle_rows()
        # Legacy multi-bundle settings (backward compatibility)
        elif "multi_bundle_count" in cfg:
            self.multi_bundle_count.set(cfg["multi_bundle_count"])
        if "multi_bundle_mode" in cfg:
            self.multi_bundle_mode.set(cfg["multi_bundle_mode"])
        if "stat_fiber_count_min" in cfg:
            self.stat_fiber_count_min.set(cfg["stat_fiber_count_min"])
        if "stat_fiber_count_max" in cfg:
            self.stat_fiber_count_max.set(cfg["stat_fiber_count_max"])
        if "stat_packing_density_min" in cfg:
            self.stat_packing_density_min.set(cfg["stat_packing_density_min"])
        if "stat_packing_density_max" in cfg:
            self.stat_packing_density_max.set(cfg["stat_packing_density_max"])
        if "stat_include_rotation_var" in cfg:
            self.stat_include_rotation_var.set(cfg["stat_include_rotation_var"])
        if "stat_rotation_std_deg" in cfg:
            self.stat_rotation_std_deg.set(cfg["stat_rotation_std_deg"])
        # Simulation scan config
        if "scan_wl_start" in cfg:
            self.scan_wl_start.set(cfg["scan_wl_start"])
        if "scan_wl_end" in cfg:
            self.scan_wl_end.set(cfg["scan_wl_end"])
        if "scan_wl_step" in cfg:
            self.scan_wl_step.set(cfg["scan_wl_step"])
        if "scan_theta_i_start" in cfg:
            self.scan_theta_i_start.set(cfg["scan_theta_i_start"])
        if "scan_theta_i_end" in cfg:
            self.scan_theta_i_end.set(cfg["scan_theta_i_end"])
        if "scan_theta_i_step" in cfg:
            self.scan_theta_i_step.set(cfg["scan_theta_i_step"])
        if "scan_phi_i_start" in cfg:
            self.scan_phi_i_start.set(cfg["scan_phi_i_start"])
        if "scan_phi_i_end" in cfg:
            self.scan_phi_i_end.set(cfg["scan_phi_i_end"])
        if "scan_phi_i_step" in cfg:
            self.scan_phi_i_step.set(cfg["scan_phi_i_step"])
        if "scan_theta_o_start" in cfg:
            self.scan_theta_o_start.set(cfg["scan_theta_o_start"])
        if "scan_theta_o_end" in cfg:
            self.scan_theta_o_end.set(cfg["scan_theta_o_end"])
        if "scan_theta_o_step" in cfg:
            self.scan_theta_o_step.set(cfg["scan_theta_o_step"])
        if "scan_phi_o_start" in cfg:
            self.scan_phi_o_start.set(cfg["scan_phi_o_start"])
        if "scan_phi_o_end" in cfg:
            self.scan_phi_o_end.set(cfg["scan_phi_o_end"])
        if "scan_phi_o_step" in cfg:
            self.scan_phi_o_step.set(cfg["scan_phi_o_step"])
        if "scan_alpha_deg" in cfg:
            self.scan_alpha_deg.set(cfg["scan_alpha_deg"])
            
        # Symmetry settings
        if "sym_single_x" in cfg: self.sym_single_x.set(cfg["sym_single_x"])
        if "sym_single_y" in cfg: self.sym_single_y.set(cfg["sym_single_y"])
        if "sym_single_z" in cfg: self.sym_single_z.set(cfg["sym_single_z"])
        if "sym_single_uniform_phi" in cfg: self.sym_single_uniform_phi.set(cfg["sym_single_uniform_phi"])
        if "sym_multi_x" in cfg: self.sym_multi_x.set(cfg["sym_multi_x"])
        if "sym_multi_y" in cfg: self.sym_multi_y.set(cfg["sym_multi_y"])
        if "sym_multi_z" in cfg: self.sym_multi_z.set(cfg["sym_multi_z"])
        if "sym_multi_uniform_phi" in cfg: self.sym_multi_uniform_phi.set(cfg["sym_multi_uniform_phi"])
        
        if "sim_spp" in cfg:
            self.sim_spp.set(cfg["sim_spp"])
        if "sim_max_bounces" in cfg:
            self.sim_max_bounces.set(cfg["sim_max_bounces"])
        if "fiber_length_um" in cfg:
            self.fiber_length_um.set(cfg["fiber_length_um"])
        
        # GPU Memory Management
        if "gpu_max_memory_pct" in cfg:
            self.gpu_max_memory_pct.set(cfg["gpu_max_memory_pct"])
        if "gpu_memory_buffer_mb" in cfg:
            self.gpu_memory_buffer_mb.set(cfg["gpu_memory_buffer_mb"])
        
        # Single fiber high-resolution settings
        if "single_wl_start" in cfg:
            self.single_wl_start.set(cfg["single_wl_start"])
        if "single_wl_end" in cfg:
            self.single_wl_end.set(cfg["single_wl_end"])
        if "single_wl_step" in cfg:
            self.single_wl_step.set(cfg["single_wl_step"])
        if "single_theta_i_start" in cfg:
            self.single_theta_i_start.set(cfg["single_theta_i_start"])
        if "single_theta_i_end" in cfg:
            self.single_theta_i_end.set(cfg["single_theta_i_end"])
        if "single_theta_i_step" in cfg:
            self.single_theta_i_step.set(cfg["single_theta_i_step"])
        if "single_phi_i_start" in cfg:
            self.single_phi_i_start.set(cfg["single_phi_i_start"])
        if "single_phi_i_end" in cfg:
            self.single_phi_i_end.set(cfg["single_phi_i_end"])
        if "single_phi_i_step" in cfg:
            self.single_phi_i_step.set(cfg["single_phi_i_step"])
        if "single_theta_o_start" in cfg:
            self.single_theta_o_start.set(cfg["single_theta_o_start"])
        if "single_theta_o_end" in cfg:
            self.single_theta_o_end.set(cfg["single_theta_o_end"])
        if "single_theta_o_step" in cfg:
            self.single_theta_o_step.set(cfg["single_theta_o_step"])
        if "single_phi_o_start" in cfg:
            self.single_phi_o_start.set(cfg["single_phi_o_start"])
        if "single_phi_o_end" in cfg:
            self.single_phi_o_end.set(cfg["single_phi_o_end"])
        if "single_phi_o_step" in cfg:
            self.single_phi_o_step.set(cfg["single_phi_o_step"])
        
        # Debug plot settings
        if "debug_wavelengths" in cfg:
            self.debug_wavelengths.set(cfg["debug_wavelengths"])
        if "debug_phis" in cfg:
            self.debug_phis.set(cfg["debug_phis"])
        if "debug_thetas" in cfg:
            self.debug_thetas.set(cfg["debug_thetas"])

    def get_material_properties(self):
        """Build a FiberMaterialProperties object from current UI state."""
        from geometry import (
            FiberMaterialProperties, FiberOpticalParams, 
            DyeProperties, CoatingProperties, FiberSurfaceProperties
        )
        
        optical = FiberOpticalParams(
            n_parallel=self.n_parallel.get(),
            n_perpendicular=self.n_perpendicular.get(),
            n_imaginary=self.n_imaginary.get(),
            cauchy_A=self.cauchy_A.get(),
            cauchy_B=self.cauchy_B.get(),
            cauchy_C=self.cauchy_C.get(),
            roughness_longitudinal=self.roughness_longitudinal.get(),
            roughness_azimuthal=self.roughness_azimuthal.get(),
            roughness_rms_nm=self.roughness_rms_nm.get(),
            subsurface_scattering=self.subsurface_scattering.get(),
            anisotropy_g=self.anisotropy_g.get(),
        )
        
        surface = FiberSurfaceProperties(
            scale_pattern=self.scale_pattern.get(),
            scale_margin=self.scale_margin.get(),
            scale_distance=self.scale_distance.get(),
            scale_height_um=self.scale_height_um.get(),
            scale_length_um=self.scale_length_um.get(),
            scale_angle_deg=self.scale_angle_deg.get(),
            scale_overlap_percent=self.scale_overlap_percent.get(),
            roughness_rms_nm=self.surface_roughness_rms_nm.get(),
            roughness_ra_nm=self.surface_roughness_ra_nm.get(),
            roughness_rz_nm=self.surface_roughness_rz_nm.get(),
            roughness_rsk=self.surface_roughness_rsk.get(),
            roughness_rku=self.surface_roughness_rku.get(),
            correlation_length_um=self.correlation_length_um.get(),
            fractal_dimension=self.fractal_dimension.get(),
            psd_amplitude=self.psd_amplitude.get(),
            psd_exponent=self.psd_exponent.get(),
        )
        
        dye = DyeProperties(
            dye_type=self.dye_type.get(),
            concentration_percent=self.dye_concentration.get(),
            depth_of_shade=self.dye_depth_of_shade.get(),
            extinction_coeff=self.dye_extinction.get(),
            peak_wavelength_nm=self.dye_peak_wavelength.get(),
            bandwidth_nm=self.dye_bandwidth.get(),
            absorption_rgb=(
                self.dye_absorption_r.get(),
                self.dye_absorption_g.get(),
                self.dye_absorption_b.get(),
            ),
            penetration_depth_um=self.dye_penetration_depth.get(),
        )
        
        coating = CoatingProperties(
            coating_type=self.coating_type.get(),
            thickness_um=self.coating_thickness.get(),
            ior=self.coating_ior.get(),
            ior_imaginary=self.coating_ior_imaginary.get(),
            roughness_nm=self.coating_roughness_nm.get(),
            coverage_fraction=self.coating_coverage.get(),
        )
        
        return FiberMaterialProperties(
            material_name=self.fiber_material.get(),
            density_g_cm3=self.fiber_density.get(),
            diameter_um=self.fiber_diameter_um.get(),
            optical=optical,
            surface=surface,
            dye=dye,
            coating=coating,
            base_color_rgb=(0.8, 0.8, 0.8),  # Could be derived from dye
        )

# ==================== Main App ====================
class YarnWeaveApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Yarn + Weave Authoring (Mitsuba) — Tk")
        
        # Position window to fill left half of screen
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        window_width = screen_width // 2
        window_height = screen_height
        self.geometry(f"{window_width}x{window_height}+0+0")

        # Logging queue
        self.log_q = queue.Queue()

        # Thread pools
        self.executor = ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4)))          # geometry/IO/etc.
        self.render_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Render")  # Mitsuba/Dr.Jit ONLY

        # Renderer
        self.renderer = Renderer(self.log)

        # Top bar: Global presets + backend selector + variant selector
        top = ttk.Frame(self); top.pack(fill=tk.X, padx=8, pady=6)

        lblgp = ttk.Label(top, text="Global preset:"); lblgp.pack(side=tk.LEFT); _tip(lblgp, "Global preset:")
        self.global_sel = ttk.Combobox(top, values=['<select>'] + global_store.names(), state="readonly", width=28)
        self.global_sel.pack(side=tk.LEFT, padx=6); _tip(self.global_sel, "Global preset:")
        self.global_sel.bind("<<ComboboxSelected>>", self.on_global_load)

        lblsa = ttk.Label(top, text="Save as:"); lblsa.pack(side=tk.LEFT, padx=(12,0)); _tip(lblsa, "Save ALL tabs")
        self.global_name = tk.StringVar(value="")
        ent = ttk.Entry(top, textvariable=self.global_name, width=28); ent.pack(side=tk.LEFT, padx=6); _tip(ent, "Save ALL tabs")
        btnsave = ttk.Button(top, text="Save ALL tabs", command=self.on_global_save); btnsave.pack(side=tk.LEFT, padx=6); _tip(btnsave, "Save ALL tabs")

        lblab = ttk.Label(top, text="Array backend:"); lblab.pack(side=tk.LEFT, padx=(24,6)); _tip(lblab, "Array backend:")
        self.backend_var = tk.StringVar(value=("cupy" if _CUPY_AVAILABLE else "numpy"))
        self.backend_cb = ttk.Combobox(top, textvariable=self.backend_var,
                                       values=(["cupy","numpy"] if _CUPY_AVAILABLE else ["numpy"]),
                                       state="readonly", width=8)
        self.backend_cb.pack(side=tk.LEFT); _tip(self.backend_cb, "Array backend:")
        self.backend_cb.bind("<<ComboboxSelected>>", self.on_backend_change)

        # Variant selector
        lblv = ttk.Label(top, text="Variant:"); lblv.pack(side=tk.LEFT, padx=(24,6)); _tip(lblv, "Variant:")
        self.supported_variants = _probe_supported_variants()
        default_rgb = _first_available(["cuda_rgb"] + RGB_VARIANTS, self.supported_variants) or self.supported_variants[0]
        self._default_rgb_variant = default_rgb
        self.variant_var = tk.StringVar(value=_ensure_variant(default_rgb))
        self.variant_cb = ttk.Combobox(top, textvariable=self.variant_var, values=self.supported_variants, state="readonly", width=28)
        self.variant_cb.pack(side=tk.LEFT); _tip(self.variant_cb, "Variant:")
        self.variant_cb.bind("<<ComboboxSelected>>", self.on_variant_change)

        # Tabs
        self.notebook = ttk.Notebook(self); self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)
        self.yarn_tab = YarnTab(self.notebook, self)
        self.gen_tab = GenerationTab(self.notebook, self)
        self.cam_tab = CameraTab(self.notebook, self)
        self.env_tab = EnvironmentTab(self.notebook, self)
        self.render_tab = RenderTab(self.notebook, self)
        self.weave_tab = WeaveTab(self.notebook, self)
        self.wavelet_tab = WaveletTab(self.notebook, self)

        self.notebook.add(self.yarn_tab, text="Yarn")
        self.notebook.add(self.gen_tab, text="Generation")
        self.notebook.add(self.cam_tab, text="Camera")
        self.notebook.add(self.env_tab, text="Environment")
        self.notebook.add(self.render_tab, text="Render")
        self.notebook.add(self.weave_tab, text="Weave")
        self.notebook.add(self.wavelet_tab, text="Wavelets")

        # Bottom: preview + log
        self.bottom = ttk.Panedwindow(self, orient=tk.HORIZONTAL); self.bottom.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)
        self.preview_frame = ttk.Labelframe(self.bottom, text="Preview")
        _tip(self.preview_frame, "Preview")
        self.preview_label = ttk.Label(self.preview_frame)
        self.preview_label.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        self.bottom.add(self.preview_frame, weight=3)

        self.log_frame = ttk.Labelframe(self.bottom, text="Log")
        _tip(self.log_frame, "Log")
        self.log_text = tk.Text(self.log_frame, height=12, wrap="word")
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        self.bottom.add(self.log_frame, weight=1)

        # State
        self._last_yarn_curves = None
        self._last_weave_curves = None
        self._weave_size = None
        self._last_image_tk = None

        # start log pump
        self.after(50, self._drain_log)

        # Defaults
        self.yarn_tab.reset_defaults()
        self.gen_tab.reset_defaults()
        self.cam_tab.reset_defaults()
        self.env_tab.reset_defaults()
        self.render_tab.reset_defaults()
        self.weave_tab.reset_defaults()

        # Load default global preset if available
        if "default" in global_store.names():
            self.global_sel.set("default")
            self.on_global_load()

        # Bigger preview by default
        self.after(150, self._set_initial_sash)

        # graceful shutdown
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.on_variant_change()

    def _apply_variant(self, v: str) -> str:
        """Set Mitsuba variant, reload materials, refresh Render tab."""
        current = _ensure_variant(v)
        if self.variant_var.get() != current:
            self.variant_var.set(current)
        self.log(f"Variant: {current}")

        # Reload materials under the new variant (spectral plugins register here)
        try:
            import importlib, materials as _mat
            global MAT
            MAT = importlib.reload(_mat)
        except Exception as e:
            self.log(f"Warning: could not reload materials after variant switch: {e}")

        # Refresh the Render tab material list
        try:
            if hasattr(self, "render_tab"):
                self.render_tab.refresh_materials()
        except Exception as e:
            self.log(f"Warning: could not refresh materials UI: {e}")

        return current

    def on_variant_change(self, *_):
        self._apply_variant(self.variant_var.get())

    def ensure_spectral_variant(self):
        """Switch to the first available spectral variant (needed for Tabulated Spectral)."""
        if _is_spectral(self.variant_var.get()):
            return
        target = _first_available(SPECTRAL_VARIANTS, self.supported_variants)
        if target:
            self._apply_variant(target)
            self.log("Auto-switched to spectral variant for Tabulated Spectral material.")
        else:
            messagebox.showwarning(
                "No spectral variant",
                "A spectral Mitsuba variant is required for the Tabulated Spectral BSDF, "
                "but none are available on this system."
            )
            self.log("Warning: No spectral variant available.")

    # ---------- Logging ----------
    def log(self, s: str):
        self.log_q.put(s)

    def _drain_log(self):
        while not self.log_q.empty():
            s = self.log_q.get()
            self.log_text.insert(tk.END, s + "\n")
            self.log_text.see(tk.END)
        self.after(100, self._drain_log)

    # ---------- Initial sash placement ----------
    def _set_initial_sash(self):
        try:
            self.update_idletasks()
            w = self.bottom.winfo_width()
            pos = int(w * 0.72)  # ~72% for preview
            self.bottom.sashpos(0, pos)
        except Exception:
            pass

    # ---------- Global presets ----------
    def collect_global(self):
        return {
            "Yarn": self.yarn_tab.collect(),
            "Generation": self.gen_tab.collect(),
            "Camera": self.cam_tab.collect(),
            "Environment": self.env_tab.collect(),
            "Render": self.render_tab.collect(),
            "Weave": self.weave_tab.collect(),
            "Wavelet": self.wavelet_tab.collect()
        }

    def apply_global(self, cfg: dict):
        if not isinstance(cfg, dict): return
        if "Yarn" in cfg: self.yarn_tab.apply(cfg["Yarn"])
        if "Generation" in cfg: self.gen_tab.apply(cfg["Generation"])
        if "Camera" in cfg: self.cam_tab.apply(cfg["Camera"])
        if "Environment" in cfg: self.env_tab.apply(cfg["Environment"])
        if "Render" in cfg: self.render_tab.apply(cfg["Render"])
        if "Weave" in cfg: self.weave_tab.apply(cfg["Weave"])
        if "Wavelet" in cfg: self.wavelet_tab.apply(cfg["Wavelet"])

    def on_global_load(self, *_):
        name = self.global_sel.get()
        if not name or name == '<select>': return
        cfg = global_store.get(name, {})
        # Set global_name before apply to prevent overwrite
        self.global_name.set(name)
        self._loading_global_preset = True
        try:
            self.apply_global(cfg)
        finally:
            self._loading_global_preset = False
        self.log(f"Applied global preset “{name}”")

    def on_global_save(self):
        name = self.global_name.get().strip() or f"global_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        ok, text = global_store.save(name, self.collect_global())
        global_store.refresh()
        self.global_sel.configure(values=['<select>'] + global_store.names())
        self.log(text)

    # ---------- Backend ----------
    def on_backend_change(self, *_):
        choice = self.backend_var.get().lower()
        ACCEL.set_backend('cupy' if (choice == 'cupy' and _CUPY_AVAILABLE) else 'numpy')
        self.log(f"Array backend set to {ACCEL.name}")

    # ---------- Actions: Yarn ----------
    def _get_yarn_params(self) -> YarnParams:
        return self.yarn_tab.to_params()

    def _ensure_yarn_curves(self) -> Path:
        if self._last_yarn_curves and Path(self._last_yarn_curves).exists():
            return Path(self._last_yarn_curves)
        self.actions_generate_yarn()
        return Path(self._last_yarn_curves) if self._last_yarn_curves else Path("curves") / f"{self.yarn_tab.yarn_family.get()}.curves"

    def actions_generate_yarn(self):
        self.log("Generating yarn curves...")
        y = self._get_yarn_params()
        L = _get_var_float(self.gen_tab.length_cm, LENGTH_CM_DEFAULT)
        steps = _get_var_int(self.gen_tab.steps_per_rev, STEPS_PER_REV_DEFAULT)
        seed = _get_var_int(self.gen_tab.seed, SEED_DEFAULT)
        auto_pack = self.gen_tab.auto_pack.get()
        pack_scale = _get_var_float(self.gen_tab.pack_scale, PACK_SCALE_DEFAULT)
        auto_fiber_radius = self.gen_tab.auto_fiber_radius.get()
        packing_fraction = _get_var_float(self.gen_tab.packing_fraction, PACKING_FRACTION_DEFAULT)

        def task():
            curves, ply_assignments = YarnEngine.make_yarn(y, length_cm=L, steps_per_rev=steps, seed=seed,
                                          auto_pack=auto_pack, pack_scale=pack_scale, auto_fiber_radius=auto_fiber_radius, packing_fraction=packing_fraction)
            outdir = _SCRIPT_DIR / "curves"; outdir.mkdir(parents=True, exist_ok=True)
            curves_path = outdir / f"{y.yarn}.curves"
            YarnEngine.linearcurve_write(curves_path, curves, ply_assignments)
            return str(curves_path), len(curves)

        def done(f: Future):
            try:
                path, n = f.result()
                self._last_yarn_curves = path
                self.log(f"Generated {n} fibers → {path}")
            except Exception as e:
                messagebox.showerror("Generate Yarn", str(e))
                self.log(f"Error: {e}")

        self.executor.submit(task).add_done_callback(lambda f: self.after(0, done, f))

    def actions_render_yarn(self, low_res: bool):
        """Generate yarn curves with current parameters, then render."""
        self.log("Regenerating yarn with current parameters...")
        y = self._get_yarn_params()
        L = _get_var_float(self.gen_tab.length_cm, LENGTH_CM_DEFAULT)
        steps = _get_var_int(self.gen_tab.steps_per_rev, STEPS_PER_REV_DEFAULT)
        seed = _get_var_int(self.gen_tab.seed, SEED_DEFAULT)
        auto_pack = self.gen_tab.auto_pack.get()
        pack_scale = _get_var_float(self.gen_tab.pack_scale, PACK_SCALE_DEFAULT)
        auto_fiber_radius = self.gen_tab.auto_fiber_radius.get()
        packing_fraction = _get_var_float(self.gen_tab.packing_fraction, PACKING_FRACTION_DEFAULT)
        yarn_type = self.yarn_tab.yarn_family.get()

        def task():
            curves, ply_assignments = YarnEngine.make_yarn(y, length_cm=L, steps_per_rev=steps, seed=seed,
                                          auto_pack=auto_pack, pack_scale=pack_scale, 
                                          auto_fiber_radius=auto_fiber_radius, packing_fraction=packing_fraction)
            outdir = _SCRIPT_DIR / "curves"; outdir.mkdir(parents=True, exist_ok=True)
            curves_path = outdir / f"{y.yarn}.curves"
            YarnEngine.linearcurve_write(curves_path, curves, ply_assignments)
            return str(curves_path), len(curves)

        def done(f: Future):
            try:
                path, n = f.result()
                self._last_yarn_curves = path
                self.log(f"Generated {n} fibers → {path}")
                # Now render with the freshly generated curves
                self._render_path(Path(path), low_res=low_res, label=yarn_type)
            except Exception as e:
                messagebox.showerror("Render Yarn", str(e))
                self.log(f"Error: {e}")

        self.executor.submit(task).add_done_callback(lambda f: self.after(0, done, f))

    # ---------- Actions: Weave ----------
    def _yarnparams_from_cfg(self, cfg: dict) -> YarnParams:
        """Create YarnParams from a config dict, using current GUI values as fallbacks."""
        gui = self.yarn_tab  # Fallback to current GUI values for missing keys
        return YarnParams(
            yarn=cfg.get("yarn", gui.yarn_family.get()),
            beta=float(cfg.get("beta", gui.beta.get())),
            eps=float(cfg.get("eps", gui.eps.get())),
            alpha=float(cfg.get("alpha", gui.alpha.get())),
            Rmin=float(cfg.get("Rmin", gui.Rmin.get())),
            s=float(cfg.get("s", gui.s.get())),
            eX=float(cfg.get("eX", gui.eX.get())),
            eY=float(cfg.get("eY", gui.eY.get())),
            Rply=float(cfg.get("Rply", gui.Rply.get())),
            alpha_ply=float(cfg.get("alpha_ply", gui.alpha_ply.get())),
            m=int(cfg.get("m", gui.m.get())),
            nply=int(cfg.get("nply", gui.nply.get())),
            r_fiber_cm=um_to_cm(float(cfg.get("fiber_radius_um", gui.fiber_radius_um.get()))),
            rho_loop=float(cfg.get("rho_loop", gui.rho_loop.get())),
            rho_hair=float(cfg.get("rho_hair", gui.rho_hair.get())),
            Rloop_max=float(cfg.get("Rloop_max", gui.Rloop_max.get())),
            Rhair_min=float(cfg.get("Rhair_min", gui.Rhair_min.get())),
            Rhair_span=float(cfg.get("Rhair_span", gui.Rhair_span.get())),
            zhair_span=float(cfg.get("zhair_span", gui.zhair_span.get())),
            th_hair_span=float(cfg.get("th_hair_span", gui.th_hair_span.get())),
            enable_loops=cfg.get("enable_loops", gui.enable_loops.get()),
            enable_hairs=cfg.get("enable_hairs", gui.enable_hairs.get()),
            enable_migration=cfg.get("enable_migration", gui.enable_migration.get())
        )

    def _get_base_yarn_for_weave(self) -> Tuple[BaseYarn, dict]:
        # Read UI
        t = self.weave_tab
        if t.use_current_yarn.get():
            y = self._get_yarn_params()
        else:
            key = t.base_yarn_cfg.get()
            cfg = yarn_store.get(key, {}) if key else {}
            y = self._yarnparams_from_cfg(cfg) if cfg else self._get_yarn_params()

        # Compute actual Rply that will be used (matching make_yarn logic)
        eX = float(y.eX); eY = float(y.eY)
        r_fiber = float(y.r_fiber_cm)
        Rply_actual = float(y.Rply)
        
        # Apply same auto-pack logic as make_yarn to get the actual Rply_use
        if self.gen_tab.auto_pack.get():
            r_ply = max(eX, eY)
            if y.nply == 1:
                Rply_actual = 0.0
            else:
                R_tangent = r_ply / math.sin(math.pi / y.nply)
                Rply_actual = float(self.gen_tab.pack_scale.get()) * R_tangent
        
        # Geometry dict with ACTUAL Rply that was used
        ygeo = {"eX": eX, "eY": eY, "Rply": Rply_actual, "r_fiber_cm": r_fiber}

        # Tileability overrides
        if t.tile_enable.get():
            if t.tile_periodic_fibers.get():
                # No migration/loops/hairs, no twist (very large pitch to avoid alpha≈0 fallback)
                y.s = 0.0; y.Rmin = 1.0
                y.rho_loop = 0.0; y.rho_hair = 0.0
                y.Rloop_max = 0.0; y.Rhair_min = 0.0; y.Rhair_span = 0.0
                y.zhair_span = 0.0; y.th_hair_span = 0.0
                huge = 1e9
                y.alpha = huge
                y.alpha_ply = huge

            # Optional twist phase lock (k full turns per cell along selected axis)
            if t.tile_phaselock.get():
                # compute crimp amplitude and periods (cm)
                # NOTE: we reuse the same A used in weave_paths_for
                yarn_r = Rply_actual + max(eX, eY) + r_fiber
                if t.auto_crimp.get():
                    A = float(t.crimp_scale.get()) * yarn_r
                else:
                    A = float(t.crimp_amp_cm.get())

                pitch_x = float(t.spacing_scale_weft.get()) * (1.0 / max(1e-6, float(t.PPC.get())))  # weft spacing
                pitch_z = float(t.spacing_scale_warp.get()) * (1.0 / max(1e-6, float(t.EPC.get())))  # warp spacing

                Sx = approx_cell_arclen(pitch_x, A)
                Sz = approx_cell_arclen(pitch_z, A)

                axis = t.tile_axis.get().lower()
                if axis == "warp":
                    S = Sz
                elif axis == "weft":
                    S = Sx
                else:
                    # auto: choose the one with smaller numerical conditioning difference
                    S = Sx if abs(Sx - pitch_x) < abs(Sz - pitch_z) else Sz

                k = max(1, int(t.tile_k_turns.get()))
                y.alpha = max(1e-6, S / k)       # fiber pitch (cm per 2π)
                y.alpha_ply = y.alpha            # lock ply pitch to same

        # Decide base segment length: if tileable + phaselock -> use S; else UI length
        L = float(self.gen_tab.length_cm.get())
        if self.weave_tab.tile_enable.get() and self.weave_tab.tile_phaselock.get():
            # reuse S from above branch
            try:
                L = y.alpha * max(1, int(self.weave_tab.tile_k_turns.get()))
            except Exception:
                pass

        # Generate base yarn curves
        curves, _ply_assignments = YarnEngine.make_yarn(
            y, length_cm=L,
            steps_per_rev=self.gen_tab.steps_per_rev.get(),
            seed=self.gen_tab.seed.get(),
            auto_pack=self.gen_tab.auto_pack.get(),
            pack_scale=self.gen_tab.pack_scale.get(),
            auto_fiber_radius=self.gen_tab.auto_fiber_radius.get(),
            packing_fraction=self.gen_tab.packing_fraction.get()
        )
        return BaseYarn(curves=curves, length_cm=L), ygeo

    def actions_build_weave(self):
        self.log("Building weave curves...")
        base, ygeo = self._get_base_yarn_for_weave()
        A, Rb = self._crimp_params_from_ui(ygeo)
        pat = self._pattern_from_ui()
        t = self.weave_tab

        # Counts and densities
        if t.tile_enable.get() and t.tile_use_unit_cell.get():
            nwarp, nweft = minimal_counts_for_family(t.family.get(), t.collect())
        else:
            nwarp = max(1, int(t.Nwarp.get()))
            nweft = max(1, int(t.Nweft.get()))

        epc = max(1e-6, float(t.EPC.get()))
        ppc = max(1e-6, float(t.PPC.get()))
        spacing_warp = float(t.spacing_scale_warp.get())
        spacing_weft = float(t.spacing_scale_weft.get())
        amp_mult = float(t.yarn_amp_mult.get())
        max_workers = max(1, int(t.max_workers.get()))

        # Strict-repeat mapping if tileable to avoid subpixel drift at edges
        strict_repeat = bool(t.tile_enable.get())
        phase_jitter = (not bool(t.tile_disable_jitter.get())) if t.tile_enable.get() else True

        def task():
            warp_paths, weft_paths, Lx, Lz = weave_paths_for(
                pat, nwarp, nweft, epc, ppc, A, Rb,
                spacing_scale_warp=spacing_warp,
                spacing_scale_weft=spacing_weft,
                amp_mult=amp_mult
            )
            all_curves=[]
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = []
                for P in warp_paths:
                    futs.append(pool.submit(flow_along_path, base, P, True, phase_jitter, strict_repeat=strict_repeat))
                for P in weft_paths:
                    futs.append(pool.submit(flow_along_path, base, P, True, phase_jitter, strict_repeat=strict_repeat))
                for f in as_completed(futs):
                    all_curves += f.result()

            (_SCRIPT_DIR / "curves").mkdir(parents=True, exist_ok=True)
            stem = f"weave_{pat.name}_{nwarp}x{nweft}_E{epc:.2f}_P{ppc:.2f}"
            path = _SCRIPT_DIR / "curves" / f"{stem}.curves"
            YarnEngine.linearcurve_write(path, all_curves)
            return str(path), len(all_curves), Lx, Lz

        def done(f: Future):
            try:
                path, n, Lx, Lz = f.result()
                self._last_weave_curves = path
                self._weave_size = (Lx, Lz)
                self.log(f"Built weave with {n} curves → {path}")
                self.log(f"Lx x Lz (cm): {Lx:.3f} x {Lz:.3f} | A={A*amp_mult:.4f} cm (after amp×), Rmin={Rb:.4f} cm")
            except Exception as e:
                messagebox.showerror("Build Weave", str(e))
                self.log(f"Error: {e}")

        self.executor.submit(task).add_done_callback(lambda f: self.after(0, done, f))
    def _pattern_from_ui(self) -> WeavePattern:
        t = self.weave_tab
        fam = t.family.get()
        if fam == 'twill':  return WeavePattern.twill(o=t.twill_o.get(), u=t.twill_u.get(), step=t.twill_step.get())
        if fam == 'satin':  return WeavePattern.satin(harness=t.satin_h.get(), step=t.satin_step.get())
        if fam == 'basket': return WeavePattern.basket(warp_group=t.basket_w.get(), weft_group=t.basket_f.get())
        return WeavePattern.plain()

    def _crimp_params_from_ui(self, y_geo: dict) -> Tuple[float, float]:
        t = self.weave_tab
        yarn_r = float(y_geo["Rply"]) + max(float(y_geo["eX"]), float(y_geo["eY"])) + float(y_geo["r_fiber_cm"])
        if t.auto_crimp.get():
            A = float(t.crimp_scale.get()) * yarn_r
            Rb = float(t.bend_diam_mult.get()) * (2.0 * yarn_r)
            return A, Rb
        else:
            return float(t.crimp_amp_cm.get()), float(t.min_bend_radius_cm.get())

    def actions_render_weave(self, low_res: bool):
        if not self._last_weave_curves or not Path(self._last_weave_curves).exists():
            self.actions_build_weave()
            self.log("No weave curves yet. Building first...")
            return
        self._render_path(Path(self._last_weave_curves), low_res=low_res, label="weave")

    def actions_save_yarn_curves(self):
        if not self._last_yarn_curves or not Path(self._last_yarn_curves).exists():
            messagebox.showerror("Save Yarn Curves", "No yarn curves generated yet. Generate first.")
            return
        initialfile = Path(self._last_yarn_curves).name
        path = filedialog.asksaveasfilename(
            title="Save Yarn Curves",
            initialdir="curves",
            initialfile=initialfile,
            filetypes=[("Mitsuba Curves", "*.curves"), ("All Files", "*.*")]
        )
        if path:
            shutil.copy(self._last_yarn_curves, path)
            self.log(f"Saved yarn curves to {path}")

    def actions_save_weave_curves(self):
        if not self._last_weave_curves or not Path(self._last_weave_curves).exists():
            messagebox.showerror("Save Weave Curves", "No weave curves built yet. Build first.")
            return
        initialfile = Path(self._last_weave_curves).name
        path = filedialog.asksaveasfilename(
            title="Save Weave Curves",
            initialdir="curves",
            initialfile=initialfile,
            filetypes=[("Mitsuba Curves", "*.curves"), ("All Files", "*.*")]
        )
        if path:
            shutil.copy(self._last_weave_curves, path)
            self.log(f"Saved weave curves to {path}")

    def actions_load_yarn_curves(self):
        path = filedialog.askopenfilename(
            title="Load Yarn Curves",
            initialdir="curves",
            filetypes=[("Mitsuba Curves", "*.curves"), ("All Files", "*.*")]
        )
        if path:
            self._last_yarn_curves = path
            self.log(f"Loaded yarn curves from {path}")

    def actions_load_weave_curves(self):
        path = filedialog.askopenfilename(
            title="Load Weave Curves",
            initialdir="curves",
            filetypes=[("Mitsuba Curves", "*.curves"), ("All Files", "*.*")]
        )
        if path:
            self._last_weave_curves = path
            # Set weave size from AABB
            c, h = parse_aabb(path)
            self._weave_size = (h[0] * 2, h[2] * 2)
            self.log(f"Loaded weave curves from {path}")

    def _render_path(self, path: Path, low_res: bool, label: str):
        cam = self.cam_tab.collect()
        env = self.env_tab.collect()
        rnd = self.render_tab.collect()

        # Auto-switch to spectral if tabulated_spectral material is chosen
        if rnd.get("material_key") == "tabulated_spectral":
            self.ensure_spectral_variant()
        
        # Check if ply color rendering is requested
        use_ply_colors = rnd.get("use_ply_colors", False)
        ply_colors = None
        if use_ply_colors:
            # Get ply colors from WaveletTab
            ply_colors = self.wavelet_tab.get_ply_color_dict()
            if ply_colors is None:
                # Custom colors not enabled, use default palette
                ply_colors = {
                    -1: '#9E9E9E',  # Flyaway - gray
                    0: '#E57373',   # Ply 0 - coral/salmon
                    1: '#64B5F6',   # Ply 1 - light blue
                    2: '#81C784',   # Ply 2 - light green
                    3: '#FFD54F',   # Ply 3 - amber
                    4: '#BA68C8',   # Ply 4 - purple
                    5: '#4DD0E1',   # Ply 5 - cyan
                }
            self.log(f"Rendering with ply colors enabled")

        def task():
            if use_ply_colors:
                return self.renderer.render_curves_path_ply_colors(
                    path, cam, env, rnd, ply_colors, low_res=low_res, label=label)
            else:
                return self.renderer.render_curves_path(path, cam, env, rnd, low_res=low_res, label=label)

        def done(f: Future):
            try:
                img = f.result()
                self._last_image_tk = ImageTk.PhotoImage(img)
                self.preview_label.configure(image=self._last_image_tk)
                self.log("Render done.")
            except Exception as e:
                messagebox.showerror("Render", str(e))
                self.log(f"Error: {e}")

        # IMPORTANT: use dedicated single render thread
        self.render_executor.submit(task).add_done_callback(lambda f: self.after(0, done, f))

    # ---------- Save image ----------
    def actions_save_image(self):
        # Use global preset name as default filename root if available
        global_preset = self.global_name.get().strip()
        def task():
            return self.renderer.save_last_image(label_override=global_preset if global_preset else None)
        def done(f: Future):
            try:
                p = f.result()
                self.log(f"Saved image to {p.resolve()}")
            except Exception as e:
                messagebox.showerror("Save Image", str(e))
                self.log(f"Error: {e}")
        self.executor.submit(task).add_done_callback(lambda f: self.after(0, done, f))

    # ---------- Save scene ----------
    def actions_save_yarn_scene(self):
        """Save complete Mitsuba scene with yarn geometry, materials, and render commands"""
        if not self._last_yarn_curves or not Path(self._last_yarn_curves).exists():
            messagebox.showerror("Save Scene", "No yarn curves available. Please generate yarn first.")
            return
        
        curves_path = Path(self._last_yarn_curves)
        y_cfg = self.yarn_tab.collect()
        
        # Determine scene type based on nply
        nply = y_cfg.get('nply', 2)
        if nply == 1:
            scene_type = "ply"
        else:
            scene_type = "yarn"
        
        self.log(f"Saving {scene_type} scene...")

        cam = self.cam_tab.collect()
        env = self.env_tab.collect()
        rnd = self.render_tab.collect()

        def task():
            # Create scene folder with params and timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Build param string from key settings
            param_parts = [y_cfg['yarn']]
            if nply == 1:
                param_parts.append("single_ply")
            else:
                param_parts.append(f"{nply}ply")
            
            param_str = "_".join(param_parts)
            scene_name = f"{scene_type}_{param_str}_{timestamp}"
            
            scene_dir = _SCRIPT_DIR / "scenes" / scene_name
            scene_dir.mkdir(parents=True, exist_ok=True)
            
            # Copy curves file
            curves_dest = scene_dir / curves_path.name
            shutil.copy(curves_path, curves_dest)
            
            # Copy HDRI if it exists - resolve relative paths
            hdri_path = Path(env['hdri'])
            if not hdri_path.is_absolute() and not hdri_path.exists():
                hdri_path = _SCRIPT_DIR / env['hdri']
            if hdri_path.exists():
                hdri_dest = scene_dir / hdri_path.name
                if not hdri_dest.exists():
                    shutil.copy(hdri_path, hdri_dest)
            
            # Build BSDF dict
            import materials as MAT
            bsdf = MAT.build_bsdf(rnd['material_key'], rnd['params'])
            
            # Create scene dict
            sc_dict = scene_dict(
                curves_dest, bsdf,
                hdri_dest if hdri_path.exists() else env['hdri'],
                env['hdri_scale'],
                env['use_dir_lights'], env['show_hdri_bg'],
                env.get('hdri_rot_x', 0), env.get('hdri_rot_y', 0), env.get('hdri_rot_z', 0),
                cam['fov'], cam['yaw'], cam['pitch'],
                rnd['width'], rnd['height'], rnd['spp'],
                cam.get('dist_scale', DIST_SCALE_DEFAULT),
                cam.get('dist_override_cm', DIST_OVERRIDE_DEFAULT),
                env.get('key_intensity', 9.0), env.get('key_dir_x', -0.3),
                env.get('key_dir_y', -1.0), env.get('key_dir_z', -0.12),
                env.get('fill_intensity', 2.0), env.get('fill_dir_x', 0.6),
                env.get('fill_dir_y', 1.0), env.get('fill_dir_z', 0.18),
                env.get('rim_intensity', 1.2), env.get('rim_dir_x', 1.0),
                env.get('rim_dir_y', -0.25), env.get('rim_dir_z', 0.30)
            )
            
            # Save scene as XML
            scene_xml_path = scene_dir / "scene.xml"
            xml_content = self._generate_scene_xml(
                sc_dict, 
                curves_dest.name,
                hdri_dest.name if hdri_path.exists() else None
            )
            with open(scene_xml_path, 'w', encoding='utf-8') as f:
                f.write(xml_content)
            
            # Save scene parameters as JSON
            scene_json = {
                "type": scene_type,
                "timestamp": timestamp,
                "curves_file": curves_dest.name,
                "hdri_file": hdri_dest.name if hdri_path.exists() else None,
                "camera": cam,
                "environment": env,
                "render": rnd,
                "yarn": y_cfg,
                "generation": self.gen_tab.collect()
            }
            
            scene_json_path = scene_dir / "scene.json"
            with open(scene_json_path, 'w') as f:
                json.dump(scene_json, f, indent=2)
            
            # Generate render commands
            render_commands = self._generate_render_commands(
                scene_name,
                curves_dest.name,
                rnd,
                scene_type
            )
            
            render_cmd_path = scene_dir / "render_commands.txt"
            with open(render_cmd_path, 'w') as f:
                f.write(render_commands)
            
            # Render and save preview image to the scene folder
            try:
                with self.renderer._mi_lock:
                    scene = mi.load_dict(sc_dict)
                    img = mi.render(scene, seed=0)
                    
                # Save render as PNG in the scene folder
                preview_path = scene_dir / "preview.png"
                mi.util.write_bitmap(str(preview_path), img)
                self.log(f"Saved preview render to {preview_path.name}")
            except Exception as e:
                self.log(f"Warning: Could not generate preview render: {e}")
            
            return str(scene_dir.resolve())

        def done(f: Future):
            try:
                scene_path = f.result()
                self.log(f"Scene saved to: {scene_path}")
                messagebox.showinfo("Save Scene", f"Scene saved successfully to:\n{scene_path}")
            except Exception as e:
                messagebox.showerror("Save Scene", f"Error saving scene: {e}")
                self.log(f"Error saving scene: {e}")

        self.executor.submit(task).add_done_callback(lambda f: self.after(0, done, f))

    def actions_save_scene(self):
        """Save complete Mitsuba scene with geometry, materials, and render commands (weave version)"""
        if not self._last_weave_curves or not Path(self._last_weave_curves).exists():
            messagebox.showerror("Save Scene", "No weave curves available. Please build weave first.")
            return
        
        curves_path = Path(self._last_weave_curves)
        scene_type = "weave"
        self.log(f"Saving {scene_type} scene...")

        cam = self.cam_tab.collect()
        env = self.env_tab.collect()
        rnd = self.render_tab.collect()

        def task():
            # Create scene folder with params and timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Build param string from key settings
            w_cfg = self.weave_tab.collect()
            param_parts = [w_cfg['family'], f"{w_cfg['Nwarp']}x{w_cfg['Nweft']}", 
                          f"E{w_cfg['EPC']:.1f}", f"P{w_cfg['PPC']:.1f}"]
            
            param_str = "_".join(param_parts)
            scene_name = f"{scene_type}_{param_str}_{timestamp}"
            
            scene_dir = _SCRIPT_DIR / "scenes" / scene_name
            scene_dir.mkdir(parents=True, exist_ok=True)
            
            # Copy curves file
            curves_dest = scene_dir / curves_path.name
            shutil.copy(curves_path, curves_dest)
            
            # Copy HDRI if it exists - resolve relative paths
            hdri_path = Path(env['hdri'])
            if not hdri_path.is_absolute() and not hdri_path.exists():
                hdri_path = _SCRIPT_DIR / env['hdri']
            if hdri_path.exists():
                hdri_dest = scene_dir / hdri_path.name
                if not hdri_dest.exists():
                    shutil.copy(hdri_path, hdri_dest)
            
            # Build BSDF dict
            import materials as MAT
            bsdf = MAT.build_bsdf(rnd['material_key'], rnd['params'])
            
            # Create scene dict
            sc_dict = scene_dict(
                curves_dest, bsdf,
                hdri_dest if hdri_path.exists() else env['hdri'],
                env['hdri_scale'],
                env['use_dir_lights'], env['show_hdri_bg'],
                env.get('hdri_rot_x', 0), env.get('hdri_rot_y', 0), env.get('hdri_rot_z', 0),
                cam['fov'], cam['yaw'], cam['pitch'],
                rnd['width'], rnd['height'], rnd['spp'],
                cam.get('dist_scale', DIST_SCALE_DEFAULT),
                cam.get('dist_override_cm', DIST_OVERRIDE_DEFAULT),
                env.get('key_intensity', 9.0), env.get('key_dir_x', -0.3),
                env.get('key_dir_y', -1.0), env.get('key_dir_z', -0.12),
                env.get('fill_intensity', 2.0), env.get('fill_dir_x', 0.6),
                env.get('fill_dir_y', 1.0), env.get('fill_dir_z', 0.18),
                env.get('rim_intensity', 1.2), env.get('rim_dir_x', 1.0),
                env.get('rim_dir_y', -0.25), env.get('rim_dir_z', 0.30)
            )
            
            # Save scene as XML
            scene_xml_path = scene_dir / "scene.xml"
            xml_content = self._generate_scene_xml(
                sc_dict, 
                curves_dest.name,
                hdri_dest.name if hdri_path.exists() else None
            )
            with open(scene_xml_path, 'w', encoding='utf-8') as f:
                f.write(xml_content)
            
            # Save scene parameters as JSON
            scene_json = {
                "type": scene_type,
                "timestamp": timestamp,
                "curves_file": curves_dest.name,
                "hdri_file": hdri_dest.name if hdri_path.exists() else None,
                "camera": cam,
                "environment": env,
                "render": rnd,
                "weave": w_cfg,
                "yarn_base": self.yarn_tab.collect(),
                "generation": self.gen_tab.collect()
            }
            
            scene_json_path = scene_dir / "scene.json"
            with open(scene_json_path, 'w') as f:
                json.dump(scene_json, f, indent=2)
            
            # Generate render commands
            render_commands = self._generate_render_commands(
                scene_name,
                curves_dest.name,
                rnd,
                scene_type
            )
            
            render_cmd_path = scene_dir / "render_commands.txt"
            with open(render_cmd_path, 'w') as f:
                f.write(render_commands)
            
            # Render and save preview image to the scene folder
            try:
                with self.renderer._mi_lock:
                    scene = mi.load_dict(sc_dict)
                    img = mi.render(scene, seed=0)
                    
                # Save render as PNG in the scene folder
                preview_path = scene_dir / "preview.png"
                mi.util.write_bitmap(str(preview_path), img)
                self.log(f"Saved preview render to {preview_path.name}")
            except Exception as e:
                self.log(f"Warning: Could not generate preview render: {e}")
            
            return str(scene_dir.resolve())

        def done(f: Future):
            try:
                scene_path = f.result()
                self.log(f"Scene saved to: {scene_path}")
                messagebox.showinfo("Save Scene", f"Scene saved successfully to:\n{scene_path}")
            except Exception as e:
                messagebox.showerror("Save Scene", f"Error saving scene: {e}")
                self.log(f"Error saving scene: {e}")

        self.executor.submit(task).add_done_callback(lambda f: self.after(0, done, f))

    def _generate_scene_xml(self, sc_dict: dict, curves_filename: str, hdri_filename: Optional[str]) -> str:
        """Generate Mitsuba XML scene from scene dictionary"""
        xml = ['<?xml version="1.0" encoding="utf-8"?>']
        xml.append('<scene version="3.0.0">')
        
        # Integrator
        intg = sc_dict.get('integrator', {})
        if intg:
            xml.append(f'    <integrator type="{intg.get("type", "path")}">')
            for k, v in intg.items():
                if k == 'type':
                    continue
                if isinstance(v, bool):
                    xml.append(f'        <boolean name="{k}" value="{str(v).lower()}"/>')
                elif isinstance(v, int):
                    xml.append(f'        <integer name="{k}" value="{v}"/>')
                else:
                    xml.append(f'        <float name="{k}" value="{v}"/>')
            xml.append('    </integrator>')
        
        # Sensor
        sensor = sc_dict.get('sensor', {})
        if sensor:
            xml.append(f'    <sensor type="{sensor.get("type", "perspective")}">')
            
            # Camera transform
            if 'to_world' in sensor:
                xml.append('        <transform name="to_world">')
                mat = sensor['to_world'].matrix.numpy().flatten()
                mat_str = ' '.join(f'{x:.9g}' for x in mat)
                xml.append(f'            <matrix value="{mat_str}"/>')
                xml.append('        </transform>')
            
            # FOV and other sensor params
            if 'fov' in sensor:
                xml.append(f'        <float name="fov" value="{sensor["fov"]}"/>')
            if 'fov_axis' in sensor:
                xml.append(f'        <string name="fov_axis" value="{sensor["fov_axis"]}"/>')
            
            # Sampler
            sampler = sensor.get('sampler', {})
            if sampler:
                xml.append(f'        <sampler type="{sampler.get("type", "independent")}">')
                if 'sample_count' in sampler:
                    xml.append(f'            <integer name="sample_count" value="{sampler["sample_count"]}"/>')
                xml.append('        </sampler>')
            
            # Film
            film = sensor.get('film', {})
            if film:
                xml.append(f'        <film type="{film.get("type", "hdrfilm")}">')
                if 'width' in film:
                    xml.append(f'            <integer name="width" value="{film["width"]}"/>')
                if 'height' in film:
                    xml.append(f'            <integer name="height" value="{film["height"]}"/>')
                if 'pixel_format' in film:
                    xml.append(f'            <string name="pixel_format" value="{film["pixel_format"]}"/>')
                if 'component_format' in film:
                    xml.append(f'            <string name="component_format" value="{film["component_format"]}"/>')
                
                # RFilter
                rfilter = film.get('rfilter', {})
                if rfilter:
                    xml.append(f'            <rfilter type="{rfilter.get("type", "gaussian")}">')
                    for k, v in rfilter.items():
                        if k != 'type':
                            xml.append(f'                <float name="{k}" value="{v}"/>')
                    xml.append('            </rfilter>')
                
                xml.append('        </film>')
            
            xml.append('    </sensor>')
        
        # Environment emitter
        if 'env' in sc_dict:
            env = sc_dict['env']
            env_type = env.get('type', 'constant')
            xml.append(f'    <emitter type="{env_type}">')
            
            if env_type == 'envmap' and hdri_filename:
                xml.append(f'        <string name="filename" value="{hdri_filename}"/>')
            
            if 'scale' in env:
                scale_val = env['scale']
                if isinstance(scale_val, (list, tuple)):
                    scale_val = scale_val[0] if scale_val else 1.0
                xml.append(f'        <float name="scale" value="{scale_val}"/>')
            
            if 'to_world' in env:
                xml.append('        <transform name="to_world">')
                mat = env['to_world'].matrix.numpy().flatten()
                mat_str = ' '.join(f'{x:.9g}' for x in mat)
                xml.append(f'            <matrix value="{mat_str}"/>')
                xml.append('        </transform>')
            
            if 'radiance' in env:
                rad = env['radiance']
                if 'value' in rad:
                    val = rad['value']
                    if isinstance(val, (list, tuple)) and len(val) >= 3:
                        xml.append(f'        <rgb name="radiance" value="{val[0]}, {val[1]}, {val[2]}"/>')
            
            xml.append('    </emitter>')
        
        # Directional lights
        for light_key in ['key', 'fill', 'rim']:
            if light_key in sc_dict:
                light = sc_dict[light_key]
                xml.append(f'    <emitter type="{light.get("type", "directional")}">')
                
                if 'direction' in light:
                    d = light['direction']
                    xml.append(f'        <vector name="direction" value="{d[0]}, {d[1]}, {d[2]}"/>')
                
                if 'irradiance' in light:
                    irr = light['irradiance']
                    if 'value' in irr:
                        val = irr['value']
                        if isinstance(val, (list, tuple)) and len(val) >= 3:
                            xml.append(f'        <rgb name="irradiance" value="{val[0]}, {val[1]}, {val[2]}"/>')
                
                xml.append('    </emitter>')
        
        # Curves shape with BSDF
        curves = sc_dict.get('curves', {})
        if curves:
            xml.append(f'    <shape type="{curves.get("type", "linearcurve")}">')
            xml.append(f'        <string name="filename" value="{curves_filename}"/>')
            
            # BSDF
            bsdf = curves.get('bsdf', {})
            if bsdf:
                bsdf_type = bsdf.get('type', 'diffuse')
                xml.append(f'        <bsdf type="{bsdf_type}">')
                
                for k, v in bsdf.items():
                    if k == 'type':
                        continue
                    
                    # Handle nested dictionaries (like sigma_a, reflectance, etc)
                    if isinstance(v, dict):
                        sub_type = v.get('type', 'rgb')
                        if 'value' in v:
                            val = v['value']
                            if isinstance(val, (list, tuple)) and len(val) >= 3:
                                xml.append(f'            <rgb name="{k}" value="{val[0]}, {val[1]}, {val[2]}"/>')
                            else:
                                xml.append(f'            <float name="{k}" value="{val}"/>')
                    elif isinstance(v, bool):
                        xml.append(f'            <boolean name="{k}" value="{str(v).lower()}"/>')
                    elif isinstance(v, (int, float)):
                        xml.append(f'            <float name="{k}" value="{v}"/>')
                    elif isinstance(v, str):
                        xml.append(f'            <string name="{k}" value="{v}"/>')
                
                xml.append('        </bsdf>')
            
            xml.append('    </shape>')
        
        xml.append('</scene>')
        return '\n'.join(xml)

    def _generate_render_commands(self, scene_name: str, curves_name: str, 
                                   rnd_cfg: dict, scene_type: str) -> str:
        """Generate render commands text file"""
        variant = "cuda_ad_rgb"
        try:
            v = mi.variant()
            if v:
                variant = v
        except:
            pass
        
        commands = f"""# Render commands for {scene_name}
# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

# Scene Type: {scene_type}
# Curves: {curves_name}
# Resolution: {rnd_cfg['width']}x{rnd_cfg['height']}
# SPP: {rnd_cfg['spp']}
# Material: {rnd_cfg.get('material_key', 'unknown')}
# Variant: {variant}

# ========================================
# Command Line Rendering (Mitsuba CLI)
# ========================================

# Basic render to PNG
mitsuba -v {variant} scene.xml -o output.png

# High quality render to EXR (HDR)
mitsuba -v {variant} scene.xml -o output.exr

# Render with specific thread count
mitsuba -v {variant} -t 8 scene.xml -o output.png

# ========================================
# Python Script Rendering
# ========================================

# Windows PowerShell:
python -c "import mitsuba as mi; mi.set_variant('{variant}'); scene = mi.load_file('scene.xml'); img = mi.render(scene); mi.util.write_bitmap('output.png', img)"

# Python script (save as render.py):
'''
import mitsuba as mi
mi.set_variant('{variant}')

scene = mi.load_file('scene.xml')
img = mi.render(scene, seed=0)

# Save as PNG
mi.util.write_bitmap('output.png', img)

# Or save as EXR for HDR
mi.util.write_bitmap('output.exr', img)
'''

# ========================================
# Batch Rendering Multiple Views
# ========================================

# Python script for multiple camera angles (save as render_views.py):
'''
import mitsuba as mi
import numpy as np

mi.set_variant('{variant}')
scene = mi.load_file('scene.xml')

# Render different camera angles
yaw_angles = [0, 45, 90, 135, 180]
for yaw in yaw_angles:
    params = mi.traverse(scene)
    # Update camera rotation (simplified - adjust to your scene structure)
    img = mi.render(scene, seed=0)
    mi.util.write_bitmap(f'output_yaw{{yaw}}.png', img)
    print(f'Rendered yaw {{yaw}}')
'''

# ========================================
# Notes
# ========================================

# - Ensure Mitsuba is installed and in PATH for CLI rendering
# - For GPU rendering, use cuda variants (cuda_ad_rgb, cuda_ad_spectral)
# - For CPU rendering, use llvm or scalar variants
# - Increase SPP for better quality but longer render times
# - scene.xml contains all scene parameters
# - scene.json contains UI settings for re-loading in the app

"""
        return commands



    # ---------- Shutdown ----------
    def on_close(self):
        try:
            self.executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        try:
            self.render_executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        try:
            dr.flush_malloc_cache()
        except Exception:
            pass
        self.destroy()

# ==================== Entry ====================
if __name__ == "__main__":
    import sys
    import traceback
    
    # Create a log file to capture errors
    log_file = Path(__file__).parent / "crash_log.txt"
    
    def log_exception(exc_type, exc_value, exc_tb):
        """Log any unhandled exception to file."""
        with open(log_file, 'a') as f:
            f.write(f"\n{'='*50}\n")
            f.write(f"UNHANDLED EXCEPTION at {datetime.now()}\n")
            traceback.print_exception(exc_type, exc_value, exc_tb, file=f)
        # Also print to console
        traceback.print_exception(exc_type, exc_value, exc_tb)
    
    sys.excepthook = log_exception
    
    try:
        with open(log_file, 'a') as f:
            f.write(f"\n{'='*50}\n")
            f.write(f"App starting at {datetime.now()}\n")
        
        app = YarnWeaveApp()
        app.mainloop()
        
        with open(log_file, 'a') as f:
            f.write(f"App closed normally at {datetime.now()}\n")
            
    except Exception as e:
        with open(log_file, 'a') as f:
            f.write(f"\n{'='*50}\n")
            f.write(f"FATAL ERROR at {datetime.now()}: {e}\n")
            traceback.print_exc(file=f)
        print(f"FATAL ERROR: {e}")
        traceback.print_exc()
        input("Press Enter to exit...")
        sys.exit(1)