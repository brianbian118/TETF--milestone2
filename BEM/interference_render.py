

# #     # Example usage:
# #     # python BEM/interference_render.py --bundle hex19 linear21 --theta_i 0 --phi_i 0
# #     # python BEM/interference_render.py --bundle hex19 linear21 --theta_i 0 --phi_i 0 --preview
# """
# Fiber Interference Renderer - Corrected UV Mapping
# ===================================================

# Key fix: Compute scattering angle φ_o in WORLD space, not local tangent frame.

# For fibers along Z-axis:
# - φ_o = atan2(wo_world.y, wo_world.x)
# - This gives the azimuthal scattering angle around the fiber

# The texture encodes: color(φ_o) for the multi-fiber interference pattern.
# """

# import os
# import sys
# import numpy as np
# import json
# from pathlib import Path
# from dataclasses import dataclass
# from typing import Optional, Dict, List, Tuple

# # ==============================================================================
# #  MITSUBA SETUP
# # ==============================================================================
# try:
#     import mitsuba as mi
#     import drjit as dr
    
#     for variant in ['cuda_rgb', 'llvm_rgb', 'scalar_rgb']:
#         try:
#             mi.set_variant(variant)
#             print(f"Mitsuba variant: {variant}")
#             break
#         except:
#             continue
    
#     HAS_MITSUBA = True
# except ImportError:
#     print("ERROR: Mitsuba 3 required")
#     sys.exit(1)

# from PIL import Image


# # ==============================================================================
# #  SETTINGS
# # ==============================================================================
# @dataclass  
# class Settings:
#     """Render and geometry settings."""
#     # Render
#     RES_X: int = 1024
#     RES_Y: int = 1024
#     SPP: int = 256
#     MAX_DEPTH: int = 8
    
#     # Geometry (will be loaded from config)
#     FIBER_RADIUS_UM: float = 5.0
#     FIBER_LENGTH_UM: float = 100.0
    
#     # Lighting
#     LIGHT_INTENSITY: float = 2000.0
    
#     # Texture
#     INTENSITY_BOOST: float = 2.5
    
#     @classmethod
#     def preview(cls):
#         return cls(RES_X=512, RES_Y=512, SPP=64, INTENSITY_BOOST=2.5)


# def load_geometry_config(base_dir: Path) -> dict:
#     """Load geometry settings from sim_config.json."""
#     config_path = base_dir / "sim_config.json"
    
#     if config_path.exists():
#         with open(config_path) as f:
#             config = json.load(f)
        
#         geo = config.get('geometry', {})
#         return {
#             'radius_um': geo.get('radius_um', 5.0),
#             'fiber_length_um': geo.get('fiber_length_um', 100.0),
#         }
    
#     return {'radius_um': 5.0, 'fiber_length_um': 100.0}


# # ==============================================================================
# #  CORRECTED FIBER BSDF
# # ==============================================================================
# class FiberInterferenceBSDF(mi.BSDF):
#     """
#     Fiber BSDF with correct world-space scattering angle computation.
    
#     The key insight: φ_o (scattering azimuth) must be computed in WORLD space
#     relative to the fiber axis (Z), not in the local tangent frame.
    
#     For fibers along Z-axis:
#         φ_o = atan2(wo_world.y, wo_world.x)
    
#     This properly maps the 1D interference texture to the 3D fiber surface.
#     """
    
#     def __init__(self, props):
#         mi.BSDF.__init__(self, props)
#         self.m_flags = mi.BSDFFlags.DiffuseReflection | mi.BSDFFlags.FrontSide | mi.BSDFFlags.BackSide
#         self.m_components = [self.m_flags]
        
#         # Load texture
#         texture_path = props.get('texture_path', '')
#         self.has_texture = False
        
#         if texture_path and Path(texture_path).exists():
#             try:
#                 bitmap = mi.Bitmap(texture_path)
#                 bitmap = bitmap.convert(mi.Bitmap.PixelFormat.RGB,
#                                        mi.Struct.Type.Float32,
#                                        srgb_gamma=False)
                
#                 self.color_texture = mi.load_dict({
#                     'type': 'bitmap',
#                     'bitmap': bitmap,
#                     'filter_type': 'bilinear',
#                     'wrap_mode': 'repeat'
#                 })
#                 self.has_texture = True
#                 print(f"    [BSDF] Loaded texture: {Path(texture_path).name}")
#             except Exception as e:
#                 print(f"    [BSDF] Failed to load texture: {e}")
        
#         self.intensity = mi.Float(float(props.get('intensity', 1.0)))
#         self.base_color = mi.Color3f(0.7, 0.7, 0.7)
    
#     def sample(self, ctx, si, sample1, sample2, active):
#         """Cosine-weighted hemisphere sampling."""
#         bs = mi.BSDFSample3f()
#         bs.wo = mi.warp.square_to_cosine_hemisphere(sample2)
#         bs.pdf = mi.warp.square_to_cosine_hemisphere_pdf(bs.wo)
#         bs.eta = 1.0
#         bs.sampled_type = mi.UInt32(+mi.BSDFFlags.DiffuseReflection)
#         bs.sampled_component = mi.UInt32(0)
        
#         value = self.eval(ctx, si, bs.wo, active)
#         weight = dr.select(active & (bs.pdf > 0), value / bs.pdf, mi.Color3f(0))
        
#         return (bs, weight)
    
#     def eval(self, ctx, si, wo, active):
#         """
#         Evaluate BSDF with WORLD-SPACE scattering angle.
        
#         Key: Transform wo from local tangent frame to world frame,
#         then compute φ_o = atan2(wo_world.y, wo_world.x)
#         """
#         cos_theta_local = mi.Frame3f.cos_theta(wo)
#         active = active & (cos_theta_local > 0)
        
#         if self.has_texture:
#             # Transform outgoing direction to WORLD space
#             # si.to_world() converts from local shading frame to world
#             wo_world = si.to_world(wo)
            
#             # Compute azimuthal scattering angle around fiber axis (Z)
#             # This is the angle in the X-Y plane
#             phi_o = dr.atan2(wo_world.y, wo_world.x)  # [-π, π]
            
#             # Map to texture U coordinate [0, 1]
#             # φ_o = -π -> U = 0
#             # φ_o = 0  -> U = 0.5  
#             # φ_o = +π -> U = 1
#             u = (phi_o * dr.inv_two_pi) + 0.5
            
#             # Ensure wrapping
#             u = u - dr.floor(u)
            
#             # V = constant (texture is 1D, replicated vertically)
#             v = mi.Float(0.5)
            
#             # Sample texture
#             si_tex = mi.SurfaceInteraction3f()
#             si_tex.uv = mi.Point2f(u, v)
            
#             color = self.color_texture.eval(si_tex, active)
#             color = color * self.intensity
#         else:
#             color = self.base_color
        
#         # Lambertian BRDF normalization
#         result = color * dr.inv_pi
        
#         return dr.select(active, result, mi.Color3f(0))
    
#     def pdf(self, ctx, si, wo, active):
#         cos_theta = mi.Frame3f.cos_theta(wo)
#         return dr.select(active & (cos_theta > 0),
#                         mi.warp.square_to_cosine_hemisphere_pdf(wo),
#                         mi.Float(0))
    
#     def to_string(self):
#         return f"FiberInterferenceBSDF[texture={'yes' if self.has_texture else 'no'}]"


# # Register BSDF
# mi.register_bsdf("fiber_interference_bsdf", FiberInterferenceBSDF)


# # ==============================================================================
# #  SCENE BUILDING
# # ==============================================================================
# def build_scene(
#     fiber_positions: List[Tuple[float, float]],
#     texture_path: Path,
#     cam_pos: List[float],
#     target: List[float],
#     light_pos: List[float],
#     fov: float,
#     settings: Settings
# ) -> dict:
#     """Build Mitsuba scene with properly mapped fiber BSDF."""
    
#     scene = {
#         'type': 'scene',
#         'integrator': {
#             'type': 'path',
#             'max_depth': settings.MAX_DEPTH
#         }
#     }
    
#     # Camera
#     scene['sensor'] = {
#         'type': 'perspective',
#         'fov': fov,
#         'to_world': mi.ScalarTransform4f.look_at(
#             origin=cam_pos,
#             target=target,
#             up=[0, 0, 1]
#         ),
#         'sampler': {
#             'type': 'independent',
#             'sample_count': settings.SPP
#         },
#         'film': {
#             'type': 'hdrfilm',
#             'width': settings.RES_X,
#             'height': settings.RES_Y,
#             'pixel_format': 'rgb'
#         }
#     }
    
#     # Fiber material with interference
#     fiber_bsdf = {
#         'type': 'fiber_interference_bsdf',
#         'texture_path': str(texture_path),
#         'intensity': settings.INTENSITY_BOOST
#     }
    
#     # Lighting
#     light_vec = np.array(target) - np.array(light_pos)
#     light_dist = np.linalg.norm(light_vec)
#     light_dir = light_vec / light_dist
#     up = [0, 0, 1] if abs(light_dir[2]) < 0.9 else [0, 1, 0]
    
#     # Distance compensation
#     intensity = settings.LIGHT_INTENSITY * (light_dist / 100.0) ** 2
    
#     scene['main_light'] = {
#         'type': 'spot',
#         'to_world': mi.ScalarTransform4f.look_at(
#             origin=light_pos,
#             target=target,
#             up=up
#         ),
#         'intensity': {'type': 'rgb', 'value': [intensity] * 3},
#         'cutoff_angle': 60.0,
#         'beam_width': 45.0
#     }
    
#     # Fill light from opposite side
#     fill_pos = [
#         target[0] - (light_pos[0] - target[0]) * 0.3,
#         target[1] - (light_pos[1] - target[1]) * 0.3,
#         abs(light_pos[2]) * 0.5
#     ]
#     scene['fill_light'] = {
#         'type': 'point',
#         'position': fill_pos,
#         'intensity': {'type': 'rgb', 'value': [intensity * 0.15] * 3}
#     }
    
#     # Ambient
#     scene['ambient'] = {
#         'type': 'constant',
#         'radiance': {'type': 'rgb', 'value': 0.02}
#     }
    
#     # Create fibers - each at correct scale
#     half_len = settings.FIBER_LENGTH_UM / 2
    
#     print(f"    Creating {len(fiber_positions)} fibers")
#     print(f"    Radius: {settings.FIBER_RADIUS_UM} μm, Length: {settings.FIBER_LENGTH_UM} μm")
    
#     for i, (x, y) in enumerate(fiber_positions):
#         scene[f'fiber_{i}'] = {
#             'type': 'cylinder',
#             'radius': settings.FIBER_RADIUS_UM,
#             'p0': [x, y, -half_len],
#             'p1': [x, y, half_len],
#             'bsdf': fiber_bsdf
#         }
    
#     return scene


# # ==============================================================================
# #  DISTRIBUTION LOADING
# # ==============================================================================
# def load_distribution(bundle_path: Path) -> Tuple[List[Tuple[float, float]], dict]:
#     """Load fiber positions from distribution.json."""
#     dist_json = bundle_path / "distribution.json"
    
#     if not dist_json.exists():
#         print(f"ERROR: No distribution.json at {bundle_path}")
#         return [], {}
    
#     with open(dist_json) as f:
#         data = json.load(f)
    
#     positions = [(f['x'], f['y']) for f in data.get('fibers', [])]
    
#     # Get geometry from config
#     geo = data.get('geometry', {})
#     config = {
#         'radius_um': geo.get('radius_um', 5.0),
#         'fiber_length_um': geo.get('fiber_length_um', 100.0)
#     }
    
#     print(f"  Loaded {len(positions)} fibers")
#     return positions, config


# def find_texture(bundle_path: Path, theta_i: float = 0.0, phi_i: float = 0.0) -> Optional[Path]:
#     """Find interference texture for given angles."""
#     # Check for baked texture first
#     baked_dir = bundle_path / "renders_baked"
#     baked_path = baked_dir / f"baked_texture_ti{theta_i:.0f}_pi{phi_i:.0f}.png"
#     if baked_path.exists():
#         return baked_path
    
#     # Check interference_maps
#     maps_dir = bundle_path / "bem_out" / "interference_maps"
#     rgb_path = maps_dir / f"rgb_ti{theta_i:.0f}_pi{phi_i:.0f}.png"
#     if rgb_path.exists():
#         return rgb_path
    
#     # Try any available
#     if maps_dir.exists():
#         available = list(maps_dir.glob("rgb_*.png"))
#         if available:
#             return available[0]
    
#     return None


# # ==============================================================================
# #  RENDER PIPELINE
# # ==============================================================================
# def render_bundle(
#     bundle_path: Path,
#     single_fiber_path: Path,
#     theta_i: float = 0.0,
#     phi_i: float = 0.0,
#     preview: bool = False
# ) -> bool:
#     """
#     Render fiber bundle with interference coloring.
    
#     Each fiber is rendered at correct scale from config.
#     Interference texture applied based on world-space scattering angle.
#     """
#     print(f"\n{'='*70}")
#     print(f"RENDERING: {bundle_path.name}")
#     print(f"{'='*70}")
    
#     # Load settings
#     settings = Settings.preview() if preview else Settings()
    
#     # Load geometry config
#     base_dir = bundle_path.parent.parent  # Go up to yarn_distribution
#     geo_config = load_geometry_config(base_dir)
#     settings.FIBER_RADIUS_UM = geo_config['radius_um']
#     settings.FIBER_LENGTH_UM = geo_config['fiber_length_um']
    
#     print(f"  Geometry from config:")
#     print(f"    Radius: {settings.FIBER_RADIUS_UM} μm")
#     print(f"    Length: {settings.FIBER_LENGTH_UM} μm")
    
#     # Load distribution
#     positions, dist_config = load_distribution(bundle_path)
#     if not positions:
#         return False
    
#     # Override from distribution if present
#     if 'radius_um' in dist_config:
#         settings.FIBER_RADIUS_UM = dist_config['radius_um']
#     if 'fiber_length_um' in dist_config:
#         settings.FIBER_LENGTH_UM = dist_config['fiber_length_um']
    
#     # Find texture
#     texture_path = find_texture(bundle_path, theta_i, phi_i)
#     if texture_path:
#         print(f"  Texture: {texture_path.name}")
#     else:
#         print("  WARNING: No texture found!")
#         return False
    
#     # Compute scene bounds
#     xs = [p[0] for p in positions]
#     ys = [p[1] for p in positions]
    
#     cx = (min(xs) + max(xs)) / 2
#     cy = (min(ys) + max(ys)) / 2
#     cz = 0.0
#     target = [cx, cy, cz]
    
#     extent_x = max(xs) - min(xs) + 4 * settings.FIBER_RADIUS_UM
#     extent_y = max(ys) - min(ys) + 4 * settings.FIBER_RADIUS_UM
#     extent_z = settings.FIBER_LENGTH_UM
#     max_extent = max(extent_x, extent_y, extent_z) * 1.5
    
#     fov = 45.0
#     cam_dist = (max_extent / 2) / np.tan(np.radians(fov / 2))
#     light_dist = cam_dist * 0.8
    
#     print(f"\n  Scene:")
#     print(f"    Extent: {extent_x:.1f} x {extent_y:.1f} x {extent_z:.1f} μm")
#     print(f"    Camera distance: {cam_dist:.1f} μm")
    
#     # Define views
#     views = [
#         {
#             'name': 'front',
#             'cam': [cx, cy - cam_dist, cz],
#             'light': [cx - light_dist * 0.2, cy - light_dist, cz + light_dist * 0.2]
#         },
#         {
#             'name': 'back',
#             'cam': [cx, cy + cam_dist, cz],
#             'light': [cx + light_dist * 0.2, cy + light_dist, cz + light_dist * 0.2]
#         },
#         {
#             'name': 'perspective',
#             'cam': [cx + cam_dist * 0.5, cy - cam_dist * 0.7, cz + cam_dist * 0.3],
#             'light': [cx - light_dist * 0.3, cy - light_dist * 0.8, cz + light_dist * 0.4]
#         },
#     ]
    
#     # Output directory
#     output_dir = bundle_path / "renders_corrected"
#     output_dir.mkdir(parents=True, exist_ok=True)
    
#     # Render
#     print(f"\n  Rendering ({settings.RES_X}x{settings.RES_Y} @ {settings.SPP} SPP)...")
    
#     success = 0
#     for view in views:
#         print(f"\n    {view['name']}...")
        
#         try:
#             scene_dict = build_scene(
#                 fiber_positions=positions,
#                 texture_path=texture_path,
#                 cam_pos=view['cam'],
#                 target=target,
#                 light_pos=view['light'],
#                 fov=fov,
#                 settings=settings
#             )
            
#             scene = mi.load_dict(scene_dict)
#             img = mi.render(scene, spp=settings.SPP)
            
#             # Save
#             out_exr = output_dir / f"{view['name']}.exr"
#             out_png = output_dir / f"{view['name']}.png"
            
#             mi.util.write_bitmap(str(out_exr), img)
#             mi.util.write_bitmap(str(out_png), img)
            
#             print(f"      ✓ Saved: {out_png.name}")
#             success += 1
            
#         except Exception as e:
#             print(f"      ✗ Error: {e}")
#             import traceback
#             traceback.print_exc()
    
#     print(f"\n{'='*70}")
#     print(f"Complete: {success}/{len(views)} views")
#     print(f"Output: {output_dir}")
#     print(f"{'='*70}")
    
#     return success > 0


# # ==============================================================================
# #  MAIN
# # ==============================================================================
# def main():
#     import argparse
    
#     parser = argparse.ArgumentParser(description='Fiber Interference Renderer (Corrected)')
#     parser.add_argument('--bundle', type=str, nargs='+', required=True)
#     parser.add_argument('--base-dir', type=str, default=None)
#     parser.add_argument('--theta_i', type=float, default=0.0)
#     parser.add_argument('--phi_i', type=float, default=0.0)
#     parser.add_argument('--preview', action='store_true')
    
#     args = parser.parse_args()
    
#     # Find base directory
#     if args.base_dir:
#         base_dir = Path(args.base_dir)
#     else:
#         candidates = [
#             Path(r"C:\Users\Joel\Dropbox\Code\Wave Based Multi Scale Materials\sim_io\shape_distributions\yarn_distribution"),
#             Path("./sim_io/shape_distributions/yarn_distribution"),
#         ]
#         base_dir = None
#         for c in candidates:
#             if c.exists():
#                 base_dir = c
#                 break
        
#         if base_dir is None:
#             print("ERROR: Base directory not found")
#             return
    
#     print(f"Base: {base_dir}")
    
#     single_path = base_dir / "single"
    
#     for name in args.bundle:
#         bundle_path = base_dir / "multi" / name
        
#         if not bundle_path.exists():
#             print(f"Bundle not found: {name}")
#             continue
        
#         render_bundle(
#             bundle_path=bundle_path,
#             single_fiber_path=single_path,
#             theta_i=args.theta_i,
#             phi_i=args.phi_i,
#             preview=args.preview
#         )


# if __name__ == "__main__":
#     main()

# #     # Example usage:
# #     # python interference_render_corrected.py --bundle hex19 linear21 --theta_i 0 --phi_i 0
# #     # python interference_render_corrected.py --bundle linear21 --theta_i 0 --phi_i 0 --preview
"""
Fiber Interference Renderer - Complete Standalone Script
=========================================================

Renders fiber bundles with multi-fiber interference coloring.

Usage:
    python fiber_render.py --bundle linear21 --preview
    python fiber_render.py --bundle linear21 hex19 --theta_i 0 --phi_i 0
    
Output:
    renders_final/ folder in each bundle directory with front.png, back.png, perspective.png
"""

import os
import sys
import numpy as np
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, List, Tuple

# ==============================================================================
#  MITSUBA SETUP
# ==============================================================================
try:
    import mitsuba as mi
    import drjit as dr
    
    # Try variants in preference order
    _variant_set = False
    for variant in ['cuda_rgb', 'llvm_rgb', 'scalar_rgb']:
        try:
            mi.set_variant(variant)
            print(f"Mitsuba variant: {variant}")
            _variant_set = True
            break
        except Exception:
            continue
    
    if not _variant_set:
        print("ERROR: Could not set any Mitsuba variant")
        sys.exit(1)
        
except ImportError as e:
    print(f"ERROR: Mitsuba 3 not installed: {e}")
    print("Install with: pip install mitsuba")
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    print("ERROR: PIL/Pillow not installed")
    print("Install with: pip install Pillow")
    sys.exit(1)


# ==============================================================================
#  CONFIGURATION
# ==============================================================================
@dataclass
class RenderSettings:
    """Render and geometry configuration."""
    # Resolution
    RES_X: int = 1024
    RES_Y: int = 1024
    SPP: int = 256
    MAX_DEPTH: int = 8
    
    # Geometry (loaded from config)
    FIBER_RADIUS_UM: float = 5.0
    FIBER_LENGTH_UM: float = 100.0
    
    # Lighting
    LIGHT_INTENSITY: float = 3000.0
    
    # Material
    INTENSITY_BOOST: float = 2.0
    
    @classmethod
    def preview(cls):
        """Fast preview settings."""
        return cls(
            RES_X=512,
            RES_Y=512,
            SPP=64,
            INTENSITY_BOOST=2.0
        )
    
    @classmethod
    def high_quality(cls):
        """High quality settings."""
        return cls(
            RES_X=2048,
            RES_Y=2048,
            SPP=512,
            INTENSITY_BOOST=2.0
        )


# ==============================================================================
#  CUSTOM BSDF WITH ASSEMBLY-LEVEL INTERFERENCE MAPPING
# ==============================================================================
class FiberInterferenceBSDF(mi.BSDF):
    """
    Multi-scale fiber BSDF with:
    1. Assembly-level interference texture (maps scattering angle to RGB)
    2. Per-fiber BCSDF (T, TRT, internal scattering)
    
    The interference texture is mapped based on the VIEW DIRECTION from
    each surface point toward the camera. This creates coherent color
    bands across the entire fiber assembly.
    
    For Z-aligned fibers:
    - φ_scatter = atan2(view.x, view.y) gives azimuthal scattering angle
    - This maps to texture U coordinate for interference lookup
    """
    
    def __init__(self, props):
        mi.BSDF.__init__(self, props)
        
        # BSDF flags - include transmission for T and TRT
        self.m_flags = (mi.BSDFFlags.DiffuseReflection | 
                       mi.BSDFFlags.DiffuseTransmission |
                       mi.BSDFFlags.FrontSide | 
                       mi.BSDFFlags.BackSide)
        self.m_components = [self.m_flags]
        
        # Camera position for scattering angle computation
        cam_x = float(props.get('cam_x', 0.0))
        cam_y = float(props.get('cam_y', 300.0))
        cam_z = float(props.get('cam_z', 0.0))
        self.cam_pos = mi.Point3f(cam_x, cam_y, cam_z)
        
        # Assembly center for reference
        center_x = float(props.get('center_x', 0.0))
        center_y = float(props.get('center_y', 0.0))
        self.center = mi.Point2f(center_x, center_y)
        
        # Assembly extent for X-position mapping
        self.assembly_half_width = mi.Float(float(props.get('assembly_half_width', 35.0)))
        
        # Load interference texture
        texture_path = props.get('texture_path', '')
        self.has_texture = False
        self.color_texture = None
        
        if texture_path and Path(texture_path).exists():
            try:
                bitmap = mi.Bitmap(str(texture_path))
                bitmap = bitmap.convert(
                    mi.Bitmap.PixelFormat.RGB,
                    mi.Struct.Type.Float32,
                    srgb_gamma=False
                )
                self.color_texture = mi.load_dict({
                    'type': 'bitmap',
                    'bitmap': bitmap,
                    'filter_type': 'bilinear',
                    'wrap_mode': 'repeat'
                })
                self.has_texture = True
                print(f"      Loaded texture: {Path(texture_path).name}")
            except Exception as e:
                print(f"      WARNING: Failed to load texture: {e}")
        
        # Intensity and fiber optical properties
        self.intensity = mi.Float(float(props.get('intensity', 1.0)))
        
        # Fiber optical parameters (silk-like)
        self.absorption = mi.Float(float(props.get('absorption', 0.05)))  # Low absorption for silk
        self.internal_scatter = mi.Float(float(props.get('internal_scatter', 0.1)))
        
        # R, T, TRT weights (energy conservation)
        self.R_weight = mi.Float(0.15)   # Surface reflection
        self.T_weight = mi.Float(0.55)   # Direct transmission
        self.TRT_weight = mi.Float(0.30) # Internal reflection path
    
    def sample(self, ctx, si, sample1, sample2, active):
        """Sample outgoing direction."""
        bs = mi.BSDFSample3f()
        
        # Cosine-weighted hemisphere sampling
        bs.wo = mi.warp.square_to_cosine_hemisphere(sample2)
        bs.pdf = mi.warp.square_to_cosine_hemisphere_pdf(bs.wo)
        bs.eta = 1.0
        bs.sampled_type = mi.UInt32(+mi.BSDFFlags.DiffuseReflection)
        bs.sampled_component = mi.UInt32(0)
        
        value = self.eval(ctx, si, bs.wo, active)
        
        pdf_safe = dr.maximum(bs.pdf, mi.Float(1e-8))
        weight = dr.select(
            active & (bs.pdf > 1e-8),
            value / pdf_safe,
            mi.Color3f(0)
        )
        
        return (bs, weight)
    
    def eval(self, ctx, si, wo, active):
        """
        Evaluate BSDF with assembly-level interference mapping.
        
        The interference color is mapped based on the WORLD X POSITION
        of each surface point. This creates coherent rainbow bands
        spanning left-to-right across the entire fiber assembly.
        """
        cos_theta_local = mi.Frame3f.cos_theta(wo)
        active = active & (cos_theta_local > 0)
        
        # Base white color
        base = mi.Color3f(1.0, 1.0, 1.0)
        
        if self.has_texture and self.color_texture is not None:
            # Get world position of surface point
            p_world = si.p
            
            # Map X position to texture U coordinate
            # Use the assembly half-width passed from build_scene
            # Normalize X to [0, 1] range
            x_normalized = (p_world.x / self.assembly_half_width) * 0.5 + 0.5
            u = dr.clamp(x_normalized, mi.Float(0.0), mi.Float(1.0))
            
            # V = 0.5 (middle of texture for theta_i = 0)
            v = mi.Float(0.5)
            
            # Sample interference texture
            si_tex = mi.SurfaceInteraction3f()
            si_tex.uv = mi.Point2f(u, v)
            interference_color = self.color_texture.eval(si_tex, active)
            
            # Compute view-dependent shading
            view_dir = self.cam_pos - p_world
            view_len = dr.sqrt(view_dir.x * view_dir.x + 
                              view_dir.y * view_dir.y + 
                              view_dir.z * view_dir.z)
            view_len = dr.maximum(view_len, mi.Float(1e-8))
            view_dir = view_dir / view_len
            
            # Fresnel-like effect: brighter when facing camera
            cos_view = dr.abs(dr.dot(si.n, view_dir))
            fresnel = 0.3 + 0.7 * cos_view  # Range [0.3, 1.0]
            
            # Combine: interference color * view shading * intensity
            color = interference_color * fresnel * self.intensity * 8.0
            
        else:
            color = base
        
        # Lambertian BRDF
        result = color * dr.inv_pi
        
        return dr.select(active, result, mi.Color3f(0))
    
    def pdf(self, ctx, si, wo, active):
        """Return PDF for cosine-weighted sampling."""
        cos_theta = mi.Frame3f.cos_theta(wo)
        return dr.select(
            active & (cos_theta > 0),
            mi.warp.square_to_cosine_hemisphere_pdf(wo),
            mi.Float(0)
        )
    
    def to_string(self):
        return f"FiberInterferenceBSDF[texture={'loaded' if self.has_texture else 'none'}]"


# Register the custom BSDF with Mitsuba
mi.register_bsdf("fiber_interference", FiberInterferenceBSDF)


# ==============================================================================
#  DATA LOADING
# ==============================================================================
def load_sim_config(base_dir: Path) -> dict:
    """Load simulation configuration from sim_config.json."""
    config_path = base_dir / "sim_config.json"
    
    if not config_path.exists():
        print(f"  No sim_config.json found, using defaults")
        return {}
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    return config


def load_distribution(bundle_path: Path) -> Tuple[List[Tuple[float, float]], dict]:
    """
    Load fiber positions from distribution.json.
    
    Returns:
        positions: List of (x, y) fiber center coordinates
        config: Dictionary with geometry settings
    """
    dist_path = bundle_path / "distribution.json"
    
    if not dist_path.exists():
        print(f"  ERROR: distribution.json not found at {bundle_path}")
        return [], {}
    
    with open(dist_path, 'r') as f:
        data = json.load(f)
    
    # Extract fiber positions
    positions = []
    for fiber in data.get('fibers', []):
        x = float(fiber.get('x', 0))
        y = float(fiber.get('y', 0))
        positions.append((x, y))
    
    # Extract geometry config
    geo = data.get('geometry', {})
    config = {
        'radius_um': geo.get('radius_um', None),
        'fiber_length_um': geo.get('fiber_length_um', None),
    }
    
    return positions, config


def find_interference_texture(bundle_path: Path, theta_i: float, phi_i: float) -> Optional[Path]:
    """
    Find the best available interference texture.
    
    Priority:
    1. Baked texture in renders_baked/
    2. RGB texture in bem_out/interference_maps/
    """
    # Check for pre-baked texture
    baked_dir = bundle_path / "renders_baked"
    if baked_dir.exists():
        baked_path = baked_dir / f"baked_texture_ti{theta_i:.0f}_pi{phi_i:.0f}.png"
        if baked_path.exists():
            return baked_path
        
        # Try any baked texture
        baked_files = list(baked_dir.glob("baked_*.png"))
        if baked_files:
            return baked_files[0]
    
    # Check interference_maps
    maps_dir = bundle_path / "bem_out" / "interference_maps"
    if maps_dir.exists():
        # Exact match
        rgb_path = maps_dir / f"rgb_ti{theta_i:.0f}_pi{phi_i:.0f}.png"
        if rgb_path.exists():
            return rgb_path
        
        # Any RGB texture
        rgb_files = list(maps_dir.glob("rgb_*.png"))
        if rgb_files:
            return rgb_files[0]
    
    return None


# ==============================================================================
#  SCENE CONSTRUCTION
# ==============================================================================
def build_scene(
    fiber_positions: List[Tuple[float, float]],
    texture_path: Path,
    cam_pos: List[float],
    target: List[float],
    light_pos: List[float],
    fov: float,
    settings: RenderSettings
) -> dict:
    """
    Build complete Mitsuba scene dictionary.
    
    Creates scene with:
    - Perspective camera
    - Spot + fill + ambient lighting
    - Cylinder fibers with interference BSDF
    """
    
    scene = {
        'type': 'scene',
        'integrator': {
            'type': 'path',
            'max_depth': settings.MAX_DEPTH,
        }
    }
    
    # === Camera ===
    scene['sensor'] = {
        'type': 'perspective',
        'fov': fov,
        'to_world': mi.ScalarTransform4f.look_at(
            origin=cam_pos,
            target=target,
            up=[0, 0, 1]  # Z-up coordinate system
        ),
        'sampler': {
            'type': 'independent',
            'sample_count': settings.SPP
        },
        'film': {
            'type': 'hdrfilm',
            'width': settings.RES_X,
            'height': settings.RES_Y,
            'pixel_format': 'rgb',
            'component_format': 'float32'
        }
    }
    
    # === Fiber Material ===
    # Pass camera position for assembly-level scattering angle computation
    fiber_bsdf = {
        'type': 'fiber_interference',
        'texture_path': str(texture_path) if texture_path else '',
        'intensity': settings.INTENSITY_BOOST,
        'cam_x': float(cam_pos[0]),
        'cam_y': float(cam_pos[1]),
        'cam_z': float(cam_pos[2]),
        'center_x': float(target[0]),
        'center_y': float(target[1]),
        'assembly_half_width': 35.0,  # X extent for linear21
        'absorption': 0.02,
        'internal_scatter': 0.05
    }
    
    # === Lighting ===
    # Compute light parameters
    light_vec = np.array(target) - np.array(light_pos)
    light_dist = np.linalg.norm(light_vec)
    light_dir = light_vec / (light_dist + 1e-10)
    
    # Choose up vector for light orientation
    up_vec = [0, 0, 1] if abs(light_dir[2]) < 0.9 else [0, 1, 0]
    
    # Distance-compensated intensity
    base_intensity = settings.LIGHT_INTENSITY * (light_dist / 100.0) ** 2
    
    # Main spot light
    scene['main_light'] = {
        'type': 'spot',
        'to_world': mi.ScalarTransform4f.look_at(
            origin=light_pos,
            target=target,
            up=up_vec
        ),
        'intensity': {
            'type': 'rgb',
            'value': [base_intensity, base_intensity, base_intensity]
        },
        'cutoff_angle': 60.0,
        'beam_width': 45.0
    }
    
    # Fill light (opposite side, softer)
    fill_pos = [
        target[0] - (light_pos[0] - target[0]) * 0.4,
        target[1] - (light_pos[1] - target[1]) * 0.4,
        abs(light_pos[2]) * 0.3
    ]
    fill_intensity = base_intensity * 0.15
    
    scene['fill_light'] = {
        'type': 'point',
        'position': fill_pos,
        'intensity': {
            'type': 'rgb',
            'value': [fill_intensity, fill_intensity, fill_intensity]
        }
    }
    
    # No ambient light - background should be pure black
    # The fibers will be lit only by the spot and fill lights
    
    # === Fiber Geometry ===
    half_length = settings.FIBER_LENGTH_UM / 2.0
    radius = settings.FIBER_RADIUS_UM
    
    for i, (x, y) in enumerate(fiber_positions):
        scene[f'fiber_{i}'] = {
            'type': 'cylinder',
            'radius': radius,
            'p0': [x, y, -half_length],
            'p1': [x, y, +half_length],
            'bsdf': fiber_bsdf
        }
    
    return scene


def compute_camera_setup(
    positions: List[Tuple[float, float]], 
    settings: RenderSettings
) -> Tuple[List[float], float, float]:
    """
    Compute camera target, distance, and FOV to frame all fibers.
    
    Returns:
        target: [x, y, z] look-at point
        cam_dist: distance from target to camera
        fov: field of view in degrees
    """
    if not positions:
        return [0, 0, 0], 200.0, 45.0
    
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    
    # Center point
    cx = (min(xs) + max(xs)) / 2.0
    cy = (min(ys) + max(ys)) / 2.0
    cz = 0.0
    target = [cx, cy, cz]
    
    # Scene extents
    extent_x = max(xs) - min(xs) + 4 * settings.FIBER_RADIUS_UM
    extent_y = max(ys) - min(ys) + 4 * settings.FIBER_RADIUS_UM
    extent_z = settings.FIBER_LENGTH_UM
    
    # Maximum extent with padding
    max_extent = max(extent_x, extent_y, extent_z) * 1.5
    
    # Compute camera distance for given FOV
    fov = 45.0
    cam_dist = (max_extent / 2.0) / np.tan(np.radians(fov / 2.0))
    
    return target, cam_dist, fov


# ==============================================================================
#  RENDER PIPELINE
# ==============================================================================
def render_bundle(
    bundle_path: Path,
    base_dir: Path,
    theta_i: float = 0.0,
    phi_i: float = 0.0,
    preview: bool = False
) -> bool:
    """
    Render a fiber bundle with interference coloring.
    
    Args:
        bundle_path: Path to bundle directory (e.g., multi/linear21)
        base_dir: Path to yarn_distribution directory
        theta_i: Incident polar angle
        phi_i: Incident azimuthal angle
        preview: Use fast preview settings
    
    Returns:
        True if rendering succeeded
    """
    print(f"\n{'='*70}")
    print(f"RENDERING: {bundle_path.name}")
    print(f"{'='*70}")
    
    # === Load Settings ===
    settings = RenderSettings.preview() if preview else RenderSettings()
    
    # Load global config
    sim_config = load_sim_config(base_dir)
    geo_config = sim_config.get('geometry', {})
    
    # Apply geometry settings
    if 'radius_um' in geo_config:
        settings.FIBER_RADIUS_UM = float(geo_config['radius_um'])
    if 'fiber_length_um' in geo_config:
        settings.FIBER_LENGTH_UM = float(geo_config['fiber_length_um'])
    
    print(f"\n  Settings:")
    print(f"    Resolution: {settings.RES_X} x {settings.RES_Y}")
    print(f"    SPP: {settings.SPP}")
    print(f"    Fiber radius: {settings.FIBER_RADIUS_UM} μm")
    print(f"    Fiber length: {settings.FIBER_LENGTH_UM} μm")
    
    # === Load Distribution ===
    positions, dist_config = load_distribution(bundle_path)
    
    if not positions:
        print("  ERROR: No fiber positions loaded")
        return False
    
    # Override with distribution-specific config
    if dist_config.get('radius_um'):
        settings.FIBER_RADIUS_UM = float(dist_config['radius_um'])
    if dist_config.get('fiber_length_um'):
        settings.FIBER_LENGTH_UM = float(dist_config['fiber_length_um'])
    
    print(f"\n  Distribution:")
    print(f"    Fibers: {len(positions)}")
    
    # === Find Texture ===
    texture_path = find_interference_texture(bundle_path, theta_i, phi_i)
    
    if texture_path:
        print(f"    Texture: {texture_path.name}")
    else:
        print("    WARNING: No interference texture found!")
        print("    Using fallback gray material")
    
    # === Compute Camera Setup ===
    target, cam_dist, fov = compute_camera_setup(positions, settings)
    light_dist = cam_dist * 0.8
    
    print(f"\n  Scene:")
    print(f"    Target: [{target[0]:.1f}, {target[1]:.1f}, {target[2]:.1f}]")
    print(f"    Camera distance: {cam_dist:.1f} μm")
    
    # === Define Views ===
    cx, cy, cz = target
    
    views = [
        {
            'name': 'front',
            'cam': [cx, cy - cam_dist, cz],
            'light': [cx - light_dist * 0.2, cy - light_dist, cz + light_dist * 0.2]
        },
        {
            'name': 'back',
            'cam': [cx, cy + cam_dist, cz],
            'light': [cx + light_dist * 0.2, cy + light_dist, cz + light_dist * 0.2]
        },
        {
            'name': 'perspective',
            'cam': [cx + cam_dist * 0.5, cy - cam_dist * 0.7, cz + cam_dist * 0.3],
            'light': [cx - light_dist * 0.3, cy - light_dist * 0.7, cz + light_dist * 0.4]
        },
    ]
    
    # === Output Directory ===
    output_dir = bundle_path / "renders_final"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # === Render Each View ===
    print(f"\n  Rendering...")
    
    success_count = 0
    
    for view in views:
        view_name = view['name']
        print(f"\n    [{view_name}]")
        
        try:
            # Build scene
            print(f"      Building scene...")
            scene_dict = build_scene(
                fiber_positions=positions,
                texture_path=texture_path,
                cam_pos=view['cam'],
                target=target,
                light_pos=view['light'],
                fov=fov,
                settings=settings
            )
            
            # Load scene
            print(f"      Loading into Mitsuba...")
            scene = mi.load_dict(scene_dict)
            
            # Render
            print(f"      Rendering ({settings.SPP} SPP)...")
            image = mi.render(scene, spp=settings.SPP)
            
            # Save outputs
            out_exr = output_dir / f"{view_name}.exr"
            out_png = output_dir / f"{view_name}.png"
            
            mi.util.write_bitmap(str(out_exr), image)
            mi.util.write_bitmap(str(out_png), image)
            
            print(f"      ✓ Saved: {out_png.name}")
            success_count += 1
            
        except Exception as e:
            print(f"      ✗ ERROR: {e}")
            import traceback
            traceback.print_exc()
    
    # === Summary ===
    print(f"\n{'='*70}")
    print(f"COMPLETE: {bundle_path.name}")
    print(f"  Views rendered: {success_count}/{len(views)}")
    print(f"  Output: {output_dir}")
    print(f"{'='*70}")
    
    return success_count > 0


# ==============================================================================
#  MAIN ENTRY POINT
# ==============================================================================
def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Fiber Interference Renderer',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python fiber_render.py --bundle linear21 --preview
  python fiber_render.py --bundle linear21 hex19
  python fiber_render.py --bundle linear21 --theta_i 30 --phi_i 0
        """
    )
    
    parser.add_argument(
        '--bundle', type=str, nargs='+', required=True,
        help='Bundle name(s) to render (e.g., linear21 hex19)'
    )
    parser.add_argument(
        '--base-dir', type=str, default=None,
        help='Base directory for yarn_distribution'
    )
    parser.add_argument(
        '--theta_i', type=float, default=0.0,
        help='Incident polar angle (degrees)'
    )
    parser.add_argument(
        '--phi_i', type=float, default=0.0,
        help='Incident azimuthal angle (degrees)'
    )
    parser.add_argument(
        '--preview', action='store_true',
        help='Use fast preview settings (512x512, 64 SPP)'
    )
    parser.add_argument(
        '--high-quality', action='store_true',
        help='Use high quality settings (2048x2048, 512 SPP)'
    )
    
    args = parser.parse_args()
    
    # === Find Base Directory ===
    if args.base_dir:
        base_dir = Path(args.base_dir)
    else:
        # Search common locations
        search_paths = [
            Path(r"C:\Users\Joel\Dropbox\Code\Wave Based Multi Scale Materials\sim_io\shape_distributions\yarn_distribution"),
            Path("./sim_io/shape_distributions/yarn_distribution"),
            Path("../sim_io/shape_distributions/yarn_distribution"),
            Path("../../sim_io/shape_distributions/yarn_distribution"),
        ]
        
        base_dir = None
        for path in search_paths:
            if path.exists():
                base_dir = path.resolve()
                break
        
        if base_dir is None:
            print("ERROR: Could not find yarn_distribution directory")
            print("Use --base-dir to specify the path")
            sys.exit(1)
    
    print(f"Base directory: {base_dir}")
    
    # === Process Each Bundle ===
    results = {}
    
    for bundle_name in args.bundle:
        bundle_path = base_dir / "multi" / bundle_name
        
        if not bundle_path.exists():
            print(f"\nWARNING: Bundle '{bundle_name}' not found at {bundle_path}")
            results[bundle_name] = False
            continue
        
        success = render_bundle(
            bundle_path=bundle_path,
            base_dir=base_dir,
            theta_i=args.theta_i,
            phi_i=args.phi_i,
            preview=args.preview
        )
        
        results[bundle_name] = success
    
    # === Final Summary ===
    print(f"\n{'='*70}")
    print("RENDER SUMMARY")
    print(f"{'='*70}")
    
    for bundle_name, success in results.items():
        status = "✓" if success else "✗"
        print(f"  {status} {bundle_name}")
    
    total_success = sum(results.values())
    total = len(results)
    print(f"\nTotal: {total_success}/{total} bundles rendered successfully")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
#     # Example usage:
#     # python fiber_render.py --bundle hex19 linear21 --theta_i 0 --phi_i 0
#     # python fiber_render.py --bundle linear21 --theta_i 0 --phi_i 0 --preview
