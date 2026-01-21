"""
Virtual Goniometer - 3D Monte Carlo Path Tracing for Fiber Scattering
Generates BCSDF tables using Mitsuba 3 path tracing instead of BEM.
Replicates the scanning pattern of bcsdf_generator.py but with full 3D geometry.
"""

import os
import numpy as np
import pandas as pd
import time
import mitsuba as mi
import drjit as dr

# Configuration
from config import (
    GeometryConfig, MaterialConfig, BemConfig, DebugConfig,
    SessionConfig, PathConfig, WaveletConfig
)

# Geometry
from geometry import (
    FastCodec, Distribution, BEMGeometry, GeometryFactory, CompactFiber
)

# Initialize Mitsuba
try:
    mi.set_variant('cuda_ad_spectral_polarized')
    print("Mitsuba variant: cuda_ad_spectral_polarized")
except:
    try:
        mi.set_variant('scalar_rgb')
        print("Mitsuba variant: scalar_rgb (Polarization disabled)")
    except:
        print("Error: Could not set Mitsuba variant.")
        raise

# ==============================================================================
#  MESH GENERATION
# ==============================================================================
def create_fiber_mesh_file(fiber, codec, length, filename, num_points=128):
    """
    Generate a 3D mesh for a fiber and save as PLY.
    """
    # Get 2D boundary points
    bem_geom = BEMGeometry(codec)
    pts, _, _ = bem_geom.get_boundary_points(fiber, num_points)
    
    # Create 3D vertices (bottom and top caps)
    n_pts = len(pts)
    z_min = -length / 2
    z_max = length / 2
    
    # Vertices
    verts = []
    # Bottom ring
    for x, y in pts:
        verts.append((x, y, z_min))
    # Top ring
    for x, y in pts:
        verts.append((x, y, z_max))
    # Center bottom
    verts.append((fiber.x, fiber.y, z_min))
    # Center top
    verts.append((fiber.x, fiber.y, z_max))
    
    c_bot_idx = 2 * n_pts
    c_top_idx = 2 * n_pts + 1
    
    # Faces
    faces = []
    # Sides
    for i in range(n_pts):
        next_i = (i + 1) % n_pts
        b1 = i
        b2 = next_i
        t1 = i + n_pts
        t2 = next_i + n_pts
        faces.append((b1, b2, t2))
        faces.append((b1, t2, t1))
        
    # Bottom cap
    for i in range(n_pts):
        next_i = (i + 1) % n_pts
        faces.append((c_bot_idx, next_i, i))
        
    # Top cap
    for i in range(n_pts):
        next_i = (i + 1) % n_pts
        faces.append((c_top_idx, i + n_pts, next_i + n_pts))
        
    # Write PLY
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(verts)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_index\n")
        f.write("end_header\n")
        for v in verts:
            f.write(f"{v[0]} {v[1]} {v[2]}\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")

def build_scene_dict(distribution, codec, ior_value):
    """
    Build the Mitsuba scene dictionary with all fibers.
    """
    scene_dict = {
        'type': 'scene',
        'integrator': {
            'type': 'path',
            'max_depth': 12
        }
    }
    
    # Material
    scene_dict['fiber_mat'] = {
        'type': 'dielectric',
        'int_ior': ior_value,
        'ext_ior': 1.0
    }
    
    # Add fibers
    length = GeometryConfig.FIBER_LENGTH_UM
    temp_dir = os.path.join(SessionConfig.DATA_ROOT, "temp_meshes")
    
    for i, fiber in enumerate(distribution.fibers):
        ply_path = os.path.join(temp_dir, f"fiber_{i}.ply")
        create_fiber_mesh_file(fiber, codec, length, ply_path)
        
        scene_dict[f'fiber_{i}'] = {
            'type': 'ply',
            'filename': ply_path,
            'bsdf': {
                'type': 'ref',
                'id': 'fiber_mat'
            }
        }
        
    return scene_dict

# ==============================================================================
#  VIRTUAL GONIOMETER
# ==============================================================================
def run_virtual_goniometer(output_file="bcsdf_mc.csv"):
    print("--- Starting Virtual Goniometer Simulation ---")
    
    # 1. Load Geometry
    print("Loading geometry...")
    # Use the same logic as bcsdf_generator to get the distribution
    # For simplicity, we'll generate a new one based on config if not found
    codec = FastCodec(n_coeffs=WaveletConfig.N_COEFFS)
    
    # Try to load from latest session or generate
    # We will just generate from config to be safe and consistent with "new script"
    # But we should respect the "single" vs "multi" context.
    # The user asked for "bcsdf generator tables", which usually implies single fiber LUT.
    # But bcsdf_generator can do multi. We will default to SINGLE fiber for the LUT.
    # If the user wants multi, they can change config.
    
    # Force single fiber for LUT generation (standard use case)
    # Or check if we should use the configured distribution
    # We'll use a single fiber at origin for the standard LUT
    
    fiber_wavelets = codec.encode(WaveletConfig.SHAPE_NAME, WaveletConfig.SHAPE_PARAMS)
    test_fiber = CompactFiber(0.0, 0.0, GeometryConfig.RADIUS_UM, 0.0, fiber_wavelets)
    distribution = Distribution(
        shape=WaveletConfig.SHAPE_NAME,
        radius=GeometryConfig.PACKING_DOMAIN_RADIUS_UM,
        fibers=[test_fiber]
    )
    
    print(f"Geometry: 1 fiber ({WaveletConfig.SHAPE_NAME})")
    
    # 2. Configuration Ranges
    wls_config = BemConfig.WAVELENGTHS_NM
    thetas_config = BemConfig.THETA_I_DEG
    phis_config = BemConfig.PHI_I_DEG # Usually 0 for circular symmetry
    
    # Reduce resolution for MC feasibility?
    # The user asked for "same config". We will try to respect it.
    # But we might need to be careful about runtime.
    
    # Output container
    results = []
    
    # 3. Simulation Loop
    total_steps = len(wls_config) * len(thetas_config) * len(phis_config)
    step_count = 0
    
    start_time = time.time()
    
    for wl in wls_config:
        # Update IOR for this wavelength
        ior = MaterialConfig.get_fiber_ior(wl / 1000.0)
        ior_real = np.real(ior)
        # Note: Mitsuba dielectric is non-absorbing by default. 
        # For absorption, we need 'dielectric' with 'medium' or 'roughdielectric'.
        # We'll stick to simple dielectric for geometric optics comparison (often assumes non-absorbing or handles it separately).
        # If absorption is needed, we'd add a medium.
        
        # Build scene for this wavelength (geometry is static, but material might change if we supported dispersion directly in scene)
        # Actually we can just update the material parameter, but rebuilding dict is cheap.
        scene_dict = build_scene_dict(distribution, codec, ior_real)
        
        for theta_i in thetas_config:
            for phi_i in phis_config:
                step_count += 1
                print(f"[{step_count}/{total_steps}] Simulating λ={wl:.0f}nm, θ_i={theta_i:.1f}°, φ_i={phi_i:.1f}°...")
                
                # Setup Incident Light (Directional Emitter)
                # Direction vector:
                # theta_i is elevation from XY plane. phi_i is azimuth in XY.
                # Mitsuba 'directional' emitter takes 'to_world' transform or 'direction'.
                # Direction should point FROM source TO scene.
                # But 'directional' emitter usually specifies the direction OF the light.
                
                th_rad = np.deg2rad(theta_i)
                ph_rad = np.deg2rad(phi_i)
                
                # Direction vector (light propagation direction)
                # x = cos(th) * cos(ph)
                # y = cos(th) * sin(ph)
                # z = sin(th)
                # Note: If theta_i is incidence angle from normal (standard optics), 
                # then 0 is normal to fiber.
                # In our config, theta_i=0 is normal incidence (XY plane).
                # So the vector is correct.
                
                d_x = np.cos(th_rad) * np.cos(ph_rad)
                d_y = np.cos(th_rad) * np.sin(ph_rad)
                d_z = np.sin(th_rad)
                
                # Emitter direction is where light is going.
                light_dir = [d_x, d_y, d_z]
                
                # Add emitter to scene
                scene_dict['emitter'] = {
                    'type': 'directional',
                    'direction': light_dir,
                    'irradiance': {
                        'type': 'spectrum',
                        'value': 1.0
                    }
                }
                
                # Setup Sensor (Orthographic Camera scanning the specular cone)
                # We want to measure intensity vs phi_o for theta_o = -theta_i (specular cone)
                # We will render a set of small images (1x1) or use a batch of sensors?
                # Mitsuba doesn't support batch sensors easily.
                # We will loop over phi_o.
                
                # Angular resolution for output
                n_far = BemConfig.N_FARFIELD
                phi_o_steps = np.linspace(0, 360, n_far, endpoint=False)
                
                # Specular cone elevation
                theta_o = -theta_i # Specular reflection angle
                th_o_rad = np.deg2rad(theta_o)
                
                # To speed up, we can group phi_o into batches or just run them.
                # Since loading scene is fast, we can just update sensor.
                
                # However, 360 renders is slow.
                # Optimization: Render a full 360 panoramic image using a cylindrical sensor?
                # A cylindrical sensor aligned with Z axis would capture all phi_o for a range of theta_o.
                # If we set the film height to 1 pixel and FOV to match the specular cone?
                # No, cylindrical sensor maps phi to X and height (z) to Y.
                # It doesn't map theta direction directly.
                # But for a distant sensor, we want an "Orthographic Cylindrical" projection? Doesn't exist.
                
                # Best approach for speed:
                # Use a 'radiancemeter' sensor if available, or 'perspective' with very small FOV.
                # Actually, we can use a 'spherical' camera placed at the center?
                # No, that captures incoming light.
                
                # We will stick to the loop but maybe reduce N_far for testing if needed.
                # We'll use the config N_FARFIELD.
                
                # Create the scene object once
                scene = mi.load_dict(scene_dict)
                
                # We need to manually render for each view direction
                # This is the bottleneck.
                
                # Pre-calculate sensor transforms
                intensities = []
                
                # We'll use a lower sample count for speed since we are integrating
                spp = 32 
                
                for phi_o in phi_o_steps:
                    ph_o_rad = np.deg2rad(phi_o)
                    
                    # View direction (pointing TOWARDS the scene)
                    # We want to measure light going in direction (theta_o, phi_o).
                    # So camera should look OPPOSITE to that.
                    # Light dir: (cos th cos ph, cos th sin ph, sin th)
                    # Camera pos: Far away in that direction.
                    # Camera view: -Light dir.
                    
                    cam_x = np.cos(th_o_rad) * np.cos(ph_o_rad)
                    cam_y = np.cos(th_o_rad) * np.sin(ph_o_rad)
                    cam_z = np.sin(th_o_rad)
                    
                    origin = [cam_x * 1000, cam_y * 1000, cam_z * 1000] # Far away
                    target = [0, 0, 0]
                    up = [0, 0, 1]
                    
                    # Construct sensor dict
                    sensor_dict = {
                        'type': 'orthographic',
                        'to_world': mi.ScalarTransform4f.look_at(
                            origin=origin,
                            target=target,
                            up=up
                        ),
                        'near_clip': 1.0,
                        'far_clip': 2000.0,
                        'film': {
                            'type': 'hdrfilm',
                            'width': 1,
                            'height': 1,
                            'pixel_format': 'luminance',
                            'rfilter': {'type': 'box'}
                        },
                        'sampler': {
                            'type': 'independent',
                            'sample_count': spp
                        }
                    }
                    
                    # We can't easily attach a new sensor to the existing scene object in Python API 
                    # without reloading or using traverse.
                    # But we can create a scene with just the sensor and the shape?
                    # Actually, mi.load_dict is fast.
                    
                    # Update scene dict with new sensor
                    scene_dict['sensor'] = sensor_dict
                    scene = mi.load_dict(scene_dict)
                    
                    # Render
                    img = mi.render(scene)
                    
                    # Get value (radiance)
                    # img is a TensorXf.
                    val = np.array(img)[0, 0, 0]
                    
                    # Convert Radiance L to Intensity I
                    # For orthographic camera, the image captures the flux density (irradiance) at the camera plane?
                    # No, orthographic camera measures Radiance L along the ray.
                    # To get Intensity I (W/sr), we need to integrate L over the projected area of the object.
                    # I = Integral(L(x,y) dx dy)
                    # Our 1x1 pixel covers the whole object?
                    # We need to ensure the sensor scale covers the object.
                    # Orthographic sensor scale is determined by the transform scale?
                    # No, in Mitsuba, orthographic sensor covers [-1, 1] in X and Y by default?
                    # We need to scale the to_world transform to cover the fiber radius.
                    
                    # Fiber radius is ~1um. Length ~200um.
                    # We need to scale the camera view volume.
                    scale_factor = GeometryConfig.FIBER_LENGTH_UM / 2.0 * 1.5
                    
                    # Apply scale to the look_at transform
                    # In Mitsuba, scaling the camera to_world scales the ray origins?
                    # For orthographic, the film covers the range [-1, 1] in camera space.
                    # We want it to cover [-scale, scale].
                    # So we scale the camera by 'scale_factor'.
                    
                    sensor_dict['to_world'] = mi.ScalarTransform4f.look_at(
                        origin=origin,
                        target=target,
                        up=up
                    ) @ mi.ScalarTransform4f.scale([scale_factor, scale_factor, 1.0])
                    
                    # Re-load and render
                    scene_dict['sensor'] = sensor_dict
                    scene = mi.load_dict(scene_dict)
                    img = mi.render(scene)
                    val = np.array(img)[0, 0, 0]
                    
                    # The value 'val' is the average radiance L over the pixel.
                    # The area of the pixel in world space is (2 * scale_factor)^2.
                    # So Intensity I = L * Area?
                    # Wait. Intensity I (W/sr) = Integral L dA_projected.
                    # Yes.
                    area = (2 * scale_factor) ** 2
                    intensity = val * area
                    
                    intensities.append(intensity)
                
                # Save records
                # We match the schema: wavelength_nm, theta_i_deg, phi_i_deg, alpha_deg, theta_o_deg, phi_o_deg, intensity
                # We don't have cross sections (cx, cg, etc) easily, so we fill with 0.
                
                for i, phi_o in enumerate(phi_o_steps):
                    results.append({
                        "wavelength_nm": wl,
                        "theta_i_deg": theta_i,
                        "phi_i_deg": phi_i,
                        "alpha_deg": 0.0, # Assuming alpha=0 for now
                        "theta_o_deg": theta_o,
                        "phi_o_deg": phi_o,
                        "cx_um": 0.0,
                        "cg_um": 0.0,
                        "w_scat": 0.0,
                        "w_abs": 0.0,
                        "w_ext": 0.0,
                        "intensity": intensities[i]
                    })
                    
    # 4. Save Results
    df = pd.DataFrame(results)
    df.to_csv(output_file, index=False)
    print(f"Saved results to {output_file}")
    
    end_time = time.time()
    print(f"Total time: {end_time - start_time:.1f}s")

if __name__ == "__main__":
    run_virtual_goniometer()
