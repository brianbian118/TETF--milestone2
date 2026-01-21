import os
import sys
import numpy as np
#path
import pathlib
# SAVE_DIR = r"C:\Users\joeli\Dropbox\Code\FDFD_BSDF\results"
# SAVE_DIR = os.path.join(pathlib.Path(__file__).parent.parent, "results")
# SAVE_DIR = os.path.abspath(SAVE_DIR)
# Append utils directory to Python's import path
sys.path.append("utils")
env_results = os.getcwd()
results_dir = os.path.join(env_results, "results")
# Helper modules
from . import fiber_shapes
from .fiber_shapes import (lobular_shape, dogbone, ellipse, serrated_circle,
                          smooth_polygon, square_with_adjustable_voids ,
                          dogbone_data, ellipse_data, lobular_data, serrated_circle_data,
                          smooth_polygon_data, square_with_adjustable_voids_data)
# as 1 line
SAVE_DIR = os.path.abspath(os.path.join(pathlib.Path(__file__).parent.parent, "results"))

# Configuration dictionary
sim_config = {
    "simulation": {
        "resolution": 45,
        "npml": 15,
        "maxiters": 2000,
        "tol": 1e-6,
        "radius": 0.2e-6,
        "n_real": 1.56,
        "n_imag": 0.002,
        "n_bg": 1.0,
        "pml_geometry": "cartesian",
        "preconditioner": {"type": "none", "params": {}}
        # "preconditioner": {"type": "jacobi", "params": {}}
        # "preconditioner": {"type": "ilu", "params": {"drop_tol": 1e-1, "fill_factor": 2}}
        # "preconditioner": {"type": "ilu", "params": {"drop_tol": 1e-3, "fill_factor": 10}}
        # "preconditioner": {"type": "block_jacobi", "params": {"block_size": 512}}
        # "preconditioner": {"type": "schwarz", "params": {"block_size": 512, "overlap": 64}}
    },
    "shape": {
        "shape_fn": ellipse,
        "shape_type": "ellipse_shape",
        "shape_params": {
            "a": 1,
            "b": 1,
            "num_points": 1000
        }
    },
    
    # *** examples of other shapes ***
    # "shape": {
    # "shape_fn": lobular_shape,
    # "shape_type": "lobular_shape",
    # "shape_params": {
    #     "base_radius": 0.25,
    #     "lobe_depth": 0.2,
    #     "num_lobes": 3,
    #     "num_points": 1750
    #     }
    # },
    # "shape": {
    #     "shape_fn": smooth_polygon,
    #     "shape_params": {"sides": 5, "roundness": 0.5, "num_points": 1750}
    # },
    # "shape": {
    #     "shape_fn": dogbone,
    #     "shape_type": "dogbone_shape",
    #     "shape_params": {
    #         "base_radius": 0.75,
    #         "modulation": 0.5,
    #         "num_points": 1750
    #     }
    # },
    
    "incident": {
        #wl 400 to 700 nm in 50 nm steps
        "wavelengths_nm": [400],  # wavelengths (nm)
        # "theta_i": [85, 95],  # incident angles (degrees)
        # "theta_i": 0 to 180 in 45 steps
        "theta_i": [90],  # incident angles (degrees)
        #phi_i: 0 to 360 in 45 steps
        "phi_i": [0,90],  # incident angles (degrees)
        # "phi_i":    [5, 15, 25,35],  # incident angles (degrees)
        # "pol_angles_deg": [10,100],  # polarization angles (degrees)
        "pol_angles_deg": [-45,45],  # polarization angles (degrees)
        "phase_angles_deg": [0],  # phase sampling (degrees)
    },
    # "measurement": {
    #     "theta_r": np.linspace(np.deg2rad(0), np.deg2rad(180), 180//2, endpoint=False).tolist(),
    #     "phi_r":   np.linspace(np.deg2rad(0), np.deg2rad(360), 360//2, endpoint=False).tolist(),
    # },
    "measurement": {
        # spherical observation angles
        "theta_r": np.linspace(np.deg2rad(0), np.deg2rad(180), 180//4).tolist(),
        "phi_r": np.linspace(np.deg2rad(0), np.deg2rad(360), 360, endpoint=True).tolist(),  # Added endpoint=True
        # cylindrical observation
        "z_cyl": np.linspace(-0.2, 0.2, 180//4).tolist(),
        "phi_cyl": np.linspace(0, 2*np.pi, 360, endpoint=True).tolist(),  # Added endpoint=True
        "far_field_radius": 1.2,
        "far_field_length": 1.2
    },
    "options": {
        "viz_options": {
            "visualize_all": True,
            "plot_epsilon": True,
            "plot_incident": True,
            "plot_far_field_surface": True,
            "plot_far_field_polar": True,
            "plot_contour": True,
            "plot_spherical": True,
            "plot_cylindrical": True,
            "plot_cylindrical_surface": True,
            "plot_3d_fields": True,
            "plot_pml": True
        },
        "save_options": {"save_bsdf": True, "save_brdf": True}
    },
    "paths": {"save_dir": results_dir}
}