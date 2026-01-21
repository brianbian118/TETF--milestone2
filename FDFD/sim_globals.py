#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sim_globals.py

Defines simulation configuration for the 3D FDFD solver:
- physical constants
- simulation parameters (including TF/SF placement)
- scatterer shape
- incident waves & measurement settings
- derived quantities (grid, PML, domain, etc.)

Usage:
    from sim_globals import SIM
    # SIM.simulation, SIM.shape, SIM.incident, SIM.measurement, SIM.simulation_configs, etc.
"""

import os
import numpy as np

import sys
sys.path.append('.')
sys.path.append('utils')
from utils import fiber_shapes

class DotDict:
    """Dictionary-like object allowing attribute access, nested DotDicts, and to_dict()."""
    def __init__(self, dictionary=None):
        if dictionary is None:
            return
        for key, value in dictionary.items():
            if isinstance(value, dict):
                setattr(self, key, DotDict(value))
            else:
                setattr(self, key, value)

    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        if isinstance(value, dict) and not isinstance(value, DotDict):
            setattr(self, key, DotDict(value))
        else:
            setattr(self, key, value)

    def __contains__(self, key):
        return hasattr(self, key)

    def keys(self):
        return self.__dict__.keys()

    def items(self):
        return self.__dict__.items()

    def values(self):
        return self.__dict__.values()

    def get(self, key, default=None):
        return getattr(self, key, default)

    def update(self, dictionary):
        for key, value in dictionary.items():
            if isinstance(value, dict):
                existing_attr = getattr(self, key, None)
                if isinstance(existing_attr, DotDict):
                    existing_attr.update(value)
                else:
                    setattr(self, key, DotDict(value))
            else:
                setattr(self, key, value)

    def to_dict(self):
        """Convert nested DotDicts back to plain dicts. Callables become their __name__."""
        regular = {}
        for key, value in self.__dict__.items():
            if isinstance(value, DotDict):
                regular[key] = value.to_dict()
            elif callable(value):
                regular[key] = value.__name__
            else:
                regular[key] = value
        return regular

class SimulationConfig:
    def __init__(self):
        # Top-level config dict
        config = {
            # -----------------------
            # Physical constants
            # -----------------------
            "physical_constants": {
                "mu0": 4e-7 * np.pi,
                "eps0": 8.854187817e-12,
                "c0":   1.0 / np.sqrt(4e-7 * np.pi * 8.854187817e-12),
                "eta0": np.sqrt((4e-7 * np.pi) / 8.854187817e-12)
            },
            # -----------------------
            # Simulation parameters
            # -----------------------
            "simulation": {
                "resolution":      15,      # points per wavelength
                "maxiters":        2500,
                "tol":             0.075, #
                "radius":          0.225e-6,   # object radius (m)
                "n_radii_side":    2.5,     # domain side = 2 * n_radii_side * radius
                "n_real":          1.56,    # real part of object index
                "n_imag":          0.005,   # imaginary part
                "n_bg":            1.0,     # background index
                "BC":              [0, 0, 0],# boundary conditions (e.g., PBC flags)
                "preconditioner": {"type": "none", "params": {}},
                # linear solver preconditioner
                # "preconditioner": {"type": "jacobi", "params": {}},  # Much faster than block_jacobi                # PML configuration:
                "pml": {
                    "npml":              20,
                    "use_cfs":           True,
                    "sigma_max":         None,
                    "p_sigma":           3.0,
                    "kappa_max":         1.5,
                    # "kappa_max":         2.0,
                    "p_kappa":           2.0,
                    "alpha_max":         None,  # computed in derived
                    "p_alpha":           2.0,
                    "gtype":             "cartesian",
                    "amax":              4.0,
                    "p_taper":           3.0,
                    "impedance_taper": True
                },
                # "pml": {
                #     "npml":               30,      # Number of PML layers: Thickness of the absorbing boundary region in grid cells.
                #     "use_cfs":            True,    # Use Convolutional PML (CFS-PML): A more advanced PML type effective at absorbing evanescent waves.
                #     "sigma_max":          55.0,    # Maximum Electric Conductivity: Peak value of the electric conductivity profile in the PML. Higher values lead to stronger absorption.
                #     "p_sigma":            3.0,     # Polynomial Order for Sigma: Controls the grading profile of sigma. A higher value means a faster ramp-up.
                #     "kappa_max":          2.0,     # Maximum Stretched-Coordinate Metric (Real Part): Stretches the coordinates to reduce numerical reflections. Must be >= 1.
                #     "p_kappa":            2.0,     # Polynomial Order for Kappa: Controls the grading profile of kappa.
                #     "alpha_max":          None,    # Maximum Magnetic Conductivity: Peak value for magnetic conductivity, used only in CFS-PML to absorb evanescent waves.
                #     "p_alpha":            1.0,     # Polynomial Order for Alpha: Controls the grading profile of alpha.
                #     "gtype":              "cartesian", # Grading Type: Specifies the type of grading profile used for PML parameters.
                #     "amax":               4.0,     # Alternative Maximum for Kappa: Used as kappa_max when use_cfs is False.
                #     "p_taper":            3.0,     # Alternative Polynomial Taper: Used as p_sigma and p_kappa when use_cfs is False.
                #     "impedance_taper":    True     # Impedance Tapering: A flag to enable or disable impedance matching to reduce reflections at the PML interface.
                # },
                # "pml": {
                #     "npml":               30,      # Number of PML layers: Increased for better absorption.
                #     "use_cfs":            True,    # Use Convolutional PML (CFS-PML): Best for absorbing waves at all angles.
                #     "sigma_max":          None,    # Maximum Electric Conductivity: Set to None to allow automatic calculation based on other parameters.
                #     "p_sigma":            3.0,     # Polynomial Order for Sigma: Increased for smoother grading and reduced reflection from the PML interface.
                #     "kappa_max":          3.0,     # Maximum Stretched-Coordinate Metric: Increased to better handle waves at oblique/grazing angles.
                #     "p_kappa":            2.0,     # Polynomial Order for Kappa: Increased for smoother grading.
                #     "alpha_max":          None,    # Maximum Magnetic Conductivity: Set to None for automatic calculation in CFS-PML.
                #     "p_alpha":            1.0,     # Polynomial Order for Alpha: Standard value, often less sensitive.
                #     "gtype":              "cartesian", # Grading Type: Specifies the type of grading profile used for PML parameters.
                #     "amax":               4.0,     # Alternative Maximum for Kappa: Used as kappa_max when use_cfs is False.
                #     "p_taper":            3.0,     # Alternative Polynomial Taper: Used as p_sigma and p_kappa when use_cfs is False.
                #     "impedance_taper":    True     # Impedance Tapering: A flag to enable or disable impedance matching to reduce reflections at the PML interface.
                # },
                "tf_sf": {
                    "method": "corners",
                    "length_radii": 2.0,
                    "region_method": "reflectance"
                },
                "options": {
                    "viz_options": {
                        # --- Master switch to allow plotting for specific permutations ---
                        "permutation_visualize": True,

                        # --- Lists to select WHICH permutations to plot ---
                        # The script will only generate plots if a permutation's
                        # parameters are present in ALL THREE of these lists.
                        "wavelengths_nm": [400, 700],
                        "thetas_deg": [90],
                        "phis_deg": [0, 45, 90],

                        # --- Individual plot toggles ---
                        "plot_epsilon": True,
                        "plot_incident": True,
                        "plot_far_field_surface": False,
                        "plot_far_field_polar": True,
                        "plot_contour": True,
                        "plot_spherical": True,
                        "plot_cylindrical": True,
                        "plot_total_fields_slices": True,      # <-- Controls field slice plots
                        "plot_scattered_fields_slices": True,  # <-- Controls field slice plots
                        "plot_3d_fields": False,
                        "plot_pml": True
                    },
                    "save_options": {
                        "save_bsdf": True, "save_brdf": True
                    }
                },
                "paths": {
                    "save_dir": os.path.join(os.getcwd(), "results")
                }
            },
            # -----------------------
            # Scatterer shape
            # -----------------------
            "shape": {
                "shape_fn":   fiber_shapes.ellipse,   # function handle
                "shape_type": "ellipse_shape",
                "shape_params": {
                    "a": 1.0, "b": 1.0, "num_points": 4500
                }
            },
            # -----------------------
            # Incident wave & measurement
            # -----------------------
            "incident": {
                "wavelengths_nm":   [400, 550, 700],  # wavelengths in nm
                # "theta_i":          [5 to 175 in steps of 20], # incident angles in degrees
                # "theta_i":          [25, 45, 65, 85, 90, 105, 125, 145], # incident angles in degrees
                "theta_i":          [180, 180-45, 180-90, 180-135, 180-180], # incident angles in degrees
                #in between 50, 90, and 130 degrees is 70, 110
                # "theta_i":          [85, 95, 85+180, 95+180], # incident angles in degrees
                # "phi_i":            list(np.arange(0, 360, 180)),
                "phi_i":            [0, 45, 90], # incident angles in degrees
                "pol_angles_deg":   [0, 90], # polarization angles in degrees
                "phase_angles_deg": [0]
            },
            "measurement": {
                "n_nf_length_radii": 2.25,
                "theta_r": np.linspace(0, np.pi, 90).tolist(),
                "phi_r":   np.linspace(0, 2*np.pi, 180, endpoint=True).tolist(),
                "n_z_cyl": 90,
                "phi_cyl": np.linspace(0, 2*np.pi, 180, endpoint=True).tolist(),
                "far_field_radius": None, "far_field_length": None,
                "near_field_radius": None, "near_field_length": None
            }
        }

        # Convert nested dicts into DotDicts
        for key, value in config.items():
            if isinstance(value, dict):
                setattr(self, key, DotDict(value))
            else:
                setattr(self, key, value)

        # --- Compute derived quantities FOR EACH WAVELENGTH ---
        self.simulation_configs = DotDict()
        for wl_nm in self.incident.wavelengths_nm:
            key = f"wl_{int(np.round(wl_nm))}nm"
            self.simulation_configs[key] = self._compute_derived_for_wavelength(float(wl_nm))
            print(f"Derived PML parameters for wl {key}:")
            print(self.simulation_configs[key].pml_params.to_dict())
        # For backward compatibility, create a 'derived' attribute pointing to the first one.
        first_wl_nm = self.incident.wavelengths_nm[0]
        first_key = f"wl_{int(np.round(first_wl_nm))}nm"
        self.derived = self.simulation_configs[first_key]

        # Ensure save directory exists
        save_dir = str(self.simulation.paths.save_dir)
        os.makedirs(save_dir, exist_ok=True)
    def _compute_derived_for_wavelength(self, wl_nm):
        """
        Computes all dependent simulation parameters for a GIVEN WAVELENGTH.
        Returns a DotDict of derived parameters.
        """
        # === 1. Incident Wave Parameters ===
        wl_m = wl_nm * 1e-9
        freq = self.physical_constants.c0 / wl_m
        omega = 2 * np.pi * freq

        # === 2. Domain and Grid Discretization ===
        R_obj = float(self.simulation.radius)
        n_radii_side = float(self.simulation.n_radii_side)
        MAIN_LENGTH = 2 * n_radii_side * R_obj
        n_max = max(self.simulation.n_real, self.simulation.n_bg)
        ppw_desired = float(self.simulation.resolution)
        dx_est = wl_m / (ppw_desired * n_max)
        
        # Ensure Nx == Ny by using the same calculation for both
        N_main = 2 * int(np.ceil(MAIN_LENGTH / (2 * dx_est))) + 1
        Nx_main = Ny_main = Nz_main = N_main  # Force Nx == Ny == Nz
        
        dx = MAIN_LENGTH / (Nx_main - 1)
        dy = dz = dx  # Force dx == dy == dz

        # === 3. PML and Total Grid Setup ===
        npml = int(self.simulation.pml.npml)
        pml_thickness = npml * dx
        TOTAL_LENGTH = MAIN_LENGTH + 2 * pml_thickness
        
        # Ensure total grid dimensions are also equal
        N_total = N_main + 2 * npml
        Nx = Ny = Nz = N_total  # Force Nx == Ny == Nz

        # === 4. PML Parameter Selection and Calculation ===
        pml_conf = self.simulation.pml
        R0_desired = 1.0e-9 # Theoretical reflection coefficient for PML interface

        if pml_conf.use_cfs:
            pml_mode = "CFS-PML"
            kappa_max = pml_conf.kappa_max
            p_kappa   = pml_conf.p_kappa
            p_sigma   = pml_conf.p_sigma
            p_alpha   = pml_conf.p_alpha
        else:
            pml_mode = "Standard PML"
            alpha_max = 0.0
            p_alpha   = 1.0
            kappa_max = pml_conf.amax
            p_kappa   = pml_conf.p_taper
            p_sigma   = pml_conf.p_taper

        sigma_max = -(p_sigma + 1) * self.physical_constants.eps0 * self.physical_constants.c0 \
                    * np.log(R0_desired) / (2 * pml_thickness)

        if pml_conf.use_cfs:
            n_bg = self.simulation.n_bg
            eta_bg = self.physical_constants.eta0 / n_bg
            alpha_max = sigma_max * eta_bg
        
        self.simulation.pml.sigma_max = sigma_max
        self.simulation.pml.alpha_max = alpha_max

        # === 5. Assemble Final Derived Quantities for Return ===
        ppw_actual = wl_m / dx
        points_per_radius = R_obj / dx
        
        # Use consistent grid size for all coordinate arrays
        xvals = np.linspace(-TOTAL_LENGTH/2, TOTAL_LENGTH/2, Nx)
        yvals = np.linspace(-TOTAL_LENGTH/2, TOTAL_LENGTH/2, Ny)
        zvals = np.linspace(-TOTAL_LENGTH/2, TOTAL_LENGTH/2, Nz)
        
        pml_params = {
            "sigma_max": sigma_max, "p_sigma": p_sigma,
            "kappa_max": kappa_max, "p_kappa": p_kappa,
            "alpha_max": alpha_max, "p_alpha": p_alpha,
            "use_cfs": pml_conf.use_cfs
        }
        
        # Add verification print to ensure dimensions match
        print(f"Grid dimensions for {wl_nm}nm: Nx={Nx}, Ny={Ny}, Nz={Nz}")
        print(f"Coordinate array lengths: XVALS={len(xvals)}, YVALS={len(yvals)}, ZVALS={len(zvals)}")
        
        return DotDict({
            "wl_nm": wl_nm,
            "DX": dx, "DY": dy, "DZ": dz,
            "RES": (dx, dy, dz),
            "Nx": Nx, "Ny": Ny, "Nz": Nz,
            "N_TOTAL": Nx * Ny * Nz,
            "NGRID": (Nx, Ny, Nz),
            "Nx_main": Nx_main, "Ny_main": Ny_main, "Nz_main": Nz_main,
            "NGRID_main": (Nx_main, Ny_main, Nz_main),
            "DOMAIN": MAIN_LENGTH, "DOMAIN_TOTAL": TOTAL_LENGTH,
            "NPML": (npml,) * 6,
            "PML_thickness": pml_thickness,
            "PBC": tuple(int(b) for b in self.simulation.BC),
            "XVALS": xvals.tolist(), "YVALS": yvals.tolist(), "ZVALS": zvals.tolist(),
            "XVALS_main": xvals[npml:-npml].tolist(),
            "YVALS_main": yvals[npml:-npml].tolist(),
            "ZVALS_main": zvals[npml:-npml].tolist(),
            "freq": freq, "omega": omega,
            "pml_params": pml_params,
            "ppw": ppw_actual,
            "points_per_radius": points_per_radius
        })

    def to_dict(self):
        """Convert the entire SimulationConfig (including nested DotDicts) into plain dicts."""
        output = {}
        for key, value in self.__dict__.items():
            if isinstance(value, DotDict):
                output[key] = value.to_dict()
            else:
                if callable(value):
                    output[key] = value.__name__
                else:
                    output[key] = value
        return output

# Instantiate global SIM
config = SimulationConfig()
SIM = config
