#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pml_device_demo_loop_inline.py

Enhanced PML demo with various shape‐types and proper PML boundary
visualization.
Everything (grid, PML, wavelength, numerics) comes from sim_globals.SIM
(where applicable for defaults, demo cases might override).
"""

import os
import sys
import numpy as np
import scipy.sparse as sp

try:
    import cupy as cp
except ImportError:
    cp = None

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path

from abc import ABC, abstractmethod

# Optional import for MaskShape - cv2 has NumPy compatibility issues
try:
    import cv2
except (ImportError, AttributeError, Exception):
    cv2 = None

# ── Put current directory and "utils" on sys.path ────────────────────────────
sys.path.append(".")
sys.path.append("utils") # If yeeder and fdfd_utils are here

from .yeeder import yeeder3d
# from fdfd_utils import curl_E_to_H # Not directly used in this file's main demo
from sim_globals import SIM

# ─────────────────────────────────────────────────────────────────────────────
#                               Shape Definitions
# ─────────────────────────────────────────────────────────────────────────────
# Shape functions (ellipse, dogbone, etc.) are kept as is,
# as they are assigned to SIM["shape"]["shape_fn"] or used by demo cases.

def ellipse(base_radius=1.0, a=1.0, b=0.5, num_points=200):
    """Ellipse in unit‐space, returns (x_coords, y_coords)."""
    actual_a = base_radius * a
    actual_b = base_radius * b
    t = np.linspace(0, 2*np.pi, num_points, endpoint=True)
    x_coords = actual_a * np.cos(t)
    y_coords = actual_b * np.sin(t)
    return x_coords, y_coords

def dogbone(base_radius=1.0, modulation=0.1, num_points=200):
    """Dogbone‐like shape via radial modulation in unit‐space."""
    t = np.linspace(0, 2*np.pi, num_points, endpoint=True)
    r = base_radius * (1 + modulation * np.cos(2*t))
    x = r * np.cos(t)
    y = r * np.sin(t)
    return x, y

def lobular_shape(base_radius=1.0, lobe_depth=0.1, num_lobes=4, num_points=200):
    """Lobular shape in unit‐space."""
    t = np.linspace(0, 2*np.pi, num_points, endpoint=True)
    r = base_radius * (1 + lobe_depth * np.cos(num_lobes * t))
    x = r * np.cos(t)
    y = r * np.sin(t)
    return x, y

def serrated_circle(base_radius=1.0, serration=0.1, serration_count=12, num_points=200):
    """Serrated circle in unit‐space."""
    t = np.linspace(0, 2*np.pi, num_points, endpoint=True)
    r = base_radius * (1 + serration * np.cos(serration_count * t))
    x = r * np.cos(t)
    y = r * np.sin(t)
    return x, y

def smooth_polygon(base_radius=1.0, sides=5, roundness=0.1, num_points=500):
    """
    Superformula‐based smooth polygon in unit‐space.
    Return (x_coords, y_coords).
    """
    m = float(sides)
    n1 = 1.0 + 10.0 * np.clip(roundness, 0, 1)
    n2 = n1
    n3 = n1
    t = np.linspace(0, 2*np.pi, num_points, endpoint=True)
    cos_term = np.abs(np.cos(m * t / 4.0)) ** n2
    sin_term = np.abs(np.sin(m * t / 4.0)) ** n3
    r_raw = (cos_term + sin_term + 1e-15) ** (-1.0 / n1)
    x_coords = base_radius * r_raw * np.cos(t)
    y_coords = base_radius * r_raw * np.sin(t)
    return x_coords, y_coords

# ─────────────────────────────────────────────────────────────────────────────
#                        SHAPE BASE CLASS & IMPLEMENTATIONS
# ─────────────────────────────────────────────────────────────────────────────
class Shape(ABC):
    """Abstract base class for any shape."""
    @abstractmethod
    def build_epsilon_grid(self, Nx, Ny, Nz, dx, dy, dz, n_bg, n_obj_complex, xp):
        pass

class CylinderShape(Shape):
    """Circular cylinder with subpixel anti‐aliasing."""
    def __init__(self, radius, sub_n=4):
        self.radius = radius
        self.sub_n  = max(1, int(sub_n)) # Ensure sub_n is int

    @staticmethod
    def _generate_subpixel_offsets(sub_n):
        return (np.arange(sub_n) + 0.5)/sub_n - 0.5

    @staticmethod
    def _create_circle_contour(radius, num_points):
        t = np.linspace(0, 2*np.pi, num_points, endpoint=False)
        x_c = radius * np.cos(t)
        y_c = radius * np.sin(t)
        return np.column_stack((x_c, y_c))

    def build_epsilon_grid(self, Nx, Ny, Nz, dx, dy, dz, n_bg, n_obj_complex, xp):
        # Convert shape_params to a dict if it's a DotDict
        params_for_fn = {}
        if hasattr(self.shape_params, 'to_dict') and callable(self.shape_params.to_dict):
            params_for_fn = self.shape_params.to_dict()
        elif isinstance(self.shape_params, dict): # Fallback if it's a dict but not DotDict (should not happen with constructor logic)
            params_for_fn = self.shape_params

        raw = self.shape_fn(**params_for_fn)
        if isinstance(raw, tuple) and len(raw) == 2:
            contours_unit = [raw]
        elif isinstance(raw, list) and all(isinstance(c, tuple) and len(c)==2 for c in raw):
            contours_unit = raw
        else:
            raise ValueError(
                f"{self.shape_fn.__name__} must return (x_array, y_array) or a list of such tuples."
            )

        all_x = np.hstack([c[0] for c in contours_unit])
        all_y = np.hstack([c[1] for c in contours_unit])
        raw_radii = np.sqrt(all_x**2 + all_y**2)
        raw_max_radius = np.max(raw_radii) if raw_radii.size > 0 else 1.0 # Avoid div by zero if empty
        if raw_max_radius < 1e-12: # Effectively no object
            eps_3d = (n_bg**2) * np.ones((Nx, Ny, Nz), dtype=np.complex128)
            mask_xy = np.zeros((Nx, Ny), dtype=np.float32)
            return eps_3d, mask_xy, np.zeros((0,2))

        scale = self.radius_phys / raw_max_radius
        contours_phys_list = []
        for (x_u, y_u) in contours_unit:
            x_p = scale * np.asarray(x_u)
            y_p = scale * np.asarray(y_u)
            coords = np.column_stack((x_p, y_p))
            contours_phys_list.append(coords)

        path_outer = Path(contours_phys_list[0])
        void_paths = [Path(void_coords) for void_coords in contours_phys_list[1:]]

        eps_bg_sq  = n_bg**2
        eps_obj_sq = n_obj_complex**2
        
        # Use the grid dimensions passed as parameters to create coordinate arrays
        # rather than relying on potentially stale global values
        xvals_centers = np.linspace(-Nx*dx/2, Nx*dx/2, Nx)
        yvals_centers = np.linspace(-Ny*dy/2, Ny*dy/2, Ny)
        offsets = AnalyticShape._generate_subpixel_offsets(self.sub_n)

        # Create meshgrid of cell centers
        if xp is cp:
            Xc_centers_mesh, Yc_centers_mesh = xp.meshgrid(cp.asarray(xvals_centers), cp.asarray(yvals_centers), indexing="ij")
            frac_mask_device = xp.zeros((Nx,Ny), dtype=xp.float32)
        else:
            Xc_centers_mesh, Yc_centers_mesh = np.meshgrid(xvals_centers, yvals_centers, indexing="ij")
            frac_mask_device = np.zeros((Nx,Ny), dtype=np.float32)

        # Iterate over each cell to calculate subpixel coverage
        for i_idx in range(Nx):
            for j_idx in range(Ny):
                # Coordinates of the center of the current cell (i,j)
                cell_center_x = xvals_centers[i_idx]
                cell_center_y = yvals_centers[j_idx]
                
                # Generate subpixel points for this specific cell
                subpixel_points_x = cell_center_x + offsets * dx
                subpixel_points_y = cell_center_y + offsets * dy
                
                # Create a grid of subpixel points for the current cell
                sub_X, sub_Y = np.meshgrid(subpixel_points_x, subpixel_points_y, indexing='ij')
                points_in_cell = np.column_stack((sub_X.ravel(), sub_Y.ravel())) # Shape (sub_n*sub_n, 2)
                
                # Check if these points are inside the path
                inside_outer_cell = path_outer.contains_points(points_in_cell)
                inside_any_void_cell = np.zeros_like(inside_outer_cell, dtype=bool)
                for vp in void_paths:
                    inside_any_void_cell |= vp.contains_points(points_in_cell)
                
                final_mask_cell = inside_outer_cell & (~inside_any_void_cell)
                frac_mask_device[i_idx, j_idx] = xp.mean(final_mask_cell.astype(xp.float32))

        if xp is cp:
            mask_xy = cp.asnumpy(frac_mask_device)
        else:
            mask_xy = frac_mask_device

        eps_slice = mask_xy * eps_obj_sq + (1.0 - mask_xy) * eps_bg_sq
        eps_3d = np.repeat(eps_slice[:, :, np.newaxis], Nz, axis=2).astype(np.complex128)
        
        contour = contours_phys_list[0] if contours_phys_list else np.zeros((0,2))
        return eps_3d, mask_xy, contour

class SphereShape(Shape):
    """3D sphere with subpixel sampling (sub_n×sub_n per pixel)."""
    def __init__(self, radius, sub_n=4):
        self.radius = radius
        self.sub_n  = max(1, int(sub_n))

    @staticmethod
    def _generate_subpixel_offsets(sub_n):
        return (np.arange(sub_n) + 0.5)/sub_n - 0.5

    @staticmethod
    def _create_circle_contour(radius, num_points): # For mid-plane visualization
        t = np.linspace(0, 2*np.pi, num_points, endpoint=False)
        x_c = radius * np.cos(t)
        y_c = radius * np.sin(t)
        return np.column_stack((x_c, y_c))

    def build_epsilon_grid(self, Nx, Ny, Nz, dx, dy, dz, n_bg, n_obj_complex, xp):
        eps_bg_sq  = n_bg**2
        eps_obj_sq = n_obj_complex**2

        # Create coordinate arrays using the grid dimensions passed as parameters
        xvals_centers = np.linspace(-Nx*dx/2, Nx*dx/2, Nx)
        yvals_centers = np.linspace(-Ny*dy/2, Ny*dy/2, Ny)
        zvals_centers = np.linspace(-Nz*dz/2, Nz*dz/2, Nz)

        if xp is cp:
            x_d_mesh = cp.asarray(xvals_centers)
            y_d_mesh = cp.asarray(yvals_centers)
            # z_d iterated below
            X, Y = xp.meshgrid(x_d_mesh, y_d_mesh, indexing="ij")
            eps_3d_gpu = xp.zeros((Nx, Ny, Nz), dtype=cp.complex128) # Assuming complex epsilon
        else:
            X, Y = np.meshgrid(xvals_centers, yvals_centers, indexing="ij")
            eps_3d = np.zeros((Nx, Ny, Nz), dtype=np.complex128)

        offsets_cpu = SphereShape._generate_subpixel_offsets(self.sub_n)
        offsets = cp.asarray(offsets_cpu) if xp is cp else offsets_cpu

        mid_z_idx   = Nz // 2
        mask_xy_mid = None # This will store the 2D mask at mid-Z plane

        for k_idx in range(Nz):
            z0_center = zvals_centers[k_idx] # z-coordinate of the current slice's center
            # Effective radius of the 2D circle slice at this z0
            r_slice_sq = self.radius**2 - z0_center**2
            
            if r_slice_sq <= 0: # If slice is outside the sphere
                current_mask_avg = (cp.zeros((Nx, Ny), dtype=cp.float32) if xp is cp
                                   else np.zeros((Nx, Ny), dtype=np.float32))
            else:
                current_sum_mask = (cp.zeros((Nx, Ny), dtype=cp.float32) if xp is cp
                                   else np.zeros((Nx, Ny), dtype=np.float32))
                for ox_sub in offsets:
                    for oy_sub in offsets:
                        subX = X + ox_sub * dx # Subpixel x coord
                        subY = Y + oy_sub * dy # Subpixel y coord
                        # Compare with r_slice_sq for this z-plane
                        dist_xy_sq = subX**2 + subY**2 
                        current_sum_mask += (dist_xy_sq <= r_slice_sq).astype(xp.float32)
                current_mask_avg = current_sum_mask / (self.sub_n**2)

            slice_eps_2d = current_mask_avg * eps_obj_sq + (1.0 - current_mask_avg) * eps_bg_sq
            if xp is cp:
                eps_3d_gpu[:, :, k_idx] = slice_eps_2d
            else:
                eps_3d[:, :, k_idx] = slice_eps_2d

            if k_idx == mid_z_idx:
                mask_xy_mid = (cp.asnumpy(current_mask_avg.copy()) if xp is cp
                               else current_mask_avg.copy())
        
        if mask_xy_mid is None and Nz > 0 : # Handle case if Nz=0 or mid_z_idx issue
             mask_xy_mid = np.zeros((Nx,Ny), dtype=np.float32)


        if xp is cp:
            eps_3d_final = cp.asnumpy(eps_3d_gpu)
        else:
            eps_3d_final = eps_3d

        # Contour for the largest circle (equator of the sphere)
        contour = SphereShape._create_circle_contour(self.radius, num_points=max(100, Nx))
        return eps_3d_final, mask_xy_mid, contour


class AnalyticShape(Shape):
    """User‐supplied 2D contour function, scaled to physical radius, with subpixel averaging."""
    def __init__(self, shape_fn, shape_params, radius_phys, sub_n=4):
        self.shape_fn     = shape_fn
        # Ensure shape_params is a DotDict if it's a dictionary, or keep as is (e.g., if already DotDict or None)
        if isinstance(shape_params, dict) and not isinstance(shape_params, SIM.DotDict): # Access DotDict via SIM
            self.shape_params = SIM.DotDict(shape_params) # Access DotDict via SIM
        else:
            self.shape_params = shape_params or SIM.DotDict({}) # Access DotDict via SIM, ensure it's a DotDict
        self.radius_phys  = radius_phys
        self.sub_n        = max(1, int(sub_n))

    @staticmethod
    def _generate_subpixel_offsets(sub_n):
        return (np.arange(sub_n) + 0.5)/sub_n - 0.5

    def build_epsilon_grid(self, Nx, Ny, Nz, dx, dy, dz, n_bg, n_obj_complex, xp):
        # Convert shape_params to a dict if it's a DotDict
        params_for_fn = {}
        if hasattr(self.shape_params, 'to_dict') and callable(self.shape_params.to_dict):
            params_for_fn = self.shape_params.to_dict()
        elif isinstance(self.shape_params, dict): # Fallback if it's a dict but not DotDict (should not happen with constructor logic)
            params_for_fn = self.shape_params

        raw = self.shape_fn(**params_for_fn)
        if isinstance(raw, tuple) and len(raw) == 2:
            contours_unit = [raw]
        elif isinstance(raw, list) and all(isinstance(c, tuple) and len(c)==2 for c in raw):
            contours_unit = raw
        else:
            raise ValueError(
                f"{self.shape_fn.__name__} must return (x_array, y_array) or a list of such tuples."
            )

        all_x = np.hstack([c[0] for c in contours_unit])
        all_y = np.hstack([c[1] for c in contours_unit])
        raw_radii = np.sqrt(all_x**2 + all_y**2)
        raw_max_radius = np.max(raw_radii) if raw_radii.size > 0 else 1.0 # Avoid div by zero if empty
        if raw_max_radius < 1e-12: # Effectively no object
            eps_3d = (n_bg**2) * np.ones((Nx, Ny, Nz), dtype=np.complex128)
            mask_xy = np.zeros((Nx, Ny), dtype=np.float32)
            return eps_3d, mask_xy, np.zeros((0,2))

        scale = self.radius_phys / raw_max_radius
        contours_phys_list = []
        for (x_u, y_u) in contours_unit:
            x_p = scale * np.asarray(x_u)
            y_p = scale * np.asarray(y_u)
            coords = np.column_stack((x_p, y_p))
            contours_phys_list.append(coords)

        path_outer = Path(contours_phys_list[0])
        void_paths = [Path(void_coords) for void_coords in contours_phys_list[1:]]

        eps_bg_sq  = n_bg**2
        eps_obj_sq = n_obj_complex**2
        
        # eps_3d  = eps_bg_sq * np.ones((Nx, Ny, Nz), dtype=np.complex128) # Will be filled
        # mask_xy = np.zeros((Nx, Ny), dtype=np.float32) # Will be filled

        # Use the grid dimensions passed as parameters to create coordinate arrays
        # rather than relying on potentially stale global values
        xvals_centers = np.linspace(-Nx*dx/2, Nx*dx/2, Nx)
        yvals_centers = np.linspace(-Ny*dy/2, Ny*dy/2, Ny)
        offsets = AnalyticShape._generate_subpixel_offsets(self.sub_n)

        # Create meshgrid of cell centers
        if xp is cp:
            Xc_centers_mesh, Yc_centers_mesh = xp.meshgrid(cp.asarray(xvals_centers), cp.asarray(yvals_centers), indexing="ij")
            frac_mask_device = xp.zeros((Nx,Ny), dtype=xp.float32)
        else:
            Xc_centers_mesh, Yc_centers_mesh = np.meshgrid(xvals_centers, yvals_centers, indexing="ij")
            frac_mask_device = np.zeros((Nx,Ny), dtype=np.float32)


        # Iterate over each cell to calculate subpixel coverage
        for i_idx in range(Nx):
            for j_idx in range(Ny):
                # Coordinates of the center of the current cell (i,j)
                cell_center_x = xvals_centers[i_idx]
                cell_center_y = yvals_centers[j_idx]
                
                # Generate subpixel points for this specific cell
                subpixel_points_x = cell_center_x + offsets * dx
                subpixel_points_y = cell_center_y + offsets * dy
                
                # Create a grid of subpixel points for the current cell
                sub_X, sub_Y = np.meshgrid(subpixel_points_x, subpixel_points_y, indexing='ij')
                points_in_cell = np.column_stack((sub_X.ravel(), sub_Y.ravel())) # Shape (sub_n*sub_n, 2)
                
                # Check if these points are inside the path
                inside_outer_cell = path_outer.contains_points(points_in_cell)
                inside_any_void_cell = np.zeros_like(inside_outer_cell, dtype=bool)
                for vp in void_paths:
                    inside_any_void_cell |= vp.contains_points(points_in_cell)
                
                final_mask_cell = inside_outer_cell & (~inside_any_void_cell)
                frac_mask_device[i_idx, j_idx] = xp.mean(final_mask_cell.astype(xp.float32))

        if xp is cp:
            mask_xy = cp.asnumpy(frac_mask_device)
        else:
            mask_xy = frac_mask_device

        eps_slice = mask_xy * eps_obj_sq + (1.0 - mask_xy) * eps_bg_sq
        eps_3d = np.repeat(eps_slice[:, :, np.newaxis], Nz, axis=2).astype(np.complex128)
        
        contour = contours_phys_list[0] if contours_phys_list else np.zeros((0,2))
        return eps_3d, mask_xy, contour


class MaskShape(Shape):
    def __init__(self, mask_path, radius_phys, sub_n=4, flip=False): # radius_phys unused but for API
        self.mask_path   = mask_path
        self.radius_phys = radius_phys 
        self.sub_n       = max(1, int(sub_n))
        self.flip        = flip

    @staticmethod
    def _generate_subpixel_offsets(sub_n): # normalized to [0,1) for pixel indexing
        return (np.arange(sub_n) + 0.5) / sub_n

    def build_epsilon_grid(self, Nx, Ny, Nz, dx, dy, dz, n_bg, n_obj_complex, xp):
        if cv2 is None:
            raise ImportError(
                "OpenCV (cv2) is required for MaskShape but is not installed or has compatibility issues. "
                "Please install it with: pip install opencv-python"
            )
        mask_gray = cv2.imread(self.mask_path, cv2.IMREAD_GRAYSCALE)
        if mask_gray is None:
            raise FileNotFoundError(f"Mask file not found: '{self.mask_path}'")
        mask_bin_orig = (mask_gray > 127).astype(np.uint8)
        if self.flip: mask_bin_orig = 1 - mask_bin_orig

        H0, W0 = mask_bin_orig.shape
        
        # Cell dimensions in terms of original image pixels
        # How many pixels in the original image correspond to one FDFD cell dimension
        pixels_per_cell_y = H0 / Ny # FDFD cells along Y map to H0 pixels
        pixels_per_cell_x = W0 / Nx # FDFD cells along X map to W0 pixels

        offsets = MaskShape._generate_subpixel_offsets(self.sub_n)

        eps_bg_sq  = n_bg**2
        eps_obj_sq = n_obj_complex**2
        
        # Output arrays
        # mask_xy = np.zeros((Nx, Ny), dtype=np.float32) # For FDFD grid cells
        if xp is cp:
            mask_xy_device = xp.zeros((Nx, Ny), dtype=xp.float32)
        else:
            mask_xy_device = np.zeros((Nx, Ny), dtype=np.float32)


        # Iterate over FDFD grid cells (not image pixels)
        for i_fdfd in range(Nx): # FDFD cell index along x-axis
            for j_fdfd in range(Ny): # FDFD cell index along y-axis
                # Top-left corner of the FDFD cell (i,j) in terms of image pixel coordinates
                img_y_start = j_fdfd * pixels_per_cell_y
                img_x_start = i_fdfd * pixels_per_cell_x
                
                count_inside = 0
                for oy_sub in offsets: # Subpixel offset within the FDFD cell, normalized [0,1)
                    for ox_sub in offsets:
                        # Global image pixel coordinate of the subpixel sample point
                        # The subpixel sample point is (ox_sub, oy_sub) * (cell_width_pixels, cell_height_pixels)
                        # relative to the top-left of the FDFD cell.
                        abs_img_x_coord = img_x_start + ox_sub * pixels_per_cell_x
                        abs_img_y_coord = img_y_start + oy_sub * pixels_per_cell_y
                        
                        # Corresponding pixel index in the original image
                        idx_x_img = int(np.floor(abs_img_x_coord))
                        idx_y_img = int(np.floor(abs_img_y_coord))
                        
                        idx_x_img = np.clip(idx_x_img, 0, W0-1)
                        idx_y_img = np.clip(idx_y_img, 0, H0-1)

                        if mask_bin_orig[idx_y_img, idx_x_img] == 1:
                            count_inside += 1
                
                frac = count_inside / (self.sub_n**2)
                mask_xy_device[i_fdfd, j_fdfd] = frac


        if xp is cp:
            mask_xy = cp.asnumpy(mask_xy_device)
        else:
            mask_xy = mask_xy_device

        eps_slice = mask_xy * eps_obj_sq + (1.0 - mask_xy) * eps_bg_sq
        eps_3d = np.repeat(eps_slice[:, :, np.newaxis], Nz, axis=2).astype(np.complex128)
        
        dummy_contour = np.zeros((0, 2), dtype=float) # No simple contour for mask
        return eps_3d, mask_xy, dummy_contour


class NanoHoleArrayShape(Shape):
    def __init__(self, hole_radius, period, depth_fraction=1.0, sub_n=4):
        self.hole_radius    = hole_radius
        self.period         = period
        self.depth_fraction = float(depth_fraction)
        self.sub_n          = max(1, int(sub_n))
        if not (0.0 < self.depth_fraction <= 1.0):
            raise ValueError("depth_fraction must be in (0, 1].")

    @staticmethod
    def _generate_subpixel_offsets(sub_n):
        return (np.arange(sub_n) + 0.5)/sub_n - 0.5

    def build_epsilon_grid(self, Nx, Ny, Nz, dx, dy, dz, n_bg, n_obj_complex, xp):
        eps_bg_sq  = n_bg**2    # Permittivity of holes (background material)
        eps_obj_sq = n_obj_complex**2 # Permittivity of slab material

        depth_slices = int(round(Nz * self.depth_fraction))
        z_start_idx = (Nz - depth_slices) // 2
        z_end_idx   = z_start_idx + depth_slices

        # Create coordinate arrays using the grid dimensions passed as parameters
        xvals_centers = np.linspace(-Nx*dx/2, Nx*dx/2, Nx)
        yvals_centers = np.linspace(-Ny*dy/2, Ny*dy/2, Ny)

        if xp is cp:
            x_d_mesh = cp.asarray(xvals_centers)
            y_d_mesh = cp.asarray(yvals_centers)
            X_centers, Y_centers = xp.meshgrid(x_d_mesh, y_d_mesh, indexing="ij")
            sum_mask_device = cp.zeros((Nx, Ny), dtype=cp.float32)
        else:
            X_centers, Y_centers = np.meshgrid(xvals_centers, yvals_centers, indexing="ij")
            sum_mask_device = np.zeros((Nx, Ny), dtype=np.float32)

        offsets_cpu = NanoHoleArrayShape._generate_subpixel_offsets(self.sub_n)
        offsets = cp.asarray(offsets_cpu) if xp is cp else offsets_cpu

        # For each subpixel offset combination:
        for ox_sub in offsets:
            for oy_sub in offsets:
                # Calculate subpixel coordinates across the entire grid
                subX_coords = X_centers + ox_sub * dx
                subY_coords = Y_centers + oy_sub * dy
                
                # Fold coordinates into the unit cell of the nanohole array
                # This correctly handles placement of holes relative to simulation domain center
                x_folded = ((subX_coords + 0.5*self.period) % self.period) - 0.5*self.period
                y_folded = ((subY_coords + 0.5*self.period) % self.period) - 0.5*self.period
                
                dist_sq_from_hole_center = x_folded**2 + y_folded**2
                # Points inside a hole (mask_is_hole = 1 if inside hole, 0 if in slab material)
                mask_is_hole_subpixel = (dist_sq_from_hole_center <= self.hole_radius**2).astype(xp.float32)
                # We want fraction of slab material, so (1 - mask_is_hole)
                sum_mask_device += (1.0 - mask_is_hole_subpixel)
        
        # Average over subpixels to get fraction of slab material in each FDFD cell
        mask_is_slab_material_2D = sum_mask_device / (self.sub_n**2)

        # Initialize full 3D epsilon to background (hole material)
        eps_3d = np.full((Nx, Ny, Nz), fill_value=eps_bg_sq, dtype=np.complex128)

        if xp is cp:
            mask_is_slab_material_2D_np = cp.asnumpy(mask_is_slab_material_2D)
        else:
            mask_is_slab_material_2D_np = mask_is_slab_material_2D

        # Within the perforated depth, apply the 2D pattern
        # eps = frac_slab * eps_slab + (1-frac_slab) * eps_hole
        # Here, mask_is_slab_material_2D_np is frac_slab
        # eps_bg_sq is eps_hole, eps_obj_sq is eps_slab
        for k_idx in range(z_start_idx, z_end_idx):
            eps_3d[:, :, k_idx] = (mask_is_slab_material_2D_np * eps_obj_sq +
                                  (1.0 - mask_is_slab_material_2D_np) * eps_bg_sq)
        
        mid_z_idx = Nz // 2
        if z_start_idx <= mid_z_idx < z_end_idx:
            # mask_xy_mid should represent the fraction of slab material at mid-plane
            mask_xy_mid = mask_is_slab_material_2D_np.copy()
        else:
            # If mid-plane is outside perforated region, it's all background (hole material)
            # so fraction of slab is 0.
            mask_xy_mid = np.zeros((Nx, Ny), dtype=np.float32)


        num_pts_contour = max(100, Nx)
        t_contour = np.linspace(0, 2*np.pi, num_pts_contour, endpoint=False)
        contour_single_hole = np.column_stack((
            self.hole_radius * np.cos(t_contour),
            self.hole_radius * np.sin(t_contour)
        ))
        return eps_3d, mask_xy_mid, contour_single_hole


class PML:
    @staticmethod
    def create_distance_arrays(Nx, Ny, Nz, NPML, PBC):
        NXLO, NXHI, NYLO, NYHI, NZLO, NZHI = NPML
        # enforce max half-space
        NXLO = min(NXLO, Nx//2); NXHI = min(NXHI, Nx//2)
        NYLO = min(NYLO, Ny//2); NYHI = min(NYHI, Ny//2)
        NZLO = min(NZLO, Nz//2); NZHI = min(NZHI, Nz//2)
        # disable PML where periodic
        if PBC[0]: NXLO = NXHI = 0
        if PBC[1]: NYLO = NYHI = 0
        if PBC[2]: NZLO = NZHI = 0

        # build 1D profiles rising from 0→1 across each PML
        xi_x = np.zeros(Nx, dtype=float)
        if NXLO > 0:
            for i in range(NXLO):
                xi_x[i] = (NXLO - i) / NXLO
        if NXHI > 0:
            for i in range(NXHI):
                xi_x[Nx-NXHI + i] = (i + 1) / NXHI

        xi_y = np.zeros(Ny, dtype=float)
        if NYLO > 0:
            for j in range(NYLO):
                xi_y[j] = (NYLO - j) / NYLO
        if NYHI > 0:
            for j in range(NYHI):
                xi_y[Ny-NYHI + j] = (j + 1) / NYHI

        xi_z = np.zeros(Nz, dtype=float)
        if NZLO > 0:
            for k in range(NZLO):
                xi_z[k] = (NZLO - k) / NZLO
        if NZHI > 0:
            for k in range(NZHI):
                xi_z[Nz-NZHI + k] = (k + 1) / NZHI

        # sanity check
        if xi_x.shape[0] != Nx: xi_x = np.zeros(Nx)
        if xi_y.shape[0] != Ny: xi_y = np.zeros(Ny)
        if xi_z.shape[0] != Nz: xi_z = np.zeros(Nz)

        # broadcast to 3D and take the max so any one direction dominates
        Xi_x_3d, Xi_y_3d, Xi_z_3d = np.meshgrid(xi_x, xi_y, xi_z, indexing="ij")
        return np.maximum(np.maximum(Xi_x_3d, Xi_y_3d), Xi_z_3d)

    @staticmethod
    def apply_taper(eps_3d, eps_bg_sq, Xi, amax, p_taper, impedance_taper=False):
        # sharpen the ramp with the exponent
        if not impedance_taper:
            f = Xi**p_taper
            return (1.0 - f) * eps_3d + f * eps_bg_sq
        else:
            eps_t = eps_3d.copy()
            imp_term = amax * (Xi**p_taper)
            factor   = 1.0 + imp_term**2
            mask     = Xi > 0
            eps_t[mask] *= factor[mask]
            return eps_t

    @staticmethod
    def create_s_vectors(Nx, Ny, Nz, NPML, PBC,
                         dx, dy, dz,
                         omega, eps0,
                         sigma_max, p_sigma,
                         kappa_max=1.0, p_kappa=1.0,
                         alpha_max=0.0, p_alpha=1.0, use_cfs=False):

        NXLO, NXHI, NYLO, NYHI, NZLO, NZHI = NPML
        # same PBC logic as before
        if PBC[0] == 1: NXLO = NXHI = 0
        else: NXLO = min(NXLO, Nx//2); NXHI = min(NXHI, Nx//2)
        if PBC[1] == 1: NYLO = NYHI = 0
        else: NYLO = min(NYLO, Ny//2); NYHI = min(NYHI, Ny//2)
        if PBC[2] == 1: NZLO = NZHI = 0
        else: NZLO = min(NZLO, Nz//2); NZHI = min(NZHI, Nz//2)

        def profile_1d(Ncells, vmax, p, is_kappa=False, is_alpha=False):
            if Ncells == 0:
                return np.array([])
            u = np.linspace(0.0, 1.0, Ncells)
            if is_kappa:
                return 1.0 + (vmax - 1.0) * (u**p)
            if is_alpha:
                return vmax * ((1.0 - u)**p)
            return vmax * (u**p)

        # build 1D σ, κ, α profiles exactly as before
        sigma_x = np.zeros(Nx); kappa_x = np.ones(Nx); alpha_x = np.zeros(Nx)
        if NXLO>0:
            sigma_x[:NXLO] = profile_1d(NXLO, sigma_max, p_sigma)[::-1]
            if use_cfs:
                kappa_x[:NXLO]=profile_1d(NXLO, kappa_max, p_kappa, is_kappa=True)[::-1]
                alpha_x[:NXLO]=profile_1d(NXLO, alpha_max, p_alpha, is_alpha=True)[::-1]
        if NXHI>0:
            sigma_x[Nx-NXHI:] = profile_1d(NXHI, sigma_max, p_sigma)
            if use_cfs:
                kappa_x[Nx-NXHI:]=profile_1d(NXHI, kappa_max, p_kappa, is_kappa=True)
                alpha_x[Nx-NXHI:]=profile_1d(NXHI, alpha_max, p_alpha, is_alpha=True)

        sigma_y = np.zeros(Ny); kappa_y = np.ones(Ny); alpha_y = np.zeros(Ny)
        if NYLO>0:
            sigma_y[:NYLO] = profile_1d(NYLO, sigma_max, p_sigma)[::-1]
            if use_cfs:
                kappa_y[:NYLO]=profile_1d(NYLO, kappa_max, p_kappa, is_kappa=True)[::-1]
                alpha_y[:NYLO]=profile_1d(NYLO, alpha_max, p_alpha, is_alpha=True)[::-1]
        if NYHI>0:
            sigma_y[Ny-NYHI:] = profile_1d(NYHI, sigma_max, p_sigma)
            if use_cfs:
                kappa_y[Ny-NYHI:]=profile_1d(NYHI, kappa_max, p_kappa, is_kappa=True)
                alpha_y[Ny-NYHI:]=profile_1d(NYHI, alpha_max, p_alpha, is_alpha=True)

        sigma_z = np.zeros(Nz); kappa_z = np.ones(Nz); alpha_z = np.zeros(Nz)
        if NZLO>0:
            sigma_z[:NZLO] = profile_1d(NZLO, sigma_max, p_sigma)[::-1]
            if use_cfs:
                kappa_z[:NZLO]=profile_1d(NZLO, kappa_max, p_kappa, is_kappa=True)[::-1]
                alpha_z[:NZLO]=profile_1d(NZLO, alpha_max, p_alpha, is_alpha=True)[::-1]
        if NZHI>0:
            sigma_z[Nz-NZHI:] = profile_1d(NZHI, sigma_max, p_sigma)
            if use_cfs:
                kappa_z[Nz-NZHI:]=profile_1d(NZHI, kappa_max, p_kappa, is_kappa=True)
                alpha_z[Nz-NZHI:]=profile_1d(NZHI, alpha_max, p_alpha, is_alpha=True)

        # assemble 3D s-factors
        s_x = kappa_x + sigma_x/(alpha_x + 1j*omega*eps0)
        s_y = kappa_y + sigma_y/(alpha_y + 1j*omega*eps0)
        s_z = kappa_z + sigma_z/(alpha_z + 1j*omega*eps0)

        s_x_3d = np.broadcast_to(s_x[:,None,None], (Nx,Ny,Nz)).copy()
        s_y_3d = np.broadcast_to(s_y[None,:,None], (Nx,Ny,Nz)).copy()
        s_z_3d = np.broadcast_to(s_z[None,None,:], (Nx,Ny,Nz)).copy()

        return s_x_3d, s_y_3d, s_z_3d

# ─────────────────────────────────────────────────────────────────────────────
#                                 DEVICE CLASS
# ─────────────────────────────────────────────────────────────────────────────
class Device:
    def __init__(self, Nx, Ny, Nz, dx, dy, dz, NPML, PBC,
                 n_bg, n_obj_real, n_obj_imag,
                 shape_obj, wavelength, sub_n=4,
                 pml_opts=None,
                 eta0=None,
                 visualize=False, title_prefix="device", save_dir="results"):

        self.Nx, self.Ny, self.Nz = Nx, Ny, Nz
        self.dx, self.dy, self.dz = dx, dy, dz
        self.NPML = NPML; self.PBC = PBC
        self.n_bg = n_bg; self.n_obj_complex = n_obj_real + 1j*n_obj_imag
        self.shape_obj = shape_obj; self.sub_n = int(sub_n)

        self.wavelength = wavelength
        self.omega = 2 * np.pi * SIM.physical_constants.c0 / wavelength
        self.eps0 = SIM.physical_constants.eps0
        self.eta0 = eta0 if eta0 is not None else SIM.physical_constants.eta0

        # Process PML options from dict
        pml_opts = pml_opts or {}
        self.p_sigma = pml_opts.get("p_sigma", 3.0)
        self.pml_kappa_max = pml_opts.get("kappa_max", 1.0)
        self.pml_p_kappa = pml_opts.get("p_kappa", 3.0)
        self.pml_alpha_max = pml_opts.get("alpha_max", 0.0)
        self.pml_p_alpha = pml_opts.get("p_alpha", 1.0)
        self.use_cfs = pml_opts.get("use_cfs", False)
        self.p_taper = pml_opts.get("p_taper", 3.0)
        self.amax = pml_opts.get("amax", 3.0)
        
        sigma_max_in = pml_opts.get("sigma_max", None)
        if sigma_max_in is None:
            self.sigma_max = (self.p_sigma + 1) / (150.0 * np.pi * dx)
        else:
            self.sigma_max = sigma_max_in

        try:
            if cp is not None and cp.cuda.runtime.getDeviceCount() > 0:
                cp.cuda.Device(0).use(); self.xp = cp
            else: self.xp = np
        except Exception: self.xp = np

        self.eps3d, self.mask_xy, self.contour = self._build_epsilon_with_pml()

        Ntotal = Nx * Ny * Nz
        eps_flat_tapered = self.eps3d.ravel().astype(np.complex128)
        # Background epsilon for A_bg should be untapered n_bg^2
        eps_bg_sq_untapered = (n_bg**2) * np.ones(Ntotal, dtype=np.complex128)

        EPS_MAT_TAPERED = sp.diags(eps_flat_tapered, 0, format="csc")
        EPS_BG_MAT_UNTAPERED = sp.diags(eps_bg_sq_untapered, 0, format="csc")
        
        self.EPS_BIG    = sp.block_diag([EPS_MAT_TAPERED]*3, format="csc")
        self.EPS_BG_BIG = sp.block_diag([EPS_BG_MAT_UNTAPERED]*3, format="csc")


        self.InvSx, self.InvSy, self.InvSz = self._build_1_over_s_diagonals()

        if visualize:
            self._plot_combined_pml_eps(save_dir, title_prefix)
            # Call the new detailed PML epsilon plotter
            plot_pml_epsilon_details_one_row(
                self.eps3d, self.NPML, self.dx, self.Nx, self.Ny, self.Nz, self.PBC,
                SIM.derived.XVALS, SIM.derived.YVALS, SIM.derived.ZVALS, # Assuming these match device grid
                output_dir=save_dir, title_prefix=title_prefix
            )

    def _build_epsilon_with_pml(self):
        eps_3d_raw, mask_xy, contour = self.shape_obj.build_epsilon_grid(
            self.Nx, self.Ny, self.Nz, self.dx, self.dy, self.dz,
            self.n_bg, self.n_obj_complex, self.xp
        )
        Xi = PML.create_distance_arrays(self.Nx, self.Ny, self.Nz, self.NPML, self.PBC)
        eps_bg_sq = self.n_bg**2

        is_cyl = isinstance(self.shape_obj, CylinderShape)
        has_z_pml = (self.PBC[2] == 0) and (self.NPML[4] > 0 or self.NPML[5] > 0)
        
        # Use pml.gtype for geometry check
        impedance_flag = (is_cyl and has_z_pml and SIM.simulation.pml.gtype == "cartesian")

        eps_tapered = PML.apply_taper(
            eps_3d_raw, eps_bg_sq, Xi, self.amax, self.p_taper,
            impedance_taper=impedance_flag
        )
        return eps_tapered, mask_xy, contour

    def _build_1_over_s_diagonals(self):
        s_x, s_y, s_z = PML.create_s_vectors(
            self.Nx, self.Ny, self.Nz, self.NPML, self.PBC,
            self.dx, self.dy, self.dz, self.omega, self.eps0,
            self.sigma_max, self.p_sigma,
            self.pml_kappa_max, self.pml_p_kappa,
            self.pml_alpha_max, self.pml_p_alpha, self.use_cfs
        )
        InvSx = sp.diags((1.0/s_x).ravel(), 0, format="csc")
        InvSy = sp.diags((1.0/s_y).ravel(), 0, format="csc")
        InvSz = sp.diags((1.0/s_z).ravel(), 0, format="csc")
        return InvSx, InvSy, InvSz

    def build_STRETCHED_CURL_MATRICES(self, kinc):
        DEX, DEY, DEZ, DHX, DHY, DHZ = yeeder3d(
            (self.Nx, self.Ny, self.Nz), (self.dx, self.dy, self.dz),
            self.PBC, kinc=kinc # Pass kinc for Bloch BCs if PBC and kinc non-zero
        )
        # Apply 1/s scaling to derivatives for stretched coordinates
        # CE: curl E related terms for H update
        # CH: curl H related terms for E update (Maxwell's E-field equation)
        # Curl E = -j omega mu H  => H = (1/-j omega mu) Curl E
        # Curl H = J + j omega eps E => E = (1/j omega eps) (Curl H - J)
        # Here, source is via scattered field formulation, so J is implicit in RHS.

        # For CE = (1/-j eta0) [ 0  -Dz  Dy ] etc. using prompt convention
        # For CH = (-j eta0)   [ 0  -Dz  Dy ] etc. using prompt convention

        # It seems convention was CE for -1/(jw mu0) * curl and CH for 1/(jw eps0) * curl
        # Or eta0 scaling applied as in prompt. Let's stick to prompt's final matrix form.
        # Scaling by -1/(1j * self.eta0) for CE means it's related to H-field computation (mu part)
        # Scaling by (-1j * self.eta0) for CH means it's related to E-field computation (eps part, via eta0^2 = mu0/eps0)

        CE = sp.bmat([
            [None, -self.InvSz @ DEZ, self.InvSy @ DEY],
            [self.InvSz @ DEZ, None, -self.InvSx @ DEX],
            [-self.InvSy @ DEY, self.InvSx @ DEX, None]
        ], format="csc") * (-1.0 / (1j * self.eta0)) # Matches prompt's CE for H = CE @ E
        
        CH = sp.bmat([
            [None, -self.InvSz @ DHZ, self.InvSy @ DHY],
            [self.InvSz @ DHZ, None, -self.InvSx @ DHX],
            [-self.InvSy @ DHY, self.InvSx @ DHX, None]
        ], format="csc") * (-1j * self.eta0) # Matches prompt's CH for E = CH @ H (if source free)
                                          # System is A = CH@CE - omega^2 eps_mu I for direct solve.
                                          # Here system seems A = CH@CE - EPS_BIG, implying EPS_BIG = omega^2 eps * I.
                                          # This needs EPS_BIG to be k0^2 * eps_r * I
        return CE, CH


    def _plot_combined_pml_eps(self, save_dir, title_prefix):
        Nx, Ny, Nz = self.Nx, self.Ny, self.Nz
        # These should be cell-center coordinates for consistent indexing with eps3d
        xvals = SIM.derived.XVALS  # Assumes Device is for main SIM grid
        yvals = SIM.derived.YVALS
        zvals = SIM.derived.ZVALS
        
        # Check if Nx,Ny,Nz of device match SIM.derived
        if not (Nx == SIM.derived.Nx and Ny == SIM.derived.Ny and Nz == SIM.derived.Nz):
            print("Warning: Device dimensions do not match SIM derived dimensions. Plotting may use inconsistent XVALS.")
            # Fallback or recompute xvals, yvals, zvals for the device's specific grid
            domain_side_x = Nx * self.dx
            domain_side_y = Ny * self.dy
            domain_side_z = Nz * self.dz
            xvals = np.linspace(-domain_side_x/2 + self.dx/2, domain_side_x/2 - self.dx/2, Nx)
            yvals = np.linspace(-domain_side_y/2 + self.dy/2, domain_side_y/2 - self.dy/2, Ny)
            zvals = np.linspace(-domain_side_z/2 + self.dz/2, domain_side_z/2 - self.dz/2, Nz)


        os.makedirs(save_dir, exist_ok=True)
        plot_combined_pml_eps_one_row(
            self.eps3d, self.NPML, self.dx, Nx, Ny, Nz, self.PBC,
            xvals, yvals, zvals, output_dir=save_dir, title_prefix=title_prefix,
            n_obj_real=np.real(self.n_obj_complex) # Pass n_obj_real for color limits
        )
        plot_pml_only_one_row( # Added missing call from original
            self.eps3d, self.NPML, self.dx, Nx, Ny, Nz, self.PBC,
            xvals, yvals, zvals, output_dir=save_dir, title_prefix=title_prefix
        )
        plot_eps_only_one_row( # Added missing call from original
            self.eps3d, self.NPML, self.dx, Nx, Ny, Nz, self.PBC,
            xvals, yvals, zvals, n_obj_real=np.real(self.n_obj_complex),
            output_dir=save_dir, title_prefix=title_prefix
        )


# Plotting helper functions (_draw_dashed_interior, _get_extent, etc.)
# These functions don't directly call SIM but use its data passed as arguments.
# Ensure SIM calls are made at higher levels that call these plotters.
def _draw_dashed_interior(ax, _unused_extent, NPML, PBC, xvals, yvals, zvals, plane,
                          color="white", linestyle="--", linewidth=1):
    NXLO, NXHI, NYLO, NYHI, NZLO, NZHI = NPML
    if PBC[0]: NXLO = NXHI = 0
    if PBC[1]: NYLO = NYHI = 0
    if PBC[2]: NZLO = NZHI = 0

    # Half cell shifts for drawing lines at cell boundaries
    dxh = (xvals[1] - xvals[0])/2 if len(xvals)>1 else 0
    dyh = (yvals[1] - yvals[0])/2 if len(yvals)>1 else 0
    dzh = (zvals[1] - zvals[0])/2 if len(zvals)>1 else 0
    
    # PML interior boundary coordinates
    x0_pml_int = xvals[NXLO] - dxh if NXLO > 0 else xvals[0] - dxh
    x1_pml_int = xvals[len(xvals) - NXHI - 1] + dxh if NXHI > 0 else xvals[-1] + dxh
    y0_pml_int = yvals[NYLO] - dyh if NYLO > 0 else yvals[0] - dyh
    y1_pml_int = yvals[len(yvals) - NYHI - 1] + dyh if NYHI > 0 else yvals[-1] + dyh
    z0_pml_int = zvals[NZLO] - dzh if NZLO > 0 else zvals[0] - dzh
    z1_pml_int = zvals[len(zvals) - NZHI - 1] + dzh if NZHI > 0 else zvals[-1] + dzh

    # Use full domain extents for drawing lines that should span the plot edges
    x_plot_min, x_plot_max = xvals[0]-dxh, xvals[-1]+dxh
    y_plot_min, y_plot_max = yvals[0]-dyh, yvals[-1]+dyh
    z_plot_min, z_plot_max = zvals[0]-dzh, zvals[-1]+dzh

    if plane == "xy":
        if NXLO > 0: ax.plot([x0_pml_int, x0_pml_int], [y_plot_min, y_plot_max], linestyle, color=color, lw=linewidth)
        if NXHI > 0: ax.plot([x1_pml_int, x1_pml_int], [y_plot_min, y_plot_max], linestyle, color=color, lw=linewidth)
        if NYLO > 0: ax.plot([x_plot_min, x_plot_max], [y0_pml_int, y0_pml_int], linestyle, color=color, lw=linewidth)
        if NYHI > 0: ax.plot([x_plot_min, x_plot_max], [y1_pml_int, y1_pml_int], linestyle, color=color, lw=linewidth)
    elif plane == "xz":
        if NXLO > 0: ax.plot([x0_pml_int, x0_pml_int], [z_plot_min, z_plot_max], linestyle, color=color, lw=linewidth)
        if NXHI > 0: ax.plot([x1_pml_int, x1_pml_int], [z_plot_min, z_plot_max], linestyle, color=color, lw=linewidth)
        if NZLO > 0: ax.plot([x_plot_min, x_plot_max], [z0_pml_int, z0_pml_int], linestyle, color=color, lw=linewidth)
        if NZHI > 0: ax.plot([x_plot_min, x_plot_max], [z1_pml_int, z1_pml_int], linestyle, color=color, lw=linewidth)
    elif plane == "yz":
        if NYLO > 0: ax.plot([y0_pml_int, y0_pml_int], [z_plot_min, z_plot_max], linestyle, color=color, lw=linewidth)
        if NYHI > 0: ax.plot([y1_pml_int, y1_pml_int], [z_plot_min, z_plot_max], linestyle, color=color, lw=linewidth)
        if NZLO > 0: ax.plot([y_plot_min, y_plot_max], [z0_pml_int, z0_pml_int], linestyle, color=color, lw=linewidth)
        if NZHI > 0: ax.plot([y_plot_min, y_plot_max], [z1_pml_int, z1_pml_int], linestyle, color=color, lw=linewidth)


def _get_extent(xvals, yvals): # For imshow cell boundaries
    dxh = (xvals[1]-xvals[0])/2 if len(xvals)>1 else 0.0
    dyh = (yvals[1]-yvals[0])/2 if len(yvals)>1 else 0.0
    return [xvals[0]-dxh, xvals[-1]+dxh, yvals[0]-dyh, yvals[-1]+dyh]

def plot_pml_only_one_row(eps_3d, NPML, dx, Nx, Ny, Nz, PBC,
                          xvals, yvals, zvals, output_dir=None, title_prefix=""):
    Xi = PML.create_distance_arrays(Nx, Ny, Nz, NPML, PBC)
    mid_x, mid_y, mid_z = Nx//2, Ny//2, Nz//2
    
    slices_data = []
    if Nx > 1 and Ny > 1: slices_data.append({'data': Xi[:,:,mid_z].T, 'extent': _get_extent(xvals,yvals), 'plane':'xy', 'xlabel': 'x [m]', 'ylabel': 'y [m]'})
    if Nx > 1 and Nz > 1: slices_data.append({'data': Xi[:,mid_y,:].T, 'extent': _get_extent(xvals,zvals), 'plane':'xz', 'xlabel': 'x [m]', 'ylabel': 'z [m]'})
    if Ny > 1 and Nz > 1: slices_data.append({'data': Xi[mid_x,:,:].T, 'extent': _get_extent(yvals,zvals), 'plane':'yz', 'xlabel': 'y [m]', 'ylabel': 'z [m]'})

    if not slices_data:
        print(f"Skipping PML taper plot for {title_prefix} - no suitable 2D planes.")
        return

    fig, axes = plt.subplots(1, len(slices_data), figsize=(5 * len(slices_data), 4), constrained_layout=True)
    if len(slices_data) == 1: axes = [axes] # Ensure axes is iterable

    im = None # To store the last image mappable
    for i, slice_info in enumerate(slices_data):
        ax = axes[i]
        im = ax.imshow(slice_info['data'], origin="lower", extent=slice_info['extent'], cmap="plasma", vmin=0, vmax=1, aspect="auto")
        _draw_dashed_interior(ax, slice_info['extent'], NPML, PBC, xvals, yvals, zvals, slice_info['plane'])
        ax.set_xlabel(slice_info['xlabel']); ax.set_ylabel(slice_info['ylabel'])
        if abs((slice_info['extent'][1]-slice_info['extent'][0]) - (slice_info['extent'][3]-slice_info['extent'][2])) < 1e-9 * abs(slice_info['extent'][1]-slice_info['extent'][0]+slice_info['extent'][3]-slice_info['extent'][2]):
            ax.set_aspect('equal', adjustable='box')

    if im: # If any image was plotted
        fig.colorbar(im, ax=axes, orientation="vertical", aspect=20*len(slices_data), shrink=0.7).set_label("Ξ (taper)")
    
    fig.suptitle(f"{title_prefix} - PML Taper Profile (Ξ)", fontsize=10)
    # constrained_layout=True handles tight_layout aspects.
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        fig.savefig(os.path.join(output_dir, f"{title_prefix.replace(' ', '_')}_pml_taper.png"), dpi=150)
    plt.close(fig)

def plot_eps_only_one_row(eps_3d, NPML, dx, Nx, Ny, Nz, PBC,
                          xvals, yvals, zvals, n_obj_real,
                          output_dir=None, title_prefix=""):
    eps_real = np.real(eps_3d)
    mid_x, mid_y, mid_z = Nx//2, Ny//2, Nz//2
    
    Xi = PML.create_distance_arrays(Nx, Ny, Nz, NPML, PBC) # For contour overlay

    slices_data = []
    if Nx > 1 and Ny > 1: slices_data.append({'data': eps_real[:,:,mid_z].T, 'xi_data': Xi[:,:,mid_z].T, 'extent': _get_extent(xvals,yvals), 'plane':'xy', 'xlabel': 'x [m]', 'ylabel': 'y [m]'})
    if Nx > 1 and Nz > 1: slices_data.append({'data': eps_real[:,mid_y,:].T, 'xi_data': Xi[:,mid_y,:].T, 'extent': _get_extent(xvals,zvals), 'plane':'xz', 'xlabel': 'x [m]', 'ylabel': 'z [m]'})
    if Ny > 1 and Nz > 1: slices_data.append({'data': eps_real[mid_x,:,:].T, 'xi_data': Xi[mid_x,:,:].T, 'extent': _get_extent(yvals,zvals), 'plane':'yz', 'xlabel': 'y [m]', 'ylabel': 'z [m]'})

    if not slices_data:
        print(f"Skipping Re(ε) plot for {title_prefix} - no suitable 2D planes.")
        return

    fig, axes = plt.subplots(1, len(slices_data), figsize=(5 * len(slices_data), 4), constrained_layout=True)
    if len(slices_data) == 1: axes = [axes]

    eps_bg_sq_val = SIM.simulation.n_bg**2 
    eps_vmin, eps_vmax = eps_bg_sq_val, n_obj_real**2
    
    im = None
    for i, slice_info in enumerate(slices_data):
        ax = axes[i]
        im = ax.imshow(slice_info['data'], origin="lower", extent=slice_info['extent'], cmap="viridis", vmin=eps_vmin, vmax=eps_vmax, aspect="auto")
        ax.contour(slice_info['xi_data'], levels=[1e-6], colors="w", linestyles=":", extent=slice_info['extent'], linewidths=0.8) # PML boundary
        _draw_dashed_interior(ax, slice_info['extent'], NPML, PBC, xvals, yvals, zvals, slice_info['plane'], color="lightgrey") 
        ax.set_xlabel(slice_info['xlabel']); ax.set_ylabel(slice_info['ylabel'])
        if abs((slice_info['extent'][1]-slice_info['extent'][0]) - (slice_info['extent'][3]-slice_info['extent'][2])) < 1e-9 * abs(slice_info['extent'][1]-slice_info['extent'][0]+slice_info['extent'][3]-slice_info['extent'][2]):
            ax.set_aspect('equal', adjustable='box')

    if im:
        fig.colorbar(im, ax=axes, orientation="vertical", aspect=20*len(slices_data), shrink=0.7).set_label("Re(ε)")
        
    fig.suptitle(f"{title_prefix} - Real Permittivity (ε)", fontsize=10)
    if output_dir:
        fig.savefig(os.path.join(output_dir, f"{title_prefix.replace(' ', '_')}_eps_real.png"), dpi=150)
    plt.close(fig)
def plot_combined_pml_eps_one_row(eps_3d, NPML, dx, Nx, Ny, Nz, PBC,
                                  xvals, yvals, zvals, output_dir=None, title_prefix="",
                                  *, n_obj_real=2.0):
    Xi = PML.create_distance_arrays(Nx,Ny,Nz,NPML,PBC)
    mid_x, mid_y, mid_z = Nx//2, Ny//2, Nz//2
    
    slices_data = []
    # Prepare data for each plottable plane, already transposed for imshow
    # XY plane data (Z is vertical axis of data, X is horizontal - for eps_3d[X,Y,mid_Z])
    # imshow plots array[row, col] with row vertical. So if Y is vertical, X horizontal: data should be [y_idx, x_idx]
    # eps_3d[:,:,mid_z] is (Nx, Ny). Transposed is (Ny, Nx). This is correct for Y-vertical, X-horizontal.
    if Nx > 1 and Ny > 1: slices_data.append({
        'eps_data': np.real(eps_3d[:,:,mid_z]).T, 
        'xi_data': Xi[:,:,mid_z].T, 
        'extent': _get_extent(xvals,yvals), 'plane':'xy', 'xlabel':'x [m]', 'ylabel':'y [m]'
    })
    # XZ plane data (eps_3d[X,mid_Y,Z])
    # Slice eps_3d[:,mid_y,:] is (Nx, Nz). Transposed is (Nz, Nx). Correct for Z-vertical, X-horizontal.
    if Nx > 1 and Nz > 1: slices_data.append({
        'eps_data': np.real(eps_3d[:,mid_y,:]).T, 
        'xi_data': Xi[:,mid_y,:].T, 
        'extent': _get_extent(xvals,zvals), 'plane':'xz', 'xlabel':'x [m]', 'ylabel':'z [m]'
    })
    # YZ plane data (eps_3d[mid_X,Y,Z])
    # Slice eps_3d[mid_x,:,:] is (Ny, Nz). Transposed is (Nz, Ny). Correct for Z-vertical, Y-horizontal.
    if Ny > 1 and Nz > 1: slices_data.append({
        'eps_data': np.real(eps_3d[mid_x,:,:]).T, 
        'xi_data': Xi[mid_x,:,:].T, 
        'extent': _get_extent(yvals,zvals), 'plane':'yz', 'xlabel':'y [m]', 'ylabel':'z [m]'
    })

    if not slices_data:
        print(f"Skipping Combined PML+Eps plot for {title_prefix} - no suitable 2D planes.")
        return
        
    eps_bg_sq_val = SIM.simulation.n_bg**2
    eps_vmin, eps_vmax = eps_bg_sq_val, n_obj_real**2

    num_plots = len(slices_data)
    fig = plt.figure(figsize=(5 * num_plots + 1.5, 5), constrained_layout=True)
    gs_outer = fig.add_gridspec(1, num_plots + 1, width_ratios=[5]*num_plots + [1]) # Adjusted ratio for colorbars

    axes = [fig.add_subplot(gs_outer[0, i]) for i in range(num_plots)]
    
    im_xi_ref, im_eps_ref = None, None 

    for i, slice_info in enumerate(slices_data):
        ax = axes[i]
        # obj_mask should be derived from the already transposed slice_info['eps_data']
        obj_mask = (slice_info['eps_data'] > (eps_bg_sq_val + 1e-9 * abs(eps_bg_sq_val))).astype(np.float32)
        
        im_xi_ref = ax.imshow(slice_info['xi_data'], origin="lower", extent=slice_info['extent'], cmap="plasma", vmin=0, vmax=1, aspect="auto")
        
        # CORRECTED LINE: Removed the erroneous extra .T on the masked data
        im_eps_ref = ax.imshow(np.ma.masked_where(obj_mask <= 0.5, slice_info['eps_data']), 
                               origin="lower", extent=slice_info['extent'], cmap="viridis", vmin=eps_vmin, vmax=eps_vmax, aspect="auto")
        
        _draw_dashed_interior(ax, slice_info['extent'], NPML, PBC, xvals, yvals, zvals, slice_info['plane'], color="lightgrey")
        ax.set_xlabel(slice_info['xlabel']); ax.set_ylabel(slice_info['ylabel'])
        ax.tick_params(labelsize=8)
        # Check if physical extents are square for aspect='equal'
        physical_width = slice_info['extent'][1] - slice_info['extent'][0]
        physical_height = slice_info['extent'][3] - slice_info['extent'][2]
        if abs(physical_width - physical_height) < 1e-9 * (physical_width + physical_height):
            ax.set_aspect('equal', adjustable='box')

    if im_xi_ref and im_eps_ref:
        # Use subgridspec for placing two colorbars in the allocated column
        gs_cbar_col = gs_outer[0, num_plots].subgridspec(2, 1, hspace=0.4) # Increased hspace
        cax_xi_final = fig.add_subplot(gs_cbar_col[0])
        cax_eps_final = fig.add_subplot(gs_cbar_col[1])
        
        cb_xi  = fig.colorbar(im_xi_ref,  cax=cax_xi_final,  orientation="vertical")
        cb_eps = fig.colorbar(im_eps_ref, cax=cax_eps_final, orientation="vertical")
        cb_xi.set_label("Ξ (PML Taper)", fontsize=9); cb_xi.ax.tick_params(labelsize=8)
        cb_eps.set_label("Re(ε) Object", fontsize=9); cb_eps.ax.tick_params(labelsize=8)

    fig.suptitle(f"{title_prefix} - Combined PML Taper (Ξ) and Object Permittivity (ε)", fontsize=10)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True) # Ensure dir exists
        fig.savefig(os.path.join(output_dir, f"{title_prefix.replace(' ', '_')}_combined_pml_eps.png"), dpi=150)
    plt.close(fig)

def plot_pml_epsilon_details_one_row(eps_3d, NPML, dx, Nx, Ny, Nz, PBC,
                                     xvals, yvals, zvals, output_dir=None, title_prefix=""):
    """
    Plots the real and imaginary parts of epsilon within the PML regions.
    Non-PML regions are masked (made transparent).
    Each part (real, imag) gets its own figure and colorbar.
    """
    Xi = PML.create_distance_arrays(Nx, Ny, Nz, NPML, PBC)
    mid_x, mid_y, mid_z = Nx // 2, Ny // 2, Nz // 2

    # Mask for PML regions (where Xi > 0)
    pml_mask = Xi > 1e-6 # Use a small threshold to avoid floating point issues at the boundary

    data_components_to_plot = [
        {"data_fn": np.real, "label": "Re(ε) in PML", "cmap": "viridis", "filename_suffix": "pml_epsilon_real"},
        {"data_fn": np.imag, "label": "Im(ε) in PML", "cmap": "magma",   "filename_suffix": "pml_epsilon_imag"}
    ]

    for comp_info in data_components_to_plot:
        component_data = comp_info["data_fn"](eps_3d)
        
        # Apply PML mask: set non-PML regions to NaN to make them transparent with imshow
        # or use np.ma.masked_where
        masked_component_data = np.ma.masked_where(~pml_mask, component_data)

        slices_data = []
        if Nx > 1 and Ny > 1:
            slices_data.append({
                'data': masked_component_data[:, :, mid_z].T,
                'extent': _get_extent(xvals, yvals), 'plane': 'xy',
                'xlabel': 'x [m]', 'ylabel': 'y [m]'
            })
        if Nx > 1 and Nz > 1:
            slices_data.append({
                'data': masked_component_data[:, mid_y, :].T,
                'extent': _get_extent(xvals, zvals), 'plane': 'xz',
                'xlabel': 'x [m]', 'ylabel': 'z [m]'
            })
        if Ny > 1 and Nz > 1:
            slices_data.append({
                'data': masked_component_data[mid_x, :, :].T,
                'extent': _get_extent(yvals, zvals), 'plane': 'yz',
                'xlabel': 'y [m]', 'ylabel': 'z [m]'
            })

        if not slices_data:
            print(f"Skipping {comp_info['label']} plot for {title_prefix} - no suitable 2D planes.")
            continue

        fig, axes = plt.subplots(1, len(slices_data), figsize=(5 * len(slices_data) + 1.0, 4.5), constrained_layout=True)
        if len(slices_data) == 1: axes = [axes]

        im = None
        
        # Determine common vmin/vmax for the current component across all its slices in PML regions
        valid_data_for_scaling = component_data[pml_mask] # Get data only from PML regions
        if valid_data_for_scaling.size > 0:
            vmin = np.percentile(valid_data_for_scaling, 2) if np.percentile(valid_data_for_scaling, 2) < np.percentile(valid_data_for_scaling, 98) else np.min(valid_data_for_scaling)
            vmax = np.percentile(valid_data_for_scaling, 98) if np.percentile(valid_data_for_scaling, 98) > np.percentile(valid_data_for_scaling, 2) else np.max(valid_data_for_scaling)
            if vmin == vmax: # Handle case of uniform data
                 vmin -= 0.1 * abs(vmin) if vmin != 0 else 0.1
                 vmax += 0.1 * abs(vmax) if vmax != 0 else 0.1
                 if vmin == vmax : # still same (e.g. all zeros)
                    vmin = -0.1
                    vmax = 0.1
        else: # No data in PML or all masked
            vmin, vmax = 0, 1

        # Get a copy of the colormap to modify
        current_cmap = plt.cm.get_cmap(comp_info['cmap']).copy()
        current_cmap.set_bad(color='lightgray', alpha=0.75) # Color for masked regions (non-PML)

        for i, slice_info_dict in enumerate(slices_data):
            ax = axes[i]
            # Masked array already handles transparency for masked regions if cmap supports it well,
            # or by setting bad values.
            # The `imshow` with a masked array will plot the unmasked parts.
            im = ax.imshow(slice_info_dict['data'], origin="lower", extent=slice_info_dict['extent'],
                           cmap=current_cmap, vmin=vmin, vmax=vmax, aspect="auto",
                           interpolation='nearest') # 'nearest' can be good for seeing pixel data

            _draw_dashed_interior(ax, slice_info_dict['extent'], NPML, PBC, xvals, yvals, zvals, slice_info_dict['plane'], color="dimgrey", linestyle=":", linewidth=0.8) # Darker lines for better visibility on lightgray
            ax.set_xlabel(slice_info_dict['xlabel'])
            ax.set_ylabel(slice_info_dict['ylabel'])
            ax.tick_params(labelsize=8)
            physical_width = slice_info_dict['extent'][1] - slice_info_dict['extent'][0]
            physical_height = slice_info_dict['extent'][3] - slice_info_dict['extent'][2]
            if abs(physical_width - physical_height) < 1e-9 * (physical_width + physical_height):
                ax.set_aspect('equal', adjustable='box')

        if im:
            cbar = fig.colorbar(im, ax=axes, orientation="vertical", aspect=20 * len(slices_data), shrink=0.75, pad=0.05)
            cbar.set_label(comp_info['label'], fontsize=9)
            cbar.ax.tick_params(labelsize=8)

        fig.suptitle(f"{title_prefix} - {comp_info['label']}", fontsize=10)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            fig.savefig(os.path.join(output_dir, f"{title_prefix.replace(' ', '_')}_{comp_info['filename_suffix']}.png"), dpi=150)
        plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
#                                   MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    demo_cases = [ # Kept demo cases as is, they define overrides for the demo
        {
            "title": "Circle-Cyl_(tapered_finite_z)", "shape_type": "analytic",
            "shape_params": {"shape_fn": ellipse, "shape_params": {"base_radius":1.0, "a":1.0,"b":1.0,"num_points":300}},
            "radius": 0.6e-6, "PBC": (0,0,0), "NPML": (20,20,20,20,20,20)
        },
        {
            "title": "Circle-Cyl_(non-tapered_infinite_z)", "shape_type": "analytic",
            "shape_params": {"shape_fn": ellipse, "shape_params": {"base_radius":1.0, "a":1.0,"b":1.0,"num_points":300}},
            "radius": 0.6e-6, "PBC": (0,0,1), "NPML": (20,20,20,20,0,0) # Z PML off for infinite_z
        },
        {   "title": "Sphere_(finite)", "shape_type": "sphere", "shape_params": {},
            "radius": 0.5e-6, "PBC": (0,0,0), "NPML": (20,20,20,20,20,20)
        },
        {   "title": "NanoHoleArray_25plus_Holes", "shape_type": "nanoholearray",
            "shape_params": {"hole_radius":0.08e-6, "period":0.25e-6, "depth_fraction":0.15},
            "radius": None, "PBC": (0,0,0), "NPML": (20,20,20,20,20,20) # Radius not used by NanoHole
        },
        {   "title": "MaskShape_Example", "shape_type": "mask",
            # IMPORTANT: Update this path to an actual mask PNG file accessible by the script
            "shape_params": {"mask_path": SIM.shape.shape_params.get("mask_path", "example_mask.png"), "flip":True},
            "radius": 0.5e-6, "PBC": (0,0,0), "NPML": (20,20,20,20,20,20)
        }
    ]

    base_output = os.path.join(SIM.simulation.paths.save_dir, "pml_device_demo_outputs")
    os.makedirs(base_output, exist_ok=True)

    # Default parameters from SIM for the demo, can be overridden by demo_cases
    default_Nx = SIM.derived.Nx
    default_Ny = SIM.derived.Ny
    default_Nz = SIM.derived.Nz
    
    # For demo, we might use a fixed grid size or one derived from SIM
    # The original demo used Nx=Ny=Nz=200. Let's allow SIM to define this or fallback.
    demo_grid_N = SIM.simulation.get("demo_grid_N", 200)
    Nx_demo, Ny_demo, Nz_demo = demo_grid_N, demo_grid_N, demo_grid_N
    
    sub_n_demo = int(SIM.simulation.get("subpixel_resolution", 4))
    n_bg_sim = SIM.simulation.n_bg
    n_obj_real_sim = SIM.simulation.n_real
    n_obj_imag_sim = SIM.simulation.n_imag
    amax_sim = SIM.simulation.amax
    p_taper_sim = SIM.simulation.p  # For epsilon taper
    p_sigma_sim = SIM.simulation.get("pml_sigma_exponent", SIM.simulation.p)  # For S-factor sigma grading
    eta0_sim = SIM.physical_constants.eta0
    # Use first wavelength from SIM for the demo, or a specific demo wavelength
    wavelength_sim = (SIM.incident.wavelengths_nm[0] * 1e-9 
                      if SIM.incident.wavelengths_nm 
                      else 400e-9) # Default to 400nm if not in SIM

    for case_idx, case in enumerate(demo_cases):
        title = case["title"]
        shape_type = case["shape_type"].lower()
        shp_params = case.get("shape_params", {})
        radius_phys = case.get("radius", SIM.simulation.radius)  # Fallback to SIM radius
        
        # Demo case can override PBC and NPML from SIM defaults
        PBC_case = case.get("PBC", SIM.derived.PBC)
        NPML_case = case.get("NPML", SIM.derived.NPML)

        print(f"\n--- Demo Case {case_idx+1}/{len(demo_cases)}: {title} ---   PBC={PBC_case}, NPML={NPML_case}")

        # Grid resolution for demo: either fixed (Nx_demo) or from SIM derived
        # For the demo, dx is often set based on object size and Nx_demo
        current_Nx, current_Ny, current_Nz = Nx_demo, Ny_demo, Nz_demo
        
        if shape_type in ["sphere", "cylinder", "analytic", "mask"]:
            if radius_phys is None: radius_phys = 0.5e-6 # Default if not provided
            # Domain side length is e.g. 5x radius for demo, adjust as needed
            side_length_demo = SIM.simulation.get("demo_domain_factor", 5.0) * radius_phys 
            dx_case = side_length_demo / current_Nx
            dy_case = side_length_demo / current_Ny
            dz_case = side_length_demo / current_Nz
            print(f"  Shape radius = {radius_phys:.2e}m. Domain side = {side_length_demo:.2e}m => dx={dx_case:.2e}m")
        elif shape_type == "nanoholearray":
            period_case = shp_params.get("period", 0.25e-6)
            # Domain to fit e.g. 6.5 periods for demo
            periods_across_demo = SIM.simulation.get("demo_nanohole_periods_across", 6.5)
            side_length_demo = periods_across_demo * period_case
            dx_case = side_length_demo / current_Nx
            dy_case = side_length_demo / current_Ny
            dz_case = side_length_demo / current_Nz
            print(f"  Nanohole period = {period_case:.2e}m. Domain side = {side_length_demo:.2e}m => dx={dx_case:.2e}m")
        else: # Fallback if shape needs specific sizing not handled
            dx_case, dy_case, dz_case = SIM.derived.DX, SIM.derived.DY, SIM.derived.DZ
            print(f"  Using default dx from SIM: {dx_case:.2e}m")


        shape_obj_case = None
        if shape_type == "cylinder":
            shape_obj_case = CylinderShape(radius=radius_phys, sub_n=sub_n_demo)
        elif shape_type == "sphere":
            shape_obj_case = SphereShape(radius=radius_phys, sub_n=sub_n_demo)
        elif shape_type == "analytic":
            shape_fn_case = shp_params.get("shape_fn", SIM.shape.shape_fn)
            fn_params_case = shp_params.get("shape_params", SIM.shape.shape_params)
            shape_obj_case = AnalyticShape(shape_fn=shape_fn_case, shape_params=fn_params_case,
                                         radius_phys=radius_phys, sub_n=sub_n_demo)
        elif shape_type == "mask":
            mask_path_case = shp_params["mask_path"]
            # Ensure mask_path_case exists, provide a clear error or skip if not
            if not os.path.exists(mask_path_case):
                print(f"  *** Mask file not found: {mask_path_case}. Skipping this demo case. ***")
                # Create a dummy file to prevent crash, or handle this more gracefully
                # with open(mask_path_case, 'w') as f: f.write("") # Temp dummy
                # For now, just skip
                continue
            shape_obj_case = MaskShape(mask_path=mask_path_case, radius_phys=radius_phys,
                                     sub_n=sub_n_demo, flip=shp_params.get("flip",False))
        elif shape_type == "nanoholearray":
            shape_obj_case = NanoHoleArrayShape(hole_radius=shp_params["hole_radius"], period=shp_params["period"],
                                              depth_fraction=shp_params.get("depth_fraction",1.0), sub_n=sub_n_demo)
        else:
            raise ValueError(f"Unknown shape_type '{shape_type}' in demo case.")

        device_case = Device(
            Nx=current_Nx, Ny=current_Ny, Nz=current_Nz,
            dx=dx_case, dy=dy_case, dz=dz_case,
            NPML=NPML_case, PBC=PBC_case,
            n_bg=n_bg_sim, n_obj_real=n_obj_real_sim, n_obj_imag=n_obj_imag_sim,
            shape_obj=shape_obj_case, wavelength=wavelength_sim, sub_n=sub_n_demo,
            amax=amax_sim, p_taper=p_taper_sim,
            cmax=None, p_sigma=p_sigma_sim, # Let Device calculate sigma_max if cmax is None
            eta0=eta0_sim,
            visualize=True, title_prefix=title, save_dir=base_output
        )
        print(f"  → Device for '{title}' initialized. Plots saved in '{base_output}'.")

    print(f"\nAll demo cases completed. Check '{base_output}/' for output files.\n")

if __name__ == "__main__":
    main()
