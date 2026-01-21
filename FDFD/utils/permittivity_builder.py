"""
Permittivity Field Builder for FDFD
Creates subpixel-averaged permittivity distributions from wavelet-encoded fiber geometries.

Supports:
- Core fiber material
- Thin film coatings (multiple layers)
- Voids/air gaps
- Material gradients
- Subpixel averaging to reduce staircasing
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from tqdm import tqdm


@dataclass
class MaterialLayer:
    """Defines a material layer for fiber coatings."""
    thickness_um: float  # Layer thickness in micrometers
    n_real: float        # Real part of refractive index
    n_imag: float = 0.0  # Imaginary part (absorption)
    
    @property
    def permittivity(self) -> complex:
        """Complex permittivity ε = n²"""
        n = self.n_real + 1j * self.n_imag
        return n ** 2


class PermittivityFieldBuilder:
    """Builds 2D permittivity fields from fiber distributions with subpixel averaging."""
    
    def __init__(self, grid_x: np.ndarray, grid_y: np.ndarray,
                 eps_bg: complex, subpixel_samples: int = 4):
        """Initialize field builder.
        
        Args:
            grid_x, grid_y: 2D coordinate grids in meters
            eps_bg: Background permittivity
            subpixel_samples: Samples per grid cell dimension (4 = 4x4 = 16 samples/cell)
        """
        self.grid_x = grid_x
        self.grid_y = grid_y
        self.eps_bg = eps_bg
        self.subpixel_samples = subpixel_samples
        
        self.ny, self.nx = grid_x.shape
        self.dx = grid_x[0, 1] - grid_x[0, 0]
        self.dy = grid_y[1, 0] - grid_y[0, 0]
        
        # Subpixel offsets within each cell
        self.sub_offsets = np.linspace(
            -0.5, 0.5, subpixel_samples + 1
        )[:-1] + 0.5 / subpixel_samples
        
        # Initialize field
        self.eps_field = np.full((self.ny, self.nx), eps_bg, dtype=np.complex128)
    
    def add_fiber_core(self, boundary_pts: np.ndarray,
                       x_center: float, y_center: float,
                       radius: float, rotation: float, scale: float,
                       eps_fiber: complex):
        """Add a fiber core to the permittivity field.
        
        Args:
            boundary_pts: Fiber boundary points in normalized coordinates
            x_center, y_center: Fiber center position in meters
            radius: Fiber radius in meters
            rotation: Fiber rotation in radians
            scale: Fiber scale factor
            eps_fiber: Fiber core permittivity
        """
        # Find grid cells that might contain this fiber
        i_min = max(0, int((y_center - radius - self.grid_y[0, 0]) / self.dy) - 1)
        i_max = min(self.ny, int((y_center + radius - self.grid_y[0, 0]) / self.dy) + 2)
        j_min = max(0, int((x_center - radius - self.grid_x[0, 0]) / self.dx) - 1)
        j_max = min(self.nx, int((x_center + radius - self.grid_x[0, 0]) / self.dx) + 2)
        
        # Process relevant grid cells with subpixel averaging
        for i in range(i_min, i_max):
            for j in range(j_min, j_max):
                inside_count = 0
                
                for si in self.sub_offsets:
                    for sj in self.sub_offsets:
                        # Sample point position
                        x_sample = self.grid_x[i, j] + sj * self.dx
                        y_sample = self.grid_y[i, j] + si * self.dy
                        
                        # Check if inside fiber
                        if self._point_in_fiber(
                            x_sample, y_sample, boundary_pts,
                            x_center, y_center, radius, rotation, scale
                        ):
                            inside_count += 1
                
                # Average permittivity
                fill_fraction = inside_count / (self.subpixel_samples ** 2)
                if fill_fraction > 0:
                    self.eps_field[i, j] = self.eps_bg + fill_fraction * (eps_fiber - self.eps_bg)
    
    def add_fiber_with_coating(self, boundary_pts: np.ndarray,
                               x_center: float, y_center: float,
                               radius: float, rotation: float, scale: float,
                               core_eps: complex,
                               coating_layers: List[MaterialLayer]):
        """Add a fiber with coating layers to the permittivity field.
        
        The coating layers are applied from innermost to outermost.
        Each layer extends outward from the previous layer.
        
        Args:
            boundary_pts: Fiber core boundary points
            x_center, y_center: Fiber center in meters
            radius: Core fiber radius in meters
            rotation, scale: Fiber transformation parameters
            core_eps: Core permittivity
            coating_layers: List of coating layers (innermost first)
        """
        # Calculate total radius including coatings
        total_radius = radius
        for layer in coating_layers:
            total_radius += layer.thickness_um * 1e-6
        
        # Find grid region
        i_min = max(0, int((y_center - total_radius - self.grid_y[0, 0]) / self.dy) - 1)
        i_max = min(self.ny, int((y_center + total_radius - self.grid_y[0, 0]) / self.dy) + 2)
        j_min = max(0, int((x_center - total_radius - self.grid_x[0, 0]) / self.dx) - 1)
        j_max = min(self.nx, int((x_center + total_radius - self.grid_x[0, 0]) / self.dx) + 2)
        
        # For each grid cell, determine which layer(s) it overlaps
        for i in range(i_min, i_max):
            for j in range(j_min, j_max):
                # Subpixel sampling
                eps_samples = []
                
                for si in self.sub_offsets:
                    for sj in self.sub_offsets:
                        x_sample = self.grid_x[i, j] + sj * self.dx
                        y_sample = self.grid_y[i, j] + si * self.dy
                        
                        # Determine which layer this sample point is in
                        eps_sample = self._get_layered_permittivity(
                            x_sample, y_sample, boundary_pts,
                            x_center, y_center, radius, rotation, scale,
                            core_eps, coating_layers
                        )
                        eps_samples.append(eps_sample)
                
                # Average permittivity over subpixel samples
                self.eps_field[i, j] = np.mean(eps_samples)
    
    def add_void(self, x_center: float, y_center: float, void_radius: float):
        """Add a circular void (air gap) to the field.
        
        Args:
            x_center, y_center: Void center in meters
            void_radius: Void radius in meters
        """
        # Find affected grid cells
        i_min = max(0, int((y_center - void_radius - self.grid_y[0, 0]) / self.dy) - 1)
        i_max = min(self.ny, int((y_center + void_radius - self.grid_y[0, 0]) / self.dy) + 2)
        j_min = max(0, int((x_center - void_radius - self.grid_x[0, 0]) / self.dx) - 1)
        j_max = min(self.nx, int((x_center + void_radius - self.grid_x[0, 0]) / self.dx) + 2)
        
        for i in range(i_min, i_max):
            for j in range(j_min, j_max):
                inside_count = 0
                
                for si in self.sub_offsets:
                    for sj in self.sub_offsets:
                        x_sample = self.grid_x[i, j] + sj * self.dx
                        y_sample = self.grid_y[i, j] + si * self.dy
                        
                        # Check if inside void (circular)
                        dist = np.sqrt((x_sample - x_center)**2 + (y_sample - y_center)**2)
                        if dist < void_radius:
                            inside_count += 1
                
                # Apply void (eps = 1.0 for air)
                fill_fraction = inside_count / (self.subpixel_samples ** 2)
                if fill_fraction > 0:
                    eps_void = 1.0 + 0j  # Air
                    self.eps_field[i, j] = (1 - fill_fraction) * self.eps_field[i, j] + fill_fraction * eps_void
    
    def _point_in_fiber(self, x: float, y: float, boundary_pts: np.ndarray,
                       x_center: float, y_center: float, radius: float,
                       rotation: float, scale: float) -> bool:
        """Check if point is inside fiber boundary."""
        # Transform to fiber-local coordinates
        x_local = (x - x_center) / (radius * scale)
        y_local = (y - y_center) / (radius * scale)
        
        # Rotate by -rotation
        cos_r = np.cos(-rotation)
        sin_r = np.sin(-rotation)
        x_rot = x_local * cos_r - y_local * sin_r
        y_rot = x_local * sin_r + y_local * cos_r
        
        # Ray casting algorithm
        return self._point_in_polygon(x_rot, y_rot, boundary_pts)
    
    def _get_layered_permittivity(self, x: float, y: float,
                                  boundary_pts: np.ndarray,
                                  x_center: float, y_center: float,
                                  core_radius: float, rotation: float, scale: float,
                                  core_eps: complex,
                                  coating_layers: List[MaterialLayer]) -> complex:
        """Determine permittivity at a point considering core and coating layers."""
        # Check if in core
        if self._point_in_fiber(x, y, boundary_pts, x_center, y_center,
                               core_radius, rotation, scale):
            return core_eps
        
        # Check coating layers (from innermost to outermost)
        current_radius = core_radius
        for layer in coating_layers:
            current_radius += layer.thickness_um * 1e-6
            
            # Check if point is within this layer's outer boundary
            # For simplicity, use circular approximation for coatings
            dist = np.sqrt((x - x_center)**2 + (y - y_center)**2)
            if dist < current_radius:
                return layer.permittivity
        
        # Outside all layers - background
        return self.eps_bg
    
    @staticmethod
    def _point_in_polygon(x: float, y: float, polygon: np.ndarray) -> bool:
        """Ray casting algorithm for point-in-polygon test."""
        n = len(polygon)
        inside = False
        
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        
        return inside
    
    def get_field(self) -> np.ndarray:
        """Return the computed permittivity field."""
        return self.eps_field
    
    def plot_field(self, ax=None, title="Permittivity Field"):
        """Plot the permittivity field for visualization."""
        import matplotlib.pyplot as plt
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 8))
        
        # Plot real part of permittivity
        im = ax.pcolormesh(
            self.grid_x * 1e6, self.grid_y * 1e6,
            np.real(self.eps_field),
            shading='auto', cmap='viridis'
        )
        ax.set_xlabel('x (μm)')
        ax.set_ylabel('y (μm)')
        ax.set_title(title)
        ax.set_aspect('equal')
        plt.colorbar(im, ax=ax, label='Re(ε)')
        
        return ax


def build_permittivity_field_from_distribution(
    distribution, codec, grid_x: np.ndarray, grid_y: np.ndarray,
    eps_fiber: complex, eps_bg: complex, subpixel_samples: int = 4,
    coating_layers: Optional[List[MaterialLayer]] = None,
    verbose: bool = True
) -> np.ndarray:
    """Convenience function to build permittivity field from a Distribution object.
    
    Args:
        distribution: BEM Distribution object with fibers
        codec: FastCodec for decoding wavelet shapes
        grid_x, grid_y: 2D coordinate grids in meters
        eps_fiber: Core fiber permittivity
        eps_bg: Background permittivity
        subpixel_samples: Subpixel averaging resolution
        coating_layers: Optional list of coating layers (applied to all fibers)
        verbose: Print progress
        
    Returns:
        2D permittivity field
    """
    builder = PermittivityFieldBuilder(grid_x, grid_y, eps_bg, subpixel_samples)
    
    if verbose:
        print(f"  Building permittivity field: {len(distribution.fibers)} fibers")
        print(f"  Grid: {grid_x.shape}, Subpixel: {subpixel_samples}x{subpixel_samples}")
    
    # Add each fiber
    fibers_iter = tqdm(distribution.fibers, desc="  Fibers") if verbose else distribution.fibers
    
    for fiber in fibers_iter:
        # Decode boundary
        boundary_pts = codec.decode_boundary(fiber)
        
        # Convert to meters
        x_center = fiber.x * 1e-6
        y_center = fiber.y * 1e-6
        radius = fiber.get_effective_radius(codec) * 1e-6
        
        if coating_layers:
            builder.add_fiber_with_coating(
                boundary_pts, x_center, y_center, radius,
                fiber.rotation, fiber.scale, eps_fiber, coating_layers
            )
        else:
            builder.add_fiber_core(
                boundary_pts, x_center, y_center, radius,
                fiber.rotation, fiber.scale, eps_fiber
            )
    
    return builder.get_field()
