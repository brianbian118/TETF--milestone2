
"""
Wavelet-Based Fiber Geometry Module
Provides unified geometry representation for BEM simulation and rendering.

Key Features:
- Wavelet-compressed fiber cross-section shapes
- Support for random packing, linear arrays, and custom layouts
- BEM-compatible boundary point generation
- Serialization/deserialization for distribution files
"""

import numpy as np
import json
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Union
import os
from pathlib import Path

# Get the directory containing this script (BCSDF_Pipeline folder)
_SCRIPT_DIR = Path(__file__).parent.resolve()

# Wavelet support (optional - falls back to interpolation if unavailable)
try:
    import pywt
    HAS_PYWT = True
except ImportError:
    HAS_PYWT = False
    print("Warning: PyWavelets not installed. Using interpolation-based shapes.")

# Visualization (optional)
try:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Circle
    from matplotlib.collections import PatchCollection
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def write_mitsuba_curves(self, codec: 'FastCodec', path: str, z_min: float, z_max: float):
    """Write a Mitsuba-compatible linearcurve file: each fiber as two control points (center, z_min/z_max, radius)"""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    with open(path, 'w') as f:
        for fiber in self.fibers:
            r = fiber.get_effective_radius(codec)
            # Each fiber: two control points, same radius
            f.write(f"{fiber.x} {fiber.y} {z_min} {r}\n")
            f.write(f"{fiber.x} {fiber.y} {z_max} {r}\n\n")

# ==============================================================================
#  DATA CLASSES
# ==============================================================================
@dataclass
class CompactFiber:
    """Ultra-compact fiber representation using wavelet coefficients
    
    Note: 'scale' is the fiber radius (COM to farthest contour point).
    Wavelets encode normalized radial profile, which is multiplied by scale
    to get actual physical dimensions.
    """
    x: float           # Center x-coordinate
    y: float           # Center y-coordinate  
    scale: float       # Fiber radius (μm) - distance from COM to farthest point
    rotation: float    # Rotation angle (radians)
    wavelets: np.ndarray  # Wavelet coefficients encoding normalized shape
    
    def to_dict(self) -> dict:
        return {
            'x': float(self.x),
            'y': float(self.y),
            'scale': float(self.scale),
            'rotation': float(self.rotation),
            'wavelets': self.wavelets.tolist()
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'CompactFiber':
        return cls(
            x=data['x'],
            y=data['y'],
            scale=data['scale'],
            rotation=data['rotation'],
            wavelets=np.array(data['wavelets'])
        )
    
    def get_center(self) -> Tuple[float, float]:
        return (self.x, self.y)
    
    def get_effective_radius(self, codec: 'FastCodec') -> float:
        """Returns the maximum radius of this fiber"""
        profile = codec.decode(self.wavelets, resolution=64)
        return self.scale * np.max(profile)


@dataclass
class Distribution:
    """Collection of fibers with metadata
    
    Key fields (all with explicit units):
    - domain_radius_um: Extent of the fiber packing area (coupling zone)
    - fiber_radius_um: Individual fiber radius (from metadata or first fiber's scale)
    - n_coeffs: Number of wavelet coefficients per fiber
    """
    shape: str
    domain_radius_um: float  # Extent of packing area / coupling zone
    fibers: List[CompactFiber] = field(default_factory=list)
    n_coeffs: int = 8
    metadata: dict = field(default_factory=dict)
    
    @property
    def fiber_radius_um(self) -> float:
        """Get individual fiber radius from metadata or first fiber's scale"""
        if 'fiber_radius_um' in self.metadata:
            return self.metadata['fiber_radius_um']
        elif 'physical_fiber_radius_um' in self.metadata:
            return self.metadata['physical_fiber_radius_um']
        elif self.fibers:
            return self.fibers[0].scale
        return 1.0
    
    def save(self, path: str):
        """Save distribution to JSON file with unit-suffixed keys and layout metadata"""
        # Auto-detect layout from fiber positions
        layout_type = 'unknown'
        layout_metadata = {}
        
        if len(self.fibers) > 1:
            positions = np.array([[f.x, f.y] for f in self.fibers])
            x_range = np.max(positions[:, 0]) - np.min(positions[:, 0])
            y_range = np.max(positions[:, 1]) - np.min(positions[:, 1])
            
            # Detect linear arrangements
            if y_range < 0.1 * x_range and x_range > 1.0:
                layout_type = 'linear_x'
                # Compute box bounds for linear array
                margin = 2.0 * self.fiber_radius_um
                layout_metadata = {
                    'layout': layout_type,
                    'is_linear': True,
                    'box_x_min': float(np.min(positions[:, 0]) - margin),
                    'box_x_max': float(np.max(positions[:, 0]) + margin),
                    'box_y_min': float(np.min(positions[:, 1]) - margin),
                    'box_y_max': float(np.max(positions[:, 1]) + margin)
                }
            elif x_range < 0.1 * y_range and y_range > 1.0:
                layout_type = 'linear_y'
                margin = 2.0 * self.fiber_radius_um
                layout_metadata = {
                    'layout': layout_type,
                    'is_linear': True,
                    'box_x_min': float(np.min(positions[:, 0]) - margin),
                    'box_x_max': float(np.max(positions[:, 0]) + margin),
                    'box_y_min': float(np.min(positions[:, 1]) - margin),
                    'box_y_max': float(np.max(positions[:, 1]) + margin)
                }
            else:
                # Circular, hex, or random packing
                layout_type = 'circular'
                layout_metadata = {
                    'layout': layout_type,
                    'is_linear': False
                }
        
        # Merge layout metadata with existing metadata (layout takes priority)
        merged_metadata = {**self.metadata, **layout_metadata}
        
        data = {
            'shape': self.shape,
            'fiber_radius_um': self.fiber_radius_um,
            'domain_radius_um': float(self.domain_radius_um),
            'coupling_zone_um': float(self.domain_radius_um),  # Alias for compatibility
            'n_coeffs': self.n_coeffs,
            'n_fibers': len(self.fibers),
            'metadata': merged_metadata,
            'fibers': [f.to_dict() for f in self.fibers]
        }
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'Distribution':
        """Load distribution from JSON file.
        
        Handles multiple key formats for backwards compatibility:
        - domain_radius_um (preferred)
        - coupling_zone_um (GUI export format)
        - radius (legacy BEM format)
        """
        with open(path, 'r') as f:
            data = json.load(f)
        
        fibers = [CompactFiber.from_dict(fd) for fd in data['fibers']]
        
        # Handle different key names - prefer unit-suffixed keys
        if 'domain_radius_um' in data:
            domain_radius = data['domain_radius_um']
        elif 'coupling_zone_um' in data:
            domain_radius = data['coupling_zone_um']
        elif 'radius' in data:
            domain_radius = data['radius']  # Legacy format
        elif 'fiber_radius_um' in data:
            domain_radius = data['fiber_radius_um'] * 3.0  # Estimate
        elif fibers:
            # Estimate from fiber positions
            max_extent = max(abs(f.x) + f.scale for f in fibers)
            max_extent = max(max_extent, max(abs(f.y) + f.scale for f in fibers))
            domain_radius = max_extent * 1.2
        else:
            domain_radius = 10.0
        
        return cls(
            shape=data['shape'],
            domain_radius_um=domain_radius,
            fibers=fibers,
            n_coeffs=data.get('n_coeffs', 8),
            metadata=data.get('metadata', {})
        )
    
    def write_mitsuba_curves(self, codec: 'FastCodec', path: str, z_min: float, z_max: float):
        """Write a Mitsuba-compatible linearcurve file.
        
        Each fiber is represented as two control points (start and end) with the same radius.
        Format per control point: x y z radius
        Empty line separates curves.
        
        Args:
            codec: FastCodec for decoding wavelet coefficients to get radius
            path: Output file path
            z_min: Z coordinate of fiber start
            z_max: Z coordinate of fiber end
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        with open(path, 'w') as f:
            for fiber in self.fibers:
                r = fiber.get_effective_radius(codec)
                # Each fiber: two control points (start and end), same radius
                f.write(f"{fiber.x} {fiber.y} {z_min} {r}\n")
                f.write(f"{fiber.x} {fiber.y} {z_max} {r}\n")
                f.write("\n")  # Empty line separates curves
    
    def bytes_total(self) -> int:
        """Estimate memory footprint"""
        return len(self.fibers) * (32 + self.n_coeffs * 8)
    
    def get_centers(self) -> np.ndarray:
        """Returns Nx2 array of fiber centers"""
        return np.array([[f.x, f.y] for f in self.fibers])
    
    def get_radii(self, codec: 'FastCodec') -> np.ndarray:
        """Returns array of effective radii"""
        return np.array([f.get_effective_radius(codec) for f in self.fibers])
    
    def get_scales(self) -> np.ndarray:
        """Returns array of scale factors"""
        return np.array([f.scale for f in self.fibers])
    
    @staticmethod
    def get_shape_dirname(shape: str, fiber_radius: float, n_fibers: int, layout_mode: str = 'random') -> str:
        """Generate standardized directory name for shape storage
        
        Format: {shape}_r{fiber_radius}_n{n_fibers}_{layout}
        Example: circular_r1p0_n20_random (r1p0 = 1.0 μm fiber radius)
        """
        radius_str = f"{fiber_radius:.1f}".replace('.', 'p')
        return f"{shape}_r{radius_str}_n{n_fibers}_{layout_mode}"
    
    def get_default_save_path(self, base_dir: str = None) -> str:
        """Get default save path using shape directory convention
        
        Note: Uses fiber_radius_um from metadata for directory naming,
        while self.radius stores the domain/packing area radius.
        """
        if base_dir is None:
            base_dir = str(_SCRIPT_DIR / 'data/shapes')
        layout_mode = self.metadata.get('layout_mode', 'unknown')
        # Get individual fiber radius from metadata (NOT domain radius)
        fiber_radius = self.metadata.get('fiber_radius_um', 1.0)
        shape_dir = self.get_shape_dirname(
            self.shape,
            fiber_radius,
            len(self.fibers),
            layout_mode
        )
        return os.path.join(base_dir, shape_dir, 'distribution.json')


# ==============================================================================
#  WAVELET CODEC
# ==============================================================================
class FastCodec:
    """Fast wavelet encode/decode for fiber cross-sections"""
    
    def __init__(self, n_coeffs: int = 8):
        self.n_coeffs = n_coeffs
        
        # Parametric shape functions: theta -> radial distance
        self.shapes = {
            'circular': lambda t, p: np.ones_like(t),
            'trilobal': lambda t, p: 1 + (p[0] if p else 0.3) * np.cos(3 * t),
            'dog_bone': lambda t, p: 1 - (p[0] if p else 0.3) * np.sin(t)**2 * np.cos(t)**2,
            'square': self._superellipse,
            'scalloped': lambda t, p: 1 + (p[0] if p else 0.1) * np.cos((p[1] if len(p) > 1 else 10) * t),
            'ellipse': lambda t, p: 1.0 / np.sqrt(
                (np.cos(t) / (p[0] if p else 1.5))**2 + 
                (np.sin(t) / (p[1] if len(p) > 1 else 1.0))**2
            ),
        }
    
    def _superellipse(self, t: np.ndarray, p: list) -> np.ndarray:
        """Superellipse (rounded square) shape"""
        n = p[0] if p else 8
        c = np.cos(t)
        s = np.sin(t)
        # Avoid division by zero
        eps = 1e-10
        return 1.0 / (np.abs(c)**(2/n) + np.abs(s)**(2/n) + eps)**(n/2)
    
    def encode(self, shape_name: str, params: list = None) -> np.ndarray:
        """Encode shape to wavelet coefficients"""
        if params is None:
            params = []
        
        # Sample the shape at high resolution
        t = np.linspace(0, 2*np.pi, 512)
        func = self.shapes.get(shape_name, self.shapes['circular'])
        
        try:
            radial = func(t, params)
        except (TypeError, IndexError):
            radial = func(t, [])
        
        if not HAS_PYWT:
            # Fallback: just downsample
            indices = np.linspace(0, len(radial)-1, self.n_coeffs).astype(int)
            return radial[indices]
        
        # Wavelet decomposition
        level = max(1, min(int(np.log2(512 / self.n_coeffs)), 6))
        coeffs = pywt.wavedec(radial, 'db4', mode='periodization', level=level)
        cA = coeffs[0]
        
        # Resize to exactly n_coeffs
        if len(cA) != self.n_coeffs:
            old_idx = np.linspace(0, 1, len(cA))
            new_idx = np.linspace(0, 1, self.n_coeffs)
            cA = np.interp(new_idx, old_idx, cA)
        
        return cA
    
    def decode(self, coeffs: np.ndarray, resolution: int = 128) -> np.ndarray:
        """Decode wavelet coefficients to radial profile"""
        if len(coeffs) == 0:
            return np.ones(resolution)
        
        if not HAS_PYWT:
            # Fallback: interpolation
            old_idx = np.linspace(0, 1, len(coeffs))
            new_idx = np.linspace(0, 1, resolution)
            return np.interp(new_idx, old_idx, coeffs)
        
        # Wavelet reconstruction
        current_len = len(coeffs)
        target_len = 512
        
        level = int(np.log2(target_len / max(current_len, 1)))
        
        # Build reconstruction coefficients
        rec_coeffs = [coeffs]
        for i in range(level):
            d_len = current_len * (2**i)
            rec_coeffs.append(np.zeros(d_len))
        
        try:
            reconstructed = pywt.waverec(rec_coeffs, 'db4', mode='periodization')
            
            if len(reconstructed) != resolution:
                idx = np.linspace(0, len(reconstructed)-1, resolution)
                reconstructed = np.interp(idx, np.arange(len(reconstructed)), reconstructed)
            
            return reconstructed
        except Exception:
            # Fallback
            old_idx = np.linspace(0, 1, len(coeffs))
            new_idx = np.linspace(0, 1, resolution)
            return np.interp(new_idx, old_idx, coeffs)


# ==============================================================================
#  BEM INTERFACE
# ==============================================================================
class BEMGeometry:
    """
    Provides BEM-compatible boundary points and normals from wavelet geometry.
    Bridges the gap between CompactFiber representation and BEM solver requirements.
    """
    
    def __init__(self, codec: FastCodec):
        self.codec = codec
    
    def get_boundary_points(self, fiber: CompactFiber, num_points: int = 200) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate boundary points, normals, and arc lengths for BEM.
        
        Returns:
            points: (N, 2) array of boundary coordinates
            normals: (N, 2) array of outward normal vectors
            ds: (N,) array of arc length elements
        """
        # Decode radial profile
        theta = np.linspace(0, 2*np.pi, num_points, endpoint=False)
        radial = self.codec.decode(fiber.wavelets, num_points)
        r = radial * fiber.scale
        
        # Generate boundary in local coordinates
        x_local = r * np.cos(theta)
        y_local = r * np.sin(theta)
        
        # Apply rotation
        cos_rot = np.cos(fiber.rotation)
        sin_rot = np.sin(fiber.rotation)
        x_rot = cos_rot * x_local - sin_rot * y_local
        y_rot = sin_rot * x_local + cos_rot * y_local
        
        # Translate to fiber position
        x = x_rot + fiber.x
        y = y_rot + fiber.y
        points = np.column_stack([x, y])
        
        # Compute normals using finite differences
        dx = np.roll(x, -1) - np.roll(x, 1)
        dy = np.roll(y, -1) - np.roll(y, 1)
        mag = np.sqrt(dx**2 + dy**2)
        
        # Normal is perpendicular to tangent (outward)
        nx = dy / mag
        ny = -dx / mag
        normals = np.column_stack([nx, ny])
        
        # Arc length elements
        ds = mag / 2.0
        
        return points, normals, ds
    
    def get_multi_fiber_boundary(self, fibers: List[CompactFiber], num_points_per_fiber: int = 200) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        """
        Generate combined boundary for multiple fibers.
        
        Returns:
            points: (N*M, 2) combined boundary points
            normals: (N*M, 2) combined normals
            ds: (N*M,) combined arc lengths
            geoms: List of geometry info dicts for each fiber
        """
        all_pts = []
        all_norms = []
        all_ds = []
        geoms = []
        
        for fiber in fibers:
            pts, norms, ds = self.get_boundary_points(fiber, num_points_per_fiber)
            
            geoms.append({
                'center': (fiber.x, fiber.y),
                'points': pts,
                'radius': fiber.scale * np.max(self.codec.decode(fiber.wavelets, 64)),
                'normals': norms,
                'num_points': num_points_per_fiber,
                'ds': ds
            })
            
            all_pts.append(pts)
            all_norms.append(norms)
            all_ds.append(ds)
        
        return (
            np.vstack(all_pts),
            np.vstack(all_norms),
            np.concatenate(all_ds),
            geoms
        )


# ==============================================================================
#  LAYOUT GENERATORS
# ==============================================================================
class LayoutGenerator:
    """Generate fiber layouts in various configurations"""
    
    def __init__(self, codec: FastCodec, shape_name: str, shape_params: list = None):
        self.codec = codec
        self.shape_name = shape_name
        self.shape_params = shape_params or []
        self.wavelets = codec.encode(shape_name, shape_params)
        self.profile = codec.decode(self.wavelets, 64)
        self.max_r = np.max(self.profile)
    
    def linear_array(self, n_fibers: int, spacing: float, scale: float,
                     axis: str = 'x', rotation: float = 0.0) -> List[CompactFiber]:
        """Generate a linear array of fibers"""
        fibers = []
        offset = (n_fibers - 1) * spacing / 2.0
        
        for i in range(n_fibers):
            if axis == 'x':
                x = i * spacing - offset
                y = 0.0
            else:
                x = 0.0
                y = i * spacing - offset
            
            fibers.append(CompactFiber(
                x=x, y=y, scale=scale,
                rotation=rotation, wavelets=self.wavelets.copy()
            ))
        
        return fibers
    
    def grid_array(self, nx: int, ny: int, spacing_x: float, spacing_y: float,
                   scale: float, rotation: float = 0.0) -> List[CompactFiber]:
        """Generate a 2D grid of fibers"""
        fibers = []
        offset_x = (nx - 1) * spacing_x / 2.0
        offset_y = (ny - 1) * spacing_y / 2.0
        
        for i in range(nx):
            for j in range(ny):
                x = i * spacing_x - offset_x
                y = j * spacing_y - offset_y
                
                fibers.append(CompactFiber(
                    x=x, y=y, scale=scale,
                    rotation=rotation, wavelets=self.wavelets.copy()
                ))
        
        return fibers
    
    def from_centers(self, centers: List[Tuple[float, float]], scale: float,
                     rotations: List[float] = None) -> List[CompactFiber]:
        """Generate fibers from explicit center coordinates"""
        fibers = []
        
        for i, (x, y) in enumerate(centers):
            rot = rotations[i] if rotations else 0.0
            fibers.append(CompactFiber(
                x=x, y=y, scale=scale,
                rotation=rot, wavelets=self.wavelets.copy()
            ))
        
        return fibers


class RandomPacker:
    """Random packing with collision detection and spacing control"""
    
    def __init__(self, shape_name: str, domain_radius: float, 
                 min_gap: float = None, max_gap: float = None,
                 use_constant_spacing: bool = False, target_spacing: float = None,
                 n_coeffs: int = 8):
        self.shape_name = shape_name
        self.domain_radius = domain_radius
        self.use_constant_spacing = use_constant_spacing
        
        # Determine spacing parameters
        if use_constant_spacing and target_spacing is not None:
            self.min_gap = target_spacing
            self.max_gap = target_spacing
        else:
            self.min_gap = min_gap if min_gap is not None else 0.5
            self.max_gap = max_gap  # Can be None for unlimited
        
        self.codec = FastCodec(n_coeffs)
        self.wavelets = self.codec.encode(shape_name)
        self.profile = self.codec.decode(self.wavelets, 64)
        self.max_r = np.max(self.profile)
    
    def pack(self, fiber_scale: float = None,
             coordinates: List[Tuple[float, float]] = None,
             rotations: List[float] = None,
             scales: List[float] = None,
             max_fibers: int = 500,
             max_attempts: int = 5000,
             seed: int = None) -> List[CompactFiber]:
        """
        Pack fibers with random or specified positions.
        
        Args:
            fiber_scale: Default scale if scales not provided
            coordinates: List of (x,y) tuples, or None for random
            rotations: List of rotation angles, or None for random
            scales: List of scales, or None for constant
            max_fibers: Maximum fibers to place (for random packing)
            max_attempts: Maximum placement attempts
            seed: Random seed for reproducibility
        
        Returns:
            List of CompactFiber instances
        """
        if seed is not None:
            np.random.seed(seed)
        
        fibers = []
        
        # Determine targets
        if coordinates is not None:
            n_target = len(coordinates)
            use_random_pos = False
        else:
            n_target = max_fibers
            use_random_pos = True
        
        # Determine scales
        if scales is not None:
            scale_list = scales
        elif fiber_scale is not None:
            scale_list = [fiber_scale] * n_target
        else:
            raise ValueError("Must provide either fiber_scale or scales")
        
        # Determine rotations
        if rotations is not None:
            rotation_list = rotations
        else:
            rotation_list = [np.random.uniform(0, 2*np.pi) for _ in range(n_target)]
        
        attempts = 0
        placed = 0
        
        for i in range(n_target):
            if attempts >= max_attempts:
                break
            
            scale = scale_list[min(i, len(scale_list)-1)]
            rotation = rotation_list[min(i, len(rotation_list)-1)]
            eff_r = scale * self.max_r
            
            max_tries = 100 if use_random_pos else 1
            
            for attempt in range(max_tries):
                attempts += 1
                
                if use_random_pos:
                    if len(fibers) == 0:
                        x, y = 0, 0
                    else:
                        if np.random.random() < 0.7:
                            # Near existing fiber
                            ref = fibers[np.random.randint(0, len(fibers))]
                            angle = np.random.uniform(0, 2*np.pi)
                            dist = np.random.uniform(2*eff_r + self.min_gap, 4*eff_r + self.min_gap)
                            x = ref.x + dist * np.cos(angle)
                            y = ref.y + dist * np.sin(angle)
                        else:
                            # Random in domain
                            r = np.sqrt(np.random.uniform(0, 1)) * (self.domain_radius - eff_r)
                            theta = np.random.uniform(0, 2*np.pi)
                            x = r * np.cos(theta)
                            y = r * np.sin(theta)
                else:
                    x, y = coordinates[i]
                
                # Check domain bounds
                if np.sqrt(x**2 + y**2) + eff_r > self.domain_radius:
                    if not use_random_pos:
                        break
                    continue
                
                # Check collisions with spacing constraints
                collision = False
                for other in fibers:
                    other_r = other.scale * self.max_r
                    dist = np.sqrt((x - other.x)**2 + (y - other.y)**2)
                    
                    # Minimum spacing check
                    if dist < eff_r + other_r + self.min_gap:
                        collision = True
                        break
                    
                    # Maximum spacing check (if specified)
                    if self.max_gap is not None and not use_random_pos:
                        # For specified positions, enforce max spacing to nearest neighbor
                        if dist > eff_r + other_r + self.max_gap:
                            collision = True
                            break
                
                if not collision:
                    fibers.append(CompactFiber(
                        x=x, y=y, scale=scale,
                        rotation=rotation, wavelets=self.wavelets.copy()
                    ))
                    placed += 1
                    break
            
            if placed >= max_fibers:
                break
        
        return fibers


# ==============================================================================
#  RENDERING UTILITIES
# ==============================================================================
class FastRenderer:
    """Fast rendering from wavelet representations"""
    
    def __init__(self, codec: FastCodec):
        self.codec = codec
    
    def render_fiber(self, fiber: CompactFiber, resolution: int = 96) -> np.ndarray:
        """Render single fiber to polygon coordinates"""
        theta = np.linspace(0, 2*np.pi, resolution)
        radial = self.codec.decode(fiber.wavelets, resolution)
        r = radial * fiber.scale
        
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        
        cos_r = np.cos(fiber.rotation)
        sin_r = np.sin(fiber.rotation)
        x_rot = cos_r * x - sin_r * y
        y_rot = sin_r * x + cos_r * y
        
        return np.column_stack([x_rot + fiber.x, y_rot + fiber.y])
    
    def render_all(self, fibers: List[CompactFiber], resolution: int = 96) -> List[np.ndarray]:
        """Batch render all fibers"""
        return [self.render_fiber(f, resolution) for f in fibers]
    
    def plot(self, dist: Distribution, save_path: str = None, show: bool = True):
        """Plot distribution with statistics"""
        if not HAS_MATPLOTLIB:
            print("Matplotlib not available for plotting")
            return None
        
        fig = plt.figure(figsize=(14, 10))
        gs = fig.add_gridspec(2, 2, height_ratios=[2, 1])
        ax_main = fig.add_subplot(gs[0, :])
        ax_wave = fig.add_subplot(gs[1, 0])
        ax_stats = fig.add_subplot(gs[1, 1])
        
        # Render fibers
        start = time.time()
        all_coords = self.render_all(dist.fibers)
        render_time = time.time() - start
        
        # Plot fibers
        patches = [Polygon(c, closed=True) for c in all_coords]
        collection = PatchCollection(patches, alpha=0.6, edgecolors='black',
                                    linewidths=1.5, facecolors='steelblue')
        ax_main.add_collection(collection)
        
        # Domain circle
        circle = Circle((0, 0), dist.domain_radius_um, fill=False, edgecolor='red',
                        linewidth=2, linestyle='--', alpha=0.7, label='Domain')
        ax_main.add_patch(circle)
        
        lim = dist.domain_radius_um * 1.1
        ax_main.set_xlim(-lim, lim)
        ax_main.set_ylim(-lim, lim)
        ax_main.set_aspect('equal')
        ax_main.grid(True, alpha=0.3)
        ax_main.set_xlabel('x (μm)', fontsize=12)
        ax_main.set_ylabel('y (μm)', fontsize=12)
        ax_main.legend()
        
        kb = dist.bytes_total() / 1024
        fiber_r = dist.metadata.get('fiber_radius_um', 1.0)
        title = f'Wavelet Distribution: {dist.shape.upper()}\n'
        title += f'{len(dist.fibers)} fibers (r={fiber_r:.1f}μm), Domain R={dist.domain_radius_um:.0f}μm, {kb:.2f}KB'
        ax_main.set_title(title, fontsize=13, fontweight='bold')
        
        # Wavelet heatmap
        if dist.fibers:
            all_w = np.array([f.wavelets for f in dist.fibers])
            im = ax_wave.imshow(all_w, aspect='auto', cmap='RdBu_r',
                               vmin=-np.abs(all_w).max(), vmax=np.abs(all_w).max())
            ax_wave.set_xlabel('Wavelet Coefficient', fontsize=11)
            ax_wave.set_ylabel('Fiber', fontsize=11)
            ax_wave.set_title(f'Wavelets ({dist.n_coeffs} coeffs)', fontsize=12)
            plt.colorbar(im, ax=ax_wave)
        
        # Statistics
        scales = [f.scale for f in dist.fibers]
        if dist.fibers:
            profile = self.codec.decode(dist.fibers[0].wavelets, 64)
            max_r_profile = np.max(profile)
            radii = [s * max_r_profile for s in scales]
            radius_mean = np.mean(radii)
            radius_std = np.std(radii)
        else:
            radius_mean = radius_std = 0.0
        
        ax_stats.axis('off')
        stats_text = f"Statistics:\n\n"
        stats_text += f"Fibers: {len(dist.fibers)}\n"
        stats_text += f"Radius: {radius_mean:.2f} ± {radius_std:.2f} μm\n"
        stats_text += f"Memory: {kb:.2f} KB\n"
        stats_text += f"Per fiber: {32 + dist.n_coeffs*8} bytes\n"
        stats_text += f"Compression: {512/dist.n_coeffs:.0f}x\n"
        stats_text += f"Render time: {render_time:.3f}s\n"
        
        ax_stats.text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
                     verticalalignment='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        
        if show:
            plt.show()
        
        return fig


# ==============================================================================
#  CONVENIENCE FACTORY
# ==============================================================================
class GeometryFactory:
    """
    Factory class for creating fiber distributions from config.
    Bridges config.py settings with geometry generation.
    """
    
    @staticmethod
    def from_config(config_module=None) -> Tuple[FastCodec, Distribution]:
        """
        Create geometry from config module settings.
        
        Args:
            config_module: Module containing GeometryConfig and WaveletConfig
                          If None, imports from config.py
        
        Returns:
            (codec, distribution) tuple
        """
        if config_module is None:
            from config import GeometryConfig, WaveletConfig
        else:
            GeometryConfig = config_module.GeometryConfig
            WaveletConfig = config_module.WaveletConfig
        
        codec = FastCodec(n_coeffs=WaveletConfig.N_COEFFS)
        
        shape_name = WaveletConfig.SHAPE_NAME
        shape_params = WaveletConfig.SHAPE_PARAMS
        
        layout_gen = LayoutGenerator(codec, shape_name, shape_params)
        
        # Determine layout
        if GeometryConfig.LAYOUT_MODE == 'linear_x':
            fibers = layout_gen.linear_array(
                n_fibers=GeometryConfig.NUM_FIBERS_RENDER,
                spacing=GeometryConfig.SPACING_UM,
                scale=GeometryConfig.RADIUS_UM,
                axis='x',
                rotation=np.deg2rad(GeometryConfig.ROTATION_FIXED_DEG) if hasattr(GeometryConfig, 'ROTATION_FIXED_DEG') else 0.0
            )
            domain_radius = (GeometryConfig.NUM_FIBERS_RENDER * GeometryConfig.SPACING_UM) / 2 + GeometryConfig.RADIUS_UM
        
        elif GeometryConfig.LAYOUT_MODE == 'linear_y':
            fibers = layout_gen.linear_array(
                n_fibers=GeometryConfig.NUM_FIBERS_RENDER,
                spacing=GeometryConfig.SPACING_UM,
                scale=GeometryConfig.RADIUS_UM,
                axis='y'
            )
            domain_radius = (GeometryConfig.NUM_FIBERS_RENDER * GeometryConfig.SPACING_UM) / 2 + GeometryConfig.RADIUS_UM
        
        elif GeometryConfig.LAYOUT_MODE == 'hex':
            # Hexagonal ring arrangement
            gap = GeometryConfig.HEX_GAP_UM if hasattr(GeometryConfig, 'HEX_GAP_UM') else 0.1
            num_rings = GeometryConfig.HEX_NUM_RINGS if hasattr(GeometryConfig, 'HEX_NUM_RINGS') else 1
            rotation_var = GeometryConfig.HEX_ROTATION_VARIATION_DEG if hasattr(GeometryConfig, 'HEX_ROTATION_VARIATION_DEG') else 0.0
            seed = GeometryConfig.HEX_SEED if hasattr(GeometryConfig, 'HEX_SEED') else None
            optimize_rot = GeometryConfig.HEX_OPTIMIZE_ROTATION if hasattr(GeometryConfig, 'HEX_OPTIMIZE_ROTATION') else True
            
            codec_hex, dist_hex = GeometryFactory.create_hexagonal_rings(
                shape_name=shape_name,
                num_rings=num_rings,
                scale=GeometryConfig.RADIUS_UM,
                gap=gap,
                n_coeffs=WaveletConfig.N_COEFFS,
                rotation_variation_deg=rotation_var,
                seed=seed,
                optimize_rotation=optimize_rot
            )
            # Update metadata with config layout_mode
            dist_hex.metadata['layout_mode'] = 'hex'
            return codec_hex, dist_hex
        
        elif GeometryConfig.LAYOUT_MODE == 'random':
            packer = RandomPacker(
                shape_name=shape_name,
                domain_radius=GeometryConfig.PACKING_DOMAIN_RADIUS_UM,
                min_gap=GeometryConfig.MIN_SPACING_UM if hasattr(GeometryConfig, 'MIN_SPACING_UM') else GeometryConfig.MIN_GAP_UM if hasattr(GeometryConfig, 'MIN_GAP_UM') else 0.5,
                max_gap=GeometryConfig.MAX_SPACING_UM if hasattr(GeometryConfig, 'MAX_SPACING_UM') else None,
                use_constant_spacing=GeometryConfig.USE_CONSTANT_SPACING if hasattr(GeometryConfig, 'USE_CONSTANT_SPACING') else False,
                target_spacing=GeometryConfig.TARGET_SPACING_UM if hasattr(GeometryConfig, 'TARGET_SPACING_UM') else None,
                n_coeffs=WaveletConfig.N_COEFFS
            )
            
            # Handle rotation configuration
            if GeometryConfig.ROTATION_MODE == 'fixed':
                rotations = [np.deg2rad(GeometryConfig.ROTATION_FIXED_DEG)] * GeometryConfig.NUM_FIBERS_RENDER
            elif GeometryConfig.ROTATION_MODE == 'specified' and GeometryConfig.CUSTOM_ROTATIONS_DEG:
                rotations = [np.deg2rad(r) for r in GeometryConfig.CUSTOM_ROTATIONS_DEG]
            else:
                rotations = None  # Random rotations
            
            # Handle scale variation
            if GeometryConfig.SCALE_MODE == 'random' and GeometryConfig.SCALE_VARIATION > 0:
                scales = np.random.normal(GeometryConfig.RADIUS_UM, 
                                         GeometryConfig.SCALE_VARIATION, 
                                         GeometryConfig.NUM_FIBERS_RENDER)
                scales = np.clip(scales, GeometryConfig.RADIUS_UM * 0.5, GeometryConfig.RADIUS_UM * 1.5)
                scales = scales.tolist()
            else:
                scales = None  # Use fiber_scale
            
            fibers = packer.pack(
                fiber_scale=GeometryConfig.RADIUS_UM if scales is None else None,
                scales=scales,
                rotations=rotations,
                max_fibers=GeometryConfig.NUM_FIBERS_RENDER,
                max_attempts=GeometryConfig.MAX_PACKING_ATTEMPTS
            )
            domain_radius = GeometryConfig.PACKING_DOMAIN_RADIUS_UM
        
        else:
            # Default to single fiber at origin
            fibers = layout_gen.from_centers([(0.0, 0.0)], scale=GeometryConfig.RADIUS_UM)
            domain_radius = GeometryConfig.RADIUS_UM * 2
        
        dist = Distribution(
            shape=shape_name,
            domain_radius_um=domain_radius,
            fibers=fibers,
            n_coeffs=WaveletConfig.N_COEFFS,
            metadata={
                'layout_mode': GeometryConfig.LAYOUT_MODE,
                'fiber_radius_um': GeometryConfig.RADIUS_UM,
                'spacing_um': GeometryConfig.SPACING_UM,
                'rotation_mode': getattr(GeometryConfig, 'ROTATION_MODE', 'random'),
                'scale_mode': getattr(GeometryConfig, 'SCALE_MODE', 'fixed')
            }
        )
        
        return codec, dist
    
    @staticmethod
    def create_single_fiber(shape_name: str = 'circular', scale: float = 1.0,
                           n_coeffs: int = 8) -> Tuple[FastCodec, Distribution]:
        """Create a single fiber at origin"""
        codec = FastCodec(n_coeffs=n_coeffs)
        layout = LayoutGenerator(codec, shape_name)
        fibers = layout.from_centers([(0.0, 0.0)], scale=scale)
        
        dist = Distribution(
            shape=shape_name,
            domain_radius_um=scale * 2,
            fibers=fibers,
            n_coeffs=n_coeffs,
            metadata={'type': 'single_fiber'}
        )
        
        return codec, dist
    
    @staticmethod
    def create_linear_array(shape_name: str, n_fibers: int, spacing: float, scale: float,
                           n_coeffs: int = 8, axis: str = 'x') -> Tuple[FastCodec, Distribution]:
        """Create a linear fiber array"""
        codec = FastCodec(n_coeffs=n_coeffs)
        layout = LayoutGenerator(codec, shape_name)
        fibers = layout.linear_array(n_fibers, spacing, scale, axis)
        
        domain_radius = (n_fibers * spacing) / 2 + scale
        
        dist = Distribution(
            shape=shape_name,
            domain_radius_um=domain_radius,
            fibers=fibers,
            n_coeffs=n_coeffs,
            metadata={'type': 'linear_array', 'axis': axis, 'spacing_um': spacing}
        )
        
        return codec, dist
    
    @staticmethod
    def _optimize_fiber_rotations(centers: List[Tuple[float, float]], 
                                   codec: FastCodec, 
                                   wavelets: np.ndarray,
                                   scale: float,
                                   resolution: int = 64,
                                   n_angles: int = 36) -> List[float]:
        """
        Find optimal base rotation for each fiber that maximizes minimum gap to neighbors.
        
        For each fiber, tests n_angles rotations and picks the one that maximizes
        the minimum distance to all neighboring fiber surfaces.
        
        Args:
            centers: List of (x, y) fiber center positions
            codec: FastCodec for decoding shape
            wavelets: Wavelet coefficients for the shape
            scale: Fiber scale factor
            resolution: Number of points to sample on each fiber boundary
            n_angles: Number of rotation angles to test (higher = more precise)
        
        Returns:
            List of optimal rotation angles in radians
        """
        n_fibers = len(centers)
        if n_fibers <= 1:
            return [0.0] * n_fibers
        
        # Decode the base shape profile
        theta = np.linspace(0, 2*np.pi, resolution, endpoint=False)
        radial_profile = codec.decode(wavelets, resolution)
        
        # Pre-compute neighbor lists (fibers within interaction distance)
        centers_arr = np.array(centers)
        max_radius = scale * np.max(radial_profile)
        neighbor_dist_threshold = 4 * max_radius  # Only consider nearby fibers
        
        neighbors = []
        for i in range(n_fibers):
            dists = np.sqrt(np.sum((centers_arr - centers_arr[i])**2, axis=1))
            neighbor_idx = np.where((dists > 0) & (dists < neighbor_dist_threshold))[0]
            neighbors.append(neighbor_idx.tolist())
        
        # Test angles
        test_angles = np.linspace(0, np.pi, n_angles, endpoint=False)  # Only need 0 to π due to symmetry
        
        optimal_rotations = []
        
        for i in range(n_fibers):
            if len(neighbors[i]) == 0:
                optimal_rotations.append(0.0)
                continue
            
            best_angle = 0.0
            best_min_gap = -np.inf
            
            for angle in test_angles:
                # Compute boundary points for fiber i at this angle
                r_i = radial_profile * scale
                cos_a = np.cos(angle)
                sin_a = np.sin(angle)
                
                x_local = r_i * np.cos(theta)
                y_local = r_i * np.sin(theta)
                
                # Rotate
                pts_i_x = cos_a * x_local - sin_a * y_local + centers[i][0]
                pts_i_y = sin_a * x_local + cos_a * y_local + centers[i][1]
                
                # Find minimum gap to all neighbors
                min_gap = np.inf
                
                for j in neighbors[i]:
                    # For neighbors, use their current best rotation or 0
                    if j < i:
                        neighbor_angle = optimal_rotations[j]
                    else:
                        neighbor_angle = 0.0
                    
                    cos_b = np.cos(neighbor_angle)
                    sin_b = np.sin(neighbor_angle)
                    
                    pts_j_x = cos_b * x_local - sin_b * y_local + centers[j][0]
                    pts_j_y = sin_b * x_local + cos_b * y_local + centers[j][1]
                    
                    # Compute minimum distance between boundaries
                    # Use broadcasting for efficiency
                    dx = pts_i_x[:, np.newaxis] - pts_j_x[np.newaxis, :]
                    dy = pts_i_y[:, np.newaxis] - pts_j_y[np.newaxis, :]
                    dists = np.sqrt(dx**2 + dy**2)
                    
                    gap = np.min(dists)
                    min_gap = min(min_gap, gap)
                
                if min_gap > best_min_gap:
                    best_min_gap = min_gap
                    best_angle = angle
            
            optimal_rotations.append(best_angle)
        
        # Second pass: refine rotations now that all neighbors have initial estimates
        for iteration in range(2):  # 2 refinement passes
            for i in range(n_fibers):
                if len(neighbors[i]) == 0:
                    continue
                
                best_angle = optimal_rotations[i]
                best_min_gap = -np.inf
                
                for angle in test_angles:
                    r_i = radial_profile * scale
                    cos_a = np.cos(angle)
                    sin_a = np.sin(angle)
                    
                    x_local = r_i * np.cos(theta)
                    y_local = r_i * np.sin(theta)
                    
                    pts_i_x = cos_a * x_local - sin_a * y_local + centers[i][0]
                    pts_i_y = sin_a * x_local + cos_a * y_local + centers[i][1]
                    
                    min_gap = np.inf
                    
                    for j in neighbors[i]:
                        neighbor_angle = optimal_rotations[j]
                        cos_b = np.cos(neighbor_angle)
                        sin_b = np.sin(neighbor_angle)
                        
                        pts_j_x = cos_b * x_local - sin_b * y_local + centers[j][0]
                        pts_j_y = sin_b * x_local + cos_b * y_local + centers[j][1]
                        
                        dx = pts_i_x[:, np.newaxis] - pts_j_x[np.newaxis, :]
                        dy = pts_i_y[:, np.newaxis] - pts_j_y[np.newaxis, :]
                        dists = np.sqrt(dx**2 + dy**2)
                        
                        gap = np.min(dists)
                        min_gap = min(min_gap, gap)
                    
                    if min_gap > best_min_gap:
                        best_min_gap = min_gap
                        best_angle = angle
                
                optimal_rotations[i] = best_angle
        
        return optimal_rotations
    
    @staticmethod
    def create_hexagonal_rings(shape_name: str, num_rings: int, scale: float,
                               gap: float = 0.0, n_coeffs: int = 8,
                               rotation_variation_deg: float = 0.0,
                               seed: int = None,
                               optimize_rotation: bool = True) -> Tuple[FastCodec, Distribution]:
        """
        Create a hexagonal ring arrangement of fibers.
        
        Args:
            shape_name: Shape of each fiber ('circular', 'trilobal', etc.)
            num_rings: Number of rings (0 = center only, 1 = center + 6, 2 = center + 6 + 12, etc.)
            scale: Fiber radius in μm
            gap: Gap between fiber surfaces in μm (0 = touching)
            n_coeffs: Number of wavelet coefficients
            rotation_variation_deg: Standard deviation of random rotation in degrees (0 = no rotation)
            seed: Random seed for reproducibility
            optimize_rotation: If True, find base rotation that maximizes min gap between fibers
        
        Returns:
            (codec, distribution) tuple
        
        Ring structure:
            - Ring 0: 1 fiber at center
            - Ring 1: 6 fibers at 60° intervals
            - Ring 2: 12 fibers at 30° intervals
            - Ring n: 6*n fibers
        
        Total fibers: 1 + 6 + 12 + ... + 6*n = 1 + 3*n*(n+1)
        """
        if seed is not None:
            np.random.seed(seed)
        
        codec = FastCodec(n_coeffs=n_coeffs)
        layout = LayoutGenerator(codec, shape_name)
        
        # Calculate effective radius (for circular shapes, max_r = 1.0)
        eff_radius = scale * layout.max_r
        
        # Center-to-center distance for touching fibers
        pitch = 2 * eff_radius + gap
        
        centers = [(0.0, 0.0)]  # Ring 0: center fiber
        
        for ring in range(1, num_rings + 1):
            n_fibers_in_ring = 6 * ring
            ring_radius = ring * pitch
            
            for i in range(n_fibers_in_ring):
                angle = 2 * np.pi * i / n_fibers_in_ring
                x = ring_radius * np.cos(angle)
                y = ring_radius * np.sin(angle)
                centers.append((x, y))
        
        # Find optimal base rotations that maximize minimum gap
        n_total = len(centers)
        if optimize_rotation and n_total > 1:
            base_rotations = GeometryFactory._optimize_fiber_rotations(
                centers, codec, layout.wavelets, scale
            )
        else:
            base_rotations = [0.0] * n_total
        
        # Add random variation on top of optimized base rotation
        if rotation_variation_deg > 0:
            rotation_variation = np.random.normal(0, np.deg2rad(rotation_variation_deg), n_total)
            rotations = [base + var for base, var in zip(base_rotations, rotation_variation)]
        else:
            rotations = base_rotations
        
        fibers = layout.from_centers(centers, scale=scale, rotations=rotations)
        
        # Domain radius encompasses outermost fibers
        domain_radius = num_rings * pitch + eff_radius if num_rings > 0 else eff_radius * 2
        
        total_fibers = 1 + 3 * num_rings * (num_rings + 1) if num_rings > 0 else 1
        
        dist = Distribution(
            shape=shape_name,
            domain_radius_um=domain_radius,
            fibers=fibers,
            n_coeffs=n_coeffs,
            metadata={
                'type': 'hexagonal_rings',
                'num_rings': num_rings,
                'fiber_radius_um': scale,
                'gap_um': gap,
                'pitch_um': pitch,
                'layout_mode': 'hexagonal',
                'rotation_variation_deg': rotation_variation_deg,
                'rotation_optimized': optimize_rotation
            }
        )
        
        return codec, dist


# ==============================================================================
#  MAIN EXAMPLE
# ==============================================================================
if __name__ == "__main__":
    print(f"{'=' * 70}")
    print(f"WAVELET GEOMETRY MODULE - DEMONSTRATION")
    print(f"{'=' * 70}")
    
    # ==========================================================================
    # CONFIGURATION: Set fiber shape for all examples
    # ==========================================================================
    # Available shapes: 'circular', 'trilobal', 'dog_bone', 'square', 'scalloped', 'ellipse'
    FIBER_SHAPE = 'circular'
    
    # Example 1: Create random packed fiber distribution (DEFAULT)
    # This demonstrates realistic fiber-level ply/yarn modeling
    from config import WaveletConfig, GeometryConfig
    
    codec, dist = GeometryFactory.from_config()
    
    print(f"\nCreated: {len(dist.fibers)} {dist.shape} fibers")
    print(f"Layout mode: {dist.metadata.get('layout_mode', 'unknown')}")
    print(f"Domain radius: {dist.domain_radius_um:.2f} μm (packing area extent)")
    print(f"Fiber radius: {dist.metadata.get('fiber_radius_um', 'N/A')} μm (individual fiber COM to contour)")
    print(f"Memory: {dist.bytes_total()/1024:.2f} KB")
    
    # Verify radii
    if dist.fibers:
        test_profile = codec.decode(dist.fibers[0].wavelets, 64)
        max_r_normalized = np.max(test_profile)
        actual_radius = dist.fibers[0].scale * max_r_normalized
        print(f"Verification: Normalized profile max={max_r_normalized:.3f}, scale={dist.fibers[0].scale:.3f}, actual fiber radius={actual_radius:.3f} μm")
        
        # Show rotation and scale variation
        rotations_deg = [np.rad2deg(f.rotation) for f in dist.fibers]
        scales = [f.scale for f in dist.fibers]
        print(f"\nRotation mode: {dist.metadata.get('rotation_mode', 'unknown')}")
        print(f"  Rotation range: {min(rotations_deg):.1f}° to {max(rotations_deg):.1f}°")
        print(f"Scale mode: {dist.metadata.get('scale_mode', 'unknown')}")
        print(f"  Scale range: {min(scales):.3f} to {max(scales):.3f} μm (mean={np.mean(scales):.3f})")
        
        # Calculate actual spacing between fibers
        if len(dist.fibers) > 1:
            centers = np.array([[f.x, f.y] for f in dist.fibers])
            radii = np.array([f.scale * np.max(codec.decode(f.wavelets, 64)) for f in dist.fibers])
            
            gaps = []
            for i in range(len(dist.fibers)):
                for j in range(i+1, len(dist.fibers)):
                    dist_ij = np.sqrt((centers[i,0] - centers[j,0])**2 + (centers[i,1] - centers[j,1])**2)
                    gap = dist_ij - radii[i] - radii[j]
                    gaps.append(gap)
            
            print(f"\nSpacing analysis:")
            print(f"  Surface gaps: {min(gaps):.3f} to {max(gaps):.3f} μm (mean={np.mean(gaps):.3f})")

    
    # Example 2: Generate BEM boundary points
    bem_geom = BEMGeometry(codec)
    pts, norms, ds, geoms = bem_geom.get_multi_fiber_boundary(dist.fibers, num_points_per_fiber=100)
    print(f"\nBEM boundary points: {pts.shape[0]} total")
    print(f"Points per fiber: 100")
    
    # Example 3: Save and reload using directory convention
    save_path = dist.get_default_save_path()
    dist.save(save_path)
    print(f"\nSaved distribution to: {save_path}")
    
    loaded = Distribution.load(save_path)
    print(f"Reloaded: {len(loaded.fibers)} fibers")
    
    # Example 4: Visualization
    if HAS_MATPLOTLIB:
        renderer = FastRenderer(codec)
        plot_path = save_path.replace('distribution.json', 'distribution_plot.png')
        renderer.plot(dist, save_path=plot_path, show=False)
        print(f"Saved plot: {plot_path}")

    # Example 5: Diffraction Grating Generator (Linear Array)
    print(f"\n{'=' * 30}")
    print(f"EXAMPLE 5: DIFFRACTION GRATING GENERATION")
    print(f"{'=' * 30}")
    
    # Parameters for diffraction grating
    grating_radius = 1.0      # 1.0 μm radius (2.0 μm diameter)
    grating_pitch = 3.0       # 3.0 μm center-to-center (1.0 μm gap)
    grating_count = 20        # Number of fibers
    grating_length = 200.0    # 200 μm long fibers
    
    print(f"Generating linear grating array:")
    print(f"  Fiber Radius: {grating_radius} μm")
    print(f"  Pitch: {grating_pitch} μm")
    print(f"  Count: {grating_count}")
    print(f"  Length: {grating_length} μm")
    
    # Create linear array
    codec_g, dist_g = GeometryFactory.create_linear_array(
        shape_name=FIBER_SHAPE,
        n_fibers=grating_count,
        spacing=grating_pitch,
        scale=grating_radius,
        axis='x'
    )
    
    # Define output directory
    grating_dir = os.path.join(str(_SCRIPT_DIR), 'data', 'shapes', 'linear_grating_r1_p3')
    os.makedirs(grating_dir, exist_ok=True)
    
    # Save distribution (cross-sections)
    dist_path = os.path.join(grating_dir, 'distribution.json')
    dist_g.save(dist_path)
    print(f"Saved distribution: {dist_path}")
    
    # Save curves (3D geometry for Mitsuba)
    curves_path = os.path.join(grating_dir, 'fiber_curves.txt')
    dist_g.write_mitsuba_curves(
        codec=codec_g,
        path=curves_path,
        z_min=-grating_length/2,
        z_max=grating_length/2
    )
    print(f"Saved curves: {curves_path}")
    
    # Visualize
    if HAS_MATPLOTLIB:
        renderer = FastRenderer(codec_g)
        plot_path = os.path.join(grating_dir, 'layout_preview.png')
        renderer.plot(dist_g, save_path=plot_path, show=False)
        print(f"Saved preview: {plot_path}")
        
    print(f"\nTo render this grating:")
    print(f"1. Set RenderConfig.DISTRIBUTION_PATH = r'{dist_path}'")
    print(f"2. Run render.py")

    # Example 6: Hexagonal 7-Fiber Bundle (1 center + 6 surrounding)
    print(f"\n{'=' * 30}")
    print(f"EXAMPLE 6: HEXAGONAL 7-FIBER BUNDLE")
    print(f"{'=' * 30}")
    
    hex7_radius = 1.0       # 1.0 μm fiber radius
    hex7_gap = 0.1          # 0.025 μm gap between fibers
    hex7_length = 200.0     # 200 μm long fibers
    hex7_rotation_var = 0.0  # ±15° rotation variation (std dev)
    hex7_seed = 42          # Reproducible randomness
    
    print(f"Generating hexagonal 7-fiber bundle:")
    print(f"  Fiber Radius: {hex7_radius} μm")
    print(f"  Gap: {hex7_gap} μm")
    print(f"  Rotation variation: ±{hex7_rotation_var}° (std dev)")
    print(f"  Configuration: 1 center + 6 surrounding (1 ring)")
    
    # Create hexagonal array with 1 ring (7 fibers total)
    codec_hex7, dist_hex7_multi = GeometryFactory.create_hexagonal_rings(
        shape_name=FIBER_SHAPE,
        num_rings=1,
        scale=hex7_radius,
        gap=hex7_gap,
        rotation_variation_deg=hex7_rotation_var,
        seed=hex7_seed
    )
    
    # Create single fiber (center only) with same rotation seed
    codec_hex7_single, dist_hex7_single = GeometryFactory.create_hexagonal_rings(
        shape_name=FIBER_SHAPE,
        num_rings=0,
        scale=hex7_radius,
        gap=hex7_gap,
        rotation_variation_deg=hex7_rotation_var,
        seed=hex7_seed
    )
    
    print(f"  Multi fibers: {len(dist_hex7_multi.fibers)}")
    print(f"  Single fiber: {len(dist_hex7_single.fibers)}")
    print(f"  Pitch (center-to-center): {dist_hex7_multi.metadata.get('pitch_um', 'N/A'):.2f} μm")
    
    # Show rotation info
    rotations_deg_hex7 = [np.rad2deg(f.rotation) for f in dist_hex7_multi.fibers]
    print(f"  Rotations: min={min(rotations_deg_hex7):.1f}°, max={max(rotations_deg_hex7):.1f}°, mean={np.mean(rotations_deg_hex7):.1f}°")
    
    # Define output directory (format: hex_{shape}_{n}fiber_r{radius})
    hex7_dirname = f"hex_{FIBER_SHAPE}_{len(dist_hex7_multi.fibers)}fiber_r{hex7_radius:.0f}"
    hex7_dir = os.path.join(str(_SCRIPT_DIR), 'data', 'shapes', hex7_dirname)
    os.makedirs(hex7_dir, exist_ok=True)
    
    # Save multi distribution
    dist_hex7_multi_path = os.path.join(hex7_dir, 'distribution_multi.json')
    dist_hex7_multi.save(dist_hex7_multi_path)
    print(f"Saved multi distribution: {dist_hex7_multi_path}")
    
    # Save single distribution
    dist_hex7_single_path = os.path.join(hex7_dir, 'distribution_single.json')
    dist_hex7_single.save(dist_hex7_single_path)
    print(f"Saved single distribution: {dist_hex7_single_path}")
    
    # Save curves for Mitsuba (multi)
    curves_hex7_path = os.path.join(hex7_dir, 'fiber_curves.txt')
    dist_hex7_multi.write_mitsuba_curves(
        codec=codec_hex7,
        path=curves_hex7_path,
        z_min=-hex7_length/2,
        z_max=hex7_length/2
    )
    print(f"Saved curves: {curves_hex7_path}")
    
    # Visualize both
    if HAS_MATPLOTLIB:
        renderer_hex7 = FastRenderer(codec_hex7)
        
        # Multi plot
        plot_hex7_multi_path = os.path.join(hex7_dir, 'layout_multi.png')
        renderer_hex7.plot(dist_hex7_multi, save_path=plot_hex7_multi_path, show=False)
        print(f"Saved multi preview: {plot_hex7_multi_path}")
        
        # Single plot
        plot_hex7_single_path = os.path.join(hex7_dir, 'layout_single.png')
        renderer_hex7.plot(dist_hex7_single, save_path=plot_hex7_single_path, show=False)
        print(f"Saved single preview: {plot_hex7_single_path}")

    # Example 7: Hexagonal 19-Fiber Bundle (1 center + 6 + 12, 3 layers deep)
    print(f"\n{'=' * 30}")
    print(f"EXAMPLE 7: HEXAGONAL 19-FIBER BUNDLE (3 LAYERS)")
    print(f"{'=' * 30}")
    
    hex19_radius = 1.0      # 1.0 μm fiber radius
    hex19_gap = 0.1         # 0.1 μm gap between fibers
    hex19_length = 200.0    # 200 μm long fibers
    hex19_rotation_var = 0.0  # ±15° rotation variation (std dev)
    hex19_seed = 123        # Different seed for variety
    
    print(f"Generating hexagonal 19-fiber bundle:")
    print(f"  Fiber Radius: {hex19_radius} μm")
    print(f"  Gap: {hex19_gap} μm")
    print(f"  Rotation variation: ±{hex19_rotation_var}° (std dev)")
    print(f"  Configuration: 1 center + 6 (ring 1) + 12 (ring 2) = 19 fibers")
    
    # Create hexagonal array with 2 rings (19 fibers total)
    codec_hex19, dist_hex19_multi = GeometryFactory.create_hexagonal_rings(
        shape_name=FIBER_SHAPE,
        num_rings=2,
        scale=hex19_radius,
        gap=hex19_gap,
        rotation_variation_deg=hex19_rotation_var,
        seed=hex19_seed
    )
    
    # Create single fiber (center only) with same rotation seed
    codec_hex19_single, dist_hex19_single = GeometryFactory.create_hexagonal_rings(
        shape_name=FIBER_SHAPE,
        num_rings=0,
        scale=hex19_radius,
        gap=hex19_gap,
        rotation_variation_deg=hex19_rotation_var,
        seed=hex19_seed
    )
    
    print(f"  Multi fibers: {len(dist_hex19_multi.fibers)}")
    print(f"  Single fiber: {len(dist_hex19_single.fibers)}")
    print(f"  Pitch (center-to-center): {dist_hex19_multi.metadata.get('pitch_um', 'N/A'):.2f} μm")
    print(f"  Domain radius: {dist_hex19_multi.radius:.2f} μm")
    
    # Show rotation info
    rotations_deg_hex19 = [np.rad2deg(f.rotation) for f in dist_hex19_multi.fibers]
    print(f"  Rotations: min={min(rotations_deg_hex19):.1f}°, max={max(rotations_deg_hex19):.1f}°, mean={np.mean(rotations_deg_hex19):.1f}°")
    
    # Define output directory (format: hex_{shape}_{n}fiber_r{radius})
    hex19_dirname = f"hex_{FIBER_SHAPE}_{len(dist_hex19_multi.fibers)}fiber_r{hex19_radius:.0f}"
    hex19_dir = os.path.join(str(_SCRIPT_DIR), 'data', 'shapes', hex19_dirname)
    os.makedirs(hex19_dir, exist_ok=True)
    
    # Save multi distribution
    dist_hex19_multi_path = os.path.join(hex19_dir, 'distribution_multi.json')
    dist_hex19_multi.save(dist_hex19_multi_path)
    print(f"Saved multi distribution: {dist_hex19_multi_path}")
    
    # Save single distribution
    dist_hex19_single_path = os.path.join(hex19_dir, 'distribution_single.json')
    dist_hex19_single.save(dist_hex19_single_path)
    print(f"Saved single distribution: {dist_hex19_single_path}")
    
    # Save curves for Mitsuba (multi)
    curves_hex19_path = os.path.join(hex19_dir, 'fiber_curves.txt')
    dist_hex19_multi.write_mitsuba_curves(
        codec=codec_hex19,
        path=curves_hex19_path,
        z_min=-hex19_length/2,
        z_max=hex19_length/2
    )
    print(f"Saved curves: {curves_hex19_path}")
    
    # Visualize both
    if HAS_MATPLOTLIB:
        renderer_hex19 = FastRenderer(codec_hex19)
        
        # Multi plot
        plot_hex19_multi_path = os.path.join(hex19_dir, 'layout_multi.png')
        renderer_hex19.plot(dist_hex19_multi, save_path=plot_hex19_multi_path, show=False)
        print(f"Saved multi preview: {plot_hex19_multi_path}")
        
        # Single plot
        plot_hex19_single_path = os.path.join(hex19_dir, 'layout_single.png')
        renderer_hex19.plot(dist_hex19_single, save_path=plot_hex19_single_path, show=False)
        print(f"Saved single preview: {plot_hex19_single_path}")
    
    # Show fiber positions for verification
    print(f"\nFiber positions (19-fiber bundle):")
    print(f"  Center: ({dist_hex19_multi.fibers[0].x:.2f}, {dist_hex19_multi.fibers[0].y:.2f})")
    print(f"  Ring 1 (6 fibers): positions at radius {hex19_radius*2 + hex19_gap:.2f} μm")
    print(f"  Ring 2 (12 fibers): positions at radius {2*(hex19_radius*2 + hex19_gap):.2f} μm")
    
    print(f"\n{'=' * 70}")
    print(f"DEMONSTRATION COMPLETE")
    print(f"Random packing is the default for realistic yarn modeling.")
    print(f"For diffraction studies, set GeometryConfig.LAYOUT_MODE = 'linear_x'")
    print(f"For hexagonal bundles, use GeometryFactory.create_hexagonal_rings()")
    print(f"{'=' * 70}")