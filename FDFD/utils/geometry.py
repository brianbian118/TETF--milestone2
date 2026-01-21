"""
Fiber Geometry Module for FDFD
Minimal implementation for loading fiber distributions from JSON files.

This provides the data structures needed to load distributions exported
from the Procedural Yarn GUI and use them in FDFD simulations.
"""

import numpy as np
import json
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import os
from pathlib import Path

# Wavelet support (optional - falls back to interpolation if unavailable)
try:
    import pywt
    HAS_PYWT = True
except ImportError:
    HAS_PYWT = False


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
    x: float           # Center x-coordinate (μm)
    y: float           # Center y-coordinate (μm)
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
        """Returns the maximum radius of this fiber in μm"""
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
        """Save distribution to JSON file with unit-suffixed keys"""
        data = {
            'shape': self.shape,
            'fiber_radius_um': self.fiber_radius_um,
            'domain_radius_um': float(self.domain_radius_um),
            'coupling_zone_um': float(self.domain_radius_um),  # Alias for compatibility
            'n_coeffs': self.n_coeffs,
            'n_fibers': len(self.fibers),
            'metadata': self.metadata,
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
    
    def get_centers(self) -> np.ndarray:
        """Returns Nx2 array of fiber centers in μm"""
        return np.array([[f.x, f.y] for f in self.fibers])
    
    def get_radii(self, codec: 'FastCodec') -> np.ndarray:
        """Returns array of effective radii in μm"""
        return np.array([f.get_effective_radius(codec) for f in self.fibers])
    
    def get_scales(self) -> np.ndarray:
        """Returns array of scale factors"""
        return np.array([f.scale for f in self.fibers])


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
    
    def get_boundary_points(self, fiber: CompactFiber, num_points: int = 128) -> np.ndarray:
        """Get boundary points (x, y) for a fiber shape.
        
        Args:
            fiber: CompactFiber with wavelet coefficients
            num_points: Number of points around the boundary
            
        Returns:
            (N, 2) array of boundary points in μm
        """
        theta = np.linspace(0, 2*np.pi, num_points, endpoint=False)
        radial = self.decode(fiber.wavelets, num_points)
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
        
        return np.column_stack([x, y])


# ==============================================================================
#  UTILITY FUNCTIONS
# ==============================================================================
def load_distribution(path: str) -> Optional[Distribution]:
    """Load a distribution from a JSON file if it exists."""
    if os.path.exists(path):
        return Distribution.load(path)
    return None


def load_all_distributions(export_dir: str) -> dict:
    """Load all distributions from an export directory.
    
    Args:
        export_dir: Path to directory containing distribution JSON files
        
    Returns:
        Dictionary with keys:
            'single': Single fiber distribution
            'multi': Dict of multi-fiber bundle distributions
            'plies': List of ply distributions
            'yarn': Full yarn distribution
            'em_regions': EM region information
    """
    export_path = Path(export_dir)
    
    result = {
        'single': None,
        'multi': {},
        'plies': [],
        'yarn': None,
        'em_regions': None
    }
    
    # Load single fiber
    single_path = export_path / "distribution_single.json"
    if single_path.exists():
        result['single'] = Distribution.load(str(single_path))
        print(f"  Loaded single: {single_path} ({len(result['single'].fibers)} fiber)")
    
    # Load multi-fiber bundles from subdirectories
    for subdir in sorted(export_path.iterdir()):
        if subdir.is_dir():
            # Skip special directories
            if subdir.name.lower() in ['plots', 'debug', '__pycache__', 'single']:
                continue
            if subdir.name.lower().startswith('ply'):
                continue
                
            dist_file = subdir / "distribution.json"
            if dist_file.exists():
                try:
                    dist = Distribution.load(str(dist_file))
                    bundle_name = subdir.name
                    result['multi'][bundle_name] = dist
                    print(f"  Loaded multi[{bundle_name}]: {dist_file} ({len(dist.fibers)} fibers)")
                except Exception as e:
                    print(f"  Warning: Failed to load {dist_file}: {e}")
    
    # Load plies
    ply_idx = 0
    while True:
        ply_path = export_path / f"distribution_ply{ply_idx}.json"
        if not ply_path.exists():
            break
        dist = Distribution.load(str(ply_path))
        result['plies'].append(dist)
        print(f"  Loaded ply {ply_idx}: {ply_path} ({len(dist.fibers)} fibers)")
        ply_idx += 1
    
    # Load full yarn
    yarn_path = export_path / "distribution_yarn.json"
    if yarn_path.exists():
        result['yarn'] = Distribution.load(str(yarn_path))
        print(f"  Loaded yarn: {yarn_path} ({len(result['yarn'].fibers)} fibers)")
    
    # Load EM region info if available
    gui_config_path = export_path / "gui_config.json"
    if gui_config_path.exists():
        with open(gui_config_path, 'r') as f:
            gui_config = json.load(f)
        result['em_regions'] = gui_config.get('em_regions', {})
    
    return result
