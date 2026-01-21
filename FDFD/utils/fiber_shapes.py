
import numpy as np
from dataclasses import dataclass

# Optional: If scikit-image is available, use it to rasterize the polygon.
try:
    from skimage.draw import polygon
    _HAS_SKI = True
except ImportError:
    _HAS_SKI = False

# Optional: If Shapely is available, we can do the square-with-voids shape.
try:
    import shapely.geometry as geom
    import shapely.ops as ops
    _HAS_SHAPELY = True
except ImportError:
    _HAS_SHAPELY = False

try:
    import shapely.geometry as geom
    import shapely.affinity as affinity # Needed for rotate, translate
    _HAS_SHAPELY = True
except ImportError:
    _HAS_SHAPELY = False
###############################################################################
#                           SHAPE-GENERATING FUNCTIONS
###############################################################################
def circle(base_radius=1.0, num_points=200):
    """
    Generates a circle shape.

    Args:
        base_radius (float): Radius of the circle. Defaults to 1.0.
        num_points (int): Number of contour points. Defaults to 200.

    Returns:
        tuple: (x_coords, y_coords) numpy arrays.
    """
    t = np.linspace(0, 2*np.pi, num_points, endpoint=True)
    x = base_radius * np.cos(t)
    y = base_radius * np.sin(t)
    return x, y
def dogbone(base_radius=1.0, modulation=0.1, num_points=200):
    """
    Generates a 'dogbone'-like shape by modulating the radius in polar coords.
    """
    t = np.linspace(0, 2*np.pi, num_points, endpoint=True)
    r = base_radius * (1 + modulation * np.cos(2 * t))  # pinch at cos(2t)
    x = r * np.cos(t)
    y = r * np.sin(t)
    return x, y

def ellipse(base_radius=1.0, a=1.0, b=0.5, num_points=200):
    """
    Generates an ellipse. base_radius scales the relative semi-axes a and b.

    Args:
        base_radius (float): Overall scaling factor applied to a and b. Defaults to 1.0.
        a (float): Relative semi-axis length along x before scaling. Defaults to 1.0.
        b (float): Relative semi-axis length along y before scaling. Defaults to 0.5.
        num_points (int): Number of contour points. Defaults to 200.

    Returns:
        tuple: (x_coords, y_coords) numpy arrays.
    """
    # Scale the relative semi-axes by base_radius
    actual_a = base_radius * a
    actual_b = base_radius * b

    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=True)
    # Use scaled axes for calculation
    x_coords = actual_a * np.cos(theta)
    y_coords = actual_b * np.sin(theta)
    return x_coords, y_coords

def lobular_shape(base_radius=1.0, lobe_depth=0.1, num_lobes=4, num_points=200):
    """
    Generates a shape with 'num_lobes' radial lobes around base_radius.
    """
    t = np.linspace(0, 2*np.pi, num_points, endpoint=True)
    r = base_radius * (1 + lobe_depth * np.cos(num_lobes * t))
    x = r * np.cos(t)
    y = r * np.sin(t)
    return x, y

def serrated_circle(base_radius=1.0, serration=0.1, serration_count=12, num_points=200):
    """
    Generates a circle with a serrated radial pattern.
    """
    t = np.linspace(0, 2*np.pi, num_points, endpoint=True)
    r = base_radius * (1.0 + serration * np.cos(serration_count * t))
    x = r * np.cos(t)
    y = r * np.sin(t)
    return x, y

def smooth_polygon(base_radius=1.0, sides=5, roundness=0.1, num_points=500):
    """
    Generates a 'smooth polygon' scaled by base_radius.

    Args:
        base_radius (float): Overall scaling factor for the shape size. Defaults to 1.0.
        sides (int): Number of effective sides. Defaults to 5.
        roundness (float): Corner rounding factor (0=sharp, ~1=very round). Defaults to 0.1.
        num_points (int): Number of contour points. Defaults to 500.

    Returns:
        tuple: (x_coords, y_coords) numpy arrays.
    """
    m = float(sides)
    # Map roundness (0-1) to superformula exponents (>=1)
    n1 = 1.0 + 10.0 * np.clip(roundness, 0, 1)
    n2 = n1
    n3 = n1

    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=True)

    # Calculate normalized radius using superformula approx (a=1, b=1)
    cos_term = np.abs(np.cos(m * theta / 4.0))**n2
    sin_term = np.abs(np.sin(m * theta / 4.0))**n3
    # Add epsilon to prevent division by zero if cos_term + sin_term is zero
    r_norm = (cos_term + sin_term + 1e-15) ** (-1.0 / n1)

    # Scale normalized shape by base_radius and convert to Cartesian
    x_coords = base_radius * r_norm * np.cos(theta)
    y_coords = base_radius * r_norm * np.sin(theta)

    return x_coords, y_coords

# =============================================================================
#       REWRITTEN SHAPE-GENERATING FUNCTION
# =============================================================================
def square_with_adjustable_voids(base_radius, void_size=0.2, num_points=500,
                                          outer_roundness=0.05, void_roundness=0.05,
                                          horizontal_spacing=0.4, vertical_spacing=0.4):
    """
    Generate a rotated square with four smaller rotated squares (voids) with adjustable spacing.

    Parameters:
        base_radius (float): Base radius used to scale the entire shape.
        void_size (float): Fraction of base_radius used for the void squares.
        num_points (int): Number of points to define the square and voids.
        outer_roundness (float): Roundness parameter for the outer square.
        void_roundness (float): Roundness parameter for the voids.
        horizontal_spacing (float): Horizontal offset factor for the voids.
        vertical_spacing (float): Vertical offset factor for the voids.

    Returns:
        shapes (list of tuples): List of (x, y) coordinates for the outer square and voids.
    """
    size = base_radius  # Outer square radius
    void_radius = base_radius * void_size  # Scaled void size

    # Generate the outer smooth polygon (rotated square)
    outer_x, outer_y = smooth_polygon(sides=4, base_radius=size,
                                    roundness=outer_roundness,
                                    num_points=num_points)
    rotation_matrix = np.array([[np.cos(np.pi/4), -np.sin(np.pi/4)],
                                [np.sin(np.pi/4), np.cos(np.pi/4)]])
    rotated_outer = np.dot(rotation_matrix, np.vstack((outer_x, outer_y)))
    outer_x, outer_y = rotated_outer[0], rotated_outer[1]

    # Define the voids as rotated squares
    void_shapes = []
    void_centers = [
        (-size * horizontal_spacing, size * vertical_spacing),   # Top-left
        (size * horizontal_spacing, size * vertical_spacing),    # Top-right
        (-size * horizontal_spacing, -size * vertical_spacing),  # Bottom-left
        (size * horizontal_spacing, -size * vertical_spacing),   # Bottom-right
    ]

    for cx, cy in void_centers:
        void_x, void_y = smooth_polygon(sides=4, base_radius=void_radius,
                                        roundness=void_roundness,
                                        num_points=num_points)

        rotated_void = np.dot(rotation_matrix, np.vstack((void_x, void_y)))
        void_x, void_y = rotated_void[0] + cx, rotated_void[1] + cy
        void_shapes.append((void_x, void_y))

    return [(outer_x, outer_y)] + void_shapes



###############################################################################
#                          DATACLASS & RASTER HELPERS
###############################################################################

@dataclass
class ShapeData:
    """
    A container for all relevant information about the shape.
    """
    shape_type: str
    parameters: dict
    mask: np.ndarray
    radius: float
    bigger_mask: np.ndarray


def polygon_to_mask(x, y, resolution=256):
    """
    Converts boundary points (x, y) into a 2D binary mask at 'resolution'.
    """
    if not _HAS_SKI:
        raise ImportError("scikit-image not installed; cannot create rasterized masks.")
    
    min_x, max_x = np.min(x), np.max(x)
    min_y, max_y = np.min(y), np.max(y)
    
    eps = 1e-9
    scale_x = (resolution - 1) / (max_x - min_x + eps)
    scale_y = (resolution - 1) / (max_y - min_y + eps)
    
    # Transform shape coords => pixel coords
    px = (x - min_x) * scale_x
    py = (y - min_y) * scale_y
    
    rr, cc = polygon(py, px, shape=(resolution, resolution))
    mask = np.zeros((resolution, resolution), dtype=np.uint8)
    mask[rr, cc] = 1
    return mask


def create_shape_data(shape_type: str, params: dict, 
                      x: np.ndarray, y: np.ndarray, 
                      resolution: int = 256) -> ShapeData:
    """
    Builds and returns a ShapeData object, including:
      - shape_type
      - parameters
      - mask
      - radius (max distance from COM)
      - bigger_mask (shape scaled by 1.25)
    """
    cx = np.mean(x)
    cy = np.mean(y)
    xs = x - cx
    ys = y - cy
    
    # max distance from center
    distances = np.sqrt(xs**2 + ys**2)
    radius = distances.max()
    
    # mask for original shape
    mask = polygon_to_mask(x, y, resolution=resolution)
    
    # mask for bigger shape
    scale_factor = 1.25
    x_big = cx + scale_factor * xs
    y_big = cy + scale_factor * ys
    bigger_mask = polygon_to_mask(x_big, y_big, resolution=resolution)
    
    return ShapeData(
        shape_type=shape_type,
        parameters=params,
        mask=mask,
        radius=radius,
        bigger_mask=bigger_mask
    )


###############################################################################
#                        SHAPE "DATA" WRAPPERS
###############################################################################

def dogbone_data(base_radius=1.0, modulation=0.1, num_points=200, resolution=256):
    x, y = dogbone(base_radius, modulation, num_points)
    params = dict(base_radius=base_radius, modulation=modulation, num_points=num_points)
    return create_shape_data("dogbone", params, x, y, resolution=resolution)

def ellipse_data(a=1.0, b=0.5, num_points=200, resolution=256):
    x, y = ellipse(a, b, num_points)
    params = dict(a=a, b=b, num_points=num_points)
    return create_shape_data("ellipse", params, x, y, resolution=resolution)

def lobular_data(base_radius=1.0, lobe_depth=0.1, num_lobes=4, num_points=200, resolution=256):
    x, y = lobular_shape(base_radius, lobe_depth, num_lobes, num_points)
    params = dict(base_radius=base_radius, lobe_depth=lobe_depth, 
                  num_lobes=num_lobes, num_points=num_points)
    return create_shape_data("lobular", params, x, y, resolution=resolution)

def serrated_circle_data(base_radius=1.0, serration=0.1, serration_count=12, 
                         num_points=200, resolution=256):
    x, y = serrated_circle(base_radius, serration, serration_count, num_points)
    params = dict(base_radius=base_radius, serration=serration, 
                  serration_count=serration_count, num_points=num_points)
    return create_shape_data("serrated_circle", params, x, y, resolution=resolution)

def smooth_polygon_data(sides=5, roundness=0.1, num_points=500, resolution=256):
    x, y = smooth_polygon(sides, roundness, num_points)
    params = dict(sides=sides, roundness=roundness, num_points=num_points)
    return create_shape_data("smooth_polygon", params, x, y, resolution=resolution)

def square_with_adjustable_voids_data(size=1.0, void_radius=0.1,
                                      num_circle_points=64, resolution=256):
    xy = square_with_adjustable_voids(size, void_radius, num_circle_points)
    if xy is None:
        raise ImportError("Shapely not installed or shape generation failed.")
    x, y = xy
    params = dict(size=size, void_radius=void_radius, num_circle_points=num_circle_points)
    return create_shape_data("square_with_adjustable_voids", params, x, y, resolution=resolution)


###############################################################################
#                  OPTIONAL TEST/DEMO IF RUN AS A SCRIPT
###############################################################################
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    # Example usage: "dogbone" shape
    shape_info = dogbone_data(base_radius=1.5, modulation=0.63, num_points=300, resolution=256)

    print("Shape type:", shape_info.shape_type)
    print("Parameters:", shape_info.parameters)
    print("Radius:", shape_info.radius)

    # Display original mask
    plt.figure(figsize=(6,6))
    plt.imshow(shape_info.mask, cmap='gray', origin='lower')
    plt.title("Dogbone Mask (original)")
    plt.axis('off')
    plt.show()

    # Display bigger mask
    plt.figure(figsize=(6,6))
    plt.imshow(shape_info.bigger_mask, cmap='gray', origin='lower')
    plt.title("Dogbone Mask (1.25× scaled)")
    plt.axis('off')
    plt.show()

    """_summary_
    specify shape type and params in config
    for lobular
        "shape": {
        "shape_fn": lobular_shape,
        "shape_type": "lobular_shape",
        "shape_params": {
            "base_radius": 0.75,
            "lobe_depth": 0.0,
            "num_lobes": 4,
            "num_points": 1750
        }

    },
    for dogbone
        "shape": {
        "shape_fn": dogbone_shape,
        "shape_type": "dogbone_shape",
        "shape_params": {
            "base_radius": 0.75,
            "modulation": 0.5,
            "num_points": 1750
        }
    },
    for ellipse
        "shape": {
        "shape_fn": ellipse_shape,
        "shape_type": "ellipse_shape",
        "shape_params": {
            "a": 0.75,
            "b": 0.5,
            "num_points": 1750
        }
    },
    for serrated circle
        "shape": {
        "shape_fn": serrated_circle_shape,
        "shape_type": "serrated_circle_shape",
        "shape_params": {
            "base_radius": 0.75,
            "serration": 0.5,
            "serration_count": 12,
            "num_points": 1750
        }
    },
    "shape": {
        "shape_fn": smooth_polygon,
        "shape_params": {"sides": 5, "roundness": 0.5, "num_points": 1750}
    },
    for square with voids
        "shape": {
        "shape_fn": square_with_voids_shape,
        "shape_type": "square_with_voids_shape",
        "shape_params": {
            "base_radius": 0.75,
            "void_size": 0.2,
            "num_points": 1750,
            "outer_roundness": 0.05,
            "void_roundness": 0.05,
            "horizontal_spacing": 0.4,
            "vertical_spacing": 0.4
        }
    }
    """