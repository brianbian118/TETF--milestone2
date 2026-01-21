import json
import math

# Load the 19-fiber distribution
with open(r'data_showcase\hexagonal_19fiber_r1 copy\distribution_multi.json', 'r') as f:
    data_19 = json.load(f)

# Load the 7-fiber distribution  
with open(r'shape_distributions\hexagonal_circular_7fiber_r1\distribution_multi.json', 'r') as f:
    data_7 = json.load(f)

def calculate_correct_radius(data):
    """Calculate max distance from COM to farthest point on any fiber edge"""
    fiber_radius = data['metadata']['fiber_radius_um']
    max_extent = 0.0
    
    for fiber in data['fibers']:
        x, y = fiber['x'], fiber['y']
        scale = fiber['scale']
        
        # For circular fibers, max radius of this fiber = scale * fiber_radius
        fiber_max_radius = scale * fiber_radius
        
        # Distance from origin (COM) to fiber center
        fiber_center_dist = math.sqrt(x**2 + y**2)
        
        # Farthest point on this fiber from COM
        fiber_extent = fiber_center_dist + fiber_max_radius
        
        max_extent = max(max_extent, fiber_extent)
    
    return max_extent

# Calculate correct radii
correct_radius_19 = calculate_correct_radius(data_19)
correct_radius_7 = calculate_correct_radius(data_7)

print("19-fiber bundle:")
print(f"  JSON radius: {data_19['radius']:.6f}")
print(f"  Correct radius (COM to farthest edge): {correct_radius_19:.6f}")
print(f"  Fiber radius: {data_19['metadata']['fiber_radius_um']} μm")
print(f"  Pitch: {data_19['metadata']['pitch_um']:.6f} μm")
print(f"  Match: {'✓ CORRECT' if abs(data_19['radius'] - correct_radius_19) < 0.01 else '✗ WRONG'}")

print("\n7-fiber bundle:")
print(f"  JSON radius: {data_7['radius']:.6f}")
print(f"  Correct radius (COM to farthest edge): {correct_radius_7:.6f}")
print(f"  Fiber radius: {data_7['metadata']['fiber_radius_um']} μm")
match_7 = abs(data_7['radius'] - correct_radius_7) < 0.01
print(f"  Match: {'✓ CORRECT' if match_7 else f'✗ WRONG - OFF BY {abs(data_7['radius'] - correct_radius_7):.2f} μm'}")

# Calculate what the sampling domain should be
print("\n--- Ray sampling domain recommendations ---")
print("19-fiber bundle:")
print(f"  Geometric extent: {correct_radius_19:.2f} μm")
print(f"  Sampling domain (2.5x): {correct_radius_19 * 2.5:.2f} μm")

print("\n7-fiber bundle:")
print(f"  Geometric extent: {correct_radius_7:.2f} μm")
print(f"  Sampling domain (2.5x): {correct_radius_7 * 2.5:.2f} μm")
print(f"  Currently in JSON: {data_7['radius']:.2f} μm")
if not match_7:
    print(f"  *** PROBLEM: Using {data_7['radius']:.1f}x too large! ***")
