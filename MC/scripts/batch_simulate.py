"""
Batch runner for virtual goniometer simulations.

Finds all distribution*.json files in a directory and runs simulations for each.

Usage:
    python scripts/batch_simulate.py shape_distributions/hexagonal_19fiber_r1
    python scripts/batch_simulate.py shape_distributions/hexagonal_19fiber_r1 --config configs/goniometer_config.json
    python scripts/batch_simulate.py shape_distributions/hexagonal_19fiber_r1 --no-plots
"""

import argparse
import json
import subprocess
import sys
import os
from pathlib import Path
import shutil
import tempfile


def find_distribution_files(directory: str) -> list[Path]:
    """Find all distribution*.json files in a directory."""
    dir_path = Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    
    # Find all JSON files with "distribution" in the name
    files = list(dir_path.glob("*distribution*.json")) + list(dir_path.glob("distribution*.json"))
    # Remove duplicates and sort
    files = sorted(set(files))
    
    if not files:
        raise FileNotFoundError(f"No distribution*.json files found in: {directory}")
    
    return files


def load_base_config(config_path: str) -> dict:
    """Load the base configuration file."""
    with open(config_path, 'r') as f:
        return json.load(f)


def create_run_config(base_config: dict, distribution_file: Path, output_name: str) -> dict:
    """Create a config for a specific distribution file."""
    config = base_config.copy()
    
    # Deep copy nested dicts
    config['output'] = base_config.get('output', {}).copy()
    config['paths'] = base_config.get('paths', {}).copy()
    
    # Set distribution file
    config['paths']['distribution_json'] = str(distribution_file).replace('\\', '/')
    
    # Set output name based on distribution filename
    config['output']['name'] = output_name
    
    return config


def run_simulation(config: dict, exe_path: str, optix_include: str, cuda_include: str) -> tuple[bool, str]:
    """Run a single simulation with the given config."""
    # Write temp config
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(config, f, indent=2)
        temp_config_path = f.name
    
    try:
        # Build command
        cmd = [
            exe_path,
            '--config', temp_config_path,
            '--optix-include', optix_include,
            '--cuda-include', cuda_include
        ]
        
        # Run
        result = subprocess.run(cmd, capture_output=True, text=True)
        output = result.stdout + result.stderr
        
        return result.returncode == 0, output
    finally:
        os.unlink(temp_config_path)


def run_plotting(csv_path: str, plot_script: str, conda_env: str = 'scat_env') -> tuple[bool, str]:
    """Run the plotting script on a CSV file."""
    cmd = ['conda', 'run', '-n', conda_env, 'python', plot_script, csv_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stdout + result.stderr
    return result.returncode == 0, output


def main():
    parser = argparse.ArgumentParser(description='Batch simulate all distribution files in a directory')
    parser.add_argument('directory', help='Directory containing distribution*.json files')
    parser.add_argument('--config', '-c', default='configs/goniometer_config.json',
                        help='Base config file (default: configs/goniometer_config.json)')
    parser.add_argument('--exe', default='build/Release/virtual_goniometer.exe',
                        help='Path to executable')
    parser.add_argument('--optix-include', default='C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.1.0/include',
                        help='OptiX include path')
    parser.add_argument('--cuda-include', default='C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1/include',
                        help='CUDA include path')
    parser.add_argument('--no-plots', action='store_true', help='Skip plot generation')
    parser.add_argument('--conda-env', default='scat_env', help='Conda environment for plotting')
    parser.add_argument('--dry-run', action='store_true', help='Show what would be done without running')
    
    args = parser.parse_args()
    
    # Add CUDA to PATH
    cuda_bin = 'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1/bin/x64'
    os.environ['PATH'] = cuda_bin + os.pathsep + os.environ.get('PATH', '')
    
    # Find distribution files
    try:
        dist_files = find_distribution_files(args.directory)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    
    print(f"Found {len(dist_files)} distribution file(s) in {args.directory}:")
    for f in dist_files:
        print(f"  - {f.name}")
    print()
    
    # Load base config
    try:
        base_config = load_base_config(args.config)
    except Exception as e:
        print(f"ERROR: Failed to load config: {e}", file=sys.stderr)
        return 1
    
    # Get output directory from config
    output_dir = base_config.get('output', {}).get('output_dir', 'results')
    plot_script = base_config.get('output', {}).get('plot_script', 'scripts/plot_scattering.py')
    
    # Process each distribution file
    results = []
    for dist_file in dist_files:
        # Generate output name from filename (remove .json extension)
        output_name = dist_file.stem
        
        print(f"{'='*60}")
        print(f"Processing: {dist_file.name}")
        print(f"Output name: {output_name}")
        print(f"{'='*60}")
        
        if args.dry_run:
            print(f"  [DRY RUN] Would simulate: {dist_file}")
            print(f"  [DRY RUN] Output to: {output_dir}/{output_name}/")
            results.append((dist_file.name, True, "dry run"))
            continue
        
        # Create config for this run
        run_config = create_run_config(base_config, dist_file, output_name)
        
        # Run simulation
        print(f"  Running simulation...")
        success, output = run_simulation(
            run_config, args.exe, args.optix_include, args.cuda_include
        )
        
        if success:
            print(f"  ✓ Simulation completed")
            # Print stats from output
            for line in output.split('\n'):
                if 'Stats:' in line or 'Max intensity:' in line or 'Wrote:' in line:
                    print(f"    {line.strip()}")
        else:
            print(f"  ✗ Simulation FAILED")
            print(output)
            results.append((dist_file.name, False, "simulation failed"))
            continue
        
        # Run plotting if enabled
        if not args.no_plots:
            csv_path = f"{output_dir}/{output_name}/{output_name}.csv"
            if Path(csv_path).exists():
                print(f"  Generating plots...")
                plot_success, plot_output = run_plotting(csv_path, plot_script, args.conda_env)
                if plot_success:
                    print(f"  ✓ Plots generated")
                else:
                    print(f"  ✗ Plot generation failed")
                    print(plot_output)
            else:
                print(f"  ⚠ CSV not found, skipping plots: {csv_path}")
        
        results.append((dist_file.name, success, "completed"))
        print()
    
    # Summary
    print(f"\n{'='*60}")
    print("BATCH SUMMARY")
    print(f"{'='*60}")
    
    success_count = sum(1 for _, s, _ in results if s)
    fail_count = len(results) - success_count
    
    for name, success, status in results:
        icon = "✓" if success else "✗"
        print(f"  {icon} {name}: {status}")
    
    print(f"\nTotal: {success_count} succeeded, {fail_count} failed")
    print(f"Outputs in: {output_dir}/")
    
    return 0 if fail_count == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
