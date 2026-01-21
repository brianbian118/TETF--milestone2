import argparse
import json
import subprocess
import sys
import os
from pathlib import Path
import shutil
import tempfile
import re
from datetime import datetime

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Determine the base directory of the project (Monte Carlo Propagator)
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent  # Wave Based Multi Scale Materials root

# Executable locations (Relative to Project Root)
EXE_PATH = PROJECT_ROOT / "build/Release/virtual_goniometer.exe"
OPTIX_INCLUDE = r"C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0\include"
# Use default location or environment variable
CUDA_INCLUDE_DEFAULT = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\include"

# Default simulation input directory
DEFAULT_INPUT_DIR = WORKSPACE_ROOT / "sim_io" / "shape_distributions" / "yarn_distribution"

# Manifest filename (separate from BEM's simulation_manifest.json)
MANIFEST_FILE = "mc_simulation_manifest.json"

def get_cuda_include():
    # Try to find CUDA include path
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        return str(Path(cuda_path) / "include")
    return CUDA_INCLUDE_DEFAULT

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def save_manifest(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)

def get_manifest(output_root):
    manifest_path = output_root / MANIFEST_FILE
    if manifest_path.exists():
        return load_json(manifest_path)
    return {}

def update_manifest(output_root, key, status):
    manifest = get_manifest(output_root)
    manifest[key] = {
        "status": status,
        "timestamp": datetime.now().isoformat()
    }
    save_manifest(output_root / MANIFEST_FILE, manifest)

def is_completed(output_root, key, force=False):
    if force:
        return False
    manifest = get_manifest(output_root)
    if key in manifest:
        # Handle both old format (string) and new format (dict with status)
        entry = manifest[key]
        if isinstance(entry, str):
            return entry == "complete"
        elif isinstance(entry, dict):
            return entry.get("status") == "complete"
    return False

def run_simulation(config, output_dir, task_name):
    """
    Runs the simulation with the specified config.
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Prepare Config
    # We force output directory in the config
    config['output']['output_dir'] = str(output_dir).replace('\\', '/')
    config['output']['auto_subdir'] = False # Disable auto-subfolders, we manage structure
    config['output']['base_name'] = task_name # e.g. "bcsdf_single"
    
    # Write temp config
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(config, f, indent=2)
        temp_config_path = f.name
    
    try:
        # 2. Build Command
        exe = EXE_PATH.resolve()
        if not exe.exists():
            print(f"Error: Executable not found at {exe}")
            return False

        cmd = [
            str(exe),
            '--config', temp_config_path,
            '--optix-include', OPTIX_INCLUDE,
            '--cuda-include', get_cuda_include()
        ]
        
        print(f"Running simulation: {task_name}")
        # print(" ".join(cmd))
        
        # 3. Run
        # Stream output to console so user sees progress
        result = subprocess.run(cmd, text=True)
        
        if result.returncode != 0:
            print(f"Error running simulation {task_name} with exit code {result.returncode}")
            return False
            
        print(f"Simulation {task_name} complete.")
        return True
        
    finally:
        if os.path.exists(temp_config_path):
            os.unlink(temp_config_path)

def run_plotting(output_dir, base_name=None):
    """
    Runs the plotting script (plot_scattering.py) on CSV files in output_dir.
    Finds all CSVs in the directory (simulator auto-names based on distribution metadata).
    """
    output_path = Path(output_dir)
    
    # Find all CSV files in the output directory
    csv_candidates = list(output_path.glob("*.csv"))
    if not csv_candidates:
        print(f"No CSVs found for plotting in {output_dir}")
        return

    plot_script = PROJECT_ROOT / "scripts/plot_scattering.py"
    
    for csv_file in csv_candidates:
        print(f"Generating plots for {csv_file.name}...")
        cmd = ['conda', 'run', '-n', 'scat_env', 'python', str(plot_script), str(csv_file)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  Plot generation failed: {result.stderr[:200] if result.stderr else 'unknown error'}")

def main():
    parser = argparse.ArgumentParser(description="Simulate a full session (single, multi, plies, yarn)")
    parser.add_argument("input_dir", nargs='?', default=None, 
                        help="Path to the distribution session directory (default: Simulation Inputs/shape_distributions/yarn_distribution)")
    parser.add_argument("--force", action="store_true", help="Force re-simulation even if in manifest")
    parser.add_argument("--output-root", default=None, help="Root directory for results (default: PROJECT_ROOT/results)")
    parser.add_argument("--base-config", default=None, help="Base config to inherit settings from")
    parser.add_argument("--plots-only", action="store_true", help="Only generate plots for existing CSVs (skip simulation)")
    
    args = parser.parse_args()
    
    # Use default input directory if not specified
    if args.input_dir:
        input_path = Path(args.input_dir).resolve()
    else:
        input_path = DEFAULT_INPUT_DIR.resolve()
        
    if not input_path.exists():
        print(f"Error: Input directory {input_path} does not exist.")
        sys.exit(1)
        
    session_name = input_path.name

    # Output to the same directory as input (like BEM does)
    if args.output_root:
        out_root = Path(args.output_root)
    else:
        # Save directly into the input directory structure
        out_root = input_path

    output_session_root = out_root
    output_session_root = output_session_root.resolve()
    
    print(f"=== Starting Session: {session_name} ===")
    print(f"Input: {input_path}")
    print(f"Output: {output_session_root}")
    
    os.makedirs(output_session_root, exist_ok=True)
    
    # Load Base Config
    if args.base_config:
        base_config_path = Path(args.base_config)
    else:
        # Default to yarn_distribution_config for this input
        base_config_path = PROJECT_ROOT / "configs/yarn_distribution_config.json"
        if not base_config_path.exists():
            base_config_path = PROJECT_ROOT / "configs/goniometer_config.json"

    if not base_config_path.exists():
         print(f"Error: Base config {base_config_path} not found.")
         sys.exit(1)
    base_config = load_json(base_config_path)
    print(f"Using config: {base_config_path}")
    
    # --- SCAN TASKS ---
    tasks = []
    
    # 1. Single Fiber
    single_file = input_path / "single" / "distribution.json"
    if single_file.exists():
        tasks.append({
            "id": "single",
            "type": "single",
            "file": single_file,
            "output_sub": "single",
            "csv_name": "bcsdf_single"
        })
        
    # 2. Multi Fibers (hex19, linear21, etc.)
    multi_dir = input_path / "multi"
    if multi_dir.exists():
        for subdir in multi_dir.iterdir():
            if subdir.is_dir():
                dist_file = subdir / "distribution.json"
                if dist_file.exists():
                    bundle_name = subdir.name
                    tasks.append({
                        "id": f"multi.{bundle_name}",
                        "type": "multi",
                        "file": dist_file,
                        "output_sub": f"multi/{bundle_name}",
                        "csv_name": f"bcsdf_multi_{bundle_name}"
                    })
    
    # 3. Plies
    ply_dir = input_path / "ply"
    if ply_dir.exists():
        for subdir in sorted(ply_dir.iterdir()):
            if subdir.is_dir() and subdir.name.startswith("ply"):
                dist_file = subdir / "distribution.json"
                if dist_file.exists():
                    ply_name = subdir.name
                    tasks.append({
                        "id": f"ply.{ply_name}",
                        "type": "multi",
                        "file": dist_file,
                        "output_sub": f"ply/{ply_name}",
                        "csv_name": f"bcsdf_{ply_name}"
                    })
        
    # 4. Yarn
    yarn_file = input_path / "yarn" / "distribution.json"
    if yarn_file.exists():
        tasks.append({
            "id": "yarn",
            "type": "multi",
            "file": yarn_file,
            "output_sub": "yarn",
            "csv_name": "bcsdf_yarn"
        })
        
    print(f"Found {len(tasks)} simulation tasks.")
    
    # --- PLOTS-ONLY MODE ---
    if args.plots_only:
        print("\n=== PLOTS-ONLY MODE ===")
        # Find all directories with CSVs and generate plots
        csv_count = 0
        for csv_file in output_session_root.rglob("*.csv"):
            csv_dir = csv_file.parent
            plots_dir = csv_dir / "plots"
            if not plots_dir.exists() or args.force:
                print(f"Generating plots for: {csv_file.relative_to(output_session_root)}")
                run_plotting(csv_dir)
                csv_count += 1
            else:
                print(f"[SKIP] Plots exist for: {csv_file.relative_to(output_session_root)}")
        print(f"\n=== Generated plots for {csv_count} CSVs ===")
        return
    
    # --- EXECUTE TASKS ---
    for task in tasks:
        task_id = task['id']
        
        if is_completed(output_session_root, task_id, args.force):
            print(f"[SKIP] {task_id} already complete.")
            continue
            
        print(f"\n[RUN] Processing {task_id}...")
        
        # Prepare Config
        task_config = base_config.copy()
        
        # Setup paths - single file comes from single directory
        single_dist_file = input_path / "single" / "distribution.json"
        if single_dist_file.exists():
            task_config['paths']['distribution_single_json'] = str(single_dist_file).replace('\\', '/')
        else:
             # Fallback to task file if single doesn't exist
             task_config['paths']['distribution_single_json'] = str(task['file']).replace('\\', '/')

        if task['type'] == 'single':
            task_config['paths']['sim_multi'] = False
        else:
            task_config['paths']['sim_multi'] = True
            task_config['paths']['distribution_multi_json'] = str(task['file']).replace('\\', '/')
            
        # Run - pass base directory only, C++ code creates subdirectories
        # C++ creates: base_dir/single/mc_out/, base_dir/multi/*/mc_out/, base_dir/ply/*/mc_out/, base_dir/yarn/mc_out/
        success = run_simulation(task_config, output_session_root, task['csv_name'])
        
        if success:
            # Find the actual output directory created by C++ (it adds subdirectories)
            csv_search_dir = output_session_root / task['output_sub'] / 'mc_out'
            if csv_search_dir.exists():
                run_plotting(csv_search_dir, task['csv_name'])
            update_manifest(output_session_root, task_id, "complete")
        else:
            print(f"[FAIL] Task {task_id} failed.")

if __name__ == "__main__":
    main()
