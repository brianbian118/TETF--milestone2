"""
Batch plot generator for MC simulation results.
Generates scattering plots for all CSV files in the results directory.

Usage:
    python scripts/batch_plot.py
    python scripts/batch_plot.py --results-dir results/yarn_distribution
"""

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent


def main():
    parser = argparse.ArgumentParser(description='Generate plots for all simulation CSVs')
    parser.add_argument('--results-dir', '-r', default='results/yarn_distribution',
                        help='Results directory containing CSVs')
    parser.add_argument('--plot-script', default='scripts/plot_scattering.py',
                        help='Plot script path')
    args = parser.parse_args()
    
    results_dir = PROJECT_ROOT / args.results_dir
    plot_script = PROJECT_ROOT / args.plot_script
    
    if not results_dir.exists():
        print(f"Error: Results directory not found: {results_dir}")
        return 1
        
    # Find all CSV files
    csv_files = list(results_dir.rglob("*.csv"))
    
    if not csv_files:
        print(f"No CSV files found in {results_dir}")
        return 1
    
    print(f"Found {len(csv_files)} CSV files to plot")
    print(f"Results dir: {results_dir}")
    print(f"Plot script: {plot_script}")
    print()
    
    success_count = 0
    fail_count = 0
    
    for i, csv_file in enumerate(csv_files, 1):
        pct = int((i / len(csv_files)) * 100)
        rel_path = csv_file.relative_to(results_dir)
        print(f"[{i}/{len(csv_files)}] ({pct}%) {rel_path}", end=" ", flush=True)
        
        try:
            result = subprocess.run(
                [sys.executable, str(plot_script), str(csv_file)],
                capture_output=True,
                text=True,
                timeout=300  # 5 minute timeout per file
            )
            
            if result.returncode == 0:
                print("✓")
                success_count += 1
            else:
                print("✗")
                print(f"  Error: {result.stderr[:200] if result.stderr else 'Unknown error'}")
                fail_count += 1
                
        except subprocess.TimeoutExpired:
            print("✗ (timeout)")
            fail_count += 1
        except Exception as e:
            print(f"✗ ({e})")
            fail_count += 1
    
    print()
    print("=" * 50)
    print(f"Completed: {success_count} succeeded, {fail_count} failed")
    print(f"Total plots directory: {results_dir}")
    
    return 0 if fail_count == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
