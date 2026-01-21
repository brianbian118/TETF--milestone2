"""
Convert existing CSV BCSDF files to HDF5 format for faster I/O and smaller file sizes.

This utility script:
1. Finds all bcsdf.csv files in the BEM data directory
2. Converts them to HDF5 format with compression
3. Validates the conversion
4. Optionally removes the original CSV files

Usage:
    python convert_csv_to_hdf5.py                    # Convert all, keep CSVs
    python convert_csv_to_hdf5.py --remove-csv       # Convert all, remove CSVs after validation
    python convert_csv_to_hdf5.py --path <dir>       # Convert specific directory
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from pathlib import Path

try:
    import h5py
    HAS_HDF5 = True
except ImportError:
    print("ERROR: h5py not installed. Install with: pip install h5py")
    sys.exit(1)

SCRIPT_DIR = Path(__file__).parent.resolve()


def convert_csv_to_hdf5(csv_path: Path, remove_csv: bool = False):
    """
    Convert a single CSV file to HDF5 format.
    
    Args:
        csv_path: Path to CSV file
        remove_csv: If True, remove CSV after successful conversion
        
    Returns:
        (h5_path, csv_size, h5_size) or None if failed
    """
    if not csv_path.exists():
        print(f"  ERROR: File not found: {csv_path}")
        return None
    
    # Determine output path
    h5_path = csv_path.with_suffix('.h5')
    
    # Skip if already exists
    if h5_path.exists():
        print(f"  SKIP: {h5_path.name} already exists")
        return None
    
    print(f"\n  Converting: {csv_path.name}")
    csv_size = csv_path.stat().st_size / 1e6  # MB
    print(f"    CSV size: {csv_size:.1f} MB")
    
    try:
        # Load CSV (chunked for large files)
        print(f"    Loading CSV...")
        csv_size_bytes = csv_path.stat().st_size
        
        # Determine chunk size based on file size
        if csv_size_bytes > 100_000_000:  # > 100 MB
            chunksize = 100_000
            print(f"    Using chunked reading (large file)...")
            
            # Read first chunk to get structure
            df_iterator = pd.read_csv(csv_path, chunksize=chunksize)
            first_chunk = next(df_iterator)
            
            # Create HDF5 file and write first chunk
            with h5py.File(h5_path, 'w') as hf:
                # Determine data types and shapes
                dtypes = first_chunk.dtypes
                n_cols = len(first_chunk.columns)
                
                # Create extendable datasets
                for col in first_chunk.columns:
                    dtype = first_chunk[col].dtype
                    if dtype == 'object':
                        dtype = h5py.string_dtype()
                    
                    hf.create_dataset(
                        col, 
                        data=first_chunk[col].values,
                        maxshape=(None,),
                        chunks=True,
                        compression='gzip',
                        compression_opts=4,
                        shuffle=True
                    )
                
                # Append remaining chunks
                row_count = len(first_chunk)
                chunk_num = 1
                for chunk in df_iterator:
                    chunk_num += 1
                    if chunk_num % 10 == 0:
                        print(f"      Chunk {chunk_num}, rows: {row_count:,}")
                    
                    for col in chunk.columns:
                        dset = hf[col]
                        current_size = dset.shape[0]
                        new_size = current_size + len(chunk)
                        dset.resize((new_size,))
                        dset[current_size:new_size] = chunk[col].values
                    
                    row_count += len(chunk)
                
                # Add metadata
                hf.attrs['total_rows'] = row_count
                hf.attrs['columns'] = list(first_chunk.columns)
                print(f"    Total rows: {row_count:,}")
        
        else:
            # Small file - load all at once
            df = pd.read_csv(csv_path)
            n_rows = len(df)
            print(f"    Rows: {n_rows:,}")
            
            # Write to HDF5
            print(f"    Writing HDF5...")
            with h5py.File(h5_path, 'w') as hf:
                for col in df.columns:
                    data = df[col].values
                    
                    # Handle object dtype (strings)
                    if data.dtype == 'object':
                        data = data.astype(str)
                        dtype = h5py.string_dtype()
                    else:
                        dtype = data.dtype
                    
                    hf.create_dataset(
                        col,
                        data=data,
                        compression='gzip',
                        compression_opts=4,
                        chunks=True,
                        shuffle=True
                    )
                
                # Add metadata
                hf.attrs['total_rows'] = n_rows
                hf.attrs['columns'] = list(df.columns)
        
        # Check file size
        h5_size = h5_path.stat().st_size / 1e6  # MB
        compression_ratio = (1 - h5_size / csv_size) * 100
        print(f"    HDF5 size: {h5_size:.1f} MB ({compression_ratio:.1f}% smaller)")
        
        # Validate by reading back
        print(f"    Validating...")
        with h5py.File(h5_path, 'r') as hf:
            n_rows_h5 = hf.attrs['total_rows']
            n_cols_h5 = len(hf.keys())
            print(f"    Validated: {n_rows_h5:,} rows, {n_cols_h5} columns")
        
        # Remove CSV if requested
        if remove_csv:
            print(f"    Removing CSV...")
            csv_path.unlink()
            print(f"    ✓ Removed {csv_path.name}")
        
        print(f"    ✓ SUCCESS")
        return (h5_path, csv_size, h5_size)
        
    except Exception as e:
        print(f"    ✗ ERROR: {type(e).__name__}: {e}")
        # Remove incomplete HDF5 file
        if h5_path.exists():
            h5_path.unlink()
        return None


def find_csv_files(root_dir: Path):
    """Find all bcsdf.csv files in directory tree."""
    csv_files = []
    
    # Look for bcsdf.csv files
    for csv_path in root_dir.rglob('bcsdf.csv'):
        csv_files.append(csv_path)
    
    # Also look for legacy names
    for pattern in ['bcsdf_*.csv', 'fiber_bsdf_*.csv']:
        for csv_path in root_dir.rglob(pattern):
            csv_files.append(csv_path)
    
    return sorted(set(csv_files))


def main():
    parser = argparse.ArgumentParser(
        description='Convert CSV BCSDF files to HDF5 format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        '--path', '-p',
        type=str,
        default=None,
        help='Specific directory to convert (default: all data directories)'
    )
    parser.add_argument(
        '--remove-csv',
        action='store_true',
        help='Remove CSV files after successful conversion'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='List files that would be converted without actually converting'
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print("CSV to HDF5 Converter")
    print("="*70)
    
    # Determine search path
    if args.path:
        root_dir = Path(args.path).resolve()
        if not root_dir.exists():
            print(f"ERROR: Path not found: {root_dir}")
            return 1
    else:
        root_dir = SCRIPT_DIR / "data"
        if not root_dir.exists():
            print(f"No data directory found at {root_dir}")
            print("Use --path to specify a directory")
            return 1
    
    print(f"\nSearching: {root_dir}")
    
    # Find all CSV files
    csv_files = find_csv_files(root_dir)
    
    if not csv_files:
        print("\nNo CSV files found.")
        return 0
    
    print(f"\nFound {len(csv_files)} CSV file(s):")
    total_csv_size = 0
    for csv_path in csv_files:
        rel_path = csv_path.relative_to(root_dir)
        size_mb = csv_path.stat().st_size / 1e6
        total_csv_size += size_mb
        print(f"  {rel_path} ({size_mb:.1f} MB)")
    
    print(f"\nTotal CSV size: {total_csv_size:.1f} MB")
    
    if args.dry_run:
        print("\n[DRY RUN] No files converted.")
        return 0
    
    # Confirm if removing CSVs
    if args.remove_csv:
        print("\n⚠️  WARNING: CSV files will be DELETED after conversion!")
        response = input("Continue? [y/N]: ")
        if response.lower() != 'y':
            print("Cancelled.")
            return 0
    
    # Convert each file
    print("\n" + "="*70)
    print("Converting...")
    print("="*70)
    
    results = []
    for csv_path in csv_files:
        result = convert_csv_to_hdf5(csv_path, remove_csv=args.remove_csv)
        if result:
            results.append(result)
    
    # Summary
    print("\n" + "="*70)
    print("Summary")
    print("="*70)
    
    if results:
        total_h5_size = sum(r[2] for r in results)
        total_csv_size_converted = sum(r[1] for r in results)
        
        print(f"\nSuccessfully converted: {len(results)} file(s)")
        print(f"CSV size:  {total_csv_size_converted:.1f} MB")
        print(f"HDF5 size: {total_h5_size:.1f} MB")
        
        if total_csv_size_converted > 0:
            savings = (1 - total_h5_size / total_csv_size_converted) * 100
            saved_mb = total_csv_size_converted - total_h5_size
            print(f"Saved:     {saved_mb:.1f} MB ({savings:.1f}% reduction)")
        
        if args.remove_csv:
            print(f"\n✓ Removed {len(results)} CSV file(s)")
    else:
        print("\nNo files converted (all may already exist as HDF5)")
    
    failed = len(csv_files) - len(results)
    if failed > 0:
        print(f"\n⚠️  {failed} file(s) failed or skipped")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
