"""
Plot azimuthal and longitudinal scattering PDFs from virtual goniometer output.

Angle Convention (matches BEM):
- Fiber axis is along Z
- θ (theta) = polar angle measured FROM the XY plane (cross-section plane)
    - θ = 0°  → perpendicular to fiber axis (normal incidence, in XY plane)
    - θ = 90° → parallel to fiber axis (grazing along +Z)
    - θ = -90° → parallel to fiber axis (grazing along -Z)
- φ (phi) = azimuthal angle IN the XY plane, measured from +X toward +Y

For normal incidence (θᵢ = 0°), scattered light concentrates near θₒ = 0°.
For grazing incidence (θᵢ = 90°), scattered light spreads along the fiber direction.

Generates separate plots for each combination of:
- Wavelength
- Incident theta angle (θᵢ)
- Incident phi angle (φᵢ)

Usage:
    python scripts/plot_scattering.py results/bcsdf_ray.csv
    python scripts/plot_scattering.py results/bcsdf_ray.csv --output-dir results/plots
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import shutil


def load_data(csv_path: str) -> pd.DataFrame:
    """Load and validate the scattering data."""
    df = pd.read_csv(csv_path)
    required_cols = ['wavelength_nm', 'theta_i_deg', 'phi_i_deg', 'theta_o_deg', 'phi_o_deg', 'intensity']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df


def clear_plots_directory(output_dir: Path):
    """Remove all existing plots in the output directory."""
    if output_dir.exists():
        # Remove all subdirectories and files
        for item in output_dir.iterdir():
            try:
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
            except PermissionError:
                print(f"Warning: Could not remove {item} (file in use), skipping...")
        print(f"Cleared existing plots in: {output_dir}")


def plot_azimuthal_pdf(df: pd.DataFrame, theta_i: float, phi_i: float, 
                       wavelength: float, ax=None) -> plt.Axes:
    """
    Plot azimuthal scattering PDF: intensity vs phi_o (summed over theta_o and alpha).
    """
    mask = (df['theta_i_deg'] == theta_i) & (df['phi_i_deg'] == phi_i) & (df['wavelength_nm'] == wavelength)
    subset = df[mask]
    
    if subset.empty:
        return ax
    
    # Sum intensity over theta_o (and alpha_deg if present) for each phi_o
    azimuthal = subset.groupby('phi_o_deg')['intensity'].sum().reset_index()
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    
    ax.plot(azimuthal['phi_o_deg'], azimuthal['intensity'], 'b-', linewidth=1.5)
    ax.fill_between(azimuthal['phi_o_deg'], 0, azimuthal['intensity'], alpha=0.3)
    ax.set_xlabel('Azimuthal Angle φₒ (deg)', fontsize=11)
    ax.set_ylabel('Intensity (summed over θₒ)', fontsize=11)
    ax.set_xlim(0, 360)
    ax.set_xticks(np.arange(0, 361, 45))
    ax.grid(True, alpha=0.3)
    ax.set_title(f'Azimuthal Scattering PDF\nλ={wavelength:.0f}nm, θᵢ={theta_i}°, φᵢ={phi_i}°', fontsize=12)
    
    return ax


def plot_longitudinal_pdf(df: pd.DataFrame, theta_i: float, phi_i: float,
                          wavelength: float, ax=None) -> plt.Axes:
    """
    Plot longitudinal (polar) scattering PDF: intensity vs theta_o (summed over phi_o and alpha).
    """
    mask = (df['theta_i_deg'] == theta_i) & (df['phi_i_deg'] == phi_i) & (df['wavelength_nm'] == wavelength)
    subset = df[mask]
    
    if subset.empty:
        return ax
    
    # Sum intensity over phi_o (and alpha_deg if present) for each theta_o
    longitudinal = subset.groupby('theta_o_deg')['intensity'].sum().reset_index()
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    
    ax.plot(longitudinal['theta_o_deg'], longitudinal['intensity'], 'r-', linewidth=1.5)
    ax.fill_between(longitudinal['theta_o_deg'], 0, longitudinal['intensity'], alpha=0.3, color='red')
    ax.set_xlabel('Polar Angle θₒ (deg)', fontsize=11)
    ax.set_ylabel('Intensity (summed over φₒ)', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_title(f'Longitudinal Scattering PDF\nλ={wavelength:.0f}nm, θᵢ={theta_i}°, φᵢ={phi_i}°', fontsize=12)
    
    return ax


def plot_polar_scattering(df: pd.DataFrame, theta_i: float, phi_i: float,
                          wavelength: float, ax=None) -> plt.Axes:
    """
    Plot polar diagram of scattering in the phi_o plane (summed over alpha).
    """
    mask = (df['theta_i_deg'] == theta_i) & (df['phi_i_deg'] == phi_i) & (df['wavelength_nm'] == wavelength)
    subset = df[mask]
    
    if subset.empty:
        return ax
    
    # Sum over theta_o (and alpha_deg if present) for each phi_o
    azimuthal = subset.groupby('phi_o_deg')['intensity'].sum().reset_index()
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={'projection': 'polar'})
    
    phi_rad = np.deg2rad(azimuthal['phi_o_deg'])
    intensity = azimuthal['intensity']
    
    # Close the polar plot
    phi_rad = np.append(phi_rad, phi_rad.iloc[0])
    intensity = np.append(intensity, intensity.iloc[0])
    
    ax.plot(phi_rad, intensity, 'b-', linewidth=1.5)
    ax.fill(phi_rad, intensity, alpha=0.3)
    ax.set_theta_zero_location('E')
    ax.set_theta_direction(1)
    ax.set_title(f'Azimuthal Scattering\nλ={wavelength:.0f}nm, θᵢ={theta_i}°, φᵢ={phi_i}°', fontsize=12, pad=20)
    
    return ax


def plot_2d_heatmap(df: pd.DataFrame, theta_i: float, phi_i: float,
                    wavelength: float, ax=None) -> plt.Axes:
    """
    Plot 2D heatmap of scattering: theta_o vs phi_o (summed over alpha).
    """
    mask = (df['theta_i_deg'] == theta_i) & (df['phi_i_deg'] == phi_i) & (df['wavelength_nm'] == wavelength)
    subset = df[mask]
    
    if subset.empty:
        return ax
    
    # Aggregate over alpha_deg if present (sum intensities for same theta_o, phi_o)
    subset_agg = subset.groupby(['theta_o_deg', 'phi_o_deg'])['intensity'].sum().reset_index()
    
    # Pivot to 2D grid
    heatmap = subset_agg.pivot(index='theta_o_deg', columns='phi_o_deg', values='intensity')
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    im = ax.imshow(heatmap.values, aspect='auto', origin='lower',
                   extent=[heatmap.columns.min(), heatmap.columns.max(),
                          heatmap.index.min(), heatmap.index.max()],
                   cmap='hot')
    plt.colorbar(im, ax=ax, label='Intensity')
    ax.set_xlabel('Azimuthal Angle φₒ (deg)', fontsize=11)
    ax.set_ylabel('Polar Angle θₒ (deg)', fontsize=11)
    ax.set_title(f'Scattering Distribution\nλ={wavelength:.0f}nm, θᵢ={theta_i}°, φᵢ={phi_i}°', fontsize=12)
    
    return ax


def generate_all_plots(csv_path: str, output_dir: str = None):
    """Generate scattering plots for each wavelength and incident angle combination."""
    df = load_data(csv_path)
    
    # Default: save plots in same directory as CSV, under 'plots' subfolder
    if output_dir is None:
        output_dir = Path(csv_path).parent / 'plots'
    output_dir = Path(output_dir)
    
    # Clear existing plots before generating new ones
    clear_plots_directory(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get unique combinations, filtering out NaN values
    wavelengths = sorted(df['wavelength_nm'].dropna().unique())
    incident_angles = df[['theta_i_deg', 'phi_i_deg']].drop_duplicates()
    incident_angles = incident_angles.dropna()  # Remove rows with NaN
    
    total_combos = len(wavelengths) * len(incident_angles)
    print(f"Wavelengths: {len(wavelengths)} ({wavelengths[0]:.0f}-{wavelengths[-1]:.0f} nm)")
    print(f"Incident angles: {len(incident_angles)} combinations")
    print(f"Total plots to generate: {total_combos} x 4 = {total_combos * 4}")
    print(f"Output directory: {output_dir}")
    
    plot_count = 0
    
    for _, angle_row in incident_angles.iterrows():
        theta_i = angle_row['theta_i_deg']
        phi_i = angle_row['phi_i_deg']
        
        # Create subdirectory for this incident angle
        angle_dir = output_dir / f'thetai{theta_i:.0f}_phii{phi_i:.0f}'
        angle_dir.mkdir(exist_ok=True)
        
        print(f"\nIncident: θᵢ={theta_i}°, φᵢ={phi_i}°")
        
        for wl in wavelengths:
            # Create subdirectory for this wavelength
            wl_dir = angle_dir / f'lambda{wl:.0f}nm'
            wl_dir.mkdir(exist_ok=True)
            
            # Generate 4-panel combined figure
            fig = plt.figure(figsize=(14, 10))
            
            ax1 = fig.add_subplot(2, 2, 1)
            plot_azimuthal_pdf(df, theta_i, phi_i, wl, ax=ax1)
            
            ax2 = fig.add_subplot(2, 2, 2)
            plot_longitudinal_pdf(df, theta_i, phi_i, wl, ax=ax2)
            
            ax3 = fig.add_subplot(2, 2, 3, projection='polar')
            plot_polar_scattering(df, theta_i, phi_i, wl, ax=ax3)
            
            ax4 = fig.add_subplot(2, 2, 4)
            plot_2d_heatmap(df, theta_i, phi_i, wl, ax=ax4)
            
            fig.suptitle(f'Scattering Analysis: λ={wl:.0f}nm, θᵢ={theta_i}°, φᵢ={phi_i}°', 
                        fontsize=14, fontweight='bold')
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            
            # Save combined figure
            fig.savefig(wl_dir / 'combined.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            # Save individual plots
            fig, ax = plt.subplots(figsize=(10, 6))
            plot_azimuthal_pdf(df, theta_i, phi_i, wl, ax=ax)
            fig.savefig(wl_dir / 'azimuthal_pdf.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            plot_longitudinal_pdf(df, theta_i, phi_i, wl, ax=ax)
            fig.savefig(wl_dir / 'longitudinal_pdf.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'projection': 'polar'})
            plot_polar_scattering(df, theta_i, phi_i, wl, ax=ax)
            fig.savefig(wl_dir / 'polar_scattering.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            fig, ax = plt.subplots(figsize=(12, 7))
            plot_2d_heatmap(df, theta_i, phi_i, wl, ax=ax)
            fig.savefig(wl_dir / 'heatmap_2d.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            plot_count += 1
        
        print(f"  Generated {len(wavelengths)} wavelength directories in {angle_dir.name}/")
    
    # Generate summary plots showing all wavelengths together for each incident angle
    summary_dir = output_dir / 'summary'
    summary_dir.mkdir(exist_ok=True)
    
    for _, angle_row in incident_angles.iterrows():
        theta_i = angle_row['theta_i_deg']
        phi_i = angle_row['phi_i_deg']
        
        angle_suffix = f'thetai{theta_i:.0f}_phii{phi_i:.0f}'
        
        # Wavelength comparison - longitudinal
        fig, ax = plt.subplots(figsize=(12, 7))
        colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(wavelengths)))
        for i, wl in enumerate(wavelengths):
            mask = (df['theta_i_deg'] == theta_i) & (df['phi_i_deg'] == phi_i) & (df['wavelength_nm'] == wl)
            subset = df[mask].groupby('theta_o_deg')['intensity'].sum().reset_index()
            ax.plot(subset['theta_o_deg'], subset['intensity'], color=colors[i], 
                   label=f'{wl:.0f}nm', linewidth=1.5)
        ax.set_xlabel('Polar Angle θₒ (deg)', fontsize=11)
        ax.set_ylabel('Intensity (summed over φₒ)', fontsize=11)
        ax.set_title(f'Longitudinal Scattering - All Wavelengths\nθᵢ={theta_i}°, φᵢ={phi_i}°', fontsize=12)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(summary_dir / f'longitudinal_all_wavelengths_{angle_suffix}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        # Wavelength comparison - azimuthal
        fig, ax = plt.subplots(figsize=(12, 7))
        for i, wl in enumerate(wavelengths):
            mask = (df['theta_i_deg'] == theta_i) & (df['phi_i_deg'] == phi_i) & (df['wavelength_nm'] == wl)
            subset = df[mask].groupby('phi_o_deg')['intensity'].sum().reset_index()
            ax.plot(subset['phi_o_deg'], subset['intensity'], color=colors[i], 
                   label=f'{wl:.0f}nm', linewidth=1.5)
        ax.set_xlabel('Azimuthal Angle φₒ (deg)', fontsize=11)
        ax.set_ylabel('Intensity (summed over θₒ)', fontsize=11)
        ax.set_xlim(0, 360)
        ax.set_xticks(np.arange(0, 361, 45))
        ax.set_title(f'Azimuthal Scattering - All Wavelengths\nθᵢ={theta_i}°, φᵢ={phi_i}°', fontsize=12)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(summary_dir / f'azimuthal_all_wavelengths_{angle_suffix}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        # Wavelength comparison - polar plot
        fig, ax = plt.subplots(figsize=(9, 9), subplot_kw={'projection': 'polar'})
        for i, wl in enumerate(wavelengths):
            mask = (df['theta_i_deg'] == theta_i) & (df['phi_i_deg'] == phi_i) & (df['wavelength_nm'] == wl)
            subset = df[mask].groupby('phi_o_deg')['intensity'].sum().reset_index()
            if subset.empty or len(subset) < 2:
                continue
            phi_rad = np.deg2rad(subset['phi_o_deg'])
            intensity = subset['intensity']
            # Close the polar plot
            phi_rad = np.append(phi_rad, phi_rad.iloc[0])
            intensity = np.append(intensity, intensity.iloc[0])
            ax.plot(phi_rad, intensity, color=colors[i], label=f'{wl:.0f}nm', linewidth=1.5)
        ax.set_theta_zero_location('E')
        ax.set_theta_direction(1)
        ax.set_title(f'Azimuthal Scattering - All Wavelengths\nθᵢ={theta_i}°, φᵢ={phi_i}°', fontsize=12, pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
        plt.tight_layout()
        fig.savefig(summary_dir / f'polar_all_wavelengths_{angle_suffix}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
    
    # Generate polarization comparison plots if multiple alpha values exist
    if 'alpha_deg' in df.columns:
        alphas = sorted(df['alpha_deg'].unique())
        if len(alphas) > 1:
            print(f"\n  Generating polarization comparison plots for α = {alphas}...")
            
            for _, angle_row in incident_angles.iterrows():
                theta_i = angle_row['theta_i_deg']
                phi_i = angle_row['phi_i_deg']
                angle_suffix = f'thetai{theta_i:.0f}_phii{phi_i:.0f}'
                
                for wl in wavelengths:
                    # Polarization comparison - longitudinal
                    fig, ax = plt.subplots(figsize=(10, 6))
                    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']  # Blue, orange, green, red
                    linestyles = ['-', '--', '-.', ':']
                    
                    for i, alpha in enumerate(alphas):
                        mask = (df['theta_i_deg'] == theta_i) & (df['phi_i_deg'] == phi_i) & \
                               (df['wavelength_nm'] == wl) & (df['alpha_deg'] == alpha)
                        subset = df[mask].groupby('theta_o_deg')['intensity'].sum().reset_index()
                        label = f'α={alpha:.0f}°' if alpha == 0 else f'α={alpha:.0f}° (p-pol)' if alpha == 90 else f'α={alpha:.0f}°'
                        if alpha == 0:
                            label = 'α=0° (s-pol)'
                        ax.plot(subset['theta_o_deg'], subset['intensity'], 
                               color=colors[i % len(colors)], linestyle=linestyles[i % len(linestyles)],
                               label=label, linewidth=2)
                    
                    ax.set_xlabel('Polar Angle θₒ (deg)', fontsize=11)
                    ax.set_ylabel('Intensity (summed over φₒ)', fontsize=11)
                    ax.set_title(f'Polarization Comparison - Longitudinal\nλ={wl:.0f}nm, θᵢ={theta_i}°, φᵢ={phi_i}°', fontsize=12)
                    ax.legend(loc='best', fontsize=11)
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    fig.savefig(summary_dir / f'polarization_longitudinal_wl{wl:.0f}_{angle_suffix}.png', dpi=150, bbox_inches='tight')
                    plt.close(fig)
                    
                    # Polarization comparison - azimuthal
                    fig, ax = plt.subplots(figsize=(10, 6))
                    for i, alpha in enumerate(alphas):
                        mask = (df['theta_i_deg'] == theta_i) & (df['phi_i_deg'] == phi_i) & \
                               (df['wavelength_nm'] == wl) & (df['alpha_deg'] == alpha)
                        subset = df[mask].groupby('phi_o_deg')['intensity'].sum().reset_index()
                        label = 'α=0° (s-pol)' if alpha == 0 else f'α={alpha:.0f}° (p-pol)' if alpha == 90 else f'α={alpha:.0f}°'
                        ax.plot(subset['phi_o_deg'], subset['intensity'], 
                               color=colors[i % len(colors)], linestyle=linestyles[i % len(linestyles)],
                               label=label, linewidth=2)
                    
                    ax.set_xlabel('Azimuthal Angle φₒ (deg)', fontsize=11)
                    ax.set_ylabel('Intensity (summed over θₒ)', fontsize=11)
                    ax.set_xlim(0, 360)
                    ax.set_xticks(np.arange(0, 361, 45))
                    ax.set_title(f'Polarization Comparison - Azimuthal\nλ={wl:.0f}nm, θᵢ={theta_i}°, φᵢ={phi_i}°', fontsize=12)
                    ax.legend(loc='best', fontsize=11)
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    fig.savefig(summary_dir / f'polarization_azimuthal_wl{wl:.0f}_{angle_suffix}.png', dpi=150, bbox_inches='tight')
                    plt.close(fig)
    
    print(f"\n✓ Summary plots saved to: {summary_dir}")

    print(f"\n✓ Generated {plot_count} plot sets ({plot_count * 5} files)")
    print(f"✓ Output directory: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Plot scattering distributions from goniometer output')
    parser.add_argument('csv_file', help='Path to bcsdf_ray.csv output file')
    parser.add_argument('--output-dir', '-o', help='Output directory for plots (default: <csv_dir>/plots)')
    args = parser.parse_args()
    
    generate_all_plots(args.csv_file, args.output_dir)


if __name__ == '__main__':
    main()
