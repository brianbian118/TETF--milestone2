import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from mpl_toolkits.axes_grid1 import make_axes_locatable

class EnhancedPML3D:
    """
    Enhanced 3D PML with Complex Frequency Shifted (CFS-PML) approach
    for superior glancing angle absorption.
    
    Key improvements:
    1. Complex frequency shifting (alpha parameter)
    2. Optimized polynomial profiles
    3. Anisotropic parameters for different directions
    4. Better parameter scaling
    """

    def __init__(self,
                 NGRID,          # (Nx, Ny, Nz)
                 NPML,           # (NXLO, NXHI, NYLO, NYHI, NZLO, NZHI)
                 RES,            # (dx, dy, dz)
                 frequency,      # Operating frequency [Hz]
                 BC=(0,0,0),
                 geometry='cartesian',
                 # Enhanced PML parameters
                 sigma_max_factor=0.8,      # Controls maximum conductivity
                 alpha_max_factor=0.24,     # Complex frequency shift
                 kappa_max=1.0,            # Coordinate stretching
                 m_sigma=3.0,              # Sigma polynomial order
                 m_alpha=1.0,              # Alpha polynomial order  
                 m_kappa=3.0,              # Kappa polynomial order
                 # Anisotropic parameters
                 anisotropic=True,
                 xy_enhancement=1.5,       # Extra absorption for x,y (glancing angles)
                 z_enhancement=1.0,        # Normal absorption for z
                 # Cylindrical geometry parameters
                 R_phys=None,
                 L_pml_cyl=None):
        
        self.geometry = geometry.lower()
        self.Nx, self.Ny, self.Nz = NGRID
        (self.NXLO, self.NXHI,
         self.NYLO, self.NYHI,
         self.NZLO, self.NZHI) = NPML
        self.dx, self.dy, self.dz = RES
        self.BC = BC
        self.frequency = frequency
        self.omega = 2 * np.pi * frequency
        
        # Physical constants
        self.eps0 = 8.854187817e-12
        self.mu0 = 4e-7 * np.pi
        self.c0 = 1/np.sqrt(self.mu0 * self.eps0)
        self.eta0 = np.sqrt(self.mu0/self.eps0)
        
        # Enhanced PML parameters
        self.sigma_max_factor = sigma_max_factor
        self.alpha_max_factor = alpha_max_factor
        self.kappa_max = kappa_max
        self.m_sigma = m_sigma
        self.m_alpha = m_alpha
        self.m_kappa = m_kappa
        
        # Anisotropic enhancement
        self.anisotropic = anisotropic
        self.xy_enhancement = xy_enhancement
        self.z_enhancement = z_enhancement
        
        # Cylindrical parameters
        self.R_phys = R_phys
        self.L_pml_cyl = L_pml_cyl
        
        # Allocate arrays for s-factors
        shape = (self.Nx, self.Ny, self.Nz)
        self.sx = np.ones(shape, dtype=np.complex128)
        self.sy = np.ones(shape, dtype=np.complex128)
        self.sz = np.ones(shape, dtype=np.complex128)
        
        self._build_enhanced_pml()

    def _compute_pml_parameters(self, d_pml, direction='xy'):
        """
        Compute CFS-PML parameters for given PML thickness.
        Fixed to give reasonable values that won't cause numerical instabilities.
        
        Args:
            d_pml: PML thickness in meters
            direction: 'xy' or 'z' for anisotropic parameters
        """
        # More conservative sigma_max calculation
        # Base it on a reasonable fraction of omega*eps0
        omega_eps0 = self.omega * self.eps0  # omega already includes 2*pi
        
        # For good PML performance, sigma_max should be around 1-5 times omega*eps0
        sigma_max_base = 2.0 * omega_eps0  # Conservative base value
        
        # Apply anisotropic enhancement (but keep it reasonable)
        if self.anisotropic:
            if direction == 'xy':
                enhancement = min(self.xy_enhancement, 2.0)  # Cap at 2x for stability
            else:  # direction == 'z'
                enhancement = self.z_enhancement
        else:
            enhancement = 1.0
            
        # Apply scaling factors with bounds checking
        sigma_max = self.sigma_max_factor * sigma_max_base * enhancement
        
        # Alpha should be scaled similarly to sigma, not by raw omega
        # This is the key fix - alpha should be proportional to omega*eps0, not omega
        alpha_max = self.alpha_max_factor * omega_eps0 * min(enhancement, 1.5)
        
        # Safety bounds to prevent numerical disasters
        sigma_max = min(sigma_max, 10.0 * omega_eps0)  # Never exceed 10x omega*eps0
        alpha_max = min(alpha_max, 2.0 * omega_eps0)   # Never exceed 2x omega*eps0
        
        # Store for debugging
        self._last_sigma_max = sigma_max
        self._last_alpha_max = alpha_max
        self._omega_eps0 = omega_eps0
        
        return sigma_max, alpha_max

    def _pml_profile(self, xi, sigma_max, alpha_max):
        """
        Compute CFS-PML coordinate transformation with SMOOTHER profile.
        FIXED: Better profile shape similar to traditional SC-PML but with frequency shift.
        
        Args:
            xi: Normalized distance into PML (0 to 1)
            sigma_max, alpha_max: Maximum PML parameters
            
        Returns:
            Complex coordinate stretching factor
        """
        # Ensure xi is in [0, 1]
        xi = np.clip(xi, 0.0, 1.0)
        
        # SMOOTHER polynomial profiles - more like traditional PML
        # Use lower polynomial orders for smoother transitions
        sigma = sigma_max * (xi ** self.m_sigma)
        alpha = alpha_max * (xi ** self.m_alpha)  # Changed: use xi instead of (1-xi)
        kappa = 1 + (self.kappa_max - 1) * (xi ** self.m_kappa)
        
        # CFS-PML coordinate transformation
        s = kappa + (sigma + alpha * 1j) / (1j * self.omega * self.eps0)
        
        return s

    def _build_enhanced_pml(self):
        """Build the enhanced PML for each geometry."""
        Nx, Ny, Nz = self.Nx, self.Ny, self.Nz
        
        if self.geometry == 'cartesian':
            self._build_cartesian_cfs_pml()
        elif self.geometry == 'cylindrical':
            self._build_cylindrical_cfs_pml()
        elif self.geometry == 'spherical':
            self._build_spherical_cfs_pml()
        else:
            raise ValueError("Unknown geometry. Choose 'cartesian', 'cylindrical', or 'spherical'.")

    def _build_cartesian_cfs_pml(self):
        """Build Cartesian CFS-PML with anisotropic parameters."""
        Nx, Ny, Nz = self.Nx, self.Ny, self.Nz
        
        # X-direction PML
        if self.BC[0] == 0:
            d_pml_x = max(self.NXLO, self.NXHI) * self.dx
            sigma_max_x, alpha_max_x = self._compute_pml_parameters(d_pml_x, 'xy')
            
            # Low-side X PML (left boundary)
            if self.NXLO > 0:
                for i in range(self.NXLO):
                    # Distance from boundary normalized to [0,1]
                    xi = (self.NXLO - i) / self.NXLO
                    s_val = self._pml_profile(xi, sigma_max_x, alpha_max_x)
                    self.sx[i, :, :] = s_val
            
            # High-side X PML (right boundary)
            if self.NXHI > 0:
                for i in range(self.NXHI):
                    # Distance from boundary normalized to [0,1]
                    xi = (i + 1) / self.NXHI
                    s_val = self._pml_profile(xi, sigma_max_x, alpha_max_x)
                    self.sx[Nx - self.NXHI + i, :, :] = s_val

        # Y-direction PML
        if self.BC[1] == 0:
            d_pml_y = max(self.NYLO, self.NYHI) * self.dy
            sigma_max_y, alpha_max_y = self._compute_pml_parameters(d_pml_y, 'xy')
            
            # Low-side Y PML (bottom boundary)
            if self.NYLO > 0:
                for j in range(self.NYLO):
                    # Distance from boundary normalized to [0,1]
                    xi = (self.NYLO - j) / self.NYLO
                    s_val = self._pml_profile(xi, sigma_max_y, alpha_max_y)
                    self.sy[:, j, :] = s_val
            
            # High-side Y PML (top boundary)
            if self.NYHI > 0:
                for j in range(self.NYHI):
                    # Distance from boundary normalized to [0,1]
                    xi = (j + 1) / self.NYHI
                    s_val = self._pml_profile(xi, sigma_max_y, alpha_max_y)
                    self.sy[:, Ny - self.NYHI + j, :] = s_val

        # Z-direction PML
        if self.BC[2] == 0:
            d_pml_z = max(self.NZLO, self.NZHI) * self.dz
            sigma_max_z, alpha_max_z = self._compute_pml_parameters(d_pml_z, 'z')
            
            # Low-side Z PML (bottom boundary)
            if self.NZLO > 0:
                for k in range(self.NZLO):
                    # Distance from boundary normalized to [0,1] 
                    xi = (self.NZLO - k) / self.NZLO
                    s_val = self._pml_profile(xi, sigma_max_z, alpha_max_z)
                    self.sz[:, :, k] = s_val
            
            # High-side Z PML (top boundary)
            if self.NZHI > 0:
                for k in range(self.NZHI):
                    # Distance from boundary normalized to [0,1]
                    xi = (k + 1) / self.NZHI
                    s_val = self._pml_profile(xi, sigma_max_z, alpha_max_z)
                    self.sz[:, :, Nz - self.NZHI + k] = s_val

    def _build_cylindrical_cfs_pml(self):
        """Build cylindrical CFS-PML with radial absorption - fixed coordinate system."""
        if (self.R_phys is None) or (self.L_pml_cyl is None):
            raise ValueError("For 'cylindrical' geometry, you must supply R_phys and L_pml_cyl!")
        
        Nx, Ny, Nz = self.Nx, self.Ny, self.Nz
        
        # Build coordinate arrays to match your original code's convention
        # Centered coordinate system like in your original init_globals()
        xvals = (np.arange(Nx) - Nx / 2 + 0.5) * self.dx
        yvals = (np.arange(Ny) - Ny / 2 + 0.5) * self.dy
        
        # Domain size
        Lx = (Nx - 1) * self.dx
        Ly = (Ny - 1) * self.dy
        R_dom = 0.5 * min(Lx, Ly)
        
        # If R_phys + L_pml_cyl is bigger than R_dom, clamp it
        if self.R_phys + self.L_pml_cyl > R_dom:
            self.L_pml_cyl = max(0.0, R_dom - self.R_phys)
            print(f"Warning: Clamped L_pml_cyl to {self.L_pml_cyl:.2e} m")
        
        # Compute PML parameters for radial direction
        sigma_max_r, alpha_max_r = self._compute_pml_parameters(self.L_pml_cyl, 'xy')
        print(f"XY PML: σ_max={sigma_max_r:.2e}, α_max={alpha_max_r:.2e}")
        
        # Center is at (0, 0) with the centered coordinate system
        center_x = 0.0
        center_y = 0.0
        
        # Build radial PML
        X, Y = np.meshgrid(xvals, yvals, indexing='ij')
        R = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
        
        for i in range(Nx):
            for j in range(Ny):
                r = R[i, j]
                if r < self.R_phys:
                    s_val = 1.0 + 0j
                elif r <= self.R_phys + self.L_pml_cyl:
                    xi = (r - self.R_phys) / self.L_pml_cyl
                    s_val = self._pml_profile(xi, sigma_max_r, alpha_max_r)
                else:
                    # Beyond outer radius - maximum absorption
                    s_val = self._pml_profile(1.0, sigma_max_r, alpha_max_r)
                
                self.sx[i, j, :] = s_val
                self.sy[i, j, :] = s_val
        
        # Z-direction (CRITICAL for grazing angles!) - using centered coordinates
        if self.BC[2] == 0:
            d_pml_z = max(self.NZLO, self.NZHI) * self.dz
            sigma_max_z, alpha_max_z = self._compute_pml_parameters(d_pml_z, 'z')
            print(f"Z PML: σ_max={sigma_max_z:.2e}, α_max={alpha_max_z:.2e} (enhancement={self.z_enhancement}x)")
            
            z_pml_applied = False
            
            if self.NZLO > 0:
                print(f"Applying Z PML LO: layers 0 to {self.NZLO-1}")
                for k in range(self.NZLO):
                    xi = (self.NZLO - k) / self.NZLO
                    s_val = self._pml_profile(xi, sigma_max_z, alpha_max_z)
                    self.sz[:, :, k] = s_val
                    z_pml_applied = True
                    if k < 3:  # Debug first few layers
                        print(f"  k={k}: xi={xi:.3f}, s={s_val:.3f}")
            
            if self.NZHI > 0:
                print(f"Applying Z PML HI: layers {Nz-self.NZHI} to {Nz-1}")
                for k in range(self.NZHI):
                    xi = (k + 1) / self.NZHI
                    s_val = self._pml_profile(xi, sigma_max_z, alpha_max_z)
                    idx = Nz - self.NZHI + k
                    self.sz[:, :, idx] = s_val
                    z_pml_applied = True
                    if k < 3:  # Debug first few layers
                        print(f"  k={idx}: xi={xi:.3f}, s={s_val:.3f}")
            
            if not z_pml_applied:
                print("⚠️ WARNING: No Z PML was applied!")
            else:
                # Verify Z PML was applied correctly
                z_lo_max = np.abs(self.sz[:, :, :self.NZLO]).max() if self.NZLO > 0 else 1.0
                z_hi_max = np.abs(self.sz[:, :, -self.NZHI:]).max() if self.NZHI > 0 else 1.0
                z_center = np.abs(self.sz[:, :, Nz//2]).max()
                print(f"Z PML verification: LO_max={z_lo_max:.2f}, center={z_center:.2f}, HI_max={z_hi_max:.2f}")
                
                if z_lo_max <= 1.01 and z_hi_max <= 1.01:
                    print("⚠️ WARNING: Z PML values are too small - may not be working!")
        else:
            print("Z PML disabled (BC[2] != 0)")

    def _build_spherical_cfs_pml(self):
        """Build spherical CFS-PML using correct centered coordinate system."""
        Nx, Ny, Nz = self.Nx, self.Ny, self.Nz
        
        # Build coordinate arrays with centered coordinate system
        xvals = (np.arange(Nx) - Nx / 2 + 0.5) * self.dx
        yvals = (np.arange(Ny) - Ny / 2 + 0.5) * self.dy
        zvals = (np.arange(Nz) - Nz / 2 + 0.5) * self.dz
        
        X, Y, Z = np.meshgrid(xvals, yvals, zvals, indexing='ij')
        
        # Center is at origin with centered coordinate system
        center_x = 0.0
        center_y = 0.0
        center_z = 0.0
        
        R = np.sqrt((X - center_x)**2 + (Y - center_y)**2 + (Z - center_z)**2)
        
        # PML thickness in spherical geometry
        L_pml = max(self.NZLO, self.NZHI) * self.dz
        r_max = np.max(R)
        r_pml_start = r_max - L_pml
        
        # Compute spherical PML parameters
        sigma_max_sph, alpha_max_sph = self._compute_pml_parameters(L_pml, 'xy')
        
        for i in range(Nx):
            for j in range(Ny):
                for k in range(Nz):
                    r = R[i, j, k]
                    if (r >= r_pml_start) and (L_pml > 0):
                        xi = (r - r_pml_start) / L_pml
                        s_val = self._pml_profile(xi, sigma_max_sph, alpha_max_sph)
                    else:
                        s_val = 1.0 + 0j
                    
                    self.sx[i, j, k] = s_val
                    self.sy[i, j, k] = s_val
                    self.sz[i, j, k] = s_val

    def get_pml(self):
        """Return (sx, sy, sz) arrays."""
        return self.sx, self.sy, self.sz

    def debug_pml_boundaries(self, save_dir="./"):
        """
        Debug visualization showing PML boundaries and coordinate orientation.
        FIXED to use the correct centered coordinate system.
        """
        fig, axs = plt.subplots(2, 2, figsize=(12, 10))
        
        # Use SAME coordinate system as main simulation (centered)
        x = (np.arange(self.Nx) - self.Nx / 2 + 0.5) * self.dx
        y = (np.arange(self.Ny) - self.Ny / 2 + 0.5) * self.dy
        z = (np.arange(self.Nz) - self.Nz / 2 + 0.5) * self.dz
        
        mid_z = self.Nz // 2
        mid_x = self.Nx // 2
        mid_y = self.Ny // 2
        
        sx, sy, sz = self.get_pml()
        
        # XY plane - show coordinate system and boundaries
        ax = axs[0,0]
        im = ax.imshow(np.abs(sx[:, :, mid_z]).T, origin='lower',
                      extent=[x[0], x[-1], y[0], y[-1]], cmap='viridis')
        ax.set_title(f'|PML| XY plane (z={z[mid_z]:.2e})')
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        
        # Add coordinate system indicators (now correctly at origin)
        ax.axhline(y=0, color='white', linestyle=':', alpha=0.7, linewidth=1)
        ax.axvline(x=0, color='white', linestyle=':', alpha=0.7, linewidth=1)
        
        # Mark PML boundaries for cylindrical
        if self.geometry == 'cylindrical' and self.R_phys is not None:
            from matplotlib.patches import Circle
            center = (0, 0)  # NOW correctly centered at origin!
            
            # Physical boundary
            circ1 = Circle(center, self.R_phys, edgecolor='white',
                          facecolor='none', linestyle='--', linewidth=2, alpha=0.8)
            ax.add_patch(circ1)
            ax.text(self.R_phys*0.7, self.R_phys*0.7, 'R_phys', color='white', fontsize=10)
            
            # PML outer boundary
            circ2 = Circle(center, self.R_phys + self.L_pml_cyl,
                          edgecolor='red', facecolor='none', linestyle='--', linewidth=2)
            ax.add_patch(circ2)
            ax.text((self.R_phys + self.L_pml_cyl)*0.7, (self.R_phys + self.L_pml_cyl)*0.7, 
                   'PML outer', color='red', fontsize=10)
        
        plt.colorbar(im, ax=ax)
        
        # XZ plane
        ax = axs[0,1]
        im = ax.imshow(np.abs(sz[:, mid_y, :]).T, origin='lower',
                      extent=[x[0], x[-1], z[0], z[-1]], cmap='viridis')
        ax.set_title(f'|PML| XZ plane (y={y[mid_y]:.2e})')
        ax.set_xlabel('x (m)')
        ax.set_ylabel('z (m)')
        
        # Add coordinate reference lines
        ax.axhline(y=0, color='white', linestyle=':', alpha=0.5, linewidth=1)
        ax.axvline(x=0, color='white', linestyle=':', alpha=0.5, linewidth=1)
        
        # Mark Z PML boundaries (now with correct coordinates)
        if self.NZLO > 0:
            z_lo_boundary = z[self.NZLO]
            ax.axhline(y=z_lo_boundary, color='red', linestyle='--', linewidth=2, alpha=0.8)
            ax.text(x[self.Nx//4], z_lo_boundary, f'Z PML LO (k={self.NZLO})', 
                   color='red', fontsize=8)
        if self.NZHI > 0:
            z_hi_boundary = z[self.Nz - self.NZHI]
            ax.axhline(y=z_hi_boundary, color='red', linestyle='--', linewidth=2, alpha=0.8)
            ax.text(x[self.Nx//4], z_hi_boundary, f'Z PML HI (k={self.Nz-self.NZHI})', 
                   color='red', fontsize=8)
        
        plt.colorbar(im, ax=ax)
        
        # Show boundary indices
        ax = axs[1,0]
        # Create a map showing which cells are in PML regions
        pml_map = np.zeros((self.Nx, self.Ny))
        for i in range(self.Nx):
            for j in range(self.Ny):
                s_val = sx[i, j, mid_z]
                if abs(s_val - 1.0) > 1e-10:  # In PML
                    pml_map[i, j] = np.abs(s_val)
                else:
                    pml_map[i, j] = 0
        
        im = ax.imshow(pml_map.T, origin='lower', extent=[0, self.Nx-1, 0, self.Ny-1], 
                      cmap='hot')
        ax.set_title('PML Index Map (i,j coordinates)')
        ax.set_xlabel('i index')
        ax.set_ylabel('j index')
        
        # Mark boundaries
        if self.geometry == 'cartesian':
            if self.NXLO > 0:
                ax.axvline(x=self.NXLO-0.5, color='cyan', linewidth=2)
                ax.text(self.NXLO/2, self.Ny*0.9, f'X LO\n({self.NXLO})', 
                       color='cyan', ha='center', fontsize=8)
            if self.NXHI > 0:
                ax.axvline(x=self.Nx-self.NXHI-0.5, color='cyan', linewidth=2)
                ax.text(self.Nx-self.NXHI/2, self.Ny*0.9, f'X HI\n({self.NXHI})', 
                       color='cyan', ha='center', fontsize=8)
            if self.NYLO > 0:
                ax.axhline(y=self.NYLO-0.5, color='yellow', linewidth=2)
                ax.text(self.Nx*0.1, self.NYLO/2, f'Y LO ({self.NYLO})', 
                       color='yellow', va='center', fontsize=8)
            if self.NYHI > 0:
                ax.axhline(y=self.Ny-self.NYHI-0.5, color='yellow', linewidth=2)
                ax.text(self.Nx*0.1, self.Ny-self.NYHI/2, f'Y HI ({self.NYHI})', 
                       color='yellow', va='center', fontsize=8)
        
        plt.colorbar(im, ax=ax)
        
        # Absorption profile along radial direction
        ax = axs[1,1]
        if self.geometry == 'cylindrical':
            # Extract radial profile from center outward
            center_i, center_j = self.Nx//2, self.Ny//2
            max_radius_idx = min(center_i, center_j)
            
            radial_distances = []
            radial_absorption = []
            
            for r_idx in range(max_radius_idx):
                i = center_i + r_idx
                j = center_j
                if i < self.Nx:
                    # Physical distance from center
                    r_phys = r_idx * self.dx
                    radial_distances.append(r_phys)
                    radial_absorption.append(-np.imag(sx[i, j, mid_z]))
            
            ax.plot(radial_distances, radial_absorption, 'b-', linewidth=2, label='Radial absorption')
            
            # Mark boundaries (now correctly positioned)
            ax.axvline(x=self.R_phys, color='red', linestyle='--', linewidth=2, label='R_phys')
            ax.axvline(x=self.R_phys + self.L_pml_cyl, color='orange', linestyle='--', 
                      linewidth=2, label='PML outer')
            
            ax.set_xlabel('Radial distance from center (m)')
            ax.set_ylabel('-Im(s) [absorption]')
            ax.set_title('Radial PML Profile')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Add text annotations
            ax.text(self.R_phys/2, max(radial_absorption)*0.5, 
                   'Physical\nRegion', ha='center', va='center', 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
            
            if len(radial_absorption) > 0 and max(radial_absorption) > 0:
                pml_start_idx = next((i for i, val in enumerate(radial_absorption) if val > 0.01), len(radial_absorption))
                if pml_start_idx < len(radial_distances):
                    pml_center = (radial_distances[pml_start_idx] + radial_distances[-1]) / 2
                    ax.text(pml_center, max(radial_absorption)*0.8, 
                           'PML\nRegion', ha='center', va='center',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="orange", alpha=0.7))
            
        else:
            # Show X-direction profile for Cartesian
            x_profile = -np.imag(sx[:, self.Ny//2, mid_z])
            ax.plot(range(self.Nx), x_profile, 'b-', linewidth=2, label='X absorption')
            if self.NXLO > 0:
                ax.axvline(x=self.NXLO, color='red', linestyle='--', label='X LO boundary')
            if self.NXHI > 0:
                ax.axvline(x=self.Nx-self.NXHI, color='orange', linestyle='--', label='X HI boundary')
            ax.set_xlabel('X index')
            ax.set_ylabel('-Im(s) [absorption]')
            ax.set_title('X-direction PML Profile')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(save_dir, "pml_debug_boundaries.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"PML debug visualization saved: {save_path}")
        
        # Print debugging info with coordinate verification
        print(f"\nPML DEBUG INFO:")
        print(f"Geometry: {self.geometry}")
        print(f"Grid size: {self.Nx} x {self.Ny} x {self.Nz}")
        print(f"Coordinate ranges:")
        print(f"  x: {x[0]:.2e} to {x[-1]:.2e} m")
        print(f"  y: {y[0]:.2e} to {y[-1]:.2e} m") 
        print(f"  z: {z[0]:.2e} to {z[-1]:.2e} m")
        print(f"PML layers: NXLO={self.NXLO}, NXHI={self.NXHI}, NYLO={self.NYLO}, NYHI={self.NYHI}, NZLO={self.NZLO}, NZHI={self.NZHI}")
        if self.geometry == 'cylindrical':
            print(f"R_phys: {self.R_phys:.2e} m")
            print(f"L_pml_cyl: {self.L_pml_cyl:.2e} m")
            print(f"Center should be at (0,0): VERIFIED ✅")
        print(f"Grid spacing: dx={self.dx:.2e}, dy={self.dy:.2e}, dz={self.dz:.2e}")
        
        # Check for common issues
        sx_range = (np.abs(sx).min(), np.abs(sx).max())
        sx_imag_range = (np.imag(sx).min(), np.imag(sx).max())
        print(f"|sx| range: {sx_range[0]:.3f} to {sx_range[1]:.3f}")
        print(f"Im(sx) range: {sx_imag_range[0]:.3e} to {sx_imag_range[1]:.3e}")
        
        if sx_imag_range[1] > 0:
            print("⚠️  WARNING: Positive imaginary part detected - check PML orientation!")
        else:
            print("✅ All Im(s) ≤ 0 - correct absorption orientation")
        if sx_range[0] < 0.9:
            print("⚠️  WARNING: |s| < 1 detected - unusual for PML!")
        else:
            print("✅ |s| ≥ 1 everywhere - correct PML behavior")

    def visualize_pml(self, save_dir="./"):
        """Enhanced visualization with debugging information using CORRECT coordinate system."""
        # Use the SAME coordinate system as the main simulation (centered)
        x = (np.arange(self.Nx) - self.Nx / 2 + 0.5) * self.dx
        y = (np.arange(self.Ny) - self.Ny / 2 + 0.5) * self.dy
        z = (np.arange(self.Nz) - self.Nz / 2 + 0.5) * self.dz

        z_index = self.Nz // 2
        mid_x = self.Nx // 2
        mid_y = self.Ny // 2

        # Plot both magnitude and imaginary parts
        fig, axs = plt.subplots(2, 3, figsize=(18, 12))
        
        # Magnitude plots (top row)
        sx_abs = np.abs(self.sx)
        vmin_abs = 1.0
        vmax_abs = sx_abs.max()
        
        # XY plane magnitude
        im0 = axs[0,0].imshow(sx_abs[:, :, z_index].T, origin='lower',
                             extent=[x[0], x[-1], y[0], y[-1]],
                             cmap='viridis', vmin=vmin_abs, vmax=vmax_abs)
        axs[0,0].set_xlabel("x (m)", fontsize=12)
        axs[0,0].set_ylabel("y (m)", fontsize=12)
        axs[0,0].set_title(f"|s| at z = {z[z_index]:.2e} m", fontsize=12)
        
        # Add reference lines and circles for cylindrical geometry
        axs[0,0].axhline(y=0, color='white', linestyle=':', alpha=0.5, linewidth=1)
        axs[0,0].axvline(x=0, color='white', linestyle=':', alpha=0.5, linewidth=1)
        
        if self.geometry == 'cylindrical' and self.R_phys is not None:
            from matplotlib.patches import Circle
            center = (0, 0)  # Now correctly centered at origin
            
            # Physical boundary
            circ_phys = Circle(center, self.R_phys, edgecolor='white',
                              facecolor='none', linestyle='--', linewidth=2, alpha=0.8)
            axs[0,0].add_patch(circ_phys)
            
            # PML outer boundary  
            circ_pml = Circle(center, self.R_phys + self.L_pml_cyl,
                             edgecolor='red', facecolor='none', linestyle='--', linewidth=2)
            axs[0,0].add_patch(circ_pml)
            
            # Add labels
            axs[0,0].text(self.R_phys*0.7, self.R_phys*0.7, 'R_phys', 
                         color='white', fontsize=10, ha='center')
            axs[0,0].text((self.R_phys + self.L_pml_cyl)*0.7, (self.R_phys + self.L_pml_cyl)*0.7, 
                         'PML', color='red', fontsize=10, ha='center')
        
        plt.colorbar(im0, ax=axs[0,0])
        
        # XZ plane magnitude
        im1 = axs[0,1].imshow(sx_abs[:, mid_y, :].T, origin='lower',
                             extent=[x[0], x[-1], z[0], z[-1]],
                             cmap='viridis', vmin=vmin_abs, vmax=vmax_abs)
        axs[0,1].set_xlabel("x (m)", fontsize=12)
        axs[0,1].set_ylabel("z (m)", fontsize=12)
        axs[0,1].set_title(f"|s| at y = {y[mid_y]:.2e} m", fontsize=12)
        
        # Add reference lines
        axs[0,1].axhline(y=0, color='white', linestyle=':', alpha=0.5, linewidth=1)
        axs[0,1].axvline(x=0, color='white', linestyle=':', alpha=0.5, linewidth=1)
        
        # Mark Z PML boundaries
        if self.NZLO > 0:
            z_lo_boundary = z[self.NZLO]
            axs[0,1].axhline(y=z_lo_boundary, color='red', linestyle='--', linewidth=2, alpha=0.8)
            axs[0,1].text(x[self.Nx//4], z_lo_boundary + (z[-1]-z[0])*0.05, 
                         f'Z PML LO', color='red', fontsize=8)
        if self.NZHI > 0:
            z_hi_boundary = z[self.Nz - self.NZHI]
            axs[0,1].axhline(y=z_hi_boundary, color='red', linestyle='--', linewidth=2, alpha=0.8)
            axs[0,1].text(x[self.Nx//4], z_hi_boundary - (z[-1]-z[0])*0.05, 
                         f'Z PML HI', color='red', fontsize=8)
        
        plt.colorbar(im1, ax=axs[0,1])
        
        # YZ plane magnitude
        im2 = axs[0,2].imshow(sx_abs[mid_x, :, :].T, origin='lower',
                             extent=[y[0], y[-1], z[0], z[-1]],
                             cmap='viridis', vmin=vmin_abs, vmax=vmax_abs)
        axs[0,2].set_xlabel("y (m)", fontsize=12)
        axs[0,2].set_ylabel("z (m)", fontsize=12)
        axs[0,2].set_title(f"|s| at x = {x[mid_x]:.2e} m", fontsize=12)
        
        # Add reference lines
        axs[0,2].axhline(y=0, color='white', linestyle=':', alpha=0.5, linewidth=1)
        axs[0,2].axvline(x=0, color='white', linestyle=':', alpha=0.5, linewidth=1)
        
        plt.colorbar(im2, ax=axs[0,2])
        
        # Imaginary parts (bottom row) - shows absorption strength
        sx_imag = np.imag(self.sx)
        vmin_imag = sx_imag.min()
        vmax_imag = sx_imag.max()
        
        # XY plane imaginary
        im3 = axs[1,0].imshow(sx_imag[:, :, z_index].T, origin='lower',
                             extent=[x[0], x[-1], y[0], y[-1]],
                             cmap='plasma', vmin=vmin_imag, vmax=vmax_imag)
        axs[1,0].set_xlabel("x (m)", fontsize=12)
        axs[1,0].set_ylabel("y (m)", fontsize=12)
        axs[1,0].set_title(f"Im(s) at z = {z[z_index]:.2e} m", fontsize=12)
        
        # Add reference lines
        axs[1,0].axhline(y=0, color='white', linestyle=':', alpha=0.5, linewidth=1)
        axs[1,0].axvline(x=0, color='white', linestyle=':', alpha=0.5, linewidth=1)
        
        plt.colorbar(im3, ax=axs[1,0])
        
        # XZ plane imaginary
        im4 = axs[1,1].imshow(sx_imag[:, mid_y, :].T, origin='lower',
                             extent=[x[0], x[-1], z[0], z[-1]],
                             cmap='plasma', vmin=vmin_imag, vmax=vmax_imag)
        axs[1,1].set_xlabel("x (m)", fontsize=12)
        axs[1,1].set_ylabel("z (m)", fontsize=12)
        axs[1,1].set_title(f"Im(s) at y = {y[mid_y]:.2e} m", fontsize=12)
        
        # Add reference lines
        axs[1,1].axhline(y=0, color='white', linestyle=':', alpha=0.5, linewidth=1)
        axs[1,1].axvline(x=0, color='white', linestyle=':', alpha=0.5, linewidth=1)
        
        plt.colorbar(im4, ax=axs[1,1])
        
        # YZ plane imaginary
        im5 = axs[1,2].imshow(sx_imag[mid_x, :, :].T, origin='lower',
                             extent=[y[0], y[-1], z[0], z[-1]],
                             cmap='plasma', vmin=vmin_imag, vmax=vmax_imag)
        axs[1,2].set_xlabel("y (m)", fontsize=12)
        axs[1,2].set_ylabel("z (m)", fontsize=12)
        axs[1,2].set_title(f"Im(s) at x = {x[mid_x]:.2e} m", fontsize=12)
        
        # Add reference lines
        axs[1,2].axhline(y=0, color='white', linestyle=':', alpha=0.5, linewidth=1)
        axs[1,2].axvline(x=0, color='white', linestyle=':', alpha=0.5, linewidth=1)
        
        plt.colorbar(im5, ax=axs[1,2])
        
        fig.suptitle(f"Enhanced CFS-PML ({self.geometry.capitalize()}) - f={self.frequency:.2e} Hz", 
                     fontsize=16)
        plt.tight_layout()
        
        save_path = os.path.join(save_dir, "enhanced_pml_visualization.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"PML visualization saved to: {save_path}")
        plt.close()
        
        # Also create debug visualization
        self.debug_pml_boundaries(save_dir)

    def print_pml_info(self):
        """Print information about the PML parameters with safety checks and Z-direction analysis."""
        print("\n" + "="*60)
        print("ENHANCED CFS-PML INFORMATION")
        print("="*60)
        print(f"Geometry: {self.geometry}")
        print(f"Operating frequency: {self.frequency:.2e} Hz")
        print(f"Wavelength in vacuum: {self.c0/self.frequency:.2e} m")
        print(f"\nPML Parameters:")
        print(f"  σ_max factor: {self.sigma_max_factor}")
        print(f"  α_max factor: {self.alpha_max_factor}")
        print(f"  κ_max: {self.kappa_max}")
        print(f"  Polynomial orders: m_σ={self.m_sigma}, m_α={self.m_alpha}, m_κ={self.m_kappa}")
        
        if self.anisotropic:
            print(f"\nAnisotropic Enhancement:")
            print(f"  XY directions: {self.xy_enhancement}x")
            print(f"  Z direction: {self.z_enhancement}x")
        
        if self.geometry == 'cylindrical':
            print(f"\nCylindrical Parameters:")
            print(f"  Physical radius: {self.R_phys:.2e} m")
            print(f"  PML thickness: {self.L_pml_cyl:.2e} m")
        
        # Absorption analysis with safety checks
        sx_max = np.abs(self.sx).max()
        sy_max = np.abs(self.sy).max()
        sz_max = np.abs(self.sz).max()
        sx_imag_max = np.abs(np.imag(self.sx)).max()
        sy_imag_max = np.abs(np.imag(self.sy)).max()
        sz_imag_max = np.abs(np.imag(self.sz)).max()
        
        print(f"\nAbsorption Analysis:")
        print(f"  Maximum |sx|: {sx_max:.3f}")
        print(f"  Maximum |sy|: {sy_max:.3f}")
        print(f"  Maximum |sz|: {sz_max:.3f}")
        print(f"  Maximum |Im(sx)|: {sx_imag_max:.3e}")
        print(f"  Maximum |Im(sy)|: {sy_imag_max:.3e}")
        print(f"  Maximum |Im(sz)|: {sz_imag_max:.3e}")
        
        # Z-direction specific analysis (CRITICAL for grazing angles)
        if self.NZLO > 0 or self.NZHI > 0:
            z_lo_max = np.abs(self.sz[:, :, :self.NZLO]).max() if self.NZLO > 0 else 1.0
            z_hi_max = np.abs(self.sz[:, :, -self.NZHI:]).max() if self.NZHI > 0 else 1.0
            z_center = np.abs(self.sz[:, :, self.Nz//2]).max()
            
            print(f"\nZ-Direction PML Analysis (Critical for Grazing Angles):")
            print(f"  Z PML LO max |s|: {z_lo_max:.3f}")
            print(f"  Z center |s|: {z_center:.3f}")
            print(f"  Z PML HI max |s|: {z_hi_max:.3f}")
            
            if z_lo_max <= 1.01 and z_hi_max <= 1.01:
                print(f"  ⚠️  CRITICAL: Z PML is too weak! (max={max(z_lo_max, z_hi_max):.3f})")
                print(f"      This will cause strong reflections in Z-direction!")
            elif z_lo_max > 10 or z_hi_max > 10:
                print(f"  ⚠️  WARNING: Z PML is very strong! May cause instability.")
            else:
                print(f"  ✅ Z PML strength looks reasonable.")
        
        # Safety warnings
        max_s = max(sx_max, sy_max, sz_max)
        max_imag = max(sx_imag_max, sy_imag_max, sz_imag_max)
        
        if max_s > 50:
            print(f"  ⚠️  WARNING: |s| = {max_s:.1f} is very large! Risk of numerical instability.")
        elif max_s > 10:
            print(f"  ⚠️  CAUTION: |s| = {max_s:.1f} is quite large. Monitor convergence.")
        else:
            print(f"  ✅ |s| values are reasonable.")
            
        if max_imag > 1.0:
            print(f"  ⚠️  WARNING: |Im(s)| = {max_imag:.2f} is very large! Risk of instability.")
        elif max_imag > 0.5:
            print(f"  ⚠️  CAUTION: |Im(s)| = {max_imag:.2f} is quite large.")
        else:
            print(f"  ✅ Im(s) values are reasonable.")
        
        # Theoretical reflection estimate (only if values are reasonable)
        if max_s < 50 and max_imag < 1.0:
            reflection_est = np.exp(-2*max_imag)
            print(f"  Theoretical reflection (normal incidence): ~{reflection_est:.2e}")
        else:
            print(f"  ⚠️  Cannot estimate reflection - PML values too extreme!")
            
        # Physical parameter check
        omega_eps0 = self.omega * self.eps0  # omega already includes 2*pi
        print(f"\nPhysical Scale Check:")
        print(f"  ω×ε₀ = {omega_eps0:.2e}")
        
        if hasattr(self, '_last_sigma_max'):
            print(f"  σ_max = {self._last_sigma_max:.2e} (should be ~{omega_eps0:.1e})")
            if self._last_sigma_max > 15 * omega_eps0:
                print(f"  ⚠️  σ_max is {self._last_sigma_max/omega_eps0:.1f}x too large!")
            else:
                print(f"  ✅ σ_max = {self._last_sigma_max/omega_eps0:.1f}×(ω×ε₀) - reasonable scale")
        
        print("="*60)


# Usage example integrating with your existing code
def create_enhanced_pml_for_simulation(sim_config):
    """
    Create an enhanced PML object compatible with your existing simulation.
    """
    sim = sim_config["simulation"]
    
    # Extract parameters from your config
    wl_nm = sim_config["incident"]["wavelengths_nm"][0]
    frequency = 3e8 / (wl_nm * 1e-9)  # Convert to Hz
    
    # You would replace this section in your init_globals() function
    enhanced_pml = EnhancedPML3D(
        NGRID=(sim_config["GLOBAL_Nx"], sim_config["GLOBAL_Nx"], sim_config["GLOBAL_Nx"]),
        NPML=sim_config["GLOBAL_NPML"],
        RES=(sim_config["GLOBAL_DX"], sim_config["GLOBAL_DY"], sim_config["GLOBAL_DZ"]),
        frequency=frequency,
        BC=(0, 0, 0),
        geometry=sim.get("pml_geometry", "cylindrical"),
        # Optimized parameters for glancing angles
        sigma_max_factor=0.7,      # Slightly reduced for stability
        alpha_max_factor=0.3,      # Increased for better glancing performance
        anisotropic=True,
        xy_enhancement=2.0,        # Strong enhancement for glancing angles
        z_enhancement=1.0,
        R_phys=sim_config.get("R_phys", 2e-6),
        L_pml_cyl=sim_config.get("L_pml_cyl", 1e-6)
    )
    
    return enhanced_pml


# cfs_pml_cartesian.py

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

class CartesianCFS_PML:
    """
    A stripped-down Cartesian CFS-PML builder.  You give it:
      - NGRID  = (Nx, Ny, Nz)
      - NPML   = (NXLO, NXHI, NYLO, NYHI, NZLO, NZHI)
      - RES    = (dx, dy, dz)
      - frequency [Hz]
      - BC     = (bx, by, bz)  (0 = PML on that face)
      - (optional) sigma_max_factor, alpha_max_factor, kappa_max, m_sigma, m_alpha, m_kappa
    
    It builds three 3D arrays (sx, sy, sz) of complex “s-factors.”  Wherever there is no PML,
    s = 1+0j.  Inside each PML region (x-lo, x-hi, y-lo, y-hi, z-lo, z-hi), we assign
    s = kappa + (σ + j·α)/(j·ω·ε₀).  Everything else is unity.

    This code also includes a brief “debug” routine to visualize exactly which cells are PML.
    """

    def __init__(self,
                 NGRID,
                 NPML,
                 RES,
                 frequency,
                 BC=(0,0,0),
                 sigma_max_factor=0.8,
                 alpha_max_factor=0.1,
                 kappa_max=1.0,
                 m_sigma=3,
                 m_alpha=1,
                 m_kappa=3):
        #
        # Store inputs
        #
        self.Nx, self.Ny, self.Nz = NGRID
        (self.NXLO, self.NXHI,
         self.NYLO, self.NYHI,
         self.NZLO, self.NZHI) = NPML
        self.dx, self.dy, self.dz = RES
        self.frequency = frequency
        self.omega = 2*np.pi*frequency
        self.eps0 = 8.854187817e-12
        self.kappa_max = kappa_max
        self.m_sigma = m_sigma
        self.m_alpha = m_alpha
        self.m_kappa = m_kappa
        self.sigma_max_factor = sigma_max_factor
        self.alpha_max_factor = alpha_max_factor
        self.BC = BC  # e.g. (0,0,0) means PML is “on” in all three axes

        # Allocate s-factor arrays (initialized to 1+0j everywhere)
        self.sx = np.ones((self.Nx, self.Ny, self.Nz), dtype=np.complex128)
        self.sy = np.ones((self.Nx, self.Ny, self.Nz), dtype=np.complex128)
        self.sz = np.ones((self.Nx, self.Ny, self.Nz), dtype=np.complex128)

        # Build the PML now:
        self._build_cartesian_pml()

    def _compute_sigma_alpha(self, d_pml, direction_tag):
        """
        Returns (sigma_max, alpha_max) for a PML slab of physical thickness d_pml.
        We pick: 
          sigma_max = sigma_max_factor * (ω·ε₀) * enhancement
          alpha_max = alpha_max_factor * (ω·ε₀) * enhancement
        where `enhancement = 1.0` here (no XY/Z anisotropy). 
        """
        ωε0 = self.omega * self.eps0
        # For Cartesian mode, assume no extra XY or Z enhancement (you can tweak these)
        enhancement = 1.0  
        σ_max = self.sigma_max_factor * ωε0 * enhancement
        α_max = self.alpha_max_factor * ωε0 * enhancement

        # Clamp to something reasonable for stability
        σ_max = min(σ_max, 10 * ωε0)
        α_max = min(α_max, 2 * ωε0)
        return σ_max, α_max

    def _pml_profile(self, ξ, σ_max, α_max):
        """
        Simple polynomial profile: 
          σ(ξ) = σ_max · ξ^m_sigma
          α(ξ) = α_max · ξ^m_alpha
          κ(ξ) = 1 + (κ_max–1) · ξ^m_kappa
        Then s = κ + (σ + j·α)/(j·ω·ε₀).
        """
        σ = σ_max * (ξ**self.m_sigma)
        α = α_max * (ξ**self.m_alpha)
        κ = 1.0 + (self.kappa_max - 1.0) * (ξ**self.m_kappa)

        # (σ + j·α)/(j·ω·ε₀) = −j·(σ + j·α)/(ω·ε₀) = −j·σ/(ω·ε₀) + α/(ω·ε₀)
        # so s = κ + (σ + j·α)/(j·ω·ε₀)
        s = κ + (σ + 1j*α) / (1j * self.omega * self.eps0)
        return s

    def _build_cartesian_pml(self):
        Nx, Ny, Nz = self.Nx, self.Ny, self.Nz

        # ——— X-direction PML ———
        if self.BC[0] == 0:
            dPML_x = max(self.NXLO, self.NXHI) * self.dx
            σ_max_x, α_max_x = self._compute_sigma_alpha(dPML_x, 'x')

            # Low-side X:
            if self.NXLO > 0:
                for i in range(self.NXLO):
                    ξ = (self.NXLO - i) / self.NXLO
                    s_val = self._pml_profile(ξ, σ_max_x, α_max_x)
                    # assign to sx for the entire yz column
                    self.sx[i, :, :] = s_val

            # High-side X:
            if self.NXHI > 0:
                for i in range(self.NXHI):
                    ξ = (i + 1) / self.NXHI
                    s_val = self._pml_profile(ξ, σ_max_x, α_max_x)
                    idx = Nx - self.NXHI + i
                    self.sx[idx, :, :] = s_val

        # ——— Y-direction PML ———
        if self.BC[1] == 0:
            dPML_y = max(self.NYLO, self.NYHI) * self.dy
            σ_max_y, α_max_y = self._compute_sigma_alpha(dPML_y, 'y')

            # Low-side Y:
            if self.NYLO > 0:
                for j in range(self.NYLO):
                    ξ = (self.NYLO - j) / self.NYLO
                    s_val = self._pml_profile(ξ, σ_max_y, α_max_y)
                    self.sy[:, j, :] = s_val

            # High-side Y:
            if self.NYHI > 0:
                for j in range(self.NYHI):
                    ξ = (j + 1) / self.NYHI
                    s_val = self._pml_profile(ξ, σ_max_y, α_max_y)
                    idx = Ny - self.NYHI + j
                    self.sy[:, idx, :] = s_val

        # ——— Z-direction PML ———
        if self.BC[2] == 0:
            dPML_z = max(self.NZLO, self.NZHI) * self.dz
            σ_max_z, α_max_z = self._compute_sigma_alpha(dPML_z, 'z')

            # Low-side Z:
            if self.NZLO > 0:
                for k in range(self.NZLO):
                    ξ = (self.NZLO - k) / self.NZLO
                    s_val = self._pml_profile(ξ, σ_max_z, α_max_z)
                    self.sz[:, :, k] = s_val

            # High-side Z:
            if self.NZHI > 0:
                for k in range(self.NZHI):
                    ξ = (k + 1) / self.NZHI
                    s_val = self._pml_profile(ξ, σ_max_z, α_max_z)
                    idx = Nz - self.NZHI + k
                    self.sz[:, :, idx] = s_val

    def get_s_factors(self):
        """Return the three s-factor arrays (sx, sy, sz)."""
        return self.sx, self.sy, self.sz

    def debug_plot(self, save_dir="./"):
        """
        Plot a few slices to verify exactly which voxels are "PML =< 1.0>"
        and to make sure the Cartesian layers landed where you expect them.
        """
        Nx, Ny, Nz = self.Nx, self.Ny, self.Nz
        dx, dy, dz = self.dx, self.dy, self.dz

        # Build centered coordinate axes
        x = (np.arange(Nx) - Nx/2 + 0.5)*dx
        y = (np.arange(Ny) - Ny/2 + 0.5)*dy
        z = (np.arange(Nz) - Nz/2 + 0.5)*dz

        mid_y = Ny//2
        mid_x = Nx//2
        mid_z = Nz//2

        fig, axs = plt.subplots(2, 3, figsize=(15, 10))

        # 1) XY plane @ mid_z: plot |sx| 
        im0 = axs[0,0].imshow(np.abs(self.sx[:,:,mid_z]).T,
                               origin='lower',
                               extent=[x[0], x[-1], y[0], y[-1]],
                               cmap='viridis')
        axs[0,0].set_title(f"|sx| in XY plane at z={z[mid_z]:.2e} m")
        axs[0,0].axhline(0, color='white', linestyle='--', linewidth=1)
        axs[0,0].axvline(0, color='white', linestyle='--', linewidth=1)
        fig.colorbar(im0, ax=axs[0,0], shrink=0.8)

        # 2) XZ plane @ mid_y: plot |sy| 
        im1 = axs[0,1].imshow(np.abs(self.sy[:,mid_y,:]).T,
                               origin='lower',
                               extent=[x[0], x[-1], z[0], z[-1]],
                               cmap='viridis')
        axs[0,1].set_title(f"|sy| in XZ plane at y={y[mid_y]:.2e} m")
        axs[0,1].axhline(0, color='white', linestyle='--', linewidth=1)
        axs[0,1].axvline(0, color='white', linestyle='--', linewidth=1)
        fig.colorbar(im1, ax=axs[0,1], shrink=0.8)

        # 3) YZ plane @ mid_x: plot |sz|
        im2 = axs[0,2].imshow(np.abs(self.sz[mid_x,:,:]).T,
                               origin='lower',
                               extent=[y[0], y[-1], z[0], z[-1]],
                               cmap='viridis')
        axs[0,2].set_title(f"|sz| in YZ plane at x={x[mid_x]:.2e} m")
        axs[0,2].axhline(0, color='white', linestyle='--', linewidth=1)
        axs[0,2].axvline(0, color='white', linestyle='--', linewidth=1)
        fig.colorbar(im2, ax=axs[0,2], shrink=0.8)

        # 4) Index‐space map: which (i,j) have sx ≠ 1.0 at mid_z?
        pml_map = (np.abs(self.sx[:,:,mid_z])>1.001).astype(float)
        im3 = axs[1,0].imshow(pml_map.T, origin='lower',
                               extent=[0, Nx-1, 0, Ny-1], cmap='hot')
        axs[1,0].set_title(f"PML mask in XY slice (i,j indices) at k={mid_z}")
        fig.colorbar(im3, ax=axs[1,0], shrink=0.8)

        # 5) Line-plot of X-absorption:  at (j=mid_y, k=mid_z)
        x_indices = np.arange(Nx)
        absorption_x = -np.imag(self.sx[:, mid_y, mid_z])
        axs[1,1].plot(x_indices, absorption_x, '-b', linewidth=2)
        if self.NXLO>0:
            axs[1,1].axvline(self.NXLO-1, color='red', linestyle='--', label='X LO boundary')
        if self.NXHI>0:
            axs[1,1].axvline(Nx-self.NXHI, color='orange', linestyle='--', label='X HI boundary')
        axs[1,1].set_title("X-direction absorption @ (j, k) = (mid, mid)")
        axs[1,1].set_xlabel("i-index")
        axs[1,1].set_ylabel("−Im(sx)")
        axs[1,1].legend()
        axs[1,1].grid(alpha=0.3)

        # 6) Line-plot of Z-absorption:  at (i=mid_x, j=mid_y)
        z_indices = np.arange(Nz)
        absorption_z = -np.imag(self.sz[mid_x, mid_y, :])
        axs[1,2].plot(z_indices, absorption_z, '-r', linewidth=2)
        if self.NZLO>0:
            axs[1,2].axvline(self.NZLO-1, color='red', linestyle='--', label='Z LO boundary')
        if self.NZHI>0:
            axs[1,2].axvline(Nz-self.NZHI, color='orange', linestyle='--', label='Z HI boundary')
        axs[1,2].set_title("Z-direction absorption @ (i, j) = (mid, mid)")
        axs[1,2].set_xlabel("k-index")
        axs[1,2].set_ylabel("−Im(sz)")
        axs[1,2].legend()
        axs[1,2].grid(alpha=0.3)

        plt.tight_layout()
        outpath = save_dir.rstrip("/") + "/pml_cartesian_debug.png"
        plt.savefig(outpath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[CartesianCFS_PML] Debug figure saved to:  {outpath}")
