import numpy as np
import numpy as np
import scipy.sparse as sp

def yeeder3d(NS, RES, BC, kinc=None):
    """
    YEEDER3D - Constructs 3D derivative matrices on a Yee grid (flattened in Fortran order),
    with quasi‑periodic (Bloch) boundary conditions implemented in the derivative operator.
    
    For a periodic direction (BC[d]==1), the finite-difference operator is wrapped using
    the phase factor exp(-1j * k_d * (N_d * d_d)), so that for example in z:
    
        E(x,y,z+L) = exp(-1j * kz * L) * E(x,y,z)
    
    Inputs:
      NS   : (Nx, Ny, Nz) grid dimensions.
      RES  : (dx, dy, dz) cell sizes.
      BC   : (xbc, ybc, zbc) boundary conditions (0 => Dirichlet; 1 => Periodic).
      kinc : (kx, ky, kz) incident wavevector (default = [1, 0, 0]).
             Used to compute the wrap-phase in the periodic directions.
    
    Outputs:
      DEX, DEY, DEZ : Sparse forward-difference derivative matrices for E-fields.
      DHX, DHY, DHZ : Sparse derivative matrices for H-fields (=-transpose(DEX), etc.).
    """
    Nx, Ny, Nz = NS
    dx, dy, dz = RES
    if kinc is None:
        kinc = [1.0, 0.0, 0.0]
    kinc = np.array(kinc, dtype=np.complex128)
    kx, ky, kz = kinc

    M = Nx * Ny * Nz

    # --- DEX (x-derivative) ---
    if Nx == 1:
        DEX = -1j * kx * sp.eye(M, format='csc')
    else:
        # Forward difference: (f[i+1] - f[i])/dx
        d0 = -np.ones(M)
        d1 = np.ones(M)
        # Prevent index wrapping for Dirichlet boundary:
        d1[np.arange(Nx-1, M, Nx)] = 0
        data = np.vstack((d0, d1)) / dx
        DEX = sp.diags(data, [0, 1], shape=(M, M), format='csc')
        if BC[0] == 1:
            # Wrap from i=Nx-1 to i=0, with phase factor exp(-1j*kx*Nx*dx)
            wrap_data = np.zeros(M, dtype=np.complex128)
            wrap_data[0:M:Nx] = np.exp(-1j * kx * (Nx*dx)) / dx
            DEX += sp.diags([wrap_data], [1-Nx], shape=(M, M))

    # --- DEY (y-derivative) ---
    if Ny == 1:
        DEY = -1j * ky * sp.eye(M, format='csc')
    else:
        d0 = -np.ones(M, dtype=np.complex128)
        block = np.concatenate((np.ones((Ny-1)*Nx, dtype=np.complex128),
                                np.zeros(Nx, dtype=np.complex128)))
        d1 = np.tile(block, Nz)
        data = np.vstack((d0, d1)) / dy
        DEY = sp.diags(data, [0, Nx], shape=(M, M), format='csc')
        if BC[1] == 1:
            ph = np.exp(-1j * ky * (Ny*dy)) / dy
            wrap_block = np.concatenate((np.ones(Nx, dtype=np.complex128),
                                          np.zeros((Ny-1)*Nx, dtype=np.complex128)))
            wrap_data = np.tile(wrap_block, Nz) * ph
            DEY += sp.diags([wrap_data], [Nx*(1-Ny)], shape=(M, M))
    # --- DEZ (z-derivative) ---
    if Nz == 1:
        DEZ = -1j * kz * sp.eye(M, format='csc')
    else:
        # Forward difference: (f[k+1] - f[k])/dz
        d0 = -np.ones(M, dtype=np.complex128)
        d1 =  np.ones(M,  dtype=np.complex128)

        # For non-periodic z, no forward difference from the top z-slice:
        # The last Nx*Ny entries are the top z-slice in Fortran ordering:
        if BC[2] == 0:
            d1[-(Nx*Ny):] = 0

        data = np.vstack((d0, d1)) / dz
        DEZ  = sp.diags(data, [0, Nx*Ny], shape=(M, M), format='csc')

        if BC[2] == 1:
            # Periodic wrap-around in z
            wrap_vals = np.exp(-1j * kz * (Nz*dz)) / dz
            wrap_data = wrap_vals * np.ones(Nx*Ny, dtype=np.complex128)
            DEZ += sp.diags([wrap_data], [-Nx*Ny*(Nz-1)], shape=(M, M), format='csc')

    # --- H-field operators (negative transpose) ---
    DHX = -DEX.transpose(copy=True)
    DHY = -DEY.transpose(copy=True)
    DHZ = -DEZ.transpose(copy=True)

    return DEX, DEY, DEZ, DHX, DHY, DHZ


def yeeder2d(NS, RES, BC, kinc=None):
    """
    YEEDER2D - Constructs 2D derivative matrices on a Yee grid (flattened in Fortran order),
    with quasi‑periodic (Bloch) boundary conditions implemented in the derivative operator.

    Inputs:
        NS : (Nx, Ny) grid dimensions.
        RES: (dx, dy) cell sizes.
        BC : (xbc, ybc) boundary conditions (0 => Dirichlet; 1 => Periodic).
        kinc: (kx, ky) incident wavevector (default = [1, 0]).
              Used to compute the wrap-phase in the periodic directions.

    Outputs:
        DEX, DEY : Sparse forward-difference derivative matrices for E-fields.
        DHX, DHY : Sparse derivative matrices for H-fields (=-transpose(DEX), etc.).
    """
    Nx, Ny = NS
    dx, dy = RES
    if kinc is None:
        kinc = [1.0, 0.0]
    kinc = np.array(kinc, dtype=np.complex128)
    kx, ky = kinc

    M = Nx * Ny

    # --- DEX (x-derivative) ---
    if Nx == 1:
        DEX = -1j * kx * sp.eye(M, format='csc')
    else:
        # Forward difference in x: (f[i+1] - f[i]) / dx
        d0 = -np.ones(M)
        d1 = np.ones(M)
        # Prevent wrapping on the right edge for Dirichlet BC:
        d1[np.arange(Nx-1, M, Nx)] = 0
        data = np.vstack((d0, d1)) / dx
        DEX = sp.diags(data, [0, 1], shape=(M, M), format='csc')
        if BC[0] == 1:
            # Periodic wrap: add values from the last column back to the first column
            wrap_data = np.zeros(M, dtype=np.complex128)
            wrap_data[0:M:Nx] = np.exp(-1j * kx * (Nx*dx)) / dx
            DEX += sp.diags([wrap_data], [1-Nx], shape=(M, M))

    # --- DEY (y-derivative) ---
    if Ny == 1:
        DEY = -1j * ky * sp.eye(M, format='csc')
    else:
        # Forward difference in y: (f[i+Nx] - f[i]) / dy
        d0 = -np.ones(M, dtype=np.complex128)
        # Create a block that has ones for all rows except the last row of each column
        block = np.concatenate((np.ones((Ny-1)*Nx, dtype=np.complex128),
                                np.zeros(Nx, dtype=np.complex128)))
        d1 = block
        data = np.vstack((d0, d1)) / dy
        DEY = sp.diags(data, [0, Nx], shape=(M, M), format='csc')
        if BC[1] == 1:
            ph = np.exp(-1j * ky * (Ny*dy)) / dy
            wrap_block = np.concatenate((np.ones(Nx, dtype=np.complex128),
                                         np.zeros((Ny-1)*Nx, dtype=np.complex128)))
            wrap_data = wrap_block * ph
            DEY += sp.diags([wrap_data], [Nx*(1-Ny)], shape=(M, M))
    
    # --- H-field derivative operators (negative transpose) ---
    DHX = -DEX.transpose(copy=True)
    DHY = -DEY.transpose(copy=True)

    return DEX, DEY, DHX, DHY


def yeeder3d_cyl(NS, RES, BC, kinc=None):
    """
    YEEDER3D_CYL - Constructs 3D derivative matrices on a Yee grid in cylindrical coords:
      - NS   = (Nr, Nphi, Nz)
      - RES  = (dr, dphi, dz)
      - BC   = (BC_r, BC_phi, BC_z): 0=Dirichlet, 1=Periodic
      - kinc : (kx, ky, kz) incident wavevector [not used for Bloch here].

    Flattening order: index m = i + Nr*j + Nr*Nphi*k 
      where i ∈ [0..Nr-1], j ∈ [0..Nphi-1], k ∈ [0..Nz-1].

    Outputs:
      Dr, Dphi, Dz : forward‐difference derivative matrices (size M×M).
      Hr, Hphi, Hz : corresponding H‐operators = −(Drᵀ, Dphiᵀ, Dzᵀ).
    """
    Nr, Nphi, Nz = NS
    dr, dphi, dz = RES
    M = Nr * Nphi * Nz

    # If no kinc given, default to zero (no Bloch phase).
    if kinc is None:
        kinc = np.array([0.0, 0.0, 0.0], dtype=np.complex128)
    else:
        kinc = np.array(kinc, dtype=np.complex128)
    # We do NOT apply Bloch‐phase in this basic version. 
    # (To add Bloch in φ: multiply wrap‐entry by exp(-1j*k_phi*2π) etc.)

    BC_r, BC_phi, BC_z = BC

    ### 1) Build Dr ====================================================
    rows_r, cols_r, data_r = [], [], []
    for k in range(Nz):
        for j in range(Nphi):
            for i in range(Nr):
                m = i + Nr*j + Nr*Nphi*k

                # Center term: −1/dr
                rows_r.append(m)
                cols_r.append(m)
                data_r.append(-1.0/dr)

                # Forward neighbor in r‐direction: i+1
                ip = i + 1
                if ip < Nr:
                    m2 = ip + Nr*j + Nr*Nphi*k
                    rows_r.append(m)
                    cols_r.append(m2)
                    data_r.append(1.0/dr)
                else:
                    # If periodic in r, wrap i=Nr-1 → i=0:
                    if BC_r == 1:
                        m2 = 0 + Nr*j + Nr*Nphi*k
                        rows_r.append(m)
                        cols_r.append(m2)
                        data_r.append(1.0/dr)
                    # else (Dirichlet), no forward difference beyond boundary.

    Dr = sp.csc_matrix((data_r, (rows_r, cols_r)), shape=(M, M), dtype=np.complex128)

    ### 2) Build Dphi ==================================================
    #   ∂/∂φ f  ≈ [ f(i, j+1, k) − f(i, j, k) ] / (r_i * dphi)
    #   with “r_i = (i+0.5)*dr” approximating radius at cell‐center in r.
    rows_p, cols_p, data_p = [], [], []
    for k in range(Nz):
        for j in range(Nphi):
            for i in range(Nr):
                m = i + Nr*j + Nr*Nphi*k
                r_i = (i + 0.5) * dr
                if r_i == 0:
                    # At r=0, we avoid division by zero; set derivative=0
                    # (or you could choose a specialized formula at the axis).
                    coeff = 0.0
                else:
                    coeff = 1.0 / (r_i * dphi)

                # Center term: −1/(r_i dφ)
                rows_p.append(m)
                cols_p.append(m)
                data_p.append(-coeff)

                # Forward in φ: j+1 (with wrap if BC_phi=1)
                jp = j + 1
                if jp < Nphi:
                    m2 = i + Nr*jp + Nr*Nphi*k
                    rows_p.append(m)
                    cols_p.append(m2)
                    data_p.append(coeff)
                else:
                    if BC_phi == 1:
                        # wrap from j=Nphi−1 to j=0
                        m2 = i + Nr*0 + Nr*Nphi*k
                        rows_p.append(m)
                        cols_p.append(m2)
                        data_p.append(coeff)
                    # else Dirichlet: no entry

    Dphi = sp.csc_matrix((data_p, (rows_p, cols_p)), shape=(M, M), dtype=np.complex128)

    ### 3) Build Dz =====================================================
    #   ∂/∂z f  ≈ [ f(i, j, k+1) − f(i, j, k) ] / dz
    rows_z, cols_z, data_z = [], [], []
    for k in range(Nz):
        for j in range(Nphi):
            for i in range(Nr):
                m = i + Nr*j + Nr*Nphi*k

                # Center term: −1/dz
                rows_z.append(m)
                cols_z.append(m)
                data_z.append(-1.0/dz)

                kp = k + 1
                if kp < Nz:
                    m2 = i + Nr*j + Nr*Nphi*kp
                    rows_z.append(m)
                    cols_z.append(m2)
                    data_z.append(1.0/dz)
                else:
                    if BC_z == 1:
                        # wrap k=Nz−1 → k=0
                        m2 = i + Nr*j + Nr*Nphi*0
                        rows_z.append(m)
                        cols_z.append(m2)
                        data_z.append(1.0/dz)
                    # else Dirichlet: nothing

    Dz = sp.csc_matrix((data_z, (rows_z, cols_z)), shape=(M, M), dtype=np.complex128)

    ### 4) Build H‐operators as negative transposes =====================
    Hr   = -Dr.transpose(copy=True)
    Hphi = -Dphi.transpose(copy=True)
    Hz   = -Dz.transpose(copy=True)

    return Dr, Dphi, Dz, Hr, Hphi, Hz


def yeeder3d_sph(NS, RES, BC, kinc=None):
    """
    YEEDER3D_SPH - Constructs 3D derivative matrices on a Yee grid in spherical coords:
      - NS   = (Nr, Ntheta, Nphi)
      - RES  = (dr, dtheta, dphi)
      - BC   = (BC_r, BC_theta, BC_phi): 0=Dirichlet, 1=Periodic
      - kinc : (kx, ky, kz) incident wavevector [not used for Bloch here].

    Flattening order: index m = i + Nr*j + Nr*Ntheta*k 
      where i ∈ [0..Nr−1], j ∈ [0..Ntheta−1], k ∈ [0..Nphi−1].

    Outputs:
      Dr, Dtheta, Dphi, Hr, Htheta, Hphi
    """
    Nr, Ntheta, Nphi = NS
    dr, dtheta, dphi = RES
    M = Nr * Ntheta * Nphi

    # Default wavevector (not used for phase-wrapping here)
    if kinc is None:
        kinc = np.array([0.0, 0.0, 0.0], dtype=np.complex128)
    else:
        kinc = np.array(kinc, dtype=np.complex128)

    BC_r, BC_theta, BC_phi = BC

    ### 1) Build Dr (∂/∂r) =============================================
    # Forward difference in r: (f[i+1, j, k] - f[i, j, k]) / dr
    rows_r, cols_r, data_r = [], [], []
    for k in range(Nphi):
        for j in range(Ntheta):
            for i in range(Nr):
                m = i + Nr*j + Nr*Ntheta*k

                # Center term
                rows_r.append(m)
                cols_r.append(m)
                data_r.append(-1.0/dr)

                ip = i + 1
                if ip < Nr:
                    m2 = ip + Nr*j + Nr*Ntheta*k
                    rows_r.append(m)
                    cols_r.append(m2)
                    data_r.append(1.0/dr)
                else:
                    if BC_r == 1:
                        # wrap i=Nr-1 → i=0
                        m2 = 0 + Nr*j + Nr*Ntheta*k
                        rows_r.append(m)
                        cols_r.append(m2)
                        data_r.append(1.0/dr)
                    # else Dirichlet

    Dr = sp.csc_matrix((data_r, (rows_r, cols_r)), shape=(M, M), dtype=np.complex128)

    ### 2) Build Dtheta (∂/∂θ) =========================================
    # (1/r_i) * (f[i, j+1, k] - f[i, j, k]) / dtheta
    rows_t, cols_t, data_t = [], [], []
    for k in range(Nphi):
        for j in range(Ntheta):
            for i in range(Nr):
                m = i + Nr*j + Nr*Ntheta*k
                r_i = (i + 0.5)*dr
                if r_i == 0:
                    coeff = 0.0
                else:
                    coeff = 1.0 / (r_i * dtheta)

                # center term
                rows_t.append(m)
                cols_t.append(m)
                data_t.append(-coeff)

                jp = j + 1
                if jp < Ntheta:
                    m2 = i + Nr*jp + Nr*Ntheta*k
                    rows_t.append(m)
                    cols_t.append(m2)
                    data_t.append(coeff)
                else:
                    if BC_theta == 1:
                        # wrap j = Ntheta-1 → j = 0
                        m2 = i + Nr*0 + Nr*Ntheta*k
                        rows_t.append(m)
                        cols_t.append(m2)
                        data_t.append(coeff)
                    # else Dirichlet

    Dtheta = sp.csc_matrix((data_t, (rows_t, cols_t)), shape=(M, M), dtype=np.complex128)

    ### 3) Build Dphi (∂/∂φ) ===========================================
    # (1 / (r_i * sinθ_j)) * (f[i, j, k+1] - f[i, j, k]) / dphi
    rows_p, cols_p, data_p = [], [], []
    for k in range(Nphi):
        for j in range(Ntheta):
            theta_j = (j + 0.5)*dtheta
            sin_t = np.sin(theta_j)
            for i in range(Nr):
                m = i + Nr*j + Nr*Ntheta*k
                r_i = (i + 0.5)*dr
                if (r_i == 0) or (abs(sin_t) < 1e-12):
                    coeff = 0.0
                else:
                    coeff = 1.0 / (r_i * sin_t * dphi)

                # center term
                rows_p.append(m)
                cols_p.append(m)
                data_p.append(-coeff)

                kp = k + 1
                if kp < Nphi:
                    m2 = i + Nr*j + Nr*Ntheta*kp
                    rows_p.append(m)
                    cols_p.append(m2)
                    data_p.append(coeff)
                else:
                    if BC_phi == 1:
                        # wrap k = Nphi-1 → k = 0
                        m2 = i + Nr*j + Nr*Ntheta*0
                        rows_p.append(m)
                        cols_p.append(m2)
                        data_p.append(coeff)
                    # else Dirichlet

    Dphi = sp.csc_matrix((data_p, (rows_p, cols_p)), shape=(M, M), dtype=np.complex128)

    ### 4) Build H‐operators as −transpose =============================
    Hr    = -Dr.transpose(copy=True)
    Htheta = -Dtheta.transpose(copy=True)
    Hphi  = -Dphi.transpose(copy=True)

    return Dr, Dtheta, Dphi, Hr, Htheta, Hphi
#main entry point
if __name__ == "__main__":
    #test yeeder 2d
    """
    9   NS  = [3 4];
    10  RES = [0.2 0.1];
    11  BC  = [0 0];
    """
    NS = [3, 4]
    RES = [0.2, 0.1]
    BC = [0, 0]
    DEX, DEY, DHX, DHY = yeeder2d(NS, RES, BC)
    print(DEX.toarray())
    print(DEY.toarray())
    print(DHX.toarray())
    print(DHY.toarray())
    #test yeeder 3d
    """
     9   NS  = [2 2 2];
    10  RES = [0.3 0.2 0.1];
    11  BC  = [0 0 0];
    """
    NS = [2, 2, 2]
    RES = [0.3, 0.2, 0.1]
    BC = [0, 0, 0]
    DEX, DEY, DEZ, DHX, DHY, DHZ = yeeder3d(NS, RES, BC)
    for mat in [DEX, DEY, DEZ, DHX, DHY, DHZ]:
        print(mat.toarray())