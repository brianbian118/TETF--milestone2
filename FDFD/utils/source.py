import numpy as np

def build_gaussian_beam(
    k0,
    Nx, Ny, Nz, dx, dy, dz,
    lam0, theta_deg, phi_deg,
    npml,  # PML thickness: (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi)
    pad_thickness,  # Padding between PML and where source goes to zero
    fade_thickness,  # Length of the cosine-squared taper
    pol_angle_deg=0.0,
    amplitude=1.0,
    beam_waist=1.0,
    beam_center=(0.0, 0.0, 0.0),
    sharpness=1.0
):
    """
    Builds a 3D super-Gaussian beam source with explicit PML, padding, and fade parameters.

    The beam propagates in the direction specified by (theta_deg, phi_deg)
    and is focused at `beam_center` with a waist of `beam_waist`. The phase
    is correlated (coherent) across the beam profile. A `sharpness`
    parameter controls the steepness of the beam's taper.

    Args:
        k0 (float): Wavenumber in vacuum.
        Nx, Ny, Nz (int): Grid dimensions.
        dx, dy, dz (float): Grid spacings.
        lam0 (float): Wavelength in vacuum.
        theta_deg, phi_deg (float): Propagation direction in degrees.
        npml (tuple): PML thicknesses (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi).
        pad_thickness (float): Padding distance between PML and where source goes to zero.
        fade_thickness (float): Length of the cosine-squared taper.
        pol_angle_deg (float): Polarization angle in degrees.
        amplitude (float): Peak amplitude of the electric field.
        beam_waist (float): The radius of the beam at its waist.
        beam_center (tuple): The (x, y, z) coordinates for the center of the beam waist.
        sharpness (float): Controls the order of the Gaussian (1 for standard Gaussian).

    Returns:
        fsrc (np.array): A flattened source vector for the solver.
    """
    # 1. Define wave propagation and polarization
    theta = np.deg2rad(theta_deg)
    phi = np.deg2rad(phi_deg)
    n_bg = 1.0
    k_bg = k0 * n_bg

    k_dir = np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta)
    ], dtype=np.float64)
    k_hat = k_dir / np.linalg.norm(k_dir)
    kx, ky, kz = k_bg * k_dir

    alpha_pol = np.deg2rad(pol_angle_deg)
    e0 = np.array([np.cos(alpha_pol), np.sin(alpha_pol), 0.0], dtype=np.complex128)
    E_hat = e0 - np.vdot(e0, k_hat) * k_hat
    E_hat /= np.linalg.norm(E_hat)

    # 2. Create the spatial mask
    x = (np.arange(Nx) - Nx/2 + 0.5) * dx
    y = (np.arange(Ny) - Ny/2 + 0.5) * dy
    z = (np.arange(Nz) - Nz/2 + 0.5) * dz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    xc, yc, zc = beam_center
    Rx, Ry, Rz = X - xc, Y - yc, Z - zc

    r_dot_khat = Rx * k_hat[0] + Ry * k_hat[1] + Rz * k_hat[2]
    r_sq = Rx**2 + Ry**2 + Rz**2
    r_perp_sq = r_sq - r_dot_khat**2

    w0_sq = max(beam_waist**2, 1e-30)  # Avoid division by zero
    gaussian_mask = np.exp(-(r_perp_sq / w0_sq)**sharpness)

    # 3. Apply cosine-squared taper mask
    total_mask = build_general_taper_mask(
        Nx, Ny, Nz, dx, dy, dz,
        k_hat, beam_center=beam_center,
        perp_inner=beam_waist, perp_fade_thickness=fade_thickness,
        long_inner=0.0, long_fade_thickness=fade_thickness
    )
    total_mask = apply_stencil_mask_single(gaussian_mask, total_mask)

    # 4. Calculate the total field
    phase_factor = np.exp(-1j * (kx*X + ky*Y + kz*Z))
    Ex = amplitude * E_hat[0] * phase_factor * total_mask
    Ey = amplitude * E_hat[1] * phase_factor * total_mask
    Ez = amplitude * E_hat[2] * phase_factor * total_mask

    # 5. Flatten the field components
    N_total = Nx * Ny * Nz
    fsrc = np.zeros(3 * N_total, dtype=np.complex128)
    fsrc[0:N_total] = Ex.ravel()
    fsrc[N_total:2*N_total] = Ey.ravel()
    fsrc[2*N_total:3*N_total] = Ez.ravel()

    return fsrc

def build_tem_wave(
    k0,
    Nx, Ny, Nz, dx, dy, dz,
    lam0, theta_deg, phi_deg,
    npml,  # PML thickness: (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi)
    pad_thickness,  # Padding between PML and where source goes to zero
    fade_thickness,  # Length of the cosine-squared taper
    pol_angle_deg=0.0,
    phase_angle_deg=0.0,
    amplitude=1.0,
    phase_correct=False,
    longitudinal=None,
    long_ratio=0.0
):
    """
    Build a 3D incident plane wave field with explicit PML, padding, and fade parameters.

    Args:
        k0 (float): Wavenumber in vacuum.
        Nx, Ny, Nz (int): Grid dimensions.
        dx, dy, dz (float): Grid spacings.
        lam0 (float): Wavelength in vacuum.
        theta_deg, phi_deg (float): Propagation direction in degrees.
        npml (tuple): PML thicknesses (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi).
        pad_thickness (float): Padding distance between PML and where source goes to zero.
        fade_thickness (float): Length of the cosine-squared taper.
        pol_angle_deg (float): Polarization angle in degrees.
        phase_angle_deg (float): Uniform phase offset in degrees.
        amplitude (float): Peak amplitude of the electric field.
        phase_correct (bool): Apply phase wrapping for periodic boundaries.
        longitudinal (str): None, 'E', or 'H' for longitudinal component.
        long_ratio (float): Ratio of longitudinal to transverse amplitude.

    Returns:
        fsrc (np.array): Flattened source vector for the solver.
    """
    theta = np.deg2rad(theta_deg)
    phi = np.deg2rad(phi_deg)
    phase_offset = np.deg2rad(phase_angle_deg)
    n_bg = 1.0
    k_bg = k0 * n_bg

    k_dir = np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta)
    ], dtype=np.complex128)
    k_hat = k_dir / np.linalg.norm(k_dir)
    kx, ky, kz = k_bg * k_dir

    alpha_pol = np.deg2rad(pol_angle_deg)
    e0 = np.array([np.cos(alpha_pol), np.sin(alpha_pol), 0.0], dtype=np.complex128)
    E_hat = e0 - np.vdot(e0, k_hat) * k_hat
    E_hat /= np.linalg.norm(E_hat)

    if longitudinal == 'E' and long_ratio != 0.0:
        E_hat = E_hat + long_ratio * k_hat
        E_hat /= np.linalg.norm(E_hat)

    H_hat = np.cross(k_hat, E_hat)
    H_hat /= np.linalg.norm(H_hat)

    if longitudinal == 'H' and long_ratio != 0.0:
        H_hat = H_hat + long_ratio * k_hat
        H_hat /= np.linalg.norm(H_hat)
        E_hat = np.cross(H_hat, k_hat)
        E_hat /= np.linalg.norm(E_hat)

    x = (np.arange(Nx) - Nx/2 + 0.5) * dx
    y = (np.arange(Ny) - Ny/2 + 0.5) * dy
    z = (np.arange(Nz) - Nz/2 + 0.5) * dz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    if phase_correct:
        z_min_phys = - (Nz/2) * dz
        L_phys = Nz * dz
        Z_wrapped = ((Z - z_min_phys) % L_phys) + z_min_phys
    else:
        Z_wrapped = Z

    phase_factor = np.exp(-1j*(kx*X + ky*Y + kz*Z_wrapped) + 1j*phase_offset)
    if phase_correct:
        z_min = np.min(z)
        correction = np.exp(-1j * kz * (Z - z_min))
        phase_factor *= correction

    # Apply cosine-squared taper mask
    total_mask = build_box_taper_mask(
        Nx, Ny, Nz, dx, dy, dz,
        npml=npml,
        fade_thickness=fade_thickness
    )

    Ex = amplitude * E_hat[0] * phase_factor * total_mask
    Ey = amplitude * E_hat[1] * phase_factor * total_mask
    Ez = amplitude * E_hat[2] * phase_factor * total_mask

    N_total = Nx * Ny * Nz
    fsrc = np.zeros(3 * N_total, dtype=np.complex128)
    fsrc[0:N_total] = Ex.ravel()
    fsrc[N_total:2*N_total] = Ey.ravel()
    fsrc[2*N_total:3*N_total] = Ez.ravel()

    print(f"Pol: {pol_angle_deg}°, longitudinal: {longitudinal}, ratio: {long_ratio}")
    print(f"E_hat: {E_hat}, H_hat: {H_hat}, Magnitude: {np.abs(E_hat)}, {np.abs(H_hat)}")
    print(f"Phase offset: {phase_angle_deg}°")

    return fsrc

def build_plane_wave(
    k0,
    Nx, Ny, Nz, dx, dy, dz,
    lam0, theta_deg, phi_deg,
    npml,  # PML thickness: (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi)
    pad_thickness,  # Padding between PML and where source goes to zero
    fade_thickness,  # Length of the cosine-squared taper
    pol_angle_deg=0.0,
    amplitude=1.0,
    phase_correct=False
):
    """
    Build a 3D incident plane wave field with explicit PML, padding, and fade parameters.

    Args:
        k0 (float): Wavenumber in vacuum.
        Nx, Ny, Nz (int): Grid dimensions.
        dx, dy, dz (float): Grid spacings.
        lam0 (float): Wavelength in vacuum.
        theta_deg, phi_deg (float): Propagation direction in degrees.
        npml (tuple): PML thicknesses (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi).
        pad_thickness (float): Padding distance between PML and where source goes to zero.
        fade_thickness (float): Length of the cosine-squared taper.
        pol_angle_deg (float): Polarization angle in degrees.
        amplitude (float): Peak amplitude of the electric field.
        phase_correct (bool): Apply phase wrapping for periodic boundaries.

    Returns:
        fsrc (np.array): Flattened source vector for the solver.
    """
    theta = np.deg2rad(theta_deg)
    phi = np.deg2rad(phi_deg)
    n_bg = 1.0
    k_bg = k0 * n_bg
    kx = k_bg * np.sin(theta) * np.cos(phi)
    ky = k_bg * np.sin(theta) * np.sin(phi)
    kz = k_bg * np.cos(theta)

    k_vec = np.array([kx, ky, kz])
    k_hat = k_vec / np.linalg.norm(k_vec)
    test_vec = np.array([0, 1, 0], dtype=np.float32)
    if abs(np.dot(test_vec, k_hat)) > 0.95:
        test_vec = np.array([1, 0, 0], dtype=np.float32)
    test_vec = test_vec - np.dot(test_vec, k_hat)*k_hat
    test_vec = test_vec / np.linalg.norm(test_vec)
    s_perp = np.cross(k_hat, test_vec)
    s_perp = s_perp / np.linalg.norm(s_perp)
    alpha_pol = np.deg2rad(pol_angle_deg)
    E_hat = np.cos(alpha_pol)*test_vec + np.sin(alpha_pol)*s_perp

    x = (np.arange(Nx) - Nx/2 + 0.5)*dx
    y = (np.arange(Ny) - Ny/2 + 0.5)*dy
    z = (np.arange(Nz) - Nz/2 + 0.5)*dz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    if phase_correct:
        z_min_phys = - (Nz/2)*dz
        L_phys = Nz*dz
        Z_wrapped = ((Z - z_min_phys) % L_phys) + z_min_phys
    else:
        Z_wrapped = Z
    phase = np.exp(-1j*(kx*X + ky*Y + kz*Z_wrapped))
    if phase_correct:
        z_min = np.min(z)
        correction = np.exp(1j*kz*(Z-z_min))
        phase *= correction

    # Apply cosine-squared taper mask
    total_mask = build_box_taper_mask(
        Nx, Ny, Nz, dx, dy, dz,
        npml=npml,
        fade_thickness=fade_thickness
    )

    Ex = amplitude * E_hat[0] * phase * total_mask
    Ey = amplitude * E_hat[1] * phase * total_mask
    Ez = amplitude * E_hat[2] * phase * total_mask

    N_total = Nx * Ny * Nz
    fsrc = np.zeros(3*N_total, dtype=np.complex128)
    fsrc[0:N_total] = Ex.ravel()
    fsrc[N_total:2*N_total] = Ey.ravel()
    fsrc[2*N_total:3*N_total] = Ez.ravel()
    return fsrc

def make_stencil_mask(
    Nx, Ny, Nz,
    dx, dy, dz,
    pad_x_lo=0.0, taper_x_lo=0.0,
    taper_x_hi=0.0, pad_x_hi=0.0,
    pad_y_lo=0.0, taper_y_lo=0.0,
    taper_y_hi=0.0, pad_y_hi=0.0,
    pad_z_lo=0.0, taper_z_lo=0.0,
    taper_z_hi=0.0, pad_z_hi=0.0
):
    """
    Return a 3D mask in [0..1] of shape (Nx,Ny,Nz).

    The mask applies cosine-squared/sine-squared tapers in x, y, z directions independently.
    For each direction (e.g., x):
    - wave=0 in bottom pad_x_lo, fade 0->1 over taper_x_lo,
    - 1 in the middle,
    - fade 1->0 over taper_x_hi, and 0 in top pad_x_hi.

    Similar for y and z. The final mask is the product of the 1D masks in each direction.
    """
    xvals = (np.arange(Nx) - Nx/2 + 0.5)*dx
    yvals = (np.arange(Ny) - Ny/2 + 0.5)*dy
    zvals = (np.arange(Nz) - Nz/2 + 0.5)*dz

    def window(vals, pad_lo, taper_lo, taper_hi, pad_hi):
        minv, maxv = vals[0], vals[-1]
        flat_length = maxv - minv - (pad_lo + pad_hi)
        if flat_length <= 0:
            return np.zeros_like(vals)
        taper_lo = min(taper_lo, flat_length / 2)
        taper_hi = min(taper_hi, flat_length / 2)
        v1_lo = minv + pad_lo
        v2_lo = v1_lo + taper_lo
        v1_hi = maxv - pad_hi
        v2_hi = v1_hi - taper_hi
        if v2_lo > v2_hi:
            return np.zeros_like(vals)
        mask = np.zeros_like(vals)
        for i, v in enumerate(vals):
            if v <= v1_lo:
                mask[i] = 0.0
            elif v <= v2_lo:
                mask[i] = np.sin((np.pi / 2) * (v - v1_lo) / taper_lo) ** 2 if taper_lo > 0 else 1.0
            elif v <= v2_hi:
                mask[i] = 1.0
            elif v <= v1_hi:
                mask[i] = np.cos((np.pi / 2) * (v - v2_hi) / taper_hi) ** 2 if taper_hi > 0 else 0.0
            else:
                mask[i] = 0.0
        return mask

    mask_x = window(xvals, pad_x_lo, taper_x_lo, taper_x_hi, pad_x_hi)
    mask_y = window(yvals, pad_y_lo, taper_y_lo, taper_y_hi, pad_y_hi)
    mask_z = window(zvals, pad_z_lo, taper_z_lo, taper_z_hi, pad_z_hi)

    MASK_X, MASK_Y, MASK_Z = np.meshgrid(mask_x, mask_y, mask_z, indexing='ij')
    total_mask = MASK_X * MASK_Y * MASK_Z
    return total_mask

def apply_stencil_mask(fsrc, Nx, Ny, Nz, mask):
    """
    Multiply a 3D field (Ex, Ey, Ez) by the given 3D mask in [0..1].

    Args:
        fsrc: (3*Nx*Ny*Nz,) array => the flattened field [Ex_3D, Ey_3D, Ez_3D]
        Nx, Ny, Nz: domain size
        mask: (Nx,Ny,Nz) array => the stencil multiplier in [0..1]

    Returns:
        fsrc_out: same shape as fsrc, after applying mask
    """
    N_total = Nx*Ny*Nz
    Ex_3d = fsrc[0:N_total].reshape((Nx, Ny, Nz))
    Ey_3d = fsrc[N_total:2*N_total].reshape((Nx, Ny, Nz))
    Ez_3d = fsrc[2*N_total:3*N_total].reshape((Nx, Ny, Nz))
    Ex_3d *= mask
    Ey_3d *= mask
    Ez_3d *= mask
    fsrc_out = np.zeros_like(fsrc)
    fsrc_out[0:N_total] = Ex_3d.ravel()
    fsrc_out[N_total:2*N_total] = Ey_3d.ravel()
    fsrc_out[2*N_total:3*N_total] = Ez_3d.ravel()
    return fsrc_out

def apply_stencil_mask_single(field_3d, mask_3d):
    """
    Multiply a single 3D field by a 3D mask.

    Args:
        field_3d: (Nx, Ny, Nz) array
        mask_3d: (Nx, Ny, Nz) array in [0..1]

    Returns:
        field_3d * mask_3d
    """
    return field_3d * mask_3d

def optimal_stencil_mask(Nx, Ny, Nz, dx, dy, dz,
                        r_inner, r_outer, z_pad_lo, z_taper_lo, z_taper_hi, z_pad_hi):
    x = (np.arange(Nx) - Nx/2 + 0.5)*dx
    y = (np.arange(Ny) - Ny/2 + 0.5)*dy
    z = (np.arange(Nz) - Nz/2 + 0.5)*dz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    R = np.sqrt(X**2 + Y**2)
    radial_mask = np.ones_like(R)
    radial_mask[R >= r_outer] = 0
    transition_zone = (R >= r_inner) & (R < r_outer)
    radial_mask[transition_zone] = np.cos(
        (np.pi / 2) * (R[transition_zone] - r_inner) / (r_outer - r_inner)
    )**2

    z_mask = np.ones_like(Z)
    z_min, z_max = np.min(z), np.max(z)
    z_lo_transition_start = z_min + z_pad_lo
    z_lo_transition_end = z_lo_transition_start + z_taper_lo
    idx_lo = (Z >= z_lo_transition_start) & (Z <= z_lo_transition_end)
    z_mask[Z < z_lo_transition_start] = 0
    z_mask[idx_lo] = np.sin(
        (np.pi / 2) * (Z[idx_lo] - z_lo_transition_start) / z_taper_lo
    )**2
    z_hi_transition_end = z_max - z_pad_hi
    z_hi_transition_start = z_hi_transition_end - z_taper_hi
    idx_hi = (Z >= z_hi_transition_start) & (Z <= z_hi_transition_end)
    z_mask[Z > z_hi_transition_end] = 0
    z_mask[idx_hi] = np.cos(
        (np.pi / 2) * (Z[idx_hi] - z_hi_transition_start) / z_taper_hi
    )**2

    mask = radial_mask * z_mask
    return mask

def build_general_taper_mask(
    Nx, Ny, Nz, dx, dy, dz,
    k_hat, beam_center=(0.0, 0.0, 0.0),
    perp_inner=0.0, perp_fade_thickness=1e-6,
    long_inner=0.0, long_fade_thickness=1e-6
):
    """
    Builds a 3D cosine-squared taper mask for a beam propagating along k_hat.
    Includes perpendicular (radial) and longitudinal tapers to fade to 0 before PML.

    Args:
        Nx, Ny, Nz (int): Grid dimensions.
        dx, dy, dz (float): Grid spacings.
        k_hat (np.array): Unit vector along propagation direction.
        beam_center (tuple): (x, y, z) center of the beam.
        perp_inner (float): Untapered radius perpendicular to k_hat.
        perp_fade_thickness (float): Fade thickness for perpendicular taper.
        long_inner (float): Untapered length along k_hat (symmetric around center).
        long_fade_thickness (float): Fade thickness for longitudinal taper (each end).

    Returns:
        total_mask (np.array): 3D mask (Nx, Ny, Nz) in [0..1].
    """
    x = (np.arange(Nx) - Nx/2 + 0.5) * dx
    y = (np.arange(Ny) - Ny/2 + 0.5) * dy
    z = (np.arange(Nz) - Nz/2 + 0.5) * dz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    xc, yc, zc = beam_center
    Rx = X - xc
    Ry = Y - yc
    Rz = Z - zc

    r_dot_khat = Rx * k_hat[0] + Ry * k_hat[1] + Rz * k_hat[2]
    r_sq = Rx**2 + Ry**2 + Rz**2
    r_perp_sq = r_sq - r_dot_khat**2
    r_perp = np.sqrt(np.maximum(r_perp_sq, 0))

    perp_outer = perp_inner + perp_fade_thickness
    mask_perp = np.ones_like(r_perp)
    transition_zone_perp = (r_perp >= perp_inner) & (r_perp < perp_outer)
    if perp_fade_thickness > 1e-12:
        mask_perp[transition_zone_perp] = np.cos(
            (np.pi / 2) * (r_perp[transition_zone_perp] - perp_inner) / perp_fade_thickness
        )**2
    mask_perp[r_perp >= perp_outer] = 0

    long_half_inner = long_inner / 2
    long_outer_half = long_half_inner + long_fade_thickness
    s_long = np.abs(r_dot_khat)
    mask_long = np.ones_like(s_long)
    transition_zone_long = (s_long >= long_half_inner) & (s_long < long_outer_half)
    if long_fade_thickness > 1e-12:
        mask_long[transition_zone_long] = np.cos(
            (np.pi / 2) * (s_long[transition_zone_long] - long_half_inner) / long_fade_thickness
        )**2
    mask_long[s_long >= long_outer_half] = 0

    total_mask = mask_perp * mask_long
    return total_mask

def build_box_taper_mask(
    Nx, Ny, Nz, dx, dy, dz,
    npml,
    fade_thickness
):
    """
    Builds a 3D cosine-squared/sine-squared taper mask that fades near all PML boundaries
    (low/high in x, y, z), ensuring tapering on all sides independently of propagation direction.

    Args:
        Nx, Ny, Nz (int): Grid dimensions.
        dx, dy, dz (float): Grid spacings.
        npml (tuple): PML thicknesses (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi).
        fade_thickness (float): Thickness over which to fade (e.g., 2 * wavelength).

    Returns:
        total_mask (np.array): 3D mask (Nx, Ny, Nz) in [0..1].
    """
    xvals = (np.arange(Nx) - Nx / 2 + 0.5) * dx
    yvals = (np.arange(Ny) - Ny / 2 + 0.5) * dy
    zvals = (np.arange(Nz) - Nz / 2 + 0.5) * dz

    pml_x_lo, pml_x_hi, pml_y_lo, pml_y_hi, pml_z_lo, pml_z_hi = npml

    def window(vals, d, pml_lo, pml_hi, fade):
        minv, maxv = vals[0], vals[-1]
        flat_length = maxv - minv - (pml_lo + pml_hi) * d
        if flat_length < 0:
            return np.zeros_like(vals)
        fade = min(fade, flat_length / 2)
        v1_lo = minv + pml_lo * d
        v2_lo = v1_lo + fade
        v1_hi = maxv - pml_hi * d
        v2_hi = v1_hi - fade
        if v2_lo > v2_hi:
            return np.zeros_like(vals)
        mask = np.zeros_like(vals)
        for i, v in enumerate(vals):
            if v <= v1_lo:
                mask[i] = 0.0
            elif v <= v2_lo:
                mask[i] = np.sin((np.pi / 2) * (v - v1_lo) / fade) ** 2 if fade > 0 else 1.0
            elif v <= v2_hi:
                mask[i] = 1.0
            elif v <= v1_hi:
                mask[i] = np.cos((np.pi / 2) * (v - v2_hi) / fade) ** 2 if fade > 0 else 0.0
            else:
                mask[i] = 0.0
        return mask

    mask_x = window(xvals, dx, pml_x_lo, pml_x_hi, fade_thickness)
    mask_y = window(yvals, dy, pml_y_lo, pml_y_hi, fade_thickness)
    mask_z = window(zvals, dz, pml_z_lo, pml_z_hi, fade_thickness)

    MASK_X, MASK_Y, MASK_Z = np.meshgrid(mask_x, mask_y, mask_z, indexing='ij')
    total_mask = MASK_X * MASK_Y * MASK_Z
    return total_mask

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    Nx, Ny, Nz = 100, 100, 100
    dx = dy = dz = 1e-6
    lam0 = 500e-9
    k0 = 2 * np.pi / lam0
    theta_list = [0, 45, 90, 135, 190]
    phi_list = [0, 90, 360]
    npml = (10, 10, 10, 10, 10, 10)  # Example PML thickness
    pad_thickness = 2e-6  # 2 microns padding
    fade_thickness = 2 * lam0  # Fade over 2 wavelengths

    xvals = (np.arange(Nx) - Nx/2 + 0.5) * dx
    yvals = (np.arange(Ny) - Ny/2 + 0.5) * dy
    zvals = (np.arange(Nz) - Nz/2 + 0.5) * dz

    nrows = len(theta_list)
    ncols = len(phi_list)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 4*nrows), constrained_layout=True)

    for i, theta_deg in enumerate(theta_list):
        for j, phi_deg in enumerate(phi_list):
            fsrc = build_plane_wave(
                k0, Nx, Ny, Nz, dx, dy, dz,
                lam0, theta_deg, phi_deg,
                npml=npml,
                pad_thickness=pad_thickness,
                fade_thickness=fade_thickness,
                pol_angle_deg=0.0,
                amplitude=1.0,
                phase_correct=False
            )
            N_total = Nx * Ny * Nz
            Ex = fsrc[0:N_total].reshape((Nx, Ny, Nz))
            z_slice = Nz // 2
            Ex_slice = np.abs(Ex[:, :, z_slice])

            if nrows > 1 and ncols > 1:
                ax = axes[i, j]
            else:
                ax = axes[max(i, j)]
            im = ax.imshow(Ex_slice, extent=(xvals[0]*1e6, xvals[-1]*1e6,
                                             yvals[0]*1e6, yvals[-1]*1e6),
                           origin='lower', cmap='viridis')
            ax.set_title(f"Theta={theta_deg}°, Phi={phi_deg}°")
            ax.set_xlabel("x (µm)")
            ax.set_ylabel("y (µm)")
            fig.colorbar(im, ax=ax)

    plt.suptitle("Magnitude of Eₓ for Incident Plane Waves", fontsize=16)
    plt.show()