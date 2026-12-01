from tm2d.templates.density import make_density_template_rotation_matrix


def get_zyz_euler_rotation_matrix(angles):
    """(N, 4, 4) matrices for ZYZ Euler angles (phi, theta, psi) [deg], shape (N, 3).

    This is tm2d's own matrix (tm2d.templates.density.make_density_template_rotation_matrix), so that tm2d-utils and
    the templates cannot drift apart: [:, :3, :3] is the transpose of R = Rz(phi) Ry(theta) Rz(psi)."""
    return make_density_template_rotation_matrix(angles)
