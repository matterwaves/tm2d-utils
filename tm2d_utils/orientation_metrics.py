import numpy as np

from tm2d.templates.density import make_density_template_rotation_matrix


__all__ = [
    'euler_to_rotation_matrix',
    'rotation_geodesic_error',
    'euler_geodesic_error',
    'point_group_symmetry_matrices',
    'filter_library_by_geodesic_distance',
]


def euler_to_rotation_matrix(angles):
    """The matrix M = R^T for ZYZ Euler angles (phi, theta, psi) = (rot, tilt, psi) [deg] in tm2d's (RELION's)
    convention, R = Rz(phi) Ry(theta) Rz(psi). M is what the templates apply to the model: the projected position of
    an atom r is the first two components of M r.

    angles of shape (3,) give (3, 3); (N, 3) give (N, 3, 3). The values are tm2d's own matrix
    (tm2d.templates.density.make_density_template_rotation_matrix, float32 for the shaders) as float64, so that the
    metrics and the templates cannot drift apart."""

    angles = np.asarray(angles, dtype=np.float32)

    if angles.shape == (3,):
        return euler_to_rotation_matrix(angles[None, :])[0]

    if angles.ndim != 2 or angles.shape[1] != 3:
        raise ValueError('angles must have shape (3,) or (N, 3), ordered as [phi, theta, psi].')

    return make_density_template_rotation_matrix(angles)[:, :3, :3].astype(np.float64)


def _geodesic_angle(matrix_0, matrix_1, degrees):
    """Rotation angle theta of Q = matrix_0^T matrix_1 for rotation matrices of shape (..., 3, 3), as
    atan2(sin theta, cos theta) with sin theta = |Q - Q^T|_F / (2 sqrt 2) and cos theta = (tr Q - 1) / 2.
    arccos((tr Q - 1) / 2) alone loses half the digits near 0; the antisymmetric part keeps them, and identical
    matrices give exactly 0 (Q is then symmetric)."""

    q = np.swapaxes(matrix_0, -1, -2) @ matrix_1
    sin_angle = np.linalg.norm(q - np.swapaxes(q, -1, -2), axis=(-2, -1)) / (2.0 * np.sqrt(2.0))
    cos_angle = (np.trace(q, axis1=-2, axis2=-1) - 1.0) / 2.0
    angle = np.arctan2(sin_angle, cos_angle)
    return np.rad2deg(angle) if degrees else angle


def rotation_geodesic_error(rotation_matrix_0, rotation_matrix_1, degrees=True):
    """Geodesic distance between two rotation matrices: the angle of the rotation that takes one to the other.

    The inputs may be shape (3, 3), giving a float, or batched shape (N, 3, 3), giving N distances. The distance
    between R0 and R1 equals that between R0^T and R1^T, so either convention may be passed (both inputs the same)."""

    rotation_matrix_0 = np.asarray(rotation_matrix_0, dtype=np.float64)
    rotation_matrix_1 = np.asarray(rotation_matrix_1, dtype=np.float64)

    if rotation_matrix_0.shape != rotation_matrix_1.shape:
        raise ValueError('rotation_matrix_0 and rotation_matrix_1 must have the same shape.')

    if rotation_matrix_0.shape == (3, 3):
        return float(_geodesic_angle(rotation_matrix_0, rotation_matrix_1, degrees))

    if rotation_matrix_0.ndim == 3 and rotation_matrix_0.shape[1:] == (3, 3):
        return _geodesic_angle(rotation_matrix_0, rotation_matrix_1, degrees)

    raise ValueError('rotation matrices must have shape (3, 3) or (N, 3, 3).')


def euler_geodesic_error(
    angles_0,
    angles_1,
    symmetry='C1',
    degrees=True,
    symmetry_side='right',
    sym_ops=None,
):
    """Symmetry-aware geodesic error between Euler-angle orientations (phi, theta, psi) [deg].

    angles_0 and angles_1 are each (3,) or (N, 3) and broadcast against each other (pairwise for two (N, 3) arrays,
    one pose against many for (3,) and (N, 3)). Two (3,) inputs give a float, otherwise N errors.

    The error is the minimum over the symmetry operators S of the angle between M0 and the equivalent of M1, with
    M = R^T from euler_to_rotation_matrix:
        'right' (default): M1 S. S acts on the model, so this is the symmetry of the particle: poses related by it give
            the same projection (for C4 about z, phi and phi - 90 are equivalent).
        'left': S M1. S acts in the frame of the image (for C4 about z, psi and psi + 90 are equivalent).
    sym_ops (M, 3, 3), if given, replaces the operators of `symmetry`."""

    angles_0 = np.asarray(angles_0, dtype=np.float64)
    angles_1 = np.asarray(angles_1, dtype=np.float64)

    for angles in (angles_0, angles_1):
        if angles.ndim not in (1, 2) or angles.shape[-1] != 3:
            raise ValueError('angles_0 and angles_1 must have shape (3,) or (N, 3).')

    scalar_input = angles_0.ndim == 1 and angles_1.ndim == 1

    try:
        angles_0, angles_1 = np.broadcast_arrays(np.atleast_2d(angles_0), np.atleast_2d(angles_1))
    except ValueError:
        raise ValueError(f'angles_0 {angles_0.shape} and angles_1 {angles_1.shape} do not broadcast.') from None

    if sym_ops is None:
        sym_ops = point_group_symmetry_matrices(symmetry)
    else:
        sym_ops = np.asarray(sym_ops, dtype=np.float64)

    if sym_ops.ndim != 3 or sym_ops.shape[1:] != (3, 3):
        raise ValueError('sym_ops must have shape (M, 3, 3).')

    if symmetry_side not in ('right', 'left'):
        raise ValueError("symmetry_side must be either 'right' or 'left'.")

    matrix_0 = euler_to_rotation_matrix(angles_0)[:, None, :, :]                    # (N, 1, 3, 3)
    matrix_1 = euler_to_rotation_matrix(angles_1)[:, None, :, :]
    if symmetry_side == 'right':
        equivalent_matrix_1 = matrix_1 @ sym_ops[None, :, :, :]                     # (N, M, 3, 3)
    else:
        equivalent_matrix_1 = sym_ops[None, :, :, :] @ matrix_1

    errors = _geodesic_angle(matrix_0, equivalent_matrix_1, degrees).min(axis=1)

    return float(errors[0]) if scalar_input else errors


def filter_library_by_geodesic_distance(
    library,
    pose,
    max_distance,
    symmetry='C1',
    symmetry_side='right',
    sym_ops=None,
    degrees=True,
):
    """(subset, mask): the poses of library (N, 3) whose symmetry-aware geodesic distance to pose (3,) is at most
    max_distance, and the (N,) boolean mask that selects them. Poses are Euler angles (phi, theta, psi) [deg];
    max_distance is in [deg], or [rad] with degrees=False. symmetry, symmetry_side, and sym_ops as in
    euler_geodesic_error: the point group ('C1' by default, 'C4', 'D2', 'O', ...), the side its operators act on
    ('right' by default, the symmetry of the particle), and precomputed operators (M, 3, 3) that replace those of
    symmetry."""

    library = np.asarray(library, dtype=np.float64)
    pose = np.asarray(pose, dtype=np.float64)

    if library.ndim != 2 or library.shape[1] != 3:
        raise ValueError('library must have shape (N, 3).')
    if pose.shape != (3,):
        raise ValueError('pose must have shape (3,).')

    if sym_ops is None:
        sym_ops = point_group_symmetry_matrices(symmetry)
    else:
        sym_ops = np.asarray(sym_ops, dtype=np.float64)

    distances = euler_geodesic_error(
        library,
        pose[None, :],
        symmetry=symmetry,
        degrees=degrees,
        symmetry_side=symmetry_side,
        sym_ops=sym_ops,
    )

    mask = distances <= max_distance
    return library[mask], mask


def point_group_symmetry_matrices(symmetry):
    """The proper rotations of a point group as (M, 3, 3) matrices, the identity first. symmetry (case ignored): 'Cn'
    (n operators), 'Dn' (2n), 'T' (12), 'O' (24), or 'I' (60). The n-fold axis of Cn and Dn is z; the twofold axes of
    Dn lie in the xy plane, the first along x."""

    symmetry = symmetry.upper()

    if len(symmetry) < 1:
        raise ValueError('symmetry must be a non-empty string.')

    symmetry_type = symmetry[0]
    symmetry_number = int(symmetry[1:]) if len(symmetry) > 1 else None

    if symmetry_type == 'C':
        if symmetry_number is None or symmetry_number < 1:
            raise ValueError('C symmetry must be written like C1, C2, C7, ...')

        return _cyclic_symmetry_matrices(symmetry_number)

    if symmetry_type == 'D':
        if symmetry_number is None or symmetry_number < 1:
            raise ValueError('D symmetry must be written like D1, D2, D7, ...')

        return _dihedral_symmetry_matrices(symmetry_number)

    if symmetry_type == 'T':
        return _tetrahedral_symmetry_matrices()

    if symmetry_type == 'O':
        return _octahedral_symmetry_matrices()

    if symmetry_type == 'I':
        return _icosahedral_symmetry_matrices()

    raise ValueError('symmetry must be one of Cn, Dn, T, O, or I.')


def _cyclic_symmetry_matrices(n):
    return np.stack([
        _rotation_z(2.0 * np.pi * k / n)
        for k in range(n)
    ], axis=0)


def _dihedral_symmetry_matrices(n):
    cyclic_ops = [
        _rotation_z(2.0 * np.pi * k / n)
        for k in range(n)
    ]

    twofold_ops = [
        _rotation_z(2.0 * np.pi * k / n) @ _rotation_x(np.pi)
        for k in range(n)
    ]

    return np.stack(cyclic_ops + twofold_ops, axis=0)


def _tetrahedral_symmetry_matrices():
    """Proper rotational symmetry group of a tetrahedron. Returns 12 rotations."""

    generators = [
        _axis_angle_matrix([1.0, 1.0, 1.0], 2.0 * np.pi / 3.0),
        _rotation_x(np.pi),
    ]

    sym_ops = _close_rotation_group(generators)

    if sym_ops.shape[0] != 12:
        raise RuntimeError(f'Expected 12 tetrahedral symmetries, got {sym_ops.shape[0]}.')

    return sym_ops


def _octahedral_symmetry_matrices():
    """Proper rotational symmetry group of a cube/octahedron. Returns 24 rotations."""

    generators = [
        _rotation_z(np.pi / 2.0),
        _axis_angle_matrix([1.0, 1.0, 1.0], 2.0 * np.pi / 3.0),
    ]

    sym_ops = _close_rotation_group(generators)

    if sym_ops.shape[0] != 24:
        raise RuntimeError(f'Expected 24 octahedral symmetries, got {sym_ops.shape[0]}.')

    return sym_ops


def _icosahedral_symmetry_matrices():
    """Proper rotational symmetry group of an icosahedron. Returns 60 rotations.

    The construction uses the vertices of a conventional icosahedron and
    finds all proper rotations that map the vertex set onto itself."""

    golden_ratio = (1.0 + np.sqrt(5.0)) / 2.0

    vertices = []

    for sign_1 in (-1.0, 1.0):
        for sign_2 in (-1.0, 1.0):
            vertices.append([0.0, sign_1, sign_2 * golden_ratio])
            vertices.append([sign_1, sign_2 * golden_ratio, 0.0])
            vertices.append([sign_1 * golden_ratio, 0.0, sign_2])

    vertices = np.asarray(vertices, dtype=np.float64)
    vertices /= np.linalg.norm(vertices, axis=1)[:, None]

    reference_vertex = vertices[0]

    dots = vertices @ reference_vertex
    neighbor_dot = np.max(dots[dots < 1.0 - 1e-8])

    reference_neighbor_index = np.where(np.isclose(dots, neighbor_dot, atol=1e-8))[0][0]
    reference_neighbor = vertices[reference_neighbor_index]

    reference_frame = _frame_from_two_vectors(reference_vertex, reference_neighbor)

    sym_ops = []

    for vertex_index in range(vertices.shape[0]):
        target_vertex = vertices[vertex_index]

        target_dots = vertices @ target_vertex
        target_neighbor_indices = np.where(
            np.isclose(target_dots, neighbor_dot, atol=1e-8)
        )[0]

        for target_neighbor_index in target_neighbor_indices:
            target_neighbor = vertices[target_neighbor_index]
            target_frame = _frame_from_two_vectors(target_vertex, target_neighbor)

            rotation_matrix = target_frame @ reference_frame.T

            if np.linalg.det(rotation_matrix) < 0:
                continue

            mapped_vertices = vertices @ rotation_matrix.T

            distance_matrix = np.linalg.norm(
                mapped_vertices[:, None, :] - vertices[None, :, :],
                axis=2,
            )

            max_nearest_distance = np.max(np.min(distance_matrix, axis=1))

            if max_nearest_distance > 1e-6:
                continue

            if _matrix_is_new(rotation_matrix, sym_ops):
                sym_ops.append(rotation_matrix)

    sym_ops = np.stack(sym_ops, axis=0)

    if sym_ops.shape[0] != 60:
        raise RuntimeError(f'Expected 60 icosahedral symmetries, got {sym_ops.shape[0]}.')

    return sym_ops


def _frame_from_two_vectors(vector_0, vector_1):
    vector_0 = np.asarray(vector_0, dtype=np.float64)
    vector_1 = np.asarray(vector_1, dtype=np.float64)

    e0 = vector_0 / np.linalg.norm(vector_0)

    e1 = vector_1 - np.dot(vector_1, e0) * e0
    e1 /= np.linalg.norm(e1)

    e2 = np.cross(e0, e1)

    return np.stack([e0, e1, e2], axis=1)


def _close_rotation_group(generators, atol=1e-8):
    """Generate a finite rotation group from generator matrices."""

    matrices = [np.eye(3, dtype=np.float64)]

    changed = True

    while changed:
        changed = False

        current_matrices = list(matrices)

        for matrix in current_matrices:
            for generator in generators:
                candidates = [
                    matrix @ generator,
                    generator @ matrix,
                ]

                for candidate in candidates:
                    if _matrix_is_new(candidate, matrices, atol=atol):
                        matrices.append(candidate)
                        changed = True

    return np.stack(matrices, axis=0)


def _matrix_is_new(matrix, matrices, atol=1e-8):
    return not any(np.allclose(matrix, existing_matrix, atol=atol) for existing_matrix in matrices)


def _axis_angle_matrix(axis, angle_rad):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)

    x, y, z = axis

    cos_angle = np.cos(angle_rad)
    sin_angle = np.sin(angle_rad)
    one_minus_cos = 1.0 - cos_angle

    return np.array([
        [
            cos_angle + x * x * one_minus_cos,
            x * y * one_minus_cos - z * sin_angle,
            x * z * one_minus_cos + y * sin_angle,
        ],
        [
            y * x * one_minus_cos + z * sin_angle,
            cos_angle + y * y * one_minus_cos,
            y * z * one_minus_cos - x * sin_angle,
        ],
        [
            z * x * one_minus_cos - y * sin_angle,
            z * y * one_minus_cos + x * sin_angle,
            cos_angle + z * z * one_minus_cos,
        ],
    ], dtype=np.float64)


def _rotation_x(angle_rad):
    cos_angle = np.cos(angle_rad)
    sin_angle = np.sin(angle_rad)

    return np.array([
        [1.0, 0.0, 0.0],
        [0.0, cos_angle, -sin_angle],
        [0.0, sin_angle, cos_angle],
    ], dtype=np.float64)


def _rotation_z(angle_rad):
    cos_angle = np.cos(angle_rad)
    sin_angle = np.sin(angle_rad)

    return np.array([
        [cos_angle, -sin_angle, 0.0],
        [sin_angle, cos_angle, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)