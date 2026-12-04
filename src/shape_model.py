import logging

import numpy as np
import trimesh
from skimage.measure import marching_cubes

logger = logging.getLogger(__name__)


class MeshGenerationError(RuntimeError):
    """Raised when no valid mesh is obtained up to the maximum resolution."""


# ---------------------------------------------------------------------------
# Field
# ---------------------------------------------------------------------------

def superellipsoid_inside_outside(points, axes, eps1=1.0):
    """Inside-outside function of an origin-centered superellipsoid.

    G = (|x/a|^2 + |y/b|^2)^(1/eps1) + |z/c|^(2/eps1), i.e. Barr's superellipsoid
    with a round cross-section (longitude exponent fixed at 1). G < 1 inside,
    G = 1 on the surface, G > 1 outside. eps1 = 1 is an ordinary ellipsoid.

    Args:
        points (np.ndarray): Query points, shape (N, 3).
        axes (array-like): Semi-axes (a, b, c) along x, y, z.
        eps1 (float, optional): Latitude (pole-to-pole profile) exponent.
            1 is an ellipsoid; >1 gives increasingly top-shaped bodies with an
            equatorial edge. Defaults to 1.0.

    Returns:
        np.ndarray: G for each point, shape (N,).
    """
    q = np.abs(points / np.asarray(axes, dtype=float))
    xy = q[:, 0] ** 2 + q[:, 1] ** 2
    return xy ** (1.0 / eps1) + q[:, 2] ** (2.0 / eps1)


def superellipsoid_field(points, axes, eps1=1.0):
    """Radial signed-distance field of a superellipsoid.

    f = |x| (1 - G^(-eps1/2)), i.e. |x| minus the center-to-surface distance
    along the ray through x. Because G is homogeneous of degree 2/eps1, that
    distance is |x| G^(-eps1/2) in closed form. The sign is correct everywhere,
    the value is exact on the surface, and close to the true distance near it.

    Args:
        points (np.ndarray): Query points, shape (N, 3).
        axes (array-like): Semi-axes (a, b, c) along x, y, z.
        eps1 (float, optional): Latitude exponent. Defaults to 1.0.

    Returns:
        np.ndarray: Field value for each point, shape (N,). Negative inside.
    """
    rho = np.linalg.norm(points, axis=1)
    G = np.maximum(superellipsoid_inside_outside(points, axes, eps1), 1e-300)
    f = rho * (1.0 - G ** (-eps1 / 2.0))
    return np.where(rho < 1e-12, -np.min(axes), f)  # guard the exact center


def smooth_min(fa, fb, k):
    """Quadratic smooth minimum of two fields (smooth implicit union).

    Equals min(fa, fb) wherever |fa - fb| >= k, and subtracts up to k / 4 where
    the two fields are equal, which fills the crease between the shapes.

    Args:
        fa (np.ndarray): First field values.
        fb (np.ndarray): Second field values, same shape as fa.
        k (float): Blend width in field units. k <= 0 gives the hard union.

    Returns:
        np.ndarray: Blended field, same shape as fa.
    """
    if k <= 0:
        return np.minimum(fa, fb)
    h = np.maximum(k - np.abs(fa - fb), 0.0)
    return np.minimum(fa, fb) - h * h / (4.0 * k)


def radial_extent(axes, u, eps1=1.0):
    """Distance from a superellipsoid's center to its surface along a direction.

    Args:
        axes (array-like): Semi-axes (a, b, c) along x, y, z.
        u (np.ndarray): Unit direction vector, shape (3,).
        eps1 (float, optional): Latitude exponent. Defaults to 1.0.

    Returns:
        float: Center-to-surface distance along u.
    """
    G = superellipsoid_inside_outside(u[None, :], axes, eps1)[0]
    return G ** (-eps1 / 2.0)


# ---------------------------------------------------------------------------
# Lobe placement
# ---------------------------------------------------------------------------

def separation_direction(theta, phi):
    """Unit separation direction in lobe A's frame.

    Args:
        theta (float): Elevation above lobe A's equatorial (x-y) plane [rad].
            0 puts the separation in the equatorial plane.
        phi (float): Azimuth from lobe A's long (x) axis [rad]. 0 puts the
            separation along the long axis.

    Returns:
        np.ndarray: Unit vector u, shape (3,).
    """
    return np.array([np.cos(theta) * np.cos(phi),
                     np.cos(theta) * np.sin(phi),
                     np.sin(theta)])


def rot_y(angle):
    """Right-handed (active) rotation matrix about the y axis.

    Args:
        angle (float): Rotation angle [rad].

    Returns:
        np.ndarray: Rotation matrix, shape (3, 3).
    """
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(angle):
    """Right-handed (active) rotation matrix about the z axis.

    Args:
        angle (float): Rotation angle [rad].

    Returns:
        np.ndarray: Rotation matrix, shape (3, 3).
    """
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def tilt_rotation(phi, tau):
    """Rotation of lobe B relative to lobe A.

    Pitches lobe B by tau about the axis perpendicular to both the separation
    direction and lobe A's z axis. That axis, z x u normalized, is
    (-sin(phi), cos(phi), 0) for any elevation, i.e. the y axis yawed by phi, so
    Q = Rz(phi) Ry(tau) Rz(-phi). The body-to-lobe-B direction cosine matrix is
    Q^T, a 3-2-3 sequence (phi, tau, -phi). For an end-to-end join along x, a
    positive tau pitches lobe B's long axis toward -z.

    Args:
        phi (float): Azimuth of the separation direction [rad].
        tau (float): Tilt angle [rad].

    Returns:
        np.ndarray: Rotation matrix Q, shape (3, 3). Lobe B's body axes are the
            columns of Q, expressed in lobe A's frame.
    """
    return rot_z(phi) @ rot_y(tau) @ rot_z(-phi)


def separation_vector(axes_A, axes_B, u, s, Q=np.eye(3), eps1=1.0):
    """Offset of lobe B's center from lobe A's center.

    The length is s times the touching distance along u (the sum of each lobe's
    center-to-surface distance along u), so s < 1 always keeps the two lobes
    overlapping along the line of centers (one connected body).

    Args:
        axes_A (array-like): Lobe A semi-axes (a, b, c).
        axes_B (array-like): Lobe B semi-axes (a, b, c), in lobe B's own frame.
        u (np.ndarray): Unit separation direction in lobe A's frame, shape (3,).
        s (float): Separation as a fraction of the touching distance (0 to <1).
        Q (np.ndarray, optional): Lobe B's rotation (see tilt_rotation).
            Defaults to identity.
        eps1 (float, optional): Lobe A's latitude exponent; lobe B is an
            ellipsoid. Defaults to 1.0.

    Returns:
        np.ndarray: Separation vector d, shape (3,).
    """
    d_touch = radial_extent(axes_A, u, eps1) + radial_extent(axes_B, Q.T @ u)
    return s * d_touch * u


def semi_axes_from_ratios(ba_A, cb_A, a_B, ba_B, cb_B):
    """Convert sampled axis ratios to semi-axes (all in units of a_A = 1).

    Args:
        ba_A (float): Lobe A b/a.
        cb_A (float): Lobe A c/b.
        a_B (float): Lobe B semi-major axis, in units of a_A.
        ba_B (float): Lobe B b/a.
        cb_B (float): Lobe B c/b.

    Returns:
        dict: Keyword arguments b_A, c_A, a_B, b_B, c_B for body_mesh.
    """
    b_A = ba_A
    b_B = ba_B * a_B
    return dict(b_A=b_A, c_A=cb_A * b_A, a_B=a_B, b_B=b_B, c_B=cb_B * b_B)


# ---------------------------------------------------------------------------
# Mesh generation
# ---------------------------------------------------------------------------

def _extract_mesh(axes_A, axes_B, d, Q, k_abs, eps1, resolution):
    """Evaluate the body field on a grid and extract its zero level set.

    Args:
        axes_A (np.ndarray): Lobe A semi-axes, shape (3,).
        axes_B (np.ndarray): Lobe B semi-axes in its own frame, shape (3,).
        d (np.ndarray): Separation vector, shape (3,).
        Q (np.ndarray): Lobe B rotation, shape (3, 3).
        k_abs (float): Blend width in field units.
        eps1 (float): Lobe A latitude exponent.
        resolution (int): Grid cells along the longest side of the box.

    Returns:
        trimesh.Trimesh: Mesh in lobe A's frame (not normalized).
    """
    # Bounding box of both lobes, padded so the surface never touches the edge.
    # Lobe A's surface satisfies |x| <= a, |y| <= b, |z| <= c for any eps1.
    # Half-widths of the rotated ellipsoid's axis-aligned box: sqrt(sum_j (Q_ij a_j)^2).
    # The blend only adds material within k_abs of both lobes, so k_abs bounds it.
    half_B = np.sqrt(((Q * axes_B) ** 2).sum(axis=1))
    pad = 0.1 * max(axes_A.max(), axes_B.max()) + k_abs
    lo = np.minimum(-axes_A, d - half_B) - pad
    hi = np.maximum(axes_A, d + half_B) + pad
    step = (hi - lo).max() / resolution
    nx, ny, nz = np.ceil((hi - lo) / step).astype(int) + 1

    x = lo[0] + step * np.arange(nx)
    y = lo[1] + step * np.arange(ny)
    z = lo[2] + step * np.arange(nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    pts = np.c_[X.ravel(), Y.ravel(), Z.ravel()]

    fA = superellipsoid_field(pts, axes_A, eps1)
    fB = superellipsoid_field((pts - d) @ Q, axes_B)  # rows of (x - d) Q = Q^T (x - d)
    F = smooth_min(fA, fB, k_abs).reshape(X.shape)

    verts, faces, _, _ = marching_cubes(F, level=0.0, spacing=(step,) * 3)
    mesh = trimesh.Trimesh(vertices=verts + lo, faces=faces, process=True)
    if mesh.volume < 0:          # make normals point outward
        mesh.invert()
    return mesh


def mesh_is_valid(mesh):
    """Check that a mesh is a single closed, consistently oriented body.

    Args:
        mesh (trimesh.Trimesh): Mesh to check.

    Returns:
        tuple[bool, str]: (valid, reason). reason is "" when valid.
    """
    if not mesh.is_watertight:
        return False, "not watertight"
    if not mesh.is_winding_consistent:
        return False, "inconsistent winding"
    if mesh.volume <= 0:
        return False, "non-positive volume"
    if mesh.body_count != 1:
        return False, f"{mesh.body_count} disconnected pieces"
    return True, ""


def body_mesh(b_A, c_A, a_B, b_B, c_B, theta, phi, s, k, tau=0.0, eps1=1.0,
              scale=1.0, resolution=96, max_resolution=192, return_info=False):
    """Build the double-lobe body as a triangle mesh.

    Evaluates the smooth-union field on a grid covering both lobes and extracts
    its zero level set with marching cubes. If the mesh is not a single closed
    body (e.g. a pinched neck or a thin lobe under-resolved by the grid), the
    resolution is increased by 1.5x until max_resolution is reached.

    The mesh is translated so its center of mass (uniform density) is at the
    origin, without rotation, so the spin axis is the mesh z axis through the
    origin and the axes stay parallel to lobe A's. It is then scaled so that
    lobe A's semi-major axis equals `scale`. To normalize to unit enclosing
    radius instead, divide by the returned radius:
    mesh.apply_scale(1 / info["radius"]).

    Args:
        b_A (float): Lobe A semi-axis along y, in units of a_A.
        c_A (float): Lobe A semi-axis along z, in units of a_A.
        a_B (float): Lobe B semi-axis along its own x axis, in units of a_A.
        b_B (float): Lobe B semi-axis along its own y axis, in units of a_A.
        c_B (float): Lobe B semi-axis along its own z axis, in units of a_A.
        theta (float): Elevation of the separation direction above lobe A's
            equatorial plane [rad]. 0 joins the lobes end to end.
        phi (float): Azimuth of the separation direction from lobe A's x axis
            [rad]. 0 puts it along lobe A's long axis.
        s (float): Separation as a fraction of the touching distance along that
            direction, in [0, 1). 0 makes the lobes concentric; near 1 gives a
            narrow neck.
        k (float): Union smoothing width, relative to lobe B's largest semi-axis.
            0 gives the hard union (sharp neck); ~1 gives a fully filled neck.
        tau (float, optional): Tilt of lobe B relative to lobe A [rad], about the
            axis perpendicular to the separation direction and lobe A's z axis.
            0 keeps the lobes aligned. Defaults to 0.0.
        eps1 (float, optional): Lobe A latitude exponent. 1 is an ellipsoid;
            up to ~1.4 gives a top-shaped body. Defaults to 1.0.
        scale (float, optional): Lobe A's semi-major axis in the output units
            (e.g. meters for a real body). Defaults to 1.0 (a_A = 1).
        resolution (int, optional): Starting grid cells along the longest side of
            the bounding box. Defaults to 96.
        max_resolution (int, optional): Largest resolution tried before raising.
            Defaults to 192.
        return_info (bool, optional): If True, also return a dict of diagnostics:
            those of mesh_info, plus com_offset (lobe A's center to the center of
            mass, in output units, lobe A's frame), radius (largest distance
            from the center of mass to the surface, in output units), and the
            resolution used. Defaults to False.

    Returns:
        trimesh.Trimesh | tuple[trimesh.Trimesh, dict]: Closed, outward-oriented
            mesh of the body, and the diagnostics dict if return_info is True.

    Raises:
        ValueError: If an input is outside the model's domain.
        MeshGenerationError: If no valid mesh is obtained by max_resolution.
    """
    axes_A = np.array([1.0, b_A, c_A])
    axes_B = np.array([a_B, b_B, c_B])
    if np.any(axes_A <= 0) or np.any(axes_B <= 0):
        raise ValueError("All semi-axes must be positive.")
    if not 0.0 <= s < 1.0:
        raise ValueError(f"s must be in [0, 1); got {s}.")
    if eps1 < 1.0:
        raise ValueError(f"eps1 must be >= 1; got {eps1}.")
    if scale <= 0:
        raise ValueError(f"scale must be positive; got {scale}.")

    u = separation_direction(theta, phi)
    Q = tilt_rotation(phi, tau)
    d = separation_vector(axes_A, axes_B, u, s, Q, eps1)
    k_abs = k * axes_B.max()

    res = int(resolution)
    while True:
        mesh = _extract_mesh(axes_A, axes_B, d, Q, k_abs, eps1, res)
        valid, reason = mesh_is_valid(mesh)
        if valid:
            break
        if res >= max_resolution:
            raise MeshGenerationError(
                f"No valid mesh at resolution {res} ({reason}).")
        new_res = min(int(np.ceil(1.5 * res)), int(max_resolution))
        logger.warning("Mesh invalid at resolution %d (%s); retrying at %d.",
                       res, reason, new_res)
        res = new_res

    com = mesh.center_mass.copy()
    mesh.apply_translation(-com)
    mesh.apply_scale(scale)

    if return_info:
        info = mesh_info(mesh)
        info.update(com_offset=com * scale,
                    radius=np.linalg.norm(mesh.vertices, axis=1).max(),
                    resolution=res)
        return mesh, info
    return mesh


def mesh_info(mesh):
    """Diagnostics of a body mesh.

    Args:
        mesh (trimesh.Trimesh): Body mesh centered on its center of mass.

    Returns:
        dict: volume (in the mesh's units); spin_axis_offset, the angle [rad] between the mesh z axis
            (assumed spin axis) and the axis of maximum moment of inertia
            (uniform density); and spin_inertia_ratio, the moment of inertia
            about the z axis through the center of mass over the maximum
            principal moment. The offset is ill-defined when the two largest
            principal moments are nearly equal; the ratio stays meaningful
            (1 means z is a maximum-inertia axis).
    """
    components = mesh.principal_inertia_components
    vectors = mesh.principal_inertia_vectors
    axis_max = vectors[np.argmax(components)]
    offset = np.arccos(np.clip(abs(axis_max[2]) / np.linalg.norm(axis_max), 0, 1))
    ratio = mesh.moment_inertia[2, 2] / components.max()
    return dict(volume=mesh.volume, spin_axis_offset=offset,
                spin_inertia_ratio=ratio)