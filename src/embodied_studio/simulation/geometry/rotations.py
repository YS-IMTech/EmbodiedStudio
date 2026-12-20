"""Rotation helpers: NumPy wxyz quaternions, and Euler and pose conversions loaded with SciPy on use."""

import numpy as np


def quat_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Compose two wxyz quaternions (``left`` applied after ``right``)."""
    w0, x0, y0, z0 = (float(value) for value in left)
    w1, x1, y1, z1 = (float(value) for value in right)
    return np.asarray(
        [
            w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
            w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
            w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
            w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
        ],
        dtype=np.float64,
    )


def quat_conjugate(quaternion: np.ndarray) -> np.ndarray:
    """Invert a unit wxyz quaternion."""
    w, x, y, z = (float(value) for value in quaternion)
    return np.asarray([w, -x, -y, -z], dtype=np.float64)


def quat_normalize(quaternion: np.ndarray) -> np.ndarray:
    """Return the unit wxyz quaternion, raising on a degenerate input."""
    array = np.asarray(quaternion, dtype=np.float64).reshape(-1)
    if array.size != 4 or not np.isfinite(array).all():
        raise ValueError("a quaternion needs four finite numbers")
    norm = float(np.linalg.norm(array))
    if norm <= 1e-8:
        raise ValueError("a quaternion must have non-zero norm")
    return array / norm


def rotation_matrix(w, x, y, z) -> np.ndarray:
    """Rotation matrix of unit wxyz quaternion components, columns being the body axes."""
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    """Rotation matrix of a wxyz quaternion, columns being the body axes."""
    return rotation_matrix(*quat_normalize(quaternion))


def euler_quat(euler_angles, degrees: bool = False) -> np.ndarray:
    """Intrinsic "XYZ" Euler angles, shape (3,) or (N, 3), as float64 wxyz quaternions."""
    from scipy.spatial.transform import Rotation

    result = Rotation.from_euler("XYZ", euler_angles, degrees=degrees).as_quat()
    return result[[3, 0, 1, 2]] if len(result.shape) == 1 else result[:, [3, 0, 1, 2]]


def euler_angles_to_quat(euler_angles, degrees: bool = False):
    """The camera manager's float32 torch form of :func:`euler_quat`."""
    import torch

    if not isinstance(euler_angles, torch.Tensor):
        euler_angles = torch.tensor(euler_angles, dtype=torch.float32)
    return torch.from_numpy(np.asarray(euler_quat(euler_angles.cpu().numpy(), degrees), dtype=np.float32)).float()


def calculate_target_pose(real_pose, set_pose, relative_real_pose):
    """The pose that is to ``set_pose`` what ``relative_real_pose`` is to ``real_pose``.

    Poses are (x, y, z, qw, qx, qy, qz); SciPy normalises each quaternion.
    """
    from scipy.spatial.transform import Rotation

    def to_matrix(pose):
        x, y, z, qw, qx, qy, qz = pose
        rotation = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        matrix = np.eye(4)
        matrix[0:3, 0:3] = rotation
        matrix[0:3, 3] = [x, y, z]
        return matrix

    T_A = to_matrix(real_pose)
    T_B = to_matrix(set_pose)
    T_C = to_matrix(relative_real_pose)
    R_A = T_A[0:3, 0:3]
    inv_A = np.eye(4)
    inv_A[0:3, 0:3] = R_A.T
    inv_A[0:3, 3] = -R_A.T @ T_A[0:3, 3]
    T_D = T_B @ (inv_A @ T_C)
    qx, qy, qz, qw = Rotation.from_matrix(T_D[0:3, 0:3]).as_quat()
    return np.concatenate([T_D[0:3, 3], [qw, qx, qy, qz]])
