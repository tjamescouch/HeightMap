"""6-DOF local-axis Rodrigues camera and Metal clip-space projection matrices."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .terrain import HeightMap


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / max(1e-12, n)).astype(np.float32)


def make_projection_matrix(fov_rad: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Column-major 4x4 perspective matrix matching `shaders.h` `makeProjectionMatrix`."""
    y_scale = 1.0 / math.tan(float(fov_rad) * 0.5)
    x_scale = y_scale / max(1e-6, float(aspect))
    z_scale = -(far + near) / (far - near)
    z_trans = -(2.0 * far * near) / (far - near)
    # Stored as `M[col, row]` so `tobytes()` matches `simd::float4x4` column-major Metal memory layout!
    cols = np.array(
        [
            [x_scale, 0.0, 0.0, 0.0],
            [0.0, y_scale, 0.0, 0.0],
            [0.0, 0.0, z_scale, -1.0],
            [0.0, 0.0, z_trans, 0.0],
        ],
        dtype=np.float32,
    )
    return cols


def make_orthographic_matrix(
    left: float,
    right: float,
    bottom: float,
    top: float,
    near_z: float,
    far_z: float,
) -> np.ndarray:
    """Column-major `[0, 1]` Metal orthographic matrix matching `math-lib.h`."""
    sx = 2.0 / (right - left)
    sy = 2.0 / (top - bottom)
    sz = -1.0 / (far_z - near_z)
    tx = -(right + left) / (right - left)
    ty = -(top + bottom) / (top - bottom)
    tz = -near_z / (far_z - near_z)
    return np.array(
        [
            [sx, 0.0, 0.0, 0.0],
            [0.0, sy, 0.0, 0.0],
            [0.0, 0.0, sz, 0.0],
            [tx, ty, tz, 1.0],
        ],
        dtype=np.float32,
    )


def look_at_matrix(eye: Sequence[float], center: Sequence[float], up: Sequence[float]) -> np.ndarray:
    """Column-major `simd::float4x4` `lookAt` view matrix matching `Camera::lookAt` in `camera.h`."""
    eye_v = np.asarray(eye, dtype=np.float32)
    ctr_v = np.asarray(center, dtype=np.float32)
    up_v = np.asarray(up, dtype=np.float32)
    f = _normalize(ctr_v - eye_v)
    r = _normalize(np.cross(up_v, f))
    u = np.cross(f, r).astype(np.float32)
    return np.array(
        [
            [r[0], u[0], f[0], 0.0],
            [r[1], u[1], f[1], 0.0],
            [r[2], u[2], f[2], 0.0],
            [-float(np.dot(r, eye_v)), -float(np.dot(u, eye_v)), -float(np.dot(f, eye_v)), 1.0],
        ],
        dtype=np.float32,
    )


def col_major_mul(a_cols: np.ndarray, b_cols: np.ndarray) -> np.ndarray:
    """Multiply two column-major 4x4 matrices (`simd_mul(A, B)` == `(A_math @ B_math)` stored column-major)."""
    return np.ascontiguousarray((a_cols.T @ b_cols.T).T, dtype=np.float32)


class Camera:
    """Exact port of `camera.h` quaternion-free 4x4 local-axis Rodrigues camera + grounded terrain walk."""

    def __init__(self, start_pos: Sequence[float] = (0.0, 10.0, 0.0), speed: float = 1.0, sensitivity: float = 2.0) -> None:
        self.position = np.asarray(start_pos, dtype=np.float32).copy()
        self.orientation = np.eye(4, dtype=np.float32)  # columns[0..2] = local X, Y, Z axes
        self.speed = float(speed)
        self.sensitivity = float(sensitivity)

    def get_position(self) -> np.ndarray:
        return self.position.copy()

    def get_right_vector(self) -> np.ndarray:
        return _normalize(self.orientation[0, :3])

    def get_up_vector(self) -> np.ndarray:
        return _normalize(self.orientation[1, :3])

    def get_forward_vector(self) -> np.ndarray:
        return _normalize(-self.orientation[2, :3])

    def move_forward(self, delta: float) -> None:
        self.position += self.get_forward_vector() * (float(delta) * self.speed)

    def move_backward(self, delta: float) -> None:
        self.position -= self.get_forward_vector() * (float(delta) * self.speed)

    def move_right(self, delta: float) -> None:
        self.position += self.get_right_vector() * (float(delta) * self.speed)

    def move_left(self, delta: float) -> None:
        self.position -= self.get_right_vector() * (float(delta) * self.speed)

    def move_up(self, delta: float) -> None:
        self.position += self.get_up_vector() * (float(delta) * self.speed)

    def move_down(self, delta: float) -> None:
        self.position -= self.get_up_vector() * (float(delta) * self.speed)

    @staticmethod
    def _make_rotation_cols(axis: np.ndarray, angle_rad: float) -> np.ndarray:
        ax = _normalize(axis)
        c = math.cos(angle_rad)
        s = math.sin(angle_rad)
        mc = 1.0 - c
        x, y, z = float(ax[0]), float(ax[1]), float(ax[2])
        # Column-major Rodrigues matrix matching `Camera::makeRotation` in `camera.h`
        return np.array(
            [
                [c + x * x * mc, x * y * mc + z * s, x * z * mc - y * s, 0.0],
                [x * y * mc - z * s, c + y * y * mc, y * z * mc + x * s, 0.0],
                [x * z * mc + y * s, y * z * mc - x * s, c + z * z * mc, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    def yaw(self, degrees: float) -> None:
        rads = float(degrees) * (math.pi / 180.0) * self.sensitivity
        r = self._make_rotation_cols(self.get_up_vector(), rads)
        self.orientation = col_major_mul(r, self.orientation)

    def pitch(self, degrees: float) -> None:
        rads = float(degrees) * (math.pi / 180.0) * self.sensitivity
        r = self._make_rotation_cols(self.get_right_vector(), rads)
        self.orientation = col_major_mul(r, self.orientation)

    def roll(self, degrees: float) -> None:
        rads = float(degrees) * (math.pi / 180.0) * self.sensitivity
        r = self._make_rotation_cols(self.get_forward_vector(), rads)
        self.orientation = col_major_mul(r, self.orientation)

    def clamp_above_terrain(self, terrain: HeightMap, eye_height: float = 1.45) -> None:
        ground = terrain.sample_height_bilinear(float(self.position[0]), float(self.position[2]))
        if float(self.position[1]) < ground + eye_height:
            self.position[1] = np.float32(ground + eye_height)

    def get_view_matrix(self) -> np.ndarray:
        fwd = self.get_forward_vector()
        up = self.get_up_vector()
        center = self.position + fwd
        return look_at_matrix(self.position, center, up)
