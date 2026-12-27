"""Procedural Gaussian-mountain heightmap generator and strata surface math (exact float32 parity, vectorized in NumPy)."""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def fract_f32(x: np.ndarray | np.float32 | float) -> np.ndarray | np.float32:
    xf = np.float32(x) if np.ndim(x) == 0 else np.asarray(x, dtype=np.float32)
    return xf - np.floor(xf)


def pseudo_random(seed: int | np.ndarray) -> float | np.ndarray:
    """Exact port of `fract(sin(float(seed)) * 43758.5453f)` in IEEE-754 float32."""
    if isinstance(seed, (int, np.integer)):
        sf = np.float32(int(seed))
        val = np.float32(np.sin(sf)) * np.float32(43758.5453)
        return float(val - np.floor(val))
    sf_arr = np.asarray(seed, dtype=np.float32)
    val_arr = np.sin(sf_arr, dtype=np.float32) * np.float32(43758.5453)
    return (val_arr - np.floor(val_arr)).astype(np.float32)


def random_in_range(seed: int | np.ndarray, min_val: float, max_val: float) -> float | np.ndarray:
    r = pseudo_random(seed)
    lo = np.float32(min_val)
    span = np.float32(max_val) - lo
    if isinstance(r, float):
        return float(lo + np.float32(r) * span)
    return (lo + r * span).astype(np.float32)


def compute_strata_rgb(heights: np.ndarray, uvs: np.ndarray) -> np.ndarray:
    """Vectorized port of `shaders.h` `computeStrataColor` + Perlin/detail tint for CPU/retinal parity."""
    h = np.asarray(heights, dtype=np.float32)
    uv = np.asarray(uvs, dtype=np.float32)
    ux = uv[..., 0]
    uy = uv[..., 1]
    rnd = fract_f32(np.sin(ux * np.float32(12.9898) + uy * np.float32(78.233)) * np.float32(43758.5453))
    uxw = ux + np.float32(0.01) * rnd
    uyw = uy + np.float32(0.01) * rnd

    dyn_sand = np.float32(-0.1) + np.sin(uxw * 5.0) * np.cos(uyw * 5.0) * np.float32(0.07)
    dyn_dirt = np.float32(0.1) + np.sin(uxw * 6.0) * np.cos(uyw * 6.0) * np.float32(0.08)
    dyn_grass = np.float32(0.4) + np.sin(uxw * 7.0) * np.cos(uyw * 7.0) * np.float32(0.20)
    dyn_snow = np.float32(1.9) + np.sin(uxw * 8.0) * np.cos(uyw * 8.0) * np.float32(0.10)

    sand_c = np.array([0.76, 0.70, 0.50], dtype=np.float32)
    dirt_c = np.array([0.40, 0.30, 0.10], dtype=np.float32)
    grass_c = np.array([0.20, 0.40, 0.10], dtype=np.float32)
    snow_c = np.array([0.80, 0.75, 0.75], dtype=np.float32)

    def _smoothstep(e0: float, e1: float, x_in: np.ndarray) -> np.ndarray:
        t = np.clip((x_in - e0) / max(1e-6, e1 - e0), 0.0, 1.0)
        return (t * t * (3.0 - 2.0 * t)).astype(np.float32)

    out = np.empty(h.shape + (3,), dtype=np.float32)
    out[...] = snow_c

    m3 = (h >= dyn_grass) & (h < dyn_snow)
    if np.any(m3):
        t3 = _smoothstep(0.45, 0.55, (h[m3] - dyn_grass[m3]) / np.maximum(1e-5, dyn_snow[m3] - dyn_grass[m3]))[:, None]
        out[m3] = grass_c * (1.0 - t3) + snow_c * t3

    m2 = (h >= dyn_dirt) & (h < dyn_grass)
    if np.any(m2):
        t2 = _smoothstep(0.10, 0.90, (h[m2] - dyn_dirt[m2]) / np.maximum(1e-5, dyn_grass[m2] - dyn_dirt[m2]))[:, None]
        out[m2] = dirt_c * (1.0 - t2) + grass_c * t2

    m1 = (h >= dyn_sand) & (h < dyn_dirt)
    if np.any(m1):
        t1 = _smoothstep(0.45, 0.55, (h[m1] - dyn_sand[m1]) / np.maximum(1e-5, dyn_dirt[m1] - dyn_sand[m1]))[:, None]
        out[m1] = sand_c * (1.0 - t1) + dirt_c * t1

    m0 = h < dyn_sand
    if np.any(m0):
        out[m0] = sand_c

    return np.clip(out, 0.0, 1.0)


class HeightMap:
    """Procedural heightfield matching the original C++ `HeightMap` equations with fast vectorized NumPy build."""

    BASELINE_AMPLITUDE = 0.05
    BASELINE_FREQ_X = 0.3
    BASELINE_FREQ_Y = 0.3
    MOUNTAIN_DENSITY = 0.05
    MAX_SQUARED_DISTANCE = 64.0

    def __init__(self, num_samples_per_row: int = 300, width: float = 300.0) -> None:
        if num_samples_per_row < 2:
            raise ValueError("num_samples_per_row must be >= 2")
        self.num_samples_per_row = int(num_samples_per_row)
        self.width = float(width)
        self.stride = float(width) / float(num_samples_per_row)

        num_mountains = int(self.width * self.width * self.MOUNTAIN_DENSITY)
        self.num_mountains = num_mountains
        base_seeds = np.arange(num_mountains, dtype=np.int32) * 100
        min_center = -self.width / 2.0
        max_center = self.width / 2.0

        self._amp = random_in_range(base_seeds + 1, -0.3, 1.7)
        self._cx = random_in_range(base_seeds + 2, min_center, max_center)
        self._cy = random_in_range(base_seeds + 3, min_center, max_center)
        self._sigma = random_in_range(base_seeds + 4, 0.5, 2.0)
        orient = random_in_range(base_seeds + 5, 0.0, 2.0 * float(np.float32(math.pi)))
        self._cos_t = np.cos(orient, dtype=np.float32)
        self._sin_t = np.sin(orient, dtype=np.float32)
        self._inv_maj2 = np.float32(1.0) / np.square(random_in_range(base_seeds + 6, 0.5, 2.5))
        self._inv_min2 = np.float32(1.0) / np.square(random_in_range(base_seeds + 7, 0.5, 2.5))
        self._inv_2sig2 = np.float32(1.0) / (np.float32(2.0) * np.square(self._sigma))

        self.grid_heights: np.ndarray | None = None
        self.grid_normals: np.ndarray | None = None
        self.positions = np.empty((0, 3), dtype=np.float32)
        self.colors = np.empty((0, 3), dtype=np.float32)
        self.normals = np.empty((0, 3), dtype=np.float32)
        self.tangents = np.empty((0, 3), dtype=np.float32)
        self.bitangents = np.empty((0, 3), dtype=np.float32)

    def get_height(self, x: float, y: float) -> float:
        """Exact point elevation query at `(x, z=y)` matching C++ `HeightMap::get_height`."""
        xf = np.float32(x)
        yf = np.float32(y)
        baseline = (
            np.float32(self.BASELINE_AMPLITUDE)
            * np.sin(np.float32(self.BASELINE_FREQ_X) * xf)
            * np.cos(np.float32(self.BASELINE_FREQ_Y) * yf)
        )
        if self.num_mountains == 0:
            return float(baseline)
        dx = xf - self._cx
        dy = yf - self._cy
        d2 = dx * dx + dy * dy
        mask = d2 <= np.float32(self.MAX_SQUARED_DISTANCE)
        if not np.any(mask):
            return float(baseline)
        dx_m = dx[mask]
        dy_m = dy[mask]
        ct = self._cos_t[mask]
        st = self._sin_t[mask]
        dxp = dx_m * ct + dy_m * st
        dyp = -dx_m * st + dy_m * ct
        ell = dxp * dxp * self._inv_maj2[mask] + dyp * dyp * self._inv_min2[mask]
        gauss = self._amp[mask] * np.exp(-ell * self._inv_2sig2[mask])
        return float(baseline + np.sum(gauss, dtype=np.float32))

    def evaluate_grid(self, xs: np.ndarray, zs: np.ndarray) -> np.ndarray:
        """Fast bounding-box-culled evaluation of `get_height` over a regular 2D grid `(xs[N], zs[M])`."""
        xs_f = np.asarray(xs, dtype=np.float32)
        zs_f = np.asarray(zs, dtype=np.float32)
        gx, gz = np.meshgrid(xs_f, zs_f, indexing="ij")
        h = (
            np.float32(self.BASELINE_AMPLITUDE)
            * np.sin(np.float32(self.BASELINE_FREQ_X) * gx)
            * np.cos(np.float32(self.BASELINE_FREQ_Y) * gz)
        ).astype(np.float32)
        if self.num_mountains == 0:
            return h

        rad = float(math.sqrt(self.MAX_SQUARED_DISTANCE))
        x0 = float(xs_f[0])
        z0 = float(zs_f[0])
        dx_step = float(xs_f[1] - xs_f[0]) if xs_f.size > 1 else 1.0
        dz_step = float(zs_f[1] - zs_f[0]) if zs_f.size > 1 else 1.0
        nx = xs_f.size
        nz = zs_f.size

        ix_lo = np.clip(np.ceil((self._cx - rad - x0) / dx_step).astype(np.int32), 0, nx)
        ix_hi = np.clip(np.floor((self._cx + rad - x0) / dx_step).astype(np.int32) + 1, 0, nx)
        iz_lo = np.clip(np.ceil((self._cy - rad - z0) / dz_step).astype(np.int32), 0, nz)
        iz_hi = np.clip(np.floor((self._cy + rad - z0) / dz_step).astype(np.int32) + 1, 0, nz)

        max_r2 = np.float32(self.MAX_SQUARED_DISTANCE)
        for m in range(self.num_mountains):
            x_a, x_b = int(ix_lo[m]), int(ix_hi[m])
            z_a, z_b = int(iz_lo[m]), int(iz_hi[m])
            if x_a >= x_b or z_a >= z_b:
                continue
            dx = xs_f[x_a:x_b, None] - self._cx[m]
            dz = zs_f[None, z_a:z_b] - self._cy[m]
            d2 = dx * dx + dz * dz
            ct = self._cos_t[m]
            st = self._sin_t[m]
            dxp = dx * ct + dz * st
            dzp = -dx * st + dz * ct
            ell = dxp * dxp * self._inv_maj2[m] + dzp * dzp * self._inv_min2[m]
            patch = np.where(d2 <= max_r2, self._amp[m] * np.exp(-ell * self._inv_2sig2[m]), np.float32(0.0))
            h[x_a:x_b, z_a:z_b] += patch
        return h

    def sample_height_bilinear(self, x: float, z: float) -> float:
        """O(1) bilinear height interpolation once `build()` has run (falls back to exact `get_height` before build)."""
        if self.grid_heights is None:
            return self.get_height(x, z)
        half_w = self.width * 0.5
        n = self.num_samples_per_row
        fx = np.clip((float(x) + half_w) / self.stride, 0.0, float(n - 1) - 1e-5)
        fz = np.clip((float(z) + half_w) / self.stride, 0.0, float(n - 1) - 1e-5)
        ix = int(fx)
        iz = int(fz)
        tx = fx - ix
        tz = fz - iz
        ix1 = min(n - 1, ix + 1)
        iz1 = min(n - 1, iz + 1)
        g = self.grid_heights
        h0 = g[ix, iz] * (1.0 - tx) + g[ix1, iz] * tx
        h1 = g[ix, iz1] * (1.0 - tx) + g[ix1, iz1] * tx
        return float(h0 * (1.0 - tz) + h1 * tz)

    def sample_normal_bilinear(self, x: float, z: float) -> Tuple[float, float, float]:
        if self.grid_normals is None:
            eps = 0.25
            hx = self.get_height(x + eps, z) - self.get_height(x - eps, z)
            hz = self.get_height(x, z + eps) - self.get_height(x, z - eps)
            v = np.array([-hx, 2.0 * eps, -hz], dtype=np.float32)
            v /= max(1e-8, float(np.linalg.norm(v)))
            return float(v[0]), float(v[1]), float(v[2])
        half_w = self.width * 0.5
        n = self.num_samples_per_row
        ix = int(np.clip(round((float(x) + half_w) / self.stride), 0, n - 1))
        iz = int(np.clip(round((float(z) + half_w) / self.stride), 0, n - 1))
        nv = self.grid_normals[ix, iz]
        return float(nv[0]), float(nv[1]), float(nv[2])

    def build(self) -> None:
        """Vectorized build of expanded triangle `positions`, `normals`, `tangents`, `bitangents`, and `colors`."""
        n = self.num_samples_per_row
        half_w = self.width / 2.0
        xs = (np.arange(n, dtype=np.float32) * np.float32(self.stride)) - np.float32(half_w)
        zs = (np.arange(n, dtype=np.float32) * np.float32(self.stride)) - np.float32(half_w)
        heights = self.evaluate_grid(xs, zs)
        self.grid_heights = heights

        gx, gz = np.meshgrid(xs, zs, indexing="ij")
        grid_pos = np.stack([gx, heights, gz], axis=-1)  # (N, N, 3)

        u_lin = np.linspace(0.0, 1.0, n, dtype=np.float32)
        gu, gv = np.meshgrid(u_lin, u_lin, indexing="ij")
        grid_uv = np.stack([gu, gv], axis=-1)  # (N, N, 2)

        v00 = grid_pos[:-1, :-1]
        v01 = grid_pos[:-1, 1:]
        v10 = grid_pos[1:, :-1]
        v11 = grid_pos[1:, 1:]

        def _safe_norm(arr: np.ndarray) -> np.ndarray:
            nrm = np.linalg.norm(arr, axis=-1, keepdims=True)
            return np.where(nrm > 1e-10, arr / np.maximum(nrm, 1e-10), np.array([0.0, 1.0, 0.0], dtype=np.float32))

        # Triangle 1: v00 -> v01 -> v10 ; Triangle 2: v10 -> v01 -> v11 (matches C++ cross-product winding)
        n_t1 = _safe_norm(np.cross(v01 - v00, v10 - v00))
        n_t2 = _safe_norm(np.cross(v11 - v10, v01 - v10))

        acc_n = np.zeros((n, n, 3), dtype=np.float32)
        acc_n[:-1, :-1] += n_t1
        acc_n[:-1, 1:] += n_t1 + n_t2
        acc_n[1:, :-1] += n_t1 + n_t2
        acc_n[1:, 1:] += n_t2

        uv00 = grid_uv[:-1, :-1]
        uv01 = grid_uv[:-1, 1:]
        uv10 = grid_uv[1:, :-1]
        uv11 = grid_uv[1:, 1:]

        def _tri_tb(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, u0: np.ndarray, u1: np.ndarray, u2: np.ndarray):
            e1 = p1 - p0
            e2 = p2 - p0
            du1 = u1 - u0
            du2 = u2 - u0
            denom = du1[..., 0] * du2[..., 1] - du1[..., 1] * du2[..., 0]
            valid = np.abs(denom) >= 1e-8
            r = np.where(valid, 1.0 / np.where(valid, denom, 1.0), 0.0)[..., None].astype(np.float32)
            t_vec = (e1 * du2[..., 1:2] - e2 * du1[..., 1:2]) * r
            b_vec = (e2 * du1[..., 0:1] - e1 * du2[..., 0:1]) * r
            return t_vec, b_vec

        t1_t, t1_b = _tri_tb(v00, v01, v10, uv00, uv01, uv10)
        t2_t, t2_b = _tri_tb(v10, v01, v11, uv10, uv01, uv11)

        acc_t = np.zeros((n, n, 3), dtype=np.float32)
        acc_b = np.zeros((n, n, 3), dtype=np.float32)
        acc_t[:-1, :-1] += t1_t
        acc_t[:-1, 1:] += t1_t + t2_t
        acc_t[1:, :-1] += t1_t + t2_t
        acc_t[1:, 1:] += t2_t

        acc_b[:-1, :-1] += t1_b
        acc_b[:-1, 1:] += t1_b + t2_b
        acc_b[1:, :-1] += t1_b + t2_b
        acc_b[1:, 1:] += t2_b

        norm_v = _safe_norm(acc_n)
        self.grid_normals = norm_v
        dt_proj = np.sum(norm_v * acc_t, axis=-1, keepdims=True)
        tan_v = _safe_norm(acc_t - dt_proj * norm_v)
        bitan_cross = np.cross(norm_v, tan_v)
        bc_len2 = np.sum(bitan_cross * bitan_cross, axis=-1, keepdims=True)
        bitan_v = np.where(bc_len2 >= 1e-10, _safe_norm(bitan_cross), _safe_norm(acc_b))

        def _expand6(grid_arr: np.ndarray) -> np.ndarray:
            c00 = grid_arr[:-1, :-1]
            c01 = grid_arr[:-1, 1:]
            c10 = grid_arr[1:, :-1]
            c11 = grid_arr[1:, 1:]
            cells6 = np.stack([c00, c01, c10, c10, c01, c11], axis=2)
            return np.ascontiguousarray(cells6.reshape(-1, 3), dtype=np.float32)

        self.positions = _expand6(grid_pos)
        self.normals = _expand6(norm_v)
        self.tangents = _expand6(tan_v)
        self.bitangents = _expand6(bitan_v)

        num_cells = (n - 1) * (n - 1)
        tri_palette = np.array(
            [
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [1.0, 0.5, 0.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [1.0, 0.5, 1.0],
            ],
            dtype=np.float32,
        )
        self.colors = np.ascontiguousarray(np.tile(tri_palette, (num_cells, 1)), dtype=np.float32)

    def get_num_vertices(self) -> int:
        return int(self.positions.shape[0])

    def get_num_normals(self) -> int:
        return int(self.normals.shape[0])

    def get_num_tangents(self) -> int:
        return int(self.tangents.shape[0])

    def get_num_bitangents(self) -> int:
        return int(self.bitangents.shape[0])

    def get_num_colors(self) -> int:
        return int(self.colors.shape[0])
