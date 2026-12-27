"""Embodied 3D HeightMap world with interactive physical props, dual agents (Lily & Twin), and RGB+Height+Depth retinal vision."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .terrain import HeightMap, compute_strata_rgb


@dataclass
class WorldProp:
    key: str
    kind: str
    x: float
    z: float
    y: float
    radius: float
    height: float
    rgb: Tuple[float, float, float]
    state: str = "resting"
    held_by: Optional[str] = None
    portable: bool = True


@dataclass
class AgentBody:
    name: str
    x: float
    z: float
    y: float
    yaw_deg: float = 0.0    # 0 = facing -Z, +90 = facing +X
    pitch_deg: float = -6.0
    eye_height: float = 1.42
    holding: Optional[str] = None
    steps: int = 0
    last_action: str = "stand"


def _make_box_tris(
    cx: float,
    y_base: float,
    cz: float,
    hx: float,
    hy: float,
    hz: float,
    rgb: Tuple[float, float, float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate 36 triangle vertices, normals, and RGB colors for an axis-aligned 3D box."""
    x0, x1 = cx - hx, cx + hx
    y0, y1 = y_base, y_base + hy
    z0, z1 = cz - hz, cz + hz
    faces = [
        # +Z
        ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0.0, 0.0, 1.0)),
        # -Z
        ([(x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)], (0.0, 0.0, -1.0)),
        # +X
        ([(x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)], (1.0, 0.0, 0.0)),
        # -X
        ([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], (-1.0, 0.0, 0.0)),
        # +Y
        ([(x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)], (0.0, 1.0, 0.0)),
        # -Y
        ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0.0, -1.0, 0.0)),
    ]
    pos_l, nrm_l = [], []
    for quad, nrm in faces:
        p0, p1, p2, p3 = quad
        pos_l.extend([p0, p1, p2, p0, p2, p3])
        nrm_l.extend([nrm] * 6)
    pos = np.asarray(pos_l, dtype=np.float32)
    nrms = np.asarray(nrm_l, dtype=np.float32)
    cols = np.tile(np.asarray(rgb, dtype=np.float32), (36, 1))
    return pos, nrms, cols


class HeightMapWorld:
    """Shared interactive 3D heightmap clearing where Lily and her Twin walk, look around, and interact with physical objects."""

    def __init__(self, samples: int = 128, width: float = 120.0) -> None:
        self.terrain = HeightMap(num_samples_per_row=samples, width=width)
        self.terrain.build()

        y_lily = self.terrain.sample_height_bilinear(0.0, 1.8)
        y_twin = self.terrain.sample_height_bilinear(1.35, 1.1)
        self.agents: Dict[str, AgentBody] = {
            "lily": AgentBody(name="lily", x=0.0, z=1.8, y=y_lily, yaw_deg=0.0, pitch_deg=-7.0),
            "twin": AgentBody(name="twin", x=1.35, z=1.1, y=y_twin, yaw_deg=-24.0, pitch_deg=-6.0),
        }

        raw_props = [
            ("glowing_lantern", "lantern", -1.4, -1.8, 0.28, 0.65, (0.98, 0.80, 0.24), "lit", True),
            ("wooden_table", "table", 0.1, -2.4, 0.62, 0.78, (0.58, 0.36, 0.18), "steady", False),
            ("small_mailbox", "mailbox", -2.5, -0.4, 0.32, 0.88, (0.86, 0.22, 0.24), "closed", False),
            ("emerald_crystal", "crystal", 0.15, -2.35, 0.22, 0.38, (0.16, 0.90, 0.62), "gleaming", True),
            ("blue_sphere", "sphere", 1.9, -1.5, 0.30, 0.50, (0.24, 0.62, 0.98), "resting", True),
            ("stone_pedestal", "pedestal", 2.4, 0.5, 0.45, 0.92, (0.64, 0.68, 0.74), "carved", False),
        ]
        self.props: Dict[str, WorldProp] = {}
        for key, kind, px, pz, rad, hgt, rgb, st, port in raw_props:
            py = self.terrain.sample_height_bilinear(px, pz)
            if key == "emerald_crystal":
                py = self.terrain.sample_height_bilinear(0.1, -2.4) + 0.78
            self.props[key] = WorldProp(
                key=key,
                kind=kind,
                x=px,
                z=pz,
                y=py,
                radius=rad,
                height=hgt,
                rgb=rgb,
                state=st,
                portable=port,
            )

    def build_prop_mesh_buffers(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build dynamic `(positions, normals, colors)` triangle arrays for all world props and embodied agents."""
        p_all, n_all, c_all = [], [], []
        for pr in self.props.values():
            p, n, c = _make_box_tris(pr.x, pr.y, pr.z, pr.radius * 0.75, pr.height, pr.radius * 0.75, pr.rgb)
            p_all.append(p)
            n_all.append(n)
            c_all.append(c)
        for ag_key, ag in self.agents.items():
            col = (0.15, 0.82, 0.76) if ag_key == "lily" else (0.78, 0.24, 0.44)
            p, n, c = _make_box_tris(ag.x, ag.y, ag.z, 0.24, ag.eye_height + 0.14, 0.20, col)
            p_all.append(p)
            n_all.append(n)
            c_all.append(c)
        return (
            np.concatenate(p_all, axis=0),
            np.concatenate(n_all, axis=0),
            np.concatenate(c_all, axis=0),
        )

    @staticmethod
    def _agent_axes(ag: AgentBody) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        yaw = math.radians(ag.yaw_deg)
        pitch = math.radians(ag.pitch_deg)
        cp, sp = math.cos(pitch), math.sin(pitch)
        sy, cy = math.sin(yaw), math.cos(yaw)
        fwd = np.array([sy * cp, sp, -cy * cp], dtype=np.float32)
        fwd /= max(1e-8, float(np.linalg.norm(fwd)))
        right = np.array([cy, 0.0, sy], dtype=np.float32)
        up = np.cross(right, fwd).astype(np.float32)
        up /= max(1e-8, float(np.linalg.norm(up)))
        return fwd, right, up

    def step_agent(self, agent: str = "lily", action: str = "forward", step_dist: float = 0.80) -> Dict[str, Any]:
        """Move, turn, approach, or physically interact with an object on the heightmap."""
        ag = self.agents.get(agent, self.agents["lily"])
        act = (action or "look").strip().lower()
        yaw_rad = math.radians(ag.yaw_deg)
        fwd_xz = np.array([math.sin(yaw_rad), -math.cos(yaw_rad)], dtype=np.float32)
        right_xz = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=np.float32)

        dx, dz = 0.0, 0.0
        event = act
        if act in ("forward", "walk_forward", "w"):
            dx, dz = float(fwd_xz[0]) * step_dist, float(fwd_xz[1]) * step_dist
        elif act in ("backward", "walk_back", "s"):
            dx, dz = -float(fwd_xz[0]) * step_dist, -float(fwd_xz[1]) * step_dist
        elif act in ("left", "strafe_left", "a"):
            dx, dz = -float(right_xz[0]) * (step_dist * 0.8), -float(right_xz[1]) * (step_dist * 0.8)
        elif act in ("right", "strafe_right", "d"):
            dx, dz = float(right_xz[0]) * (step_dist * 0.8), float(right_xz[1]) * (step_dist * 0.8)
        elif act in ("turn_left", "yaw_left", "q"):
            ag.yaw_deg = ((ag.yaw_deg - 24.0 + 180.0) % 360.0) - 180.0
        elif act in ("turn_right", "yaw_right", "e"):
            ag.yaw_deg = ((ag.yaw_deg + 24.0 + 180.0) % 360.0) - 180.0
        elif act == "look_up":
            ag.pitch_deg = float(np.clip(ag.pitch_deg + 10.0, -45.0, 35.0))
        elif act == "look_down":
            ag.pitch_deg = float(np.clip(ag.pitch_deg - 10.0, -45.0, 35.0))
        elif act.startswith("approach:"):
            target_k = act.split(":", 1)[1].strip()
            pr = self.props.get(target_k)
            if pr is not None:
                vx = pr.x - ag.x
                vz = pr.z - ag.z
                dist = math.hypot(vx, vz)
                ag.yaw_deg = math.degrees(math.atan2(vx, -vz))
                if dist > pr.radius + 0.72:
                    move_d = min(step_dist * 1.35, dist - (pr.radius + 0.65))
                    dx = (vx / max(1e-6, dist)) * move_d
                    dz = (vz / max(1e-6, dist)) * move_d
                event = f"approach:{pr.key}"
        elif act.startswith("interact:") or act == "interact":
            target_k = act.split(":", 1)[1].strip() if ":" in act else ""
            cand_p: Optional[WorldProp] = self.props.get(target_k) if target_k else None
            if cand_p is None:
                best_d = 2.6
                for p_it in self.props.values():
                    d_it = math.hypot(p_it.x - ag.x, p_it.z - ag.z)
                    if d_it < best_d:
                        best_d = d_it
                        cand_p = p_it
            if cand_p is not None and math.hypot(cand_p.x - ag.x, cand_p.z - ag.z) <= 2.75:
                ag.yaw_deg = math.degrees(math.atan2(cand_p.x - ag.x, -(cand_p.z - ag.z)))
                if cand_p.key == "small_mailbox":
                    cand_p.state = "open" if cand_p.state == "closed" else "closed"
                    event = f"mailbox:{cand_p.state}"
                elif cand_p.key == "glowing_lantern":
                    if ag.holding == cand_p.key:
                        ag.holding = None
                        cand_p.held_by = None
                        cand_p.y = self.terrain.sample_height_bilinear(ag.x, ag.z)
                        event = "set_down:glowing_lantern"
                    else:
                        if ag.holding and ag.holding in self.props:
                            old_p = self.props[ag.holding]
                            old_p.held_by = None
                            old_p.y = self.terrain.sample_height_bilinear(ag.x, ag.z)
                        ag.holding = cand_p.key
                        cand_p.held_by = ag.name
                        cand_p.state = "lit"
                        event = "picked_up:glowing_lantern"
                elif cand_p.portable:
                    if ag.holding == cand_p.key:
                        ag.holding = None
                        cand_p.held_by = None
                        cand_p.y = self.terrain.sample_height_bilinear(ag.x, ag.z)
                        event = f"set_down:{cand_p.key}"
                    else:
                        if ag.holding and ag.holding in self.props:
                            old_p = self.props[ag.holding]
                            old_p.held_by = None
                            old_p.y = self.terrain.sample_height_bilinear(ag.x, ag.z)
                        ag.holding = cand_p.key
                        cand_p.held_by = ag.name
                        event = f"picked_up:{cand_p.key}"
                else:
                    cand_p.state = "inspected"
                    event = f"inspected:{cand_p.key}"
        elif act == "drop" and ag.holding and ag.holding in self.props:
            held_p = self.props[ag.holding]
            held_p.held_by = None
            held_p.x = ag.x + float(fwd_xz[0]) * 0.75
            held_p.z = ag.z + float(fwd_xz[1]) * 0.75
            held_p.y = self.terrain.sample_height_bilinear(held_p.x, held_p.z)
            event = f"dropped:{held_p.key}"
            ag.holding = None

        if abs(dx) > 1e-6 or abs(dz) > 1e-6:
            lim = self.terrain.width * 0.44
            nx = float(np.clip(ag.x + dx, -lim, lim))
            nz = float(np.clip(ag.z + dz, -lim, lim))
            # Prevent walking straight through solid non-held furniture/pedestals
            blocked = False
            for pr in self.props.values():
                if pr.held_by == ag.name or pr.portable:
                    continue
                if math.hypot(nx - pr.x, nz - pr.z) < (pr.radius + 0.30):
                    blocked = True
                    break
            if not blocked:
                ny = self.terrain.sample_height_bilinear(nx, nz)
                # Slope limit check (prevent climbing near-vertical cliffs in a single step)
                if abs(ny - ag.y) <= 1.25:
                    ag.x, ag.z, ag.y = nx, nz, ny
                    ag.steps += 1

        if ag.holding and ag.holding in self.props:
            hp = self.props[ag.holding]
            hp.x = ag.x + float(fwd_xz[0]) * 0.42 + float(right_xz[0]) * 0.24
            hp.z = ag.z + float(fwd_xz[1]) * 0.42 + float(right_xz[1]) * 0.24
            hp.y = ag.y + 0.92

        ag.last_action = event
        return self.snapshot(observer=agent)

    def visible_entities(self, observer: str = "lily", fov_deg: float = 72.0) -> List[Dict[str, Any]]:
        """Geometric frustum check returning visible props & peer agents sorted by distance (zero authored prose)."""
        ag = self.agents.get(observer, self.agents["lily"])
        eye = np.array([ag.x, ag.y + ag.eye_height, ag.z], dtype=np.float32)
        fwd, right, _ = self._agent_axes(ag)
        cos_half = math.cos(math.radians(fov_deg * 0.56))
        items: List[Dict[str, Any]] = []

        for pr in self.props.values():
            ctr = np.array([pr.x, pr.y + pr.height * 0.5, pr.z], dtype=np.float32)
            rel = ctr - eye
            dist = float(np.linalg.norm(rel))
            if dist < 1e-4:
                continue
            u = rel / dist
            c_ang = float(np.dot(u, fwd))
            if c_ang >= cos_half or pr.held_by == ag.name or dist <= 1.6:
                bearing_deg = round(math.degrees(math.atan2(float(np.dot(u, right)), max(1e-5, c_ang))), 1)
                items.append(
                    {
                        "id": pr.key,
                        "kind": pr.kind,
                        "state": pr.state,
                        "dist_m": round(dist, 2),
                        "bearing_deg": bearing_deg,
                        "elevation_m": round(float(pr.y - ag.y), 2),
                        "held": pr.held_by == ag.name,
                    }
                )

        for peer_k, peer in self.agents.items():
            if peer_k == ag.name:
                continue
            ctr = np.array([peer.x, peer.y + peer.eye_height * 0.7, peer.z], dtype=np.float32)
            rel = ctr - eye
            dist = float(np.linalg.norm(rel))
            if dist > 1e-4:
                u = rel / dist
                c_ang = float(np.dot(u, fwd))
                if c_ang >= cos_half or dist <= 2.2:
                    bearing_deg = round(math.degrees(math.atan2(float(np.dot(u, right)), max(1e-5, c_ang))), 1)
                    items.append(
                        {
                            "id": peer_k,
                            "kind": "agent",
                            "state": peer.last_action,
                            "dist_m": round(dist, 2),
                            "bearing_deg": bearing_deg,
                            "elevation_m": round(float(peer.y - ag.y), 2),
                            "held": False,
                        }
                    )
        items.sort(key=lambda d: float(d["dist_m"]))
        return items

    def capture_retinal_rgbdh(
        self,
        observer: str = "lily",
        grid_n: int = 8,
        img_size: int = 96,
        fov_deg: float = 65.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized first-person RGB + Depth + Heightmap + Object-Salience retinal raycaster (`<2.5 ms` in NumPy).

        Returns:
          - `patches`: `(grid_n, grid_n, 6)` float32 in `[-1, 1]` / `[0, 1]` (`R, G, B, Depth_norm, RelHeight_norm, PropSalience`)
          - `rgb_img`: `(img_size, img_size, 3)` uint8 first-person retinal frame for HUD display
        """
        ag = self.agents.get(observer, self.agents["lily"])
        eye = np.array([ag.x, ag.y + ag.eye_height, ag.z], dtype=np.float32)
        fwd, right, up = self._agent_axes(ag)
        tan_half = math.tan(math.radians(fov_deg * 0.5))

        lin = np.linspace(-1.0, 1.0, img_size, dtype=np.float32)
        gy, gx = np.meshgrid(-lin, lin, indexing="ij")  # row 0 = top (+up), col 0 = left (-right)
        dirs = (
            fwd[None, None, :]
            + (gx[..., None] * np.float32(tan_half)) * right[None, None, :]
            + (gy[..., None] * np.float32(tan_half)) * up[None, None, :]
        )
        dirs /= np.maximum(1e-8, np.linalg.norm(dirs, axis=-1, keepdims=True))

        # Sky gradient backdrop
        sky_t = np.clip(dirs[..., 1] * 1.6 + 0.25, 0.0, 1.0)[..., None]
        horizon_col = np.array([0.78, 0.84, 0.90], dtype=np.float32)
        zenith_col = np.array([0.24, 0.46, 0.78], dtype=np.float32)
        rgb = horizon_col * (1.0 - sky_t) + zenith_col * sky_t
        max_dist = 28.0
        hit_t = np.full((img_size, img_size), max_dist, dtype=np.float32)
        hit_h = np.zeros((img_size, img_size), dtype=np.float32)
        salience = np.zeros((img_size, img_size), dtype=np.float32)

        # Vectorized terrain heightfield raymarch (28 logarithmically spaced depth steps from 0.4m to 26m)
        t_steps = np.geomspace(0.42, max_dist, num=28).astype(np.float32)
        g_heights = self.terrain.grid_heights
        half_w = np.float32(self.terrain.width * 0.5)
        inv_stride = np.float32(1.0 / self.terrain.stride)
        n_max = self.terrain.num_samples_per_row - 1
        alive = np.ones((img_size, img_size), dtype=bool)
        light_dir = np.array([0.62, 0.72, 0.31], dtype=np.float32)

        if g_heights is not None:
            for t_val in t_steps:
                if not np.any(alive):
                    break
                pts = eye[None, None, :] + dirs * t_val
                ix = np.clip(((pts[..., 0] + half_w) * inv_stride).astype(np.int32), 0, n_max)
                iz = np.clip(((pts[..., 2] + half_w) * inv_stride).astype(np.int32), 0, n_max)
                terr_y = g_heights[ix, iz]
                crossed = alive & (pts[..., 1] <= terr_y)
                if np.any(crossed):
                    hit_t[crossed] = t_val
                    hit_h[crossed] = terr_y[crossed] - np.float32(ag.y)
                    uv_hit = np.stack([pts[crossed, 2], pts[crossed, 0]], axis=-1) * np.float32(0.1)
                    base_c = compute_strata_rgb(terr_y[crossed], uv_hit)
                    if self.terrain.grid_normals is not None:
                        nrm_c = self.terrain.grid_normals[ix[crossed], iz[crossed]]
                        ndotl = np.clip(nrm_c @ light_dir, 0.0, 1.0)[:, None]
                    else:
                        ndotl = np.float32(0.65)
                    fog = np.clip((t_val - 14.0) / 14.0, 0.0, 0.75)
                    shaded = base_c * (0.36 + 0.68 * ndotl)
                    rgb[crossed] = shaded * (1.0 - fog) + horizon_col * fog
                    alive[crossed] = False

        # Analytic ray-sphere / bounding-capsule intersection for all 3D world props & peer agents
        spheres: List[Tuple[np.ndarray, float, np.ndarray, float]] = []
        for pr in self.props.values():
            c_pos = np.array([pr.x, pr.y + pr.height * 0.5, pr.z], dtype=np.float32)
            r_eff = float(max(pr.radius, pr.height * 0.46))
            spheres.append((c_pos, r_eff, np.asarray(pr.rgb, dtype=np.float32), 1.0))
        for pk, peer in self.agents.items():
            if pk == ag.name:
                continue
            c_pos = np.array([peer.x, peer.y + peer.eye_height * 0.55, peer.z], dtype=np.float32)
            p_col = np.array([0.82, 0.24, 0.44], dtype=np.float32)
            spheres.append((c_pos, 0.42, p_col, 1.0))

        for center, rad, col_v, sal_v in spheres:
            oc = eye - center
            b = np.einsum("ijk,k->ij", dirs, oc)
            c_term = float(np.dot(oc, oc)) - rad * rad
            disc = b * b - c_term
            hit_mask = disc > 0.0
            if not np.any(hit_mask):
                continue
            t_sph = -b[hit_mask] - np.sqrt(np.maximum(0.0, disc[hit_mask]))
            closer = (t_sph > 0.12) & (t_sph < hit_t[hit_mask])
            if not np.any(closer):
                continue
            idx_y, idx_x = np.nonzero(hit_mask)
            iy_c = idx_y[closer]
            ix_c = idx_x[closer]
            ts_c = t_sph[closer]
            hit_t[iy_c, ix_c] = ts_c
            p_hit = eye[None, :] + dirs[iy_c, ix_c] * ts_c[:, None]
            hit_h[iy_c, ix_c] = p_hit[:, 1] - np.float32(ag.y)
            n_sph = (p_hit - center[None, :]) / max(1e-5, rad)
            nd = np.clip(n_sph @ light_dir, 0.0, 1.0)[:, None]
            rgb[iy_c, ix_c] = np.clip(col_v[None, :] * (0.38 + 0.72 * nd) + 0.12 * (nd ** 4), 0.0, 1.0)
            salience[iy_c, ix_c] = sal_v

        rgb_u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)

        # Downsample `(img_size, img_size)` -> `(grid_n, grid_n, 6)` retinal patch tensor
        blk = max(1, img_size // grid_n)
        trim = blk * grid_n
        rgb_b = rgb[:trim, :trim].reshape(grid_n, blk, grid_n, blk, 3).mean(axis=(1, 3))
        depth_norm = (1.0 - np.clip(hit_t[:trim, :trim] / max_dist, 0.0, 1.0)).reshape(grid_n, blk, grid_n, blk).mean(axis=(1, 3))
        height_norm = np.tanh(hit_h[:trim, :trim] * 0.45).reshape(grid_n, blk, grid_n, blk).mean(axis=(1, 3))
        sal_b = salience[:trim, :trim].reshape(grid_n, blk, grid_n, blk).max(axis=(1, 3))
        patches = np.concatenate(
            [rgb_b, depth_norm[..., None], height_norm[..., None], sal_b[..., None]],
            axis=-1,
        ).astype(np.float32)
        return patches, rgb_u8

    def snapshot(self, observer: str = "lily", include_jpeg: bool = True) -> Dict[str, Any]:
        """Serialize complete 3D room/terrain state, visible objects, and live retinal JPEG + 384-D patch vector."""
        patches, rgb_u8 = self.capture_retinal_rgbdh(observer=observer, grid_n=8, img_size=96)
        jpeg_b64 = ""
        if include_jpeg:
            buf = io.BytesIO()
            Image.fromarray(rgb_u8, mode="RGB").save(buf, format="JPEG", quality=84)
            jpeg_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        ag = self.agents.get(observer, self.agents["lily"])
        vis = self.visible_entities(observer=observer)
        # Local 9x9 foot/surround heightmap patch around Lily (for 3D foot/terrain HUD & spatial grounding)
        local_hm: List[List[float]] = []
        for dz_i in range(-4, 5):
            row_h: List[float] = []
            for dx_i in range(-4, 5):
                hx = ag.x + dx_i * 1.0
                hz = ag.z + dz_i * 1.0
                row_h.append(round(self.terrain.sample_height_bilinear(hx, hz), 3))
            local_hm.append(row_h)

        return {
            "ok": True,
            "observer": observer,
            "agents": {
                k: {
                    "x": round(a.x, 3),
                    "y": round(a.y, 3),
                    "z": round(a.z, 3),
                    "yaw_deg": round(a.yaw_deg, 1),
                    "pitch_deg": round(a.pitch_deg, 1),
                    "holding": a.holding,
                    "steps": a.steps,
                    "last_action": a.last_action,
                }
                for k, a in self.agents.items()
            },
            "props": [
                {
                    "key": p.key,
                    "kind": p.kind,
                    "x": round(p.x, 3),
                    "y": round(p.y, 3),
                    "z": round(p.z, 3),
                    "radius": p.radius,
                    "height": p.height,
                    "rgb": list(p.rgb),
                    "state": p.state,
                    "held_by": p.held_by,
                    "portable": p.portable,
                }
                for p in self.props.values()
            ],
            "visible": vis,
            "local_heightmap_9x9": local_hm,
            "retinal_shape": list(patches.shape),
            "retinal_vector": [round(float(v), 4) for v in patches.ravel()],
            "retinal_jpeg": jpeg_b64,
        }
