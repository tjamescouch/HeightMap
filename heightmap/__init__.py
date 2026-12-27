"""Pure-Python procedural heightmap terrain, embodied 3D prop world, and macOS Metal renderer."""

from .camera import Camera, look_at_matrix, make_orthographic_matrix, make_projection_matrix
from .terrain import HeightMap, compute_strata_rgb
from .world import AgentBody, HeightMapWorld, WorldProp

__all__ = [
    "AgentBody",
    "Camera",
    "HeightMap",
    "HeightMapWorld",
    "WorldProp",
    "compute_strata_rgb",
    "look_at_matrix",
    "make_orthographic_matrix",
    "make_projection_matrix",
]
