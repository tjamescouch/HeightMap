"""CLI entrypoint for pure-Python HeightMap (`python3 -m heightmap`)."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from PIL import Image

from .world import HeightMapWorld


def main() -> int:
    ap = argparse.ArgumentParser(description="Pure-Python HeightMap terrain & embodied Metal renderer.")
    ap.add_argument("--samples", type=int, default=300, help="Grid samples per row (default: 300)")
    ap.add_argument("--width", type=float, default=300.0, help="World width in meters (default: 300.0)")
    ap.add_argument("--walk", action="store_true", help="Start clamped to grounded walking height on terrain")
    ap.add_argument("--headless-snapshot", default="", help="Render a headless first-person snapshot JPEG/PNG and exit")
    args = ap.parse_args()

    if args.headless_snapshot:
        t0 = time.perf_counter()
        world = HeightMapWorld(samples=min(args.samples, 160), width=min(args.width, 160.0))
        patches, rgb = world.capture_retinal_rgbdh(observer="lily", grid_n=8, img_size=192)
        out_p = Path(args.headless_snapshot).expanduser().resolve()
        Image.fromarray(rgb, mode="RGB").save(out_p)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"[heightmap] Built world & rendered {rgb.shape[1]}x{rgb.shape[0]} snapshot + {tuple(patches.shape)} retinal tensor "
            f"to {out_p} in {dt_ms:.1f} ms"
        )
        return 0

    from .renderer import run_desktop_app

    return run_desktop_app(samples=args.samples, width=args.width, walk=args.walk)


if __name__ == "__main__":
    raise SystemExit(main())
