# HeightMap

![HeightMap Native macOS Metal Procedural Terrain](heightmap/assets/heightmap_preview.png)

Pure-Python procedural heightmap world, interactive 3D object environment, and native macOS Metal GPU renderer — **zero `metal-cpp`, zero `stb_image.h`, zero redistributed third-party C++ headers (100% MIT)**.

## Highlights

- **Exact Procedural Terrain Math, ~250x Faster Build:** Vectorized NumPy implementation of the 4,500 anisotropic rotated Gaussian mountain field (`width=300`, `samples=300`, `536,406` vertices with smooth accumulated normals and Gram–Schmidt orthonormalized TBN tangents/bitangents) builds in **~0.2s** instead of ~60s.
- **Native 60 FPS Apple Metal Shaders via Python:** Compiles the full Metal Shading Language pipeline (orthographic directional shadow pass, TBN Perlin bump-mapped strata shader across sand/dirt/grass/snow, Gaussian blotches, distance fog, Blinn–Phong specular, 6-face skybox cubemap, and 3D interactive world props) directly through macOS `Metal.framework` and `MetalKit.framework` via PyObjC.
- **Embodied Agent World & RGB-Height-Depth Retinal Sensor (`HeightMapWorld`):** First-class Python API for embodied agents (such as `Kindera` / `Lily`) to walk grounded across `get_height(x, z)`, interact with 3D room/clearing props, and capture egocentric `[8, 8, 6]` `(R, G, B, Depth, Height, Salience)` retinal tensors alongside first-person RGB eye frames.

## Run It

```bash
pip install -e ".[metal]"
python3 -m unittest discover -s tests -v

# Launch interactive 60 FPS Metal window (W/A/S/D/Q/E/Z/C + Arrow keys, F toggles grounded walk vs flight)
python3 -m heightmap

# Render a headless first-person snapshot + retinal tensor audit
python3 -m heightmap --headless-snapshot preview.jpg
```
