#include "height-field.h"
#include <cmath>
#include <algorithm>

// ── Value noise + FBM ───────────────────────────────────────────────────────

static float hash2D(int ix, int iz) {
    int n = ix * 374761393 + iz * 668265263;
    n = (n ^ (n >> 13)) * 1274126177;
    n = n ^ (n >> 16);
    return static_cast<float>(n & 0x7fffffff) / 1073741823.5f * 2.0f - 1.0f;
}

static float valueNoise(float x, float z) {
    int ix = static_cast<int>(std::floor(x));
    int iz = static_cast<int>(std::floor(z));
    float fx = x - ix;
    float fz = z - iz;

    fx = fx * fx * (3.0f - 2.0f * fx);
    fz = fz * fz * (3.0f - 2.0f * fz);

    float v00 = hash2D(ix, iz);
    float v10 = hash2D(ix + 1, iz);
    float v01 = hash2D(ix, iz + 1);
    float v11 = hash2D(ix + 1, iz + 1);

    float v0 = v00 + (v10 - v00) * fx;
    float v1 = v01 + (v11 - v01) * fx;
    return v0 + (v1 - v0) * fz;
}

static float fbm(float x, float z, int octaves, float lacunarity = 2.0f, float gain = 0.5f) {
    float sum = 0.0f;
    float amp = 1.0f;
    float freq = 1.0f;
    float maxAmp = 0.0f;

    for (int i = 0; i < octaves; ++i) {
        sum += amp * valueNoise(x * freq, z * freq);
        maxAmp += amp;
        amp *= gain;
        freq *= lacunarity;
    }

    return sum / maxAmp;
}

// ── Cell-based mountain generation ──────────────────────────────────────────

static constexpr float MOUNTAIN_RADIUS = 120.0f;
static constexpr float MOUNTAIN_MAX_SQ = MOUNTAIN_RADIUS * MOUNTAIN_RADIUS;

static uint32_t cellHash(int x, int z, int seed) {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u
               + static_cast<uint32_t>(z) * 668265263u
               + static_cast<uint32_t>(seed) * 1274126177u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

static float cellHashFloat(int x, int z, int seed) {
    return static_cast<float>(cellHash(x, z, seed) & 0xFFFFFFu) / 16777215.0f;
}

int HeightField::getMountainsForCell(int cellX, int cellZ, Mountain* out) const {
    uint32_t h = cellHash(cellX, cellZ, 0);
    int count = static_cast<int>(h % 5);  // 0-4 mountains per cell
    if (count > MAX_MOUNTAINS_PER_CELL) count = MAX_MOUNTAINS_PER_CELL;

    float cellOriginX = cellX * GRID_CELL_SIZE;
    float cellOriginZ = cellZ * GRID_CELL_SIZE;

    for (int i = 0; i < count; ++i) {
        Mountain& m = out[i];
        int s = i * 10;

        m.centerX   = cellOriginX + cellHashFloat(cellX, cellZ, s + 1) * GRID_CELL_SIZE;
        m.centerZ   = cellOriginZ + cellHashFloat(cellX, cellZ, s + 2) * GRID_CELL_SIZE;
        m.amplitude = cellHashFloat(cellX, cellZ, s + 3) * 35.0f - 5.0f;   // [-5, 30]
        m.sigma     = 10.0f + cellHashFloat(cellX, cellZ, s + 4) * 30.0f;   // [10, 40]

        float orientation = cellHashFloat(cellX, cellZ, s + 5) * 6.28318530f;
        m.cosTheta  = std::cos(orientation);
        m.sinTheta  = std::sin(orientation);
        m.majorAxis = 15.0f + cellHashFloat(cellX, cellZ, s + 6) * 45.0f;   // [15, 60]
        m.minorAxis = 15.0f + cellHashFloat(cellX, cellZ, s + 7) * 45.0f;   // [15, 60]
    }
    return count;
}

// ── Height sampling ─────────────────────────────────────────────────────────

float HeightField::sampleHeight(float x, float z) const {
    // Continental-scale terrain (wavelength ~2500-5000 units)
    float continental = 30.0f * fbm(x * 0.0004f, z * 0.0004f, 4);

    // Regional hills (wavelength ~300-700 units)
    float regional = 15.0f * fbm(x * 0.0015f + 137.0f, z * 0.0015f + 241.0f, 4);

    // Local terrain detail (wavelength ~60-150 units)
    float detail = 4.0f * fbm(x * 0.007f + 519.0f, z * 0.007f + 347.0f, 3);

    // Ruggedness mask: concentrates mountains in certain regions
    float ruggedness = fbm(x * 0.00025f + 700.0f, z * 0.00025f + 800.0f, 3);
    ruggedness = std::max(0.0f, ruggedness);
    ruggedness = ruggedness * ruggedness * 4.0f;
    ruggedness = std::min(ruggedness, 1.0f);

    // Mountain peaks from neighboring cells
    int cx = static_cast<int>(std::floor(x / GRID_CELL_SIZE));
    int cz = static_cast<int>(std::floor(z / GRID_CELL_SIZE));

    float mountainHeight = 0.0f;
    Mountain cellMountains[MAX_MOUNTAINS_PER_CELL];

    for (int dz = -1; dz <= 1; ++dz) {
        for (int dx = -1; dx <= 1; ++dx) {
            int n = getMountainsForCell(cx + dx, cz + dz, cellMountains);
            for (int i = 0; i < n; ++i) {
                const Mountain& m = cellMountains[i];
                float ddx = x - m.centerX;
                float ddz = z - m.centerZ;
                if (ddx * ddx + ddz * ddz > MOUNTAIN_MAX_SQ) continue;

                float dxP =  ddx * m.cosTheta + ddz * m.sinTheta;
                float dzP = -ddx * m.sinTheta + ddz * m.cosTheta;
                float ellipse = (dxP * dxP) / (m.majorAxis * m.majorAxis)
                              + (dzP * dzP) / (m.minorAxis * m.minorAxis);
                mountainHeight += m.amplitude * std::exp(-ellipse / (2.0f * m.sigma * m.sigma));
            }
        }
    }

    // +10 bias shifts average height into grass zone
    return continental + regional + detail + mountainHeight * ruggedness + 10.0f;
}

// ── Public API ───────────────────────────────────────────────────────────────

float HeightField::getHeight(float worldX, float worldZ) const {
    return sampleHeight(worldX, worldZ);
}

simd::float3 HeightField::getNormal(float worldX, float worldZ) const {
    float eps = 0.5f;

    float hL = getHeight(worldX - eps, worldZ);
    float hR = getHeight(worldX + eps, worldZ);
    float hD = getHeight(worldX, worldZ - eps);
    float hU = getHeight(worldX, worldZ + eps);

    simd::float3 n = {
        (hL - hR) / (2.0f * eps),
        1.0f,
        (hD - hU) / (2.0f * eps)
    };
    return simd::normalize(n);
}
