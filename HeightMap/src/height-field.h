//
//  height-field.h
//  HeightMap
//
//  Pure height sampling function — no instance state.
//  Infinite, deterministic terrain via cell-based procedural generation.
//

#ifndef HEIGHT_FIELD_H
#define HEIGHT_FIELD_H

#include <cmath>
#include <cstdint>

namespace HeightField {

// -------------------------------------------------------
// Hash-based deterministic RNG (no global iteration)
// -------------------------------------------------------

inline uint32_t hash2d(int x, int y)
{
    uint32_t h = static_cast<uint32_t>(x) * 374761393u
               + static_cast<uint32_t>(y) * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

// Returns float in [0, 1)
inline float hashFloat(int x, int y, int channel)
{
    uint32_t h = hash2d(x * 7 + channel, y * 13 + channel * 3);
    return float(h & 0xFFFFFFu) / float(0x1000000u);
}

// Returns float in [minVal, maxVal]
inline float hashInRange(int x, int y, int channel, float minVal, float maxVal)
{
    return minVal + hashFloat(x, y, channel) * (maxVal - minVal);
}

// -------------------------------------------------------
// Value noise + FBM for smooth baseline terrain
// -------------------------------------------------------

inline float valueNoise(float x, float z)
{
    int ix = static_cast<int>(std::floor(x));
    int iz = static_cast<int>(std::floor(z));
    float fx = x - ix;
    float fz = z - iz;

    // Smoothstep interpolation
    fx = fx * fx * (3.0f - 2.0f * fx);
    fz = fz * fz * (3.0f - 2.0f * fz);

    float v00 = hashFloat(ix,   iz,   99);
    float v10 = hashFloat(ix+1, iz,   99);
    float v01 = hashFloat(ix,   iz+1, 99);
    float v11 = hashFloat(ix+1, iz+1, 99);

    float a = v00 + (v10 - v00) * fx;
    float b = v01 + (v11 - v01) * fx;
    return a + (b - a) * fz;
}

inline float fbm(float x, float z, int octaves)
{
    float value = 0.0f;
    float amplitude = 1.0f;
    float frequency = 1.0f;
    float maxValue = 0.0f;

    for (int i = 0; i < octaves; i++)
    {
        value += amplitude * valueNoise(x * frequency, z * frequency);
        maxValue += amplitude;
        amplitude *= 0.5f;
        frequency *= 2.0f;
    }
    return value / maxValue;  // normalized [0, 1]
}

// -------------------------------------------------------
// Cell-based Gaussian mountains (infinite)
// -------------------------------------------------------

// Each cell is CELL_SIZE × CELL_SIZE world units.
// Mountains only affect points within MAX_MOUNTAIN_RADIUS units.
// We check the 3×3 neighborhood of cells around the query point.
static constexpr float CELL_SIZE = 8.0f;
static constexpr int   MAX_MOUNTAINS_PER_CELL = 3;
static constexpr float MAX_MOUNTAIN_RADIUS_SQ = 64.0f;  // 8 units, matching original

inline float cellMountains(float x, float z)
{
    int cellX = static_cast<int>(std::floor(x / CELL_SIZE));
    int cellZ = static_cast<int>(std::floor(z / CELL_SIZE));

    float height = 0.0f;

    for (int dx = -1; dx <= 1; dx++)
    {
        for (int dz = -1; dz <= 1; dz++)
        {
            int cx = cellX + dx;
            int cz = cellZ + dz;

            // Deterministic mountain count for this cell (0 to MAX_MOUNTAINS_PER_CELL)
            int numMountains = static_cast<int>(hashFloat(cx, cz, 0) * (MAX_MOUNTAINS_PER_CELL + 1));
            if (numMountains > MAX_MOUNTAINS_PER_CELL)
                numMountains = MAX_MOUNTAINS_PER_CELL;

            for (int i = 0; i < numMountains; i++)
            {
                // Mountain center within this cell (world coords)
                float mcx = (cx + hashFloat(cx, cz, i * 10 + 1)) * CELL_SIZE;
                float mcz = (cz + hashFloat(cx, cz, i * 10 + 2)) * CELL_SIZE;

                float ddx = x - mcx;
                float ddz = z - mcz;

                // Early out — same radius as original
                if (ddx * ddx + ddz * ddz > MAX_MOUNTAIN_RADIUS_SQ)
                    continue;

                // Mountain parameters — same ranges as original
                float amplitude   = hashInRange(cx, cz, i * 10 + 3, -0.3f, 1.7f);
                float sigma       = hashInRange(cx, cz, i * 10 + 4,  0.5f, 2.0f);
                float orientation = hashInRange(cx, cz, i * 10 + 5,  0.0f, 2.0f * float(M_PI));
                float majorAxis   = hashInRange(cx, cz, i * 10 + 6,  0.5f, 2.5f);
                float minorAxis   = hashInRange(cx, cz, i * 10 + 7,  0.5f, 2.5f);

                // Rotate offset by orientation
                float cosTheta = std::cos(orientation);
                float sinTheta = std::sin(orientation);
                float dxp =  ddx * cosTheta + ddz * sinTheta;
                float dzp = -ddx * sinTheta + ddz * cosTheta;

                float ellipseDist = (dxp * dxp) / (majorAxis * majorAxis)
                                  + (dzp * dzp) / (minorAxis * minorAxis);

                height += amplitude * std::exp(-ellipseDist / (2.0f * sigma * sigma));
            }
        }
    }

    return height;
}

// -------------------------------------------------------
// Main height sampling function
// -------------------------------------------------------

// Sample terrain height at world position (x, z).
// Deterministic — same (x, z) always returns same height.
// Works for any (x, z), producing infinite procedural terrain.
inline float sampleHeight(float x, float z)
{
    // Smooth rolling baseline from FBM (5 octaves)
    // Centered around 0, amplitude ~0.3
    float baseline = (fbm(x * 0.02f, z * 0.02f, 5) - 0.5f) * 0.6f;

    // Cell-based Gaussian mountains
    float mountains = cellMountains(x, z);

    return baseline + mountains;
}

} // namespace HeightField

#endif // HEIGHT_FIELD_H
