#ifndef HEIGHT_FIELD_H
#define HEIGHT_FIELD_H

#include <simd/simd.h>
#include <cmath>

struct Mountain {
    float amplitude;
    float centerX, centerZ;
    float sigma;
    float cosTheta, sinTheta;
    float majorAxis, minorAxis;
};

class HeightField {
public:
    HeightField() = default;

    float getHeight(float worldX, float worldZ) const;
    simd::float3 getNormal(float worldX, float worldZ) const;

private:
    static constexpr float GRID_CELL_SIZE = 120.0f;
    static constexpr int   MAX_MOUNTAINS_PER_CELL = 3;

    float sampleHeight(float x, float z) const;
    int getMountainsForCell(int cellX, int cellZ, Mountain* out) const;
};

#endif
