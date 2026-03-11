//
//  terrain-chunk.cpp
//  HeightMap
//

#include "terrain-chunk.h"
#include "../height-field.h"
#include <simd/simd.h>
#include <cstdio>
#include <cmath>

TerrainChunk::TerrainChunk(float originX, float originZ, float size, int samplesPerRow)
    : originX(originX)
    , originZ(originZ)
    , size(size)
    , samplesPerRow(samplesPerRow)
    , stride(size / samplesPerRow)
{
}

void TerrainChunk::build()
{
    const int N = samplesPerRow;
    const int numCells = N - 1;

    // Reserve output arrays
    size_t totalVerts = numCells * numCells * 6;
    positions.reserve(totalVerts);
    normals.reserve(totalVerts);
    tangents.reserve(totalVerts);
    bitangents.reserve(totalVerts);
    colors.reserve(totalVerts);

    // 1) Build grid positions
    std::vector<simd::float3> gridPositions(N * N);
    for (int ix = 0; ix < N; ++ix)
    {
        float px = originX + ix * stride;
        for (int iy = 0; iy < N; ++iy)
        {
            float pz = originZ + iy * stride;
            float h = HeightField::sampleHeight(px, pz);
            gridPositions[ix * N + iy] = simd::float3{ px, h, pz };
        }
    }

    // 2) Build UVs for tangent computation (normalized [0,1] within chunk)
    std::vector<simd::float2> gridUVs(N * N);
    for (int ix = 0; ix < N; ++ix)
    {
        float u = float(ix) / float(N - 1);
        for (int iy = 0; iy < N; ++iy)
        {
            float v = float(iy) / float(N - 1);
            gridUVs[ix * N + iy] = simd::float2{u, v};
        }
    }

    // 3) Accumulate normals, tangents, bitangents
    std::vector<simd::float3> accNormals(N * N, simd::float3{0.f, 0.f, 0.f});
    std::vector<simd::float3> accTangents(N * N, simd::float3{0.f, 0.f, 0.f});
    std::vector<simd::float3> accBitangents(N * N, simd::float3{0.f, 0.f, 0.f});

    auto computeTangentBitangent = [&](int i0, int i1, int i2) {
        simd::float3 p0 = gridPositions[i0];
        simd::float3 p1 = gridPositions[i1];
        simd::float3 p2 = gridPositions[i2];

        simd::float2 uv0 = gridUVs[i0];
        simd::float2 uv1 = gridUVs[i1];
        simd::float2 uv2 = gridUVs[i2];

        simd::float3 e1 = p1 - p0;
        simd::float3 e2 = p2 - p0;

        simd::float2 dUV1 = uv1 - uv0;
        simd::float2 dUV2 = uv2 - uv0;

        float denom = dUV1.x * dUV2.y - dUV1.y * dUV2.x;
        if (fabs(denom) < 1e-8f) return;
        float r = 1.0f / denom;

        simd::float3 T = (e1 * dUV2.y - e2 * dUV1.y) * r;
        simd::float3 B = (e2 * dUV1.x - e1 * dUV2.x) * r;

        accTangents[i0] += T;  accTangents[i1] += T;  accTangents[i2] += T;
        accBitangents[i0] += B; accBitangents[i1] += B; accBitangents[i2] += B;
    };

    for (int ix = 0; ix < numCells; ++ix)
    {
        for (int iy = 0; iy < numCells; ++iy)
        {
            int idx00 = ix * N + iy;
            int idx01 = ix * N + (iy + 1);
            int idx10 = (ix + 1) * N + iy;
            int idx11 = (ix + 1) * N + (iy + 1);

            simd::float3 v00 = gridPositions[idx00];
            simd::float3 v01 = gridPositions[idx01];
            simd::float3 v10 = gridPositions[idx10];
            simd::float3 v11 = gridPositions[idx11];

            // Triangle 1: v00 → v01 → v10
            simd::float3 side1_1 = v01 - v00;
            simd::float3 side2_1 = v10 - v00;
            simd::float3 normalT1 = simd::normalize(simd::cross(side1_1, side2_1));

            accNormals[idx00] += normalT1;
            accNormals[idx01] += normalT1;
            accNormals[idx10] += normalT1;

            // Triangle 2: v10 → v01 → v11
            simd::float3 side1_2 = v01 - v10;
            simd::float3 side2_2 = v11 - v10;
            simd::float3 normalT2 = simd::normalize(simd::cross(side1_2, side2_2));

            accNormals[idx10] += normalT2;
            accNormals[idx01] += normalT2;
            accNormals[idx11] += normalT2;

            computeTangentBitangent(idx00, idx01, idx10);
            computeTangentBitangent(idx10, idx01, idx11);
        }
    }

    // 4) Orthonormalize
    for (int i = 0; i < N * N; i++)
    {
        simd::float3 n = simd::normalize(accNormals[i]);
        simd::float3 t = accTangents[i];
        simd::float3 b = accBitangents[i];

        float dt = simd::dot(n, t);
        t = t - dt * n;
        t = simd::normalize(t);

        simd::float3 bCross = simd::cross(n, t);
        if (simd::length_squared(bCross) < 1e-10f) {
            bCross = simd::normalize(b);
        }

        accNormals[i] = n;
        accTangents[i] = t;
        accBitangents[i] = bCross;
    }

    // 5) Emit expanded (non-indexed) vertices
    for (int ix = 0; ix < numCells; ++ix)
    {
        for (int iy = 0; iy < numCells; ++iy)
        {
            int idx00 = ix * N + iy;
            int idx01 = ix * N + (iy + 1);
            int idx10 = (ix + 1) * N + iy;
            int idx11 = (ix + 1) * N + (iy + 1);

            simd::float3 v00 = gridPositions[idx00];
            simd::float3 v01 = gridPositions[idx01];
            simd::float3 v10 = gridPositions[idx10];
            simd::float3 v11 = gridPositions[idx11];

            simd::float3 n00 = accNormals[idx00];
            simd::float3 n01 = accNormals[idx01];
            simd::float3 n10 = accNormals[idx10];
            simd::float3 n11 = accNormals[idx11];

            simd::float3 t00 = accTangents[idx00];
            simd::float3 t01 = accTangents[idx01];
            simd::float3 t10 = accTangents[idx10];
            simd::float3 t11 = accTangents[idx11];

            simd::float3 b00 = accBitangents[idx00];
            simd::float3 b01 = accBitangents[idx01];
            simd::float3 b10 = accBitangents[idx10];
            simd::float3 b11 = accBitangents[idx11];

            // Triangle 1: v00, v01, v10
            positions.push_back(v00);  normals.push_back(n00);
            tangents.push_back(t00);   bitangents.push_back(b00);
            colors.push_back(simd::float3{1.0f, 0.0f, 0.0f});

            positions.push_back(v01);  normals.push_back(n01);
            tangents.push_back(t01);   bitangents.push_back(b01);
            colors.push_back(simd::float3{1.0f, 1.0f, 0.0f});

            positions.push_back(v10);  normals.push_back(n10);
            tangents.push_back(t10);   bitangents.push_back(b10);
            colors.push_back(simd::float3{1.0f, 0.5f, 0.0f});

            // Triangle 2: v10, v01, v11
            positions.push_back(v10);  normals.push_back(n10);
            tangents.push_back(t10);   bitangents.push_back(b10);
            colors.push_back(simd::float3{1.0f, 0.0f, 1.0f});

            positions.push_back(v01);  normals.push_back(n01);
            tangents.push_back(t01);   bitangents.push_back(b01);
            colors.push_back(simd::float3{1.0f, 1.0f, 1.0f});

            positions.push_back(v11);  normals.push_back(n11);
            tangents.push_back(t11);   bitangents.push_back(b11);
            colors.push_back(simd::float3{1.0f, 0.5f, 1.0f});
        }
    }

    printf("TerrainChunk build finished at (%.1f, %.1f). Generated %zu vertices\n",
           originX, originZ, positions.size());
}
