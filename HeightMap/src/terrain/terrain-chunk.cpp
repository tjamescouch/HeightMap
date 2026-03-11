#include "terrain-chunk.h"
#include "height-field.h"
#include <cmath>
#include <algorithm>
#include <limits>

TerrainChunk::TerrainChunk(int cx, int cz, const TerrainConfig& cfg)
    : chunkX(cx), chunkZ(cz), config(cfg) {}

TerrainChunk::~TerrainChunk() {
    releaseGPU();
}

void TerrainChunk::releaseGPU() {
    if (positionBuffer)  { positionBuffer->release();  positionBuffer  = nullptr; }
    if (normalBuffer)    { normalBuffer->release();    normalBuffer    = nullptr; }
    if (tangentBuffer)   { tangentBuffer->release();   tangentBuffer   = nullptr; }
    if (bitangentBuffer) { bitangentBuffer->release(); bitangentBuffer = nullptr; }
    if (indexBuffer)     { indexBuffer->release();     indexBuffer     = nullptr; }
    indexCount = 0;
}

void TerrainChunk::buildMesh(const HeightField& hf, int lodLevel) {
    state = ChunkState::Building;
    currentLOD = lodLevel;

    int step = 1 << lodLevel;
    int quadsPerSide = (config.chunkSamples - 1) / step;
    int vertsPerSide = quadsPerSide + 1;

    generateGrid(hf, vertsPerSide);
    computeNormals(vertsPerSide);
    generateIndices(vertsPerSide);
    addSkirts(vertsPerSide, 30.0f);

    state = ChunkState::UploadReady;
}

void TerrainChunk::generateGrid(const HeightField& hf, int vertsPerSide) {
    float chunkSize = config.chunkSize;

    float originX = chunkX * chunkSize;
    float originZ = chunkZ * chunkSize;
    float vertSpacing = chunkSize / static_cast<float>(vertsPerSide - 1);

    size_t numVerts = static_cast<size_t>(vertsPerSide) * vertsPerSide;
    cpuPositions.resize(numVerts);
    cpuTangents.resize(numVerts);
    cpuBitangents.resize(numVerts);

    float yMin =  std::numeric_limits<float>::max();
    float yMax = -std::numeric_limits<float>::max();

    for (int iz = 0; iz < vertsPerSide; ++iz) {
        float wz = originZ + iz * vertSpacing;
        for (int ix = 0; ix < vertsPerSide; ++ix) {
            float wx = originX + ix * vertSpacing;
            float h  = hf.getHeight(wx, wz);

            size_t idx = static_cast<size_t>(iz) * vertsPerSide + ix;
            cpuPositions[idx] = { wx, h, wz };

            if (h < yMin) yMin = h;
            if (h > yMax) yMax = h;

            float hR = hf.getHeight(wx + vertSpacing, wz);
            float hU = hf.getHeight(wx, wz + vertSpacing);
            cpuTangents[idx]   = simd::normalize(simd::float3{ vertSpacing, hR - h, 0.0f });
            cpuBitangents[idx] = simd::normalize(simd::float3{ 0.0f, hU - h, vertSpacing });
        }
    }

    aabbMin = { originX, yMin - 30.0f, originZ };  // extend for skirts
    aabbMax = { originX + chunkSize, yMax, originZ + chunkSize };
    center  = (aabbMin + aabbMax) * 0.5f;
}

void TerrainChunk::computeNormals(int vertsPerSide) {
    size_t numVerts = static_cast<size_t>(vertsPerSide) * vertsPerSide;
    cpuNormals.resize(numVerts, simd::float3{0, 0, 0});

    int quadsPerSide = vertsPerSide - 1;

    for (int iz = 0; iz < quadsPerSide; ++iz) {
        for (int ix = 0; ix < quadsPerSide; ++ix) {
            size_t i00 = static_cast<size_t>(iz)     * vertsPerSide + ix;
            size_t i10 = static_cast<size_t>(iz)     * vertsPerSide + ix + 1;
            size_t i01 = static_cast<size_t>(iz + 1) * vertsPerSide + ix;
            size_t i11 = static_cast<size_t>(iz + 1) * vertsPerSide + ix + 1;

            simd::float3 v00 = cpuPositions[i00];
            simd::float3 v10 = cpuPositions[i10];
            simd::float3 v01 = cpuPositions[i01];
            simd::float3 v11 = cpuPositions[i11];

            simd::float3 n1 = simd::normalize(simd::cross(v01 - v00, v10 - v00));
            cpuNormals[i00] += n1;
            cpuNormals[i01] += n1;
            cpuNormals[i10] += n1;

            simd::float3 n2 = simd::normalize(simd::cross(v01 - v10, v11 - v10));
            cpuNormals[i10] += n2;
            cpuNormals[i01] += n2;
            cpuNormals[i11] += n2;
        }
    }

    for (size_t i = 0; i < numVerts; ++i) {
        simd::float3 n = simd::normalize(cpuNormals[i]);
        simd::float3 t = cpuTangents[i];

        t = t - simd::dot(t, n) * n;
        float tLen = simd::length(t);
        if (tLen > 1e-6f) t = t / tLen;
        else t = simd::float3{1, 0, 0};

        simd::float3 b = simd::cross(n, t);

        cpuNormals[i]    = n;
        cpuTangents[i]   = t;
        cpuBitangents[i] = b;
    }
}

void TerrainChunk::generateIndices(int vertsPerSide) {
    int quadsPerSide = vertsPerSide - 1;
    cpuIndices.clear();
    cpuIndices.reserve(static_cast<size_t>(quadsPerSide) * quadsPerSide * 6);

    for (int iz = 0; iz < quadsPerSide; ++iz) {
        for (int ix = 0; ix < quadsPerSide; ++ix) {
            uint16_t i00 = static_cast<uint16_t>(iz       * vertsPerSide + ix);
            uint16_t i10 = static_cast<uint16_t>(iz       * vertsPerSide + ix + 1);
            uint16_t i01 = static_cast<uint16_t>((iz + 1) * vertsPerSide + ix);
            uint16_t i11 = static_cast<uint16_t>((iz + 1) * vertsPerSide + ix + 1);

            cpuIndices.push_back(i00);
            cpuIndices.push_back(i01);
            cpuIndices.push_back(i10);

            cpuIndices.push_back(i10);
            cpuIndices.push_back(i01);
            cpuIndices.push_back(i11);
        }
    }

    indexCount = static_cast<uint32_t>(cpuIndices.size());
}

void TerrainChunk::addSkirts(int vertsPerSide, float skirtDrop) {
    // Add vertical skirt geometry at all 4 edges to hide LOD seams.
    // For each edge vertex, duplicate it with Y dropped, and add 2 triangles.

    auto addEdgeSkirt = [&](int startIdx, int stride, int count, bool flipWinding) {
        for (int i = 0; i < count - 1; ++i) {
            uint16_t baseCount = static_cast<uint16_t>(cpuPositions.size());

            int idx0 = startIdx + i * stride;
            int idx1 = startIdx + (i + 1) * stride;

            simd::float3 p0 = cpuPositions[idx0];
            simd::float3 p1 = cpuPositions[idx1];
            simd::float3 p0d = { p0.x, p0.y - skirtDrop, p0.z };
            simd::float3 p1d = { p1.x, p1.y - skirtDrop, p1.z };

            simd::float3 n = cpuNormals[idx0];
            simd::float3 t = cpuTangents[idx0];
            simd::float3 b = cpuBitangents[idx0];

            // Add 2 new vertices (dropped)
            cpuPositions.push_back(p0d);
            cpuNormals.push_back(n);
            cpuTangents.push_back(t);
            cpuBitangents.push_back(b);

            cpuPositions.push_back(p1d);
            cpuNormals.push_back(cpuNormals[idx1]);
            cpuTangents.push_back(cpuTangents[idx1]);
            cpuBitangents.push_back(cpuBitangents[idx1]);

            uint16_t top0 = static_cast<uint16_t>(idx0);
            uint16_t top1 = static_cast<uint16_t>(idx1);
            uint16_t bot0 = baseCount;
            uint16_t bot1 = baseCount + 1;

            if (flipWinding) {
                // Reversed winding for outward-facing normals on north/east edges
                cpuIndices.push_back(top0);
                cpuIndices.push_back(top1);
                cpuIndices.push_back(bot0);

                cpuIndices.push_back(top1);
                cpuIndices.push_back(bot1);
                cpuIndices.push_back(bot0);
            } else {
                cpuIndices.push_back(top0);
                cpuIndices.push_back(bot0);
                cpuIndices.push_back(top1);

                cpuIndices.push_back(top1);
                cpuIndices.push_back(bot0);
                cpuIndices.push_back(bot1);
            }
        }
    };

    // North edge (iz=0, varying ix) — faces -Z, needs flipped winding
    addEdgeSkirt(0, 1, vertsPerSide, true);
    // South edge (iz=vertsPerSide-1, varying ix) — faces +Z, default winding
    addEdgeSkirt((vertsPerSide - 1) * vertsPerSide, 1, vertsPerSide, false);
    // West edge (ix=0, varying iz) — faces -X, default winding
    addEdgeSkirt(0, vertsPerSide, vertsPerSide, false);
    // East edge (ix=vertsPerSide-1, varying iz) — faces +X, needs flipped winding
    addEdgeSkirt(vertsPerSide - 1, vertsPerSide, vertsPerSide, true);

    indexCount = static_cast<uint32_t>(cpuIndices.size());
}

void TerrainChunk::uploadToGPU(MTL::Device* device) {
    // Save index count before releaseGPU() zeros it
    uint32_t savedIndexCount = static_cast<uint32_t>(cpuIndices.size());
    releaseGPU();

    size_t posSize   = cpuPositions.size()  * sizeof(simd::float3);
    size_t normSize  = cpuNormals.size()    * sizeof(simd::float3);
    size_t tanSize   = cpuTangents.size()   * sizeof(simd::float3);
    size_t bitanSize = cpuBitangents.size() * sizeof(simd::float3);
    size_t idxSize   = cpuIndices.size()    * sizeof(uint16_t);

    positionBuffer  = device->newBuffer(cpuPositions.data(),  posSize,   MTL::ResourceStorageModeManaged);
    normalBuffer    = device->newBuffer(cpuNormals.data(),    normSize,  MTL::ResourceStorageModeManaged);
    tangentBuffer   = device->newBuffer(cpuTangents.data(),   tanSize,   MTL::ResourceStorageModeManaged);
    bitangentBuffer = device->newBuffer(cpuBitangents.data(), bitanSize, MTL::ResourceStorageModeManaged);
    indexBuffer     = device->newBuffer(cpuIndices.data(),    idxSize,   MTL::ResourceStorageModeManaged);

    indexCount = savedIndexCount;

    cpuPositions.clear();   cpuPositions.shrink_to_fit();
    cpuNormals.clear();     cpuNormals.shrink_to_fit();
    cpuTangents.clear();    cpuTangents.shrink_to_fit();
    cpuBitangents.clear();  cpuBitangents.shrink_to_fit();
    cpuIndices.clear();     cpuIndices.shrink_to_fit();

    state = ChunkState::Ready;
}
