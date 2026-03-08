#ifndef TERRAIN_CHUNK_H
#define TERRAIN_CHUNK_H

#include <vector>
#include <atomic>
#include <simd/simd.h>
#include <Metal/Metal.hpp>
#include "terrain-config.h"

class HeightField;

enum class ChunkState {
    Unloaded,
    Building,
    UploadReady,    // CPU mesh built, waiting for GPU upload
    Ready
};

class TerrainChunk {
public:
    TerrainChunk(int chunkX, int chunkZ, const TerrainConfig& config);
    ~TerrainChunk();

    void buildMesh(const HeightField& hf, int lodLevel);
    void uploadToGPU(MTL::Device* device);
    void releaseGPU();

    int getChunkX() const { return chunkX; }
    int getChunkZ() const { return chunkZ; }
    int getLOD()    const { return currentLOD; }
    ChunkState getState() const { return state; }
    void setState(ChunkState s) { state = s; }

    // Bounding box (world space)
    simd::float3 aabbMin = {0, 0, 0};
    simd::float3 aabbMax = {0, 0, 0};
    simd::float3 center  = {0, 0, 0};

    // GPU resources
    MTL::Buffer* positionBuffer   = nullptr;
    MTL::Buffer* normalBuffer     = nullptr;
    MTL::Buffer* tangentBuffer    = nullptr;
    MTL::Buffer* bitangentBuffer  = nullptr;
    MTL::Buffer* indexBuffer      = nullptr;
    uint32_t     indexCount       = 0;

    // CPU-side mesh data (public so manager can check readiness)
    std::vector<simd::float3> cpuPositions;
    std::vector<simd::float3> cpuNormals;
    std::vector<simd::float3> cpuTangents;
    std::vector<simd::float3> cpuBitangents;
    std::vector<uint16_t>     cpuIndices;

private:
    int chunkX, chunkZ;
    int currentLOD = 0;
    ChunkState state = ChunkState::Unloaded;
    TerrainConfig config;

    void generateGrid(const HeightField& hf, int vertsPerSide);
    void computeNormals(int vertsPerSide);
    void generateIndices(int vertsPerSide);
    void addSkirts(int vertsPerSide, float skirtDrop);
};

#endif
