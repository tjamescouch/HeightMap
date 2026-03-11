//
//  terrain-manager.h
//  HeightMap
//
//  Manages dynamic loading/unloading of terrain chunks around the camera.
//

#ifndef TERRAIN_MANAGER_H
#define TERRAIN_MANAGER_H

#include "terrain-chunk.h"
#include "../common.h"
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <atomic>

// Forward declarations
namespace MTL {
class Device;
class Buffer;
class RenderCommandEncoder;
class Library;
}

struct ChunkKey {
    int cx, cz;

    bool operator==(const ChunkKey& other) const {
        return cx == other.cx && cz == other.cz;
    }
};

struct ChunkKeyHash {
    size_t operator()(const ChunkKey& k) const {
        return std::hash<int>()(k.cx) ^ (std::hash<int>()(k.cz) << 16);
    }
};

// A chunk that has been uploaded to the GPU and is ready to draw
struct LoadedChunk {
    MTL::Buffer*  positionsBuffer   = nullptr;
    MTL::Buffer*  colorsBuffer      = nullptr;
    MTL::Buffer*  normalsBuffer     = nullptr;
    MTL::Buffer*  tangentsBuffer    = nullptr;
    MTL::Buffer*  bitangentsBuffer  = nullptr;
    MTL::Buffer*  argBuffer         = nullptr;
    size_t        vertexCount       = 0;
};

// Built geometry from worker thread, waiting for GPU upload
struct BuiltChunkData {
    ChunkKey      key;
    TerrainChunk  geometry;

    BuiltChunkData(ChunkKey k, TerrainChunk&& g)
        : key(k), geometry(std::move(g)) {}
};

class TerrainManager
{
public:
    TerrainManager(MTL::Device* device, MTL::Library* shaderLibrary,
                   float chunkSize, int samplesPerChunk);
    ~TerrainManager();

    // Call each frame with camera position. Loads/unloads chunks as needed.
    void update(float cameraX, float cameraZ);

    // Draw all loaded chunks (sets pipeline state per chunk).
    void drawTerrain(MTL::RenderCommandEncoder* enc, MTL::Buffer* frameData);

    // Draw all loaded chunks into shadow pass (positions only).
    void drawShadow(MTL::RenderCommandEncoder* enc);

    // Query height at any world position.
    float getHeightAt(float x, float z) const;

private:
    void uploadChunkToGPU(const TerrainChunk& geometry, LoadedChunk& chunk);
    void releaseChunkGPU(LoadedChunk& chunk);
    void workerLoop();

    MTL::Device*  _device;
    MTL::Library* _shaderLibrary;

    float _chunkSize;
    int   _samplesPerChunk;
    float _chunkStride;
    float _chunkSpan;

    float _loadRadius  = 200.0f;
    float _unloadRadius = 250.0f;

    // GPU-ready chunks (main thread only)
    std::unordered_map<ChunkKey, LoadedChunk, ChunkKeyHash> _chunks;

    // Keys currently in the build queue or being built (protected by _queueMutex)
    std::unordered_set<ChunkKey, ChunkKeyHash> _pendingKeys;

    // Build request queue (worker consumes)
    struct BuildRequest {
        ChunkKey key;
        float ox, oz;
    };
    std::queue<BuildRequest>  _buildQueue;
    std::mutex               _queueMutex;
    std::condition_variable  _queueCV;
    std::atomic<bool>        _shutdown{false};

    // Built chunks waiting for GPU upload (worker produces, main consumes)
    std::vector<BuiltChunkData> _builtQueue;
    std::mutex                  _builtMutex;

    std::thread _workerThread;
};

#endif // TERRAIN_MANAGER_H
