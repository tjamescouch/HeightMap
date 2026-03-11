#ifndef TERRAIN_MANAGER_H
#define TERRAIN_MANAGER_H

#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <atomic>
#include <Metal/Metal.hpp>
#include "terrain-config.h"
#include "height-field.h"
#include "terrain-chunk.h"
#include "frustum.h"

struct ChunkRenderInfo {
    int   chunkX, chunkZ;
    float distance;
};

struct BuildRequest {
    int chunkX, chunkZ;
    int lodLevel;
};

struct BuildResult {
    uint64_t key;
    std::unique_ptr<TerrainChunk> chunk;
};

class TerrainManager {
public:
    TerrainManager(MTL::Device* device, const TerrainConfig& config);
    ~TerrainManager();

    void initialize();
    bool isReady() const { return ready.load(); }

    void update(simd::float3 cameraPos, simd::float4x4 viewProjMatrix);

    void drawTerrain(MTL::RenderCommandEncoder* enc, MTL::Buffer* frameData);
    void drawShadow(MTL::RenderCommandEncoder* enc, MTL::Buffer* shadowUniforms);

    float getHeightAt(float worldX, float worldZ) const;
    const TerrainConfig& getConfig() const { return config; }

private:
    MTL::Device*   device;
    TerrainConfig  config;
    HeightField    heightField;
    std::atomic<bool> ready{false};

    // Chunk storage: 64-bit key for infinite signed coordinates
    std::unordered_map<uint64_t, std::unique_ptr<TerrainChunk>> chunks;
    std::unordered_set<uint64_t> pendingKeys;

    // Visible chunks (updated each frame)
    std::vector<ChunkRenderInfo> visibleChunks;
    Frustum frustum;
    simd::float3 lastCameraPos = {0, 0, 0};

    // Worker threads
    std::vector<std::thread> workerThreads;
    std::mutex workerMutex;
    std::condition_variable workerCV;
    std::deque<BuildRequest> buildQueue;
    std::deque<BuildResult> uploadQueue;
    std::atomic<bool> shutdownWorkers{false};

    // Frame counter for throttled streaming
    int frameCounter = 0;

    // Helpers
    uint64_t chunkKey(int cx, int cz) const {
        return (static_cast<uint64_t>(static_cast<uint32_t>(cz)) << 32)
             |  static_cast<uint64_t>(static_cast<uint32_t>(cx));
    }
    int computeLOD(float distance) const;
    void workerLoop();
    void startWorkers();
    void stopWorkers();
    void processUploads();
    void streamChunks(simd::float3 cameraPos);
    void unloadDistantChunks(simd::float3 cameraPos);
};

#endif
