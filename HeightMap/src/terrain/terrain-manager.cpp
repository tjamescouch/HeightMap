#include "terrain-manager.h"
#include <cstdio>
#include <algorithm>
#include <cmath>

TerrainManager::TerrainManager(MTL::Device* dev, const TerrainConfig& cfg)
    : device(dev->retain()), config(cfg) {}

TerrainManager::~TerrainManager() {
    stopWorkers();
    chunks.clear();
    device->release();
}

// ── Initialization ──────────────────────────────────────────────────────────

void TerrainManager::initialize() {
    printf("TerrainManager: starting terrain streaming (chunk size %.0f, infinite world).\n",
           config.chunkSize);

    startWorkers();
    ready = true;
}

// ── Worker threads ──────────────────────────────────────────────────────────

void TerrainManager::startWorkers() {
    int numWorkers = std::max(1, std::min(4, static_cast<int>(std::thread::hardware_concurrency()) / 2));
    printf("TerrainManager: starting %d worker threads.\n", numWorkers);

    for (int i = 0; i < numWorkers; ++i) {
        workerThreads.emplace_back([this]{ workerLoop(); });
    }
}

void TerrainManager::stopWorkers() {
    shutdownWorkers = true;
    workerCV.notify_all();
    for (auto& t : workerThreads) {
        if (t.joinable()) t.join();
    }
    workerThreads.clear();
}

void TerrainManager::workerLoop() {
    while (true) {
        BuildRequest req;
        {
            std::unique_lock<std::mutex> lock(workerMutex);
            workerCV.wait(lock, [this]{
                return !buildQueue.empty() || shutdownWorkers.load();
            });
            if (shutdownWorkers.load() && buildQueue.empty()) break;
            req = buildQueue.front();
            buildQueue.pop_front();
        }

        auto chunk = std::make_unique<TerrainChunk>(req.chunkX, req.chunkZ, config);
        chunk->buildMesh(heightField, req.lodLevel);

        {
            std::lock_guard<std::mutex> lock(workerMutex);
            uploadQueue.push_back({chunkKey(req.chunkX, req.chunkZ), std::move(chunk)});
        }
    }
}

// ── LOD computation ─────────────────────────────────────────────────────────

int TerrainManager::computeLOD(float distance) const {
    for (int i = 0; i < config.numLODLevels; ++i) {
        if (distance < config.lodDistances[i]) return i;
    }
    return config.numLODLevels - 1;
}

// ── Per-frame upload processing ─────────────────────────────────────────────

void TerrainManager::processUploads() {
    std::lock_guard<std::mutex> lock(workerMutex);
    int uploaded = 0;
    while (!uploadQueue.empty() && uploaded < config.maxChunksPerFrame) {
        auto result = std::move(uploadQueue.front());
        uploadQueue.pop_front();

        result.chunk->uploadToGPU(device);
        pendingKeys.erase(result.key);
        chunks[result.key] = std::move(result.chunk);
        ++uploaded;
    }
}

// ── Chunk streaming (infinite) ──────────────────────────────────────────────

void TerrainManager::streamChunks(simd::float3 cameraPos) {
    float cs = config.chunkSize;

    // Camera chunk coordinates (signed, works for negative positions)
    int camCX = static_cast<int>(std::floor(cameraPos.x / cs));
    int camCZ = static_cast<int>(std::floor(cameraPos.z / cs));
    int chunkRadius = static_cast<int>(std::ceil(config.loadRadius / cs));

    std::vector<BuildRequest> newRequests;

    // Check current build queue size to enforce cap
    int currentQueueSize;
    {
        std::lock_guard<std::mutex> lock(workerMutex);
        currentQueueSize = static_cast<int>(buildQueue.size());
    }
    if (currentQueueSize >= config.maxBuildQueueSize) return;

    for (int dz = -chunkRadius; dz <= chunkRadius; ++dz) {
        for (int dx = -chunkRadius; dx <= chunkRadius; ++dx) {
            int cx = camCX + dx;
            int cz = camCZ + dz;

            // Distance from camera to chunk center
            float chunkCenterX = (cx + 0.5f) * cs;
            float chunkCenterZ = (cz + 0.5f) * cs;
            float ddx = cameraPos.x - chunkCenterX;
            float ddz = cameraPos.z - chunkCenterZ;
            float dist = std::sqrt(ddx * ddx + ddz * ddz);

            if (dist > config.loadRadius) continue;

            uint64_t key = chunkKey(cx, cz);
            int desiredLOD = computeLOD(dist);

            if (pendingKeys.count(key)) continue;

            auto it = chunks.find(key);
            if (it == chunks.end()) {
                pendingKeys.insert(key);
                newRequests.push_back({cx, cz, desiredLOD});
            } else {
                // LOD hysteresis: only rebuild if LOD differs AND distance has
                // moved ≥20% past the threshold to prevent ping-pong
                TerrainChunk* existing = it->second.get();
                if (existing->getState() == ChunkState::Ready &&
                    existing->getLOD() != desiredLOD) {
                    int currentLOD = existing->getLOD();
                    float threshold = config.lodDistances[std::min(currentLOD, desiredLOD)];
                    float hysteresisMargin = threshold * config.lodHysteresis;
                    bool pastHysteresis = (desiredLOD > currentLOD)
                        ? (dist > threshold + hysteresisMargin)
                        : (dist < threshold - hysteresisMargin);
                    if (pastHysteresis) {
                        pendingKeys.insert(key);
                        newRequests.push_back({cx, cz, desiredLOD});
                    }
                }
            }
        }
    }

    // Sort by distance so closest chunks build first
    if (!newRequests.empty()) {
        simd::float3 cam = cameraPos;
        float chunkSize = cs;
        std::sort(newRequests.begin(), newRequests.end(),
                  [cam, chunkSize](const BuildRequest& a, const BuildRequest& b) {
                      float ax = (a.chunkX + 0.5f) * chunkSize - cam.x;
                      float az = (a.chunkZ + 0.5f) * chunkSize - cam.z;
                      float bx = (b.chunkX + 0.5f) * chunkSize - cam.x;
                      float bz = (b.chunkZ + 0.5f) * chunkSize - cam.z;
                      return (ax*ax + az*az) < (bx*bx + bz*bz);
                  });

        std::lock_guard<std::mutex> lock(workerMutex);
        int spaceLeft = config.maxBuildQueueSize - static_cast<int>(buildQueue.size());
        int toAdd = std::min(static_cast<int>(newRequests.size()), spaceLeft);
        for (int i = 0; i < toAdd; ++i) {
            buildQueue.push_back(newRequests[i]);
        }
        if (toAdd > 0) workerCV.notify_all();
    }
}

void TerrainManager::unloadDistantChunks(simd::float3 cameraPos) {
    float unloadSq = config.unloadRadius * config.unloadRadius;

    std::vector<uint64_t> toRemove;
    for (auto& [key, chunk] : chunks) {
        float dx = cameraPos.x - chunk->center.x;
        float dz = cameraPos.z - chunk->center.z;
        if ((dx * dx + dz * dz) > unloadSq) {
            toRemove.push_back(key);
        }
    }

    for (uint64_t key : toRemove) {
        chunks.erase(key);
    }
}

// ── Per-frame update ────────────────────────────────────────────────────────

void TerrainManager::update(simd::float3 cameraPos, simd::float4x4 viewProjMatrix) {
    if (!ready.load()) return;

    lastCameraPos = cameraPos;

    processUploads();

    // Throttle full chunk scan to every N frames
    // Stream/unload based on camera XZ position (for RTS, this is where we're looking)
    ++frameCounter;
    if (frameCounter >= config.streamInterval) {
        frameCounter = 0;
        streamChunks(cameraPos);
        unloadDistantChunks(cameraPos);
    }

    // Frustum cull
    frustum.extractFromMatrix(viewProjMatrix);
    visibleChunks.clear();

    for (auto& [key, chunk] : chunks) {
        if (chunk->getState() != ChunkState::Ready) continue;
        if (!frustum.testAABB(chunk->aabbMin, chunk->aabbMax)) continue;

        float dx = cameraPos.x - chunk->center.x;
        float dz = cameraPos.z - chunk->center.z;
        float dist = std::sqrt(dx * dx + dz * dz);

        visibleChunks.push_back({ chunk->getChunkX(), chunk->getChunkZ(), dist });
    }

    std::sort(visibleChunks.begin(), visibleChunks.end(),
              [](const ChunkRenderInfo& a, const ChunkRenderInfo& b) {
                  return a.distance < b.distance;
              });
}

// ── Drawing ─────────────────────────────────────────────────────────────────

void TerrainManager::drawTerrain(MTL::RenderCommandEncoder* enc, MTL::Buffer* frameData) {
    enc->setVertexBuffer(frameData, 0, 1);
    enc->setFragmentBuffer(frameData, 0, 0);

    for (const auto& info : visibleChunks) {
        auto it = chunks.find(chunkKey(info.chunkX, info.chunkZ));
        if (it == chunks.end()) continue;
        TerrainChunk* chunk = it->second.get();
        if (chunk->getState() != ChunkState::Ready) continue;

        enc->setVertexBuffer(chunk->positionBuffer,  0, 0);
        enc->setVertexBuffer(chunk->normalBuffer,    0, 2);
        enc->setVertexBuffer(chunk->tangentBuffer,   0, 3);
        enc->setVertexBuffer(chunk->bitangentBuffer, 0, 4);

        enc->drawIndexedPrimitives(
            MTL::PrimitiveTypeTriangle,
            chunk->indexCount,
            MTL::IndexTypeUInt16,
            chunk->indexBuffer, 0);
    }
}

void TerrainManager::drawShadow(MTL::RenderCommandEncoder* enc, MTL::Buffer* shadowUniforms) {
    enc->setVertexBytes(shadowUniforms->contents(), shadowUniforms->length(), 1);

    for (auto& [key, chunk] : chunks) {
        if (chunk->getState() != ChunkState::Ready) continue;

        enc->setVertexBuffer(chunk->positionBuffer, 0, 0);
        enc->drawIndexedPrimitives(
            MTL::PrimitiveTypeTriangle,
            chunk->indexCount,
            MTL::IndexTypeUInt16,
            chunk->indexBuffer, 0);
    }
}

float TerrainManager::getHeightAt(float worldX, float worldZ) const {
    return heightField.getHeight(worldX, worldZ);
}
