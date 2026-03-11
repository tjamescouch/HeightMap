//
//  terrain-manager.cpp
//  HeightMap
//

#include "terrain-manager.h"
#include "../height-field.h"

#include <Metal/Metal.hpp>
#include <cstdio>
#include <cmath>

TerrainManager::TerrainManager(MTL::Device* device, MTL::Library* shaderLibrary,
                               float chunkSize, int samplesPerChunk)
    : _device(device)
    , _shaderLibrary(shaderLibrary)
    , _chunkSize(chunkSize)
    , _samplesPerChunk(samplesPerChunk)
{
    _chunkStride = _chunkSize / _samplesPerChunk;
    _chunkSpan   = (_samplesPerChunk - 1) * _chunkStride;

    _workerThread = std::thread(&TerrainManager::workerLoop, this);
}

TerrainManager::~TerrainManager()
{
    _shutdown = true;
    _queueCV.notify_all();
    if (_workerThread.joinable())
        _workerThread.join();

    for (auto& [key, chunk] : _chunks)
        releaseChunkGPU(chunk);
}

void TerrainManager::update(float cameraX, float cameraZ)
{
    // 1) Upload chunks that the worker has finished building
    {
        std::lock_guard<std::mutex> lock(_builtMutex);
        for (auto& built : _builtQueue)
        {
            // Create the LoadedChunk and upload to GPU
            LoadedChunk lc;
            uploadChunkToGPU(built.geometry, lc);
            _chunks[built.key] = lc;

            // Remove from pending set
            {
                std::lock_guard<std::mutex> qlock(_queueMutex);
                _pendingKeys.erase(built.key);
            }
        }
        _builtQueue.clear();
    }

    // 2) Determine which chunk grid coords should be loaded
    int centerCX = static_cast<int>(std::floor(cameraX / _chunkSpan));
    int centerCZ = static_cast<int>(std::floor(cameraZ / _chunkSpan));
    int radiusInChunks = static_cast<int>(std::ceil(_loadRadius / _chunkSpan)) + 1;

    // 3) Request loading of nearby chunks
    for (int dx = -radiusInChunks; dx <= radiusInChunks; dx++)
    {
        for (int dz = -radiusInChunks; dz <= radiusInChunks; dz++)
        {
            ChunkKey key{centerCX + dx, centerCZ + dz};

            // World-space center of this chunk
            float chunkCenterX = key.cx * _chunkSpan + _chunkSpan * 0.5f;
            float chunkCenterZ = key.cz * _chunkSpan + _chunkSpan * 0.5f;
            float distSq = (chunkCenterX - cameraX) * (chunkCenterX - cameraX)
                         + (chunkCenterZ - cameraZ) * (chunkCenterZ - cameraZ);

            if (distSq > _loadRadius * _loadRadius)
                continue;

            // Already loaded?
            if (_chunks.count(key))
                continue;

            // Already queued for building?
            {
                std::lock_guard<std::mutex> lock(_queueMutex);
                if (_pendingKeys.count(key))
                    continue;

                float ox = key.cx * _chunkSpan;
                float oz = key.cz * _chunkSpan;
                _buildQueue.push({key, ox, oz});
                _pendingKeys.insert(key);
            }
            _queueCV.notify_one();
        }
    }

    // 4) Unload distant chunks
    std::vector<ChunkKey> toRemove;
    for (auto& [key, chunk] : _chunks)
    {
        float chunkCenterX = key.cx * _chunkSpan + _chunkSpan * 0.5f;
        float chunkCenterZ = key.cz * _chunkSpan + _chunkSpan * 0.5f;
        float distSq = (chunkCenterX - cameraX) * (chunkCenterX - cameraX)
                     + (chunkCenterZ - cameraZ) * (chunkCenterZ - cameraZ);

        if (distSq > _unloadRadius * _unloadRadius)
            toRemove.push_back(key);
    }

    for (const auto& key : toRemove)
    {
        auto it = _chunks.find(key);
        if (it != _chunks.end())
        {
            releaseChunkGPU(it->second);
            _chunks.erase(it);
        }
    }
}

void TerrainManager::drawTerrain(MTL::RenderCommandEncoder* enc, MTL::Buffer* frameData)
{
    for (auto& [key, chunk] : _chunks)
    {
        enc->setVertexBuffer(chunk.argBuffer, 0, 0);
        enc->setVertexBuffer(frameData, 0, 1);
        enc->setFragmentBuffer(frameData, 0, 0);

        enc->useResource(chunk.positionsBuffer,  MTL::ResourceUsageRead);
        enc->useResource(chunk.colorsBuffer,     MTL::ResourceUsageRead);
        enc->useResource(chunk.normalsBuffer,    MTL::ResourceUsageRead);
        enc->useResource(chunk.tangentsBuffer,   MTL::ResourceUsageRead);
        enc->useResource(chunk.bitangentsBuffer, MTL::ResourceUsageRead);

        enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                           NS::UInteger(0),
                           chunk.vertexCount);
    }
}

void TerrainManager::drawShadow(MTL::RenderCommandEncoder* enc)
{
    for (auto& [key, chunk] : _chunks)
    {
        enc->setVertexBuffer(chunk.positionsBuffer, 0, 0);
        enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                           NS::UInteger(0),
                           chunk.vertexCount);
    }
}

float TerrainManager::getHeightAt(float x, float z) const
{
    return HeightField::sampleHeight(x, z);
}

void TerrainManager::uploadChunkToGPU(const TerrainChunk& geometry, LoadedChunk& chunk)
{
    const auto& pos  = geometry.getPositions();
    const auto& col  = geometry.getColors();
    const auto& nrm  = geometry.getNormals();
    const auto& tan  = geometry.getTangents();
    const auto& bit  = geometry.getBitangents();

    size_t n = pos.size();
    size_t bytes = n * sizeof(simd::float3);
    chunk.vertexCount = n;

    chunk.positionsBuffer  = _device->newBuffer(bytes, MTL::ResourceStorageModeManaged);
    chunk.colorsBuffer     = _device->newBuffer(bytes, MTL::ResourceStorageModeManaged);
    chunk.normalsBuffer    = _device->newBuffer(bytes, MTL::ResourceStorageModeManaged);
    chunk.tangentsBuffer   = _device->newBuffer(bytes, MTL::ResourceStorageModeManaged);
    chunk.bitangentsBuffer = _device->newBuffer(bytes, MTL::ResourceStorageModeManaged);

    std::memcpy(chunk.positionsBuffer->contents(),  pos.data(), bytes);
    std::memcpy(chunk.colorsBuffer->contents(),     col.data(), bytes);
    std::memcpy(chunk.normalsBuffer->contents(),    nrm.data(), bytes);
    std::memcpy(chunk.tangentsBuffer->contents(),   tan.data(), bytes);
    std::memcpy(chunk.bitangentsBuffer->contents(), bit.data(), bytes);

    chunk.positionsBuffer->didModifyRange(NS::Range::Make(0, bytes));
    chunk.colorsBuffer->didModifyRange(NS::Range::Make(0, bytes));
    chunk.normalsBuffer->didModifyRange(NS::Range::Make(0, bytes));
    chunk.tangentsBuffer->didModifyRange(NS::Range::Make(0, bytes));
    chunk.bitangentsBuffer->didModifyRange(NS::Range::Make(0, bytes));

    // Argument buffer
    MTL::Function* pVertexFn = _shaderLibrary->newFunction(
        NS::String::string("vertexMain", NS::StringEncoding::UTF8StringEncoding));
    MTL::ArgumentEncoder* pArgEncoder = pVertexFn->newArgumentEncoder(0);

    chunk.argBuffer = _device->newBuffer(pArgEncoder->encodedLength(),
                                         MTL::ResourceStorageModeManaged);
    pArgEncoder->setArgumentBuffer(chunk.argBuffer, 0);
    pArgEncoder->setBuffer(chunk.positionsBuffer,  0, 0);
    pArgEncoder->setBuffer(chunk.colorsBuffer,     0, 1);
    pArgEncoder->setBuffer(chunk.normalsBuffer,    0, 2);
    pArgEncoder->setBuffer(chunk.tangentsBuffer,   0, 3);
    pArgEncoder->setBuffer(chunk.bitangentsBuffer, 0, 4);
    chunk.argBuffer->didModifyRange(NS::Range::Make(0, chunk.argBuffer->length()));

    pVertexFn->release();
    pArgEncoder->release();
}

void TerrainManager::releaseChunkGPU(LoadedChunk& chunk)
{
    if (chunk.positionsBuffer)  { chunk.positionsBuffer->release();  chunk.positionsBuffer = nullptr; }
    if (chunk.colorsBuffer)    { chunk.colorsBuffer->release();     chunk.colorsBuffer = nullptr; }
    if (chunk.normalsBuffer)   { chunk.normalsBuffer->release();    chunk.normalsBuffer = nullptr; }
    if (chunk.tangentsBuffer)  { chunk.tangentsBuffer->release();   chunk.tangentsBuffer = nullptr; }
    if (chunk.bitangentsBuffer){ chunk.bitangentsBuffer->release(); chunk.bitangentsBuffer = nullptr; }
    if (chunk.argBuffer)       { chunk.argBuffer->release();        chunk.argBuffer = nullptr; }
    chunk.vertexCount = 0;
}

void TerrainManager::workerLoop()
{
    while (!_shutdown)
    {
        BuildRequest req;
        {
            std::unique_lock<std::mutex> lock(_queueMutex);
            _queueCV.wait(lock, [this]() {
                return !_buildQueue.empty() || _shutdown;
            });

            if (_shutdown)
                break;

            req = _buildQueue.front();
            _buildQueue.pop();
        }

        // Build chunk geometry (CPU-intensive, no shared state access)
        TerrainChunk chunk(req.ox, req.oz, _chunkSize, _samplesPerChunk);
        chunk.build();

        // Push built geometry to main thread's upload queue
        {
            std::lock_guard<std::mutex> lock(_builtMutex);
            _builtQueue.emplace_back(req.key, std::move(chunk));
        }
    }
}
