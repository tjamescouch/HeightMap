#include "fog-of-war.h"
#include <algorithm>

FogOfWar::FogOfWar(float worldSize, int gridResolution)
    : worldSize(worldSize)
    , gridRes(gridResolution)
    , cellSize(worldSize / gridResolution)
{
    grid.resize(gridRes * gridRes, 0);
}

FogOfWar::~FogOfWar() {
    if (fogTexture) {
        fogTexture->release();
        fogTexture = nullptr;
    }
}

int FogOfWar::worldToGrid(float worldCoord) const {
    // Grid is centered at origin: [-worldSize/2 .. +worldSize/2]
    float offset = worldSize * 0.5f;
    int cell = static_cast<int>((worldCoord + offset) / cellSize);
    return std::clamp(cell, 0, gridRes - 1);
}

void FogOfWar::beginFrame() {
    // Decay: currently visible (255) → explored (128)
    // Explored stays at 128, unexplored stays at 0
    for (int i = 0; i < gridRes * gridRes; ++i) {
        if (grid[i] == 255) {
            grid[i] = 128;
        }
    }
    dirty = true;
}

void FogOfWar::revealAroundUnit(simd::float2 pos, float radius) {
    int cx = worldToGrid(pos.x);
    int cz = worldToGrid(pos.y);  // float2.y = world Z
    int cellRadius = static_cast<int>(std::ceil(radius / cellSize));

    float radiusSq = radius * radius;

    int minX = std::max(0, cx - cellRadius);
    int maxX = std::min(gridRes - 1, cx + cellRadius);
    int minZ = std::max(0, cz - cellRadius);
    int maxZ = std::min(gridRes - 1, cz + cellRadius);

    float offset = worldSize * 0.5f;

    for (int z = minZ; z <= maxZ; ++z) {
        for (int x = minX; x <= maxX; ++x) {
            // Cell center in world coords
            float wx = (x + 0.5f) * cellSize - offset;
            float wz = (z + 0.5f) * cellSize - offset;

            float dx = wx - pos.x;
            float dz = wz - pos.y;

            if (dx * dx + dz * dz <= radiusSq) {
                grid[z * gridRes + x] = 255;
            }
        }
    }
}

void FogOfWar::uploadToGPU(MTL::Device* device) {
    if (!dirty) return;

    if (!fogTexture) {
        MTL::TextureDescriptor* desc = MTL::TextureDescriptor::alloc()->init();
        desc->setTextureType(MTL::TextureType2D);
        desc->setPixelFormat(MTL::PixelFormatR8Unorm);
        desc->setWidth(gridRes);
        desc->setHeight(gridRes);
        desc->setMipmapLevelCount(1);
        desc->setUsage(MTL::TextureUsageShaderRead);
        desc->setStorageMode(MTL::StorageModeManaged);

        fogTexture = device->newTexture(desc);
        desc->release();
    }

    MTL::Region region = MTL::Region::Make2D(0, 0, gridRes, gridRes);
    fogTexture->replaceRegion(region, 0, grid.data(), gridRes);

    dirty = false;
}

uint8_t FogOfWar::getState(float worldX, float worldZ) const {
    int x = worldToGrid(worldX);
    int z = worldToGrid(worldZ);
    return grid[z * gridRes + x];
}
