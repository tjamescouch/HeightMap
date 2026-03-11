#ifndef FOG_OF_WAR_H
#define FOG_OF_WAR_H

#include <simd/simd.h>
#include <vector>
#include <cstring>
#include <cmath>
#include <Metal/Metal.hpp>

struct GameUnit {
    simd::float2 position;
    float visionRadius;
};

class FogOfWar {
public:
    FogOfWar(float worldSize, int gridResolution);
    ~FogOfWar();

    // Per-frame operations
    void beginFrame();   // decay visible → explored
    void revealAroundUnit(simd::float2 pos, float radius);
    void uploadToGPU(MTL::Device* device);

    MTL::Texture* getTexture() const { return fogTexture; }
    float getWorldSize() const { return worldSize; }
    float getGridOffset() const { return -worldSize * 0.5f; }  // grid centered at origin

    uint8_t getState(float worldX, float worldZ) const;

private:
    float worldSize;
    int gridRes;
    float cellSize;
    std::vector<uint8_t> grid;
    MTL::Texture* fogTexture = nullptr;
    bool dirty = true;

    int worldToGrid(float worldCoord) const;
};

#endif
