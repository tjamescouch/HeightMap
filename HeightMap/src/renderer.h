//
//  renderer.h
//  LearnMetalCPP
//
//  Created by James Couch on 2024-12-07.
//
#ifndef RENDERER_H
#define RENDERER_H

#include "common.h"
#include "key-press.h"
#include "rts-camera.h"
#include "terrain/terrain-manager.h"
#include "game/fog-of-war.h"
#include <map>
#include <memory>
#include <vector>

// Forward declarations for Metal classes
namespace MTL {
class Device;
class CommandQueue;
class Library;
class RenderPipelineState;
class Buffer;
class Texture;
class DepthStencilState;
class SamplerState;
}

namespace MTK {
class View;
}

struct FrameData
{
    simd::float4x4 viewMatrix;
    simd::float4x4 projectionMatrix;
    simd::float3   cameraPosition;
    float          pad0;
    simd::float4x4 lightViewProjMatrix;
    simd::float3   lightDir;
    float          pad1;
    simd::float2   fogOrigin;       // world-space origin of fog grid
    float          fogWorldSize;    // total world size of fog grid
    float          fogPad;
};

struct ShadowUniforms
{
    simd::float4x4 lightViewProjMatrix;
};

struct SkyUniforms {
    simd::float4x4 viewMatrix;
    simd::float4x4 projectionMatrix;
};


class Renderer
{
public:
    Renderer(MTL::Device* pDevice);
    ~Renderer();

    void draw(MTK::View* pView);
    void keyPress(KeyPress* kp);

    static constexpr int kMaxFramesInFlight = 3;

private:
    // Build methods
    void buildTerrainPipeline();
    void buildFrameData();
    void buildDepthState();
    void buildShadowMapResources();
    void buildShadowPipeline();
    void buildSky();
    void buildSkyPipelineState();
    void buildShadowSampler();
    std::string getFilePath(std::string resourceName);

    // Draw methods
    simd::float4x4 drawShadowPass();
    void drawMainPass(MTK::View* pView, simd::float4x4 lightViewProj);
    void drawSkybox(MTL::RenderCommandEncoder* pEnc);
    void drawTerrain(MTL::RenderCommandEncoder* pEnc);

    // Data
    RTSCamera           camera;
    std::unique_ptr<TerrainManager> terrainManager;
    std::unique_ptr<FogOfWar>       fogOfWar;
    std::vector<GameUnit>           gameUnits;

    MTL::Device*        _pDevice;
    MTL::CommandQueue*  _pCommandQueue;

    // Pipeline states
    MTL::Library*             _pShaderLibrary      = nullptr;
    MTL::RenderPipelineState* _pPSO               = nullptr;
    MTL::RenderPipelineState* _pSkyPipelineState  = nullptr;
    MTL::RenderPipelineState* _pShadowDepthPipelineState = nullptr;

    // Per-frame data
    MTL::Buffer* _pFrameData[kMaxFramesInFlight];

    // Skybox
    MTL::Buffer*  _pSkyboxVertexBuffer = nullptr;
    MTL::Texture* _pSkyCubeTexture     = nullptr;

    // Shadow map
    MTL::Texture*      _pShadowDepthTex    = nullptr;
    MTL::SamplerState* _pShadowSampler     = nullptr;

    // Depth states
    MTL::DepthStencilState* _pDepthStencilState        = nullptr;
    MTL::DepthStencilState* _pSkyDepthState            = nullptr;
    MTL::DepthStencilState* _pShadowDepthStencilState  = nullptr;

    // Frame / Sync
    bool                    areBuffersBuilt     = false;
    int                     _frame              = 0;
    dispatch_semaphore_t    _semaphore;
    float                   cachedAspect        = 1.0f;

    // Input
    std::map<long, bool>    keyState;
};

#endif // RENDERER_H
