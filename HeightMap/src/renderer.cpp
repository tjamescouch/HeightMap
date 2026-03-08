//
//  renderer.cpp
//  LearnMetalCPP
//
//  Created by James Couch on 2024-12-07.
//

#include <simd/simd.h>
#include <cmath>
#include <filesystem>
#include <iostream>

#include "renderer.h"
#include "shaders.h"
#include "math-lib.h"
#include <mach-o/dyld.h>
#include <thread>

// stb_image for loading PNG/JPG
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#pragma mark - Renderer
#pragma region Renderer {

const static inline simd::float3 s_skyboxVertices[36] = {
    // +X face
    {+1, -1, -1}, {+1, -1, +1}, {+1, +1, -1},
    {+1, +1, -1}, {+1, -1, +1}, {+1, +1, +1},
    // -X face
    {-1, -1, +1}, {-1, -1, -1}, {-1, +1, +1},
    {-1, +1, +1}, {-1, -1, -1}, {-1, +1, -1},
    // +Y face
    {-1, +1, -1}, {+1, +1, -1}, {-1, +1, +1},
    {-1, +1, +1}, {+1, +1, -1}, {+1, +1, +1},
    // -Y face
    {+1, -1, -1}, {-1, -1, -1}, {+1, -1, +1},
    {+1, -1, +1}, {-1, -1, -1}, {-1, -1, +1},
    // +Z face
    {+1, -1, +1}, {-1, -1, +1}, {+1, +1, +1},
    {+1, +1, +1}, {-1, -1, +1}, {-1, +1, +1},
    // -Z face
    {-1, -1, -1}, {+1, -1, -1}, {-1, +1, -1},
    {-1, +1, -1}, {+1, -1, -1}, {+1, +1, -1}
};

const simd::float3 cameraPos = {0, 200, 0};
const simd::float3 centerOfScene = {0.f, 0.f, 0.f};
const simd::float3 worldUp  = simd::normalize(simd::float3{0.f, 1.f, 0.f});
const simd::float3 lightPos = simd::float3{2000, 2000.0f, 0.0f};
const simd::float3 lightDir = simd::normalize(centerOfScene - lightPos);


Renderer::Renderer(MTL::Device* pDevice)
: _pDevice(pDevice->retain())
, areBuffersBuilt(false)
, _frame(0)
, camera(cameraPos)
{
    this->keyState = {};

    _pCommandQueue = _pDevice->newCommandQueue();
    buildTerrainPipeline();
    buildFrameData();
    buildDepthState();
    buildShadowMapResources();
    buildShadowPipeline();
    buildShadowSampler();

    // Build terrain config and manager on main thread, then generate on background
    TerrainConfig config;  // defaults: 128-unit chunks, infinite world

    terrainManager = std::make_unique<TerrainManager>(_pDevice, config);

    std::thread([this]() {
        this->terrainManager->initialize();

        dispatch_async(dispatch_get_main_queue(), ^{
            this->buildSky();
            this->buildSkyPipelineState();
            this->areBuffersBuilt = true;
            printf("Ready to render.\n");
        });
    }).detach();

    _semaphore = dispatch_semaphore_create(Renderer::kMaxFramesInFlight);
}

Renderer::~Renderer()
{
    _pShaderLibrary->release();

    for (int i = 0; i < Renderer::kMaxFramesInFlight; ++i)
    {
        _pFrameData[i]->release();
    }

    if (_pPSO) _pPSO->release();
    if (_pSkyPipelineState) _pSkyPipelineState->release();
    if (_pSkyDepthState) _pSkyDepthState->release();
    if (_pShadowDepthTex) _pShadowDepthTex->release();
    if (_pShadowDepthPipelineState) _pShadowDepthPipelineState->release();
    if (_pShadowDepthStencilState) _pShadowDepthStencilState->release();
    if (_pShadowSampler) _pShadowSampler->release();

    _pCommandQueue->release();
    _pDevice->release();
    _pDepthStencilState->release();
}


void Renderer::buildTerrainPipeline()
{
    using NS::StringEncoding::UTF8StringEncoding;
    const char* shaderSrc = shaders::shaderSrc;

    NS::Error* pError = nullptr;
    MTL::Library* pLibrary = _pDevice->newLibrary(
                                                  NS::String::string(shaderSrc, UTF8StringEncoding),
                                                  nullptr,
                                                  &pError
                                                  );
    if (!pLibrary)
    {
        __builtin_printf("Terrain library error: %s\n", pError->localizedDescription()->utf8String());
        assert(false);
    }

    MTL::Function* pVertexFn = pLibrary->newFunction(NS::String::string("vertexMain", UTF8StringEncoding));
    MTL::Function* pFragFn   = pLibrary->newFunction(NS::String::string("fragmentMain", UTF8StringEncoding));

    MTL::RenderPipelineDescriptor* pDesc = MTL::RenderPipelineDescriptor::alloc()->init();
    pDesc->setVertexFunction(pVertexFn);
    pDesc->setFragmentFunction(pFragFn);

    pDesc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatBGRA8Unorm_sRGB);
    pDesc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);

    NS::Error* pErr2 = nullptr;
    _pPSO = _pDevice->newRenderPipelineState(pDesc, &pErr2);
    if (!_pPSO)
    {
        __builtin_printf("Terrain pipeline error: %s\n", pErr2->localizedDescription()->utf8String());
        assert(false);
    }

    pDesc->release();
    pVertexFn->release();
    pFragFn->release();
    _pShaderLibrary = pLibrary;
}

void Renderer::buildFrameData()
{
    for (int i = 0; i < Renderer::kMaxFramesInFlight; ++i)
    {
        _pFrameData[i] = _pDevice->newBuffer(sizeof(FrameData), MTL::ResourceStorageModeManaged);
    }
}

void Renderer::buildDepthState()
{
    MTL::DepthStencilDescriptor* depthDesc = MTL::DepthStencilDescriptor::alloc()->init();
    depthDesc->setDepthCompareFunction(MTL::CompareFunctionLess);
    depthDesc->setDepthWriteEnabled(true);
    _pDepthStencilState = _pDevice->newDepthStencilState(depthDesc);
    depthDesc->release();
}

void Renderer::buildShadowMapResources()
{
    MTL::TextureDescriptor* desc = MTL::TextureDescriptor::alloc()->init();
    desc->setTextureType(MTL::TextureType2D);
    desc->setPixelFormat(MTL::PixelFormatDepth32Float);
    desc->setWidth(2*4096);
    desc->setHeight(2*4096);
    desc->setMipmapLevelCount(1);
    desc->setUsage(MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead);
    desc->setStorageMode(MTL::StorageModePrivate);

    _pShadowDepthTex = _pDevice->newTexture(desc);
    desc->release();
}

void Renderer::buildShadowPipeline()
{
    using NS::StringEncoding::UTF8StringEncoding;
    const char* shadowSrc = shaders::shadowSrc;

    NS::Error* pError = nullptr;
    MTL::Library* pShadowLib = _pDevice->newLibrary(NS::String::string(shadowSrc, UTF8StringEncoding), nullptr, &pError);
    if (!pShadowLib)
    {
        __builtin_printf("Shadow library error: %s\n", pError->localizedDescription()->utf8String());
        assert(false);
    }

    MTL::Function* shadowVertFn = pShadowLib->newFunction(NS::String::string("shadowVertex", UTF8StringEncoding));

    MTL::RenderPipelineDescriptor* pShadowDesc = MTL::RenderPipelineDescriptor::alloc()->init();
    pShadowDesc->setVertexFunction(shadowVertFn);
    pShadowDesc->setFragmentFunction(nullptr);
    pShadowDesc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
    pShadowDesc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatInvalid);

    NS::Error* pErr2 = nullptr;
    _pShadowDepthPipelineState = _pDevice->newRenderPipelineState(pShadowDesc, &pErr2);
    if (!_pShadowDepthPipelineState)
    {
        __builtin_printf("Shadow Depth pipeline error: %s\n", pErr2->localizedDescription()->utf8String());
        assert(false);
    }

    MTL::DepthStencilDescriptor* shadowDepthDesc = MTL::DepthStencilDescriptor::alloc()->init();
    shadowDepthDesc->setDepthCompareFunction(MTL::CompareFunctionLessEqual);
    shadowDepthDesc->setDepthWriteEnabled(true);
    _pShadowDepthStencilState = _pDevice->newDepthStencilState(shadowDepthDesc);
    shadowDepthDesc->release();

    pShadowDesc->release();
    shadowVertFn->release();
    pShadowLib->release();
}

void Renderer::buildShadowSampler()
{
    MTL::SamplerDescriptor* desc = MTL::SamplerDescriptor::alloc()->init();
    desc->setSAddressMode(MTL::SamplerAddressModeClampToEdge);
    desc->setTAddressMode(MTL::SamplerAddressModeClampToEdge);
    desc->setMinFilter(MTL::SamplerMinMagFilterLinear);
    desc->setMagFilter(MTL::SamplerMinMagFilterLinear);

    _pShadowSampler = _pDevice->newSamplerState(desc);
    desc->release();
}

void Renderer::buildSkyPipelineState()
{
    using NS::StringEncoding::UTF8StringEncoding;
    const char* skyShaderSrc = shaders::skyShaderSrc;

    NS::Error* pError = nullptr;
    MTL::Library* pSkyLibrary = _pDevice->newLibrary(NS::String::string(skyShaderSrc, UTF8StringEncoding), nullptr, &pError);
    if (!pSkyLibrary)
    {
        __builtin_printf("Sky shader error: %s\n", pError->localizedDescription()->utf8String());
        assert(false);
    }

    MTL::Function* skyVertFn = pSkyLibrary->newFunction(NS::String::string("skyVertex", UTF8StringEncoding));
    MTL::Function* skyFragFn = pSkyLibrary->newFunction(NS::String::string("skyFragment", UTF8StringEncoding));

    MTL::RenderPipelineDescriptor* pSkyDesc = MTL::RenderPipelineDescriptor::alloc()->init();
    pSkyDesc->setVertexFunction(skyVertFn);
    pSkyDesc->setFragmentFunction(skyFragFn);

    pSkyDesc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatBGRA8Unorm_sRGB);
    pSkyDesc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);

    NS::Error* pSkyErr = nullptr;
    _pSkyPipelineState = _pDevice->newRenderPipelineState(pSkyDesc, &pSkyErr);
    if (!_pSkyPipelineState)
    {
        __builtin_printf("Sky pipeline error: %s\n", pSkyErr->localizedDescription()->utf8String());
        assert(false);
    }

    MTL::DepthStencilDescriptor* skyDepthDesc = MTL::DepthStencilDescriptor::alloc()->init();
    skyDepthDesc->setDepthCompareFunction(MTL::CompareFunctionAlways);
    skyDepthDesc->setDepthWriteEnabled(false);
    _pSkyDepthState = _pDevice->newDepthStencilState(skyDepthDesc);
    skyDepthDesc->release();

    pSkyDesc->release();
    skyVertFn->release();
    skyFragFn->release();
    pSkyLibrary->release();
}

std::string Renderer::getFilePath(std::string resourceName) {
    namespace fs = std::filesystem;

    char path[PATH_MAX];
    uint32_t size = sizeof(path);
    if (_NSGetExecutablePath(path, &size) != 0) {
        throw std::runtime_error("File path buffer too small.");
    }

    fs::path executablePath = fs::canonical(path);
    fs::path resourcePath = executablePath.parent_path().parent_path() / "Resources" / resourceName;

    if (!fs::exists(resourcePath)) {
        throw std::runtime_error("Could not find file at " + resourcePath.string());
    }
    std::cout << "Loaded file " << resourceName << std::endl;

    return resourcePath.string();
}

void Renderer::buildSky()
{
    static const char* faceFilenames[6] = {
        "px2.jpeg",
        "nx2.jpeg",
        "py2.jpeg",
        "ny2.jpeg",
        "pz2.jpeg",
        "nz2.jpeg"
    };

    int firstW, firstH, comp;
    unsigned char* tmp = stbi_load(getFilePath(faceFilenames[0]).c_str(), &firstW, &firstH, &comp, 4);
    if (!tmp)
    {
        throw std::runtime_error(std::string("Failed to load image: ") + faceFilenames[0]);
    }
    stbi_image_free(tmp);

    MTL::TextureDescriptor* cubeDesc = MTL::TextureDescriptor::alloc()->init();
    cubeDesc->setTextureType(MTL::TextureTypeCube);
    cubeDesc->setPixelFormat(MTL::PixelFormatRGBA8Unorm);
    cubeDesc->setWidth(firstW);
    cubeDesc->setHeight(firstH);

    uint32_t mipLevels = 1 + (uint32_t)std::floor(std::log2(std::max(firstW, firstH)));
    cubeDesc->setMipmapLevelCount(mipLevels);
    cubeDesc->setUsage(MTL::TextureUsageShaderRead | MTL::TextureUsageRenderTarget);

    _pSkyCubeTexture = _pDevice->newTexture(cubeDesc);
    cubeDesc->release();

    for (int face = 0; face < 6; face++)
    {
        int w, h, channels;
        unsigned char* facePixels = stbi_load(getFilePath(faceFilenames[face]).c_str(), &w, &h, &channels, 4);
        if (!facePixels)
        {
            throw std::runtime_error(std::string("Failed to load image: ") + faceFilenames[face]);
        }
        if (w != firstW || h != firstH)
        {
            stbi_image_free(facePixels);
            throw std::runtime_error("Skybox images have mismatched dimensions!");
        }

        MTL::Region region = MTL::Region::Make2D(0, 0, w, h);
        _pSkyCubeTexture->replaceRegion(region, 0, face, facePixels, w * 4, 0);
        stbi_image_free(facePixels);
    }

    size_t skyboxSize = sizeof(s_skyboxVertices);
    _pSkyboxVertexBuffer = _pDevice->newBuffer(skyboxSize, MTL::ResourceStorageModeManaged);
    std::memcpy(_pSkyboxVertexBuffer->contents(), s_skyboxVertices, skyboxSize);
    _pSkyboxVertexBuffer->didModifyRange(NS::Range::Make(0, skyboxSize));

    std::cout << "Skybox build finished.\n";
}

// ------------------------------------------------------
// DRAW
// ------------------------------------------------------
void Renderer::draw(MTK::View* pView)
{
    if (!areBuffersBuilt) return;

    NS::AutoreleasePool* pPool = NS::AutoreleasePool::alloc()->init();
    _frame = (_frame + 1) % Renderer::kMaxFramesInFlight;

    // (1) Shadow pass
    simd::float4x4 lightViewProj = drawShadowPass();

    // (2) Main pass
    drawMainPass(pView, lightViewProj);

    pPool->release();
}


simd::float4x4 Renderer::drawShadowPass()
{
    // Camera-centered shadow map — follows the player
    simd::float3 camPos = camera.getPosition();
    simd::float3 shadowCenter = {camPos.x, 0, camPos.z};
    simd::float3 shadowLightPos = shadowCenter - lightDir * 3000.0f;
    simd::float4x4 lightView = mathlib::lookAtMatrix(shadowLightPos, shadowCenter, worldUp);

    float shadowSize = 1500.0f;
    simd::float4x4 lightProj = mathlib::makeOrthographicMatrix(
        -shadowSize, shadowSize, -shadowSize, shadowSize, 1.0f, 10000.0f);
    simd::float4x4 lightViewProj = simd_mul(lightProj, lightView);

    // Render pass
    MTL::RenderPassDescriptor* rpd = MTL::RenderPassDescriptor::alloc()->init();
    rpd->depthAttachment()->setTexture(_pShadowDepthTex);
    rpd->depthAttachment()->setLoadAction(MTL::LoadActionClear);
    rpd->depthAttachment()->setStoreAction(MTL::StoreActionStore);
    rpd->depthAttachment()->setClearDepth(1.0);

    MTL::CommandBuffer* cmdBuf = _pCommandQueue->commandBuffer();
    MTL::RenderCommandEncoder* enc = cmdBuf->renderCommandEncoder(rpd);

    enc->setRenderPipelineState(_pShadowDepthPipelineState);
    enc->setDepthStencilState(_pShadowDepthStencilState);
    enc->setDepthBias(2.0f, 4.0f, 0.01f);
    enc->setCullMode(MTL::CullModeNone);

    // Provide light matrix
    ShadowUniforms su;
    su.lightViewProjMatrix = lightViewProj;

    MTL::Buffer* suBuf = _pDevice->newBuffer(&su, sizeof(su), MTL::ResourceStorageModeManaged);
    terrainManager->drawShadow(enc, suBuf);
    suBuf->release();

    enc->endEncoding();
    cmdBuf->commit();
    cmdBuf->waitUntilCompleted();

    rpd->release();
    return lightViewProj;
}



void Renderer::drawMainPass(MTK::View* pView, simd::float4x4 lightViewProj)
{
    MTL::RenderPassDescriptor* rpd = pView->currentRenderPassDescriptor();
    if (!rpd) return;

    auto depthAttch = rpd->depthAttachment();
    depthAttch->setTexture(pView->depthStencilTexture());
    depthAttch->setLoadAction(MTL::LoadActionClear);
    depthAttch->setStoreAction(MTL::StoreActionStore);
    depthAttch->setClearDepth(1.0f);

    float dt = 1.0f / 60.0f;
    float moveSpeed = 50.0f;
    float rotationSpeed  = 10.5f;
    float moveAmount = moveSpeed * dt;

    if (this->keyState[26]) { camera.moveForward(-moveAmount); }  // W
    if (this->keyState[22]) { camera.moveBackward(-moveAmount); } // S
    if (this->keyState[4])  { camera.moveRight(moveAmount);   }   // A
    if (this->keyState[7])  { camera.moveLeft(moveAmount);    }   // D
    if (this->keyState[8])  { camera.moveUp(moveAmount);      }   // E
    if (this->keyState[20]) { camera.moveDown(moveAmount);    }   // Q

    float pitchAmount = rotationSpeed * dt;
    float yawAmount   = rotationSpeed * dt;
    float rollAmount  = rotationSpeed * dt;

    if (this->keyState[29]) { camera.yaw(yawAmount); }     // Z
    if (this->keyState[6])  { camera.yaw(-yawAmount); }    // C
    if (this->keyState[82]) { camera.pitch(pitchAmount); } // Up
    if (this->keyState[81]) { camera.pitch(-pitchAmount); }// Down
    if (this->keyState[80]) { camera.roll(rollAmount); }   // Left
    if (this->keyState[79]) { camera.roll(-rollAmount); }  // Right

    // Build projection matrix on CPU
    float fov = mathlib::radians(65.0f);
    float aspect = 1.0f;  // TODO: get from view dimensions
    float near = 0.1f;
    float far = 10000.0f;
    simd::float4x4 projMatrix = mathlib::makeProjectionMatrix(fov, aspect, near, far);
    simd::float4x4 viewMatrix = camera.getViewMatrix();
    simd::float4x4 viewProjMatrix = simd_mul(projMatrix, viewMatrix);

    // Update terrain visibility
    terrainManager->update(camera.getPosition(), viewProjMatrix);

    // Update per-frame data
    MTL::Buffer* pFrameDataBuffer = _pFrameData[_frame];
    auto* fd = reinterpret_cast<FrameData*>(pFrameDataBuffer->contents());

    fd->viewMatrix         = viewMatrix;
    fd->projectionMatrix   = projMatrix;
    fd->cameraPosition     = camera.getPosition();
    fd->pad0               = 0.0f;
    fd->lightViewProjMatrix = lightViewProj;
    fd->lightDir           = lightDir;
    fd->pad1               = 0.0f;
    pFrameDataBuffer->didModifyRange(NS::Range::Make(0, sizeof(FrameData)));

    MTL::CommandBuffer* cmdBuf = _pCommandQueue->commandBuffer();
    dispatch_semaphore_wait(_semaphore, DISPATCH_TIME_FOREVER);

    Renderer* self = this;
    cmdBuf->addCompletedHandler(^void(MTL::CommandBuffer* cb){
        dispatch_semaphore_signal(self->_semaphore);
    });

    MTL::RenderCommandEncoder* enc = cmdBuf->renderCommandEncoder(rpd);

    // (A) Draw sky
    drawSkybox(enc);

    // (B) Draw terrain
    drawTerrain(enc);

    enc->endEncoding();
    cmdBuf->presentDrawable(pView->currentDrawable());
    cmdBuf->commit();
}


void Renderer::drawSkybox(MTL::RenderCommandEncoder* enc)
{
    enc->setRenderPipelineState(_pSkyPipelineState);
    enc->setDepthStencilState(_pSkyDepthState);
    enc->setCullMode(MTL::CullModeFront);

    simd::float4x4 vmat = camera.getViewMatrix();

    float fov = mathlib::radians(65.0f);
    float aspect = 1.0f;
    simd::float4x4 projMatrix = mathlib::makeProjectionMatrix(fov, aspect, 0.1f, 100.0f);

    SkyUniforms skyU;
    skyU.viewMatrix = vmat;
    skyU.viewMatrix.columns[3] = simd_make_float4(0,0,0,1);
    skyU.projectionMatrix = projMatrix;

    enc->setVertexBytes(&skyU, sizeof(skyU), 1);
    enc->setVertexBuffer(_pSkyboxVertexBuffer, 0, 0);

    enc->setFragmentTexture(_pSkyCubeTexture, 0);
    enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), 36);
}


void Renderer::drawTerrain(MTL::RenderCommandEncoder* enc)
{
    enc->setRenderPipelineState(_pPSO);
    enc->setDepthStencilState(_pDepthStencilState);
    enc->setCullMode(MTL::CullModeBack);
    enc->setFrontFacingWinding(MTL::WindingCounterClockwise);

    // Shadow texture and sampler
    enc->setFragmentTexture(_pShadowDepthTex, 1);
    enc->setFragmentSamplerState(_pShadowSampler, 1);

    // Draw chunks
    terrainManager->drawTerrain(enc, _pFrameData[_frame]);
}


void Renderer::keyPress(KeyPress* kp)
{
    if (kp->pressed)
    {
        keyState[kp->code] = true;
    }
    else
    {
        keyState.erase(kp->code);
    }
}

#pragma endregion Renderer
