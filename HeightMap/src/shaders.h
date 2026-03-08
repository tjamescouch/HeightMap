//
//  shaders.h
//  LearnMetalCPP
//
//  Created by James Couch on 2025-02-17.
//

#ifndef SHADERS_H
#define SHADERS_H

#pragma region Declarations {

namespace shaders {

const inline char* shaderSrc = R"(#include <metal_stdlib>
using namespace metal;

constant float kPi = 3.14159265358979323846;

inline float radians(float degrees) {
    return degrees * (kPi / 180.0);
}

float3x3 rotationMatrix(float3 axis, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    float t = 1.0 - c;

    axis = normalize(axis);

    return float3x3(
        float3(t * axis.x * axis.x + c,      t * axis.x * axis.y - s * axis.z,  t * axis.x * axis.z + s * axis.y),
        float3(t * axis.x * axis.y + s * axis.z,  t * axis.y * axis.y + c,      t * axis.y * axis.z - s * axis.x),
        float3(t * axis.x * axis.z - s * axis.y,  t * axis.y * axis.z + s * axis.x,  t * axis.z * axis.z + c)
    );
}

struct v2f {
    float4 position [[position]];
    float2 uv;
    float  height;
    half3  color;
    float3 normal;
    float3 worldPos;
    float3 tangent;
    float3 bitangent;
};

struct FrameData {
    float4x4 viewMatrix;
    float4x4 projectionMatrix;
    float3   cameraPosition;
    float    pad0;
    float4x4 lightViewProjMatrix;
    float3   lightDir;
    float    pad1;
};

vertex v2f vertexMain(device const float3* positions   [[buffer(0)]],
                      constant FrameData*  frameData   [[buffer(1)]],
                      device const float3* normals     [[buffer(2)]],
                      device const float3* tangents    [[buffer(3)]],
                      device const float3* bitangents  [[buffer(4)]],
                      uint vertexId [[vertex_id]])
{
    v2f out;

    float3 pos    = positions[vertexId];
    float3 normal = normals[vertexId];
    float3 tang   = tangents[vertexId];
    float3 bitan  = bitangents[vertexId];

    float4 pos4 = float4(pos, 1.0);
    float4 viewPos = frameData->viewMatrix * pos4;
    out.position = frameData->projectionMatrix * viewPos;

    out.normal    = normal;
    out.tangent   = tang;
    out.bitangent = bitan;
    out.worldPos  = pos;
    out.color     = half3(1.0);
    out.height    = pos.y;
    out.uv        = pos.zx * 0.1;

    return out;
}

// ------------------------------------------------------------
// HELPER FUNCTIONS
// ------------------------------------------------------------
inline float sigmoid(float x) {
    return 1 / (1 + exp(-x));
}

inline float2 sigmoid(float2 x) {
    return 1 / (1 + exp(-x));
}

inline float3 sigmoid(float3 x) {
    return 1 / (1 + exp(-x));
}

inline float4 sigmoid(float4 x) {
    return 1 / (1 + exp(-x));
}

inline float random(float2 uv) {
    float noise = fract(sin(dot(uv, float2(12.9898, 78.233))) * 43758.5453);
    return noise;
}

inline float fade(float t) {
    return t*t*t*(t*(t*6.0 - 15.0) + 10.0);
}

inline float2 grad2D(int ix, int iy)
{
    float2 seed = float2(ix, iy);
    float angle = random(seed) * 6.283185307f;
    return float2(cos(angle), sin(angle));
}

inline float perlinNoise(float2 P)
{
    float2 i = floor(P);
    float2 f = P - i;

    float2 u = float2(fade(f.x), fade(f.y));

    int ix = int(i.x);
    int iy = int(i.y);

    float2 g00 = grad2D(ix,   iy);
    float2 g10 = grad2D(ix+1, iy);
    float2 g01 = grad2D(ix,   iy+1);
    float2 g11 = grad2D(ix+1, iy+1);

    float2 d00 = float2(f.x,     f.y);
    float2 d10 = float2(f.x-1.0, f.y);
    float2 d01 = float2(f.x,     f.y-1.0);
    float2 d11 = float2(f.x-1.0, f.y-1.0);

    float dot00 = dot(g00, d00);
    float dot10 = dot(g10, d10);
    float dot01 = dot(g01, d01);
    float dot11 = dot(g11, d11);

    float lerpX1 = mix(dot00, dot10, u.x);
    float lerpX2 = mix(dot01, dot11, u.x);

    float n = mix(lerpX1, lerpX2, u.y);
    return n;
}

inline float3 computeStrataColor(float height, float2 uvIn)
{
    const float randomnessIntensity = 0.01;
    float2 uv = float2(uvIn.x + randomnessIntensity * random(uvIn), uvIn.y + randomnessIntensity * random(uvIn));

    const float baseSandLevel  = -25.0;
    const float baseDirtLevel  = -5.0;
    const float baseGrassLevel =  45.0;
    const float baseSnowLevel  =  70.0;

    const float warpFreq = 5.0;
    const float warpAmpSand  = 0.07;
    const float warpAmpDirt  = 0.08;
    const float warpAmpGrass = 0.2;
    const float warpAmpSnow  = 0.1;

    float warpSand  = sin(uv.x * warpFreq) * cos(uv.y * warpFreq) * warpAmpSand;
    float warpDirt  = sin(uv.x * (warpFreq + 1.0)) * cos(uv.y * (warpFreq + 1.0)) * warpAmpDirt;
    float warpGrass = sin(uv.x * (warpFreq + 2.0)) * cos(uv.y * (warpFreq + 2.0)) * warpAmpGrass;
    float warpSnow  = sin(uv.x * (warpFreq + 3.0)) * cos(uv.y * (warpFreq + 3.0)) * warpAmpSnow;

    float dynamicSandLevel  = baseSandLevel  + warpSand;
    float dynamicDirtLevel  = baseDirtLevel  + warpDirt;
    float dynamicGrassLevel = baseGrassLevel + warpGrass;
    float dynamicSnowLevel  = baseSnowLevel  + warpSnow;

    float3 sandColor  = float3(0.76, 0.70, 0.50);
    float3 dirtColor  = float3(0.4,  0.3,  0.1);
    float3 grassColor = float3(0.2,  0.4,  0.1);
    float3 snowColor  = float3(0.8,  0.75, 0.75);

    float3 strataColor;
    if (height < dynamicSandLevel) {
        strataColor = sandColor;
    }
    else if (height < dynamicDirtLevel) {
        float t = (height - dynamicSandLevel) / (dynamicDirtLevel - dynamicSandLevel);
        t = smoothstep(0.45, 0.55, t);
        strataColor = mix(sandColor, dirtColor, t);
    }
    else if (height < dynamicGrassLevel) {
        float t = (height - dynamicDirtLevel) / (dynamicGrassLevel - dynamicDirtLevel);
        t = smoothstep(0.1, 0.9, t);
        strataColor = mix(dirtColor, grassColor, t);
    }
    else if (height < dynamicSnowLevel) {
        float t = (height - dynamicGrassLevel) / (dynamicSnowLevel - dynamicGrassLevel);
        t = smoothstep(0.45, 0.55, t);
        strataColor = mix(grassColor, snowColor, t);
    }
    else {
        strataColor = snowColor;
    }

    return strataColor;
}

inline float3 applyDetailNoise(float3 baseColor, float2 uv)
{
    const float BASE_FREQ1 = 100.0;
    const float BASE_FREQ2 = 55.0;
    const float BASE_FREQ3 = 80.0;
    const float BASE_FREQ4 = 40.0;
    const float BASE_SCALE = 0.1;

    float variation1 = sin(uv.x * BASE_FREQ1 + cos(uv.y * BASE_FREQ2));
    float variation2 = cos(uv.x * BASE_FREQ3 + sin(uv.y * BASE_FREQ4));
    float mixValue = (variation1 + variation2 + 2.0) / 4.0;

    float3 colorWithNoise = baseColor * (1.0 - BASE_SCALE)
                          + baseColor * (mixValue * BASE_SCALE);

    const float CONTRAST = 1.5;
    colorWithNoise = tanh(0.2*perlinNoise(30*uv) + (colorWithNoise - 0.5) * CONTRAST + 0.5);

    return colorWithNoise;
}

inline float3 applyGaussianPatches(float3 color, float2 uv)
{
    const float GAUSS_AMPLITUDE = 0.9;
    const float GAUSS_SIGMA     = 0.1;
    const float GAUSS_THRESHOLD = 0.05;

    const float2 PATCH_CENTER1 = float2(0.3, 0.7);
    const float2 PATCH_CENTER2 = float2(0.8, 0.2);

    float d1 = distance(uv, PATCH_CENTER1);
    float d2 = distance(uv, PATCH_CENTER2);

    float g1 = GAUSS_AMPLITUDE * exp(- (d1 * d1) / (2.0 * GAUSS_SIGMA * GAUSS_SIGMA));
    float g2 = GAUSS_AMPLITUDE * exp(- (d2 * d2) / (2.0 * GAUSS_SIGMA * GAUSS_SIGMA));

    if (g1 < GAUSS_THRESHOLD) { g1 = 0.0; }
    if (g2 < GAUSS_THRESHOLD) { g2 = 0.0; }

    float gaussianMix = clamp(g1 + g2, 0.0, 1.0);

    float3 patchColor = float3(0.4, 0.3, 0.1);
    float3 patchedColor = mix(color, patchColor, gaussianMix);

    return patchedColor;
}

inline float3 applyGrainNoise(float3 color, float2 uv)
{
    float noise = fract(sin(dot(uv, float2(12.9898, 78.233))) * 43758.5453);
    color += (noise - 0.5) * 0.05;
    return color;
}

inline float3 applyDistanceFog(float3 color, float3 worldPos, float3 cameraPos)
{
    float3 skyColor = float3(0.8, 0.8, 0.85);
    float  fogStart = 2000.0;
    float  fogEnd   = 6000.0;

    float dist = length(worldPos - cameraPos);
    float fogFactor = smoothstep(fogStart, fogEnd, dist);

    float3 foggedColor = mix(color, skyColor, fogFactor);
    return foggedColor;
}

inline float sampleBumpHeight(float2 uv)
{
    const float BASE_FREQ1 = 40.0;
    const float BASE_FREQ2 = 25.0;
    const float BASE_FREQ3 = 10.0;
    const float BASE_FREQ4 = 4.0;

    float variation1 = sin(uv.x * BASE_FREQ1) + cos(uv.y * BASE_FREQ2);
    float variation2 = cos(uv.x * BASE_FREQ3) + sin(uv.y * BASE_FREQ4);
    float f = tanh(perlinNoise(200*uv) + (variation1*variation2) / 2.0);

    return f;
}

// ------------------------------------------------------------
// FRAGMENT MAIN
// ------------------------------------------------------------
fragment half4 fragmentMain(
    v2f in [[stage_in]],
    constant FrameData* frameData [[buffer(0)]],
    texture2d<float> shadowTex    [[texture(1)]],
    sampler shadowSampler         [[sampler(1)]]
)
{
    //---------------------------------------------------------
    // (1) Triplanar setup
    //---------------------------------------------------------
    float3 N_geom = normalize(in.normal);

    float3 absN = abs(N_geom);
    float3 blend = absN / (absN.x + absN.y + absN.z + 0.001);

    float texScale = 0.1;
    float2 uvTop   = in.worldPos.xz * texScale;   // Y-facing surfaces
    float2 uvFront = in.worldPos.xy * texScale;    // Z-facing surfaces
    float2 uvSide  = in.worldPos.yz * texScale;    // X-facing surfaces

    //---------------------------------------------------------
    // (2) Triplanar bump mapping (world-space normals)
    //---------------------------------------------------------
    float eps = 0.01;
    float bumpStrength = 0.009;

    // Y-facing projection (XZ plane)
    float hY0 = sampleBumpHeight(uvTop);
    float hYx = sampleBumpHeight(uvTop + float2(eps, 0));
    float hYz = sampleBumpHeight(uvTop + float2(0, eps));
    float3 bY = float3(-(hYx - hY0), 0, -(hYz - hY0));

    // Z-facing projection (XY plane)
    float hZ0 = sampleBumpHeight(uvFront);
    float hZx = sampleBumpHeight(uvFront + float2(eps, 0));
    float hZy = sampleBumpHeight(uvFront + float2(0, eps));
    float3 bZ = float3(-(hZx - hZ0), -(hZy - hZ0), 0);

    // X-facing projection (YZ plane)
    float hX0 = sampleBumpHeight(uvSide);
    float hXy = sampleBumpHeight(uvSide + float2(eps, 0));
    float hXz = sampleBumpHeight(uvSide + float2(0, eps));
    float3 bX = float3(0, -(hXy - hX0), -(hXz - hX0));

    float3 worldBump = (bY * blend.y + bZ * blend.z + bX * blend.x) * bumpStrength / eps;
    float3 N_bumped = normalize(N_geom + worldBump);

    //---------------------------------------------------------
    // (3) Basic lighting
    //---------------------------------------------------------
    float3 cameraPos   = frameData->cameraPosition;
    float3 viewDir     = normalize(cameraPos - in.worldPos);
    float3 lightDir    = normalize(frameData->lightDir);
    float3 lightColor  = float3(0.95, 0.95, 0.9);
    float3 ambientColor= 0.4 * float3(0.5, 0.5, 0.6);

    float NdotL = max(dot(N_bumped, lightDir), 0.0);
    float3 diffuse = 0.8 * lightColor * NdotL;

    //---------------------------------------------------------
    // (4) Specular term (Blinn-Phong)
    //---------------------------------------------------------
    float3 H = normalize(lightDir + viewDir);
    float NdotH = max(dot(N_bumped, H), 0.0);
    const float shininess = 100.0;
    float3 specularColor = float3(1.0, 1.0, 1.0);
    float3 specular = specularColor * pow(NdotH, shininess);
    float specularIntensity = 0.5;
    specular *= specularIntensity * lightColor;

    // --------------------------------------------------------
    // Strata coloring with triplanar Perlin height warp
    // --------------------------------------------------------
    float perlinTop   = perlinNoise(uvTop * 4.0);
    float perlinFront = perlinNoise(uvFront * 4.0);
    float perlinSide  = perlinNoise(uvSide * 4.0);
    float perlinVal   = perlinTop * blend.y + perlinFront * blend.z + perlinSide * blend.x;
    float newHeight   = in.height + 1.0 * perlinVal;

    float2 blendedUV  = uvTop * blend.y + uvFront * blend.z + uvSide * blend.x;
    float3 strataColor = computeStrataColor(newHeight, blendedUV);

    // Triplanar detail noise (eliminates stretching on cliffs)
    float3 detailTop   = applyDetailNoise(strataColor, uvTop);
    float3 detailFront = applyDetailNoise(strataColor, uvFront);
    float3 detailSide  = applyDetailNoise(strataColor, uvSide);
    float3 detailColor = detailTop * blend.y + detailFront * blend.z + detailSide * blend.x;

    float3 patchColor  = applyGaussianPatches(detailColor, blendedUV);
    float3 noisyColor  = applyGrainNoise(patchColor, blendedUV);

    noisyColor         = applyDistanceFog(noisyColor, in.worldPos, cameraPos);

    float3 litColor    = noisyColor * (ambientColor + diffuse) + specular;

    //---------------------------------------------------------
    // (5) Shadow
    //---------------------------------------------------------
    float4 lightClip = frameData->lightViewProjMatrix * float4(in.worldPos, 1.0);
    float3 lightNDC  = lightClip.xyz / lightClip.w;
    float2 shadowUV  = 0.5 * (lightNDC.xy + float2(1.0, 1.0));
    float  fragDepth = 0.5 * (lightNDC.z + 1.0);

    float2 clampedUV = clamp(shadowUV, float2(0.0), float2(1.0));
    float  storedDepth = shadowTex.sample(shadowSampler, clampedUV).r;

    float slopeScale   = 0.01;
    float constantBias = 0.005;
    float slope        = 1.0 - dot(N_bumped, lightDir);
    float shadowBias   = max(0.005, constantBias + abs(slope) * slopeScale);

    bool inShadow = (fragDepth > (storedDepth + shadowBias));
    if (inShadow) {
        litColor = litColor * 0.1 + 0.2 * specular;
    }

    //---------------------------------------------------------
    // (6) Final output
    //---------------------------------------------------------
    return half4(half3(litColor), half(1.0));
}
)";



const inline char* skyShaderSrc = R"(
    #include <metal_stdlib>
    using namespace metal;

    constant float kPi = 3.14159265358979323846;
    inline float radians(float degrees) { return degrees * (kPi / 180.0); }

    struct SkyVertexIn {
        float3 position [[attribute(0)]];
    };
    struct SkyVertexOut {
        float4 position [[position]];
        float3 texCoord;
    };
    struct SkyUniforms {
        float4x4 viewMatrix;
        float4x4 projectionMatrix;
    };

    vertex SkyVertexOut skyVertex(
        uint vertexId [[vertex_id]],
        device const float3* vertexPositions [[buffer(0)]],
        constant SkyUniforms& uniforms [[buffer(1)]]
    ) {
        SkyVertexOut out;

        float3 pos = vertexPositions[vertexId];

        // Use only the rotational part of the view matrix
        float4x4 rotationOnlyView = uniforms.viewMatrix;
        rotationOnlyView.columns[3] = float4(0, 0, 0, 1);

        float4 worldPos = float4(pos, 1.0);
        float4 viewPos = rotationOnlyView * worldPos;

        out.position = uniforms.projectionMatrix * viewPos;
        out.texCoord = pos;
        return out;
    }

    fragment half4 skyFragment(
            SkyVertexOut in [[stage_in]],
            texturecube<float> skyTex [[texture(0)]]
    ) {
        float3 dir = normalize(in.texCoord);
        float4 color = skyTex.sample(sampler(address::clamp_to_edge), dir);
        return half4(color);
    }
)";


const inline char* shadowSrc = R"(
#include <metal_stdlib>
using namespace metal;

struct ShadowUniforms {
    float4x4 lightViewProjMatrix;
};

vertex float4 shadowVertex(
    uint vertexID [[vertex_id]],
    device const float3* positions [[buffer(0)]],
    constant ShadowUniforms& uniforms [[buffer(1)]]
)
{
    float3 pos = positions[vertexID];
    float4 worldPos = float4(pos, 1.0);
    float4 clipPos = uniforms.lightViewProjMatrix * worldPos;
    return clipPos;
}

fragment float shadowFragment() { return 1.0; }
)";

}

#pragma endregion Declarations }
#endif
