"""Metal Shading Language (MSL) terrain, shadow-map, skybox, and 3D world-prop shaders."""
from __future__ import annotations

TERRAIN_SHADER_SRC = r"""
#include <metal_stdlib>
using namespace metal;

constant float kPi = 3.14159265358979323846f;
inline float toRadians(float degrees) { return degrees * (kPi / 180.0f); }

float4x4 makeProjectionMatrix(float fovRad, float aspect, float nearZ, float farZ) {
    float yScale = 1.0f / tan(fovRad * 0.5f);
    float xScale = yScale / max(aspect, 1e-4f);
    float zScale = farZ / (nearZ - farZ);
    float zTranslation = (farZ * nearZ) / (nearZ - farZ);
    return float4x4(
        float4(xScale, 0.0f, 0.0f, 0.0f),
        float4(0.0f, yScale, 0.0f, 0.0f),
        float4(0.0f, 0.0f, zScale, -1.0f),
        float4(0.0f, 0.0f, zTranslation, 0.0f)
    );
}

struct FrameData {
    float4x4 viewMatrix;
    float4   cameraPosAspect;     // xyz = cameraPosition, w = aspect
    float4x4 lightViewProjMatrix;
    float4   lightDirFov;         // xyz = lightDir, w = fovDegrees
};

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

vertex v2f vertexMain(
    device const packed_float3* positions  [[buffer(0)]],
    device const packed_float3* colors     [[buffer(1)]],
    device const packed_float3* normals    [[buffer(2)]],
    device const packed_float3* tangents   [[buffer(3)]],
    device const packed_float3* bitangents [[buffer(4)]],
    constant FrameData& frameData          [[buffer(5)]],
    uint vertexId [[vertex_id]]
) {
    v2f out;
    float3 pos       = float3(positions[vertexId]);
    float3 normal    = float3(normals[vertexId]);
    float3 tangent   = float3(tangents[vertexId]);
    float3 bitangent = float3(bitangents[vertexId]);

    float4 viewPos = frameData.viewMatrix * float4(pos, 1.0f);
    float aspect = frameData.cameraPosAspect.w > 0.01f ? frameData.cameraPosAspect.w : 1.0f;
    float fovRad = toRadians(frameData.lightDirFov.w > 1.0f ? frameData.lightDirFov.w : 65.0f);
    float4x4 projMatrix = makeProjectionMatrix(fovRad, aspect, 0.1f, 220.0f);

    out.position  = projMatrix * viewPos;
    out.normal    = normal;
    out.tangent   = tangent;
    out.bitangent = bitangent;
    out.worldPos  = pos;
    out.color     = half3(float3(colors[vertexId]));
    out.height    = pos.y;
    out.uv        = pos.zx * 0.1f;
    return out;
}

inline float random2D(float2 uv) {
    return fract(sin(dot(uv, float2(12.9898f, 78.233f))) * 43758.5453f);
}

inline float fade(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

inline float2 grad2D(int ix, int iy) {
    float angle = random2D(float2(ix, iy)) * 6.283185307f;
    return float2(cos(angle), sin(angle));
}

inline float perlinNoise(float2 P) {
    float2 i = floor(P);
    float2 f = P - i;
    float2 u = float2(fade(f.x), fade(f.y));
    int ix = int(i.x);
    int iy = int(i.y);
    float dot00 = dot(grad2D(ix, iy), float2(f.x, f.y));
    float dot10 = dot(grad2D(ix + 1, iy), float2(f.x - 1.0f, f.y));
    float dot01 = dot(grad2D(ix, iy + 1), float2(f.x, f.y - 1.0f));
    float dot11 = dot(grad2D(ix + 1, iy + 1), float2(f.x - 1.0f, f.y - 1.0f));
    return mix(mix(dot00, dot10, u.x), mix(dot01, dot11, u.x), u.y);
}

inline float3 computeStrataColor(float height, float2 uvIn) {
    float r = random2D(uvIn);
    float2 uv = uvIn + 0.01f * r;
    float dynamicSandLevel  = -0.1f + sin(uv.x * 5.0f) * cos(uv.y * 5.0f) * 0.07f;
    float dynamicDirtLevel  =  0.1f + sin(uv.x * 6.0f) * cos(uv.y * 6.0f) * 0.08f;
    float dynamicGrassLevel =  0.4f + sin(uv.x * 7.0f) * cos(uv.y * 7.0f) * 0.20f;
    float dynamicSnowLevel  =  1.9f + sin(uv.x * 8.0f) * cos(uv.y * 8.0f) * 0.10f;

    float3 sandColor  = float3(0.76f, 0.70f, 0.50f);
    float3 dirtColor  = float3(0.40f, 0.30f, 0.10f);
    float3 grassColor = float3(0.20f, 0.40f, 0.10f);
    float3 snowColor  = float3(0.80f, 0.75f, 0.75f);

    if (height < dynamicSandLevel) return sandColor;
    if (height < dynamicDirtLevel) {
        float t = smoothstep(0.45f, 0.55f, (height - dynamicSandLevel) / (dynamicDirtLevel - dynamicSandLevel));
        return mix(sandColor, dirtColor, t);
    }
    if (height < dynamicGrassLevel) {
        float t = smoothstep(0.10f, 0.90f, (height - dynamicDirtLevel) / (dynamicGrassLevel - dynamicDirtLevel));
        return mix(dirtColor, grassColor, t);
    }
    if (height < dynamicSnowLevel) {
        float t = smoothstep(0.45f, 0.55f, (height - dynamicGrassLevel) / (dynamicSnowLevel - dynamicGrassLevel));
        return mix(grassColor, snowColor, t);
    }
    return snowColor;
}

inline float3 applyDetailNoise(float3 baseColor, float2 uv) {
    float v1 = sin(uv.x * 100.0f + cos(uv.y * 55.0f));
    float v2 = cos(uv.x * 80.0f + sin(uv.y * 40.0f));
    float mixVal = (v1 + v2 + 2.0f) * 0.25f;
    float3 c = baseColor * 0.9f + baseColor * (mixVal * 0.1f);
    return tanh(0.2f * perlinNoise(30.0f * uv) + (c - 0.5f) * 1.5f + 0.5f);
}

inline float3 applyGaussianPatches(float3 color, float2 uv) {
    float d1 = distance(uv, float2(0.3f, 0.7f));
    float d2 = distance(uv, float2(0.8f, 0.2f));
    float g1 = 0.9f * exp(-(d1 * d1) / 0.02f);
    float g2 = 0.9f * exp(-(d2 * d2) / 0.02f);
    if (g1 < 0.05f) g1 = 0.0f;
    if (g2 < 0.05f) g2 = 0.0f;
    return mix(color, float3(0.4f, 0.3f, 0.1f), clamp(g1 + g2, 0.0f, 1.0f));
}

inline float3 applyGrainNoise(float3 color, float2 uv) {
    return color + (random2D(uv) - 0.5f) * 0.05f;
}

inline float3 applyDistanceFog(float3 color, float3 worldPos, float3 cameraPos) {
    float dist = length(worldPos - cameraPos);
    return mix(color, float3(0.80f, 0.80f, 0.85f), smoothstep(90.0f, 150.0f, dist));
}

inline float sampleBumpHeight(float2 uv) {
    float v1 = sin(uv.x * 40.0f) + cos(uv.y * 25.0f);
    float v2 = cos(uv.x * 10.0f) + sin(uv.y * 4.0f);
    return tanh(perlinNoise(200.0f * uv) + (v1 * v2) * 0.5f);
}

fragment half4 fragmentMain(
    v2f in [[stage_in]],
    constant FrameData& frameData [[buffer(0)]],
    texture2d<float> shadowTex    [[texture(1)]],
    sampler shadowSampler         [[sampler(1)]]
) {
    float3 N_geom = normalize(in.normal);
    float3 T_geom = normalize(in.tangent - dot(in.tangent, N_geom) * N_geom);
    float3 B_geom = normalize(cross(N_geom, T_geom));
    float3x3 TBN  = float3x3(T_geom, B_geom, N_geom);

    float2 uv = in.uv;
    float du = 0.01f;
    float h0 = sampleBumpHeight(uv);
    float dhdu = (sampleBumpHeight(uv + float2(du, 0.0f)) - h0) / du;
    float dhdv = (sampleBumpHeight(uv + float2(0.0f, du)) - h0) / du;
    float3 localNormal = normalize(float3(-dhdu * 0.009f, -dhdv * 0.009f, 1.0f));
    float3 N_bumped = normalize(TBN * localNormal);

    float3 cameraPos    = frameData.cameraPosAspect.xyz;
    float3 viewDir      = normalize(cameraPos - in.worldPos);
    float3 lightDir     = normalize(-frameData.lightDirFov.xyz);
    float3 lightColor   = float3(0.95f, 0.95f, 0.90f);
    float3 ambientColor = 0.4f * float3(0.5f, 0.5f, 0.6f);

    float NdotL = max(dot(N_bumped, lightDir), 0.0f);
    float3 diffuse = 0.8f * lightColor * NdotL;
    float3 H = normalize(lightDir + viewDir);
    float3 specular = 0.5f * lightColor * pow(max(dot(N_bumped, H), 0.0f), 100.0f);

    float newHeight   = in.height + perlinNoise(uv * 4.0f);
    float3 strataCol  = computeStrataColor(newHeight, uv);
    float3 detailCol  = applyDetailNoise(strataCol, uv);
    float3 patchCol   = applyGaussianPatches(detailCol, uv);
    float3 noisyCol   = applyDistanceFog(applyGrainNoise(patchCol, uv), in.worldPos, cameraPos);
    float3 litColor   = noisyCol * (ambientColor + diffuse) + specular;

    float4 lightClip = frameData.lightViewProjMatrix * float4(in.worldPos, 1.0f);
    float3 lightNDC  = lightClip.xyz / max(lightClip.w, 1e-6f);
    float2 shadowUV  = clamp(float2(0.5f * (lightNDC.x + 1.0f), 0.5f * (1.0f - lightNDC.y)), float2(0.0f), float2(1.0f));
    float  fragDepth = lightNDC.z;
    float  storedDepth = shadowTex.sample(shadowSampler, shadowUV).r;
    float  shadowBias  = max(0.003f, 0.003f + abs(1.0f - dot(N_bumped, lightDir)) * 0.008f);
    if (fragDepth > (storedDepth + shadowBias) && fragDepth <= 1.0f) {
        litColor = litColor * 0.28f + 0.15f * specular;
    }
    return half4(half3(litColor), half(1.0f));
}

struct PropOut {
    float4 position [[position]];
    float3 normal;
    float3 color;
    float3 worldPos;
};

vertex PropOut propVertex(
    device const packed_float3* positions [[buffer(0)]],
    device const packed_float3* normals   [[buffer(1)]],
    device const packed_float3* colors    [[buffer(2)]],
    constant FrameData& frameData         [[buffer(3)]],
    uint vid [[vertex_id]]
) {
    PropOut out;
    float3 pos = float3(positions[vid]);
    float4 viewPos = frameData.viewMatrix * float4(pos, 1.0f);
    float aspect = frameData.cameraPosAspect.w > 0.01f ? frameData.cameraPosAspect.w : 1.0f;
    float fovRad = toRadians(frameData.lightDirFov.w > 1.0f ? frameData.lightDirFov.w : 65.0f);
    out.position = makeProjectionMatrix(fovRad, aspect, 0.1f, 220.0f) * viewPos;
    out.normal   = float3(normals[vid]);
    out.color    = float3(colors[vid]);
    out.worldPos = pos;
    return out;
}

fragment half4 propFragment(
    PropOut in [[stage_in]],
    constant FrameData& frameData [[buffer(0)]]
) {
    float3 N = normalize(in.normal);
    float3 L = normalize(-frameData.lightDirFov.xyz);
    float3 V = normalize(frameData.cameraPosAspect.xyz - in.worldPos);
    float diff = max(dot(N, L), 0.0f);
    float spec = pow(max(dot(N, normalize(L + V)), 0.0f), 42.0f);
    float3 col = in.color * (0.36f + 0.72f * diff) + 0.25f * spec;
    return half4(half3(clamp(col, 0.0f, 1.0f)), half(1.0f));
}
"""

SKY_SHADER_SRC = r"""
#include <metal_stdlib>
using namespace metal;

constant float kPi = 3.14159265358979323846f;
inline float toRadians(float degrees) { return degrees * (kPi / 180.0f); }

float4x4 makeProjectionMatrix(float fovRad, float aspect, float nearZ, float farZ) {
    float yScale = 1.0f / tan(fovRad * 0.5f);
    float xScale = yScale / max(aspect, 1e-4f);
    float zScale = farZ / (nearZ - farZ);
    float zTranslation = (farZ * nearZ) / (nearZ - farZ);
    return float4x4(
        float4(xScale, 0.0f, 0.0f, 0.0f),
        float4(0.0f, yScale, 0.0f, 0.0f),
        float4(0.0f, 0.0f, zScale, -1.0f),
        float4(0.0f, 0.0f, zTranslation, 0.0f)
    );
}

struct SkyUniforms {
    float4x4 viewMatrix;
    float4   aspectFov;
};

struct SkyVertexOut {
    float4 position [[position]];
    float3 texCoord;
};

vertex SkyVertexOut skyVertex(
    uint vertexId [[vertex_id]],
    device const packed_float3* vertexPositions [[buffer(0)]],
    constant SkyUniforms& uniforms [[buffer(1)]]
) {
    SkyVertexOut out;
    float3 pos = float3(vertexPositions[vertexId]);
    float4x4 rotView = uniforms.viewMatrix;
    rotView.columns[3] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    float aspect = uniforms.aspectFov.x > 0.01f ? uniforms.aspectFov.x : 1.0f;
    float fovRad = toRadians(uniforms.aspectFov.y > 1.0f ? uniforms.aspectFov.y : 65.0f);
    out.position = makeProjectionMatrix(fovRad, aspect, 0.1f, 100.0f) * (rotView * float4(pos, 1.0f));
    // Metal cubemap +Z slice faces +Z with +s = +X and -Z slice faces -Z with +s = -X;
    // flipping Z maps right-handed world space (-Z forward) cleanly onto standard px/nx/py/ny/pz/nz skybox faces.
    out.texCoord = float3(pos.x, pos.y, -pos.z);
    return out;
}

fragment half4 skyFragment(
    SkyVertexOut in [[stage_in]],
    texturecube<float> skyTex [[texture(0)]]
) {
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    float4 color = skyTex.sample(s, normalize(in.texCoord));
    return half4(color);
}
"""

SHADOW_SHADER_SRC = r"""
#include <metal_stdlib>
using namespace metal;

struct ShadowUniforms {
    float4x4 lightViewProjMatrix;
};

vertex float4 shadowVertex(
    uint vertexID [[vertex_id]],
    device const packed_float3* positions [[buffer(0)]],
    constant ShadowUniforms& uniforms [[buffer(1)]]
) {
    return uniforms.lightViewProjMatrix * float4(float3(positions[vertexID]), 1.0f);
}
"""
