#ifndef RTS_CAMERA_H
#define RTS_CAMERA_H

#include <simd/simd.h>
#include <cmath>
#include "math-lib.h"

class RTSCamera {
public:
    RTSCamera(float startX = 0.0f, float startZ = 0.0f, float startDistance = 300.0f)
        : focalX(startX), focalZ(startZ), focalY(0.0f)
        , distance(startDistance)
        , yaw(0.0f)
        , pitch(mathlib::radians(45.0f))
    {}

    // Pan in world XZ plane, relative to current yaw direction
    // dx = right, dz = forward (from camera's perspective)
    void pan(float dx, float dz) {
        float sinYaw = sinf(yaw);
        float cosYaw = cosf(yaw);

        // Forward direction is (sin(yaw), cos(yaw)) in world XZ
        // Right direction is (cos(yaw), -sin(yaw))
        focalX += dx * cosYaw + dz * sinYaw;
        focalZ += -dx * sinYaw + dz * cosYaw;
    }

    void rotate(float dyaw) {
        yaw += dyaw;
    }

    void zoom(float delta) {
        distance += delta;
        if (distance < minDistance) distance = minDistance;
        if (distance > maxDistance) distance = maxDistance;
    }

    void update(float dt, float terrainHeight) {
        // Smooth follow — exponential lerp so camera doesn't jerk over peaks
        float smoothing = 1.0f - expf(-heightSmoothSpeed * dt);
        focalY += (terrainHeight - focalY) * smoothing;
    }

    simd::float4x4 getViewMatrix() const {
        simd::float3 pos = getPosition();
        simd::float3 focal = getFocalPoint();
        simd::float3 up = {0.0f, 1.0f, 0.0f};
        return mathlib::lookAtMatrix(pos, focal, up);
    }

    simd::float3 getPosition() const {
        float cosPitch = cosf(pitch);
        float sinPitch = sinf(pitch);
        float sinYaw_  = sinf(yaw);
        float cosYaw_  = cosf(yaw);

        float camX = focalX - distance * cosPitch * sinYaw_;
        float camY = focalY + distance * sinPitch;
        float camZ = focalZ - distance * cosPitch * cosYaw_;

        return {camX, camY, camZ};
    }

    simd::float3 getFocalPoint() const {
        return {focalX, focalY, focalZ};
    }

    float getDistance() const { return distance; }
    float getYaw() const { return yaw; }
    float getPitch() const { return pitch; }

    // Pan speed scales with distance for zoom-adaptive feel
    float getPanSpeed() const {
        return basePanSpeed * (distance / 600.0f);
    }

    // Parameters
    float minDistance       = 50.0f;
    float maxDistance       = 1200.0f;
    float basePanSpeed     = 300.0f;
    float rotateSpeed      = 1.5f;
    float zoomSpeed        = 200.0f;
    float heightSmoothSpeed = 3.0f;

private:
    float focalX, focalZ, focalY;
    float distance;
    float yaw;    // radians
    float pitch;  // radians (fixed — no user control)
};

#endif
