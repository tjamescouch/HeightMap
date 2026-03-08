#ifndef FRUSTUM_H
#define FRUSTUM_H

#include <simd/simd.h>

struct Plane {
    simd::float3 normal;
    float        d;

    float distanceToPoint(simd::float3 p) const {
        return simd::dot(normal, p) + d;
    }
};

class Frustum {
public:
    // Extract 6 frustum planes from a combined view-projection matrix.
    // Planes point inward (positive side = inside frustum).
    void extractFromMatrix(simd::float4x4 vp) {
        // Row extraction (column-major matrix, so row i = columns[j][i])
        simd::float4 r0 = { vp.columns[0][0], vp.columns[1][0], vp.columns[2][0], vp.columns[3][0] };
        simd::float4 r1 = { vp.columns[0][1], vp.columns[1][1], vp.columns[2][1], vp.columns[3][1] };
        simd::float4 r2 = { vp.columns[0][2], vp.columns[1][2], vp.columns[2][2], vp.columns[3][2] };
        simd::float4 r3 = { vp.columns[0][3], vp.columns[1][3], vp.columns[2][3], vp.columns[3][3] };

        setPlane(0, r3 + r0);  // Left
        setPlane(1, r3 - r0);  // Right
        setPlane(2, r3 + r1);  // Bottom
        setPlane(3, r3 - r1);  // Top
        setPlane(4, r3 + r2);  // Near
        setPlane(5, r3 - r2);  // Far
    }

    // Test AABB against frustum. Returns true if the box is at least partially inside.
    bool testAABB(simd::float3 mn, simd::float3 mx) const {
        for (int i = 0; i < 6; ++i) {
            // Find the corner most in the direction of the plane normal (p-vertex)
            simd::float3 pv = {
                planes[i].normal.x >= 0 ? mx.x : mn.x,
                planes[i].normal.y >= 0 ? mx.y : mn.y,
                planes[i].normal.z >= 0 ? mx.z : mn.z
            };
            if (planes[i].distanceToPoint(pv) < 0.0f)
                return false;  // Entirely outside this plane
        }
        return true;
    }

private:
    Plane planes[6];

    void setPlane(int idx, simd::float4 v) {
        float len = simd::length(v.xyz);
        if (len > 1e-6f) {
            planes[idx].normal = v.xyz / len;
            planes[idx].d      = v.w   / len;
        }
    }
};

#endif
