//
//  terrain-chunk.h
//  HeightMap
//
//  Builds the mesh for a rectangular region of the height field.
//  Mirrors HeightMap::build() but for an arbitrary world-space region.
//

#ifndef TERRAIN_CHUNK_H
#define TERRAIN_CHUNK_H

#include "../common.h"
#include <vector>

class TerrainChunk
{
public:
    // originX, originZ: world-space corner of this chunk
    // size: width/depth of the chunk in world units
    // samplesPerRow: number of height samples along each axis (within the chunk)
    TerrainChunk(float originX, float originZ, float size, int samplesPerRow);

    // Build the mesh — fills positions, normals, tangents, bitangents, colors.
    // Uses a 1-cell overlap border for correct normal accumulation at edges.
    void build();

    // Getters for GPU upload
    const std::vector<simd::float3>& getPositions() const   { return positions; }
    const std::vector<simd::float3>& getNormals() const     { return normals; }
    const std::vector<simd::float3>& getTangents() const    { return tangents; }
    const std::vector<simd::float3>& getBitangents() const  { return bitangents; }
    const std::vector<simd::float3>& getColors() const      { return colors; }
    size_t getVertexCount() const                            { return positions.size(); }

private:
    float originX;
    float originZ;
    float size;
    int   samplesPerRow;
    float stride;

    std::vector<simd::float3> positions;
    std::vector<simd::float3> normals;
    std::vector<simd::float3> tangents;
    std::vector<simd::float3> bitangents;
    std::vector<simd::float3> colors;
};

#endif // TERRAIN_CHUNK_H
