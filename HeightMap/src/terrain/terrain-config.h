#ifndef TERRAIN_CONFIG_H
#define TERRAIN_CONFIG_H

struct TerrainConfig {
    // Chunk parameters
    float chunkSize    = 128.0f;    // world units per chunk side
    int   chunkSamples = 65;        // vertices per chunk side at LOD 0 (64 quads)

    // LOD
    int   numLODLevels     = 5;
    float lodDistances[5]  = { 200.0f, 500.0f, 1200.0f, 3000.0f, 8000.0f };
    float lodHysteresis    = 0.2f;

    // Streaming
    float loadRadius       = 3500.0f;
    float unloadRadius     = 4500.0f;
    int   maxChunksPerFrame = 16;
    int   maxBuildQueueSize = 200;
    int   streamInterval    = 1;    // scan every frame
};

#endif
