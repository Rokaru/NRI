// © 2026 NVIDIA Corporation

#pragma once

#include <limits.h>

namespace nri {

// A temporary file (the archive API requires a file URL)
struct ArchiveFileMetal {
    char path[PATH_MAX]; // (the remake's patch: named only until it is mapped, then removed with its folder)
    void* data = nullptr; // (the remake's patch: the archive's bytes, mapped)
    size_t size = 0;
    uint32_t group = 0; // the archive holds pipelines with "key % groupNum == group"
    uint32_t groupNum = 1;
};

// A loaded archive
struct ArchiveMetal {
    MTL4::Archive* archive;
    uint32_t group;
    uint32_t groupNum;
};

// A pipeline compiled on a miss, captured in "GetData"
struct PendingPipelineMetal {
    MTL4::PipelineDescriptor* render;
    MTL4::ComputePipelineDescriptor* compute;
    MTL4::PipelineStageDynamicLinkingDescriptor* linking;
    uint64_t key; // see "NewRenderPipeline"
    uint32_t failNum = 0; // failed saves
    bool isCaptured = false;
};

struct QueriedShaderMetal {
    uint64_t key;
    const Vector<uint8_t>* container; // in "m_ConvertedShaders"
};

// Pipelines are looked up in the initial data ("MTL4Archive"), misses are compiled by the device compiler and their descriptors are recorded.
// "GetData" without a buffer (the size query) captures recorded pipelines ("MTL4PipelineDataSetSerializer") and serializes them into new archives,
// the call with a buffer after it only copies: the data includes all loaded and serialized archives. A big set is split into groups serialized side
// by side, since Metal serializes an archive on one thread. Converted shaders (DXIL to metallib) are kept in memory and accumulate: "GetData" returns
// the initial and all added ones
struct PipelineCacheMetal final : public DebugNameBase {
    PipelineCacheMetal(DeviceMetal& device);
    ~PipelineCacheMetal();
    Result Create(const PipelineCacheDesc& desc);
    Result GetData(void* dst, uint64_t& size) const;
    DeviceMetal& GetDevice() const;

    // "linking" is optional. The pipeline is owned by the caller, "nullptr" on failure (a miss if "failOnMiss")
    // "key" (see "GetCacheKey") follows from the pipeline alone and picks its group, so a lookup goes into one archive per save
    MTL::ComputePipelineState* NewComputePipeline(uint64_t key, const MTL4::ComputePipelineDescriptor* desc, const MTL4::PipelineStageDynamicLinkingDescriptor* linking, bool failOnMiss, NS::Error** error);
    MTL::RenderPipelineState* NewRenderPipeline(uint64_t key, const MTL4::PipelineDescriptor* desc, bool failOnMiss, NS::Error** error);

    // Converted shader containers (see "PipelineMetal"). Found data stays valid for the cache's lifetime
    bool FindConvertedShader(uint64_t key, const uint8_t*& data, size_t& size) const;
    void AddConvertedShader(uint64_t key, const uint8_t* data, size_t size);

    void SetDebugName(const char* name) NRI_DEBUG_NAME_OVERRIDE;

private:
    template <typename T, typename Lookup>
    T* FindPipeline(uint64_t key, Lookup lookup) const;

    void AddPendingPipeline(const PendingPipelineMetal& pendingPipeline);
    uint32_t SerializePipelines(Vector<PendingPipelineMetal>& pendingPipelines) const;
    Result SerializePendingPipelines() const;

    DeviceMetal& m_Device;
    Vector<ArchiveMetal> m_Archives;                            // loaded initial data, immutable after "Create"
    mutable Vector<ArchiveFileMetal> m_ArchiveFiles;            // loaded and serialized archives
    mutable Vector<PendingPipelineMetal> m_PendingPipelines;    // owned copies
    UnorderedMap<uint64_t, Vector<uint8_t>> m_ConvertedShaders; // entries are never modified or removed
    mutable Vector<QueriedShaderMetal> m_QueriedShaders;        // what the last size query counted
    mutable bool m_IsQueried = false;                           // a copy may follow
    mutable Lock m_Lock;                                        // "GetData" ("m_ArchiveFiles", "m_QueriedShaders", "m_IsQueried")
    mutable Lock m_PendingLock;                                 // "m_PendingPipelines"
    mutable Lock m_ConvertedShaderLock;                         // "m_ConvertedShaders"
};

} // namespace nri
