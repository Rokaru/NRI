// © 2026 NVIDIA Corporation

#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h> // (the remake's patch: the cache's temporary files)
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <sys/mman.h>

// "newArchiveWithURL" can crash on malformed data, thus data without a valid header is rejected as "OUT_OF_DATE".
// Layout: header, archives ("uint64_t" size followed by the archive), converted shaders ("ConvertedShaderEntryMetal" followed by the container)
struct PipelineCacheHeaderMetal {
    uint32_t magic;
    uint32_t version;
    uint64_t archiveSize; // all archives
    uint64_t convertedShaderSize;
    uint64_t hash; // of the following data
};

struct ConvertedShaderEntryMetal {
    uint64_t key;
    uint64_t size;
};

constexpr uint32_t PIPELINE_CACHE_MAGIC = 0x4D34524E; // "NR4M"
constexpr uint32_t PIPELINE_CACHE_VERSION = 3;
constexpr char TEMP_FILE_NAME[] = "nri-cache-%d-XXXXXX"; // (the remake's patch: a folder per file, the owner's pid in its name)

// (the remake's patch: the cache's temporary files) Removes a temporary folder with the files in it (the archive, and
// Metal's own temporary file where a serialization stopped half-way); a symbolic link is never followed
static inline void RemoveTempFolderAt(int at, const char* name) {
    const int folder = openat(at, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);

    if (folder == -1)
        return;

    if (DIR* d = fdopendir(folder)) {
        while (const dirent* e = readdir(d)) {
            if (strcmp(e->d_name, ".") && strcmp(e->d_name, ".."))
                unlinkat(dirfd(d), e->d_name, 0);
        }

        closedir(d);
    } else
        close(folder);

    unlinkat(at, name, AT_REMOVEDIR);
}

// (the remake's patch: the cache's temporary files) Removes an archive's file with its folder
static inline void RemoveTempFile(const char* path) {
    char folder[PATH_MAX];
    strlcpy(folder, path, sizeof(folder));

    if (char* slash = strrchr(folder, '/'))
        *slash = 0;

    if (strstr(folder, "/nri-cache-"))
        RemoveTempFolderAt(AT_FDCWD, folder);
    else
        unlink(path);
}

// (the remake's patch: the cache's temporary files) The pid in a folder's name "nri-cache-<pid>-XXXXXX" (digits only,
// six letters or digits after it), or 0
static inline int TempFolderPid(const char* name) {
    constexpr char PREFIX[] = "nri-cache-";

    if (strncmp(name, PREFIX, sizeof(PREFIX) - 1))
        return 0;

    const char* c = name + sizeof(PREFIX) - 1;
    int pid = 0;
    int digits = 0;

    for (; *c >= '0' && *c <= '9' && digits < 9; c++, digits++)
        pid = pid * 10 + (*c - '0');

    if (!digits || *c != '-' || name[sizeof(PREFIX) - 1] == '0')
        return 0;

    c++;

    for (int i = 0; i < 6; i++, c++) {
        if (!((*c >= '0' && *c <= '9') || (*c >= 'A' && *c <= 'Z') || (*c >= 'a' && *c <= 'z')))
            return 0;
    }

    return *c ? 0 : pid;
}

// (the remake's patch: the cache's temporary files) Maps the archive's file, then removes it: the mapping keeps the
// bytes (Metal's archive has its own), and nothing is left by a process that ends without the destructor
static inline bool MapAndRemoveTempFile(ArchiveFileMetal& file) {
    const int fd = open(file.path, O_RDONLY | O_CLOEXEC);
    RemoveTempFile(file.path);

    if (fd == -1)
        return false;

    struct stat st = {};

    if (!fstat(fd, &st) && st.st_size > 0) {
        void* data = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);

        if (data != MAP_FAILED) {
            file.data = data;
            file.size = (size_t)st.st_size;
        }
    }

    close(fd);

    return file.data != nullptr;
}

// (the remake's patch: the cache's temporary files) A folder lives from its file's creation until the file is mapped
// (a save: as long as Metal's serializer takes), and a process that ends in between leaves it, with the file or Metal's
// own one inside. Once per process, the folders whose process is gone are removed with what they hold (a pid in use
// again keeps its folders until a later sweep)
static inline void SweepStaleTempFiles() {
    static const bool swept = [] {
        char dir[PATH_MAX];
        const size_t length = confstr(_CS_DARWIN_USER_TEMP_DIR, dir, sizeof(dir));
        DIR* d = (length && length <= sizeof(dir)) ? opendir(dir) : nullptr;

        if (!d)
            return false;

        const int self = (int)getpid();

        while (const dirent* e = readdir(d)) {
            const int pid = TempFolderPid(e->d_name);

            if (!pid || pid == self || kill(pid, 0) == 0 || errno != ESRCH)
                continue;

            RemoveTempFolderAt(dirfd(d), e->d_name);
        }

        closedir(d);

        return true;
    }();

    (void)swept;
}

// Reserves a unique file in the user's temporary directory
static inline bool CreateTempFile(char (&path)[PATH_MAX], const void* data, size_t size) {
    const size_t length = confstr(_CS_DARWIN_USER_TEMP_DIR, path, sizeof(path));

    if (!length || (length + sizeof(TEMP_FILE_NAME)) > sizeof(path)) {
        path[0] = 0;

        return false;
    }

    const size_t end = strlen(path); // (the remake's patch: "nri-cache-<pid>-XXXXXX/archive")
    if (snprintf(path + end, sizeof(path) - end, TEMP_FILE_NAME, (int)getpid()) >= (int)(sizeof(path) - end) || !mkdtemp(path)) {
        path[0] = 0;
        return false;
    }
    const size_t folderEnd = strlen(path);
    if (strlcat(path, "/archive", sizeof(path)) >= sizeof(path)) {
        path[folderEnd] = 0;
        rmdir(path);
        path[0] = 0;
        return false;
    }
    const int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600); // (the remake's patch: in its own folder)

    if (fd == -1) {
        RemoveTempFile(path); // (the remake's patch: its folder)
        path[0] = 0;

        return false;
    }

    FILE* file = fdopen(fd, "wb");

    if (!file) {
        close(fd);

        return false;
    }

    const bool written = !size || fwrite(data, 1, size, file) == size;

    return !fclose(file) && written;
}

// Cached containers come from "PipelineMetal::ConvertShader", but the blob is untrusted
static inline bool IsConvertedShaderValid(const uint8_t* container, uint64_t size) {
    ConvertedShaderHeaderMetal header = {};

    if (size < sizeof(header))
        return false;

    memcpy(&header, container, sizeof(header));

    if (header.magic != CONVERTED_SHADER_MAGIC || header.version != CONVERTED_SHADER_VERSION || header.size != size)
        return false;

    const bool isThreadGroupStage = header.stage == StageBits::COMPUTE_SHADER || header.stage == StageBits::MESH_SHADER || header.stage == StageBits::TASK_SHADER;

    if (!isThreadGroupStage && header.stage != StageBits::VERTEX_SHADER && header.stage != StageBits::FRAGMENT_SHADER)
        return false;

    if (isThreadGroupStage && (!header.threadGroupSize[0] || !header.threadGroupSize[1] || !header.threadGroupSize[2]))
        return false;

    auto isStringValid = [&](uint32_t offset) {
        return offset < size && memchr(container + offset, 0, size - offset) != nullptr;
    };

    if (!isStringValid(header.entryPointOffset) || !isStringValid(header.functionNameOffset))
        return false;

    if (header.vertexInputOffset % sizeof(uint32_t) || (header.vertexInputOffset + (uint64_t)header.vertexInputNum * sizeof(ConvertedVertexInputMetal)) > size)
        return false;

    for (uint32_t i = 0; i < header.vertexInputNum; i++) {
        ConvertedVertexInputMetal input = {};
        memcpy(&input, container + header.vertexInputOffset + i * sizeof(input), sizeof(input));

        if (!isStringValid(input.nameOffset) || input.attributeIndex >= CONVERTED_VERTEX_ATTRIBUTE_NUM)
            return false;
    }

    return header.metallibSize && (header.metallibOffset + (uint64_t)header.metallibSize) <= size;
}

static inline NS::URL* GetFileUrl(const char* path) {
    return NS::URL::fileURLWithPath(NS::String::string(path, NS::UTF8StringEncoding));
}

static inline void ReleasePendingPipeline(const PendingPipelineMetal& pendingPipeline) {
    if (pendingPipeline.render)
        pendingPipeline.render->release();

    if (pendingPipeline.compute)
        pendingPipeline.compute->release();

    if (pendingPipeline.linking)
        pendingPipeline.linking->release();
}

PipelineCacheMetal::PipelineCacheMetal(DeviceMetal& device)
    : m_Device(device), m_Archives(device.GetStdAllocator()), m_ArchiveFiles(device.GetStdAllocator()), m_PendingPipelines(device.GetStdAllocator()), m_ConvertedShaders(device.GetStdAllocator()) {
}

PipelineCacheMetal::~PipelineCacheMetal() {
    for (const PendingPipelineMetal& pendingPipeline : m_PendingPipelines)
        ReleasePendingPipeline(pendingPipeline);

    for (MTL4::Archive* archive : m_Archives)
        archive->release();

    if (m_Compiler)
        m_Compiler->release();

    if (m_Serializer)
        m_Serializer->release();

    for (const ArchiveFileMetal& file : m_ArchiveFiles)
        munmap(file.data, file.size); // (the remake's patch: removed when it was mapped)
}

Result PipelineCacheMetal::Create(const PipelineCacheDesc& desc) {
    SweepStaleTempFiles(); // (the remake's patch: the cache's temporary files)

    AutoreleasePoolMetal autoreleasePool; // "NS::Error" is autoreleased

    MTL4::PipelineDataSetSerializerDescriptor* serializerDesc = MTL4::PipelineDataSetSerializerDescriptor::alloc()->init();
    serializerDesc->setConfiguration(MTL4::PipelineDataSetSerializerConfigurationCaptureBinaries);
    m_Serializer = m_Device.GetNativeObject()->newPipelineDataSetSerializer(serializerDesc);
    serializerDesc->release();

    NRI_RETURN_ON_FAILURE(&m_Device, m_Serializer, Result::FAILURE, "newPipelineDataSetSerializer() failed!");

    MTL4::CompilerDescriptor* compilerDesc = MTL4::CompilerDescriptor::alloc()->init();
    compilerDesc->setPipelineDataSetSerializer(m_Serializer);

    NS::Error* error = nullptr;
    m_Compiler = m_Device.GetNativeObject()->newCompiler(compilerDesc, &error);
    compilerDesc->release();

    if (!m_Compiler) {
        NRI_REPORT_ERROR(&m_Device, "newCompiler() failed: %s", error ? error->localizedDescription()->utf8String() : "unknown error");

        return Result::FAILURE;
    }

    if (!desc.data || !desc.size)
        return Result::SUCCESS;

    PipelineCacheHeaderMetal header = {};

    if (desc.size < sizeof(header))
        return Result::OUT_OF_DATE;

    memcpy(&header, desc.data, sizeof(header));

    const uint8_t* archives = (const uint8_t*)desc.data + sizeof(header);
    const size_t dataSize = desc.size - sizeof(header);

    if (header.magic != PIPELINE_CACHE_MAGIC || header.version != PIPELINE_CACHE_VERSION || header.archiveSize > dataSize || header.convertedShaderSize != (dataSize - header.archiveSize) || header.hash != Fnv1a64(FNV_INIT, archives, dataSize))
        return Result::OUT_OF_DATE;

    for (size_t offset = 0; offset < header.archiveSize;) {
        uint64_t archiveSize = 0;

        if (header.archiveSize - offset < sizeof(archiveSize))
            return Result::OUT_OF_DATE;

        memcpy(&archiveSize, archives + offset, sizeof(archiveSize));
        offset += sizeof(archiveSize);

        if (!archiveSize || archiveSize > (header.archiveSize - offset))
            return Result::OUT_OF_DATE;

        offset += archiveSize;
    }

    const uint8_t* convertedShaders = archives + header.archiveSize;

    for (size_t offset = 0; offset < header.convertedShaderSize;) {
        ConvertedShaderEntryMetal entry = {};

        if (header.convertedShaderSize - offset < sizeof(entry))
            return Result::OUT_OF_DATE;

        memcpy(&entry, convertedShaders + offset, sizeof(entry));
        offset += sizeof(entry);

        const uint8_t* container = convertedShaders + offset;

        if (entry.size > (header.convertedShaderSize - offset) || !IsConvertedShaderValid(container, entry.size))
            return Result::OUT_OF_DATE;

        m_ConvertedShaders.emplace(entry.key, Vector<uint8_t>(container, container + entry.size, m_Device.GetStdAllocator()));
        offset += entry.size;
    }

    for (size_t offset = 0; offset < header.archiveSize;) {
        uint64_t archiveSize = 0;
        memcpy(&archiveSize, archives + offset, sizeof(archiveSize));

        const uint8_t* archiveData = archives + offset + sizeof(archiveSize);
        offset += sizeof(archiveSize) + archiveSize;

        ArchiveFileMetal file = {};

        if (!CreateTempFile(file.path, archiveData, archiveSize)) {
            if (file.path[0])
                RemoveTempFile(file.path); // (the remake's patch: with its folder)

            return Result::FAILURE;
        }

        // Incompatible archives (i.e. from another OS version) are reported via "error" and dropped. Converted shaders are still usable
        MTL4::Archive* archive = m_Device.GetNativeObject()->newArchive(GetFileUrl(file.path), &error);

        if (!archive) {
            NRI_REPORT_WARNING(&m_Device, "Pipeline cache archive is out of date: %s", error ? error->localizedDescription()->utf8String() : "unknown error");
            RemoveTempFile(file.path); // (the remake's patch: with its folder)

            continue;
        }

        if (!MapAndRemoveTempFile(file)) { // (the remake's patch: the cache's temporary files)
            archive->release();

            return Result::FAILURE;
        }

        m_Archives.push_back(archive);
        m_ArchiveFiles.push_back(file);
    }

    return Result::SUCCESS;
}

template <typename T, typename Lookup>
T* PipelineCacheMetal::FindPipeline(Lookup lookup) const {
    for (MTL4::Archive* archive : m_Archives) {
        NS::Error* lookupError = nullptr;
        T* pipeline = lookup(archive, &lookupError);

        if (pipeline)
            return pipeline;
    }

    return nullptr;
}

void PipelineCacheMetal::AddPendingPipeline(const PendingPipelineMetal& pendingPipeline) {
    ExclusiveScope lock(m_PendingLock);
    m_PendingPipelines.push_back(pendingPipeline);
}

// A capturing compiler doesn't populate the system shader cache, but uses it. Thus misses are compiled once by the device compiler, and captures in "GetData"
// are usually system shader cache hits. "CaptureDescriptors" is not enough, since "serializeAsArchiveAndFlushToURL" requires "CaptureBinaries"
bool PipelineCacheMetal::CapturePendingPipelines() const {
    Vector<PendingPipelineMetal> pendingPipelines(m_Device.GetStdAllocator());
    {
        ExclusiveScope lock(m_PendingLock);
        pendingPipelines.swap(m_PendingPipelines);
    }

    for (const PendingPipelineMetal& pendingPipeline : pendingPipelines) {
        NS::Error* error = nullptr;
        NS::Object* pipeline = nullptr;

        if (pendingPipeline.render)
            pipeline = m_Compiler->newRenderPipelineState(pendingPipeline.render, nullptr, &error);
        else if (pendingPipeline.linking)
            pipeline = m_Compiler->newComputePipelineState(pendingPipeline.compute, pendingPipeline.linking, nullptr, &error);
        else
            pipeline = m_Compiler->newComputePipelineState(pendingPipeline.compute, nullptr, &error);

        if (pipeline) {
            pipeline->release();
            m_IsCaptured = true;
        } else // the pipeline is not cached
            NRI_REPORT_WARNING(&m_Device, "Pipeline cache update failed: %s", error ? error->localizedDescription()->utf8String() : "unknown error");

        ReleasePendingPipeline(pendingPipeline);
    }

    return m_IsCaptured;
}

bool PipelineCacheMetal::FindConvertedShader(uint64_t key, const uint8_t*& data, size_t& size) const {
    ExclusiveScope lock(m_ConvertedShaderLock);

    const auto it = m_ConvertedShaders.find(key);

    if (it == m_ConvertedShaders.end())
        return false;

    data = it->second.data();
    size = it->second.size();

    return true;
}

void PipelineCacheMetal::AddConvertedShader(uint64_t key, const uint8_t* data, size_t size) {
    Vector<uint8_t> container(data, data + size, m_Device.GetStdAllocator());

    ExclusiveScope lock(m_ConvertedShaderLock);
    m_ConvertedShaders.emplace(key, std::move(container));
}

MTL::ComputePipelineState* PipelineCacheMetal::NewComputePipeline(const MTL4::ComputePipelineDescriptor* desc, const MTL4::PipelineStageDynamicLinkingDescriptor* linking, bool failOnMiss, NS::Error** error) {
    MTL::ComputePipelineState* pipeline = FindPipeline<MTL::ComputePipelineState>([&](MTL4::Archive* archive, NS::Error** lookupError) {
        return linking ? archive->newComputePipelineState(desc, linking, lookupError) : archive->newComputePipelineState(desc, lookupError);
    });

    if (pipeline || failOnMiss)
        return pipeline;

    MTL4::Compiler* compiler = m_Device.GetCompiler();
    pipeline = linking ? compiler->newComputePipelineState(desc, linking, nullptr, error) : compiler->newComputePipelineState(desc, nullptr, error);

    if (pipeline)
        AddPendingPipeline({nullptr, desc->copy(), linking ? linking->copy() : nullptr});

    return pipeline;
}

MTL::RenderPipelineState* PipelineCacheMetal::NewRenderPipeline(const MTL4::PipelineDescriptor* desc, bool failOnMiss, NS::Error** error) {
    MTL::RenderPipelineState* pipeline = FindPipeline<MTL::RenderPipelineState>([&](MTL4::Archive* archive, NS::Error** lookupError) {
        return archive->newRenderPipelineState(desc, lookupError);
    });

    if (pipeline || failOnMiss)
        return pipeline;

    pipeline = m_Device.GetCompiler()->newRenderPipelineState(desc, nullptr, error);

    if (pipeline)
        AddPendingPipeline({desc->copy(), nullptr, nullptr});

    return pipeline;
}

NRI_INLINE Result PipelineCacheMetal::GetData(void* dst, uint64_t& size) const {
    ExclusiveScope lock(m_Lock);

    // "Flush" clears captured pipelines, thus each serialization is a new archive. The serializer refuses to serialize if nothing has been captured
    {
        AutoreleasePoolMetal autoreleasePool; // "NS::Error" is autoreleased

        if (CapturePendingPipelines()) {
            ArchiveFileMetal file = {};
            NS::Error* error = nullptr;

            if (!CreateTempFile(file.path, nullptr, 0) || !m_Serializer->serializeAsArchiveAndFlushToURL(GetFileUrl(file.path), &error)) {
                if (file.path[0])
                    RemoveTempFile(file.path); // (the remake's patch: with its folder)

                NRI_REPORT_ERROR(&m_Device, "Pipeline cache serialization failed: %s", error ? error->localizedDescription()->utf8String() : "unknown error");

                return Result::FAILURE;
            }

            m_IsCaptured = false; // (the remake's patch: flushed, also when the file is not read back)

            if (!MapAndRemoveTempFile(file)) { // (the remake's patch: the serializer put a new file in the path's place)
                NRI_REPORT_WARNING(&m_Device, "Pipeline cache serialization failed: the archive could not be read back"); // (a warning: an error aborts; the flushed pipelines are not in this cache, a later run compiles them again)

                return Result::FAILURE;
            }

            m_ArchiveFiles.push_back(file);
            m_IsCaptured = false;
        }
    }

    uint64_t archiveSize = 0;

    for (const ArchiveFileMetal& file : m_ArchiveFiles) {
        // (the remake's patch: the archive's size from its mapping, its file is gone)

        if (!file.data)
            return Result::FAILURE;

        archiveSize += sizeof(uint64_t) + (uint64_t)file.size;
    }

    // Converted shaders follow the archives
    uint8_t* archives = dst ? (uint8_t*)dst + sizeof(PipelineCacheHeaderMetal) : nullptr;
    uint64_t convertedShaderSize = 0;
    uint64_t dataSize = 0;
    {
        ExclusiveScope convertedShaderLock(m_ConvertedShaderLock);

        for (const auto& it : m_ConvertedShaders)
            convertedShaderSize += sizeof(ConvertedShaderEntryMetal) + it.second.size();

        dataSize = (archiveSize || convertedShaderSize) ? sizeof(PipelineCacheHeaderMetal) + archiveSize + convertedShaderSize : 0;

        if (archives && dataSize && size >= dataSize) {
            uint8_t* convertedShaders = archives + archiveSize;

            for (const auto& it : m_ConvertedShaders) {
                const ConvertedShaderEntryMetal entry = {it.first, it.second.size()};
                memcpy(convertedShaders, &entry, sizeof(entry));
                memcpy(convertedShaders + sizeof(entry), it.second.data(), it.second.size());
                convertedShaders += sizeof(entry) + it.second.size();
            }
        }
    }

    size_t offset = 0;

    for (size_t i = 0; archives && dataSize && size >= dataSize && i < m_ArchiveFiles.size(); i++) {
        const ArchiveFileMetal* file = m_ArchiveFiles[i].data ? &m_ArchiveFiles[i] : nullptr; // (the remake's patch: copied from its mapping)

        if (!file)
            return Result::FAILURE;

        const bool isRead = true;
        const uint64_t fileSize = file->size;


        const bool isCopied = isRead && (offset + sizeof(fileSize) + fileSize) <= archiveSize && (memcpy(archives + offset + sizeof(fileSize), file->data, fileSize), true);


        if (!isCopied)
            return Result::FAILURE;

        memcpy(archives + offset, &fileSize, sizeof(fileSize));
        offset += sizeof(fileSize) + fileSize;
    }

    Result result = Result::SUCCESS;

    if (archives && dataSize) {
        if (size < dataSize)
            result = Result::OUT_OF_MEMORY;
        else if (offset != archiveSize)
            result = Result::FAILURE;
        else {
            PipelineCacheHeaderMetal header = {};
            header.magic = PIPELINE_CACHE_MAGIC;
            header.version = PIPELINE_CACHE_VERSION;
            header.archiveSize = archiveSize;
            header.convertedShaderSize = convertedShaderSize;
            header.hash = Fnv1a64(FNV_INIT, archives, (size_t)(dataSize - sizeof(header)));

            memcpy(dst, &header, sizeof(header));
        }
    }

    size = dataSize;

    return result;
}

DeviceMetal& PipelineCacheMetal::GetDevice() const {
    return m_Device;
}

NRI_INLINE void PipelineCacheMetal::SetDebugName(const char* name) {
    // The compiler label is immutable, archive ones aren't
    NS::String* label = NS::String::alloc()->init(name, NS::UTF8StringEncoding);

    for (MTL4::Archive* archive : m_Archives)
        archive->setLabel(label);

    label->release();
}
