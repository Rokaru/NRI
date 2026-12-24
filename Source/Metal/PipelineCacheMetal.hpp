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
// Layout: header, archives ("ArchiveEntryMetal" followed by the archive), converted shaders ("ConvertedShaderEntryMetal" followed by the container)
struct PipelineCacheHeaderMetal {
    uint32_t magic;
    uint32_t version;
    uint64_t archiveSize; // all archives
    uint64_t convertedShaderSize;
    uint64_t hash; // of the following data
};

struct ArchiveEntryMetal {
    uint64_t size;
    uint32_t group;
    uint32_t groupNum;
};

struct ConvertedShaderEntryMetal {
    uint64_t key;
    uint64_t size;
};

constexpr uint32_t PIPELINE_CACHE_MAGIC = 0x4D34524E; // "NR4M"
constexpr uint32_t PIPELINE_CACHE_VERSION = 4; // 4: archives have groups, "HashWords"
constexpr uint32_t SERIALIZER_NUM = 8;         // archives serialized side by side
constexpr size_t SERIALIZER_SPLIT_MIN = 500;   // fewer pipelines go into one archive
constexpr uint32_t PIPELINE_TRY_NUM = 3;       // see "SerializePendingPipelines"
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

// Metal makes a work folder "com.apple.gpuarchiver/gpuarchiver-XXXXXX" in the user's cache folder at a serializer's first capture and never removes it
// (macOS 27.2, up to hundreds of MB each, they pile up for days). Programs without a bundle identifier share the place, and the name doesn't tell whose
// a folder is. Thus the first pipeline a serializer captures is an empty kernel with a name used once, a marker: the folder whose only descriptor has
// this name is ours. In any doubt nothing is removed. Folders are opened relative to each other, links are never followed
struct WorkFolderMetal {
    char name[NAME_MAX + 1];
    dev_t device;
    ino_t inode;
    timespec birthTime;
};

static inline int OpenFolderAt(int at, const char* name) {
    return openat(at, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
}

// "true" if the only thing in "folder" (closed here) is a file with "marker" in it
static inline bool IsMarkerAlone(int folder, const char* marker) {
    DIR* d = folder != -1 ? fdopendir(folder) : nullptr;

    if (!d) {
        if (folder != -1)
            close(folder);

        return false;
    }

    uint32_t entryNum = 0;
    bool isFound = false;

    while (const dirent* e = readdir(d)) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, ".."))
            continue;

        if (++entryNum > 1)
            break;

        const int file = openat(dirfd(d), e->d_name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
        struct stat st = {};

        if (file == -1)
            break;

        if (!fstat(file, &st) && S_ISREG(st.st_mode)) {
            char data[4096];
            const ssize_t size = read(file, data, sizeof(data));
            isFound = size > 0 && memmem(data, (size_t)size, marker, strlen(marker)) != nullptr;
        }

        close(file);
    }

    closedir(d);

    return isFound && entryNum == 1;
}

// Finds the one folder in "archiverFolder" with the marker, not older than "begin"
static inline bool FindWorkFolder(int archiverFolder, const char* marker, time_t begin, WorkFolderMetal& workFolder) {
    const int copy = OpenFolderAt(archiverFolder, ".");
    DIR* d = copy != -1 ? fdopendir(copy) : nullptr;

    if (!d) {
        if (copy != -1)
            close(copy);

        return false;
    }

    uint32_t foundNum = 0;

    while (const dirent* e = readdir(d)) {
        struct stat st = {};

        if (strncmp(e->d_name, "gpuarchiver-", 12) || fstatat(archiverFolder, e->d_name, &st, AT_SYMLINK_NOFOLLOW) || !S_ISDIR(st.st_mode) || st.st_birthtimespec.tv_sec < begin)
            continue;

        const int folder = OpenFolderAt(archiverFolder, e->d_name);

        if (folder == -1)
            continue;

        if (!fstat(folder, &st) && IsMarkerAlone(OpenFolderAt(folder, "descriptor"), marker) && strlcpy(workFolder.name, e->d_name, sizeof(workFolder.name)) < sizeof(workFolder.name)) {
            workFolder.device = st.st_dev;
            workFolder.inode = st.st_ino;
            workFolder.birthTime = st.st_birthtimespec;
            foundNum++;
        }

        close(folder);
    }

    closedir(d);

    return foundNum == 1;
}

// Closes "folder"
static inline void RemoveFolderContents(int folder, dev_t device, uint32_t depth) {
    DIR* d = fdopendir(folder);

    if (!d) {
        close(folder);

        return;
    }

    // Entries may be skipped if others are removed meanwhile
    for (bool isRemoved = true; isRemoved;) {
        isRemoved = false;
        rewinddir(d);

        while (const dirent* e = readdir(d)) {
            struct stat st = {};

            if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..") || fstatat(dirfd(d), e->d_name, &st, AT_SYMLINK_NOFOLLOW) || st.st_dev != device)
                continue;

            const bool isFolder = S_ISDIR(st.st_mode);

            if (isFolder && depth) {
                const int subfolder = OpenFolderAt(dirfd(d), e->d_name);

                if (subfolder != -1)
                    RemoveFolderContents(subfolder, device, depth - 1);
            }

            isRemoved |= !unlinkat(dirfd(d), e->d_name, isFolder ? AT_REMOVEDIR : 0);
        }
    }

    closedir(d);
}

static inline bool IsSameFolder(const WorkFolderMetal& a, const WorkFolderMetal& b) {
    return a.device == b.device && a.inode == b.inode;
}

// Only if the name still belongs to the folder found before. If another process puts an empty folder in its place after this check, that one is removed,
// a folder with something in it never is
static inline void RemoveWorkFolder(int archiverFolder, const WorkFolderMetal& workFolder) {
    const int folder = OpenFolderAt(archiverFolder, workFolder.name);
    struct stat st = {};

    if (folder == -1)
        return;

    if (fstat(folder, &st) || st.st_dev != workFolder.device || st.st_ino != workFolder.inode || st.st_birthtimespec.tv_sec != workFolder.birthTime.tv_sec || st.st_birthtimespec.tv_nsec != workFolder.birthTime.tv_nsec) {
        close(folder);

        return;
    }

    RemoveFolderContents(folder, workFolder.device, 4);
    unlinkat(archiverFolder, workFolder.name, AT_REMOVEDIR);
}

// Pipelines of a save going into one archive
struct ArchiveGroupMetal {
    MTL4::PipelineDataSetSerializer* serializer = nullptr;
    MTL4::Compiler* compiler = nullptr;
    ArchiveFileMetal file = {};
    uint32_t pipelineNum = 0;
    uint32_t capturedNum = 0;
    char error[256] = {};
    WorkFolderMetal workFolder = {}; // see "FindWorkFolders"
    int archiverFolder = -1;
};

static inline void SetError(ArchiveGroupMetal& group, const char* what, const NS::Error* error) {
    snprintf(group.error, sizeof(group.error), "%s: %s", what, error ? error->localizedDescription()->utf8String() : "unknown error");
}

static inline void CreateSerializer(MTL::Device* device, ArchiveGroupMetal& group) {
    MTL4::PipelineDataSetSerializerDescriptor* serializerDesc = MTL4::PipelineDataSetSerializerDescriptor::alloc()->init();
    serializerDesc->setConfiguration(MTL4::PipelineDataSetSerializerConfigurationCaptureBinaries);
    group.serializer = device->newPipelineDataSetSerializer(serializerDesc);
    serializerDesc->release();

    if (!group.serializer) {
        SetError(group, "newPipelineDataSetSerializer() failed", nullptr);

        return;
    }

    MTL4::CompilerDescriptor* compilerDesc = MTL4::CompilerDescriptor::alloc()->init();
    compilerDesc->setPipelineDataSetSerializer(group.serializer);

    NS::Error* error = nullptr;
    group.compiler = device->newCompiler(compilerDesc, &error);
    compilerDesc->release();

    if (!group.compiler)
        SetError(group, "newCompiler() failed", error);
}

static inline bool CaptureMarker(MTL::Device* device, MTL4::Compiler* compiler, const char* marker) {
    AutoreleasePoolMetal autoreleasePool;

    char source[128];
    snprintf(source, sizeof(source), "kernel void %s() {}", marker);

    NS::Error* error = nullptr;
    MTL::Library* library = device->newLibrary(NS::String::string(source, NS::UTF8StringEncoding), nullptr, &error);

    if (!library)
        return false;

    MTL4::FunctionDescriptor* function = NewFunctionDescriptor(library, marker);
    MTL4::ComputePipelineDescriptor* pipelineDesc = MTL4::ComputePipelineDescriptor::alloc()->init();
    pipelineDesc->setComputeFunctionDescriptor(function);

    MTL::ComputePipelineState* pipeline = compiler->newComputePipelineState(pipelineDesc, nullptr, &error);

    if (pipeline)
        pipeline->release();

    pipelineDesc->release();
    function->release();
    library->release();

    return pipeline != nullptr;
}

// Where Metal's archiver keeps the work folders of this program, "-1" if unknown
static inline int OpenArchiverFolder() {
    AutoreleasePoolMetal autoreleasePool;

    char path[PATH_MAX];
    const size_t length = confstr(_CS_DARWIN_USER_CACHE_DIR, path, sizeof(path));
    const NS::String* bundle = NS::Bundle::mainBundle()->bundleIdentifier();
    const char* identifier = bundle ? bundle->utf8String() : nullptr;

    if (!length || length > sizeof(path))
        return -1;

    if (bundle && (!identifier || !identifier[0] || identifier[0] == '.' || strchr(identifier, '/')))
        return -1;

    int folder = open(path, O_RDONLY | O_DIRECTORY | O_CLOEXEC); // "/var" is a link

    for (const char* name : {identifier, "com.apple.gpuarchiver"}) {
        if (folder == -1 || !name)
            continue;

        const int subfolder = OpenFolderAt(folder, name);
        close(folder);
        folder = subfolder;
    }

    return folder;
}

// Finds the work folders of all serializers and returns the folder they are in. If one isn't found or belongs to two serializers, the layout isn't the
// known one: returns "-1" and nothing is removed. A serializer without a compiler captures nothing and has no folder
static inline int FindWorkFolders(DeviceMetal& device, ArchiveGroupMetal* groups, uint32_t groupNum) {
    int archiverFolder = -1;
    bool isFound = true;

    for (uint32_t i = 0; i < groupNum && isFound; i++) {
        if (!groups[i].compiler)
            continue;

        char marker[64];
        snprintf(marker, sizeof(marker), "nri_cache_%d_%08x%08x", (int)getpid(), arc4random(), arc4random());

        const time_t begin = time(nullptr) - 1;
        isFound = CaptureMarker(device.GetNativeObject(), groups[i].compiler, marker);

        if (isFound && archiverFolder == -1)
            archiverFolder = OpenArchiverFolder(); // may be made by the first capture

        isFound = isFound && archiverFolder != -1 && FindWorkFolder(archiverFolder, marker, begin, groups[i].workFolder);

        for (uint32_t j = 0; j < i && isFound; j++)
            isFound = !groups[j].compiler || !IsSameFolder(groups[i].workFolder, groups[j].workFolder);
    }

    if (!isFound) {
        static std::atomic_flag isReported = ATOMIC_FLAG_INIT; // once per process

        if (!isReported.test_and_set())
            NRI_REPORT_WARNING(&device, "Pipeline cache: Metal's work folders are not identified for sure and stay in 'com.apple.gpuarchiver'");

        if (archiverFolder != -1)
            close(archiverFolder);

        archiverFolder = -1;
    }

    for (uint32_t i = 0; i < groupNum; i++)
        groups[i].archiverFolder = groups[i].compiler ? archiverFolder : -1;

    return archiverFolder;
}

// Runs on several threads at once, a group each: errors are reported by the caller
static void SerializeGroup(void* groups, size_t i) {
    AutoreleasePoolMetal autoreleasePool; // "NS::Error" is autoreleased

    ArchiveGroupMetal& group = ((ArchiveGroupMetal*)groups)[i];

    if (group.capturedNum && !group.error[0]) {
        NS::Error* error = nullptr;

        if (!CreateTempFile(group.file.path, nullptr, 0) || !group.serializer->serializeAsArchiveAndFlushToURL(GetFileUrl(group.file.path), &error)) {
            if (group.file.path[0])
                RemoveTempFile(group.file.path);

            SetError(group, "serialization failed", error);
        } else if (!MapAndRemoveTempFile(group.file)) // the serializer put a new file in the path's place
            SetError(group, "the archive could not be read back", nullptr);
    }

    if (group.compiler)
        group.compiler->release();

    if (group.serializer)
        group.serializer->release();

    if (group.archiverFolder != -1)
        RemoveWorkFolder(group.archiverFolder, group.workFolder);
}

PipelineCacheMetal::PipelineCacheMetal(DeviceMetal& device)
    : m_Device(device), m_Archives(device.GetStdAllocator()), m_ArchiveFiles(device.GetStdAllocator()), m_PendingPipelines(device.GetStdAllocator()), m_ConvertedShaders(device.GetStdAllocator()), m_QueriedShaders(device.GetStdAllocator()) {
}

PipelineCacheMetal::~PipelineCacheMetal() {
    for (const PendingPipelineMetal& pendingPipeline : m_PendingPipelines)
        ReleasePendingPipeline(pendingPipeline);

    for (const ArchiveMetal& archive : m_Archives)
        archive.archive->release();

    for (const ArchiveFileMetal& file : m_ArchiveFiles)
        munmap(file.data, file.size); // (the remake's patch: removed when it was mapped)
}

Result PipelineCacheMetal::Create(const PipelineCacheDesc& desc) {
    SweepStaleTempFiles(); // (the remake's patch: the cache's temporary files)

    AutoreleasePoolMetal autoreleasePool; // "NS::Error" is autoreleased

    NS::Error* error = nullptr;

    if (!desc.data || !desc.size)
        return Result::SUCCESS;

    PipelineCacheHeaderMetal header = {};

    if (desc.size < sizeof(header))
        return Result::OUT_OF_DATE;

    memcpy(&header, desc.data, sizeof(header));

    const uint8_t* archives = (const uint8_t*)desc.data + sizeof(header);
    const size_t dataSize = desc.size - sizeof(header);

    if (header.magic != PIPELINE_CACHE_MAGIC || header.version != PIPELINE_CACHE_VERSION || header.archiveSize > dataSize || header.convertedShaderSize != (dataSize - header.archiveSize) || header.hash != HashWords(archives, dataSize))
        return Result::OUT_OF_DATE;

    for (size_t offset = 0; offset < header.archiveSize;) {
        ArchiveEntryMetal entry = {};

        if (header.archiveSize - offset < sizeof(entry))
            return Result::OUT_OF_DATE;

        memcpy(&entry, archives + offset, sizeof(entry));
        offset += sizeof(entry);

        if (!entry.size || entry.size > (header.archiveSize - offset) || entry.group >= entry.groupNum)
            return Result::OUT_OF_DATE;

        offset += entry.size;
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
        ArchiveEntryMetal entry = {};
        memcpy(&entry, archives + offset, sizeof(entry));

        const uint8_t* archiveData = archives + offset + sizeof(entry);
        offset += sizeof(entry) + entry.size;

        ArchiveFileMetal file = {};
        file.group = entry.group;
        file.groupNum = entry.groupNum;

        if (!CreateTempFile(file.path, archiveData, entry.size)) {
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

        m_Archives.push_back({archive, entry.group, entry.groupNum});
        m_ArchiveFiles.push_back(file);
    }

    return Result::SUCCESS;
}

template <typename T, typename Lookup>
T* PipelineCacheMetal::FindPipeline(uint64_t key, Lookup lookup) const {
    for (const ArchiveMetal& archive : m_Archives) {
        if (key % archive.groupNum != archive.group)
            continue;

        NS::Error* lookupError = nullptr;
        T* pipeline = lookup(archive.archive, &lookupError);

        if (pipeline)
            return pipeline;
    }

    return nullptr;
}

void PipelineCacheMetal::AddPendingPipeline(const PendingPipelineMetal& pendingPipeline) {
    ExclusiveScope lock(m_PendingLock);
    m_PendingPipelines.push_back(pendingPipeline);
}

// A capturing compiler doesn't populate the system shader cache, but uses it. Thus misses are compiled once by the device compiler, and captures here
// are usually system shader cache hits. "CaptureDescriptors" is not enough, since "serializeAsArchiveAndFlushToURL" requires "CaptureBinaries".
// Captures stay on this thread, one at a time: they are cheap, and pipelines may be created meanwhile by as many threads as Metal compiles at once.
// Leaves in "pendingPipelines" what failed, returns how many pipelines were given up
uint32_t PipelineCacheMetal::SerializePipelines(Vector<PendingPipelineMetal>& pendingPipelines) const {
    AutoreleasePoolMetal autoreleasePool; // "NS::Error" is autoreleased

    const uint32_t groupNum = pendingPipelines.size() < SERIALIZER_SPLIT_MIN ? 1 : SERIALIZER_NUM;
    ArchiveGroupMetal groups[SERIALIZER_NUM];

    for (const PendingPipelineMetal& pendingPipeline : pendingPipelines)
        groups[pendingPipeline.key % groupNum].pipelineNum++;

    for (uint32_t i = 0; i < groupNum; i++) {
        groups[i].file.group = i;
        groups[i].file.groupNum = groupNum;

        if (groups[i].pipelineNum)
            CreateSerializer(m_Device.GetNativeObject(), groups[i]);
    }

    const int archiverFolder = FindWorkFolders(m_Device, groups, groupNum);
    uint32_t captureFailNum = 0;
    char captureError[256] = {}; // the first one

    for (PendingPipelineMetal& pendingPipeline : pendingPipelines) {
        if (m_Device.IsLost())
            break;

        AutoreleasePoolMetal pipelinePool;

        ArchiveGroupMetal& group = groups[pendingPipeline.key % groupNum];
        NS::Error* error = nullptr;
        NS::Object* pipeline = nullptr;

        if (group.error[0])
            continue;

        if (pendingPipeline.render)
            pipeline = group.compiler->newRenderPipelineState(pendingPipeline.render, nullptr, &error);
        else if (pendingPipeline.linking)
            pipeline = group.compiler->newComputePipelineState(pendingPipeline.compute, pendingPipeline.linking, nullptr, &error);
        else
            pipeline = group.compiler->newComputePipelineState(pendingPipeline.compute, nullptr, &error);

        if (pipeline) {
            pipeline->release();
            pendingPipeline.isCaptured = true;
            group.capturedNum++;
        } else if (!captureFailNum++)
            snprintf(captureError, sizeof(captureError), "%s", error ? error->localizedDescription()->utf8String() : "unknown error");
    }

    // Nothing to serialize on a lost device, the groups are only released
    if (m_Device.IsLost()) {
        for (uint32_t i = 0; i < groupNum; i++)
            groups[i].capturedNum = 0;
    }

    dispatch_apply_f(groupNum, DISPATCH_APPLY_AUTO, groups, SerializeGroup);

    if (archiverFolder != -1)
        close(archiverFolder);

    // Warnings, since the caller gets the result
    if (captureFailNum)
        NRI_REPORT_WARNING(&m_Device, "Pipeline cache: %u of %u pipelines are not captured, the first one: %s", captureFailNum, (uint32_t)pendingPipelines.size(), captureError);

    for (uint32_t i = 0; i < groupNum; i++) {
        if (groups[i].file.data)
            m_ArchiveFiles.push_back(groups[i].file);
        else if (groups[i].error[0])
            NRI_REPORT_WARNING(&m_Device, "Pipeline cache: group %u of %u (%u pipelines) is not serialized: %s", i, groupNum, groups[i].pipelineNum, groups[i].error);
    }

    // Everything fails on a lost device, no pipeline is to blame
    const bool isLost = m_Device.IsLost();
    uint32_t droppedNum = 0;
    size_t failedNum = 0;

    for (PendingPipelineMetal& pendingPipeline : pendingPipelines) {
        const bool isSerialized = pendingPipeline.isCaptured && groups[pendingPipeline.key % groupNum].file.data;
        const bool isDropped = !isSerialized && !isLost && ++pendingPipeline.failNum == PIPELINE_TRY_NUM;
        droppedNum += isDropped;

        if (isSerialized || isDropped)
            ReleasePendingPipeline(pendingPipeline);
        else {
            pendingPipeline.isCaptured = false;
            pendingPipelines[failedNum++] = pendingPipeline;
        }
    }

    pendingPipelines.erase(pendingPipelines.begin() + failedNum, pendingPipelines.end());

    if (droppedNum)
        NRI_REPORT_WARNING(&m_Device, "Pipeline cache: %u pipelines failed %u times and are not cached in this run", droppedNum, PIPELINE_TRY_NUM);

    return droppedNum;
}

// What failed stays pending and fails the call, so the caller keeps its older data and asks again. What was serialized is kept and not done again.
// A pipeline which failed "PIPELINE_TRY_NUM" times is dropped (not cached, the next run compiles it), so a pipeline or a group that always fails can't
// keep the others out of the data. A call which drops something has to succeed, and nobody asks again after a success: it repeats what else failed until
// that is serialized or dropped too, at most "PIPELINE_TRY_NUM - 1" times, since all of it has failed once. Thus "SUCCESS" leaves nothing pending of what
// the call took
Result PipelineCacheMetal::SerializePendingPipelines() const {
    if (m_Device.IsLost())
        return Result::DEVICE_LOST;

    Vector<PendingPipelineMetal> pendingPipelines(m_Device.GetStdAllocator());
    {
        ExclusiveScope lock(m_PendingLock);
        pendingPipelines.swap(m_PendingPipelines);
    }

    uint32_t droppedNum = 0;

    while (!pendingPipelines.empty()) {
        droppedNum += SerializePipelines(pendingPipelines);

        if (!droppedNum || m_Device.IsLost())
            break;
    }

    const bool isDone = pendingPipelines.empty();

    if (!isDone) {
        ExclusiveScope lock(m_PendingLock);
        m_PendingPipelines.insert(m_PendingPipelines.end(), pendingPipelines.begin(), pendingPipelines.end());
    }

    if (m_Device.IsLost())
        return Result::DEVICE_LOST;

    return isDone ? Result::SUCCESS : Result::FAILURE;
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

MTL::ComputePipelineState* PipelineCacheMetal::NewComputePipeline(uint64_t key, const MTL4::ComputePipelineDescriptor* desc, const MTL4::PipelineStageDynamicLinkingDescriptor* linking, bool failOnMiss, NS::Error** error) {
    MTL::ComputePipelineState* pipeline = FindPipeline<MTL::ComputePipelineState>(key, [&](MTL4::Archive* archive, NS::Error** lookupError) {
        return linking ? archive->newComputePipelineState(desc, linking, lookupError) : archive->newComputePipelineState(desc, lookupError);
    });

    if (pipeline || failOnMiss)
        return pipeline;

    MTL4::Compiler* compiler = m_Device.GetCompiler();
    pipeline = linking ? compiler->newComputePipelineState(desc, linking, nullptr, error) : compiler->newComputePipelineState(desc, nullptr, error);

    if (pipeline)
        AddPendingPipeline({nullptr, desc->copy(), linking ? linking->copy() : nullptr, key});

    return pipeline;
}

MTL::RenderPipelineState* PipelineCacheMetal::NewRenderPipeline(uint64_t key, const MTL4::PipelineDescriptor* desc, bool failOnMiss, NS::Error** error) {
    MTL::RenderPipelineState* pipeline = FindPipeline<MTL::RenderPipelineState>(key, [&](MTL4::Archive* archive, NS::Error** lookupError) {
        return archive->newRenderPipelineState(desc, lookupError);
    });

    if (pipeline || failOnMiss)
        return pipeline;

    pipeline = m_Device.GetCompiler()->newRenderPipelineState(desc, nullptr, error);

    if (pipeline)
        AddPendingPipeline({desc->copy(), nullptr, nullptr, key});

    return pipeline;
}

NRI_INLINE Result PipelineCacheMetal::GetData(void* dst, uint64_t& size) const {
    ExclusiveScope lock(m_Lock);

    // The size query settles what the data is, and the copy after it writes exactly that: pipelines and converted shaders added in between wait for the
    // next query, otherwise the copy would outgrow the queried size. A copy without a query before it settles the data itself
    if (!dst || !m_IsQueried) {
        m_IsQueried = false;

        const Result result = SerializePendingPipelines();

        if (result != Result::SUCCESS)
            return result;

        ExclusiveScope convertedShaderLock(m_ConvertedShaderLock);

        m_QueriedShaders.clear();
        m_QueriedShaders.reserve(m_ConvertedShaders.size());

        for (const auto& it : m_ConvertedShaders)
            m_QueriedShaders.push_back({it.first, &it.second});

        m_IsQueried = true;
    }

    PipelineCacheHeaderMetal header = {};
    header.magic = PIPELINE_CACHE_MAGIC;
    header.version = PIPELINE_CACHE_VERSION;

    for (const ArchiveFileMetal& file : m_ArchiveFiles)
        header.archiveSize += sizeof(ArchiveEntryMetal) + file.size; // (the remake's patch: the archive's size from its mapping, its file is gone)

    for (const QueriedShaderMetal& shader : m_QueriedShaders)
        header.convertedShaderSize += sizeof(ConvertedShaderEntryMetal) + shader.container->size();

    const uint64_t payloadSize = header.archiveSize + header.convertedShaderSize;
    const uint64_t dataSize = payloadSize ? sizeof(header) + payloadSize : 0;
    const uint64_t dstSize = size;
    size = dataSize;

    if (!dst)
        return Result::SUCCESS;

    if (dstSize < dataSize)
        return Result::OUT_OF_MEMORY;

    if (dataSize) {
        uint8_t* payload = (uint8_t*)dst + sizeof(header);
        uint8_t* data = payload;

        for (const ArchiveFileMetal& file : m_ArchiveFiles) {
            const ArchiveEntryMetal entry = {file.size, file.group, file.groupNum};
            memcpy(data, &entry, sizeof(entry));
            memcpy(data + sizeof(entry), file.data, file.size); // (the remake's patch: copied from its mapping)
            data += sizeof(entry) + file.size;
        }

        // Converted shaders follow the archives
        for (const QueriedShaderMetal& shader : m_QueriedShaders) {
            const ConvertedShaderEntryMetal entry = {shader.key, shader.container->size()};
            memcpy(data, &entry, sizeof(entry));
            memcpy(data + sizeof(entry), shader.container->data(), shader.container->size());
            data += sizeof(entry) + shader.container->size();
        }

        header.hash = HashWords(payload, (size_t)payloadSize);
        memcpy(dst, &header, sizeof(header));
    }

    m_IsQueried = false;

    return Result::SUCCESS;
}

DeviceMetal& PipelineCacheMetal::GetDevice() const {
    return m_Device;
}

NRI_INLINE void PipelineCacheMetal::SetDebugName(const char* name) {
    // Compilers and serializers live only for a "GetData" call
    NS::String* label = NS::String::alloc()->init(name, NS::UTF8StringEncoding);

    for (const ArchiveMetal& archive : m_Archives)
        archive.archive->setLabel(label);

    label->release();
}
