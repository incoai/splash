import Foundation

/// What the Hugging Face cache has for the image and video models, as last looked at
/// (`AppState.refresh`).
struct GenerationCache: Equatable {
    /// Those of their files it holds, of a model that is not installed too, as one whose download
    /// was stopped or one that another tool downloaded.
    var files: Set<GenerationFile> = []
    /// The bytes its disk has for a download.
    var room = Int64.max

    /// The bytes that downloading `wanted`, a model's files, takes: those of them that are not
    /// here.
    func missing(of wanted: Set<GenerationFile>) -> Int64 { wanted.subtracting(files).bytes }
}

extension Runtime {
    /// The folder of the Hugging Face cache, as its library finds it in the environment the
    /// installer runs with (`environment`).
    var huggingFaceCache: URL {
        let environment = environment
        let named = { (name: String) in
            environment[name].map { URL(filePath: ($0 as NSString).expandingTildeInPath, directoryHint: .isDirectory) }
        }
        let caches = named("XDG_CACHE_HOME") ?? URL.homeDirectory.appending(path: ".cache")
        return named("HF_HUB_CACHE") ?? named("HUGGINGFACE_HUB_CACHE")
            ?? (named("HF_HOME") ?? caches.appending(path: "huggingface")).appending(path: "hub")
    }

    /// Looks at what the Hugging Face cache has for the models of `catalog`, and the bytes `free`
    /// on its volume. It has a file under its name in a snapshot of any commit, as another tool may
    /// have downloaded it at a later one. A partial file of a download that was stopped is room, by
    /// the name the Hugging Face library gives it, `BLOB.RANDOM.incomplete`: the next download
    /// removes those before it looks for its own (`remove_abandoned_downloads` in
    /// `install/hub.py`).
    func generationCache(of catalog: GenerationCatalog, free: (URL) -> Int64) -> GenerationCache {
        let cache = huggingFaceCache
        let content = { (folder: URL) in
            (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        }
        let files = Set(catalog.models.flatMap { [$0.files] + $0.later.values }.joined()).filter { file in
            content(cache.appending(path: "\(file.folder)/snapshots")).contains { snapshot in
                // A link to the file's bytes.
                let held = snapshot.appending(path: file.name).resolvingSymlinksInPath()
                return (try? held.resourceValues(forKeys: [.fileSizeKey]).fileSize).map(Int64.init) == file.bytes
            }
        }
        let partial = content(cache).filter { $0.lastPathComponent.hasPrefix("models--") }
            .flatMap { content($0.appending(path: "blobs")) }
            .filter { $0.pathExtension == "incomplete" && !$0.deletingPathExtension().pathExtension.isEmpty }
            .compactMap { try? $0.resourceValues(forKeys: [.totalFileAllocatedSizeKey]).totalFileAllocatedSize }
        return GenerationCache(files: files, room: free(cache) + partial.reduce(0) { $0 + Int64($1) })
    }
}

extension URL {
    /// The bytes the volume of this folder, or of the nearest one over it that is there, has for a
    /// download the user asked for, as the installer counts them before it (`_available_bytes` in
    /// `install/hub.py`): those Finder shows, with what macOS frees as it is needed, or the file
    /// system's own where they are more, as on a volume Finder does not show.
    var freeSpace: Int64 {
        var folder = self
        while !FileManager.default.fileExists(atPath: folder.path), folder.path != "/" { folder.deleteLastPathComponent() }
        let values = try? folder.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey,
                                                          .volumeAvailableCapacityKey])
        return max(values?.volumeAvailableCapacityForImportantUsage ?? 0, Int64(values?.volumeAvailableCapacity ?? 0))
    }
}
