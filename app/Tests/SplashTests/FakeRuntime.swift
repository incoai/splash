import Foundation
import Testing

@testable import Splash

/// A runtime of a test's own, in a temporary folder, whose launcher is a Python script of Fakes/
/// that the system's Python runs, and a loopback port nothing serves, for the script to serve on.
struct FakeRuntime {
    let root: URL
    let port: Int

    init(_ name: String, launcher fake: String) throws {
        Runtime.keepTestsData()
        let script = try #require(Bundle.module.url(forResource: fake, withExtension: "py", subdirectory: "Fakes"))
        let root = FileManager.default.temporaryDirectory.appending(path: "\(name)-\(UUID().uuidString)")
        let manager = FileManager.default
        for folder in ["install", ".venv/bin", "chats"] {
            try manager.createDirectory(at: root.appending(path: folder), withIntermediateDirectories: true)
        }
        // /usr/bin/python3 can be Apple's launcher; resolve the real interpreter before linking
        // it under the name `python`, which the launcher otherwise tries to find on PATH.
        let resolver = Process()
        resolver.executableURL = URL(filePath: "/usr/bin/python3")
        resolver.arguments = ["-c", "import sys; print(sys.executable)"]
        let output = Pipe()
        resolver.standardOutput = output
        try resolver.run()
        let executable = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        resolver.waitUntilExit()
        try #require(resolver.terminationStatus == 0 && !executable.isEmpty)
        try manager.createSymbolicLink(at: root.appending(path: ".venv/bin/python"), withDestinationURL: URL(filePath: executable))
        try manager.copyItem(at: script, to: root.appending(path: "install/launcher.py"))
        // What the launchers share, which each runs from beside itself.
        let shared = try #require(Bundle.module.url(forResource: "app_bound", withExtension: "py", subdirectory: "Fakes"))
        try manager.copyItem(at: shared, to: root.appending(path: "install/app_bound.py"))
        try manager.copyItem(at: Showcase.runtime.generationModels, to: Runtime(root: root).generationModels)
        self.root = root
        port = freePort()
    }

    /// Lists `model` as installed, of `family` where one is given: an assembly record of no files,
    /// or, given `bytes`, of one that takes them, the launcher's, by the name `path`.
    func install(_ model: String, family: String? = nil, bytes: Int64? = nil, path: String = "target") throws {
        let link = Runtime(root: root).models.appending(path: model)
        try FileManager.default.createDirectory(at: link, withIntermediateDirectories: true)
        let family = family.map { #", "family": "\#($0)""# } ?? ""
        let launcher = root.appending(path: "install/launcher.py").path(percentEncoded: false)
        let files = bytes.map { #"{"\#(path)": {"path": "\#(launcher)", "bytes": \#($0)}}"# } ?? "{}"
        try #"{"model": "\#(model)"\#(family), "files": \#(files)}"#.write(to: link.appending(path: "model.json"), atomically: true, encoding: .utf8)
    }

    /// Lists `model`, an image or video model, as installed, with what so many `steps` need, its
    /// files in the Hugging Face cache.
    func install(_ model: GenerationModel, in steps: Int? = nil) throws {
        let files = model.files.union(steps.flatMap { model.later[$0] } ?? [])
        try install(model.id, family: model.family, bytes: files.bytes,
                    path: steps.map { "adapter_\($0)/model.safetensors" } ?? "target")
        try cache(files)
    }

    /// Puts `files` in the Hugging Face cache, as long as they are, or some bytes `less`, and of
    /// nothing, which takes no room.
    func cache(_ files: some Sequence<GenerationFile>, less: Int64 = 0) throws {
        for file in files {
            let path = cache.appending(path: "\(file.folder)/snapshots/commit/\(file.name)")
            try FileManager.default.createDirectory(at: path.deletingLastPathComponent(), withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: path.path, contents: nil)
            let handle = try FileHandle(forWritingTo: path)
            try handle.truncate(atOffset: UInt64(file.bytes - less))
            try handle.close()
        }
    }

    /// Has the installer refuse every download as the Hub does with `status`, that of a gated
    /// repository but where `page` is nil (`failure_details` in `install/hub.py`), and tell in
    /// `tokens` which token it had.
    func refuseDownloads(_ status: Int = 401, signedIn: Bool = false, page: String? = Self.page) throws {
        try """
        import json, os, pathlib, sys
        with open(pathlib.Path(__file__).parents[1] / "tokens", "a") as tokens:
            print(os.environ.get("HF_TOKEN"), file=tokens)
        event = {"event": "error", "kind": "\(page == nil ? "auth" : "gated")", "message": "refused", "status": \(status)}
        event["signed_in"] = \(signedIn ? "True" : "False")
        event["page"] = \(page.map { "\"\($0)\"" } ?? "None")
        print(json.dumps(event))
        sys.exit(1)
        """.write(to: root.appending(path: "install/models.py"), atomically: true, encoding: .utf8)
    }

    static let page = "https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy"

    /// The folders of the chats of `state` and of its Hugging Face cache.
    var chats: URL { root.appending(path: "chats") }
    var cache: URL { root.appending(path: "cache") }

    /// An app's state on this runtime, its logs and defaults in the runtime's folder, its API key in
    /// a Keychain in memory (`Keychain.forTests`), and a Hugging Face cache of its own, on a disk
    /// with room for every model.
    @MainActor func state(keychain: Keychain = .forTests()) -> AppState {
        let runtime = Runtime(root: root), cache = cache
        runtime.shellSettings.set(["HF_HUB_CACHE": cache.path])
        let state = AppState(runtime: runtime, folders: .init(logs: root, chats: chats), keychain: keychain,
                             defaults: .kept(in: root), shell: { .bare(cache: cache) })
        state.freeSpace = { _ in 1_000_000_000_000 }
        return state
    }
}
