import CryptoKit
import Darwin
import Foundation
import Synchronization

/// What the user's login shell sets for Hugging Face and Splash's data folder
/// (`Runtime.readShellSettings`), read once the app launches, which every copy of a runtime shares.
final class ShellSettings: Sendable {
    private let store = Mutex<[String: String]>([:])

    var values: [String: String] { store.withLock { $0 } }

    func set(_ values: [String: String]) {
        store.withLock { $0 = values }
    }
}

/// The Splash runtime the app runs: the packaged release tree inside the app bundle, or, for
/// development, the tree `SPLASH_RUNTIME` names (a packaged tree or a source checkout). Its layout
/// and data folders are the ones `install/paths.py` resolves.
struct Runtime: Sendable {
    let root: URL
    /// The settings of the user's login shell the app takes (`takesShellSetting`), once read
    /// (`readShellSettings`).
    let shellSettings = ShellSettings()
    /// The token the user signed in with (`HubAccount`).
    let hubToken = HubToken()

    static func locate() -> Runtime? {
        let candidates = [
            ProcessInfo.processInfo.environment["SPLASH_RUNTIME"].map { URL(filePath: $0) },
            Bundle.main.resourceURL?.appending(path: "splash"),
        ]
        return candidates.compactMap { $0 }
            .first { FileManager.default.fileExists(atPath: $0.appending(path: "install/launcher.py").path) }
            .map(Runtime.init)
    }

    /// Whether this is a packaged tree (`release.json`) rather than a source checkout.
    var packaged: Bool { FileManager.default.fileExists(atPath: root.appending(path: "release.json").path) }

    var python: URL { root.appending(path: packaged ? "python/bin/python3" : ".venv/bin/python") }
    var engine: URL { root.appending(path: packaged ? "engine/splash" : "build/splash") }
    var suggestedModels: URL { root.appending(path: "install/suggested-models.tsv") }
    var generationModels: URL { root.appending(path: "install/generation-models.json") }
    /// The web chat's Markdown, code highlighting and link rules, which the Chat's transcript uses too.
    var markdownScripts: [URL] {
        ["markdown-it-15.0.2.min.js", "highlight-11.12.0.min.js", "markdown-links.js"]
            .map { root.appending(path: "server/chat-assets/\($0)") }
    }

    /// The folder of the models, as `install/paths.py` has it in the environment the app runs the
    /// runtime with (`environment`), so that the app lists them where the runtime installs them:
    /// the one `SPLASH_DATA_DIR` names, else a packaged runtime's Application Support; nil for a
    /// source checkout, which keeps them in its tree.
    private var data: URL? {
        environment["SPLASH_DATA_DIR"].flatMap(Self.dataDirectory)
            ?? (packaged ? URL.applicationSupportDirectory.appending(path: "Splash") : nil)
    }
    /// Where installed models' selection links live.
    var models: URL { data?.appending(path: "models") ?? root.appending(path: "install/models") }
    /// Where `splash serve` keeps its locks and serve records, as `install/paths.py` has it: a
    /// packaged runtime's Application Support, whatever `SPLASH_DATA_DIR` names, so that every
    /// server sees the others' and an upgrade sees them all; a source checkout's tree.
    var locks: URL {
        packaged ? URL.applicationSupportDirectory.appending(path: "Splash/runtime") : root.appending(path: "build/runtime")
    }

    /// The folder `value` of `SPLASH_DATA_DIR` names, as `install/paths.py` reads it: ~ and ~USER
    /// expanded, and absolute; nil for none, and for one the runtime refuses (`dataProblem`).
    static func dataDirectory(_ value: String) -> URL? {
        let path = (value as NSString).expandingTildeInPath
        return path.hasPrefix("/") ? URL(filePath: path, directoryHint: .isDirectory) : nil
    }

    /// Why every program of the runtime refuses to start, as `install/paths.py` refuses: a
    /// `SPLASH_DATA_DIR` that names no absolute path; nil while none does.
    var dataProblem: String? {
        guard let value = environment["SPLASH_DATA_DIR"], !value.isEmpty, Self.dataDirectory(value) == nil
        else { return nil }
        return "SPLASH_DATA_DIR must be an absolute path, not “\(value)”. Set it to one, or leave it out, and open Splash again."
    }

    /// The command line of `splash ARGUMENTS`.
    func command(_ arguments: [String]) -> [String] {
        scriptCommand("install/launcher.py", arguments)
    }

    /// The same for a terminal to type, each word quoted for the shell.
    func commandLine(_ arguments: [String]) -> String {
        command(arguments).map { "'" + $0.replacing("'", with: #"'\''"#) + "'" }.joined(separator: " ")
    }

    /// The command line that downloads and installs `model`, the installer `splash serve` runs
    /// before it serves, reporting download progress as JSON lines; of an image or video model with
    /// what so many `steps` need.
    func installCommand(_ model: String, textOnly: Bool = false, steps: Int? = nil) -> [String] {
        scriptCommand("install/models.py",
                      ["--model", model] + sourceFlags(textOnly) + ["prepare", "--json-progress"]
                          + (steps.map { ["--steps", String($0)] } ?? []))
    }

    func componentCommand(_ kind: ModelComponent, repo: String) -> [String] {
        scriptCommand("install/models.py", ["component", "--kind", kind.rawValue, "--repo", repo])
    }

    /// The same offline helper as the launcher's, to identify new local files before
    /// choosing family-specific options or fetching an adapter.
    func localCommand(_ path: String, settings: ServeSettings) -> [String] {
        scriptCommand("install/local.py", ["--models", models.path] + settings.localFiles
                      + sourceFlags(settings.textOnly) + ["--", path])
    }

    /// The command line that fetches the loop adapter `adapter`, `OWNER/REPO:FOLDER`, into the
    /// Hugging Face cache for a start to serve it offline, reporting download progress as JSON
    /// lines; one the cache holds is taken without asking Hugging Face.
    func loopAdapterCommand(_ adapter: String) -> [String] {
        scriptCommand("install/models.py", ["prepare", "--json-progress", "--loop-adapter", adapter])
    }

    /// The command line of the installer removing `model`, an installed one. Named alone, the model
    /// takes every installation of it, Text only's included (`install/upstream.py` `_selections_of`);
    /// `textOnly` names the one a model installed with Text only alone has (`InstalledModel.textOnly`),
    /// as the model alone names no installation then. The models `parts` go with it, or none does.
    func removeCommand(_ model: String, with parts: [String] = [], textOnly: Bool = false) -> [String] {
        scriptCommand("install/models.py",
                      ["--model", model] + sourceFlags(textOnly) + ["remove"] + parts.flatMap { ["--with", $0] })
    }

    /// Removal unlinks the requested selection last. Hold the link itself, not its assembly:
    /// a missing file, a scan error or a temporarily moved link must not erase the model's choices.
    func trackRemoval(_ model: String, textOnly: Bool) -> (() -> Bool)? {
        let name = textOnly ? ".selections/" + Self.textOnlySelection(model) : model
        let path = models.appending(path: name).path
        let descriptor = open(path, O_SYMLINK | O_EVTONLY | O_CLOEXEC)
        guard descriptor >= 0 else { return nil }
        let link = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        return {
            var info = stat()
            guard fstat(link.fileDescriptor, &info) == 0, info.st_nlink == 0 else { return false }
            // A replacement at the same path is still an installation.
            return lstat(path, &info) != 0 && errno == ENOENT
        }
    }

    private func sourceFlags(_ textOnly: Bool) -> [String] {
        textOnly ? ["--language-only"] : []
    }

    /// Whether `pid` runs this runtime's installer as an app starts it (`installCommand`), for any
    /// model, as the kernel keeps its arguments; `splash serve` runs it with others. Its program is
    /// left out: an interpreter can start another in its place, under the same ID and arguments,
    /// as a framework build of Python does.
    func runsInstaller(_ pid: pid_t) -> Bool {
        guard let arguments = processArguments(pid), let flag = arguments.firstIndex(of: "--model"),
              flag + 1 < arguments.endIndex
        else { return false }
        return arguments.dropFirst()
            == installCommand(arguments[flag + 1], textOnly: arguments.contains("--language-only")).dropFirst()
    }

    /// The command line of the installer of the models the Hugging Face cache holds whole that
    /// Splash serves, without the Hub (`install/cached.py`).
    var cachedInstallCommand: [String] {
        scriptCommand("install/cached.py", ["--models", models.path])
    }

    /// The command line that only brings up to date the records of the installations an earlier
    /// release made, by which the options of each are offered (`install/cached.py --records`),
    /// those of the model `first` before the others'.
    func recordsCommand(first: String?) -> [String] {
        scriptCommand("install/cached.py", ["--models", models.path, "--records"] + (first.map { ["--first", $0] } ?? []))
    }

    /// The command line of the Python `script` in the runtime: isolated from the user's Python
    /// settings and site-packages, unbuffered, and never writing bytecode into the signed bundle.
    private func scriptCommand(_ script: String, _ arguments: [String]) -> [String] {
        [python.path, "-I", "-B", "-u", root.appending(path: script).path] + arguments
    }

    /// The environment of the programs the app runs: `userEnvironment`, kept from the user's
    /// site-packages in the programs Python starts, with the app's own home as their HOME. Run
    /// with -B, the launcher keeps them from writing bytecode.
    ///
    /// A packaged runtime keeps its data in its HOME's Application Support (install/paths.py),
    /// the serve records the app reads among them, and the app reads them in its own home, which
    /// Foundation gives whatever HOME says: the account's. Told it, the runtime writes where the
    /// app reads, whatever HOME the app was opened with (open --env HOME=…). Where the folder
    /// `SPLASH_DATA_DIR` names holds the models instead, the app lists them as this environment
    /// names it too (`data`).
    var environment: [String: String] {
        var environment = userEnvironment
        environment["HOME"] = URL.homeDirectory.path
        // Where the Hugging Face cache and Splash's data folder are, the token and the like, as
        // `splash` in a terminal has them.
        environment.merge(shellSettings.values) { $1 }
        environment["PYTHONNOUSERSITE"] = "1"
        return environment
    }

    /// The settings of the user's login shell an app doesn't get, as `shell` has them started as
    /// a terminal starts it, interactive: the variables `takesShellSetting` names, such as where
    /// the Hugging Face cache is, the token, Splash's data folder and a proxy. They come through a pipe, never a file,
    /// and the shell gives those alone (`shellSettingsCommand`), so that no other variable, a
    /// secret among them, leaves it. None where it gives none within `limit`, which then stops it:
    /// the launch waits for this, and 5 s outlasts an rc file that loads a version manager.
    @MainActor
    static func readShellSettings(_ shell: Shell, environment: [String: String] = ProcessInfo.processInfo.environment,
                                  limit: Duration = .seconds(5)) async -> [String: String] {
        var ends: [Int32] = [-1, -1]
        guard pipe(&ends) == 0 else { return [:] }
        // Neither end goes to another program the app starts; the shell gets the writing end as
        // its output.
        for end in ends { _ = fcntl(end, F_SETFD, FD_CLOEXEC) }
        let output = PipeOutput(ends[0])
        let marker = "SPLASH-SHELL-SETTINGS"
        let script = "printf '\\0\(marker)\\0'; \(shellSettingsCommand); printf '\(marker)\\0'"
        let (ended, end) = AsyncStream<Int32>.makeStream()
        let child = try? ChildProcess(command: [shell.path] + shell.arguments + ["-i", "-l", "-c", script],
                                      environment: environment, output: ends[1], exited: { end.yield($0); end.finish() })
        close(ends[1])
        guard let child else {
            _ = output.finish()
            return [:]
        }
        let timer = Task { @MainActor in
            try await Task.sleep(for: limit)
            child.stop(SIGKILL, killAfter: .zero)
        }
        var status: Int32?
        for await code in ended { status = code }
        timer.cancel()
        let data = output.finish()
        guard status == 0 else { return [:] }
        return shellSettings(in: data, between: marker)
    }

    /// Whether the app takes the login shell's variable `name`: those the Hugging Face tools read,
    /// by their `HF_` and `HUGGINGFACE_` prefixes, the token's older name, where caches go, which
    /// holds the Hugging Face cache unless `HF_HOME` says otherwise, and Splash's data folder, so
    /// that the app's models and locks are those of `splash` in a terminal.
    nonisolated static func takesShellSetting(_ name: String) -> Bool {
        shellSettingPrefixes.contains { name.hasPrefix($0) } || shellSettingNames.contains(name)
    }

    private nonisolated static let shellSettingPrefixes = ["HF_", "HUGGINGFACE_"]
    /// The proxy variables, in either case, reach the downloads too: the Hub's clients take a proxy
    /// from the environment alone.
    private nonisolated static let shellSettingNames = ["HUGGING_FACE_HUB_TOKEN", "XDG_CACHE_HOME", "SPLASH_DATA_DIR"]
        + ["http_proxy", "https_proxy", "all_proxy", "no_proxy"].flatMap { [$0, $0.uppercased()] }

    /// The command the login shell runs to give the variables the app takes, each `NAME=value`
    /// and a NUL: zsh, which every Mac has, picks them by name from the environment the shell
    /// gives it, whatever their values hold, newlines or other bytes.
    nonisolated static var shellSettingsCommand: String {
        let pattern = (shellSettingPrefixes + shellSettingNames.map { $0 + "=" }).joined(separator: "|")
        return #"/bin/zsh -f -c 'print -rN -- ${(M)${(0)"$(/usr/bin/env -0)"}:#("# + pattern + #")*}'"#
    }

    /// The variables the app takes of the NUL-terminated records between two `marker` records,
    /// whatever the shell printed around them.
    nonisolated static func shellSettings(in output: Data, between marker: String) -> [String: String] {
        let records = output.split(separator: 0, omittingEmptySubsequences: false).map { String(decoding: $0, as: UTF8.self) }
        guard let start = records.firstIndex(of: marker),
              let end = records[(start + 1)...].firstIndex(of: marker)
        else { return [:] }
        var settings: [String: String] = [:]
        for record in records[(start + 1)..<end] {
            guard let equals = record.firstIndex(of: "=") else { continue }
            let name = String(record[..<equals])
            if takesShellSetting(name) { settings[name] = String(record[record.index(after: equals)...]) }
        }
        return settings
    }

    /// The app's own environment (an app does not get the shell's), without an API key the server
    /// would require of the app: the drawer's terminals', whose commands are the user's, finding
    /// the user's site-packages as in their terminal.
    var userEnvironment: [String: String] {
        var environment = ProcessInfo.processInfo.environment
        environment.removeValue(forKey: "SPLASH_API_KEY")
        environment.removeValue(forKey: "SPLASH_RUNTIME")
        return environment
    }

    private struct Record: Decodable {
        struct File: Decodable {
            let path: String
            let bytes: Int64
            let mtime_ns: Int?

            /// Match the identity install/assembly.py checks before reusing a digest.
            var current: Bool {
                var info = stat()
                return stat(path, &info) == 0 && info.st_size == bytes
                    && mtime_ns == info.st_mtimespec.tv_sec * 1_000_000_000 + info.st_mtimespec.tv_nsec
            }
        }
        struct Sources: Decodable {
            struct Source: Decodable { let repo: String? }
            let draft: Source?
        }
        let model: String
        let family: String?
        let files: [String: File]
        let sources: Sources?
        let visionFormat: String?
        let visionUnavailable: String?
        let quantizableWeights: Bool?
        let reasoning: ModelReasoning?

        enum CodingKeys: String, CodingKey {
            case model, family, files, sources, visionFormat = "vision_format", visionUnavailable = "vision_unavailable"
            case quantizableWeights = "quantizable_weights", reasoning
        }
    }

    private func assembly(_ link: URL) -> Record? {
        guard let data = try? Data(contentsOf: link.appending(path: "model.json")) else { return nil }
        return try? JSONDecoder().decode(Record.self, from: data)
    }

    /// The models installed here: each selection link's assembly record names its model and its
    /// family; the model is on this Mac while every file the record names is, its links followed
    /// (as `present` in `install/cached.py` has it): a model whose files were deleted, as from the
    /// Hugging Face cache, is not listed, and installs again once the cache holds it again or it is
    /// downloaded again. A model installed with Text only alone, as the app downloads one with it on
    /// (`installCommand`), is listed by the selection link of that option's hash
    /// (`textOnlySelection`): a GGUF without a vision projector of a family with a vision tower
    /// installs no other way. A selection with other options than the app's is not listed.
    func installedModels() -> [InstalledModel] {
        let manager = FileManager.default
        let installed = { (link: URL) -> InstalledModel? in
            guard let record = assembly(link),
                  record.files.values.allSatisfy({ manager.fileExists(atPath: $0.path) })
            else { return nil }
            // An assembly can link one file under two names (a checkpoint's vision tower).
            let files = Dictionary(record.files.values.map { ($0.path, $0.bytes) }) { first, _ in first }
            return InstalledModel(id: record.model, bytes: files.values.reduce(0, +), family: record.family,
                                  draft: record.sources?.draft?.repo,
                                  towerless: record.visionFormat == "none" && record.visionUnavailable == nil,
                                  quantizableWeights: record.quantizableWeights, reasoning: record.reasoning,
                                  steps: Set(record.files.keys.compactMap { path in
                                      path.wholeMatch(of: /adapter_(\d+)\/.*/).flatMap { Int($0.1) }
                                  }))
        }
        let owners = (try? manager.contentsOfDirectory(at: models, includingPropertiesForKeys: nil)) ?? []
        let named = owners.filter { !$0.lastPathComponent.hasPrefix(".") }
            .flatMap { (try? manager.contentsOfDirectory(at: $0, includingPropertiesForKeys: nil)) ?? [] }
            .compactMap(installed)
        let selections = (try? manager.contentsOfDirectory(at: models.appending(path: ".selections"),
                                                           includingPropertiesForKeys: nil)) ?? []
        let textOnly = selections.compactMap { link -> InstalledModel? in
            guard var model = installed(link), !model.local, link.lastPathComponent == Self.textOnlySelection(model.id)
            else { return nil }
            model.textOnly = true
            return model
        }
        let listed = named.map { model in
            var model = model
            model.textOnlyDraft = textOnly.first { $0.id == model.id }?.draft
            return model
        }
        return (listed + textOnly.filter { model in !named.contains { $0.id == model.id } }).sorted { $0.id < $1.id }
    }

    /// The name of the selection link `install/models.py` gives `model` with Text only alone
    /// (`--language-only`, `selection_link`): the SHA-256 of its options' compact JSON. A model ID
    /// holds nothing JSON escapes.
    static func textOnlySelection(_ model: String) -> String {
        SHA256.hash(data: Data(#"["\#(model)",null,true,null]"#.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    /// Resolve only the parent, as a GGUF's own name can be a link to a cache blob.
    /// Foundation shortens /private/var to /var, whereas install/local.py keeps the real path.
    static func localPath(_ path: String) -> String {
        let url = URL(filePath: path)
        guard let parent = realpath(url.deletingLastPathComponent().path, nil) else { return path }
        defer { free(parent) }
        return (String(cString: parent) as NSString).appendingPathComponent(url.lastPathComponent)
    }

    /// Match install/models.py local_selection_link, including Python's ASCII escapes.
    func localSelection(_ path: String, settings: ServeSettings) -> URL {
        func quoted(_ path: String?) -> String {
            guard let path else { return "null" }
            let encoder = JSONEncoder()
            encoder.outputFormatting = .withoutEscapingSlashes
            let json = String(decoding: try! encoder.encode(Self.localPath(path)), as: UTF8.self)
            return json.utf16.map { $0 < 127 ? String(UnicodeScalar($0)!) : String(format: "\\u%04x", $0) }.joined()
        }
        let adapter = settings.lora.map { #","lora":\#(quoted($0))"# } ?? ""
        let json = #"{"target":\#(quoted(path)),"draft":\#(quoted(settings.draft)),"mmproj":\#(quoted(settings.passedProjector)),"language_only":\#(settings.textOnly)\#(adapter)}"#
        let key = SHA256.hash(data: Data(json.utf8)).map { String(format: "%02x", $0) }.joined()
        return models.appending(path: ".selections/\(key)")
    }

    /// A different draft, projector, LoRA or text-only setting can have its own preparation under
    /// the same target path. A replaced file must not inherit the previous model's options.
    func preparedLocal(_ path: String, settings: ServeSettings) -> InstalledModel? {
        guard let record = assembly(localSelection(path, settings: settings)),
              record.model == Self.localPath(path), !record.files.isEmpty,
              record.files.values.allSatisfy(\.current) else { return nil }
        return InstalledModel(id: path, family: record.family, quantizableWeights: record.quantizableWeights,
                              reasoning: record.reasoning)
    }

    /// What each model family makes of the launch options, by its name, as `install/families.py`
    /// reports it on its last line; empty where it fails, or runs past 30 s.
    @MainActor
    func families() async -> [String: ModelFamily] {
        let output = FileManager.default.temporaryDirectory.appending(path: "splash-families-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: output) }
        guard await ChildProcess.run(scriptCommand("install/families.py", []), environment: environment, log: output,
                                     timeout: .seconds(30)) == 0,
              let said = try? String(contentsOf: output, encoding: .utf8),
              let report = said.split(whereSeparator: \.isNewline).last
        else { return [:] }
        return (try? JSONDecoder().decode([String: ModelFamily].self, from: Data(report.utf8))) ?? [:]
    }

    /// The process holding `port`'s lock, as it records itself there; nil while none holds it. The
    /// probe takes the lock shared without waiting, which only a holder refuses.
    func serveLockHolder(port: Int) -> pid_t? {
        let lock = locks.appending(path: "serve-\(port).lock")
        let descriptor = open(lock.path, O_RDONLY | O_CLOEXEC)
        guard descriptor >= 0 else { return nil }
        defer { close(descriptor) }
        guard flock(descriptor, LOCK_SH | LOCK_NB) != 0 else {
            flock(descriptor, LOCK_UN)
            return nil
        }
        struct Owner: Decodable { let pid: Int32 }
        guard errno == EWOULDBLOCK, let data = try? Data(contentsOf: lock) else { return nil }
        return (try? JSONDecoder().decode(Owner.self, from: data))?.pid
    }

    /// What the launcher serving `port`, or the server it runs as, last wrote of its start, its
    /// engine's relaunch or its stop (`server/serve_record.py`), beside the port's lock; nil before
    /// one has.
    func serveRecord(port: Int) -> ServeRecord? {
        guard let data = try? Data(contentsOf: locks.appending(path: "serve-\(port).json")) else { return nil }
        return try? JSONDecoder().decode(ServeRecord.self, from: data)
    }

    /// Why this Mac cannot run Splash, as the engine's own check says, which the launcher repeats
    /// before every start; nil where the check passes or gives no reason: it does not start, runs
    /// past 30 s, or fails saying nothing.
    @MainActor
    func unsupportedReason() async -> String? {
        let output = FileManager.default.temporaryDirectory.appending(path: "splash-device-check-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: output) }
        guard let status = await ChildProcess.run([engine.path, "device-check"], environment: environment, log: output,
                                                   timeout: .seconds(30)),
              status != 0, let said = try? String(contentsOf: output, encoding: .utf8)
        else { return nil }
        let reason = said.trimmingCharacters(in: .whitespacesAndNewlines).replacing(#/^error: /#, with: "")
        return reason.isEmpty ? nil : reason
    }
}

/// A pipe's reading end, read as data comes, on a queue of its own, so that its writer never
/// waits on a full pipe.
private final class PipeOutput: @unchecked Sendable {
    private let descriptor: Int32
    private let queue = DispatchQueue(label: "PipeOutput")
    private let source: DispatchSourceRead
    /// What came, on the queue alone.
    private var data = Data()

    init(_ descriptor: Int32) {
        self.descriptor = descriptor
        _ = fcntl(descriptor, F_SETFL, O_NONBLOCK)
        source = DispatchSource.makeReadSource(fileDescriptor: descriptor, queue: queue)
        source.setEventHandler { [weak self] in self?.read() }
        source.setCancelHandler { close(descriptor) }
        source.resume()
    }

    /// What came, once the writer has ended, and the pipe closed: read as far as it holds data
    /// rather than to its end, which a program the writer left running can hold off.
    func finish() -> Data {
        queue.sync {
            read()
            source.cancel()
            return data
        }
    }

    private func read() {
        var buffer = [UInt8](repeating: 0, count: 1 << 16)
        while !source.isCancelled {
            let count = Darwin.read(descriptor, &buffer, buffer.count)
            // At its end, which every writer has closed, it is read no more: the source would go
            // on firing.
            if count == 0 { source.cancel() }
            guard count > 0 else { return }
            data.append(contentsOf: buffer[..<count])
        }
    }
}

/// What a launcher writes of its start, as itself or as the server it runs as: the process, the
/// phase it is at, while warming how far the warm-up is, and, for a server that ended on a
/// failure, at its start or once ready, why: the class of the failure, with what it needed against
/// what it had for a shortfall, and its message.
struct ServeRecord: Decodable, Equatable {
    /// Starting; loading the model's weights; running the model once (warming); answering; once
    /// it answered, starting a failed engine again (recovering), then answering again; or failed.
    enum Phase: String, Decodable {
        case starting, loading, warming, ready, recovering, failed
        /// A phase this app has no name for, as a later server may write: no news of the server,
        /// in a record whose process and failure still read.
        case unknown

        init(from decoder: Decoder) throws {
            self = Phase(rawValue: try decoder.singleValueContainer().decode(String.self)) ?? .unknown
        }

        /// Whether the server's start has ended with it answering: its engine serves, or failed
        /// since and is being started again, which its status goes on to tell.
        var started: Bool { self == .ready || self == .recovering }
    }

    /// The steps of the engine's warm-up done, of all, as it begins and as each step ends: a step
    /// is one of the commands it runs, not a share of its time.
    struct Warmup: Decodable, Equatable {
        let steps_done: Int
        let steps: Int
    }

    struct Failure: Decodable, Equatable {
        /// The class of the failure: a `StartFailureKind` name, lowercased, which the engine, the
        /// launcher or the server writes, or the frontend's own "port", "upgrade", "install" or
        /// "stopped" (`server/serve_record.py`).
        let kind: String
        let message: String
        /// What bounds a memory or context shortfall: "device_memory", "max_memory" or "disk".
        let bound: String?
        let required_bytes: Int64?
        let budget_bytes: Int64?
        let plan_context_tokens: Int?
    }

    let pid: Int32
    let phase: Phase
    let warmup: Warmup?
    let failure: Failure?
}

struct InstalledModel: Identifiable, Hashable, Sendable {
    /// Its Hugging Face ID, or the path of model files on this Mac.
    let id: String
    /// What its files take on disk, shared with any other installation of the same files; nil for
    /// model files on this Mac that are missing.
    var bytes: Int64?
    /// Whether model files on this Mac are no longer where they were added from.
    var missing = false
    /// Its family, as its assembly record names it; nil for model files on this Mac not prepared yet.
    var family: String?
    /// The repository of its draft, as its assembly record names it: of a draft its family named
    /// before its own, an installation that a check for updates gives the family's
    /// (`AppState.awaitingDraft`); nil for model files on this Mac.
    var draft: String?
    /// The draft of its installation with Text only alone where one is beside this one, as `draft`:
    /// the installation a start with that option on serves (`textOnlySelection`).
    var textOnlyDraft: String?
    /// Whether it is installed with Text only alone (`Runtime.installedModels`): what removes it names
    /// that option.
    var textOnly = false
    /// Whether its record names no vision tower, nor why its repository has none Splash serves
    /// (`vision_format`, `vision_unavailable`): of a family that serves images, an installation
    /// that a check for updates gives its tower (`AppState.awaitingVision`).
    var towerless = false
    /// Whether Weights set to Auto loads any of its weights otherwise than as its files store them
    /// (its record's `quantizable_weights`); nil for one no start of 1.7.4 has assembled yet, for one
    /// the engine could not say it of, and for model files on this Mac not prepared.
    var quantizableWeights: Bool?
    /// What its own chat template makes of the reasoning efforts (its record's `reasoning`); nil
    /// where its record doesn't say, as `quantizableWeights` is.
    var reasoning: ModelReasoning?
    /// The numbers of steps that it has an adapter for, of an image or video model (`SpeedAdapter`
    /// in `install/generation_models.py`).
    var steps: Set<Int> = []

    /// Whether it is model files on this Mac that are a GGUF file, or a folder holding one besides
    /// a projector, as they were measured; the vision projector they may be given is a GGUF's.
    var gguf = false

    /// Whether it is model files on this Mac rather than a model Splash installed.
    var local: Bool { id.hasPrefix("/") }

    /// The model files at `path`, a GGUF file or a folder, measured.
    static func local(_ path: String) -> InstalledModel {
        let url = URL(filePath: path).resolvingSymlinksInPath()
        guard let kind = try? url.resourceValues(forKeys: [.isDirectoryKey]) else { return InstalledModel(id: path, missing: true) }
        let files = kind.isDirectory == true
            ? (FileManager.default.enumerator(at: url, includingPropertiesForKeys: nil)?.allObjects as? [URL]) ?? []
            : [url]
        let bytes = files.reduce(Int64(0)) { total, file in
            total + Int64((try? file.resolvingSymlinksInPath().resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        }
        var model = InstalledModel(id: path, bytes: bytes)
        model.gguf = files.contains {
            $0.pathExtension.lowercased() == "gguf" && !$0.lastPathComponent.localizedCaseInsensitiveContains("mmproj")
        }
        return model
    }
}
