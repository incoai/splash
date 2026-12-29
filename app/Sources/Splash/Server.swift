import Darwin
import Foundation
import Observation

/// The one `splash serve` this app runs.
@MainActor @Observable
final class Server {
    enum Phase: Equatable {
        case stopped, starting, ready, stopping
        case failed(String)
    }

    /// What could let a failed start succeed (`remedy`).
    enum Remedy: Equatable {
        /// As `--max-memory` takes it; nil for Auto.
        case memoryLimit(String?)
        case autoContext
        /// Local model files without the projector or draft chosen for them; each says whether it was passed.
        case without(projector: Bool, draft: Bool)
        /// Local model files no start can serve.
        case removeFromList

        var title: String {
            switch self {
            case .memoryLimit(let limit?): "Start with \(limit.dropLast()) GB"
            case .memoryLimit(nil): "Start Without a Limit"
            case .autoContext: "Start with Auto Context"
            case .without(projector: true, draft: true): "Start Without Projector and Draft"
            case .without(projector: true, draft: false): "Start Without Projector"
            case .without(projector: false, _): "Start Without Draft"
            case .removeFromList: "Remove from List"
            }
        }
    }

    /// The steps of a start, from the serve record; `adapter` comes before the server runs.
    enum Step: String {
        case adapter = "Getting the Loop adapter"
        case starting = "Starting"
        case loading = "Loading weights"
        case warming = "Warming up"

        var note: String? {
            switch self {
            case .adapter: "The first start with Loop downloads its adapter from Hugging Face, 24 MB."
            case .warming: "A model's first start after an install or an update prepares the GPU and can take a couple of minutes."
            case .starting, .loading: nil
            }
        }

        /// Nil once the start has ended.
        init?(_ phase: ServeRecord.Phase) {
            switch phase {
            case .starting: self = .starting
            case .loading: self = .loading
            case .warming: self = .warming
            case .ready, .recovering, .failed, .unknown: return nil
            }
        }
    }

    enum Serving: String {
        case running = "Running"
        case sleeping = "Sleeping"
        case recovering = "Recovering…"
    }

    private(set) var phase = Phase.stopped {
        didSet { phaseChanged() }
    }
    @ObservationIgnored var phaseChanged: () -> Void = {}
    private(set) var step = Step.starting
    private(set) var stepSince = Date.now
    private(set) var warmup: ServeRecord.Warmup?
    private(set) var adapterDownload: Installer.Progress?
    var stepPhrase: String {
        if step == .adapter, let adapterDownload {
            return "\(Self.downloadingAdapter) · \(adapterDownload.fraction.formatted(.percent.precision(.fractionLength(0))))"
        }
        guard step == .warming, let warmup else { return "\(step.rawValue)…" }
        return "\(step.rawValue) · \(warmup.steps_done) of \(warmup.steps)"
    }
    /// What VoiceOver announces at each change: the adapter's download once, not at each percent.
    var announcedStep: String {
        step == .adapter && adapterDownload != nil ? Self.downloadingAdapter : stepPhrase
    }
    private static let downloadingAdapter = "Downloading the Loop adapter"
    private(set) var model: String?
    /// The start to make once the model stopping has stopped.
    private var queued: (model: String, settings: ServeSettings)?
    private(set) var settings = ServeSettings()
    private(set) var since = Date.now
    /// Whether the engine has given the weights back while idle.
    private(set) var asleep = false
    private(set) var recovering = false
    private(set) var context: Int?
    /// Why the SSD cache asked for is off, in the engine's words; nil while it is on or set Off.
    private(set) var cacheOff: String?
    /// The bytes a start deleted of SSD caches that earlier versions kept unencrypted, told of once: 0 once dismissed.
    private(set) var plainCacheDeleted: Int64?
    private(set) var lanesCost: LanesCost?
    private(set) var concurrency: Concurrency?
    private(set) var acceptsImages = false
    private(set) var limits: Limits?

    /// What a request may carry (`/v1/models`' `limits`); a PDF's pages count among its images.
    struct Limits: Decodable, Equatable, Sendable {
        /// The largest request body; every server sets this.
        let request_bytes: Int?
        /// Images and PDFs a chat request takes; nil for a transcription server, which takes audio.
        let images: Int?
        let image_bytes: Int?
        let pdf_bytes: Int?
        let pdf_pages: Int?
        /// Seconds of audio one request takes; nil for a chat server.
        var audio_seconds: Double? = nil
    }
    private(set) var reasoning: ModelReasoning?
    private(set) var activity = Activity()
    var serving: Serving { recovering ? .recovering : asleep ? .sleeping : .running }
    var answers: Bool { phase == .ready && !recovering }

    /// What the window shows of the server; a start's step is left out, as it changes words alone.
    struct Stage: Equatable {
        var phase: Phase
        var next: String?
        var model: String?
        var serving: Serving
        var acceptsImages: Bool
        var reasoning: ModelReasoning?
    }

    var stage: Stage {
        Stage(phase: phase, next: next, model: model, serving: serving, acceptsImages: acceptsImages, reasoning: reasoning)
    }

    private(set) var requests: [ServedRequest] = []

    /// The server's work since it started, from `/status`; speeds are in tokens a second.
    struct Activity: Equatable {
        var served = 0
        var running = 0
        var generation: Double?
        var reading: Double?
        var firstToken: Duration?
        var generated = 0
        var read = 0
        var cached = 0
        var memory: Int64?
    }

    /// How long a stop gives the server before its process group is killed: the longest its own stop takes.
    nonisolated static let killAfter = Supervision.stop * 2

    @ObservationIgnored var families: [String: ModelFamily] = [:]
    private let runtime: Runtime
    /// Each start's log goes on under those before it.
    let log: URL
    private let killAfter: Duration
    private var child: ChildProcess?
    /// The server started last, as its serve record names it.
    private var pid: pid_t = 0
    /// Stops with SIGTERM: a second Ctrl+C would stop the engine at once.
    let record: ChildRecord
    private var stopRequested = false
    private var watch: Task<Void, Never>?
    /// Whether the server has yet to take the share last set (`share`).
    private var sharing = false

    init(runtime: Runtime, log: URL, defaults: UserDefaults, killAfter: Duration = Server.killAfter) {
        self.runtime = runtime
        self.log = log
        self.killAfter = killAfter
        record = ChildRecord(defaults: defaults, key: Preference.serverPID, stop: SIGTERM, killAfter: killAfter)
    }

    var running: Bool { child != nil || watch != nil }

    /// Whether only the menu bar's icon shows the status, which is then asked less often.
    @ObservationIgnored var unwatched = false

    var next: String? { queued?.model }

    func start(_ model: String, settings: ServeSettings) {
        if child != nil {
            stop()
            queued = (model, settings)
        } else {
            watch?.cancel()
            watch = nil
            launch(model, settings: settings)
        }
    }

    /// SIGINT, on which the server stops its engine, its flush included.
    func stop() {
        queued = nil
        guard running, phase != .stopping else { return }
        watch?.cancel()
        watch = nil
        guard let child else { phase = .stopped; return }
        stopRequested = true
        phase = .stopping
        child.stop(SIGINT, killAfter: killAfter)
    }

    private(set) var remedy: Remedy?

    func dismissFailure() {
        guard case .failed = phase else { return }
        remedy = nil
        phase = .stopped
    }

    func dismissPlainCacheDeleted() { plainCacheDeleted = 0 }

    /// Stops a server that outlived the app that started it; apps before 1.6 recorded only its ID and port.
    func stopLeftover(stopping: () -> Void = {}) async {
        let port = record.defaults.integer(forKey: Preference.olderServerPort)
        await record.stopLeftover(olderApps: { pid in port > 0 && runtime.serveLockHolder(port: port) == pid }, stopping: stopping)
        record.defaults.removeObject(forKey: Preference.olderServerPort)
    }

    private func launch(_ model: String, settings: ServeSettings) {
        self.model = model
        self.settings = settings
        asleep = false
        recovering = false
        context = nil
        cacheOff = nil
        lanesCost = nil
        concurrency = nil
        activity = Activity()
        requests = []
        acceptsImages = false
        limits = nil
        reasoning = nil
        stopRequested = false
        remedy = nil
        let start = beginLog(log, heading: "── Starting \(model), \(Date.now.formatted(date: .abbreviated, time: .standard))")
        if portInUse(settings.port) {
            return refuse(Self.portTaken(settings.port, bySplash: runtime.serveLockHolder(port: settings.port) != nil))
        }
        since = .now
        step = .starting
        stepSince = .now
        warmup = nil
        adapterDownload = nil
        adapterFailure = nil
        phase = .starting
        guard model.hasPrefix("/") else { return fetchAdapter(model, from: start) }
        readLocal(model) { server, prepared in
            if prepared == nil && settings.needsLocalPreparation(server.families.values) {
                return server.prepareLocal(model, from: start)
            }
            server.useLocal(prepared)
            server.fetchAdapter(model, from: start)
        }
    }

    /// Can touch every shard on an external volume; a stop or switch discards the lookup.
    private func readLocal(_ model: String, then: @escaping (Server, InstalledModel?) -> Void) {
        watch = Task { [weak self, runtime, settings] in
            guard !Task.isCancelled else { return }
            let prepared = await Task.detached { runtime.preparedLocal(model, settings: settings) }.value
            guard let self, !Task.isCancelled else { return }
            self.watch = nil
            then(self, prepared)
        }
    }

    /// Runs only when an option needs the selection's record, on local files and the offline cache.
    private func prepareLocal(_ model: String, from start: UInt64) {
        var failure: ServeRecord.Failure?
        do {
            child = try record.start(
                runtime.localCommand(model, settings: settings),
                environment: runtime.environment, log: log, from: start,
                line: { failure = try? JSONDecoder().decode(ServeRecord.Failure.self, from: Data($0.utf8)) },
                exited: { [weak self] status in
                    guard let self, self.finishedChild() else { return }
                    if status != 0, let failure {
                        self.phase = .failed(Self.problem(failure, port: self.settings.port))
                        self.remedy = Self.remedy(for: failure, settings: self.settings, memory: Catalog.memory, local: true)
                        return
                    }
                    // A source checkout may lack its environment, which serve diagnoses.
                    if status == 0 {
                        return self.readLocal(model) { server, prepared in
                            server.useLocal(prepared)
                            server.fetchAdapter(model, from: start)
                        }
                    }
                    self.useLocal(nil)
                    self.fetchAdapter(model, from: start)
                })
        } catch {
            refuse("Splash couldn’t prepare the model: \(error.localizedDescription)")
        }
    }

    private func useLocal(_ prepared: InstalledModel?) {
        let known = prepared?.family.flatMap { families[$0] }
        let family = (known ?? .unknown).weights(quantizable: prepared?.quantizableWeights).thinking(settings.chatTemplate == nil ? prepared?.reasoning : nil)
        settings = settings.usable(by: family)
        settings.takesWeights = family.uses("--weights")
    }

    private func fetchAdapter(_ model: String, from start: UInt64) {
        guard let adapter = settings["--loop-adapter"] else { return serve(model, from: start) }
        // The server starts offline (`--offline`), so the adapter is fetched first.
        step = .adapter
        do {
            child = try record.start(
                runtime.loopAdapterCommand(adapter),
                environment: runtime.environment,
                log: log,
                from: start,
                line: { [weak self] in self?.fetching($0) },
                exited: { [weak self] in self?.fetched($0, model: model, from: start) }
            )
        } catch {
            phase = .failed("Splash couldn’t get the Loop adapter: \(error.localizedDescription)")
        }
    }

    private func serve(_ model: String, from start: UInt64) {
        do {
            // SPLASH_APP_PID: the server stops once this app has ended, a crash included.
            child = try record.start(
                runtime.command(settings.serveArguments(model: model)),
                environment: runtime.environment.merging(settings.environment) { $1 }
                    .merging(["SPLASH_APP_PID": String(getpid())]) { $1 },
                log: log,
                from: start,
                line: { [weak self] in self?.received($0) },
                exited: { [weak self] in self?.exited($0) }
            )
        } catch {
            phase = .failed("Splash couldn’t start it: \(error.localizedDescription)")
            return
        }
        let pid = child!.pid
        self.pid = pid
        watch = Task { [weak self] in await self?.follow(pid) }
    }

    private var adapterFailure: Installer.Failure?

    private func fetching(_ line: String) {
        switch Installer.Event(line: line) {
        case .error(let failure): adapterFailure = failure
        case .download(let progress): adapterDownload = progress
        default: break
        }
    }

    /// False when a switch or stop takes precedence over continuing this start.
    private func finishedChild() -> Bool {
        child = nil
        if let queued {
            self.queued = nil
            launch(queued.model, settings: queued.settings)
        } else if stopRequested {
            phase = .stopped
        } else {
            return true
        }
        return false
    }

    private func fetched(_ status: Int32, model: String, from start: UInt64) {
        guard finishedChild() else { return }
        if status != 0 {
            let reason = adapterFailure.map { Installer.problem($0, model: settings["--loop-adapter"] ?? "") }
            phase = .failed("Splash couldn’t get the Loop adapter. " + (reason ?? "The log has the details."))
        } else {
            step = .starting
            stepSince = .now
            serve(model, from: start)
        }
    }

    private func refuse(_ message: String) {
        appendLog(log, message)
        phase = .failed(message)
    }

    private func received(_ line: String) {
        if phase == .ready, let entry = RequestEntry(line) {
            requests = ServedRequest.taking(entry, at: .now, into: requests)
        }
    }

    private func exited(_ status: Int32) {
        watch?.cancel()
        watch = nil
        guard finishedChild() else { return }
        let record = runtime.serveRecord(port: settings.port)
        // A first start can have written its record before failing the device budget.
        if let model, model.hasPrefix("/"), record?.failure?.bound == "device_memory" {
            return readLocal(model) { server, prepared in
                server.settings.takesWeights = prepared?.quantizableWeights == true
                server.reportExit(record)
            }
        }
        reportExit(record)
    }

    private func reportExit(_ record: ServeRecord?) {
        phase = .failed(Self.exitProblem(record: record, pid: pid, port: settings.port,
                                         holder: runtime.serveLockHolder(port: settings.port),
                                         autoWeights: settings.takesWeights && settings["--weights"] != "auto"))
        remedy = record.flatMap { $0.pid == pid ? $0.failure : nil }
            .flatMap { Self.remedy(for: $0, settings: settings, memory: Catalog.memory, local: model?.hasPrefix("/") == true) }
    }

    /// Why process `pid` ended unasked; another `holder` of the port's lock is another Splash server.
    nonisolated static func exitProblem(record: ServeRecord?, pid: pid_t, port: Int, holder: pid_t?,
                                        autoWeights: Bool = false) -> String {
        if let record, record.pid == pid, let failure = record.failure {
            return problem(failure, port: port, autoWeights: autoWeights)
        }
        if let holder, holder != pid { return portTaken(port, bySplash: true) }
        return "It stopped unexpectedly. The log has the details."
    }

    /// The change of options that would let the failed start start, nil where none can be told; `memory` is in GB.
    nonisolated static func remedy(for failure: ServeRecord.Failure, settings: ServeSettings, memory: Int,
                                   local: Bool = false) -> Remedy? {
        switch (failure.kind, failure.bound) {
        case (let kind, _) where local && (kind == "model" || kind == "install"):
            // A bad adapter or template can also cause a model error, so nothing is discarded.
            guard settings.lora == nil && settings.chatTemplate == nil else { return nil }
            let projector = settings.passedProjector != nil, draft = settings.draft != nil
            return projector || draft ? .without(projector: projector, draft: draft) : .removeFromList
        case ("memory_budget", "max_memory"):
            guard let needed = failure.required_bytes else { return nil }
            let limit = ServeSettings.memoryLimits(memory: memory).first { Int64($0) << 30 >= needed }
            return .memoryLimit(limit.map { "\($0)G" })
        case ("context_budget", _) where settings["--max-context"] != nil:
            return .autoContext
        default:
            return nil
        }
    }

    nonisolated static func portTaken(_ port: Int, bySplash: Bool = false) -> String {
        (bySplash ? "Another Splash server is using port \(port). Stop it" : "Port \(port) is in use by another app. Quit that app")
            + ", or choose another port in Launch Options › Advanced › Network and Access."
    }

    /// The failure in the words of the launch options; `autoWeights` where Weights: Auto is still an option.
    nonisolated static func problem(_ failure: ServeRecord.Failure, port: Int, autoWeights: Bool = false) -> String {
        switch (failure.kind, failure.bound) {
        case ("memory_budget", "max_memory"):
            return "It needs \(Format.memory(failure.required_bytes ?? 0)) of memory but the memory limit is "
                + "\(Format.memory(failure.budget_bytes ?? 0)). Raise the memory limit in Launch Options."
        case ("memory_budget", "device_memory"):
            return "It needs \(Format.memory(failure.required_bytes ?? 0)) of memory but this Mac can give it "
                + "\(Format.memory(failure.budget_bytes ?? 0)). "
                + (autoWeights ? "Set Weights to Auto in Launch Options › Advanced › Memory to load 16-bit weights in 8 bits, "
                    + "or choose a smaller model." : "Choose a smaller model.")
        case ("context_budget", let bound?):
            let tokens = ContextLength.figure(failure.plan_context_tokens ?? 0)
            switch bound {
            case "max_memory":
                return "Its context fits up to \(tokens) tokens within the memory limit. Choose a shorter context length, or raise the memory limit."
            case "disk":
                return "Its context fits up to \(tokens) tokens in the SSD cache. Choose a shorter context length, or a larger SSD cache."
            default:
                return "Its context fits up to \(tokens) tokens on this Mac. Choose a shorter context length, or Auto."
            }
        case ("host_memory", _):
            return "Other apps are using the memory it needs. Quit some, then start it again."
        case ("command_memory", _):
            return "Another app is using the GPU memory this model needs, such as another Splash server. Quit it, then start again."
        case ("port", _):
            return portTaken(port)
        case ("upgrade", _):
            return "Splash is being updated. Wait for the update to finish, then start it again."
        case ("install", _):
            return "Splash couldn’t prepare its files: \(failure.message)"
        case ("model", _):
            return "Splash can’t serve this model: \(failure.message)"
        case ("internal", _):
            return "It stopped: \(failure.message). The log has the details."
        case ("configuration", _):
            return refusedOption(failure.message) ?? failure.message
        default:
            return failure.message
        }
    }

    /// The launcher's refusal as argparse words it, "argument --FLAG: MESSAGE"; nil for any other message.
    nonisolated static func refusedOption(_ message: String) -> String? {
        guard let refusal = message.wholeMatch(of: /argument (--[a-z0-9-]+): (.+)/),
              let option = LaunchOption.all.first(where: { $0.flag == refusal.1 })
        else { return nil }
        return "\(option.title): \(refusal.2)"
    }

    private func follow(_ pid: pid_t) async {
        var told = false
        while !Task.isCancelled, phase == .starting {
            if let record = runtime.serveRecord(port: settings.port), record.pid == pid {
                // The ready record has none, so the last one stays.
                if let counted = record.warmup, counted != warmup { warmup = counted }
                if let next = Step(record.phase), next != step {
                    step = next
                    stepSince = .now
                } else if record.phase.started {
                    told = await askModel()
                    guard !Task.isCancelled, phase == .starting else { break }
                    // The engine may have failed as the start ended, which the record says before the first status.
                    recovering = record.phase == .recovering
                    phase = .ready
                    break
                }
            }
            try? await Task.sleep(for: .milliseconds(100))
        }
        var asked = ContinuousClock.now - .seconds(10)
        while !Task.isCancelled, phase == .ready {
            if !unwatched || ContinuousClock.now - asked >= .seconds(10) {
                asked = .now
                if !told { told = await askModel() }
                await askStatus()
            }
            try? await Task.sleep(for: .seconds(2))
        }
    }

    /// Sets `--gpu-share` without a restart, nil for all of the GPU; sent again after each status until the server takes it.
    func share(_ percent: String?) {
        settings["--gpu-share"] = percent
        sharing = true
        sendShare()
    }

    private func sendShare() {
        guard sharing, answers else { return }
        let percent = settings["--gpu-share"]
        var request = settings.request("v1/gpu-share")
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try? JSONEncoder().encode(["percent": percent.flatMap(Int.init) ?? 100])
        Task { [request] in
            let answer = try? await URLSession.shared.data(for: request).1 as? HTTPURLResponse
            // 202: the engine has it, and takes it as its command ends.
            if [200, 202].contains(answer?.statusCode), percent == settings["--gpu-share"] { sharing = false }
        }
    }

    private func askStatus() async {
        guard let report = await status(), phase == .ready else { return }
        asleep = report.asleep
        recovering = report.recovering
        activity = report.activity
        requests = ServedRequest.taking(report.live, taken: report.taken, into: requests)
        // A relaunched engine may serve less context than the first did.
        if let served = report.context { context = served }
        cacheOff = report.cacheOff
        plainCacheDeleted = plainCacheDeleted ?? report.plainCacheDeleted
        lanesCost = report.lanesCost
        concurrency = report.concurrency
        sendShare()
    }

    /// The context served at the concurrency limit, and what the default four lanes would leave.
    struct LanesCost: Equatable {
        var lanes: Int
        var context: Int
        var defaultContext: Int
    }

    /// How many requests with a typical context memory runs at once, of the concurrency limit.
    struct Concurrency: Equatable {
        struct Typical: Equatable {
            var context: Int
            var requests: Int
        }

        var lanes: Int
        var typical: [Typical]
    }

    struct Report: Equatable {
        var activity: Activity
        var asleep: Bool
        var recovering = false
        var context: Int?
        var cacheOff: String?
        var plainCacheDeleted: Int64?
        var lanesCost: LanesCost?
        var concurrency: Concurrency?
        var live: [LiveRequest] = []
        /// When `live` was so: the time asked less the snapshot's age (`status_age_ms`); nil where none are listed.
        var taken: Date?
    }

    nonisolated static func report(_ data: Data, at now: Date = .now) -> Report? {
        guard let status = try? JSONDecoder().decode(Status.self, from: data) else { return nil }
        let metrics = status.metrics
        let taken = now.addingTimeInterval(-(status.transport?.status_age_ms ?? 0) / 1000)
        return Report(
            activity: Activity(
                served: status.requests?.completed ?? 0,
                running: status.active_requests?.count ?? 0,
                generation: metrics?.decode_tokens_per_second.flatMap { $0 > 0 ? $0 : nil },
                reading: metrics?.prefill_tokens_per_second.flatMap { $0 > 0 ? $0 : nil },
                firstToken: metrics?.ttft_ms?.p50.flatMap { $0 > 0 ? .milliseconds($0) : nil },
                generated: metrics?.decode_output_tokens ?? 0,
                read: metrics?.prefill_input_tokens ?? 0,
                cached: status.cache?.reused_tokens ?? 0,
                memory: status.memory_actual?.current_bytes
            ),
            asleep: status.weights?.released ?? false,
            recovering: status.transport?.recovering ?? false,
            context: status.capabilities?.max_context_tokens,
            cacheOff: status.disk?.off_reason,
            plainCacheDeleted: status.disk?.plain_deleted_bytes,
            lanesCost: status.memory_plan?.budget.flatMap { budget in
                guard let lanes = budget.maximum_batch_width, let more = budget.default_lanes_context_tokens,
                      more > 0, let context = status.capabilities?.max_context_tokens else { return nil }
                return LanesCost(lanes: lanes, context: context, defaultContext: more)
            },
            concurrency: status.memory_plan?.budget.flatMap { budget in
                guard let lanes = budget.maximum_batch_width, let typical = budget.typical_requests,
                      typical.contains(where: { $0.requests < lanes }) else { return nil }
                return Concurrency(lanes: lanes,
                                   typical: typical.map { Concurrency.Typical(context: $0.context_tokens, requests: $0.requests) })
            },
            // Without the engine's id no later line or status could be matched to it.
            live: (status.active_requests ?? []).compactMap { request in
                request.id.map { id in
                    LiveRequest(id: id, time: LiveRequest.time(of: taken.addingTimeInterval(-(request.age_ms ?? 0) / 1000)),
                                input: request.prompt_tokens ?? 0,
                                stage: LiveRequest.stage(phase: request.phase, read: request.prompt_processed ?? 0,
                                                         written: request.generated_tokens ?? 0))
                }
            },
            taken: status.active_requests == nil ? nil : taken
        )
    }

    private struct Status: Decodable {
        struct Capabilities: Decodable { let max_context_tokens: Int? }
        struct Weights: Decodable { let released: Bool? }
        struct Transport: Decodable {
            let recovering: Bool?
            /// The age of the snapshot it answered from; none where the engine answered then.
            let status_age_ms: Double?
        }
        struct Requests: Decodable { let completed: Int? }
        struct Request: Decodable {
            let id: Int?
            let phase: String?
            let prompt_tokens: Int?
            let prompt_processed: Int?
            let generated_tokens: Int?
            let age_ms: Double?
        }
        struct Metrics: Decodable {
            struct Percentiles: Decodable { let p50: Double? }
            let decode_tokens_per_second: Double?
            let prefill_tokens_per_second: Double?
            let ttft_ms: Percentiles?
            let decode_output_tokens: Int?
            let prefill_input_tokens: Int?
        }
        struct Cache: Decodable { let reused_tokens: Int? }
        struct Memory: Decodable { let current_bytes: Int64? }
        struct Disk: Decodable {
            let off_reason: String?
            let plain_deleted_bytes: Int64?
        }
        struct MemoryPlan: Decodable {
            struct Budget: Decodable {
                struct Typical: Decodable {
                    let context_tokens: Int
                    let requests: Int
                }

                let maximum_batch_width: Int?
                let default_lanes_context_tokens: Int?
                let typical_requests: [Typical]?
            }
            let budget: Budget?
        }
        let capabilities: Capabilities?
        let weights: Weights?
        let transport: Transport?
        let requests: Requests?
        let active_requests: [Request]?
        let metrics: Metrics?
        let cache: Cache?
        let memory_plan: MemoryPlan?
        let memory_actual: Memory?
        let disk: Disk?
    }

    private struct ServedModel: Decodable {
        let input_modalities: [String]?
        let limits: Limits?
        let reasoning: ModelReasoning?
        let context_length: Int?
    }

    /// Whether the server said what its model can do; one whose connections are all in use refuses.
    private func askModel() async -> Bool {
        struct Models: Decodable { let data: [ServedModel] }
        guard let (data, _) = try? await URLSession.shared.data(for: settings.request("v1/models")), !Task.isCancelled,
              let served = (try? JSONDecoder().decode(Models.self, from: data))?.data.first
        else { return false }
        acceptsImages = served.input_modalities?.contains("image") ?? false
        limits = served.limits
        reasoning = served.reasoning
        context = served.context_length
        return true
    }

    private func status() async -> Report? {
        let asked = Date.now
        var request = settings.request("status")
        request.timeoutInterval = 2
        // A refusal has no status fields: the last report stays.
        guard let (data, response) = try? await URLSession.shared.data(for: request),
              (response as? HTTPURLResponse)?.statusCode == 200 else { return nil }
        return Self.report(data, at: asked)
    }
}

/// A request the server works on, as its status gives it.
struct LiveRequest: Equatable, Identifiable {
    enum Stage: Equatable {
        case waiting(String)
        /// Prompt tokens read, cached ones included.
        case reading(Int)
        /// Tokens written.
        case answering(Int)
    }

    let id: Int
    /// The time of day it came, as the server's log lines give it.
    let time: String
    let input: Int
    let stage: Stage

    nonisolated static func stage(phase: String?, read: Int, written: Int) -> Stage {
        switch phase {
        case "queued": .waiting("Queued")
        case "waiting_resources": .waiting("Waiting for memory")
        case "waiting_prefix": .waiting("Waiting for a shared prefix")
        case "prefill": .reading(read)
        default: .answering(written)
        }
    }

    nonisolated static func time(of date: Date) -> String {
        let parts = Calendar.current.dateComponents([.hour, .minute, .second], from: date)
        return String(format: "%02d:%02d:%02d", parts.hour ?? 0, parts.minute ?? 0, parts.second ?? 0)
    }
}

extension LiveRequest.Stage {
    /// Orders the stages, then the tokens within one.
    fileprivate var progress: (Int, Int) {
        switch self {
        case .waiting: (0, 0)
        case .reading(let read): (1, read)
        case .answering(let written): (2, written)
        }
    }
}

/// A row of the Server's request list, from the log's lines and the statuses.
struct ServedRequest: Equatable, Identifiable {
    /// The engine's id; below zero for a line that names none.
    let id: Int
    let time: String
    var input: Int?
    var stage: LiveRequest.Stage
    /// When `stage` was so: a status taken no later says nothing of it.
    var seen = Date.distantPast
    /// The line that ended it; nil while it runs, or where it ended without one (`gone`).
    var end: RequestEntry?
    /// A later status no longer has it, its line not come: the server's console drops lines while 1024 wait.
    var gone = false

    var running: Bool { end == nil && !gone }

    /// The most rows a list keeps.
    static let kept = 1000

    /// `requests` with `line` taken; an end that names no request adds a row of its own.
    static func taking(_ line: RequestEntry, at now: Date, into requests: [ServedRequest]) -> [ServedRequest] {
        var requests = requests
        let index = line.request.flatMap { id in requests.firstIndex { $0.id == id } }
        switch (line.outcome, index) {
        case (.started, let index?):
            requests[index].input = line.input ?? requests[index].input
            if requests[index].running { requests[index].moveOn(to: .reading(line.cached ?? 0), seen: now) }
        case (.started, nil):
            guard let id = line.request else { return requests }
            requests.append(ServedRequest(id: id, time: line.time, input: line.input, stage: .reading(line.cached ?? 0), seen: now))
        case (_, let index?):
            requests[index].input = line.input ?? requests[index].input
            requests[index].end = line
        case (_, nil):
            let id = line.request ?? min(-1, (requests.map(\.id).min() ?? 0) - 1)
            requests.append(ServedRequest(id: id, time: line.time, input: line.input, stage: .answering(line.output ?? 0),
                                          seen: now, end: line))
        }
        return Array(requests.suffix(kept))
    }

    /// A row seen after `taken` stays as it is. One can go back, as the engine suspends a request for memory.
    static func taking(_ live: [LiveRequest], taken: Date?, into requests: [ServedRequest]) -> [ServedRequest] {
        guard let taken else { return requests }
        var requests = requests
        for index in requests.indices where requests[index].running && requests[index].seen < taken {
            if let request = live.first(where: { $0.id == requests[index].id }) {
                requests[index].input = requests[index].input ?? request.input
                requests[index].stage = request.stage
                requests[index].seen = taken
            } else {
                requests[index].gone = true
            }
        }
        for request in live where !requests.contains(where: { $0.id == request.id }) {
            requests.append(ServedRequest(id: request.id, time: request.time, input: request.input, stage: request.stage,
                                          seen: taken))
        }
        return Array(requests.suffix(kept))
    }

    /// A status may have had the row further on by the time its line comes.
    private mutating func moveOn(to stage: LiveRequest.Stage, seen now: Date) {
        guard stage.progress >= self.stage.progress else { return }
        self.stage = stage
        seen = now
    }
}

/// A request line of the server's log; one `retried` runs again under another id, as its engine failed before a token.
struct RequestEntry: Equatable {
    enum Outcome: Equatable { case started, done, cancelled, error, retried }

    let time: String
    let outcome: Outcome
    let raw: String
    /// The engine's id; nil for one refused before the engine took it.
    var request: Int?
    var input: Int?
    var cached: Int?
    var output: Int?
    /// Seconds, then tokens a second.
    var firstToken: Double?
    var rate: Double?
    var message: String?

    init?(_ line: String) {
        guard let match = line.wholeMatch(of: /\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) (Started|Done|Cancelled|Error|Retry) · (.*)/) else { return nil }
        time = String(match.1)
        outcome = switch match.2 {
        case "Started": .started
        case "Done": .done
        case "Cancelled": .cancelled
        case "Retry": .retried
        default: .error
        }
        raw = line
        var why: [String] = []
        for part in match.3.components(separatedBy: " · ") {
            if let id = part.wholeMatch(of: /request (\d+)/) {
                request = Int(id.1)
            } else if outcome == .error {
                why.append(part)
            } else if let count = part.wholeMatch(of: /(input|cached|output) ([\d,]+)/) {
                let tokens = Int(count.2.replacing(",", with: ""))
                switch count.1 {
                case "input": input = tokens
                case "cached": cached = tokens
                default: output = tokens
                }
            } else if let seconds = part.wholeMatch(of: /TTFT ([\d.]+)s/) {
                firstToken = Double(seconds.1)
            } else if let speed = part.wholeMatch(of: /([\d.]+) tok\/s/) {
                rate = Double(speed.1)
            }
        }
        if outcome == .error { message = why.joined(separator: " · ") }
    }
}
