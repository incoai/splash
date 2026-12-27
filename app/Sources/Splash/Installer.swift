import Darwin
import Foundation
import Observation

enum ModelComponent: String, Codable, Sendable {
    case draft, lora

    var title: String {
        switch self {
        case .draft: L("Draft Model")
        case .lora: L("LoRA Adapter")
        }
    }
}

struct InstalledComponent: Codable, Equatable, Sendable {
    let kind: ModelComponent
    let repo: String
    let path: String
}

/// Downloads, checks and removes models, one at a time, with the installer `splash serve` runs.
@MainActor @Observable
final class Installer {
    /// Of one repository, in bytes.
    struct Progress: Decodable, Equatable {
        let repo: String
        let done: Int64
        let total: Int64

        var fraction: Double { total > 0 ? Double(done) / Double(total) : 0 }
    }

    struct Failure: Decodable, Equatable {
        /// "not_found", "offline", "interrupted", "auth" and "disk" are worded by the app; any other shows `message`.
        let kind: String?
        let message: String
        /// Bytes, only for a disk found too small before the download (install/hub.py _require_room).
        var needed: Int64?
        var available: Int64?
    }

    /// What a check for updates found (`prepared`, install/upstream.py).
    enum Outcome: String, Decodable {
        case updated
        case upToDate = "up_to_date"
        /// Hugging Face didn't answer, or wasn't asked (HF_HUB_OFFLINE).
        case unreachable
        /// The update couldn't be installed, and the installed version stays.
        case kept
    }

    /// A line of its output, by the `event` it names (install/models.py, `--json-progress`); nil for any other.
    enum Event: Decodable, Equatable {
        case download(Progress), error(Failure), prepared(Outcome), component(InstalledComponent), removed(bytes: Int64)

        private enum Keys: CodingKey { case event, outcome, bytes }

        init(from decoder: any Decoder) throws {
            let line = try decoder.container(keyedBy: Keys.self)
            switch try line.decode(String.self, forKey: .event) {
            case "download": self = .download(try Progress(from: decoder))
            case "error": self = .error(try Failure(from: decoder))
            case "prepared": self = .prepared(try line.decode(Outcome.self, forKey: .outcome))
            case "component": self = .component(try InstalledComponent(from: decoder))
            case "removed": self = .removed(bytes: try line.decode(Int64.self, forKey: .bytes))
            case let other: throw DecodingError.dataCorruptedError(forKey: .event, in: line, debugDescription: other)
            }
        }

        init?(line: String) {
            guard line.hasPrefix("{"), let event = try? JSONDecoder().decode(Event.self, from: Data(line.utf8)) else { return nil }
            self = event
        }
    }

    enum Result: Equatable {
        case checked(Outcome)
        /// Zero where its files weren’t found, or other models or tools may use them.
        case deleted(freed: Int64)
    }

    /// `done` tells whether it did what was asked.
    nonisolated static func words(_ result: Result, name: String) -> (title: String, detail: String, done: Bool) {
        switch result {
        case .checked(.updated): (L("%@ is updated", name), L("Its next start uses the new files."), true)
        case .checked(.upToDate): (L("%@ is up to date", name), L("Hugging Face has nothing newer."), true)
        case .checked(.unreachable): (L("Splash couldn’t check %@ for updates", name), L("Hugging Face was not reachable."), false)
        case .checked(.kept): (L("Splash couldn’t update %@", name), L("It kept the installed version."), false)
        case .deleted(let freed) where freed > 0: (L("Deleted %@", name), L("Freed %@.", Format.size(freed)), true)
        case .deleted: (L("Deleted %@", name), L("It freed no space: its files weren’t found, or other models or tools may use them."), true)
        }
    }

    /// A failure in words a user can act on; a full disk is worded for the model asked for, even while its draft downloads.
    nonisolated static func problem(_ failure: Failure, model: String) -> String {
        let name = String(model.split(separator: ":")[0])
        switch failure.kind {
        case "disk":
            if let needed = failure.needed, let available = failure.available {
                return L("It needs %@ of disk space, %@ more than is free. Free some space, then try again.",
                         Format.size(needed), Format.size(needed - available))
            }
            return L("The disk is full. Free some space, then try again.")
        case "not_found":
            return L("Hugging Face has no public model named %@. Check the name, then try again.", name)
        case "offline":
            return L("Splash couldn’t reach Hugging Face. Check the internet connection, then try again.")
        case "interrupted":
            return L("The connection to Hugging Face dropped during the download. Check the internet connection, then try again.")
        case "auth":
            return L("Hugging Face refused access to %@. Sign in with an account that can read it (hf auth login) and, if the model asks, accept its terms at huggingface.co/%@, then try again.", name, name)
        default:
            return FailureText.installer(failure.message)
        }
    }

    enum Work: Equatable {
        case download, check, removal
        case component(ModelComponent, model: String)

        var isDownload: Bool {
            switch self {
            case .download, .component: true
            case .check, .removal: false
            }
        }

        func phrase(_ name: String, downloading: Bool) -> String {
            switch self {
            case .download: L("Downloading %@", name)
            case .component(let kind, _): L("Downloading %@ (%@)", name, kind.title)
            case .check: downloading ? L("Downloading %@", name) : L("Checking %@ for updates", name)
            case .removal: L("Deleting %@", name)
            }
        }
    }

    /// What one run of the installer does, and what came of it; a class, so that its progress redraws only what shows that.
    @MainActor @Observable
    fileprivate final class Run {
        let model: String
        let work: Work
        /// The model's own files only: the draft downloads first and has `draftProgress`.
        var progress: Progress?
        var draftProgress: Progress?
        var began: (date: Date, done: Int64)?
        /// The last event but a download's.
        var report: Event?
        var cancelled = false
        /// Once it has ended.
        var failure: (model: String, message: String)?
        var finished: (model: String, result: Result)?

        init(_ model: String, _ work: Work) {
            self.model = model
            self.work = work
        }

        func take(_ event: Event) {
            switch event {
            case .download(let own) where own.repo == model.split(separator: ":")[0]:
                if began == nil { began = (.now, own.done) }
                progress = own
            case .download(let draft): draftProgress = draft
            default: report = event
            }
        }
    }

    /// The run under way, or the last one until it is dismissed.
    private var run: Run?
    private var underWay: Run? { running ? run : nil }

    var running: Bool { child != nil }
    var work: Work { run?.work ?? .download }
    var model: String? { underWay?.model }
    var progress: Progress? { underWay?.progress }
    var draftProgress: Progress? { underWay?.draftProgress }
    var failure: (model: String, message: String)? { run?.failure }
    var finished: (model: String, result: Result)? { run?.finished }

    @ObservationIgnored var installed: (String) -> Void = { _ in }
    /// The target model and the folder, only after a successful exit.
    @ObservationIgnored var componentInstalled: (String, InstalledComponent) -> Void = { _, _ in }
    /// The model's ID once its removal is confirmed, else nil.
    @ObservationIgnored var changed: (String?) -> Void = { _ in }

    let log: URL
    private let runtime: Runtime
    private var child: ChildProcess?
    /// A leftover download gets SIGINT, on which it removes its temporary files.
    let record: ChildRecord
    private var activity: NSObjectProtocol?

    init(runtime: Runtime, log: URL, defaults: UserDefaults) {
        self.runtime = runtime
        self.log = log
        record = ChildRecord(defaults: defaults, key: Preference.installerPID, stop: SIGINT, killAfter: .seconds(20))
    }

    var remaining: Duration? {
        guard let progress, let began = run?.began, progress.done > began.done else { return nil }
        let elapsed = Date.now.timeIntervalSince(began.date)
        guard elapsed >= 5 else { return nil }
        return .seconds(Double(progress.total - progress.done) * elapsed / Double(progress.done - began.done))
    }

    func start(_ model: String, _ work: Work = .download, textOnly: Bool = false) {
        guard !running else { return }
        run = Run(model, work)
        resetLog(log)
        do {
            let command = switch work {
            case .download, .check: runtime.installCommand(model, textOnly: textOnly)
            case .removal: runtime.removeCommand(model)
            case .component(let kind, _): runtime.componentCommand(kind, repo: model)
            }
            let removed = work == .removal ? runtime.trackRemoval(model) : nil
            child = try record.start(
                command,
                environment: runtime.environment,
                log: log,
                line: { [weak self] in Event(line: $0).map { self?.run?.take($0) } },
                exited: { [weak self] in self?.exited($0, unlinked: removed) }
            )
        } catch {
            run?.failure = (model, L("Splash couldn’t start: %@", error.localizedDescription))
            return
        }
        guard work != .removal else { return }
        activity = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiated, .idleSystemSleepDisabled], reason: "Downloading \(model)")
    }

    /// SIGINT, then SIGKILL after 5 s; finished files stay in the Hugging Face cache for the next download.
    func cancel() {
        guard let child else { return }
        run?.cancelled = true
        child.stop(SIGINT, killAfter: .seconds(5))
    }

    /// Takes away what the last run came to.
    func dismiss() {
        if !running { run = nil }
    }

    /// Stops the download an earlier launch left running; its record stays until it has ended.
    func stopLeftover(stopping: () -> Void = {}) async {
        await record.stopLeftover(olderApps: runtime.runsInstaller, stopping: stopping)
    }

    private func exited(_ status: Int32, unlinked: (() -> Bool)?) {
        child = nil
        activity.map(ProcessInfo.processInfo.endActivity)
        activity = nil
        guard let run else { return }
        let model = run.model
        // A failure after the unlink still forgets the selection.
        if run.work == .removal { changed(status == 0 || unlinked?() == true ? model : nil) }
        guard status == 0 else {
            guard !run.cancelled else { return }
            let message = if case .error(let failure) = run.report { Self.problem(failure, model: model) } else {
                L("It stopped unexpectedly. The log has the details.")
            }
            run.failure = (model, message)
            return
        }
        switch (run.work, run.report) {
        case (.download, _): installed(model)
        case (.component, _) where run.cancelled: break
        case (.component(let kind, let target), .component(let component))
            where component.kind == kind && component.repo == model && component.path.hasPrefix("/"):
            componentInstalled(target, component)
        case (.component, _): run.failure = (model, L("The download did not return a folder for this selection."))
        case (.check, let report):
            if case .prepared(let outcome) = report { run.finished = (model, .checked(outcome)) }
            changed(nil)
        case (.removal, .removed(let bytes)): run.finished = (model, .deleted(freed: bytes))
        case (.removal, _): break
        }
    }
}
