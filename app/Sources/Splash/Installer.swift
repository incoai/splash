import Darwin
import Foundation
import Observation

/// A model can use either a local folder or a cached Hugging Face snapshot for each of these.
enum ModelComponent: String, Codable, Sendable {
    case draft, lora

    var title: String {
        switch self {
        case .draft: "Draft Model"
        case .lora: "LoRA Adapter"
        }
    }
}

/// A successful download. Keep the exact folder so future starts work offline.
struct InstalledComponent: Codable, Equatable, Sendable {
    let kind: ModelComponent
    let repo: String
    let path: String
}

/// Downloads and installs models, one at a time, with the installer `splash serve` runs before it
/// serves. A model can download while another one serves.
@MainActor @Observable
final class Installer {
    /// What the installer reports while it downloads one repository.
    struct Progress: Equatable {
        let repo: String
        let done: Int64
        let total: Int64

        var fraction: Double { total > 0 ? Double(done) / Double(total) : 0 }

        /// The progress a line of the installer's output reports, if it is a download event.
        init?(line: String) {
            struct Event: Decodable {
                let repo: String
                let done: Int64
                let total: Int64
            }
            guard let event: Event = Installer.event("download", in: line) else { return nil }
            (repo, done, total) = (event.repo, event.done, event.total)
        }
    }

    /// A failure the installer reports as it ends: its class, which the app words, and its own
    /// message for the rest, which the log keeps.
    struct Failure: Decodable, Equatable {
        /// "not_found", "offline", "interrupted", "auth", "gated" and "disk" are worded by the app;
        /// any other shows the message.
        let kind: String?
        let message: String
        /// For a disk without room before the download, the bytes the model's download still
        /// needs and those free on the Hugging Face cache's volume (install/hub.py _require_room);
        /// none for one that filled during it.
        var needed: Int64?
        var available: Int64?
        /// For access refused, the Hub's status, whether a token went with the request, and of a
        /// model whose license is to be accepted first the page to do so on (`failure_details` in
        /// `install/hub.py`).
        var status: Int?
        var signed_in: Bool?
        var page: URL?

        /// The failure a line of the installer's output reports, if it is an error event.
        init?(line: String) {
            guard let failure: Failure = Installer.event("error", in: line) else { return nil }
            self = failure
        }
    }

    /// Access that Hugging Face refused, for the user to accept a license or to sign in
    /// (`RefusalRow`).
    struct Refusal: Equatable {
        /// Where the license is accepted, where that is what it lacks.
        let page: URL?
        let status: Int
        let signedIn: Bool
        /// Whose token it was asked for with.
        let access: HubAccess

        init?(_ failure: Failure, with access: HubAccess) {
            guard let status = failure.status, let signedIn = failure.signed_in else { return nil }
            (page, self.status, self.signedIn, self.access) = (failure.page, status, signedIn, access)
        }
    }

    /// What a check for updates found, as the installer reports it last (`prepared`,
    /// install/upstream.py).
    enum Outcome: String, Decodable {
        /// It downloaded what had moved on, which the next start uses.
        case updated
        /// Hugging Face has nothing newer.
        case upToDate = "up_to_date"
        /// It couldn't check: Hugging Face didn't answer, or wasn't asked (HF_HUB_OFFLINE).
        case unreachable
        /// What had moved on couldn't be installed, and the installed version stays.
        case kept

        /// The outcome a line of the installer's output reports, if it is a `prepared` event.
        init?(line: String) {
            struct Event: Decodable { let outcome: Outcome }
            guard let event: Event = Installer.event("prepared", in: line) else { return nil }
            self = event.outcome
        }
    }

    /// What a check for updates or a deletion that ended did, which the Server shows until read.
    enum Result: Equatable {
        case checked(Outcome)
        /// A deletion, and the bytes it freed: none where other models or tools use the files.
        case deleted(freed: Int64)
    }

    /// The bytes a line of the installer's output says a removal freed, if it is a `removed`
    /// event.
    nonisolated static func freed(line: String) -> Int64? {
        struct Event: Decodable { let bytes: Int64 }
        let event: Event? = Installer.event("removed", in: line)
        return event?.bytes
    }

    private struct Named: Decodable { let event: String }

    /// What a line of the installer's output reports, if it is its JSON event `name`.
    nonisolated private static func event<Event: Decodable>(_ name: String, in line: String) -> Event? {
        let data = Data(line.utf8)
        guard line.hasPrefix("{"), (try? JSONDecoder().decode(Named.self, from: data))?.event == name else { return nil }
        return try? JSONDecoder().decode(Event.self, from: data)
    }

    /// What the Server says of `result` for the model `name`: a title, the line under it, and
    /// whether it did what was asked.
    nonisolated static func words(_ result: Result, name: String) -> (title: String, detail: String, done: Bool) {
        switch result {
        case .checked(.updated): ("\(name) is updated", "Its next start uses the new files.", true)
        case .checked(.upToDate): ("\(name) is up to date", "Hugging Face has nothing newer.", true)
        case .checked(.unreachable): ("Splash couldn’t check \(name) for updates", "Hugging Face was not reachable.", false)
        case .checked(.kept): ("Splash couldn’t update \(name)", "It kept the installed version.", false)
        case .deleted(let freed) where freed > 0: ("Deleted \(name)", "Freed \(Format.size(freed)).", true)
        case .deleted: ("Deleted \(name)", "Its files stayed: other models or tools use them.", true)
        }
    }

    /// A failure installing `model`, in words a user can act on; access refused has its own
    /// (`Refusal.remedy`). A disk without room is worded for the model asked for, whichever of its
    /// repositories was downloading, its draft's first: by its figures, where the check before the
    /// download found it: what it needs and how much more than is free, two figures that read apart
    /// however they round; without, where the disk filled during it.
    nonisolated static func problem(_ failure: Failure, model: String) -> String {
        let name = model.split(separator: ":")[0]
        switch failure.kind {
        case "disk":
            if let needed = failure.needed, let available = failure.available {
                return "It needs \(Format.size(needed)) of disk space, \(Format.size(needed - available)) more than is free. "
                    + "Free some space, then try again."
            }
            return "The disk is full. Free some space, then try again."
        case "not_found":
            return "Hugging Face has no public model named \(name). Check the name, then try again."
        case "offline":
            return "Splash couldn’t reach Hugging Face. Check the internet connection, then try again."
        case "interrupted":
            return "The connection to Hugging Face dropped during the download. Check the internet connection, then try again."
        default:
            return failure.message
        }
    }

    /// The model installing.
    private(set) var model: String?
    /// The download of the model's own files. A model's draft downloads first; it is small, and
    /// a bar that filled for it and started over would mislead, so it shows as preparation.
    private(set) var progress: Progress?
    /// The download of the model's draft, which the download's row counts in words while the
    /// model's own has not begun: all a check for updates fetches where it replaces the draft.
    private(set) var draftProgress: Progress?
    /// The last installation that failed: its model and why, and the refusal of access where it was
    /// one.
    private(set) var failure: (model: String, message: String, refusal: Refusal?)?
    /// What the installer does with a model: downloads it, checks an installed one for updates,
    /// which downloads only what has moved on, if anything, or removes an installed one.
    enum Work: Equatable {
        /// With what so many `steps` of an image or video model need.
        case download(steps: Int? = nil)
        case component(ModelComponent, model: String)
        case check, removal

        var isDownload: Bool {
            switch self {
            case .download, .component: true
            case .check, .removal: false
            }
        }

        /// What it does to the model `name`: a check, once it finds something to download,
        /// downloads it.
        func phrase(_ name: String, downloading: Bool) -> String {
            switch self {
            case .download: "Downloading \(name)"
            case .component(let kind, _): "Downloading \(name) (\(kind.title))"
            case .check: downloading ? "Downloading \(name)" : "Checking \(name) for updates"
            case .removal: "Deleting \(name)"
            }
        }

        /// That it failed at `model`, by the `names` to show for models.
        func failure(_ model: String, names: (String) -> String) -> String {
            switch self {
            case .download: "\(names(model)) couldn’t download"
            case .component(_, let target): "Couldn’t download \(model) for \(names(target))"
            case .check: "Splash couldn’t check \(names(model)) for updates"
            case .removal: "Splash couldn’t delete \(names(model))"
            }
        }
    }
    /// What the installation running does, or else what the last one did.
    private(set) var work = Work.download()
    /// The last check for updates or deletion that ended, as the installer reported it: its model,
    /// and what it found or freed.
    private(set) var finished: (model: String, result: Result)?

    /// Gets each model once it is downloaded.
    @ObservationIgnored var installed: (String) -> Void = { _ in }
    /// The requested target model and its downloaded folder, only after a successful exit.
    @ObservationIgnored var componentInstalled: (String, InstalledComponent) -> Void = { _, _ in }
    /// Called once a check ended or a deletion ran, or a download stopped short, which may have
    /// changed the files there are. Pass the model ID only once its removal is confirmed so the app
    /// can forget its file choices.
    @ObservationIgnored var changed: (String?) -> Void = { _ in }

    /// The downloads' log, which each download begins again.
    let log: URL
    private let runtime: Runtime
    private var child: ChildProcess?
    /// A leftover download gets Ctrl+C, which removes its temporary files as it ends.
    let record: ChildRecord
    private var cancelled = false
    /// Whose token the installer running got.
    private var access = HubAccess()
    private var reported: Failure?
    private var component: InstalledComponent?
    /// What the check running found, or the bytes the deletion running freed, as reported.
    private var outcome: Outcome?
    private var freed: Int64?
    private var activity: NSObjectProtocol?
    /// When and at how many bytes the model's own download was first reported.
    private var began: (date: Date, done: Int64)?

    init(runtime: Runtime, log: URL, defaults: UserDefaults) {
        self.runtime = runtime
        self.log = log
        record = ChildRecord(defaults: defaults, key: Preference.installerPID, stop: SIGINT, killAfter: .seconds(20))
    }

    var running: Bool { child != nil }

    /// About how long the download has left, once it has run for a few seconds.
    var remaining: Duration? {
        guard let progress, let began, progress.done > began.done else { return nil }
        let elapsed = Date.now.timeIntervalSince(began.date)
        guard elapsed >= 5 else { return nil }
        return .seconds(Double(progress.total - progress.done) * elapsed / Double(progress.done - began.done))
    }

    /// Downloads `model`, or checks it for updates (`Work`).
    func install(_ model: String, _ work: Work = .download(), textOnly: Bool = false) {
        run(model, work, textOnly: textOnly)
    }

    /// Removes `model`, an installed one, with the files of it that no other installation uses
    /// (`install/models.py remove`), which a server serving it refuses. The models `parts`, which
    /// are of use with it alone, go with it, or where one can't, as while it generates, all stay.
    func remove(_ model: String, with parts: [String] = [], textOnly: Bool = false) {
        run(model, .removal, textOnly: textOnly, parts: parts)
    }

    private func run(_ model: String, _ work: Work, textOnly: Bool, parts: [String] = []) {
        guard child == nil else { return }
        self.model = model
        self.work = work
        progress = nil
        draftProgress = nil
        began = nil
        failure = nil
        finished = nil
        reported = nil
        component = nil
        outcome = nil
        freed = nil
        cancelled = false
        resetLog(log)
        do {
            let command = switch work {
            case .download(let steps): runtime.installCommand(model, textOnly: textOnly, steps: steps)
            case .check: runtime.installCommand(model, textOnly: textOnly)
            case .removal: runtime.removeCommand(model, with: parts, textOnly: textOnly)
            case .component(let kind, _): runtime.componentCommand(kind, repo: model)
            }
            let removed = work == .removal ? runtime.trackRemoval(model, textOnly: textOnly) : nil
            var environment = runtime.environment
            if work != .removal { (environment, access) = runtime.hubAccess() }
            child = try record.start(
                command,
                environment: environment,
                log: log,
                line: { [weak self] in self?.received($0) },
                exited: { [weak self] in self?.exited($0, unlinked: removed) }
            )
        } catch {
            failure = (model, "Splash couldn’t start: \(error.localizedDescription)", nil)
            self.model = nil
            return
        }
        guard work != .removal else { return }
        // A download takes long; the Mac must not sleep through it.
        activity = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiated, .idleSystemSleepDisabled], reason: "Downloading \(model)")
    }

    /// Stops the download: SIGINT, as Ctrl+C sends, then SIGKILL if it is still running 5 s later.
    /// The files it finished stay in the Hugging Face cache, for the model's next download to go on
    /// from; its partial files go at the app's next launch (`install/cached.py`), or at that download.
    func cancel() {
        guard let child else { return }
        cancelled = true
        child.stop(SIGINT, killAfter: .seconds(5))
    }

    /// Clears a failure the user has read.
    func dismissFailure() {
        failure = nil
    }

    /// Clears what a check found or a deletion freed, once read.
    func dismissFinished() {
        finished = nil
    }

    /// Stops the download this app started before it quit or crashed, if it still runs; its record
    /// stays until then, for the next launch should this one end first. An app before 1.6 kept its
    /// download's ID alone: the process that still runs the installer under the ID as an app
    /// starts it is that download.
    func stopLeftover(stopping: () -> Void = {}) async {
        await record.stopLeftover(olderApps: runtime.runsInstaller, stopping: stopping)
    }

    private func received(_ line: String) {
        if let reported = Failure(line: line) {
            self.reported = reported
            return
        }
        if case .component = work, let result: InstalledComponent = Self.event("component", in: line) {
            component = result
            return
        }
        if let outcome = Outcome(line: line) {
            self.outcome = outcome
            return
        }
        if let freed = Self.freed(line: line) {
            self.freed = freed
            return
        }
        guard let event = Progress(line: line), let model else { return }
        // The installer downloads from two repositories: the draft's, then the model's own.
        guard event.repo == model.split(separator: ":")[0] else {
            draftProgress = event
            return
        }
        if began == nil { began = (.now, event.done) }
        progress = event
    }

    private func exited(_ status: Int32, unlinked: (() -> Bool)?) {
        child = nil
        activity.map(ProcessInfo.processInfo.endActivity)
        activity = nil
        guard let model else { return }
        self.model = nil
        progress = nil
        draftProgress = nil
        // A failure after the unlink still forgets the selection. Keep reporting the failure.
        if work == .removal {
            let deleted = status == 0 || unlinked?() == true
            changed(deleted ? model : nil)
        }
        if status == 0 {
            switch work {
            case .download: installed(model)
            case .component(let kind, let target):
                guard !cancelled else { return }
                guard let component, component.kind == kind, component.repo == model, component.path.hasPrefix("/") else {
                    failure = (model, "The download did not return a folder for this selection.", nil)
                    return
                }
                componentInstalled(target, component)
            case .check:
                finished = outcome.map { (model, .checked($0)) }
                changed(nil)
            case .removal: finished = freed.map { (model, .deleted(freed: $0)) }
            }
        } else if !cancelled {
            failure = (model, reported.map { Self.problem($0, model: model) }
                ?? "It stopped unexpectedly. The log has the details.", reported.flatMap { Refusal($0, with: access) })
        }
        // What a download got until it stopped is no longer to download.
        if status != 0, work != .removal { changed(nil) }
    }
}
