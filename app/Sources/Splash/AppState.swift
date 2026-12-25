import AppKit
import Foundation
import Observation

/// What the app's window and menus show: the runtime, the server, downloads, the models and the
/// conversations.
@MainActor @Observable
final class AppState {
    enum Section: Hashable { case server, chat }

    /// Where the app keeps what it writes: the logs of its server and downloads, and the chats.
    struct Folders {
        let logs: URL
        let chats: URL

        static let user = Folders(logs: URL.libraryDirectory.appending(path: "Logs/Splash"),
                                  chats: URL.applicationSupportDirectory.appending(path: "Splash/Chats"))
    }

    /// Why the app cannot run models here.
    struct Blocker: Equatable {
        let title: String
        let symbol: String
        let message: String
    }

    let runtime: Runtime
    /// Where the API key is kept.
    let keychain: Keychain
    /// Where the preferences and the records of what the app runs (`ChildRecord`) are kept.
    let defaults: UserDefaults
    let server: Server
    let installer: Installer
    let catalog: Catalog
    let chats: ChatStore
    /// The count of the next prompt, which the composer's ring shows.
    let chatContext = ChatContext()
    /// The message being written in each chat, kept while the window shows something else.
    let draft: Draft
    /// The open conversation's page, kept while the window shows something else, so that the Chat
    /// shows again at once.
    let transcript: Transcript
    /// Whether the Chat shows its sidebar, as the toolbar's button and ⌘B have it, from one launch
    /// to the next.
    var showsSidebar: Bool {
        didSet { defaults.set(showsSidebar, forKey: Preference.sidebar) }
    }
    /// How this Mac's fans follow a model, from one launch to the next (`FanMode`). The mode is
    /// applied while a model starts or runs and given back to macOS when it stops, so choosing
    /// Max never leaves a quiet Mac with its fans pinned.
    private(set) var fanMode: FanMode
    /// Whether this Mac has no fans: its only modes are Default and Smart.
    let fanless: Bool
    /// The fan controller. ThermalForge in the app; tests inject a recorder.
    let fanControl: any FanControlBackend
    /// Whether a helper answered when last asked; nil until the launch's check is done.
    private(set) var fanControlAvailable: Bool?
    /// What the helper's check said, for the card's footer.
    private(set) var fanControlDetail: String?
    /// Why the last fan command failed, where one did.
    private(set) var fanProblem: String?
    /// Whether a fan command is in flight, for the card's spinner.
    private(set) var fanApplying = false
    /// Whether the fans are being held away from macOS's curve, so that a stop or a quit returns
    /// them even when the user's chosen mode stays Max for the next start.
    @ObservationIgnored private var fanEngaged = false
    /// Set before any hold request is sent, not after it succeeds: a lost reply must not make
    /// Splash believe it never touched the fans, or a stop or quit would leave them pinned.
    @ObservationIgnored private var fanHoldRequested = false
    @ObservationIgnored private var fanRequest = 0
    @ObservationIgnored private var fanCommand: Task<Void, Never>?
    @ObservationIgnored private var fanRetry: Task<Void, Never>?
    @ObservationIgnored private var smartPolicy = SmartFanPolicy()
    /// The terminals and logs under the window's content, whether they show, as ⌘J has it, and
    /// the height the user dragged them to.
    let drawer: Drawer
    var showsDrawer = false
    var drawerHeight: CGFloat = 280
    /// The models to pick from: of a family this runtime serves or a file not prepared yet, but none whose files are gone.
    var installed: [InstalledModel] { offered.filter { $0.missingFrom == nil } }
    /// The installed models whose files are gone, but for the one downloading; none while cached models are looked for.
    var incomplete: [InstalledModel] {
        guard !findingCachedModels else { return [] }
        return offered.filter { $0.missingFrom != nil && $0.id != installer.model && $0.id != arriving }
    }
    private var offered: [InstalledModel] {
        guard !families.isEmpty else { return listedModels }
        return listedModels.filter { model in model.family.map { families[$0] != nil } ?? true }
    }
    /// The models on this Mac as last listed, of every family.
    private var listedModels: [InstalledModel] = []
    /// What each family makes of the launch options; empty until the runtime reports it, when every option and model shows.
    private(set) var families: [String: ModelFamily] = [:]
    private(set) var blocker: Blocker?
    /// Whether the checks of `launch` are done; nothing starts before.
    private(set) var launched = false
    /// What `launch` waits for while it stops what an earlier run of the app left running, which
    /// can take some seconds; the window says it under its spinner.
    private(set) var launchWait: String?
    /// Whether the window and the menu bar's panel show; while neither does, the server's status is asked less often.
    var windowShows = true { didSet { server.unwatched = !windowShows && !panelShows } }
    @ObservationIgnored var panelShows = false { didSet { server.unwatched = !windowShows && !panelShows } }
    var section = Section.server
    /// The launch options the next start uses; their API key reaches the Keychain once typed
    /// (`keepKey`).
    var options: ServeSettings {
        didSet {
            options.save(defaults)
            if options.textOnly != oldValue.textOnly && !localModels.isEmpty { refresh() }
            shareGpu()
        }
    }
    /// The API key the Keychain holds, as last read or written.
    @ObservationIgnored private var keptKey: String?
    /// Why the Keychain didn't give or keep the API key; nothing starts until it does, so that a
    /// model never serves without the key it is meant to ask for.
    private(set) var keyProblem: String?
    /// A model downloaded that the listing hasn't found yet, whose suggestion stays away meanwhile.
    private(set) var arriving: String?
    /// Set once the app quits: nothing starts any more.
    private(set) var quitting = false
    /// The installer of the models the Hugging Face cache holds, while it runs (`launch`).
    private var cachedInstaller: ChildProcess?
    /// The listing of the models under way or last done (`refresh`), and the count of listings
    /// started, so that only the latest one counts.
    @ObservationIgnored private var listing: Task<Void, Never>?
    @ObservationIgnored private var listings = 0
    /// The model to pick once the latest listing has it (`refresh`).
    @ObservationIgnored private var picking: String?

    /// The app on `runtime`, writing in `folders`, its API key in `keychain`, its settings in
    /// `defaults`, its terminals running `shell`: none has a default, so that the app names the
    /// user's at its one call site (`AppDelegate`) and no test reaches them by leaving one out.
    /// `fanControl` is ThermalForge unless a test passes a recorder of its own.
    init(runtime: Runtime, folders: Folders, keychain: Keychain, defaults: UserDefaults,
         shell: @escaping () -> Shell, fanControl: any FanControlBackend = ThermalForge()) {
        self.runtime = runtime
        self.keychain = keychain
        self.defaults = defaults
        let fanless = FanHardware.isFanless()
        self.fanless = fanless
        self.fanControl = fanControl
        fanMode = FanMode.normalized(defaults.string(forKey: Preference.fanMode)).launchable(fanless: fanless)
        showsSidebar = defaults.object(forKey: Preference.sidebar) as? Bool ?? true
        options = ServeSettings.current(defaults)
        modelFiles = Self.keptModelFiles(defaults)
        downloaded = defaults.data(forKey: Preference.components).flatMap {
            try? PropertyListDecoder().decode([InstalledComponent].self, from: $0)
        } ?? []
        drawer = Drawer(shell: shell)
        chats = ChatStore(folder: folders.chats)
        draft = Draft(files: chats.attachments, kept: chats.drafts) { [chats] in chats.selection }
        server = Server(runtime: runtime, log: folders.logs.appending(path: "server.log"), defaults: defaults)
        installer = Installer(runtime: runtime, log: folders.logs.appending(path: "install.log"), defaults: defaults)
        catalog = Catalog(contentsOf: runtime.suggestedModels)
        transcript = Transcript(runtime: runtime, attachments: chats.attachments)
        installer.installed = { [weak self] in self?.didInstall($0) }
        installer.componentInstalled = { [weak self] model, component in
            self?.didDownload(component, for: model)
        }
        installer.changed = { [weak self] removed in
            if let removed { self?.modelFiles[removed] = nil }
            self?.refresh()
        }
        // The last terminal closed, the drawer showing terminals closes too.
        drawer.emptied = { [weak self] in
            guard let self, drawer.part == .terminal else { return }
            hideDrawer()
        }
        // A start prepares model files on this Mac, which then have a family, and the model that
        // runs stays listed only while it runs.
        server.phaseChanged = { [weak self] in
            self?.refresh()
            self?.shareGpu()
            self?.fanPhaseChanged()
        }
        // Smart cooling follows each status's requests and thermal state.
        server.statusTaken = { [weak self] in self?.fanStatusChanged() }
        // The models on a disk come and go with it.
        for change in [NSWorkspace.didMountNotification, NSWorkspace.didUnmountNotification] {
            NSWorkspace.shared.notificationCenter.addObserver(forName: change, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { _ = self?.refresh() }
            }
        }
        // Asked from the page, which then has the keyboard: the composer takes it back.
        transcript.askAgain = { [weak self] in
            self?.retry()
            self?.draft.focus()
        }
        readKey()
    }

    /// Whether the app runs on this Mac and has done its checks: the window then shows the Server
    /// and the Chat.
    var available: Bool { launched && blocker == nil }

    /// Whether models can download, and start where the Keychain gives the API key (`canStart`).
    var ready: Bool { available && !quitting }

    /// Whether `model` can start now, or the one that runs give way to it.
    func canStart(_ model: String) -> Bool { ready && keyProblem == nil && !removing(model) }

    /// Whether `model` is being deleted.
    func removing(_ model: String) -> Bool {
        installer.running && installer.work == .removal && installer.model == model
    }

    /// Whether `model` is the one the server runs or a switch starts, which is checked or deleted
    /// once stopped.
    func serving(_ model: String) -> Bool {
        server.running && (server.model == model || server.next == model)
    }

    /// Whether the app runs something it must stop or wait for before it quits. A held fan stops
    /// counting once the quit has begun: the quit's own reset is what `fanApplying` waits for, and
    /// a failed reset must not keep the app from ever quitting.
    var busy: Bool {
        server.running || installer.running || cachedInstaller != nil || fanApplying
            || (!quitting && fanNeedsRestore)
    }

    /// Whether Splash may be holding the fans away from macOS's curve.
    private var fanNeedsRestore: Bool { fanEngaged || fanHoldRequested || fanApplying }

    /// Whether the models the Hugging Face cache holds are still being looked for.
    var findingCachedModels: Bool { cachedInstaller != nil }

    /// What the server does: the look of its mark, the phrase most views say of the model that
    /// runs, and why a start's step can take long, which views say under it where there is room.
    struct ServerStatus {
        let look: MarkLook
        let phrase: String
        var note: String?
    }

    var serverStatus: ServerStatus {
        switch server.phase {
        case .stopped:
            return ServerStatus(look: .off, phrase: "Not running")
        case .starting:
            return ServerStatus(look: .loading, phrase: server.stepPhrase, note: server.step.note)
        case .stopping:
            guard let next = server.next else { return ServerStatus(look: .off, phrase: "Stopping…") }
            return ServerStatus(look: .off, phrase: next == server.model ? "Restarting…" : "Switching to \(displayName(of: next))…")
        case .ready:
            let look: MarkLook = switch server.serving {
            case .running: .on
            case .sleeping: .asleep
            case .recovering: .loading
            }
            return ServerStatus(look: look, phrase: server.serving.rawValue)
        case .failed:
            return ServerStatus(look: .failed, phrase: "Ran into a problem")
        }
    }

    /// What runs, in a sentence: the Chat's composer says it while a model starts, stops or fails.
    var status: String { sentence(serverStatus.phrase) }

    /// `status` as VoiceOver announces it, at each change (`MainView`): a start's step as
    /// `Server.announcedStep` words it.
    var announcement: String {
        sentence(server.phase == .starting ? server.announcedStep : serverStatus.phrase)
    }

    private func sentence(_ phrase: String) -> String {
        guard server.phase != .stopped, let model = server.model else { return "No model running" }
        return "\(displayName(of: model)) · \(phrase)"
    }

    /// What the installer does, a download, a check or a deletion, in the words the menus use.
    var downloadStatus: String? {
        guard let model = installer.model else { return nil }
        let name = displayName(of: model)
        guard let progress = installer.progress else { return "\(installer.work.phrase(name, downloading: false))…" }
        return "\(installer.work.phrase(name, downloading: true)) · \(progress.fraction.formatted(.percent.precision(.fractionLength(0))))"
    }

    /// The model picked on the Server screen: the last one picked while it is listed, else the
    /// first one listed.
    var selection: String? {
        get {
            access(keyPath: \.selection)
            let picked = defaults.string(forKey: Preference.model)
            return picked.flatMap { isInstalled($0) ? $0 : nil } ?? installed.first?.id
        }
        set { withMutation(keyPath: \.selection) { defaults.set(newValue, forKey: Preference.model) } }
    }

    /// Whether the model that runs would start otherwise with the options set now.
    var optionsChanged: Bool {
        guard server.phase == .ready, let model = server.model else { return false }
        return server.settings.differs(from: settings(for: model), model: model, family: family(of: model))
    }

    /// Gives the model running the GPU use set where it runs with another: the one option it takes at
    /// once, set while it runs or while it started.
    private func shareGpu() {
        guard server.phase == .ready, let model = server.model else { return }
        let set = settings(for: model)["--gpu-share"]
        if set != server.settings["--gpu-share"] { server.share(set) }
    }

    /// Unknown until the runtime has reported it, and for a file not prepared yet.
    func family(of model: String?) -> ModelFamily {
        let listed = installed.first { $0.id == model }
        // The assembly describes the original template only.
        let custom = model.flatMap { modelFiles[$0]?.chatTemplate } != nil
        return (listed?.family.flatMap { families[$0] } ?? .unknown)
            .weights(quantizable: listed?.quantizableWeights).thinking(custom ? nil : listed?.reasoning)
    }

    /// With its variant where another model has the same name, or its ID where that one is of the same variant.
    func displayName(of id: String) -> String {
        let name = catalog.name(of: id)
        let others = offered.filter { $0.id != id && catalog.name(of: $0.id) == name }
        guard !others.isEmpty else { return name }
        let variant = Catalog.variant(of: id)
        return "\(name) (\(others.contains { Catalog.variant(of: $0.id) == variant } ? id : variant))"
    }

    /// Checks this Mac, stops what the app left running last time, and then installs the Hugging Face cache's models.
    func launch() async {
        defer { launched = true }
        // The shell's Hugging Face settings, read beside the checks, for all the app runs after them.
        let shellSettings = Task { await Runtime.readShellSettings(drawer.shell()) }
        if let reason = await runtime.unsupportedReason() {
            blocker = Blocker(title: "This Mac Can’t Run Splash", symbol: "exclamationmark.triangle", message: reason)
            return
        }
        if Self.mustMoveToApplications(Bundle.main.bundleURL) {
            blocker = Blocker(title: "Move Splash to Applications", symbol: "externaldrive",
                              message: "Splash can’t run from the disk image. Drag it to your Applications folder, then open it from there.")
            return
        }
        runtime.shellSettings.set(await shellSettings.value)
        // Every program of the runtime refuses a data folder it can't keep its data in.
        if let problem = runtime.dataProblem {
            blocker = Blocker(title: "Splash Can’t Use Its Data Folder", symbol: "folder.badge.questionmark", message: problem)
            return
        }
        // The drafts of chats gone since, deleted by another copy of the app, go, unless a chat
        // that can't be read, as one a newer app wrote, may be theirs; the others' attachments stay.
        if chats.readAll { draft.forget(draft.chats.subtracting(chats.conversations.map(\.id))) }
        chats.adoptFiles(keeping: draft.attachmentFiles)
        // Which families the runtime serves, read beside the listing and the stops, and known before
        // the window shows the models, so that it lists from the first only those it offers.
        let served = Task { await runtime.families() }
        refresh()
        await listed()
        await installer.stopLeftover { self.launchWait = "Stopping the download Splash left running…" }
        await server.stopLeftover { self.launchWait = "Stopping the model Splash left running…" }
        families = await served.value
        server.families = families
        launchWait = nil
        installCached()
        Task { await checkFanControl() }
    }

    /// Installs, without downloading, the models other tools or a source checkout of Splash left
    /// in the Hugging Face cache that Splash serves (`install/cached.py`), then lists them.
    private func installCached() {
        // First the records of the installations an earlier release made, the model picked's
        // before the others', which takes a second; then the installations, which can take long.
        let null = URL(filePath: "/dev/null")
        let install = { [weak self] in
            guard let self else { return }
            // Quitting lets go of the records' program, which `busy` still counts, and starts no installations.
            guard !self.quitting else { self.cachedInstaller = nil; return }
            self.cachedInstaller = try? ChildProcess(command: self.runtime.cachedInstallCommand, environment: self.runtime.environment,
                                                     log: null) { [weak self] _ in
                self?.cachedInstaller = nil
                self?.refresh()
            }
        }
        cachedInstaller = try? ChildProcess(command: runtime.recordsCommand(first: selection), environment: runtime.environment,
                                            log: null) { [weak self] _ in
            self?.refresh()
            install()
        }
        if cachedInstaller == nil { install() }
    }

    /// Reads the API key kept; a Keychain that doesn't give it is a problem to solve first.
    func readKey() {
        do {
            keptKey = try keychain.read()
            keyProblem = nil
            options.apiKey = keptKey
        } catch {
            keyProblem = error.localizedDescription
        }
    }

    /// Not at each key typed, as the Keychain may ask each time.
    func keepKey() {
        if options.apiKey != keptKey { keep(options.apiKey) }
    }

    /// Tries again what the Keychain refused: keeping the key typed, where it differs from the one
    /// kept, or else reading the key kept.
    func retryKey() {
        if options.apiKey != keptKey { keep(options.apiKey) } else { readKey() }
    }

    private func keep(_ key: String?) {
        do {
            try keychain.write(key)
            // The Keychain holds the key the options have.
            keptKey = key
            keyProblem = nil
        } catch {
            keyProblem = error.localizedDescription
        }
    }

    /// Starts `model` with the launch options, stopping the one that runs first, where it can start
    /// now (`canStart`).
    func start(_ model: String) {
        keepKey()
        guard canStart(model) else { return }
        selection = model
        chats.stop()
        // A local file can have changed since the last listing. Filter the original choices
        // against the preparation actually used for the start.
        server.start(model, settings: model.hasPrefix("/") ? requestedSettings(for: model) : settings(for: model))
    }

    func stop() {
        chats.stop()
        server.stop()
    }

    /// Chooses a cooling mode. The choice is kept for every later start; where a model starts or
    /// runs, the fans change now.
    func setFanMode(_ mode: FanMode) {
        let mode = mode.launchable(fanless: fanless)
        guard mode != fanMode else { return }
        fanMode = mode
        defaults.set(mode.rawValue, forKey: Preference.fanMode)
        fanRetry?.cancel()
        fanRetry = nil
        smartPolicy = SmartFanPolicy()
        fanProblem = nil
        fanModeChanged()
    }

    /// Ask again whether ThermalForge is there, as after installing it or waking its daemon, and
    /// apply the chosen mode again now that it is.
    func rescanFanControl() {
        Task {
            await checkFanControl()
            guard fanControlAvailable == true else { return }
            fanProblem = nil
            fanModeChanged()
        }
    }

    func checkFanControl() async {
        let availability = await fanControl.availability()
        fanControlAvailable = availability.available
        fanControlDetail = availability.detail
    }

    /// The fans to use as a model starts, serves, stops or fails. Default gives them back; Max
    /// holds full speed; Smart leaves them with macOS until a request actually needs airflow.
    private func fanPhaseChanged() {
        guard !fanless else { return }
        switch server.phase {
        case .starting:
            smartPolicy = SmartFanPolicy()
            applyModeWhileStarting()
        case .ready:
            switch fanMode {
            case .default: if fanNeedsRestore { applyFanAction(.automatic) }
            case .smart: fanStatusChanged()
            case .max: if !fanNeedsRestore { applyFanAction(.maximum) }
            }
        case .stopped, .failed:
            smartPolicy = SmartFanPolicy()
            if fanNeedsRestore { applyFanAction(.automatic) }
        case .stopping:
            break
        }
    }

    private func fanModeChanged() {
        guard !fanless else { return }
        switch server.phase {
        case .starting:
            applyModeWhileStarting()
        case .ready:
            switch fanMode {
            case .default: if fanNeedsRestore { applyFanAction(.automatic) }
            case .smart:
                smartPolicy = SmartFanPolicy()
                if server.activity.running > 0 { fanStatusChanged() }
                else if fanNeedsRestore { applyFanAction(.automatic) }
            case .max: applyFanAction(.maximum)
            }
        case .stopped, .failed, .stopping:
            // No model is active, so return any hold from the previous one whichever mode is
            // selected for the next start. A failed release stays retryable without starting it.
            if fanNeedsRestore { applyFanAction(.automatic) }
        }
    }

    /// What a changed mode does to the fans while a model is starting, where Smart cannot tell
    /// work from idleness yet and so behaves as Default does.
    private func applyModeWhileStarting() {
        switch fanMode {
        case .default, .smart:
            if fanNeedsRestore { applyFanAction(.automatic) }
        case .max: applyFanAction(.maximum)
        }
    }

    /// One ready server's status: Smart holds the fans only while a request is running, and hands
    /// them straight back to macOS after a short grace once it ends. The policy returns at most
    /// one command, so a steady state sends none.
    private func fanStatusChanged() {
        guard fanMode == .smart, server.phase == .ready, !fanless else { return }
        let busy = server.activity.running > 0
        if let action = smartPolicy.update(busy: busy, thermal: server.thermalState, at: .now) {
            applyFanAction(action)
        }
    }

    /// A chat request is leaving now: raise the fans before the first token, rather than waiting
    /// up to a status poll to learn that the model is working.
    private func fanAnticipateWork() {
        guard fanMode == .smart, server.phase == .ready, !fanless else { return }
        if let action = smartPolicy.anticipate(at: .now) {
            applyFanAction(action)
        }
    }

    private func applyFanAction(_ action: FanAction) {
        guard !fanless else { return }
        if action.isHold { fanHoldRequested = true }
        fanRequest += 1
        let request = fanRequest
        fanApplying = true
        fanCommand?.cancel()
        fanCommand = Task { [fanControl] in
            let result = await fanControl.apply(action)
            guard request == self.fanRequest else { return }
            self.fanApplying = false
            if result.ok {
                self.fanEngaged = action.isHold
                self.fanHoldRequested = action.isHold
                self.fanProblem = nil
                // Only a held target proves the daemon is there: an automatic release can
                // succeed through ThermalForge's CLI while its daemon is not answering.
                if action.isHold { self.fanControlAvailable = true }
                self.fanRetry?.cancel()
                self.fanRetry = nil
            } else {
                // Keep the hold flags: a maximum request may have reached the hardware even when
                // its reply did not, and a failed automatic must be retried on stop or quit.
                self.fanProblem = result.message
                if case .speed = action { self.smartPolicy.failed() }
                self.scheduleFanRetry(action)
            }
        }
    }

    /// A failed hold or release is tried again after a pause, while the app is still running. A
    /// failed Smart command is retried by the next status instead, so a changed thermal reading wins.
    private func scheduleFanRetry(_ action: FanAction) {
        guard fanNeedsRestore else { return }
        fanRetry?.cancel()
        fanRetry = Task { [weak self] in
            try? await Task.sleep(for: .seconds(5))
            guard !Task.isCancelled, let self, !self.fanApplying else { return }
            switch action {
            case .maximum:
                if self.fanMode == .max, self.server.running { self.applyFanAction(.maximum) }
            case .automatic:
                if self.fanNeedsRestore { self.applyFanAction(.automatic) }
            case .speed:
                if self.server.phase == .ready { self.fanStatusChanged() }
                else if self.fanNeedsRestore { self.applyFanAction(.automatic) }
            }
        }
    }

    /// Starts `model` again with the launch options its failure asks for, or without the projector
    /// or draft chosen for it, or takes it off the list (`Server.remedy`).
    func retry(_ model: String, with remedy: Server.Remedy) {
        switch remedy {
        case .memoryLimit(let limit): options["--max-memory"] = limit
        case .autoContext: options["--max-context"] = nil
        case .without(let projector, let draft):
            if projector { modelFiles[model]?.projector = nil }
            if draft { modelFiles[model]?.draft = nil }
        case .removeFromList:
            server.dismissFailure()
            return removeLocal(model)
        }
        start(model)
    }

    /// The model Stop names, while a server runs: the one a switch goes to, else the one that runs;
    /// and whether Stop does anything now, which it doesn't once a stop with no switch is under way.
    var stopItem: (model: String, enabled: Bool)? {
        guard server.running, let model = server.next ?? server.model else { return nil }
        return (model, !(server.phase == .stopping && server.next == nil))
    }

    /// The model the menus check; none once it failed, so that choosing it starts it again.
    var checkedModel: String? {
        if let next = server.next { return next }
        return server.phase == .starting || server.phase == .ready ? server.model : nil
    }

    /// What choosing `model` in the menu bar's panel or the composer does: starts it, or switches to
    /// it from the one that runs; the one checked goes on as it is.
    func choose(_ model: String) {
        guard model != checkedModel else { return }
        start(model)
    }

    func download(_ model: String) {
        guard ready else { return }
        installer.start(model, textOnly: settings(for: model).textOnly)
    }

    /// What quitting now would cut off.
    struct QuitCost {
        var model: String?
        var requests = 0
        var download: String?
        var programs = 0

        /// A line for each loss, for the question a quit asks; nil where there is none, and the
        /// app quits at once.
        var message: String? {
            var lines: [String] = []
            if requests > 0, let model {
                lines.append("\(model) is answering \(requests == 1 ? "a request" : "\(requests) requests").")
            }
            if let download {
                lines.append("\(download) is still downloading. If you quit, it stops. Download it again later to go on: the files it finished are kept.")
            }
            if programs > 0 {
                lines.append(programs == 1 ? "A terminal is running a program." : "\(programs) terminals are running programs.")
            }
            return lines.isEmpty ? nil : lines.joined(separator: "\n\n")
        }
    }

    var quitCost: QuitCost {
        // The status is asked as seldom as every 10 s; the requests the server's log has started
        // and not ended count at once.
        let live = server.requests.count(where: \.running)
        let requests = server.phase == .ready ? max(server.activity.running, live, chats.streaming == nil ? 0 : 1) : 0
        // A download, or a check's update, stops with its finished files kept; a deletion ends first.
        let downloading = installer.running && (installer.work.isDownload || installer.progress != nil)
        return QuitCost(model: server.model.map(displayName(of:)), requests: requests,
                        download: downloading ? installer.model.map(displayName(of:)) : nil, programs: drawer.runningPrograms)
    }

    /// Stops all the app started, and starts nothing after.
    func quit() {
        quitting = true
        chats.quit()
        drawer.endAll()
        // Fans pinned for a model must not outlive the app. The stop below would restore them on
        // its own; asking now also covers a model that has already stopped, and a maximum request
        // whose reply was lost.
        if fanNeedsRestore { applyFanAction(.automatic) }
        // A deletion cut short would leave files no one uses: the quit waits for it.
        if installer.work != .removal { installer.cancel() }
        server.stop()
        cachedInstaller?.stop(SIGINT, killAfter: .seconds(5))
    }

    /// What the composer counts; nil while a reply streams, there is nothing to count, or the draft can't go.
    var contextRequest: ChatContext.Request? {
        guard let target, let limit = target.context, limit > 0, chats.streaming == nil, attachmentProblem == nil else { return nil }
        let history = chats.current?.messages ?? []
        let text = draft.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !history.isEmpty || !text.isEmpty || !draft.attachments.isEmpty else { return nil }
        return ChatContext.Request(history: history, text: text, attachments: draft.attachments, target: target,
                                   started: server.since, files: chats.attachments, conversation: chats.selection)
    }

    /// Whether the composer shows its ring, whatever has been counted, so that only its figure changes.
    var showsContext: Bool {
        guard let limit = target?.context, limit > 0 else { return false }
        return !(chats.current?.messages ?? []).isEmpty || !draft.isEmpty
    }

    /// The next prompt's count, or the last one while that is counted; nil for a chat not counted yet.
    var contextUsage: ContextUsage? {
        guard showsContext, let target else { return nil }
        return chatContext.shown(in: chats.selection, history: chats.current?.messages ?? [], target: target,
                                 started: server.since)
    }

    /// Whether the draft can go, as far as the app knows; the server checks it too.
    var canSendDraft: Bool {
        guard !draft.isEmpty, draft.attaching == 0, server.answers, chats.streaming == nil,
              attachmentProblem == nil else { return false }
        return overflow == nil
    }

    /// Why the draft's attachments can't go to the model that runs, with those of the open chat
    /// (`attachmentProblem(_:earlier:vision:limits:)`).
    var attachmentProblem: String? {
        Self.attachmentProblem(draft.attachments, earlier: chats.current?.messages.flatMap { $0.attachments ?? [] } ?? [],
                               vision: server.acceptsImages, limits: server.limits)
    }

    /// Why `attachments` can't go, alone or with `earlier`, which each message sends again; nil when they can.
    nonisolated static func attachmentProblem(_ attachments: [Attachment], earlier: [Attachment] = [], vision: Bool,
                                              limits: Server.Limits?) -> String? {
        guard !attachments.isEmpty else { return nil }
        let pdfs = attachments.filter { $0.kind == .pdf }
        guard vision else { return pdfs.isEmpty ? "This model can’t see images" : "This model can’t read PDFs" }
        guard let limits else { return nil }
        if let pdf = pdfs.first(where: { $0.bytes > limits.pdf_bytes }) {
            return "\(pdf.name ?? "This PDF") is larger than the model’s \(Format.size(Int64(limits.pdf_bytes))) limit"
        }
        if let pdf = pdfs.first(where: { ($0.pages ?? 0) > limits.pdf_pages }) {
            return "\(pdf.name ?? "This PDF") has more than the model’s \(limits.pdf_pages) pages"
        }
        if attachments.contains(where: { $0.kind == .image && $0.bytes > limits.image_bytes }) {
            return "An image is larger than the model’s \(Format.size(Int64(limits.image_bytes))) limit"
        }
        // A new chat leaves the earlier ones behind.
        return problem(together: attachments, "These", limits)
            ?? problem(together: earlier + attachments, "This chat’s", limits).map { $0 + ". Start a new chat to attach more." }
    }

    /// Why one request can't take `all`, named by `whose`; a PDF's pages count among its images, and base64 makes all a third larger.
    nonisolated private static func problem(together all: [Attachment], _ whose: String, _ limits: Server.Limits) -> String? {
        let pdfs = all.filter { $0.kind == .pdf }
        let pages = pdfs.reduce(0) { $0 + ($1.pages ?? 1) }
        if pdfs.reduce(0, { $0 + $1.bytes }) > limits.pdf_bytes {
            return "\(whose) PDFs are larger together than the model’s \(Format.size(Int64(limits.pdf_bytes))) limit"
        }
        if all.count - pdfs.count + pages > limits.images {
            return "\(whose) images and PDF pages are more than the model’s \(limits.images)"
        }
        if pages > limits.pdf_pages { return "\(whose) PDFs have more pages together than the model’s \(limits.pdf_pages)" }
        if (all.reduce(0) { $0 + $1.bytes } + 2) / 3 * 4 > limits.request_bytes {
            return "\(whose) attachments are larger than one message to the model takes"
        }
        return nil
    }

    /// The count of the next prompt when the model's context cannot hold it; nil while it fits or
    /// is not yet counted.
    var overflow: ContextUsage? {
        contextRequest.flatMap(chatContext.usage(for:)).flatMap { $0.fits ? nil : $0 }
    }

    /// A draft the composer said to start a new chat for goes with it; every other stays in its chat (`Draft.carry`).
    func newChat() {
        let open = chats.selection
        let alone = Self.attachmentProblem(draft.attachments, vision: server.acceptsImages, limits: server.limits)
        let carried = overflow != nil || (attachmentProblem != nil && alone == nil)
        chats.newChat()
        if carried { draft.carry(from: open) }
    }

    /// Deletes the conversations of `ids` (`ChatStore.delete`), and their drafts.
    func delete(_ ids: Set<UUID>) {
        chats.delete(ids)
        draft.forget(ids)
    }

    /// A new chat shows only once the server has taken its message; one that comes back returns to its chat's draft.
    func sendDraft() {
        guard canSendDraft, let target else { return }
        fanAnticipateWork()
        let message = draft.message, chat = chats.selection
        chats.send(message.text, attachments: message.attachments, to: target) { [weak self] refused in
            self?.draft.restore(refused)
        } shown: { [weak self] in
            self?.draft.take(from: chat)
        }
    }

    /// Asks the running model again for the open conversation's last answer.
    func retry() {
        guard let target else { return }
        fanAnticipateWork()
        chats.retry(with: target) { [weak self] refused in self?.draft.restore(refused) }
    }

    private var target: ChatTarget? {
        guard server.phase == .ready, let model = server.model else { return nil }
        return ChatTarget(url: server.settings.url, model: model, acceptsImages: server.acceptsImages, effort: effort,
                          context: server.context, apiKey: server.settings.apiKey)
    }

    /// The reasoning effort messages to the model that runs ask for, as chosen for it; empty for
    /// its default.
    var effort: String {
        get {
            access(keyPath: \.effort)
            let efforts = defaults.dictionary(forKey: Preference.efforts) as? [String: String]
            return server.model.flatMap { efforts?[$0] } ?? ""
        }
        set {
            guard let model = server.model else { return }
            withMutation(keyPath: \.effort) {
                var efforts = defaults.dictionary(forKey: Preference.efforts) as? [String: String] ?? [:]
                efforts[model] = newValue.isEmpty ? nil : newValue
                defaults.set(efforts, forKey: Preference.efforts)
            }
        }
    }

    /// The folder the coding agents work in, the last one chosen; none before the first.
    var agentFolder: URL? {
        get {
            access(keyPath: \.agentFolder)
            return defaults.url(forKey: Preference.agentFolder)
        }
        set { withMutation(keyPath: \.agentFolder) { defaults.set(newValue, forKey: Preference.agentFolder) } }
    }

    /// Asks for the folder the coding agents work in, from the last one; whether one was chosen.
    /// `missing` says the last one is gone.
    @discardableResult
    func chooseAgentFolder(missing: Bool = false) -> Bool {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.prompt = "Choose"
        let gone = missing ? agentFolder.map { "“\($0.lastPathComponent)” can’t be found. " } ?? "" : ""
        panel.message = gone + "Choose the project folder the coding agents work in."
        panel.directoryURL = agentFolder
        NSApp.activate()
        guard panel.runModal() == .OK, let folder = panel.url else { return false }
        agentFolder = folder
        return true
    }

    /// Opens `agent` on the model that serves, in a new terminal of the window's drawer, in the
    /// agents' folder, which it asks for the first time; that terminal holds the server's API key.
    func open(_ agent: Agent) {
        // A folder renamed, deleted or on a disk no longer there is asked for again: the shell
        // would start in `/`.
        let exists = agentFolder.map { (try? $0.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true } ?? false
        guard exists || chooseAgentFolder(missing: agentFolder != nil), let folder = agentFolder else { return }
        var environment = runtime.userEnvironment
        environment["SPLASH_API_KEY"] = server.settings.apiKey
        drawer.add(TerminalSession(shell: drawer.shell(), environment: environment, folder: folder,
                                   typing: agent.command(runtime: runtime, port: server.settings.port)))
        showDrawer(.terminal)
        NSApp.activate()
    }

    func copyAPIAddress() {
        NSPasteboard.put(apiAddress)
    }

    /// The model's API address, as Copy API Address gives it.
    var apiAddress: String {
        let settings = server.running ? server.settings : options
        return settings.address().appending(path: "v1").absoluteString
    }

    /// Only the latest listing counts, and the model that runs stays listed as it was; `picking` is picked once it is done.
    @discardableResult
    func refresh(picking model: String? = nil) -> Task<Void, Never> {
        let runtime = runtime
        let paths = localModels
        let files = modelFiles
        let downloads = downloaded.map(\.path)
        let textOnly = options["--language-only"]
        if let model { picking = model }
        listings += 1
        let count = listings
        let task = Task {
            let (found, gone) = await Task.detached {
                let models = runtime.installedModels() + paths.map { path in
                    var local = InstalledModel.local(path)
                    var settings = ServeSettings(projector: files[path]?.projector, draft: files[path]?.draft, lora: files[path]?.lora)
                    settings["--language-only"] = textOnly
                    if !local.missing, let prepared = runtime.preparedLocal(path, settings: settings) {
                        local.family = prepared.family
                        local.quantizableWeights = prepared.quantizableWeights
                        local.reasoning = prepared.reasoning
                    }
                    return local
                }
                return (models, Set(downloads.filter { !FileManager.default.fileExists(atPath: $0) }))
            }.value
            guard count == listings else { return }
            if missingDownloads != gone { missingDownloads = gone }
            let whole = { (model: InstalledModel) in model.missingFrom == nil }
            let kept = listedModels.filter { model in
                server.running && server.model == model.id && whole(model)
                    && !found.contains { $0.id == model.id && whole($0) }
            }
            let all = found.filter { model in !kept.contains { $0.id == model.id } } + kept
            let rank = { (id: String) in self.catalog.variants.firstIndex { $0.id == id } ?? Int.max }
            let listed = all.filter { !$0.local }.sorted { (rank($0.id), $0.id) < (rank($1.id), $1.id) }
                + all.filter(\.local)
            if listed != listedModels { listedModels = listed }
            if let arriving, listed.contains(where: { $0.id == arriving && whole($0) }) { self.arriving = nil }
            if let picked = picking {
                picking = nil
                selection = picked
            }
        }
        listing = task
        return task
    }

    /// Waits for the latest listing of the models (`refresh`) to be done.
    func listed() async {
        while let task = listing {
            await task.value
            if task == listing { return }
        }
    }

    private var localModels: [String] {
        get { defaults.stringArray(forKey: Preference.localModels) ?? [] }
        set { defaults.set(newValue, forKey: Preference.localModels) }
    }

    /// Adds model files on this Mac, a GGUF file or a model's folder, and picks them: Start has
    /// Splash prepare them, and says why if it cannot serve them.
    func addLocal(_ url: URL) {
        if !localModels.contains(url.path) { localModels.append(url.path) }
        refresh(picking: url.path)
    }

    /// Takes model files off the list, and what they started with; the files stay where they are.
    func removeLocal(_ path: String) {
        if case .component(_, let target) = installer.work, target == path {
            installer.cancel()
            installer.dismiss()
        }
        localModels.removeAll { $0 == path }
        modelFiles[path] = nil
        refresh()
    }

    /// File overrides belong to one model. Only a local GGUF can supply its own projector.
    struct ModelFiles: Equatable {
        var projector: String?
        var draft: String?
        var lora: String?
        var chatTemplate: String?
    }

    var modelFiles: [String: ModelFiles] = [:] {
        didSet {
            guard oldValue != modelFiles else { return }
            let kept = modelFiles.filter { $0.value != ModelFiles() }.mapValues {
                ["projector": $0.projector, "draft": $0.draft, "lora": $0.lora,
                 "chatTemplate": $0.chatTemplate].compactMapValues { $0 }
            }
            defaults.set(kept, forKey: Preference.localModelFiles)
            if localModels.contains(where: { oldValue[$0] != modelFiles[$0] }) { refresh() }
        }
    }

    private static func keptModelFiles(_ defaults: UserDefaults) -> [String: ModelFiles] {
        let kept = defaults.dictionary(forKey: Preference.localModelFiles) as? [String: [String: String]] ?? [:]
        return kept.mapValues {
            ModelFiles(projector: $0["projector"], draft: $0["draft"], lora: $0["lora"], chatTemplate: $0["chatTemplate"])
        }
    }

    /// The download history is independent of any model's current override.
    private var downloaded: [InstalledComponent]
    /// The folders of the history that the last listing did not find, as on a disk not connected.
    private var missingDownloads: Set<String> = []

    func components(_ kind: ModelComponent) -> [InstalledComponent] {
        downloaded.filter { $0.kind == kind && !missingDownloads.contains($0.path) }
    }

    func componentPath(_ kind: ModelComponent, for model: String) -> String? {
        switch kind {
        case .draft: modelFiles[model]?.draft
        case .lora: modelFiles[model]?.lora
        }
    }

    func setComponent(_ kind: ModelComponent, path: String?, for model: String) {
        guard componentPath(kind, for: model) != path else { return }
        switch kind {
        case .draft: modelFiles[model, default: ModelFiles()].draft = path
        case .lora: modelFiles[model, default: ModelFiles()].lora = path
        }
    }

    func downloadComponent(_ kind: ModelComponent, repo: String, for model: String) {
        guard ready, !installer.running, isInstalled(model) else { return }
        installer.start(repo, .component(kind, model: model))
    }

    private func didDownload(_ component: InstalledComponent, for model: String) {
        guard ready, isInstalled(model) else { return }
        let latest = [component] + downloaded.filter {
            $0.kind != component.kind || ($0.repo != component.repo && $0.path != component.path)
        }
        downloaded = latest
        if let data = try? PropertyListEncoder().encode(latest) {
            defaults.set(data, forKey: Preference.components)
        }
        setComponent(component.kind, path: component.path, for: model)
        refresh()
    }

    /// Combine the model’s own files with the launch options its family supports.
    func settings(for model: String) -> ServeSettings {
        let family = family(of: model)
        var settings = requestedSettings(for: model).usable(by: family)
        settings.takesWeights = family.uses("--weights")
        return settings
    }

    private func requestedSettings(for model: String) -> ServeSettings {
        var settings = options
        let files = modelFiles[model]
        if model.hasPrefix("/") { settings.projector = files?.projector }
        settings.draft = files?.draft
        settings.lora = files?.lora
        settings.chatTemplate = files?.chatTemplate
        return settings
    }

    /// Not the model that runs, and nothing during a download, a preparation or the look through the Hugging Face cache.
    func canDelete(_ model: String) -> Bool {
        ready && !installer.running && !serving(model) && server.phase != .starting && server.next == nil
            && !findingCachedModels
    }

    /// Deletes every installation of `model`, with the files nothing else uses.
    func delete(_ model: String) {
        guard canDelete(model) else { return }
        installer.start(model, .removal)
    }

    /// Asks the Hub whether `model` or its draft has moved on, and installs what has, as its
    /// download did: the starts skip that question (`--offline`).
    func checkForUpdates(_ model: String) {
        guard ready, !serving(model) else { return }
        installer.start(model, .check, textOnly: settings(for: model).textOnly)
    }

    /// The models installed text only whose family serves images now; a check for updates gives them the tower.
    var awaitingVision: [InstalledModel] {
        installed.filter { model in
            guard !model.textOnly, !settings(for: model.id).textOnly,
                  let family = model.family.flatMap({ families[$0] }), family.uses("--language-only")
            else { return false }
            return model.towerless || model.refusedTowerSources.map { $0 < family.towerSources ?? 0 } == true
        }
    }

    /// The models with a draft their family named before its own; a check for updates installs the family's.
    var awaitingDraft: [InstalledModel] {
        installed.filter { model in
            guard modelFiles[model.id]?.draft == nil else { return false }
            let textOnly = settings(for: model.id).textOnly
            guard let draft = textOnly == model.textOnly ? model.draft : textOnly ? model.textOnlyDraft : nil,
                  let family = model.family.flatMap({ families[$0] })
            else { return false }
            return family.formerDrafts?.contains(draft) == true
        }
    }

    func isInstalled(_ model: String) -> Bool {
        installed.contains { $0.id == model }
    }

    /// Picks the model downloaded, for the user to start, its suggestion away until it is listed.
    private func didInstall(_ model: String) {
        arriving = model
        refresh(picking: model)
        if NSApp?.isActive == false { NSApp.requestUserAttention(.informationalRequest) }
    }

    /// Whether the app at `bundle` runs from the disk image or a translocated copy: its path then
    /// changes on every launch and its volume may go away while a model runs.
    static func mustMoveToApplications(_ bundle: URL) -> Bool {
        guard bundle.pathExtension == "app" else { return false }
        return bundle.path.contains("/AppTranslocation/")
            || (try? bundle.resourceValues(forKeys: [.volumeIsReadOnlyKey]).volumeIsReadOnly) == true
    }
}
