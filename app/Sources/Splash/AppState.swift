import AppKit
import Foundation
import Observation

/// What the app's window and menus show: the runtime, the server, downloads, the models and the
/// conversations.
@MainActor @Observable
final class AppState {
    /// The window's two parts: the Server, where models download, start and change, which the
    /// button at the toolbar's end opens, and the Chat with the model that runs. The window opens
    /// on the Server.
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
    /// The transcription server an installed audio model runs beside the chat model when it is
    /// chosen for voice input.
    let voiceServer: Server
    let installer: Installer
    let catalog: Catalog
    let chats: ChatStore
    /// The count of the next prompt, which the composer's ring shows.
    let chatContext = ChatContext()
    /// The message being written in each chat, kept while the window shows something else.
    let draft: Draft
    /// The audio file, options and transcript of the Transcription screen.
    let transcription = TranscriptionStore()
    /// Live dictation from the Mac's microphone into the chat composer.
    let dictation = Dictation()
    /// The local computer-use session the floating overlay starts.
    let computerUse = ComputerUseStore()
    /// How the chat composer's voice input works: `VoiceInputMode.localMacID` for the Mac's
    /// speech recognition, or an installed transcription model's ID (`voiceInputMode` resolves it
    /// to the mode in use).
    var voiceInput: String {
        didSet {
            guard voiceInput != oldValue else { return }
            defaults.set(voiceInput, forKey: Preference.voiceInput)
            if dictation.isActive { dictation.stop() }
            if voiceServer.running && voiceServer.model != voiceInput { voiceServer.stop() }
        }
    }
    /// Whether the floating Computer Use panel shows.
    var showsComputerUsePanel = false
    /// The open conversation's page, kept while the window shows something else, so that the Chat
    /// shows again at once.
    let transcript: Transcript
    /// Whether the Chat shows its sidebar, as the toolbar's button and ⌘B have it, from one launch
    /// to the next.
    var showsSidebar: Bool {
        didSet { defaults.set(showsSidebar, forKey: Preference.sidebar) }
    }
    /// The terminals and logs under the window's content, whether they show, as ⌘J has it, and
    /// the height the user dragged them to.
    let drawer: Drawer
    var showsDrawer = false
    var drawerHeight: CGFloat = 280
    /// The models on this Mac to pick from, as last listed (`refresh`): those of a family the runtime
    /// serves (`families`). A model of another, which a newer or development build of Splash installs
    /// into the models folder every Splash on the Mac shares, can only fail to start: it is left
    /// out, as a model whose files are gone is. Model files on this Mac not prepared yet have no
    /// family until a start prepares them, and stay; so does every model until the runtime says
    /// which families it serves.
    var installed: [InstalledModel] {
        guard !families.isEmpty else { return listedModels }
        return listedModels.filter { model in model.family.map { families[$0] != nil } ?? true }
    }
    /// The models on this Mac as last listed, of every family.
    private var listedModels: [InstalledModel] = []
    /// What each model family the runtime serves makes of the launch options, by its name, as the
    /// runtime reports it at launch; none before, or where the report failed: every option then
    /// shows and passes, and every model is offered.
    private(set) var families: [String: ModelFamily] = [:]
    private(set) var blocker: Blocker?
    /// Whether the checks of `launch` are done; nothing starts before.
    private(set) var launched = false
    /// What `launch` waits for while it stops what an earlier run of the app left running, which
    /// can take some seconds; the window says it under its spinner.
    private(set) var launchWait: String?
    /// Whether the window is open, and the menu bar's panel; while neither is, the server's status
    /// is asked less often (`Server.unwatched`). The menus' commands of the window open it where
    /// it is closed (`SplashCommands`).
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
    init(runtime: Runtime, folders: Folders, keychain: Keychain, defaults: UserDefaults, shell: @escaping () -> Shell) {
        self.runtime = runtime
        self.keychain = keychain
        self.defaults = defaults
        showsSidebar = defaults.object(forKey: Preference.sidebar) as? Bool ?? true
        options = ServeSettings.current(defaults)
        voiceInput = defaults.string(forKey: Preference.voiceInput) ?? VoiceInputMode.localMacID
        modelFiles = Self.keptModelFiles(defaults)
        downloaded = defaults.data(forKey: Preference.components).flatMap {
            try? PropertyListDecoder().decode([InstalledComponent].self, from: $0)
        } ?? []
        drawer = Drawer(shell: shell)
        chats = ChatStore(folder: folders.chats)
        draft = Draft(files: chats.attachments, kept: chats.drafts) { [chats] in chats.selection }
        server = Server(runtime: runtime, log: folders.logs.appending(path: "server.log"), defaults: defaults)
        let voice = Server(runtime: runtime, log: folders.logs.appending(path: "voice-input.log"), defaults: defaults,
                           recordKey: Preference.voiceServerPID)
        voice.unwatched = true
        voiceServer = voice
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
        }
        // The GPU use set while the engine recovered, which the server could not give it then.
        server.recovered = { [weak self] in self?.shareGpu() }
        // Asked from the page, which then has the keyboard: the composer takes it back.
        transcript.askAgain = { [weak self] in
            self?.retry()
            self?.draft.focus()
        }
        readKey()
        refresh()
    }

    /// Whether the app runs on this Mac and has done its checks: the window then shows the Server
    /// and the Chat.
    var available: Bool { launched && blocker == nil }

    /// Whether models can download, and start where the Keychain gives the API key (`canStart`).
    var ready: Bool { available && !quitting }

    /// Whether `model` can start now, or the one that runs give way to it: the app is ready, the
    /// Keychain gives the API key (`keyProblem`), and `model` is not being deleted. `start` asks
    /// it, and so do the Server's buttons, the menu bar's panel and the composer's model menu, of
    /// each model they start.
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

    /// Whether the app runs something it must stop or wait for before it quits.
    var busy: Bool { server.running || installer.running || cachedInstaller != nil }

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

    /// What the family of `model`, a listed one, makes of the launch options; unknown for model
    /// files on this Mac not prepared yet, or before the runtime has reported its families. Only a
    /// model whose record says Weights set to Auto would load some of its weights otherwise can use
    /// that option, and Thinking offers what its record says its chat template renders.
    func family(of model: String?) -> ModelFamily {
        let listed = installed.first { $0.id == model }
        // The assembly describes the original template only.
        let custom = model.flatMap { modelFiles[$0]?.chatTemplate } != nil
        return (listed?.family.flatMap { families[$0] } ?? .unknown)
            .weights(quantizable: listed?.quantizableWeights).thinking(custom ? nil : listed?.reasoning)
    }

    /// The name to show for model `id`; its variant tells installed variants of a model apart.
    func displayName(of id: String) -> String {
        let name = catalog.name(of: id)
        guard installed.filter({ catalog.name(of: $0.id) == name }).count > 1 else { return name }
        return "\(name) (\(Catalog.variant(of: id)))"
    }

    /// Checks this Mac and the app's location, waits for the list of the models on it and for the
    /// families the runtime serves, which pick those it offers, stops what the app left running last
    /// time, and then, in the background, installs the models the Hugging Face cache holds.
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
        await listed()
        await installer.stopLeftover { self.launchWait = "Stopping the download Splash left running…" }
        await server.stopLeftover { self.launchWait = "Stopping the model Splash left running…" }
        await voiceServer.stopLeftover {
            self.launchWait = "Stopping the voice input model Splash left running…"
        }
        families = await served.value
        server.families = families
        voiceServer.families = families
        launchWait = nil
        installCached()
    }

    /// Installs, without downloading, the models other tools or a source checkout of Splash left
    /// in the Hugging Face cache that Splash serves (`install/cached.py`), then lists them.
    private func installCached() {
        // First the records of the installations an earlier release made, the model picked's
        // before the others', which takes a second; then the installations, which can take long.
        let null = URL(filePath: "/dev/null")
        let install = { [weak self] in
            guard let self else { return }
            // Once the app quits, the records' end starts no installations, which would hold the
            // quit up until they end, and lets go of the records' program, which `busy` still
            // counts.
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

    /// Keeps the options' API key in the Keychain where it differs from the one kept: as its field
    /// is left, as a start uses it and as the app quits, rather than at each key typed, which could
    /// have the Keychain ask each time.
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

    /// Toggles the floating Computer Use panel: it hides the regular Splash windows while open
    /// so the agent acts on other apps, and using it again closes the panel.
    func toggleComputerUse() {
        ComputerUsePanelController.shared.toggle(state: self)
    }

    /// Starts a computer-use task with the model running now. The overlay calls this from Start;
    /// tests exercise `ComputerUseStore` directly with fakes.
    func startComputerUse(_ task: String) {
        guard let target else {
            computerUse.note("Start a model first, then try again.")
            return
        }
        guard target.acceptsImages else {
            computerUse.note("The model running can’t see screenshots. Start a vision model for Computer Use.")
            return
        }
        dictation.stop()
        Task { await computerUse.run(task: task, target: target) }
    }

    /// Continues the computer-use session that stopped at the step limit.
    func resumeComputerUse() {
        guard let target else { return }
        dictation.stop()
        Task { await computerUse.resume(target: target) }
    }

    /// Stops the computer-use session and any dictation feeding its task field.
    func stopComputerUse() {
        computerUse.stop()
        dictation.stop()
    }

    /// Starts `model` with the launch options, stopping the one that runs first, where it can start
    /// now (`canStart`).
    func start(_ model: String) {
        keepKey()
        guard canStart(model) else { return }
        selection = model
        chats.stop()
        transcription.cancel()
        dictation.stop()
        computerUse.stop()
        voiceServer.stop()
        // A local file can have changed since the last listing. Filter the original choices
        // against the preparation actually used for the start.
        server.start(model, settings: model.hasPrefix("/") ? requestedSettings(for: model) : settings(for: model))
    }

    func stop() {
        chats.stop()
        transcription.cancel()
        dictation.stop()
        computerUse.stop()
        voiceServer.stop()
        server.stop()
    }

    /// The model the window serves, or the one picked before a start, when its family transcribes
    /// audio rather than chat; nil for a chat model or no model.
    var audioModel: String? {
        let model = server.running ? server.model : selection
        return model.flatMap { family(of: $0).isAudio ? $0 : nil }
    }

    /// Whether the window serves (or picked) an audio transcription model, which the Chat switch
    /// shows as the Transcription screen.
    var audioMode: Bool { audioModel != nil }

    /// The transcription models installed on this Mac that dictation can use: the audio families
    /// the runtime serves, such as Cohere Transcribe 2.
    var voiceModels: [InstalledModel] {
        installed.filter { !$0.missing && family(of: $0.id).isAudio }
    }

    /// How voice input works now: the Mac's speech recognition, or an installed audio model's
    /// transcription server. A model chosen before it was removed falls back to the Mac.
    var voiceInputMode: VoiceInputMode {
        if voiceInput != VoiceInputMode.localMacID, voiceModels.contains(where: { $0.id == voiceInput }) {
            return .model(voiceInput)
        }
        return .localMac
    }

    /// Transcribes `audio` with an installed audio `model` for voice input, starting that model's
    /// own transcription server beside the chat model when it isn't running yet.
    func transcribeDictation(_ audio: URL, with model: String) async throws -> String {
        guard !quitting else { throw VoiceInputError(message: "Splash is quitting.") }
        guard voiceModels.contains(where: { $0.id == model }) else {
            voiceServer.stop()
            throw VoiceInputError(message: "The voice input model isn’t installed. Choose another in Launch Options.")
        }
        let reusable = voiceServer.model == model && (voiceServer.phase == .ready || voiceServer.phase == .starting)
        if !reusable {
            voiceServer.stop()
            voiceServer.start(model, settings: ServeSettings(values: ["--port": String(freeLoopbackPort())]))
        }
        let deadline = ContinuousClock.now + .seconds(180)
        while true {
            try Task.checkCancellation()
            guard !quitting else { throw VoiceInputError(message: "Splash is quitting.") }
            if voiceServer.phase == .ready, voiceServer.model == model { break }
            if case .failed(let message) = voiceServer.phase {
                throw VoiceInputError(message: "\(displayName(of: model)) couldn’t start for voice input: \(message)")
            }
            if voiceServer.phase == .stopped {
                throw VoiceInputError(message: "The voice input model stopped before it was ready.")
            }
            if ContinuousClock.now >= deadline {
                throw VoiceInputError(message: "\(displayName(of: model)) took too long to start for voice input.")
            }
            try await Task.sleep(for: .milliseconds(100))
        }
        let data: Data
        do {
            data = try Data(contentsOf: audio)
        } catch {
            throw VoiceInputError(message: "Couldn’t read the recording: \(error.localizedDescription)")
        }
        let request: URLRequest
        do {
            request = try TranscriptionStore.makeRequest(
                server: voiceServer.settings, fileName: audio.lastPathComponent, data: data,
                fields: [("response_format", "json")]
            )
        } catch {
            throw VoiceInputError(message: error.localizedDescription)
        }
        do {
            let (responseData, response) = try await URLSession.shared.data(for: request)
            guard let http = response as? HTTPURLResponse else {
                throw VoiceInputError(message: "The transcription server gave no response.")
            }
            guard http.statusCode == 200 else {
                throw VoiceInputError(message: TranscriptionStore.errorMessage(from: responseData, status: http.statusCode))
            }
            return try TranscriptionStore.response(from: responseData).text
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as URLError where error.code == .cancelled {
            throw CancellationError()
        } catch let error as VoiceInputError {
            throw error
        } catch {
            throw VoiceInputError(message: error.localizedDescription)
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

    /// The model the menu bar's panel and the composer's model menu check: the one a switch goes
    /// to, else the one that starts or serves; none while it stops or once it failed, so that
    /// choosing it starts it again.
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
        installer.install(model, textOnly: settings(for: model).textOnly)
    }

    /// What quitting now would cut off: the requests the model answers, as its last status said
    /// (`Server.Activity.running`), or the Chat's reply as it streams; a download, which stops,
    /// its finished files kept; and the programs the drawer's terminals run. A model that idles,
    /// sleeps, starts or switches is no loss: quitting stops it, as it always does.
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
        // A download, or a check's update, stops, its finished files kept in the Hub cache for the
        // next ask to go on from; a check that has found nothing loses nothing,
        // and a deletion, quick, ends first.
        let downloading = installer.running && (installer.work.isDownload || installer.progress != nil)
        return QuitCost(model: server.model.map(displayName(of:)), requests: requests,
                        download: downloading ? installer.model.map(displayName(of:)) : nil, programs: drawer.runningPrograms)
    }

    /// Stops the download, the model and the installer of cached models, which the app waits for
    /// as it quits, and the drawer's terminals, and starts nothing after. The installer of cached
    /// models gets SIGINT, as Ctrl+C sends, and SIGKILL 5 s later.
    func quit() {
        quitting = true
        dictation.stop()
        computerUse.stop()
        voiceServer.stop()
        chats.quit()
        drawer.endAll()
        // A deletion cut short would leave files no one uses: the quit waits for it.
        if installer.work != .removal { installer.cancel() }
        server.stop()
        cachedInstaller?.stop(SIGINT, killAfter: .seconds(5))
    }

    /// The next prompt, the open conversation and the draft, for the composer to count; nil while
    /// a reply streams, there is nothing to count, or the draft can't go: a count would read and
    /// upload what the server refuses, at every pause in the typing.
    var contextRequest: ChatContext.Request? {
        guard let target, let limit = target.context, limit > 0, chats.streaming == nil, attachmentProblem == nil else { return nil }
        let history = chats.current?.messages ?? []
        let text = draft.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !history.isEmpty || !text.isEmpty || !draft.attachments.isEmpty else { return nil }
        return ChatContext.Request(history: history, text: text, attachments: draft.attachments, target: target,
                                   started: server.since, files: chats.attachments, conversation: chats.selection)
    }

    /// Whether the composer shows its ring: a model with a context runs, and the open chat has a
    /// prompt to count. Whether it is counted yet never decides it, so that the ring stays as
    /// chats open and their prompts are counted, and only its figure changes.
    var showsContext: Bool {
        guard let limit = target?.context, limit > 0 else { return false }
        return !(chats.current?.messages ?? []).isEmpty || !draft.isEmpty
    }

    /// The count the composer's ring shows: the next prompt's, or the last one of the open
    /// conversation while the next is counted or a reply streams; nil, an empty ring, for a chat
    /// not counted yet.
    var contextUsage: ContextUsage? {
        guard showsContext, let target else { return nil }
        return chatContext.shown(in: chats.selection, history: chats.current?.messages ?? [], target: target,
                                 started: server.since)
    }

    /// Whether the draft can go: its images are all attached, a model answers, no reply streams,
    /// and the model's context can hold the prompt, as far as it has been counted. A count not
    /// done, or failed, holds nothing back: the server checks the prompt too, and says so if it is
    /// too long.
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

    /// Why `attachments` can't go to a model with `vision` and `limits`: one it can't take, a PDF
    /// over its bytes or pages, or more than the request takes of them together, alone or with
    /// `earlier`, the attachments of the chat's earlier messages, which each of its messages sends
    /// again (`ChatClient.prompt`); nil when they can go, or the model doesn't say its limits.
    nonisolated static func attachmentProblem(_ attachments: [Attachment], earlier: [Attachment] = [], vision: Bool,
                                              limits: Server.Limits?) -> String? {
        guard !attachments.isEmpty else { return nil }
        let pdfs = attachments.filter { $0.kind == .pdf }
        guard vision else { return pdfs.isEmpty ? "This model can’t see images" : "This model can’t read PDFs" }
        guard let limits else { return nil }
        // What a request takes of attachments together: their PDFs' bytes and pages; images, each of
        // a PDF's pages one; and their bytes, sent as base64, a third larger.
        let pdfBytes = { (all: [Attachment]) in all.reduce(0) { $0 + ($1.kind == .pdf ? $1.bytes : 0) } }
        let pdfPages = { (all: [Attachment]) in all.reduce(0) { $0 + ($1.kind == .pdf ? $1.pages ?? 1 : 0) } }
        let images = { (all: [Attachment]) in all.reduce(0) { $0 + ($1.kind == .pdf ? $1.pages ?? 1 : 1) } }
        let encoded = { (all: [Attachment]) in (all.reduce(0) { $0 + $1.bytes } + 2) / 3 * 4 }
        guard let pdfBytesLimit = limits.pdf_bytes, let pdfPagesLimit = limits.pdf_pages,
              let imageBytesLimit = limits.image_bytes, let imagesLimit = limits.images,
              let requestBytesLimit = limits.request_bytes else { return nil }
        if let pdf = pdfs.first(where: { $0.bytes > pdfBytesLimit }) {
            return "\(pdf.name ?? "This PDF") is larger than the model’s \(Format.size(Int64(pdfBytesLimit))) limit"
        }
        if let pdf = pdfs.first(where: { ($0.pages ?? 0) > pdfPagesLimit }) {
            return "\(pdf.name ?? "This PDF") has more than the model’s \(pdfPagesLimit) pages"
        }
        if pdfBytes(attachments) > pdfBytesLimit {
            return "These PDFs are larger together than the model’s \(Format.size(Int64(pdfBytesLimit))) limit"
        }
        if attachments.contains(where: { $0.kind == .image && $0.bytes > imageBytesLimit }) {
            return "An image is larger than the model’s \(Format.size(Int64(imageBytesLimit))) limit"
        }
        if images(attachments) > imagesLimit {
            return "The images and PDF pages are more than the model’s \(imagesLimit)"
        }
        if pdfPages(attachments) > pdfPagesLimit {
            return "These PDFs have more pages together than the model’s \(pdfPagesLimit)"
        }
        if encoded(attachments) > requestBytesLimit {
            return "The attachments are larger than one message to the model takes"
        }
        // With the chat's earlier ones, which a new chat leaves behind.
        let carried = earlier + attachments
        if pdfBytes(carried) > pdfBytesLimit {
            return "This chat’s PDFs are larger together than the model’s \(Format.size(Int64(pdfBytesLimit))) limit. Start a new chat to attach more."
        }
        if images(carried) > imagesLimit {
            return "This chat’s images and PDF pages are more than the model’s \(imagesLimit). Start a new chat to attach more."
        }
        if pdfPages(carried) > pdfPagesLimit {
            return "This chat’s PDFs have more pages together than the model’s \(pdfPagesLimit). Start a new chat to attach more."
        }
        if encoded(carried) > requestBytesLimit {
            return "This chat’s attachments are larger than one message to the model takes. Start a new chat to attach more."
        }
        return nil
    }

    /// The count of the next prompt when the model's context cannot hold it; nil while it fits or
    /// is not yet counted.
    var overflow: ContextUsage? {
        contextRequest.flatMap(chatContext.usage(for:)).flatMap { $0.fits ? nil : $0 }
    }

    /// Opens a new chat. A draft the composer's note says to start a new chat for goes with it: one
    /// the open chat's context cannot hold (`overflow`), or whose attachments the model takes alone
    /// but not with the chat's earlier ones (`attachmentProblem`); every other draft stays in its
    /// chat (`Draft.carry`).
    func newChat() {
        dictation.stop()
        let open = chats.selection
        let alone = Self.attachmentProblem(draft.attachments, vision: server.acceptsImages, limits: server.limits)
        let carried = overflow != nil || (attachmentProblem != nil && alone == nil)
        chats.newChat()
        if carried { draft.carry(from: open) }
    }

    /// Deletes the conversations of `ids` (`ChatStore.delete`), and their drafts.
    func delete(_ ids: Set<UUID>) {
        if let selection = chats.selection, ids.contains(selection) { dictation.stop() }
        chats.delete(ids)
        draft.forget(ids)
    }

    /// Sends the draft to the running model. The composer gives the message up as it shows in its
    /// conversation (`ChatStore.send`): at once in an open one, and in a new chat, which has none,
    /// once the server has taken it and the chat opens. Until then the composer holds a new chat's
    /// first message as it was sent, so that a refusal leaves the window as it was, the composer
    /// saying why: with the chat opened and listed at Send, a refusal took the composer to the
    /// conversation's foot and back, and a row into the list and out. A message that comes back
    /// comes back to its chat's draft, and its chat, which the store opens again where another was
    /// opened meanwhile (`ChatStore.stream`).
    func sendDraft() {
        guard canSendDraft, let target else { return }
        dictation.stop()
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

    /// Lists the models installed here, the suggested ones first in the list's order, then the model
    /// files on this Mac the user added, measured, with the family of their preparation once
    /// prepared; the model that runs stays listed as it was while it runs, its files gone or taken
    /// off the list. It reads them off the main thread, as the Hugging Face cache may be on another
    /// volume and a folder picked large, and the list stays as it was until it is done; only the
    /// latest listing counts. `picking` is picked once that listing is done, as the pick of a model
    /// not listed falls to the first one listed (`selection`).
    @discardableResult
    func refresh(picking model: String? = nil) -> Task<Void, Never> {
        let runtime = runtime
        let paths = localModels
        let files = modelFiles
        let downloads = downloaded
        let textOnly = options["--language-only"]
        if let model { picking = model }
        listings += 1
        let count = listings
        let task = Task {
            let (found, cached) = await Task.detached {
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
                return (models, downloads.filter { FileManager.default.fileExists(atPath: $0.path) })
            }.value
            guard count == listings else { return }
            // A download can finish while this listing is still looking at the old folders.
            if downloaded == downloads && cached != downloads { downloaded = cached }
            let all = found + listedModels.filter { model in
                server.running && server.model == model.id && !found.contains { $0.id == model.id }
            }
            let rank = { (id: String) in self.catalog.variants.firstIndex { $0.id == id } ?? Int.max }
            let listed = all.filter { !$0.local }.sorted { (rank($0.id), $0.id) < (rank($1.id), $1.id) }
                + all.filter(\.local)
            if listed != listedModels { listedModels = listed }
            if let arriving, listed.contains(where: { $0.id == arriving }) { self.arriving = nil }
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
            installer.dismissFailure()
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

    func components(_ kind: ModelComponent) -> [InstalledComponent] {
        downloaded.filter { $0.kind == kind }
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
        installer.install(repo, .component(kind, model: model))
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

    /// Whether `model` can be deleted now: not the model that runs, which is deleted once it is
    /// stopped, nor during a download, while a start prepares its model's files, or while the
    /// Hugging Face cache is looked through for models.
    func canDelete(_ model: String) -> Bool {
        ready && !installer.running && !serving(model) && server.phase != .starting && server.next == nil
            && !findingCachedModels
    }

    /// Deletes `model`, a model Splash installed, with the files of it nothing else uses: every
    /// installation of it, Text only's too, whatever the launch options; one installed with Text
    /// only alone by that option, as the model alone names no installation then.
    func delete(_ model: String) {
        guard canDelete(model) else { return }
        if voiceInput == model { voiceInput = VoiceInputMode.localMacID }
        if voiceServer.model == model { voiceServer.stop() }
        installer.remove(model, textOnly: installed.first { $0.id == model }?.textOnly == true)
    }

    /// Asks the Hub whether `model` or its draft has moved on, and installs what has, as its
    /// download did: the starts skip that question (`--offline`).
    func checkForUpdates(_ model: String) {
        guard ready, !serving(model) else { return }
        installer.install(model, .check, textOnly: settings(for: model).textOnly)
    }

    /// The models installed text only, Text only off, whose family serves images: installations
    /// made before Splash served them (Inkling-2-Mini's before 1.7.3). A check for updates takes
    /// the vision tower in, as a start that reaches the Hub does (`_lacks_tower` in
    /// `install/upstream.py`); the app's starts ask the Hub nothing about the model (`--offline`).
    var awaitingVision: [InstalledModel] {
        installed.filter { model in
            model.towerless && !model.textOnly && !settings(for: model.id).textOnly
                && model.family.flatMap { families[$0] }?.uses("--language-only") == true
        }
    }

    /// The models whose installation a start serves, by Text only as set, has a draft their family
    /// named before its own (`former_drafts` in `install/families.py`), as Splash before 1.8.0
    /// installed Qwen4-35B-A3B's. A check for updates, which names that option as set, installs the
    /// family's own there, as a start that reaches the Hub does (`_resolve_draft` in
    /// `install/upstream.py`); the app's starts ask the Hub nothing about the model (`--offline`).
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
