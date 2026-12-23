import SwiftUI
import UniformTypeIdentifiers

/// The width of the Server screen's column.
private let column: CGFloat = 640

/// The Server screen, where the window opens, in two tabs. The language models: those on this Mac to
/// pick from, how they start, those to download, and, under them all, what runs with Start, Stop
/// and Switch. And the image and video models: those on this Mac, those to download, and, under
/// them, what makes images and videos with the one picked (`GenerationSections`, `GenerationBar`).
/// Language models start and change here, from the menu bar's panel (`MenuBarPanel`) and from the
/// composer (`EngineSlot`), with the same launch options and by the same rule
/// (`AppState.canStart`).
struct ServerView: View {
    @Environment(AppState.self) private var state
    @State private var download: DownloadTarget?
    @State private var signIn: SignIn?
    /// For pictures of the screen: the launch options' Advanced group and the request log open.
    var advanced = false

    var body: some View {
        GroupedPage(column: column) {
            Segments(selected: state.modelsTab, height: 28, pick: { state.modelsTab = $0 }, segments: [
                .init(title: "Language Models", value: .language),
                .init(title: "Image & Video", value: .media),
            ])
            .frame(maxWidth: .infinity)
            switch state.modelsTab {
            case .language: ServerSections(advanced: advanced, download: $download, signIn: $signIn)
            case .media: GenerationSections(download: $download, signIn: $signIn)
            }
        }
        .safeAreaInset(edge: .bottom, spacing: 0) {
            switch state.modelsTab {
            case .language: if !state.installed.isEmpty || state.server.running { ControlBar() }
            case .media: if let model = state.generationSelection { GenerationBar(model: model) }
            }
        }
        .onAppear(perform: look)
        // Back from another app, which can have made room, or have signed in to Hugging Face.
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in look() }
        .sheet(item: $download) { DownloadSheet(target: $0) }
        .sheet(item: $signIn) { SignInSheet(signIn: $0) }
    }

    /// Looks at the models there are, and at who is signed in to Hugging Face.
    private func look() {
        state.refresh()
        state.account.refresh()
    }
}

/// The language models' sections, in the hierarchy of its page (`GroupedPage`), where they change
/// shape as one: rows and sections fade in and out as the models, downloads and options change, the
/// rows after them moving along; as the server's stage changes too, as the rest of the window does
/// (`MainView`).
private struct ServerSections: View {
    @Environment(AppState.self) private var state
    let advanced: Bool
    @Binding var download: DownloadTarget?
    @Binding var signIn: SignIn?

    var body: some View {
        let suggestions = state.catalog.suggestions(memory: Catalog.memory)
        let installedNames = Set(state.installed.map { state.catalog.name(of: $0.id) })
        let available = suggestions.filter {
            !installedNames.contains($0.name) && $0.id != state.installer.model && $0.id != state.arriving
        }
        let first = state.installed.isEmpty
        let failed = if case .failed = state.server.phase { true } else { false }
        let warming = state.server.phase == .starting && state.server.step == .warming
        let installing = state.installs(in: .language)
        Group {
            if state.server.phase == .ready {
                ActivitySection(advanced: advanced)
            }
            // A model its check for updates is giving its tower or draft says so in the download's row.
            let awaitingVision = state.awaitingVision.filter { $0.id != state.installer.model }
            let awaitingDraft = state.awaitingDraft.filter { $0.id != state.installer.model }
            if first || failed || warming || installing || state.keyProblem != nil || !awaitingVision.isEmpty || !awaitingDraft.isEmpty {
                GroupedSection {
                    if let problem = state.keyProblem {
                        NoticeRow(title: "Splash can’t use its API key",
                                  message: "The Keychain says: \(problem) Allow Splash to use it, then try again.",
                                  action: ("Try Again", state.retryKey))
                    }
                    if case .failed(let message) = state.server.phase, let model = state.server.model {
                        // What its failure says would help: a start that would fit, or, for files on
                        // this Mac Splash can't serve, the start without the projector or draft
                        // chosen for them, else taking them off the list.
                        NoticeRow(title: "\(state.displayName(of: model)) ran into a problem", message: message,
                                  log: .server, dismiss: state.server.dismissFailure,
                                  action: state.server.remedy.map { remedy in (remedy.title, { state.retry(model, with: remedy) }) })
                    }
                    if warming { WarmupRow() }
                    if installing { InstallerNotices(signIn: $signIn) }
                    ForEach(awaitingVision) { model in
                        // One download at a time, and the model that runs is updated once stopped.
                        let serving = state.serving(model.id)
                        NoticeRow(quietSymbol: "photo", title: "\(state.displayName(of: model.id)) is installed text only",
                                  message: "Splash serves its images now. \(serving ? "Stop it, then update" : "Update") it to add its vision tower.",
                                  action: serving || !state.ready || state.installer.running
                                      ? nil : ("Update", { state.checkForUpdates(model.id) }))
                    }
                    ForEach(awaitingDraft) { model in
                        let serving = state.serving(model.id)
                        NoticeRow(quietSymbol: "hare", title: "\(state.displayName(of: model.id)) uses an older draft",
                                  message: "Splash has a new draft for it that accepts more tokens a step. \(serving ? "Stop it, then update" : "Update") it to download the draft.",
                                  action: serving || !state.ready || state.installer.running
                                      ? nil : ("Update", { state.checkForUpdates(model.id) }))
                    }
                    if installing && state.installer.running { DownloadRow() }
                } header: {
                    if first && state.findingCachedModels { findingModels }
                }
            }
            if !first {
                GroupedSection {
                    ForEach(state.installed) { model in
                        ModelRow(model: model) { download = .component($0, model: model.id) }
                    }
                } header: {
                    SectionTitle(text: "On This Mac")
                } footer: {
                    OtherModels(local: true, download: $download, signIn: $signIn)
                }
                LaunchOptions(advanced: advanced, expanded: advanced ? Set(LaunchOption.Section.allCases) : [])
            }
            GroupedSection {
                ForEach(available, id: \.id) { variant in
                    SuggestedRow(variant: variant, recommended: variant == suggestions.first,
                                 lead: first && !state.installer.running && !state.findingCachedModels && variant == suggestions.first)
                }
            } header: {
                if !available.isEmpty { SectionTitle(text: "Available to Download") }
            } footer: {
                if !state.catalog.suggestsForThisMac, let minimum = state.catalog.minimumMemory {
                    Text("The language models Splash suggests need at least \(minimum) GB of memory, and this Mac has \(Catalog.memory) GB. A smaller model may still run here: download one by its Hugging Face ID, or add model files from this Mac.")
                }
                if first { OtherModels(local: true, download: $download, signIn: $signIn) }
            }
        }
        .transition(Motion.comingAndGoing)
        .animation(Motion.settle, value: Layout(installed: state.installed.map(\.id), installer: installing ? state.installerLayout : nil,
                                                warming: warming,
                                                keyProblem: state.keyProblem, finding: state.findingCachedModels,
                                                options: state.options, family: state.family(of: state.selection)))
        .animation(Motion.settle, value: state.server.stage)
    }

    /// What the screen holds besides the server's stage: the models, a download, a start's warm-up,
    /// a problem or what a check or a deletion did, and the launch options, those the family of the
    /// model picked uses; the model picked is not in it, so that picking one of the same family is
    /// immediate.
    private struct Layout: Equatable {
        var installed: [String]
        var installer: InstallerLayout?
        var warming: Bool
        var keyProblem: String?
        var finding: Bool
        var options: ServeSettings
        var family: ModelFamily
    }

    /// While the first run looks for the models other tools left on this Mac, before it lists what
    /// to download.
    private var findingModels: some View {
        HStack(spacing: 6) {
            ProgressView().controlSize(.small)
            Text("Looking for models already on this Mac…")
        }
        .font(.body)
        .foregroundStyle(.secondary)
        .textCase(nil)
        .padding(.top, 12)
        .padding(.bottom, 16)
    }
}

/// Ways to models a tab's list doesn't offer: one from Hugging Face by its ID, or, for a
/// language model, files on this Mac; and to the account on Hugging Face that downloads those that need one.
struct OtherModels: View {
    @Environment(AppState.self) private var state
    /// Whether files on this Mac are taken too.
    let local: Bool
    @Binding var download: DownloadTarget?
    @Binding var signIn: SignIn?

    var body: some View {
        HStack(spacing: 4) {
            // "Another" only beside the suggested models.
            Button(!local || state.catalog.suggestsForThisMac ? "Download Another Model…" : "Download a Model…") {
                download = .model
            }
                .disabled(state.installer.running || !state.ready)
            if local {
                Button("Add Local Model…", action: addLocal)
                    .disabled(!state.ready)
            }
            Button(state.account.name.map { "Hugging Face: \($0)…" } ?? "Sign In to Hugging Face…") { signIn = SignIn() }
                .lineLimit(1)
                .truncationMode(.middle)
        }
        .buttonStyle(.hover)
        .foregroundStyle(.tint)
        .padding(.leading, -6)
    }

    /// Asks for model files on this Mac: a GGUF file, or the folder of an MLX or GGUF model.
    private func addLocal() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowedContentTypes = [.folder] + (UTType(filenameExtension: "gguf").map { [$0] } ?? [])
        panel.prompt = "Add"
        panel.message = "Choose a GGUF file, or the folder of an MLX or GGUF model."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        state.addLocal(url)
    }
}

/// What the installer failed at, or did: a download refused or broken off, a check, a deletion.
struct InstallerNotices: View {
    @Environment(AppState.self) private var state
    @Binding var signIn: SignIn?

    var body: some View {
        if let failure = state.installer.failure {
            let title = state.installer.work.failure(failure.model, names: state.displayName)
            if let refusal = failure.refusal {
                RefusalRow(title: title, model: failure.model, refusal: refusal, signIn: $signIn)
            } else {
                NoticeRow(title: title, message: failure.message, log: .downloads,
                          dismiss: state.installer.dismissFailure, action: state.installAgain)
            }
        }
        if let finished = state.installer.finished {
            FinishedRow(model: finished.model, result: finished.result)
        }
    }
}

/// What the installer's rows of a tab show, which animates it.
struct InstallerLayout: Equatable {
    var running: Bool
    var failure: String?
    var finished: Bool
}

extension AppState {
    /// The Server's tab that has `model`.
    func tab(of model: String) -> ModelsTab { generationCatalog[model] == nil ? .language : .media }

    /// Whether what the installer does, did or failed at is of a model of `tab`.
    func installs(in tab: ModelsTab) -> Bool {
        let model = installer.running ? installer.model : installer.failure?.model ?? installer.finished?.model
        return model.map(self.tab(of:)) == tab
    }

    var installerLayout: InstallerLayout {
        InstallerLayout(running: installer.running, failure: installer.failure?.message, finished: installer.finished != nil)
    }

    /// Shows the language models to pick, start and download, as the Chat asks for one.
    func showLanguageModels() {
        modelsTab = .language
        section = .server
    }
}

extension View {
    /// A bar under the Server's page, its content in the page's column.
    func pageBar() -> some View {
        VStack(spacing: 0) {
            Divider()
            lineLimit(1)
                .controlSize(.large)
                .padding(.horizontal, 10)
                .frame(maxWidth: column - 40)
                .padding(.vertical, 12)
                .frame(maxWidth: .infinity)
        }
        .background(.bar)
    }
}

/// Under the language models, in two lines: the model running, or the one picked, and what it does, with
/// what to do next: start it or try again, cancel, stop, switch to the one picked, restart with
/// changed options, open a coding agent, or chat.
private struct ControlBar: View {
    @Environment(AppState.self) private var state

    var body: some View {
        let server = state.server
        let model = server.running ? server.model : state.selection
        HStack(spacing: 12) {
            StatusMark(look: look, since: server.since)
            VStack(alignment: .leading, spacing: 2) {
                // At its end, as the Server button cuts the model's name.
                Text(model.map(state.displayName(of:)) ?? "")
                    .font(.headline)
                    .truncationMode(.tail)
                detail
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            actions.fixedSize()
        }
        .pageBar()
        // Its words and buttons change at once, as a control's title does: cross-faded as the
        // server's stage changed the window (`MainView`), the old ones drew over the new.
        .transaction { $0.animation = nil }
    }

    /// Whether the model picked is the one that failed, so that Start tries it again.
    private var failedPicked: Bool {
        if case .failed = state.server.phase { state.server.model == state.selection } else { false }
    }

    /// Whether the server's failure is of another model than the one the bar names, which then
    /// shows as not running.
    private var othersFailure: Bool {
        if case .failed = state.server.phase { !failedPicked } else { false }
    }

    private var look: MarkLook { othersFailure ? .off : state.serverStatus.look }

    @ViewBuilder private var detail: some View {
        let server = state.server
        switch server.phase {
        case .starting:
            // The step, with its seconds once it takes long enough to wonder about.
            let step = server.step.rawValue
            TimelineView(.periodic(from: server.stepSince, by: 1)) { context in
                let seconds = Int(context.date.timeIntervalSince(server.stepSince))
                Text(seconds < 3 ? "\(step)…" : "\(step) · \(seconds)s").monospacedDigit()
            }
            .help(server.step.note ?? "")
        case .ready where !server.recovering:
            HStack(spacing: 4) {
                Text(verbatim: "\(server.serving.rawValue) · Port \(server.settings.port)")
                    .help(server.asleep ? "It freed its memory while idle and loads again with the next message." : "")
                CopyButton(copy: state.copyAPIAddress)
                    .buttonStyle(.hover)
                    .help("Copy API Address: \(state.apiAddress)")
                    .accessibilityLabel("Copy API Address")
            }
        case .failed where othersFailure:
            Text("Not running")
        default:
            Text(state.serverStatus.phrase)
        }
    }

    @ViewBuilder private var actions: some View {
        let server = state.server
        switch server.phase {
        case .stopped, .failed:
            Button { if let model = state.selection { state.start(model) } } label: {
                Text(failedPicked ? "Try Again" : "Start").frame(maxWidth: 240)
            }
            .buttonStyle(.borderedProminent)
            .disabled(!(state.selection.map(state.canStart) ?? false))
        case .starting:
            LateButton(title: "Cancel") { state.stop() }
        case .stopping:
            if server.next != nil { LateButton(title: "Cancel") { state.stop() } }
        case .ready:
            if let selection = state.selection, selection != server.model {
                Button("Stop") { state.stop() }
                Button { state.start(selection) } label: {
                    Text("Switch to \(state.displayName(of: selection))").frame(maxWidth: 240)
                }
                    .buttonStyle(.borderedProminent)
                    .disabled(!state.canStart(selection))
            } else {
                AgentsPopup()
                Button("Stop") { state.stop() }
                if state.optionsChanged, let model = server.model {
                    Button("Restart to Apply") { state.start(model) }
                        .buttonStyle(.borderedProminent)
                        .disabled(!state.canStart(model))
                } else {
                    Button("Open Chat") { state.section = .chat }.buttonStyle(.borderedProminent)
                }
            }
        }
    }
}

/// A button that takes clicks half a second after it shows: one that takes the place of the button
/// just clicked would take the second click of a double click.
private struct LateButton: View {
    let title: String
    let action: () -> Void
    @State private var armed = false

    var body: some View {
        Button(title) { if armed { action() } }
            .task {
                try? await Task.sleep(for: .milliseconds(500))
                armed = true
            }
    }
}

/// What the model that runs has done: its figures and its requests. It reads them itself, so that a
/// poll or a request finishing redraws this section alone, not the whole screen.
private struct ActivitySection: View {
    @Environment(AppState.self) private var state
    let advanced: Bool

    var body: some View {
        GroupedSection {
            ActivityFigures(activity: state.server.activity, context: state.server.context)
            RequestLog(requests: state.server.requests, totals: RequestLog.totals(state.server.activity, requests: state.server.requests),
                       open: advanced)
        } header: {
            SectionTitle(text: "Activity")
        }
    }
}

/// How the model that runs does since it started: how fast it answers and reads prompts on average,
/// how soon an answer starts; the context limit it serves, and the memory it holds now.
private struct ActivityFigures: View {
    let activity: Server.Activity
    let context: Int?

    var body: some View {
        let latency = activity.firstToken.map(Format.latency)
        let memory = activity.memory.map { Format.parts(Format.memory($0)) }
        HStack(spacing: 0) {
            Figure(value: activity.generation.map(Format.whole), unit: "tok/s", caption: "Answering",
                   help: "Average since the model started")
            Figure(value: activity.reading.map(Format.whole), unit: "tok/s", caption: "Reading prompts",
                   help: "Average since the model started")
            Figure(value: latency?.0, unit: latency?.1, caption: "To first token", help: "Median since the model started")
            Figure(value: context.map(ContextLength.figure), caption: "Context limit", help: "The tokens a conversation can hold")
            Figure(value: memory?.0, unit: memory?.1, caption: "Memory", help: "What the engine holds in memory now")
        }
        .padding(.vertical, 6)
        .animation(Motion.settle, value: activity)
    }
}

/// The requests since the model started, their totals on the row, and when opened, a line for
/// each in a box of its own that scrolls, from the top down, following the latest once full.
struct RequestLog: View {
    let requests: [ServedRequest]
    let totals: String?
    @State var open = false

    var body: some View {
        DisclosureRow(title: "Requests", open: $open, detail: totals)
        if open {
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 0) {
                    if requests.isEmpty {
                        Text("No requests yet.").font(.callout).foregroundStyle(.tertiary).frame(height: 22)
                    }
                    ForEach(requests) { request in
                        RequestRow(request: request)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(10)
            }
            .frame(height: 180)
            .defaultScrollAnchor(.top, for: .alignment)
            .defaultScrollAnchor(.bottom, for: .initialOffset)
            .defaultScrollAnchor(.bottom, for: .sizeChanges)
            .background(.quaternary.opacity(0.5), in: .rect(cornerRadius: 8))
        }
    }

    /// How many requests the model answered, as the status counts them and the menu bar's panel
    /// says, the tokens they wrote and read, those taken from the cache, and the rows of `requests`
    /// running; none before the first. The rows are no count of the requests answered: they keep
    /// the latest 1,000 (`ServedRequest.kept`), and those refused too.
    static func totals(_ activity: Server.Activity, requests: [ServedRequest]) -> String? {
        guard activity.served > 0 || !requests.isEmpty else { return nil }
        let running = requests.count(where: \.running)
        var parts = [activity.served.formatted(), "\(Format.count(activity.generated)) tokens out", "\(Format.count(activity.read)) in"]
        if activity.cached > 0 { parts.append("\(Format.count(activity.cached)) cached") }
        if running > 0 { parts.append("\(running) running") }
        return parts.joined(separator: " · ")
    }
}

/// A request as a line: when it came; while it runs, a spinner and how far it has got, reading
/// its prompt or answering, or why it waits; once it ended, the tokens it wrote, how fast, how soon
/// and from how much prompt, or that it was cancelled, or why it failed, or that it runs again on
/// the restarted engine, in a row of its own, the server's line a hover away, or that it ended,
/// where that line never came.
private struct RequestRow: View {
    let request: ServedRequest

    var body: some View {
        HStack(spacing: 8) {
            Text(request.time).font(.subheadline).foregroundStyle(.tertiary).frame(width: 56, alignment: .leading)
            if let end = request.end {
                switch end.outcome {
                case .cancelled:
                    Text("Cancelled").foregroundStyle(.secondary)
                case .retried:
                    Text("Run again after the engine restart").foregroundStyle(.secondary)
                case .error:
                    Image(systemName: "exclamationmark.triangle.fill").symbolRenderingMode(.multicolor).font(.system(size: 11))
                    Text(end.message ?? "").foregroundStyle(.secondary)
                case .done, .started:
                    Text(tokens(end.output ?? 0))
                    Text(Self.facts(end)).foregroundStyle(.secondary)
                }
            } else if request.gone {
                Text("Ended").foregroundStyle(.secondary)
            } else {
                let input = request.input ?? 0
                ProgressView().controlSize(.mini)
                switch request.stage {
                case .waiting(let why):
                    Text(why)
                    Text("\(input.formatted()) in").foregroundStyle(.secondary)
                case .reading(let read):
                    Text("Reading \(Int(Double(read) / Double(max(input, 1)) * 100))%")
                    Text("\(read.formatted()) of \(input.formatted()) in").foregroundStyle(.secondary)
                case .answering(let written):
                    Text(tokens(written))
                    Text("Answering · \(input.formatted()) in").foregroundStyle(.secondary)
                }
            }
        }
        .font(.callout)
        .monospacedDigit()
        .lineLimit(1)
        .frame(height: 22)
        .help(request.end?.raw ?? "")
        .contextMenu {
            if let line = request.end?.raw {
                Button("Copy Line") { NSPasteboard.put(line) }
            }
        }
    }

    private static func facts(_ end: RequestEntry) -> String {
        [end.rate.map { "\($0.formatted(.number.precision(.fractionLength(1)))) tok/s" },
         end.firstToken.map { "first \(Format.seconds($0))" },
         end.input.map { "\($0.formatted()) in" },
         end.cached.flatMap { $0 > 0 ? "\($0.formatted()) cached" : nil }]
            .compactMap { $0 }.joined(separator: " · ")
    }
}

/// So many tokens, as a request's line says them.
private func tokens(_ count: Int) -> String {
    "\(count.formatted()) \(count == 1 ? "token" : "tokens")"
}

/// The coding agents to open on the model that runs, in the drawer's terminals, in the folder they
/// work in, which it names; the agents' folder to choose; and the model's API address to copy.
private struct AgentsPopup: View {
    @Environment(AppState.self) private var state
    private static let folder = "folder", copy = "copy"

    var body: some View {
        let folder = state.agentFolder?.lastPathComponent
        PopupMenu(header: folder.map { "Open in \($0)" } ?? "Open in a Terminal",
                  items: Agent.allCases.map { PopupItem(id: $0.rawValue, title: folder == nil ? "\($0.title)…" : $0.title) }
                      + [PopupItem(id: Self.folder, title: "Choose Folder…", separated: true),
                         PopupItem(id: Self.copy, title: "Copy API Address", separated: true)],
                  chosen: nil, above: true) { choice in
            if let agent = Agent(rawValue: choice) {
                state.open(agent)
            } else if choice == Self.folder {
                state.chooseAgentFolder()
            } else {
                state.copyAPIAddress()
            }
        } label: {
            HStack(spacing: 4) {
                Text("Coding Agents")
                MenuChevron()
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
        }
        .fixedSize()
        .help("Open a coding agent in a terminal of the drawer, connected to this model")
    }
}

/// A section's title, the same in every state of the screen.
struct SectionTitle: View {
    let text: String

    var body: some View {
        Text(text).font(.headline).foregroundStyle(.primary).textCase(nil)
            .accessibilityAddTraits(.isHeader)
    }
}

/// Something that ended: why it failed, or how it went, in a line or three, with any log and a way
/// out beside it; or with several ways out under it, as what to do then takes the row's width.
struct NoticeRow: View {
    @Environment(AppState.self) private var state
    /// In place of the warning sign, the quieter symbol of something that only says how it went.
    var quietSymbol: String?
    let title: String
    let message: String
    /// The log that says more, which Show Log opens in the window's drawer.
    var log: LogSource?
    var dismiss: (() -> Void)?
    /// The way out, with its button's title.
    var action: (title: String, run: () -> Void)?
    /// Several, in its place.
    var choices: [(title: String, run: () -> Void)] = []

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            if let quietSymbol {
                Image(systemName: quietSymbol).foregroundStyle(.secondary)
            } else {
                Image(systemName: "exclamationmark.triangle.fill").symbolRenderingMode(.multicolor)
            }
            VStack(alignment: .leading, spacing: 4) {
                HStack(alignment: .firstTextBaseline, spacing: 12) {
                    Text(title).font(.headline)
                    if !choices.isEmpty {
                        Spacer(minLength: 0)
                        dismissButton
                    }
                }
                Text(message)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
                    .lineLimit(choices.isEmpty ? 3 : nil)
                    .fixedSize(horizontal: false, vertical: !choices.isEmpty)
                    .help(message)
                if !choices.isEmpty {
                    HStack(spacing: 8) {
                        ForEach(choices, id: \.title) { Button($0.title, action: $0.run) }
                        logButton.buttonStyle(.link)
                    }
                    .padding(.top, 4)
                }
            }
            if choices.isEmpty {
                Spacer(minLength: 12)
                logButton
                if let action { Button(action.title, action: action.run) }
                dismissButton
            }
        }
        .padding(.vertical, 4)
    }

    @ViewBuilder private var logButton: some View {
        if let log { Button("Show Log") { state.showLog(log) } }
    }

    @ViewBuilder private var dismissButton: some View {
        if let dismiss {
            Button(action: dismiss) { Image(systemName: "xmark") }
                .buttonStyle(.hover)
                .foregroundStyle(.secondary)
                .help("Dismiss")
                .accessibilityLabel("Dismiss")
        }
    }
}

struct DownloadRow: View {
    @Environment(AppState.self) private var state

    var body: some View {
        let installer = state.installer
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                let name = installer.model.map(state.displayName(of:)) ?? ""
                // A check says so until it finds something to download.
                Text(installer.work.phrase(name, downloading: installer.progress != nil))
                    .font(.headline)
                Spacer()
                // A deletion is quick, and cut short it would leave files no one uses.
                if installer.work != .removal { Button("Cancel") { installer.cancel() } }
            }
            if let progress = installer.progress {
                ProgressView(value: progress.fraction)
            } else {
                ProgressView().progressViewStyle(.linear)
            }
            TimelineView(.periodic(from: .now, by: 1)) { _ in
                Text(caption).font(.callout).foregroundStyle(.secondary).monospacedDigit()
            }
        }
        .padding(.vertical, 4)
    }

    private var caption: String {
        let installer = state.installer
        guard let progress = installer.progress else {
            if let draft = installer.draftProgress {
                return "Downloading its draft: \(Format.size(draft.done)) of \(Format.size(draft.total))"
            }
            switch installer.work {
            case .download, .component: return "Preparing download…"
            case .check: return "Asking Hugging Face…"
            case .removal: return "Removing its files…"
            }
        }
        let amount = "\(Format.size(progress.done)) of \(Format.size(progress.total))"
        guard let remaining = installer.remaining else { return amount }
        if remaining < .seconds(60) { return "\(amount) — less than a minute left" }
        let time = remaining.formatted(.units(allowed: [.hours, .minutes], width: .wide, maximumUnitCount: 1))
        return "\(amount) — about \(time) left"
    }
}

/// A start's warm-up: how far it is, as the engine counts its steps (`Server.warmup`), and why it
/// can take long. A step is one of the commands it runs, so the bar moves by them, not by time.
private struct WarmupRow: View {
    @Environment(AppState.self) private var state

    var body: some View {
        let server = state.server
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Warming up \(server.model.map(state.displayName(of:)) ?? "")").font(.headline)
                Spacer()
                if let warmup = server.warmup {
                    Text("\(warmup.steps_done) of \(warmup.steps) steps").foregroundStyle(.secondary).monospacedDigit()
                }
            }
            if let warmup = server.warmup {
                ProgressView(value: Double(warmup.steps_done), total: Double(warmup.steps))
            } else {
                ProgressView().progressViewStyle(.linear)
            }
            Text(server.step.note ?? "").font(.callout).foregroundStyle(.secondary)
        }
        .padding(.vertical, 4)
    }
}

/// The two lines of a model's row.
struct RowLabel: View {
    let name: String
    let detail: String
    /// Whether a long detail takes more lines, or else loses its middle.
    var wraps = false

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(name)
            Text(detail)
                .font(.callout)
                .foregroundStyle(.secondary)
                .lineLimit(wraps ? nil : 1)
                .truncationMode(.middle)
        }
    }
}

/// Asks, once `asked`, whether to delete `model`, and says by `message` what that removes.
struct DeleteQuestion: ViewModifier {
    @Environment(AppState.self) private var state
    let model: String
    let message: String
    @Binding var asked: Bool

    func body(content: Content) -> some View {
        content
            // The question goes where its answer no longer could, as a start begun from the menu
            // bar.
            .onChange(of: state.canDelete(model)) { _, can in if !can { asked = false } }
            .confirmationDialog("Delete \(state.displayName(of: model))?", isPresented: $asked) {
                Button("Delete", role: .destructive) { state.delete(model) }
            } message: {
                Text(message)
            }
    }
}

/// A model on this Mac, to pick for Start: its name, and under it its Hugging Face ID, which tells its
/// variants apart, and its size; what the server does with it and the check of the one picked at
/// the right.
private struct ModelRow: View {
    @Environment(AppState.self) private var state
    let model: InstalledModel
    let download: (ModelComponent) -> Void
    @State private var hovering = false
    /// Whether the question to delete the model asks.
    @State private var deleting = false

    var body: some View {
        let selected = state.selection == model.id
        let files = state.modelFiles[model.id]
        // A projector, which Text only leaves out of the start, says so.
        let projector = files?.projector.map { _ in state.settings(for: model.id).textOnly ? "projector off (Text only)" : "with projector" }
        let detail = ([model.id, model.missing ? "Not found" : model.bytes.map(Format.size), projector,
                       files?.draft.map { _ in "with draft" }, files?.lora.map { _ in "LoRA" },
                       files?.chatTemplate.map { _ in "custom template" }] as [String?])
            .compactMap { $0 }.joined(separator: " · ")
        Button { state.selection = model.id } label: {
            HStack(spacing: 8) {
                RowLabel(name: state.catalog.name(of: model.id), detail: detail)
                Spacer()
                Text(phase ?? "").foregroundStyle(.secondary)
                // Room for the menu's button, which shows under the pointer, so that nothing moves.
                Color.clear.frame(width: 24, height: 24)
                // One check at a time: it shows within `quick` and leaves at once.
                Image(systemName: "checkmark")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(.tint)
                    .frame(width: 16)
                    .opacity(selected ? 1 : 0)
                    .animation(selected ? Motion.quick : nil, value: selected)
            }
            // Its words change in place, and the room they take from the name and the ID with
            // them: animated with the page, a phrase that came or grew (Starting…, Warming up ·
            // 3 of 10) slid in over the check, the ID's line, cut anew, morphed off its row over
            // the next one, and a phrase that faded drew over the rows moving past it. The row
            // moves with the page as one (`geometryGroup`), its content laid out in it at once;
            // without the group, its content would leave the row for where it ends up.
            .transaction { $0.animation = nil }
            .geometryGroup()
        }
        // The highlight kept while the pointer is on the menu's button.
        .buttonStyle(.hoverRow(hovered: hovering))
        .overlay(alignment: .trailing) {
            // Before the check.
            if hovering { RowMenuButton(trailing: 8 + 16 + 8) { actions } }
        }
        .onHover { hovering = $0 }
        .hoverRowAligned()
        .accessibilityLabel("\(state.displayName(of: model.id)), \(detail)")
        .accessibilityValue(phase ?? "")
        .accessibilityAddTraits(selected ? .isSelected : [])
        .help(state.catalog.about(of: model.id) ?? model.id)
        .contextMenu { actions }
        .modifier(DeleteQuestion(
            model: model.id,
            message: "This removes the model’s files\(model.bytes.map { " (\(Format.size($0)))" } ?? "") from the Hugging Face cache "
                + "used by the splash command and other apps. Splash keeps files shared with other models "
                + "and any drafts or LoRA adapters downloaded separately.",
            asked: $deleting))
    }

    /// The row menu and right click offer the same per-model choices.
    @ViewBuilder private var actions: some View {
        if model.gguf && model.local {
            fileChoice("Vision Projector", \.projector, reset: "Remove Vision Projector",
                       message: "Choose the GGUF vision projector for this model, such as mmproj-BF16.gguf.")
        }
        componentMenu(.draft)
        componentMenu(.lora)
        fileChoice("Chat Template", \.chatTemplate, reset: "Use Default Chat Template",
                   message: "Choose a Jinja template for this model. It takes effect the next time the model starts.")
        Divider()
        if model.local {
            Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([URL(filePath: model.id)]) }
            Button("Remove from List") { state.removeLocal(model.id) }
        } else {
            let busy = !state.ready || state.installer.running || state.serving(model.id)
            Button("Check for Updates") { state.checkForUpdates(model.id) }
                .disabled(busy)
            CopyModelID(id: model.id)
            Divider()
            Button("Delete…", role: .destructive) { deleting = true }
                .disabled(!state.canDelete(model.id))
        }
    }

    /// Keep the current folder in the menu even when it came from this Mac, outside the Hub cache.
    private func componentMenu(_ kind: ModelComponent) -> some View {
        let selection = Binding(get: { state.componentPath(kind, for: model.id) },
                                set: { state.setComponent(kind, path: $0, for: model.id) })
        let changing = state.installer.running && state.installer.work == .component(kind, model: model.id)
        // A nested inline Picker in this context menu produces disabled items on macOS.
        func option(_ label: String, _ path: String?) -> some View {
            Button { selection.wrappedValue = path } label: {
                if selection.wrappedValue == path {
                    Label(label, systemImage: "checkmark")
                } else {
                    Text(verbatim: label)
                }
            }
        }
        return Menu(kind.title) {
            let installed = state.components(kind)
            option(kind == .draft ? "Automatic" : "None", nil)
            if let current = selection.wrappedValue, !installed.contains(where: { $0.path == current }) {
                option(URL(filePath: current).lastPathComponent, current).help(current)
            }
            ForEach(installed, id: \.path) { item in
                option(item.repo, item.path).help(item.path)
            }
            Divider()
            Button("Choose Local Folder…") {
                let message = kind == .draft ? "Choose the folder of a DFlash2 draft for this model."
                    : "Choose a PEFT folder containing adapter_config.json and adapter_model.safetensors."
                choose(selection, directory: true, message: message)
            }
            Button("Download from Hugging Face…") { download(kind) }
                .disabled(state.installer.running || !state.ready)
        }
        .disabled(changing || state.removing(model.id))
    }

    /// A projector or template only needs a submenu once there is a file to change or clear.
    @ViewBuilder private func fileChoice(_ title: String, _ key: WritableKeyPath<AppState.ModelFiles, String?>,
                                         reset: String, message: String) -> some View {
        let file = Binding(get: { state.modelFiles[model.id]?[keyPath: key] },
                           set: { state.modelFiles[model.id, default: AppState.ModelFiles()][keyPath: key] = $0 })
        if let path = file.wrappedValue {
            Menu(title) {
                Text(URL(filePath: path).lastPathComponent).help(path)
                Button("Change…") { choose(file, projector: key == \.projector, message: message) }
                Button(reset) { file.wrappedValue = nil }
            }
        } else {
            Button("Choose \(title)…") { choose(file, projector: key == \.projector, message: message) }
        }
    }

    private func choose(_ file: Binding<String?>, directory: Bool = false, projector: Bool = false, message: String) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = !directory
        panel.canChooseDirectories = directory
        if projector {
            panel.allowedContentTypes = UTType(filenameExtension: "gguf").map { [$0] } ?? []
        }
        if let path = file.wrappedValue {
            panel.directoryURL = URL(filePath: path).deletingLastPathComponent()
        } else if model.local {
            let url = URL(filePath: model.id)
            panel.directoryURL = model.id.hasSuffix(".gguf") ? url.deletingLastPathComponent() : url
        }
        panel.prompt = "Choose"
        panel.message = message
        guard panel.runModal() == .OK, let url = panel.url else { return }
        file.wrappedValue = url.path
    }

    /// What the server does with this model, if anything.
    private var phase: String? {
        let server = state.server
        if server.next == model.id && server.model != model.id { return "Up next" }
        guard server.running, server.model == model.id, server.phase != .stopped else { return nil }
        // Switched away from, it says Stopping…: the next model's own row says Up next.
        if server.phase == .stopping, server.next != model.id { return "Stopping…" }
        return state.serverStatus.phrase
    }
}

private struct SuggestedRow: View {
    @Environment(AppState.self) private var state
    let variant: Catalog.Variant
    let recommended: Bool
    let lead: Bool

    var body: some View {
        LabeledContent {
            Button("Download") { state.download(variant.id) }
                .disabled(state.installer.running || !state.ready)
                .help(state.downloadStatus.map { "One at a time: \($0)" } ?? "")
                .prominent(lead)
        } label: {
            RowLabel(name: variant.name,
                     detail: ([recommended ? "Recommended" : nil, variant.about, Format.size(Format.gigabytes(variant.size))]
                         as [String?]).compactMap { $0 }.joined(separator: " · "),
                     wraps: true)
        }
        .help(variant.id)
        .contextMenu { CopyModelID(id: variant.id) }
    }
}

/// What a check for updates or a deletion did, as the installer reported it: the model downloaded
/// what had moved on, which its next start uses, had it all, couldn't be checked or updated, where
/// the log says why, or was deleted, freeing the space its files took unless other models or tools
/// use them.
struct FinishedRow: View {
    @Environment(AppState.self) private var state
    let model: String
    let result: Installer.Result

    var body: some View {
        let words = Installer.words(result, name: state.displayName(of: model))
        NoticeRow(quietSymbol: words.done ? "checkmark.circle.fill" : "exclamationmark.circle.fill", title: words.title,
                  message: words.detail, log: words.done ? nil : .downloads, dismiss: state.installer.dismissFinished)
    }
}

struct CopyModelID: View {
    let id: String

    var body: some View {
        Button("Copy Model ID") { NSPasteboard.put(id) }
    }
}

/// Bind a component download to the row that opened the sheet, regardless of which model is selected.
enum DownloadTarget: Hashable, Identifiable {
    case model
    case component(ModelComponent, model: String)

    var id: Self { self }
}

/// The ID typed in, or that of the page whose address was pasted.
private func typedID(_ input: String) -> String {
    String(input.trimmingCharacters(in: .whitespaces).trimmingPrefix("https://huggingface.co/"))
}

/// A model may specify a variant after the colon, a LoRA a folder within its repository.
private func repository(_ input: String, acceptingSuffix: (Substring) -> Bool) -> String? {
    let text = typedID(input)
    let parts = text.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false)
    guard let id = parts.first,
          id.wholeMatch(of: /[A-Za-z0-9_](?:[A-Za-z0-9._-]*[A-Za-z0-9_])?\/[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9_])?/) != nil,
          !id.contains(".."), !id.contains("--"), !id.hasSuffix(".git") else { return nil }
    if let suffix = parts.dropFirst().first, !acceptingSuffix(suffix) { return nil }
    return text
}

extension ModelComponent {
    nonisolated func repositoryID(_ input: String) -> String? {
        repository(input) { folder in
            // Match the installer's relative path rules, including empty and whitespace-only parts.
            let forbidden = CharacterSet.controlCharacters.union(CharacterSet(charactersIn: "\\:*?[]"))
            return self == .lora && folder.rangeOfCharacter(from: forbidden) == nil &&
                folder.split(separator: "/", omittingEmptySubsequences: false).allSatisfy {
                    $0 != "." && $0 != ".." && !$0.allSatisfy(\.isWhitespace)
                }
        }
    }
}

private struct DownloadSheet: View {
    @Environment(AppState.self) private var state
    @Environment(\.dismiss) private var dismiss
    let target: DownloadTarget
    @State private var input = ""
    @FocusState private var focused: Bool

    var body: some View {
        Form {
            Section {
                TextField(target == .model ? "Model" : "Repository", text: $input, prompt: Text(prompt))
                    .monospaced()
                    .focused($focused)
                    .onSubmit(download)
            } header: {
                switch target {
                case .model:
                    Text(state.catalog.suggestsForThisMac ? "Download Another Model" : "Download a Model")
                        .font(.headline)
                case .component(let kind, _): Text("Download \(kind.title)").font(.headline)
                }
            } footer: {
                switch target {
                case .model where generationModel != nil:
                    generationModel.map(GenerationDetails.init)
                case .model:
                    Text("Any Hugging Face model Splash runs, such as unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M.")
                case .component(_, let model):
                    Text("Takes effect the next time \(state.displayName(of: model)) starts.")
                }
            }
        }
        .formStyle(.grouped)
        .frame(width: 480)
        .onAppear { focused = true }
        .toolbar {
            ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
            ToolbarItem(placement: .confirmationAction) {
                Button("Download", action: download).disabled(id == nil)
            }
        }
    }

    private var prompt: String {
        switch target {
        case .model: "owner/model or owner/model:variant"
        case .component(.draft, _): "owner/name"
        case .component(.lora, _): "owner/name or owner/name:de/peft"
        }
    }

    /// The image or video model typed in.
    private var generationModel: GenerationModel? {
        target == .model ? state.generationCatalog[typedID(input)] : nil
    }

    private var id: String? {
        guard state.ready, !state.installer.running else { return nil }
        if let model = generationModel { return state.shortage(of: model.files) == nil ? model.id : nil }
        switch target {
        case .model:
            return repository(input) { variant in
                !variant.contains("..") && variant.wholeMatch(of: /[A-Za-z0-9][A-Za-z0-9._-]{0,63}/) != nil
            }
        case .component(let kind, let model):
            return state.isInstalled(model) ? kind.repositoryID(input) : nil
        }
    }

    private func download() {
        guard let id else { return }
        switch target {
        case .model: state.download(id)
        case .component(let kind, let model): state.downloadComponent(kind, repo: id, for: model)
        }
        dismiss()
    }
}

extension View {
    /// The screen's one prominent button.
    @ViewBuilder func prominent(_ on: Bool) -> some View {
        // No Return for it: a key pressed in a drawer's terminal or a field must not start a download.
        if on { buttonStyle(.borderedProminent) } else { self }
    }
}
