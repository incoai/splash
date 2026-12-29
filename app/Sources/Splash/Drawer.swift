import AppKit
import SwiftTerm
import SwiftUI

/// The terminals and logs in the drawer under the window's content (`WithDrawer`).
@MainActor @Observable
final class Drawer {
    enum Part: Hashable { case terminal, logs }

    /// Asked for each terminal, so that a changed login shell runs in the next one.
    let shell: () -> Shell
    var part = Part.terminal
    private(set) var terminals: [TerminalSession] = []
    var terminal: TerminalSession.ID?
    var log = LogSource.server
    /// The terminal whose close waits for an answer, as it runs a program.
    var closing: TerminalSession.ID?
    @ObservationIgnored var emptied: () -> Void = {}
    @ObservationIgnored weak var logText: NSTextView?

    init(shell: @escaping () -> Shell) {
        self.shell = shell
    }

    func add(_ session: TerminalSession) {
        terminals.append(session)
        terminal = session.id
        part = .terminal
        // A shell that fails keeps its tab, with what it said.
        session.exitedCleanly = { [weak self, id = session.id] in self?.close(id) }
    }

    func askToClose(_ id: TerminalSession.ID) {
        if terminals.first(where: { $0.id == id })?.runsProgram == true { closing = id } else { close(id) }
    }

    func close(_ id: TerminalSession.ID) {
        guard let index = terminals.firstIndex(where: { $0.id == id }) else { return }
        terminals.remove(at: index).end()
        if terminal == id { terminal = terminals[safe: min(index, terminals.count - 1)]?.id }
        if terminals.isEmpty { emptied() }
    }

    /// The terminal or log that shows.
    var front: NSView? { part == .terminal ? terminals.first { $0.id == terminal }?.view : logText }

    func find() {
        guard let front, let window = front.window, window.makeFirstResponder(front) else { return NSSound.beep() }
        front.showFindBar()
    }

    func endAll() {
        terminals.forEach { $0.end() }
    }

    var runningPrograms: Int {
        terminals.count { $0.runsProgram }
    }
}

extension Array {
    subscript(safe index: Int) -> Element? {
        indices.contains(index) ? self[index] : nil
    }
}

struct Shell {
    let path: String
    let arguments: [String]
    /// Its argv[0], which starts with "-" for a login shell.
    let name: String

    static var login: Shell {
        let named = getpwuid(getuid())?.pointee.pw_shell.map { String(cString: $0) }
        return login(named, environment: ProcessInfo.processInfo.environment)
    }

    static func login(_ path: String?, environment: [String: String]) -> Shell {
        let path = path ?? environment["SHELL"] ?? "/bin/zsh"
        return Shell(path: path, arguments: [], name: "-" + (path as NSString).lastPathComponent)
    }
}

/// A shell in a pseudo-terminal, whose view outlives the drawer's, so that a closed drawer keeps what it shows.
@MainActor @Observable
final class TerminalSession: Identifiable {
    let id = UUID()
    private(set) var title: String
    private(set) var ended = false
    @ObservationIgnored let view: TypingTerminalView
    @ObservationIgnored private var delegate: Delegate?
    @ObservationIgnored var exitedCleanly: () -> Void = {}

    init(shell: Shell, environment: [String: String], folder: URL = .homeDirectory, typing: String? = nil) {
        title = folder.lastPathComponent
        view = TypingTerminalView(frame: NSRect(x: 0, y: 0, width: 640, height: 280))
        view.font = .monospacedSystemFont(ofSize: 12, weight: .regular)
        view.optionAsMetaKey = false
        let delegate = Delegate(self)
        self.delegate = delegate
        view.processDelegate = delegate
        // A program may set the clipboard, as SwiftTerm lets it, but not read it: the query "?" is no Base64.
        view.getTerminal().registerOscHandler(code: 52) { [weak view] data in
            guard let view, let selection = data.firstIndex(of: UInt8(ascii: ";")),
                  let content = Data(base64Encoded: Data(data[(selection + 1)...])) else { return }
            view.terminalDelegate?.clipboardCopy(source: view, content: content)
        }
        var environment = environment
        environment["TERM"] = "xterm-256color"
        environment["COLORTERM"] = "truecolor"
        environment["TERM_PROGRAM"] = "Splash"
        if environment["LANG"] == nil { environment["LANG"] = "en_US.UTF-8" }
        view.startProcess(executable: shell.path, args: shell.arguments, environment: environment.map { "\($0.key)=\($0.value)" },
                          execName: shell.name, currentDirectory: folder.path)
        // Only the app holds the terminal's master, so that its end hangs this shell up, however it ends.
        _ = fcntl(view.process.childfd, F_SETFD, FD_CLOEXEC)
        if let typing { view.type(typing) }
    }

    func paint(_ scheme: ColorScheme) {
        let appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua) ?? NSAppearance.currentDrawing()
        appearance.performAsCurrentDrawingAppearance {
            view.nativeForegroundColor = NSColor.textColor.usingColorSpace(.sRGB) ?? .textColor
            view.nativeBackgroundColor = NSColor.textBackgroundColor.usingColorSpace(.sRGB) ?? .textBackgroundColor
            view.caretColor = NSColor.controlAccentColor
        }
    }

    /// The terminal's foreground process group is not the shell's while a program runs.
    var runsProgram: Bool {
        guard !ended, view.process.shellPid != 0 else { return false }
        let group = tcgetpgrp(view.process.childfd)
        return group > 0 && group != view.process.shellPid
    }

    /// Waits for the shell itself, as SwiftTerm stops waiting once told to terminate.
    func end() {
        guard !ended else { return }
        ended = true
        let shell = view.process.shellPid
        view.terminate()
        guard shell != 0 else { return }
        kill(shell, SIGHUP)
        DispatchQueue.global(qos: .utility).async { waitpid(shell, nil, 0) }
    }

    /// SwiftTerm calls it on the main thread.
    @MainActor
    private final class Delegate: NSObject, @preconcurrency LocalProcessTerminalViewDelegate {
        weak var session: TerminalSession?

        init(_ session: TerminalSession) {
            self.session = session
        }

        func sizeChanged(source: LocalProcessTerminalView, newCols: Int, newRows: Int) {}

        func setTerminalTitle(source: LocalProcessTerminalView, title: String) {
            if !title.isEmpty { session?.title = title }
        }

        func hostCurrentDirectoryUpdate(source: TerminalView, directory: String?) {}

        /// `exitCode` is the shell's status as `waitpid` gives it.
        func processTerminated(source: TerminalView, exitCode: Int32?) {
            session?.ended = true
            if exitCode == 0 { session?.exitedCleanly() }
        }
    }
}

/// Types a line into its shell once the shell's line editor takes the terminal (no canonical input), or after 5 s.
final class TypingTerminalView: LocalProcessTerminalView {
    private var typing: String?

    func type(_ line: String) {
        typing = line + "\n"
        DispatchQueue.main.asyncAfter(deadline: .now() + 5) { [weak self] in self?.typeNow() }
    }

    override func dataReceived(slice: ArraySlice<UInt8>) {
        super.dataReceived(slice: slice)
        guard typing != nil else { return }
        var settings = termios()
        if tcgetattr(process.childfd, &settings) == 0, settings.c_lflag & tcflag_t(ICANON) == 0 { typeNow() }
    }

    private func typeNow() {
        guard let typing else { return }
        self.typing = nil
        send(txt: typing)
    }
}

enum LogSource: String, CaseIterable {
    case server = "Server", downloads = "Downloads"

    @MainActor func url(in state: AppState) -> URL { self == .server ? state.server.log : state.installer.log }
}

struct WithDrawer<Content: View>: View {
    @Environment(AppState.self) private var state
    @ViewBuilder let content: Content

    var body: some View {
        let shown = state.showsDrawer
        // The room is the window's own height, read here: the stack's would grow with the drawer
        // once the content cannot shrink further, and the drawer's clamp would chase it.
        GeometryReader { geo in
            let room = geo.size.height
            // In points; the drawer may fill the window, the content shrunk to nothing.
            let tallest = room == 0 ? 640 : max(120, room)
            let height = min(state.drawerHeight, tallest)
            Stack(shown: shown ? 1 : 0, height: height, room: room,
                  content: content
                    .transaction(value: shown) { $0.animation = nil }
                    // Filled to the top, the content shows nothing, so neither should it speak.
                    .accessibilityHidden(shown && height >= room),
                  drawer: DrawerView(tallest: tallest)
                    .modifier(GivesKeyboardBack(shown: shown))
                    .transaction(value: shown) { $0.animation = nil }
                    .allowsHitTesting(shown)
                    .accessibilityHidden(!shown))
            // Animated here, not where `shown` changes: SwiftUI misses a closing in one turn with unanimated changes.
            .animation(Motion.settle, value: shown)
        }
    }
}

/// The content and the drawer as one stack: the drawer's height a single animated value, so that
/// the window is laid out again at each frame and the two move as one.
private struct Stack<Content: View, Drawer: View>: View, @preconcurrency Animatable {
    /// 0 closed, 1 open; the drawer's share of the animation.
    var shown: CGFloat
    /// The drawer's height when open, and the room both share, in points.
    let height: CGFloat
    let room: CGFloat
    let content: Content
    // Closed, the drawer stays in the window, clipped to no height, which keeps its terminals' views.
    let drawer: Drawer

    var animatableData: CGFloat {
        get { shown }
        set { shown = newValue }
    }

    var body: some View {
        // Whole points keep the content's bottom and the drawer's edge together, each rounded to pixels on its own.
        let drawerHeight = (height * shown).rounded()
        VStack(spacing: 0) {
            // The content keeps the room the drawer leaves, clipped to it: what it cannot shrink
            // below -- a sidebar's header, say -- stays behind the drawer instead of pushing the
            // drawer's bottom out of the window.
            content
                .frame(height: room == 0 ? nil : max(0, room - drawerHeight), alignment: .top)
                .clipped()
            // The drawer lays out at its full height and shows through a window that slides, so
            // its terminals keep their size while it opens and closes.
            drawer
                .frame(height: height, alignment: .top)
                .frame(height: drawerHeight, alignment: .top)
                .clipped()
        }
    }
}

private struct DrawerView: View {
    @Environment(AppState.self) private var state
    let tallest: CGFloat
    @State private var dragged: CGFloat?

    var body: some View {
        let drawer = state.drawer
        let terminal = state.terminalShows ? drawer.terminal : nil
        VStack(spacing: 0) {
            Divider()
                .overlay(alignment: .center) {
                    Color.clear
                        .frame(height: 8)
                        .contentShape(.rect)
                        .pointerStyle(.frameResize(position: .top))
                        .gesture(DragGesture(minimumDistance: 1, coordinateSpace: .global)
                            .onChanged { value in
                                let start = dragged ?? min(state.drawerHeight, tallest)
                                if dragged == nil { dragged = start }
                                state.drawerHeight = min(max(start - value.translation.height, 120), tallest)
                            }
                            .onEnded { _ in dragged = nil })
                }
            HStack(spacing: 10) {
                Segments(selected: drawer.part, pick: { state.showDrawer($0) }, segments: [
                    .init(title: "Terminal", value: .terminal),
                    .init(title: "Logs", value: .logs),
                ])
                switch drawer.part {
                case .terminal: TerminalTabs()
                case .logs:
                    Segments(selected: drawer.log, pick: { drawer.log = $0 },
                             segments: LogSource.allCases.map { .init(title: $0.rawValue, value: $0) })
                    Spacer(minLength: 0)
                    Button {
                        NSWorkspace.shared.activateFileViewerSelecting([drawer.log.url(in: state)])
                    } label: {
                        Image(systemName: "folder")
                    }
                    .buttonStyle(.hover)
                    .help("Show in Finder")
                    .accessibilityLabel("Show in Finder")
                }
                Button {
                    state.toggleDrawer()
                } label: {
                    Image(systemName: "chevron.down")
                }
                .buttonStyle(.hover)
                .help("Hide (⌘J)")
                .accessibilityLabel("Hide Terminal and Logs")
            }
            .padding(.horizontal, 12)
            .frame(height: 36)
            Divider()
            ZStack {
                // Every terminal stays in the window, so that each keeps its view.
                ForEach(drawer.terminals) { session in
                    let picked = drawer.part == .terminal && drawer.terminal == session.id
                    TerminalPane(session: session)
                        .padding(EdgeInsets(top: 6, leading: 10, bottom: 4, trailing: 4))
                        .background(Color(nsColor: .textBackgroundColor))
                        .opacity(picked ? 1 : 0)
                        .allowsHitTesting(picked)
                        .accessibilityHidden(!picked)
                }
                // Only while it shows: hidden, it would follow its file and lay its text out again.
                if state.showsDrawer && drawer.part == .logs {
                    LogText(url: drawer.log.url(in: state)) {
                        drawer.logText = $0
                        $0.takeKeyboard()
                    }
                    .id(drawer.log)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .background(.background)
        .onChange(of: terminal, initial: true) {
            if terminal != nil { drawer.front?.takeKeyboard() }
        }
    }
}

private struct TerminalTabs: View {
    @Environment(AppState.self) private var state

    /// The New Terminal button's scroll id.
    private static let end = "New Terminal"

    var body: some View {
        let drawer = state.drawer
        ScrollViewReader { proxy in
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 4) {
                    ForEach(drawer.terminals) { session in
                        let picked = drawer.terminal == session.id
                        HStack(spacing: 6) {
                            Button { drawer.terminal = session.id } label: {
                                Text(session.title)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                    .frame(maxWidth: 160)
                                    .foregroundStyle(session.ended ? .tertiary : picked ? .primary : .secondary)
                            }
                            .buttonStyle(.plain)
                            Button { drawer.askToClose(session.id) } label: {
                                Image(systemName: "xmark").font(.system(size: 9, weight: .semibold))
                            }
                            .buttonStyle(.plain)
                            .foregroundStyle(.secondary)
                            .help("Close Terminal")
                            .accessibilityLabel("Close Terminal")
                        }
                        .font(.callout)
                        .padding(.horizontal, 10)
                        .frame(height: 26)
                        .background(picked ? AnyShapeStyle(.quaternary) : AnyShapeStyle(.clear), in: .capsule)
                        .id(session.id)
                    }
                    Button { state.newTerminal() } label: {
                        Image(systemName: "plus")
                    }
                    .buttonStyle(.hover)
                    .help("New Terminal")
                    .accessibilityLabel("New Terminal")
                    .id(Self.end)
                }
            }
            .onChange(of: drawer.terminal, initial: true) { _, id in
                guard let id else { return }
                proxy.scrollTo(id == drawer.terminals.last?.id ? AnyHashable(Self.end) : AnyHashable(id))
            }
        }
        .confirmationDialog("Close this terminal?", isPresented: Binding(
            get: { drawer.closing != nil }, set: { if !$0 { drawer.closing = nil } })) {
            Button("Close", role: .destructive) {
                if let id = drawer.closing { drawer.close(id) }
            }
        } message: {
            Text("A program is running in it. Closing the terminal ends the program.")
        }
        Spacer(minLength: 0)
    }
}

private struct TerminalPane: NSViewRepresentable {
    let session: TerminalSession

    func makeNSView(context: Context) -> NSView {
        let container = NSView()
        session.view.removeFromSuperview()
        session.view.frame = container.bounds
        session.view.autoresizingMask = [.width, .height]
        container.addSubview(session.view)
        return container
    }

    func updateNSView(_ container: NSView, context: Context) {
        session.paint(context.environment.colorScheme)
    }
}

/// A log file, read only, followed as it grows; one written again from its start is read again from there.
struct LogText: NSViewRepresentable {
    let url: URL
    var shows: (NSTextView) -> Void = { _ in }

    /// Bytes of the file's end read at first, then the most UTF-16 units held.
    static let limit = 512 * 1024

    func makeNSView(context: Context) -> LogScrollView {
        let scroll = LogScrollView()
        context.coordinator.follow(url, in: scroll)
        shows(scroll.text)
        return scroll
    }

    func updateNSView(_ scroll: LogScrollView, context: Context) {}

    static func dismantleNSView(_ scroll: LogScrollView, coordinator: Coordinator) {
        coordinator.stop()
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    @MainActor
    final class Coordinator {
        private var source: DispatchSourceFileSystemObject?
        private var handle: FileHandle?
        private var offset: UInt64 = 0
        private var lines = LogLines()
        /// The line still being written.
        private var unfinished = Data()
        private weak var scroll: LogScrollView?
        private var url: URL?

        func follow(_ url: URL, in scroll: LogScrollView) {
            self.url = url
            self.scroll = scroll
            reopen()
        }

        func stop() {
            source?.cancel()
            source = nil
        }

        /// A log not written yet is made, empty, so that it can be followed.
        private func reopen() {
            stop()
            clear()
            guard let url else { return }
            try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            let descriptor = open(url.path, O_RDONLY | O_CREAT | O_CLOEXEC, 0o644)
            guard descriptor >= 0 else { return }
            let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
            self.handle = handle
            let size = (try? handle.seekToEnd()) ?? 0
            // From the byte before the last `limit`: a newline there means a line starts with them.
            let tail = UInt64(LogText.limit)
            offset = size > tail ? size - tail - 1 : 0
            lines = LogLines(inside: size > tail)
            read()
            let source = DispatchSource.makeFileSystemObjectSource(
                fileDescriptor: handle.fileDescriptor, eventMask: [.extend, .write, .delete, .rename], queue: .main)
            source.setEventHandler { [weak self] in
                MainActor.assumeIsolated {
                    guard let self, let source = self.source else { return }
                    if !source.data.isDisjoint(with: [.delete, .rename]) { self.reopen() } else { self.read() }
                }
            }
            source.setCancelHandler { try? handle.close() }
            self.source = source
            source.resume()
        }

        private func clear() {
            lines = LogLines()
            unfinished = Data()
            scroll?.text.string = ""
        }

        private func read() {
            guard let handle, let scroll, let storage = scroll.text.textStorage else { return }
            let size = (try? handle.seekToEnd()) ?? 0
            if size < offset {
                // Written again from its start.
                offset = 0
                clear()
            }
            try? handle.seek(toOffset: offset)
            guard let data = try? handle.readToEnd(), !data.isEmpty else { return }
            offset += UInt64(data.count)
            let ended = lines.take(data)
            let shown = unfinished
            unfinished = lines.unfinished
            guard !ended.isEmpty || unfinished != shown else { return }
            let length = String(decoding: shown, as: UTF8.self).utf16.count
            let added = String(decoding: ended + unfinished, as: UTF8.self)
            let unfinishedLength = String(decoding: unfinished, as: UTF8.self).utf16.count
            scroll.keepingPlace {
                storage.replaceCharacters(in: NSRange(location: storage.length - length, length: length), with: NSAttributedString(
                    string: added, attributes: [.font: LogScrollView.font, .foregroundColor: NSColor.labelColor]))
                // Each removal lays the whole text out again, so the oldest lines go an eighth of the limit at a time.
                guard storage.length > LogText.limit else { return 0 }
                let excess = storage.length - LogText.limit / 8 * 7
                let newline = storage.mutableString.range(
                    of: "\n", options: [], range: NSRange(location: excess - 1, length: storage.length - excess + 1))
                let removed = newline.location == NSNotFound ? storage.length - unfinishedLength : NSMaxRange(newline)
                storage.deleteCharacters(in: NSRange(location: 0, length: removed))
                return removed
            }
        }
    }
}

/// A log's text, which keeps its place as it changes: the end while in view, else the line at the top.
final class LogScrollView: NSScrollView {
    static let font = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)

    /// TextKit 1: TextKit 2 estimates the place of lines not yet shown, which moves the view.
    let text = NSTextView(usingTextLayoutManager: false)

    init() {
        super.init(frame: .zero)
        hasVerticalScroller = true
        drawsBackground = false
        text.minSize = .zero
        text.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: .greatestFiniteMagnitude)
        text.isVerticallyResizable = true
        text.autoresizingMask = .width
        text.textContainer?.containerSize = NSSize(width: 0, height: CGFloat.greatestFiniteMagnitude)
        text.textContainer?.widthTracksTextView = true
        text.isEditable = false
        text.isSelectable = true
        text.drawsBackground = false
        text.usesFindBar = true
        text.isIncrementalSearchingEnabled = true
        text.font = Self.font
        text.textColor = .labelColor
        text.textContainerInset = NSSize(width: 10, height: 8)
        documentView = text
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError() }

    override func tile() {
        keepingPlace {
            super.tile()
            return 0
        }
    }

    /// `change` returns how many characters it removed from the start of the text.
    func keepingPlace(_ change: () -> Int) {
        guard let layout = text.layoutManager, let container = text.textContainer else { _ = change(); return }
        let place = place(in: layout, container)
        let removed = change()
        layout.ensureLayout(for: container)
        text.sizeToFit()
        let y: CGFloat
        switch place {
        case .end:
            y = text.bounds.maxY - contentView.bounds.height
        case let .line(character, offset):
            let character = character - removed
            // The line at the top went with the oldest lines.
            guard character >= 0, layout.numberOfGlyphs > 0 else { y = 0; break }
            let line = layout.lineFragmentRect(
                forGlyphAt: min(layout.glyphIndexForCharacter(at: character), layout.numberOfGlyphs - 1), effectiveRange: nil)
            y = line.minY + text.textContainerOrigin.y + offset
        }
        let bounds = contentView.constrainBoundsRect(NSRect(origin: NSPoint(x: contentView.bounds.minX, y: y), size: contentView.bounds.size))
        contentView.scroll(to: bounds.origin)
        reflectScrolledClipView(contentView)
    }

    private enum Place {
        case end
        /// The line starting at `character`, `offset` points above the top of the view.
        case line(Int, CGFloat)
    }

    private func place(in layout: NSLayoutManager, _ container: NSTextContainer) -> Place {
        let visible = text.visibleRect
        guard !visible.isEmpty, visible.maxY < text.bounds.maxY - 1, layout.numberOfGlyphs > 0 else { return .end }
        var range = NSRange()
        let glyph = layout.glyphIndex(for: NSPoint(x: 0, y: visible.minY - text.textContainerOrigin.y), in: container)
        let line = layout.lineFragmentRect(forGlyphAt: glyph, effectiveRange: &range)
        return .line(layout.characterIndexForGlyph(at: range.location), visible.minY - text.textContainerOrigin.y - line.minY)
    }
}
