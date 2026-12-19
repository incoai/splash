import AppKit
import SwiftUI

/// The floating Computer Use overlay: just a rounded text area with a small microphone button
/// at its end, on a transparent panel. Speaking fills the area, and stopping dictation runs the
/// task automatically (⌘↩ runs typed text). A model's message appears in a bubble under the
/// area and fades away on its own. The panel drags by its top edge and resizes by any edge.
struct ComputerUseView: View {
    @Environment(AppState.self) private var state
    @Bindable var store: ComputerUseStore
    @State private var bubble: Bubble?
    @State private var showsLog = false

    private struct Bubble: Equatable {
        let id = UUID()
        let kind: ComputerUseStore.LogEntry.Kind
        let text: String
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if !store.permissions.isReady {
                permissions
            }
            ZStack(alignment: .topLeading) {
                TextEditor(text: $store.command)
                    .font(.body)
                    .frame(minHeight: 56, maxHeight: .infinity)
                    .scrollContentBackground(.hidden)
                    .padding(6)
                    .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 18))
                    .overlay { RoundedRectangle(cornerRadius: 18).strokeBorder(.separator) }
                    .shadow(color: .black.opacity(0.12), radius: 8, y: 3)
                    .disabled(store.isRunning)
                if store.command.isEmpty {
                    Text("Speak or type what Splash should do…")
                        .font(.body)
                        .foregroundStyle(.tertiary)
                        .padding(.horizontal, 11)
                        .padding(.top, 13)
                        .allowsHitTesting(false)
                }
                micButton
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomTrailing)
                    .padding(8)
                if store.isRunning {
                    Text("Esc twice to stop")
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                        .padding(.horizontal, 12)
                        .padding(.bottom, 10)
                        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomLeading)
                        .allowsHitTesting(false)
                }
                // ⌘↩ runs typed text: a shortcut button, which AppKit intercepts before the
                // text editor sees the key.
                Button("") { runTyped() }
                    .keyboardShortcut(.return, modifiers: .command)
                    .frame(width: 0, height: 0)
                    .opacity(0)
                    .disabled((!canRun && !store.canResume) || store.isRunning || state.dictation.isActive)
                    .accessibilityLabel("Run Task")
            }
            if showsLog, !store.log.isEmpty {
                logList
                    .transition(.opacity.combined(with: .move(edge: .bottom)))
            } else if let bubble {
                messageBubble(bubble)
                    .transition(.opacity.combined(with: .move(edge: .bottom)))
                    .onTapGesture {
                        withAnimation(.easeOut(duration: 0.2)) { showsLog = true }
                    }
                    .help("Show the Whole Log")
            }
        }
        .background(WindowSizingView(bubblePresent: bubble != nil || showsLog,
                                     permissionsReady: store.permissions.isReady))
        .onAppear { store.refreshPermissions() }
        .task {
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(2))
                store.refreshPermissions()
            }
        }
        .onChange(of: store.log) {
            guard let entry = store.log.last,
                  [.assistant, .result, .error].contains(entry.kind)
            else { return }
            withAnimation(.easeOut(duration: 0.25)) {
                bubble = Bubble(kind: entry.kind, text: entry.text)
            }
        }
        .task(id: "\(bubble?.id.uuidString ?? ""):\(showsLog)") {
            guard let shown = bubble, !showsLog else { return }
            try? await Task.sleep(for: .seconds(5))
            if bubble?.id == shown.id, !showsLog {
                withAnimation(.easeIn(duration: 0.4)) { bubble = nil }
            }
        }
        .onChange(of: store.isRunning) {
            if store.isRunning {
                showsLog = false
                // While an agent runs, its posted keystrokes must reach the other app, so
                // Splash gives up the focus; it takes it back when the run ends.
                NSApp.deactivate()
            } else {
                NSApp.activate()
            }
        }
    }

    private var permissions: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(ComputerUsePermissionKind.allCases, id: \.self) { permission in
                if !granted(permission) {
                    HStack(spacing: 6) {
                        Image(systemName: permission == .screenRecording ? "display" : "cursorarrow.click.2")
                            .foregroundStyle(.secondary)
                        Text(permission.title)
                            .font(.caption)
                        Spacer()
                        Button("Grant") { store.request(permission) }
                            .controlSize(.mini)
                        Button("Settings") { store.openSettings(permission) }
                            .controlSize(.mini)
                    }
                }
            }
        }
        .padding(8)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12))
        .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(.separator) }
    }

    /// Every log entry, shown while the bubble is expanded and closed by tapping it.
    private var logList: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 6) {
                ForEach(store.log) { entry in
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(entry.kind.rawValue.capitalized)
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.secondary)
                            .frame(width: 54, alignment: .leading)
                        Text(entry.text)
                            .font(.caption)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            }
            .padding(10)
        }
        .frame(maxHeight: 160)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
        .overlay { RoundedRectangle(cornerRadius: 16).strokeBorder(.separator) }
        .shadow(color: .black.opacity(0.12), radius: 10, y: 4)
        .onTapGesture {
            withAnimation(.easeIn(duration: 0.2)) { showsLog = false }
        }
        .help("Hide the Log")
    }

    /// A model's message, shown on its own and fading away after a few seconds.
    private func messageBubble(_ bubble: Bubble) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Image(systemName: bubbleSymbol(bubble.kind))
                .font(.caption.weight(.semibold))
                .foregroundStyle(bubbleColor(bubble.kind))
            Text(bubble.text)
                .font(.callout)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(10)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
        .overlay { RoundedRectangle(cornerRadius: 16).strokeBorder(.separator) }
        .shadow(color: .black.opacity(0.12), radius: 10, y: 4)
    }

    private func bubbleSymbol(_ kind: ComputerUseStore.LogEntry.Kind) -> String {
        switch kind {
        case .assistant: "sparkles"
        case .result: "checkmark.circle.fill"
        case .error: "exclamationmark.triangle.fill"
        case .user, .action: "bubble.left.fill"
        }
    }

    private func bubbleColor(_ kind: ComputerUseStore.LogEntry.Kind) -> Color {
        switch kind {
        case .result: .green
        case .error: .red
        default: .secondary
        }
    }

    /// The small round microphone at the text area's end: Speak starts dictation, tapping again
    /// stops it and runs the task, and while the task runs it stops the task.
    private var micButton: some View {
        Button(action: pressSpeakButton) {
            Image(systemName: speakIcon)
                .font(.system(size: speakIcon == "stop.fill" ? 10 : 14, weight: .semibold))
                .foregroundStyle(.white)
                .frame(width: 34, height: 34)
                .background(speakTint, in: .circle)
                .shadow(color: .black.opacity(0.15), radius: 4, y: 2)
        }
        .buttonStyle(.plain)
        .help(speakHelp)
        .accessibilityLabel(speakTitle)
        .keyboardShortcut(".", modifiers: .command)
    }

    private var speakIcon: String {
        if store.isRunning || state.dictation.isActive { return "stop.fill" }
        return "mic"
    }

    private var speakTitle: String {
        if store.isRunning { return "Stop" }
        switch state.dictation.status {
        case .idle: return "Speak"
        case .requesting: return "Preparing"
        case .listening: return "Stop and Run"
        case .transcribing: return "Cancel"
        }
    }

    private var speakTint: AnyShapeStyle {
        if store.isRunning || state.dictation.isActive { return AnyShapeStyle(.red) }
        return AnyShapeStyle(Color.splash)
    }

    private var speakHelp: String {
        if store.isRunning { return "Stop the Task" }
        switch state.dictation.status {
        case .idle: return "Speak the Task"
        case .requesting: return "Stop Dictation"
        case .listening: return "Stop Dictation and Run"
        case .transcribing: return "Cancel Dictation"
        }
    }

    private func granted(_ permission: ComputerUsePermissionKind) -> Bool {
        switch permission {
        case .screenRecording: store.permissions.screenRecording
        case .accessibility: store.permissions.accessibility
        }
    }

    /// Whether the text area holds a task a vision model can run now.
    private var canRun: Bool {
        !store.command.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && state.server.answers
            && state.server.acceptsImages
            && !state.audioMode
    }

    /// Runs the typed task (⌘↩), or continues the session stopped at the step limit; dictation
    /// is not running then.
    private func runTyped() {
        guard !store.isRunning, !state.dictation.isActive else { return }
        if store.canResume {
            state.resumeComputerUse()
            return
        }
        guard canRun else { return }
        state.startComputerUse(store.command)
    }

    /// Runs the dictated task once its text is in the area; starting says why when it can't.
    private func runDictated() {
        guard !store.isRunning,
              !store.command.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { return }
        state.startComputerUse(store.command)
    }

    /// The microphone button: stops a running task, starts or stops dictation. Stopping Mac
    /// dictation runs what it heard at once; stopping a model's recording runs it once the
    /// transcript lands (see `toggleVoice`'s apply).
    private func pressSpeakButton() {
        if store.isRunning {
            state.stopComputerUse()
            return
        }
        if state.dictation.status == .transcribing {
            state.dictation.stop()
            return
        }
        let wasActive = state.dictation.isActive
        let mode = state.voiceInputMode
        toggleVoice()
        if wasActive, mode == .localMac {
            runDictated()
        }
    }

    private func toggleVoice() {
        let base = store.command
        state.dictation.toggle(mode: state.voiceInputMode, apply: { recognized, isFinal in
            store.command = Dictation.merged(base: base, speech: recognized)
            // Partials stream in while speaking; the final transcript runs the task.
            if isFinal {
                runDictated()
            }
        }, transcribe: { url, model in
            try await state.transcribeDictation(url, with: model)
        })
    }
}

/// Grows the panel for a message bubble and shrinks it back when the bubble fades, without
/// fighting a size the user dragged themselves: it only restores a height it grew to.
private struct WindowSizingView: NSViewRepresentable {
    var bubblePresent: Bool
    var permissionsReady: Bool

    func makeNSView(context: Context) -> NSView {
        let view = NSView()
        DispatchQueue.main.async { Self.resize(view, bubble: bubblePresent) }
        return view
    }

    func updateNSView(_ view: NSView, context: Context) {
        DispatchQueue.main.async { Self.resize(view, bubble: bubblePresent) }
    }

    private static var grownKey: UInt8 = 0

    private static func resize(_ view: NSView, bubble: Bool) {
        guard let window = view.window, let content = window.contentView else { return }
        content.layoutSubtreeIfNeeded()
        let fitting = content.fittingSize.height
        guard fitting > 0 else { return }
        let current = window.frame.height
        let grown = (objc_getAssociatedObject(view, &grownKey) as? NSNumber).map { CGFloat($0.doubleValue) }
        let target: CGFloat
        if bubble {
            guard fitting > current + 1 else { return }
            target = fitting
            objc_setAssociatedObject(view, &grownKey, NSNumber(value: Double(fitting)), .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
        } else if let grown, abs(current - grown) <= 3 {
            target = fitting
            objc_setAssociatedObject(view, &grownKey, nil, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
        } else {
            return
        }
        guard abs(current - target) > 1 else { return }
        let top = window.frame.maxY
        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.25
            window.animator().setFrame(NSRect(x: window.frame.minX, y: top - target,
                                              width: window.frame.width, height: target),
                                       display: true)
        }
    }
}

/// Owns the floating Computer Use panel. Opening it hides the app's regular windows; while a
/// task runs Splash gives up the focus so the agent's keystrokes reach the other apps, and it
/// takes it back after. Closing the panel restores the windows. The toolbar button, the
/// menu-bar panel and ⌘⇧U all toggle it.
@MainActor
final class ComputerUsePanelController {
    static let shared = ComputerUsePanelController()

    private var panel: ComputerUsePanel?
    private var hiddenWindows: [NSWindow] = []
    private weak var state: AppState?
    private var placed = false
    private var globalEscapeMonitor: Any?
    private var localEscapeMonitor: Any?
    private var lastEscape = Date.distantPast

    private final class ComputerUsePanel: NSPanel {
        struct Edge: OptionSet, Sendable {
            let rawValue: Int
            static let left = Edge(rawValue: 1 << 0)
            static let right = Edge(rawValue: 1 << 1)
            static let bottom = Edge(rawValue: 1 << 2)
            static let top = Edge(rawValue: 1 << 3)
        }

        private var dragStartMouse: NSPoint?
        private var dragStartOrigin: NSPoint?
        private var resizeEdge: Edge?
        private var resizeStartMouse: NSPoint?
        private var resizeStartFrame: NSRect?

        override var canBecomeKey: Bool { true }
        override var canBecomeMain: Bool { false }

        override func sendEvent(_ event: NSEvent) {
            if let contentView {
                let point = event.locationInWindow
                let width = contentView.bounds.width
                let height = contentView.bounds.height
                var edge = Edge()
                if point.x < 8 { edge.insert(.left) }
                if point.x > width - 8 { edge.insert(.right) }
                if point.y < 8 { edge.insert(.bottom) }
                if point.y > height - 8 { edge.insert(.top) }
                switch event.type {
                case .leftMouseDown where point.y >= height - 16 && !edge.contains(.left) && !edge.contains(.right):
                    // The top strip: record the drag and move the panel with it.
                    dragStartMouse = NSEvent.mouseLocation
                    dragStartOrigin = frame.origin
                    return
                case .leftMouseDown where !edge.isEmpty:
                    resizeEdge = edge
                    resizeStartMouse = NSEvent.mouseLocation
                    resizeStartFrame = frame
                    return
                case .leftMouseDragged:
                    if let edge = resizeEdge, let startMouse = resizeStartMouse, let startFrame = resizeStartFrame {
                        resize(edge: edge, startMouse: startMouse, startFrame: startFrame)
                        return
                    }
                    if let startMouse = dragStartMouse, let startOrigin = dragStartOrigin {
                        let current = NSEvent.mouseLocation
                        setFrameOrigin(NSPoint(x: startOrigin.x + current.x - startMouse.x,
                                               y: startOrigin.y + current.y - startMouse.y))
                        return
                    }
                case .leftMouseUp:
                    if resizeEdge != nil {
                        resizeEdge = nil
                        resizeStartMouse = nil
                        resizeStartFrame = nil
                    }
                    if dragStartMouse != nil {
                        dragStartMouse = nil
                        dragStartOrigin = nil
                    }
                default:
                    break
                }
            }
            super.sendEvent(event)
        }

        /// Resizes the panel by the edge or corner the user grabbed, at least 280×96 points.
        private func resize(edge: Edge, startMouse: NSPoint, startFrame: NSRect) {
            let current = NSEvent.mouseLocation
            let dx = current.x - startMouse.x
            let dy = current.y - startMouse.y
            var frame = startFrame
            if edge.contains(.right) { frame.size.width = startFrame.width + dx }
            if edge.contains(.left) {
                frame.origin.x = startFrame.minX + dx
                frame.size.width = startFrame.width - dx
            }
            if edge.contains(.top) { frame.size.height = startFrame.height + dy }
            if edge.contains(.bottom) {
                frame.origin.y = startFrame.minY + dy
                frame.size.height = startFrame.height - dy
            }
            if frame.width < 280 {
                if edge.contains(.left) { frame.origin.x = startFrame.maxX - 280 }
                frame.size.width = 280
            }
            if frame.height < 96 {
                if edge.contains(.bottom) { frame.origin.y = startFrame.maxY - 96 }
                frame.size.height = 96
            }
            setFrame(frame, display: true)
        }
    }

    /// Toggles the panel: opens it from the toolbar button, menu-bar panel or ⌘⇧U, and closes
    /// it when one of them is used again while it shows.
    func toggle(state: AppState) {
        self.state = state
        if panel?.isVisible == true {
            close()
        } else {
            show(state: state)
        }
    }

    func show(state: AppState) {
        self.state = state
        if panel == nil {
            let panel = ComputerUsePanel(contentRect: NSRect(x: 0, y: 0, width: 480, height: 120),
                                         styleMask: [.borderless, .nonactivatingPanel, .resizable],
                                         backing: .buffered, defer: false)
            panel.isFloatingPanel = true
            panel.level = .floating
            panel.hidesOnDeactivate = false
            panel.isMovable = true
            panel.isMovableByWindowBackground = true
            panel.becomesKeyOnlyIfNeeded = true
            panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
            panel.backgroundColor = .clear
            panel.isOpaque = false
            panel.hasShadow = true
            panel.title = "Computer Use"
            self.panel = panel
        }
        guard let panel else { return }
        installEscapeMonitors()
        let root = ComputerUseView(store: state.computerUse)
            .environment(state)
        let hosting = NSHostingView(rootView: root)
        hosting.frame = NSRect(x: 0, y: 0, width: 480, height: 120)
        hosting.autoresizingMask = [.width, .height]
        panel.contentView = hosting
        if !panel.isVisible {
            hiddenWindows = NSApp.windows.filter { $0 !== panel && !($0 is NSPanel) && $0.isVisible }
            hiddenWindows.forEach { $0.orderOut(nil) }
            if let visible = NSScreen.main?.visibleFrame ?? NSScreen.screens.first?.visibleFrame, !placed {
                let size = panel.frame.size
                panel.setFrameOrigin(NSPoint(x: visible.midX - size.width / 2,
                                             y: visible.maxY - size.height - 24))
                placed = true
            }
            panel.orderFrontRegardless()
        }
        state.showsComputerUsePanel = true
        state.computerUse.refreshPermissions()
    }

    func close() {
        state?.computerUse.stop()
        state?.dictation.stop()
        panel?.orderOut(nil)
        removeEscapeMonitors()
        state?.showsComputerUsePanel = false
        let windows = hiddenWindows
        hiddenWindows = []
        windows.forEach { $0.makeKeyAndOrderFront(nil) }
        NSApp.activate()
    }

    private func installEscapeMonitors() {
        guard globalEscapeMonitor == nil, localEscapeMonitor == nil else { return }
        globalEscapeMonitor = NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { [weak self] event in
            if Self.isToggleShortcut(event) {
                Task { @MainActor [weak self] in self?.toggleFromShortcut() }
            } else if event.keyCode == 53 {
                Task { @MainActor [weak self] in self?.escapePressed() }
            }
        }
        localEscapeMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            if Self.isToggleShortcut(event) {
                Task { @MainActor [weak self] in self?.toggleFromShortcut() }
                return nil
            }
            if event.keyCode == 53 {
                Task { @MainActor [weak self] in self?.escapePressed() }
            }
            return event
        }
    }

    /// ⌘⇧U, the Computer Use shortcut, in either application.
    private static func isToggleShortcut(_ event: NSEvent) -> Bool {
        event.keyCode == 0x20 && event.modifierFlags.contains(.command) && event.modifierFlags.contains(.shift)
    }

    private func toggleFromShortcut() {
        guard let state else { return }
        toggle(state: state)
    }

    private func removeEscapeMonitors() {
        if let globalEscapeMonitor { NSEvent.removeMonitor(globalEscapeMonitor) }
        if let localEscapeMonitor { NSEvent.removeMonitor(localEscapeMonitor) }
        globalEscapeMonitor = nil
        localEscapeMonitor = nil
    }

    /// Two Escape presses within a second stop the session, as Skydive's stop shortcut does.
    private func escapePressed() {
        guard panel?.isVisible == true else { return }
        let now = Date.now
        if now.timeIntervalSince(lastEscape) <= 1 {
            lastEscape = .distantPast
            close()
        } else {
            lastEscape = now
            state?.computerUse.refreshPermissions()
        }
    }
}
