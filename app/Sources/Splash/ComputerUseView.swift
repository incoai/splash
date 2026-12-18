import AppKit
import SwiftUI

/// The floating Computer Use overlay: one Speak button and a text area. Speaking fills the
/// text area and stopping dictation runs the task automatically; the area below shows the
/// model's status, actions and results as they happen.
struct ComputerUseView: View {
    @Environment(AppState.self) private var state
    @Bindable var store: ComputerUseStore
    let onClose: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            if !store.permissions.isReady {
                permissions
            }
            modelLine
            command
            status
            log
        }
        .padding(16)
        .frame(width: 480, height: 460, alignment: .topLeading)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
        .overlay { RoundedRectangle(cornerRadius: 16).strokeBorder(.separator) }
        .onAppear { store.refreshPermissions() }
        .task {
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(2))
                store.refreshPermissions()
            }
        }
    }

    private var appName: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String
            ?? Bundle.main.object(forInfoDictionaryKey: "CFBundleName") as? String
            ?? "Splash"
    }

    private var header: some View {
        HStack(spacing: 8) {
            HStack(spacing: 8) {
                Image(systemName: "line.3.horizontal")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.tertiary)
                Image(systemName: "cursorarrow.rays")
                    .foregroundStyle(.tint)
                Text("Computer Use")
                    .font(.headline)
                Spacer()
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(.rect)
            .overlay(WindowDragView())
            .help("Drag to Move")
            Button(action: onClose) {
                Image(systemName: "xmark")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(.secondary)
                    .frame(width: 22, height: 22)
            }
            .buttonStyle(.plain)
            .help("Close Computer Use")
            .accessibilityLabel("Close Computer Use")
        }
    }

    private var permissions: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Computer Use needs two macOS permissions for \(appName)")
                .font(.callout.weight(.medium))
            ForEach(ComputerUsePermissionKind.allCases, id: \.self) { permission in
                if !granted(permission) {
                    HStack(spacing: 8) {
                        Image(systemName: permission == .screenRecording ? "display" : "cursorarrow.click.2")
                            .foregroundStyle(.secondary)
                        Text("\(permission.title) permission")
                        Spacer()
                        Button("Grant") { store.request(permission) }
                            .controlSize(.small)
                        Button("Settings") { store.openSettings(permission) }
                            .controlSize(.small)
                    }
                }
            }
            HStack {
                Text("Enable \(appName) in System Settings. After granting Screen Recording, quit and reopen \(appName).")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Check Again") { store.refreshPermissions() }
                    .controlSize(.small)
            }
        }
        .padding(10)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 10))
    }

    private var modelLine: some View {
        HStack(spacing: 6) {
            Image(systemName: "eye")
                .foregroundStyle(.secondary)
            let model = state.server.model.map(state.displayName(of:)) ?? "No model running"
            Text(model)
                .font(.callout)
                .lineLimit(1)
                .truncationMode(.tail)
            Spacer()
            if !state.server.answers {
                Text("Start a model in Splash")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else if !state.server.acceptsImages {
                Text("Vision model needed")
                    .font(.caption)
                    .foregroundStyle(.orange)
            }
        }
    }

    private var command: some View {
        VStack(alignment: .leading, spacing: 8) {
            ZStack(alignment: .topLeading) {
                TextEditor(text: $store.command)
                    .font(.body)
                    .frame(height: 72)
                    .scrollContentBackground(.hidden)
                    .padding(6)
                    .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 8))
                    .overlay { RoundedRectangle(cornerRadius: 8).strokeBorder(.separator) }
                    .disabled(store.isRunning)
                if store.command.isEmpty {
                    Text("Speak or type what Splash should do…")
                        .font(.body)
                        .foregroundStyle(.tertiary)
                        .padding(.horizontal, 11)
                        .padding(.top, 13)
                        .allowsHitTesting(false)
                }
            }
            HStack(spacing: 10) {
                speakButton
                if state.dictation.isActive {
                    Text(dictationPhrase)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else if store.isRunning {
                    Text("Working…")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Text("⌘↩ runs typed text")
                    .font(.caption)
                    .foregroundStyle(.tertiary)
                // ⌘↩ runs typed text: a shortcut button, which AppKit intercepts before the
                // text editor sees the key.
                Button("") { runTyped() }
                    .keyboardShortcut(.return, modifiers: .command)
                    .frame(width: 0, height: 0)
                    .opacity(0)
                    .disabled(!canRun || store.isRunning || state.dictation.isActive)
                    .accessibilityHidden(true)
            }
        }
    }

    /// The one button: Speak starts dictation, tapping again stops it and runs the task, and
    /// while the task runs it stops the task.
    private var speakButton: some View {
        Button(action: pressSpeakButton) {
            HStack(spacing: 6) {
                Image(systemName: speakIcon)
                    .font(.system(size: speakIcon == "stop.fill" ? 10 : 14, weight: .semibold))
                Text(speakTitle)
                    .font(.callout.weight(.semibold))
            }
            .frame(minWidth: 92)
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
        }
        .buttonStyle(.borderedProminent)
        .tint(speakTint)
        .help(speakHelp)
        .accessibilityLabel(speakTitle)
        .keyboardShortcut(".", modifiers: .command)
    }

    private var speakIcon: String {
        if store.isRunning || state.dictation.status == .transcribing { return "stop.fill" }
        return state.dictation.isActive ? "stop.fill" : "mic"
    }

    private var speakTitle: String {
        if store.isRunning { return "Stop" }
        switch state.dictation.status {
        case .idle: return "Speak"
        case .requesting: return "Preparing…"
        case .listening: return "Stop & Run"
        case .transcribing: return "Cancel"
        }
    }

    private var speakTint: Color? {
        if store.isRunning || state.dictation.isActive { return .red }
        return nil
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

    private var status: some View {
        HStack(spacing: 8) {
            if store.isRunning {
                ProgressView().controlSize(.small)
            } else {
                Circle()
                    .fill(statusColor)
                    .frame(width: 8, height: 8)
            }
            Text(store.status)
                .font(.callout.weight(.medium))
                .lineLimit(2)
                .textSelection(.enabled)
        }
    }

    private var log: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 6) {
                    if store.log.isEmpty {
                        Text("Tap Speak, say what Splash should do, then tap Stop & Run. Splash takes one screen action at a time and shows what it does here. Press Escape twice to take back control.")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    ForEach(store.log) { entry in
                        logRow(entry)
                            .id(entry.id)
                    }
                }
                .padding(10)
            }
            .frame(maxHeight: 168)
            .background(.quaternary.opacity(0.35), in: RoundedRectangle(cornerRadius: 10))
            .onChange(of: store.log) {
                if let last = store.log.last { proxy.scrollTo(last.id, anchor: .bottom) }
            }
        }
    }

    private func logRow(_ entry: ComputerUseStore.LogEntry) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(label(entry.kind))
                .font(.caption.weight(.semibold))
                .foregroundStyle(color(entry.kind))
                .frame(width: 48, alignment: .leading)
            Text(entry.text)
                .font(.callout)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func label(_ kind: ComputerUseStore.LogEntry.Kind) -> String {
        switch kind {
        case .user: "You"
        case .assistant: "Model"
        case .action: "Action"
        case .result: "Result"
        case .error: "Error"
        }
    }

    private func color(_ kind: ComputerUseStore.LogEntry.Kind) -> Color {
        switch kind {
        case .user, .assistant: .secondary
        case .action: .blue
        case .result: .green
        case .error: .red
        }
    }

    private var statusColor: Color {
        switch store.phase {
        case .idle, .needsPermission: .secondary
        case .running: .blue
        case .stopped: .orange
        case .finished: .green
        case .failed: .red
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

    private var dictationPhrase: String {
        switch state.dictation.status {
        case .idle: ""
        case .requesting: "Preparing dictation…"
        case .listening: "Listening…"
        case .transcribing: "Transcribing…"
        }
    }

    /// Runs the typed task (⌘↩ in the text area); dictation is not running then.
    private func runTyped() {
        guard canRun, !store.isRunning, !state.dictation.isActive else { return }
        state.startComputerUse(store.command)
    }

    /// Runs the dictated task once its text is in the area. Used after dictation stops, and
    /// from the transcript a local model finishes transcribing (dictation still transcribing
    /// then, which `startComputerUse` stops first).
    private func runDictated() {
        guard canRun, !store.isRunning else { return }
        state.startComputerUse(store.command)
    }

    /// The Speak button: stops a running task, starts or stops dictation. Stopping Mac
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
        state.dictation.toggle(mode: state.voiceInputMode, apply: { recognized in
            store.command = Dictation.merged(base: base, speech: recognized)
            // A local model's transcript arrives once, complete: run it as soon as it lands.
            if case .model = state.voiceInputMode {
                runDictated()
            }
        }, transcribe: { url, model in
            try await state.transcribeDictation(url, with: model)
        })
    }
}

/// A transparent AppKit view over the overlay's header: pressing and dragging it moves the
/// borderless panel, which SwiftUI content otherwise swallows.
private struct WindowDragView: NSViewRepresentable {
    func makeNSView(context: Context) -> DragView { DragView() }
    func updateNSView(_ view: DragView, context: Context) {}

    final class DragView: NSView {
        override var acceptsFirstResponder: Bool { false }

        override func mouseDown(with event: NSEvent) {
            if let window {
                window.performDrag(with: event)
            } else {
                super.mouseDown(with: event)
            }
        }

        override func resetCursorRects() {
            super.resetCursorRects()
            addCursorRect(bounds, cursor: .openHand)
        }
    }
}

/// Owns the floating Computer Use panel. Opening it hides the app's regular windows and
/// deactivates Splash so the agent acts on the user's other apps; closing it restores them.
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
        private var dragStartMouse: NSPoint?
        private var dragStartOrigin: NSPoint?

        override var canBecomeKey: Bool { true }
        override var canBecomeMain: Bool { false }

        override func sendEvent(_ event: NSEvent) {
            if let contentView {
                let point = event.locationInWindow
                let width = contentView.bounds.width
                let height = contentView.bounds.height
                // The header strip, except the close button at its trailing edge.
                let inHeader = point.y >= height - 46 && point.x >= 12 && point.x <= width - 48
                switch event.type {
                case .leftMouseDown where inHeader:
                    dragStartMouse = NSEvent.mouseLocation
                    dragStartOrigin = frame.origin
                    return
                case .leftMouseDragged:
                    if let startMouse = dragStartMouse, let startOrigin = dragStartOrigin {
                        let current = NSEvent.mouseLocation
                        setFrameOrigin(NSPoint(x: startOrigin.x + current.x - startMouse.x,
                                               y: startOrigin.y + current.y - startMouse.y))
                        return
                    }
                case .leftMouseUp:
                    if dragStartMouse != nil {
                        dragStartMouse = nil
                        dragStartOrigin = nil
                        return
                    }
                default:
                    break
                }
            }
            super.sendEvent(event)
        }
    }

    func show(state: AppState) {
        self.state = state
        if panel == nil {
            let panel = ComputerUsePanel(contentRect: NSRect(x: 0, y: 0, width: 480, height: 460),
                                         styleMask: [.borderless, .nonactivatingPanel],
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
        let root = ComputerUseView(store: state.computerUse,
                                   onClose: { [weak self] in self?.close() })
            .environment(state)
        let hosting = NSHostingView(rootView: root)
        hosting.frame = NSRect(x: 0, y: 0, width: 480, height: 460)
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
            NSApp.deactivate()
        }
        state.computerUse.refreshPermissions()
    }

    func close() {
        state?.computerUse.stop()
        state?.dictation.stop()
        panel?.orderOut(nil)
        removeEscapeMonitors()
        let windows = hiddenWindows
        hiddenWindows = []
        windows.forEach { $0.makeKeyAndOrderFront(nil) }
        NSApp.activate()
    }

    private func installEscapeMonitors() {
        guard globalEscapeMonitor == nil, localEscapeMonitor == nil else { return }
        globalEscapeMonitor = NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard event.keyCode == 53 else { return }
            Task { @MainActor [weak self] in self?.escapePressed() }
        }
        localEscapeMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            if event.keyCode == 53 {
                Task { @MainActor [weak self] in self?.escapePressed() }
            }
            return event
        }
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
