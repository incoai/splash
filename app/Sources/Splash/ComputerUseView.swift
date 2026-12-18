import AppKit
import SwiftUI

/// The floating Computer Use overlay: a rounded text area with a small microphone button at its
/// end. Speaking fills the area, and stopping dictation runs the task automatically (⌘↩ runs
/// typed text). A model's message appears in a bubble under the area and fades away on its own.
struct ComputerUseView: View {
    @Environment(AppState.self) private var state
    @Bindable var store: ComputerUseStore
    let onClose: () -> Void
    @State private var bubble: Bubble?
    @State private var contentHeight: CGFloat = 120

    private struct Bubble: Equatable {
        let id = UUID()
        let kind: ComputerUseStore.LogEntry.Kind
        let text: String
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            dragStrip
            if !store.permissions.isReady {
                permissions
            }
            ZStack(alignment: .topLeading) {
                TextEditor(text: $store.command)
                    .font(.body)
                    .frame(height: 60)
                    .scrollContentBackground(.hidden)
                    .padding(6)
                    .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 18))
                    .overlay { RoundedRectangle(cornerRadius: 18).strokeBorder(.separator) }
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
                // ⌘↩ runs typed text: a shortcut button, which AppKit intercepts before the
                // text editor sees the key.
                Button("") { runTyped() }
                    .keyboardShortcut(.return, modifiers: .command)
                    .frame(width: 0, height: 0)
                    .opacity(0)
                    .disabled(!canRun || store.isRunning || state.dictation.isActive)
                    .accessibilityHidden(true)
            }
            .frame(height: 72)
            if let bubble {
                messageBubble(bubble)
                    .transition(.opacity.combined(with: .move(edge: .bottom)))
            }
        }
        .padding(12)
        .background {
            GeometryReader { proxy in
                Color.clear
                    .onAppear { contentHeight = proxy.size.height }
                    .onChange(of: proxy.size.height) { _, height in contentHeight = height }
            }
        }
        .background(WindowSizingView(height: contentHeight))
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 20))
        .overlay { RoundedRectangle(cornerRadius: 20).strokeBorder(.separator) }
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
        .task(id: bubble?.id.uuidString ?? "") {
            guard let shown = bubble else { return }
            try? await Task.sleep(for: .seconds(5))
            if bubble?.id == shown.id {
                withAnimation(.easeIn(duration: 0.4)) { bubble = nil }
            }
        }
    }

    /// The top edge: drags the panel, with the close button at its trailing end.
    private var dragStrip: some View {
        HStack(spacing: 8) {
            HStack(spacing: 5) {
                Image(systemName: "line.3.horizontal")
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(.tertiary)
                if store.isRunning {
                    ProgressView().controlSize(.mini)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(.rect)
            .overlay(WindowDragView())
            .help("Drag to Move")
            Button(action: onClose) {
                Image(systemName: "xmark")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.secondary)
                    .frame(width: 18, height: 18)
            }
            .buttonStyle(.plain)
            .help("Close Computer Use")
            .accessibilityLabel("Close Computer Use")
        }
        .frame(height: 14)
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
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 12))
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

    /// Runs the typed task (⌘↩); dictation is not running then.
    private func runTyped() {
        guard canRun, !store.isRunning, !state.dictation.isActive else { return }
        state.startComputerUse(store.command)
    }

    /// Runs the dictated task once its text is in the area.
    private func runDictated() {
        guard canRun, !store.isRunning else { return }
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

/// Resizes the panel window to the overlay's fitting height, anchored at its top edge, so the
/// panel is small until a message bubble appears.
private struct WindowSizingView: NSViewRepresentable {
    /// The content's reported height; changing it makes `updateNSView` run.
    var height: CGFloat

    func makeNSView(context: Context) -> NSView {
        let view = NSView()
        objc_setAssociatedObject(view, &Self.heightKey, NSNumber(value: Double(height)), .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
        DispatchQueue.main.async { Self.resize(view) }
        return view
    }

    func updateNSView(_ view: NSView, context: Context) {
        objc_setAssociatedObject(view, &Self.heightKey, NSNumber(value: Double(height)), .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
        DispatchQueue.main.async { Self.resize(view) }
    }

    private static func resize(_ view: NSView) {
        guard let window = view.window else { return }
        // The height the view last reported, passed through the representable's update.
        let target = Self.targetHeight(for: view)
        guard target > 0, abs(window.frame.height - target) > 1 else { return }
        let top = window.frame.maxY
        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.25
            window.animator().setFrame(NSRect(x: window.frame.minX, y: top - target,
                                              width: window.frame.width, height: target),
                                       display: true)
        }
    }

    private static func targetHeight(for view: NSView) -> CGFloat {
        // The representable's height is stored on its layer-less view via accessibility label
        // avoided: read it from the associated value set in updateNSView.
        if let value = objc_getAssociatedObject(view, &heightKey) as? NSNumber { return CGFloat(value.doubleValue) }
        return view.window?.contentView?.fittingSize.height ?? 0
    }

    private static var heightKey: UInt8 = 0
}

/// A transparent AppKit view over the overlay's top strip: pressing and dragging it moves the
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
                // The top strip, except the close button at its trailing edge.
                let inStrip = point.y >= height - 26 && point.x >= 12 && point.x <= width - 40
                switch event.type {
                case .leftMouseDown where inStrip:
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
            let panel = ComputerUsePanel(contentRect: NSRect(x: 0, y: 0, width: 480, height: 180),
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
        hosting.frame = NSRect(x: 0, y: 0, width: 480, height: 180)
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
