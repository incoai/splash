import AppKit
import SwiftUI

@main
struct SplashApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate

    var body: some Scene {
        @Bindable var state = delegate.state
        let updates = delegate.updates
        Window("Splash", id: "main") {
            MainView()
                .environment(state)
        }
        .defaultSize(width: 1120, height: 780)
        .commands { SplashCommands(state: state, updates: updates) }

        Settings {
            SettingsView()
                .environment(state)
        }

        MenuBarExtra(isInserted: $state.showsMenuBarIcon) {
            MenuBarPanel()
                .environment(state)
        } label: {
            Image(nsImage: SplashMark.menuBarImage(serving: state.server.answers))
                .accessibilityLabel("Splash")
        }
        .menuBarExtraStyle(.window)
    }
}

/// The menus' commands; those of the window bring it forward, opening it where it is closed.
struct SplashCommands: Commands {
    let state: AppState
    let updates: Updates
    @Environment(\.openWindow) private var openWindow

    var body: some Commands {
        let shows = state.windowShows
        CommandGroup(after: .appInfo) {
            Button("Check for Updates…") { updates.check() }
                .disabled(!updates.canCheck)
        }
        CommandGroup(after: .pasteboard) {
            Button("Find…") { state.drawer.find() }
                .keyboardShortcut("f")
                .disabled(!state.available || !shows || !state.showsDrawer)
        }
        CommandGroup(replacing: .newItem) {
            Button("New Chat") {
                inWindow {
                    state.section = .chat
                    state.newChat()
                    state.draft.focus()
                }
            }
            .keyboardShortcut("n")
            .disabled(!state.available)
        }
        CommandGroup(replacing: .toolbar) {
            Button(shows && state.showsSidebar ? "Hide Sidebar" : "Show Sidebar") {
                if shows { state.toggleSidebar() } else { inWindow { state.showsSidebar = true } }
            }
            .keyboardShortcut("b")
            .disabled(!state.available || state.section == .server)
            Button(shows && state.showsDrawer ? "Hide Terminal and Logs" : "Show Terminal and Logs") {
                if shows { state.toggleDrawer() } else { inWindow { state.showDrawer(state.drawer.part) } }
            }
            .keyboardShortcut("j")
            .disabled(!state.available)
            Button("New Terminal") {
                inWindow {
                    state.newTerminal()
                    state.showDrawer(.terminal)
                }
            }
            .keyboardShortcut("t", modifiers: [.command, .shift])
            .disabled(!state.available)
            Divider()
            Button("Server") { inWindow { state.section = .server } }
                .keyboardShortcut("1")
                .disabled(!state.available)
            Button("Chat") { inWindow { state.section = .chat } }
                .keyboardShortcut("2")
                .disabled(!state.available)
        }
        CommandGroup(replacing: .help) {
            Button("Show Server Log") { Self.open(state.server.log) }
            Button("Show Download Log") { Self.open(state.installer.log) }
        }
    }

    private func inWindow(_ change: () -> Void) {
        change()
        openWindow(id: "main")
    }

    /// A log not written yet is made, empty, for the app that shows logs to follow.
    private static func open(_ url: URL) {
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: url.path) { FileManager.default.createFile(atPath: url.path, contents: nil) }
        NSWorkspace.shared.open(url)
    }
}

/// Owns the app's state and its updates, and stops the model and the downloads before the app quits.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let state: AppState
    let updates = Updates()
    private let question = QuitQuestion()

    override convenience init() {
        guard let runtime = Runtime.locate() else {
            let alert = NSAlert()
            alert.messageText = "Splash is damaged"
            alert.informativeText = "Its runtime is missing. Download Splash again."
            alert.runModal()
            exit(1)
        }
        self.init(state: AppState(runtime: runtime, folders: .user, keychain: Keychain.app, defaults: .standard, shell: { .login }))
    }

    init(state: AppState) {
        self.state = state
        super.init()
    }

    /// SIGTERM, which quits without asking first.
    private var termination: DispatchSourceSignal?
    /// Whether the quit under way goes ahead without asking.
    private var quitsAtOnce = false

    /// Caught, not ignored: a program the app starts would inherit an ignored signal.
    static func catchTerminate() {
        signal(SIGTERM) { _ in }
    }

    func applicationWillFinishLaunching(_ notification: Notification) {
        applyActivationPolicy()
        state.dockIconChanged = { [weak self] in self?.applyActivationPolicy() }
    }

    /// Shows the Dock icon and the app's own menu bar, or hides both for the menu bar's panel
    /// alone, as `AppState.showsDockIcon` says. A change can order the app's windows out as its
    /// activation policy changes; they come back where they were, and key, so that the Settings
    /// window stays up to be seen and changed back.
    private func applyActivationPolicy() {
        let policy = Self.activationPolicy(showsDockIcon: state.showsDockIcon)
        guard NSApp.activationPolicy() != policy else { return }
        let key = NSApp.keyWindow
        let windows = NSApp.windows.filter(\.isVisible)
        NSApp.setActivationPolicy(policy)
        for window in windows where !window.isVisible { window.orderFront(nil) }
        if let key, key.isVisible { key.makeKey() }
        if !windows.isEmpty { NSApp.activate() }
    }

    /// The app's activation policy: a regular app with a Dock icon and a menu bar of its own, or an
    /// accessory app with neither.
    nonisolated static func activationPolicy(showsDockIcon: Bool) -> NSApplication.ActivationPolicy {
        showsDockIcon ? .regular : .accessory
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        // One Splash at a time: the first launched stays, unless it runs from the disk image.
        if let id = Bundle.main.bundleIdentifier, let first = NSRunningApplication.runningApplications(withBundleIdentifier: id)
            .filter({ !$0.isTerminated })
            .min(by: { ($0.launchDate ?? .distantFuture, $0.processIdentifier) < ($1.launchDate ?? .distantFuture, $1.processIdentifier) }),
            first != .current, let bundle = first.bundleURL {
            if AppState.mustMoveToApplications(bundle) {
                first.terminate()
            } else {
                NSWorkspace.shared.openApplication(at: bundle, configuration: NSWorkspace.OpenConfiguration())
                NSApp.terminate(nil)
                return
            }
        }
        // The system's URL cache would keep the last chat, its reply and the API key on the disk in plain text.
        URLCache.shared.removeAllCachedResponses()
        URLCache.shared = URLCache(memoryCapacity: 0, diskCapacity: 0)
        Self.catchTerminate()
        // Off the main queue, which stands still while Sparkle says that the app is up to date.
        termination = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global())
        termination?.setEventHandler { @Sendable [weak self] in
            self?.performSelector(onMainThread: #selector(AppDelegate.quitAtOnce), with: nil, waitUntilDone: false,
                                  modes: [RunLoop.Mode.common.rawValue])
        }
        termination?.resume()
        updates.start()
        Task {
            await state.launch()
            state.startLastModel()
        }
    }

    @objc private func quitAtOnce() {
        quitsAtOnce = true
        // An alert of Sparkle's holds up the main queue, which reports the model's end: the app terminates once it is gone.
        NSApp.abortModal()
        NSApp.perform(#selector(NSApplication.terminate(_:)), with: nil, afterDelay: 0)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }

    func applicationWillTerminate(_ notification: Notification) {
        state.draft.save()
        state.chats.flush()
        state.keepKey()
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        let state = state
        if asksFirst, let message = state.quitCost.message {
            question.ask(message) { [weak self] in self?.quitAtOnce() }
            return .terminateCancel
        }
        question.close()
        guard state.busy else { return .terminateNow }
        state.quit()
        Task {
            while state.busy {
                try? await Task.sleep(for: .milliseconds(200))
            }
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }

    private var asksFirst: Bool {
        !quitsAtOnce && Self.isUserQuit(NSAppleEventManager.shared().currentAppleEvent)
    }

    /// The app's own menus and ⌘Q send no quit event; of the events, only the Dock's is the user's.
    static func isUserQuit(_ event: NSAppleEventDescriptor?) -> Bool {
        guard let event else { return true }
        return isDock(event.attributeDescriptor(forKeyword: AEKeyword(keySenderPIDAttr))?.int32Value)
    }

    static func isDock(_ pid: pid_t?) -> Bool {
        pid.flatMap(NSRunningApplication.init(processIdentifier:))?.bundleIdentifier == "com.apple.dock"
    }
}

/// Asks whether to quit; not with `runModal`, which refuses the quit events of scripts and of a log-out.
@MainActor
private final class QuitQuestion: NSObject {
    private var alert: NSAlert?
    private var quit: (() -> Void)?

    func ask(_ message: String, quit: @escaping () -> Void) {
        // In the background the system may keep the app behind; its icon then bounces.
        NSApp.activate()
        NSApp.requestUserAttention(.criticalRequest)
        if let alert {
            (alert.window.sheetParent ?? alert.window).makeKeyAndOrderFront(nil)
            return
        }
        let alert = NSAlert()
        alert.messageText = "Quit Splash?"
        alert.informativeText = message
        // AppKit gives the first button Return, and Cancel Escape.
        for (title, action) in [("Quit", #selector(quitChosen)), ("Cancel", #selector(cancelChosen))] {
            let button = alert.addButton(withTitle: title)
            button.target = self
            button.action = action
        }
        alert.layout()
        self.alert = alert
        self.quit = quit
        if let window = NSApp.mainWindow, window.isVisible, window.attachedSheet == nil {
            window.beginSheet(alert.window)
        } else {
            alert.window.center()
            alert.window.makeKeyAndOrderFront(nil)
        }
    }

    @objc private func quitChosen() {
        let quit = quit
        close()
        quit?()
    }

    @objc private func cancelChosen() {
        close()
    }

    func close() {
        guard let window = alert?.window else { return }
        if let parent = window.sheetParent { parent.endSheet(window) } else { window.orderOut(nil) }
        alert = nil
        quit = nil
    }
}

extension NSResponder {
    /// Shows the find bar of this responder, or of the first after it that has one.
    func showFindBar() {
        let find = NSMenuItem()
        find.tag = Int(NSFindPanelAction.showFindPanel.rawValue)
        _ = tryToPerform(#selector(NSTextView.performFindPanelAction(_:)), with: find)
    }
}
