import AppKit
import Darwin
import Foundation
import Security
import Synchronization
import Testing

@testable import Splash

/// Waits until `condition` holds, polling it, and fails the test once `seconds` have passed.
@MainActor
func waitFor(_ condition: @autoclosure () async -> Bool, _ what: @autoclosure () -> String = "the condition",
             seconds: Double = 10, sourceLocation: SourceLocation = #_sourceLocation) async throws {
    let deadline = ContinuousClock.now + .seconds(seconds)
    while !(await condition()) {
        // Let queued main-actor callbacks run before the final deadline check. Snapshot work
        // can hold the actor past the deadline with a completion waiting behind the last poll.
        try await Task.sleep(for: .milliseconds(20))
        if ContinuousClock.now >= deadline {
            try #require(await condition(), "timed out waiting for \(what())", sourceLocation: sourceLocation)
            return
        }
    }
}

/// What `read` gives of the app's state, from now on: its value now, then at each change of it, as
/// the turn of the main actor that changed it left it, which is what a window could draw. A test
/// then says every state a flow went through, not only those it stopped to look at.
@MainActor
final class Seen<Value: Equatable> {
    private var seen: [Value] = []
    private let read: () -> Value

    init(_ read: @escaping () -> Value) {
        self.read = read
        look()
    }

    /// The values so far, each unlike the one before it, the one the state has now last: a change
    /// just made is there, and stays, though the turn that looks at it has yet to run and may
    /// find the next one.
    var values: [Value] {
        note(read())
        return seen
    }

    /// What `part` of the values was, each unlike the one before it: the order a part went
    /// through its states in, whatever else changed between them.
    func each<Part: Equatable>(_ part: (Value) -> Part) -> [Part] {
        values.map(part).reduce(into: []) { parts, next in
            if parts.last != next { parts.append(next) }
        }
    }

    private func look() {
        // Told before the change is made: the next turn reads what it left.
        note(withObservationTracking(read) { [weak self] in
            Task { @MainActor in self?.look() }
        })
    }

    private func note(_ value: Value) {
        if seen.last != value { seen.append(value) }
    }
}

/// A loopback port nothing listens on now, as the system picks one.
func freePort() -> Int {
    let socket = Darwin.socket(AF_INET, SOCK_STREAM, 0)
    defer { close(socket) }
    var address = sockaddr_in(sin_len: UInt8(MemoryLayout<sockaddr_in>.size), sin_family: sa_family_t(AF_INET),
                              sin_port: 0, sin_addr: in_addr(s_addr: inet_addr("127.0.0.1")), sin_zero: (0, 0, 0, 0, 0, 0, 0, 0))
    var length = socklen_t(MemoryLayout<sockaddr_in>.size)
    withUnsafeMutablePointer(to: &address) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            _ = bind(socket, $0, length)
            _ = getsockname(socket, $0, &length)
        }
    }
    return Int(UInt16(bigEndian: address.sin_port))
}

extension NSView {
    /// The first text view in this view that is no field editor: the composer's, in the Chat.
    var firstTextView: NSTextView? {
        func textViews(in view: NSView) -> [NSTextView] {
            view.subviews.flatMap { ($0 as? NSTextView).map { [$0] } ?? textViews(in: $0) }
        }
        return textViews(in: self).first { !$0.isFieldEditor }
    }

    /// The scroll view of the page this view shows (`AppKitScroll`): of those in it, the one whose
    /// content is the tallest.
    var pageScroll: NSScrollView? {
        func scrollViews(in view: NSView) -> [NSScrollView] {
            view.subviews.flatMap { ($0 as? NSScrollView).map { [$0] } ?? scrollViews(in: $0) }
        }
        return scrollViews(in: self).max { ($0.documentView?.frame.height ?? 0) < ($1.documentView?.frame.height ?? 0) }
    }
}

/// Runs the main run loop for `seconds`, as an app's event loop runs it: its observers commit
/// SwiftUI's updates and its display link moves animations on, which a test's main actor alone
/// never does.
@MainActor func pump(_ seconds: Double) {
    _ = CFRunLoopRunInMode(.defaultMode, seconds, false)
}

extension NSWindow {
    /// The middle of each control that VoiceOver calls `name`, and of each text it reads as that,
    /// from the top. SwiftUI tells them to an assistive app alone.
    func places(of name: String) -> [NSPoint] {
        elements(named: name).map { $0.accessibilityFrame() }
            .map { convertPoint(fromScreen: NSPoint(x: $0.midX, y: $0.midY)) }
            .sorted { $0.y > $1.y }
    }

    /// Whether there are controls that VoiceOver calls `name`, and all can be used.
    func enables(_ name: String) -> Bool {
        let found = elements(named: name)
        return !found.isEmpty && found.allSatisfy { ($0 as AnyObject).isAccessibilityEnabled?() == true }
    }

    private func elements(named name: String) -> [NSAccessibilityElementProtocol] {
        let assisted = NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface")
        NSApp.accessibilitySetValue(true, forAttribute: assisted)
        defer { NSApp.accessibilitySetValue(false, forAttribute: assisted) }
        pump(0.5)
        // Its elements answer as the protocol has it, though they don't say they follow it.
        func value(_ getter: Selector, of element: NSObject) -> Any? {
            element.responds(to: getter) ? element.perform(getter)?.takeUnretainedValue() : nil
        }
        func elements(in element: NSObject) -> [NSObject] {
            let children = value(#selector(NSAccessibilityProtocol.accessibilityChildren), of: element) as? [NSObject] ?? []
            return children + children.flatMap(elements)
        }
        let words = [#selector(NSAccessibilityProtocol.accessibilityLabel), #selector(NSAccessibilityProtocol.accessibilityValue)]
        return elements(in: contentView!)
            .filter { element in words.contains { value($0, of: element) as? String == name } }
            .compactMap { $0 as? NSAccessibilityElementProtocol }
    }

    /// The menu that a right click on what VoiceOver calls `name` opens.
    func menu(of name: String) throws -> NSMenu {
        let point = try #require(places(of: name).first), content = try #require(contentView)
        let click = try #require(NSEvent.mouseEvent(
            with: .rightMouseDown, location: point, modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime,
            windowNumber: windowNumber, context: nil, eventNumber: 0, clickCount: 1, pressure: 1))
        // Of the view there, or of the nearest one over it that has one.
        var view = try content.hitTest(#require(content.superview).convert(point, from: nil))
        while let under = view, under.menu(for: click) == nil { view = under.superview }
        let menu = try #require(view?.menu(for: click))
        menu.update()
        return menu
    }

    /// Clicks at `point`, with ⌘ down, as a window behind takes a click without coming to the
    /// front, and has its views follow.
    func click(_ point: NSPoint) {
        for type in [NSEvent.EventType.leftMouseDown, .leftMouseUp] {
            sendEvent(NSEvent.mouseEvent(
                with: type, location: point, modifierFlags: .command, timestamp: ProcessInfo.processInfo.systemUptime,
                windowNumber: windowNumber, context: nil, eventNumber: 0, clickCount: 1, pressure: 1)!)
        }
        pump(0.2)
    }

    enum Key: String {
        case enter = "\r", escape = "\u{1b}"
    }

    /// Presses `key`, as what has the keyboard or a button's shortcut takes it.
    func press(_ key: Key) {
        let event = NSEvent.keyEvent(
            with: .keyDown, location: .zero, modifierFlags: [], timestamp: 0, windowNumber: windowNumber, context: nil,
            characters: key.rawValue, charactersIgnoringModifiers: key.rawValue, isARepeat: false, keyCode: key == .enter ? 36 : 53)!
        if !performKeyEquivalent(with: event) { sendEvent(event) }
        pump(0.2)
    }
}

extension AppState {
    /// Lists the models on this Mac, after the listings the app starts itself as it launches, one
    /// of which would take its place (`refresh`).
    func relist() async throws {
        try await waitFor(!findingCachedModels, "the app's own listings")
        await refresh().value
    }
}

extension NSScrollView {
    /// Scrolls to its content's end.
    func scrollToEnd() {
        scroll(by: (documentView?.frame.height ?? 0) - contentView.bounds.maxY + contentInsets.bottom)
        pump(0.3)
    }

    /// Scrolls its content up by `distance` from where it is.
    func scroll(by distance: CGFloat) {
        contentView.scroll(to: NSPoint(x: contentView.bounds.minX, y: contentView.bounds.minY + distance))
        reflectScrolledClipView(contentView)
    }
}

extension UserDefaults {
    /// Defaults of a test's own, kept in `folder` for the run, apart from the user's and every other
    /// test's and run's: a run's start empty, and the calls of a run with one folder share them, as
    /// the launches of one app share its defaults. A domain named by a path keeps its file there,
    /// which goes with the folder. A write after the folder is gone makes it again, so a test stops
    /// what writes them before it removes the folder.
    static func kept(in folder: URL) -> UserDefaults {
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return UserDefaults(suiteName: folder.appending(path: "defaults-\(run)").path(percentEncoded: false))!
    }

    /// The run's part of the name of each domain it opens, so that no run opens a domain another
    /// opened: on macOS 27 a process that opens a domain whose file holds a key goes on reading the
    /// value it found after it writes the key, though the write reaches the file, and what a run
    /// left can outlive the folder.
    private static let run = UUID().uuidString
}

extension Shell {
    /// zsh without the user's startup files, which can take seconds, or wait for input, before
    /// the shell reads what a test types.
    static let bare = Shell(path: "/bin/zsh", arguments: ["-f"], name: "zsh")

    /// The same, whose Hugging Face cache is `cache`, which the app takes from it as it launches.
    static func bare(cache: URL) -> Shell {
        Shell(path: "/usr/bin/env", arguments: ["HF_HUB_CACHE=\(cache.path)", bare.path] + bare.arguments, name: bare.name)
    }
}

extension Keychain {
    /// One test app's own, in memory, and empty, so that the app reads no API key unless the test
    /// writes one. No test reaches the login Keychain, which can ask the user or be locked, as over
    /// SSH, but the one that is switched on for it (`theLoginKeychainKeepsASecret`).
    static func forTests() -> Keychain { Keychain(store: MemoryKeychain(), service: "Splash") }

    /// The memory of one that `forTests` made.
    var memory: MemoryKeychain { store as! MemoryKeychain }
}

/// Items in memory in place of the login Keychain's, with its statuses, which every copy of a
/// `Keychain` shares. A call can be told to end as the login Keychain ends one that it refuses.
final class MemoryKeychain: KeychainStore {
    enum Call { case read, add, update, delete }
    private struct Item {
        var key = Data()
        var comment: String?
    }
    private let items = Mutex<[[String]: Item]>([:])
    private let refusals = Mutex<[Call: OSStatus]>([:])

    /// Has every `call` end with `status` from now on, or as it should again with nil. Reading is
    /// that of the secret: a comment is given to any app, as macOS does.
    func refuse(_ call: Call, with status: OSStatus?) { refusals.withLock { $0[call] = status } }

    private func refusal(of call: Call) -> OSStatus? { refusals.withLock { $0[call] } }

    /// What tells an item from the others: its service and its account.
    private func name(_ query: [CFString: Any]) -> [String] {
        [kSecAttrService, kSecAttrAccount].map { query[$0] as? String ?? "" }
    }

    func find(_ query: [CFString: Any]) -> (status: OSStatus, found: [CFString: Any]) {
        guard let item = items.withLock({ $0[name(query)] }) else { return (errSecItemNotFound, [:]) }
        var found: [CFString: Any] = [:]
        if query[kSecReturnData] as? Bool == true {
            if let status = refusal(of: .read) { return (status, [:]) }
            found[kSecValueData] = item.key
        }
        if query[kSecReturnAttributes] as? Bool == true { found[kSecAttrComment] = item.comment }
        return (errSecSuccess, found)
    }

    func add(_ item: [CFString: Any]) -> OSStatus {
        if let status = refusal(of: .add) { return status }
        return items.withLock { items in
            guard items[name(item)] == nil else { return errSecDuplicateItem }
            items[name(item)] = Item(key: item[kSecValueData] as? Data ?? Data(), comment: item[kSecAttrComment] as? String)
            return errSecSuccess
        }
    }

    func update(_ query: [CFString: Any], with changes: [CFString: Any]) -> OSStatus {
        if let status = refusal(of: .update) { return status }
        return items.withLock { items in
            guard var item = items[name(query)] else { return errSecItemNotFound }
            if let key = changes[kSecValueData] as? Data { item.key = key }
            if let comment = changes[kSecAttrComment] as? String { item.comment = comment }
            items[name(query)] = item
            return errSecSuccess
        }
    }

    func delete(_ query: [CFString: Any]) -> OSStatus {
        if let status = refusal(of: .delete) { return status }
        return items.withLock { $0.removeValue(forKey: name(query)) == nil ? errSecItemNotFound : errSecSuccess }
    }
}

extension AppState.Folders {
    /// The chats in `folder`, the logs in its Logs: a test's own, apart from the user's.
    init(in folder: URL) {
        self.init(logs: folder.appending(path: "Logs"), chats: folder)
    }
}

extension Runtime {
    /// Keeps a test's runtime's models and locks in its own folder, as a source checkout keeps
    /// them, whatever data folder the user's SPLASH_DATA_DIR names for theirs: the runtimes of the
    /// tests' launchers write their serve records in their trees.
    static func keepTestsData() {
        unsetenv("SPLASH_DATA_DIR")
    }
}

extension AppState {
    /// An app whose chats are in `folder`, its logs in its Logs and its defaults `defaults`, else
    /// there too, on `runtime`, else on an empty one in the folder; its API key in a Keychain
    /// in memory (`Keychain.forTests`), and its terminals run `Shell.bare`. Apps made with
    /// one folder's defaults are launches of one app.
    static func forTests(in folder: URL, runtime: Runtime? = nil, defaults: UserDefaults? = nil) -> AppState {
        if runtime == nil { Runtime.keepTestsData() }
        return AppState(runtime: runtime ?? Runtime(root: folder.appending(path: "Runtime")), folders: Folders(in: folder),
                 keychain: .forTests(), defaults: defaults ?? .kept(in: folder), shell: { .bare })
    }

    /// The same in a new temporary folder, with that folder, for the test to remove.
    static func forTests() -> (AppState, URL) {
        let folder = FileManager.default.temporaryDirectory.appending(path: "splash-tests-\(UUID().uuidString)")
        return (forTests(in: folder), folder)
    }
}
