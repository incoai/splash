import AppKit
import Darwin
import Foundation
import Synchronization
import Testing

@testable import Splash

/// Polls `condition`, and fails the test after `seconds`.
@MainActor
func waitFor(_ condition: @autoclosure () async -> Bool, _ what: @autoclosure () -> String = "the condition",
             seconds: Double = 10, sourceLocation: SourceLocation = #_sourceLocation) async throws {
    let deadline = ContinuousClock.now + .seconds(seconds)
    while !(await condition()) {
        // Lets queued main-actor callbacks run before the final deadline check.
        try await Task.sleep(for: .milliseconds(20))
        if ContinuousClock.now >= deadline {
            try #require(await condition(), "timed out waiting for \(what())", sourceLocation: sourceLocation)
            return
        }
    }
}

/// Every value `read` takes from now on, one per turn of the main actor that changes it.
@MainActor
final class Seen<Value: Equatable> {
    private var seen: [Value] = []
    private let read: () -> Value

    init(_ read: @escaping () -> Value) {
        self.read = read
        look()
    }

    /// Without repeats, the current value last.
    var values: [Value] {
        note(read())
        return seen
    }

    func each<Part: Equatable>(_ part: (Value) -> Part) -> [Part] {
        values.map(part).reduce(into: []) { parts, next in
            if parts.last != next { parts.append(next) }
        }
    }

    private func look() {
        // Called before the change is made: the next turn reads what it left.
        note(withObservationTracking(read) { [weak self] in
            Task { @MainActor in self?.look() }
        })
    }

    private func note(_ value: Value) {
        if seen.last != value { seen.append(value) }
    }
}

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
    /// Skips field editors.
    var firstTextView: NSTextView? {
        func textViews(in view: NSView) -> [NSTextView] {
            view.subviews.flatMap { ($0 as? NSTextView).map { [$0] } ?? textViews(in: $0) }
        }
        return textViews(in: self).first { !$0.isFieldEditor }
    }

    /// The scroll view with the tallest content (`AppKitScroll`).
    var pageScroll: NSScrollView? {
        func scrollViews(in view: NSView) -> [NSScrollView] {
            view.subviews.flatMap { ($0 as? NSScrollView).map { [$0] } ?? scrollViews(in: $0) }
        }
        return scrollViews(in: self).max { ($0.documentView?.frame.height ?? 0) < ($1.documentView?.frame.height ?? 0) }
    }
}

/// Runs the main run loop, which SwiftUI's updates and animations need and a test's main actor does not run.
@MainActor func pump(_ seconds: Double) {
    _ = CFRunLoopRunInMode(.defaultMode, seconds, false)
}

extension NSScrollView {
    func scroll(by distance: CGFloat) {
        contentView.scroll(to: NSPoint(x: contentView.bounds.minX, y: contentView.bounds.minY + distance))
        reflectScrolledClipView(contentView)
    }
}

extension UserDefaults {
    /// Defaults of a test's own, stored in `folder`; stop what writes them before removing the folder.
    static func kept(in folder: URL) -> UserDefaults {
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return UserDefaults(suiteName: folder.appending(path: "defaults-\(run)").path(percentEncoded: false))!
    }

    /// Unique per run: on macOS 27 a process keeps reading the old value of a domain whose file already holds the key.
    private static let run = UUID().uuidString
}

extension Shell {
    /// zsh without the user's startup files, which can take seconds or wait for input.
    static let bare = Shell(path: "/bin/zsh", arguments: ["-f"], name: "zsh")
}

/// Keeps a test's key in memory: the login Keychain is the user's, and locked over SSH.
final class MemoryKeychain: KeyStore {
    private let key = Mutex<String?>(nil)

    func read() -> String? { key.withLock { $0 } }

    func write(_ key: String?) { self.key.withLock { $0 = key?.isEmpty == true ? nil : key } }
}

extension NSPasteboard {
    /// Whether this session has a clipboard: over SSH, a Mac where nobody is logged in has none.
    static let works: Bool = {
        let own = NSPasteboard.withUniqueName()
        defer { own.releaseGlobally() }
        return own.setString("probe", forType: .string)
    }()
}

extension AppState.Folders {
    init(in folder: URL) {
        self.init(logs: folder.appending(path: "Logs"), chats: folder)
    }
}

extension Runtime {
    /// Keeps models and locks in the test's folder, whatever the user's SPLASH_DATA_DIR says.
    static func keepTestsData() {
        unsetenv("SPLASH_DATA_DIR")
    }
}

extension AppState {
    /// An app with its chats, logs, defaults and key apart from the user's; calls with one folder share defaults.
    static func forTests(in folder: URL, runtime: Runtime? = nil, defaults: UserDefaults? = nil) -> AppState {
        if runtime == nil { Runtime.keepTestsData() }
        let state = AppState(runtime: runtime ?? Runtime(root: folder.appending(path: "Runtime")), folders: Folders(in: folder),
                             keychain: MemoryKeychain(), defaults: defaults ?? .kept(in: folder), shell: { .bare })
        state.refresh()
        return state
    }

    /// In a new temporary folder, which the test removes.
    static func forTests() -> (AppState, URL) {
        let folder = FileManager.default.temporaryDirectory.appending(path: "splash-tests-\(UUID().uuidString)")
        return (forTests(in: folder), folder)
    }
}
