import AppKit
import ApplicationServices
import Foundation

/// Remembers the last app other than Splash that was frontmost, so opening the non-activating
/// overlay or clicking its text field never makes Guide read Splash's own windows.
@MainActor
final class FrontmostAppTracker: NSObject {
    private(set) var application: NSRunningApplication?

    override init() {
        super.init()
        refresh()
        NSWorkspace.shared.notificationCenter.addObserver(
            self, selector: #selector(didActivate(_:)), name: NSWorkspace.didActivateApplicationNotification, object: nil)
    }

    deinit {
        NSWorkspace.shared.notificationCenter.removeObserver(self)
    }

    func refresh() {
        if let app = NSWorkspace.shared.frontmostApplication, !Self.isSplash(app) {
            application = app
        }
    }

    @objc private func didActivate(_ notification: Notification) {
        guard let app = notification.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication,
              !Self.isSplash(app) else { return }
        application = app
    }

    private static func isSplash(_ app: NSRunningApplication) -> Bool {
        app.processIdentifier == ProcessInfo.processInfo.processIdentifier
            || app.bundleIdentifier == Bundle.main.bundleIdentifier
    }
}

/// Reads a compact snapshot of the frontmost app's Accessibility tree. Every attribute read is
/// bounded by a messaging timeout, depth and node count, so an unresponsive app delays one request
/// rather than hanging Guide.
@MainActor
final class AccessibilityContextService: GuideContextProviding {
    static let maxNodes = 220
    static let maxDepth = 9
    private let tracker = FrontmostAppTracker()

    var targetApplication: NSRunningApplication? {
        tracker.refresh()
        return tracker.application
    }

    func context(for application: NSRunningApplication?, in screen: GuideScreen) async -> GuideContext {
        let started = ContinuousClock.now
        guard AXIsProcessTrusted() else {
            return GuideContext(application: application?.localizedName, window: nil,
                                summary: "Accessibility access is not granted; no element list is available. Use the screenshot.",
                                elementCount: 0, accessible: false, duration: milliseconds(started.duration(to: .now)))
        }
        guard let application else {
            return GuideContext(application: nil, window: nil,
                                summary: "No frontmost application was found. Use the screenshot.",
                                elementCount: 0, accessible: true, duration: milliseconds(started.duration(to: .now)))
        }
        let appElement = AXUIElementCreateApplication(application.processIdentifier)
        AXUIElementSetMessagingTimeout(appElement, 0.5)
        var window: AXUIElement? = Self.element(appElement, kAXFocusedWindowAttribute as CFString)
            ?? Self.element(appElement, kAXMainWindowAttribute as CFString)
        if window == nil, let windows: [AXUIElement] = Self.elements(appElement, kAXWindowsAttribute as CFString) {
            window = windows.first
        }
        let windowTitle = window.flatMap { Self.string($0, kAXTitleAttribute as CFString) }
        var lines: [String] = []
        var count = 0
        if let window {
            Self.walk(window, screen: screen, depth: 0, count: &count, lines: &lines)
        } else {
            Self.walk(appElement, screen: screen, depth: 0, count: &count, lines: &lines)
        }
        var summary = "Frontmost application: \(application.localizedName ?? "Unknown")"
        if let windowTitle, !windowTitle.isEmpty { summary += "\nFocused window: \(Self.clean(windowTitle, limit: 160))" }
        summary += lines.isEmpty
            ? "\nNo accessible elements were exposed."
            : "\nAccessible elements (normalized x, y, width, height):\n" + lines.joined(separator: "\n")
        return GuideContext(application: application.localizedName, window: windowTitle, summary: summary,
                            elementCount: count, accessible: true, duration: milliseconds(started.duration(to: .now)))
    }

    private static func walk(_ element: AXUIElement, screen: GuideScreen, depth: Int, count: inout Int, lines: inout [String]) {
        guard depth <= maxDepth, count < maxNodes else { return }
        count += 1
        let role = string(element, kAXRoleAttribute as CFString) ?? ""
        let title = string(element, kAXTitleAttribute as CFString)
        let description = string(element, kAXDescriptionAttribute as CFString)
        let value = string(element, kAXValueAttribute as CFString)
        let identifier = string(element, kAXIdentifierAttribute as CFString)
        let placeholder = string(element, kAXPlaceholderValueAttribute as CFString)
        let label = title ?? description ?? identifier ?? placeholder
        let shortRole = role.hasPrefix("AX") ? String(role.dropFirst(2)) : role
        let showValue: String? = {
            guard let value, !value.isEmpty, value != label else { return nil }
            return clean(value, limit: 90)
        }()
        if !shortRole.isEmpty, label?.isEmpty == false || showValue != nil || role == "AXButton" {
            var line = "[\(count)] \(shortRole)"
            if let label, !label.isEmpty { line += " \"\(clean(label, limit: 90))\"" }
            if let showValue { line += " value=\"\(showValue)\"" }
            if let identifier, !identifier.isEmpty, identifier != label {
                line += " id=\(clean(identifier, limit: 40))"
            }
            if let frame = frame(element), !frame.isEmpty, frame.intersects(screen.bounds) {
                let width = screen.bounds.width, height = screen.bounds.height
                let x = (frame.minX - screen.bounds.minX) / width
                let y = (frame.minY - screen.bounds.minY) / height
                line += String(format: " @ (%.3f, %.3f, %.3f, %.3f)", x, y, frame.width / width, frame.height / height)
            }
            lines.append(line)
        }
        guard count < maxNodes, let children: [AXUIElement] = elements(element, kAXChildrenAttribute as CFString) else { return }
        for child in children {
            walk(child, screen: screen, depth: depth + 1, count: &count, lines: &lines)
            if count >= maxNodes { break }
        }
    }

    private static func copy(_ element: AXUIElement, _ name: CFString) -> CFTypeRef? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, name, &value) == .success else { return nil }
        return value
    }

    private static func string(_ element: AXUIElement, _ name: CFString) -> String? {
        guard let value = copy(element, name) else { return nil }
        if let string = value as? String { return string }
        if let number = value as? NSNumber { return number.stringValue }
        return nil
    }

    private static func element(_ element: AXUIElement, _ name: CFString) -> AXUIElement? {
        guard let value = copy(element, name), CFGetTypeID(value) == AXUIElementGetTypeID() else { return nil }
        return (value as! AXUIElement)
    }

    private static func elements(_ element: AXUIElement, _ name: CFString) -> [AXUIElement]? {
        guard let value = copy(element, name), CFGetTypeID(value) == CFArrayGetTypeID() else { return nil }
        return (value as? [AXUIElement]) ?? []
    }

    private static func frame(_ element: AXUIElement) -> CGRect? {
        guard let positionValue = copy(element, kAXPositionAttribute as CFString),
              let sizeValue = copy(element, kAXSizeAttribute as CFString),
              CFGetTypeID(positionValue) == AXValueGetTypeID(), CFGetTypeID(sizeValue) == AXValueGetTypeID()
        else { return nil }
        var point = CGPoint.zero
        var size = CGSize.zero
        guard AXValueGetValue((positionValue as! AXValue), .cgPoint, &point),
              AXValueGetValue((sizeValue as! AXValue), .cgSize, &size) else { return nil }
        return CGRect(origin: point, size: size)
    }

    private static func clean(_ text: String, limit: Int) -> String {
        let collapsed = text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        return String(collapsed.prefix(limit))
    }
}
