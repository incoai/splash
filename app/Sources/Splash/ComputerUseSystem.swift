import AppKit
import ApplicationServices
import CoreGraphics
import Foundation
import ScreenCaptureKit

/// The two macOS privacy permissions computer use needs: seeing the screen and controlling it.
enum ComputerUsePermissionKind: String, Sendable, CaseIterable {
    case screenRecording, accessibility

    var title: String {
        switch self {
        case .screenRecording: "Screen Recording"
        case .accessibility: "Accessibility"
        }
    }

    var settingsURL: URL {
        switch self {
        case .screenRecording:
            URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture")!
        case .accessibility:
            URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")!
        }
    }
}

struct ComputerUsePermissionState: Equatable, Sendable {
    let screenRecording: Bool
    let accessibility: Bool

    var isReady: Bool { screenRecording && accessibility }
}

/// How the app reads and requests the macOS permissions computer use needs, injectable so tests
/// do not touch TCC.
struct ComputerUsePermissions: Sendable {
    let state: @MainActor @Sendable () -> ComputerUsePermissionState
    let request: @MainActor @Sendable (ComputerUsePermissionKind) -> Void
    let openSettings: @MainActor @Sendable (ComputerUsePermissionKind) -> Void

    static let system = ComputerUsePermissions(
        state: {
            ComputerUsePermissionState(screenRecording: CGPreflightScreenCaptureAccess(),
                                       accessibility: AXIsProcessTrusted())
        },
        request: { permission in
            switch permission {
            case .screenRecording:
                _ = CGRequestScreenCaptureAccess()
                // Asking ScreenCaptureKit for shareable content makes macOS add this app to
                // the Screen Recording list (toggled off) where the user can enable it.
                Task { _ = try? await SCShareableContent.current }
            case .accessibility:
                let options = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
                _ = AXIsProcessTrustedWithOptions(options)
            }
        },
        openSettings: { permission in
            NSWorkspace.shared.open(permission.settingsURL)
        }
    )
}

/// Captures the main display with ScreenCaptureKit. Splash's own windows are excluded so the
/// floating computer-use panel never appears in the model's screenshots.
struct SystemScreenCapture: ScreenCapturing {
    /// The largest screenshot edge sent to the model; 1024 keeps UI text readable while
    /// keeping each turn's image and model reading time small.
    var maxDimension: Int = 1024

    func capture() async throws -> CapturedScreen {
        guard CGPreflightScreenCaptureAccess() else {
            throw ComputerUseError(message: "Screen Recording permission is needed. Enable it in System Settings › Privacy & Security › Screen Recording, then try again.")
        }
        let content: SCShareableContent
        do {
            content = try await SCShareableContent.current
        } catch {
            throw ComputerUseError(message: "Couldn’t read the screen: \(error.localizedDescription)")
        }
        guard let display = content.displays.first(where: { $0.displayID == CGMainDisplayID() }) ?? content.displays.first else {
            throw ComputerUseError(message: "No display is available to capture.")
        }
        let ownWindows = content.windows.filter { $0.owningApplication?.processID == getpid() }
        let filter = SCContentFilter(display: display, excludingWindows: ownWindows)
        let configuration = SCStreamConfiguration()
        let pixelWidth = max(1, CGDisplayPixelsWide(display.displayID))
        let pixelHeight = max(1, CGDisplayPixelsHigh(display.displayID))
        let bounds = CGDisplayBounds(display.displayID)
        let frame = bounds.width > 0 && bounds.height > 0 ? bounds : display.frame
        let scale = min(1, CGFloat(maxDimension) / CGFloat(max(pixelWidth, pixelHeight)))
        configuration.width = max(1, Int((CGFloat(pixelWidth) * scale).rounded()))
        configuration.height = max(1, Int((CGFloat(pixelHeight) * scale).rounded()))
        configuration.showsCursor = false
        configuration.capturesAudio = false
        configuration.queueDepth = 1

        let image: CGImage
        do {
            image = try await Self.captureImage(filter: filter, configuration: configuration)
        } catch let error as ComputerUseError {
            throw error
        } catch {
            throw ComputerUseError(message: "Screen capture failed: \(error.localizedDescription)")
        }
        // Encoding a screenshot is CPU work; keep it off the main actor.
        let box = CapturedImage(image: image)
        guard let data = await Task.detached(priority: .userInitiated, operation: { Self.jpegData(box.image) }).value else {
            throw ComputerUseError(message: "Couldn’t encode the screenshot.")
        }
        return CapturedScreen(
            imageData: data,
            mimeType: "image/jpeg",
            geometry: ScreenGeometry(frame: frame,
                                     imageSize: CGSize(width: image.width, height: image.height)),
            fingerprint: Self.fingerprint(of: image)
        )
    }

    private struct CapturedImage: @unchecked Sendable {
        let image: CGImage
    }

    private static func captureImage(filter: SCContentFilter,
                                     configuration: SCStreamConfiguration) async throws -> CGImage {
        let box: CapturedImage = try await withCheckedThrowingContinuation { continuation in
            SCScreenshotManager.captureImage(contentFilter: filter, configuration: configuration) { image, error in
                if let error {
                    continuation.resume(throwing: ComputerUseError(message: "Screen capture failed: \(error.localizedDescription)"))
                } else if let image {
                    continuation.resume(returning: CapturedImage(image: image))
                } else {
                    continuation.resume(throwing: ComputerUseError(message: "Screen capture returned no image."))
                }
            }
        }
        return box.image
    }

    /// A 32×32 grayscale grid of the image: enough to tell whether the screen visibly changed
    /// between two screenshots without comparing JPEG bytes.
    private static func fingerprint(of image: CGImage) -> [UInt8]? {
        let width = 32
        let height = 32
        var pixels = [UInt8](repeating: 0, count: width * height)
        let drawn = pixels.withUnsafeMutableBytes { raw -> Bool in
            guard let context = CGContext(data: raw.baseAddress, width: width, height: height,
                                          bitsPerComponent: 8, bytesPerRow: width,
                                          space: CGColorSpaceCreateDeviceGray(),
                                          bitmapInfo: CGImageAlphaInfo.none.rawValue)
            else { return false }
            context.interpolationQuality = .low
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        return drawn ? pixels : nil
    }

    private static func jpegData(_ image: CGImage) -> Data? {
        let representation = NSBitmapImageRep(cgImage: image)
        // 0.65 keeps UI text legible while cutting each turn's image, and the model's
        // reading time, noticeably.
        return representation.representation(using: .jpeg, properties: [.compressionFactor: 0.65])
    }
}

/// Controls the desktop with Quartz events. Requires Accessibility permission.
struct SystemActionExecutor: ComputerActionExecuting {
    func perform(_ action: ComputerAction, on geometry: ScreenGeometry) async throws -> String {
        guard AXIsProcessTrusted() else {
            throw ComputerUseError(message: "Accessibility permission is needed to control the Mac. Enable it in System Settings › Privacy & Security › Accessibility, then try again.")
        }
        switch action {
        case .done:
            return action.summary
        case .click(let x, let y):
            try await click(at: geometry.globalPoint(x: x, y: y), button: .left, count: 1)
            return "Clicked at (\(x), \(y))."
        case .doubleClick(let x, let y):
            try await click(at: geometry.globalPoint(x: x, y: y), button: .left, count: 2)
            return "Double-clicked at (\(x), \(y))."
        case .rightClick(let x, let y):
            try await click(at: geometry.globalPoint(x: x, y: y), button: .right, count: 1)
            return "Right-clicked at (\(x), \(y))."
        case .drag(let fx, let fy, let tx, let ty):
            try await drag(from: geometry.globalPoint(x: fx, y: fy), to: geometry.globalPoint(x: tx, y: ty))
            return "Dragged from (\(fx), \(fy)) to (\(tx), \(ty))."
        case .scroll(let x, let y, let deltaY):
            try await scroll(at: geometry.globalPoint(x: x, y: y), deltaY: deltaY)
            return "Scrolled at (\(x), \(y)) by \(deltaY)."
        case .typeText(let text):
            try await type(text)
            return "Typed \(text.count) character\(text.count == 1 ? "" : "s")."
        case .typeInto(let x, let y, let text):
            try await click(at: geometry.globalPoint(x: x, y: y), button: .left, count: 1)
            try await type(text)
            return "Clicked at (\(x), \(y)) and typed \(text.count) character\(text.count == 1 ? "" : "s")."
        case .readUI:
            return readInterface(on: geometry)
        case .pressKey(let key):
            try press(key: key, flags: [])
            return "Pressed \(key)."
        case .hotkey(let keys):
            try press(hotkey: keys)
            return "Pressed \(keys)."
        case .wait(let seconds):
            try await Task.sleep(for: .seconds(seconds))
            return "Waited \(String(format: "%.1f", seconds))s."
        }
    }

    /// The frontmost app's interface elements with their screenshot pixel frames, as text.
    private func readInterface(on geometry: ScreenGeometry) -> String {
        guard let app = NSWorkspace.shared.frontmostApplication else {
            return "No frontmost app to read."
        }
        let axApp = AXUIElementCreateApplication(app.processIdentifier)
        // An unresponsive app must not hang the listing: each call gives up after a second.
        AXUIElementSetMessagingTimeout(axApp, 1)
        var lines: [String] = []
        var seen = Set<String>()
        func walk(_ element: AXUIElement, depth: Int) {
            guard lines.count < 80, depth < 12 else { return }
            let role = Self.attribute(element, kAXRoleAttribute as String) as? String ?? ""
            let title = Self.attribute(element, kAXTitleAttribute as String) as? String ?? ""
            let value = Self.attribute(element, kAXValueAttribute as String) as? String ?? ""
            let description = Self.attribute(element, kAXDescriptionAttribute as String) as? String ?? ""
            let label = [title, value, description].first { !$0.isEmpty } ?? ""
            if let frame = Self.frame(of: element), !label.isEmpty,
               frame.width > 0, frame.height > 0,
               let origin = geometry.pixelPoint(for: frame.origin) {
                let line = Self.interfaceLine(role: role, label: label,
                                              x: Int(origin.x.rounded()), y: Int(origin.y.rounded()),
                                              width: Int(frame.width.rounded()), height: Int(frame.height.rounded()))
                if seen.insert(line).inserted { lines.append(line) }
            }
            if let children = Self.attribute(element, kAXChildrenAttribute as String) as? [AXUIElement] {
                for child in children { walk(child, depth: depth + 1) }
            }
        }
        walk(axApp, depth: 0)
        guard !lines.isEmpty else {
            return "No interface elements were found in \(app.localizedName ?? "the frontmost app")."
        }
        return "Interface of \(app.localizedName ?? "the frontmost app"), in screenshot pixels:\n" + lines.joined(separator: "\n")
    }

    /// One line of the interface listing, for an element whose frame starts at (x, y) in
    /// screenshot pixels. Only named, visible controls are listed.
    nonisolated static func interfaceLine(role: String, label: String, x: Int, y: Int, width: Int, height: Int) -> String {
        let name = role.hasPrefix("AX") ? String(role.dropFirst(2)) : role
        return "\(name) “\(label.prefix(60))” at (\(x), \(y)) size \(width)×\(height)"
    }

    private static func attribute(_ element: AXUIElement, _ name: String) -> CFTypeRef? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success else { return nil }
        return value
    }

    private static func frame(of element: AXUIElement) -> CGRect? {
        guard let positionRaw = attribute(element, kAXPositionAttribute as String),
              let sizeRaw = attribute(element, kAXSizeAttribute as String),
              CFGetTypeID(positionRaw) == AXValueGetTypeID(),
              CFGetTypeID(sizeRaw) == AXValueGetTypeID()
        else { return nil }
        var position = CGPoint.zero
        var size = CGSize.zero
        guard AXValueGetValue(unsafeBitCast(positionRaw, to: AXValue.self), .cgPoint, &position),
              AXValueGetValue(unsafeBitCast(sizeRaw, to: AXValue.self), .cgSize, &size)
        else { return nil }
        return CGRect(origin: position, size: size)
    }

    private func makeSource() -> CGEventSource? {
        CGEventSource(stateID: .hidSystemState)
    }

    private func move(to point: CGPoint) {
        _ = CGWarpMouseCursorPosition(point)
        guard let event = CGEvent(mouseEventSource: makeSource(), mouseType: .mouseMoved,
                                  mouseCursorPosition: point, mouseButton: .left) else { return }
        event.post(tap: .cghidEventTap)
    }

    private func click(at point: CGPoint, button: CGMouseButton, count: Int) async throws {
        let source = makeSource()
        let downType: CGEventType = button == .left ? .leftMouseDown : .rightMouseDown
        let upType: CGEventType = button == .left ? .leftMouseUp : .rightMouseUp
        move(to: point)
        for index in 1...max(1, count) {
            if let down = CGEvent(mouseEventSource: source, mouseType: downType,
                                  mouseCursorPosition: point, mouseButton: button) {
                down.setIntegerValueField(.mouseEventClickState, value: Int64(index))
                down.post(tap: .cghidEventTap)
            }
            try? await Task.sleep(for: .milliseconds(25))
            if let up = CGEvent(mouseEventSource: source, mouseType: upType,
                                mouseCursorPosition: point, mouseButton: button) {
                up.setIntegerValueField(.mouseEventClickState, value: Int64(index))
                up.post(tap: .cghidEventTap)
            }
            if index < count { try? await Task.sleep(for: .milliseconds(55)) }
        }
    }

    private func drag(from start: CGPoint, to end: CGPoint) async throws {
        let source = makeSource()
        move(to: start)
        if let down = CGEvent(mouseEventSource: source, mouseType: .leftMouseDown,
                              mouseCursorPosition: start, mouseButton: .left) {
            down.post(tap: .cghidEventTap)
        }
        let steps = 12
        for step in 1...steps {
            let fraction = CGFloat(step) / CGFloat(steps)
            let point = CGPoint(x: start.x + (end.x - start.x) * fraction,
                                y: start.y + (end.y - start.y) * fraction)
            if let dragged = CGEvent(mouseEventSource: source, mouseType: .leftMouseDragged,
                                     mouseCursorPosition: point, mouseButton: .left) {
                dragged.post(tap: .cghidEventTap)
            }
            try? await Task.sleep(for: .milliseconds(12))
        }
        if let up = CGEvent(mouseEventSource: source, mouseType: .leftMouseUp,
                            mouseCursorPosition: end, mouseButton: .left) {
            up.post(tap: .cghidEventTap)
        }
    }

    private func scroll(at point: CGPoint, deltaY: Int) async throws {
        move(to: point)
        let clamped = max(-100, min(100, deltaY))
        guard let event = CGEvent(scrollWheelEvent2Source: makeSource(), units: .line,
                                  wheelCount: 1, wheel1: Int32(-clamped), wheel2: 0, wheel3: 0) else {
            throw ComputerUseError(message: "Couldn’t create a scroll event.")
        }
        event.post(tap: .cghidEventTap)
    }

    private func type(_ text: String) async throws {
        let utf16 = Array(text.utf16)
        guard !utf16.isEmpty else { return }
        let source = makeSource()
        var start = 0
        while start < utf16.count {
            let end = min(start + 20, utf16.count)
            let chunk = Array(utf16[start..<end])
            for isDown in [true, false] {
                guard let event = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: isDown) else { continue }
                chunk.withUnsafeBufferPointer { buffer in
                    if let base = buffer.baseAddress {
                        event.keyboardSetUnicodeString(stringLength: chunk.count, unicodeString: base)
                    }
                }
                event.post(tap: .cghidEventTap)
            }
            try? await Task.sleep(for: .milliseconds(8))
            start = end
        }
    }

    private func press(key: String, flags: CGEventFlags) throws {
        try press(code: ComputerKeys.code(for: key), flags: flags)
    }

    private func press(code: CGKeyCode, flags: CGEventFlags) {
        let source = makeSource()
        let down = CGEvent(keyboardEventSource: source, virtualKey: code, keyDown: true)
        down?.flags = flags
        down?.post(tap: .cghidEventTap)
        let up = CGEvent(keyboardEventSource: source, virtualKey: code, keyDown: false)
        up?.flags = flags
        up?.post(tap: .cghidEventTap)
    }

    private func press(hotkey: String) throws {
        let shortcut = try ComputerKeys.shortcut(hotkey)
        press(code: shortcut.key, flags: shortcut.flags)
    }
}

/// Key names and hotkey strings used by the system computer-use executor, kept separate so
/// their parsing can be tested without posting events.
enum ComputerKeys {
    static let codes: [String: CGKeyCode] = [
        "a": 0x00, "s": 0x01, "d": 0x02, "f": 0x03, "h": 0x04, "g": 0x05, "z": 0x06, "x": 0x07,
        "c": 0x08, "v": 0x09, "b": 0x0B, "q": 0x0C, "w": 0x0D, "e": 0x0E, "r": 0x0F, "y": 0x10,
        "t": 0x11, "1": 0x12, "2": 0x13, "3": 0x14, "4": 0x15, "6": 0x16, "5": 0x17, "=": 0x18,
        "9": 0x19, "7": 0x1A, "-": 0x1B, "8": 0x1C, "0": 0x1D, "]": 0x1E, "o": 0x1F, "u": 0x20,
        "[": 0x21, "i": 0x22, "p": 0x23, "return": 0x24, "enter": 0x24, "l": 0x25, "j": 0x26,
        "'": 0x27, "k": 0x28, ";": 0x29, "\\": 0x2A, ",": 0x2B, "/": 0x2C, "n": 0x2D, "m": 0x2E,
        ".": 0x2F, "tab": 0x30, "space": 0x31, "delete": 0x33, "backspace": 0x33, "escape": 0x35,
        "esc": 0x35, "f1": 0x7A, "f2": 0x78, "f3": 0x63, "f4": 0x76, "f5": 0x60, "f6": 0x61,
        "f7": 0x62, "f8": 0x64, "f9": 0x65, "f10": 0x6D, "f11": 0x67, "f12": 0x6F,
        "home": 0x73, "pageup": 0x74, "forwarddelete": 0x75, "end": 0x77, "pagedown": 0x79,
        "left": 0x7B, "right": 0x7C, "down": 0x7D, "up": 0x7E,
    ]

    static func code(for name: String) throws -> CGKeyCode {
        let lower = name.lowercased()
        if let code = codes[lower] { return code }
        if lower.count == 1, let scalar = lower.unicodeScalars.first, let code = codes[String(scalar)] {
            return code
        }
        throw ComputerUseError(message: "Unknown key “\(name)”. Use a letter, digit, or a key such as return, escape, tab, space, delete, up, down, left, right, home, end, pageup, or pagedown.")
    }

    /// The key code and modifier flags of a shortcut such as `cmd+shift+t`.
    static func shortcut(_ hotkey: String) throws -> (key: CGKeyCode, flags: CGEventFlags) {
        // Tokens split on +, spaces and commas, with any JSON array punctuation
        // (["cmd", "l"]) trimmed: a model may send the shortcut as an array's text.
        let tokens = hotkey.lowercased().split(whereSeparator: { $0 == "+" || $0 == " " || $0 == "," })
            .map { $0.trimmingCharacters(in: CharacterSet(charactersIn: "[]\"")) }
            .filter { !$0.isEmpty }
        guard !tokens.isEmpty else {
            throw ComputerUseError(message: "The hotkey tool needs a shortcut such as cmd+l.")
        }
        var flags: CGEventFlags = []
        var keyName: String?
        for token in tokens {
            switch token {
            case "cmd", "command", "meta", "super", "⌘":
                flags.insert(.maskCommand)
            case "shift", "⇧":
                flags.insert(.maskShift)
            case "opt", "option", "alt", "⌥":
                flags.insert(.maskAlternate)
            case "ctrl", "control", "⌃":
                flags.insert(.maskControl)
            case "fn":
                flags.insert(.maskSecondaryFn)
            default:
                guard keyName == nil else {
                    throw ComputerUseError(message: "The hotkey “\(hotkey)” names more than one key.")
                }
                keyName = token
            }
        }
        guard let keyName else {
            throw ComputerUseError(message: "The hotkey “\(hotkey)” needs a key, such as cmd+l.")
        }
        return (try code(for: keyName), flags)
    }
}
