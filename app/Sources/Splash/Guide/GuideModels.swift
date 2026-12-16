import CoreGraphics
import Foundation

/// A display Guide captured, with both coordinate spaces the app uses: `frame` in AppKit's
/// bottom-left screen coordinates for placing windows, and `bounds` in CoreGraphics' top-left
/// display coordinates, which Accessibility positions use.
struct GuideScreen: Equatable, Sendable {
    let displayID: CGDirectDisplayID
    let frame: CGRect
    let bounds: CGRect
    let pixelSize: CGSize

    /// A display for tests, 1440 by 900 points at (0, 0) in both coordinate spaces.
    static let test = GuideScreen(displayID: 1, frame: CGRect(x: 0, y: 0, width: 1440, height: 900),
                                  bounds: CGRect(x: 0, y: 0, width: 1440, height: 900),
                                  pixelSize: CGSize(width: 1440, height: 900))
}

/// One capture of the display under the pointer, with the JPEG sent to the model and how long
/// reading it took.
struct GuideCapture: Equatable, Sendable {
    let screen: GuideScreen
    let image: Data
    let pixelSize: CGSize
    /// How long the capture and its JPEG encoding took, in milliseconds.
    let duration: Double
}

/// A compact, ephemeral description of the frontmost app's accessibility tree, if access is
/// granted. Positions in `summary` are normalized to the captured display's `screen.bounds`.
struct GuideContext: Equatable, Sendable {
    let application: String?
    let window: String?
    let summary: String
    let elementCount: Int
    /// Whether Accessibility access was granted for this snapshot.
    let accessible: Bool
    /// How long reading the context took, in milliseconds.
    let duration: Double

    static let unavailable = GuideContext(application: nil, window: nil,
                                          summary: "No accessibility context is available. Use the screenshot.",
                                          elementCount: 0, accessible: false, duration: 0)
}

/// Where Guide suggests looking or pointing, in coordinates normalized to the captured screen:
/// `x` runs from 0 at the left edge to 1 at the right, and `y` from 0 at the top to 1 at the bottom.
enum GuideAnnotation: Equatable, Sendable {
    case point(x: Double, y: Double, label: String?)
    case box(x: Double, y: Double, width: Double, height: Double, label: String?)
    case arrow(x: Double, y: Double, toX: Double, toY: Double, label: String?)
    case note(x: Double, y: Double, text: String)
}

extension GuideAnnotation {
    /// Where to draw `point` in a view of `size`, in SwiftUI's top-left coordinates.
    static func point(_ x: Double, _ y: Double, in size: CGSize) -> CGPoint {
        CGPoint(x: CGFloat(min(max(x, 0), 1)) * size.width, y: CGFloat(min(max(y, 0), 1)) * size.height)
    }

    /// A rectangle normalized from its origin and size, clamped to the view.
    static func rect(x: Double, y: Double, width: Double, height: Double, in size: CGSize) -> CGRect {
        let x0 = min(max(x, 0), 1), y0 = min(max(y, 0), 1)
        let x1 = min(max(x + max(width, 0), 0), 1), y1 = min(max(y + max(height, 0), 0), 1)
        return CGRect(x: CGFloat(x0) * size.width, y: CGFloat(y0) * size.height,
                      width: CGFloat(max(0, x1 - x0)) * size.width, height: CGFloat(max(0, y1 - y0)) * size.height)
    }
}

/// What Guide says and draws for a request.
struct GuideReply: Equatable, Sendable {
    var answer: String
    var annotations: [GuideAnnotation]

    /// Parses a tool-call argument object (or a JSON answer) into a reply, dropping annotations that
    /// are malformed or outside the screen. Accepts `annotations` or `actions` for the list, and
    /// `kind` or `type` for each item's kind.
    static func decode(from object: Any) -> GuideReply? {
        guard let body = object as? [String: Any] else { return nil }
        let answer = (body["answer"] as? String ?? body["say"] as? String ?? body["text"] as? String ?? body["message"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let items = body["annotations"] as? [Any] ?? body["actions"] as? [Any] ?? body["drawings"] as? [Any] ?? []
        let annotations = items.compactMap(decodeAnnotation)
        guard !answer.isEmpty || !annotations.isEmpty else { return nil }
        return GuideReply(answer: answer, annotations: annotations)
    }

    /// Parses JSON text, with or without a Markdown code fence or text around its object.
    static func decode(json text: String) -> GuideReply? {
        guard let object = jsonObject(in: text) else { return nil }
        return decode(from: object)
    }

    static func jsonObject(in text: String) -> Any? {
        var trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("```") {
            // Drop the opening fence and its language, and the closing fence.
            if let lineEnd = trimmed.firstIndex(of: "\n") { trimmed = String(trimmed[trimmed.index(after: lineEnd)...]) }
            if let fence = trimmed.range(of: "```", options: .backwards) { trimmed = String(trimmed[..<fence.lowerBound]) }
            trimmed = trimmed.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if let data = trimmed.data(using: .utf8), let object = try? JSONSerialization.jsonObject(with: data) {
            return object
        }
        guard let first = trimmed.firstIndex(of: "{"), let last = trimmed.lastIndex(of: "}"), first < last else { return nil }
        let slice = trimmed[first...last]
        guard let data = String(slice).data(using: .utf8) else { return nil }
        return try? JSONSerialization.jsonObject(with: data)
    }

    private static func decodeAnnotation(_ value: Any) -> GuideAnnotation? {
        guard let body = value as? [String: Any] else { return nil }
        let kind = (body["kind"] as? String ?? body["type"] as? String ?? "").lowercased()
        func number(_ keys: String...) -> Double? {
            for key in keys {
                if let value = body[key] as? NSNumber, !(value is Bool) { return value.doubleValue }
                if let value = body[key] as? String, let parsed = Double(value) { return parsed }
            }
            return nil
        }
        func text(_ keys: String...) -> String? {
            for key in keys {
                if let value = body[key] as? String {
                    let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !trimmed.isEmpty { return trimmed }
                }
            }
            return nil
        }
        func clamped(_ value: Double) -> Double { min(max(value, 0), 1) }
        switch kind {
        case "point", "pointer", "pin":
            guard let x = number("x"), let y = number("y"), x.isFinite, y.isFinite else { return nil }
            return .point(x: clamped(x), y: clamped(y), label: text("label", "text"))
        case "box", "rectangle", "rect":
            guard let x = number("x"), let y = number("y"), let width = number("width", "w"),
                  let height = number("height", "h"), [x, y, width, height].allSatisfy(\.isFinite),
                  width > 0, height > 0 else { return nil }
            return .box(x: clamped(x), y: clamped(y), width: clamped(width), height: clamped(height),
                        label: text("label", "text"))
        case "arrow":
            guard let x = number("x"), let y = number("y"), let toX = number("toX", "to_x", "x2"),
                  let toY = number("toY", "to_y", "y2"), [x, y, toX, toY].allSatisfy(\.isFinite) else { return nil }
            return .arrow(x: clamped(x), y: clamped(y), toX: clamped(toX), toY: clamped(toY),
                          label: text("label", "text"))
        case "note", "label", "text":
            guard let x = number("x"), let y = number("y"), let text = text("text", "label", "message"),
                  x.isFinite, y.isFinite else { return nil }
            return .note(x: clamped(x), y: clamped(y), text: String(text.prefix(160)))
        default:
            return nil
        }
    }
}

/// The timings of one guidance request, in milliseconds, shown under the answer as the feasibility
/// measurement Phase 0 asks for.
struct GuideLatency: Equatable, Sendable {
    let capture: Double
    let context: Double
    let model: Double
    let total: Double

    var summary: String {
        "Screen \(Self.format(capture)) · Context \(Self.format(context)) · Model \(Self.format(model)) · Total \(Self.format(total))"
    }

    private static func format(_ milliseconds: Double) -> String {
        milliseconds >= 1000 ? String(format: "%.1f s", milliseconds / 1000)
            : "\(max(0, Int(milliseconds.rounded()))) ms"
    }
}

/// What the Guide overlay is doing.
enum GuidePhase: Equatable, Sendable {
    case idle, preparing, listening, thinking, answered, failed
}

/// What the Guide overlay is doing, in its words.
extension GuidePhase {
    var phrase: String {
        switch self {
        case .idle: "Ready"
        case .preparing: "Preparing…"
        case .listening: "Listening…"
        case .thinking: "Looking at your screen…"
        case .answered: "Done"
        case .failed: "Couldn’t help"
        }
    }
}

/// One kind of macOS permission Guide uses.
enum GuidePermissionKind: String, CaseIterable, Identifiable, Sendable {
    case screen, microphone, speech, accessibility

    var id: String { rawValue }

    var title: String {
        switch self {
        case .screen: "Screen Recording"
        case .microphone: "Microphone"
        case .speech: "Speech Recognition"
        case .accessibility: "Accessibility"
        }
    }

    var shortTitle: String {
        switch self {
        case .screen: "Screen"
        case .microphone: "Microphone"
        case .speech: "Speech"
        case .accessibility: "Accessibility"
        }
    }

    /// What the permission is for, in one line.
    var purpose: String {
        switch self {
        case .screen: "see the display so Guide can point to controls"
        case .microphone: "hear a spoken request"
        case .speech: "transcribe speech on this Mac"
        case .accessibility: "read the controls in the frontmost app"
        }
    }
}

/// The permissions Guide checks. Screen access is required for any request; Microphone and Speech
/// only for voice; Accessibility is optional and improves the context sent with the screenshot.
struct GuidePermissionState: Equatable, Sendable {
    var screen = false
    var microphone = false
    var speech = false
    var accessibility = false

    subscript(kind: GuidePermissionKind) -> Bool {
        get {
            switch kind {
            case .screen: screen
            case .microphone: microphone
            case .speech: speech
            case .accessibility: accessibility
            }
        }
        set {
            switch kind {
            case .screen: screen = newValue
            case .microphone: microphone = newValue
            case .speech: speech = newValue
            case .accessibility: accessibility = newValue
            }
        }
    }

    /// Permissions Guide still needs for its basic screen guidance.
    var missingForScreen: [GuidePermissionKind] { screen ? [] : [.screen] }

    /// Permissions missing for voice requests.
    var missingForVoice: [GuidePermissionKind] {
        var missing: [GuidePermissionKind] = []
        if !microphone { missing.append(.microphone) }
        if !speech { missing.append(.speech) }
        return missing
    }

    /// Permissions shown as buttons in the overlay: everything missing, Accessibility last.
    var missing: [GuidePermissionKind] {
        GuidePermissionKind.allCases.filter { !self[$0] }
    }
}

func milliseconds(_ duration: Duration) -> Double {
    let components = duration.components
    return Double(components.seconds) * 1000 + Double(components.attoseconds) / 1e15
}
