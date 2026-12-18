import CoreGraphics
import Foundation

/// A message in a computer-use session, in the parts the Chat Completions API needs: text, a
/// screenshot data URL, tool calls to send back, and a tool result's call ID.
struct ComputerMessage: Equatable, Sendable {
    enum Content: Equatable, Sendable {
        case text(String)
        case textAndImage(text: String, imageURL: String)
    }

    let role: String
    var content: Content
    var toolCalls: [ComputerToolCall] = []
    var toolCallID: String?
    var reasoning: String = ""

    static func system(_ text: String) -> ComputerMessage {
        ComputerMessage(role: "system", content: .text(text))
    }

    static func user(_ text: String) -> ComputerMessage {
        ComputerMessage(role: "user", content: .text(text))
    }

    static func user(_ text: String, imageURL: String) -> ComputerMessage {
        ComputerMessage(role: "user", content: .textAndImage(text: text, imageURL: imageURL))
    }

    static func assistant(_ text: String, calls: [ComputerToolCall] = [], reasoning: String = "") -> ComputerMessage {
        ComputerMessage(role: "assistant", content: .text(text), toolCalls: calls, reasoning: reasoning)
    }

    static func tool(_ text: String, imageURL: String?, callID: String) -> ComputerMessage {
        if let imageURL {
            return ComputerMessage(role: "tool", content: .textAndImage(text: text, imageURL: imageURL), toolCallID: callID)
        }
        return ComputerMessage(role: "tool", content: .text(text), toolCallID: callID)
    }

    /// The messages with only the newest `keepingImages` screenshots kept, older ones replaced by a
    /// text note so a long computer-use session does not flood the model's context with images.
    static func compacted(_ messages: [ComputerMessage], keepingImages: Int) -> [ComputerMessage] {
        var result = messages
        var remaining = max(0, keepingImages)
        for index in result.indices.reversed() {
            guard case .textAndImage(let text, _) = result[index].content else { continue }
            if remaining > 0 {
                remaining -= 1
            } else {
                result[index].content = .text("[An earlier screenshot was omitted.]\n\(text)")
            }
        }
        return result
    }
}

/// A JSON value from a model's tool arguments, or from a response's content parts.
enum ComputerJSONValue: Equatable, Sendable, Codable {
    case string(String)
    case number(Double)
    case bool(Bool)
    case object([String: ComputerJSONValue])
    case array([ComputerJSONValue])
    case null

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Double.self) {
            self = .number(value)
        } else if let value = try? container.decode(String.self) {
            self = .string(value)
        } else if let value = try? container.decode([String: ComputerJSONValue].self) {
            self = .object(value)
        } else if let value = try? container.decode([ComputerJSONValue].self) {
            self = .array(value)
        } else {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "Unsupported JSON value.")
        }
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let value): try container.encode(value)
        case .number(let value): try container.encode(value)
        case .bool(let value): try container.encode(value)
        case .object(let value): try container.encode(value)
        case .array(let value): try container.encode(value)
        case .null: try container.encodeNil()
        }
    }

    var string: String? {
        if case .string(let value) = self { return value }
        return nil
    }

    var int: Int? {
        guard case .number(let value) = self, value.isFinite, value == value.rounded() else { return nil }
        return Int(exactly: value)
    }

    var double: Double? {
        if case .number(let value) = self { return value }
        return nil
    }

    /// The plain text of a content value: a string, or text parts of an array.
    var plainText: String? {
        switch self {
        case .string(let value):
            return value
        case .array(let parts):
            let text = parts.compactMap { part -> String? in
                guard case .object(let object) = part, case .string(let value)? = object["text"] else { return nil }
                return value
            }
            return text.isEmpty ? nil : text.joined()
        default:
            return nil
        }
    }
}

/// A tool call from the model: its ID, name and arguments encoded as a JSON object string.
struct ComputerToolCall: Equatable, Sendable {
    let id: String
    let name: String
    let arguments: String

    var argumentsObject: [String: ComputerJSONValue]? {
        guard let data = arguments.data(using: .utf8),
              let value = try? JSONDecoder().decode(ComputerJSONValue.self, from: data),
              case .object(let object) = value
        else { return nil }
        return object
    }
}

/// What a model returns for one computer-use turn: optional text, its reasoning, and any calls.
struct ComputerModelReply: Equatable, Sendable {
    let text: String
    let reasoning: String
    let toolCalls: [ComputerToolCall]
    let finishReason: String?
}

/// One action the computer-use agent can perform, parsed from a model's tool call.
enum ComputerAction: Equatable, Sendable {
    case click(x: Int, y: Int)
    case doubleClick(x: Int, y: Int)
    case rightClick(x: Int, y: Int)
    case drag(fromX: Int, fromY: Int, toX: Int, toY: Int)
    case scroll(x: Int, y: Int, deltaY: Int)
    case typeText(String)
    case typeInto(x: Int, y: Int, text: String)
    case pressKey(String)
    case hotkey(String)
    case wait(seconds: Double)
    /// Lists the frontmost app's accessibility elements with their screenshot pixels.
    case readUI
    case done(summary: String)

    init(name: String, arguments: String) throws {
        let data = Data(arguments.utf8)
        guard let value = try? JSONDecoder().decode(ComputerJSONValue.self, from: data),
              case .object(let object) = value
        else {
            throw ComputerUseError(message: "The model sent invalid arguments for \(name).")
        }

        func integer(_ key: String) throws -> Int {
            guard let value = object[key]?.int else {
                throw ComputerUseError(message: "The \(name) tool needs an integer “\(key)”.")
            }
            return value
        }

        func text(_ key: String, allowingEmpty: Bool = false) throws -> String {
            guard let value = object[key]?.string, allowingEmpty || !value.isEmpty else {
                throw ComputerUseError(message: "The \(name) tool needs a non-empty “\(key)” string.")
            }
            return value
        }

        switch name.lowercased() {
        case "click":
            self = .click(x: try integer("x"), y: try integer("y"))
        case "double_click", "doubleclick":
            self = .doubleClick(x: try integer("x"), y: try integer("y"))
        case "right_click", "rightclick":
            self = .rightClick(x: try integer("x"), y: try integer("y"))
        case "drag":
            self = .drag(fromX: try integer("from_x"), fromY: try integer("from_y"),
                         toX: try integer("to_x"), toY: try integer("to_y"))
        case "scroll":
            let x = try integer("x")
            let y = try integer("y")
            let delta = object["delta_y"]?.int ?? object["delta"]?.int
            guard let delta else {
                throw ComputerUseError(message: "The scroll tool needs an integer “delta_y”.")
            }
            self = .scroll(x: x, y: y, deltaY: delta)
        case "type_text", "typetext", "type":
            self = .typeText(try text("text"))
        case "type_into", "typeinto":
            self = .typeInto(x: try integer("x"), y: try integer("y"), text: try text("text"))
        case "press_key", "presskey", "key":
            self = .pressKey(try text("key"))
        case "hotkey":
            // Models sometimes send the shortcut as an array of its parts.
            if case .array(let parts)? = object["keys"] {
                let names = parts.compactMap(\.string)
                guard !names.isEmpty, names.count == parts.count else {
                    throw ComputerUseError(message: "The hotkey tool needs a shortcut such as “cmd+space”.")
                }
                self = .hotkey(names.joined(separator: "+"))
            } else {
                self = .hotkey(try text("keys", allowingEmpty: true))
            }
        case "wait":
            guard let seconds = object["seconds"]?.double else {
                throw ComputerUseError(message: "The wait tool needs a number of “seconds”.")
            }
            self = .wait(seconds: max(0, min(seconds, 30)))
        case "read_ui", "readui", "ui":
            self = .readUI
        case "done":
            let summary = object["summary"]?.string?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            self = .done(summary: summary.isEmpty ? "Done." : summary)
        default:
            throw ComputerUseError(message: "The model asked for an unknown tool “\(name)”.")
        }
    }

    /// A short line for the overlay log and the tool result.
    var summary: String {
        switch self {
        case .click(let x, let y): "click (\(x), \(y))"
        case .doubleClick(let x, let y): "double-click (\(x), \(y))"
        case .rightClick(let x, let y): "right-click (\(x), \(y))"
        case .drag(let fx, let fy, let tx, let ty): "drag (\(fx), \(fy)) → (\(tx), \(ty))"
        case .scroll(let x, let y, let delta): "scroll at (\(x), \(y)) by \(delta)"
        case .typeText(let text): "type “\(text.prefix(80))”"
        case .typeInto(let x, let y, let text): "type “\(text.prefix(80))” into (\(x), \(y))"
        case .readUI: "read the interface"
        case .pressKey(let key): "press \(key)"
        case .hotkey(let keys): "hotkey \(keys)"
        case .wait(let seconds): "wait \(String(format: "%.1f", seconds))s"
        case .done(let summary): "done: \(summary)"
        }
    }

    /// Why the action must not run, or nil. Shortcuts that would quit the app being
    /// controlled or shut the Mac down end the session out from under the user, and text too
    /// long to type at once is better split up.
    var refusal: String? {
        switch self {
        case .hotkey(let keys):
            guard let shortcut = try? ComputerKeys.shortcut(keys) else { return nil }
            let command = shortcut.flags.contains(.maskCommand)
            let option = shortcut.flags.contains(.maskAlternate)
            let control = shortcut.flags.contains(.maskControl)
            if command, !option, !control, shortcut.key == ComputerKeys.codes["q"] {
                return "⌘Q would quit the app being controlled."
            }
            if command, option, shortcut.key == ComputerKeys.codes["escape"] {
                return "⌘⌥Esc opens Force Quit."
            }
            if command, control, shortcut.key == ComputerKeys.codes["q"] {
                return "⌃⌘Q would lock the Mac."
            }
            return nil
        case .typeText(let text) where text.count > 4000:
            return "\(text.count) characters is too long to type at once; split it into shorter pieces."
        default:
            return nil
        }
    }

    /// Whether the action addresses a screenshot pixel within the captured display.
    func validate(on geometry: ScreenGeometry) throws {
        func inside(_ x: Int, _ y: Int) throws {
            guard geometry.contains(x: x, y: y) else {
                throw ComputerUseError(message: "Coordinates (\(x), \(y)) are outside the screenshot (\(geometry.pixelWidth)×\(geometry.pixelHeight) pixels).")
            }
        }
        switch self {
        case .click(let x, let y), .doubleClick(let x, let y), .rightClick(let x, let y),
             .scroll(let x, let y, _), .typeInto(let x, let y, _):
            try inside(x, y)
        case .drag(let fx, let fy, let tx, let ty):
            try inside(fx, fy)
            try inside(tx, ty)
        case .typeText, .pressKey, .hotkey, .wait, .readUI, .done:
            break
        }
    }
}

/// The display the screenshot came from and the screenshot's pixel dimensions, for translating
/// model coordinates to global Quartz display points.
struct ScreenGeometry: Equatable, Sendable {
    /// The display's global frame in points, with the top-left origin Quartz uses for events.
    let frame: CGRect
    /// The screenshot's pixel dimensions.
    let imageSize: CGSize

    var pixelWidth: Int { max(1, Int(imageSize.width.rounded())) }
    var pixelHeight: Int { max(1, Int(imageSize.height.rounded())) }

    func contains(x: Int, y: Int) -> Bool {
        (0..<pixelWidth).contains(x) && (0..<pixelHeight).contains(y)
    }

    /// The global Quartz point for a screenshot pixel coordinate.
    func globalPoint(x: Int, y: Int) -> CGPoint {
        let scaleX = frame.width / CGFloat(pixelWidth)
        let scaleY = frame.height / CGFloat(pixelHeight)
        return CGPoint(x: frame.minX + CGFloat(x) * scaleX,
                       y: frame.minY + CGFloat(y) * scaleY)
    }

    /// The screenshot pixel coordinate for a global Quartz point.
    func pixelPoint(for point: CGPoint) -> CGPoint? {
        let scaleX = frame.width / CGFloat(pixelWidth)
        let scaleY = frame.height / CGFloat(pixelHeight)
        guard scaleX > 0, scaleY > 0 else { return nil }
        let x = (point.x - frame.minX) / scaleX
        let y = (point.y - frame.minY) / scaleY
        guard contains(x: Int(x.rounded()), y: Int(y.rounded())) else { return nil }
        return CGPoint(x: x, y: y)
    }
}

/// One captured screen: a JPEG/PNG image as base64-ready data, its MIME type, its geometry,
/// and a small grayscale grid for telling whether the screen visibly changed.
struct CapturedScreen: Equatable, Sendable {
    let imageData: Data
    let mimeType: String
    let geometry: ScreenGeometry
    var fingerprint: [UInt8]? = nil

    var imageURL: String {
        "data:\(mimeType);base64,\(imageData.base64EncodedString())"
    }

    /// How much two fingerprints differ, from 0 (identical) to 1. JPEG noise is well under a
    /// hundredth; a window opening or a page changing is far above it.
    nonisolated static func difference(_ first: [UInt8], _ second: [UInt8]) -> Double {
        guard first.count == second.count, !first.isEmpty else { return 1 }
        var total = 0
        for index in first.indices {
            total += abs(Int(first[index]) - Int(second[index]))
        }
        return Double(total) / (Double(first.count) * 255)
    }
}

/// What went wrong while capturing, executing, or talking to the model during computer use.
struct ComputerUseError: LocalizedError, Sendable {
    let message: String
    /// Whether trying again could succeed: a busy server or a dropped connection.
    var retryable = false
    var errorDescription: String? { message }
}

/// Captures the display for a computer-use turn.
protocol ScreenCapturing: Sendable {
    func capture() async throws -> CapturedScreen
}

/// Executes a parsed computer action on the desktop.
protocol ComputerActionExecuting: Sendable {
    func perform(_ action: ComputerAction, on geometry: ScreenGeometry) async throws -> String
}

/// Calls the local model's Chat Completions API for a computer-use turn.
protocol ComputerUseModelClient: Sendable {
    func complete(messages: [ComputerMessage], target: ChatTarget) async throws -> ComputerModelReply
}

/// The OpenAI-compatible Chat Completions client for computer use: non-streaming tool calls
/// against the Splash server's `/v1/chat/completions`.
    struct OpenAIComputerUseClient: ComputerUseModelClient {
    var session: URLSession = .shared

    static func request(messages: [ComputerMessage], target: ChatTarget) throws -> URLRequest {
        let data = try ComputerUseRequest.body(messages: messages, target: target)
        var request = URLRequest(url: target.url.appending(path: "v1/chat/completions"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let key = target.apiKey { request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
        request.httpBody = data
        request.timeoutInterval = 600
        return request
    }

    func complete(messages: [ComputerMessage], target: ChatTarget) async throws -> ComputerModelReply {
        let request = try Self.request(messages: messages, target: target)
        let responseData: Data
        let response: URLResponse
        do {
            (responseData, response) = try await session.data(for: request)
        } catch let error as URLError where error.code != .cancelled {
            throw ComputerUseError(message: "The model server couldn’t be reached: \(error.localizedDescription)",
                                   retryable: true)
        }
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard status == 200 else {
            let retryable = status == 429 || status >= 500
            struct Body: Decodable {
                struct Problem: Decodable { let message: String }
                let error: Problem
            }
            if let problem = try? JSONDecoder().decode(Body.self, from: responseData).error {
                throw ComputerUseError(message: problem.message, retryable: retryable)
            }
            throw ComputerUseError(message: "The model server returned HTTP \(status).", retryable: retryable)
        }
        return try ComputerUseRequest.parseReply(responseData)
    }
}

/// The request body and response parsing shared by the computer-use client and tests.
enum ComputerUseRequest {
    static let systemPrompt = """
    You are Splash Computer Use, operating the user's Mac desktop through tools.

    The latest screenshot is attached to the most recent message. Screenshot coordinates are pixels with (0, 0) at the top-left: x grows to the right and y grows down. Always use coordinates from the latest screenshot.
    Use exactly one tool call per turn. Tools:
    - click, double_click, right_click: click at screenshot pixel (x, y).
    - drag: press at (from_x, from_y), drag to (to_x, to_y), and release.
    - scroll: scroll at screenshot pixel (x, y); positive delta_y scrolls down, negative scrolls up.
    - type_text: type text into the focused field. Click the field first to focus it.
    - type_into: click at (x, y) and type text there in one step.
    - press_key: press one key such as return, escape, tab, space, delete, up, down, left, right, home, end, pageup, pagedown, or a letter.
    - hotkey: press a shortcut such as "cmd+l", "cmd+shift+t", or "cmd+space". Modifiers are cmd, shift, opt/alt, and ctrl.
    - wait: pause for a number of seconds.
    - read_ui: list the frontmost app's interface elements with their names and screenshot pixel frames. Use it when you need exact positions or the screenshot is hard to read.
    - done: finish the task with a concise summary. Use done if the task is complete, impossible, or needs the user.

    After every action you will receive its result and a fresh screenshot. If the task is complete, call done. Before done, check the result on screen: the latest screenshot must show the task's outcome, and the summary must say what you saw. Prefer keyboard shortcuts and menus to clicking when they are quicker and more reliable. If an action had no visible effect, do not repeat it: try a different approach. Avoid destructive actions unless the user explicitly asked for them. If the user interrupts or the task changes, stop and call done.
    """

    static var tools: [[String: Any]] {
        [
            tool("click", "Left-click at screenshot pixel coordinates (x, y).",
                 properties: ["x": ["type": "integer"], "y": ["type": "integer"]], required: ["x", "y"]),
            tool("double_click", "Double-click at screenshot pixel coordinates (x, y).",
                 properties: ["x": ["type": "integer"], "y": ["type": "integer"]], required: ["x", "y"]),
            tool("right_click", "Right-click at screenshot pixel coordinates (x, y).",
                 properties: ["x": ["type": "integer"], "y": ["type": "integer"]], required: ["x", "y"]),
            tool("drag", "Drag from (from_x, from_y) to (to_x, to_y) in screenshot pixel coordinates.",
                 properties: ["from_x": ["type": "integer"], "from_y": ["type": "integer"],
                              "to_x": ["type": "integer"], "to_y": ["type": "integer"]],
                 required: ["from_x", "from_y", "to_x", "to_y"]),
            tool("scroll", "Scroll at screenshot pixel (x, y). Positive delta_y scrolls down, negative scrolls up.",
                 properties: ["x": ["type": "integer"], "y": ["type": "integer"], "delta_y": ["type": "integer"]],
                 required: ["x", "y", "delta_y"]),
            tool("type_text", "Type text into the focused text field.",
                 properties: ["text": ["type": "string"]], required: ["text"]),
            tool("type_into", "Click at screenshot pixel (x, y), then type text into the field there.",
                 properties: ["x": ["type": "integer"], "y": ["type": "integer"], "text": ["type": "string"]],
                 required: ["x", "y", "text"]),
            tool("press_key", "Press one key: return, escape, tab, space, delete, arrows, home, end, pageup, pagedown, or a letter.",
                 properties: ["key": ["type": "string"]], required: ["key"]),
            tool("hotkey", "Press a keyboard shortcut such as cmd+l, cmd+shift+t, or cmd+space.",
                 properties: ["keys": ["type": "string"]], required: ["keys"]),
            tool("wait", "Wait a number of seconds for an app or page to respond.",
                 properties: ["seconds": ["type": "number"]], required: ["seconds"]),
            tool("read_ui", "List the frontmost app's interface elements (buttons, fields, links, rows) with their names and screenshot pixel frames. Use it when you need exact positions or the screenshot is hard to read.",
                 properties: [:], required: []),
            tool("done", "Finish the computer-use task with a concise summary.",
                 properties: ["summary": ["type": "string"]], required: ["summary"]),
        ]
    }

    private static func tool(_ name: String, _ description: String,
                             properties: [String: Any], required: [String]) -> [String: Any] {
        [
            "type": "function",
            "function": [
                "name": name,
                "description": description,
                "strict": true,
                "parameters": [
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": false,
                ],
            ],
        ]
    }

    static func body(messages: [ComputerMessage], target: ChatTarget) throws -> Data {
        let wire = messages.map(wire)
        var object: [String: Any] = [
            "model": target.model,
            "messages": wire,
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": false,
            "stream": false,
        ]
        if !target.effort.isEmpty { object["reasoning_effort"] = target.effort }
        return try JSONSerialization.data(withJSONObject: object)
    }

    private static func wire(_ message: ComputerMessage) -> [String: Any] {
        var result: [String: Any] = ["role": message.role]
        switch message.content {
        case .text(let text):
            result["content"] = text
        case .textAndImage(let text, let imageURL):
            result["content"] = [
                ["type": "text", "text": text],
                ["type": "image_url", "image_url": ["url": imageURL]],
            ]
        }
        if !message.toolCalls.isEmpty {
            result["tool_calls"] = message.toolCalls.map { call in
                [
                    "id": call.id,
                    "type": "function",
                    "function": ["name": call.name, "arguments": call.arguments],
                ] as [String: Any]
            }
        }
        if let toolCallID = message.toolCallID { result["tool_call_id"] = toolCallID }
        if !message.reasoning.isEmpty { result["reasoning_content"] = message.reasoning }
        return result
    }

    /// Parses a non-streaming Chat Completions response into its text, reasoning and tool calls.
    static func parseReply(_ data: Data) throws -> ComputerModelReply {
        struct Completion: Decodable {
            struct Choice: Decodable {
                struct Message: Decodable {
                    struct Call: Decodable {
                        struct Function: Decodable {
                            let name: String
                            let arguments: ComputerJSONValue?
                        }
                        let id: String?
                        let type: String?
                        let function: Function
                    }
                    let content: ComputerJSONValue?
                    let reasoningContent: String?
                    let toolCalls: [Call]?

                    enum CodingKeys: String, CodingKey {
                        case content
                        case reasoningContent = "reasoning_content"
                        case toolCalls = "tool_calls"
                    }
                }
                let message: Message
                let finishReason: String?
                enum CodingKeys: String, CodingKey { case message, finishReason = "finish_reason" }
            }
            let choices: [Choice]
        }
        let completion: Completion
        do {
            completion = try JSONDecoder().decode(Completion.self, from: data)
        } catch {
            throw ComputerUseError(message: "The model returned an unreadable computer-use response.")
        }
        guard let choice = completion.choices.first else {
            throw ComputerUseError(message: "The model returned no computer-use choice.")
        }
        let message = choice.message
        let text = message.content?.plainText ?? ""
        let calls = (message.toolCalls ?? []).enumerated().map { index, call in
            let arguments: String
            if let raw = call.function.arguments {
                if case .string(let string) = raw {
                    arguments = string
                } else if let encoded = try? JSONEncoder().encode(raw),
                          let string = String(data: encoded, encoding: .utf8) {
                    arguments = string
                } else {
                    arguments = "{}"
                }
            } else {
                arguments = "{}"
            }
            return ComputerToolCall(id: call.id ?? "call_\(index)", name: call.function.name, arguments: arguments)
        }
        return ComputerModelReply(text: text, reasoning: message.reasoningContent ?? "",
                                  toolCalls: calls, finishReason: choice.finishReason)
    }
}
