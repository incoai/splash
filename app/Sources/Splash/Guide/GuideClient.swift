import Foundation

/// A model that answers a guidance request from the screenshot, accessibility context and question.
@MainActor
protocol GuideModelCalling: AnyObject {
    func guide(question: String, capture: GuideCapture, context: GuideContext, target: ChatTarget) async throws -> GuideReply
}

/// The server's Chat Completions API, called once for a guidance reply with one tool call and a
/// JSON/text fallback, so that a model that calls the tool, follows the JSON instructions or just
/// answers in prose all produce guidance.
@MainActor
final class GuideClient: GuideModelCalling {
    private let session: URLSession

    init(session: URLSession = .shared) {
        self.session = session
    }

    struct Failure: LocalizedError {
        let errorDescription: String?
    }

    static let toolName = "show_guidance"

    func guide(question: String, capture: GuideCapture, context: GuideContext, target: ChatTarget) async throws -> GuideReply {
        let body = try Self.requestBody(question: question, capture: capture, context: context, target: target)
        var request = URLRequest(url: target.url.appending(path: "v1/chat/completions"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let key = target.apiKey { request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
        request.httpBody = body
        request.timeoutInterval = 300
        let (data, response) = try await session.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard status == 200 else {
            throw Failure(errorDescription: Self.message(of: data) ?? HTTPURLResponse.localizedString(forStatusCode: status))
        }
        return try Self.reply(from: data)
    }

    /// The Chat Completions body: the system instructions and one user message whose text carries
    /// the question and accessibility context, with the screenshot as a data URL for a model that
    /// takes images. The `show_guidance` tool describes the reply and its normalized annotations.
    static func requestBody(question: String, capture: GuideCapture, context: GuideContext, target: ChatTarget) throws -> Data {
        var prompt = """
            You are Guide, a concise on-screen assistant. You can see one screenshot of the user's display and, when available, a summary of the frontmost app's accessibility tree. You cannot click or type; only explain and point.
            Answer the user's question in one to three short spoken sentences of plain text, without Markdown. When a visible control or location helps, call the show_guidance tool with the answer and annotations. Coordinates are normalized to the screenshot: x is 0 at the left edge and 1 at the right, y is 0 at the top edge and 1 at the bottom. Use box for a control's bounds, point for a single target, arrow for a direction and note for a short label. Never invent a control you cannot see; if you are unsure, say so.
            """
        if !target.acceptsImages {
            prompt += "\nThe running model does not accept images, so no screenshot is attached; rely on the accessibility context and say what you cannot verify."
        }
        var userText = "Question: \(question)"
        if let application = context.application { userText += "\nFrontmost app: \(application)" }
        if let window = context.window, !window.isEmpty { userText += "\nWindow: \(window)" }
        userText += "\nAccessibility context:\n\(context.summary)"
        var content: Any = userText
        if target.acceptsImages {
            let url = "data:image/jpeg;base64,\(capture.image.base64EncodedString())"
            content = [
                ["type": "text", "text": userText],
                ["type": "image_url", "image_url": ["url": url]],
            ]
        }
        var body: [String: Any] = [
            "messages": [
                ["role": "system", "content": prompt],
                ["role": "user", "content": content],
            ],
            "tools": [tool],
            "tool_choice": ["type": "function", "function": ["name": toolName]],
        ]
        if !target.effort.isEmpty { body["reasoning_effort"] = target.effort }
        return try JSONSerialization.data(withJSONObject: body)
    }

    static let tool: [String: Any] = [
        "type": "function",
        "function": [
            "name": toolName,
            "description": "Answer the user's question and optionally draw pointers, boxes, arrows or notes over the screenshot.",
            "parameters": [
                "type": "object",
                "properties": [
                    "answer": ["type": "string", "description": "A short spoken answer in plain text."],
                    "annotations": [
                        "type": "array",
                        "description": "Drawings over the screenshot, in normalized coordinates.",
                        "items": [
                            "type": "object",
                            "properties": [
                                "kind": ["type": "string", "enum": ["point", "box", "arrow", "note"]],
                                "x": ["type": "number", "description": "0 at the left, 1 at the right."],
                                "y": ["type": "number", "description": "0 at the top, 1 at the bottom."],
                                "width": ["type": "number"],
                                "height": ["type": "number"],
                                "toX": ["type": "number"],
                                "toY": ["type": "number"],
                                "label": ["type": "string"],
                                "text": ["type": "string"],
                            ],
                            "required": ["kind", "x", "y"],
                        ],
                    ],
                ],
                "required": ["answer", "annotations"],
            ],
        ],
    ]

    /// The reply in a completed Chat Completions response: the first show_guidance tool call, else
    /// a JSON object in the message's content, else the prose itself with no annotations.
    static func reply(from data: Data) throws -> GuideReply {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let choices = root["choices"] as? [[String: Any]],
              let message = choices.first?["message"] as? [String: Any] else {
            throw Failure(errorDescription: "The model returned an invalid response.")
        }
        if let calls = message["tool_calls"] as? [[String: Any]] {
            for call in calls {
                let function = call["function"] as? [String: Any]
                let name = function?["name"] as? String
                guard name == nil || name == toolName else { continue }
                if let arguments = function?["arguments"] {
                    if let object = arguments as? [String: Any], let reply = GuideReply.decode(from: object) {
                        return reply
                    }
                    if let string = arguments as? String,
                       let object = GuideReply.jsonObject(in: string), let reply = GuideReply.decode(from: object) {
                        return reply
                    }
                }
            }
        }
        if let content = message["content"] as? String {
            let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                if let reply = GuideReply.decode(json: trimmed) { return reply }
                // A model that answered without using the tool, or in plain prose: still speak it.
                return GuideReply(answer: trimmed, annotations: [])
            }
        }
        throw Failure(errorDescription: "The model returned no guidance.")
    }

    /// The server's error message in a non-200 response, if it gave one.
    static func message(of data: Data) -> String? {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let error = root["error"] as? [String: Any] else { return nil }
        if let message = error["message"] as? String, !message.isEmpty { return message }
        return nil
    }
}
