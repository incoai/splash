import SwiftUI
import WebKit

/// The open conversation, shown as a web page that outlives the Chat it shows in.
@MainActor
final class Transcript {
    var askAgain: () -> Void = {}

    let page: WebPage
    private let images: ChatImages
    /// What the page shows, or will once it has loaded.
    private var shown: TranscriptPage?
    private var reply: TranscriptMessage?

    init(runtime: Runtime, attachments: URL) {
        images = ChatImages(folder: attachments)
        page = WebPage("transcript", in: "Transcript", runtime: runtime,
                       glyphs: ["again": Glyph("arrow.clockwise", size: 12), "document": Glyph("doc.text", size: 20, weight: .light)],
                       schemes: [ChatImages.scheme: images])
        page.receive = { [weak self] message in
            if message["askAgain"] != nil { self?.askAgain() }
        }
        page.didLoad = { [weak self] in
            guard let self, let shown else { return }
            page.call("transcript.show(JSON.parse(json))", with: shown.streaming(reply))
        }
    }

    /// Sends the page the least that changed: nothing, the streaming reply, the last message or everything.
    func show(_ conversation: TranscriptPage, reply: TranscriptMessage?) {
        let reply = reply.flatMap { conversation.messages.last?.id == $0.id ? $0 : nil }
        defer { (shown, self.reply) = (conversation, reply) }
        if conversation == shown {
            guard reply != self.reply, let last = reply ?? conversation.messages.last else { return }
            return page.call("transcript.update(JSON.parse(json))", with: last)
        }
        images.images = Dictionary(conversation.messages.compactMap { $0.images.isEmpty ? nil : ($0.id, $0.images) }) { _, last in last }
        switch Self.change(from: shown?.streaming(self.reply), to: conversation.streaming(reply)) {
        case .none: break
        case .message(let message): page.call("transcript.update(JSON.parse(json))", with: message)
        case .page(let conversation): page.call("transcript.show(JSON.parse(json))", with: conversation)
        }
    }

    enum Change: Equatable {
        case none
        case message(TranscriptMessage)
        case page(TranscriptPage)
    }

    static func change(from shown: TranscriptPage?, to page: TranscriptPage) -> Change {
        guard let shown, shown.id == page.id, shown.askAgain == page.askAgain,
              shown.messages.count == page.messages.count, let last = page.messages.last,
              shown.messages.last?.id == last.id, shown.messages.dropLast() == page.messages.dropLast()
        else { return .page(page) }
        return shown.messages.last == last ? .none : .message(last)
    }
}

/// Hosts the transcript's one web view, which outlives this view.
struct TranscriptView: NSViewRepresentable {
    let transcript: Transcript
    let page: TranscriptPage
    var reply: TranscriptMessage?

    func makeNSView(context: Context) -> NSView {
        transcript.page.container()
    }

    func updateNSView(_ container: NSView, context: Context) {
        transcript.show(page, reply: reply)
    }
}

struct TranscriptPage: Encodable, Equatable {
    struct AskAgain: Encodable, Equatable {
        let enabled: Bool
        let help: String
    }

    let id: UUID
    private(set) var messages: [TranscriptMessage]
    let askAgain: AskAgain

    init(_ conversation: Conversation, askAgain: AskAgain, name: (String) -> String) {
        id = conversation.id
        messages = conversation.messages.map { TranscriptMessage($0, live: nil, asleep: false, name: name) }
        self.askAgain = askAgain
    }

    func streaming(_ reply: TranscriptMessage?) -> TranscriptPage {
        guard let reply, messages.last?.id == reply.id else { return self }
        var page = self
        page.messages[page.messages.count - 1] = reply
        return page
    }
}

struct TranscriptMessage: Encodable, Equatable {
    let id: UUID
    let role: ChatMessage.Role
    let text: String
    let reasoning: String
    let images: [Attachment]
    let documents: [Document]

    struct Document: Encodable, Equatable {
        let name: String
        /// Its pages and size.
        let details: String
    }
    let error: String?
    let line: ReplyLine?
    let live: Bool
    /// The model that answered, how fast, and whether it was stopped.
    let details: String

    init(_ message: ChatMessage, live: ChatStore.Live?, asleep: Bool, name: (String) -> String) {
        id = message.id
        role = message.role
        text = message.text
        reasoning = message.reasoning
        images = (message.attachments ?? []).filter { $0.kind == .image }
        documents = (message.attachments ?? []).filter { $0.kind == .pdf }.map { Document(name: $0.name ?? L("PDF"), details: $0.details) }
        error = message.error
        line = message.role == .assistant ? ReplyLine(message, live: live, asleep: asleep) : nil
        self.live = live != nil
        details = [message.model.map(name), message.tokensPerSecond.map { "\(Format.whole($0)) tok/s" },
                   message.stopped == true ? L("Stopped") : nil]
            .compactMap { $0 }.joined(separator: " · ")
    }

    private enum CodingKeys: CodingKey {
        case id, role, text, reasoning, images, documents, error, line, live, details
    }

    func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encode(role, forKey: .role)
        try container.encode(text, forKey: .text)
        try container.encode(reasoning, forKey: .reasoning)
        try container.encode(images.indices.map { ChatImages.url(message: id, index: $0) }, forKey: .images)
        try container.encode(documents, forKey: .documents)
        try container.encode(error, forKey: .error)
        try container.encode(line, forKey: .line)
        try container.encode(live, forKey: .live)
        try container.encode(details, forKey: .details)
    }
}

/// The line over a reply before its answer; the page itself counts the seconds from `since`.
struct ReplyLine: Encodable, Equatable {
    let verb: String
    let facts: String?
    let since: Date?

    // Every key, null for none, as the page reads them.
    private enum CodingKeys: CodingKey {
        case verb, facts, since
    }

    func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(verb, forKey: .verb)
        try container.encode(facts, forKey: .facts)
        try container.encode(since, forKey: .since)
    }
}

extension ReplyLine {
    /// Nil for a reply that neither waits for its answer nor thought.
    init?(_ message: ChatMessage, live: ChatStore.Live?, asleep: Bool) {
        let waiting = message.text.isEmpty ? live : nil
        if let live = waiting, message.reasoning.isEmpty {
            // After the idle release, the model loads again before it reads.
            verb = asleep ? L("Loading into memory") : L("Reading")
            facts = asleep ? nil : live.read.map { "\(Int($0 * 100))%" }
            since = facts == nil ? live.asked : nil
        } else if let started = waiting?.thinking {
            verb = L("Thinking")
            facts = nil
            since = started
        } else if !message.reasoning.isEmpty {
            verb = L("Thinking")
            let facts = [message.reasoningTokens.map { L("%@ tokens", Format.count($0)) }, message.thinkingTime.map(Format.seconds)]
                .compactMap { $0 }.joined(separator: " · ")
            self.facts = facts.isEmpty ? nil : facts
            since = nil
        } else {
            return nil
        }
    }
}

/// Serves the user's images to the page as chat-image://MESSAGE/INDEX.
@MainActor
final class ChatImages: NSObject, WKURLSchemeHandler {
    nonisolated static let scheme = "chat-image"

    let folder: URL
    var images: [UUID: [Attachment]] = [:]

    init(folder: URL) {
        self.folder = folder
    }

    nonisolated static func url(message: UUID, index: Int) -> String {
        "\(scheme)://\(message.uuidString)/\(index)"
    }

    func image(_ url: URL) -> (attachment: Attachment, data: Data)? {
        guard url.scheme == Self.scheme, let message = url.host().flatMap(UUID.init(uuidString:)),
              let index = Int(url.lastPathComponent), let images = images[message], images.indices.contains(index),
              let data = try? Data(contentsOf: folder.appending(path: images[index].file))
        else { return nil }
        return (images[index], data)
    }

    func webView(_ webView: WKWebView, start task: any WKURLSchemeTask) {
        guard let url = task.request.url, let image = image(url) else {
            return task.didFailWithError(URLError(.fileDoesNotExist))
        }
        task.didReceive(URLResponse(url: url, mimeType: image.attachment.type, expectedContentLength: image.data.count,
                                    textEncodingName: nil))
        task.didReceive(image.data)
        task.didFinish()
    }

    func webView(_ webView: WKWebView, stop task: any WKURLSchemeTask) {}
}
