import Foundation
import Observation

/// How much of the running model's context the next prompt takes.
struct ContextUsage: Equatable, Sendable {
    enum Level { case normal, tight, full }

    let input: Int
    let limit: Int

    /// Tokens a reply is meant to have room for.
    var allowance: Int { min(4096, limit / 8) }
    var fits: Bool { input < limit }
    var level: Level { !fits ? .full : input > limit - allowance ? .tight : .normal }
    var fraction: Double { min(1, Double(input) / Double(max(1, limit))) }

    var summary: String {
        let share = (Double(input) / Double(max(1, limit))).formatted(.percent.precision(.fractionLength(0)))
        return L("%@ of %@ tokens · %@", input.formatted(), limit.formatted(), share)
    }

    var note: String? {
        switch level {
        case .normal: nil
        case .tight: L("%@ tokens are left for thinking and the reply.", (limit - input).formatted())
        case .full: L("Too long for the model’s context. Start a new chat, or shorten the message.")
        }
    }

    var explanation: String {
        [summary, note].compactMap(\.self).joined(separator: "\n")
    }
}

/// Counts the next prompt as the model reads it; a count finishing after the prompt changed is dropped.
@MainActor @Observable
final class ChatContext {
    struct Request: Equatable, Sendable {
        let history: [ChatMessage]
        let text: String
        let attachments: [Attachment]
        let target: ChatTarget
        /// A restarted model may use another tokenizer even under the same name.
        var started: Date? = nil
        let files: URL
        /// Nil for a new chat.
        var conversation: UUID? = nil

        var messages: [ChatMessage] {
            history + (text.isEmpty && attachments.isEmpty ? []
                : [ChatMessage(role: .user, text: text, attachments: attachments.isEmpty ? nil : attachments)])
        }
    }

    typealias Counter = @Sendable (Request) async throws -> Int

    /// The last count of each conversation, nil for a new chat, shown while its next prompt is counted.
    private(set) var counted: [UUID?: (request: Request, usage: ContextUsage)] = [:]
    @ObservationIgnored private let counter: Counter
    @ObservationIgnored private let delay: Duration
    @ObservationIgnored private var pending: Request?
    @ObservationIgnored private var task: Task<Void, Never>?

    init(delay: Duration = .milliseconds(300),
         counter: @escaping Counter = { try await ChatClient.countTokens($0.messages, with: $0.target, files: $0.files) }) {
        self.delay = delay
        self.counter = counter
    }

    func usage(for request: Request) -> ContextUsage? {
        counted[request.conversation].flatMap { $0.request == request ? $0.usage : nil }
    }

    /// The conversation's last count while only the draft counted and its reply came since, or its last answer is asked again.
    func shown(in conversation: UUID?, history: [ChatMessage], target: ChatTarget, started: Date?) -> ContextUsage? {
        for key in [conversation, nil] {
            guard let counted = counted[key], counted.request.target.sameModel(as: target), counted.request.started == started
            else { continue }
            let base = counted.request.history
            let grown = history.dropFirst(base.count)
            // A new chat's count shows only on the chat its message started: other chats share its empty history.
            let sent = history.starts(with: base) && grown.count <= 2 && (!base.isEmpty || grown.first.map {
                $0.role == .user && $0.text == counted.request.text && ($0.attachments ?? []) == counted.request.attachments
            } ?? true)
            let askedAgain = base.last?.role == .assistant && history.count == base.count
                && history.dropLast().elementsEqual(base.dropLast())
            if sent || askedAgain { return counted.usage }
        }
        return nil
    }

    /// Counts `request` once typing pauses; nil counts nothing, and a failed count leaves none.
    func refresh(_ request: Request?) {
        guard request != pending else { return }
        task?.cancel()
        task = nil
        pending = request
        guard let request, usage(for: request) == nil, let limit = request.target.context, limit > 0 else { return }
        let counter = counter, delay = delay
        task = Task { [weak self] in
            guard (try? await Task.sleep(for: delay)) != nil else { return }
            let count = try? await counter(request)
            guard let self, !Task.isCancelled, pending == request else { return }
            counted[request.conversation] = count.map { (request, ContextUsage(input: $0, limit: limit)) }
        }
    }
}

extension ChatTarget {
    /// Whatever reasoning effort either asks for.
    func sameModel(as other: ChatTarget) -> Bool {
        url == other.url && model == other.model && acceptsImages == other.acceptsImages && context == other.context
            && apiKey == other.apiKey
    }
}
