import Foundation
import Observation

/// Runs a computer-use session: captures the screen, asks the running local model for one tool
/// call at a time, executes it on the Mac, and sends the next screenshot back until the model calls
/// `done`, the user stops it, or the step limit is reached. A session stopped at the limit keeps
/// its conversation, so `resume` can continue it.
@MainActor
@Observable
final class ComputerUseStore {
    enum Phase: Equatable {
        case idle
        case needsPermission
        case running
        case stopped
        case finished(String)
        case failed(String)
    }

    struct LogEntry: Identifiable, Equatable, Sendable {
        enum Kind: String, Sendable {
            case user, assistant, action, result, error
        }

        let id = UUID()
        let kind: Kind
        let text: String

        init(kind: Kind, text: String) {
            self.kind = kind
            self.text = text
        }
    }

    private(set) var phase: Phase = .idle
    private(set) var log: [LogEntry] = []
    private(set) var permissions: ComputerUsePermissionState
    /// Whether the session stopped at the step limit, so `resume` can continue it.
    private(set) var canResume = false
    /// What the user typed or dictated into the overlay's command field.
    var command = ""

    let maxSteps: Int
    /// How long to let the display settle after an action before taking the next screenshot.
    let settleDelay: Duration

    @ObservationIgnored private let capture: any ScreenCapturing
    @ObservationIgnored private let executor: any ComputerActionExecuting
    @ObservationIgnored private let client: any ComputerUseModelClient
    @ObservationIgnored private let permissionProvider: ComputerUsePermissions
    @ObservationIgnored private var runID = UUID()
    /// The conversation so far, kept so a session stopped at the step limit can continue.
    @ObservationIgnored private var messages: [ComputerMessage] = []
    @ObservationIgnored private var latestScreen: CapturedScreen?
    /// How many times a transient model failure is retried before the session fails.
    @ObservationIgnored private let retryLimit = 2

    init(capture: any ScreenCapturing = SystemScreenCapture(),
         executor: any ComputerActionExecuting = SystemActionExecutor(),
         client: any ComputerUseModelClient = OpenAIComputerUseClient(),
         permissions: ComputerUsePermissions = .system,
         maxSteps: Int = 30,
         settleDelay: Duration = .milliseconds(350)) {
        self.capture = capture
        self.executor = executor
        self.client = client
        self.permissionProvider = permissions
        self.maxSteps = maxSteps
        self.settleDelay = settleDelay
        self.permissions = ComputerUsePermissionState(screenRecording: false, accessibility: false)
        self.permissions = permissions.state()
    }

    var isRunning: Bool { phase == .running }

    var status: String {
        switch phase {
        case .idle: "Ready"
        case .needsPermission: "Permission needed"
        case .running: "Working…"
        case .stopped: canResume ? "Paused" : "Stopped"
        case .finished(let summary): "Done: \(summary)"
        case .failed(let message): message
        }
    }

    func refreshPermissions() {
        permissions = permissionProvider.state()
    }

    func request(_ permission: ComputerUsePermissionKind) {
        permissionProvider.request(permission)
        refreshPermissions()
    }

    func openSettings(_ permission: ComputerUsePermissionKind) {
        permissionProvider.openSettings(permission)
    }

    /// Shows a message in the overlay's log without running a task, as when no model can run one.
    func note(_ message: String) {
        log.append(LogEntry(kind: .error, text: message))
    }

    /// Stops the session under way, ignoring any response or screenshot still in flight.
    func stop() {
        runID = UUID()
        canResume = false
        switch phase {
        case .running, .needsPermission:
            phase = .stopped
        default:
            break
        }
    }

    /// Runs a task with the running model `target`. Tests may call this directly with fake capture,
    /// executor and client; the overlay starts it from a task.
    func run(task: String, target: ChatTarget) async {
        let id = UUID()
        runID = id
        log = []
        canResume = false
        messages = []
        latestScreen = nil
        let task = task.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !task.isEmpty else {
            phase = .failed("Tell Splash what to do first.")
            return
        }
        guard target.acceptsImages else {
            phase = .failed("The model running can’t see screenshots. Start a vision model for Computer Use.")
            return
        }
        refreshPermissions()
        guard permissions.isReady else {
            phase = .needsPermission
            return
        }

        phase = .running
        // The box holds the next task, not the one the agent now runs; a failure
        // before this point keeps the text for another try.
        command = ""
        log.append(LogEntry(kind: .user, text: task))

        let initial: CapturedScreen
        do {
            initial = try await capture.capture()
        } catch {
            guard isActive(id) else { return }
            fail(error.localizedDescription)
            return
        }
        guard isActive(id) else { return }

        latestScreen = initial
        messages = [
            .system(ComputerUseRequest.systemPrompt),
            .user("Task: \(task)\n\nScreenshot: \(initial.geometry.pixelWidth)×\(initial.geometry.pixelHeight) pixels. Use coordinates from this screenshot.",
                  imageURL: initial.imageURL),
        ]
        await loop(id: id, target: target)
    }

    /// Continues the session that stopped at the step limit for another `maxSteps` turns.
    func resume(target: ChatTarget) async {
        guard canResume, !isRunning, !messages.isEmpty else { return }
        let id = UUID()
        runID = id
        canResume = false
        phase = .running
        log.append(LogEntry(kind: .user, text: "Continue"))
        await loop(id: id, target: target)
    }

    private func fail(_ message: String) {
        phase = .failed(message)
        log.append(LogEntry(kind: .error, text: message))
        canResume = false
    }

    /// Whether the session `id` is still the one running: not stopped, and not cancelled.
    private func isActive(_ id: UUID) -> Bool {
        guard runID == id else { return false }
        guard !Task.isCancelled else {
            phase = .stopped
            return false
        }
        return true
    }

    /// One model turn after another: ask for a tool call, perform it, and feed the result and a
    /// fresh screenshot back, until the task ends or the step limit is reached.
    private func loop(id: UUID, target: ChatTarget) async {
        var lastCall: (name: String, arguments: String)?
        var repeats = 0
        for _ in 0..<maxSteps {
            guard isActive(id) else { return }
            let reply: ComputerModelReply
            do {
                reply = try await complete(target: target)
            } catch {
                guard isActive(id) else { return }
                fail(error.localizedDescription)
                return
            }
            guard isActive(id) else { return }

            let answer = reply.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !answer.isEmpty {
                log.append(LogEntry(kind: .assistant, text: answer))
            }
            guard !reply.toolCalls.isEmpty else {
                if answer.isEmpty {
                    let message = reply.finishReason == "length"
                        ? "The model hit its output limit before taking an action."
                        : "The model returned no action or answer."
                    fail(message)
                } else {
                    canResume = false
                    phase = .finished(answer)
                }
                return
            }

            messages.append(.assistant(reply.text, calls: reply.toolCalls, reasoning: reply.reasoning))
            let call = reply.toolCalls[0]
            let action: ComputerAction
            do {
                action = try ComputerAction(name: call.name, arguments: call.arguments)
            } catch {
                log.append(LogEntry(kind: .error, text: error.localizedDescription))
                messages.append(.tool("Tool error: \(error.localizedDescription). Try again.",
                                      imageURL: latestScreen?.imageURL, callID: call.id))
                appendUnsupported(reply.toolCalls.dropFirst())
                continue
            }

            if case .done(let summary) = action {
                log.append(LogEntry(kind: .result, text: "Done: \(summary)"))
                canResume = false
                phase = .finished(summary)
                return
            }

            if call.name == lastCall?.name, call.arguments == lastCall?.arguments {
                repeats += 1
            } else {
                lastCall = (call.name, call.arguments)
                repeats = 0
            }
            if repeats >= 2 {
                let message = "You already tried this exact action \(repeats) times without progress. Try a different approach."
                log.append(LogEntry(kind: .error, text: message))
                messages.append(.tool("Tool error: \(message)", imageURL: latestScreen?.imageURL, callID: call.id))
                appendUnsupported(reply.toolCalls.dropFirst())
                continue
            }

            if let refusal = action.refusal {
                log.append(LogEntry(kind: .error, text: "Refused: \(refusal)"))
                messages.append(.tool("Tool error: the action was refused: \(refusal) Try a different approach.",
                                      imageURL: latestScreen?.imageURL, callID: call.id))
                appendUnsupported(reply.toolCalls.dropFirst())
                continue
            }

            log.append(LogEntry(kind: .action, text: action.summary))
            do {
                guard let screen = latestScreen else {
                    fail("The screen could not be captured.")
                    return
                }
                try action.validate(on: screen.geometry)
                let result = try await executor.perform(action, on: screen.geometry)
                guard isActive(id) else { return }
                if case .wait = action {
                    // The wait already paused.
                } else {
                    try? await Task.sleep(for: settleDelay(after: action))
                    guard isActive(id) else { return }
                }
                let next = try await capture.capture()
                guard isActive(id) else { return }
                let unchanged = Self.visiblyUnchanged(from: screen, to: next)
                latestScreen = next
                var text = "\(action.summary) — \(result)\nScreenshot after the action attached: \(next.geometry.pixelWidth)×\(next.geometry.pixelHeight) pixels. Compare it with the previous screenshot to check the action worked."
                if unchanged == true {
                    text += "\nThe screen looks unchanged: the action may have had no effect. Try a different approach."
                }
                messages.append(.tool(text, imageURL: next.imageURL, callID: call.id))
                appendUnsupported(reply.toolCalls.dropFirst())
            } catch {
                guard isActive(id) else { return }
                log.append(LogEntry(kind: .error, text: error.localizedDescription))
                let screen = latestScreen
                let size = "\(screen?.geometry.pixelWidth ?? 0)×\(screen?.geometry.pixelHeight ?? 0)"
                messages.append(.tool("Tool error: \(error.localizedDescription). Latest screenshot attached: \(size) pixels.",
                                      imageURL: screen?.imageURL, callID: call.id))
                appendUnsupported(reply.toolCalls.dropFirst())
            }
        }

        guard isActive(id) else { return }
        canResume = true
        phase = .stopped
        log.append(LogEntry(kind: .error, text: "Stopped after \(maxSteps) steps. Press ⌘↩ to continue."))
    }

    /// Answers to the model's extra tool calls, which this agent does not run: one action a turn.
    private func appendUnsupported(_ calls: ArraySlice<ComputerToolCall>) {
        for extra in calls {
            messages.append(.tool("Only one tool call is supported per turn.", imageURL: nil, callID: extra.id))
        }
    }

    /// The model's reply with the compacted conversation, retrying a busy server or a dropped
    /// connection a couple of times.
    private func complete(target: ChatTarget) async throws -> ComputerModelReply {
        var failures = 0
        while true {
            do {
                return try await client.complete(
                    messages: ComputerMessage.compacted(messages, keepingImages: 2),
                    target: target
                )
            } catch {
                guard failures < retryLimit, Self.isTransient(error), !Task.isCancelled else { throw error }
                failures += 1
                try await Task.sleep(for: .milliseconds(500 * failures))
            }
        }
    }

    private static func isTransient(_ error: Error) -> Bool {
        if let error = error as? ComputerUseError { return error.retryable }
        return error is URLError
    }

    /// Whether two screenshots look the same, from their fingerprints; nil when either has none.
    private static func visiblyUnchanged(from before: CapturedScreen, to after: CapturedScreen) -> Bool? {
        guard let a = before.fingerprint, let b = after.fingerprint else { return nil }
        return CapturedScreen.difference(a, b) < 0.02
    }

    /// How long the display gets to settle after an action: waits need none, and typing and
    /// shortcuts need longer than clicks.
    private func settleDelay(after action: ComputerAction) -> Duration {
        switch action {
        case .wait, .readUI, .done:
            .zero
        case .click, .doubleClick, .rightClick, .scroll, .drag:
            settleDelay
        case .typeText, .typeInto, .pressKey, .hotkey:
            settleDelay * 2
        }
    }
}
