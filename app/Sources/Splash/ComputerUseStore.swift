import Foundation
import Observation

/// Runs a computer-use session: captures the screen, asks the running local model for one tool
/// call at a time, executes it on the Mac, and sends the next screenshot back until the model calls
/// `done`, the user stops it, or the step limit is reached.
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

    init(capture: any ScreenCapturing = SystemScreenCapture(),
         executor: any ComputerActionExecuting = SystemActionExecutor(),
         client: any ComputerUseModelClient = OpenAIComputerUseClient(),
         permissions: ComputerUsePermissions = .system,
         maxSteps: Int = 15,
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
        case .stopped: "Stopped"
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

    /// Stops the session under way, ignoring any response or screenshot still in flight.
    func stop() {
        runID = UUID()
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

        @MainActor func active() -> Bool {
            guard runID == id else { return false }
            guard !Task.isCancelled else {
                phase = .stopped
                return false
            }
            return true
        }

        phase = .running
        log.append(LogEntry(kind: .user, text: task))

        let initial: CapturedScreen
        do {
            initial = try await capture.capture()
        } catch {
            guard active() else { return }
            phase = .failed(error.localizedDescription)
            log.append(LogEntry(kind: .error, text: error.localizedDescription))
            return
        }
        guard active() else { return }

        var latestScreen = initial
        var geometry = initial.geometry
        var messages: [ComputerMessage] = [
            .system(ComputerUseRequest.systemPrompt),
            .user("Task: \(task)\n\nScreenshot: \(geometry.pixelWidth)×\(geometry.pixelHeight) pixels. Use coordinates from this screenshot.",
                  imageURL: initial.imageURL),
        ]

        for _ in 0..<maxSteps {
            guard active() else { return }
            let reply: ComputerModelReply
            do {
                reply = try await client.complete(
                    messages: ComputerMessage.compacted(messages, keepingImages: 2),
                    target: target
                )
            } catch {
                guard active() else { return }
                phase = .failed(error.localizedDescription)
                log.append(LogEntry(kind: .error, text: error.localizedDescription))
                return
            }
            guard active() else { return }

            let answer = reply.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !answer.isEmpty {
                log.append(LogEntry(kind: .assistant, text: answer))
            }
            guard !reply.toolCalls.isEmpty else {
                if answer.isEmpty {
                    let message = reply.finishReason == "length"
                        ? "The model hit its output limit before taking an action."
                        : "The model returned no action or answer."
                    phase = .failed(message)
                    log.append(LogEntry(kind: .error, text: message))
                } else {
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
                                      imageURL: latestScreen.imageURL, callID: call.id))
                for extra in reply.toolCalls.dropFirst() {
                    messages.append(.tool("Only one tool call is supported per turn.", imageURL: nil, callID: extra.id))
                }
                continue
            }

            if case .done(let summary) = action {
                log.append(LogEntry(kind: .result, text: "Done: \(summary)"))
                phase = .finished(summary)
                return
            }

            log.append(LogEntry(kind: .action, text: action.summary))
            do {
                try action.validate(on: geometry)
                let result = try await executor.perform(action, on: geometry)
                guard active() else { return }
                if case .wait = action {
                    // The wait already paused.
                } else {
                    try? await Task.sleep(for: settleDelay)
                    guard active() else { return }
                }
                let next = try await capture.capture()
                guard active() else { return }
                latestScreen = next
                geometry = next.geometry
                let text = "\(action.summary) — \(result)\nScreenshot attached: \(geometry.pixelWidth)×\(geometry.pixelHeight) pixels."
                messages.append(.tool(text, imageURL: next.imageURL, callID: call.id))
                for extra in reply.toolCalls.dropFirst() {
                    messages.append(.tool("Only one tool call is supported per turn.", imageURL: nil, callID: extra.id))
                }
            } catch {
                guard active() else { return }
                log.append(LogEntry(kind: .error, text: error.localizedDescription))
                let text = "Tool error: \(error.localizedDescription). Latest screenshot attached: \(geometry.pixelWidth)×\(geometry.pixelHeight) pixels."
                messages.append(.tool(text, imageURL: latestScreen.imageURL, callID: call.id))
                for extra in reply.toolCalls.dropFirst() {
                    messages.append(.tool("Only one tool call is supported per turn.", imageURL: nil, callID: extra.id))
                }
            }
        }

        guard active() else { return }
        let message = "Stopped after \(maxSteps) steps without finishing."
        phase = .failed(message)
        log.append(LogEntry(kind: .error, text: message))
    }
}
