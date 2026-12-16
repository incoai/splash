import AppKit
import Foundation
import Observation

/// The screen capture Guide uses: ScreenCaptureKit on a real Mac, a fixture in tests.
@MainActor
protocol GuideScreenCapturing: AnyObject {
    func capture() async throws -> GuideCapture
}

/// The frontmost app's accessibility context, with the app it reads from.
@MainActor
protocol GuideContextProviding: AnyObject {
    var targetApplication: NSRunningApplication? { get }
    func context(for application: NSRunningApplication?, in screen: GuideScreen) async -> GuideContext
}

/// Guide's microphone transcription: streaming partial text, then the final transcript on finish.
@MainActor
protocol GuideSpeechRecognizing: AnyObject {
    var onPartial: ((String) -> Void)? { get set }
    func start() async throws
    func finish() async -> String
    func cancel()
}

/// Spoken replies; stopping must silence speech immediately.
@MainActor
protocol GuideSpeechSpeaking: AnyObject {
    func speak(_ text: String)
    func stop()
}

/// Guide's state and orchestration, independent of its windows and the real audio/capture stack,
/// so that tests can drive every phase with fakes. It answers questions about the screen and
/// points or draws on it; it never clicks, types or otherwise controls the Mac.
@MainActor @Observable
final class GuideSession {
    /// Whether the overlay shows.
    private(set) var isVisible = false
    /// What Guide is doing now.
    private(set) var phase: GuidePhase = .idle
    /// The question typed in the text field, or the transcript of a voice request once finished.
    var question = ""
    /// The live transcript while listening, or the stop button's text while transcribing.
    private(set) var partialTranscript = ""
    /// The latest guidance answer and its drawings.
    private(set) var reply: GuideReply?
    /// The annotations over the captured display, and the display they belong to.
    private(set) var annotations: [GuideAnnotation] = []
    private(set) var annotationScreen: GuideScreen?
    /// Phase 0's latency figures for the latest request.
    private(set) var latency: GuideLatency?
    /// Why the latest request could not be answered, shown over the composer.
    private(set) var errorMessage: String?
    /// The permissions Guide needs, as last checked.
    private(set) var permissions = GuidePermissionState()
    /// Whether answers are read aloud; kept in defaults.
    var speaksReplies: Bool {
        didSet {
            defaults.set(speaksReplies, forKey: Preference.guideSpeaksReplies)
            if !speaksReplies { speaker.stop() }
        }
    }

    /// What to ask: the server's address, model and vision support; nil when no model runs.
    @ObservationIgnored var targetProvider: () -> ChatTarget? = { nil }
    /// The display name of the model that runs, for the overlay's header; nil when none does.
    @ObservationIgnored var modelNameProvider: () -> String? = { nil }

    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private let permissionsProvider: any GuidePermissionProviding
    @ObservationIgnored private let capturer: any GuideScreenCapturing
    @ObservationIgnored private let contextProvider: any GuideContextProviding
    @ObservationIgnored private let speech: any GuideSpeechRecognizing
    @ObservationIgnored private let speaker: any GuideSpeechSpeaking
    @ObservationIgnored private let model: any GuideModelCalling
    @ObservationIgnored private var requestTask: Task<Void, Never>?
    @ObservationIgnored private var listening = false

    init(defaults: UserDefaults = .standard,
         permissions: any GuidePermissionProviding = GuidePermissions(),
         capturer: any GuideScreenCapturing = ScreenCaptureService(),
         context: any GuideContextProviding = AccessibilityContextService(),
         speech: any GuideSpeechRecognizing = SpeechTranscriberService(),
         speaker: any GuideSpeechSpeaking = SystemSpeechSpeaker(),
         model: any GuideModelCalling = GuideClient()) {
        self.defaults = defaults
        self.permissionsProvider = permissions
        self.capturer = capturer
        self.contextProvider = context
        self.speech = speech
        self.speaker = speaker
        self.model = model
        speaksReplies = defaults.object(forKey: Preference.guideSpeaksReplies) as? Bool ?? true
        self.permissions = permissions.state()
        speech.onPartial = { [weak self] text in
            Task { @MainActor in self?.didPartiallyTranscribe(text) }
        }
    }

    /// Whether a request or speech preparation is under way. Typing and voice controls disable
    /// while it is true; Stop is shown in Send's place.
    var busy: Bool { phase == .preparing || phase == .thinking }

    /// The running model's display name, for the header.
    private(set) var modelDisplayName: String?
    var modelName: String? { modelDisplayName }

    /// Opens the overlay, resetting the last session's question, answer and drawings.
    func open() {
        guard !isVisible else { return }
        refreshPermissions()
        refreshModelName()
        requestTask?.cancel()
        requestTask = nil
        speech.cancel()
        listening = false
        speaker.stop()
        question = ""
        partialTranscript = ""
        reply = nil
        annotations = []
        annotationScreen = nil
        latency = nil
        errorMessage = nil
        phase = .idle
        isVisible = true
    }

    /// Closes the overlay, stopping listening, generation and speech and clearing its drawings.
    func close() {
        guard isVisible else { return }
        cancelActive()
        isVisible = false
        question = ""
        partialTranscript = ""
        reply = nil
        annotations = []
        annotationScreen = nil
        latency = nil
        errorMessage = nil
        phase = .idle
    }

    /// Opens the overlay if hidden, or closes it if shown — the global hotkey's action.
    func toggle() {
        if isVisible { close() } else { open() }
    }

    /// Stops whatever is under way. A finished answer stays, and its drawings stay unless cleared.
    func stop() {
        speaker.stop()
        guard busy || phase == .listening || phase == .failed else { return }
        cancelActive()
        errorMessage = nil
        phase = reply == nil ? .idle : .answered
    }

    /// Clears the overlay's drawings and hides the annotation layer.
    func clearAnnotations() {
        annotations = []
        annotationScreen = nil
    }

    /// Reads the current permission state, as when the app returns from System Settings.
    func refreshPermissions() {
        permissions = permissionsProvider.state()
        refreshModelName()
    }

    /// Reads the running model's name again, as when the server starts, stops or switches.
    func refreshModel() {
        modelDisplayName = modelNameProvider()
    }

    private func refreshModelName() {
        modelDisplayName = modelNameProvider()
    }

    /// Requests one permission, updating the overlay's permission chips.
    func requestPermission(_ kind: GuidePermissionKind) async {
        permissions = await permissionsProvider.request(kind)
    }

    /// Opens the System Settings pane for a denied permission.
    func openSettings(_ kind: GuidePermissionKind) {
        permissionsProvider.openSettings(kind)
    }

    /// Starts listening for a voice request, or finishes and sends the transcript if already
    /// listening. Push-to-talk: the second tap submits the question.
    func toggleListening() async {
        switch phase {
        case .listening:
            await finishListeningAndAsk()
        case .preparing, .thinking:
            return
        case .idle, .answered, .failed:
            await startListening()
        }
    }

    /// Sends the typed question. While listening, stops the microphone and sends what was typed.
    func submitText() {
        let text = question.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, phase != .thinking, phase != .preparing else { return }
        if listening {
            speech.cancel()
            listening = false
        }
        guard targetProvider() != nil else {
            fail("No model is running. Start one in Splash, then ask again.")
            return
        }
        question = text
        partialTranscript = ""
        ask(text)
    }

    /// Stops listening, generating and speaking, as at quit.
    func shutdown() {
        close()
    }

    private func startListening() async {
        refreshPermissions()
        guard targetProvider() != nil else {
            fail("No model is running. Start one in Splash, then ask again.")
            return
        }
        if !permissions.microphone { permissions = await permissionsProvider.request(.microphone) }
        guard isVisible else { return }
        guard permissions.microphone else {
            fail("Allow Microphone access to ask by voice. Click Microphone to try again.")
            return
        }
        if !permissions.speech { permissions = await permissionsProvider.request(.speech) }
        guard isVisible else { return }
        guard permissions.speech else {
            fail("Allow Speech Recognition access to ask by voice. Click Speech to try again.")
            return
        }
        cancelActive()
        errorMessage = nil
        reply = nil
        annotations = []
        annotationScreen = nil
        latency = nil
        question = ""
        partialTranscript = ""
        phase = .preparing
        do {
            try await speech.start()
            guard isVisible, phase == .preparing else {
                speech.cancel()
                return
            }
            listening = true
            phase = .listening
            if partialTranscript.isEmpty { partialTranscript = "" }
        } catch {
            guard isVisible, phase == .preparing else { return }
            fail(error.localizedDescription)
        }
    }

    private func finishListeningAndAsk() async {
        guard phase == .listening else { return }
        phase = .preparing
        let text = (await speech.finish()).trimmingCharacters(in: .whitespacesAndNewlines)
        listening = false
        guard isVisible, phase == .preparing else { return }
        guard !text.isEmpty else {
            partialTranscript = ""
            phase = .idle
            errorMessage = "I didn’t catch that. Try the microphone again."
            return
        }
        guard targetProvider() != nil else {
            partialTranscript = ""
            fail("No model is running. Start one in Splash, then ask again.")
            return
        }
        question = text
        partialTranscript = ""
        ask(text)
    }

    private func didPartiallyTranscribe(_ text: String) {
        guard isVisible, phase == .listening || phase == .preparing else { return }
        partialTranscript = text
    }

    private func ask(_ text: String) {
        refreshModelName()
        requestTask?.cancel()
        speaker.stop()
        partialTranscript = ""
        reply = nil
        annotations = []
        annotationScreen = nil
        latency = nil
        errorMessage = nil
        phase = .thinking
        requestTask = Task { [weak self] in
            await self?.run(text)
        }
    }

    private func run(_ text: String) async {
        guard let target = targetProvider() else {
            if !Task.isCancelled { fail("No model is running. Start one in Splash, then ask again.") }
            return
        }
        if !permissions.screen { permissions = await permissionsProvider.request(.screen) }
        guard !Task.isCancelled, isVisible, phase == .thinking else { return }
        guard permissions.screen else {
            fail("Allow Screen Recording so Guide can see your display. Click Screen to try again.")
            return
        }
        do {
            let pipelineStart = ContinuousClock.now
            let captureStart = ContinuousClock.now
            let capture = try await capturer.capture()
            let captureMs = milliseconds(captureStart.duration(to: .now))
            guard !Task.isCancelled, isVisible, phase == .thinking else { return }

            let contextStart = ContinuousClock.now
            let context = await contextProvider.context(for: contextProvider.targetApplication, in: capture.screen)
            let contextMs = milliseconds(contextStart.duration(to: .now))
            guard !Task.isCancelled, isVisible, phase == .thinking else { return }

            let modelStart = ContinuousClock.now
            let reply = try await model.guide(question: text, capture: capture, context: context, target: target)
            let modelMs = milliseconds(modelStart.duration(to: .now))
            let totalMs = milliseconds(pipelineStart.duration(to: .now))
            guard !Task.isCancelled, isVisible, phase == .thinking else { return }

            self.reply = reply
            self.annotations = reply.annotations
            self.annotationScreen = reply.annotations.isEmpty ? nil : capture.screen
            self.latency = GuideLatency(capture: captureMs, context: contextMs, model: modelMs, total: totalMs)
            self.errorMessage = nil
            self.phase = .answered
            if speaksReplies, !reply.answer.isEmpty { speaker.speak(reply.answer) }
        } catch is CancellationError {
            return
        } catch {
            guard !Task.isCancelled, isVisible, phase == .thinking else { return }
            fail(error.localizedDescription)
        }
    }

    /// Cancels an in-flight request, listening and speech without clearing a finished reply.
    private func cancelActive() {
        requestTask?.cancel()
        requestTask = nil
        speech.cancel()
        listening = false
        speaker.stop()
        partialTranscript = ""
    }

    private func fail(_ message: String) {
        cancelActive()
        errorMessage = message
        phase = .failed
    }
}
