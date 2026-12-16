import AppKit
import Foundation
import SwiftUI
import Synchronization
import Testing

@testable import Splash

@MainActor
final class FakeGuidePermissions: GuidePermissionProviding {
    var current: GuidePermissionState
    var requests: [GuidePermissionKind] = []
    var opened: [GuidePermissionKind] = []
    var grantOnRequest: Set<GuidePermissionKind>

    init(_ state: GuidePermissionState = .init(screen: true, microphone: true, speech: true, accessibility: true),
         grant: Set<GuidePermissionKind> = []) {
        current = state
        grantOnRequest = grant
    }

    func state() -> GuidePermissionState { current }

    func request(_ kind: GuidePermissionKind) async -> GuidePermissionState {
        requests.append(kind)
        if grantOnRequest.contains(kind) {
            current[kind] = true
            grantOnRequest.remove(kind)
        }
        return current
    }

    func openSettings(_ kind: GuidePermissionKind) { opened.append(kind) }
}

@MainActor
final class FakeGuideCapturer: GuideScreenCapturing {
    var calls = 0
    var result: Result<GuideCapture, Error> = .success(GuideCapture(
        screen: .test, image: Data([0xff, 0xd8, 0xff, 0xd9]), pixelSize: CGSize(width: 1440, height: 900), duration: 12))

    func capture() async throws -> GuideCapture {
        calls += 1
        return try result.get()
    }
}

@MainActor
final class FakeGuideContext: GuideContextProviding {
    var calls = 0
    var targetApplication: NSRunningApplication? { nil }
    var result = GuideContext(application: "Notes", window: "Ideas", summary: "Button \"Dark Mode\" @ (0.7, 0.2, 0.1, 0.05)",
                              elementCount: 1, accessible: true, duration: 3)

    func context(for application: NSRunningApplication?, in screen: GuideScreen) async -> GuideContext {
        calls += 1
        return result
    }
}

@MainActor
final class FakeGuideSpeech: GuideSpeechRecognizing {
    var onPartial: ((String) -> Void)?
    var startCalls = 0, finishCalls = 0, cancelCalls = 0
    var transcript = "Turn on dark mode"
    var startError: Error?
    var finishDelay: Duration?

    func start() async throws {
        startCalls += 1
        if let startError { throw startError }
    }

    func finish() async -> String {
        finishCalls += 1
        if let finishDelay { try? await Task.sleep(for: finishDelay) }
        return transcript
    }

    func cancel() { cancelCalls += 1 }
}

@MainActor
final class FakeGuideSpeaker: GuideSpeechSpeaking {
    var spoken: [String] = []
    var stops = 0

    func speak(_ text: String) { spoken.append(text) }
    func stop() { stops += 1 }
}

@MainActor
final class FakeGuideModel: GuideModelCalling {
    var calls = 0
    var questions: [String] = []
    var captures: [GuideCapture] = []
    var contexts: [GuideContext] = []
    var targets: [ChatTarget] = []
    var result: Result<GuideReply, Error> = .success(GuideReply(answer: "Click the Dark Mode switch.", annotations: [
        .box(x: 0.7, y: 0.2, width: 0.1, height: 0.05, label: "Dark Mode"),
        .point(x: 0.75, y: 0.22, label: nil),
    ]))
    var delay: Duration?
    var hasStarted: (() -> Void)?

    func guide(question: String, capture: GuideCapture, context: GuideContext, target: ChatTarget) async throws -> GuideReply {
        calls += 1
        questions.append(question)
        captures.append(capture)
        contexts.append(context)
        targets.append(target)
        hasStarted?()
        if let delay { try await Task.sleep(for: delay) }
        return try result.get()
    }
}

@MainActor
struct GuideTests {
    private let target = ChatTarget(url: URL(string: "http://127.0.0.1:8000")!, model: "a/model", acceptsImages: true,
                                    effort: "high", context: 32768, apiKey: "secret")
    private let screen = GuideScreen.test

    private func makeSession(permissions: FakeGuidePermissions = FakeGuidePermissions(),
                             capturer: FakeGuideCapturer = FakeGuideCapturer(),
                             context: FakeGuideContext = FakeGuideContext(),
                             speech: FakeGuideSpeech = FakeGuideSpeech(),
                             speaker: FakeGuideSpeaker = FakeGuideSpeaker(),
                             model: FakeGuideModel = FakeGuideModel(),
                             defaults: UserDefaults? = nil) -> GuideSession {
        let session = GuideSession(defaults: defaults ?? .kept(in: FileManager.default.temporaryDirectory.appending(path: "guide-tests-\(UUID().uuidString)")),
                                   permissions: permissions, capturer: capturer, context: context,
                                   speech: speech, speaker: speaker, model: model)
        session.targetProvider = { [target] in target }
        session.modelNameProvider = { "Test Model" }
        return session
    }

    @Test func typedQuestionAnswersDrawsAnnouncesAndSpeaks() async throws {
        let capturer = FakeGuideCapturer(), context = FakeGuideContext(), speaker = FakeGuideSpeaker()
        let model = FakeGuideModel()
        let session = makeSession(capturer: capturer, context: context, speaker: speaker, model: model)
        session.open()
        #expect(session.isVisible && session.phase == .idle)
        session.question = "How do I turn on dark mode?"
        session.submitText()
        #expect(session.phase == .thinking)
        try await waitFor(session.phase == .answered)
        let reply = try #require(session.reply)
        #expect(reply.answer == "Click the Dark Mode switch.")
        #expect(session.annotations == reply.annotations)
        #expect(session.annotationScreen == screen)
        #expect(session.question == "How do I turn on dark mode?")
        #expect(session.latency != nil)
        #expect(model.questions == ["How do I turn on dark mode?"])
        #expect(model.contexts.first?.summary.contains("Dark Mode") == true)
        #expect(model.targets.first == target)
        #expect(capturer.calls == 1 && context.calls == 1)
        #expect(speaker.spoken == [reply.answer])
        #expect(session.errorMessage == nil)
        // Clearing hides the drawings but keeps the answer.
        session.clearAnnotations()
        #expect(session.annotations.isEmpty && session.annotationScreen == nil)
        #expect(session.reply != nil)
        // Closing resets the session.
        session.close()
        #expect(!session.isVisible && session.phase == .idle && session.reply == nil && session.question.isEmpty)
    }

    @Test func mutingRepliesKeepsThePreference() async throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "guide-defaults-\(UUID().uuidString)")
        let defaults = UserDefaults.kept(in: folder)
        let speaker = FakeGuideSpeaker()
        let session = makeSession(speaker: speaker, defaults: defaults)
        #expect(session.speaksReplies)
        session.speaksReplies = false
        session.open()
        session.question = "What is this?"
        session.submitText()
        try await waitFor(session.phase == .answered)
        #expect(speaker.spoken.isEmpty)
        #expect(defaults.object(forKey: Preference.guideSpeaksReplies) as? Bool == false)
        let next = makeSession(speaker: speaker, defaults: defaults)
        #expect(!next.speaksReplies)
        try? FileManager.default.removeItem(at: folder)
    }

    @Test func voiceRequestsPermissionsShowsPartialTranscriptAndAsks() async throws {
        let permissions = FakeGuidePermissions(.init(screen: true))
        permissions.grantOnRequest = [.microphone, .speech]
        let speech = FakeGuideSpeech()
        let model = FakeGuideModel()
        let session = makeSession(permissions: permissions, speech: speech, model: model)
        session.open()
        await session.toggleListening()
        #expect(permissions.requests == [.microphone, .speech])
        #expect(speech.startCalls == 1)
        #expect(session.phase == .listening)
        speech.onPartial?("Turn on")
        try await waitFor(session.partialTranscript == "Turn on")
        #expect(session.partialTranscript == "Turn on")
        await session.toggleListening()
        try await waitFor(session.phase == .answered)
        #expect(speech.finishCalls == 1)
        #expect(session.question == "Turn on dark mode")
        #expect(model.questions == ["Turn on dark mode"])
    }

    @Test func deniedVoicePermissionExplainsWithoutRecording() async throws {
        let permissions = FakeGuidePermissions(.init(screen: true), grant: [.microphone])
        let speech = FakeGuideSpeech()
        let session = makeSession(permissions: permissions, speech: speech)
        session.open()
        await session.toggleListening()
        #expect(session.phase == .failed)
        #expect(session.errorMessage?.contains("Speech Recognition") == true)
        #expect(permissions.requests == [.microphone, .speech])
        #expect(speech.startCalls == 0)
    }

    @Test func missingScreenPermissionRequestsItAndExplains() async throws {
        let permissions = FakeGuidePermissions(.init(screen: false, microphone: true, speech: true, accessibility: false))
        let capturer = FakeGuideCapturer(), model = FakeGuideModel()
        let session = makeSession(permissions: permissions, capturer: capturer, model: model)
        session.open()
        session.question = "Where is dark mode?"
        session.submitText()
        try await waitFor(session.phase == .failed)
        #expect(permissions.requests == [.screen])
        #expect(capturer.calls == 0 && model.calls == 0)
        #expect(session.errorMessage?.contains("Screen Recording") == true)
    }

    @Test func noModelRunningExplainsBeforeCapturing() async throws {
        let capturer = FakeGuideCapturer()
        let session = makeSession(capturer: capturer)
        session.targetProvider = { nil }
        session.open()
        session.question = "What is this?"
        session.submitText()
        try await waitFor(session.phase == .failed)
        #expect(session.errorMessage?.contains("No model is running") == true)
        #expect(capturer.calls == 0)
    }

    @Test func emptyOrFailedVoiceRequestsRecoverCleanly() async throws {
        let permissions = FakeGuidePermissions()
        let speech = FakeGuideSpeech()
        speech.transcript = "   "
        let session = makeSession(permissions: permissions, speech: speech)
        session.open()
        await session.toggleListening()
        await session.toggleListening()
        try await waitFor(session.phase == .idle)
        #expect(session.errorMessage?.contains("didn’t catch that") == true)
        #expect(session.reply == nil)

        speech.startError = GuideSpeechError.unsupportedLocale("xx-XX")
        await session.toggleListening()
        try await waitFor(session.phase == .failed)
        #expect(session.errorMessage?.contains("xx-XX") == true)
    }

    @Test func stoppingCancelsGenerationAndSpeech() async throws {
        let speaker = FakeGuideSpeaker()
        let model = FakeGuideModel()
        model.delay = .seconds(30)
        let started = Mutex(false)
        model.hasStarted = { started.withLock { $0 = true } }
        let session = makeSession(speaker: speaker, model: model)
        session.open()
        session.question = "Where is dark mode?"
        session.submitText()
        try await waitFor(started.withLock { $0 })
        #expect(session.phase == .thinking)
        session.stop()
        #expect(session.phase == .idle)
        #expect(speaker.stops >= 1)
        try await Task.sleep(for: .milliseconds(80))
        #expect(session.reply == nil)
        // A finished answer stays across Stop, which silences speech.
        model.delay = nil
        session.question = "Again?"
        session.submitText()
        try await waitFor(session.phase == .answered)
        let stops = speaker.stops
        session.stop()
        #expect(session.phase == .answered)
        #expect(speaker.stops > stops)
        #expect(session.reply != nil)
    }

    @Test func closingWhileListeningCancelsTheMicrophone() async throws {
        let speech = FakeGuideSpeech()
        let session = makeSession(speech: speech)
        session.open()
        await session.toggleListening()
        #expect(session.phase == .listening)
        session.close()
        #expect(!session.isVisible)
        #expect(speech.cancelCalls >= 1)
        #expect(session.phase == .idle)
        #expect(session.annotations.isEmpty)
    }

    @Test func serverErrorsSurfaceInTheOverlay() async throws {
        let model = FakeGuideModel()
        model.result = .failure(GuideClient.Failure(errorDescription: "model is busy"))
        let session = makeSession(model: model)
        session.open()
        session.question = "What is this?"
        session.submitText()
        try await waitFor(session.phase == .failed)
        #expect(session.errorMessage == "model is busy")
        #expect(session.reply == nil)
    }

    @Test func annotationsDecodeAndClamp() throws {
        let body: [String: Any] = [
            "answer": "  Look here.  ",
            "annotations": [
                ["kind": "point", "x": 1.4, "y": -0.2, "label": "Here"],
                ["kind": "box", "x": 0.1, "y": 0.2, "width": 0.0, "height": 0.3],
                ["kind": "box", "x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4, "label": "Box"],
                ["type": "arrow", "x": 0.2, "y": 0.3, "to_x": 0.8, "to_y": 0.9, "label": "Go"],
                ["kind": "note", "x": 0.5, "y": 0.6, "text": "  A note  "],
                ["kind": "note", "x": 0.5, "y": 0.6, "text": " "],
                ["kind": "sparkle", "x": 0.5, "y": 0.6],
            ],
        ]
        let reply = try #require(GuideReply.decode(from: body))
        #expect(reply.answer == "Look here.")
        #expect(reply.annotations == [
            .point(x: 1, y: 0, label: "Here"),
            .box(x: 0.1, y: 0.2, width: 0.3, height: 0.4, label: "Box"),
            .arrow(x: 0.2, y: 0.3, toX: 0.8, toY: 0.9, label: "Go"),
            .note(x: 0.5, y: 0.6, text: "A note"),
        ])
        #expect(GuideReply.decode(from: ["answer": "  "]) == nil)
        #expect(GuideReply.decode(json: "```json\n{\"answer\":\"Hi\",\"actions\":[{\"kind\":\"point\",\"x\":0.2,\"y\":0.3}]}\n```")?.annotations.count == 1)
        #expect(GuideReply.decode(json: "No JSON here") == nil)
        let rect = GuideAnnotation.rect(x: 0.25, y: 0.5, width: 0.5, height: 0.25, in: CGSize(width: 800, height: 400))
        #expect(rect == CGRect(x: 200, y: 200, width: 400, height: 100))
    }

    @Test func clientBuildsVisionToolRequestAndParsesReplies() throws {
        let capture = GuideCapture(screen: screen, image: Data([0xff, 0xd8, 0xff, 0xd9]),
                                   pixelSize: screen.pixelSize, duration: 5)
        let context = GuideContext(application: "Notes", window: "Ideas", summary: "Button \"Dark Mode\"",
                                   elementCount: 1, accessible: true, duration: 2)
        let body = try JSONSerialization.jsonObject(with: GuideClient.requestBody(
            question: "How do I turn on dark mode?", capture: capture, context: context, target: target)) as? [String: Any]
        let messages = try #require(body?["messages"] as? [[String: Any]])
        #expect(messages.count == 2)
        let user = try #require(messages[1]["content"] as? [[String: Any]])
        #expect(user.map { $0["type"] as? String } == ["text", "image_url"])
        let text = try #require(user[0]["text"] as? String)
        #expect(text.contains("How do I turn on dark mode?") && text.contains("Button \"Dark Mode\"") && text.contains("Notes"))
        let imageURL = try #require((user[1]["image_url"] as? [String: Any])?["url"] as? String)
        #expect(imageURL == "data:image/jpeg;base64,/9j/2Q==")
        let tools = try #require(body?["tools"] as? [[String: Any]])
        #expect((tools.first?["function"] as? [String: Any])?["name"] as? String == "show_guidance")
        #expect((body?["tool_choice"] as? [String: Any])?["type"] as? String == "function")
        #expect(body?["reasoning_effort"] as? String == "high")

        var blind = target
        blind = ChatTarget(url: target.url, model: target.model, acceptsImages: false, effort: "")
        let blindBody = try JSONSerialization.jsonObject(with: GuideClient.requestBody(
            question: "Where?", capture: capture, context: context, target: blind)) as? [String: Any]
        let blindMessages = try #require(blindBody?["messages"] as? [[String: Any]])
        let blindText = try #require(blindMessages[1]["content"] as? String)
        #expect(blindText.contains("does not accept images") == false && blindText.contains("Accessibility context"))
        #expect(try #require(blindMessages[0]["content"] as? String).contains("does not accept images"))
        #expect(blindBody?["reasoning_effort"] == nil)

        func response(_ message: [String: Any]) throws -> GuideReply {
            let data = try JSONSerialization.data(withJSONObject: ["choices": [["message": message]]])
            return try GuideClient.reply(from: data)
        }
        let arguments = try JSONSerialization.data(withJSONObject: [
            "answer": "Click it.", "annotations": [["kind": "point", "x": 0.5, "y": 0.5]],
        ])
        let toolCall = try response(["tool_calls": [["type": "function", "function": [
            "name": "show_guidance", "arguments": String(decoding: arguments, as: UTF8.self),
        ]]]])
        #expect(toolCall == GuideReply(answer: "Click it.", annotations: [.point(x: 0.5, y: 0.5, label: nil)]))
        let jsonContent = try response(["content": "```json\n{\"answer\":\"JSON answer\",\"annotations\":[]}\n```"])
        #expect(jsonContent.answer == "JSON answer" && jsonContent.annotations.isEmpty)
        let prose = try response(["content": "This is plain advice."])
        #expect(prose == GuideReply(answer: "This is plain advice.", annotations: []))
        #expect(throws: GuideClient.Failure.self) {
            _ = try response(["content": "  "])
        }
    }

    @Test func clientPostsToChatCompletionsAndSurfacesErrors() async throws {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [GuideProtocol.self]
        let session = URLSession(configuration: configuration)
        defer { session.invalidateAndCancel() }
        let url = URL(string: "http://guide.invalid")!
        let target = ChatTarget(url: url, model: "a/model", acceptsImages: true, effort: "", apiKey: "secret")
        let endpoint = url.appending(path: "v1/chat/completions")
        let capture = GuideCapture(screen: screen, image: Data([0xff, 0xd8]), pixelSize: screen.pixelSize, duration: 1)
        let context = GuideContext.unavailable
        let arguments = #"{"answer":"Click it.","annotations":[{"kind":"box","x":0.1,"y":0.2,"width":0.3,"height":0.1}]}"#
        let success = try JSONSerialization.data(withJSONObject: ["choices": [["message": [
            "tool_calls": [["type": "function", "function": ["name": "show_guidance", "arguments": arguments]]],
        ]]]])
        GuideProtocol.responses.withLock { $0[endpoint.absoluteString] = (200, success) }
        defer { _ = GuideProtocol.responses.withLock { $0.removeValue(forKey: endpoint.absoluteString) } }
        let reply = try await GuideClient(session: session).guide(question: "Where?", capture: capture, context: context, target: target)
        #expect(reply.answer == "Click it.")
        #expect(reply.annotations == [.box(x: 0.1, y: 0.2, width: 0.3, height: 0.1, label: nil)])
        let request = try #require(GuideProtocol.lastRequest.withLock { $0 })
        #expect(request.url == endpoint)
        #expect(request.value(forHTTPHeaderField: "Authorization") == "Bearer secret")
        #expect(request.value(forHTTPHeaderField: "Content-Type") == "application/json")

        let error = try JSONSerialization.data(withJSONObject: ["error": ["message": "model is busy"]])
        GuideProtocol.responses.withLock { $0[endpoint.absoluteString] = (503, error) }
        do {
            _ = try await GuideClient(session: session).guide(question: "Where?", capture: capture, context: context, target: target)
            Issue.record("expected the server error")
        } catch {
            #expect(error.localizedDescription == "model is busy")
        }
    }

    @Test func appStateOwnsGuideAndClosesItOnQuit() {
        let (state, folder) = AppState.forTests()
        defer { try? FileManager.default.removeItem(at: folder) }
        state.guide.open()
        #expect(state.guide.isVisible)
        state.quit()
        #expect(!state.guide.isVisible)
    }

    @Test func latencySummaryFormatsMillisecondsAndSeconds() {
        let latency = GuideLatency(capture: 120, context: 40, model: 1800, total: 1960)
        #expect(latency.summary == "Screen 120 ms · Context 40 ms · Model 1.8 s · Total 2.0 s")
    }

    @Test func guideViewDrawsAnsweredAndListeningStates() async throws {
        let session = makeSession()
        session.open()
        session.question = "How do I turn on dark mode?"
        session.submitText()
        try await waitFor(session.phase == .answered)
        await Snapshot.save("guide-answered", size: CGSize(width: 640, height: 300), GuideView(session: session))
        session.close()
        session.open()
        await session.toggleListening()
        session.question = ""
        await Snapshot.save("guide-listening", size: CGSize(width: 640, height: 260), GuideView(session: session))
        let annotations: [GuideAnnotation] = [
            .box(x: 0.12, y: 0.18, width: 0.28, height: 0.14, label: "Dark Mode"),
            .point(x: 0.62, y: 0.42, label: "Click here"),
            .arrow(x: 0.42, y: 0.72, toX: 0.56, toY: 0.50, label: "Or drag this"),
            .note(x: 0.68, y: 0.12, text: "Settings stays open"),
        ]
        await Snapshot.save("guide-annotations", size: CGSize(width: 800, height: 450), ZStack {
            Color.gray.opacity(0.35)
            GuideAnnotationCanvas(annotations: annotations)
        })
    }
}

private final class GuideProtocol: URLProtocol, @unchecked Sendable {
    static let responses = Mutex<[String: (Int, Data)]>([:])
    static let lastRequest = Mutex<URLRequest?>(nil)

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let url = request.url else { return }
        Self.lastRequest.withLock { $0 = request }
        guard let (status, data) = Self.responses.withLock({ $0[url.absoluteString] }),
              let response = HTTPURLResponse(url: url, statusCode: status, httpVersion: "HTTP/1.1", headerFields: nil)
        else {
            client?.urlProtocol(self, didFailWithError: URLError(.unsupportedURL))
            return
        }
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: data)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
