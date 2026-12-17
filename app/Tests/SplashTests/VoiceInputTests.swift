import Foundation
import Testing

@testable import Splash

@MainActor
@Suite(.serialized)
struct VoiceInputTests {
    /// Launch Options offers installed audio-family models for voice input, remembers the pick,
    /// and falls back to the Mac for a model that isn't installed or was removed.
    @Test func voiceInputOffersInstalledAudioModelsAndRemembersTheChoice() async throws {
        let fake = try Self.audioRuntime("splash-voice-pick")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let model = Self.model
        let state = fake.state()
        defer { state.quit() }
        await state.launch()
        #expect(state.voiceModels.map(\.id) == [model])
        #expect(state.voiceInputMode == .localMac)

        state.voiceInput = model
        #expect(state.voiceInputMode == .model(model))
        #expect(state.defaults.string(forKey: Preference.voiceInput) == model)

        let again = AppState(runtime: Runtime(root: fake.root), folders: .init(logs: fake.root, chats: fake.chats),
                             keychain: .forTests(), defaults: state.defaults, shell: { .bare })
        #expect(again.voiceInput == model)

        state.voiceInput = "not-installed/cohere-transcribe-2.0"
        #expect(state.voiceInputMode == .localMac)
        #expect(state.defaults.string(forKey: Preference.voiceInput) == "not-installed/cohere-transcribe-2.0")
    }

    /// Dictating with a local transcription model starts its own transcription server beside the
    /// chat model, sends the multipart audio request to it, and returns the transcript.
    @Test func localModelDictationStartsATranscriptionServerAndReturnsItsText() async throws {
        let fake = try Self.audioRuntime("splash-voice-dictation")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let model = Self.model
        let state = fake.state()
        defer {
            state.quit()
            try? FileManager.default.removeItem(at: fake.root)
        }
        await state.launch()
        state.voiceInput = model
        #expect(state.voiceInputMode == .model(model))

        let clip = fake.root.appending(path: "dictation.caf")
        try Data("fake audio clip".utf8).write(to: clip)
        let text = try await state.transcribeDictation(clip, with: model)
        #expect(text == "hello from \(model)")
        #expect(state.voiceServer.phase == .ready && state.voiceServer.model == model)

        let body = String(decoding: try Data(contentsOf: fake.root.appending(path: "dictation-request.bin")), as: UTF8.self)
        #expect(body.contains("name=\"response_format\"\r\n\r\njson\r\n"))
        #expect(body.contains("name=\"file\"; filename=\"dictation.caf\"\r\n"))
        #expect(body.contains("fake audio clip"))

        // The ready server is reused by the next dictation.
        let firstPort = state.voiceServer.settings.port
        _ = try await state.transcribeDictation(clip, with: model)
        #expect(state.voiceServer.settings.port == firstPort)
    }

    private static let model = "nativ-community/cohere-transcribe-2.0-4bit"

    private static func audioRuntime(_ name: String) throws -> FakeRuntime {
        let fake = try FakeRuntime(name, launcher: "transcription_server")
        let runtime = Runtime(root: fake.root)
        try fake.install(model, family: "Cohere-Transcribe-2.0")
        try #"print('{"Cohere-Transcribe-2.0": {"audio": true, "unusable": ["--max-context", "--api-key"]}}')"#
            .write(to: runtime.root.appending(path: "install/families.py"), atomically: true, encoding: .utf8)
        return fake
    }
}
