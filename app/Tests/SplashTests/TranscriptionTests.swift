import Foundation
import Testing

@testable import Splash

@MainActor
struct TranscriptionTests {
    @Test func choosingAnotherFileCancelsThePreviousTranscription() throws {
        let file = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".wav")
        try Data("audio".utf8).write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }
        let store = TranscriptionStore()
        store.choose(file)
        store.transcribe(server: ServeSettings(values: ["--port": "8123"]))
        #expect(store.isTranscribing)
        let replacement = file.deletingLastPathComponent().appending(path: "replacement.wav")
        store.choose(replacement)
        #expect(!store.isTranscribing)
        #expect(store.file == replacement)
        #expect(store.result == nil)
        #expect(store.canTranscribe)
    }

    @Test func requestCarriesOptionsAudioAndKey() throws {
        var server = ServeSettings(values: ["--port": "8123"])
        server.apiKey = "secret"
        let fields = TranscriptionStore.fields(language: "en", transcriptMode: "clean",
                                               wordTimestamps: true, alignText: "hello world",
                                               format: "verbose_json")
        let request = try TranscriptionStore.makeRequest(
            server: server, fileName: "clip.wav", data: Data("audio".utf8), fields: fields
        )
        #expect(request.httpMethod == "POST")
        #expect(request.url?.absoluteString == "http://127.0.0.1:8123/v1/audio/transcriptions")
        #expect(request.value(forHTTPHeaderField: "Authorization") == "Bearer secret")
        let type = try #require(request.value(forHTTPHeaderField: "Content-Type"))
        #expect(type.hasPrefix("multipart/form-data; boundary=----SplashTranscription"))
        let body = String(decoding: try #require(request.httpBody), as: UTF8.self)
        #expect(body.contains("name=\"transcript_mode\"\r\n\r\nclean\r\n"))
        #expect(body.contains("name=\"language\"\r\n\r\nen\r\n"))
        #expect(body.contains("name=\"response_format\"\r\n\r\nverbose_json\r\n"))
        #expect(body.contains("name=\"timestamp_granularities[]\"\r\n\r\nword\r\n"))
        #expect(body.contains("name=\"text\"\r\n\r\nhello world\r\n"))
        #expect(body.contains("name=\"file\"; filename=\"clip.wav\"\r\n"))
        #expect(body.contains("Content-Type: audio/wav\r\n\r\naudio\r\n"))
    }

    @Test func requestLeavesOutEmptyOptions() {
        let fields = TranscriptionStore.fields(language: "", transcriptMode: "verbatim",
                                               wordTimestamps: false, alignText: "  \n",
                                               format: "json")
        #expect(fields.map(\.0) == ["transcript_mode", "response_format"])
        #expect(fields.map(\.1) == ["verbatim", "json"])
    }

    @Test func responseDecodesTextWordsAndSubtitles() throws {
        let data = Data("""
        {"task":"transcribe","language":"en","duration":1.25,"text":"hello world",
         "words":[{"word":"hello","start":0.1,"end":0.5},{"word":"world","start":0.5,"end":1.0}],
         "segments":[{"id":0,"start":0.1,"end":1.0,"text":"hello world"}],
         "alignment_error":"note"}
        """.utf8)
        let result = try TranscriptionStore.response(from: data)
        #expect(result.text == "hello world")
        #expect(result.duration == 1.25)
        #expect(result.words == [.init(word: "hello", start: 0.1, end: 0.5),
                                .init(word: "world", start: 0.5, end: 1.0)])
        #expect(result.segments == [.init(id: 0, start: 0.1, end: 1.0, text: "hello world")])
        #expect(result.warning == "note")
    }

    @Test func serverErrorsAreShownAsTheirMessage() {
        let body = Data(#"{"error":{"message":"unsupported language 'xx'","type":"invalid_request_error"}}"#.utf8)
        #expect(TranscriptionStore.errorMessage(from: body, status: 400) == "unsupported language 'xx'")
        #expect(TranscriptionStore.errorMessage(from: Data("plain failure".utf8), status: 500) == "plain failure")
        #expect(TranscriptionStore.errorMessage(from: Data(), status: 503) == "The server returned HTTP 503.")
    }

    @Test func audioLimitsDecodeWithoutImageFields() throws {
        let limits = try JSONDecoder().decode(
            Server.Limits.self,
            from: Data(#"{"request_bytes":134217728,"audio_seconds":35}"#.utf8)
        )
        #expect(limits.request_bytes == 134_217_728)
        #expect(limits.audio_seconds == 35)
        #expect(limits.images == nil)
        #expect(limits.pdf_pages == nil)
    }

    @Test func audioFamilyDecodesAndOffersOnlyAudioOptions() async throws {
        let allowed: Set<String> = ["--port", "--host", "--allowed-host", "--allowed-origin",
                                    "--api-key", "--served-model-name", "--max-request-size"]
        let unusable = LaunchOption.all.map(\.flag).filter { !allowed.contains($0) }
        let familyData = try JSONSerialization.data(withJSONObject: ["unusable": unusable, "audio": true])
        let family = try JSONDecoder().decode(ModelFamily.self, from: familyData)
        #expect(family.isAudio)
        #expect(!ModelFamily(unusable: []).isAudio)
        #expect(Set(LaunchOptions.options(.network, for: family).map(\.flag)) == ["--port", "--host", "--allowed-host", "--allowed-origin", "--api-key"])
        #expect(LaunchOptions.options(.main, for: family).isEmpty)
        #expect(LaunchOptions.options(.api, for: family).map(\.flag) == ["--served-model-name"])

        let fake = try FakeRuntime("splash-audio-family", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let runtime = Runtime(root: fake.root)
        let model = "nativ-community/cohere-transcribe-2.0-4bit"
        try fake.install(model, family: "Cohere-Transcribe-2.0")
        try #"print('{"Cohere-Transcribe-2.0": {"audio": true, "unusable": ["--max-context", "--api-key"]}}')"#
            .write(to: runtime.root.appending(path: "install/families.py"), atomically: true, encoding: .utf8)
        let state = fake.state()
        defer { state.quit() }
        await state.launch()
        #expect(state.installed.map(\.id) == [model])
        #expect(state.audioMode)
        #expect(state.audioModel == model)
        #expect(state.family(of: model).isAudio)
    }

    @Test func mainViewShowsTheTranscriptionScreenForAnAudioModel() async throws {
        let fake = try FakeRuntime("splash-audio-screen", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let runtime = Runtime(root: fake.root)
        let model = "nativ-community/cohere-transcribe-2.0-4bit"
        try fake.install(model, family: "Cohere-Transcribe-2.0")
        try #"print('{"Cohere-Transcribe-2.0": {"audio": true, "unusable": ["--max-context"]}}')"#
            .write(to: runtime.root.appending(path: "install/families.py"), atomically: true, encoding: .utf8)
        let state = fake.state()
        defer { state.quit() }
        await state.launch()
        state.section = .chat
        let window = await Snapshot.window(MainView().environment(state), size: CGSize(width: 1120, height: 780),
                                           appearance: .aqua)
        window.orderOut(nil)
        #expect(state.audioMode)
        #expect(state.transcription.file == nil)
    }
}
