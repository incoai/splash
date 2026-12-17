import AppKit
import Foundation
import Observation
import SwiftUI
import UniformTypeIdentifiers

/// One transcription request's result: the transcript, its words when timed, and anything the
/// server says about the alignment.
struct TranscriptionResult: Equatable, Sendable {
    struct Word: Decodable, Equatable, Sendable {
        let word: String
        let start: Double
        let end: Double
    }

    struct Segment: Decodable, Equatable, Sendable {
        let id: Int?
        let start: Double
        let end: Double
        let text: String
    }

    let text: String
    let duration: Double?
    let words: [Word]
    let segments: [Segment]
    let warning: String?
}

/// What the Transcription screen holds and sends to the audio server: the picked file, the
/// transcription and forced-alignment options, and the last result.
@MainActor
@Observable
final class TranscriptionStore {
    enum SubtitleFormat: String {
        case srt, vtt

        var title: String { self == .srt ? "SRT" : "VTT" }
    }

    struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    static let languages: [(code: String, name: String)] = [
        ("ar", "Arabic"), ("de", "German"), ("el", "Greek"), ("en", "English"),
        ("es", "Spanish"), ("fr", "French"), ("it", "Italian"), ("ja", "Japanese"),
        ("ko", "Korean"), ("nl", "Dutch"), ("pl", "Polish"), ("pt", "Portuguese"),
        ("vi", "Vietnamese"), ("zh", "Chinese"),
    ]

    var file: URL?
    /// One of the 14 language codes, or empty for automatic language detection.
    var language = ""
    var transcriptMode = "verbatim"
    var wordTimestamps = true
    /// An existing transcript to force-align instead of decoding the audio.
    var alignText = ""
    private(set) var result: TranscriptionResult?
    private(set) var error: String?
    private(set) var isTranscribing = false
    private(set) var saving: SubtitleFormat?

    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var saveTask: Task<Void, Never>?
    @ObservationIgnored private var requestID = UUID()

    var canTranscribe: Bool { file != nil && !isTranscribing && saving == nil }

    /// Picks `url` as the audio to transcribe, replacing the last file and its result.
    func choose(_ url: URL) {
        cancel()
        file = url
        result = nil
        error = nil
    }

    /// Clears the file, the forced transcript and the result.
    func reset() {
        cancel()
        file = nil
        alignText = ""
        result = nil
        error = nil
    }

    /// Stops the transcription or subtitle export under way.
    func cancel() {
        requestID = UUID()
        task?.cancel()
        task = nil
        saveTask?.cancel()
        saveTask = nil
        isTranscribing = false
        saving = nil
    }

    /// Transcribes the picked file with the running audio server's options and response at its
    /// `/v1/audio/transcriptions` endpoint.
    func transcribe(server: ServeSettings) {
        guard let file, canTranscribe else { return }
        let fields = Self.fields(language: language, transcriptMode: transcriptMode,
                                  wordTimestamps: wordTimestamps, alignText: alignText,
                                  format: "verbose_json")
        let data: Data
        do {
            data = try Data(contentsOf: file)
        } catch {
            self.error = "Couldn’t read \(file.lastPathComponent): \(error.localizedDescription)"
            return
        }
        let request: URLRequest
        do {
            request = try Self.makeRequest(server: server, fileName: file.lastPathComponent, data: data, fields: fields)
        } catch {
            self.error = error.localizedDescription
            return
        }
        let id = UUID()
        requestID = id
        self.error = nil
        result = nil
        isTranscribing = true
        task = Task { @MainActor [weak self] in
            do {
                let (responseData, response) = try await URLSession.shared.data(for: request)
                try Task.checkCancellation()
                guard let http = response as? HTTPURLResponse else {
                    throw Failure(message: "The server gave no response.")
                }
                guard http.statusCode == 200 else {
                    throw Failure(message: Self.errorMessage(from: responseData, status: http.statusCode))
                }
                let decoded = try Self.response(from: responseData)
                guard let self, self.requestID == id else { return }
                self.result = decoded
            } catch {
                guard let self, self.requestID == id else { return }
                if Task.isCancelled || (error as? URLError)?.code == .cancelled { return }
                self.error = Self.message(for: error)
            }
            guard let self, self.requestID == id else { return }
            self.isTranscribing = false
            self.task = nil
        }
    }

    /// Fetches subtitles in `format` from the server and asks where to save them.
    func export(_ format: SubtitleFormat, server: ServeSettings) {
        guard let file, saving == nil, !isTranscribing else { return }
        let fields = Self.fields(language: language, transcriptMode: transcriptMode,
                                  wordTimestamps: true, alignText: alignText,
                                  format: format.rawValue)
        let data: Data
        do {
            data = try Data(contentsOf: file)
        } catch {
            self.error = "Couldn’t read \(file.lastPathComponent): \(error.localizedDescription)"
            return
        }
        let request: URLRequest
        do {
            request = try Self.makeRequest(server: server, fileName: file.lastPathComponent, data: data, fields: fields)
        } catch {
            self.error = error.localizedDescription
            return
        }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = file.deletingPathExtension().lastPathComponent + "." + format.rawValue
        if let type = UTType(filenameExtension: format.rawValue) {
            panel.allowedContentTypes = [type]
        }
        guard panel.runModal() == .OK, let destination = panel.url else { return }
        error = nil
        saving = format
        let id = UUID()
        requestID = id
        saveTask = Task { @MainActor [weak self] in
            do {
                let (responseData, response) = try await URLSession.shared.data(for: request)
                try Task.checkCancellation()
                guard let http = response as? HTTPURLResponse else {
                    throw Failure(message: "The server gave no response.")
                }
                guard http.statusCode == 200 else {
                    throw Failure(message: Self.errorMessage(from: responseData, status: http.statusCode))
                }
                try responseData.write(to: destination, options: .atomic)
            } catch {
                guard let self, self.requestID == id else { return }
                if Task.isCancelled || (error as? URLError)?.code == .cancelled { return }
                self.error = Self.message(for: error)
            }
            guard let self, self.requestID == id else { return }
            self.saving = nil
            self.saveTask = nil
        }
    }

    // MARK: Request and response

    /// The multipart fields of a transcription request.
    static func fields(language: String, transcriptMode: String, wordTimestamps: Bool,
                       alignText: String, format: String) -> [(String, String)] {
        var fields = [("transcript_mode", transcriptMode), ("response_format", format)]
        if !language.isEmpty { fields.append(("language", language)) }
        if wordTimestamps {
            fields.append(("timestamp_granularities[]", "word"))
        }
        let text = alignText.trimmingCharacters(in: .whitespacesAndNewlines)
        if !text.isEmpty {
            fields.append(("text", text))
        }
        return fields
    }

    /// A multipart request to the server's `/v1/audio/transcriptions`, carrying the API key the
    /// server asks for.
    static func makeRequest(server: ServeSettings, fileName: String, data: Data,
                            fields: [(String, String)]) throws -> URLRequest {
        let boundary = "----SplashTranscription\(UUID().uuidString)"
        var body = Data()
        func append(_ string: String) { body.append(Data(string.utf8)) }
        for (name, value) in fields {
            append("--\(boundary)\r\n")
            append("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n")
            append(value)
            append("\r\n")
        }
        let safeName = fileName.replacingOccurrences(of: "\"", with: "_")
            .replacingOccurrences(of: "\r", with: "_").replacingOccurrences(of: "\n", with: "_")
        append("--\(boundary)\r\n")
        append("Content-Disposition: form-data; name=\"file\"; filename=\"\(safeName)\"\r\n")
        append("Content-Type: \(mimeType(for: fileName))\r\n\r\n")
        body.append(data)
        append("\r\n--\(boundary)--\r\n")
        var request = server.request("v1/audio/transcriptions")
        request.httpMethod = "POST"
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        request.httpBody = body
        request.timeoutInterval = 600
        return request
    }

    private static func mimeType(for fileName: String) -> String {
        switch URL(filePath: fileName).pathExtension.lowercased() {
        case "wav", "wave": "audio/wav"
        case "mp3": "audio/mpeg"
        case "m4a", "mp4": "audio/mp4"
        case "flac": "audio/flac"
        case "aiff", "aif": "audio/aiff"
        case "caf": "audio/x-caf"
        case "ogg": "audio/ogg"
        default: "application/octet-stream"
        }
    }

    private struct Response: Decodable {
        struct Word: Decodable {
            let word: String
            let start: Double
            let end: Double
        }

        struct Segment: Decodable {
            let id: Int?
            let start: Double
            let end: Double
            let text: String
        }

        let text: String
        let duration: Double?
        let words: [Word]?
        let segments: [Segment]?
        let alignmentError: String?

        enum CodingKeys: String, CodingKey {
            case text, duration, words, segments
            case alignmentError = "alignment_error"
        }
    }

    static func response(from data: Data) throws -> TranscriptionResult {
        let decoded = try JSONDecoder().decode(Response.self, from: data)
        return TranscriptionResult(
            text: decoded.text,
            duration: decoded.duration,
            words: (decoded.words ?? []).map { .init(word: $0.word, start: $0.start, end: $0.end) },
            segments: (decoded.segments ?? []).map { .init(id: $0.id, start: $0.start, end: $0.end, text: $0.text) },
            warning: decoded.alignmentError
        )
    }

    /// The server's error message from an OpenAI-shaped error body, or a plain response's text.
    static func errorMessage(from data: Data, status: Int) -> String {
        struct ErrorBody: Decodable {
            struct Detail: Decodable { let message: String }
            let error: Detail
        }
        if let body = try? JSONDecoder().decode(ErrorBody.self, from: data), !body.error.message.isEmpty {
            return body.error.message
        }
        if let text = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines),
           !text.isEmpty, text.count <= 500 {
            return text
        }
        return "The server returned HTTP \(status)."
    }

    private static func message(for error: Error) -> String {
        if let failure = error as? Failure { return failure.message }
        if let urlError = error as? URLError {
            switch urlError.code {
            case .cannotConnectToHost, .networkConnectionLost, .notConnectedToInternet,
                 .timedOut, .cannotFindHost:
                return "Couldn’t reach Splash’s server. Make sure the model is running."
            default: break
            }
        }
        return error.localizedDescription
    }
}

/// The Transcription screen the window's switch opens for an audio model: pick an audio file,
/// choose its language, transcript mode, word timestamps or an existing transcript to align, and
/// read or export the transcript.
struct TranscriptionScreen: View {
    @Environment(AppState.self) private var state
    @State private var picking = false

    private static let column: CGFloat = 640

    var body: some View {
        @Bindable var transcription = state.transcription
        GroupedPage(column: Self.column) {
            if isReady {
                header
                audioSection(transcription: transcription)
                actionSection(transcription: transcription)
                if let result = transcription.result {
                    resultSection(result)
                }
            } else {
                waitingSection
            }
        }
        .fileImporter(isPresented: $picking, allowedContentTypes: [.audio], allowsMultipleSelection: false) { result in
            if case .success(let urls) = result, let url = urls.first {
                transcription.choose(url)
            }
        }
    }

    private var isReady: Bool {
        state.server.phase == .ready && state.audioMode
    }

    @ViewBuilder private var header: some View {
        GroupedSection {
            LabeledContent("Model") {
                Text(state.server.model.map(state.displayName(of:)) ?? "")
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
        } header: {
            SectionTitle(text: "Transcription")
        }
    }

    @ViewBuilder private var waitingSection: some View {
        let server = state.server
        GroupedSection {
            VStack(alignment: .leading, spacing: 10) {
                switch server.phase {
                case .starting:
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small)
                        Text("Starting the model…")
                    }
                case .stopping:
                    Text("Stopping the model…").foregroundStyle(.secondary)
                case .failed(let message):
                    Label(message, systemImage: "exclamationmark.triangle.fill")
                        .symbolRenderingMode(.multicolor)
                        .textSelection(.enabled)
                default:
                    Text("Start the model on the Server screen to transcribe audio.")
                        .foregroundStyle(.secondary)
                }
                if let model = state.selection, state.family(of: model).isAudio {
                    let failed: Bool = if case .failed = server.phase { true } else { false }
                    Button(failed ? "Try Again" : "Start \(state.displayName(of: model))") {
                        state.start(model)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(!state.canStart(model))
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        } header: {
            SectionTitle(text: "Transcription")
        } footer: {
            Text("Audio files are transcribed locally by the model running on this Mac.")
        }
    }

    @ViewBuilder private func audioSection(transcription: TranscriptionStore) -> some View {
        @Bindable var transcription = transcription
        GroupedSection {
            LabeledContent("Audio file") {
                HStack(spacing: 8) {
                    Text(transcription.file?.lastPathComponent ?? "No file chosen")
                        .foregroundStyle(transcription.file == nil ? .secondary : .primary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .help(transcription.file?.path ?? "")
                    Button("Choose…") { picking = true }
                        .controlSize(.small)
                }
            }
            LabeledContent("Language") {
                Picker("Language", selection: $transcription.language) {
                    Text("Auto-detect").tag("")
                    ForEach(TranscriptionStore.languages, id: \.code) { language in
                        Text(language.name).tag(language.code)
                    }
                }
                .labelsHidden()
                .pickerStyle(.menu)
            }
            LabeledContent("Transcript mode") {
                Picker("Transcript mode", selection: $transcription.transcriptMode) {
                    Text("Verbatim").tag("verbatim")
                    Text("Clean").tag("clean")
                }
                .labelsHidden()
                .pickerStyle(.menu)
            }
            Toggle("Word timestamps", isOn: $transcription.wordTimestamps)
            VStack(alignment: .leading, spacing: 6) {
                Text("Align to a transcript (optional)")
                    .font(.callout)
                TextEditor(text: $transcription.alignText)
                    .font(.body)
                    .frame(height: 64)
                    .scrollContentBackground(.hidden)
                    .padding(6)
                    .background(.quaternary.opacity(0.5), in: .rect(cornerRadius: 8))
                    .overlay(alignment: .topLeading) {
                        if transcription.alignText.isEmpty {
                            Text("Paste a transcript to force-align it to the audio")
                                .font(.body)
                                .foregroundStyle(.tertiary)
                                .padding(.horizontal, 11)
                                .padding(.vertical, 10)
                                .allowsHitTesting(false)
                        }
                    }
                    .help("Instead of decoding the audio, time this transcript with the model’s alignment heads.")
            }
        } header: {
            SectionTitle(text: "Audio and Options")
        } footer: {
            Text("Supports WAV, MP3, M4A, FLAC, AIFF, CAF and other audio formats. Recordings longer than 35 seconds are split automatically.")
        }
    }

    @ViewBuilder private func actionSection(transcription: TranscriptionStore) -> some View {
        GroupedSection {
            HStack(spacing: 10) {
                if let error = transcription.error {
                    Label(error, systemImage: "exclamationmark.triangle.fill")
                        .symbolRenderingMode(.multicolor)
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }
                Spacer(minLength: 12)
                if transcription.isTranscribing {
                    ProgressView().controlSize(.small)
                    Text("Transcribing…").foregroundStyle(.secondary)
                    Button("Cancel") { transcription.cancel() }
                } else {
                    Button("Transcribe") { transcription.transcribe(server: state.server.settings) }
                        .buttonStyle(.borderedProminent)
                        .disabled(!transcription.canTranscribe)
                }
            }
            .frame(maxWidth: .infinity)
        }
    }

    @ViewBuilder private func resultSection(_ result: TranscriptionResult) -> some View {
        GroupedSection {
            VStack(alignment: .leading, spacing: 10) {
                Text(result.text)
                    .font(.body)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                HStack(spacing: 8) {
                    Button("Copy Text") { NSPasteboard.put(result.text) }
                        .buttonStyle(.hover)
                        .foregroundStyle(.tint)
                    Spacer(minLength: 12)
                    if let saving = state.transcription.saving {
                        ProgressView().controlSize(.small)
                        Text("Saving \(saving.title)…").font(.callout).foregroundStyle(.secondary)
                    } else {
                        Button("Save SRT…") { state.transcription.export(.srt, server: state.server.settings) }
                            .disabled(state.transcription.isTranscribing)
                        Button("Save VTT…") { state.transcription.export(.vtt, server: state.server.settings) }
                            .disabled(state.transcription.isTranscribing)
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
        } header: {
            HStack(alignment: .firstTextBaseline) {
                SectionTitle(text: "Transcript")
                Spacer()
                if let duration = result.duration {
                    Text("\(duration.formatted(.number.precision(.fractionLength(2))))s")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                }
            }
        } footer: {
            if let warning = result.warning {
                Label(warning, systemImage: "exclamationmark.triangle.fill")
                    .symbolRenderingMode(.multicolor)
            }
        }
        if !result.words.isEmpty {
            GroupedSection {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 0) {
                        ForEach(Array(result.words.enumerated()), id: \.offset) { _, word in
                            HStack(alignment: .firstTextBaseline) {
                                Text(word.word)
                                    .textSelection(.enabled)
                                Spacer(minLength: 16)
                                Text(String(format: "%.2f – %.2f", word.start, word.end))
                                    .font(.callout)
                                    .monospacedDigit()
                                    .foregroundStyle(.secondary)
                            }
                            .padding(.vertical, 3)
                        }
                    }
                }
                .frame(height: min(CGFloat(result.words.count) * 24 + 4, 220))
            } header: {
                HStack(alignment: .firstTextBaseline) {
                    SectionTitle(text: "Word Timestamps")
                    Spacer()
                    Text("\(result.words.count) \(result.words.count == 1 ? "word" : "words")")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
            }
        }
    }
}
