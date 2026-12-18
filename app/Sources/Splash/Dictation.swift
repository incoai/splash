@preconcurrency import AVFoundation
import Foundation
import Observation
@preconcurrency import Speech

/// Where the chat composer's microphone gets its words: the Mac's built-in speech recognition,
/// or an installed transcription model such as Cohere Transcribe 2 served locally.
enum VoiceInputMode: Equatable, Sendable {
    case localMac
    case model(String)

    /// The stored ID of the Mac's built-in recognition.
    static let localMacID = "local-mac"

    var id: String {
        switch self {
        case .localMac: Self.localMacID
        case .model(let model): model
        }
    }

    init(id: String) {
        self = id == Self.localMacID ? .localMac : .model(id)
    }
}

/// A message from dictating with a local model, or from one that stopped a dictation.
struct VoiceInputError: LocalizedError, Sendable {
    let message: String
    var errorDescription: String? { message }
}

/// Live dictation for the chat composer. With the Mac's speech recognizer, partial transcripts
/// call `apply` as the user speaks. With a transcription model, the microphone is recorded and
/// the growing clip is re-transcribed while the user speaks, so its text streams in too; when
/// the user stops, the clip is passed to the model's transcription server once more for the
/// final text. Microphone access (and, for the Mac's recognizer, speech recognition) is asked
/// for on first use; errors explain how to enable a permission in System Settings.
@MainActor
@Observable
final class Dictation {
    enum Status: Equatable {
        case idle
        /// Asking for permission or starting the audio engine.
        case requesting
        case listening
        /// Sending a recorded clip to a transcription model.
        case transcribing
    }

    private(set) var status = Status.idle
    /// What went wrong with the last attempt, until the next one starts.
    private(set) var error: String?

    var isActive: Bool { status != .idle }

    @ObservationIgnored private var audioEngine: AVAudioEngine?
    @ObservationIgnored private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    @ObservationIgnored private var recognitionTask: SFSpeechRecognitionTask?
    @ObservationIgnored private var recorded: RecordedAudio?
    @ObservationIgnored private var apply: (@MainActor (String, Bool) -> Void)?
    @ObservationIgnored private var partialTask: Task<Void, Never>?
    @ObservationIgnored private var transcribe: (@MainActor (URL, String) async throws -> String)?
    @ObservationIgnored private var transcribeTask: Task<Void, Never>?
    @ObservationIgnored private var mode: VoiceInputMode?
    @ObservationIgnored private var session = UUID()

    /// Starts listening, or stops if active, calling `apply` with each recognized transcript
    /// and whether it is final: the Mac recognizer reports partials as it hears them, and a
    /// model's recording is re-transcribed while it grows, so its text streams in too.
    /// Stopping a model's recording sends it to `transcribe` once more for the final text;
    /// stopping a Mac session keeps what it has recognized.
    func toggle(mode: VoiceInputMode,
                apply: @escaping @MainActor (String, Bool) -> Void,
                transcribe: @escaping @MainActor (URL, String) async throws -> String) {
        if status == .listening, case .model = self.mode {
            finishRecording()
            return
        }
        if isActive {
            stop()
            return
        }
        self.mode = mode
        self.apply = apply
        self.transcribe = transcribe
        error = nil
        status = .requesting
        let id = UUID()
        session = id
        switch mode {
        case .localMac:
            Task { @MainActor [weak self] in
                let refusal = await Self.macAuthorizationProblem()
                guard let self, self.session == id, self.status == .requesting else { return }
                if let refusal {
                    self.fail(refusal)
                } else {
                    self.beginMac(id)
                }
            }
        case .model(let model):
            Task { @MainActor [weak self] in
                let allowed = await Self.requestMicrophone()
                guard let self, self.session == id, self.status == .requesting else { return }
                if allowed {
                    self.beginRecording(id, model: model)
                } else {
                    self.fail(Self.microphoneProblem)
                }
            }
        }
    }

    /// Stops listening or cancels any transcription under way, ignoring callbacks still in flight.
    func stop() {
        session = UUID()
        transcribeTask?.cancel()
        transcribeTask = nil
        partialTask?.cancel()
        partialTask = nil
        teardownAudio()
        recognitionRequest?.endAudio()
        recognitionRequest = nil
        recognitionTask?.cancel()
        recognitionTask = nil
        recorded = nil
        apply = nil
        transcribe = nil
        mode = nil
        status = .idle
    }

    private func finish() {
        stop()
    }

    private func fail(_ message: String) {
        stop()
        error = message
    }

    private func teardownAudio() {
        if let engine = audioEngine {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
        }
        audioEngine = nil
    }

    // MARK: Mac speech recognition

    private func beginMac(_ id: UUID) {
        let locale = Self.preferredLocale
        guard let recognizer = SFSpeechRecognizer(locale: locale)
            ?? SFSpeechRecognizer(locale: Locale(identifier: "en-US"))
        else {
            fail("Speech recognition isn’t available on this Mac.")
            return
        }
        guard recognizer.isAvailable else {
            fail("Speech recognition is temporarily unavailable. Try again in a moment.")
            return
        }
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        if recognizer.supportsOnDeviceRecognition {
            request.requiresOnDeviceRecognition = true
        }
        let engine = AVAudioEngine()
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            fail("No microphone is available.")
            return
        }
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { @Sendable [weak request] buffer, _ in
            request?.append(buffer)
        }
        engine.prepare()
        do {
            try engine.start()
        } catch {
            input.removeTap(onBus: 0)
            fail("Couldn’t start the microphone: \(error.localizedDescription)")
            return
        }
        audioEngine = engine
        recognitionRequest = request
        recognitionTask = recognizer.recognitionTask(with: request) { @Sendable [weak self] result, error in
            let transcript = result?.bestTranscription.formattedString
            let finished = result?.isFinal ?? false
            let message = error.map(Self.describe)
            Task { @MainActor [weak self] in
                guard let self, self.session == id, self.status == .listening else { return }
                if let transcript { self.apply?(transcript, finished) }
                if finished {
                    self.finish()
                } else if let message {
                    self.fail(message)
                }
            }
        }
        status = .listening
    }

    // MARK: Local transcription model recording

    private func beginRecording(_ id: UUID, model: String) {
        let engine = AVAudioEngine()
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            fail("No microphone is available.")
            return
        }
        let recorded = RecordedAudio()
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { @Sendable buffer, _ in
            recorded.append(buffer)
        }
        engine.prepare()
        do {
            try engine.start()
        } catch {
            input.removeTap(onBus: 0)
            fail("Couldn’t start the microphone: \(error.localizedDescription)")
            return
        }
        audioEngine = engine
        self.recorded = recorded
        mode = .model(model)
        status = .listening
        startPartialTranscription(id, model: model)
    }

    /// Re-transcribes the growing recording while the user speaks, so a model's text streams
    /// into the caller as it does for the Mac's recognizer. Each partial replaces the last,
    /// and the final transcription on stop replaces them all. The interval grows with the clip,
    /// since every request reads all of it, and partials stop for very long recordings. A
    /// partial that fails (the model's server still starting, say) is skipped: the next one
    /// tries again.
    private func startPartialTranscription(_ id: UUID, model: String) {
        partialTask?.cancel()
        partialTask = Task { @MainActor [weak self] in
            var lastFrames: AVAudioFramePosition = 0
            var lastShown = ""
            var rewrites = 0
            while !Task.isCancelled {
                guard let self, !Task.isCancelled, self.status == .listening,
                      self.session == id, let recorded = self.recorded,
                      let transcribe = self.transcribe, let apply = self.apply
                else { return }
                let (buffers, format) = recorded.snapshot()
                let seconds = Self.duration(buffers, format)
                try? await Task.sleep(for: .seconds(min(4, 1.2 + seconds / 15)))
                guard !Task.isCancelled, self.status == .listening, self.session == id else { return }
                let frames = Self.frameCount(buffers)
                guard frames > lastFrames else { continue }
                guard seconds > 0.3, seconds < 300 else {
                    lastFrames = frames
                    continue
                }
                lastFrames = frames
                do {
                    let url = try Self.writeSnapshot(buffers, format)
                    defer { try? FileManager.default.removeItem(at: url) }
                    let text = try await transcribe(url, model)
                    guard !Task.isCancelled, self.status == .listening, self.session == id else { return }
                    let spoken = text.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !spoken.isEmpty else { continue }
                    if Self.shouldShowPartial(last: lastShown, new: text, pendingRewrites: rewrites) {
                        apply(text, false)
                        lastShown = text
                        rewrites = 0
                    } else {
                        rewrites += 1
                    }
                } catch is CancellationError {
                    return
                } catch let error as URLError where error.code == .cancelled {
                    return
                } catch {
                    continue
                }
            }
        }
    }

    /// Whether a new partial should replace the last one: an extension of it is shown at
    /// once, while a rewrite of earlier words waits until it stands for two updates, so the
    /// text stops flickering.
    nonisolated static func shouldShowPartial(last: String, new: String, pendingRewrites: Int) -> Bool {
        if new == last { return false }
        if last.isEmpty { return true }
        if new.hasPrefix(last) { return true }
        return pendingRewrites >= 1
    }

    /// The audio so far, written to a file a transcription request can read.
    nonisolated static func writeSnapshot(_ buffers: [AVAudioPCMBuffer], _ format: AVAudioFormat?) throws -> URL {
        guard let format, !buffers.isEmpty else {
            throw VoiceInputError(message: "Nothing was recorded.")
        }
        let url = FileManager.default.temporaryDirectory
            .appending(path: "splash-dictation-\(UUID().uuidString).caf")
        let file = try AVAudioFile(forWriting: url, settings: format.settings)
        for buffer in buffers { try file.write(from: buffer) }
        return url
    }

    nonisolated static func frameCount(_ buffers: [AVAudioPCMBuffer]) -> AVAudioFramePosition {
        buffers.reduce(0) { $0 + AVAudioFramePosition($1.frameLength) }
    }

    nonisolated static func duration(_ buffers: [AVAudioPCMBuffer], _ format: AVAudioFormat?) -> Double {
        guard let format, format.sampleRate > 0 else { return 0 }
        return Double(frameCount(buffers)) / format.sampleRate
    }

    /// Stops the microphone capture and sends the recorded clip to the selected model.
    private func finishRecording() {
        guard let recorded, let transcribe = transcribe, case .model(let model) = mode else {
            stop()
            return
        }
        session = UUID()
        let id = session
        partialTask?.cancel()
        partialTask = nil
        teardownAudio()
        self.recorded = nil
        status = .transcribing
        let apply = apply
        let (buffers, format) = recorded.snapshot()
        transcribeTask = Task { @MainActor [weak self] in
            var url: URL?
            do {
                let snapshot = try Self.writeSnapshot(buffers, format)
                url = snapshot
                let text = try await transcribe(snapshot, model)
                try? FileManager.default.removeItem(at: snapshot)
                guard let self, self.session == id else { return }
                let spoken = text.trimmingCharacters(in: .whitespacesAndNewlines)
                if !spoken.isEmpty { apply?(text, true) }
                guard self.session == id else { return }
                self.finish()
            } catch is CancellationError {
                if let url { try? FileManager.default.removeItem(at: url) }
            } catch let error as URLError where error.code == .cancelled {
                if let url { try? FileManager.default.removeItem(at: url) }
            } catch {
                if let url { try? FileManager.default.removeItem(at: url) }
                guard let self, self.session == id, !Task.isCancelled else { return }
                self.finish()
                self.error = error.localizedDescription
            }
        }
    }

    /// The microphone audio so far, copied on the audio thread and read on the main one, so a
    /// partial transcription never races the file being written.
    private final class RecordedAudio: @unchecked Sendable {
        private let lock = NSLock()
        private var buffers: [AVAudioPCMBuffer] = []
        private var format: AVAudioFormat?

        func append(_ buffer: AVAudioPCMBuffer) {
            guard let copy = Self.copy(buffer) else { return }
            lock.lock()
            buffers.append(copy)
            format = buffer.format
            lock.unlock()
        }

        func snapshot() -> ([AVAudioPCMBuffer], AVAudioFormat?) {
            lock.lock()
            defer { lock.unlock() }
            return (buffers, format)
        }

        private static func copy(_ buffer: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
            guard let copy = AVAudioPCMBuffer(pcmFormat: buffer.format, frameCapacity: buffer.frameLength) else { return nil }
            copy.frameLength = buffer.frameLength
            let channels = Int(buffer.format.channelCount)
            let frames = Int(buffer.frameLength)
            if let source = buffer.floatChannelData, let destination = copy.floatChannelData {
                for channel in 0..<channels {
                    memcpy(destination[channel], source[channel], frames * MemoryLayout<Float>.size)
                }
            } else if let source = buffer.int16ChannelData, let destination = copy.int16ChannelData {
                for channel in 0..<channels {
                    memcpy(destination[channel], source[channel], frames * MemoryLayout<Int16>.size)
                }
            } else if let source = buffer.int32ChannelData, let destination = copy.int32ChannelData {
                for channel in 0..<channels {
                    memcpy(destination[channel], source[channel], frames * MemoryLayout<Int32>.size)
                }
            } else {
                return nil
            }
            return copy
        }
    }

    // MARK: Permissions

    private nonisolated static let microphoneProblem =
        "Microphone access is off for Splash. Turn it on in System Settings › Privacy & Security › Microphone."

    private nonisolated static func requestMicrophone() async -> Bool {
        await withCheckedContinuation { continuation in
            AVCaptureDevice.requestAccess(for: .audio) { allowed in
                continuation.resume(returning: allowed)
            }
        }
    }

    private nonisolated static func requestSpeechAuthorization() async -> SFSpeechRecognizerAuthorizationStatus {
        await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { status in
                continuation.resume(returning: status)
            }
        }
    }

    private nonisolated static func macAuthorizationProblem() async -> String? {
        switch await requestSpeechAuthorization() {
        case .authorized: break
        case .denied:
            return "Speech recognition is off for Splash. Turn it on in System Settings › Privacy & Security › Speech Recognition."
        case .restricted:
            return "Speech recognition is restricted on this Mac."
        case .notDetermined:
            return "Speech recognition permission wasn’t granted."
        @unknown default:
            return "Speech recognition permission wasn’t granted."
        }
        guard await requestMicrophone() else { return microphoneProblem }
        return nil
    }

    private nonisolated static var preferredLocale: Locale {
        if let language = Locale.preferredLanguages.first {
            return Locale(identifier: language)
        }
        return Locale.current
    }

    private nonisolated static func describe(_ error: Error) -> String {
        "Speech recognition stopped: \(error.localizedDescription)"
    }

    /// `base` with `speech` appended, with a space between them unless `base` is empty or already
    /// ends in whitespace.
    nonisolated static func merged(base: String, speech: String) -> String {
        let spoken = speech.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !spoken.isEmpty else { return base }
        guard !base.isEmpty else { return spoken }
        if base.last?.isWhitespace == true { return base + spoken }
        return base + " " + spoken
    }
}
