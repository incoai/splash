import AVFAudio
import Foundation
import Speech
import Synchronization

enum GuideSpeechError: LocalizedError {
    case unavailable
    case unsupportedLocale(String)
    case assetsUnavailable
    case audioUnavailable
    case startFailed(String)

    var errorDescription: String? {
        switch self {
        case .unavailable: "Speech transcription isn’t available on this Mac."
        case .unsupportedLocale(let locale): "Speech transcription isn’t available for \(locale) yet. Type your request instead."
        case .assetsUnavailable: "The speech model couldn’t be prepared. Check your connection and try again."
        case .audioUnavailable: "No microphone input is available."
        case .startFailed(let message): "Guide couldn’t start listening: \(message)"
        }
    }
}

/// Captures the microphone and transcribes one utterance with Apple's on-device SpeechAnalyzer and
/// SpeechTranscriber. `start` prepares the locale's assets and begins capture; `finish` ends the
/// audio, finalizes the analyzer and returns the transcript; `cancel` discards it.
@MainActor
final class SpeechTranscriberService: GuideSpeechRecognizing {
    var onPartial: ((String) -> Void)?

    private let engine = AVAudioEngine()
    private var analyzer: SpeechAnalyzer?
    private var transcriber: SpeechTranscriber?
    private var continuation: AsyncStream<AnalyzerInput>.Continuation?
    private var resultsTask: Task<Void, Never>?
    private var tapInstalled = false
    private var active = false
    private var finalText = ""
    private var volatileText = ""
    /// Bumped by start, finish and cancel so results arriving from an older analyzer are ignored.
    private var generation = 0

    func start() async throws {
        cancel()
        guard SpeechTranscriber.isAvailable else { throw GuideSpeechError.unavailable }
        let run = generation
        func current() -> Bool { generation == run }
        let requested = Locale(identifier: Locale.preferredLanguages.first ?? "en-US")
        guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: requested) else {
            throw GuideSpeechError.unsupportedLocale(requested.identifier)
        }
        guard current() else { throw CancellationError() }
        let transcriber = SpeechTranscriber(
            locale: locale, transcriptionOptions: [], reportingOptions: [.volatileResults, .fastResults], attributeOptions: [])
        let status = await AssetInventory.status(forModules: [transcriber])
        guard current() else { throw CancellationError() }
        if status == .unsupported { throw GuideSpeechError.unsupportedLocale(locale.identifier) }
        if status != .installed {
            guard let request = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) else {
                throw GuideSpeechError.assetsUnavailable
            }
            try await request.downloadAndInstall()
            guard current() else { throw CancellationError() }
        }
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        guard let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber]) else {
            throw GuideSpeechError.assetsUnavailable
        }
        guard current() else { throw CancellationError() }
        try await analyzer.prepareToAnalyze(in: format)
        guard current() else { throw CancellationError() }
        self.transcriber = transcriber
        self.analyzer = analyzer
        finalText = ""
        volatileText = ""

        let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
        self.continuation = continuation
        do {
            try await analyzer.start(inputSequence: stream)
        } catch {
            self.analyzer = nil
            self.transcriber = nil
            self.continuation = nil
            throw GuideSpeechError.startFailed(error.localizedDescription)
        }
        guard current() else {
            cleanUp()
            throw CancellationError()
        }
        resultsTask = Task { [weak self, transcriber] in
            do {
                for try await result in transcriber.results {
                    let text = String(result.text.characters)
                    guard let self, self.generation == run else { return }
                    self.receive(text, isFinal: result.isFinal)
                }
            } catch {
                // The analyzer was cancelled or failed; finish() returns what was transcribed.
            }
        }

        let input = engine.inputNode
        let inputFormat = input.outputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            cleanUp()
            throw GuideSpeechError.audioUnavailable
        }
        guard current() else {
            cleanUp()
            throw CancellationError()
        }
        guard let converter = AudioConverter(from: inputFormat, to: format) else {
            cleanUp()
            throw GuideSpeechError.audioUnavailable
        }
        guard current() else {
            cleanUp()
            throw CancellationError()
        }
        input.installTap(onBus: 0, bufferSize: 1024, format: inputFormat) { buffer, _ in
            converter.convert(buffer).forEach { continuation.yield(AnalyzerInput(buffer: $0)) }
        }
        tapInstalled = true
        engine.prepare()
        do {
            try engine.start()
        } catch {
            cleanUp()
            throw GuideSpeechError.startFailed(error.localizedDescription)
        }
        active = true
    }

    func finish() async -> String {
        guard active || analyzer != nil else { return currentTranscript }
        active = false
        stopAudio()
        continuation?.finish()
        continuation = nil
        if let analyzer {
            let finalize = Task<Void, Never> { _ = try? await analyzer.finalizeAndFinishThroughEndOfInput() }
            await wait(finalize, seconds: 3)
        }
        if let resultsTask {
            await wait(resultsTask, seconds: 2)
            resultsTask.cancel()
        }
        generation &+= 1
        resultsTask = nil
        analyzer = nil
        transcriber = nil
        let transcript = currentTranscript
        finalText = ""
        volatileText = ""
        return transcript
    }

    func cancel() {
        active = false
        generation &+= 1
        stopAudio()
        continuation?.finish()
        continuation = nil
        resultsTask?.cancel()
        resultsTask = nil
        if let analyzer {
            Task { await analyzer.cancelAndFinishNow() }
        }
        analyzer = nil
        transcriber = nil
        finalText = ""
        volatileText = ""
    }

    private var currentTranscript: String {
        [finalText, volatileText].filter { !$0.isEmpty }.joined(separator: " ")
    }

    private func receive(_ text: String, isFinal: Bool) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if isFinal {
            if !trimmed.isEmpty { finalText = finalText.isEmpty ? trimmed : finalText + " " + trimmed }
            volatileText = ""
        } else {
            volatileText = trimmed
        }
        onPartial?(currentTranscript)
    }

    private func stopAudio() {
        if tapInstalled {
            engine.inputNode.removeTap(onBus: 0)
            tapInstalled = false
        }
        engine.stop()
    }

    private func cleanUp() {
        active = false
        generation &+= 1
        stopAudio()
        continuation?.finish()
        continuation = nil
        resultsTask?.cancel()
        resultsTask = nil
        if let analyzer {
            Task { await analyzer.cancelAndFinishNow() }
        }
        analyzer = nil
        transcriber = nil
        finalText = ""
        volatileText = ""
    }

    /// Awaits `task` for at most `seconds`, so finalizing a stalled analyzer cannot hold the
    /// overlay in Preparing forever.
    private func wait(_ task: Task<Void, Never>, seconds: Double) async {
        let once = Mutex(true)
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            let finish: @Sendable () -> Void = {
                let first = once.withLock { waiting in
                    if waiting { waiting = false; return true }
                    return false
                }
                if first { continuation.resume() }
            }
            Task {
                await task.value
                finish()
            }
            DispatchQueue.global().asyncAfter(deadline: .now() + seconds) { finish() }
        }
    }
}

/// Converts microphone buffers to the analyzer's format on the audio thread. Only the tap callback
/// touches it after init.
private final class AudioConverter: @unchecked Sendable {
    private let converter: AVAudioConverter
    private let format: AVAudioFormat

    init?(from input: AVAudioFormat, to output: AVAudioFormat) {
        guard let converter = AVAudioConverter(from: input, to: output) else { return nil }
        self.converter = converter
        format = output
    }

    func convert(_ buffer: AVAudioPCMBuffer) -> [AVAudioPCMBuffer] {
        let ratio = format.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount((Double(buffer.frameLength) * ratio).rounded(.up)) + 64
        guard let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else { return [] }
        var error: NSError?
        var supplied = false
        let status = converter.convert(to: output, error: &error) { _, outStatus in
            if supplied {
                outStatus.pointee = .noDataNow
                return nil
            }
            supplied = true
            outStatus.pointee = .haveData
            return buffer
        }
        guard error == nil, output.frameLength > 0, status == .haveData || status == .inputRanDry else { return [] }
        return [output]
    }
}

/// Reads a reply aloud with the system voice. `stop` silences it at once, as a new request, Stop or
/// closing the overlay must.
@MainActor
final class SystemSpeechSpeaker: GuideSpeechSpeaking {
    private let synthesizer = AVSpeechSynthesizer()

    func speak(_ text: String) {
        stop()
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let utterance = AVSpeechUtterance(string: trimmed)
        utterance.voice = AVSpeechSynthesisVoice(language: Locale.preferredLanguages.first ?? "en-US")
            ?? AVSpeechSynthesisVoice(language: "en-US")
        utterance.rate = AVSpeechUtteranceDefaultSpeechRate
        synthesizer.speak(utterance)
    }

    func stop() {
        if synthesizer.isSpeaking { synthesizer.stopSpeaking(at: .immediate) }
    }
}
