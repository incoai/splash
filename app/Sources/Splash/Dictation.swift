@preconcurrency import AVFoundation
import Foundation
import Observation
@preconcurrency import Speech

/// Live dictation for the chat composer: the Mac's microphone feeds the system's speech
/// recognizer, whose partial transcripts call `apply` as the user speaks so the draft fills in.
/// Microphone and speech-recognition permission are asked on first use; on-device recognition is
/// used when the recognizer supports it.
@MainActor
@Observable
final class Dictation {
    enum Status: Equatable {
        case idle
        /// Asking for permission or starting the audio engine.
        case requesting
        case listening
    }

    private(set) var status = Status.idle
    /// What went wrong with the last attempt, until the next one starts.
    private(set) var error: String?

    var isActive: Bool { status != .idle }

    @ObservationIgnored private var audioEngine: AVAudioEngine?
    @ObservationIgnored private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    @ObservationIgnored private var recognitionTask: SFSpeechRecognitionTask?
    @ObservationIgnored private var apply: (@MainActor (String) -> Void)?
    @ObservationIgnored private var session = UUID()

    /// Starts listening, or stops if already active, calling `apply` with each recognized
    /// transcript while the session runs.
    func toggle(apply: @escaping @MainActor (String) -> Void) {
        if isActive {
            stop()
            return
        }
        self.apply = apply
        error = nil
        status = .requesting
        let id = UUID()
        session = id
        SFSpeechRecognizer.requestAuthorization { [weak self] authorization in
            let refusal = Self.speechProblem(authorization)
            Task { @MainActor [weak self] in
                guard let self, self.session == id, self.status == .requesting else { return }
                if let refusal {
                    self.fail(refusal)
                    return
                }
                AVCaptureDevice.requestAccess(for: .audio) { [weak self] granted in
                    Task { @MainActor [weak self] in
                        guard let self, self.session == id, self.status == .requesting else { return }
                        if granted {
                            self.begin()
                        } else {
                            self.fail("Microphone access is off for Splash. Turn it on in System Settings › Privacy & Security › Microphone.")
                        }
                    }
                }
            }
        }
    }

    /// Stops listening and ignores any recognition callback still in flight.
    func stop() {
        reset()
    }

    private func reset() {
        session = UUID()
        if let engine = audioEngine {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
        }
        audioEngine = nil
        recognitionRequest?.endAudio()
        recognitionRequest = nil
        recognitionTask?.cancel()
        recognitionTask = nil
        apply = nil
        status = .idle
    }

    private func fail(_ message: String) {
        reset()
        error = message
    }

    private nonisolated static func speechProblem(_ speech: SFSpeechRecognizerAuthorizationStatus) -> String? {
        switch speech {
        case .authorized: return nil
        case .denied:
            return "Speech recognition is off for Splash. Turn it on in System Settings › Privacy & Security › Speech Recognition."
        case .restricted:
            return "Speech recognition is restricted on this Mac."
        case .notDetermined:
            return "Speech recognition permission wasn’t granted."
        @unknown default:
            return "Speech recognition permission wasn’t granted."
        }
    }

    private func begin() {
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
        let id = session
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak request] buffer, _ in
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
        recognitionTask = recognizer.recognitionTask(with: request) { [weak self] result, error in
            let transcript = result?.bestTranscription.formattedString
            let finished = result?.isFinal ?? false
            let message = error.map(Self.describe)
            Task { @MainActor [weak self] in
                guard let self, self.session == id, self.status == .listening else { return }
                if let transcript { self.apply?(transcript) }
                if finished {
                    self.reset()
                } else if let message {
                    self.fail(message)
                }
            }
        }
        status = .listening
    }

    private static var preferredLocale: Locale {
        if let language = Locale.preferredLanguages.first {
            return Locale(identifier: language)
        }
        return Locale.current
    }

    private static func describe(_ error: Error) -> String {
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
