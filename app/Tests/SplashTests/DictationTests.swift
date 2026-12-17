import Foundation
import Testing

@testable import Splash

@MainActor
struct DictationTests {
    @Test func dictationStartsIdleAndStopsSafely() {
        let dictation = Dictation()
        #expect(dictation.status == .idle)
        #expect(!dictation.isActive)
        #expect(dictation.error == nil)
        dictation.stop()
        #expect(dictation.status == .idle)
        #expect(!dictation.isActive)
    }

    @Test func transcriptSplicesAfterExistingDraftText() {
        #expect(Dictation.merged(base: "", speech: " hello ") == "hello")
        #expect(Dictation.merged(base: "Hello", speech: "world") == "Hello world")
        #expect(Dictation.merged(base: "Hello ", speech: "world") == "Hello world")
        #expect(Dictation.merged(base: "Hello\n", speech: "world") == "Hello\nworld")
        #expect(Dictation.merged(base: "Hello", speech: " \n") == "Hello")
    }

    @Test func partialTranscriptsReplaceOnlyThePreviousDictation() {
        var insertion = Dictation.Insertion(base: "Hello", mode: .localMac)
        #expect(insertion.text(for: "from", replacing: "Hello") == "Hello from")
        #expect(insertion.text(for: "from the Mac", replacing: "Hello from") == "Hello from the Mac")
        #expect(insertion.text(for: "from the microphone", replacing: "Hello from the Mac, edited") == nil)
    }

    @Test func recordedTranscriptsKeepEditsMadeWhileTranscribing() {
        var insertion = Dictation.Insertion(base: "Hello", mode: .model("audio/model"))
        #expect(insertion.text(for: "spoken words", replacing: "Hello, typed while waiting.")
            == "Hello, typed while waiting. spoken words")
    }

    @Test func voiceInputModesRoundTripAndNameTheLocalMacDefault() {
        #expect(VoiceInputMode.localMac.id == VoiceInputMode.localMacID)
        #expect(VoiceInputMode(id: VoiceInputMode.localMacID) == .localMac)
        #expect(VoiceInputMode(id: "nativ-community/cohere-transcribe-2.0-4bit")
            == .model("nativ-community/cohere-transcribe-2.0-4bit"))
        #expect(VoiceInputMode.model("mlx-community/cohere-transcribe-2.0-8bit").id
            == "mlx-community/cohere-transcribe-2.0-8bit")
    }
}
