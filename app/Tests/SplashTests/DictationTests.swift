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
}
