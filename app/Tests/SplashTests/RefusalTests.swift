import Foundation
import Testing

@testable import Splash

/// What the app says of a download that Hugging Face refused (`RefusalRow`).
@MainActor
struct RefusalTests {
    /// Where a download is refused says whose token it had, if any, and what to do about it,
    /// whether its license is to be accepted or it is not for everyone.
    @Test func aRefusalSaysWhatToDo() throws {
        let fake = try FakeRuntime("splash-refusals", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = fake.state()
        defer { state.quit() }
        func words(_ status: Int, signedIn: Bool, page: Bool = true, setting shell: [String: String] = [:]) throws -> String {
            state.runtime.shellSettings.set(shell)
            let page = page ? #", "page": "\#(FakeRuntime.page)""# : ""
            let line = #"{"event": "error", "kind": "gated", "message": "", "status": \#(status), "signed_in": \#(signedIn)\#(page)}"#
            let failure = try #require(Installer.Failure(line: line))
            return try #require(Installer.Refusal(failure, with: state.runtime.hubAccess().access)).remedy
        }
        #expect(try words(401, signedIn: false) == "Accept it on its page, then sign in here with the same account.")
        #expect(try words(401, signedIn: false, page: false)
            == "Hugging Face gives it only to accounts that may read it. Sign in with one.")
        #expect(try words(403, signedIn: true) == "The account signed in with hf auth login may not read it yet. "
            + "Accept the license with it, or sign in with a token that can read gated models.")
        #expect(try words(401, signedIn: true) == "Hugging Face no longer takes the token of the account signed in with hf auth login. Sign in again.")
        #expect(try words(403, signedIn: true, page: false, setting: ["HF_TOKEN": "a"])
            == "The account of your shell’s HF_TOKEN may not read it. Sign in with one that may.")
        // An empty one is none, as the installer has it.
        #expect(try words(403, signedIn: true, page: false, setting: ["HF_TOKEN": " ", "HUGGING_FACE_HUB_TOKEN": "a"])
            .hasPrefix("The account of your shell’s HUGGING_FACE_HUB_TOKEN may not"))
        #expect(try words(401, signedIn: true, setting: ["HF_TOKEN": ""]).contains("signed in with hf auth login"))
        // Another Hub than Hugging Face is named, however it is refused, and Hugging Face itself is
        // none.
        for hub in ["https://hub.example", "http://huggingface.co", "https://huggingface.co.example", "https://huggingface.co@hub.example"] {
            for signedIn in [true, false] {
                #expect(try words(401, signedIn: signedIn, setting: ["HF_ENDPOINT": hub]) == "Your shell’s HF_ENDPOINT has Splash ask \(hub), "
                    + "which refused it. Models that need an account come from huggingface.co: unset HF_ENDPOINT, then open Splash again.")
            }
        }
        for hub in ["", "https://huggingface.co", "https://huggingface.co/"] {
            #expect(try !words(401, signedIn: false, setting: ["HF_ENDPOINT": hub]).contains("HF_ENDPOINT"))
        }
        // A failure of another kind is none.
        let other = try #require(Installer.Failure(line: #"{"event": "error", "message": ""}"#))
        #expect(Installer.Refusal(other, with: HubAccess()) == nil)
    }
}
