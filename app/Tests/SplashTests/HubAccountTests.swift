import AppKit
import Foundation
import Security
import SwiftUI
import Testing

@testable import Splash

/// Signing in to Hugging Face for the models that not everyone may read (`HubAccount`). The Hub
/// here is a closure that knows one token, which is no one's.
@MainActor
@Suite(.serialized)
struct HubAccountTests {
    nonisolated static let token = "hf_of_no_one"

    /// Has `account` ask a Hub that knows `token` alone, as that of `name`.
    static func knows(_ token: String, _ account: HubAccount, name: String = "fox", asked: @escaping (URLRequest) -> Void = { _ in }) {
        account.ask = { request in
            asked(request)
            let known = request.value(forHTTPHeaderField: "Authorization") == "Bearer \(token)"
            let response = HTTPURLResponse(url: request.url!, statusCode: known ? 200 : 401, httpVersion: nil, headerFields: nil)!
            let answer = known ? #"{"type": "user", "name": "\#(name)"}"# : #"{"error": "Invalid username or password."}"#
            return (Data(answer.utf8), response)
        }
    }

    /// A token is asked about before it is kept, in one request, and one that is no one's says so,
    /// as does a Hub that is not reached.
    @Test func aWrongTokenIsNotKept() async throws {
        let fake = try FakeRuntime("splash-tokens", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = fake.state()
        defer { state.quit() }
        state.runtime.shellSettings.set([:])
        var asked: [URLRequest] = []
        Self.knows(Self.token, state.account) { asked.append($0) }
        func problem(_ token: String) async -> String? {
            do { try await state.account.signIn(token) } catch { return error.localizedDescription }
            return nil
        }
        let unknown = "Hugging Face doesn’t know this token. Check that all of it was pasted."
        #expect(await problem("hf_wrong") == unknown && asked.count == 1)
        #expect(asked[0].url?.absoluteString == "https://huggingface.co/api/whoami-v2")
        #expect(await problem("two\nlines") == unknown && asked.count == 1, "no header holds it")
        state.runtime.shellSettings.set(["HF_ENDPOINT": "https://hub.example"])
        #expect(await problem("hf_wrong") == unknown && asked[1].url == asked[0].url, "a mirror doesn't see it")
        state.account.ask = { _ in throw URLError(.notConnectedToInternet) }
        #expect(await problem(Self.token)?.hasPrefix("Splash couldn’t reach Hugging Face.") == true)
        #expect(state.account.name == nil && state.runtime.hubToken.account == nil)
    }

    /// Signed in, only the programs that download get the token, before the shell's; signed out,
    /// none does. It is in no file of the app's folders.
    @Test func aTokenGoesToWhatDownloads() async throws {
        let fake = try FakeRuntime("splash-token", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = fake.state(), account = state.account
        defer { state.quit() }
        await state.launch()
        state.runtime.shellSettings.set(state.runtime.shellSettings.values.merging(["HF_TOKEN": "of_the_shell"]) { $1 })
        Self.knows(Self.token, account)
        try fake.refuseDownloads(403, signedIn: true)
        func download() async throws {
            state.download(GenerationModel.ideogram.id)
            try await waitFor(!state.installer.running, "the refusal")
        }
        try await download()
        try await account.signIn(Self.token)
        #expect(account.name == "fox" && state.runtime.environment["HF_TOKEN"] == "of_the_shell")
        #expect(state.installer.failure?.refusal?.remedy.hasPrefix("The account of your shell’s HF_TOKEN may not read it yet.") == true)
        try await download()
        #expect(state.installer.failure?.refusal?.remedy.hasPrefix("The account fox may not read it yet.") == true)
        let next = fake.state(keychain: state.keychain)
        defer { next.quit() }
        #expect(next.account.name == "fox", "at the next launch")
        // Another Hub gets it from no one, and is named.
        let shell = state.runtime.shellSettings.values
        state.runtime.shellSettings.set(shell.merging(["HF_ENDPOINT": "https://hub.example"]) { $1 })
        try await download()
        #expect(state.installer.failure?.refusal?.remedy.hasPrefix("Your shell’s HF_ENDPOINT has Splash ask https://hub.example,") == true)
        state.runtime.shellSettings.set(shell)
        let files = try #require(FileManager.default.enumerator(at: fake.root, includingPropertiesForKeys: nil))
        for case let file as URL in files.allObjects where file.lastPathComponent != "tokens" {
            #expect((try? Data(contentsOf: file))?.range(of: Data(Self.token.utf8)) == nil, "\(file.path)")
        }
        try account.signOut()
        try await download()
        let tokens = try String(contentsOf: fake.root.appending(path: "tokens"), encoding: .utf8)
        #expect(tokens == "of_the_shell\n\(Self.token)\nof_the_shell\nof_the_shell\n" && account.name == nil)
    }

    /// Two Splash apps have the account in common: what one signs in with or out of, the other has
    /// and names.
    @Test func twoAppsHaveOneAccount() async throws {
        let one = try FakeRuntime("splash-one", launcher: "stepped_server"), two = try FakeRuntime("splash-two", launcher: "stepped_server")
        defer { for fake in [one, two] { try? FileManager.default.removeItem(at: fake.root) } }
        let first = one.state(), second = two.state(keychain: first.keychain)
        defer { first.quit(); second.quit() }
        first.runtime.shellSettings.set([:])
        Self.knows(Self.token, first.account)
        Self.knows("hf_of_hen", second.account, name: "hen")
        try await first.account.signIn(Self.token)
        #expect(second.account.name == nil)
        second.account.refresh()
        #expect(second.account.name == "fox")
        try await second.account.signIn("hf_of_hen")
        let (environment, access) = first.runtime.hubAccess()
        #expect(environment["HF_TOKEN"] == "hf_of_hen" && access.holder == "account hen", "the name goes with the token")
        first.account.refresh()
        #expect(first.account.name == "hen")
        try second.account.signOut()
        #expect(first.runtime.hubAccess().environment["HF_TOKEN"] == nil)
        first.account.refresh()
        #expect(first.account.name == nil)
    }

    /// An item that a Splash app of another signature made, which macOS deletes for no other, is
    /// for the user to delete: signing out, signing in again and removing the API key say which it
    /// is, and leave it as it is.
    @Test func anItemOfAnotherAppIsForTheUserToDelete() async throws {
        let fake = try FakeRuntime("splash-another", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = fake.state()
        defer { state.quit() }
        Self.knows(Self.token, state.account)
        try await state.account.signIn(Self.token)
        state.options.apiKey = "key"
        state.keepKey()
        state.keychain.memory.refuse(.delete, with: errSecInvalidOwnerEdit)
        let told = "In Keychain Access, delete the “Splash” item whose account is "
        #expect { try state.account.signOut() } throws: { $0.localizedDescription.contains(told + "“Hugging Face token”") }
        await #expect { try await state.account.signIn(Self.token) } throws: {
            $0.localizedDescription.contains(told + "“Hugging Face token”")
        }
        #expect(state.account.name == "fox" && state.runtime.hubAccess().environment["HF_TOKEN"] == Self.token)
        state.options.apiKey = nil
        state.keepKey()
        #expect(state.keyProblem?.contains(told + "“API key”") == true && (try? state.keychain.read()) == "key")
    }

    /// A Keychain that doesn't give the token, as of an app that the user denied it, stops no
    /// download: a refused one says so, and signing in again takes the token's place.
    @Test func aKeychainThatRefusesStopsNothing() async throws {
        let fake = try FakeRuntime("splash-withheld", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = fake.state()
        defer { state.quit() }
        Self.knows(Self.token, state.account)
        try await state.account.signIn(Self.token)
        state.keychain.memory.refuse(.read, with: errSecAuthFailed)
        await state.launch()
        state.runtime.shellSettings.set(state.runtime.shellSettings.values.filter { !$0.key.hasSuffix("TOKEN") })
        try await state.relist()
        #expect(state.account.name == "fox")
        let withheld = state.runtime.hubAccess()
        #expect(withheld.environment["HF_TOKEN"] == nil && withheld.access.withheld != nil)

        try fake.refuseDownloads()
        state.download(GenerationModel.ideogram.id)
        try await waitFor(!state.installer.running, "the refusal")
        let remedy = try #require(state.installer.failure?.refusal).remedy
        #expect(remedy.hasPrefix("The Keychain doesn’t give Splash the token of the account fox. It says: ") && remedy.hasSuffix(" Sign in again."), "\(remedy)")
        // The new item is this app's own.
        state.keychain.memory.refuse(.read, with: nil)
        Self.knows("hf_newer", state.account)
        try await state.account.signIn("hf_newer")
        #expect(state.runtime.hubAccess().environment["HF_TOKEN"] == "hf_newer")
    }

    /// A sheet of `signIn` over a window, with `token` typed in.
    private struct Host: View {
        @State private var shown = true
        let signIn: SignIn
        let token: String

        var body: some View {
            Color.clear.frame(width: 700, height: 500).sheet(isPresented: $shown) { SignInSheet(signIn: signIn, token: token) }
        }
    }

    /// The window of that and its sheet, once it has come.
    private func open(_ signIn: SignIn, token: String = "", _ state: AppState) async throws -> (NSWindow, sheet: NSWindow) {
        let window = await Snapshot.window(Host(signIn: signIn, token: token).environment(state), size: CGSize(width: 700, height: 500),
                                           appearance: .aqua)
        try await waitFor(window.attachedSheet != nil, "the sheet")
        try await Task.sleep(for: .seconds(0.7))
        return (window, try #require(window.attachedSheet))
    }

    /// Escape and Return close the sheet that says who is signed in, and take no token away: that
    /// is a button's.
    @Test func keysLeaveTheAccountSignedIn() async throws {
        let fake = try FakeRuntime("splash-signed-in", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = fake.state()
        defer { state.quit() }
        Self.knows(Self.token, state.account)
        try await state.account.signIn(Self.token)
        for key in [NSWindow.Key.escape, .enter] {
            let (window, sheet) = try await open(SignIn(), state)
            defer { window.orderOut(nil) }
            sheet.press(key)
            try await waitFor(window.attachedSheet == nil, "the end of the sheet")
            #expect(state.account.name == "fox" && state.runtime.hubToken.account == "fox")
        }
        let (window, sheet) = try await open(SignIn(), state)
        defer { window.orderOut(nil) }
        let button = try #require(sheet.places(of: "Sign Out").first)
        sheet.click(button)
        try await waitFor(state.account.name == nil, "the end of the account")
        #expect(state.runtime.hubToken.account == nil)
    }

    /// Cancel while Hugging Face is asked keeps no token and downloads nothing, whatever it then
    /// answers; not cancelled, both follow. A refusal of the account signed in takes another token
    /// in its place.
    @Test func cancelEndsASignIn() async throws {
        let fake = try FakeRuntime("splash-cancelled", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = fake.state()
        defer { state.quit() }
        var asked = 0, resumed = 0, answers = false
        Self.knows(Self.token, state.account)
        let hub = state.account.ask
        state.account.ask = { request in
            asked += 1
            while !answers { await Task.yield(); try? await Task.sleep(for: .milliseconds(20)) }
            return try await hub(request)
        }
        let refused = SignIn { resumed += 1 }
        let (window, sheet) = try await open(refused, token: Self.token, state)
        defer { window.orderOut(nil) }
        sheet.press(.enter)
        try await waitFor(asked == 1, "the question")
        sheet.press(.escape)
        try await waitFor(window.attachedSheet == nil, "the end of the sheet")
        answers = true
        try await Task.sleep(for: .seconds(0.3))
        #expect(state.account.name == nil && state.runtime.hubToken.account == nil && resumed == 0)

        let (other, again) = try await open(refused, token: Self.token, state)
        defer { other.orderOut(nil) }
        again.press(.enter)
        try await waitFor(resumed == 1, "the download")
        #expect(state.account.name == "fox" && asked == 2)

        Self.knows("hf_of_hen", state.account, name: "hen")
        let (last, replacing) = try await open(refused, token: "hf_of_hen", state)
        defer { last.orderOut(nil) }
        replacing.press(.enter)
        try await waitFor(resumed == 2, "the download")
        #expect(state.account.name == "hen" && state.runtime.hubAccess().environment["HF_TOKEN"] == "hf_of_hen")
    }

    /// The Server page's foot has one link to the account, for the chat models too: to sign in, and
    /// once somebody did, to who that is.
    @Test func theServerLeadsToTheAccount() async throws {
        let fake = try FakeRuntime("splash-account", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = try await ServerScreenTests.launchedWithModels(fake)
        defer { state.quit() }
        let window = await Snapshot.window(ServerView().environment(state), appearance: .aqua)
        defer { window.orderOut(nil) }
        let none = "Sign In to Hugging Face…", fox = "Hugging Face: fox…"
        #expect(window.places(of: none).count == 1 && window.places(of: fox).isEmpty)
        Self.knows(Self.token, state.account)
        try await state.account.signIn(Self.token)
        try await Task.sleep(for: .seconds(0.5))
        #expect(window.places(of: none).isEmpty)
        window.click(try #require(window.places(of: fox).first))
        try await waitFor(window.attachedSheet != nil, "the sheet")
        #expect(try #require(window.attachedSheet).places(of: "Sign Out").count == 1)
    }

    /// A check for updates that Hugging Face refuses is called one, and asked for again as one; a
    /// chat model's download that it refuses leads to its license and to signing in as an image
    /// model's does.
    @Test func aRefusalIsCalledWhatItWas() async throws {
        let fake = try FakeRuntime("splash-refused", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = try await ServerScreenTests.launchedWithModels(fake)
        defer { state.quit() }
        try await state.relist()
        let window = await Snapshot.window(ServerView().environment(state), appearance: .aqua)
        defer { window.orderOut(nil) }
        func shown(_ text: String) -> Bool { !window.places(of: text).isEmpty }
        let model = try #require(state.installed.first?.id)
        try fake.refuseDownloads(401, signedIn: true, page: nil)
        state.checkForUpdates(model)
        try await waitFor(state.installer.failure != nil, "the refusal")
        #expect(shown("Splash couldn’t check \(state.displayName(of: model)) for updates"))
        #expect(shown("Check Again") && shown("Sign In…") && !shown("Download Again") && !shown("Open License Page"))
        try fake.refuseDownloads()
        state.download("a/Gated-GGUF:Q4")
        try await waitFor(!state.installer.running, "the refusal")
        #expect(shown("Gated asks you to accept its license first") && shown("Open License Page") && shown("Sign In…"))
    }
}

/// Pictures of the sheet to sign in to Hugging Face, for people to look at: empty, with a token
/// that is no one's, signed in, and signed in with an account that was refused. In a window of its
/// own its buttons are at the top, and in the app at its foot.
@MainActor
@Suite(.serialized, .enabled(if: Snapshot.directory != nil))
struct SignInPictures {
    @Test func theSheet() async throws {
        let fake = try FakeRuntime("splash-sign-in", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = fake.state()
        defer { state.quit() }
        func save(_ name: String, _ signIn: SignIn, token: String = "", problem: String? = nil) async {
            await Snapshot.save("sign-in-\(name)", size: CGSize(width: 480, height: 260),
                                SignInSheet(signIn: signIn, token: token, problem: problem).environment(state))
        }
        await save("empty", SignIn {})
        HubAccountTests.knows(HubAccountTests.token, state.account)
        do { try await state.account.signIn("hf_wrong") } catch {
            await save("wrong", SignIn {}, token: "hf_wrong", problem: error.localizedDescription)
        }
        try await state.account.signIn(HubAccountTests.token)
        await save("done", SignIn())
        await save("again", SignIn {})
    }
}
