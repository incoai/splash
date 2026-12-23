import Foundation
import Testing

@testable import Splash

/// What the app does of itself as it launches, as the Server screen's Launch Options ask it to.
@MainActor
@Suite(.serialized)
struct LaunchTests {
    /// The server starts with the model picked where the user asks it to, and nowhere else: with
    /// the choice off the app starts nothing, and with it on the model picked is the one that runs.
    @Test func theServerStartsAtLaunchWhereAsked() async throws {
        let fake = try FakeRuntime("splash-start-at-launch", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let model = "a/First-GGUF:Q4"
        try fake.install(model)
        let state = fake.state()
        defer { state.quit() }
        await state.launch()
        state.options["--port"] = String(fake.port)
        state.startAtLaunch()
        #expect(state.server.phase == .stopped)
        state.startServerAtLaunch = true
        state.startAtLaunch()
        try await waitFor(state.server.phase != .stopped, "the server starting")
        #expect(state.server.model == model)
    }
}

extension LaunchTests {
    /// The window opens showing nothing where the user asks the app to open hidden, which counts
    /// as closed from the first, as the Dock's icon and the server's polling have it; and the
    /// choice holds from one launch to the next.
    @Test func theWindowOpensHiddenWhereAsked() {
        let folder = FileManager.default.temporaryDirectory.appending(path: "splash-hidden-window-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let defaults = UserDefaults.kept(in: folder)
        defaults.set(true, forKey: Preference.hideWindowAtLaunch)
        let hidden = AppState.forTests(in: folder, defaults: defaults)
        defer { hidden.quit() }
        #expect(hidden.hideWindowAtLaunch)
        #expect(!hidden.windowShows)
        // By default the window opens, in defaults of its own.
        let other = FileManager.default.temporaryDirectory.appending(path: "splash-shown-window-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: other) }
        let shown = AppState.forTests(in: other)
        defer { shown.quit() }
        #expect(!shown.hideWindowAtLaunch)
        #expect(shown.windowShows)
    }
}
