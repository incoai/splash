import Foundation
import Testing

@testable import Splash

/// The page and ComfyUI, which the app runs out of sight, by a launcher that writes down what it was
/// asked for, says where it is, and answers there until Ctrl+C.
@MainActor
@Suite(.serialized)
struct ToolRunTests {
    static let launcher = """
        import http.server, sys, time
        root, port = ROOT, PORT
        asked = sys.argv[1:]
        with open(root + "/ran", "a") as ran: ran.write(" ".join(asked) + ";")
        try:
            how = open(root + "/how").read()
        except OSError:
            how = ""
        if how == "refuses": print("error: another program has port 8100", flush=True); sys.exit(1)
        if how == "no ComfyUI": print("error: no ComfyUI", flush=True); sys.exit(66)
        class Page(http.server.BaseHTTPRequestHandler):
            def do_GET(self): self.send_response(200); self.end_headers()
            def log_message(self, *_): pass
        try:
            server = http.server.HTTPServer(("127.0.0.1", port), Page)
        except OSError:
            print("The page is open already", flush=True); sys.exit(0)
        print(f"http://127.0.0.1:{port} opens in your browser; Ctrl+C ends it", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            sys.exit(130)
        """

    private func launched(_ name: String) async throws -> (FakeRuntime, AppState) {
        let fake = try FakeRuntime(name, launcher: "stepped_server")
        try fake.install(.qwen)
        try fake.install(.zImage)
        let state = fake.state()
        await state.launch()
        let root = fake.root.path(percentEncoded: false)
        try Self.launcher.replacing("ROOT, PORT", with: "'\(root)', \(fake.port)")
            .write(to: fake.root.appending(path: "install/launcher.py"), atomically: true, encoding: .utf8)
        state.modelsTab = .media
        return (fake, state)
    }

    private func ran(_ fake: FakeRuntime) -> String? { try? String(contentsOf: fake.root.appending(path: "ran"), encoding: .utf8) }

    private func how(_ fake: FakeRuntime, _ word: String) throws {
        try word.write(to: fake.root.appending(path: "how"), atomically: true, encoding: .utf8)
    }

    /// The page opens on the model picked with no terminal and no model that serves, once more on
    /// another one while it runs, and ends with Stop.
    @Test func thePageRunsOutOfSightUntilStop() async throws {
        let (fake, state) = try await launched("splash-page")
        defer { state.quit(); try? FileManager.default.removeItem(at: fake.root) }
        let window = await Snapshot.window(ServerView().environment(state), appearance: .aqua)
        defer { window.orderOut(nil) }
        #expect(state.toolStatus == nil && !window.enables("Stop") && window.enables("Generate in Browser"))
        state.open(.create)
        #expect(state.toolStatus == "Opening the browser page…" && state.busy)
        try await waitFor(state.page.phase == .ready, "the page")
        #expect(state.toolStatus == "The browser page is running" && window.enables("Stop"))
        await Snapshot.save("server-running", MainView().environment(state))
        #expect(state.drawer.terminals.isEmpty && !state.showsDrawer && state.server.phase == .stopped)
        state.generationSelection = .zImage
        state.open(.create)
        let both = [GenerationModel.qwen, .zImage].map { "create --model \($0.id);" }.joined()
        try await waitFor(ran(fake) == both, "the page, shown again")
        #expect(state.page.phase == .ready)
        state.stopTools()
        #expect(state.toolStatus == "Stopping the browser page…")
        try await waitFor(!state.page.running, "the end")
        #expect(state.toolStatus == nil && state.page.failure == nil && !state.busy)
    }

    /// What it says as it fails shows on the page, until it is tried again.
    @Test func aFailureIsSaid() async throws {
        let (fake, state) = try await launched("splash-page-fails")
        defer { state.quit(); try? FileManager.default.removeItem(at: fake.root) }
        try how(fake, "refuses")
        state.open(.create)
        try await waitFor(state.page.failure != nil, "the failure")
        #expect(state.page.failure == .init(title: "The browser page couldn’t open", message: "Another program has port 8100."))
        #expect(state.page.phase == .stopped && !state.showsDrawer)
        await Snapshot.save("server-page-failed", MainView().environment(state))
        try how(fake, "")
        state.open(.create)
        #expect(state.page.failure == nil)
        try await waitFor(state.page.phase == .ready, "the page")
    }

    /// With no ComfyUI to open the app asks for its folder, which the command is then given.
    @Test func aFolderIsAskedForWhereThereIsNoComfyUI() async throws {
        let (fake, state) = try await launched("splash-no-comfyui")
        defer { state.quit(); try? FileManager.default.removeItem(at: fake.root) }
        var asked: [URL?] = []
        state.comfyUI.missing = { asked.append($0) }
        try how(fake, "no ComfyUI")
        state.open(.comfyui)
        try await waitFor(asked == [nil], "the question")
        #expect(state.comfyUI.failure == nil && state.comfyUI.phase == .stopped)
        try how(fake, "")
        let folder = URL(filePath: "/a folder/ComfyUI")
        state.comfyUI.openAgain(in: folder)
        try await waitFor(state.comfyUI.phase == .ready, "ComfyUI")
        let command = "comfyui --model \(GenerationModel.qwen.id)"
        #expect(ran(fake) == "\(command);\(command) --folder /a folder/ComfyUI;")
    }

    /// ComfyUI opens on the workflow that is picked of the model's; each of them is one that Splash
    /// has, and there is one for each that it has.
    @Test func comfyUIOpensOnTheWorkflowPicked() async throws {
        let (fake, state) = try await launched("splash-workflows")
        defer { state.quit(); try? FileManager.default.removeItem(at: fake.root) }
        state.open(.comfyui, workflow: GenerationModel.qwen.workflows[1])
        try await waitFor(state.comfyUI.phase == .ready, "ComfyUI")
        #expect(ran(fake) == "comfyui --preset Qwen-Image-2.1-Turbo-Edit;")
        let folder = Showcase.runtime.root.appending(path: "comfyui/comfyui-splash/example_workflows")
        let shipped = try FileManager.default.contentsOfDirectory(atPath: folder.path(percentEncoded: false))
            .filter { $0.hasSuffix(".json") }.map { String($0.dropLast(".json".count)) }
        let models = state.generationCatalog.models.filter { !$0.isPart }
        #expect(models.flatMap { $0.workflows.map(\.name) }.sorted() == shipped.sorted())
        #expect(GenerationModel.exactVideo.workflows.isEmpty)
    }

    /// Nothing opens before the app has done its checks nor once it quits, and what runs ends with
    /// it.
    @Test func itEndsWithTheApp() async throws {
        let (fake, state) = try await launched("splash-page-quits")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let early = fake.state()
        early.open(.create)
        #expect(early.page.phase == .stopped)
        state.open(.create)
        try await waitFor(state.page.phase == .ready, "the page")
        state.quit()
        try await waitFor(!state.busy, "the end")
        state.open(.create)
        #expect(state.page.phase == .stopped)
    }
}
