import AppKit
import Foundation
import Observation

/// What makes images and videos outside the app, each by a command of `splash`: the page in the
/// browser, and the user's ComfyUI with Splash in it. Neither needs a model that serves. The bar
/// under the image and video models opens them (`GenerationBar`).
enum MediaTool: String {
    case create, comfyui

    /// What a sentence calls it.
    var name: String { self == .create ? "the browser page" : "ComfyUI" }
}

/// One of them, which the app runs out of sight, as it does the server: it opens in the browser by
/// itself, says what it does in a log, and ends with Stop or the app.
@MainActor @Observable
final class ToolRun {
    enum Phase { case stopped, starting, ready, stopping }

    /// Why it didn't open, or ended.
    struct Failure: Equatable {
        let title: String
        let message: String
    }

    let tool: MediaTool
    private(set) var phase = Phase.stopped
    private(set) var failure: Failure?
    /// What it says, which each run begins again.
    let log: URL
    /// Called where no ComfyUI is found, or none in the folder named, for the user to choose its
    /// folder.
    @ObservationIgnored var missing: (URL?) -> Void = { _ in }
    private let runtime: Runtime
    private let shell: () -> Shell
    /// One left running by an app that ended without it gets Ctrl+C.
    let record: ChildRecord
    private var child: ChildProcess?
    /// The command run once more, which shows the one that runs on another model, and ends.
    private var showing: ChildProcess?
    /// What the last run was asked for, and ComfyUI's folder where the user named it.
    private var asked: [String] = []
    private var folder: URL?
    /// The last error it said.
    private var problem: String?
    private var opening: Task<Void, Never>?

    /// The status of a command that finds no ComfyUI (`install/comfyui.py` NOT_FOUND).
    private static let notFound: Int32 = 66

    init(_ tool: MediaTool, runtime: Runtime, log: URL, defaults: UserDefaults, key: String, shell: @escaping () -> Shell) {
        self.tool = tool
        self.runtime = runtime
        self.log = log
        self.shell = shell
        record = ChildRecord(defaults: defaults, key: key, stop: SIGINT, killAfter: .seconds(10))
    }

    var running: Bool { child != nil }

    /// Opens it once more on what it was asked for last, ComfyUI in `folder` where the user names
    /// one.
    func openAgain(in folder: URL? = nil) { open(asked, folder: folder) }

    /// Opens it on what the options `asked` name, a model or a workflow; one that runs already
    /// opens once more. It has what it would have in the user's terminal: their login shell starts
    /// it, whose PATH ComfyUI's own nodes look for programs in.
    func open(_ asked: [String], folder: URL? = nil) {
        guard child == nil || (phase == .ready && showing == nil) else { return }
        self.asked = asked
        let arguments = [tool.rawValue] + asked + (folder.map { ["--folder", $0.path(percentEncoded: false)] } ?? [])
        let command = shell().command(runtime.commandLine(arguments))
        failure = nil
        guard child == nil else {
            showing = try? ChildProcess(command: command, environment: runtime.userEnvironment, log: log) { [weak self] _ in
                self?.showing = nil
            }
            return
        }
        self.folder = folder
        problem = nil
        resetLog(log)
        do {
            child = try record.start(command, environment: runtime.userEnvironment, log: log,
                                     line: { [weak self] in self?.received($0) }, exited: { [weak self] in self?.exited($0) })
            phase = .starting
        } catch {
            failure = Failure(title: unopened, message: error.localizedDescription)
        }
    }

    /// Stops it as Ctrl+C in a terminal does.
    func stop() {
        guard let child, phase != .stopping else { return }
        phase = .stopping
        child.stop(SIGINT, killAfter: .seconds(10))
    }

    func dismissFailure() { failure = nil }

    private var unopened: String { tool == .create ? "The browser page couldn’t open" : "ComfyUI couldn’t open" }

    private func received(_ line: String) {
        if line.hasPrefix("error: ") { problem = String(line.dropFirst("error: ".count)) }
        // Where it is, the last thing that the command says before it serves, or becomes ComfyUI.
        guard opening == nil, line.hasSuffix("Ctrl+C ends it"),
              let address = line.split(separator: " ").first.flatMap({ URL(string: String($0)) }), address.scheme == "http"
        else { return }
        opening = Task { [weak self] in
            while !Task.isCancelled {
                let answer = try? await URLSession.shared.data(from: address).1
                if (answer as? HTTPURLResponse)?.statusCode == 200, !Task.isCancelled {
                    if self?.phase == .starting { self?.phase = .ready }
                    return
                }
                try? await Task.sleep(for: .seconds(0.3))
            }
        }
    }

    private func exited(_ status: Int32) {
        opening?.cancel()
        opening = nil
        child = nil
        let before = phase
        phase = .stopped
        // Of a page that the user has open from a terminal the command shows that one, and ends.
        guard before != .stopping, status != 0 else { return }
        guard status != Self.notFound else { return missing(folder) }
        let said = problem.map { $0.prefix(1).uppercased() + $0.dropFirst() + ($0.hasSuffix(".") ? "" : ".") }
        failure = Failure(title: before == .ready ? "\(tool == .create ? "The browser page" : "ComfyUI") ended unexpectedly" : unopened,
                          message: said ?? "Its log says more.")
    }
}

extension Shell {
    /// Runs `line` as the shell does in a terminal, in its own place.
    func command(_ line: String) -> [String] { [path] + arguments + ["-i", "-l", "-c", "exec " + line] }
}

extension AppState {
    func run(of tool: MediaTool) -> ToolRun { tool == .create ? page : comfyUI }

    /// Opens `tool` on the image or video model picked, ComfyUI on `workflow` where the user picked
    /// one of the model's.
    func open(_ tool: MediaTool, workflow: GenerationModel.Workflow? = nil) {
        guard ready else { return }
        // Of a model whose part for references alone is here, that part.
        let model = generationSelection.flatMap { parts(of: $0).first?.id }
        run(of: tool).open(workflow.map { ["--preset", $0.name] } ?? model.map { ["--model", $0] } ?? [])
    }

    /// What of the two runs, in words; nil while none does.
    var toolStatus: String? {
        let runs = [page, comfyUI]
        if let starting = runs.first(where: { $0.phase == .starting }) { return "Opening \(starting.tool.name)…" }
        if let stopping = runs.first(where: { $0.phase == .stopping }) { return "Stopping \(stopping.tool.name)…" }
        let ready = runs.filter { $0.phase == .ready }.map(\.tool.name)
        guard !ready.isEmpty else { return nil }
        let names = ready.formatted(.list(type: .and))
        return names.prefix(1).uppercased() + names.dropFirst() + (ready.count == 1 ? " is running" : " are running")
    }

    func stopTools() {
        page.stop()
        comfyUI.stop()
    }

    /// Asks for ComfyUI's folder, where none is found, or none in `folder`, and opens it.
    func chooseComfyUI(notIn folder: URL?) {
        guard ready else { return }
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.prompt = "Open"
        panel.message = (folder.map { "“\($0.lastPathComponent)” has no ComfyUI in it." } ?? "Splash found no ComfyUI on this Mac.")
            + " Choose its folder. If you have none, install it from comfy.org first."
        NSApp.activate()
        guard panel.runModal() == .OK, let url = panel.url else { return }
        comfyUI.openAgain(in: url)
    }
}
