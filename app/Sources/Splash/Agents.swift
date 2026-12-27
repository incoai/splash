import Foundation

/// The coding agents `splash AGENT --port PORT` connects to the served model.
enum Agent: String, CaseIterable, Identifiable {
    case claude, codex, dsh, opencode, hermes, pi

    var id: String { rawValue }
    var title: String {
        switch self {
        case .claude: "Claude Code"
        case .codex: "Codex"
        case .dsh: "DeepSeek Harness"
        case .opencode: "OpenCode"
        case .hermes: "Hermes"
        case .pi: "Pi"
        }
    }

    func command(runtime: Runtime, port: Int) -> String {
        runtime.command([rawValue, "--port", String(port)]).map(Self.quoted).joined(separator: " ")
    }

    private static func quoted(_ word: String) -> String {
        "'" + word.replacing("'", with: #"'\''"#) + "'"
    }
}
