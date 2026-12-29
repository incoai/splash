import AppKit
import Darwin
import Foundation
import SwiftTerm
import SwiftUI
import Testing

@testable import Splash

@MainActor
@Suite(.serialized)
struct DrawerTests {
    @Test func closingATerminalEndsItsShellAndWhatItRuns() async throws {
        let (state, folder) = AppState.forTests()
        defer { state.drawer.endAll(); try? FileManager.default.removeItem(at: folder) }
        state.newTerminal()
        let session = try #require(state.drawer.terminals.first)
        let shell = session.view.process.shellPid
        let job = try await Self.run("sleep 1000", in: session)
        state.drawer.close(session.id)
        try await waitFor(Self.gone(shell) && Self.gone(job), seconds: 5)
    }

    @Test func closingATabPicksTheOneAfterOrBefore() throws {
        let (state, folder) = AppState.forTests()
        defer { state.drawer.endAll(); try? FileManager.default.removeItem(at: folder) }
        let drawer = state.drawer
        for _ in 0..<3 { state.newTerminal() }
        let (a, b, c) = (drawer.terminals[0], drawer.terminals[1], drawer.terminals[2])
        #expect(drawer.terminal == c.id)
        drawer.terminal = b.id
        drawer.close(b.id)
        #expect(b.ended && drawer.terminals.map(\.id) == [a.id, c.id] && drawer.terminal == c.id)
        drawer.close(c.id)
        #expect(drawer.terminal == a.id)
        state.newTerminal()
        let d = try #require(drawer.terminals.last)
        drawer.close(a.id)
        #expect(drawer.terminal == d.id)
        drawer.close(d.id)
        #expect(drawer.terminals.isEmpty && drawer.terminal == nil)
        #expect([a, b, c, d].allSatisfy { $0.ended })
    }

    @Test func theDrawerStartsATerminalOnlyWhereItHasNone() {
        let (state, folder) = AppState.forTests()
        defer { state.drawer.endAll(); try? FileManager.default.removeItem(at: folder) }
        state.showDrawer(.logs)
        #expect(state.showsDrawer && state.drawer.terminals.isEmpty)
        state.toggleDrawer()
        #expect(!state.showsDrawer && state.drawer.terminals.isEmpty)
        state.drawer.part = .terminal
        state.toggleDrawer()
        #expect(state.showsDrawer && state.drawer.terminals.count == 1)
        state.toggleDrawer()
        state.toggleDrawer()
        state.showDrawer(.terminal)
        #expect(state.drawer.terminals.count == 1)
    }

    @Test func showLogOpensTheDrawerOnThatLog() {
        let (state, folder) = AppState.forTests()
        defer { try? FileManager.default.removeItem(at: folder) }
        #expect(state.drawer.part == .terminal && state.drawer.log == .server)
        state.showLog(.downloads)
        #expect(state.showsDrawer && state.drawer.part == .logs && state.drawer.log == .downloads)
        #expect(state.drawer.terminals.isEmpty)
        state.drawer.part = .terminal
        state.showLog(.server)
        #expect(state.drawer.part == .logs && state.drawer.log == .server)
        #expect(state.drawer.terminals.isEmpty)
    }

    /// Only the app holds a terminal's master, so that the app's end hangs up every shell.
    @Test func aTerminalsMasterStaysWithTheApp() async throws {
        let (state, folder) = AppState.forTests()
        defer { state.drawer.endAll(); try? FileManager.default.removeItem(at: folder) }
        state.newTerminal()
        state.newTerminal()
        let later = try #require(state.drawer.terminals.last)
        let job = try await Self.run("sleep 1000", in: later)
        #expect(Self.masters(heldBy: getpid()) >= 2)
        #expect(Self.masters(heldBy: later.view.process.shellPid) == 0 && Self.masters(heldBy: job) == 0)
    }

    /// As `|` is Option-7 on a German keyboard.
    @Test func optionTypesWhatTheLayoutGives() async throws {
        let (state, folder) = AppState.forTests()
        let window = Self.window(WithDrawer { Color.clear }.environment(state))
        defer { Self.close(window); state.drawer.endAll(); try? FileManager.default.removeItem(at: folder) }
        state.toggleDrawer()
        let session = try #require(state.drawer.terminals.first)
        try await waitFor(window.firstResponder === session.view)
        let typed = FileManager.default.temporaryDirectory.appending(path: "splash-drawer-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: typed) }
        _ = try await Self.run("tail -n 1 > \(typed.path)", in: session)
        window.sendEvent(try #require(NSEvent.keyEvent(
            with: .keyDown, location: .zero, modifierFlags: .option, timestamp: 0, windowNumber: window.windowNumber,
            context: nil, characters: "|", charactersIgnoringModifiers: "7", isARepeat: false, keyCode: 0x1A)))
        session.view.send(txt: "\n\u{4}")
        try await waitFor(!((try? Data(contentsOf: typed)) ?? Data()).isEmpty)
        #expect(try String(contentsOf: typed, encoding: .utf8) == "|\n")
    }

    @Test func aTerminalRunsAProgramWhileOneHasIt() async throws {
        let (state, folder) = AppState.forTests()
        defer { state.drawer.endAll(); try? FileManager.default.removeItem(at: folder) }
        state.newTerminal()
        state.newTerminal()
        let busy = try #require(state.drawer.terminals.first)
        let idle = try #require(state.drawer.terminals.last)
        #expect(state.drawer.runningPrograms == 0 && state.quitCost.message == nil)
        _ = try await Self.run("sleep 1000", in: busy)
        try await waitFor(busy.runsProgram, "the program to have the terminal")
        #expect(!idle.runsProgram && state.drawer.runningPrograms == 1)
        #expect(state.quitCost.message == "A terminal is running a program.")
        state.drawer.askToClose(busy.id)
        #expect(state.drawer.closing == busy.id && !busy.ended)
        state.drawer.closing = nil
        state.drawer.askToClose(idle.id)
        #expect(state.drawer.closing == nil && idle.ended && state.drawer.terminals.map(\.id) == [busy.id])
        state.drawer.close(busy.id)
        #expect(!busy.runsProgram && state.drawer.runningPrograms == 0)
    }

    @Test func closingTheLastTerminalClosesTheDrawer() throws {
        let (state, folder) = AppState.forTests()
        defer { state.drawer.endAll(); try? FileManager.default.removeItem(at: folder) }
        state.toggleDrawer()
        let only = try #require(state.drawer.terminals.first)
        state.drawer.close(only.id)
        #expect(!state.showsDrawer)
        state.newTerminal()
        state.showDrawer(.logs)
        state.drawer.close(try #require(state.drawer.terminals.first).id)
        #expect(state.showsDrawer && state.drawer.part == .logs)
    }

    @Test func aShellThatExitsCleanlyTakesItsTab() async throws {
        let (state, folder) = AppState.forTests()
        defer { state.drawer.endAll(); try? FileManager.default.removeItem(at: folder) }
        state.newTerminal()
        state.newTerminal()
        let (clean, failing) = (state.drawer.terminals[0], state.drawer.terminals[1])
        clean.view.send(txt: "exit\n")
        failing.view.send(txt: "exit 3\n")
        try await waitFor(failing.ended && clean.ended, seconds: 10)
        try await waitFor(state.drawer.terminals.map(\.id) == [failing.id])
    }

    @Test func aLineTypedAsATerminalStartsShowsOnceAtThePrompt() async throws {
        let (state, folder) = AppState.forTests()
        defer { state.drawer.endAll(); try? FileManager.default.removeItem(at: folder) }
        let session = TerminalSession(shell: .bare, environment: ["HOME": NSHomeDirectory(), "PATH": "/usr/bin:/bin"],
                                      typing: "echo typed-$((6 * 7))")
        state.drawer.add(session)
        func screen() -> String { String(decoding: session.view.getTerminal().getBufferAsData(), as: UTF8.self) }
        try await waitFor(screen().contains("typed-42"), seconds: 10)
        #expect(screen().components(separatedBy: "echo typed-").count == 2)
    }

    /// A host at the far end of ssh prints as a program does.
    @Test func aProgramSetsTheClipboardButCannotReadIt() {
        let session = TerminalSession(shell: Shell(path: "/usr/bin/true", arguments: [], name: "true"), environment: [:])
        defer { session.end() }
        let clipboard = Clipboard()
        session.view.terminalDelegate = clipboard
        session.view.feed(text: "\u{1b}]52;c;\(Data("copied".utf8).base64EncodedString())\u{7}\u{1b}]52;c;?\u{7}")
        #expect(clipboard.copied == ["copied"] && clipboard.sent.isEmpty)
    }

    @Test func quittingEndsEveryShell() async throws {
        let (state, folder) = AppState.forTests()
        defer { try? FileManager.default.removeItem(at: folder) }
        state.newTerminal()
        state.newTerminal()
        let shells = state.drawer.terminals.map(\.view.process.shellPid)
        state.quit()
        #expect(state.drawer.terminals.allSatisfy { $0.ended })
        try await waitFor(shells.allSatisfy(Self.gone), seconds: 5)
    }

    @Test func theTerminalsGetTheAppsEnvironmentWithoutTheServersKey() {
        let kept = ["SPLASH_API_KEY", "SPLASH_RUNTIME"].map { ($0, ProcessInfo.processInfo.environment[$0]) }
        defer {
            for (name, value) in kept {
                if let value { setenv(name, value, 1) } else { unsetenv(name) }
            }
        }
        setenv("SPLASH_API_KEY", "secret", 1)
        setenv("SPLASH_RUNTIME", kept[1].1 ?? Showcase.runtime.root.path, 1)
        let runtime = Showcase.runtime
        let user = runtime.userEnvironment
        #expect(user["SPLASH_API_KEY"] == nil && user["SPLASH_RUNTIME"] == nil && user["PYTHONNOUSERSITE"] == nil)
        #expect(user["HOME"] == ProcessInfo.processInfo.environment["HOME"])
        #expect(runtime.environment["SPLASH_API_KEY"] == nil && runtime.environment["PYTHONNOUSERSITE"] == "1")
    }

    /// Foundation gives the app's home whatever HOME says; the terminals keep the HOME the app was given.
    @Test func theProgramsKeepTheirDataInTheAppsHome() {
        let given = ProcessInfo.processInfo.environment["HOME"]
        defer { if let given { setenv("HOME", given, 1) } else { unsetenv("HOME") } }
        setenv("HOME", "/tmp/splash-elsewhere", 1)
        let runtime = Runtime(root: URL(filePath: "/tmp/runtime"))
        #expect(runtime.environment["HOME"] == URL.homeDirectory.path && URL.homeDirectory.path != "/tmp/splash-elsewhere")
        #expect(runtime.userEnvironment["HOME"] == "/tmp/splash-elsewhere")
    }

    /// As the runtime's own `install/paths.py` resolves them.
    @Test func theAppReadsTheDataWhereTheRuntimeWritesIt() throws {
        let given = ProcessInfo.processInfo.environment["SPLASH_DATA_DIR"]
        defer { if let given { setenv("SPLASH_DATA_DIR", given, 1) } else { unsetenv("SPLASH_DATA_DIR") } }
        unsetenv("SPLASH_DATA_DIR")
        let made = FileManager.default.temporaryDirectory.appending(path: "splash-data-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: made, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: made) }
        // paths.py resolves the tree it is in.
        let real = try #require(realpath(made.path, nil))
        defer { free(real) }
        let folder = URL(filePath: String(cString: real))
        let script = "import json, sys\nsys.path.insert(0, sys.argv[1])\nfrom install import paths\n"
            + "print(json.dumps([str(paths.MODELS), str(paths.RUNTIME)]))\n"
        /// The models and the locks by `runtime`'s paths.py; nil where it refuses to start.
        func runtimesOwn(_ runtime: Runtime) throws -> [String]? {
            let paths = Process()
            paths.executableURL = URL(filePath: "/usr/bin/python3")
            paths.arguments = ["-I", "-c", script, runtime.root.path]
            paths.environment = runtime.environment
            let output = Pipe()
            paths.standardOutput = output
            paths.standardError = FileHandle.nullDevice
            try paths.run()
            let said = output.fileHandleForReading.readDataToEndOfFile()
            paths.waitUntilExit()
            return paths.terminationStatus == 0 ? try JSONDecoder().decode([String].self, from: said) : nil
        }
        // Where this names the home, as for a test kept from the user's, Foundation gives every user's as the same.
        let othersHome = ProcessInfo.processInfo.environment["CFFIXED_USER_HOME"] == nil ? ["~nobody/data"] : []
        for packaged in [false, true] {
            let root = folder.appending(path: packaged ? "release" : "checkout")
            try FileManager.default.createDirectory(at: root.appending(path: "install"), withIntermediateDirectories: true)
            try FileManager.default.copyItem(at: Showcase.runtime.root.appending(path: "install/paths.py"),
                                             to: root.appending(path: "install/paths.py"))
            if packaged { try Data("{}".utf8).write(to: root.appending(path: "release.json")) }
            let unnamed = Runtime(root: root)
            for named in [nil, "", folder.appending(path: "data").path, "~/data", "~"] + othersHome {
                let runtime = Runtime(root: root)
                if let named { runtime.shellSettings.set(["SPLASH_DATA_DIR": named]) }
                let own = try runtimesOwn(runtime)
                #expect(own == [runtime.models.path(percentEncoded: false), runtime.locks.path(percentEncoded: false)],
                        "packaged \(packaged), SPLASH_DATA_DIR \(named ?? "left out")")
                #expect(runtime.locks == unnamed.locks, "packaged \(packaged), SPLASH_DATA_DIR \(named ?? "left out")")
            }
            setenv("SPLASH_DATA_DIR", "~/data", 1)
            #expect(Runtime(root: root).models == URL.homeDirectory.appending(path: "data/models"))
            unsetenv("SPLASH_DATA_DIR")
            for relative in ["data", "./data", "~nosuchuser-splash/data"] {
                let runtime = Runtime(root: root)
                runtime.shellSettings.set(["SPLASH_DATA_DIR": relative])
                #expect(try runtimesOwn(runtime) == nil)
            }
        }
    }

    @Test func theProgramsGetTheLoginShellsHuggingFaceSettings() async throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "splash-zdotdir-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let zsh = Shell(path: "/bin/zsh", arguments: [], name: "zsh")
        var environment = ProcessInfo.processInfo.environment.filter { !Runtime.takesShellSetting($0.key) }
        environment["ZDOTDIR"] = folder.path
        try """
            echo a greeting
            export HF_HUB_CACHE=/Volumes/Models/hub HUGGINGFACE_HUB_VERBOSITY=info OTHER=1
            export HUGGING_FACE_HUB_TOKEN=hf_fake XDG_CACHE_HOME=/Volumes/Cache SECRET=fake-secret
            export NOTES=$'a line\\nHF_LEAK=fake-leak' SPLASH_DATA_DIR=/Volumes/Splash SPLASH_PORT=8001
            export https_proxy=http://127.0.0.1:7890 NO_PROXY=.corp PROXY_TOKEN=fake-secret

            """.write(to: folder.appending(path: ".zshrc"), atomically: true, encoding: .utf8)
        let settings = try #require(await Runtime.readShellSettings(zsh, environment: environment))
        #expect(settings == ["HF_HUB_CACHE": "/Volumes/Models/hub", "HUGGINGFACE_HUB_VERBOSITY": "info",
                             "HUGGING_FACE_HUB_TOKEN": "hf_fake", "XDG_CACHE_HOME": "/Volumes/Cache",
                             "SPLASH_DATA_DIR": "/Volumes/Splash", "https_proxy": "http://127.0.0.1:7890",
                             "NO_PROXY": ".corp"])
        let runtime = Runtime(root: folder)
        runtime.shellSettings.set(settings)
        #expect(runtime.environment["HF_HUB_CACHE"] == "/Volumes/Models/hub" && runtime.environment["OTHER"] == nil)
        let filter = Process()
        filter.executableURL = URL(filePath: "/bin/sh")
        filter.arguments = ["-c", Runtime.shellSettingsCommand]
        filter.environment = ["HF_TOKEN": "hf_fake", "HF_NOTE": "one\ntwo", "SECRET": "fake-secret",
                              "NOTES": "a line\nHF_LEAK=fake-leak", "XDG_CACHE_HOMES": "/elsewhere"]
        let given = Pipe()
        filter.standardOutput = given
        try filter.run()
        let records = given.fileHandleForReading.readDataToEndOfFile().split(separator: 0).map { String(decoding: $0, as: UTF8.self) }
        filter.waitUntilExit()
        #expect(Set(records) == ["HF_TOKEN=hf_fake", "HF_NOTE=one\ntwo"] && records.count == 2)
        try "sleep 30\n".write(to: folder.appending(path: ".zshrc"), atomically: true, encoding: .utf8)
        let start = ContinuousClock.now
        #expect(await Runtime.readShellSettings(zsh, environment: environment, limit: .milliseconds(500)) == nil)
        #expect(ContinuousClock.now - start < .seconds(5))
        // One that ends early sets none.
        try "exit 3\n".write(to: folder.appending(path: ".zshrc"), atomically: true, encoding: .utf8)
        #expect(await Runtime.readShellSettings(zsh, environment: environment) == [:])
        let output = Data("motd\0SPLASH-SHELL-SETTINGS\0HF_HOME=/h\0PATH=/bin\0HF_TOKEN=a=b\0XDG_CACHE_HOME=/c\0SPLASH-SHELL-SETTINGS\0after".utf8)
        #expect(Runtime.shellSettings(in: output, between: "SPLASH-SHELL-SETTINGS") == ["HF_HOME": "/h", "HF_TOKEN": "a=b", "XDG_CACHE_HOME": "/c"])
    }

    @Test func theLaunchWaitsForASlowLoginShellOrSaysItDidNot() async throws {
        let fake = try FakeRuntime("splash-slow-shell", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let models = fake.root.appending(path: "elsewhere").path
        let slow = fake.root.appending(path: "slow-shell")
        try "#!/bin/zsh -f\nsleep 6\nexport SPLASH_DATA_DIR='\(models)'\neval \"${@[-1]}\"\n"
            .write(to: slow, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: slow.path)
        func state() -> AppState {
            AppState(runtime: Runtime(root: fake.root), folders: .init(logs: fake.root, chats: fake.chats), keychain: MemoryKeychain(),
                     defaults: .kept(in: fake.root), shell: { Shell(path: slow.path, arguments: [], name: "slow") })
        }
        let patient = state()
        defer { patient.quit() }
        let waits = Seen { patient.launchWait }
        await patient.launch()
        #expect(patient.launched && !patient.shellCutShort && patient.runtime.environment["SPLASH_DATA_DIR"] == models)
        #expect(waits.values == [nil, "Waiting for your login shell…", nil])
        let hurried = state()
        defer { hurried.quit() }
        await hurried.launch(shellLimit: .milliseconds(500))
        #expect(hurried.launched && hurried.shellCutShort && hurried.runtime.shellSettings.values.isEmpty)
    }

    @Test func aTerminalRunsTheLoginShellOrElseSHELLOrZsh() {
        let named = Shell.login("/bin/bash", environment: ["SHELL": "/bin/ksh"])
        #expect(named.path == "/bin/bash" && named.arguments.isEmpty && named.name == "-bash")
        let fromSHELL = Shell.login(nil, environment: ["SHELL": "/bin/ksh"])
        #expect(fromSHELL.path == "/bin/ksh" && fromSHELL.name == "-ksh")
        let zsh = Shell.login(nil, environment: [:])
        #expect(zsh.path == "/bin/zsh" && zsh.name == "-zsh")
        #expect(FileManager.default.isExecutableFile(atPath: Shell.login.path))
    }

    @Test func whatTheAppStartsEndsOnSIGTERM() async throws {
        var before = sigaction()
        sigaction(SIGTERM, nil, &before)
        defer { sigaction(SIGTERM, &before, nil) }
        AppDelegate.catchTerminate()
        let arguments: [UnsafeMutablePointer<CChar>?] = [strdup("sleep"), strdup("30"), nil]
        defer { arguments.forEach { free($0) } }
        var pid: pid_t = 0
        try #require(posix_spawn(&pid, "/bin/sleep", nil, nil, arguments, environ) == 0)
        var status: Int32 = 0
        var reaped = false
        defer { if !reaped { kill(pid, SIGKILL); waitpid(pid, nil, 0) } }
        kill(pid, SIGTERM)
        try await waitFor({ reaped = waitpid(pid, &status, WNOHANG) == pid; return reaped }(), seconds: 5)
        #expect(status & 0x7f == SIGTERM)
    }

    @Test func closingTheDrawerKeepsItsTerminalsSize() async throws {
        let (state, folder) = AppState.forTests()
        let window = Self.window(WithDrawer { Color.clear }.environment(state))
        defer { Self.close(window); state.drawer.endAll(); try? FileManager.default.removeItem(at: folder) }
        state.toggleDrawer()
        let session = try #require(state.drawer.terminals.first)
        try await waitFor(session.view.window === window)
        // Past the slide.
        try await Task.sleep(for: .seconds(1))
        Self.update(window)
        let rows = session.view.getTerminal().rows
        #expect(rows > 10)
        state.toggleDrawer()
        // Past the slide.
        try await Task.sleep(for: .seconds(1))
        Self.update(window)
        #expect(!state.showsDrawer && session.view.getTerminal().rows == rows)
    }

    @Test func theTerminalShownHasTheKeyboardAndWhatHidesGivesItUp() async throws {
        let (state, folder) = AppState.forTests()
        let window = Self.window(WithDrawer { Color.clear }.environment(state))
        defer { Self.close(window); state.drawer.endAll(); try? FileManager.default.removeItem(at: folder) }
        state.toggleDrawer()
        let first = try #require(state.drawer.terminals.first)
        try await waitFor(window.firstResponder === first.view)
        state.newTerminal()
        let second = try #require(state.drawer.terminals.last)
        try await waitFor(window.firstResponder === second.view)
        state.drawer.terminal = first.id
        try await waitFor(window.firstResponder === first.view)
        state.toggleDrawer()
        try await waitFor(window.firstResponder === window)
        state.toggleDrawer()
        try await waitFor(window.firstResponder === first.view)
        state.showDrawer(.logs)
        try await waitFor(Self.textView(in: window) != nil)
        let log = try #require(Self.textView(in: window))
        try await waitFor(window.firstResponder === log)
        state.drawer.log = .downloads
        try await waitFor(state.drawer.logText !== log && window.firstResponder === state.drawer.logText)
        state.toggleDrawer()
        try await waitFor(window.firstResponder === window)
    }

    @Test func hidingTheDrawerTakesTheKeyboardOnlyFromIt() async throws {
        let (state, folder) = AppState.forTests()
        let window = Self.window(WithDrawer { Color.clear }.environment(state))
        defer { Self.close(window); state.drawer.endAll(); try? FileManager.default.removeItem(at: folder) }
        state.toggleDrawer()
        let terminal = try #require(state.drawer.terminals.first)
        try await waitFor(window.firstResponder === terminal.view)
        // Above the drawer, as the chat search is.
        let content = try #require(window.contentView)
        let field = NSTextField(frame: NSRect(x: 0, y: content.isFlipped ? 0 : content.bounds.maxY - 22, width: 120, height: 22))
        content.addSubview(field)
        #expect(window.makeFirstResponder(field))
        state.toggleDrawer()
        // Past the slide.
        try await Task.sleep(for: .seconds(1))
        #expect((window.firstResponder as? NSTextView)?.isFieldEditor == true)
        // The content itself holds it for a control reached with Tab.
        state.toggleDrawer()
        try await waitFor(window.firstResponder === terminal.view)
        #expect(window.makeFirstResponder(content))
        state.toggleDrawer()
        try await Task.sleep(for: .seconds(1))
        #expect(window.firstResponder === content)
    }

    @Test func findShowsTheFindBarOfTheLogTheDrawerShows() async throws {
        let (state, folder) = AppState.forTests()
        let window = Self.window(WithDrawer { Color.clear }.environment(state))
        defer { Self.close(window); state.drawer.endAll(); try? FileManager.default.removeItem(at: folder) }
        // Open before the logs show: off the screen, the window may not run the drawer's slide.
        state.toggleDrawer()
        let terminal = try #require(state.drawer.terminals.first)
        try await waitFor(window.firstResponder === terminal.view)
        state.showDrawer(.logs)
        try await waitFor(Self.textView(in: window) != nil)
        let log = try #require(Self.textView(in: window))
        try await waitFor(window.firstResponder === log)
        window.makeFirstResponder(nil)
        state.drawer.find()
        #expect(log.enclosingScrollView?.isFindBarVisible == true)
        #expect((window.firstResponder as? NSTextView)?.isFieldEditor == true)
    }

    @Test func aLogShowsTheLinesOfItsLast512KBThenWhatIsWritten() async throws {
        // 12 bytes a line: the last 512 KiB of 600,000 start inside line 6,310.
        let (folder, file) = try Self.log((1...50_000).map(Self.line).joined())
        let window = Self.window(LogText(url: file))
        defer { Self.close(window); try? FileManager.default.removeItem(at: folder) }
        let text = try await Self.shownText(in: window)
        #expect(text.string == (6_311...50_000).map(Self.line).joined())
        try Self.append("appended\n", to: file)
        try await waitFor(text.string.hasSuffix("line 050000\nappended\n"))
    }

    @Test func aCharacterWrittenInTwoPartsShowsWhole() async throws {
        let (folder, file) = try Self.log("first\n")
        let window = Self.window(LogText(url: file))
        defer { Self.close(window); try? FileManager.default.removeItem(at: folder) }
        let text = try await Self.shownText(in: window)
        let dot = Array("·".utf8)
        try Self.append(Data("second\nStarted ".utf8) + dot.prefix(1), to: file)
        try await waitFor(text.string.contains("second\n"))
        try Self.append(Data(dot.dropFirst()) + Data(" a/b\n".utf8), to: file)
        try await waitFor(text.string.hasSuffix(" a/b\n"))
        #expect(text.string == "first\nsecond\nStarted · a/b\n")
    }

    @Test func aLogReadInPartsGivesWholeLines() {
        let dot = Array("·".utf8)
        var lines = LogLines()
        #expect(lines.take(Data("a\nb".utf8) + dot.prefix(1)) == Data("a\n".utf8))
        #expect(lines.unfinished == Data("b".utf8))
        #expect(lines.take(Data(dot.dropFirst()) + Data("c\nd".utf8)) == Data("b·c\n".utf8))
        #expect(lines.rest() == Data("d".utf8) && lines.rest().isEmpty)
        var inside = LogLines(inside: true)
        #expect(inside.take(Data("ne beg".utf8)).isEmpty && inside.unfinished.isEmpty)
        #expect(inside.take(Data("un before\nnext\nla".utf8)) == Data("next\n".utf8))
        #expect(inside.rest() == Data("la".utf8))
    }

    @Test func aLogTailGivesEachLineOnceItEnds() async throws {
        let (folder, file) = try Self.log("")
        defer { try? FileManager.default.removeItem(at: folder) }
        var lines: [String] = []
        let tail = try #require(LogTail(file) { lines.append($0) })
        let dot = Array("·".utf8)
        try Self.append(Data("first\n\nStarted ".utf8) + dot.prefix(1), to: file)
        try await waitFor(lines == ["first"])
        try Self.append(Data(dot.dropFirst()) + Data(" a/b\nlast".utf8), to: file)
        try await waitFor(lines.count == 2)
        tail.finish()
        #expect(lines == ["first", "Started · a/b", "last"])
    }

    @Test func aStartsLogGoesOnUnderTheStartsBeforeIt() async throws {
        let (folder, file) = try Self.log("an earlier start\nits failure")
        defer { try? FileManager.default.removeItem(at: folder) }
        let start = beginLog(file, heading: "── Starting a/b")
        #expect(try String(contentsOf: file, encoding: .utf8) == "an earlier start\nits failure\n\n── Starting a/b\n")
        var lines: [String] = []
        let tail = try #require(LogTail(file, from: start) { lines.append($0) })
        try Self.append("its first line\n", to: file)
        try await waitFor(lines == ["its first line"])
        tail.finish()
        #expect(lines == ["its first line"])
        beginLog(file, heading: "── Starting c/d", kept: 24)
        #expect(try String(contentsOf: file, encoding: .utf8) == "its first line\n\n── Starting c/d\n")
    }

    @Test func aStartReadsOnlyTheEndOfALongLog() throws {
        let (folder, file) = try Self.log("")
        defer { try? FileManager.default.removeItem(at: folder) }
        // 4 GiB, all but its last line a hole, which reading would fill.
        let handle = try FileHandle(forWritingTo: file)
        try handle.truncate(atOffset: 4 << 30)
        try handle.seekToEnd()
        try handle.write(contentsOf: Data("\nthe run's last line\n".utf8))
        try handle.close()
        let start = beginLog(file, heading: "── Starting a/b", kept: 1 << 20)
        #expect(try Data(contentsOf: file) == Data("the run's last line\n\n── Starting a/b\n".utf8))
        #expect(start == UInt64(try Data(contentsOf: file).count))
        let number = try FileManager.default.attributesOfItem(atPath: file.path)[.systemFileNumber] as? Int
        let next = beginLog(file, heading: "── Starting c/d", kept: 1 << 20)
        #expect(try String(contentsOf: file, encoding: .utf8)
            == "the run's last line\n\n── Starting a/b\n\n── Starting c/d\n")
        #expect(next == UInt64(try Data(contentsOf: file).count))
        #expect(try FileManager.default.attributesOfItem(atPath: file.path)[.systemFileNumber] as? Int == number)
    }

    @Test func aLogKeepsAtMostTheLinesOfItsLast512KCharactersAsItGrows() async throws {
        let (folder, file) = try Self.log((1...50_000).map(Self.line).joined())
        let window = Self.window(LogText(url: file))
        defer { Self.close(window); try? FileManager.default.removeItem(at: folder) }
        let text = try await Self.shownText(in: window)
        try Self.append((50_001...60_000).map(Self.line).joined(), to: file)
        try await waitFor(text.string.hasSuffix(Self.line(60_000)))
        // Shown from line 6,311, 644,280 characters: the last 448 Ki start inside line 21,771.
        #expect(text.string == (21_772...60_000).map(Self.line).joined())
    }

    @Test func aLogAtItsEndShowsEachLineThereAsItIsWritten() async throws {
        let (folder, file) = try Self.log((1...2_000).map(Self.wrappingLine).joined())
        let window = Self.window(LogText(url: file))
        defer { Self.close(window); try? FileManager.default.removeItem(at: folder) }
        let text = try await Self.shownText(in: window)
        Self.update(window)
        #expect(Self.endInView(text))
        for (number, written) in [(2_001, "line 2001\n"), (2_002, "line 2002 being"), (2_002, " written\n")] {
            try Self.append(written, to: file)
            try await waitFor(text.string.hasSuffix(written), "line \(number)")
            Self.update(window)
            #expect(Self.endInView(text), "line \(number)")
        }
        #expect(text.string.hasSuffix("line 2001\nline 2002 being written\n"))
    }

    @Test func aLogScrolledUpStaysWhereItIsAsLinesAreWritten() async throws {
        let (folder, file) = try Self.log((1...2_000).map(Self.wrappingLine).joined())
        let window = Self.window(LogText(url: file))
        defer { Self.close(window); try? FileManager.default.removeItem(at: folder) }
        let text = try await Self.shownText(in: window)
        let clip = try #require(text.enclosingScrollView?.contentView)
        Self.update(window)
        clip.scroll(to: NSPoint(x: 0, y: text.bounds.maxY - clip.bounds.height - 300))
        Self.update(window)
        let shown = Self.shownLines(text), origin = clip.bounds.origin
        for written in ["line 2001\n", "line 2002 being", " written\n"] {
            try Self.append(written, to: file)
            try await waitFor(text.string.hasSuffix(written))
            Self.update(window)
            #expect(Self.shownLines(text) == shown && clip.bounds.origin == origin, "\(written)")
        }
    }

    @Test func aLogScrolledUpStaysOnItsLinesAsTheOldestGo() async throws {
        let (folder, file) = try Self.log((1...50_000).map(Self.line).joined())
        let window = Self.window(LogText(url: file))
        defer { Self.close(window); try? FileManager.default.removeItem(at: folder) }
        let text = try await Self.shownText(in: window)
        let clip = try #require(text.enclosingScrollView?.contentView)
        Self.update(window)
        clip.scroll(to: NSPoint(x: 0, y: text.bounds.midY))
        Self.update(window)
        let shown = Self.shownLines(text)
        try Self.append((50_001...51_000).map(Self.line).joined(), to: file)
        try await waitFor(text.string.hasSuffix(Self.line(51_000)))
        Self.update(window)
        // Shown from line 6,311, 536,280 characters: the last 448 Ki start inside line 12,771.
        #expect(text.string.hasPrefix(Self.line(12_772)))
        #expect(Self.shownLines(text) == shown)
    }

    @Test func aLogWrittenAgainFromItsStartShowsOnlyWhatIsNew() async throws {
        let (folder, file) = try Self.log(String(repeating: "an older line\n", count: 100))
        let window = Self.window(LogText(url: file))
        defer { Self.close(window); try? FileManager.default.removeItem(at: folder) }
        let text = try await Self.shownText(in: window)
        let handle = try FileHandle(forWritingTo: file)
        try handle.truncate(atOffset: 0)
        try handle.write(contentsOf: Data("emptied\n".utf8))
        try handle.close()
        try await waitFor(text.string == "emptied\n")
        resetLog(file)
        try Self.append("replaced\n", to: file)
        try await waitFor(text.string == "replaced\n")
    }

    @Test func aLogNotWrittenYetShowsWhatIsWrittenOnceItIs() async throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "splash-drawer-\(UUID().uuidString)")
        let file = folder.appending(path: "Logs/Splash/server.log")
        let window = Self.window(LogText(url: file))
        defer { Self.close(window); try? FileManager.default.removeItem(at: folder) }
        try await waitFor(Self.textView(in: window) != nil)
        let text = try #require(Self.textView(in: window))
        resetLog(file)
        try Self.append("started\n", to: file)
        try await waitFor(text.string == "started\n")
    }

    @Test func findShowsTheFindBarOfTheLogWithTheKeyboard() async throws {
        let (folder, file) = try Self.log("a line to find\n")
        let window = Self.window(LogText(url: file))
        defer { Self.close(window); try? FileManager.default.removeItem(at: folder) }
        let text = try await Self.shownText(in: window)
        let scroll = try #require(text.enclosingScrollView)
        window.makeFirstResponder(text)
        #expect(!scroll.isFindBarVisible)
        window.firstResponder?.showFindBar()
        #expect(scroll.isFindBarVisible)
    }

    private static func window<V: View>(_ view: V) -> NSWindow {
        _ = NSApplication.shared
        let window = NSWindow(contentViewController: NSHostingController(rootView: view))
        window.setContentSize(CGSize(width: 800, height: 600))
        window.setFrameOrigin(NSPoint(x: -30000, y: -30000))
        window.orderFrontRegardless()
        return window
    }

    private static func close(_ window: NSWindow) {
        window.contentViewController = nil
        window.orderOut(nil)
    }

    private static func update(_ window: NSWindow) {
        window.contentView?.layoutSubtreeIfNeeded()
        window.displayIfNeeded()
    }

    private static func textView(in window: NSWindow) -> NSTextView? {
        func textViews(in view: NSView) -> [NSTextView] {
            view.subviews.flatMap { ($0 as? NSTextView).map { [$0] } ?? textViews(in: $0) }
        }
        return window.contentView.flatMap { textViews(in: $0).first { !$0.isFieldEditor } }
    }

    private static func shownText(in window: NSWindow) async throws -> NSTextView {
        try await waitFor(textView(in: window).map { !$0.string.isEmpty } ?? false)
        return try #require(textView(in: window))
    }

    private static func endInView(_ text: NSTextView) -> Bool {
        text.visibleRect.maxY >= text.bounds.maxY - 1
    }

    private static func shownLines(_ text: NSTextView) -> [String] {
        let visible = text.visibleRect, string = text.string as NSString
        return [visible.minY + 1, visible.maxY - 1].map { y in
            let index = text.characterIndexForInsertion(at: NSPoint(x: 20, y: y))
            return string.substring(with: string.lineRange(for: NSRange(location: min(index, string.length - 1), length: 0)))
        }
    }

    private static func wrappingLine(_ number: Int) -> String {
        "line \(number)" + (number % 7 == 0 ? String(repeating: " wrapping", count: 40) : "") + "\n"
    }

    private static func log(_ text: String) throws -> (URL, URL) {
        let folder = FileManager.default.temporaryDirectory.appending(path: "splash-drawer-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let file = folder.appending(path: "test.log")
        try Data(text.utf8).write(to: file)
        return (folder, file)
    }

    /// 12 bytes a line.
    private static func line(_ number: Int) -> String {
        String(format: "line %06d\n", number)
    }

    private static func append(_ text: String, to file: URL) throws {
        try append(Data(text.utf8), to: file)
    }

    private static func append(_ data: Data, to file: URL) throws {
        let handle = try FileHandle(forWritingTo: file)
        try handle.seekToEnd()
        try handle.write(contentsOf: data)
        try handle.close()
    }

    private static func run(_ command: String, in session: TerminalSession) async throws -> pid_t {
        let shell = session.view.process.shellPid
        let program = String(command.prefix { $0 != " " })
        let deadline = ContinuousClock.now + .seconds(20)
        while true {
            session.view.send(txt: command + "\n")
            for _ in 0..<100 {
                if let job = children(of: shell).first(where: { name(of: $0) == program }) { return job }
                try #require(ContinuousClock.now < deadline, "the shell ran nothing")
                try await Task.sleep(for: .milliseconds(20))
            }
        }
    }

    private static func children(of pid: pid_t) -> [pid_t] {
        var pids = [pid_t](repeating: 0, count: 64)
        let count = proc_listchildpids(pid, &pids, Int32(pids.count * MemoryLayout<pid_t>.size))
        return Array(pids.prefix(Int(max(count, 0))))
    }

    private static func name(of pid: pid_t) -> String {
        var name = [CChar](repeating: 0, count: 256)
        proc_name(pid, &name, UInt32(name.count))
        return String(cString: name)
    }

    private static func masters(heldBy pid: pid_t) -> Int {
        var open = [proc_fdinfo](repeating: proc_fdinfo(), count: 4096)
        let bytes = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, &open, Int32(open.count * MemoryLayout<proc_fdinfo>.stride))
        return open.prefix(Int(bytes) / MemoryLayout<proc_fdinfo>.stride).count { descriptor in
            var file = vnode_fdinfowithpath()
            let size = Int32(MemoryLayout<vnode_fdinfowithpath>.stride)
            guard proc_pidfdinfo(pid, descriptor.proc_fd, PROC_PIDFDVNODEPATHINFO, &file, size) == size else { return false }
            return withUnsafeBytes(of: file.pvip.vip_path) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) } == "/dev/ptmx"
        }
    }

    private static func gone(_ pid: pid_t) -> Bool {
        kill(pid, 0) != 0 && errno == ESRCH
    }
}

extension DrawerTests {
    /// Each frame drawn while the drawer slides shows the control bar and the tabs as they end up, moved as one.
    @Test func theDrawerSlidesWithWhatIsAboveItAndInIt() async throws {
        let fake = try FakeRuntime("splash-drawer-slide", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = try await ServerScreenTests.launchedWithModels(fake)
        defer { state.quit() }
        state.options["--port"] = String(fake.port)
        for step in ["loaded", "warm"] { FileManager.default.createFile(atPath: fake.root.appending(path: step).path, contents: nil) }
        state.start("unsloth/flint-GGUF:UD-Q4_K_XL")
        try await waitFor(state.server.phase == .ready, "ready")
        let window = await Snapshot.window(MainView().environment(state), size: CGSize(width: 1120, height: 780), appearance: .aqua)
        defer { window.orderOut(nil); state.drawer.endAll() }
        pump(0.5)
        /// Each pixel row of the window as a hash, from the top.
        func rows() throws -> [Int] {
            let frame = try #require(window.contentView?.superview)
            let bitmap = try #require(frame.bitmapImageRepForCachingDisplay(in: frame.bounds))
            frame.cacheDisplay(in: frame.bounds, to: bitmap)
            let data = try #require(bitmap.bitmapData)
            return (0..<bitmap.pixelsHigh).map { Data(bytes: data + $0 * bitmap.bytesPerRow, count: bitmap.bytesPerRow).hashValue }
        }
        func frames(of change: () -> Void) throws -> (drawn: [[Int]], after: [Int]) {
            let before = try rows()
            change()
            var drawn: [[Int]] = []
            for _ in 0..<15 {
                pump(0.02)
                drawn.append(try rows())
            }
            pump(1)
            return (drawn.filter { $0 != before }, try rows())
        }
        let scale = CGFloat(try rows().count) / window.frame.height
        let opening = try frames { state.toggleDrawer() }
        // From the control bar's last 60 points to the divider under the drawer's tabs.
        let edge = Int((window.frame.height - min(state.drawerHeight, 280)) * scale)
        let band = Array(opening.after[(edge - Int(60 * scale))..<(edge + Int(38 * scale))])
        /// The share of the band `frame` shows, moved down to where it shows most of it.
        func shown(in frame: [Int]) -> Double {
            let start = edge - Int(60 * scale)
            return (0...Int(300 * scale)).map { offset in
                let compared = band.indices.filter { start + offset + $0 < frame.count }
                guard compared.count >= Int(20 * scale) else { return 0 }
                return Double(compared.count { band[$0] == frame[start + offset + $0] }) / Double(compared.count)
            }.max() ?? 0
        }
        #expect(!opening.drawn.isEmpty && opening.drawn.allSatisfy { shown(in: $0) >= 0.9 },
                "opening: \(opening.drawn.map { shown(in: $0) })")
        let closing = try frames { state.toggleDrawer() }
        #expect(!closing.drawn.isEmpty && closing.drawn.allSatisfy { shown(in: $0) >= 0.9 },
                "closing: \(closing.drawn.map { shown(in: $0) })")
    }
}

extension DrawerTests {
    @Test func theTabPickedShowsPastTheTabsThatFillTheDrawer() async throws {
        let (state, folder) = AppState.forTests()
        let window = Self.window(WithDrawer { Color.clear }.environment(state))
        defer { Self.close(window); state.drawer.endAll(); try? FileManager.default.removeItem(at: folder) }
        state.toggleDrawer()
        for _ in 0..<11 { state.newTerminal() }
        func strip() -> NSScrollView? {
            func scrollViews(in view: NSView) -> [NSScrollView] {
                view.subviews.flatMap { ($0 as? NSScrollView).map { [$0] } ?? scrollViews(in: $0) }
            }
            return window.contentView.flatMap { scrollViews(in: $0).first { ($0.documentView?.frame.width ?? 0) > $0.contentView.bounds.width + 100 } }
        }
        try await waitFor(strip() != nil, "the tabs wider than their strip")
        let scroll = try #require(strip())
        let document = try #require(scroll.documentView)
        try await waitFor(scroll.contentView.bounds.maxX >= document.frame.width - 1, "the strip's end")
        state.drawer.terminal = state.drawer.terminals.first?.id
        try await waitFor(scroll.contentView.bounds.minX <= 1, "the strip's start")
    }
}

/// A clipboard in place of the user's, and what a terminal sends its program.
private final class Clipboard: TerminalViewDelegate {
    var copied: [String] = [], sent: [String] = []

    func clipboardCopy(source: TerminalView, content: Data) { copied.append(String(decoding: content, as: UTF8.self)) }
    func clipboardRead(source: TerminalView) -> Data? { Data("a password".utf8) }
    func send(source: TerminalView, data: ArraySlice<UInt8>) { sent.append(String(decoding: data, as: UTF8.self)) }
    func sizeChanged(source: TerminalView, newCols: Int, newRows: Int) {}
    func setTerminalTitle(source: TerminalView, title: String) {}
    func hostCurrentDirectoryUpdate(source: TerminalView, directory: String?) {}
    func scrolled(source: TerminalView, position: Double) {}
    func rangeChanged(source: TerminalView, startY: Int, endY: Int) {}
}
