import AppKit
import Foundation
import SwiftUI
import Testing

@testable import Splash

/// What the Server screen, the menu bar's panel and the composer offer in each state of the models.
@MainActor
@Suite(.serialized)
struct ServerScreenTests {
    @Test func aFailedStartLeavesNothingRunningUntilTriedAgain() async throws {
        let fake = try FakeRuntime("splash-failed-start", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        try fake.install("a/b")
        try """
        import json, os, sys
        from pathlib import Path
        port = int(sys.argv[sys.argv.index("--port") + 1])
        record = Path(__file__).resolve().parents[1] / "build/runtime" / f"serve-{port}.json"
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({"pid": os.getpid(), "phase": "failed", "failure": {
            "kind": "memory_budget", "bound": "max_memory", "message": "x", "required_bytes": 1 << 30, "budget_bytes": 1}}))
        sys.exit(1)
        """.write(to: fake.root.appending(path: "install/launcher.py"), atomically: true, encoding: .utf8)
        let state = fake.state()
        defer { state.quit() }
        await state.launch()
        state.options["--port"] = String(fake.port)
        state.start("a/b")
        try await waitFor(state.serverStatus.look == .failed, "the failure")
        let remedy = Server.Remedy.memoryLimit(ServeSettings.memoryLimits(memory: Catalog.memory).first.map { "\($0)G" })
        #expect(!state.server.running && state.stopItem == nil && state.server.remedy == remedy)
        #expect(state.selection == "a/b")
        let failed = state.server.since
        state.start("a/b")
        try await waitFor(state.serverStatus.look == .failed && state.server.since > failed, "the second failure")
        state.server.dismissFailure()
        #expect(state.server.phase == .stopped && state.server.remedy == nil && !state.server.running)
    }
}

extension ServerScreenTests {
    @Test func aModelBeingDeletedDoesNotStartWhileOthersDo() async throws {
        let fake = try FakeRuntime("splash-deleting", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let first = "a/First-GGUF:Q4", second = "a/Second-GGUF:Q4"
        try fake.install(first)
        try fake.install(second)
        let hold = fake.root.appending(path: "holding")
        try """
        import pathlib, time
        while pathlib.Path("\(hold.path)").exists():
            time.sleep(0.02)
        """.write(to: fake.root.appending(path: "install/models.py"), atomically: true, encoding: .utf8)
        let state = fake.state()
        defer { state.quit() }
        await state.launch()
        state.options["--port"] = String(fake.port)
        for step in ["loaded", "warm"] { FileManager.default.createFile(atPath: fake.root.appending(path: step).path, contents: nil) }
        func delete(_ model: String) {
            FileManager.default.createFile(atPath: hold.path, contents: nil)
            state.delete(model)
        }

        state.start(second)
        try await waitFor(state.server.phase == .ready, "\(second) ready")
        delete(first)
        #expect(state.removing(first))
        #expect(!state.canStart(first) && state.canStart(second))
        state.choose(first)
        #expect(state.server.phase == .ready && state.server.model == second && state.server.next == nil)
        #expect(state.selection == second)
        try FileManager.default.removeItem(at: hold)
        try await waitFor(!state.installer.running, "the deletion")

        state.stop()
        try await waitFor(!state.server.running, "the stop")
        state.selection = first
        delete(first)
        #expect(!state.canStart(first) && state.canStart(second))
        state.choose(second)
        #expect(state.server.running && state.server.model == second && state.selection == second)
        try FileManager.default.removeItem(at: hold)
        try await waitFor(!state.installer.running, "the deletion")
    }
}

extension ServerScreenTests {
    /// Each status carries a marker request first seen in it, which tells when it has been taken.
    @Test func aRequestsRowFollowsTheEngineBackAndEndsWithItsStatus() async throws {
        let fake = try FakeRuntime("splash-request-rows", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = fake.state()
        defer { state.quit() }
        func signal(_ name: String, _ text: String = "") throws {
            try text.write(to: fake.root.appending(path: name), atomically: true, encoding: .utf8)
        }
        func request(_ id: Int, _ phase: String, read: Int = 0, written: Int = 0) -> String {
            #"{"id": \#(id), "phase": "\#(phase)", "prompt_tokens": 900, "prompt_processed": \#(read), "generated_tokens": \#(written), "age_ms": 100}"#
        }
        func status(_ requests: [String], marker: Int) async throws {
            try signal("running.json", "[\((requests + [request(marker, "queued")]).joined(separator: ", "))]")
            try await waitFor(state.server.requests.contains { $0.id == marker }, "the status with request \(marker)")
        }
        func stage(_ id: Int) -> LiveRequest.Stage? { state.server.requests.first { $0.id == id }?.stage }
        func running() -> [Int] { state.server.requests.filter(\.running).map(\.id) }
        state.server.start("example/Model", settings: ServeSettings(values: ["--port": String(fake.port)]))
        try signal("loaded")
        try signal("warm")
        try await waitFor(state.server.phase == .ready, "ready")
        try await status([request(1, "decode", read: 900, written: 52)], marker: 11)
        #expect(stage(1) == .answering(52))
        try await status([request(1, "waiting_resources", read: 900, written: 52)], marker: 12)
        #expect(stage(1) == .waiting("Waiting for memory"))
        try await status([request(1, "prefill", read: 300, written: 52)], marker: 13)
        #expect(stage(1) == .reading(300))
        // A snapshot ten minutes old is ignored.
        try signal("stale")
        try await status([request(1, "decode", read: 900, written: 60)], marker: 14)
        #expect(stage(1) == .reading(300))
        #expect(running() == [1, 13, 14] && state.quitCost.requests == 3)
        // A snapshot newer than the rows is taken, though not a current one.
        try signal("stale", "100")
        try await status([request(1, "prefill", read: 600, written: 52)], marker: 15)
        #expect(stage(1) == .reading(600) && running() == [1, 15])
        try FileManager.default.removeItem(at: fake.root.appending(path: "stale"))
        try await status([], marker: 16)
        #expect(running() == [16])
        #expect(state.server.requests.first { $0.id == 1 }?.end == nil && state.quitCost.requests == 1)
    }
}

extension ServerScreenTests {
    /// What a busy or recovering engine does not take is sent again after the next status.
    @Test func gpuUseReachesTheModelRunningAtOnce() async throws {
        let fake = try FakeRuntime("splash-gpu-use", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = fake.state()
        defer { state.quit() }
        func signal(_ name: String) throws {
            try "".write(to: fake.root.appending(path: name), atomically: true, encoding: .utf8)
        }
        func sent() -> String? { try? String(contentsOf: fake.root.appending(path: "gpu-share"), encoding: .utf8) }
        state.options["--port"] = String(fake.port)
        state.server.start("example/Model", settings: state.settings(for: "example/Model"))
        try signal("loaded")
        // Set while the model starts, which its command line no longer holds.
        state.options["--gpu-share"] = "75"
        try signal("warm")
        try await waitFor(sent() == "75", "Balanced sent once ready")
        state.options["--gpu-share"] = "50"
        try await waitFor(sent() == "50", "Power Saver sent")
        #expect(!state.optionsChanged)
        state.options["--gpu-share"] = nil
        try await waitFor(sent() == "100", "High Performance sent")
        try signal("busy-gpu-share")
        state.options["--gpu-share"] = "75"
        try await waitFor(sent() == "75", "a busy server asked again")
        try signal("recovering")
        try await waitFor(state.server.recovering, "the engine to recover")
        state.options["--gpu-share"] = "50"
        // Then answered with 202, as by an engine in a long command.
        try signal("later-gpu-share")
        try FileManager.default.removeItem(at: fake.root.appending(path: "recovering"))
        try await waitFor(sent() == "50", "Power Saver sent once the engine recovered")
        #expect(!state.optionsChanged)
        // Once taken, no more, so that a share another client sets stays: past the next status.
        try FileManager.default.removeItem(at: fake.root.appending(path: "gpu-share"))
        try await Task.sleep(for: .seconds(2.5))
        #expect(sent() == nil)
    }

    @Test func anOverloadedStatusDoesNotEndRecovery() async throws {
        let fake = try FakeRuntime("splash-status-overloaded", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = fake.state()
        defer { state.quit() }
        state.options["--port"] = String(fake.port)
        for name in ["loaded", "warm", "recovering"] {
            try "".write(to: fake.root.appending(path: name), atomically: true, encoding: .utf8)
        }
        state.server.start("example/Model", settings: state.settings(for: "example/Model"))
        try await waitFor(state.server.recovering, "the engine to start recovering")
        let answers = Seen { state.server.answers }
        let overload = fake.root.appending(path: "overload-status")
        try "".write(to: overload, atomically: true, encoding: .utf8)
        try await waitFor(!FileManager.default.fileExists(atPath: overload.path), "a refused status")
        try "off".write(to: fake.root.appending(path: "cache-off"), atomically: true, encoding: .utf8)
        try await waitFor(state.server.cacheOff == "off", "the next status")
        #expect(answers.values == [false])
        try FileManager.default.removeItem(at: fake.root.appending(path: "recovering"))
        try await waitFor(state.server.answers, "the actual recovery")
    }

    /// As by a server whose connections are all in use as it becomes ready.
    @Test func aRefusedQuestionForTheModelsAbilitiesIsAskedAgain() async throws {
        let fake = try FakeRuntime("splash-models-overloaded", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = fake.state()
        defer { state.quit() }
        state.options["--port"] = String(fake.port)
        for name in ["loaded", "warm", "overload-models"] {
            try "".write(to: fake.root.appending(path: name), atomically: true, encoding: .utf8)
        }
        state.server.start("example/Model", settings: state.settings(for: "example/Model"))
        try await waitFor(state.server.acceptsImages, "the abilities")
        #expect(!FileManager.default.fileExists(atPath: fake.root.appending(path: "overload-models").path))
        #expect(state.server.phase == .ready && state.server.reasoning?.efforts == ["low", "medium", "high"])
    }

    /// Every status of a start repeats what it deleted.
    @Test func aDeletedPlainCacheIsToldOfOnce() async throws {
        let fake = try FakeRuntime("splash-plain-deleted", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let server = Server(runtime: Runtime(root: fake.root), log: fake.root.appending(path: "server.log"),
                            defaults: .kept(in: fake.root))
        defer { server.stop() }
        for name in ["loaded", "warm", "plain-deleted"] {
            try "".write(to: fake.root.appending(path: name), atomically: true, encoding: .utf8)
        }
        server.start("example/Model", settings: ServeSettings(values: ["--port": String(fake.port)]))
        try await waitFor(server.plainCacheDeleted == 12_400_000_000, "the deletion the status tells of")
        server.dismissPlainCacheDeleted()
        try "off".write(to: fake.root.appending(path: "cache-off"), atomically: true, encoding: .utf8)
        try await waitFor(server.cacheOff == "off", "the next status")
        #expect(server.plainCacheDeleted == 0)
        server.stop()
        try await waitFor(server.phase == .stopped, "the stop")
    }

    @Test func aFailureLineThatNamesARequestEndsItsRow() throws {
        let started = try #require(RequestEntry("2026-12-25 12:00:00 Started · request 7 · input 1,200 · cached 0"))
        let failed = try #require(RequestEntry("2026-12-25 12:00:03 Error · request 7 · request_timeout · POST /v1/chat/completions"))
        #expect(failed.request == 7 && failed.message == "request_timeout · POST /v1/chat/completions")
        var rows = ServedRequest.taking(started, at: .now, into: [])
        rows = ServedRequest.taking(failed, at: .now, into: rows)
        #expect(rows.map(\.id) == [7] && rows.first?.end == failed)
    }

    @Test func aRetryLineEndsTheFailedRunsRow() throws {
        let started = try #require(RequestEntry("2026-12-25 12:00:00 Started · request 7 · input 1,200 · cached 0"))
        let retried = try #require(RequestEntry("2026-12-25 12:00:03 Retry · request 7 · after the engine restart"))
        let rerun = try #require(RequestEntry("2026-12-25 12:00:09 Started · request 8 · input 1,200 · cached 0"))
        #expect(retried.outcome == .retried && retried.request == 7)
        var rows = ServedRequest.taking(started, at: .now, into: [])
        rows = ServedRequest.taking(retried, at: .now, into: rows)
        rows = ServedRequest.taking(rerun, at: .now, into: rows)
        #expect(rows.map(\.id) == [7, 8] && rows.map(\.running) == [false, true] && rows.first?.end == retried)
    }
}

extension ServerScreenTests {
    /// The rows stop at the latest 1,000 and hold refused requests too.
    @Test func theRequestsRowCountsTheRequestsAnswered() throws {
        let refused = try #require(RequestEntry("2026-12-25 12:00:01 Error · not_found · HEAD /api/hello"))
        var rows = (1...ServedRequest.kept).map { ServedRequest(id: $0, time: "12:00:00", stage: .answering(1)) }
        rows[0].end = refused
        let activity = Server.Activity(served: 1500, generated: 2_000_000, read: 9_000_000)
        #expect(RequestLog.totals(activity, requests: rows)
            == "\(1500.formatted()) · \(Format.count(2_000_000)) tokens out · \(Format.count(9_000_000)) in · \(999.formatted()) running")
        #expect(RequestLog.totals(Server.Activity(), requests: []) == nil)
        #expect(RequestLog.totals(Server.Activity(), requests: [rows[0]]) == "0 · 0 tokens out · 0 in")
    }
}

extension ServerScreenTests {
    @Test func modelFilesThatFailStartAgainWithoutTheirProjectorAndDraft() async throws {
        let fake = try FakeRuntime("splash-files-failed", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        try """
        import json, os, sys
        from pathlib import Path
        port = int(sys.argv[sys.argv.index("--port") + 1])
        record = Path(__file__).resolve().parents[1] / "build/runtime" / f"serve-{port}.json"
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({"pid": os.getpid(), "phase": "failed", "failure": {"kind": "model", "message": "x"}}))
        sys.exit(1)
        """.write(to: fake.root.appending(path: "install/launcher.py"), atomically: true, encoding: .utf8)
        let state = fake.state()
        defer { state.quit() }
        await state.launch()
        state.options["--port"] = String(fake.port)
        let files = "/m/q.gguf"
        state.modelFiles[files] = AppState.ModelFiles(projector: "/m/mmproj.gguf", draft: "/m/draft")
        state.start(files)
        try await waitFor(state.serverStatus.look == .failed, "the failure")
        let remedy = try #require(state.server.remedy)
        #expect(remedy == .without(projector: true, draft: true))
        let failed = state.server.since
        state.retry(files, with: remedy)
        #expect(state.modelFiles[files] == AppState.ModelFiles())
        try await waitFor(state.serverStatus.look == .failed && state.server.since > failed, "the start without them")
        #expect(state.server.settings.projector == nil && state.server.settings.draft == nil)
        #expect(state.server.remedy == .removeFromList)
    }
}

extension ServerScreenTests {
    @Test func theServerScrolledShowsNothingUnderTheToolbar() async throws {
        let fake = try FakeRuntime("splash-scrolled", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = try await Self.launchedWithModels(fake)
        defer { state.quit() }
        for appearance in [NSAppearance.Name.aqua, .darkAqua] {
            let window = await Snapshot.window(MainView().environment(state), size: ServerPictures.size, appearance: appearance)
            defer { window.orderOut(nil) }
            let scroll = try #require(window.contentView?.pageScroll)
            let top = try #require(await Snapshot.picture(of: window))
            let start = scroll.contentView.bounds.minY
            scroll.scroll(by: 90)
            #expect(scroll.contentView.bounds.minY == start + 90, "the screen is taller than its window")
            let scrolled = try #require(await Snapshot.picture(of: window))
            #expect(try Self.toolbarBand(of: scrolled, in: window) == Self.toolbarBand(of: top, in: window), "\(appearance.rawValue)")
        }
    }

    /// The rows of pixels above the content's layout rect.
    static func toolbarBand(of picture: NSBitmapImageRep, in window: NSWindow) throws -> Data {
        let points = window.frame.height - window.contentLayoutRect.maxY
        let rows = Int((points * CGFloat(picture.pixelsHigh) / window.frame.height).rounded(.down))
        return Data(bytes: try #require(picture.bitmapData), count: rows * picture.bytesPerRow)
    }

    /// Enough models that the screen is taller than the window, two of them speech models.
    static func launchedWithModels(
        _ fake: FakeRuntime,
        families: String = #"{"Qwen3.8-27B": {"unusable": []}, "Qwen3.6-35B-A3B": {"unusable": []}, "Flint": {"unusable": []}}"#
    ) async throws -> AppState {
        try FileManager.default.copyItem(at: Showcase.runtime.suggestedModels, to: Runtime(root: fake.root).suggestedModels)
        try "print('\(families)')".write(to: fake.root.appending(path: "install/families.py"), atomically: true, encoding: .utf8)
        let models = [("mlx-community/Qwen3.8-27B-4bit", "Qwen3.8-27B", 20), ("unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M", "Qwen3.6-35B-A3B", 24),
                      ("unsloth/flint-GGUF:UD-Q4_K_XL", "Flint", 26),
                      ("mlx-community/Qwen3-ASR-1.7B-4bit", "Qwen3-ASR", 1), ("mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-4bit", "Qwen3-TTS", 2)]
        for (model, family, gigabytes) in models {
            try fake.install(model, family: family, bytes: Format.gigabytes(gigabytes))
        }
        let state = fake.state()
        await state.launch()
        return state
    }
}

extension ServerScreenTests {
    @Test func aSwitchChangesTheControlBarAtOnce() async throws {
        let fake = try FakeRuntime("splash-switch", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = try await Self.launchedWithModels(fake)
        defer { state.quit() }
        let flint = "unsloth/flint-GGUF:UD-Q4_K_XL", qwen = "mlx-community/Qwen3.8-27B-4bit"
        state.options["--port"] = String(fake.port)
        for step in ["loaded", "warm"] { FileManager.default.createFile(atPath: fake.root.appending(path: step).path, contents: nil) }
        state.start(flint)
        try await waitFor(state.server.phase == .ready, "\(flint) ready")
        let window = await Snapshot.window(MainView().environment(state), size: ServerPictures.size, appearance: .aqua)
        defer { window.orderOut(nil) }
        pump(0.5)
        /// The window's rows of pixels, from the top.
        func rows() async throws -> [Data] {
            let picture = try #require(await Snapshot.picture(of: window))
            let data = try #require(picture.bitmapData)
            return (0..<picture.pixelsHigh).map { Data(bytes: data + $0 * picture.bytesPerRow, count: picture.bytesPerRow) }
        }
        let scale = CGFloat(try #require(await Snapshot.picture(of: window)).pixelsHigh) / window.frame.height
        // The bar is the bottom 48 points; the first 150 hold the mark, which moves.
        let barRows = Int(48 * scale), skip = Int(150 * scale) * 4
        func bar(_ rows: [Data]) -> [Data] { rows.suffix(barRows).map { $0.dropFirst(skip) } }
        /// The rows before `change`, in each frame through it, and once it has settled.
        func frames(of change: () -> Void) async throws -> (before: [Data], drawn: [[Data]], after: [Data]) {
            let before = try await rows()
            change()
            var drawn: [[Data]] = []
            for _ in 0..<8 {
                pump(0.03)
                drawn.append(try await rows())
            }
            var after = try await rows()
            for _ in 0..<40 {
                pump(0.25)
                let next = try await rows()
                if next == after && next != before { break }
                after = next
            }
            return (before, drawn, after)
        }

        let pick = try await frames { state.selection = qwen }
        #expect(bar(pick.before) != bar(pick.after))
        #expect(pick.drawn.allSatisfy { bar($0) == bar(pick.before) || bar($0) == bar(pick.after) }, "picking \(qwen)")
        // Above the bar: the check that goes is on a row under the one that comes.
        let changed = (0..<(pick.after.count - barRows)).filter { pick.before[$0] != pick.after[$0] }
        let gap = try #require(zip(changed, changed.dropFirst()).max { $0.1 - $0.0 < $1.1 - $1.0 })
        let gone = changed.filter { $0 >= gap.1 }
        // A frame that the pick is yet to reach has the check there whole.
        #expect(!gone.isEmpty && pick.drawn.allSatisfy { frame in
            gone.allSatisfy { frame[$0] == pick.after[$0] } || gone.allSatisfy { frame[$0] == pick.before[$0] }
        }, "the check leaves Flint's row at once")

        let switching = try await frames { state.start(qwen) }
        #expect(bar(switching.before) != bar(switching.after))
        #expect(switching.drawn.allSatisfy { bar($0) == bar(switching.before) || bar($0) == bar(switching.after) },
                "switching to \(qwen)")
    }

    @Test func pickingAnotherFamilyMovesNothingAboveItsOptions() async throws {
        let fake = try FakeRuntime("splash-family-pick", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        // Without Text only, which the Qwen families have among the first card's options.
        let unusable = ServeSettingsTests.flint.unusable.sorted().map { "\"\($0)\"" }.joined(separator: ", ")
        let state = try await Self.launchedWithModels(
            fake, families: #"{"Qwen3.8-27B": {"unusable": []}, "Qwen3.6-35B-A3B": {"unusable": []}, "Flint": {"unusable": [\#(unusable)]}}"#)
        defer { state.quit() }
        let flint = "unsloth/flint-GGUF:UD-Q4_K_XL", qwen = "mlx-community/Qwen3.8-27B-4bit"
        #expect(LaunchOptions.options(.main, for: state.family(of: flint)).map(\.flag)
                != LaunchOptions.options(.main, for: state.family(of: qwen)).map(\.flag))
        state.options["--port"] = String(fake.port)
        for step in ["loaded", "warm"] { FileManager.default.createFile(atPath: fake.root.appending(path: step).path, contents: nil) }
        state.start(flint)
        try await waitFor(state.server.phase == .ready, "\(flint) ready")
        let window = await Snapshot.window(MainView().environment(state), size: ServerPictures.size, appearance: .aqua)
        defer { window.orderOut(nil) }
        pump(0.5)
        /// The page's first 140 points, Activity's card.
        func top() async throws -> Data {
            let picture = try #require(await Snapshot.picture(of: window))
            let scale = CGFloat(picture.pixelsHigh) / window.frame.height
            let first = Int(((window.frame.height - window.contentLayoutRect.maxY) * scale).rounded(.up))
            return Data(bytes: try #require(picture.bitmapData) + first * picture.bytesPerRow, count: Int(140 * scale) * picture.bytesPerRow)
        }
        for model in [qwen, flint] {
            let before = try await top()
            state.selection = model
            var moved = 0
            for _ in 0..<12 {
                pump(0.02)
                if try await top() != before { moved += 1 }
            }
            #expect(moved == 0, "picking \(model) moved the page's top in \(moved) of 12 frames")
        }
    }
}

extension ServerScreenTests {
    /// Pictures before `change` and ten after it; two in a row compare the `same`.
    static func pictures(of window: NSWindow, every interval: TimeInterval = 0.03,
                         same: ((NSBitmapImageRep, NSBitmapImageRep) -> Bool)? = nil,
                         through change: () -> Void) async throws
        -> (before: NSBitmapImageRep, drawn: [(at: Duration, picture: NSBitmapImageRep)], after: NSBitmapImageRep) {
        let before = try #require(await Snapshot.picture(of: window))
        let start = ContinuousClock.now
        change()
        var drawn: [(at: Duration, picture: NSBitmapImageRep)] = []
        for _ in 0..<10 {
            pump(interval)
            drawn.append((ContinuousClock.now - start, try #require(await Snapshot.picture(of: window))))
        }
        var after = try #require(await Snapshot.picture(of: window))
        for _ in 0..<40 {
            pump(0.25)
            let next = try #require(await Snapshot.picture(of: window))
            func bytes(_ picture: NSBitmapImageRep) -> Data? {
                picture.bitmapData.map { Data(bytes: $0, count: picture.bytesPerRow * picture.pixelsHigh) }
            }
            if same?(next, after) ?? (bytes(next) == bytes(after)) { break }
            after = next
        }
        return (before, drawn, after)
    }

    /// The rows of pixels between the toolbar and the control bar, from `left` to `right` points.
    static func page(_ picture: NSBitmapImageRep, of window: NSWindow, left: CGFloat = 0, right: CGFloat? = nil) -> [Data] {
        let scale = CGFloat(picture.pixelsHigh) / window.frame.height
        let top = Int(((window.frame.height - window.contentLayoutRect.maxY) * scale).rounded(.up))
        let bottom = Int((window.frame.height - 80) * scale)
        let bytes = picture.bitsPerPixel / 8
        let from = Int(left * scale) * bytes, to = Int((right ?? window.frame.width) * scale) * bytes
        guard let data = picture.bitmapData else { return [] }
        return (top..<bottom).map { Data(bytes: data + $0 * picture.bytesPerRow + from, count: to - from) }
    }

    /// Whether the page's part has a warning sign's yellow.
    static func showsWarning(_ picture: NSBitmapImageRep, of window: NSWindow) -> Bool {
        let bytes = picture.bitsPerPixel / 8
        return page(picture, of: window).contains { row in
            stride(from: 0, to: row.count - 2, by: bytes).contains { i in
                let (r, g, b) = (Int(row[row.startIndex + i]), Int(row[row.startIndex + i + 1]), Int(row[row.startIndex + i + 2]))
                return r > 180 && g > 130 && b < r - 100
            }
        }
    }

    static func serverWindow(_ state: AppState, picked: String, appearance: NSAppearance.Name = .aqua) async -> NSWindow {
        state.selection = picked
        let window = await Snapshot.window(MainView().environment(state), size: ServerPictures.size, appearance: appearance)
        pump(0.5)
        return window
    }

    /// Flint serves at most its window; the Qwen families stretch theirs with YaRN.
    static let realisticFamilies = {
        let flint = ServeSettingsTests.flint.unusable.sorted().map { "\"\($0)\"" }.joined(separator: ", ")
        let moe = ServeSettingsTests.moe.unusable.sorted().map { "\"\($0)\"" }.joined(separator: ", ")
        let qwen = #""context_tokens": 262144, "max_context_tokens": 1010000"#
        return #"{"Qwen3.8-27B": {"unusable": ["--disable-ane", "--expert-file-cache", "--expert-memory", "--expert-spec-drop-weight", "--ple-file-cache", "--ple-memory", "--recalibrate-ane", "--sparse-kv-memory"], \#(qwen)}, "#
            + #""Qwen3.6-35B-A3B": {"unusable": [\#(moe)], \#(qwen)}, "#
            + #""Flint": {"unusable": [\#(flint)], "context_tokens": 262144, "max_context_tokens": 262144}}"#
    }()

    @Test func aModelsPhraseChangesInPlace() async throws {
        let fake = try FakeRuntime("splash-phrase", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = try await Self.launchedWithModels(fake, families: Self.realisticFamilies)
        defer { state.quit() }
        let qwen = "mlx-community/Qwen3.8-27B-4bit"
        state.options["--port"] = String(fake.port)
        let window = await Self.serverWindow(state, picked: qwen)
        defer { window.orderOut(nil) }
        // Only the page: the control bar goes on moving while the server starts.
        let start = try await Self.pictures(of: window, same: { Self.page($0, of: window) == Self.page($1, of: window) }) {
            state.start(qwen)
        }
        let before = Self.page(start.before, of: window), after = Self.page(start.after, of: window)
        #expect(state.server.phase == .starting && before != after)
        let between = start.drawn.filter { Self.page($0.picture, of: window) != before && Self.page($0.picture, of: window) != after }.count
        #expect(between == 0, "\(between) of \(start.drawn.count) frames drew the phrase between none and Starting…")
    }

    @Test func anOptionsValueChangesAtOnce() async throws {
        let fake = try FakeRuntime("splash-option-value", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = try await Self.launchedWithModels(fake, families: Self.realisticFamilies)
        defer { state.quit() }
        // Restore Defaults showing before, so that only the value changes.
        state.options["--port"] = String(fake.port)
        let window = await Self.serverWindow(state, picked: "mlx-community/Qwen3.8-27B-4bit")
        defer { window.orderOut(nil) }
        for value in ["4G", nil] {
            let change = try await Self.pictures(of: window) { state.options["--max-memory"] = value }
            let before = Self.page(change.before, of: window), after = Self.page(change.after, of: window)
            #expect(before != after)
            let between = change.drawn.filter { Self.page($0.picture, of: window) != before && Self.page($0.picture, of: window) != after }.count
            #expect(between == 0, "\(between) of \(change.drawn.count) frames drew the memory limit between the value before and \(value ?? "Auto")")
        }
    }

    @Test func anOptionsWarningComesAndGoesAsARowDoes() async throws {
        let fake = try FakeRuntime("splash-option-warning", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = try await Self.launchedWithModels(fake, families: Self.realisticFamilies)
        defer { state.quit() }
        let window = await Self.serverWindow(state, picked: "mlx-community/Qwen3.8-27B-4bit")
        defer { window.orderOut(nil) }
        // Past the window of 256K, short of the most, 1M.
        let coming = try await Self.pictures(of: window) { state.options["--max-context"] = "524288" }
        #expect(Self.showsWarning(coming.after, of: window), "the caution shows once the rows have moved")
        if Motion.reduced {
            #expect(coming.drawn.allSatisfy { Self.showsWarning($0.picture, of: window) }, "the caution should appear immediately")
        } else {
            // Within the rows' move, `settle` (0.24 s).
            let moving = coming.drawn.filter { $0.at < .milliseconds(200) }
            let early = moving.filter { Self.showsWarning($0.picture, of: window) }.count
            #expect(!moving.isEmpty && early == 0, "the caution showed in \(early) of \(moving.count) frames as the rows moved down")
        }
        let going = try await Self.pictures(of: window) { state.options["--max-context"] = nil }
        let shown = going.drawn.filter { Self.showsWarning($0.picture, of: window) }.count
        #expect(shown == 0, "the caution showed in \(shown) of \(going.drawn.count) frames after it went")
    }

    /// With SPLASH_APP_SNAPSHOTS set, keeps the frames of the note going.
    @Test(arguments: [NSAppearance.Name.aqua, .darkAqua]) func theSSDCacheOffSaysWhyWhileTheModelRuns(_ appearance: NSAppearance.Name) async throws {
        let fake = try FakeRuntime("splash-cache-off", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = try await Self.launchedWithModels(fake, families: Self.realisticFamilies)
        defer { state.quit() }
        state.options["--port"] = String(fake.port)
        state.selection = "mlx-community/Qwen3.8-27B-4bit"
        state.start("mlx-community/Qwen3.8-27B-4bit")
        for step in ["loaded", "warm"] { FileManager.default.createFile(atPath: fake.root.appending(path: step).path, contents: nil) }
        try await waitFor(state.server.phase == .ready, "ready")
        let window = await Snapshot.window(GroupedPage(column: 640) { LaunchOptions(advanced: true) }.environment(state),
                                           size: ServerPictures.size, appearance: appearance)
        defer { window.orderOut(nil) }
        pump(0.5)
        let scroll = try #require(window.contentView?.pageScroll)
        let document = try #require(scroll.documentView)
        /// The top, in points, of the first row of the whole page that shows the warning's yellow.
        func warning() throws -> CGFloat? {
            let picture = try #require(document.bitmapImageRepForCachingDisplay(in: document.bounds))
            document.cacheDisplay(in: document.bounds, to: picture)
            let scale = CGFloat(picture.pixelsHigh) / document.bounds.height
            let row = (0..<picture.pixelsHigh).first { y in
                (0..<picture.pixelsWide).contains { x in
                    guard let color = picture.colorAt(x: x, y: y)?.usingColorSpace(.sRGB) else { return false }
                    let (r, g, b) = (color.redComponent * 255, color.greenComponent * 255, color.blueComponent * 255)
                    return r > 180 && g > 130 && b < r - 100
                }
            }
            return row.map { CGFloat($0) / scale }
        }
        let name = appearance == .aqua ? "light" : "dark"
        func keep(_ step: String, _ change: (before: NSBitmapImageRep, drawn: [(at: Duration, picture: NSBitmapImageRep)], after: NSBitmapImageRep)) {
            guard let directory = Snapshot.directory else { return }
            try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let frames = [("0-before", change.before)] + change.drawn.enumerated().map { ("1-\($0.offset)-\(Int($0.element.at / .milliseconds(1)))ms", $0.element.picture) }
                + [("2-after", change.after)]
            for (frame, picture) in frames {
                try? picture.representation(using: .png, properties: [:])?.write(to: directory.appending(path: "cache-off-\(step)-\(frame)-\(name).png"))
            }
        }
        let none = try warning()
        #expect(none == nil, "a note showed with the cache on")
        try "1.3 GiB available on /System/Volumes/Data is too little beyond the 10.0 GiB it keeps free"
            .write(to: fake.root.appending(path: "cache-off"), atomically: true, encoding: .utf8)
        try await waitFor(state.server.cacheOff != nil, "the status's off_reason")
        pump(0.5)
        let note = try #require(try warning(), "the cache off said nothing")
        scroll.scroll(by: note - 250 - scroll.contentView.bounds.minY)
        pump(0.3)
        let stop = try await Self.pictures(of: window) { state.stop() }
        keep("stop", stop)
        #expect(Self.showsWarning(stop.before, of: window), "the note was not in the window")
        let left = try warning()
        #expect(!Self.showsWarning(stop.after, of: window) && left == nil, "the note stayed after the model stopped")
    }

    @Test func restoreDefaultsComingAndGoingMovesNothing() async throws {
        let fake = try FakeRuntime("splash-restore-defaults", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = try await Self.launchedWithModels(fake, families: Self.realisticFamilies)
        defer { state.quit() }
        let window = await Self.serverWindow(state, picked: "mlx-community/Qwen3.8-27B-4bit")
        defer { window.orderOut(nil) }
        // The setting is in a collapsed group: only the count on the right may change.
        for value in ["64", nil] {
            let change = try await Self.pictures(of: window) { state.options["--queue-size"] = value }
            let before = Self.page(change.before, of: window, right: 400)
            let moved = (change.drawn.map(\.picture) + [change.after]).filter { Self.page($0, of: window, right: 400) != before }.count
            #expect(moved == 0, "showing or hiding Restore Defaults moved the page in \(moved) frames")
        }

        // A visible setting also gains a six-point dot, the only change on the left.
        let change = try await Self.pictures(of: window) { state.options["--max-memory"] = "4G" }
        let before = Self.page(change.before, of: window, right: 400)
        let after = Self.page(change.after, of: window, right: 400)
        let scale = CGFloat(change.after.pixelsHigh) / window.frame.height
        let bytes = change.after.bitsPerPixel / 8
        var mark = CGRect.null
        for y in before.indices where before[y] != after[y] {
            for x in before[y].indices where before[y][x] != after[y][x] {
                mark = mark.union(CGRect(x: x / bytes, y: y, width: 1, height: 1))
            }
        }
        #expect(abs(mark.width / scale - 6) <= 1 && abs(mark.height / scale - 6) <= 1)
        let reset = try await Self.pictures(of: window) { state.options["--max-memory"] = nil }
        #expect(Self.page(reset.after, of: window, right: 400) == before)
        for frame in change.drawn + reset.drawn {
            let page = Self.page(frame.picture, of: window, right: 400)
            #expect(page == before || page == after, "the setting moved during the transition")
        }
    }

    /// How far `rows` is drawn below `reference`, in points: the shift that lines up the most of them.
    static func shift(of rows: [Data], from reference: [Data], scale: CGFloat) -> CGFloat {
        let drawn = rows.indices.filter { Set(rows[$0]).count > 2 }
        let best = (-Int(160 * scale)...Int(160 * scale)).max { a, b in
            func lined(_ d: Int) -> Int { drawn.count { $0 - d >= 0 && $0 - d < reference.count && rows[$0] == reference[$0 - d] } }
            return lined(a) < lined(b)
        } ?? 0
        return CGFloat(best) / scale
    }

    @Test func aNoticeGoingAboveMovesNothingInView() async throws {
        let fake = try FakeRuntime("splash-notice-above", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = try await Self.launchedWithModels(fake, families: Self.realisticFamilies)
        defer { state.quit() }
        let qwen = "mlx-community/Qwen3.8-27B-4bit"
        state.options["--port"] = String(fake.port)
        for name in ["loaded", "refused"] { FileManager.default.createFile(atPath: fake.root.appending(path: name).path, contents: nil) }
        state.start(qwen)
        try await waitFor(state.serverStatus.look == .failed, "the failure")
        let window = await Self.serverWindow(state, picked: qwen)
        defer { window.orderOut(nil) }
        let scroll = try #require(window.contentView?.pageScroll)
        let end = try #require(scroll.documentView).frame.height - scroll.contentView.bounds.height + scroll.contentInsets.bottom
        scroll.scroll(by: end - scroll.contentView.bounds.minY)
        pump(0.3)
        let scale = CGFloat(try #require(await Snapshot.picture(of: window)).pixelsHigh) / window.frame.height
        let dismiss = try await Self.pictures(of: window) { state.server.dismissFailure() }
        let before = Self.page(dismiss.before, of: window)
        let shifts = (dismiss.drawn.map(\.picture) + [dismiss.after]).map { Self.shift(of: Self.page($0, of: window), from: before, scale: scale) }
        // The scroll and the picture are at most one frame of `settle`'s motion apart: some 16 points.
        #expect(shifts.allSatisfy { abs($0) <= 16 }, "the page in view moved by \(shifts) points")
    }
}

@MainActor @Observable final class GroupedSample {
    var card = false
}

private struct GroupedSampleSections: View {
    let sample: GroupedSample

    var body: some View {
        Group {
            GroupedSection { Text("Above") }
            GroupedSection {
                if sample.card { Color.red.frame(height: 60) }
            } header: {
                Text("Comes")
            }
            GroupedSection { Text("Below") }
        }
        .animation(Motion.settle, value: sample.card)
    }
}

extension ServerScreenTests {
    /// Whether the page's part has a tint of `channel` (0 red, 1 green, 2 blue).
    static func shows(channel: Int, in picture: NSBitmapImageRep, of window: NSWindow) -> Bool {
        let bytes = picture.bitsPerPixel / 8
        return page(picture, of: window).contains { row in
            stride(from: 0, to: row.count - 2, by: bytes).contains { i in
                let c = (0..<3).map { Int(row[row.startIndex + i + $0]) }
                return (0..<3).allSatisfy { $0 == channel || c[channel] - c[$0] > 40 }
            }
        }
    }

    static func groupedSample(_ sample: GroupedSample) async -> (NSWindow, URL) {
        let (state, folder) = AppState.forTests()
        let window = await Snapshot.window(GroupedPage(column: 640) { GroupedSampleSections(sample: sample) }.environment(state),
                                           size: ServerPictures.size, appearance: .aqua)
        pump(0.3)
        return (window, folder)
    }

    @Test func aSectionsCardComesOnceThereIsRoom() async throws {
        let sample = GroupedSample()
        let (window, folder) = await Self.groupedSample(sample)
        defer {
            window.orderOut(nil)
            try? FileManager.default.removeItem(at: folder)
        }
        let change = try await Self.pictures(of: window) { sample.card = true }
        #expect(Self.shows(channel: 0, in: change.after, of: window))
        if Motion.reduced {
            #expect(change.drawn.allSatisfy { Self.shows(channel: 0, in: $0.picture, of: window) }, "the card should appear immediately")
        } else {
            let moving = change.drawn.filter { $0.at < .milliseconds(200) }
            let early = moving.filter { Self.shows(channel: 0, in: $0.picture, of: window) }.count
            #expect(!moving.isEmpty && early == 0, "the card showed in \(early) of \(moving.count) frames as the rows moved")
        }
    }
}

extension ServerScreenTests {
    @Test func theFirstDownloadsSuggestionGoesAtOnce() async throws {
        let fake = try FakeRuntime("splash-first-download", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        try """
        a/First-GGUF:Q4\tFirst model\t1\t1\tSmall download
        a/Second-GGUF:Q4\tSecond model\t1\t1\tAnother model
        """.write(to: Runtime(root: fake.root).suggestedModels, atomically: true, encoding: .utf8)
        try "print('\(Self.realisticFamilies)')".write(to: fake.root.appending(path: "install/families.py"), atomically: true, encoding: .utf8)
        try "import time\nwhile True:\n    time.sleep(0.05)\n".write(to: fake.root.appending(path: "install/models.py"), atomically: true, encoding: .utf8)
        let state = fake.state()
        defer { state.quit() }
        await state.launch()
        try await waitFor(!state.findingCachedModels, "the look through the cache")
        let suggestion = try #require(state.catalog.suggestions(memory: Catalog.memory).first)
        let window = await Snapshot.window(MainView().environment(state), size: ServerPictures.size, appearance: .aqua)
        defer { window.orderOut(nil) }
        pump(0.5)
        let start = ContinuousClock.now
        state.download(suggestion.id)
        var drawn: [NSBitmapImageRep] = []
        while ContinuousClock.now < start + .milliseconds(700) {
            pump(0.03)
            // Once the page has moved, `settle`.
            if ContinuousClock.now > start + .milliseconds(350) { drawn.append(try #require(await Snapshot.picture(of: window))) }
        }
        pump(1)
        let after = try #require(await Snapshot.picture(of: window))
        /// Whether dark text shows where the suggestion's name was, under the download's bar.
        func stale(_ picture: NSBitmapImageRep) -> Bool {
            let scale = CGFloat(picture.pixelsHigh) / window.frame.height, bytes = picture.bitsPerPixel / 8
            func light(_ p: NSBitmapImageRep, _ x: Int, _ y: Int) -> Int {
                let pixel = p.bitmapData! + y * p.bytesPerRow + x * bytes
                return (Int(pixel[0]) + Int(pixel[1]) + Int(pixel[2])) / 3
            }
            return (Int(212 * scale)..<Int(260 * scale)).contains { y in
                (Int(110 * scale)..<Int(400 * scale)).contains { x in light(picture, x, y) < 100 && light(after, x, y) > 220 }
            }
        }
        #expect(!drawn.isEmpty)
        let shown = drawn.filter(stale).count
        #expect(shown == 0, "the suggestion downloaded showed in \(shown) of \(drawn.count) frames after the page moved")
    }
}

private struct LaunchOptionsSample: View {
    var row = ScrollTarget()

    var body: some View {
        Group {
            GroupedSection { ForEach(0..<8, id: \.self) { Text("Row \($0)") } }
            LaunchOptions(row: row)
            GroupedSection { Color.red.frame(height: 40) } header: { Text("Below") }
            GroupedSection { ForEach(0..<4, id: \.self) { Text("Last \($0)") } }
        }
    }
}

extension ServerScreenTests {
    /// The height, in points from the window's top, of the page's first red row.
    static func redTop(_ picture: NSBitmapImageRep, of window: NSWindow) -> CGFloat? {
        let scale = CGFloat(picture.pixelsHigh) / window.frame.height, bytes = picture.bitsPerPixel / 8
        let top = Int(((window.frame.height - window.contentLayoutRect.maxY) * scale).rounded(.up))
        let rows = page(picture, of: window)
        return rows.firstIndex { row in
            stride(from: 0, to: row.count - 2, by: bytes).contains { i in
                let c = (0..<3).map { Int(row[row.startIndex + i + $0]) }
                return c[0] - c[1] > 60 && c[0] - c[2] > 60
            }
        }.map { CGFloat($0 + top) / scale }
    }

    /// Pictures every 5 ms from the click's first frame, as a jump lasts a single frame.
    @Test func openingAdvancedAtThePagesEndMovesNothingUp() async throws {
        let (state, folder) = AppState.forTests()
        defer { try? FileManager.default.removeItem(at: folder) }
        let window = await Snapshot.window(GroupedPage(column: 640) { LaunchOptionsSample() }.environment(state),
                                           size: ServerPictures.size, appearance: .aqua)
        defer { window.orderOut(nil) }
        pump(0.3)
        let scroll = try #require(window.contentView?.pageScroll)
        let end = try #require(scroll.documentView).frame.height - scroll.contentView.bounds.height + scroll.contentInsets.bottom
        scroll.scroll(by: end - scroll.contentView.bounds.minY)
        pump(0.3)
        // The view in the Advanced row's background.
        func plainViews(in view: NSView) -> [NSView] {
            view.subviews.flatMap { (type(of: $0) == NSView.self ? [$0] : []) + plainViews(in: $0) }
        }
        let row = try #require(plainViews(in: scroll.documentView!).last { $0.frame.width >= 300 })
        let frame = row.convert(row.bounds, to: nil)
        let point = NSPoint(x: frame.minX + 40, y: frame.midY)
        let start = scroll.contentView.bounds.minY
        let closed = scroll.documentView!.frame.height
        let change = try await Self.pictures(of: window, every: 0.005) {
            Self.click(point, in: window)
            pump(0)
        }
        let before = try #require(Self.redTop(change.before, of: window))
        let tops = change.drawn.map { Self.redTop($0.picture, of: window) }
        let growth = scroll.documentView!.frame.height - closed
        let groups = LaunchOptions.groups(for: .unknown, settings: state.options).count
        #expect(groups == 6)
        #expect(abs(growth - CGFloat(groups) * (Grouped.line + 2 * Grouped.rowPadding + 1)) <= 2,
                "Advanced should reveal only the group headings, grew by \(growth) points")
        #expect(scroll.contentView.bounds.minY == start, "the headings fit without scrolling")
        #expect(tops.allSatisfy { ($0 ?? .infinity) >= before - 1 }, "the section under the disclosure, at \(before), was drawn at \(tops)")
    }

    @Test func openingAdvancedScrollsOnlyAsFarAsNeeded() async throws {
        let (state, folder) = AppState.forTests()
        defer { try? FileManager.default.removeItem(at: folder) }
        let row = ScrollTarget()
        let window = await Snapshot.window(GroupedPage(column: 640) { LaunchOptionsSample(row: row) }.environment(state),
                                           size: ServerPictures.size, appearance: .aqua)
        defer { window.orderOut(nil) }
        let scroll = try #require(window.contentView?.pageScroll)
        let anchor = try #require(row.view)
        let document = try #require(scroll.documentView)
        let clip = scroll.contentView
        let visible = clip.bounds.height - scroll.contentInsets.bottom
        let last = anchor.convert(anchor.bounds, to: document).maxY + Grouped.rowPadding
        let closed = document.frame.height
        func click() {
            let frame = anchor.convert(anchor.bounds, to: nil)
            Self.click(NSPoint(x: frame.minX + 40, y: frame.midY), in: window)
            pump(0)
        }
        let start = last + Grouped.line * 2 - visible
        scroll.scroll(by: start - clip.bounds.minY)
        pump(0.1)
        click()
        pump(Motion.settleSpring.settlingDuration * 2)
        let growth = document.frame.height - closed
        #expect(growth > Grouped.line * 2)
        #expect(abs(clip.bounds.maxY - scroll.contentInsets.bottom - last - growth) <= 1)
        let opened = clip.bounds.minY
        #expect(opened > start)
        click()
        pump(Motion.settleSpring.settlingDuration * 2)
        #expect(clip.bounds.minY == opened)

        scroll.scroll(by: start - clip.bounds.minY)
        pump(0.1)
        click()
        scroll.scroll(by: Grouped.line)
        let manual = clip.bounds.minY
        pump(Motion.settleSpring.settlingDuration * 2)
        #expect(clip.bounds.minY == manual)
        #expect(row.link == nil)
    }

    /// A display link left running would call the scroll each frame for as long as the page shows.
    @Test func closingAdvancedWhileItUnfoldsEndsTheScroll() async throws {
        let (state, folder) = AppState.forTests()
        defer { try? FileManager.default.removeItem(at: folder) }
        let row = ScrollTarget()
        let window = await Snapshot.window(GroupedPage(column: 640) { LaunchOptionsSample(row: row) }.environment(state),
                                           size: ServerPictures.size, appearance: .aqua)
        defer { window.orderOut(nil) }
        pump(0.3)
        // Only a few rows of room, so that the scroll starts.
        let scroll = try #require(window.contentView?.pageScroll)
        let anchor = try #require(row.view)
        let frame = anchor.convert(anchor.bounds, to: scroll.documentView)
        scroll.scroll(by: frame.maxY + 2 * Grouped.line + scroll.contentInsets.bottom - scroll.contentView.bounds.maxY)
        pump(0.1)
        func click() {
            let frame = anchor.convert(anchor.bounds, to: nil)
            Self.click(NSPoint(x: frame.minX + 40, y: frame.midY), in: window)
        }
        click()
        pump(0.05)
        #expect(row.link != nil || Motion.reduced, "opening Advanced started no scroll")
        click()
        pump(Motion.settleSpring.settlingDuration)
        #expect(row.link == nil, "the scroll still ran after Advanced closed")
    }

    static func click(_ point: NSPoint, in window: NSWindow) {
        for type in [NSEvent.EventType.leftMouseDown, .leftMouseUp] {
            window.sendEvent(NSEvent.mouseEvent(with: type, location: point, modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime,
                                                windowNumber: window.windowNumber, context: nil, eventNumber: 0, clickCount: 1, pressure: 1)!)
        }
    }
}

@MainActor @Observable final class ButtonSample {
    var grown = false
}

private struct ButtonSampleSections: View {
    let sample: ButtonSample

    var body: some View {
        Group {
            GroupedSection { Color.green.frame(height: sample.grown ? 320 : 20) }
            GroupedSection {
                LabeledContent {
                    Button("Download") {}.disabled(!sample.grown)
                } label: {
                    Text("Model")
                }
            }
        }
        .animation(Motion.settle, value: sample.grown)
    }
}

extension ServerScreenTests {
    @Test func aLabeledButtonMovesWithItsRowAsOne() async throws {
        let sample = ButtonSample()
        let (state, folder) = AppState.forTests()
        defer { try? FileManager.default.removeItem(at: folder) }
        let window = await Snapshot.window(GroupedPage(column: 640) { ButtonSampleSections(sample: sample) }.environment(state),
                                           size: ServerPictures.size, appearance: .aqua)
        defer { window.orderOut(nil) }
        pump(0.3)
        /// The middle, in points from the window's top, of the dark pixels between `left` and `right`.
        func middle(_ picture: NSBitmapImageRep, _ left: CGFloat, _ right: CGFloat) -> CGFloat? {
            let rows = Self.page(picture, of: window, left: left, right: right), bytes = picture.bitsPerPixel / 8
            let dark = rows.indices.filter { y in
                stride(from: 0, to: rows[y].count - 2, by: bytes).contains { i in
                    (Int(rows[y][rows[y].startIndex + i]) + Int(rows[y][rows[y].startIndex + i + 1]) + Int(rows[y][rows[y].startIndex + i + 2])) / 3 < 110
                }
            }
            guard let first = dark.first, let last = dark.last else { return nil }
            return CGFloat(first + last) / 2 / (CGFloat(picture.pixelsHigh) / window.frame.height)
        }
        let change = try await Self.pictures(of: window) { sample.grown = true }
        func apart(_ picture: NSBitmapImageRep) -> CGFloat? {
            guard let label = middle(picture, 110, 300), let title = middle(picture, 560, 730) else { return nil }
            return title - label
        }
        let settled = try #require(apart(change.after))
        // A frame with the title still dimmed has no dark pixels.
        let drawn = change.drawn.compactMap { apart($0.picture) }
        #expect(drawn.count >= change.drawn.count / 2 && drawn.allSatisfy { abs($0 - settled) <= 2 },
                "the button's title was \(drawn) points under the row's label, \(settled) once still")
    }
}

/// The Server screen drawn to `server-*.png` in `SPLASH_APP_SNAPSHOTS`, for people to review.
@MainActor
@Suite(.serialized, .enabled(if: Snapshot.directory != nil))
struct ServerPictures {
    /// About the window's least size, at which the cards reach under the toolbar's controls.
    static let size = CGSize(width: 820, height: 620)

    @Test func atItsTopAndScrolled() async throws {
        let fake = try FakeRuntime("splash-server-pictures", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = try await ServerScreenTests.launchedWithModels(fake)
        defer { state.quit() }
        await Snapshot.save("server-top", size: Self.size, MainView().environment(state))
        await Snapshot.save("server-scrolled", size: Self.size, MainView().environment(state)) { window in
            window.contentView?.pageScroll?.scroll(by: 90)
            try? await Task.sleep(for: .seconds(0.3))
        }
    }

    @Test func aLoopedModelsOptions() async throws {
        let fake = try FakeRuntime("splash-server-loop", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let qwen4 = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"
        try fake.install(qwen4, family: "Qwen4-35B-A3B", bytes: Format.gigabytes(24))
        let state = try await ServerScreenTests.launchedWithModels(
            fake, families: #"{"Qwen4-35B-A3B": {"unusable": []}, "Qwen3.8-27B": {"unusable": ["--loop-adapter"]}, "Qwen3.6-35B-A3B": {"unusable": ["--loop-adapter"]}, "Flint": {"unusable": ["--loop-adapter"]}}"#)
        defer { state.quit() }
        state.selection = qwen4
        state.options["--loop-adapter"] = "\(LaunchOption.loopedQwen4):mlx/default_t2"
        await Snapshot.save("server-loop", size: CGSize(width: 1120, height: 1100), ServerView(advanced: true).environment(state))
        state.selection = "mlx-community/Qwen3.8-27B-4bit"
        await Snapshot.save("server-no-loop", size: CGSize(width: 1120, height: 1100), ServerView(advanced: true).environment(state))
    }
}

/// A switch of models drawn to `switch-*.png` in `SPLASH_APP_SNAPSHOTS`, for people to review.
@MainActor
@Suite(.serialized, .enabled(if: Snapshot.directory != nil))
struct ServerSwitchPictures {
    @Test func aSwitchFrameByFrame() async throws {
        let directory = try #require(Snapshot.directory)
        for (suffix, appearance) in [("light", NSAppearance.Name.aqua), ("dark", .darkAqua)] {
            let fake = try FakeRuntime("splash-switch-pictures", launcher: "stepped_server")
            defer { try? FileManager.default.removeItem(at: fake.root) }
            let state = try await ServerScreenTests.launchedWithModels(fake)
            defer { state.quit() }
            let flint = "unsloth/flint-GGUF:UD-Q4_K_XL", qwen = "mlx-community/Qwen3.8-27B-4bit"
            state.options["--port"] = String(fake.port)
            func signal(_ step: String) { FileManager.default.createFile(atPath: fake.root.appending(path: step).path, contents: nil) }
            signal("loaded")
            signal("warm")
            state.start(flint)
            try await waitFor(state.server.phase == .ready, "\(flint) ready")
            let window = await Snapshot.window(MainView().environment(state), size: ServerPictures.size, appearance: appearance)
            defer { window.orderOut(nil) }
            pump(0.5)
            func frames(_ name: String) async {
                let start = ContinuousClock.now
                for percent in [0, 25, 50, 75, 100, 200] {
                    while ContinuousClock.now < start + .milliseconds(percent * 24 / 10) { pump(0.005) }
                    try? await Snapshot.picture(of: window)?.representation(using: .png, properties: [:])?
                        .write(to: directory.appending(path: "switch-\(name)-\(percent)-\(suffix).png"))
                }
            }
            /// Lets the app's own work on the main actor run meanwhile.
            func until(_ condition: () -> Bool) async {
                while !condition() {
                    pump(0.002)
                    await Task.yield()
                }
            }
            state.selection = qwen
            await frames("1-pick")
            for step in ["loaded", "warm"] { try FileManager.default.removeItem(at: fake.root.appending(path: step)) }
            state.start(qwen)
            await frames("2-stop")
            await until { state.server.phase == .starting && state.server.model == qwen }
            await frames("3-start")
            signal("loaded")
            await until { state.server.step == .warming }
            await frames("4-warm")
            signal("warm")
            await until { state.server.phase == .ready }
            await frames("5-ready")
        }
    }
}
