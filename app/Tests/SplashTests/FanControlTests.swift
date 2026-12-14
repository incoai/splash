import Foundation
import Testing

@testable import Splash

struct FanModeTests {
    @Test func namesOlderAppsUseReadAsModes() {
        #expect(FanMode.normalized(nil) == .default)
        #expect(FanMode.normalized("auto") == .default)
        #expect(FanMode.normalized("smart") == .smart)
        #expect(FanMode.normalized(" Max ") == .max)
        #expect(FanMode.normalized("overdrive") == .max)
        #expect(FanMode.normalized("performance") == .max)
        #expect(FanMode.normalized("something else") == .default)
    }

    @Test func aFanlessMacOffersNoMaximum() {
        #expect(FanMode.offered(fanless: true) == [.default, .smart])
        #expect(FanMode.offered(fanless: false) == [.default, .smart, .max])
        #expect(FanMode.max.launchable(fanless: true) == .default)
        #expect(FanMode.smart.launchable(fanless: true) == .smart)
    }
}

struct SmartFanPolicyTests {
    private let start = Date(timeIntervalSinceReferenceDate: 1_000)

    @Test func workRaisesFansThenHandsBackToMacOS() {
        var policy = SmartFanPolicy()
        #expect(policy.update(busy: true, thermal: "nominal", at: start) == .speed(0.55))
        #expect(policy.update(busy: true, thermal: "nominal", at: start.addingTimeInterval(5)) == nil)
        #expect(policy.update(busy: false, thermal: "nominal",
                              at: start.addingTimeInterval(5 + SmartFanPolicy.coolDown - 1)) == nil)
        #expect(policy.update(busy: false, thermal: "nominal",
                              at: start.addingTimeInterval(5 + SmartFanPolicy.coolDown + 1)) == .automatic)
        #expect(policy.update(busy: false, thermal: "nominal",
                              at: start.addingTimeInterval(100)) == nil)
    }

    @Test func anIdleWarmMacStaysWithMacOS() {
        var policy = SmartFanPolicy()
        #expect(policy.update(busy: false, thermal: "fair", at: start) == nil)
        #expect(policy.update(busy: false, thermal: "serious",
                              at: start.addingTimeInterval(10)) == nil)
        #expect(policy.update(busy: true, thermal: "serious",
                              at: start.addingTimeInterval(20)) == .speed(0.85))
        #expect(policy.update(busy: false, thermal: "nominal",
                              at: start.addingTimeInterval(20 + SmartFanPolicy.coolDown + 1)) == .automatic)
    }

    @Test func aRequestRaisesTheFansBeforeTheStatusDoes() {
        var policy = SmartFanPolicy()
        #expect(policy.anticipate(at: start) == .speed(0.55))
        #expect(policy.anticipate(at: start.addingTimeInterval(1)) == nil)
        // The request has not appeared in status yet; heat alone must not raise the target.
        #expect(policy.update(busy: false, thermal: "serious",
                              at: start.addingTimeInterval(2)) == nil)
        #expect(policy.update(busy: true, thermal: "serious",
                              at: start.addingTimeInterval(3)) == .speed(0.85))
        #expect(policy.anticipate(at: start.addingTimeInterval(4)) == nil)
    }

    @Test func anIdleModelIsNotHeldBySmart() {
        var policy = SmartFanPolicy()
        #expect(policy.update(busy: false, thermal: "nominal", at: start) == nil)
        #expect(policy.update(busy: false, thermal: "nominal",
                              at: start.addingTimeInterval(SmartFanPolicy.coolDown + 1)) == nil)
    }

    @Test func aFailedCommandLetsTheNextRequestRaiseTheFansAgain() {
        var policy = SmartFanPolicy()
        #expect(policy.update(busy: true, thermal: "serious", at: start) == .speed(0.85))
        policy.failed()
        #expect(policy.anticipate(at: start.addingTimeInterval(1)) == .speed(SmartFanPolicy.warmupSpeed))
        #expect(policy.update(busy: true, thermal: "serious", at: start.addingTimeInterval(2)) == .speed(0.85))
    }
}

struct FanHardwareTests {
    @Test func smcFormatsReadAsNumbers() {
        #expect(FanHardware.decode([0x09, 0x0c], type: "fpe2") == 579)
        #expect(FanHardware.decode([0x12, 0x34], type: "ui16") == 0x1234)
        #expect(FanHardware.decode([42], type: "ui8") == 42)
        #expect(FanHardware.decode([0x01, 0x80], type: "sp78") == 1.5)
        #expect(FanHardware.decode([0x00, 0x00, 0x80, 0x3f], type: "flt") == 1)
        #expect(FanHardware.decode([0x00, 0x00, 0x80, 0x3f], type: "flt\0") == 1)
        #expect(FanHardware.decode([1, 2], type: "unknown") == nil)
    }

    @Test func nonFiniteFloatsAreRejected() {
        #expect(FanHardware.decode([0x00, 0x00, 0xc0, 0x7f], type: "flt") == nil)
        #expect(FanHardware.decode([0x00, 0x00, 0x80, 0x7f], type: "flt") == nil)
        #expect(FanHardware.decode([0x00, 0x00, 0x80, 0xff], type: "flt") == nil)
    }
}

struct ThermalForgeTests {
    /// Holds need the daemon, whose holds are supervised. Automatic may use the CLI, and must not
    /// be blocked by an installed CLI whose daemon is not answering.
    @Test func holdsDoNotFallBackToTheCLIButAutomaticDoes() async throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "splash-thermalforge-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let marker = folder.appending(path: "calls")
        let script = folder.appending(path: "thermalforge")
        try "#!/bin/sh\nprintf '%s\\n' \"$*\" > \"\(marker.path)\"\n"
            .write(to: script, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: script.path)
        let backend = ThermalForge(environment: ["SPLASH_THERMALFORGE": script.path],
                                   socketPaths: [folder.appending(path: "missing.sock").path],
                                   requireTrustedSocketOwner: false, timeout: 0.2)
        let availability = await backend.availability()
        #expect(!availability.available)
        #expect(availability.detail.contains("daemon"))
        let hold = await backend.apply(.maximum)
        #expect(!hold.ok)
        #expect(!FileManager.default.fileExists(atPath: marker.path))
        let automatic = await backend.apply(.automatic)
        #expect(automatic.ok)
        #expect(try String(contentsOf: marker, encoding: .utf8) == "auto\n")
    }
}

@MainActor
struct FanStateTests {
    /// A failed release after a stop is retried even after the user changes from Max to Smart:
    /// choosing the new mode cancels the old retry, so the new mode must send its own release.
    @Test func changingModeWhileStoppedStillReleasesAHold() async throws {
        let fake = try FakeRuntime("splash-fan-release", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        for step in ["loaded", "warm"] {
            FileManager.default.createFile(atPath: fake.root.appending(path: step).path, contents: nil)
        }
        let recorder = FanControlRecorder(results: [.done("maximum"), .failed("release failed"), .done("released")])
        let state = fake.state(fanControl: recorder)
        defer { state.quit() }
        #expect(!state.fanless)
        state.setFanMode(.max)
        state.server.start("example/Model", settings: ServeSettings(values: ["--port": String(fake.port)]))
        try await waitFor(state.server.phase == .ready, "ready")
        try await waitFor((await recorder.actions) == [.maximum] && !state.fanApplying, "the maximum hold")
        state.stop()
        try await waitFor(state.server.phase == .stopped, "stopped")
        try await waitFor(state.fanProblem != nil && !state.fanApplying, "the failed release")
        state.setFanMode(.smart)
        try await waitFor((await recorder.actions) == [.maximum, .automatic, .automatic] && !state.fanApplying,
                          "the release after choosing Smart")
        #expect(state.fanProblem == nil)
        #expect(!state.busy)
    }

    /// A release can succeed through ThermalForge's CLI while its daemon is not answering. That
    /// must not make the card say fan control is available again.
    @Test func aReleaseThroughTheCLIDoesNotMakeFanControlAvailable() async throws {
        let fake = try FakeRuntime("splash-fan-cli-release", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        for step in ["loaded", "warm"] {
            FileManager.default.createFile(atPath: fake.root.appending(path: step).path, contents: nil)
        }
        let recorder = FanControlRecorder(
            availability: .init(available: false, detail: "The ThermalForge daemon isn’t answering."),
            results: [.failed("no daemon"), .done("released through the CLI")])
        let state = fake.state(fanControl: recorder)
        defer { state.quit() }
        await state.checkFanControl()
        #expect(state.fanControlAvailable == false)
        state.setFanMode(.max)
        state.server.start("example/Model", settings: ServeSettings(values: ["--port": String(fake.port)]))
        try await waitFor(state.server.phase == .ready, "ready")
        try await waitFor((await recorder.actions) == [.maximum] && !state.fanApplying, "the failed hold")
        state.stop()
        try await waitFor(state.server.phase == .stopped, "stopped")
        try await waitFor((await recorder.actions) == [.maximum, .automatic] && !state.fanApplying,
                          "the release")
        #expect(state.fanControlAvailable == false)
        #expect(state.fanProblem == nil)
    }
}
