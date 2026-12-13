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
}
