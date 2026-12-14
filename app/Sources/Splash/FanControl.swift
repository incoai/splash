import Darwin
import Foundation
import IOKit

/// How Splash treats this Mac's fans while a model runs.
enum FanMode: String, CaseIterable, Codable, Equatable, Sendable, Identifiable {
    /// The Mac's own fan curve, as if Splash were not running.
    case `default`
    /// The fans stay with macOS while the model idles, run while it works, and return to the
    /// automatic curve as soon as the work stops.
    case smart
    /// The fans stay at full speed while a model starts or runs.
    case max

    var id: String { rawValue }

    var title: String {
        switch self {
        case .default: "Default"
        case .smart: "Smart"
        case .max: "Max"
        }
    }

    var help: String {
        switch self {
        case .default: "Uses the Mac’s automatic fan curve."
        case .smart: "Runs the fans while the model works, then hands them back to macOS."
        case .max: "Holds full speed while a model starts or runs."
        }
    }

    /// The modes a Mac offers. A fanless Mac has nothing to control or pin, so it offers only
    /// Default and Smart.
    static func offered(fanless: Bool) -> [FanMode] {
        fanless ? [.default, .smart] : allCases
    }

    /// The mode a saved setting means on this Mac. A Mac with no fans starts Default, whatever
    /// was saved for a Mac with them.
    func launchable(fanless: Bool) -> FanMode {
        fanless && self == .max ? .default : self
    }

    /// Lenient reading of a saved or older name; unknown names fall back to Default.
    static func normalized(_ name: String?) -> FanMode {
        switch name?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "max", "performance", "sustained-max", "overdrive", "auto-max":
            return .max
        case "smart", "request", "automatic-smart":
            return .smart
        default:
            return .default
        }
    }
}

/// Where the fans should go. A fraction is of the way from the fans' minimum to their maximum;
/// 0 is their minimum and 1 is their maximum.
enum FanAction: Equatable, Sendable {
    case automatic
    case maximum
    case speed(Double)

    /// Whether this asks the helper to hold the fans at a target, rather than release them.
    var isHold: Bool { self != .automatic }
}

/// What a fan command did, as the card under the control says it.
struct FanControlResult: Equatable, Sendable {
    var ok: Bool
    var message: String

    static func done(_ message: String) -> FanControlResult { .init(ok: true, message: message) }
    static func failed(_ message: String) -> FanControlResult { .init(ok: false, message: message) }
}

/// Whether fan commands can reach a live fan controller, and how to say what is missing.
struct FanControlAvailability: Equatable, Sendable {
    var available: Bool
    var detail: String
}

/// The fan control Splash asks for. ThermalForge is the only implementation; tests provide their
/// own recorder.
protocol FanControlBackend: Sendable {
    func availability() async -> FanControlAvailability
    func apply(_ action: FanAction) async -> FanControlResult
    /// The live fan speeds, from the daemon where it can answer and the SMC otherwise.
    func readings() async -> [FanReading]
}

/// A fan reading, for the card's live line: 2,315 of 7,826 RPM.
struct FanReading: Equatable, Sendable, Identifiable {
    var index: Int
    var rpm: Int?
    var minimum: Int?
    var maximum: Int?

    var id: Int { index }
}

/// This Mac's fan count and live fan speeds, asked of AppleSMC. A Mac that does not answer is
/// never taken as fanless: an unreadable count keeps every cooling mode.
enum FanHardware {
    static let testFanCountKey = "SPLASH_APP_TEST_FAN_COUNT"

    /// The number of fans, or nil where the SMC does not say.
    static func fanCount(environment: [String: String] = ProcessInfo.processInfo.environment) -> Int? {
        if let raw = environment[testFanCountKey]?.trimmingCharacters(in: .whitespacesAndNewlines),
           let count = Int(raw), count >= 0 {
            return count
        }
        return hostFanCount
    }

    /// True only when the Mac reports no fans.
    static func isFanless(environment: [String: String] = ProcessInfo.processInfo.environment) -> Bool {
        fanCount(environment: environment) == 0
    }

    /// This process's count, read once: the count cannot change while the app runs. Tests read
    /// their own count from `SPLASH_APP_TEST_FAN_COUNT` and never touch AppleSMC.
    private static let hostFanCount: Int? = isRunningTests ? nil : readFanCount()

    /// The live speeds of this Mac's fans, empty where the SMC does not answer.
    static func fans() -> [FanReading] {
        guard !isRunningTests, let count = hostFanCount, count > 0 else { return [] }
        return readFans(count: count)
    }

    private static var isRunningTests: Bool {
        NSClassFromString("XCTestCase") != nil
    }

    // The AppleSMC user client takes one 80-byte request and answers with one of the same shape.
    // These are the fields Splash reads from it.
    private static let requestSize = 80
    private static let keyOffset = 0
    private static let dataSizeOffset = 28
    private static let dataTypeOffset = 32
    private static let resultOffset = 40
    private static let commandOffset = 42
    private static let bytesOffset = 48
    private static let handleRequestSelector: UInt32 = 2
    private static let commandReadKeyInfo: UInt8 = 9
    private static let commandReadBytes: UInt8 = 5

    private static func openSMC() -> io_connect_t? {
        let service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"))
        guard service != 0 else { return nil }
        defer { IOObjectRelease(service) }
        var connection: io_connect_t = 0
        guard IOServiceOpen(service, mach_task_self_, 0, &connection) == kIOReturnSuccess else { return nil }
        return connection
    }

    private static func keyCode(_ key: String) -> UInt32 {
        key.utf8.reduce(0) { ($0 << 8) | UInt32($1) }
    }

    private static func readFanCount() -> Int? {
        guard let connection = openSMC() else { return nil }
        defer { IOServiceClose(connection) }
        let key = keyCode("FNum")
        guard let info = call(connection, key: key, command: commandReadKeyInfo, dataSize: 0) else { return nil }
        let size = info.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: dataSizeOffset, as: UInt32.self) }
        guard size == 1, let bytes = call(connection, key: key, command: commandReadBytes, dataSize: size) else {
            return nil
        }
        return Int(bytes[bytesOffset])
    }

    private static func readFans(count: Int) -> [FanReading] {
        guard let connection = openSMC() else { return [] }
        defer { IOServiceClose(connection) }
        return (0..<count).map { index in
            let actual = readNumber(connection, key: "F\(index)Ac")
            let minimum = readNumber(connection, key: "F\(index)Mn")
            let maximum = readNumber(connection, key: "F\(index)Mx")
            return FanReading(index: index, rpm: rpm(actual), minimum: rpm(minimum), maximum: rpm(maximum))
        }
    }

    /// An RPM value fit to show, or nil for a sensor reading that is missing, negative, non-finite
    /// or far outside any fan's range.
    private static func rpm(_ value: Double?) -> Int? {
        guard let value, value.isFinite, value >= 0, value <= 1_000_000 else { return nil }
        return Int(value.rounded())
    }

    private static func readNumber(_ connection: io_connect_t, key: String) -> Double? {
        let code = keyCode(key)
        guard let info = call(connection, key: code, command: commandReadKeyInfo, dataSize: 0) else { return nil }
        let size = info.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: dataSizeOffset, as: UInt32.self) }
        let type = info.withUnsafeBytes { raw in
            String(bytes: raw[dataTypeOffset..<(dataTypeOffset + 4)], encoding: .ascii) ?? ""
        }
        guard size > 0, size <= 32,
              let bytes = call(connection, key: code, command: commandReadBytes, dataSize: size)
        else { return nil }
        let data = Array(bytes[bytesOffset..<(bytesOffset + Int(size))])
        return decode(data, type: type)
    }

    /// The SMC's fixed-point and integer formats, enough for the fan keys this Mac reports.
    static func decode(_ bytes: [UInt8], type: String) -> Double? {
        // SMC type codes are four bytes, often space- or NUL-padded.
        let type = type.filter { $0 != "\0" && !$0.isWhitespace }
        switch type {
        case "sp78":
            guard bytes.count >= 2 else { return nil }
            return Double(Int16(bitPattern: UInt16(bytes[0]) << 8 | UInt16(bytes[1]))) / 256
        case "fpe2":
            guard bytes.count >= 2 else { return nil }
            return Double(UInt16(bytes[0]) << 8 | UInt16(bytes[1])) / 4
        case "ui8":
            return bytes.first.map(Double.init)
        case "ui16":
            guard bytes.count >= 2 else { return nil }
            return Double(UInt16(bytes[0]) << 8 | UInt16(bytes[1]))
        case "ui32":
            guard bytes.count >= 4 else { return nil }
            return Double(UInt32(bytes[0]) << 24 | UInt32(bytes[1]) << 16 | UInt32(bytes[2]) << 8 | UInt32(bytes[3]))
        case "flt":
            guard bytes.count >= 4 else { return nil }
            // SMC floats are IEEE 754 little-endian, four bytes.
            let bits = UInt32(bytes[0]) | UInt32(bytes[1]) << 8
                | UInt32(bytes[2]) << 16 | UInt32(bytes[3]) << 24
            let value = Double(Float(bitPattern: bits))
            return value.isFinite ? value : nil
        default:
            return nil
        }
    }

    /// One request to the SMC. Nil when the call fails or the SMC reports an error for the key.
    private static func call(_ connection: io_connect_t, key: UInt32, command: UInt8, dataSize: UInt32) -> [UInt8]? {
        var input = [UInt8](repeating: 0, count: requestSize)
        input.withUnsafeMutableBytes {
            $0.storeBytes(of: key, toByteOffset: keyOffset, as: UInt32.self)
            $0.storeBytes(of: dataSize, toByteOffset: dataSizeOffset, as: UInt32.self)
        }
        input[commandOffset] = command
        var output = [UInt8](repeating: 0, count: requestSize)
        var outputSize = requestSize
        let status = IOConnectCallStructMethod(connection, handleRequestSelector, input, requestSize, &output, &outputSize)
        guard status == kIOReturnSuccess, output[resultOffset] == 0 else { return nil }
        return output
    }
}

/// The thermal rule Smart follows. It sets the fans while the model works, then hands them back
/// to macOS once the work stops. A mutation returns the one command to send, or nil where the
/// fans are already where they belong.
struct SmartFanPolicy: Equatable, Sendable {
    /// A short grace period past the last request, so a status taken just before the request
    /// registers, or between two requests, doesn't make the fans flap between Splash and the OS.
    /// Once it ends, Splash hands the fans straight back to macOS rather than holding them at a
    /// low speed while there is nothing to cool.
    static let coolDown: TimeInterval = 5
    /// Where a request begins: enough airflow to meet the first heavy seconds without the
    /// full-speed roar of Max.
    static let warmupSpeed = 0.55
    /// A change smaller than this does not move the fans; it keeps the curve steady against
    /// small swings in the status reading.
    static let speedStep = 0.08

    private(set) var engaged = false
    private(set) var speed: Double?
    private var holdUntil: Date?

    /// Fold in one status reading. Smart holds the fans only while the engine is working; heat
    /// by itself is left to macOS's own curve, which may run or stop the fans as it sees fit.
    mutating func update(busy: Bool, thermal: String?, at now: Date) -> FanAction? {
        if busy {
            holdUntil = now.addingTimeInterval(Self.coolDown)
            let target = Self.target(thermal: thermal)
            engaged = true
            if let speed, abs(speed - target) < Self.speedStep {
                return nil
            }
            speed = target
            return .speed(target)
        }
        guard engaged else { return nil }
        if let holdUntil, now < holdUntil { return nil }
        engaged = false
        speed = nil
        holdUntil = nil
        return .automatic
    }

    /// A request is about to start. Raise the fans immediately, before the status poll sees work,
    /// but never slow fans that are already higher because the Mac is warm.
    mutating func anticipate(at now: Date) -> FanAction? {
        holdUntil = now.addingTimeInterval(Self.coolDown)
        if !engaged || speed == nil {
            engaged = true
            speed = Self.warmupSpeed
            return .speed(Self.warmupSpeed)
        }
        if let speed, speed < Self.warmupSpeed {
            self.speed = Self.warmupSpeed
            return .speed(Self.warmupSpeed)
        }
        return nil
    }

    /// A command did not reach the hardware. Forget the last target so the next status or
    /// anticipated request tries again instead of assuming the fans are already at the target.
    mutating func failed() {
        speed = nil
    }

    /// How hard Smart asks the fans to work while the engine is busy. Nominal stays quiet; heat
    /// raises the target. When idle, macOS owns the fans, so this is never asked then.
    static func target(thermal: String?) -> Double {
        switch thermal?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "critical": return 1
        case "serious": return 0.85
        case "fair": return 0.7
        default: return warmupSpeed
        }
    }
}

/// Talks to ThermalForge's daemon over its length-prefixed JSON socket. Holds are supervised by
/// a heartbeat, so the daemon returns the fans to macOS if Splash stops checking in. Automatic
/// can fall back to the CLI, through `sudo -n` first so it never prompts from inside Splash.
actor ThermalForge: FanControlBackend {
    static let defaultSocket = "/var/run/thermalforge.sock"
    static let protocolVersion = 1
    static let maximumRequestBytes = 4 * 1024
    static let maximumResponseBytes = 64 * 1024

    private let environment: [String: String]
    private let socketPaths: [String]
    private let requireTrustedSocketOwner: Bool
    private let timeout: TimeInterval
    /// Keeps a supervised ThermalForge hold alive. Its daemon hands the fans back to macOS
    /// within 15 seconds if this stops, which is our crash protection.
    private var heartbeat: Task<Void, Never>?
    private var heartbeatSocket: String?

    init(environment: [String: String] = ProcessInfo.processInfo.environment,
         socketPaths: [String] = [ThermalForge.defaultSocket],
         requireTrustedSocketOwner: Bool = true,
         timeout: TimeInterval = 2) {
        self.environment = environment
        self.socketPaths = socketPaths
        self.requireTrustedSocketOwner = requireTrustedSocketOwner
        self.timeout = max(0.2, timeout)
    }

    func availability() async -> FanControlAvailability {
        if liveSocket() != nil {
            return .init(available: true, detail: "The ThermalForge daemon is ready.")
        }
        if let executable = executable() {
            return .init(
                available: false,
                detail: "ThermalForge is installed at \(executable), but its daemon isn’t answering. "
                    + "Run `sudo thermalforge install`, then choose Check Again."
            )
        }
        return .init(available: false,
                     detail: "Fan control needs ThermalForge. Default uses the Mac’s own fan curve.")
    }

    func apply(_ action: FanAction) async -> FanControlResult {
        switch action {
        case .automatic:
            // Release stops the heartbeat first: even if the release itself cannot reach the
            // daemon, its watchdog will hand the fans back rather than hold our last target.
            stopHeartbeat()
            return applyTarget(.automatic)
        case .maximum:
            return applyTarget(.maximum)
        case .speed(let fraction):
            return applyTarget(.fraction(fraction))
        }
    }

    func readings() async -> [FanReading] {
        if let fans = daemonReadings(), !fans.isEmpty { return fans }
        return FanHardware.fans()
    }

    /// The daemon reads the SMC as root, so its status works even where a direct AppleSMC
    /// connection is refused. Its `statusJSON` payload is the same shape as `thermalforge status`.
    private func daemonReadings() -> [FanReading]? {
        for path in socketPaths where validSocket(path) {
            guard let response = sendFramed(path, verb: "status"),
                  let payload = (response["statusJSON"] as? String)
                    ?? (response["status_json"] as? String),
                  let data = payload.data(using: .utf8),
                  let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let list = root["fans"] as? [[String: Any]]
            else { continue }
            return list.enumerated().compactMap { offset, fan in
                let index = (fan["index"] as? NSNumber)?.intValue ?? offset
                return FanReading(
                    index: index,
                    rpm: (fan["actual_rpm"] as? NSNumber)?.intValue,
                    minimum: (fan["min_rpm"] as? NSNumber)?.intValue,
                    maximum: (fan["max_rpm"] as? NSNumber)?.intValue
                )
            }
            .sorted { $0.index < $1.index }
        }
        return nil
    }

    private enum FanTarget {
        case automatic
        case maximum
        case fraction(Double)
    }

    /// Send the target to ThermalForge in one command. Automatic releases the fans to macOS;
    /// a fraction is converted to an RPM between the fans' minimum and maximum.
    private func applyTarget(_ target: FanTarget) -> FanControlResult {
        switch target {
        case .automatic:
            return command("auto", rpm: nil)
        case .maximum:
            return command("max", rpm: nil)
        case .fraction(let fraction):
            // Never trust a bad SMC reading: a floor of zero would be permission to stop both
            // fans, and a range that runs backwards is no range at all. Without a usable one,
            // full speed is the safe fallback for a held target.
            let fans = daemonReadings().flatMap { $0.isEmpty ? nil : $0 } ?? FanHardware.fans()
            guard let upper = fans.compactMap(\.maximum).min(),
                  let reportedLower = fans.compactMap(\.minimum).max(),
                  upper > max(reportedLower, 1_000) else {
                return command("max", rpm: nil)
            }
            let lower = max(reportedLower, 1_000)
            let clamped = min(1, max(0, fraction))
            let rpm = Int((Double(lower) + clamped * Double(upper - lower)).rounded())
            return command("set", rpm: rpm)
        }
    }

    /// One command through the live daemon. A hold never falls back to the CLI: ThermalForge's
    /// CLI creates an unsupervised hold that cannot be heartbeated. Automatic may use the CLI,
    /// since it only releases the fans, and is the path an emergency reset must always reach.
    private func command(_ verb: String, rpm: Int?) -> FanControlResult {
        if let socket = liveSocket() {
            guard let response = sendFramed(socket, verb: verb, rpm: rpm) else {
                if verb == "auto", let executable = executable() {
                    return runCLI(executable, ["auto"])
                }
                return .failed("ThermalForge stopped answering while changing the fans.")
            }
            if response["ok"] as? Bool == true {
                if verb != "auto" { startHeartbeat(socket) }
                return .done("Fans updated.")
            }
            let detail = (response["message"] as? String) ?? (response["error"] as? String) ?? "The daemon refused."
            return .failed("ThermalForge could not change the fans: \(detail)")
        }
        if verb == "auto", let executable = executable() {
            return runCLI(executable, ["auto"])
        }
        if executable() != nil {
            return .failed(
                "ThermalForge is installed, but its daemon isn’t answering. "
                    + "Run `sudo thermalforge install`, then choose Check Again."
            )
        }
        return .failed("ThermalForge isn’t installed, so Splash can’t change the fans.")
    }

    /// Run ThermalForge's CLI for a release: `sudo -n` only where a passwordless rule already
    /// allows it, then as the user, where the daemon or direct SMC access can still handle it.
    private func runCLI(_ executable: String, _ arguments: [String]) -> FanControlResult {
        if let result = run("/usr/bin/sudo", ["-n", executable] + arguments), result.code == 0 {
            return .done("Fans updated.")
        }
        if let result = run(executable, arguments), result.code == 0 {
            return .done("Fans updated.")
        }
        return .failed("ThermalForge could not change the fans. Allow it in System Settings, or run ThermalForge once.")
    }

    private func beat(_ socket: String) {
        _ = sendFramed(socket, verb: "heartbeat")
    }

    /// ThermalForge treats a non-oneshot hold as supervised: if the app stops checking in for 15
    /// seconds, the daemon resets the fans to Apple's curve. Keep that lease fresh while a hold is
    /// active; a crash or force-quit simply stops the heartbeat.
    private func startHeartbeat(_ socket: String) {
        if heartbeat != nil, heartbeatSocket == socket { return }
        stopHeartbeat()
        heartbeatSocket = socket
        heartbeat = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(5))
                guard !Task.isCancelled, let self else { return }
                await self.beat(socket)
            }
        }
    }

    private func stopHeartbeat() {
        heartbeat?.cancel()
        heartbeat = nil
        heartbeatSocket = nil
    }

    /// The CLI named by `SPLASH_THERMALFORGE`, else the usual Homebrew and system locations, then
    /// the app's expanded PATH.
    private func executable() -> String? {
        if let named = environment["SPLASH_THERMALFORGE"], !named.isEmpty {
            let path = (named as NSString).expandingTildeInPath
            if FileManager.default.isExecutableFile(atPath: path) { return path }
        }
        var candidates = [
            "/opt/homebrew/bin/thermalforge",
            "/usr/local/bin/thermalforge",
        ]
        let path = (environment["PATH"] ?? "").split(separator: ":").map(String.init)
            + ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"]
        candidates += path.map { "\($0)/thermalforge" }
        return candidates.first { FileManager.default.isExecutableFile(atPath: $0) }
    }

    private func liveSocket() -> String? {
        for path in socketPaths where validSocket(path) {
            for verb in ["version", "status"] {
                if let response = sendFramed(path, verb: verb),
                   response["ok"] as? Bool == true {
                    return path
                }
            }
        }
        return nil
    }

    private func validSocket(_ path: String) -> Bool {
        var info = stat()
        guard Darwin.lstat(path, &info) == 0, (info.st_mode & S_IFMT) == S_IFSOCK else { return false }
        if requireTrustedSocketOwner {
            // ThermalForge hands its root daemon's socket to the user who ran
            // `sudo thermalforge install`; root is also accepted for an older install.
            guard info.st_uid == 0 || info.st_uid == geteuid() else { return false }
            guard info.st_mode & (S_IWGRP | S_IWOTH) == 0 else { return false }
        }
        return true
    }

    /// One framed request, as ThermalForge v0.2+ reads it: a big-endian byte count, then JSON.
    /// Splash never sets `oneshot`: every hold must stay supervised.
    private func sendFramed(_ path: String, verb: String, rpm: Int? = nil) -> [String: Any]? {
        var request: [String: Any] = ["v": Self.protocolVersion, "verb": verb, "oneshot": false]
        if let rpm { request["rpm"] = rpm }
        guard let body = try? JSONSerialization.data(withJSONObject: request),
              !body.isEmpty, body.count <= Self.maximumRequestBytes
        else { return nil }
        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }
        defer { Darwin.close(fd) }
        // A daemon that closes before replying must fail the write with EPIPE, not raise
        // SIGPIPE and terminate Splash.
        var noSignal: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &noSignal, socklen_t(MemoryLayout<Int32>.size))
        var limit = timeval(tv_sec: Int(timeout),
                           tv_usec: Int32((timeout - floor(timeout)) * 1_000_000))
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &limit, socklen_t(MemoryLayout<timeval>.size))
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &limit, socklen_t(MemoryLayout<timeval>.size))
        var address = sockaddr_un()
        address.sun_len = UInt8(MemoryLayout<sockaddr_un>.size)
        address.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        guard bytes.count < MemoryLayout.size(ofValue: address.sun_path) else { return nil }
        withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: bytes) }
        guard connectSocket(fd, to: &address) else { return nil }
        var length = UInt32(body.count).bigEndian
        let header = withUnsafeBytes(of: &length) { Data($0) }
        guard write(header, to: fd), write(body, to: fd),
              let header = readExactly(4, from: fd),
              header.count == 4
        else { return nil }
        let count = Int(header[0]) << 24 | Int(header[1]) << 16 | Int(header[2]) << 8 | Int(header[3])
        guard count > 0, count <= Self.maximumResponseBytes, let response = readExactly(count, from: fd) else {
            return nil
        }
        return (try? JSONSerialization.jsonObject(with: response)) as? [String: Any]
    }

    /// Connect without blocking for longer than `timeout`: a wedged daemon whose listen backlog is
    /// full must not stall the app, especially while quitting and waiting for a fan release.
    private func connectSocket(_ fd: Int32, to address: inout sockaddr_un) -> Bool {
        let flags = fcntl(fd, F_GETFL, 0)
        guard flags >= 0, fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0 else { return false }
        let result = withUnsafePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        if result != 0 {
            guard errno == EINPROGRESS else { return false }
            let deadline = Date().addingTimeInterval(timeout)
            var ready = false
            while true {
                let remaining = deadline.timeIntervalSinceNow
                guard remaining > 0 else { break }
                var descriptor = pollfd(fd: fd, events: Int16(POLLOUT), revents: 0)
                let milliseconds = Int32(max(1, min(remaining * 1_000, Double(Int32.max - 1))))
                let polled = Darwin.poll(&descriptor, 1, milliseconds)
                if polled < 0 {
                    if errno == EINTR { continue }
                    break
                }
                if polled == 0 { break }
                var error: Int32 = 0
                var length = socklen_t(MemoryLayout<Int32>.size)
                guard getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &length) == 0, error == 0 else {
                    return false
                }
                ready = true
                break
            }
            guard ready else { return false }
        }
        return fcntl(fd, F_SETFL, flags) == 0
    }

    private func write(_ data: Data, to fd: Int32) -> Bool {
        data.withUnsafeBytes { raw in
            var offset = 0
            while offset < raw.count {
                let wrote = Darwin.write(fd, raw.baseAddress!.advanced(by: offset), raw.count - offset)
                if wrote < 0, errno == EINTR { continue }
                if wrote <= 0 { return false }
                offset += wrote
            }
            return true
        }
    }

    private func readExactly(_ count: Int, from fd: Int32) -> Data? {
        var data = Data(count: count)
        var offset = 0
        while offset < count {
            let read = data.withUnsafeMutableBytes { raw in
                Darwin.read(fd, raw.baseAddress!.advanced(by: offset), count - offset)
            }
            if read < 0, errno == EINTR { continue }
            if read <= 0 { return nil }
            offset += read
        }
        return data
    }

    private struct CommandResult { var code: Int32 }

    private func run(_ executable: String, _ arguments: [String]) -> CommandResult? {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        do { try process.run() } catch { return nil }
        process.waitUntilExit()
        return .init(code: process.terminationStatus)
    }
}
