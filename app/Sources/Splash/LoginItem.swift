import ServiceManagement

/// The app's entry in the Mac's login items, which launches it at login as the user has it
/// (`AppState.launchAtLogin`). The system keeps the entry, which the user manages in the
/// system's settings too, so it is the truth of the choice, from one launch to the next.
protocol LoginItem: Sendable {
    /// Whether the system will launch the app at login: the entry registered, approved, or
    /// registered awaiting the user's approval, which the user granted there.
    func enabled() async -> Bool
    /// Sets the entry, registering or unregistering it; the state the system keeps it in after,
    /// which is the truth the choice takes, a refusal among them.
    func set(_ on: Bool) async -> Bool
}

/// The entry the system keeps for the app itself, which its ServiceManagement answers for. Its
/// answers are round-trips with the system's service, which a first registration in a build the
/// service hasn't trusted can take long to settle: they run on a task of their own, where a slow
/// answer waits on a spare thread, the main thread napping, the app's UI moving on.
struct AppLoginItem: LoginItem, Sendable {
    func enabled() async -> Bool {
        await Task.detached(priority: .utility) { Self.kept() }.value
    }

    func set(_ on: Bool) async -> Bool {
        await Task.detached(priority: .utility) {
            let service = SMAppService.mainApp
            if on { _ = try? service.register() } else { _ = try? service.unregister() }
            return Self.kept()
        }.value
    }

    /// Whether the service keeps the entry as one that launches the app at login.
    private static func kept() -> Bool {
        let status = SMAppService.mainApp.status
        return status == .enabled || status == .requiresApproval
    }
}
