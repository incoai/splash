import AppKit

/// The app's icon in the Dock, where the user has it hidden while the window is minimized or
/// closed (`AppState.hideDockIcon`): the app then runs as an accessory, from the menu bar's item
/// alone, and the icon comes back with the window, which the panel's Open rows bring forward.
@MainActor
final class DockIcon {
    /// The app whose choice hides the icon and whose window is the one it hides for; weak, as the
    /// app holds this.
    private weak var state: AppState?
    /// Whether the app runs as an accessory now, so that `sync` changes the policy only on a step
    /// from one to the other.
    private var accessory: Bool
    private var observers: [NSObjectProtocol] = []

    init() {
        accessory = NSApp.activationPolicy() == .accessory
    }

    /// Keeps the icon in step with `state`'s, from now on: a window minimized or back, and the
    /// window opened and closed, which `AppState` asks of it.
    func start(_ state: AppState) {
        self.state = state
        for name in [NSWindow.didMiniaturizeNotification, NSWindow.didDeminiaturizeNotification] {
            observers.append(NotificationCenter.default.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.sync() }
            })
        }
        sync()
    }

    /// The app's window, as the user sees it now; the panels and popups are none of it, and a
    /// window closed and opened again is found again by its title.
    var window: NSWindow? {
        NSApp.windows.first { $0.title == "Splash" && !($0 is NSPanel) }
    }

    /// Sets the app's activation policy to what the icon's now: hidden, the app an accessory,
    /// where the user has it and the window is minimized or closed; else shown, the app regular
    /// again and activated, its window coming forward with it.
    func sync() {
        guard let state else { return }
        let hide = DockIcon.hides(hides: state.hideDockIcon, windowShows: state.windowShows,
                                  miniaturized: window?.isMiniaturized ?? false)
        guard hide != accessory else { return }
        accessory = hide
        _ = NSApp.setActivationPolicy(hide ? .accessory : .regular)
        if !hide { NSApp.activate() }
    }

    /// Whether the icon hides for a choice of `hides`, a window that shows or, closed, does not,
    /// and one that is, or is not, minimized: where the user has it and the window is not up.
    nonisolated static func hides(hides: Bool, windowShows: Bool, miniaturized: Bool) -> Bool {
        hides && (!windowShows || miniaturized)
    }
}
