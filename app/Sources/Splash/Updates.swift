import Combine
import Foundation
import Sparkle

/// Updates the app with Sparkle; an app built without the release key (`dev/tools/package_app.py`) checks nothing.
@MainActor @Observable
final class Updates {
    private(set) var canCheck = false
    @ObservationIgnored private let controller = SPUStandardUpdaterController(
        startingUpdater: false, updaterDelegate: nil, userDriverDelegate: nil)
    @ObservationIgnored private var observation: AnyCancellable?

    init() {
        // Sparkle changes it on the main thread.
        observation = controller.updater.publisher(for: \.canCheckForUpdates)
            .sink { [weak self] canCheck in MainActor.assumeIsolated { self?.canCheck = canCheck } }
    }

    func start() {
        guard Bundle.main.object(forInfoDictionaryKey: "SUPublicEDKey") != nil else { return }
        controller.startUpdater()
    }

    func check() {
        controller.checkForUpdates(nil)
    }
}
