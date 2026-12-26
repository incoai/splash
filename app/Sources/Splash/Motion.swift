import AppKit
import SwiftUI

/// The app's motion: `quick` for touch and feedback, `settle` for changes of state, `glide` for travel.
/// AppKit's popup fade and the transcript page's CSS (`--quick`, `--settle`) keep the same values.
@MainActor
enum Motion {
    static var reduced: Bool { NSWorkspace.shared.accessibilityDisplayShouldReduceMotion }
    static let quick = Animation.easeOut(duration: 0.12)
    static var settle: Animation? { reduced ? nil : .spring(settleSpring) }
    static var glide: Animation? { reduced ? nil : .smooth(duration: 0.4) }
    static let settleSeconds = 0.24
    static let settleSpring = Spring.smooth(duration: settleSeconds)

    /// Removal is unanimated: `identity` would keep the row drawn until the change's animations end.
    static var comingAndGoing: AnyTransition {
        .asymmetric(insertion: .opacity.animation(settle?.delay(settleSeconds)), removal: .opacity.animation(nil))
    }
}
