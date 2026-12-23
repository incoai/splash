import Testing

@testable import Splash

/// What the Dock takes of the app's icon as the window is minimized or closed, and the user has
/// it hidden.
struct DockIconTests {
    /// The icon hides where the user has it hidden and the window is not up, minimized or closed:
    /// the app an accessory, from the menu bar's item alone. Else it shows, the app a regular one
    /// of the Dock's.
    @Test func theIconHidesOnlyWhereTheWindowIsNotUp() {
        #expect(DockIcon.hides(hides: true, windowShows: false, miniaturized: false))
        #expect(DockIcon.hides(hides: true, windowShows: true, miniaturized: true))
        #expect(!DockIcon.hides(hides: true, windowShows: true, miniaturized: false))
        #expect(!DockIcon.hides(hides: false, windowShows: false, miniaturized: false))
        #expect(!DockIcon.hides(hides: false, windowShows: true, miniaturized: true))
        #expect(!DockIcon.hides(hides: false, windowShows: true, miniaturized: false))
    }
}
