import AppKit
import Foundation
import SwiftUI
import Testing

@testable import Splash

/// The Settings window's icon switches: kept from one launch to the next, with one of the two icons
/// always on so that the app's window and Settings stay within reach.
@MainActor
@Suite(.serialized)
struct SettingsTests {
    @Test func theIconsAreKeptFromOneLaunchToTheNext() {
        let (state, folder) = AppState.forTests()
        let (other, otherFolder) = AppState.forTests()
        defer { [folder, otherFolder].forEach { try? FileManager.default.removeItem(at: $0) } }
        #expect(state.showsDockIcon && state.showsMenuBarIcon)
        #expect(other.showsDockIcon && other.showsMenuBarIcon)

        state.showsDockIcon = false
        let dockHidden = AppState.forTests(in: folder)
        #expect(!dockHidden.showsDockIcon && dockHidden.showsMenuBarIcon)
        #expect(other.showsDockIcon && AppState.forTests(in: otherFolder).showsDockIcon)

        state.showsDockIcon = true
        state.showsMenuBarIcon = false
        let menuBarHidden = AppState.forTests(in: folder)
        #expect(menuBarHidden.showsDockIcon && !menuBarHidden.showsMenuBarIcon)
        #expect(other.showsMenuBarIcon && AppState.forTests(in: otherFolder).showsMenuBarIcon)
    }

    @Test func oneIconStaysOn() {
        let (state, folder) = AppState.forTests()
        defer { try? FileManager.default.removeItem(at: folder) }
        state.showsDockIcon = false
        state.showsMenuBarIcon = false
        #expect(state.showsDockIcon && !state.showsMenuBarIcon)
        state.showsDockIcon = true
        state.showsMenuBarIcon = false
        state.showsDockIcon = false
        #expect(state.showsDockIcon && !state.showsMenuBarIcon)
    }

    @Test func bothIconsOffComesBackToBothOn() {
        let (state, folder) = AppState.forTests()
        defer { try? FileManager.default.removeItem(at: folder) }
        // A defaults file changed outside the app can hold both off; the next launch brings both back.
        state.defaults.set(false, forKey: Preference.dockIcon)
        state.defaults.set(false, forKey: Preference.menuBarIcon)
        let launched = AppState.forTests(in: folder)
        #expect(launched.showsDockIcon && launched.showsMenuBarIcon)
        #expect(launched.defaults.object(forKey: Preference.dockIcon) == nil)
        #expect(launched.defaults.object(forKey: Preference.menuBarIcon) == nil)
    }

    @Test func removingTheMenuBarItemRestoresTheDockIconFirst() {
        let (state, folder) = AppState.forTests()
        defer { try? FileManager.default.removeItem(at: folder) }
        state.showsDockIcon = false
        var restoredWithMenuBarIcon = false
        state.dockIconChanged = {
            restoredWithMenuBarIcon = state.showsDockIcon && state.showsMenuBarIcon
        }

        state.showsMenuBarIcon = false

        #expect(restoredWithMenuBarIcon)
        #expect(state.showsDockIcon && !state.showsMenuBarIcon)
        let launched = AppState.forTests(in: folder)
        #expect(launched.showsDockIcon && !launched.showsMenuBarIcon)
    }

    @Test func keepingTheMenuBarItemDoesNotRestoreTheDockIcon() {
        let (state, folder) = AppState.forTests()
        defer { try? FileManager.default.removeItem(at: folder) }
        state.showsDockIcon = false
        var dockChanges = 0
        state.dockIconChanged = { dockChanges += 1 }

        state.showsMenuBarIcon = true
        state.showsMenuBarIcon = true

        #expect(!state.showsDockIcon && state.showsMenuBarIcon)
        #expect(dockChanges == 0)
    }

    @Test func hidingTheDockIconNotifiesTheApp() {
        let (state, folder) = AppState.forTests()
        defer { try? FileManager.default.removeItem(at: folder) }
        var shown: [Bool] = []
        state.dockIconChanged = { shown.append(state.showsDockIcon) }
        state.showsDockIcon = false
        state.showsDockIcon = false
        state.showsDockIcon = true
        #expect(shown == [false, true])
    }

    @Test func theDockIconSettingPicksTheActivationPolicy() {
        #expect(AppDelegate.activationPolicy(showsDockIcon: true) == .regular)
        #expect(AppDelegate.activationPolicy(showsDockIcon: false) == .accessory)
    }
}

/// The Settings window drawn to `settings-*.png` in `SPLASH_APP_SNAPSHOTS`, light and dark, for
/// people to review its look: both icons on, and one hidden.
@MainActor
@Suite(.serialized, .enabled(if: Snapshot.directory != nil))
struct SettingsPictures {
    @Test func showcase() async {
        let (state, folder) = AppState.forTests()
        defer { try? FileManager.default.removeItem(at: folder) }
        await Snapshot.save("settings", size: CGSize(width: 420, height: 180), SettingsView().environment(state))
        state.showsDockIcon = false
        await Snapshot.save("settings-menu-bar-only", size: CGSize(width: 420, height: 180), SettingsView().environment(state))
    }
}
