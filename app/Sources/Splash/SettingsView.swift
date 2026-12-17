import SwiftUI

/// The Settings window, from Splash > Settings… or the menu bar's panel: whether the app's icon
/// shows in the Dock and the menu bar. One stays on, so that its window and Settings stay within
/// reach; without the Dock icon the app runs as an accessory with no menu bar of its own.
struct SettingsView: View {
    @Environment(AppState.self) private var state

    var body: some View {
        @Bindable var state = state
        Form {
            Section {
                Toggle("Show icon in Dock", isOn: $state.showsDockIcon)
                    .disabled(!state.showsMenuBarIcon)
                Toggle("Show icon in menu bar", isOn: $state.showsMenuBarIcon)
                    .disabled(!state.showsDockIcon)
            } header: {
                Text("App Icon")
            } footer: {
                Text("Splash keeps one icon on so that its window and Settings stay within reach.")
            }
        }
        .formStyle(.grouped)
        .frame(width: 420)
        .fixedSize(horizontal: false, vertical: true)
    }
}
