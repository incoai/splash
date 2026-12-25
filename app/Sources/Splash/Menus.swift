import SwiftUI

/// The menu bar item's panel.
struct MenuBarPanel: View {
    @Environment(AppState.self) private var state
    @Environment(\.openWindow) private var openWindow
    @State private var models = false
    /// Measured, as a scroll view asks for no height of its own.
    @State private var modelRows: CGFloat = 0
    @State private var agents = false
    @State private var fanModes = false

    var body: some View {
        let server = state.server
        let model = server.phase == .stopped ? nil : server.model
        VStack(alignment: .leading, spacing: 1) {
            HStack(spacing: 10) {
                StatusMark(look: state.serverStatus.look, since: server.since)
                VStack(alignment: .leading, spacing: 1) {
                    Text(model.map(state.displayName(of:)) ?? "No model running")
                        .font(.headline)
                        .truncationMode(.tail)
                    if model != nil { Text(state.serverStatus.phrase).font(.callout).foregroundStyle(.secondary) }
                }
                .lineLimit(1)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            if let note = state.serverStatus.note {
                Text(note).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 10).padding(.bottom, 6)
            }
            if server.phase == .ready {
                totals(server.activity)
            }
            if let download = state.downloadStatus {
                Text(download).font(.callout).foregroundStyle(.secondary).padding(.horizontal, 10).padding(.bottom, 6)
            }
            Divider().padding(.horizontal, 8).padding(.vertical, 4)
            PanelRow(title: "Open Server") { show(.server) }
            PanelRow(title: "Open Chat") { show(.chat) }
            Divider().padding(.horizontal, 8).padding(.vertical, 4)
            if !state.installed.isEmpty {
                // Not animated: rows that slide in draw over the ones they move past.
                PanelRow(title: "Model", open: models) { models.toggle() }
                if models {
                    let checked = state.checkedModel
                    ScrollView {
                        VStack(spacing: 1) {
                            ForEach(state.installed) { model in
                                PanelRow(title: state.displayName(of: model.id), indent: true, check: model.id == checked) {
                                    state.choose(model.id)
                                }
                                .disabled(!state.canStart(model.id))
                            }
                        }
                        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { modelRows = $0 }
                    }
                    .frame(height: min(modelRows, 280))
                    .scrollBounceBehavior(.basedOnSize)
                }
            }
            if !state.fanless {
                PanelRow(title: "Fan Mode", shortcut: state.fanMode.title, open: fanModes) { fanModes.toggle() }
                if fanModes {
                    ForEach(FanMode.offered(fanless: false)) { mode in
                        PanelRow(title: mode.title, indent: true, check: mode == state.fanMode) {
                            state.setFanMode(mode)
                        }
                    }
                }
            }
            if let stop = state.stopItem {
                PanelRow(title: "Stop \(state.displayName(of: stop.model))") { state.stop() }
                    .disabled(!stop.enabled)
            }
            if server.phase == .ready {
                PanelRow(title: "Coding Agents", open: agents) { agents.toggle() }
                if agents {
                    ForEach(Agent.allCases) { agent in
                        PanelRow(title: state.agentFolder == nil ? "\(agent.title)…" : agent.title, indent: true) {
                            openWindow(id: "main")
                            state.open(agent)
                        }
                    }
                    PanelRow(title: "Choose Folder…", shortcut: state.agentFolder?.lastPathComponent, indent: true) {
                        state.chooseAgentFolder()
                    }
                    CopyButton(copy: state.copyAPIAddress) { PanelLabel(title: "Copy API Address", indent: true, check: $0) }
                        .buttonStyle(.hoverFlush)
                }
            }
            if server.running || !state.installed.isEmpty {
                Divider().padding(.horizontal, 8).padding(.vertical, 4)
            }
            PanelRow(title: "Quit Splash", shortcut: "⌘Q") { NSApp.terminate(nil) }
        }
        .padding(6)
        .frame(width: 300)
        .onAppear { state.panelShows = true }
        .onDisappear { state.panelShows = false }
    }

    private func totals(_ activity: Server.Activity) -> some View {
        let memory = activity.memory.map { Format.parts(Format.memory($0)) }
        return VStack(spacing: 10) {
            HStack(spacing: 0) {
                Figure(value: activity.generation.map(Format.whole), unit: "tok/s", caption: "Answering", compact: true)
                Figure(value: activity.served.formatted(), caption: "Requests", compact: true)
                Figure(value: memory?.0, unit: memory?.1, caption: "Memory", compact: true)
            }
            HStack(spacing: 0) {
                Figure(value: Format.count(activity.generated), caption: "Generated", compact: true)
                Figure(value: Format.count(activity.read), caption: "Prompt read", compact: true)
                Figure(value: Format.count(activity.cached), caption: "From cache", compact: true)
            }
        }
        .padding(.horizontal, 10)
        .padding(.bottom, 8)
        .animation(Motion.settle, value: activity)
    }

    private func show(_ section: AppState.Section) {
        state.section = section
        openWindow(id: "main")
        NSApp.activate()
    }
}

private struct PanelRow: View {
    let title: String
    var shortcut: String?
    var open: Bool?
    var indent = false
    var check = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            PanelLabel(title: title, shortcut: shortcut, open: open, indent: indent, check: check)
        }
        .buttonStyle(.hoverFlush)
        .accessibilityValue(open.map { $0 ? "Expanded" : "Collapsed" } ?? "")
        .accessibilityAddTraits(check ? .isSelected : [])
    }
}

private struct PanelLabel: View {
    let title: String
    var shortcut: String?
    var open: Bool?
    var indent = false
    var check = false

    var body: some View {
        HStack {
            Text(title)
            Spacer()
            if let shortcut { Text(shortcut).foregroundStyle(.secondary) }
            if let open {
                Image(systemName: "chevron.right")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .rotationEffect(.degrees(open ? 90 : 0))
                    .accessibilityHidden(true)
            }
            if check {
                Image(systemName: "checkmark").font(.system(size: 12, weight: .semibold)).foregroundStyle(.secondary)
            }
        }
        .padding(.leading, indent ? 22 : 10)
        .padding(.trailing, 10)
        .padding(.vertical, 5)
    }
}
