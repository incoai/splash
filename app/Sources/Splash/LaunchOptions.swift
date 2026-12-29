import SwiftUI

struct LaunchOptions: View {
    @Environment(AppState.self) private var state
    @State var advanced = false
    @State var expanded: Set<LaunchOption.Section> = []
    @State var more = false
    @State var row = ScrollTarget()

    var body: some View {
        let family = state.family(of: state.selection)
        let groups = Self.groups(for: family, settings: state.options)
        GroupedSection {
            ForEach(Self.options(.main, for: family)) { OptionRow(option: $0, family: family) }
            StartsLastModelRow()
            if state.server.phase == .ready, let cost = state.server.lanesCost {
                LanesCostNote(cost: cost)
            }
            if state.server.phase == .ready, let concurrency = state.server.concurrency {
                ConcurrencyNote(concurrency: concurrency)
            }
            DisclosureRow(title: "Advanced", open: row.disclosure($advanced) { row.view },
                          count: groups.reduce(0) { $0 + $1.count })
                .background(ViewAnchor { row.view = $0 })
            if advanced {
                ForEach(groups) { group in
                    let section = group.id
                    let open = Binding(get: { expanded.contains(section) }, set: { show in
                        if show { expanded.insert(section) } else { expanded.remove(section) }
                    })
                    OptionDisclosure(title: section.rawValue, open: open, hint: group.preview, count: group.count, scroll: row)
                        .padding(.leading, 14)
                    if open.wrappedValue {
                        ForEach(group.rows) { option in
                            if option.flag == "--sampling-default" {
                                SamplingRows(family: family, more: $more, scroll: row)
                            } else if let cache = group.fileCache(for: option) {
                                VStack(alignment: .leading, spacing: 12) {
                                    OptionRow(option: option, family: family)
                                    OptionRow(option: cache, family: family)
                                        .environment(\.optionRowShortTitle, "File cache")
                                        .padding(.leading, 18)
                                }
                                .padding(.leading, 42)
                            } else {
                                OptionRow(option: option, family: family).padding(.leading, 42)
                            }
                        }
                    }
                    if section == .cache, state.server.phase == .ready, let off = state.server.cacheOff {
                        CacheOffNote(reason: off).padding(.leading, 42)
                    }
                }
            }
        } header: {
            HStack(alignment: .firstTextBaseline) {
                SectionTitle(text: LaunchOption.Section.main.rawValue)
                Spacer()
                // Laid out while hidden, so that the header keeps its height.
                let defaults = state.options.defaults(for: family)
                let changed = state.options != defaults || state.startsLastModel
                Button("Restore Defaults") {
                    state.options = defaults
                    state.startsLastModel = false
                }
                    .buttonStyle(.hover)
                    .foregroundStyle(.tint)
                    .font(.callout)
                    .padding(.trailing, -6)
                    .opacity(changed ? 1 : 0)
                    .animation(changed ? Motion.settle : nil, value: changed)
                    .disabled(!changed)
                    .accessibilityHidden(!changed)
            }
        }
        // Points SwiftUI moves frame by frame, for scrolling to the options Advanced opens.
        .background(alignment: .top) { ViewAnchor { row.top = $0 }.frame(width: 1, height: 1) }
        .background(alignment: .bottom) { ViewAnchor { row.pushed = $0 }.frame(width: 1, height: 1) }
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { row.height = $0 }
    }

    nonisolated static func options(_ section: LaunchOption.Section, for family: ModelFamily) -> [LaunchOption] {
        LaunchOption.all.filter { $0.section == section && family.uses($0.flag) }
    }

    struct OptionGroup: Identifiable {
        let id: LaunchOption.Section
        let options: [LaunchOption]
        let count: Int

        private static let fileCaches = ["--expert-memory": "--expert-file-cache", "--ple-memory": "--ple-file-cache"]

        var rows: [LaunchOption] {
            options.filter { !Self.fileCaches.values.contains($0.flag) }
        }

        func fileCache(for option: LaunchOption) -> LaunchOption? {
            guard let flag = Self.fileCaches[option.flag] else { return nil }
            return options.first { $0.flag == flag }
        }

        var preview: String? {
            switch id {
            case .main: nil
            case .memory: options.contains { $0.flag == "--expert-memory" } ? "KV cache · Experts" : "KV cache"
            case .cache: "Size · Checkpoints"
            case .inference: options.contains { $0.flag == "--loop-adapter" } ? "Loop · Precision" : "Precision · Repeatability"
            case .network: "Port · API key"
            case .api: options.contains { $0.flag == "--default-reasoning-effort" } ? "Thinking · Sampling" : "Aliases · Sampling"
            case .requests: "Queue · Timeouts"
            }
        }
    }

    nonisolated static func groups(for family: ModelFamily, settings: ServeSettings) -> [OptionGroup] {
        LaunchOption.Section.allCases.dropFirst().compactMap { section in
            let items = options(section, for: family)
            guard !items.isEmpty else { return nil }
            let count = items.reduce(0) { total, option in
                guard let value = settings[option.flag] else { return total }
                return total + (option.flag == "--sampling-default" ? Sampling.values(value).count : 1)
            }
            return OptionGroup(id: section, options: items, count: count)
        }
    }
}

private struct OptionDisclosure: View {
    let title: String
    @Binding var open: Bool
    var hint: String?
    let count: Int
    let scroll: ScrollTarget
    @State private var anchor = Anchor()

    var body: some View {
        DisclosureRow(title: title, open: scroll.disclosure($open) { anchor.view }, hint: hint, count: count)
            .fontWeight(.medium)
            .frame(height: Grouped.line)
            .accessibilityIdentifier("launch." + title)
            .background(ViewAnchor { anchor.view = $0 })
    }
}

extension EnvironmentValues {
    @Entry var optionRowShortTitle: String?
    @Entry var optionRowHovered = false
    @Entry var optionRowModified = false
    @Entry var optionRowNeeds: String?
}

/// Set as the launch options are, though it is the app's own and no flag of the server's.
private struct StartsLastModelRow: View {
    @Environment(AppState.self) private var state
    @State private var hovered = false

    var body: some View {
        @Bindable var state = state
        Toggle(isOn: $state.startsLastModel) {
            OptionLabel(title: "Start when Splash opens",
                        help: "Starts the last model you picked each time Splash opens, after an update too.")
        }
        .environment(\.optionRowHovered, hovered)
        .environment(\.optionRowModified, state.startsLastModel)
        .contentShape(.rect)
        .onHover { hovered = $0 }
    }
}

private struct LanesCostNote: View {
    let cost: Server.LanesCost

    var body: some View {
        Label("The model running answers \(cost.lanes) requests at once, which leaves \(ContextLength.title(cost.context)) of context; 4 would leave \(ContextLength.title(cost.defaultContext)).",
              systemImage: "info.circle")
            .font(.callout)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private struct ConcurrencyNote: View {
    let concurrency: Server.Concurrency

    var body: some View {
        if let first = concurrency.typical.first {
            let held = ["\(first.requests) \(first.requests == 1 ? "request" : "requests") of \(first.context / 1024)K tokens at once"]
                + concurrency.typical.dropFirst().map { "\($0.requests) of \($0.context / 1024)K" }
            Label("This Mac’s memory holds \(held.formatted(.list(type: .and))), of the \(concurrency.lanes) requests the model running may answer; more wait for memory.",
                  systemImage: "info.circle")
                .font(.callout)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

private struct CacheOffNote: View {
    let reason: String

    var body: some View {
        Label("The model running has the SSD cache off: \(reason).", systemImage: "exclamationmark.triangle.fill")
            .font(.callout)
            .foregroundStyle(.secondary)
            .symbolRenderingMode(.multicolor)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private struct OptionLabel: View {
    let title: String
    let help: String
    @Environment(\.optionRowShortTitle) private var shortTitle
    @Environment(\.optionRowHovered) private var hovered
    @Environment(\.optionRowModified) private var modified
    @Environment(\.optionRowNeeds) private var needs
    @State private var shown = false
    @FocusState private var focused: Bool

    var body: some View {
        let visible = hovered || shown || focused
        HStack(spacing: 4) {
            Group {
                if let shortTitle {
                    Text(shortTitle).font(.callout).foregroundStyle(.secondary)
                } else {
                    Text(title)
                }
            }
            .accessibilityLabel(modified ? "\(title), modified" : title)
            if modified {
                Circle()
                    .fill(.tint)
                    .frame(width: 6, height: 6)
                    .help("Restore Defaults clears this saved setting.")
                    .accessibilityHidden(true)
            }
            Button { shown.toggle() } label: {
                Image(systemName: "info.circle").foregroundStyle(.secondary)
            }
            .buttonStyle(.borderless)
            .focused($focused)
            .opacity(visible ? 1 : 0)
            .animation(Motion.quick, value: visible)
            // A dimmed option still explains itself.
            .environment(\.isEnabled, true)
            .accessibilityLabel("About \(title)")
            .popover(isPresented: $shown, arrowEdge: .bottom) {
                VStack(alignment: .leading, spacing: 6) {
                    Text(help)
                    if let needs { Text(needs).foregroundStyle(.secondary) }
                }
                .fixedSize(horizontal: false, vertical: true)
                .frame(width: 280, alignment: .leading)
                .padding(12)
            }
        }
    }
}

private struct OptionLabeled<Content: View>: View {
    let title: String
    let help: String
    @ViewBuilder let content: Content

    var body: some View {
        LabeledContent {
            content
        } label: {
            OptionLabel(title: title, help: help)
        }
    }
}

private struct SamplingRows: View {
    let family: ModelFamily
    @Binding var more: Bool
    let scroll: ScrollTarget
    @Environment(AppState.self) private var state

    var body: some View {
        let values = Sampling.values(state.options["--sampling-default"])
        ForEach(Sampling.main) { row($0).padding(.leading, 42) }
        OptionDisclosure(title: "More sampling options", open: $more,
                         count: Sampling.more.count { values[$0.name] != nil }, scroll: scroll)
            .padding(.leading, 42)
        if more {
            ForEach(Sampling.more) { row($0).padding(.leading, 56) }
        }
    }

    private func row(_ setting: Sampling.Setting) -> some View {
        let field = LaunchOption.Value(prompt: Sampling.placeholder(setting, family), message: "",
                                       parse: { Sampling.parse(setting, $0) })
        return OptionRow(option: LaunchOption(flag: "--sampling-default", title: setting.title, help: setting.help, section: .api,
                                              kind: .text(field, list: false)),
                         family: family, part: setting)
    }
}

private struct OptionRow: View {
    @Environment(AppState.self) private var state
    let option: LaunchOption
    let family: ModelFamily
    /// The part of the option's value the row sets; nil for the whole value.
    var part: Sampling.Setting?
    @State private var hovered = false

    var body: some View {
        @Bindable var state = state
        let whole = Binding(get: { state.options[option.flag] }, set: { state.options[option.flag] = $0 })
        let value = part.map { part in
            Binding(get: { Sampling.values(whole.wrappedValue)[part.name] },
                    set: { new in
                        var values = Sampling.values(whole.wrappedValue)
                        values[part.name] = new
                        whole.wrappedValue = Sampling.stored(values)
                    })
        } ?? whole
        let applies = option.applies(state.options)
        let takes = { family.takes(option.flag, $0) }
        VStack(alignment: .leading, spacing: 6) {
            Group {
                switch option.kind {
                case .toggle(let on):
                    Toggle(isOn: Binding(get: { applies && (value.wrappedValue == "true") == on },
                                         set: { value.wrappedValue = $0 == on ? "true" : nil })) {
                        OptionLabel(title: option.title, help: option.help)
                    }
                case .choice(_, _, let custom):
                    let listed = value.wrappedValue.map { family.listed(option.flag, $0) }
                    let chosen = Binding(get: { listed == family.standard(option.flag) ? nil : listed },
                                         set: { value.wrappedValue = $0 })
                    ChoicePicker(title: option.title, help: option.help, choices: option.choices(for: family), custom: custom,
                                 family: family, takes: takes, value: chosen)
                case .text(let custom, _):
                    TextRow(title: option.title, help: option.help, custom: custom, takes: takes, value: value)
                case .folder:
                    FolderRow(title: option.title, help: option.help, value: value)
                case .secret:
                    TextRow(title: option.title, help: option.help, custom: LaunchOption.Value(prompt: "None", message: "", parse: { $0.isEmpty ? nil : $0 }),
                            takes: takes, secure: true, value: $state.options.apiKey, left: state.keepKey)
                        .disabled(state.keyProblem != nil)
                }
            }
            .disabled(!applies)
            .environment(\.optionRowHovered, hovered)
            .environment(\.optionRowModified, value.wrappedValue != nil)
            .environment(\.optionRowNeeds, option.lacks(state.options))
            .contentShape(.rect)
            .onHover { hovered = $0 }
            // Unanimated, or the old and the new value cross-fade in the field.
            .transaction { $0.animation = nil }
            .geometryGroup()
            if let warning = option.warning(state.options)
                ?? value.wrappedValue.flatMap({ family.refusal(option.flag, $0) ?? family.caution(option.flag, $0) }) {
                Label(warning, systemImage: "exclamationmark.triangle.fill")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .symbolRenderingMode(.multicolor)
                    .id(warning)
                    .transition(Motion.comingAndGoing)
            }
        }
    }
}

private struct ChoicePicker: View {
    @Environment(\.optionRowShortTitle) private var shortTitle
    let title: String
    let help: String
    /// Nil the default.
    let choices: [(value: String?, title: String)]
    let custom: LaunchOption.Value?
    let family: ModelFamily
    let takes: (String) -> Bool
    @Binding var value: String?
    @State private var typing = false

    /// Item IDs that are no values.
    private static let none = "\u{0}default", other = "\u{0}custom"

    var body: some View {
        let typed = value.flatMap { value in
            choices.contains { $0.value == value } ? nil : custom.map { PopupItem(id: value, title: $0.title(value)) }
        }
        let items = choices.map { PopupItem(id: $0.value ?? Self.none, title: $0.title, badge: $0.value == nil ? "Default" : nil) }
            + [typed].compactMap { $0 }
            + (custom == nil ? [] : [PopupItem(id: Self.other, title: "Custom…", separated: true)])
        let shown = (items.first { $0.id == value } ?? items.first { $0.id == Self.none })?.title ?? ""
        OptionLabeled(title: title, help: help) {
            let menu = PopupMenu(items: items, chosen: value ?? Self.none) { choice in
                if choice == Self.other { typing = true } else { value = choice == Self.none ? nil : choice }
            } label: {
                HStack(spacing: 5) {
                    Text(shown)
                        .foregroundStyle(value.map(takes) == false ? .tertiary : .primary)
                    MenuChevron()
                }
                .optionField()
            }
            .accessibilityLabel(title)
            .accessibilityValue(shown)
            if shortTitle == nil {
                menu
            } else {
                menu.controlSize(.small).font(.callout)
            }
        }
        .sheet(isPresented: $typing) {
            if let custom {
                CustomValueSheet(title: title, custom: custom, message: custom.message(family), takes: takes,
                                 initial: value.map(custom.text) ?? "") { value = $0 }
            }
        }
    }
}

private struct TextRow: View {
    let title: String
    let help: String
    let custom: LaunchOption.Value
    let takes: (String) -> Bool
    var secure = false
    @Binding var value: String?
    var left: () -> Void = {}
    @State private var text = ""
    @FocusState private var focused: Bool

    var body: some View {
        OptionLabeled(title: title, help: help) {
            Group {
                if secure {
                    SecureField(title, text: $text, prompt: Text(custom.prompt))
                } else {
                    TextField(title, text: $text, prompt: Text(custom.prompt))
                }
            }
            .labelsHidden()
            .textFieldStyle(.plain)
            .multilineTextAlignment(.trailing)
            .focused($focused)
            .onSubmit {
                show()
                left()
            }
            .optionField(focused: focused, invalid: taken(text) == nil)
            .frame(maxWidth: 220)
        }
        .onAppear(perform: show)
        .onDisappear { if focused { left() } }
        .onChange(of: text) { if let taken = taken(text) { value = taken } }
        .onChange(of: value) { if taken(text) != .some(value) { show() } }
        .onChange(of: focused) {
            if !focused {
                show()
                left()
            }
        }
    }

    /// The value `text` sets: `.some(nil)` for the default, nil for text that is refused.
    private func taken(_ text: String) -> String?? {
        text.trimmingCharacters(in: .whitespaces).isEmpty ? .some(nil) : custom.parse(text).flatMap { takes($0) ? $0 : nil }.map(Optional.some)
    }

    private func show() {
        text = value.map(custom.text) ?? ""
    }
}

private struct FolderRow: View {
    let title: String
    let help: String
    @Binding var value: String?

    var body: some View {
        OptionLabeled(title: title, help: help) {
            HStack {
                Spacer(minLength: 0)
                Text(value.map { URL(filePath: $0).lastPathComponent } ?? "Default")
                    .foregroundStyle(.secondary)
                    .truncationMode(.middle)
                    .layoutPriority(1)
                    .help(value ?? "")
                if value != nil {
                    Button { value = nil } label: { Text("Use Default").optionField() }.buttonStyle(.hoverFlush)
                }
                Button {
                    let panel = NSOpenPanel()
                    panel.canChooseDirectories = true
                    panel.canChooseFiles = false
                    panel.canCreateDirectories = true
                    if panel.runModal() == .OK, let url = panel.url { value = url.path }
                } label: {
                    Text("Choose…").optionField()
                }
                .buttonStyle(.hoverFlush)
            }
        }
    }
}

private struct CustomValueSheet: View {
    @Environment(\.dismiss) private var dismiss
    let title: String
    let custom: LaunchOption.Value
    let message: String
    let takes: (String) -> Bool
    let initial: String
    let set: (String) -> Void
    @State private var text = ""
    @FocusState private var focused: Bool

    var body: some View {
        Form {
            Section {
                TextField(title, text: $text, prompt: Text(custom.prompt))
                    .labelsHidden()
                    .focused($focused)
                    .onSubmit(done)
            } header: {
                Text(title).font(.headline)
            } footer: {
                Text(message)
            }
        }
        .formStyle(.grouped)
        .frame(width: 400)
        .onAppear {
            text = initial
            focused = true
        }
        .toolbar {
            ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
            ToolbarItem(placement: .confirmationAction) {
                Button("Set", action: done).disabled(value == nil)
            }
        }
    }

    private var value: String? {
        custom.parse(text).flatMap { takes($0) ? $0 : nil }
    }

    private func done() {
        guard let value else { return }
        set(value)
        dismiss()
    }
}

extension View {
    func optionField(focused: Bool = false, invalid: Bool = false) -> some View {
        padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(.quaternary.opacity(0.6), in: .rect(cornerRadius: 7))
            .overlay {
                RoundedRectangle(cornerRadius: 7)
                    .strokeBorder(invalid ? AnyShapeStyle(.red.opacity(0.8)) : AnyShapeStyle(.tint.opacity(focused ? 0.8 : 0)), lineWidth: 1.5)
            }
            .animation(Motion.quick, value: focused)
            .animation(Motion.quick, value: invalid)
    }
}
