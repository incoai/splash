import SwiftUI

/// Keep the common launch settings visible. Advanced opens a short list of groups.
/// The selection of open groups belongs to this screen, independent of the model's settings.
struct LaunchOptions: View {
    @Environment(AppState.self) private var state
    @State var advanced = false
    @State var expanded: Set<LaunchOption.Section> = []
    @State var more = false
    /// One unfolding at a time, including the groups and More sampling options.
    @State var row = ScrollTarget()

    var body: some View {
        let family = state.family(of: state.selection)
        let groups = Self.groups(for: family, settings: state.options)
        GroupedSection {
            ForEach(Self.options(.main, for: family)) { OptionRow(option: $0, family: family) }
            // What the model running pays in context for answering more requests at once than four.
            if state.server.phase == .ready, let cost = state.server.lanesCost {
                LanesCostNote(cost: cost)
            }
            // How many requests the model running's memory runs at once, where fewer than its limit.
            if state.server.phase == .ready, let concurrency = state.server.concurrency {
                ConcurrencyNote(concurrency: concurrency)
            }
            DisclosureRow(title: L("Advanced"), open: row.disclosure($advanced) { row.view },
                          count: groups.reduce(0) { $0 + $1.count })
                .background(ViewAnchor { row.view = $0 })
            if advanced {
                ForEach(groups) { group in
                    let section = group.id
                    let open = Binding(get: { expanded.contains(section) }, set: { show in
                        if show { expanded.insert(section) } else { expanded.remove(section) }
                    })
                    OptionDisclosure(title: L(section.rawValue), open: open, hint: group.preview.map { L($0) }, count: group.count, scroll: row)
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
                    // A disabled disk cache matters even with its controls collapsed.
                    if section == .cache, state.server.phase == .ready, let off = state.server.cacheOff {
                        CacheOffNote(reason: off).padding(.leading, 42)
                    }
                }
            }
        } header: {
            HStack(alignment: .firstTextBaseline) {
                SectionTitle(text: L(LaunchOption.Section.main.rawValue))
                Spacer()
                // For the options the card shows. Laid out while hidden, so that the header keeps
                // its height: the button is taller than the title, and as it came and went the card
                // under it moved. It shows within `settle` and goes at once.
                let defaults = state.options.defaults(for: family)
                let changed = state.options != defaults
                Button(L("Restore Defaults")) { state.options = defaults }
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
        // Two points SwiftUI moves frame by frame, at the card's top and its foot, which the options
        // Advanced opens push down, and the card's height as laid out: the scroll to the options
        // goes as far as the foot has gone toward where the layout puts it.
        .background(alignment: .top) { ViewAnchor { row.top = $0 }.frame(width: 1, height: 1) }
        .background(alignment: .bottom) { ViewAnchor { row.pushed = $0 }.frame(width: 1, height: 1) }
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { row.height = $0 }
    }

    /// The options of `section` the models of `family` can use.
    nonisolated static func options(_ section: LaunchOption.Section, for family: ModelFamily) -> [LaunchOption] {
        LaunchOption.all.filter { $0.section == section && family.uses($0.flag) }
    }

    struct OptionGroup: Identifiable {
        let id: LaunchOption.Section
        let options: [LaunchOption]
        let count: Int

        // A file cache shares its source's row but keeps its own saved value and badge count.
        private static let fileCaches = ["--expert-memory": "--expert-file-cache", "--ple-memory": "--ple-file-cache"]

        var rows: [LaunchOption] {
            options.filter { !Self.fileCaches.values.contains($0.flag) }
        }

        func fileCache(for option: LaunchOption) -> LaunchOption? {
            guard let flag = Self.fileCaches[option.flag] else { return nil }
            return options.first { $0.flag == flag }
        }

        // Use terms that help locate a control without repeating the full row labels.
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

    /// Count saved fields that Restore Defaults clears for this family. Sampling stores
    /// several fields together. The API key lives separately and is never reset here.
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

/// Share one scroll animation across disclosures. A new click takes over immediately.
private struct OptionDisclosure: View {
    let title: String
    @Binding var open: Bool
    var hint: String?
    let count: Int
    let scroll: ScrollTarget
    private final class Anchor { weak var view: NSView? }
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
    /// An indented control can omit the parent name visually. VoiceOver keeps the full title.
    @Entry var optionRowShortTitle: String?
    /// Whether the pointer is over the launch option's row the view is in (OptionRow).
    @Entry var optionRowHovered = false
    /// Matches the group's count, including saved fields that are temporarily disabled.
    @Entry var optionRowModified = false
    /// What the launch option of the row the view is in lacks to apply, while it doesn't
    /// (`LaunchOption.lacks`).
    @Entry var optionRowNeeds: String?
}


/// What the server running pays in context for a concurrency limit past four.
private struct LanesCostNote: View {
    let cost: Server.LanesCost

    var body: some View {
        Label(L("The model running answers %d requests at once, which leaves %@ of context; 4 would leave %@.",
                cost.lanes, ContextLength.title(cost.context), ContextLength.title(cost.defaultContext)),
              systemImage: "info.circle")
            .font(.callout)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// How many requests the server running's memory runs at once at typical contexts, where that is
/// fewer than its concurrency limit: the most to set for the model on this Mac.
private struct ConcurrencyNote: View {
    let concurrency: Server.Concurrency

    var body: some View {
        // A report names a context wherever it names any (`Server.report`); one that names none has
        // nothing to say.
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

/// Why the server running has the SSD cache off though its options asked for one, in the
/// engine's words, as on a disk with too little room beyond the space it keeps free.
private struct CacheOffNote: View {
    let reason: String

    var body: some View {
        Label(L("The model running has the SSD cache off: %@.", reason), systemImage: "exclamationmark.triangle.fill")
            .font(.callout)
            .foregroundStyle(.secondary)
            .symbolRenderingMode(.multicolor)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// An option's name, with an info button that shows what it does, and what it needs while it is
/// dimmed: the one place its explanation shows. The button appears while the pointer is over the
/// option's row, its explanation is open or it has the keyboard's focus, so the card stays as plain
/// as a list of names; VoiceOver and the keyboard reach it always.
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
            .accessibilityLabel(modified ? L("%@, modified", title) : title)
            if modified {
                Circle()
                    .fill(.tint)
                    .frame(width: 6, height: 6)
                    .help(L("Restore Defaults clears this saved setting."))
                    .accessibilityHidden(true)
            }
            Button { shown.toggle() } label: {
                Image(systemName: "info.circle").foregroundStyle(.secondary)
            }
            .buttonStyle(.borderless)
            .focused($focused)
            .opacity(visible ? 1 : 0)
            .animation(Motion.quick, value: visible)
            // A dimmed option still says what it does, and what it needs to apply.
            .environment(\.isEnabled, true)
            .accessibilityLabel(L("About %@", title))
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

/// A row of a value control labeled with its option's name and info button (OptionLabel).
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

/// The sampling settings, a field each for what requests that set none get: temperature, top P and
/// top K, whose empty fields show what the model picked uses, and the others under More sampling options.
private struct SamplingRows: View {
    let family: ModelFamily
    @Binding var more: Bool
    let scroll: ScrollTarget
    @Environment(AppState.self) private var state

    var body: some View {
        let values = Sampling.values(state.options["--sampling-default"])
        ForEach(Sampling.main) { row($0).padding(.leading, 42) }
        OptionDisclosure(title: L("More sampling options"), open: $more,
                         count: Sampling.more.count { values[$0.name] != nil }, scroll: scroll)
            .padding(.leading, 42)
        if more {
            ForEach(Sampling.more) { row($0).padding(.leading, 56) }
        }
    }

    private func row(_ setting: Sampling.Setting) -> some View {
        let field = LaunchOption.Value(prompt: Sampling.placeholder(setting, family), message: setting.message,
                                       parse: { Sampling.parse(setting, $0) })
        return OptionRow(option: LaunchOption(flag: "--sampling-default", title: setting.title, help: setting.help, section: .api,
                                              kind: .text(field, list: false)),
                         family: family, part: setting)
    }
}

/// One launch option, with the control its kind takes; dimmed where the others leave it no effect,
/// a switch then off, and with what to beware of under it: why the model picked doesn't take the
/// value kept, too, or that YaRN stretches its window to the value.
private struct OptionRow: View {
    @Environment(AppState.self) private var state
    let option: LaunchOption
    /// The family of the model the options are for.
    let family: ModelFamily
    /// The part of the option's value the row sets, where it sets a part (a sampling setting);
    /// nil for the whole value.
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
                        OptionLabel(title: L(option.title), help: L(option.help))
                    }
                case .choice(_, _, let custom):
                    // A value kept that is the family's default is the menu's default item.
                    let chosen = Binding(get: { value.wrappedValue == family.standard(option.flag) ? nil : value.wrappedValue },
                                         set: { value.wrappedValue = $0 })
                    ChoicePicker(title: L(option.title), help: L(option.help), standard: L(option.standard(for: family)),
                                 standardAt: family.standardIndex(option.flag), choices: option.choices(for: family), custom: custom,
                                 family: family, takes: takes, value: chosen)
                case .text(let custom, _):
                    TextRow(title: L(option.title), help: L(option.help), custom: custom, takes: takes, value: value)
                case .folder:
                    FolderRow(title: L(option.title), help: L(option.help), value: value)
                case .secret:
                    TextRow(title: L(option.title), help: L(option.help), custom: LaunchOption.Value(prompt: "None", message: "", parse: { $0.isEmpty ? nil : $0 }),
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
            // Its value changes at once, as a control's does: animated with the page, the value
            // before and the value chosen cross-faded in the field, one over the other. The control
            // moves with the page as one (`geometryGroup`), laid out in it at once.
            .transaction { $0.animation = nil }
            .geometryGroup()
            if let warning = option.warning(state.options)
                ?? value.wrappedValue.flatMap({ family.refusal(option.flag, $0) ?? family.caution(option.flag, $0) }) {
                // As a row of the page comes and goes, a warning in place of another too: it faded
                // in over the rows moving down to make room for it, and out under those moving up
                // into its place.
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

/// A menu of the server's default, the choices, the value set, dimmed where the model picked doesn't
/// take it, and Custom… to type another, which asks for it in the words for a model of `family`
/// and takes only one it `takes`.
private struct ChoicePicker: View {
    @Environment(\.optionRowShortTitle) private var shortTitle
    let title: String
    let help: String
    let standard: String
    /// Where the default stands among the choices: first, unless the choices have an order of
    /// their own that it belongs in.
    var standardAt = 0
    let choices: [(value: String, title: String)]
    let custom: LaunchOption.Value?
    let family: ModelFamily
    let takes: (String) -> Bool
    @Binding var value: String?
    @State private var typing = false

    /// The items' IDs of the default and of Custom…, which are no values.
    private static let none = "\u{0}default", other = "\u{0}custom"

    var body: some View {
        // A value typed in before, which the choices don't hold.
        let typed = value.flatMap { value in
            choices.contains { $0.value == value } ? nil : custom.map { PopupItem(id: value, title: L($0.title(value))) }
        }
        let offered = choices.map { PopupItem(id: $0.value, title: L($0.title)) }
        let at = min(standardAt, offered.count)
        let items = Array(offered[..<at]) + [PopupItem(id: Self.none, title: standard, badge: L("Default"))] + Array(offered[at...])
            + [typed].compactMap { $0 }
            + (custom == nil ? [] : [PopupItem(id: Self.other, title: L("Custom…"), separated: true)])
        OptionLabeled(title: title, help: help) {
            // Its row names it.
            let menu = PopupMenu(items: items, chosen: value ?? Self.none) { choice in
                if choice == Self.other { typing = true } else { value = choice == Self.none ? nil : choice }
            } label: {
                HStack(spacing: 5) {
                    Text(items.first { $0.id == (value ?? Self.none) }?.title ?? standard)
                        .foregroundStyle(value.map(takes) == false ? .tertiary : .primary)
                    MenuChevron()
                }
                .optionField()
            }
            .accessibilityLabel(title)
            .accessibilityValue(items.first { $0.id == (value ?? Self.none) }?.title ?? standard)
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

/// A value typed in a field, hidden for a secret, taken as it is typed once it is one the option
/// and the model picked take, so that Start uses it at once; empty for the default. Text they don't
/// take is ringed, and gives way to the value taken when the field is left.
private struct TextRow: View {
    let title: String
    let help: String
    let custom: LaunchOption.Value
    let takes: (String) -> Bool
    var secure = false
    @Binding var value: String?
    /// What the field's leaving does besides, as an API key's reaching the Keychain.
    var left: () -> Void = {}
    @State private var text = ""
    @FocusState private var focused: Bool

    var body: some View {
        OptionLabeled(title: title, help: help) {
            Group {
                if secure {
                    SecureField(title, text: $text, prompt: Text(L(custom.prompt)))
                } else {
                    TextField(title, text: $text, prompt: Text(L(custom.prompt)))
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
        // Changed elsewhere, as by Restore Defaults.
        .onChange(of: value) { if taken(text) != .some(value) { show() } }
        .onChange(of: focused) {
            if !focused {
                show()
                left()
            }
        }
    }

    /// The value `text` sets: none for empty text, the value parsed, or nil for text the option or
    /// the model picked doesn't take, which sets nothing.
    private func taken(_ text: String) -> String?? {
        text.trimmingCharacters(in: .whitespaces).isEmpty ? .some(nil) : custom.parse(text).flatMap { takes($0) ? $0 : nil }.map(Optional.some)
    }

    /// Shows the value taken.
    private func show() {
        text = value.map(custom.text) ?? ""
    }
}

/// A folder picked, or the server's default.
private struct FolderRow: View {
    let title: String
    let help: String
    @Binding var value: String?

    var body: some View {
        OptionLabeled(title: title, help: help) {
            HStack {
                Spacer(minLength: 0)
                Text(value.map { URL(filePath: $0).lastPathComponent } ?? L("Default"))
                    .foregroundStyle(.secondary)
                    .truncationMode(.middle)
                    .layoutPriority(1)
                    .help(value ?? "")
                if value != nil {
                    Button { value = nil } label: { Text(L("Use Default")).optionField() }.buttonStyle(.hoverFlush)
                }
                Button {
                    let panel = NSOpenPanel()
                    panel.canChooseDirectories = true
                    panel.canChooseFiles = false
                    panel.canCreateDirectories = true
                    if panel.runModal() == .OK, let url = panel.url { value = url.path }
                } label: {
                    Text(L("Choose…")).optionField()
                }
                .buttonStyle(.hoverFlush)
            }
        }
    }
}

/// Asks for a value the menu doesn't offer, one the model picked `takes`.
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
                TextField(title, text: $text, prompt: Text(L(custom.prompt)))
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
            ToolbarItem(placement: .cancellationAction) { Button(L("Cancel")) { dismiss() } }
            ToolbarItem(placement: .confirmationAction) {
                Button(L("Set"), action: done).disabled(value == nil)
            }
        }
    }

    /// The value the text typed sets.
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
    /// The look the launch options' fields and menus share: a light rounded fill, deeper under the
    /// pointer as `HoverStyle` adds its highlight, and a ring in the accent color while a field is
    /// typed in, in red while it holds what the option doesn't take.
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
