import SwiftUI

/// The composer's width: `main`'s max-width in page.css.
private let column: CGFloat = 680

/// The open conversation, the list of the others in a sidebar, and its title in the toolbar.
struct ChatScreen: View {
    @Environment(AppState.self) private var state
    @State private var renaming: Conversation?
    @State private var name = ""
    @State private var deletion: ChatDeletion?
    /// The chats picked to delete; nil while the list doesn't pick.
    @State private var picked: Set<UUID>?
    /// Kept while a new chat has no title, so that the next title starts in its place.
    @State private var titlePlace: TitlePlace?

    var body: some View {
        WithSidebar {
            ChatList(picked: $picked, deletion: $deletion, actions: actions)
        } content: {
            ConversationView()
        }
        // A terminal that shows keeps the keyboard.
        .onAppear { if !state.terminalShows { state.draft.focus() } }
        .toolbar {
            if let open = state.chats.current, !open.messages.isEmpty {
                ToolbarItem(placement: .navigation) {
                    ChatTitle(conversation: open, place: $titlePlace) { actions(for: open) }
                }
                .sharedBackgroundVisibility(.hidden)
            }
        }
        .alert(L("Rename Chat"), isPresented: Binding(
            get: { renaming != nil }, set: { if !$0 { renaming = nil } }
        ), presenting: renaming) { conversation in
            TextField(L("Name"), text: $name)
            Button(L("Rename")) { state.chats.rename(conversation.id, to: name) }
                .disabled(name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            Button(L("Cancel"), role: .cancel) {}
        }
        .confirmationDialog(deletion?.title ?? "", isPresented: Binding(
            get: { deletion != nil }, set: { if !$0 { deletion = nil } }
        ), presenting: deletion) { deletion in
            Button(L("Delete"), role: .destructive) {
                state.delete(deletion.ids)
                if picked == deletion.ids { picked = nil } else { picked?.subtract(deletion.ids) }
            }
        } message: { deletion in
            Text(deletion.message)
        }
    }

    @ViewBuilder private func actions(for conversation: Conversation) -> some View {
        Button(L(conversation.pinned == nil ? "Pin" : "Unpin")) { state.chats.pin(conversation.id, conversation.pinned == nil) }
        Button(L("Rename…")) {
            name = conversation.title
            renaming = conversation
        }
        Button(L("Delete…"), role: .destructive) { deletion = ChatDeletion([conversation]) }
    }
}

/// The open chat's title, lined up with the sidebar's divider while the sidebar shows; it opens the chat's menu.
private struct ChatTitle<Actions: View>: View {
    @Environment(AppState.self) private var state
    let conversation: Conversation
    /// Until this is known, the title doesn't show.
    @Binding var place: TitlePlace?
    @ViewBuilder let actions: () -> Actions

    var body: some View {
        // The room goes before the separator or after the title, so that the item keeps its size as the sidebar slides.
        let room = max(0, sidebarWidth - (place?.x ?? sidebarWidth))
        let before = state.showsSidebar ? room : 0
        // The title truncates to what the window leaves before the toolbar's buttons at their widest.
        let window = place?.window ?? leastWindowWidth
        WholePoints {
            HStack(spacing: 8) {
                Divider().frame(height: 16).accessibilityHidden(true)
                menu.frame(maxWidth: min(360, window - sidebarWidth - 9 - toolbarEnd), alignment: .leading)
            }
            .padding(.leading, before)
            .padding(.trailing, room - before)
        }
        // The toolbar sizes the item to its content only at a fixed size.
        .fixedSize()
        // The title fades in only after the toolbar has sized the item.
        .animation(Motion.settle, value: place == nil)
        .animation(Motion.settle?.delay(Motion.settleSeconds)) { $0.opacity(place == nil ? 0 : 1) }
        .background(ToolbarProbe { place = $0 })
        .animation(Motion.settle, value: state.showsSidebar)
    }

    private var menu: some View {
        Menu(content: actions) {
            HStack(spacing: 5) {
                Text(conversation.title.isEmpty ? L("New Chat") : conversation.title)
                    .font(.body.weight(.medium))
                    .lineLimit(1)
                Image(systemName: "chevron.down")
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
        }
        .menuStyle(.button)
        .buttonStyle(HoverStyle(padding: EdgeInsets()))
        .menuIndicator(.hidden)
        .help(L("Pin, Rename or Delete This Chat"))
        .accessibilityLabel(conversation.title.isEmpty ? L("New Chat") : conversation.title)
        .accessibilityHint(L("Pins, renames or deletes this chat"))
    }
}

/// Where the toolbar puts the open chat's title in its window, and the window's width.
struct TitlePlace: Equatable {
    let x: CGFloat
    let window: CGFloat
}

/// The width of the toolbar's end: a flexible space, the Server's button (267) and the terminal's (36), with gaps of 8.
private let toolbarEnd: CGFloat = 8 + 267 + 8 + 36 + 8 + 8 + 8

/// The window's least width (`MainView`).
private let leastWindowWidth: CGFloat = 800

/// In whole points: the toolbar rounds an item's slot up and centers the item in it, so a fraction would move the title.
private struct WholePoints: Layout {
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let size = subviews.first?.sizeThatFits(proposal) ?? .zero
        return CGSize(width: size.width.rounded(.up), height: size.height.rounded(.up))
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        subviews.first?.place(at: bounds.origin, proposal: proposal)
    }
}

/// Reports where a toolbar item lies in its window, and lays the toolbar out again as the item's content changes size.
private struct ToolbarProbe: NSViewRepresentable {
    let report: @MainActor (TitlePlace) -> Void

    func makeNSView(context: Context) -> Probe { Probe(report: report) }

    func updateNSView(_ probe: Probe, context: Context) { probe.report = report }

    final class Probe: NSView {
        var report: @MainActor (TitlePlace) -> Void
        private var told: TitlePlace?

        init(report: @escaping @MainActor (TitlePlace) -> Void) {
            self.report = report
            super.init(frame: .zero)
            for name in [NSWindow.didEnterFullScreenNotification, NSWindow.didExitFullScreenNotification, NSWindow.didResizeNotification] {
                NotificationCenter.default.addObserver(self, selector: #selector(moved), name: name, object: nil)
            }
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) { nil }

        override func setFrameSize(_ size: NSSize) {
            let resized = size != frame.size
            super.setFrameSize(size)
            guard resized, window != nil else { return }
            var view = superview
            while let ancestor = view {
                ancestor.needsLayout = true
                view = ancestor.superview
            }
        }

        override func layout() {
            super.layout()
            if told == nil { tell() }
        }

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            told = nil
            needsLayout = true
        }

        @objc private func moved(_ notification: Notification) { tell() }

        private func tell() {
            guard let window else { return }
            let place = TitlePlace(x: convert(bounds, to: nil).minX, window: window.frame.width)
            guard place != told else { return }
            told = place
            Task { @MainActor [report] in report(place) }
        }
    }
}

struct ChatDeletion {
    let ids: Set<UUID>
    let title: String
    let message: String

    init(_ chats: [Conversation]) {
        ids = Set(chats.map(\.id))
        if chats.count == 1 {
            title = L("Delete this chat?")
            message = L("“%@” will be deleted from this Mac.", chats[0].title)
        } else {
            title = L("Delete %d chats?", chats.count)
            message = L("They will be deleted from this Mac.")
        }
    }
}

struct ChatSection: Identifiable {
    enum Group: CaseIterable {
        case pinned, today, yesterday, week, month, older

        var title: String {
            switch self {
            case .pinned: L("Pinned")
            case .today: L("Today")
            case .yesterday: L("Yesterday")
            case .week: L("Previous 7 Days")
            case .month: L("Previous 30 Days")
            case .older: L("Older")
            }
        }
    }

    let group: Group
    let chats: [Conversation]
    var id: Group { group }

    /// The groups of `conversations`, the last pinned first, then by the day each changed last.
    static func of(_ conversations: [Conversation], now: Date, calendar: Calendar = .current) -> [ChatSection] {
        let today = calendar.startOfDay(for: now)
        let grouped = Dictionary(grouping: conversations) { conversation -> Group in
            guard conversation.pinned == nil else { return .pinned }
            let days = calendar.dateComponents([.day], from: calendar.startOfDay(for: conversation.updated), to: today).day ?? 0
            return switch days {
            case ...0: .today
            case 1: .yesterday
            case 2...7: .week
            case 8...30: .month
            default: .older
            }
        }
        return Group.allCases.compactMap { group in
            grouped[group].map { chats in
                ChatSection(group: group, chats: group == .pinned ? chats.sorted { $0.pinned ?? .distantPast > $1.pinned ?? .distantPast } : chats)
            }
        }
    }
}

private struct ChatList<Actions: View>: View {
    @Environment(AppState.self) private var state
    @Binding var picked: Set<UUID>?
    @Binding var deletion: ChatDeletion?
    @ViewBuilder let actions: (Conversation) -> Actions
    @State private var query = ""
    /// When the day groups were made; a new day makes them again.
    @State private var today = Date.now

    var body: some View {
        let chats = state.chats
        let shown = chats.matching(query)
        VStack(spacing: 0) {
            Button {
                state.newChat()
                state.draft.focus()
            } label: {
                Label(L("New Chat"), systemImage: "plus")
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .contentShape(.rect)
            }
            .buttonStyle(HoverStyle(padding: EdgeInsets(top: 6, leading: 8, bottom: 6, trailing: 8)))
            .help(L("New Chat (⌘N)"))
            .padding(.horizontal, 10)
            .padding(.top, 10)
            .padding(.bottom, 4)
            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                TextField(L("Search"), text: $query, prompt: Text(L("Search")))
                    .textFieldStyle(.plain)
                    .onExitCommand { query = "" }
                if !query.isEmpty {
                    Button { query = "" } label: {
                        Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .help(L("Clear Search"))
                    .accessibilityLabel(L("Clear Search"))
                }
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .background(.quaternary.opacity(0.6), in: .rect(cornerRadius: 7))
            .padding(.horizontal, 10)
            .padding(.bottom, 4)
            if let picked {
                picking(picked, shown: shown)
            }
            if shown.isEmpty {
                empty
            } else {
                list(shown)
            }
        }
        .background(.background.secondary)
        .onReceive(NotificationCenter.default.publisher(for: .NSCalendarDayChanged)) { _ in today = .now }
    }

    private func picking(_ picked: Set<UUID>, shown: [Conversation]) -> some View {
        let all = !shown.isEmpty && shown.allSatisfy { picked.contains($0.id) }
        return HStack(spacing: 2) {
            Button(L(all ? "Deselect All" : "Select All")) { self.picked = all ? [] : Set(shown.map(\.id)) }
                .disabled(shown.isEmpty)
            Spacer()
            // The chats picked that the search shows.
            Button(L("Delete")) { deletion = ChatDeletion(shown.filter { picked.contains($0.id) }) }
                .disabled(!shown.contains { picked.contains($0.id) })
            Button(L("Done")) { self.picked = nil }
        }
        .buttonStyle(.hover)
        .padding(.horizontal, 12)
        .padding(.bottom, 4)
    }

    private var empty: some View {
        VStack(spacing: 4) {
            Text(query.isEmpty ? L("No Chats Yet") : L("No Results for “%@”", query))
                .font(.callout.weight(.medium))
            Text(query.isEmpty ? L("Chats show here once they have a message.") : L("Check the spelling or try a new search."))
                .font(.caption)
        }
        .foregroundStyle(.secondary)
        .multilineTextAlignment(.center)
        .padding(.horizontal, 20)
        .padding(.top, 28)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    }

    private func list(_ shown: [Conversation]) -> some View {
        let chats = state.chats
        let sections = ChatSection.of(shown, now: today)
        // A lazy stack: a sidebar list lays every row out, and its rows are inset further.
        return ScrollView {
            LazyVStack(alignment: .leading, spacing: 2) {
                ForEach(sections) { section in
                    Text(section.group.title)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 8)
                        .padding(.top, section.id == sections.first?.id ? 6 : 14)
                        .padding(.bottom, 2)
                        .accessibilityAddTraits(.isHeader)
                    ForEach(section.chats) { conversation in
                        let id = conversation.id
                        ChatRow(conversation: conversation, open: chats.selection == id, picked: picked.map { $0.contains(id) },
                                answering: chats.streaming == id) {
                            if picked == nil {
                                chats.selection = id
                                state.draft.focus()
                            } else {
                                picked?.formSymmetricDifference([id])
                            }
                        } actions: {
                            actions(conversation)
                            if picked == nil {
                                Divider()
                                Button(L("Select")) { picked = [id] }
                            }
                        }
                    }
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
        }
        .animation(nil, value: sections.map { $0.chats.map(\.id) })
    }
}

private struct ChatRow<Actions: View>: View {
    let conversation: Conversation
    let open: Bool
    /// Whether it is picked; nil while the list doesn't pick.
    let picked: Bool?
    let answering: Bool
    let choose: () -> Void
    @ViewBuilder let actions: () -> Actions
    @State private var hovering = false

    var body: some View {
        let more = picked == nil && hovering
        Button(action: choose) {
            HStack(spacing: 6) {
                if let picked {
                    Image(systemName: picked ? "checkmark.circle.fill" : "circle")
                        .foregroundStyle(picked ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
                }
                Text(conversation.title.isEmpty ? L("New Chat") : conversation.title)
                    .lineLimit(1)
                    .frame(maxWidth: .infinity, alignment: .leading)
                if answering && !more {
                    ProgressView().controlSize(.mini).accessibilityLabel(L("Answering"))
                }
            }
            .contentShape(.rect)
        }
        // The highlight stays while the pointer is on the menu's button.
        .buttonStyle(HoverStyle(padding: EdgeInsets(top: 6, leading: 8, bottom: 6, trailing: more ? 30 : 8), held: open && picked == nil,
                                hovered: hovering))
        .overlay(alignment: .trailing) {
            if more { RowMenuButton(trailing: 3, actions: actions) }
        }
        .onHover { hovering = $0 }
        .contextMenu(menuItems: actions)
        .accessibilityAddTraits(open || picked == true ? .isSelected : [])
    }
}

/// The open conversation, its transcript a web page (`Transcript`), over the composer.
private struct ConversationView: View {
    @Environment(AppState.self) private var state

    var body: some View {
        let shown = state.chats.current.flatMap { $0.messages.isEmpty ? nil : $0 }
        ChatColumn(newChat: shown == nil) {
            if let conversation = shown {
                LiveTranscript(page: page(conversation))
                    .toolbarLine()
                    .transition(Motion.comingAndGoing)
            } else {
                VStack(spacing: 0) {
                    StatusMark(look: state.serverStatus.look, since: state.server.since, size: 44)
                    Text(state.serverStatus.note ?? "")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .padding(.horizontal, 32)
                        .frame(height: 28)
                }
                .transition(Motion.comingAndGoing)
            }
            // One composer either way, so that its text view keeps what the input method composes.
            footer
        }
        .animation(Motion.settle, value: shown == nil)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(.background)
    }

    /// The composer, standing on its foot, which the column places.
    private var footer: some View {
        Composer(draft: state.draft)
            .frame(maxWidth: column)
            .padding(.horizontal, 32)
            .padding(.bottom, 24)
            .fixedSize(horizontal: false, vertical: true)
            // As wide as the column, so that its foot starts on a whole point in a column of an odd width.
            .frame(maxWidth: .infinity)
            .frame(height: 0, alignment: .bottom)
            // Its parts move with it as one.
            .geometryGroup()
    }

    private func page(_ conversation: Conversation) -> TranscriptPage {
        let server = state.server
        let askAgain = TranscriptPage.AskAgain(enabled: server.answers && state.chats.streaming == nil,
                                               help: server.model.map { L("Ask %@ Again", state.displayName(of: $0)) } ?? L("Ask Again"))
        return TranscriptPage(conversation, askAgain: askAgain, name: state.displayName(of:))
    }
}

/// The composer under the transcript, or in the middle under the mark, where what comes over its text doesn't move it.
private struct ChatColumn: Layout {
    let newChat: Bool

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        proposal.replacingUnspecifiedDimensions()
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        guard let composer = subviews.last else { return }
        let pages = subviews.dropLast()
        let width = ProposedViewSize(width: bounds.width, height: nil)
        let reach = composer.dimensions(in: width)
        let height = -reach[.composerTop], plain = -reach[.composerPlain]
        var foot = bounds.maxY
        if newChat {
            let mark = pages.map { $0.sizeThatFits(width).height }.max() ?? 0
            let room = max(0, bounds.height - mark - plain)
            foot = min(bounds.maxY, max(bounds.minY + mark + height, bounds.minY + room / 3 + mark + plain))
        }
        composer.place(at: CGPoint(x: bounds.midX, y: foot), anchor: .top, proposal: width)
        for page in pages {
            if newChat {
                page.place(at: CGPoint(x: bounds.midX, y: foot - height), anchor: .bottom, proposal: width)
            } else {
                let left = max(0, foot - height - bounds.minY)
                page.place(at: bounds.origin, proposal: ProposedViewSize(width: bounds.width, height: left))
            }
        }
    }

    // No guides of its own, which would otherwise be looked for in the transcript.
    func explicitAlignment(of guide: HorizontalAlignment, in bounds: CGRect, proposal: ProposedViewSize,
                           subviews: Subviews, cache: inout ()) -> CGFloat? { nil }

    func explicitAlignment(of guide: VerticalAlignment, in bounds: CGRect, proposal: ProposedViewSize,
                           subviews: Subviews, cache: inout ()) -> CGFloat? { nil }
}

extension VerticalAlignment {
    static let composerTop = VerticalAlignment(ComposerTop.self)
    /// Where the composer's top would be with nothing over its text.
    static let composerPlain = VerticalAlignment(ComposerPlain.self)

    private enum ComposerTop: AlignmentID {
        static func defaultValue(in context: ViewDimensions) -> CGFloat { context[.top] }
    }

    private enum ComposerPlain: AlignmentID {
        static func defaultValue(in context: ViewDimensions) -> CGFloat { context[.top] }
    }
}

/// The one view that reads the streaming reply, so that a flush of it draws the transcript alone.
private struct LiveTranscript: View {
    @Environment(AppState.self) private var state
    let page: TranscriptPage

    var body: some View {
        let reply = state.chats.reply.flatMap { $0.conversation == page.id ? $0 : nil }
        TranscriptView(transcript: state.transcript, page: page, reply: reply.map {
            TranscriptMessage($0.message, live: $0.live, asleep: state.server.asleep, name: state.displayName(of:))
        })
    }
}
