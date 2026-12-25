import SwiftUI

/// The main window: the Chat or the Server.
struct MainView: View {
    @Environment(AppState.self) private var state
    @Environment(Updates.self) private var updates

    var body: some View {
        // The window takes its least size from the frame alone, without laying the screens out.
        Offered {
            WithDrawer {
                content.animation(Motion.settle, value: state.server.stage)
            }
        }
            .frame(minWidth: 800, minHeight: 560)
            .navigationTitle("Splash")
            .toolbar(removing: .title)
            // The window would draw a band over the sidebar too once a transcript scrolls under the toolbar.
            .toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
            .toolbar {
                if state.available {
                    ToolbarItem(placement: .navigation) { SidebarButton() }
                        .sharedBackgroundVisibility(.hidden)
                    ToolbarItem(placement: .navigation) { SectionSwitch() }
                        .sharedBackgroundVisibility(.hidden)
                }
                ToolbarSpacer(.flexible)
                if state.available {
                    ToolbarItem {
                        Button { state.toggleDrawer() } label: {
                            Label("Terminal and Logs", systemImage: "terminal")
                        }
                        .help(state.showsDrawer ? "Hide Terminal and Logs (⌘J)" : "Show Terminal and Logs (⌘J)")
                    }
                    ToolbarItem { ServerButton() }
                        .sharedBackgroundVisibility(.hidden)
                    // The check the Splash menu's Check for Updates… runs, from the toolbar too.
                    ToolbarItem {
                        Button { updates.check() } label: {
                            Text("Check for Updates")
                        }
                        .help("Check for Updates")
                        .disabled(!updates.canCheck)
                    }
                }
            }
            .onChange(of: state.announcement) { _, announcement in
                AccessibilityNotification.Announcement(announcement).post()
            }
            .onAppear {
                state.transcript.page.load()
                state.windowShows = true
            }
            .onDisappear { state.windowShows = false }
    }

    @ViewBuilder private var content: some View {
        if let blocker = state.blocker {
            ContentUnavailableView(blocker.title, systemImage: blocker.symbol, description: Text(blocker.message))
        } else if !state.launched {
            VStack(spacing: 10) {
                ProgressView().controlSize(.small)
                if let wait = state.launchWait {
                    Text(wait).font(.callout).foregroundStyle(.secondary)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else {
            switch state.section {
            case .server: ServerView()
            case .chat: ChatScreen()
            }
        }
    }
}

extension View {
    /// The line under the toolbar, over the top of a page that ends there.
    func toolbarLine() -> some View {
        overlay(alignment: .top) { ToolbarLine() }
    }
}

private struct ToolbarLine: View {
    @Environment(\.displayScale) private var displayScale

    var body: some View {
        Rectangle().fill(.separator).frame(height: 1 / displayScale)
    }
}

/// Takes the space it's offered without asking its content.
struct Offered: Layout {
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        proposal.replacingUnspecifiedDimensions()
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        for subview in subviews {
            subview.place(at: bounds.origin, proposal: ProposedViewSize(bounds.size))
        }
    }

    // None of its own, or they would be looked for in its content.
    func explicitAlignment(of guide: HorizontalAlignment, in bounds: CGRect, proposal: ProposedViewSize,
                           subviews: Subviews, cache: inout ()) -> CGFloat? { nil }

    func explicitAlignment(of guide: VerticalAlignment, in bounds: CGRect, proposal: ProposedViewSize,
                           subviews: Subviews, cache: inout ()) -> CGFloat? { nil }
}

struct SectionSwitch: View {
    @Environment(AppState.self) private var state

    var body: some View {
        Segments(selected: state.section, height: 28, pick: { state.section = $0 }, segments: [
            .init(title: "Chat", value: .chat, help: "Chat with the model that runs (⌘2)"),
        ])
    }
}

/// Segments in a well, the picked one on a sliding pill; none is picked while `selected` is none of theirs.
struct Segments<Value: Hashable>: View {
    struct Segment {
        let title: String
        let value: Value
        var help = ""
    }

    let selected: Value
    var height: CGFloat = 24
    let pick: (Value) -> Void
    let segments: [Segment]
    @Environment(\.colorScheme) private var colorScheme
    @Namespace private var pill

    var body: some View {
        HStack(spacing: 2) {
            ForEach(segments, id: \.value) { segment in
                let picked = segment.value == selected
                Button { pick(segment.value) } label: {
                    Text(segment.title)
                        .font(height < 28 ? .subheadline.weight(.medium) : .callout.weight(.medium))
                        .foregroundStyle(picked ? .primary : .secondary)
                        .padding(.horizontal, height < 28 ? 11 : 14)
                        .frame(height: height)
                        .background {
                            if picked {
                                Capsule.pill(colorScheme)
                                    .matchedGeometryEffect(id: "pill", in: pill)
                            }
                        }
                        .contentShape(.capsule)
                }
                .buttonStyle(HoverStyle(padding: EdgeInsets(), shape: AnyShape(.capsule)))
                .help(segment.help)
                .accessibilityAddTraits(picked ? .isSelected : [])
            }
        }
        .padding(2)
        .background(Capsule.track(colorScheme))
        .animation(Motion.settle, value: selected)
    }
}

/// Without the divider's point.
let sidebarWidth: CGFloat = 280

/// The Chat's sidebar beside its content; hidden, it keeps its state at no width.
struct WithSidebar<Side: View, Content: View>: View {
    @Environment(AppState.self) private var state
    @ViewBuilder let side: Side
    @ViewBuilder let content: Content

    var body: some View {
        let shown = state.showsSidebar
        HStack(spacing: 0) {
            HStack(spacing: 0) {
                side.frame(width: sidebarWidth).modifier(GivesKeyboardBack(shown: shown))
                Divider().ignoresSafeArea(edges: .top)
            }
            .frame(width: shown ? nil : 0, alignment: .trailing)
            .clipped()
            .allowsHitTesting(shown)
            .accessibilityHidden(!shown)
            content
        }
    }
}

extension NSView {
    /// Once the window has given the keyboard to its content, as it does on opening.
    func takeKeyboard() {
        DispatchQueue.main.async { self.window?.makeFirstResponder(self) }
    }
}

/// As the view hides, the keyboard goes from it, or from nowhere, to the Chat's composer; what has it elsewhere keeps it.
struct GivesKeyboardBack: ViewModifier {
    @Environment(AppState.self) private var state
    let shown: Bool
    @State private var anchor = Anchor()

    func body(content: Content) -> some View {
        content
            .background(ViewAnchor { anchor.view = $0 })
            .onChange(of: shown) {
                guard !shown, let view = anchor.view, let window = view.window else { return }
                // Told by its place, to within a point, as the anchor lies behind the view, not around it.
                if let holder = window.firstResponder as? NSView,
                   !view.bounds.insetBy(dx: -1, dy: -1).contains(view.convert(holder.visibleRect, from: holder)) { return }
                window.makeFirstResponder(nil)
                if state.section == .chat { state.draft.focus() }
            }
    }
}

extension AppState {
    func newTerminal() {
        drawer.add(TerminalSession(shell: drawer.shell(), environment: runtime.userEnvironment))
    }

    /// Opened on the terminals, the drawer starts one where there is none.
    func toggleDrawer() {
        showsDrawer.toggle()
        if showsDrawer && drawer.part == .terminal && drawer.terminals.isEmpty { newTerminal() }
    }

    func hideDrawer() {
        showsDrawer = false
    }

    func showDrawer(_ part: Drawer.Part) {
        drawer.part = part
        if part == .terminal && drawer.terminals.isEmpty { newTerminal() }
        showsDrawer = true
    }

    func showLog(_ log: LogSource) {
        drawer.log = log
        showDrawer(.logs)
    }

    func toggleSidebar() {
        withAnimation(Motion.settle) { showsSidebar.toggle() }
    }

    var terminalShows: Bool { showsDrawer && drawer.part == .terminal }
}

struct SidebarButton: View {
    @Environment(AppState.self) private var state

    var body: some View {
        Button { state.toggleSidebar() } label: {
            Image(systemName: "sidebar.left")
                .font(.system(size: 15))
                .foregroundStyle(.secondary)
                .frame(width: 32, height: 32)
                .contentShape(.circle)
        }
        .buttonStyle(HoverStyle(padding: EdgeInsets(), shape: AnyShape(.circle)))
        .accessibilityLabel(state.showsSidebar ? "Hide Sidebar" : "Show Sidebar")
        .help(state.showsSidebar ? "Hide Sidebar (⌘B)" : "Show Sidebar (⌘B)")
        .disabled(state.section == .server)
    }
}

extension AppState {
    /// Holds no figure that changes while it shows: the toolbar lays out again at each change of width.
    var serverTitle: String {
        if installer.running {
            return switch installer.work {
            case .removal: "Deleting…"
            case .check where installer.progress == nil: "Checking…"
            default: "Downloading…"
            }
        }
        guard let name = server.model.map(catalog.name(of:)) else { return "Server" }
        switch server.phase {
        case .starting, .ready, .stopping: return name
        case .stopped, .failed: return "Server"
        }
    }
}

struct ServerButton: View {
    @Environment(AppState.self) private var state
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        let selected = state.section == .server
        Button { state.section = .server } label: {
            HStack(spacing: 7) {
                indicator
                    .frame(width: 12, height: 12)
                // Cut at its end: a middle cut takes the model's name away.
                Text(state.serverTitle)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .frame(maxWidth: 220)
            }
            .font(.callout.weight(.medium))
            .foregroundStyle(selected ? .primary : .secondary)
            .padding(.horizontal, 12)
            .frame(height: 28)
            .background {
                if selected { Capsule.pill(colorScheme) }
            }
            .padding(2)
            .background(Capsule.track(colorScheme))
            .contentShape(.capsule)
        }
        .buttonStyle(HoverStyle(padding: EdgeInsets(), shape: AnyShape(.capsule)))
        .animation(Motion.settle, value: selected)
        .help("\(state.downloadStatus ?? state.status) (⌘1)")
        .accessibilityLabel("Server")
        .accessibilityValue(state.downloadStatus ?? state.status)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }

    @ViewBuilder private var indicator: some View {
        if state.installer.running {
            if let progress = state.installer.progress, progress.total > 0 {
                Ring(fraction: progress.fraction, tint: Color.splash, size: 11)
            } else {
                ProgressView().controlSize(.mini)
            }
        } else {
            switch state.serverStatus.look {
            case .loading: ProgressView().controlSize(.mini)
            case .on: Light()
            case .asleep: Light(color: .splash.opacity(0.4))
            case .failed: Light(color: .red)
            case .off: Light(color: .secondary.opacity(0.5))
            }
        }
    }
}

extension Capsule {
    static func track(_ scheme: ColorScheme) -> some View {
        Capsule().fill(.primary.opacity(scheme == .dark ? 0.08 : 0.06))
    }

    static func pill(_ scheme: ColorScheme) -> some View {
        Capsule()
            .fill(scheme == .dark ? AnyShapeStyle(.white.opacity(0.16)) : AnyShapeStyle(.white))
            .shadow(color: .black.opacity(0.12), radius: 1.5, y: 0.5)
    }
}

struct Light: View {
    var color = Color.splash

    var body: some View {
        Circle().fill(color).frame(width: 6, height: 6)
    }
}

/// A figure of the engine's, its unit beside it and its caption under it; a dash before there is one.
struct Figure: View {
    let value: String?
    var unit: String?
    let caption: String
    var compact = false
    var help = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(alignment: .firstTextBaseline, spacing: 3) {
                Text(value ?? "–")
                    .font(.system(size: compact ? 15 : 22, weight: .medium))
                    .foregroundStyle(value == nil ? .tertiary : .primary)
                    .monospacedDigit()
                    // A rolling or fading figure is redrawn on the CPU in every frame of its animation.
                    .contentTransition(.identity)
                if let unit, value != nil {
                    Text(unit).font(compact ? .subheadline : .callout).foregroundStyle(.secondary)
                }
            }
            Text(caption).font(.subheadline).foregroundStyle(.secondary)
        }
        .lineLimit(1)
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
        .help(help)
    }
}

enum Format {
    /// Decimal units, as Finder counts: 120 MB, 6.7 GB, 21 GB.
    static func size(_ bytes: Int64) -> String {
        let gigabytes = Double(bytes) / 1e9
        guard gigabytes >= 1 else { return bytes.formatted(.byteCount(style: .file)) }
        return "\(gigabytes.formatted(.number.precision(.fractionLength(gigabytes < 10 ? 1 : 0)))) GB"
    }

    static func gigabytes(_ count: Int) -> Int64 { Int64(count) * 1_000_000_000 }

    /// Binary units, as Apple sells a Mac's memory: 512 MB, 16 GB for 16 GiB.
    static func memory(_ bytes: Int64) -> String {
        let gigabytes = Double(bytes) / Double(1 << 30)
        guard gigabytes >= 1 else { return bytes.formatted(.byteCount(style: .memory)) }
        return "\(gigabytes.formatted(.number.precision(.fractionLength(0...1)))) GB"
    }

    static func count(_ value: Int) -> String {
        value.formatted(.number.notation(.compactName))
    }

    static func whole(_ value: Double) -> String {
        value.formatted(.number.precision(.fractionLength(0)))
    }

    /// A time to first token, and its unit: 136 ms, or 1.4 s.
    static func latency(_ duration: Duration) -> (String, String) {
        // Rounded first, so that 999.7 ms reads 1.0 s.
        let milliseconds = (Double(duration.components.seconds) * 1000 + Double(duration.components.attoseconds) / 1e15).rounded()
        return milliseconds < 1000 ? (whole(milliseconds), "ms")
            : ((milliseconds / 1000).formatted(.number.precision(.fractionLength(1))), "s")
    }

    /// Splits what `size` and `memory` say: 4.3 and GB.
    static func parts(_ text: String) -> (String, String?) {
        guard let space = text.lastIndex(of: " ") else { return (text, nil) }
        return (String(text[..<space]), String(text[text.index(after: space)...]))
    }

    /// 9.8s, 24s, 1m 24s.
    static func seconds(_ seconds: Double) -> String {
        // Rounded first, so that 9.96 s reads 10s.
        let tenths = (seconds * 10).rounded() / 10
        if tenths < 10 { return "\(tenths.formatted(.number.precision(.fractionLength(1))))s" }
        let whole = Int(seconds.rounded())
        return whole < 60 ? "\(whole)s" : "\(whole / 60)m \(whole % 60)s"
    }
}
