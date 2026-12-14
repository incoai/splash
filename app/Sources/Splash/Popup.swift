import AppKit
import SwiftUI

/// A choice of a `PopupMenu`.
struct PopupItem: Identifiable, Hashable {
    let id: String
    let title: String
    /// A word beside the title, such as Default.
    var badge: String?
    /// Set apart from the items before it by a line.
    var separated = false
    /// Shown faded, as a menu's item that can't be chosen now: the pointer and the arrow keys pass
    /// it by.
    var disabled = false
}

/// A menu in Splash's own style: a rounded panel under the control that opens it, or over it,
/// with any header and its items, each a title and any badge, the chosen one checked. It opens at
/// once, its control held while it is open. The arrow keys move through it, Return or Space picks;
/// a choice, a click or a scroll elsewhere, Escape or any other key, or its control going away
/// closes it, fading out, a choice still highlighted.
struct PopupMenu<Label: View>: View {
    var header: String?
    let items: [PopupItem]
    let chosen: String?
    var above = false
    let choose: (String) -> Void
    @ViewBuilder let label: () -> Label
    @State private var popup = Popup()

    var body: some View {
        Button {
            popup.toggle(header: header, items: items, chosen: chosen, above: above, choose: choose)
        } label: {
            label()
        }
        .buttonStyle(HoverStyle(padding: EdgeInsets(), held: popup.isOpen))
        .background(ViewAnchor { popup.anchor = $0 })
        .onDisappear { popup.close() }
    }
}

/// The panel of a `PopupMenu`, apart from the control, the item under the pointer or the arrow
/// keys highlighted.
struct PopupList: View {
    let header: String?
    let items: [PopupItem]
    let chosen: String?
    @Binding var highlighted: String?
    @FocusState private var focused: String?
    /// The height its items scroll in, where they take more room than the panel has; nil where they
    /// all show.
    var height: CGFloat?
    let choose: (String) -> Void

    var body: some View {
        Group {
            if let height {
                // The item the arrow keys reach scrolls into view.
                ScrollViewReader { proxy in
                    ScrollView { rows }
                        .frame(height: height)
                        .onChange(of: highlighted, initial: true) { _, item in if let item { proxy.scrollTo(item) } }
                }
            } else {
                rows
            }
        }
        .padding(5)
        .frame(minWidth: 200, alignment: .leading)
        .fixedSize()
        .background(Self.ground, in: .rect(cornerRadius: 12))
        .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(.separator) }
        .onChange(of: highlighted, initial: true) { _, id in focused = id }
        // Focus moved by anything else, VoiceOver's cursor for one, takes the highlight along, which
        // Return picks.
        .onChange(of: focused) { _, id in if let id { highlighted = id } }
    }

    private var rows: some View {
        VStack(alignment: .leading, spacing: 1) {
            if let header {
                Text(header)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 10)
                    .padding(.top, 4)
                    .padding(.bottom, 3)
            }
            ForEach(items) { item in
                if item.separated {
                    Divider().padding(.horizontal, 8).padding(.vertical, 4)
                }
                PopupRow(item: item, chosen: item.id == chosen, highlighted: $highlighted) { choose(item.id) }
                    .focusable(!item.disabled)
                    .focused($focused, equals: item.id)
                    .focusEffectDisabled()
                    .id(item.id)
            }
        }
    }

    /// What the panel stands on: white, or near black in dark mode, solid.
    private static let ground = Color(nsColor: NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua ? NSColor(white: 0.17, alpha: 1) : .white
    })
}

/// An item, highlighted as `HoverStyle` highlights, but one at a time, for the pointer and the
/// arrow keys alike.
private struct PopupRow: View {
    let item: PopupItem
    let chosen: Bool
    @Binding var highlighted: String?
    let choose: () -> Void

    var body: some View {
        Button(action: choose) {
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                HStack(spacing: 8) {
                    Text(item.title)
                    if let badge = item.badge {
                        Text(badge)
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 1)
                            .background(.quaternary, in: .rect(cornerRadius: 5))
                    }
                }
                Spacer(minLength: 16)
                Image(systemName: "checkmark")
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(.tint)
                    .opacity(chosen ? 1 : 0)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            // Concentric with the panel's corners.
            .background(.quaternary.opacity(highlighted == item.id ? 0.75 : 0), in: .rect(cornerRadius: 7))
            .contentShape(.rect(cornerRadius: 7))
        }
        .buttonStyle(.plain)
        .disabled(item.disabled)
        // As `HoverStyle` fades a button disabled.
        .opacity(item.disabled ? 0.4 : 1)
        .onHover { inside in
            if inside, !item.disabled { highlighted = item.id } else if highlighted == item.id { highlighted = nil }
        }
        .accessibilityAddTraits(chosen ? .isSelected : [])
    }
}

/// A borderless window must opt in to receiving keyboard focus. Without an initial first responder,
/// it gives the first row no focus as it shows: the highlight places the focus.
private final class PopupPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var initialFirstResponder: NSView? {
        get { nil }
        set {}
    }
}

/// The open panel of a `PopupMenu`: a borderless child window of the control's, at its trailing
/// edge, under it or over it as asked where the screen has room, else the other way. One is open at
/// a time.
@MainActor @Observable
final class Popup {
    @ObservationIgnored weak var anchor: NSView?
    /// The item the pointer, the arrow keys or the keyboard focus are on.
    var highlighted: String?
    private(set) var isOpen = false
    @ObservationIgnored private var panel: NSPanel?
    @ObservationIgnored private var items: [PopupItem] = []
    @ObservationIgnored private var chosen: String?
    @ObservationIgnored private var choose: (String) -> Void = { _ in }
    @ObservationIgnored private var monitors: [Any] = []
    @ObservationIgnored private var resigned: NSObjectProtocol?
    /// The popup open in the app.
    private static weak var open: Popup?

    func toggle(header: String?, items: [PopupItem], chosen: String?, above: Bool, choose: @escaping (String) -> Void) {
        if panel != nil { return close() }
        Self.open?.close()
        guard let anchor, let window = anchor.window else { return }
        (self.items, self.chosen, self.choose) = (items, chosen, choose)
        // Only a choice opens highlighted: with none, Return and Space close the menu, picking nothing.
        highlighted = items.first { !$0.disabled && $0.id == chosen }?.id
        var list = PopupList(header: header, items: items, chosen: chosen,
                             highlighted: Binding { self.highlighted } set: { self.highlighted = $0 }) { [weak self] in self?.pick($0) }
        var host = NSHostingView(rootView: list)
        var size = host.fittingSize
        let control = window.convertToScreen(anchor.convert(anchor.bounds, to: nil))
        let screen = window.screen?.visibleFrame ?? .infinite
        // Taller than the room on the control's roomier side, or than some twelve items, its items
        // scroll in that height, less the panel's padding.
        let room = min(max(control.minY - screen.minY, screen.maxY - control.maxY) - 14, 400)
        if size.height > room {
            list.height = room - 10
            host = NSHostingView(rootView: list)
            size = host.fittingSize
        }
        let under = control.minY - 6 - size.height, over = control.maxY + 6
        let roomUnder = under >= screen.minY + 8, roomOver = over + size.height <= screen.maxY - 8
        let y = above ? (roomOver || !roomUnder ? over : under) : (roomUnder || !roomOver ? under : over)
        // Toward the window's middle: from the control's leading edge in the window's left half,
        // from its trailing edge in its right half.
        let x = control.midX < window.frame.midX ? control.minX : control.maxX - size.width
        let origin = NSPoint(x: min(max(x, screen.minX + 8), screen.maxX - size.width - 8),
                             y: min(max(y, screen.minY + 8), screen.maxY - size.height - 8))
        let panel = PopupPanel(contentRect: NSRect(origin: origin, size: size), styleMask: .borderless,
                               backing: .buffered, defer: false)
        panel.isOpaque = false
        panel.backgroundColor = .clear
        // A hairline sets it off, no shadow.
        panel.hasShadow = false
        panel.contentView = host
        window.addChildWindow(panel, ordered: .above)
        if window.isKeyWindow { panel.makeKey() }
        self.panel = panel
        isOpen = true
        Self.open = self
        monitors = [
            NSEvent.addLocalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown, .otherMouseDown, .scrollWheel]) { [weak self] event in
                // A click on the control is its own: it closes the panel itself.
                if let self, event.window !== panel, event.type == .scrollWheel || !onAnchor(event) { close() }
                return event
            },
            NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
                guard let self else { return event }
                // A sheet or another window can take the keyboard without a click.
                // Arrow and keypad events can carry .function and .numericPad.
                guard event.window === panel,
                      event.modifierFlags.isDisjoint(with: [.command, .control, .option, .shift]) else {
                    close()
                    return event
                }
                switch event.keyCode {
                case 125: move(1)
                case 126: move(-1)
                case 36, 76, 49:  // Return, Enter, Space
                    if let highlighted { pick(highlighted) } else { close() }
                case 53: close()  // Escape
                default:
                    close()
                    return event
                }
                return nil
            },
        ].compactMap { $0 }
        resigned = NotificationCenter.default.addObserver(forName: NSApplication.didResignActiveNotification, object: nil,
                                                          queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.close() }
        }
    }

    /// Closes the panel, which fades out as a menu does, taking no more clicks meanwhile.
    func close() {
        monitors.forEach(NSEvent.removeMonitor)
        monitors = []
        resigned.map(NotificationCenter.default.removeObserver)
        resigned = nil
        if Self.open === self { Self.open = nil }
        guard let panel else { return }
        self.panel = nil
        isOpen = false
        panel.ignoresMouseEvents = true
        if panel.isKeyWindow { panel.parent?.makeKey() }
        Task {
            await NSAnimationContext.runAnimationGroup { context in
                context.duration = 0.12
                context.timingFunction = CAMediaTimingFunction(name: .easeIn)
                panel.animator().alphaValue = 0
            }
            panel.parent?.removeChildWindow(panel)
            panel.orderOut(nil)
        }
    }

    /// Takes the choice at once, under the panel fading out with it highlighted.
    private func pick(_ id: String) {
        guard panel != nil else { return } // Ignore a button action delivered during the fade.
        highlighted = id
        let choose = choose
        close()
        choose(id)
    }

    /// Moves the highlight `step` items on, of those that can be chosen, starting at the chosen item
    /// when none is highlighted.
    private func move(_ step: Int) {
        let items = self.items.filter { !$0.disabled }
        guard !items.isEmpty else { return }
        let index = if let current = items.firstIndex(where: { $0.id == highlighted }) {
            current + step
        } else {
            items.firstIndex { $0.id == chosen } ?? (step > 0 ? 0 : items.count - 1)
        }
        highlighted = items[min(max(index, 0), items.count - 1)].id
    }

    private func onAnchor(_ event: NSEvent) -> Bool {
        guard let anchor, event.window === anchor.window else { return false }
        return anchor.bounds.contains(anchor.convert(event.locationInWindow, from: nil))
    }
}

/// The AppKit view behind a SwiftUI view, handed to `found` as it is made and updated.
struct ViewAnchor: NSViewRepresentable {
    let found: (NSView) -> Void

    func makeNSView(context: Context) -> NSView {
        let view = NSView()
        found(view)
        return view
    }

    func updateNSView(_ view: NSView, context: Context) {
        found(view)
    }
}

/// Reveal the rows a disclosure adds, keeping its heading visible. SwiftUI gives the card's
/// new layout height at once, but moves its bottom marker (pushed) frame by frame. Move the
/// same fraction of the way so the scroll never runs ahead of the unfolding.
@MainActor
final class ScrollTarget: NSObject {
    weak var view: NSView?
    private weak var target: NSView?
    weak var pushed: NSView?
    weak var top: NSView?
    var height: CGFloat = 0
    private(set) var link: CADisplayLink?
    private var start: (y: CGFloat, pushed: CGFloat, height: CGFloat)?
    /// Where it put the content last, to tell the reader's scrolling, and where `pushed` was then.
    private var placed: (y: CGFloat, pushed: CGFloat)?
    /// How long `pushed` has stood still, in the frames the link has called `step` for: a main
    /// thread too busy to draw holds SwiftUI's frames and these alike, and its wait counts as one.
    private var still: TimeInterval = 0

    /// Measure before the click changes the layout, even when Reduce Motion skips the animation.
    func disclosure(_ open: Binding<Bool>, at heading: @escaping () -> NSView?) -> Binding<Bool> {
        Binding(get: { open.wrappedValue }, set: { show in
            self.stop()
            if show, let anchor = heading() { self.reveal(anchor) }
            open.wrappedValue = show
        })
    }

    private func reveal(_ anchor: NSView) {
        guard let pushed, let scroll = pushed.enclosingScrollView, let document = scroll.documentView else { return }
        target = anchor
        let at = pushed.convert(pushed.bounds, to: document).maxY
        let y = scroll.contentView.bounds.minY
        start = (y, at, height)
        placed = (y, at)
        still = 0
        link = pushed.displayLink(target: self, selector: #selector(step))
        link?.add(to: .main, forMode: .common)
    }

    /// Leaves the content where it is.
    private func stop() {
        link?.invalidate()
        link = nil
    }

    @objc private func step(_ link: CADisplayLink) {
        guard let target, let pushed, let top, let start, let scrollView = target.enclosingScrollView, let document = scrollView.documentView
        else { return stop() }
        let clip = scrollView.contentView
        let y = clip.bounds.minY
        // Moved by someone else since: the reader scrolls.
        if let placed, abs(y - placed.y) > 0.5 { return stop() }
        let at = pushed.convert(pushed.bounds, to: document).maxY
        let foot = top.convert(top.bounds, to: document).minY + height
        let growth = height - start.height
        // The layout and first drawn frame can arrive on different turns of the run loop.
        guard growth > 0, at == foot || at != placed?.pushed else {
            still += link.targetTimestamp - link.timestamp
            if still >= Motion.settleSpring.settlingDuration { stop() }
            return
        }
        still = 0
        let row = target.convert(target.bounds, to: document).insetBy(dx: 0, dy: -Grouped.rowPadding)
        let visible = clip.bounds.height - scrollView.contentInsets.bottom
        let heading = row.minY - scrollView.contentInsets.top
        let bottom = min(row.maxY + growth, document.frame.height) - visible
        // A preceding group may still be expanding or closing, moving this heading either way.
        let goal = max(start.y, min(heading, bottom))
        let distance = foot - start.pushed
        let share = distance == 0 ? 1 : min(1, max(0, (at - start.pushed) / distance))
        let next = start.y + (goal - start.y) * share
        if next != y {
            clip.setBoundsOrigin(NSPoint(x: clip.bounds.minX, y: next))
            scrollView.reflectScrolledClipView(clip)
        }
        placed = (clip.bounds.minY, at)
        if share == 1 { stop() }
    }
}
