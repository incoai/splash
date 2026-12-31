import AppKit
import SwiftUI

/// SwiftUI content in an AppKit scroll view, for responsive scrolling; no environment or `animation` reaches it from outside.
struct AppKitScroll<Content: View>: View {
    @ViewBuilder let content: Content

    var body: some View {
        GeometryReader { proxy in
            Scroller(bottom: proxy.safeAreaInsets.bottom, content: content)
                .ignoresSafeArea(edges: .bottom)
        }
    }
}

private struct Scroller<Content: View>: NSViewRepresentable {
    /// The safe area's height at the bottom.
    let bottom: CGFloat
    let content: Content

    func makeNSView(context: Context) -> NSScrollView {
        let scroll = FocusScroll()
        scroll.drawsBackground = false
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.horizontalScrollElasticity = .none
        scroll.automaticallyAdjustsContentInsets = false
        let document = Document(rootView: Measured(content: content, coordinator: context.coordinator))
        document.sizingOptions = []
        document.autoresizingMask = [.width]
        document.frame = NSRect(x: 0, y: 0, width: scroll.contentSize.width, height: 1)
        scroll.documentView = document
        context.coordinator.scroll = scroll
        context.coordinator.inset(bottom)
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        (scroll.documentView as? Document)?.rootView = Measured(content: content, coordinator: context.coordinator)
        context.coordinator.inset(bottom)
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    /// Keeps what has the keyboard in view: SwiftUI's focus scrolls only its own scroll views.
    final class FocusScroll: NSScrollView {
        private var watch: NSKeyValueObservation?

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            watch = window?.observe(\.firstResponder, options: [.new]) { [weak self] window, _ in
                MainActor.assumeIsolated { self?.reveal(window.firstResponder) }
            }
        }

        private func reveal(_ responder: NSResponder?) {
            guard let document = documentView, var view = responder as? NSView, view !== document,
                  view.isDescendant(of: document) else { return }
            // A text field's editor stands in for the field.
            if let editor = view as? NSTextView, editor.isFieldEditor, let field = editor.delegate as? NSView { view = field }
            document.scrollToVisible(view.convert(view.bounds, to: document).insetBy(dx: 0, dy: -Grouped.rowPadding))
        }
    }

    /// A hosting view takes scroll-wheel events, which bars responsive scrolling unless it opts in.
    final class Document: NSHostingView<Measured> {
        override class var isCompatibleWithResponsiveScrolling: Bool { true }
    }

    /// Takes the document's height whatever the content's, as a hosting view centers a root view of another height.
    struct Measured: View {
        let content: Content
        let coordinator: Coordinator

        var body: some View {
            content
                .fixedSize(horizontal: false, vertical: true)
                .background {
                    GeometryReader { size in
                        PageEnd(height: size.size.height, coordinator: coordinator)
                            .animation(Motion.settle, value: size.size.height)
                    }
                }
                .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { coordinator.measured($0) }
                .frame(maxWidth: .infinity, minHeight: 0, maxHeight: .infinity, alignment: .top)
        }
    }

    /// Reports the page's animated height in each frame.
    private struct PageEnd: View, Animatable {
        var height: CGFloat
        let coordinator: Coordinator

        nonisolated var animatableData: CGFloat {
            get { height }
            set { height = newValue }
        }

        var body: some View {
            Color.clear.onChange(of: height.rounded(), initial: true) { _, at in coordinator.drew(at) }
        }
    }

    @MainActor
    final class Coordinator {
        weak var scroll: NSScrollView?
        private var drawnHeight: CGFloat?
        /// Scroll positions, final and first content heights, and where the page was last scrolled to.
        private var glide: (from: CGFloat, to: CGFloat, height: CGFloat, startHeight: CGFloat, placed: CGFloat)?

        /// Makes the document as tall as its content; where that would clamp the scroll, `drew` glides there.
        func measured(_ height: CGFloat) {
            guard let scroll, let document = scroll.documentView else { return }
            let size = NSSize(width: scroll.contentView.bounds.width, height: max(1, height.rounded(.up)))
            glide = nil
            guard document.frame.size != size else { return }
            let clip = scroll.contentView
            let end = max(size.height - clip.bounds.height + scroll.contentInsets.bottom, -scroll.contentInsets.top)
            if !Motion.reduced, size.width == document.frame.width, clip.bounds.minY > end + 0.5,
               let start = drawnHeight, start > size.height {
                glide = (clip.bounds.minY, end, size.height, start, clip.bounds.minY)
                return
            }
            document.setFrameSize(size)
        }

        func drew(_ at: CGFloat) {
            drawnHeight = at
            guard let scroll, let document = scroll.documentView, let glide else { return }
            let clip = scroll.contentView
            // Scrolled by the reader since.
            if abs(clip.bounds.minY - glide.placed) > 0.5 {
                document.setFrameSize(NSSize(width: document.frame.width, height: glide.height))
                self.glide = nil
                return
            }
            let visible = clip.bounds.height - scroll.contentInsets.bottom
            let done = at <= glide.height
            let share = max(0, (glide.startHeight - at) / (glide.startHeight - glide.height))
            let y = done ? glide.to : glide.from + (glide.to - glide.from) * share
            document.setFrameSize(NSSize(width: document.frame.width, height: done ? glide.height : max(glide.height, (y + visible).rounded(.up))))
            clip.setBoundsOrigin(NSPoint(x: clip.bounds.minX, y: y))
            scroll.reflectScrolledClipView(clip)
            if done { self.glide = nil } else { self.glide?.placed = clip.bounds.minY }
        }

        /// Ends the content `bottom` above the scroll view's bottom edge.
        func inset(_ bottom: CGFloat) {
            guard let scroll, scroll.contentInsets.bottom != bottom else { return }
            scroll.contentInsets = NSEdgeInsets(top: 0, left: 0, bottom: bottom, right: 0)
        }
    }
}
