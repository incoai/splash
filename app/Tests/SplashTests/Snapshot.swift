import AppKit
import SwiftUI
import WebKit

/// Renders the app's windows to PNG files in `SPLASH_APP_SNAPSHOTS`, light and dark, for people to review.
@MainActor
enum Snapshot {
    nonisolated static let directory = ProcessInfo.processInfo.environment["SPLASH_APP_SNAPSHOTS"].map { URL(filePath: $0) }

    /// `arrange` runs once the window has drawn.
    static func save(_ name: String, size: CGSize = CGSize(width: 1120, height: 780), _ view: some View,
                     arrange: (NSWindow) async -> Void = { _ in }) async {
        guard let directory else { return }
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        for (suffix, appearance) in [("light", NSAppearance.Name.aqua), ("dark", .darkAqua)] {
            let window = await window(view, size: size, appearance: appearance)
            await arrange(window)
            try? await picture(of: window)?.representation(using: .png, properties: [:])?
                .write(to: directory.appending(path: "\(name)-\(suffix).png"))
            window.orderOut(nil)
        }
    }

    /// The caller orders the window out.
    static func window(_ view: some View, size: CGSize = CGSize(width: 1120, height: 780),
                       appearance: NSAppearance.Name) async -> NSWindow {
        _ = NSApplication.shared
        NSApp.setActivationPolicy(.accessory)
        let controller = NSHostingController(rootView: view)
        controller.sceneBridgingOptions = .all
        let window = NSWindow(contentViewController: controller)
        window.title = "Splash"
        window.styleMask = [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView]
        window.appearance = NSAppearance(named: appearance)
        window.setContentSize(size)
        window.setFrameOrigin(NSPoint(x: -30000, y: -30000))
        window.orderFrontRegardless()
        // WebKit reads the switch as the web view's window comes on screen.
        var seen = Set<ObjectIdentifier>()
        for _ in 0..<15 {
            try? await Task.sleep(for: .seconds(0.1))
            let new = webViews(in: window.contentView!).filter { seen.insert(ObjectIdentifier($0)).inserted }
            guard !new.isEmpty else { continue }
            new.forEach(drawsOffScreen)
            window.orderOut(nil)
            window.orderFrontRegardless()
        }
        return window
    }

    static func picture(of window: NSWindow) async -> NSBitmapImageRep? {
        guard let frame = window.contentView?.superview,
              let bitmap = frame.bitmapImageRepForCachingDisplay(in: frame.bounds)
        else { return nil }
        // Web views draw in their own process: each is pictured alone and laid over the window, as faint as it shows.
        var pictures: [(NSImage, NSRect, CGFloat)] = []
        let webViews = webViews(in: frame)
        for webView in webViews {
            guard let picture = try? await webView.takeSnapshot(configuration: nil) else { continue }
            let shown = shown(webView, in: frame)
            guard shown > 0 else { continue }
            var rect = webView.convert(webView.bounds, to: frame)
            if frame.isFlipped { rect.origin.y = frame.bounds.height - rect.maxY }
            pictures.append((picture, rect, shown))
        }
        for webView in webViews { webView.isHidden = true }
        frame.cacheDisplay(in: frame.bounds, to: bitmap)
        for webView in webViews { webView.isHidden = false }
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
        for (picture, rect, shown) in pictures { picture.draw(in: rect, from: .zero, operation: .sourceOver, fraction: shown) }
        NSGraphicsContext.restoreGraphicsState()
        return bitmap
    }

    /// WebKit holds back drawing in a window off screen unless it stops watching for occlusion.
    static func drawsOffScreen(_ webView: WKWebView) {
        let selector = NSSelectorFromString("_setWindowOcclusionDetectionEnabled:")
        guard webView.responds(to: selector) else { return }
        typealias Setter = @convention(c) (WKWebView, Selector, Bool) -> Void
        unsafeBitCast(webView.method(for: selector), to: Setter.self)(webView, selector, false)
    }

    /// The opacity of `view` and what holds it; 0 where hidden or out of `frame`.
    private static func shown(_ view: NSView, in frame: NSView) -> CGFloat {
        var shown: CGFloat = 1, next: NSView? = view
        while let view = next {
            if view === frame { return shown }
            if view.isHidden { return 0 }
            shown *= view.alphaValue * CGFloat(view.layer?.presentation()?.opacity ?? view.layer?.opacity ?? 1)
            next = view.superview
        }
        return 0
    }

    private static func webViews(in view: NSView) -> [WKWebView] {
        view.subviews.flatMap { ($0 as? WKWebView).map { [$0] } ?? webViews(in: $0) }
    }
}
