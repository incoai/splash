import AppKit
import WebKit

/// A page of the app's resources in a web view that outlives the views it shows in; data goes to it as JSON.
@MainActor
final class WebPage: NSObject {
    /// Takes the page's messages, except copies.
    var receive: ([String: Any]) -> Void = { _ in }
    var didLoad: () -> Void = {}

    private let page: URL?
    private let scripts: [URL]
    private let glyphs: [String: Glyph]
    private let schemes: [String: any WKURLSchemeHandler]
    private(set) var webView: WKWebView?
    private(set) var loaded = false
    /// The last three times the page loaded again after its process ended.
    private var reloads: [ContinuousClock.Instant] = []

    init(_ name: String, in folder: String, runtime: Runtime, glyphs: [String: Glyph],
         schemes: [String: any WKURLSchemeHandler]) {
        page = Bundle.resources.url(forResource: name, withExtension: "html", subdirectory: folder)
        scripts = runtime.markdownScripts
        self.glyphs = Self.glyphs.merging(glyphs) { _, own in own }
        self.schemes = schemes
    }

    func load() {
        guard webView == nil, let page else { return }
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        for script in scripts {
            guard let source = try? String(contentsOf: script, encoding: .utf8) else { continue }
            configuration.userContentController.addUserScript(
                WKUserScript(source: source, injectionTime: .atDocumentStart, forMainFrameOnly: true))
        }
        configuration.userContentController.add(Messages(self), name: "page")
        for (scheme, handler) in schemes { configuration.setURLSchemeHandler(handler, forURLScheme: scheme) }
        let view = PageWebView(frame: NSRect(x: 0, y: 0, width: 800, height: 600), configuration: configuration)
        view.setValue(false, forKey: "drawsBackground")
        view.underPageBackgroundColor = .clear
        // A drop would load what was dropped in place of the page.
        view.unregisterDraggedTypes()
        view.navigationDelegate = self
        view.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
        webView = view
    }

    /// Calls `body` in the page, `value` encoded as its argument `json`.
    func call(_ body: String, with value: some Encodable) {
        guard loaded, let webView, let json = try? Self.encoder.encode(value) else { return }
        webView.callAsyncJavaScript(body, arguments: ["json": String(decoding: json, as: UTF8.self)],
                                    in: nil, in: .page, completionHandler: nil)
    }

    /// A new view around the one web view, which leaves the container it was in.
    func container() -> NSView {
        let container = NSView()
        load()
        if let webView {
            webView.frame = container.bounds
            webView.autoresizingMask = [.width, .height]
            container.addSubview(webView)
        }
        return container
    }

    static let encoder = {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .millisecondsSince1970
        return encoder
    }()

    fileprivate func take(_ body: Any) {
        guard let message = body as? [String: Any] else { return }
        if let text = message["copy"] as? String {
            NSPasteboard.put(text)
        } else {
            receive(message)
        }
    }

    private static let glyphs = [
        "chevron": Glyph("chevron.right", size: 10, weight: .semibold),
        "copy": Glyph("doc.on.doc", size: 12),
        "check": Glyph("checkmark", size: 12),
        "warning": Glyph("exclamationmark.triangle.fill", size: 12, multicolor: true),
        "down": Glyph("arrow.down", size: 13, weight: .semibold),
    ]
}

extension WebPage: WKNavigationDelegate {
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction) async -> WKNavigationActionPolicy {
        guard let url = action.request.url, url != page else { return .allow }
        if action.navigationType == .linkActivated, ["http", "https", "mailto"].contains(url.scheme?.lowercased() ?? "") {
            NSWorkspace.shared.open(url)
        }
        return .cancel
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        loaded = true
        // The page speaks the app's language, and takes the words it draws
        // from the app's Localizable.strings, so that both share one source.
        call("page.setup(JSON.parse(json))", with: PageSetup(
            glyphs: glyphs,
            language: Localization.language,
            strings: [
                "scrollToLatest": L("Scroll to Latest"),
                "copy": L("Copy"),
                "copyReply": L("Copy Reply"),
                "copyCode": L("Copy Code"),
                "askAgain": L("Ask Again"),
            ]))
        didLoad()
    }

    /// What a page is given as it loads: the symbols it draws, its language,
    /// and the words it shows.
    private struct PageSetup: Encodable {
        let glyphs: [String: Glyph]
        let language: String
        let strings: [String: String]
    }

    /// Reloads three times a minute at most: what the page shows may be what ends its process.
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        loaded = false
        let now = ContinuousClock.now
        let at = reloads.count < 3 ? now : max(now, reloads[0] + .seconds(60))
        reloads = Array((reloads + [at]).suffix(3))
        Task { [weak webView] in
            try? await Task.sleep(until: at, clock: .continuous)
            webView?.reload()
        }
    }
}

/// Holds the page weakly: the web view's configuration holds its handlers, and the page the web view.
private final class Messages: NSObject, WKScriptMessageHandler {
    weak var page: WebPage?

    init(_ page: WebPage) {
        self.page = page
    }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        page?.take(message.body)
    }
}

private final class PageWebView: WKWebView {
    private static let unwanted: Set<String> = [
        "WKMenuItemIdentifierReload", "WKMenuItemIdentifierGoBack", "WKMenuItemIdentifierGoForward",
        "WKMenuItemIdentifierInspectElement", "WKMenuItemIdentifierOpenLink", "WKMenuItemIdentifierOpenLinkInNewWindow",
        "WKMenuItemIdentifierDownloadLinkedFile", "WKMenuItemIdentifierOpenImageInNewWindow",
        "WKMenuItemIdentifierDownloadImage", "WKMenuItemIdentifierOpenFrameInNewWindow",
    ]

    override func willOpenMenu(_ menu: NSMenu, with event: NSEvent) {
        super.willOpenMenu(menu, with: event)
        var items: [NSMenuItem] = []
        for item in menu.items where !Self.unwanted.contains(item.identifier?.rawValue ?? "")
            && !(item.isSeparatorItem && items.last?.isSeparatorItem ?? true) {
            items.append(item)
        }
        if items.last?.isSeparatorItem == true { items.removeLast() }
        menu.items = items
    }
}

/// An SF Symbol as a mask image, drawn at twice its size; `width` and `height` are in points.
struct Glyph: Encodable {
    let url: String
    let width: Double
    let height: Double

    @MainActor
    init(_ name: String, size: CGFloat, weight: NSFont.Weight = .regular, multicolor: Bool = false) {
        let configuration = NSImage.SymbolConfiguration(pointSize: size, weight: weight)
            .applying(multicolor ? .preferringMulticolor() : NSImage.SymbolConfiguration())
        let image = NSImage(systemSymbolName: name, accessibilityDescription: nil)?.withSymbolConfiguration(configuration) ?? NSImage()
        let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int((image.size.width * 2).rounded(.up)),
                                      pixelsHigh: Int((image.size.height * 2).rounded(.up)), bitsPerSample: 8,
                                      samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                                      bytesPerRow: 0, bitsPerPixel: 0)
        if let bitmap {
            bitmap.size = image.size
            NSGraphicsContext.saveGraphicsState()
            NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
            NSAppearance(named: .aqua)?.performAsCurrentDrawingAppearance {
                image.draw(in: NSRect(origin: .zero, size: image.size))
            }
            NSGraphicsContext.restoreGraphicsState()
        }
        url = "data:image/png;base64,\(bitmap?.representation(using: .png, properties: [:])?.base64EncodedString() ?? "")"
        width = image.size.width
        height = image.size.height
    }
}

extension Bundle {
    /// In the app's Resources once packaged (dev/tools/package_app.py), as nothing may sit beside Contents.
    static let resources = Bundle.main.url(forResource: "Splash_Splash", withExtension: "bundle").flatMap(Bundle.init(url:))
        ?? .module
}
