import AppKit
import Testing

@testable import Splash

@MainActor
struct PopupTests {
    @Test func focusFollowsTheChosenItem() throws {
        _ = NSApplication.shared
        let window = NSWindow(contentRect: NSRect(x: -30000, y: -30000, width: 200, height: 80),
                              styleMask: .titled, backing: .buffered, defer: false)
        window.orderFrontRegardless()
        let popup = Popup()
        popup.anchor = window.contentView
        defer { popup.close(); window.orderOut(nil) }
        popup.toggle(header: "Thinking", items: [PopupItem(id: "low", title: "Low"), PopupItem(id: "high", title: "High")],
                     chosen: "high", above: false) { _ in }
        let panel = try #require(window.childWindows?.first)
        #expect(panel.canBecomeKey)
        func focusedRow() throws -> NSRect {
            pump(0.1)
            let view = try #require(panel.firstResponder as? NSView)
            return view.convert(view.bounds, to: nil)
        }
        let high = try focusedRow()
        #expect(popup.highlighted == "high")
        let up = try #require(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: [], timestamp: 0,
                                              windowNumber: panel.windowNumber, context: nil, characters: "\u{f700}",
                                              charactersIgnoringModifiers: "\u{f700}", isARepeat: false, keyCode: 126))
        NSApp.sendEvent(up)
        let low = try focusedRow()
        #expect(popup.highlighted == "low")
        #expect(low.minY >= high.maxY)
    }
}
