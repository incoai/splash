import AppKit
import Testing

@testable import Splash

// One at a time: AppKit hands a key to the window made key last, and one popup is open at a time.
@MainActor
@Suite(.serialized)
struct PopupTests {
    private final class Field: NSView {
        override var acceptsFirstResponder: Bool { true }
        var letters = ""
        override func keyDown(with event: NSEvent) { letters += event.characters ?? "" }
    }

    private let items = [PopupItem(id: "low", title: "Low"), PopupItem(id: "medium", title: "Medium", disabled: true),
                         PopupItem(id: "high", title: "High")]

    /// A window offscreen, made key, with `content` in it focused.
    private func window(focusing content: NSView) throws -> NSWindow {
        _ = NSApplication.shared
        let window = NSWindow(contentRect: NSRect(x: -30000, y: -30000, width: 200, height: 80),
                              styleMask: .titled, backing: .buffered, defer: false)
        window.orderFrontRegardless()
        window.contentView = content
        window.makeKey()
        try #require(window.makeFirstResponder(content))
        return window
    }

    private func send(_ code: UInt16, _ text: String, to target: NSWindow, flags: NSEvent.ModifierFlags = []) throws {
        NSApp.sendEvent(try #require(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: flags, timestamp: 0,
                                                     windowNumber: target.windowNumber, context: nil, characters: text,
                                                     charactersIgnoringModifiers: text, isARepeat: false, keyCode: code)))
    }

    /// The row of the two that can be chosen, the upper or the lower, once it has the keyboard focus,
    /// which SwiftUI gives it a moment after it is asked to.
    private func focusedRow(in panel: NSWindow, upper: Bool) async throws -> NSView {
        func row() -> NSView? {
            guard let view = panel.firstResponder as? NSView, view !== panel.contentView else { return nil }
            return (view.convert(view.bounds, to: nil).midY > panel.frame.height / 2) == upper ? view : nil
        }
        try await waitFor(row() != nil, "the focused menu row")
        return try #require(row())
    }

    @Test func focusFollowsTheChosenItem() async throws {
        let field = Field()
        let window = try window(focusing: field)
        let popup = Popup()
        popup.anchor = field
        defer { popup.close(); window.orderOut(nil) }
        var picks: [String] = []
        popup.toggle(header: "Thinking", items: items, chosen: "high", above: false) { picks.append($0) }
        let panel = try #require(window.childWindows?.first)
        #expect(panel.canBecomeKey)
        let high = try await focusedRow(in: panel, upper: false)
        #expect(popup.highlighted == "high")
        try send(126, "\u{f700}", to: panel, flags: [.function, .numericPad])
        let low = try await focusedRow(in: panel, upper: true)
        #expect(popup.highlighted == "low")
        #expect(low.convert(low.bounds, to: nil).minY >= high.convert(high.bounds, to: nil).maxY)
        // Leaving a row for a divider clears the highlight and its keyboard focus together.
        popup.highlighted = nil
        try await waitFor(panel.firstResponder !== low, "focus leaving the unhighlighted row")
        #expect(popup.highlighted == nil)
        try send(53, "\u{1b}", to: panel)
        #expect(picks.isEmpty)
        #expect(!popup.isOpen && window.firstResponder === field)
        try send(0, "a", to: window)
        #expect(field.letters == "a")
        // A checked item that can't be chosen now leaves nothing highlighted.
        popup.toggle(header: "Thinking", items: items, chosen: "medium", above: false) { picks.append($0) }
        #expect(popup.highlighted == nil)
        // The parent can regain the keyboard without a mouse event. Its Space must reach the field.
        window.makeKey()
        try send(49, " ", to: window)
        #expect(field.letters == "a ")
        #expect(!popup.isOpen && picks.isEmpty)

        func open() throws -> NSWindow {
            popup.toggle(header: nil, items: items, chosen: nil, above: false) { picks.append($0) }
            return try #require(window.childWindows?.first { !$0.ignoresMouseEvents })
        }
        try send(49, " ", to: open(), flags: [.control, .option])
        #expect(!popup.isOpen && picks.isEmpty)
        let keypad = try open()
        try send(125, "\u{f701}", to: keypad, flags: [.function, .numericPad])
        try send(76, "\r", to: keypad, flags: .numericPad)
        #expect(!popup.isOpen && picks == ["low"])
    }

    /// With nothing chosen, as in the Model menu while no model runs or in Open in…, nothing is
    /// highlighted as the menu opens: Return or Space closes it picking nothing, and the arrow keys
    /// start the highlight.
    @Test func nothingIsHighlightedWithoutAChoice() async throws {
        let field = Field()
        let window = try window(focusing: field)
        let popup = Popup()
        popup.anchor = field
        defer { popup.close(); window.orderOut(nil) }
        var picks: [String] = []
        func open() throws -> NSWindow {
            popup.toggle(header: "Model", items: items, chosen: nil, above: false) { picks.append($0) }
            let panel = try #require(window.childWindows?.first { !$0.ignoresMouseEvents })
            // Time for a row to take the keyboard focus, and the highlight with it, were it given one.
            pump(0.2)
            #expect(popup.highlighted == nil)
            return panel
        }
        try send(36, "\r", to: open())
        #expect(!popup.isOpen && picks.isEmpty)
        try send(49, " ", to: open())
        #expect(!popup.isOpen && picks.isEmpty)
        let panel = try open()
        try send(125, "\u{f701}", to: panel, flags: [.function, .numericPad])
        #expect(popup.highlighted == "low")
        _ = try await focusedRow(in: panel, upper: true)
        try send(36, "\r", to: panel)
        #expect(!popup.isOpen && picks == ["low"])
    }

    /// VoiceOver moves the keyboard focus with its cursor where that is set to follow it. Return then
    /// picks the row it moved to, which the highlight follows.
    @Test func returnPicksTheRowFocusMovesTo() async throws {
        let field = Field()
        let window = try window(focusing: field)
        let popup = Popup()
        popup.anchor = field
        defer { popup.close(); window.orderOut(nil) }
        var picks: [String] = []
        popup.toggle(header: "Thinking", items: items, chosen: "high", above: false) { picks.append($0) }
        let panel = try #require(window.childWindows?.first)
        let high = try await focusedRow(in: panel, upper: false)
        try send(126, "\u{f700}", to: panel, flags: [.function, .numericPad])
        _ = try await focusedRow(in: panel, upper: true)
        #expect(popup.highlighted == "low")
        // The focus moved from outside the popup, as AppKit moves it for VoiceOver.
        try #require(panel.makeFirstResponder(high))
        try await waitFor(popup.highlighted == "high", "the highlight following the keyboard focus", seconds: 2)
        try send(36, "\r", to: panel)
        #expect(!popup.isOpen && picks == ["high"])
    }

    /// A key the menu doesn't take closes it and goes on to the window it opened over, a letter to
    /// the text there as though the menu had never had the keyboard.
    @Test func typingGoesOnToTheWindowUnderTheMenu() async throws {
        let text = NSTextView(frame: NSRect(x: 0, y: 0, width: 200, height: 80))
        let window = try window(focusing: text)
        let popup = Popup()
        popup.anchor = text
        defer { popup.close(); window.orderOut(nil) }
        var picks: [String] = []
        for (code, letter, flags) in [(UInt16(0), "a", NSEvent.ModifierFlags()), (11, "B", .shift)] {
            popup.toggle(header: "Model", items: items, chosen: "high", above: false) { picks.append($0) }
            let panel = try #require(window.childWindows?.first { !$0.ignoresMouseEvents })
            _ = try await focusedRow(in: panel, upper: false)
            // Addressed to the panel, as the app's keys are while it is the key window. Here, where
            // no window is key, AppKit hands each key to the window made key last, the parent, as it
            // does in the app once closing the menu has given the parent the keyboard back.
            try send(code, letter, to: panel, flags: flags)
            #expect(!popup.isOpen)
        }
        try await waitFor(text.string == "aB", "the letters in the text")
        #expect(picks.isEmpty && window.firstResponder === text)
    }
}
