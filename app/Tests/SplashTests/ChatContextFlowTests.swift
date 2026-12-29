import AppKit
import Foundation
import SwiftUI
import Testing

@testable import Splash

/// Drives the real state/process/HTTP path against a small server with a 1,024-token context.
@MainActor
@Suite(.serialized)
struct ChatContextFlowTests {
    @Test func aPromptTheContextCannotHoldStaysAndANewChatSendsIt() async throws {
        try await withServer { fixture in
            let state = fixture.state
            state.draft.text = """
                Summarize our decisions and next steps.
                Use the attached image to explain the
                interface changes, and recommend what
                we should implement next.
                """
            state.draft.attach([try #require(NSImage(data: Showcase.picture))])
            try await waitFor(!state.draft.attachments.isEmpty)
            let text = state.draft.text, attachments = state.draft.attachments
            let usage = try await count(state)
            #expect(usage.level == .full && state.contextUsage == usage)
            #expect(!state.canSendDraft && state.overflow == usage)
            state.sendDraft()
            #expect(state.draft.text == text && state.draft.attachments == attachments)
            #expect(state.chats.current?.messages == fixture.history.messages)
            #expect(try fixture.sent().isEmpty)
            await picture("chat-context-full", state: state)

            state.newChat()
            #expect(state.draft.text == text && state.draft.attachments == attachments)
            #expect(state.overflow == nil)
            #expect(try await count(state).level == .normal)
            #expect(state.canSendDraft)
            await picture("chat-context-room", state: state)
            let counts = try fixture.counts()
            state.sendDraft()
            try await waitFor(state.chats.streaming == nil)
            #expect(state.draft.isEmpty)
            #expect(state.chats.current?.messages.last?.text == "Answer")
            let sent = try fixture.sent()
            #expect(sent.count == 1 && sent[0].count == 1)
            #expect(sent[0][0]["role"] as? String == "user")
            #expect(try fixture.counts() == counts)
            #expect(state.chats.conversations.first { $0.id == fixture.history.id } == fixture.history)
            state.chats.selection = fixture.history.id
            #expect(state.draft.isEmpty)
        }
    }

    @Test func aDraftItsChatCanHoldStaysAsANewChatOpens() async throws {
        try await withServer { fixture in
            let state = fixture.state
            state.draft.text = "Short?"
            let short = try await count(state)
            #expect(short.fits)
            state.newChat()
            #expect(state.draft.isEmpty)
            state.draft.text = "Typed in the new chat"
            state.chats.selection = fixture.history.id
            #expect(state.draft.text == "Short?")
            let long = String(repeating: "x", count: 300)
            state.draft.text = long
            let full = try await count(state)
            #expect(full.level == .full && state.overflow == full)
            state.newChat()
            #expect(state.draft.text == "Typed in the new chat")
            state.chats.selection = fixture.history.id
            #expect(state.draft.text == long)
        }
    }

    @Test func aDraftGoesWithANewChatWithAnImageStillBeingEncoded() async throws {
        try await withServer { fixture in
            let state = fixture.state
            let long = String(repeating: "x", count: 300)
            state.draft.text = long
            let full = try await count(state)
            #expect(full.level == .full && state.overflow == full)
            state.draft.attach([try #require(NSImage(data: Showcase.picture))])
            #expect(state.draft.attaching == 1 && state.overflow == full)
            state.newChat()
            #expect(state.draft.text == long && state.draft.attaching == 1)
            try await waitFor(state.draft.attaching == 0, "the image")
            #expect(state.draft.text == long && state.draft.attachments.count == 1 && state.canSendDraft)
            state.chats.selection = fixture.history.id
            #expect(state.draft.isEmpty && state.draft.attaching == 0)
            state.draft.text = "Short?"
            #expect(state.canSendDraft)
        }
    }

    @Test func deletingAChatDeletesItsDraftWithItsFiles() async throws {
        try await withServer { fixture in
            let state = fixture.state
            let id = fixture.history.id
            state.draft.text = "Not sent"
            state.draft.attach(pdfs: [try Showcase.pdf(pages: 2, at: fixture.root.appending(path: "documents/Plan.pdf"))])
            try await waitFor(state.draft.attachments.count == 1, "the PDF")
            let plan = state.draft.attachments[0].file
            #expect(try fixture.attached() == [plan])
            state.draft.attach([try #require(NSImage(data: Showcase.picture))])
            state.delete([id])
            #expect(state.chats.conversations.isEmpty && state.chats.selection == nil && state.draft.isEmpty)
            // Attachments join in order: once the later one is kept, the deleted chat's is settled.
            state.draft.attach([try #require(NSImage(data: Showcase.picture))])
            try await waitFor(state.draft.attachments.count == 1, "the later image")
            try await waitFor((try? fixture.attached().contains(plan)) == false, "the PDF's file to go")
            state.chats.selection = id
            #expect(state.draft.isEmpty && state.draft.attaching == 0 && state.draft.notice == nil)
        }
    }

    @Test func deletingAChatDeletesTheFilesOfItsMessageOnTheWay() async throws {
        try await withServer { fixture in
            let state = fixture.state
            state.draft.attach([try #require(NSImage(data: Showcase.picture))])
            try await waitFor(state.draft.attachments.count == 1, "the image")
            try fixture.hold()
            state.sendDraft()
            try await fixture.held()
            #expect(state.draft.isEmpty && state.chats.conversations == [fixture.history])
            #expect(try fixture.attached().count == 1)
            state.delete([fixture.history.id])
            #expect(try fixture.written().isEmpty && fixture.attached().isEmpty)
            try await waitFor(state.chats.streaming == nil, "the stop")
            try fixture.release()
            #expect(state.chats.conversations.isEmpty && state.draft.isEmpty)
        }
    }

    @Test func aPromptInsideTheReplyAllowanceStillGoes() async throws {
        try await withServer { fixture in
            let state = fixture.state
            state.draft.text = "Short?"
            let usage = try await count(state)
            #expect(usage.level == .tight && usage.note != nil)
            #expect(state.canSendDraft)
            await picture("chat-context-tight", state: state)
            state.sendDraft()
            #expect(state.draft.isEmpty)
            try await waitFor(state.chats.streaming == nil)
            #expect(state.chats.current?.messages.last?.text == "Answer")
            #expect(try fixture.sent().count == 1)
        }
    }

    @Test func aFailedOrSlowCountHoldsNothingBack() async throws {
        try await withServer { fixture in
            let state = fixture.state
            state.draft.text = "offline"
            state.chatContext.refresh(state.contextRequest)
            try await waitFor((try? fixture.counts()) == 1)
            try await Task.sleep(for: .milliseconds(200))
            #expect(state.contextRequest.flatMap(state.chatContext.usage(for:)) == nil)
            #expect(state.canSendDraft)
            state.sendDraft()
            #expect(state.draft.isEmpty && state.chats.streaming != nil)
            try await waitFor(state.chats.streaming == nil)
            #expect(state.chats.current?.messages.last?.text == "Answer")

            state.draft.text = "slow question"
            state.chatContext.refresh(state.contextRequest)
            try await waitFor(FileManager.default.fileExists(atPath: fixture.root.appending(path: "counting").path))
            #expect(state.canSendDraft)
            state.sendDraft()
            #expect(state.draft.isEmpty && state.chats.streaming != nil)
            try await waitFor(state.chats.streaming == nil)
            #expect(state.chats.current?.messages.last?.text == "Answer")
            #expect(try fixture.sent().count == 2)
        }
    }

    @Test func sendWaitsForAnImageStillBeingAttached() async throws {
        try await withServer { fixture in
            let state = fixture.state
            state.chats.newChat()
            state.draft.text = "What is in this picture?"
            state.draft.attach([try #require(NSImage(data: Showcase.picture))])
            state.sendDraft()
            // Return again once the image shows, if the first one waited for it.
            if !state.draft.isEmpty {
                #expect(!state.canSendDraft)
                try await waitFor(!state.draft.attachments.isEmpty)
                state.sendDraft()
            }
            try await waitFor(state.chats.streaming == nil && !((try? fixture.sent()) ?? []).isEmpty)
            let sent = try fixture.sent()
            let parts = try #require(sent.last?.last?["content"] as? [[String: Any]])
            #expect(parts.map { $0["type"] as? String } == ["image_url", "text"])
            #expect(state.draft.isEmpty)
        }
    }

    @Test func aPDFGoesAsAFileWithinTheModelsLimits() async throws {
        try await withServer { fixture in
            let state = fixture.state
            state.chats.newChat()
            #expect(state.server.limits?.pdf_pages == 3)
            let folder = fixture.root.appending(path: "documents")
            let long = try Showcase.pdf(pages: 4, at: folder.appending(path: "Long.pdf"))
            let plan = try Showcase.pdf(pages: 2, at: folder.appending(path: "Plan.pdf"))
            state.draft.attach(pdfs: [long])
            try await waitFor(!state.draft.attachments.isEmpty)
            #expect(state.draft.attachments.map(\.pages) == [4])
            #expect(state.attachmentProblem == "Long.pdf has more than the model’s 3 pages" && !state.canSendDraft)
            state.sendDraft()
            #expect(state.draft.attachments.count == 1 && state.chats.streaming == nil)
            state.draft.remove(at: 0)
            state.draft.attach(pdfs: [plan])
            try await waitFor(!state.draft.attachments.isEmpty)
            let attachment = state.draft.attachments[0]
            #expect(attachment.kind == .pdf && attachment.name == "Plan.pdf" && attachment.pages == 2)
            #expect(try Data(contentsOf: state.chats.attachments.appending(path: attachment.file)) == Data(contentsOf: plan))
            #expect(state.canSendDraft)
            state.sendDraft()
            try await waitFor(state.chats.streaming == nil && !((try? fixture.sent()) ?? []).isEmpty)
            let parts = try #require(try fixture.sent().last?.last?["content"] as? [[String: Any]])
            #expect(parts.map { $0["type"] as? String } == ["file", "text"])
            #expect(parts[0]["file"] as? [String: String]
                == ["filename": "Plan.pdf", "file_data": "data:application/pdf;base64,\(try Data(contentsOf: plan).base64EncodedString())"])
            #expect(state.chats.current?.messages.first?.attachments == [attachment])
        }
    }

    @Test func aChatsEarlierAttachmentsCountTowardTheModelsLimits() async throws {
        try await withServer { fixture in
            let state = fixture.state
            state.chats.newChat()
            #expect(state.server.limits?.images == 4 && state.server.limits?.pdf_pages == 3)
            let folder = fixture.root.appending(path: "documents")
            let plan = try Showcase.pdf(pages: 2, at: folder.appending(path: "Plan.pdf"))
            let appendix = try Showcase.pdf(pages: 3, at: folder.appending(path: "Appendix.pdf"))
            state.draft.attach(pdfs: [plan])
            try await waitFor(!state.draft.attachments.isEmpty)
            state.sendDraft()
            try await waitFor(state.chats.streaming == nil && !((try? fixture.sent()) ?? []).isEmpty)
            state.draft.attach(pdfs: [appendix])
            try await waitFor(!state.draft.attachments.isEmpty)
            #expect(state.attachmentProblem
                == "This chat’s images and PDF pages are more than the model’s 4. Start a new chat to attach more.")
            #expect(!state.canSendDraft)
            let held = state.draft.attachments, chat = state.chats.selection
            state.sendDraft()
            #expect(state.draft.attachments == held && state.chats.streaming == nil)
            #expect(try fixture.sent().count == 1)
            state.newChat()
            #expect(state.draft.attachments == held && state.attachmentProblem == nil && state.canSendDraft)
            state.chats.selection = chat
            #expect(state.draft.isEmpty)
        }
    }

    @Test func aRefusedMessageGoesBackToTheComposer() async throws {
        try await withServer { fixture in
            let state = fixture.state
            state.chats.newChat()
            state.draft.text = "Hello"
            state.sendDraft()
            // The model titles it after the first exchange.
            try await waitFor(state.chats.streaming == nil && state.chats.current?.title == "A Title")
            let chat = try #require(state.chats.current)
            state.draft.text = "refuse this"
            state.draft.attach([try #require(NSImage(data: Showcase.picture))])
            try await waitFor(!state.draft.attachments.isEmpty)
            let attachments = state.draft.attachments
            state.sendDraft()
            #expect(state.draft.isEmpty)
            try await waitFor(state.chats.streaming == nil && state.draft.notice != nil)
            #expect(state.draft.text == "refuse this" && state.draft.attachments == attachments)
            #expect(state.draft.thumbnails[attachments[0].id] != nil)
            #expect(state.draft.notice == "Request body too large")
            #expect(state.chats.current == chat)
            #expect(attachments.allSatisfy { FileManager.default.fileExists(atPath: state.chats.attachments.appending(path: $0.file).path) })
            state.chats.newChat()
            #expect(state.draft.isEmpty && state.draft.notice == nil)
            state.draft.text = "refuse this"
            state.draft.attach([try #require(NSImage(data: Showcase.picture))])
            try await waitFor(!state.draft.attachments.isEmpty)
            let attached = state.draft.attachments
            let count = state.chats.conversations.count
            state.sendDraft()
            try await waitFor(state.chats.streaming == nil && state.draft.notice != nil)
            #expect(state.draft.notice == "Request body too large")
            #expect(state.chats.conversations.count == count && state.chats.selection == nil)
            #expect(state.draft.attachments == attached)
            state.chats.flush()
            let written = try FileManager.default.contentsOfDirectory(at: fixture.root.appending(path: "chats"), includingPropertiesForKeys: nil)
            #expect(written.filter { $0.pathExtension == "json" }.count == count)
            state.draft.text = "Then this"
            state.sendDraft()
            #expect(state.draft.notice == nil)
            try await waitFor(state.chats.streaming == nil && state.chats.current?.messages.count == 2)
            #expect(state.chats.current?.messages.first?.attachments == attached)
            state.chats.selection = chat.id
            #expect(state.draft.text == "refuse this" && state.draft.attachments == attachments)
            #expect(state.draft.notice == "Request body too large")
        }
    }

    @Test func aNewChatsFirstMessageStaysInTheComposerUntilTheServerTakesIt() async throws {
        try await withServer { fixture in
            let state = fixture.state
            state.chats.newChat()
            state.draft.text = "refuse this"
            state.draft.attach([try #require(NSImage(data: Showcase.picture))])
            state.draft.attach(pdfs: [try Showcase.pdf(pages: 2, at: fixture.root.appending(path: "documents/Plan.pdf"))])
            try await waitFor(state.draft.attachments.count == 2, "the attachments")
            let before = Composed(state.draft)
            #expect(before.pictured.count == 1 && state.canSendDraft)
            let composed = Seen { Composed(state.draft) }
            let chats = Seen { Chats(state.chats) }
            let listed = Chats(state.chats)

            try fixture.hold()
            state.sendDraft()
            #expect(Composed(state.draft) == before && Chats(state.chats) == listed)
            #expect(state.chats.sendingFirstMessage && state.chats.answering && !state.canSendDraft && state.showsContext)
            try await fixture.held()
            #expect(Composed(state.draft) == before && Chats(state.chats) == listed)
            #expect(try fixture.written() == [fixture.history.id])
            try fixture.release()
            try await waitFor(state.chats.streaming == nil, "the refusal")
            var refused = before
            refused.notice = "Request body too large"
            #expect(composed.values == [before, refused] && chats.values == [listed], "through the refusal")
            #expect(!state.chats.sendingFirstMessage && !state.chats.answering && state.canSendDraft)
            #expect(try fixture.written() == [fixture.history.id])
            #expect(before.attachments.allSatisfy { FileManager.default.fileExists(atPath: state.chats.attachments.appending(path: $0.file).path) })

            state.draft.text = "Summarize the plan and say what the picture adds."
            let again = Composed(state.draft)
            #expect(again.notice == nil && again.attachments == before.attachments && again.pictured == before.pictured)
            try fixture.hold()
            state.sendDraft()
            try await fixture.held()
            #expect(Composed(state.draft) == again && Chats(state.chats) == listed)
            #expect(try fixture.written() == [fixture.history.id])
            try fixture.release()
            try await waitFor(state.chats.streaming == nil, "the reply")
            let chat = try #require(state.chats.current)
            #expect(chat.id != fixture.history.id && chat.messages.first?.attachments == before.attachments)
            #expect(chat.messages.map(\.text) == ["Summarize the plan and say what the picture adds.", "Answer"])
            #expect(composed.values == [before, refused, again, Composed()], "the composer, through the flow")
            #expect(chats.values == [listed, Chats(listed: [chat.id, fixture.history.id], open: chat.id)], "listed once, as the server takes it")
            #expect(Set(try fixture.written()) == [chat.id, fixture.history.id])
        }
    }

    @Test func aFirstMessageHeldIsStoppedOrTakenWhereverTheWindowIs() async throws {
        try await withServer { fixture in
            let state = fixture.state
            state.chats.newChat()
            state.draft.text = "Plan a trip to Kyoto in spring"
            let before = Composed(state.draft), listed = Chats(state.chats)
            let composed = Seen { Composed(state.draft) }
            let chats = Seen { Chats(state.chats) }
            try fixture.hold()
            state.sendDraft()
            try await fixture.held()
            state.chats.stop()
            try await waitFor(state.chats.streaming == nil, "the stop")
            #expect(composed.values == [before] && chats.values == [listed] && state.canSendDraft)
            #expect(try fixture.sent().isEmpty && fixture.written() == [fixture.history.id])

            state.sendDraft()
            try await waitFor(state.chats.streaming != nil, "the message sent again")
            state.chats.selection = fixture.history.id
            #expect(state.draft.isEmpty && !state.chats.sendingFirstMessage && !state.chats.answering && !state.canSendDraft)
            state.draft.text = "Typed in the saved chat"
            state.chats.newChat()
            #expect(Composed(state.draft) == before && state.chats.sendingFirstMessage && state.chats.answering)
            state.chats.selection = fixture.history.id
            try fixture.release()
            try await waitFor(state.chats.streaming == nil, "the reply")
            #expect(state.draft.text == "Typed in the saved chat" && state.chats.selection == fixture.history.id)
            let new = try #require(state.chats.conversations.first)
            #expect(new.id != fixture.history.id && new.messages.map(\.text) == ["Plan a trip to Kyoto in spring", "Answer"])
            #expect(state.chats.conversations.count == 2)
            state.chats.newChat()
            #expect(state.draft.isEmpty)
        }
    }

    @Test func aQuitWhileTheServerHoldsAFirstMessageWritesNoChat() async throws {
        try await withServer { fixture in
            let state = fixture.state
            state.chats.newChat()
            state.draft.text = "Plan a trip to Kyoto in spring"
            try fixture.hold()
            state.sendDraft()
            try await fixture.held()
            #expect(state.quitCost.requests == 1)
            state.quit()
            AppDelegate(state: state).applicationWillTerminate(Notification(name: NSApplication.willTerminateNotification))
            #expect(try fixture.written() == [fixture.history.id])
            try await waitFor(state.chats.streaming == nil, "the stop")
            #expect(state.chats.conversations == [fixture.history] && state.draft.text == "Plan a trip to Kyoto in spring")
            try fixture.release()
        }
    }

    @Test func aQuitWhileTheServerHoldsALaterMessageKeepsItInItsChat() async throws {
        try await withServer { fixture in
            let state = fixture.state
            state.draft.text = "Short?"
            state.draft.attach([try #require(NSImage(data: Showcase.picture))])
            try await waitFor(!state.draft.attachments.isEmpty, "the picture")
            let attachments = state.draft.attachments
            try fixture.hold()
            state.sendDraft()
            try await fixture.held()
            #expect(state.draft.isEmpty && state.quitCost.requests == 1)
            state.quit()
            AppDelegate(state: state).applicationWillTerminate(Notification(name: NSApplication.willTerminateNotification))
            try await waitFor(state.chats.streaming == nil, "the stop")
            #expect(state.draft.isEmpty)
            let kept = try #require(state.chats.conversations.first)
            #expect(kept.id == fixture.history.id && kept.messages.map(\.text) == fixture.history.messages.map(\.text) + ["Short?", ""])
            #expect(kept.messages.dropLast().last?.attachments == attachments && kept.messages.last?.stopped == true)
            state.chats.flush()
            let next = ChatStore(folder: fixture.root.appending(path: "chats"))
            #expect(next.conversations == [kept])
            next.adoptFiles(keeping: [])
            next.flush()
            #expect(attachments.allSatisfy { FileManager.default.fileExists(atPath: next.attachments.appending(path: $0.file).path) })
            try fixture.release()
        }
    }

    @Test func aLaterMessageStoppedBeforeTheServerTakesItGoesBack() async throws {
        try await withServer { fixture in
            let state = fixture.state
            state.draft.text = "Short?"
            try fixture.hold()
            state.sendDraft()
            #expect(state.draft.isEmpty && state.chats.current?.messages.count == 4 && state.chats.answering)
            try await fixture.held()
            state.chats.stop()
            try await waitFor(state.chats.streaming == nil, "the stop")
            #expect(state.draft.text == "Short?" && state.draft.notice == nil)
            #expect(state.chats.current == fixture.history && state.chats.conversations == [fixture.history])
            #expect(try fixture.sent().isEmpty)
            try fixture.release()
        }
    }

    @Test func aMessageThatComesBackOnceAnotherChatIsOpenOpensItsChat() async throws {
        try await withServer { fixture in
            let state = fixture.state
            state.draft.text = "refuse this"
            try fixture.hold()
            state.sendDraft()
            try await fixture.held()
            state.chats.newChat()
            state.draft.text = "Typed in the new chat"
            try fixture.release()
            try await waitFor(state.chats.streaming == nil, "the refusal")
            #expect(state.chats.selection == fixture.history.id && state.chats.current == fixture.history)
            #expect(state.draft.text == "refuse this" && state.draft.notice == "Request body too large")
            state.chats.newChat()
            #expect(state.draft.text == "Typed in the new chat" && state.draft.notice == nil)

            state.draft.text = "refuse this"
            try fixture.hold()
            state.sendDraft()
            try await fixture.held()
            state.chats.selection = fixture.history.id
            try fixture.release()
            try await waitFor(state.chats.streaming == nil, "the refusal")
            #expect(state.chats.selection == nil && state.chats.conversations == [fixture.history])
            #expect(state.draft.text == "refuse this")
            #expect(state.draft.notice == "Request body too large")

            state.chats.selection = fixture.history.id
            state.draft.text = "Short?"
            try fixture.hold()
            state.sendDraft()
            try await fixture.held()
            state.chats.newChat()
            state.chats.stop()
            try await waitFor(state.chats.streaming == nil, "the stop")
            #expect(state.chats.selection == fixture.history.id && state.chats.current == fixture.history)
            #expect(state.draft.text == "Short?" && state.draft.notice == nil)
            #expect(try fixture.sent().isEmpty && fixture.written() == [fixture.history.id])
            try fixture.release()
        }
    }

    @Test func theRingStaysAsChatsOpen() async throws {
        try await withServer { fixture in
            let state = fixture.state
            let saved = try await count(state)
            state.chats.newChat()
            state.draft.text = "Hello"
            state.sendDraft()
            try await waitFor(state.chats.streaming == nil && state.chats.current?.messages.count == 2)
            let answered = try #require(state.chats.selection)
            let usage = try await count(state)
            #expect(usage != saved)
            state.chats.selection = fixture.history.id
            #expect(state.showsContext && state.contextUsage == saved)
            state.chats.selection = answered
            #expect(state.showsContext && state.contextUsage == usage)
            state.chats.newChat()
            state.draft.text = "Plan a trip"
            #expect(state.showsContext && state.contextUsage == nil)
        }
    }

    private func count(_ state: AppState) async throws -> ContextUsage {
        let request = try #require(state.contextRequest)
        state.chatContext.refresh(request)
        try await waitFor(state.chatContext.usage(for: request) != nil)
        return try #require(state.chatContext.usage(for: request))
    }

    private func withServer(_ test: (ContextFixture) async throws -> Void) async throws {
        let fixture = try ContextFixture()
        fixture.state.server.start("test-model", settings: ServeSettings(values: ["--port": String(fixture.port)]))
        do {
            try await waitFor(fixture.state.server.phase == .ready)
            try await test(fixture)
        } catch {
            await fixture.close()
            throw error
        }
        await fixture.close()
    }

    private func picture(_ name: String, state: AppState, width: CGFloat = 680) async {
        // As in MainView, give the composer a definite width before it measures the text field.
        await Snapshot.save(name, size: CGSize(width: width, height: 360), Offered {
            VStack {
                Spacer(minLength: 0)
                Composer(draft: state.draft).padding(16)
            }
        }.environment(state))
    }
}

private struct Composed: Equatable {
    var text = ""
    var attachments: [Splash.Attachment] = []
    var pictured: Set<UUID> = []
    var notice: String?
}

extension Composed {
    @MainActor init(_ draft: Draft) {
        self.init(text: draft.text, attachments: draft.attachments, pictured: Set(draft.thumbnails.keys), notice: draft.notice)
    }
}

private struct Chats: Equatable {
    var listed: [UUID]
    var open: UUID?
}

extension Chats {
    @MainActor init(_ store: ChatStore) {
        self.init(listed: store.conversations.map(\.id), open: store.selection)
    }
}

@MainActor
private final class ContextFixture {
    let history = Conversation(title: "Saved chat", messages: [ChatMessage(role: .user, text: String(repeating: "h", count: 800)),
                                                              ChatMessage(role: .assistant, text: "Saved answer")])
    let root: URL
    let state: AppState
    let port: Int

    init() throws {
        let runtime = try FakeRuntime("splash-context-flow", launcher: "context_server")
        try JSONEncoder().encode(history).write(to: runtime.chats.appending(path: "\(history.id).json"))
        root = runtime.root
        port = runtime.port
        state = runtime.state()
        state.chats.selection = history.id
    }

    func sent() throws -> [[[String: Any]]] {
        try lines("sent.jsonl").map {
            try #require(JSONSerialization.jsonObject(with: Data($0.utf8)) as? [[String: Any]])
        }
    }

    func counts() throws -> Int {
        try lines("counted.jsonl").count
    }

    /// Has the server hold the next message before it takes or refuses it.
    func hold() throws {
        try? FileManager.default.removeItem(at: root.appending(path: "held"))
        try Data().write(to: root.appending(path: "hold"))
    }

    func held() async throws {
        try await waitFor(FileManager.default.fileExists(atPath: root.appending(path: "held").path), "the server to hold the message")
    }

    func release() throws {
        try FileManager.default.removeItem(at: root.appending(path: "hold"))
    }

    func written() throws -> [UUID] {
        state.chats.flush()
        return try FileManager.default.contentsOfDirectory(at: root.appending(path: "chats"), includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "json" }.compactMap { UUID(uuidString: $0.deletingPathExtension().lastPathComponent) }
    }

    /// The files the attachments' folder holds.
    func attached() throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: state.chats.attachments.path)
    }

    private func lines(_ name: String) throws -> [Substring] {
        let file = root.appending(path: name)
        guard FileManager.default.fileExists(atPath: file.path) else { return [] }
        return try String(contentsOf: file, encoding: .utf8).split(separator: "\n")
    }

    func close() async {
        state.chatContext.refresh(nil)
        state.server.stop()
        let deadline = ContinuousClock.now + .seconds(5)
        while state.server.running && ContinuousClock.now < deadline {
            try? await Task.sleep(for: .milliseconds(20))
        }
        try? FileManager.default.removeItem(at: root)
    }
}
