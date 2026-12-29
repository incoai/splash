import AppKit
import PDFKit
import SwiftUI
import UniformTypeIdentifiers

/// The unsent message of each chat, kept on disk (`ChatStore.drafts`); the composer shows the open chat's.
@MainActor @Observable
final class Draft {
    private struct Kept {
        /// Follows the draft as it moves between chats (`carry`), for attachments that finish later.
        let id = UUID()
        var text = ""
        var attachments: [Attachment] = []
        var thumbnails: [UUID: NSImage] = [:]
        var attaching = 0
        var notice: String?

        var isEmpty: Bool { text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && attachments.isEmpty && attaching == 0 }
    }

    private struct Saved: Codable, Equatable {
        var text: String
        var attachments: [Attachment]
    }

    /// By conversation, nil for a new chat.
    private var drafts: [UUID?: Kept] = [:] { didSet { saveSoon() } }
    private let kept: URL
    @ObservationIgnored private var saved: [String: Saved] = [:]
    @ObservationIgnored private var saving: Task<Void, Never>?
    private let chat: @MainActor () -> UUID?

    var text: String {
        get { drafts[chat()]?.text ?? "" }
        set {
            guard newValue != text else { return }
            drafts[chat(), default: Kept()].text = newValue
            drafts[chat()]?.notice = nil
        }
    }
    var attachments: [Attachment] { drafts[chat()]?.attachments ?? [] }
    var thumbnails: [UUID: NSImage] { drafts[chat()]?.thumbnails ?? [:] }
    /// Images still being encoded, which join `attachments` later.
    var attaching: Int { drafts[chat()]?.attaching ?? 0 }
    /// The next attachment waits for this one, to keep their order.
    private var lastAttachment: Task<Void, Never>?
    /// The composer's text view while it shows.
    @ObservationIgnored weak var field: NSTextView?
    /// Shown over the message until the draft changes or its message is taken.
    var notice: String? { drafts[chat()]?.notice }
    let files: URL

    init(files: URL, kept: URL, chat: @escaping @MainActor () -> UUID?) {
        self.files = files
        self.kept = kept
        self.chat = chat
        guard let data = try? Data(contentsOf: kept),
              let saved = try? PropertyListDecoder().decode([String: Saved].self, from: data)
        else { return }
        self.saved = saved
        for (key, draft) in saved {
            let chat = UUID(uuidString: key)
            var restored = Kept()
            restored.text = draft.text
            restored.attachments = draft.attachments
            for attachment in draft.attachments where attachment.kind == .image {
                restored.thumbnails[attachment.id] = NSImage(contentsOf: files.appending(path: attachment.file))
            }
            drafts[chat] = restored
        }
    }

    private static func key(_ chat: UUID?) -> String { chat?.uuidString ?? "new" }

    var chats: Set<UUID> { Set(drafts.keys.compactMap { $0 }) }

    var attachmentFiles: Set<String> { Set(drafts.values.flatMap { $0.attachments.map(\.file) }) }

    /// Writes the drafts 1 s after the last change.
    private func saveSoon() {
        saving?.cancel()
        saving = Task { [weak self] in
            do { try await Task.sleep(for: .seconds(1)) } catch { return }
            self?.save()
        }
    }

    func save() {
        saving?.cancel()
        saving = nil
        var now: [String: Saved] = [:]
        for (chat, draft) in drafts
        where !draft.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !draft.attachments.isEmpty {
            now[Self.key(chat)] = Saved(text: draft.text, attachments: draft.attachments)
        }
        guard now != saved, let data = try? PropertyListEncoder().encode(now) else { return }
        try? FileManager.default.createDirectory(at: kept.deletingLastPathComponent(), withIntermediateDirectories: true)
        if (try? data.write(to: kept, options: .atomic)) != nil { saved = now }
    }

    var isEmpty: Bool { text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && attachments.isEmpty }

    /// Gives the composer the keyboard.
    func focus() { field?.takeKeyboard() }

    /// At most 2048 pixels on the long side, as the server takes about four million; PNG with transparency, else JPEG.
    func attach(_ images: [NSImage], unreadable: Int = 0) {
        let sources = images.compactMap { $0.cgImage(forProposedRect: nil, context: nil, hints: nil) }
        let missed = images.count - sources.count + unreadable
        guard !sources.isEmpty else {
            if missed > 0 { drafts[chat(), default: Kept()].notice = Self.unattached(missed) }
            return
        }
        let draft = startAttaching(sources.count)
        let files = files
        let encoding = Task.detached(priority: .userInitiated) {
            sources.compactMap { source in Self.encoded(source).flatMap { Self.kept($0, in: files) } }
        }
        let previous = lastAttachment
        lastAttachment = Task {
            await previous?.value
            let encoded = await encoding.value
            update(draft) { draft in
                for (attachment, data) in encoded {
                    draft.attachments.append(attachment)
                    draft.thumbnails[attachment.id] = NSImage(data: data)
                }
                draft.attaching -= sources.count
                let failed = missed + sources.count - encoded.count
                if failed > 0 { draft.notice = Self.unattached(failed) }
            }
        }
    }

    private static func unattached(_ failed: Int) -> String {
        failed == 1 ? "An image couldn’t be attached" : "\(failed) images couldn’t be attached"
    }

    /// A PDF that PDFKit can't open still attaches: the server says why.
    func attach(pdfs urls: [URL]) {
        guard !urls.isEmpty else { return }
        let draft = startAttaching(urls.count)
        let files = files
        let reading = Task.detached(priority: .userInitiated) { urls.map { ($0, Self.keptPDF($0, in: files)) } }
        let previous = lastAttachment
        lastAttachment = Task {
            await previous?.value
            let read = await reading.value
            update(draft) { draft in
                draft.attachments += read.compactMap(\.1)
                draft.attaching -= urls.count
                let failed = read.filter { $0.1 == nil }.map { $0.0.lastPathComponent }
                if let first = failed.first {
                    draft.notice = failed.count == 1 ? "“\(first)” couldn’t be read" : "\(failed.count) PDFs couldn’t be read"
                }
            }
        }
    }

    /// Returns the draft's ID, for `update` to find it once the attachments are kept.
    private func startAttaching(_ count: Int) -> UUID {
        var draft = drafts[chat()] ?? Kept()
        draft.attaching += count
        drafts[chat()] = draft
        return draft.id
    }

    /// Changes draft `id` in whichever chat it is now; nothing where it is gone.
    private func update(_ id: UUID, _ change: (inout Kept) -> Void) {
        guard let found = drafts.first(where: { $0.value.id == id }) else { return }
        change(&drafts[found.key]!)
    }

    nonisolated private static func keptPDF(_ url: URL, in files: URL) -> Attachment? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        let attachment = Attachment(kind: .pdf, type: "application/pdf", bytes: data.count, name: url.lastPathComponent,
                                    pages: PDFDocument(data: data)?.pageCount)
        return attachment.write(data, in: files) ? attachment : nil
    }

    func remove(at index: Int) {
        let chat = chat()
        guard let attachment = drafts[chat]?.attachments.remove(at: index) else { return }
        drafts[chat]?.thumbnails[attachment.id] = nil
        drafts[chat]?.notice = nil
        delete([attachment])
    }

    private func delete(_ attachments: [Attachment]) {
        let gone = attachments.map { files.appending(path: $0.file) }
        Task.detached { gone.forEach { try? FileManager.default.removeItem(at: $0) } }
    }

    var message: (text: String, attachments: [Attachment]) {
        (text.trimmingCharacters(in: .whitespacesAndNewlines), attachments)
    }

    /// Empties `chat`'s draft; the attachments' files are its conversation's from then on.
    func take(from chat: UUID?) {
        drafts[chat] = nil
    }

    /// Moves `chat`'s draft to the new chat, unless that holds one of its own.
    func carry(from chat: UUID?) {
        guard let chat, var draft = drafts[chat], drafts[nil].map(\.isEmpty) ?? true else { return }
        draft.notice = nil
        drafts[chat] = nil
        drafts[nil] = draft
    }

    /// Deletes their files too; those still being encoded go at the next launch (`ChatStore.adoptFiles`).
    func forget(_ chats: Set<UUID>) {
        for chat in chats { delete(drafts.removeValue(forKey: chat)?.attachments ?? []) }
    }

    /// Puts what a failed request gives back before what was typed and attached since.
    func restore(_ refused: ChatStore.Refused) {
        var draft = drafts[refused.conversation] ?? Kept()
        if !refused.text.isEmpty {
            draft.text = draft.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? refused.text : "\(refused.text)\n\n\(draft.text)"
        }
        draft.attachments.insert(contentsOf: refused.attachments, at: 0)
        for attachment in refused.attachments where attachment.kind == .image {
            draft.thumbnails[attachment.id] = NSImage(contentsOf: files.appending(path: attachment.file))
        }
        draft.notice = refused.reason
        drafts[refused.conversation] = draft
        focus()
    }

    nonisolated private static func kept(_ data: Data, in files: URL) -> (Attachment, Data)? {
        let attachment = Attachment.image(data)
        return attachment.write(data, in: files) ? (attachment, data) : nil
    }

    nonisolated private static func encoded(_ source: CGImage) -> Data? {
        let scale = min(1, 2048 / Double(max(source.width, source.height)))
        let width = Int(Double(source.width) * scale), height = Int(Double(source.height) * scale)
        guard let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height,
                                            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0),
              let context = NSGraphicsContext(bitmapImageRep: bitmap)
        else { return nil }
        context.cgContext.interpolationQuality = .high
        context.cgContext.draw(source, in: CGRect(x: 0, y: 0, width: width, height: height))
        let opaque = source.alphaInfo == .none || source.alphaInfo == .noneSkipFirst || source.alphaInfo == .noneSkipLast
        return opaque
            ? bitmap.representation(using: .jpeg, properties: [.compressionFactor: 0.9])
            : bitmap.representation(using: .png, properties: [:])
    }
}

/// The open chat's draft and its controls. A new chat's first message stays, unchangeable, until the server has taken it.
struct Composer: View {
    @Environment(AppState.self) private var state
    @Environment(\.colorScheme) private var colorScheme
    @Bindable var draft: Draft
    @State private var picking = false

    var body: some View {
        let images = state.server.acceptsImages
        let held = state.chats.sendingFirstMessage
        VStack(alignment: .leading, spacing: 10) {
            if let notice {
                Label {
                    Text(notice).foregroundStyle(.secondary)
                } icon: {
                    Image(systemName: "exclamationmark.triangle.fill").symbolRenderingMode(.multicolor)
                }
                .font(.system(size: 12))
            }
            if !draft.attachments.isEmpty {
                Attachments(draft: draft, held: held)
            }
            ComposerField(text: $draft.text, chat: state.chats.selection, shows: { draft.field = $0 }, held: held,
                          placeholder: "Message Splash", submit: state.sendDraft, cancel: stop, acceptsImages: images && !held,
                          attach: { draft.attach($0, unreadable: $1) }, attachPDFs: { draft.attach(pdfs: $0) })
                .alignmentGuide(.composerPlain) { $0[.top] - Self.inset }
            HStack(spacing: 6) {
                if images {
                    Button { if !held { picking = true } } label: { Image(systemName: "plus") }
                        .foregroundStyle(.secondary)
                        .help("Attach Images or PDFs")
                        .accessibilityLabel("Attach Images or PDFs")
                        .transition(Motion.comingAndGoing)
                }
                EngineSlot()
                Spacer(minLength: 12)
                if state.showsContext {
                    ContextRing(usage: state.contextUsage)
                        .transition(Motion.comingAndGoing)
                }
                EffortMenu()
                Button { if streaming { state.chats.stop() } else { state.sendDraft() } } label: {
                    Image(systemName: streaming ? "stop.fill" : "arrow.up")
                        .font(.system(size: streaming ? 10 : 13, weight: streaming ? .bold : .semibold))
                        .contentTransition(.symbolEffect(.replace))
                }
                .buttonStyle(InkCircle())
                .disabled(!streaming && !state.canSendDraft)
                .keyboardShortcut(streaming ? KeyboardShortcut(".", modifiers: .command) : nil)
                .help(streaming ? "Stop" : help)
                .accessibilityLabel(streaming ? "Stop" : "Send")
            }
            .buttonStyle(.hover)
            // Puts the first control's glyph on the text's edge.
            .padding(.leading, -6)
            .animation(Motion.settle, value: state.showsContext)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, Self.inset)
        .background(colorScheme == .dark ? AnyShapeStyle(.fill.tertiary) : AnyShapeStyle(.background),
                    in: .rect(cornerRadius: 22))
        .overlay { RoundedRectangle(cornerRadius: 22).strokeBorder(.separator) }
        .shadow(color: .black.opacity(0.06), radius: 14, y: 4)
        .alignmentGuide(.composerTop) { $0[.top] }
        // Contents and height change at once, whatever else animates.
        .transaction(value: Contents(text: draft.text, attachments: draft.attachments.map(\.id), notice: notice)) {
            $0.animation = nil
        }
        .fileImporter(isPresented: $picking, allowedContentTypes: [.image, .pdf], allowsMultipleSelection: true) { result in
            let urls = (try? result.get()) ?? []
            let pdfs = urls.filter { UTType(filenameExtension: $0.pathExtension)?.conforms(to: .pdf) == true }
            let files = urls.filter { !pdfs.contains($0) }
            let images = files.compactMap(NSImage.init(contentsOf:))
            draft.attach(images, unreadable: files.count - images.count)
            draft.attach(pdfs: pdfs)
        }
        .onChange(of: state.contextRequest, initial: true) { _, request in
            state.chatContext.refresh(request)
        }
    }

    /// Nonisolated: SwiftUI may compute the alignment guide off the main actor.
    private nonisolated static let inset: CGFloat = 12

    private struct Contents: Equatable {
        let text: String
        let attachments: [UUID]
        let notice: String?
    }

    private var streaming: Bool { state.chats.answering }

    /// The draft's, else that the open chat isn't on disk.
    private var notice: String? {
        let unsaved = state.chats.selection.map(state.chats.unsaved.contains) == true
        return draft.notice ?? (unsaved ? "This chat isn’t saved: the disk is full or can’t be written" : nil)
    }

    private var help: String {
        if !state.server.answers { return "Available once a model is running" }
        if draft.attaching > 0 { return "Reading the attachments…" }
        if let streaming = state.chats.streaming, streaming != state.chats.selection {
            let title = state.chats.conversations.first { $0.id == streaming }?.title ?? ""
            return title.isEmpty ? "Wait for the reply in another chat" : "Wait for the reply in “\(title)”"
        }
        if let problem = state.attachmentProblem { return problem }
        if let note = state.overflow?.note { return note }
        return "Send"
    }

    private func stop() {
        if streaming { state.chats.stop() }
    }
}

/// How much context the next prompt takes: orange once it leaves less than the reply allowance, red once it does not fit.
private struct ContextRing: View {
    let usage: ContextUsage?

    var body: some View {
        Ring(fraction: usage?.fraction ?? 0, tint: tint, size: 14)
            .padding(5)
            .contentShape(.rect)
            .animation(Motion.settle, value: usage)
            .help(usage?.explanation ?? "")
            .accessibilityElement()
            .accessibilityLabel("Context")
            .accessibilityValue(usage?.explanation ?? "")
    }

    private var tint: AnyShapeStyle {
        switch usage?.level ?? .normal {
        case .normal: AnyShapeStyle(.secondary)
        case .tight: AnyShapeStyle(.orange)
        case .full: AnyShapeStyle(.red)
        }
    }
}

/// A ring that `fraction`, from 0 to 1, fills clockwise from the top.
struct Ring<Tint: ShapeStyle>: View {
    let fraction: Double
    let tint: Tint
    let size: CGFloat

    var body: some View {
        ZStack {
            Circle().stroke(.quaternary, lineWidth: 2)
            Circle()
                .trim(from: 0, to: fraction)
                .stroke(tint, style: StrokeStyle(lineWidth: 2, lineCap: .round))
                .rotationEffect(.degrees(-90))
        }
        .frame(width: size, height: size)
    }
}

private struct InkCircle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .foregroundStyle(.background)
            .frame(width: 28, height: 28)
            .background(isEnabled ? AnyShapeStyle(Color.splash) : AnyShapeStyle(.tertiary), in: .circle)
            .opacity(configuration.isPressed ? 0.7 : 1)
    }
}

/// The model the server runs, or why nothing answers; opens the menu of installed models.
private struct EngineSlot: View {
    @Environment(AppState.self) private var state

    var body: some View {
        let server = state.server
        let name = server.model.map(state.displayName(of:)) ?? ""
        let words = switch server.phase {
        case .ready where !server.recovering: name
        case .stopped: state.installed.isEmpty ? "No model on this Mac" : "No model running"
        default: state.status
        }
        let mark = StatusMark(look: state.serverStatus.look, since: server.since, size: 12)
        if !state.installed.contains(where: { state.canStart($0.id) }) {
            Button { state.section = .server } label: {
                HStack(spacing: 6) {
                    mark
                    Text(words).foregroundStyle(.secondary).contentTransition(.identity)
                    Text("Open Server").foregroundStyle(.tint)
                }
                .font(.callout)
                .lineLimit(1)
            }
            .help("Open Server (⌘1)")
        } else {
            let models = state.installed.map { model in
                PopupItem(id: model.id, title: state.displayName(of: model.id), disabled: !state.canStart(model.id))
            }
            PopupMenu(header: "Model", items: models + [PopupItem(id: "", title: "Manage Models…", separated: true)],
                      chosen: state.checkedModel, above: true) { choice in
                if choice.isEmpty { state.section = .server } else { state.choose(choice) }
            } label: {
                HStack(spacing: 6) {
                    mark
                    Text(words).foregroundStyle(.secondary).contentTransition(.identity)
                    MenuChevron()
                }
                .font(.callout)
                .lineLimit(1)
                .truncationMode(.tail)
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                // The words change at once and the slot moves whole; limited to `words`, so that the mark keeps its animation.
                .transaction(value: words) { $0.animation = nil }
                .geometryGroup()
            }
            .help("Start or Switch Models")
            .accessibilityLabel("Model")
            .accessibilityValue(words)
        }
    }
}

/// The model's thinking efforts; hidden for a model that decides itself.
private struct EffortMenu: View {
    @Environment(AppState.self) private var state

    var body: some View {
        if state.server.phase == .ready, let reasoning = state.server.reasoning, reasoning.thinks != nil {
            let initial = reasoning.initial ?? ""
            let choices = (initial.isEmpty ? [(value: "", title: "Default")] : []) + reasoning.levels
            let chosen = state.effort.isEmpty ? initial : reasoning.level(state.effort)
            let title = choices.first { $0.value == chosen }?.title ?? ModelReasoning.title(chosen)
            PopupMenu(header: "Thinking", items: choices.map { effort, title in
                PopupItem(id: effort, title: title, badge: effort == initial && !effort.isEmpty ? "Default" : nil)
            }, chosen: chosen, above: true) { choice in
                state.effort = choice == initial ? "" : choice
            } label: {
                HStack(spacing: 4) {
                    Text(title)
                    MenuChevron()
                }
                .font(.callout)
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
            }
            .fixedSize()
            .transition(Motion.comingAndGoing)
            .help("How much the model thinks before it answers")
            .accessibilityLabel("Thinking")
            .accessibilityValue(title)
        }
    }
}

/// A draft's attachments, each with a button to remove it unless the message is held.
private struct Attachments: View {
    @Environment(AppState.self) private var state
    let draft: Draft
    let held: Bool

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(Array(draft.attachments.enumerated()), id: \.element.id) { index, attachment in
                    ZStack(alignment: .topTrailing) {
                        Group {
                            if attachment.kind == .pdf {
                                document(attachment)
                            } else if let image = draft.thumbnails[attachment.id] {
                                Image(nsImage: image)
                                    .resizable()
                                    .scaledToFill()
                                    .frame(width: 56, height: 56)
                            }
                        }
                        .clipShape(.rect(cornerRadius: 10))
                        .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(.separator) }
                        Button { if !held { draft.remove(at: index) } } label: {
                            Image(systemName: "xmark.circle.fill")
                                .symbolRenderingMode(.palette)
                                .foregroundStyle(.white, .black.opacity(0.6))
                        }
                        .buttonStyle(.borderless)
                        .offset(x: 6, y: -6)
                        .accessibilityLabel(attachment.kind == .pdf ? "Remove PDF" : "Remove Image")
                    }
                }
            }
            .padding(.top, 6)
            .padding(.trailing, 6)
        }
    }
}

extension Attachments {
    /// Red where the model's limits leave the PDF out.
    private func document(_ attachment: Attachment) -> some View {
        let over = AppState.attachmentProblem([attachment], vision: true, limits: state.server.limits) != nil
        return HStack(spacing: 8) {
            Image(systemName: "doc.text").font(.system(size: 22, weight: .light)).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 2) {
                Text(attachment.name ?? "PDF").font(.callout).lineLimit(1).truncationMode(.middle)
                Text(attachment.details)
                    .font(.caption)
                    .foregroundStyle(over ? AnyShapeStyle(.red) : AnyShapeStyle(.secondary))
            }
        }
        .padding(.horizontal, 10)
        .frame(maxWidth: 200, minHeight: 56, maxHeight: 56, alignment: .leading)
        .background(.quaternary.opacity(0.5))
    }
}

/// Return sends, Shift-Return starts a new line and Escape stops the reply; grows from one line to 220 points.
private struct ComposerField: NSViewRepresentable {
    @Binding var text: String
    /// The chat whose draft `text` is, nil for a new one.
    let chat: UUID?
    let shows: (NSTextView) -> Void
    /// Whether `text` is read-only as sent; the field keeps the keyboard for Escape.
    let held: Bool
    let placeholder: String
    let submit: () -> Void
    let cancel: () -> Void
    let acceptsImages: Bool
    /// The images, and how many of those chosen could not be read.
    let attach: ([NSImage], Int) -> Void
    let attachPDFs: ([URL]) -> Void

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView scroll: NSScrollView, context: Context) -> CGSize? {
        guard let view = scroll.documentView as? NSTextView, let container = view.textContainer,
              let layout = view.layoutManager else { return nil }
        layout.ensureLayout(for: container)
        let height = layout.usedRect(for: container).height + view.textContainerInset.height * 2
        let width = proposal.width.flatMap { $0.isFinite ? $0 : nil } ?? scroll.frame.width
        return CGSize(width: width, height: min(max(height, 22), 220))
    }

    func makeNSView(context: Context) -> NSScrollView {
        // TextKit 1: the height is measured with its layout manager.
        let view = MessageTextView(usingTextLayoutManager: false)
        view.delegate = context.coordinator
        view.coordinator = context.coordinator
        view.placeholder = placeholder
        view.font = .systemFont(ofSize: 15)
        view.textColor = .labelColor
        view.drawsBackground = false
        view.isRichText = false
        view.allowsUndo = true
        view.isAutomaticQuoteSubstitutionEnabled = false
        view.isAutomaticDashSubstitutionEnabled = false
        view.isAutomaticTextReplacementEnabled = false
        view.isContinuousSpellCheckingEnabled = true
        view.textContainerInset = NSSize(width: 0, height: 2)
        let paragraph = NSMutableParagraphStyle()
        paragraph.lineSpacing = 3
        view.defaultParagraphStyle = paragraph
        view.typingAttributes[.paragraphStyle] = paragraph
        view.textContainer?.lineFragmentPadding = 0
        view.isVerticallyResizable = true
        view.autoresizingMask = [.width]
        view.registerForDraggedTypes([.fileURL, .png, .tiff])
        let scroll = NSScrollView()
        scroll.drawsBackground = false
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.documentView = view
        shows(view)
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        context.coordinator.field = self
        guard let view = scroll.documentView as? MessageTextView else { return }
        // Only changes made elsewhere, to keep what the input method composes; another chat's draft always, to reset undo.
        if text != context.coordinator.published || chat != context.coordinator.chat {
            context.coordinator.published = text
            context.coordinator.chat = chat
            view.string = text
            context.coordinator.undo.removeAllActions()
        }
    }

    @MainActor
    final class Coordinator: NSObject, NSTextViewDelegate {
        var field: ComposerField
        /// The text the view and the draft last agreed on, and its chat.
        var published = ""
        var chat: UUID?
        let undo = UndoManager()

        init(_ field: ComposerField) {
            self.field = field
        }

        func undoManager(for view: NSTextView) -> UndoManager? { undo }

        func textDidChange(_ notification: Notification) {
            guard let view = notification.object as? NSTextView else { return }
            published = view.string
            field.text = view.string
        }

        func textView(_ view: NSTextView, shouldChangeTextIn range: NSRange, replacementString: String?) -> Bool {
            !field.held
        }

        func textView(_ view: NSTextView, doCommandBy selector: Selector) -> Bool {
            switch selector {
            case #selector(NSResponder.insertNewline(_:)):
                if NSApp.currentEvent?.modifierFlags.contains(.shift) == true {
                    view.insertNewlineIgnoringFieldEditor(nil)
                } else {
                    field.submit()
                }
                return true
            case #selector(NSResponder.cancelOperation(_:)):
                // Always handled, or the text view would open its completions.
                field.cancel()
                return true
            default:
                return false
            }
        }
    }
}

private final class MessageTextView: NSTextView {
    weak var coordinator: ComposerField.Coordinator?
    var placeholder = ""

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        guard string.isEmpty else { return }
        let attributes: [NSAttributedString.Key: Any] = [.font: font ?? .systemFont(ofSize: 15),
                                                         .foregroundColor: NSColor.placeholderTextColor]
        placeholder.draw(at: NSPoint(x: textContainerInset.width, y: textContainerInset.height), withAttributes: attributes)
    }

    override func didChangeText() {
        super.didChangeText()
        needsDisplay = true
    }

    // Asks for the new height in the same layout pass, before the text would scroll.
    override func setFrameSize(_ size: NSSize) {
        let height = frame.height
        super.setFrameSize(size)
        if frame.height != height { enclosingScrollView?.invalidateIntrinsicContentSize() }
    }

    // A plain-text view turns Paste off for a clipboard of image data alone.
    override func validateUserInterfaceItem(_ item: any NSValidatedUserInterfaceItem) -> Bool {
        if item.action == #selector(paste(_:)), holdsAttachments(.general) { return true }
        return super.validateUserInterfaceItem(item)
    }

    override func paste(_ sender: Any?) {
        if attach(from: .general) { return }
        pasteAsPlainText(sender)
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        holdsAttachments(sender.draggingPasteboard) ? .copy : super.draggingEntered(sender)
    }

    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation {
        holdsAttachments(sender.draggingPasteboard) ? .copy : super.draggingUpdated(sender)
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        attach(from: sender.draggingPasteboard) || super.performDragOperation(sender)
    }

    /// False when `pasteboard` holds nothing to attach.
    private func attach(from pasteboard: NSPasteboard) -> Bool {
        guard holdsAttachments(pasteboard) else { return false }
        let pdfs = (pasteboard.readObjects(forClasses: [NSURL.self], options: Self.pdfFiles) as? [URL]) ?? []
        // A file comes with a picture of itself, which is no image to attach.
        let files = pasteboard.canReadObject(forClasses: [NSURL.self], options: Self.files)
            ? (pasteboard.readObjects(forClasses: [NSURL.self], options: Self.imageFiles) as? [URL]) ?? []
            : nil
        let images = files?.compactMap(NSImage.init(contentsOf:)) ?? (pasteboard.readObjects(forClasses: [NSImage.self]) as? [NSImage]) ?? []
        let unreadable = (files?.count ?? images.count) - images.count
        guard !images.isEmpty || !pdfs.isEmpty || unreadable > 0 else { return false }
        if !images.isEmpty || unreadable > 0 { coordinator?.field.attach(images, unreadable) }
        if !pdfs.isEmpty { coordinator?.field.attachPDFs(pdfs) }
        return true
    }

    /// Images count only without text, as copied rich text carries a picture of itself. Every move of a drag asks.
    private func holdsAttachments(_ pasteboard: NSPasteboard) -> Bool {
        guard coordinator?.field.acceptsImages == true else { return false }
        if pasteboard.canReadObject(forClasses: [NSURL.self], options: Self.files) { return true }
        return pasteboard.string(forType: .string) == nil && pasteboard.canReadObject(forClasses: [NSImage.self])
    }

    private static let imageFiles: [NSPasteboard.ReadingOptionKey: Any] = [.urlReadingContentsConformToTypes: [UTType.image.identifier]]
    private static let pdfFiles: [NSPasteboard.ReadingOptionKey: Any] = [.urlReadingContentsConformToTypes: [UTType.pdf.identifier]]
    private static let files: [NSPasteboard.ReadingOptionKey: Any] =
        [.urlReadingContentsConformToTypes: [UTType.image.identifier, UTType.pdf.identifier]]
}
