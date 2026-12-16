import SwiftUI

/// The Guide overlay's HUD: a compact panel with a microphone, a text field, the current request's
/// progress or answer, permission chips when access is missing, and Stop / speak / clear / close
/// controls. It never takes actions itself; it only shows what the model says and draws.
struct GuideView: View {
    @Bindable var session: GuideSession
    @FocusState private var inputFocused: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            header
            if !session.permissions.missing.isEmpty { permissions }
            content
            composer
        }
        .padding(14)
        .frame(width: 640)
        .fixedSize(horizontal: false, vertical: true)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
        .overlay { RoundedRectangle(cornerRadius: 20, style: .continuous).strokeBorder(.separator.opacity(0.8)) }
        .shadow(color: .black.opacity(0.24), radius: 18, y: 7)
        .onExitCommand { session.stop() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            session.refreshPermissions()
        }
        .onChange(of: session.phase) { _, phase in
            AccessibilityNotification.Announcement(phase.phrase).post()
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Guide")
    }

    private var header: some View {
        HStack(spacing: 8) {
            Image(systemName: "viewfinder")
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(Color.splash)
                .accessibilityHidden(true)
            Text("Guide")
                .font(.headline)
            Text(phasePhrase)
                .font(.callout)
                .foregroundStyle(phaseColor)
                .contentTransition(.identity)
            Spacer(minLength: 8)
            if let model = session.modelName {
                Text(model)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .help("Answers come from \(model)")
            } else {
                Text("No model running")
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .help("Start a model in Splash to use Guide")
            }
            Button { session.speaksReplies.toggle() } label: {
                Image(systemName: session.speaksReplies ? "speaker.wave.2.fill" : "speaker.slash.fill")
                    .frame(width: 24, height: 24)
                    .contentShape(.rect)
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
            .help(session.speaksReplies ? "Mute Spoken Replies" : "Speak Replies")
            .accessibilityLabel(session.speaksReplies ? "Mute Spoken Replies" : "Speak Replies")
            if !session.annotations.isEmpty {
                Button { session.clearAnnotations() } label: {
                    Image(systemName: "eraser")
                        .frame(width: 24, height: 24)
                        .contentShape(.rect)
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                .help("Clear Drawings")
                .accessibilityLabel("Clear Drawings")
            }
            Button { session.close() } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 11, weight: .semibold))
                    .frame(width: 24, height: 24)
                    .contentShape(.rect)
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
            .help("Close Guide")
            .accessibilityLabel("Close Guide")
        }
    }

    private var phasePhrase: String {
        if session.phase == .preparing, !session.partialTranscript.isEmpty { return "Transcribing…" }
        return session.phase.phrase
    }

    private var phaseColor: AnyShapeStyle {
        switch session.phase {
        case .failed: AnyShapeStyle(.red)
        case .listening, .thinking: AnyShapeStyle(Color.splash)
        default: AnyShapeStyle(.secondary)
        }
    }

    /// Chips for every permission not yet granted; clicking asks macOS for it, opening its System
    /// Settings pane where macOS won't ask twice.
    private var permissions: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(session.permissions.missing) { kind in
                    Button {
                        Task {
                            await session.requestPermission(kind)
                            if !session.permissions[kind] { session.openSettings(kind) }
                        }
                    } label: {
                        Label(kind.shortTitle, systemImage: "lock.fill")
                            .font(.caption.weight(.medium))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(.quaternary.opacity(0.7), in: Capsule())
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(.secondary)
                    .help("Allow \(kind.title) so Guide can \(kind.purpose)")
                    .accessibilityLabel("Allow \(kind.title)")
                }
            }
        }
    }

    @ViewBuilder private var content: some View {
        if let error = session.errorMessage {
            Label {
                Text(error).font(.callout).foregroundStyle(.secondary)
            } icon: {
                Image(systemName: "exclamationmark.triangle.fill").symbolRenderingMode(.multicolor)
            }
            .transition(.opacity)
        }
        if let reply = session.reply {
            VStack(alignment: .leading, spacing: 4) {
                if !session.question.isEmpty {
                    Text(session.question)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }
                if !reply.answer.isEmpty {
                    Text(reply.answer)
                        .font(.system(size: 15))
                        .foregroundStyle(.primary)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if !reply.annotations.isEmpty {
                    Text(reply.annotations.count == 1 ? "1 drawing on screen" : "\(reply.annotations.count) drawings on screen")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }
        } else if session.phase == .listening || (session.phase == .preparing && !session.partialTranscript.isEmpty) {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: "waveform")
                    .foregroundStyle(Color.splash)
                    .symbolEffect(.variableColor.iterative, options: .repeating)
                    .accessibilityHidden(true)
                Text(session.partialTranscript.isEmpty ? "Listening… click the microphone to finish." : session.partialTranscript)
                    .font(.callout)
                    .foregroundStyle(session.partialTranscript.isEmpty ? AnyShapeStyle(.secondary) : AnyShapeStyle(.primary))
                    .fixedSize(horizontal: false, vertical: true)
            }
        } else if session.phase == .preparing {
            Text("Preparing speech recognition…")
                .font(.callout)
                .foregroundStyle(.secondary)
        } else if session.phase == .thinking {
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text(questionLine.isEmpty ? "Looking at your screen…" : "Looking at your screen for “\(questionLine)”")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }
        }
        if let latency = session.latency, session.reply != nil {
            Text(latency.summary)
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.tertiary)
                .accessibilityLabel("Took \(latency.summary)")
        }
    }

    private var questionLine: String {
        session.question.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var composer: some View {
        HStack(spacing: 8) {
            micButton
            TextField("Ask what’s on screen…", text: $session.question)
                .textFieldStyle(.plain)
                .font(.system(size: 14))
                .focused($inputFocused)
                .onSubmit { session.submitText() }
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                .disabled(session.phase == .thinking || session.phase == .preparing)
                .accessibilityLabel("Question")
            actionButton
        }
    }

    private var micButton: some View {
        let preparing = session.phase == .preparing
        let listening = session.phase == .listening
        return Button {
            Task { await session.toggleListening() }
        } label: {
            Group {
                if preparing {
                    ProgressView().controlSize(.small)
                } else {
                    Image(systemName: listening ? "stop.fill" : "mic.fill")
                        .font(.system(size: listening ? 11 : 14, weight: .semibold))
                }
            }
            .frame(width: 32, height: 32)
            .foregroundStyle(listening ? AnyShapeStyle(.white) : AnyShapeStyle(.secondary))
            .background(listening ? AnyShapeStyle(Color.splash) : AnyShapeStyle(.quaternary.opacity(0.6)), in: Circle())
            .contentShape(.circle)
        }
        .buttonStyle(.plain)
        .disabled(session.phase == .thinking || preparing)
        .help(listening ? "Finish and Ask" : "Ask by Voice")
        .accessibilityLabel(listening ? "Finish and Ask" : "Ask by Voice")
    }

    private var actionButton: some View {
        let busy = session.phase == .thinking || session.phase == .preparing
        let canSend = !questionLine.isEmpty && !busy && session.phase != .listening
        return Button {
            if busy { session.stop() } else { session.submitText() }
        } label: {
            Image(systemName: busy ? "stop.fill" : "arrow.up")
                .font(.system(size: busy ? 11 : 13, weight: .semibold))
                .frame(width: 32, height: 32)
                .foregroundStyle(.white)
                .background(busy || canSend ? AnyShapeStyle(Color.splash) : AnyShapeStyle(.tertiary), in: Circle())
                .contentShape(.circle)
        }
        .buttonStyle(.plain)
        .disabled(!busy && !canSend)
        .help(busy ? "Stop" : "Ask Guide")
        .accessibilityLabel(busy ? "Stop" : "Ask Guide")
    }
}

/// The transparent layer over the captured display: everything the model asked Guide to point at,
/// box, connect with an arrow or note. Drawing only; it ignores the mouse so the user keeps working.
struct GuideAnnotationOverlay: View {
    @Bindable var session: GuideSession

    var body: some View {
        GuideAnnotationCanvas(annotations: session.annotations)
    }
}

struct GuideAnnotationCanvas: View {
    let annotations: [GuideAnnotation]

    var body: some View {
        GeometryReader { geometry in
            Canvas { context, size in
                for annotation in annotations {
                    draw(annotation, in: &context, size: size)
                }
            }
            .frame(width: geometry.size.width, height: geometry.size.height)
        }
        .ignoresSafeArea()
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    private func draw(_ annotation: GuideAnnotation, in context: inout GraphicsContext, size: CGSize) {
        let accent = Color.splash
        let halo = Color.black.opacity(0.55)
        switch annotation {
        case .point(let x, let y, let label):
            let center = GuideAnnotation.point(x, y, in: size)
            let outer = Path(ellipseIn: CGRect(x: center.x - 22, y: center.y - 22, width: 44, height: 44))
            let inner = Path(ellipseIn: CGRect(x: center.x - 14, y: center.y - 14, width: 28, height: 28))
            let dot = Path(ellipseIn: CGRect(x: center.x - 5, y: center.y - 5, width: 10, height: 10))
            context.stroke(outer, with: .color(halo), style: StrokeStyle(lineWidth: 7))
            context.stroke(outer, with: .color(accent), style: StrokeStyle(lineWidth: 3.5))
            context.fill(inner, with: .color(halo.opacity(0.45)))
            context.fill(dot, with: .color(.white))
            if let label { drawLabel(label, near: CGPoint(x: center.x + 28, y: center.y - 24), in: &context, size: size) }
        case .box(let x, let y, let width, let height, let label):
            let rect = GuideAnnotation.rect(x: x, y: y, width: width, height: height, in: size)
            guard rect.width > 0, rect.height > 0 else { return }
            let path = Path(roundedRect: rect, cornerRadius: 9)
            context.fill(path, with: .color(accent.opacity(0.12)))
            context.stroke(path, with: .color(halo), style: StrokeStyle(lineWidth: 7, lineJoin: .round))
            context.stroke(path, with: .color(accent), style: StrokeStyle(lineWidth: 3.5, lineJoin: .round))
            if let label {
                let origin = CGPoint(x: rect.minX, y: rect.minY - 8)
                drawLabel(label, near: origin, anchorAbove: true, in: &context, size: size)
            }
        case .arrow(let x, let y, let toX, let toY, let label):
            let from = GuideAnnotation.point(x, y, in: size)
            let to = GuideAnnotation.point(toX, toY, in: size)
            var path = Path()
            path.move(to: from)
            path.addLine(to: to)
            let angle = atan2(to.y - from.y, to.x - from.x)
            let head = 14.0
            path.move(to: to)
            path.addLine(to: CGPoint(x: to.x - head * cos(angle - .pi / 7), y: to.y - head * sin(angle - .pi / 7)))
            path.move(to: to)
            path.addLine(to: CGPoint(x: to.x - head * cos(angle + .pi / 7), y: to.y - head * sin(angle + .pi / 7)))
            context.stroke(path, with: .color(halo), style: StrokeStyle(lineWidth: 7, lineCap: .round, lineJoin: .round))
            context.stroke(path, with: .color(accent), style: StrokeStyle(lineWidth: 3.5, lineCap: .round, lineJoin: .round))
            if let label {
                drawLabel(label, near: CGPoint(x: (from.x + to.x) / 2, y: (from.y + to.y) / 2 - 10),
                          anchorAbove: true, in: &context, size: size)
            }
        case .note(let x, let y, let text):
            let point = GuideAnnotation.point(x, y, in: size)
            let dot = Path(ellipseIn: CGRect(x: point.x - 4, y: point.y - 4, width: 8, height: 8))
            context.fill(dot, with: .color(accent))
            drawLabel(text, near: CGPoint(x: point.x + 10, y: point.y - 8), in: &context, size: size)
        }
    }

    /// A dark rounded label with white text, placed near `point` and kept inside the display. With
    /// `anchorAbove`, the point is the label's bottom-left corner; otherwise it is near its top-left.
    private func drawLabel(_ text: String, near point: CGPoint, anchorAbove: Bool = false,
                           in context: inout GraphicsContext, size: CGSize) {
        let resolved = context.resolve(
            Text(text.prefix(160)).font(.system(size: 13, weight: .semibold)).foregroundStyle(Color.white))
        let available = CGSize(width: max(80, min(size.width - 24, 300)), height: 120)
        let measured = resolved.measure(in: available)
        let width = measured.width + 16, height = measured.height + 10
        var origin = CGPoint(x: point.x, y: anchorAbove ? point.y - height : point.y)
        origin.x = min(max(origin.x, 10), max(10, size.width - width - 10))
        origin.y = min(max(origin.y, 10), max(10, size.height - height - 10))
        let rect = CGRect(origin: origin, size: CGSize(width: width, height: height))
        let shape = Path(roundedRect: rect, cornerRadius: 8)
        context.fill(shape, with: .color(Color(red: 0.05, green: 0.08, blue: 0.11).opacity(0.92)))
        context.stroke(shape, with: .color(.white.opacity(0.2)), lineWidth: 1)
        context.draw(resolved, at: CGPoint(x: rect.midX, y: rect.midY), anchor: .center)
    }
}
