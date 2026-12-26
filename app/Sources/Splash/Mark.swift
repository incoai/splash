import AppKit
import SwiftUI

/// Splash's mark, as app/AppIcon.icon/Assets/mark.svg draws it; `spread`, 0 to 1, is how far the splash has risen.
struct SplashMark: Shape {
    var spread = 1.0

    var animatableData: Double {
        get { spread }
        set { spread = newValue }
    }

    // On the icon's 1024-point canvas.
    private static let surface = Path { path in
        path.move(to: CGPoint(x: 200, y: 717.2))
        path.addCurve(to: CGPoint(x: 398, y: 717.2), control1: CGPoint(x: 270, y: 699.2), control2: CGPoint(x: 340, y: 699.2))
        path.addCurve(to: CGPoint(x: 606, y: 717.2), control1: CGPoint(x: 444, y: 733.2), control2: CGPoint(x: 560, y: 733.2))
        path.addCurve(to: CGPoint(x: 824, y: 717.2), control1: CGPoint(x: 670, y: 699.2), control2: CGPoint(x: 744, y: 699.2))
    }

    private static let arcs: [(arc: Path, drop: CGPoint, radius: CGFloat)] = [
        (arc(CGPoint(x: 502, y: 711.2), CGPoint(x: 500, y: 593.2), CGPoint(x: 534, y: 471.2), CGPoint(x: 604, y: 399.2)),
         CGPoint(x: 684.3, y: 312.8), 36),
        (arc(CGPoint(x: 516, y: 711.2), CGPoint(x: 544, y: 633.2), CGPoint(x: 606, y: 567.2), CGPoint(x: 700, y: 547.2)),
         CGPoint(x: 805.2, y: 522.6), 30),
        (arc(CGPoint(x: 490, y: 711.2), CGPoint(x: 466, y: 653.2), CGPoint(x: 424, y: 621.2), CGPoint(x: 364, y: 609.2)),
         CGPoint(x: 267.2, y: 588.4), 25),
    ]

    private static let bounds = CGRect(x: 162, y: 276.8, width: 700, height: 490.4)

    private static func arc(_ root: CGPoint, _ control1: CGPoint, _ control2: CGPoint, _ end: CGPoint) -> Path {
        Path { path in
            path.move(to: root)
            path.addCurve(to: end, control1: control1, control2: control2)
        }
    }

    func path(in rect: CGRect) -> Path {
        let stroke = StrokeStyle(lineWidth: 76, lineCap: .round)
        var mark = Self.surface.strokedPath(stroke)
        let drop = min(max((spread - 0.75) / 0.25, 0), 1)
        for (arc, center, radius) in Self.arcs {
            mark = mark.union(arc.trimmedPath(from: 0, to: spread).strokedPath(stroke))
            if drop > 0 {
                let r = radius * drop
                mark = mark.union(Path(ellipseIn: CGRect(x: center.x - r, y: center.y - r, width: 2 * r, height: 2 * r)))
            }
        }
        let bounds = Self.bounds
        let scale = min(rect.width / bounds.width, rect.height / bounds.height)
        return mark.applying(CGAffineTransform(translationX: -bounds.midX, y: -bounds.midY)
            .concatenating(CGAffineTransform(scaleX: scale, y: scale))
            .concatenating(CGAffineTransform(translationX: rect.midX, y: rect.midY)))
    }

    static func menuBarImage(serving: Bool) -> NSImage {
        let image = NSImage(size: NSSize(width: 20, height: 16), flipped: true) { rect in
            NSColor.black.withAlphaComponent(serving ? 1 : 0.45).setFill()
            NSBezierPath(cgPath: SplashMark().path(in: rect.insetBy(dx: 1, dy: 1)).cgPath).fill()
            return true
        }
        image.isTemplate = true
        return image
    }
}

extension ShapeStyle where Self == Color {
    static var splash: Color {
        Color(nsColor: NSColor(name: nil) { appearance in
            appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
                ? NSColor(displayP3Red: 0.345, green: 0.902, blue: 0.878, alpha: 1)
                : NSColor(displayP3Red: 0.055, green: 0.604, blue: 0.588, alpha: 1)
        })
    }
}

enum MarkLook: Equatable {
    case off, loading, on, asleep, failed
}

struct StatusMark: View {
    let look: MarkLook
    let since: Date
    var size: CGFloat = 14
    @State private var shown: MarkLook

    init(look: MarkLook, since: Date, size: CGFloat = 14) {
        self.look = look
        self.since = since
        self.size = size
        _shown = State(initialValue: look)
    }

    var body: some View {
        Group {
            if shown == .failed {
                Image(systemName: "exclamationmark.triangle.fill")
                    .symbolRenderingMode(.multicolor)
                    .font(.system(size: size - 1))
            } else {
                TimelineView(.animation(minimumInterval: 1.0 / 30, paused: shown != .loading || Motion.reduced)) { context in
                    let spread = spread(at: context.date)
                    ZStack {
                        SplashMark(spread: spread)
                            .fill(shown == .off ? HierarchicalShapeStyle.tertiary : .secondary)
                            .opacity(shown == .on || shown == .asleep ? 0 : 1)
                        SplashMark(spread: spread)
                            .fill(.splash)
                            .opacity(shown == .on ? 1 : shown == .asleep ? 0.4 : 0)
                    }
                    .frame(width: size, height: size)
                }
            }
        }
        .frame(width: size + 2, height: size + 2)
        // An animation of its own, so that the mark's place still moves with the views beside it.
        .animation(Motion.glide ?? Motion.quick, value: shown)
        .onChange(of: look) { _, look in shown = look }
        .accessibilityHidden(true)
    }

    private func spread(at date: Date) -> Double {
        if Motion.reduced { return 1 }
        switch shown {
        case .loading:
            let wave = sin(Double.pi * date.timeIntervalSince(since) / 1.6)
            return wave * wave
        case .on, .asleep: return 1
        case .off, .failed: return 0
        }
    }
}
