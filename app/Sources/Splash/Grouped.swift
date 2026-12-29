import SwiftUI

/// The measures of a page of grouped cards, as a grouped `Form` keeps them.
enum Grouped {
    static let margin: CGFloat = 20
    static let spacing: CGFloat = 20
    static let inset: CGFloat = 10
    static let rowPadding: CGFloat = 10
    /// The height of a row's control; a taller one reaches into the row's padding.
    static let line: CGFloat = 20
    static let corner: CGFloat = 11
}

/// A grouped form's cards, laid out whole: a form estimates the rows it has not built, so its content jumps as it scrolls.
struct GroupedPage<Content: View>: View {
    let column: CGFloat
    @ViewBuilder let content: Content

    @Environment(AppState.self) private var state

    var body: some View {
        AppKitScroll {
            VStack(alignment: .leading, spacing: Grouped.spacing) { content }
                .padding(Grouped.margin)
                .frame(maxWidth: column)
                .labeledContentStyle(GroupedLabeledContent())
                .toggleStyle(GroupedSwitch())
                .environment(state)
        }
        .toolbarLine()
    }
}

/// Draws nothing where its header, rows and footer are all empty.
struct GroupedSection<Content: View, Header: View, Footer: View>: View {
    @ViewBuilder let content: Content
    @ViewBuilder let header: Header
    @ViewBuilder let footer: Footer

    init(@ViewBuilder content: () -> Content, @ViewBuilder header: () -> Header, @ViewBuilder footer: () -> Footer) {
        self.content = content()
        self.header = header()
        self.footer = footer()
    }

    var body: some View {
        Group(subviews: content) { rows in
            Group(subviews: header) { headers in
                Group(subviews: footer) { footers in
                    // Its parts come and go as its rows do (`Motion.comingAndGoing`).
                    if !rows.isEmpty || !headers.isEmpty || !footers.isEmpty {
                        VStack(alignment: .leading, spacing: 0) {
                            if !headers.isEmpty {
                                VStack(alignment: .leading, spacing: 0) { ForEach(headers) { $0 } }
                                    .padding(.horizontal, Grouped.inset)
                                    .padding(.bottom, Grouped.inset)
                                    .transition(Motion.comingAndGoing)
                            }
                            if !rows.isEmpty {
                                card(rows)
                                    .transition(Motion.comingAndGoing)
                            }
                            if !footers.isEmpty {
                                VStack(alignment: .leading, spacing: 0) { ForEach(footers) { $0 } }
                                    .font(.subheadline)
                                    .foregroundStyle(.secondary)
                                    .padding(.horizontal, Grouped.inset)
                                    .padding(.vertical, Grouped.inset)
                                    .transition(Motion.comingAndGoing)
                            }
                        }
                        .transition(Motion.comingAndGoing)
                    }
                }
            }
        }
    }

    private func card(_ rows: SubviewsCollection) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(rows) { row in
                Group {
                    row
                        .padding(.horizontal, Grouped.inset)
                        .padding(.vertical, Grouped.rowPadding)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    if row.id != rows.last?.id {
                        Rectangle()
                            .fill(.quaternary.opacity(0.5))
                            .frame(height: 1)
                            .padding(.horizontal, Grouped.inset)
                    }
                }
                .transition(Motion.comingAndGoing)
            }
        }
        .background(Color(nsColor: .quaternarySystemFill), in: .rect(cornerRadius: Grouped.corner))
    }
}

extension GroupedSection where Footer == EmptyView {
    init(@ViewBuilder content: () -> Content, @ViewBuilder header: () -> Header) {
        self.init(content: content, header: header) { EmptyView() }
    }
}

extension GroupedSection where Header == EmptyView, Footer == EmptyView {
    init(@ViewBuilder content: () -> Content) {
        self.init(content: content, header: { EmptyView() }) { EmptyView() }
    }
}

/// The label at the row's start, the control at its end, on one first baseline.
struct GroupedLabeledContent: LabeledContentStyle {
    func makeBody(configuration: Configuration) -> some View {
        HStack(alignment: .firstTextBaseline) {
            configuration.label
            Spacer(minLength: 16)
            // `geometryGroup`: a button's title redrawn mid-animation would leave its bezel.
            configuration.content.frame(height: Grouped.line).geometryGroup()
        }
    }
}

struct GroupedSwitch: ToggleStyle {
    func makeBody(configuration: Configuration) -> some View {
        HStack {
            configuration.label
            Spacer(minLength: 16)
            Toggle("", isOn: configuration.$isOn)
                .labelsHidden()
                .toggleStyle(.switch)
                .controlSize(.mini)
                // A fixed height: a new AppKit switch reports a wrong one in its first frame.
                .frame(height: Grouped.line)
        }
        .accessibilityRepresentation { Toggle(isOn: configuration.$isOn) { configuration.label } }
    }
}
