import AppKit
import SwiftUI

/// The Server screen's Cooling card: one fan mode for every start, and what the fans are doing
/// now. It follows MTPLX's single segmented control rather than putting fan settings in a separate
/// window, so the choice sits beside the model it cools.
struct CoolingSection: View {
    @Environment(AppState.self) private var state
    @State private var fans: [FanReading] = []
    @State private var showSpinner = false

    var body: some View {
        GroupedSection {
            LabeledContent {
                HStack(spacing: 8) {
                    // The slot stays whether the spinner shows, so a change never shifts the
                    // segments; a fast local command does not flash it.
                    ZStack {
                        if showSpinner {
                            ProgressView()
                                .controlSize(.small)
                                .scaleEffect(0.72)
                        }
                    }
                    .frame(width: 16, height: 16)
                    .accessibilityElement()
                    .accessibilityLabel("Changing the fans")
                    .accessibilityHidden(!showSpinner)
                    Segments(selected: state.fanMode, pick: state.setFanMode, segments: modes.map { mode in
                        Segments<FanMode>.Segment(title: mode.title, value: mode, help: mode.help)
                    })
                }
            } label: {
                Text("Fan Mode")
            }
            if !fans.isEmpty {
                FanSpeedsRow(fans: fans)
            }
        } header: {
            SectionTitle(text: "Cooling")
        } footer: {
            VStack(alignment: .leading, spacing: 6) {
                if let problem = state.fanProblem {
                    Label(problem, systemImage: "exclamationmark.triangle.fill")
                        .symbolRenderingMode(.multicolor)
                        .fixedSize(horizontal: false, vertical: true)
                } else if state.fanless {
                    Text("This Mac has no fans, so its cooling stays with macOS.")
                } else if state.fanMode == .default {
                    Text("Uses the Mac’s own fan curve. Smart and Max need ThermalForge.")
                } else if state.fanControlAvailable == false {
                    Text(state.fanControlDetail ?? "Fan control needs ThermalForge.")
                } else {
                    Text(state.fanMode.help)
                }
                if !state.fanless && (state.fanControlAvailable == false || state.fanProblem != nil) {
                    HStack(spacing: 10) {
                        Button("Get ThermalForge…") {
                            if let url = URL(string: "https://github.com/ProducerGuy/ThermalForge") {
                                NSWorkspace.shared.open(url)
                            }
                        }
                        Button("Check Again") { state.rescanFanControl() }
                    }
                    .buttonStyle(.link)
                }
            }
            .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityIdentifier("cooling")
        .task(id: state.fanApplying) {
            guard state.fanApplying else {
                showSpinner = false
                return
            }
            try? await Task.sleep(for: .milliseconds(150))
            if !Task.isCancelled { showSpinner = true }
        }
        .task {
            guard !state.fanless else { return }
            while !Task.isCancelled {
                fans = await state.fanControl.readings()
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }

    private var modes: [FanMode] {
        FanMode.offered(fanless: state.fanless)
    }
}

/// The speeds of this Mac's fans, from the SMC as last read.
private struct FanSpeedsRow: View {
    let fans: [FanReading]

    var body: some View {
        HStack(alignment: .firstTextBaseline) {
            Text("Fans")
            Spacer(minLength: 16)
            HStack(spacing: 12) {
                ForEach(fans) { fan in
                    Text(speed(fan))
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                        .accessibilityLabel("Fan \(fan.index + 1), \(speed(fan))")
                }
            }
        }
        .font(.callout)
    }

    private func speed(_ fan: FanReading) -> String {
        guard let rpm = fan.rpm else { return "—" }
        let actual = "\(rpm.formatted()) RPM"
        guard let maximum = fan.maximum, maximum > 0 else { return actual }
        return "\(rpm.formatted()) of \(maximum.formatted()) RPM"
    }
}
