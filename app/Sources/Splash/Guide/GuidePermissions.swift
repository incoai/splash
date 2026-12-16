import AppKit
import ApplicationServices
import AVFoundation
import CoreGraphics
import Speech

/// Checks and requests the macOS permissions Guide uses. Injected so tests can avoid TCC and
/// hardware entirely.
@MainActor
protocol GuidePermissionProviding: AnyObject {
    func state() -> GuidePermissionState
    func request(_ kind: GuidePermissionKind) async -> GuidePermissionState
    func openSettings(_ kind: GuidePermissionKind)
}

/// The real permissions, backed by TCC. Screen capture, microphone and speech recognition prompt
/// on first use; Accessibility is optional and opens its System Settings pane when denied.
@MainActor
final class GuidePermissions: GuidePermissionProviding {
    func state() -> GuidePermissionState {
        GuidePermissionState(
            screen: CGPreflightScreenCaptureAccess(),
            microphone: AVCaptureDevice.authorizationStatus(for: .audio) == .authorized,
            speech: SFSpeechRecognizer.authorizationStatus() == .authorized,
            accessibility: AXIsProcessTrusted())
    }

    func request(_ kind: GuidePermissionKind) async -> GuidePermissionState {
        switch kind {
        case .screen:
            if !CGPreflightScreenCaptureAccess() { _ = CGRequestScreenCaptureAccess() }
        case .microphone:
            if AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined {
                _ = await AVCaptureDevice.requestAccess(for: .audio)
            }
        case .speech:
            if SFSpeechRecognizer.authorizationStatus() == .notDetermined {
                _ = await withCheckedContinuation { continuation in
                    SFSpeechRecognizer.requestAuthorization { status in
                        continuation.resume(returning: status)
                    }
                }
            }
        case .accessibility:
            if !AXIsProcessTrusted() {
                let options = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
                _ = AXIsProcessTrustedWithOptions(options)
            }
        }
        return state()
    }

    func openSettings(_ kind: GuidePermissionKind) {
        let anchor = switch kind {
        case .screen: "Privacy_ScreenCapture"
        case .microphone: "Privacy_Microphone"
        case .speech: "Privacy_SpeechRecognition"
        case .accessibility: "Privacy_Accessibility"
        }
        guard let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(anchor)") else { return }
        NSWorkspace.shared.open(url)
    }
}
