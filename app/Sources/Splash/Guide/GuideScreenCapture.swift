import AppKit
import CoreGraphics
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers

enum GuideCaptureError: LocalizedError {
    case permissionDenied
    case displayUnavailable
    case encodingFailed
    case failed(String)

    var errorDescription: String? {
        switch self {
        case .permissionDenied: "Allow Screen Recording so Guide can see your display."
        case .displayUnavailable: "Guide couldn’t find the display to capture."
        case .encodingFailed: "Guide couldn’t prepare the screen image."
        case .failed(let message): message
        }
    }
}

/// Captures one screenshot of the display under the pointer with ScreenCaptureKit, excluding
/// Splash's own overlay windows, downscaled for the model and encoded as JPEG. Nothing is written
/// to disk; the data exists only for the request.
@MainActor
final class ScreenCaptureService: GuideScreenCapturing {
    /// The longest side of the JPEG sent to the model: enough to read UI text while staying well
    /// inside the app's image limits and cheap to encode and upload over loopback.
    static let maxDimension = 1440

    func capture() async throws -> GuideCapture {
        guard CGPreflightScreenCaptureAccess() else { throw GuideCaptureError.permissionDenied }
        let started = ContinuousClock.now
        let screen = try Self.targetScreen()
        let content: SCShareableContent
        do {
            content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        } catch {
            throw GuideCaptureError.failed("Guide couldn’t read the screen: \(error.localizedDescription)")
        }
        guard let display = content.displays.first(where: { $0.displayID == screen.displayID }) else {
            throw GuideCaptureError.displayUnavailable
        }
        let ownPID = ProcessInfo.processInfo.processIdentifier
        let ownWindows = content.windows.filter { $0.owningApplication?.processID == ownPID }
        let filter = SCContentFilter(display: display, excludingWindows: ownWindows)
        let configuration = SCStreamConfiguration()
        let scale = min(1, Double(Self.maxDimension) / Double(max(screen.pixelSize.width, screen.pixelSize.height)))
        let width = max(1, Int((screen.pixelSize.width * scale).rounded()))
        let height = max(1, Int((screen.pixelSize.height * scale).rounded()))
        configuration.width = width
        configuration.height = height
        configuration.showsCursor = true
        configuration.scalesToFit = true
        configuration.captureResolution = .best
        let image: CGImage
        do {
            image = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: configuration)
        } catch {
            throw GuideCaptureError.failed("Guide couldn’t read the screen: \(error.localizedDescription)")
        }
        guard let jpeg = Self.encodeJPEG(image) else { throw GuideCaptureError.encodingFailed }
        let pixelSize = CGSize(width: image.width, height: image.height)
        return GuideCapture(screen: screen, image: jpeg, pixelSize: pixelSize,
                            duration: milliseconds(started.duration(to: .now)))
    }

    /// The display the pointer is on, else the main display, with both coordinate frames.
    static func targetScreen() throws -> GuideScreen {
        let mouse = NSEvent.mouseLocation
        let nsScreen = NSScreen.screens.first { NSMouseInRect(mouse, $0.frame, false) } ?? NSScreen.main ?? NSScreen.screens.first
        guard let nsScreen,
              let number = nsScreen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber
        else { throw GuideCaptureError.displayUnavailable }
        let displayID = CGDirectDisplayID(number.uint32Value)
        let bounds = CGDisplayBounds(displayID)
        let backing = nsScreen.backingScaleFactor
        return GuideScreen(displayID: displayID, frame: nsScreen.frame, bounds: bounds,
                           pixelSize: CGSize(width: nsScreen.frame.width * backing, height: nsScreen.frame.height * backing))
    }

    /// JPEG data for `image`, with ImageIO so the work stays off AppKit's drawing.
    static func encodeJPEG(_ image: CGImage, quality: Double = 0.78) -> Data? {
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data as CFMutableData, UTType.jpeg.identifier as CFString, 1, nil)
        else { return nil }
        CGImageDestinationAddImage(destination, image, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        guard CGImageDestinationFinalize(destination) else { return nil }
        return data as Data
    }
}
