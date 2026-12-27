import Foundation

/// Error wording at the app boundary. English keeps the engine's or installer's
/// own words; Simplified Chinese shows a short Chinese explanation and leaves
/// the raw diagnostic to the server or download log.
enum FailureText {
    private static var isChinese: Bool { Localization.language == "zh-Hans" }

    static func installer(_ message: String) -> String {
        isChinese ? L("The installer reported an error. See the Download Log for details.") : message
    }

    static func serverInstall(_ message: String) -> String {
        isChinese ? L("Splash couldn’t prepare its files. See the server log for details.")
            : L("Splash couldn’t prepare its files: %@", message)
    }

    static func serverModel(_ message: String) -> String {
        isChinese ? L("Splash can’t serve this model. See the server log for details.")
            : L("Splash can’t serve this model: %@", message)
    }

    static func serverInternal(_ message: String) -> String {
        isChinese ? L("It stopped unexpectedly. The log has the details.")
            : L("It stopped: %@. The log has the details.", message)
    }

    static func serverConfiguration(_ message: String) -> String {
        isChinese ? L("The launch settings were refused. See the server log for details.") : message
    }

    static func configurationDetail(_ detail: String) -> String {
        isChinese ? L("The value is not valid. See the server log for details.") : detail
    }

    static func serverUnknown(_ message: String) -> String {
        isChinese ? L("Splash couldn’t start. See the server log for details.") : message
    }

    static func chat(_ message: String) -> String {
        isChinese ? L("Something went wrong while generating the reply. See the server log for details.") : message
    }

    static func httpStatus(_ status: Int) -> String {
        isChinese ? L("The server returned an error (HTTP %d). See the server log for details.", status)
            : HTTPURLResponse.localizedString(forStatusCode: status)
    }
}
