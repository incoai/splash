import SwiftUI

extension Installer.Refusal {
    /// What to do about it, in a sentence or two.
    var remedy: String {
        if let mirror = access.mirror {
            return "Your shell’s HF_ENDPOINT has Splash ask \(mirror), which refused it. Models that need an account come from "
                + "huggingface.co: unset HF_ENDPOINT, then open Splash again."
        }
        if let withheld = access.withheld { return "\(withheld) Sign in again." }
        let licensed = page != nil
        if !signedIn {
            return licensed ? "Accept it on its page, then sign in here with the same account."
                : "Hugging Face gives it only to accounts that may read it. Sign in with one."
        }
        if status == 401 { return "Hugging Face no longer takes the token of the \(access.holder). Sign in again." }
        return licensed ? "The \(access.holder) may not read it yet. Accept the license with it, or sign in with a token that can read gated models."
            : "The \(access.holder) may not read it. Sign in with one that may."
    }
}

/// A download, or a check for updates, of `model` that Hugging Face refused: that its license is to
/// be accepted first, or else `title`, what failed; what to do; and the ways to do it. The
/// installer's own words are in the log.
struct RefusalRow: View {
    @Environment(AppState.self) private var state
    @Environment(\.openURL) private var openURL
    let title: String
    let model: String
    let refusal: Installer.Refusal
    @Binding var signIn: SignIn?

    var body: some View {
        let again = state.installAgain
        // Another Hub gets no token of the account signed in here.
        let signsIn = refusal.access.mirror == nil
        let choices = [
            refusal.page.map { page in ("Open License Page", { openURL(page) }) },
            signsIn ? ("Sign In…", { signIn = SignIn { again?.run() } }) : nil,
            // Without an account it follows by itself.
            refusal.signedIn || !signsIn ? again : nil,
        ] as [(title: String, run: () -> Void)?]
        NoticeRow(title: refusal.page == nil ? title : "\(state.displayName(of: model)) asks you to accept its license first",
                  message: refusal.remedy, log: .downloads, dismiss: state.installer.dismissFailure,
                  choices: choices.compactMap { $0 })
    }
}
