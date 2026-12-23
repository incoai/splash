import SwiftUI
import Synchronization

/// The Hugging Face account signed in to in the app, as the login Keychain keeps it for every
/// Splash app of this Mac: a token of it, and beside that its name, in one item. Every copy of a
/// runtime shares it.
final class HubToken: Sendable {
    private let keychain = Mutex<Keychain?>(nil)

    func set(_ keychain: Keychain) { self.keychain.withLock { $0 = keychain } }

    /// The account's name, which the Keychain gives without asking the user; nil where none is
    /// signed in.
    var account: String? { keychain.withLock { $0 }?.comment }

    /// Read as a program starts, and held nowhere else; throws where the Keychain does not give the
    /// token.
    func read() throws -> (token: String, account: String)? {
        guard let item = try keychain.withLock({ $0 })?.item(), let account = item.comment else { return nil }
        return (item.key, account)
    }
}

/// Whose token a program that downloads from Hugging Face got, for what the app says of a refusal.
struct HubAccess: Equatable {
    /// The account, in words: the one signed in here, before that of the user's shell, and that
    /// before the one `hf auth login` keeps.
    var holder = "account signed in with hf auth login"
    /// The other Hub that the user's shell names, as a mirror, which gets no token of the account
    /// signed in here.
    var mirror: String?
    /// That the Keychain didn't give the token of the account signed in here, so that the program
    /// went without.
    var withheld: String?
}

extension Runtime {
    /// The environment of a program that downloads from Hugging Face, with the token of the account
    /// signed in here, and whose it is. What needs no account needs no token: where the Keychain
    /// doesn't give it, or the Hub is another one than Hugging Face itself, the program runs as in
    /// `environment`.
    func hubAccess() -> (environment: [String: String], access: HubAccess) {
        let environment = environment
        var access = HubAccess()
        // As huggingface_hub takes them, which passes over an empty one.
        let shell = ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"].first {
            environment[$0]?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false
        }
        if let shell { access.holder = "account of your shell’s \(shell)" }
        if let endpoint = environment["HF_ENDPOINT"], !endpoint.isEmpty,
           endpoint.wholeMatch(of: /https:\/\/huggingface\.co\/*/.ignoresCase()) == nil {
            access.mirror = endpoint
            return (environment, access)
        }
        do {
            guard let (token, account) = try hubToken.read() else { return (environment, access) }
            access.holder = "account \(account)"
            return (environment.merging(["HF_TOKEN": token]) { $1 }, access)
        } catch {
            access.withheld = "The Keychain doesn’t give Splash the token of the account \(hubToken.account ?? "signed in here"). "
                + "It says: \(error.localizedDescription)"
            return (environment, access)
        }
    }
}

/// The account on Hugging Face that downloads models which not everyone may read, once the user
/// signed in with a token of it: the token is an item of its own in the login Keychain, its
/// account's name beside it, and goes into no file, log or command line.
@MainActor @Observable
final class HubAccount {
    /// The account's name, as last looked at (`refresh`); nil while no one is signed in.
    private(set) var name: String?
    private let keychain: Keychain
    /// Asks the Hub, without a redirect, which would take the token along.
    @ObservationIgnored var ask: (URLRequest) async throws -> (Data, URLResponse) = { request in
        try await URLSession(configuration: .ephemeral).data(for: request, delegate: NoRedirect())
    }

    init(keychain: Keychain, runtime: Runtime) {
        self.keychain = keychain
        runtime.hubToken.set(keychain)
        name = keychain.comment
    }

    /// Looks at who is signed in, as another Splash app may have changed it.
    func refresh() {
        let now = keychain.comment
        if now != name { name = now }
    }

    /// Why no one was signed in, in words for the sheet.
    struct Problem: LocalizedError {
        let errorDescription: String?
    }

    /// Asks Hugging Face whose `token` is, and keeps it where it is someone's, unless that was
    /// cancelled.
    func signIn(_ token: String) async throws {
        let account = try await owner(of: token)
        try Task.checkCancellation()
        do { try keychain.replace(with: token, comment: account) } catch {
            refresh()
            throw Problem(errorDescription: "The Keychain didn’t keep the token. It says: \(error.localizedDescription)")
        }
        name = account
    }

    /// Takes the token out of the Keychain.
    func signOut() throws {
        try keychain.remove()
        name = nil
    }

    /// The name of the account that `token` is of, by the one request besides a download that
    /// carries it.
    private func owner(of token: String) async throws -> String {
        struct Account: Decodable { let name: String }
        // What no header can hold is no token.
        guard token.wholeMatch(of: /[!-~]+/) != nil else { throw Self.unknown }
        // Hugging Face itself, whichever Hub the downloads ask: a mirror is not to see the token.
        var request = URLRequest(url: URL(string: "https://huggingface.co/api/whoami-v2")!, timeoutInterval: 20)
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        guard let (data, response) = try? await ask(request), let status = (response as? HTTPURLResponse)?.statusCode else {
            throw Problem(errorDescription: "Splash couldn’t reach Hugging Face. Check the internet connection, then try again.")
        }
        if status == 401 || status == 403 { throw Self.unknown }
        guard status == 200, let account = try? JSONDecoder().decode(Account.self, from: data), !account.name.isEmpty else {
            throw Problem(errorDescription: "Hugging Face didn’t say whose token this is. Try again later.")
        }
        return account.name
    }

    private static let unknown = Problem(errorDescription: "Hugging Face doesn’t know this token. Check that all of it was pasted.")

    private final class NoRedirect: NSObject, URLSessionTaskDelegate {
        func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest) async -> URLRequest? { nil }
    }
}

/// What the sheet to sign in was opened for: a download that was refused, or to see who is signed
/// in.
struct SignIn: Identifiable {
    let id = UUID()
    /// Asks for the download again, once an account is signed in.
    var resume: (() -> Void)?
}

/// Signs in to Hugging Face with a token pasted, in the place of the one there where a download
/// with that was refused; or says who is signed in, and signs out.
struct SignInSheet: View {
    @Environment(AppState.self) private var state
    @Environment(\.dismiss) private var dismiss
    let signIn: SignIn
    @State var token = ""
    /// Why no one was signed in with it.
    @State var problem: String?
    /// The asking whose the token is, until it is kept.
    @State private var asking: Task<Void, Never>?
    @State private var signedIn = false
    @FocusState private var focused: Bool
    private static let tokens = URL(string: "https://huggingface.co/settings/tokens")!

    var body: some View {
        let name = state.account.name, asks = name == nil || signIn.resume != nil && !signedIn
        Form {
            Section {
                if let name {
                    LabeledContent("Account") {
                        HStack(spacing: 12) {
                            Text(name)
                            Button("Sign Out", action: signOut)
                        }
                    }
                }
                if asks {
                    SecureField(name == nil ? "Token" : "Another Token", text: $token, prompt: Text("hf_…"))
                        .focused($focused)
                        .onSubmit(send)
                }
            } header: {
                Text(asks ? "Sign In to Hugging Face" : "Signed In to Hugging Face").font(.headline)
            } footer: {
                VStack(alignment: .leading, spacing: 6) {
                    if let problem {
                        Label(problem, systemImage: "exclamationmark.triangle.fill").symbolRenderingMode(.multicolor)
                    }
                    Text("Some models can only be downloaded with your Hugging Face account. "
                        + (asks ? "The token stays in this Mac’s Keychain." : "Your token is in this Mac’s Keychain."))
                    if asks { Link("Create a Read Token on Hugging Face…", destination: Self.tokens).font(.subheadline) }
                }
            }
        }
        .formStyle(.grouped)
        .frame(width: 480)
        .onAppear { focused = true }
        .onDisappear { asking?.cancel() }
        .onChange(of: token) { problem = nil }
        .toolbar {
            if asks {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel", action: close) }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Sign In", action: send).disabled(typed.isEmpty || asking != nil)
                }
            } else {
                ToolbarItem(placement: .confirmationAction) { Button("Done", action: close) }
            }
        }
        .background {
            // Escape is Done too, which has Return.
            if !asks {
                Button("Done", action: close)
                    .keyboardShortcut(.cancelAction)
                    .focusable(false)
                    .opacity(0)
                    .accessibilityHidden(true)
            }
        }
    }

    private var typed: String { token.trimmingCharacters(in: .whitespacesAndNewlines) }

    /// Asks whose the token is, and goes on with the download once it is kept: neither once the
    /// sheet is closed.
    private func send() {
        guard !typed.isEmpty, asking == nil else { return }
        asking = Task { [typed] in
            defer { asking = nil }
            do {
                try await state.account.signIn(typed)
                (token, signedIn) = ("", true)
                if !Task.isCancelled { signIn.resume?() }
            } catch {
                if !Task.isCancelled { problem = error.localizedDescription }
            }
        }
    }

    private func close() {
        asking?.cancel()
        dismiss()
    }

    private func signOut() {
        do { try state.account.signOut() } catch { problem = error.localizedDescription }
    }
}
