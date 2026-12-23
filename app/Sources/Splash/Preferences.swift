import Foundation
import Security
import SystemConfiguration

/// The keys of what the app keeps in UserDefaults.
enum Preference {
    /// The model picked on the Server screen, the one Start starts.
    static let model = "model"
    /// The model files on this Mac the user added, by path, which `splash serve` prepares.
    static let localModels = "localModels"
    /// Per-model file choices, keyed by path or installed model ID. Keep the original defaults key.
    static let localModelFiles = "localModelFiles"
    static let components = "downloadedModelComponents"
    static let agentFolder = "agentFolder"
    /// Whether the Chat shows its sidebar.
    static let sidebar = "sidebar"
    /// The Server's tab, and the image or video model picked there.
    static let modelsTab = "modelsTab"
    static let generationModel = "generationModel"
    /// The reasoning effort chosen for each model, by its ID; none for its default.
    static let efforts = "efforts"
    /// The launch options set, by flag (`ServeSettings`).
    static let launchOptions = "launchOptions"
    /// The server and the download the app runs (`ChildRecord`), kept until they exit, to stop
    /// them on the next launch should the app quit without stopping them.
    static let serverPID = "serverPID"
    static let installerPID = "installerPID"
    /// The browser page and ComfyUI, likewise.
    static let pagePID = "pagePID"
    static let comfyUIPID = "comfyUIPID"
    /// The port of the server an app before 1.6 kept beside its ID alone (`Server.stopLeftover`).
    static let olderServerPort = "serverPort"
}

/// How a model starts: `splash serve --model MODEL --port PORT --offline` and the launch options
/// set, each an option of `LaunchOption.all`; one not set is the server's default. The API key is
/// kept in the Keychain (`AppState` reads and writes it) and reaches the server in its environment,
/// never its command line.
struct ServeSettings: Equatable {
    static let defaultPort = 8000

    /// The value of each option set, by its flag: "true" for a switch that is on, the value
    /// `splash serve` takes otherwise.
    var values: [String: String] = [:]
    var apiKey: String?
    /// The files of model files on this Mac that only their own start passes: a GGUF's vision
    /// projector (`--mmproj`), which Text only leaves out (`textOnly`), and a draft in place of its
    /// family's (`--draft-model`).
    var projector: String?
    var draft: String?
    var lora: String?
    /// A template overrides rendering at launch, for both local and downloaded models.
    var chatTemplate: String?
    /// Whether the model takes Weights (`--weights`), as one does whose 16-bit weights Auto loads
    /// in 8 bits (`ModelFamily.weights`), which its start's settings say (`AppState.settings`):
    /// what a start that ran out of this Mac's memory with them as stored can set
    /// (`Server.problem`).
    var takesWeights = false

    /// Whether the model starts without its vision, as Text only has it (`--language-only`), which
    /// `splash serve` refuses beside a vision projector.
    var textOnly: Bool { values["--language-only"] == "true" }

    /// The vision projector a start passes: none under Text only.
    var passedProjector: String? { textOnly ? nil : projector }

    subscript(flag: String) -> String? {
        get { values[flag] }
        set { values[flag] = newValue }
    }

    var port: Int { values["--port"].flatMap(Int.init) ?? Self.defaultPort }

    /// The options UserDefaults keeps, of the flags the app offers and values they take; no key.
    /// Finish thinking was a switch in earlier versions: one kept on is Always.
    static func current(_ defaults: UserDefaults) -> ServeSettings {
        var kept = defaults.dictionary(forKey: Preference.launchOptions) as? [String: String] ?? [:]
        if kept["--strict-thinking"] == "true" { kept["--strict-thinking"] = "on" }
        return ServeSettings(values: kept.filter { flag, value in LaunchOption.all.contains { $0.flag == flag && $0.accepts(value) } })
    }

    /// Keeps the options in UserDefaults; the key is kept apart.
    func save(_ defaults: UserDefaults) {
        defaults.set(values, forKey: Preference.launchOptions)
    }

    var localFiles: [String] {
        (passedProjector.map { ["--mmproj", $0] } ?? []) + componentArguments
    }

    /// A Hub snapshot and a user-picked folder both reach the launcher as local paths.
    private var componentArguments: [String] {
        var files: [String] = []
        if let draft { files += ["--draft-model", draft] }
        if let lora { files += ["--lora", lora] }
        return files
    }

    /// What `splash serve` takes to serve `model`, a Hugging Face ID or the path of model files on
    /// this Mac, with these options.
    func serveArguments(model: String, localName: String? = Self.localName) -> [String] {
        let source = model.hasPrefix("/")
            ? ["--model", Self.localID(model), "--model-dir", model] + localFiles
            : ["--model", model] + componentArguments
        var arguments = ["serve"] + source + ["--port", String(port), "--offline"]
        if let chatTemplate { arguments += ["--chat-template-file", chatTemplate] }
        for option in LaunchOption.all where option.flag != "--port" && option.applies(self) {
            arguments += option.arguments(values[option.flag])
        }
        // The name the API address gives other devices (`address`), which the server then accepts.
        if sharesNetwork, let localName, !LaunchOption.items(values["--allowed-host"] ?? "").contains(localName) {
            arguments += ["--allowed-host", localName]
        }
        return arguments
    }

    /// Whether the server listens on every network this Mac is on, for other devices too.
    var sharesNetwork: Bool { values["--host"] == "0.0.0.0" }

    /// This Mac's name on its local networks, as Bonjour gives it (`name.local`); nil where it has
    /// none.
    static var localName: String? {
        (SCDynamicStoreCopyLocalHostName(nil) as String?).map { "\($0.lowercased()).local" }
    }

    /// The address Copy API Address gives: this Mac's name on its networks while the server
    /// listens on them, where other devices reach it; the loopback address otherwise (`url`).
    func address(localName: String? = Self.localName) -> URL {
        guard sharesNetwork, let localName else { return url }
        return URL(string: "http://\(localName):\(port)")!
    }

    /// The ID the API reports for the model files at `path`: local/ and the file's or folder's name,
    /// made a repository name as the server takes one: each run of other characters than letters,
    /// digits and _ becomes one -, unless it is a single . or -; neither begins or ends the name, of
    /// at most 96 characters, nor does .git end it.
    static func localID(_ path: String) -> String {
        var name = URL(filePath: path).lastPathComponent
        if name.hasSuffix(".gguf") { name.removeLast(5) }
        name = name.replacing(/[^A-Za-z0-9_]{2,}|[^A-Za-z0-9_.\-]/, with: "-")
        let edges = CharacterSet(charactersIn: "-.")
        name = String(name.trimmingCharacters(in: edges).prefix(96)).trimmingCharacters(in: edges)
        name = name.replacing(/(\.git)+$/, with: "")
        return "local/" + (name.isEmpty ? "model" : name)
    }

    /// What the server's environment adds: the API key it asks for.
    var environment: [String: String] {
        apiKey.map { ["SPLASH_API_KEY": $0] } ?? [:]
    }

    /// The options a model of `family` starts with: those set but the ones it does not take
    /// (`ModelFamily.takes`), whose values stay kept for a model that does, and the ones set to
    /// the family's own default (`ModelFamily.standard`), which a start need not pass.
    func usable(by family: ModelFamily) -> ServeSettings {
        ServeSettings(values: values.filter { family.takes($0.key, $0.value) && family.standard($0.key) != $0.value },
                      apiKey: apiKey, projector: projector, draft: draft, lora: lora, chatTemplate: chatTemplate)
    }

    /// When a selection has no record, let serve prepare it unless the family can change
    /// what we pass. Thinking also depends on the model’s own template.
    func needsLocalPreparation(_ families: some Sequence<ModelFamily>) -> Bool {
        let unknown = ModelFamily.unknown.weights(quantizable: nil)
        return self[ModelFamily.effort] != nil || usable(by: unknown).values != values
            || families.contains { usable(by: $0).values != values }
    }

    /// These options with the ones a model of `family` can use, those the card shows, back at their
    /// defaults; values kept for the others stay, for a model that can use them, and the API key,
    /// which is no default's to replace.
    func defaults(for family: ModelFamily) -> ServeSettings {
        ServeSettings(values: values.filter { !family.uses($0.key) }, apiKey: apiKey)
    }

    /// Whether a model of `family` started with these options would start otherwise with `other`.
    func differs(from other: ServeSettings, model: String, family: ModelFamily) -> Bool {
        usable(by: family).serveArguments(model: model) != other.usable(by: family).serveArguments(model: model)
            || apiKey != other.apiKey
    }

    /// The server's address: it listens on the loopback address, alone or with every other one, and
    /// the app's chat and status requests and the coding agents go there.
    var url: URL { URL(string: "http://127.0.0.1:\(port)")! }

    /// A request to `path` on the server, with the API key it asks for.
    func request(_ path: String) -> URLRequest {
        var request = URLRequest(url: url.appending(path: path))
        if let apiKey { request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization") }
        return request
    }

    /// The memory limits the menu offers on a Mac with `memory` GB: below what it has.
    static func memoryLimits(memory: Int) -> [Int] {
        [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384].filter { $0 < memory }
    }

    /// The concurrency limits the menu offers on a Mac with `memory` GB besides the default's 4:
    /// 32 and 64 only past 36 GB, as every lane takes memory. A start holds each lane's share of the
    /// decode arena whether it runs a request or not (its logits, masks and tables), and a running
    /// request its lane's state, its cells' recurrent-state tapes among it. A model running says
    /// how many its memory runs at typical contexts (`Server.Concurrency`).
    static func concurrencyLimits(memory: Int) -> [Int] {
        [1, 2, 8, 16, 32, 64].filter { $0 <= 16 || memory > 36 }
    }

    /// The requests `splash serve` runs at once by default and at the most
    /// (`--max-concurrent-requests`), and the fewest its automatic `--queue-size` admits.
    static let defaultConcurrentRequests = 4
    static let mostConcurrentRequests = 64
    static let leastQueueSize = 32
}

/// A `splash serve` option the Server screen offers: its flag, its words, its part of the screen,
/// and how its value is chosen. `all` holds every option `splash serve` takes but those the app
/// sets itself (`--model`, `--model-dir`, `--offline`), those of one model rather than every
/// start (`--revision`, `--draft-model`, `--draft-revision`, `--mmproj`, `--lora`, `--chat-template-file`)
/// and `--reasoning-effort`, left to the command line. `--loop-adapter`
/// takes the adapters of Looped-Qwen4-35B-A3B's repository, which only Qwen4-35B-A3B runs and a
/// start fetches before the server starts offline (`Server`).
struct LaunchOption: Identifiable, Sendable {
    enum Section: String, CaseIterable {
        case main = "Launch Options", memory = "Memory", cache = "SSD Cache"
        case inference = "Inference", network = "Network and Access", api = "API Settings", requests = "Request Handling"
    }

    enum Kind {
        /// On or off, the flag present or absent; `on` is whether the flag's presence is what
        /// the switch's words say.
        case toggle(on: Bool)
        /// One of `choices`, or, with `custom`, a value typed in; none is the server's default,
        /// named `standard`.
        case choice(standard: String, choices: [(value: String, title: String)], custom: Value?)
        /// A value typed in; with `list`, the option once for each value, split at commas.
        case text(Value, list: Bool)
        /// A folder picked.
        case folder
        /// The API key, typed in a field that hides it and kept apart (`ServeSettings.apiKey`).
        case secret
    }

    /// A value typed in: the words that ask for it, for a model of a family, and the value
    /// `splash serve` takes for a text, nil where it takes none.
    struct Value: Sendable {
        let prompt: String
        let message: @Sendable (ModelFamily) -> String
        let parse: @Sendable (String) -> String?
        /// A value as the field shows it.
        var text: @Sendable (String) -> String = { $0 }
        /// A value as the menu names it.
        var title: @Sendable (String) -> String = { $0 }

        init(prompt: String, message: @escaping @Sendable (ModelFamily) -> String, parse: @escaping @Sendable (String) -> String?,
             text: @escaping @Sendable (String) -> String = { $0 }, title: @escaping @Sendable (String) -> String = { $0 }) {
            self.prompt = prompt
            self.message = message
            self.parse = parse
            self.text = text
            self.title = title
        }

        /// One whose words are the same for every model.
        init(prompt: String, message: String, parse: @escaping @Sendable (String) -> String?,
             text: @escaping @Sendable (String) -> String = { $0 }, title: @escaping @Sendable (String) -> String = { $0 }) {
            self.init(prompt: prompt, message: { _ in message }, parse: parse, text: text, title: title)
        }
    }

    let flag: String
    let title: String
    let help: String
    let section: Section
    let kind: Kind
    /// What the option needs of the others to have effect; one that hasn't shows dimmed, a switch
    /// as off, says what it lacks, and doesn't reach the server.
    var requires: [Requirement] = []
    /// What to beware of with the options set as they are, if anything.
    var warning: @Sendable (ServeSettings) -> String? = { _ in nil }

    var id: String { flag }

    /// What an option needs of the others, in a sentence, and whether they have it.
    struct Requirement: Sendable {
        let reason: String
        let met: @Sendable (ServeSettings) -> Bool

        init(_ reason: String, met: @escaping @Sendable (ServeSettings) -> Bool) {
            self.reason = reason
            self.met = met
        }
    }

    /// What the option lacks to have effect with the others set as they are; nil while it has it.
    func lacks(_ settings: ServeSettings) -> String? {
        let reasons = requires.filter { !$0.met(settings) }.map(\.reason)
        return reasons.isEmpty ? nil : reasons.joined(separator: " ")
    }

    /// Whether the option has effect with the others set as they are.
    func applies(_ settings: ServeSettings) -> Bool {
        lacks(settings) == nil
    }

    /// What `splash serve` takes for `value`: the option, its value, or nothing.
    func arguments(_ value: String?) -> [String] {
        guard let value else { return [] }
        let items: [String]
        switch kind {
        case .toggle: return value == "true" ? [flag] : []
        case .text(_, list: true): items = Self.items(value)
        case .choice, .text, .folder: items = [value]
        case .secret: return []
        }
        // argparse reads a separate value starting with a dash as another option.
        return items.flatMap { $0.hasPrefix("-") ? ["\(flag)=\($0)"] : [flag, $0] }
    }

    /// The choices its menu offers for a model of `family`: those its models take, but the one
    /// that is the family's default, which the menu's default item names (`standard(for:)`).
    func choices(for family: ModelFamily) -> [(value: String, title: String)] {
        guard case .choice(_, let choices, _) = kind else { return [] }
        // Thinking for a model whose efforts all render alike: its one other state.
        if flag == ModelFamily.effort, family.efforts() == [ModelFamily.thinkingOn], family.reasoning?.efforts.isEmpty == true {
            return [(ModelFamily.thinkingOn, "Thinking")]
        }
        // Thinking's efforts in the model's order.
        if flag == ModelFamily.effort, let efforts = family.efforts() {
            return efforts.compactMap { effort in choices.first { $0.value == effort } }
        }
        return choices.filter { family.takes(flag, $0.value) && $0.value != family.standard(flag) }
    }

    /// What its menu calls the default for a model of `family`: the choice that is the family's
    /// default, where the default is the family's, else its own name for it.
    func standard(for family: ModelFamily) -> String {
        guard case .choice(let standard, let choices, _) = kind else { return "" }
        // Thinking for a model that thinks unasked and whose efforts all render alike.
        if flag == ModelFamily.effort, let reasoning = family.reasoning, reasoning.efforts.isEmpty, reasoning.thinks != false {
            return "Thinking"
        }
        return choices.first { $0.value == family.standard(flag) }?.title ?? standard
    }

    /// Whether `value` is one this option takes: a choice, or a value typed in as its field shows it.
    func accepts(_ value: String) -> Bool {
        switch kind {
        case .toggle: value == "true"
        case .choice(_, let choices, let custom):
            choices.contains { $0.value == value } || custom.map { $0.parse($0.text(value)) == value } ?? false
        case .text(let custom, _): custom.parse(custom.text(value)) == value
        case .folder: value.hasPrefix("/")
        case .secret: false
        }
    }

    /// The values of a list typed in: split at commas and spaces.
    static func items(_ text: String) -> [String] {
        text.split(whereSeparator: { $0 == "," || $0.isWhitespace }).map(String.init)
    }
}

/// What the models of one family make of the launch options, as the runtime reports it for each
/// family (`install/families.py`): the flags of the options none of them can use, which the Server
/// screen leaves out and a start doesn't pass, and the context they serve: their own window, and
/// the most past it, as far as YaRN stretches it; a longer context length set stays kept for a
/// model that serves it, and a start passes Auto. Every option is used by a family not known.
/// What a model's own chat template makes of the reasoning efforts, as its server reports it at
/// `/v1/models` and its installation records it: whether a request that sends none thinks, the
/// efforts the template renders differently (none where they all render alike), and the one it
/// renders for a request that sends none.
struct ModelReasoning: Decodable, Hashable, Sendable {
    var thinks: Bool?
    var efforts: [String] = []
    var standard: String?

    enum CodingKeys: String, CodingKey {
        case thinks, efforts, standard = "default"
    }
}

struct ModelFamily: Decodable, Equatable, Sendable {
    var unusable: Set<String> = []
    var contextTokens: Int?
    var maxContextTokens: Int?
    /// The repositories of the drafts the family named before its own, as `former_drafts`: an
    /// installation of one awaits the family's (`AppState.awaitingDraft`); nil for a family not known.
    var formerDrafts: [String]?
    /// Its models' default `--activations`; nil for a family not known, whose is the engine's, Auto.
    var activations: String?
    /// The sampling a request of its models gets where it names none, by setting (`temperature`,
    /// `top_p`, `top_k`): its publisher's; nil for a family not known.
    var sampling: [String: Double]?
    /// The `--kv-format` values its models take: int8 and bf16, and a format the family was trained
    /// with; nil for a family not known, whose models take int8 and bf16.
    var kvFormats: [String]?

    // Offer the Loop download and file caches only after identifying a compatible family.
    static let unknown = ModelFamily(unusable: ["--loop-adapter", "--expert-file-cache", "--ple-file-cache"])

    enum CodingKeys: String, CodingKey {
        case formerDrafts = "former_drafts"
        case unusable, contextTokens = "context_tokens", maxContextTokens = "max_context_tokens", activations, sampling
        case kvFormats = "kv_formats"
    }

    /// The model picked's reasoning, where its record says it (`thinking`); nil for a family alone.
    var reasoning: ModelReasoning?

    /// The option that sets how much a model thinks for requests that don't say.
    static let effort = "--default-reasoning-effort"
    /// The effort Thinking passes to turn on the thinking of a model whose efforts all render alike.
    static let thinkingOn = "medium"

    /// This family for a model whose chat template makes `reasoning` of the efforts.
    func thinking(_ reasoning: ModelReasoning?) -> ModelFamily {
        var family = self
        family.reasoning = reasoning
        return family
    }

    /// The value its models start with where the option `flag` is not set, for an option whose
    /// default is the family's or the model's: `--activations`, and Thinking where the model's
    /// template renders a request that sends no effort like one of its efforts, or doesn't think.
    /// nil for any other.
    func standard(_ flag: String) -> String? {
        if flag == "--activations" { return activations ?? "auto" }
        guard flag == Self.effort, let reasoning else { return nil }
        return reasoning.standard ?? (reasoning.thinks == false ? "none" : nil)
    }

    /// The efforts Thinking offers besides its default for the model picked, as its template
    /// renders them, in the Chat's order: each effort it renders differently from the most to the
    /// least, then No Thinking; or where they all render alike the one other state, thinking on or
    /// off. nil where its record doesn't say.
    func efforts() -> [String]? {
        guard let reasoning else { return nil }
        if reasoning.efforts.isEmpty { return [reasoning.thinks == false ? Self.thinkingOn : "none"] }
        return (reasoning.efforts.reversed() + ["none"]).filter { $0 != standard(Self.effort) }
    }

    /// Where the default stands among the choices of the option `flag`'s menu: first, but for
    /// Thinking of a model whose record says its efforts, where it stands in their order.
    func standardIndex(_ flag: String) -> Int {
        guard flag == Self.effort, let reasoning else { return 0 }
        if reasoning.efforts.isEmpty { return reasoning.thinks == false ? 1 : 0 }
        return (reasoning.efforts.reversed() + ["none"]).firstIndex { $0 == standard(flag) } ?? 0
    }

    /// This family for a model whose weights `--weights auto` loads otherwise or not (`quantizable`;
    /// nil where its record doesn't say, as before a start of 1.7.4 has assembled it, and for no
    /// model): only one with weights to load otherwise can use `--weights`.
    func weights(quantizable: Bool?) -> ModelFamily {
        var family = self
        if quantizable != true { family.unusable.insert("--weights") }
        return family
    }

    /// Whether its models can use the option `flag`.
    func uses(_ flag: String) -> Bool {
        !unusable.contains(flag)
    }

    /// Whether its models take `value` for the option `flag`: one they can use, and no refusal;
    /// for Thinking, an effort the model picked has (`efforts`), or its default.
    func takes(_ flag: String, _ value: String) -> Bool {
        guard uses(flag), refusal(flag, value) == nil else { return false }
        guard flag == Self.effort, let efforts = efforts() else { return true }
        return efforts.contains(value) || standard(flag) == value
    }

    /// Why its models don't take `value` for the option `flag`: a context length past the most
    /// they serve, or a KV format their family was not trained with; nil for any other.
    func refusal(_ flag: String, _ value: String) -> String? {
        if flag == "--kv-format" {
            guard !(kvFormats ?? ["int8", "bf16"]).contains(value) else { return nil }
            return "The model picked was not trained with this KV cache; it starts on 8-bit."
        }
        guard flag == "--max-context", let tokens = Int(value), let most = maxContextTokens, tokens > most else { return nil }
        return "The model picked serves at most \(ContextLength.title(most)); it starts on Auto."
    }

    /// What to beware of with `value` for the option `flag`, which its models take: a context
    /// length past their own window, which YaRN stretches; nil for any other.
    func caution(_ flag: String, _ value: String) -> String? {
        guard flag == "--max-context", let tokens = Int(value), let window = contextTokens, tokens > window,
              refusal(flag, value) == nil else { return nil }
        return ContextLength.yarn(window)
    }
}

extension LaunchOption {
    static let all: [LaunchOption] = main + memory + cache + inference + network + api + requests

    private static let main: [LaunchOption] = [
        LaunchOption(
            flag: "--max-context", title: "Context length",
            help: "How much of a conversation the model keeps in mind. Auto fits it to this Mac’s memory.",
            section: .main,
            kind: .choice(standard: "Auto", choices: ContextLength.lengths.map { (String($0), ContextLength.title($0)) },
                          custom: Value(prompt: "100K", message: ContextLength.message,
                                        parse: { ContextLength.parse($0).map(String.init) },
                                        text: { Int($0).map(ContextLength.text) ?? $0 },
                                        title: { Int($0).map(ContextLength.title) ?? $0 }))),
        LaunchOption(
            flag: "--max-memory", title: "Memory limit",
            help: "Limits Metal memory for weights, the KV cache and computation. Auto sets a budget for this Mac. The server, media processing and macOS file caches can use additional memory.",
            section: .main,
            kind: .choice(standard: "Auto", choices: ServeSettings.memoryLimits(memory: Catalog.memory).map { ("\($0)G", "\($0) GB") },
                          custom: Value(prompt: "40", message: "Gigabytes, a whole number. This Mac has \(Catalog.memory) GB.",
                                        parse: { Int($0.trimmingCharacters(in: .whitespaces)).flatMap { $0 > 0 ? "\($0)G" : nil } },
                                        text: { String($0.dropLast()) }, title: { "\($0.dropLast()) GB" }))),
        LaunchOption(
            flag: "--max-concurrent-requests", title: "Max concurrent requests",
            help: "How many requests can run at once. Higher limits use more memory and can leave less room for context.",
            section: .main,
            kind: .choice(standard: String(ServeSettings.defaultConcurrentRequests),
                          choices: ServeSettings.concurrencyLimits(memory: Catalog.memory).map { (String($0), String($0)) },
                          custom: Value(prompt: "12", message: "A whole number, 1 to \(ServeSettings.mostConcurrentRequests).",
                                        parse: whole(upTo: ServeSettings.mostConcurrentRequests)))),
        LaunchOption(
            flag: "--gpu-share", title: "Energy Mode",
            help: "Balanced and Power Saver use less GPU time to save power, but replies take longer. Changes apply immediately.",
            section: .main,
            kind: .choice(standard: "High Performance", choices: GpuShare.presets, custom: nil)),
        LaunchOption(
            flag: "--idle-release", title: "Free memory when idle",
            help: "An idle model frees its memory and loads again with the next message.",
            section: .main,
            kind: .choice(standard: "After 10 Minutes",
                          choices: [("30m", "After 30 Minutes"), ("1h", "After 1 Hour"), ("off", "Never")],
                          custom: duration(message: "Seconds, or with s, m or h, such as 45m."))),
        LaunchOption(
            flag: "--language-only", title: "Text only",
            help: "Leaves the model’s vision out: it loads less, and refuses images and PDFs.",
            section: .main, kind: .toggle(on: true)),
    ]

    /// The repository of the loop adapters the app offers (`--loop-adapter`).
    static let loopedQwen4 = "sliderforthewin/Looped-Qwen4-35B-A3B"

    private static let memory: [LaunchOption] = [
        LaunchOption(
            flag: "--weights", title: "Weights",
            help: "Original loads every weight as the model’s files store it. Auto loads a model’s BF16 and F16 projections and head in 8 bits: about half their memory and faster answers, at a small cost in precision.",
            section: .memory, kind: .choice(standard: "Original", choices: [("auto", "Auto")], custom: nil)),
        LaunchOption(
            flag: "--kv-format", title: "KV cache",
            help: "How the model keeps what it has read in memory. 16-bit takes twice the memory. Where available, 4-bit saves memory on long conversations. Muse Glimmer keeps its sliding windows in 16 bits.",
            section: .memory,
            kind: .choice(standard: "8-bit", choices: [("bf16", "16-bit"), ("nvfp4", "4-bit"), ("q4_gs32_zpf16", "4-bit")],
                          custom: nil)),
        LaunchOption(
            flag: "--state-format", title: "Active state precision",
            help: "Precision of recurrent states for requests in progress. Using 16 bits halves their memory use, so more requests can run at once.",
            section: .memory, kind: .choice(standard: "32-bit", choices: [("bf16", "16-bit")], custom: nil)),
        LaunchOption(
            flag: "--cached-states", title: "Cached state precision",
            help: "Precision of recurrent states saved in memory and on the SSD. Exact preserves the active state’s precision and can use up to 3.25 times as much space as 8-bit.",
            section: .memory, kind: .choice(standard: "8-bit", choices: [("exact", "Exact")], custom: nil)),
        LaunchOption(
            flag: "--expert-memory", title: "Expert cache",
            help: "Sets how much of the memory budget holds MoE experts. Auto uses what’s left after context. All keeps every expert in memory.",
            section: .memory, kind: .choice(standard: "Auto", choices: [("off", "All")], custom: size(example: "16G"))),
        LaunchOption(
            flag: "--expert-file-cache", title: "Expert file cache",
            help: "Caching expert weights during generation can speed up repeated SSD reads. \(fileCacheMemory)",
            section: .memory, kind: .choice(standard: "Off", choices: [("on", "On")], custom: nil),
            requires: [Requirement("Choose Auto or a size for “Expert cache”.") { $0["--expert-memory"] != "off" }]),
        LaunchOption(
            flag: "--ple-memory", title: "PLE table",
            help: "Memory for the per-layer n-gram embedding table of Qwen3.8-Flash-Next and Qwen4-35B-A3B; the rest is read from the SSD. All loads the whole table: 11.5 GB for Qwen4-35B-A3B's 4-bit GGUF, 28.8 GB for Flash-Next's.",
            section: .memory, kind: .choice(standard: "Auto", choices: [("off", "All")], custom: size(example: "2G"))),
        LaunchOption(
            flag: "--ple-file-cache", title: "PLE file cache",
            help: "Caching PLE rows can speed up repeated SSD reads. Auto uses it for eligible MLX models on Macs with at least 48 GB when memory allows. \(fileCacheMemory)",
            section: .memory, kind: .choice(standard: "Auto", choices: [("on", "On"), ("off", "Off")], custom: nil),
            requires: [Requirement("Choose Auto or a size for “PLE table”.") { $0["--ple-memory"] != "off" }]),
        LaunchOption(
            flag: "--sparse-kv-memory", title: "Sparse KV cache",
            help: "Memory for the sparse-attention KV blocks Qwen3.8-Flash-Next and Qwen4-35B-A3B read back from the SSD; never below its floor.",
            section: .memory, kind: .choice(standard: "Auto", choices: [], custom: size(example: "1200M")),
            requires: [ssdCache]),
    ]

    private static let cache: [LaunchOption] = [
        LaunchOption(
            flag: "--max-cache-disk", title: "Size",
            help: "Room on the SSD for earlier prompts, so a long conversation goes on without reading it again. Auto follows the free space.",
            section: .cache,
            kind: .choice(standard: "Auto", choices: [("0", "Off"), ("16G", "16 GB"), ("32G", "32 GB"), ("64G", "64 GB")],
                          custom: size(example: "48G"))),
        LaunchOption(
            flag: "--max-cache-disk-writes", title: "Daily write budget",
            help: "How much this server can write to the SSD cache per day on average. The budget starts 25% full and refills continuously.",
            section: .cache,
            kind: .choice(standard: "No Limit", choices: [("100G", "100 GB"), ("200G", "200 GB"), ("500G", "500 GB")],
                          custom: size(example: "300G")),
            requires: [ssdCache]),
        LaunchOption(
            flag: "--cache-history-spacing", title: "Checkpoint interval",
            help: "Set the spacing between checkpoints in earlier turns. Shorter intervals can speed up edits but write more data to the SSD.",
            section: .cache,
            kind: .choice(standard: "Every \(ContextLength.figure(HistorySpacing.standard)) tokens",
                          choices: [HistorySpacing.floor, 16 * 1024].map {
                              (ContextLength.text($0), "Every \(ContextLength.figure($0)) tokens")
                          },
                          custom: Value(prompt: "12K",
                                        message: "A token count from \(ContextLength.figure(HistorySpacing.floor)) up, such as 12K.",
                                        parse: { ContextLength.parse($0).flatMap { $0 >= HistorySpacing.floor ? ContextLength.text($0) : nil } })),
            requires: [ssdCache]),
        LaunchOption(
            flag: "--persistent-cache", title: "Keep after stopping",
            help: "Keep the SSD cache when the model stops so the next session can reuse it.",
            section: .cache, kind: .toggle(on: true), requires: [ssdCache]),
        LaunchOption(
            flag: "--cache-dir", title: "Folder",
            help: "Choose where to store the persistent SSD cache.",
            section: .cache, kind: .folder,
            requires: [Requirement("Turn on “Keep after stopping”.") { $0["--persistent-cache"] == "true" }, ssdCache]),
    ]

    private static let inference: [LaunchOption] = [
        LaunchOption(
            flag: "--loop-adapter", title: "Loop",
            help: "Run the middle layers of Qwen4 twice or three times per token. This slows replies and downloads a 24 MB adapter on first use.",
            section: .inference,
            kind: .choice(standard: "Off",
                          choices: [("\(LaunchOption.loopedQwen4):mlx/default_t2", "2 Passes"),
                                    ("\(LaunchOption.loopedQwen4):mlx/default_t3", "3 Passes")],
                          custom: nil)),
        LaunchOption(
            flag: "--verify-rows", title: "Prefer repeatable output",
            help: "Verify the full draft at each step. This can slow replies. Changes in cache or workload can still affect output.",
            section: .inference, kind: .choice(standard: "Off", choices: [("all", "On")], custom: nil)),
        LaunchOption(
            flag: "--disable-ane", title: "Neural Engine for long prompts",
            help: "Reads long prompts faster on models that can use it.",
            section: .inference, kind: .toggle(on: false)),
        LaunchOption(
            flag: "--recalibrate-ane", title: "Recalibrate Neural Engine",
            help: "Measures again at each start how much of a long prompt the Neural Engine reads, which makes the start longer. Turn it on if long prompts read slower than they should, start the model once, then turn it off.",
            section: .inference, kind: .toggle(on: true),
            requires: [Requirement("Turn on “Neural Engine for long prompts”.") { $0["--disable-ane"] != "true" }]),
        LaunchOption(
            flag: "--activations", title: "Activation precision",
            help: "Auto uses 8-bit activations for some operations on M5 and newer Macs to improve speed. Choose 16-bit to avoid this loss of precision.",
            section: .inference, kind: .choice(standard: "Auto", choices: [("auto", "Auto"), ("bf16", "16-bit")], custom: nil)),
    ]

    private static let network: [LaunchOption] = [
        LaunchOption(
            flag: "--port", title: "Port",
            help: "Where the model answers, for the chat, coding agents and other apps.",
            section: .network,
            kind: .text(Value(prompt: String(ServeSettings.defaultPort), message: "",
                              parse: { Int($0).flatMap { (1...65535).contains($0) ? String($0) : nil } }), list: false)),
        LaunchOption(
            flag: "--host", title: "Listen on",
            help: "This Mac only, or every network it is on, for other devices to reach the model.",
            section: .network,
            kind: .choice(standard: "This Mac Only", choices: [("0.0.0.0", "All Networks")], custom: nil),
            warning: { $0["--host"] != nil && $0.apiKey == nil
                ? "Any device on these networks can use the model. Set an API key to require one." : nil }),
        LaunchOption(
            flag: "--allowed-host", title: "Allowed hostnames",
            help: "Additional hostnames clients can use to reach this Mac, such as a DNS name.",
            section: .network,
            kind: .text(Value(prompt: "None", message: "", parse: { items($0).isEmpty ? nil : items($0).joined(separator: ", ") }),
                        list: true)),
        LaunchOption(
            flag: "--allowed-origin", title: "Allowed web origins",
            help: "Web origins allowed to call the API from a browser, such as tauri://localhost.",
            section: .network,
            kind: .text(Value(prompt: "None", message: "", parse: { items($0).isEmpty ? nil : items($0).joined(separator: ", ") }),
                        list: true),
            warning: { $0["--allowed-origin"].map(items)?.contains("*") == true && $0.apiKey == nil
                ? "Any website open in a browser can use the model. Set an API key to require one." : nil }),
        LaunchOption(
            flag: "--api-key", title: "API key",
            help: "A key every request but the chat page’s must carry. Splash’s own chat and coding agents send it.",
            section: .network, kind: .secret),
        LaunchOption(
            flag: "--no-webui", title: "Browser chat page",
            help: "The chat page at the model’s address, for a browser.",
            section: .network, kind: .toggle(on: false)),
    ]

    private static let api: [LaunchOption] = [
        LaunchOption(
            flag: "--default-reasoning-effort", title: "Default thinking level",
            help: "Used when a request leaves the thinking level unspecified. Chat has its own setting.",
            section: .api,
            kind: .choice(standard: "Model’s Default",
                          choices: [("none", "No Thinking"), ("minimal", "Minimal"), ("low", "Low"), ("medium", "Medium"),
                                    ("high", "High"), ("xhigh", "Extra High"), ("max", "Max")], custom: nil)),
        LaunchOption(
            flag: "--thinking-token-budget", title: "Thinking token limit",
            help: "Limit how many tokens the model can spend thinking unless the request specifies its own limit.",
            section: .api,
            kind: .choice(standard: "No Limit", choices: [], custom: Value(prompt: "4096", message: "Tokens, a whole number.",
                                                                          parse: whole()))),
        LaunchOption(
            flag: "--thinking-end-text", title: "Thinking cutoff text",
            help: "Text inserted at the thinking token limit. End with </think> and include no other special tokens.",
            section: .api,
            kind: .text(Value(prompt: "Model’s Default", message: "", parse: { $0.isEmpty ? nil : $0 }), list: false)),
        LaunchOption(
            flag: "--strict-thinking", title: "Prevent early stop during thinking",
            help: "Ignore stop tokens during thinking. Choose “When Tools Are Available” to apply this only to requests that allow tool calls. Output limits still apply.",
            section: .api,
            kind: .choice(standard: "Off", choices: [("auto", "When Tools Are Available"), ("on", "Always")], custom: nil)),
        LaunchOption(
            flag: "--served-model-name", title: "Model aliases",
            help: "Additional names apps can use to request this model.",
            section: .api,
            kind: .text(Value(prompt: "None", message: "", parse: { items($0).isEmpty ? nil : items($0).joined(separator: ", ") }),
                        list: true)),
        LaunchOption(
            flag: "--announce-served-name", title: "Return first alias",
            help: "Use the first alias in API responses and list it first in the model list.",
            section: .api, kind: .toggle(on: true),
            requires: [Requirement("Add a model alias first.") { $0["--served-model-name"] != nil }]),
        LaunchOption(
            flag: "--sampling-default", title: "Sampling defaults",
            help: "The sampling of requests that set none; the Server page shows a field for each setting (`Sampling`).",
            section: .api,
            kind: .text(Value(prompt: "temperature=0.7",
                              message: "Name=value pairs, split at commas, each name one of \(samplingNames.formatted(.list(type: .or))); top_k a whole number.",
                              parse: { samplingDefaults($0) }), list: true)),
    ]

    private static let requests: [LaunchOption] = [
        LaunchOption(
            flag: "--request-timeout", title: "Request timeout",
            help: "How long a request may wait and run before it ends with an error.",
            section: .requests,
            kind: .choice(standard: "None", choices: [("5m", "5 Minutes"), ("30m", "30 Minutes"), ("1h", "1 Hour")],
                          custom: duration(message: "Seconds, or with s, m or h, such as 10m."))),
        LaunchOption(
            flag: "--shutdown-timeout", title: "Shutdown grace period",
            help: "How long active requests have to finish when you stop or switch models. Waiting and new requests are rejected.",
            section: .requests,
            kind: .choice(standard: "5 Seconds", choices: [("0", "Stop Immediately"), ("10", "10 Seconds"), ("15", "15 Seconds")],
                          custom: Value(prompt: "8", message: "Seconds, 0 to 15.", parse: { text in
                              let value = text.trimmingCharacters(in: .whitespaces)
                              return Double(value).map { (0...15).contains($0) } == true ? value : nil
                          }))),
        LaunchOption(
            flag: "--queue-size", title: "Max total requests",
            help: "Counts both running and waiting requests. Additional requests are rejected.",
            section: .requests,
            kind: .choice(standard: "Auto", choices: [],
                          custom: Value(prompt: "64", message: "A whole number; the server raises one below Max concurrent requests to them. Auto is twice those, at least \(ServeSettings.leastQueueSize).",
                                        parse: whole()))),
        LaunchOption(
            flag: "--max-request-size", title: "Request size",
            help: "The largest request body, images and PDFs included.",
            section: .requests, kind: .choice(standard: "128 MB", choices: [], custom: size(example: "256M"))),
        LaunchOption(
            flag: "--max-image-pixels", title: "Image pixels",
            help: "The most pixels an image is resized to, 65,536 to 4,194,304.",
            section: .requests,
            kind: .choice(standard: "4,194,304", choices: [], custom: Value(prompt: "1048576", message: "Pixels, 65,536 to 4,194,304.",
                                                                           parse: whole())),
            requires: [Requirement("Turn off “Text only” to enable vision.") { !$0.textOnly }]),
        LaunchOption(
            flag: "--decode-share", title: "Decode-to-prefill time ratio",
            help: "At 0.5, allow half a second of generation per second spent processing new prompts. Set to 0 to alternate one step at a time.",
            section: .requests,
            kind: .choice(standard: "0.5", choices: [], custom: Value(prompt: "1", message: "A number, 0 or more.",
                                                                     parse: { Double($0).flatMap { $0 >= 0 ? String($0) : nil } }))),
        LaunchOption(
            flag: "--decode-gap", title: "Prompt step time",
            help: "How long each step of a new prompt takes while other answers generate, and the longest each generation step between them may take. Their output pauses for about one of each, longer on a slow model or deep in a long conversation, where the smallest prompt step takes more: 512 tokens, or the Neural Engine’s smallest step where that is larger. Lower keeps output smoother, slows long prompts and generates fewer tokens a step beside them.",
            section: .requests,
            kind: .choice(standard: "\(DecodeGap.standard) ms", choices: [], custom: Value(prompt: "250", message: "Milliseconds, 1 to \(DecodeGap.most.formatted()).",
                                                                        parse: whole(upTo: DecodeGap.most), title: { "\($0) ms" }))),
        LaunchOption(
            flag: "--allow-idle-sleep", title: "Keep Mac awake while answering",
            help: "The Mac doesn’t sleep in the middle of an answer; the display still may.",
            section: .requests, kind: .toggle(on: false)),
    ]

    private static let fileCacheMemory = "macOS uses reclaimable memory outside “Memory limit” for this cache, which can leave less for other apps."

    /// What the options of the SSD cache need: the cache itself.
    private static let ssdCache = Requirement("Turn on the SSD cache by choosing a size.") { $0["--max-cache-disk"] != "0" }

    /// A size typed in, as `splash serve` takes one: bytes, or a number with K, M or G.
    private static func size(example: String) -> Value {
        Value(prompt: example, message: "A size with K, M or G, such as \(example).",
              parse: { text in
                  let value = text.trimmingCharacters(in: .whitespaces).uppercased().replacing(/\s+/, with: "")
                  return value.wholeMatch(of: /\d+(\.\d+)?[KMG]|\d+/) != nil ? value : nil
              },
              title: { $0.replacing(/([KMG])$/) { " \($0.1)B" } })
    }

    /// A time typed in, as `splash serve` takes one: seconds, or a number with s, m or h.
    private static func duration(message: String) -> Value {
        Value(prompt: "45m", message: message,
              parse: { text in
                  let value = text.trimmingCharacters(in: .whitespaces).lowercased()
                  return value.wholeMatch(of: /\d+[smh]?/) != nil ? value : nil
              })
    }

    /// The sampling settings server/serve_options.py's `parse_sampling_default` takes.
    private static let samplingNames = ["temperature", "top_p", "top_k", "presence_penalty", "frequency_penalty", "repetition_penalty", "min_p"]

    /// `text` as name=value pairs split at commas and spaces, each a sampling setting and a number,
    /// a whole one for top_k, as the server parses them, or nil for anything else. The server
    /// refuses a value out of a setting's range as it starts.
    private static let samplingDefaults: @Sendable (String) -> String? = { text in
        let pairs = items(text)
        let valid = pairs.allSatisfy { pair in
            let parts = pair.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
            guard parts.count == 2, samplingNames.contains(String(parts[0])) else { return false }
            return parts[0] == "top_k" ? Int(parts[1]) != nil : Double(parts[1]) != nil
        }
        return !pairs.isEmpty && valid ? pairs.joined(separator: ", ") : nil
    }

    /// A whole number typed in, from 1 to `most`.
    private static func whole(upTo most: Int = .max) -> @Sendable (String) -> String? {
        { Int($0.trimmingCharacters(in: .whitespaces)).flatMap { (1...most).contains($0) ? String($0) : nil } }
    }
}

/// The sampling settings of `--sampling-default`, which the Server page shows a field each: what a
/// request that names none gets. They are kept as the option keeps them, name=value pairs split
/// at commas, so that what 1.7.3's one field kept reads into the fields.
enum Sampling {
    struct Setting: Identifiable, Sendable {
        let name: String
        let title: String
        let help: String
        /// The value that leaves the model's choice as it is, which a family that publishes none has.
        let neutral: String
        /// What the server takes for it, as its refusal says, and whether a number is that.
        let message: String
        let accepts: @Sendable (Double) -> Bool
        var id: String { name }
    }

    /// Those shown first, whose defaults a model's family publishes.
    static let main = [
        Setting(name: "temperature", title: "Temperature", help: "How freely the model picks its words: 0 always takes the likeliest, higher values vary more.",
                neutral: "1", message: "A number from 0 to 2.", accepts: { 0...2 ~= $0 }),
        Setting(name: "top_p", title: "Top P", help: "Picks only among the likeliest words that together make up this share of the probability.",
                neutral: "1", message: "A number above 0, up to 1.", accepts: { $0 > 0 && $0 <= 1 }),
        Setting(name: "top_k", title: "Top K", help: "Picks only among this many of the likeliest words; 0 sets no limit.",
                neutral: "0", message: "A whole number, 0 for no limit.", accepts: { $0 >= -1 && $0 == $0.rounded() }),
    ]
    /// The others, under More sampling options.
    static let more = [
        Setting(name: "presence_penalty", title: "Presence penalty", help: "Makes words already used less likely, however often they were.",
                neutral: "0", message: "A number from -2 to 2.", accepts: { -2...2 ~= $0 }),
        Setting(name: "frequency_penalty", title: "Frequency penalty", help: "Makes words less likely the more often they were used.",
                neutral: "0", message: "A number from -2 to 2.", accepts: { -2...2 ~= $0 }),
        Setting(name: "repetition_penalty", title: "Repetition penalty", help: "Divides the likelihood of words already in the conversation; 1 changes nothing.",
                neutral: "1", message: "A number above 0.", accepts: { $0 > 0 }),
        Setting(name: "min_p", title: "Min P", help: "Drops words less likely than this share of the likeliest one.",
                neutral: "0", message: "A number from 0 to 1.", accepts: { 0...1 ~= $0 }),
    ]

    /// The settings kept in `stored`, the option's value, by name.
    static func values(_ stored: String?) -> [String: String] {
        var values: [String: String] = [:]
        for pair in LaunchOption.items(stored ?? "") {
            let parts = pair.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
            if parts.count == 2 { values[String(parts[0])] = String(parts[1]) }
        }
        return values
    }

    /// `values` as the option keeps them, in the settings' order; nil for none.
    static func stored(_ values: [String: String]) -> String? {
        let pairs = (main + more).compactMap { setting in values[setting.name].map { "\(setting.name)=\($0)" } }
        return pairs.isEmpty ? nil : pairs.joined(separator: ", ")
    }

    /// `text` as `setting` takes it: a number in its range, a whole one for top_k, as the server
    /// reads it; nil for anything else.
    static func parse(_ setting: Setting, _ text: String) -> String? {
        let text = text.trimmingCharacters(in: .whitespaces)
        guard let number = Double(text), number.isFinite, setting.accepts(number) else { return nil }
        return setting.name == "top_k" ? Int(exactly: number).map(String.init) : text
    }

    /// What `setting`'s empty field shows for a model of `family`: the value its requests get, its
    /// family's published one or the neutral one; Off for no top_k limit; for a family not known,
    /// that the model's default applies.
    static func placeholder(_ setting: Setting, _ family: ModelFamily) -> String {
        guard main.contains(where: { $0.name == setting.name }) else { return setting.neutral }
        guard let value = family.sampling?[setting.name] else { return "Model’s Default" }
        if setting.name == "top_k", value <= 0 { return "Off" }
        return Int(exactly: value).map(String.init) ?? String(value)
    }
}

/// How much of the time the model may keep the GPU busy, in percent (`--gpu-share`), which the
/// model running takes at once (`Server.share`). High Performance uses 100 by default. The
/// lowest preset matches LEAST_GPU_SHARE_PERCENT in the server.
enum GpuShare {
    static let least = 50
    static let presets = [(value: "75", title: "Balanced"), (value: String(least), title: "Power Saver")]
}

/// How far apart, in tokens, the SSD cache writes a conversation's earlier turns
/// (`--cache-history-spacing`): `splash serve`'s default and floor, serve_options.py's
/// DEFAULT_CACHE_HISTORY_SPACING and MIN_CACHE_HISTORY_SPACING, which a test holds these to
/// (ServeSettingsTests), and dev/tests/server/test_serve_options.py those to the engine's.
enum HistorySpacing {
    static let standard = 8192
    static let floor = 4096
}

/// The decode gap targets `--decode-gap` takes, in milliseconds: `splash serve`'s default,
/// serve_options.py's DEFAULT_DECODE_GAP_MS, and the longest, the engine's loop-stall budget,
/// server/protocol.py's SUPERVISION.loop_stall_ms, which a test holds these to.
enum DecodeGap {
    static let standard = 500
    static let most = 30_000
}

/// How long a model's context may grow, in tokens, as `--max-context` takes it; the server fits
/// it to memory on Auto.
enum ContextLength {
    /// The lengths the menu offers besides Auto and one typed in, those the model picked serves
    /// (`LaunchOption.choices`): 1M tokens where YaRN stretches its window that far.
    static let lengths = [16, 32, 64, 128, 256].map { $0 * 1024 } + [1_000_000]

    /// A length as the menu names it: 32K tokens, 1M tokens, 100,000 tokens.
    static func title(_ tokens: Int) -> String {
        "\(figure(tokens)) tokens"
    }

    /// A length in short: 32K, 1M, 100,000.
    static func figure(_ tokens: Int) -> String {
        tokens % 1024 == 0 || tokens % 1_000_000 == 0 ? text(tokens) : tokens.formatted()
    }

    /// A length as it is typed, which `parse` reads back: 32K, 1M, 100000.
    static func text(_ tokens: Int) -> String {
        if tokens % 1_000_000 == 0 { return "\(tokens / 1_000_000)M" }
        if tokens % 1024 == 0 { return "\(tokens / 1024)K" }
        return String(tokens)
    }

    /// What the sheet that asks for a length says, for a model of `family`: the most it serves,
    /// and whether YaRN stretches its own window that far.
    static let message: @Sendable (ModelFamily) -> String = { family in
        let units = "Tokens, with K for 1024 or M for a million"
        guard let window = family.contextTokens, let most = family.maxContextTokens else {
            return "\(units), such as 100K or 1M. \(yarn(nil))"
        }
        guard most > window else { return "\(units), such as 100K; at most \(figure(window)), the model’s own window." }
        return "\(units), such as 100K or 1M; at most \(figure(most)). \(yarn(window))"
    }

    /// What a length past a model's own window `window`, which YaRN stretches, costs: one sentence,
    /// the window named where it is known.
    static func yarn(_ window: Int?) -> String {
        "Past the model’s own window\(window.map { ", \(figure($0))," } ?? "") it stretches it with YaRN, which changes answers at every length."
    }

    /// The most context `splash serve` takes, its MAX_CONTEXT_TOKENS, which a test holds this
    /// to (ServeSettingsTests); dev/tests/install/test_families.py holds that to the most any
    /// family serves.
    static let ceiling = 1_048_576

    /// A length typed as `--max-context` takes it: a token count, with K for 1024 tokens or M for
    /// a million, up to `ceiling`; nil for anything else.
    static func parse(_ text: String) -> Int? {
        guard let match = text.trimmingCharacters(in: .whitespaces).uppercased().wholeMatch(of: /(\d{1,9})\s*([KM]?)/),
              let count = Int(match.1), count > 0
        else { return nil }
        let tokens = count * (match.2 == "K" ? 1024 : match.2 == "M" ? 1_000_000 : 1)
        return tokens <= ceiling ? tokens : nil
    }
}

/// Where a secret is kept, as the API key: an item of the login Keychain, or of the one in memory
/// that the tests have in its place.
struct Keychain: Sendable {
    /// The app's own.
    static let app = Keychain(store: LoginKeychain(), service: "Splash")

    let store: any KeychainStore
    let service: String
    var account = "API key"

    /// Why the Keychain didn't read or keep the key.
    struct Failure: LocalizedError {
        let status: OSStatus
        /// The account of the item, which tells it from the app's others.
        let account: String
        var errorDescription: String? {
            // macOS deletes an item for no app of another signature than the one that made it.
            if status == errSecInvalidOwnerEdit {
                return "Another copy of Splash saved it. In Keychain Access, delete the “Splash” item whose account is “\(account)”."
            }
            return SecCopyErrorMessageString(status, nil) as String? ?? "Keychain error \(status)."
        }
    }

    /// The item that keeps the secret of another `account` beside this one.
    func item(of account: String) -> Keychain { Keychain(store: store, service: service, account: account) }

    private var query: [CFString: Any] {
        [kSecClass: kSecClassGenericPassword, kSecAttrService: service, kSecAttrAccount: account]
    }

    /// The key kept, or nil for none; throws when the Keychain doesn't give it, as when access to it
    /// is denied.
    func read() throws -> String? { try item()?.key }

    /// The same with the comment beside it (`replace`).
    func item() throws -> (key: String, comment: String?)? {
        let (status, found) = find([kSecReturnData: true, kSecReturnAttributes: true])
        if status == errSecItemNotFound { return nil }
        guard status == errSecSuccess, let data = found[kSecValueData] as? Data else { throw Failure(status: status, account: account) }
        return (String(decoding: data, as: UTF8.self), found[kSecAttrComment] as? String)
    }

    /// The comment beside the key, which the Keychain gives to any app and without asking the user;
    /// nil for none.
    var comment: String? { find([kSecReturnAttributes: true]).found[kSecAttrComment] as? String }

    private func find(_ wanted: [CFString: Any]) -> (status: OSStatus, found: [CFString: Any]) {
        store.find(query.merging(wanted) { $1 })
    }

    /// Keeps `key` with `comment` beside it as a new item in place of the one kept, which another
    /// app may have made: this one could then not read what it writes there.
    func replace(with key: String, comment: String) throws {
        try remove()
        let item: [CFString: Any] = [kSecValueData: Data(key.utf8), kSecAttrComment: comment]
        let status = store.add(query.merging(item) { $1 })
        guard status == errSecSuccess else { throw Failure(status: status, account: account) }
    }

    /// Keeps `key` in place of the one kept; nil or empty removes it.
    func write(_ key: String?) throws {
        guard let key, !key.isEmpty else { return try remove() }
        let data: [CFString: Any] = [kSecValueData: Data(key.utf8)]
        var status = store.update(query, with: data)
        if status == errSecItemNotFound { status = store.add(query.merging(data) { $1 }) }
        guard status == errSecSuccess else { throw Failure(status: status, account: account) }
    }

    /// Removes the key, if there is one.
    func remove() throws {
        let status = store.delete(query)
        guard status == errSecSuccess || status == errSecItemNotFound else { throw Failure(status: status, account: account) }
    }
}

/// The calls a `Keychain` makes of what holds its items, by macOS's own attributes and statuses.
protocol KeychainStore: Sendable {
    /// What `query` asks for of the one item it names.
    func find(_ query: [CFString: Any]) -> (status: OSStatus, found: [CFString: Any])
    func add(_ item: [CFString: Any]) -> OSStatus
    func update(_ query: [CFString: Any], with changes: [CFString: Any]) -> OSStatus
    func delete(_ query: [CFString: Any]) -> OSStatus
}

/// The user's login Keychain. Nothing else of the app calls macOS's Keychain.
struct LoginKeychain: KeychainStore {
    func find(_ query: [CFString: Any]) -> (status: OSStatus, found: [CFString: Any]) {
        var item: CFTypeRef?
        let status = SecItemCopyMatching(query.merging([kSecMatchLimit: kSecMatchLimitOne]) { $1 } as CFDictionary, &item)
        return (status, item as? [CFString: Any] ?? [:])
    }

    func add(_ item: [CFString: Any]) -> OSStatus { SecItemAdd(item as CFDictionary, nil) }

    func update(_ query: [CFString: Any], with changes: [CFString: Any]) -> OSStatus {
        SecItemUpdate(query as CFDictionary, changes as CFDictionary)
    }

    func delete(_ query: [CFString: Any]) -> OSStatus { SecItemDelete(query as CFDictionary) }
}
