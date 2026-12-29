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
    /// The reasoning effort chosen for each model, by its ID; none for its default.
    static let efforts = "efforts"
    /// The launch options set, by flag (`ServeSettings`).
    static let launchOptions = "launchOptions"
    static let startsLastModel = "startsLastModel"
    /// The server and the download the app runs (`ChildRecord`), kept until they exit, to stop
    /// them on the next launch should the app quit without stopping them.
    static let serverPID = "serverPID"
    static let installerPID = "installerPID"
    /// The port of the server an app before 1.6 kept beside its ID alone (`Server.stopLeftover`).
    static let olderServerPort = "serverPort"
}

/// How a model starts. The API key reaches the server in its environment, never its command line.
struct ServeSettings: Equatable {
    static let defaultPort = 8000

    /// The value of each option set, by its flag: "true" for a switch that is on, the value
    /// `splash serve` takes otherwise.
    var values: [String: String] = [:]
    var apiKey: String?
    /// The files chosen for the model: a vision projector for model files on this Mac, and a draft.
    var projector: String?
    var draft: String?
    var lora: String?
    /// A template overrides rendering at launch, for both local and downloaded models.
    var chatTemplate: String?
    /// Whether the model takes `--weights`, which can help a start that ran out of memory (`Server.problem`).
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
    /// Finish thinking was a switch in earlier versions: one kept on is Always. They took any Max total requests: one too
    /// large becomes the largest.
    static func current(_ defaults: UserDefaults) -> ServeSettings {
        var kept = defaults.dictionary(forKey: Preference.launchOptions) as? [String: String] ?? [:]
        if kept["--strict-thinking"] == "true" { kept["--strict-thinking"] = "on" }
        if let size = kept["--queue-size"].flatMap(Int.init), size > mostQueueSize { kept["--queue-size"] = String(mostQueueSize) }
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

    /// The ID the API reports for the model files at `path`, made of their name as the server makes it.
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

    /// The options a start of a model of `family` passes: not those it does not take, nor those at its own default.
    func usable(by family: ModelFamily) -> ServeSettings {
        let listed = Dictionary(uniqueKeysWithValues: values.map { ($0.key, family.listed($0.key, $0.value)) })
        return ServeSettings(values: listed.filter { family.takes($0.key, $0.value) && family.standard($0.key) != $0.value },
                             apiKey: apiKey, projector: projector, draft: draft, lora: lora, chatTemplate: chatTemplate)
    }

    /// When a selection has no record, let serve prepare it unless the family can change
    /// what we pass. Thinking also depends on the model’s own template.
    func needsLocalPreparation(_ families: some Sequence<ModelFamily>) -> Bool {
        let unknown = ModelFamily.unknown.weights(quantizable: nil)
        return self[ModelFamily.effort] != nil || usable(by: unknown).values != values
            || families.contains { usable(by: $0).values != values }
    }

    /// With the options a model of `family` can use back at their defaults.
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

    /// What the menu offers besides the default's 4: 32 and 64 only past 36 GB, as every lane takes memory.
    static func concurrencyLimits(memory: Int) -> [Int] {
        [1, 2, 8, 16, 32, 64].filter { $0 <= 16 || memory > 36 }
    }

    /// The requests `splash serve` runs at once by default and at the most
    /// (`--max-concurrent-requests`), the fewest its automatic `--queue-size` admits and the most it takes.
    static let defaultConcurrentRequests = 4
    static let mostConcurrentRequests = 64
    static let leastQueueSize = 32
    static let mostQueueSize = 3000
}

/// An option of the Server screen; `all` leaves out those the app sets, those of one model, and `--reasoning-effort`.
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

    /// What its menu offers for a model of `family`: the values its models take, nil the default, which stands first
    /// under the option's own name for it where it is none of them.
    func choices(for family: ModelFamily) -> [(value: String?, title: String)] {
        guard case .choice(let standard, let all, _) = kind else { return [] }
        let levels = flag == ModelFamily.effort ? family.reasoning?.levels : nil
        let choices = (levels ?? all.filter { family.takes(flag, $0.value) })
            .map { (value: $0.value == family.standard(flag) ? nil : $0.value, title: $0.title) }
        return choices.contains { $0.value == nil } ? choices : [(value: nil, title: standard)] + choices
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

/// What a chat template makes of the efforts: whether a request naming none thinks, those it renders apart, its default, and
/// whether none turns the thinking off.
struct ModelReasoning: Decodable, Hashable, Sendable {
    /// Nil where the model decides.
    var thinks: Bool?
    /// Least first, without none; empty where thinking is only on or off.
    var efforts: [String] = []
    /// The one of `efforts` that a request naming none gets, nil for none of them; the menus read `initial`.
    var standard: String?
    /// False where the model thinks at every effort; nil where its record doesn't say.
    var off: Bool?

    enum CodingKeys: String, CodingKey {
        case thinks, efforts, standard = "default", off
    }

    /// The menus' choices, from the most effort to none, where the model takes that; medium stands for all that render alike.
    var levels: [(value: String, title: String)] {
        (efforts.isEmpty ? [(value: "medium", title: "Thinking")] : efforts.reversed().map { (value: $0, title: Self.title($0)) })
            + (off == false ? [] : [(value: "none", title: Self.title("none"))])
    }

    /// The effort of `levels` that a request naming none gets; nil where that is none of them.
    var initial: String? { thinks == false ? "none" : efforts.isEmpty ? "medium" : standard }

    /// What `levels` lists `effort` as: any that turns on a thinking that is only on or off, as medium, and none as the
    /// least where the model always thinks.
    func level(_ effort: String) -> String {
        if effort == "none" { return off == false ? efforts.first ?? effort : effort }
        return efforts.isEmpty ? "medium" : effort
    }

    static func title(_ effort: String) -> String {
        switch effort {
        case "none": "No Thinking"
        case "xhigh": "Extra High"
        default: effort.capitalized
        }
    }
}

/// What the models of one family make of the launch options, as `install/families.py` reports it.
struct ModelFamily: Decodable, Equatable, Sendable {
    var unusable: Set<String> = []
    var contextTokens: Int?
    var maxContextTokens: Int?
    /// The repositories of the drafts the family named before its own, as `former_drafts`: an
    /// installation of one awaits the family's (`AppState.awaitingDraft`); nil for a family not known.
    var formerDrafts: [String]?
    /// How many kinds of source its vision tower loads from (`InstalledModel.refusedTowerSources`); nil for a family not known.
    var towerSources: Int?
    /// Its models' default `--activations`; nil for a family not known, whose is the engine's, Auto.
    var activations: String?
    /// The sampling a request of its models gets where it names none, by setting (`temperature`,
    /// `top_p`, `top_k`, `min_p`): its publisher's; nil for a family not known.
    var sampling: [String: Double]?
    /// The `--kv-format` values its models take: int8 and bf16, and a format the family was trained
    /// with; nil for a family not known, whose models take int8 and bf16.
    var kvFormats: [String]?

    // Offer the Loop download and file caches only after identifying a compatible family.
    static let unknown = ModelFamily(unusable: ["--loop-adapter", "--expert-file-cache", "--ple-file-cache"])

    enum CodingKeys: String, CodingKey {
        case formerDrafts = "former_drafts", towerSources = "tower_sources"
        case unusable, contextTokens = "context_tokens", maxContextTokens = "max_context_tokens", activations, sampling
        case kvFormats = "kv_formats"
    }

    /// The model picked's reasoning, where its record says it (`thinking`); nil for a family alone.
    var reasoning: ModelReasoning?

    /// The option that sets how much a model thinks for requests that don't say.
    static let effort = "--default-reasoning-effort"

    /// This family for a model whose chat template makes `reasoning` of the efforts.
    func thinking(_ reasoning: ModelReasoning?) -> ModelFamily {
        var family = self
        family.reasoning = reasoning
        return family
    }

    /// What its models start with where `flag` is not set, for an option whose default is theirs; nil for any other.
    func standard(_ flag: String) -> String? {
        switch flag {
        case "--activations": activations ?? "auto"
        case Self.effort: reasoning?.initial
        default: nil
        }
    }

    /// What its menu lists a `value` kept for `flag` as: for Thinking, the model's level (`ModelReasoning.level`).
    func listed(_ flag: String, _ value: String) -> String {
        flag == Self.effort ? reasoning?.level(value) ?? value : value
    }

    /// Only a model with weights that `--weights auto` loads otherwise can use `--weights`.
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
    /// for Thinking, one of the levels of the model picked.
    func takes(_ flag: String, _ value: String) -> Bool {
        guard uses(flag), refusal(flag, value) == nil else { return false }
        guard flag == Self.effort, let reasoning else { return true }
        return reasoning.levels.contains { $0.value == value }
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
            help: "Memory for the per-layer n-gram embedding table of Qwen3.8-Flash-Next and Qwen4-35B-A3B, or the token table of Mistral 5 Nano; the rest is read from the SSD. All loads the whole table: 11.5 GB for Qwen4-35B-A3B's 4-bit GGUF, 28.8 GB for Flash-Next's.",
            section: .memory, kind: .choice(standard: "Auto", choices: [("off", "All")], custom: size(example: "2G"))),
        LaunchOption(
            flag: "--ple-file-cache", title: "PLE file cache",
            help: "Caching PLE rows can speed up repeated SSD reads. Auto uses it for eligible MLX models on Macs with at least 48 GB when memory allows. \(fileCacheMemory)",
            section: .memory, kind: .choice(standard: "Auto", choices: [("on", "On"), ("off", "Off")], custom: nil),
            requires: [Requirement("Choose Auto or a size for “PLE table”.") { $0["--ple-memory"] != "off" }]),
        LaunchOption(
            flag: "--sparse-kv-memory", title: "Sparse KV cache",
            help: "Memory for the sparse-attention KV blocks Qwen3.8-Flash-Next and Qwen4-35B-A3B read back from the SSD. A size below its floor is refused.",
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
            help: "Keep the SSD cache, encrypted, when the model stops so the next session can reuse it.",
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
            flag: "--expert-top-p", title: "Expert route top-p",
            help: "Keep only the highest-weight MoE experts whose weights reach this share of the top-k mass, then renormalize. Off keeps every routed expert.",
            section: .inference,
            kind: .choice(standard: "Off", choices: [("0.9", "0.9"), ("0.85", "0.85"), ("0.8", "0.8")],
                          custom: Value(prompt: "0.85", message: "A number in (0, 1], such as 0.85.",
                                        parse: { Double($0.trimmingCharacters(in: .whitespaces))
                                            .flatMap { $0.isFinite && $0 >= 1e-37 && $0 <= 1 ? String($0) : nil } }))),
        LaunchOption(
            flag: "--expert-min-k", title: "Minimum routed experts",
            help: "Minimum routed experts kept per token when expert route top-p prunes tail experts.",
            section: .inference,
            kind: .choice(standard: "Default", choices: [("2", "2"), ("4", "4")],
                          custom: Value(prompt: "4", message: "A whole number, 1 or more.",
                                        parse: whole(upTo: Int(UInt32.max))))),
        LaunchOption(
            flag: "--loop-pass-top-k", title: "Looped pass top-k cap",
            help: "Cap routed experts per token on looped passes after pass 0, leaving attention and recurrent mixers intact.",
            section: .inference,
            kind: .choice(standard: "Unlimited", choices: [("4", "4"), ("6", "6")],
                          custom: Value(prompt: "4", message: "A whole number, 1 or more.",
                                        parse: whole(upTo: Int(UInt32.max))))),
        LaunchOption(
            flag: "--verify-rows", title: "Prefer repeatable output",
            help: "Verify a fixed number of drafted tokens at each step. This can slow replies. Changes in cache or workload can still affect output.",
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
            help: "Auto uses 8-bit activations for some operations on M5 and newer Macs to improve speed. There it also rounds the residual streams of Qwen4 and Qwen3.8-Flash-Next. Choose 16-bit to avoid this loss of precision.",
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
                          choices: ["none", "minimal", "low", "medium", "high", "xhigh", "max"].map { ($0, ModelReasoning.title($0)) },
                          custom: nil)),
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
            kind: .text(Value(prompt: "temperature=0.7", message: "", parse: { samplingDefaults($0) }), list: true)),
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
                          custom: Value(prompt: "64", message: "A whole number up to \(ServeSettings.mostQueueSize.formatted()); the server raises one below Max concurrent requests to them. Auto is twice those, at least \(ServeSettings.leastQueueSize).",
                                        parse: whole(upTo: ServeSettings.mostQueueSize)))),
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

    /// A size typed in: a number with K, M or G, or bytes as `splash serve` takes them, from a million on.
    private static func size(example: String) -> Value {
        Value(prompt: example, message: "A size with K, M or G, such as \(example).",
              parse: { text in
                  let value = text.trimmingCharacters(in: .whitespaces).uppercased().replacing(/\s+/, with: "")
                  return value.wholeMatch(of: /\d+(\.\d+)?[KMG]|\d{7,}/) != nil ? value : nil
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

    /// Pairs of a sampling setting and a number, or nil; the server refuses a value out of range.
    private static let samplingDefaults: @Sendable (String) -> String? = { text in
        let pairs = items(text)
        let valid = pairs.allSatisfy { pair in
            let parts = pair.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
            guard parts.count == 2, (Sampling.main + Sampling.more).contains(where: { $0.name == parts[0] }) else { return false }
            return parts[0] == "top_k" ? Int(parts[1]) != nil : Double(parts[1]) != nil
        }
        return !pairs.isEmpty && valid ? pairs.joined(separator: ", ") : nil
    }

    /// A whole number typed in, from 1 to `most`.
    private static func whole(upTo most: Int = .max) -> @Sendable (String) -> String? {
        { Int($0.trimmingCharacters(in: .whitespaces)).flatMap { (1...most).contains($0) ? String($0) : nil } }
    }
}

/// The settings of `--sampling-default`, a field each on the Server page, kept as name=value pairs split at commas.
enum Sampling {
    struct Setting: Identifiable, Sendable {
        let name: String
        let title: String
        let help: String
        /// The value that leaves the model's choice as it is, which a family that publishes none has.
        let neutral: String
        /// Whether the server takes a number for it.
        let accepts: @Sendable (Double) -> Bool
        var id: String { name }
    }

    /// Those shown first, whose defaults a model's family publishes.
    static let main = [
        Setting(name: "temperature", title: "Temperature", help: "How freely the model picks its words: 0 always takes the likeliest, higher values vary more.",
                neutral: "1", accepts: { 0...2 ~= $0 }),
        Setting(name: "top_p", title: "Top P", help: "Picks only among the likeliest words that together make up this share of the probability.",
                neutral: "1", accepts: { $0 > 0 && $0 <= 1 }),
        Setting(name: "top_k", title: "Top K", help: "Picks only among this many of the likeliest words; 0 sets no limit.",
                neutral: "0", accepts: { $0 >= -1 && $0 == $0.rounded() }),
    ]
    /// The others, under More sampling options.
    static let more = [
        Setting(name: "presence_penalty", title: "Presence penalty", help: "Makes words already used less likely, however often they were.",
                neutral: "0", accepts: { -2...2 ~= $0 }),
        Setting(name: "frequency_penalty", title: "Frequency penalty", help: "Makes words less likely the more often they were used.",
                neutral: "0", accepts: { -2...2 ~= $0 }),
        Setting(name: "repetition_penalty", title: "Repetition penalty", help: "Divides the likelihood of words already in the conversation; 1 changes nothing.",
                neutral: "1", accepts: { $0 > 0 }),
        Setting(name: "min_p", title: "Min P", help: "Drops words less likely than this share of the likeliest one.",
                neutral: "0", accepts: { 0...1 ~= $0 }),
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

    /// What `setting`'s empty field shows: the value `family` gives it, or that the model's default applies.
    static func placeholder(_ setting: Setting, _ family: ModelFamily) -> String {
        guard let value = family.sampling?[setting.name] else {
            return main.contains { $0.name == setting.name } ? "Model’s Default" : setting.neutral
        }
        if setting.name == "top_k", value <= 0 { return "Off" }
        return Int(exactly: value).map(String.init) ?? String(value)
    }
}

/// `--gpu-share`, in percent; the lowest preset is the server's LEAST_GPU_SHARE_PERCENT.
enum GpuShare {
    static let least = 50
    static let presets = [(value: "75", title: "Balanced"), (value: String(least), title: "Power Saver")]
}

/// `--cache-history-spacing`, in tokens: serve_options.py's default and floor, which a test holds these to.
enum HistorySpacing {
    static let standard = 8192
    static let floor = 4096
}

/// `--decode-gap`, in milliseconds: serve_options.py's default and the engine's loop-stall budget, which a test pins.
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

    /// The most context `splash serve` takes, its MAX_CONTEXT_TOKENS, which a test holds this to.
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

/// Where the API key is kept.
protocol KeyStore: Sendable {
    /// The key kept, or nil for none; throws where the store doesn't give it.
    func read() throws -> String?
    /// Keeps `key` in place of the one kept; nil or empty removes it.
    func write(_ key: String?) throws
}

/// An item of the login Keychain, which can refuse both, as when access to it is denied.
struct Keychain: KeyStore {
    /// The app's own.
    static let app = Keychain(service: "Splash")

    let service: String
    var account = "API key"

    /// Why the Keychain didn't read or keep the key.
    struct Failure: LocalizedError {
        let status: OSStatus
        var errorDescription: String? { SecCopyErrorMessageString(status, nil) as String? ?? "Keychain error \(status)." }
    }

    private var query: [CFString: Any] {
        [kSecClass: kSecClassGenericPassword, kSecAttrService: service, kSecAttrAccount: account]
    }

    func read() throws -> String? {
        var item: CFTypeRef?
        let status = SecItemCopyMatching(query.merging([kSecReturnData: true, kSecMatchLimit: kSecMatchLimitOne]) { $1 } as CFDictionary, &item)
        if status == errSecItemNotFound { return nil }
        guard status == errSecSuccess, let data = item as? Data else { throw Failure(status: status) }
        return String(decoding: data, as: UTF8.self)
    }

    func write(_ key: String?) throws {
        var status: OSStatus
        if let key, !key.isEmpty {
            let data: [CFString: Any] = [kSecValueData: Data(key.utf8)]
            status = SecItemUpdate(query as CFDictionary, data as CFDictionary)
            if status == errSecItemNotFound { status = SecItemAdd(query.merging(data) { $1 } as CFDictionary, nil) }
        } else {
            status = SecItemDelete(query as CFDictionary)
            if status == errSecItemNotFound { status = errSecSuccess }
        }
        guard status == errSecSuccess else { throw Failure(status: status) }
    }
}
