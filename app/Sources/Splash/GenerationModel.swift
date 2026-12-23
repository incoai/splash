import Foundation

/// A file that the installer takes from Hugging Face for an image or video model. The Hugging Face
/// cache holds it once for all the models made of it.
struct GenerationFile: Hashable {
    /// REPOSITORY@COMMIT.
    let source: String
    let name: String
    let bytes: Int64

    /// Its repository's folder in a Hugging Face cache.
    var folder: String { "models--\(source.prefix { $0 != "@" }.replacing("/", with: "--"))" }
}

extension Set<GenerationFile> {
    var bytes: Int64 { reduce(0) { $0 + $1.bytes } }
}

/// An image or video model, in the weights it is stored in, INT8 or BF16: each is installed by
/// itself, by the ID that `splash generate --model` and the installer have for it.
struct GenerationModel: Hashable, Decodable {
    let id: String
    /// Its name, in either weights.
    let title: String
    let weights: String
    let video: Bool
    /// Whether it takes references: of the images it edits, or to make a video from.
    let references: Bool
    /// Its maker's models, by the name an installation's record has for them.
    let family: String
    /// Who may use it, in a sentence, and where its license is.
    let notice: String
    let license: URL
    let files: Set<GenerationFile>
    /// What only so many of its steps need, by their number: it is no part of the model until they
    /// are first asked for.
    let later: [Int: Set<GenerationFile>]

    /// Whether it is what another model makes videos from references with: installed and deleted
    /// apart, and shown as a part of that one.
    var isPart: Bool { video && references }

    private enum CodingKeys: CodingKey {
        case id, title, weights, video, references, family, notice, license, files, later
    }

    init(from decoder: any Decoder) throws {
        /// Each file's bytes, by its name, by its source.
        typealias Listed = [String: [String: Int64]]
        func files(_ listed: Listed) -> Set<GenerationFile> {
            Set(listed.flatMap { source, files in files.map { GenerationFile(source: source, name: $0, bytes: $1) } })
        }
        let table = try decoder.container(keyedBy: CodingKeys.self)
        id = try table.decode(String.self, forKey: .id)
        title = try table.decode(String.self, forKey: .title)
        weights = try table.decode(String.self, forKey: .weights)
        video = try table.decode(Bool.self, forKey: .video)
        references = try table.decode(Bool.self, forKey: .references)
        family = try table.decode(String.self, forKey: .family)
        notice = try table.decode(String.self, forKey: .notice)
        license = try table.decode(URL.self, forKey: .license)
        self.files = files(try table.decode(Listed.self, forKey: .files))
        later = try table.decode([Int: Listed].self, forKey: .later).mapValues(files)
    }
}

/// What the app itself says of a model.
extension GenerationModel {
    /// What it makes.
    var about: String {
        if video { return references ? "Videos from images, videos and sounds" : "Videos with sound" }
        let images = references ? "Images and edits" : "Images"
        return ["Qwen-Image-2.1": "Images, edits, transparent backgrounds", "Ideogram-4.6": "Images, edits, lettering"][title] ?? images
    }

    /// A workflow of Splash's for ComfyUI (`comfyui/comfyui-splash/example_workflows`), by what it
    /// makes.
    struct Workflow: Hashable {
        let title: String
        let name: String
        /// Whether it makes a video from references, which takes the part for them.
        var references = false
    }

    /// Those of the model, the plain one first. None in 16 bits, as a workflow names its files.
    var workflows: [Workflow] {
        guard weights == "INT8" else { return [] }
        return switch title {
        case "MiniMax-H3":
            [Workflow(title: "Video", name: "MiniMax-H3-Video"),
             Workflow(title: "Video in 2 Steps, Faster", name: "MiniMax-H3-Video-Fast"),
             Workflow(title: "Video from First and Last Frame", name: "MiniMax-H3-Video-from-First-and-Last-Frame"),
             Workflow(title: "Video from Pictures", name: "MiniMax-H3-Video-from-Pictures", references: true)]
        case "Qwen-Image-2.1":
            [Workflow(title: "Image", name: "Qwen-Image-2.1-Turbo"), Workflow(title: "Edit an Image", name: "Qwen-Image-2.1-Turbo-Edit")]
        case "Ideogram-4.6":
            [Workflow(title: "Image", name: "Ideogram-4.6"), Workflow(title: "Edit an Image", name: "Ideogram-4.6-Edit")]
        case "Z-Image-Turbo", "MiniMax-H3-Image":
            [Workflow(title: "Image", name: title)]
        default: []
        }
    }

    /// `notice` in a few words, for a line that has more to say; nil where everyone may use it.
    var shortNotice: String? {
        ["MiniMax-H3": "Separate license in the EU, UK, South Korea and US",
         "Qwen-Image-2.1": "For research and evaluation only",
         "Ideogram-4.6": "Commercial use only under US$1M revenue"][family]
    }
}

/// The image and video models Splash runs, as the runtime's `install/generation-models.json` has
/// them: those in INT8 first, and of either weights those that make images, from the smallest
/// download on, then those for videos.
struct GenerationCatalog {
    let models: [GenerationModel]

    init(contentsOf url: URL) {
        let table = (try? Data(contentsOf: url)).flatMap { try? JSONDecoder().decode([GenerationModel].self, from: $0) } ?? []
        models = table.sorted { ($0.weights == "INT8" ? 0 : 1, $0.video ? 1 : 0, $0.isPart ? 1 : 0, $0.files.bytes)
            < ($1.weights == "INT8" ? 0 : 1, $1.video ? 1 : 0, $1.isPart ? 1 : 0, $1.files.bytes) }
    }

    /// The model of this ID, in any case, as the Hub takes one.
    subscript(id: String) -> GenerationModel? {
        models.first { $0.id.lowercased() == id.lowercased() }
    }

    /// Whether `model` makes images or videos rather than answers, one that only another release
    /// names too.
    func holds(_ model: InstalledModel) -> Bool { models.contains { $0.family == model.family } }

    /// `model` itself, and then what is installed apart of it.
    func parts(of model: GenerationModel) -> [GenerationModel] {
        let made = model.video && !model.isPart
        return [model] + models.filter { made && $0.isPart && $0.family == model.family && $0.weights == model.weights }
    }
}
