import SwiftUI

/// The Server's tab of the image and video models: those on this Mac, one of them picked, and those
/// to download.
struct GenerationSections: View {
    @Environment(AppState.self) private var state
    @Binding var download: DownloadTarget?
    @Binding var signIn: SignIn?

    var body: some View {
        let installing = state.installs(in: .media), available = state.availableGenerationModels
        let failed = [state.page, state.comfyUI].filter { $0.failure != nil }
        Group {
            if !failed.isEmpty {
                GroupedSection {
                    ForEach(failed, id: \.tool) { run in
                        NoticeRow(title: run.failure?.title ?? "", message: run.failure?.message ?? "",
                                  log: run.tool == .create ? .page : .comfyUI, dismiss: run.dismissFailure,
                                  action: ("Try Again", { run.openAgain() }))
                    }
                } header: {
                    EmptyView()
                }
            }
            if installing {
                GroupedSection {
                    InstallerNotices(signIn: $signIn)
                    if state.installer.running { DownloadRow() }
                } header: {
                    EmptyView()
                }
            }
            if !state.generationModels.isEmpty {
                GroupedSection {
                    ForEach(state.generationModels, id: \.self) { GenerationModelRow(model: $0) }
                } header: {
                    SectionTitle(text: "On This Mac")
                } footer: {
                    if let sharing = state.generationModelsSharing { Text(sharing) }
                }
            }
            GroupedSection {
                ForEach(available, id: \.self) { AvailableGenerationModelRow(model: $0) }
            } header: {
                if !available.isEmpty { SectionTitle(text: "Available to Download") }
            } footer: {
                OtherModels(local: false, download: $download, signIn: $signIn)
            }
        }
        .transition(Motion.comingAndGoing)
        .animation(Motion.settle, value: Layout(installed: state.installedGenerationParts.map(\.id),
                                                installer: installing ? state.installerLayout : nil,
                                                failed: failed.map(\.tool)))
    }

    /// What the tab holds, which animates it.
    private struct Layout: Equatable {
        var installed: [String]
        var installer: InstallerLayout?
        var failed: [MediaTool]
    }
}

/// Under the image and video models: the one picked, and what makes images and videos with it, the
/// page in the browser and the user's ComfyUI, with which of them runs and Stop.
struct GenerationBar: View {
    @Environment(AppState.self) private var state
    let model: GenerationModel

    var body: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(state.name(of: model)).font(.headline)
                Text(state.toolStatus ?? model.about).font(.callout).foregroundStyle(.secondary)
            }
            Spacer()
            HStack(spacing: 12) {
                if state.page.running || state.comfyUI.running {
                    Button("Stop") { state.stopTools() }
                        .help("Stops what runs. What was made on the page goes with it")
                        .disabled([state.page, state.comfyUI].allSatisfy { !$0.running || $0.phase == .stopping })
                }
                comfyUI
                    .disabled(state.comfyUI.phase == .starting || state.comfyUI.phase == .stopping)
                    .help("Opens your ComfyUI with Splash in it, on this model’s workflow")
                Button("Generate in Browser") { state.open(.create) }
                    .buttonStyle(.borderedProminent)
                    .disabled(state.page.phase == .starting || state.page.phase == .stopping)
                    .help("Opens a page to make images and videos with this model")
            }
            .fixedSize()
            .disabled(!state.ready)
        }
        .pageBar()
        // Its words and buttons change at once, as the language models' bar's do.
        .transaction { $0.animation = nil }
    }

    /// Opens ComfyUI, on the one of the model's workflows that the user picks where it has several.
    @ViewBuilder private var comfyUI: some View {
        let workflows = model.workflows
        if workflows.count > 1 {
            PopupMenu(items: workflows.map { PopupItem(id: $0.name, title: title(of: $0)) }, chosen: nil, above: true) { choice in
                state.open(.comfyui, workflow: workflows.first { $0.name == choice })
            } label: {
                HStack(spacing: 4) {
                    Text("Open ComfyUI")
                    MenuChevron()
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
            }
        } else {
            Button("Open ComfyUI") { state.open(.comfyui) }
        }
    }

    /// What `workflow` makes, and what it takes to download first, which ComfyUI offers.
    private func title(of workflow: GenerationModel.Workflow) -> String {
        guard workflow.references, let part = state.generationCatalog.parts(of: model).last else { return workflow.title }
        let missing = state.generationCache.missing(of: part.files)
        return missing > 0 ? "\(workflow.title) (\(Format.size(missing)) to Download)" : workflow.title
    }
}

/// The image and video models of the Server page: what is on this Mac, and what downloading or
/// deleting one comes to.
extension AppState {
    /// The one picked: the last one picked while it is on this Mac, else the first one listed.
    var generationSelection: GenerationModel? {
        get {
            access(keyPath: \.generationSelection)
            let picked = defaults.string(forKey: Preference.generationModel)
            return generationModels.first { $0.id == picked } ?? generationModels.first
        }
        set { withMutation(keyPath: \.generationSelection) { defaults.set(newValue?.id, forKey: Preference.generationModel) } }
    }

    /// Those on this Mac, each part by itself. One installed by an ID this release has no model
    /// for, as a development build had, is left out.
    var installedGenerationParts: [GenerationModel] {
        generationCatalog.models.filter { model in arriving == model.id || listedModels.contains { $0.id == model.id } }
    }

    /// Those of them with a row, a video model of which only the part for references is there among
    /// them.
    var generationModels: [GenerationModel] {
        generationCatalog.models.filter { !$0.isPart && !parts(of: $0).isEmpty }.sorted { $0.title < $1.title }
    }

    /// The parts of `model` on this Mac.
    func parts(of model: GenerationModel) -> [GenerationModel] {
        generationCatalog.parts(of: model).filter(installedGenerationParts.contains)
    }

    /// Those to download: in INT8, and as with the chat models none of which another variant is
    /// here.
    var availableGenerationModels: [GenerationModel] {
        generationCatalog.models.filter { model in
            model.weights == "INT8" && !model.isPart && model.id != installer.model
                && !installedGenerationParts.contains { $0.title == model.title }
        }
    }

    /// The name to show for `model`; its weights tell two variants that have a row apart, and their
    /// parts.
    func name(of model: GenerationModel) -> String {
        let variants = generationModels.count { generationCatalog.parts(of: $0).contains { $0.title == model.title } }
        return variants > 1 ? "\(model.title) (\(model.weights))" : model.title
    }

    /// Under the name of `model`, one on this Mac: its ID, its size, and whether it makes videos from
    /// references.
    func detail(of model: GenerationModel) -> String {
        let parts = parts(of: model), installed = parts.first ?? model
        return ([installed.id, Format.size(files(of: parts).bytes),
                 parts.count > 1 ? "with video from pictures" : installed != model ? "video from pictures only" : nil] as [String?])
            .compactMap { $0 }.joined(separator: " · ")
    }

    /// The files that `models` have on this Mac, what some of their steps need among them.
    func files(of models: [GenerationModel]) -> Set<GenerationFile> {
        Set(models.flatMap { model in
            let lacks = lackingSteps(of: model)
            return model.later.filter { !lacks.contains($0.key) }.values.reduce(model.files) { $0.union($1) }
        })
    }

    /// The numbers of steps whose files `model`, one on this Mac, lacks.
    func lackingSteps(of model: GenerationModel) -> [Int] {
        let has = listedModels.first { $0.id == model.id }?.steps ?? []
        return model.later.keys.filter { !has.contains($0) }.sorted()
    }

    /// What those on this Mac that share files share, which the Hugging Face cache holds once, and
    /// what they take together, those that share the same in a sentence each; nil where none share
    /// any.
    var generationModelsSharing: String? {
        let held = { (model: GenerationModel) in self.files(of: self.parts(of: model)) }
        let groups = generationModels.map { model in
            generationModels.filter { !held($0).isDisjoint(with: held(model)) }
        }.reduce(into: [[GenerationModel]]()) { if $1.count > 1, !$0.contains($1) { $0.append($1) } }
        let sentences = groups.map { models in
            let together = files(of: models.flatMap(parts(of:))).bytes
            let shared = models.reduce(-together) { $0 + held($1).bytes }
            return "\(names(of: models)) share \(Format.size(shared)). "
                + "Together they take \(Format.size(together))."
        }
        return sentences.isEmpty ? nil : sentences.joined(separator: " ")
    }

    private func names(of models: [GenerationModel]) -> String {
        models.map(name(of:)).formatted(.list(type: .and))
    }

    /// What deleting `model` with its parts frees, and which of the other models keep what they
    /// share with it.
    func deletion(of model: GenerationModel) -> String {
        let parts = parts(of: model), gone = files(of: parts), rest = installedGenerationParts.filter { !parts.contains($0) }
        let shared = gone.intersection(files(of: rest)).bytes, freed = gone.bytes - shared
        let keepers = generationModels.filter { !files(of: self.parts(of: $0).filter(rest.contains)).isDisjoint(with: gone) }
        return "This removes \(Format.size(freed)) from the Hugging Face cache used by the splash command and other apps."
            + (keepers.isEmpty ? "" : " \(names(of: keepers)) "
                + "\(keepers.count == 1 ? "keeps" : "keep") the \(Format.size(shared)) they share.")
    }

    /// What downloading `model` takes: the bytes of its files that are not on this Mac.
    func downloadSize(of model: GenerationModel) -> String {
        let missing = generationCache.missing(of: model.files)
        return missing > 0 ? Format.size(missing) : "already downloaded"
    }

    /// Why the disk has no room for those of `files`, a model's, that are not on this Mac; nil
    /// where it has.
    func shortage(of files: Set<GenerationFile>) -> String? {
        let shortage = generationCache.missing(of: files) - generationCache.room
        return shortage > 0 ? "Needs \(Format.size(shortage)) more space." : nil
    }
}

/// An image or video model on this Mac, to pick for the bar under it: its name, its ID and size,
/// and whether it makes videos from references. It runs apart from the app, and has no updates to check for: a release of Splash
/// names its files (`install/generation_models.py`).
struct GenerationModelRow: View {
    @Environment(AppState.self) private var state
    let model: GenerationModel
    @State private var hovering = false
    /// Whether the question asks to delete `doomed`: the model, or its references' part alone.
    @State private var deleting = false
    @State private var doomed: GenerationModel?

    var body: some View {
        let parts = state.parts(of: model), name = state.name(of: model)
        // What it is installed as: itself, or its references' part where that alone is there.
        let installed = parts.first ?? model
        let detail = state.detail(of: model), selected = state.generationSelection == model
        Button { state.generationSelection = model } label: {
            HStack(spacing: 8) {
                RowLabel(name: name, detail: detail)
                Spacer()
                // Room for the menu's button, and the check, as in a chat model's row.
                Color.clear.frame(width: 24, height: 24)
                Image(systemName: "checkmark")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(.tint)
                    .frame(width: 16)
                    .opacity(selected ? 1 : 0)
                    .animation(selected ? Motion.quick : nil, value: selected)
            }
        }
        .buttonStyle(.hoverRow(hovered: hovering))
        .overlay(alignment: .trailing) { if hovering { RowMenuButton(trailing: 8 + 16 + 8) { actions(installed, parts) } } }
        .onHover { hovering = $0 }
        .hoverRowAligned()
        .accessibilityLabel("\(name), \(detail)")
        .accessibilityAddTraits(selected ? .isSelected : [])
        .contextMenu { actions(installed, parts) }
        .modifier(DeleteQuestion(model: (doomed ?? installed).id, message: state.deletion(of: doomed ?? installed), asked: $deleting))
    }

    @ViewBuilder private func actions(_ installed: GenerationModel, _ parts: [GenerationModel]) -> some View {
        CopyModelID(id: installed.id)
        Link("License", destination: model.license)
        Divider()
        ForEach(state.lackingSteps(of: installed), id: \.self) { steps in
            download("Files for \(steps) Steps", installed.later[steps] ?? []) { state.download(installed.id, steps: steps) }
        }
        if installed == model, let references = state.generationCatalog.parts(of: model).last, !parts.contains(references) {
            download("Video from Pictures", references.files) { state.download(references.id) }
        }
        if parts.count > 1 {
            Button("Delete Video from Pictures…", role: .destructive) { (doomed, deleting) = (parts[1], true) }
                .disabled(!state.canDelete(parts[1].id))
        }
        Button("Delete…", role: .destructive) { (doomed, deleting) = (installed, true) }
            .disabled(!state.canDelete(installed.id))
    }

    /// Gets what the model lacks, `files`, by `run`, or says that the disk has no room for it.
    /// Files that are all here, as another model's, are only installed.
    @ViewBuilder private func download(_ what: String, _ files: Set<GenerationFile>, run: @escaping () -> Void) -> some View {
        let missing = state.generationCache.missing(of: files), shortage = state.shortage(of: files)
        Button(missing > 0 ? "Download \(what) (\(Format.size(missing)))" : "Install \(what)", action: run)
            .disabled(!state.ready || state.installer.running || shortage != nil)
        shortage.map { Text($0) }
    }
}

/// An image or video model to download: its name, and under it what it makes, who may use it where
/// not everyone may, its size, and that the disk has no room for it.
struct AvailableGenerationModelRow: View {
    @Environment(AppState.self) private var state
    let model: GenerationModel

    var body: some View {
        let shortage = state.shortage(of: model.files)
        LabeledContent {
            // One whose files are all here is only installed.
            Button(state.generationCache.missing(of: model.files) > 0 ? "Download" : "Install") { state.download(model.id) }
                .disabled(state.installer.running || !state.ready || shortage != nil)
                .help(state.downloadStatus.map { "One at a time: \($0)" } ?? "")
        } label: {
            VStack(alignment: .leading, spacing: 4) {
                RowLabel(name: model.title, detail: [model.about, model.shortNotice, state.downloadSize(of: model)]
                    .compactMap { $0 }.joined(separator: " · "))
                shortage.map(ShortageLabel.init)
            }
        }
        .help(model.id)
        .contextMenu { CopyModelID(id: model.id) }
    }
}

/// What there is to know of `model`, one whose ID is typed in to be downloaded.
struct GenerationDetails: View {
    @Environment(AppState.self) private var state
    let model: GenerationModel

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("\(model.about) · \(state.downloadSize(of: model))")
            state.shortage(of: model.files).map(ShortageLabel.init)
            Text("\(model.notice). [License](\(model.license.absoluteString))")
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

private struct ShortageLabel: View {
    let text: String

    var body: some View {
        Label {
            Text(text).foregroundStyle(.secondary)
        } icon: {
            Image(systemName: "exclamationmark.triangle.fill").symbolRenderingMode(.multicolor)
        }
        .font(.callout)
    }
}
