import AppKit
import Foundation
import SwiftUI
import Testing

@testable import Splash

extension GenerationModel {
    /// Those of this checkout, as `install/generation_models.py` names them.
    static let catalog = GenerationCatalog(contentsOf: Showcase.runtime.generationModels)
    static let zImage = catalog["Comfy-Org/Z-Image-Turbo"]!, ideogram = catalog["ideogram-ai/Ideogram-4.6-dev-Comfy"]!
    static let qwen = catalog["Comfy-Org/Qwen-Image-2.1:Turbo"]!, exactQwen = catalog["Comfy-Org/Qwen-Image-2.1:Turbo-BF16"]!
    static let image = catalog["Comfy-Org/MiniMax-H3-Image"]!
    static let video = catalog["Comfy-Org/MiniMax-H3"]!, exactVideo = catalog["Comfy-Org/MiniMax-H3:BF16"]!
    static let references = catalog["Comfy-Org/MiniMax-H3:Ref2VA"]!
    static let exactReferences = catalog["Comfy-Org/MiniMax-H3:Ref2VA-BF16"]!
}

/// The image and video models of the Server page: their variants and files, what they take, their
/// rows and their deletion.
@MainActor
@Suite(.serialized)
struct GenerationModelTests {
    static let cache = "from the Hugging Face cache used by the splash command and other apps."

    private func size(_ files: Set<GenerationFile>) -> String { Format.size(files.bytes) }

    /// The models are those of the installer's table, in the order they are offered in, found by
    /// their IDs in any case, and the app has a few words on each family's license. Without the
    /// table there are none.
    @Test func theyAreThoseOfTheInstaller() {
        let catalog = GenerationModel.catalog
        #expect(catalog.models.map { "\($0.title) \($0.weights)" } == ["INT8", "BF16"].flatMap { weights in
            ["Z-Image-Turbo", "Qwen-Image-2.1", "Ideogram-4.6", "MiniMax-H3-Image", "MiniMax-H3", "MiniMax-H3 from pictures"]
                .map { "\($0) \(weights)" }
        })
        for model in catalog.models {
            #expect(catalog[model.id.lowercased()] == model)
            #expect((model.shortNotice == nil) == (model.family == "Z-Image"), "\(model.family)")
        }
        #expect(catalog.models.prefix(6).map(\.about) == [
            "Images", "Images, edits, transparent backgrounds", "Images, edits, lettering", "Images and edits",
            "Videos with sound", "Videos from images, videos and sounds",
        ])
        #expect(catalog["Comfy-Org/MiniMax-H3:FP16"] == nil)
        #expect(GenerationCatalog(contentsOf: URL(filePath: "/none")).models.isEmpty)
    }

    /// A model's download is what the Hugging Face cache lacks of its files, whatever it has them
    /// of: another model, another tool or a download that was stopped. A file cut short is none.
    @Test func aDownloadIsWhatTheCacheLacks() async throws {
        let fake = try FakeRuntime("splash-lacks", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = fake.state()
        defer { state.quit() }
        let models = GenerationModel.catalog.models
        func missing(_ model: GenerationModel) -> Int64 { state.generationCache.missing(of: model.files) }
        await state.refresh().value
        // As the table has them.
        #expect(models.map(missing) == models.map(\.files.bytes) && missing(.zImage) == 14_592_710_386)
        let video = GenerationModel.video.files
        try fake.install(.video)
        await state.refresh().value
        #expect(models.map(missing) == models.map { $0.files.subtracting(video).bytes })
        #expect(missing(.video) == 0 && missing(.image) < GenerationModel.image.files.bytes)
        let whole = GenerationModel.qwen.files, qwen = whole.sorted { $0.bytes > $1.bytes }
        try fake.cache([qwen[0]])
        try fake.cache([qwen[1]], less: 1)
        await state.refresh().value
        #expect(state.downloadSize(of: .qwen) == size(whole.subtracting([qwen[0]])))
        try fake.cache(qwen)
        await state.refresh().value
        #expect(state.downloadSize(of: .qwen) == "already downloaded")
        #expect(missing(.ideogram) == GenerationModel.ideogram.files.subtracting(whole).bytes)
    }

    /// The disk has for a download what is free on the volume of the Hugging Face cache, and what
    /// the partial files of downloads that were stopped take, which the next one removes; what the
    /// cache has already takes none. It is looked at again as a download stops.
    @Test func aDownloadNeedsRoomForWhatIsMissing() async throws {
        let fake = try FakeRuntime("splash-room", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = fake.state(), cache = fake.cache
        defer { state.quit() }
        await state.launch()
        let whole = GenerationModel.video.files.bytes
        state.freeSpace = { $0.path == cache.path ? whole - 13_000_000 : 0 }
        try await state.relist()
        #expect(state.shortage(of: GenerationModel.video.files) == "Needs 13 MB more space."
            && state.shortage(of: GenerationModel.qwen.files) == nil)

        // As a download by the app leaves it: a file whole and one in part.
        let blobs = cache.appending(path: "models--Comfy-Org--MiniMax-H3/blobs")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try "import time\ntime.sleep(60)".write(to: fake.root.appending(path: "install/models.py"), atomically: true, encoding: .utf8)
        state.download(GenerationModel.video.id)
        try Data(count: 1 << 20).write(to: blobs.appending(path: "f0.1a.incomplete"))
        let audio = try #require(GenerationModel.video.files.first { $0.name.hasPrefix("vae/minimax_h3_audio") })
        try fake.cache([audio])
        state.installer.cancel()
        try await waitFor(!state.installer.running, "the download's end")
        await state.listed()
        #expect(state.shortage(of: GenerationModel.video.files) == nil && state.generationCache.room == whole - 13_000_000 + 1 << 20)
        #expect(state.generationCache.missing(of: GenerationModel.video.files) == whole - audio.bytes)
        // One of another tool, which the installer leaves.
        try Data(count: 1 << 20).write(to: blobs.appending(path: "f1.incomplete"))
        try await state.relist()
        #expect(state.generationCache.room == whole - 13_000_000 + 1 << 20)
        #expect(URL.temporaryDirectory.appending(path: "gone").freeSpace > 0, "the volume of a folder that is there")
    }

    /// The cache is where the Hugging Face library finds it, by the settings of the user's shell.
    @Test func theCacheIsWhereItsLibraryFindsIt() {
        let runtime = Runtime(root: URL(filePath: "/")), home = URL.homeDirectory.path
        for (settings, path) in [([:], "\(home)/.cache/huggingface/hub"),
                                 (["XDG_CACHE_HOME": "/caches"], "/caches/huggingface/hub"),
                                 (["XDG_CACHE_HOME": "/caches", "HF_HOME": "~/hf"], "\(home)/hf/hub"),
                                 (["HF_HOME": "/hf", "HUGGINGFACE_HUB_CACHE": "/old"], "/old"),
                                 (["HUGGINGFACE_HUB_CACHE": "/old", "HF_HUB_CACHE": "/Volumes/Models"], "/Volumes/Models")] {
            runtime.shellSettings.set(settings)
            #expect(runtime.huggingFaceCache.path == path)
        }
    }

    /// The Server lists a row for each image and video model there, MiniMax-H3's with its
    /// references as one, and none for an ID this release has no model for; it says what those that
    /// share files share, as much as its rows add up to beyond what they take, and what deleting
    /// each frees. None is a chat model.
    @Test func theyAreListedAsTheyAreOnDisk() async throws {
        let fake = try FakeRuntime("splash-listed", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = fake.state(), cache = Self.cache
        defer { state.quit() }
        func install(_ models: GenerationModel...) async throws {
            try? FileManager.default.removeItem(at: Runtime(root: fake.root).models)
            for model in models { try fake.install(model) }
            await state.refresh().value
        }
        try fake.install("Comfy-Org/MiniMax-H3:Pi-2", family: GenerationModel.video.family)
        await state.refresh().value
        #expect(state.generationModels.isEmpty && state.installed.isEmpty && state.availableGenerationModels.count == 5)
        try await install(.video)
        #expect(state.generationModels == [.video] && state.parts(of: .video) == [.video] && state.installed.isEmpty)
        #expect(state.displayName(of: GenerationModel.video.id) == "MiniMax-H3" && state.generationModelsSharing == nil)
        let (video, references, image) = (GenerationModel.video.files, GenerationModel.references.files, GenerationModel.image.files)
        let (qwen, ideogram) = (GenerationModel.qwen.files, GenerationModel.ideogram.files)
        #expect(state.deletion(of: .video) == "This removes \(size(video)) \(cache)")
        #expect(state.availableGenerationModels == [.zImage, .qwen, .ideogram, .image])
        try await install(.video, .references, .image, .qwen)
        #expect(state.generationModels == [.video, .image, .qwen] && state.parts(of: .video) == [.video, .references])
        let both = video.union(references), shared = size(both.intersection(image))
        #expect(state.generationModelsSharing
            == "MiniMax-H3 and MiniMax-H3-Image share \(shared). Together they take \(size(both.union(image))).")
        #expect(state.deletion(of: .video)
            == "This removes \(size(both.subtracting(image))) \(cache) MiniMax-H3-Image keeps the \(shared) they share.")
        #expect(state.deletion(of: .references)
            == "This removes \(size(references.subtracting(video.union(image)))) \(cache) MiniMax-H3 and MiniMax-H3-Image "
                + "keep the \(size(references.intersection(video.union(image)))) they share.")
        #expect(state.deletion(of: .image)
            == "This removes \(size(image.subtracting(both))) \(cache) MiniMax-H3 keeps the \(shared) they share.")
        // Those that share the same, in a sentence each.
        try await install(.video, .image, .qwen, .ideogram)
        let text = size(ideogram.intersection(qwen))
        #expect(state.generationModelsSharing
            == "Ideogram-4.6 and Qwen-Image-2.1 share \(text). Together they take \(size(ideogram.union(qwen))). "
                + "MiniMax-H3 and MiniMax-H3-Image share \(shared). Together they take \(size(video.union(image))).")
        #expect(state.deletion(of: .ideogram)
            == "This removes \(size(ideogram.subtracting(qwen))) \(cache) Qwen-Image-2.1 keeps the \(text) they share.")
        // The references' part alone, as `splash generate` can install it: the model's row stands
        // for it.
        try await install(.references)
        #expect(state.generationModels == [.video] && state.parts(of: .video) == [.references])
        // What 4 steps need goes with the model once it is there.
        try await install(.qwen)
        #expect(state.deletion(of: .qwen) == "This removes \(size(qwen)) \(cache)")
        try fake.install(.qwen, in: 4)
        await state.refresh().value
        #expect(state.deletion(of: .qwen) == "This removes \(size(qwen.union(try #require(GenerationModel.qwen.later[4])))) \(cache)")
    }

    /// What so many steps need is downloaded by itself for a model that is here and lacks it, asked
    /// for as such again where that failed, and is no more to be had once it is there; for the
    /// other variant it is then only installed. MiniMax-H3 comes with all of its own.
    @Test func whatStepsNeedIsDownloadedForAModelThatIsHere() async throws {
        let fake = try FakeRuntime("splash-steps", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        for model in [GenerationModel.qwen, .exactQwen, .video] { try fake.install(model) }
        let state = try await ServerScreenTests.launchedWithModels(fake)
        defer { state.quit() }
        try await state.relist()
        let files = try #require(GenerationModel.qwen.later[4])
        #expect(GenerationModel.catalog.models.filter { !state.lackingSteps(of: $0).isEmpty } == [.qwen, .exactQwen])
        #expect(state.lackingSteps(of: .qwen) == [4] && state.generationCache.missing(of: files) == files.bytes)

        let asked = fake.root.appending(path: "asked")
        try """
        import json, sys
        with open("\(asked.path)", "a") as log:
            log.write(" ".join(sys.argv[sys.argv.index("--model"):]) + "\\n")
        print(json.dumps({"event": "error", "kind": "offline", "message": "no route"}), flush=True)
        sys.exit(1)
        """.write(to: fake.root.appending(path: "install/models.py"), atomically: true, encoding: .utf8)
        state.download(GenerationModel.qwen.id, steps: 4)
        try await waitFor(!state.installer.running, "the failure")
        state.modelsTab = .media
        let window = await Snapshot.window(ServerView().environment(state), appearance: .aqua)
        defer { window.orderOut(nil) }
        window.click(try #require(window.places(of: "Download Again").first))
        try await waitFor(!state.installer.running, "the failure")
        let command = "--model \(GenerationModel.qwen.id) prepare --json-progress --steps 4"
        #expect(try String(contentsOf: asked, encoding: .utf8) == "\(command)\n\(command)\n")

        try fake.install(.qwen, in: 4)
        try await state.relist()
        #expect(state.lackingSteps(of: .qwen).isEmpty && state.lackingSteps(of: .exactQwen) == [4])
        #expect(state.generationCache.missing(of: files) == 0)
        let shared = size(GenerationModel.qwen.files.intersection(GenerationModel.exactQwen.files))
        #expect(state.deletion(of: .qwen).hasSuffix("Qwen-Image-2.1 (BF16) keeps the \(shared) they share."), "\(state.deletion(of: .qwen))")
    }

    /// A row's menu has what its model lacks, what some steps need and MiniMax-H3's part for
    /// references, each with its size while the disk has room, and else off, with how much is
    /// missing.
    @Test func aRowsMenuDownloadsWhatItsModelLacks() async throws {
        let fake = try FakeRuntime("splash-lacking", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        for model in [GenerationModel.qwen, .video] { try fake.install(model) }
        let state = try await ServerScreenTests.launchedWithModels(fake)
        defer { state.quit() }
        try fake.refuseDownloads()
        func menu(of model: GenerationModel, room: Int64) async throws -> NSMenu {
            state.freeSpace = { _ in room }
            try await state.relist()
            state.modelsTab = .media
            let window = await Snapshot.window(ServerView().environment(state), appearance: .aqua)
            defer { window.orderOut(nil) }
            try #require(window.contentView?.pageScroll).scrollToEnd()
            return try window.menu(of: "\(state.name(of: model)), \(state.detail(of: model))")
        }
        func items(_ menu: NSMenu) -> [String] { menu.items.dropFirst(3).map { "\($0.title)\($0.isEnabled ? "" : ", off")" } }
        let steps = try #require(GenerationModel.qwen.later[4])
        let references = GenerationModel.references.files.subtracting(GenerationModel.video.files)
        #expect(try await items(menu(of: .qwen, room: 1_000_000_000_000))
            == ["Download Files for 4 Steps (\(size(steps)))", "Delete…"])
        #expect(try await items(menu(of: .qwen, room: steps.bytes - 600_000_000))
            == ["Download Files for 4 Steps (\(size(steps))), off", "Needs 600 MB more space., off", "Delete…"])
        #expect(try await items(menu(of: .video, room: references.bytes - 3_000_000_000))
            == ["Download Video from Pictures (\(size(references))), off", "Needs \(Format.size(3_000_000_000)) more space., off", "Delete…"])
        let roomy = try await menu(of: .video, room: 1_000_000_000_000)
        #expect(items(roomy) == ["Download Video from Pictures (\(size(references)))", "Delete…"])
        roomy.performActionForItem(at: 3)
        try await waitFor(state.installer.failure?.model == GenerationModel.references.id, "the download, refused")
        try fake.install(.references)
        #expect(try await items(menu(of: .video, room: 0)) == ["Delete Video from Pictures…", "Delete…"])
    }

    /// Two variants are told apart by their weights, each with the parts in them, and what they
    /// share is counted once; one alone has its model's name. Nothing of a model is offered once
    /// any variant is here.
    @Test func eachVariantIsARowOfItsOwn() async throws {
        let fake = try FakeRuntime("splash-variants", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = fake.state(), cache = Self.cache
        defer { state.quit() }
        try fake.install(.exactVideo)
        await state.refresh().value
        #expect(state.generationModels == [.exactVideo] && state.name(of: .exactVideo) == "MiniMax-H3")
        #expect(!state.availableGenerationModels.contains(.video))
        for model in [GenerationModel.video, .references] { try fake.install(model) }
        await state.refresh().value
        #expect(state.generationModels == [.video, .exactVideo])
        #expect(state.parts(of: .video) == [.video, .references] && state.parts(of: .exactVideo) == [.exactVideo])
        #expect(state.name(of: .exactReferences) == "MiniMax-H3 from pictures (BF16)")
        let int8 = GenerationModel.video.files.union(GenerationModel.references.files), exact = GenerationModel.exactVideo.files
        let shared = size(int8.intersection(exact))
        #expect(state.generationModelsSharing
            == "MiniMax-H3 (INT8) and MiniMax-H3 (BF16) share \(shared). Together they take \(size(int8.union(exact))).")
        #expect(state.deletion(of: .exactVideo)
            == "This removes \(size(exact.subtracting(int8))) \(cache) MiniMax-H3 (INT8) keeps the \(shared) they share.")
        #expect(state.deletion(of: .video)
            == "This removes \(size(int8.subtracting(exact))) \(cache) MiniMax-H3 (BF16) keeps the \(shared) they share.")
    }

    /// Deleting MiniMax-H3 removes its references with it, by one installer, and what they freed is
    /// said; where it refuses, both stay, and why is said. One downloaded isn't picked to serve.
    @Test func deletingAModelRemovesItsPartsWithIt() async throws {
        let fake = try FakeRuntime("splash-parts", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let models = Runtime(root: fake.root).models
        let asked = fake.root.appending(path: "asked"), kept = fake.root.appending(path: "kept")
        try """
        import json, os, shutil, sys
        arguments = sys.argv[sys.argv.index("--model"):]
        with open("\(asked.path)", "a") as log:
            log.write(" ".join(arguments) + "\\n")
        if "prepare" in arguments:
            sys.exit()
        if os.path.exists("\(kept.path)"):
            print(json.dumps({"event": "error", "message": "It is in use"}), flush=True)
            sys.exit(1)
        for model in arguments[1::3]:
            shutil.rmtree("\(models.path)/" + model)
        print(json.dumps({"event": "removed", "bytes": 23}), flush=True)
        """.write(to: fake.root.appending(path: "install/models.py"), atomically: true, encoding: .utf8)
        for model in [GenerationModel.video, .references] { try fake.install(model) }
        try fake.install("a/b")
        let state = fake.state(), video = GenerationModel.video.id
        defer { state.quit() }
        await state.launch()
        try await waitFor(state.canDelete(video), "the look through the cache")

        FileManager.default.createFile(atPath: kept.path, contents: nil)
        state.delete(video)
        try await waitFor(!state.installer.running, "the refusal")
        await state.listed()
        #expect(state.parts(of: .video) == [.video, .references] && state.installer.finished == nil)
        #expect(state.installer.failure?.model == video && state.installer.failure?.message == "It is in use")
        try FileManager.default.removeItem(at: kept)
        state.delete(video)
        try await waitFor(!state.installer.running, "both removals")
        await state.listed()
        #expect(state.generationModels.isEmpty && state.installer.failure == nil)
        #expect(state.installer.finished?.model == video && state.installer.finished?.result == .deleted(freed: 23))

        state.options["--language-only"] = "true"
        state.download(video)
        try await waitFor(!state.installer.running, "the download")
        await state.listed()
        #expect(state.selection == "a/b")
        let removal = "--model \(video) remove --with \(GenerationModel.references.id)"
        #expect(try String(contentsOf: asked, encoding: .utf8).split(separator: "\n").map(String.init)
            == [removal, removal, "--model \(video) prepare --json-progress"])
    }

    /// An image or video model that the disk has no room for is not to be downloaded, and says why,
    /// in the list and where its ID is typed in, with what it is and who may use it.
    @Test func whatHasNoRoomIsNotDownloaded() async throws {
        let fake = try FakeRuntime("splash-no-room", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = try await ServerScreenTests.launchedWithModels(fake)
        defer { state.quit() }
        try fake.refuseDownloads()
        let (exact, video) = (GenerationModel.exactVideo.files.bytes, GenerationModel.video.files.bytes)
        for (room, roomy) in [(Int64(1_000_000_000), false), (1_000_000_000_000, true)] {
            state.freeSpace = { _ in room }
            try await state.relist()
            state.modelsTab = .media
            let window = await Snapshot.window(ServerView().environment(state), appearance: .aqua)
            defer { window.orderOut(nil) }
            window.click(try #require((window.places(of: "Download Another Model…") + window.places(of: "Download a Model…")).first))
            try await waitFor(window.attachedSheet != nil, "the sheet")
            let sheet = try #require(window.attachedSheet)
            try await waitFor(sheet.firstResponder is NSTextView, "the field")
            (sheet.firstResponder as? NSTextView)?
                .insertText("https://huggingface.co/\(GenerationModel.exactVideo.id)", replacementRange: NSRange(location: NSNotFound, length: 0))
            #expect(sheet.places(of: "Videos with sound · \(Format.size(exact))").count == 1)
            #expect(sheet.places(of: "Needs \(Format.size(exact - room)) more space.").isEmpty == roomy)
            sheet.press(.enter)
            #expect((state.installer.running || state.installer.failure != nil) == roomy)
            try await waitFor(!state.installer.running, "the refusal")
            state.installer.dismissFailure()
            if !roomy { sheet.press(.escape) }
            try await waitFor(window.attachedSheet == nil, "the end of the sheet")

            try #require(window.contentView?.pageScroll).scrollToEnd()
            #expect(window.places(of: "Needs \(Format.size(video - room)) more space.").isEmpty == roomy)
            window.click(try #require(window.places(of: "Download").last))
            #expect((state.installer.running || state.installer.failure != nil) == roomy)
            try await waitFor(!state.installer.running, "the refusal")
        }
    }
}

/// Pictures for people to look at: the Server page without image and video models, with some, both
/// variants of one among them, with a download refused, and on a disk without room; and the menu
/// bar panel.
@MainActor
@Suite(.serialized, .enabled(if: Snapshot.directory != nil))
struct GenerationModelPictures {
    @Test func theServer() async throws {
        let fake = try FakeRuntime("splash-server-models", launcher: "stepped_server")
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let state = try await ServerScreenTests.launchedWithModels(fake)
        defer { state.quit() }
        await Snapshot.save("server-chat", MainView().environment(state))
        state.modelsTab = .media
        await Snapshot.save("server-no-image-models", MainView().environment(state))
        for model in [GenerationModel.video, .references, .exactVideo, .qwen] { try fake.install(model) }
        await state.refresh().value
        await Snapshot.save("server-models", MainView().environment(state))
        state.freeSpace = { _ in 10_000_000_000 }
        try fake.refuseDownloads(403, signedIn: true)
        state.download(GenerationModel.ideogram.id)
        try await waitFor(!state.installer.running, "the refusal")
        await state.listed()
        await Snapshot.save("server-refused", MainView().environment(state))
        await Snapshot.save("server-no-room", MainView().environment(state)) { $0.contentView?.pageScroll?.scrollToEnd() }
        await Snapshot.save("menu", size: CGSize(width: 300, height: 420), MenuBarPanel().environment(state))
    }
}
