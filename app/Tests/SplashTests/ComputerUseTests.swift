import CoreGraphics
import Foundation
import Testing

@testable import Splash

@MainActor
@Suite(.serialized)
struct ComputerUseTests {
    private static let target = ChatTarget(url: URL(string: "http://127.0.0.1:8000")!, model: "test/vision",
                                           acceptsImages: true, effort: "", context: 8192, apiKey: nil)
    private static let geometry = ScreenGeometry(frame: CGRect(x: 0, y: 0, width: 200, height: 100),
                                                 imageSize: CGSize(width: 200, height: 100))

    private static func screen(_ name: String,
                               geometry: ScreenGeometry = geometry) -> CapturedScreen {
        CapturedScreen(imageData: Data(name.utf8), mimeType: "image/png", geometry: geometry)
    }

    @Test func screenshotPixelsMapToGlobalQuartzPoints() {
        let geometry = ScreenGeometry(frame: CGRect(x: -1440, y: 0, width: 1440, height: 900),
                                      imageSize: CGSize(width: 2880, height: 1800))
        #expect(geometry.pixelWidth == 2880 && geometry.pixelHeight == 1800)
        #expect(geometry.contains(x: 0, y: 0) && geometry.contains(x: 2879, y: 1799))
        #expect(!geometry.contains(x: 2880, y: 0) && !geometry.contains(x: -1, y: 10))
        let point = geometry.globalPoint(x: 100, y: 50)
        #expect(point.x == -1390 && point.y == 25)
        let pixel = geometry.pixelPoint(for: CGPoint(x: -1390, y: 25))
        #expect(pixel?.x == 100 && pixel?.y == 50)
        #expect(geometry.pixelPoint(for: CGPoint(x: 0, y: 0)) == nil)
    }

    @Test func actionsParseFromModelToolArgumentsAndValidateTheirCoordinates() throws {
        func parse(_ name: String, _ arguments: String) throws -> ComputerAction {
            try ComputerAction(name: name, arguments: arguments)
        }
        #expect(try parse("click", #"{"x":10,"y":20}"#) == .click(x: 10, y: 20))
        #expect(try parse("double_click", #"{"x":1,"y":2}"#) == .doubleClick(x: 1, y: 2))
        #expect(try parse("right_click", #"{"x":3,"y":4}"#) == .rightClick(x: 3, y: 4))
        #expect(try parse("drag", #"{"from_x":1,"from_y":2,"to_x":3,"to_y":4}"#)
            == .drag(fromX: 1, fromY: 2, toX: 3, toY: 4))
        #expect(try parse("scroll", #"{"x":5,"y":6,"delta_y":-3}"#) == .scroll(x: 5, y: 6, deltaY: -3))
        #expect(try parse("type_text", #"{"text":"Hello"}"#) == .typeText("Hello"))
        #expect(try parse("press_key", #"{"key":"return"}"#) == .pressKey("return"))
        #expect(try parse("hotkey", #"{"keys":"cmd+l"}"#) == .hotkey("cmd+l"))
        #expect(try parse("wait", #"{"seconds":1.5}"#) == .wait(seconds: 1.5))
        #expect(try parse("done", #"{"summary":"Finished"}"#) == .done(summary: "Finished"))
        #expect(try parse("done", #"{"summary":"  "}"#) == .done(summary: "Done."))

        try parse("click", #"{"x":10,"y":20}"#).validate(on: Self.geometry)
        try parse("done", #"{"summary":"ok"}"#).validate(on: Self.geometry)
        #expect(throws: ComputerUseError.self) {
            try parse("click", #"{"x":200,"y":20}"#).validate(on: Self.geometry)
        }
        #expect(throws: ComputerUseError.self) {
            try parse("drag", #"{"from_x":1,"from_y":2,"to_x":300,"to_y":4}"#).validate(on: Self.geometry)
        }
        #expect(throws: ComputerUseError.self) { _ = try parse("click", #"{"x":"ten","y":2}"#) }
        #expect(throws: ComputerUseError.self) { _ = try parse("type_text", #"{"text":""}"#) }
        #expect(throws: ComputerUseError.self) { _ = try parse("unknown", "{}") }
        #expect(throws: ComputerUseError.self) { _ = try parse("wait", #"{"seconds":"soon"}"#) }
    }

    @Test func keysAndHotkeysParseIntoQuartzKeyCodes() throws {
        #expect(try ComputerKeys.code(for: "return") == 36)
        #expect(try ComputerKeys.code(for: "A") == 0)
        #expect(try ComputerKeys.code(for: "escape") == 53)
        let shortcut = try ComputerKeys.shortcut("cmd+shift+t")
        #expect(shortcut.key == 0x11)
        #expect(shortcut.flags.contains(.maskCommand) && shortcut.flags.contains(.maskShift))
        let control = try ComputerKeys.shortcut("ctrl, alt, left")
        #expect(control.key == 0x7B)
        #expect(control.flags.contains(.maskControl) && control.flags.contains(.maskAlternate))
        #expect(throws: ComputerUseError.self) { _ = try ComputerKeys.code(for: "nope") }
        #expect(throws: ComputerUseError.self) { _ = try ComputerKeys.shortcut("cmd+") }
        #expect(throws: ComputerUseError.self) { _ = try ComputerKeys.shortcut("cmd+a+b") }
        #expect(throws: ComputerUseError.self) { _ = try ComputerKeys.shortcut("") }
    }

    @Test func requestBodyCarriesToolsAndScreenshotPartsAndReplyParsesToolCalls() throws {
        let screenshot = Self.screen("shot")
        let messages = [
            ComputerMessage.system("system"),
            ComputerMessage.user("Task: click it", imageURL: screenshot.imageURL),
            ComputerMessage.assistant("", calls: [ComputerToolCall(id: "call_1", name: "click", arguments: #"{"x":1,"y":2}"#)]),
            ComputerMessage.tool("click (1, 2) — ok", imageURL: screenshot.imageURL, callID: "call_1"),
        ]
        let body = try ComputerUseRequest.body(messages: messages, target: Self.target)
        let object = try #require(JSONSerialization.jsonObject(with: body) as? [String: Any])
        #expect(object["model"] as? String == "test/vision")
        #expect(object["stream"] as? Bool == false)
        #expect(object["parallel_tool_calls"] as? Bool == false)
        #expect(object["tool_choice"] as? String == "auto")
        let tools = try #require(object["tools"] as? [[String: Any]])
        let names = tools.compactMap { ($0["function"] as? [String: Any])?["name"] as? String }
        #expect(Set(names) == ["click", "double_click", "right_click", "drag", "scroll",
                               "type_text", "type_into", "press_key", "hotkey", "wait", "read_ui", "done"])
        let wire = try #require(object["messages"] as? [[String: Any]])
        let userParts = try #require(wire[1]["content"] as? [[String: Any]])
        #expect(userParts.contains { part in
            guard part["type"] as? String == "image_url",
                  let image = part["image_url"] as? [String: Any]
            else { return false }
            return (image["url"] as? String)?.hasPrefix("data:image/png;base64,") == true
        })
        let calls = try #require(wire[2]["tool_calls"] as? [[String: Any]])
        let function = try #require(calls.first?["function"] as? [String: Any])
        #expect(function["name"] as? String == "click")
        #expect(wire[3]["tool_call_id"] as? String == "call_1")

        let replyData = Data("""
        {"choices":[{"message":{"role":"assistant","content":"I’ll click.","reasoning_content":"think",
         "tool_calls":[{"id":"call_1","type":"function","function":{"name":"click","arguments":"{\\"x\\":12,\\"y\\":34}"}}]},
         "finish_reason":"tool_calls"}]}
        """.utf8)
        let reply = try ComputerUseRequest.parseReply(replyData)
        #expect(reply.text == "I’ll click.")
        #expect(reply.reasoning == "think")
        #expect(reply.finishReason == "tool_calls")
        #expect(reply.toolCalls == [ComputerToolCall(id: "call_1", name: "click", arguments: #"{"x":12,"y":34}"#)])
        #expect(try ComputerAction(name: reply.toolCalls[0].name, arguments: reply.toolCalls[0].arguments)
            == .click(x: 12, y: 34))

        let objectArguments = Data("""
        {"choices":[{"message":{"content":null,"tool_calls":[{"function":{"name":"click","arguments":{"x":5,"y":6}}}]}}]}
        """.utf8)
        let parsed = try ComputerUseRequest.parseReply(objectArguments)
        #expect(parsed.toolCalls.first?.id == "call_0")
        #expect(try ComputerAction(name: "click", arguments: try #require(parsed.toolCalls.first?.arguments))
            == .click(x: 5, y: 6))

        let textReply = try ComputerUseRequest.parseReply(Data("""
        {"choices":[{"message":{"role":"assistant","content":"No action needed."},"finish_reason":"stop"}]}
        """.utf8))
        #expect(textReply.text == "No action needed." && textReply.toolCalls.isEmpty)
        #expect(throws: ComputerUseError.self) { _ = try ComputerUseRequest.parseReply(Data("{}".utf8)) }
    }

    @Test func oldScreenshotsCompactToTextWhileTheNewestStay() {
        let messages = [
            ComputerMessage.user("Task", imageURL: "data:image/png;base64,one"),
            ComputerMessage.tool("second", imageURL: "data:image/png;base64,two", callID: "a"),
            ComputerMessage.tool("third", imageURL: "data:image/png;base64,three", callID: "b"),
        ]
        let compacted = ComputerMessage.compacted(messages, keepingImages: 2)
        #expect(compacted[0].content == .text("[An earlier screenshot was omitted.]\nTask"))
        #expect(compacted[1].content == messages[1].content)
        #expect(compacted[2].content == messages[2].content)
    }

    @Test func agentLoopClickThenDoneExecutesAndSendsScreenshotResults() async throws {
        let capture = FakeCapture([Self.screen("first"), Self.screen("second")])
        let executor = FakeExecutor()
        let client = FakeClient([
            ComputerModelReply(text: "Clicking.", reasoning: "", toolCalls: [
                ComputerToolCall(id: "call_click", name: "click", arguments: #"{"x":10,"y":20}"#)
            ], finishReason: "tool_calls"),
            ComputerModelReply(text: "", reasoning: "", toolCalls: [
                ComputerToolCall(id: "call_done", name: "done", arguments: #"{"summary":"Clicked the button."}"#)
            ], finishReason: "tool_calls"),
        ])
        let box = PermissionBox()
        let store = ComputerUseStore(capture: capture, executor: executor, client: client,
                                     permissions: box.permissions(), maxSteps: 5, settleDelay: .zero)
        store.command = "Click the button"
        await store.run(task: "Click the button", target: Self.target)

        #expect(store.phase == .finished("Clicked the button."))
        // The command box empties once the task runs, ready for the next one.
        #expect(store.command.isEmpty)
        #expect(executor.actions == [.click(x: 10, y: 20)])
        #expect(capture.captures == 2)
        #expect(client.received.count == 2)
        #expect(client.receivedTargets.allSatisfy { $0 == Self.target })
        #expect(store.log.contains { $0.kind == .user && $0.text == "Click the button" })
        #expect(store.log.contains { $0.kind == .assistant && $0.text == "Clicking." })
        #expect(store.log.contains { $0.kind == .action && $0.text == "click (10, 20)" })
        #expect(store.log.contains { $0.kind == .result && $0.text == "Done: Clicked the button." })

        let secondRequest = client.received[1]
        let toolMessage = try #require(secondRequest.last { $0.role == "tool" })
        #expect(toolMessage.toolCallID == "call_click")
        guard case .textAndImage(let text, let imageURL) = toolMessage.content else {
            Issue.record("The tool result should carry the new screenshot.")
            return
        }
        #expect(text.contains("Screenshot after the action attached: 200×100 pixels."))
        #expect(imageURL == Self.screen("second").imageURL)
        let assistant = try #require(secondRequest.last { $0.role == "assistant" })
        #expect(assistant.toolCalls.first?.id == "call_click")
    }

    @Test func missingPermissionsStopBeforeCapturingAndRequestRefreshesThem() async throws {
        let box = PermissionBox(state: ComputerUsePermissionState(screenRecording: false, accessibility: true))
        let capture = FakeCapture([Self.screen("first")])
        let executor = FakeExecutor()
        let client = FakeClient([])
        let store = ComputerUseStore(capture: capture, executor: executor, client: client,
                                     permissions: box.permissions(), maxSteps: 2, settleDelay: .zero)
        await store.run(task: "Open Safari", target: Self.target)
        #expect(store.phase == .needsPermission)
        #expect(capture.captures == 0 && executor.actions.isEmpty && client.received.isEmpty)

        store.request(.screenRecording)
        #expect(box.requested == [.screenRecording])
        #expect(store.permissions.screenRecording)
        store.openSettings(.accessibility)
        #expect(box.opened == [.accessibility])
    }

    @Test func invalidToolCallBecomesAnErrorResultAndTheLoopContinues() async throws {
        let capture = FakeCapture([Self.screen("first"), Self.screen("second")])
        let executor = FakeExecutor()
        let client = FakeClient([
            ComputerModelReply(text: "", reasoning: "", toolCalls: [
                ComputerToolCall(id: "bad", name: "click", arguments: "not json")
            ], finishReason: "tool_calls"),
            ComputerModelReply(text: "", reasoning: "", toolCalls: [
                ComputerToolCall(id: "done", name: "done", arguments: #"{"summary":"Recovered."}"#)
            ], finishReason: "tool_calls"),
        ])
        let store = ComputerUseStore(capture: capture, executor: executor, client: client,
                                     permissions: PermissionBox().permissions(), maxSteps: 4, settleDelay: .zero)
        await store.run(task: "Do it", target: Self.target)
        #expect(store.phase == .finished("Recovered."))
        #expect(executor.actions.isEmpty)
        let errorResult = try #require(client.received[1].last { $0.role == "tool" })
        #expect(errorResult.toolCallID == "bad")
        guard case .textAndImage(let text, _) = errorResult.content else {
            Issue.record("An invalid call should return the latest screenshot and an error.")
            return
        }
        #expect(text.contains("Tool error:"))
    }

    @Test func stepLimitAndNonVisionModelsFailCleanly() async throws {
        let click = ComputerModelReply(text: "", reasoning: "", toolCalls: [
            ComputerToolCall(id: "c", name: "click", arguments: #"{"x":1,"y":2}"#)
        ], finishReason: "tool_calls")
        let client = FakeClient([click, click, click])
        let capture = FakeCapture([Self.screen("first")])
        let executor = FakeExecutor()
        let store = ComputerUseStore(capture: capture, executor: executor, client: client,
                                     permissions: PermissionBox().permissions(), maxSteps: 2, settleDelay: .zero)
        await store.run(task: "Never finish", target: Self.target)
        #expect(store.phase == .stopped)
        #expect(store.canResume)
        #expect(store.log.contains { $0.text == "Stopped after 2 steps. Press ⌘↩ to continue." })
        #expect(executor.actions.count == 2)

        // Resuming continues the same conversation for another limit's worth of turns.
        let done = ComputerModelReply(text: "", reasoning: "", toolCalls: [
            ComputerToolCall(id: "d", name: "done", arguments: #"{"summary":"Finished after resuming."}"#)
        ], finishReason: "tool_calls")
        let resumeExecutor = FakeExecutor()
        let resumable = ComputerUseStore(capture: FakeCapture([Self.screen("first"), Self.screen("second")]),
                                         executor: resumeExecutor, client: FakeClient([click, click, done]),
                                         permissions: PermissionBox().permissions(),
                                         maxSteps: 1, settleDelay: .zero)
        await resumable.run(task: "Do it", target: Self.target)
        #expect(resumable.phase == .stopped)
        #expect(resumable.canResume)
        #expect(resumeExecutor.actions.count == 1)
        await resumable.resume(target: Self.target)
        #expect(resumable.phase == .stopped)
        #expect(resumeExecutor.actions.count == 2)
        #expect(resumable.log.contains { $0.kind == .user && $0.text == "Continue" })
        await resumable.resume(target: Self.target)
        #expect(resumable.phase == .finished("Finished after resuming."))
        #expect(!resumable.canResume)

        let nonVision = ChatTarget(url: Self.target.url, model: "test/text", acceptsImages: false,
                                   effort: "", context: 8192, apiKey: nil)
        let secondStore = ComputerUseStore(capture: FakeCapture([Self.screen("first")]),
                                           executor: FakeExecutor(),
                                           client: FakeClient([click]),
                                           permissions: PermissionBox().permissions(),
                                           maxSteps: 2, settleDelay: .zero)
        await secondStore.run(task: "Try", target: nonVision)
        #expect(secondStore.phase == .failed("The model running can’t see screenshots. Start a vision model for Computer Use."))
    }

    @Test func transientModelFailuresRetryAndPermanentOnesDoNot() async throws {
        let flaky = FlakyClient(failures: [ComputerUseError(message: "busy", retryable: true)],
                                reply: ComputerModelReply(text: "", reasoning: "", toolCalls: [
                                    ComputerToolCall(id: "d", name: "done", arguments: #"{"summary":"Retried."}"#)
                                ], finishReason: "tool_calls"))
        let store = ComputerUseStore(capture: FakeCapture([Self.screen("first")]),
                                     executor: FakeExecutor(), client: flaky,
                                     permissions: PermissionBox().permissions(), maxSteps: 2, settleDelay: .zero)
        await store.run(task: "Try", target: Self.target)
        #expect(store.phase == .finished("Retried."))
        #expect(flaky.attempts == 2)

        let broken = FlakyClient(failures: [ComputerUseError(message: "bad request")],
                                 reply: ComputerModelReply(text: "", reasoning: "", toolCalls: [], finishReason: "stop"))
        let failing = ComputerUseStore(capture: FakeCapture([Self.screen("first")]),
                                       executor: FakeExecutor(), client: broken,
                                       permissions: PermissionBox().permissions(), maxSteps: 2, settleDelay: .zero)
        await failing.run(task: "Try", target: Self.target)
        #expect(failing.phase == .failed("bad request"))
        #expect(broken.attempts == 1)
    }

    @Test func refusedShortcutsNeverReachTheExecutor() async throws {
        let executor = FakeExecutor()
        let client = FakeClient([
            ComputerModelReply(text: "", reasoning: "", toolCalls: [
                ComputerToolCall(id: "q", name: "hotkey", arguments: #"{"keys":"cmd+q"}"#)
            ], finishReason: "tool_calls"),
            ComputerModelReply(text: "", reasoning: "", toolCalls: [
                ComputerToolCall(id: "d", name: "done", arguments: #"{"summary":"Gave up."}"#)
            ], finishReason: "tool_calls"),
        ])
        let store = ComputerUseStore(capture: FakeCapture([Self.screen("first")]),
                                     executor: executor, client: client,
                                     permissions: PermissionBox().permissions(), maxSteps: 3, settleDelay: .zero)
        await store.run(task: "Quit it", target: Self.target)
        #expect(executor.actions.isEmpty)
        #expect(store.phase == .finished("Gave up."))
        #expect(store.log.contains { $0.kind == .error && $0.text.contains("⌘Q") })
    }

    @Test func fingerprintsTellWhetherTheScreenChanged() {
        let a: [UInt8] = [10, 20, 30, 40]
        #expect(CapturedScreen.difference(a, a) == 0)
        #expect(CapturedScreen.difference(a, [10, 20, 30, 41]) < 0.01)
        #expect(CapturedScreen.difference(a, [200, 200, 200, 200]) > 0.5)
        #expect(CapturedScreen.difference(a, []) == 1)
    }

    @Test func anUnchangedScreenIsReportedAfterAnAction() async throws {
        let before = CapturedScreen(imageData: Data("first".utf8), mimeType: "image/png",
                                    geometry: Self.geometry, fingerprint: [10, 10, 10, 10])
        let after = CapturedScreen(imageData: Data("second".utf8), mimeType: "image/png",
                                   geometry: Self.geometry, fingerprint: [11, 10, 11, 10])
        let client = FakeClient([
            ComputerModelReply(text: "", reasoning: "", toolCalls: [
                ComputerToolCall(id: "c", name: "click", arguments: #"{"x":5,"y":6}"#)
            ], finishReason: "tool_calls"),
            ComputerModelReply(text: "", reasoning: "", toolCalls: [
                ComputerToolCall(id: "d", name: "done", arguments: #"{"summary":"Tried."}"#)
            ], finishReason: "tool_calls"),
        ])
        let store = ComputerUseStore(capture: FakeCapture([before, after]), executor: FakeExecutor(),
                                     client: client, permissions: PermissionBox().permissions(),
                                     maxSteps: 3, settleDelay: .zero)
        await store.run(task: "Click it", target: Self.target)
        let tool = try #require(client.received[1].last { $0.role == "tool" })
        guard case .textAndImage(let text, _) = tool.content else {
            Issue.record("The tool result should carry the screenshot.")
            return
        }
        #expect(text.contains("The screen looks unchanged"))
    }

    @Test func theSameActionThreeTimesIsRefused() async throws {
        let repeatClick = ComputerModelReply(text: "", reasoning: "", toolCalls: [
            ComputerToolCall(id: "c1", name: "click", arguments: #"{"x":5,"y":6}"#)
        ], finishReason: "tool_calls")
        let done = ComputerModelReply(text: "", reasoning: "", toolCalls: [
            ComputerToolCall(id: "d", name: "done", arguments: #"{"summary":"Stuck."}"#)
        ], finishReason: "tool_calls")
        let client = FakeClient([repeatClick, repeatClick, repeatClick, done])
        let executor = FakeExecutor()
        let store = ComputerUseStore(capture: FakeCapture([Self.screen("first")]), executor: executor,
                                     client: client, permissions: PermissionBox().permissions(),
                                     maxSteps: 5, settleDelay: .zero)
        await store.run(task: "Click forever", target: Self.target)
        #expect(executor.actions.count == 2)
        #expect(store.log.contains { $0.text.contains("already tried this exact action") })
        #expect(store.phase == .finished("Stuck."))
    }

    @Test func typeIntoAndReadUIParseAndExecute() async throws {
        let into = try ComputerAction(name: "type_into", arguments: #"{"x":3,"y":4,"text":"hello"}"#)
        #expect(into == .typeInto(x: 3, y: 4, text: "hello"))
        #expect(try ComputerAction(name: "read_ui", arguments: "{}") == .readUI)
        // A model may send the shortcut as an array of its parts.
        #expect(try ComputerAction(name: "hotkey", arguments: #"{"keys":["cmd","space"]}"#) == .hotkey("cmd+space"))
        #expect(try ComputerAction(name: "hotkey", arguments: #"{"keys":"cmd+space"}"#) == .hotkey("cmd+space"))
        // A model may also send the array as text: [\"cmd\", \"l\"].
        #expect(try ComputerKeys.shortcut("[\"cmd\", \"l\"]") == ComputerKeys.shortcut("cmd+l"))
        #expect(SystemActionExecutor.interfaceLine(role: "AXButton", label: "Save", x: 10, y: 20, width: 30, height: 12)
            == "Button “Save” at (10, 20) size 30×12")
    }

    @Test func clientRequestCarriesKeyAndEndpoint() throws {
        var target = Self.target
        target.apiKey = "secret"
        let request = try OpenAIComputerUseClient.request(messages: [.user("hi")], target: target)
        #expect(request.httpMethod == "POST")
        #expect(request.url?.absoluteString == "http://127.0.0.1:8000/v1/chat/completions")
        #expect(request.value(forHTTPHeaderField: "Authorization") == "Bearer secret")
        #expect(request.value(forHTTPHeaderField: "Content-Type") == "application/json")
        let bodyData = try #require(request.httpBody)
        let body = try #require(JSONSerialization.jsonObject(with: bodyData) as? [String: Any])
        let tools = try #require(body["tools"] as? [[String: Any]])
        #expect(tools.allSatisfy { tool in
            guard let function = tool["function"] as? [String: Any],
                  let parameters = function["parameters"] as? [String: Any]
            else { return false }
            return tool["type"] as? String == "function" && function["strict"] as? Bool == true
                && parameters["additionalProperties"] as? Bool == false
        })
    }

    @Test func stoppingDuringARequestLeavesTheSessionStopped() async throws {
        let blocking = BlockingClient()
        let store = ComputerUseStore(capture: FakeCapture([Self.screen("first")]),
                                     executor: FakeExecutor(), client: blocking,
                                     permissions: PermissionBox().permissions(),
                                     maxSteps: 3, settleDelay: .zero)
        let task = Task { await store.run(task: "Wait forever", target: Self.target) }
        try await waitFor(blocking.hasRequest, "the request to start")
        store.stop()
        blocking.resume(with: ComputerModelReply(text: "", reasoning: "", toolCalls: [
            ComputerToolCall(id: "done", name: "done", arguments: #"{"summary":"Too late."}"#)
        ], finishReason: "tool_calls"))
        await task.value
        #expect(store.phase == .stopped)
        #expect(store.log.contains { $0.kind == .result } == false)
    }

    @Test func startingWithoutAModelSaysSoInTheLog() async throws {
        let (state, folder) = AppState.forTests()
        defer { try? FileManager.default.removeItem(at: folder) }
        state.startComputerUse("Open Safari")
        #expect(state.computerUse.log.last?.kind == .error)
        #expect(state.computerUse.log.last?.text.contains("Start a model first") == true)
    }

    @Test func overlayViewRendersPermissionsAndCommand() async throws {
        let (state, folder) = AppState.forTests()
        defer { try? FileManager.default.removeItem(at: folder) }
        let box = PermissionBox(state: ComputerUsePermissionState(screenRecording: false, accessibility: true))
        let store = ComputerUseStore(capture: FakeCapture([Self.screen("first")]),
                                     executor: FakeExecutor(), client: FakeClient([]),
                                     permissions: box.permissions(), maxSteps: 2, settleDelay: .zero)
        store.command = "Open Safari"
        let window = await Snapshot.window(ComputerUseView(store: store).environment(state),
                                           size: CGSize(width: 480, height: 180), appearance: .aqua)
        window.orderOut(nil)
        #expect(store.phase == .idle)
        #expect(!store.permissions.screenRecording)
    }
}

@MainActor
private final class FakeCapture: ScreenCapturing {
    private var screens: [CapturedScreen]
    private var index = 0
    private(set) var captures = 0

    init(_ screens: [CapturedScreen]) {
        self.screens = screens
    }

    func capture() async throws -> CapturedScreen {
        captures += 1
        let screen = screens[min(index, screens.count - 1)]
        index += 1
        return screen
    }
}

@MainActor
private final class FakeExecutor: ComputerActionExecuting {
    private(set) var actions: [ComputerAction] = []

    func perform(_ action: ComputerAction, on geometry: ScreenGeometry) async throws -> String {
        actions.append(action)
        return "ok"
    }
}

@MainActor
private final class FakeClient: ComputerUseModelClient {
    private var replies: [ComputerModelReply]
    private(set) var received: [[ComputerMessage]] = []
    private(set) var receivedTargets: [ChatTarget] = []

    init(_ replies: [ComputerModelReply]) {
        self.replies = replies
    }

    func complete(messages: [ComputerMessage], target: ChatTarget) async throws -> ComputerModelReply {
        received.append(messages)
        receivedTargets.append(target)
        guard !replies.isEmpty else {
            throw ComputerUseError(message: "No more fake replies.")
        }
        return replies.removeFirst()
    }
}

@MainActor
private final class FlakyClient: ComputerUseModelClient {
    private var failures: [ComputerUseError]
    private let reply: ComputerModelReply
    private(set) var attempts = 0

    init(failures: [ComputerUseError], reply: ComputerModelReply) {
        self.failures = failures
        self.reply = reply
    }

    func complete(messages: [ComputerMessage], target: ChatTarget) async throws -> ComputerModelReply {
        attempts += 1
        if !failures.isEmpty { throw failures.removeFirst() }
        return reply
    }
}

@MainActor
private final class BlockingClient: ComputerUseModelClient {
    private(set) var hasRequest = false
    private var continuation: CheckedContinuation<ComputerModelReply, Error>?

    func complete(messages: [ComputerMessage], target: ChatTarget) async throws -> ComputerModelReply {
        hasRequest = true
        return try await withCheckedThrowingContinuation { continuation in
            self.continuation = continuation
        }
    }

    func resume(with reply: ComputerModelReply) {
        continuation?.resume(returning: reply)
        continuation = nil
    }
}

@MainActor
private final class PermissionBox {
    var state: ComputerUsePermissionState
    private(set) var requested: [ComputerUsePermissionKind] = []
    private(set) var opened: [ComputerUsePermissionKind] = []

    init(state: ComputerUsePermissionState = ComputerUsePermissionState(screenRecording: true, accessibility: true)) {
        self.state = state
    }

    func permissions() -> ComputerUsePermissions {
        ComputerUsePermissions(
            state: { [self] in state },
            request: { [self] permission in
                requested.append(permission)
                switch permission {
                case .screenRecording: state = ComputerUsePermissionState(screenRecording: true, accessibility: state.accessibility)
                case .accessibility: state = ComputerUsePermissionState(screenRecording: state.screenRecording, accessibility: true)
                }
            },
            openSettings: { [self] permission in
                opened.append(permission)
            }
        )
    }
}
