import Testing

@testable import Splash

struct ServeArgumentsTests {
    @Test func keepsLeadingDashesInLaunchOptionValues() {
        let settings = ServeSettings(values: ["--served-model-name": "local-qwen, -local",
                                              "--thinking-end-text": "-done </think>"])
        #expect(settings.serveArguments(model: "a/b", localName: nil)
            == ["serve", "--model", "a/b", "--port", "8000", "--offline", "--thinking-end-text=-done </think>",
                "--served-model-name", "local-qwen", "--served-model-name=-local"])
    }
}
