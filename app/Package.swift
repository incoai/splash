// swift-tools-version: 6.2
// The Splash desktop app: a window and a menu bar item around `splash serve`.

import PackageDescription

let package = Package(
    name: "Splash",
    defaultLocalization: "en",
    platforms: [.macOS("26.4")],
    dependencies: [
        // Pinned: its tools sign the appcast the app checks.
        .package(url: "https://github.com/sparkle-project/Sparkle", exact: "2.10.1"),
        // The drawer's terminal: a native view over a pseudo-terminal, MIT licensed, pinned as
        // Sparkle is.
        .package(url: "https://github.com/migueldeicaza/SwiftTerm", exact: "1.20.0"),
    ],
    targets: [
        .executableTarget(
            name: "Splash",
            dependencies: [.product(name: "Sparkle", package: "Sparkle"), .product(name: "SwiftTerm", package: "SwiftTerm")],
            path: "Sources/Splash",
            resources: [.copy("Transcript")],
            // Sparkle.framework: in Contents/Frameworks of Splash.app, beside the executable in .build.
            linkerSettings: [.unsafeFlags(["-Xlinker", "-rpath", "-Xlinker", "@executable_path/../Frameworks",
                                           "-Xlinker", "-rpath", "-Xlinker", "@executable_path"])]
        ),
        .testTarget(name: "SplashTests", dependencies: ["Splash"], path: "Tests/SplashTests", resources: [.copy("Fakes")]),
    ]
)
