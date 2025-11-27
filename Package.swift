// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "DeepSeekOCR",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(name: "DeepSeekOCR", targets: ["DeepSeekOCR"]),
        .executable(name: "DeepSeekOCRCLI", targets: ["DeepSeekOCRCLI"])
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.29.1")),
        .package(url: "https://github.com/huggingface/swift-transformers", .upToNextMinor(from: "0.1.21")),
        .package(url: "https://github.com/apple/swift-argument-parser.git", from: "1.2.0")
    ],
    targets: [
        .target(
            name: "DeepSeekOCR",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "Transformers", package: "swift-transformers")
            ]
        ),
        .executableTarget(
            name: "DeepSeekOCRCLI",
            dependencies: [
                "DeepSeekOCR",
                .product(name: "ArgumentParser", package: "swift-argument-parser")
            ]
        )
    ]
)
