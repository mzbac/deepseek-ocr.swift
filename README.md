# DeepSeek-OCR.swift

Swift port of [DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR) using [mlx-swift](https://github.com/ml-explore/mlx-swift) for Apple Silicon.

## Requirements

- macOS 14.0+
- Apple Silicon
- Swift 5.9+

## Installation

### Download the CLI

Grab the latest signed DeepSeekOCRCLI binary from the [0.1.0 release](https://github.com/mzbac/deepseek-ocr.swift/releases/tag/0.1.0). The asset is shipped as a zipped bundle; you can automate the download/unzip like this:

```bash
curl -L https://github.com/mzbac/deepseek-ocr.swift/releases/download/0.1.0/deepseek-ocr.macos.arm64.zip \
  -o deepseek-ocr.macos.arm64.zip
unzip -o deepseek-ocr.macos.arm64.zip -d deepseek-ocr-cli
cd deepseek-ocr-cli
chmod +x DeepSeekOCRCLI
./DeepSeekOCRCLI -h
./DeepSeekOCRCLI ocr image.png \
  -m mzbac/DeepSeek-OCR-8bit \
  --verbose \
  --prompt "<|grounding|>Convert the document to markdown." \
  --save-images result.png
```

### Swift Package Manager

Add the following to your `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/mzbac/deepseek-ocr.swift", from: "1.0.0")
]
```

Then add `DeepSeekOCR` to your target dependencies:

```swift
.target(
    name: "YourTarget",
    dependencies: ["DeepSeekOCR"]
)
```

### Building the CLI

```bash
xcodebuild -scheme DeepSeekOCRCLI -configuration Release -destination 'platform=macOS' -derivedDataPath .build/xcode
```

The CLI binary will be available at `.build/xcode/Build/Products/Release/DeepSeekOCRCLI`.

## Usage

```bash
DeepSeekOCRCLI ocr image.png -m mzbac/DeepSeek-OCR-8bit --verbose --prompt "<|grounding|>Convert the document to markdown." --save-images result.png
```

For all available options:

```bash
DeepSeekOCRCLI -h
```

## Examples

| Prompt | Input | Output |
|--------|-------|--------|
| `<\|grounding\|>Convert the document to markdown.` | ![Input](images/test.png) | ![Output](examples/result.png) |

## Dependencies

- [mlx-swift](https://github.com/ml-explore/mlx-swift) - Apple's ML framework for Apple Silicon
- [swift-transformers](https://github.com/huggingface/swift-transformers) - Tokenizer support
- [swift-argument-parser](https://github.com/apple/swift-argument-parser) - CLI argument parsing

## License

Original code and documentation by Anchen Li are licensed under [MITNC-1.0](LICENSE). Example images and model weights are excluded. Third-party materials retain their respective terms.
