import ArgumentParser
import DeepSeekOCR
import Foundation
import Dispatch
import MLX
import Tokenizers
import Hub
import CoreImage
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import AppKit

struct DeepSeekOCRCommand: ParsableCommand {
    static var configuration = CommandConfiguration(
        commandName: "deepseek-ocr",
        abstract: "A command-line tool for DeepSeek-OCR that extracts text from images.",
        version: "1.0.0",
        subcommands: [OCRCommand.self, InfoCommand.self, QuantizeCommand.self],
        defaultSubcommand: OCRCommand.self
    )
}

DeepSeekOCRCommand.main()

private func getHuggingFaceCacheDirectory() -> URL {
    let env = ProcessInfo.processInfo.environment

    if let hubCache = env["HF_HUB_CACHE"], !hubCache.isEmpty {
        return URL(fileURLWithPath: hubCache)
    }

    if let hfHome = env["HF_HOME"], !hfHome.isEmpty {
        return URL(fileURLWithPath: hfHome).appendingPathComponent("hub")
    }

    let homeDir = FileManager.default.homeDirectoryForCurrentUser
    return homeDir.appendingPathComponent(".cache/huggingface/hub")
}

private func createHubApi() -> HubApi {
    let hfCacheDir = getHuggingFaceCacheDirectory()
    try? FileManager.default.createDirectory(at: hfCacheDir, withIntermediateDirectories: true)
    return HubApi(downloadBase: hfCacheDir)
}

func isHuggingFaceModelId(_ modelSpec: String) -> Bool {
    if modelSpec.hasPrefix("/") || modelSpec.hasPrefix("./") || modelSpec.hasPrefix("../") {
        return false
    }

    let url = URL(fileURLWithPath: modelSpec).standardizedFileURL
    if FileManager.default.fileExists(atPath: url.path) {
        return false
    }

    let baseSpec = modelSpec.split(separator: ":")[0]
    let parts = baseSpec.split(separator: "/")

    guard parts.count == 2 else {
        return false
    }

    let org = String(parts[0])
    let repo = String(parts[1])

    guard !org.isEmpty && !repo.isEmpty else {
        return false
    }

    let pathIndicators = ["models", "model", "weights", "data", "datasets", "checkpoints", "output", "tmp", "temp", "cache"]
    if pathIndicators.contains(org.lowercased()) {
        return false
    }

    if org.filter({ $0 == "." }).count > 1 {
        return false
    }

    return true
}

private func downloadModel(
    hub: HubApi,
    id: String,
    revision: String,
    progressHandler: @Sendable @escaping (Progress) -> Void
) async throws -> URL {
    do {
        let repo = Hub.Repo(id: id)
        let modelFiles = ["*.safetensors", "*.json"]
        return try await hub.snapshot(
            from: repo,
            revision: revision,
            matching: modelFiles,
            progressHandler: progressHandler
        )
    } catch Hub.HubClientError.authorizationRequired {
        throw ValidationError("Model '\(id)' not found or requires authentication")
    } catch {
        let nserror = error as NSError
        if nserror.domain == NSURLErrorDomain && nserror.code == NSURLErrorNotConnectedToInternet {
            throw ValidationError("No internet connection. Please check your network or use a local model path.")
        } else {
            throw error
        }
    }
}

private final class MutableBox<T>: @unchecked Sendable {
    var value: T
    init(_ value: T) {
        self.value = value
    }
}

private func blockingAwait<T>(_ operation: @escaping () async throws -> T) throws -> T {
    let semaphore = DispatchSemaphore(value: 0)
    let resultBox = MutableBox<Result<T, Error>?>(nil)
    Task {
        do {
            let value = try await operation()
            resultBox.value = .success(value)
        } catch {
            resultBox.value = .failure(error)
        }
        semaphore.signal()
    }
    semaphore.wait()
    guard let result = resultBox.value else {
        fatalError("Snapshot task completed without a result.")
    }
    return try result.get()
}

private func findCachedModel(modelId: String, verbose: Bool, requireWeights: Bool = true) -> URL? {
    let fm = FileManager.default
    let homeDir = fm.homeDirectoryForCurrentUser

    let hfCachePath = homeDir
        .appendingPathComponent(".cache/huggingface/hub/models--\(modelId.replacingOccurrences(of: "/", with: "--"))")
        .appendingPathComponent("snapshots")

    if verbose {
        print("Checking HF cache: \(hfCachePath.path)")
    }

    if fm.fileExists(atPath: hfCachePath.path) {
        if let snapshots = try? fm.contentsOfDirectory(at: hfCachePath, includingPropertiesForKeys: nil) {
            for snapshot in snapshots {
                let configFile = snapshot.appendingPathComponent("config.json")
                if fm.fileExists(atPath: configFile.path) {
                    if requireWeights {
                        let contents = (try? fm.contentsOfDirectory(at: snapshot, includingPropertiesForKeys: nil)) ?? []
                        let hasSafetensors = contents.contains { $0.pathExtension == "safetensors" }
                        if !hasSafetensors {
                            if verbose {
                                print("Found cached model at \(snapshot.path) but missing safetensors weights")
                            }
                            continue
                        }
                    }
                    if verbose {
                        print("Found cached model at: \(snapshot.path)")
                    }
                    return snapshot
                }
            }
        }
    }

    return nil
}

func resolveModelDirectory(
    modelSpec: String,
    verbose: Bool
) throws -> URL {
    let localURL = URL(fileURLWithPath: modelSpec).standardizedFileURL
    if FileManager.default.fileExists(atPath: localURL.path) {
        return localURL
    }

    if !isHuggingFaceModelId(modelSpec) {
        throw ValidationError("Model directory not found: \(modelSpec)")
    }

    let parts = modelSpec.split(separator: ":", maxSplits: 1)
    let modelId = String(parts[0])
    let revision = parts.count > 1 ? String(parts[1]) : "main"

    if verbose {
        print("Resolving HuggingFace model: \(modelId) (revision: \(revision))")
    }

    if let cachedURL = findCachedModel(modelId: modelId, verbose: verbose) {
        return cachedURL
    }

    if verbose {
        print("Model not found in cache. Downloading from HuggingFace Hub...")
    }

    do {
        let snapshotURL = try blockingAwait {
            try await downloadModel(
                hub: createHubApi(),
                id: modelId,
                revision: revision,
                progressHandler: { progress in
                    if verbose {
                        let completed = progress.completedUnitCount
                        let total = progress.totalUnitCount
                        let percent = progress.fractionCompleted * 100
                        let message = String(format: "\rDownloading: %d/%d files (%.0f%%)", completed, total, percent)
                        FileHandle.standardError.write(Data(message.utf8))
                    }
                }
            )
        }

        if verbose {
            print("\nModel ready at: \(snapshotURL.path)")
        }

        return snapshotURL
    } catch {
        throw ValidationError("""
            Failed to download model '\(modelId)' from HuggingFace Hub.
            Error: \(error.localizedDescription)

            You can also download manually using:
              huggingface-cli download \(modelId)
            """)
    }
}

struct BoundingBox {
    let label: String
    let x1: Int
    let y1: Int
    let x2: Int
    let y2: Int

    func scaled(to imageSize: CGSize) -> CGRect {
        let scaleX = imageSize.width / 999.0
        let scaleY = imageSize.height / 999.0
        let x = CGFloat(x1) * scaleX
        let y = CGFloat(y1) * scaleY
        let width = CGFloat(x2 - x1) * scaleX
        let height = CGFloat(y2 - y1) * scaleY
        return CGRect(x: x, y: y, width: width, height: height)
    }
}

func parseBoundingBoxes(from text: String) -> [BoundingBox] {
    var boxes: [BoundingBox] = []

    let pattern = #"<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>"#

    guard let regex = try? NSRegularExpression(
        pattern: pattern,
        options: [.dotMatchesLineSeparators]
    ) else {
        return boxes
    }

    let range = NSRange(text.startIndex..., in: text)
    let matches = regex.matches(in: text, options: [], range: range)

    for match in matches {
        guard match.numberOfRanges >= 3,
              let labelRange = Range(match.range(at: 1), in: text),
              let coordsRange = Range(match.range(at: 2), in: text)
        else {
            continue
        }

        let rawLabel = text[labelRange]
        let label = rawLabel.trimmingCharacters(in: .whitespacesAndNewlines)

        let coordsSegment = String(text[coordsRange])

        let numberPattern = #"-?\d+"#
        guard let numberRegex = try? NSRegularExpression(pattern: numberPattern) else {
            continue
        }

        let segmentRange = NSRange(coordsSegment.startIndex..., in: coordsSegment)
        let numberMatches = numberRegex.matches(in: coordsSegment, options: [], range: segmentRange)

        var values: [Int] = []
        for numMatch in numberMatches {
            if let r = Range(numMatch.range, in: coordsSegment) {
                let token = coordsSegment[r]
                if let v = Int(token) {
                    values.append(v)
                }
            }
        }

        let boxCount = values.count / 4
        guard boxCount > 0 else {
            continue
        }

        for idx in 0..<boxCount {
            let base = idx * 4
            let x1 = values[base]
            let y1 = values[base + 1]
            let x2 = values[base + 2]
            let y2 = values[base + 3]

            let xMin = min(x1, x2)
            let xMax = max(x1, x2)
            let yMin = min(y1, y2)
            let yMax = max(y1, y2)

            boxes.append(
                BoundingBox(
                    label: label,
                    x1: xMin,
                    y1: yMin,
                    x2: xMax,
                    y2: yMax
                )
            )
        }
    }

    return boxes
}

func drawBoundingBoxes(on imagePath: String, boxes: [BoundingBox], outputPath: String) throws {
    guard let ciImage = CIImage(contentsOf: URL(fileURLWithPath: imagePath)) else {
        throw ValidationError("Failed to load image: \(imagePath)")
    }

    let imageSize = ciImage.extent.size
    let width = Int(imageSize.width)
    let height = Int(imageSize.height)

    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)

    guard let context = CGContext(
        data: nil,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: width * 4,
        space: colorSpace,
        bitmapInfo: bitmapInfo.rawValue
    ) else {
        throw ValidationError("Failed to create graphics context")
    }

    let ciContext = CIContext()
    guard let cgImage = ciContext.createCGImage(ciImage, from: ciImage.extent) else {
        throw ValidationError("Failed to create CGImage")
    }

    context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

    let colors: [(CGFloat, CGFloat, CGFloat)] = [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 1.0, 0.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
        (1.0, 0.5, 0.0),
        (0.5, 0.0, 1.0),
    ]

    for (index, box) in boxes.enumerated() {
        let color = colors[index % colors.count]
        let rect = box.scaled(to: imageSize)

        let flippedRect = CGRect(
            x: rect.origin.x,
            y: CGFloat(height) - rect.origin.y - rect.height,
            width: rect.width,
            height: rect.height
        )

        context.setStrokeColor(CGColor(red: color.0, green: color.1, blue: color.2, alpha: 1.0))
        context.setLineWidth(3.0)
        context.stroke(flippedRect)

        let labelText = box.label
        let fontSize: CGFloat = max(14, min(24, CGFloat(height) / 40))
        let labelHeight = fontSize + 8
        let labelWidth = CGFloat(labelText.count) * fontSize * 0.6 + 10

        let labelRect = CGRect(
            x: flippedRect.origin.x,
            y: flippedRect.origin.y + flippedRect.height - labelHeight,
            width: labelWidth,
            height: labelHeight
        )

        context.setFillColor(CGColor(red: color.0, green: color.1, blue: color.2, alpha: 0.7))
        context.fill(labelRect)

        context.setFillColor(CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0))

        let attributes: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: fontSize, weight: .bold),
            .foregroundColor: NSColor.white
        ]
        let attrString = NSAttributedString(string: labelText, attributes: attributes)
        let textRect = CGRect(
            x: labelRect.origin.x + 5,
            y: labelRect.origin.y + 2,
            width: labelWidth - 10,
            height: labelHeight - 4
        )

        let line = CTLineCreateWithAttributedString(attrString)
        context.textPosition = CGPoint(x: textRect.origin.x, y: textRect.origin.y + 4)
        CTLineDraw(line, context)
    }

    guard let outputImage = context.makeImage() else {
        throw ValidationError("Failed to create output image")
    }

    let outputURL = URL(fileURLWithPath: outputPath)
    let utType: UTType = outputPath.hasSuffix(".png") ? .png : .jpeg

    guard let destination = CGImageDestinationCreateWithURL(
        outputURL as CFURL,
        utType.identifier as CFString,
        1,
        nil
    ) else {
        throw ValidationError("Failed to create image destination")
    }

    CGImageDestinationAddImage(destination, outputImage, nil)

    if !CGImageDestinationFinalize(destination) {
        throw ValidationError("Failed to write image to \(outputPath)")
    }
}

enum CLIProcessingMode: String, ExpressibleByArgument, CaseIterable {
    case base
    case gundam

    func toProcessingMode() -> ProcessingMode {
        switch self {
        case .base: return .base
        case .gundam: return .gundam
        }
    }
}

struct OCRCommand: ParsableCommand {
    static var configuration = CommandConfiguration(
        commandName: "ocr",
        abstract: "Perform OCR on one or more image files."
    )

    @Argument(help: "Path(s) to the input image file(s) for OCR.")
    var imagePaths: [String]

    @Option(name: .shortAndLong, help: "Model path or HuggingFace model ID (e.g., deepseek-ai/DeepSeek-OCR).")
    var model: String = "models/deepseek-ocr"

    @Option(name: .shortAndLong, help: "Optional path to save the OCR output text.")
    var output: String?

    @Option(name: .shortAndLong, help: "Custom prompt for OCR (default: 'OCR: ').")
    var prompt: String = "OCR: "

    @Option(name: .long, help: "Maximum number of tokens to generate.")
    var maxTokens: Int = 4096

    @Option(name: .long, help: "Save result image(s) with bounding boxes drawn. For multiple images, files are named <base>_0.png, <base>_1.png, etc. Requires grounding prompt.")
    var saveImages: String?

    @Option(name: .long, help: "Processing mode: base (1024x1024), gundam (1024 global + 640 crops for large images).")
    var mode: CLIProcessingMode = .base

    @Option(name: .long, help: "Custom base size (overrides mode). Used for global view in crop mode.")
    var baseSize: Int?

    @Option(name: .long, help: "Custom image size (overrides mode). Used for crops in crop mode.")
    var imageSize: Int?

    @Flag(name: .long, help: "Enable crop mode for large images (default in gundam mode).")
    var cropMode: Bool = false

    @Flag(name: .long, help: "Verbose output with timing information.")
    var verbose: Bool = false

    @Option(name: .long, help: "GPU memory cache limit in MB (default: unlimited). Lower values save memory but may slow inference.")
    var cacheLimit: Int?

    func run() throws {
        guard !imagePaths.isEmpty else {
            throw ValidationError("At least one image path is required")
        }

        let effectiveMode = mode.toProcessingMode()
        let effectiveBaseSize = baseSize ?? effectiveMode.baseSize
        let effectiveImageSize = imageSize ?? effectiveMode.imageSize
        let effectiveCropMode = cropMode || effectiveMode.cropMode

        try runBlocking(
            imagePaths: imagePaths,
            modelPath: model,
            outputPath: output,
            prompt: prompt,
            maxTokens: maxTokens,
            saveImages: saveImages,
            baseSize: effectiveBaseSize,
            imageSize: effectiveImageSize,
            cropMode: effectiveCropMode,
            verbose: verbose,
            cacheLimit: cacheLimit
        )
    }

    private func runBlocking(
        imagePaths: [String],
        modelPath: String,
        outputPath: String?,
        prompt: String,
        maxTokens: Int,
        saveImages: String?,
        baseSize: Int,
        imageSize: Int,
        cropMode: Bool,
        verbose: Bool,
        cacheLimit: Int?
    ) throws {
        let group = DispatchGroup()
        group.enter()

        var capturedError: Error?
        var capturedResults: [String]?

        Task {
            do {
                capturedResults = try await runAsync(
                    imagePaths: imagePaths,
                    modelPath: modelPath,
                    prompt: prompt,
                    maxTokens: maxTokens,
                    baseSize: baseSize,
                    imageSize: imageSize,
                    cropMode: cropMode,
                    verbose: verbose,
                    cacheLimit: cacheLimit
                )
            } catch {
                capturedError = error
            }
            group.leave()
        }

        group.wait()

        if let error = capturedError {
            throw error
        }

        guard let results = capturedResults else {
            return
        }

        for (index, result) in results.enumerated() {
            let imagePath = imagePaths[index]

            if let resultPath = saveImages {
                let actualResultPath: String
                if results.count > 1 {
                    let ext = URL(fileURLWithPath: resultPath).pathExtension
                    let base = resultPath.dropLast(ext.count + 1)
                    actualResultPath = "\(base)_\(index).\(ext)"
                } else {
                    actualResultPath = resultPath
                }

                let boxes = parseBoundingBoxes(from: result)
                if boxes.isEmpty {
                    if verbose {
                        print("[\(index + 1)/\(results.count)] No bounding boxes found in output. Use grounding prompt for detection.")
                    }
                } else {
                    try drawBoundingBoxes(on: imagePath, boxes: boxes, outputPath: actualResultPath)
                    if verbose {
                        print("[\(index + 1)/\(results.count)] Saved \(boxes.count) bounding box(es) to: \(actualResultPath)")
                    }
                }
            }

            if let outputPath {
                let actualOutputPath: String
                if results.count > 1 {
                    let ext = URL(fileURLWithPath: outputPath).pathExtension
                    if ext.isEmpty {
                        actualOutputPath = "\(outputPath)_\(index).txt"
                    } else {
                        let base = outputPath.dropLast(ext.count + 1)
                        actualOutputPath = "\(base)_\(index).\(ext)"
                    }
                } else {
                    actualOutputPath = outputPath
                }

                try result.write(toFile: actualOutputPath, atomically: true, encoding: .utf8)
                if verbose {
                    print("[\(index + 1)/\(results.count)] Output saved to: \(actualOutputPath)")
                }
            } else {
                if results.count > 1 {
                    print("=== [\(index + 1)/\(results.count)] \(imagePath) ===")
                }
                print(result)
                if results.count > 1 && index < results.count - 1 {
                    print("")
                }
            }
        }
    }

    private func runAsync(
        imagePaths: [String],
        modelPath: String,
        prompt: String,
        maxTokens: Int,
        baseSize: Int,
        imageSize: Int,
        cropMode: Bool,
        verbose: Bool,
        cacheLimit: Int?
    ) async throws -> [String] {
        for imagePath in imagePaths {
            guard FileManager.default.fileExists(atPath: imagePath) else {
                throw ValidationError("Image file not found: \(imagePath)")
            }

            guard DeepSeekOCRPipeline.isSupportedImage(imagePath) else {
                throw ValidationError("Unsupported image format for \(imagePath). Supported: \(DeepSeekOCRPipeline.supportedFormats.joined(separator: ", "))")
            }
        }

        if let limit = cacheLimit {
            MLX.GPU.set(cacheLimit: limit * 1024 * 1024)
            if verbose {
                print("GPU cache limit set to \(limit)MB")
            }
        }

        let modelURL = try resolveModelDirectory(modelSpec: modelPath, verbose: verbose)

        if verbose {
            print("Loading model from: \(modelPath)")
            print("Mode: base_size=\(baseSize), image_size=\(imageSize), crop_mode=\(cropMode)")
        }

        let startTime = Date()

        let pipeline = try await DeepSeekOCRPipeline(
            modelURL: modelURL,
            baseSize: baseSize,
            imageSize: imageSize,
            cropMode: cropMode
        )

        if verbose {
            let loadTime = Date().timeIntervalSince(startTime)
            print("Model loaded in \(String(format: "%.2f", loadTime))s")
            print("Processing \(imagePaths.count) image(s)...")
        }

        let ocrStartTime = Date()

        let results: [String]
        if imagePaths.count == 1 {
            let result = try pipeline.recognize(imagePath: imagePaths[0], prompt: prompt, maxTokens: maxTokens)
            results = [result]
        } else {
            results = try pipeline.recognizeBatch(imagePaths: imagePaths, prompt: prompt, maxTokens: maxTokens)
        }

        if verbose {
            let ocrTime = Date().timeIntervalSince(ocrStartTime)
            print("OCR completed in \(String(format: "%.2f", ocrTime))s")
            if imagePaths.count > 1 {
                print("Average time per image: \(String(format: "%.2f", ocrTime / Double(imagePaths.count)))s")
            }
        }

        return results
    }
}

struct InfoCommand: ParsableCommand {
    static var configuration = CommandConfiguration(
        commandName: "info",
        abstract: "Display information about the model and supported formats."
    )

    func run() throws {
        print("DeepSeek-OCR CLI v1.0.0")
        print("")
        print("Supported image formats:")
        for format in DeepSeekOCRPipeline.supportedFormats {
            print("  - \(format)")
        }
        print("")
        print("Processing modes:")
        print("  - base:   1024x1024, no cropping (default, recommended for most images)")
        print("  - gundam: 1024 global + 640 crops (best for large/detailed documents)")
        print("")
        print("Usage examples:")
        print("  deepseek-ocr image.png")
        print("  deepseek-ocr image.png --mode gundam")
        print("  deepseek-ocr image.png --output result.txt")
        print("  deepseek-ocr image.png --markdown")
        print("  deepseek-ocr image.png --model /path/to/model --verbose")
        print("  deepseek-ocr image.png --model deepseek-ai/DeepSeek-OCR")
        print("  deepseek-ocr image.png --prompt \"<|grounding|>Convert the document to markdown.\" --save-images output.png")
        print("")
        print("Model can be specified as:")
        print("  - Local path: /path/to/model or ./models/deepseek-ocr")
        print("  - HuggingFace ID: deepseek-ai/DeepSeek-OCR")
        print("  - HuggingFace ID with revision: deepseek-ai/DeepSeek-OCR:main")
        print("")
        print("Quantization:")
        print("  deepseek-ocr quantize --input models/deepseek-ocr --output temp/quantized")
        print("  deepseek-ocr quantize --input models/deepseek-ocr --output temp/quantized --bits 4")
    }
}

struct QuantizeCommand: ParsableCommand {
    static var configuration = CommandConfiguration(
        commandName: "quantize",
        abstract: "Quantize model weights to reduce memory usage."
    )

    @Option(name: .shortAndLong, help: "Path to the input model directory.")
    var input: String

    @Option(name: .shortAndLong, help: "Path to the output directory for quantized model.")
    var output: String

    @Option(name: .long, help: "Quantization bit width (4 or 8, default: 8).")
    var bits: Int = 8

    @Option(name: .long, help: "Quantization group size (32, 64, or 128, default: 64).")
    var groupSize: Int = 64

    @Option(name: .long, help: "Quantization mode (affine or mxfp4, default: affine).")
    var mode: String = "affine"

    @Option(name: .long, help: "HuggingFace model ID (e.g., deepseek-ai/DeepSeek-OCR).")
    var modelId: String?

    @Option(name: .long, help: "Git revision hash of the source model.")
    var revision: String?

    @Flag(name: .long, help: "Verbose output with progress information.")
    var verbose: Bool = false

    func run() throws {
        let inputURL = URL(fileURLWithPath: input)
        let outputURL = URL(fileURLWithPath: output)

        guard FileManager.default.fileExists(atPath: inputURL.path) else {
            throw ValidationError("Input model directory not found: \(input)")
        }

        guard DeepSeekQuantizer.supportedBits.contains(bits) else {
            throw ValidationError("Invalid bits: \(bits). Supported values: 4, 8")
        }

        guard DeepSeekQuantizer.supportedGroupSizes.contains(groupSize) else {
            throw ValidationError("Invalid group size: \(groupSize). Supported values: 32, 64, 128")
        }

        let quantMode: DeepSeekQuantizationMode
        switch mode.lowercased() {
        case "affine":
            quantMode = .affine
        case "mxfp4":
            quantMode = .mxfp4
        default:
            throw ValidationError("Invalid mode: \(mode). Supported values: affine, mxfp4")
        }

        let spec = DeepSeekQuantizationSpec(
            groupSize: groupSize,
            bits: bits,
            mode: quantMode
        )

        print("Quantizing model...")
        print("  Input: \(inputURL.path)")
        print("  Output: \(outputURL.path)")
        print("  Bits: \(bits)")
        print("  Group size: \(groupSize)")
        print("  Mode: \(mode)")
        if let modelId = modelId {
            print("  Model ID: \(modelId)")
        }
        if let revision = revision {
            print("  Revision: \(revision)")
        }
        print("")

        try DeepSeekQuantizer.quantizeAndSave(
            from: inputURL,
            to: outputURL,
            spec: spec,
            modelId: modelId,
            revision: revision,
            verbose: verbose
        )

        print("")
        print("Quantization complete!")
        print("Quantized model saved to: \(outputURL.path)")
    }
}
