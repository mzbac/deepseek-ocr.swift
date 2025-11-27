import CoreImage
import CoreImage.CIFilterBuiltins
import Foundation
import MLX

public enum ProcessingMode: String, CaseIterable {
    case base
    case gundam

    public var baseSize: Int {
        switch self {
        case .base: return 1024
        case .gundam: return 1024
        }
    }

    public var imageSize: Int {
        switch self {
        case .base: return 1024
        case .gundam: return 640
        }
    }

    public var cropMode: Bool {
        switch self {
        case .gundam: return true
        default: return false
        }
    }
}

public struct ProcessedImages {
    public let globalView: MLXArray
    public let crops: MLXArray?
    public let cropRatio: (Int, Int)
    public let numImageTokens: Int
}

public struct BatchProcessedImages {
    public let items: [ProcessedImages]

    public var batchSize: Int { items.count }

    public var maxNumImageTokens: Int {
        items.map { $0.numImageTokens }.max() ?? 0
    }

    public var canBatchVision: Bool {
        guard let first = items.first else { return false }
        return items.allSatisfy { $0.numImageTokens == first.numImageTokens && $0.crops == nil }
    }

    public func stackedGlobalViews() -> MLXArray {
        let views = items.map { $0.globalView.squeezed(axis: 0) }  // Each is [H, W, C]
        return MLX.stacked(views, axis: 0)  // [B, H, W, C]
    }
}

public struct DeepSeekOCRImageProcessor {
    public static let imageMean: (CGFloat, CGFloat, CGFloat) = (0.5, 0.5, 0.5)
    public static let imageStd: (CGFloat, CGFloat, CGFloat) = (0.5, 0.5, 0.5)

    public let baseSize: Int
    public let imageSize: Int
    public let cropMode: Bool
    public let minPatches: Int
    public let maxPatches: Int

    private let context = CIContext()

    public init(
        baseSize: Int = 1024,
        imageSize: Int = 1024,
        cropMode: Bool = false,
        minPatches: Int = 2,
        maxPatches: Int = 9
    ) {
        self.baseSize = baseSize
        self.imageSize = imageSize
        self.cropMode = cropMode
        self.minPatches = minPatches
        self.maxPatches = maxPatches
    }

    public init(mode: ProcessingMode) {
        self.baseSize = mode.baseSize
        self.imageSize = mode.imageSize
        self.cropMode = mode.cropMode
        self.minPatches = 2
        self.maxPatches = 9
    }

    public func process(imageAt path: String) throws -> ProcessedImages {
        let url = URL(fileURLWithPath: path)
        return try process(imageAt: url)
    }

    public func process(imageAt url: URL) throws -> ProcessedImages {
        guard let ciImage = CIImage(contentsOf: url) else {
            throw DeepSeekOCRError.imageLoadFailed(url.path)
        }
        return process(ciImage)
    }

    public func process(_ image: CIImage) -> ProcessedImages {
        let patchSize = 16
        let downsampleRatio = 4

        if cropMode {
            return processCropMode(image, patchSize: patchSize, downsampleRatio: downsampleRatio)
        } else {
            return processNoCropMode(image, patchSize: patchSize, downsampleRatio: downsampleRatio)
        }
    }

    private func processNoCropMode(_ image: CIImage, patchSize: Int, downsampleRatio: Int) -> ProcessedImages {
        let targetSize = CGSize(width: CGFloat(imageSize), height: CGFloat(imageSize))

        let processedImage: CIImage
        if imageSize <= 640 {
            processedImage = resizeDirectly(image, to: targetSize)
        } else {
            processedImage = padToSquare(image, targetSize: targetSize)
        }

        let globalView = normalizeAndConvert(processedImage)

        let numQueries = Int(ceil(Double(imageSize / patchSize) / Double(downsampleRatio)))
        let numImageTokens = (numQueries + 1) * numQueries + 1

        return ProcessedImages(
            globalView: globalView,
            crops: nil,
            cropRatio: (1, 1),
            numImageTokens: numImageTokens
        )
    }

    private func processCropMode(_ image: CIImage, patchSize: Int, downsampleRatio: Int) -> ProcessedImages {
        let originalWidth = Int(image.extent.width)
        let originalHeight = Int(image.extent.height)

        var cropRatio: (Int, Int)
        var cropImages: [CIImage] = []

        if originalWidth <= 640 && originalHeight <= 640 {
            cropRatio = (1, 1)
        } else {
            cropRatio = findClosestAspectRatio(
                width: originalWidth,
                height: originalHeight,
                imageSize: imageSize,
                minPatches: minPatches,
                maxPatches: maxPatches
            )

            if cropRatio.0 > 1 || cropRatio.1 > 1 {
                cropImages = dynamicPreprocess(
                    image,
                    imageSize: imageSize,
                    targetRatio: cropRatio
                )
            }
        }

        let globalTargetSize = CGSize(width: CGFloat(baseSize), height: CGFloat(baseSize))
        let paddedGlobal = padToSquare(image, targetSize: globalTargetSize)
        let globalView = normalizeAndConvert(paddedGlobal)

        var cropsArray: MLXArray? = nil
        if !cropImages.isEmpty {
            let processedCrops = cropImages.map { normalizeAndConvert($0).squeezed(axis: 0) }
            cropsArray = stacked(processedCrops, axis: 0)
        }

        let numQueriesBase = Int(ceil(Double(baseSize / patchSize) / Double(downsampleRatio)))
        let numQueries = Int(ceil(Double(imageSize / patchSize) / Double(downsampleRatio)))

        var numImageTokens = (numQueriesBase + 1) * numQueriesBase + 1

        if cropRatio.0 > 1 || cropRatio.1 > 1 {
            numImageTokens += (numQueries * cropRatio.0 + 1) * (numQueries * cropRatio.1)
        }

        return ProcessedImages(
            globalView: globalView,
            crops: cropsArray,
            cropRatio: cropRatio,
            numImageTokens: numImageTokens
        )
    }

    private func findClosestAspectRatio(
        width: Int,
        height: Int,
        imageSize: Int,
        minPatches: Int,
        maxPatches: Int
    ) -> (Int, Int) {
        let aspectRatio = Double(width) / Double(height)
        let area = width * height

        var targetRatios: [(Int, Int)] = []
        for n in minPatches...maxPatches {
            for i in 1...n {
                for j in 1...n {
                    if i * j <= maxPatches && i * j >= minPatches {
                        targetRatios.append((i, j))
                    }
                }
            }
        }
        targetRatios.sort { $0.0 * $0.1 < $1.0 * $1.1 }

        var bestRatioDiff = Double.infinity
        var bestRatio = (1, 1)

        for ratio in targetRatios {
            let targetAspectRatio = Double(ratio.0) / Double(ratio.1)
            let ratioDiff = abs(aspectRatio - targetAspectRatio)

            if ratioDiff < bestRatioDiff {
                bestRatioDiff = ratioDiff
                bestRatio = ratio
            } else if ratioDiff == bestRatioDiff {
                if Double(area) > 0.5 * Double(imageSize * imageSize * ratio.0 * ratio.1) {
                    bestRatio = ratio
                }
            }
        }

        return bestRatio
    }

    private func dynamicPreprocess(
        _ image: CIImage,
        imageSize: Int,
        targetRatio: (Int, Int)
    ) -> [CIImage] {
        let targetWidth = imageSize * targetRatio.0
        let targetHeight = imageSize * targetRatio.1
        let blocks = targetRatio.0 * targetRatio.1

        let resizedImage = resizeDirectly(
            image,
            to: CGSize(width: CGFloat(targetWidth), height: CGFloat(targetHeight))
        )

        var processedImages: [CIImage] = []
        for i in 0..<blocks {
            let col = i % targetRatio.0
            let row = i / targetRatio.0
            let flippedRow = targetRatio.1 - 1 - row

            let cropRect = CGRect(
                x: CGFloat(col * imageSize),
                y: CGFloat(flippedRow * imageSize),
                width: CGFloat(imageSize),
                height: CGFloat(imageSize)
            )

            let croppedImage = resizedImage.cropped(to: cropRect)
            let translatedImage = croppedImage.transformed(
                by: CGAffineTransform(translationX: -cropRect.origin.x, y: -cropRect.origin.y)
            )
            processedImages.append(translatedImage)
        }

        return processedImages
    }

    private func resizeDirectly(_ image: CIImage, to size: CGSize) -> CIImage {
        let scaleX = size.width / image.extent.width
        let scaleY = size.height / image.extent.height

        let filter = CIFilter.bicubicScaleTransform()
        filter.inputImage = image
        filter.scale = Float(scaleY)
        filter.aspectRatio = Float(scaleX / scaleY)
        let scaledImage = filter.outputImage!

        return scaledImage.cropped(to: CGRect(origin: .zero, size: size))
    }

    private func padToSquare(_ image: CIImage, targetSize: CGSize) -> CIImage {
        let originalWidth = image.extent.width
        let originalHeight = image.extent.height

        let scaleX = targetSize.width / originalWidth
        let scaleY = targetSize.height / originalHeight
        let scale = min(scaleX, scaleY)

        let scaledWidth = originalWidth * scale
        let scaledHeight = originalHeight * scale

        let scaleTransform = CGAffineTransform(scaleX: scale, y: scale)
        var scaledImage = image.transformed(by: scaleTransform)

        let padX = (targetSize.width - scaledWidth) / 2
        let padY = (targetSize.height - scaledHeight) / 2

        let translateTransform = CGAffineTransform(translationX: padX, y: padY)
        scaledImage = scaledImage.transformed(by: translateTransform)

        let fillColor = CIColor(red: 0.5, green: 0.5, blue: 0.5, alpha: 1.0)
        let backgroundRect = CGRect(origin: .zero, size: targetSize)
        let background = CIImage(color: fillColor).cropped(to: backgroundRect)

        let composited = scaledImage.composited(over: background)

        return composited.cropped(to: backgroundRect)
    }

    private func normalizeAndConvert(_ image: CIImage) -> MLXArray {
        let rawArray = asMLXArrayRaw(image)
        let normalized = (rawArray - 0.5) / 0.5
        return normalized.asType(.bfloat16)
    }

    private func asMLXArrayRaw(_ image: CIImage) -> MLXArray {
        let size = image.extent.size
        let w = Int(size.width.rounded())
        let h = Int(size.height.rounded())

        let format = CIFormat.RGBA8
        let componentsPerPixel = 4
        let bytesPerPixel = componentsPerPixel
        let bytesPerRow = w * bytesPerPixel

        var data = Data(count: w * h * bytesPerPixel)
        data.withUnsafeMutableBytes { ptr in
            let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
            context.render(
                image,
                toBitmap: ptr.baseAddress!,
                rowBytes: bytesPerRow,
                bounds: image.extent,
                format: format,
                colorSpace: colorSpace
            )
            context.clearCaches()
        }

        let uint8Array = MLXArray(data, [h, w, 4], type: UInt8.self)
        var array = uint8Array.asType(.float32) / 255.0
        array = array[0..., 0..., ..<3]
        array = array.reshaped(1, h, w, 3)

        return array
    }

    public func processSingle(imageAt path: String) throws -> MLXArray {
        let result = try process(imageAt: path)
        return result.globalView
    }

    public func processSingle(_ image: CIImage) -> MLXArray {
        let result = process(image)
        return result.globalView
    }

    public func processBatch(imagesAt paths: [String]) throws -> BatchProcessedImages {
        let items = try paths.map { try process(imageAt: $0) }
        return BatchProcessedImages(items: items)
    }

    public func processBatch(_ images: [CIImage]) -> BatchProcessedImages {
        let items = images.map { process($0) }
        return BatchProcessedImages(items: items)
    }
}

public enum DeepSeekOCRError: LocalizedError {
    case imageLoadFailed(String)
    case modelLoadFailed(String)
    case tokenizerLoadFailed(String)
    case imageRequired
    case configurationError(String)
    case generationError(String)

    public var errorDescription: String? {
        switch self {
        case .imageLoadFailed(let path):
            return "Failed to load image at: \(path)"
        case .modelLoadFailed(let message):
            return "Failed to load model: \(message)"
        case .tokenizerLoadFailed(let message):
            return "Failed to load tokenizer: \(message)"
        case .imageRequired:
            return "Image is required for OCR"
        case .configurationError(let message):
            return "Configuration error: \(message)"
        case .generationError(let message):
            return "Generation error: \(message)"
        }
    }
}
