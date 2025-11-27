import CoreImage
import Foundation
import MLX
import Tokenizers
import Hub

public class DeepSeekOCRPipeline {
    public let model: DeepSeekOCRModel
    public let tokenizer: any Tokenizer
    public let imageProcessor: DeepSeekOCRImageProcessor
    public let generator: DeepSeekOCRGenerator
    public let config: DeepSeekOCRConfig
    public let processingMode: ProcessingMode

    public convenience init(modelPath: String) async throws {
        let modelURL = URL(fileURLWithPath: modelPath)
        try await self.init(modelURL: modelURL, mode: .base)
    }

    public convenience init(modelURL: URL) async throws {
        try await self.init(modelURL: modelURL, mode: .base)
    }

    public init(modelURL: URL, mode: ProcessingMode) async throws {
        self.processingMode = mode
        self.config = try DeepSeekOCRConfig.load(from: modelURL)
        self.model = try DeepSeekOCRModel.load(from: modelURL)
        self.tokenizer = try await AutoTokenizer.from(modelFolder: modelURL)
        self.imageProcessor = DeepSeekOCRImageProcessor(mode: mode)
        self.generator = DeepSeekOCRGenerator(model: model, tokenizer: tokenizer, config: config)
    }

    public init(
        modelURL: URL,
        baseSize: Int,
        imageSize: Int,
        cropMode: Bool
    ) async throws {
        self.processingMode = .base
        self.config = try DeepSeekOCRConfig.load(from: modelURL)
        self.model = try DeepSeekOCRModel.load(from: modelURL)
        self.tokenizer = try await AutoTokenizer.from(modelFolder: modelURL)
        self.imageProcessor = DeepSeekOCRImageProcessor(
            baseSize: baseSize,
            imageSize: imageSize,
            cropMode: cropMode
        )
        self.generator = DeepSeekOCRGenerator(model: model, tokenizer: tokenizer, config: config)
    }

    public func recognize(imagePath: String, prompt: String = "OCR: ", maxTokens: Int = 4096) throws -> String {
        let processedImages = try imageProcessor.process(imageAt: imagePath)
        return recognize(processedImages: processedImages, prompt: prompt, maxTokens: maxTokens)
    }

    public func recognize(image: CIImage, prompt: String = "OCR: ", maxTokens: Int = 4096) -> String {
        let processedImages = imageProcessor.process(image)
        return recognize(processedImages: processedImages, prompt: prompt, maxTokens: maxTokens)
    }

    public func recognize(processedImages: ProcessedImages, prompt: String = "OCR: ", maxTokens: Int = 4096) -> String {
        let result = generator.generate(
            processedImages: processedImages,
            prompt: prompt,
            maxNewTokens: maxTokens,
            temperature: 0.0,
            topP: 1.0
        )
        return result.text
    }

    public func recognize(pixelValues: MLXArray, prompt: String = "OCR: ", maxTokens: Int = 4096) -> String {
        let result = generator.generate(
            pixelValues: pixelValues,
            prompt: prompt,
            maxNewTokens: maxTokens,
            temperature: 0.0,
            topP: 1.0
        )
        return result.text
    }

    public func recognizeBatch(imagePaths: [String], prompt: String = "OCR: ", maxTokens: Int = 4096) throws -> [String] {
        let batchImages = try imageProcessor.processBatch(imagesAt: imagePaths)

        if batchImages.canBatchVision {
            let result = generator.generateBatch(
                batchImages: batchImages,
                prompt: prompt,
                maxNewTokens: maxTokens,
                temperature: 0.0,
                topP: 1.0
            )
            return result.texts
        }

        return try imagePaths.map { path in
            try recognize(imagePath: path, prompt: prompt, maxTokens: maxTokens)
        }
    }

    public func recognizeBatch(images: [CIImage], prompt: String = "OCR: ", maxTokens: Int = 4096) -> [String] {
        let batchImages = imageProcessor.processBatch(images)

        if batchImages.canBatchVision {
            let result = generator.generateBatch(
                batchImages: batchImages,
                prompt: prompt,
                maxNewTokens: maxTokens,
                temperature: 0.0,
                topP: 1.0
            )
            return result.texts
        }

        return images.map { image in
            recognize(image: image, prompt: prompt, maxTokens: maxTokens)
        }
    }
}

extension DeepSeekOCRPipeline {
    public static let supportedFormats = ["jpg", "jpeg", "png", "gif", "bmp", "tiff", "webp"]

    public static func isSupportedImage(_ path: String) -> Bool {
        let ext = URL(fileURLWithPath: path).pathExtension.lowercased()
        return supportedFormats.contains(ext)
    }
}
