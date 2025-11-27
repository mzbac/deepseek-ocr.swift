import Foundation
import MLX
import Tokenizers

public class DeepSeekOCRGenerator {
    let model: DeepSeekOCRModel
    let tokenizer: any Tokenizer
    let config: DeepSeekOCRConfig

    private let eosTokenId: Int
    private let imageTokenId: Int
    private let stopTokenIds: Set<Int>

    public init(model: DeepSeekOCRModel, tokenizer: any Tokenizer, config: DeepSeekOCRConfig) {
        self.model = model
        self.tokenizer = tokenizer
        self.config = config

        self.imageTokenId = config.imageTokenIndex
        self.eosTokenId = tokenizer.eosTokenId ?? 1
        self.stopTokenIds = [eosTokenId]
    }

    public func buildPrompt(userPrompt: String = "OCR: ") -> String {
        "\n" + userPrompt.trimmingCharacters(in: .whitespaces)
    }

    public func generate(
        processedImages: ProcessedImages,
        prompt: String = "OCR: ",
        maxNewTokens: Int = 4096,
        temperature: Float = 0.0,
        topP: Float = 1.0
    ) -> GenerationResult {
        let textPrompt = buildPrompt(userPrompt: prompt)
        let textIds = tokenizer.encode(text: textPrompt, addSpecialTokens: false)

        let numImageTokens = processedImages.numImageTokens

        var inputIds: [Int] = []

        if let bosId = tokenizer.bosTokenId {
            inputIds.append(bosId)
        }

        inputIds.append(contentsOf: Array(repeating: imageTokenId, count: numImageTokens))
        inputIds.append(contentsOf: textIds)

        var inputIdArray = MLXArray(inputIds.map { Int32($0) }).reshaped(1, -1)

        let cache = model.newCache()

        var logits = model.forward(
            inputIds: inputIdArray,
            globalView: processedImages.globalView,
            crops: processedImages.crops,
            cropRatio: processedImages.cropRatio,
            cache: cache
        )

        var generatedTokens: [Int] = []
        var generatedText = ""

        for _ in 0..<maxNewTokens {
            let lastLogits = logits[0, -1]

            let nextTokenId: Int
            if temperature <= 0 {
                nextTokenId = argMax(lastLogits).item(Int.self)
            } else {
                nextTokenId = sampleWithTemperature(
                    logits: lastLogits,
                    temperature: temperature,
                    topP: topP
                )
            }

            if stopTokenIds.contains(nextTokenId) {
                break
            }

            generatedTokens.append(nextTokenId)

            let decoded = tokenizer.decode(tokens: [nextTokenId])
            generatedText += decoded

            inputIdArray = MLXArray([Int32(nextTokenId)]).reshaped(1, 1)
            logits = model.forwardGeneration(inputIds: inputIdArray, cache: cache)
        }

        return GenerationResult(
            tokens: generatedTokens,
            text: generatedText,
            tokenCount: generatedTokens.count
        )
    }

    public func generate(
        pixelValues: MLXArray,
        prompt: String = "OCR: ",
        maxNewTokens: Int = 4096,
        temperature: Float = 0.0,
        topP: Float = 1.0
    ) -> GenerationResult {
        let textPrompt = buildPrompt(userPrompt: prompt)
        let textIds = tokenizer.encode(text: textPrompt, addSpecialTokens: false)

        let imageSize = config.visionConfig.imageSize
        let patchSize = config.visionConfig.patchSize
        let downsampleRatio = 4
        let numQueriesBase = Int(ceil(Double(imageSize / patchSize) / Double(downsampleRatio)))
        let numImageTokens = (numQueriesBase + 1) * numQueriesBase + 1

        var inputIds: [Int] = []

        if let bosId = tokenizer.bosTokenId {
            inputIds.append(bosId)
        }

        inputIds.append(contentsOf: Array(repeating: imageTokenId, count: numImageTokens))
        inputIds.append(contentsOf: textIds)

        var inputIdArray = MLXArray(inputIds.map { Int32($0) }).reshaped(1, -1)

        let cache = model.newCache()

        var logits = model.forward(
            inputIds: inputIdArray,
            pixelValues: pixelValues,
            cache: cache
        )

        var generatedTokens: [Int] = []
        var generatedText = ""

        for _ in 0..<maxNewTokens {
            let lastLogits = logits[0, -1]

            let nextTokenId: Int
            if temperature <= 0 {
                nextTokenId = argMax(lastLogits).item(Int.self)
            } else {
                nextTokenId = sampleWithTemperature(
                    logits: lastLogits,
                    temperature: temperature,
                    topP: topP
                )
            }

            if stopTokenIds.contains(nextTokenId) {
                break
            }

            generatedTokens.append(nextTokenId)

            let decoded = tokenizer.decode(tokens: [nextTokenId])
            generatedText += decoded

            inputIdArray = MLXArray([Int32(nextTokenId)]).reshaped(1, 1)
            logits = model.forwardGeneration(inputIds: inputIdArray, cache: cache)
        }

        return GenerationResult(
            tokens: generatedTokens,
            text: generatedText,
            tokenCount: generatedTokens.count
        )
    }

    private func sampleWithTemperature(logits: MLXArray, temperature: Float, topP: Float) -> Int {
        let scaledLogits = logits / temperature

        if topP < 1.0 {
            let probs = softmax(scaledLogits, axis: -1)
            let sortedIndices = argSort(probs, axis: -1)
            let sortedProbs = take(probs, sortedIndices, axis: -1).squeezed(axis: 0)
            let cumulativeProbs = cumsum(sortedProbs, axis: -1)

            let topProbs = MLX.where(
                cumulativeProbs .> (1 - topP), sortedProbs, zeros(like: sortedProbs))

            let sortedToken = categorical(log(topProbs + 1e-10))
            let token = sortedIndices.squeezed(axis: 0)[sortedToken]
            return token.item(Int.self)
        } else {
            let sample = categorical(scaledLogits)
            return sample.item(Int.self)
        }
    }

    public func generateBatch(
        batchImages: BatchProcessedImages,
        prompt: String = "OCR: ",
        maxNewTokens: Int = 4096,
        temperature: Float = 0.0,
        topP: Float = 1.0
    ) -> BatchGenerationResult {
        let batchSize = batchImages.batchSize
        guard batchSize > 0 else {
            return BatchGenerationResult(results: [])
        }

        if batchSize == 1 {
            let result = generate(
                processedImages: batchImages.items[0],
                prompt: prompt,
                maxNewTokens: maxNewTokens,
                temperature: temperature,
                topP: topP
            )
            return BatchGenerationResult(results: [result])
        }

        guard batchImages.canBatchVision else {
            fatalError("Batch processing requires all images to have the same dimensions and no crops. Got varying token counts or crops in batch.")
        }

        return generateBatchInternal(
            batchImages: batchImages,
            prompt: prompt,
            maxNewTokens: maxNewTokens,
            temperature: temperature,
            topP: topP
        )
    }

    private func generateBatchInternal(
        batchImages: BatchProcessedImages,
        prompt: String,
        maxNewTokens: Int,
        temperature: Float,
        topP: Float
    ) -> BatchGenerationResult {
        let batchSize = batchImages.batchSize

        let textPrompt = buildPrompt(userPrompt: prompt)
        let textIds = tokenizer.encode(text: textPrompt, addSpecialTokens: false)
        let numImageTokens = batchImages.items[0].numImageTokens

        var inputIds: [Int] = []
        if let bosId = tokenizer.bosTokenId {
            inputIds.append(bosId)
        }
        inputIds.append(contentsOf: Array(repeating: imageTokenId, count: numImageTokens))
        inputIds.append(contentsOf: textIds)

        let singleInputIds = MLXArray(inputIds.map { Int32($0) })
        var batchedInputIds = MLX.stacked(Array(repeating: singleInputIds, count: batchSize), axis: 0)

        let stackedImages = batchImages.stackedGlobalViews()
        let imageFeatures = model.getImageFeatures(stackedImages)
        eval(imageFeatures)

        let cache = model.newCache()

        let inputsEmbeds = model.mergeInputIdsWithImageFeatures(
            inputIds: batchedInputIds,
            imageFeatures: imageFeatures
        )

        let hiddenStates = model.languageModel.forward(inputsEmbeds, cache: cache)
        var logits = model.lmHead(hiddenStates)

        var generatedTokens: [[Int]] = Array(repeating: [], count: batchSize)
        var finishedMask = Array(repeating: false, count: batchSize)

        for _ in 0..<maxNewTokens {
            if finishedMask.allSatisfy({ $0 }) {
                break
            }

            let lastLogits = logits[0..., -1, 0...]

            let nextTokenIds: MLXArray
            if temperature <= 0 {
                nextTokenIds = argMax(lastLogits, axis: -1)
            } else {
                var tokens: [Int32] = []
                for b in 0..<batchSize {
                    if finishedMask[b] {
                        tokens.append(Int32(eosTokenId))
                    } else {
                        let sampleLogits = lastLogits[b]
                        let nextTokenId = sampleWithTemperature(
                            logits: sampleLogits,
                            temperature: temperature,
                            topP: topP
                        )
                        tokens.append(Int32(nextTokenId))
                    }
                }
                nextTokenIds = MLXArray(tokens)
            }

            eval(nextTokenIds)
            let tokenArray = (0..<batchSize).map { b in
                Int(nextTokenIds[b].item(Int32.self))
            }

            var nextTokens: [Int32] = []
            for b in 0..<batchSize {
                let tokenId = tokenArray[b]
                if finishedMask[b] {
                    nextTokens.append(Int32(eosTokenId))
                } else if stopTokenIds.contains(tokenId) {
                    finishedMask[b] = true
                    nextTokens.append(Int32(eosTokenId))
                } else {
                    generatedTokens[b].append(tokenId)
                    nextTokens.append(Int32(tokenId))
                }
            }

            batchedInputIds = MLXArray(nextTokens).reshaped(batchSize, 1)

            let nextEmbeds = model.languageModel.getEmbedding(batchedInputIds)
            let nextHidden = model.languageModel.forward(nextEmbeds, cache: cache)
            logits = model.lmHead(nextHidden)
        }

        let results = generatedTokens.map { tokens in
            let text = tokenizer.decode(tokens: tokens)
            return GenerationResult(
                tokens: tokens,
                text: text,
                tokenCount: tokens.count
            )
        }

        return BatchGenerationResult(results: results)
    }
}

public struct GenerationResult {
    public let tokens: [Int]
    public let text: String
    public let tokenCount: Int
}

public struct BatchGenerationResult {
    public let results: [GenerationResult]

    public var texts: [String] {
        results.map { $0.text }
    }

    public var batchSize: Int {
        results.count
    }
}
