import Foundation
import MLX
import MLXNN

public class DeepSeekOCRModel: Module {
    @ModuleInfo(key: "sam_model") public var samModel: VisionEncoder
    @ModuleInfo(key: "vision_model") public var clipModel: ClipVisionModel
    @ModuleInfo(key: "projector") var projector: MultiModalProjector

    var imageNewline: MLXArray
    var viewSeparator: MLXArray

    @ModuleInfo(key: "model") public var languageModel: Qwen2ModelInner
    @ModuleInfo(key: "lm_head") public var lmHead: Linear

    let config: DeepSeekOCRConfig

    public init(config: DeepSeekOCRConfig) {
        self.config = config

        self._samModel.wrappedValue = VisionEncoder(config: config.visionConfig)
        self._clipModel.wrappedValue = ClipVisionModel()
        self._projector.wrappedValue = MultiModalProjector(config: config)

        let nEmbed = config.textConfig.hiddenSize
        let embedStd = Float(1.0 / sqrt(Double(nEmbed)))
        self.imageNewline = MLXRandom.normal([nEmbed]) * embedStd
        self.viewSeparator = MLXRandom.normal([nEmbed]) * embedStd

        self._languageModel.wrappedValue = Qwen2ModelInner(config: config.textConfig)
        self._lmHead.wrappedValue = Linear(
            config.textConfig.hiddenSize,
            config.textConfig.vocabSize,
            bias: false
        )

        super.init()
    }

    public func getImageFeatures(_ pixelValues: MLXArray) -> MLXArray {
        let samFeatures = samModel(pixelValues)

        let batchSize = samFeatures.dim(0)
        let samH = samFeatures.dim(1)
        let samW = samFeatures.dim(2)
        let samChannels = samFeatures.dim(3)
        let samFlat = samFeatures.reshaped(batchSize, samH * samW, samChannels)

        let clipFeatures = clipModel(pixelValues, patchEmbeds: samFeatures)
        let clipFeaturesNoCls = clipFeatures[0..., 1..., 0...]

        let concatenated = MLX.concatenated([clipFeaturesNoCls, samFlat], axis: -1)
        var features = projector(concatenated)

        let numTokens = features.dim(1)
        let gridSize = Int(sqrt(Double(numTokens)))
        let hiddenSize = features.dim(2)

        features = features.reshaped(batchSize, gridSize, gridSize, hiddenSize)

        let newlineExpanded = imageNewline.expandedDimensions(axis: 0).expandedDimensions(axis: 0)
        let newlineBroadcast = broadcast(newlineExpanded, to: [batchSize, gridSize, 1, hiddenSize])
        features = MLX.concatenated([features, newlineBroadcast], axis: 2)

        features = features.reshaped(batchSize, -1, hiddenSize)

        let separatorExpanded = viewSeparator.expandedDimensions(axis: 0).expandedDimensions(axis: 0)
        let separatorBroadcast = broadcast(separatorExpanded, to: [batchSize, 1, hiddenSize])
        features = MLX.concatenated([features, separatorBroadcast], axis: 1)

        return features
    }

    public func mergeInputIdsWithImageFeatures(
        inputIds: MLXArray,
        imageFeatures: MLXArray
    ) -> MLXArray {
        let inputsEmbeds = languageModel.getEmbedding(inputIds)
        let imageTokenMask = inputIds .== config.imageTokenIndex

        return mergeEmbeddings(
            inputsEmbeds: inputsEmbeds,
            imageFeatures: imageFeatures,
            mask: imageTokenMask
        )
    }

    private func mergeEmbeddings(
        inputsEmbeds: MLXArray,
        imageFeatures: MLXArray,
        mask: MLXArray
    ) -> MLXArray {
        let seqLen = inputsEmbeds.dim(1)
        let numImageTokens = imageFeatures.dim(1)

        let maskInt = mask.asType(.int32)
        let firstTrueIdxArray = argMax(maskInt, axis: 1)
        let firstTrueIdx = firstTrueIdxArray[0].item(Int.self)

        let prePad = firstTrueIdx
        let postPad = seqLen - firstTrueIdx - numImageTokens

        var alignedImageFeatures = imageFeatures
        if prePad > 0 || postPad > 0 {
            let paddingWidths: [IntOrPair] = [[0, 0], [prePad, max(0, postPad)], [0, 0]]
            alignedImageFeatures = padded(imageFeatures, widths: paddingWidths)
        }

        if alignedImageFeatures.dim(1) > seqLen {
            alignedImageFeatures = alignedImageFeatures[0..., 0..<seqLen, 0...]
        } else if alignedImageFeatures.dim(1) < seqLen {
            let extraPad = seqLen - alignedImageFeatures.dim(1)
            let extraPadWidths: [IntOrPair] = [[0, 0], [0, extraPad], [0, 0]]
            alignedImageFeatures = padded(alignedImageFeatures, widths: extraPadWidths)
        }

        let expandedMask = mask.expandedDimensions(axis: -1)

        eval(expandedMask)
        eval(alignedImageFeatures)
        eval(inputsEmbeds)

        return MLX.which(expandedMask, alignedImageFeatures, inputsEmbeds)
    }

    public func forward(
        inputIds: MLXArray,
        pixelValues: MLXArray?,
        cache: [KVCache]?
    ) -> MLXArray {
        var inputsEmbeds: MLXArray

        if let pixelValues = pixelValues {
            let imageFeatures = getImageFeatures(pixelValues)
            eval(imageFeatures)
            inputsEmbeds = mergeInputIdsWithImageFeatures(
                inputIds: inputIds,
                imageFeatures: imageFeatures
            )
        } else {
            inputsEmbeds = languageModel.getEmbedding(inputIds)
        }

        let hiddenStates = languageModel.forward(inputsEmbeds, cache: cache)
        return lmHead(hiddenStates)
    }

    public func forward(
        inputIds: MLXArray,
        globalView: MLXArray,
        crops: MLXArray?,
        cropRatio: (Int, Int),
        cache: [KVCache]?
    ) -> MLXArray {
        let globalFeatures = getImageFeatures(globalView)
        eval(globalFeatures)

        var allFeatures: MLXArray

        if let crops = crops, cropRatio.0 > 1 || cropRatio.1 > 1 {
            let cropFeatures = getCropFeatures(crops, cropRatio: cropRatio)
            allFeatures = MLX.concatenated([cropFeatures, globalFeatures], axis: 1)
        } else {
            allFeatures = globalFeatures
        }

        let inputsEmbeds = mergeInputIdsWithImageFeatures(
            inputIds: inputIds,
            imageFeatures: allFeatures
        )

        let hiddenStates = languageModel.forward(inputsEmbeds, cache: cache)
        return lmHead(hiddenStates)
    }

    private func getCropFeatures(_ crops: MLXArray, cropRatio: (Int, Int)) -> MLXArray {
        let numCrops = crops.dim(0)

        var cropFeaturesList: [MLXArray] = []

        for i in 0..<numCrops {
            let crop = crops[i].expandedDimensions(axis: 0)
            let cropFeatures = getImageFeaturesNoCrop(crop)
            let cropSlice = cropFeatures[0]
            eval(cropSlice)
            cropFeaturesList.append(cropSlice)
        }

        var localFeatures = stacked(cropFeaturesList, axis: 0)

        let widthCrops = cropRatio.0
        let heightCrops = cropRatio.1

        let numTokensPerCrop = localFeatures.dim(1)
        let hiddenSize = localFeatures.dim(2)

        let gridSize = Int(sqrt(Double(numTokensPerCrop)))
        let h2 = gridSize
        let w2 = gridSize

        localFeatures = localFeatures.reshaped(heightCrops, widthCrops, h2, w2, hiddenSize)
        localFeatures = localFeatures.transposed(0, 2, 1, 3, 4)
        localFeatures = localFeatures.reshaped(heightCrops * h2, widthCrops * w2, hiddenSize)

        let newlineToken = imageNewline.expandedDimensions(axis: 0).expandedDimensions(axis: 0)
        let newlineBroadcast = broadcast(newlineToken, to: [heightCrops * h2, 1, hiddenSize])
        localFeatures = MLX.concatenated([localFeatures, newlineBroadcast], axis: 1)

        localFeatures = localFeatures.reshaped(-1, hiddenSize)

        return localFeatures.expandedDimensions(axis: 0)
    }

    private func getImageFeaturesNoCrop(_ pixelValues: MLXArray) -> MLXArray {
        let samFeatures = samModel(pixelValues)

        let batchSize = samFeatures.dim(0)
        let samH = samFeatures.dim(1)
        let samW = samFeatures.dim(2)
        let samChannels = samFeatures.dim(3)
        let samFlat = samFeatures.reshaped(batchSize, samH * samW, samChannels)

        let clipFeatures = clipModel(pixelValues, patchEmbeds: samFeatures)
        let clipFeaturesNoCls = clipFeatures[0..., 1..., 0...]

        let concatenated = MLX.concatenated([clipFeaturesNoCls, samFlat], axis: -1)

        return projector(concatenated)
    }

    public func forwardGeneration(
        inputIds: MLXArray,
        cache: [KVCache]?
    ) -> MLXArray {
        let embeds = languageModel.getEmbedding(inputIds)
        let hiddenStates = languageModel.forward(embeds, cache: cache)
        return lmHead(hiddenStates)
    }

    public func newCache() -> [KVCache] {
        (0..<config.textConfig.numHiddenLayers).map { _ in KVCache() }
    }
}

extension DeepSeekOCRModel {
    public static func load(from directory: URL) throws -> DeepSeekOCRModel {
        let config = try DeepSeekOCRConfig.load(from: directory)
        let model = DeepSeekOCRModel(config: config)
        try loadWeights(for: model, from: directory)
        return model
    }

    public static func hasQuantization(at directory: URL) -> Bool {
        let manifestURL = directory.appendingPathComponent("quantization.json")
        return FileManager.default.fileExists(atPath: manifestURL.path)
    }

    public static func loadQuantizationManifest(from directory: URL) -> DeepSeekQuantizationManifest? {
        let manifestURL = directory.appendingPathComponent("quantization.json")
        return try? DeepSeekQuantizationManifest.load(from: manifestURL)
    }

    private static func loadWeights(for model: DeepSeekOCRModel, from directory: URL) throws {
        let fileManager = FileManager.default
        let contents = try fileManager.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        let safetensorFiles = contents.filter { $0.pathExtension == "safetensors" }

        if safetensorFiles.isEmpty {
            throw DeepSeekOCRError.modelLoadFailed("No safetensors files found in \(directory.path)")
        }

        var allWeights: [String: MLXArray] = [:]

        for file in safetensorFiles {
            let weights = try MLX.loadArrays(url: file)
            for (key, value) in weights {
                allWeights[key] = value
            }
        }

        let quantManifest = loadQuantizationManifest(from: directory)

        let sanitizedWeights = sanitizeWeights(allWeights)

        if let manifest = quantManifest {
            applyQuantization(to: model, manifest: manifest, weights: sanitizedWeights)
        }

        let parameters = ModuleParameters.unflattened(sanitizedWeights)
        try model.update(parameters: parameters, verify: .noUnusedKeys)

        loadSpecialWeights(for: model, from: allWeights)
    }

    private static func applyQuantization(
        to model: DeepSeekOCRModel,
        manifest: DeepSeekQuantizationManifest,
        weights: [String: MLXArray]
    ) {
        let defaultSpec = (manifest.groupSize, manifest.bits, manifest.mode)

        var quantizedPaths = Set<String>()
        for layer in manifest.layers {
            quantizedPaths.insert(layer.name)
        }

        MLXNN.quantize(model: model) { path, module in
            if weights["\(path).scales"] != nil {
                if let layerInfo = manifest.layers.first(where: { $0.name == path }) {
                    let mode: QuantizationMode = (layerInfo.mode ?? defaultSpec.2) == "mxfp4" ? .mxfp4 : .affine
                    return (layerInfo.groupSize ?? defaultSpec.0, layerInfo.bits ?? defaultSpec.1, mode)
                } else {
                    let mode: QuantizationMode = defaultSpec.2 == "mxfp4" ? .mxfp4 : .affine
                    return (defaultSpec.0, defaultSpec.1, mode)
                }
            }
            return nil
        }
    }

    private static func sanitizeWeights(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var merged: [String: MLXArray] = weights

        let numLayers = max(0, (weights.keys.compactMap { key -> Int? in
            guard key.hasPrefix("model.layers.") else { return nil }
            let comps = key.split(separator: ".")
            return comps.count > 2 ? Int(comps[2]) : nil
        }.max() ?? -1) + 1)

        let expertsInLayer1 = Set(weights.keys.compactMap { key -> Int? in
            guard key.hasPrefix("model.layers.1.mlp.experts.") else { return nil }
            let comps = key.split(separator: ".")
            return comps.count > 5 ? Int(comps[5]) : nil
        })
        let nRouted = expertsInLayer1.isEmpty ? 1 : expertsInLayer1.count

        for l in 1..<numLayers {
            let prefix = "model.layers.\(l)"
            for (projName, swiftName) in [("gate_proj", "gate_proj"), ("down_proj", "down_proj"), ("up_proj", "up_proj")] {
                for attr in ["weight", "bias", "scales", "biases"] {
                    let firstKey = "\(prefix).mlp.experts.0.\(projName).\(attr)"
                    guard weights[firstKey] != nil else { continue }

                    var stackedExperts: [MLXArray] = []
                    for e in 0..<nRouted {
                        let key = "\(prefix).mlp.experts.\(e).\(projName).\(attr)"
                        if let w = weights[key] {
                            stackedExperts.append(w)
                        }
                    }
                    guard !stackedExperts.isEmpty else { continue }
                    merged["\(prefix).mlp.switch_mlp.\(swiftName).\(attr)"] = stacked(stackedExperts)
                }
            }
        }

        var result: [String: MLXArray] = [:]

        for (key, value) in merged {
            var newKey: String?
            var adjustedValue = value

            if key == "model.projector.layers.weight" {
                newKey = "projector.layers.weight"
            } else if key == "model.projector.layers.bias" {
                newKey = "projector.layers.bias"
            } else if key == "model.projector.layers.scales" {
                newKey = "projector.layers.scales"
            } else if key == "model.projector.layers.biases" {
                newKey = "projector.layers.biases"
            } else if key.hasPrefix("lm_head.") {
                newKey = key
            } else if key.contains(".mlp.experts.") && !key.contains(".switch_mlp.") {
                continue
            } else if key.hasPrefix("model.sam_model.") {
                if key.contains("pos_embed") ||
                    key.contains("attn.rel_pos_h") ||
                    key.contains("attn.rel_pos_w") {
                    continue
                }

                var suffix = String(key.dropFirst("model.sam_model.".count))

                if suffix.hasPrefix("neck.0.") {
                    suffix = suffix.replacingOccurrences(of: "neck.0.", with: "neck.conv1.")
                } else if suffix.hasPrefix("neck.1.") {
                    suffix = suffix.replacingOccurrences(of: "neck.1.", with: "neck.layer_norm1.")
                } else if suffix.hasPrefix("neck.2.") {
                    suffix = suffix.replacingOccurrences(of: "neck.2.", with: "neck.conv2.")
                } else if suffix.hasPrefix("neck.3.") {
                    suffix = suffix.replacingOccurrences(of: "neck.3.", with: "neck.layer_norm2.")
                }

                if suffix.contains("blocks.") {
                    suffix = suffix.replacingOccurrences(of: "blocks.", with: "layers.")
                }

                newKey = "sam_model.\(suffix)"
            } else if key.hasPrefix("model.vision_model.") {
                if key.contains("class_embedding") || key.contains("position_embedding") {
                    continue
                }
                let suffix = key.dropFirst("model.vision_model.".count)
                newKey = "vision_model.\(suffix)"
            } else if key.hasPrefix("model.") {
                if key.contains("projector") ||
                    key.contains("image_newline") ||
                    key.contains("view_seperator") ||
                    key.contains("vision_model") ||
                    key.contains("sam_model") {
                    continue
                }

                let suffix = key.dropFirst("model.".count)
                newKey = "model.\(suffix)"
            }

            guard let finalKey = newKey else { continue }

            if finalKey.contains("rotary_emb.inv_freq") { continue }

            if (finalKey.contains("conv") || finalKey.contains("projection") || finalKey.contains("patch_embed") ||
                finalKey.contains("net_2") || finalKey.contains("net_3") || finalKey.contains("patch_embedding")),
               finalKey.contains("weight"),
               value.ndim == 4 {
                let shape = value.shape
                if shape[1] != shape[2] && shape[2] == shape[3] {
                    adjustedValue = value.transposed(0, 2, 3, 1)
                }
            }

            result[finalKey] = adjustedValue
        }

        return result
    }

    private static func loadSpecialWeights(
        for model: DeepSeekOCRModel,
        from weights: [String: MLXArray]
    ) {
        if let newline = weights["model.image_newline"] {
            model.imageNewline = newline
        }

        if let separator = weights["model.view_seperator"] {
            model.viewSeparator = separator
        }

        if let pos = weights["model.sam_model.pos_embed"] {
            model.samModel.posEmbed = pos
        }

        let numLayers = model.config.visionConfig.numHiddenLayers
        for layer in 0..<numLayers {
            let base = "model.sam_model.blocks.\(layer).attn"
            if let relH = weights["\(base).rel_pos_h"] {
                model.samModel.layers[layer].attn.relPosH = relH
            }
            if let relW = weights["\(base).rel_pos_w"] {
                model.samModel.layers[layer].attn.relPosW = relW
            }
        }

        if let clipPos = weights["model.vision_model.embeddings.position_embedding.weight"] {
            model.clipModel.embeddings.positionEmbedding = clipPos.expandedDimensions(axis: 0)
        }

        if let clipCls = weights["model.vision_model.embeddings.class_embedding"] {
            model.clipModel.embeddings.classEmbedding = clipCls
        }
    }
}
