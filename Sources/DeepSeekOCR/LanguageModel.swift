import Foundation
import MLX
import MLXNN
import MLXFast

public class RoPE: Module {
    let dimensions: Int
    let traditional: Bool
    let base: Float
    let scale: Float

    public init(dimensions: Int, traditional: Bool = false, base: Float = 1_000_000, scale: Float = 1.0) {
        self.dimensions = dimensions
        self.traditional = traditional
        self.base = base
        self.scale = scale
    }

    public func callAsFunction(_ x: MLXArray, offset: Int = 0) -> MLXArray {
        MLXFast.RoPE(
            x,
            dimensions: dimensions,
            traditional: traditional,
            base: base,
            scale: scale,
            offset: offset
        )
    }
}

public class KVCache {
    var keys: MLXArray?
    var values: MLXArray?
    public var offset: Int = 0

    public init() {}

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        if let existingKeys = self.keys, let existingValues = self.values {
            self.keys = concatenated([existingKeys, keys], axis: 2)
            self.values = concatenated([existingValues, values], axis: 2)
        } else {
            self.keys = keys
            self.values = values
        }
        self.offset += keys.dim(2)
        return (self.keys!, self.values!)
    }

    public func reset() {
        keys = nil
        values = nil
        offset = 0
    }
}

public class Qwen2Attention: Module {
    let config: DeepSeekOCRTextConfig
    let scale: Float
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    let rope: RoPE

    public init(config: DeepSeekOCRTextConfig) {
        self.config = config
        self.numHeads = config.numAttentionHeads
        self.numKVHeads = config.numKeyValueHeads
        self.headDim = config.hiddenSize / config.numAttentionHeads
        self.scale = pow(Float(headDim), -0.5)

        let dim = config.hiddenSize

        self._qProj.wrappedValue = Linear(dim, numHeads * headDim, bias: false)
        self._kProj.wrappedValue = Linear(dim, numKVHeads * headDim, bias: false)
        self._vProj.wrappedValue = Linear(dim, numKVHeads * headDim, bias: false)
        self._oProj.wrappedValue = Linear(numHeads * headDim, dim, bias: false)

        self.rope = RoPE(
            dimensions: headDim,
            traditional: false,
            base: config.ropeTheta,
            scale: 1.0
        )

        super.init()
    }

    public func callAsFunction(
        _ x: MLXArray,
        mask: MLXArray?,
        cache: KVCache?
    ) -> MLXArray {
        let (B, L, _) = (x.dim(0), x.dim(1), x.dim(2))

        var queries = qProj(x)
        var keys = kProj(x)
        var values = vProj(x)

        queries = queries.reshaped(B, L, numHeads, -1).transposed(0, 2, 1, 3)
        keys = keys.reshaped(B, L, numKVHeads, -1).transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, numKVHeads, -1).transposed(0, 2, 1, 3)

        let offset = cache?.offset ?? 0
        queries = rope(queries, offset: offset)
        keys = rope(keys, offset: offset)

        if let cache = cache {
            (keys, values) = cache.update(keys: keys, values: values)
        }

        if numKVHeads < numHeads {
            let repeats = numHeads / numKVHeads
            keys = expandedKVHeads(keys, repeats: repeats)
            values = expandedKVHeads(values, repeats: repeats)
        }

        var scores = matmul(queries, keys.transposed(0, 1, 3, 2)) * scale

        if let mask = mask {
            scores = scores + mask
        }

        let weights = softmax(scores, axis: -1)
        var output = matmul(weights, values)

        output = output.transposed(0, 2, 1, 3).reshaped(B, L, -1)

        return oProj(output)
    }

    private func expandedKVHeads(_ x: MLXArray, repeats: Int) -> MLXArray {
        let (B, nKVHeads, L, D) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let expanded = x.expandedDimensions(axis: 2)
        let repeated = MLX.repeated(expanded, count: repeats, axis: 2)
        return repeated.reshaped(B, nKVHeads * repeats, L, D)
    }
}

public class Qwen2MLP: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    public init(config: DeepSeekOCRTextConfig) {
        let hiddenSize = config.hiddenSize
        let intermediateSize = config.intermediateSize

        self._gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)

        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

public class DeepseekV2MoEGate: Module {
    let config: DeepSeekOCRTextConfig
    let topK: Int
    let normTopkProb: Bool
    let nRoutedExperts: Int
    let routedScalingFactor: Float
    let nGroup: Int
    let topkGroup: Int?

    @ModuleInfo(key: "weight") var weight: MLXArray

    public init(config: DeepSeekOCRTextConfig) {
        self.config = config
        self.topK = config.numExpertsPerTok ?? 1
        self.normTopkProb = config.normTopkProb ?? false
        self.nRoutedExperts = config.nRoutedExperts ?? 1
        self.routedScalingFactor = config.routedScalingFactor ?? 1.0
        self.nGroup = config.nGroup ?? 1
        self.topkGroup = config.topkGroup

        self._weight.wrappedValue = MLXArray.zeros([self.nRoutedExperts, config.hiddenSize])

        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let (bsz, seqLen, h) = (x.dim(0), x.dim(1), x.dim(2))

        let hiddenStates = x.reshaped(bsz * seqLen, h)

        var logits = matmul(hiddenStates.asType(.float32), weight.T.asType(.float32))
        logits = logits.asType(hiddenStates.dtype)

        let scores = softmax(logits, axis: -1)

        let k = topK
        let nExperts = scores.dim(-1)
        let sortedIdx = argSort(scores, axis: -1)
        let topkIdx = sortedIdx[.ellipsis, (nExperts - k)...]
        var topkWeight = takeAlong(scores, topkIdx, axis: -1)

        if topK > 1 && normTopkProb {
            let denominator = topkWeight.sum(axis: -1, keepDims: true) + MLXArray(1e-20)
            topkWeight = (topkWeight / denominator) * MLXArray(routedScalingFactor)
        } else {
            topkWeight = topkWeight * MLXArray(routedScalingFactor)
        }

        return (topkIdx, topkWeight)
    }
}

public class DeepseekV2MoE: Module {
    let config: DeepSeekOCRTextConfig
    let numExpertsPerTok: Int

    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "gate") var gate: DeepseekV2MoEGate
    @ModuleInfo(key: "shared_experts") var sharedExperts: Qwen2MLP?

    public init(config: DeepSeekOCRTextConfig) {
        self.config = config
        self.numExpertsPerTok = config.numExpertsPerTok ?? 1

        let moeHidden = config.moeIntermediateSize ?? config.intermediateSize
        let nExperts = config.nRoutedExperts ?? 1

        self._switchMLP.wrappedValue = SwitchGLU(
            inputDims: config.hiddenSize,
            hiddenDims: moeHidden,
            numExperts: nExperts,
            activation: silu
        )

        self._gate.wrappedValue = DeepseekV2MoEGate(config: config)

        if let sharedCount = config.nSharedExperts {
            let intermediateSize = moeHidden * sharedCount
            self._sharedExperts.wrappedValue = Qwen2MLP(
                config: DeepSeekOCRTextConfig(
                    vocabSize: config.vocabSize,
                    hiddenSize: config.hiddenSize,
                    intermediateSize: intermediateSize,
                    numHiddenLayers: config.numHiddenLayers,
                    numAttentionHeads: config.numAttentionHeads,
                    numKeyValueHeads: config.numKeyValueHeads,
                    hiddenAct: config.hiddenAct,
                    maxPositionEmbeddings: config.maxPositionEmbeddings,
                    rmsNormEps: config.rmsNormEps,
                    ropeTheta: config.ropeTheta,
                    tieWordEmbeddings: config.tieWordEmbeddings
                )
            )
        }

        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (bsz, seqLen, h) = (x.dim(0), x.dim(1), x.dim(2))

        let xFlat = x.reshaped(bsz * seqLen, 1, h)
        let (indices, scores) = gate(x)
        var y = switchMLP(xFlat, indices)
        y = (y * scores[.ellipsis, .newAxis]).sum(axis: -2)
        y = y.reshaped(bsz, seqLen, h)

        if let shared = sharedExperts {
            y = y + shared(x)
        }

        return y
    }
}

public class RMSNorm: Module {
    let eps: Float
    var weight: MLXArray

    public init(dimensions: Int, eps: Float = 1e-6) {
        self.eps = eps
        self.weight = MLXArray.ones([dimensions])
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: weight, eps: eps)
    }
}

public class Qwen2DecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen2Attention
    @ModuleInfo(key: "mlp") var mlp: Module
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    public init(config: DeepSeekOCRTextConfig, layerIndex: Int) {
        self._selfAttn.wrappedValue = Qwen2Attention(config: config)

        let nExperts = config.nRoutedExperts ?? 0
        let moeFreq = config.moeLayerFreq ?? 1
        let firstDense = config.firstKDenseReplace ?? 0
        let useMoE = nExperts > 0 && layerIndex >= firstDense && moeFreq > 0 && (layerIndex % moeFreq == 0)

        if useMoE {
            self._mlp.wrappedValue = DeepseekV2MoE(config: config)
        } else {
            self._mlp.wrappedValue = Qwen2MLP(config: config)
        }
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)

        super.init()
    }

    public func callAsFunction(
        _ x: MLXArray,
        mask: MLXArray?,
        cache: KVCache?
    ) -> MLXArray {
        var h = selfAttn(inputLayerNorm(x), mask: mask, cache: cache)
        h = x + h

        let mlpOutput: MLXArray
        if let dense = mlp as? Qwen2MLP {
            mlpOutput = dense(postAttentionLayerNorm(h))
        } else if let moe = mlp as? DeepseekV2MoE {
            mlpOutput = moe(postAttentionLayerNorm(h))
        } else {
            mlpOutput = postAttentionLayerNorm(h)
        }
        return h + mlpOutput
    }
}

public class Qwen2ModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Qwen2DecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    let config: DeepSeekOCRTextConfig

    public init(config: DeepSeekOCRTextConfig) {
        self.config = config

        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)

        var decoderLayers: [Qwen2DecoderLayer] = []
        for i in 0..<config.numHiddenLayers {
            decoderLayers.append(Qwen2DecoderLayer(config: config, layerIndex: i))
        }
        self._layers.wrappedValue = decoderLayers

        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)

        super.init()
    }

    public func callAsFunction(
        _ inputIds: MLXArray,
        cache: [KVCache]?
    ) -> MLXArray {
        let h = embedTokens(inputIds)
        return forward(h, cache: cache)
    }

    public func forward(
        _ inputsEmbeds: MLXArray,
        cache: [KVCache]?
    ) -> MLXArray {
        var h = inputsEmbeds
        let mask = createAttentionMask(h: h, cache: cache)

        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: mask, cache: cache?[i])
        }

        return norm(h)
    }

    private func createAttentionMask(h: MLXArray, cache: [KVCache]?) -> MLXArray? {
        let n = h.dim(1)
        let offset = cache?.first?.offset ?? 0

        if n == 1 {
            return nil
        }

        var rinds = MLXArray(Int32(0) ..< Int32(offset + n))
        var linds = offset != 0 ? MLXArray(Int32(offset) ..< Int32(offset + n)) : rinds
        linds = linds[0..., .newAxis]
        rinds = rinds[.newAxis]

        let mask = linds .>= rinds
        let additiveMask = MLX.where(mask, MLXArray(Float(0)), MLXArray(Float(-1e9)))

        return additiveMask.reshaped(1, 1, n, offset + n)
    }

    public func getEmbedding(_ inputIds: MLXArray) -> MLXArray {
        embedTokens(inputIds)
    }
}

public class Qwen2LanguageModel: Module {
    @ModuleInfo(key: "model") var model: Qwen2ModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    let config: DeepSeekOCRTextConfig
    public let vocabSize: Int

    public init(config: DeepSeekOCRTextConfig) {
        self.config = config
        self.vocabSize = config.vocabSize

        self._model.wrappedValue = Qwen2ModelInner(config: config)

        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        }

        super.init()
    }

    public func callAsFunction(
        _ inputIds: MLXArray,
        cache: [KVCache]?
    ) -> MLXArray {
        var out = model(inputIds, cache: cache)
        out = computeLogits(out)
        return out
    }

    public func forward(
        inputsEmbeds: MLXArray,
        cache: [KVCache]?
    ) -> MLXArray {
        var out = model.forward(inputsEmbeds, cache: cache)
        out = computeLogits(out)
        return out
    }

    private func computeLogits(_ hiddenStates: MLXArray) -> MLXArray {
        if let lmHead = lmHead {
            return lmHead(hiddenStates)
        } else {
            return model.embedTokens.asLinear(hiddenStates)
        }
    }

    public func getInputEmbeddings(_ inputIds: MLXArray) -> MLXArray {
        model.getEmbedding(inputIds)
    }

    public func newCache() -> [KVCache] {
        (0..<config.numHiddenLayers).map { _ in KVCache() }
    }
}
