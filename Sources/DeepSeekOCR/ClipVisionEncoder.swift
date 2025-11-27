import Foundation
import MLX
import MLXNN
import MLXFast

public struct ClipVisionConfig {
    public var hiddenSize: Int = 1024
    public var numLayers: Int = 24
    public var numAttentionHeads: Int = 16
    public var ffnHiddenSize: Int = 4096
    public var imageSize: Int = 224
    public var patchSize: Int = 14
    public var layerNormEps: Float = 1e-5
    public var attentionDropout: Float = 0.0

    public init() {}
}

private func quickGelu(_ x: MLXArray) -> MLXArray {
    x * sigmoid(1.702 * x)
}

public class ClipVisionEmbeddings: Module {
    @ModuleInfo(key: "patch_embedding") public var patchEmbedding: Conv2d
    public var classEmbedding: MLXArray
    public var positionEmbedding: MLXArray

    let embedDim: Int
    let imageSize: Int
    let patchSize: Int
    let numPatches: Int

    public init(config: ClipVisionConfig) {
        self.embedDim = config.hiddenSize
        self.imageSize = config.imageSize
        self.patchSize = config.patchSize
        self.numPatches = (config.imageSize / config.patchSize) * (config.imageSize / config.patchSize)

        self._patchEmbedding.wrappedValue = Conv2d(
            inputChannels: 3,
            outputChannels: config.hiddenSize,
            kernelSize: IntOrPair(config.patchSize),
            stride: IntOrPair(config.patchSize),
            bias: false
        )

        self.classEmbedding = MLXRandom.normal([config.hiddenSize])

        let numPositions = numPatches + 1
        self.positionEmbedding = MLXRandom.normal([1, numPositions, config.hiddenSize])

        super.init()
    }

    private func getAbsPos(_ absPos: MLXArray, targetSize: Int) -> MLXArray {
        let currentSize = absPos.dim(1)
        let dim = absPos.dim(-1)

        if currentSize == targetSize {
            return absPos
        }

        let absPosSqueezed = absPos.squeezed(axis: 0)
        let clsToken = absPosSqueezed[0..<1, 0...]
        let oldPosEmbed = absPosSqueezed[1..., 0...]

        let srcSize = Int(sqrt(Double(currentSize - 1)))
        let tgtSize = Int(sqrt(Double(targetSize - 1)))

        if srcSize == tgtSize {
            return absPos
        }

        let posEmbed4D = oldPosEmbed.reshaped([1, srcSize, srcSize, dim])

        let scaleH = Float(tgtSize) / Float(srcSize)
        let scaleW = Float(tgtSize) / Float(srcSize)
        let upsampleLayer = Upsample(scaleFactor: [scaleH, scaleW], mode: .cubic(alignCorners: false))
        let newPosEmbed4D = upsampleLayer(posEmbed4D)

        let newPosEmbed = newPosEmbed4D.reshaped([tgtSize * tgtSize, dim])

        let visionPosEmbed = concatenated([clsToken, newPosEmbed], axis: 0)

        return visionPosEmbed.reshaped([1, tgtSize * tgtSize + 1, dim])
    }

    public func callAsFunction(_ pixelValues: MLXArray, patchEmbeds: MLXArray?) -> MLXArray {
        let batchSize = pixelValues.dim(0)

        let patches: MLXArray
        if let provided = patchEmbeds {
            let h = provided.dim(1)
            let w = provided.dim(2)
            let c = provided.dim(3)
            patches = provided.reshaped(batchSize, h * w, c)
        } else {
            let patchOut = patchEmbedding(pixelValues)
            let h = patchOut.dim(1)
            let w = patchOut.dim(2)
            let c = patchOut.dim(3)
            patches = patchOut.reshaped(batchSize, h * w, c)
        }

        let classEmbeds = classEmbedding.expandedDimensions(axis: 0).expandedDimensions(axis: 0)
        let classEmbedsExpanded = broadcast(classEmbeds, to: [batchSize, 1, embedDim])
        var embeddings = concatenated([classEmbedsExpanded, patches], axis: 1)

        let posEmbed = getAbsPos(positionEmbedding, targetSize: embeddings.dim(1))
        embeddings = embeddings + posEmbed

        return embeddings
    }
}

public class ClipFeedForward: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    public init(hiddenSize: Int, ffnHiddenSize: Int) {
        self._fc1.wrappedValue = Linear(hiddenSize, ffnHiddenSize)
        self._fc2.wrappedValue = Linear(ffnHiddenSize, hiddenSize)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(quickGelu(fc1(x)))
    }
}

public class ClipAttention: Module {
    public let numHeads: Int
    public let headDim: Int
    public let scale: Float

    @ModuleInfo(key: "qkv_proj") public var qkvProj: Linear
    @ModuleInfo(key: "out_proj") public var outProj: Linear

    public init(config: ClipVisionConfig) {
        self.numHeads = config.numAttentionHeads
        self.headDim = config.hiddenSize / config.numAttentionHeads
        self.scale = pow(Float(headDim), -0.5)

        self._qkvProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize * 3)
        self._outProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize)

        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (batchSize, seqLen, _) = (x.dim(0), x.dim(1), x.dim(2))

        let qkv = qkvProj(x)
        let qkvReshaped = qkv.reshaped(batchSize, seqLen, 3, numHeads, headDim)

        let q = qkvReshaped[0..., 0..., 0, 0..., 0...].transposed(0, 2, 1, 3)
        let k = qkvReshaped[0..., 0..., 1, 0..., 0...].transposed(0, 2, 1, 3)
        let v = qkvReshaped[0..., 0..., 2, 0..., 0...].transposed(0, 2, 1, 3)

        let attnOutput = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            mask: .none
        )

        let output = attnOutput.transposed(0, 2, 1, 3).reshaped(batchSize, seqLen, -1)

        return outProj(output)
    }
}

public class ClipTransformerBlock: Module {
    @ModuleInfo(key: "layer_norm1") public var layerNorm1: LayerNorm
    @ModuleInfo(key: "self_attn") public var selfAttn: ClipAttention
    @ModuleInfo(key: "layer_norm2") public var layerNorm2: LayerNorm
    @ModuleInfo(key: "mlp") public var mlp: ClipFeedForward

    public init(config: ClipVisionConfig) {
        self._layerNorm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._selfAttn.wrappedValue = ClipAttention(config: config)
        self._layerNorm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._mlp.wrappedValue = ClipFeedForward(hiddenSize: config.hiddenSize, ffnHiddenSize: config.ffnHiddenSize)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x + selfAttn(layerNorm1(x))
        h = h + mlp(layerNorm2(h))
        return h
    }
}

public class ClipVisionTransformer: Module {
    @ModuleInfo(key: "layers") public var layers: [ClipTransformerBlock]

    public init(config: ClipVisionConfig) {
        var blocks: [ClipTransformerBlock] = []
        for _ in 0..<config.numLayers {
            blocks.append(ClipTransformerBlock(config: config))
        }
        self._layers.wrappedValue = blocks
    }

    public func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        var h = hiddenStates
        for layer in layers {
            h = layer(h)
        }
        return h
    }
}

public class ClipVisionModel: Module {
    @ModuleInfo(key: "embeddings") public var embeddings: ClipVisionEmbeddings
    @ModuleInfo(key: "pre_layrnorm") public var preLayerNorm: LayerNorm
    @ModuleInfo(key: "transformer") public var transformer: ClipVisionTransformer

    let config: ClipVisionConfig

    public init(config: ClipVisionConfig = ClipVisionConfig()) {
        self.config = config
        self._embeddings.wrappedValue = ClipVisionEmbeddings(config: config)
        self._preLayerNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._transformer.wrappedValue = ClipVisionTransformer(config: config)

        super.init()
    }

    public func callAsFunction(_ pixelValues: MLXArray, patchEmbeds: MLXArray? = nil) -> MLXArray {
        let x = embeddings(pixelValues, patchEmbeds: patchEmbeds)
        let hiddenStates = preLayerNorm(x)
        return transformer(hiddenStates)
    }
}
