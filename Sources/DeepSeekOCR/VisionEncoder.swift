import Foundation
import MLX
import MLXNN
import MLXFast

public class VisionMLP: Module {
    @ModuleInfo(key: "lin1") var lin1: Linear
    @ModuleInfo(key: "lin2") var lin2: Linear

    public init(hiddenSize: Int, mlpDim: Int) {
        self._lin1.wrappedValue = Linear(hiddenSize, mlpDim)
        self._lin2.wrappedValue = Linear(mlpDim, hiddenSize)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        lin2(gelu(lin1(x)))
    }
}

public class VisionAttention: Module {
    let numHeads: Int
    let scale: Float
    let windowSize: Int
    let useRelPos: Bool

    @ModuleInfo(key: "qkv") var qkv: Linear
    @ModuleInfo(key: "proj") var proj: Linear

    var relPosH: MLXArray?
    var relPosW: MLXArray?

    public init(config: DeepSeekOCRVisionConfig, windowSize: Int) {
        self.numHeads = config.numAttentionHeads
        let headDim = config.hiddenSize / config.numAttentionHeads
        self.scale = pow(Float(headDim), -0.5)
        self.windowSize = windowSize
        self.useRelPos = config.useRelPos

        self._qkv.wrappedValue = Linear(config.hiddenSize, config.hiddenSize * 3, bias: config.qkvBias)
        self._proj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize)

        if useRelPos {
            let inputSize = windowSize > 0 ? windowSize : (config.imageSize / config.patchSize)
            self.relPosH = MLXArray.zeros([2 * inputSize - 1, headDim])
            self.relPosW = MLXArray.zeros([2 * inputSize - 1, headDim])
        }

        super.init()
    }

    private func getRelPos(qSize: Int, kSize: Int, relPos: MLXArray) -> MLXArray {
        let maxRelDist = 2 * max(qSize, kSize) - 1

        var relPosResized = relPos

        if relPos.dim(0) != maxRelDist {
            let relPos3D = relPos.expandedDimensions(axis: 0)
            let scale = Float(maxRelDist) / Float(relPos.dim(0))
            let upsampleLayer = Upsample(scaleFactor: [scale], mode: .linear(alignCorners: false))
            let resized3D = upsampleLayer(relPos3D)
            relPosResized = resized3D.squeezed(axis: 0)
        }

        let qCoords = MLXArray(Array(0..<qSize).map { Float($0) * max(Float(kSize) / Float(qSize), 1.0) })
        let kCoords = MLXArray(Array(0..<kSize).map { Float($0) * max(Float(qSize) / Float(kSize), 1.0) })

        let qCoordsExpanded = qCoords.reshaped(qSize, 1)
        let kCoordsExpanded = kCoords.reshaped(1, kSize)
        let offset = Float(kSize - 1) * max(Float(qSize) / Float(kSize), 1.0)
        let relativeCoords = qCoordsExpanded - kCoordsExpanded + offset

        let indices = relativeCoords.asType(.int32)
        return relPosResized[indices]
    }

    private func computeRelPosBias(
        query: MLXArray,
        height: Int,
        width: Int
    ) -> (MLXArray, MLXArray)? {
        guard useRelPos, let relPosH = relPosH, let relPosW = relPosW else {
            return nil
        }

        let batchTimesHeads = query.dim(0)
        let dim = query.dim(-1)

        let rQ = query.reshaped(batchTimesHeads, height, width, dim)

        let relH = getRelPos(qSize: height, kSize: height, relPos: relPosH)
        let relW = getRelPos(qSize: width, kSize: width, relPos: relPosW)

        let relHResult = matmul(rQ, relH.swappedAxes(-2, -1))

        let rQTransposed = rQ.transposed(0, 2, 1, 3)
        var relWResult = matmul(rQTransposed, relW.swappedAxes(-2, -1))
        relWResult = relWResult.transposed(0, 2, 1, 3)

        let relHBias = relHResult.reshaped(batchTimesHeads, height * width, height, 1)
        let relWBias = relWResult.reshaped(batchTimesHeads, height * width, 1, width)

        return (relHBias, relWBias)
    }

    public func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        let (batchSize, height, width, _) = (
            hiddenStates.dim(0),
            hiddenStates.dim(1),
            hiddenStates.dim(2),
            hiddenStates.dim(3)
        )

        var qkvOut = qkv(hiddenStates)

        qkvOut = qkvOut
            .reshaped(batchSize, height * width, 3, numHeads, -1)
            .transposed(2, 0, 3, 1, 4)

        let qkvFlat = qkvOut.reshaped(3, batchSize * numHeads, height * width, -1)
        let qFlat = qkvFlat[0]

        var attnBias: MLXArray? = nil
        if useRelPos, let relPos = computeRelPosBias(query: qFlat, height: height, width: width) {
            let (relHBias, relWBias) = relPos
            let combined = relHBias + relWBias
            attnBias = combined.reshaped(batchSize, numHeads, height * width, height * width)
        }

        let q = qkvOut[0]
        let k = qkvOut[1]
        let v = qkvOut[2]

        var attnOutput: MLXArray
        if let bias = attnBias {
            attnOutput = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v,
                scale: scale, mask: bias
            )
        } else {
            attnOutput = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v,
                scale: scale, mask: .none
            )
        }

        attnOutput = attnOutput
            .reshaped(batchSize, numHeads, height, width, -1)
            .transposed(0, 2, 3, 1, 4)
            .reshaped(batchSize, height, width, -1)

        return proj(attnOutput)
    }
}

public class VisionLayer: Module {
    @ModuleInfo(key: "norm1") var layerNorm1: LayerNorm
    @ModuleInfo(key: "attn") var attn: VisionAttention
    @ModuleInfo(key: "norm2") var layerNorm2: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: VisionMLP

    let windowSize: Int

    public init(config: DeepSeekOCRVisionConfig, windowSize: Int) {
        self.windowSize = windowSize
        self._layerNorm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._attn.wrappedValue = VisionAttention(config: config, windowSize: windowSize)
        self._layerNorm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._mlp.wrappedValue = VisionMLP(hiddenSize: config.hiddenSize, mlpDim: config.mlpDim)
    }

    private func windowPartition(_ hiddenStates: MLXArray, windowSize: Int) -> (MLXArray, (Int, Int), Int) {
        let (batchSize, height, width, channels) = (
            hiddenStates.dim(0),
            hiddenStates.dim(1),
            hiddenStates.dim(2),
            hiddenStates.dim(3)
        )

        let padH = (windowSize - height % windowSize) % windowSize
        let padW = (windowSize - width % windowSize) % windowSize

        var h = hiddenStates
        if padH > 0 || padW > 0 {
            h = padded(h, widths: [.init((0, 0)), .init((0, padH)), .init((0, padW)), .init((0, 0))])
        }

        let padHeight = height + padH
        let padWidth = width + padW

        h = h.reshaped(
            batchSize,
            padHeight / windowSize, windowSize,
            padWidth / windowSize, windowSize,
            channels
        )
        h = h.transposed(0, 1, 3, 2, 4, 5)
        let windows = h.reshaped(-1, windowSize, windowSize, channels)

        return (windows, (padHeight, padWidth), batchSize)
    }

    private func windowUnpartition(
        _ windows: MLXArray,
        windowSize: Int,
        paddingShape: (Int, Int),
        originalShape: (Int, Int),
        batchSize: Int
    ) -> MLXArray {
        let (padHeight, padWidth) = paddingShape
        let (height, width) = originalShape
        let channels = windows.dim(-1)

        var h = windows.reshaped(
            batchSize,
            padHeight / windowSize,
            padWidth / windowSize,
            windowSize, windowSize,
            channels
        )
        h = h.transposed(0, 1, 3, 2, 4, 5)
        h = h.reshaped(batchSize, padHeight, padWidth, channels)

        if padHeight > height || padWidth > width {
            h = h[0..., 0..<height, 0..<width, 0...]
        }

        return h
    }

    public func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        let residual = hiddenStates
        var h = layerNorm1(hiddenStates)

        let (height, width) = (h.dim(1), h.dim(2))

        var paddingShape: (Int, Int)?
        var originalBatchSize: Int?
        if windowSize > 0 {
            let result = windowPartition(h, windowSize: windowSize)
            h = result.0
            paddingShape = result.1
            originalBatchSize = result.2
        }

        h = attn(h)

        if windowSize > 0, let padding = paddingShape, let batchSize = originalBatchSize {
            h = windowUnpartition(h, windowSize: windowSize, paddingShape: padding, originalShape: (height, width), batchSize: batchSize)
        }

        h = residual + h

        h = h + mlp(layerNorm2(h))

        return h
    }
}

public class PatchEmbeddings: Module {
    @ModuleInfo(key: "proj") public var projection: Conv2d

    let imageSize: Int
    let patchSize: Int
    let numPatches: Int

    public init(config: DeepSeekOCRVisionConfig) {
        self.imageSize = config.imageSize
        self.patchSize = config.patchSize
        self.numPatches = (config.imageSize / config.patchSize) * (config.imageSize / config.patchSize)

        self._projection.wrappedValue = Conv2d(
            inputChannels: config.numChannels,
            outputChannels: config.hiddenSize,
            kernelSize: IntOrPair(config.patchSize),
            stride: IntOrPair(config.patchSize)
        )
    }

    public func callAsFunction(_ pixelValues: MLXArray) -> MLXArray {
        projection(pixelValues)
    }
}

public class VisionNeck: Module {
    @ModuleInfo(key: "conv1") var conv1: Conv2d
    @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
    @ModuleInfo(key: "conv2") var conv2: Conv2d
    @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm

    public init(config: DeepSeekOCRVisionConfig) {
        self._conv1.wrappedValue = Conv2d(
            inputChannels: config.hiddenSize,
            outputChannels: config.outputChannels,
            kernelSize: IntOrPair(1),
            bias: false
        )
        self._layerNorm1.wrappedValue = LayerNorm(dimensions: config.outputChannels, eps: config.layerNormEps)
        self._conv2.wrappedValue = Conv2d(
            inputChannels: config.outputChannels,
            outputChannels: config.outputChannels,
            kernelSize: IntOrPair(3),
            padding: IntOrPair(1),
            bias: false
        )
        self._layerNorm2.wrappedValue = LayerNorm(dimensions: config.outputChannels, eps: config.layerNormEps)
    }

    public func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        var h = hiddenStates
        h = conv1(h)
        h = layerNorm1(h)
        h = conv2(h)
        h = layerNorm2(h)
        return h
    }
}

public class VisionEncoder: Module {
    @ModuleInfo(key: "patch_embed") public var patchEmbed: PatchEmbeddings
    var posEmbed: MLXArray?
    @ModuleInfo(key: "layers") var layers: [VisionLayer]
    @ModuleInfo(key: "neck") var neck: VisionNeck

    @ModuleInfo(key: "net_2") var net2: Conv2d
    @ModuleInfo(key: "net_3") var net3: Conv2d

    let config: DeepSeekOCRVisionConfig
    let originalNumPatches: Int

    public init(config: DeepSeekOCRVisionConfig) {
        self.config = config
        self.originalNumPatches = config.imageSize / config.patchSize

        self._patchEmbed.wrappedValue = PatchEmbeddings(config: config)

        if config.useAbsPos {
            self.posEmbed = MLXArray.zeros([1, originalNumPatches, originalNumPatches, config.hiddenSize])
        }

        var visionLayers: [VisionLayer] = []
        for i in 0..<config.numHiddenLayers {
            let windowSize = config.globalAttnIndexes.contains(i) ? 0 : config.windowSize
            visionLayers.append(VisionLayer(config: config, windowSize: windowSize))
        }
        self._layers.wrappedValue = visionLayers

        self._neck.wrappedValue = VisionNeck(config: config)

        self._net2.wrappedValue = Conv2d(
            inputChannels: config.outputChannels,
            outputChannels: 512,
            kernelSize: IntOrPair(3),
            stride: IntOrPair(2),
            padding: IntOrPair(1),
            bias: false
        )

        self._net3.wrappedValue = Conv2d(
            inputChannels: 512,
            outputChannels: 1024,
            kernelSize: IntOrPair(3),
            stride: IntOrPair(2),
            padding: IntOrPair(1),
            bias: false
        )

        super.init()
    }

    private func interpolatePositionalEmbedding(_ posEmbed: MLXArray, targetHeight: Int, targetWidth: Int) -> MLXArray {
        let origH = posEmbed.dim(1)
        let origW = posEmbed.dim(2)

        if origH == targetHeight && origW == targetWidth {
            return posEmbed
        }

        let scaleH = Float(targetHeight) / Float(origH)
        let scaleW = Float(targetWidth) / Float(origW)
        let upsampleLayer = Upsample(scaleFactor: [scaleH, scaleW], mode: .cubic(alignCorners: false))
        return upsampleLayer(posEmbed)
    }

    public func callAsFunction(_ pixelValues: MLXArray) -> MLXArray {
        var hiddenStates = patchEmbed(pixelValues)

        let currentNumPatchesH = hiddenStates.dim(1)
        let currentNumPatchesW = hiddenStates.dim(2)

        if var posEmbed = posEmbed {
            if currentNumPatchesH != originalNumPatches || currentNumPatchesW != originalNumPatches {
                posEmbed = interpolatePositionalEmbedding(posEmbed, targetHeight: currentNumPatchesH, targetWidth: currentNumPatchesW)
            }
            hiddenStates = hiddenStates + posEmbed
        }

        for layer in layers {
            hiddenStates = layer(hiddenStates)
        }

        hiddenStates = neck(hiddenStates)

        hiddenStates = net2(hiddenStates)

        hiddenStates = net3(hiddenStates)

        return hiddenStates
    }
}
