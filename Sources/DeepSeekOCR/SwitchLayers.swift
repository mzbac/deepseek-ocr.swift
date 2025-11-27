import Foundation
import MLX
import MLXNN

func gatherSort(x: MLXArray, indices: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
    let m = indices.dim(-1)
    let flatIndices = indices.flattened()
    let order = argSort(flatIndices)
    let inverseOrder = argSort(order)

    let gatheredX = x.flattened(start: 0, end: -3)[order.floorDivide(m)]
    let sortedIndices = flatIndices[order]
    return (gatheredX, sortedIndices, inverseOrder)
}

func scatterUnsort(x: MLXArray, invOrder: MLXArray, shape: [Int]? = nil) -> MLXArray {
    var y = x[invOrder]
    if let shape {
        y = unflatten(y, axis: 0, shape: shape)
    }
    return y
}

protocol SwitchLinearProtocol {
    func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool) -> MLXArray
}

extension SwitchLinear: SwitchLinearProtocol {}
extension QuantizedSwitchLinear: SwitchLinearProtocol {}

class SwitchGLU: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Module
    @ModuleInfo(key: "up_proj") var upProj: Module
    @ModuleInfo(key: "down_proj") var downProj: Module

    let inputDims: Int
    let hiddenDims: Int
    let numExperts: Int
    let activation: (MLXArray) -> MLXArray

    init(
        inputDims: Int,
        hiddenDims: Int,
        numExperts: Int,
        activation: @escaping (MLXArray) -> MLXArray = MLXNN.silu,
        bias: Bool = false
    ) {
        self.inputDims = inputDims
        self.hiddenDims = hiddenDims
        self.numExperts = numExperts
        self.activation = activation

        self._gateProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: bias)
        self._upProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: bias)
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: bias)

        super.init()
    }

    func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        var x = MLX.expandedDimensions(x, axes: [-2, -3])

        let doSort = true

        var idx = indices
        var inverseOrder = MLXArray()

        if doSort {
            (x, idx, inverseOrder) = gatherSort(x: x, indices: indices)
        }

        let xUp = callSwitchLinear(upProj, x, idx, sortedIndices: doSort)
        let xGate = callSwitchLinear(gateProj, x, idx, sortedIndices: doSort)
        x = callSwitchLinear(downProj, activation(xGate) * xUp, idx, sortedIndices: doSort)

        if doSort {
            x = scatterUnsort(x: x, invOrder: inverseOrder, shape: indices.shape)
        }

        return MLX.squeezed(x, axis: -2)
    }

    private func callSwitchLinear(_ module: Module, _ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool) -> MLXArray {
        if let switchLinear = module as? SwitchLinear {
            return switchLinear(x, indices, sortedIndices: sortedIndices)
        } else if let quantizedSwitchLinear = module as? QuantizedSwitchLinear {
            return quantizedSwitchLinear(x, indices, sortedIndices: sortedIndices)
        } else {
            fatalError("Unknown SwitchLinear type: \(type(of: module))")
        }
    }
}

class SwitchLinear: Module, Quantizable {
    @ModuleInfo(key: "weight") var weight: MLXArray
    @ModuleInfo(key: "bias") var bias: MLXArray?

    let inputDims: Int
    let outputDims: Int
    let numExperts: Int

    init(inputDims: Int, outputDims: Int, numExperts: Int, bias: Bool = true) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numExperts = numExperts

        let scale = sqrt(1.0 / Float(inputDims))
        self._weight.wrappedValue = MLXRandom.uniform(
            low: -scale,
            high: scale,
            [numExperts, outputDims, inputDims]
        )

        if bias {
            self._bias.wrappedValue = MLXArray.zeros([numExperts, outputDims])
        }

        super.init()
    }

    init(
        inputDims: Int,
        outputDims: Int,
        numExperts: Int,
        weight: MLXArray,
        bias: MLXArray? = nil
    ) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numExperts = numExperts

        self._weight.wrappedValue = weight
        self._bias.wrappedValue = bias
    }

    func callAsFunction(
        _ x: MLXArray,
        _ indices: MLXArray,
        sortedIndices: Bool = false
    ) -> MLXArray {
        let weightT = weight.swappedAxes(-1, -2)
        var result = MLX.gatherMatmul(x, weightT, rhsIndices: indices, sortedIndices: sortedIndices)

        if let bias {
            result = result + MLX.expandedDimensions(bias[indices], axis: -2)
        }

        return result
    }

    public func toQuantized(groupSize: Int, bits: Int, mode: QuantizationMode) -> Module {
        QuantizedSwitchLinear(self, groupSize: groupSize, bits: bits, mode: mode)
    }
}

class QuantizedSwitchLinear: Module, Quantized {
    @ModuleInfo(key: "weight") var weight: MLXArray
    @ModuleInfo(key: "scales") var scales: MLXArray
    @ModuleInfo(key: "biases") var biases: MLXArray?
    @ModuleInfo(key: "bias") var bias: MLXArray?

    let inputDims: Int
    let outputDims: Int
    let numExperts: Int

    public let groupSize: Int
    public let bits: Int
    public let mode: QuantizationMode

    init(_ other: SwitchLinear, groupSize: Int = 64, bits: Int = 8, mode: QuantizationMode = .affine) {
        self.inputDims = other.inputDims
        self.outputDims = other.outputDims
        self.numExperts = other.numExperts
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode

        let (quantizedWeight, scales, biases) = MLX.quantized(
            other.weight, groupSize: groupSize, bits: bits, mode: mode
        )

        self._weight.wrappedValue = quantizedWeight
        self._scales.wrappedValue = scales
        self._biases.wrappedValue = biases
        self._bias.wrappedValue = other.bias

        super.init()
        self.freeze()
    }

    init(
        inputDims: Int,
        outputDims: Int,
        numExperts: Int,
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray?,
        bias: MLXArray?,
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode
    ) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numExperts = numExperts
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode

        self._weight.wrappedValue = weight
        self._scales.wrappedValue = scales
        self._biases.wrappedValue = biases
        self._bias.wrappedValue = bias

        super.init()
        self.freeze()
    }

    func callAsFunction(
        _ x: MLXArray,
        _ indices: MLXArray,
        sortedIndices: Bool = false
    ) -> MLXArray {
        var result = MLX.gatherQuantizedMatmul(
            x, weight,
            scales: scales,
            biases: biases,
            rhsIndices: indices,
            transpose: true,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            sortedIndices: sortedIndices
        )

        if let bias {
            result = result + MLX.expandedDimensions(bias[indices], axis: -2)
        }

        return result
    }
}
