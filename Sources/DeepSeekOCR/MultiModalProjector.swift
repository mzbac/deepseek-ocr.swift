import Foundation
import MLX
import MLXNN

public class MultiModalProjector: Module {
    @ModuleInfo(key: "layers") var linearProjector: Linear

    let inputDim: Int
    let outputDim: Int

    public init(config: DeepSeekOCRConfig) {
        self.inputDim = 2048
        self.outputDim = config.textConfig.hiddenSize

        self._linearProjector.wrappedValue = Linear(inputDim, outputDim)

        super.init()
    }

    public func callAsFunction(_ features: MLXArray) -> MLXArray {
        linearProjector(features)
    }
}
