import Foundation

public struct DeepSeekOCRVisionConfig: Codable, Sendable {
    public var hiddenSize: Int
    public var outputChannels: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numChannels: Int
    public var imageSize: Int
    public var patchSize: Int
    public var hiddenAct: String
    public var layerNormEps: Float
    public var attentionDropout: Float
    public var qkvBias: Bool
    public var useAbsPos: Bool
    public var useRelPos: Bool
    public var windowSize: Int
    public var globalAttnIndexes: [Int]
    public var mlpDim: Int

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case outputChannels = "output_channels"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numChannels = "num_channels"
        case imageSize = "image_size"
        case patchSize = "patch_size"
        case hiddenAct = "hidden_act"
        case layerNormEps = "layer_norm_eps"
        case attentionDropout = "attention_dropout"
        case qkvBias = "qkv_bias"
        case useAbsPos = "use_abs_pos"
        case useRelPos = "use_rel_pos"
        case windowSize = "window_size"
        case globalAttnIndexes = "global_attn_indexes"
        case mlpDim = "mlp_dim"
    }

    public init(
        hiddenSize: Int = 768,
        outputChannels: Int = 256,
        numHiddenLayers: Int = 12,
        numAttentionHeads: Int = 12,
        numChannels: Int = 3,
        imageSize: Int = 1024,
        patchSize: Int = 16,
        hiddenAct: String = "gelu",
        layerNormEps: Float = 1e-6,
        attentionDropout: Float = 0.0,
        qkvBias: Bool = true,
        useAbsPos: Bool = true,
        useRelPos: Bool = true,
        windowSize: Int = 14,
        globalAttnIndexes: [Int] = [2, 5, 8, 11],
        mlpDim: Int = 3072
    ) {
        self.hiddenSize = hiddenSize
        self.outputChannels = outputChannels
        self.numHiddenLayers = numHiddenLayers
        self.numAttentionHeads = numAttentionHeads
        self.numChannels = numChannels
        self.imageSize = imageSize
        self.patchSize = patchSize
        self.hiddenAct = hiddenAct
        self.layerNormEps = layerNormEps
        self.attentionDropout = attentionDropout
        self.qkvBias = qkvBias
        self.useAbsPos = useAbsPos
        self.useRelPos = useRelPos
        self.windowSize = windowSize
        self.globalAttnIndexes = globalAttnIndexes
        self.mlpDim = mlpDim
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.hiddenSize = try container.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 768
        self.outputChannels = try container.decodeIfPresent(Int.self, forKey: .outputChannels) ?? 256
        self.numHiddenLayers = try container.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 12
        self.numAttentionHeads = try container.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 12
        self.numChannels = try container.decodeIfPresent(Int.self, forKey: .numChannels) ?? 3
        self.imageSize = try container.decodeIfPresent(Int.self, forKey: .imageSize) ?? 1024
        self.patchSize = try container.decodeIfPresent(Int.self, forKey: .patchSize) ?? 16
        self.hiddenAct = try container.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "gelu"
        self.layerNormEps = try container.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-6
        self.attentionDropout = try container.decodeIfPresent(Float.self, forKey: .attentionDropout) ?? 0.0
        self.qkvBias = try container.decodeIfPresent(Bool.self, forKey: .qkvBias) ?? true
        self.useAbsPos = try container.decodeIfPresent(Bool.self, forKey: .useAbsPos) ?? true
        self.useRelPos = try container.decodeIfPresent(Bool.self, forKey: .useRelPos) ?? true
        self.windowSize = try container.decodeIfPresent(Int.self, forKey: .windowSize) ?? 14
        self.globalAttnIndexes = try container.decodeIfPresent([Int].self, forKey: .globalAttnIndexes) ?? [2, 5, 8, 11]
        self.mlpDim = try container.decodeIfPresent(Int.self, forKey: .mlpDim) ?? 3072
    }
}

public struct DeepSeekOCRTextConfig: Codable, Sendable {
    public var vocabSize: Int
    public var hiddenSize: Int
    public var intermediateSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var hiddenAct: String
    public var maxPositionEmbeddings: Int
    public var rmsNormEps: Float
    public var ropeTheta: Float
    public var tieWordEmbeddings: Bool

    public var moeIntermediateSize: Int?
    public var nRoutedExperts: Int?
    public var nSharedExperts: Int?
    public var numExpertsPerTok: Int?
    public var moeLayerFreq: Int?
    public var firstKDenseReplace: Int?
    public var normTopkProb: Bool?
    public var nGroup: Int?
    public var topkGroup: Int?
    public var routedScalingFactor: Float?

    enum CodingKeys: String, CodingKey {
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case hiddenAct = "hidden_act"
        case maxPositionEmbeddings = "max_position_embeddings"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case tieWordEmbeddings = "tie_word_embeddings"
        case moeIntermediateSize = "moe_intermediate_size"
        case nRoutedExperts = "n_routed_experts"
        case nSharedExperts = "n_shared_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case moeLayerFreq = "moe_layer_freq"
        case firstKDenseReplace = "first_k_dense_replace"
        case normTopkProb = "norm_topk_prob"
        case nGroup = "n_group"
        case topkGroup = "topk_group"
        case routedScalingFactor = "routed_scaling_factor"
    }

    public init(
        vocabSize: Int = 129280,
        hiddenSize: Int = 1280,
        intermediateSize: Int = 6848,
        numHiddenLayers: Int = 12,
        numAttentionHeads: Int = 10,
        numKeyValueHeads: Int = 10,
        hiddenAct: String = "silu",
        maxPositionEmbeddings: Int = 32768,
        rmsNormEps: Float = 1e-6,
        ropeTheta: Float = 10_000,
        tieWordEmbeddings: Bool = true,
        moeIntermediateSize: Int? = nil,
        nRoutedExperts: Int? = nil,
        nSharedExperts: Int? = nil,
        numExpertsPerTok: Int? = nil,
        moeLayerFreq: Int? = nil,
        firstKDenseReplace: Int? = nil,
        normTopkProb: Bool? = nil,
        nGroup: Int? = nil,
        topkGroup: Int? = nil,
        routedScalingFactor: Float? = nil
    ) {
        self.vocabSize = vocabSize
        self.hiddenSize = hiddenSize
        self.intermediateSize = intermediateSize
        self.numHiddenLayers = numHiddenLayers
        self.numAttentionHeads = numAttentionHeads
        self.numKeyValueHeads = numKeyValueHeads
        self.hiddenAct = hiddenAct
        self.maxPositionEmbeddings = maxPositionEmbeddings
        self.rmsNormEps = rmsNormEps
        self.ropeTheta = ropeTheta
        self.tieWordEmbeddings = tieWordEmbeddings
        self.moeIntermediateSize = moeIntermediateSize
        self.nRoutedExperts = nRoutedExperts
        self.nSharedExperts = nSharedExperts
        self.numExpertsPerTok = numExpertsPerTok
        self.moeLayerFreq = moeLayerFreq
        self.firstKDenseReplace = firstKDenseReplace
        self.normTopkProb = normTopkProb
        self.nGroup = nGroup
        self.topkGroup = topkGroup
        self.routedScalingFactor = routedScalingFactor
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.vocabSize = try container.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 129280
        self.hiddenSize = try container.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 1280
        self.intermediateSize = try container.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 6848
        self.numHiddenLayers = try container.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 12
        self.numAttentionHeads = try container.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 10
        self.numKeyValueHeads = try container.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? 10
        self.hiddenAct = try container.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "silu"
        self.maxPositionEmbeddings = try container.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 32768
        self.rmsNormEps = try container.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        self.ropeTheta = try container.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000
        self.tieWordEmbeddings = try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true
        self.moeIntermediateSize = try container.decodeIfPresent(Int.self, forKey: .moeIntermediateSize)
        self.nRoutedExperts = try container.decodeIfPresent(Int.self, forKey: .nRoutedExperts)
        self.nSharedExperts = try container.decodeIfPresent(Int.self, forKey: .nSharedExperts)
        self.numExpertsPerTok = try container.decodeIfPresent(Int.self, forKey: .numExpertsPerTok)
        self.moeLayerFreq = try container.decodeIfPresent(Int.self, forKey: .moeLayerFreq)
        self.firstKDenseReplace = try container.decodeIfPresent(Int.self, forKey: .firstKDenseReplace)
        self.normTopkProb = try container.decodeIfPresent(Bool.self, forKey: .normTopkProb)
        self.nGroup = try container.decodeIfPresent(Int.self, forKey: .nGroup)
        self.topkGroup = try container.decodeIfPresent(Int.self, forKey: .topkGroup)
        self.routedScalingFactor = try container.decodeIfPresent(Float.self, forKey: .routedScalingFactor)

        if self.nRoutedExperts != nil && self.moeLayerFreq == nil {
            self.moeLayerFreq = 1
        }
    }
}

public struct DeepSeekOCRConfig: Codable, Sendable {
    public var visionConfig: DeepSeekOCRVisionConfig
    public var textConfig: DeepSeekOCRTextConfig
    public var imageTokenIndex: Int
    public var imageSeqLength: Int

    enum CodingKeys: String, CodingKey {
        case visionConfig = "vision_config"
        case textConfig = "text_config"
        case imageTokenIndex = "image_token_index"
        case imageSeqLength = "image_seq_length"
    }

    public init(
        visionConfig: DeepSeekOCRVisionConfig = DeepSeekOCRVisionConfig(),
        textConfig: DeepSeekOCRTextConfig = DeepSeekOCRTextConfig(),
        imageTokenIndex: Int = 128815,
        imageSeqLength: Int = 576
    ) {
        self.visionConfig = visionConfig
        self.textConfig = textConfig
        self.imageTokenIndex = imageTokenIndex
        self.imageSeqLength = imageSeqLength
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.visionConfig = try container.decodeIfPresent(DeepSeekOCRVisionConfig.self, forKey: .visionConfig) ?? DeepSeekOCRVisionConfig()
        self.textConfig = try container.decodeIfPresent(DeepSeekOCRTextConfig.self, forKey: .textConfig) ?? DeepSeekOCRTextConfig()
        self.imageTokenIndex = try container.decodeIfPresent(Int.self, forKey: .imageTokenIndex) ?? 128815
        self.imageSeqLength = try container.decodeIfPresent(Int.self, forKey: .imageSeqLength) ?? 576
    }

    public static func load(from directory: URL) throws -> DeepSeekOCRConfig {
        let configURL = directory.appendingPathComponent("config.json")
        let data = try Data(contentsOf: configURL)

        let raw = try JSONSerialization.jsonObject(with: data, options: []) as? [String: Any] ?? [:]
        let decoder = JSONDecoder()

        let visionConfig: DeepSeekOCRVisionConfig
        if let visionDict = raw["vision_config"] as? [String: Any] {
            let visionData = try JSONSerialization.data(withJSONObject: visionDict, options: [])
            visionConfig = try decoder.decode(DeepSeekOCRVisionConfig.self, from: visionData)
        } else {
            visionConfig = DeepSeekOCRVisionConfig()
        }

        let textConfig: DeepSeekOCRTextConfig
        if let langDict = raw["language_config"] as? [String: Any] {
            let langData = try JSONSerialization.data(withJSONObject: langDict, options: [])
            textConfig = try decoder.decode(DeepSeekOCRTextConfig.self, from: langData)
        } else if let textDict = raw["text_config"] as? [String: Any] {
            let textData = try JSONSerialization.data(withJSONObject: textDict, options: [])
            textConfig = try decoder.decode(DeepSeekOCRTextConfig.self, from: textData)
        } else {
            textConfig = DeepSeekOCRTextConfig()
        }

        let imageTokenIndex =
            (raw["image_token_id"] as? Int) ??
            (raw["image_token_index"] as? Int) ??
            128815
        let imageSeqLength = raw["image_seq_length"] as? Int ?? 576

        return DeepSeekOCRConfig(
            visionConfig: visionConfig,
            textConfig: textConfig,
            imageTokenIndex: imageTokenIndex,
            imageSeqLength: imageSeqLength
        )
    }
}

public struct DeepSeekOCRTokens {
    public static let imageToken = "<image>"
    public static let imageTokenId = 128815
    public static let numImageTokensPerPatch = 256
}
