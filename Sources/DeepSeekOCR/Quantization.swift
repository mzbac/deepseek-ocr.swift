import Foundation
import MLX
import MLXNN

public enum DeepSeekQuantizationMode: String, Codable, Sendable {
    case affine
    case mxfp4

    public var mlxMode: QuantizationMode {
        switch self {
        case .affine: return .affine
        case .mxfp4: return .mxfp4
        }
    }
}

public struct DeepSeekQuantizationSpec: Codable, Sendable {
    public var groupSize: Int
    public var bits: Int
    public var mode: DeepSeekQuantizationMode

    public init(groupSize: Int = 64, bits: Int = 8, mode: DeepSeekQuantizationMode = .affine) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode
    }

    enum CodingKeys: String, CodingKey {
        case groupSize = "group_size"
        case bits
        case mode
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.groupSize = try container.decodeIfPresent(Int.self, forKey: .groupSize) ?? 64
        self.bits = try container.decodeIfPresent(Int.self, forKey: .bits) ?? 8
        let modeStr = try container.decodeIfPresent(String.self, forKey: .mode) ?? "affine"
        self.mode = DeepSeekQuantizationMode(rawValue: modeStr) ?? .affine
    }
}

public struct DeepSeekQuantizationManifest: Codable {
    public var modelId: String?
    public var revision: String?
    public var groupSize: Int
    public var bits: Int
    public var mode: String
    public var layers: [QuantizedLayerInfo]

    public struct QuantizedLayerInfo: Codable {
        public var name: String
        public var shape: [Int]
        public var inDim: Int
        public var outDim: Int
        public var file: String
        public var quantFile: String?
        public var groupSize: Int?
        public var bits: Int?
        public var mode: String?

        enum CodingKeys: String, CodingKey {
            case name
            case shape
            case inDim = "in_dim"
            case outDim = "out_dim"
            case file
            case quantFile = "quant_file"
            case groupSize = "group_size"
            case bits
            case mode
        }
    }

    enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
        case revision
        case groupSize = "group_size"
        case bits
        case mode
        case layers
    }

    public static func load(from url: URL) throws -> DeepSeekQuantizationManifest {
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(DeepSeekQuantizationManifest.self, from: data)
    }
}

public enum DeepSeekQuantizationError: Error, LocalizedError {
    case noSafetensorsFound(URL)
    case invalidGroupSize(Int)
    case invalidBits(Int)
    case quantizationFailed(String)
    case outputDirectoryCreationFailed(URL)

    public var errorDescription: String? {
        switch self {
        case .noSafetensorsFound(let url):
            return "No safetensors files found in \(url.path)"
        case .invalidGroupSize(let size):
            return "Invalid group size: \(size). Supported sizes: 32, 64, 128"
        case .invalidBits(let bits):
            return "Invalid bits: \(bits). Supported values: 4, 8"
        case .quantizationFailed(let reason):
            return "Quantization failed: \(reason)"
        case .outputDirectoryCreationFailed(let url):
            return "Failed to create output directory: \(url.path)"
        }
    }
}

public struct DeepSeekQuantizer {
    public static let supportedGroupSizes: Set<Int> = [32, 64, 128]
    public static let supportedBits: Set<Int> = [4, 8]

    public static func quantizeAndSave(
        from sourceURL: URL,
        to outputURL: URL,
        spec: DeepSeekQuantizationSpec,
        modelId: String? = nil,
        revision: String? = nil,
        verbose: Bool = false
    ) throws {
        guard supportedGroupSizes.contains(spec.groupSize) else {
            throw DeepSeekQuantizationError.invalidGroupSize(spec.groupSize)
        }
        guard supportedBits.contains(spec.bits) else {
            throw DeepSeekQuantizationError.invalidBits(spec.bits)
        }

        let resolvedRevision: String?
        if let revision = revision {
            resolvedRevision = revision
        } else {
            resolvedRevision = resolveGitRevision(at: sourceURL)
        }

        let fm = FileManager.default

        do {
            try fm.createDirectory(at: outputURL, withIntermediateDirectories: true)
        } catch {
            throw DeepSeekQuantizationError.outputDirectoryCreationFailed(outputURL)
        }

        let contents = try fm.contentsOfDirectory(at: sourceURL, includingPropertiesForKeys: nil)
        let safetensorFiles = contents.filter { $0.pathExtension == "safetensors" }

        guard !safetensorFiles.isEmpty else {
            throw DeepSeekQuantizationError.noSafetensorsFound(sourceURL)
        }

        if verbose {
            print("Found \(safetensorFiles.count) safetensors file(s)")
            print("Quantization spec: bits=\(spec.bits), group_size=\(spec.groupSize), mode=\(spec.mode.rawValue)")
        }

        var allWeights: [String: MLXArray] = [:]
        for file in safetensorFiles {
            if verbose {
                print("Loading: \(file.lastPathComponent)")
            }
            let weights = try MLX.loadArrays(url: file)
            for (key, value) in weights {
                allWeights[key] = value
            }
        }

        if verbose {
            print("Total tensors loaded: \(allWeights.count)")
        }

        var quantizedWeights: [String: MLXArray] = [:]
        var quantizedLayers: [DeepSeekQuantizationManifest.QuantizedLayerInfo] = []
        var quantizedCount = 0
        var skippedCount = 0

        for (key, tensor) in allWeights {
            let isMoEGate = key.contains(".mlp.gate.")
            let isEmbedding = key.contains("embed") || key.contains("embedding")

            if key.hasSuffix(".weight") && tensor.ndim == 2 && !isMoEGate && !isEmbedding {
                let outDim = tensor.dim(0)
                let inDim = tensor.dim(1)

                if inDim % spec.groupSize == 0 {
                    let base = String(key.dropLast(".weight".count))

                    var f = tensor
                    if f.dtype != .float32 {
                        f = f.asType(.float32)
                    }

                    let (wq, scales, biases) = MLX.quantized(
                        f,
                        groupSize: spec.groupSize,
                        bits: spec.bits,
                        mode: spec.mode.mlxMode
                    )

                    quantizedWeights[key] = wq
                    quantizedWeights["\(base).scales"] = scales
                    if let b = biases {
                        quantizedWeights["\(base).biases"] = b
                    }

                    quantizedLayers.append(.init(
                        name: base,
                        shape: [outDim, inDim],
                        inDim: inDim,
                        outDim: outDim,
                        file: "",
                        quantFile: nil,
                        groupSize: spec.groupSize,
                        bits: spec.bits,
                        mode: spec.mode.rawValue
                    ))

                    quantizedCount += 1

                    if verbose && quantizedCount % 50 == 0 {
                        print("Quantized \(quantizedCount) layers...")
                    }
                } else {
                    quantizedWeights[key] = tensor
                    skippedCount += 1
                }
            } else {
                quantizedWeights[key] = tensor
            }
        }

        if verbose {
            print("Quantized \(quantizedCount) linear layers")
            print("Skipped \(skippedCount) incompatible layers")
            print("Total output tensors: \(quantizedWeights.count)")
        }

        let maxShardBytes = 4_500_000_000

        func bytes(of array: MLXArray) -> Int {
            array.shape.reduce(1, *) * array.dtype.size
        }

        let ordered = quantizedWeights.keys.sorted().map { ($0, quantizedWeights[$0]!) }
        var chunks: [[(String, MLXArray)]] = []
        var current: [(String, MLXArray)] = []
        var currentBytes = 0

        for (k, v) in ordered {
            let sz = bytes(of: v)
            if currentBytes > 0 && currentBytes + sz > maxShardBytes {
                chunks.append(current)
                current = []
                currentBytes = 0
            }
            current.append((k, v))
            currentBytes += sz
        }
        if !current.isEmpty {
            chunks.append(current)
        }

        if verbose {
            print("Saving to \(chunks.count) shard(s)...")
        }

        let total = max(1, chunks.count)
        var fileMap: [String: String] = [:]

        for (i, chunk) in chunks.enumerated() {
            let shardName = String(format: "model-%05d-of-%05d.safetensors", i + 1, total)
            let dstURL = outputURL.appendingPathComponent(shardName)

            var dict: [String: MLXArray] = [:]
            for (k, v) in chunk {
                dict[k] = v
            }

            try MLX.save(arrays: dict, metadata: [:], url: dstURL)

            if verbose {
                print("Saved: \(shardName)")
            }

            let keys = Set(chunk.map { $0.0 })
            for layer in quantizedLayers {
                if keys.contains("\(layer.name).weight") {
                    fileMap[layer.name] = shardName
                }
            }
        }

        var updatedLayers = quantizedLayers
        for i in 0..<updatedLayers.count {
            if let fname = fileMap[updatedLayers[i].name] {
                updatedLayers[i].file = fname
                updatedLayers[i].quantFile = fname
            }
        }

        let manifest = DeepSeekQuantizationManifest(
            modelId: modelId,
            revision: resolvedRevision,
            groupSize: spec.groupSize,
            bits: spec.bits,
            mode: spec.mode.rawValue,
            layers: updatedLayers
        )

        let manifestURL = outputURL.appendingPathComponent("quantization.json")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let manifestData = try encoder.encode(manifest)
        try manifestData.write(to: manifestURL)

        if verbose {
            print("Saved quantization manifest: quantization.json")
        }

        try copyAncillaryFiles(from: sourceURL, to: outputURL, verbose: verbose)

        if verbose {
            print("Quantization complete!")
            print("Output directory: \(outputURL.path)")
        }
    }

    private static func copyAncillaryFiles(
        from sourceURL: URL,
        to outputURL: URL,
        verbose: Bool
    ) throws {
        let fm = FileManager.default
        let contents = try fm.contentsOfDirectory(at: sourceURL, includingPropertiesForKeys: nil)

        let copyExtensions: Set<String> = ["json", "txt", "md"]
        let skipFiles: Set<String> = ["quantization.json"]

        for file in contents {
            let name = file.lastPathComponent
            let ext = file.pathExtension.lowercased()

            if ext == "safetensors" {
                continue
            }

            if skipFiles.contains(name) {
                continue
            }

            if copyExtensions.contains(ext) {
                let destURL = outputURL.appendingPathComponent(name)
                try? fm.removeItem(at: destURL)
                try fm.copyItem(at: file, to: destURL)

                if verbose {
                    print("Copied: \(name)")
                }
            }
        }
    }

    private static func resolveGitRevision(at url: URL) -> String? {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/git")
        process.arguments = ["rev-parse", "HEAD"]
        process.currentDirectoryURL = url

        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice

        do {
            try process.run()
            process.waitUntilExit()

            if process.terminationStatus == 0 {
                let data = pipe.fileHandleForReading.readDataToEndOfFile()
                if let output = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines),
                   !output.isEmpty {
                    return output
                }
            }
        } catch {
        }

        let gitHead = url.appendingPathComponent(".git/HEAD")
        if let headContent = try? String(contentsOf: gitHead, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines) {
            if headContent.count == 40, headContent.allSatisfy({ $0.isHexDigit }) {
                return headContent
            }
            if headContent.hasPrefix("ref: ") {
                let refPath = String(headContent.dropFirst(5))
                let refFile = url.appendingPathComponent(".git/\(refPath)")
                if let refContent = try? String(contentsOf: refFile, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines),
                   refContent.count == 40, refContent.allSatisfy({ $0.isHexDigit }) {
                    return refContent
                }
            }
        }

        for branch in ["main", "master"] {
            let refFile = url.appendingPathComponent("refs/\(branch)")
            if let refContent = try? String(contentsOf: refFile, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines),
               refContent.count == 40, refContent.allSatisfy({ $0.isHexDigit }) {
                return refContent
            }
        }

        return nil
    }
}
