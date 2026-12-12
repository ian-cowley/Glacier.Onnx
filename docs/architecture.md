# Architecture Specification: Glacier.Onnx

**DMC:** DMC-GLACIER-ONNX-040-001  
**Standard:** Arc42 Version 8.2

## 1. Introduction and Goals

`Glacier.Onnx` parses, converts, and executes neural network models in pure C# on .NET 10 without native C++ runtimes. It targets zero third-party dependencies, full Native AOT compatibility, and deterministic CPU SIMD or quantized INT8/UINT8 execution.

| Priority | Quality Goal | Architectural Mechanism |
| :--- | :--- | :--- |
| 1 | **Zero External Dependencies** | `src/Glacier.Onnx` uses only .NET 10 BCL types (`Vector<T>`, `Utf8JsonWriter`, `JsonDocument`, `ZipArchive`). |
| 2 | **Native AOT & Trim Safety** | `IsAotCompatible` and `EnableTrimAnalyzer` compile with zero warnings and zero unannotated reflection. |
| 3 | **Unified Graph Semantics** | `ModelConverter` normalizes ONNX, TFLite, TensorFlow, and Keras models into canonical NCHW `GlacierGraph` IR. |
| 4 | **Predictable Memory Reuse** | `BufferPlanner` computes liveness intervals and maps intermediate tensors into reusable `BufferPool` slots. |

## 2. Architecture Constraints

- **Runtime & Language:** Target `net10.0` with `Nullable=enable`, `AllowUnsafeBlocks=true`, and `TreatWarningsAsErrors=true`.
- **No Reflection Serialization:** Parse JSON headers and manifests exclusively with `Utf8JsonReader`, `Utf8JsonWriter`, and `JsonDocument`.
- **Conformance-Tested Input Formats:** `.onnx` (`ModelProto`: MNIST FP32/INT8, SqueezeNet INT8) and `.tflite` (`"TFL3"` FlatBuffers: MobileNet v1 FP32/UINT8).
- **Experimental Input Formats (`not yet validated against real exports`):** TensorFlow `.pb` (`GraphDef` and `SavedModel`) and `.keras` ZIP archives / HDF5.

## 3. Context and Scope

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'darkMode': true }}}%%
flowchart LR
    Inputs["ONNX / TFLite / TF .pb / Keras .keras"] -->|Parse| Converter["ModelConverter\n(Canonical IR Builder)"]
    Converter -->|Normalize| Graph["GlacierGraph\n(Canonical NCHW IR)"]
    Graph -->|Export| Safetensors[".safetensors + .glacier.json"]
    Graph -->|Compile| Session["GraphSession\n(Fold + Plan + Infer Shapes)"]
    Session -->|Dispatch| Backend["IGraphBackend / SIMD CPU"]

    style Inputs fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Converter fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Graph fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Safetensors fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Session fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Backend fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
```

## 4. Solution Strategy

- **Hand-Rolled Wire Codecs:** `ProtobufReader`/`ProtobufWriter` and `FlatBuffersReader`/`FlatBuffersWriter` parse binary model graphs directly from `ReadOnlySpan<byte>` without generated code bloat.
- **Canonical NCHW Normalization:** `ModelConverter` transposes NHWC TFLite, TensorFlow, and Keras convolution layouts into NCHW at load time so one kernel suite handles all formats.
- **Per-Tensor & Per-Channel Affine Quantization:** `QuantizedKernels` packs B K-contiguous, applies zero-point algebraic decomposition, dispatches `AvxVnni`, `Avx2.MultiplyAddAdjacent`, or ARM64 `Dp.DotProduct` (`int32` accumulators), and vectorizes requantization.

## 5. Building Block View

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'darkMode': true }}}%%
flowchart TD
    subgraph Codecs["Binary Format Codecs"]
        PB["Protobuf + OnnxParser / TfGraphDefParser"]
        FB["FlatBuffers + TfLiteParser"]
        ST["SafetensorsFile + Hdf5Reader + KerasModelLoader"]
    end

    subgraph IR["Unified IR & Compilation"]
        GG["GlacierGraph + ModelConverter"]
        CF["ConstantFoldingPass"]
        SI["ShapeInferenceEngine"]
        BP["BufferPlanner + BufferPool"]
    end

    subgraph Exec["Execution Engine"]
        GS["GraphSession"]
        SIMD["SimdKernels (Vector of float)"]
        QK["QuantizedKernels (INT8 / UINT8)"]
        DEL["IGraphBackend Delegate"]
    end

    PB --> GG
    FB --> GG
    ST --> GG
    GG --> CF --> BP --> SI --> GS
    GS --> DEL
    GS --> SIMD
    GS --> QK

    style PB fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style FB fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style ST fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style GG fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style CF fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style SI fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style BP fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style GS fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style SIMD fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
    style QK fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
    style DEL fill:#da3633,stroke:#f85149,stroke-width:2px,color:#ffffff
```

## 6. Runtime View

1. `GraphSession.Compile` invokes `ConstantFoldingPass.Run` to evaluate pure-constant subgraphs in topological order.
2. `BufferPlanner.Plan` runs Kahn topological sorting, detects cycles, and assigns non-overlapping intermediate activations to reusable `BufferSlot` indices.
3. `ShapeInferenceEngine.InferShapes` propagates tensor dimensions across every node in execution order.
4. During `GraphSession.Run`, each node checks `IGraphBackend.CanExecute`; if `TryExecute` returns false or no backend attaches, `GraphSession` runs the built-in SIMD or quantized kernel.
5. `BindOutputs` copies float activations into pooled `BufferPool` slots and removes dead intermediate tensor references immediately after their last consumer step.

## 7. Cross-Cutting Concepts

- **FlatBuffers Back-to-Front Serialization:** `FlatBuffersWriter` writes vtables, strings, vectors, and tables backward with vtable deduplication and `"TFL3"` file identifiers.
- **Safetensors Framing:** `SafetensorsFile` writes an 8-byte little-endian header length, 8-byte aligned UTF-8 JSON header, and packed raw tensor bytes.
- **HDF5 Dataset Extraction:** `Hdf5Reader` parses Superblock v0/v1 and v2/v3 headers, v1 B-trees, v2 link messages, and compact or contiguous datasets inside `.keras` archives.

## 8. Architecture Decisions

- **ADR-001 (Zero NuGet Dependencies in Core):** `Glacier.Onnx` implements Protobuf, FlatBuffers, Safetensors, and HDF5 directly to avoid external runtime dependencies and preserve small Native AOT binaries.
- **ADR-002 (Pluggable `IGraphBackend`):** Execution delegates per node so GPU or NPU backends (`Glacier.Gpu`, `Glacier.Compute`) intercept supported operators while CPU SIMD handles remaining ops.
- **ADR-003 (Topological Folding Before Liveness Planning):** `ConstantFoldingPass` sorts nodes topologically before evaluating constants so out-of-order ONNX or TF graphs fold completely.
