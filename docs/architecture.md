# Architecture Specification: Glacier.Onnx

**DMC:** DMC-GLACIER-ONNX-040-001  
**Standard:** Arc42 Version 8.2

## 1. Introduction and Goals

`Glacier.Onnx` (`v2.1.0`) parses, optimizes, converts, and executes neural network models in pure C# on .NET 10 without native C++ runtimes. The core `Glacier.Onnx` package has zero external NuGet dependencies, compiles cleanly with Native AOT (`IsAotCompatible`, `EnableTrimAnalyzer`), and pairs deterministic CPU SIMD / INT8 / INT4 execution with multi-vendor GPU subgraph offloading in `Glacier.Onnx.Gpu` (built on `Glacier.Gpu 2.1.0`).

| Priority | Quality Goal | Architectural Mechanism |
| :--- | :--- | :--- |
| 1 | **Zero External Dependencies in Core** | `src/Glacier.Onnx` uses only .NET 10 BCL types (`Vector512<T>`, `Vector<T>`, `Utf8JsonWriter`, `JsonDocument`, `MemoryMappedFile`, `ZipArchive`). |
| 2 | **Zero-Allocation Steady-State Execution** | `ExecutionWorkspace`, `RuntimeTensorView`, and `NamedTensorView` reuse pre-allocated `BufferPool` slots and scratch arrays (`0 B` steady-state inference). |
| 3 | **Unified Graph Semantics & Optimization** | `ModelConverter` normalizes ONNX, TFLite, TensorFlow, and Keras models into canonical NCHW `GlacierGraph` IR; `GraphOptimizer` runs folding, fusion, and inlining. |
| 4 | **Multi-Vendor Hardware Offload** | `Glacier.Onnx.Gpu` implements `IGraphSubgraphBackend` over `Glacier.Gpu 2.1.0` (CUDA PTX, AMD ROCm/HIP HSACO, Vulkan SPIR-V, DirectML/D3D12 HLSL, and Apple Metal 4 `MetalKernelExecutor`). |

## 2. Architecture Constraints

- **Runtime & Language:** Target `net10.0` with `Nullable=enable`, `AllowUnsafeBlocks=true`, and `TreatWarningsAsErrors=true`.
- **No Reflection Serialization:** Parse JSON headers and manifests exclusively with `Utf8JsonReader`, `Utf8JsonWriter`, and `JsonDocument`.
- **External Weights & Low-Precision Dtypes:** `MemoryMappedTensorStore` enforces directory-confinement validation for `.onnx_data` and large `.safetensors` payloads; native storage supports `Float32`, `Float16`, `BFloat16`, `Float8E4M3FN`/`E5M2`, `Int8`, `UInt8`, `Int4`, and `UInt4`.
- **Conformance-Tested Input Formats:** `.onnx` (`ModelProto`: MNIST FP32/INT8, SqueezeNet INT8) and `.tflite` (`"TFL3"` FlatBuffers: MobileNet v1 FP32/UINT8).
- **Experimental Input Formats (`not yet validated against real exports`):** TensorFlow `.pb` (`GraphDef` and `SavedModel`) and `.keras` ZIP archives / HDF5.

## 3. Context and Scope

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart LR
    Inputs["ONNX / TFLite / TF .pb / Keras .keras / Safetensors"] -->|Parse| Converter["ModelConverter\n(Canonical IR Builder)"]
    Converter -->|Normalize| Graph["GlacierGraph\n(Canonical NCHW IR + MemoryMappedTensorStore)"]
    Graph -->|Export| Safetensors[".safetensors + .glacier.json"]
    Graph -->|Compile| Session["GraphSession\n(GraphOptimizer + Fold + BufferPlanner)"]
    Session -->|CPU| Cpu["SimdKernels / QuantizedKernels + ExecutionWorkspace"]
    Session -->|GPU Subgraphs| Gpu["Glacier.Onnx.Gpu (IGraphSubgraphBackend / Glacier.Gpu 2.1.0)"]
```

## 4. Solution Strategy

- **Hand-Rolled Wire Codecs:** `ProtobufReader`/`ProtobufWriter` and `FlatBuffersReader`/`FlatBuffersWriter` parse binary model graphs directly from `ReadOnlySpan<byte>` without generated code bloat.
- **Compile-Time `GraphOptimizer`:** Folds `Conv+BatchNormalization` weights, eliminates inverse `Transpose` pairs, prunes identity QDQ subgraphs, inlines `FunctionProto`, and fuses `FusedConvRelu`/`FusedConvRelu6`/`FusedConvSilu`/`FusedGemmRelu`/`FusedGemmGelu`/`FusedMatMulAdd`.
- **Canonical NCHW Normalization & `ShapeKey` Cache:** `ModelConverter` transposes NHWC TFLite, TensorFlow, and Keras convolution layouts into NCHW at load time, while `GraphSession` caches specialized `ExecutionPlan` + `ExecutionWorkspace` states per dynamic input `ShapeKey`.
- **SIMD & Quantized Kernels:** `SimdKernels` runs register-blocked AVX-512F GEMM/Im2Col/activations (`0 B` allocated via `[NoInlining]` parallel dispatch helpers); `QuantizedKernels` packs B K-contiguous, applies zero-point algebraic decomposition, dispatches `AvxVnni` (`vpdpbusd`), `Avx2.MultiplyAddAdjacent`, or ARM64 `Dp.DotProduct`, and vectorizes requantization.
- **Explicit Hardware GPU Subgraph Offload:** `GlacierGpuGraphBackend` partitions supported subgraphs into device-resident kernels over CUDA (`sm_89`), AMD ROCm/HIP (`gfx1100`/`gfx1150`/`gfx1200`/`gfx90a`/`gfx942`), Vulkan SPIR-V, hardware DirectML/D3D12 HLSL (`allowSoftwareFallback: false`), or Apple Silicon Metal 4 (`MetalKernelExecutor`), throwing `PlatformNotSupportedException` when requested hardware is absent.

## 5. Building Block View

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart TD
    subgraph Codecs["Binary Format Codecs"]
        PB["Protobuf + OnnxParser / TfGraphDefParser"]
        FB["FlatBuffers + TfLiteParser"]
        ST["SafetensorsFile + MemoryMappedTensorStore + Hdf5Reader"]
    end

    subgraph IR["Unified IR & Compilation"]
        GG["GlacierGraph + ModelConverter"]
        GO["GraphOptimizer + ConstantFoldingPass"]
        SI["ShapeInferenceEngine"]
        BP["BufferPlanner + BufferPool"]
    end

    subgraph Exec["Execution Engine"]
        GS["GraphSession + ExecutionWorkspace"]
        SIMD["SimdKernels (AVX-512F / AVX2)"]
        QK["QuantizedKernels (AVX-VNNI / INT8 / INT4)"]
        DEL["IGraphBackend / IGraphSubgraphBackend (GlacierGpuGraphBackend)"]
    end

    PB --> GG
    FB --> GG
    ST --> GG
    GG --> GO --> BP --> SI --> GS
    GS --> DEL
    GS --> SIMD
    GS --> QK
```

## 6. Runtime View

1. `GraphSession.Compile` runs `GraphOptimizer.Optimize` followed by `ConstantFoldingPass.Run` to evaluate pure-constant subgraphs in topological order.
2. `BufferPlanner.Plan` runs Kahn topological sorting, detects cycles, and assigns non-overlapping intermediate activations to reusable `BufferSlot` indices.
3. `ShapeInferenceEngine.InferShapes` propagates tensor dimensions across every node in execution order; `IGraphSubgraphBackend` (when attached) partitions and compiles contiguous device subgraphs.
4. During `GraphSession.Run`, span/workspace overloads bind `RuntimeTensorView` / `NamedTensorView` directly into `ExecutionWorkspace` slots, dispatching compiled GPU subgraphs or built-in SIMD/quantized kernels with `0 B` steady-state heap allocations.

## 7. Cross-Cutting Concepts

- **FlatBuffers Back-to-Front Serialization:** `FlatBuffersWriter` writes vtables, strings, vectors, and tables backward with vtable deduplication and `"TFL3"` file identifiers.
- **Safetensors Framing & Memory Mapping:** `SafetensorsFile` writes an 8-byte little-endian header length, 8-byte aligned UTF-8 JSON header, and packed raw tensor bytes; `MemoryMappedTensorStore` maps multi-gigabyte external weights safely.
- **HDF5 Dataset Extraction:** `Hdf5Reader` parses Superblock v0/v1 and v2/v3 headers, v1 B-trees, v2 link messages, and compact or contiguous datasets inside `.keras` archives.

## 8. Architecture Decisions

- **ADR-001 (Zero NuGet Dependencies in Core):** `Glacier.Onnx` implements Protobuf, FlatBuffers, Safetensors, and HDF5 directly to avoid external runtime dependencies and preserve small Native AOT binaries.
- **ADR-002 (Pluggable `IGraphBackend` & `IGraphSubgraphBackend`):** Execution delegates per node or partitioned subgraph so `Glacier.Onnx.Gpu` (`Glacier.Gpu 2.1.0`) executes multi-op device graphs without device-host bounce between adjacent GPU ops.
- **ADR-003 (Zero-Allocation `ExecutionWorkspace` Contract):** Separating `GraphSession` compiled state from `ExecutionWorkspace` mutable slots enables thread-safe concurrent inference and `0 B` steady-state execution.
