# Glacier.Onnx v2.0.0 Upgrade Plan

**Document ID:** `GLACIER-ONNX-UPGRADE-2026`  
**Target Repository:** `Glacier.Onnx` (`v1.1.0-preview.1` -> `v2.0.0`)  
**Runtime Baseline:** `.NET 10` (`net10.0`), `IsAotCompatible=true`, `EnableTrimAnalyzer=true`, `TreatWarningsAsErrors=true`  
**Authoritative Anchor Hardware:** AMD Ryzen AI 9 HX 370 (Zen 5 AVX-512 / AVX-VNNI + Radeon 890M RDNA 3.5 iGPU via ROCm/HIP, Vulkan, D3D12) and NVIDIA RTX 4060 (Ada Lovelace CUDA/SASS)

---

## 1. Executive Summary

`Glacier.Onnx` (`v1.1.0-preview.1`) already clears the hardest initial hurdle for a pure C# inference stack: conformance-verified INT8/UINT8 and FP32 execution against `onnxruntime` and `ai-edge-litert` goldens on CNN image classifiers (`mnist-12`, `squeezenet1.0-12-int8`, `mobilenet_v1_0.25_128`), backed by zero-dependency Protobuf/FlatBuffers/Safetensors parsers and an `AvxVnni` INT8 GEMM kernel (`54.740 us` on `128x256x128`, 72.2x faster than `v1.0.0`).

That foundation stops short of 2025–2026 AI workloads in five structural places:

1. **Per-inference heap churn breaks the zero-allocation claim:** `GraphSession.Run` allocates per-node `List<RuntimeTensor?>`, output arrays, fresh `RuntimeTensor` backing arrays, and unpooled FP32 `im2col` buffers (`80,480 B` on a `16x16` Conv pipeline; `4,824 B` on a 3-layer MLP). `BufferPool` copies *after* allocation and rejects slots whenever a pooled buffer is larger than the tensor.
2. **FP32 compute trails INT8 by 4.5x:** `SimdKernels.Gemm` (`246.298 us` on `128x256x128`) streams unblocked `Vector<float>` rows with no register tiling, no `Fma`, no `Avx512F`, and no multi-threading, while `Sigmoid`, `Tanh`, `Silu`, `Gelu`, and `HardSwish` run scalar loops.
3. **No transformer, vision-detector, or sub-byte quantized ops:** `GlacierOpType` lacks opset 21–23 primitives (`Attention`/SDPA/GQA, `RotaryEmbedding`, `RMSNormalization`, `MatMulNBits`), vision post-processing ops (`NonMaxSuppression`, `TopK`, `GridSample`, `ScatterND`, `Where`), and native `Float16`/`BFloat16`/`Float8`/`Int4` storage (`RuntimeTensor.FromGlacierTensor` eagerly widens FP16/BF16 to FP32).
4. **Node-by-node execution with zero fusion and an unused GPU hook:** `GraphSession.Compile` folds constants and colors activation slots, but does not fuse `Conv+BN+Act`, eliminate redundant TFLite `NHWC <-> NCHW` transposes, or partition subgraphs onto `IGraphBackend`. `IGraphBackend` itself only intercepts single nodes via host `RuntimeTensor` allocation and has no real `Glacier.Gpu` implementation.
5. **2GB file limit and broken external weights:** `OnnxParser.ParseFile` calls `File.ReadAllBytes` (capped at `int.MaxValue`) and `ModelConverter.FromOnnx` ignores `OnnxDataLocation.External`, making >2GB or `.onnx_data` models fail silently with empty weight buffers.

This blueprint lays out a three-tier (`P0`, `P1`, `P2`) upgrade to turn `Glacier.Onnx` into a zero-allocation, graph-fusing, opset-23-capable CPU+GPU inference engine while preserving zero external NuGet dependencies in the core `Glacier.Onnx` assembly and full `.NET 10` Native AOT compliance.

---

## 2. Deep Current-State Audit

### 2.1 Solution Layout & Build Guardrails

| Component | Path | Target & Flags | Current Role |
| :--- | :--- | :--- | :--- |
| Core Library | `src/Glacier.Onnx/Glacier.Onnx.csproj` (`L1-L36`) | `net10.0`, `LangVersion=preview`, `AllowUnsafeBlocks=true`, `IsAotCompatible=true`, `EnableTrimAnalyzer=true`, `TreatWarningsAsErrors=true`, `TieredPGO=true` | Zero NuGet dependencies; contains codecs, IR, optimizer passes, CPU/SIMD/quantized runtime. |
| CLI Tool | `src/Glacier.Onnx.Cli/Glacier.Onnx.Cli.csproj` (`L1-L27`), `Program.cs` (`L1-L211`) | `net10.0`, `PackAsTool=true`, `glacier-convert`, AOT & trim analyzers enabled | `convert`, `inspect`, `validate`, `bench` commands. |
| Tests | `tests/Glacier.Onnx.Tests/Glacier.Onnx.Tests.csproj` (`L1-L35`) | xUnit `2.9.3`, `Microsoft.NET.Test.Sdk 18.13.0` | 10 test suites + 5 conformance fixtures (`mnist-12`, `mnist-12-int8`, `squeezenet1.0-12-int8`, `mobilenet_v1_0.25_128`, `mobilenet_v1_0.25_128_quant`). |
| Benchmarks | `benchmarks/Glacier.Onnx.Benchmarks/Program.cs` (`L1-L214`) | `BenchmarkDotNet 0.15.8` (`ShortRun`, `[MemoryDiagnoser]`) | 7 micro/pipeline benchmarks documented in `docs/benchmarks.md` (`L1-L45`). |

### 2.2 Formats, Parsers, and IR (`Protobuf/`, `FlatBuffers/`, `Onnx/`, `TfLite/`, `Safetensors/`, `Keras/`, `TensorFlow/`, `Ir/`)

- **Zero-reflection binary codecs:** `ProtobufReader` (`src/Glacier.Onnx/Protobuf/ProtobufReader.cs`, `L10-L310`) is a `ref struct` operating over `ReadOnlySpan<byte>`. `FlatBuffersReader` (`src/Glacier.Onnx/FlatBuffers/FlatBuffersReader.cs`, `L9-L231`) wraps `byte[]`. `SafetensorsFile` (`src/Glacier.Onnx/Safetensors/SafetensorsFile.cs`, `L11-L199`) and `GlacierGraphManifest` (`src/Glacier.Onnx/Ir/GlacierGraphJsonManifest.cs`, `L9-L257`) use `Utf8JsonReader` / `Utf8JsonWriter` / `JsonDocument` with zero reflection.
- **File loading & external data gaps:**
  - `OnnxParser.ParseFile` (`src/Glacier.Onnx/Onnx/OnnxParser.cs`, `L10-L14`) uses `File.ReadAllBytes(path)` and `ModelConverter.FromOnnx` (`src/Glacier.Onnx/Ir/ModelConverter.cs`, `L99-L108`) calls `init.ToRawBytes()` without consulting `init.DataLocation == OnnxDataLocation.External` or `init.ExternalData` (even though `OnnxParser.ParseTensor` populates both at `L212-L218`). Models using external `.onnx_data` weights load zero-byte tensors.
  - `OnnxParser.Parse` (`L27-L63`) skips `ModelProto` field `20` (`functions`: `FunctionProto` local functions introduced/heavily used in opset 18–23 for `RMSNormalization`, `RotaryEmbedding`, and `LayerNormalization` decompositions).
  - `SafetensorsFile.ReadFile` (`L87-L88`) also eagerly reads the entire weight blob into `byte[]` and copies each tensor (`L187`) rather than memory-mapping slices.
- **Data type coverage (`GlacierDataType` & `OnnxDataType`):**
  - `OnnxEnums.cs` (`L6-L29`) defines `Float8E4M3FN = 17`, `Float8E4M3FNUZ = 18`, `Float8E5M2 = 19`, `Float8E5M2FNUZ = 20`, and `TfLiteEnums.cs` (`L22`) defines `TfLiteTensorType.Int4 = 17`.
  - However, `GlacierDataType` (`src/Glacier.Onnx/Ir/GlacierDataType.cs`, `L7-L24`) stops at `String = 14` (no `Int4`, `UInt4`, or `Float8*` variants), so `FromOnnx` (`L73-L90`) and `FromTfLite` (`L111-L127`) map them to `GlacierDataType.Unknown`.
- **Operator coverage (`GlacierOpType`):**
  - `GlacierOpType` (`src/Glacier.Onnx/Ir/GlacierOpType.cs`, `L3-L95`) has 73 enum members (71 functional ops plus `Unknown` and `Custom`).
  - `RealModelConformanceTests` (`tests/Glacier.Onnx.Tests/RealModelConformanceTests.cs`, `L120-L235`) verifies 18 ops against external goldens (`Conv`, `DepthwiseConv`, `MatMul`, `Add`, `Relu`, `MaxPool`, `AveragePool`, `Softmax`, `Reshape`, `Transpose`, `Concat`, `QuantizeLinear`, `DequantizeLinear`, `QLinearMatMul`, `QLinearConv`, `QLinearAdd`, `QLinearGlobalAveragePool`, `QAveragePool`).
  - `ModelConverter.FromTfLite` (`src/Glacier.Onnx/Ir/ModelConverter.cs`, `L325-L451`) inserts `NHWC -> NCHW` and `NCHW -> NHWC` `Transpose` pairs around every `Conv2D`, `DepthwiseConv2D`, `MaxPool2D`, and `AveragePool2D` node. No pass cancels adjacent inverse transposes (`[0,2,3,1]` followed by `[0,3,1,2]`).
  - `TensorFlow` (`.pb`, `L642-L843`) and `Keras` (`.keras` ZIP + `Hdf5Reader`, `src/Glacier.Onnx/Keras/KerasModelLoader.cs`) pass synthetic tests only and lack real-export validation.

### 2.3 Compilation, Execution Engine, and Kernels (`Runtime/`)

| File & Lines | Mechanism | Verified Limitation / Bottleneck |
| :--- | :--- | :--- |
| `GraphSession.cs` (`L48-L63`) | `Compile`: runs `ConstantFoldingPass.Run` -> `BufferPlanner.Plan` -> `ShapeInferenceEngine.InferShapes` | No operator fusion (`Conv+BN`, `MatMul+Add+Act`, `QDQ` fusion, `Attention`), no transpose elimination, no graph partitioning for `IGraphBackend`. |
| `GraphSession.cs` (`L68-L173`) | `Run`: allocates `env` dictionary, per-node `List<RuntimeTensor?>`, and `outputs.ToArray()` on every inference | Allocates `4,824 B` even on a 3-layer MLP (`docs/benchmarks.md` `L17`). Strictly single-threaded topological loop (`L84`). |
| `GraphSession.cs` (`L138-L159`), `BufferPlanner.cs` (`L8-L22`) | `BindOutputs` rents `BufferPool` slot and copies `rt.FloatData` *after* op already allocated `float[]`; requires `pooled.Length == rt.FloatData.Length` (`L153`) | **Pool reuse silently fails** whenever a larger tensor previously occupied the slot, and never prevents the initial `new float[len]` allocation inside `RuntimeTensor` (`RuntimeTensor.cs` `L39`). `BufferPool` only tracks `float[]` (no `byte[]`, `Half[]`, `int[]`). |
| `RuntimeTensor.cs` (`L83-L122`) | `FromGlacierTensor` upcasts `Float16` and `BFloat16` to `Float32` (`L97-L101`) | Doubles memory footprint and blocks native FP16/BF16 execution on AVX-512 / GPU. `AsFloats()` (`L124-L143`) uses LINQ `.Select(...).ToArray()` for `Float64`/`Int32`/`Int64`. |
| `ShapeInferenceEngine.cs` (`L6-L165`) | Static forward pass over ~28 ops, single output `Outputs[0]` only | Returns `null` (`L161-L162`) for `ConvTranspose`, `Reshape`, `Concat`, `Split`, `Gather`, `Slice`, `Pad`, `Squeeze`, `Unsqueeze`, `Reduce*`, `ArgMax`, `LSTM`, `GRU`, `Resize`. No symbolic dim tracking or runtime re-specialization. |
| `SimdKernels.cs` (`L9-L306`) | Portable `Vector<float>` binary ops, `Relu`, `Clip`, `LeakyRelu`, `Sum`, `ScaleAdd`; unblocked row-major `Gemm` (`L189-L277`); scalar `Sigmoid`, `Tanh`, `Silu`, `Gelu`, `HardSwish` (`L117-L167`) | `Gemm` (`246.298 us` on `128x256x128`) lacks B-packing, L1/L2 tiling, `Fma`, and `Avx512F`. Non-linearities are scalar `MathF.Exp`/`Tanh` loops. |
| `LinalgAndConvOps.cs` (`L107-L240`) | `Conv` allocates `new float[colRows * colCols]` per call (`L178`); `ConvTranspose` (`L242-L325`) is 6-deep nested scalar loops | `Fp32Conv2D` allocates `69,936 B` per run (`docs/benchmarks.md` `L21`). `ConvTranspose` has zero SIMD vectorization. |
| `QuantizedKernels.cs` (`L15-L1296`) | Packed K-contiguous B + algebraic ZP factoring + `AvxVnni` (`vpdpbusd`) / `Avx2.MultiplyAddAdjacent` / ARM64 `Dp.DotProduct` + vectorized requantization | Fast `QLinearMatMul` (`54.740 us`) and `QLinearConv2D` (`29.983 us`), but lacks `Avx512Vnni` (`Vector512<int>`), per-call `ArrayPool` still rents/packs `B` weights repeatedly instead of pre-packing at `Compile()`, `QLinearConv2D` allocates small `ToArray()` slices (`L1004-L1015`), and `QUnaryActivation`/`QSoftmax` (`L1263-L1295`) are scalar or full-dequant/requantize. No INT4/UINT4 (`MatMulNBits`). |
| `IGraphBackend.cs` (`L16-L25`) | Single-node `CanExecute(GlacierNode)` + `TryExecute(...)` | No subgraph fusion/lowering, no async/stream execution, no device-resident `GpuBuffer` handles, and zero concrete GPU backends inside `Glacier.Onnx`. |

### 2.4 Measured Benchmark Baselines (`v1.1.0-preview.1`)

From `docs/benchmarks.md` (`L5-L29`, Ryzen AI 9 HX 370, `.NET 10.0.15`, `AVX2`/`AVX-VNNI`/`AVX-512`/`FMA`):

| Workload | Mean | StdDev | Allocated | Bottleneck Root Cause |
| :--- | ---: | ---: | ---: | :--- |
| `ONNX Parse + Compile + Exec (3-layer MLP)` | `30.413 us` | `2.024 us` | `376,272 B` | `List<>`/LINQ allocations in `OnnxParser`, `ModelConverter`, `BufferPlanner` |
| `GraphSession Exec (3-layer MLP 64-128-64-10)` | `1.687 us` | `0.005 us` | `4,824 B` | Per-step `env` dict, `nodeInputs` list, unpooled `RuntimeTensor` allocs |
| `GraphSession Exec (Conv2D+BN+Relu+GAP+FC 16x16)` | `23.725 us` | `0.330 us` | `80,480 B` | Unfused `Conv` + `BN` + `Relu`; `new float[colRows*colCols]` in `Conv` |
| `FP32 SIMD Gemm (128x256x128)` | `246.298 us` | `0.726 us` | `0 B` | Unblocked `Vector<float>` `ikj` loop without FMA/AVX-512 register blocking |
| `INT8 Per-Channel QLinearMatMul (128x256x128)` | `54.740 us` | `0.099 us` | `16,672 B` | Re-packs `B` and rents scratch buffers on every call instead of `Compile()` pre-pack |
| `FP32 Conv2D (1x8x16x16 -> 16x3x3)` | `30.247 us` | `0.185 us` | `69,936 B` | Unpooled `colBuffer`, no 1x1 direct/Winograd path, scalar bias loop |
| `TFLite INT8 Per-Channel QLinearConv2D (1x16x16x8)` | `29.983 us` | `0.089 us` | `10,697 B` | Wrapped in `NHWC<->NCHW` transposes + per-call `.ToArray()` group slices |

---

## 3. 2025–2026 SOTA Analysis

Modern inference runtimes have converged on five architectural patterns that separate legacy CNN runners from 2026 production engines:

1. **ONNX Opset 21–23 Transformer & Quantization Primitives:**
   ONNX Opset 21 standardized `INT4`/`UINT4` types and block-wise `QuantizeLinear`/`DequantizeLinear` alongside `com.microsoft.MatMulNBits` (block sizes `16, 32, 64, 128, 256` with `bits = 2/4/8` and `accuracy_level` tuning) for weight-only LLM and VLM compression ([ONNX Opset 21 / NVIDIA](https://onnx.ai/), [ONNX Runtime MatMulNBits](https://onnxruntime.ai/docs/)). Opset 22–23 promoted core LLM building blocks directly into `ai.onnx`: `Attention` (unified Scaled Dot-Product Attention supporting MHA, MQA, and GQA with causal masks and KV-cache I/O), `RotaryEmbedding` (RoPE with `position_ids` + cos/sin caches), and `RMSNormalization` (mean-free root-mean-square scaling) ([ONNX Opset 23 Spec](https://onnx.ai/onnx/operators/), [PyTorch ONNX Exporter](https://pytorch.org/docs/stable/onnx.html)).

2. **FlashAttention / Subgroup SDPA & KV-Cache Residency:**
   ONNX Runtime 1.20–1.22 and ORT GenAI eliminated $O(N^2)$ attention score materialization via tiled online-softmax FlashAttention / SDPA prefill kernels and GQA KV-cache reuse across CPU (AVX-512 / AMX / Arm KleidiAI SME2) and GPU (CUDA, ROCm, WebGPU WGSL subgroups) ([ONNX Runtime 1.20–1.22 Releases](https://github.com/microsoft/onnxruntime/releases), [ORT GenAI](https://onnxruntime.ai/docs/genai/)). Static KV-cache ring/paged buffers prevent quadratic reallocation during autoregressive decode.

3. **Sub-Byte & Mixed-Precision Execution (`INT4`, `FP8`, `BF16`, `FP16`):**
   Block-wise 4-bit weights (`MatMulNBits`) and `FP8` weights with `FP16`/`BF16` activations (`MatMulBlockQuantizedFp8Weight`, `Float8E4M3FN` / `Float8E5M2`) halve memory bandwidth relative to INT8 and quarter it relative to FP16 ([ORT MatMulNBits & FP8](https://github.com/microsoft/onnxruntime)). On `.NET 10`, hardware intrinsics expose `Vector512<T>`, `Avx512F` embedded masking for branch-free tails, `Half`, `BFloat16`, and `TensorPrimitives` vector paths ([.NET 10 SIMD & TensorPrimitives](https://learn.microsoft.com/en-us/dotnet/api/system.numerics.tensors.tensorprimitives)).

4. **AOT Graph Fusion & Partitioned Subgraph Compilation:**
   TensorRT, IREE (MLIR), ExecuTorch, and Google LiteRT (formerly TFLite) all refuse to execute graphs op-by-op on host tensors ([Google LiteRT](https://ai.google.dev/edge/litert), [Meta ExecuTorch](https://pytorch.org/executorch/), [OpenXLA IREE](https://iree.dev/)). Standard passes fuse `Conv + BatchNormalization` into folded weights/bias at compile time, merge `Conv/Gemm/MatMul + Bias + Activation`, collapse QDQ (`QuantizeLinear -> Op -> DequantizeLinear`) into quantized kernels, cancel redundant `Transpose` pairs, and partition maximal contiguous subgraphs into compiled accelerator graphs (CUDA Graphs, D3D12/DirectML compiled operators, Vulkan command batches, Metal command encoders) rather than round-tripping per node through host RAM.

5. **Dynamic Shape Specialization & Zero-Copy Device Arenas:**
   Both TensorRT optimization profiles and IREE/ExecuTorch dynamic-shape pipelines separate *symbolic shape inference* from *arena specialization*: graphs compile shape-polymorphic plans once, cache specialized kernel configurations / workspace sizes keyed by observed input shape signatures, and reuse device-resident arenas across invocations ([ExecuTorch Vulkan Dynamic Shapes](https://pytorch.org/executorch/)).

---

## 4. Target Architecture

### 4.1 High-Level Compilation & Heterogeneous Execution Pipeline

```mermaid
flowchart TB
    subgraph Load["1. Streaming & Memory-Mapped Loaders (AOT-Safe)"]
        MM["MemoryMappedWeightStore\n(.onnx + .onnx_data, .safetensors, .tflite)"]
        DEC["Zero-Alloc Span Codecs\n(ProtobufReader, FlatBuffersReader, FunctionProto Inliner)"]
    end

    subgraph IR["2. Canonical GlacierGraph IR v2"]
        OP["GlacierOpType v2\n(Opset 23: Attention/GQA, RoPE, RMSNorm, MatMulNBits, NMS)"]
        DT["GlacierDataType v2\n(FP32, FP16, BF16, FP8 E4M3/E5M2, INT8, UINT8, INT4/UINT4)"]
    end

    subgraph Opt["3. Multi-Pass Graph Optimizer"]
        P1["Pass 1: FunctionProto Inline & ConstantFoldingPass"]
        P2["Pass 2: Conv+BN Fold, Bias+Act Fusion, QDQ Collapse, Transpose Cancel"]
        P3["Pass 3: Symbolic ShapeInference & Pre-Pack Weights (B-Tile / NBit / Im2Col)"]
        P4["Pass 4: Subgraph Partitioner -> Partitioned GraphPlan"]
        P5["Pass 5: Multi-DType Liveness BufferPlanner + ArenaSlotPool"]
    end

    subgraph Exec["4. Zero-Alloc GraphSession Execution"]
        CPU["CPU Tier: AVX-512 / AVX-VNNI / FMA / ARM64 DP + Parallel Tiling"]
        GPU["IGraphSubgraphBackend (Glacier.Gpu)\nCUDA SASS | ROCm HIP | DirectML/D3D12 | Vulkan | Metal"]
    end

    MM --> DEC --> OP --> P1 --> P2 --> P3 --> P4 --> P5
    DT --> OP
    P5 -->|"Compiled Slots + Constant Prepacks"| CPU
    P5 -->|"Fused Subgraphs + Device Arena"| GPU
```

### 4.2 Zero-Allocation Runtime & Subgraph Partitioning Flow

```mermaid
sequenceDiagram
    participant App as Caller (Glacier.Vision / Mobile / User)
    participant Sess as GraphSession (Pre-Allocated Workspace)
    participant CPU as CPU Kernels (AVX-512 / AVX-VNNI)
    participant GPU as IGraphSubgraphBackend (Glacier.Gpu)

    App->>Sess: Run(SpanInputs, SpanOutputs) or Run(ExecutionWorkspace)
    Note over Sess: Shape key lookup -> hit cached ExecutionPlan (0 B alloc)
    loop Partitioned Steps
        alt GPU Subgraph Partition (Device-Resident)
            Sess->>GPU: ExecuteSubgraph(compiledId, deviceInputs, deviceOutputs)
            Note over GPU: Zero host copy between fused ops inside partition
        else CPU Kernel Step (Direct Arena Slot Output)
            Sess->>CPU: ExecuteInto(node, slotViews, outSlotSpan)
            Note over CPU: Writes directly into BufferPool slot[id] (0 B alloc)
        end
    end
    Sess-->>App: Output RuntimeTensorView / Span
```

---

## 5. Prioritized Workstreams (P0 / P1 / P2)

### 5.1 Native AOT & Performance Invariants (Applies to Every Workstream)
- `IsAotCompatible=true` and `EnableTrimAnalyzer=true` with zero warnings across `Glacier.Onnx` and any adapter projects.
- **Zero reflection:** No `Type.GetMethod`, `Expression.Compile`, `JsonSerializer` without source-gen, or dynamic assembly generation. All JSON uses `Utf8JsonReader` / `Utf8JsonWriter`.
- **P/Invoke hygiene:** Any native OS handle (`MemoryMappedFile`, or `Glacier.Gpu` interop) uses `[LibraryImport]` only — never legacy `[DllImport]`.
- **Zero-allocation hot paths:** Steady-state `GraphSession.Run` on a warmed shape signature must allocate **0 bytes** on the managed heap for both CPU and GPU paths.

---

### 5.2 P0 — Foundation Fixes: Zero-Alloc Execution, Cache-Tiled SIMD, & Graph Optimization Passes

Must land first because every downstream consumer (`Glacier.Vision`, `Glacier.Mobile`, and LLM/transformer workloads) currently pays unnecessary allocations, unfused nodes, and a 4.5x FP32 GEMM penalty.

| Item | Target Files | Exact Change & Public API Spec |
| :--- | :--- | :--- |
| **P0.1 Zero-Alloc `BufferPool` & `ExecutionWorkspace`** | `src/Glacier.Onnx/Runtime/BufferPlanner.cs`<br/>`src/Glacier.Onnx/Runtime/RuntimeTensor.cs`<br/>`src/Glacier.Onnx/Runtime/GraphSession.cs` | 1. Extend `BufferPool` to manage typed byte-backed arenas (`RentBytes(int slotId, int minBytes)`) supporting `Float32`, `Float16`, `BFloat16`, `Int8`, `UInt8`, `Int32`, `Int64`.<br/>2. Add `RuntimeTensorView` (`ref struct` / pooled `Memory<byte>` slice with `AsSpan<T>()`) and `ExecutionWorkspace` (pre-allocated `RuntimeTensor[]` slot table, pre-resolved `int[]` input/output slot indices per node compiled into `ExecutionPlan` — eliminating `Dictionary<string, RuntimeTensor> env`, `List<RuntimeTensor?> nodeInputs`, and `.ToArray()` from `Run()`).<br/>3. Refactor internal operator kernels to `ExecuteInto(..., Span<RuntimeTensorSlot> slots)` so ops write directly into the assigned `BufferPool` slot instead of allocating `new RuntimeTensor(...)` and copying afterwards.<br/>4. Preserve existing `Run(IReadOnlyDictionary<string, RuntimeTensor>)` as a thin wrapper over a pooled `ExecutionWorkspace`; add zero-alloc `Run(ReadOnlySpan<NamedTensorView> inputs, Span<NamedTensorView> outputs)` and `CreateWorkspace()`. |
| **P0.2 Cache-Tiled AVX-512 / FMA `SimdKernels` & Vectorized Activations** | `src/Glacier.Onnx/Runtime/SimdKernels.cs`<br/>`src/Glacier.Onnx/Runtime/Operators/LinalgAndConvOps.cs` | 1. Replace unblocked `SimdKernels.Gemm` with a cache-blocked micro-kernel (`KC=256`, `MC=64`, `NC=128`) + B-panel packing (pre-packed at `Compile()` for constant weights!) using `Avx512F.FusedMultiplyAdd` (16-wide) -> `Fma.MultiplyAdd` / `Avx` (8-wide) -> `AdvSimd.Arm64.FusedMultiplyAdd` (4-wide), plus `Parallel.For` tiling over `M`/`N` blocks when `M * N * K >= 262_144`.<br/>2. Vectorize `Sigmoid`, `Tanh`, `Silu`, `Gelu`, `HardSwish`, `Exp`, `Softmax` using SIMD fast-exp (`Vector512<float>` / `Vector256<float>` Cody-Waite range reduction + degree-5 minimax polynomial, `maxAbs < 1e-6`).<br/>3. Replace `new float[colRows * colCols]` in `LinalgAndConvOps.Conv` (`L178`) with `ArrayPool<float>.Shared`, add direct `1x1` pointwise Conv fast path (zero `im2col`), and vectorize `ConvTranspose` via `col2im` + packed GEMM. |
| **P0.3 Graph Fusion & Layout Optimization Passes** | *New:* `src/Glacier.Onnx/Runtime/GraphOptimizer.cs`<br/>*Update:* `src/Glacier.Onnx/Runtime/GraphSession.cs` | Run deterministic IR passes in `GraphSession.Compile` (with `GraphCompileOptions` opt-out flags for debugging):<br/>1. **`Conv + BatchNormalization` weight folding:** Absorb `scale`, `bias`, `mean`, `variance` directly into `Conv`/`DepthwiseConv` weights and bias (`w' = w * s / sqrt(v+eps)`).<br/>2. **Transpose-pair cancellation & propagation:** Cancel adjacent inverse `Transpose` pairs (`[0,3,1,2] -> [0,2,3,1]`, common in `ModelConverter.FromTfLite`) and push transposes past elementwise/activation nodes.<br/>3. **Fused Linear+Act & Conv+Act patterns:** Introduce `FusedConvRelu`, `FusedConvRelu6`, `FusedConvSilu`, `FusedGemmRelu`, `FusedGemmGelu`, `FusedMatMulAdd` (single-pass output activation before leaving L1 cache, zero extra memory traffic).<br/>4. **QDQ Fusion:** Collapse `QuantizeLinear -> Op -> DequantizeLinear` and `Conv/MatMul + Bias + Requantize` chains where applicable. |
| **P0.4 Pre-Packed Constant Weights & AVX-512 VNNI** | `src/Glacier.Onnx/Runtime/QuantizedKernels.cs` | 1. Pre-pack `B` (`PackTransposeB`), pre-compute `sumB[j]`, `effScales`, `effBiases`, and `0x80` XOR shifts for constant weight tensors during `GraphSession.Compile` (`PreparedQuantizedWeight` stored on `ExecutionPlan`) instead of renting/packing on every `QLinearMatMul` / `QLinearConv2D` call.<br/>2. Add `Avx512Vnni.MultiplyWideningAndAdd` (64-byte / 16x `int32` accumulators per instruction) ahead of `AvxVnni` in `QLinearMatMulPackedB` and `RequantizeRow*`.<br/>3. Vectorize `QUnaryActivation` (`QRelu`, `QRelu6`, `QLeakyRelu` via pure integer clamp/shift without float round-trip) and eliminate per-group `.ToArray()` allocations in `QLinearConv2D` (`L1004-L1015`). |
| **P0.5 External Weights, >2GB MMAP, & Full `ShapeInferenceEngine`** | `src/Glacier.Onnx/Onnx/OnnxParser.cs`<br/>`src/Glacier.Onnx/Ir/ModelConverter.cs`<br/>`src/Glacier.Onnx/Safetensors/SafetensorsFile.cs`<br/>`src/Glacier.Onnx/Runtime/ShapeInferenceEngine.cs` | 1. Support `OnnxDataLocation.External` in `ModelConverter.FromOnnx` (validating relative path confinement inside model directory to block path-traversal `..` escapes) and add `MemoryMappedTensorStore` (`IDisposable` on `GlacierGraph` / `GraphSession`) for >2GB `.onnx` / `.onnx_data` / `.safetensors` models.<br/>2. Expand `ShapeInferenceEngine` to cover all 70+ ops and multi-output nodes (`Split`, `LSTM`, `GRU`, `TopK`), plus symbolic dimension map (`Dictionary<string, long>`) for dynamic batch/sequence specialization. |

---

### 5.3 P1 — Opset 21–23 Transformer/LLM, Vision-2026 Operators, & Real `Glacier.Gpu` Backend

Turns `Glacier.Onnx` from a CNN classifier runner into a full GenAI + real-time Vision runtime capable of running Llama/Qwen/Phi (quantized INT4/BF16), RT-DETR/YOLO11, SAM2/FastSAM, DINOv2, and Depth Anything V2.

| Item | Target Files | Exact Change & Public API Spec |
| :--- | :--- | :--- |
| **P1.1 Native `Float16`, `BFloat16`, `FP8`, & `Int4`/`UInt4` Storage + Compute** | `src/Glacier.Onnx/Ir/GlacierDataType.cs`<br/>`src/Glacier.Onnx/Ir/GlacierTensor.cs`<br/>`src/Glacier.Onnx/Runtime/RuntimeTensor.cs` | 1. Add `Int4`, `UInt4` (packed 2 elements/byte), `Float8E4M3FN`, `Float8E4M3FNUZ`, `Float8E5M2`, `Float8E5M2FNUZ` to `GlacierDataType` and wire `FromOnnx`/`ToOnnx`/`FromTfLite`.<br/>2. Stop eagerly upcasting `Float16`/`BFloat16` to `Float32` in `RuntimeTensor.FromGlacierTensor`; retain native 16-bit buffers with SIMD `Half` (`Vector256<Half>`/`Vector512<Half>`) and `BFloat16` (`Vector512<ushort>` bitwise shift/FMA or `Avx512Bf16` when exposed on .NET 10) kernels.<br/>3. Support block-wise `QuantizeLinear` / `DequantizeLinear` (`block_size` attribute, opset 21). |
| **P1.2 Opset 21–23 Transformer & Quantized LLM Operators** | `src/Glacier.Onnx/Ir/GlacierOpType.cs`<br/>`src/Glacier.Onnx/Ir/ModelConverter.cs`<br/>*New:* `src/Glacier.Onnx/Runtime/Operators/TransformerOps.cs`<br/>*New:* `src/Glacier.Onnx/Runtime/Operators/BlockQuantizedOps.cs` | Implement and wire into `GlacierOpType`, `ModelConverter`, `ShapeInferenceEngine`, and `GraphSession`:<br/>1. **`Attention` (Opset 23) & `GroupQueryAttention` (`com.microsoft`):** Unified MHA / MQA / GQA Scaled Dot-Product Attention with `is_causal`, `scale`, `softcap`, attention bias/mask, and `past_key`/`past_value` -> `present_key`/`present_value` KV-cache tensors using tiled online-softmax FlashAttention on CPU (zero $O(N^2)$ attention matrix allocation).<br/>2. **`RotaryEmbedding` (Opset 23):** Interleaved & half-split RoPE over `[B, S, H, D]` or `[B, H, S, D]` with `position_ids` and `cos_cache`/`sin_cache`.<br/>3. **`RMSNormalization` (Opset 23) & `GroupNormalization` / `InstanceNormalization`:** SIMD variance/RMS reduction (`Vector512<float>`/`Vector256<float>`).<br/>4. **`MatMulNBits` (Opset 21 / `com.microsoft`):** Packed `INT4`/`UINT4`/`INT8` block-wise (`block_size = 16..256`) weight-only GEMV/GEMM with `AvxVnni` / `Avx2` nibble-unpack + `Fma` accumulation (targeting `Glacier.Quant` Q4 parity).<br/>5. **Opset 18–23 `FunctionProto` Inliner:** Parse `ModelProto.functions` (field `20`) in `OnnxParser` and expand local-function ops when not natively fused. |
| **P1.3 Vision & Detection Graph Operators** | `src/Glacier.Onnx/Ir/GlacierOpType.cs`<br/>*New:* `src/Glacier.Onnx/Runtime/Operators/IndexingAndDetectionOps.cs` | Required for YOLO11/RT-DETR, SAM2, DINOv2, and Whisper/OCR exports:<br/>`TopK`, `NonMaxSuppression`, `Where`, `Equal`, `Greater`, `Less`, `And`, `Or`, `Not`, `Range`, `Tile`, `ConstantOfShape`, `ScatterND`, `ScatterElements`, `GatherND`, `GatherElements`, `GridSample` (bilinear/nearest), `RoiAlign`, `CumSum`, `Trilu`, `Einsum` (core contractions like `"bhqd,bhkd->bhqk"`). |
| **P1.4 Subgraph-Partitioned `IGraphSubgraphBackend` + `Glacier.Onnx.Gpu` Adapter** | `src/Glacier.Onnx/Runtime/IGraphBackend.cs`<br/>*New:* `src/Glacier.Onnx.Gpu/GlacierGpuGraphBackend.cs` *(separate optional NuGet package referencing `Glacier.Onnx` + `Glacier.Gpu` so core `Glacier.Onnx` stays zero-dependency!)* | 1. Keep `IGraphBackend` backward-compatible while adding `IGraphSubgraphBackend : IGraphBackend` with:<br/>   - `IReadOnlyList<GraphPartition> Partition(GlacierGraph graph, IReadOnlyDictionary<string, long[]> shapes)`<br/>   - `ICompiledSubgraph CompileSubgraph(GraphPartition partition, SubgraphCompileContext ctx)`<br/>   - `void ExecuteSubgraph(ICompiledSubgraph compiled, ReadOnlySpan<RuntimeTensorView> inputs, Span<RuntimeTensorView> outputs)`<br/>   - `IDeviceBufferManager` hook so consecutive GPU partitions keep tensors in `Glacier.Gpu.Common.GpuBuffer<T>` VRAM without PCIe host round-trips.<br/>2. Implement `GlacierGpuGraphBackend` in `src/Glacier.Onnx.Gpu/` targeting:<br/>   - **NVIDIA CUDA (`NvidiaSassEngine` / `CudaGraphExecutor`):** Custom PTX/SASS GEMM, Conv2D, FlashAttention SDPA, RMSNorm, RoPE, MatMulNBits.<br/>   - **AMD RDNA (`AmdRdnaEngine` via `HipDriver`):** ROCm/HIP HSACO kernels + zero-copy APU unified memory on Radeon 890M (`IsUnifiedMemory == true`).<br/>   - **Windows DirectML / D3D12 (`DirectMlGraphDelegate` / `D3D12ComputeEngine`):** Map fused `GlacierGraph` partitions directly to `DirectMlGraphBuilder` (`Gemm`, `Convolution`, `ElementWiseAdd`, `ActivationRelu`, `ActivationGelu`, plus extended ops) **only when `ExecutionMode == DirectMlExecutionMode.HardwareDirectMl`** (report hardware vs fallback honestly!).<br/>   - **Cross-Platform Vulkan (`VulkanEngine` / `VulkanCommandBatch`):** Compute shaders for mobile/Android and Linux/Windows portable GPUs.<br/>   - **Apple Silicon Metal (`MetalComputeEngine`):** MSL kernels + `MTLStorageModeShared` UMA zero-copy buffers. |
| **P1.5 Multi-Threaded Execution & Dynamic Shape Cache** | `src/Glacier.Onnx/Runtime/GraphSession.cs` | 1. Cache compiled `ExecutionPlan` + `BufferPool` sizing per concrete input shape signature (`ShapeKey`) so dynamic-resolution vision or variable-length LLM prompts specialize cleanly without recompiling the whole graph.<br/>2. Add `GraphSessionOptions` (`IntraOpThreads`, `InterOpThreads`, `EnableParallelBranches`) to run independent topological DAG branches concurrently and tile large GEMM/Conv/Attention across Zen 5 cores. |

---

### 5.4 P2 — Control Flow, Advanced Compilers, & Tooling

| Item | Target Files | Scope & Deliverables |
| :--- | :--- | :--- |
| **P2.1 ONNX Control-Flow Subgraphs (`If`, `Loop`, `Scan`)** | `src/Glacier.Onnx/Ir/GlacierNode.cs`<br/>`src/Glacier.Onnx/Runtime/GraphSession.cs` | Support `GlacierAttributeKind.Graph` subgraphs (`OnnxAttributeType.Graph` is already parsed in `OnnxParser.cs` `L154` but dropped by `ConvertOnnxAttr` at `ModelConverter.cs` `L965-L981`!). Compile nested `GraphSession` instances with scoped variable bindings for encoder-decoder beam search and conditional graphs. |
| **P2.2 Post-Training Quantization (PTQ) & `MatMulNBits` Exporter in `glacier-convert`** | `src/Glacier.Onnx.Cli/Program.cs`<br/>*New:* `src/Glacier.Onnx/Ir/ModelQuantizer.cs` | Add `glacier-convert quantize <input> --bits 4|8 --block-size 128 --format onnx|safetensors` with symmetric/asymmetric INT8 and INT4 blockwise calibration (bridging `Glacier.Quant` algorithms if the user installs `Glacier.Onnx.Quant`, or built-in RTN/MinMax in core). |
| **P2.3 Real TensorFlow `.pb` & Keras `.keras` Conformance Fixtures** | `tests/Glacier.Onnx.Tests/Fixtures/`<br/>`tests/Glacier.Onnx.Tests/RealModelConformanceTests.cs` | Generate pinned, Apache-2.0 real-export golden binaries for TensorFlow `SavedModel` and Keras v3 `.keras` models, upgrading those two formats from *Experimental* to *Conformance-Tested*. |
| **P2.4 KV-Cache & Generative Decoding Loop Helper (`Glacier.Onnx.GenAI`)** | *New:* `src/Glacier.Onnx.GenAI/` | Optional AOT-safe autoregressive decoding session (`KvCachePool`, greedy/top-k/top-p sampler, BPE tokenizer bridge) built over `GraphSession` + `ExecutionWorkspace`. |

---

## 6. Cross-Repo Contracts (`Glacier.Vision`, `Glacier.Mobile`, `Glacier.Gpu`)

All cross-repo contracts avoid modifying external foundational repos during `Glacier.Onnx` P0/P1 work unless explicitly coordinated in Wave 2:

### 6.1 `Glacier.Vision` Contract
- **Verified `Glacier.Vision` Primitives:** `ImageBuffer<T>` (`Glacier.Vision/src/Glacier.Vision/Core/ImageBuffer.cs`, `L8-L90`) stores contiguous `Gray8`, `Rgb24`, `Rgba32`, or `Float32` pixel spans.
- **Zero-Copy Ingestion Contract (`Glacier.Onnx` exposes):**
  - `RuntimeTensorView.FromPlanarSpan(ReadOnlySpan<float> nchwData, ReadOnlySpan<long> shape)` and `GraphSession.Run(ReadOnlySpan<NamedTensorView> inputs, Span<NamedTensorView> outputs)` so `Glacier.Vision` can normalize `ImageBuffer<Rgb24>` directly into a pre-rented NCHW `float[]` / `Half[]` scratch buffer and execute `GraphSession` with **0 bytes** of intermediate tensor allocation.
  - **Operators required by `Glacier.Vision` Wave 2 neural pipelines:**
    - *RT-DETR / YOLO11 detection:* `Conv` + `SiLU`/`C2f` (`FusedConvSilu`), `Resize`, `Concat`, `Split`, `Softmax`, `TopK`, `NonMaxSuppression`.
    - *SAM2 / FastSAM segmentation:* `LayerNormalization`, `Attention` (MHA), `GridSample`, `Resize`, `ConvTranspose`.
    - *DINOv2 / CLIP / Depth Anything V2:* `LayerNormalization`, `Gelu`, `Attention`, `RotaryEmbedding` (or 2D RoPE), `Resize` (bilinear).

### 6.2 `Glacier.Mobile` Contract
- **Verified `Glacier.Mobile` Primitives:** `EdgeInferenceHost` and `IEdgeModelRunner` (`Glacier.Mobile/src/Glacier.Mobile/Edge/EdgeInferenceHost.cs`, `L91-L150`) define a zero-reflection Native AOT runner contract:
  ```csharp
  public interface IEdgeModelRunner : IDisposable
  {
      string ModelId { get; }
      int InputSize { get; }
      int OutputSize { get; }
      long EstimatedWeightBytes { get; }
      void Run(ReadOnlySpan<float> input, Span<float> output);
  }
  ```
- **Adapter Contract (for `Glacier.Mobile` Wave 2 or `Glacier.Onnx.Mobile`):**
  - `Glacier.Onnx` exposes `GraphSession.CreateWorkspace()` + `Run(ReadOnlySpan<float> flatInput, Span<float> flatOutput)` single-input/single-output fast overload + `GraphSession.EstimatedWeightBytes` (sum of `Initializers` + pre-packed buffers) and `GraphSessionOptions.MaxIntraOpThreads` (mapping directly to `EdgeInferenceHost.EffectiveThreadCount` across `EdgePowerProfile.HighPerformance / Balanced / LowPower`).
  - Zero-alloc `Run(ReadOnlySpan<float>, Span<float>)` lets `OnnxEdgeModelRunner : IEdgeModelRunner` satisfy `EdgeInferenceHost` frame budgets (120Hz = `8.33 ms`) with **zero GC pauses** on `net10.0-android` and `net10.0-ios` Native AOT.

### 6.3 `Glacier.Gpu` Contract
- **Verified `Glacier.Gpu` Primitives:**
  - `IGpuEngine` (`Glacier.Gpu/src/Glacier.Gpu/Common/IGpuEngine.cs`, `L8-L14`)
  - `GpuBuffer<T>` (`Glacier.Gpu/src/Glacier.Gpu/Common/GpuBuffer.cs`, `L20-L312`) supporting `AllocateCuda`, `AllocateD3D12`, `CopyFromHost`, `CopyToHost`, `CopyFromDevice`, plus `AmdRdnaEngine` (`HipDriver`), `NvidiaSassEngine` / `CudaGraphExecutor`, `DirectMlGraphDelegate` (`Glacier.Gpu/src/Glacier.Gpu/Engines/DirectMlGraphDelegate.cs`, `L16-L118`), `VulkanEngine`, and `MetalComputeEngine`.
- **Integration Boundary (`Glacier.Onnx` <-> `Glacier.Onnx.Gpu` <-> `Glacier.Gpu`):**
  - Core `Glacier.Onnx` stays **zero-dependency** (`net10.0` BCL only) and defines `IGraphSubgraphBackend` + `IDeviceMemoryProvider` using raw opaque handles (`IntPtr`, `ulong gpuVirtualAddress`, `DeviceKind`).
  - `Glacier.Onnx.Gpu` wraps `Glacier.Gpu`'s `GpuBuffer<T>` and engines:
    1. **NVIDIA (`NvidiaSassEngine`):** Resident `GpuBuffer<float>` / `GpuBuffer<Half>` / `GpuBuffer<sbyte>` weights uploaded once at `CompileSubgraph`; activations live in a `Glacier.Gpu` device arena across fused subgraph ops.
    2. **AMD APU (`AmdRdnaEngine` / `HipDriver`):** Zero-copy unified memory mapping on Radeon 890M (`IsUnifiedMemory == true`) avoiding PCIe bounce copies.
    3. **DirectML (`DirectMlGraphDelegate`):** Maps `Gemm`, `Conv`, `Add`, `Relu`, `Gelu` DAG partitions onto `DirectMlGraphBuilder`. **Honesty Rule:** If `DirectMlGraphDelegate` drops to `DirectMlExecutionMode.SoftwareFallback`, `GlacierGpuGraphBackend.Partition` MUST decline the partition and return it to `Glacier.Onnx`'s AVX-512/AVX-VNNI CPU path rather than running slow scalar DirectML software fallback under a "GPU" label!
    4. **Vulkan (`VulkanEngine`):** Portable compute-shader dispatch for Linux/Windows/Android.

---

## 7. Verification & Benchmark Contracts

Every P0/P1/P2 milestone must pass hardware-honest verification gates before completion:

### 7.1 Functional & Conformance Gates
- **Golden Conformance (`RealModelConformanceTests`):**
  - Retain 100% pass rate on all 5 existing ONNX/TFLite models (`maxAbs <= 1e-4f` FP32, `>= 99%` exact / `<= 1 LSB` quantized).
  - Add real upstream conformance fixtures (generated offline via `onnxruntime >= 1.21` and `ai-edge-litert` with pinned SHA-256 checksums in `Fixtures/README.md`) for:
    1. Opset 21–23 Transformer block (`RMSNormalization` + `RotaryEmbedding` + `Attention` GQA + `SiLU` MLP, FP32 & `MatMulNBits` INT4).
    2. Vision Detector / Encoder (`YOLO11n` or `RT-DETR` / `ResNet50` FP32 + INT8 QDQ, including `Conv+BN` folding and `NonMaxSuppression` / `Resize`).
    3. Dynamic-shape sequence & resolution sweeps (`seq_len = 1, 16, 64` and `H x W = 128x128, 224x224`) verifying shape-cache specialization produces bit-identical outputs to uncached execution.
- **Native AOT & Trim Gate:**
  - `dotnet publish src/Glacier.Onnx.Cli/Glacier.Onnx.Cli.csproj -c Release -r win-x64 /p:PublishAot=true` (and `Glacier.Onnx` pack/trim check) completes with **0 warnings** (`IL2xxx` / `IL3xxx` = 0) and executes `glacier-convert validate` + `bench` natively.
- **Security Gate:** `python scripts/security_check.py Glacier.Onnx` exits `0`.

### 7.2 Performance & Allocation Contracts (`BenchmarkDotNet` on Ryzen AI 9 HX 370 + RTX 4060)

| Benchmark | Current (`v1.1.0-preview.1`) | P0 Target (CPU) | P1 Target (CPU / GPU) |
| :--- | :--- | :--- | :--- |
| `GraphSession` 3-layer MLP (`64-128-64-10`) | `1.687 us` / `4,824 B` | `<= 0.90 us` / **`0 B`** (workspace) | `<= 0.80 us` / **`0 B`** |
| `GraphSession` `Conv2D+BN+Relu+GAP+FC` (`16x16`) | `23.725 us` / `80,480 B` | `<= 8.00 us` / **`0 B`** (folded BN + fused Relu + pooled im2col) | `<= 6.00 us` CPU / GPU resident |
| `FP32` `Gemm` (`128x256x128`) | `246.298 us` / `0 B` | `<= 45.0 us` (`> 5x` via AVX-512/FMA B-packed tiling) / **`0 B`** | GPU CUDA/HIP benchmarked on `1024x1024+` |
| `INT8` `QLinearMatMul` (`128x256x128`) | `54.740 us` / `16,672 B` | `<= 25.0 us` (`AVX-512 VNNI` + pre-packed B) / **`0 B`** | — |
| `MatMulNBits` (`INT4` `bs=128`, `1x2048` x `2048x2048`) | *Not supported* | — | `< 1.5 ms` (`AVX-VNNI` / `AVX2`) + RTX 4060 CUDA / 890M HIP speedup |
| `Attention` SDPA + GQA (`B=1, H=8, KV=2, S=512, D=64`) | *Not supported* | — | FlashAttention tiled CPU (`0 B` $O(S^2)$ alloc) + CUDA/HIP kernel |

### 7.3 Honest Hardware Verification Policy
- **No fake GPU stubs:** GPU benchmarks and tests in `Glacier.Onnx.Gpu.Tests` must probe real device initialization (`CuDriver.IsAvailable()`, `HipDriver.IsAvailable()`, `DirectMlExecutionMode.HardwareDirectMl`, `VulkanContext`).
- On machines missing a given vendor driver (e.g., Metal on Windows, or CUDA on an AMD-only host), tests must assert explicit capability rejection (`PlatformNotSupportedException` / `[SkippableFact]` / explicit `IsHardwareAvailable == false` reporting) — **never** execute CPU fallback and report GPU throughput numbers.
- Every GPU test run on the anchor workstation (`RTX 4060` CUDA + `Radeon 890M` ROCm/HIP/Vulkan/D3D12) must log exact `GpuDeviceInfo.DeviceName` and host-to-device vs kernel-only timings separately.

---

## 8. Risks & Mitigations

| Risk | Impact | Concrete Mitigation |
| :--- | :--- | :--- |
| **Fused/tiled FP32 or INT4 kernels drift numerically from scalar goldens** | Fails `RealModelConformanceTests` or degrades model accuracy | Keep scalar reference paths `internal` alongside every SIMD/GPU kernel (matching `QuantizedKernels.QLinearMatMulScalar` pattern) and run randomized odd-shape parity tests (`maxAbs <= 1e-5` FP32, `0` LSB drift INT8, `< 1e-3` INT4 vs FP32 dequantized reference). |
| **`BufferPool` slot aliasing corrupts tensors with >1 consumer or view slices** | Silent wrong outputs on residual skip-connections (ResNet, U-Net, Transformer) | Run `BufferPlanner` liveness check after all graph fusion passes (never before), verify strict topological last-use step across *all* fused outputs, and add a debug-mode `VerifyDisjointSlotLifetimes` invariant test on every multi-branch fixture. |
| **External `.onnx_data` path traversal or >2GB integer overflow** | Security vulnerability or `OverflowException` on `int` tensor offsets | Reject rooted paths and `..` segments in `ExternalData["location"]` (confine strictly under model directory); promote `BufferPool`, `GlacierTensor`, and `SafetensorsFile` byte offsets from `int` to `long`/`nuint` on `MemoryMappedViewAccessor`. |
| **DirectML / GPU dispatch overhead hurts small batch-1 CNNs (`16x16`)** | GPU slower than CPU AVX-512 due to PCIe copy and command-list latency | Enforce cost-model threshold in `GlacierGpuGraphBackend.Partition` (only offload subgraphs with total FLOPs >= threshold or already resident in `GpuBuffer<T>`), keeping tiny subgraphs (`mnist`, `16x16`) on zero-alloc CPU SIMD. |
| **Native AOT trimming breaks `Glacier.Onnx.Gpu` or `Onnx` function expansion** | `PublishAot=true` fails or drops types at runtime | Gate every PR with `dotnet publish -c Release /p:PublishAot=true` on `Glacier.Onnx.Cli` and an AOT smoke console referencing `Glacier.Onnx.Gpu`; ban `System.Reflection` and non-source-generated JSON across all assemblies. |
