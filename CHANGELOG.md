# Changelog

All notable changes to `Glacier.Onnx` appear in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [2.1.0] - 2026-12-21

### Added
- Bare-metal Apple Silicon Metal 4 executor (`MetalKernelExecutor.cs`) and MSL ONNX kernels (`gemm`, `conv2d`, `rmsnorm`, causal SDPA `attention`) wired into `GlacierGpuGraphBackend.cs`, with `MetalOnnxBackendTests.cs`.
- SharpFuzz libFuzzer harnesses (`fuzz/Glacier.Onnx.Fuzz/`), ONNX/TensorFlow regression seeds, and `.github/workflows/fuzz.yml`.

### Changed
- Bumped `Glacier.Gpu` dependency `2.0.0 -> 2.1.0` across `Glacier.Onnx.Gpu` (and bumped `Glacier.Onnx.Cli` to `2.1.0`).

### Verified Apple M6 Benchmarks
Measured on `MTLGPUFamilyApple11`, `macOS 27.3.0`, `.NET 10.0.16`, Release, warm `MetalKernelExecutor` (`DOTNET_GCHeapHardLimit=0x200000000`):
- `onnx_gemm` (`512x512x512`): `595.40 GFLOPS` (median `0.4508 ms`).
- `onnx_conv2d` (`N=1,C=64->64,56x56,3x3`): `206.41 GFLOPS` (median `1.1201 ms`).
- `onnx_rmsnorm` (`16x4096`): `4.419 GB/s` (median `0.1224 ms`).
- `onnx_attention_sdpa` (`B=1,H=8,S=256,D=64`, causal): `255.41 GFLOPS` (median `0.5255 ms`).

## [2.0.1] - 2026-12-15

### Changed
- Aligned `Glacier.Gpu` NuGet dependency to `2.0.0` across `Glacier.Onnx.Gpu`.
- Refreshed `docs/architecture.md`, `docs/manual.md`, and `docs/tutorials/01_getting_started.md` for `v2.0` zero-allocation `ExecutionWorkspace` APIs, `GraphOptimizer`, Opset 21–23 operators, `Glacier.Onnx.Gpu`, and `Glacier.Gpu 2.0.0`.

## [2.0.0] - 2026-12-15

### Added
- **Zero-Allocation Steady-State Execution (`ExecutionWorkspace`, `RuntimeTensorView`):** Pre-allocated graph scratch/tensor slots and `Span`-based inference overloads (`Run(ReadOnlySpan<float>, Span<float>, ExecutionWorkspace)` and `Run(ReadOnlySpan<NamedTensorView>, Span<NamedTensorView>, ExecutionWorkspace)`) achieving `0 B` heap allocations per run (`1.191 us` MLP, `5.914 us` Conv+BN+Relu+GAP+FC), plus dynamic `ShapeKey` execution specialization cache.
- **Graph Optimizer (`GraphOptimizer`):** Compile-time `Conv+BatchNormalization` weight folding, inverse `Transpose` elimination, QDQ identity pruning, `FunctionProto` inlining, and fused kernels (`FusedConvRelu`, `FusedConvRelu6`, `FusedConvSilu`, `FusedGemmRelu`, `FusedGemmGelu`, `FusedMatMulAdd`).
- **Opset 21–23 Transformer, Quantized & Detection Operators:** Tiled online-softmax `Attention`, `GroupQueryAttention` (with KV-cache), `MultiHeadAttention`, `RotaryEmbedding`, `RMSNormalization`, `GroupNormalization`, `InstanceNormalization`, `MatMulNBits` (INT4/UINT4 blockwise), `QuantizeLinear`/`DequantizeLinear` blockwise quantization, `TopK`, `NonMaxSuppression`, `Where`/comparison/boolean ops, `ScatterND`/`GatherND`, `GridSample`, `RoiAlign`, `CumSum`, `Trilu`, and `Einsum`.
- **Memory-Mapped External Data & Native Low-Precision Storage:** `MemoryMappedTensorStore` with directory-confinement path validation for `.onnx_data` and large `.safetensors`, plus native storage and kernels for `Float16`, `BFloat16`, `Float8E4M3FN`/`E5M2`, `Int4`, and `UInt4`.
- **SIMD AVX-512F/BW & AVX-VNNI Kernels:** Register-blocked AVX-512F GEMM/Im2Col/activations (`SimdKernels`) and `AvxVnni` `vpdpbusd` INT8 kernels (`QuantizedKernels`).
- **Multi-Vendor Real GPU Backend (`Glacier.Onnx.Gpu`):** Implements `IGraphSubgraphBackend` with device-resident subgraph compilation/execution over NVIDIA CUDA PTX (`sm_89`), AMD ROCm/HIP precompiled COv5 HSACO (`gfx1100`/`gfx1150`/`gfx1200`/`gfx90a`/`gfx942`), Vulkan SPIR-V, and hardware DirectML/D3D12 HLSL (`allowSoftwareFallback: false`), throwing `PlatformNotSupportedException` when requested hardware is absent.

### Fixed
- **Zero-Allocation `SimdKernels.Gemm` Fast Path:** Moved `Parallel.For` closure capture into `[NoInlining]` helpers so single-threaded/small GEMM calls never allocate compiler display classes.
- **DirectML HLSL `Conv2D` Speculative Load Fault:** Clamped `(ih, iw)` indices and gated `BufX.Load` in `HlslConv2D` so padded convolutions execute safely under shader flattening.

## [1.1.0-preview.1] - 2026-12-12

### Added
- **Real-Model Conformance Suite (`RealModelConformanceTests`):** Verified `GraphSession` against `onnxruntime` and `ai-edge-litert` goldens on `mnist-12.onnx`, `mnist-12-int8.onnx`, `squeezenet1.0-12-int8.onnx`, `mobilenet_v1_0.25_128.tflite`, and `mobilenet_v1_0.25_128_quant.tflite`.
- **SIMD Quantized Kernels (`QuantizedKernels`):** Added K-contiguous B packing, zero-point algebraic decomposition, `AvxVnni` (`vpdpbusd`), `Avx2.MultiplyAddAdjacent`, `Dp.DotProduct` (ARM64), and vectorized requantization, plus 9 randomized bit-exactness tests against scalar.
- **Quantized Graph Operators:** Added `QLinearGlobalAveragePool`, quantized `Int8`/`UInt8` `MaxPool`, general NumPy broadcasting in `QLinearAdd`, and fast 4D `NHWC <-> NCHW` `Transpose`.

### Fixed
- **ONNX `ModelProto` Wire Schema:** Fixed Protobuf field numbers `2..8` in `OnnxParser` and `OnnxWriter` to match official `onnx.proto3` (`producer_name=2`, `graph=7`, `opset_import=8`).
- **CI Publishing Policy:** Restored strict `exit 1` in `.github/workflows/publish-nuget.yml` when NuGet publishing credentials are absent.

## [1.0.0] - 2026-12-12

### Added
- **Zero-Dependency Protobuf & ONNX Codec:** Added `ProtobufReader`, `ProtobufWriter`, `OnnxParser`, `OnnxWriter`, `OnnxModel`, `OnnxGraph`, `OnnxNode`, `OnnxTensor`, and `OnnxAttribute` with full Float16, BFloat16, and INT8/UINT8 support.
- **Zero-Dependency FlatBuffers & TFLite Runtime:** Added `FlatBuffersReader`, `FlatBuffersWriter`, `TfLiteParser`, `TfLiteWriter`, `TfLiteModel`, and `TfLiteQuantParams` with `"TFL3"` file identifier support.
- **TensorFlow, Keras, and Safetensors Ingestion:** Added `TfGraphDefParser`, `TfGraphDefWriter`, `SafetensorsFile`, `Hdf5Reader`, and `KerasModelLoader` for `.pb`, `.keras` ZIP, `.h5`, and `.safetensors` models.
- **Unified IR & Model Converter:** Added `GlacierGraph`, `GlacierGraphManifest`, and `ModelConverter` to convert `.onnx`, `.tflite`, `.pb`, and `.keras` models into `GlacierGraph` and `.safetensors` packages.
- **INT8/UINT8 Affine Quantized Runtime:** Added `QuantizedKernels` supporting per-tensor and per-channel `QuantizeLinear`, `DequantizeLinear`, `QLinearMatMul`, `QLinearConv`, `QLinearAdd`, `QRelu`, `QRelu6`, `QLeakyRelu`, `QSigmoid`, `QTanh`, `QSoftmax`, `QMaxPool`, and `QAveragePool`.
- **SIMD-Accelerated `GraphSession` Engine:** Added Kahn topological sorting, `ShapeInferenceEngine`, `ConstantFoldingPass`, liveness `BufferPlanner`/`BufferPool`, pluggable `IGraphBackend`, and 40+ SIMD-accelerated operators.
- **CLI Tool (`glacier-convert`):** Added `Glacier.Onnx.Cli` with `convert`, `inspect`, `validate`, and `bench` commands.
