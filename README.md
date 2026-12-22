![Glacier.Onnx Banner](assets/banner.jpg)

# Glacier.Onnx

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Version](https://img.shields.io/badge/Version-2.1.0-0ea5e9.svg)](CHANGELOG.md)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-0891b2.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Onnx` (`v2.1.0`) is a pure C# model parser, format converter, Opset 21–23 quantized & transformer runtime, and SIMD + multi-GPU execution engine for .NET 10+. When an application needs to execute `.onnx`, `.tflite`, `.pb`, `.keras`, or `.safetensors` models without bundling native `onnxruntime` or `litert` binaries, `ModelConverter` and `GraphSession` handle loading, compile-time graph optimization (`Conv+BN` folding, operator fusion, `FunctionProto` inlining), and zero-allocation steady-state execution in managed Native AOT code.

Hand-rolled `ProtobufReader` and `FlatBuffersReader` codecs parse directly over `ReadOnlySpan<byte>` (with `MemoryMappedTensorStore` external-data support), normalize layouts into `GlacierGraph` IR, cache liveness-planned slots inside `ExecutionWorkspace`, dispatch AVX-512F / AVX-VNNI / AVX2 / ARM64 NEON kernels on CPU, and partition supported subgraphs across real NVIDIA CUDA, AMD ROCm/HIP, Vulkan SPIR-V, hardware DirectML/D3D12, and Apple Silicon Metal 4 (`Apple11` UMA via `MetalKernelExecutor`) devices in `Glacier.Onnx.Gpu`.

![Glacier.Onnx Overview](assets/overview.jpg)

## Quick Start

Install from NuGet:

```bash
dotnet add package Glacier.Onnx
```

Load a model, compile the graph session, run inference, and export weights to `.safetensors`:

```csharp
using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime;

GlacierGraph graph = ModelConverter.LoadAuto("mnist-12-int8.onnx");
GraphSession session = GraphSession.Compile(graph);

var outputs = session.Run(new Dictionary<string, RuntimeTensor>
{
    ["Input3"] = RuntimeTensor.FromFloats(pixels, 1, 1, 28, 28)
});

ModelConverter.ExportSafetensorsPackage(graph, "out/mnist");
```

## Format Support & Conformance Status

| Format / Model | Status | Ground Truth Comparison |
| :--- | :--- | :--- |
| **ONNX `mnist-12.onnx` (FP32)** | **Conformance-Tested** | `maxAbs = 1.49e-6`, `maxRel = 1.25e-4`, Top-1 match (`5`) vs. `onnxruntime` |
| **ONNX `mnist-12-int8.onnx` (INT8/UINT8)** | **Conformance-Tested** | `10/10` exact (`maxAbs = 0`), Top-1 match (`0`) vs. `onnxruntime` |
| **ONNX `squeezenet1.0-12-int8.onnx` (INT8/UINT8)** | **Conformance-Tested** | `maxAbs = 1.79e-7` over 1,000 classes, Top-1 match (`611`) vs. `onnxruntime` |
| **TFLite `mobilenet_v1_0.25_128.tflite` (FP32)** | **Conformance-Tested** | `maxAbs = 2.37e-7`, `maxRel = 2.15e-5`, Top-1 match (`534`) vs. `ai-edge-litert` |
| **TFLite `mobilenet_v1_0.25_128_quant.tflite` (UINT8)** | **Conformance-Tested** | `1000/1001` (`99.90%`) exact, max diff `1 LSB`, Top-1 match (`534`) vs. `ai-edge-litert` |
| **Safetensors (`.safetensors` + `.glacier.json`)** | **Unit-Tested** | Round-trip header alignment and tensor fidelity verified |
| **TensorFlow `.pb` & Keras `.keras`/HDF5** | *Experimental* | Synthetic unit tests only; not yet validated against real exports |

> [!NOTE]
> Conformance-verified operators include `Conv`, `DepthwiseConv`, `MatMul`, `Add`, `Relu`, `MaxPool`, `AveragePool`, `Softmax`, `Reshape`, `Transpose`, `Concat`, `QuantizeLinear`, `DequantizeLinear`, `QLinearMatMul`, `QLinearConv`, `QLinearAdd`, `QLinearGlobalAveragePool`, and `QAveragePool`. Other operators (`ConvTranspose`, `BatchNormalization`, `LayerNormalization`, `Gemm`, `LSTM`, `GRU`, `Resize`, `Gather`, `Slice`, `Pad`, `Split`, `ReduceMean`, `ReduceSum`, `QRelu`/`QSoftmax`) remain experimental.

## Benchmarks (`v2.1.0`)

### CPU SIMD & Quantized Runtime (`AMD Ryzen AI 9 HX 370`, `BenchmarkDotNet v0.15.8` `ShortRun`)

| Workload | `v1.1.0-preview.1` | `v2.1.0` | Allocated (`v2.1.0`) |
| :--- | ---: | ---: | ---: |
| `GraphSession` 3-layer MLP (`64-128-64-10`, Workspace) | `1.687 us` | **`1.191 us`** | **`0 B`** |
| `GraphSession` `Conv2D+BN+Relu+GAP+FC` (`16x16`, Workspace) | `23.725 us` | **`5.914 us`** | **`0 B`** |
| `GraphSession` `Conv2D+BN+Relu+GAP+FC` (`16x16`, Dict) | `23.725 us` | **`5.019 us`** | `544 B` |
| `FP32` SIMD `Gemm` (`128x256x128`) | `246.298 us` | **`96.252 us`** | **`0 B`** |
| `INT8` Per-Channel `QLinearMatMul` (`128x256x128`) | `54.740 us` | `63.007 us` | `16,696 B` |
| `TFLite` INT8 Per-Channel `QLinearConv2D` (`1x16x16x8`) | `29.983 us` | `31.413 us` | `9,882 B` |
| `MatMulNBits` INT4 Blockwise (`1x512x512`, `bs=32`) | — | **`127.912 us`** | `72 B` |
| `GQA Attention` Tiled Online-Softmax (`1x8x2x64x64`) | — | **`365.628 us`** | `197,337 B` |

### Apple Silicon M6 Metal 4 Subgraph Kernels (`MetalKernelExecutor`, `Apple11`, `macOS 27.3`)

| Kernel | Shape | Median Latency | Throughput | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `onnx_gemm` | `512x512x512` | `0.1979 ms` | **`1,356.42 GFLOPS`** | Warm `MetalKernelExecutor` (`simdgroup_matrix`) |
| `onnx_conv2d` | `N=1, C=64->64, 56x56, 3x3` | `0.3331 ms` | **`694.12 GFLOPS`** | Warm `MetalKernelExecutor` (tiled Conv2D) |
| `onnx_attention_sdpa` | `B=1, H=8, S=256, D=64` (causal) | `0.2716 ms` | **`494.27 GFLOPS`** | Warm `MetalKernelExecutor` |
| `onnx_rmsnorm` | `16x4096` | `0.1300 ms` (`130.05 us`) | **`4.157 GB/s`** | Warm `MetalKernelExecutor` |

Reproduce with `dotnet run --project benchmarks/Glacier.Onnx.Benchmarks/Glacier.Onnx.Benchmarks.csproj -c Release -- --filter *`, and see [Full Benchmarks](docs/benchmarks.md).

## Go Deeper

- [Tutorial 01: Getting Started](docs/tutorials/01_getting_started.md) — load an ONNX or TFLite model, compile `GraphSession`, and run inference
- [User Manual & CLI Guide](docs/manual.md) — ONNX/TFLite/Keras loading, quantization, and `glacier-convert` CLI
- [Architecture Specification](docs/architecture.md) — Protobuf/FlatBuffers codecs, `GlacierGraph` IR, liveness `BufferPlanner`, and SIMD kernels
- [Full Benchmark Results](docs/benchmarks.md), [Fixture Inventory](tests/Glacier.Onnx.Tests/Fixtures/README.md), and [Changelog](CHANGELOG.md)

## Part of the Glacier Ecosystem

`Glacier.Onnx` connects portable model graphs and weights with the compute, quantization, and training libraries in the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem):

- [Glacier.Tensor](https://github.com/ian-cowley/Glacier.Tensor) — N-dimensional strided tensors and neural network layers
- [Glacier.Gpu](https://github.com/ian-cowley/Glacier.Gpu) — bare-metal CUDA/HIP/Vulkan/DirectML/D3D12/Metal 4 compute engines backing `Glacier.Onnx.Gpu` (`IGraphSubgraphBackend`)
- [Glacier.Quant](https://github.com/ian-cowley/Glacier.Quant) — `Q4_K_M`, `Q8_0`, `FP8`, and Safetensors quantization pipelines
- [Glacier.Vision](https://github.com/ian-cowley/Glacier.Vision) — SIMD image preprocessing feeding vision classifiers

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))  
Developed with Antigravity (Google DeepMind) and Claude.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
