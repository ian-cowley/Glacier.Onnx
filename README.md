![Glacier.Onnx Banner](assets/banner.jpg)

# Glacier.Onnx

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Version](https://img.shields.io/badge/Version-1.1.0--preview.1-0ea5e9.svg)](CHANGELOG.md)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-0891b2.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Onnx` (`v1.1.0-preview.1`) is a pure C# model parser, format converter, INT8/UINT8 quantized runtime, and SIMD execution engine for .NET 10+. When your application needs to run conformance-tested `.onnx` or `.tflite` models without bundling native `onnxruntime` or `litert` binaries, `ModelConverter` and `GraphSession` handle loading, optimization, and execution in managed code.

Hand-rolled `ProtobufReader` and `FlatBuffersReader` codecs parse directly over `ReadOnlySpan<byte>`, normalize NHWC layouts into canonical NCHW `GlacierGraph` IR, fold constant subgraphs topologically, reuse activation buffers via `BufferPlanner`, and dispatch AVX-VNNI / AVX2 / ARM64 dot-product kernels or `IGraphBackend` GPU delegates.

![Glacier.Onnx Overview](assets/overview.jpg)

## Quick Start

Install the preview package from NuGet:

```bash
dotnet add package Glacier.Onnx --prerelease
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

## Benchmarks (`v1.1.0-preview.1`)

Measured via `BenchmarkDotNet v0.15.8` (`ShortRun`) on AMD Ryzen AI 9 HX 370 (`.NET 10.0.15`, X64 AVX2/AVX-VNNI):

| Workload | `v1.0.0` (Before) | `v1.1.0-preview.1` (After) | Allocated |
| :--- | ---: | ---: | ---: |
| `GraphSession` 3-layer MLP (`64-128-64-10`) | `2.314 us` | **`1.687 us`** | `4,824 B` |
| `GraphSession` `Conv2D+BN+Relu+GAP+FC` (`16x16`) | `40.180 us` | **`23.725 us`** | `80,480 B` |
| `FP32` SIMD `Gemm` (`128x256x128`) | `356.987 us` | **`246.298 us`** | **`0 B`** |
| `INT8` Per-Channel `QLinearMatMul` (`128x256x128`) | `3,951.995 us` | **`54.740 us`** (`72.2x`) | `16,672 B` |
| `TFLite` INT8 Per-Channel `QLinearConv2D` (`1x16x16x8`) | `786.931 us` | **`29.983 us`** (`26.2x`) | `10,697 B` |

Reproduce with `dotnet run --project benchmarks/Glacier.Onnx.Benchmarks/Glacier.Onnx.Benchmarks.csproj -c Release -- --filter *`, and see [Full Benchmarks](docs/benchmarks.md).

## Go Deeper

- [Tutorial 01: Getting Started](docs/tutorials/01_getting_started.md) — load an ONNX or TFLite model, compile `GraphSession`, and run inference
- [User Manual & CLI Guide](docs/manual.md) — ONNX/TFLite/Keras loading, quantization, and `glacier-convert` CLI
- [Architecture Specification](docs/architecture.md) — Protobuf/FlatBuffers codecs, `GlacierGraph` IR, liveness `BufferPlanner`, and SIMD kernels
- [Full Benchmark Results](docs/benchmarks.md), [Fixture Inventory](tests/Glacier.Onnx.Tests/Fixtures/README.md), and [Changelog](CHANGELOG.md)

## Part of the Glacier Ecosystem

`Glacier.Onnx` connects portable model graphs and weights with the compute, quantization, and training libraries in the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem):

- [Glacier.Tensor](https://github.com/ian-cowley/Glacier.Tensor) — N-dimensional strided tensors and neural network layers
- [Glacier.Gpu](https://github.com/ian-cowley/Glacier.Gpu) — bare-metal CUDA/Vulkan/D3D12 execution backends for `IGraphBackend`
- [Glacier.Quant](https://github.com/ian-cowley/Glacier.Quant) — `Q4_K_M`, `Q8_0`, `FP8`, and Safetensors quantization pipelines
- [Glacier.Vision](https://github.com/ian-cowley/Glacier.Vision) — SIMD image preprocessing feeding vision classifiers

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))  
Developed with Antigravity (Google DeepMind) and Claude.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
