# Glacier.Onnx

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Version](https://img.shields.io/badge/Version-1.1.0--preview.1-0ea5e9.svg)](CHANGELOG.md)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)

`Glacier.Onnx` (`v1.1.0-preview.1`) is a pure C# model parser, format converter, INT8/UINT8 quantized runtime, and SIMD execution engine for .NET 10+.

Use it when your .NET application needs to load conformance-tested `.onnx` or `.tflite` models with zero external dependencies, pack weights into `.safetensors`, or run Native AOT inference on CPU or `IGraphBackend` delegates.

## Install

```bash
dotnet add package Glacier.Onnx --prerelease
```

## Quick Start

```csharp
using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime;

// 1. Load a conformance-tested .onnx or .tflite model
GlacierGraph graph = ModelConverter.LoadAuto("mnist-12-int8.onnx");

// 2. Compile with constant folding, shape inference, and buffer reuse
GraphSession session = GraphSession.Compile(graph);

// 3. Run inference
var outputs = session.Run(new Dictionary<string, RuntimeTensor>
{
    ["Input3"] = RuntimeTensor.FromFloats(pixels, 1, 1, 28, 28)
});

// 4. Export weights to .safetensors + .glacier.json manifest
ModelConverter.ExportSafetensorsPackage(graph, "out/mnist");
```

## Format Support & Conformance Status

| Format / Model | Status | Ground Truth Comparison |
| :--- | :--- | :--- |
| **ONNX `mnist-12.onnx` (FP32)** | **Conformance-Tested** | `maxAbs = 1.49e-6`, `maxRel = 1.25e-4`, Top-1 match (`5`) vs. `onnxruntime` |
| **ONNX `mnist-12-int8.onnx` (INT8/UINT8)** | **Conformance-Tested** | `10/10` exact (`maxAbs = 0`), Top-1 match (`0`) vs. `onnxruntime` |
| **ONNX `squeezenet1.0-12-int8.onnx` (INT8/UINT8)** | **Conformance-Tested** | `maxAbs = 1.79e-7` over 1,000 softmax classes, Top-1 match (`611`) vs. `onnxruntime` |
| **TFLite `mobilenet_v1_0.25_128.tflite` (FP32)** | **Conformance-Tested** | `maxAbs = 2.37e-7`, `maxRel = 2.15e-5`, Top-1 match (`534`) vs. `ai-edge-litert` |
| **TFLite `mobilenet_v1_0.25_128_quant.tflite` (UINT8)** | **Conformance-Tested** | `1000/1001` (`99.90%`) exact, max diff `1 LSB`, Top-1 match (`534`) vs. `ai-edge-litert` |
| **Safetensors (`.safetensors` + `.glacier.json`)** | **Unit-Tested** | Round-trip header alignment and tensor fidelity verified |
| **TensorFlow `.pb` (`GraphDef`/`SavedModel`)** | *Experimental* | Not yet validated against real exports (synthetic unit tests only) |
| **Keras `.keras` ZIP & HDF5 (`Hdf5Reader`)** | *Experimental* | Not yet validated against real exports (synthetic unit tests only) |

> [!NOTE]
> Conformance-verified operators include `Conv`, `DepthwiseConv`, `MatMul`, `Add`, `Relu`, `MaxPool`, `AveragePool`, `Softmax`, `Reshape`, `Transpose`, `Concat`, `QuantizeLinear`, `DequantizeLinear`, `QLinearMatMul`, `QLinearConv`, `QLinearAdd`, `QLinearGlobalAveragePool`, and `QAveragePool`.
> Unvalidated operators (`ConvTranspose`, `BatchNormalization`, `LayerNormalization`, `Gemm`, `LSTM`, `GRU`, `Resize`, `Gather`, `Slice`, `Pad`, `Split`, `ReduceMean`, `ReduceSum`, `QRelu`/`QSoftmax`) are **experimental — not yet validated against real exports**.

## Architecture Overview

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'darkMode': true }}}%%
flowchart LR
    Formats[".onnx / .tflite / .pb* / .keras*"] --> Converter["ModelConverter"]
    Converter --> IR["GlacierGraph"]
    IR --> Export[".safetensors + .glacier.json"]
    IR --> Session["GraphSession\n(Fold + Plan + Infer)"]
    Session --> Exec["IGraphBackend / AVX-VNNI & SIMD"]

    style Formats fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Converter fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style IR fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Export fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Session fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Exec fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
```

## Benchmark Highlights (`v1.1.0-preview.1`)

Measured via `BenchmarkDotNet v0.15.8` (`ShortRun`) on AMD Ryzen AI 9 HX 370 (.NET 10.0.15, X64 AVX2/AVX-VNNI):

| Workload | `v1.0.0` (Before) | `v1.1.0-preview.1` (After) | Allocated |
| :--- | ---: | ---: | ---: |
| `GraphSession` 3-layer MLP (`64-128-64-10`) | 2.314 us | **1.687 us** | 4,824 B |
| `ONNX` Parse + Compile + Exec (3-layer MLP) | 36.167 us | **30.413 us** | 376,272 B |
| `GraphSession` `Conv2D+BN+Relu+GAP+FC` (`16x16`) | 40.180 us | **23.725 us** | 80,480 B |
| `FP32` SIMD `Gemm` (`128x256x128`) | 356.987 us | **246.298 us** | 0 B |
| `INT8` Per-Channel `QLinearMatMul` (`128x256x128`) | 3,951.995 us | **54.740 us** (`72.2x`) | 16,672 B |
| `FP32` `Conv2D` (`1x8x16x16 -> 16x3x3`) | 56.566 us | **30.247 us** | 69,936 B |
| `TFLite` INT8 Per-Channel `QLinearConv2D` (`1x16x16x8`) | 786.931 us | **29.983 us** (`26.2x`) | 10,697 B |

## Documentation

- [Architecture Specification](docs/architecture.md)
- [User Manual & CLI Guide](docs/manual.md)
- [Full Benchmark Results](docs/benchmarks.md)
- [Fixture Inventory & Checksums](tests/Glacier.Onnx.Tests/Fixtures/README.md)
- [Changelog](CHANGELOG.md)

## License

`Glacier.Onnx` uses the [MIT License](LICENSE).
