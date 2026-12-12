# Glacier.Onnx

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)

`Glacier.Onnx` is a pure C# model parser, format converter, INT8/UINT8 quantized runtime, and SIMD execution engine for .NET 10+.

Use it when your .NET application needs to load `.onnx`, `.tflite`, TensorFlow `.pb`, or `.keras` models with zero external dependencies, export weights to `.safetensors`, or run Native AOT inference on CPU or custom `IGraphBackend` delegates.

## Install

```bash
dotnet add package Glacier.Onnx
```

## Quick Start

```csharp
using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime;

// 1. Load any supported format (.onnx, .tflite, .pb, .keras, .glacier.json)
GlacierGraph graph = ModelConverter.LoadAuto("model.onnx");

// 2. Compile with constant folding, shape inference, and buffer reuse
GraphSession session = GraphSession.Compile(graph);

// 3. Run inference
var outputs = session.Run(new Dictionary<string, RuntimeTensor>
{
    ["x"] = RuntimeTensor.FromFloats([1.0f, -0.5f, 2.0f], 1, 3)
});

// 4. Export weights to .safetensors + .glacier.json manifest
ModelConverter.ExportSafetensorsPackage(graph, "out/model");
```

## Architecture Overview

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'darkMode': true }}}%%
flowchart LR
    Formats[".onnx / .tflite / .pb / .keras"] --> Converter["ModelConverter"]
    Converter --> IR["GlacierGraph"]
    IR --> Export[".safetensors + .glacier.json"]
    IR --> Session["GraphSession\n(Fold + Plan + Infer)"]
    Session --> Exec["IGraphBackend / SIMD & INT8"]

    style Formats fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Converter fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style IR fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Export fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Session fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Exec fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
```

## What You Can Do

| Subsystem | Capabilities | Key Types |
| :--- | :--- | :--- |
| **Protobuf & ONNX** | Binary wire codec and `.onnx` parser/writer (Float16, BFloat16, INT8/UINT8). | `ProtobufReader`, `OnnxParser`, `OnnxWriter` |
| **FlatBuffers & TFLite** | Back-to-front `"TFL3"` FlatBuffers codec and `.tflite` model loader. | `FlatBuffersReader`, `TfLiteParser`, `TfLiteWriter` |
| **TF, Keras & Safetensors** | `.pb` `GraphDef`/`SavedModel`, `.keras` ZIP, HDF5 v0-v3, and `.safetensors` I/O. | `TfGraphDefParser`, `KerasModelLoader`, `SafetensorsFile` |
| **Quantized Runtime** | Per-tensor and per-channel INT8/UINT8 `QLinearMatMul`, `QLinearConv`, and activations. | `QuantizedKernels`, `QuantizedOps` |
| **Graph Execution** | Constant folding, Kahn sort, shape inference, buffer reuse, `IGraphBackend`, 40+ ops. | `GraphSession`, `BufferPlanner`, `SimdKernels` |
| **CLI (`glacier-convert`)** | `convert`, `inspect`, `validate`, and `bench` commands for all formats. | `Glacier.Onnx.Cli` |

## Benchmark Highlights

Measured via `BenchmarkDotNet v0.15.8` (`ShortRun`) on AMD Ryzen AI 9 HX 370 (.NET 10.0.15, X64 AVX2/AVX-512):

| Workload | Mean Latency | Allocated |
| :--- | ---: | ---: |
| `GraphSession` 3-layer MLP (`64-128-64-10`) | 2.314 us | 4,824 B |
| `ONNX` Parse + Compile + Exec (3-layer MLP) | 36.167 us | 376,272 B |
| `GraphSession` `Conv2D+BN+Relu+GAP+FC` (`16x16`) | 40.180 us | 80,480 B |
| `FP32` SIMD `Gemm` (`128x256x128`) | 356.987 us | 0 B |
| `TFLite` INT8 Per-Channel `QLinearConv2D` (`1x16x16x8`) | 786.931 us | 10,426 B |

## Documentation

- [Architecture Specification](docs/architecture.md)
- [User Manual & CLI Guide](docs/manual.md)
- [Full Benchmark Results](docs/benchmarks.md)
- [Changelog](CHANGELOG.md)

## License

`Glacier.Onnx` uses the [MIT License](LICENSE).
