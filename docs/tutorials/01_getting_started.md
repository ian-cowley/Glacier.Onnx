# Tutorial 01: Getting Started with Glacier.Onnx

This tutorial walks through loading a conformance-tested `.onnx` or `.tflite` model in pure C#, compiling a `GraphSession` (`v2.1.0`), running zero-allocation steady-state inference with `ExecutionWorkspace`, optionally offloading subgraphs via `Glacier.Onnx.Gpu` (`Glacier.Gpu 2.1.0`), and exporting weights to `.safetensors`.

## Prerequisites

- [.NET 10 SDK](https://dotnet.microsoft.com/download)

## Step 1: Create a Project and Install Glacier.Onnx

```bash
dotnet new console -n OnnxQuickstart
cd OnnxQuickstart
dotnet add package Glacier.Onnx
# Optional multi-vendor GPU subgraph backend (CUDA, HIP, Vulkan, DirectML, Metal 4):
dotnet add package Glacier.Onnx.Gpu
```

If developing against a local repository clone:

```bash
dotnet add reference ../Glacier.Onnx/src/Glacier.Onnx/Glacier.Onnx.csproj
```

## Step 2: Compile and Run an ONNX Model

`ModelConverter.LoadAuto` reads `.onnx`, `.tflite`, `.pb`, `.keras`, and `.glacier.json` files into canonical NCHW `GlacierGraph` IR. `GraphSession.Compile` runs `GraphOptimizer` (`Conv+BN` folding, operator fusion, `FunctionProto` inlining), folds constant subgraphs, and plans reusable activation buffers:

```csharp
using Glacier.Onnx.Ir;
using Glacier.Onnx.Onnx;
using Glacier.Onnx.Runtime;

OnnxModel model = OnnxParser.ParseFile("mnist-12-int8.onnx");
GlacierGraph graph = ModelConverter.FromOnnx(model);
using GraphSession session = GraphSession.Compile(graph);

float[] pixels = new float[1 * 1 * 28 * 28];
var inputs = new Dictionary<string, RuntimeTensor>
{
    ["Input3"] = RuntimeTensor.FromFloats(pixels, 1, 1, 28, 28)
};

Dictionary<string, RuntimeTensor> outputs = session.Run(inputs);
float[] scores = outputs.Values.First().AsFloats();
Console.WriteLine($"Output length: {scores.Length}, Top class: {Array.IndexOf(scores, scores.Max())}");
```

For zero-allocation steady-state loops (`1.191 us` MLP / `5.914 us` Conv+BN+Relu+GAP+FC, `0 B` allocated), reuse an `ExecutionWorkspace` with `Span` overloads:

```csharp
ExecutionWorkspace workspace = session.CreateWorkspace();
float[] outputScores = new float[10];
session.Run(pixels.AsSpan(), outputScores.AsSpan(), workspace);
```

## Step 3: Quantize Inputs for TFLite and Export Safetensors

When running a quantized `.tflite` model, quantize float inputs using the input node's scale and zero point before calling `session.Run`, or export any loaded graph to `.safetensors` + `.glacier.json`:

```csharp
using Glacier.Onnx.TfLite;

TfLiteModel tflite = TfLiteParser.ParseFile("mobilenet_v1_0.25_128_quant.tflite");
GlacierGraph tfliteGraph = ModelConverter.FromTfLite(tflite);
var inputInfo = tfliteGraph.Inputs[0];

RuntimeTensor qInput = QuantizedKernels.QuantizeLinear(
    RuntimeTensor.FromFloats(new float[1 * 128 * 128 * 3], inputInfo.Shape),
    inputInfo.QuantScales,
    inputInfo.QuantZeroPoints,
    inputInfo.QuantizedAxis,
    inputInfo.DataType);

ModelConverter.ExportSafetensorsPackage(tfliteGraph, "out/mobilenet");
```

You can test bundled conformance fixtures directly by running `dotnet test Glacier.Onnx.slnx -c Release`.

## Next Steps

- Continue to [Tutorial 02: Glacier.Onnx v2.0 Deep Dive](02_v2_deep_dive.md) for `ExecutionWorkspace`, `GraphOptimizer`, Opset 21-23 `GQA`/`RoPE`/`MatMulNBits`, external data confinement, and `Glacier.Onnx.Gpu`.
- Read the [User Manual](../manual.md) for `ExecutionWorkspace`, `RuntimeTensorView`, `GlacierGpuGraphBackend`, and `glacier-convert` CLI usage.
- Inspect [Architecture](../architecture.md) for `GraphOptimizer`, `MemoryMappedTensorStore`, `BufferPlanner`, and AVX-512 / AVX-VNNI kernels.
- Check [Full Benchmark Results](../benchmarks.md) for `v2.0` FP32, INT8, INT4 `MatMulNBits`, and `GQA Attention` timings.
