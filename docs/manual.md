# Glacier.Onnx User Manual

## 1. Prerequisites

- Install the .NET 10 SDK.
- Reference `Glacier.Onnx` (`2.1.0`), `Glacier.Onnx.Gpu` (`2.1.0`, backed by `Glacier.Gpu 2.1.0`), or build `Glacier.Onnx.Cli` (`glacier-convert`).

## 2. Parse and Execute an ONNX Model

### Dictionary API

```csharp
using Glacier.Onnx.Ir;
using Glacier.Onnx.Onnx;
using Glacier.Onnx.Runtime;

OnnxModel model = OnnxParser.ParseFile("mlp.onnx");
GlacierGraph graph = ModelConverter.FromOnnx(model);
GraphSession session = GraphSession.Compile(graph);

var inputs = new Dictionary<string, RuntimeTensor>
{
    ["x"] = RuntimeTensor.FromFloats([1.0f, -0.5f, 2.0f], 1, 3)
};

Dictionary<string, RuntimeTensor> outputs = session.Run(inputs);
float[] probs = outputs["probs"].AsFloats();
```

### Zero-Allocation Steady-State `ExecutionWorkspace` API

For low-latency loops (`1.191 us` MLP, `5.914 us` Conv+BN+Relu+GAP+FC, `0 B` allocated), reuse an `ExecutionWorkspace` with `Span` or `NamedTensorView` overloads:

```csharp
ExecutionWorkspace workspace = session.CreateWorkspace();

// Single-input / single-output float span overload:
session.Run(inputSpan, outputSpan, workspace);

// Multi-tensor zero-copy view overload:
ReadOnlySpan<NamedTensorView> inViews = [new("x", RuntimeTensorView.FromFloats(inputMem, [1, 3]))];
Span<NamedTensorView> outViews = [new("probs", RuntimeTensorView.FromFloats(outputMem, [1, 10]))];
session.Run(inViews, outViews, workspace);
```

## 3. Load and Execute a Quantized `.tflite` Model

1. Parse the `.tflite` FlatBuffer payload with `TfLiteParser.ParseFile`.
2. Convert the model with `ModelConverter.FromTfLite`.
3. Compile the graph with `GraphSession.Compile`.
4. Quantize input floats with `QuantizedKernels.QuantizeLinear` before calling `session.Run`.

```csharp
using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime;
using Glacier.Onnx.TfLite;

TfLiteModel tflite = TfLiteParser.ParseFile("mobilenet_int8.tflite");
GlacierGraph graph = ModelConverter.FromTfLite(tflite);
GraphSession session = GraphSession.Compile(graph);

var inputInfo = graph.Inputs[0];
RuntimeTensor qInput = QuantizedKernels.QuantizeLinear(
    RuntimeTensor.FromFloats(pixels, inputInfo.Shape),
    inputInfo.QuantScales,
    inputInfo.QuantZeroPoints,
    inputInfo.QuantizedAxis,
    inputInfo.DataType);

var result = session.Run(new Dictionary<string, RuntimeTensor>
{
    [inputInfo.Name] = qInput
});
```

## 4. Convert TensorFlow `.pb`, Keras `.keras`, or External-Data Models

`ModelConverter.LoadAuto` detects `.onnx`, `.tflite`, `.pb`, `.keras`, and `.glacier.json` files by extension, and uses `MemoryMappedTensorStore` (with directory-confinement validation) for `.onnx_data` and large `.safetensors` weights:

```csharp
using Glacier.Onnx.Ir;

GlacierGraph graph = ModelConverter.LoadAuto("model.keras");
var (safetensorsPath, manifestPath) = ModelConverter.ExportSafetensorsPackage(graph, "out/model");
```

## 5. Hardware GPU Execution (`Glacier.Onnx.Gpu` & `Glacier.Gpu 2.1.0`)

Attach `GlacierGpuGraphBackend` when compiling a `GraphSession` to partition and execute supported subgraphs on NVIDIA CUDA, AMD ROCm/HIP, Vulkan SPIR-V, hardware DirectML/D3D12, or Apple Silicon Metal 4 (`MetalKernelExecutor`):

```csharp
using Glacier.Onnx.Gpu;
using Glacier.Onnx.Runtime;

using var gpuBackend = new GlacierGpuGraphBackend(GpuBackendPreference.Auto);
using var session = GraphSession.Compile(graph, gpuBackend);
```

If an explicit `GpuBackendPreference` (`Cuda`, `Hip`, `Vulkan`, `DirectMl`, `Metal`) is unavailable on the host, `GlacierGpuGraphBackend` throws `PlatformNotSupportedException` rather than silently falling back to CPU.

You can also implement `IGraphBackend` directly for custom per-node delegates:

```csharp
using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime;

public sealed class CustomBackend : IGraphBackend
{
    public string Name => "CustomAccelerator";
    public bool CanExecute(GlacierNode node) => node.OpType == GlacierOpType.MatMul;

    public bool TryExecute(
        GlacierNode node,
        IReadOnlyList<RuntimeTensor?> inputs,
        RuntimeTensor?[] outputs,
        GraphExecutionContext context) => false;
}
```

## 6. Use the `glacier-convert` CLI

| Command | Purpose | Example |
| :--- | :--- | :--- |
| `convert` | Export model to `.safetensors` + `.glacier.json` or `.onnx`. | `glacier-convert convert model.tflite --output out/model --format safetensors` |
| `inspect` | Print model inputs, outputs, parameters, and op counts. | `glacier-convert inspect model.onnx` |
| `validate` | Run `GraphOptimizer`, constant folding, shape inference, and buffer planning. | `glacier-convert validate model.keras` |
| `bench` | Measure average inference latency over synthetic inputs. | `glacier-convert bench model.onnx --runs 50` |

## 7. Conformance Status and Supported Operators

### Conformance-Verified Models and Formats

`RealModelConformanceTests` validates the following formats and operators against `onnxruntime` and `ai-edge-litert` golden binaries:

- **ONNX (`.onnx`):** `mnist-12.onnx` (FP32), `mnist-12-int8.onnx` (INT8/UINT8), and `squeezenet1.0-12-int8.onnx` (INT8/UINT8).
- **TFLite (`.tflite`):** `mobilenet_v1_0.25_128.tflite` (FP32) and `mobilenet_v1_0.25_128_quant.tflite` (UINT8).
- **Safetensors (`.safetensors`):** Round-trip header and raw tensor serialization verified against synthetic fixtures.

### Experimental Formats and Operators

The following formats and operators pass synthetic unit tests and are **experimental — not yet validated against real exports**:

- **Formats:** TensorFlow `.pb` (`GraphDef` and `SavedModel`) and `.keras` ZIP / HDF5 (`Hdf5Reader`).
- **Operators:** `ConvTranspose`, `BatchNormalization`, `LayerNormalization`, `GroupNormalization`, `InstanceNormalization`, `Gemm`, `LSTM`, `GRU`, `Resize`, `Gather`, `Slice`, `Pad`, `Split`, `ReduceMean`, `ReduceSum`, `ReduceMax`, `ArgMax`, `QRelu`, `QRelu6`, `QLeakyRelu`, `QSigmoid`, `QTanh`, `QSoftmax`, `QMaxPool`, and `QAveragePool`.

### Complete Operator Catalog

- **Linear, Convolution & Fused Ops:** `MatMul`, `Gemm`, `Conv`, `DepthwiseConv`, `ConvTranspose`, `MatMulNBits` (INT4/UINT4 blockwise), plus `GraphOptimizer` fused ops (`FusedConvRelu`, `FusedConvRelu6`, `FusedConvSilu`, `FusedGemmRelu`, `FusedGemmGelu`, `FusedMatMulAdd`).
- **Transformer & Opset 21–23 Ops:** `Attention`, `GroupQueryAttention` (with KV-cache), `MultiHeadAttention`, `RotaryEmbedding`, `RMSNormalization`, `TopK`, `NonMaxSuppression`, `Where`/comparison/boolean ops, `ScatterND`/`GatherND`, `GridSample`, `RoiAlign`, `CumSum`, `Trilu`, and `Einsum`.
- **Pooling & Normalization:** `MaxPool`, `AveragePool`, `GlobalAveragePool`, `GlobalMaxPool`, `BatchNormalization`, `LayerNormalization`, `GroupNormalization`, `InstanceNormalization`.
- **Elementwise & Activations:** `Add`, `Sub`, `Mul`, `Div`, `Pow`, `Maximum`, `Minimum`, `Neg`, `Abs`, `Sqrt`, `Exp`, `Log`, `Erf`, `Relu`, `Relu6`, `LeakyRelu`, `Gelu`, `Sigmoid`, `Tanh`, `Silu`, `HardSwish`, `Softmax`, `Clip`.
- **Tensor Manipulation & Reductions:** `Reshape`, `Transpose`, `Concat`, `Split`, `Gather`, `Slice`, `Pad`, `Flatten`, `Squeeze`, `Unsqueeze`, `Cast`, `Shape`, `Expand`, `ReduceMean`, `ReduceSum`, `ReduceMax`, `ArgMax`.
- **Recurrent & Spatial:** `LSTM`, `GRU`, `Resize`.
- **Quantized & Low-Precision:** `QuantizeLinear`, `DequantizeLinear` (including blockwise), `QLinearMatMul`, `QLinearConv`, `QLinearAdd`, `QLinearGlobalAveragePool`, `QAveragePool`, `QRelu`/`QRelu6`/`QLeakyRelu`/`QSigmoid`/`QTanh`/`QSoftmax`/`QMaxPool`, and native storage for `Float16`, `BFloat16`, `Float8E4M3FN`/`E5M2`, `Int4`, and `UInt4`.
