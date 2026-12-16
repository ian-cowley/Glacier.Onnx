# Tutorial 02: Glacier.Onnx v2.0 Deep Dive

This tutorial covers four `v2.0` features in `Glacier.Onnx`: compiling fused graphs, running zero-allocation steady-state loops, executing Opset 21-23 transformer and quantized kernels, and wiring `Glacier.Onnx.Gpu` without silent fallbacks.

```mermaid
flowchart LR
    Model["ONNX / TFLite / Safetensors"] --> Opt["GraphOptimizer"]
    Opt --> Plan["BufferPlanner + ShapeInference"]
    Plan --> Session["GraphSession"]
    Session --> Cpu["ExecutionWorkspace (0 B loop)"]
    Session --> Gpu["GlacierGpuGraphBackend (CUDA / HIP / Vulkan / DirectML)"]
    style Model fill:#181a20,stroke:#06b6d4,color:#e2e8f0
    style Opt fill:#181a20,stroke:#06b6d4,color:#e2e8f0
    style Plan fill:#181a20,stroke:#06b6d4,color:#e2e8f0
    style Session fill:#0f1014,stroke:#06b6d4,color:#e2e8f0
    style Cpu fill:#181a20,stroke:#06b6d4,color:#e2e8f0
    style Gpu fill:#181a20,stroke:#06b6d4,color:#e2e8f0
```

## 1. Zero-Allocation Steady-State Execution

Calling `session.Run(Dictionary<string, RuntimeTensor>)` allocates a result dictionary and output tensors on every call. That is fine for one-off CLI runs, and mildly tragic inside a 60 Hz frame loop.

Create one `ExecutionWorkspace` per worker thread and pass `Span<float>` or `NamedTensorView` buffers:

```csharp
using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime;

using var session = GraphSession.Compile(graph);
ExecutionWorkspace workspace = session.CreateWorkspace();

float[] input = new float[1 * 2 * 6 * 6];
float[] output = new float[4];

// Warm up JIT and internal slot bindings once.
session.Run(input.AsSpan(), output.AsSpan(), workspace);

// Steady-state calls allocate 0 B on the managed heap.
for (int step = 0; step < 100; step++)
{
    session.Run(input.AsSpan(), output.AsSpan(), workspace);
}
```

For multi-input or multi-output graphs, wrap pinned or stack-friendly memory in `RuntimeTensorView` and `NamedTensorView`. `ExecutionWorkspace` is not thread-safe across concurrent calls on the same instance, so give each thread its own workspace while sharing the compiled `GraphSession`.

## 2. GraphOptimizer Fusions and Parity Checks

`GraphSession.Compile` runs `GraphOptimizer.Optimize` followed by `ConstantFoldingPass.Run`. Five passes run by default via `GraphSessionOptions`:

| Pass | Option Flag | Effect |
| :--- | :--- | :--- |
| `FunctionProto` inlining | `EnableFunctionInlining` | Expands decomposed custom ops |
| `Conv + BatchNormalization` folding | `EnableBatchNormFolding` | Folds BN scale/mean/var into conv weights |
| Inverse `Transpose` cancellation | `EnableTransposeElimination` | Drops back-to-back canceling permutations |
| Operator fusion | `EnableOperatorFusion` | Fuses `Conv+Act`, `Gemm+Act`, `MatMul+Add` |
| Identity QDQ pruning | `EnableOperatorFusion` | Removes no-op `DequantizeLinear -> QuantizeLinear` |

If an optimized model diverges from a reference baseline, disable flags in `GraphSessionOptions` to isolate the pass instead of guessing.

## 3. Opset 21-23 Transformer and Block-Quantized Kernels

`TransformerOps` and `BlockQuantizedOps` expose Opset 21-23 kernels both through `GraphSession` nodes and directly as static methods. `Attention` and `GroupQueryAttention` concatenate `past_key`/`past_value` with new tokens into `present_k`/`present_v` and score tiles via online softmax without materializing an $O(S^2)$ matrix.

```csharp
using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime;
using Glacier.Onnx.Runtime.Operators;

// RMSNormalization over the trailing axis
RuntimeTensor normed = TransformerOps.RMSNormalization(
    RuntimeTensor.FromFloats([3f, 4f, 0f, 5f], 2, 2),
    RuntimeTensor.FromFloats([1f, 2f], 2),
    axis: -1,
    epsilon: 1e-5f);

// 4-bit blockwise weight-only GEMM (INT4 default zero-point = 8)
byte[] packedWeights = new byte[2 * 8];
RuntimeTensor mm4 = BlockQuantizedOps.MatMulNBits(
    RuntimeTensor.FromFloats([1f, 2f, 3f, 4f], 1, 4),
    new RuntimeTensor(GlacierDataType.UInt8, [2, 1, 8]) { ByteData = packedWeights },
    RuntimeTensor.FromFloats([0.5f, 1.0f], 2, 1),
    zeroPoints: null,
    kDim: 4,
    nDim: 2,
    bits: 4,
    blockSize: 16);
```

Common pitfall: `MatMulNBits` packs two 4-bit nibbles per byte along `K` (`blocksPerCol * ((blockSize * bits + 7) / 8)`). When passing explicit `zeroPoints` for UINT4 weights, check whether the tensor stores one byte per block (`[N, blocksPerCol]`) or packed nibbles (`[N, ceil(blocksPerCol / 2)]`).

## 4. Safe External Data Loading

Large `.onnx` models keep weights in sibling `.onnx_data` files mapped by `MemoryMappedTensorStore`. Untrusted model manifests occasionally try `../` escapes, which is a quick way to accidentally map the wrong file on disk.

`ModelConverter.FromOnnx(model, modelDirectory)` resolves external locations through `MemoryMappedTensorStore.ResolveConfinedPath`. Rooted paths and parent-directory escapes throw `InvalidDataException` before opening any file handle.

## 5. Honest GPU Offload with `Glacier.Onnx.Gpu`

Attach `GlacierGpuGraphBackend` to offload supported subgraphs (`Conv`, `Gemm`, `MatMul`, `RMSNormalization`, `MatMulNBits`, `Attention`/`GQA`) onto CUDA, HIP, Vulkan, or hardware DirectML:

```csharp
using Glacier.Onnx.Gpu;
using Glacier.Onnx.Runtime;

using var backend = new GlacierGpuGraphBackend(GpuBackendPreference.Auto);
using var gpuSession = GraphSession.Compile(graph, backend);
```

Explicit preferences refuse to spoof CPU execution. Asking for `GpuBackendPreference.Metal` on Linux or Windows, or passing a disposed `GlacierGpuGraphBackend` to `GraphSession.Compile`, throws `PlatformNotSupportedException`. Putting a racing stripe on a CPU thread does not make it a GPU.

## Next Steps

- Inspect [V2DeepUnitAndBoundaryTests.cs](../../tests/Glacier.Onnx.Tests/V2DeepUnitAndBoundaryTests.cs) for runnable Opset 21-23, detection (`TopK`, `NonMaxSuppression`, `GridSample`, `ScatterND`, `Einsum`), and zero-allocation checks.
- Read [Benchmarks](../benchmarks.md) for measured FP32, INT8, and INT4 timings.
