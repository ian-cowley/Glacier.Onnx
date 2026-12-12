using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime;

public sealed class GraphExecutionContext
{
    public required GlacierGraph Graph { get; init; }
    public required IReadOnlyDictionary<string, long[]> InferredShapes { get; init; }
    public BufferPool? Pool { get; init; }
}

/// <summary>
/// Pluggable execution backend delegate interface allowing external accelerators (GPU, Metal, NPU, custom SIMD)
/// to intercept and execute individual <see cref="GlacierNode"/> operations.
/// </summary>
public interface IGraphBackend
{
    string Name { get; }
    bool CanExecute(GlacierNode node);
    bool TryExecute(
        GlacierNode node,
        IReadOnlyList<RuntimeTensor?> inputs,
        RuntimeTensor?[] outputs,
        GraphExecutionContext context);
}
