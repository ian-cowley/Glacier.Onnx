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

/// <summary>
/// Target device kind reported by an <see cref="IGraphSubgraphBackend"/>.
/// </summary>
public enum GpuBackendDeviceKind
{
    Unknown = 0,
    NvidiaCuda = 1,
    AmdHip = 2,
    Vulkan = 3,
    DirectMl = 4,
    AppleMetal = 5
}

/// <summary>
/// Contiguous subgraph partition offloaded to an <see cref="IGraphSubgraphBackend"/>
/// so consecutive operators run device-resident without PCIe host round-trips.
/// </summary>
public sealed class GraphPartition
{
    public required int PartitionId { get; init; }
    public required List<GlacierNode> Nodes { get; init; }
    public required List<string> InputNames { get; init; }
    public required List<string> OutputNames { get; init; }
}

/// <summary>
/// Context passed when compiling an offloaded <see cref="GraphPartition"/>.
/// </summary>
public sealed class SubgraphCompileContext
{
    public required GlacierGraph Graph { get; init; }
    public required IReadOnlyDictionary<string, long[]> InferredShapes { get; init; }
    public required IReadOnlyDictionary<string, RuntimeTensor> Initializers { get; init; }
}

/// <summary>
/// Opaque compiled device subgraph handle owned by an <see cref="IGraphSubgraphBackend"/>.
/// </summary>
public interface ICompiledSubgraph : IDisposable
{
    int PartitionId { get; }
    string BackendName { get; }
    GpuBackendDeviceKind DeviceKind { get; }
    bool IsDeviceResident { get; }
}

/// <summary>
/// Subgraph-partitioned accelerator backend interface implemented by <c>Glacier.Onnx.Gpu</c>
/// while keeping core <c>Glacier.Onnx</c> free of external GPU dependencies.
/// </summary>
public interface IGraphSubgraphBackend : IGraphBackend
{
    GpuBackendDeviceKind DeviceKind { get; }
    bool IsHardwareAvailable { get; }
    string DeviceName { get; }

    IReadOnlyList<GraphPartition> Partition(
        GlacierGraph graph,
        IReadOnlyList<GlacierNode> topologicalOrder,
        IReadOnlyDictionary<string, long[]> inferredShapes);

    ICompiledSubgraph CompileSubgraph(GraphPartition partition, SubgraphCompileContext context);

    void ExecuteSubgraph(
        ICompiledSubgraph compiled,
        ReadOnlySpan<RuntimeTensorView> inputs,
        Span<RuntimeTensor> outputs);
}
