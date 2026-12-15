using System.Collections.Concurrent;
using System.Text;
using Glacier.Onnx.Ir;
using Glacier.Onnx.Onnx;
using Glacier.Onnx.Runtime.Operators;

namespace Glacier.Onnx.Runtime;

/// <summary>
/// Compiled execution session for ONNX, TFLite, and Safetensors graphs.
/// Supports compile-time graph optimizations, zero-allocation steady-state execution via
/// <see cref="ExecutionWorkspace"/>, multi-dtype FP16/BF16/INT8/INT4 storage, Opset 21-23 kernels,
/// dynamic shape specialization, and hardware subgraph partitioning via <see cref="IGraphSubgraphBackend"/>.
/// </summary>
public sealed class GraphSession : IDisposable
{
    private readonly GlacierGraph _compiledGraph;
    private readonly ExecutionPlan _plan;
    private readonly Dictionary<string, RuntimeTensor> _initializers;
    private readonly Dictionary<int, PreparedQuantizedWeight> _preparedQuantWeights;
    private readonly Dictionary<int, PreparedFloatMatrix> _preparedFloatWeights;
    private readonly IGraphBackend? _backend;
    private readonly IGraphSubgraphBackend? _subgraphBackend;
    private readonly Dictionary<string, long[]> _inferredShapes;
    private readonly GraphSessionOptions _options;
    private readonly ExecutionWorkspace _defaultWorkspace;
    private readonly object _defaultRunLock = new();
    private readonly ConcurrentDictionary<string, DynamicShapeState> _shapeCache = new(StringComparer.Ordinal);
    private readonly List<SubgraphScheduleItem>? _subgraphSchedule;
    private readonly List<ICompiledSubgraph> _compiledSubgraphs = [];
    private bool _disposed;

    public GlacierGraph Graph => _compiledGraph;
    public ExecutionPlan Plan => _plan;
    public IReadOnlyDictionary<string, long[]> InferredShapes => _inferredShapes;
    public GraphSessionOptions Options => _options;
    public int AllocatedPoolSlots => _defaultWorkspace.Pool.AllocatedSlots;
    public int OptimizationCount { get; }
    public int FoldedNodeCount { get; }
    public IReadOnlyList<GlacierNode> ExecutionOrder => _plan.TopologicalOrder;
    public int TotalBufferSlots => _plan.TotalBufferSlots;
    public int PeakLiveBuffers => _plan.PeakLiveBuffers;
    public long EstimatedWeightBytes { get; }
    public int CompiledSubgraphCount => _compiledSubgraphs.Count;

    private sealed class DynamicShapeState
    {
        public required ExecutionPlan Plan { get; init; }
        public required Dictionary<string, long[]> Shapes { get; init; }
        public required ExecutionWorkspace Workspace { get; init; }
        public readonly object RunLock = new();
    }

    private readonly struct SubgraphScheduleItem
    {
        public readonly int SingleStepIndex;
        public readonly GraphPartition? Partition;
        public readonly ICompiledSubgraph? Compiled;
        public readonly int[] PartitionInputSlots;
        public readonly int[] PartitionOutputSlots;
        public readonly GlacierDataType[] PartitionOutputTypes;

        public SubgraphScheduleItem(int stepIndex)
        {
            SingleStepIndex = stepIndex;
            Partition = null;
            Compiled = null;
            PartitionInputSlots = [];
            PartitionOutputSlots = [];
            PartitionOutputTypes = [];
        }

        public SubgraphScheduleItem(
            GraphPartition partition,
            ICompiledSubgraph compiled,
            int[] inSlots,
            int[] outSlots,
            GlacierDataType[] outTypes)
        {
            SingleStepIndex = -1;
            Partition = partition;
            Compiled = compiled;
            PartitionInputSlots = inSlots;
            PartitionOutputSlots = outSlots;
            PartitionOutputTypes = outTypes;
        }
    }

    private GraphSession(
        GlacierGraph compiledGraph,
        ExecutionPlan plan,
        Dictionary<string, RuntimeTensor> initializers,
        Dictionary<int, PreparedQuantizedWeight> preparedQuantWeights,
        Dictionary<int, PreparedFloatMatrix> preparedFloatWeights,
        IGraphBackend? backend,
        Dictionary<string, long[]> inferredShapes,
        GraphSessionOptions options,
        int optimizationCount,
        int foldedNodeCount,
        long estimatedWeightBytes)
    {
        _compiledGraph = compiledGraph;
        _plan = plan;
        _initializers = initializers;
        _preparedQuantWeights = preparedQuantWeights;
        _preparedFloatWeights = preparedFloatWeights;
        _backend = backend;
        _subgraphBackend = backend as IGraphSubgraphBackend;
        _inferredShapes = inferredShapes;
        _options = options;
        OptimizationCount = optimizationCount;
        FoldedNodeCount = foldedNodeCount;
        EstimatedWeightBytes = estimatedWeightBytes;
        _defaultWorkspace = new ExecutionWorkspace(plan, initializers);

        if (_subgraphBackend is not null)
        {
            if (!_subgraphBackend.IsHardwareAvailable)
            {
                throw new PlatformNotSupportedException(
                    $"GPU subgraph backend '{_subgraphBackend.Name}' hardware is unavailable on this host.");
            }
            _subgraphSchedule = BuildSubgraphSchedule(
                _compiledGraph, _plan, _inferredShapes, _initializers, _subgraphBackend, _compiledSubgraphs);
        }
    }

    public static GraphSession Compile(
        GlacierGraph graph,
        IGraphBackend? backend = null,
        bool enableConstantFolding = true)
    {
        return Compile(graph, new GraphSessionOptions { EnableConstantFolding = enableConstantFolding }, backend);
    }

    public static GraphSession Compile(
        GlacierGraph graph,
        GraphSessionOptions? options,
        IGraphBackend? backend = null)
    {
        options ??= new GraphSessionOptions();

        GlacierGraph working = GraphOptimizer.Optimize(graph, options, out int optCount);
        int foldCount = 0;
        if (options.EnableConstantFolding)
        {
            var (folded, foldedCount) = ConstantFoldingPass.Run(working);
            working = folded;
            foldCount = foldedCount;
            optCount += foldedCount;
        }

        var plan = BufferPlanner.Plan(working);
        var inferredShapes = ShapeInferenceEngine.InferShapes(working, plan.TopologicalOrder);
        var initializers = new Dictionary<string, RuntimeTensor>(StringComparer.Ordinal);
        long weightBytes = 0;
        foreach (var kvp in working.Initializers)
        {
            initializers[kvp.Key] = RuntimeTensor.FromGlacierTensor(kvp.Value);
            weightBytes += kvp.Value.DataType.ComputeStorageBytes(kvp.Value.ElementCount);
        }

        var (prepQuant, prepFloat) = BuildPreparedWeights(plan, initializers);

        return new GraphSession(
            working,
            plan,
            initializers,
            prepQuant,
            prepFloat,
            backend,
            inferredShapes,
            options,
            optCount,
            foldCount,
            weightBytes);
    }

    public ExecutionWorkspace CreateWorkspace()
        => new(_plan, _initializers);

    private static (Dictionary<int, PreparedQuantizedWeight>, Dictionary<int, PreparedFloatMatrix>) BuildPreparedWeights(
        ExecutionPlan plan,
        Dictionary<string, RuntimeTensor> initializers)
    {
        var quantDict = new Dictionary<int, PreparedQuantizedWeight>();
        var floatDict = new Dictionary<int, PreparedFloatMatrix>();

        for (int step = 0; step < plan.TopologicalOrder.Count; step++)
        {
            var node = plan.TopologicalOrder[step];
            if (node.OpType == GlacierOpType.QLinearMatMul)
            {
                bool has8 = node.Inputs.Count >= 8;
                string wName = has8 ? node.Inputs[3] : (node.Inputs.Count > 1 ? node.Inputs[1] : string.Empty);
                if (!string.IsNullOrEmpty(wName) && initializers.TryGetValue(wName, out var w) && w.Shape.Length == 2)
                {
                    bool transB = node.GetInt("transB", 0) != 0;
                    float[] bScales = w.QuantScales.Length > 0 ? w.QuantScales : [1f];
                    long[] bZps = w.QuantZeroPoints.Length > 0 ? w.QuantZeroPoints : [0L];
                    if (has8 && initializers.TryGetValue(node.Inputs[4], out var bsT)) bScales = bsT.AsFloats();
                    if (has8 && initializers.TryGetValue(node.Inputs[5], out var bzT)) bZps = bzT.AsInt64s();
                    else if (!has8 && node.Attributes.ContainsKey("b_scales")) bScales = node.GetFloats("b_scales");
                    else if (!has8 && node.Attributes.ContainsKey("b_zero_points")) bZps = node.GetInts("b_zero_points");

                    quantDict[step] = PreparedQuantizedWeight.PrepareForMatMul(w, bScales, bZps, transB);
                }
            }
            else if (node.OpType == GlacierOpType.QLinearConv)
            {
                bool has8 = node.Inputs.Count >= 8 && node.Inputs.Count > 3;
                string wName = has8 ? node.Inputs[3] : (node.Inputs.Count > 1 ? node.Inputs[1] : string.Empty);
                if (!string.IsNullOrEmpty(wName) && initializers.TryGetValue(wName, out var w) && w.Shape.Length == 4)
                {
                    float[] wScales = w.QuantScales.Length > 0 ? w.QuantScales : [1f];
                    long[] wZps = w.QuantZeroPoints.Length > 0 ? w.QuantZeroPoints : [0L];
                    if (has8 && initializers.TryGetValue(node.Inputs[4], out var wsT)) wScales = wsT.AsFloats();
                    if (has8 && initializers.TryGetValue(node.Inputs[5], out var wzT)) wZps = wzT.AsInt64s();
                    else if (!has8 && node.Attributes.ContainsKey("b_scales")) wScales = node.GetFloats("b_scales");
                    else if (!has8 && node.Attributes.ContainsKey("b_zero_points")) wZps = node.GetInts("b_zero_points");

                    // QLinearConv2D weights are already K-contiguous [outC, colRows] and sliced without allocation.
                }
            }
            else if (node.OpType is GlacierOpType.Gemm or GlacierOpType.FusedGemmRelu or GlacierOpType.FusedGemmGelu)
            {
                if (node.Inputs.Count >= 2 && initializers.TryGetValue(node.Inputs[1], out var b) && b.DataType == GlacierDataType.Float32 && b.Shape.Length == 2)
                {
                    bool transB = node.GetInt("transB", 0) != 0;
                    floatDict[step] = new PreparedFloatMatrix(b.FloatData, (int)b.Shape[0], (int)b.Shape[1], transB);
                }
            }
        }

        return (quantDict, floatDict);
    }

    private static List<SubgraphScheduleItem> BuildSubgraphSchedule(
        GlacierGraph graph,
        ExecutionPlan plan,
        Dictionary<string, long[]> inferredShapes,
        Dictionary<string, RuntimeTensor> initializers,
        IGraphSubgraphBackend subBackend,
        List<ICompiledSubgraph> compiledOut)
    {
        var partitions = subBackend.Partition(graph, plan.TopologicalOrder, inferredShapes);
        var compileCtx = new SubgraphCompileContext
        {
            Graph = graph,
            InferredShapes = inferredShapes,
            Initializers = initializers
        };

        var nodeToPartition = new Dictionary<GlacierNode, (GraphPartition Partition, ICompiledSubgraph Compiled)>();
        foreach (var part in partitions)
        {
            var compiled = subBackend.CompileSubgraph(part, compileCtx);
            compiledOut.Add(compiled);
            foreach (var n in part.Nodes)
            {
                nodeToPartition[n] = (part, compiled);
            }
        }

        var schedule = new List<SubgraphScheduleItem>();
        var emittedPartitions = new HashSet<int>();
        for (int step = 0; step < plan.TopologicalOrder.Count; step++)
        {
            var node = plan.TopologicalOrder[step];
            if (nodeToPartition.TryGetValue(node, out var entry))
            {
                if (emittedPartitions.Add(entry.Partition.PartitionId))
                {
                    int[] inSlots = new int[entry.Partition.InputNames.Count];
                    for (int i = 0; i < inSlots.Length; i++)
                    {
                        inSlots[i] = plan.UnifiedSlotByName.TryGetValue(entry.Partition.InputNames[i], out int idx) ? idx : -1;
                    }
                    int[] outSlots = new int[entry.Partition.OutputNames.Count];
                    var outTypes = new GlacierDataType[entry.Partition.OutputNames.Count];
                    for (int i = 0; i < outSlots.Length; i++)
                    {
                        string oName = entry.Partition.OutputNames[i];
                        outSlots[i] = plan.UnifiedSlotByName.TryGetValue(oName, out int idx) ? idx : -1;
                        outTypes[i] = InferOutputDataType(graph, oName);
                    }
                    schedule.Add(new SubgraphScheduleItem(entry.Partition, entry.Compiled, inSlots, outSlots, outTypes));
                }
            }
            else
            {
                schedule.Add(new SubgraphScheduleItem(step));
            }
        }
        return schedule;
    }

    private static GlacierDataType InferOutputDataType(GlacierGraph graph, string name)
    {
        foreach (var vi in graph.Outputs)
        {
            if (vi.Name == name) return vi.DataType;
        }
        foreach (var vi in graph.ValueInfo)
        {
            if (vi.Name == name) return vi.DataType;
        }
        return GlacierDataType.Float32;
    }

    /// <summary>
    /// Zero-allocation inference entry point over pre-pinned <see cref="NamedTensorView"/> inputs and outputs.
    /// Once warmed on a shape, repeated calls with a reusable <see cref="ExecutionWorkspace"/> allocate 0 bytes.
    /// </summary>
    public void Run(
        ReadOnlySpan<NamedTensorView> inputs,
        Span<NamedTensorView> outputs,
        ExecutionWorkspace? workspace = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (!ShapesMatchCompiledInputs(inputs))
        {
            RunDynamicViews(inputs, outputs);
            return;
        }

        if (workspace is not null)
        {
            RunViewsWithWorkspace(inputs, outputs, workspace, _plan, _inferredShapes);
            return;
        }

        lock (_defaultRunLock)
        {
            RunViewsWithWorkspace(inputs, outputs, _defaultWorkspace, _plan, _inferredShapes);
        }
    }

    /// <summary>
    /// Zero-allocation single-input/single-output <see cref="float"/> span inference path.
    /// </summary>
    public void Run(
        ReadOnlySpan<float> input,
        Span<float> output,
        ExecutionWorkspace? workspace = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_compiledGraph.Inputs.Count != 1 || _compiledGraph.Outputs.Count != 1)
        {
            throw new InvalidOperationException(
                $"Run(ReadOnlySpan<float>, Span<float>) requires a single-input/single-output graph (found {_compiledGraph.Inputs.Count} inputs, {_compiledGraph.Outputs.Count} outputs).");
        }

        if (workspace is not null)
        {
            RunSingleSpanWithWorkspace(input, output, workspace);
            return;
        }

        lock (_defaultRunLock)
        {
            RunSingleSpanWithWorkspace(input, output, _defaultWorkspace);
        }
    }

    private void RunSingleSpanWithWorkspace(ReadOnlySpan<float> input, Span<float> output, ExecutionWorkspace ws)
    {
        int inSlot = _plan.InputSlots[0];
        string inName = _compiledGraph.Inputs[0].Name;
        long[] inShape = ResolveSingleInputShape(inName, input.Length);
        var inRt = ws.EnsureInputSlotTensor(inSlot, GlacierDataType.Float32, inShape);
        input.CopyTo(inRt.FloatSpan);

        ExecuteAllSteps(ws, _plan, _inferredShapes);

        int outSlot = _plan.OutputSlots[0];
        var outRt = ws.GetSlotTensor(outSlot)
            ?? throw new InvalidOperationException($"Missing graph output '{_compiledGraph.Outputs[0].Name}'.");
        outRt.CopyFloatsTo(output);
    }

    private long[] ResolveSingleInputShape(string inName, int elementCount)
    {
        long[] declared = _compiledGraph.Inputs[0].Shape;
        long expected = 1;
        bool hasKnown = declared.Length > 0;
        for (int i = 0; i < declared.Length; i++)
        {
            if (declared[i] <= 0) { hasKnown = false; break; }
            expected *= declared[i];
        }
        if (hasKnown && expected == elementCount)
        {
            return declared;
        }
        if (_inferredShapes.TryGetValue(inName, out var inf) && inf.Length > 0)
        {
            long infElems = 1;
            foreach (long d in inf) infElems *= Math.Max(1, d);
            if (infElems == elementCount) return inf;
        }
        return [1, elementCount];
    }

    private void RunViewsWithWorkspace(
        ReadOnlySpan<NamedTensorView> inputs,
        Span<NamedTensorView> outputs,
        ExecutionWorkspace ws,
        ExecutionPlan plan,
        IReadOnlyDictionary<string, long[]> shapes)
    {
        for (int i = 0; i < inputs.Length; i++)
        {
            if (plan.UnifiedSlotByName.TryGetValue(inputs[i].Name, out int slotIdx))
            {
                var tv = inputs[i].Tensor;
                ws.BindExternalInputView(slotIdx, in tv);
            }
        }

        ExecuteAllSteps(ws, plan, shapes);

        for (int i = 0; i < outputs.Length; i++)
        {
            string? outName = outputs[i].Name;
            RuntimeTensor? rt = null;
            if (!string.IsNullOrEmpty(outName))
            {
                if (plan.UnifiedSlotByName.TryGetValue(outName, out int slotIdx))
                {
                    rt = ws.GetSlotTensor(slotIdx);
                }
            }
            else if (i < _compiledGraph.Outputs.Count)
            {
                outName = _compiledGraph.Outputs[i].Name;
                rt = ws.GetSlotTensor(plan.OutputSlots[i]);
            }

            if (rt is not null && !string.IsNullOrEmpty(outName))
            {
                outputs[i] = new NamedTensorView(outName, RuntimeTensorView.FromRuntimeTensor(rt));
            }
        }
    }

    /// <summary>
    /// Compatibility inference API returning isolated <see cref="RuntimeTensor"/> clones keyed by graph output name.
    /// </summary>
    public Dictionary<string, RuntimeTensor> Run(IReadOnlyDictionary<string, RuntimeTensor> inputs)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (!ShapesMatchCompiledInputs(inputs))
        {
            return RunDynamicDictionary(inputs);
        }

        lock (_defaultRunLock)
        {
            foreach (var kvp in inputs)
            {
                if (_plan.UnifiedSlotByName.TryGetValue(kvp.Key, out int slotIdx))
                {
                    _defaultWorkspace.BindExternalInput(slotIdx, kvp.Value);
                }
            }

            ExecuteAllSteps(_defaultWorkspace, _plan, _inferredShapes);

            var results = new Dictionary<string, RuntimeTensor>(_compiledGraph.Outputs.Count, StringComparer.Ordinal);
            for (int i = 0; i < _compiledGraph.Outputs.Count; i++)
            {
                string outName = _compiledGraph.Outputs[i].Name;
                var rt = _defaultWorkspace.GetSlotTensor(_plan.OutputSlots[i]);
                if (rt is not null)
                {
                    results[outName] = rt.Clone();
                }
            }
            return results;
        }
    }

    private bool ShapesMatchCompiledInputs(ReadOnlySpan<NamedTensorView> inputs)
    {
        for (int i = 0; i < inputs.Length; i++)
        {
            if (!_inferredShapes.TryGetValue(inputs[i].Name, out long[]? expected))
            {
                continue;
            }
            ReadOnlySpan<long> actual = inputs[i].Tensor.Shape.Span;
            if (expected.Length != actual.Length) return false;
            for (int d = 0; d < expected.Length; d++)
            {
                if (expected[d] != actual[d]) return false;
            }
        }
        return true;
    }

    private bool ShapesMatchCompiledInputs(IReadOnlyDictionary<string, RuntimeTensor> inputs)
    {
        foreach (var kvp in inputs)
        {
            if (!_inferredShapes.TryGetValue(kvp.Key, out long[]? expected))
            {
                continue;
            }
            long[] actual = kvp.Value.Shape;
            if (expected.Length != actual.Length) return false;
            for (int d = 0; d < expected.Length; d++)
            {
                if (expected[d] != actual[d]) return false;
            }
        }
        return true;
    }

    private DynamicShapeState GetOrCreateDynamicState(Dictionary<string, long[]> concreteShapes)
    {
        var sb = new StringBuilder();
        foreach (var vi in _compiledGraph.Inputs)
        {
            if (concreteShapes.TryGetValue(vi.Name, out long[]? s))
            {
                sb.Append(vi.Name).Append(':');
                for (int i = 0; i < s.Length; i++)
                {
                    if (i > 0) sb.Append('x');
                    sb.Append(s[i]);
                }
                sb.Append(';');
            }
        }
        string key = sb.ToString();
        return _shapeCache.GetOrAdd(key, _ =>
        {
            var inferred = ShapeInferenceEngine.InferShapes(_compiledGraph, _plan.TopologicalOrder, concreteShapes);
            var ws = new ExecutionWorkspace(_plan, _initializers);
            return new DynamicShapeState
            {
                Plan = _plan,
                Shapes = inferred,
                Workspace = ws
            };
        });
    }

    private void RunDynamicViews(ReadOnlySpan<NamedTensorView> inputs, Span<NamedTensorView> outputs)
    {
        var shapeMap = new Dictionary<string, long[]>(inputs.Length, StringComparer.Ordinal);
        for (int i = 0; i < inputs.Length; i++)
        {
            shapeMap[inputs[i].Name] = inputs[i].Tensor.Shape.ToArray();
        }
        var state = GetOrCreateDynamicState(shapeMap);
        lock (state.RunLock)
        {
            RunViewsWithWorkspace(inputs, outputs, state.Workspace, state.Plan, state.Shapes);
        }
    }

    private Dictionary<string, RuntimeTensor> RunDynamicDictionary(IReadOnlyDictionary<string, RuntimeTensor> inputs)
    {
        var shapeMap = new Dictionary<string, long[]>(inputs.Count, StringComparer.Ordinal);
        foreach (var kvp in inputs)
        {
            shapeMap[kvp.Key] = [.. kvp.Value.Shape];
        }
        var state = GetOrCreateDynamicState(shapeMap);
        lock (state.RunLock)
        {
            foreach (var kvp in inputs)
            {
                if (state.Plan.UnifiedSlotByName.TryGetValue(kvp.Key, out int slotIdx))
                {
                    state.Workspace.BindExternalInput(slotIdx, kvp.Value);
                }
            }
            ExecuteAllSteps(state.Workspace, state.Plan, state.Shapes);

            var results = new Dictionary<string, RuntimeTensor>(_compiledGraph.Outputs.Count, StringComparer.Ordinal);
            for (int i = 0; i < _compiledGraph.Outputs.Count; i++)
            {
                string outName = _compiledGraph.Outputs[i].Name;
                var rt = state.Workspace.GetSlotTensor(state.Plan.OutputSlots[i]);
                if (rt is not null)
                {
                    results[outName] = rt.Clone();
                }
            }
            return results;
        }
    }

    private void ExecuteAllSteps(
        ExecutionWorkspace ws,
        ExecutionPlan plan,
        IReadOnlyDictionary<string, long[]> shapes)
    {
        if (_subgraphSchedule is not null && _subgraphBackend is not null && ReferenceEquals(plan, _plan))
        {
            ExecuteSubgraphSchedule(ws, plan, shapes);
            return;
        }

        GraphExecutionContext? execCtx = _backend is null
            ? null
            : new GraphExecutionContext
            {
                Graph = _compiledGraph,
                InferredShapes = shapes,
                Pool = ws.Pool
            };

        int stepCount = plan.TopologicalOrder.Count;
        for (int step = 0; step < stepCount; step++)
        {
            ExecuteSingleStep(step, ws, plan, execCtx);
        }
    }

    private void ExecuteSubgraphSchedule(
        ExecutionWorkspace ws,
        ExecutionPlan plan,
        IReadOnlyDictionary<string, long[]> shapes)
    {
        GraphExecutionContext execCtx = new()
        {
            Graph = _compiledGraph,
            InferredShapes = shapes,
            Pool = ws.Pool
        };

        foreach (var item in _subgraphSchedule!)
        {
            if (item.Compiled is null || item.Partition is null)
            {
                ExecuteSingleStep(item.SingleStepIndex, ws, plan, execCtx);
                continue;
            }

            int inCount = item.PartitionInputSlots.Length;
            int outCount = item.PartitionOutputSlots.Length;
            var inViews = new RuntimeTensorView[inCount];
            for (int i = 0; i < inCount; i++)
            {
                var rt = ws.GetSlotTensor(item.PartitionInputSlots[i])
                    ?? throw new KeyNotFoundException($"Missing partition input '{item.Partition.InputNames[i]}'.");
                inViews[i] = RuntimeTensorView.FromRuntimeTensor(rt);
            }

            var outTensors = new RuntimeTensor[outCount];
            for (int i = 0; i < outCount; i++)
            {
                string outName = item.Partition.OutputNames[i];
                long[] outShape = shapes.TryGetValue(outName, out long[]? inf) ? inf : [1];
                outTensors[i] = ws.RentOutputTensor(item.PartitionOutputSlots[i], item.PartitionOutputTypes[i], outShape);
            }

            _subgraphBackend!.ExecuteSubgraph(item.Compiled, inViews, outTensors);
        }
    }

    private void ExecuteSingleStep(
        int step,
        ExecutionWorkspace ws,
        ExecutionPlan plan,
        GraphExecutionContext? execCtx)
    {
        var node = plan.TopologicalOrder[step];
        var stepIn = ws.PrepareStepInputs(step);
        var stepOut = ws.GetStepOutputBuffer(step);

        if (_backend is not null && execCtx is not null && _backend.CanExecute(node))
        {
            if (_backend.TryExecute(node, stepIn, stepOut, execCtx))
            {
                ws.BindStepOutputs(step, stepOut);
                return;
            }
        }

        ExecuteNodeInto(step, node, stepIn, stepOut, ws, plan);
        ws.BindStepOutputs(step, stepOut);
    }

    private void ExecuteNodeInto(
        int step,
        GlacierNode node,
        RuntimeTensor?[] inputs,
        RuntimeTensor?[] outputs,
        ExecutionWorkspace ws,
        ExecutionPlan plan)
    {
        int outSlot0 = plan.StepOutputSlots[step].Length > 0 ? plan.StepOutputSlots[step][0] : -1;
        int maxThreads = Math.Max(1, _options.MaxIntraOpThreads);

        switch (node.OpType)
        {
            case GlacierOpType.Add:
            case GlacierOpType.Sub:
            case GlacierOpType.Mul:
            case GlacierOpType.Div:
            case GlacierOpType.Pow:
            case GlacierOpType.Maximum:
            case GlacierOpType.Minimum:
            {
                var a = inputs[0]!;
                var b = inputs[1]!;
                if (outSlot0 >= 0 && a.DataType == GlacierDataType.Float32 && b.DataType == GlacierDataType.Float32)
                {
                    if (a.Shape.AsSpan().SequenceEqual(b.Shape))
                    {
                        var dst = ws.RentOutputTensor(outSlot0, GlacierDataType.Float32, a.Shape);
                        ElementwiseAndActivationOps.BinaryBroadcastInto(node.OpType, a, b, dst);
                        outputs[0] = dst;
                        return;
                    }
                    long[] bShape = ElementwiseAndActivationOps.BroadcastShape(a.Shape, b.Shape);
                    var bDst = ws.RentOutputTensor(outSlot0, GlacierDataType.Float32, bShape);
                    ElementwiseAndActivationOps.BinaryBroadcastInto(node.OpType, a, b, bDst);
                    outputs[0] = bDst;
                    return;
                }
                outputs[0] = ElementwiseAndActivationOps.BinaryBroadcast(node.OpType, a, b);
                return;
            }

            case GlacierOpType.Identity:
            case GlacierOpType.Dropout:
            case GlacierOpType.Relu:
            case GlacierOpType.Relu6:
            case GlacierOpType.LeakyRelu:
            case GlacierOpType.Gelu:
            case GlacierOpType.Sigmoid:
            case GlacierOpType.Tanh:
            case GlacierOpType.Silu:
            case GlacierOpType.HardSwish:
            case GlacierOpType.Neg:
            case GlacierOpType.Abs:
            case GlacierOpType.Sqrt:
            case GlacierOpType.Exp:
            case GlacierOpType.Log:
            case GlacierOpType.Erf:
            {
                var x = inputs[0]!;
                if (outSlot0 >= 0)
                {
                    var outDt = node.OpType is GlacierOpType.Identity or GlacierOpType.Dropout ? x.DataType : GlacierDataType.Float32;
                    var dst = ws.RentOutputTensor(outSlot0, outDt, x.Shape);
                    ElementwiseAndActivationOps.UnaryInto(node.OpType, x, node, dst);
                    outputs[0] = dst;
                    return;
                }
                outputs[0] = ElementwiseAndActivationOps.Unary(node.OpType, x, node);
                return;
            }

            case GlacierOpType.Clip:
            {
                var x = inputs[0]!;
                float min = inputs.Length > 1 && inputs[1] is not null ? inputs[1]!.AsFloats()[0] : node.GetFloat("min", float.NegativeInfinity);
                float max = inputs.Length > 2 && inputs[2] is not null ? inputs[2]!.AsFloats()[0] : node.GetFloat("max", float.PositiveInfinity);
                var dst = outSlot0 >= 0 ? ws.RentOutputTensor(outSlot0, GlacierDataType.Float32, x.Shape) : new RuntimeTensor(GlacierDataType.Float32, x.Shape);
                float[]? rentedX = null;
                try
                {
                    ReadOnlySpan<float> fx = LinalgAndConvOps.GetFloatSpan(x, ref rentedX);
                    SimdKernels.Clip(fx, dst.FloatSpan, min, max);
                }
                finally
                {
                    if (rentedX is not null) System.Buffers.ArrayPool<float>.Shared.Return(rentedX);
                }
                outputs[0] = dst;
                return;
            }

            case GlacierOpType.Softmax:
            {
                var x = inputs[0]!;
                int axis = (int)node.GetInt("axis", -1);
                float beta = node.Attributes.ContainsKey("beta") ? node.GetFloat("beta", 1f) : 1f;
                if (outSlot0 >= 0)
                {
                    var dst = ws.RentOutputTensor(outSlot0, GlacierDataType.Float32, x.Shape);
                    ElementwiseAndActivationOps.SoftmaxInto(x, axis, beta, dst);
                    outputs[0] = dst;
                    return;
                }
                outputs[0] = ElementwiseAndActivationOps.Softmax(x, axis, beta);
                return;
            }

            case GlacierOpType.MatMul:
            case GlacierOpType.FusedMatMulAdd:
            {
                var a = inputs[0]!;
                var b = inputs[1]!;
                if (outSlot0 >= 0)
                {
                    long[] outShape = LinalgAndConvOps.InferMatMulOutShape(a.Shape, b.Shape);
                    var dst = ws.RentOutputTensor(outSlot0, GlacierDataType.Float32, outShape);
                    if (node.OpType == GlacierOpType.FusedMatMulAdd && inputs.Length > 2 && inputs[2] is not null)
                    {
                        LinalgAndConvOps.MatMulAddInto(a, b, inputs[2]!, dst, maxThreads);
                    }
                    else
                    {
                        LinalgAndConvOps.MatMulInto(a, b, dst, maxThreads);
                    }
                    outputs[0] = dst;
                    return;
                }
                var mm = LinalgAndConvOps.MatMul(a, b);
                if (node.OpType == GlacierOpType.FusedMatMulAdd && inputs.Length > 2 && inputs[2] is not null)
                {
                    outputs[0] = ElementwiseAndActivationOps.BinaryBroadcast(GlacierOpType.Add, mm, inputs[2]!);
                    return;
                }
                outputs[0] = mm;
                return;
            }

            case GlacierOpType.Gemm:
            case GlacierOpType.FusedGemmRelu:
            case GlacierOpType.FusedGemmGelu:
            {
                var a = inputs[0]!;
                var b = inputs[1]!;
                var c = inputs.Length > 2 ? inputs[2] : null;
                FusedActivationKind act = node.OpType switch
                {
                    GlacierOpType.FusedGemmRelu => FusedActivationKind.Relu,
                    GlacierOpType.FusedGemmGelu => FusedActivationKind.Gelu,
                    _ => FusedActivationKind.None
                };
                if (outSlot0 >= 0)
                {
                    bool transA = node.GetInt("transA", 0) != 0;
                    bool transB = node.GetInt("transB", 0) != 0;
                    int aRows = a.Shape.Length >= 2 ? (int)a.Shape[0] : 1;
                    int aCols = a.Shape.Length >= 2 ? (int)a.Shape[1] : (int)a.Shape[0];
                    int bRows = (int)b.Shape[0];
                    int bCols = b.Shape.Length >= 2 ? (int)b.Shape[1] : 1;
                    int m = transA ? aCols : aRows;
                    int n = transB ? bRows : bCols;
                    Span<long> outShape = [m, n];
                    var dst = ws.RentOutputTensor(outSlot0, GlacierDataType.Float32, outShape);
                    LinalgAndConvOps.GemmInto(a, b, c, node, dst, act, maxThreads);
                    outputs[0] = dst;
                    return;
                }
                var gemmOut = LinalgAndConvOps.Gemm(a, b, c, node);
                if (act != FusedActivationKind.None) SimdKernels.ApplyActivationInPlace(gemmOut.FloatSpan, act);
                outputs[0] = gemmOut;
                return;
            }

            case GlacierOpType.Conv:
            case GlacierOpType.DepthwiseConv:
            case GlacierOpType.FusedConvRelu:
            case GlacierOpType.FusedConvRelu6:
            case GlacierOpType.FusedConvSilu:
            {
                var x = inputs[0]!;
                var w = inputs[1]!;
                var bias = inputs.Length > 2 ? inputs[2] : null;
                FusedActivationKind act = node.OpType switch
                {
                    GlacierOpType.FusedConvRelu => FusedActivationKind.Relu,
                    GlacierOpType.FusedConvRelu6 => FusedActivationKind.Relu6,
                    GlacierOpType.FusedConvSilu => FusedActivationKind.Silu,
                    _ => FusedActivationKind.None
                };
                if (outSlot0 >= 0)
                {
                    Span<long> outShape = stackalloc long[x.Shape.Length];
                    LinalgAndConvOps.InferConvOutShape(x.Shape, w.Shape, node, x.Shape.Length == 3, outShape);
                    var dst = ws.RentOutputTensor(outSlot0, GlacierDataType.Float32, outShape);
                    LinalgAndConvOps.ConvInto(x, w, bias, node, dst, act, maxThreads, ws);
                    outputs[0] = dst;
                    return;
                }
                var convOut = LinalgAndConvOps.Conv(x, w, bias, node);
                if (act != FusedActivationKind.None) SimdKernels.ApplyActivationInPlace(convOut.FloatSpan, act);
                outputs[0] = convOut;
                return;
            }

            case GlacierOpType.ConvTranspose:
            {
                var x = inputs[0]!;
                var w = inputs[1]!;
                var bias = inputs.Length > 2 ? inputs[2] : null;
                if (outSlot0 >= 0)
                {
                    long[] outShape = LinalgAndConvOps.InferConvTransposeOutShape(x.Shape, w.Shape, node);
                    var dst = ws.RentOutputTensor(outSlot0, GlacierDataType.Float32, outShape);
                    LinalgAndConvOps.ConvTransposeInto(x, w, bias, node, dst, maxThreads);
                    outputs[0] = dst;
                    return;
                }
                outputs[0] = LinalgAndConvOps.ConvTranspose(x, w, bias, node);
                return;
            }

            case GlacierOpType.MaxPool:
            case GlacierOpType.AveragePool:
            {
                bool isMax = node.OpType == GlacierOpType.MaxPool;
                var x = inputs[0]!;
                if (outSlot0 >= 0)
                {
                    long[] outShape = PoolingAndNormOps.InferPool2DOutShape(x.Shape, node);
                    var dt = isMax && x.DataType is GlacierDataType.Int8 or GlacierDataType.UInt8 ? x.DataType : GlacierDataType.Float32;
                    var dst = ws.RentOutputTensor(outSlot0, dt, outShape);
                    PoolingAndNormOps.Pool2DInto(x, node, isMax, dst);
                    outputs[0] = dst;
                    return;
                }
                outputs[0] = PoolingAndNormOps.Pool2D(x, node, isMax);
                return;
            }

            case GlacierOpType.GlobalAveragePool:
            case GlacierOpType.GlobalMaxPool:
            {
                bool isMax = node.OpType == GlacierOpType.GlobalMaxPool;
                var x = inputs[0]!;
                if (outSlot0 >= 0)
                {
                    Span<long> outShape = [x.Shape[0], x.Shape[1], 1, 1];
                    var dst = ws.RentOutputTensor(outSlot0, GlacierDataType.Float32, outShape);
                    PoolingAndNormOps.GlobalPoolInto(x, isMax, dst);
                    outputs[0] = dst;
                    return;
                }
                outputs[0] = PoolingAndNormOps.GlobalPool(x, isMax);
                return;
            }

            case GlacierOpType.BatchNormalization:
            {
                var x = inputs[0]!;
                float eps = node.Attributes.ContainsKey("epsilon") ? node.GetFloat("epsilon", 1e-5f) : 1e-5f;
                if (outSlot0 >= 0)
                {
                    var dst = ws.RentOutputTensor(outSlot0, GlacierDataType.Float32, x.Shape);
                    PoolingAndNormOps.BatchNormalizationInto(x, inputs[1]!, inputs[2]!, inputs[3]!, inputs[4]!, eps, dst);
                    outputs[0] = dst;
                    return;
                }
                outputs[0] = PoolingAndNormOps.BatchNormalization(x, inputs[1]!, inputs[2]!, inputs[3]!, inputs[4]!, eps);
                return;
            }

            case GlacierOpType.LayerNormalization:
            {
                var x = inputs[0]!;
                int axis = (int)node.GetInt("axis", -1);
                float eps = node.Attributes.ContainsKey("epsilon") ? node.GetFloat("epsilon", 1e-5f) : 1e-5f;
                if (outSlot0 >= 0)
                {
                    var dst = ws.RentOutputTensor(outSlot0, GlacierDataType.Float32, x.Shape);
                    PoolingAndNormOps.LayerNormalizationInto(x, inputs[1]!, inputs.Length > 2 ? inputs[2] : null, axis, eps, dst);
                    outputs[0] = dst;
                    return;
                }
                outputs[0] = PoolingAndNormOps.LayerNormalization(x, inputs[1]!, inputs.Length > 2 ? inputs[2] : null, axis, eps);
                return;
            }

            case GlacierOpType.RMSNormalization:
            {
                var x = inputs[0]!;
                int axis = (int)node.GetInt("axis", -1);
                float eps = node.Attributes.ContainsKey("epsilon") ? node.GetFloat("epsilon", 1e-5f) : 1e-5f;
                if (outSlot0 >= 0)
                {
                    var dst = ws.RentOutputTensor(outSlot0, x.DataType, x.Shape);
                    TransformerOps.RMSNormalizationInto(x, inputs[1]!, dst, axis, eps, ws);
                    outputs[0] = dst;
                    return;
                }
                outputs[0] = TransformerOps.RMSNormalization(x, inputs[1]!, axis, eps);
                return;
            }

            case GlacierOpType.GroupNormalization:
            {
                var x = inputs[0]!;
                int groups = (int)node.GetInt("num_groups", 1);
                float eps = node.Attributes.ContainsKey("epsilon") ? node.GetFloat("epsilon", 1e-5f) : 1e-5f;
                if (outSlot0 >= 0)
                {
                    var dst = ws.RentOutputTensor(outSlot0, x.DataType, x.Shape);
                    TransformerOps.GroupNormalizationInto(x, inputs[1]!, inputs[2]!, dst, groups, eps, ws);
                    outputs[0] = dst;
                    return;
                }
                outputs[0] = TransformerOps.GroupNormalization(x, inputs[1]!, inputs[2]!, groups, eps);
                return;
            }

            case GlacierOpType.InstanceNormalization:
            {
                var x = inputs[0]!;
                int channels = x.Shape.Length >= 2 ? (int)x.Shape[1] : 1;
                float eps = node.Attributes.ContainsKey("epsilon") ? node.GetFloat("epsilon", 1e-5f) : 1e-5f;
                if (outSlot0 >= 0)
                {
                    var dst = ws.RentOutputTensor(outSlot0, x.DataType, x.Shape);
                    TransformerOps.GroupNormalizationInto(x, inputs[1]!, inputs[2]!, dst, channels, eps, ws);
                    outputs[0] = dst;
                    return;
                }
                outputs[0] = TransformerOps.InstanceNormalization(x, inputs[1]!, inputs[2]!, eps);
                return;
            }

            case GlacierOpType.RotaryEmbedding:
            {
                var x = inputs[0]!;
                int interleaved = (int)node.GetInt("interleaved", 0);
                int numHeads = (int)node.GetInt("num_heads", 0);
                int rotDim = (int)node.GetInt("rotary_embedding_dim", 0);
                var posIds = inputs.Length > 3 ? inputs[3] : null;
                if (outSlot0 >= 0)
                {
                    var dst = ws.RentOutputTensor(outSlot0, x.DataType, x.Shape);
                    TransformerOps.RotaryEmbeddingInto(x, inputs[1]!, inputs[2]!, dst, posIds, interleaved, numHeads, rotDim, ws);
                    outputs[0] = dst;
                    return;
                }
                outputs[0] = TransformerOps.RotaryEmbedding(x, inputs[1]!, inputs[2]!, posIds, interleaved, numHeads, rotDim);
                return;
            }

            case GlacierOpType.Attention:
            case GlacierOpType.GroupQueryAttention:
            case GlacierOpType.MultiHeadAttention:
                TransformerOps.ExecuteAttention(node, inputs, outputs, ws);
                return;

            case GlacierOpType.MatMulNBits:
            {
                var a = inputs[0]!;
                var b = inputs[1]!;
                var s = inputs[2]!;
                var zp = inputs.Length > 3 ? inputs[3] : null;
                var gIdx = inputs.Length > 4 ? inputs[4] : null;
                var bias = inputs.Length > 5 ? inputs[5] : null;
                long kDim = node.GetInt("K", a.Shape[^1]);
                long nDim = node.GetInt("N", b.Shape[0]);
                int bits = (int)node.GetInt("bits", 4);
                int blockSize = (int)node.GetInt("block_size", 32);
                if (outSlot0 >= 0)
                {
                    long[] outShape = [.. a.Shape[..^1], nDim];
                    var outDt = a.DataType is GlacierDataType.Float16 or GlacierDataType.BFloat16 ? a.DataType : GlacierDataType.Float32;
                    var dst = ws.RentOutputTensor(outSlot0, outDt, outShape);
                    BlockQuantizedOps.MatMulNBitsInto(a, b, s, dst, zp, gIdx, bias, kDim, nDim, bits, blockSize, maxThreads);
                    outputs[0] = dst;
                    return;
                }
                outputs[0] = BlockQuantizedOps.MatMulNBits(a, b, s, zp, gIdx, bias, kDim, nDim, bits, blockSize);
                return;
            }

            case GlacierOpType.Reshape:
            case GlacierOpType.Flatten:
            case GlacierOpType.Squeeze:
            case GlacierOpType.Unsqueeze:
            {
                if (TensorManipulationOps.TryExecuteShapeOpInto(node, inputs, ws, outSlot0, out var shapeOut))
                {
                    outputs[0] = shapeOut;
                    return;
                }
                break;
            }

            case GlacierOpType.QuantizeLinear:
            case GlacierOpType.DequantizeLinear:
            case GlacierOpType.QLinearMatMul:
            case GlacierOpType.QLinearConv:
            case GlacierOpType.QLinearAdd:
            case GlacierOpType.QRelu:
            case GlacierOpType.QRelu6:
            case GlacierOpType.QLeakyRelu:
            case GlacierOpType.QSigmoid:
            case GlacierOpType.QTanh:
            case GlacierOpType.QSoftmax:
            case GlacierOpType.QMaxPool:
            case GlacierOpType.QAveragePool:
            case GlacierOpType.QLinearGlobalAveragePool:
            {
                if (outSlot0 >= 0)
                {
                    _preparedQuantWeights.TryGetValue(step, out var prep);
                    outputs[0] = QuantizedOps.ExecuteInto(node, inputs, ws, outSlot0, prep);
                    return;
                }
                outputs[0] = QuantizedOps.Execute(node, inputs);
                return;
            }
        }

        // Fallback to list-returning built-in dispatch for structural/vision/RNN ops
        var fallback = ExecuteBuiltInNode(node, inputs);
        for (int i = 0; i < fallback.Count && i < outputs.Length; i++)
        {
            outputs[i] = fallback[i];
        }
    }

    internal static List<RuntimeTensor?> ExecuteBuiltInNode(GlacierNode node, IReadOnlyList<RuntimeTensor?> inputs)
    {
        switch (node.OpType)
        {
            case GlacierOpType.Add:
            case GlacierOpType.Sub:
            case GlacierOpType.Mul:
            case GlacierOpType.Div:
            case GlacierOpType.Pow:
            case GlacierOpType.Maximum:
            case GlacierOpType.Minimum:
                return [ElementwiseAndActivationOps.BinaryBroadcast(node.OpType, inputs[0]!, inputs[1]!)];

            case GlacierOpType.Identity:
            case GlacierOpType.Dropout:
            case GlacierOpType.Relu:
            case GlacierOpType.Relu6:
            case GlacierOpType.LeakyRelu:
            case GlacierOpType.Gelu:
            case GlacierOpType.Sigmoid:
            case GlacierOpType.Tanh:
            case GlacierOpType.Silu:
            case GlacierOpType.HardSwish:
            case GlacierOpType.Neg:
            case GlacierOpType.Abs:
            case GlacierOpType.Sqrt:
            case GlacierOpType.Exp:
            case GlacierOpType.Log:
            case GlacierOpType.Erf:
                return [ElementwiseAndActivationOps.Unary(node.OpType, inputs[0]!, node)];

            case GlacierOpType.Clip:
            {
                var x = inputs[0]!;
                float min = inputs.Count > 1 && inputs[1] is not null ? inputs[1]!.AsFloats()[0] : node.GetFloat("min", float.NegativeInfinity);
                float max = inputs.Count > 2 && inputs[2] is not null ? inputs[2]!.AsFloats()[0] : node.GetFloat("max", float.PositiveInfinity);
                var outT = new RuntimeTensor(GlacierDataType.Float32, x.Shape);
                SimdKernels.Clip(x.AsFloats(), outT.FloatData, min, max);
                return [outT];
            }

            case GlacierOpType.Softmax:
                return [ElementwiseAndActivationOps.Softmax(inputs[0]!, (int)node.GetInt("axis", -1), node.Attributes.ContainsKey("beta") ? node.GetFloat("beta", 1f) : 1f)];

            case GlacierOpType.MatMul:
                return [LinalgAndConvOps.MatMul(inputs[0]!, inputs[1]!)];

            case GlacierOpType.FusedMatMulAdd:
            {
                var mm = LinalgAndConvOps.MatMul(inputs[0]!, inputs[1]!);
                return inputs.Count > 2 && inputs[2] is not null
                    ? [ElementwiseAndActivationOps.BinaryBroadcast(GlacierOpType.Add, mm, inputs[2]!)]
                    : [mm];
            }

            case GlacierOpType.Gemm:
            case GlacierOpType.FusedGemmRelu:
            case GlacierOpType.FusedGemmGelu:
            {
                var gemm = LinalgAndConvOps.Gemm(inputs[0]!, inputs[1]!, inputs.Count > 2 ? inputs[2] : null, node);
                if (node.OpType == GlacierOpType.FusedGemmRelu) SimdKernels.ApplyActivationInPlace(gemm.FloatSpan, FusedActivationKind.Relu);
                else if (node.OpType == GlacierOpType.FusedGemmGelu) SimdKernels.ApplyActivationInPlace(gemm.FloatSpan, FusedActivationKind.Gelu);
                return [gemm];
            }

            case GlacierOpType.Conv:
            case GlacierOpType.DepthwiseConv:
            case GlacierOpType.FusedConvRelu:
            case GlacierOpType.FusedConvRelu6:
            case GlacierOpType.FusedConvSilu:
            {
                var conv = LinalgAndConvOps.Conv(inputs[0]!, inputs[1]!, inputs.Count > 2 ? inputs[2] : null, node);
                if (node.OpType == GlacierOpType.FusedConvRelu) SimdKernels.ApplyActivationInPlace(conv.FloatSpan, FusedActivationKind.Relu);
                else if (node.OpType == GlacierOpType.FusedConvRelu6) SimdKernels.ApplyActivationInPlace(conv.FloatSpan, FusedActivationKind.Relu6);
                else if (node.OpType == GlacierOpType.FusedConvSilu) SimdKernels.ApplyActivationInPlace(conv.FloatSpan, FusedActivationKind.Silu);
                return [conv];
            }

            case GlacierOpType.ConvTranspose:
                return [LinalgAndConvOps.ConvTranspose(inputs[0]!, inputs[1]!, inputs.Count > 2 ? inputs[2] : null, node)];

            case GlacierOpType.MaxPool:
                return [PoolingAndNormOps.Pool2D(inputs[0]!, node, isMax: true)];

            case GlacierOpType.AveragePool:
                return [PoolingAndNormOps.Pool2D(inputs[0]!, node, isMax: false)];

            case GlacierOpType.GlobalAveragePool:
                return [PoolingAndNormOps.GlobalPool(inputs[0]!, isMax: false)];

            case GlacierOpType.GlobalMaxPool:
                return [PoolingAndNormOps.GlobalPool(inputs[0]!, isMax: true)];

            case GlacierOpType.BatchNormalization:
                return [PoolingAndNormOps.BatchNormalization(
                    inputs[0]!, inputs[1]!, inputs[2]!, inputs[3]!, inputs[4]!,
                    node.Attributes.ContainsKey("epsilon") ? node.GetFloat("epsilon", 1e-5f) : 1e-5f)];

            case GlacierOpType.LayerNormalization:
                return [PoolingAndNormOps.LayerNormalization(
                    inputs[0]!, inputs[1]!, inputs.Count > 2 ? inputs[2] : null,
                    (int)node.GetInt("axis", -1),
                    node.Attributes.ContainsKey("epsilon") ? node.GetFloat("epsilon", 1e-5f) : 1e-5f)];

            case GlacierOpType.RMSNormalization:
                return [TransformerOps.RMSNormalization(
                    inputs[0]!, inputs[1]!,
                    (int)node.GetInt("axis", -1),
                    node.Attributes.ContainsKey("epsilon") ? node.GetFloat("epsilon", 1e-5f) : 1e-5f)];

            case GlacierOpType.GroupNormalization:
                return [TransformerOps.GroupNormalization(
                    inputs[0]!, inputs[1]!, inputs[2]!,
                    (int)node.GetInt("num_groups", 1),
                    node.Attributes.ContainsKey("epsilon") ? node.GetFloat("epsilon", 1e-5f) : 1e-5f)];

            case GlacierOpType.InstanceNormalization:
                return [TransformerOps.InstanceNormalization(
                    inputs[0]!, inputs[1]!, inputs[2]!,
                    node.Attributes.ContainsKey("epsilon") ? node.GetFloat("epsilon", 1e-5f) : 1e-5f)];

            case GlacierOpType.RotaryEmbedding:
                return [TransformerOps.RotaryEmbedding(
                    inputs[0]!, inputs[1]!, inputs[2]!,
                    inputs.Count > 3 ? inputs[3] : null,
                    (int)node.GetInt("interleaved", 0),
                    (int)node.GetInt("num_heads", 0),
                    (int)node.GetInt("rotary_embedding_dim", 0))];

            case GlacierOpType.Attention:
            case GlacierOpType.GroupQueryAttention:
            case GlacierOpType.MultiHeadAttention:
            {
                var outs = new RuntimeTensor?[Math.Max(1, node.Outputs.Count)];
                var arr = new RuntimeTensor?[inputs.Count];
                for (int i = 0; i < inputs.Count; i++) arr[i] = inputs[i];
                TransformerOps.ExecuteAttention(node, arr, outs, null);
                return [.. outs];
            }

            case GlacierOpType.MatMulNBits:
                return [BlockQuantizedOps.MatMulNBits(
                    inputs[0]!, inputs[1]!, inputs[2]!,
                    inputs.Count > 3 ? inputs[3] : null,
                    inputs.Count > 4 ? inputs[4] : null,
                    inputs.Count > 5 ? inputs[5] : null,
                    node.GetInt("K", inputs[0]!.Shape[^1]),
                    node.GetInt("N", inputs[1]!.Shape[0]),
                    (int)node.GetInt("bits", 4),
                    (int)node.GetInt("block_size", 32))];

            case GlacierOpType.Reshape:
                return [TensorManipulationOps.Reshape(inputs[0]!, inputs[1]!.AsInt64s())];

            case GlacierOpType.Transpose:
            {
                long[] perm = inputs.Count > 1 && inputs[1] is not null ? inputs[1]!.AsInt64s() : node.GetInts("perm");
                return [TensorManipulationOps.Transpose(inputs[0]!, perm)];
            }

            case GlacierOpType.Concat:
                return [TensorManipulationOps.Concat(inputs.Where(static t => t is not null).Select(static t => t!).ToList(), (int)node.GetInt("axis", 0))];

            case GlacierOpType.Split:
            {
                long[]? splitSizes = inputs.Count > 1 && inputs[1] is not null ? inputs[1]!.AsInt64s() : (node.Attributes.ContainsKey("split") ? node.GetInts("split") : null);
                var parts = TensorManipulationOps.Split(inputs[0]!, (int)node.GetInt("axis", 0), splitSizes, Math.Max(1, node.Outputs.Count));
                return parts.Cast<RuntimeTensor?>().ToList();
            }

            case GlacierOpType.Gather:
                return [TensorManipulationOps.Gather(inputs[0]!, inputs[1]!, (int)node.GetInt("axis", 0))];

            case GlacierOpType.Slice:
            {
                long[] starts = inputs.Count > 1 && inputs[1] is not null ? inputs[1]!.AsInt64s() : node.GetInts("starts");
                long[] ends = inputs.Count > 2 && inputs[2] is not null ? inputs[2]!.AsInt64s() : node.GetInts("ends");
                long[]? axes = inputs.Count > 3 && inputs[3] is not null ? inputs[3]!.AsInt64s() : (node.Attributes.ContainsKey("axes") ? node.GetInts("axes") : null);
                long[]? steps = inputs.Count > 4 && inputs[4] is not null ? inputs[4]!.AsInt64s() : (node.Attributes.ContainsKey("steps") ? node.GetInts("steps") : null);
                return [TensorManipulationOps.Slice(inputs[0]!, starts, ends, axes, steps)];
            }

            case GlacierOpType.Pad:
            {
                long[] pads = inputs.Count > 1 && inputs[1] is not null ? inputs[1]!.AsInt64s() : node.GetInts("pads");
                float constVal = inputs.Count > 2 && inputs[2] is not null ? inputs[2]!.AsFloats()[0] : node.GetFloat("value", 0f);
                string mode = node.GetString("mode", "constant");
                return [TensorManipulationOps.Pad(inputs[0]!, pads, constVal, mode)];
            }

            case GlacierOpType.Flatten:
                return [TensorManipulationOps.Flatten(inputs[0]!, (int)node.GetInt("axis", 1))];

            case GlacierOpType.Squeeze:
            {
                long[]? axes = inputs.Count > 1 && inputs[1] is not null ? inputs[1]!.AsInt64s() : (node.Attributes.ContainsKey("axes") ? node.GetInts("axes") : null);
                return [TensorManipulationOps.Squeeze(inputs[0]!, axes)];
            }

            case GlacierOpType.Unsqueeze:
            {
                long[] axes = inputs.Count > 1 && inputs[1] is not null ? inputs[1]!.AsInt64s() : node.GetInts("axes");
                return [TensorManipulationOps.Unsqueeze(inputs[0]!, axes)];
            }

            case GlacierOpType.Cast:
            {
                var toOnnx = (OnnxDataType)node.GetInt("to", (long)OnnxDataType.Float);
                return [TensorManipulationOps.Cast(inputs[0]!, GlacierDataTypeExtensions.FromOnnx(toOnnx))];
            }

            case GlacierOpType.Shape:
                return [RuntimeTensor.FromInt64s([.. inputs[0]!.Shape], inputs[0]!.Shape.Length)];

            case GlacierOpType.Expand:
                return [TensorManipulationOps.Expand(inputs[0]!, inputs[1]!.AsInt64s())];

            case GlacierOpType.ReduceMean:
            case GlacierOpType.ReduceSum:
            case GlacierOpType.ReduceMax:
            {
                long[]? axes = inputs.Count > 1 && inputs[1] is not null ? inputs[1]!.AsInt64s() : (node.Attributes.ContainsKey("axes") ? node.GetInts("axes") : null);
                bool keepDims = node.GetInt("keepdims", 1) != 0;
                return [TensorManipulationOps.Reduce(inputs[0]!, axes, keepDims, node.OpType)];
            }

            case GlacierOpType.ArgMax:
                return [TensorManipulationOps.ArgMax(inputs[0]!, (int)node.GetInt("axis", 0), node.GetInt("keepdims", 1) != 0)];

            case GlacierOpType.TopK:
            {
                long k = inputs[1]!.AsInt64s()[0];
                var (vals, idx) = IndexingAndDetectionOps.TopK(
                    inputs[0]!,
                    k,
                    (int)node.GetInt("axis", -1),
                    node.GetInt("largest", 1) != 0,
                    node.GetInt("sorted", 1) != 0);
                return [vals, idx];
            }

            case GlacierOpType.NonMaxSuppression:
                return [IndexingAndDetectionOps.NonMaxSuppression(
                    inputs[0]!, inputs[1]!,
                    inputs.Count > 2 && inputs[2] is not null ? inputs[2]!.AsInt64s()[0] : long.MaxValue,
                    inputs.Count > 3 && inputs[3] is not null ? inputs[3]!.AsFloats()[0] : 0f,
                    inputs.Count > 4 && inputs[4] is not null ? inputs[4]!.AsFloats()[0] : float.NegativeInfinity,
                    (int)node.GetInt("center_point_box", 0))];

            case GlacierOpType.Where:
                return [IndexingAndDetectionOps.Where(inputs[0]!, inputs[1]!, inputs[2]!)];

            case GlacierOpType.Equal:
            case GlacierOpType.Greater:
            case GlacierOpType.Less:
            case GlacierOpType.And:
            case GlacierOpType.Or:
            case GlacierOpType.Not:
                return [IndexingAndDetectionOps.CompareOrLogic(node.OpType, inputs[0]!, inputs.Count > 1 ? inputs[1] : null)];

            case GlacierOpType.Range:
                return [IndexingAndDetectionOps.Range(inputs[0]!, inputs[1]!, inputs[2]!)];

            case GlacierOpType.Tile:
                return [IndexingAndDetectionOps.Tile(inputs[0]!, inputs[1]!.AsInt64s())];

            case GlacierOpType.ConstantOfShape:
                return [IndexingAndDetectionOps.ConstantOfShape(inputs[0]!, node.Attributes.TryGetValue("value", out var va) ? va : null)];

            case GlacierOpType.ScatterND:
                return [IndexingAndDetectionOps.ScatterND(inputs[0]!, inputs[1]!, inputs[2]!, node.GetString("reduction", "none"))];

            case GlacierOpType.ScatterElements:
                return [IndexingAndDetectionOps.ScatterElements(inputs[0]!, inputs[1]!, inputs[2]!, (int)node.GetInt("axis", 0), node.GetString("reduction", "none"))];

            case GlacierOpType.GatherND:
                return [IndexingAndDetectionOps.GatherND(inputs[0]!, inputs[1]!, (int)node.GetInt("batch_dims", 0))];

            case GlacierOpType.GatherElements:
                return [IndexingAndDetectionOps.GatherElements(inputs[0]!, inputs[1]!, (int)node.GetInt("axis", 0))];

            case GlacierOpType.GridSample:
                return [IndexingAndDetectionOps.GridSample(
                    inputs[0]!, inputs[1]!,
                    node.GetString("mode", "linear"),
                    node.GetString("padding_mode", "zeros"),
                    node.GetInt("align_corners", 0) != 0)];

            case GlacierOpType.RoiAlign:
                return [IndexingAndDetectionOps.RoiAlign(
                    inputs[0]!, inputs[1]!, inputs[2]!,
                    (int)node.GetInt("output_height", 1),
                    (int)node.GetInt("output_width", 1),
                    (int)node.GetInt("sampling_ratio", 0),
                    node.GetFloat("spatial_scale", 1f),
                    node.GetString("mode", "avg"),
                    !node.GetString("coordinate_transformation_mode", "half_pixel").Equals("output_half_pixel", StringComparison.OrdinalIgnoreCase))];

            case GlacierOpType.CumSum:
                return [IndexingAndDetectionOps.CumSum(
                    inputs[0]!,
                    (int)inputs[1]!.AsInt64s()[0],
                    node.GetInt("exclusive", 0) != 0,
                    node.GetInt("reverse", 0) != 0)];

            case GlacierOpType.Trilu:
                return [IndexingAndDetectionOps.Trilu(
                    inputs[0]!,
                    inputs.Count > 1 && inputs[1] is not null ? inputs[1]!.AsInt64s()[0] : 0,
                    node.GetInt("upper", 1) != 0)];

            case GlacierOpType.Einsum:
                return [IndexingAndDetectionOps.Einsum(inputs.Where(static t => t is not null).Select(static t => t!).ToList(), node.GetString("equation", string.Empty))];

            case GlacierOpType.LSTM:
                return RecurrentAndResizeOps.Lstm(inputs, node).Cast<RuntimeTensor?>().ToList();

            case GlacierOpType.GRU:
                return RecurrentAndResizeOps.Gru(inputs, node).Cast<RuntimeTensor?>().ToList();

            case GlacierOpType.Resize:
            {
                var scales = inputs.Count > 2 ? inputs[2] : (inputs.Count == 2 && inputs[1]?.DataType == GlacierDataType.Float32 ? inputs[1] : null);
                var sizes = inputs.Count > 3 ? inputs[3] : (inputs.Count == 2 && inputs[1]?.DataType != GlacierDataType.Float32 ? inputs[1] : null);
                return [RecurrentAndResizeOps.Resize(inputs[0]!, scales, sizes, node)];
            }

            case GlacierOpType.QuantizeLinear:
            case GlacierOpType.DequantizeLinear:
            case GlacierOpType.QLinearMatMul:
            case GlacierOpType.QLinearConv:
            case GlacierOpType.QLinearAdd:
            case GlacierOpType.QRelu:
            case GlacierOpType.QRelu6:
            case GlacierOpType.QLeakyRelu:
            case GlacierOpType.QSigmoid:
            case GlacierOpType.QTanh:
            case GlacierOpType.QSoftmax:
            case GlacierOpType.QMaxPool:
            case GlacierOpType.QAveragePool:
            case GlacierOpType.QLinearGlobalAveragePool:
                return [QuantizedOps.Execute(node, inputs)];

            default:
                throw new NotSupportedException($"Unsupported operator '{node.OpType}' ({node.CustomOpName}) on node '{node.Name}'.");
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var sub in _compiledSubgraphs)
        {
            sub.Dispose();
        }
        _compiledSubgraphs.Clear();
    }
}
