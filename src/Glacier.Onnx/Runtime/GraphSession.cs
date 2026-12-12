using Glacier.Onnx.Ir;
using Glacier.Onnx.Onnx;
using Glacier.Onnx.Runtime.Operators;

namespace Glacier.Onnx.Runtime;

/// <summary>
/// Generic execution engine for <see cref="GlacierGraph"/> with topological sort,
/// shape inference, constant folding, liveness-based buffer reuse, pluggable <see cref="IGraphBackend"/>,
/// and 40+ SIMD-accelerated &amp; quantized ops.
/// </summary>
public sealed class GraphSession
{
    private readonly GlacierGraph _compiledGraph;
    private readonly ExecutionPlan _plan;
    private readonly Dictionary<string, RuntimeTensor> _initializers;
    private readonly IGraphBackend? _backend;
    private readonly BufferPool _pool = new();

    public GlacierGraph Graph => _compiledGraph;
    public IReadOnlyList<GlacierNode> ExecutionOrder => _plan.TopologicalOrder;
    public IReadOnlyDictionary<string, long[]> InferredShapes { get; }
    public int FoldedNodeCount { get; }
    public int TotalBufferSlots => _plan.TotalBufferSlots;
    public int PeakLiveBuffers => _plan.PeakLiveBuffers;
    public int AllocatedPoolSlots => _pool.AllocatedSlots;

    private GraphSession(
        GlacierGraph compiledGraph,
        ExecutionPlan plan,
        Dictionary<string, long[]> inferredShapes,
        int foldedCount,
        IGraphBackend? backend)
    {
        _compiledGraph = compiledGraph;
        _plan = plan;
        InferredShapes = inferredShapes;
        FoldedNodeCount = foldedCount;
        _backend = backend;

        _initializers = new Dictionary<string, RuntimeTensor>(StringComparer.Ordinal);
        foreach (var kvp in compiledGraph.Initializers)
        {
            _initializers[kvp.Key] = RuntimeTensor.FromGlacierTensor(kvp.Value);
        }
    }

    public static GraphSession Compile(
        GlacierGraph graph,
        IGraphBackend? backend = null,
        bool enableConstantFolding = true)
    {
        int folded = 0;
        GlacierGraph working = graph;
        if (enableConstantFolding)
        {
            (working, folded) = ConstantFoldingPass.Run(graph);
        }

        var plan = BufferPlanner.Plan(working);
        var shapes = ShapeInferenceEngine.InferShapes(working, plan.TopologicalOrder);
        return new GraphSession(working, plan, shapes, folded, backend);
    }

    public static GraphSession Load(string modelPath, IGraphBackend? backend = null, bool enableConstantFolding = true)
        => Compile(ModelConverter.LoadAuto(modelPath), backend, enableConstantFolding);

    public Dictionary<string, RuntimeTensor> Run(IReadOnlyDictionary<string, RuntimeTensor> inputs)
    {
        var env = new Dictionary<string, RuntimeTensor>(_initializers, StringComparer.Ordinal);
        foreach (var kvp in inputs)
        {
            env[kvp.Key] = kvp.Value;
        }

        var ctx = new GraphExecutionContext
        {
            Graph = _compiledGraph,
            InferredShapes = InferredShapes,
            Pool = _pool
        };

        var order = _plan.TopologicalOrder;
        for (int step = 0; step < order.Count; step++)
        {
            var node = order[step];
            var nodeInputs = new List<RuntimeTensor?>(node.Inputs.Count);
            foreach (string inp in node.Inputs)
            {
                if (string.IsNullOrEmpty(inp))
                {
                    nodeInputs.Add(null);
                }
                else if (env.TryGetValue(inp, out var t))
                {
                    nodeInputs.Add(t);
                }
                else
                {
                    throw new KeyNotFoundException($"Missing tensor '{inp}' required by node '{node.Name}' ({node.OpType}).");
                }
            }

            RuntimeTensor?[]? backendOutputs = null;
            if (_backend is not null && _backend.CanExecute(node))
            {
                backendOutputs = new RuntimeTensor?[Math.Max(1, node.Outputs.Count)];
                if (_backend.TryExecute(node, nodeInputs, backendOutputs, ctx))
                {
                    BindOutputs(node, backendOutputs, env, step);
                    continue;
                }
            }

            var builtInOutputs = ExecuteBuiltInNode(node, nodeInputs);
            BindOutputs(node, builtInOutputs.ToArray(), env, step);
        }

        var result = new Dictionary<string, RuntimeTensor>(StringComparer.Ordinal);
        foreach (var outInfo in _compiledGraph.Outputs)
        {
            if (env.TryGetValue(outInfo.Name, out var rt))
            {
                result[outInfo.Name] = rt;
            }
        }
        if (result.Count == 0 && order.Count > 0)
        {
            var last = order[^1];
            foreach (string outName in last.Outputs)
            {
                if (env.TryGetValue(outName, out var rt)) result[outName] = rt;
            }
        }
        return result;
    }

    private void BindOutputs(GlacierNode node, RuntimeTensor?[] outputs, Dictionary<string, RuntimeTensor> env, int step)
    {
        for (int i = 0; i < node.Outputs.Count && i < outputs.Length; i++)
        {
            string outName = node.Outputs[i];
            if (!string.IsNullOrEmpty(outName) && outputs[i] is { } rt)
            {
                // Stage float32 intermediate activation through reusable BufferPool slot when applicable
                if (rt.DataType == GlacierDataType.Float32 &&
                    _plan.TensorBufferSlot.TryGetValue(outName, out int slotId) &&
                    rt.FloatData.Length > 0)
                {
                    float[] pooled = _pool.RentFloatSlot(slotId, rt.FloatData.Length);
                    rt.FloatData.CopyTo(pooled.AsSpan());
                    // Keep exact-length view if pooled buffer is larger
                    if (pooled.Length == rt.FloatData.Length)
                    {
                        rt.FloatData = pooled;
                    }
                }
                env[outName] = rt;
            }
        }

        // Free intermediate references whose last use was this step
        foreach (string inp in node.Inputs)
        {
            if (!string.IsNullOrEmpty(inp) &&
                !_initializers.ContainsKey(inp) &&
                _plan.TensorLastUseStep.TryGetValue(inp, out int lastStep) &&
                lastStep <= step)
            {
                env.Remove(inp);
            }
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
                // ONNX Clip can supply min/max as inputs[1], inputs[2] or as attributes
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

            case GlacierOpType.Gemm:
                return [LinalgAndConvOps.Gemm(inputs[0]!, inputs[1]!, inputs.Count > 2 ? inputs[2] : null, node)];

            case GlacierOpType.Conv:
            case GlacierOpType.DepthwiseConv:
                return [LinalgAndConvOps.Conv(inputs[0]!, inputs[1]!, inputs.Count > 2 ? inputs[2] : null, node)];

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
}
