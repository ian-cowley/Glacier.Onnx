using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime;

/// <summary>
/// Multi-dtype pool reusing intermediate tensor buffers across non-overlapping tensor lifetimes.
/// </summary>
public sealed class BufferPool
{
    private readonly Dictionary<int, float[]> _floatSlots = new();
    private readonly Dictionary<int, byte[]> _byteSlots = new();
    private readonly Dictionary<int, long[]> _int64Slots = new();
    private readonly Dictionary<int, int[]> _int32Slots = new();
    private readonly Dictionary<int, Half[]> _halfSlots = new();
    private readonly Dictionary<int, ushort[]> _ushortSlots = new();
    private readonly Dictionary<int, double[]> _doubleSlots = new();

    public int AllocatedSlots =>
        _floatSlots.Count + _byteSlots.Count + _int64Slots.Count +
        _int32Slots.Count + _halfSlots.Count + _ushortSlots.Count + _doubleSlots.Count;

    public float[] RentFloatSlot(int slotId, int requiredLength)
        => Rent(_floatSlots, slotId, requiredLength);

    public byte[] RentByteSlot(int slotId, int requiredLength)
        => Rent(_byteSlots, slotId, requiredLength);

    public long[] RentInt64Slot(int slotId, int requiredLength)
        => Rent(_int64Slots, slotId, requiredLength);

    public int[] RentInt32Slot(int slotId, int requiredLength)
        => Rent(_int32Slots, slotId, requiredLength);

    public Half[] RentHalfSlot(int slotId, int requiredLength)
        => Rent(_halfSlots, slotId, requiredLength);

    public ushort[] RentUShortSlot(int slotId, int requiredLength)
        => Rent(_ushortSlots, slotId, requiredLength);

    public double[] RentDoubleSlot(int slotId, int requiredLength)
        => Rent(_doubleSlots, slotId, requiredLength);

    private static T[] Rent<T>(Dictionary<int, T[]> dict, int slotId, int requiredLength)
    {
        if (!dict.TryGetValue(slotId, out T[]? buf) || buf.Length < requiredLength)
        {
            buf = new T[requiredLength];
            dict[slotId] = buf;
        }
        return buf;
    }
}

public sealed class ExecutionPlan
{
    public required List<GlacierNode> TopologicalOrder { get; init; }
    public required Dictionary<string, int> TensorLastUseStep { get; init; }
    public required Dictionary<string, int> TensorBufferSlot { get; init; }
    public required int TotalBufferSlots { get; init; }
    public required int PeakLiveBuffers { get; init; }

    /// <summary>
    /// Flat unified slot table indices for zero-allocation <see cref="ExecutionWorkspace"/> runs:
    /// slots [0 .. TotalBufferSlots-1] are pooled intermediate activations;
    /// slots [TotalBufferSlots .. TotalUnifiedSlots-1] are dedicated input/output/initializer slots.
    /// </summary>
    public Dictionary<string, int> UnifiedSlotByName { get; init; } = new(StringComparer.Ordinal);
    public int TotalUnifiedSlots { get; init; }
    public int[][] StepInputSlots { get; init; } = [];
    public int[][] StepOutputSlots { get; init; } = [];
    public int[] InputSlots { get; init; } = [];
    public int[] OutputSlots { get; init; } = [];
}

/// <summary>
/// Topological sorter (Kahn's algorithm) + liveness-based buffer slot planner for zero-waste activation buffer reuse.
/// </summary>
public static class BufferPlanner
{
    public static List<GlacierNode> TopologicalSort(GlacierGraph graph)
    {
        int n = graph.Nodes.Count;
        var producerOf = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < n; i++)
        {
            foreach (string outName in graph.Nodes[i].Outputs)
            {
                if (!string.IsNullOrEmpty(outName))
                {
                    producerOf[outName] = i;
                }
            }
        }

        int[] inDegree = new int[n];
        var adj = new List<int>[n];
        for (int i = 0; i < n; i++) adj[i] = [];

        for (int i = 0; i < n; i++)
        {
            var seen = new HashSet<int>();
            foreach (string inp in graph.Nodes[i].Inputs)
            {
                if (!string.IsNullOrEmpty(inp) && producerOf.TryGetValue(inp, out int prodIdx) && prodIdx != i && seen.Add(prodIdx))
                {
                    adj[prodIdx].Add(i);
                    inDegree[i]++;
                }
            }
        }

        var queue = new Queue<int>();
        for (int i = 0; i < n; i++)
        {
            if (inDegree[i] == 0) queue.Enqueue(i);
        }

        var sorted = new List<GlacierNode>(n);
        while (queue.Count > 0)
        {
            int u = queue.Dequeue();
            sorted.Add(graph.Nodes[u]);
            foreach (int v in adj[u])
            {
                if (--inDegree[v] == 0) queue.Enqueue(v);
            }
        }

        if (sorted.Count != n)
        {
            throw new InvalidOperationException("Cycle detected in GlacierGraph; topological sort failed.");
        }
        return sorted;
    }

    public static ExecutionPlan Plan(GlacierGraph graph)
    {
        var order = TopologicalSort(graph);
        var lastUse = new Dictionary<string, int>(StringComparer.Ordinal);
        var outputSet = new HashSet<string>(graph.Outputs.Select(static o => o.Name), StringComparer.Ordinal);
        var fixedTensors = new HashSet<string>(graph.Inputs.Select(static i => i.Name), StringComparer.Ordinal);
        foreach (string k in graph.Initializers.Keys) fixedTensors.Add(k);

        for (int step = 0; step < order.Count; step++)
        {
            foreach (string inp in order[step].Inputs)
            {
                if (!string.IsNullOrEmpty(inp)) lastUse[inp] = step;
            }
            foreach (string outp in order[step].Outputs)
            {
                if (!string.IsNullOrEmpty(outp) && !lastUse.ContainsKey(outp))
                {
                    lastUse[outp] = outputSet.Contains(outp) ? order.Count : step;
                }
            }
        }
        foreach (string o in outputSet)
        {
            lastUse[o] = order.Count;
        }

        // Greedy liveness interval coloring for intermediate activations
        var slotAssignments = new Dictionary<string, int>(StringComparer.Ordinal);
        var activeSlots = new List<(string TensorName, int SlotId, int DieAfterStep)>();
        var freeSlots = new Stack<int>();
        int nextSlotId = 0;
        int peakLive = 0;

        for (int step = 0; step < order.Count; step++)
        {
            for (int i = activeSlots.Count - 1; i >= 0; i--)
            {
                if (activeSlots[i].DieAfterStep < step)
                {
                    freeSlots.Push(activeSlots[i].SlotId);
                    activeSlots.RemoveAt(i);
                }
            }

            foreach (string outp in order[step].Outputs)
            {
                if (string.IsNullOrEmpty(outp) || fixedTensors.Contains(outp) || outputSet.Contains(outp))
                {
                    continue;
                }
                int slot = freeSlots.Count > 0 ? freeSlots.Pop() : nextSlotId++;
                slotAssignments[outp] = slot;
                int dieStep = lastUse.TryGetValue(outp, out int lu) ? lu : step;
                activeSlots.Add((outp, slot, dieStep));
            }
            if (activeSlots.Count > peakLive) peakLive = activeSlots.Count;
        }

        // Assign unified slot IDs for zero-alloc ExecutionWorkspace indexing
        var unifiedSlots = new Dictionary<string, int>(slotAssignments, StringComparer.Ordinal);
        int unifiedCount = nextSlotId;

        int AssignFixed(string name)
        {
            if (string.IsNullOrEmpty(name)) return -1;
            if (!unifiedSlots.TryGetValue(name, out int idx))
            {
                idx = unifiedCount++;
                unifiedSlots[name] = idx;
            }
            return idx;
        }

        int[] inputSlots = new int[graph.Inputs.Count];
        for (int i = 0; i < graph.Inputs.Count; i++) inputSlots[i] = AssignFixed(graph.Inputs[i].Name);

        foreach (string initName in graph.Initializers.Keys) AssignFixed(initName);

        int[] outputSlots = new int[graph.Outputs.Count];
        for (int i = 0; i < graph.Outputs.Count; i++) outputSlots[i] = AssignFixed(graph.Outputs[i].Name);

        var stepInSlots = new int[order.Count][];
        var stepOutSlots = new int[order.Count][];
        for (int step = 0; step < order.Count; step++)
        {
            var node = order[step];
            int[] inArr = new int[node.Inputs.Count];
            for (int i = 0; i < node.Inputs.Count; i++)
            {
                inArr[i] = string.IsNullOrEmpty(node.Inputs[i]) ? -1 : AssignFixed(node.Inputs[i]);
            }
            stepInSlots[step] = inArr;

            int[] outArr = new int[node.Outputs.Count];
            for (int i = 0; i < node.Outputs.Count; i++)
            {
                outArr[i] = string.IsNullOrEmpty(node.Outputs[i]) ? -1 : AssignFixed(node.Outputs[i]);
            }
            stepOutSlots[step] = outArr;
        }

        return new ExecutionPlan
        {
            TopologicalOrder = order,
            TensorLastUseStep = lastUse,
            TensorBufferSlot = slotAssignments,
            TotalBufferSlots = nextSlotId,
            PeakLiveBuffers = peakLive,
            UnifiedSlotByName = unifiedSlots,
            TotalUnifiedSlots = unifiedCount,
            StepInputSlots = stepInSlots,
            StepOutputSlots = stepOutSlots,
            InputSlots = inputSlots,
            OutputSlots = outputSlots
        };
    }
}
