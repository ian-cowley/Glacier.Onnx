using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime;

/// <summary>
/// Pool for reusing intermediate float[]/byte[] buffers across non-overlapping tensor lifetimes.
/// </summary>
public sealed class BufferPool
{
    private readonly Dictionary<int, float[]> _floatSlots = new();
    public int AllocatedSlots => _floatSlots.Count;

    public float[] RentFloatSlot(int slotId, int requiredLength)
    {
        if (!_floatSlots.TryGetValue(slotId, out float[]? buf) || buf.Length < requiredLength)
        {
            buf = new float[requiredLength];
            _floatSlots[slotId] = buf;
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
            // Release dead slots from prior steps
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

        return new ExecutionPlan
        {
            TopologicalOrder = order,
            TensorLastUseStep = lastUse,
            TensorBufferSlot = slotAssignments,
            TotalBufferSlots = nextSlotId,
            PeakLiveBuffers = peakLive
        };
    }
}
