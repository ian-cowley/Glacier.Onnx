using System.Runtime.InteropServices;
using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime;

/// <summary>
/// Compile-time optimization pass that evaluates subgraphs whose inputs are purely constants/initializers
/// and folds them directly into <see cref="GlacierGraph.Initializers"/>.
/// </summary>
public static class ConstantFoldingPass
{
    public static (GlacierGraph FoldedGraph, int FoldedNodeCount) Run(GlacierGraph source)
    {
        var graph = new GlacierGraph
        {
            Name = source.Name,
            SourceFormat = source.SourceFormat
        };
        foreach (var kvp in source.Metadata) graph.Metadata[kvp.Key] = kvp.Value;
        graph.Inputs.AddRange(source.Inputs);
        graph.Outputs.AddRange(source.Outputs);
        foreach (var kvp in source.Initializers) graph.Initializers[kvp.Key] = kvp.Value;

        var constEnv = new Dictionary<string, RuntimeTensor>(StringComparer.Ordinal);
        foreach (var kvp in source.Initializers)
        {
            constEnv[kvp.Key] = RuntimeTensor.FromGlacierTensor(kvp.Value);
        }

        int foldedCount = 0;
        var graphOutputSet = new HashSet<string>(source.Outputs.Select(static o => o.Name), StringComparer.Ordinal);

        foreach (var node in BufferPlanner.TopologicalSort(source))
        {
            if (node.OpType == GlacierOpType.Constant && node.Outputs.Count == 1)
            {
                if (node.Attributes.TryGetValue("value", out var valAttr) && valAttr.TensorValue is { } ct)
                {
                    graph.Initializers[node.Outputs[0]] = ct;
                    constEnv[node.Outputs[0]] = RuntimeTensor.FromGlacierTensor(ct);
                    foldedCount++;
                    continue;
                }
            }

            // Can fold if node has >=1 input, all non-empty inputs are constants, and it doesn't directly define a raw graph output
            bool allInputsConst = node.Inputs.Count > 0 &&
                                  node.Inputs.All(inp => string.IsNullOrEmpty(inp) || constEnv.ContainsKey(inp));
            bool producesGraphOutput = node.Outputs.Any(graphOutputSet.Contains);

            if (allInputsConst && !producesGraphOutput && node.OpType != GlacierOpType.Custom)
            {
                try
                {
                    var nodeInputs = node.Inputs.Select(inp => string.IsNullOrEmpty(inp) ? null : constEnv[inp]).ToList();
                    var outs = GraphSession.ExecuteBuiltInNode(node, nodeInputs);
                    if (outs.Count == node.Outputs.Count)
                    {
                        for (int i = 0; i < node.Outputs.Count; i++)
                        {
                            string outName = node.Outputs[i];
                            if (outs[i] is { } rt)
                            {
                                constEnv[outName] = rt;
                                graph.Initializers[outName] = ToGlacierTensor(outName, rt);
                            }
                        }
                        foldedCount++;
                        continue;
                    }
                }
                catch
                {
                    // Keep node in runtime graph if folding fails
                }
            }

            graph.Nodes.Add(node);
        }

        return (graph, foldedCount);
    }

    private static GlacierTensor ToGlacierTensor(string name, RuntimeTensor rt)
    {
        byte[] raw = rt.DataType switch
        {
            GlacierDataType.Float32 => MemoryMarshal.AsBytes(rt.FloatData.AsSpan()).ToArray(),
            GlacierDataType.Float64 => MemoryMarshal.AsBytes(rt.DoubleData.AsSpan()).ToArray(),
            GlacierDataType.Int64 => MemoryMarshal.AsBytes(rt.Int64Data.AsSpan()).ToArray(),
            GlacierDataType.Int32 => MemoryMarshal.AsBytes(rt.Int32Data.AsSpan()).ToArray(),
            GlacierDataType.Int8 or GlacierDataType.UInt8 or GlacierDataType.Bool => [.. rt.ByteData],
            _ => []
        };
        return new GlacierTensor
        {
            Name = name,
            DataType = rt.DataType,
            Shape = [.. rt.Shape],
            RawData = raw,
            QuantScales = [.. rt.QuantScales],
            QuantZeroPoints = [.. rt.QuantZeroPoints],
            QuantizedAxis = rt.QuantizedAxis
        };
    }
}
