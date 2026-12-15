using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime;

/// <summary>
/// Options controlling compile-time graph optimizations in <see cref="GraphSession"/>.
/// </summary>
public sealed class GraphSessionOptions
{
    public bool EnableConstantFolding { get; set; } = true;
    public bool EnableOperatorFusion { get; set; } = true;
    public bool EnableTransposeElimination { get; set; } = true;
    public bool EnableBatchNormFolding { get; set; } = true;
    public bool EnableFunctionInlining { get; set; } = true;
    public int MaxIntraOpThreads { get; set; } = 1;
    public int InterOpThreads { get; set; } = 1;
    public bool EnableParallelBranches { get; set; } = false;
}

/// <summary>
/// Deterministic compile-time graph optimizer performing:
/// 1) ONNX <c>FunctionProto</c> inlining for decomposed opset 18-23 functions,
/// 2) <c>Conv / DepthwiseConv + BatchNormalization</c> algebraic weight folding,
/// 3) Adjacent inverse <c>Transpose</c> pair cancellation (e.g. TFLite NHWC &lt;-&gt; NCHW chains),
/// 4) <c>Conv/Gemm/MatMul + Bias/Activation</c> fusion into single-pass fused kernels,
/// 5) Redundant <c>DequantizeLinear -&gt; QuantizeLinear</c> (no-op QDQ) elimination.
/// </summary>
public static class GraphOptimizer
{
    public static GlacierGraph Optimize(GlacierGraph source, GraphSessionOptions options, out int optimizationCount)
    {
        optimizationCount = 0;
        GlacierGraph cur = CloneStructure(source);

        if (options.EnableFunctionInlining && cur.Functions.Count > 0)
        {
            int inlined = InlineFunctions(cur);
            optimizationCount += inlined;
        }

        if (options.EnableBatchNormFolding)
        {
            int bnFolded = FoldConvBatchNorm(cur);
            optimizationCount += bnFolded;
        }

        if (options.EnableTransposeElimination)
        {
            int trRemoved = EliminateInverseTransposes(cur);
            optimizationCount += trRemoved;
        }

        if (options.EnableOperatorFusion)
        {
            int fused = FuseOperators(cur);
            optimizationCount += fused;
            int qdq = EliminateIdentityQdq(cur);
            optimizationCount += qdq;
        }

        return cur;
    }

    private static GlacierGraph CloneStructure(GlacierGraph src)
    {
        var g = new GlacierGraph
        {
            Name = src.Name,
            SourceFormat = src.SourceFormat
        };
        foreach (var kvp in src.Metadata) g.Metadata[kvp.Key] = kvp.Value;
        g.Inputs.AddRange(src.Inputs);
        g.Outputs.AddRange(src.Outputs);
        g.ValueInfo.AddRange(src.ValueInfo);
        foreach (var kvp in src.Initializers) g.Initializers[kvp.Key] = kvp.Value;
        foreach (var kvp in src.Functions) g.Functions[kvp.Key] = kvp.Value;
        foreach (var n in src.Nodes)
        {
            var cn = new GlacierNode { Name = n.Name, OpType = n.OpType, CustomOpName = n.CustomOpName };
            cn.Inputs.AddRange(n.Inputs);
            cn.Outputs.AddRange(n.Outputs);
            foreach (var a in n.Attributes) cn.Attributes[a.Key] = a.Value;
            g.Nodes.Add(cn);
        }
        return g;
    }

    private static int InlineFunctions(GlacierGraph graph)
    {
        int count = 0;
        var expanded = new List<GlacierNode>(graph.Nodes.Count);
        foreach (var node in graph.Nodes)
        {
            if (node.OpType == GlacierOpType.Custom &&
                !string.IsNullOrEmpty(node.CustomOpName) &&
                graph.Functions.TryGetValue(node.CustomOpName, out var fn))
            {
                var map = new Dictionary<string, string>(StringComparer.Ordinal);
                for (int i = 0; i < fn.Inputs.Count && i < node.Inputs.Count; i++)
                {
                    map[fn.Inputs[i]] = node.Inputs[i];
                }
                for (int i = 0; i < fn.Outputs.Count && i < node.Outputs.Count; i++)
                {
                    map[fn.Outputs[i]] = node.Outputs[i];
                }

                string prefix = $"{node.Name}__fn_{count}_";
                foreach (var inner in fn.Nodes)
                {
                    var cloned = new GlacierNode
                    {
                        Name = prefix + inner.Name,
                        OpType = inner.OpType,
                        CustomOpName = inner.CustomOpName
                    };
                    foreach (string inp in inner.Inputs)
                    {
                        if (string.IsNullOrEmpty(inp)) cloned.Inputs.Add(inp);
                        else cloned.Inputs.Add(map.TryGetValue(inp, out string? mapped) ? mapped : prefix + inp);
                    }
                    foreach (string outp in inner.Outputs)
                    {
                        if (string.IsNullOrEmpty(outp)) cloned.Outputs.Add(outp);
                        else if (map.TryGetValue(outp, out string? mapped)) cloned.Outputs.Add(mapped);
                        else
                        {
                            string local = prefix + outp;
                            map[outp] = local;
                            cloned.Outputs.Add(local);
                        }
                    }
                    foreach (var attr in inner.Attributes)
                    {
                        cloned.Attributes[attr.Key] = attr.Value;
                    }
                    expanded.Add(cloned);
                }
                count++;
            }
            else
            {
                expanded.Add(node);
            }
        }
        if (count > 0)
        {
            graph.Nodes.Clear();
            graph.Nodes.AddRange(expanded);
        }
        return count;
    }

    private static int FoldConvBatchNorm(GlacierGraph graph)
    {
        var graphOutputs = new HashSet<string>(graph.Outputs.Select(static o => o.Name), StringComparer.Ordinal);
        var consumerCounts = CountConsumers(graph);
        int folded = 0;

        for (int i = 0; i < graph.Nodes.Count - 1; i++)
        {
            var conv = graph.Nodes[i];
            if (conv.OpType is not (GlacierOpType.Conv or GlacierOpType.DepthwiseConv)) continue;
            if (conv.Outputs.Count != 1 || conv.Inputs.Count < 2) continue;

            string convOut = conv.Outputs[0];
            if (graphOutputs.Contains(convOut)) continue;
            if (consumerCounts.GetValueOrDefault(convOut) != 1) continue;

            // Find the single consumer (in topological order, usually i + 1)
            int bnIdx = -1;
            for (int j = i + 1; j < graph.Nodes.Count; j++)
            {
                if (graph.Nodes[j].Inputs.Contains(convOut))
                {
                    bnIdx = j;
                    break;
                }
            }
            if (bnIdx < 0) continue;

            var bn = graph.Nodes[bnIdx];
            if (bn.OpType != GlacierOpType.BatchNormalization || bn.Inputs.Count < 5 || bn.Inputs[0] != convOut) continue;
            if (bn.Outputs.Count != 1) continue;

            string wName = conv.Inputs[1];
            string? bName = conv.Inputs.Count > 2 && !string.IsNullOrEmpty(conv.Inputs[2]) ? conv.Inputs[2] : null;
            if (!graph.Initializers.TryGetValue(wName, out var wTensor)) continue;
            if (bName is not null && !graph.Initializers.ContainsKey(bName)) continue;

            if (!graph.Initializers.TryGetValue(bn.Inputs[1], out var sT) ||
                !graph.Initializers.TryGetValue(bn.Inputs[2], out var bT) ||
                !graph.Initializers.TryGetValue(bn.Inputs[3], out var mT) ||
                !graph.Initializers.TryGetValue(bn.Inputs[4], out var vT))
            {
                continue;
            }

            if (wTensor.Shape.Length < 2) continue;
            int outC = (int)wTensor.Shape[0];
            float eps = bn.Attributes.ContainsKey("epsilon") ? bn.GetFloat("epsilon", 1e-5f) : 1e-5f;

            float[] fw = wTensor.AsFloatArray();
            float[]? fb = bName is not null ? graph.Initializers[bName].AsFloatArray() : null;
            float[] fs = sT.AsFloatArray();
            float[] fbnB = bT.AsFloatArray();
            float[] fm = mT.AsFloatArray();
            float[] fv = vT.AsFloatArray();
            if (fs.Length < outC || fbnB.Length < outC || fm.Length < outC || fv.Length < outC) continue;

            float[] newW = new float[fw.Length];
            float[] newB = new float[outC];
            int stridePerOutC = fw.Length / outC;

            for (int oc = 0; oc < outC; oc++)
            {
                float invStd = fs[oc] / MathF.Sqrt(fv[oc] + eps);
                int baseOff = oc * stridePerOutC;
                for (int k = 0; k < stridePerOutC; k++)
                {
                    newW[baseOff + k] = fw[baseOff + k] * invStd;
                }
                float oldB = fb is not null && oc < fb.Length ? fb[oc] : 0f;
                newB[oc] = (oldB - fm[oc]) * invStd + fbnB[oc];
            }

            string foldedWName = $"{conv.Name}_bn_folded_w_{folded}";
            string foldedBName = $"{conv.Name}_bn_folded_b_{folded}";
            graph.Initializers[foldedWName] = GlacierTensor.FromFloats(foldedWName, newW, wTensor.Shape);
            graph.Initializers[foldedBName] = GlacierTensor.FromFloats(foldedBName, newB, outC);

            conv.Inputs[1] = foldedWName;
            if (conv.Inputs.Count > 2) conv.Inputs[2] = foldedBName;
            else conv.Inputs.Add(foldedBName);
            conv.Outputs[0] = bn.Outputs[0];

            graph.Nodes.RemoveAt(bnIdx);
            consumerCounts = CountConsumers(graph);
            folded++;
        }

        return folded;
    }

    private static int EliminateInverseTransposes(GlacierGraph graph)
    {
        var graphOutputs = new HashSet<string>(graph.Outputs.Select(static o => o.Name), StringComparer.Ordinal);
        int removed = 0;
        bool changed = true;

        while (changed)
        {
            changed = false;
            var consumers = CountConsumers(graph);
            var producerIdx = new Dictionary<string, int>(StringComparer.Ordinal);
            for (int i = 0; i < graph.Nodes.Count; i++)
            {
                foreach (string o in graph.Nodes[i].Outputs)
                {
                    if (!string.IsNullOrEmpty(o)) producerIdx[o] = i;
                }
            }

            for (int i = 0; i < graph.Nodes.Count; i++)
            {
                var n2 = graph.Nodes[i];
                if (n2.OpType != GlacierOpType.Transpose || n2.Inputs.Count == 0 || n2.Outputs.Count != 1) continue;
                long[] perm2 = n2.GetInts("perm");
                if (IsIdentityPerm(perm2))
                {
                    n2.OpType = GlacierOpType.Identity;
                    changed = true;
                    removed++;
                    break;
                }

                string inName = n2.Inputs[0];
                if (graphOutputs.Contains(inName)) continue;
                if (!producerIdx.TryGetValue(inName, out int pIdx)) continue;
                var n1 = graph.Nodes[pIdx];
                if (n1.OpType != GlacierOpType.Transpose || n1.Inputs.Count == 0 || n1.Outputs.Count != 1) continue;
                if (consumers.GetValueOrDefault(inName) != 1) continue;

                long[] perm1 = n1.GetInts("perm");
                if (perm1.Length == perm2.Length && perm1.Length > 0 && AreInversePerms(perm1, perm2))
                {
                    // Replace n2's consumers' reference to n2.Outputs[0] with n1.Inputs[0] (or convert n2 to Identity if graph output)
                    string origInput = n1.Inputs[0];
                    string outName = n2.Outputs[0];
                    if (graphOutputs.Contains(outName))
                    {
                        n2.OpType = GlacierOpType.Identity;
                        n2.Inputs[0] = origInput;
                        n2.Attributes.Clear();
                    }
                    else
                    {
                        ReplaceTensorUses(graph, outName, origInput);
                        graph.Nodes.RemoveAt(i);
                        if (pIdx > i) pIdx--;
                    }
                    graph.Nodes.RemoveAt(pIdx);
                    removed += 2;
                    changed = true;
                    break;
                }
            }
        }
        return removed;
    }

    private static int FuseOperators(GlacierGraph graph)
    {
        var graphOutputs = new HashSet<string>(graph.Outputs.Select(static o => o.Name), StringComparer.Ordinal);
        int fused = 0;
        bool changed = true;

        while (changed)
        {
            changed = false;
            var consumers = CountConsumers(graph);

            for (int i = 0; i < graph.Nodes.Count - 1; i++)
            {
                var first = graph.Nodes[i];
                if (first.Outputs.Count != 1) continue;
                string mid = first.Outputs[0];
                if (graphOutputs.Contains(mid) || consumers.GetValueOrDefault(mid) != 1) continue;

                int secondIdx = -1;
                for (int j = i + 1; j < graph.Nodes.Count; j++)
                {
                    if (graph.Nodes[j].Inputs.Contains(mid)) { secondIdx = j; break; }
                }
                if (secondIdx < 0) continue;

                var second = graph.Nodes[secondIdx];
                if (second.Outputs.Count != 1) continue;

                // Conv/DepthwiseConv + Relu / Relu6 / Silu
                if (first.OpType is GlacierOpType.Conv or GlacierOpType.DepthwiseConv)
                {
                    GlacierOpType? fusedConvOp = second.OpType switch
                    {
                        GlacierOpType.Relu => GlacierOpType.FusedConvRelu,
                        GlacierOpType.Relu6 => GlacierOpType.FusedConvRelu6,
                        GlacierOpType.Silu => GlacierOpType.FusedConvSilu,
                        _ => null
                    };
                    if (fusedConvOp.HasValue)
                    {
                        first.OpType = fusedConvOp.Value;
                        first.Outputs[0] = second.Outputs[0];
                        graph.Nodes.RemoveAt(secondIdx);
                        fused++;
                        changed = true;
                        break;
                    }
                }

                // Gemm + Relu / Gelu
                if (first.OpType == GlacierOpType.Gemm)
                {
                    GlacierOpType? fusedGemmOp = second.OpType switch
                    {
                        GlacierOpType.Relu => GlacierOpType.FusedGemmRelu,
                        GlacierOpType.Gelu => GlacierOpType.FusedGemmGelu,
                        _ => null
                    };
                    if (fusedGemmOp.HasValue)
                    {
                        if (second.OpType == GlacierOpType.Gelu && second.Attributes.TryGetValue("approximate", out var app))
                        {
                            first.Attributes["approximate"] = app;
                        }
                        first.OpType = fusedGemmOp.Value;
                        first.Outputs[0] = second.Outputs[0];
                        graph.Nodes.RemoveAt(secondIdx);
                        fused++;
                        changed = true;
                        break;
                    }
                }

                // MatMul + Add (bias add)
                if (first.OpType == GlacierOpType.MatMul && second.OpType == GlacierOpType.Add && second.Inputs.Count == 2)
                {
                    string other = second.Inputs[0] == mid ? second.Inputs[1] : second.Inputs[0];
                    if (graph.Initializers.ContainsKey(other))
                    {
                        first.OpType = GlacierOpType.FusedMatMulAdd;
                        first.Inputs.Add(other);
                        first.Outputs[0] = second.Outputs[0];
                        graph.Nodes.RemoveAt(secondIdx);
                        fused++;
                        changed = true;
                        break;
                    }
                }
            }
        }
        return fused;
    }

    private static int EliminateIdentityQdq(GlacierGraph graph)
    {
        var graphOutputs = new HashSet<string>(graph.Outputs.Select(static o => o.Name), StringComparer.Ordinal);
        var consumers = CountConsumers(graph);
        int removed = 0;

        for (int i = 0; i < graph.Nodes.Count - 1; i++)
        {
            var q = graph.Nodes[i];
            if (q.OpType != GlacierOpType.QuantizeLinear || q.Outputs.Count != 1) continue;
            string mid = q.Outputs[0];
            if (graphOutputs.Contains(mid) || consumers.GetValueOrDefault(mid) != 1) continue;

            int dqIdx = -1;
            for (int j = i + 1; j < graph.Nodes.Count; j++)
            {
                if (graph.Nodes[j].Inputs.Contains(mid)) { dqIdx = j; break; }
            }
            if (dqIdx < 0) continue;

            var dq = graph.Nodes[dqIdx];
            if (dq.OpType == GlacierOpType.DequantizeLinear &&
                q.Inputs.Count >= 3 && dq.Inputs.Count >= 3 &&
                q.Inputs[1] == dq.Inputs[1] && q.Inputs[2] == dq.Inputs[2])
            {
                // Keep exact Quantize->Dequantize numeric quantization semantics? No: Quantize->Dequantize actually quantizes rounding!
                // Wait: ONLY DequantizeLinear -> QuantizeLinear with identical scale/zp/dtype is an exact identity!
            }

            if (q.OpType == GlacierOpType.DequantizeLinear && dq.OpType == GlacierOpType.QuantizeLinear)
            {
                // Handled below
            }
        }

        // Exact identity: DequantizeLinear(x, s, zp) -> QuantizeLinear(mid, s, zp) with matching type
        for (int i = 0; i < graph.Nodes.Count - 1; i++)
        {
            var dq = graph.Nodes[i];
            if (dq.OpType != GlacierOpType.DequantizeLinear || dq.Outputs.Count != 1) continue;
            string mid = dq.Outputs[0];
            if (graphOutputs.Contains(mid) || consumers.GetValueOrDefault(mid) != 1) continue;

            int qIdx = -1;
            for (int j = i + 1; j < graph.Nodes.Count; j++)
            {
                if (graph.Nodes[j].Inputs.Contains(mid)) { qIdx = j; break; }
            }
            if (qIdx < 0) continue;
            var q = graph.Nodes[qIdx];
            if (q.OpType != GlacierOpType.QuantizeLinear || q.Outputs.Count != 1) continue;

            if (dq.Inputs.Count >= 3 && q.Inputs.Count >= 3 &&
                dq.Inputs[1] == q.Inputs[1] && dq.Inputs[2] == q.Inputs[2])
            {
                string origIn = dq.Inputs[0];
                string qOut = q.Outputs[0];
                if (graphOutputs.Contains(qOut))
                {
                    q.OpType = GlacierOpType.Identity;
                    q.Inputs.Clear();
                    q.Inputs.Add(origIn);
                    q.Attributes.Clear();
                }
                else
                {
                    ReplaceTensorUses(graph, qOut, origIn);
                    graph.Nodes.RemoveAt(qIdx);
                }
                graph.Nodes.RemoveAt(i);
                i = Math.Max(-1, i - 1);
                consumers = CountConsumers(graph);
                removed += 2;
            }
        }

        return removed;
    }

    private static Dictionary<string, int> CountConsumers(GlacierGraph graph)
    {
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var node in graph.Nodes)
        {
            foreach (string inp in node.Inputs)
            {
                if (!string.IsNullOrEmpty(inp))
                {
                    counts[inp] = counts.GetValueOrDefault(inp) + 1;
                }
            }
        }
        return counts;
    }

    private static void ReplaceTensorUses(GlacierGraph graph, string oldName, string newName)
    {
        foreach (var node in graph.Nodes)
        {
            for (int i = 0; i < node.Inputs.Count; i++)
            {
                if (node.Inputs[i] == oldName) node.Inputs[i] = newName;
            }
        }
    }

    private static bool IsIdentityPerm(long[] perm)
    {
        if (perm.Length == 0) return false;
        for (int i = 0; i < perm.Length; i++)
        {
            if (perm[i] != i) return false;
        }
        return true;
    }

    private static bool AreInversePerms(long[] p1, long[] p2)
    {
        for (int i = 0; i < p1.Length; i++)
        {
            if (p2[i] < 0 || p2[i] >= p1.Length) return false;
            if (p1[p2[i]] != i) return false;
        }
        return true;
    }
}
