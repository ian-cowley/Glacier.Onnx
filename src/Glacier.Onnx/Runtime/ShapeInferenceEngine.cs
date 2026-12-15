using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime.Operators;

namespace Glacier.Onnx.Runtime;

public static class ShapeInferenceEngine
{
    public static Dictionary<string, long[]> InferShapes(
        GlacierGraph graph,
        IReadOnlyList<GlacierNode> topoOrder,
        IReadOnlyDictionary<string, long[]>? concreteInputShapes = null)
    {
        var shapes = new Dictionary<string, long[]>(StringComparer.Ordinal);
        foreach (var vi in graph.Inputs)
        {
            if (concreteInputShapes is not null && concreteInputShapes.TryGetValue(vi.Name, out var concrete))
            {
                shapes[vi.Name] = [.. concrete];
            }
            else
            {
                shapes[vi.Name] = [.. vi.Shape];
            }
        }
        foreach (var kvp in graph.Initializers)
        {
            shapes[kvp.Key] = [.. kvp.Value.Shape];
        }

        foreach (var node in topoOrder)
        {
            if (node.Outputs.Count == 0) continue;
            long[]?[] inShapes = new long[]?[node.Inputs.Count];
            for (int i = 0; i < node.Inputs.Count; i++)
            {
                string n = node.Inputs[i];
                inShapes[i] = !string.IsNullOrEmpty(n) && shapes.TryGetValue(n, out var s) ? s : null;
            }
            InferNodeOutputShapes(graph, node, inShapes, shapes);
        }
        return shapes;
    }

    private static void InferNodeOutputShapes(
        GlacierGraph graph,
        GlacierNode node,
        long[]?[] inShapes,
        Dictionary<string, long[]> shapes)
    {
        long[]? s0 = inShapes.Length > 0 ? inShapes[0] : null;
        string out0 = node.Outputs[0];

        switch (node.OpType)
        {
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
            case GlacierOpType.Softmax:
            case GlacierOpType.Clip:
            case GlacierOpType.Neg:
            case GlacierOpType.Abs:
            case GlacierOpType.Sqrt:
            case GlacierOpType.Exp:
            case GlacierOpType.Log:
            case GlacierOpType.Erf:
            case GlacierOpType.Cast:
            case GlacierOpType.BatchNormalization:
            case GlacierOpType.LayerNormalization:
            case GlacierOpType.RMSNormalization:
            case GlacierOpType.GroupNormalization:
            case GlacierOpType.InstanceNormalization:
            case GlacierOpType.RotaryEmbedding:
            case GlacierOpType.Not:
            case GlacierOpType.CumSum:
            case GlacierOpType.Trilu:
            case GlacierOpType.QuantizeLinear:
            case GlacierOpType.DequantizeLinear:
            case GlacierOpType.QRelu:
            case GlacierOpType.QRelu6:
            case GlacierOpType.QLeakyRelu:
            case GlacierOpType.QSigmoid:
            case GlacierOpType.QTanh:
            case GlacierOpType.QSoftmax:
                if (s0 is not null) shapes[out0] = [.. s0];
                break;

            case GlacierOpType.Add:
            case GlacierOpType.Sub:
            case GlacierOpType.Mul:
            case GlacierOpType.Div:
            case GlacierOpType.Pow:
            case GlacierOpType.Maximum:
            case GlacierOpType.Minimum:
            case GlacierOpType.Equal:
            case GlacierOpType.Greater:
            case GlacierOpType.Less:
            case GlacierOpType.And:
            case GlacierOpType.Or:
            case GlacierOpType.QLinearAdd:
                if (s0 is not null && inShapes.Length > 1 && inShapes[1] is { } s1 &&
                    s0.All(static d => d >= 0) && s1.All(static d => d >= 0))
                {
                    shapes[out0] = ElementwiseAndActivationOps.BroadcastShape(s0, s1);
                }
                else if (s0 is not null)
                {
                    shapes[out0] = [.. s0];
                }
                break;

            case GlacierOpType.Where:
                if (inShapes.Length >= 3 && inShapes[0] is { } sc && inShapes[1] is { } sx && inShapes[2] is { } sy &&
                    sc.All(static d => d >= 0) && sx.All(static d => d >= 0) && sy.All(static d => d >= 0))
                {
                    shapes[out0] = ElementwiseAndActivationOps.BroadcastShape(sc, ElementwiseAndActivationOps.BroadcastShape(sx, sy));
                }
                break;

            case GlacierOpType.MatMul:
            case GlacierOpType.FusedMatMulAdd:
            case GlacierOpType.QLinearMatMul:
            case GlacierOpType.MatMulNBits:
            {
                if (s0 is null || inShapes.Length < 2 || inShapes[1] is null) break;
                if (node.OpType == GlacierOpType.MatMulNBits)
                {
                    long nCols = node.GetInt("N", inShapes[1]![0]);
                    shapes[out0] = s0.Length >= 2 ? [.. s0[..^1], nCols] : [nCols];
                    break;
                }
                var sb = inShapes[1]!;
                bool transB = node.GetInt("transB", 0) != 0;
                long n = transB && sb.Length >= 2 ? sb[^2] : sb[^1];
                shapes[out0] = s0.Length == 1 ? [n] : [.. s0[..^1], n];
                break;
            }

            case GlacierOpType.Gemm:
            case GlacierOpType.FusedGemmRelu:
            case GlacierOpType.FusedGemmGelu:
            {
                if (s0 is null || inShapes.Length < 2 || inShapes[1] is null) break;
                var sb = inShapes[1]!;
                bool transA = node.GetInt("transA", 0) != 0;
                bool transB = node.GetInt("transB", 0) != 0;
                long m = transA && s0.Length >= 2 ? s0[1] : s0[0];
                long n = transB && sb.Length >= 2 ? sb[0] : (sb.Length >= 2 ? sb[1] : 1);
                shapes[out0] = [m, n];
                break;
            }

            case GlacierOpType.Flatten:
            {
                if (s0 is null) break;
                int axis = (int)node.GetInt("axis", 1);
                if (axis < 0) axis += s0.Length;
                long d0 = 1, d1 = 1;
                for (int i = 0; i < axis && i < s0.Length; i++) d0 = s0[i] < 0 || d0 < 0 ? -1 : d0 * s0[i];
                for (int i = axis; i < s0.Length; i++) d1 = s0[i] < 0 || d1 < 0 ? -1 : d1 * s0[i];
                shapes[out0] = [d0, d1];
                break;
            }

            case GlacierOpType.Transpose:
            {
                if (s0 is null) break;
                long[] perm = node.GetInts("perm");
                shapes[out0] = perm.Length == s0.Length ? perm.Select(p => s0[p]).ToArray() : s0.Reverse().ToArray();
                break;
            }

            case GlacierOpType.Reshape:
            {
                if (s0 is null || node.Inputs.Count < 2 || !graph.Initializers.TryGetValue(node.Inputs[1], out var st)) break;
                long[] target = st.AsInt64Array();
                long total = s0.All(static d => d >= 0) ? s0.Aggregate(1L, static (a, b) => a * b) : -1;
                if (total >= 0)
                {
                    long[] resolved = new long[target.Length];
                    int inferIdx = -1;
                    long known = 1;
                    for (int i = 0; i < target.Length; i++)
                    {
                        long d = target[i] == 0 && i < s0.Length ? s0[i] : target[i];
                        if (d == -1) { inferIdx = i; resolved[i] = 1; }
                        else { resolved[i] = d; known *= d; }
                    }
                    if (inferIdx >= 0 && known > 0) resolved[inferIdx] = total / known;
                    shapes[out0] = resolved;
                }
                else
                {
                    shapes[out0] = target;
                }
                break;
            }

            case GlacierOpType.Concat:
            {
                if (s0 is null) break;
                int normAxis = (int)node.GetInt("axis", 0);
                if (normAxis < 0) normAxis += s0.Length;
                long[] outS = [.. s0];
                long sumDim = 0;
                bool valid = true;
                foreach (var ins in inShapes)
                {
                    if (ins is null || ins.Length != s0.Length || ins[normAxis] < 0) { valid = false; break; }
                    sumDim += ins[normAxis];
                }
                if (valid)
                {
                    outS[normAxis] = sumDim;
                    shapes[out0] = outS;
                }
                break;
            }

            case GlacierOpType.Split:
            {
                if (s0 is null) break;
                int normAxis = (int)node.GetInt("axis", 0);
                if (normAxis < 0) normAxis += s0.Length;
                long[]? splitSizes = node.Inputs.Count > 1 && graph.Initializers.TryGetValue(node.Inputs[1], out var spT)
                    ? spT.AsInt64Array()
                    : (node.Attributes.ContainsKey("split") ? node.GetInts("split") : null);
                int parts = node.Outputs.Count;
                for (int i = 0; i < parts; i++)
                {
                    long[] partS = [.. s0];
                    if (splitSizes is { Length: > 0 } && i < splitSizes.Length) partS[normAxis] = splitSizes[i];
                    else if (s0[normAxis] >= 0) partS[normAxis] = s0[normAxis] / parts;
                    shapes[node.Outputs[i]] = partS;
                }
                break;
            }

            case GlacierOpType.Shape:
                if (s0 is not null) shapes[out0] = [s0.Length];
                break;

            case GlacierOpType.GlobalAveragePool:
            case GlacierOpType.GlobalMaxPool:
            case GlacierOpType.QLinearGlobalAveragePool:
                if (s0 is not null && s0.Length >= 2)
                {
                    shapes[out0] = [s0[0], s0[1], .. Enumerable.Repeat(1L, s0.Length - 2)];
                }
                break;

            case GlacierOpType.MaxPool:
            case GlacierOpType.AveragePool:
            case GlacierOpType.QMaxPool:
            case GlacierOpType.QAveragePool:
                if (s0 is not null && s0.Length == 4 && s0.All(static d => d > 0))
                {
                    shapes[out0] = PoolingAndNormOps.InferPool2DOutShape(s0, node);
                }
                break;

            case GlacierOpType.Conv:
            case GlacierOpType.DepthwiseConv:
            case GlacierOpType.FusedConvRelu:
            case GlacierOpType.FusedConvRelu6:
            case GlacierOpType.FusedConvSilu:
            case GlacierOpType.QLinearConv:
            {
                if (s0 is null || inShapes.Length < 2 || inShapes[1] is null || s0.Length < 4 || inShapes[1]!.Length < 4) break;
                var sw = inShapes[1]!;
                if (s0[2] < 0 || s0[3] < 0)
                {
                    shapes[out0] = [s0[0], sw[0], -1, -1];
                    break;
                }
                shapes[out0] = LinalgAndConvOps.InferConvOutShape(s0, sw, node, is1D: false);
                break;
            }

            case GlacierOpType.ConvTranspose:
                if (s0 is not null && inShapes.Length >= 2 && inShapes[1] is { } swCt && s0.Length == 4 && s0.All(static d => d > 0))
                {
                    shapes[out0] = LinalgAndConvOps.InferConvTransposeOutShape(s0, swCt, node);
                }
                break;

            case GlacierOpType.Attention:
            case GlacierOpType.GroupQueryAttention:
            case GlacierOpType.MultiHeadAttention:
                if (s0 is not null)
                {
                    shapes[out0] = [.. s0];
                }
                break;
        }
    }
}
