using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime.Operators;

namespace Glacier.Onnx.Runtime;

public static class ShapeInferenceEngine
{
    public static Dictionary<string, long[]> InferShapes(GlacierGraph graph, IReadOnlyList<GlacierNode> topoOrder)
    {
        var shapes = new Dictionary<string, long[]>(StringComparer.Ordinal);
        foreach (var vi in graph.Inputs)
        {
            shapes[vi.Name] = [.. vi.Shape];
        }
        foreach (var kvp in graph.Initializers)
        {
            shapes[kvp.Key] = [.. kvp.Value.Shape];
        }

        foreach (var node in topoOrder)
        {
            if (node.Outputs.Count == 0) continue;
            long[]?[] inShapes = node.Inputs.Select(n => !string.IsNullOrEmpty(n) && shapes.TryGetValue(n, out var s) ? s : null).ToArray();
            long[]? inferred = InferNodeOutputShape(node, inShapes);
            if (inferred is not null)
            {
                shapes[node.Outputs[0]] = inferred;
            }
        }
        return shapes;
    }

    private static long[]? InferNodeOutputShape(GlacierNode node, long[]?[] inShapes)
    {
        if (inShapes.Length == 0) return null;
        var s0 = inShapes[0];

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
            case GlacierOpType.QuantizeLinear:
            case GlacierOpType.DequantizeLinear:
            case GlacierOpType.QRelu:
            case GlacierOpType.QRelu6:
            case GlacierOpType.QLeakyRelu:
            case GlacierOpType.QSigmoid:
            case GlacierOpType.QTanh:
            case GlacierOpType.QSoftmax:
                return s0 is not null ? [.. s0] : null;

            case GlacierOpType.Add:
            case GlacierOpType.Sub:
            case GlacierOpType.Mul:
            case GlacierOpType.Div:
            case GlacierOpType.Pow:
            case GlacierOpType.Maximum:
            case GlacierOpType.Minimum:
            case GlacierOpType.QLinearAdd:
                if (s0 is not null && inShapes.Length > 1 && inShapes[1] is { } s1 &&
                    s0.All(static d => d >= 0) && s1.All(static d => d >= 0))
                {
                    return ElementwiseAndActivationOps.BroadcastShape(s0, s1);
                }
                return s0 is not null ? [.. s0] : null;

            case GlacierOpType.MatMul:
            case GlacierOpType.QLinearMatMul:
            {
                if (s0 is null || inShapes.Length < 2 || inShapes[1] is null) return null;
                var sb = inShapes[1]!;
                bool transB = node.GetInt("transB", 0) != 0;
                long n = transB && sb.Length >= 2 ? sb[^2] : sb[^1];
                if (s0.Length == 1) return [n];
                return [.. s0[..^1], n];
            }

            case GlacierOpType.Gemm:
            {
                if (s0 is null || inShapes.Length < 2 || inShapes[1] is null) return null;
                var sb = inShapes[1]!;
                bool transA = node.GetInt("transA", 0) != 0;
                bool transB = node.GetInt("transB", 0) != 0;
                long m = transA && s0.Length >= 2 ? s0[1] : s0[0];
                long n = transB && sb.Length >= 2 ? sb[0] : (sb.Length >= 2 ? sb[1] : 1);
                return [m, n];
            }

            case GlacierOpType.Flatten:
            {
                if (s0 is null) return null;
                int axis = (int)node.GetInt("axis", 1);
                if (axis < 0) axis += s0.Length;
                long d0 = 1, d1 = 1;
                for (int i = 0; i < axis && i < s0.Length; i++) d0 = s0[i] < 0 || d0 < 0 ? -1 : d0 * s0[i];
                for (int i = axis; i < s0.Length; i++) d1 = s0[i] < 0 || d1 < 0 ? -1 : d1 * s0[i];
                return [d0, d1];
            }

            case GlacierOpType.Transpose:
            {
                if (s0 is null) return null;
                long[] perm = node.GetInts("perm");
                if (perm.Length == s0.Length)
                {
                    return perm.Select(p => s0[p]).ToArray();
                }
                return s0.Reverse().ToArray();
            }

            case GlacierOpType.GlobalAveragePool:
            case GlacierOpType.GlobalMaxPool:
            case GlacierOpType.QLinearGlobalAveragePool:
                if (s0 is null || s0.Length < 2) return null;
                return [s0[0], s0[1], .. Enumerable.Repeat(1L, s0.Length - 2)];

            case GlacierOpType.Conv:
            case GlacierOpType.DepthwiseConv:
            case GlacierOpType.QLinearConv:
            {
                if (s0 is null || inShapes.Length < 2 || inShapes[1] is null || s0.Length < 4 || inShapes[1]!.Length < 4)
                    return null;
                var sw = inShapes[1]!;
                long outC = sw[0];
                if (s0[2] < 0 || s0[3] < 0) return [s0[0], outC, -1, -1];
                long[] strides = node.GetInts("strides", [1, 1]);
                long[] dil = node.GetInts("dilations", [1, 1]);
                long[] pads = node.GetInts("pads", [0, 0, 0, 0]);
                string autoPad = node.GetString("auto_pad", "NOTSET");
                long sH = strides[0], sW = strides[1];
                if (autoPad is "SAME_UPPER" or "SAME_LOWER")
                {
                    return [s0[0], outC, (s0[2] + sH - 1) / sH, (s0[3] + sW - 1) / sW];
                }
                long effKH = dil[0] * (sw[2] - 1) + 1;
                long effKW = dil[1] * (sw[3] - 1) + 1;
                long outH = (s0[2] + pads[0] + pads[2] - effKH) / sH + 1;
                long outW = (s0[3] + pads[1] + pads[3] - effKW) / sW + 1;
                return [s0[0], outC, outH, outW];
            }

            default:
                return null;
        }
    }
}
