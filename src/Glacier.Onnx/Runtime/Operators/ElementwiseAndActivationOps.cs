using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime.Operators;

public static class ElementwiseAndActivationOps
{
    public static long[] BroadcastShape(ReadOnlySpan<long> a, ReadOnlySpan<long> b)
    {
        int rank = Math.Max(a.Length, b.Length);
        long[] res = new long[rank];
        for (int i = 0; i < rank; i++)
        {
            long da = i < rank - a.Length ? 1 : a[i - (rank - a.Length)];
            long db = i < rank - b.Length ? 1 : b[i - (rank - b.Length)];
            if (da != db && da != 1 && db != 1)
            {
                throw new InvalidOperationException($"Incompatible broadcast shapes: [{string.Join(",", a.ToArray())}] vs [{string.Join(",", b.ToArray())}].");
            }
            res[i] = Math.Max(da, db);
        }
        return res;
    }

    public static RuntimeTensor BinaryBroadcast(GlacierOpType op, RuntimeTensor a, RuntimeTensor b)
    {
        long[] outShape = BroadcastShape(a.Shape, b.Shape);
        float[] fa = a.AsFloats();
        float[] fb = b.AsFloats();
        var outT = new RuntimeTensor(GlacierDataType.Float32, outShape);
        float[] dst = outT.FloatData;

        // Fast SIMD path when exact same shape
        if (a.Shape.SequenceEqual(b.Shape) && fa.Length == fb.Length)
        {
            switch (op)
            {
                case GlacierOpType.Add: SimdKernels.Add(fa, fb, dst); return outT;
                case GlacierOpType.Sub: SimdKernels.Sub(fa, fb, dst); return outT;
                case GlacierOpType.Mul: SimdKernels.Mul(fa, fb, dst); return outT;
                case GlacierOpType.Div: SimdKernels.Div(fa, fb, dst); return outT;
            }
        }

        // General NumPy broadcast stride indexing
        int rank = outShape.Length;
        long[] stridesA = ComputeBroadcastStrides(a.Shape, rank);
        long[] stridesB = ComputeBroadcastStrides(b.Shape, rank);
        long total = outT.ElementCount;

        for (long flat = 0; flat < total; flat++)
        {
            long rem = flat;
            long idxA = 0;
            long idxB = 0;
            for (int d = rank - 1; d >= 0; d--)
            {
                long coord = rem % outShape[d];
                rem /= outShape[d];
                idxA += coord * stridesA[d];
                idxB += coord * stridesB[d];
            }
            float va = fa[idxA];
            float vb = fb[idxB];
            dst[flat] = op switch
            {
                GlacierOpType.Add => va + vb,
                GlacierOpType.Sub => va - vb,
                GlacierOpType.Mul => va * vb,
                GlacierOpType.Div => va / vb,
                GlacierOpType.Pow => MathF.Pow(va, vb),
                GlacierOpType.Maximum => MathF.Max(va, vb),
                GlacierOpType.Minimum => MathF.Min(va, vb),
                _ => throw new NotSupportedException($"Unsupported binary op {op}")
            };
        }

        return outT;
    }

    private static long[] ComputeBroadcastStrides(long[] shape, int targetRank)
    {
        long[] strides = new long[targetRank];
        int offset = targetRank - shape.Length;
        long stride = 1;
        for (int d = targetRank - 1; d >= 0; d--)
        {
            long dim = d >= offset ? shape[d - offset] : 1;
            strides[d] = dim == 1 ? 0 : stride;
            stride *= dim;
        }
        return strides;
    }

    public static RuntimeTensor Unary(GlacierOpType op, RuntimeTensor x, GlacierNode node)
    {
        float[] src = x.AsFloats();
        var outT = new RuntimeTensor(GlacierDataType.Float32, x.Shape);
        float[] dst = outT.FloatData;

        switch (op)
        {
            case GlacierOpType.Relu:
                SimdKernels.Relu(src, dst);
                break;
            case GlacierOpType.Relu6:
                SimdKernels.Clip(src, dst, 0f, 6f);
                break;
            case GlacierOpType.Clip:
            {
                float min = node.Attributes.ContainsKey("min") ? node.GetFloat("min", float.NegativeInfinity) : float.NegativeInfinity;
                float max = node.Attributes.ContainsKey("max") ? node.GetFloat("max", float.PositiveInfinity) : float.PositiveInfinity;
                SimdKernels.Clip(src, dst, min, max);
                break;
            }
            case GlacierOpType.LeakyRelu:
                SimdKernels.LeakyRelu(src, dst, node.GetFloat("alpha", 0.01f));
                break;
            case GlacierOpType.Gelu:
                SimdKernels.Gelu(src, dst, node.GetString("approximate", "none").Equals("tanh", StringComparison.OrdinalIgnoreCase));
                break;
            case GlacierOpType.Sigmoid:
                SimdKernels.Sigmoid(src, dst);
                break;
            case GlacierOpType.Tanh:
                SimdKernels.Tanh(src, dst);
                break;
            case GlacierOpType.Silu:
                SimdKernels.Silu(src, dst);
                break;
            case GlacierOpType.HardSwish:
                SimdKernels.HardSwish(src, dst);
                break;
            case GlacierOpType.Neg:
                for (int i = 0; i < dst.Length; i++) dst[i] = -src[i];
                break;
            case GlacierOpType.Abs:
                for (int i = 0; i < dst.Length; i++) dst[i] = MathF.Abs(src[i]);
                break;
            case GlacierOpType.Sqrt:
                for (int i = 0; i < dst.Length; i++) dst[i] = MathF.Sqrt(src[i]);
                break;
            case GlacierOpType.Exp:
                for (int i = 0; i < dst.Length; i++) dst[i] = MathF.Exp(src[i]);
                break;
            case GlacierOpType.Log:
                for (int i = 0; i < dst.Length; i++) dst[i] = MathF.Log(src[i]);
                break;
            case GlacierOpType.Erf:
                for (int i = 0; i < dst.Length; i++) dst[i] = SimdKernels.Erf(src[i]);
                break;
            case GlacierOpType.Identity:
            case GlacierOpType.Dropout:
                return x.Clone();
            default:
                throw new NotSupportedException($"Unsupported unary op: {op}");
        }
        return outT;
    }

    public static RuntimeTensor Softmax(RuntimeTensor x, int axis = -1, float beta = 1.0f)
    {
        float[] src = x.AsFloats();
        var outT = new RuntimeTensor(GlacierDataType.Float32, x.Shape);
        float[] dst = outT.FloatData;

        if (x.Shape.Length == 0)
        {
            dst[0] = 1f;
            return outT;
        }

        int normAxis = axis < 0 ? axis + x.Shape.Length : axis;
        long outer = 1;
        for (int d = 0; d < normAxis; d++) outer *= x.Shape[d];
        long axisDim = x.Shape[normAxis];
        long inner = 1;
        for (int d = normAxis + 1; d < x.Shape.Length; d++) inner *= x.Shape[d];

        for (long o = 0; o < outer; o++)
        {
            for (long i = 0; i < inner; i++)
            {
                float maxVal = float.NegativeInfinity;
                for (long a = 0; a < axisDim; a++)
                {
                    float v = src[(o * axisDim + a) * inner + i] * beta;
                    if (v > maxVal) maxVal = v;
                }
                float sum = 0f;
                for (long a = 0; a < axisDim; a++)
                {
                    long idx = (o * axisDim + a) * inner + i;
                    float e = MathF.Exp(src[idx] * beta - maxVal);
                    dst[idx] = e;
                    sum += e;
                }
                float inv = 1f / sum;
                for (long a = 0; a < axisDim; a++)
                {
                    dst[(o * axisDim + a) * inner + i] *= inv;
                }
            }
        }
        return outT;
    }
}
