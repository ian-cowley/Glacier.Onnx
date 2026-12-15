using System.Buffers;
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
        var outT = new RuntimeTensor(GlacierDataType.Float32, outShape);
        BinaryBroadcastInto(op, a, b, outT);
        return outT;
    }

    internal static void BinaryBroadcastInto(GlacierOpType op, RuntimeTensor a, RuntimeTensor b, RuntimeTensor outT)
    {
        float[]? rentedA = null;
        float[]? rentedB = null;
        try
        {
            ReadOnlySpan<float> fa = LinalgAndConvOps.GetFloatSpan(a, ref rentedA);
            ReadOnlySpan<float> fb = LinalgAndConvOps.GetFloatSpan(b, ref rentedB);
            Span<float> dst = outT.FloatSpan;

            if (a.Shape.AsSpan().SequenceEqual(b.Shape) && fa.Length == fb.Length)
            {
                switch (op)
                {
                    case GlacierOpType.Add: SimdKernels.Add(fa, fb, dst); return;
                    case GlacierOpType.Sub: SimdKernels.Sub(fa, fb, dst); return;
                    case GlacierOpType.Mul: SimdKernels.Mul(fa, fb, dst); return;
                    case GlacierOpType.Div: SimdKernels.Div(fa, fb, dst); return;
                }
            }

            // Fast scalar broadcast or trailing-axis broadcast without per-element modulo loop
            if (fb.Length == 1)
            {
                float scalar = fb[0];
                for (int i = 0; i < dst.Length; i++)
                {
                    float va = fa[i];
                    dst[i] = ApplyBinary(op, va, scalar);
                }
                return;
            }
            if (fa.Length == 1)
            {
                float scalar = fa[0];
                for (int i = 0; i < dst.Length; i++)
                {
                    dst[i] = ApplyBinary(op, scalar, fb[i]);
                }
                return;
            }

            long[] outShape = outT.Shape;
            int rank = outShape.Length;
            Span<long> stridesA = stackalloc long[rank];
            Span<long> stridesB = stackalloc long[rank];
            ComputeBroadcastStrides(a.Shape, rank, stridesA);
            ComputeBroadcastStrides(b.Shape, rank, stridesB);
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
                dst[(int)flat] = ApplyBinary(op, fa[(int)idxA], fb[(int)idxB]);
            }
        }
        finally
        {
            if (rentedA is not null) ArrayPool<float>.Shared.Return(rentedA);
            if (rentedB is not null) ArrayPool<float>.Shared.Return(rentedB);
        }
    }

    private static float ApplyBinary(GlacierOpType op, float va, float vb) => op switch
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

    internal static void ComputeBroadcastStrides(long[] shape, int targetRank, Span<long> strides)
    {
        int offset = targetRank - shape.Length;
        long stride = 1;
        for (int d = targetRank - 1; d >= 0; d--)
        {
            long dim = d >= offset ? shape[d - offset] : 1;
            strides[d] = dim == 1 ? 0 : stride;
            stride *= dim;
        }
    }

    public static RuntimeTensor Unary(GlacierOpType op, RuntimeTensor x, GlacierNode node)
    {
        if (op is GlacierOpType.Identity or GlacierOpType.Dropout)
        {
            return x.Clone();
        }
        var outT = new RuntimeTensor(GlacierDataType.Float32, x.Shape);
        UnaryInto(op, x, node, outT);
        return outT;
    }

    internal static void UnaryInto(GlacierOpType op, RuntimeTensor x, GlacierNode node, RuntimeTensor outT)
    {
        if (op is GlacierOpType.Identity or GlacierOpType.Dropout)
        {
            switch (x.DataType)
            {
                case GlacierDataType.Float32: x.FloatSpan.CopyTo(outT.FloatSpan); return;
                case GlacierDataType.Float16: x.HalfSpan.CopyTo(outT.HalfSpan); return;
                case GlacierDataType.BFloat16: x.UShortSpan.CopyTo(outT.UShortSpan); return;
                case GlacierDataType.Int64: x.Int64Span.CopyTo(outT.Int64Span); return;
                case GlacierDataType.Int32: x.Int32Span.CopyTo(outT.Int32Span); return;
                default: x.ByteSpan.CopyTo(outT.ByteSpan); return;
            }
        }

        float[]? rented = null;
        try
        {
            ReadOnlySpan<float> src = LinalgAndConvOps.GetFloatSpan(x, ref rented);
            Span<float> dst = outT.FloatSpan;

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
                    SimdKernels.Exp(src, dst);
                    break;
                case GlacierOpType.Log:
                    for (int i = 0; i < dst.Length; i++) dst[i] = MathF.Log(src[i]);
                    break;
                case GlacierOpType.Erf:
                    for (int i = 0; i < dst.Length; i++) dst[i] = SimdKernels.Erf(src[i]);
                    break;
                default:
                    throw new NotSupportedException($"Unsupported unary op: {op}");
            }
        }
        finally
        {
            if (rented is not null) ArrayPool<float>.Shared.Return(rented);
        }
    }

    public static RuntimeTensor Softmax(RuntimeTensor x, int axis = -1, float beta = 1.0f)
    {
        var outT = new RuntimeTensor(GlacierDataType.Float32, x.Shape);
        SoftmaxInto(x, axis, beta, outT);
        return outT;
    }

    internal static void SoftmaxInto(RuntimeTensor x, int axis, float beta, RuntimeTensor outT)
    {
        float[]? rented = null;
        try
        {
            ReadOnlySpan<float> src = LinalgAndConvOps.GetFloatSpan(x, ref rented);
            Span<float> dst = outT.FloatSpan;

            if (x.Shape.Length == 0)
            {
                dst[0] = 1f;
                return;
            }

            int normAxis = axis < 0 ? axis + x.Shape.Length : axis;
            long outer = 1;
            for (int d = 0; d < normAxis; d++) outer *= x.Shape[d];
            int axisDim = (int)x.Shape[normAxis];
            long inner = 1;
            for (int d = normAxis + 1; d < x.Shape.Length; d++) inner *= x.Shape[d];

            if (inner == 1)
            {
                for (long o = 0; o < outer; o++)
                {
                    int rowOff = (int)(o * axisDim);
                    ReadOnlySpan<float> sRow = src.Slice(rowOff, axisDim);
                    Span<float> dRow = dst.Slice(rowOff, axisDim);
                    float maxVal = float.NegativeInfinity;
                    for (int a = 0; a < axisDim; a++)
                    {
                        float v = sRow[a] * beta;
                        if (v > maxVal) maxVal = v;
                    }
                    for (int a = 0; a < axisDim; a++) dRow[a] = sRow[a] * beta - maxVal;
                    SimdKernels.Exp(dRow, dRow);
                    float sum = SimdKernels.Sum(dRow);
                    float inv = 1f / sum;
                    for (int a = 0; a < axisDim; a++) dRow[a] *= inv;
                }
                return;
            }

            for (long o = 0; o < outer; o++)
            {
                for (long i = 0; i < inner; i++)
                {
                    float maxVal = float.NegativeInfinity;
                    for (long a = 0; a < axisDim; a++)
                    {
                        float v = src[(int)((o * axisDim + a) * inner + i)] * beta;
                        if (v > maxVal) maxVal = v;
                    }
                    float sum = 0f;
                    for (long a = 0; a < axisDim; a++)
                    {
                        int idx = (int)((o * axisDim + a) * inner + i);
                        float e = MathF.Exp(src[idx] * beta - maxVal);
                        dst[idx] = e;
                        sum += e;
                    }
                    float inv = 1f / sum;
                    for (long a = 0; a < axisDim; a++)
                    {
                        dst[(int)((o * axisDim + a) * inner + i)] *= inv;
                    }
                }
            }
        }
        finally
        {
            if (rented is not null) ArrayPool<float>.Shared.Return(rented);
        }
    }
}
