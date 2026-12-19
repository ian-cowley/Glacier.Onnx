using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime;

/// <summary>
/// Pre-packed constant quantized B weight matrix (K-contiguous, pre-summed, optionally 0x80-shifted for VNNI)
/// built once during <see cref="GraphSession"/> compilation to eliminate per-inference weight packing.
/// </summary>
internal sealed class PreparedQuantizedWeight
{
    public readonly int K;
    public readonly int N;
    public readonly GlacierDataType BType;
    public readonly byte[] BPacked;
    public readonly byte[]? BXor0x80;
    public readonly int[] SumB;
    public readonly int[] BZpArr;
    public readonly float[] BScales;

    public PreparedQuantizedWeight(
        ReadOnlySpan<byte> bRaw,
        GlacierDataType bType,
        int k,
        int n,
        bool transB,
        float[] bScales,
        long[] bZps)
    {
        K = k;
        N = n;
        BType = bType;
        BScales = [.. bScales];
        BPacked = new byte[n * k];
        if (transB)
        {
            bRaw.Slice(0, n * k).CopyTo(BPacked);
        }
        else
        {
            QuantizedKernels.PackTransposeB(bRaw.Slice(0, k * n), BPacked, k, n);
        }

        SumB = new int[n];
        unsafe
        {
            fixed (byte* pB = BPacked)
            {
                for (int j = 0; j < n; j++)
                {
                    SumB[j] = QuantizedKernels.SumBytes(pB + j * k, k, bType);
                }
            }
        }

        bool perChannel = bScales.Length > 1;
        BZpArr = new int[n];
        for (int j = 0; j < n; j++)
        {
            BZpArr[j] = (int)(perChannel && j < bZps.Length ? bZps[j] : (bZps.Length > 0 ? bZps[0] : 0));
        }

        if (bType == GlacierDataType.UInt8)
        {
            BXor0x80 = new byte[n * k];
            QuantizedKernels.Xor0x80(BPacked, BXor0x80);
        }
    }

    public static PreparedQuantizedWeight PrepareForMatMul(RuntimeTensor b, float[] bScales, long[] bZps, bool transB)
    {
        int k = transB ? (int)b.Shape[1] : (int)b.Shape[0];
        int n = transB ? (int)b.Shape[0] : (int)b.Shape[1];
        return new PreparedQuantizedWeight(b.ByteSpan, b.DataType, k, n, transB, bScales, bZps);
    }
}

/// <summary>
/// Per-tensor and per-channel INT8/UINT8 affine quantized kernels with hardware-accelerated
/// AVX-512 VNNI / AVX-VNNI / AVX2 MultiplyAddAdjacent / ARM64 DotProduct paths and bit-exact scalar fallback.
/// </summary>
public static unsafe class QuantizedKernels
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static byte QuantizeByte(float value, float scale, long zeroPoint, GlacierDataType targetType)
    {
        if (scale == 0f || !float.IsFinite(scale))
        {
            throw new ArgumentOutOfRangeException(nameof(scale), scale, "Quantization scale must be finite and non-zero.");
        }
        int qMin = targetType == GlacierDataType.Int8 ? -128 : 0;
        int qMax = targetType == GlacierDataType.Int8 ? 127 : 255;
        double scaled = Math.Round((double)value / scale, MidpointRounding.ToEven);
        double qDouble = double.IsNaN(scaled) ? zeroPoint : scaled + zeroPoint;
        if (qDouble <= qMin) return targetType == GlacierDataType.Int8 ? unchecked((byte)(sbyte)qMin) : (byte)qMin;
        if (qDouble >= qMax) return targetType == GlacierDataType.Int8 ? unchecked((byte)(sbyte)qMax) : (byte)qMax;
        int q = (int)qDouble;
        return targetType == GlacierDataType.Int8 ? unchecked((byte)(sbyte)q) : (byte)q;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static byte RequantizePrecomputed(int acc, float effScale, float effBias, int yZp, GlacierDataType targetType)
    {
        float scaled = acc * effScale + effBias;
        int q = (int)MathF.Round(scaled, MidpointRounding.ToEven) + yZp;
        if (targetType == GlacierDataType.Int8)
        {
            q = Math.Clamp(q, -128, 127);
            return unchecked((byte)(sbyte)q);
        }
        q = Math.Clamp(q, 0, 255);
        return (byte)q;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int ReadQuantValue(byte raw, GlacierDataType dt)
        => dt == GlacierDataType.Int8 ? (sbyte)raw : raw;

    public static RuntimeTensor QuantizeLinear(
        RuntimeTensor input,
        float[] scales,
        long[] zeroPoints,
        int axis,
        GlacierDataType outType)
    {
        float[] src = input.AsFloats();
        var output = new RuntimeTensor(outType, input.Shape)
        {
            QuantScales = [.. scales],
            QuantZeroPoints = [.. zeroPoints],
            QuantizedAxis = axis
        };

        if (scales.Length == 1 || axis < 0 || input.Shape.Length == 0)
        {
            float s = scales[0];
            int zp = zeroPoints.Length > 0 ? (int)zeroPoints[0] : 0;
            float invS = 1f / s;
            _ = invS;
            QuantizeSpanPerTensor(src, output.ByteData, s, zp, outType);
            return output;
        }

        int normAxis = axis < 0 ? axis + input.Shape.Length : axis;
        long outer = 1;
        for (int d = 0; d < normAxis; d++) outer *= input.Shape[d];
        long axisDim = input.Shape[normAxis];
        long inner = 1;
        for (int d = normAxis + 1; d < input.Shape.Length; d++) inner *= input.Shape[d];

        for (long o = 0; o < outer; o++)
        {
            for (long c = 0; c < axisDim; c++)
            {
                float s = scales[c];
                long zp = c < zeroPoints.Length ? zeroPoints[c] : 0;
                long baseIdx = (o * axisDim + c) * inner;
                for (long k = 0; k < inner; k++)
                {
                    int idx = (int)(baseIdx + k);
                    output.ByteData[idx] = QuantizeByte(src[idx], s, zp, outType);
                }
            }
        }
        return output;
    }

    private static void QuantizeSpanPerTensor(ReadOnlySpan<float> src, Span<byte> dst, float scale, int zp, GlacierDataType outType)
    {
        if (dst.Length < src.Length)
        {
            throw new ArgumentException($"Destination span ({dst.Length}) is smaller than source span ({src.Length}).", nameof(dst));
        }
        if (scale == 0f || !float.IsFinite(scale))
        {
            throw new ArgumentOutOfRangeException(nameof(scale), scale, "Quantization scale must be finite and non-zero.");
        }

        int i = 0;
        int n = src.Length;
        if (Avx2.IsSupported && n >= 8 && zp is >= -1_000_000 and <= 1_000_000)
        {
            var vScale = Vector256.Create(scale);
            var vZp = Vector256.Create(zp);
            int qMin = outType == GlacierDataType.Int8 ? -128 : 0;
            int qMax = outType == GlacierDataType.Int8 ? 127 : 255;
            var vMin = Vector256.Create(qMin);
            var vMax = Vector256.Create(qMax);
            var vMinF = Vector256.Create((float)qMin - zp - 1f);
            var vMaxF = Vector256.Create((float)qMax - zp + 1f);
            var vZeroF = Vector256<float>.Zero;
            Span<int> tmp = stackalloc int[8];

            fixed (float* pSrc = src)
            fixed (byte* pDst = dst)
            {
                for (; i <= n - 8; i += 8)
                {
                    Vector256<float> vf = Avx.LoadVector256(pSrc + i);
                    Vector256<float> vdiv = Avx.Divide(vf, vScale);
                    Vector256<float> notNan = Avx.Compare(vdiv, vdiv, FloatComparisonMode.OrderedEqualNonSignaling);
                    vdiv = Avx.BlendVariable(vZeroF, vdiv, notNan);
                    vdiv = Avx.Min(Avx.Max(vdiv, vMinF), vMaxF);
                    Vector256<int> vq = Avx.ConvertToVector256Int32(vdiv);
                    vq = Avx2.Add(vq, vZp);
                    vq = Avx2.Min(Avx2.Max(vq, vMin), vMax);
                    fixed (int* pTmp = tmp)
                    {
                        Avx.Store(pTmp, vq);
                    }
                    for (int t = 0; t < 8; t++) pDst[i + t] = unchecked((byte)tmp[t]);
                }
            }
        }
        for (; i < n; i++)
        {
            dst[i] = QuantizeByte(src[i], scale, zp, outType);
        }
    }

    public static RuntimeTensor DequantizeLinear(
        RuntimeTensor input,
        float[] scales,
        long[] zeroPoints,
        int axis)
    {
        var output = new RuntimeTensor(GlacierDataType.Float32, input.Shape);
        int len = (int)input.ElementCount;

        if (scales.Length == 1 || axis < 0 || input.Shape.Length == 0)
        {
            float s = scales[0];
            long zp = zeroPoints.Length > 0 ? zeroPoints[0] : 0;
            if (input.DataType == GlacierDataType.Int32)
            {
                for (int i = 0; i < len; i++) output.FloatData[i] = (input.Int32Data[i] - zp) * s;
            }
            else
            {
                DequantizeSpanPerTensor(input.ByteData.AsSpan(0, len), output.FloatData, input.DataType, s, (int)zp);
            }
            return output;
        }

        int normAxis = axis < 0 ? axis + input.Shape.Length : axis;
        long outer = 1;
        for (int d = 0; d < normAxis; d++) outer *= input.Shape[d];
        long axisDim = input.Shape[normAxis];
        long inner = 1;
        for (int d = normAxis + 1; d < input.Shape.Length; d++) inner *= input.Shape[d];

        for (long o = 0; o < outer; o++)
        {
            for (long c = 0; c < axisDim; c++)
            {
                float s = scales[c];
                long zp = c < zeroPoints.Length ? zeroPoints[c] : 0;
                long baseIdx = (o * axisDim + c) * inner;
                for (long k = 0; k < inner; k++)
                {
                    int idx = (int)(baseIdx + k);
                    if (input.DataType == GlacierDataType.Int32)
                    {
                        output.FloatData[idx] = (input.Int32Data[idx] - zp) * s;
                    }
                    else
                    {
                        int q = ReadQuantValue(input.ByteData[idx], input.DataType);
                        output.FloatData[idx] = (q - zp) * s;
                    }
                }
            }
        }
        return output;
    }

    private static void DequantizeSpanPerTensor(ReadOnlySpan<byte> src, Span<float> dst, GlacierDataType dt, float scale, int zp)
    {
        int i = 0;
        int n = src.Length;
        if (Avx2.IsSupported && n >= 8)
        {
            var vScale = Vector256.Create(scale);
            var vZp = Vector256.Create(zp);
            fixed (byte* pSrc = src)
            fixed (float* pDst = dst)
            {
                for (; i <= n - 8; i += 8)
                {
                    Vector128<byte> v8 = Vector128.Create(
                        pSrc[i], pSrc[i + 1], pSrc[i + 2], pSrc[i + 3],
                        pSrc[i + 4], pSrc[i + 5], pSrc[i + 6], pSrc[i + 7],
                        0, 0, 0, 0, 0, 0, 0, 0);
                    Vector256<int> v32 = dt == GlacierDataType.Int8
                        ? Avx2.ConvertToVector256Int32(v8.AsSByte())
                        : Avx2.ConvertToVector256Int32(v8);
                    Vector256<int> diff = Avx2.Subtract(v32, vZp);
                    Vector256<float> res = Avx.Multiply(Avx.ConvertToVector256Single(diff), vScale);
                    Avx.Store(pDst + i, res);
                }
            }
        }
        for (; i < n; i++)
        {
            dst[i] = (ReadQuantValue(src[i], dt) - zp) * scale;
        }
    }

    public static RuntimeTensor QLinearMatMul(
        RuntimeTensor a, float aScale, long aZp,
        RuntimeTensor b, float[] bScales, long[] bZps,
        RuntimeTensor? bias,
        float yScale, long yZp,
        GlacierDataType outType,
        bool transB = false)
    {
        int aRows = a.Shape.Length >= 2 ? (int)a.Shape[^2] : 1;
        int aCols = (int)a.Shape[^1];
        int bRows = b.Shape.Length >= 2 ? (int)b.Shape[^2] : (int)b.Shape[0];
        int bCols = b.Shape.Length >= 2 ? (int)b.Shape[^1] : 1;

        int m = aRows;
        int k = aCols;
        int n = transB ? bRows : bCols;

        long[] outShape = a.Shape.Length >= 2 ? [.. a.Shape[..^1], n] : [n];
        var output = new RuntimeTensor(outType, outShape)
        {
            QuantScales = [yScale],
            QuantZeroPoints = [yZp]
        };

        int[]? biasInt32 = bias?.DataType == GlacierDataType.Int32 ? bias.Int32Data : null;
        float[]? biasFloat = bias is not null && biasInt32 is null ? bias.AsFloats() : null;

        byte[]? rentedB = null;
        ReadOnlySpan<byte> bKContig;
        if (transB)
        {
            bKContig = b.ByteData.AsSpan(0, n * k);
        }
        else
        {
            rentedB = ArrayPool<byte>.Shared.Rent(n * k);
            PackTransposeB(b.ByteData.AsSpan(0, k * n), rentedB.AsSpan(0, n * k), k, n);
            bKContig = rentedB.AsSpan(0, n * k);
        }

        try
        {
            QLinearMatMulPackedB(
                a.ByteData.AsSpan(0, m * k), a.DataType, aScale, [aZp],
                bKContig, b.DataType, bScales, bZps,
                biasInt32 ?? ReadOnlySpan<int>.Empty, biasFloat ?? ReadOnlySpan<float>.Empty,
                output.ByteData.AsSpan(0, m * n), outType, yScale, (int)yZp,
                m, k, n);
        }
        finally
        {
            if (rentedB is not null)
            {
                ArrayPool<byte>.Shared.Return(rentedB);
            }
        }
        return output;
    }

    internal static void QLinearMatMulInto(
        RuntimeTensor a, float aScale, long aZp,
        RuntimeTensor b, float[] bScales, long[] bZps,
        RuntimeTensor? bias,
        float yScale, long yZp,
        GlacierDataType outType,
        bool transB,
        RuntimeTensor dst,
        PreparedQuantizedWeight? preparedB = null)
    {
        int m = a.Shape.Length >= 2 ? (int)a.Shape[^2] : 1;
        int k = (int)a.Shape[^1];
        int bRows = b.Shape.Length >= 2 ? (int)b.Shape[^2] : (int)b.Shape[0];
        int bCols = b.Shape.Length >= 2 ? (int)b.Shape[^1] : 1;
        int n = transB ? bRows : bCols;

        dst.QuantScales = dst.QuantScales.Length == 1 ? dst.QuantScales : new float[1];
        dst.QuantScales[0] = yScale;
        dst.QuantZeroPoints = dst.QuantZeroPoints.Length == 1 ? dst.QuantZeroPoints : new long[1];
        dst.QuantZeroPoints[0] = yZp;

        ReadOnlySpan<int> biasInt32 = bias?.DataType == GlacierDataType.Int32 ? bias.Int32Span : ReadOnlySpan<int>.Empty;
        float[]? rentedBiasF = null;
        ReadOnlySpan<float> biasFloat = ReadOnlySpan<float>.Empty;
        if (bias is not null && bias.DataType != GlacierDataType.Int32)
        {
            if (bias.DataType == GlacierDataType.Float32)
            {
                biasFloat = bias.FloatSpan;
            }
            else
            {
                rentedBiasF = ArrayPool<float>.Shared.Rent((int)bias.ElementCount);
                bias.CopyFloatsTo(rentedBiasF);
                biasFloat = rentedBiasF.AsSpan(0, (int)bias.ElementCount);
            }
        }

        byte[]? rentedB = null;
        try
        {
            ReadOnlySpan<byte> bKContig;
            if (preparedB is not null)
            {
                bKContig = preparedB.BPacked;
            }
            else if (transB)
            {
                bKContig = b.ByteSpan[..(n * k)];
            }
            else
            {
                rentedB = ArrayPool<byte>.Shared.Rent(n * k);
                PackTransposeB(b.ByteSpan[..(k * n)], rentedB.AsSpan(0, n * k), k, n);
                bKContig = rentedB.AsSpan(0, n * k);
            }

            Span<long> aZpSpan = stackalloc long[1];
            aZpSpan[0] = aZp;
            QLinearMatMulPackedB(
                a.ByteSpan[..(m * k)], a.DataType, aScale, aZpSpan,
                bKContig, b.DataType, bScales, bZps,
                biasInt32, biasFloat,
                dst.ByteSpan[..(m * n)], outType, yScale, (int)yZp,
                m, k, n,
                dstTransposedOutCBySpatial: false,
                preparedB: preparedB);
        }
        finally
        {
            if (rentedB is not null) ArrayPool<byte>.Shared.Return(rentedB);
            if (rentedBiasF is not null) ArrayPool<float>.Shared.Return(rentedBiasF);
        }
    }

    internal static RuntimeTensor QLinearMatMulScalar(
        RuntimeTensor a, float aScale, long aZp,
        RuntimeTensor b, float[] bScales, long[] bZps,
        RuntimeTensor? bias,
        float yScale, long yZp,
        GlacierDataType outType,
        bool transB = false)
    {
        int aRows = a.Shape.Length >= 2 ? (int)a.Shape[^2] : 1;
        int aCols = (int)a.Shape[^1];
        int bRows = b.Shape.Length >= 2 ? (int)b.Shape[^2] : (int)b.Shape[0];
        int bCols = b.Shape.Length >= 2 ? (int)b.Shape[^1] : 1;

        int m = aRows;
        int k = aCols;
        int n = transB ? bRows : bCols;

        long[] outShape = a.Shape.Length >= 2 ? [.. a.Shape[..^1], n] : [n];
        var output = new RuntimeTensor(outType, outShape)
        {
            QuantScales = [yScale],
            QuantZeroPoints = [yZp]
        };

        bool perChannel = bScales.Length > 1;
        int[]? biasInt32 = bias?.DataType == GlacierDataType.Int32 ? bias.Int32Data : null;
        float[]? biasFloat = bias is not null && biasInt32 is null ? bias.AsFloats() : null;

        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                int acc = 0;
                int bZp = (int)(perChannel && j < bZps.Length ? bZps[j] : (bZps.Length > 0 ? bZps[0] : 0));
                float bScale = perChannel && j < bScales.Length ? bScales[j] : bScales[0];

                for (int kk = 0; kk < k; kk++)
                {
                    int qa = ReadQuantValue(a.ByteData[i * k + kk], a.DataType) - (int)aZp;
                    int bIdx = transB ? (j * k + kk) : (kk * n + j);
                    int qb = ReadQuantValue(b.ByteData[bIdx], b.DataType) - bZp;
                    acc += qa * qb;
                }

                float effScale = (aScale * bScale) / yScale;
                if (biasInt32 is not null && j < biasInt32.Length)
                {
                    acc += biasInt32[j];
                    output.ByteData[i * n + j] = RequantizePrecomputed(acc, effScale, 0f, (int)yZp, outType);
                }
                else
                {
                    float effBias = biasFloat is not null && j < biasFloat.Length ? biasFloat[j] / yScale : 0f;
                    output.ByteData[i * n + j] = RequantizePrecomputed(acc, effScale, effBias, (int)yZp, outType);
                }
            }
        }
        return output;
    }

    internal static void PackTransposeB(ReadOnlySpan<byte> srcKN, Span<byte> dstNK, int k, int n)
    {
        fixed (byte* pSrc = srcKN)
        fixed (byte* pDst = dstNK)
        {
            int kk = 0;
            for (; kk <= k - 8; kk += 8)
            {
                int j = 0;
                for (; j <= n - 8; j += 8)
                {
                    for (int r = 0; r < 8; r++)
                    {
                        byte* row = pSrc + (kk + r) * n + j;
                        pDst[(j + 0) * k + kk + r] = row[0];
                        pDst[(j + 1) * k + kk + r] = row[1];
                        pDst[(j + 2) * k + kk + r] = row[2];
                        pDst[(j + 3) * k + kk + r] = row[3];
                        pDst[(j + 4) * k + kk + r] = row[4];
                        pDst[(j + 5) * k + kk + r] = row[5];
                        pDst[(j + 6) * k + kk + r] = row[6];
                        pDst[(j + 7) * k + kk + r] = row[7];
                    }
                }
                for (; j < n; j++)
                {
                    for (int r = 0; r < 8; r++)
                    {
                        pDst[j * k + kk + r] = pSrc[(kk + r) * n + j];
                    }
                }
            }
            for (; kk < k; kk++)
            {
                for (int j = 0; j < n; j++)
                {
                    pDst[j * k + kk] = pSrc[kk * n + j];
                }
            }
        }
    }

    /// <summary>
    /// High-throughput packed MatMul: A[M, K] * B_packed[N, K]^T -> Y[M, N].
    /// Exploits zero-point algebraic decomposition + AVX-512 VNNI / AVX-VNNI / AVX2 / ARM64 DP + vectorized requantization.
    /// </summary>
    internal static void QLinearMatMulPackedB(
        ReadOnlySpan<byte> a, GlacierDataType aType, float aScale, ReadOnlySpan<long> aZps,
        ReadOnlySpan<byte> bPacked, GlacierDataType bType, ReadOnlySpan<float> bScales, ReadOnlySpan<long> bZps,
        ReadOnlySpan<int> biasInt32, ReadOnlySpan<float> biasFloat,
        Span<byte> dst, GlacierDataType outType, float yScale, int yZp,
        int m, int k, int n,
        bool dstTransposedOutCBySpatial = false,
        PreparedQuantizedWeight? preparedB = null)
    {
        bool perChannel = bScales.Length > 1;
        int channelCount = dstTransposedOutCBySpatial ? m : n;

        float[] effScales = ArrayPool<float>.Shared.Rent(channelCount);
        float[] effBiases = ArrayPool<float>.Shared.Rent(channelCount);
        int[]? rentedBZp = preparedB is null ? ArrayPool<int>.Shared.Rent(n) : null;
        int[]? rentedSumB = preparedB is null ? ArrayPool<int>.Shared.Rent(n) : null;
        int[] bZpArr = preparedB is not null ? preparedB.BZpArr : rentedBZp!;
        int[] sumB = preparedB is not null ? preparedB.SumB : rentedSumB!;
        int[] accRow = ArrayPool<int>.Shared.Rent(n);
        byte[]? aXorScratch = null;
        byte[]? bXorScratch = null;

        try
        {
            for (int c = 0; c < channelCount; c++)
            {
                float bS = perChannel && c < bScales.Length ? bScales[c] : bScales[0];
                effScales[c] = (aScale * bS) / yScale;
                effBiases[c] = biasInt32.IsEmpty && !biasFloat.IsEmpty && c < biasFloat.Length ? biasFloat[c] / yScale : 0f;
            }

            if (preparedB is null)
            {
                if (dstTransposedOutCBySpatial)
                {
                    int xZpVal = bZps.Length > 0 ? (int)bZps[0] : 0;
                    Array.Fill(bZpArr, xZpVal, 0, n);
                }
                else
                {
                    for (int j = 0; j < n; j++)
                    {
                        bZpArr[j] = (int)(perChannel && j < bZps.Length ? bZps[j] : (bZps.Length > 0 ? bZps[0] : 0));
                    }
                }

                // Compute sumB[j] = sum_k readQuant(bPacked[j, k])
                fixed (byte* pBInit = bPacked)
                {
                    for (int j = 0; j < n; j++)
                    {
                        sumB[j] = SumBytes(pBInit + j * k, k, bType);
                    }
                }
            }

            // For VNNI vpdpbusd (u8 * s8 -> i32):
            // - UInt8 * Int8 : left = a, right = b (exact)
            // - Int8  * Int8 : left = a ^ 0x80 (a+128), right = b -> dot - 128*sumB
            // - UInt8 * UInt8: left = a, right = b ^ 0x80 (b-128) -> dot + 128*sumA
            // - Int8  * UInt8: left = b, right = a (exact)
            bool useVnni512 = false; // Unrolled 2x AvxVnni (64B/step) is used via useVnni256 on x64
            bool useVnni256 = AvxVnni.IsSupported && k >= 16;
            bool useVnni = useVnni512 || useVnni256;

            ReadOnlySpan<byte> aRun = a;
            ReadOnlySpan<byte> bRun = bPacked;
            int aBiasAdjustForB = 0; // subtract 128 * sumB when a is shifted Int8->UInt8
            int bBiasAdjustForA = 0; // add 128 * sumA when b is shifted UInt8->Int8
            bool swapOperandsForVnni = false;

            if (useVnni)
            {
                if (aType == GlacierDataType.Int8 && bType == GlacierDataType.Int8)
                {
                    aXorScratch = ArrayPool<byte>.Shared.Rent(m * k);
                    Xor0x80(a, aXorScratch.AsSpan(0, m * k));
                    aRun = aXorScratch.AsSpan(0, m * k);
                    aBiasAdjustForB = 128;
                }
                else if (aType == GlacierDataType.UInt8 && bType == GlacierDataType.UInt8)
                {
                    if (preparedB?.BXor0x80 is { } cachedXor)
                    {
                        bRun = cachedXor;
                    }
                    else
                    {
                        bXorScratch = ArrayPool<byte>.Shared.Rent(n * k);
                        Xor0x80(bPacked, bXorScratch.AsSpan(0, n * k));
                        bRun = bXorScratch.AsSpan(0, n * k);
                    }
                    bBiasAdjustForA = 128;
                }
                else if (aType == GlacierDataType.Int8 && bType == GlacierDataType.UInt8)
                {
                    swapOperandsForVnni = true;
                }
            }

            fixed (byte* pA = aRun)
            fixed (byte* pB = bRun)
            fixed (byte* pRawA = a)
            fixed (int* pSumB = sumB)
            fixed (int* pBZp = bZpArr)
            fixed (int* pAcc = accRow)
            fixed (float* pEffScale = effScales)
            fixed (float* pEffBias = effBiases)
            fixed (int* pBiasI32 = biasInt32)
            fixed (byte* pDst = dst)
            {
                for (int i = 0; i < m; i++)
                {
                    int sumA = SumBytes(pRawA + i * k, k, aType);
                    byte* pARow = pA + i * k;
                    byte* pRawARow = pRawA + i * k;
                    int aChannelZp = dstTransposedOutCBySpatial
                        ? (int)(perChannel && i < aZps.Length ? aZps[i] : (aZps.Length > 0 ? aZps[0] : 0))
                        : (aZps.Length > 0 ? (int)aZps[0] : 0);

                    // Process 4 columns of B at a time to reuse pARow loads in L1/registers
                    int j = 0;
                    for (; j <= n - 4; j += 4)
                    {
                        int d0, d1, d2, d3;
                        if (useVnni512)
                        {
                            Dot4Avx512Vnni(pARow, pB + j * k, k, swapOperandsForVnni, out d0, out d1, out d2, out d3);
                        }
                        else if (useVnni256)
                        {
                            Dot4AvxVnni(pARow, pB + j * k, k, swapOperandsForVnni, out d0, out d1, out d2, out d3);
                        }
                        else if (Avx2.IsSupported)
                        {
                            Dot4Avx2(pRawARow, aType, pB + j * k, bType, k, out d0, out d1, out d2, out d3);
                        }
                        else if (Dp.IsSupported)
                        {
                            Dot4ArmDp(pRawARow, aType, pB + j * k, bType, k, out d0, out d1, out d2, out d3);
                        }
                        else
                        {
                            Dot4Scalar(pRawARow, aType, pB + j * k, bType, k, out d0, out d1, out d2, out d3);
                        }

                        pAcc[j + 0] = FinalizeAcc(d0, sumA, pSumB[j + 0], aChannelZp, pBZp[j + 0], k, aBiasAdjustForB, bBiasAdjustForA);
                        pAcc[j + 1] = FinalizeAcc(d1, sumA, pSumB[j + 1], aChannelZp, pBZp[j + 1], k, aBiasAdjustForB, bBiasAdjustForA);
                        pAcc[j + 2] = FinalizeAcc(d2, sumA, pSumB[j + 2], aChannelZp, pBZp[j + 2], k, aBiasAdjustForB, bBiasAdjustForA);
                        pAcc[j + 3] = FinalizeAcc(d3, sumA, pSumB[j + 3], aChannelZp, pBZp[j + 3], k, aBiasAdjustForB, bBiasAdjustForA);
                    }

                    for (; j < n; j++)
                    {
                        int d = useVnni512
                            ? Dot1Avx512Vnni(pARow, pB + j * k, k, swapOperandsForVnni)
                            : (useVnni256
                                ? Dot1AvxVnni(pARow, pB + j * k, k, swapOperandsForVnni)
                                : (Avx2.IsSupported ? Dot1Avx2(pRawARow, aType, pB + j * k, bType, k)
                                    : (Dp.IsSupported ? Dot1ArmDp(pRawARow, aType, pB + j * k, bType, k)
                                        : Dot1Scalar(pRawARow, aType, pB + j * k, bType, k))));
                        pAcc[j] = FinalizeAcc(d, sumA, pSumB[j], aChannelZp, pBZp[j], k, aBiasAdjustForB, bBiasAdjustForA);
                    }

                    // Vectorized requantization of accRow[0..n-1]
                    if (dstTransposedOutCBySpatial)
                    {
                        int biasI = pBiasI32 is not null ? pBiasI32[i] : 0;
                        RequantizeRowSameChannel(pAcc, n, biasI, pEffScale[i], pEffBias[i], yZp, outType, pDst + i * n);
                    }
                    else
                    {
                        RequantizeRowPerChannel(pAcc, n, pBiasI32, biasInt32.Length, pEffScale, pEffBias, yZp, outType, pDst + i * n);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(effScales);
            ArrayPool<float>.Shared.Return(effBiases);
            if (rentedBZp is not null) ArrayPool<int>.Shared.Return(rentedBZp);
            if (rentedSumB is not null) ArrayPool<int>.Shared.Return(rentedSumB);
            ArrayPool<int>.Shared.Return(accRow);
            if (aXorScratch is not null) ArrayPool<byte>.Shared.Return(aXorScratch);
            if (bXorScratch is not null) ArrayPool<byte>.Shared.Return(bXorScratch);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int FinalizeAcc(int rawDot, int sumA, int sumB, int aZp, int bZp, int k, int aBiasAdj, int bBiasAdj)
    {
        long dot = rawDot - (long)aBiasAdj * sumB + (long)bBiasAdj * sumA;
        long acc = dot - (long)aZp * sumB - (long)bZp * sumA + (long)k * aZp * bZp;
        return (int)acc;
    }

    private static void RequantizeRowPerChannel(
        int* pAcc, int n,
        int* pBiasI32, int biasLen,
        float* pEffScale, float* pEffBias,
        int yZp, GlacierDataType outType, byte* pDst)
    {
        int j = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            var vYZp = Vector512.Create(yZp);
            var vMin = Vector512.Create(outType == GlacierDataType.Int8 ? -128 : 0);
            var vMax = Vector512.Create(outType == GlacierDataType.Int8 ? 127 : 255);
            int* tmp = stackalloc int[16];

            for (; j <= n - 16; j += 16)
            {
                Vector512<int> vacc = Avx512F.LoadVector512(pAcc + j);
                if (pBiasI32 is not null && j + 16 <= biasLen)
                {
                    vacc = Avx512F.Add(vacc, Avx512F.LoadVector512(pBiasI32 + j));
                }
                Vector512<float> vf = Avx512F.ConvertToVector512Single(vacc);
                Vector512<float> vs = Avx512F.LoadVector512(pEffScale + j);
                Vector512<float> vb = Avx512F.LoadVector512(pEffBias + j);
                Vector512<float> vscaled = Avx512F.Add(Avx512F.Multiply(vf, vs), vb);
                Vector512<int> vq = Avx512F.Add(Avx512F.ConvertToVector512Int32(vscaled), vYZp);
                vq = Avx512F.Min(Avx512F.Max(vq, vMin), vMax);
                Avx512F.Store(tmp, vq);
                for (int t = 0; t < 16; t++) pDst[j + t] = unchecked((byte)tmp[t]);
            }
        }
        if (Avx2.IsSupported && n - j >= 8)
        {
            var vYZp = Vector256.Create(yZp);
            var vMin = Vector256.Create(outType == GlacierDataType.Int8 ? -128 : 0);
            var vMax = Vector256.Create(outType == GlacierDataType.Int8 ? 127 : 255);
            int* tmp = stackalloc int[8];

            for (; j <= n - 8; j += 8)
            {
                Vector256<int> vacc = Avx.LoadVector256(pAcc + j);
                if (pBiasI32 is not null && j + 8 <= biasLen)
                {
                    vacc = Avx2.Add(vacc, Avx.LoadVector256(pBiasI32 + j));
                }
                Vector256<float> vf = Avx.ConvertToVector256Single(vacc);
                Vector256<float> vs = Avx.LoadVector256(pEffScale + j);
                Vector256<float> vb = Avx.LoadVector256(pEffBias + j);
                // Separate multiply + add preserves bit-exactness with scalar float evaluation
                Vector256<float> vscaled = Avx.Add(Avx.Multiply(vf, vs), vb);
                Vector256<int> vq = Avx2.Add(Avx.ConvertToVector256Int32(vscaled), vYZp);
                vq = Avx2.Min(Avx2.Max(vq, vMin), vMax);
                Avx.Store(tmp, vq);
                for (int t = 0; t < 8; t++) pDst[j + t] = unchecked((byte)tmp[t]);
            }
        }
        for (; j < n; j++)
        {
            int acc = pAcc[j];
            if (pBiasI32 is not null && j < biasLen) acc += pBiasI32[j];
            pDst[j] = RequantizePrecomputed(acc, pEffScale[j], pEffBias[j], yZp, outType);
        }
    }

    private static void RequantizeRowSameChannel(
        int* pAcc, int n,
        int biasI32, float effScale, float effBias,
        int yZp, GlacierDataType outType, byte* pDst)
    {
        int j = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            var vBiasI = Vector512.Create(biasI32);
            var vScale = Vector512.Create(effScale);
            var vBiasF = Vector512.Create(effBias);
            var vYZp = Vector512.Create(yZp);
            var vMin = Vector512.Create(outType == GlacierDataType.Int8 ? -128 : 0);
            var vMax = Vector512.Create(outType == GlacierDataType.Int8 ? 127 : 255);
            int* tmp = stackalloc int[16];

            for (; j <= n - 16; j += 16)
            {
                Vector512<int> vacc = Avx512F.Add(Avx512F.LoadVector512(pAcc + j), vBiasI);
                Vector512<float> vf = Avx512F.ConvertToVector512Single(vacc);
                Vector512<float> vscaled = Avx512F.Add(Avx512F.Multiply(vf, vScale), vBiasF);
                Vector512<int> vq = Avx512F.Add(Avx512F.ConvertToVector512Int32(vscaled), vYZp);
                vq = Avx512F.Min(Avx512F.Max(vq, vMin), vMax);
                Avx512F.Store(tmp, vq);
                for (int t = 0; t < 16; t++) pDst[j + t] = unchecked((byte)tmp[t]);
            }
        }
        if (Avx2.IsSupported && n - j >= 8)
        {
            var vBiasI = Vector256.Create(biasI32);
            var vScale = Vector256.Create(effScale);
            var vBiasF = Vector256.Create(effBias);
            var vYZp = Vector256.Create(yZp);
            var vMin = Vector256.Create(outType == GlacierDataType.Int8 ? -128 : 0);
            var vMax = Vector256.Create(outType == GlacierDataType.Int8 ? 127 : 255);
            int* tmp = stackalloc int[8];

            for (; j <= n - 8; j += 8)
            {
                Vector256<int> vacc = Avx2.Add(Avx.LoadVector256(pAcc + j), vBiasI);
                Vector256<float> vf = Avx.ConvertToVector256Single(vacc);
                Vector256<float> vscaled = Avx.Add(Avx.Multiply(vf, vScale), vBiasF);
                Vector256<int> vq = Avx2.Add(Avx.ConvertToVector256Int32(vscaled), vYZp);
                vq = Avx2.Min(Avx2.Max(vq, vMin), vMax);
                Avx.Store(tmp, vq);
                for (int t = 0; t < 8; t++) pDst[j + t] = unchecked((byte)tmp[t]);
            }
        }
        for (; j < n; j++)
        {
            pDst[j] = RequantizePrecomputed(pAcc[j] + biasI32, effScale, effBias, yZp, outType);
        }
    }

    internal static void Xor0x80(ReadOnlySpan<byte> src, Span<byte> dst)
    {
        int i = 0;
        int n = src.Length;
        fixed (byte* pS = src)
        fixed (byte* pD = dst)
        {
            if (Avx512F.IsSupported && n >= 64)
            {
                var mask512 = Vector512.Create((byte)0x80);
                for (; i <= n - 64; i += 64)
                {
                    Vector512.Store(Vector512.Xor(Vector512.Load(pS + i), mask512), pD + i);
                }
            }
            if (Avx2.IsSupported && n - i >= 32)
            {
                var mask = Vector256.Create((byte)0x80);
                for (; i <= n - 32; i += 32)
                {
                    Avx.Store(pD + i, Avx2.Xor(Avx.LoadVector256(pS + i), mask));
                }
            }
            for (; i < n; i++) pD[i] = (byte)(pS[i] ^ 0x80);
        }
    }

    internal static int SumBytes(byte* ptr, int k, GlacierDataType dt)
    {
        int sum = 0;
        int i = 0;
        if (Avx2.IsSupported && k >= 32)
        {
            if (dt == GlacierDataType.UInt8)
            {
                var zero = Vector256<byte>.Zero;
                var vacc = Vector256<ulong>.Zero;
                for (; i <= k - 32; i += 32)
                {
                    vacc = Avx2.Add(vacc, Avx2.SumAbsoluteDifferences(Avx.LoadVector256(ptr + i), zero).AsUInt64());
                }
                sum = (int)(vacc[0] + vacc[1] + vacc[2] + vacc[3]);
            }
            else
            {
                var ones = Vector256.Create((sbyte)1);
                var mask = Vector256.Create((byte)0x80);
                var zero = Vector256<byte>.Zero;
                var vacc = Vector256<ulong>.Zero;
                // sum(sbyte) = sum(sbyte ^ 0x80) - 128 * count
                int vecCount = 0;
                for (; i <= k - 32; i += 32)
                {
                    var u = Avx2.Xor(Avx.LoadVector256(ptr + i), mask);
                    vacc = Avx2.Add(vacc, Avx2.SumAbsoluteDifferences(u, zero).AsUInt64());
                    vecCount += 32;
                }
                _ = ones;
                sum = (int)((long)(vacc[0] + vacc[1] + vacc[2] + vacc[3]) - 128L * vecCount);
            }
        }
        for (; i < k; i++)
        {
            sum += dt == GlacierDataType.Int8 ? (sbyte)ptr[i] : ptr[i];
        }
        return sum;
    }

    private static void Dot4Avx512Vnni(byte* a, byte* b0, int k, bool swap, out int d0, out int d1, out int d2, out int d3)
    {
        byte* b1 = b0 + k;
        byte* b2 = b1 + k;
        byte* b3 = b2 + k;
        var acc0 = Vector256<int>.Zero;
        var acc1 = Vector256<int>.Zero;
        var acc2 = Vector256<int>.Zero;
        var acc3 = Vector256<int>.Zero;
        int kk = 0;
        for (; kk <= k - 64; kk += 64)
        {
            var vaA = Avx.LoadVector256(a + kk);
            var vaB = Avx.LoadVector256(a + kk + 32);
            if (swap)
            {
                var saA = vaA.AsSByte();
                var saB = vaB.AsSByte();
                acc0 = AvxVnni.MultiplyWideningAndAdd(acc0, Avx.LoadVector256(b0 + kk), saA);
                acc0 = AvxVnni.MultiplyWideningAndAdd(acc0, Avx.LoadVector256(b0 + kk + 32), saB);
                acc1 = AvxVnni.MultiplyWideningAndAdd(acc1, Avx.LoadVector256(b1 + kk), saA);
                acc1 = AvxVnni.MultiplyWideningAndAdd(acc1, Avx.LoadVector256(b1 + kk + 32), saB);
                acc2 = AvxVnni.MultiplyWideningAndAdd(acc2, Avx.LoadVector256(b2 + kk), saA);
                acc2 = AvxVnni.MultiplyWideningAndAdd(acc2, Avx.LoadVector256(b2 + kk + 32), saB);
                acc3 = AvxVnni.MultiplyWideningAndAdd(acc3, Avx.LoadVector256(b3 + kk), saA);
                acc3 = AvxVnni.MultiplyWideningAndAdd(acc3, Avx.LoadVector256(b3 + kk + 32), saB);
            }
            else
            {
                acc0 = AvxVnni.MultiplyWideningAndAdd(acc0, vaA, Avx.LoadVector256(b0 + kk).AsSByte());
                acc0 = AvxVnni.MultiplyWideningAndAdd(acc0, vaB, Avx.LoadVector256(b0 + kk + 32).AsSByte());
                acc1 = AvxVnni.MultiplyWideningAndAdd(acc1, vaA, Avx.LoadVector256(b1 + kk).AsSByte());
                acc1 = AvxVnni.MultiplyWideningAndAdd(acc1, vaB, Avx.LoadVector256(b1 + kk + 32).AsSByte());
                acc2 = AvxVnni.MultiplyWideningAndAdd(acc2, vaA, Avx.LoadVector256(b2 + kk).AsSByte());
                acc2 = AvxVnni.MultiplyWideningAndAdd(acc2, vaB, Avx.LoadVector256(b2 + kk + 32).AsSByte());
                acc3 = AvxVnni.MultiplyWideningAndAdd(acc3, vaA, Avx.LoadVector256(b3 + kk).AsSByte());
                acc3 = AvxVnni.MultiplyWideningAndAdd(acc3, vaB, Avx.LoadVector256(b3 + kk + 32).AsSByte());
            }
        }
        if (k - kk >= 32)
        {
            var va = Avx.LoadVector256(a + kk);
            var vb0 = Avx.LoadVector256(b0 + kk);
            var vb1 = Avx.LoadVector256(b1 + kk);
            var vb2 = Avx.LoadVector256(b2 + kk);
            var vb3 = Avx.LoadVector256(b3 + kk);
            if (swap)
            {
                acc0 = AvxVnni.MultiplyWideningAndAdd(acc0, vb0, va.AsSByte());
                acc1 = AvxVnni.MultiplyWideningAndAdd(acc1, vb1, va.AsSByte());
                acc2 = AvxVnni.MultiplyWideningAndAdd(acc2, vb2, va.AsSByte());
                acc3 = AvxVnni.MultiplyWideningAndAdd(acc3, vb3, va.AsSByte());
            }
            else
            {
                acc0 = AvxVnni.MultiplyWideningAndAdd(acc0, va, vb0.AsSByte());
                acc1 = AvxVnni.MultiplyWideningAndAdd(acc1, va, vb1.AsSByte());
                acc2 = AvxVnni.MultiplyWideningAndAdd(acc2, va, vb2.AsSByte());
                acc3 = AvxVnni.MultiplyWideningAndAdd(acc3, va, vb3.AsSByte());
            }
            kk += 32;
        }
        d0 = Vector256.Sum(acc0);
        d1 = Vector256.Sum(acc1);
        d2 = Vector256.Sum(acc2);
        d3 = Vector256.Sum(acc3);
        for (; kk < k; kk++)
        {
            int av = swap ? (sbyte)a[kk] : a[kk];
            d0 += av * (swap ? b0[kk] : (sbyte)b0[kk]);
            d1 += av * (swap ? b1[kk] : (sbyte)b1[kk]);
            d2 += av * (swap ? b2[kk] : (sbyte)b2[kk]);
            d3 += av * (swap ? b3[kk] : (sbyte)b3[kk]);
        }
    }

    private static int Dot1Avx512Vnni(byte* a, byte* b, int k, bool swap)
    {
        var acc = Vector256<int>.Zero;
        int kk = 0;
        for (; kk <= k - 64; kk += 64)
        {
            var vaA = Avx.LoadVector256(a + kk);
            var vaB = Avx.LoadVector256(a + kk + 32);
            var vbA = Avx.LoadVector256(b + kk);
            var vbB = Avx.LoadVector256(b + kk + 32);
            if (swap)
            {
                acc = AvxVnni.MultiplyWideningAndAdd(acc, vbA, vaA.AsSByte());
                acc = AvxVnni.MultiplyWideningAndAdd(acc, vbB, vaB.AsSByte());
            }
            else
            {
                acc = AvxVnni.MultiplyWideningAndAdd(acc, vaA, vbA.AsSByte());
                acc = AvxVnni.MultiplyWideningAndAdd(acc, vaB, vbB.AsSByte());
            }
        }
        if (k - kk >= 32)
        {
            var va256 = Avx.LoadVector256(a + kk);
            var vb256 = Avx.LoadVector256(b + kk);
            acc = swap
                ? AvxVnni.MultiplyWideningAndAdd(acc, vb256, va256.AsSByte())
                : AvxVnni.MultiplyWideningAndAdd(acc, va256, vb256.AsSByte());
            kk += 32;
        }
        int sum = Vector256.Sum(acc);
        for (; kk < k; kk++)
        {
            sum += (swap ? (sbyte)a[kk] : a[kk]) * (swap ? b[kk] : (sbyte)b[kk]);
        }
        return sum;
    }

    private static void Dot4AvxVnni(byte* a, byte* b0, int k, bool swap, out int d0, out int d1, out int d2, out int d3)
    {
        byte* b1 = b0 + k;
        byte* b2 = b1 + k;
        byte* b3 = b2 + k;
        var acc0 = Vector256<int>.Zero;
        var acc1 = Vector256<int>.Zero;
        var acc2 = Vector256<int>.Zero;
        var acc3 = Vector256<int>.Zero;
        int kk = 0;
        for (; kk <= k - 64; kk += 64)
        {
            var vaA = Avx.LoadVector256(a + kk);
            var vb0A = Avx.LoadVector256(b0 + kk);
            var vb1A = Avx.LoadVector256(b1 + kk);
            var vb2A = Avx.LoadVector256(b2 + kk);
            var vb3A = Avx.LoadVector256(b3 + kk);
            var vaB = Avx.LoadVector256(a + kk + 32);
            var vb0B = Avx.LoadVector256(b0 + kk + 32);
            var vb1B = Avx.LoadVector256(b1 + kk + 32);
            var vb2B = Avx.LoadVector256(b2 + kk + 32);
            var vb3B = Avx.LoadVector256(b3 + kk + 32);
            if (swap)
            {
                acc0 = AvxVnni.MultiplyWideningAndAdd(AvxVnni.MultiplyWideningAndAdd(acc0, vb0A, vaA.AsSByte()), vb0B, vaB.AsSByte());
                acc1 = AvxVnni.MultiplyWideningAndAdd(AvxVnni.MultiplyWideningAndAdd(acc1, vb1A, vaA.AsSByte()), vb1B, vaB.AsSByte());
                acc2 = AvxVnni.MultiplyWideningAndAdd(AvxVnni.MultiplyWideningAndAdd(acc2, vb2A, vaA.AsSByte()), vb2B, vaB.AsSByte());
                acc3 = AvxVnni.MultiplyWideningAndAdd(AvxVnni.MultiplyWideningAndAdd(acc3, vb3A, vaA.AsSByte()), vb3B, vaB.AsSByte());
            }
            else
            {
                acc0 = AvxVnni.MultiplyWideningAndAdd(AvxVnni.MultiplyWideningAndAdd(acc0, vaA, vb0A.AsSByte()), vaB, vb0B.AsSByte());
                acc1 = AvxVnni.MultiplyWideningAndAdd(AvxVnni.MultiplyWideningAndAdd(acc1, vaA, vb1A.AsSByte()), vaB, vb1B.AsSByte());
                acc2 = AvxVnni.MultiplyWideningAndAdd(AvxVnni.MultiplyWideningAndAdd(acc2, vaA, vb2A.AsSByte()), vaB, vb2B.AsSByte());
                acc3 = AvxVnni.MultiplyWideningAndAdd(AvxVnni.MultiplyWideningAndAdd(acc3, vaA, vb3A.AsSByte()), vaB, vb3B.AsSByte());
            }
        }
        for (; kk <= k - 32; kk += 32)
        {
            var va = Avx.LoadVector256(a + kk);
            var vb0 = Avx.LoadVector256(b0 + kk);
            var vb1 = Avx.LoadVector256(b1 + kk);
            var vb2 = Avx.LoadVector256(b2 + kk);
            var vb3 = Avx.LoadVector256(b3 + kk);
            if (swap)
            {
                acc0 = AvxVnni.MultiplyWideningAndAdd(acc0, vb0, va.AsSByte());
                acc1 = AvxVnni.MultiplyWideningAndAdd(acc1, vb1, va.AsSByte());
                acc2 = AvxVnni.MultiplyWideningAndAdd(acc2, vb2, va.AsSByte());
                acc3 = AvxVnni.MultiplyWideningAndAdd(acc3, vb3, va.AsSByte());
            }
            else
            {
                acc0 = AvxVnni.MultiplyWideningAndAdd(acc0, va, vb0.AsSByte());
                acc1 = AvxVnni.MultiplyWideningAndAdd(acc1, va, vb1.AsSByte());
                acc2 = AvxVnni.MultiplyWideningAndAdd(acc2, va, vb2.AsSByte());
                acc3 = AvxVnni.MultiplyWideningAndAdd(acc3, va, vb3.AsSByte());
            }
        }
        d0 = Vector256.Sum(acc0);
        d1 = Vector256.Sum(acc1);
        d2 = Vector256.Sum(acc2);
        d3 = Vector256.Sum(acc3);
        for (; kk < k; kk++)
        {
            int av = swap ? (sbyte)a[kk] : a[kk];
            d0 += av * (swap ? b0[kk] : (sbyte)b0[kk]);
            d1 += av * (swap ? b1[kk] : (sbyte)b1[kk]);
            d2 += av * (swap ? b2[kk] : (sbyte)b2[kk]);
            d3 += av * (swap ? b3[kk] : (sbyte)b3[kk]);
        }
    }

    private static int Dot1AvxVnni(byte* a, byte* b, int k, bool swap)
    {
        var acc = Vector256<int>.Zero;
        int kk = 0;
        for (; kk <= k - 32; kk += 32)
        {
            var va = Avx.LoadVector256(a + kk);
            var vb = Avx.LoadVector256(b + kk);
            acc = swap
                ? AvxVnni.MultiplyWideningAndAdd(acc, vb, va.AsSByte())
                : AvxVnni.MultiplyWideningAndAdd(acc, va, vb.AsSByte());
        }
        int sum = Vector256.Sum(acc);
        for (; kk < k; kk++)
        {
            sum += (swap ? (sbyte)a[kk] : a[kk]) * (swap ? b[kk] : (sbyte)b[kk]);
        }
        return sum;
    }

    private static void Dot4Avx2(byte* a, GlacierDataType aType, byte* b0, GlacierDataType bType, int k, out int d0, out int d1, out int d2, out int d3)
    {
        byte* b1 = b0 + k;
        byte* b2 = b1 + k;
        byte* b3 = b2 + k;
        var acc0 = Vector256<int>.Zero;
        var acc1 = Vector256<int>.Zero;
        var acc2 = Vector256<int>.Zero;
        var acc3 = Vector256<int>.Zero;
        bool aSigned = aType == GlacierDataType.Int8;
        bool bSigned = bType == GlacierDataType.Int8;
        int kk = 0;
        for (; kk <= k - 16; kk += 16)
        {
            var va128 = Sse2.LoadVector128(a + kk);
            var va16 = aSigned ? Avx2.ConvertToVector256Int16(va128.AsSByte()) : Avx2.ConvertToVector256Int16(va128);
            var vb0 = Sse2.LoadVector128(b0 + kk);
            var vb1 = Sse2.LoadVector128(b1 + kk);
            var vb2 = Sse2.LoadVector128(b2 + kk);
            var vb3 = Sse2.LoadVector128(b3 + kk);
            var vb0_16 = bSigned ? Avx2.ConvertToVector256Int16(vb0.AsSByte()) : Avx2.ConvertToVector256Int16(vb0);
            var vb1_16 = bSigned ? Avx2.ConvertToVector256Int16(vb1.AsSByte()) : Avx2.ConvertToVector256Int16(vb1);
            var vb2_16 = bSigned ? Avx2.ConvertToVector256Int16(vb2.AsSByte()) : Avx2.ConvertToVector256Int16(vb2);
            var vb3_16 = bSigned ? Avx2.ConvertToVector256Int16(vb3.AsSByte()) : Avx2.ConvertToVector256Int16(vb3);

            acc0 = Avx2.Add(acc0, Avx2.MultiplyAddAdjacent(va16, vb0_16));
            acc1 = Avx2.Add(acc1, Avx2.MultiplyAddAdjacent(va16, vb1_16));
            acc2 = Avx2.Add(acc2, Avx2.MultiplyAddAdjacent(va16, vb2_16));
            acc3 = Avx2.Add(acc3, Avx2.MultiplyAddAdjacent(va16, vb3_16));
        }
        d0 = Vector256.Sum(acc0);
        d1 = Vector256.Sum(acc1);
        d2 = Vector256.Sum(acc2);
        d3 = Vector256.Sum(acc3);
        for (; kk < k; kk++)
        {
            int av = aSigned ? (sbyte)a[kk] : a[kk];
            d0 += av * (bSigned ? (sbyte)b0[kk] : b0[kk]);
            d1 += av * (bSigned ? (sbyte)b1[kk] : b1[kk]);
            d2 += av * (bSigned ? (sbyte)b2[kk] : b2[kk]);
            d3 += av * (bSigned ? (sbyte)b3[kk] : b3[kk]);
        }
    }

    private static int Dot1Avx2(byte* a, GlacierDataType aType, byte* b, GlacierDataType bType, int k)
    {
        var acc = Vector256<int>.Zero;
        bool aSigned = aType == GlacierDataType.Int8;
        bool bSigned = bType == GlacierDataType.Int8;
        int kk = 0;
        for (; kk <= k - 16; kk += 16)
        {
            var va128 = Sse2.LoadVector128(a + kk);
            var vb128 = Sse2.LoadVector128(b + kk);
            var va16 = aSigned ? Avx2.ConvertToVector256Int16(va128.AsSByte()) : Avx2.ConvertToVector256Int16(va128);
            var vb16 = bSigned ? Avx2.ConvertToVector256Int16(vb128.AsSByte()) : Avx2.ConvertToVector256Int16(vb128);
            acc = Avx2.Add(acc, Avx2.MultiplyAddAdjacent(va16, vb16));
        }
        int sum = Vector256.Sum(acc);
        for (; kk < k; kk++)
        {
            int av = aSigned ? (sbyte)a[kk] : a[kk];
            int bv = bSigned ? (sbyte)b[kk] : b[kk];
            sum += av * bv;
        }
        return sum;
    }

    private static void Dot4ArmDp(byte* a, GlacierDataType aType, byte* b0, GlacierDataType bType, int k, out int d0, out int d1, out int d2, out int d3)
    {
        d0 = Dot1ArmDp(a, aType, b0, bType, k);
        d1 = Dot1ArmDp(a, aType, b0 + k, bType, k);
        d2 = Dot1ArmDp(a, aType, b0 + 2 * k, bType, k);
        d3 = Dot1ArmDp(a, aType, b0 + 3 * k, bType, k);
    }

    private static int Dot1ArmDp(byte* a, GlacierDataType aType, byte* b, GlacierDataType bType, int k)
    {
        if (aType == GlacierDataType.Int8 && bType == GlacierDataType.Int8)
        {
            var acc = Vector128<int>.Zero;
            int kk = 0;
            for (; kk <= k - 16; kk += 16)
            {
                var va = AdvSimd.LoadVector128((sbyte*)(a + kk));
                var vb = AdvSimd.LoadVector128((sbyte*)(b + kk));
                acc = Dp.DotProduct(acc, va, vb);
            }
            int sum = Vector128.Sum(acc);
            for (; kk < k; kk++) sum += (sbyte)a[kk] * (sbyte)b[kk];
            return sum;
        }
        if (aType == GlacierDataType.UInt8 && bType == GlacierDataType.UInt8)
        {
            var acc = Vector128<uint>.Zero;
            int kk = 0;
            for (; kk <= k - 16; kk += 16)
            {
                var va = AdvSimd.LoadVector128(a + kk);
                var vb = AdvSimd.LoadVector128(b + kk);
                acc = Dp.DotProduct(acc, va, vb);
            }
            int sum = (int)Vector128.Sum(acc);
            for (; kk < k; kk++) sum += a[kk] * b[kk];
            return sum;
        }
        return Dot1Scalar(a, aType, b, bType, k);
    }

    private static void Dot4Scalar(byte* a, GlacierDataType aType, byte* b0, GlacierDataType bType, int k, out int d0, out int d1, out int d2, out int d3)
    {
        d0 = Dot1Scalar(a, aType, b0, bType, k);
        d1 = Dot1Scalar(a, aType, b0 + k, bType, k);
        d2 = Dot1Scalar(a, aType, b0 + 2 * k, bType, k);
        d3 = Dot1Scalar(a, aType, b0 + 3 * k, bType, k);
    }

    private static int Dot1Scalar(byte* a, GlacierDataType aType, byte* b, GlacierDataType bType, int k)
    {
        int sum = 0;
        bool aSigned = aType == GlacierDataType.Int8;
        bool bSigned = bType == GlacierDataType.Int8;
        for (int kk = 0; kk < k; kk++)
        {
            int av = aSigned ? (sbyte)a[kk] : a[kk];
            int bv = bSigned ? (sbyte)b[kk] : b[kk];
            sum += av * bv;
        }
        return sum;
    }

    public static RuntimeTensor QLinearConv2D(
        RuntimeTensor x, float xScale, long xZp,
        RuntimeTensor w, float[] wScales, long[] wZps,
        RuntimeTensor? bias,
        float yScale, long yZp,
        GlacierDataType outType,
        int strideH, int strideW,
        int padTop, int padLeft, int padBottom, int padRight,
        int dilH, int dilW, int groups)
    {
        int batch = (int)x.Shape[0];
        int inH = (int)x.Shape[2], inW = (int)x.Shape[3];
        int outC = (int)w.Shape[0];
        int kH = (int)w.Shape[2], kW = (int)w.Shape[3];
        int outH = (inH + padTop + padBottom - dilH * (kH - 1) - 1) / strideH + 1;
        int outW = (inW + padLeft + padRight - dilW * (kW - 1) - 1) / strideW + 1;

        var output = new RuntimeTensor(outType, [batch, outC, outH, outW]);
        QLinearConv2DInto(x, xScale, xZp, w, wScales, wZps, bias, yScale, yZp, outType,
            strideH, strideW, padTop, padLeft, padBottom, padRight, dilH, dilW, groups, output);
        return output;
    }

    internal static void QLinearConv2DInto(
        RuntimeTensor x, float xScale, long xZp,
        RuntimeTensor w, float[] wScales, long[] wZps,
        RuntimeTensor? bias,
        float yScale, long yZp,
        GlacierDataType outType,
        int strideH, int strideW,
        int padTop, int padLeft, int padBottom, int padRight,
        int dilH, int dilW, int groups,
        RuntimeTensor output)
    {
        int batch = (int)x.Shape[0];
        int inC = (int)x.Shape[1];
        int inH = (int)x.Shape[2];
        int inW = (int)x.Shape[3];

        int outC = (int)w.Shape[0];
        int wInC = (int)w.Shape[1];
        int kH = (int)w.Shape[2];
        int kW = (int)w.Shape[3];

        int outH = (inH + padTop + padBottom - dilH * (kH - 1) - 1) / strideH + 1;
        int outW = (inW + padLeft + padRight - dilW * (kW - 1) - 1) / strideW + 1;

        output.QuantScales = output.QuantScales.Length == 1 ? output.QuantScales : new float[1];
        output.QuantScales[0] = yScale;
        output.QuantZeroPoints = output.QuantZeroPoints.Length == 1 ? output.QuantZeroPoints : new long[1];
        output.QuantZeroPoints[0] = yZp;

        int outCPerGroup = outC / groups;
        int colRows = wInC * kH * kW;
        int colCols = outH * outW;

        ReadOnlySpan<int> biasInt32 = bias?.DataType == GlacierDataType.Int32 ? bias.Int32Span : ReadOnlySpan<int>.Empty;
        float[]? rentedBiasF = null;
        ReadOnlySpan<float> biasFloat = ReadOnlySpan<float>.Empty;
        if (bias is not null && bias.DataType != GlacierDataType.Int32)
        {
            if (bias.DataType == GlacierDataType.Float32)
            {
                biasFloat = bias.FloatSpan;
            }
            else
            {
                rentedBiasF = ArrayPool<float>.Shared.Rent((int)bias.ElementCount);
                bias.CopyFloatsTo(rentedBiasF);
                biasFloat = rentedBiasF.AsSpan(0, (int)bias.ElementCount);
            }
        }

        byte[] colBuffer = ArrayPool<byte>.Shared.Rent(colCols * colRows);
        byte padByte = x.DataType == GlacierDataType.Int8 ? unchecked((byte)(sbyte)xZp) : (byte)xZp;
        Span<long> xZpArr = stackalloc long[1];
        xZpArr[0] = xZp;
        Span<long> defaultWZp = stackalloc long[1];
        defaultWZp[0] = 0;

        try
        {
            fixed (byte* pX = x.ByteData)
            fixed (byte* pCol = colBuffer)
            {
                for (int n = 0; n < batch; n++)
                {
                    for (int g = 0; g < groups; g++)
                    {
                        int inCStart = g * wInC;
                        int outCStart = g * outCPerGroup;

                        // Build K-contiguous im2col[colCols, colRows] so col[p, ic*kH*kW + kh*kW + kw] is contiguous in K!
                        for (int oh = 0; oh < outH; oh++)
                        {
                            for (int ow = 0; ow < outW; ow++)
                            {
                                byte* pDstRow = pCol + (oh * outW + ow) * colRows;
                                int kIdx = 0;
                                for (int ic = 0; ic < wInC; ic++)
                                {
                                    byte* pXPlane = pX + (n * inC + (inCStart + ic)) * inH * inW;
                                    for (int kh = 0; kh < kH; kh++)
                                    {
                                        int ih = oh * strideH - padTop + kh * dilH;
                                        if ((uint)ih >= (uint)inH)
                                        {
                                            for (int kw = 0; kw < kW; kw++) pDstRow[kIdx++] = padByte;
                                            continue;
                                        }
                                        byte* pXRow = pXPlane + ih * inW;
                                        for (int kw = 0; kw < kW; kw++)
                                        {
                                            int iw = ow * strideW - padLeft + kw * dilW;
                                            pDstRow[kIdx++] = (uint)iw < (uint)inW ? pXRow[iw] : padByte;
                                        }
                                    }
                                }
                            }
                        }

                        // Zero-allocation ReadOnlySpan slices instead of .ToArray()
                        ReadOnlySpan<float> groupWScales = wScales.Length > 1
                            ? wScales.AsSpan(outCStart, outCPerGroup)
                            : wScales;
                        ReadOnlySpan<long> groupWZps = wZps.Length > 1
                            ? wZps.AsSpan(outCStart, outCPerGroup)
                            : wZps;
                        ReadOnlySpan<int> groupBiasI32 = !biasInt32.IsEmpty && biasInt32.Length >= outCStart + outCPerGroup
                            ? biasInt32.Slice(outCStart, outCPerGroup)
                            : ReadOnlySpan<int>.Empty;
                        ReadOnlySpan<float> groupBiasF = !biasFloat.IsEmpty && biasFloat.Length >= outCStart + outCPerGroup
                            ? biasFloat.Slice(outCStart, outCPerGroup)
                            : ReadOnlySpan<float>.Empty;

                        int wGroupOff = outCStart * colRows;
                        int outGroupOff = (n * outC + outCStart) * colCols;

                        QLinearMatMulPackedB(
                            w.ByteSpan.Slice(wGroupOff, outCPerGroup * colRows), w.DataType, xScale, groupWZps.Length > 0 ? groupWZps : defaultWZp,
                            colBuffer.AsSpan(0, colCols * colRows), x.DataType, groupWScales, xZpArr,
                            groupBiasI32, groupBiasF,
                            output.ByteSpan.Slice(outGroupOff, outCPerGroup * colCols), outType, yScale, (int)yZp,
                            outCPerGroup, colRows, colCols,
                            dstTransposedOutCBySpatial: true);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(colBuffer);
            if (rentedBiasF is not null) ArrayPool<float>.Shared.Return(rentedBiasF);
        }
    }

    internal static RuntimeTensor QLinearConv2DScalar(
        RuntimeTensor x, float xScale, long xZp,
        RuntimeTensor w, float[] wScales, long[] wZps,
        RuntimeTensor? bias,
        float yScale, long yZp,
        GlacierDataType outType,
        int strideH, int strideW,
        int padTop, int padLeft, int padBottom, int padRight,
        int dilH, int dilW, int groups)
    {
        int batch = (int)x.Shape[0];
        int inC = (int)x.Shape[1];
        int inH = (int)x.Shape[2];
        int inW = (int)x.Shape[3];

        int outC = (int)w.Shape[0];
        int wInC = (int)w.Shape[1];
        int kH = (int)w.Shape[2];
        int kW = (int)w.Shape[3];

        int outH = (inH + padTop + padBottom - dilH * (kH - 1) - 1) / strideH + 1;
        int outW = (inW + padLeft + padRight - dilW * (kW - 1) - 1) / strideW + 1;

        var output = new RuntimeTensor(outType, [batch, outC, outH, outW])
        {
            QuantScales = [yScale],
            QuantZeroPoints = [yZp]
        };

        bool perChannel = wScales.Length > 1;
        int outCPerGroup = outC / groups;
        int[]? biasInt32 = bias?.DataType == GlacierDataType.Int32 ? bias.Int32Data : null;
        float[]? biasFloat = bias is not null && biasInt32 is null ? bias.AsFloats() : null;

        for (int n = 0; n < batch; n++)
        {
            for (int oc = 0; oc < outC; oc++)
            {
                int g = oc / outCPerGroup;
                int inCStart = g * wInC;
                float wScale = perChannel && oc < wScales.Length ? wScales[oc] : wScales[0];
                int wZp = (int)(perChannel && oc < wZps.Length ? wZps[oc] : (wZps.Length > 0 ? wZps[0] : 0));
                float effScale = (xScale * wScale) / yScale;

                for (int oh = 0; oh < outH; oh++)
                {
                    for (int ow = 0; ow < outW; ow++)
                    {
                        int acc = 0;
                        for (int ic = 0; ic < wInC; ic++)
                        {
                            int realIc = inCStart + ic;
                            for (int kh = 0; kh < kH; kh++)
                            {
                                int ih = oh * strideH - padTop + kh * dilH;
                                if ((uint)ih >= (uint)inH) continue;
                                for (int kw = 0; kw < kW; kw++)
                                {
                                    int iw = ow * strideW - padLeft + kw * dilW;
                                    if ((uint)iw >= (uint)inW) continue;

                                    int xIdx = ((n * inC + realIc) * inH + ih) * inW + iw;
                                    int wIdx = ((oc * wInC + ic) * kH + kh) * kW + kw;
                                    int qx = ReadQuantValue(x.ByteData[xIdx], x.DataType) - (int)xZp;
                                    int qw = ReadQuantValue(w.ByteData[wIdx], w.DataType) - wZp;
                                    acc += qx * qw;
                                }
                            }
                        }

                        int outIdx = ((n * outC + oc) * outH + oh) * outW + ow;
                        if (biasInt32 is not null && oc < biasInt32.Length)
                        {
                            acc += biasInt32[oc];
                            output.ByteData[outIdx] = RequantizePrecomputed(acc, effScale, 0f, (int)yZp, outType);
                        }
                        else
                        {
                            float effBias = biasFloat is not null && oc < biasFloat.Length ? biasFloat[oc] / yScale : 0f;
                            output.ByteData[outIdx] = RequantizePrecomputed(acc, effScale, effBias, (int)yZp, outType);
                        }
                    }
                }
            }
        }
        return output;
    }

    public static RuntimeTensor QLinearAdd(
        RuntimeTensor a, float aScale, long aZp,
        RuntimeTensor b, float bScale, long bZp,
        float yScale, long yZp,
        GlacierDataType outType)
    {
        long[] outShape = Operators.ElementwiseAndActivationOps.BroadcastShape(a.Shape, b.Shape);
        var output = new RuntimeTensor(outType, outShape);
        QLinearAddInto(a, aScale, aZp, b, bScale, bZp, yScale, yZp, outType, output);
        return output;
    }

    internal static void QLinearAddInto(
        RuntimeTensor a, float aScale, long aZp,
        RuntimeTensor b, float bScale, long bZp,
        float yScale, long yZp,
        GlacierDataType outType,
        RuntimeTensor output)
    {
        output.QuantScales = output.QuantScales.Length == 1 ? output.QuantScales : new float[1];
        output.QuantScales[0] = yScale;
        output.QuantZeroPoints = output.QuantZeroPoints.Length == 1 ? output.QuantZeroPoints : new long[1];
        output.QuantZeroPoints[0] = yZp;

        long[] outShape = output.Shape;
        int len = checked((int)output.ElementCount);
        if (a.Shape.AsSpan().SequenceEqual(b.Shape))
        {
            for (int i = 0; i < len; i++)
            {
                float fa = (ReadQuantValue(a.ByteData[i], a.DataType) - aZp) * aScale;
                float fb = (ReadQuantValue(b.ByteData[i], b.DataType) - bZp) * bScale;
                output.ByteData[i] = QuantizeByte(fa + fb, yScale, yZp, outType);
            }
            return;
        }

        if (b.ElementCount == 1)
        {
            float fb = (ReadQuantValue(b.ByteData[0], b.DataType) - bZp) * bScale;
            for (int i = 0; i < len; i++)
            {
                float fa = (ReadQuantValue(a.ByteData[i], a.DataType) - aZp) * aScale;
                output.ByteData[i] = QuantizeByte(fa + fb, yScale, yZp, outType);
            }
            return;
        }

        int rank = outShape.Length;
        long[] stridesA = ComputeBroadcastStrides(a.Shape, rank);
        long[] stridesB = ComputeBroadcastStrides(b.Shape, rank);
        for (long flat = 0; flat < len; flat++)
        {
            long rem = flat;
            long idxA = 0, idxB = 0;
            for (int d = rank - 1; d >= 0; d--)
            {
                long coord = rem % outShape[d];
                rem /= outShape[d];
                idxA += coord * stridesA[d];
                idxB += coord * stridesB[d];
            }
            float fa = (ReadQuantValue(a.ByteData[idxA], a.DataType) - aZp) * aScale;
            float fb = (ReadQuantValue(b.ByteData[idxB], b.DataType) - bZp) * bScale;
            output.ByteData[flat] = QuantizeByte(fa + fb, yScale, yZp, outType);
        }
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

    public static RuntimeTensor QLinearGlobalAveragePool(
        RuntimeTensor x, float xScale, long xZp,
        float yScale, long yZp,
        GlacierDataType outType,
        bool channelsLast = false)
    {
        int n = (int)x.Shape[0];
        long[] outShape = channelsLast
            ? [n, 1, 1, (int)x.Shape[3]]
            : [n, (int)x.Shape[1], 1, 1];
        var output = new RuntimeTensor(outType, outShape);
        QLinearGlobalAveragePoolInto(x, xScale, xZp, yScale, yZp, outType, channelsLast, output);
        return output;
    }

    internal static void QLinearGlobalAveragePoolInto(
        RuntimeTensor x, float xScale, long xZp,
        float yScale, long yZp,
        GlacierDataType outType,
        bool channelsLast,
        RuntimeTensor output)
    {
        output.QuantScales = output.QuantScales.Length == 1 ? output.QuantScales : new float[1];
        output.QuantScales[0] = yScale;
        output.QuantZeroPoints = output.QuantZeroPoints.Length == 1 ? output.QuantZeroPoints : new long[1];
        output.QuantZeroPoints[0] = yZp;

        int n = (int)x.Shape[0];
        int c = channelsLast ? (int)x.Shape[3] : (int)x.Shape[1];
        int h = channelsLast ? (int)x.Shape[1] : (int)x.Shape[2];
        int w = channelsLast ? (int)x.Shape[2] : (int)x.Shape[3];
        int hw = h * w;
        float effScale = xScale / (yScale * hw);

        fixed (byte* pSrc = x.ByteData)
        {
            for (int ni = 0; ni < n; ni++)
            {
                if (channelsLast)
                {
                    int baseOff = ni * hw * c;
                    for (int ci = 0; ci < c; ci++)
                    {
                        long sum = 0;
                        for (int p = 0; p < hw; p++)
                        {
                            sum += ReadQuantValue(pSrc[baseOff + p * c + ci], x.DataType) - (int)xZp;
                        }
                        int q = (int)MathF.Round(sum * effScale, MidpointRounding.ToEven) + (int)yZp;
                        output.ByteData[ni * c + ci] = outType == GlacierDataType.Int8
                            ? unchecked((byte)(sbyte)Math.Clamp(q, -128, 127))
                            : (byte)Math.Clamp(q, 0, 255);
                    }
                }
                else
                {
                    for (int ci = 0; ci < c; ci++)
                    {
                        int baseOff = (ni * c + ci) * hw;
                        long sum = SumBytes(pSrc + baseOff, hw, x.DataType) - (long)hw * xZp;
                        int q = (int)MathF.Round(sum * effScale, MidpointRounding.ToEven) + (int)yZp;
                        output.ByteData[ni * c + ci] = outType == GlacierDataType.Int8
                            ? unchecked((byte)(sbyte)Math.Clamp(q, -128, 127))
                            : (byte)Math.Clamp(q, 0, 255);
                    }
                }
            }
        }
    }

    public static RuntimeTensor QUnaryActivation(
        RuntimeTensor x,
        float inScale, long inZp,
        float outScale, long outZp,
        GlacierDataType outType,
        Func<float, float> activation)
    {
        int len = (int)x.ElementCount;
        var output = new RuntimeTensor(outType, x.Shape)
        {
            QuantScales = [outScale],
            QuantZeroPoints = [outZp]
        };
        for (int i = 0; i < len; i++)
        {
            float real = (ReadQuantValue(x.ByteData[i], x.DataType) - inZp) * inScale;
            float act = activation(real);
            output.ByteData[i] = QuantizeByte(act, outScale, outZp, outType);
        }
        return output;
    }

    internal static void QReluInto(
        RuntimeTensor x,
        float inScale, long inZp,
        float outScale, long outZp,
        GlacierDataType outType,
        float clampMaxReal,
        RuntimeTensor output)
    {
        int len = checked((int)x.ElementCount);
        output.QuantScales = output.QuantScales.Length == 1 ? output.QuantScales : new float[1];
        output.QuantScales[0] = outScale;
        output.QuantZeroPoints = output.QuantZeroPoints.Length == 1 ? output.QuantZeroPoints : new long[1];
        output.QuantZeroPoints[0] = outZp;

        ReadOnlySpan<byte> src = x.ByteSpan;
        Span<byte> dst = output.ByteSpan;

        // Pure integer fast path when scales/zero points/types match
        if (x.DataType == outType && MathF.Abs(inScale - outScale) < 1e-12f && inZp == outZp)
        {
            if (outType == GlacierDataType.Int8)
            {
                sbyte minQ = (sbyte)Math.Clamp((int)inZp, -128, 127);
                sbyte maxQ = float.IsPositiveInfinity(clampMaxReal)
                    ? (sbyte)127
                    : (sbyte)Math.Clamp((int)MathF.Round(clampMaxReal / outScale, MidpointRounding.ToEven) + (int)outZp, -128, 127);
                int i = 0;
                if (Avx512F.IsSupported && len >= 64)
                {
                    var vmin = Vector512.Create(minQ);
                    var vmax = Vector512.Create(maxQ);
                    fixed (byte* pS = src, pD = dst)
                    {
                        for (; i <= len - 64; i += 64)
                        {
                            var v = Vector512.Load((sbyte*)(pS + i));
                            Vector512.Store(Vector512.Min(Vector512.Max(v, vmin), vmax), (sbyte*)(pD + i));
                        }
                    }
                }
                for (; i < len; i++)
                {
                    sbyte q = (sbyte)src[i];
                    if (q < minQ) q = minQ;
                    if (q > maxQ) q = maxQ;
                    dst[i] = unchecked((byte)q);
                }
                return;
            }
            if (outType == GlacierDataType.UInt8)
            {
                byte minQ = (byte)Math.Clamp((int)inZp, 0, 255);
                byte maxQ = float.IsPositiveInfinity(clampMaxReal)
                    ? (byte)255
                    : (byte)Math.Clamp((int)MathF.Round(clampMaxReal / outScale, MidpointRounding.ToEven) + (int)outZp, 0, 255);
                int i = 0;
                if (Avx512F.IsSupported && len >= 64)
                {
                    var vmin = Vector512.Create(minQ);
                    var vmax = Vector512.Create(maxQ);
                    fixed (byte* pS = src, pD = dst)
                    {
                        for (; i <= len - 64; i += 64)
                        {
                            var v = Vector512.Load(pS + i);
                            Vector512.Store(Vector512.Min(Vector512.Max(v, vmin), vmax), pD + i);
                        }
                    }
                }
                for (; i < len; i++)
                {
                    byte q = src[i];
                    if (q < minQ) q = minQ;
                    if (q > maxQ) q = maxQ;
                    dst[i] = q;
                }
                return;
            }
        }

        for (int i = 0; i < len; i++)
        {
            float real = (ReadQuantValue(src[i], x.DataType) - inZp) * inScale;
            float act = real <= 0f ? 0f : (real > clampMaxReal ? clampMaxReal : real);
            dst[i] = QuantizeByte(act, outScale, outZp, outType);
        }
    }

    public static RuntimeTensor QSoftmax(
        RuntimeTensor x,
        float inScale, long inZp,
        float outScale, long outZp,
        GlacierDataType outType,
        int axis = -1)
    {
        var dequant = DequantizeLinear(x, [inScale], [inZp], -1);
        var fp = Operators.ElementwiseAndActivationOps.Softmax(dequant, axis);
        return QuantizeLinear(fp, [outScale], [outZp], -1, outType);
    }
}
