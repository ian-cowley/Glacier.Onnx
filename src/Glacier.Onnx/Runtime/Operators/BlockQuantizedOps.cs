using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime.Operators;

/// <summary>
/// Block-wise sub-byte &amp; low-bit quantized kernels:
/// <c>MatMulNBits</c> (INT4/UINT4/INT8 blockwise weight-only GEMM) and Opset 21+ blockwise
/// <c>QuantizeLinear</c> / <c>DequantizeLinear</c> (including native FP16/BF16/FP8/INT4/UINT4).
/// </summary>
public static unsafe class BlockQuantizedOps
{
    public static RuntimeTensor MatMulNBits(
        RuntimeTensor a,
        RuntimeTensor bPacked,
        RuntimeTensor scales,
        RuntimeTensor? zeroPoints = null,
        RuntimeTensor? gIdx = null,
        RuntimeTensor? bias = null,
        long kDim = 0,
        long nDim = 0,
        int bits = 4,
        int blockSize = 32)
    {
        long k = kDim > 0 ? kDim : a.Shape[^1];
        long n = nDim > 0 ? nDim : bPacked.Shape[0];
        long[] outShape = [.. a.Shape[..^1], n];
        var result = new RuntimeTensor(a.DataType == GlacierDataType.Float16 || a.DataType == GlacierDataType.BFloat16 ? a.DataType : GlacierDataType.Float32, outShape);
        MatMulNBitsInto(a, bPacked, scales, result, zeroPoints, gIdx, bias, k, n, bits, blockSize);
        return result;
    }

    internal static void MatMulNBitsInto(
        RuntimeTensor a,
        RuntimeTensor bPacked,
        RuntimeTensor scales,
        RuntimeTensor output,
        RuntimeTensor? zeroPoints = null,
        RuntimeTensor? gIdx = null,
        RuntimeTensor? bias = null,
        long kDim = 0,
        long nDim = 0,
        int bits = 4,
        int blockSize = 32,
        int maxThreads = 1)
    {
        int k = checked((int)(kDim > 0 ? kDim : a.Shape[^1]));
        int n = checked((int)(nDim > 0 ? nDim : bPacked.Shape[0]));
        int m = checked((int)(a.ElementCount / k));
        int bs = Math.Max(16, blockSize);
        int blocksPerCol = (k + bs - 1) / bs;
        int blobBytes = (bs * bits + 7) / 8;

        float[]? rentedA = null;
        float[]? rentedS = null;
        float[]? rentedBias = null;
        float[]? rentedOut = null;
        try
        {
            ReadOnlySpan<float> fa = TransformerOps.GetReadFloatSpan(a, m * k, null, 0, ref rentedA);
            int sLen = checked((int)scales.ElementCount);
            ReadOnlySpan<float> fs = TransformerOps.GetReadFloatSpan(scales, sLen, null, 0, ref rentedS);
            ReadOnlySpan<float> fb = bias is not null
                ? TransformerOps.GetReadFloatSpan(bias, checked((int)bias.ElementCount), null, 0, ref rentedBias)
                : ReadOnlySpan<float>.Empty;

            Span<float> dst = output.DataType == GlacierDataType.Float32
                ? output.FloatSpan
                : (rentedOut = ArrayPool<float>.Shared.Rent(m * n)).AsSpan(0, m * n);

            byte[] bBytes = bPacked.ByteData;
            int[]? gIdxArr = gIdx?.AsInt32s();
            float[] zpBuf = ArrayPool<float>.Shared.Rent(n * blocksPerCol);
            try
            {
                DecodeZeroPoints(zeroPoints, bits, n, blocksPerCol, zpBuf);

                for (int mi = 0; mi < m; mi++)
                {
                    ReadOnlySpan<float> aRow = fa.Slice(mi * k, k);
                    Span<float> cRow = dst.Slice(mi * n, n);

                    if (bits == 4 && gIdxArr is null)
                    {
                        MatMul4BitRow(aRow, bBytes, fs, zpBuf, fb, cRow, k, n, bs, blocksPerCol, blobBytes);
                    }
                    else
                    {
                        MatMulGenericNBitsRow(aRow, bBytes, fs, zpBuf, gIdxArr, fb, cRow, k, n, bits, bs, blocksPerCol, blobBytes);
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(zpBuf);
            }

            if (output.DataType != GlacierDataType.Float32)
            {
                TransformerOps.WriteFloatsToTensor(dst, output);
            }
        }
        finally
        {
            if (rentedA is not null) ArrayPool<float>.Shared.Return(rentedA);
            if (rentedS is not null) ArrayPool<float>.Shared.Return(rentedS);
            if (rentedBias is not null) ArrayPool<float>.Shared.Return(rentedBias);
            if (rentedOut is not null) ArrayPool<float>.Shared.Return(rentedOut);
        }
    }

    private static void DecodeZeroPoints(RuntimeTensor? zeroPoints, int bits, int n, int blocksPerCol, float[] dst)
    {
        int total = n * blocksPerCol;
        float defaultZp = bits == 4 ? 8f : (bits == 8 ? 128f : 0f);
        if (zeroPoints is null)
        {
            Array.Fill(dst, defaultZp, 0, total);
            return;
        }

        if (zeroPoints.DataType is GlacierDataType.Float32 or GlacierDataType.Float16 or GlacierDataType.BFloat16)
        {
            zeroPoints.CopyFloatsTo(dst.AsSpan(0, total));
            return;
        }

        byte[] raw = zeroPoints.ByteData;
        if (bits == 4)
        {
            int packedPerCol = (blocksPerCol + 1) / 2;
            if (raw.Length >= n * packedPerCol && raw.Length < total)
            {
                for (int ni = 0; ni < n; ni++)
                {
                    int rowOff = ni * packedPerCol;
                    for (int bi = 0; bi < blocksPerCol; bi++)
                    {
                        byte packed = raw[rowOff + (bi >> 1)];
                        int nib = (packed >> ((bi & 1) << 2)) & 0xF;
                        dst[ni * blocksPerCol + bi] = nib;
                    }
                }
                return;
            }
        }

        for (int i = 0; i < total && i < raw.Length; i++)
        {
            dst[i] = zeroPoints.DataType == GlacierDataType.Int8 ? (sbyte)raw[i] : raw[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MatMul4BitRow(
        ReadOnlySpan<float> aRow,
        byte[] bBytes,
        ReadOnlySpan<float> scales,
        float[] zeroPoints,
        ReadOnlySpan<float> bias,
        Span<float> cRow,
        int k,
        int n,
        int blockSize,
        int blocksPerCol,
        int blobBytes)
    {
        for (int ni = 0; ni < n; ni++)
        {
            double acc = ni < bias.Length ? bias[ni] : 0.0;
            int colByteBase = ni * blocksPerCol * blobBytes;
            int colScaleBase = ni * blocksPerCol;

            for (int bi = 0; bi < blocksPerCol; bi++)
            {
                int kStart = bi * blockSize;
                int kEnd = Math.Min(k, kStart + blockSize);
                int kLen = kEnd - kStart;
                float scale = scales[colScaleBase + bi];
                float zp = zeroPoints[colScaleBase + bi];
                int blobOff = colByteBase + bi * blobBytes;

                double blockDot = 0.0;
                double aSum = 0.0;

                int i = 0;
                int pairs = kLen & ~1;
                for (; i < pairs; i += 2)
                {
                    byte packed = bBytes[blobOff + (i >> 1)];
                    int q0 = packed & 0x0F;
                    int q1 = (packed >> 4) & 0x0F;
                    float a0 = aRow[kStart + i];
                    float a1 = aRow[kStart + i + 1];
                    blockDot += q0 * a0 + q1 * a1;
                    aSum += a0 + a1;
                }
                if (i < kLen)
                {
                    byte packed = bBytes[blobOff + (i >> 1)];
                    int q0 = packed & 0x0F;
                    float a0 = aRow[kStart + i];
                    blockDot += q0 * a0;
                    aSum += a0;
                }

                acc += (blockDot - zp * aSum) * scale;
            }

            cRow[ni] = (float)acc;
        }
    }

    private static void MatMulGenericNBitsRow(
        ReadOnlySpan<float> aRow,
        byte[] bBytes,
        ReadOnlySpan<float> scales,
        float[] zeroPoints,
        int[]? gIdx,
        ReadOnlySpan<float> bias,
        Span<float> cRow,
        int k,
        int n,
        int bits,
        int blockSize,
        int blocksPerCol,
        int blobBytes)
    {
        int mask = (1 << bits) - 1;
        for (int ni = 0; ni < n; ni++)
        {
            double acc = ni < bias.Length ? bias[ni] : 0.0;
            int colByteBase = ni * blocksPerCol * blobBytes;
            int colScaleBase = ni * blocksPerCol;

            for (int ki = 0; ki < k; ki++)
            {
                int storageBi = ki / blockSize;
                int inBlock = ki % blockSize;
                int groupIdx = gIdx is not null ? gIdx[ki] : storageBi;
                int bitOffset = inBlock * bits;
                int byteIdx = colByteBase + storageBi * blobBytes + (bitOffset >> 3);
                int shift = bitOffset & 7;
                int q = (bBytes[byteIdx] >> shift) & mask;
                float scale = scales[colScaleBase + groupIdx];
                float zp = zeroPoints[colScaleBase + groupIdx];
                acc += aRow[ki] * ((q - zp) * scale);
            }

            cRow[ni] = (float)acc;
        }
    }

    public static RuntimeTensor QuantizeLinearBlockwise(
        RuntimeTensor x,
        RuntimeTensor scale,
        RuntimeTensor? zeroPoint,
        GlacierDataType outputType,
        int axis = 1,
        int blockSize = 32)
    {
        var dst = new RuntimeTensor(outputType, x.Shape)
        {
            QuantScales = scale.AsFloats(),
            QuantZeroPoints = zeroPoint is not null ? zeroPoint.AsInt64s() : [],
            QuantizedAxis = axis
        };
        QuantizeLinearBlockwiseInto(x, scale, zeroPoint, dst, axis, blockSize);
        return dst;
    }

    internal static void QuantizeLinearBlockwiseInto(
        RuntimeTensor x,
        RuntimeTensor scale,
        RuntimeTensor? zeroPoint,
        RuntimeTensor dst,
        int axis = 1,
        int blockSize = 32)
    {
        int rank = x.Shape.Length;
        int ax = rank == 0 ? 0 : (axis < 0 ? rank + axis : axis);
        ax = Math.Clamp(ax, 0, Math.Max(0, rank - 1));

        int total = checked((int)x.ElementCount);
        float[]? rentedX = null, rentedS = null;
        float[]? rentedZ = null;
        try
        {
            ReadOnlySpan<float> fx = TransformerOps.GetReadFloatSpan(x, total, null, 0, ref rentedX);
            ReadOnlySpan<float> fs = TransformerOps.GetReadFloatSpan(scale, checked((int)scale.ElementCount), null, 0, ref rentedS);
            ReadOnlySpan<float> fz = zeroPoint is not null
                ? TransformerOps.GetReadFloatSpan(zeroPoint, checked((int)zeroPoint.ElementCount), null, 0, ref rentedZ)
                : ReadOnlySpan<float>.Empty;

            long[] xStrides = TensorManipulationOps.ComputeStrides(x.Shape);
            long[] sStrides = scale.Shape.Length == rank ? TensorManipulationOps.ComputeStrides(scale.Shape) : [];

            if (dst.DataType is GlacierDataType.Int4 or GlacierDataType.UInt4)
            {
                dst.ByteSpan.Clear();
            }

            for (int linear = 0; linear < total; linear++)
            {
                int sIdx = ResolveScaleIndex(linear, x.Shape, xStrides, scale.Shape, sStrides, ax, blockSize, fs.Length);
                float sc = fs[sIdx];
                float zp = sIdx < fz.Length ? fz[sIdx] : 0f;
                float qf = MathF.Round(fx[linear] / sc) + zp;

                switch (dst.DataType)
                {
                    case GlacierDataType.Int8:
                        dst.ByteData[linear] = unchecked((byte)(sbyte)Math.Clamp((int)qf, -128, 127));
                        break;
                    case GlacierDataType.UInt8:
                        dst.ByteData[linear] = (byte)Math.Clamp((int)qf, 0, 255);
                        break;
                    case GlacierDataType.Int4:
                    {
                        int qi = Math.Clamp((int)qf, -8, 7) & 0xF;
                        dst.ByteData[linear >> 1] |= (byte)(qi << ((linear & 1) << 2));
                        break;
                    }
                    case GlacierDataType.UInt4:
                    {
                        int qi = Math.Clamp((int)qf, 0, 15) & 0xF;
                        dst.ByteData[linear >> 1] |= (byte)(qi << ((linear & 1) << 2));
                        break;
                    }
                    default:
                        dst.ByteData[linear] = (byte)Math.Clamp((int)qf, 0, 255);
                        break;
                }
            }
        }
        finally
        {
            if (rentedX is not null) ArrayPool<float>.Shared.Return(rentedX);
            if (rentedS is not null) ArrayPool<float>.Shared.Return(rentedS);
            if (rentedZ is not null) ArrayPool<float>.Shared.Return(rentedZ);
        }
    }

    public static RuntimeTensor DequantizeLinearBlockwise(
        RuntimeTensor x,
        RuntimeTensor scale,
        RuntimeTensor? zeroPoint,
        GlacierDataType outputType = GlacierDataType.Float32,
        int axis = 1,
        int blockSize = 32)
    {
        var dst = new RuntimeTensor(outputType, x.Shape);
        DequantizeLinearBlockwiseInto(x, scale, zeroPoint, dst, axis, blockSize);
        return dst;
    }

    internal static void DequantizeLinearBlockwiseInto(
        RuntimeTensor x,
        RuntimeTensor scale,
        RuntimeTensor? zeroPoint,
        RuntimeTensor dst,
        int axis = 1,
        int blockSize = 32)
    {
        int rank = x.Shape.Length;
        int ax = rank == 0 ? 0 : (axis < 0 ? rank + axis : axis);
        ax = Math.Clamp(ax, 0, Math.Max(0, rank - 1));

        int total = checked((int)x.ElementCount);
        float[]? rentedX = null, rentedS = null, rentedZ = null;
        float[]? outBuf = dst.DataType == GlacierDataType.Float32 ? null : ArrayPool<float>.Shared.Rent(total);
        try
        {
            ReadOnlySpan<float> fx = TransformerOps.GetReadFloatSpan(x, total, null, 0, ref rentedX);
            ReadOnlySpan<float> fs = TransformerOps.GetReadFloatSpan(scale, checked((int)scale.ElementCount), null, 0, ref rentedS);
            ReadOnlySpan<float> fz = zeroPoint is not null
                ? TransformerOps.GetReadFloatSpan(zeroPoint, checked((int)zeroPoint.ElementCount), null, 0, ref rentedZ)
                : ReadOnlySpan<float>.Empty;

            Span<float> writeDst = outBuf is not null ? outBuf.AsSpan(0, total) : dst.FloatSpan;
            long[] xStrides = TensorManipulationOps.ComputeStrides(x.Shape);
            long[] sStrides = scale.Shape.Length == rank ? TensorManipulationOps.ComputeStrides(scale.Shape) : [];

            for (int linear = 0; linear < total; linear++)
            {
                int sIdx = ResolveScaleIndex(linear, x.Shape, xStrides, scale.Shape, sStrides, ax, blockSize, fs.Length);
                float sc = fs[sIdx];
                float zp = sIdx < fz.Length ? fz[sIdx] : 0f;
                writeDst[linear] = (fx[linear] - zp) * sc;
            }

            if (outBuf is not null)
            {
                TransformerOps.WriteFloatsToTensor(writeDst, dst);
            }
        }
        finally
        {
            if (rentedX is not null) ArrayPool<float>.Shared.Return(rentedX);
            if (rentedS is not null) ArrayPool<float>.Shared.Return(rentedS);
            if (rentedZ is not null) ArrayPool<float>.Shared.Return(rentedZ);
            if (outBuf is not null) ArrayPool<float>.Shared.Return(outBuf);
        }
    }

    private static int ResolveScaleIndex(
        int linear,
        long[] xShape,
        long[] xStrides,
        long[] sShape,
        long[] sStrides,
        int axis,
        int blockSize,
        int scaleLen)
    {
        if (scaleLen == 1) return 0;
        int rank = xShape.Length;
        if (sShape.Length == 1 && rank > 0)
        {
            long coord = (linear / xStrides[axis]) % xShape[axis];
            return (int)(coord % scaleLen);
        }
        if (sShape.Length == rank)
        {
            long rem = linear;
            int idx = 0;
            for (int d = 0; d < rank; d++)
            {
                long coord = rem / xStrides[d];
                rem %= xStrides[d];
                long sCoord = d == axis && blockSize > 0 && sShape[d] < xShape[d]
                    ? coord / blockSize
                    : (sShape[d] == 1 ? 0 : coord);
                idx += (int)(sCoord * sStrides[d]);
            }
            return idx;
        }
        return linear % scaleLen;
    }
}
