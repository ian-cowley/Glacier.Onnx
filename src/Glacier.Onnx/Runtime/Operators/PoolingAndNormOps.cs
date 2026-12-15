using System.Buffers;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime.Operators;

public static unsafe class PoolingAndNormOps
{
    public static RuntimeTensor Pool2D(RuntimeTensor x, GlacierNode node, bool isMax)
    {
        long[] outShape = InferPool2DOutShape(x.Shape, node);
        var dt = isMax && x.DataType is GlacierDataType.Int8 or GlacierDataType.UInt8 ? x.DataType : GlacierDataType.Float32;
        var outT = new RuntimeTensor(dt, outShape);
        Pool2DInto(x, node, isMax, outT);
        return outT;
    }

    internal static long[] InferPool2DOutShape(long[] xShape, GlacierNode node)
    {
        int batch = (int)xShape[0], channels = (int)xShape[1], inH = (int)xShape[2], inW = (int)xShape[3];
        long[] kernel = node.GetInts("kernel_shape", [2, 2]);
        long[] strides = node.GetInts("strides", [1, 1]);
        long[] pads = node.GetInts("pads", [0, 0, 0, 0]);
        string autoPad = node.GetString("auto_pad", "NOTSET");
        bool ceilMode = node.GetInt("ceil_mode", 0) != 0;

        int kH = (int)kernel[0], kW = (int)(kernel.Length > 1 ? kernel[1] : kernel[0]);
        int sH = (int)strides[0], sW = (int)(strides.Length > 1 ? strides[1] : strides[0]);
        int padT = (int)pads[0], padL = (int)(pads.Length > 1 ? pads[1] : 0);
        int padB = (int)(pads.Length > 2 ? pads[2] : padT);
        int padR = (int)(pads.Length > 3 ? pads[3] : padL);

        if (autoPad is "SAME_UPPER" or "SAME_LOWER")
        {
            int outHTmp = (inH + sH - 1) / sH;
            int outWTmp = (inW + sW - 1) / sW;
            int totalH = Math.Max(0, (outHTmp - 1) * sH + kH - inH);
            int totalW = Math.Max(0, (outWTmp - 1) * sW + kW - inW);
            padT = autoPad == "SAME_UPPER" ? totalH / 2 : totalH - totalH / 2;
            padB = totalH - padT;
            padL = autoPad == "SAME_UPPER" ? totalW / 2 : totalW - totalW / 2;
            padR = totalW - padL;
        }

        int outH = ceilMode
            ? (int)Math.Ceiling((inH + padT + padB - kH) / (double)sH) + 1
            : (inH + padT + padB - kH) / sH + 1;
        int outW = ceilMode
            ? (int)Math.Ceiling((inW + padL + padR - kW) / (double)sW) + 1
            : (inW + padL + padR - kW) / sW + 1;
        return [batch, channels, outH, outW];
    }

    internal static void Pool2DInto(RuntimeTensor x, GlacierNode node, bool isMax, RuntimeTensor outT)
    {
        int batch = (int)x.Shape[0];
        int channels = (int)x.Shape[1];
        int inH = (int)x.Shape[2];
        int inW = (int)x.Shape[3];

        long[] kernel = node.GetInts("kernel_shape", [2, 2]);
        long[] strides = node.GetInts("strides", [1, 1]);
        long[] pads = node.GetInts("pads", [0, 0, 0, 0]);
        string autoPad = node.GetString("auto_pad", "NOTSET");
        bool ceilMode = node.GetInt("ceil_mode", 0) != 0;
        bool countIncludePad = node.GetInt("count_include_pad", 0) != 0;

        int kH = (int)kernel[0], kW = (int)(kernel.Length > 1 ? kernel[1] : kernel[0]);
        int sH = (int)strides[0], sW = (int)(strides.Length > 1 ? strides[1] : strides[0]);
        int padT = (int)pads[0], padL = (int)(pads.Length > 1 ? pads[1] : 0);
        int padB = (int)(pads.Length > 2 ? pads[2] : padT);
        int padR = (int)(pads.Length > 3 ? pads[3] : padL);

        if (autoPad is "SAME_UPPER" or "SAME_LOWER")
        {
            int outHTmp = (inH + sH - 1) / sH;
            int outWTmp = (inW + sW - 1) / sW;
            int totalH = Math.Max(0, (outHTmp - 1) * sH + kH - inH);
            int totalW = Math.Max(0, (outWTmp - 1) * sW + kW - inW);
            padT = autoPad == "SAME_UPPER" ? totalH / 2 : totalH - totalH / 2;
            padB = totalH - padT;
            padL = autoPad == "SAME_UPPER" ? totalW / 2 : totalW - totalW / 2;
            padR = totalW - padL;
        }

        int outH = ceilMode
            ? (int)Math.Ceiling((inH + padT + padB - kH) / (double)sH) + 1
            : (inH + padT + padB - kH) / sH + 1;
        int outW = ceilMode
            ? (int)Math.Ceiling((inW + padL + padR - kW) / (double)sW) + 1
            : (inW + padL + padR - kW) / sW + 1;

        if (isMax && x.DataType is GlacierDataType.Int8 or GlacierDataType.UInt8)
        {
            outT.QuantScales = x.QuantScales.Length > 0 ? [.. x.QuantScales] : [];
            outT.QuantZeroPoints = x.QuantZeroPoints.Length > 0 ? [.. x.QuantZeroPoints] : [];
            outT.QuantizedAxis = x.QuantizedAxis;
            bool isSigned = x.DataType == GlacierDataType.Int8;
            ReadOnlySpan<byte> bx = x.ByteSpan;
            Span<byte> bdst = outT.ByteSpan;
            for (int n = 0; n < batch; n++)
            {
                for (int c = 0; c < channels; c++)
                {
                    int inOff = (n * channels + c) * inH * inW;
                    int outOff = (n * channels + c) * outH * outW;
                    for (int oh = 0; oh < outH; oh++)
                    {
                        for (int ow = 0; ow < outW; ow++)
                        {
                            int best = int.MinValue;
                            for (int kh = 0; kh < kH; kh++)
                            {
                                int ih = oh * sH - padT + kh;
                                if ((uint)ih >= (uint)inH) continue;
                                for (int kw = 0; kw < kW; kw++)
                                {
                                    int iw = ow * sW - padL + kw;
                                    if ((uint)iw >= (uint)inW) continue;
                                    byte raw = bx[inOff + ih * inW + iw];
                                    int v = isSigned ? (sbyte)raw : raw;
                                    if (v > best) best = v;
                                }
                            }
                            bdst[outOff + oh * outW + ow] = isSigned ? unchecked((byte)(sbyte)best) : (byte)best;
                        }
                    }
                }
            }
            return;
        }

        float[]? rented = null;
        try
        {
            ReadOnlySpan<float> fx = LinalgAndConvOps.GetFloatSpan(x, ref rented);
            Span<float> dst = outT.FloatSpan;

            for (int n = 0; n < batch; n++)
            {
                for (int c = 0; c < channels; c++)
                {
                    int inOff = (n * channels + c) * inH * inW;
                    int outOff = (n * channels + c) * outH * outW;
                    for (int oh = 0; oh < outH; oh++)
                    {
                        for (int ow = 0; ow < outW; ow++)
                        {
                            if (isMax)
                            {
                                float best = float.NegativeInfinity;
                                for (int kh = 0; kh < kH; kh++)
                                {
                                    int ih = oh * sH - padT + kh;
                                    if ((uint)ih >= (uint)inH) continue;
                                    for (int kw = 0; kw < kW; kw++)
                                    {
                                        int iw = ow * sW - padL + kw;
                                        if ((uint)iw >= (uint)inW) continue;
                                        float v = fx[inOff + ih * inW + iw];
                                        if (v > best) best = v;
                                    }
                                }
                                dst[outOff + oh * outW + ow] = best;
                            }
                            else
                            {
                                float sum = 0f;
                                int count = 0;
                                for (int kh = 0; kh < kH; kh++)
                                {
                                    int ih = oh * sH - padT + kh;
                                    for (int kw = 0; kw < kW; kw++)
                                    {
                                        int iw = ow * sW - padL + kw;
                                        if ((uint)ih < (uint)inH && (uint)iw < (uint)inW)
                                        {
                                            sum += fx[inOff + ih * inW + iw];
                                            count++;
                                        }
                                        else if (countIncludePad && ih >= -padT && ih < inH + padB && iw >= -padL && iw < inW + padR)
                                        {
                                            count++;
                                        }
                                    }
                                }
                                dst[outOff + oh * outW + ow] = count > 0 ? sum / count : 0f;
                            }
                        }
                    }
                }
            }
        }
        finally
        {
            if (rented is not null) ArrayPool<float>.Shared.Return(rented);
        }
    }

    public static RuntimeTensor GlobalPool(RuntimeTensor x, bool isMax)
    {
        long[] outShape = new long[x.Shape.Length];
        outShape[0] = x.Shape[0];
        outShape[1] = x.Shape[1];
        for (int d = 2; d < outShape.Length; d++) outShape[d] = 1;
        var outT = new RuntimeTensor(GlacierDataType.Float32, outShape);
        GlobalPoolInto(x, isMax, outT);
        return outT;
    }

    internal static void GlobalPoolInto(RuntimeTensor x, bool isMax, RuntimeTensor outT)
    {
        int batch = (int)x.Shape[0];
        int channels = (int)x.Shape[1];
        long spatial = 1;
        for (int d = 2; d < x.Shape.Length; d++) spatial *= x.Shape[d];
        int sp = (int)spatial;

        float[]? rented = null;
        try
        {
            ReadOnlySpan<float> fx = LinalgAndConvOps.GetFloatSpan(x, ref rented);
            Span<float> dst = outT.FloatSpan;

            for (int n = 0; n < batch; n++)
            {
                for (int c = 0; c < channels; c++)
                {
                    ReadOnlySpan<float> slice = fx.Slice((n * channels + c) * sp, sp);
                    if (isMax)
                    {
                        float best = float.NegativeInfinity;
                        for (int i = 0; i < sp; i++)
                        {
                            if (slice[i] > best) best = slice[i];
                        }
                        dst[n * channels + c] = best;
                    }
                    else
                    {
                        dst[n * channels + c] = SimdKernels.Sum(slice) / sp;
                    }
                }
            }
        }
        finally
        {
            if (rented is not null) ArrayPool<float>.Shared.Return(rented);
        }
    }

    public static RuntimeTensor BatchNormalization(
        RuntimeTensor x,
        RuntimeTensor scale,
        RuntimeTensor bias,
        RuntimeTensor mean,
        RuntimeTensor var,
        float epsilon)
    {
        var outT = new RuntimeTensor(GlacierDataType.Float32, x.Shape);
        BatchNormalizationInto(x, scale, bias, mean, var, epsilon, outT);
        return outT;
    }

    internal static void BatchNormalizationInto(
        RuntimeTensor x,
        RuntimeTensor scale,
        RuntimeTensor bias,
        RuntimeTensor mean,
        RuntimeTensor var,
        float epsilon,
        RuntimeTensor outT)
    {
        float[]? rx = null, rs = null, rb = null, rm = null, rv = null;
        int channels = x.Shape.Length >= 2 ? (int)x.Shape[1] : (int)x.Shape[0];
        long batch = x.Shape.Length >= 2 ? x.Shape[0] : 1;
        long spatial = 1;
        for (int d = 2; d < x.Shape.Length; d++) spatial *= x.Shape[d];
        int sp = (int)spatial;

        float[] invStd = ArrayPool<float>.Shared.Rent(channels);
        try
        {
            ReadOnlySpan<float> fx = LinalgAndConvOps.GetFloatSpan(x, ref rx);
            ReadOnlySpan<float> fScale = LinalgAndConvOps.GetFloatSpan(scale, ref rs);
            ReadOnlySpan<float> fBias = LinalgAndConvOps.GetFloatSpan(bias, ref rb);
            ReadOnlySpan<float> fMean = LinalgAndConvOps.GetFloatSpan(mean, ref rm);
            ReadOnlySpan<float> fVar = LinalgAndConvOps.GetFloatSpan(var, ref rv);
            Span<float> dst = outT.FloatSpan;

            for (int c = 0; c < channels; c++)
            {
                invStd[c] = fScale[c] / MathF.Sqrt(fVar[c] + epsilon);
            }

            fixed (float* pX = fx, pD = dst)
            {
                for (long n = 0; n < batch; n++)
                {
                    for (int c = 0; c < channels; c++)
                    {
                        float m = fMean[c];
                        float a = invStd[c];
                        float b = fBias[c];
                        int off = (int)((n * channels + c) * sp);
                        int p = 0;
                        if (Avx512F.IsSupported && sp >= 16)
                        {
                            var vm = Vector512.Create(m);
                            var va = Vector512.Create(a);
                            var vb = Vector512.Create(b);
                            for (; p <= sp - 16; p += 16)
                            {
                                var vx = Avx512F.LoadVector512(pX + off + p);
                                var res = Avx512F.FusedMultiplyAdd(Avx512F.Subtract(vx, vm), va, vb);
                                Avx512F.Store(pD + off + p, res);
                            }
                        }
                        for (; p < sp; p++)
                        {
                            pD[off + p] = (pX[off + p] - m) * a + b;
                        }
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(invStd);
            if (rx is not null) ArrayPool<float>.Shared.Return(rx);
            if (rs is not null) ArrayPool<float>.Shared.Return(rs);
            if (rb is not null) ArrayPool<float>.Shared.Return(rb);
            if (rm is not null) ArrayPool<float>.Shared.Return(rm);
            if (rv is not null) ArrayPool<float>.Shared.Return(rv);
        }
    }

    public static RuntimeTensor LayerNormalization(
        RuntimeTensor x,
        RuntimeTensor scale,
        RuntimeTensor? bias,
        int axis,
        float epsilon)
    {
        var outT = new RuntimeTensor(GlacierDataType.Float32, x.Shape);
        LayerNormalizationInto(x, scale, bias, axis, epsilon, outT);
        return outT;
    }

    internal static void LayerNormalizationInto(
        RuntimeTensor x,
        RuntimeTensor scale,
        RuntimeTensor? bias,
        int axis,
        float epsilon,
        RuntimeTensor outT)
    {
        float[]? rx = null, rs = null, rb = null;
        try
        {
            ReadOnlySpan<float> fx = LinalgAndConvOps.GetFloatSpan(x, ref rx);
            ReadOnlySpan<float> fScale = LinalgAndConvOps.GetFloatSpan(scale, ref rs);
            ReadOnlySpan<float> fBias = bias is not null ? LinalgAndConvOps.GetFloatSpan(bias, ref rb) : ReadOnlySpan<float>.Empty;
            Span<float> dst = outT.FloatSpan;

            int normAxis = axis < 0 ? axis + x.Shape.Length : axis;
            long outer = 1;
            for (int d = 0; d < normAxis; d++) outer *= x.Shape[d];
            long normSize = 1;
            for (int d = normAxis; d < x.Shape.Length; d++) normSize *= x.Shape[d];

            int nSize = (int)normSize;
            for (long o = 0; o < outer; o++)
            {
                int off = (int)(o * nSize);
                ReadOnlySpan<float> slice = fx.Slice(off, nSize);
                float mean = SimdKernels.Sum(slice) / nSize;

                float varSum = 0f;
                int i = 0;
                if (Avx512F.IsSupported && nSize >= 16)
                {
                    var vMean = Vector512.Create(mean);
                    var vVar = Vector512<float>.Zero;
                    fixed (float* pS = slice)
                    {
                        for (; i <= nSize - 16; i += 16)
                        {
                            var diff = Avx512F.Subtract(Avx512F.LoadVector512(pS + i), vMean);
                            vVar = Avx512F.FusedMultiplyAdd(diff, diff, vVar);
                        }
                    }
                    varSum = Vector512.Sum(vVar);
                }
                for (; i < nSize; i++)
                {
                    float diff = slice[i] - mean;
                    varSum += diff * diff;
                }
                float invStd = 1f / MathF.Sqrt(varSum / nSize + epsilon);

                for (int k = 0; k < nSize; k++)
                {
                    float norm = (slice[k] - mean) * invStd;
                    float val = norm * fScale[k % fScale.Length];
                    if (!fBias.IsEmpty) val += fBias[k % fBias.Length];
                    dst[off + k] = val;
                }
            }
        }
        finally
        {
            if (rx is not null) ArrayPool<float>.Shared.Return(rx);
            if (rs is not null) ArrayPool<float>.Shared.Return(rs);
            if (rb is not null) ArrayPool<float>.Shared.Return(rb);
        }
    }
}
