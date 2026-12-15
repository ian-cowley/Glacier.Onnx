using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime.Operators;

public static unsafe class LinalgAndConvOps
{
    public static RuntimeTensor MatMul(RuntimeTensor a, RuntimeTensor b)
    {
        long[] outShape = InferMatMulOutShape(a.Shape, b.Shape);
        var result = new RuntimeTensor(GlacierDataType.Float32, outShape);
        MatMulInto(a, b, result);
        return result;
    }

    internal static long[] InferMatMulOutShape(long[] aShapeOrig, long[] bShapeOrig)
    {
        if (aShapeOrig.Length == 2 && bShapeOrig.Length == 2)
        {
            return [aShapeOrig[0], bShapeOrig[1]];
        }
        long[] aShape = aShapeOrig.Length == 1 ? [1, aShapeOrig[0]] : aShapeOrig;
        long[] bShape = bShapeOrig.Length == 1 ? [bShapeOrig[0], 1] : bShapeOrig;
        long[] outBatch = ElementwiseAndActivationOps.BroadcastShape(aShape[..^2], bShape[..^2]);
        long m2 = aShape[^2], n2 = bShape[^1];
        if (aShapeOrig.Length == 1 && bShapeOrig.Length == 1) return [1];
        if (aShapeOrig.Length == 1) return [.. outBatch, n2];
        if (bShapeOrig.Length == 1) return [.. outBatch, m2];
        return [.. outBatch, m2, n2];
    }

    internal static void MatMulInto(RuntimeTensor a, RuntimeTensor b, RuntimeTensor result, int maxThreads = 1)
    {
        float[]? rentedA = null;
        float[]? rentedB = null;
        try
        {
            ReadOnlySpan<float> fa = GetFloatSpan(a, ref rentedA);
            ReadOnlySpan<float> fb = GetFloatSpan(b, ref rentedB);

            if (a.Shape.Length == 2 && b.Shape.Length == 2)
            {
                int m = (int)a.Shape[0], k = (int)a.Shape[1], n = (int)b.Shape[1];
                SimdKernels.Gemm(fa, m, k, false, fb, k, n, false, result.FloatSpan, 1f, 0f, maxThreads);
                return;
            }

            ReadOnlySpan<long> aShape = a.Shape.Length == 1 ? [1, a.Shape[0]] : a.Shape;
            ReadOnlySpan<long> bShape = b.Shape.Length == 1 ? [bShapeLength0(b), 1] : b.Shape;

            int m2 = (int)aShape[^2], k2 = (int)aShape[^1], n2 = (int)bShape[^1];
            long batchCount = 1;
            int batchDims = result.Shape.Length - (a.Shape.Length == 1 || b.Shape.Length == 1 ? 1 : 2);
            if (a.Shape.Length == 1 && b.Shape.Length == 1) batchDims = 0;
            for (int d = 0; d < batchDims; d++) batchCount *= result.Shape[d];

            long aMatSize = (long)m2 * k2;
            long bMatSize = (long)k2 * n2;
            long aTotalMats = Math.Max(1, fa.Length / aMatSize);
            long bTotalMats = Math.Max(1, fb.Length / bMatSize);
            Span<float> dst = result.FloatSpan;

            for (long bi = 0; bi < batchCount; bi++)
            {
                long aOff = (bi % aTotalMats) * aMatSize;
                long bOff = (bi % bTotalMats) * bMatSize;
                long cOff = bi * (m2 * n2);
                SimdKernels.Gemm(
                    fa.Slice((int)aOff, (int)aMatSize), m2, k2, false,
                    fb.Slice((int)bOff, (int)bMatSize), k2, n2, false,
                    dst.Slice((int)cOff, m2 * n2), 1f, 0f, maxThreads);
            }
        }
        finally
        {
            if (rentedA is not null) ArrayPool<float>.Shared.Return(rentedA);
            if (rentedB is not null) ArrayPool<float>.Shared.Return(rentedB);
        }

        static long bShapeLength0(RuntimeTensor bt) => bt.Shape[0];
    }

    internal static void MatMulAddInto(RuntimeTensor a, RuntimeTensor b, RuntimeTensor bias, RuntimeTensor result, int maxThreads = 1)
    {
        MatMulInto(a, b, result, maxThreads);
        AddBiasBroadcastInPlace(result.FloatSpan, bias, result.Shape);
    }

    public static RuntimeTensor Gemm(RuntimeTensor a, RuntimeTensor b, RuntimeTensor? c, GlacierNode node)
    {
        bool transA = node.GetInt("transA", 0) != 0;
        bool transB = node.GetInt("transB", 0) != 0;
        int aRows = a.Shape.Length >= 2 ? (int)a.Shape[0] : 1;
        int aCols = a.Shape.Length >= 2 ? (int)a.Shape[1] : (int)a.Shape[0];
        int bRows = (int)b.Shape[0];
        int m = transA ? aCols : aRows;
        int n = transB ? bRows : (b.Shape.Length >= 2 ? (int)b.Shape[1] : 1);
        var outT = new RuntimeTensor(GlacierDataType.Float32, [m, n]);
        GemmInto(a, b, c, node, outT, FusedActivationKind.None, 1);
        return outT;
    }

    internal static void GemmInto(
        RuntimeTensor a,
        RuntimeTensor b,
        RuntimeTensor? c,
        GlacierNode node,
        RuntimeTensor outT,
        FusedActivationKind fusedAct = FusedActivationKind.None,
        int maxThreads = 1)
    {
        bool transA = node.GetInt("transA", 0) != 0;
        bool transB = node.GetInt("transB", 0) != 0;
        float alpha = node.Attributes.ContainsKey("alpha") ? node.GetFloat("alpha", 1f) : 1f;
        float beta = node.Attributes.ContainsKey("beta") ? node.GetFloat("beta", 1f) : 1f;

        int aRows = a.Shape.Length >= 2 ? (int)a.Shape[0] : 1;
        int aCols = a.Shape.Length >= 2 ? (int)a.Shape[1] : (int)a.Shape[0];
        int bRows = (int)b.Shape[0];
        int bCols = b.Shape.Length >= 2 ? (int)b.Shape[1] : 1;

        int m = transA ? aCols : aRows;
        int n = transB ? bRows : bCols;

        Span<float> dst = outT.FloatSpan;

        float[]? rentedC = null;
        if (c is not null && beta != 0f)
        {
            ReadOnlySpan<float> fc = GetFloatSpan(c, ref rentedC);
            try
            {
                if (fc.Length == n)
                {
                    for (int i = 0; i < m; i++) fc.CopyTo(dst.Slice(i * n, n));
                }
                else if (fc.Length == m * n)
                {
                    fc.CopyTo(dst);
                }
                else if (fc.Length == 1)
                {
                    dst.Fill(fc[0]);
                }
                else if (fc.Length == m)
                {
                    for (int i = 0; i < m; i++) dst.Slice(i * n, n).Fill(fc[i]);
                }
            }
            finally
            {
                if (rentedC is not null) ArrayPool<float>.Shared.Return(rentedC);
            }
        }

        float[]? rentedA = null;
        float[]? rentedB = null;
        try
        {
            ReadOnlySpan<float> fa = GetFloatSpan(a, ref rentedA);
            ReadOnlySpan<float> fb = GetFloatSpan(b, ref rentedB);
            SimdKernels.Gemm(fa, aRows, aCols, transA, fb, bRows, bCols, transB, dst, alpha, c is not null ? beta : 0f, maxThreads);
        }
        finally
        {
            if (rentedA is not null) ArrayPool<float>.Shared.Return(rentedA);
            if (rentedB is not null) ArrayPool<float>.Shared.Return(rentedB);
        }

        if (fusedAct != FusedActivationKind.None)
        {
            SimdKernels.ApplyActivationInPlace(dst, fusedAct);
        }
    }

    public static RuntimeTensor Conv(RuntimeTensor x, RuntimeTensor w, RuntimeTensor? bias, GlacierNode node)
    {
        bool is1D = x.Shape.Length == 3;
        long[] outShape = InferConvOutShape(x.Shape, w.Shape, node, is1D);
        var outT = new RuntimeTensor(GlacierDataType.Float32, outShape);
        ConvInto(x, w, bias, node, outT, FusedActivationKind.None, 1);
        return outT;
    }

    private static readonly long[] s_ones1 = [1];
    private static readonly long[] s_ones2 = [1, 1];
    private static readonly long[] s_zeros2 = [0, 0];
    private static readonly long[] s_zeros4 = [0, 0, 0, 0];

    internal static long[] InferConvOutShape(long[] xOrig, long[] wOrig, GlacierNode node, bool is1D)
    {
        long[] res = new long[is1D ? 3 : 4];
        InferConvOutShape(xOrig, wOrig, node, is1D, res);
        return res;
    }

    internal static void InferConvOutShape(long[] xOrig, long[] wOrig, GlacierNode node, bool is1D, Span<long> dst)
    {
        int inH = is1D ? 1 : (int)xOrig[2];
        int inW = is1D ? (int)xOrig[2] : (int)xOrig[3];
        int outC = (int)wOrig[0];
        int kH = is1D ? 1 : (int)wOrig[2];
        int kW = is1D ? (int)wOrig[2] : (int)wOrig[3];

        long[] strides = node.GetInts("strides", is1D ? s_ones1 : s_ones2);
        long[] dilations = node.GetInts("dilations", is1D ? s_ones1 : s_ones2);
        long[] pads = node.GetInts("pads", is1D ? s_zeros2 : s_zeros4);
        string autoPad = node.GetString("auto_pad", "NOTSET");

        int sH = is1D ? 1 : (int)(strides.Length >= 2 ? strides[0] : 1);
        int sW = is1D ? (int)strides[0] : (int)(strides.Length >= 2 ? strides[1] : 1);
        int dH = is1D ? 1 : (int)(dilations.Length >= 2 ? dilations[0] : 1);
        int dW = is1D ? (int)dilations[0] : (int)(dilations.Length >= 2 ? dilations[1] : 1);

        int padT = is1D ? 0 : (int)(pads.Length >= 4 ? pads[0] : 0);
        int padL = is1D ? (int)pads[0] : (int)(pads.Length >= 4 ? pads[1] : 0);
        int padB = is1D ? 0 : (int)(pads.Length >= 4 ? pads[2] : 0);
        int padR = is1D ? (int)(pads.Length >= 2 ? pads[1] : pads[0]) : (int)(pads.Length >= 4 ? pads[3] : 0);

        int effKH = dH * (kH - 1) + 1;
        int effKW = dW * (kW - 1) + 1;
        if (autoPad is "SAME_UPPER" or "SAME_LOWER")
        {
            int outHTmp = (inH + sH - 1) / sH;
            int outWTmp = (inW + sW - 1) / sW;
            int totalPadH = Math.Max(0, (outHTmp - 1) * sH + effKH - inH);
            int totalPadW = Math.Max(0, (outWTmp - 1) * sW + effKW - inW);
            padT = autoPad == "SAME_UPPER" ? totalPadH / 2 : totalPadH - totalPadH / 2;
            padB = totalPadH - padT;
            padL = autoPad == "SAME_UPPER" ? totalPadW / 2 : totalPadW - totalPadW / 2;
            padR = totalPadW - padL;
        }
        int outH = (inH + padT + padB - effKH) / sH + 1;
        int outW = (inW + padL + padR - effKW) / sW + 1;
        dst[0] = xOrig[0];
        dst[1] = outC;
        if (is1D)
        {
            dst[2] = outW;
        }
        else
        {
            dst[2] = outH;
            dst[3] = outW;
        }
    }

    internal static void ConvInto(
        RuntimeTensor x,
        RuntimeTensor w,
        RuntimeTensor? bias,
        GlacierNode node,
        RuntimeTensor outT,
        FusedActivationKind fusedAct = FusedActivationKind.None,
        int maxThreads = 1,
        ExecutionWorkspace? workspace = null)
    {
        bool is1D = x.Shape.Length == 3;
        int batch = (int)x.Shape[0];
        int inC = (int)x.Shape[1];
        int inH = is1D ? 1 : (int)x.Shape[2];
        int inW = is1D ? (int)x.Shape[2] : (int)x.Shape[3];

        int outC = (int)w.Shape[0];
        int wInC = (int)w.Shape[1];
        int kH = is1D ? 1 : (int)w.Shape[2];
        int kW = is1D ? (int)w.Shape[2] : (int)w.Shape[3];

        int groups = (int)node.GetInt("group", 1);
        long[] strides = node.GetInts("strides", is1D ? s_ones1 : s_ones2);
        long[] dilations = node.GetInts("dilations", is1D ? s_ones1 : s_ones2);
        long[] pads = node.GetInts("pads", is1D ? s_zeros2 : s_zeros4);
        string autoPad = node.GetString("auto_pad", "NOTSET");

        int sH = is1D ? 1 : (int)(strides.Length >= 2 ? strides[0] : 1);
        int sW = is1D ? (int)strides[0] : (int)(strides.Length >= 2 ? strides[1] : 1);
        int dH = is1D ? 1 : (int)(dilations.Length >= 2 ? dilations[0] : 1);
        int dW = is1D ? (int)dilations[0] : (int)(dilations.Length >= 2 ? dilations[1] : 1);

        int padT = is1D ? 0 : (int)(pads.Length >= 4 ? pads[0] : 0);
        int padL = is1D ? (int)pads[0] : (int)(pads.Length >= 4 ? pads[1] : 0);
        int padB = is1D ? 0 : (int)(pads.Length >= 4 ? pads[2] : 0);
        int padR = is1D ? (int)(pads.Length >= 2 ? pads[1] : pads[0]) : (int)(pads.Length >= 4 ? pads[3] : 0);

        int effKH = dH * (kH - 1) + 1;
        int effKW = dW * (kW - 1) + 1;

        if (autoPad is "SAME_UPPER" or "SAME_LOWER")
        {
            int outHTmp = (inH + sH - 1) / sH;
            int outWTmp = (inW + sW - 1) / sW;
            int totalPadH = Math.Max(0, (outHTmp - 1) * sH + effKH - inH);
            int totalPadW = Math.Max(0, (outWTmp - 1) * sW + effKW - inW);
            if (autoPad == "SAME_UPPER")
            {
                padT = totalPadH / 2;
                padB = totalPadH - padT;
                padL = totalPadW / 2;
                padR = totalPadW - padL;
            }
            else
            {
                padB = totalPadH / 2;
                padT = totalPadH - padB;
                padR = totalPadW / 2;
                padL = totalPadW - padR;
            }
        }

        int outH = (inH + padT + padB - effKH) / sH + 1;
        int outW = (inW + padL + padR - effKW) / sW + 1;

        float[]? rentedX = null;
        float[]? rentedW = null;
        float[]? rentedB = null;
        float[]? rentedCol = null;

        try
        {
            ReadOnlySpan<float> fx = GetFloatSpan(x, ref rentedX);
            ReadOnlySpan<float> fw = GetFloatSpan(w, ref rentedW);
            ReadOnlySpan<float> fb = bias is not null ? GetFloatSpan(bias, ref rentedB) : ReadOnlySpan<float>.Empty;
            Span<float> dst = outT.FloatSpan;

            int outCPerGroup = outC / groups;
            int colRows = wInC * kH * kW;
            int colCols = outH * outW;

            // Fast path: 1x1 pointwise convolution with stride=1, pad=0, groups=1 (zero im2col)
            if (kH == 1 && kW == 1 && sH == 1 && sW == 1 && padT == 0 && padL == 0 && padB == 0 && padR == 0 && groups == 1)
            {
                int inPlane = inC * colCols;
                int outPlane = outC * colCols;
                for (int n = 0; n < batch; n++)
                {
                    SimdKernels.Gemm(
                        fw, outC, inC, false,
                        fx.Slice(n * inPlane, inPlane), inC, colCols, false,
                        dst.Slice(n * outPlane, outPlane), 1f, 0f, maxThreads);
                }
            }
            else
            {
                int colSize = colRows * colCols;
                Span<float> colBuffer = workspace is not null
                    ? workspace.RentScratchFloats(colSize)
                    : (rentedCol = ArrayPool<float>.Shared.Rent(colSize)).AsSpan(0, colSize);

                fixed (float* pX = fx, pCol = colBuffer)
                {
                    for (int n = 0; n < batch; n++)
                    {
                        for (int g = 0; g < groups; g++)
                        {
                            int inCStart = g * wInC;
                            int outCStart = g * outCPerGroup;

                            int colRow = 0;
                            for (int ic = 0; ic < wInC; ic++)
                            {
                                float* xPlane = pX + (n * inC + (inCStart + ic)) * inH * inW;
                                for (int kh = 0; kh < kH; kh++)
                                {
                                    for (int kw = 0; kw < kW; kw++)
                                    {
                                        float* dstRow = pCol + colRow * colCols;
                                        for (int oh = 0; oh < outH; oh++)
                                        {
                                            int ih = oh * sH - padT + kh * dH;
                                            float* dstSpan = dstRow + oh * outW;
                                            if ((uint)ih >= (uint)inH)
                                            {
                                                new Span<float>(dstSpan, outW).Clear();
                                                continue;
                                            }
                                            float* xRow = xPlane + ih * inW;
                                            if (sW == 1 && dW == 1)
                                            {
                                                int leftZero = Math.Clamp(padL - kw, 0, outW);
                                                int validStart = Math.Max(0, padL - kw);
                                                int validEnd = Math.Min(outW, inW + padL - kw);
                                                if (leftZero > 0) new Span<float>(dstSpan, leftZero).Clear();
                                                if (validEnd > validStart)
                                                {
                                                    int srcOff = validStart - padL + kw;
                                                    int len = validEnd - validStart;
                                                    Buffer.MemoryCopy(xRow + srcOff, dstSpan + validStart, (long)len * 4, (long)len * 4);
                                                }
                                                if (validEnd < outW)
                                                {
                                                    int tailStart = Math.Max(leftZero, validEnd);
                                                    if (tailStart < outW) new Span<float>(dstSpan + tailStart, outW - tailStart).Clear();
                                                }
                                            }
                                            else
                                            {
                                                for (int ow = 0; ow < outW; ow++)
                                                {
                                                    int iw = ow * sW - padL + kw * dW;
                                                    dstSpan[ow] = (uint)iw < (uint)inW ? xRow[iw] : 0f;
                                                }
                                            }
                                        }
                                        colRow++;
                                    }
                                }
                            }

                            int wGroupOff = outCStart * colRows;
                            int outGroupOff = (n * outC + outCStart) * colCols;
                            SimdKernels.Gemm(
                                fw.Slice(wGroupOff, outCPerGroup * colRows), outCPerGroup, colRows, false,
                                colBuffer, colRows, colCols, false,
                                dst.Slice(outGroupOff, outCPerGroup * colCols), 1f, 0f, maxThreads);
                        }
                    }
                }
            }

            if (!fb.IsEmpty)
            {
                fixed (float* pDst = dst)
                {
                    for (int n = 0; n < batch; n++)
                    {
                        for (int oc = 0; oc < outC; oc++)
                        {
                            float bVal = fb[oc];
                            float* pPlane = pDst + (n * outC + oc) * colCols;
                            int p = 0;
                            if (Avx512F.IsSupported && colCols >= 16)
                            {
                                var vb = Vector512.Create(bVal);
                                for (; p <= colCols - 16; p += 16)
                                {
                                    Avx512F.Store(pPlane + p, Avx512F.Add(Avx512F.LoadVector512(pPlane + p), vb));
                                }
                            }
                            if (Avx.IsSupported && colCols - p >= 8)
                            {
                                var vb = Vector256.Create(bVal);
                                for (; p <= colCols - 8; p += 8)
                                {
                                    Avx.Store(pPlane + p, Avx.Add(Avx.LoadVector256(pPlane + p), vb));
                                }
                            }
                            for (; p < colCols; p++) pPlane[p] += bVal;
                        }
                    }
                }
            }

            if (fusedAct != FusedActivationKind.None)
            {
                SimdKernels.ApplyActivationInPlace(dst, fusedAct);
            }
        }
        finally
        {
            if (rentedX is not null) ArrayPool<float>.Shared.Return(rentedX);
            if (rentedW is not null) ArrayPool<float>.Shared.Return(rentedW);
            if (rentedB is not null) ArrayPool<float>.Shared.Return(rentedB);
            if (rentedCol is not null) ArrayPool<float>.Shared.Return(rentedCol);
        }
    }

    public static RuntimeTensor ConvTranspose(RuntimeTensor x, RuntimeTensor w, RuntimeTensor? bias, GlacierNode node)
    {
        long[] outShape = InferConvTransposeOutShape(x.Shape, w.Shape, node);
        var outT = new RuntimeTensor(GlacierDataType.Float32, outShape);
        ConvTransposeInto(x, w, bias, node, outT, 1);
        return outT;
    }

    internal static long[] InferConvTransposeOutShape(long[] xShape, long[] wShape, GlacierNode node)
    {
        int batch = (int)xShape[0], inH = (int)xShape[2], inW = (int)xShape[3];
        int groups = (int)node.GetInt("group", 1);
        int outC = (int)wShape[1] * groups;
        int kH = (int)wShape[2], kW = (int)wShape[3];
        long[] strides = node.GetInts("strides", s_ones2);
        long[] dilations = node.GetInts("dilations", s_ones2);
        long[] pads = node.GetInts("pads", s_zeros4);
        long[] outPad = node.GetInts("output_padding", s_zeros2);
        int sH = (int)strides[0], sW = (int)strides[1];
        int dH = (int)dilations[0], dW = (int)dilations[1];
        int padT = (int)pads[0], padL = (int)pads[1], padB = (int)pads[2], padR = (int)pads[3];
        int opH = (int)outPad[0], opW = (int)outPad[1];
        int outH = sH * (inH - 1) + opH + ((kH - 1) * dH + 1) - padT - padB;
        int outW = sW * (inW - 1) + opW + ((kW - 1) * dW + 1) - padL - padR;
        return [batch, outC, outH, outW];
    }

    internal static void ConvTransposeInto(
        RuntimeTensor x,
        RuntimeTensor w,
        RuntimeTensor? bias,
        GlacierNode node,
        RuntimeTensor outT,
        int maxThreads = 1)
    {
        int batch = (int)x.Shape[0];
        int inC = (int)x.Shape[1];
        int inH = (int)x.Shape[2];
        int inW = (int)x.Shape[3];

        int wOutCPerGroup = (int)w.Shape[1];
        int kH = (int)w.Shape[2];
        int kW = (int)w.Shape[3];
        int groups = (int)node.GetInt("group", 1);
        int outC = wOutCPerGroup * groups;

        long[] strides = node.GetInts("strides", s_ones2);
        long[] dilations = node.GetInts("dilations", s_ones2);
        long[] pads = node.GetInts("pads", s_zeros4);
        long[] outPad = node.GetInts("output_padding", s_zeros2);

        int sH = (int)strides[0], sW = (int)strides[1];
        int dH = (int)dilations[0], dW = (int)dilations[1];
        int padT = (int)pads[0], padL = (int)pads[1], padB = (int)pads[2], padR = (int)pads[3];
        int opH = (int)outPad[0], opW = (int)outPad[1];

        int outH = sH * (inH - 1) + opH + ((kH - 1) * dH + 1) - padT - padB;
        int outW = sW * (inW - 1) + opW + ((kW - 1) * dW + 1) - padL - padR;

        float[]? rentedX = null, rentedW = null, rentedB = null;
        int inCPerGroup = inC / groups;
        int colRows = wOutCPerGroup * kH * kW;
        int colCols = inH * inW;
        float[] colBuffer = ArrayPool<float>.Shared.Rent(colRows * colCols);

        try
        {
            ReadOnlySpan<float> fx = GetFloatSpan(x, ref rentedX);
            ReadOnlySpan<float> fw = GetFloatSpan(w, ref rentedW);
            ReadOnlySpan<float> fb = bias is not null ? GetFloatSpan(bias, ref rentedB) : ReadOnlySpan<float>.Empty;
            Span<float> dst = outT.FloatSpan;
            dst.Clear();

            // GEMM: W_g^T [colRows, inCPerGroup] * X_g [inCPerGroup, inH*inW] -> colBuffer [colRows, inH*inW]
            for (int n = 0; n < batch; n++)
            {
                for (int g = 0; g < groups; g++)
                {
                    int wOff = g * inCPerGroup * colRows;
                    int xOff = (n * inC + g * inCPerGroup) * colCols;
                    SimdKernels.Gemm(
                        fw.Slice(wOff, inCPerGroup * colRows), inCPerGroup, colRows, true,
                        fx.Slice(xOff, inCPerGroup * colCols), inCPerGroup, colCols, false,
                        colBuffer.AsSpan(0, colRows * colCols), 1f, 0f, maxThreads);

                    // col2im scatter-add into outT
                    int outCBase = g * wOutCPerGroup;
                    int colRow = 0;
                    for (int oc = 0; oc < wOutCPerGroup; oc++)
                    {
                        int outPlaneOff = (n * outC + outCBase + oc) * outH * outW;
                        for (int kh = 0; kh < kH; kh++)
                        {
                            for (int kw = 0; kw < kW; kw++)
                            {
                                int rowOff = colRow * colCols;
                                for (int ih = 0; ih < inH; ih++)
                                {
                                    int oh = ih * sH - padT + kh * dH;
                                    if ((uint)oh >= (uint)outH) continue;
                                    int dstRowOff = outPlaneOff + oh * outW;
                                    int colRowOff = rowOff + ih * inW;
                                    for (int iw = 0; iw < inW; iw++)
                                    {
                                        int ow = iw * sW - padL + kw * dW;
                                        if ((uint)ow < (uint)outW)
                                        {
                                            dst[dstRowOff + ow] += colBuffer[colRowOff + iw];
                                        }
                                    }
                                }
                                colRow++;
                            }
                        }
                    }
                }
            }

            if (!fb.IsEmpty)
            {
                int spatial = outH * outW;
                for (int n = 0; n < batch; n++)
                {
                    for (int oc = 0; oc < outC; oc++)
                    {
                        float bVal = fb[oc];
                        int off = (n * outC + oc) * spatial;
                        for (int p = 0; p < spatial; p++) dst[off + p] += bVal;
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(colBuffer);
            if (rentedX is not null) ArrayPool<float>.Shared.Return(rentedX);
            if (rentedW is not null) ArrayPool<float>.Shared.Return(rentedW);
            if (rentedB is not null) ArrayPool<float>.Shared.Return(rentedB);
        }
    }

    internal static void AddBiasBroadcastInPlace(Span<float> dst, RuntimeTensor bias, long[] dstShape)
    {
        float[]? rented = null;
        try
        {
            ReadOnlySpan<float> fb = GetFloatSpan(bias, ref rented);
            if (fb.Length == 1)
            {
                float v = fb[0];
                for (int i = 0; i < dst.Length; i++) dst[i] += v;
                return;
            }
            if (dstShape.Length >= 1 && fb.Length == dstShape[^1])
            {
                int cols = (int)dstShape[^1];
                int rows = dst.Length / cols;
                for (int r = 0; r < rows; r++)
                {
                    SimdKernels.Add(dst.Slice(r * cols, cols), fb, dst.Slice(r * cols, cols));
                }
                return;
            }
            if (fb.Length == dst.Length)
            {
                SimdKernels.Add(dst, fb, dst);
            }
        }
        finally
        {
            if (rented is not null) ArrayPool<float>.Shared.Return(rented);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static ReadOnlySpan<float> GetFloatSpan(RuntimeTensor t, ref float[]? rented)
    {
        if (t.DataType == GlacierDataType.Float32)
        {
            return t.FloatSpan;
        }
        int n = checked((int)t.ElementCount);
        rented = ArrayPool<float>.Shared.Rent(n);
        t.CopyFloatsTo(rented.AsSpan(0, n));
        return rented.AsSpan(0, n);
    }
}
