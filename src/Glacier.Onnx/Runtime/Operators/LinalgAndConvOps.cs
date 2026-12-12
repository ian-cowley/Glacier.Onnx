using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime.Operators;

public static class LinalgAndConvOps
{
    public static RuntimeTensor MatMul(RuntimeTensor a, RuntimeTensor b)
    {
        float[] fa = a.AsFloats();
        float[] fb = b.AsFloats();

        if (a.Shape.Length == 2 && b.Shape.Length == 2)
        {
            int m = (int)a.Shape[0], k = (int)a.Shape[1], n = (int)b.Shape[1];
            var outT = new RuntimeTensor(GlacierDataType.Float32, [m, n]);
            SimdKernels.Gemm(fa, m, k, false, fb, k, n, false, outT.FloatData);
            return outT;
        }

        // Handle 1D vectors or N-D batched MatMul
        long[] aShape = a.Shape.Length == 1 ? [1, a.Shape[0]] : a.Shape;
        long[] bShape = b.Shape.Length == 1 ? [b.Shape[0], 1] : b.Shape;

        int m2 = (int)aShape[^2], k2 = (int)aShape[^1], n2 = (int)bShape[^1];
        long[] batchA = aShape[..^2];
        long[] batchB = bShape[..^2];
        long[] outBatch = ElementwiseAndActivationOps.BroadcastShape(batchA, batchB);

        long batchCount = 1;
        foreach (long d in outBatch) batchCount *= d;

        long[] outShape;
        if (a.Shape.Length == 1 && b.Shape.Length == 1) outShape = [1];
        else if (a.Shape.Length == 1) outShape = [.. outBatch, n2];
        else if (b.Shape.Length == 1) outShape = [.. outBatch, m2];
        else outShape = [.. outBatch, m2, n2];

        var result = new RuntimeTensor(GlacierDataType.Float32, outShape);
        long aMatSize = m2 * k2;
        long bMatSize = k2 * n2;
        long aTotalMats = Math.Max(1, fa.Length / aMatSize);
        long bTotalMats = Math.Max(1, fb.Length / bMatSize);

        for (long bi = 0; bi < batchCount; bi++)
        {
            long aOff = (bi % aTotalMats) * aMatSize;
            long bOff = (bi % bTotalMats) * bMatSize;
            long cOff = bi * (m2 * n2);
            SimdKernels.Gemm(
                fa.AsSpan((int)aOff, (int)aMatSize), m2, k2, false,
                fb.AsSpan((int)bOff, (int)bMatSize), k2, n2, false,
                result.FloatData.AsSpan((int)cOff, m2 * n2));
        }

        return result;
    }

    public static RuntimeTensor Gemm(RuntimeTensor a, RuntimeTensor b, RuntimeTensor? c, GlacierNode node)
    {
        bool transA = node.GetInt("transA", 0) != 0;
        bool transB = node.GetInt("transB", 0) != 0;
        float alpha = node.Attributes.ContainsKey("alpha") ? node.GetFloat("alpha", 1f) : 1f;
        float beta = node.Attributes.ContainsKey("beta") ? node.GetFloat("beta", 1f) : 1f;

        int aRows = a.Shape.Length >= 2 ? (int)a.Shape[0] : 1;
        int aCols = a.Shape.Length >= 2 ? (int)a.Shape[1] : (int)a.Shape[0];
        int bRows = b.Shape.Length >= 2 ? (int)b.Shape[0] : (int)b.Shape[0];
        int bCols = b.Shape.Length >= 2 ? (int)b.Shape[1] : 1;

        int m = transA ? aCols : aRows;
        int n = transB ? bRows : bCols;

        var outT = new RuntimeTensor(GlacierDataType.Float32, [m, n]);
        float[] dst = outT.FloatData;

        if (c is not null && beta != 0f)
        {
            float[] fc = c.AsFloats();
            if (fc.Length == n)
            {
                for (int i = 0; i < m; i++)
                {
                    fc.CopyTo(dst.AsSpan(i * n, n));
                }
            }
            else if (fc.Length == m * n)
            {
                fc.CopyTo(dst);
            }
            else if (fc.Length == 1)
            {
                Array.Fill(dst, fc[0]);
            }
            else if (fc.Length == m)
            {
                for (int i = 0; i < m; i++)
                {
                    dst.AsSpan(i * n, n).Fill(fc[i]);
                }
            }
        }

        SimdKernels.Gemm(a.AsFloats(), aRows, aCols, transA, b.AsFloats(), bRows, bCols, transB, dst, alpha, c is not null ? beta : 0f);
        return outT;
    }

    public static RuntimeTensor Conv(RuntimeTensor x, RuntimeTensor w, RuntimeTensor? bias, GlacierNode node)
    {
        // Support 1D (N, C, L) by lifting to 2D (N, C, 1, L)
        bool is1D = x.Shape.Length == 3;
        long[] xShape = is1D ? [x.Shape[0], x.Shape[1], 1, x.Shape[2]] : x.Shape;
        long[] wShape = is1D ? [w.Shape[0], w.Shape[1], 1, w.Shape[2]] : w.Shape;

        int batch = (int)xShape[0];
        int inC = (int)xShape[1];
        int inH = (int)xShape[2];
        int inW = (int)xShape[3];

        int outC = (int)wShape[0];
        int wInC = (int)wShape[1];
        int kH = (int)wShape[2];
        int kW = (int)wShape[3];

        int groups = (int)node.GetInt("group", 1);
        long[] strides = node.GetInts("strides", is1D ? [1] : [1, 1]);
        long[] dilations = node.GetInts("dilations", is1D ? [1] : [1, 1]);
        long[] pads = node.GetInts("pads", is1D ? [0, 0] : [0, 0, 0, 0]);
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

        long[] outShape = is1D ? [batch, outC, outW] : [batch, outC, outH, outW];
        var outT = new RuntimeTensor(GlacierDataType.Float32, outShape);

        float[] fx = x.AsFloats();
        float[] fw = w.AsFloats();
        float[]? fb = bias?.AsFloats();

        int outCPerGroup = outC / groups;
        int colRows = wInC * kH * kW;
        int colCols = outH * outW;
        float[] colBuffer = new float[colRows * colCols];

        for (int n = 0; n < batch; n++)
        {
            for (int g = 0; g < groups; g++)
            {
                int inCStart = g * wInC;
                int outCStart = g * outCPerGroup;

                // im2col for group g
                int colRow = 0;
                for (int ic = 0; ic < wInC; ic++)
                {
                    int xOffset = (n * inC + (inCStart + ic)) * inH * inW;
                    for (int kh = 0; kh < kH; kh++)
                    {
                        for (int kw = 0; kw < kW; kw++)
                        {
                            int rowBase = colRow * colCols;
                            for (int oh = 0; oh < outH; oh++)
                            {
                                int ih = oh * sH - padT + kh * dH;
                                for (int ow = 0; ow < outW; ow++)
                                {
                                    int iw = ow * sW - padL + kw * dW;
                                    colBuffer[rowBase + oh * outW + ow] =
                                        ((uint)ih < (uint)inH && (uint)iw < (uint)inW)
                                            ? fx[xOffset + ih * inW + iw]
                                            : 0f;
                                }
                            }
                            colRow++;
                        }
                    }
                }

                int wGroupOff = outCStart * colRows;
                int outGroupOff = (n * outC + outCStart) * colCols;
                SimdKernels.Gemm(
                    fw.AsSpan(wGroupOff, outCPerGroup * colRows), outCPerGroup, colRows, false,
                    colBuffer, colRows, colCols, false,
                    outT.FloatData.AsSpan(outGroupOff, outCPerGroup * colCols));
            }
        }

        if (fb is not null)
        {
            for (int n = 0; n < batch; n++)
            {
                for (int oc = 0; oc < outC; oc++)
                {
                    float bVal = fb[oc];
                    int baseIdx = (n * outC + oc) * colCols;
                    for (int p = 0; p < colCols; p++)
                    {
                        outT.FloatData[baseIdx + p] += bVal;
                    }
                }
            }
        }

        return outT;
    }

    public static RuntimeTensor ConvTranspose(RuntimeTensor x, RuntimeTensor w, RuntimeTensor? bias, GlacierNode node)
    {
        int batch = (int)x.Shape[0];
        int inC = (int)x.Shape[1];
        int inH = (int)x.Shape[2];
        int inW = (int)x.Shape[3];

        // ONNX ConvTranspose weight: [C_in, C_out/group, kH, kW]
        int wOutCPerGroup = (int)w.Shape[1];
        int kH = (int)w.Shape[2];
        int kW = (int)w.Shape[3];
        int groups = (int)node.GetInt("group", 1);
        int outC = wOutCPerGroup * groups;

        long[] strides = node.GetInts("strides", [1, 1]);
        long[] dilations = node.GetInts("dilations", [1, 1]);
        long[] pads = node.GetInts("pads", [0, 0, 0, 0]);
        long[] outPad = node.GetInts("output_padding", [0, 0]);

        int sH = (int)strides[0], sW = (int)strides[1];
        int dH = (int)dilations[0], dW = (int)dilations[1];
        int padT = (int)pads[0], padL = (int)pads[1], padB = (int)pads[2], padR = (int)pads[3];
        int opH = (int)outPad[0], opW = (int)outPad[1];

        int outH = sH * (inH - 1) + opH + ((kH - 1) * dH + 1) - padT - padB;
        int outW = sW * (inW - 1) + opW + ((kW - 1) * dW + 1) - padL - padR;

        var outT = new RuntimeTensor(GlacierDataType.Float32, [batch, outC, outH, outW]);
        float[] fx = x.AsFloats();
        float[] fw = w.AsFloats();
        float[]? fb = bias?.AsFloats();
        float[] dst = outT.FloatData;

        int inCPerGroup = inC / groups;
        for (int n = 0; n < batch; n++)
        {
            for (int g = 0; g < groups; g++)
            {
                for (int ic = 0; ic < inCPerGroup; ic++)
                {
                    int realIc = g * inCPerGroup + ic;
                    for (int ih = 0; ih < inH; ih++)
                    {
                        for (int iw = 0; iw < inW; iw++)
                        {
                            float xv = fx[((n * inC + realIc) * inH + ih) * inW + iw];
                            for (int oc = 0; oc < wOutCPerGroup; oc++)
                            {
                                int realOc = g * wOutCPerGroup + oc;
                                for (int kh = 0; kh < kH; kh++)
                                {
                                    int oh = ih * sH - padT + kh * dH;
                                    if ((uint)oh >= (uint)outH) continue;
                                    for (int kw = 0; kw < kW; kw++)
                                    {
                                        int ow = iw * sW - padL + kw * dW;
                                        if ((uint)ow >= (uint)outW) continue;
                                        float wv = fw[((realIc * wOutCPerGroup + oc) * kH + kh) * kW + kw];
                                        dst[((n * outC + realOc) * outH + oh) * outW + ow] += xv * wv;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (fb is not null)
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

        return outT;
    }
}
