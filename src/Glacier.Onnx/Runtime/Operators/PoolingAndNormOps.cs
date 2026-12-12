using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime.Operators;

public static class PoolingAndNormOps
{
    public static RuntimeTensor Pool2D(RuntimeTensor x, GlacierNode node, bool isMax)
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
            var qOut = new RuntimeTensor(x.DataType, [batch, channels, outH, outW])
            {
                QuantScales = [.. x.QuantScales],
                QuantZeroPoints = [.. x.QuantZeroPoints],
                QuantizedAxis = x.QuantizedAxis
            };
            bool isSigned = x.DataType == GlacierDataType.Int8;
            byte[] bx = x.ByteData;
            byte[] bdst = qOut.ByteData;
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
            return qOut;
        }

        var outT = new RuntimeTensor(GlacierDataType.Float32, [batch, channels, outH, outW]);
        float[] fx = x.AsFloats();
        float[] dst = outT.FloatData;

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
        return outT;
    }

    public static RuntimeTensor GlobalPool(RuntimeTensor x, bool isMax)
    {
        int batch = (int)x.Shape[0];
        int channels = (int)x.Shape[1];
        long spatial = 1;
        for (int d = 2; d < x.Shape.Length; d++) spatial *= x.Shape[d];

        long[] outShape = new long[x.Shape.Length];
        outShape[0] = batch;
        outShape[1] = channels;
        for (int d = 2; d < outShape.Length; d++) outShape[d] = 1;

        var outT = new RuntimeTensor(GlacierDataType.Float32, outShape);
        float[] fx = x.AsFloats();
        int sp = (int)spatial;

        for (int n = 0; n < batch; n++)
        {
            for (int c = 0; c < channels; c++)
            {
                ReadOnlySpan<float> slice = fx.AsSpan((n * channels + c) * sp, sp);
                if (isMax)
                {
                    float best = float.NegativeInfinity;
                    for (int i = 0; i < sp; i++)
                    {
                        if (slice[i] > best) best = slice[i];
                    }
                    outT.FloatData[n * channels + c] = best;
                }
                else
                {
                    outT.FloatData[n * channels + c] = SimdKernels.Sum(slice) / sp;
                }
            }
        }
        return outT;
    }

    public static RuntimeTensor BatchNormalization(
        RuntimeTensor x,
        RuntimeTensor scale,
        RuntimeTensor bias,
        RuntimeTensor mean,
        RuntimeTensor var,
        float epsilon)
    {
        float[] fx = x.AsFloats();
        float[] fScale = scale.AsFloats();
        float[] fBias = bias.AsFloats();
        float[] fMean = mean.AsFloats();
        float[] fVar = var.AsFloats();

        var outT = new RuntimeTensor(GlacierDataType.Float32, x.Shape);
        float[] dst = outT.FloatData;

        int channels = x.Shape.Length >= 2 ? (int)x.Shape[1] : (int)x.Shape[0];
        long batch = x.Shape.Length >= 2 ? x.Shape[0] : 1;
        long spatial = 1;
        for (int d = 2; d < x.Shape.Length; d++) spatial *= x.Shape[d];

        float[] invStd = new float[channels];
        for (int c = 0; c < channels; c++)
        {
            invStd[c] = fScale[c] / MathF.Sqrt(fVar[c] + epsilon);
        }

        int sp = (int)spatial;
        for (long n = 0; n < batch; n++)
        {
            for (int c = 0; c < channels; c++)
            {
                float m = fMean[c];
                float a = invStd[c];
                float b = fBias[c];
                int off = (int)((n * channels + c) * sp);
                for (int p = 0; p < sp; p++)
                {
                    dst[off + p] = (fx[off + p] - m) * a + b;
                }
            }
        }
        return outT;
    }

    public static RuntimeTensor LayerNormalization(
        RuntimeTensor x,
        RuntimeTensor scale,
        RuntimeTensor? bias,
        int axis,
        float epsilon)
    {
        float[] fx = x.AsFloats();
        float[] fScale = scale.AsFloats();
        float[]? fBias = bias?.AsFloats();

        var outT = new RuntimeTensor(GlacierDataType.Float32, x.Shape);
        float[] dst = outT.FloatData;

        int normAxis = axis < 0 ? axis + x.Shape.Length : axis;
        long outer = 1;
        for (int d = 0; d < normAxis; d++) outer *= x.Shape[d];
        long normSize = 1;
        for (int d = normAxis; d < x.Shape.Length; d++) normSize *= x.Shape[d];

        int nSize = (int)normSize;
        for (long o = 0; o < outer; o++)
        {
            int off = (int)(o * nSize);
            ReadOnlySpan<float> slice = fx.AsSpan(off, nSize);
            float mean = SimdKernels.Sum(slice) / nSize;

            float varSum = 0f;
            for (int i = 0; i < nSize; i++)
            {
                float diff = slice[i] - mean;
                varSum += diff * diff;
            }
            float invStd = 1f / MathF.Sqrt(varSum / nSize + epsilon);

            for (int i = 0; i < nSize; i++)
            {
                float norm = (slice[i] - mean) * invStd;
                float val = norm * fScale[i % fScale.Length];
                if (fBias is not null) val += fBias[i % fBias.Length];
                dst[off + i] = val;
            }
        }
        return outT;
    }
}
