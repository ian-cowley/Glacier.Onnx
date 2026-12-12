using System.Runtime.CompilerServices;
using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime;

/// <summary>
/// Per-tensor and per-channel INT8/UINT8 affine quantized kernels:
/// QuantizeLinear, DequantizeLinear, QLinearMatMul, QLinearConv, QLinearAdd, and quantized activations.
/// </summary>
public static class QuantizedKernels
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static byte QuantizeByte(float value, float scale, long zeroPoint, GlacierDataType targetType)
    {
        int q = (int)MathF.Round(value / scale, MidpointRounding.ToEven) + (int)zeroPoint;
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
            long zp = zeroPoints.Length > 0 ? zeroPoints[0] : 0;
            for (int i = 0; i < src.Length; i++)
            {
                output.ByteData[i] = QuantizeByte(src[i], s, zp, outType);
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
                    output.ByteData[idx] = QuantizeByte(src[idx], s, zp, outType);
                }
            }
        }
        return output;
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
                for (int i = 0; i < len; i++)
                {
                    int q = ReadQuantValue(input.ByteData[i], input.DataType);
                    output.FloatData[i] = (q - zp) * s;
                }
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

        long[] outShape = a.Shape.Length >= 2
            ? [.. a.Shape[..^1], n]
            : [n];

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

                float realVal;
                if (biasInt32 is not null && j < biasInt32.Length)
                {
                    acc += biasInt32[j];
                    realVal = acc * (aScale * bScale);
                }
                else
                {
                    realVal = acc * (aScale * bScale);
                    if (biasFloat is not null && j < biasFloat.Length)
                    {
                        realVal += biasFloat[j];
                    }
                }

                output.ByteData[i * n + j] = QuantizeByte(realVal, yScale, yZp, outType);
            }
        }
        return output;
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

                        float realVal;
                        if (biasInt32 is not null && oc < biasInt32.Length)
                        {
                            acc += biasInt32[oc];
                            realVal = acc * (xScale * wScale);
                        }
                        else
                        {
                            realVal = acc * (xScale * wScale);
                            if (biasFloat is not null && oc < biasFloat.Length)
                            {
                                realVal += biasFloat[oc];
                            }
                        }

                        int outIdx = ((n * outC + oc) * outH + oh) * outW + ow;
                        output.ByteData[outIdx] = QuantizeByte(realVal, yScale, yZp, outType);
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
        int len = (int)a.ElementCount;
        var output = new RuntimeTensor(outType, a.Shape)
        {
            QuantScales = [yScale],
            QuantZeroPoints = [yZp]
        };
        int bLen = (int)b.ElementCount;
        for (int i = 0; i < len; i++)
        {
            float fa = (ReadQuantValue(a.ByteData[i], a.DataType) - aZp) * aScale;
            float fb = (ReadQuantValue(b.ByteData[i % bLen], b.DataType) - bZp) * bScale;
            output.ByteData[i] = QuantizeByte(fa + fb, yScale, yZp, outType);
        }
        return output;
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
