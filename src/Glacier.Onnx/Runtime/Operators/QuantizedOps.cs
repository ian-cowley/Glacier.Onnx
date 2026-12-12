using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime.Operators;

public static class QuantizedOps
{
    public static RuntimeTensor Execute(GlacierNode node, IReadOnlyList<RuntimeTensor?> inputs)
    {
        switch (node.OpType)
        {
            case GlacierOpType.QuantizeLinear:
            {
                var x = inputs[0]!;
                float[] scales = inputs.Count > 1 && inputs[1] is not null ? inputs[1]!.AsFloats() : [node.GetFloat("scale", 1f)];
                long[] zps = inputs.Count > 2 && inputs[2] is not null ? inputs[2]!.AsInt64s() : [node.GetInt("zero_point", 0)];
                int axis = (int)node.GetInt("axis", scales.Length > 1 ? 1 : -1);
                var outType = ParseOutDType(node, inputs.Count > 2 ? inputs[2]?.DataType : null);
                return QuantizedKernels.QuantizeLinear(x, scales, zps, axis, outType);
            }
            case GlacierOpType.DequantizeLinear:
            {
                var x = inputs[0]!;
                float[] scales = inputs.Count > 1 && inputs[1] is not null ? inputs[1]!.AsFloats()
                    : (x.QuantScales.Length > 0 ? x.QuantScales : [node.GetFloat("scale", 1f)]);
                long[] zps = inputs.Count > 2 && inputs[2] is not null ? inputs[2]!.AsInt64s()
                    : (x.QuantZeroPoints.Length > 0 ? x.QuantZeroPoints : [node.GetInt("zero_point", 0)]);
                int axis = node.Attributes.ContainsKey("axis") ? (int)node.GetInt("axis", 1) : (scales.Length > 1 ? (x.QuantizedAxis >= 0 ? x.QuantizedAxis : 1) : x.QuantizedAxis);
                return QuantizedKernels.DequantizeLinear(x, scales, zps, axis);
            }
            case GlacierOpType.QLinearMatMul:
            {
                // Supports ONNX QLinearMatMul(a, a_scale, a_zp, b, b_scale, b_zp, y_scale, y_zp)
                // AND TFLite style(a, b, [bias]) with quant metadata on tensors/attributes
                if (inputs.Count >= 8 && inputs[1] is { } aScaleT && inputs[2] is { } aZpT &&
                    inputs[4] is { } bScaleT && inputs[5] is { } bZpT &&
                    inputs[6] is { } yScaleT && inputs[7] is { } yZpT)
                {
                    var a = inputs[0]!;
                    var b = inputs[3]!;
                    float aScale = aScaleT.AsFloats()[0];
                    long aZp = aZpT.AsInt64s()[0];
                    float[] bScales = bScaleT.AsFloats();
                    long[] bZps = bZpT.AsInt64s();
                    float yScale = yScaleT.AsFloats()[0];
                    long yZp = yZpT.AsInt64s()[0];
                    var outType = yZpT.DataType is GlacierDataType.Int8 or GlacierDataType.UInt8 ? yZpT.DataType : a.DataType;
                    return QuantizedKernels.QLinearMatMul(a, aScale, aZp, b, bScales, bZps, null, yScale, yZp, outType, node.GetInt("transB", 0) != 0);
                }
                else
                {
                    var a = inputs[0]!;
                    var b = inputs[1]!;
                    var bias = inputs.Count > 2 ? inputs[2] : null;
                    float aScale = GetScale(node, "a_scale", a);
                    long aZp = GetZp(node, "a_zero_point", a);
                    float[] bScales = node.Attributes.ContainsKey("b_scales") ? node.GetFloats("b_scales")
                        : (b.QuantScales.Length > 0 ? b.QuantScales : [node.GetFloat("b_scale", 1f)]);
                    long[] bZps = node.Attributes.ContainsKey("b_zero_points") ? node.GetInts("b_zero_points")
                        : (b.QuantZeroPoints.Length > 0 ? b.QuantZeroPoints : [node.GetInt("b_zero_point", 0)]);
                    float yScale = node.GetFloat("y_scale", 1f);
                    long yZp = node.GetInt("y_zero_point", 0);
                    var outType = ParseOutDType(node, a.DataType);
                    return QuantizedKernels.QLinearMatMul(a, aScale, aZp, b, bScales, bZps, bias, yScale, yZp, outType, node.GetInt("transB", 0) != 0);
                }
            }
            case GlacierOpType.QLinearConv:
            {
                RuntimeTensor x, w;
                RuntimeTensor? bias;
                float xScale, yScale;
                long xZp, yZp;
                float[] wScales;
                long[] wZps;
                GlacierDataType outType;

                if (inputs.Count >= 8 && inputs[1]?.ElementCount == 1 && inputs[3] is not null)
                {
                    // ONNX QLinearConv(x, x_scale, x_zp, w, w_scale, w_zp, y_scale, y_zp, [B])
                    x = inputs[0]!;
                    xScale = inputs[1]!.AsFloats()[0];
                    xZp = inputs[2]!.AsInt64s()[0];
                    w = inputs[3]!;
                    wScales = inputs[4]!.AsFloats();
                    wZps = inputs[5]!.AsInt64s();
                    yScale = inputs[6]!.AsFloats()[0];
                    yZp = inputs[7]!.AsInt64s()[0];
                    bias = inputs.Count > 8 ? inputs[8] : null;
                    outType = inputs[7]!.DataType is GlacierDataType.Int8 or GlacierDataType.UInt8 ? inputs[7]!.DataType : x.DataType;
                }
                else
                {
                    x = inputs[0]!;
                    w = inputs[1]!;
                    bias = inputs.Count > 2 ? inputs[2] : null;
                    xScale = GetScale(node, "a_scale", x);
                    xZp = GetZp(node, "a_zero_point", x);
                    wScales = node.Attributes.ContainsKey("b_scales") ? node.GetFloats("b_scales")
                        : (w.QuantScales.Length > 0 ? w.QuantScales : [node.GetFloat("b_scale", 1f)]);
                    wZps = node.Attributes.ContainsKey("b_zero_points") ? node.GetInts("b_zero_points")
                        : (w.QuantZeroPoints.Length > 0 ? w.QuantZeroPoints : [node.GetInt("b_zero_point", 0)]);
                    yScale = node.GetFloat("y_scale", 1f);
                    yZp = node.GetInt("y_zero_point", 0);
                    outType = ParseOutDType(node, x.DataType);
                }

                int inH = (int)x.Shape[2], inW = (int)x.Shape[3];
                int kH = (int)w.Shape[2], kW = (int)w.Shape[3];
                long[] strides = node.GetInts("strides", [1, 1]);
                long[] dil = node.GetInts("dilations", [1, 1]);
                long[] pads = node.GetInts("pads", [0, 0, 0, 0]);
                string autoPad = node.GetString("auto_pad", "NOTSET");
                int groups = (int)node.GetInt("group", 1);

                int sH = (int)strides[0], sW = (int)strides[1];
                int dH = (int)dil[0], dW = (int)dil[1];
                int padT = (int)pads[0], padL = (int)pads[1], padB = (int)pads[2], padR = (int)pads[3];
                if (autoPad is "SAME_UPPER" or "SAME_LOWER")
                {
                    int effKH = dH * (kH - 1) + 1;
                    int effKW = dW * (kW - 1) + 1;
                    int outHTmp = (inH + sH - 1) / sH;
                    int outWTmp = (inW + sW - 1) / sW;
                    int totalH = Math.Max(0, (outHTmp - 1) * sH + effKH - inH);
                    int totalW = Math.Max(0, (outWTmp - 1) * sW + effKW - inW);
                    padT = autoPad == "SAME_UPPER" ? totalH / 2 : totalH - totalH / 2;
                    padB = totalH - padT;
                    padL = autoPad == "SAME_UPPER" ? totalW / 2 : totalW - totalW / 2;
                    padR = totalW - padL;
                }

                return QuantizedKernels.QLinearConv2D(
                    x, xScale, xZp, w, wScales, wZps, bias, yScale, yZp, outType,
                    sH, sW, padT, padL, padB, padR, dH, dW, groups);
            }
            case GlacierOpType.QLinearAdd:
            {
                if (inputs.Count >= 8 && inputs[1]?.ElementCount == 1)
                {
                    var yZpT = inputs[7]!;
                    var outType = yZpT.DataType is GlacierDataType.Int8 or GlacierDataType.UInt8 ? yZpT.DataType : inputs[0]!.DataType;
                    return QuantizedKernels.QLinearAdd(
                        inputs[0]!, inputs[1]!.AsFloats()[0], inputs[2]!.AsInt64s()[0],
                        inputs[3]!, inputs[4]!.AsFloats()[0], inputs[5]!.AsInt64s()[0],
                        inputs[6]!.AsFloats()[0], yZpT.AsInt64s()[0],
                        outType);
                }
                var a = inputs[0]!;
                var b = inputs[1]!;
                return QuantizedKernels.QLinearAdd(
                    a, GetScale(node, "a_scale", a), GetZp(node, "a_zero_point", a),
                    b, GetScale(node, "b_scale", b), GetZp(node, "b_zero_point", b),
                    node.GetFloat("y_scale", 1f), node.GetInt("y_zero_point", 0),
                    ParseOutDType(node, a.DataType));
            }
            case GlacierOpType.QRelu:
            case GlacierOpType.QRelu6:
            case GlacierOpType.QLeakyRelu:
            case GlacierOpType.QSigmoid:
            case GlacierOpType.QTanh:
            {
                var x = inputs[0]!;
                float inS = GetScale(node, "scale", x);
                long inZp = GetZp(node, "zero_point", x);
                float outS = node.Attributes.ContainsKey("y_scale") ? node.GetFloat("y_scale", inS) : inS;
                long outZp = node.Attributes.ContainsKey("y_zero_point") ? node.GetInt("y_zero_point", inZp) : inZp;
                float alpha = node.GetFloat("alpha", 0.2f);
                var outType = ParseOutDType(node, x.DataType);
                Func<float, float> fn = node.OpType switch
                {
                    GlacierOpType.QRelu => static v => v > 0f ? v : 0f,
                    GlacierOpType.QRelu6 => static v => Math.Clamp(v, 0f, 6f),
                    GlacierOpType.QLeakyRelu => v => v >= 0f ? v : v * alpha,
                    GlacierOpType.QSigmoid => static v => 1f / (1f + MathF.Exp(-v)),
                    GlacierOpType.QTanh => MathF.Tanh,
                    _ => static v => v
                };
                return QuantizedKernels.QUnaryActivation(x, inS, inZp, outS, outZp, outType, fn);
            }
            case GlacierOpType.QSoftmax:
            {
                var x = inputs[0]!;
                float inS = GetScale(node, "scale", x);
                long inZp = GetZp(node, "zero_point", x);
                float outS = node.Attributes.ContainsKey("y_scale") ? node.GetFloat("y_scale", 1f / 256f) : 1f / 256f;
                long outZp = node.Attributes.ContainsKey("y_zero_point") ? node.GetInt("y_zero_point", x.DataType == GlacierDataType.Int8 ? -128 : 0) : 0;
                return QuantizedKernels.QSoftmax(x, inS, inZp, outS, outZp, ParseOutDType(node, x.DataType), (int)node.GetInt("axis", -1));
            }
            case GlacierOpType.QMaxPool:
            case GlacierOpType.QAveragePool:
            {
                var x = inputs[0]!;
                float inS = GetScale(node, "scale", x);
                long inZp = GetZp(node, "zero_point", x);
                var deq = QuantizedKernels.DequantizeLinear(x, [inS], [inZp], -1);
                var pooled = PoolingAndNormOps.Pool2D(deq, node, node.OpType == GlacierOpType.QMaxPool);
                float outS = node.Attributes.ContainsKey("y_scale") ? node.GetFloat("y_scale", inS) : inS;
                long outZp = node.Attributes.ContainsKey("y_zero_point") ? node.GetInt("y_zero_point", inZp) : inZp;
                return QuantizedKernels.QuantizeLinear(pooled, [outS], [outZp], -1, ParseOutDType(node, x.DataType));
            }
            case GlacierOpType.QLinearGlobalAveragePool:
            {
                var x = inputs[0]!;
                float xScale = inputs.Count > 1 && inputs[1] is not null ? inputs[1]!.AsFloats()[0] : GetScale(node, "scale", x);
                long xZp = inputs.Count > 2 && inputs[2] is not null ? inputs[2]!.AsInt64s()[0] : GetZp(node, "zero_point", x);
                float yScale = inputs.Count > 3 && inputs[3] is not null ? inputs[3]!.AsFloats()[0] : node.GetFloat("y_scale", xScale);
                long yZp = inputs.Count > 4 && inputs[4] is not null ? inputs[4]!.AsInt64s()[0] : node.GetInt("y_zero_point", xZp);
                var outType = inputs.Count > 4 && inputs[4] is { DataType: GlacierDataType.Int8 or GlacierDataType.UInt8 } yz
                    ? yz.DataType
                    : ParseOutDType(node, x.DataType);
                bool channelsLast = node.GetInt("channels_last", 0) != 0;
                return QuantizedKernels.QLinearGlobalAveragePool(x, xScale, xZp, yScale, yZp, outType, channelsLast);
            }
            default:
                throw new NotSupportedException($"Unsupported quantized op: {node.OpType}");
        }
    }

    private static float GetScale(GlacierNode node, string attrKey, RuntimeTensor t)
        => node.Attributes.ContainsKey(attrKey) ? node.GetFloat(attrKey, 1f) : (t.QuantScales.Length > 0 ? t.QuantScales[0] : 1f);

    private static long GetZp(GlacierNode node, string attrKey, RuntimeTensor t)
        => node.Attributes.ContainsKey(attrKey) ? node.GetInt(attrKey, 0) : (t.QuantZeroPoints.Length > 0 ? t.QuantZeroPoints[0] : 0);

    private static GlacierDataType ParseOutDType(GlacierNode node, GlacierDataType? fallback)
    {
        if (node.Attributes.TryGetValue("out_dtype", out var attr) && Enum.TryParse<GlacierDataType>(attr.StringValue, true, out var parsed))
        {
            return parsed;
        }
        return fallback is GlacierDataType.Int8 or GlacierDataType.UInt8 ? fallback.Value : GlacierDataType.Int8;
    }
}
