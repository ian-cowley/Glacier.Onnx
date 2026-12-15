using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime.Operators;

public static class QuantizedOps
{
    public static RuntimeTensor Execute(GlacierNode node, IReadOnlyList<RuntimeTensor?> inputs)
    {
        return ExecuteCore(node, inputs, null, null, null);
    }

    internal static RuntimeTensor ExecuteInto(
        GlacierNode node,
        IReadOnlyList<RuntimeTensor?> inputs,
        ExecutionWorkspace workspace,
        int outSlot,
        PreparedQuantizedWeight? preparedWeight = null)
    {
        return ExecuteCore(node, inputs, workspace, outSlot, preparedWeight);
    }

    private static RuntimeTensor ExecuteCore(
        GlacierNode node,
        IReadOnlyList<RuntimeTensor?> inputs,
        ExecutionWorkspace? workspace,
        int? outSlot,
        PreparedQuantizedWeight? preparedWeight)
    {
        switch (node.OpType)
        {
            case GlacierOpType.QuantizeLinear:
            {
                var x = inputs[0]!;
                var sT = inputs.Count > 1 ? inputs[1] : null;
                var zT = inputs.Count > 2 ? inputs[2] : null;
                int blockSize = (int)node.GetInt("block_size", 0);
                var outType = ParseOutDType(node, zT?.DataType);
                int axis = (int)node.GetInt("axis", (sT?.ElementCount ?? 1) > 1 ? 1 : -1);
                if (blockSize > 0 || outType is GlacierDataType.Int4 or GlacierDataType.UInt4 ||
                    x.DataType is GlacierDataType.Float16 or GlacierDataType.BFloat16)
                {
                    var sFallback = sT ?? new RuntimeTensor(GlacierDataType.Float32, [1]) { FloatData = [node.GetFloat("scale", 1f)] };
                    if (workspace is not null && outSlot is int slot)
                    {
                        var dst = workspace.RentOutputTensor(slot, outType, x.Shape);
                        BlockQuantizedOps.QuantizeLinearBlockwiseInto(x, sFallback, zT, dst, axis < 0 ? 0 : axis, blockSize > 0 ? blockSize : 32);
                        return dst;
                    }
                    return BlockQuantizedOps.QuantizeLinearBlockwise(x, sFallback, zT, outType, axis < 0 ? 0 : axis, blockSize > 0 ? blockSize : 32);
                }
                float[] scales = sT is not null ? sT.AsFloats() : [node.GetFloat("scale", 1f)];
                long[] zps = zT is not null ? zT.AsInt64s() : [node.GetInt("zero_point", 0)];
                return QuantizedKernels.QuantizeLinear(x, scales, zps, axis, outType);
            }
            case GlacierOpType.DequantizeLinear:
            {
                var x = inputs[0]!;
                var sT = inputs.Count > 1 ? inputs[1] : null;
                var zT = inputs.Count > 2 ? inputs[2] : null;
                int blockSize = (int)node.GetInt("block_size", 0);
                int axis = node.Attributes.ContainsKey("axis")
                    ? (int)node.GetInt("axis", 1)
                    : ((sT?.ElementCount ?? x.QuantScales.Length) > 1 ? (x.QuantizedAxis >= 0 ? x.QuantizedAxis : 1) : x.QuantizedAxis);
                if (blockSize > 0 || x.DataType is GlacierDataType.Int4 or GlacierDataType.UInt4 ||
                    sT?.DataType is GlacierDataType.Float16 or GlacierDataType.BFloat16)
                {
                    var sFallback = sT ?? new RuntimeTensor(GlacierDataType.Float32, [Math.Max(1, x.QuantScales.Length)]) { FloatData = x.QuantScales.Length > 0 ? x.QuantScales : [node.GetFloat("scale", 1f)] };
                    var outDt = sT?.DataType is GlacierDataType.Float16 or GlacierDataType.BFloat16 ? sT.DataType : GlacierDataType.Float32;
                    if (workspace is not null && outSlot is int slot)
                    {
                        var dst = workspace.RentOutputTensor(slot, outDt, x.Shape);
                        BlockQuantizedOps.DequantizeLinearBlockwiseInto(x, sFallback, zT, dst, axis < 0 ? 0 : axis, blockSize > 0 ? blockSize : 32);
                        return dst;
                    }
                    return BlockQuantizedOps.DequantizeLinearBlockwise(x, sFallback, zT, outDt, axis < 0 ? 0 : axis, blockSize > 0 ? blockSize : 32);
                }
                float[] scales = sT is not null ? sT.AsFloats()
                    : (x.QuantScales.Length > 0 ? x.QuantScales : [node.GetFloat("scale", 1f)]);
                long[] zps = zT is not null ? zT.AsInt64s()
                    : (x.QuantZeroPoints.Length > 0 ? x.QuantZeroPoints : [node.GetInt("zero_point", 0)]);
                return QuantizedKernels.DequantizeLinear(x, scales, zps, axis);
            }
            case GlacierOpType.QLinearMatMul:
            {
                RuntimeTensor a, b;
                RuntimeTensor? bias = null;
                float aScale, yScale;
                long aZp, yZp;
                float[] bScales;
                long[] bZps;
                GlacierDataType outType;
                bool transB = node.GetInt("transB", 0) != 0;

                if (inputs.Count >= 8 && inputs[1] is { } aScaleT && inputs[2] is { } aZpT &&
                    inputs[4] is { } bScaleT && inputs[5] is { } bZpT &&
                    inputs[6] is { } yScaleT && inputs[7] is { } yZpT)
                {
                    a = inputs[0]!;
                    b = inputs[3]!;
                    aScale = aScaleT.AsFloats()[0];
                    aZp = aZpT.AsInt64s()[0];
                    bScales = bScaleT.AsFloats();
                    bZps = bZpT.AsInt64s();
                    yScale = yScaleT.AsFloats()[0];
                    yZp = yZpT.AsInt64s()[0];
                    outType = yZpT.DataType is GlacierDataType.Int8 or GlacierDataType.UInt8 ? yZpT.DataType : a.DataType;
                }
                else
                {
                    a = inputs[0]!;
                    b = inputs[1]!;
                    bias = inputs.Count > 2 ? inputs[2] : null;
                    aScale = GetScale(node, "a_scale", a);
                    aZp = GetZp(node, "a_zero_point", a);
                    bScales = node.Attributes.ContainsKey("b_scales") ? node.GetFloats("b_scales")
                        : (b.QuantScales.Length > 0 ? b.QuantScales : [node.GetFloat("b_scale", 1f)]);
                    bZps = node.Attributes.ContainsKey("b_zero_points") ? node.GetInts("b_zero_points")
                        : (b.QuantZeroPoints.Length > 0 ? b.QuantZeroPoints : [node.GetInt("b_zero_point", 0)]);
                    yScale = node.GetFloat("y_scale", 1f);
                    yZp = node.GetInt("y_zero_point", 0);
                    outType = ParseOutDType(node, a.DataType);
                }

                if (workspace is not null && outSlot is int slot)
                {
                    long[] outShape = LinalgAndConvOps.InferMatMulOutShape(a.Shape, transB && b.Shape.Length == 2 ? [b.Shape[1], b.Shape[0]] : b.Shape);
                    var dst = workspace.RentOutputTensor(slot, outType, outShape);
                    QuantizedKernels.QLinearMatMulInto(a, aScale, aZp, b, bScales, bZps, bias, yScale, yZp, outType, transB, dst, preparedWeight);
                    return dst;
                }
                return QuantizedKernels.QLinearMatMul(a, aScale, aZp, b, bScales, bZps, bias, yScale, yZp, outType, transB);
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

                if (workspace is not null && outSlot is int slot)
                {
                    int effKH = dH * (kH - 1) + 1;
                    int effKW = dW * (kW - 1) + 1;
                    int outH = (inH + padT + padB - effKH) / sH + 1;
                    int outW = (inW + padL + padR - effKW) / sW + 1;
                    var dst = workspace.RentOutputTensor(slot, outType, [x.Shape[0], w.Shape[0], outH, outW]);
                    QuantizedKernels.QLinearConv2DInto(
                        x, xScale, xZp, w, wScales, wZps, bias, yScale, yZp, outType,
                        sH, sW, padT, padL, padB, padR, dH, dW, groups, dst);
                    return dst;
                }

                return QuantizedKernels.QLinearConv2D(
                    x, xScale, xZp, w, wScales, wZps, bias, yScale, yZp, outType,
                    sH, sW, padT, padL, padB, padR, dH, dW, groups);
            }
            case GlacierOpType.QLinearAdd:
            {
                RuntimeTensor a, b;
                float aScale, bScale, yScale;
                long aZp, bZp, yZp;
                GlacierDataType outType;
                if (inputs.Count >= 8 && inputs[1]?.ElementCount == 1)
                {
                    a = inputs[0]!; aScale = inputs[1]!.AsFloats()[0]; aZp = inputs[2]!.AsInt64s()[0];
                    b = inputs[3]!; bScale = inputs[4]!.AsFloats()[0]; bZp = inputs[5]!.AsInt64s()[0];
                    yScale = inputs[6]!.AsFloats()[0]; yZp = inputs[7]!.AsInt64s()[0];
                    outType = inputs[7]!.DataType is GlacierDataType.Int8 or GlacierDataType.UInt8 ? inputs[7]!.DataType : a.DataType;
                }
                else
                {
                    a = inputs[0]!; b = inputs[1]!;
                    aScale = GetScale(node, "a_scale", a); aZp = GetZp(node, "a_zero_point", a);
                    bScale = GetScale(node, "b_scale", b); bZp = GetZp(node, "b_zero_point", b);
                    yScale = node.GetFloat("y_scale", 1f); yZp = node.GetInt("y_zero_point", 0);
                    outType = ParseOutDType(node, a.DataType);
                }

                if (workspace is not null && outSlot is int slot)
                {
                    long[] outShape = ElementwiseAndActivationOps.BroadcastShape(a.Shape, b.Shape);
                    var dst = workspace.RentOutputTensor(slot, outType, outShape);
                    QuantizedKernels.QLinearAddInto(a, aScale, aZp, b, bScale, bZp, yScale, yZp, outType, dst);
                    return dst;
                }
                return QuantizedKernels.QLinearAdd(a, aScale, aZp, b, bScale, bZp, yScale, yZp, outType);
            }
            case GlacierOpType.QRelu:
            case GlacierOpType.QRelu6:
            {
                var x = inputs[0]!;
                float inS = GetScale(node, "scale", x);
                long inZp = GetZp(node, "zero_point", x);
                float outS = node.Attributes.ContainsKey("y_scale") ? node.GetFloat("y_scale", inS) : inS;
                long outZp = node.Attributes.ContainsKey("y_zero_point") ? node.GetInt("y_zero_point", inZp) : inZp;
                var outType = ParseOutDType(node, x.DataType);
                float clampMax = node.OpType == GlacierOpType.QRelu6 ? 6f : float.PositiveInfinity;
                if (workspace is not null && outSlot is int slot)
                {
                    var dst = workspace.RentOutputTensor(slot, outType, x.Shape);
                    QuantizedKernels.QReluInto(x, inS, inZp, outS, outZp, outType, clampMax, dst);
                    return dst;
                }
                return QuantizedKernels.QUnaryActivation(
                    x, inS, inZp, outS, outZp, outType,
                    node.OpType == GlacierOpType.QRelu6 ? static v => Math.Clamp(v, 0f, 6f) : static v => v > 0f ? v : 0f);
            }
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
                if (workspace is not null && outSlot is int slot)
                {
                    int n = (int)x.Shape[0];
                    long[] outShape = channelsLast ? [n, 1, 1, (int)x.Shape[3]] : [n, (int)x.Shape[1], 1, 1];
                    var dst = workspace.RentOutputTensor(slot, outType, outShape);
                    QuantizedKernels.QLinearGlobalAveragePoolInto(x, xScale, xZp, yScale, yZp, outType, channelsLast, dst);
                    return dst;
                }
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
        if (node.Attributes.TryGetValue("output_dtype", out var odAttr))
        {
            return (int)odAttr.IntValue switch
            {
                2 => GlacierDataType.UInt8,
                3 => GlacierDataType.Int8,
                21 => GlacierDataType.UInt4,
                22 => GlacierDataType.Int4,
                _ => ParseOutDTypeLegacy(node, fallback)
            };
        }
        return ParseOutDTypeLegacy(node, fallback);
    }

    private static GlacierDataType ParseOutDTypeLegacy(GlacierNode node, GlacierDataType? fallback)
    {
        if (node.Attributes.TryGetValue("out_dtype", out var attr) && Enum.TryParse<GlacierDataType>(attr.StringValue, true, out var parsed))
        {
            return parsed;
        }
        return fallback is GlacierDataType.Int8 or GlacierDataType.UInt8 or GlacierDataType.Int4 or GlacierDataType.UInt4
            ? fallback.Value
            : GlacierDataType.Int8;
    }
}
