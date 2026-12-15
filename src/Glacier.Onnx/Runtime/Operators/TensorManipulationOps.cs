using Glacier.Onnx.Ir;
using Glacier.Onnx.Onnx;

namespace Glacier.Onnx.Runtime.Operators;

public static class TensorManipulationOps
{
    public static RuntimeTensor Reshape(RuntimeTensor x, long[] targetShape)
    {
        long total = x.ElementCount;
        long[] resolved = new long[targetShape.Length];
        int inferIdx = -1;
        long known = 1;
        for (int i = 0; i < targetShape.Length; i++)
        {
            long d = targetShape[i];
            if (d == 0 && i < x.Shape.Length)
            {
                d = x.Shape[i];
            }
            if (d == -1)
            {
                inferIdx = i;
                resolved[i] = 1;
            }
            else
            {
                resolved[i] = d;
                known *= d;
            }
        }
        if (inferIdx >= 0)
        {
            resolved[inferIdx] = total / known;
        }
        var res = x.Clone();
        res.Shape = resolved;
        return res;
    }

    public static RuntimeTensor Transpose(RuntimeTensor x, long[] perm)
    {
        int rank = x.Shape.Length;
        if (perm.Length == 0)
        {
            perm = Enumerable.Range(0, rank).Reverse().Select(static i => (long)i).ToArray();
        }
        long[] outShape = new long[rank];
        for (int i = 0; i < rank; i++) outShape[i] = x.Shape[perm[i]];

        long[] inStrides = ComputeStrides(x.Shape);
        long[] outStrides = ComputeStrides(outShape);
        long total = x.ElementCount;

        var outT = new RuntimeTensor(x.DataType, outShape)
        {
            QuantScales = [.. x.QuantScales],
            QuantZeroPoints = [.. x.QuantZeroPoints],
            QuantizedAxis = x.QuantizedAxis
        };

        // Fast-path 4D NHWC <-> NCHW transpose for bytes and float32
        if (rank == 4 && perm.Length == 4)
        {
            if (perm[0] == 0 && perm[1] == 3 && perm[2] == 1 && perm[3] == 2)
            {
                // NHWC [N, H, W, C] -> NCHW [N, C, H, W]
                int n = (int)x.Shape[0], h = (int)x.Shape[1], w = (int)x.Shape[2], c = (int)x.Shape[3];
                int hw = h * w;
                if (x.DataType is GlacierDataType.Int8 or GlacierDataType.UInt8 or GlacierDataType.Bool)
                {
                    byte[] src = x.ByteData, dst = outT.ByteData;
                    for (int ni = 0; ni < n; ni++)
                    {
                        int nSrcBase = ni * hw * c;
                        int nDstBase = ni * c * hw;
                        for (int p = 0; p < hw; p++)
                        {
                            int sBase = nSrcBase + p * c;
                            for (int ci = 0; ci < c; ci++)
                                dst[nDstBase + ci * hw + p] = src[sBase + ci];
                        }
                    }
                    return outT;
                }
                if (x.DataType == GlacierDataType.Float32)
                {
                    float[] src = x.FloatData, dst = outT.FloatData;
                    for (int ni = 0; ni < n; ni++)
                    {
                        int nSrcBase = ni * hw * c;
                        int nDstBase = ni * c * hw;
                        for (int p = 0; p < hw; p++)
                        {
                            int sBase = nSrcBase + p * c;
                            for (int ci = 0; ci < c; ci++)
                                dst[nDstBase + ci * hw + p] = src[sBase + ci];
                        }
                    }
                    return outT;
                }
            }
            else if (perm[0] == 0 && perm[1] == 2 && perm[2] == 3 && perm[3] == 1)
            {
                // NCHW [N, C, H, W] -> NHWC [N, H, W, C]
                int n = (int)x.Shape[0], c = (int)x.Shape[1], h = (int)x.Shape[2], w = (int)x.Shape[3];
                int hw = h * w;
                if (x.DataType is GlacierDataType.Int8 or GlacierDataType.UInt8 or GlacierDataType.Bool)
                {
                    byte[] src = x.ByteData, dst = outT.ByteData;
                    for (int ni = 0; ni < n; ni++)
                    {
                        int nSrcBase = ni * c * hw;
                        int nDstBase = ni * hw * c;
                        for (int p = 0; p < hw; p++)
                        {
                            int dBase = nDstBase + p * c;
                            for (int ci = 0; ci < c; ci++)
                                dst[dBase + ci] = src[nSrcBase + ci * hw + p];
                        }
                    }
                    return outT;
                }
                if (x.DataType == GlacierDataType.Float32)
                {
                    float[] src = x.FloatData, dst = outT.FloatData;
                    for (int ni = 0; ni < n; ni++)
                    {
                        int nSrcBase = ni * c * hw;
                        int nDstBase = ni * hw * c;
                        for (int p = 0; p < hw; p++)
                        {
                            int dBase = nDstBase + p * c;
                            for (int ci = 0; ci < c; ci++)
                                dst[dBase + ci] = src[nSrcBase + ci * hw + p];
                        }
                    }
                    return outT;
                }
            }
        }

        for (long flat = 0; flat < total; flat++)
        {
            long rem = flat;
            long srcIdx = 0;
            for (int d = 0; d < rank; d++)
            {
                long coord = rem / outStrides[d];
                rem %= outStrides[d];
                srcIdx += coord * inStrides[perm[d]];
            }
            CopyElement(x, (int)srcIdx, outT, (int)flat);
        }
        return outT;
    }

    public static RuntimeTensor Concat(IReadOnlyList<RuntimeTensor> inputs, int axis)
    {
        var first = inputs[0];
        int rank = first.Shape.Length;
        int normAxis = axis < 0 ? axis + rank : axis;

        long[] outShape = [.. first.Shape];
        long totalAxis = 0;
        foreach (var t in inputs) totalAxis += t.Shape[normAxis];
        outShape[normAxis] = totalAxis;

        var outT = new RuntimeTensor(first.DataType, outShape);
        long outer = 1;
        for (int d = 0; d < normAxis; d++) outer *= outShape[d];
        long inner = 1;
        for (int d = normAxis + 1; d < rank; d++) inner *= outShape[d];

        for (long o = 0; o < outer; o++)
        {
            long axisOffset = 0;
            foreach (var t in inputs)
            {
                long aDim = t.Shape[normAxis];
                long count = aDim * inner;
                long srcBase = o * count;
                long dstBase = (o * totalAxis + axisOffset) * inner;
                CopySlice(t, (int)srcBase, outT, (int)dstBase, (int)count);
                axisOffset += aDim;
            }
        }
        return outT;
    }

    public static List<RuntimeTensor> Split(RuntimeTensor x, int axis, long[]? splitSizes, int numOutputs)
    {
        int rank = x.Shape.Length;
        int normAxis = axis < 0 ? axis + rank : axis;
        long axisDim = x.Shape[normAxis];

        long[] sizes;
        if (splitSizes is { Length: > 0 })
        {
            sizes = splitSizes;
        }
        else
        {
            int parts = Math.Max(1, numOutputs);
            long baseSize = axisDim / parts;
            long rem = axisDim % parts;
            sizes = new long[parts];
            for (int i = 0; i < parts; i++) sizes[i] = baseSize + (i < rem ? 1 : 0);
        }

        long outer = 1;
        for (int d = 0; d < normAxis; d++) outer *= x.Shape[d];
        long inner = 1;
        for (int d = normAxis + 1; d < rank; d++) inner *= x.Shape[d];

        var results = new List<RuntimeTensor>(sizes.Length);
        long axisOffset = 0;
        foreach (long sz in sizes)
        {
            long[] oShape = [.. x.Shape];
            oShape[normAxis] = sz;
            var outT = new RuntimeTensor(x.DataType, oShape);
            long count = sz * inner;
            for (long o = 0; o < outer; o++)
            {
                long srcBase = (o * axisDim + axisOffset) * inner;
                long dstBase = o * count;
                CopySlice(x, (int)srcBase, outT, (int)dstBase, (int)count);
            }
            results.Add(outT);
            axisOffset += sz;
        }
        return results;
    }

    public static RuntimeTensor Gather(RuntimeTensor data, RuntimeTensor indices, int axis)
    {
        int rank = data.Shape.Length;
        int normAxis = axis < 0 ? axis + rank : axis;
        long[] idxVals = indices.AsInt64s();
        long axisDim = data.Shape[normAxis];

        var outShape = new List<long>();
        for (int d = 0; d < normAxis; d++) outShape.Add(data.Shape[d]);
        foreach (long d in indices.Shape) outShape.Add(d);
        for (int d = normAxis + 1; d < rank; d++) outShape.Add(data.Shape[d]);

        var outT = new RuntimeTensor(data.DataType, [.. outShape]);
        long outer = 1;
        for (int d = 0; d < normAxis; d++) outer *= data.Shape[d];
        long inner = 1;
        for (int d = normAxis + 1; d < rank; d++) inner *= data.Shape[d];

        long idxCount = idxVals.Length;
        for (long o = 0; o < outer; o++)
        {
            for (long ii = 0; ii < idxCount; ii++)
            {
                long idx = idxVals[ii];
                if (idx < 0) idx += axisDim;
                long srcBase = (o * axisDim + idx) * inner;
                long dstBase = (o * idxCount + ii) * inner;
                CopySlice(data, (int)srcBase, outT, (int)dstBase, (int)inner);
            }
        }
        return outT;
    }

    public static RuntimeTensor Slice(RuntimeTensor data, long[] starts, long[] ends, long[]? axes, long[]? steps)
    {
        int rank = data.Shape.Length;
        long[] normStarts = new long[rank];
        long[] normEnds = [.. data.Shape];
        long[] normSteps = Enumerable.Repeat(1L, rank).ToArray();

        for (int i = 0; i < starts.Length; i++)
        {
            int ax = axes is not null && i < axes.Length ? (int)axes[i] : i;
            if (ax < 0) ax += rank;
            long dim = data.Shape[ax];
            long step = steps is not null && i < steps.Length ? steps[i] : 1;
            long st = starts[i] < 0 ? starts[i] + dim : starts[i];
            long en = ends[i] < 0 ? ends[i] + dim : ends[i];
            st = step > 0 ? Math.Clamp(st, 0, dim) : Math.Clamp(st, -1, dim - 1);
            en = step > 0 ? Math.Clamp(en, 0, dim) : Math.Clamp(en, -1, dim - 1);
            normStarts[ax] = st;
            normEnds[ax] = en;
            normSteps[ax] = step;
        }

        long[] outShape = new long[rank];
        for (int d = 0; d < rank; d++)
        {
            long step = normSteps[d];
            long len = step > 0
                ? Math.Max(0, (normEnds[d] - normStarts[d] + step - 1) / step)
                : Math.Max(0, (normStarts[d] - normEnds[d] - step - 1) / (-step));
            outShape[d] = len;
        }

        var outT = new RuntimeTensor(data.DataType, outShape);
        long[] inStrides = ComputeStrides(data.Shape);
        long[] outStrides = ComputeStrides(outShape);
        long total = outT.ElementCount;

        for (long flat = 0; flat < total; flat++)
        {
            long rem = flat;
            long srcIdx = 0;
            for (int d = 0; d < rank; d++)
            {
                long coord = rem / outStrides[d];
                rem %= outStrides[d];
                long inCoord = normStarts[d] + coord * normSteps[d];
                srcIdx += inCoord * inStrides[d];
            }
            CopyElement(data, (int)srcIdx, outT, (int)flat);
        }
        return outT;
    }

    public static RuntimeTensor Pad(RuntimeTensor data, long[] pads, float constantValue, string mode)
    {
        int rank = data.Shape.Length;
        long[] outShape = new long[rank];
        for (int d = 0; d < rank; d++)
        {
            outShape[d] = data.Shape[d] + pads[d] + pads[rank + d];
        }

        var outT = new RuntimeTensor(data.DataType, outShape);
        if (data.DataType == GlacierDataType.Float32 && mode == "constant" && constantValue != 0f)
        {
            Array.Fill(outT.FloatData, constantValue);
        }

        long[] inStrides = ComputeStrides(data.Shape);
        long[] outStrides = ComputeStrides(outShape);
        long total = outT.ElementCount;

        for (long flat = 0; flat < total; flat++)
        {
            long rem = flat;
            bool inBounds = true;
            long srcIdx = 0;
            for (int d = 0; d < rank; d++)
            {
                long coord = rem / outStrides[d];
                rem %= outStrides[d];
                long srcCoord = coord - pads[d];
                long dim = data.Shape[d];
                if (srcCoord < 0 || srcCoord >= dim)
                {
                    if (mode == "constant")
                    {
                        inBounds = false;
                        break;
                    }
                    if (mode == "edge")
                    {
                        srcCoord = Math.Clamp(srcCoord, 0, dim - 1);
                    }
                    else // reflect
                    {
                        while (srcCoord < 0 || srcCoord >= dim)
                        {
                            if (srcCoord < 0) srcCoord = -srcCoord;
                            if (srcCoord >= dim) srcCoord = 2 * dim - 2 - srcCoord;
                        }
                    }
                }
                srcIdx += srcCoord * inStrides[d];
            }
            if (inBounds)
            {
                CopyElement(data, (int)srcIdx, outT, (int)flat);
            }
        }
        return outT;
    }

    public static RuntimeTensor Flatten(RuntimeTensor x, int axis)
    {
        int rank = x.Shape.Length;
        int normAxis = axis < 0 ? axis + rank : axis;
        long d0 = 1;
        for (int i = 0; i < normAxis; i++) d0 *= x.Shape[i];
        long d1 = 1;
        for (int i = normAxis; i < rank; i++) d1 *= x.Shape[i];
        var res = x.Clone();
        res.Shape = [d0, d1];
        return res;
    }

    public static RuntimeTensor Squeeze(RuntimeTensor x, long[]? axes)
    {
        var axisSet = new HashSet<int>();
        if (axes is { Length: > 0 })
        {
            foreach (long a in axes) axisSet.Add(a < 0 ? (int)a + x.Shape.Length : (int)a);
        }
        var newShape = new List<long>();
        for (int i = 0; i < x.Shape.Length; i++)
        {
            if (x.Shape[i] == 1 && (axisSet.Count == 0 || axisSet.Contains(i))) continue;
            newShape.Add(x.Shape[i]);
        }
        var res = x.Clone();
        res.Shape = [.. newShape];
        return res;
    }

    public static RuntimeTensor Unsqueeze(RuntimeTensor x, long[] axes)
    {
        int outRank = x.Shape.Length + axes.Length;
        var axisSet = new HashSet<int>();
        foreach (long a in axes) axisSet.Add(a < 0 ? (int)a + outRank : (int)a);

        long[] newShape = new long[outRank];
        int srcIdx = 0;
        for (int i = 0; i < outRank; i++)
        {
            newShape[i] = axisSet.Contains(i) ? 1 : x.Shape[srcIdx++];
        }
        var res = x.Clone();
        res.Shape = newShape;
        return res;
    }

    public static RuntimeTensor Cast(RuntimeTensor x, GlacierDataType targetType)
    {
        var outT = new RuntimeTensor(targetType, x.Shape);
        float[] floats = x.AsFloats();
        switch (targetType)
        {
            case GlacierDataType.Float32:
                floats.CopyTo(outT.FloatData.AsSpan());
                break;
            case GlacierDataType.Float16:
                for (int i = 0; i < floats.Length; i++) outT.HalfData[i] = (Half)floats[i];
                break;
            case GlacierDataType.BFloat16:
                for (int i = 0; i < floats.Length; i++) outT.UShortData[i] = TransformerOps.FloatToBFloat16Bits(floats[i]);
                break;
            case GlacierDataType.Float64:
                for (int i = 0; i < floats.Length; i++) outT.DoubleData[i] = floats[i];
                break;
            case GlacierDataType.Int32:
                for (int i = 0; i < floats.Length; i++) outT.Int32Data[i] = (int)floats[i];
                break;
            case GlacierDataType.Int64:
                for (int i = 0; i < floats.Length; i++) outT.Int64Data[i] = (long)floats[i];
                break;
            case GlacierDataType.Int8:
                for (int i = 0; i < floats.Length; i++) outT.ByteData[i] = unchecked((byte)(sbyte)Math.Clamp(floats[i], -128, 127));
                break;
            case GlacierDataType.UInt8:
                for (int i = 0; i < floats.Length; i++) outT.ByteData[i] = (byte)Math.Clamp(floats[i], 0, 255);
                break;
            case GlacierDataType.Bool:
                for (int i = 0; i < floats.Length; i++) outT.ByteData[i] = floats[i] != 0f ? (byte)1 : (byte)0;
                break;
        }
        return outT;
    }

    public static RuntimeTensor Reduce(RuntimeTensor x, long[]? axes, bool keepDims, GlacierOpType op)
    {
        int rank = x.Shape.Length;
        var axisSet = new HashSet<int>();
        if (axes is { Length: > 0 })
        {
            foreach (long a in axes) axisSet.Add(a < 0 ? (int)a + rank : (int)a);
        }
        else
        {
            for (int i = 0; i < rank; i++) axisSet.Add(i);
        }

        var outShapeList = new List<long>();
        long[] iterOutShape = new long[rank];
        long reduceCount = 1;
        for (int d = 0; d < rank; d++)
        {
            if (axisSet.Contains(d))
            {
                iterOutShape[d] = 1;
                reduceCount *= x.Shape[d];
                if (keepDims) outShapeList.Add(1);
            }
            else
            {
                iterOutShape[d] = x.Shape[d];
                outShapeList.Add(x.Shape[d]);
            }
        }

        var outT = new RuntimeTensor(GlacierDataType.Float32, [.. outShapeList]);
        if (op == GlacierOpType.ReduceMax)
        {
            Array.Fill(outT.FloatData, float.NegativeInfinity);
        }

        float[] fx = x.AsFloats();
        long[] inStrides = ComputeStrides(x.Shape);
        long[] outStrides = ComputeStrides(iterOutShape);
        long total = x.ElementCount;

        for (long flat = 0; flat < total; flat++)
        {
            long rem = flat;
            long outFlat = 0;
            for (int d = 0; d < rank; d++)
            {
                long coord = rem / inStrides[d];
                rem %= inStrides[d];
                if (!axisSet.Contains(d)) outFlat += coord * outStrides[d];
            }
            float v = fx[flat];
            if (op == GlacierOpType.ReduceMax)
            {
                if (v > outT.FloatData[outFlat]) outT.FloatData[outFlat] = v;
            }
            else
            {
                outT.FloatData[outFlat] += v;
            }
        }

        if (op == GlacierOpType.ReduceMean && reduceCount > 0)
        {
            float inv = 1f / reduceCount;
            for (int i = 0; i < outT.FloatData.Length; i++) outT.FloatData[i] *= inv;
        }
        return outT;
    }

    public static RuntimeTensor ArgMax(RuntimeTensor x, int axis, bool keepDims)
    {
        int rank = x.Shape.Length;
        int normAxis = axis < 0 ? axis + rank : axis;
        var outShape = new List<long>();
        for (int d = 0; d < rank; d++)
        {
            if (d == normAxis) { if (keepDims) outShape.Add(1); }
            else outShape.Add(x.Shape[d]);
        }
        var outT = new RuntimeTensor(GlacierDataType.Int64, [.. outShape]);
        float[] fx = x.AsFloats();

        long outer = 1;
        for (int d = 0; d < normAxis; d++) outer *= x.Shape[d];
        long axisDim = x.Shape[normAxis];
        long inner = 1;
        for (int d = normAxis + 1; d < rank; d++) inner *= x.Shape[d];

        for (long o = 0; o < outer; o++)
        {
            for (long i = 0; i < inner; i++)
            {
                long bestIdx = 0;
                float bestVal = float.NegativeInfinity;
                for (long a = 0; a < axisDim; a++)
                {
                    float v = fx[(o * axisDim + a) * inner + i];
                    if (v > bestVal) { bestVal = v; bestIdx = a; }
                }
                outT.Int64Data[o * inner + i] = bestIdx;
            }
        }
        return outT;
    }

    public static RuntimeTensor Expand(RuntimeTensor x, long[] targetShape)
    {
        long[] outShape = ElementwiseAndActivationOps.BroadcastShape(x.Shape, targetShape);
        var outT = new RuntimeTensor(x.DataType, outShape);
        int rank = outShape.Length;
        long[] inStrides = new long[rank];
        int offset = rank - x.Shape.Length;
        long stride = 1;
        for (int d = rank - 1; d >= 0; d--)
        {
            long dim = d >= offset ? x.Shape[d - offset] : 1;
            inStrides[d] = dim == 1 ? 0 : stride;
            stride *= dim;
        }
        long[] outStrides = ComputeStrides(outShape);
        long total = outT.ElementCount;
        for (long flat = 0; flat < total; flat++)
        {
            long rem = flat;
            long srcIdx = 0;
            for (int d = 0; d < rank; d++)
            {
                long coord = rem / outStrides[d];
                rem %= outStrides[d];
                srcIdx += coord * inStrides[d];
            }
            CopyElement(x, (int)srcIdx, outT, (int)flat);
        }
        return outT;
    }

    internal static long[] ComputeStrides(long[] shape)
    {
        long[] s = new long[shape.Length];
        long acc = 1;
        for (int i = shape.Length - 1; i >= 0; i--)
        {
            s[i] = acc;
            acc *= Math.Max(1, shape[i]);
        }
        return s;
    }

    private static void CopyElement(RuntimeTensor src, int srcIdx, RuntimeTensor dst, int dstIdx)
    {
        switch (dst.DataType)
        {
            case GlacierDataType.Float32: dst.FloatData[dstIdx] = src.FloatData[srcIdx]; break;
            case GlacierDataType.Float16: dst.HalfData[dstIdx] = src.HalfData[srcIdx]; break;
            case GlacierDataType.BFloat16: dst.UShortData[dstIdx] = src.UShortData[srcIdx]; break;
            case GlacierDataType.Float64: dst.DoubleData[dstIdx] = src.DoubleData[srcIdx]; break;
            case GlacierDataType.Int64: dst.Int64Data[dstIdx] = src.Int64Data[srcIdx]; break;
            case GlacierDataType.Int32: dst.Int32Data[dstIdx] = src.Int32Data[srcIdx]; break;
            case GlacierDataType.Int8:
            case GlacierDataType.UInt8:
            case GlacierDataType.Bool: dst.ByteData[dstIdx] = src.ByteData[srcIdx]; break;
        }
    }

    private static void CopySlice(RuntimeTensor src, int srcOff, RuntimeTensor dst, int dstOff, int count)
    {
        switch (dst.DataType)
        {
            case GlacierDataType.Float32: src.FloatData.AsSpan(srcOff, count).CopyTo(dst.FloatData.AsSpan(dstOff, count)); break;
            case GlacierDataType.Float16: src.HalfData.AsSpan(srcOff, count).CopyTo(dst.HalfData.AsSpan(dstOff, count)); break;
            case GlacierDataType.BFloat16: src.UShortData.AsSpan(srcOff, count).CopyTo(dst.UShortData.AsSpan(dstOff, count)); break;
            case GlacierDataType.Float64: src.DoubleData.AsSpan(srcOff, count).CopyTo(dst.DoubleData.AsSpan(dstOff, count)); break;
            case GlacierDataType.Int64: src.Int64Data.AsSpan(srcOff, count).CopyTo(dst.Int64Data.AsSpan(dstOff, count)); break;
            case GlacierDataType.Int32: src.Int32Data.AsSpan(srcOff, count).CopyTo(dst.Int32Data.AsSpan(dstOff, count)); break;
            case GlacierDataType.Int8:
            case GlacierDataType.UInt8:
            case GlacierDataType.Bool: src.ByteData.AsSpan(srcOff, count).CopyTo(dst.ByteData.AsSpan(dstOff, count)); break;
        }
    }

    internal static bool TryExecuteShapeOpInto(
        GlacierNode node,
        RuntimeTensor?[] inputs,
        ExecutionWorkspace workspace,
        int outSlot,
        out RuntimeTensor? result)
    {
        result = null;
        if (outSlot < 0) return false;

        switch (node.OpType)
        {
            case GlacierOpType.Reshape:
            {
                var x = inputs[0]!;
                var sTensor = inputs[1]!;
                int rank = checked((int)sTensor.ElementCount);
                Span<long> target = rank <= 16 ? stackalloc long[rank] : new long[rank];
                Span<long> resolved = rank <= 16 ? stackalloc long[rank] : new long[rank];
                if (sTensor.DataType == GlacierDataType.Int64)
                {
                    sTensor.Int64Span.Slice(0, rank).CopyTo(target);
                }
                else
                {
                    long[] arr = sTensor.AsInt64s();
                    arr.AsSpan(0, rank).CopyTo(target);
                }
                long total = x.ElementCount;
                int inferIdx = -1;
                long known = 1;
                for (int i = 0; i < rank; i++)
                {
                    long d = target[i];
                    if (d == 0 && i < x.Shape.Length) d = x.Shape[i];
                    if (d == -1) { inferIdx = i; resolved[i] = 1; }
                    else { resolved[i] = d; known *= d; }
                }
                if (inferIdx >= 0) resolved[inferIdx] = total / known;

                var dst = workspace.RentOutputTensor(outSlot, x.DataType, resolved);
                CopySlice(x, 0, dst, 0, checked((int)total));
                dst.QuantScales = x.QuantScales;
                dst.QuantZeroPoints = x.QuantZeroPoints;
                dst.QuantizedAxis = x.QuantizedAxis;
                result = dst;
                return true;
            }
            case GlacierOpType.Flatten:
            {
                var x = inputs[0]!;
                int rank = x.Shape.Length;
                int ax = (int)node.GetInt("axis", 1);
                if (ax < 0) ax += rank;
                long d0 = 1, d1 = 1;
                for (int i = 0; i < ax; i++) d0 *= x.Shape[i];
                for (int i = ax; i < rank; i++) d1 *= x.Shape[i];
                Span<long> outShape = [d0, d1];
                var dst = workspace.RentOutputTensor(outSlot, x.DataType, outShape);
                CopySlice(x, 0, dst, 0, checked((int)x.ElementCount));
                dst.QuantScales = x.QuantScales;
                dst.QuantZeroPoints = x.QuantZeroPoints;
                dst.QuantizedAxis = x.QuantizedAxis;
                result = dst;
                return true;
            }
            case GlacierOpType.Squeeze:
            {
                var x = inputs[0]!;
                long[]? axes = inputs.Length > 1 && inputs[1] is not null ? inputs[1]!.AsInt64s()
                    : (node.Attributes.ContainsKey("axes") ? node.GetInts("axes") : null);
                Span<long> outShapeBuf = stackalloc long[Math.Max(1, x.Shape.Length)];
                int outLen = 0;
                for (int i = 0; i < x.Shape.Length; i++)
                {
                    bool drop = x.Shape[i] == 1 && (axes is null || axes.Length == 0 || ContainsAxis(axes, i, x.Shape.Length));
                    if (!drop) outShapeBuf[outLen++] = x.Shape[i];
                }
                var dst = workspace.RentOutputTensor(outSlot, x.DataType, outShapeBuf[..outLen]);
                CopySlice(x, 0, dst, 0, checked((int)x.ElementCount));
                dst.QuantScales = x.QuantScales;
                dst.QuantZeroPoints = x.QuantZeroPoints;
                dst.QuantizedAxis = x.QuantizedAxis;
                result = dst;
                return true;
            }
            case GlacierOpType.Unsqueeze:
            {
                var x = inputs[0]!;
                long[] axes = inputs.Length > 1 && inputs[1] is not null ? inputs[1]!.AsInt64s() : node.GetInts("axes");
                int outRank = x.Shape.Length + axes.Length;
                Span<long> outShapeBuf = outRank <= 16 ? stackalloc long[outRank] : new long[outRank];
                int srcIdx = 0;
                for (int i = 0; i < outRank; i++)
                {
                    outShapeBuf[i] = ContainsAxis(axes, i, outRank) ? 1 : x.Shape[srcIdx++];
                }
                var dst = workspace.RentOutputTensor(outSlot, x.DataType, outShapeBuf);
                CopySlice(x, 0, dst, 0, checked((int)x.ElementCount));
                dst.QuantScales = x.QuantScales;
                dst.QuantZeroPoints = x.QuantZeroPoints;
                dst.QuantizedAxis = x.QuantizedAxis;
                result = dst;
                return true;
            }
            default:
                return false;
        }
    }

    private static bool ContainsAxis(long[] axes, int target, int rank)
    {
        for (int i = 0; i < axes.Length; i++)
        {
            long a = axes[i];
            if (a < 0) a += rank;
            if (a == target) return true;
        }
        return false;
    }
}
