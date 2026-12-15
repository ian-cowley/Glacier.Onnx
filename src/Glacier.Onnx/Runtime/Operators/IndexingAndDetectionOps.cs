using System.Buffers;
using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime.Operators;

/// <summary>
/// Vision, detection, boolean/comparison, and advanced indexing/tensor operators:
/// <c>TopK</c>, <c>NonMaxSuppression</c>, <c>Where</c>, <c>Equal</c>, <c>Greater</c>, <c>Less</c>,
/// <c>And</c>, <c>Or</c>, <c>Not</c>, <c>Range</c>, <c>Tile</c>, <c>ConstantOfShape</c>,
/// <c>ScatterND</c>, <c>ScatterElements</c>, <c>GatherND</c>, <c>GatherElements</c>,
/// <c>GridSample</c>, <c>RoiAlign</c>, <c>CumSum</c>, <c>Trilu</c>, and <c>Einsum</c>.
/// </summary>
public static class IndexingAndDetectionOps
{
    public static (RuntimeTensor Values, RuntimeTensor Indices) TopK(
        RuntimeTensor x,
        long k,
        int axis = -1,
        bool largest = true,
        bool sorted = true)
    {
        int rank = x.Shape.Length;
        int ax = axis < 0 ? rank + axis : axis;
        ax = Math.Clamp(ax, 0, Math.Max(0, rank - 1));
        int axLen = (int)x.Shape[ax];
        int kk = Math.Clamp((int)k, 0, axLen);

        long[] outShape = [.. x.Shape];
        outShape[ax] = kk;

        var values = new RuntimeTensor(GlacierDataType.Float32, outShape);
        var indices = new RuntimeTensor(GlacierDataType.Int64, outShape);

        long outer = 1;
        for (int i = 0; i < ax; i++) outer *= x.Shape[i];
        long inner = 1;
        for (int i = ax + 1; i < rank; i++) inner *= x.Shape[i];

        float[] fx = x.AsFloats();
        var items = new (float Val, long Idx)[axLen];

        for (long o = 0; o < outer; o++)
        {
            for (long i = 0; i < inner; i++)
            {
                for (int j = 0; j < axLen; j++)
                {
                    long srcIdx = (o * axLen + j) * inner + i;
                    items[j] = (fx[srcIdx], j);
                }

                Array.Sort(items, (a, b) =>
                {
                    int cmp = largest ? b.Val.CompareTo(a.Val) : a.Val.CompareTo(b.Val);
                    return cmp != 0 ? cmp : a.Idx.CompareTo(b.Idx);
                });

                if (!sorted && kk > 1)
                {
                    Array.Sort(items, 0, kk, Comparer<(float Val, long Idx)>.Create((a, b) => a.Idx.CompareTo(b.Idx)));
                }

                for (int j = 0; j < kk; j++)
                {
                    long dstIdx = (o * kk + j) * inner + i;
                    values.FloatData[dstIdx] = items[j].Val;
                    indices.Int64Data[dstIdx] = items[j].Idx;
                }
            }
        }

        return (values, indices);
    }

    public static RuntimeTensor NonMaxSuppression(
        RuntimeTensor boxes,
        RuntimeTensor scores,
        long maxOutputBoxesPerClass = long.MaxValue,
        float iouThreshold = 0f,
        float scoreThreshold = float.NegativeInfinity,
        int centerPointBox = 0)
    {
        if (boxes.Shape.Length != 3 || scores.Shape.Length != 3)
        {
            throw new ArgumentException("NonMaxSuppression expects 3D boxes [N, S, 4] and scores [N, C, S].");
        }

        int numBatches = (int)boxes.Shape[0];
        int spatialDim = (int)boxes.Shape[1];
        int numClasses = (int)scores.Shape[1];
        float[] boxData = boxes.AsFloats();
        float[] scoreData = scores.AsFloats();

        var selected = new List<(long Batch, long Class, long Box)>();
        var candidates = new List<(float Score, int BoxIdx)>(spatialDim);
        var kept = new List<int>();

        for (int b = 0; b < numBatches; b++)
        {
            for (int c = 0; c < numClasses; c++)
            {
                candidates.Clear();
                int sOff = (b * numClasses + c) * spatialDim;
                for (int i = 0; i < spatialDim; i++)
                {
                    float sc = scoreData[sOff + i];
                    if (sc > scoreThreshold)
                    {
                        candidates.Add((sc, i));
                    }
                }

                candidates.Sort((x, y) =>
                {
                    int cmp = y.Score.CompareTo(x.Score);
                    return cmp != 0 ? cmp : x.BoxIdx.CompareTo(y.BoxIdx);
                });

                kept.Clear();
                int bBase = b * spatialDim * 4;
                for (int idx = 0; idx < candidates.Count && kept.Count < maxOutputBoxesPerClass; idx++)
                {
                    int candBox = candidates[idx].BoxIdx;
                    bool suppressed = false;
                    for (int k = 0; k < kept.Count; k++)
                    {
                        float iou = ComputeIoU(boxData, bBase + candBox * 4, bBase + kept[k] * 4, centerPointBox);
                        if (iou > iouThreshold)
                        {
                            suppressed = true;
                            break;
                        }
                    }
                    if (!suppressed)
                    {
                        kept.Add(candBox);
                        selected.Add((b, c, candBox));
                    }
                }
            }
        }

        var result = new RuntimeTensor(GlacierDataType.Int64, [selected.Count, 3]);
        for (int i = 0; i < selected.Count; i++)
        {
            result.Int64Data[i * 3] = selected[i].Batch;
            result.Int64Data[i * 3 + 1] = selected[i].Class;
            result.Int64Data[i * 3 + 2] = selected[i].Box;
        }
        return result;
    }

    private static float ComputeIoU(float[] boxes, int offA, int offB, int centerPointBox)
    {
        GetBoxBounds(boxes, offA, centerPointBox, out float ay1, out float ax1, out float ay2, out float ax2);
        GetBoxBounds(boxes, offB, centerPointBox, out float by1, out float bx1, out float by2, out float bx2);

        float interY1 = MathF.Max(ay1, by1);
        float interX1 = MathF.Max(ax1, bx1);
        float interY2 = MathF.Min(ay2, by2);
        float interX2 = MathF.Min(ax2, bx2);
        float interH = MathF.Max(0f, interY2 - interY1);
        float interW = MathF.Max(0f, interX2 - interX1);
        float interArea = interH * interW;
        if (interArea <= 0f) return 0f;

        float areaA = MathF.Max(0f, ay2 - ay1) * MathF.Max(0f, ax2 - ax1);
        float areaB = MathF.Max(0f, by2 - by1) * MathF.Max(0f, bx2 - bx1);
        float union = areaA + areaB - interArea;
        return union > 0f ? interArea / union : 0f;
    }

    private static void GetBoxBounds(float[] boxes, int off, int centerPointBox, out float y1, out float x1, out float y2, out float x2)
    {
        if (centerPointBox == 0)
        {
            float a = boxes[off], b = boxes[off + 1], c = boxes[off + 2], d = boxes[off + 3];
            y1 = MathF.Min(a, c);
            x1 = MathF.Min(b, d);
            y2 = MathF.Max(a, c);
            x2 = MathF.Max(b, d);
        }
        else
        {
            float xc = boxes[off], yc = boxes[off + 1], w = boxes[off + 2], h = boxes[off + 3];
            x1 = xc - w * 0.5f;
            y1 = yc - h * 0.5f;
            x2 = xc + w * 0.5f;
            y2 = yc + h * 0.5f;
        }
    }

    public static RuntimeTensor Where(RuntimeTensor condition, RuntimeTensor x, RuntimeTensor y)
    {
        long[] outShape = ElementwiseAndActivationOps.BroadcastShape(
            condition.Shape,
            ElementwiseAndActivationOps.BroadcastShape(x.Shape, y.Shape));
        var outDt = x.DataType == GlacierDataType.Int64 ? GlacierDataType.Int64
            : x.DataType == GlacierDataType.Int32 ? GlacierDataType.Int32
            : x.DataType == GlacierDataType.Bool ? GlacierDataType.Bool
            : GlacierDataType.Float32;

        var res = new RuntimeTensor(outDt, outShape);
        long[] cStrides = new long[outShape.Length];
        long[] xStrides = new long[outShape.Length];
        long[] yStrides = new long[outShape.Length];
        ElementwiseAndActivationOps.ComputeBroadcastStrides(condition.Shape, outShape.Length, cStrides);
        ElementwiseAndActivationOps.ComputeBroadcastStrides(x.Shape, outShape.Length, xStrides);
        ElementwiseAndActivationOps.ComputeBroadcastStrides(y.Shape, outShape.Length, yStrides);
        long[] outStrides = TensorManipulationOps.ComputeStrides(outShape);
        long total = res.ElementCount;

        float[] cond = condition.AsFloats();
        if (outDt == GlacierDataType.Int64)
        {
            long[] sx = x.AsInt64s(), sy = y.AsInt64s();
            for (long i = 0; i < total; i++)
            {
                MapCoords(i, outStrides, cStrides, xStrides, yStrides, out long ci, out long xi, out long yi);
                res.Int64Data[i] = cond[ci] != 0f ? sx[xi] : sy[yi];
            }
        }
        else
        {
            float[] sx = x.AsFloats(), sy = y.AsFloats();
            for (long i = 0; i < total; i++)
            {
                MapCoords(i, outStrides, cStrides, xStrides, yStrides, out long ci, out long xi, out long yi);
                float val = cond[ci] != 0f ? sx[xi] : sy[yi];
                if (outDt == GlacierDataType.Bool) res.ByteData[i] = val != 0f ? (byte)1 : (byte)0;
                else if (outDt == GlacierDataType.Int32) res.Int32Data[i] = (int)val;
                else res.FloatData[i] = val;
            }
        }
        return res;
    }

    private static void MapCoords(long linear, long[] outStrides, long[] s1, long[] s2, long[] s3, out long i1, out long i2, out long i3)
    {
        i1 = 0; i2 = 0; i3 = 0;
        long rem = linear;
        for (int d = 0; d < outStrides.Length; d++)
        {
            long c = rem / outStrides[d];
            rem %= outStrides[d];
            i1 += c * s1[d];
            i2 += c * s2[d];
            i3 += c * s3[d];
        }
    }

    public static RuntimeTensor CompareOrLogic(GlacierOpType op, RuntimeTensor a, RuntimeTensor? b = null)
    {
        if (op == GlacierOpType.Not)
        {
            var res = new RuntimeTensor(GlacierDataType.Bool, a.Shape);
            float[] fa = a.AsFloats();
            for (int i = 0; i < fa.Length; i++) res.ByteData[i] = fa[i] == 0f ? (byte)1 : (byte)0;
            return res;
        }

        long[] outShape = ElementwiseAndActivationOps.BroadcastShape(a.Shape, b!.Shape);
        var outT = new RuntimeTensor(GlacierDataType.Bool, outShape);
        long[] sa = new long[outShape.Length];
        long[] sb = new long[outShape.Length];
        ElementwiseAndActivationOps.ComputeBroadcastStrides(a.Shape, outShape.Length, sa);
        ElementwiseAndActivationOps.ComputeBroadcastStrides(b.Shape, outShape.Length, sb);
        long[] so = TensorManipulationOps.ComputeStrides(outShape);
        long total = outT.ElementCount;

        if (a.DataType == GlacierDataType.Int64 && b.DataType == GlacierDataType.Int64)
        {
            long[] la = a.Int64Data, lb = b.Int64Data;
            for (long i = 0; i < total; i++)
            {
                MapTwo(i, so, sa, sb, out long ia, out long ib);
                bool v = op switch
                {
                    GlacierOpType.Equal => la[ia] == lb[ib],
                    GlacierOpType.Greater => la[ia] > lb[ib],
                    GlacierOpType.Less => la[ia] < lb[ib],
                    GlacierOpType.And => la[ia] != 0 && lb[ib] != 0,
                    GlacierOpType.Or => la[ia] != 0 || lb[ib] != 0,
                    _ => false
                };
                outT.ByteData[i] = v ? (byte)1 : (byte)0;
            }
        }
        else
        {
            float[] fa = a.AsFloats(), fb = b.AsFloats();
            for (long i = 0; i < total; i++)
            {
                MapTwo(i, so, sa, sb, out long ia, out long ib);
                bool v = op switch
                {
                    GlacierOpType.Equal => fa[ia] == fb[ib],
                    GlacierOpType.Greater => fa[ia] > fb[ib],
                    GlacierOpType.Less => fa[ia] < fb[ib],
                    GlacierOpType.And => fa[ia] != 0f && fb[ib] != 0f,
                    GlacierOpType.Or => fa[ia] != 0f || fb[ib] != 0f,
                    _ => false
                };
                outT.ByteData[i] = v ? (byte)1 : (byte)0;
            }
        }
        return outT;
    }

    private static void MapTwo(long linear, long[] outStrides, long[] sa, long[] sb, out long ia, out long ib)
    {
        ia = 0; ib = 0;
        long rem = linear;
        for (int d = 0; d < outStrides.Length; d++)
        {
            long c = rem / outStrides[d];
            rem %= outStrides[d];
            ia += c * sa[d];
            ib += c * sb[d];
        }
    }

    public static RuntimeTensor Range(RuntimeTensor startT, RuntimeTensor limitT, RuntimeTensor deltaT)
    {
        if (startT.DataType is GlacierDataType.Int64 or GlacierDataType.Int32)
        {
            long s = startT.AsInt64s()[0];
            long l = limitT.AsInt64s()[0];
            long d = deltaT.AsInt64s()[0];
            int count = d == 0 ? 0 : (int)Math.Max(0, (long)Math.Ceiling((double)(l - s) / d));
            var outT = new RuntimeTensor(startT.DataType, [count]);
            for (int i = 0; i < count; i++)
            {
                if (startT.DataType == GlacierDataType.Int64) outT.Int64Data[i] = s + i * d;
                else outT.Int32Data[i] = (int)(s + i * d);
            }
            return outT;
        }
        else
        {
            float s = startT.AsFloats()[0];
            float l = limitT.AsFloats()[0];
            float d = deltaT.AsFloats()[0];
            int count = d == 0f ? 0 : (int)Math.Max(0, Math.Ceiling((l - s) / d));
            var outT = new RuntimeTensor(GlacierDataType.Float32, [count]);
            for (int i = 0; i < count; i++) outT.FloatData[i] = s + i * d;
            return outT;
        }
    }

    public static RuntimeTensor Tile(RuntimeTensor input, long[] repeats)
    {
        int rank = input.Shape.Length;
        long[] outShape = new long[rank];
        for (int i = 0; i < rank; i++) outShape[i] = input.Shape[i] * repeats[i];

        var outT = new RuntimeTensor(input.DataType, outShape);
        long[] inStrides = TensorManipulationOps.ComputeStrides(input.Shape);
        long[] outStrides = TensorManipulationOps.ComputeStrides(outShape);
        long total = outT.ElementCount;

        for (long i = 0; i < total; i++)
        {
            long rem = i;
            long srcIdx = 0;
            for (int d = 0; d < rank; d++)
            {
                long c = rem / outStrides[d];
                rem %= outStrides[d];
                srcIdx += (c % input.Shape[d]) * inStrides[d];
            }
            CopyElement(input, srcIdx, outT, i);
        }
        return outT;
    }

    public static RuntimeTensor ConstantOfShape(RuntimeTensor shapeTensor, GlacierAttribute? valueAttr)
    {
        long[] shape = shapeTensor.AsInt64s();
        if (valueAttr is not null && valueAttr.TensorValue is { } tv)
        {
            var res = new RuntimeTensor(tv.DataType, shape);
            int n = checked((int)res.ElementCount);
            if (tv.DataType == GlacierDataType.Int64)
            {
                long v = tv.AsInt64Array()[0];
                Array.Fill(res.Int64Data, v, 0, n);
            }
            else if (tv.DataType == GlacierDataType.Int32)
            {
                int v = tv.AsInt32Array()[0];
                Array.Fill(res.Int32Data, v, 0, n);
            }
            else if (tv.DataType == GlacierDataType.Bool || tv.DataType == GlacierDataType.UInt8 || tv.DataType == GlacierDataType.Int8)
            {
                byte v = tv.AsByteSpan()[0];
                Array.Fill(res.ByteData, v, 0, n);
            }
            else
            {
                float v = tv.AsFloatArray()[0];
                Array.Fill(res.FloatData, v, 0, n);
            }
            return res;
        }
        else
        {
            var res = new RuntimeTensor(GlacierDataType.Float32, shape);
            return res; // zero-initialized
        }
    }

    public static RuntimeTensor ScatterND(RuntimeTensor data, RuntimeTensor indices, RuntimeTensor updates, string reduction = "none")
    {
        var outT = data.Clone();
        long[] idxShape = indices.Shape;
        int k = (int)idxShape[^1];
        long numUpdates = 1;
        for (int i = 0; i < idxShape.Length - 1; i++) numUpdates *= idxShape[i];
        long sliceSize = 1;
        for (int i = k; i < data.Shape.Length; i++) sliceSize *= data.Shape[i];
        long[] dataStrides = TensorManipulationOps.ComputeStrides(data.Shape);
        long[] idxArr = indices.AsInt64s();

        for (long u = 0; u < numUpdates; u++)
        {
            long dstBase = 0;
            for (int j = 0; j < k; j++)
            {
                long coord = idxArr[u * k + j];
                if (coord < 0) coord += data.Shape[j];
                dstBase += coord * dataStrides[j];
            }

            long srcBase = u * sliceSize;
            for (long s = 0; s < sliceSize; s++)
            {
                ApplyScatterElement(updates, srcBase + s, outT, dstBase + s, reduction);
            }
        }
        return outT;
    }

    public static RuntimeTensor ScatterElements(RuntimeTensor data, RuntimeTensor indices, RuntimeTensor updates, int axis = 0, string reduction = "none")
    {
        var outT = data.Clone();
        int rank = data.Shape.Length;
        int ax = axis < 0 ? rank + axis : axis;
        long[] dataStrides = TensorManipulationOps.ComputeStrides(data.Shape);
        long[] idxStrides = TensorManipulationOps.ComputeStrides(indices.Shape);
        long[] idxArr = indices.AsInt64s();
        long total = indices.ElementCount;

        for (long i = 0; i < total; i++)
        {
            long rem = i;
            long dstIdx = 0;
            for (int d = 0; d < rank; d++)
            {
                long c = rem / idxStrides[d];
                rem %= idxStrides[d];
                if (d == ax)
                {
                    long sc = idxArr[i];
                    if (sc < 0) sc += data.Shape[ax];
                    c = sc;
                }
                dstIdx += c * dataStrides[d];
            }
            ApplyScatterElement(updates, i, outT, dstIdx, reduction);
        }
        return outT;
    }

    public static RuntimeTensor GatherND(RuntimeTensor data, RuntimeTensor indices, int batchDims = 0)
    {
        long[] dShape = data.Shape;
        long[] iShape = indices.Shape;
        int k = (int)iShape[^1];
        long[] outShape = [.. iShape[..^1], .. dShape[(batchDims + k)..]];
        var outT = new RuntimeTensor(data.DataType, outShape);

        long batchCount = 1;
        for (int b = 0; b < batchDims; b++) batchCount *= dShape[b];
        long idxPerBatch = 1;
        for (int i = batchDims; i < iShape.Length - 1; i++) idxPerBatch *= iShape[i];
        long sliceSize = 1;
        for (int i = batchDims + k; i < dShape.Length; i++) sliceSize *= dShape[i];

        long[] dStrides = TensorManipulationOps.ComputeStrides(dShape);
        long batchDataStride = batchDims > 0 ? dStrides[batchDims - 1] : data.ElementCount;
        long[] idxArr = indices.AsInt64s();

        for (long b = 0; b < batchCount; b++)
        {
            for (long n = 0; n < idxPerBatch; n++)
            {
                long idxBase = (b * idxPerBatch + n) * k;
                long srcBase = b * batchDataStride;
                for (int j = 0; j < k; j++)
                {
                    long c = idxArr[idxBase + j];
                    if (c < 0) c += dShape[batchDims + j];
                    srcBase += c * dStrides[batchDims + j];
                }
                long dstBase = (b * idxPerBatch + n) * sliceSize;
                for (long s = 0; s < sliceSize; s++)
                {
                    CopyElement(data, srcBase + s, outT, dstBase + s);
                }
            }
        }
        return outT;
    }

    public static RuntimeTensor GatherElements(RuntimeTensor data, RuntimeTensor indices, int axis = 0)
    {
        int rank = data.Shape.Length;
        int ax = axis < 0 ? rank + axis : axis;
        var outT = new RuntimeTensor(data.DataType, indices.Shape);
        long[] dStrides = TensorManipulationOps.ComputeStrides(data.Shape);
        long[] iStrides = TensorManipulationOps.ComputeStrides(indices.Shape);
        long[] idxArr = indices.AsInt64s();
        long total = indices.ElementCount;

        for (long i = 0; i < total; i++)
        {
            long rem = i;
            long srcIdx = 0;
            for (int d = 0; d < rank; d++)
            {
                long c = rem / iStrides[d];
                rem %= iStrides[d];
                if (d == ax)
                {
                    long sc = idxArr[i];
                    if (sc < 0) sc += data.Shape[ax];
                    c = sc;
                }
                srcIdx += c * dStrides[d];
            }
            CopyElement(data, srcIdx, outT, i);
        }
        return outT;
    }

    public static RuntimeTensor GridSample(
        RuntimeTensor x,
        RuntimeTensor grid,
        string mode = "linear",
        string paddingMode = "zeros",
        bool alignCorners = false)
    {
        int n = (int)x.Shape[0];
        int c = (int)x.Shape[1];
        int hIn = (int)x.Shape[2];
        int wIn = (int)x.Shape[3];
        int hOut = (int)grid.Shape[1];
        int wOut = (int)grid.Shape[2];

        var outT = new RuntimeTensor(GlacierDataType.Float32, [n, c, hOut, wOut]);
        float[] sx = x.AsFloats();
        float[] sg = grid.AsFloats();
        bool isNearest = mode.Equals("nearest", StringComparison.OrdinalIgnoreCase);

        for (int ni = 0; ni < n; ni++)
        {
            for (int oh = 0; oh < hOut; oh++)
            {
                for (int ow = 0; ow < wOut; ow++)
                {
                    int gIdx = ((ni * hOut + oh) * wOut + ow) * 2;
                    float gx = UnnormalizeCoord(sg[gIdx], wIn, alignCorners);
                    float gy = UnnormalizeCoord(sg[gIdx + 1], hIn, alignCorners);

                    if (isNearest)
                    {
                        int ix = (int)MathF.Round(gx);
                        int iy = (int)MathF.Round(gy);
                        for (int ci = 0; ci < c; ci++)
                        {
                            outT.FloatData[((ni * c + ci) * hOut + oh) * wOut + ow] =
                                SamplePadded(sx, ni, ci, iy, ix, c, hIn, wIn, paddingMode);
                        }
                    }
                    else
                    {
                        int x0 = (int)MathF.Floor(gx), x1 = x0 + 1;
                        int y0 = (int)MathF.Floor(gy), y1 = y0 + 1;
                        float wx1 = gx - x0, wx0 = 1f - wx1;
                        float wy1 = gy - y0, wy0 = 1f - wy1;

                        for (int ci = 0; ci < c; ci++)
                        {
                            float v00 = SamplePadded(sx, ni, ci, y0, x0, c, hIn, wIn, paddingMode);
                            float v01 = SamplePadded(sx, ni, ci, y0, x1, c, hIn, wIn, paddingMode);
                            float v10 = SamplePadded(sx, ni, ci, y1, x0, c, hIn, wIn, paddingMode);
                            float v11 = SamplePadded(sx, ni, ci, y1, x1, c, hIn, wIn, paddingMode);
                            outT.FloatData[((ni * c + ci) * hOut + oh) * wOut + ow] =
                                v00 * wy0 * wx0 + v01 * wy0 * wx1 + v10 * wy1 * wx0 + v11 * wy1 * wx1;
                        }
                    }
                }
            }
        }
        return outT;
    }

    private static float UnnormalizeCoord(float v, int len, bool alignCorners)
        => alignCorners ? ((v + 1f) * 0.5f) * (len - 1) : ((v + 1f) * len - 1f) * 0.5f;

    private static float SamplePadded(float[] sx, int n, int c, int y, int x, int ch, int h, int w, string paddingMode)
    {
        if (paddingMode.Equals("border", StringComparison.OrdinalIgnoreCase))
        {
            y = Math.Clamp(y, 0, h - 1);
            x = Math.Clamp(x, 0, w - 1);
        }
        else if (paddingMode.Equals("reflection", StringComparison.OrdinalIgnoreCase))
        {
            y = ReflectCoord(y, h);
            x = ReflectCoord(x, w);
        }
        else if (y < 0 || y >= h || x < 0 || x >= w)
        {
            return 0f;
        }
        return sx[((n * ch + c) * h + y) * w + x];
    }

    private static int ReflectCoord(int coord, int len)
    {
        if (len <= 1) return 0;
        while (coord < 0 || coord >= len)
        {
            coord = coord < 0 ? -coord : 2 * (len - 1) - coord;
        }
        return coord;
    }

    public static RuntimeTensor RoiAlign(
        RuntimeTensor x,
        RuntimeTensor rois,
        RuntimeTensor batchIndices,
        int outH = 1,
        int outW = 1,
        int samplingRatio = 0,
        float spatialScale = 1f,
        string mode = "avg",
        bool halfPixel = true)
    {
        int numRois = (int)rois.Shape[0];
        int channels = (int)x.Shape[1];
        int h = (int)x.Shape[2];
        int w = (int)x.Shape[3];

        var outT = new RuntimeTensor(GlacierDataType.Float32, [numRois, channels, outH, outW]);
        float[] sx = x.AsFloats();
        float[] sr = rois.AsFloats();
        long[] bi = batchIndices.AsInt64s();
        float offset = halfPixel ? -0.5f : 0f;
        bool isMax = mode.Equals("max", StringComparison.OrdinalIgnoreCase);

        for (int r = 0; r < numRois; r++)
        {
            int nIdx = (int)bi[r];
            float x1 = sr[r * 4] * spatialScale + offset;
            float y1 = sr[r * 4 + 1] * spatialScale + offset;
            float x2 = sr[r * 4 + 2] * spatialScale + offset;
            float y2 = sr[r * 4 + 3] * spatialScale + offset;

            float roiW = halfPixel ? x2 - x1 : MathF.Max(x2 - x1, 1f);
            float roiH = halfPixel ? y2 - y1 : MathF.Max(y2 - y1, 1f);
            float binH = roiH / outH;
            float binW = roiW / outW;
            int gridH = samplingRatio > 0 ? samplingRatio : (int)MathF.Ceiling(binH);
            int gridW = samplingRatio > 0 ? samplingRatio : (int)MathF.Ceiling(binW);
            gridH = Math.Max(1, gridH);
            gridW = Math.Max(1, gridW);

            for (int ci = 0; ci < channels; ci++)
            {
                int inChanBase = (nIdx * channels + ci) * h * w;
                for (int ph = 0; ph < outH; ph++)
                {
                    for (int pw = 0; pw < outW; pw++)
                    {
                        float acc = isMax ? float.NegativeInfinity : 0f;
                        for (int iy = 0; iy < gridH; iy++)
                        {
                            float py = y1 + ph * binH + (iy + 0.5f) * binH / gridH;
                            for (int ix = 0; ix < gridW; ix++)
                            {
                                float px = x1 + pw * binW + (ix + 0.5f) * binW / gridW;
                                float val = BilinearSampleClamped(sx, inChanBase, h, w, py, px);
                                acc = isMax ? MathF.Max(acc, val) : acc + val;
                            }
                        }
                        outT.FloatData[((r * channels + ci) * outH + ph) * outW + pw] =
                            isMax ? acc : acc / (gridH * gridW);
                    }
                }
            }
        }
        return outT;
    }

    private static float BilinearSampleClamped(float[] data, int chanBase, int h, int w, float y, float x)
    {
        if (y < -1f || y > h || x < -1f || x > w) return 0f;
        y = Math.Clamp(y, 0f, h - 1);
        x = Math.Clamp(x, 0f, w - 1);
        int yLow = (int)y, xLow = (int)x;
        int yHigh = Math.Min(yLow + 1, h - 1), xHigh = Math.Min(xLow + 1, w - 1);
        float ly = y - yLow, lx = x - xLow;
        float hy = 1f - ly, hx = 1f - lx;
        return hy * hx * data[chanBase + yLow * w + xLow]
             + hy * lx * data[chanBase + yLow * w + xHigh]
             + ly * hx * data[chanBase + yHigh * w + xLow]
             + ly * lx * data[chanBase + yHigh * w + xHigh];
    }

    public static RuntimeTensor CumSum(RuntimeTensor x, int axis, bool exclusive = false, bool reverse = false)
    {
        int rank = x.Shape.Length;
        int ax = axis < 0 ? rank + axis : axis;
        long outer = 1;
        for (int i = 0; i < ax; i++) outer *= x.Shape[i];
        int axLen = (int)x.Shape[ax];
        long inner = 1;
        for (int i = ax + 1; i < rank; i++) inner *= x.Shape[i];

        var res = new RuntimeTensor(x.DataType == GlacierDataType.Int64 ? GlacierDataType.Int64 : GlacierDataType.Float32, x.Shape);
        if (res.DataType == GlacierDataType.Int64)
        {
            long[] sx = x.AsInt64s();
            for (long o = 0; o < outer; o++)
            {
                for (long i = 0; i < inner; i++)
                {
                    long running = 0;
                    for (int step = 0; step < axLen; step++)
                    {
                        int j = reverse ? (axLen - 1 - step) : step;
                        long idx = (o * axLen + j) * inner + i;
                        if (exclusive) { res.Int64Data[idx] = running; running += sx[idx]; }
                        else { running += sx[idx]; res.Int64Data[idx] = running; }
                    }
                }
            }
        }
        else
        {
            float[] sx = x.AsFloats();
            for (long o = 0; o < outer; o++)
            {
                for (long i = 0; i < inner; i++)
                {
                    float running = 0f;
                    for (int step = 0; step < axLen; step++)
                    {
                        int j = reverse ? (axLen - 1 - step) : step;
                        long idx = (o * axLen + j) * inner + i;
                        if (exclusive) { res.FloatData[idx] = running; running += sx[idx]; }
                        else { running += sx[idx]; res.FloatData[idx] = running; }
                    }
                }
            }
        }
        return res;
    }

    public static RuntimeTensor Trilu(RuntimeTensor x, long k = 0, bool upper = true)
    {
        int rank = x.Shape.Length;
        int rows = (int)x.Shape[^2];
        int cols = (int)x.Shape[^1];
        long batch = x.ElementCount / (rows * cols);
        var res = x.Clone();

        for (long b = 0; b < batch; b++)
        {
            long baseOff = b * rows * cols;
            for (int r = 0; r < rows; r++)
            {
                for (int c = 0; c < cols; c++)
                {
                    bool keep = upper ? (c - r >= k) : (c - r <= k);
                    if (!keep)
                    {
                        long idx = baseOff + r * cols + c;
                        if (res.DataType == GlacierDataType.Float32) res.FloatData[idx] = 0f;
                        else if (res.DataType == GlacierDataType.Int64) res.Int64Data[idx] = 0;
                        else if (res.DataType == GlacierDataType.Int32) res.Int32Data[idx] = 0;
                        else if (res.DataType == GlacierDataType.Float16) res.HalfData[idx] = Half.Zero;
                        else if (res.DataType == GlacierDataType.UInt8 || res.DataType == GlacierDataType.Int8 || res.DataType == GlacierDataType.Bool)
                            res.ByteData[idx] = 0;
                    }
                }
            }
        }
        return res;
    }

    public static RuntimeTensor Einsum(IReadOnlyList<RuntimeTensor> inputs, string equation)
    {
        string eq = equation.Replace(" ", string.Empty);
        string[] sides = eq.Split("->", StringSplitOptions.None);
        string lhs = sides[0];
        string[] inputSpecs = lhs.Split(',');
        if (inputSpecs.Length != inputs.Count)
        {
            throw new ArgumentException($"Einsum equation '{equation}' expects {inputSpecs.Length} inputs, got {inputs.Count}.");
        }

        var dimSizes = new Dictionary<char, long>();
        for (int idx = 0; idx < inputSpecs.Length; idx++)
        {
            string spec = inputSpecs[idx];
            long[] shape = inputs[idx].Shape;
            if (spec.Length != shape.Length)
            {
                throw new NotSupportedException($"Einsum term '{spec}' rank mismatch for shape [{string.Join(",", shape)}].");
            }
            for (int d = 0; d < spec.Length; d++)
            {
                char ch = spec[d];
                if (dimSizes.TryGetValue(ch, out long existing) && existing != shape[d])
                {
                    throw new ArgumentException($"Einsum dimension mismatch on '{ch}': {existing} vs {shape[d]}.");
                }
                dimSizes[ch] = shape[d];
            }
        }

        string outSpec;
        if (sides.Length == 2)
        {
            outSpec = sides[1];
        }
        else
        {
            var counts = new Dictionary<char, int>();
            foreach (string s in inputSpecs)
                foreach (char ch in s)
                    counts[ch] = counts.GetValueOrDefault(ch) + 1;
            outSpec = new string(counts.Where(kv => kv.Value == 1).Select(kv => kv.Key).OrderBy(c => c).ToArray());
        }

        long[] outShape = outSpec.Select(c => dimSizes[c]).ToArray();
        var outT = new RuntimeTensor(GlacierDataType.Float32, outShape);
        var outSet = new HashSet<char>(outSpec);
        char[] contractLabels = dimSizes.Keys.Where(c => !outSet.Contains(c)).ToArray();

        long[] outStrides = TensorManipulationOps.ComputeStrides(outShape);
        long[][] inStrides = inputs.Select(t => TensorManipulationOps.ComputeStrides(t.Shape)).ToArray();
        float[][] inFloats = inputs.Select(t => t.AsFloats()).ToArray();
        var coords = new Dictionary<char, long>();
        long totalOut = outT.ElementCount;

        for (long oi = 0; oi < totalOut; oi++)
        {
            long rem = oi;
            for (int d = 0; d < outSpec.Length; d++)
            {
                coords[outSpec[d]] = rem / outStrides[d];
                rem %= outStrides[d];
            }

            double sum = SumOverContraction(0, contractLabels, dimSizes, coords, inputSpecs, inStrides, inFloats);
            outT.FloatData[oi] = (float)sum;
        }
        return outT;
    }

    private static double SumOverContraction(
        int depth,
        char[] contractLabels,
        Dictionary<char, long> dimSizes,
        Dictionary<char, long> coords,
        string[] inputSpecs,
        long[][] inStrides,
        float[][] inFloats)
    {
        if (depth == contractLabels.Length)
        {
            double prod = 1.0;
            for (int t = 0; t < inputSpecs.Length; t++)
            {
                string spec = inputSpecs[t];
                long lin = 0;
                for (int d = 0; d < spec.Length; d++)
                {
                    lin += coords[spec[d]] * inStrides[t][d];
                }
                prod *= inFloats[t][lin];
            }
            return prod;
        }

        char label = contractLabels[depth];
        long bound = dimSizes[label];
        double total = 0.0;
        for (long v = 0; v < bound; v++)
        {
            coords[label] = v;
            total += SumOverContraction(depth + 1, contractLabels, dimSizes, coords, inputSpecs, inStrides, inFloats);
        }
        return total;
    }

    private static void CopyElement(RuntimeTensor src, long srcIdx, RuntimeTensor dst, long dstIdx)
    {
        switch (dst.DataType)
        {
            case GlacierDataType.Float32:
                dst.FloatData[dstIdx] = src.FloatData[srcIdx];
                break;
            case GlacierDataType.Float16:
                dst.HalfData[dstIdx] = src.HalfData[srcIdx];
                break;
            case GlacierDataType.BFloat16:
                dst.UShortData[dstIdx] = src.UShortData[srcIdx];
                break;
            case GlacierDataType.Int64:
                dst.Int64Data[dstIdx] = src.Int64Data[srcIdx];
                break;
            case GlacierDataType.Int32:
                dst.Int32Data[dstIdx] = src.Int32Data[srcIdx];
                break;
            case GlacierDataType.Float64:
                dst.DoubleData[dstIdx] = src.DoubleData[srcIdx];
                break;
            default:
                dst.ByteData[dstIdx] = src.ByteData[srcIdx];
                break;
        }
    }

    private static void ApplyScatterElement(RuntimeTensor updates, long srcIdx, RuntimeTensor dst, long dstIdx, string reduction)
    {
        if (dst.DataType == GlacierDataType.Int64)
        {
            long u = updates.AsInt64s()[srcIdx];
            dst.Int64Data[dstIdx] = reduction switch
            {
                "add" => dst.Int64Data[dstIdx] + u,
                "mul" => dst.Int64Data[dstIdx] * u,
                "max" => Math.Max(dst.Int64Data[dstIdx], u),
                "min" => Math.Min(dst.Int64Data[dstIdx], u),
                _ => u
            };
        }
        else if (dst.DataType == GlacierDataType.Float32)
        {
            float u = updates.FloatData[srcIdx];
            dst.FloatData[dstIdx] = reduction switch
            {
                "add" => dst.FloatData[dstIdx] + u,
                "mul" => dst.FloatData[dstIdx] * u,
                "max" => MathF.Max(dst.FloatData[dstIdx], u),
                "min" => MathF.Min(dst.FloatData[dstIdx], u),
                _ => u
            };
        }
        else
        {
            CopyElement(updates, srcIdx, dst, dstIdx);
        }
    }
}
