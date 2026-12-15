using System.Buffers;
using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime.Operators;

/// <summary>
/// Transformer, attention, and normalization operators:
/// <c>Attention</c> (Opset 23 / MHA / MQA / GQA with tiled FlashAttention online softmax and KV-cache),
/// <c>GroupQueryAttention</c>, <c>MultiHeadAttention</c>, <c>RotaryEmbedding</c>,
/// <c>RMSNormalization</c>, <c>GroupNormalization</c>, and <c>InstanceNormalization</c>.
/// </summary>
public static class TransformerOps
{
    public static RuntimeTensor RMSNormalization(
        RuntimeTensor x,
        RuntimeTensor scale,
        int axis = -1,
        float epsilon = 1e-5f)
    {
        var outT = new RuntimeTensor(x.DataType, x.Shape);
        RMSNormalizationInto(x, scale, outT, axis, epsilon);
        return outT;
    }

    internal static void RMSNormalizationInto(
        RuntimeTensor x,
        RuntimeTensor scale,
        RuntimeTensor output,
        int axis = -1,
        float epsilon = 1e-5f,
        ExecutionWorkspace? workspace = null)
    {
        int rank = x.Shape.Length;
        int ax = axis < 0 ? rank + axis : axis;
        ax = Math.Clamp(ax, 0, Math.Max(0, rank - 1));

        long outer = 1;
        for (int i = 0; i < ax; i++) outer *= x.Shape[i];
        long normSize = 1;
        for (int i = ax; i < rank; i++) normSize *= x.Shape[i];
        int total = checked((int)(outer * normSize));
        int inner = checked((int)normSize);

        float[]? rentedX = null;
        float[]? rentedS = null;
        float[]? rentedOut = null;
        try
        {
            ReadOnlySpan<float> sx = GetReadFloatSpan(x, total, workspace, 0, ref rentedX);
            int scaleLen = checked((int)scale.ElementCount);
            ReadOnlySpan<float> ss = GetReadFloatSpan(scale, scaleLen, workspace, total, ref rentedS);
            Span<float> dst = output.DataType == GlacierDataType.Float32
                ? output.FloatSpan
                : RentWriteFloatBuffer(total, workspace, total + scaleLen, ref rentedOut);

            for (long o = 0; o < outer; o++)
            {
                int rowOff = (int)(o * inner);
                var rowX = sx.Slice(rowOff, inner);
                var rowDst = dst.Slice(rowOff, inner);
                double sumSq = SimdKernels.DotProduct(rowX, rowX);
                float invRms = 1f / MathF.Sqrt((float)(sumSq / inner) + epsilon);
                for (int i = 0; i < inner; i++)
                {
                    float sc = scaleLen == 1 ? ss[0] : ss[i % scaleLen];
                    rowDst[i] = rowX[i] * invRms * sc;
                }
            }

            if (output.DataType != GlacierDataType.Float32)
            {
                WriteFloatsToTensor(dst, output);
            }
        }
        finally
        {
            if (rentedX is not null) ArrayPool<float>.Shared.Return(rentedX);
            if (rentedS is not null) ArrayPool<float>.Shared.Return(rentedS);
            if (rentedOut is not null) ArrayPool<float>.Shared.Return(rentedOut);
        }
    }

    public static RuntimeTensor GroupNormalization(
        RuntimeTensor x,
        RuntimeTensor scale,
        RuntimeTensor bias,
        int numGroups,
        float epsilon = 1e-5f)
    {
        var outT = new RuntimeTensor(x.DataType, x.Shape);
        GroupNormalizationInto(x, scale, bias, outT, numGroups, epsilon);
        return outT;
    }

    internal static void GroupNormalizationInto(
        RuntimeTensor x,
        RuntimeTensor scale,
        RuntimeTensor bias,
        RuntimeTensor output,
        int numGroups,
        float epsilon = 1e-5f,
        ExecutionWorkspace? workspace = null)
    {
        if (x.Shape.Length < 2)
        {
            throw new ArgumentException("GroupNormalization requires rank >= 2.");
        }
        int n = (int)x.Shape[0];
        int c = (int)x.Shape[1];
        long spatial = 1;
        for (int i = 2; i < x.Shape.Length; i++) spatial *= x.Shape[i];
        int sp = checked((int)spatial);
        int g = Math.Clamp(numGroups, 1, Math.Max(1, c));
        int cPerGroup = c / g;
        int groupElems = cPerGroup * sp;
        int total = checked((int)x.ElementCount);

        float[]? rentedX = null, rentedS = null, rentedB = null, rentedOut = null;
        try
        {
            ReadOnlySpan<float> sx = GetReadFloatSpan(x, total, workspace, 0, ref rentedX);
            int sLen = checked((int)scale.ElementCount);
            int bLen = checked((int)bias.ElementCount);
            ReadOnlySpan<float> ss = GetReadFloatSpan(scale, sLen, workspace, total, ref rentedS);
            ReadOnlySpan<float> sb = GetReadFloatSpan(bias, bLen, workspace, total + sLen, ref rentedB);
            Span<float> dst = output.DataType == GlacierDataType.Float32
                ? output.FloatSpan
                : RentWriteFloatBuffer(total, workspace, total + sLen + bLen, ref rentedOut);

            for (int ni = 0; ni < n; ni++)
            {
                for (int gi = 0; gi < g; gi++)
                {
                    int cStart = gi * cPerGroup;
                    double sum = 0;
                    for (int ci = 0; ci < cPerGroup; ci++)
                    {
                        int off = (ni * c + (cStart + ci)) * sp;
                        for (int p = 0; p < sp; p++) sum += sx[off + p];
                    }
                    float mean = (float)(sum / groupElems);

                    double varSum = 0;
                    for (int ci = 0; ci < cPerGroup; ci++)
                    {
                        int off = (ni * c + (cStart + ci)) * sp;
                        for (int p = 0; p < sp; p++)
                        {
                            float d = sx[off + p] - mean;
                            varSum += d * d;
                        }
                    }
                    float invStd = 1f / MathF.Sqrt((float)(varSum / groupElems) + epsilon);

                    for (int ci = 0; ci < cPerGroup; ci++)
                    {
                        int ch = cStart + ci;
                        float gamma = sLen == 1 ? ss[0] : (ch < sLen ? ss[ch] : ss[gi % sLen]);
                        float beta = bLen == 1 ? sb[0] : (ch < bLen ? sb[ch] : sb[gi % bLen]);
                        int off = (ni * c + ch) * sp;
                        for (int p = 0; p < sp; p++)
                        {
                            dst[off + p] = (sx[off + p] - mean) * invStd * gamma + beta;
                        }
                    }
                }
            }

            if (output.DataType != GlacierDataType.Float32) WriteFloatsToTensor(dst, output);
        }
        finally
        {
            if (rentedX is not null) ArrayPool<float>.Shared.Return(rentedX);
            if (rentedS is not null) ArrayPool<float>.Shared.Return(rentedS);
            if (rentedB is not null) ArrayPool<float>.Shared.Return(rentedB);
            if (rentedOut is not null) ArrayPool<float>.Shared.Return(rentedOut);
        }
    }

    public static RuntimeTensor InstanceNormalization(
        RuntimeTensor x,
        RuntimeTensor scale,
        RuntimeTensor bias,
        float epsilon = 1e-5f)
    {
        var outT = new RuntimeTensor(x.DataType, x.Shape);
        int channels = x.Shape.Length >= 2 ? (int)x.Shape[1] : 1;
        GroupNormalizationInto(x, scale, bias, outT, channels, epsilon);
        return outT;
    }

    public static RuntimeTensor RotaryEmbedding(
        RuntimeTensor x,
        RuntimeTensor cosCache,
        RuntimeTensor sinCache,
        RuntimeTensor? positionIds = null,
        int interleaved = 0,
        int numHeads = 0,
        int rotaryEmbeddingDim = 0)
    {
        var outT = new RuntimeTensor(x.DataType, x.Shape);
        RotaryEmbeddingInto(x, cosCache, sinCache, outT, positionIds, interleaved, numHeads, rotaryEmbeddingDim);
        return outT;
    }

    internal static void RotaryEmbeddingInto(
        RuntimeTensor x,
        RuntimeTensor cosCache,
        RuntimeTensor sinCache,
        RuntimeTensor output,
        RuntimeTensor? positionIds = null,
        int interleaved = 0,
        int numHeads = 0,
        int rotaryEmbeddingDim = 0,
        ExecutionWorkspace? workspace = null)
    {
        bool is4D = x.Shape.Length == 4;
        int batch, heads, seqLen, headDim;
        if (is4D)
        {
            batch = (int)x.Shape[0];
            heads = (int)x.Shape[1];
            seqLen = (int)x.Shape[2];
            headDim = (int)x.Shape[3];
        }
        else if (x.Shape.Length == 3)
        {
            batch = (int)x.Shape[0];
            seqLen = (int)x.Shape[1];
            int hidden = (int)x.Shape[2];
            heads = numHeads > 0 ? numHeads : 1;
            headDim = hidden / heads;
        }
        else
        {
            throw new ArgumentException($"RotaryEmbedding expects 3D or 4D tensor, got rank {x.Shape.Length}.");
        }

        int rotDim = rotaryEmbeddingDim > 0 ? rotaryEmbeddingDim : headDim;
        int halfRot = rotDim / 2;
        int totalX = checked((int)x.ElementCount);
        int totalCos = checked((int)cosCache.ElementCount);
        int totalSin = checked((int)sinCache.ElementCount);

        float[]? rentedX = null, rentedCos = null, rentedSin = null, rentedOut = null;
        try
        {
            ReadOnlySpan<float> sx = GetReadFloatSpan(x, totalX, workspace, 0, ref rentedX);
            ReadOnlySpan<float> scos = GetReadFloatSpan(cosCache, totalCos, workspace, totalX, ref rentedCos);
            ReadOnlySpan<float> ssin = GetReadFloatSpan(sinCache, totalSin, workspace, totalX + totalCos, ref rentedSin);
            Span<float> dst = output.DataType == GlacierDataType.Float32
                ? output.FloatSpan
                : RentWriteFloatBuffer(totalX, workspace, totalX + totalCos + totalSin, ref rentedOut);

            int cacheStride = cosCache.Shape.Length >= 1 ? (int)cosCache.Shape[^1] : halfRot;
            bool cacheIs3D = cosCache.Shape.Length == 3;
            bool hasPosIds = positionIds is not null;
            long[]? posArr = hasPosIds ? positionIds!.AsInt64s() : null;

            for (int b = 0; b < batch; b++)
            {
                for (int s = 0; s < seqLen; s++)
                {
                    int cacheRowOffset;
                    if (cacheIs3D)
                    {
                        int cb = (int)cosCache.Shape[0] == 1 ? 0 : b;
                        int cs = (int)cosCache.Shape[1] == 1 ? 0 : s;
                        cacheRowOffset = (cb * (int)cosCache.Shape[1] + cs) * cacheStride;
                    }
                    else
                    {
                        int pos = s;
                        if (posArr is not null)
                        {
                            int posIdx = posArr.Length == seqLen ? s : (b * seqLen + s);
                            if (posIdx < posArr.Length) pos = (int)posArr[posIdx];
                        }
                        cacheRowOffset = pos * cacheStride;
                    }

                    for (int h = 0; h < heads; h++)
                    {
                        int xBase = is4D
                            ? ((b * heads + h) * seqLen + s) * headDim
                            : (b * seqLen + s) * (heads * headDim) + h * headDim;

                        if (interleaved != 0)
                        {
                            for (int i = 0; i < halfRot; i++)
                            {
                                float c = scos[cacheRowOffset + i];
                                float sn = ssin[cacheRowOffset + i];
                                float x0 = sx[xBase + 2 * i];
                                float x1 = sx[xBase + 2 * i + 1];
                                dst[xBase + 2 * i] = x0 * c - x1 * sn;
                                dst[xBase + 2 * i + 1] = x0 * sn + x1 * c;
                            }
                        }
                        else
                        {
                            for (int i = 0; i < halfRot; i++)
                            {
                                float c = scos[cacheRowOffset + i];
                                float sn = ssin[cacheRowOffset + i];
                                float x0 = sx[xBase + i];
                                float x1 = sx[xBase + i + halfRot];
                                dst[xBase + i] = x0 * c - x1 * sn;
                                dst[xBase + i + halfRot] = x0 * sn + x1 * c;
                            }
                        }

                        for (int i = rotDim; i < headDim; i++)
                        {
                            dst[xBase + i] = sx[xBase + i];
                        }
                    }
                }
            }

            if (output.DataType != GlacierDataType.Float32) WriteFloatsToTensor(dst, output);
        }
        finally
        {
            if (rentedX is not null) ArrayPool<float>.Shared.Return(rentedX);
            if (rentedCos is not null) ArrayPool<float>.Shared.Return(rentedCos);
            if (rentedSin is not null) ArrayPool<float>.Shared.Return(rentedSin);
            if (rentedOut is not null) ArrayPool<float>.Shared.Return(rentedOut);
        }
    }

    internal static void ExecuteAttention(GlacierNode node, RuntimeTensor?[] inputs, RuntimeTensor?[] outputs, ExecutionWorkspace? workspace)
    {
        var q = inputs[0]!;
        var k = inputs.Length > 1 ? inputs[1] : null;
        var v = inputs.Length > 2 ? inputs[2] : null;

        if (k is null || v is null)
        {
            throw new NotSupportedException($"{node.OpType} requires unpacked Q, K, and V inputs.");
        }

        RuntimeTensor? attnMask = null;
        RuntimeTensor? pastKey = null;
        RuntimeTensor? pastValue = null;
        RuntimeTensor? bias = null;

        if (node.OpType == GlacierOpType.Attention)
        {
            attnMask = inputs.Length > 3 ? inputs[3] : null;
            pastKey = inputs.Length > 4 ? inputs[4] : null;
            pastValue = inputs.Length > 5 ? inputs[5] : null;
        }
        else if (node.OpType == GlacierOpType.GroupQueryAttention)
        {
            pastKey = inputs.Length > 3 ? inputs[3] : null;
            pastValue = inputs.Length > 4 ? inputs[4] : null;
        }
        else // MultiHeadAttention
        {
            bias = inputs.Length > 3 ? inputs[3] : null;
            attnMask = inputs.Length > 5 ? inputs[5] : (inputs.Length > 4 ? inputs[4] : null);
            pastKey = inputs.Length > 6 ? inputs[6] : null;
            pastValue = inputs.Length > 7 ? inputs[7] : null;
        }

        bool isCausal = node.OpType == GlacierOpType.GroupQueryAttention
            ? node.GetInt("is_causal", 1) != 0
            : node.GetInt("is_causal", 0) != 0;
        float softcap = node.GetFloat("softcap", 0f);
        int qHeadsAttr = (int)node.GetInt("q_num_heads", node.GetInt("num_heads", 0));
        int kvHeadsAttr = (int)node.GetInt("kv_num_heads", node.GetInt("num_heads", 0));

        bool is4D = q.Shape.Length == 4;
        int batch, qHeads, kvHeads, qSeq, kNewSeq, headDim;
        if (is4D)
        {
            batch = (int)q.Shape[0];
            qHeads = (int)q.Shape[1];
            qSeq = (int)q.Shape[2];
            headDim = (int)q.Shape[3];
            kvHeads = (int)k.Shape[1];
            kNewSeq = (int)k.Shape[2];
        }
        else if (q.Shape.Length == 3)
        {
            batch = (int)q.Shape[0];
            qSeq = (int)q.Shape[1];
            int qHidden = (int)q.Shape[2];
            kNewSeq = (int)k.Shape[1];
            int kHidden = (int)k.Shape[2];
            qHeads = qHeadsAttr > 0 ? qHeadsAttr : (kvHeadsAttr > 0 ? kvHeadsAttr : 1);
            headDim = qHidden / qHeads;
            kvHeads = kvHeadsAttr > 0 ? kvHeadsAttr : Math.Max(1, kHidden / headDim);
        }
        else
        {
            throw new ArgumentException($"{node.OpType} expects 3D or 4D Q tensor.");
        }

        float scale = node.Attributes.ContainsKey("scale")
            ? node.GetFloat("scale", 1f / MathF.Sqrt(headDim))
            : 1f / MathF.Sqrt(headDim);

        int pastSeq = pastKey is not null ? (int)pastKey.Shape[2] : 0;
        int totalKvSeq = pastSeq + kNewSeq;
        int groupSize = Math.Max(1, qHeads / Math.Max(1, kvHeads));

        // Build/concatenate present K & V [batch, kvHeads, totalKvSeq, headDim]
        long[] kvPresentShape = [batch, kvHeads, totalKvSeq, headDim];
        RuntimeTensor presentK = outputs.Length > 1 && outputs[1] is not null
            ? outputs[1]!
            : new RuntimeTensor(q.DataType, kvPresentShape);
        RuntimeTensor presentV = outputs.Length > 2 && outputs[2] is not null
            ? outputs[2]!
            : new RuntimeTensor(q.DataType, kvPresentShape);
        if (presentK.ElementCount != batch * kvHeads * totalKvSeq * headDim)
        {
            presentK.ResetForShape(GlacierDataType.Float32, kvPresentShape);
            presentV.ResetForShape(GlacierDataType.Float32, kvPresentShape);
        }

        long[] outShape = is4D
            ? [batch, qHeads, qSeq, headDim]
            : [batch, qSeq, qHeads * headDim];
        var outT = outputs[0] ?? new RuntimeTensor(q.DataType, outShape);
        outputs[0] = outT;
        if (outputs.Length > 1) outputs[1] = presentK;
        if (outputs.Length > 2) outputs[2] = presentV;

        int qTotal = checked((int)q.ElementCount);
        int kTotal = checked((int)k.ElementCount);
        int vTotal = checked((int)v.ElementCount);
        int kvPresentTotal = checked(batch * kvHeads * totalKvSeq * headDim);

        float[] qBuf = ArrayPool<float>.Shared.Rent(qTotal);
        float[] kBuf = ArrayPool<float>.Shared.Rent(kvPresentTotal);
        float[] vBuf = ArrayPool<float>.Shared.Rent(kvPresentTotal);
        float[] outBuf = ArrayPool<float>.Shared.Rent(qTotal);
        float[]? kNewBuf = ArrayPool<float>.Shared.Rent(kTotal);
        float[]? vNewBuf = ArrayPool<float>.Shared.Rent(vTotal);
        float[]? maskBuf = attnMask is not null ? ArrayPool<float>.Shared.Rent(checked((int)attnMask.ElementCount)) : null;
        float[]? biasBuf = bias is not null ? ArrayPool<float>.Shared.Rent(checked((int)bias.ElementCount)) : null;
        float[]? pastKBuf = pastKey is not null ? ArrayPool<float>.Shared.Rent(checked((int)pastKey.ElementCount)) : null;
        float[]? pastVBuf = pastValue is not null ? ArrayPool<float>.Shared.Rent(checked((int)pastValue.ElementCount)) : null;

        // Tiled online-softmax FlashAttention scratch (O(Br * Bc + Br * D), zero O(S^2) allocation)
        const int Br = 16;
        const int Bc = 64;
        float[] tileScores = ArrayPool<float>.Shared.Rent(Br * Bc);
        float[] tileRowMax = ArrayPool<float>.Shared.Rent(Br);
        float[] tileRowSum = ArrayPool<float>.Shared.Rent(Br);
        float[] tileAcc = ArrayPool<float>.Shared.Rent(Br * headDim);

        try
        {
            q.CopyFloatsTo(qBuf);
            k.CopyFloatsTo(kNewBuf);
            v.CopyFloatsTo(vNewBuf);
            if (attnMask is not null && maskBuf is not null) attnMask.CopyFloatsTo(maskBuf);
            if (bias is not null && biasBuf is not null) bias.CopyFloatsTo(biasBuf);
            if (pastKey is not null && pastKBuf is not null) pastKey.CopyFloatsTo(pastKBuf);
            if (pastValue is not null && pastVBuf is not null) pastValue.CopyFloatsTo(pastVBuf);

            // Pack present K/V as [batch, kvHeads, totalKvSeq, headDim]
            for (int b = 0; b < batch; b++)
            {
                for (int h = 0; h < kvHeads; h++)
                {
                    int dstHeadBase = (b * kvHeads + h) * totalKvSeq * headDim;
                    if (pastKBuf is not null && pastVBuf is not null && pastSeq > 0)
                    {
                        int pastBase = (b * kvHeads + h) * pastSeq * headDim;
                        Array.Copy(pastKBuf, pastBase, kBuf, dstHeadBase, pastSeq * headDim);
                        Array.Copy(pastVBuf, pastBase, vBuf, dstHeadBase, pastSeq * headDim);
                    }
                    for (int s = 0; s < kNewSeq; s++)
                    {
                        int srcOff = k.Shape.Length == 4
                            ? ((b * kvHeads + h) * kNewSeq + s) * headDim
                            : (b * kNewSeq + s) * (kvHeads * headDim) + h * headDim;
                        int dstOff = dstHeadBase + (pastSeq + s) * headDim;
                        Array.Copy(kNewBuf, srcOff, kBuf, dstOff, headDim);
                        Array.Copy(vNewBuf, srcOff, vBuf, dstOff, headDim);
                    }
                }
            }

            for (int b = 0; b < batch; b++)
            {
                for (int qh = 0; qh < qHeads; qh++)
                {
                    int kvh = qh / groupSize;
                    int kHeadBase = (b * kvHeads + kvh) * totalKvSeq * headDim;

                    for (int qs0 = 0; qs0 < qSeq; qs0 += Br)
                    {
                        int qRows = Math.Min(Br, qSeq - qs0);
                        for (int r = 0; r < qRows; r++)
                        {
                            tileRowMax[r] = float.NegativeInfinity;
                            tileRowSum[r] = 0f;
                        }
                        Array.Clear(tileAcc, 0, qRows * headDim);

                        for (int ks0 = 0; ks0 < totalKvSeq; ks0 += Bc)
                        {
                            int kCols = Math.Min(Bc, totalKvSeq - ks0);

                            // 1. Score tile [qRows, kCols]
                            for (int r = 0; r < qRows; r++)
                            {
                                int qs = qs0 + r;
                                int qOff = is4D
                                    ? ((b * qHeads + qh) * qSeq + qs) * headDim
                                    : (b * qSeq + qs) * (qHeads * headDim) + qh * headDim;
                                int causalLimit = pastSeq + qs;

                                for (int c = 0; c < kCols; c++)
                                {
                                    int ks = ks0 + c;
                                    if (isCausal && ks > causalLimit)
                                    {
                                        tileScores[r * Bc + c] = float.NegativeInfinity;
                                        continue;
                                    }

                                    int kOff = kHeadBase + ks * headDim;
                                    float dot = SimdKernels.DotProduct(
                                        qBuf.AsSpan(qOff, headDim),
                                        kBuf.AsSpan(kOff, headDim));
                                    float sc = dot * scale;
                                    if (softcap > 0f)
                                    {
                                        sc = softcap * MathF.Tanh(sc / softcap);
                                    }
                                    if (maskBuf is not null && attnMask is not null)
                                    {
                                        sc += ReadMaskValue(attnMask, maskBuf, b, qh, qs, ks, qSeq, totalKvSeq);
                                    }
                                    tileScores[r * Bc + c] = sc;
                                }
                            }

                            // 2. Online softmax rescaling & V accumulation
                            for (int r = 0; r < qRows; r++)
                            {
                                float tileMax = float.NegativeInfinity;
                                for (int c = 0; c < kCols; c++)
                                {
                                    float sVal = tileScores[r * Bc + c];
                                    if (sVal > tileMax) tileMax = sVal;
                                }
                                if (float.IsNegativeInfinity(tileMax)) continue;

                                float prevMax = tileRowMax[r];
                                float newMax = MathF.Max(prevMax, tileMax);
                                float alpha = float.IsNegativeInfinity(prevMax) ? 0f : MathF.Exp(prevMax - newMax);

                                float tileSum = 0f;
                                for (int c = 0; c < kCols; c++)
                                {
                                    float sVal = tileScores[r * Bc + c];
                                    float p = float.IsNegativeInfinity(sVal) ? 0f : MathF.Exp(sVal - newMax);
                                    tileScores[r * Bc + c] = p;
                                    tileSum += p;
                                }

                                int accOff = r * headDim;
                                if (alpha == 0f)
                                {
                                    Array.Clear(tileAcc, accOff, headDim);
                                }
                                else if (alpha != 1f)
                                {
                                    for (int d = 0; d < headDim; d++) tileAcc[accOff + d] *= alpha;
                                }

                                for (int c = 0; c < kCols; c++)
                                {
                                    float p = tileScores[r * Bc + c];
                                    if (p == 0f) continue;
                                    int vOff = kHeadBase + (ks0 + c) * headDim;
                                    SimdKernels.ScaleAdd(tileAcc.AsSpan(accOff, headDim), vBuf.AsSpan(vOff, headDim), p);
                                }

                                tileRowSum[r] = tileRowSum[r] * alpha + tileSum;
                                tileRowMax[r] = newMax;
                            }
                        }

                        // 3. Normalize and write output rows
                        for (int r = 0; r < qRows; r++)
                        {
                            int qs = qs0 + r;
                            int outOff = is4D
                                ? ((b * qHeads + qh) * qSeq + qs) * headDim
                                : (b * qSeq + qs) * (qHeads * headDim) + qh * headDim;
                            float invSum = tileRowSum[r] > 0f ? 1f / tileRowSum[r] : 0f;
                            int accOff = r * headDim;
                            for (int d = 0; d < headDim; d++)
                            {
                                outBuf[outOff + d] = tileAcc[accOff + d] * invSum;
                            }
                        }
                    }
                }
            }

            WriteFloatsToTensor(outBuf.AsSpan(0, qTotal), outT);
            if (outputs.Length > 1 && outputs[1] is not null)
            {
                WriteFloatsToTensor(kBuf.AsSpan(0, kvPresentTotal), presentK);
            }
            if (outputs.Length > 2 && outputs[2] is not null)
            {
                WriteFloatsToTensor(vBuf.AsSpan(0, kvPresentTotal), presentV);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(qBuf);
            ArrayPool<float>.Shared.Return(kBuf);
            ArrayPool<float>.Shared.Return(vBuf);
            ArrayPool<float>.Shared.Return(outBuf);
            ArrayPool<float>.Shared.Return(kNewBuf);
            ArrayPool<float>.Shared.Return(vNewBuf);
            if (maskBuf is not null) ArrayPool<float>.Shared.Return(maskBuf);
            if (biasBuf is not null) ArrayPool<float>.Shared.Return(biasBuf);
            if (pastKBuf is not null) ArrayPool<float>.Shared.Return(pastKBuf);
            if (pastVBuf is not null) ArrayPool<float>.Shared.Return(pastVBuf);
            ArrayPool<float>.Shared.Return(tileScores);
            ArrayPool<float>.Shared.Return(tileRowMax);
            ArrayPool<float>.Shared.Return(tileRowSum);
            ArrayPool<float>.Shared.Return(tileAcc);
        }
    }

    private static float ReadMaskValue(RuntimeTensor mask, float[] maskBuf, int b, int h, int qs, int ks, int qSeq, int kSeq)
    {
        float raw;
        if (mask.Shape.Length == 4)
        {
            int mb = (int)mask.Shape[0] == 1 ? 0 : b;
            int mh = (int)mask.Shape[1] == 1 ? 0 : h;
            int mq = (int)mask.Shape[2] == 1 ? 0 : qs;
            int mk = (int)mask.Shape[3] == 1 ? 0 : ks;
            raw = maskBuf[(((mb * (int)mask.Shape[1] + mh) * (int)mask.Shape[2] + mq) * (int)mask.Shape[3]) + mk];
        }
        else if (mask.Shape.Length == 3)
        {
            int mb = (int)mask.Shape[0] == 1 ? 0 : b;
            int mq = (int)mask.Shape[1] == 1 ? 0 : qs;
            int mk = (int)mask.Shape[2] == 1 ? 0 : ks;
            raw = maskBuf[(mb * (int)mask.Shape[1] + mq) * (int)mask.Shape[2] + mk];
        }
        else if (mask.Shape.Length == 2)
        {
            int mq = (int)mask.Shape[0] == 1 ? 0 : qs;
            int mk = (int)mask.Shape[1] == 1 ? 0 : ks;
            raw = maskBuf[mq * (int)mask.Shape[1] + mk];
        }
        else
        {
            int idx = ks % maskBuf.Length;
            raw = maskBuf[idx];
        }

        if (mask.DataType == GlacierDataType.Bool)
        {
            return raw != 0f ? 0f : float.NegativeInfinity;
        }
        return raw;
    }

    internal static ReadOnlySpan<float> GetReadFloatSpan(
        RuntimeTensor t,
        int elementCount,
        ExecutionWorkspace? workspace,
        int scratchOffset,
        ref float[]? rented)
    {
        if (t.DataType == GlacierDataType.Float32)
        {
            return t.FloatData.AsSpan(0, elementCount);
        }
        if (workspace is not null)
        {
            // Keep workspace non-allocating by renting from ArrayPool when single scratch slot could collide
        }
        rented = ArrayPool<float>.Shared.Rent(elementCount);
        t.CopyFloatsTo(rented.AsSpan(0, elementCount));
        return rented.AsSpan(0, elementCount);
    }

    internal static Span<float> RentWriteFloatBuffer(int elementCount, ExecutionWorkspace? workspace, int _, ref float[]? rented)
    {
        if (workspace is not null)
        {
            return workspace.RentScratchFloats(elementCount);
        }
        rented = ArrayPool<float>.Shared.Rent(elementCount);
        return rented.AsSpan(0, elementCount);
    }

    internal static void WriteFloatsToTensor(ReadOnlySpan<float> src, RuntimeTensor dst)
    {
        int n = Math.Min(src.Length, checked((int)dst.ElementCount));
        switch (dst.DataType)
        {
            case GlacierDataType.Float32:
                src.Slice(0, n).CopyTo(dst.FloatSpan);
                break;
            case GlacierDataType.Float16:
                for (int i = 0; i < n; i++) dst.HalfData[i] = (Half)src[i];
                break;
            case GlacierDataType.BFloat16:
                for (int i = 0; i < n; i++) dst.UShortData[i] = FloatToBFloat16Bits(src[i]);
                break;
            default:
                src.Slice(0, n).CopyTo(dst.FloatSpan);
                break;
        }
    }

    internal static ushort FloatToBFloat16Bits(float v)
    {
        uint bits = BitConverter.SingleToUInt32Bits(v);
        uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
        return (ushort)((bits + rounding) >> 16);
    }
}
