using System.Runtime.CompilerServices;
using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime.Operators;

public static class RecurrentAndResizeOps
{
    public static List<RuntimeTensor> Lstm(IReadOnlyList<RuntimeTensor?> inputs, GlacierNode node)
    {
        var x = inputs[0]!;
        var w = inputs[1]!;
        var r = inputs[2]!;
        var b = inputs.Count > 3 ? inputs[3] : null;
        var initialH = inputs.Count > 5 ? inputs[5] : null;
        var initialC = inputs.Count > 6 ? inputs[6] : null;

        int layout = (int)node.GetInt("layout", 0);
        string direction = node.GetString("direction", "forward").ToLowerInvariant();
        int hiddenSize = (int)node.GetInt("hidden_size", w.Shape[1] / 4);
        float? clip = node.Attributes.ContainsKey("clip") ? node.GetFloat("clip") : null;

        int seqLen = layout == 0 ? (int)x.Shape[0] : (int)x.Shape[1];
        int batch = layout == 0 ? (int)x.Shape[1] : (int)x.Shape[0];
        int inputSize = (int)x.Shape[2];
        int numDirs = direction == "bidirectional" ? 2 : 1;

        float[] fx = x.AsFloats();
        float[] fw = w.AsFloats();
        float[] fr = r.AsFloats();
        float[]? fb = b?.AsFloats();
        float[]? fih = initialH?.AsFloats();
        float[]? fic = initialC?.AsFloats();

        var y = new RuntimeTensor(GlacierDataType.Float32,
            layout == 0 ? [seqLen, numDirs, batch, hiddenSize] : [batch, seqLen, numDirs, hiddenSize]);
        var yh = new RuntimeTensor(GlacierDataType.Float32,
            layout == 0 ? [numDirs, batch, hiddenSize] : [batch, numDirs, hiddenSize]);
        var yc = new RuntimeTensor(GlacierDataType.Float32,
            layout == 0 ? [numDirs, batch, hiddenSize] : [batch, numDirs, hiddenSize]);

        float[] hState = new float[batch * hiddenSize];
        float[] cState = new float[batch * hiddenSize];
        float[] xGates = new float[batch * 4 * hiddenSize];
        float[] rGates = new float[batch * 4 * hiddenSize];
        float[] xStep = new float[batch * inputSize];

        for (int dir = 0; dir < numDirs; dir++)
        {
            bool reverse = direction == "reverse" || (direction == "bidirectional" && dir == 1);
            int dirHOff = dir * batch * hiddenSize;

            if (fih is not null)
            {
                fih.AsSpan(dirHOff, batch * hiddenSize).CopyTo(hState);
            }
            else
            {
                Array.Clear(hState);
            }

            if (fic is not null)
            {
                fic.AsSpan(dirHOff, batch * hiddenSize).CopyTo(cState);
            }
            else
            {
                Array.Clear(cState);
            }

            ReadOnlySpan<float> wDir = fw.AsSpan(dir * 4 * hiddenSize * inputSize, 4 * hiddenSize * inputSize);
            ReadOnlySpan<float> rDir = fr.AsSpan(dir * 4 * hiddenSize * hiddenSize, 4 * hiddenSize * hiddenSize);
            ReadOnlySpan<float> bDir = fb is not null ? fb.AsSpan(dir * 8 * hiddenSize, 8 * hiddenSize) : ReadOnlySpan<float>.Empty;

            for (int step = 0; step < seqLen; step++)
            {
                int t = reverse ? (seqLen - 1 - step) : step;
                if (layout == 0)
                {
                    fx.AsSpan(t * batch * inputSize, batch * inputSize).CopyTo(xStep);
                }
                else
                {
                    for (int n = 0; n < batch; n++)
                    {
                        fx.AsSpan((n * seqLen + t) * inputSize, inputSize).CopyTo(xStep.AsSpan(n * inputSize, inputSize));
                    }
                }

                // xGates = xStep @ W_dir^T, rGates = hState @ R_dir^T
                SimdKernels.Gemm(xStep, batch, inputSize, false, wDir, 4 * hiddenSize, inputSize, true, xGates);
                SimdKernels.Gemm(hState, batch, hiddenSize, false, rDir, 4 * hiddenSize, hiddenSize, true, rGates);

                for (int n = 0; n < batch; n++)
                {
                    int gOff = n * 4 * hiddenSize;
                    int sOff = n * hiddenSize;
                    for (int h = 0; h < hiddenSize; h++)
                    {
                        float bi = bDir.IsEmpty ? 0f : bDir[0 * hiddenSize + h] + bDir[4 * hiddenSize + h];
                        float bo = bDir.IsEmpty ? 0f : bDir[1 * hiddenSize + h] + bDir[5 * hiddenSize + h];
                        float bf = bDir.IsEmpty ? 0f : bDir[2 * hiddenSize + h] + bDir[6 * hiddenSize + h];
                        float bc = bDir.IsEmpty ? 0f : bDir[3 * hiddenSize + h] + bDir[7 * hiddenSize + h];

                        float gi = xGates[gOff + 0 * hiddenSize + h] + rGates[gOff + 0 * hiddenSize + h] + bi;
                        float go = xGates[gOff + 1 * hiddenSize + h] + rGates[gOff + 1 * hiddenSize + h] + bo;
                        float gf = xGates[gOff + 2 * hiddenSize + h] + rGates[gOff + 2 * hiddenSize + h] + bf;
                        float gc = xGates[gOff + 3 * hiddenSize + h] + rGates[gOff + 3 * hiddenSize + h] + bc;

                        if (clip.HasValue)
                        {
                            float cl = clip.Value;
                            gi = Math.Clamp(gi, -cl, cl);
                            go = Math.Clamp(go, -cl, cl);
                            gf = Math.Clamp(gf, -cl, cl);
                            gc = Math.Clamp(gc, -cl, cl);
                        }

                        float it = Sigmoid(gi);
                        float ot = Sigmoid(go);
                        float ft = Sigmoid(gf);
                        float ct = MathF.Tanh(gc);

                        float newC = ft * cState[sOff + h] + it * ct;
                        float newH = ot * MathF.Tanh(newC);
                        cState[sOff + h] = newC;
                        hState[sOff + h] = newH;

                        if (layout == 0)
                        {
                            y.FloatData[((t * numDirs + dir) * batch + n) * hiddenSize + h] = newH;
                        }
                        else
                        {
                            y.FloatData[((n * seqLen + t) * numDirs + dir) * hiddenSize + h] = newH;
                        }
                    }
                }
            }

            if (layout == 0)
            {
                hState.CopyTo(yh.FloatData.AsSpan(dirHOff, batch * hiddenSize));
                cState.CopyTo(yc.FloatData.AsSpan(dirHOff, batch * hiddenSize));
            }
            else
            {
                for (int n = 0; n < batch; n++)
                {
                    hState.AsSpan(n * hiddenSize, hiddenSize).CopyTo(yh.FloatData.AsSpan((n * numDirs + dir) * hiddenSize, hiddenSize));
                    cState.AsSpan(n * hiddenSize, hiddenSize).CopyTo(yc.FloatData.AsSpan((n * numDirs + dir) * hiddenSize, hiddenSize));
                }
            }
        }

        return [y, yh, yc];
    }

    public static List<RuntimeTensor> Gru(IReadOnlyList<RuntimeTensor?> inputs, GlacierNode node)
    {
        var x = inputs[0]!;
        var w = inputs[1]!;
        var r = inputs[2]!;
        var b = inputs.Count > 3 ? inputs[3] : null;
        var initialH = inputs.Count > 5 ? inputs[5] : null;

        int layout = (int)node.GetInt("layout", 0);
        string direction = node.GetString("direction", "forward").ToLowerInvariant();
        int hiddenSize = (int)node.GetInt("hidden_size", w.Shape[1] / 3);
        bool linearBeforeReset = node.GetInt("linear_before_reset", 0) != 0;

        int seqLen = layout == 0 ? (int)x.Shape[0] : (int)x.Shape[1];
        int batch = layout == 0 ? (int)x.Shape[1] : (int)x.Shape[0];
        int inputSize = (int)x.Shape[2];
        int numDirs = direction == "bidirectional" ? 2 : 1;

        float[] fx = x.AsFloats();
        float[] fw = w.AsFloats();
        float[] fr = r.AsFloats();
        float[]? fb = b?.AsFloats();
        float[]? fih = initialH?.AsFloats();

        var y = new RuntimeTensor(GlacierDataType.Float32,
            layout == 0 ? [seqLen, numDirs, batch, hiddenSize] : [batch, seqLen, numDirs, hiddenSize]);
        var yh = new RuntimeTensor(GlacierDataType.Float32,
            layout == 0 ? [numDirs, batch, hiddenSize] : [batch, numDirs, hiddenSize]);

        float[] hState = new float[batch * hiddenSize];
        float[] nextH = new float[batch * hiddenSize];
        float[] xGates = new float[batch * 3 * hiddenSize];
        float[] rGates = new float[batch * 3 * hiddenSize];
        float[] xStep = new float[batch * inputSize];
        float[] resetH = new float[batch * hiddenSize];
        float[] rhOut = new float[batch * hiddenSize];

        for (int dir = 0; dir < numDirs; dir++)
        {
            bool reverse = direction == "reverse" || (direction == "bidirectional" && dir == 1);
            int dirHOff = dir * batch * hiddenSize;

            if (fih is not null) fih.AsSpan(dirHOff, batch * hiddenSize).CopyTo(hState);
            else Array.Clear(hState);

            ReadOnlySpan<float> wDir = fw.AsSpan(dir * 3 * hiddenSize * inputSize, 3 * hiddenSize * inputSize);
            ReadOnlySpan<float> rDir = fr.AsSpan(dir * 3 * hiddenSize * hiddenSize, 3 * hiddenSize * hiddenSize);
            ReadOnlySpan<float> bDir = fb is not null ? fb.AsSpan(dir * 6 * hiddenSize, 6 * hiddenSize) : ReadOnlySpan<float>.Empty;

            for (int step = 0; step < seqLen; step++)
            {
                int t = reverse ? (seqLen - 1 - step) : step;
                if (layout == 0)
                {
                    fx.AsSpan(t * batch * inputSize, batch * inputSize).CopyTo(xStep);
                }
                else
                {
                    for (int n = 0; n < batch; n++)
                        fx.AsSpan((n * seqLen + t) * inputSize, inputSize).CopyTo(xStep.AsSpan(n * inputSize, inputSize));
                }

                SimdKernels.Gemm(xStep, batch, inputSize, false, wDir, 3 * hiddenSize, inputSize, true, xGates);
                SimdKernels.Gemm(hState, batch, hiddenSize, false, rDir, 3 * hiddenSize, hiddenSize, true, rGates);

                // Compute z and r first
                for (int n = 0; n < batch; n++)
                {
                    int gOff = n * 3 * hiddenSize;
                    int sOff = n * hiddenSize;
                    for (int h = 0; h < hiddenSize; h++)
                    {
                        float br = bDir.IsEmpty ? 0f : bDir[1 * hiddenSize + h] + bDir[4 * hiddenSize + h];
                        float rt = Sigmoid(xGates[gOff + 1 * hiddenSize + h] + rGates[gOff + 1 * hiddenSize + h] + br);
                        resetH[sOff + h] = linearBeforeReset ? rt : rt * hState[sOff + h];
                    }
                }

                if (!linearBeforeReset)
                {
                    ReadOnlySpan<float> rhSlice = rDir.Slice(2 * hiddenSize * hiddenSize, hiddenSize * hiddenSize);
                    SimdKernels.Gemm(resetH, batch, hiddenSize, false, rhSlice, hiddenSize, hiddenSize, true, rhOut);
                }

                for (int n = 0; n < batch; n++)
                {
                    int gOff = n * 3 * hiddenSize;
                    int sOff = n * hiddenSize;
                    for (int h = 0; h < hiddenSize; h++)
                    {
                        float bz = bDir.IsEmpty ? 0f : bDir[0 * hiddenSize + h] + bDir[3 * hiddenSize + h];
                        float zt = Sigmoid(xGates[gOff + 0 * hiddenSize + h] + rGates[gOff + 0 * hiddenSize + h] + bz);

                        float wbh = bDir.IsEmpty ? 0f : bDir[2 * hiddenSize + h];
                        float rbh = bDir.IsEmpty ? 0f : bDir[5 * hiddenSize + h];

                        float hPre = linearBeforeReset
                            ? xGates[gOff + 2 * hiddenSize + h] + wbh + resetH[sOff + h] * (rGates[gOff + 2 * hiddenSize + h] + rbh)
                            : xGates[gOff + 2 * hiddenSize + h] + rhOut[sOff + h] + wbh + rbh;

                        float hTilde = MathF.Tanh(hPre);
                        float hVal = (1f - zt) * hTilde + zt * hState[sOff + h];
                        nextH[sOff + h] = hVal;

                        if (layout == 0)
                        {
                            y.FloatData[((t * numDirs + dir) * batch + n) * hiddenSize + h] = hVal;
                        }
                        else
                        {
                            y.FloatData[((n * seqLen + t) * numDirs + dir) * hiddenSize + h] = hVal;
                        }
                    }
                }
                nextH.CopyTo(hState.AsSpan());
            }

            if (layout == 0)
            {
                hState.CopyTo(yh.FloatData.AsSpan(dirHOff, batch * hiddenSize));
            }
            else
            {
                for (int n = 0; n < batch; n++)
                {
                    hState.AsSpan(n * hiddenSize, hiddenSize).CopyTo(yh.FloatData.AsSpan((n * numDirs + dir) * hiddenSize, hiddenSize));
                }
            }
        }

        return [y, yh];
    }

    public static RuntimeTensor Resize(RuntimeTensor x, RuntimeTensor? scales, RuntimeTensor? sizes, GlacierNode node)
    {
        int rank = x.Shape.Length;
        long[] outShape = new long[rank];
        float[] computedScales = new float[rank];

        if (sizes is not null && sizes.ElementCount == rank)
        {
            long[] sz = sizes.AsInt64s();
            for (int d = 0; d < rank; d++)
            {
                outShape[d] = sz[d];
                computedScales[d] = (float)sz[d] / x.Shape[d];
            }
        }
        else if (scales is not null && scales.ElementCount == rank)
        {
            float[] sc = scales.AsFloats();
            for (int d = 0; d < rank; d++)
            {
                computedScales[d] = sc[d];
                outShape[d] = (long)Math.Floor(x.Shape[d] * sc[d]);
            }
        }
        else
        {
            x.Shape.CopyTo(outShape, 0);
            Array.Fill(computedScales, 1f);
        }

        string mode = node.GetString("mode", "nearest").ToLowerInvariant();
        string coordMode = node.GetString("coordinate_transformation_mode", "half_pixel").ToLowerInvariant();

        var outT = new RuntimeTensor(GlacierDataType.Float32, outShape);
        float[] fx = x.AsFloats();
        float[] dst = outT.FloatData;

        if (rank == 4 && mode == "linear")
        {
            int batch = (int)x.Shape[0], ch = (int)x.Shape[1], inH = (int)x.Shape[2], inW = (int)x.Shape[3];
            int outH = (int)outShape[2], outW = (int)outShape[3];
            for (int n = 0; n < batch; n++)
            {
                for (int c = 0; c < ch; c++)
                {
                    int inBase = (n * ch + c) * inH * inW;
                    int outBase = (n * ch + c) * outH * outW;
                    for (int oh = 0; oh < outH; oh++)
                    {
                        float ihf = MapCoord(oh, inH, outH, computedScales[2], coordMode);
                        ihf = Math.Clamp(ihf, 0f, inH - 1);
                        int h0 = (int)MathF.Floor(ihf);
                        int h1 = Math.Min(h0 + 1, inH - 1);
                        float dh = ihf - h0;

                        for (int ow = 0; ow < outW; ow++)
                        {
                            float iwf = MapCoord(ow, inW, outW, computedScales[3], coordMode);
                            iwf = Math.Clamp(iwf, 0f, inW - 1);
                            int w0 = (int)MathF.Floor(iwf);
                            int w1 = Math.Min(w0 + 1, inW - 1);
                            float dw = iwf - w0;

                            float v00 = fx[inBase + h0 * inW + w0];
                            float v01 = fx[inBase + h0 * inW + w1];
                            float v10 = fx[inBase + h1 * inW + w0];
                            float v11 = fx[inBase + h1 * inW + w1];

                            float top = v00 + (v01 - v00) * dw;
                            float bot = v10 + (v11 - v10) * dw;
                            dst[outBase + oh * outW + ow] = top + (bot - top) * dh;
                        }
                    }
                }
            }
            return outT;
        }

        // Generic N-D nearest-neighbor resize
        long[] inStrides = new long[rank];
        long[] outStrides = new long[rank];
        long ia = 1, oa = 1;
        for (int d = rank - 1; d >= 0; d--)
        {
            inStrides[d] = ia; ia *= x.Shape[d];
            outStrides[d] = oa; oa *= outShape[d];
        }

        long total = outT.ElementCount;
        for (long flat = 0; flat < total; flat++)
        {
            long rem = flat;
            long srcIdx = 0;
            for (int d = 0; d < rank; d++)
            {
                long coord = rem / outStrides[d];
                rem %= outStrides[d];
                float mapped = MapCoord((int)coord, (int)x.Shape[d], (int)outShape[d], computedScales[d], coordMode);
                long srcCoord = Math.Clamp((long)MathF.Floor(mapped), 0, x.Shape[d] - 1);
                srcIdx += srcCoord * inStrides[d];
            }
            dst[flat] = fx[srcIdx];
        }
        return outT;
    }

    private static float MapCoord(int outCoord, int inLen, int outLen, float scale, string coordMode)
    {
        if (outLen <= 1 && coordMode == "align_corners") return 0f;
        return coordMode switch
        {
            "align_corners" => outCoord * (float)(inLen - 1) / Math.Max(1, outLen - 1),
            "asymmetric" => outCoord / scale,
            _ => (outCoord + 0.5f) / scale - 0.5f // half_pixel
        };
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Sigmoid(float x)
        => x >= 0f ? 1f / (1f + MathF.Exp(-x)) : MathF.Exp(x) / (1f + MathF.Exp(x));
}
