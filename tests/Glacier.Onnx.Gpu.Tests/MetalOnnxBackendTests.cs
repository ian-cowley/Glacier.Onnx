using Glacier.Gpu.Drivers;
using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime;
using Xunit.Abstractions;

namespace Glacier.Onnx.Gpu.Tests;

public sealed class MetalOnnxBackendTests(ITestOutputHelper output)
{
    private static (float MaxAbsErr, double CosSim, bool HasNonFinite) ComputeParity(
        ReadOnlySpan<float> expected,
        ReadOnlySpan<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        float maxAbs = 0f;
        double dot = 0.0;
        double normE = 0.0;
        double normA = 0.0;
        bool nonFinite = false;

        for (int i = 0; i < expected.Length; i++)
        {
            float e = expected[i];
            float a = actual[i];
            if (!float.IsFinite(e) || !float.IsFinite(a))
            {
                nonFinite = true;
                continue;
            }
            float diff = MathF.Abs(e - a);
            if (diff > maxAbs) maxAbs = diff;
            dot += (double)e * a;
            normE += (double)e * e;
            normA += (double)a * a;
        }

        double cosSim = (normE == 0.0 && normA == 0.0)
            ? 1.0
            : dot / (Math.Sqrt(normE) * Math.Sqrt(normA));
        return (maxAbs, cosSim, nonFinite);
    }

    private void AssertAndLogParity(string kernelName, ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, float maxAllowedAbs = 1e-3f)
    {
        var (maxAbs, cosSim, nonFinite) = ComputeParity(expected, actual);
        output.WriteLine($"[PARITY] {kernelName}: maxAbsErr={maxAbs:E6}, cosSim={cosSim:F8}, count={expected.Length}, nonFinite={nonFinite}");
        Assert.False(nonFinite, $"{kernelName} produced NaN/Inf values.");
        Assert.True(cosSim >= 0.9999, $"{kernelName} cosine similarity {cosSim:F8} < 0.9999.");
        Assert.True(maxAbs <= maxAllowedAbs, $"{kernelName} maxAbsErr {maxAbs:E6} > {maxAllowedAbs:E6}.");
    }

    [Fact]
    public void NonApple_Host_Isolates_Metal_Backend_Without_Fallback()
    {
        if (OperatingSystem.IsMacOS())
        {
            Assert.True(MetalDriver.IsAvailable());
            return;
        }

        Assert.False(MetalDriver.IsAvailable());
        Assert.Throws<PlatformNotSupportedException>(() => MetalKernelExecutor.Create());
        Assert.Throws<PlatformNotSupportedException>(() => new GlacierGpuGraphBackend(GpuBackendPreference.Metal));
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void Metal_Kernel_ElemBinary_Parity()
    {
        if (!OperatingSystem.IsMacOS())
        {
            output.WriteLine("[SKIP] Metal hardware test requires macOS Apple Silicon.");
            return;
        }

        using var exec = MetalKernelExecutor.Create();
        const int n = 1024;
        const int bLen = 16;

        float[] a = Enumerable.Range(0, n).Select(i => MathF.Sin(i * 0.07f) * 2.5f + 0.5f).ToArray();
        float[] b = Enumerable.Range(0, bLen).Select(i => (i + 1) * 0.35f).ToArray();
        float[] expected = new float[n];
        float[] actual = new float[n];

        var bufA = exec.AllocBytes(n * 4);
        var bufB = exec.AllocBytes(bLen * 4);
        var bufC = exec.AllocBytes(n * 4);
        try
        {
            exec.UploadFloats(bufA, a);
            exec.UploadFloats(bufB, b);

            float worstErr = 0f;
            double minCos = 1.0;
            for (int op = 0; op < 4; op++)
            {
                for (int i = 0; i < n; i++)
                {
                    float bv = b[i % bLen];
                    expected[i] = op switch { 0 => a[i] + bv, 1 => a[i] - bv, 2 => a[i] * bv, _ => a[i] / bv };
                }

                exec.LaunchElemBinary(bufA, bufB, bufC, n, bLen, op);
                exec.Synchronize();
                exec.DownloadFloats(bufC, actual);

                var (err, cos, nonFinite) = ComputeParity(expected, actual);
                Assert.False(nonFinite, $"onnx_elem_binary(op={op}) produced NaN/Inf.");
                worstErr = MathF.Max(worstErr, err);
                minCos = Math.Min(minCos, cos);
            }

            // Also verify scalar broadcast (bLen == 1)
            for (int i = 0; i < n; i++) expected[i] = a[i] * b[0];
            exec.LaunchElemBinary(bufA, bufB, bufC, n, 1, 2);
            exec.Synchronize();
            exec.DownloadFloats(bufC, actual);
            var (bErr, bCos, bNonFinite) = ComputeParity(expected, actual);
            Assert.False(bNonFinite);
            worstErr = MathF.Max(worstErr, bErr);
            minCos = Math.Min(minCos, bCos);

            output.WriteLine($"[PARITY] onnx_elem_binary: maxAbsErr={worstErr:E6}, cosSim={minCos:F8}");
            Assert.True(minCos >= 0.9999);
            Assert.True(worstErr <= 1e-5f);
        }
        finally
        {
            exec.FreeBuffer(bufA);
            exec.FreeBuffer(bufB);
            exec.FreeBuffer(bufC);
        }
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void Metal_Kernel_ElemUnary_Parity()
    {
        if (!OperatingSystem.IsMacOS())
        {
            output.WriteLine("[SKIP] Metal hardware test requires macOS Apple Silicon.");
            return;
        }

        using var exec = MetalKernelExecutor.Create();
        const int n = 513;
        const float alpha = 0.2f;
        float[] x = Enumerable.Range(0, n).Select(i => (i - 256) * 0.03f).ToArray();
        float[] expected = new float[n];
        float[] actual = new float[n];

        var bufX = exec.AllocBytes(n * 4);
        var bufY = exec.AllocBytes(n * 4);
        try
        {
            exec.UploadFloats(bufX, x);

            float worstErr = 0f;
            double minCos = 1.0;
            for (int act = 1; act <= 7; act++)
            {
                for (int i = 0; i < n; i++)
                {
                    float v = x[i];
                    expected[i] = act switch
                    {
                        1 => MathF.Max(v, 0f),
                        2 => Math.Clamp(v, 0f, 6f),
                        3 => v / (1f + MathF.Exp(-v)),
                        4 => 0.5f * v * (1f + SimdKernels.Erf(v * 0.7071067811865475f)),
                        5 => 1f / (1f + MathF.Exp(-v)),
                        6 => MathF.Tanh(v),
                        7 => v >= 0f ? v : v * alpha,
                        _ => v
                    };
                }

                exec.LaunchElemUnary(bufX, bufY, n, act, alpha);
                exec.Synchronize();
                exec.DownloadFloats(bufY, actual);

                var (err, cos, nonFinite) = ComputeParity(expected, actual);
                Assert.False(nonFinite, $"onnx_elem_unary(act={act}) produced NaN/Inf.");
                worstErr = MathF.Max(worstErr, err);
                minCos = Math.Min(minCos, cos);
            }

            output.WriteLine($"[PARITY] onnx_elem_unary: maxAbsErr={worstErr:E6}, cosSim={minCos:F8}");
            Assert.True(minCos >= 0.9999);
            Assert.True(worstErr <= 1e-4f);
        }
        finally
        {
            exec.FreeBuffer(bufX);
            exec.FreeBuffer(bufY);
        }
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void Metal_Kernel_Gemm_Parity()
    {
        if (!OperatingSystem.IsMacOS())
        {
            output.WriteLine("[SKIP] Metal hardware test requires macOS Apple Silicon.");
            return;
        }

        using var exec = MetalKernelExecutor.Create();
        const int m = 37, k = 53, n = 29;
        const float alpha = 1.25f, beta = 0.75f;

        float[] a = Enumerable.Range(0, m * k).Select(i => MathF.Sin(i * 0.11f) * 0.5f).ToArray();
        float[] bT = Enumerable.Range(0, n * k).Select(i => MathF.Cos(i * 0.09f) * 0.5f).ToArray();
        float[] bias = Enumerable.Range(0, n).Select(i => (i - 14) * 0.04f).ToArray();
        float[] expected = new float[m * n];
        float[] actual = new float[m * n];

        for (int r = 0; r < m; r++)
        {
            for (int c = 0; c < n; c++)
            {
                double sum = 0.0;
                for (int kk = 0; kk < k; kk++)
                {
                    sum += (double)a[r * k + kk] * bT[c * k + kk];
                }
                float v = alpha * (float)sum + beta * bias[c];
                expected[r * n + c] = 0.5f * v * (1f + SimdKernels.Erf(v * 0.7071067811865475f));
            }
        }

        var bufA = exec.AllocBytes(a.Length * 4);
        var bufB = exec.AllocBytes(bT.Length * 4);
        var bufBias = exec.AllocBytes(bias.Length * 4);
        var bufC = exec.AllocBytes(expected.Length * 4);
        try
        {
            exec.UploadFloats(bufA, a);
            exec.UploadFloats(bufB, bT);
            exec.UploadFloats(bufBias, bias);
            exec.LaunchGemm(bufA, bufB, bufBias, bufC, m, k, n, transA: 0, transB: 1, alpha, beta, n, act: 4);
            exec.Synchronize();
            exec.DownloadFloats(bufC, actual);

            AssertAndLogParity("onnx_gemm", expected, actual, maxAllowedAbs: 1e-4f);
        }
        finally
        {
            exec.FreeBuffer(bufA);
            exec.FreeBuffer(bufB);
            exec.FreeBuffer(bufBias);
            exec.FreeBuffer(bufC);
        }
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void Metal_Kernel_Conv2D_Parity()
    {
        if (!OperatingSystem.IsMacOS())
        {
            output.WriteLine("[SKIP] Metal hardware test requires macOS Apple Silicon.");
            return;
        }

        using var exec = MetalKernelExecutor.Create();
        const int batch = 2, inC = 6, inH = 11, inW = 13;
        const int outC = 8, kH = 3, kW = 3, sH = 1, sW = 2, pT = 1, pL = 1, dH = 1, dW = 1, groups = 2;
        const int outH = (inH + 2 * pT - dH * (kH - 1) - 1) / sH + 1;
        const int outW = (inW + 2 * pL - dW * (kW - 1) - 1) / sW + 1;
        const int inCPerG = inC / groups;
        const int outCPerG = outC / groups;

        float[] x = Enumerable.Range(0, batch * inC * inH * inW).Select(i => MathF.Sin(i * 0.13f)).ToArray();
        float[] w = Enumerable.Range(0, outC * inCPerG * kH * kW).Select(i => MathF.Cos(i * 0.19f) * 0.3f).ToArray();
        float[] bias = Enumerable.Range(0, outC).Select(i => (i - 3.5f) * 0.1f).ToArray();
        float[] expected = new float[batch * outC * outH * outW];
        float[] actual = new float[expected.Length];

        for (int ni = 0; ni < batch; ni++)
        {
            for (int oc = 0; oc < outC; oc++)
            {
                int g = oc / outCPerG;
                int inCStart = g * inCPerG;
                for (int oh = 0; oh < outH; oh++)
                {
                    for (int ow = 0; ow < outW; ow++)
                    {
                        float sum = bias[oc];
                        for (int ic = 0; ic < inCPerG; ic++)
                        {
                            int cIdx = inCStart + ic;
                            for (int kh = 0; kh < kH; kh++)
                            {
                                int ih = oh * sH - pT + kh * dH;
                                if ((uint)ih >= inH) continue;
                                for (int kw = 0; kw < kW; kw++)
                                {
                                    int iw = ow * sW - pL + kw * dW;
                                    if ((uint)iw >= inW) continue;
                                    sum += x[((ni * inC + cIdx) * inH + ih) * inW + iw]
                                         * w[((oc * inCPerG + ic) * kH + kh) * kW + kw];
                                }
                            }
                        }
                        expected[((ni * outC + oc) * outH + oh) * outW + ow] = sum / (1f + MathF.Exp(-sum)); // Silu (act=3)
                    }
                }
            }
        }

        var bufX = exec.AllocBytes(x.Length * 4);
        var bufW = exec.AllocBytes(w.Length * 4);
        var bufB = exec.AllocBytes(bias.Length * 4);
        var bufY = exec.AllocBytes(expected.Length * 4);
        try
        {
            exec.UploadFloats(bufX, x);
            exec.UploadFloats(bufW, w);
            exec.UploadFloats(bufB, bias);
            exec.LaunchConv2D(bufX, bufW, bufB, bufY, batch, inC, inH, inW, outC, kH, kW, outH, outW, sH, sW, pT, pL, dH, dW, groups, hasBias: 1, act: 3);
            exec.Synchronize();
            exec.DownloadFloats(bufY, actual);

            AssertAndLogParity("onnx_conv2d", expected, actual, maxAllowedAbs: 1e-4f);
        }
        finally
        {
            exec.FreeBuffer(bufX);
            exec.FreeBuffer(bufW);
            exec.FreeBuffer(bufB);
            exec.FreeBuffer(bufY);
        }
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void Metal_Kernel_RmsNorm_Parity()
    {
        if (!OperatingSystem.IsMacOS())
        {
            output.WriteLine("[SKIP] Metal hardware test requires macOS Apple Silicon.");
            return;
        }

        using var exec = MetalKernelExecutor.Create();
        const int outer = 5;
        const int normSize = 576; // > 256 to exercise multi-stride loop + simd_sum reduction
        const float eps = 1e-5f;

        float[] x = Enumerable.Range(0, outer * normSize).Select(i => MathF.Sin(i * 0.05f) * 1.7f).ToArray();
        float[] scale = Enumerable.Range(0, normSize).Select(i => 0.5f + (i % 13) * 0.1f).ToArray();
        float[] expected = new float[outer * normSize];
        float[] actual = new float[outer * normSize];

        for (int r = 0; r < outer; r++)
        {
            double ss = 0.0;
            for (int i = 0; i < normSize; i++)
            {
                double v = x[r * normSize + i];
                ss += v * v;
            }
            float invRms = 1f / MathF.Sqrt((float)(ss / normSize) + eps);
            for (int i = 0; i < normSize; i++)
            {
                expected[r * normSize + i] = x[r * normSize + i] * invRms * scale[i];
            }
        }

        var bufX = exec.AllocBytes(x.Length * 4);
        var bufS = exec.AllocBytes(scale.Length * 4);
        var bufY = exec.AllocBytes(expected.Length * 4);
        try
        {
            exec.UploadFloats(bufX, x);
            exec.UploadFloats(bufS, scale);
            exec.LaunchRmsNorm(bufX, bufS, bufY, outer, normSize, normSize, eps);
            exec.Synchronize();
            exec.DownloadFloats(bufY, actual);

            AssertAndLogParity("onnx_rmsnorm", expected, actual, maxAllowedAbs: 1e-4f);
        }
        finally
        {
            exec.FreeBuffer(bufX);
            exec.FreeBuffer(bufS);
            exec.FreeBuffer(bufY);
        }
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void Metal_Kernel_AttentionSdpa_Parity()
    {
        RunAttentionSdpaParityTest("onnx_attention_sdpa", batch: 2, qHeads: 4, kvHeads: 2, qSeq: 12, kSeq: 12, headDim: 128);
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void Metal_Kernel_AttentionSdpa_HeadDim320_Parity()
    {
        // headDim=320 > 256 exercises multi-stride Q*K dot reduction and multi-chunk V accumulation with zero truncation.
        RunAttentionSdpaParityTest("onnx_attention_sdpa_hd320", batch: 1, qHeads: 2, kvHeads: 1, qSeq: 6, kSeq: 6, headDim: 320);
    }

    private void RunAttentionSdpaParityTest(string label, int batch, int qHeads, int kvHeads, int qSeq, int kSeq, int headDim)
    {
        if (!OperatingSystem.IsMacOS())
        {
            output.WriteLine("[SKIP] Metal hardware test requires macOS Apple Silicon.");
            return;
        }

        using var exec = MetalKernelExecutor.Create();
        float scale = 1f / MathF.Sqrt(headDim);

        float[] q = Enumerable.Range(0, batch * qHeads * qSeq * headDim).Select(i => MathF.Sin(i * 0.031f)).ToArray();
        float[] k = Enumerable.Range(0, batch * kvHeads * kSeq * headDim).Select(i => MathF.Cos(i * 0.029f)).ToArray();
        float[] v = Enumerable.Range(0, batch * kvHeads * kSeq * headDim).Select(i => ((i * 7 % 19) - 9) * 0.1f).ToArray();
        float[] expected = new float[q.Length];
        float[] actual = new float[q.Length];

        int groupSize = qHeads / kvHeads;
        for (int b = 0; b < batch; b++)
        {
            for (int qh = 0; qh < qHeads; qh++)
            {
                int kvh = qh / groupSize;
                for (int qs = 0; qs < qSeq; qs++)
                {
                    int qOff = ((b * qHeads + qh) * qSeq + qs) * headDim;
                    int kvBase = (b * kvHeads + kvh) * kSeq * headDim;
                    int limit = qs + 1;
                    float[] scores = new float[limit];
                    float maxS = float.NegativeInfinity;
                    for (int ks = 0; ks < limit; ks++)
                    {
                        double dot = 0.0;
                        int kOff = kvBase + ks * headDim;
                        for (int d = 0; d < headDim; d++) dot += (double)q[qOff + d] * k[kOff + d];
                        float s = (float)dot * scale;
                        scores[ks] = s;
                        if (s > maxS) maxS = s;
                    }
                    double sumE = 0.0;
                    for (int ks = 0; ks < limit; ks++)
                    {
                        scores[ks] = MathF.Exp(scores[ks] - maxS);
                        sumE += scores[ks];
                    }
                    for (int d = 0; d < headDim; d++)
                    {
                        double acc = 0.0;
                        for (int ks = 0; ks < limit; ks++)
                        {
                            acc += (scores[ks] / sumE) * v[kvBase + ks * headDim + d];
                        }
                        expected[qOff + d] = (float)acc;
                    }
                }
            }
        }

        var bufQ = exec.AllocBytes(q.Length * 4);
        var bufK = exec.AllocBytes(k.Length * 4);
        var bufV = exec.AllocBytes(v.Length * 4);
        var bufO = exec.AllocBytes(expected.Length * 4);
        try
        {
            exec.UploadFloats(bufQ, q);
            exec.UploadFloats(bufK, k);
            exec.UploadFloats(bufV, v);
            exec.LaunchAttentionSdpa(bufQ, bufK, bufV, bufO, batch, qHeads, kvHeads, qSeq, kSeq, headDim, scale, isCausal: 1);
            exec.Synchronize();
            exec.DownloadFloats(bufO, actual);

            AssertAndLogParity(label, expected, actual, maxAllowedAbs: 1e-4f);
        }
        finally
        {
            exec.FreeBuffer(bufQ);
            exec.FreeBuffer(bufK);
            exec.FreeBuffer(bufV);
            exec.FreeBuffer(bufO);
        }
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void Metal_Kernel_MatMul4Bit_Parity()
    {
        if (!OperatingSystem.IsMacOS())
        {
            output.WriteLine("[SKIP] Metal hardware test requires macOS Apple Silicon.");
            return;
        }

        using var exec = MetalKernelExecutor.Create();
        const int m = 4, k = 135, n = 33, blockSize = 32; // odd K tail + non-multiple N
        int blocksPerCol = (k + blockSize - 1) / blockSize;
        int blobBytes = (blockSize * 4 + 7) / 8;

        float[] a = Enumerable.Range(0, m * k).Select(i => ((i * 5 % 17) - 8) * 0.125f).ToArray();
        byte[] bPacked = Enumerable.Range(0, n * blocksPerCol * blobBytes).Select(i => (byte)((i * 73 + 19) & 0xFF)).ToArray();
        float[] scales = Enumerable.Range(0, n * blocksPerCol).Select(i => 0.05f + (i % 11) * 0.03f).ToArray();
        float[] expected = new float[m * n];
        float[] actual = new float[m * n];

        for (int mi = 0; mi < m; mi++)
        {
            for (int ni = 0; ni < n; ni++)
            {
                float acc = 0f;
                for (int bi = 0; bi < blocksPerCol; bi++)
                {
                    int kStart = bi * blockSize;
                    int kEnd = Math.Min(k, kStart + blockSize);
                    float sc = scales[ni * blocksPerCol + bi];
                    int blobOff = (ni * blocksPerCol + bi) * blobBytes;
                    for (int ki = kStart; ki < kEnd; ki++)
                    {
                        int inBlock = ki - kStart;
                        byte packed = bPacked[blobOff + (inBlock >> 1)];
                        int nib = (inBlock & 1) == 0 ? (packed & 0x0F) : ((packed >> 4) & 0x0F);
                        acc += a[mi * k + ki] * (nib - 8) * sc;
                    }
                }
                expected[mi * n + ni] = acc;
            }
        }

        var bufA = exec.AllocBytes(a.Length * 4);
        var bufB = exec.AllocBytes(bPacked.Length);
        var bufS = exec.AllocBytes(scales.Length * 4);
        var bufC = exec.AllocBytes(expected.Length * 4);
        try
        {
            exec.UploadFloats(bufA, a);
            exec.UploadBytes(bufB, bPacked);
            exec.UploadFloats(bufS, scales);
            exec.LaunchMatMul4Bit(bufA, bufB, bufS, bufC, m, k, n, blockSize, blocksPerCol, blobBytes);
            exec.Synchronize();
            exec.DownloadFloats(bufC, actual);

            AssertAndLogParity("onnx_matmul_4bit", expected, actual, maxAllowedAbs: 1e-4f);
        }
        finally
        {
            exec.FreeBuffer(bufA);
            exec.FreeBuffer(bufB);
            exec.FreeBuffer(bufS);
            exec.FreeBuffer(bufC);
        }
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void Metal_EndToEnd_GraphBackend_Subgraph_Parity_And_AutoSelection()
    {
        if (!OperatingSystem.IsMacOS())
        {
            output.WriteLine("[SKIP] Metal hardware test requires macOS Apple Silicon.");
            return;
        }

        using var autoBackend = new GlacierGpuGraphBackend(GpuBackendPreference.Auto);
        Assert.Equal(GpuBackendDeviceKind.AppleMetal, autoBackend.DeviceKind);
        output.WriteLine($"[DEVICE] Auto selected: {autoBackend.Name} (Kind={autoBackend.DeviceKind}, Device={autoBackend.DeviceName})");

        using var backend = new GlacierGpuGraphBackend(GpuBackendPreference.Metal);
        Assert.Equal(GpuBackendDeviceKind.AppleMetal, backend.DeviceKind);
        Assert.True(backend.IsHardwareAvailable);

        // 1. Conv2D + Relu + Flatten + Gemm + Gelu + Gemm + Softmax
        var convMlp = BuildConvPlusMlpGraph();
        using var cpuConv = GraphSession.Compile(convMlp);
        using var gpuConv = GraphSession.Compile(convMlp, backend);
        Assert.True(gpuConv.CompiledSubgraphCount >= 1);
        float[] xConv = Enumerable.Range(0, 1 * 2 * 6 * 6).Select(i => ((i * 7 % 19) - 9) * 0.1f).ToArray();
        float[] expConv = cpuConv.Run(new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats(xConv, 1, 2, 6, 6) })["logits"].AsFloats();
        float[] actConv = gpuConv.Run(new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats(xConv, 1, 2, 6, 6) })["logits"].AsFloats();
        AssertAndLogParity("subgraph_e2e_conv_mlp", expConv, actConv, maxAllowedAbs: 1e-3f);

        // 2. RMSNorm
        var rms = new GlacierGraph { Name = "rmsnorm_metal_test" };
        rms.Inputs.Add(new GlacierValueInfo { Name = "x", DataType = GlacierDataType.Float32, Shape = [2, 8] });
        rms.Initializers["scale"] = GlacierTensor.FromFloats("scale", [0.5f, 1.0f, 1.5f, 2.0f, 0.75f, 1.25f, 0.9f, 1.1f], 8);
        var rmsNode = new GlacierNode { Name = "rms", OpType = GlacierOpType.RMSNormalization };
        rmsNode.Inputs.AddRange(["x", "scale"]);
        rmsNode.Outputs.Add("y");
        rmsNode.Attributes["epsilon"] = GlacierAttribute.Float(1e-5f);
        rms.Nodes.Add(rmsNode);
        rms.Outputs.Add(new GlacierValueInfo { Name = "y", DataType = GlacierDataType.Float32, Shape = [2, 8] });
        using var cpuRms = GraphSession.Compile(rms);
        using var gpuRms = GraphSession.Compile(rms, backend);
        Assert.Equal(1, gpuRms.CompiledSubgraphCount);
        float[] xRms = Enumerable.Range(0, 16).Select(i => (i - 7.5f) * 0.3f).ToArray();
        AssertAndLogParity(
            "subgraph_e2e_rmsnorm",
            cpuRms.Run(new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats(xRms, 2, 8) })["y"].AsFloats(),
            gpuRms.Run(new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats(xRms, 2, 8) })["y"].AsFloats(),
            maxAllowedAbs: 1e-4f);

        // 3. GroupQueryAttention
        var attn = new GlacierGraph { Name = "sdpa_metal_test" };
        attn.Inputs.Add(new GlacierValueInfo { Name = "q", DataType = GlacierDataType.Float32, Shape = [1, 4, 4, 8] });
        attn.Inputs.Add(new GlacierValueInfo { Name = "k", DataType = GlacierDataType.Float32, Shape = [1, 2, 4, 8] });
        attn.Inputs.Add(new GlacierValueInfo { Name = "v", DataType = GlacierDataType.Float32, Shape = [1, 2, 4, 8] });
        var attnNode = new GlacierNode { Name = "attn", OpType = GlacierOpType.GroupQueryAttention };
        attnNode.Inputs.AddRange(["q", "k", "v"]);
        attnNode.Outputs.Add("out");
        attnNode.Attributes["is_causal"] = GlacierAttribute.Int(1);
        attn.Nodes.Add(attnNode);
        attn.Outputs.Add(new GlacierValueInfo { Name = "out", DataType = GlacierDataType.Float32, Shape = [1, 4, 4, 8] });
        using var cpuAttn = GraphSession.Compile(attn);
        using var gpuAttn = GraphSession.Compile(attn, backend);
        Assert.Equal(1, gpuAttn.CompiledSubgraphCount);
        float[] q = Enumerable.Range(0, 128).Select(i => MathF.Sin(i * 0.13f)).ToArray();
        float[] k = Enumerable.Range(0, 64).Select(i => MathF.Cos(i * 0.17f)).ToArray();
        float[] v = Enumerable.Range(0, 64).Select(i => ((i % 11) - 5) * 0.2f).ToArray();
        var attnIn = new Dictionary<string, RuntimeTensor>
        {
            ["q"] = RuntimeTensor.FromFloats(q, 1, 4, 4, 8),
            ["k"] = RuntimeTensor.FromFloats(k, 1, 2, 4, 8),
            ["v"] = RuntimeTensor.FromFloats(v, 1, 2, 4, 8)
        };
        AssertAndLogParity(
            "subgraph_e2e_sdpa",
            cpuAttn.Run(attnIn)["out"].AsFloats(),
            gpuAttn.Run(attnIn)["out"].AsFloats(),
            maxAllowedAbs: 1e-4f);

        // 4. MatMulNBits (4-bit)
        byte[] packedB = Enumerable.Range(0, 4 * 2 * 8).Select(i => (byte)((i * 37) & 0xFF)).ToArray();
        float[] scales = [0.25f, 0.5f, 0.125f, 0.3f, 0.4f, 0.2f, 0.35f, 0.15f];
        var mm4 = new GlacierGraph { Name = "matmul4_metal_test" };
        mm4.Inputs.Add(new GlacierValueInfo { Name = "a", DataType = GlacierDataType.Float32, Shape = [2, 32] });
        mm4.Initializers["b"] = new GlacierTensor { Name = "b", DataType = GlacierDataType.UInt8, Shape = [4, 2, 8], RawData = packedB };
        mm4.Initializers["s"] = GlacierTensor.FromFloats("s", scales, 4, 2);
        var mm4Node = new GlacierNode { Name = "mm4", OpType = GlacierOpType.MatMulNBits };
        mm4Node.Inputs.AddRange(["a", "b", "s"]);
        mm4Node.Outputs.Add("c");
        mm4Node.Attributes["K"] = GlacierAttribute.Int(32);
        mm4Node.Attributes["N"] = GlacierAttribute.Int(4);
        mm4Node.Attributes["bits"] = GlacierAttribute.Int(4);
        mm4Node.Attributes["block_size"] = GlacierAttribute.Int(16);
        mm4.Nodes.Add(mm4Node);
        mm4.Outputs.Add(new GlacierValueInfo { Name = "c", DataType = GlacierDataType.Float32, Shape = [2, 4] });
        using var cpu4 = GraphSession.Compile(mm4);
        using var gpu4 = GraphSession.Compile(mm4, backend);
        Assert.Equal(1, gpu4.CompiledSubgraphCount);
        float[] a4 = Enumerable.Range(0, 64).Select(i => ((i % 9) - 4) * 0.25f).ToArray();
        AssertAndLogParity(
            "subgraph_e2e_matmul4bit",
            cpu4.Run(new Dictionary<string, RuntimeTensor> { ["a"] = RuntimeTensor.FromFloats(a4, 2, 32) })["c"].AsFloats(),
            gpu4.Run(new Dictionary<string, RuntimeTensor> { ["a"] = RuntimeTensor.FromFloats(a4, 2, 32) })["c"].AsFloats(),
            maxAllowedAbs: 1e-4f);
    }

    private static GlacierGraph BuildConvPlusMlpGraph()
    {
        var g = new GlacierGraph { Name = "metal_conv_mlp_hybrid" };
        g.Inputs.Add(new GlacierValueInfo { Name = "x", DataType = GlacierDataType.Float32, Shape = [1, 2, 6, 6] });

        float[] wConv = Enumerable.Range(0, 4 * 2 * 3 * 3).Select(i => ((i % 7) - 3) * 0.1f).ToArray();
        float[] bConv = [0.1f, -0.2f, 0.05f, 0.25f];
        g.Initializers["wc"] = GlacierTensor.FromFloats("wc", wConv, 4, 2, 3, 3);
        g.Initializers["bc"] = GlacierTensor.FromFloats("bc", bConv, 4);

        var conv = new GlacierNode { Name = "conv", OpType = GlacierOpType.Conv };
        conv.Inputs.AddRange(["x", "wc", "bc"]);
        conv.Outputs.Add("c1");
        conv.Attributes["strides"] = GlacierAttribute.Ints(1, 1);
        conv.Attributes["pads"] = GlacierAttribute.Ints(1, 1, 1, 1);
        g.Nodes.Add(conv);

        var relu = new GlacierNode { Name = "r1", OpType = GlacierOpType.Relu };
        relu.Inputs.Add("c1");
        relu.Outputs.Add("a1");
        g.Nodes.Add(relu);

        var flat = new GlacierNode { Name = "flat", OpType = GlacierOpType.Flatten };
        flat.Inputs.Add("a1");
        flat.Outputs.Add("f1");
        flat.Attributes["axis"] = GlacierAttribute.Int(1);
        g.Nodes.Add(flat);

        float[] w1 = Enumerable.Range(0, 144 * 8).Select(i => ((i % 11) - 5) * 0.04f).ToArray();
        float[] b1 = Enumerable.Range(0, 8).Select(i => i * 0.05f).ToArray();
        float[] w2 = Enumerable.Range(0, 8 * 4).Select(i => ((i % 5) - 2) * 0.15f).ToArray();
        float[] b2 = [0.0f, 0.1f, -0.1f, 0.2f];
        g.Initializers["w1"] = GlacierTensor.FromFloats("w1", w1, 144, 8);
        g.Initializers["b1"] = GlacierTensor.FromFloats("b1", b1, 8);
        g.Initializers["w2"] = GlacierTensor.FromFloats("w2", w2, 8, 4);
        g.Initializers["b2"] = GlacierTensor.FromFloats("b2", b2, 4);

        var gemm1 = new GlacierNode { Name = "g1", OpType = GlacierOpType.Gemm };
        gemm1.Inputs.AddRange(["f1", "w1", "b1"]);
        gemm1.Outputs.Add("h1");
        g.Nodes.Add(gemm1);

        var gelu = new GlacierNode { Name = "gelu", OpType = GlacierOpType.Gelu };
        gelu.Inputs.Add("h1");
        gelu.Outputs.Add("h1a");
        g.Nodes.Add(gelu);

        var gemm2 = new GlacierNode { Name = "g2", OpType = GlacierOpType.Gemm };
        gemm2.Inputs.AddRange(["h1a", "w2", "b2"]);
        gemm2.Outputs.Add("pre_logits");
        g.Nodes.Add(gemm2);

        var sm = new GlacierNode { Name = "sm", OpType = GlacierOpType.Softmax };
        sm.Inputs.Add("pre_logits");
        sm.Outputs.Add("logits");
        sm.Attributes["axis"] = GlacierAttribute.Int(1);
        g.Nodes.Add(sm);

        g.Outputs.Add(new GlacierValueInfo { Name = "logits", DataType = GlacierDataType.Float32, Shape = [1, 4] });
        return g;
    }
}
