using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime;
using Xunit.Abstractions;

namespace Glacier.Onnx.Gpu.Tests;

public sealed class GpuBackendParityTests(ITestOutputHelper output)
{
    public static IEnumerable<object[]> HardwarePreferences()
    {
        yield return [GpuBackendPreference.Cuda];
        yield return [GpuBackendPreference.Hip];
        yield return [GpuBackendPreference.Vulkan];
        if (OperatingSystem.IsWindows())
        {
            yield return [GpuBackendPreference.DirectMl];
        }
    }

    private static GlacierGpuGraphBackend? TryCreateBackend(GpuBackendPreference preference, ITestOutputHelper output)
    {
        try
        {
            return new GlacierGpuGraphBackend(preference);
        }
        catch (Exception ex) when (ex is PlatformNotSupportedException or NotSupportedException or DllNotFoundException or EntryPointNotFoundException or InvalidOperationException)
        {
            output.WriteLine($"[SKIP] Backend {preference} is unavailable on this host: {ex.Message}");
            return null;
        }
    }

    private static string? FindExecutableOnPath(params string[] names)
    {
        string? pathEnv = Environment.GetEnvironmentVariable("PATH");
        if (string.IsNullOrEmpty(pathEnv)) return null;
        foreach (string dir in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            foreach (string name in names)
            {
                string candidate = Path.Combine(dir, name);
                if (File.Exists(candidate)) return candidate;
            }
        }
        return null;
    }

    [Theory]
    [MemberData(nameof(HardwarePreferences))]
    public void Mlp_And_Conv2D_Subgraph_Parity_Across_All_Real_Gpus(GpuBackendPreference preference)
    {
        using var backend = TryCreateBackend(preference, output);
        if (backend is null) return;
        output.WriteLine($"Running Conv+MLP parity on: {backend.Name} (Device: {backend.DeviceName}, Kind: {backend.DeviceKind})");
        Assert.True(backend.IsHardwareAvailable);
        Assert.False(string.IsNullOrWhiteSpace(backend.DeviceName));
        Assert.DoesNotContain("Basic Render", backend.DeviceName, StringComparison.OrdinalIgnoreCase);

        var g = BuildConvPlusMlpGraph();
        using var cpuSession = GraphSession.Compile(g);
        using var gpuSession = GraphSession.Compile(g, backend);

        Assert.True(gpuSession.CompiledSubgraphCount >= 1, "Expected at least 1 offloaded device-resident GPU subgraph.");

        float[] input = Enumerable.Range(0, 1 * 2 * 6 * 6).Select(i => ((i * 7 % 19) - 9) * 0.1f).ToArray();
        var cpuOut = cpuSession.Run(new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats(input, 1, 2, 6, 6) });
        var gpuOut = gpuSession.Run(new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats(input, 1, 2, 6, 6) });

        float[] expected = cpuOut["logits"].AsFloats();
        float[] actual = gpuOut["logits"].AsFloats();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(MathF.Abs(expected[i] - actual[i]) < 1e-2f,
                $"Mismatch at index {i} on {preference}: expected {expected[i]}, got {actual[i]}");
        }
    }

    [Theory]
    [MemberData(nameof(HardwarePreferences))]
    public void RmsNorm_Parity_Across_Real_Gpus(GpuBackendPreference preference)
    {
        using var backend = TryCreateBackend(preference, output);
        if (backend is null) return;
        output.WriteLine($"Running RMSNorm parity on: {backend.Name}");

        var g = new GlacierGraph { Name = "rmsnorm_gpu_test" };
        g.Inputs.Add(new GlacierValueInfo { Name = "x", DataType = GlacierDataType.Float32, Shape = [2, 8] });
        g.Initializers["scale"] = GlacierTensor.FromFloats("scale", [0.5f, 1.0f, 1.5f, 2.0f, 0.75f, 1.25f, 0.9f, 1.1f], 8);
        var n = new GlacierNode { Name = "rms", OpType = GlacierOpType.RMSNormalization };
        n.Inputs.AddRange(["x", "scale"]);
        n.Outputs.Add("y");
        n.Attributes["epsilon"] = GlacierAttribute.Float(1e-5f);
        g.Nodes.Add(n);
        g.Outputs.Add(new GlacierValueInfo { Name = "y", DataType = GlacierDataType.Float32, Shape = [2, 8] });

        using var cpu = GraphSession.Compile(g);
        using var gpu = GraphSession.Compile(g, backend);
        Assert.Equal(1, gpu.CompiledSubgraphCount);

        float[] xData = Enumerable.Range(0, 16).Select(i => (i - 7.5f) * 0.3f).ToArray();
        float[] expected = cpu.Run(new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats(xData, 2, 8) })["y"].AsFloats();
        float[] actual = gpu.Run(new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats(xData, 2, 8) })["y"].AsFloats();

        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(MathF.Abs(expected[i] - actual[i]) < 1e-3f,
                $"RMSNorm mismatch at {i} on {preference}: {expected[i]} vs {actual[i]}");
        }
    }

    public static IEnumerable<object[]> ProgrammablePreferences()
    {
        yield return [GpuBackendPreference.Cuda];
        yield return [GpuBackendPreference.Hip];
        if (OperatingSystem.IsWindows())
        {
            yield return [GpuBackendPreference.DirectMl];
        }
    }

    [Theory]
    [MemberData(nameof(ProgrammablePreferences))]
    public void Attention_Sdpa_And_MatMul4Bit_Parity_On_Cuda_Hip_DirectMl(GpuBackendPreference preference)
    {
        using var backend = TryCreateBackend(preference, output);
        if (backend is null) return;
        output.WriteLine($"Running Attention+MatMulNBits parity on: {backend.Name}");

        var attnGraph = new GlacierGraph { Name = "sdpa_gpu_test" };
        attnGraph.Inputs.Add(new GlacierValueInfo { Name = "q", DataType = GlacierDataType.Float32, Shape = [1, 4, 4, 8] });
        attnGraph.Inputs.Add(new GlacierValueInfo { Name = "k", DataType = GlacierDataType.Float32, Shape = [1, 2, 4, 8] });
        attnGraph.Inputs.Add(new GlacierValueInfo { Name = "v", DataType = GlacierDataType.Float32, Shape = [1, 2, 4, 8] });
        var attn = new GlacierNode { Name = "attn", OpType = GlacierOpType.GroupQueryAttention };
        attn.Inputs.AddRange(["q", "k", "v"]);
        attn.Outputs.Add("out");
        attn.Attributes["is_causal"] = GlacierAttribute.Int(1);
        attnGraph.Nodes.Add(attn);
        attnGraph.Outputs.Add(new GlacierValueInfo { Name = "out", DataType = GlacierDataType.Float32, Shape = [1, 4, 4, 8] });

        using var cpuAttn = GraphSession.Compile(attnGraph);
        using var gpuAttn = GraphSession.Compile(attnGraph, backend);
        Assert.Equal(1, gpuAttn.CompiledSubgraphCount);

        float[] q = Enumerable.Range(0, 128).Select(i => MathF.Sin(i * 0.13f)).ToArray();
        float[] k = Enumerable.Range(0, 64).Select(i => MathF.Cos(i * 0.17f)).ToArray();
        float[] v = Enumerable.Range(0, 64).Select(i => ((i % 11) - 5) * 0.2f).ToArray();
        var cpuRes = cpuAttn.Run(new Dictionary<string, RuntimeTensor>
        {
            ["q"] = RuntimeTensor.FromFloats(q, 1, 4, 4, 8),
            ["k"] = RuntimeTensor.FromFloats(k, 1, 2, 4, 8),
            ["v"] = RuntimeTensor.FromFloats(v, 1, 2, 4, 8)
        })["out"].AsFloats();
        var gpuRes = gpuAttn.Run(new Dictionary<string, RuntimeTensor>
        {
            ["q"] = RuntimeTensor.FromFloats(q, 1, 4, 4, 8),
            ["k"] = RuntimeTensor.FromFloats(k, 1, 2, 4, 8),
            ["v"] = RuntimeTensor.FromFloats(v, 1, 2, 4, 8)
        })["out"].AsFloats();

        for (int i = 0; i < cpuRes.Length; i++)
        {
            Assert.True(MathF.Abs(cpuRes[i] - gpuRes[i]) < 1e-3f,
                $"SDPA mismatch at {i} on {preference}: {cpuRes[i]} vs {gpuRes[i]}");
        }

        // 4-bit blockwise MatMulNBits parity (M=2, K=32, N=4, block_size=16 -> 2 blocks/col)
        byte[] packedB = Enumerable.Range(0, 4 * 2 * 8).Select(i => (byte)((i * 37) & 0xFF)).ToArray();
        float[] scales = [0.25f, 0.5f, 0.125f, 0.3f, 0.4f, 0.2f, 0.35f, 0.15f];
        var mm4Graph = new GlacierGraph { Name = "matmul4_gpu_test" };
        mm4Graph.Inputs.Add(new GlacierValueInfo { Name = "a", DataType = GlacierDataType.Float32, Shape = [2, 32] });
        mm4Graph.Initializers["b"] = new GlacierTensor { Name = "b", DataType = GlacierDataType.UInt8, Shape = [4, 2, 8], RawData = packedB };
        mm4Graph.Initializers["s"] = GlacierTensor.FromFloats("s", scales, 4, 2);
        var mm4 = new GlacierNode { Name = "mm4", OpType = GlacierOpType.MatMulNBits };
        mm4.Inputs.AddRange(["a", "b", "s"]);
        mm4.Outputs.Add("c");
        mm4.Attributes["K"] = GlacierAttribute.Int(32);
        mm4.Attributes["N"] = GlacierAttribute.Int(4);
        mm4.Attributes["bits"] = GlacierAttribute.Int(4);
        mm4.Attributes["block_size"] = GlacierAttribute.Int(16);
        mm4Graph.Nodes.Add(mm4);
        mm4Graph.Outputs.Add(new GlacierValueInfo { Name = "c", DataType = GlacierDataType.Float32, Shape = [2, 4] });

        using var cpu4 = GraphSession.Compile(mm4Graph);
        using var gpu4 = GraphSession.Compile(mm4Graph, backend);
        Assert.Equal(1, gpu4.CompiledSubgraphCount);

        float[] a4 = Enumerable.Range(0, 64).Select(i => ((i % 9) - 4) * 0.25f).ToArray();
        float[] exp4 = cpu4.Run(new Dictionary<string, RuntimeTensor> { ["a"] = RuntimeTensor.FromFloats(a4, 2, 32) })["c"].AsFloats();
        float[] act4 = gpu4.Run(new Dictionary<string, RuntimeTensor> { ["a"] = RuntimeTensor.FromFloats(a4, 2, 32) })["c"].AsFloats();
        for (int i = 0; i < exp4.Length; i++)
        {
            Assert.True(MathF.Abs(exp4[i] - act4[i]) < 1e-3f,
                $"MatMulNBits mismatch at {i} on {preference}: {exp4[i]} vs {act4[i]}");
        }
    }

    [Fact]
    public void Unavailable_Metal_Backend_Strictly_Throws_PlatformNotSupported_Without_Fallback()
    {
        if (!OperatingSystem.IsMacOS())
        {
            Assert.Throws<PlatformNotSupportedException>(() => new GlacierGpuGraphBackend(GpuBackendPreference.Metal));
        }
    }

    [Fact]
    public void SpirV_Modules_Pass_Spec_Validation()
    {
        var modules = new (string Name, uint[] Words)[]
        {
            ("ElemBinary", VulkanKernelExecutor.BuildElemBinarySpirv()),
            ("ElemUnary", VulkanKernelExecutor.BuildElemUnarySpirv()),
            ("Gemm", VulkanKernelExecutor.BuildGemmSpirv()),
            ("Conv2D", VulkanKernelExecutor.BuildConv2DSpirv()),
            ("RmsNorm", VulkanKernelExecutor.BuildRmsNormSpirv())
        };
        string? spirvVal = FindExecutableOnPath(OperatingSystem.IsWindows() ? ["spirv-val.exe", "spirv-val"] : ["spirv-val"]);
        if (spirvVal is null)
        {
            output.WriteLine("[SKIP] spirv-val is not installed on PATH; skipping SPIR-V external validator check.");
            return;
        }

        foreach (var (name, words) in modules)
        {
            string tmp = Path.Combine(Path.GetTempPath(), $"glacier_{name}.spv");
            File.WriteAllBytes(tmp, System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.AsSpan()).ToArray());
            try
            {
                using var proc = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo
                {
                    FileName = spirvVal,
                    Arguments = $"\"{tmp}\"",
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false
                });
                if (proc is not null)
                {
                    string err = proc.StandardError.ReadToEnd();
                    proc.WaitForExit();
                    Assert.True(proc.ExitCode == 0, $"{name} spirv-val failed: {err}");
                }
            }
            finally
            {
                if (File.Exists(tmp)) File.Delete(tmp);
            }
        }
    }

    private static GlacierGraph BuildConvPlusMlpGraph()
    {
        var g = new GlacierGraph { Name = "gpu_conv_mlp_hybrid" };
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

        // Flatten happens on CPU between two GPU subgraphs or as trailing CPU step
        var flat = new GlacierNode { Name = "flat", OpType = GlacierOpType.Flatten };
        flat.Inputs.Add("a1");
        flat.Outputs.Add("f1");
        flat.Attributes["axis"] = GlacierAttribute.Int(1);
        g.Nodes.Add(flat);

        // 4 * 6 * 6 = 144 -> 8 -> 4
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
