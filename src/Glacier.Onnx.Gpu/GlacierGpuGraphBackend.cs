using System.Runtime.CompilerServices;
using System.Runtime.Versioning;
using Glacier.Gpu.Engines;
using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime;

namespace Glacier.Onnx.Gpu;

public enum GpuBackendPreference
{
    Auto = 0,
    Cuda = 1,
    Hip = 2,
    Vulkan = 3,
    DirectMl = 4,
    Metal = 5
}

/// <summary>
/// Hardware-verified multi-vendor GPU <see cref="IGraphSubgraphBackend"/> for <see cref="Glacier.Onnx"/>.
/// Supports NVIDIA CUDA (PTX/CUBIN), AMD ROCm/HIP (COv5 HSACO), Apple Silicon Metal 3/4 (MSL),
/// cross-platform Vulkan (SPIR-V), and Windows hardware DirectML/D3D12 (HLSL DXBC).
/// Strictly refuses software fallbacks and never delegates GPU execution silently to CPU.
/// </summary>
public sealed class GlacierGpuGraphBackend : IGraphSubgraphBackend, IDisposable
{
    private readonly CudaKernelExecutor? _cuda;
    private readonly HipKernelExecutor? _hip;
    private readonly MetalKernelExecutor? _metal;
    private readonly VulkanKernelExecutor? _vulkan;
    private readonly D3D12KernelExecutor? _d3d12;
    private bool _disposed;

    public GpuBackendDeviceKind DeviceKind { get; }
    public string Name { get; }
    public string DeviceName { get; }
    public bool IsHardwareAvailable => !_disposed;

    public GlacierGpuGraphBackend(GpuBackendPreference preference = GpuBackendPreference.Auto)
    {
        switch (preference)
        {
            case GpuBackendPreference.Metal:
                if (!OperatingSystem.IsMacOS())
                {
                    throw new PlatformNotSupportedException(
                        "Apple Metal GPU backend is only supported on macOS Apple Silicon hosts and is unavailable on this platform.");
                }
                _metal = MetalKernelExecutor.Create();
                DeviceKind = GpuBackendDeviceKind.AppleMetal;
                DeviceName = _metal.DeviceName;
                Name = $"Glacier.Onnx.Gpu[Metal:{DeviceName}]";
                return;

            case GpuBackendPreference.Cuda:
                _cuda = new CudaKernelExecutor();
                DeviceKind = GpuBackendDeviceKind.NvidiaCuda;
                DeviceName = _cuda.DeviceName;
                Name = $"Glacier.Onnx.Gpu[CUDA:{DeviceName}]";
                return;

            case GpuBackendPreference.Hip:
                _hip = new HipKernelExecutor();
                DeviceKind = GpuBackendDeviceKind.AmdHip;
                DeviceName = _hip.DeviceName;
                Name = $"Glacier.Onnx.Gpu[HIP:{DeviceName}({_hip.GcnArchName})]";
                return;

            case GpuBackendPreference.DirectMl:
                if (!OperatingSystem.IsWindows())
                {
                    throw new PlatformNotSupportedException("DirectML / D3D12 is only supported on Windows.");
                }
                _d3d12 = CreateD3D12Executor();
                DeviceKind = GpuBackendDeviceKind.DirectMl;
                DeviceName = GetD3D12DeviceName(_d3d12);
                Name = $"Glacier.Onnx.Gpu[DirectML:{DeviceName}]";
                return;

            case GpuBackendPreference.Vulkan:
                _vulkan = new VulkanKernelExecutor();
                DeviceKind = GpuBackendDeviceKind.Vulkan;
                DeviceName = _vulkan.DeviceName;
                Name = $"Glacier.Onnx.Gpu[Vulkan:{DeviceName}]";
                return;

            case GpuBackendPreference.Auto:
            {
                if (OperatingSystem.IsMacOS())
                {
                    _metal = MetalKernelExecutor.Create();
                    DeviceKind = GpuBackendDeviceKind.AppleMetal;
                    DeviceName = _metal.DeviceName;
                    Name = $"Glacier.Onnx.Gpu[Metal:{DeviceName}]";
                    return;
                }

                var errors = new List<string>();
                try
                {
                    _cuda = new CudaKernelExecutor();
                    DeviceKind = GpuBackendDeviceKind.NvidiaCuda;
                    DeviceName = _cuda.DeviceName;
                    Name = $"Glacier.Onnx.Gpu[CUDA:{DeviceName}]";
                    return;
                }
                catch (Exception ex) { errors.Add($"CUDA: {ex.Message}"); }

                try
                {
                    _hip = new HipKernelExecutor();
                    DeviceKind = GpuBackendDeviceKind.AmdHip;
                    DeviceName = _hip.DeviceName;
                    Name = $"Glacier.Onnx.Gpu[HIP:{DeviceName}({_hip.GcnArchName})]";
                    return;
                }
                catch (Exception ex) { errors.Add($"HIP: {ex.Message}"); }

                if (OperatingSystem.IsWindows())
                {
                    try
                    {
                        _d3d12 = CreateD3D12Executor();
                        DeviceKind = GpuBackendDeviceKind.DirectMl;
                        DeviceName = GetD3D12DeviceName(_d3d12);
                        Name = $"Glacier.Onnx.Gpu[DirectML:{DeviceName}]";
                        return;
                    }
                    catch (Exception ex) { errors.Add($"DirectML: {ex.Message}"); }
                }

                try
                {
                    _vulkan = new VulkanKernelExecutor();
                    DeviceKind = GpuBackendDeviceKind.Vulkan;
                    DeviceName = _vulkan.DeviceName;
                    Name = $"Glacier.Onnx.Gpu[Vulkan:{DeviceName}]";
                    return;
                }
                catch (Exception ex) { errors.Add($"Vulkan: {ex.Message}"); }

                throw new PlatformNotSupportedException(
                    "No hardware GPU compute backend available: " + string.Join(" | ", errors));
            }

            default:
                throw new ArgumentOutOfRangeException(nameof(preference), preference, null);
        }
    }

    public bool CanExecute(GlacierNode node)
    {
        return node.OpType switch
        {
            GlacierOpType.Add or GlacierOpType.Sub or GlacierOpType.Mul or GlacierOpType.Div => true,
            GlacierOpType.Relu or GlacierOpType.Relu6 or GlacierOpType.Sigmoid or GlacierOpType.Tanh
                or GlacierOpType.Silu or GlacierOpType.Gelu or GlacierOpType.LeakyRelu => true,
            GlacierOpType.Gemm or GlacierOpType.FusedGemmRelu or GlacierOpType.FusedGemmGelu => true,
            GlacierOpType.MatMul or GlacierOpType.FusedMatMulAdd => true,
            GlacierOpType.Conv or GlacierOpType.DepthwiseConv
                or GlacierOpType.FusedConvRelu or GlacierOpType.FusedConvRelu6 or GlacierOpType.FusedConvSilu => true,
            GlacierOpType.RMSNormalization => true,
            GlacierOpType.MatMulNBits => DeviceKind is GpuBackendDeviceKind.NvidiaCuda or GpuBackendDeviceKind.AmdHip or GpuBackendDeviceKind.DirectMl or GpuBackendDeviceKind.AppleMetal,
            GlacierOpType.Attention or GlacierOpType.GroupQueryAttention or GlacierOpType.MultiHeadAttention =>
                DeviceKind is GpuBackendDeviceKind.NvidiaCuda or GpuBackendDeviceKind.AmdHip or GpuBackendDeviceKind.DirectMl or GpuBackendDeviceKind.AppleMetal,
            _ => false
        };
    }

    private bool IsPartitionableNode(
        GlacierNode node,
        GlacierGraph graph,
        IReadOnlyDictionary<string, long[]> shapes)
    {
        if (!CanExecute(node)) return false;

        foreach (string inp in node.Inputs)
        {
            if (string.IsNullOrEmpty(inp)) continue;
            if (graph.Initializers.TryGetValue(inp, out var init))
            {
                if (node.OpType == GlacierOpType.MatMulNBits) continue;
                if (init.DataType != GlacierDataType.Float32) return false;
            }
        }

        if (node.OpType is GlacierOpType.Add or GlacierOpType.Sub or GlacierOpType.Mul or GlacierOpType.Div)
        {
            if (node.Inputs.Count < 2) return false;
            if (!shapes.TryGetValue(node.Inputs[0], out long[]? sa) || !shapes.TryGetValue(node.Inputs[1], out long[]? sb))
                return false;
            long ea = Prod(sa), eb = Prod(sb);
            if (ea != eb && eb != 1 && (eb == 0 || ea % eb != 0)) return false;
        }
        else if (node.OpType is GlacierOpType.MatMul or GlacierOpType.FusedMatMulAdd)
        {
            if (node.Inputs.Count < 2) return false;
            if (!shapes.TryGetValue(node.Inputs[0], out long[]? sa) || !shapes.TryGetValue(node.Inputs[1], out long[]? sb))
                return false;
            if (sa.Length != 2 || sb.Length != 2) return false;
        }
        else if (node.OpType is GlacierOpType.Conv or GlacierOpType.DepthwiseConv
            or GlacierOpType.FusedConvRelu or GlacierOpType.FusedConvRelu6 or GlacierOpType.FusedConvSilu)
        {
            if (!shapes.TryGetValue(node.Inputs[0], out long[]? sx) || sx.Length != 4) return false;
        }
        else if (node.OpType == GlacierOpType.MatMulNBits)
        {
            int bits = (int)node.GetInt("bits", 4);
            if (bits != 4 || node.Inputs.Count > 3 && !string.IsNullOrEmpty(node.Inputs[3])) return false;
        }
        else if (node.OpType is GlacierOpType.Attention or GlacierOpType.GroupQueryAttention or GlacierOpType.MultiHeadAttention)
        {
            if (node.Inputs.Count > 3 || node.Outputs.Count > 1) return false;
            if (!shapes.TryGetValue(node.Inputs[0], out long[]? sq) || sq.Length != 4 || sq[3] > 256) return false;
        }

        return true;
    }

    public IReadOnlyList<GraphPartition> Partition(
        GlacierGraph graph,
        IReadOnlyList<GlacierNode> topologicalOrder,
        IReadOnlyDictionary<string, long[]> inferredShapes)
    {
        var partitions = new List<GraphPartition>();
        var currentNodes = new List<GlacierNode>();
        var externalConsumers = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var o in graph.Outputs) externalConsumers[o.Name] = 1;
        foreach (var n in topologicalOrder)
        {
            foreach (var inp in n.Inputs)
            {
                if (!string.IsNullOrEmpty(inp))
                    externalConsumers[inp] = externalConsumers.GetValueOrDefault(inp) + 1;
            }
        }

        int partId = 0;

        void FlushCurrent()
        {
            if (currentNodes.Count == 0) return;

            var producedInside = new HashSet<string>(StringComparer.Ordinal);
            var consumedInside = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var n in currentNodes)
            {
                foreach (var o in n.Outputs)
                    if (!string.IsNullOrEmpty(o)) producedInside.Add(o);
                foreach (var inp in n.Inputs)
                    if (!string.IsNullOrEmpty(inp)) consumedInside[inp] = consumedInside.GetValueOrDefault(inp) + 1;
            }

            var partInputs = new List<string>();
            var seenIn = new HashSet<string>(StringComparer.Ordinal);
            foreach (var n in currentNodes)
            {
                foreach (var inp in n.Inputs)
                {
                    if (string.IsNullOrEmpty(inp) || graph.Initializers.ContainsKey(inp)) continue;
                    if (!producedInside.Contains(inp) && seenIn.Add(inp))
                    {
                        partInputs.Add(inp);
                    }
                }
            }

            var graphOutSet = new HashSet<string>(graph.Outputs.Select(static o => o.Name), StringComparer.Ordinal);
            var partOutputs = new List<string>();
            var seenOut = new HashSet<string>(StringComparer.Ordinal);
            foreach (var n in currentNodes)
            {
                foreach (var o in n.Outputs)
                {
                    if (string.IsNullOrEmpty(o) || !seenOut.Add(o)) continue;
                    int totalUses = externalConsumers.GetValueOrDefault(o);
                    int insideUses = consumedInside.GetValueOrDefault(o);
                    if (graphOutSet.Contains(o) || totalUses > insideUses)
                    {
                        partOutputs.Add(o);
                    }
                }
            }

            if (partOutputs.Count > 0)
            {
                partitions.Add(new GraphPartition
                {
                    PartitionId = partId++,
                    Nodes = [.. currentNodes],
                    InputNames = partInputs,
                    OutputNames = partOutputs
                });
            }
            currentNodes.Clear();
        }

        foreach (var node in topologicalOrder)
        {
            if (IsPartitionableNode(node, graph, inferredShapes))
            {
                currentNodes.Add(node);
            }
            else
            {
                FlushCurrent();
            }
        }
        FlushCurrent();
        return partitions;
    }

    public ICompiledSubgraph CompileSubgraph(GraphPartition partition, SubgraphCompileContext context)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        var buffers = new Dictionary<string, DeviceSlotBuffer>(StringComparer.Ordinal);

        DeviceSlotBuffer GetOrAlloc(string name, int byteLen, ReadOnlySpan<float> initFloats, ReadOnlySpan<byte> initBytes)
        {
            if (buffers.TryGetValue(name, out var existing)) return existing;
            var slot = AllocateDeviceBuffer(byteLen);
            if (!initFloats.IsEmpty) UploadFloats(slot, initFloats);
            else if (!initBytes.IsEmpty) UploadBytes(slot, initBytes);
            buffers[name] = slot;
            return slot;
        }

        // Shared 4-byte zero dummy buffer for optional bias bindings
        var dummyBias = GetOrAlloc("__glacier_dummy_zero__", 4, [0f], ReadOnlySpan<byte>.Empty);

        foreach (string inName in partition.InputNames)
        {
            int elems = context.InferredShapes.TryGetValue(inName, out var s) ? (int)Prod(s) : 1;
            GetOrAlloc(inName, Math.Max(4, elems * 4), ReadOnlySpan<float>.Empty, ReadOnlySpan<byte>.Empty);
        }

        foreach (var node in partition.Nodes)
        {
            foreach (string inp in node.Inputs)
            {
                if (string.IsNullOrEmpty(inp) || buffers.ContainsKey(inp)) continue;
                if (context.Initializers.TryGetValue(inp, out var rt))
                {
                    if (rt.DataType == GlacierDataType.Float32)
                    {
                        GetOrAlloc(inp, Math.Max(4, (int)rt.ElementCount * 4), rt.FloatSpan, ReadOnlySpan<byte>.Empty);
                    }
                    else
                    {
                        GetOrAlloc(inp, Math.Max(4, rt.ByteSpan.Length), ReadOnlySpan<float>.Empty, rt.ByteSpan);
                    }
                }
            }

            foreach (string outp in node.Outputs)
            {
                if (string.IsNullOrEmpty(outp) || buffers.ContainsKey(outp)) continue;
                int elems = context.InferredShapes.TryGetValue(outp, out var s) ? (int)Prod(s) : 1;
                GetOrAlloc(outp, Math.Max(4, elems * 4), ReadOnlySpan<float>.Empty, ReadOnlySpan<byte>.Empty);
            }
        }

        return new CompiledGpuSubgraph(
            this,
            partition,
            context.InferredShapes,
            buffers,
            dummyBias);
    }

    public void ExecuteSubgraph(
        ICompiledSubgraph compiled,
        ReadOnlySpan<RuntimeTensorView> inputs,
        Span<RuntimeTensor> outputs)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (compiled is not CompiledGpuSubgraph gpuSub)
        {
            throw new ArgumentException("Compiled subgraph belongs to a different backend.", nameof(compiled));
        }

        for (int i = 0; i < gpuSub.Partition.InputNames.Count && i < inputs.Length; i++)
        {
            var slot = gpuSub.Buffers[gpuSub.Partition.InputNames[i]];
            UploadFloats(slot, inputs[i].AsFloatSpan());
        }

        foreach (var node in gpuSub.Partition.Nodes)
        {
            DispatchNodeDeviceResident(node, gpuSub);
        }

        SynchronizeDevice();

        for (int i = 0; i < gpuSub.Partition.OutputNames.Count && i < outputs.Length; i++)
        {
            var slot = gpuSub.Buffers[gpuSub.Partition.OutputNames[i]];
            DownloadFloats(slot, outputs[i].FloatSpan);
        }
    }

    public bool TryExecute(
        GlacierNode node,
        IReadOnlyList<RuntimeTensor?> inputs,
        RuntimeTensor?[] outputs,
        GraphExecutionContext context)
    {
        return false; // Executed through IGraphSubgraphBackend device-resident subgraph partitions
    }

    private void DispatchNodeDeviceResident(GlacierNode node, CompiledGpuSubgraph sub)
    {
        switch (node.OpType)
        {
            case GlacierOpType.Add:
            case GlacierOpType.Sub:
            case GlacierOpType.Mul:
            case GlacierOpType.Div:
            {
                var a = sub.Buffers[node.Inputs[0]];
                var b = sub.Buffers[node.Inputs[1]];
                var c = sub.Buffers[node.Outputs[0]];
                int n = (int)Prod(sub.Shapes[node.Outputs[0]]);
                int bLen = (int)Prod(sub.Shapes[node.Inputs[1]]);
                int op = node.OpType switch
                {
                    GlacierOpType.Add => 0,
                    GlacierOpType.Sub => 1,
                    GlacierOpType.Mul => 2,
                    _ => 3
                };
                LaunchElemBinary(a, b, c, n, bLen, op);
                break;
            }

            case GlacierOpType.Relu:
            case GlacierOpType.Relu6:
            case GlacierOpType.Sigmoid:
            case GlacierOpType.Tanh:
            case GlacierOpType.Silu:
            case GlacierOpType.Gelu:
            case GlacierOpType.LeakyRelu:
            {
                var x = sub.Buffers[node.Inputs[0]];
                var y = sub.Buffers[node.Outputs[0]];
                int n = (int)Prod(sub.Shapes[node.Outputs[0]]);
                int act = node.OpType switch
                {
                    GlacierOpType.Relu => 1,
                    GlacierOpType.Relu6 => 2,
                    GlacierOpType.Silu => 3,
                    GlacierOpType.Gelu => 4,
                    GlacierOpType.Sigmoid => 5,
                    GlacierOpType.Tanh => 6,
                    _ => 7
                };
                float alpha = node.GetFloat("alpha", 0.01f);
                LaunchElemUnary(x, y, n, act, alpha);
                break;
            }

            case GlacierOpType.Gemm:
            case GlacierOpType.FusedGemmRelu:
            case GlacierOpType.FusedGemmGelu:
            case GlacierOpType.MatMul:
            case GlacierOpType.FusedMatMulAdd:
            {
                var a = sub.Buffers[node.Inputs[0]];
                var b = sub.Buffers[node.Inputs[1]];
                var bias = node.Inputs.Count > 2 && !string.IsNullOrEmpty(node.Inputs[2]) ? sub.Buffers[node.Inputs[2]] : sub.DummyBias;
                var c = sub.Buffers[node.Outputs[0]];
                long[] sa = sub.Shapes[node.Inputs[0]];
                long[] sb = sub.Shapes[node.Inputs[1]];
                bool isGemm = node.OpType is GlacierOpType.Gemm or GlacierOpType.FusedGemmRelu or GlacierOpType.FusedGemmGelu;
                int transA = isGemm && node.GetInt("transA", 0) != 0 ? 1 : 0;
                int transB = isGemm && node.GetInt("transB", 0) != 0 ? 1 : 0;
                int aRows = (int)sa[0], aCols = (int)sa[1];
                int bRows = (int)sb[0], bCols = (int)sb[1];
                int m = transA != 0 ? aCols : aRows;
                int k = transA != 0 ? aRows : aCols;
                int n = transB != 0 ? bRows : bCols;
                float alpha = isGemm && node.Attributes.ContainsKey("alpha") ? node.GetFloat("alpha", 1f) : 1f;
                float beta = isGemm && node.Attributes.ContainsKey("beta") ? node.GetFloat("beta", 1f) : 1f;
                int biasLen = node.Inputs.Count > 2 && !string.IsNullOrEmpty(node.Inputs[2]) && sub.Shapes.TryGetValue(node.Inputs[2], out var bShape)
                    ? (int)Prod(bShape)
                    : 0;
                int act = node.OpType == GlacierOpType.FusedGemmRelu ? 1 : (node.OpType == GlacierOpType.FusedGemmGelu ? 4 : 0);
                LaunchGemm(a, b, bias, c, m, k, n, transA, transB, alpha, beta, biasLen, act);
                break;
            }

            case GlacierOpType.Conv:
            case GlacierOpType.DepthwiseConv:
            case GlacierOpType.FusedConvRelu:
            case GlacierOpType.FusedConvRelu6:
            case GlacierOpType.FusedConvSilu:
            {
                var x = sub.Buffers[node.Inputs[0]];
                var w = sub.Buffers[node.Inputs[1]];
                bool hasB = node.Inputs.Count > 2 && !string.IsNullOrEmpty(node.Inputs[2]);
                var bias = hasB ? sub.Buffers[node.Inputs[2]] : sub.DummyBias;
                var y = sub.Buffers[node.Outputs[0]];

                long[] sx = sub.Shapes[node.Inputs[0]];
                long[] sw = sub.Shapes[node.Inputs[1]];
                long[] sy = sub.Shapes[node.Outputs[0]];
                long[] strides = node.GetInts("strides", [1, 1]);
                long[] dil = node.GetInts("dilations", [1, 1]);
                long[] pads = node.GetInts("pads", [0, 0, 0, 0]);
                int sH = (int)strides[0], sW = (int)strides[1];
                int dH = (int)dil[0], dW = (int)dil[1];
                int pT = (int)pads[0], pL = (int)pads[1];
                int kH = (int)sw[2], kW = (int)sw[3];
                if (node.GetString("auto_pad", "NOTSET") is "SAME_UPPER" or "SAME_LOWER")
                {
                    int totalH = Math.Max(0, ((int)sy[2] - 1) * sH + (dH * (kH - 1) + 1) - (int)sx[2]);
                    int totalW = Math.Max(0, ((int)sy[3] - 1) * sW + (dW * (kW - 1) + 1) - (int)sx[3]);
                    pT = totalH / 2;
                    pL = totalW / 2;
                }
                int groups = (int)node.GetInt("group", 1);
                int act = node.OpType switch
                {
                    GlacierOpType.FusedConvRelu => 1,
                    GlacierOpType.FusedConvRelu6 => 2,
                    GlacierOpType.FusedConvSilu => 3,
                    _ => 0
                };
                LaunchConv2D(
                    x, w, bias, y,
                    (int)sx[0], (int)sx[1], (int)sx[2], (int)sx[3],
                    (int)sw[0], kH, kW, (int)sy[2], (int)sy[3],
                    sH, sW, pT, pL, dH, dW, groups, hasB ? 1 : 0, act);
                break;
            }

            case GlacierOpType.RMSNormalization:
            {
                var x = sub.Buffers[node.Inputs[0]];
                var s = sub.Buffers[node.Inputs[1]];
                var y = sub.Buffers[node.Outputs[0]];
                long[] sx = sub.Shapes[node.Inputs[0]];
                int ax = (int)node.GetInt("axis", -1);
                if (ax < 0) ax += sx.Length;
                long outer = 1;
                for (int i = 0; i < ax; i++) outer *= sx[i];
                long normSize = 1;
                for (int i = ax; i < sx.Length; i++) normSize *= sx[i];
                int scaleLen = (int)Prod(sub.Shapes[node.Inputs[1]]);
                float eps = node.GetFloat("epsilon", 1e-5f);
                LaunchRmsNorm(x, s, y, (int)outer, (int)normSize, scaleLen, eps);
                break;
            }

            case GlacierOpType.MatMulNBits:
            {
                var a = sub.Buffers[node.Inputs[0]];
                var b = sub.Buffers[node.Inputs[1]];
                var s = sub.Buffers[node.Inputs[2]];
                var c = sub.Buffers[node.Outputs[0]];
                long[] sa = sub.Shapes[node.Inputs[0]];
                long[] sb = sub.Shapes[node.Inputs[1]];
                int k = (int)node.GetInt("K", sa[^1]);
                int n = (int)node.GetInt("N", sb[0]);
                int m = (int)(Prod(sa) / k);
                int bs = Math.Max(16, (int)node.GetInt("block_size", 32));
                int blocksPerCol = (k + bs - 1) / bs;
                int blobBytes = (bs * 4 + 7) / 8;
                LaunchMatMul4Bit(a, b, s, c, m, k, n, bs, blocksPerCol, blobBytes);
                break;
            }

            case GlacierOpType.Attention:
            case GlacierOpType.GroupQueryAttention:
            case GlacierOpType.MultiHeadAttention:
            {
                var q = sub.Buffers[node.Inputs[0]];
                var k = sub.Buffers[node.Inputs[1]];
                var v = sub.Buffers[node.Inputs[2]];
                var o = sub.Buffers[node.Outputs[0]];
                long[] sq = sub.Shapes[node.Inputs[0]];
                long[] sk = sub.Shapes[node.Inputs[1]];
                int batch = (int)sq[0], qHeads = (int)sq[1], qSeq = (int)sq[2], headDim = (int)sq[3];
                int kvHeads = (int)sk[1], kSeq = (int)sk[2];
                float scale = node.Attributes.ContainsKey("scale") ? node.GetFloat("scale", 1f / MathF.Sqrt(headDim)) : 1f / MathF.Sqrt(headDim);
                int isCausal = node.OpType == GlacierOpType.GroupQueryAttention
                    ? (node.GetInt("is_causal", 1) != 0 ? 1 : 0)
                    : (node.GetInt("is_causal", 0) != 0 ? 1 : 0);
                LaunchAttentionSdpa(q, k, v, o, batch, qHeads, kvHeads, qSeq, kSeq, headDim, scale, isCausal);
                break;
            }
        }
    }

    private DeviceSlotBuffer AllocateDeviceBuffer(int byteLen)
    {
        if (_metal is not null && OperatingSystem.IsMacOS()) return new DeviceSlotBuffer { Metal = _metal.AllocBytes(byteLen) };
        if (_cuda is not null) return new DeviceSlotBuffer { Ptr = _cuda.AllocBytes((ulong)byteLen) };
        if (_hip is not null) return new DeviceSlotBuffer { Ptr = _hip.AllocBytes((ulong)byteLen) };
        if (_d3d12 is not null && OperatingSystem.IsWindows()) return new DeviceSlotBuffer { D3D12 = AllocD3D12Buffer(_d3d12, byteLen) };
        return new DeviceSlotBuffer { Vulkan = _vulkan!.AllocFloatBuffer((byteLen + 3) / 4) };
    }

    private void UploadFloats(DeviceSlotBuffer slot, ReadOnlySpan<float> data)
    {
        if (_metal is not null && OperatingSystem.IsMacOS()) _metal.UploadFloats(slot.Metal!, data);
        else if (_cuda is not null) _cuda.UploadFloats(slot.Ptr, data);
        else if (_hip is not null) _hip.UploadFloats(slot.Ptr, data);
        else if (_d3d12 is not null && OperatingSystem.IsWindows()) UploadD3D12Floats(_d3d12, slot.D3D12!, data);
        else _vulkan!.UploadFloats(slot.Vulkan!, data);
    }

    private void UploadBytes(DeviceSlotBuffer slot, ReadOnlySpan<byte> data)
    {
        if (_metal is not null && OperatingSystem.IsMacOS()) _metal.UploadBytes(slot.Metal!, data);
        else if (_cuda is not null) _cuda.UploadBytes(slot.Ptr, data);
        else if (_hip is not null) _hip.UploadBytes(slot.Ptr, data);
        else if (_d3d12 is not null && OperatingSystem.IsWindows()) UploadD3D12Bytes(_d3d12, slot.D3D12!, data);
    }

    private void DownloadFloats(DeviceSlotBuffer slot, Span<float> data)
    {
        if (_metal is not null && OperatingSystem.IsMacOS()) _metal.DownloadFloats(slot.Metal!, data);
        else if (_cuda is not null) _cuda.DownloadFloats(slot.Ptr, data);
        else if (_hip is not null) _hip.DownloadFloats(slot.Ptr, data);
        else if (_d3d12 is not null && OperatingSystem.IsWindows()) DownloadD3D12Floats(_d3d12, slot.D3D12!, data);
        else _vulkan!.DownloadFloats(slot.Vulkan!, data);
    }

    private void SynchronizeDevice()
    {
        if (_metal is not null && OperatingSystem.IsMacOS()) _metal.Synchronize();
        else if (_cuda is not null) _cuda.Synchronize();
        else if (_hip is not null) _hip.Synchronize();
    }

    private void LaunchElemBinary(DeviceSlotBuffer a, DeviceSlotBuffer b, DeviceSlotBuffer c, int n, int bLen, int op)
    {
        if (_metal is not null && OperatingSystem.IsMacOS()) _metal.LaunchElemBinary(a.Metal!, b.Metal!, c.Metal!, n, bLen, op);
        else if (_cuda is not null) _cuda.LaunchElemBinary(a.Ptr, b.Ptr, c.Ptr, n, bLen, op);
        else if (_hip is not null) _hip.LaunchElemBinary(a.Ptr, b.Ptr, c.Ptr, n, bLen, op);
        else if (_d3d12 is not null && OperatingSystem.IsWindows()) DispatchD3D12ElemBinary(_d3d12, a.D3D12!, b.D3D12!, c.D3D12!, n, bLen, op);
        else _vulkan!.DispatchElemBinary(a.Vulkan!, b.Vulkan!, c.Vulkan!, n, bLen, op);
    }

    private void LaunchElemUnary(DeviceSlotBuffer x, DeviceSlotBuffer y, int n, int act, float alpha)
    {
        if (_metal is not null && OperatingSystem.IsMacOS()) _metal.LaunchElemUnary(x.Metal!, y.Metal!, n, act, alpha);
        else if (_cuda is not null) _cuda.LaunchElemUnary(x.Ptr, y.Ptr, n, act, alpha);
        else if (_hip is not null) _hip.LaunchElemUnary(x.Ptr, y.Ptr, n, act, alpha);
        else if (_d3d12 is not null && OperatingSystem.IsWindows()) DispatchD3D12ElemUnary(_d3d12, x.D3D12!, y.D3D12!, n, act, alpha);
        else _vulkan!.DispatchElemUnary(x.Vulkan!, y.Vulkan!, n, act, alpha);
    }

    private void LaunchGemm(DeviceSlotBuffer a, DeviceSlotBuffer b, DeviceSlotBuffer bias, DeviceSlotBuffer c, int m, int k, int n, int transA, int transB, float alpha, float beta, int biasLen, int act)
    {
        if (_metal is not null && OperatingSystem.IsMacOS()) _metal.LaunchGemm(a.Metal!, b.Metal!, bias.Metal!, c.Metal!, m, k, n, transA, transB, alpha, beta, biasLen, act);
        else if (_cuda is not null) _cuda.LaunchGemm(a.Ptr, b.Ptr, bias.Ptr, c.Ptr, m, k, n, transA, transB, alpha, beta, biasLen, act);
        else if (_hip is not null) _hip.LaunchGemm(a.Ptr, b.Ptr, bias.Ptr, c.Ptr, m, k, n, transA, transB, alpha, beta, biasLen, act);
        else if (_d3d12 is not null && OperatingSystem.IsWindows()) DispatchD3D12Gemm(_d3d12, a.D3D12!, b.D3D12!, bias.D3D12!, c.D3D12!, m, k, n, transA, transB, alpha, beta, biasLen, act);
        else _vulkan!.DispatchGemm(a.Vulkan!, b.Vulkan!, bias.Vulkan!, c.Vulkan!, m, k, n, transA, transB, alpha, beta, biasLen, act);
    }

    private void LaunchConv2D(DeviceSlotBuffer x, DeviceSlotBuffer w, DeviceSlotBuffer bias, DeviceSlotBuffer y, int batch, int inC, int inH, int inW, int outC, int kH, int kW, int outH, int outW, int sH, int sW, int pT, int pL, int dH, int dW, int groups, int hasBias, int act)
    {
        if (_metal is not null && OperatingSystem.IsMacOS()) _metal.LaunchConv2D(x.Metal!, w.Metal!, bias.Metal!, y.Metal!, batch, inC, inH, inW, outC, kH, kW, outH, outW, sH, sW, pT, pL, dH, dW, groups, hasBias, act);
        else if (_cuda is not null) _cuda.LaunchConv2D(x.Ptr, w.Ptr, bias.Ptr, y.Ptr, batch, inC, inH, inW, outC, kH, kW, outH, outW, sH, sW, pT, pL, dH, dW, groups, hasBias, act);
        else if (_hip is not null) _hip.LaunchConv2D(x.Ptr, w.Ptr, bias.Ptr, y.Ptr, batch, inC, inH, inW, outC, kH, kW, outH, outW, sH, sW, pT, pL, dH, dW, groups, hasBias, act);
        else if (_d3d12 is not null && OperatingSystem.IsWindows()) DispatchD3D12Conv2D(_d3d12, x.D3D12!, w.D3D12!, bias.D3D12!, y.D3D12!, batch, inC, inH, inW, outC, kH, kW, outH, outW, sH, sW, pT, pL, dH, dW, groups, hasBias, act);
        else _vulkan!.DispatchConv2D(x.Vulkan!, w.Vulkan!, bias.Vulkan!, y.Vulkan!, batch, inC, inH, inW, outC, kH, kW, outH, outW, sH, sW, pT, pL, dH, dW, groups, hasBias, act);
    }

    private void LaunchRmsNorm(DeviceSlotBuffer x, DeviceSlotBuffer s, DeviceSlotBuffer y, int outer, int normSize, int scaleLen, float eps)
    {
        if (_metal is not null && OperatingSystem.IsMacOS()) _metal.LaunchRmsNorm(x.Metal!, s.Metal!, y.Metal!, outer, normSize, scaleLen, eps);
        else if (_cuda is not null) _cuda.LaunchRmsNorm(x.Ptr, s.Ptr, y.Ptr, outer, normSize, scaleLen, eps);
        else if (_hip is not null) _hip.LaunchRmsNorm(x.Ptr, s.Ptr, y.Ptr, outer, normSize, scaleLen, eps);
        else if (_d3d12 is not null && OperatingSystem.IsWindows()) DispatchD3D12RmsNorm(_d3d12, x.D3D12!, s.D3D12!, y.D3D12!, outer, normSize, scaleLen, eps);
        else _vulkan!.DispatchRmsNorm(x.Vulkan!, s.Vulkan!, y.Vulkan!, outer, normSize, scaleLen, eps);
    }

    private void LaunchMatMul4Bit(DeviceSlotBuffer a, DeviceSlotBuffer b, DeviceSlotBuffer s, DeviceSlotBuffer c, int m, int k, int n, int bs, int blocksPerCol, int blobBytes)
    {
        if (_metal is not null && OperatingSystem.IsMacOS()) _metal.LaunchMatMul4Bit(a.Metal!, b.Metal!, s.Metal!, c.Metal!, m, k, n, bs, blocksPerCol, blobBytes);
        else if (_cuda is not null) _cuda.LaunchMatMul4Bit(a.Ptr, b.Ptr, s.Ptr, c.Ptr, m, k, n, bs, blocksPerCol, blobBytes);
        else if (_hip is not null) _hip.LaunchMatMul4Bit(a.Ptr, b.Ptr, s.Ptr, c.Ptr, m, k, n, bs, blocksPerCol, blobBytes);
        else if (_d3d12 is not null && OperatingSystem.IsWindows()) DispatchD3D12MatMul4Bit(_d3d12, a.D3D12!, b.D3D12!, s.D3D12!, c.D3D12!, m, k, n, bs, blocksPerCol, blobBytes);
    }

    private void LaunchAttentionSdpa(DeviceSlotBuffer q, DeviceSlotBuffer k, DeviceSlotBuffer v, DeviceSlotBuffer o, int batch, int qHeads, int kvHeads, int qSeq, int kSeq, int headDim, float scale, int isCausal)
    {
        if (_metal is not null && OperatingSystem.IsMacOS()) _metal.LaunchAttentionSdpa(q.Metal!, k.Metal!, v.Metal!, o.Metal!, batch, qHeads, kvHeads, qSeq, kSeq, headDim, scale, isCausal);
        else if (_cuda is not null) _cuda.LaunchAttentionSdpa(q.Ptr, k.Ptr, v.Ptr, o.Ptr, batch, qHeads, kvHeads, qSeq, kSeq, headDim, scale, isCausal);
        else if (_hip is not null) _hip.LaunchAttentionSdpa(q.Ptr, k.Ptr, v.Ptr, o.Ptr, batch, qHeads, kvHeads, qSeq, kSeq, headDim, scale, isCausal);
        else if (_d3d12 is not null && OperatingSystem.IsWindows()) DispatchD3D12AttentionSdpa(_d3d12, q.D3D12!, k.D3D12!, v.D3D12!, o.D3D12!, batch, qHeads, kvHeads, qSeq, kSeq, headDim, scale, isCausal);
    }

    private void FreeSlot(DeviceSlotBuffer slot)
    {
        if (_metal is not null && OperatingSystem.IsMacOS() && slot.Metal is not null) _metal.FreeBuffer(slot.Metal);
        else if (_cuda is not null && slot.Ptr != IntPtr.Zero) _cuda.Free(slot.Ptr);
        else if (_hip is not null && slot.Ptr != IntPtr.Zero) _hip.Free(slot.Ptr);
        if (OperatingSystem.IsWindows() && slot.D3D12 is not null) DisposeD3D12Buffer(slot.D3D12);
        slot.Vulkan?.Dispose();
    }

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static D3D12KernelExecutor CreateD3D12Executor() => D3D12KernelExecutor.CreateVerifiedHardware();

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static string GetD3D12DeviceName(D3D12KernelExecutor d3d12) => d3d12.DeviceName;

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static object AllocD3D12Buffer(D3D12KernelExecutor d3d12, int byteLen) => d3d12.AllocByteBuffer(byteLen);

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void UploadD3D12Floats(D3D12KernelExecutor d3d12, object buf, ReadOnlySpan<float> data)
        => d3d12.UploadFloats((Vortice.Direct3D12.ID3D12Resource)buf, data);

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void UploadD3D12Bytes(D3D12KernelExecutor d3d12, object buf, ReadOnlySpan<byte> data)
        => d3d12.UploadBytes((Vortice.Direct3D12.ID3D12Resource)buf, data);

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void DownloadD3D12Floats(D3D12KernelExecutor d3d12, object buf, Span<float> data)
        => d3d12.DownloadFloats((Vortice.Direct3D12.ID3D12Resource)buf, data);

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void DispatchD3D12ElemBinary(D3D12KernelExecutor d3d12, object a, object b, object c, int n, int bLen, int op)
        => d3d12.DispatchElemBinary((Vortice.Direct3D12.ID3D12Resource)a, (Vortice.Direct3D12.ID3D12Resource)b, (Vortice.Direct3D12.ID3D12Resource)c, n, bLen, op);

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void DispatchD3D12ElemUnary(D3D12KernelExecutor d3d12, object x, object y, int n, int act, float alpha)
        => d3d12.DispatchElemUnary((Vortice.Direct3D12.ID3D12Resource)x, (Vortice.Direct3D12.ID3D12Resource)y, n, act, alpha);

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void DispatchD3D12Gemm(D3D12KernelExecutor d3d12, object a, object b, object bias, object c, int m, int k, int n, int transA, int transB, float alpha, float beta, int biasLen, int act)
        => d3d12.DispatchGemm((Vortice.Direct3D12.ID3D12Resource)a, (Vortice.Direct3D12.ID3D12Resource)b, (Vortice.Direct3D12.ID3D12Resource)bias, (Vortice.Direct3D12.ID3D12Resource)c, m, k, n, transA, transB, alpha, beta, biasLen, act);

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void DispatchD3D12Conv2D(D3D12KernelExecutor d3d12, object x, object w, object bias, object y, int batch, int inC, int inH, int inW, int outC, int kH, int kW, int outH, int outW, int sH, int sW, int pT, int pL, int dH, int dW, int groups, int hasBias, int act)
        => d3d12.DispatchConv2D((Vortice.Direct3D12.ID3D12Resource)x, (Vortice.Direct3D12.ID3D12Resource)w, (Vortice.Direct3D12.ID3D12Resource)bias, (Vortice.Direct3D12.ID3D12Resource)y, batch, inC, inH, inW, outC, kH, kW, outH, outW, sH, sW, pT, pL, dH, dW, groups, hasBias, act);

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void DispatchD3D12RmsNorm(D3D12KernelExecutor d3d12, object x, object s, object y, int outer, int normSize, int scaleLen, float eps)
        => d3d12.DispatchRmsNorm((Vortice.Direct3D12.ID3D12Resource)x, (Vortice.Direct3D12.ID3D12Resource)s, (Vortice.Direct3D12.ID3D12Resource)y, outer, normSize, scaleLen, eps);

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void DispatchD3D12MatMul4Bit(D3D12KernelExecutor d3d12, object a, object b, object s, object c, int m, int k, int n, int bs, int blocksPerCol, int blobBytes)
        => d3d12.DispatchMatMul4Bit((Vortice.Direct3D12.ID3D12Resource)a, (Vortice.Direct3D12.ID3D12Resource)b, (Vortice.Direct3D12.ID3D12Resource)s, (Vortice.Direct3D12.ID3D12Resource)c, m, k, n, bs, blocksPerCol, blobBytes);

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void DispatchD3D12AttentionSdpa(D3D12KernelExecutor d3d12, object q, object k, object v, object o, int batch, int qHeads, int kvHeads, int qSeq, int kSeq, int headDim, float scale, int isCausal)
        => d3d12.DispatchAttentionSdpa((Vortice.Direct3D12.ID3D12Resource)q, (Vortice.Direct3D12.ID3D12Resource)k, (Vortice.Direct3D12.ID3D12Resource)v, (Vortice.Direct3D12.ID3D12Resource)o, batch, qHeads, kvHeads, qSeq, kSeq, headDim, scale, isCausal);

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void DisposeD3D12Buffer(object buf)
        => ((Vortice.Direct3D12.ID3D12Resource)buf).Dispose();

    [SupportedOSPlatform("windows")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void DisposeD3D12Executor(D3D12KernelExecutor d3d12) => d3d12.Dispose();

    private static long Prod(long[] shape)
    {
        long p = 1;
        foreach (long d in shape) p *= Math.Max(1, d);
        return p;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (OperatingSystem.IsMacOS()) _metal?.Dispose();
        _cuda?.Dispose();
        _hip?.Dispose();
        if (OperatingSystem.IsWindows() && _d3d12 is not null) DisposeD3D12Executor(_d3d12);
        _vulkan?.Dispose();
    }

    private sealed class DeviceSlotBuffer
    {
        public IntPtr Ptr;
        public MetalDeviceBuffer? Metal;
        public object? D3D12;
        public VulkanDeviceBuffer? Vulkan;
    }

    private sealed class CompiledGpuSubgraph : ICompiledSubgraph
    {
        private readonly GlacierGpuGraphBackend _owner;
        private bool _disposed;

        public GraphPartition Partition { get; }
        public IReadOnlyDictionary<string, long[]> Shapes { get; }
        public Dictionary<string, DeviceSlotBuffer> Buffers { get; }
        public DeviceSlotBuffer DummyBias { get; }

        public int PartitionId => Partition.PartitionId;
        public string BackendName => _owner.Name;
        public GpuBackendDeviceKind DeviceKind => _owner.DeviceKind;
        public bool IsDeviceResident => true;

        public CompiledGpuSubgraph(
            GlacierGpuGraphBackend owner,
            GraphPartition partition,
            IReadOnlyDictionary<string, long[]> shapes,
            Dictionary<string, DeviceSlotBuffer> buffers,
            DeviceSlotBuffer dummyBias)
        {
            _owner = owner;
            Partition = partition;
            Shapes = shapes;
            Buffers = buffers;
            DummyBias = dummyBias;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            foreach (var buf in Buffers.Values)
            {
                _owner.FreeSlot(buf);
            }
            Buffers.Clear();
        }
    }
}

file static class GpuOpCompatExtensions
{
    public static GlacierOpType BinaryBroadcastCompat(this GlacierOpType op) => GlacierOpType.Custom;
}
