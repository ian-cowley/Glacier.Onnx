using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using Glacier.Gpu.Drivers;

namespace Glacier.Onnx.Gpu;

/// <summary>
/// Zero-copy Apple Silicon UMA buffer handle backed by <c>MTLResourceStorageModeShared</c>.
/// </summary>
internal sealed class MetalDeviceBuffer
{
    public IntPtr Handle;
    public IntPtr Contents;
    public int ByteLength;

    public MetalDeviceBuffer(IntPtr handle, IntPtr contents, int byteLength)
    {
        Handle = handle;
        Contents = contents;
        ByteLength = byteLength;
    }
}

/// <summary>
/// Bare-metal Apple Silicon Metal 3/4 kernel executor backed by <see cref="MetalDriver.NativeRuntime"/>
/// (<see cref="IMetalRuntime"/>) with zero-copy <c>MTLResourceStorageModeShared</c> buffers and
/// runtime-compiled MSL ports of all 7 ONNX compute kernels.
/// </summary>
internal sealed unsafe class MetalKernelExecutor : IDisposable
{
    private readonly IMetalRuntime _rt;
    private readonly IntPtr _device;
    private readonly IntPtr _commandQueue;
    private readonly IntPtr _library;
    private readonly IntPtr _psoElemBinary;
    private readonly IntPtr _psoElemUnary;
    private readonly IntPtr _psoGemm;
    private readonly IntPtr _psoConv2D;
    private readonly IntPtr _psoConv2DSimdgroup;
    private readonly IntPtr _psoRmsNorm;
    private readonly IntPtr _psoAttentionSdpa;
    private readonly IntPtr _psoAttentionSdpaSimdgroup;
    private readonly IntPtr _psoMatMul4Bit;

    private IntPtr _activeCmdBuf;
    private IntPtr _activeEncoder;
    private bool _disposed;

    public string DeviceName { get; }
    public bool IsUnifiedMemory { get; }
    public MTLGPUFamily HighestSupportedFamily { get; }
    public ulong ThreadExecutionWidth { get; }

    public static MetalKernelExecutor Create()
    {
        if (!OperatingSystem.IsMacOS())
        {
            throw new PlatformNotSupportedException(
                "Apple Metal GPU backend is only supported on macOS Apple Silicon hosts and is unavailable on this platform.");
        }

        return CreateMacOS();
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static MetalKernelExecutor CreateMacOS()
    {
        return new MetalKernelExecutor(MetalDriver.NativeRuntime);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private MetalKernelExecutor(IMetalRuntime runtime)
    {
        _rt = runtime;

        if (!_rt.IsAvailable || _rt.GetDeviceCount() <= 0)
        {
            throw new PlatformNotSupportedException("Apple Metal runtime or GPU device is unavailable on this host.");
        }

        try
        {
            _device = _rt.CreateDevice(0);
            if (_device == IntPtr.Zero)
            {
                throw new PlatformNotSupportedException("Metal CreateDevice(0) returned null.");
            }

            var props = _rt.GetDeviceProperties(_device);
            DeviceName = props.Name;
            IsUnifiedMemory = props.HasUnifiedMemory;
            HighestSupportedFamily = props.HighestSupportedFamily;

            _commandQueue = _rt.CreateCommandQueue(_device);
            _library = _rt.CompileLibrary(_device, MslKernelSource, out string? compileError);
            if (_library == IntPtr.Zero)
            {
                throw new InvalidOperationException(
                    $"Failed to compile Glacier.Onnx MSL kernel library: {compileError ?? "unknown Metal shader error"}");
            }

            _psoElemBinary = CreatePipeline("onnx_elem_binary");
            _psoElemUnary = CreatePipeline("onnx_elem_unary");
            _psoGemm = CreatePipeline("onnx_gemm");
            _psoConv2D = CreatePipeline("onnx_conv2d");
            _psoConv2DSimdgroup = CreatePipeline("onnx_conv2d_simdgroup");
            _psoRmsNorm = CreatePipeline("onnx_rmsnorm");
            _psoAttentionSdpa = CreatePipeline("onnx_attention_sdpa");
            _psoAttentionSdpaSimdgroup = CreatePipeline("onnx_attention_sdpa_simdgroup");
            _psoMatMul4Bit = CreatePipeline("onnx_matmul_4bit");

            ThreadExecutionWidth = _rt.GetThreadExecutionWidth(_psoRmsNorm);
        }
        catch
        {
            DisposeMacOS();
            throw;
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private IntPtr CreatePipeline(string name)
    {
        IntPtr fn = _rt.GetFunction(_library, name);
        if (fn == IntPtr.Zero)
        {
            throw new InvalidOperationException($"MSL kernel function '{name}' was not found in compiled library.");
        }

        try
        {
            IntPtr pso = _rt.CreateComputePipelineState(_device, fn, out string? error);
            if (pso == IntPtr.Zero)
            {
                throw new InvalidOperationException(
                    $"Failed to create Metal compute pipeline for '{name}': {error ?? "unknown error"}");
            }
            return pso;
        }
        finally
        {
            _rt.ReleaseObject(fn);
        }
    }

    public MetalDeviceBuffer AllocBytes(int byteLen)
    {
        if (!OperatingSystem.IsMacOS())
            throw new PlatformNotSupportedException("Apple Metal is only supported on macOS.");
        return AllocBytesMacOS(byteLen);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private MetalDeviceBuffer AllocBytesMacOS(int byteLen)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int allocLen = Math.Max(16, byteLen);
        IntPtr handle = _rt.CreateSharedBuffer(_device, (nuint)allocLen);
        IntPtr contents = _rt.GetBufferContents(handle);
        if (contents == IntPtr.Zero)
        {
            _rt.ReleaseObject(handle);
            throw new InvalidOperationException("Metal shared buffer returned null contents pointer.");
        }
        new Span<byte>((void*)contents, allocLen).Clear();
        return new MetalDeviceBuffer(handle, contents, allocLen);
    }

    public void FreeBuffer(MetalDeviceBuffer buffer)
    {
        if (!OperatingSystem.IsMacOS()) return;
        FreeBufferMacOS(buffer);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void FreeBufferMacOS(MetalDeviceBuffer buffer)
    {
        if (buffer.Handle == IntPtr.Zero) return;
        IntPtr h = buffer.Handle;
        buffer.Handle = IntPtr.Zero;
        buffer.Contents = IntPtr.Zero;
        buffer.ByteLength = 0;
        _rt.ReleaseObject(h);
    }

    public void UploadFloats(MetalDeviceBuffer dst, ReadOnlySpan<float> src)
    {
        if (src.IsEmpty) return;
        if (!OperatingSystem.IsMacOS())
            throw new PlatformNotSupportedException("Apple Metal is only supported on macOS.");
        UploadFloatsMacOS(dst, src);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void UploadFloatsMacOS(MetalDeviceBuffer dst, ReadOnlySpan<float> src)
    {
        int bytes = src.Length * sizeof(float);
        if (bytes > dst.ByteLength)
            throw new ArgumentOutOfRangeException(nameof(src), $"Upload size {bytes} exceeds Metal buffer capacity {dst.ByteLength}.");
        src.CopyTo(new Span<float>((void*)dst.Contents, src.Length));
    }

    public void UploadBytes(MetalDeviceBuffer dst, ReadOnlySpan<byte> src)
    {
        if (src.IsEmpty) return;
        if (!OperatingSystem.IsMacOS())
            throw new PlatformNotSupportedException("Apple Metal is only supported on macOS.");
        UploadBytesMacOS(dst, src);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void UploadBytesMacOS(MetalDeviceBuffer dst, ReadOnlySpan<byte> src)
    {
        if (src.Length > dst.ByteLength)
            throw new ArgumentOutOfRangeException(nameof(src), $"Upload size {src.Length} exceeds Metal buffer capacity {dst.ByteLength}.");
        src.CopyTo(new Span<byte>((void*)dst.Contents, src.Length));
    }

    public void DownloadFloats(MetalDeviceBuffer src, Span<float> dst)
    {
        if (dst.IsEmpty) return;
        if (!OperatingSystem.IsMacOS())
            throw new PlatformNotSupportedException("Apple Metal is only supported on macOS.");
        DownloadFloatsMacOS(src, dst);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void DownloadFloatsMacOS(MetalDeviceBuffer src, Span<float> dst)
    {
        int bytes = dst.Length * sizeof(float);
        if (bytes > src.ByteLength)
            throw new ArgumentOutOfRangeException(nameof(dst), $"Download size {bytes} exceeds Metal buffer capacity {src.ByteLength}.");
        new ReadOnlySpan<float>((void*)src.Contents, dst.Length).CopyTo(dst);
    }

    public void Synchronize()
    {
        if (!OperatingSystem.IsMacOS()) return;
        SynchronizeMacOS();
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void SynchronizeMacOS()
    {
        IntPtr enc = _activeEncoder;
        IntPtr cb = _activeCmdBuf;
        _activeEncoder = IntPtr.Zero;
        _activeCmdBuf = IntPtr.Zero;

        if (cb == IntPtr.Zero && enc == IntPtr.Zero) return;

        try
        {
            if (enc != IntPtr.Zero)
            {
                _rt.EndEncoding(enc);
            }

            if (cb != IntPtr.Zero)
            {
                _rt.Commit(cb);
                _rt.WaitUntilCompleted(cb);
            }
        }
        finally
        {
            try
            {
                ReleaseIfNonZero(enc);
            }
            finally
            {
                ReleaseIfNonZero(cb);
            }
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private IntPtr EnsureEncoder()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_activeCmdBuf == IntPtr.Zero)
        {
            _activeCmdBuf = _rt.CreateCommandBuffer(_commandQueue);
            _activeEncoder = _rt.CreateComputeCommandEncoder(_activeCmdBuf);
        }
        return _activeEncoder;
    }

    public void LaunchElemBinary(MetalDeviceBuffer a, MetalDeviceBuffer b, MetalDeviceBuffer c, int n, int bLen, int op)
    {
        if (n <= 0 || !OperatingSystem.IsMacOS()) return;
        LaunchElemBinaryMacOS(a, b, c, n, bLen, op);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void LaunchElemBinaryMacOS(MetalDeviceBuffer a, MetalDeviceBuffer b, MetalDeviceBuffer c, int n, int bLen, int op)
    {
        IntPtr enc = EnsureEncoder();
        var p = new ElemBinaryParams(n, bLen, op, 0);
        _rt.SetComputePipelineState(enc, _psoElemBinary);
        _rt.SetBuffer(enc, a.Handle, 0, 0);
        _rt.SetBuffer(enc, b.Handle, 0, 1);
        _rt.SetBuffer(enc, c.Handle, 0, 2);
        _rt.SetBytes(enc, MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)), 3);
        uint gx = (uint)((n + 255) / 256);
        _rt.DispatchThreadgroups(enc, new MTLSize(gx, 1, 1), new MTLSize(256, 1, 1));
    }

    public void LaunchElemUnary(MetalDeviceBuffer x, MetalDeviceBuffer y, int n, int act, float alpha)
    {
        if (n <= 0 || !OperatingSystem.IsMacOS()) return;
        LaunchElemUnaryMacOS(x, y, n, act, alpha);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void LaunchElemUnaryMacOS(MetalDeviceBuffer x, MetalDeviceBuffer y, int n, int act, float alpha)
    {
        IntPtr enc = EnsureEncoder();
        var p = new ElemUnaryParams(n, act, alpha, 0);
        _rt.SetComputePipelineState(enc, _psoElemUnary);
        _rt.SetBuffer(enc, x.Handle, 0, 0);
        _rt.SetBuffer(enc, y.Handle, 0, 1);
        _rt.SetBytes(enc, MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)), 2);
        uint gx = (uint)((n + 255) / 256);
        _rt.DispatchThreadgroups(enc, new MTLSize(gx, 1, 1), new MTLSize(256, 1, 1));
    }

    public void LaunchGemm(
        MetalDeviceBuffer a, MetalDeviceBuffer b, MetalDeviceBuffer bias, MetalDeviceBuffer c,
        int m, int k, int n, int transA, int transB,
        float alpha, float beta, int biasLen, int act)
    {
        if (m <= 0 || n <= 0 || !OperatingSystem.IsMacOS()) return;
        LaunchGemmMacOS(a, b, bias, c, m, k, n, transA, transB, alpha, beta, biasLen, act);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void LaunchGemmMacOS(
        MetalDeviceBuffer a, MetalDeviceBuffer b, MetalDeviceBuffer bias, MetalDeviceBuffer c,
        int m, int k, int n, int transA, int transB,
        float alpha, float beta, int biasLen, int act)
    {
        IntPtr enc = EnsureEncoder();
        var p = new GemmParams(m, k, n, transA, transB, alpha, beta, biasLen, act, 0, 0, 0);
        _rt.SetComputePipelineState(enc, _psoGemm);
        _rt.SetBuffer(enc, a.Handle, 0, 0);
        _rt.SetBuffer(enc, b.Handle, 0, 1);
        _rt.SetBuffer(enc, bias.Handle, 0, 2);
        _rt.SetBuffer(enc, c.Handle, 0, 3);
        _rt.SetBytes(enc, MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)), 4);
        uint gx = (uint)((n + 31) / 32);
        uint gy = (uint)((m + 31) / 32);
        _rt.DispatchThreadgroups(enc, new MTLSize(gx, gy, 1), new MTLSize(128, 1, 1));
    }

    public void LaunchConv2D(
        MetalDeviceBuffer x, MetalDeviceBuffer w, MetalDeviceBuffer bias, MetalDeviceBuffer y,
        int batch, int inC, int inH, int inW,
        int outC, int kH, int kW, int outH, int outW,
        int sH, int sW, int pT, int pL, int dH, int dW,
        int groups, int hasBias, int act)
    {
        if (batch <= 0 || outC <= 0 || outH <= 0 || outW <= 0 || !OperatingSystem.IsMacOS()) return;
        LaunchConv2DMacOS(
            x, w, bias, y,
            batch, inC, inH, inW, outC, kH, kW, outH, outW,
            sH, sW, pT, pL, dH, dW, groups, hasBias, act);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void LaunchConv2DMacOS(
        MetalDeviceBuffer x, MetalDeviceBuffer w, MetalDeviceBuffer bias, MetalDeviceBuffer y,
        int batch, int inC, int inH, int inW,
        int outC, int kH, int kW, int outH, int outW,
        int sH, int sW, int pT, int pL, int dH, int dW,
        int groups, int hasBias, int act)
    {
        IntPtr enc = EnsureEncoder();
        var p = new Conv2DParams(
            batch, inC, inH, inW,
            outC, kH, kW, outH, outW,
            sH, sW, pT, pL, dH, dW,
            groups, hasBias, act, 0, 0);
        bool useIm2ColSg = groups == 1 && outC >= 16 && (long)batch * outH * outW >= 16;
        if (useIm2ColSg)
        {
            _rt.SetComputePipelineState(enc, _psoConv2DSimdgroup);
            _rt.SetBuffer(enc, x.Handle, 0, 0);
            _rt.SetBuffer(enc, w.Handle, 0, 1);
            _rt.SetBuffer(enc, bias.Handle, 0, 2);
            _rt.SetBuffer(enc, y.Handle, 0, 3);
            _rt.SetBytes(enc, MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)), 4);
            uint totalM = (uint)(batch * outH * outW);
            uint gx = (uint)((outC + 31) / 32);
            uint gy = (uint)((totalM + 31) / 32);
            _rt.DispatchThreadgroups(enc, new MTLSize(gx, gy, 1), new MTLSize(128, 1, 1));
            return;
        }

        _rt.SetComputePipelineState(enc, _psoConv2D);
        _rt.SetBuffer(enc, x.Handle, 0, 0);
        _rt.SetBuffer(enc, w.Handle, 0, 1);
        _rt.SetBuffer(enc, bias.Handle, 0, 2);
        _rt.SetBuffer(enc, y.Handle, 0, 3);
        _rt.SetBytes(enc, MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)), 4);
        {
            uint gx = (uint)((outW + 15) / 16);
            uint gy = (uint)((outH + 15) / 16);
            uint gz = (uint)(batch * outC);
            _rt.DispatchThreadgroups(enc, new MTLSize(gx, gy, gz), new MTLSize(16, 16, 1));
        }
    }

    public void LaunchRmsNorm(MetalDeviceBuffer x, MetalDeviceBuffer scale, MetalDeviceBuffer y, int outer, int normSize, int scaleLen, float eps)
    {
        if (outer <= 0 || normSize <= 0 || !OperatingSystem.IsMacOS()) return;
        LaunchRmsNormMacOS(x, scale, y, outer, normSize, scaleLen, eps);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void LaunchRmsNormMacOS(MetalDeviceBuffer x, MetalDeviceBuffer scale, MetalDeviceBuffer y, int outer, int normSize, int scaleLen, float eps)
    {
        IntPtr enc = EnsureEncoder();
        var p = new RmsNormParams(outer, normSize, scaleLen, eps);
        _rt.SetComputePipelineState(enc, _psoRmsNorm);
        _rt.SetBuffer(enc, x.Handle, 0, 0);
        _rt.SetBuffer(enc, scale.Handle, 0, 1);
        _rt.SetBuffer(enc, y.Handle, 0, 2);
        _rt.SetBytes(enc, MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)), 3);
        _rt.DispatchThreadgroups(enc, new MTLSize((uint)outer, 1, 1), new MTLSize(256, 1, 1));
    }

    public void LaunchAttentionSdpa(
        MetalDeviceBuffer q, MetalDeviceBuffer k, MetalDeviceBuffer v, MetalDeviceBuffer output,
        int batch, int qHeads, int kvHeads, int qSeq, int kSeq, int headDim,
        float scale, int isCausal)
    {
        if (batch <= 0 || qHeads <= 0 || qSeq <= 0 || headDim <= 0 || !OperatingSystem.IsMacOS()) return;
        LaunchAttentionSdpaMacOS(q, k, v, output, batch, qHeads, kvHeads, qSeq, kSeq, headDim, scale, isCausal);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void LaunchAttentionSdpaMacOS(
        MetalDeviceBuffer q, MetalDeviceBuffer k, MetalDeviceBuffer v, MetalDeviceBuffer output,
        int batch, int qHeads, int kvHeads, int qSeq, int kSeq, int headDim,
        float scale, int isCausal)
    {
        IntPtr enc = EnsureEncoder();
        var p = new AttentionParams(batch, qHeads, kvHeads, qSeq, kSeq, headDim, scale, isCausal);
        if (headDim <= 128 && (headDim & 7) == 0 && kSeq >= 16)
        {
            _rt.SetComputePipelineState(enc, _psoAttentionSdpaSimdgroup);
            _rt.SetBuffer(enc, q.Handle, 0, 0);
            _rt.SetBuffer(enc, k.Handle, 0, 1);
            _rt.SetBuffer(enc, v.Handle, 0, 2);
            _rt.SetBuffer(enc, output.Handle, 0, 3);
            _rt.SetBytes(enc, MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)), 4);
            uint gx = (uint)((qSeq + 31) / 32);
            _rt.DispatchThreadgroups(enc, new MTLSize(gx, (uint)(batch * qHeads), 1), new MTLSize(128, 1, 1));
            return;
        }

        int threads = 32;
        while (threads < headDim && threads < 256) threads <<= 1;
        _rt.SetComputePipelineState(enc, _psoAttentionSdpa);
        _rt.SetBuffer(enc, q.Handle, 0, 0);
        _rt.SetBuffer(enc, k.Handle, 0, 1);
        _rt.SetBuffer(enc, v.Handle, 0, 2);
        _rt.SetBuffer(enc, output.Handle, 0, 3);
        _rt.SetBytes(enc, MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)), 4);
        _rt.DispatchThreadgroups(enc, new MTLSize((uint)qSeq, (uint)(batch * qHeads), 1), new MTLSize((uint)threads, 1, 1));
    }

    public void LaunchMatMul4Bit(
        MetalDeviceBuffer a, MetalDeviceBuffer bPacked, MetalDeviceBuffer scales, MetalDeviceBuffer c,
        int m, int k, int n, int blockSize, int blocksPerCol, int blobBytes)
    {
        if (m <= 0 || n <= 0 || !OperatingSystem.IsMacOS()) return;
        LaunchMatMul4BitMacOS(a, bPacked, scales, c, m, k, n, blockSize, blocksPerCol, blobBytes);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void LaunchMatMul4BitMacOS(
        MetalDeviceBuffer a, MetalDeviceBuffer bPacked, MetalDeviceBuffer scales, MetalDeviceBuffer c,
        int m, int k, int n, int blockSize, int blocksPerCol, int blobBytes)
    {
        IntPtr enc = EnsureEncoder();
        var p = new MatMul4BitParams(m, k, n, blockSize, blocksPerCol, blobBytes, 0, 0);
        _rt.SetComputePipelineState(enc, _psoMatMul4Bit);
        _rt.SetBuffer(enc, a.Handle, 0, 0);
        _rt.SetBuffer(enc, bPacked.Handle, 0, 1);
        _rt.SetBuffer(enc, scales.Handle, 0, 2);
        _rt.SetBuffer(enc, c.Handle, 0, 3);
        _rt.SetBytes(enc, MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)), 4);
        uint gx = (uint)((n + 127) / 128);
        _rt.DispatchThreadgroups(enc, new MTLSize(gx, (uint)m, 1), new MTLSize(128, 1, 1));
    }

    public void Dispose()
    {
        if (!OperatingSystem.IsMacOS()) return;
        DisposeMacOS();
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void DisposeMacOS()
    {
        if (_disposed) return;
        _disposed = true;

        IntPtr enc = _activeEncoder;
        IntPtr cb = _activeCmdBuf;
        _activeEncoder = IntPtr.Zero;
        _activeCmdBuf = IntPtr.Zero;

        try
        {
            if (enc != IntPtr.Zero)
            {
                _rt.EndEncoding(enc);
            }
        }
        catch
        {
            // Ignore EndEncoding errors during teardown.
        }
        finally
        {
            try
            {
                ReleaseIfNonZero(enc);
            }
            catch
            {
                // Ignore errors during teardown.
            }
            finally
            {
                try
                {
                    ReleaseIfNonZero(cb);
                }
                catch
                {
                    // Ignore errors during teardown.
                }
            }
        }

        ReleaseIfNonZero(_psoMatMul4Bit);
        ReleaseIfNonZero(_psoAttentionSdpaSimdgroup);
        ReleaseIfNonZero(_psoAttentionSdpa);
        ReleaseIfNonZero(_psoRmsNorm);
        ReleaseIfNonZero(_psoConv2DSimdgroup);
        ReleaseIfNonZero(_psoConv2D);
        ReleaseIfNonZero(_psoGemm);
        ReleaseIfNonZero(_psoElemUnary);
        ReleaseIfNonZero(_psoElemBinary);
        ReleaseIfNonZero(_library);
        ReleaseIfNonZero(_commandQueue);
        ReleaseIfNonZero(_device);
    }

    [SupportedOSPlatform("macos")]
    private void ReleaseIfNonZero(IntPtr handle)
    {
        if (handle != IntPtr.Zero)
        {
            _rt.ReleaseObject(handle);
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly struct ElemBinaryParams(int n, int bLen, int op, int pad)
    {
        public readonly int N = n;
        public readonly int BLen = bLen;
        public readonly int Op = op;
        public readonly int Pad = pad;
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly struct ElemUnaryParams(int n, int act, float alpha, int pad)
    {
        public readonly int N = n;
        public readonly int Act = act;
        public readonly float Alpha = alpha;
        public readonly int Pad = pad;
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly struct GemmParams(
        int m, int k, int n, int transA, int transB,
        float alpha, float beta, int biasLen, int act, int p0, int p1, int p2)
    {
        public readonly int M = m;
        public readonly int K = k;
        public readonly int N = n;
        public readonly int TransA = transA;
        public readonly int TransB = transB;
        public readonly float Alpha = alpha;
        public readonly float Beta = beta;
        public readonly int BiasLen = biasLen;
        public readonly int Act = act;
        public readonly int P0 = p0;
        public readonly int P1 = p1;
        public readonly int P2 = p2;
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly struct Conv2DParams(
        int batch, int inC, int inH, int inW,
        int outC, int kH, int kW, int outH, int outW,
        int sH, int sW, int pT, int pL, int dH, int dW,
        int groups, int hasBias, int act, int p0, int p1)
    {
        public readonly int Batch = batch;
        public readonly int InC = inC;
        public readonly int InH = inH;
        public readonly int InW = inW;
        public readonly int OutC = outC;
        public readonly int KH = kH;
        public readonly int KW = kW;
        public readonly int OutH = outH;
        public readonly int OutW = outW;
        public readonly int SH = sH;
        public readonly int SW = sW;
        public readonly int PT = pT;
        public readonly int PL = pL;
        public readonly int DH = dH;
        public readonly int DW = dW;
        public readonly int Groups = groups;
        public readonly int HasBias = hasBias;
        public readonly int Act = act;
        public readonly int P0 = p0;
        public readonly int P1 = p1;
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly struct RmsNormParams(int outer, int normSize, int scaleLen, float eps)
    {
        public readonly int Outer = outer;
        public readonly int NormSize = normSize;
        public readonly int ScaleLen = scaleLen;
        public readonly float Eps = eps;
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly struct AttentionParams(
        int batch, int qHeads, int kvHeads, int qSeq, int kSeq, int headDim, float scale, int isCausal)
    {
        public readonly int Batch = batch;
        public readonly int QHeads = qHeads;
        public readonly int KvHeads = kvHeads;
        public readonly int QSeq = qSeq;
        public readonly int KSeq = kSeq;
        public readonly int HeadDim = headDim;
        public readonly float Scale = scale;
        public readonly int IsCausal = isCausal;
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly struct MatMul4BitParams(
        int m, int k, int n, int blockSize, int blocksPerCol, int blobBytes, int p0, int p1)
    {
        public readonly int M = m;
        public readonly int K = k;
        public readonly int N = n;
        public readonly int BlockSize = blockSize;
        public readonly int BlocksPerCol = blocksPerCol;
        public readonly int BlobBytes = blobBytes;
        public readonly int P0 = p0;
        public readonly int P1 = p1;
    }

    internal const string MslKernelSource = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>
        using namespace metal;

        static inline float erf_approx(float x) {
            float sign = x < 0.0f ? -1.0f : 1.0f;
            float ax = fabs(x);
            float t = 1.0f / (1.0f + 0.3275911f * ax);
            float poly = (((((1.061405429f * t) - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
            float y = 1.0f - poly * exp(-ax * ax);
            return sign * y;
        }

        static inline float apply_act(float v, int act) {
            if (act == 1) return max(v, 0.0f);
            if (act == 2) return clamp(v, 0.0f, 6.0f);
            if (act == 3) return v / (1.0f + exp(-v));
            if (act == 4) return 0.5f * v * (1.0f + erf_approx(v * 0.70710678f));
            if (act == 5) return 1.0f / (1.0f + exp(-v));
            if (act == 6) return tanh(v);
            return v;
        }

        struct ElemBinaryParams {
            int n;
            int bLen;
            int op;
            int pad;
        };

        struct ElemUnaryParams {
            int n;
            int act;
            float alpha;
            int pad;
        };

        struct GemmParams {
            int m;
            int k;
            int n;
            int transA;
            int transB;
            float alpha;
            float beta;
            int biasLen;
            int act;
            int p0;
            int p1;
            int p2;
        };

        struct Conv2DParams {
            int batch;
            int inC;
            int inH;
            int inW;
            int outC;
            int kH;
            int kW;
            int outH;
            int outW;
            int sH;
            int sW;
            int pT;
            int pL;
            int dH;
            int dW;
            int groups;
            int hasBias;
            int act;
            int p0;
            int p1;
        };

        struct RmsNormParams {
            int outer;
            int normSize;
            int scaleLen;
            float eps;
        };

        struct AttentionParams {
            int batch;
            int qHeads;
            int kvHeads;
            int qSeq;
            int kSeq;
            int headDim;
            float scale;
            int isCausal;
        };

        struct MatMul4BitParams {
            int m;
            int k;
            int n;
            int blockSize;
            int blocksPerCol;
            int blobBytes;
            int p0;
            int p1;
        };

        kernel void onnx_elem_binary(
            device const float* a [[buffer(0)]],
            device const float* b [[buffer(1)]],
            device float* c [[buffer(2)]],
            constant ElemBinaryParams& p [[buffer(3)]],
            uint3 gid [[thread_position_in_grid]])
        {
            int idx = (int)gid.x;
            if (idx >= p.n || p.bLen <= 0) return;
            float av = a[idx];
            float bv = p.bLen == 1 ? b[0] : b[idx % p.bLen];
            if (p.op == 0) c[idx] = av + bv;
            else if (p.op == 1) c[idx] = av - bv;
            else if (p.op == 2) c[idx] = av * bv;
            else c[idx] = av / bv;
        }

        kernel void onnx_elem_unary(
            device const float* x [[buffer(0)]],
            device float* y [[buffer(1)]],
            constant ElemUnaryParams& p [[buffer(2)]],
            uint3 gid [[thread_position_in_grid]])
        {
            int idx = (int)gid.x;
            if (idx >= p.n) return;
            float v = x[idx];
            if (p.act == 7) {
                y[idx] = v >= 0.0f ? v : v * p.alpha;
                return;
            }
            y[idx] = apply_act(v, p.act);
        }

        // 32x32 tiled simdgroup_matrix<float, 8, 8> ONNX GEMM (128 threads = 4 simdgroups, acc[2][2], 5,888 B TG memory).
        kernel void onnx_gemm(
            device const float* a [[buffer(0)]],
            device const float* b [[buffer(1)]],
            device const float* bias [[buffer(2)]],
            device float* c [[buffer(3)]],
            constant GemmParams& p [[buffer(4)]],
            uint3 tgId [[threadgroup_position_in_grid]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]])
        {
            constexpr uint BM = 32u;
            constexpr uint BN = 32u;
            constexpr uint BK = 16u;
            constexpr uint SA_STRIDE = 20u;
            constexpr uint SB_STRIDE = 36u;
            threadgroup float tileA[BM * SA_STRIDE];
            threadgroup float tileB[BK * SB_STRIDE];
            threadgroup float tileOut[4u * 64u];

            uint blockRow = tgId.y * BM;
            uint blockCol = tgId.x * BN;
            uint sgRow = (simdId >> 1) * 16u;
            uint sgCol = (simdId & 1u) * 16u;

            simdgroup_matrix<float, 8, 8> acc[2][2];
            for (uint ti = 0; ti < 2u; ++ti)
                for (uint tj = 0; tj < 2u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            int m = p.m, k = p.k, n = p.n;
            bool fastAB = (p.transA == 0) && (p.transB == 0) &&
                          (int(blockRow + BM) <= m) && (int(blockCol + BN) <= n) &&
                          ((k & 3) == 0) && ((n & 3) == 0);

            for (int kBase = 0; kBase < k; kBase += int(BK)) {
                if (fastAB && kBase + int(BK) <= k) {
                    uint rA = tidLinear >> 2;
                    uint cA = (tidLinear & 3u) << 2;
                    float4 va = *(device const float4*)(a + ulong(int(blockRow + rA)) * uint(k) + uint(kBase) + cA);
                    threadgroup float* da = tileA + rA * SA_STRIDE + cA;
                    da[0] = va.x; da[1] = va.y; da[2] = va.z; da[3] = va.w;

                    uint rB = tidLinear >> 3;
                    uint cB = (tidLinear & 7u) << 2;
                    float4 vb = *(device const float4*)(b + ulong(uint(kBase) + rB) * uint(n) + blockCol + cB);
                    threadgroup float* db = tileB + rB * SB_STRIDE + cB;
                    db[0] = vb.x; db[1] = vb.y; db[2] = vb.z; db[3] = vb.w;
                } else {
                    for (uint idx = tidLinear; idx < BM * BK; idx += 128u) {
                        uint rA = idx >> 4;
                        uint cA = idx & 15u;
                        int gr = int(blockRow + rA);
                        int gc = kBase + int(cA);
                        float v = 0.0f;
                        if (gr < m && gc < k) {
                            v = (p.transA != 0) ? a[gc * m + gr] : a[gr * k + gc];
                        }
                        tileA[rA * SA_STRIDE + cA] = v;
                    }
                    for (uint idx = tidLinear; idx < BK * BN; idx += 128u) {
                        uint rB = idx >> 5;
                        uint cB = idx & 31u;
                        int gr = kBase + int(rB);
                        int gc = int(blockCol + cB);
                        float v = 0.0f;
                        if (gr < k && gc < n) {
                            v = (p.transB != 0) ? b[gc * k + gr] : b[gr * n + gc];
                        }
                        tileB[rB * SB_STRIDE + cB] = v;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < BK; kk += 8u) {
                    simdgroup_matrix<float, 8, 8> fragA[2];
                    simdgroup_matrix<float, 8, 8> fragB[2];
                    for (uint ti = 0; ti < 2u; ++ti)
                        simdgroup_load(fragA[ti], &tileA[(sgRow + ti * 8u) * SA_STRIDE + kk], SA_STRIDE);
                    for (uint tj = 0; tj < 2u; ++tj)
                        simdgroup_load(fragB[tj], &tileB[kk * SB_STRIDE + sgCol + tj * 8u], SB_STRIDE);
                    for (uint ti = 0; ti < 2u; ++ti)
                        for (uint tj = 0; tj < 2u; ++tj)
                            simdgroup_multiply_accumulate(acc[ti][tj], fragA[ti], fragB[tj], acc[ti][tj]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            bool fullMN = (int(blockRow + BM) <= m) && (int(blockCol + BN) <= n);
            if (fullMN && p.alpha == 1.0f && p.biasLen == 0 && p.act == 0) {
                for (uint ti = 0; ti < 2u; ++ti)
                    for (uint tj = 0; tj < 2u; ++tj)
                        simdgroup_store(acc[ti][tj], &c[ulong(blockRow + sgRow + ti * 8u) * uint(n) + blockCol + sgCol + tj * 8u], uint(n));
            } else {
                threadgroup float* sgOut = &tileOut[simdId * 64u];
                uint lane = tidLinear & 31u;
                for (uint ti = 0; ti < 2u; ++ti) {
                    for (uint tj = 0; tj < 2u; ++tj) {
                        simdgroup_store(acc[ti][tj], sgOut, 8u);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        int baseR = int(blockRow + sgRow + ti * 8u);
                        int baseC = int(blockCol + sgCol + tj * 8u);
                        for (uint e = lane; e < 64u; e += 32u) {
                            int row = baseR + int(e >> 3);
                            int col = baseC + int(e & 7u);
                            if (row < m && col < n) {
                                float val = p.alpha * sgOut[e];
                                if (p.biasLen > 0) {
                                    float bv = (p.biasLen == n) ? bias[col] : (p.biasLen == 1 ? bias[0] : bias[row * n + col]);
                                    val += p.beta * bv;
                                }
                                c[row * n + col] = apply_act(val, p.act);
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }

        // Implicit im2col simdgroup_matrix Conv2D for groups==1 (BM=32 spatial, BN=32 outC, BK=16, 5,888 B TG memory).
        kernel void onnx_conv2d_simdgroup(
            device const float* x [[buffer(0)]],
            device const float* w [[buffer(1)]],
            device const float* bias [[buffer(2)]],
            device float* y [[buffer(3)]],
            constant Conv2DParams& p [[buffer(4)]],
            uint3 tgId [[threadgroup_position_in_grid]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]])
        {
            constexpr uint BM = 32u;
            constexpr uint BN = 32u;
            constexpr uint BK = 16u;
            constexpr uint SX_STRIDE = 20u;
            constexpr uint SW_STRIDE = 36u;
            threadgroup float tileX[BM * SX_STRIDE];
            threadgroup float tileW[BK * SW_STRIDE];
            threadgroup float tileOut[4u * 64u];

            int spatialHW = p.outH * p.outW;
            int totalM = p.batch * spatialHW;
            int kHW = p.kH * p.kW;
            int totalK = p.inC * kHW;

            uint blockM = tgId.y * BM;
            uint blockN = tgId.x * BN;
            uint sgRow = (simdId >> 1) * 16u;
            uint sgCol = (simdId & 1u) * 16u;

            simdgroup_matrix<float, 8, 8> acc[2][2];
            for (uint ti = 0; ti < 2u; ++ti)
                for (uint tj = 0; tj < 2u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (int kBase = 0; kBase < totalK; kBase += int(BK)) {
                for (uint idx = tidLinear; idx < BM * BK; idx += 128u) {
                    uint rm = idx >> 4;
                    uint ck = idx & 15u;
                    int mi = int(blockM + rm);
                    int ki = kBase + int(ck);
                    float xv = 0.0f;
                    if (mi < totalM && ki < totalK) {
                        int ni = mi / spatialHW;
                        int hw = mi - ni * spatialHW;
                        int oh = hw / p.outW;
                        int ow = hw - oh * p.outW;
                        int ic = ki / kHW;
                        int rHW = ki - ic * kHW;
                        int kh = rHW / p.kW;
                        int kw = rHW - kh * p.kW;
                        int ih = oh * p.sH - p.pT + kh * p.dH;
                        int iw = ow * p.sW - p.pL + kw * p.dW;
                        if ((uint)ih < (uint)p.inH && (uint)iw < (uint)p.inW) {
                            xv = x[((ni * p.inC + ic) * p.inH + ih) * p.inW + iw];
                        }
                    }
                    tileX[rm * SX_STRIDE + ck] = xv;
                }
                for (uint idx = tidLinear; idx < BK * BN; idx += 128u) {
                    uint rk = idx >> 5;
                    uint cn = idx & 31u;
                    int ki = kBase + int(rk);
                    int oc = int(blockN + cn);
                    float wv = 0.0f;
                    if (ki < totalK && oc < p.outC) {
                        wv = w[oc * totalK + ki];
                    }
                    tileW[rk * SW_STRIDE + cn] = wv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < BK; kk += 8u) {
                    simdgroup_matrix<float, 8, 8> fragX[2];
                    simdgroup_matrix<float, 8, 8> fragW[2];
                    for (uint ti = 0; ti < 2u; ++ti)
                        simdgroup_load(fragX[ti], &tileX[(sgRow + ti * 8u) * SX_STRIDE + kk], SX_STRIDE);
                    for (uint tj = 0; tj < 2u; ++tj)
                        simdgroup_load(fragW[tj], &tileW[kk * SW_STRIDE + sgCol + tj * 8u], SW_STRIDE);
                    for (uint ti = 0; ti < 2u; ++ti)
                        for (uint tj = 0; tj < 2u; ++tj)
                            simdgroup_multiply_accumulate(acc[ti][tj], fragX[ti], fragW[tj], acc[ti][tj]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            threadgroup float* sgOut = &tileOut[simdId * 64u];
            uint lane = tidLinear & 31u;
            for (uint ti = 0; ti < 2u; ++ti) {
                for (uint tj = 0; tj < 2u; ++tj) {
                    simdgroup_store(acc[ti][tj], sgOut, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    int baseM = int(blockM + sgRow + ti * 8u);
                    int baseOC = int(blockN + sgCol + tj * 8u);
                    for (uint e = lane; e < 64u; e += 32u) {
                        int mi = baseM + int(e >> 3);
                        int oc = baseOC + int(e & 7u);
                        if (mi < totalM && oc < p.outC) {
                            int ni = mi / spatialHW;
                            int hw = mi - ni * spatialHW;
                            float sum = sgOut[e] + (p.hasBias != 0 ? bias[oc] : 0.0f);
                            y[(ni * p.outC + oc) * spatialHW + hw] = apply_act(sum, p.act);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        kernel void onnx_conv2d(
            device const float* x [[buffer(0)]],
            device const float* w [[buffer(1)]],
            device const float* bias [[buffer(2)]],
            device float* y [[buffer(3)]],
            constant Conv2DParams& p [[buffer(4)]],
            uint3 tgId [[threadgroup_position_in_grid]],
            uint3 tid [[thread_position_in_threadgroup]],
            uint3 tpg [[threads_per_threadgroup]])
        {
            int ow = (int)(tgId.x * tpg.x + tid.x);
            int oh = (int)(tgId.y * tpg.y + tid.y);
            int nc = (int)tgId.z;
            if (ow >= p.outW || oh >= p.outH || p.outC <= 0 || p.groups <= 0 || p.groups > p.outC) return;

            int oc = nc % p.outC;
            int ni = nc / p.outC;
            if (ni >= p.batch) return;

            int outCPerG = p.outC / p.groups;
            int inCPerG = p.inC / p.groups;
            int g = oc / outCPerG;
            int inCStart = g * inCPerG;

            float sum = p.hasBias != 0 ? bias[oc] : 0.0f;
            for (int ic = 0; ic < inCPerG; ic++) {
                int cIdx = inCStart + ic;
                for (int kh = 0; kh < p.kH; kh++) {
                    int ih = oh * p.sH - p.pT + kh * p.dH;
                    if ((uint)ih >= (uint)p.inH) continue;
                    for (int kw = 0; kw < p.kW; kw++) {
                        int iw = ow * p.sW - p.pL + kw * p.dW;
                        if ((uint)iw < (uint)p.inW) {
                            float xv = x[((ni * p.inC + cIdx) * p.inH + ih) * p.inW + iw];
                            float wv = w[((oc * inCPerG + ic) * p.kH + kh) * p.kW + kw];
                            sum = fma(xv, wv, sum);
                        }
                    }
                }
            }
            y[((ni * p.outC + oc) * p.outH + oh) * p.outW + ow] = apply_act(sum, p.act);
        }

        kernel void onnx_rmsnorm(
            device const float* x [[buffer(0)]],
            device const float* scale [[buffer(1)]],
            device float* y [[buffer(2)]],
            constant RmsNormParams& p [[buffer(3)]],
            uint3 tgId [[threadgroup_position_in_grid]],
            uint3 tid [[thread_position_in_threadgroup]],
            uint3 tpg [[threads_per_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint numSg [[simdgroups_per_threadgroup]])
        {
            int row = (int)tgId.x;
            if (row >= p.outer || p.normSize <= 0 || p.scaleLen <= 0) return;

            threadgroup float sSimd[32];
            int baseOff = row * p.normSize;
            float localSum = 0.0f;
            for (int i = (int)tid.x; i < p.normSize; i += (int)tpg.x) {
                float v = x[baseOff + i];
                localSum = fma(v, v, localSum);
            }

            float sgSum = simd_sum(localSum);
            if (lane == 0) {
                sSimd[sg] = sgSum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float total = 0.0f;
            for (uint s = 0; s < numSg; s++) {
                total += sSimd[s];
            }

            float invRms = rsqrt(total / (float)p.normSize + p.eps);
            for (int i = (int)tid.x; i < p.normSize; i += (int)tpg.x) {
                float sc = p.scaleLen == 1 ? scale[0] : scale[i % p.scaleLen];
                y[baseOff + i] = x[baseOff + i] * invRms * sc;
            }
        }

        kernel void onnx_attention_sdpa(
            device const float* q [[buffer(0)]],
            device const float* k [[buffer(1)]],
            device const float* v [[buffer(2)]],
            device float* out [[buffer(3)]],
            constant AttentionParams& p [[buffer(4)]],
            uint3 tgId [[threadgroup_position_in_grid]],
            uint3 tid [[thread_position_in_threadgroup]],
            uint3 tpg [[threads_per_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]],
            uint numSg [[simdgroups_per_threadgroup]])
        {
            if (p.batch <= 0 || p.qHeads <= 0 || p.qSeq <= 0 || p.headDim <= 0) return;

            int qs = (int)tgId.x;
            int bh = (int)tgId.y;
            int qh = bh % p.qHeads;
            int b = bh / p.qHeads;
            if (b >= p.batch || qs >= p.qSeq) return;

            int kvHeads = p.kvHeads > 0 ? p.kvHeads : 1;
            int groupSize = p.qHeads / kvHeads;
            int kvh = qh / (groupSize > 0 ? groupSize : 1);

            int qOff = ((b * p.qHeads + qh) * p.qSeq + qs) * p.headDim;
            int kvBase = (b * kvHeads + kvh) * p.kSeq * p.headDim;

            threadgroup float sSimd[32];
            int limit = p.isCausal != 0 ? (qs + 1 < p.kSeq ? qs + 1 : p.kSeq) : p.kSeq;
            int stride = (int)tpg.x;
            int chunks = (p.headDim + stride - 1) / stride;

            if (chunks <= 8) {
                float rowMax = -INFINITY;
                float rowSum = 0.0f;
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

                for (int ks = 0; ks < limit; ks++) {
                    int kOff = kvBase + ks * p.headDim;
                    float partial = 0.0f;
                    for (int d = (int)tid.x; d < p.headDim; d += stride) {
                        partial = fma(q[qOff + d], k[kOff + d], partial);
                    }
                    float sgSum = simd_sum(partial);
                    if (lane == 0) {
                        sSimd[sg] = sgSum;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    float dot = 0.0f;
                    for (uint s = 0; s < numSg; s++) {
                        dot += sSimd[s];
                    }

                    float score = dot * p.scale;
                    float newMax = max(rowMax, score);
                    float alpha = (rowMax == -INFINITY) ? 0.0f : exp(rowMax - newMax);
                    float pr = (score == -INFINITY) ? 0.0f : exp(score - newMax);

                    for (int c = 0; c < chunks; c++) {
                        int d = (int)tid.x + c * stride;
                        if (d < p.headDim) {
                            acc[c] = acc[c] * alpha + pr * v[kOff + d];
                        }
                    }
                    rowSum = rowSum * alpha + pr;
                    rowMax = newMax;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                for (int c = 0; c < chunks; c++) {
                    int d = (int)tid.x + c * stride;
                    if (d < p.headDim) {
                        out[qOff + d] = rowSum > 0.0f ? acc[c] / rowSum : 0.0f;
                    }
                }
            } else {
                // Arbitrary headDim > 8 * tpg.x (> 2048) tiled streaming fallback; threadgroup memory stays 128 B.
                for (int tileBase = 0; tileBase < p.headDim; tileBase += stride) {
                    int outD = tileBase + (int)tid.x;
                    float rowMax = -INFINITY;
                    float rowSum = 0.0f;
                    float acc = 0.0f;

                    for (int ks = 0; ks < limit; ks++) {
                        int kOff = kvBase + ks * p.headDim;
                        float partial = 0.0f;
                        for (int d = (int)tid.x; d < p.headDim; d += stride) {
                            partial = fma(q[qOff + d], k[kOff + d], partial);
                        }
                        float sgSum = simd_sum(partial);
                        if (lane == 0) {
                            sSimd[sg] = sgSum;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        float dot = 0.0f;
                        for (uint s = 0; s < numSg; s++) {
                            dot += sSimd[s];
                        }

                        float score = dot * p.scale;
                        float newMax = max(rowMax, score);
                        float alpha = (rowMax == -INFINITY) ? 0.0f : exp(rowMax - newMax);
                        float pr = (score == -INFINITY) ? 0.0f : exp(score - newMax);

                        if (outD < p.headDim) {
                            acc = acc * alpha + pr * v[kOff + outD];
                        }
                        rowSum = rowSum * alpha + pr;
                        rowMax = newMax;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    if (outD < p.headDim) {
                        out[qOff + outD] = rowSum > 0.0f ? acc / rowSum : 0.0f;
                    }
                }
            }
        }

        // Tiled simdgroup_matrix SDPA attention (BR=32, BC=16, D <= 128, D % 8 == 0, 21,248 B TG memory).
        kernel void onnx_attention_sdpa_simdgroup(
            device const float* q [[buffer(0)]],
            device const float* k [[buffer(1)]],
            device const float* v [[buffer(2)]],
            device float* out [[buffer(3)]],
            constant AttentionParams& p [[buffer(4)]],
            uint3 tgId [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]])
        {
            constexpr uint BR = 32u;
            constexpr uint BC = 16u;
            constexpr uint KT_STRIDE = 20u;
            constexpr uint V_STRIDE = 132u;
            constexpr uint S_STRIDE = 20u;

            threadgroup float s_Kt[128u * KT_STRIDE];
            threadgroup float s_V[BC * V_STRIDE];
            threadgroup float s_S[4u * 8u * S_STRIDE];

            if (p.batch <= 0 || p.qHeads <= 0 || p.qSeq <= 0 || p.kSeq <= 0 || p.headDim <= 0 || p.headDim > 128) return;
            uint bh = tgId.y;
            uint qHeads = uint(p.qHeads);
            uint kvHeads = uint(p.kvHeads > 0 ? p.kvHeads : 1);
            uint qh = bh % qHeads;
            uint b = bh / qHeads;
            if (b >= uint(p.batch)) return;

            uint groupSize = max(1u, qHeads / kvHeads);
            uint kvh = qh / groupSize;
            uint D = uint(p.headDim);
            uint dBlocks = D >> 3;
            uint qSeq = uint(p.qSeq);
            uint kSeq = uint(p.kSeq);

            device const float* qBase = q + (ulong(b) * qHeads + qh) * qSeq * D;
            device const float* kBase = k + (ulong(b) * kvHeads + kvh) * kSeq * D;
            device const float* vBase = v + (ulong(b) * kvHeads + kvh) * kSeq * D;
            device float* oBase = out + (ulong(b) * qHeads + qh) * qSeq * D;

            uint qBlockStart = tgId.x * BR;
            uint qSgStart = qBlockStart + simdId * 8u;

            simdgroup_matrix<float, 8, 8> qFrag[16];
            simdgroup_matrix<float, 8, 8> oAcc[16];
            for (uint db = 0; db < dBlocks; ++db) {
                oAcc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }

            for (uint halfIdx = 0; halfIdx < 2u; ++halfIdx) {
                uint rowBase = qBlockStart + halfIdx * 16u;
                uint totalQ = 16u * D;
                for (uint idx = tid; idx < totalQ; idx += 128u) {
                    uint r = idx / D;
                    uint c = idx - r * D;
                    uint qr = rowBase + r;
                    s_V[r * V_STRIDE + c] = (qr < qSeq) ? qBase[ulong(qr) * D + c] : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if ((simdId >> 1) == halfIdx) {
                    uint localRow = (simdId & 1u) * 8u;
                    for (uint db = 0; db < dBlocks; ++db) {
                        simdgroup_load(qFrag[db], &s_V[localRow * V_STRIDE + db * 8u], V_STRIDE);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            threadgroup float* myS = &s_S[simdId * (8u * S_STRIDE)];
            uint rowInSg = lane >> 2;
            uint subLane = lane & 3u;
            uint qRow = qSgStart + rowInSg;
            uint cBase = subLane * 4u;
            float m_prev = -INFINITY;
            float l_prev = 0.0f;

            uint blockMaxQ = min(qBlockStart + BR - 1u, qSeq - 1u);
            uint maxK = (p.isCausal != 0) ? min(kSeq, blockMaxQ + 1u) : kSeq;

            for (uint kStart = 0; kStart < maxK; kStart += BC) {
                uint tileLen = min(BC, maxK - kStart);
                uint totalKV = BC * D;
                for (uint idx = tid; idx < totalKV; idx += 128u) {
                    uint j = idx / D;
                    uint d = idx - j * D;
                    s_Kt[d * KT_STRIDE + j] = (j < tileLen) ? kBase[ulong(kStart + j) * D + d] : 0.0f;
                    s_V[j * V_STRIDE + d] = (j < tileLen) ? vBase[ulong(kStart + j) * D + d] : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_matrix<float, 8, 8> sFrag0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> sFrag1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint db = 0; db < dBlocks; ++db) {
                    simdgroup_matrix<float, 8, 8> k0, k1;
                    simdgroup_load(k0, &s_Kt[(db * 8u) * KT_STRIDE], KT_STRIDE);
                    simdgroup_load(k1, &s_Kt[(db * 8u) * KT_STRIDE + 8u], KT_STRIDE);
                    simdgroup_multiply_accumulate(sFrag0, qFrag[db], k0, sFrag0);
                    simdgroup_multiply_accumulate(sFrag1, qFrag[db], k1, sFrag1);
                }

                simdgroup_store(sFrag0, myS, S_STRIDE);
                simdgroup_store(sFrag1, myS + 8u, S_STRIDE);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                float sVals[4];
                float m_tile = -INFINITY;
                for (uint u = 0; u < 4u; ++u) {
                    uint j = cBase + u;
                    float s = -INFINITY;
                    if (j < tileLen && qRow < qSeq && (p.isCausal == 0 || kStart + j <= qRow)) {
                        s = myS[rowInSg * S_STRIDE + j] * p.scale;
                    }
                    sVals[u] = s;
                    m_tile = fmax(m_tile, s);
                }
                m_tile = fmax(m_tile, simd_shuffle_xor(m_tile, 1u));
                m_tile = fmax(m_tile, simd_shuffle_xor(m_tile, 2u));

                float m_new = fmax(m_prev, m_tile);
                float alpha = (!isfinite(m_prev) || !isfinite(m_new)) ? 0.0f : exp(m_prev - m_new);
                float l_tile = 0.0f;
                for (uint u = 0; u < 4u; ++u) {
                    float pr = (!isfinite(sVals[u]) || !isfinite(m_new)) ? 0.0f : exp(sVals[u] - m_new);
                    myS[rowInSg * S_STRIDE + cBase + u] = pr;
                    l_tile += pr;
                }
                l_tile += simd_shuffle_xor(l_tile, 1u);
                l_tile += simd_shuffle_xor(l_tile, 2u);
                l_prev = alpha * l_prev + l_tile;
                m_prev = m_new;
                simdgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_matrix<float, 8, 8> pFrag0, pFrag1;
                simdgroup_load(pFrag0, myS, S_STRIDE);
                simdgroup_load(pFrag1, myS + 8u, S_STRIDE);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if (kStart > 0u) {
                    myS[rowInSg * S_STRIDE + cBase + 0u] = (cBase + 0u == rowInSg) ? alpha : 0.0f;
                    myS[rowInSg * S_STRIDE + cBase + 1u] = (cBase + 1u == rowInSg) ? alpha : 0.0f;
                    myS[rowInSg * S_STRIDE + cBase + 2u] = (cBase + 2u == rowInSg) ? alpha : 0.0f;
                    myS[rowInSg * S_STRIDE + cBase + 3u] = (cBase + 3u == rowInSg) ? alpha : 0.0f;
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    simdgroup_matrix<float, 8, 8> alphaMat;
                    simdgroup_load(alphaMat, myS, S_STRIDE);
                    for (uint db = 0; db < dBlocks; ++db) {
                        simdgroup_matrix<float, 8, 8> scaled = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        simdgroup_multiply_accumulate(scaled, alphaMat, oAcc[db], scaled);
                        oAcc[db] = scaled;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }

                for (uint db = 0; db < dBlocks; ++db) {
                    simdgroup_matrix<float, 8, 8> v0, v1;
                    simdgroup_load(v0, &s_V[db * 8u], V_STRIDE);
                    simdgroup_load(v1, &s_V[8u * V_STRIDE + db * 8u], V_STRIDE);
                    simdgroup_multiply_accumulate(oAcc[db], pFrag0, v0, oAcc[db]);
                    simdgroup_multiply_accumulate(oAcc[db], pFrag1, v1, oAcc[db]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            float invL = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
            myS[rowInSg * S_STRIDE + cBase + 0u] = (cBase + 0u == rowInSg) ? invL : 0.0f;
            myS[rowInSg * S_STRIDE + cBase + 1u] = (cBase + 1u == rowInSg) ? invL : 0.0f;
            myS[rowInSg * S_STRIDE + cBase + 2u] = (cBase + 2u == rowInSg) ? invL : 0.0f;
            myS[rowInSg * S_STRIDE + cBase + 3u] = (cBase + 3u == rowInSg) ? invL : 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<float, 8, 8> invLMat;
            simdgroup_load(invLMat, myS, S_STRIDE);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            bool fullRows = (qSgStart + 8u <= qSeq);
            for (uint db = 0; db < dBlocks; ++db) {
                simdgroup_matrix<float, 8, 8> outFrag = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(outFrag, invLMat, oAcc[db], outFrag);
                if (fullRows) {
                    simdgroup_store(outFrag, &oBase[ulong(qSgStart) * D + db * 8u], D);
                } else {
                    simdgroup_store(outFrag, myS, S_STRIDE);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = lane; e < 64u; e += 32u) {
                        uint rr = e >> 3;
                        uint cc = e & 7u;
                        uint gr = qSgStart + rr;
                        if (gr < qSeq) {
                            oBase[ulong(gr) * D + db * 8u + cc] = myS[rr * S_STRIDE + cc];
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        kernel void onnx_matmul_4bit(
            device const float* a [[buffer(0)]],
            device const uchar* bPacked [[buffer(1)]],
            device const float* scales [[buffer(2)]],
            device float* c [[buffer(3)]],
            constant MatMul4BitParams& p [[buffer(4)]],
            uint3 tgId [[threadgroup_position_in_grid]],
            uint3 tid [[thread_position_in_threadgroup]],
            uint3 tpg [[threads_per_threadgroup]])
        {
            int ni = (int)(tgId.x * tpg.x + tid.x);
            int mi = (int)tgId.y;
            if (ni >= p.n || mi >= p.m) return;

            int aBase = mi * p.k;
            int bColBase = ni * p.blocksPerCol * p.blobBytes;
            int sColBase = ni * p.blocksPerCol;

            float acc = 0.0f;
            for (int bi = 0; bi < p.blocksPerCol; bi++) {
                int kStart = bi * p.blockSize;
                int kEnd = kStart + p.blockSize;
                if (kEnd > p.k) kEnd = p.k;
                int kLen = kEnd - kStart;
                float sc = scales[sColBase + bi];
                int blobOff = bColBase + bi * p.blobBytes;

                float bDot = 0.0f;
                float aSum = 0.0f;
                int i = 0;
                for (; i + 1 < kLen; i += 2) {
                    uchar packed = bPacked[blobOff + (i >> 1)];
                    float q0 = (float)(packed & 0x0F);
                    float q1 = (float)((packed >> 4) & 0x0F);
                    float a0 = a[aBase + kStart + i];
                    float a1 = a[aBase + kStart + i + 1];
                    bDot = fma(q0, a0, bDot);
                    bDot = fma(q1, a1, bDot);
                    aSum += a0 + a1;
                }
                if (i < kLen) {
                    uchar packed = bPacked[blobOff + (i >> 1)];
                    float q0 = (float)(packed & 0x0F);
                    float a0 = a[aBase + kStart + i];
                    bDot = fma(q0, a0, bDot);
                    aSum += a0;
                }
                acc += (bDot - 8.0f * aSum) * sc;
            }
            c[mi * p.n + ni] = acc;
        }
        """;
}
