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
    private readonly IntPtr _psoRmsNorm;
    private readonly IntPtr _psoAttentionSdpa;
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
            _psoRmsNorm = CreatePipeline("onnx_rmsnorm");
            _psoAttentionSdpa = CreatePipeline("onnx_attention_sdpa");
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
        uint gx = (uint)((n + 15) / 16);
        uint gy = (uint)((m + 15) / 16);
        _rt.DispatchThreadgroups(enc, new MTLSize(gx, gy, 1), new MTLSize(16, 16, 1));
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
        _rt.SetComputePipelineState(enc, _psoConv2D);
        _rt.SetBuffer(enc, x.Handle, 0, 0);
        _rt.SetBuffer(enc, w.Handle, 0, 1);
        _rt.SetBuffer(enc, bias.Handle, 0, 2);
        _rt.SetBuffer(enc, y.Handle, 0, 3);
        _rt.SetBytes(enc, MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)), 4);
        uint gx = (uint)((outW + 15) / 16);
        uint gy = (uint)((outH + 15) / 16);
        uint gz = (uint)(batch * outC);
        _rt.DispatchThreadgroups(enc, new MTLSize(gx, gy, gz), new MTLSize(16, 16, 1));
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
        int threads = 32;
        while (threads < headDim && threads < 256) threads <<= 1;
        var p = new AttentionParams(batch, qHeads, kvHeads, qSeq, kSeq, headDim, scale, isCausal);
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
        ReleaseIfNonZero(_psoAttentionSdpa);
        ReleaseIfNonZero(_psoRmsNorm);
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

        kernel void onnx_gemm(
            device const float* a [[buffer(0)]],
            device const float* b [[buffer(1)]],
            device const float* bias [[buffer(2)]],
            device float* c [[buffer(3)]],
            constant GemmParams& p [[buffer(4)]],
            uint3 tgId [[threadgroup_position_in_grid]],
            uint3 tid [[thread_position_in_threadgroup]])
        {
            threadgroup float tileA[16][16];
            threadgroup float tileB[16][16];

            int row = (int)(tgId.y * 16 + tid.y);
            int col = (int)(tgId.x * 16 + tid.x);

            float acc = 0.0f;
            int tiles = (p.k + 15) / 16;
            for (int t = 0; t < tiles; t++) {
                int aCol = t * 16 + (int)tid.x;
                int bRow = t * 16 + (int)tid.y;

                if (row < p.m && aCol < p.k) {
                    tileA[tid.y][tid.x] = p.transA != 0 ? a[aCol * p.m + row] : a[row * p.k + aCol];
                } else {
                    tileA[tid.y][tid.x] = 0.0f;
                }

                if (bRow < p.k && col < p.n) {
                    tileB[tid.y][tid.x] = p.transB != 0 ? b[col * p.k + bRow] : b[bRow * p.n + col];
                } else {
                    tileB[tid.y][tid.x] = 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int kk = 0; kk < 16; kk++) {
                    acc = fma(tileA[tid.y][kk], tileB[kk][tid.x], acc);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (row < p.m && col < p.n) {
                float val = p.alpha * acc;
                if (p.biasLen > 0) {
                    float bv = (p.biasLen == p.n) ? bias[col] : (p.biasLen == 1 ? bias[0] : bias[row * p.n + col]);
                    val += p.beta * bv;
                }
                c[row * p.n + col] = apply_act(val, p.act);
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
