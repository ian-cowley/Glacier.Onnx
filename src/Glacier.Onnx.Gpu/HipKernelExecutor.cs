using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;

namespace Glacier.Onnx.Gpu;

/// <summary>
/// Real AMD ROCm/HIP kernel executor backed by <see cref="AmdRdnaEngine"/> and precompiled COv5 <c>.hsaco</c>
/// GPU code objects (<c>glacier_onnx_kernels.hsaco</c>) executing natively via <c>amdhip64.dll</c>.
/// </summary>
internal sealed unsafe class HipKernelExecutor : IDisposable
{
    private readonly AmdRdnaEngine _engine;
    private readonly IntPtr _module;
    private readonly IntPtr _fnElemBinary;
    private readonly IntPtr _fnElemUnary;
    private readonly IntPtr _fnGemm;
    private readonly IntPtr _fnConv2D;
    private readonly IntPtr _fnRmsNorm;
    private readonly IntPtr _fnAttentionSdpa;
    private readonly IntPtr _fnMatMul4Bit;
    private bool _disposed;

    public string DeviceName => _engine.DeviceInfo.DeviceName;
    public string GcnArchName => _engine.GcnArchName ?? _engine.DeviceInfo.Architecture;
    public bool IsUnifiedMemory => _engine.DeviceInfo.IsUnifiedMemory;

    public HipKernelExecutor()
    {
        _engine = new AmdRdnaEngine();
        _engine.Initialize();

        byte[] hsaco = LoadEmbeddedHsaco();
        _module = _engine.LoadModule(hsaco);

        _fnElemBinary = _engine.GetFunction(_module, "onnx_elem_binary");
        _fnElemUnary = _engine.GetFunction(_module, "onnx_elem_unary");
        _fnGemm = _engine.GetFunction(_module, "onnx_gemm");
        _fnConv2D = _engine.GetFunction(_module, "onnx_conv2d");
        _fnRmsNorm = _engine.GetFunction(_module, "onnx_rmsnorm");
        _fnAttentionSdpa = _engine.GetFunction(_module, "onnx_attention_sdpa");
        _fnMatMul4Bit = _engine.GetFunction(_module, "onnx_matmul_4bit");
    }

    private static byte[] LoadEmbeddedHsaco()
    {
        var asm = typeof(HipKernelExecutor).Assembly;
        using Stream? s = asm.GetManifestResourceStream("Glacier.Onnx.Gpu.Kernels.glacier_onnx_kernels.hsaco");
        if (s is not null)
        {
            using var ms = new MemoryStream((int)s.Length);
            s.CopyTo(ms);
            return ms.ToArray();
        }

        string diskPath = Path.Combine(AppContext.BaseDirectory, "Kernels", "glacier_onnx_kernels.hsaco");
        if (File.Exists(diskPath))
        {
            return File.ReadAllBytes(diskPath);
        }

        throw new FileNotFoundException(
            "Unable to locate precompiled COv5 AMD HIP kernel bundle 'glacier_onnx_kernels.hsaco'.",
            diskPath);
    }

    public IntPtr AllocBytes(ulong bytes)
    {
        HipDriver.Check(HipDriver.Malloc(out IntPtr ptr, (nuint)Math.Max(4UL, bytes)), "hipMalloc");
        return ptr;
    }

    public void Free(IntPtr ptr)
    {
        if (ptr != IntPtr.Zero)
        {
            HipDriver.Free(ptr);
        }
    }

    public void UploadFloats(IntPtr devPtr, ReadOnlySpan<float> src)
    {
        if (src.IsEmpty) return;
        fixed (float* p = src)
        {
            HipDriver.Check(HipDriver.MemcpyHtoD(devPtr, (IntPtr)p, (nuint)src.Length * 4), "hipMemcpyHtoD");
        }
    }

    public void UploadBytes(IntPtr devPtr, ReadOnlySpan<byte> src)
    {
        if (src.IsEmpty) return;
        fixed (byte* p = src)
        {
            HipDriver.Check(HipDriver.MemcpyHtoD(devPtr, (IntPtr)p, (nuint)src.Length), "hipMemcpyHtoD");
        }
    }

    public void DownloadFloats(IntPtr devPtr, Span<float> dst)
    {
        if (dst.IsEmpty) return;
        fixed (float* p = dst)
        {
            HipDriver.Check(HipDriver.MemcpyDtoH((IntPtr)p, devPtr, (nuint)dst.Length * 4), "hipMemcpyDtoH");
        }
    }

    public void Synchronize() => _engine.Synchronize();

    public void LaunchElemBinary(IntPtr a, IntPtr b, IntPtr c, int n, int bLen, int op)
    {
        uint gx = (uint)((n + 255) / 256);
        Span<IntPtr> args = stackalloc IntPtr[6];
        args[0] = (IntPtr)(&a);
        args[1] = (IntPtr)(&b);
        args[2] = (IntPtr)(&c);
        args[3] = (IntPtr)(&n);
        args[4] = (IntPtr)(&bLen);
        args[5] = (IntPtr)(&op);
        _engine.LaunchKernel(_fnElemBinary, gx, 1, 1, 256, 1, 1, 0, IntPtr.Zero, args);
    }

    public void LaunchElemUnary(IntPtr x, IntPtr y, int n, int act, float alpha)
    {
        uint gx = (uint)((n + 255) / 256);
        Span<IntPtr> args = stackalloc IntPtr[5];
        args[0] = (IntPtr)(&x);
        args[1] = (IntPtr)(&y);
        args[2] = (IntPtr)(&n);
        args[3] = (IntPtr)(&act);
        args[4] = (IntPtr)(&alpha);
        _engine.LaunchKernel(_fnElemUnary, gx, 1, 1, 256, 1, 1, 0, IntPtr.Zero, args);
    }

    public void LaunchGemm(
        IntPtr a, IntPtr b, IntPtr bias, IntPtr c,
        int m, int k, int n, int transA, int transB,
        float alpha, float beta, int biasLen, int act)
    {
        uint gx = (uint)((n + 15) / 16);
        uint gy = (uint)((m + 15) / 16);
        Span<IntPtr> args = stackalloc IntPtr[13];
        args[0] = (IntPtr)(&a);
        args[1] = (IntPtr)(&b);
        args[2] = (IntPtr)(&bias);
        args[3] = (IntPtr)(&c);
        args[4] = (IntPtr)(&m);
        args[5] = (IntPtr)(&k);
        args[6] = (IntPtr)(&n);
        args[7] = (IntPtr)(&transA);
        args[8] = (IntPtr)(&transB);
        args[9] = (IntPtr)(&alpha);
        args[10] = (IntPtr)(&beta);
        args[11] = (IntPtr)(&biasLen);
        args[12] = (IntPtr)(&act);
        _engine.LaunchKernel(_fnGemm, gx, gy, 1, 16, 16, 1, 0, IntPtr.Zero, args);
    }

    public void LaunchConv2D(
        IntPtr x, IntPtr w, IntPtr bias, IntPtr y,
        int batch, int inC, int inH, int inW,
        int outC, int kH, int kW, int outH, int outW,
        int sH, int sW, int pT, int pL, int dH, int dW,
        int groups, int hasBias, int act)
    {
        uint gx = (uint)((outW + 15) / 16);
        uint gy = (uint)((outH + 15) / 16);
        uint gz = (uint)(batch * outC);
        Span<IntPtr> args = stackalloc IntPtr[22];
        args[0] = (IntPtr)(&x);
        args[1] = (IntPtr)(&w);
        args[2] = (IntPtr)(&bias);
        args[3] = (IntPtr)(&y);
        args[4] = (IntPtr)(&batch);
        args[5] = (IntPtr)(&inC);
        args[6] = (IntPtr)(&inH);
        args[7] = (IntPtr)(&inW);
        args[8] = (IntPtr)(&outC);
        args[9] = (IntPtr)(&kH);
        args[10] = (IntPtr)(&kW);
        args[11] = (IntPtr)(&outH);
        args[12] = (IntPtr)(&outW);
        args[13] = (IntPtr)(&sH);
        args[14] = (IntPtr)(&sW);
        args[15] = (IntPtr)(&pT);
        args[16] = (IntPtr)(&pL);
        args[17] = (IntPtr)(&dH);
        args[18] = (IntPtr)(&dW);
        args[19] = (IntPtr)(&groups);
        args[20] = (IntPtr)(&hasBias);
        args[21] = (IntPtr)(&act);
        _engine.LaunchKernel(_fnConv2D, gx, gy, gz, 16, 16, 1, 0, IntPtr.Zero, args);
    }

    public void LaunchRmsNorm(IntPtr x, IntPtr scale, IntPtr y, int outer, int normSize, int scaleLen, float eps)
    {
        Span<IntPtr> args = stackalloc IntPtr[7];
        args[0] = (IntPtr)(&x);
        args[1] = (IntPtr)(&scale);
        args[2] = (IntPtr)(&y);
        args[3] = (IntPtr)(&outer);
        args[4] = (IntPtr)(&normSize);
        args[5] = (IntPtr)(&scaleLen);
        args[6] = (IntPtr)(&eps);
        _engine.LaunchKernel(_fnRmsNorm, (uint)outer, 1, 1, 256, 1, 1, 0, IntPtr.Zero, args);
    }

    public void LaunchAttentionSdpa(
        IntPtr q, IntPtr k, IntPtr v, IntPtr output,
        int batch, int qHeads, int kvHeads, int qSeq, int kSeq, int headDim,
        float scale, int isCausal)
    {
        int threads = 1;
        while (threads < headDim && threads < 256) threads <<= 1;
        Span<IntPtr> args = stackalloc IntPtr[12];
        args[0] = (IntPtr)(&q);
        args[1] = (IntPtr)(&k);
        args[2] = (IntPtr)(&v);
        args[3] = (IntPtr)(&output);
        args[4] = (IntPtr)(&batch);
        args[5] = (IntPtr)(&qHeads);
        args[6] = (IntPtr)(&kvHeads);
        args[7] = (IntPtr)(&qSeq);
        args[8] = (IntPtr)(&kSeq);
        args[9] = (IntPtr)(&headDim);
        args[10] = (IntPtr)(&scale);
        args[11] = (IntPtr)(&isCausal);
        _engine.LaunchKernel(_fnAttentionSdpa, (uint)qSeq, (uint)(batch * qHeads), 1, (uint)threads, 1, 1, 0, IntPtr.Zero, args);
    }

    public void LaunchMatMul4Bit(
        IntPtr a, IntPtr bPacked, IntPtr scales, IntPtr c,
        int m, int k, int n, int blockSize, int blocksPerCol, int blobBytes)
    {
        uint gx = (uint)((n + 127) / 128);
        Span<IntPtr> args = stackalloc IntPtr[10];
        args[0] = (IntPtr)(&a);
        args[1] = (IntPtr)(&bPacked);
        args[2] = (IntPtr)(&scales);
        args[3] = (IntPtr)(&c);
        args[4] = (IntPtr)(&m);
        args[5] = (IntPtr)(&k);
        args[6] = (IntPtr)(&n);
        args[7] = (IntPtr)(&blockSize);
        args[8] = (IntPtr)(&blocksPerCol);
        args[9] = (IntPtr)(&blobBytes);
        _engine.LaunchKernel(_fnMatMul4Bit, gx, (uint)m, 1, 128, 1, 1, 0, IntPtr.Zero, args);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _engine.Dispose();
    }
}
