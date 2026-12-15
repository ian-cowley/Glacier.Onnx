using System.Runtime.CompilerServices;
using System.Text;
using Glacier.Gpu.Compilation;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;

namespace Glacier.Onnx.Gpu;

/// <summary>
/// Real NVIDIA CUDA PTX/CUBIN kernel executor backed by <see cref="NvidiaSassEngine"/> and <see cref="CuDriver"/>.
/// Compiles PTX through <c>ptxas.exe</c> via <see cref="KernelCompiler.CompileOrPreparePtx"/> and launches
/// device-resident kernels via the CUDA Driver API without CPU fallbacks.
/// </summary>
internal sealed unsafe class CudaKernelExecutor : IDisposable
{
    private readonly NvidiaSassEngine _engine;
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

    public CudaKernelExecutor()
    {
        _engine = new NvidiaSassEngine();
        _engine.Initialize();

        int res = CuDriver.CtxSetCurrent(_engine.ContextHandle);
        CuDriver.Check(res, "cuCtxSetCurrent");

        byte[] image = KernelCompiler.CompileOrPreparePtx(CudaPtxSource, _engine.DeviceInfo.Architecture);
        fixed (byte* pImg = image)
        {
            res = CuDriver.ModuleLoadData(out _module, pImg);
            CuDriver.Check(res, "cuModuleLoadData");
        }

        _fnElemBinary = LoadFunc("onnx_elem_binary");
        _fnElemUnary = LoadFunc("onnx_elem_unary");
        _fnGemm = LoadFunc("onnx_gemm");
        _fnConv2D = LoadFunc("onnx_conv2d");
        _fnRmsNorm = LoadFunc("onnx_rmsnorm");
        _fnAttentionSdpa = LoadFunc("onnx_attention_sdpa");
        _fnMatMul4Bit = LoadFunc("onnx_matmul_4bit");
    }

    private IntPtr LoadFunc(string name)
    {
        CuDriver.Check(CuDriver.ModuleGetFunction(out IntPtr fn, _module, name), $"cuModuleGetFunction({name})");
        return fn;
    }

    public IntPtr AllocBytes(ulong bytes)
    {
        CuDriver.Check(CuDriver.CtxSetCurrent(_engine.ContextHandle), "cuCtxSetCurrent");
        CuDriver.Check(CuDriver.MemAlloc(out IntPtr devPtr, (nuint)Math.Max(4UL, bytes)), "cuMemAlloc");
        return devPtr;
    }

    public void Free(IntPtr devPtr)
    {
        if (devPtr != IntPtr.Zero)
        {
            CuDriver.MemFree(devPtr);
        }
    }

    public void UploadFloats(IntPtr devPtr, ReadOnlySpan<float> src)
    {
        if (src.IsEmpty) return;
        CuDriver.Check(CuDriver.CtxSetCurrent(_engine.ContextHandle), "cuCtxSetCurrent");
        fixed (float* p = src)
        {
            CuDriver.Check(CuDriver.MemcpyHtoD(devPtr, (IntPtr)p, (nuint)src.Length * 4), "cuMemcpyHtoD");
        }
    }

    public void UploadBytes(IntPtr devPtr, ReadOnlySpan<byte> src)
    {
        if (src.IsEmpty) return;
        CuDriver.Check(CuDriver.CtxSetCurrent(_engine.ContextHandle), "cuCtxSetCurrent");
        fixed (byte* p = src)
        {
            CuDriver.Check(CuDriver.MemcpyHtoD(devPtr, (IntPtr)p, (nuint)src.Length), "cuMemcpyHtoD");
        }
    }

    public void DownloadFloats(IntPtr devPtr, Span<float> dst)
    {
        if (dst.IsEmpty) return;
        CuDriver.Check(CuDriver.CtxSetCurrent(_engine.ContextHandle), "cuCtxSetCurrent");
        fixed (float* p = dst)
        {
            CuDriver.Check(CuDriver.MemcpyDtoH((IntPtr)p, devPtr, (nuint)dst.Length * 4), "cuMemcpyDtoH");
        }
    }

    public void Synchronize()
    {
        CuDriver.Check(CuDriver.CtxSetCurrent(_engine.ContextHandle), "cuCtxSetCurrent");
        CuDriver.Check(CuDriver.StreamSynchronize(IntPtr.Zero), "cuStreamSynchronize");
    }

    public void LaunchElemBinary(IntPtr a, IntPtr b, IntPtr c, int n, int bLen, int op)
    {
        uint gx = (uint)((n + 255) / 256);
        IntPtr* args = stackalloc IntPtr[6];
        args[0] = (IntPtr)(&a);
        args[1] = (IntPtr)(&b);
        args[2] = (IntPtr)(&c);
        args[3] = (IntPtr)(&n);
        args[4] = (IntPtr)(&bLen);
        args[5] = (IntPtr)(&op);
        Launch(_fnElemBinary, gx, 1, 1, 256, 1, 1, args);
    }

    public void LaunchElemUnary(IntPtr x, IntPtr y, int n, int act, float alpha)
    {
        uint gx = (uint)((n + 255) / 256);
        IntPtr* args = stackalloc IntPtr[5];
        args[0] = (IntPtr)(&x);
        args[1] = (IntPtr)(&y);
        args[2] = (IntPtr)(&n);
        args[3] = (IntPtr)(&act);
        args[4] = (IntPtr)(&alpha);
        Launch(_fnElemUnary, gx, 1, 1, 256, 1, 1, args);
    }

    public void LaunchGemm(
        IntPtr a, IntPtr b, IntPtr bias, IntPtr c,
        int m, int k, int n, int transA, int transB,
        float alpha, float beta, int biasLen, int act)
    {
        uint gx = (uint)((n + 15) / 16);
        uint gy = (uint)((m + 15) / 16);
        IntPtr* args = stackalloc IntPtr[13];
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
        Launch(_fnGemm, gx, gy, 1, 16, 16, 1, args);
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
        IntPtr* args = stackalloc IntPtr[22];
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
        Launch(_fnConv2D, gx, gy, gz, 16, 16, 1, args);
    }

    public void LaunchRmsNorm(IntPtr x, IntPtr scale, IntPtr y, int outer, int normSize, int scaleLen, float eps)
    {
        IntPtr* args = stackalloc IntPtr[7];
        args[0] = (IntPtr)(&x);
        args[1] = (IntPtr)(&scale);
        args[2] = (IntPtr)(&y);
        args[3] = (IntPtr)(&outer);
        args[4] = (IntPtr)(&normSize);
        args[5] = (IntPtr)(&scaleLen);
        args[6] = (IntPtr)(&eps);
        Launch(_fnRmsNorm, (uint)outer, 1, 1, 256, 1, 1, args);
    }

    public void LaunchAttentionSdpa(
        IntPtr q, IntPtr k, IntPtr v, IntPtr output,
        int batch, int qHeads, int kvHeads, int qSeq, int kSeq, int headDim,
        float scale, int isCausal)
    {
        int threads = 1;
        while (threads < headDim && threads < 256) threads <<= 1;
        IntPtr* args = stackalloc IntPtr[12];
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
        Launch(_fnAttentionSdpa, (uint)qSeq, (uint)(batch * qHeads), 1, (uint)threads, 1, 1, args);
    }

    public void LaunchMatMul4Bit(
        IntPtr a, IntPtr bPacked, IntPtr scales, IntPtr c,
        int m, int k, int n, int blockSize, int blocksPerCol, int blobBytes)
    {
        uint gx = (uint)((n + 127) / 128);
        IntPtr* args = stackalloc IntPtr[10];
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
        Launch(_fnMatMul4Bit, gx, (uint)m, 1, 128, 1, 1, args);
    }

    private void Launch(IntPtr fn, uint gx, uint gy, uint gz, uint bx, uint by, uint bz, IntPtr* args)
    {
        CuDriver.Check(CuDriver.CtxSetCurrent(_engine.ContextHandle), "cuCtxSetCurrent");
        CuDriver.Check(CuDriver.LaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero), "cuLaunchKernel");
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_module != IntPtr.Zero) CuDriver.ModuleUnload(_module);
        _engine.Dispose();
    }

    private const string CudaPtxSource = """
        .version 7.5
        .target sm_75
        .address_size 64

        .visible .entry onnx_elem_binary(
            .param .u64 p_a,
            .param .u64 p_b,
            .param .u64 p_c,
            .param .u32 p_n,
            .param .u32 p_blen,
            .param .u32 p_op
        )
        {
            .reg .pred %p<6>;
            .reg .b32 %r<12>;
            .reg .b64 %rd<10>;
            .reg .f32 %f<6>;

            ld.param.u32 %r1, [p_n];
            mov.u32 %r2, %ctaid.x;
            mov.u32 %r3, %ntid.x;
            mov.u32 %r4, %tid.x;
            mad.lo.u32 %r5, %r2, %r3, %r4;
            setp.ge.u32 %p1, %r5, %r1;
            @%p1 bra DONE_EB;

            ld.param.u64 %rd1, [p_a];
            ld.param.u64 %rd2, [p_b];
            ld.param.u64 %rd3, [p_c];
            ld.param.u32 %r6, [p_blen];
            ld.param.u32 %r7, [p_op];

            cvt.u64.u32 %rd4, %r5;
            shl.b64 %rd5, %rd4, 2;
            add.u64 %rd6, %rd1, %rd5;
            ld.global.f32 %f1, [%rd6];

            setp.eq.u32 %p2, %r6, 1;
            @%p2 bra LOAD_SCALAR_EB;
            rem.u32 %r8, %r5, %r6;
            cvt.u64.u32 %rd7, %r8;
            shl.b64 %rd7, %rd7, 2;
            add.u64 %rd8, %rd2, %rd7;
            ld.global.f32 %f2, [%rd8];
            bra DO_OP_EB;
        LOAD_SCALAR_EB:
            ld.global.f32 %f2, [%rd2];
        DO_OP_EB:
            setp.eq.u32 %p3, %r7, 0;
            @%p3 bra OP_ADD_EB;
            setp.eq.u32 %p4, %r7, 1;
            @%p4 bra OP_SUB_EB;
            setp.eq.u32 %p5, %r7, 2;
            @%p5 bra OP_MUL_EB;
            div.rn.f32 %f3, %f1, %f2;
            bra STORE_EB;
        OP_ADD_EB:
            add.f32 %f3, %f1, %f2;
            bra STORE_EB;
        OP_SUB_EB:
            sub.f32 %f3, %f1, %f2;
            bra STORE_EB;
        OP_MUL_EB:
            mul.f32 %f3, %f1, %f2;
        STORE_EB:
            add.u64 %rd9, %rd3, %rd5;
            st.global.f32 [%rd9], %f3;
        DONE_EB:
            ret;
        }

        .visible .entry onnx_elem_unary(
            .param .u64 p_x,
            .param .u64 p_y,
            .param .u32 p_n,
            .param .u32 p_act,
            .param .f32 p_alpha
        )
        {
            .reg .pred %p<9>;
            .reg .b32 %r<10>;
            .reg .b64 %rd<7>;
            .reg .f32 %f<12>;

            ld.param.u32 %r1, [p_n];
            mov.u32 %r2, %ctaid.x;
            mov.u32 %r3, %ntid.x;
            mov.u32 %r4, %tid.x;
            mad.lo.u32 %r5, %r2, %r3, %r4;
            setp.ge.u32 %p1, %r5, %r1;
            @%p1 bra DONE_EU;

            ld.param.u64 %rd1, [p_x];
            ld.param.u64 %rd2, [p_y];
            ld.param.u32 %r6, [p_act];
            ld.param.f32 %f2, [p_alpha];

            cvt.u64.u32 %rd3, %r5;
            shl.b64 %rd4, %rd3, 2;
            add.u64 %rd5, %rd1, %rd4;
            ld.global.f32 %f1, [%rd5];

            setp.eq.u32 %p2, %r6, 1;
            @%p2 bra ACT_RELU;
            setp.eq.u32 %p3, %r6, 2;
            @%p3 bra ACT_RELU6;
            setp.eq.u32 %p4, %r6, 3;
            @%p4 bra ACT_SILU;
            setp.eq.u32 %p5, %r6, 5;
            @%p5 bra ACT_SIGMOID;
            setp.eq.u32 %p6, %r6, 6;
            @%p6 bra ACT_TANH;
            setp.eq.u32 %p7, %r6, 7;
            @%p7 bra ACT_LEAKY;
            setp.eq.u32 %p8, %r6, 4;
            @%p8 bra ACT_GELU;
            mov.f32 %f3, %f1;
            bra STORE_EU;
        ACT_RELU:
            mov.f32 %f4, 0f00000000;
            max.f32 %f3, %f1, %f4;
            bra STORE_EU;
        ACT_RELU6:
            mov.f32 %f4, 0f00000000;
            mov.f32 %f5, 0f40C00000;
            max.f32 %f3, %f1, %f4;
            min.f32 %f3, %f3, %f5;
            bra STORE_EU;
        ACT_SILU:
            neg.f32 %f4, %f1;
            mul.f32 %f4, %f4, 0f3FB8AA3B;
            ex2.approx.f32 %f5, %f4;
            add.f32 %f5, %f5, 0f3F800000;
            rcp.approx.f32 %f5, %f5;
            mul.f32 %f3, %f1, %f5;
            bra STORE_EU;
        ACT_SIGMOID:
            neg.f32 %f4, %f1;
            mul.f32 %f4, %f4, 0f3FB8AA3B;
            ex2.approx.f32 %f5, %f4;
            add.f32 %f5, %f5, 0f3F800000;
            rcp.approx.f32 %f3, %f5;
            bra STORE_EU;
        ACT_TANH:
            mul.f32 %f4, %f1, 0fC0000000;
            mul.f32 %f4, %f4, 0f3FB8AA3B;
            ex2.approx.f32 %f5, %f4;
            sub.f32 %f6, 0f3F800000, %f5;
            add.f32 %f7, 0f3F800000, %f5;
            div.rn.f32 %f3, %f6, %f7;
            bra STORE_EU;
        ACT_LEAKY:
            setp.ge.f32 %p2, %f1, 0f00000000;
            mul.f32 %f4, %f1, %f2;
            selp.f32 %f3, %f1, %f4, %p2;
            bra STORE_EU;
        ACT_GELU:
            mul.f32 %f4, %f1, %f1;
            mul.f32 %f4, %f4, %f1;
            fma.rn.f32 %f4, %f4, 0f3D372713, %f1;
            mul.f32 %f4, %f4, 0f3F4C422A;
            mul.f32 %f5, %f4, 0fC0000000;
            mul.f32 %f5, %f5, 0f3FB8AA3B;
            ex2.approx.f32 %f6, %f5;
            sub.f32 %f7, 0f3F800000, %f6;
            add.f32 %f8, 0f3F800000, %f6;
            div.rn.f32 %f9, %f7, %f8;
            add.f32 %f9, %f9, 0f3F800000;
            mul.f32 %f10, %f1, 0f3F000000;
            mul.f32 %f3, %f10, %f9;
        STORE_EU:
            add.u64 %rd6, %rd2, %rd4;
            st.global.f32 [%rd6], %f3;
        DONE_EU:
            ret;
        }

        .visible .entry onnx_gemm(
            .param .u64 p_a,
            .param .u64 p_b,
            .param .u64 p_bias,
            .param .u64 p_c,
            .param .u32 p_m,
            .param .u32 p_k,
            .param .u32 p_n,
            .param .u32 p_transA,
            .param .u32 p_transB,
            .param .f32 p_alpha,
            .param .f32 p_beta,
            .param .u32 p_biasLen,
            .param .u32 p_act
        )
        {
            .reg .pred %p<12>;
            .reg .b32 %r<22>;
            .reg .b64 %rd<14>;
            .reg .f32 %f<14>;

            mov.u32 %r1, %ctaid.y;
            mov.u32 %r2, %ntid.y;
            mov.u32 %r3, %tid.y;
            mad.lo.u32 %r4, %r1, %r2, %r3; // row
            mov.u32 %r5, %ctaid.x;
            mov.u32 %r6, %ntid.x;
            mov.u32 %r7, %tid.x;
            mad.lo.u32 %r8, %r5, %r6, %r7; // col

            ld.param.u32 %r9, [p_m];
            ld.param.u32 %r10, [p_k];
            ld.param.u32 %r11, [p_n];
            setp.ge.u32 %p1, %r4, %r9;
            setp.ge.u32 %p2, %r8, %r11;
            or.pred %p3, %p1, %p2;
            @%p3 bra DONE_GEMM;

            ld.param.u64 %rd1, [p_a];
            ld.param.u64 %rd2, [p_b];
            ld.param.u64 %rd3, [p_bias];
            ld.param.u64 %rd4, [p_c];
            ld.param.u32 %r12, [p_transA];
            ld.param.u32 %r13, [p_transB];
            ld.param.f32 %f1, [p_alpha];
            ld.param.f32 %f2, [p_beta];
            ld.param.u32 %r14, [p_biasLen];
            ld.param.u32 %r15, [p_act];

            mov.f32 %f3, 0f00000000;
            mov.u32 %r16, 0;
        LOOP_K_GEMM:
            setp.ge.u32 %p4, %r16, %r10;
            @%p4 bra END_K_GEMM;

            setp.ne.u32 %p5, %r12, 0;
            @%p5 bra A_TRANS;
            mad.lo.u32 %r17, %r4, %r10, %r16;
            bra LOAD_A_GEMM;
        A_TRANS:
            mad.lo.u32 %r17, %r16, %r9, %r4;
        LOAD_A_GEMM:
            cvt.u64.u32 %rd5, %r17;
            shl.b64 %rd5, %rd5, 2;
            add.u64 %rd6, %rd1, %rd5;
            ld.global.f32 %f4, [%rd6];

            setp.ne.u32 %p6, %r13, 0;
            @%p6 bra B_TRANS;
            mad.lo.u32 %r18, %r16, %r11, %r8;
            bra LOAD_B_GEMM;
        B_TRANS:
            mad.lo.u32 %r18, %r8, %r10, %r16;
        LOAD_B_GEMM:
            cvt.u64.u32 %rd7, %r18;
            shl.b64 %rd7, %rd7, 2;
            add.u64 %rd8, %rd2, %rd7;
            ld.global.f32 %f5, [%rd8];

            fma.rn.f32 %f3, %f4, %f5, %f3;
            add.u32 %r16, %r16, 1;
            bra LOOP_K_GEMM;
        END_K_GEMM:
            mul.f32 %f6, %f3, %f1;
            setp.eq.u32 %p7, %r14, 0;
            @%p7 bra ACT_GEMM;
            setp.eq.u32 %p8, %r14, 1;
            @%p8 bra BIAS_SCALAR;
            setp.eq.u32 %p9, %r14, %r11;
            @%p9 bra BIAS_VEC;
            mad.lo.u32 %r19, %r4, %r11, %r8;
            bra LOAD_BIAS;
        BIAS_SCALAR:
            mov.u32 %r19, 0;
            bra LOAD_BIAS;
        BIAS_VEC:
            mov.u32 %r19, %r8;
        LOAD_BIAS:
            cvt.u64.u32 %rd9, %r19;
            shl.b64 %rd9, %rd9, 2;
            add.u64 %rd10, %rd3, %rd9;
            ld.global.f32 %f7, [%rd10];
            fma.rn.f32 %f6, %f7, %f2, %f6;

        ACT_GEMM:
            setp.eq.u32 %p10, %r15, 1;
            @%p10 bra GEMM_RELU;
            setp.eq.u32 %p11, %r15, 4;
            @%p11 bra GEMM_GELU;
            bra STORE_GEMM;
        GEMM_RELU:
            max.f32 %f6, %f6, 0f00000000;
            bra STORE_GEMM;
        GEMM_GELU:
            mul.f32 %f8, %f6, %f6;
            mul.f32 %f8, %f8, %f6;
            fma.rn.f32 %f8, %f8, 0f3D372713, %f6;
            mul.f32 %f8, %f8, 0f3F4C422A;
            mul.f32 %f9, %f8, 0fC0000000;
            mul.f32 %f9, %f9, 0f3FB8AA3B;
            ex2.approx.f32 %f10, %f9;
            sub.f32 %f11, 0f3F800000, %f10;
            add.f32 %f12, 0f3F800000, %f10;
            div.rn.f32 %f13, %f11, %f12;
            add.f32 %f13, %f13, 0f3F800000;
            mul.f32 %f6, %f6, 0f3F000000;
            mul.f32 %f6, %f6, %f13;
        STORE_GEMM:
            mad.lo.u32 %r20, %r4, %r11, %r8;
            cvt.u64.u32 %rd11, %r20;
            shl.b64 %rd11, %rd11, 2;
            add.u64 %rd12, %rd4, %rd11;
            st.global.f32 [%rd12], %f6;
        DONE_GEMM:
            ret;
        }

        .visible .entry onnx_conv2d(
            .param .u64 p_x, .param .u64 p_w, .param .u64 p_bias, .param .u64 p_y,
            .param .u32 p_batch, .param .u32 p_inC, .param .u32 p_inH, .param .u32 p_inW,
            .param .u32 p_outC, .param .u32 p_kH, .param .u32 p_kW, .param .u32 p_outH, .param .u32 p_outW,
            .param .u32 p_sH, .param .u32 p_sW, .param .u32 p_pT, .param .u32 p_pL, .param .u32 p_dH, .param .u32 p_dW,
            .param .u32 p_groups, .param .u32 p_hasBias, .param .u32 p_act
        )
        {
            .reg .pred %p<10>;
            .reg .s32 %r<38>;
            .reg .b64 %rd<12>;
            .reg .f32 %f<10>;

            mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
            mad.lo.s32 %r4, %r1, %r2, %r3; // ow
            mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ntid.y; mov.u32 %r7, %tid.y;
            mad.lo.s32 %r8, %r5, %r6, %r7; // oh
            mov.u32 %r9, %ctaid.z; // nc

            ld.param.u32 %r10, [p_outW];
            ld.param.u32 %r11, [p_outH];
            setp.ge.s32 %p1, %r4, %r10;
            setp.ge.s32 %p2, %r8, %r11;
            or.pred %p3, %p1, %p2;
            @%p3 bra DONE_CONV;

            ld.param.u32 %r12, [p_outC];
            ld.param.u32 %r13, [p_batch];
            rem.s32 %r14, %r9, %r12; // oc
            div.s32 %r15, %r9, %r12; // ni
            setp.ge.s32 %p4, %r15, %r13;
            @%p4 bra DONE_CONV;

            ld.param.u32 %r16, [p_inC];
            ld.param.u32 %r17, [p_groups];
            div.s32 %r18, %r12, %r17; // outCPerG
            div.s32 %r19, %r16, %r17; // inCPerG
            div.s32 %r20, %r14, %r18; // g
            mul.lo.s32 %r21, %r20, %r19; // inCStart

            ld.param.u64 %rd1, [p_x];
            ld.param.u64 %rd2, [p_w];
            ld.param.u64 %rd3, [p_bias];
            ld.param.u64 %rd4, [p_y];
            ld.param.u32 %r22, [p_hasBias];

            mov.f32 %f1, 0f00000000;
            setp.eq.s32 %p5, %r22, 0;
            @%p5 bra CONV_LOOP_INIT;
            cvt.s64.s32 %rd5, %r14;
            shl.b64 %rd5, %rd5, 2;
            add.u64 %rd6, %rd3, %rd5;
            ld.global.f32 %f1, [%rd6];

        CONV_LOOP_INIT:
            ld.param.u32 %r23, [p_inH];
            ld.param.u32 %r24, [p_inW];
            ld.param.u32 %r25, [p_kH];
            ld.param.u32 %r26, [p_kW];
            ld.param.u32 %r27, [p_sH];
            ld.param.u32 %r28, [p_sW];
            ld.param.u32 %r29, [p_pT];
            ld.param.u32 %r30, [p_pL];
            ld.param.u32 %r31, [p_dH];
            ld.param.u32 %r32, [p_dW];

            mov.s32 %r33, 0; // ic
        LOOP_IC:
            setp.ge.s32 %p6, %r33, %r19;
            @%p6 bra END_CONV_LOOPS;
            mov.s32 %r34, 0; // kh
        LOOP_KH:
            setp.ge.s32 %p7, %r34, %r25;
            @%p7 bra NEXT_IC;
            mul.lo.s32 %r35, %r8, %r27;
            sub.s32 %r35, %r35, %r29;
            mad.lo.s32 %r35, %r34, %r31, %r35; // ih
            setp.lt.s32 %p8, %r35, 0;
            @%p8 bra NEXT_KH;
            setp.ge.s32 %p8, %r35, %r23;
            @%p8 bra NEXT_KH;

            mov.s32 %r36, 0; // kw
        LOOP_KW:
            setp.ge.s32 %p9, %r36, %r26;
            @%p9 bra NEXT_KH;
            mul.lo.s32 %r37, %r4, %r28;
            sub.s32 %r37, %r37, %r30;
            mad.lo.s32 %r37, %r36, %r32, %r37; // iw
            setp.lt.s32 %p8, %r37, 0;
            @%p8 bra NEXT_KW;
            setp.ge.s32 %p8, %r37, %r24;
            @%p8 bra NEXT_KW;

            // x idx = ((ni * inC + inCStart + ic) * inH + ih) * inW + iw
            add.s32 %r1, %r21, %r33;
            mad.lo.s32 %r1, %r15, %r16, %r1;
            mad.lo.s32 %r1, %r1, %r23, %r35;
            mad.lo.s32 %r1, %r1, %r24, %r37;
            cvt.s64.s32 %rd5, %r1; shl.b64 %rd5, %rd5, 2; add.u64 %rd6, %rd1, %rd5;
            ld.global.f32 %f2, [%rd6];

            // w idx = ((oc * inCPerG + ic) * kH + kh) * kW + kw
            mad.lo.s32 %r2, %r14, %r19, %r33;
            mad.lo.s32 %r2, %r2, %r25, %r34;
            mad.lo.s32 %r2, %r2, %r26, %r36;
            cvt.s64.s32 %rd7, %r2; shl.b64 %rd7, %rd7, 2; add.u64 %rd8, %rd2, %rd7;
            ld.global.f32 %f3, [%rd8];

            fma.rn.f32 %f1, %f2, %f3, %f1;
        NEXT_KW:
            add.s32 %r36, %r36, 1;
            bra LOOP_KW;
        NEXT_KH:
            add.s32 %r34, %r34, 1;
            bra LOOP_KH;
        NEXT_IC:
            add.s32 %r33, %r33, 1;
            bra LOOP_IC;
        END_CONV_LOOPS:
            ld.param.u32 %r1, [p_act];
            setp.eq.s32 %p5, %r1, 1;
            @%p5 bra CONV_RELU;
            setp.eq.s32 %p6, %r1, 2;
            @%p6 bra CONV_RELU6;
            setp.eq.s32 %p7, %r1, 3;
            @%p7 bra CONV_SILU;
            bra STORE_CONV;
        CONV_RELU:
            max.f32 %f1, %f1, 0f00000000;
            bra STORE_CONV;
        CONV_RELU6:
            max.f32 %f1, %f1, 0f00000000;
            min.f32 %f1, %f1, 0f40C00000;
            bra STORE_CONV;
        CONV_SILU:
            neg.f32 %f4, %f1;
            mul.f32 %f4, %f4, 0f3FB8AA3B;
            ex2.approx.f32 %f5, %f4;
            add.f32 %f5, %f5, 0f3F800000;
            rcp.approx.f32 %f5, %f5;
            mul.f32 %f1, %f1, %f5;
        STORE_CONV:
            mad.lo.s32 %r3, %r9, %r11, %r8;
            mad.lo.s32 %r3, %r3, %r10, %r4;
            cvt.s64.s32 %rd9, %r3; shl.b64 %rd9, %rd9, 2; add.u64 %rd10, %rd4, %rd9;
            st.global.f32 [%rd10], %f1;
        DONE_CONV:
            ret;
        }

        .visible .entry onnx_rmsnorm(
            .param .u64 p_x, .param .u64 p_s, .param .u64 p_y,
            .param .u32 p_outer, .param .u32 p_norm, .param .u32 p_slen, .param .f32 p_eps
        )
        {
            .shared .f32 smem[256];
            .reg .pred %p<6>;
            .reg .u32 %r<12>;
            .reg .b64 %rd<13>;
            .reg .f32 %f<10>;

            mov.u32 %r1, %ctaid.x; // row
            ld.param.u32 %r2, [p_outer];
            setp.ge.u32 %p1, %r1, %r2;
            @%p1 bra DONE_RMS;

            ld.param.u64 %rd1, [p_x];
            ld.param.u64 %rd2, [p_s];
            ld.param.u64 %rd3, [p_y];
            ld.param.u32 %r3, [p_norm];
            ld.param.u32 %r4, [p_slen];
            ld.param.f32 %f1, [p_eps];

            mov.u32 %r5, %tid.x;
            mov.u32 %r6, %ntid.x;
            mul.lo.u32 %r7, %r1, %r3; // baseOff

            mov.f32 %f2, 0f00000000;
            mov.u32 %r8, %r5;
        SUMSQ_LOOP:
            setp.ge.u32 %p2, %r8, %r3;
            @%p2 bra END_SUMSQ;
            add.u32 %r9, %r7, %r8;
            cvt.u64.u32 %rd4, %r9; shl.b64 %rd4, %rd4, 2; add.u64 %rd5, %rd1, %rd4;
            ld.global.f32 %f3, [%rd5];
            fma.rn.f32 %f2, %f3, %f3, %f2;
            add.u32 %r8, %r8, %r6;
            bra SUMSQ_LOOP;
        END_SUMSQ:
            mov.u64 %rd10, smem;
            cvt.u64.u32 %rd6, %r5; shl.b64 %rd6, %rd6, 2;
            add.u64 %rd11, %rd10, %rd6;
            st.shared.f32 [%rd11], %f2;
            bar.sync 0;

            shr.u32 %r9, %r6, 1;
        RED_LOOP:
            setp.eq.u32 %p3, %r9, 0;
            @%p3 bra END_RED;
            setp.ge.u32 %p4, %r5, %r9;
            @%p4 bra RED_WAIT;
            add.u32 %r10, %r5, %r9;
            cvt.u64.u32 %rd7, %r10; shl.b64 %rd7, %rd7, 2;
            add.u64 %rd12, %rd10, %rd7;
            ld.shared.f32 %f4, [%rd12];
            ld.shared.f32 %f5, [%rd11];
            add.f32 %f5, %f5, %f4;
            st.shared.f32 [%rd11], %f5;
        RED_WAIT:
            bar.sync 0;
            shr.u32 %r9, %r9, 1;
            bra RED_LOOP;
        END_RED:
            ld.shared.f32 %f6, [%rd10];
            cvt.rn.f32.u32 %f7, %r3;
            div.rn.f32 %f6, %f6, %f7;
            add.f32 %f6, %f6, %f1;
            rsqrt.approx.f32 %f6, %f6;

            mov.u32 %r8, %r5;
        NORM_LOOP:
            setp.ge.u32 %p5, %r8, %r3;
            @%p5 bra DONE_RMS;
            add.u32 %r9, %r7, %r8;
            cvt.u64.u32 %rd4, %r9; shl.b64 %rd4, %rd4, 2;
            add.u64 %rd5, %rd1, %rd4;
            ld.global.f32 %f8, [%rd5];
            rem.u32 %r11, %r8, %r4;
            cvt.u64.u32 %rd8, %r11; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
            ld.global.f32 %f9, [%rd8];
            mul.f32 %f8, %f8, %f6;
            mul.f32 %f8, %f8, %f9;
            add.u64 %rd9, %rd3, %rd4;
            st.global.f32 [%rd9], %f8;
            add.u32 %r8, %r8, %r6;
            bra NORM_LOOP;
        DONE_RMS:
            ret;
        }

        .visible .entry onnx_attention_sdpa(
            .param .u64 p_q, .param .u64 p_k, .param .u64 p_v, .param .u64 p_out,
            .param .u32 p_batch, .param .u32 p_qh, .param .u32 p_kvh, .param .u32 p_qs, .param .u32 p_ks, .param .u32 p_hd,
            .param .f32 p_scale, .param .u32 p_causal
        )
        {
            .shared .f32 sdot[256];
            .reg .pred %p<10>;
            .reg .u32 %r<20>;
            .reg .b64 %rd<17>;
            .reg .f32 %f<16>;

            mov.u32 %r1, %ctaid.x; // qs
            mov.u32 %r2, %ctaid.y; // bh
            ld.param.u32 %r3, [p_qh];
            ld.param.u32 %r4, [p_batch];
            rem.u32 %r5, %r2, %r3; // qh
            div.u32 %r6, %r2, %r3; // b
            ld.param.u32 %r7, [p_qs];
            setp.ge.u32 %p1, %r6, %r4;
            setp.ge.u32 %p2, %r1, %r7;
            or.pred %p3, %p1, %p2;
            @%p3 bra DONE_ATTN;

            ld.param.u32 %r8, [p_kvh];
            ld.param.u32 %r9, [p_ks];
            ld.param.u32 %r10, [p_hd];
            div.u32 %r11, %r3, %r8;
            div.u32 %r12, %r5, %r11; // kvh

            // qOff = ((b * qh_cnt + qh) * qs_cnt + qs) * hd
            mad.lo.u32 %r13, %r6, %r3, %r5;
            mad.lo.u32 %r13, %r13, %r7, %r1;
            mul.lo.u32 %r13, %r13, %r10;

            // kvBase = (b * kvh_cnt + kvh) * ks_cnt * hd
            mad.lo.u32 %r14, %r6, %r8, %r12;
            mul.lo.u32 %r14, %r14, %r9;
            mul.lo.u32 %r14, %r14, %r10;

            ld.param.u64 %rd1, [p_q];
            ld.param.u64 %rd2, [p_k];
            ld.param.u64 %rd3, [p_v];
            ld.param.u64 %rd4, [p_out];
            ld.param.f32 %f1, [p_scale];
            ld.param.u32 %r15, [p_causal];

            mov.u32 %r16, %tid.x; // d
            mov.f32 %f2, 0f00000000; // qVal
            setp.ge.u32 %p4, %r16, %r10;
            @%p4 bra SKIP_Q_ATTN;
            add.u32 %r17, %r13, %r16;
            cvt.u64.u32 %rd5, %r17; shl.b64 %rd5, %rd5, 2; add.u64 %rd6, %rd1, %rd5;
            ld.global.f32 %f2, [%rd6];
        SKIP_Q_ATTN:
            mov.f32 %f3, 0fFF800000; // rowMax = -inf
            mov.f32 %f4, 0f00000000; // rowSum = 0
            mov.f32 %f5, 0f00000000; // acc = 0

            mov.u32 %r17, %r9; // limit
            setp.eq.u32 %p5, %r15, 0;
            @%p5 bra SET_KS_LOOP;
            add.u32 %r18, %r1, 1;
            min.u32 %r17, %r18, %r9;
        SET_KS_LOOP:
            mov.u32 %r18, 0; // ks
            mov.u32 %r19, %ntid.x;
        KS_LOOP:
            setp.ge.u32 %p6, %r18, %r17;
            @%p6 bra WRITE_ATTN;

            mad.lo.u32 %r1, %r18, %r10, %r14; // kOff
            mov.f32 %f6, 0f00000000;
            @%p4 bra SKIP_K_ATTN;
            add.u32 %r2, %r1, %r16;
            cvt.u64.u32 %rd7, %r2; shl.b64 %rd7, %rd7, 2; add.u64 %rd8, %rd2, %rd7;
            ld.global.f32 %f7, [%rd8];
            mul.f32 %f6, %f2, %f7;
        SKIP_K_ATTN:
            mov.u64 %rd14, sdot;
            cvt.u64.u32 %rd9, %r16; shl.b64 %rd9, %rd9, 2;
            add.u64 %rd15, %rd14, %rd9;
            st.shared.f32 [%rd15], %f6;
            bar.sync 0;

            shr.u32 %r3, %r19, 1;
        ATTN_RED:
            setp.eq.u32 %p7, %r3, 0;
            @%p7 bra END_ATTN_RED;
            setp.ge.u32 %p8, %r16, %r3;
            @%p8 bra ATTN_RED_WAIT;
            add.u32 %r4, %r16, %r3;
            cvt.u64.u32 %rd10, %r4; shl.b64 %rd10, %rd10, 2;
            add.u64 %rd16, %rd14, %rd10;
            ld.shared.f32 %f8, [%rd16];
            ld.shared.f32 %f9, [%rd15];
            add.f32 %f9, %f9, %f8;
            st.shared.f32 [%rd15], %f9;
        ATTN_RED_WAIT:
            bar.sync 0;
            shr.u32 %r3, %r3, 1;
            bra ATTN_RED;
        END_ATTN_RED:
            ld.shared.f32 %f10, [%rd14];
            mul.f32 %f10, %f10, %f1; // score
            max.f32 %f11, %f3, %f10; // newMax

            mov.f32 %f12, 0f00000000;
            setp.eq.u32 %p9, %r18, 0;
            @%p9 bra SKIP_ALPHA;
            sub.f32 %f13, %f3, %f11;
            mul.f32 %f13, %f13, 0f3FB8AA3B;
            ex2.approx.f32 %f12, %f13; // alpha
        SKIP_ALPHA:
            sub.f32 %f14, %f10, %f11;
            mul.f32 %f14, %f14, 0f3FB8AA3B;
            ex2.approx.f32 %f14, %f14; // p

            @%p4 bra SKIP_V_ATTN;
            add.u32 %r2, %r1, %r16;
            cvt.u64.u32 %rd11, %r2; shl.b64 %rd11, %rd11, 2; add.u64 %rd12, %rd3, %rd11;
            ld.global.f32 %f15, [%rd12];
            mul.f32 %f5, %f5, %f12;
            fma.rn.f32 %f5, %f14, %f15, %f5;
        SKIP_V_ATTN:
            fma.rn.f32 %f4, %f4, %f12, %f14;
            mov.f32 %f3, %f11;
            bar.sync 0;
            add.u32 %r18, %r18, 1;
            bra KS_LOOP;
        WRITE_ATTN:
            @%p4 bra DONE_ATTN;
            div.rn.f32 %f5, %f5, %f4;
            add.u32 %r17, %r13, %r16;
            cvt.u64.u32 %rd5, %r17; shl.b64 %rd5, %rd5, 2; add.u64 %rd13, %rd4, %rd5;
            st.global.f32 [%rd13], %f5;
        DONE_ATTN:
            ret;
        }

        .visible .entry onnx_matmul_4bit(
            .param .u64 p_a, .param .u64 p_b, .param .u64 p_s, .param .u64 p_c,
            .param .u32 p_m, .param .u32 p_k, .param .u32 p_n, .param .u32 p_bs, .param .u32 p_bpc, .param .u32 p_blob
        )
        {
            .reg .pred %p<6>;
            .reg .u32 %r<22>;
            .reg .b64 %rd<12>;
            .reg .f32 %f<10>;

            mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
            mad.lo.u32 %r4, %r1, %r2, %r3; // ni
            mov.u32 %r5, %ctaid.y; // mi
            ld.param.u32 %r6, [p_m];
            ld.param.u32 %r7, [p_k];
            ld.param.u32 %r8, [p_n];
            setp.ge.u32 %p1, %r4, %r8;
            setp.ge.u32 %p2, %r5, %r6;
            or.pred %p3, %p1, %p2;
            @%p3 bra DONE_M4;

            ld.param.u64 %rd1, [p_a];
            ld.param.u64 %rd2, [p_b];
            ld.param.u64 %rd3, [p_s];
            ld.param.u64 %rd4, [p_c];
            ld.param.u32 %r9, [p_bs];
            ld.param.u32 %r10, [p_bpc];
            ld.param.u32 %r11, [p_blob];

            mul.lo.u32 %r12, %r5, %r7; // aBase
            mul.lo.u32 %r13, %r4, %r10; // sColBase
            mul.lo.u32 %r14, %r13, %r11; // bColBase

            mov.f32 %f1, 0f00000000; // acc
            mov.u32 %r15, 0; // bi
        BI_LOOP_M4:
            setp.ge.u32 %p4, %r15, %r10;
            @%p4 bra STORE_M4;

            mul.lo.u32 %r16, %r15, %r9; // kStart
            add.u32 %r17, %r16, %r9;
            min.u32 %r17, %r17, %r7; // kEnd

            add.u32 %r18, %r13, %r15;
            cvt.u64.u32 %rd5, %r18; shl.b64 %rd5, %rd5, 2; add.u64 %rd6, %rd3, %rd5;
            ld.global.f32 %f2, [%rd6]; // scale

            mad.lo.u32 %r18, %r15, %r11, %r14; // blobOff
            mov.f32 %f3, 0f00000000; // bDot
            mov.f32 %f4, 0f00000000; // aSum

            mov.u32 %r19, %r16; // ki
        KI_LOOP_M4:
            setp.ge.u32 %p5, %r19, %r17;
            @%p5 bra END_KI_M4;
            sub.u32 %r20, %r19, %r16; // inBlock
            shr.u32 %r21, %r20, 1;
            add.u32 %r21, %r18, %r21;
            cvt.u64.u32 %rd7, %r21; add.u64 %rd8, %rd2, %rd7;
            ld.global.u8 %r1, [%rd8];
            and.b32 %r2, %r20, 1;
            shl.b32 %r2, %r2, 2;
            shr.u32 %r1, %r1, %r2;
            and.b32 %r1, %r1, 15;
            cvt.rn.f32.u32 %f5, %r1;

            add.u32 %r3, %r12, %r19;
            cvt.u64.u32 %rd9, %r3; shl.b64 %rd9, %rd9, 2; add.u64 %rd10, %rd1, %rd9;
            ld.global.f32 %f6, [%rd10];

            fma.rn.f32 %f3, %f5, %f6, %f3;
            add.f32 %f4, %f4, %f6;
            add.u32 %r19, %r19, 1;
            bra KI_LOOP_M4;
        END_KI_M4:
            fma.rn.f32 %f7, %f4, 0fC1000000, %f3; // bDot - 8*aSum
            fma.rn.f32 %f1, %f7, %f2, %f1;
            add.u32 %r15, %r15, 1;
            bra BI_LOOP_M4;
        STORE_M4:
            mad.lo.u32 %r18, %r5, %r8, %r4;
            cvt.u64.u32 %rd11, %r18; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd4, %rd11;
            st.global.f32 [%rd11], %f1;
        DONE_M4:
            ret;
        }
        """;
}
