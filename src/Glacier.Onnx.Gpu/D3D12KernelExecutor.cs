using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Vortice.Direct3D12;

namespace Glacier.Onnx.Gpu;

/// <summary>
/// Real Windows hardware DirectML / D3D12 HLSL compute executor.
/// Explicitly verifies hardware DirectML adapter presence via <see cref="DirectMlGraphDelegate"/>
/// with <c>allowSoftwareFallback: false</c> (rejecting WARP/CPU fallbacks) and executes compiled
/// DXBC compute shaders on GPU hardware via <see cref="D3D12ComputeEngine"/>.
/// </summary>
[SupportedOSPlatform("windows")]
internal sealed class D3D12KernelExecutor : IDisposable
{
    private readonly D3D12ComputeEngine _engine;
    private readonly string _adapterName;
    private bool _disposed;

    public string DeviceName => _adapterName;

    [SupportedOSPlatform("windows")]
    public static D3D12KernelExecutor CreateVerifiedHardware()
    {
        if (!OperatingSystem.IsWindows())
        {
            throw new PlatformNotSupportedException("DirectML / D3D12 backend is only supported on Windows.");
        }

        if (!DirectMlDriver.IsAvailable())
        {
            throw new PlatformNotSupportedException("DirectML.dll or hardware D3D12 adapter is unavailable.");
        }

        // Strict hardware gate: explicitly forbid silent SoftwareFallback!
        using var dmlGate = new DirectMlGraphDelegate(allowSoftwareFallback: false);
        if (dmlGate.ExecutionMode != DirectMlExecutionMode.HardwareDirectMl)
        {
            throw new PlatformNotSupportedException(
                $"Hardware DirectML required, but driver reported {dmlGate.ExecutionMode}.");
        }

        var engine = new D3D12ComputeEngine();
        engine.Initialize();
        return new D3D12KernelExecutor(engine, engine.DeviceInfo.DeviceName);
    }

    private D3D12KernelExecutor(D3D12ComputeEngine engine, string adapterName)
    {
        _engine = engine;
        _adapterName = adapterName;
    }

    public ID3D12Resource AllocFloatBuffer(int floatCount)
        => _engine.AllocateDeviceBuffer((ulong)Math.Max(4, floatCount) * 4UL);

    public ID3D12Resource AllocByteBuffer(int byteCount)
        => _engine.AllocateDeviceBuffer((ulong)Math.Max(4, (byteCount + 3) & ~3));

    public void UploadFloats(ID3D12Resource buf, ReadOnlySpan<float> src)
        => _engine.UploadBuffer(buf, src);

    public void UploadBytes(ID3D12Resource buf, ReadOnlySpan<byte> src)
    {
        int paddedUints = (src.Length + 3) / 4;
        uint[] tmp = new uint[Math.Max(1, paddedUints)];
        src.CopyTo(MemoryMarshal.AsBytes(tmp.AsSpan()));
        _engine.UploadBuffer<uint>(buf, tmp);
    }

    public void DownloadFloats(ID3D12Resource buf, Span<float> dst)
        => _engine.DownloadBuffer(buf, dst);

    public void DispatchElemBinary(ID3D12Resource a, ID3D12Resource b, ID3D12Resource c, int n, int bLen, int op)
    {
        uint gx = (uint)((n + 255) / 256);
        Span<uint> root = [(uint)n, (uint)bLen, (uint)op, 0u];
        _engine.DispatchHlsl(HlslElemBinary, "CSMain", [a, b, c], gx, 1, 1, root);
    }

    public void DispatchElemUnary(ID3D12Resource x, ID3D12Resource y, int n, int act, float alpha)
    {
        uint gx = (uint)((n + 255) / 256);
        uint alphaBits = BitConverter.SingleToUInt32Bits(alpha);
        Span<uint> root = [(uint)n, (uint)act, alphaBits, 0u];
        _engine.DispatchHlsl(HlslElemUnary, "CSMain", [x, y], gx, 1, 1, root);
    }

    public void DispatchGemm(
        ID3D12Resource a, ID3D12Resource b, ID3D12Resource bias, ID3D12Resource c,
        int m, int k, int n, int transA, int transB,
        float alpha, float beta, int biasLen, int act)
    {
        uint gx = (uint)((n + 15) / 16);
        uint gy = (uint)((m + 15) / 16);
        uint flags = (uint)((transA & 1) | ((transB & 1) << 1) | ((act & 0xFF) << 2));
        Span<uint> root =
        [
            (uint)m, (uint)k, (uint)n, flags,
            BitConverter.SingleToUInt32Bits(alpha), BitConverter.SingleToUInt32Bits(beta),
            (uint)biasLen, 0u
        ];
        _engine.DispatchHlsl(HlslGemm, "CSMain", [a, b, bias, c], gx, gy, 1, root);
    }

    public void DispatchConv2D(
        ID3D12Resource x, ID3D12Resource w, ID3D12Resource bias, ID3D12Resource y,
        int batch, int inC, int inH, int inW,
        int outC, int kH, int kW, int outH, int outW,
        int sH, int sW, int pT, int pL, int dH, int dW,
        int groups, int hasBias, int act)
    {
        uint gx = (uint)((outW + 15) / 16);
        uint gy = (uint)((outH + 15) / 16);
        uint gz = (uint)(batch * outC);
        Span<uint> root =
        [
            (uint)((batch & 0xFFFF) | ((inC & 0xFFFF) << 16)),
            (uint)((inH & 0xFFFF) | ((inW & 0xFFFF) << 16)),
            (uint)((outC & 0xFFFF) | ((kH & 0xFF) << 16) | ((kW & 0xFF) << 24)),
            (uint)((outH & 0xFFFF) | ((outW & 0xFFFF) << 16)),
            (uint)((sH & 0xFF) | ((sW & 0xFF) << 8) | ((dH & 0xFF) << 16) | ((dW & 0xFF) << 24)),
            (uint)((pT & 0xFFFF) | ((pL & 0xFFFF) << 16)),
            (uint)((groups & 0xFFFF) | ((hasBias & 1) << 16) | ((act & 0xFF) << 17)),
            0u
        ];
        _engine.DispatchHlsl(HlslConv2D, "CSMain", [x, w, bias, y], gx, gy, gz, root);
    }

    public void DispatchRmsNorm(ID3D12Resource x, ID3D12Resource scale, ID3D12Resource y, int outer, int normSize, int scaleLen, float eps)
    {
        Span<uint> root = [(uint)outer, (uint)normSize, (uint)scaleLen, BitConverter.SingleToUInt32Bits(eps)];
        _engine.DispatchHlsl(HlslRmsNorm, "CSMain", [x, scale, y], (uint)outer, 1, 1, root);
    }

    public void DispatchMatMul4Bit(
        ID3D12Resource a, ID3D12Resource bPacked, ID3D12Resource scales, ID3D12Resource c,
        int m, int k, int n, int blockSize, int blocksPerCol, int blobBytes)
    {
        uint gx = (uint)((n + 63) / 64);
        Span<uint> root = [(uint)m, (uint)k, (uint)n, (uint)blockSize, (uint)blocksPerCol, (uint)blobBytes, 0u, 0u];
        _engine.DispatchHlsl(HlslMatMul4Bit, "CSMain", [a, bPacked, scales, c], gx, (uint)m, 1, root);
    }

    public void DispatchAttentionSdpa(
        ID3D12Resource q, ID3D12Resource k, ID3D12Resource v, ID3D12Resource output,
        int batch, int qHeads, int kvHeads, int qSeq, int kSeq, int headDim,
        float scale, int isCausal)
    {
        Span<uint> root =
        [
            (uint)batch, (uint)qHeads, (uint)kvHeads, (uint)qSeq,
            (uint)kSeq, (uint)headDim, BitConverter.SingleToUInt32Bits(scale), (uint)isCausal
        ];
        _engine.DispatchHlsl(HlslAttentionSdpa, "CSMain", [q, k, v, output], (uint)qSeq, (uint)(batch * qHeads), 1, root);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _engine.Dispose();
    }

    private const string HlslActivationHelper = """
        float apply_act(float v, uint act) {
            if (act == 1u) return max(v, 0.0f);
            if (act == 2u) return clamp(v, 0.0f, 6.0f);
            if (act == 3u) return v / (1.0f + exp(-v));
            if (act == 4u) {
                float x3 = v * v * v;
                return 0.5f * v * (1.0f + tanh(0.79788456f * (v + 0.044715f * x3)));
            }
            if (act == 5u) return 1.0f / (1.0f + exp(-v));
            if (act == 6u) return tanh(v);
            return v;
        }
        """;

    private const string HlslElemBinary = """
        RWByteAddressBuffer BufA : register(u0);
        RWByteAddressBuffer BufB : register(u1);
        RWByteAddressBuffer BufC : register(u2);
        cbuffer Params : register(b0) { uint n; uint bLen; uint op; uint pad0; };

        [numthreads(256, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint idx = dtid.x;
            if (idx >= n) return;
            float av = asfloat(BufA.Load(idx * 4u));
            uint bi = (bLen == 1u) ? 0u : (idx % bLen);
            float bv = asfloat(BufB.Load(bi * 4u));
            float res = (op == 0u) ? (av + bv) : (op == 1u) ? (av - bv) : (op == 2u) ? (av * bv) : (av / bv);
            BufC.Store(idx * 4u, asuint(res));
        }
        """;

    private const string HlslElemUnary = HlslActivationHelper + """
        RWByteAddressBuffer BufX : register(u0);
        RWByteAddressBuffer BufY : register(u1);
        cbuffer Params : register(b0) { uint n; uint act; uint alphaBits; uint pad0; };

        [numthreads(256, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint idx = dtid.x;
            if (idx >= n) return;
            float v = asfloat(BufX.Load(idx * 4u));
            float res = (act == 7u) ? ((v >= 0.0f) ? v : v * asfloat(alphaBits)) : apply_act(v, act);
            BufY.Store(idx * 4u, asuint(res));
        }
        """;

    private const string HlslGemm = HlslActivationHelper + """
        RWByteAddressBuffer BufA : register(u0);
        RWByteAddressBuffer BufB : register(u1);
        RWByteAddressBuffer BufBias : register(u2);
        RWByteAddressBuffer BufC : register(u3);
        cbuffer Params : register(b0) {
            uint m; uint k; uint n; uint flags;
            uint alphaBits; uint betaBits; uint biasLen; uint p0;
        };

        [numthreads(16, 16, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint col = dtid.x;
            uint row = dtid.y;
            if (row >= m || col >= n) return;
            uint transA = flags & 1u;
            uint transB = (flags >> 1) & 1u;
            uint act = (flags >> 2) & 0xFFu;
            float acc = 0.0f;
            for (uint kk = 0u; kk < k; kk++) {
                uint aIdx = (transA != 0u) ? (kk * m + row) : (row * k + kk);
                uint bIdx = (transB != 0u) ? (col * k + kk) : (kk * n + col);
                acc += asfloat(BufA.Load(aIdx * 4u)) * asfloat(BufB.Load(bIdx * 4u));
            }
            float val = asfloat(alphaBits) * acc;
            if (biasLen > 0u) {
                uint bi = (biasLen == n) ? col : (biasLen == 1u ? 0u : (row * n + col));
                val += asfloat(betaBits) * asfloat(BufBias.Load(bi * 4u));
            }
            BufC.Store((row * n + col) * 4u, asuint(apply_act(val, act)));
        }
        """;

    private const string HlslConv2D = HlslActivationHelper + """
        RWByteAddressBuffer BufX : register(u0);
        RWByteAddressBuffer BufW : register(u1);
        RWByteAddressBuffer BufBias : register(u2);
        RWByteAddressBuffer BufY : register(u3);
        cbuffer Params : register(b0) {
            uint p0; uint p1; uint p2; uint p3;
            uint p4; uint p5; uint flags; uint p7;
        };

        [numthreads(16, 16, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint ow = dtid.x;
            uint oh = dtid.y;
            uint nc = dtid.z;
            uint batch = p0 & 0xFFFFu; uint inC = p0 >> 16;
            uint inH = p1 & 0xFFFFu; uint inW = p1 >> 16;
            uint outC = p2 & 0xFFFFu; uint kH = (p2 >> 16) & 0xFFu; uint kW = (p2 >> 24) & 0xFFu;
            uint outH = p3 & 0xFFFFu; uint outW = p3 >> 16;
            uint sH = p4 & 0xFFu; uint sW = (p4 >> 8) & 0xFFu; uint dH = (p4 >> 16) & 0xFFu; uint dW = (p4 >> 24) & 0xFFu;
            uint pT = p5 & 0xFFFFu; uint pL = p5 >> 16;
            if (ow >= outW || oh >= outH) return;
            uint oc = nc % outC;
            uint ni = nc / outC;
            if (ni >= batch) return;

            uint groups = flags & 0xFFFFu;
            uint hasBias = (flags >> 16) & 1u;
            uint act = (flags >> 17) & 0xFFu;
            uint outCPerG = outC / groups;
            uint inCPerG = inC / groups;
            uint g = oc / outCPerG;
            uint inCStart = g * inCPerG;

            float sum = (hasBias != 0u) ? asfloat(BufBias.Load(oc * 4u)) : 0.0f;
            uint kArea = kH * kW;
            uint totalK = inCPerG * kArea;
            [loop]
            for (uint tk = 0u; tk < totalK; tk++) {
                uint ic = tk / kArea;
                uint rem = tk % kArea;
                uint kh = rem / kW;
                uint kw = rem % kW;
                uint ihRaw = oh * sH + kh * dH;
                uint iwRaw = ow * sW + kw * dW;
                bool inBounds = (ihRaw >= pT) && ((ihRaw - pT) < inH) && (iwRaw >= pL) && ((iwRaw - pL) < inW);
                uint ih = inBounds ? (ihRaw - pT) : 0u;
                uint iw = inBounds ? (iwRaw - pL) : 0u;
                uint xIdx = ((ni * inC + (inCStart + ic)) * inH + ih) * inW + iw;
                uint wIdx = ((oc * inCPerG + ic) * kH + kh) * kW + kw;
                float xv = inBounds ? asfloat(BufX.Load(xIdx * 4u)) : 0.0f;
                sum += xv * asfloat(BufW.Load(wIdx * 4u));
            }
            uint yIdx = ((ni * outC + oc) * outH + oh) * outW + ow;
            BufY.Store(yIdx * 4u, asuint(apply_act(sum, act)));
        }
        """;

    private const string HlslRmsNorm = """
        RWByteAddressBuffer BufX : register(u0);
        RWByteAddressBuffer BufS : register(u1);
        RWByteAddressBuffer BufY : register(u2);
        cbuffer Params : register(b0) { uint outer; uint normSize; uint scaleLen; uint epsBits; };
        groupshared float sdata[256];

        [numthreads(256, 1, 1)]
        void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
            uint row = gid.x;
            if (row >= outer) return;
            uint tid = gtid.x;
            uint baseOff = row * normSize;
            float localSum = 0.0f;
            for (uint i = tid; i < normSize; i += 256u) {
                float v = asfloat(BufX.Load((baseOff + i) * 4u));
                localSum += v * v;
            }
            sdata[tid] = localSum;
            GroupMemoryBarrierWithGroupSync();
            for (uint s = 128u; s > 0u; s >>= 1) {
                if (tid < s) sdata[tid] += sdata[tid + s];
                GroupMemoryBarrierWithGroupSync();
            }
            float invRms = rsqrt(sdata[0] / (float)normSize + asfloat(epsBits));
            for (uint j = tid; j < normSize; j += 256u) {
                float sc = (scaleLen == 1u) ? asfloat(BufS.Load(0u)) : asfloat(BufS.Load((j % scaleLen) * 4u));
                float xv = asfloat(BufX.Load((baseOff + j) * 4u));
                BufY.Store((baseOff + j) * 4u, asuint(xv * invRms * sc));
            }
        }
        """;

    private const string HlslMatMul4Bit = """
        RWByteAddressBuffer BufA : register(u0);
        RWByteAddressBuffer BufB : register(u1);
        RWByteAddressBuffer BufS : register(u2);
        RWByteAddressBuffer BufC : register(u3);
        cbuffer Params : register(b0) {
            uint m; uint k; uint n; uint blockSize;
            uint blocksPerCol; uint blobBytes; uint p0; uint p1;
        };

        [numthreads(64, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint ni = dtid.x;
            uint mi = dtid.y;
            if (ni >= n || mi >= m) return;
            uint aBase = mi * k;
            uint sColBase = ni * blocksPerCol;
            uint bColBase = sColBase * blobBytes;
            float acc = 0.0f;
            for (uint bi = 0u; bi < blocksPerCol; bi++) {
                uint kStart = bi * blockSize;
                uint kEnd = min(k, kStart + blockSize);
                float sc = asfloat(BufS.Load((sColBase + bi) * 4u));
                uint blobOff = bColBase + bi * blobBytes;
                float bDot = 0.0f;
                float aSum = 0.0f;
                for (uint ki = kStart; ki < kEnd; ki++) {
                    uint inBlock = ki - kStart;
                    uint byteAddr = blobOff + (inBlock >> 1);
                    uint word = BufB.Load(byteAddr & ~3u);
                    uint byteVal = (word >> ((byteAddr & 3u) * 8u)) & 0xFFu;
                    uint nib = (byteVal >> ((inBlock & 1u) * 4u)) & 0xFu;
                    float av = asfloat(BufA.Load((aBase + ki) * 4u));
                    bDot += (float)nib * av;
                    aSum += av;
                }
                acc += (bDot - 8.0f * aSum) * sc;
            }
            BufC.Store((mi * n + ni) * 4u, asuint(acc));
        }
        """;

    private const string HlslAttentionSdpa = """
        RWByteAddressBuffer BufQ : register(u0);
        RWByteAddressBuffer BufK : register(u1);
        RWByteAddressBuffer BufV : register(u2);
        RWByteAddressBuffer BufOut : register(u3);
        cbuffer Params : register(b0) {
            uint batch; uint qHeads; uint kvHeads; uint qSeq;
            uint kSeq; uint headDim; uint scaleBits; uint isCausal;
        };
        groupshared float sDot[256];

        [numthreads(128, 1, 1)]
        void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
            uint qs = gid.x;
            uint bh = gid.y;
            uint qh = bh % qHeads;
            uint b = bh / qHeads;
            if (b >= batch || qs >= qSeq) return;
            uint groupSize = max(1u, qHeads / max(1u, kvHeads));
            uint kvh = qh / groupSize;
            uint qOff = ((b * qHeads + qh) * qSeq + qs) * headDim;
            uint kvBase = (b * kvHeads + kvh) * kSeq * headDim;
            uint d = gtid.x;
            float qVal = (d < headDim) ? asfloat(BufQ.Load((qOff + d) * 4u)) : 0.0f;
            float rowMax = -1e38f;
            float rowSum = 0.0f;
            float acc = 0.0f;
            uint limit = (isCausal != 0u) ? min(qs + 1u, kSeq) : kSeq;
            float sc = asfloat(scaleBits);

            for (uint ks = 0u; ks < limit; ks++) {
                uint kOff = kvBase + ks * headDim;
                float partial = (d < headDim) ? (qVal * asfloat(BufK.Load((kOff + d) * 4u))) : 0.0f;
                sDot[d] = partial;
                GroupMemoryBarrierWithGroupSync();
                for (uint s = 64u; s > 0u; s >>= 1) {
                    if (d < s) sDot[d] += sDot[d + s];
                    GroupMemoryBarrierWithGroupSync();
                }
                float score = sDot[0] * sc;
                float newMax = max(rowMax, score);
                float alpha = (ks == 0u) ? 0.0f : exp(rowMax - newMax);
                float p = exp(score - newMax);
                if (d < headDim) {
                    acc = acc * alpha + p * asfloat(BufV.Load((kOff + d) * 4u));
                }
                rowSum = rowSum * alpha + p;
                rowMax = newMax;
                GroupMemoryBarrierWithGroupSync();
            }
            if (d < headDim) {
                BufOut.Store((qOff + d) * 4u, asuint(rowSum > 0.0f ? acc / rowSum : 0.0f));
            }
        }
        """;
}
