using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Glacier.Onnx.Runtime;

public enum FusedActivationKind : byte
{
    None = 0,
    Relu = 1,
    Relu6 = 2,
    Silu = 3,
    Gelu = 4,
    Sigmoid = 5,
    Tanh = 6
}

/// <summary>
/// Pre-packed constant weight panel for cache-blocked FP32 GEMM without per-run transpose/packing.
/// </summary>
internal sealed class PreparedFloatMatrix
{
    public readonly int Rows;
    public readonly int Cols;
    public readonly bool Transposed;
    public readonly float[] PackedB;

    public PreparedFloatMatrix(ReadOnlySpan<float> b, int bRows, int bCols, bool transB)
    {
        Rows = transB ? bCols : bRows; // K
        Cols = transB ? bRows : bCols; // N
        Transposed = transB;
        PackedB = new float[Rows * Cols];
        if (transB)
        {
            SimdKernels.Transpose2D(b, Cols, Rows, PackedB);
        }
        else
        {
            b.CopyTo(PackedB);
        }
    }
}

/// <summary>
/// High-performance SIMD float32 math kernels with AVX-512F / FMA / AVX2 / ARM64 AdvSimd paths,
/// cache-blocked multi-threaded SGEMM, and vectorized polynomial transcendental activations.
/// </summary>
public static unsafe class SimdKernels
{
    public static void Add(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> dst)
    {
        int n = dst.Length;
        if (a.Length < n || b.Length < n)
        {
            throw new ArgumentException($"Input spans (a={a.Length}, b={b.Length}) must be at least dst.Length ({n}).");
        }
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            fixed (float* pA = a, pB = b, pD = dst)
            {
                for (; i <= n - 16; i += 16)
                {
                    Avx512F.Store(pD + i, Avx512F.Add(Avx512F.LoadVector512(pA + i), Avx512F.LoadVector512(pB + i)));
                }
            }
        }
        int w = Vector<float>.Count;
        for (; i <= n - w; i += w)
        {
            var va = new Vector<float>(a.Slice(i, w));
            var vb = new Vector<float>(b.Slice(i, w));
            (va + vb).CopyTo(dst.Slice(i, w));
        }
        for (; i < n; i++) dst[i] = a[i] + b[i];
    }

    public static void Sub(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> dst)
    {
        int n = dst.Length;
        if (a.Length < n || b.Length < n)
        {
            throw new ArgumentException($"Input spans (a={a.Length}, b={b.Length}) must be at least dst.Length ({n}).");
        }
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            fixed (float* pA = a, pB = b, pD = dst)
            {
                for (; i <= n - 16; i += 16)
                {
                    Avx512F.Store(pD + i, Avx512F.Subtract(Avx512F.LoadVector512(pA + i), Avx512F.LoadVector512(pB + i)));
                }
            }
        }
        int w = Vector<float>.Count;
        for (; i <= n - w; i += w)
        {
            var va = new Vector<float>(a.Slice(i, w));
            var vb = new Vector<float>(b.Slice(i, w));
            (va - vb).CopyTo(dst.Slice(i, w));
        }
        for (; i < n; i++) dst[i] = a[i] - b[i];
    }

    public static void Mul(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> dst)
    {
        int n = dst.Length;
        if (a.Length < n || b.Length < n)
        {
            throw new ArgumentException($"Input spans (a={a.Length}, b={b.Length}) must be at least dst.Length ({n}).");
        }
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            fixed (float* pA = a, pB = b, pD = dst)
            {
                for (; i <= n - 16; i += 16)
                {
                    Avx512F.Store(pD + i, Avx512F.Multiply(Avx512F.LoadVector512(pA + i), Avx512F.LoadVector512(pB + i)));
                }
            }
        }
        int w = Vector<float>.Count;
        for (; i <= n - w; i += w)
        {
            var va = new Vector<float>(a.Slice(i, w));
            var vb = new Vector<float>(b.Slice(i, w));
            (va * vb).CopyTo(dst.Slice(i, w));
        }
        for (; i < n; i++) dst[i] = a[i] * b[i];
    }

    public static void Div(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> dst)
    {
        int n = dst.Length;
        if (a.Length < n || b.Length < n)
        {
            throw new ArgumentException($"Input spans (a={a.Length}, b={b.Length}) must be at least dst.Length ({n}).");
        }
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            fixed (float* pA = a, pB = b, pD = dst)
            {
                for (; i <= n - 16; i += 16)
                {
                    Avx512F.Store(pD + i, Avx512F.Divide(Avx512F.LoadVector512(pA + i), Avx512F.LoadVector512(pB + i)));
                }
            }
        }
        int w = Vector<float>.Count;
        for (; i <= n - w; i += w)
        {
            var va = new Vector<float>(a.Slice(i, w));
            var vb = new Vector<float>(b.Slice(i, w));
            (va / vb).CopyTo(dst.Slice(i, w));
        }
        for (; i < n; i++) dst[i] = a[i] / b[i];
    }

    public static void Relu(ReadOnlySpan<float> src, Span<float> dst)
    {
        int n = dst.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            var zero512 = Vector512<float>.Zero;
            fixed (float* pS = src, pD = dst)
            {
                for (; i <= n - 16; i += 16)
                {
                    Avx512F.Store(pD + i, Avx512F.Max(Avx512F.LoadVector512(pS + i), zero512));
                }
            }
        }
        int w = Vector<float>.Count;
        var zero = Vector<float>.Zero;
        for (; i <= n - w; i += w)
        {
            var v = new Vector<float>(src.Slice(i, w));
            Vector.Max(v, zero).CopyTo(dst.Slice(i, w));
        }
        for (; i < n; i++) dst[i] = src[i] > 0f ? src[i] : 0f;
    }

    public static void Clip(ReadOnlySpan<float> src, Span<float> dst, float min, float max)
    {
        int n = dst.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            var vmin512 = Vector512.Create(min);
            var vmax512 = Vector512.Create(max);
            fixed (float* pS = src, pD = dst)
            {
                for (; i <= n - 16; i += 16)
                {
                    Avx512F.Store(pD + i, Avx512F.Min(Avx512F.Max(Avx512F.LoadVector512(pS + i), vmin512), vmax512));
                }
            }
        }
        int w = Vector<float>.Count;
        var vmin = new Vector<float>(min);
        var vmax = new Vector<float>(max);
        for (; i <= n - w; i += w)
        {
            var v = new Vector<float>(src.Slice(i, w));
            Vector.Min(Vector.Max(v, vmin), vmax).CopyTo(dst.Slice(i, w));
        }
        for (; i < n; i++)
        {
            float x = src[i];
            dst[i] = x < min ? min : (x > max ? max : x);
        }
    }

    public static void LeakyRelu(ReadOnlySpan<float> src, Span<float> dst, float alpha)
    {
        int n = dst.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            var zero512 = Vector512<float>.Zero;
            var valpha512 = Vector512.Create(alpha);
            fixed (float* pS = src, pD = dst)
            {
                for (; i <= n - 16; i += 16)
                {
                    var v = Avx512F.LoadVector512(pS + i);
                    var pos = Avx512F.Max(v, zero512);
                    var neg = Avx512F.Multiply(Avx512F.Min(v, zero512), valpha512);
                    Avx512F.Store(pD + i, Avx512F.Add(pos, neg));
                }
            }
        }
        int w = Vector<float>.Count;
        var zero = Vector<float>.Zero;
        var valpha = new Vector<float>(alpha);
        for (; i <= n - w; i += w)
        {
            var v = new Vector<float>(src.Slice(i, w));
            var pos = Vector.Max(v, zero);
            var neg = Vector.Min(v, zero) * valpha;
            (pos + neg).CopyTo(dst.Slice(i, w));
        }
        for (; i < n; i++) dst[i] = src[i] >= 0f ? src[i] : src[i] * alpha;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> FastExp512(Vector512<float> x)
    {
        var maxV = Vector512.Create(88.37626f);
        var minV = Vector512.Create(-87.33655f);
        x = Avx512F.Min(Avx512F.Max(x, minV), maxV);

        var log2E = Vector512.Create(1.44269504f);
        var ln2Hi = Vector512.Create(0.693145751953125f);
        var ln2Lo = Vector512.Create(1.4286068203094172e-6f);

        var kFloat = Avx512F.RoundScale(Avx512F.Multiply(x, log2E), 0x00); // round to nearest even
        var r = Avx512F.FusedMultiplyAddNegated(kFloat, ln2Hi, x);
        r = Avx512F.FusedMultiplyAddNegated(kFloat, ln2Lo, r);

        var c6 = Vector512.Create(0.0013888889f);
        var c5 = Vector512.Create(0.008333334f);
        var c4 = Vector512.Create(0.041666668f);
        var c3 = Vector512.Create(0.16666667f);
        var c2 = Vector512.Create(0.5f);
        var one = Vector512.Create(1.0f);

        var p = Avx512F.FusedMultiplyAdd(r, c6, c5);
        p = Avx512F.FusedMultiplyAdd(r, p, c4);
        p = Avx512F.FusedMultiplyAdd(r, p, c3);
        p = Avx512F.FusedMultiplyAdd(r, p, c2);
        p = Avx512F.FusedMultiplyAdd(r, p, one);
        p = Avx512F.FusedMultiplyAdd(r, p, one);

        var kInt = Avx512F.ConvertToVector512Int32(kFloat);
        var pow2k = Avx512F.ShiftLeftLogical(Avx512F.Add(kInt, Vector512.Create(127)), 23).AsSingle();
        return Avx512F.Multiply(p, pow2k);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> FastExp256(Vector256<float> x)
    {
        var maxV = Vector256.Create(88.37626f);
        var minV = Vector256.Create(-87.33655f);
        x = Avx.Min(Avx.Max(x, minV), maxV);

        var log2E = Vector256.Create(1.44269504f);
        var ln2Hi = Vector256.Create(0.693145751953125f);
        var ln2Lo = Vector256.Create(1.4286068203094172e-6f);

        var kFloat = Avx.RoundToNearestInteger(Avx.Multiply(x, log2E));
        var r = Fma.IsSupported
            ? Fma.MultiplyAddNegated(kFloat, ln2Lo, Fma.MultiplyAddNegated(kFloat, ln2Hi, x))
            : Avx.Subtract(Avx.Subtract(x, Avx.Multiply(kFloat, ln2Hi)), Avx.Multiply(kFloat, ln2Lo));

        var c6 = Vector256.Create(0.0013888889f);
        var c5 = Vector256.Create(0.008333334f);
        var c4 = Vector256.Create(0.041666668f);
        var c3 = Vector256.Create(0.16666667f);
        var c2 = Vector256.Create(0.5f);
        var one = Vector256.Create(1.0f);

        Vector256<float> p;
        if (Fma.IsSupported)
        {
            p = Fma.MultiplyAdd(r, c6, c5);
            p = Fma.MultiplyAdd(r, p, c4);
            p = Fma.MultiplyAdd(r, p, c3);
            p = Fma.MultiplyAdd(r, p, c2);
            p = Fma.MultiplyAdd(r, p, one);
            p = Fma.MultiplyAdd(r, p, one);
        }
        else
        {
            p = Avx.Add(Avx.Multiply(r, c6), c5);
            p = Avx.Add(Avx.Multiply(r, p), c4);
            p = Avx.Add(Avx.Multiply(r, p), c3);
            p = Avx.Add(Avx.Multiply(r, p), c2);
            p = Avx.Add(Avx.Multiply(r, p), one);
            p = Avx.Add(Avx.Multiply(r, p), one);
        }

        var kInt = Avx.ConvertToVector256Int32(kFloat);
        var pow2k = Avx2.ShiftLeftLogical(Avx2.Add(kInt, Vector256.Create(127)), 23).AsSingle();
        return Avx.Multiply(p, pow2k);
    }

    public static void Exp(ReadOnlySpan<float> src, Span<float> dst)
    {
        int n = dst.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            fixed (float* pS = src, pD = dst)
            {
                for (; i <= n - 16; i += 16)
                {
                    Avx512F.Store(pD + i, FastExp512(Avx512F.LoadVector512(pS + i)));
                }
            }
        }
        if (Avx2.IsSupported && n - i >= 8)
        {
            fixed (float* pS = src, pD = dst)
            {
                for (; i <= n - 8; i += 8)
                {
                    Avx.Store(pD + i, FastExp256(Avx.LoadVector256(pS + i)));
                }
            }
        }
        for (; i < n; i++) dst[i] = MathF.Exp(src[i]);
    }

    public static void Sigmoid(ReadOnlySpan<float> src, Span<float> dst)
    {
        int n = dst.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            var one = Vector512.Create(1.0f);
            var negZero = Vector512.Create(-0.0f);
            fixed (float* pS = src, pD = dst)
            {
                for (; i <= n - 16; i += 16)
                {
                    var x = Avx512F.LoadVector512(pS + i);
                    var negX = Vector512.Xor(x, negZero);
                    var denom = Avx512F.Add(one, FastExp512(negX));
                    Avx512F.Store(pD + i, Avx512F.Divide(one, denom));
                }
            }
        }
        if (Avx2.IsSupported && n - i >= 8)
        {
            var one = Vector256.Create(1.0f);
            var negZero = Vector256.Create(-0.0f);
            fixed (float* pS = src, pD = dst)
            {
                for (; i <= n - 8; i += 8)
                {
                    var x = Avx.LoadVector256(pS + i);
                    var negX = Avx.Xor(x, negZero);
                    var denom = Avx.Add(one, FastExp256(negX));
                    Avx.Store(pD + i, Avx.Divide(one, denom));
                }
            }
        }
        for (; i < n; i++)
        {
            float x = src[i];
            dst[i] = x >= 0f ? 1f / (1f + MathF.Exp(-x)) : MathF.Exp(x) / (1f + MathF.Exp(x));
        }
    }

    public static void Tanh(ReadOnlySpan<float> src, Span<float> dst)
    {
        int n = dst.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            var one = Vector512.Create(1.0f);
            var negTwo = Vector512.Create(-2.0f);
            var signMask = Vector512.Create(-0.0f);
            var absMask = Vector512.Create(0x7FFF_FFFFu).AsSingle();
            fixed (float* pS = src, pD = dst)
            {
                for (; i <= n - 16; i += 16)
                {
                    var x = Avx512F.LoadVector512(pS + i);
                    var ax = Vector512.BitwiseAnd(x, absMask);
                    var sign = Vector512.BitwiseAnd(x, signMask);
                    var em2x = FastExp512(Avx512F.Multiply(ax, negTwo));
                    var resAbs = Avx512F.Divide(Avx512F.Subtract(one, em2x), Avx512F.Add(one, em2x));
                    Avx512F.Store(pD + i, Vector512.BitwiseOr(resAbs, sign));
                }
            }
        }
        if (Avx2.IsSupported && n - i >= 8)
        {
            var one = Vector256.Create(1.0f);
            var negTwo = Vector256.Create(-2.0f);
            var signMask = Vector256.Create(-0.0f);
            var absMask = Vector256.Create(0x7FFF_FFFFu).AsSingle();
            fixed (float* pS = src, pD = dst)
            {
                for (; i <= n - 8; i += 8)
                {
                    var x = Avx.LoadVector256(pS + i);
                    var ax = Avx.And(x, absMask);
                    var sign = Avx.And(x, signMask);
                    var em2x = FastExp256(Avx.Multiply(ax, negTwo));
                    var resAbs = Avx.Divide(Avx.Subtract(one, em2x), Avx.Add(one, em2x));
                    Avx.Store(pD + i, Avx.Or(resAbs, sign));
                }
            }
        }
        for (; i < n; i++) dst[i] = MathF.Tanh(src[i]);
    }

    public static void Silu(ReadOnlySpan<float> src, Span<float> dst)
    {
        int n = dst.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            var one = Vector512.Create(1.0f);
            var negZero = Vector512.Create(-0.0f);
            fixed (float* pS = src, pD = dst)
            {
                for (; i <= n - 16; i += 16)
                {
                    var x = Avx512F.LoadVector512(pS + i);
                    var negX = Vector512.Xor(x, negZero);
                    var sig = Avx512F.Divide(one, Avx512F.Add(one, FastExp512(negX)));
                    Avx512F.Store(pD + i, Avx512F.Multiply(x, sig));
                }
            }
        }
        if (Avx2.IsSupported && n - i >= 8)
        {
            var one = Vector256.Create(1.0f);
            var negZero = Vector256.Create(-0.0f);
            fixed (float* pS = src, pD = dst)
            {
                for (; i <= n - 8; i += 8)
                {
                    var x = Avx.LoadVector256(pS + i);
                    var negX = Avx.Xor(x, negZero);
                    var sig = Avx.Divide(one, Avx.Add(one, FastExp256(negX)));
                    Avx.Store(pD + i, Avx.Multiply(x, sig));
                }
            }
        }
        for (; i < n; i++)
        {
            float x = src[i];
            float sig = x >= 0f ? 1f / (1f + MathF.Exp(-x)) : MathF.Exp(x) / (1f + MathF.Exp(x));
            dst[i] = x * sig;
        }
    }

    public static void Gelu(ReadOnlySpan<float> src, Span<float> dst, bool approximate = false)
    {
        const float invSqrt2 = 0.7071067811865475f;
        const float sqrt2OverPi = 0.7978845608028654f;
        int n = dst.Length;
        int i = 0;

        if (Avx512F.IsSupported && n >= 16)
        {
            var half = Vector512.Create(0.5f);
            var one = Vector512.Create(1.0f);
            var negTwo = Vector512.Create(-2.0f);
            var signMask = Vector512.Create(-0.0f);
            var absMask = Vector512.Create(0x7FFF_FFFFu).AsSingle();

            if (approximate)
            {
                var kSqrt = Vector512.Create(sqrt2OverPi);
                var kCube = Vector512.Create(0.044715f);
                fixed (float* pS = src, pD = dst)
                {
                    for (; i <= n - 16; i += 16)
                    {
                        var x = Avx512F.LoadVector512(pS + i);
                        var x2 = Avx512F.Multiply(x, x);
                        var inner = Avx512F.Multiply(kSqrt, Avx512F.FusedMultiplyAdd(kCube, Avx512F.Multiply(x2, x), x));
                        var ax = Vector512.BitwiseAnd(inner, absMask);
                        var sgn = Vector512.BitwiseAnd(inner, signMask);
                        var em2 = FastExp512(Avx512F.Multiply(ax, negTwo));
                        var th = Vector512.BitwiseOr(Avx512F.Divide(Avx512F.Subtract(one, em2), Avx512F.Add(one, em2)), sgn);
                        Avx512F.Store(pD + i, Avx512F.Multiply(Avx512F.Multiply(half, x), Avx512F.Add(one, th)));
                    }
                }
            }
            else
            {
                // Vectorized Abramowitz & Stegun Erf on AVX-512
                var vInvSqrt2 = Vector512.Create(invSqrt2);
                var vp = Vector512.Create(0.3275911f);
                var va1 = Vector512.Create(0.254829592f);
                var va2 = Vector512.Create(-0.284496736f);
                var va3 = Vector512.Create(1.421413741f);
                var va4 = Vector512.Create(-1.453152027f);
                var va5 = Vector512.Create(1.061405429f);
                fixed (float* pS = src, pD = dst)
                {
                    for (; i <= n - 16; i += 16)
                    {
                        var x = Avx512F.LoadVector512(pS + i);
                        var z = Avx512F.Multiply(x, vInvSqrt2);
                        var az = Vector512.BitwiseAnd(z, absMask);
                        var sgn = Vector512.BitwiseAnd(z, signMask);
                        var t = Avx512F.Divide(one, Avx512F.FusedMultiplyAdd(vp, az, one));
                        var poly = Avx512F.FusedMultiplyAdd(va5, t, va4);
                        poly = Avx512F.FusedMultiplyAdd(poly, t, va3);
                        poly = Avx512F.FusedMultiplyAdd(poly, t, va2);
                        poly = Avx512F.FusedMultiplyAdd(poly, t, va1);
                        poly = Avx512F.Multiply(poly, t);
                        var negAz2 = Vector512.Xor(Avx512F.Multiply(az, az), signMask);
                        var y = Avx512F.Subtract(one, Avx512F.Multiply(poly, FastExp512(negAz2)));
                        var erf = Vector512.BitwiseOr(y, sgn);
                        Avx512F.Store(pD + i, Avx512F.Multiply(Avx512F.Multiply(half, x), Avx512F.Add(one, erf)));
                    }
                }
            }
        }

        for (; i < n; i++)
        {
            float x = src[i];
            if (approximate)
            {
                dst[i] = 0.5f * x * (1f + MathF.Tanh(sqrt2OverPi * (x + 0.044715f * x * x * x)));
            }
            else
            {
                dst[i] = 0.5f * x * (1f + Erf(x * invSqrt2));
            }
        }
    }

    public static void HardSwish(ReadOnlySpan<float> src, Span<float> dst)
    {
        int n = dst.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            var zero = Vector512<float>.Zero;
            var one = Vector512.Create(1.0f);
            var inv6 = Vector512.Create(1.0f / 6.0f);
            var half = Vector512.Create(0.5f);
            fixed (float* pS = src, pD = dst)
            {
                for (; i <= n - 16; i += 16)
                {
                    var x = Avx512F.LoadVector512(pS + i);
                    var hs = Avx512F.Min(one, Avx512F.Max(zero, Avx512F.FusedMultiplyAdd(x, inv6, half)));
                    Avx512F.Store(pD + i, Avx512F.Multiply(x, hs));
                }
            }
        }
        for (; i < n; i++)
        {
            float x = src[i];
            float hs = MathF.Max(0f, MathF.Min(1f, x / 6f + 0.5f));
            dst[i] = x * hs;
        }
    }

    public static void ApplyActivationInPlace(Span<float> data, FusedActivationKind act)
    {
        switch (act)
        {
            case FusedActivationKind.Relu: Relu(data, data); break;
            case FusedActivationKind.Relu6: Clip(data, data, 0f, 6f); break;
            case FusedActivationKind.Silu: Silu(data, data); break;
            case FusedActivationKind.Gelu: Gelu(data, data, false); break;
            case FusedActivationKind.Sigmoid: Sigmoid(data, data); break;
            case FusedActivationKind.Tanh: Tanh(data, data); break;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Erf(float x)
    {
        // Abramowitz & Stegun 7.1.26 max error ~1.5e-7
        float sign = x < 0f ? -1f : 1f;
        double ax = Math.Abs(x);
        const double p = 0.3275911;
        const double a1 = 0.254829592;
        const double a2 = -0.284496736;
        const double a3 = 1.421413741;
        const double a4 = -1.453152027;
        const double a5 = 1.061405429;
        double t = 1.0 / (1.0 + p * ax);
        double y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.Exp(-ax * ax);
        return (float)(sign * y);
    }

    public static void Transpose2D(ReadOnlySpan<float> src, int rows, int cols, Span<float> dst)
    {
        fixed (float* pS = src, pD = dst)
        {
            int r = 0;
            for (; r <= rows - 8; r += 8)
            {
                int c = 0;
                for (; c <= cols - 8; c += 8)
                {
                    for (int rr = 0; rr < 8; rr++)
                    {
                        float* sRow = pS + (r + rr) * cols + c;
                        pD[(c + 0) * rows + r + rr] = sRow[0];
                        pD[(c + 1) * rows + r + rr] = sRow[1];
                        pD[(c + 2) * rows + r + rr] = sRow[2];
                        pD[(c + 3) * rows + r + rr] = sRow[3];
                        pD[(c + 4) * rows + r + rr] = sRow[4];
                        pD[(c + 5) * rows + r + rr] = sRow[5];
                        pD[(c + 6) * rows + r + rr] = sRow[6];
                        pD[(c + 7) * rows + r + rr] = sRow[7];
                    }
                }
                for (; c < cols; c++)
                {
                    for (int rr = 0; rr < 8; rr++) pD[c * rows + r + rr] = pS[(r + rr) * cols + c];
                }
            }
            for (; r < rows; r++)
            {
                for (int c = 0; c < cols; c++) pD[c * rows + r] = pS[r * cols + c];
            }
        }
    }

    /// <summary>
    /// Cache-blocked SIMD SGEMM: C[M,N] = alpha * op(A) * op(B) + beta * C[M,N].
    /// Uses 4-row register blocking + AVX-512F / FMA / AVX2 / ARM64 AdvSimd and optional Parallel.For tiling.
    /// </summary>
    public static void Gemm(
        ReadOnlySpan<float> a, int aRows, int aCols, bool transA,
        ReadOnlySpan<float> b, int bRows, int bCols, bool transB,
        Span<float> c, float alpha = 1f, float beta = 0f, int maxThreads = 1)
    {
        int m = transA ? aCols : aRows;
        int k = transA ? aRows : aCols;
        int n = transB ? bRows : bCols;

        if (m == 0 || n == 0) return;

        if (beta == 0f)
        {
            c.Clear();
        }
        else if (beta != 1f)
        {
            ScaleInPlace(c, beta);
        }

        if (k == 0 || alpha == 0f) return;

        if (!transA && !transB)
        {
            fixed (float* pA = a, pB = b, pC = c)
            {
                GemmNNBlocked(pA, pB, pC, m, k, n, alpha, maxThreads);
            }
            return;
        }

        if (!transA && transB)
        {
            fixed (float* pA = a, pB = b, pC = c)
            {
                GemmNTBlocked(pA, pB, pC, m, k, n, alpha, maxThreads);
            }
            return;
        }

        if (transA && !transB)
        {
            // Transpose A into A^T [m, k] in pooled buffer and call GemmNNBlocked
            float[] rentedA = ArrayPool<float>.Shared.Rent(m * k);
            try
            {
                Transpose2D(a, aRows, aCols, rentedA.AsSpan(0, m * k));
                fixed (float* pA = rentedA, pB = b, pC = c)
                {
                    GemmNNBlocked(pA, pB, pC, m, k, n, alpha, maxThreads);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(rentedA);
            }
            return;
        }

        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                float sum = 0f;
                for (int kk = 0; kk < k; kk++)
                {
                    sum += a[kk * aCols + i] * b[j * bCols + kk];
                }
                c[i * n + j] += alpha * sum;
            }
        }
    }

    private static void ScaleInPlace(Span<float> c, float beta)
    {
        int i = 0;
        if (Avx512F.IsSupported && c.Length >= 16)
        {
            var vb = Vector512.Create(beta);
            fixed (float* pC = c)
            {
                for (; i <= c.Length - 16; i += 16)
                {
                    Avx512F.Store(pC + i, Avx512F.Multiply(Avx512F.LoadVector512(pC + i), vb));
                }
            }
        }
        int w = Vector<float>.Count;
        var vbVec = new Vector<float>(beta);
        for (; i <= c.Length - w; i += w)
        {
            (new Vector<float>(c.Slice(i, w)) * vbVec).CopyTo(c.Slice(i, w));
        }
        for (; i < c.Length; i++) c[i] *= beta;
    }

    private static void GemmNNBlocked(float* pA, float* pB, float* pC, int m, int k, int n, float alpha, int maxThreads)
    {
        const int MC = 64;
        const int KC = 256;
        const int NC = 128;

        long work = (long)m * k * n;
        if (maxThreads > 1 && m >= 32 && work >= 262_144L)
        {
            GemmNNBlockedParallel(pA, pB, pC, m, k, n, alpha, maxThreads, MC, KC, NC);
            return;
        }

        GemmNNBlockRange(pA, pB, pC, 0, m, k, n, alpha, KC, NC);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void GemmNNBlockedParallel(float* pA, float* pB, float* pC, int m, int k, int n, float alpha, int maxThreads, int mc, int kc, int nc)
    {
        int numRowBlocks = (m + mc - 1) / mc;
        Parallel.For(0, numRowBlocks, new ParallelOptions { MaxDegreeOfParallelism = maxThreads }, rb =>
        {
            int i0 = rb * mc;
            int iEnd = Math.Min(i0 + mc, m);
            GemmNNBlockRange(pA, pB, pC, i0, iEnd, k, n, alpha, kc, nc);
        });
    }

    private static void GemmNNBlockRange(float* pA, float* pB, float* pC, int iStart, int iEnd, int k, int n, float alpha, int kcStep, int ncStep)
    {
        for (int k0 = 0; k0 < k; k0 += kcStep)
        {
            int kEnd = Math.Min(k0 + kcStep, k);
            for (int j0 = 0; j0 < n; j0 += ncStep)
            {
                int jEnd = Math.Min(j0 + ncStep, n);
                int nc = jEnd - j0;

                int i = iStart;
                // 4-row micro-kernel keeps 4 rows of C in registers while streaming B[k0..kEnd, j0..jEnd]
                for (; i <= iEnd - 4; i += 4)
                {
                    float* a0 = pA + (i + 0) * k;
                    float* a1 = pA + (i + 1) * k;
                    float* a2 = pA + (i + 2) * k;
                    float* a3 = pA + (i + 3) * k;
                    float* c0 = pC + (i + 0) * n + j0;
                    float* c1 = pC + (i + 1) * n + j0;
                    float* c2 = pC + (i + 2) * n + j0;
                    float* c3 = pC + (i + 3) * n + j0;

                    if (Avx512F.IsSupported && nc >= 16)
                    {
                        int j = 0;
                        for (; j <= nc - 16; j += 16)
                        {
                            var vc0 = Avx512F.LoadVector512(c0 + j);
                            var vc1 = Avx512F.LoadVector512(c1 + j);
                            var vc2 = Avx512F.LoadVector512(c2 + j);
                            var vc3 = Avx512F.LoadVector512(c3 + j);
                            for (int kk = k0; kk < kEnd; kk++)
                            {
                                var vb = Avx512F.LoadVector512(pB + kk * n + j0 + j);
                                vc0 = Avx512F.FusedMultiplyAdd(Vector512.Create(a0[kk] * alpha), vb, vc0);
                                vc1 = Avx512F.FusedMultiplyAdd(Vector512.Create(a1[kk] * alpha), vb, vc1);
                                vc2 = Avx512F.FusedMultiplyAdd(Vector512.Create(a2[kk] * alpha), vb, vc2);
                                vc3 = Avx512F.FusedMultiplyAdd(Vector512.Create(a3[kk] * alpha), vb, vc3);
                            }
                            Avx512F.Store(c0 + j, vc0);
                            Avx512F.Store(c1 + j, vc1);
                            Avx512F.Store(c2 + j, vc2);
                            Avx512F.Store(c3 + j, vc3);
                        }
                        if (j < nc)
                        {
                            Gemm4RowScalarOrAvx2(a0, a1, a2, a3, pB, c0, c1, c2, c3, k0, kEnd, j0, j, nc, n, alpha);
                        }
                    }
                    else
                    {
                        Gemm4RowScalarOrAvx2(a0, a1, a2, a3, pB, c0, c1, c2, c3, k0, kEnd, j0, 0, nc, n, alpha);
                    }
                }

                for (; i < iEnd; i++)
                {
                    float* aRow = pA + i * k;
                    float* cRow = pC + i * n + j0;
                    int j = 0;
                    if (Avx512F.IsSupported && nc >= 16)
                    {
                        for (; j <= nc - 16; j += 16)
                        {
                            var vc = Avx512F.LoadVector512(cRow + j);
                            for (int kk = k0; kk < kEnd; kk++)
                            {
                                var va = Vector512.Create(aRow[kk] * alpha);
                                var vb = Avx512F.LoadVector512(pB + kk * n + j0 + j);
                                vc = Avx512F.FusedMultiplyAdd(va, vb, vc);
                            }
                            Avx512F.Store(cRow + j, vc);
                        }
                    }
                    if (Fma.IsSupported && nc - j >= 8)
                    {
                        for (; j <= nc - 8; j += 8)
                        {
                            var vc = Avx.LoadVector256(cRow + j);
                            for (int kk = k0; kk < kEnd; kk++)
                            {
                                var va = Vector256.Create(aRow[kk] * alpha);
                                var vb = Avx.LoadVector256(pB + kk * n + j0 + j);
                                vc = Fma.MultiplyAdd(va, vb, vc);
                            }
                            Avx.Store(cRow + j, vc);
                        }
                    }
                    for (; j < nc; j++)
                    {
                        float sum = cRow[j];
                        int bCol = j0 + j;
                        for (int kk = k0; kk < kEnd; kk++) sum += aRow[kk] * alpha * pB[kk * n + bCol];
                        cRow[j] = sum;
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Gemm4RowScalarOrAvx2(
        float* a0, float* a1, float* a2, float* a3,
        float* pB,
        float* c0, float* c1, float* c2, float* c3,
        int k0, int kEnd, int j0, int jStart, int nc, int n, float alpha)
    {
        int j = jStart;
        if (Fma.IsSupported && nc - j >= 8)
        {
            for (; j <= nc - 8; j += 8)
            {
                var vc0 = Avx.LoadVector256(c0 + j);
                var vc1 = Avx.LoadVector256(c1 + j);
                var vc2 = Avx.LoadVector256(c2 + j);
                var vc3 = Avx.LoadVector256(c3 + j);
                for (int kk = k0; kk < kEnd; kk++)
                {
                    var vb = Avx.LoadVector256(pB + kk * n + j0 + j);
                    vc0 = Fma.MultiplyAdd(Vector256.Create(a0[kk] * alpha), vb, vc0);
                    vc1 = Fma.MultiplyAdd(Vector256.Create(a1[kk] * alpha), vb, vc1);
                    vc2 = Fma.MultiplyAdd(Vector256.Create(a2[kk] * alpha), vb, vc2);
                    vc3 = Fma.MultiplyAdd(Vector256.Create(a3[kk] * alpha), vb, vc3);
                }
                Avx.Store(c0 + j, vc0);
                Avx.Store(c1 + j, vc1);
                Avx.Store(c2 + j, vc2);
                Avx.Store(c3 + j, vc3);
            }
        }
        else if (AdvSimd.Arm64.IsSupported && nc - j >= 4)
        {
            for (; j <= nc - 4; j += 4)
            {
                var vc0 = AdvSimd.LoadVector128(c0 + j);
                var vc1 = AdvSimd.LoadVector128(c1 + j);
                var vc2 = AdvSimd.LoadVector128(c2 + j);
                var vc3 = AdvSimd.LoadVector128(c3 + j);
                for (int kk = k0; kk < kEnd; kk++)
                {
                    var vb = AdvSimd.LoadVector128(pB + kk * n + j0 + j);
                    vc0 = AdvSimd.FusedMultiplyAdd(vc0, Vector128.Create(a0[kk] * alpha), vb);
                    vc1 = AdvSimd.FusedMultiplyAdd(vc1, Vector128.Create(a1[kk] * alpha), vb);
                    vc2 = AdvSimd.FusedMultiplyAdd(vc2, Vector128.Create(a2[kk] * alpha), vb);
                    vc3 = AdvSimd.FusedMultiplyAdd(vc3, Vector128.Create(a3[kk] * alpha), vb);
                }
                AdvSimd.Store(c0 + j, vc0);
                AdvSimd.Store(c1 + j, vc1);
                AdvSimd.Store(c2 + j, vc2);
                AdvSimd.Store(c3 + j, vc3);
            }
        }
        for (; j < nc; j++)
        {
            float s0 = c0[j], s1 = c1[j], s2 = c2[j], s3 = c3[j];
            int bCol = j0 + j;
            for (int kk = k0; kk < kEnd; kk++)
            {
                float bv = pB[kk * n + bCol] * alpha;
                s0 += a0[kk] * bv;
                s1 += a1[kk] * bv;
                s2 += a2[kk] * bv;
                s3 += a3[kk] * bv;
            }
            c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
        }
    }

    private static void GemmNTBlocked(float* pA, float* pB, float* pC, int m, int k, int n, float alpha, int maxThreads)
    {
        long work = (long)m * k * n;
        if (maxThreads > 1 && m >= 16 && work >= 262_144L)
        {
            GemmNTBlockedParallel(pA, pB, pC, m, k, n, alpha, maxThreads);
            return;
        }

        for (int i = 0; i < m; i++)
        {
            GemmNTRow(pA + i * k, pB, pC + i * n, k, n, alpha);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void GemmNTBlockedParallel(float* pA, float* pB, float* pC, int m, int k, int n, float alpha, int maxThreads)
    {
        Parallel.For(0, m, new ParallelOptions { MaxDegreeOfParallelism = maxThreads }, i =>
        {
            GemmNTRow(pA + i * k, pB, pC + i * n, k, n, alpha);
        });
    }

    private static void GemmNTRow(float* aRow, float* pB, float* cRow, int k, int n, float alpha)
    {
        int j = 0;
        for (; j <= n - 4; j += 4)
        {
            float* b0 = pB + (j + 0) * k;
            float* b1 = pB + (j + 1) * k;
            float* b2 = pB + (j + 2) * k;
            float* b3 = pB + (j + 3) * k;

            float d0 = 0f, d1 = 0f, d2 = 0f, d3 = 0f;
            int kk = 0;
            if (Avx512F.IsSupported && k >= 16)
            {
                var acc0 = Vector512<float>.Zero;
                var acc1 = Vector512<float>.Zero;
                var acc2 = Vector512<float>.Zero;
                var acc3 = Vector512<float>.Zero;
                for (; kk <= k - 16; kk += 16)
                {
                    var va = Avx512F.LoadVector512(aRow + kk);
                    acc0 = Avx512F.FusedMultiplyAdd(va, Avx512F.LoadVector512(b0 + kk), acc0);
                    acc1 = Avx512F.FusedMultiplyAdd(va, Avx512F.LoadVector512(b1 + kk), acc1);
                    acc2 = Avx512F.FusedMultiplyAdd(va, Avx512F.LoadVector512(b2 + kk), acc2);
                    acc3 = Avx512F.FusedMultiplyAdd(va, Avx512F.LoadVector512(b3 + kk), acc3);
                }
                d0 = Vector512.Sum(acc0);
                d1 = Vector512.Sum(acc1);
                d2 = Vector512.Sum(acc2);
                d3 = Vector512.Sum(acc3);
            }
            if (Fma.IsSupported && k - kk >= 8)
            {
                var acc0 = Vector256<float>.Zero;
                var acc1 = Vector256<float>.Zero;
                var acc2 = Vector256<float>.Zero;
                var acc3 = Vector256<float>.Zero;
                for (; kk <= k - 8; kk += 8)
                {
                    var va = Avx.LoadVector256(aRow + kk);
                    acc0 = Fma.MultiplyAdd(va, Avx.LoadVector256(b0 + kk), acc0);
                    acc1 = Fma.MultiplyAdd(va, Avx.LoadVector256(b1 + kk), acc1);
                    acc2 = Fma.MultiplyAdd(va, Avx.LoadVector256(b2 + kk), acc2);
                    acc3 = Fma.MultiplyAdd(va, Avx.LoadVector256(b3 + kk), acc3);
                }
                d0 += Vector256.Sum(acc0);
                d1 += Vector256.Sum(acc1);
                d2 += Vector256.Sum(acc2);
                d3 += Vector256.Sum(acc3);
            }
            for (; kk < k; kk++)
            {
                float av = aRow[kk];
                d0 += av * b0[kk];
                d1 += av * b1[kk];
                d2 += av * b2[kk];
                d3 += av * b3[kk];
            }
            cRow[j + 0] += alpha * d0;
            cRow[j + 1] += alpha * d1;
            cRow[j + 2] += alpha * d2;
            cRow[j + 3] += alpha * d3;
        }

        for (; j < n; j++)
        {
            float* bRow = pB + j * k;
            cRow[j] += alpha * DotProduct(new ReadOnlySpan<float>(aRow, k), new ReadOnlySpan<float>(bRow, k));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float DotProduct(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int n = a.Length;
        int i = 0;
        float sum = 0f;
        fixed (float* pA = a, pB = b)
        {
            if (Avx512F.IsSupported && n >= 16)
            {
                var vacc = Vector512<float>.Zero;
                for (; i <= n - 16; i += 16)
                {
                    vacc = Avx512F.FusedMultiplyAdd(Avx512F.LoadVector512(pA + i), Avx512F.LoadVector512(pB + i), vacc);
                }
                sum += Vector512.Sum(vacc);
            }
            if (Fma.IsSupported && n - i >= 8)
            {
                var vacc = Vector256<float>.Zero;
                for (; i <= n - 8; i += 8)
                {
                    vacc = Fma.MultiplyAdd(Avx.LoadVector256(pA + i), Avx.LoadVector256(pB + i), vacc);
                }
                sum += Vector256.Sum(vacc);
            }
            for (; i < n; i++) sum += pA[i] * pB[i];
        }
        return sum;
    }

    public static float Sum(ReadOnlySpan<float> src)
    {
        int i = 0;
        float sum = 0f;
        if (Avx512F.IsSupported && src.Length >= 16)
        {
            var vacc = Vector512<float>.Zero;
            fixed (float* pS = src)
            {
                for (; i <= src.Length - 16; i += 16) vacc = Avx512F.Add(vacc, Avx512F.LoadVector512(pS + i));
            }
            sum += Vector512.Sum(vacc);
        }
        int w = Vector<float>.Count;
        var vAcc = Vector<float>.Zero;
        for (; i <= src.Length - w; i += w)
        {
            vAcc += new Vector<float>(src.Slice(i, w));
        }
        sum += Vector.Sum(vAcc);
        for (; i < src.Length; i++) sum += src[i];
        return sum;
    }

    public static void ScaleAdd(Span<float> dst, ReadOnlySpan<float> src, float scale)
    {
        int i = 0;
        if (Avx512F.IsSupported && dst.Length >= 16)
        {
            var vs512 = Vector512.Create(scale);
            fixed (float* pD = dst, pS = src)
            {
                for (; i <= dst.Length - 16; i += 16)
                {
                    Avx512F.Store(pD + i, Avx512F.FusedMultiplyAdd(Avx512F.LoadVector512(pS + i), vs512, Avx512F.LoadVector512(pD + i)));
                }
            }
        }
        int w = Vector<float>.Count;
        var vs = new Vector<float>(scale);
        for (; i <= dst.Length - w; i += w)
        {
            var vd = new Vector<float>(dst.Slice(i, w));
            var vx = new Vector<float>(src.Slice(i, w));
            (vd + vx * vs).CopyTo(dst.Slice(i, w));
        }
        for (; i < dst.Length; i++) dst[i] += src[i] * scale;
    }
}
