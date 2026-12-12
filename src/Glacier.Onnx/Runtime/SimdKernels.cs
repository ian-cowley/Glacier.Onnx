using System.Numerics;
using System.Runtime.CompilerServices;

namespace Glacier.Onnx.Runtime;

/// <summary>
/// SIMD-accelerated float32 math kernels using portable hardware-accelerated <see cref="Vector{T}"/>.
/// </summary>
public static class SimdKernels
{
    public static void Add(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> dst)
    {
        int n = dst.Length;
        int w = Vector<float>.Count;
        int i = 0;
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
        int w = Vector<float>.Count;
        int i = 0;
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
        int w = Vector<float>.Count;
        int i = 0;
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
        int w = Vector<float>.Count;
        int i = 0;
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
        int w = Vector<float>.Count;
        var zero = Vector<float>.Zero;
        int i = 0;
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
        int w = Vector<float>.Count;
        var vmin = new Vector<float>(min);
        var vmax = new Vector<float>(max);
        int i = 0;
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
        int w = Vector<float>.Count;
        var zero = Vector<float>.Zero;
        var valpha = new Vector<float>(alpha);
        int i = 0;
        for (; i <= n - w; i += w)
        {
            var v = new Vector<float>(src.Slice(i, w));
            var pos = Vector.Max(v, zero);
            var neg = Vector.Min(v, zero) * valpha;
            (pos + neg).CopyTo(dst.Slice(i, w));
        }
        for (; i < n; i++) dst[i] = src[i] >= 0f ? src[i] : src[i] * alpha;
    }

    public static void Sigmoid(ReadOnlySpan<float> src, Span<float> dst)
    {
        for (int i = 0; i < dst.Length; i++)
        {
            float x = src[i];
            dst[i] = x >= 0f ? 1f / (1f + MathF.Exp(-x)) : MathF.Exp(x) / (1f + MathF.Exp(x));
        }
    }

    public static void Tanh(ReadOnlySpan<float> src, Span<float> dst)
    {
        for (int i = 0; i < dst.Length; i++) dst[i] = MathF.Tanh(src[i]);
    }

    public static void Silu(ReadOnlySpan<float> src, Span<float> dst)
    {
        for (int i = 0; i < dst.Length; i++)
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
        for (int i = 0; i < dst.Length; i++)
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
        for (int i = 0; i < dst.Length; i++)
        {
            float x = src[i];
            float hs = MathF.Max(0f, MathF.Min(1f, x / 6f + 0.5f));
            dst[i] = x * hs;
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

    /// <summary>
    /// Row-wise SIMD SGEMM: C[M,N] = alpha * op(A) * op(B) + beta * C[M,N].
    /// </summary>
    public static void Gemm(
        ReadOnlySpan<float> a, int aRows, int aCols, bool transA,
        ReadOnlySpan<float> b, int bRows, int bCols, bool transB,
        Span<float> c, float alpha = 1f, float beta = 0f)
    {
        int m = transA ? aCols : aRows;
        int k = transA ? aRows : aCols;
        int n = transB ? bRows : bCols;

        if (beta == 0f)
        {
            c.Clear();
        }
        else if (beta != 1f)
        {
            int w = Vector<float>.Count;
            var vb = new Vector<float>(beta);
            int idx = 0;
            for (; idx <= c.Length - w; idx += w)
            {
                (new Vector<float>(c.Slice(idx, w)) * vb).CopyTo(c.Slice(idx, w));
            }
            for (; idx < c.Length; idx++) c[idx] *= beta;
        }

        if (!transA && !transB)
        {
            int w = Vector<float>.Count;
            for (int i = 0; i < m; i++)
            {
                Span<float> cRow = c.Slice(i * n, n);
                ReadOnlySpan<float> aRow = a.Slice(i * k, k);
                for (int kk = 0; kk < k; kk++)
                {
                    float aik = alpha * aRow[kk];
                    if (aik == 0f) continue;
                    var vaik = new Vector<float>(aik);
                    ReadOnlySpan<float> bRow = b.Slice(kk * n, n);
                    int j = 0;
                    for (; j <= n - w; j += w)
                    {
                        var vc = new Vector<float>(cRow.Slice(j, w));
                        var vb = new Vector<float>(bRow.Slice(j, w));
                        (vc + vaik * vb).CopyTo(cRow.Slice(j, w));
                    }
                    for (; j < n; j++) cRow[j] += aik * bRow[j];
                }
            }
            return;
        }

        if (!transA && transB)
        {
            int w = Vector<float>.Count;
            for (int i = 0; i < m; i++)
            {
                ReadOnlySpan<float> aRow = a.Slice(i * k, k);
                for (int j = 0; j < n; j++)
                {
                    ReadOnlySpan<float> bRow = b.Slice(j * k, k);
                    var vacc = Vector<float>.Zero;
                    int kk = 0;
                    for (; kk <= k - w; kk += w)
                    {
                        vacc += new Vector<float>(aRow.Slice(kk, w)) * new Vector<float>(bRow.Slice(kk, w));
                    }
                    float sum = Vector.Sum(vacc);
                    for (; kk < k; kk++) sum += aRow[kk] * bRow[kk];
                    c[i * n + j] += alpha * sum;
                }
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
                    float av = transA ? a[kk * aCols + i] : a[i * aCols + kk];
                    float bv = transB ? b[j * bCols + kk] : b[kk * bCols + j];
                    sum += av * bv;
                }
                c[i * n + j] += alpha * sum;
            }
        }
    }

    public static float Sum(ReadOnlySpan<float> src)
    {
        int w = Vector<float>.Count;
        var vacc = Vector<float>.Zero;
        int i = 0;
        for (; i <= src.Length - w; i += w)
        {
            vacc += new Vector<float>(src.Slice(i, w));
        }
        float sum = Vector.Sum(vacc);
        for (; i < src.Length; i++) sum += src[i];
        return sum;
    }

    public static void ScaleAdd(Span<float> dst, ReadOnlySpan<float> src, float scale)
    {
        int w = Vector<float>.Count;
        var vs = new Vector<float>(scale);
        int i = 0;
        for (; i <= dst.Length - w; i += w)
        {
            var vd = new Vector<float>(dst.Slice(i, w));
            var vx = new Vector<float>(src.Slice(i, w));
            (vd + vx * vs).CopyTo(dst.Slice(i, w));
        }
        for (; i < dst.Length; i++) dst[i] += src[i] * scale;
    }
}
