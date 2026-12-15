#include <hip/hip_runtime.h>
#include <math.h>

__device__ __forceinline__ float apply_act(float v, int act) {
    if (act == 1) return v > 0.0f ? v : 0.0f; // Relu
    if (act == 2) return fminf(6.0f, fmaxf(0.0f, v)); // Relu6
    if (act == 3) return v / (1.0f + expf(-v)); // Silu
    if (act == 4) return 0.5f * v * (1.0f + erff(v * 0.7071067811865475f)); // Gelu
    if (act == 5) return 1.0f / (1.0f + expf(-v)); // Sigmoid
    if (act == 6) return tanhf(v); // Tanh
    return v;
}

extern "C" __global__ void onnx_elem_binary(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int n,
    int bLen,
    int op)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n) return;
    float av = a[idx];
    float bv = bLen == 1 ? b[0] : b[idx % bLen];
    if (op == 0) c[idx] = av + bv;
    else if (op == 1) c[idx] = av - bv;
    else if (op == 2) c[idx] = av * bv;
    else c[idx] = av / bv;
}

extern "C" __global__ void onnx_elem_unary(
    const float* __restrict__ x,
    float* __restrict__ y,
    int n,
    int act,
    float alpha)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n) return;
    float v = x[idx];
    if (act == 7) {
        y[idx] = v >= 0.0f ? v : v * alpha;
        return;
    }
    y[idx] = apply_act(v, act);
}

extern "C" __global__ void onnx_gemm(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ bias,
    float* __restrict__ c,
    int m, int k, int n,
    int transA, int transB,
    float alpha, float beta,
    int biasLen, int act)
{
    __shared__ float tileA[16][16];
    __shared__ float tileB[16][16];

    int row = (int)(blockIdx.y * 16 + threadIdx.y);
    int col = (int)(blockIdx.x * 16 + threadIdx.x);

    float acc = 0.0f;
    int tiles = (k + 15) / 16;
    for (int t = 0; t < tiles; t++) {
        int aCol = t * 16 + (int)threadIdx.x;
        int bRow = t * 16 + (int)threadIdx.y;

        if (row < m && aCol < k) {
            tileA[threadIdx.y][threadIdx.x] = transA ? a[aCol * m + row] : a[row * k + aCol];
        } else {
            tileA[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (bRow < k && col < n) {
            tileB[threadIdx.y][threadIdx.x] = transB ? b[col * k + bRow] : b[bRow * n + col];
        } else {
            tileB[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();

        for (int kk = 0; kk < 16; kk++) {
            acc = fmaf(tileA[threadIdx.y][kk], tileB[kk][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        float val = alpha * acc;
        if (biasLen > 0) {
            float bv = (biasLen == n) ? bias[col] : (biasLen == 1 ? bias[0] : bias[row * n + col]);
            val += beta * bv;
        }
        c[row * n + col] = apply_act(val, act);
    }
}

extern "C" __global__ void onnx_conv2d(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int batch, int inC, int inH, int inW,
    int outC, int kH, int kW,
    int outH, int outW,
    int sH, int sW, int pT, int pL, int dH, int dW,
    int groups, int hasBias, int act)
{
    int ow = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int oh = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int nc = (int)blockIdx.z;
    if (ow >= outW || oh >= outH) return;

    int oc = nc % outC;
    int ni = nc / outC;
    if (ni >= batch) return;

    int outCPerG = outC / groups;
    int inCPerG = inC / groups;
    int g = oc / outCPerG;
    int inCStart = g * inCPerG;

    float sum = hasBias ? bias[oc] : 0.0f;
    for (int ic = 0; ic < inCPerG; ic++) {
        int cIdx = inCStart + ic;
        for (int kh = 0; kh < kH; kh++) {
            int ih = oh * sH - pT + kh * dH;
            if ((unsigned int)ih >= (unsigned int)inH) continue;
            for (int kw = 0; kw < kW; kw++) {
                int iw = ow * sW - pL + kw * dW;
                if ((unsigned int)iw < (unsigned int)inW) {
                    float xv = x[((ni * inC + cIdx) * inH + ih) * inW + iw];
                    float wv = w[((oc * inCPerG + ic) * kH + kh) * kW + kw];
                    sum = fmaf(xv, wv, sum);
                }
            }
        }
    }
    y[((ni * outC + oc) * outH + oh) * outW + ow] = apply_act(sum, act);
}

extern "C" __global__ void onnx_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    float* __restrict__ y,
    int outer,
    int normSize,
    int scaleLen,
    float eps)
{
    int row = (int)blockIdx.x;
    if (row >= outer) return;

    __shared__ float sdata[256];
    float localSum = 0.0f;
    int baseOff = row * normSize;
    for (int i = (int)threadIdx.x; i < normSize; i += (int)blockDim.x) {
        float v = x[baseOff + i];
        localSum = fmaf(v, v, localSum);
    }
    sdata[threadIdx.x] = localSum;
    __syncthreads();

    for (int s = (int)blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }

    float invRms = rsqrtf(sdata[0] / (float)normSize + eps);
    for (int i = (int)threadIdx.x; i < normSize; i += (int)blockDim.x) {
        float sc = scaleLen == 1 ? scale[0] : scale[i % scaleLen];
        y[baseOff + i] = x[baseOff + i] * invRms * sc;
    }
}

extern "C" __global__ void onnx_attention_sdpa(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int batch, int qHeads, int kvHeads, int qSeq, int kSeq, int headDim,
    float scale, int isCausal)
{
    int qs = (int)blockIdx.x;
    int bh = (int)blockIdx.y;
    int qh = bh % qHeads;
    int b = bh / qHeads;
    if (b >= batch || qs >= qSeq) return;

    int groupSize = qHeads / (kvHeads > 0 ? kvHeads : 1);
    int kvh = qh / (groupSize > 0 ? groupSize : 1);

    int qOff = ((b * qHeads + qh) * qSeq + qs) * headDim;
    int kvBase = (b * kvHeads + kvh) * kSeq * headDim;
    int outOff = qOff;

    int d = (int)threadIdx.x;
    float qVal = d < headDim ? q[qOff + d] : 0.0f;

    float rowMax = -INFINITY;
    float rowSum = 0.0f;
    float acc = 0.0f;

    __shared__ float sDot[256];
    int limit = isCausal ? (qs + 1 < kSeq ? qs + 1 : kSeq) : kSeq;

    for (int ks = 0; ks < limit; ks++) {
        int kOff = kvBase + ks * headDim;
        float partial = d < headDim ? (qVal * k[kOff + d]) : 0.0f;
        sDot[d] = partial;
        __syncthreads();

        for (int s = (int)blockDim.x / 2; s > 0; s >>= 1) {
            if (d < s) sDot[d] += sDot[d + s];
            __syncthreads();
        }

        float score = sDot[0] * scale;
        float newMax = fmaxf(rowMax, score);
        float alpha = isinf(rowMax) ? 0.0f : expf(rowMax - newMax);
        float p = expf(score - newMax);

        if (d < headDim) {
            acc = acc * alpha + p * v[kOff + d];
        }
        rowSum = rowSum * alpha + p;
        rowMax = newMax;
        __syncthreads();
    }

    if (d < headDim) {
        out[outOff + d] = rowSum > 0.0f ? acc / rowSum : 0.0f;
    }
}

extern "C" __global__ void onnx_matmul_4bit(
    const float* __restrict__ a,
    const unsigned char* __restrict__ bPacked,
    const float* __restrict__ scales,
    float* __restrict__ c,
    int m, int k, int n, int blockSize, int blocksPerCol, int blobBytes)
{
    int ni = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int mi = (int)blockIdx.y;
    if (ni >= n || mi >= m) return;

    int aBase = mi * k;
    int bColBase = ni * blocksPerCol * blobBytes;
    int sColBase = ni * blocksPerCol;

    float acc = 0.0f;
    for (int bi = 0; bi < blocksPerCol; bi++) {
        int kStart = bi * blockSize;
        int kEnd = kStart + blockSize;
        if (kEnd > k) kEnd = k;
        int kLen = kEnd - kStart;
        float sc = scales[sColBase + bi];
        int blobOff = bColBase + bi * blobBytes;

        float bDot = 0.0f;
        float aSum = 0.0f;
        int i = 0;
        for (; i + 1 < kLen; i += 2) {
            unsigned char packed = bPacked[blobOff + (i >> 1)];
            float q0 = (float)(packed & 0x0F);
            float q1 = (float)((packed >> 4) & 0x0F);
            float a0 = a[aBase + kStart + i];
            float a1 = a[aBase + kStart + i + 1];
            bDot = fmaf(q0, a0, bDot);
            bDot = fmaf(q1, a1, bDot);
            aSum += a0 + a1;
        }
        if (i < kLen) {
            unsigned char packed = bPacked[blobOff + (i >> 1)];
            float q0 = (float)(packed & 0x0F);
            float a0 = a[aBase + kStart + i];
            bDot = fmaf(q0, a0, bDot);
            aSum += a0;
        }
        acc += (bDot - 8.0f * aSum) * sc;
    }
    c[mi * n + ni] = acc;
}
