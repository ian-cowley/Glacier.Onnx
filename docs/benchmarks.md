# Glacier.Onnx Benchmarks

## 1. Test Environment

All measurements below come from `BenchmarkDotNet v0.15.8` `ShortRun` (`IterationCount=3`, `WarmupCount=3`) on this hardware:

- **CPU:** AMD Ryzen AI 9 HX 370 w/ Radeon 890M 2.00 GHz (12 physical cores, 24 logical cores)
- **OS:** Windows 11 (10.0.26300.9974)
- **Runtime:** .NET 10.0.15 (X64 RyuJIT `x86-64-v4`, `AVX2`/`AVX-VNNI`/`AVX-512`/`FMA`)
- **SDK:** .NET 11.0.100

## 2. Measured Results (`v1.1.0-preview.1`)

| Benchmark | Mean | StdDev | Gen0 | Gen1 | Allocated |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ONNX Parse + Compile + Exec (3-layer MLP)` | 30.413 us | 2.024 us | 44.80 | 13.43 | 376,272 B |
| `GraphSession Exec (3-layer MLP 64-128-64-10)` | 1.687 us | 0.005 us | 0.58 | 0.00 | 4,824 B |
| `GraphSession Exec (Conv2D+BN+Relu+GAP+FC 16x16)` | 23.725 us | 0.330 us | 9.58 | 0.55 | 80,480 B |
| `FP32 SIMD Gemm (128x256x128)` | 246.298 us | 0.726 us | - | - | 0 B |
| `INT8 Per-Channel QLinearMatMul (128x256x128)` | 54.740 us | 0.099 us | 1.95 | 0.06 | 16,672 B |
| `FP32 Conv2D (1x8x16x16 -> 16x3x3)` | 30.247 us | 0.185 us | 8.33 | 0.37 | 69,936 B |
| `TFLite INT8 Per-Channel QLinearConv2D (1x16x16x8)` | 29.983 us | 0.089 us | 1.25 | 0.03 | 10,697 B |

## 3. Quantized SIMD Before vs. After (`v1.0.0` Scalar vs. `v1.1.0-preview.1` AVX-VNNI)

| Benchmark | `v1.0.0` (Scalar) | `v1.1.0-preview.1` (SIMD) | Speedup | Target Status |
| :--- | ---: | ---: | ---: | :--- |
| `INT8 Per-Channel QLinearMatMul (128x256x128)` | 3,951.995 us | 54.740 us | **72.2x** | **Met** (4.5x faster than 246.30 us FP32 Gemm; < 357 us target) |
| `TFLite INT8 Per-Channel QLinearConv2D (1x16x16x8)` | 786.931 us | 29.983 us | **26.2x** | **Met** (faster than 30.25 us FP32 Conv2D; < 57 us target) |

## 4. Analysis

- **K-Contiguous Packing & AVX-VNNI:** `QuantizedKernels` packs B K-contiguous, factors zero points out of the inner loop, and runs `AvxVnni.MultiplyWideningAndAdd` (`vpdpbusd`).
- **Conv2D `im2col` + Transpose Fast Path:** `QLinearConv2D` uses `ArrayPool<byte>` `im2col` over `QLinearMatMulPackedB`, and `Transpose` adds a specialized 4D `NHWC <-> NCHW` byte path.
- **Bit-Exact Requantization:** Vectorized `Avx.Multiply` + `Avx.Add` + `Avx.ConvertToVector256Int32` matches scalar `RequantizePrecomputed` across all 9 randomized odd-shape bit-exactness tests.
- **Memory Efficiency:** `TFLite INT8 Per-Channel QLinearConv2D` allocates 10,697 B (6.5x less heap memory than FP32 `im2col` `Conv2D` at 69,936 B).

## 5. Reproduce These Benchmarks

1. Open a terminal at the repository root.
2. Run the BenchmarkDotNet suite in `Release` mode:

```bash
dotnet run --project benchmarks/Glacier.Onnx.Benchmarks/Glacier.Onnx.Benchmarks.csproj -c Release -- --filter *
```
