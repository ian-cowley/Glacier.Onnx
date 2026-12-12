# Glacier.Onnx Benchmarks

## 1. Test Environment

All numbers below come from a real `BenchmarkDotNet v0.15.8` `ShortRun` (`IterationCount=3`, `WarmupCount=3`) executed on the following hardware:

- **CPU:** AMD Ryzen AI 9 HX 370 w/ Radeon 890M 2.00 GHz (12 physical cores, 24 logical cores)
- **OS:** Windows 11 (10.0.26300.9974)
- **Runtime:** .NET 10.0.15 (X64 RyuJIT `x86-64-v4`, `AVX2`/`AVX-512`/`FMA`)
- **SDK:** .NET 11.0.100

## 2. Measured Results

| Benchmark | Mean | StdDev | Gen0 | Gen1 | Allocated |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ONNX Parse + Compile + Exec (3-layer MLP)` | 36.167 us | 1.122 us | 44.80 | 13.43 | 376,272 B |
| `GraphSession Exec (3-layer MLP 64-128-64-10)` | 2.314 us | 0.030 us | 0.58 | - | 4,824 B |
| `GraphSession Exec (Conv2D+BN+Relu+GAP+FC 16x16)` | 40.180 us | 1.838 us | 9.58 | 0.55 | 80,480 B |
| `FP32 SIMD Gemm (128x256x128)` | 356.987 us | 43.700 us | - | - | 0 B |
| `INT8 Per-Channel QLinearMatMul (128x256x128)` | 3,951.995 us | 276.543 us | - | - | 16,672 B |
| `FP32 Conv2D (1x8x16x16 -> 16x3x3)` | 56.566 us | 6.906 us | 8.30 | 0.37 | 69,936 B |
| `TFLite INT8 Per-Channel QLinearConv2D (1x16x16x8)` | 786.931 us | 9.197 us | 0.98 | - | 10,426 B |

## 3. Analysis

- **Zero-Allocation SIMD `Gemm`:** `SimdKernels.Gemm` allocates 0 bytes on `128x256 * 256x128` matrix multiplication and executes in 356.99 us.
- **Fast Precompiled `GraphSession`:** Running a 3-layer MLP takes 2.314 us per inference; parsing and compiling from raw `.onnx` bytes takes 36.17 us total.
- **Quantized Memory Efficiency:** `TFLite INT8 Per-Channel QLinearConv2D` allocates 10,426 B (6.7x less heap memory than FP32 `im2col` `Conv2D` at 69,936 B).
- **Scalar INT8 Baseline:** `QuantizedKernels` currently executes scalar `int32` inner loops for exact reference affine math, while `SimdKernels` vectorizes FP32 paths via `Vector<float>`.

## 4. Reproduce These Benchmarks

1. Open a terminal at the repository root.
2. Run the BenchmarkDotNet suite in `Release` mode:

```bash
dotnet run --project benchmarks/Glacier.Onnx.Benchmarks/Glacier.Onnx.Benchmarks.csproj -c Release -- --filter *
```
