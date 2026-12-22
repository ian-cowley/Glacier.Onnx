# Glacier.Onnx Benchmarks (`v2.1.0`)

CPU micro-benchmarks run via [BenchmarkDotNet](https://benchmarkdotnet.org/) `v0.15.8` on `.NET 10` (`X64 RyuJIT x86-64-v4`, AVX-512F/BW/DQ/VL/VNNI), and Apple Silicon Metal 4 GPU subgraph kernels run in `Release` on physical Apple M6 hardware (`MTLGPUFamilyApple11`, `32 GiB` UMA, `macOS 27.3.0`).

## 1. CPU SIMD & Quantized Runtime (`ShortRun`, x86-64 AVX-512)

```text
BenchmarkDotNet v0.15.8, Windows 11 (10.0.26300.10253)
AMD Ryzen AI 9 HX 370 w/ Radeon 890M 2.00GHz, 1 CPU, 24 logical and 12 physical cores
.NET SDK 11.0.101
  [Host]   : .NET 10.0.16 (10.0.16, 10.0.1626.57010), X64 RyuJIT x86-64-v4
  ShortRun : .NET 10.0.16 (10.0.16, 10.0.1626.57010), X64 RyuJIT x86-64-v4
HardwareIntrinsics: AVX512 BITALG+VBMI2+VNNI+VPOPCNTDQ, AVX512 IFMA+VBMI, AVX512 F+BW+CD+DQ+VL, AVX2+BMI1+BMI2+F16C+FMA
```

| Benchmark | Mean Latency | Error | StdDev | Gen0 | Gen1 | Gen2 | Allocated |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ONNX Parse + Compile + Exec (3-layer MLP)` | `31.735 us` | `15.9158 us` | `0.8724 us` | `54.3213` | `16.2964` | `-` | `456,280 B` |
| `GraphSession Exec (3-layer MLP 64-128-64-10)` | `1.215 us` | `0.2386 us` | `0.0131 us` | `0.0572` | `-` | `-` | `488 B` |
| `Zero-Alloc Workspace MLP (64-128-64-10)` | `1.191 us` | `0.6665 us` | `0.0365 us` | `-` | `-` | `-` | **`0 B`** |
| `GraphSession Exec (Conv2D+BN+Relu+GAP+FC 16x16)` | `5.019 us` | `0.2936 us` | `0.0161 us` | `0.0610` | `-` | `-` | `544 B` |
| `Zero-Alloc Workspace Conv2D+BN+Relu+GAP+FC` | `5.914 us` | `1.7739 us` | `0.0972 us` | `-` | `-` | `-` | **`0 B`** |
| `FP32 SIMD Gemm (128x256x128)` | `96.252 us` | `6.1969 us` | `0.3397 us` | `-` | `-` | `-` | **`0 B`** |
| `INT8 Per-Channel QLinearMatMul (128x256x128)` | `63.007 us` | `67.3297 us` | `3.6906 us` | `1.9531` | `0.0610` | `-` | `16,696 B` |
| `FP32 Conv2D (1x8x16x16 -> 16x3x3)` | `10.416 us` | `7.7531 us` | `0.4250 us` | `1.5564` | `-` | `-` | `13,064 B` |
| `TFLite INT8 Per-Channel QLinearConv2D (1x16x16x8)` | `31.413 us` | `33.3938 us` | `1.8304 us` | `1.1597` | `-` | `-` | `9,882 B` |
| `MatMulNBits INT4 Blockwise (1x512x512, bs=32)` | `127.912 us` | `38.1458 us` | `2.0909 us` | `-` | `-` | `-` | `72 B` |
| `GQA Attention Tiled Online-Softmax (1x8x2x64x64)` | `365.628 us` | `72.3748 us` | `3.9671 us` | `47.3633` | `40.0391` | `39.5508` | `197,337 B` |

## 2. Apple Silicon M6 Metal 4 Subgraph Kernels (`MetalKernelExecutor`, `v2.1.0`)

Measured on Apple M6 Mac Mini (12-core Apple M6 ARM64, 12-core Metal 4 GPU `MTLGPUFamilyApple11`, `32 GiB` Unified Memory, `macOS 27.3.0`, `.NET 10.0.16` Arm64 Release) over zero-copy `MTLResourceStorageModeShared` buffers:

| Kernel | Shape | Warmup / Iters | Median | Mean | p95 | Throughput | Notes |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| `onnx_gemm` | `512x512x512` | 5 / 30 | `0.1979 ms` | `0.1980 ms` | `0.2031 ms` | **`1,356.42 GFLOPS`** | Warm `MetalKernelExecutor` (`simdgroup_matrix`) |
| `onnx_conv2d` | `N=1, C=64->64, 56x56, 3x3` | 5 / 30 | `0.3331 ms` | `0.3795 ms` | `0.4754 ms` | **`694.12 GFLOPS`** | Warm `MetalKernelExecutor` (tiled Conv2D) |
| `onnx_attention_sdpa` | `B=1, H=8, S=256, D=64` (causal) | 5 / 30 | `0.2716 ms` | `0.3170 ms` | `0.4020 ms` | **`494.27 GFLOPS`** | Warm `MetalKernelExecutor` |
| `onnx_rmsnorm` | `16x4096` | 5 / 40 | `0.1300 ms` | `0.1302 ms` | `0.1355 ms` | **`4.157 GB/s`** | Warm `MetalKernelExecutor` (`130.05 us`) |

## Reproducing Locally

```bash
dotnet run --project benchmarks/Glacier.Onnx.Benchmarks/Glacier.Onnx.Benchmarks.csproj -c Release -p:NuGetAudit=false -- --filter * --job short
```
