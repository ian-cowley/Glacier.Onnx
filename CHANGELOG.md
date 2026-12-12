# Changelog

All notable changes to `Glacier.Onnx` appear in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-12

### Added
- **Zero-Dependency Protobuf & ONNX Codec:** Added `ProtobufReader`, `ProtobufWriter`, `OnnxParser`, `OnnxWriter`, `OnnxModel`, `OnnxGraph`, `OnnxNode`, `OnnxTensor`, and `OnnxAttribute` with full Float16, BFloat16, and INT8/UINT8 support.
- **Zero-Dependency FlatBuffers & TFLite Runtime:** Added `FlatBuffersReader`, `FlatBuffersWriter`, `TfLiteParser`, `TfLiteWriter`, `TfLiteModel`, and `TfLiteQuantParams` with `"TFL3"` file identifier support.
- **TensorFlow, Keras, and Safetensors Ingestion:** Added `TfGraphDefParser`, `TfGraphDefWriter`, `SafetensorsFile`, `Hdf5Reader`, and `KerasModelLoader` for `.pb`, `.keras` ZIP, `.h5`, and `.safetensors` models.
- **Unified IR & Model Converter:** Added `GlacierGraph`, `GlacierGraphManifest`, and `ModelConverter` to convert `.onnx`, `.tflite`, `.pb`, and `.keras` models into `GlacierGraph` and `.safetensors` packages.
- **INT8/UINT8 Affine Quantized Runtime:** Added `QuantizedKernels` supporting per-tensor and per-channel `QuantizeLinear`, `DequantizeLinear`, `QLinearMatMul`, `QLinearConv`, `QLinearAdd`, `QRelu`, `QRelu6`, `QLeakyRelu`, `QSigmoid`, `QTanh`, `QSoftmax`, `QMaxPool`, and `QAveragePool`.
- **SIMD-Accelerated `GraphSession` Engine:** Added Kahn topological sorting, `ShapeInferenceEngine`, `ConstantFoldingPass`, liveness `BufferPlanner`/`BufferPool`, pluggable `IGraphBackend`, and 40+ SIMD-accelerated operators (`MatMul`, `Gemm`, `Conv`, `DepthwiseConv`, `ConvTranspose`, `MaxPool`, `AveragePool`, `GlobalAveragePool`, `BatchNormalization`, `LayerNormalization`, `LSTM`, `GRU`, `Resize`, and activations).
- **CLI Tool (`glacier-convert`):** Added `Glacier.Onnx.Cli` with `convert`, `inspect`, `validate`, and `bench` commands.
- **Tests & Benchmarks:** Added 29 xUnit tests in `Glacier.Onnx.Tests` and a BenchmarkDotNet suite in `Glacier.Onnx.Benchmarks`.
