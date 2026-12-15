using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Configs;
using BenchmarkDotNet.Jobs;
using BenchmarkDotNet.Running;
using Glacier.Onnx.Ir;
using Glacier.Onnx.Onnx;
using Glacier.Onnx.Runtime;
using Glacier.Onnx.Runtime.Operators;
using Glacier.Onnx.TfLite;

var config = ManualConfig.Create(DefaultConfig.Instance)
    .AddJob(Job.ShortRun.WithArguments([new MsBuildArgument("/p:NuGetAudit=false")]));
BenchmarkSwitcher.FromAssembly(typeof(OnnxRuntimeBenchmarks).Assembly).Run(args, config);

[MemoryDiagnoser]
public class OnnxRuntimeBenchmarks
{
    private byte[] _onnxMlpBytes = [];
    private GraphSession _mlpSession = null!;
    private GraphSession _convSession = null!;
    private GraphSession _tfliteQuantConvSession = null!;
    private GraphSession _fp32ConvOnlySession = null!;

    private Dictionary<string, RuntimeTensor> _mlpInput = null!;
    private Dictionary<string, RuntimeTensor> _convInput = null!;
    private Dictionary<string, RuntimeTensor> _tfliteQuantInput = null!;
    private Dictionary<string, RuntimeTensor> _fp32ConvOnlyInput = null!;

    private RuntimeTensor _qa = null!;
    private RuntimeTensor _qb = null!;
    private float[] _bScales = [];
    private long[] _bZps = [];
    private float[] _fa = [];
    private float[] _fb = [];
    private float[] _fc = [];
    private ExecutionWorkspace _mlpWs = null!;
    private ExecutionWorkspace _convWs = null!;
    private float[] _mlpInArr = [];
    private float[] _mlpOutArr = new float[10];
    private float[] _convInArr = [];
    private float[] _convOutArr = new float[10];
    private GraphSession _nbitsSession = null!;
    private ExecutionWorkspace _nbitsWs = null!;
    private float[] _nbitsInArr = [];
    private float[] _nbitsOutArr = new float[512];
    private GraphSession _gqaSession = null!;
    private ExecutionWorkspace _gqaWs = null!;
    private NamedTensorView[] _gqaInViews = [];
    private NamedTensorView[] _gqaOutViews = [];

    [GlobalSetup]
    public void Setup()
    {
        var rng = new Random(42);

        // 1. ONNX 3-layer MLP [1, 64] -> [1, 128] -> [1, 64] -> [1, 10]
        var onnx = new OnnxModel { IrVersion = 9 };
        onnx.OpsetImports.Add(new OnnxOperatorSetId { Version = 18 });
        onnx.Graph.Name = "bench_mlp";
        onnx.Graph.Inputs.Add(OnnxValueInfo.CreateTensor("x", OnnxDataType.Float, 1, 64));
        onnx.Graph.Outputs.Add(OnnxValueInfo.CreateTensor("y", OnnxDataType.Float, 1, 10));
        onnx.Graph.Initializers.Add(OnnxTensor.FromFloats("w1", RandomFloats(rng, 64 * 128), 64, 128));
        onnx.Graph.Initializers.Add(OnnxTensor.FromFloats("b1", RandomFloats(rng, 128), 128));
        onnx.Graph.Initializers.Add(OnnxTensor.FromFloats("w2", RandomFloats(rng, 128 * 64), 128, 64));
        onnx.Graph.Initializers.Add(OnnxTensor.FromFloats("b2", RandomFloats(rng, 64), 64));
        onnx.Graph.Initializers.Add(OnnxTensor.FromFloats("w3", RandomFloats(rng, 64 * 10), 64, 10));
        onnx.Graph.Initializers.Add(OnnxTensor.FromFloats("b3", RandomFloats(rng, 10), 10));

        onnx.Graph.Nodes.AddRange([
            MakeOnnxNode("fc1", "Gemm", ["x", "w1", "b1"], ["h1"]),
            MakeOnnxNode("r1", "Relu", ["h1"], ["a1"]),
            MakeOnnxNode("fc2", "Gemm", ["a1", "w2", "b2"], ["h2"]),
            MakeOnnxNode("r2", "Relu", ["h2"], ["a2"]),
            MakeOnnxNode("fc3", "Gemm", ["a2", "w3", "b3"], ["logits"]),
            MakeOnnxNode("sm", "Softmax", ["logits"], ["y"])
        ]);
        _onnxMlpBytes = OnnxWriter.Write(onnx);
        _mlpSession = GraphSession.Compile(ModelConverter.FromOnnx(OnnxParser.Parse(_onnxMlpBytes)));
        _mlpInput = new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats(RandomFloats(rng, 64), 1, 64) };

        // 2. Conv2D + BatchNorm + Relu + GlobalAvgPool + Gemm + Softmax [1, 3, 16, 16]
        var cg = new GlacierGraph { Name = "conv_cls" };
        cg.Inputs.Add(new GlacierValueInfo { Name = "img", DataType = GlacierDataType.Float32, Shape = [1, 3, 16, 16] });
        cg.Outputs.Add(new GlacierValueInfo { Name = "probs", DataType = GlacierDataType.Float32, Shape = [1, 10] });
        cg.Initializers["cw"] = GlacierTensor.FromFloats("cw", RandomFloats(rng, 16 * 3 * 3 * 3), 16, 3, 3, 3);
        cg.Initializers["cb"] = GlacierTensor.FromFloats("cb", RandomFloats(rng, 16), 16);
        cg.Initializers["bn_s"] = GlacierTensor.FromFloats("bn_s", Enumerable.Repeat(1f, 16).ToArray(), 16);
        cg.Initializers["bn_b"] = GlacierTensor.FromFloats("bn_b", new float[16], 16);
        cg.Initializers["bn_m"] = GlacierTensor.FromFloats("bn_m", new float[16], 16);
        cg.Initializers["bn_v"] = GlacierTensor.FromFloats("bn_v", Enumerable.Repeat(1f, 16).ToArray(), 16);
        cg.Initializers["fc_w"] = GlacierTensor.FromFloats("fc_w", RandomFloats(rng, 16 * 10), 16, 10);
        cg.Initializers["fc_b"] = GlacierTensor.FromFloats("fc_b", RandomFloats(rng, 10), 10);

        cg.Nodes.AddRange([
            MakeNode("conv", GlacierOpType.Conv, ["img", "cw", "cb"], ["c_out"], n => n.Attributes["auto_pad"] = GlacierAttribute.String("SAME_UPPER")),
            MakeNode("bn", GlacierOpType.BatchNormalization, ["c_out", "bn_s", "bn_b", "bn_m", "bn_v"], ["bn_out"]),
            MakeNode("relu", GlacierOpType.Relu, ["bn_out"], ["r_out"]),
            MakeNode("gap", GlacierOpType.GlobalAveragePool, ["r_out"], ["g_out"]),
            MakeNode("flat", GlacierOpType.Flatten, ["g_out"], ["f_out"]),
            MakeNode("fc", GlacierOpType.Gemm, ["f_out", "fc_w", "fc_b"], ["logits"]),
            MakeNode("sm", GlacierOpType.Softmax, ["logits"], ["probs"])
        ]);
        _convSession = GraphSession.Compile(cg);
        _convInput = new Dictionary<string, RuntimeTensor> { ["img"] = RuntimeTensor.FromFloats(RandomFloats(rng, 3 * 16 * 16), 1, 3, 16, 16) };

        // 3. INT8 QLinearMatMul vs FP32 Gemm (128 x 256 * 256 x 128)
        _fa = RandomFloats(rng, 128 * 256);
        _fb = RandomFloats(rng, 256 * 128);
        _fc = new float[128 * 128];
        _bScales = Enumerable.Repeat(0.01f, 128).ToArray();
        _bZps = new long[128];
        _qa = QuantizedKernels.QuantizeLinear(RuntimeTensor.FromFloats(_fa, 128, 256), [0.02f], [0L], -1, GlacierDataType.Int8);
        _qb = QuantizedKernels.QuantizeLinear(RuntimeTensor.FromFloats(_fb, 256, 128), _bScales, _bZps, 1, GlacierDataType.Int8);

        // 4. TFLite INT8 QLinearConv2D vs FP32 Conv (1x16x16x8 -> 16 filters 3x3)
        byte[] qwBytes = new byte[16 * 8 * 3 * 3];
        rng.NextBytes(qwBytes);
        byte[] qxBytes = new byte[1 * 8 * 16 * 16];
        rng.NextBytes(qxBytes);

        var tflite = new TfLiteModel { Version = 3 };
        tflite.OperatorCodes.Add(new TfLiteOperatorCode { BuiltinCode = TfLiteBuiltinOperator.Conv2D, Version = 3 });
        tflite.Buffers.Add(new TfLiteBuffer());
        tflite.Buffers.Add(new TfLiteBuffer { Data = qwBytes });
        var qIn = new TfLiteQuantParams(); qIn.Scale.Add(0.02f); qIn.ZeroPoint.Add(0L);
        var qW = new TfLiteQuantParams { QuantizedDimension = 0 };
        qW.Scale.AddRange(Enumerable.Repeat(0.01f, 16));
        qW.ZeroPoint.AddRange(new long[16]);
        var qOut = new TfLiteQuantParams(); qOut.Scale.Add(0.04f); qOut.ZeroPoint.Add(0L);

        var sg = new TfLiteSubGraph { Name = "qconv_bench" };
        sg.Tensors.AddRange([
            new TfLiteTensor { Name = "x", Type = TfLiteTensorType.Int8, BufferIndex = 0, Shape = { 1, 16, 16, 8 }, Quantization = qIn },
            new TfLiteTensor { Name = "w", Type = TfLiteTensorType.Int8, BufferIndex = 1, Shape = { 16, 3, 3, 8 }, Quantization = qW },
            new TfLiteTensor { Name = "y", Type = TfLiteTensorType.Int8, BufferIndex = 0, Shape = { 1, 14, 14, 16 }, Quantization = qOut }
        ]);
        sg.Inputs.Add(0);
        sg.Outputs.Add(2);
        var cop = new TfLiteOperator
        {
            OpcodeIndex = 0,
            BuiltinOptionsType = TfLiteBuiltinOptionsType.Conv2DOptions,
            BuiltinOptions = new TfLiteConv2DOptions { Padding = TfLitePadding.Valid, StrideH = 1, StrideW = 1 }
        };
        cop.Inputs.AddRange([0, 1]);
        cop.Outputs.Add(2);
        sg.Operators.Add(cop);
        tflite.SubGraphs.Add(sg);

        byte[] tfBytes = TfLiteWriter.Write(tflite);
        _tfliteQuantConvSession = GraphSession.Compile(ModelConverter.FromTfLite(TfLiteParser.Parse(tfBytes)));
        _tfliteQuantInput = new Dictionary<string, RuntimeTensor>
        {
            ["x"] = new RuntimeTensor(GlacierDataType.Int8, [1, 16, 16, 8])
            {
                ByteData = qxBytes,
                QuantScales = [0.02f],
                QuantZeroPoints = [0L]
            }
        };

        var fp32ConvG = new GlacierGraph { Name = "fp32_conv_only" };
        fp32ConvG.Inputs.Add(new GlacierValueInfo { Name = "x", DataType = GlacierDataType.Float32, Shape = [1, 8, 16, 16] });
        fp32ConvG.Outputs.Add(new GlacierValueInfo { Name = "y", DataType = GlacierDataType.Float32 });
        fp32ConvG.Initializers["w"] = GlacierTensor.FromFloats("w", RandomFloats(rng, 16 * 8 * 3 * 3), 16, 8, 3, 3);
        fp32ConvG.Nodes.Add(MakeNode("conv", GlacierOpType.Conv, ["x", "w"], ["y"]));
        _fp32ConvOnlySession = GraphSession.Compile(fp32ConvG);
        _fp32ConvOnlyInput = new Dictionary<string, RuntimeTensor>
        {
            ["x"] = RuntimeTensor.FromFloats(RandomFloats(rng, 8 * 16 * 16), 1, 8, 16, 16)
        };

        // 5. Zero-Alloc Workspace paths + INT4 MatMulNBits + GQA Attention
        _mlpWs = _mlpSession.CreateWorkspace();
        _convWs = _convSession.CreateWorkspace();
        _mlpInArr = RandomFloats(rng, 64);
        _convInArr = RandomFloats(rng, 3 * 16 * 16);

        _nbitsInArr = RandomFloats(rng, 512);
        byte[] nbPacked = new byte[512 * 16 * 16];
        rng.NextBytes(nbPacked);
        var nbG = new GlacierGraph { Name = "bench_nbits" };
        nbG.Inputs.Add(new GlacierValueInfo { Name = "a", DataType = GlacierDataType.Float32, Shape = [1, 512] });
        nbG.Initializers["b"] = new GlacierTensor { Name = "b", DataType = GlacierDataType.UInt8, Shape = [512, 16, 16], RawData = nbPacked };
        nbG.Initializers["s"] = GlacierTensor.FromFloats("s", Enumerable.Repeat(0.02f, 512 * 16).ToArray(), 512, 16);
        nbG.Nodes.Add(MakeNode("nbits", GlacierOpType.MatMulNBits, ["a", "b", "s"], ["y"], n =>
        {
            n.Attributes["K"] = GlacierAttribute.Int(512);
            n.Attributes["N"] = GlacierAttribute.Int(512);
            n.Attributes["bits"] = GlacierAttribute.Int(4);
            n.Attributes["block_size"] = GlacierAttribute.Int(32);
        }));
        nbG.Outputs.Add(new GlacierValueInfo { Name = "y", DataType = GlacierDataType.Float32, Shape = [1, 512] });
        _nbitsSession = GraphSession.Compile(nbG);
        _nbitsWs = _nbitsSession.CreateWorkspace();

        var gqaG = new GlacierGraph { Name = "bench_gqa" };
        gqaG.Inputs.Add(new GlacierValueInfo { Name = "q", DataType = GlacierDataType.Float32, Shape = [1, 8, 64, 64] });
        gqaG.Inputs.Add(new GlacierValueInfo { Name = "k", DataType = GlacierDataType.Float32, Shape = [1, 2, 64, 64] });
        gqaG.Inputs.Add(new GlacierValueInfo { Name = "v", DataType = GlacierDataType.Float32, Shape = [1, 2, 64, 64] });
        gqaG.Nodes.Add(MakeNode("gqa", GlacierOpType.GroupQueryAttention, ["q", "k", "v"], ["o"], n =>
        {
            n.Attributes["q_num_heads"] = GlacierAttribute.Int(8);
            n.Attributes["kv_num_heads"] = GlacierAttribute.Int(2);
            n.Attributes["is_causal"] = GlacierAttribute.Int(1);
        }));
        gqaG.Outputs.Add(new GlacierValueInfo { Name = "o", DataType = GlacierDataType.Float32, Shape = [1, 8, 64, 64] });
        _gqaSession = GraphSession.Compile(gqaG);
        _gqaWs = _gqaSession.CreateWorkspace();
        float[] qArr = RandomFloats(rng, 8 * 64 * 64);
        float[] kArr = RandomFloats(rng, 2 * 64 * 64);
        float[] vArr = RandomFloats(rng, 2 * 64 * 64);
        float[] oArr = new float[8 * 64 * 64];
        _gqaInViews =
        [
            new NamedTensorView("q", RuntimeTensorView.FromFloats(qArr, new long[] { 1, 8, 64, 64 })),
            new NamedTensorView("k", RuntimeTensorView.FromFloats(kArr, new long[] { 1, 2, 64, 64 })),
            new NamedTensorView("v", RuntimeTensorView.FromFloats(vArr, new long[] { 1, 2, 64, 64 }))
        ];
        _gqaOutViews = [new NamedTensorView("o", RuntimeTensorView.FromFloats(oArr, new long[] { 1, 8, 64, 64 }))];
    }

    [Benchmark(Description = "ONNX Parse + Compile + Exec (3-layer MLP)")]
    public Dictionary<string, RuntimeTensor> OnnxParseAndExecute()
    {
        var model = OnnxParser.Parse(_onnxMlpBytes);
        var session = GraphSession.Compile(ModelConverter.FromOnnx(model));
        return session.Run(_mlpInput);
    }

    [Benchmark(Description = "GraphSession Exec (3-layer MLP 64-128-64-10)")]
    public Dictionary<string, RuntimeTensor> GraphSessionMlpExec()
        => _mlpSession.Run(_mlpInput);

    [Benchmark(Description = "GraphSession Exec (Conv2D+BN+Relu+GAP+FC 16x16)")]
    public Dictionary<string, RuntimeTensor> GraphSessionConv2DPipeline()
        => _convSession.Run(_convInput);

    [Benchmark(Description = "FP32 SIMD Gemm (128x256x128)")]
    public void Fp32SimdGemm()
        => SimdKernels.Gemm(_fa, 128, 256, false, _fb, 256, 128, false, _fc);

    [Benchmark(Description = "INT8 Per-Channel QLinearMatMul (128x256x128)")]
    public RuntimeTensor Int8QLinearMatMul()
        => QuantizedKernels.QLinearMatMul(_qa, 0.02f, 0, _qb, _bScales, _bZps, null, 0.04f, 0, GlacierDataType.Int8);

    [Benchmark(Description = "FP32 Conv2D (1x8x16x16 -> 16x3x3)")]
    public Dictionary<string, RuntimeTensor> Fp32Conv2D()
        => _fp32ConvOnlySession.Run(_fp32ConvOnlyInput);

    [Benchmark(Description = "TFLite INT8 Per-Channel QLinearConv2D (1x16x16x8)")]
    public Dictionary<string, RuntimeTensor> TfLiteInt8QLinearConv2D()
        => _tfliteQuantConvSession.Run(_tfliteQuantInput);

    [Benchmark(Description = "Zero-Alloc Workspace MLP (64-128-64-10)")]
    public void ZeroAllocWorkspaceMlp()
        => _mlpSession.Run(_mlpInArr.AsSpan(), _mlpOutArr.AsSpan(), _mlpWs);

    [Benchmark(Description = "Zero-Alloc Workspace Conv2D+BN+Relu+GAP+FC")]
    public void ZeroAllocWorkspaceConv2DPipeline()
        => _convSession.Run(_convInArr.AsSpan(), _convOutArr.AsSpan(), _convWs);

    [Benchmark(Description = "MatMulNBits INT4 Blockwise (1x512x512, bs=32)")]
    public void MatMulNBitsInt4Gemv()
        => _nbitsSession.Run(_nbitsInArr.AsSpan(), _nbitsOutArr.AsSpan(), _nbitsWs);

    [Benchmark(Description = "GQA Attention Tiled Online-Softmax (1x8x2x64x64)")]
    public void GqaAttentionTiled()
        => _gqaSession.Run(_gqaInViews, _gqaOutViews, _gqaWs);

    private static float[] RandomFloats(Random rng, int count)
    {
        float[] a = new float[count];
        for (int i = 0; i < count; i++) a[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return a;
    }

    private static OnnxNode MakeOnnxNode(string name, string op, string[] ins, string[] outs)
    {
        var n = new OnnxNode { Name = name, OpType = op };
        n.Inputs.AddRange(ins);
        n.Outputs.AddRange(outs);
        return n;
    }

    private static GlacierNode MakeNode(string name, GlacierOpType op, string[] ins, string[] outs, Action<GlacierNode>? cfg = null)
    {
        var n = new GlacierNode { Name = name, OpType = op };
        n.Inputs.AddRange(ins);
        n.Outputs.AddRange(outs);
        cfg?.Invoke(n);
        return n;
    }
}
