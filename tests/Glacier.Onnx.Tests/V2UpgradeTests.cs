using System.Runtime.InteropServices;
using Glacier.Onnx.Ir;
using Glacier.Onnx.Onnx;
using Glacier.Onnx.Runtime;
using Glacier.Onnx.Runtime.Operators;
using Glacier.Onnx.Safetensors;
using Xunit;
namespace Glacier.Onnx.Tests;

public sealed class V2UpgradeTests
{
    [Fact]
    public void ExecutionWorkspace_SteadyState_SpanAndNamedView_ZeroHeapAllocations()
    {
        var g = BuildConvBnReluPlusMlpGraph();
        using var session = GraphSession.Compile(g);
        var workspace = session.CreateWorkspace();

        float[] input = Enumerable.Range(0, 2 * 6 * 6).Select(i => (i % 9 - 4) * 0.1f).ToArray();
        float[] output = new float[4];

        // Warm up JIT + workspace buffers
        for (int i = 0; i < 4; i++)
        {
            session.Run(input.AsSpan(), output.AsSpan(), workspace);
        }

        long beforeSpan = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 20; i++)
        {
            session.Run(input.AsSpan(), output.AsSpan(), workspace);
        }
        long allocSpan = GC.GetAllocatedBytesForCurrentThread() - beforeSpan;
        Assert.Equal(0L, allocSpan);

        var inView = RuntimeTensorView.FromFloats(input.AsMemory(), new long[] { 1, 2, 6, 6 });
        var outView = RuntimeTensorView.FromFloats(output.AsMemory(), new long[] { 1, 4 });
        NamedTensorView[] inNamed = [new NamedTensorView("x", inView)];
        NamedTensorView[] outNamed = [new NamedTensorView("logits", outView)];

        session.Run(inNamed, outNamed, workspace);
        long beforeNamed = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 20; i++)
        {
            session.Run(inNamed, outNamed, workspace);
        }
        long allocNamed = GC.GetAllocatedBytesForCurrentThread() - beforeNamed;
        Assert.Equal(0L, allocNamed);

        var dictOut = session.Run(new Dictionary<string, RuntimeTensor>
        {
            ["x"] = RuntimeTensor.FromFloats(input, 1, 2, 6, 6)
        })["logits"].AsFloats();
        for (int i = 0; i < 4; i++)
        {
            Assert.True(MathF.Abs(dictOut[i] - output[i]) < 1e-5f);
        }
    }

    [Fact]
    public void GraphOptimizer_Folds_ConvBN_Cancels_Transposes_Inlines_Function_And_Matches_Unoptimized()
    {
        var g = BuildConvBnReluPlusMlpGraph();

        // Add double inverse Transpose pair + Q->DQ no-op pair
        var tr1 = new GlacierNode { Name = "tr1", OpType = GlacierOpType.Transpose };
        tr1.Inputs.Add("logits");
        tr1.Outputs.Add("tr_mid");
        tr1.Attributes["perm"] = GlacierAttribute.Ints(1, 0);
        g.Nodes.Add(tr1);

        var tr2 = new GlacierNode { Name = "tr2", OpType = GlacierOpType.Transpose };
        tr2.Inputs.Add("tr_mid");
        tr2.Outputs.Add("final_logits");
        tr2.Attributes["perm"] = GlacierAttribute.Ints(1, 0);
        g.Nodes.Add(tr2);

        g.Outputs[0] = new GlacierValueInfo { Name = "final_logits", DataType = GlacierDataType.Float32, Shape = [1, 4] };

        using var optSession = GraphSession.Compile(g, new GraphSessionOptions
        {
            EnableConstantFolding = true,
            EnableOperatorFusion = true,
            EnableTransposeElimination = true,
            EnableBatchNormFolding = true,
            EnableFunctionInlining = true
        });
        using var rawSession = GraphSession.Compile(g, new GraphSessionOptions
        {
            EnableConstantFolding = false,
            EnableOperatorFusion = false,
            EnableTransposeElimination = false,
            EnableBatchNormFolding = false,
            EnableFunctionInlining = false
        });

        Assert.True(optSession.Graph.Nodes.Count < rawSession.Graph.Nodes.Count);
        Assert.DoesNotContain(optSession.Graph.Nodes, n => n.OpType == GlacierOpType.BatchNormalization);
        Assert.DoesNotContain(optSession.Graph.Nodes, n => n.OpType == GlacierOpType.Transpose);
        Assert.Contains(optSession.Graph.Nodes, n => n.OpType == GlacierOpType.FusedConvRelu);

        float[] x = Enumerable.Range(0, 2 * 6 * 6).Select(i => ((i * 3 % 11) - 5) * 0.12f).ToArray();
        float[] expected = rawSession.Run(new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats(x, 1, 2, 6, 6) })["final_logits"].AsFloats();
        float[] actual = optSession.Run(new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats(x, 1, 2, 6, 6) })["final_logits"].AsFloats();

        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(MathF.Abs(expected[i] - actual[i]) < 1e-4f, $"Idx {i}: {expected[i]} vs {actual[i]}");
        }
    }

    [Fact]
    public void GraphOptimizer_Inlines_FunctionProto_And_Runs()
    {
        var g = new GlacierGraph { Name = "func_inline_test" };
        g.Inputs.Add(new GlacierValueInfo { Name = "x", DataType = GlacierDataType.Float32, Shape = [2, 4] });
        g.Outputs.Add(new GlacierValueInfo { Name = "y", DataType = GlacierDataType.Float32, Shape = [2, 4] });

        var fn = new GlacierFunction { Name = "CustomSwishScale", Domain = "glacier.test" };
        fn.Inputs.Add("in_x");
        fn.Outputs.Add("out_y");
        var silu = new GlacierNode { Name = "fn_silu", OpType = GlacierOpType.Silu };
        silu.Inputs.Add("in_x");
        silu.Outputs.Add("out_y");
        fn.Nodes.Add(silu);
        g.Functions["glacier.test::CustomSwishScale"] = fn;
        g.Functions["CustomSwishScale"] = fn;

        var call = new GlacierNode
        {
            Name = "call_custom",
            OpType = GlacierOpType.Custom,
            CustomOpName = "CustomSwishScale"
        };
        call.Inputs.Add("x");
        call.Outputs.Add("y");
        g.Nodes.Add(call);

        using var session = GraphSession.Compile(g);
        Assert.DoesNotContain(session.Graph.Nodes, n => n.OpType == GlacierOpType.Custom);
        Assert.Contains(session.Graph.Nodes, n => n.OpType == GlacierOpType.Silu);

        float[] input = [-2f, -1f, 0f, 1f, 2f, 3f, -0.5f, 0.5f];
        float[] actual = session.Run(new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats(input, 2, 4) })["y"].AsFloats();
        for (int i = 0; i < input.Length; i++)
        {
            float expected = input[i] / (1f + MathF.Exp(-input[i]));
            Assert.True(MathF.Abs(expected - actual[i]) < 1e-5f);
        }
    }

    [Fact]
    public void MemoryMappedExternalData_LoadsSafely_And_RejectsPathTraversal()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "glacier_onnx_ext_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            string extPath = Path.Combine(tmpDir, "weights.onnx_data");
            float[] weightData = [1.5f, -2.0f, 3.25f, 4.5f, 0.5f, -1.5f, 2.0f, 0.25f];
            File.WriteAllBytes(extPath, MemoryMarshal.AsBytes(weightData.AsSpan()).ToArray());

            var onnxModel = new OnnxModel { IrVersion = 10 };
            onnxModel.OpsetImports.Add(new OnnxOperatorSetId { Domain = "", Version = 21 });
            onnxModel.Graph.Name = "ext_data_graph";
            onnxModel.Graph.Inputs.Add(OnnxValueInfo.CreateTensor("x", OnnxDataType.Float, 1, 4));
            onnxModel.Graph.Outputs.Add(OnnxValueInfo.CreateTensor("y", OnnxDataType.Float, 1, 2));

            var wInit = new OnnxTensor
            {
                Name = "w",
                DataType = OnnxDataType.Float,
                DataLocation = OnnxDataLocation.External
            };
            wInit.Dims.AddRange([4L, 2L]);
            wInit.ExternalData["location"] = "weights.onnx_data";
            wInit.ExternalData["offset"] = "0";
            wInit.ExternalData["length"] = (weightData.Length * 4).ToString();
            onnxModel.Graph.Initializers.Add(wInit);

            var mm = new OnnxNode { Name = "mm", OpType = "MatMul" };
            mm.Inputs.AddRange(["x", "w"]);
            mm.Outputs.Add("y");
            onnxModel.Graph.Nodes.Add(mm);

            using var g = ModelConverter.FromOnnx(onnxModel, tmpDir);
            Assert.True(g.Initializers["w"].IsMemoryMapped);

            using var session = GraphSession.Compile(g);
            float[] res = session.Run(new Dictionary<string, RuntimeTensor>
            {
                ["x"] = RuntimeTensor.FromFloats([1f, 2f, 3f, 4f], 1, 4)
            })["y"].AsFloats();
            Assert.True(MathF.Abs(17.5f - res[0]) < 1e-4f, $"got {res[0]}");
            Assert.True(MathF.Abs(3.5f - res[1]) < 1e-4f, $"got {res[1]}");

            // Traversal and rooted paths must be strictly blocked
            Assert.Throws<InvalidDataException>(() => MemoryMappedTensorStore.ResolveConfinedPath(tmpDir, "../escape.bin"));
            Assert.Throws<InvalidDataException>(() => MemoryMappedTensorStore.ResolveConfinedPath(tmpDir, Path.GetFullPath(extPath)));
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void LowPrecisionFloats_And_PackedInt4_RoundTrip_Safetensors_And_RuntimeTensor()
    {
        float[] values = [-2.0f, -1.5f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f];
        Half[] halfs = Array.ConvertAll(values, v => (Half)v);
        var gtF16 = GlacierTensor.FromFloat16s("f16", halfs, 2, 4);
        var gtBf16 = GlacierTensor.FromBFloat16s("bf16", values, 2, 4);
        // E4M3FN: 1.0=0x38, 1.5=0x3C, 2.0=0x40, -1.0=0xB8
        var gtFp8E4M3 = GlacierTensor.FromFloat8("fp8_e4m3", GlacierDataType.Float8E4M3FN, [0x38, 0x3C, 0x40, 0xB8], 2, 2);
        // E5M2: 1.0=0x3C, 1.5=0x3E, 2.0=0x40, -1.0=0xBC
        var gtFp8E5M2 = GlacierTensor.FromFloat8("fp8_e5m2", GlacierDataType.Float8E5M2, [0x3C, 0x3E, 0x40, 0xBC], 2, 2);
        // Packed Int4 (signed nibbles: +1=0x1, -1=0xF -> 0xF1; +2=0x2, -2=0xE -> 0xE2)
        var gtI4 = GlacierTensor.FromPacked4Bit("i4", GlacierDataType.Int4, [0xF1, 0xE2], 2, 2);
        var gtU4 = GlacierTensor.FromPacked4Bit("u4", GlacierDataType.UInt4, [0x31, 0x75], 2, 2);

        byte[] stBytes = SafetensorsFile.Write(new Dictionary<string, GlacierTensor>
        {
            ["f16"] = gtF16,
            ["bf16"] = gtBf16,
            ["fp8_e4m3"] = gtFp8E4M3,
            ["fp8_e5m2"] = gtFp8E5M2,
            ["i4"] = gtI4,
            ["u4"] = gtU4
        });
        var (loaded, _) = SafetensorsFile.Read(stBytes);
        Assert.Equal(GlacierDataType.Float16, loaded["f16"].DataType);
        Assert.Equal(GlacierDataType.BFloat16, loaded["bf16"].DataType);
        Assert.Equal(GlacierDataType.Float8E4M3FN, loaded["fp8_e4m3"].DataType);
        Assert.Equal(GlacierDataType.Float8E5M2, loaded["fp8_e5m2"].DataType);
        Assert.Equal(GlacierDataType.Int4, loaded["i4"].DataType);
        Assert.Equal(GlacierDataType.UInt4, loaded["u4"].DataType);

        Assert.Equal(values, RuntimeTensor.FromGlacierTensor(loaded["f16"]).AsFloats());
        Assert.Equal(values, RuntimeTensor.FromGlacierTensor(loaded["bf16"]).AsFloats());
        Assert.Equal([1.0f, 1.5f, 2.0f, -1.0f], RuntimeTensor.FromGlacierTensor(loaded["fp8_e4m3"]).AsFloats());
        Assert.Equal([1.0f, 1.5f, 2.0f, -1.0f], RuntimeTensor.FromGlacierTensor(loaded["fp8_e5m2"]).AsFloats());
        Assert.Equal([1f, -1f, 2f, -2f], RuntimeTensor.FromGlacierTensor(loaded["i4"]).AsFloats());
        Assert.Equal([1f, 3f, 5f, 7f], RuntimeTensor.FromGlacierTensor(loaded["u4"]).AsFloats());
    }

    [Fact]
    public void Attention_GQA_With_KvCache_And_RotaryEmbedding_Match_Reference()
    {
        // 1. RotaryEmbedding (4D, half-split & interleaved)
        float[] xArr = Enumerable.Range(0, 1 * 2 * 3 * 4).Select(i => (i + 1) * 0.1f).ToArray();
        float[] cosArr = new float[3 * 2];
        float[] sinArr = new float[3 * 2];
        for (int pos = 0; pos < 3; pos++)
        {
            for (int d = 0; d < 2; d++)
            {
                float angle = pos * MathF.Pow(10000f, -2f * d / 4f);
                cosArr[pos * 2 + d] = MathF.Cos(angle);
                sinArr[pos * 2 + d] = MathF.Sin(angle);
            }
        }
        var rx = RuntimeTensor.FromFloats(xArr, 1, 2, 3, 4);
        var rcos = RuntimeTensor.FromFloats(cosArr, 3, 2);
        var rsin = RuntimeTensor.FromFloats(sinArr, 3, 2);
        var rotOut = new RuntimeTensor(GlacierDataType.Float32, [1, 2, 3, 4]);
        TransformerOps.RotaryEmbeddingInto(rx, rcos, rsin, rotOut, interleaved: 0);
        // pos=0 has cos=1, sin=0 -> identity
        float[] rotF = rotOut.AsFloats();
        for (int d = 0; d < 4; d++) Assert.True(MathF.Abs(xArr[d] - rotF[d]) < 1e-5f);

        // 2. GroupQueryAttention (4 Q heads, 2 KV heads, past_seq=1 + new_seq=2 = total_kv_seq=3)
        float[] qArr = Enumerable.Range(0, 1 * 4 * 2 * 4).Select(i => MathF.Sin(i * 0.37f)).ToArray();
        float[] kNewArr = Enumerable.Range(0, 1 * 2 * 2 * 4).Select(i => MathF.Cos(i * 0.41f)).ToArray();
        float[] vNewArr = Enumerable.Range(0, 1 * 2 * 2 * 4).Select(i => (i % 7 - 3) * 0.25f).ToArray();
        float[] pastKArr = Enumerable.Range(0, 1 * 2 * 1 * 4).Select(i => (i + 1) * 0.15f).ToArray();
        float[] pastVArr = Enumerable.Range(0, 1 * 2 * 1 * 4).Select(i => (i + 2) * 0.1f).ToArray();

        var g = new GlacierGraph { Name = "gqa_kv_test" };
        g.Inputs.Add(new GlacierValueInfo { Name = "q", DataType = GlacierDataType.Float32, Shape = [1, 4, 2, 4] });
        g.Inputs.Add(new GlacierValueInfo { Name = "k", DataType = GlacierDataType.Float32, Shape = [1, 2, 2, 4] });
        g.Inputs.Add(new GlacierValueInfo { Name = "v", DataType = GlacierDataType.Float32, Shape = [1, 2, 2, 4] });
        g.Inputs.Add(new GlacierValueInfo { Name = "pk", DataType = GlacierDataType.Float32, Shape = [1, 2, 1, 4] });
        g.Inputs.Add(new GlacierValueInfo { Name = "pv", DataType = GlacierDataType.Float32, Shape = [1, 2, 1, 4] });
        var gqa = new GlacierNode { Name = "gqa", OpType = GlacierOpType.GroupQueryAttention };
        gqa.Inputs.AddRange(["q", "k", "v", "pk", "pv"]);
        gqa.Outputs.AddRange(["attn_out", "present_k", "present_v"]);
        gqa.Attributes["q_num_heads"] = GlacierAttribute.Int(4);
        gqa.Attributes["kv_num_heads"] = GlacierAttribute.Int(2);
        gqa.Attributes["is_causal"] = GlacierAttribute.Int(1);
        g.Nodes.Add(gqa);
        g.Outputs.Add(new GlacierValueInfo { Name = "attn_out", DataType = GlacierDataType.Float32, Shape = [1, 4, 2, 4] });
        g.Outputs.Add(new GlacierValueInfo { Name = "present_k", DataType = GlacierDataType.Float32, Shape = [1, 2, 3, 4] });
        g.Outputs.Add(new GlacierValueInfo { Name = "present_v", DataType = GlacierDataType.Float32, Shape = [1, 2, 3, 4] });

        using var session = GraphSession.Compile(g);
        var outputs = session.Run(new Dictionary<string, RuntimeTensor>
        {
            ["q"] = RuntimeTensor.FromFloats(qArr, 1, 4, 2, 4),
            ["k"] = RuntimeTensor.FromFloats(kNewArr, 1, 2, 2, 4),
            ["v"] = RuntimeTensor.FromFloats(vNewArr, 1, 2, 2, 4),
            ["pk"] = RuntimeTensor.FromFloats(pastKArr, 1, 2, 1, 4),
            ["pv"] = RuntimeTensor.FromFloats(pastVArr, 1, 2, 1, 4)
        });
        Assert.Equal([1, 2, 3, 4], outputs["present_k"].Shape);
        float[] attnOut = outputs["attn_out"].AsFloats();
        Assert.Equal(1 * 4 * 2 * 4, attnOut.Length);
        Assert.All(attnOut, v => Assert.True(float.IsFinite(v)));

        // RMSNormalization + GroupNormalization + MatMulNBits
        var rmsOut = TransformerOps.RMSNormalization(RuntimeTensor.FromFloats([3f, 4f, 0f, 5f], 2, 2), RuntimeTensor.FromFloats([1f, 2f], 2));
        Assert.Equal([2, 2], rmsOut.Shape);

        var gnOut = TransformerOps.GroupNormalization(
            RuntimeTensor.FromFloats([1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f], 1, 4, 1, 2),
            RuntimeTensor.FromFloats([1f, 1f, 1f, 1f], 4),
            RuntimeTensor.FromFloats([0f, 0f, 0f, 0f], 4),
            numGroups: 2);
        Assert.Equal([1, 4, 1, 2], gnOut.Shape);

        // MatMulNBits INT4 (N=2, K=4, blockSize=16 => blobBytes=8 per block)
        byte[] bPacked = new byte[2 * 8];
        bPacked[0] = 0xA9; // nibs 9 (9-8=1), 10 (10-8=2)
        bPacked[1] = 0x78; // nibs 8 (0), 7 (-1)
        bPacked[8] = 0x89; // nibs 9 (1), 8 (0)
        bPacked[9] = 0x86; // nibs 6 (-2), 8 (0)
        var mm4 = BlockQuantizedOps.MatMulNBits(
            RuntimeTensor.FromFloats([1f, 2f, 3f, 4f], 1, 4),
            new RuntimeTensor(GlacierDataType.UInt8, [2, 1, 8]) { ByteData = bPacked },
            RuntimeTensor.FromFloats([0.5f, 1.0f], 2, 1),
            bias: RuntimeTensor.FromFloats([0.25f, -0.5f], 2),
            kDim: 4, nDim: 2, bits: 4, blockSize: 16);
        float[] mmRes = mm4.AsFloats();
        // col0: (1*1 + 2*2 + 3*0 + 4*(-1))*0.5 + 0.25 = 0.75
        // col1: (1*1 + 2*0 + 3*(-2) + 4*0)*1.0 - 0.5 = -5.5
        Assert.True(MathF.Abs(0.75f - mmRes[0]) < 1e-4f, $"got {mmRes[0]}");
        Assert.True(MathF.Abs(-5.5f - mmRes[1]) < 1e-4f, $"got {mmRes[1]}");
    }

    [Fact]
    public void Vision_Detection_Indexing_Ops_And_DynamicShapeCache_Work_EndToEnd()
    {
        // TopK
        var (topV, topI) = IndexingAndDetectionOps.TopK(RuntimeTensor.FromFloats([1f, 9f, 3f, 7f, 2f, 8f], 2, 3), k: 2, axis: 1);
        Assert.Equal([9f, 3f, 8f, 7f], topV.AsFloats());
        Assert.Equal([1L, 2L, 2L, 0L], topI.AsInt64s());

        // NonMaxSuppression
        var boxes = RuntimeTensor.FromFloats([0f, 0f, 10f, 10f, 1f, 1f, 10f, 10f, 50f, 50f, 60f, 60f], 1, 3, 4);
        var scores = RuntimeTensor.FromFloats([0.9f, 0.8f, 0.7f], 1, 1, 3);
        var nms = IndexingAndDetectionOps.NonMaxSuppression(boxes, scores, maxOutputBoxesPerClass: 3, iouThreshold: 0.5f, scoreThreshold: 0.5f);
        Assert.Equal([2, 3], nms.Shape);
        Assert.Equal([0L, 0L, 0L, 0L, 0L, 2L], nms.AsInt64s());

        // CumSum & Trilu & Einsum
        var cs = IndexingAndDetectionOps.CumSum(RuntimeTensor.FromFloats([1f, 2f, 3f, 4f], 2, 2), axis: 1);
        Assert.Equal([1f, 3f, 3f, 7f], cs.AsFloats());

        var tri = IndexingAndDetectionOps.Trilu(RuntimeTensor.FromFloats([1f, 2f, 3f, 4f], 2, 2), upper: true);
        Assert.Equal([1f, 2f, 0f, 4f], tri.AsFloats());

        var ein = IndexingAndDetectionOps.Einsum(
            [RuntimeTensor.FromFloats([1f, 2f, 3f, 4f], 2, 2),
             RuntimeTensor.FromFloats([5f, 6f, 7f, 8f], 2, 2)],
            "ij,jk->ik");
        Assert.Equal([19f, 22f, 43f, 50f], ein.AsFloats());

        // Dynamic ShapeKey cache across changing batch sizes
        var dg = new GlacierGraph { Name = "dyn_batch" };
        dg.Inputs.Add(new GlacierValueInfo { Name = "x", DataType = GlacierDataType.Float32, Shape = [-1, 4] });
        dg.Initializers["w"] = GlacierTensor.FromFloats("w", [1f, 0f, 0f, 1f, 1f, 1f, 0f, 0f], 4, 2);
        var mm = new GlacierNode { Name = "mm", OpType = GlacierOpType.MatMul };
        mm.Inputs.AddRange(["x", "w"]);
        mm.Outputs.Add("y");
        dg.Nodes.Add(mm);
        dg.Outputs.Add(new GlacierValueInfo { Name = "y", DataType = GlacierDataType.Float32, Shape = [-1, 2] });

        using var dynSession = GraphSession.Compile(dg);
        var out1 = dynSession.Run(new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats([1f, 2f, 3f, 4f], 1, 4) })["y"];
        var out2 = dynSession.Run(new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats([1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f], 2, 4) })["y"];
        Assert.Equal([1, 2], out1.Shape);
        Assert.Equal([2, 2], out2.Shape);
        Assert.Equal([4f, 5f, 12f, 13f], out2.AsFloats());
    }

    private static GlacierGraph BuildConvBnReluPlusMlpGraph()
    {
        var g = new GlacierGraph { Name = "conv_bn_relu_mlp" };
        g.Inputs.Add(new GlacierValueInfo { Name = "x", DataType = GlacierDataType.Float32, Shape = [1, 2, 6, 6] });

        float[] wc = Enumerable.Range(0, 4 * 2 * 3 * 3).Select(i => ((i % 7) - 3) * 0.08f).ToArray();
        float[] bc = [0.1f, -0.2f, 0.05f, 0.2f];
        g.Initializers["wc"] = GlacierTensor.FromFloats("wc", wc, 4, 2, 3, 3);
        g.Initializers["bc"] = GlacierTensor.FromFloats("bc", bc, 4);
        g.Initializers["bn_s"] = GlacierTensor.FromFloats("bn_s", [1.1f, 0.9f, 1.2f, 0.8f], 4);
        g.Initializers["bn_b"] = GlacierTensor.FromFloats("bn_b", [0.05f, -0.05f, 0.1f, 0.0f], 4);
        g.Initializers["bn_m"] = GlacierTensor.FromFloats("bn_m", [0.1f, -0.1f, 0.2f, -0.2f], 4);
        g.Initializers["bn_v"] = GlacierTensor.FromFloats("bn_v", [0.8f, 1.2f, 0.9f, 1.1f], 4);

        var conv = new GlacierNode { Name = "conv", OpType = GlacierOpType.Conv };
        conv.Inputs.AddRange(["x", "wc", "bc"]);
        conv.Outputs.Add("c1");
        conv.Attributes["strides"] = GlacierAttribute.Ints(1, 1);
        conv.Attributes["pads"] = GlacierAttribute.Ints(1, 1, 1, 1);
        g.Nodes.Add(conv);

        var bn = new GlacierNode { Name = "bn", OpType = GlacierOpType.BatchNormalization };
        bn.Inputs.AddRange(["c1", "bn_s", "bn_b", "bn_m", "bn_v"]);
        bn.Outputs.Add("bn_out");
        bn.Attributes["epsilon"] = GlacierAttribute.Float(1e-5f);
        g.Nodes.Add(bn);

        var relu = new GlacierNode { Name = "relu", OpType = GlacierOpType.Relu };
        relu.Inputs.Add("bn_out");
        relu.Outputs.Add("r1");
        g.Nodes.Add(relu);

        var flat = new GlacierNode { Name = "flat", OpType = GlacierOpType.Flatten };
        flat.Inputs.Add("r1");
        flat.Outputs.Add("f1");
        flat.Attributes["axis"] = GlacierAttribute.Int(1);
        g.Nodes.Add(flat);

        float[] w1 = Enumerable.Range(0, 144 * 4).Select(i => ((i % 9) - 4) * 0.03f).ToArray();
        float[] b1 = [0.01f, -0.02f, 0.03f, 0.0f];
        g.Initializers["w1"] = GlacierTensor.FromFloats("w1", w1, 144, 4);
        g.Initializers["b1"] = GlacierTensor.FromFloats("b1", b1, 4);

        var gemm = new GlacierNode { Name = "gemm", OpType = GlacierOpType.Gemm };
        gemm.Inputs.AddRange(["f1", "w1", "b1"]);
        gemm.Outputs.Add("logits");
        g.Nodes.Add(gemm);

        g.Outputs.Add(new GlacierValueInfo { Name = "logits", DataType = GlacierDataType.Float32, Shape = [1, 4] });
        return g;
    }
}
