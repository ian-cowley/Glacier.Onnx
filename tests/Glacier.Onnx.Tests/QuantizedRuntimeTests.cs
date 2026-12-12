using System.Runtime.InteropServices;
using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime;
using Glacier.Onnx.TfLite;
using Xunit;

namespace Glacier.Onnx.Tests;

public class QuantizedRuntimeTests
{
    [Fact]
    public void QuantizeAndDequantize_PerTensorAndPerChannel_AreAccurate()
    {
        // Per-tensor INT8
        float[] input = [-1.0f, -0.25f, 0.0f, 0.5f, 1.25f, 2.0f];
        var rt = RuntimeTensor.FromFloats(input, 2, 3);
        var q = QuantizedKernels.QuantizeLinear(rt, [0.02f], [10L], -1, GlacierDataType.Int8);
        var dq = QuantizedKernels.DequantizeLinear(q, [0.02f], [10L], -1);

        for (int i = 0; i < input.Length; i++)
        {
            Assert.InRange(MathF.Abs(dq.FloatData[i] - input[i]), 0f, 0.02f);
        }

        // Per-channel UINT8 along axis 0 (2 channels with distinct scales/zero points)
        float[] scales = [0.01f, 0.05f];
        long[] zps = [128L, 100L];
        var qCh = QuantizedKernels.QuantizeLinear(rt, scales, zps, 0, GlacierDataType.UInt8);
        var dqCh = QuantizedKernels.DequantizeLinear(qCh, scales, zps, 0);

        for (int i = 0; i < 3; i++)
        {
            Assert.InRange(MathF.Abs(dqCh.FloatData[i] - input[i]), 0f, 0.01f);
        }
        for (int i = 3; i < 6; i++)
        {
            Assert.InRange(MathF.Abs(dqCh.FloatData[i] - input[i]), 0f, 0.05f);
        }
    }

    [Fact]
    public void QLinearMatMul_PerChannelINT8_MatchesFloatReference()
    {
        // A: [2, 3], B: [3, 2]
        float[] aF = [0.5f, -1.0f, 0.25f, 1.2f, 0.4f, -0.8f];
        float[] bF = [0.3f, -0.6f, 0.9f, 0.2f, -0.4f, 0.8f];
        float[] biasF = [0.1f, -0.2f];

        float aScale = 0.02f; long aZp = 0;
        float[] bScales = [0.01f, 0.02f]; // per-channel along output col N=2
        long[] bZps = [0L, 5L];
        float yScale = 0.02f; long yZp = -3;

        var qa = QuantizedKernels.QuantizeLinear(RuntimeTensor.FromFloats(aF, 2, 3), [aScale], [aZp], -1, GlacierDataType.Int8);
        var qb = QuantizedKernels.QuantizeLinear(RuntimeTensor.FromFloats(bF, 3, 2), bScales, bZps, 1, GlacierDataType.Int8);
        var qy = QuantizedKernels.QLinearMatMul(qa, aScale, aZp, qb, bScales, bZps, RuntimeTensor.FromFloats(biasF, 2), yScale, yZp, GlacierDataType.Int8);
        var dy = QuantizedKernels.DequantizeLinear(qy, [yScale], [yZp], -1);

        // FP32 reference
        float[] expected = new float[4];
        SimdKernels.Gemm(aF, 2, 3, false, bF, 3, 2, false, expected);
        expected[0] += biasF[0]; expected[1] += biasF[1];
        expected[2] += biasF[0]; expected[3] += biasF[1];

        for (int i = 0; i < 4; i++)
        {
            Assert.InRange(MathF.Abs(dy.FloatData[i] - expected[i]), 0f, 0.08f);
        }
    }

    [Fact]
    public void QLinearConv2D_PerChannelINT8_ViaTfLiteBinary_MatchesFloatReference()
    {
        // Build a real quantized INT8 TFLite Conv2D model with per-channel weight scales and int32 bias
        float[] xF = [
            1.0f, 0.5f, -0.5f,
            0.0f, 1.5f, 0.2f,
            -1.0f, 0.8f, 1.2f
        ]; // [1, 3, 3, 1] NHWC
        float[] wF = [
            0.5f, -0.25f, 0.75f, 1.0f,   // out channel 0: 2x2x1
            -0.5f, 0.5f, 0.25f, -0.75f   // out channel 1: 2x2x1
        ]; // [2, 2, 2, 1] OHWI
        float[] bF = [0.1f, -0.2f];

        float xScale = 0.02f; long xZp = -10;
        float[] wScales = [0.01f, 0.02f];
        long[] wZps = [0L, 0L];
        float yScale = 0.03f; long yZp = -5;

        var qx = QuantizedKernels.QuantizeLinear(RuntimeTensor.FromFloats(xF, 1, 3, 3, 1), [xScale], [xZp], -1, GlacierDataType.Int8);
        var qw = QuantizedKernels.QuantizeLinear(RuntimeTensor.FromFloats(wF, 2, 2, 2, 1), wScales, wZps, 0, GlacierDataType.Int8);

        int[] intBias =
        [
            (int)MathF.Round(bF[0] / (xScale * wScales[0])),
            (int)MathF.Round(bF[1] / (xScale * wScales[1]))
        ];

        var model = new TfLiteModel { Version = 3 };
        model.OperatorCodes.Add(new TfLiteOperatorCode { BuiltinCode = TfLiteBuiltinOperator.Conv2D, Version = 3 });
        model.Buffers.Add(new TfLiteBuffer());
        model.Buffers.Add(new TfLiteBuffer { Data = qw.ByteData });
        model.Buffers.Add(new TfLiteBuffer { Data = MemoryMarshal.AsBytes(intBias.AsSpan()).ToArray() });

        var qIn = new TfLiteQuantParams(); qIn.Scale.Add(xScale); qIn.ZeroPoint.Add(xZp);
        var qW = new TfLiteQuantParams { QuantizedDimension = 0 };
        qW.Scale.AddRange(wScales); qW.ZeroPoint.AddRange(wZps);
        var qB = new TfLiteQuantParams { QuantizedDimension = 0 };
        qB.Scale.AddRange([xScale * wScales[0], xScale * wScales[1]]); qB.ZeroPoint.AddRange([0L, 0L]);
        var qOut = new TfLiteQuantParams(); qOut.Scale.Add(yScale); qOut.ZeroPoint.Add(yZp);

        var sg = new TfLiteSubGraph { Name = "quant_conv" };
        sg.Tensors.AddRange([
            new TfLiteTensor { Name = "x", Type = TfLiteTensorType.Int8, BufferIndex = 0, Shape = { 1, 3, 3, 1 }, Quantization = qIn },
            new TfLiteTensor { Name = "w", Type = TfLiteTensorType.Int8, BufferIndex = 1, Shape = { 2, 2, 2, 1 }, Quantization = qW },
            new TfLiteTensor { Name = "b", Type = TfLiteTensorType.Int32, BufferIndex = 2, Shape = { 2 }, Quantization = qB },
            new TfLiteTensor { Name = "y", Type = TfLiteTensorType.Int8, BufferIndex = 0, Shape = { 1, 2, 2, 2 }, Quantization = qOut }
        ]);
        sg.Inputs.Add(0);
        sg.Outputs.Add(3);

        var op = new TfLiteOperator
        {
            OpcodeIndex = 0,
            BuiltinOptionsType = TfLiteBuiltinOptionsType.Conv2DOptions,
            BuiltinOptions = new TfLiteConv2DOptions { Padding = TfLitePadding.Valid, StrideH = 1, StrideW = 1 }
        };
        op.Inputs.AddRange([0, 1, 2]);
        op.Outputs.Add(3);
        sg.Operators.Add(op);
        model.SubGraphs.Add(sg);

        byte[] bytes = TfLiteWriter.Write(model);
        var parsed = TfLiteParser.Parse(bytes);
        var graph = ModelConverter.FromTfLite(parsed);
        var session = GraphSession.Compile(graph);

        var outMap = session.Run(new Dictionary<string, RuntimeTensor>
        {
            ["x"] = qx
        });

        var qResult = outMap["y"];
        Assert.Equal(GlacierDataType.Int8, qResult.DataType);
        Assert.Equal([1, 2, 2, 2], qResult.Shape);

        var deqResult = QuantizedKernels.DequantizeLinear(qResult, [yScale], [yZp], -1);

        // Compute float ground truth manually in NHWC
        for (int oh = 0; oh < 2; oh++)
        for (int ow = 0; ow < 2; ow++)
        for (int oc = 0; oc < 2; oc++)
        {
            float sum = bF[oc];
            for (int kh = 0; kh < 2; kh++)
            for (int kw = 0; kw < 2; kw++)
            {
                sum += xF[(oh + kh) * 3 + (ow + kw)] * wF[(oc * 2 + kh) * 2 + kw];
            }
            float actual = deqResult.FloatData[((oh * 2) + ow) * 2 + oc];
            Assert.InRange(MathF.Abs(actual - sum), 0f, 0.12f);
        }
    }

    [Fact]
    public void QuantizedActivations_And_Pooling_WorkEndToEnd()
    {
        float[] data = [-2.0f, -0.5f, 1.0f, 7.0f];
        float s = 0.05f; long zp = 0;
        var qx = QuantizedKernels.QuantizeLinear(RuntimeTensor.FromFloats(data, 1, 1, 2, 2), [s], [zp], -1, GlacierDataType.Int8);

        var reluNode = new GlacierNode { Name = "qr", OpType = GlacierOpType.QRelu };
        reluNode.Attributes["scale"] = GlacierAttribute.Float(s);
        reluNode.Attributes["zero_point"] = GlacierAttribute.Int(zp);
        var qRelu = Glacier.Onnx.Runtime.Operators.QuantizedOps.Execute(reluNode, [qx]);
        var dRelu = QuantizedKernels.DequantizeLinear(qRelu, [s], [zp], -1);
        Assert.Equal([0f, 0f, 1.0f, 6.35f], dRelu.FloatData.Select(static v => MathF.Round(v, 2)).ToArray());

        var relu6Node = new GlacierNode { Name = "qr6", OpType = GlacierOpType.QRelu6 };
        relu6Node.Attributes["scale"] = GlacierAttribute.Float(s);
        relu6Node.Attributes["zero_point"] = GlacierAttribute.Int(zp);
        var qRelu6 = Glacier.Onnx.Runtime.Operators.QuantizedOps.Execute(relu6Node, [qx]);
        var dRelu6 = QuantizedKernels.DequantizeLinear(qRelu6, [s], [zp], -1);
        Assert.Equal([0f, 0f, 1.0f, 6.0f], dRelu6.FloatData.Select(static v => MathF.Round(v, 2)).ToArray());

        var qSm = QuantizedKernels.QSoftmax(qx, s, zp, 1f / 256f, -128, GlacierDataType.Int8);
        var dSm = QuantizedKernels.DequantizeLinear(qSm, [1f / 256f], [-128L], -1);
        Assert.InRange(MathF.Abs((dSm.FloatData[0] + dSm.FloatData[1]) - 1.0f), 0f, 0.05f);
        Assert.InRange(MathF.Abs((dSm.FloatData[2] + dSm.FloatData[3]) - 1.0f), 0f, 0.05f);
    }

    [Fact]
    public void OnnxStyle_QLinearMatMul_And_QLinearConv_ExecuteInGraphSession()
    {
        var g = new GlacierGraph { Name = "onnx_quant_graph" };
        g.Inputs.Add(new GlacierValueInfo { Name = "x_q", DataType = GlacierDataType.UInt8, Shape = [1, 1, 2, 2] });
        g.Outputs.Add(new GlacierValueInfo { Name = "y_f", DataType = GlacierDataType.Float32 });

        float xS = 0.02f; byte xZp = 128;
        float wS = 0.01f; sbyte wZp = 0;
        float yS = 0.04f; byte yZp = 128;

        g.Initializers["x_s"] = GlacierTensor.FromFloats("x_s", [xS], 1);
        g.Initializers["x_z"] = GlacierTensor.FromUInt8s("x_z", [xZp], 1);
        g.Initializers["w_q"] = GlacierTensor.FromInt8s("w_q", [50, -50, 50, 50], 1, 1, 2, 2);
        g.Initializers["w_s"] = GlacierTensor.FromFloats("w_s", [wS], 1);
        g.Initializers["w_z"] = GlacierTensor.FromInt8s("w_z", [wZp], 1);
        g.Initializers["y_s"] = GlacierTensor.FromFloats("y_s", [yS], 1);
        g.Initializers["y_z"] = GlacierTensor.FromUInt8s("y_z", [yZp], 1);

        var qconv = new GlacierNode { Name = "qc", OpType = GlacierOpType.QLinearConv };
        qconv.Inputs.AddRange(["x_q", "x_s", "x_z", "w_q", "w_s", "w_z", "y_s", "y_z"]);
        qconv.Outputs.Add("y_q");

        var deq = new GlacierNode { Name = "deq", OpType = GlacierOpType.DequantizeLinear };
        deq.Inputs.AddRange(["y_q", "y_s", "y_z"]);
        deq.Outputs.Add("y_f");

        g.Nodes.AddRange([qconv, deq]);

        var session = GraphSession.Compile(g);
        var qx = QuantizedKernels.QuantizeLinear(RuntimeTensor.FromFloats([1f, 0f, 1f, 1f], 1, 1, 2, 2), [xS], [xZp], -1, GlacierDataType.UInt8);
        var outMap = session.Run(new Dictionary<string, RuntimeTensor> { ["x_q"] = qx });

        // Expected real: 1*0.5 + 0*(-0.5) + 1*0.5 + 1*0.5 = 1.5
        Assert.InRange(MathF.Abs(outMap["y_f"].AsFloats()[0] - 1.5f), 0f, 0.08f);
    }

    [Theory]
    [InlineData(17, 67, 31, GlacierDataType.Int8, GlacierDataType.Int8, GlacierDataType.Int8, false, false)]
    [InlineData(13, 129, 19, GlacierDataType.Int8, GlacierDataType.Int8, GlacierDataType.Int8, true, true)]
    [InlineData(9, 73, 41, GlacierDataType.UInt8, GlacierDataType.UInt8, GlacierDataType.UInt8, false, true)]
    [InlineData(7, 65, 29, GlacierDataType.UInt8, GlacierDataType.Int8, GlacierDataType.Int8, true, false)]
    [InlineData(11, 33, 15, GlacierDataType.Int8, GlacierDataType.UInt8, GlacierDataType.UInt8, false, true)]
    [InlineData(5, 131, 65, GlacierDataType.Int8, GlacierDataType.Int8, GlacierDataType.Int8, true, false)]
    public void QLinearMatMul_Simd_IsBitExactWithScalar_OnOddShapesAndTypes(
        int m, int k, int n,
        GlacierDataType aType, GlacierDataType bType, GlacierDataType yType,
        bool perChannel, bool transB)
    {
        var rng = new Random(m * 1000 + k * 37 + n);
        byte[] aBytes = new byte[m * k];
        byte[] bBytes = new byte[k * n];
        rng.NextBytes(aBytes);
        rng.NextBytes(bBytes);

        var a = new RuntimeTensor(aType, [m, k]) { ByteData = aBytes };
        var b = new RuntimeTensor(bType, transB ? [n, k] : [k, n]) { ByteData = bBytes };

        float aScale = 0.015f;
        long aZp = aType == GlacierDataType.Int8 ? -7L : 123L;
        float[] bScales = perChannel
            ? Enumerable.Range(0, n).Select(i => 0.005f + (i % 7) * 0.002f).ToArray()
            : [0.012f];
        long[] bZps = perChannel
            ? Enumerable.Range(0, n).Select(i => bType == GlacierDataType.Int8 ? (long)((i % 9) - 4) : (long)(120 + (i % 15))).ToArray()
            : [bType == GlacierDataType.Int8 ? 3L : 128L];

        int[] i32Bias = Enumerable.Range(0, n).Select(i => (i % 11) - 5).ToArray();
        var bias = RuntimeTensor.FromInt32s(i32Bias, n);

        float yScale = 0.25f;
        long yZp = yType == GlacierDataType.Int8 ? -12L : 130L;

        var simdRes = QuantizedKernels.QLinearMatMul(a, aScale, aZp, b, bScales, bZps, bias, yScale, yZp, yType, transB);
        var scalarRes = QuantizedKernels.QLinearMatMulScalar(a, aScale, aZp, b, bScales, bZps, bias, yScale, yZp, yType, transB);

        Assert.Equal(scalarRes.Shape, simdRes.Shape);
        Assert.Equal(scalarRes.ByteData, simdRes.ByteData);
    }

    [Theory]
    [InlineData(1, 7, 13, 11, 9, 3, 3, 1, 1, 1, 1, GlacierDataType.Int8, GlacierDataType.Int8, true)]
    [InlineData(2, 5, 9, 10, 17, 3, 3, 2, 1, 1, 1, GlacierDataType.UInt8, GlacierDataType.Int8, true)]
    [InlineData(1, 6, 8, 8, 6, 3, 3, 1, 1, 0, 6, GlacierDataType.UInt8, GlacierDataType.UInt8, false)]
    public void QLinearConv2D_Simd_IsBitExactWithScalar_OnOddShapesAndGroups(
        int batch, int inC, int inH, int inW, int outC,
        int kH, int kW, int stride, int dil, int pad, int groups,
        GlacierDataType xType, GlacierDataType wType, bool perChannel)
    {
        var rng = new Random(inC * 100 + outC * 13 + groups);
        byte[] xBytes = new byte[batch * inC * inH * inW];
        byte[] wBytes = new byte[outC * (inC / groups) * kH * kW];
        rng.NextBytes(xBytes);
        rng.NextBytes(wBytes);

        var x = new RuntimeTensor(xType, [batch, inC, inH, inW]) { ByteData = xBytes };
        var w = new RuntimeTensor(wType, [outC, inC / groups, kH, kW]) { ByteData = wBytes };
        float xScale = 0.02f;
        long xZp = xType == GlacierDataType.Int8 ? -5L : 128L;
        float[] wScales = perChannel
            ? Enumerable.Range(0, outC).Select(i => 0.008f + (i % 5) * 0.002f).ToArray()
            : [0.01f];
        long[] wZps = perChannel
            ? Enumerable.Range(0, outC).Select(i => wType == GlacierDataType.Int8 ? (long)((i % 7) - 3) : (long)(125 + (i % 7))).ToArray()
            : [wType == GlacierDataType.Int8 ? 2L : 128L];

        var bias = RuntimeTensor.FromInt32s(Enumerable.Range(0, outC).Select(i => i * 3 - 7).ToArray(), outC);
        float yScale = 0.5f;
        long yZp = 128L;

        var simdRes = QuantizedKernels.QLinearConv2D(x, xScale, xZp, w, wScales, wZps, bias, yScale, yZp, GlacierDataType.UInt8, stride, stride, pad, pad, pad, pad, dil, dil, groups);
        var scalarRes = QuantizedKernels.QLinearConv2DScalar(x, xScale, xZp, w, wScales, wZps, bias, yScale, yZp, GlacierDataType.UInt8, stride, stride, pad, pad, pad, pad, dil, dil, groups);

        Assert.Equal(scalarRes.Shape, simdRes.Shape);
        Assert.Equal(scalarRes.ByteData, simdRes.ByteData);
    }
}
