using Glacier.Onnx.Ir;
using Glacier.Onnx.Onnx;
using Glacier.Onnx.Runtime;
using Xunit;

namespace Glacier.Onnx.Tests;

public class OnnxRoundTripTests
{
    [Fact]
    public void OnnxModel_BinaryRoundTrip_And_NumericalInference()
    {
        // Build a real binary ONNX MLP: y = Softmax(Gemm(Relu(Gemm(x, W1, b1)), W2, b2))
        var model = new OnnxModel
        {
            IrVersion = 9,
            ProducerName = "GlacierTest",
            ProducerVersion = "1.0",
            Domain = "ai.glacier",
            ModelVersion = 42,
            DocString = "MLP ONNX test model"
        };
        model.OpsetImports.Add(new OnnxOperatorSetId { Domain = "", Version = 18 });
        model.MetadataProps["author"] = "glacier";

        var g = model.Graph;
        g.Name = "mlp_graph";
        g.Inputs.Add(OnnxValueInfo.CreateTensor("x", OnnxDataType.Float, 1, 3));
        g.Outputs.Add(OnnxValueInfo.CreateTensor("probs", OnnxDataType.Float, 1, 2));

        // W1 [3, 2], b1 [2]
        g.Initializers.Add(OnnxTensor.FromFloats("w1", [1f, 0f, -1f, 2f, 0.5f, -0.5f], 3, 2));
        g.Initializers.Add(OnnxTensor.FromFloats("b1", [0.1f, -0.2f], 2));
        // W2 [2, 2], b2 [2]
        g.Initializers.Add(OnnxTensor.FromFloats("w2", [1.5f, -0.5f, 0.25f, 1.25f], 2, 2));
        g.Initializers.Add(OnnxTensor.FromFloats("b2", [0.0f, 0.3f], 2));

        var n1 = new OnnxNode { Name = "fc1", OpType = "Gemm" };
        n1.Inputs.AddRange(["x", "w1", "b1"]);
        n1.Outputs.Add("h1");
        n1.Attributes.Add(OnnxAttribute.Float("alpha", 1.0f));
        n1.Attributes.Add(OnnxAttribute.Float("beta", 1.0f));

        var n2 = new OnnxNode { Name = "relu1", OpType = "Relu" };
        n2.Inputs.Add("h1");
        n2.Outputs.Add("a1");

        var n3 = new OnnxNode { Name = "fc2", OpType = "Gemm" };
        n3.Inputs.AddRange(["a1", "w2", "b2"]);
        n3.Outputs.Add("logits");

        var n4 = new OnnxNode { Name = "softmax", OpType = "Softmax" };
        n4.Inputs.Add("logits");
        n4.Outputs.Add("probs");
        n4.Attributes.Add(OnnxAttribute.Int("axis", -1));

        g.Nodes.AddRange([n1, n2, n3, n4]);

        byte[] onnxBytes = OnnxWriter.Write(model);
        var parsed = OnnxParser.Parse(onnxBytes);

        Assert.Equal(9, parsed.IrVersion);
        Assert.Equal("GlacierTest", parsed.ProducerName);
        Assert.Equal(42, parsed.ModelVersion);
        Assert.Equal("glacier", parsed.MetadataProps["author"]);
        Assert.Single(parsed.OpsetImports);
        Assert.Equal(18, parsed.OpsetImports[0].Version);
        Assert.Equal("mlp_graph", parsed.Graph.Name);
        Assert.Equal(4, parsed.Graph.Nodes.Count);
        Assert.Equal(4, parsed.Graph.Initializers.Count);

        // Execute through GraphSession and compare against manual ground truth
        var glacierGraph = ModelConverter.FromOnnx(parsed);
        var session = GraphSession.Compile(glacierGraph);

        float[] xVal = [2.0f, 1.0f, 4.0f];
        var outputs = session.Run(new Dictionary<string, RuntimeTensor>
        {
            ["x"] = RuntimeTensor.FromFloats(xVal, 1, 3)
        });

        // Ground truth:
        // h1[0] = 2*1 + 1*(-1) + 4*0.5 + 0.1 = 3.1 -> relu = 3.1
        // h1[1] = 2*0 + 1*2 + 4*(-0.5) - 0.2 = -0.2 -> relu = 0.0
        // logits[0] = 3.1*1.5 + 0*0.25 + 0 = 4.65
        // logits[1] = 3.1*(-0.5) + 0*1.25 + 0.3 = -1.25
        float e0 = MathF.Exp(4.65f);
        float e1 = MathF.Exp(-1.25f);
        float p0 = e0 / (e0 + e1);
        float p1 = e1 / (e0 + e1);

        float[] got = outputs["probs"].AsFloats();
        Assert.Equal(2, got.Length);
        Assert.InRange(MathF.Abs(got[0] - p0), 0f, 1e-5f);
        Assert.InRange(MathF.Abs(got[1] - p1), 0f, 1e-5f);
    }

    [Fact]
    public void OnnxTensor_SupportsFloat16AndBFloat16Decoding()
    {
        Half h1 = (Half)1.5f;
        Half h2 = (Half)(-2.25f);
        byte[] fp16Bytes = new byte[4];
        System.Buffers.Binary.BinaryPrimitives.WriteHalfLittleEndian(fp16Bytes.AsSpan(0, 2), h1);
        System.Buffers.Binary.BinaryPrimitives.WriteHalfLittleEndian(fp16Bytes.AsSpan(2, 2), h2);

        var t16 = new OnnxTensor { Name = "f16", DataType = OnnxDataType.Float16, RawData = fp16Bytes };
        t16.Dims.Add(2);

        ushort bf1 = (ushort)(BitConverter.SingleToUInt32Bits(3.5f) >> 16);
        ushort bf2 = (ushort)(BitConverter.SingleToUInt32Bits(-0.5f) >> 16);
        byte[] bf16Bytes = new byte[4];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(bf16Bytes.AsSpan(0, 2), bf1);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(bf16Bytes.AsSpan(2, 2), bf2);

        var tbf16 = new OnnxTensor { Name = "bf16", DataType = OnnxDataType.BFloat16, RawData = bf16Bytes };
        tbf16.Dims.Add(2);

        var m = new OnnxModel();
        m.Graph.Initializers.AddRange([t16, tbf16]);

        var round = OnnxParser.Parse(OnnxWriter.Write(m));
        Assert.Equal([1.5f, -2.25f], round.Graph.Initializers[0].ToFloatArray());
        Assert.Equal([3.5f, -0.5f], round.Graph.Initializers[1].ToFloatArray());
    }
}
