using System.Buffers.Binary;
using Glacier.Onnx.Ir;
using Glacier.Onnx.Onnx;
using Glacier.Onnx.Runtime;
using Glacier.Onnx.Safetensors;
using Xunit;

namespace Glacier.Onnx.Tests;

public class SafetensorsAndConverterTests
{
    [Fact]
    public void Safetensors_RoundTrip_PreservesHeaderAlignmentAndTensors()
    {
        var tensors = new Dictionary<string, GlacierTensor>(StringComparer.Ordinal)
        {
            ["layer1.weight"] = GlacierTensor.FromFloats("layer1.weight", [1.5f, -2.5f, 3.0f, 4.25f], 2, 2),
            ["layer1.ids"] = GlacierTensor.FromInt64s("layer1.ids", [10L, 20L, 30L], 3),
            ["layer1.q"] = GlacierTensor.FromInt8s("layer1.q", [-128, 0, 127], 3)
        };
        var meta = new Dictionary<string, string>(StringComparer.Ordinal) { ["framework"] = "glacier" };

        byte[] stBytes = SafetensorsFile.Write(tensors, meta);
        ulong headerLen = BinaryPrimitives.ReadUInt64LittleEndian(stBytes.AsSpan(0, 8));
        Assert.Equal(0UL, headerLen % 8UL);

        var (readTensors, readMeta) = SafetensorsFile.Read(stBytes);
        Assert.Equal("glacier", readMeta["framework"]);
        Assert.Equal([1.5f, -2.5f, 3.0f, 4.25f], readTensors["layer1.weight"].AsFloatArray());
        Assert.Equal([10L, 20L, 30L], readTensors["layer1.ids"].AsInt64Array());
        Assert.Equal([-128, 0, 127], readTensors["layer1.q"].AsInt8Array().Select(static s => (int)s).ToArray());
    }

    [Fact]
    public void ModelConverter_RoundTripsOnnxToSafetensorsPackage_And_RunsEquivalently()
    {
        var onnx = new OnnxModel { IrVersion = 9 };
        onnx.OpsetImports.Add(new OnnxOperatorSetId { Version = 18 });
        onnx.Graph.Inputs.Add(OnnxValueInfo.CreateTensor("x", OnnxDataType.Float, 1, 2));
        onnx.Graph.Outputs.Add(OnnxValueInfo.CreateTensor("y", OnnxDataType.Float, 1, 2));
        onnx.Graph.Initializers.Add(OnnxTensor.FromFloats("w", [2f, -1f, 0.5f, 3f], 2, 2));

        var n1 = new OnnxNode { Name = "mm", OpType = "MatMul" };
        n1.Inputs.AddRange(["x", "w"]);
        n1.Outputs.Add("h");
        var n2 = new OnnxNode { Name = "act", OpType = "Silu" };
        n2.Inputs.Add("h");
        n2.Outputs.Add("y");
        onnx.Graph.Nodes.AddRange([n1, n2]);

        var glacier = ModelConverter.FromOnnx(onnx);
        string tempDir = Path.Combine(Path.GetTempPath(), "glacier_onnx_test_" + Guid.NewGuid().ToString("N"));
        try
        {
            var (stPath, jsonPath) = ModelConverter.ExportSafetensorsPackage(glacier, Path.Combine(tempDir, "model"));
            Assert.True(File.Exists(stPath));
            Assert.True(File.Exists(jsonPath));

            var reloaded = ModelConverter.LoadAuto(jsonPath);
            var s1 = GraphSession.Compile(glacier);
            var s2 = GraphSession.Compile(reloaded);

            var feed = new Dictionary<string, RuntimeTensor>
            {
                ["x"] = RuntimeTensor.FromFloats([1.5f, -2.0f], 1, 2)
            };
            float[] y1 = s1.Run(feed)["y"].AsFloats();
            float[] y2 = s2.Run(feed)["y"].AsFloats();
            Assert.Equal(y1.Length, y2.Length);
            for (int i = 0; i < y1.Length; i++) Assert.Equal(y1[i], y2[i], 5);

            // Also test GlacierGraph -> ONNX export roundtrip
            byte[] reOnnxBytes = OnnxWriter.Write(ModelConverter.ToOnnx(reloaded));
            var s3 = GraphSession.Compile(ModelConverter.FromOnnx(OnnxParser.Parse(reOnnxBytes)));
            float[] y3 = s3.Run(feed)["y"].AsFloats();
            for (int i = 0; i < y1.Length; i++) Assert.Equal(y1[i], y3[i], 5);
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }
}
