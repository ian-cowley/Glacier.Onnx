using Glacier.Onnx.Cli;
using Glacier.Onnx.Onnx;
using Xunit;

namespace Glacier.Onnx.Tests;

public class CliIntegrationTests
{
    [Fact]
    public void GlacierConvert_InspectValidateConvertAndBench_WorksOnOnnxFile()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "glacier_cli_test_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            string onnxPath = Path.Combine(tempDir, "tiny.onnx");
            string outPrefix = Path.Combine(tempDir, "exported");

            var model = new OnnxModel { IrVersion = 9 };
            model.OpsetImports.Add(new OnnxOperatorSetId { Version = 18 });
            model.Graph.Name = "tiny_mlp";
            model.Graph.Inputs.Add(OnnxValueInfo.CreateTensor("x", OnnxDataType.Float, 1, 2));
            model.Graph.Outputs.Add(OnnxValueInfo.CreateTensor("y", OnnxDataType.Float, 1, 2));
            model.Graph.Initializers.Add(OnnxTensor.FromFloats("w", [1f, 0f, 0f, 1f], 2, 2));
            var n = new OnnxNode { Name = "mm", OpType = "MatMul" };
            n.Inputs.AddRange(["x", "w"]);
            n.Outputs.Add("y");
            model.Graph.Nodes.Add(n);
            OnnxWriter.WriteFile(model, onnxPath);

            using var swInspect = new StringWriter();
            Assert.Equal(0, Program.Run(["inspect", onnxPath], swInspect));
            Assert.Contains("tiny_mlp", swInspect.ToString());
            Assert.Contains("MatMul: 1", swInspect.ToString());

            using var swValidate = new StringWriter();
            Assert.Equal(0, Program.Run(["validate", onnxPath], swValidate));
            Assert.Contains("[VALID]", swValidate.ToString());

            using var swConvert = new StringWriter();
            Assert.Equal(0, Program.Run(["convert", onnxPath, "--output", outPrefix, "--format", "safetensors"], swConvert));
            Assert.True(File.Exists(outPrefix + ".safetensors"));
            Assert.True(File.Exists(outPrefix + ".glacier.json"));

            using var swBench = new StringWriter();
            Assert.Equal(0, Program.Run(["bench", outPrefix + ".glacier.json", "--runs", "5"], swBench));
            Assert.Contains("5 runs", swBench.ToString());
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }
}
