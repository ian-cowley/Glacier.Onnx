using System.Buffers.Binary;
using System.Text.Json;
using Glacier.Onnx.Ir;
using Glacier.Onnx.Onnx;
using Glacier.Onnx.Runtime;
using Glacier.Onnx.TfLite;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.Onnx.Tests;

public class RealModelConformanceTests(ITestOutputHelper output)
{
    private static string FixturePath(string fileName)
        => Path.Combine(AppContext.BaseDirectory, "Fixtures", fileName);

    private sealed record FixtureTensor(string Name, string DType, long[] Shape, float Scale, long ZeroPoint, byte[] RawBytes)
    {
        public float[] AsFloat32()
        {
            int n = RawBytes.Length / 4;
            float[] res = new float[n];
            for (int i = 0; i < n; i++)
                res[i] = BinaryPrimitives.ReadSingleLittleEndian(RawBytes.AsSpan(i * 4, 4));
            return res;
        }

        public RuntimeTensor ToRuntimeTensor()
        {
            return DType switch
            {
                "float32" => RuntimeTensor.FromFloats(AsFloat32(), Shape),
                "uint8" => new RuntimeTensor(GlacierDataType.UInt8, Shape)
                {
                    ByteData = [.. RawBytes],
                    QuantScales = Scale > 0f ? [Scale] : [],
                    QuantZeroPoints = [ZeroPoint]
                },
                "int8" => new RuntimeTensor(GlacierDataType.Int8, Shape)
                {
                    ByteData = [.. RawBytes],
                    QuantScales = Scale > 0f ? [Scale] : [],
                    QuantZeroPoints = [ZeroPoint]
                },
                _ => throw new NotSupportedException($"Unsupported fixture dtype {DType}")
            };
        }
    }

    private static FixtureTensor LoadFixtureTensor(string prefix)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FixturePath(prefix + ".json")));
        var root = doc.RootElement;
        string name = root.GetProperty("name").GetString()!;
        string dtype = root.GetProperty("dtype").GetString()!;
        long[] shape = root.GetProperty("shape").EnumerateArray().Select(static x => x.GetInt64()).ToArray();
        float scale = root.TryGetProperty("scale", out var sc) ? sc.GetSingle() : 0f;
        long zp = root.TryGetProperty("zero_point", out var z) ? z.GetInt64() : 0L;
        byte[] raw = File.ReadAllBytes(FixturePath(prefix + ".bin"));
        return new FixtureTensor(name, dtype, shape, scale, zp, raw);
    }

    private static int ArgMax(float[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > values[best]) best = i;
        }
        return best;
    }

    private static int ArgMax(byte[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > values[best]) best = i;
        }
        return best;
    }

    private void AssertFp32Conformance(float[] actual, float[] expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        float maxAbs = 0f;
        float maxRel = 0f;
        for (int i = 0; i < expected.Length; i++)
        {
            float abs = MathF.Abs(actual[i] - expected[i]);
            float rel = abs / MathF.Max(1e-6f, MathF.Abs(expected[i]));
            if (abs > maxAbs) maxAbs = abs;
            if (rel > maxRel) maxRel = rel;
            Assert.True(abs <= 1e-4f || rel <= 1e-3f,
                $"Mismatch at index {i}: actual={actual[i]}, expected={expected[i]}, abs={abs}, rel={rel}");
        }
        Assert.Equal(ArgMax(expected), ArgMax(actual));
        output.WriteLine($"FP32: len={expected.Length}, maxAbs={maxAbs:E3}, maxRel={maxRel:E3}, top1={ArgMax(actual)}");
    }

    private void AssertQuantizedDequantizedOnnxConformance(float[] actual, float[] expected, float outputScale)
    {
        Assert.Equal(expected.Length, actual.Length);
        int exactOrWithin1Lsb = 0;
        int exactMatches = 0;
        float maxAbs = 0f;
        for (int i = 0; i < expected.Length; i++)
        {
            float abs = MathF.Abs(actual[i] - expected[i]);
            if (abs > maxAbs) maxAbs = abs;
            if (abs <= 1e-5f) exactMatches++;
            if (abs <= outputScale * 1.05f + 1e-5f) exactOrWithin1Lsb++;
        }
        output.WriteLine($"QuantONNX: len={expected.Length}, exact={exactMatches}/{expected.Length}, within1Lsb={exactOrWithin1Lsb}/{expected.Length}, maxAbs={maxAbs:E3}, scale={outputScale:E3}, top1={ArgMax(actual)}");
        Assert.Equal(expected.Length, exactOrWithin1Lsb);
        Assert.True((double)exactMatches / expected.Length >= 0.99, $"Exact match {exactMatches}/{expected.Length} < 99%.");
        Assert.Equal(ArgMax(expected), ArgMax(actual));
    }

    [Fact]
    public void OnnxModelZoo_Mnist12_Fp32_MatchesOnnxRuntimeGolden()
    {
        var model = OnnxParser.ParseFile(FixturePath("mnist-12.onnx"));
        var session = GraphSession.Compile(ModelConverter.FromOnnx(model));

        var input = LoadFixtureTensor("mnist-12.input");
        var golden = LoadFixtureTensor("mnist-12.golden");

        var outputs = session.Run(new Dictionary<string, RuntimeTensor>
        {
            [input.Name] = input.ToRuntimeTensor()
        });

        AssertFp32Conformance(outputs[golden.Name].AsFloats(), golden.AsFloat32());
    }

    [Fact]
    public void OnnxModelZoo_Mnist12_Int8_MatchesOnnxRuntimeGolden()
    {
        var model = OnnxParser.ParseFile(FixturePath("mnist-12-int8.onnx"));
        var graph = ModelConverter.FromOnnx(model);
        var session = GraphSession.Compile(graph);

        var input = LoadFixtureTensor("mnist-12-int8.input");
        var golden = LoadFixtureTensor("mnist-12-int8.golden");

        var outputs = session.Run(new Dictionary<string, RuntimeTensor>
        {
            [input.Name] = input.ToRuntimeTensor()
        });

        float outScale = graph.Initializers["Plus214_Output_0_scale"].AsFloatArray()[0];
        AssertQuantizedDequantizedOnnxConformance(outputs[golden.Name].AsFloats(), golden.AsFloat32(), outScale);
    }

    [Fact]
    public void OnnxModelZoo_SqueezeNet10_Int8_MatchesOnnxRuntimeGolden()
    {
        var model = OnnxParser.ParseFile(FixturePath("squeezenet1.0-12-int8.onnx"));
        var graph = ModelConverter.FromOnnx(model);
        var session = GraphSession.Compile(graph);

        var input = LoadFixtureTensor("squeezenet1.0-12-int8.input");
        var golden = LoadFixtureTensor("squeezenet1.0-12-int8.golden");

        var outputs = session.Run(new Dictionary<string, RuntimeTensor>
        {
            [input.Name] = input.ToRuntimeTensor()
        });

        // SqueezeNet final output is Softmax over float32 dequantized logits
        float[] actual = outputs[golden.Name].AsFloats();
        float[] expected = golden.AsFloat32();
        Assert.Equal(expected.Length, actual.Length);
        Assert.Equal(ArgMax(expected), ArgMax(actual));
        float maxAbs = 0f;
        for (int i = 0; i < expected.Length; i++)
        {
            float abs = MathF.Abs(actual[i] - expected[i]);
            if (abs > maxAbs) maxAbs = abs;
        }
        Assert.True(maxAbs <= 1e-4f, $"SqueezeNet INT8 max softmax diff {maxAbs} exceeded tolerance.");
        output.WriteLine($"SqueezeNet1.0-INT8: len={expected.Length}, maxAbs={maxAbs:E3}, top1={ArgMax(actual)} (expected {ArgMax(expected)})");
    }

    [Fact]
    public void TfLite_MobileNetV1_025_128_Fp32_MatchesLiteRtGolden()
    {
        var model = TfLiteParser.ParseFile(FixturePath("mobilenet_v1_0.25_128.tflite"));
        var session = GraphSession.Compile(ModelConverter.FromTfLite(model));

        var input = LoadFixtureTensor("mobilenet_v1_0.25_128.input");
        var golden = LoadFixtureTensor("mobilenet_v1_0.25_128.golden");

        var outputs = session.Run(new Dictionary<string, RuntimeTensor>
        {
            [input.Name] = input.ToRuntimeTensor()
        });

        AssertFp32Conformance(outputs[golden.Name].AsFloats(), golden.AsFloat32());
    }

    [Fact]
    public void TfLite_MobileNetV1_025_128_Quant_MatchesLiteRtGolden()
    {
        var model = TfLiteParser.ParseFile(FixturePath("mobilenet_v1_0.25_128_quant.tflite"));
        var session = GraphSession.Compile(ModelConverter.FromTfLite(model));

        var input = LoadFixtureTensor("mobilenet_v1_0.25_128_quant.input");
        var golden = LoadFixtureTensor("mobilenet_v1_0.25_128_quant.golden");

        var outputs = session.Run(new Dictionary<string, RuntimeTensor>
        {
            [input.Name] = input.ToRuntimeTensor()
        });

        byte[] actual = outputs[golden.Name].ByteData;
        byte[] expected = golden.RawBytes;
        Assert.Equal(expected.Length, actual.Length);

        int exact = 0;
        int maxDiff = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            int diff = Math.Abs(actual[i] - expected[i]);
            if (diff == 0) exact++;
            if (diff > maxDiff) maxDiff = diff;
        }

        double exactPct = (double)exact / expected.Length;
        output.WriteLine($"MobileNet-Quant: len={expected.Length}, exact={exact}/{expected.Length} ({exactPct:P2}), maxLsbDiff={maxDiff}, top1={ArgMax(actual)}");
        Assert.True(maxDiff <= 1, $"MobileNet quant max byte diff {maxDiff} > 1 LSB.");
        Assert.True(exactPct >= 0.99, $"MobileNet quant exact match {exact}/{expected.Length} ({exactPct:P2}) < 99%.");
        Assert.Equal(ArgMax(expected), ArgMax(actual));
    }
}
