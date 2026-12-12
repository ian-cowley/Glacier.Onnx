using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Glacier.Onnx.FlatBuffers;
using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime;
using Glacier.Onnx.TfLite;
using Xunit;

namespace Glacier.Onnx.Tests;

public class FlatBuffersAndTfLiteTests
{
    [Fact]
    public void FlatBuffers_RoundTripsTablesStringsAndVectors()
    {
        var w = new FlatBuffersWriter();
        int strOff = w.CreateString("hello_tflite");
        int intVec = w.CreateInt32Vector([1, 2, 3, 4]);
        int longVec = w.CreateInt64Vector([100L, -200L]);
        int floatVec = w.CreateFloatVector([1.25f, -3.5f]);
        int byteVec = w.CreateByteVector([10, 20, 30]);

        w.StartTable(6);
        w.AddInt32(0, 99);
        w.AddOffset(1, strOff);
        w.AddOffset(2, intVec);
        w.AddOffset(3, longVec);
        w.AddOffset(4, floatVec);
        w.AddOffset(5, byteVec);
        int root = w.EndTable();

        byte[] bytes = w.Finish(root, "TFL3");
        var r = new FlatBuffersReader(bytes);

        Assert.True(r.HasFileIdentifier("TFL3"));
        int rOff = r.GetRootTableOffset();
        Assert.Equal(99, r.ReadInt32(rOff, 0));
        Assert.Equal("hello_tflite", r.ReadString(rOff, 1));
        Assert.Equal([1, 2, 3, 4], r.ReadInt32Vector(rOff, 2));
        Assert.Equal([100L, -200L], r.ReadInt64Vector(rOff, 3));
        Assert.Equal([1.25f, -3.5f], r.ReadFloatVector(rOff, 4));
        Assert.Equal([10, 20, 30], r.ReadByteVector(rOff, 5));
    }

    [Fact]
    public void TfLite_BinaryRoundTrip_Conv2D_MaxPool_FullyConnected_Softmax()
    {
        // Build a real .tflite model:
        // Input: [1, 4, 4, 1] (NHWC)
        // Conv2D (2 filters, 2x2, stride 1, VALID, RELU) -> [1, 3, 3, 2]
        // MaxPool2D (2x2, stride 1, VALID) -> [1, 2, 2, 2]
        // Reshape -> [1, 8]
        // FullyConnected (8 -> 2, no activation) -> [1, 2]
        // Softmax -> [1, 2]
        var model = new TfLiteModel
        {
            Version = 3,
            Description = "Glacier synthetic TFLite CNN"
        };

        model.OperatorCodes.AddRange([
            new TfLiteOperatorCode { BuiltinCode = TfLiteBuiltinOperator.Conv2D, Version = 1 },
            new TfLiteOperatorCode { BuiltinCode = TfLiteBuiltinOperator.MaxPool2D, Version = 1 },
            new TfLiteOperatorCode { BuiltinCode = TfLiteBuiltinOperator.Reshape, Version = 1 },
            new TfLiteOperatorCode { BuiltinCode = TfLiteBuiltinOperator.FullyConnected, Version = 1 },
            new TfLiteOperatorCode { BuiltinCode = TfLiteBuiltinOperator.Softmax, Version = 1 }
        ]);

        // Buffer 0: empty
        model.Buffers.Add(new TfLiteBuffer());
        // Buffer 1: Conv weights [2, 2, 2, 1] (O, H, W, I)
        float[] convW = [
            1f, 0f, 0f, 1f,    // filter 0: identity diagonal sum
            -1f, 1f, 1f, -1f   // filter 1: edge contrast
        ];
        model.Buffers.Add(new TfLiteBuffer { Data = MemoryMarshal.AsBytes(convW.AsSpan()).ToArray() });
        // Buffer 2: Conv bias [2]
        float[] convB = [0.5f, 0.0f];
        model.Buffers.Add(new TfLiteBuffer { Data = MemoryMarshal.AsBytes(convB.AsSpan()).ToArray() });
        // Buffer 3: FC weights [2, 8] (Out, In)
        float[] fcW = [
            0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f,
            -0.1f, 0.2f, -0.1f, 0.2f, 0.0f, 0.0f, 0.0f, 0.0f
        ];
        model.Buffers.Add(new TfLiteBuffer { Data = MemoryMarshal.AsBytes(fcW.AsSpan()).ToArray() });
        // Buffer 4: FC bias [2]
        float[] fcB = [0.0f, 0.1f];
        model.Buffers.Add(new TfLiteBuffer { Data = MemoryMarshal.AsBytes(fcB.AsSpan()).ToArray() });

        var sg = new TfLiteSubGraph { Name = "cnn_main" };
        sg.Tensors.AddRange([
            new TfLiteTensor { Name = "input", Type = TfLiteTensorType.Float32, BufferIndex = 0, Shape = { 1, 4, 4, 1 } },
            new TfLiteTensor { Name = "conv_w", Type = TfLiteTensorType.Float32, BufferIndex = 1, Shape = { 2, 2, 2, 1 } },
            new TfLiteTensor { Name = "conv_b", Type = TfLiteTensorType.Float32, BufferIndex = 2, Shape = { 2 } },
            new TfLiteTensor { Name = "conv_out", Type = TfLiteTensorType.Float32, BufferIndex = 0, Shape = { 1, 3, 3, 2 } },
            new TfLiteTensor { Name = "pool_out", Type = TfLiteTensorType.Float32, BufferIndex = 0, Shape = { 1, 2, 2, 2 } },
            new TfLiteTensor { Name = "flat_out", Type = TfLiteTensorType.Float32, BufferIndex = 0, Shape = { 1, 8 } },
            new TfLiteTensor { Name = "fc_w", Type = TfLiteTensorType.Float32, BufferIndex = 3, Shape = { 2, 8 } },
            new TfLiteTensor { Name = "fc_b", Type = TfLiteTensorType.Float32, BufferIndex = 4, Shape = { 2 } },
            new TfLiteTensor { Name = "fc_out", Type = TfLiteTensorType.Float32, BufferIndex = 0, Shape = { 1, 2 } },
            new TfLiteTensor { Name = "probs", Type = TfLiteTensorType.Float32, BufferIndex = 0, Shape = { 1, 2 } }
        ]);
        sg.Inputs.Add(0);
        sg.Outputs.Add(9);

        var op0 = new TfLiteOperator
        {
            OpcodeIndex = 0,
            BuiltinOptionsType = TfLiteBuiltinOptionsType.Conv2DOptions,
            BuiltinOptions = new TfLiteConv2DOptions { Padding = TfLitePadding.Valid, StrideH = 1, StrideW = 1, FusedActivationFunction = TfLiteActivationFunctionType.Relu }
        };
        op0.Inputs.AddRange([0, 1, 2]);
        op0.Outputs.Add(3);

        var op1 = new TfLiteOperator
        {
            OpcodeIndex = 1,
            BuiltinOptionsType = TfLiteBuiltinOptionsType.Pool2DOptions,
            BuiltinOptions = new TfLitePool2DOptions { Padding = TfLitePadding.Valid, FilterHeight = 2, FilterWidth = 2, StrideH = 1, StrideW = 1 }
        };
        op1.Inputs.Add(3);
        op1.Outputs.Add(4);

        var rsOpt = new TfLiteReshapeOptions();
        rsOpt.NewShape.AddRange([1, 8]);
        var op2 = new TfLiteOperator
        {
            OpcodeIndex = 2,
            BuiltinOptionsType = TfLiteBuiltinOptionsType.ReshapeOptions,
            BuiltinOptions = rsOpt
        };
        op2.Inputs.Add(4);
        op2.Outputs.Add(5);

        var op3 = new TfLiteOperator
        {
            OpcodeIndex = 3,
            BuiltinOptionsType = TfLiteBuiltinOptionsType.FullyConnectedOptions,
            BuiltinOptions = new TfLiteFullyConnectedOptions()
        };
        op3.Inputs.AddRange([5, 6, 7]);
        op3.Outputs.Add(8);

        var op4 = new TfLiteOperator
        {
            OpcodeIndex = 4,
            BuiltinOptionsType = TfLiteBuiltinOptionsType.SoftmaxOptions,
            BuiltinOptions = new TfLiteSoftmaxOptions { Beta = 1.0f }
        };
        op4.Inputs.Add(8);
        op4.Outputs.Add(9);

        sg.Operators.AddRange([op0, op1, op2, op3, op4]);
        model.SubGraphs.Add(sg);

        byte[] tfliteBytes = TfLiteWriter.Write(model);
        var parsed = TfLiteParser.Parse(tfliteBytes);

        Assert.Equal(3u, parsed.Version);
        Assert.Equal("Glacier synthetic TFLite CNN", parsed.Description);
        Assert.Single(parsed.SubGraphs);
        Assert.Equal(5, parsed.SubGraphs[0].Operators.Count);

        var glacier = ModelConverter.FromTfLite(parsed);
        var session = GraphSession.Compile(glacier);

        float[] img = Enumerable.Range(1, 16).Select(static i => (float)i).ToArray();
        var outMap = session.Run(new Dictionary<string, RuntimeTensor>
        {
            ["input"] = RuntimeTensor.FromFloats(img, 1, 4, 4, 1)
        });

        float[] probs = outMap["probs"].AsFloats();
        Assert.Equal(2, probs.Length);
        Assert.InRange(MathF.Abs((probs[0] + probs[1]) - 1.0f), 0f, 1e-5f);
        Assert.True(probs[0] > 0f && probs[1] > 0f);
    }
}
