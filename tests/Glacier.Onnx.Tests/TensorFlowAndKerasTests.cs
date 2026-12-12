using System.Buffers.Binary;
using System.Text;
using Glacier.Onnx.Ir;
using Glacier.Onnx.Keras;
using Glacier.Onnx.Runtime;
using Glacier.Onnx.TensorFlow;
using Xunit;

namespace Glacier.Onnx.Tests;

public class TensorFlowAndKerasTests
{
    [Fact]
    public void TensorFlow_GraphDefAndSavedModel_ParseAndExecute()
    {
        // Build a real TF GraphDef: Placeholder(x [1,2]) -> MatMul(x, W) -> BiasAdd(_, b) -> Relu -> Softmax
        var gd = new TfGraphDef { ProducerVersion = 1756 };

        var pInput = new TfNodeDef { Name = "x", Op = "Placeholder" };
        pInput.Attrs["dtype"] = TfAttrValue.FromType(TfDataType.Float);
        pInput.Attrs["shape"] = TfAttrValue.FromShape(1, 2);

        var cW = new TfNodeDef { Name = "W", Op = "Const" };
        cW.Attrs["dtype"] = TfAttrValue.FromType(TfDataType.Float);
        cW.Attrs["value"] = TfAttrValue.FromTensor(TfTensorProto.FromFloats([1f, -2f, 3f, 0.5f], 2, 2));

        var cB = new TfNodeDef { Name = "b", Op = "Const" };
        cB.Attrs["dtype"] = TfAttrValue.FromType(TfDataType.Float);
        cB.Attrs["value"] = TfAttrValue.FromTensor(TfTensorProto.FromFloats([0.5f, -0.5f], 2));

        var mm = new TfNodeDef { Name = "matmul", Op = "MatMul" };
        mm.Inputs.AddRange(["x", "W"]);

        var bias = new TfNodeDef { Name = "bias", Op = "BiasAdd" };
        bias.Inputs.AddRange(["matmul", "b"]);

        var relu = new TfNodeDef { Name = "relu", Op = "Relu" };
        relu.Inputs.Add("bias");

        var sm = new TfNodeDef { Name = "probs", Op = "Softmax" };
        sm.Inputs.Add("relu");
        sm.Attrs["axis"] = TfAttrValue.FromInt(-1);

        gd.Nodes.AddRange([pInput, cW, cB, mm, bias, relu, sm]);

        // Test SavedModel wrapper round-trip as well
        var saved = new TfSavedModel { SchemaVersion = 1 };
        saved.MetaGraphs.Add(new TfMetaGraphDef { GraphDef = gd });
        byte[] smBytes = TfGraphDefWriter.WriteSavedModel(saved);
        var parsedGd = TfGraphDefParser.ParseAuto(smBytes);

        Assert.Equal(7, parsedGd.Nodes.Count);
        var glacier = ModelConverter.FromTensorFlow(parsedGd);
        var session = GraphSession.Compile(glacier);

        // x = [2.0, 1.0]:
        // x@W = [2*1 + 1*3, 2*(-2) + 1*0.5] = [5.0, -3.5]
        // + b = [5.5, -4.0] -> Relu = [5.5, 0.0] -> Softmax
        var outMap = session.Run(new Dictionary<string, RuntimeTensor>
        {
            ["x"] = RuntimeTensor.FromFloats([2.0f, 1.0f], 1, 2)
        });
        float[] probs = outMap["probs"].AsFloats();
        float e0 = MathF.Exp(5.5f), e1 = MathF.Exp(0.0f);
        Assert.InRange(MathF.Abs(probs[0] - e0 / (e0 + e1)), 0f, 1e-5f);
        Assert.InRange(MathF.Abs(probs[1] - e1 / (e0 + e1)), 0f, 1e-5f);
    }

    [Fact]
    public void Keras_ZipSequentialModel_LoadsAndExecutes()
    {
        string configJson = """
        {
          "class_name": "Sequential",
          "config": {
            "name": "keras_mlp",
            "build_input_shape": [1, 3],
            "layers": [
              {
                "class_name": "InputLayer",
                "config": { "name": "input_0", "batch_shape": [1, 3] }
              },
              {
                "class_name": "Dense",
                "config": { "name": "dense_1", "units": 2, "activation": "relu" }
              },
              {
                "class_name": "Dense",
                "config": { "name": "dense_2", "units": 2, "activation": "softmax" }
              }
            ]
          }
        }
        """;

        var weights = new Dictionary<string, GlacierTensor>(StringComparer.Ordinal)
        {
            ["dense_1/kernel"] = GlacierTensor.FromFloats("dense_1/kernel", [1f, 0f, -1f, 2f, 0.5f, -0.5f], 3, 2),
            ["dense_1/bias"] = GlacierTensor.FromFloats("dense_1/bias", [0.1f, -0.2f], 2),
            ["dense_2/kernel"] = GlacierTensor.FromFloats("dense_2/kernel", [1.5f, -0.5f, 0.25f, 1.25f], 2, 2),
            ["dense_2/bias"] = GlacierTensor.FromFloats("dense_2/bias", [0.0f, 0.3f], 2)
        };

        byte[] kerasZip = KerasModelLoader.CreateKerasArchive(configJson, weights, "{\"keras_version\":\"3.0\"}");
        var graph = KerasModelLoader.Load(kerasZip);
        Assert.Equal("keras_mlp", graph.Name);
        Assert.Equal("keras", graph.SourceFormat);

        var session = GraphSession.Compile(graph);
        var outputs = session.Run(new Dictionary<string, RuntimeTensor>
        {
            ["input_0"] = RuntimeTensor.FromFloats([2.0f, 1.0f, 4.0f], 1, 3)
        });

        float[] probs = outputs.Values.First().AsFloats();
        float e0 = MathF.Exp(4.65f), e1 = MathF.Exp(-1.25f);
        Assert.InRange(MathF.Abs(probs[0] - e0 / (e0 + e1)), 0f, 1e-5f);
        Assert.InRange(MathF.Abs(probs[1] - e1 / (e0 + e1)), 0f, 1e-5f);
    }

    [Fact]
    public void Hdf5Reader_ParsesSuperblockV2CompactDataset()
    {
        // Construct a minimal valid HDF5 v2 file in memory with root group containing 1 compact float32 dataset "w" [2, 2]
        byte[] h5 = BuildMinimalHdf5V2Compact("w", [2, 2], [1.25f, -2.5f, 3.75f, 4.0f]);
        Assert.True(Hdf5Reader.IsHdf5(h5));

        var datasets = Hdf5Reader.ReadDatasets(h5);
        Assert.True(datasets.ContainsKey("w"));
        Assert.Equal([2L, 2L], datasets["w"].Shape);
        Assert.InRange(MathF.Abs(datasets["w"].AsFloatArray()[3] - 4.0f), 0f, 1e-6f);
    }

    [Fact]
    public void TensorFlow_Conv2D_Nhwc_And_MaxPool_MatchGroundTruth()
    {
        var gd = new TfGraphDef { ProducerVersion = 1800 };
        var pIn = new TfNodeDef { Name = "x", Op = "Placeholder" };
        pIn.Attrs["dtype"] = TfAttrValue.FromType(TfDataType.Float);
        pIn.Attrs["shape"] = TfAttrValue.FromShape(1, 3, 3, 1);

        // TF Conv2D filter: [kH, kW, C_in, C_out] = [2, 2, 1, 1]
        var cW = new TfNodeDef { Name = "k", Op = "Const" };
        cW.Attrs["dtype"] = TfAttrValue.FromType(TfDataType.Float);
        cW.Attrs["value"] = TfAttrValue.FromTensor(TfTensorProto.FromFloats([1f, 0f, 0f, 1f], 2, 2, 1, 1));

        var conv = new TfNodeDef { Name = "conv", Op = "Conv2D" };
        conv.Inputs.AddRange(["x", "k"]);
        conv.Attrs["data_format"] = TfAttrValue.FromString("NHWC");
        conv.Attrs["padding"] = TfAttrValue.FromString("VALID");
        conv.Attrs["strides"] = TfAttrValue.FromIntList(1, 1, 1, 1);

        var pool = new TfNodeDef { Name = "pool", Op = "MaxPool" };
        pool.Inputs.Add("conv");
        pool.Attrs["data_format"] = TfAttrValue.FromString("NHWC");
        pool.Attrs["padding"] = TfAttrValue.FromString("VALID");
        pool.Attrs["ksize"] = TfAttrValue.FromIntList(1, 2, 2, 1);
        pool.Attrs["strides"] = TfAttrValue.FromIntList(1, 1, 1, 1);

        gd.Nodes.AddRange([pIn, cW, conv, pool]);

        byte[] pb = TfGraphDefWriter.WriteGraphDef(gd);
        var glacier = ModelConverter.FromTensorFlow(TfGraphDefParser.ParseAuto(pb));
        var session = GraphSession.Compile(glacier);

        var outMap = session.Run(new Dictionary<string, RuntimeTensor>
        {
            ["x"] = RuntimeTensor.FromFloats([1, 2, 3, 4, 5, 6, 7, 8, 9], 1, 3, 3, 1)
        });
        // Conv output [1,2,2,1] = [6, 8, 12, 14]; MaxPool 2x2 -> [14]
        Assert.Equal([1L, 1L, 1L, 1L], outMap["pool"].Shape);
        Assert.Equal([14f], outMap["pool"].AsFloats());
    }

    [Fact]
    public void Keras_FunctionalModel_Conv2D_AddResidual_And_GlobalAvgPool_Execute()
    {
        string configJson = """
        {
          "class_name": "Functional",
          "config": {
            "name": "keras_resnet_tiny",
            "layers": [
              {
                "class_name": "InputLayer",
                "config": { "name": "img", "batch_shape": [1, 2, 2, 2] }
              },
              {
                "class_name": "Conv2D",
                "config": { "name": "conv1", "filters": 2, "kernel_size": [1, 1], "padding": "same", "activation": "relu" },
                "inbound_nodes": [{ "args": [{ "class_name": "__keras_tensor__", "config": { "keras_history": ["img", 0, 0] } }] }]
              },
              {
                "class_name": "Add",
                "config": { "name": "res_add" },
                "inbound_nodes": [{ "args": [
                  { "class_name": "__keras_tensor__", "config": { "keras_history": ["conv1", 0, 0] } },
                  { "class_name": "__keras_tensor__", "config": { "keras_history": ["img", 0, 0] } }
                ] }]
              },
              {
                "class_name": "GlobalAveragePooling2D",
                "config": { "name": "gap" },
                "inbound_nodes": [{ "args": [{ "class_name": "__keras_tensor__", "config": { "keras_history": ["res_add", 0, 0] } }] }]
              }
            ],
            "output_layers": [["gap", 0, 0]]
          }
        }
        """;

        // 1x1x2x2 identity conv kernel + zero bias
        var weights = new Dictionary<string, GlacierTensor>(StringComparer.Ordinal)
        {
            ["conv1/kernel"] = GlacierTensor.FromFloats("conv1/kernel", [1f, 0f, 0f, 1f], 1, 1, 2, 2),
            ["conv1/bias"] = GlacierTensor.FromFloats("conv1/bias", [0f, 0f], 2)
        };

        byte[] zip = KerasModelLoader.CreateKerasArchive(configJson, weights);
        var graph = KerasModelLoader.Load(zip);
        var session = GraphSession.Compile(graph);

        // Input NHWC [1,2,2,2]: ch0 = [1,2,3,4], ch1 = [10,20,30,40]
        // After identity conv+relu + residual add = 2*input -> GAP = [5.0, 50.0]
        var outMap = session.Run(new Dictionary<string, RuntimeTensor>
        {
            ["img"] = RuntimeTensor.FromFloats([1, 10, 2, 20, 3, 30, 4, 40], 1, 2, 2, 2)
        });
        float[] got = outMap.Values.First().AsFloats();
        Assert.Equal([1L, 2L], outMap.Values.First().Shape);
        Assert.Equal([5f, 50f], got);
    }

    private static byte[] BuildMinimalHdf5V2Compact(string datasetName, long[] shape, float[] values)
    {
        // Layout:
        // 0..47: Superblock v2 (48 bytes: sig 8, ver 1, offSize 1, lenSize 1, flags 1, 4*8=32 bytes addrs, 4 chksum)
        // Wait: superblock v2 size: 8(sig) + 1(ver=2) + 1(off=8) + 1(len=8) + 1(flags=0) + 8(base) + 8(sbExt) + 8(eof) + 8(rootObj) + 4(chksum) = 48 bytes!
        const int sbSize = 48;
        const int rootObjOffset = 48;

        // Dataset object header at offset 128:
        // OHDR(4) + ver(1)=2 + flags(1)=0 + chunkSize(1) + msgs + chksum(4)
        byte[] nameBytes = Encoding.UTF8.GetBytes(datasetName);
        int dsObjOffset = 128;

        // Build dataset messages:
        // Msg 1: Dataspace (type=1): ver(1)=2, rank(1)=shape.Length, flags(1)=0, type(1)=0, dims(rank*8)
        byte[] dsMsg = new byte[4 + shape.Length * 8];
        dsMsg[0] = 2; dsMsg[1] = (byte)shape.Length;
        for (int i = 0; i < shape.Length; i++)
            BinaryPrimitives.WriteUInt64LittleEndian(dsMsg.AsSpan(4 + i * 8, 8), (ulong)shape[i]);

        // Msg 2: Datatype (type=3): class=1|ver=1 (0x11), bf0=0x20, bf1=0x00, bf2=0x00, size=4, props(12 bytes)
        byte[] dtMsg = new byte[20];
        dtMsg[0] = 0x11; dtMsg[1] = 0x20;
        BinaryPrimitives.WriteUInt32LittleEndian(dtMsg.AsSpan(4, 4), 4);

        // Msg 3: Data Layout (type=8): ver=3, class=0 (compact), size(2), rawData
        byte[] dlMsg = new byte[4 + values.Length * 4];
        dlMsg[0] = 3; dlMsg[1] = 0;
        BinaryPrimitives.WriteUInt16LittleEndian(dlMsg.AsSpan(2, 2), (ushort)(values.Length * 4));
        for (int i = 0; i < values.Length; i++)
            BinaryPrimitives.WriteSingleLittleEndian(dlMsg.AsSpan(4 + i * 4, 4), values[i]);

        int dsMessagesSize = (4 + dsMsg.Length) + (4 + dtMsg.Length) + (4 + dlMsg.Length);

        // Build Root Group Link message pointing to dsObjOffset:
        // ver(1)=1, flags(1)=0 (1-byte name len, hard link), nameLen(1), name, targetAddr(8)
        byte[] linkMsg = new byte[3 + nameBytes.Length + 8];
        linkMsg[0] = 1; linkMsg[1] = 0; linkMsg[2] = (byte)nameBytes.Length;
        nameBytes.CopyTo(linkMsg.AsSpan(3));
        BinaryPrimitives.WriteUInt64LittleEndian(linkMsg.AsSpan(3 + nameBytes.Length, 8), (ulong)dsObjOffset);

        int rootMsgsSize = 4 + linkMsg.Length;
        int totalSize = dsObjOffset + 7 + dsMessagesSize + 4;
        byte[] buf = new byte[totalSize];

        // Superblock v2
        byte[] sig = [0x89, (byte)'H', (byte)'D', (byte)'F', 0x0D, 0x0A, 0x1A, 0x0A];
        sig.CopyTo(buf.AsSpan(0));
        buf[8] = 2; // version 2
        buf[9] = 8; // offsetSize
        buf[10] = 8; // lengthSize
        buf[11] = 0; // flags
        BinaryPrimitives.WriteUInt64LittleEndian(buf.AsSpan(12, 8), 0); // base
        BinaryPrimitives.WriteUInt64LittleEndian(buf.AsSpan(20, 8), ulong.MaxValue); // sbExt
        BinaryPrimitives.WriteUInt64LittleEndian(buf.AsSpan(28, 8), (ulong)totalSize); // eof
        BinaryPrimitives.WriteUInt64LittleEndian(buf.AsSpan(36, 8), (ulong)rootObjOffset); // root
        _ = sbSize;

        // Root OHDR
        int p = rootObjOffset;
        Encoding.ASCII.GetBytes("OHDR", buf.AsSpan(p, 4));
        buf[p + 4] = 2; buf[p + 5] = 0; buf[p + 6] = (byte)rootMsgsSize;
        p += 7;
        buf[p] = 0x06; // Link
        BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(p + 1, 2), (ushort)linkMsg.Length);
        linkMsg.CopyTo(buf.AsSpan(p + 4));

        // Dataset OHDR
        p = dsObjOffset;
        Encoding.ASCII.GetBytes("OHDR", buf.AsSpan(p, 4));
        buf[p + 4] = 2; buf[p + 5] = 0; buf[p + 6] = (byte)dsMessagesSize;
        p += 7;
        WriteV2Msg(buf, ref p, 0x01, dsMsg);
        WriteV2Msg(buf, ref p, 0x03, dtMsg);
        WriteV2Msg(buf, ref p, 0x08, dlMsg);

        return buf;
    }

    private static void WriteV2Msg(byte[] buf, ref int p, byte type, byte[] payload)
    {
        buf[p] = type;
        BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(p + 1, 2), (ushort)payload.Length);
        buf[p + 3] = 0;
        payload.CopyTo(buf.AsSpan(p + 4));
        p += 4 + payload.Length;
    }
}
