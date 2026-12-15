using Glacier.Onnx.Protobuf;

namespace Glacier.Onnx.Onnx;

/// <summary>
/// Pure C# Native AOT binary ONNX (.onnx ModelProto) parser.
/// </summary>
public static class OnnxParser
{
    public static OnnxModel ParseFile(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        return Parse(bytes);
    }

    public static OnnxModel Parse(Stream stream)
    {
        using var ms = new MemoryStream();
        stream.CopyTo(ms);
        return Parse(ms.ToArray());
    }

    public static OnnxModel Parse(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        var model = new OnnxModel();
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 1:
                    model.IrVersion = reader.ReadInt64();
                    break;
                case 2:
                    model.ProducerName = reader.ReadString();
                    break;
                case 3:
                    model.ProducerVersion = reader.ReadString();
                    break;
                case 4:
                    model.Domain = reader.ReadString();
                    break;
                case 5:
                    model.ModelVersion = reader.ReadInt64();
                    break;
                case 6:
                    model.DocString = reader.ReadString();
                    break;
                case 7:
                    model.Graph = ParseGraph(reader.ReadBytesSpan());
                    break;
                case 8:
                    model.OpsetImports.Add(ParseOpsetId(reader.ReadBytesSpan()));
                    break;
                case 14:
                    var (k, v) = ParseStringStringEntry(reader.ReadBytesSpan());
                    model.MetadataProps[k] = v;
                    break;
                case 20:
                    model.Functions.Add(ParseFunction(reader.ReadBytesSpan()));
                    break;
                default:
                    reader.SkipField(wireType);
                    break;
            }
        }
        return model;
    }

    private static OnnxFunction ParseFunction(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        var fn = new OnnxFunction();
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 1: fn.Name = reader.ReadString(); break;
                case 4: fn.Inputs.Add(reader.ReadString()); break;
                case 5: fn.Outputs.Add(reader.ReadString()); break;
                case 6: fn.Attributes.Add(reader.ReadString()); break;
                case 7: fn.Nodes.Add(ParseNode(reader.ReadBytesSpan())); break;
                case 8: fn.DocString = reader.ReadString(); break;
                case 9: fn.OpsetImports.Add(ParseOpsetId(reader.ReadBytesSpan())); break;
                case 10: fn.Domain = reader.ReadString(); break;
                case 12: fn.SinceVersion = reader.ReadInt64(); break;
                default: reader.SkipField(wireType); break;
            }
        }
        return fn;
    }

    private static OnnxOperatorSetId ParseOpsetId(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        var opset = new OnnxOperatorSetId();
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 1: opset.Domain = reader.ReadString(); break;
                case 2: opset.Version = reader.ReadInt64(); break;
                default: reader.SkipField(wireType); break;
            }
        }
        return opset;
    }

    private static (string Key, string Value) ParseStringStringEntry(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        string key = string.Empty;
        string value = string.Empty;
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 1: key = reader.ReadString(); break;
                case 2: value = reader.ReadString(); break;
                default: reader.SkipField(wireType); break;
            }
        }
        return (key, value);
    }

    public static OnnxGraph ParseGraph(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        var graph = new OnnxGraph();
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 1: graph.Nodes.Add(ParseNode(reader.ReadBytesSpan())); break;
                case 2: graph.Name = reader.ReadString(); break;
                case 5: graph.Initializers.Add(ParseTensor(reader.ReadBytesSpan())); break;
                case 10: graph.DocString = reader.ReadString(); break;
                case 11: graph.Inputs.Add(ParseValueInfo(reader.ReadBytesSpan())); break;
                case 12: graph.Outputs.Add(ParseValueInfo(reader.ReadBytesSpan())); break;
                case 13: graph.ValueInfo.Add(ParseValueInfo(reader.ReadBytesSpan())); break;
                default: reader.SkipField(wireType); break;
            }
        }
        return graph;
    }

    private static OnnxNode ParseNode(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        var node = new OnnxNode();
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 1: node.Inputs.Add(reader.ReadString()); break;
                case 2: node.Outputs.Add(reader.ReadString()); break;
                case 3: node.Name = reader.ReadString(); break;
                case 4: node.OpType = reader.ReadString(); break;
                case 5: node.Attributes.Add(ParseAttribute(reader.ReadBytesSpan())); break;
                case 6: node.DocString = reader.ReadString(); break;
                case 7: node.Domain = reader.ReadString(); break;
                default: reader.SkipField(wireType); break;
            }
        }
        return node;
    }

    private static OnnxAttribute ParseAttribute(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        var attr = new OnnxAttribute();
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 1: attr.Name = reader.ReadString(); break;
                case 2: attr.FloatValue = reader.ReadFloat(); break;
                case 3: attr.IntValue = reader.ReadInt64(); break;
                case 4: attr.StringValue = reader.ReadBytes(); break;
                case 5: attr.TensorValue = ParseTensor(reader.ReadBytesSpan()); break;
                case 6: attr.GraphValue = ParseGraph(reader.ReadBytesSpan()); break;
                case 7: reader.ReadRepeatedFloat(wireType, attr.Floats); break;
                case 8: reader.ReadRepeatedInt64(wireType, attr.Ints); break;
                case 9: attr.Strings.Add(reader.ReadBytes()); break;
                case 10: attr.Tensors.Add(ParseTensor(reader.ReadBytesSpan())); break;
                case 11: attr.Graphs.Add(ParseGraph(reader.ReadBytesSpan())); break;
                case 13: attr.DocString = reader.ReadString(); break;
                case 14: attr.TypeProtoValue = ParseTypeProto(reader.ReadBytesSpan()); break;
                case 15: attr.TypeProtos.Add(ParseTypeProto(reader.ReadBytesSpan())); break;
                case 20: attr.Type = (OnnxAttributeType)reader.ReadInt32(); break;
                case 21: attr.RefAttrName = reader.ReadString(); break;
                default: reader.SkipField(wireType); break;
            }
        }

        if (attr.Type == OnnxAttributeType.Undefined)
        {
            if (attr.Ints.Count > 0) attr.Type = OnnxAttributeType.Ints;
            else if (attr.Floats.Count > 0) attr.Type = OnnxAttributeType.Floats;
            else if (attr.Strings.Count > 0) attr.Type = OnnxAttributeType.Strings;
            else if (attr.TensorValue is not null) attr.Type = OnnxAttributeType.Tensor;
            else if (attr.GraphValue is not null) attr.Type = OnnxAttributeType.Graph;
            else if (attr.StringValue is not null) attr.Type = OnnxAttributeType.String;
        }
        return attr;
    }

    public static OnnxTensor ParseTensor(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        var tensor = new OnnxTensor();
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 1: reader.ReadRepeatedInt64(wireType, tensor.Dims); break;
                case 2: tensor.DataType = (OnnxDataType)reader.ReadInt32(); break;
                case 3:
                {
                    var segReader = new ProtobufReader(reader.ReadBytesSpan());
                    while (segReader.TryReadTag(out int sf, out ProtobufWireType swt))
                    {
                        if (sf == 1) tensor.SegmentBegin = segReader.ReadInt64();
                        else if (sf == 2) tensor.SegmentEnd = segReader.ReadInt64();
                        else segReader.SkipField(swt);
                    }
                    break;
                }
                case 4: reader.ReadRepeatedFloat(wireType, tensor.FloatData); break;
                case 5: reader.ReadRepeatedInt32(wireType, tensor.Int32Data); break;
                case 6: tensor.StringData.Add(reader.ReadBytes()); break;
                case 7: reader.ReadRepeatedInt64(wireType, tensor.Int64Data); break;
                case 8: tensor.Name = reader.ReadString(); break;
                case 9: tensor.RawData = reader.ReadBytes(); break;
                case 10: reader.ReadRepeatedDouble(wireType, tensor.DoubleData); break;
                case 11: reader.ReadRepeatedUInt64(wireType, tensor.UInt64Data); break;
                case 12: tensor.DocString = reader.ReadString(); break;
                case 13:
                {
                    var (k, v) = ParseStringStringEntry(reader.ReadBytesSpan());
                    tensor.ExternalData[k] = v;
                    break;
                }
                case 14: tensor.DataLocation = (OnnxDataLocation)reader.ReadInt32(); break;
                default: reader.SkipField(wireType); break;
            }
        }
        return tensor;
    }

    private static OnnxValueInfo ParseValueInfo(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        var info = new OnnxValueInfo();
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 1: info.Name = reader.ReadString(); break;
                case 2: info.Type = ParseTypeProto(reader.ReadBytesSpan()); break;
                case 3: info.DocString = reader.ReadString(); break;
                default: reader.SkipField(wireType); break;
            }
        }
        return info;
    }

    private static OnnxTypeProto ParseTypeProto(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        var tp = new OnnxTypeProto();
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 1:
                {
                    var tReader = new ProtobufReader(reader.ReadBytesSpan());
                    while (tReader.TryReadTag(out int tf, out ProtobufWireType twt))
                    {
                        switch (tf)
                        {
                            case 1: tp.ElemType = (OnnxDataType)tReader.ReadInt32(); break;
                            case 2: ParseTensorShape(tReader.ReadBytesSpan(), tp.Shape); break;
                            default: tReader.SkipField(twt); break;
                        }
                    }
                    break;
                }
                case 6: tp.Denotation = reader.ReadString(); break;
                default: reader.SkipField(wireType); break;
            }
        }
        return tp;
    }

    private static void ParseTensorShape(ReadOnlySpan<byte> data, List<OnnxDimension> dims)
    {
        var reader = new ProtobufReader(data);
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            if (field == 1)
            {
                var dReader = new ProtobufReader(reader.ReadBytesSpan());
                var dim = new OnnxDimension();
                while (dReader.TryReadTag(out int df, out ProtobufWireType dwt))
                {
                    switch (df)
                    {
                        case 1: dim.DimValue = dReader.ReadInt64(); break;
                        case 2: dim.DimParam = dReader.ReadString(); break;
                        case 3: dim.Denotation = dReader.ReadString(); break;
                        default: dReader.SkipField(dwt); break;
                    }
                }
                dims.Add(dim);
            }
            else
            {
                reader.SkipField(wireType);
            }
        }
    }
}
