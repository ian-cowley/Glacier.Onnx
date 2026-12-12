using Glacier.Onnx.Protobuf;

namespace Glacier.Onnx.TensorFlow;

/// <summary>
/// Pure C# Native AOT TensorFlow GraphDef and SavedModel (.pb) binary Protobuf parser.
/// </summary>
public static class TfGraphDefParser
{
    public static TfGraphDef ParseGraphDefFile(string path) => ParseGraphDef(File.ReadAllBytes(path));

    public static TfGraphDef ParseGraphDef(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        var gd = new TfGraphDef();
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 1:
                    gd.Nodes.Add(ParseNodeDef(reader.ReadBytesSpan()));
                    break;
                case 3:
                    gd.ProducerVersion = reader.ReadInt32();
                    break;
                case 4:
                {
                    var vr = new ProtobufReader(reader.ReadBytesSpan());
                    while (vr.TryReadTag(out int vf, out ProtobufWireType vwt))
                    {
                        if (vf == 1) gd.ProducerVersion = vr.ReadInt32();
                        else if (vf == 2) gd.MinConsumerVersion = vr.ReadInt32();
                        else vr.SkipField(vwt);
                    }
                    break;
                }
                default:
                    reader.SkipField(wireType);
                    break;
            }
        }
        return gd;
    }

    public static TfSavedModel ParseSavedModel(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        var sm = new TfSavedModel();
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 1:
                    sm.SchemaVersion = reader.ReadInt64();
                    break;
                case 2:
                {
                    var mgReader = new ProtobufReader(reader.ReadBytesSpan());
                    var mg = new TfMetaGraphDef();
                    while (mgReader.TryReadTag(out int mf, out ProtobufWireType mwt))
                    {
                        if (mf == 2) mg.GraphDef = ParseGraphDef(mgReader.ReadBytesSpan());
                        else mgReader.SkipField(mwt);
                    }
                    sm.MetaGraphs.Add(mg);
                    break;
                }
                default:
                    reader.SkipField(wireType);
                    break;
            }
        }
        return sm;
    }

    /// <summary>
    /// Auto-detects whether a .pb file is a SavedModel or a raw GraphDef and returns the primary GraphDef.
    /// </summary>
    public static TfGraphDef ParseAuto(ReadOnlySpan<byte> data)
    {
        // Peek first tag: SavedModel has field 1 as varint (schema_version) or field 2 as length-delimited MetaGraphDef;
        // GraphDef has field 1 as length-delimited NodeDef.
        var peek = new ProtobufReader(data);
        if (peek.TryReadTag(out int firstField, out ProtobufWireType firstWire))
        {
            if (firstField == 1 && firstWire == ProtobufWireType.Varint)
            {
                var sm = ParseSavedModel(data);
                if (sm.MetaGraphs.Count > 0)
                {
                    return sm.MetaGraphs[0].GraphDef;
                }
            }
        }
        var gd = ParseGraphDef(data);
        if (gd.Nodes.Count == 0)
        {
            var sm = ParseSavedModel(data);
            if (sm.MetaGraphs.Count > 0)
            {
                return sm.MetaGraphs[0].GraphDef;
            }
        }
        return gd;
    }

    private static TfNodeDef ParseNodeDef(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        var node = new TfNodeDef();
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 1: node.Name = reader.ReadString(); break;
                case 2: node.Op = reader.ReadString(); break;
                case 3: node.Inputs.Add(reader.ReadString()); break;
                case 4: node.Device = reader.ReadString(); break;
                case 5:
                {
                    var entryReader = new ProtobufReader(reader.ReadBytesSpan());
                    string key = string.Empty;
                    TfAttrValue? val = null;
                    while (entryReader.TryReadTag(out int ef, out ProtobufWireType ewt))
                    {
                        if (ef == 1) key = entryReader.ReadString();
                        else if (ef == 2) val = ParseAttrValue(entryReader.ReadBytesSpan());
                        else entryReader.SkipField(ewt);
                    }
                    if (!string.IsNullOrEmpty(key) && val is not null)
                    {
                        node.Attrs[key] = val;
                    }
                    break;
                }
                default: reader.SkipField(wireType); break;
            }
        }
        return node;
    }

    private static TfAttrValue ParseAttrValue(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        var attr = new TfAttrValue();
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 1: attr.ListValue = ParseAttrListValue(reader.ReadBytesSpan()); break;
                case 2: attr.BytesValue = reader.ReadBytes(); break;
                case 3: attr.IntValue = reader.ReadInt64(); break;
                case 4: attr.FloatValue = reader.ReadFloat(); break;
                case 5: attr.BoolValue = reader.ReadBool(); break;
                case 6: attr.TypeValue = (TfDataType)reader.ReadInt32(); break;
                case 7: attr.ShapeValue = ParseTensorShape(reader.ReadBytesSpan()); break;
                case 8: attr.TensorValue = ParseTensorProto(reader.ReadBytesSpan()); break;
                default: reader.SkipField(wireType); break;
            }
        }
        return attr;
    }

    private static TfAttrListValue ParseAttrListValue(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        var list = new TfAttrListValue();
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 2: list.Strings.Add(reader.ReadBytes()); break;
                case 3: reader.ReadRepeatedInt64(wireType, list.Ints); break;
                case 4: reader.ReadRepeatedFloat(wireType, list.Floats); break;
                case 5:
                    if (wireType == ProtobufWireType.LengthDelimited)
                    {
                        var sub = new ProtobufReader(reader.ReadBytesSpan());
                        while (!sub.IsAtEnd) list.Bools.Add(sub.ReadBool());
                    }
                    else
                    {
                        list.Bools.Add(reader.ReadBool());
                    }
                    break;
                case 6:
                    if (wireType == ProtobufWireType.LengthDelimited)
                    {
                        var sub = new ProtobufReader(reader.ReadBytesSpan());
                        while (!sub.IsAtEnd) list.Types.Add((TfDataType)sub.ReadInt32());
                    }
                    else
                    {
                        list.Types.Add((TfDataType)reader.ReadInt32());
                    }
                    break;
                case 7: list.Shapes.Add(ParseTensorShape(reader.ReadBytesSpan())); break;
                default: reader.SkipField(wireType); break;
            }
        }
        return list;
    }

    private static TfTensorShape ParseTensorShape(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        var shape = new TfTensorShape();
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 2:
                {
                    var dr = new ProtobufReader(reader.ReadBytesSpan());
                    long size = 0;
                    while (dr.TryReadTag(out int df, out ProtobufWireType dwt))
                    {
                        if (df == 1) size = dr.ReadInt64();
                        else dr.SkipField(dwt);
                    }
                    shape.Dims.Add(size);
                    break;
                }
                case 3: shape.UnknownRank = reader.ReadBool(); break;
                default: reader.SkipField(wireType); break;
            }
        }
        return shape;
    }

    private static TfTensorProto ParseTensorProto(ReadOnlySpan<byte> data)
    {
        var reader = new ProtobufReader(data);
        var tensor = new TfTensorProto();
        while (reader.TryReadTag(out int field, out ProtobufWireType wireType))
        {
            switch (field)
            {
                case 1: tensor.DType = (TfDataType)reader.ReadInt32(); break;
                case 2: tensor.Shape = ParseTensorShape(reader.ReadBytesSpan()); break;
                case 3: tensor.VersionNumber = reader.ReadInt32(); break;
                case 4: tensor.TensorContent = reader.ReadBytes(); break;
                case 5: reader.ReadRepeatedFloat(wireType, tensor.FloatVal); break;
                case 6: reader.ReadRepeatedDouble(wireType, tensor.DoubleVal); break;
                case 7: reader.ReadRepeatedInt32(wireType, tensor.IntVal); break;
                case 8: tensor.StringVal.Add(reader.ReadBytes()); break;
                case 10: reader.ReadRepeatedInt64(wireType, tensor.Int64Val); break;
                case 11:
                    if (wireType == ProtobufWireType.LengthDelimited)
                    {
                        var sub = new ProtobufReader(reader.ReadBytesSpan());
                        while (!sub.IsAtEnd) tensor.BoolVal.Add(sub.ReadBool());
                    }
                    else
                    {
                        tensor.BoolVal.Add(reader.ReadBool());
                    }
                    break;
                default: reader.SkipField(wireType); break;
            }
        }
        return tensor;
    }
}
