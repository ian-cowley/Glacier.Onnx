using System.Runtime.InteropServices;
using Glacier.Onnx.Protobuf;

namespace Glacier.Onnx.TensorFlow;

/// <summary>
/// Pure C# Native AOT TensorFlow GraphDef &amp; SavedModel (.pb) binary Protobuf writer.
/// </summary>
public static class TfGraphDefWriter
{
    public static byte[] WriteGraphDef(TfGraphDef gd)
    {
        var w = new ProtobufWriter(4096);
        WriteGraphDefInternal(w, gd);
        return w.ToArray();
    }

    public static byte[] WriteSavedModel(TfSavedModel sm)
    {
        var w = new ProtobufWriter(4096);
        w.WriteInt64Field(1, sm.SchemaVersion);
        foreach (var mg in sm.MetaGraphs)
        {
            w.WriteMessageField(2, sub =>
            {
                sub.WriteMessageField(2, gw => WriteGraphDefInternal(gw, mg.GraphDef));
            });
        }
        return w.ToArray();
    }

    private static void WriteGraphDefInternal(ProtobufWriter w, TfGraphDef gd)
    {
        foreach (var node in gd.Nodes)
        {
            w.WriteMessageField(1, sub => WriteNodeDef(sub, node));
        }
        if (gd.ProducerVersion != 0 || gd.MinConsumerVersion != 0)
        {
            w.WriteMessageField(4, sub =>
            {
                if (gd.ProducerVersion != 0) sub.WriteInt32Field(1, gd.ProducerVersion);
                if (gd.MinConsumerVersion != 0) sub.WriteInt32Field(2, gd.MinConsumerVersion);
            });
        }
    }

    private static void WriteNodeDef(ProtobufWriter w, TfNodeDef node)
    {
        if (!string.IsNullOrEmpty(node.Name)) w.WriteStringField(1, node.Name);
        if (!string.IsNullOrEmpty(node.Op)) w.WriteStringField(2, node.Op);
        foreach (string inp in node.Inputs) w.WriteStringField(3, inp);
        if (!string.IsNullOrEmpty(node.Device)) w.WriteStringField(4, node.Device);
        foreach (var kvp in node.Attrs)
        {
            w.WriteMessageField(5, sub =>
            {
                sub.WriteStringField(1, kvp.Key);
                sub.WriteMessageField(2, av => WriteAttrValue(av, kvp.Value));
            });
        }
    }

    private static void WriteAttrValue(ProtobufWriter w, TfAttrValue val)
    {
        if (val.ListValue is { } list)
        {
            w.WriteMessageField(1, sub =>
            {
                foreach (byte[] s in list.Strings) sub.WriteBytesField(2, s);
                if (list.Ints.Count > 0) sub.WritePackedInt64Field(3, CollectionsMarshal.AsSpan(list.Ints));
                if (list.Floats.Count > 0) sub.WritePackedFloatField(4, CollectionsMarshal.AsSpan(list.Floats));
                foreach (bool b in list.Bools) sub.WriteBoolField(5, b);
                foreach (var dt in list.Types) sub.WriteInt32Field(6, (int)dt);
                foreach (var sh in list.Shapes) sub.WriteMessageField(7, sw => WriteTensorShape(sw, sh));
            });
        }
        if (val.BytesValue is not null) w.WriteBytesField(2, val.BytesValue);
        if (val.IntValue.HasValue) w.WriteInt64Field(3, val.IntValue.Value);
        if (val.FloatValue.HasValue) w.WriteFloatField(4, val.FloatValue.Value);
        if (val.BoolValue.HasValue) w.WriteBoolField(5, val.BoolValue.Value);
        if (val.TypeValue.HasValue) w.WriteInt32Field(6, (int)val.TypeValue.Value);
        if (val.ShapeValue is not null) w.WriteMessageField(7, sw => WriteTensorShape(sw, val.ShapeValue));
        if (val.TensorValue is not null) w.WriteMessageField(8, tw => WriteTensorProto(tw, val.TensorValue));
    }

    private static void WriteTensorShape(ProtobufWriter w, TfTensorShape shape)
    {
        foreach (long d in shape.Dims)
        {
            w.WriteMessageField(2, dw => dw.WriteInt64Field(1, d));
        }
        if (shape.UnknownRank) w.WriteBoolField(3, true);
    }

    private static void WriteTensorProto(ProtobufWriter w, TfTensorProto t)
    {
        w.WriteInt32Field(1, (int)t.DType);
        w.WriteMessageField(2, sw => WriteTensorShape(sw, t.Shape));
        if (t.VersionNumber != 0) w.WriteInt32Field(3, t.VersionNumber);
        if (t.TensorContent.Length > 0) w.WriteBytesField(4, t.TensorContent);
        if (t.FloatVal.Count > 0) w.WritePackedFloatField(5, CollectionsMarshal.AsSpan(t.FloatVal));
        if (t.DoubleVal.Count > 0) w.WritePackedDoubleField(6, CollectionsMarshal.AsSpan(t.DoubleVal));
        if (t.IntVal.Count > 0) w.WritePackedInt32Field(7, CollectionsMarshal.AsSpan(t.IntVal));
        foreach (byte[] s in t.StringVal) w.WriteBytesField(8, s);
        if (t.Int64Val.Count > 0) w.WritePackedInt64Field(10, CollectionsMarshal.AsSpan(t.Int64Val));
        foreach (bool b in t.BoolVal) w.WriteBoolField(11, b);
    }
}
