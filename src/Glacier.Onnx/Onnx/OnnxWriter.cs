using System.Runtime.InteropServices;
using Glacier.Onnx.Protobuf;

namespace Glacier.Onnx.Onnx;

/// <summary>
/// Pure C# Native AOT binary ONNX (.onnx ModelProto) writer/exporter.
/// </summary>
public static class OnnxWriter
{
    public static byte[] Write(OnnxModel model)
    {
        var writer = new ProtobufWriter(8192);
        WriteModel(writer, model);
        return writer.ToArray();
    }

    public static void Write(OnnxModel model, Stream stream)
    {
        byte[] bytes = Write(model);
        stream.Write(bytes, 0, bytes.Length);
    }

    public static void WriteFile(OnnxModel model, string path)
    {
        byte[] bytes = Write(model);
        File.WriteAllBytes(path, bytes);
    }

    private static void WriteModel(ProtobufWriter w, OnnxModel model)
    {
        if (model.IrVersion != 0) w.WriteInt64Field(1, model.IrVersion);
        if (!string.IsNullOrEmpty(model.ProducerName)) w.WriteStringField(2, model.ProducerName);
        if (!string.IsNullOrEmpty(model.ProducerVersion)) w.WriteStringField(3, model.ProducerVersion);
        if (!string.IsNullOrEmpty(model.Domain)) w.WriteStringField(4, model.Domain);
        if (model.ModelVersion != 0) w.WriteInt64Field(5, model.ModelVersion);
        if (!string.IsNullOrEmpty(model.DocString)) w.WriteStringField(6, model.DocString);
        w.WriteMessageField(7, sub => WriteGraph(sub, model.Graph));
        foreach (var opset in model.OpsetImports)
        {
            w.WriteMessageField(8, sub =>
            {
                if (!string.IsNullOrEmpty(opset.Domain)) sub.WriteStringField(1, opset.Domain);
                if (opset.Version != 0) sub.WriteInt64Field(2, opset.Version);
            });
        }
        foreach (var kvp in model.MetadataProps)
        {
            w.WriteMessageField(14, sub =>
            {
                sub.WriteStringField(1, kvp.Key);
                sub.WriteStringField(2, kvp.Value);
            });
        }
    }

    public static void WriteGraph(ProtobufWriter w, OnnxGraph graph)
    {
        foreach (var node in graph.Nodes)
        {
            w.WriteMessageField(1, sub => WriteNode(sub, node));
        }
        if (!string.IsNullOrEmpty(graph.Name)) w.WriteStringField(2, graph.Name);
        foreach (var init in graph.Initializers)
        {
            w.WriteMessageField(5, sub => WriteTensor(sub, init));
        }
        if (!string.IsNullOrEmpty(graph.DocString)) w.WriteStringField(10, graph.DocString);
        foreach (var inp in graph.Inputs)
        {
            w.WriteMessageField(11, sub => WriteValueInfo(sub, inp));
        }
        foreach (var outp in graph.Outputs)
        {
            w.WriteMessageField(12, sub => WriteValueInfo(sub, outp));
        }
        foreach (var vi in graph.ValueInfo)
        {
            w.WriteMessageField(13, sub => WriteValueInfo(sub, vi));
        }
    }

    private static void WriteNode(ProtobufWriter w, OnnxNode node)
    {
        foreach (string inp in node.Inputs) w.WriteStringField(1, inp);
        foreach (string outp in node.Outputs) w.WriteStringField(2, outp);
        if (!string.IsNullOrEmpty(node.Name)) w.WriteStringField(3, node.Name);
        if (!string.IsNullOrEmpty(node.OpType)) w.WriteStringField(4, node.OpType);
        foreach (var attr in node.Attributes)
        {
            w.WriteMessageField(5, sub => WriteAttribute(sub, attr));
        }
        if (!string.IsNullOrEmpty(node.DocString)) w.WriteStringField(6, node.DocString);
        if (!string.IsNullOrEmpty(node.Domain)) w.WriteStringField(7, node.Domain);
    }

    private static void WriteAttribute(ProtobufWriter w, OnnxAttribute attr)
    {
        if (!string.IsNullOrEmpty(attr.Name)) w.WriteStringField(1, attr.Name);
        switch (attr.Type)
        {
            case OnnxAttributeType.Float:
                w.WriteFloatField(2, attr.FloatValue);
                break;
            case OnnxAttributeType.Int:
                w.WriteInt64Field(3, attr.IntValue);
                break;
            case OnnxAttributeType.String:
                if (attr.StringValue is not null) w.WriteBytesField(4, attr.StringValue);
                break;
            case OnnxAttributeType.Tensor:
                if (attr.TensorValue is not null) w.WriteMessageField(5, sub => WriteTensor(sub, attr.TensorValue));
                break;
            case OnnxAttributeType.Graph:
                if (attr.GraphValue is not null) w.WriteMessageField(6, sub => WriteGraph(sub, attr.GraphValue));
                break;
            case OnnxAttributeType.Floats:
                w.WritePackedFloatField(7, CollectionsMarshal.AsSpan(attr.Floats));
                break;
            case OnnxAttributeType.Ints:
                w.WritePackedInt64Field(8, CollectionsMarshal.AsSpan(attr.Ints));
                break;
            case OnnxAttributeType.Strings:
                foreach (byte[] s in attr.Strings) w.WriteBytesField(9, s);
                break;
            case OnnxAttributeType.Tensors:
                foreach (var t in attr.Tensors) w.WriteMessageField(10, sub => WriteTensor(sub, t));
                break;
            case OnnxAttributeType.Graphs:
                foreach (var g in attr.Graphs) w.WriteMessageField(11, sub => WriteGraph(sub, g));
                break;
            case OnnxAttributeType.TypeProto:
                if (attr.TypeProtoValue is not null) w.WriteMessageField(14, sub => WriteTypeProto(sub, attr.TypeProtoValue));
                break;
            case OnnxAttributeType.TypeProtos:
                foreach (var tp in attr.TypeProtos) w.WriteMessageField(15, sub => WriteTypeProto(sub, tp));
                break;
        }
        if (!string.IsNullOrEmpty(attr.DocString)) w.WriteStringField(13, attr.DocString);
        if (attr.Type != OnnxAttributeType.Undefined) w.WriteInt32Field(20, (int)attr.Type);
        if (!string.IsNullOrEmpty(attr.RefAttrName)) w.WriteStringField(21, attr.RefAttrName);
    }

    public static void WriteTensor(ProtobufWriter w, OnnxTensor tensor)
    {
        if (tensor.Dims.Count > 0) w.WritePackedInt64Field(1, CollectionsMarshal.AsSpan(tensor.Dims));
        if (tensor.DataType != OnnxDataType.Undefined) w.WriteInt32Field(2, (int)tensor.DataType);
        if (tensor.SegmentBegin.HasValue || tensor.SegmentEnd.HasValue)
        {
            w.WriteMessageField(3, sub =>
            {
                if (tensor.SegmentBegin.HasValue) sub.WriteInt64Field(1, tensor.SegmentBegin.Value);
                if (tensor.SegmentEnd.HasValue) sub.WriteInt64Field(2, tensor.SegmentEnd.Value);
            });
        }
        if (tensor.FloatData.Count > 0) w.WritePackedFloatField(4, CollectionsMarshal.AsSpan(tensor.FloatData));
        if (tensor.Int32Data.Count > 0) w.WritePackedInt32Field(5, CollectionsMarshal.AsSpan(tensor.Int32Data));
        foreach (byte[] s in tensor.StringData) w.WriteBytesField(6, s);
        if (tensor.Int64Data.Count > 0) w.WritePackedInt64Field(7, CollectionsMarshal.AsSpan(tensor.Int64Data));
        if (!string.IsNullOrEmpty(tensor.Name)) w.WriteStringField(8, tensor.Name);
        if (tensor.RawData.Length > 0) w.WriteBytesField(9, tensor.RawData);
        if (tensor.DoubleData.Count > 0) w.WritePackedDoubleField(10, CollectionsMarshal.AsSpan(tensor.DoubleData));
        if (tensor.UInt64Data.Count > 0) w.WritePackedUInt64Field(11, CollectionsMarshal.AsSpan(tensor.UInt64Data));
        if (!string.IsNullOrEmpty(tensor.DocString)) w.WriteStringField(12, tensor.DocString);
        foreach (var kvp in tensor.ExternalData)
        {
            w.WriteMessageField(13, sub =>
            {
                sub.WriteStringField(1, kvp.Key);
                sub.WriteStringField(2, kvp.Value);
            });
        }
        if (tensor.DataLocation != OnnxDataLocation.Default) w.WriteInt32Field(14, (int)tensor.DataLocation);
    }

    private static void WriteValueInfo(ProtobufWriter w, OnnxValueInfo info)
    {
        if (!string.IsNullOrEmpty(info.Name)) w.WriteStringField(1, info.Name);
        if (info.Type is not null) w.WriteMessageField(2, sub => WriteTypeProto(sub, info.Type));
        if (!string.IsNullOrEmpty(info.DocString)) w.WriteStringField(3, info.DocString);
    }

    private static void WriteTypeProto(ProtobufWriter w, OnnxTypeProto tp)
    {
        w.WriteMessageField(1, sub =>
        {
            sub.WriteInt32Field(1, (int)tp.ElemType);
            sub.WriteMessageField(2, shapeW =>
            {
                foreach (var dim in tp.Shape)
                {
                    shapeW.WriteMessageField(1, dimW =>
                    {
                        if (dim.DimValue.HasValue) dimW.WriteInt64Field(1, dim.DimValue.Value);
                        else if (dim.DimParam is not null) dimW.WriteStringField(2, dim.DimParam);
                        if (!string.IsNullOrEmpty(dim.Denotation)) dimW.WriteStringField(3, dim.Denotation);
                    });
                }
            });
        });
        if (!string.IsNullOrEmpty(tp.Denotation)) w.WriteStringField(6, tp.Denotation);
    }
}
