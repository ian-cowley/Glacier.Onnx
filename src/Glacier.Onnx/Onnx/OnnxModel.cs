using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;

namespace Glacier.Onnx.Onnx;

public sealed class OnnxModel
{
    public long IrVersion { get; set; } = 9;
    public List<OnnxOperatorSetId> OpsetImports { get; } = [];
    public string ProducerName { get; set; } = "Glacier.Onnx";
    public string ProducerVersion { get; set; } = "1.0.0";
    public string Domain { get; set; } = string.Empty;
    public long ModelVersion { get; set; } = 1;
    public string DocString { get; set; } = string.Empty;
    public OnnxGraph Graph { get; set; } = new();
    public Dictionary<string, string> MetadataProps { get; } = new(StringComparer.Ordinal);
    public List<OnnxFunction> Functions { get; } = [];
}

public sealed class OnnxFunction
{
    public string Name { get; set; } = string.Empty;
    public string Domain { get; set; } = string.Empty;
    public long SinceVersion { get; set; }
    public string DocString { get; set; } = string.Empty;
    public List<string> Inputs { get; } = [];
    public List<string> Outputs { get; } = [];
    public List<string> Attributes { get; } = [];
    public List<OnnxNode> Nodes { get; } = [];
    public List<OnnxOperatorSetId> OpsetImports { get; } = [];
}

public sealed class OnnxOperatorSetId
{
    public string Domain { get; set; } = string.Empty;
    public long Version { get; set; } = 18;
}

public sealed class OnnxGraph
{
    public string Name { get; set; } = "main_graph";
    public List<OnnxNode> Nodes { get; } = [];
    public List<OnnxTensor> Initializers { get; } = [];
    public List<OnnxValueInfo> Inputs { get; } = [];
    public List<OnnxValueInfo> Outputs { get; } = [];
    public List<OnnxValueInfo> ValueInfo { get; } = [];
    public string DocString { get; set; } = string.Empty;
}

public sealed class OnnxNode
{
    public List<string> Inputs { get; } = [];
    public List<string> Outputs { get; } = [];
    public string Name { get; set; } = string.Empty;
    public string OpType { get; set; } = string.Empty;
    public string Domain { get; set; } = string.Empty;
    public List<OnnxAttribute> Attributes { get; } = [];
    public string DocString { get; set; } = string.Empty;

    public OnnxAttribute? GetAttribute(string name)
        => Attributes.FirstOrDefault(a => string.Equals(a.Name, name, StringComparison.Ordinal));
}

public sealed class OnnxValueInfo
{
    public string Name { get; set; } = string.Empty;
    public OnnxTypeProto? Type { get; set; }
    public string DocString { get; set; } = string.Empty;

    public static OnnxValueInfo CreateTensor(string name, OnnxDataType elemType, params long[] dims)
    {
        var info = new OnnxValueInfo
        {
            Name = name,
            Type = new OnnxTypeProto
            {
                ElemType = elemType
            }
        };
        foreach (long d in dims)
        {
            info.Type.Shape.Add(new OnnxDimension { DimValue = d });
        }
        return info;
    }

    public static OnnxValueInfo CreateSymbolicTensor(string name, OnnxDataType elemType, params (long? value, string? param)[] dims)
    {
        var info = new OnnxValueInfo
        {
            Name = name,
            Type = new OnnxTypeProto { ElemType = elemType }
        };
        foreach (var (value, param) in dims)
        {
            info.Type.Shape.Add(new OnnxDimension { DimValue = value, DimParam = param });
        }
        return info;
    }
}

public sealed class OnnxTypeProto
{
    public OnnxDataType ElemType { get; set; } = OnnxDataType.Float;
    public List<OnnxDimension> Shape { get; } = [];
    public string Denotation { get; set; } = string.Empty;
}

public sealed class OnnxDimension
{
    public long? DimValue { get; set; }
    public string? DimParam { get; set; }
    public string Denotation { get; set; } = string.Empty;
}

public sealed class OnnxAttribute
{
    public string Name { get; set; } = string.Empty;
    public string RefAttrName { get; set; } = string.Empty;
    public string DocString { get; set; } = string.Empty;
    public OnnxAttributeType Type { get; set; } = OnnxAttributeType.Undefined;
    public float FloatValue { get; set; }
    public long IntValue { get; set; }
    public byte[]? StringValue { get; set; }
    public OnnxTensor? TensorValue { get; set; }
    public OnnxGraph? GraphValue { get; set; }
    public OnnxTypeProto? TypeProtoValue { get; set; }
    public List<float> Floats { get; } = [];
    public List<long> Ints { get; } = [];
    public List<byte[]> Strings { get; } = [];
    public List<OnnxTensor> Tensors { get; } = [];
    public List<OnnxGraph> Graphs { get; } = [];
    public List<OnnxTypeProto> TypeProtos { get; } = [];

    public string StringAsUtf8 => StringValue is null ? string.Empty : Encoding.UTF8.GetString(StringValue);

    public static OnnxAttribute Int(string name, long value) => new() { Name = name, Type = OnnxAttributeType.Int, IntValue = value };
    public static OnnxAttribute Float(string name, float value) => new() { Name = name, Type = OnnxAttributeType.Float, FloatValue = value };
    public static OnnxAttribute String(string name, string value) => new() { Name = name, Type = OnnxAttributeType.String, StringValue = Encoding.UTF8.GetBytes(value) };
    public static OnnxAttribute Tensor(string name, OnnxTensor value) => new() { Name = name, Type = OnnxAttributeType.Tensor, TensorValue = value };
    public static OnnxAttribute Graph(string name, OnnxGraph value) => new() { Name = name, Type = OnnxAttributeType.Graph, GraphValue = value };

    public static OnnxAttribute IntsList(string name, params long[] values)
    {
        var attr = new OnnxAttribute { Name = name, Type = OnnxAttributeType.Ints };
        attr.Ints.AddRange(values);
        return attr;
    }

    public static OnnxAttribute FloatsList(string name, params float[] values)
    {
        var attr = new OnnxAttribute { Name = name, Type = OnnxAttributeType.Floats };
        attr.Floats.AddRange(values);
        return attr;
    }

    public static OnnxAttribute StringsList(string name, params string[] values)
    {
        var attr = new OnnxAttribute { Name = name, Type = OnnxAttributeType.Strings };
        foreach (string v in values)
        {
            attr.Strings.Add(Encoding.UTF8.GetBytes(v));
        }
        return attr;
    }
}

public sealed class OnnxTensor
{
    public List<long> Dims { get; } = [];
    public OnnxDataType DataType { get; set; } = OnnxDataType.Float;
    public long? SegmentBegin { get; set; }
    public long? SegmentEnd { get; set; }
    public List<float> FloatData { get; } = [];
    public List<int> Int32Data { get; } = [];
    public List<byte[]> StringData { get; } = [];
    public List<long> Int64Data { get; } = [];
    public string Name { get; set; } = string.Empty;
    public string DocString { get; set; } = string.Empty;
    public byte[] RawData { get; set; } = [];
    public List<double> DoubleData { get; } = [];
    public List<ulong> UInt64Data { get; } = [];
    public Dictionary<string, string> ExternalData { get; } = new(StringComparer.Ordinal);
    public OnnxDataLocation DataLocation { get; set; } = OnnxDataLocation.Default;

    public long ElementCount
    {
        get
        {
            if (Dims.Count == 0)
            {
                return HasData ? 1 : 0;
            }
            long count = 1;
            foreach (long d in Dims)
            {
                count *= d;
            }
            return count;
        }
    }

    private bool HasData =>
        RawData.Length > 0 || FloatData.Count > 0 || Int32Data.Count > 0 ||
        Int64Data.Count > 0 || DoubleData.Count > 0 || UInt64Data.Count > 0 || StringData.Count > 0;

    public static OnnxTensor FromFloats(string name, ReadOnlySpan<float> values, params long[] dims)
    {
        var t = new OnnxTensor
        {
            Name = name,
            DataType = OnnxDataType.Float,
            RawData = new byte[values.Length * sizeof(float)]
        };
        t.Dims.AddRange(dims);
        MemoryMarshal.AsBytes(values).CopyTo(t.RawData);
        return t;
    }

    public static OnnxTensor FromInt64s(string name, ReadOnlySpan<long> values, params long[] dims)
    {
        var t = new OnnxTensor
        {
            Name = name,
            DataType = OnnxDataType.Int64,
            RawData = new byte[values.Length * sizeof(long)]
        };
        t.Dims.AddRange(dims);
        MemoryMarshal.AsBytes(values).CopyTo(t.RawData);
        return t;
    }

    public static OnnxTensor FromInt32s(string name, ReadOnlySpan<int> values, params long[] dims)
    {
        var t = new OnnxTensor
        {
            Name = name,
            DataType = OnnxDataType.Int32,
            RawData = new byte[values.Length * sizeof(int)]
        };
        t.Dims.AddRange(dims);
        MemoryMarshal.AsBytes(values).CopyTo(t.RawData);
        return t;
    }

    public static OnnxTensor FromInt8s(string name, ReadOnlySpan<sbyte> values, params long[] dims)
    {
        var t = new OnnxTensor
        {
            Name = name,
            DataType = OnnxDataType.Int8,
            RawData = new byte[values.Length]
        };
        t.Dims.AddRange(dims);
        MemoryMarshal.AsBytes(values).CopyTo(t.RawData);
        return t;
    }

    public static OnnxTensor FromUInt8s(string name, ReadOnlySpan<byte> values, params long[] dims)
    {
        var t = new OnnxTensor
        {
            Name = name,
            DataType = OnnxDataType.Uint8,
            RawData = values.ToArray()
        };
        t.Dims.AddRange(dims);
        return t;
    }

    public float[] ToFloatArray()
    {
        if (RawData.Length > 0)
        {
            switch (DataType)
            {
                case OnnxDataType.Float:
                {
                    int n = RawData.Length / 4;
                    float[] result = new float[n];
                    for (int i = 0; i < n; i++)
                    {
                        result[i] = BinaryPrimitives.ReadSingleLittleEndian(RawData.AsSpan(i * 4, 4));
                    }
                    return result;
                }
                case OnnxDataType.Double:
                {
                    int n = RawData.Length / 8;
                    float[] result = new float[n];
                    for (int i = 0; i < n; i++)
                    {
                        result[i] = (float)BinaryPrimitives.ReadDoubleLittleEndian(RawData.AsSpan(i * 8, 8));
                    }
                    return result;
                }
                case OnnxDataType.Float16:
                {
                    int n = RawData.Length / 2;
                    float[] result = new float[n];
                    for (int i = 0; i < n; i++)
                    {
                        result[i] = (float)BinaryPrimitives.ReadHalfLittleEndian(RawData.AsSpan(i * 2, 2));
                    }
                    return result;
                }
                case OnnxDataType.BFloat16:
                {
                    int n = RawData.Length / 2;
                    float[] result = new float[n];
                    for (int i = 0; i < n; i++)
                    {
                        ushort bf = BinaryPrimitives.ReadUInt16LittleEndian(RawData.AsSpan(i * 2, 2));
                        result[i] = BitConverter.UInt32BitsToSingle((uint)bf << 16);
                    }
                    return result;
                }
                case OnnxDataType.Int32:
                {
                    int n = RawData.Length / 4;
                    float[] result = new float[n];
                    for (int i = 0; i < n; i++)
                    {
                        result[i] = BinaryPrimitives.ReadInt32LittleEndian(RawData.AsSpan(i * 4, 4));
                    }
                    return result;
                }
                case OnnxDataType.Int64:
                {
                    int n = RawData.Length / 8;
                    float[] result = new float[n];
                    for (int i = 0; i < n; i++)
                    {
                        result[i] = BinaryPrimitives.ReadInt64LittleEndian(RawData.AsSpan(i * 8, 8));
                    }
                    return result;
                }
                case OnnxDataType.Int8:
                {
                    float[] result = new float[RawData.Length];
                    for (int i = 0; i < RawData.Length; i++)
                    {
                        result[i] = (sbyte)RawData[i];
                    }
                    return result;
                }
                case OnnxDataType.Uint8:
                {
                    float[] result = new float[RawData.Length];
                    for (int i = 0; i < RawData.Length; i++)
                    {
                        result[i] = RawData[i];
                    }
                    return result;
                }
                case OnnxDataType.Bool:
                {
                    float[] result = new float[RawData.Length];
                    for (int i = 0; i < RawData.Length; i++)
                    {
                        result[i] = RawData[i] != 0 ? 1f : 0f;
                    }
                    return result;
                }
            }
        }

        if (FloatData.Count > 0)
        {
            return [.. FloatData];
        }
        if (DoubleData.Count > 0)
        {
            return DoubleData.Select(static d => (float)d).ToArray();
        }
        if (Int32Data.Count > 0)
        {
            return Int32Data.Select(static x => (float)x).ToArray();
        }
        if (Int64Data.Count > 0)
        {
            return Int64Data.Select(static x => (float)x).ToArray();
        }
        if (UInt64Data.Count > 0)
        {
            return UInt64Data.Select(static x => (float)x).ToArray();
        }

        return [];
    }

    public long[] ToInt64Array()
    {
        if (RawData.Length > 0)
        {
            if (DataType == OnnxDataType.Int64)
            {
                int n = RawData.Length / 8;
                long[] result = new long[n];
                for (int i = 0; i < n; i++)
                {
                    result[i] = BinaryPrimitives.ReadInt64LittleEndian(RawData.AsSpan(i * 8, 8));
                }
                return result;
            }
            if (DataType == OnnxDataType.Int32)
            {
                int n = RawData.Length / 4;
                long[] result = new long[n];
                for (int i = 0; i < n; i++)
                {
                    result[i] = BinaryPrimitives.ReadInt32LittleEndian(RawData.AsSpan(i * 4, 4));
                }
                return result;
            }
        }
        if (Int64Data.Count > 0)
        {
            return [.. Int64Data];
        }
        if (Int32Data.Count > 0)
        {
            return Int32Data.Select(static x => (long)x).ToArray();
        }
        return [];
    }

    public byte[] ToRawBytes()
    {
        if (RawData.Length > 0)
        {
            return RawData;
        }
        if (FloatData.Count > 0)
        {
            byte[] bytes = new byte[FloatData.Count * 4];
            for (int i = 0; i < FloatData.Count; i++)
            {
                BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * 4, 4), FloatData[i]);
            }
            return bytes;
        }
        if (Int32Data.Count > 0)
        {
            if (DataType is OnnxDataType.Int8 or OnnxDataType.Uint8 or OnnxDataType.Bool)
            {
                byte[] bytes = new byte[Int32Data.Count];
                for (int i = 0; i < Int32Data.Count; i++)
                {
                    bytes[i] = unchecked((byte)Int32Data[i]);
                }
                return bytes;
            }
            if (DataType == OnnxDataType.Float16 || DataType == OnnxDataType.BFloat16 || DataType == OnnxDataType.Int16 || DataType == OnnxDataType.Uint16)
            {
                byte[] bytes = new byte[Int32Data.Count * 2];
                for (int i = 0; i < Int32Data.Count; i++)
                {
                    BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(i * 2, 2), unchecked((ushort)Int32Data[i]));
                }
                return bytes;
            }
            {
                byte[] bytes = new byte[Int32Data.Count * 4];
                for (int i = 0; i < Int32Data.Count; i++)
                {
                    BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(i * 4, 4), Int32Data[i]);
                }
                return bytes;
            }
        }
        if (Int64Data.Count > 0)
        {
            byte[] bytes = new byte[Int64Data.Count * 8];
            for (int i = 0; i < Int64Data.Count; i++)
            {
                BinaryPrimitives.WriteInt64LittleEndian(bytes.AsSpan(i * 8, 8), Int64Data[i]);
            }
            return bytes;
        }
        if (DoubleData.Count > 0)
        {
            byte[] bytes = new byte[DoubleData.Count * 8];
            for (int i = 0; i < DoubleData.Count; i++)
            {
                BinaryPrimitives.WriteDoubleLittleEndian(bytes.AsSpan(i * 8, 8), DoubleData[i]);
            }
            return bytes;
        }
        return [];
    }
}
