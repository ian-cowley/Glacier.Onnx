using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;

namespace Glacier.Onnx.TensorFlow;

public enum TfDataType
{
    Invalid = 0,
    Float = 1,
    Double = 2,
    Int32 = 3,
    UInt8 = 4,
    Int16 = 5,
    Int8 = 6,
    String = 7,
    Complex64 = 8,
    Int64 = 9,
    Bool = 10,
    QInt8 = 11,
    QUInt8 = 12,
    QInt32 = 13,
    BFloat16 = 14,
    QInt16 = 15,
    QUInt16 = 16,
    UInt16 = 17,
    Half = 19,
    UInt32 = 22,
    UInt64 = 23
}

public sealed class TfSavedModel
{
    public long SchemaVersion { get; set; } = 1;
    public List<TfMetaGraphDef> MetaGraphs { get; } = [];
}

public sealed class TfMetaGraphDef
{
    public TfGraphDef GraphDef { get; set; } = new();
}

public sealed class TfGraphDef
{
    public List<TfNodeDef> Nodes { get; } = [];
    public int ProducerVersion { get; set; } = 1;
    public int MinConsumerVersion { get; set; }
}

public sealed class TfNodeDef
{
    public string Name { get; set; } = string.Empty;
    public string Op { get; set; } = string.Empty;
    public List<string> Inputs { get; } = [];
    public string Device { get; set; } = string.Empty;
    public Dictionary<string, TfAttrValue> Attrs { get; } = new(StringComparer.Ordinal);
}

public sealed class TfAttrValue
{
    public byte[]? BytesValue { get; set; }
    public long? IntValue { get; set; }
    public float? FloatValue { get; set; }
    public bool? BoolValue { get; set; }
    public TfDataType? TypeValue { get; set; }
    public TfTensorShape? ShapeValue { get; set; }
    public TfTensorProto? TensorValue { get; set; }
    public TfAttrListValue? ListValue { get; set; }

    public string StringValue => BytesValue is null ? string.Empty : Encoding.UTF8.GetString(BytesValue);

    public static TfAttrValue FromString(string s) => new() { BytesValue = Encoding.UTF8.GetBytes(s) };
    public static TfAttrValue FromInt(long v) => new() { IntValue = v };
    public static TfAttrValue FromFloat(float v) => new() { FloatValue = v };
    public static TfAttrValue FromBool(bool v) => new() { BoolValue = v };
    public static TfAttrValue FromType(TfDataType dt) => new() { TypeValue = dt };
    public static TfAttrValue FromShape(params long[] dims)
    {
        var shape = new TfTensorShape();
        shape.Dims.AddRange(dims);
        return new TfAttrValue { ShapeValue = shape };
    }
    public static TfAttrValue FromTensor(TfTensorProto t) => new() { TensorValue = t };
    public static TfAttrValue FromIntList(params long[] vals)
    {
        var list = new TfAttrListValue();
        list.Ints.AddRange(vals);
        return new TfAttrValue { ListValue = list };
    }
}

public sealed class TfAttrListValue
{
    public List<byte[]> Strings { get; } = [];
    public List<long> Ints { get; } = [];
    public List<float> Floats { get; } = [];
    public List<bool> Bools { get; } = [];
    public List<TfDataType> Types { get; } = [];
    public List<TfTensorShape> Shapes { get; } = [];
}

public sealed class TfTensorShape
{
    public List<long> Dims { get; } = [];
    public bool UnknownRank { get; set; }
}

public sealed class TfTensorProto
{
    public TfDataType DType { get; set; } = TfDataType.Float;
    public TfTensorShape Shape { get; set; } = new();
    public int VersionNumber { get; set; }
    public byte[] TensorContent { get; set; } = [];
    public List<float> FloatVal { get; } = [];
    public List<double> DoubleVal { get; } = [];
    public List<int> IntVal { get; } = [];
    public List<long> Int64Val { get; } = [];
    public List<bool> BoolVal { get; } = [];
    public List<byte[]> StringVal { get; } = [];

    public static TfTensorProto FromFloats(ReadOnlySpan<float> values, params long[] dims)
    {
        var t = new TfTensorProto
        {
            DType = TfDataType.Float,
            TensorContent = new byte[values.Length * 4]
        };
        t.Shape.Dims.AddRange(dims);
        MemoryMarshal.AsBytes(values).CopyTo(t.TensorContent);
        return t;
    }

    public static TfTensorProto FromInt32s(ReadOnlySpan<int> values, params long[] dims)
    {
        var t = new TfTensorProto
        {
            DType = TfDataType.Int32,
            TensorContent = new byte[values.Length * 4]
        };
        t.Shape.Dims.AddRange(dims);
        MemoryMarshal.AsBytes(values).CopyTo(t.TensorContent);
        return t;
    }

    public float[] ToFloatArray()
    {
        long total = 1;
        foreach (long d in Shape.Dims) total *= Math.Max(1, d);
        if (TensorContent.Length > 0)
        {
            if (DType == TfDataType.Float)
            {
                int n = TensorContent.Length / 4;
                float[] res = new float[n];
                for (int i = 0; i < n; i++) res[i] = BinaryPrimitives.ReadSingleLittleEndian(TensorContent.AsSpan(i * 4, 4));
                return res;
            }
            if (DType == TfDataType.Int32)
            {
                int n = TensorContent.Length / 4;
                float[] res = new float[n];
                for (int i = 0; i < n; i++) res[i] = BinaryPrimitives.ReadInt32LittleEndian(TensorContent.AsSpan(i * 4, 4));
                return res;
            }
            if (DType == TfDataType.Int64)
            {
                int n = TensorContent.Length / 8;
                float[] res = new float[n];
                for (int i = 0; i < n; i++) res[i] = BinaryPrimitives.ReadInt64LittleEndian(TensorContent.AsSpan(i * 8, 8));
                return res;
            }
            if (DType == TfDataType.Double)
            {
                int n = TensorContent.Length / 8;
                float[] res = new float[n];
                for (int i = 0; i < n; i++) res[i] = (float)BinaryPrimitives.ReadDoubleLittleEndian(TensorContent.AsSpan(i * 8, 8));
                return res;
            }
        }
        if (FloatVal.Count > 0)
        {
            if (FloatVal.Count == 1 && total > 1)
            {
                float[] filled = new float[total];
                Array.Fill(filled, FloatVal[0]);
                return filled;
            }
            return [.. FloatVal];
        }
        if (IntVal.Count > 0)
        {
            if (IntVal.Count == 1 && total > 1)
            {
                float[] filled = new float[total];
                Array.Fill(filled, IntVal[0]);
                return filled;
            }
            return IntVal.Select(static x => (float)x).ToArray();
        }
        if (Int64Val.Count > 0)
        {
            return Int64Val.Select(static x => (float)x).ToArray();
        }
        return [];
    }
}
