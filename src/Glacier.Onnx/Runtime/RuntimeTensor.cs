using System.Buffers.Binary;
using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime;

/// <summary>
/// Runtime tensor representation supporting float, integer, boolean, and quantized INT8/UINT8 buffers.
/// </summary>
public sealed class RuntimeTensor
{
    public GlacierDataType DataType { get; set; }
    public long[] Shape { get; set; }
    public float[] FloatData { get; set; }
    public long[] Int64Data { get; set; }
    public int[] Int32Data { get; set; }
    public byte[] ByteData { get; set; }
    public double[] DoubleData { get; set; }

    public float[] QuantScales { get; set; } = [];
    public long[] QuantZeroPoints { get; set; } = [];
    public int QuantizedAxis { get; set; } = -1;

    public long ElementCount
    {
        get
        {
            if (Shape.Length == 0) return 1;
            long n = 1;
            foreach (long d in Shape) n *= d;
            return n;
        }
    }

    public RuntimeTensor(GlacierDataType dataType, long[] shape)
    {
        DataType = dataType;
        Shape = [.. shape];
        int len = checked((int)ElementCount);
        FloatData = dataType == GlacierDataType.Float32 ? new float[len] : [];
        Int64Data = dataType == GlacierDataType.Int64 ? new long[len] : [];
        Int32Data = dataType == GlacierDataType.Int32 ? new int[len] : [];
        ByteData = dataType is GlacierDataType.Int8 or GlacierDataType.UInt8 or GlacierDataType.Bool ? new byte[len] : [];
        DoubleData = dataType == GlacierDataType.Float64 ? new double[len] : [];
    }

    public static RuntimeTensor FromFloats(float[] data, params long[] shape)
    {
        return new RuntimeTensor(GlacierDataType.Float32, shape) { FloatData = data };
    }

    public static RuntimeTensor FromInt64s(long[] data, params long[] shape)
    {
        return new RuntimeTensor(GlacierDataType.Int64, shape) { Int64Data = data };
    }

    public static RuntimeTensor FromInt32s(int[] data, params long[] shape)
    {
        return new RuntimeTensor(GlacierDataType.Int32, shape) { Int32Data = data };
    }

    public static RuntimeTensor FromInt8s(sbyte[] data, float scale = 1f, long zeroPoint = 0, params long[] shape)
    {
        byte[] bytes = new byte[data.Length];
        for (int i = 0; i < data.Length; i++) bytes[i] = unchecked((byte)data[i]);
        return new RuntimeTensor(GlacierDataType.Int8, shape)
        {
            ByteData = bytes,
            QuantScales = [scale],
            QuantZeroPoints = [zeroPoint]
        };
    }

    public static RuntimeTensor FromUInt8s(byte[] data, float scale = 1f, long zeroPoint = 0, params long[] shape)
    {
        return new RuntimeTensor(GlacierDataType.UInt8, shape)
        {
            ByteData = data,
            QuantScales = [scale],
            QuantZeroPoints = [zeroPoint]
        };
    }

    public static RuntimeTensor FromGlacierTensor(GlacierTensor t)
    {
        var rt = new RuntimeTensor(t.DataType, t.Shape)
        {
            QuantScales = [.. t.QuantScales],
            QuantZeroPoints = [.. t.QuantZeroPoints],
            QuantizedAxis = t.QuantizedAxis
        };

        switch (t.DataType)
        {
            case GlacierDataType.Float32:
                rt.FloatData = t.AsFloatArray();
                break;
            case GlacierDataType.Float16:
            case GlacierDataType.BFloat16:
                rt.DataType = GlacierDataType.Float32;
                rt.FloatData = t.AsFloatArray();
                break;
            case GlacierDataType.Float64:
            {
                int n = t.RawData.Length / 8;
                rt.DoubleData = new double[n];
                for (int i = 0; i < n; i++) rt.DoubleData[i] = BinaryPrimitives.ReadDoubleLittleEndian(t.RawData.AsSpan(i * 8, 8));
                break;
            }
            case GlacierDataType.Int64:
                rt.Int64Data = t.AsInt64Array();
                break;
            case GlacierDataType.Int32:
                rt.Int32Data = t.AsInt32Array();
                break;
            case GlacierDataType.Int8:
            case GlacierDataType.UInt8:
            case GlacierDataType.Bool:
                rt.ByteData = [.. t.RawData];
                break;
        }
        return rt;
    }

    public float[] AsFloats()
    {
        if (DataType == GlacierDataType.Float32) return FloatData;
        if (DataType == GlacierDataType.Float64) return DoubleData.Select(static x => (float)x).ToArray();
        if (DataType == GlacierDataType.Int32) return Int32Data.Select(static x => (float)x).ToArray();
        if (DataType == GlacierDataType.Int64) return Int64Data.Select(static x => (float)x).ToArray();
        if (DataType == GlacierDataType.Int8)
        {
            float[] res = new float[ByteData.Length];
            for (int i = 0; i < ByteData.Length; i++) res[i] = (sbyte)ByteData[i];
            return res;
        }
        if (DataType is GlacierDataType.UInt8 or GlacierDataType.Bool)
        {
            float[] res = new float[ByteData.Length];
            for (int i = 0; i < ByteData.Length; i++) res[i] = ByteData[i];
            return res;
        }
        return FloatData;
    }

    public long[] AsInt64s()
    {
        if (DataType == GlacierDataType.Int64) return Int64Data;
        if (DataType == GlacierDataType.Int32) return Int32Data.Select(static x => (long)x).ToArray();
        if (DataType == GlacierDataType.Float32) return FloatData.Select(static x => (long)x).ToArray();
        if (DataType == GlacierDataType.Int8) return ByteData.Select(static b => (long)(sbyte)b).ToArray();
        if (DataType is GlacierDataType.UInt8 or GlacierDataType.Bool) return ByteData.Select(static b => (long)b).ToArray();
        return [];
    }

    public int[] AsInt32s()
    {
        if (DataType == GlacierDataType.Int32) return Int32Data;
        if (DataType == GlacierDataType.Int64) return Int64Data.Select(static x => (int)x).ToArray();
        if (DataType == GlacierDataType.Float32) return FloatData.Select(static x => (int)x).ToArray();
        if (DataType == GlacierDataType.Int8) return ByteData.Select(static b => (int)(sbyte)b).ToArray();
        if (DataType is GlacierDataType.UInt8 or GlacierDataType.Bool) return ByteData.Select(static b => (int)b).ToArray();
        return [];
    }

    public RuntimeTensor Clone()
    {
        var c = new RuntimeTensor(DataType, Shape)
        {
            FloatData = [.. FloatData],
            Int64Data = [.. Int64Data],
            Int32Data = [.. Int32Data],
            ByteData = [.. ByteData],
            DoubleData = [.. DoubleData],
            QuantScales = [.. QuantScales],
            QuantZeroPoints = [.. QuantZeroPoints],
            QuantizedAxis = QuantizedAxis
        };
        return c;
    }
}
