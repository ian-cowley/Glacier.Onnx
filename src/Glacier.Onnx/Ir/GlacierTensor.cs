using System.Buffers.Binary;
using System.Runtime.InteropServices;

namespace Glacier.Onnx.Ir;

public sealed class GlacierTensor
{
    public string Name { get; set; } = string.Empty;
    public GlacierDataType DataType { get; set; } = GlacierDataType.Float32;
    public long[] Shape { get; set; } = [];
    public byte[] RawData { get; set; } = [];

    // Quantization parameters (optional)
    public float[] QuantScales { get; set; } = [];
    public long[] QuantZeroPoints { get; set; } = [];
    public int QuantizedAxis { get; set; } = -1;

    public bool IsQuantized => QuantScales.Length > 0;

    public long ElementCount
    {
        get
        {
            if (Shape.Length == 0) return RawData.Length > 0 ? 1 : 0;
            long count = 1;
            foreach (long d in Shape)
            {
                if (d < 0) return -1;
                count *= d;
            }
            return count;
        }
    }

    public static GlacierTensor FromFloats(string name, ReadOnlySpan<float> data, params long[] shape)
    {
        byte[] raw = new byte[data.Length * 4];
        MemoryMarshal.AsBytes(data).CopyTo(raw);
        return new GlacierTensor { Name = name, DataType = GlacierDataType.Float32, Shape = [.. shape], RawData = raw };
    }

    public static GlacierTensor FromInt64s(string name, ReadOnlySpan<long> data, params long[] shape)
    {
        byte[] raw = new byte[data.Length * 8];
        MemoryMarshal.AsBytes(data).CopyTo(raw);
        return new GlacierTensor { Name = name, DataType = GlacierDataType.Int64, Shape = [.. shape], RawData = raw };
    }

    public static GlacierTensor FromInt32s(string name, ReadOnlySpan<int> data, params long[] shape)
    {
        byte[] raw = new byte[data.Length * 4];
        MemoryMarshal.AsBytes(data).CopyTo(raw);
        return new GlacierTensor { Name = name, DataType = GlacierDataType.Int32, Shape = [.. shape], RawData = raw };
    }

    public static GlacierTensor FromInt8s(string name, ReadOnlySpan<sbyte> data, params long[] shape)
    {
        byte[] raw = new byte[data.Length];
        MemoryMarshal.AsBytes(data).CopyTo(raw);
        return new GlacierTensor { Name = name, DataType = GlacierDataType.Int8, Shape = [.. shape], RawData = raw };
    }

    public static GlacierTensor FromUInt8s(string name, ReadOnlySpan<byte> data, params long[] shape)
    {
        return new GlacierTensor { Name = name, DataType = GlacierDataType.UInt8, Shape = [.. shape], RawData = data.ToArray() };
    }

    public float[] AsFloatArray()
    {
        switch (DataType)
        {
            case GlacierDataType.Float32:
            {
                int n = RawData.Length / 4;
                float[] res = new float[n];
                for (int i = 0; i < n; i++) res[i] = BinaryPrimitives.ReadSingleLittleEndian(RawData.AsSpan(i * 4, 4));
                return res;
            }
            case GlacierDataType.Float64:
            {
                int n = RawData.Length / 8;
                float[] res = new float[n];
                for (int i = 0; i < n; i++) res[i] = (float)BinaryPrimitives.ReadDoubleLittleEndian(RawData.AsSpan(i * 8, 8));
                return res;
            }
            case GlacierDataType.Float16:
            {
                int n = RawData.Length / 2;
                float[] res = new float[n];
                for (int i = 0; i < n; i++) res[i] = (float)BinaryPrimitives.ReadHalfLittleEndian(RawData.AsSpan(i * 2, 2));
                return res;
            }
            case GlacierDataType.BFloat16:
            {
                int n = RawData.Length / 2;
                float[] res = new float[n];
                for (int i = 0; i < n; i++)
                {
                    ushort bits = BinaryPrimitives.ReadUInt16LittleEndian(RawData.AsSpan(i * 2, 2));
                    res[i] = BitConverter.UInt32BitsToSingle((uint)bits << 16);
                }
                return res;
            }
            case GlacierDataType.Int32:
            {
                int n = RawData.Length / 4;
                float[] res = new float[n];
                for (int i = 0; i < n; i++) res[i] = BinaryPrimitives.ReadInt32LittleEndian(RawData.AsSpan(i * 4, 4));
                return res;
            }
            case GlacierDataType.Int64:
            {
                int n = RawData.Length / 8;
                float[] res = new float[n];
                for (int i = 0; i < n; i++) res[i] = BinaryPrimitives.ReadInt64LittleEndian(RawData.AsSpan(i * 8, 8));
                return res;
            }
            case GlacierDataType.Int8:
            {
                float[] res = new float[RawData.Length];
                for (int i = 0; i < RawData.Length; i++) res[i] = (sbyte)RawData[i];
                return res;
            }
            case GlacierDataType.UInt8:
            {
                float[] res = new float[RawData.Length];
                for (int i = 0; i < RawData.Length; i++) res[i] = RawData[i];
                return res;
            }
            default:
                return [];
        }
    }

    public long[] AsInt64Array()
    {
        if (DataType == GlacierDataType.Int64)
        {
            int n = RawData.Length / 8;
            long[] res = new long[n];
            for (int i = 0; i < n; i++) res[i] = BinaryPrimitives.ReadInt64LittleEndian(RawData.AsSpan(i * 8, 8));
            return res;
        }
        if (DataType == GlacierDataType.Int32)
        {
            int n = RawData.Length / 4;
            long[] res = new long[n];
            for (int i = 0; i < n; i++) res[i] = BinaryPrimitives.ReadInt32LittleEndian(RawData.AsSpan(i * 4, 4));
            return res;
        }
        if (DataType == GlacierDataType.Int8)
        {
            long[] res = new long[RawData.Length];
            for (int i = 0; i < RawData.Length; i++) res[i] = (sbyte)RawData[i];
            return res;
        }
        if (DataType == GlacierDataType.UInt8)
        {
            long[] res = new long[RawData.Length];
            for (int i = 0; i < RawData.Length; i++) res[i] = RawData[i];
            return res;
        }
        return [];
    }

    public int[] AsInt32Array()
    {
        if (DataType == GlacierDataType.Int32)
        {
            int n = RawData.Length / 4;
            int[] res = new int[n];
            for (int i = 0; i < n; i++) res[i] = BinaryPrimitives.ReadInt32LittleEndian(RawData.AsSpan(i * 4, 4));
            return res;
        }
        if (DataType == GlacierDataType.Int64)
        {
            int n = RawData.Length / 8;
            int[] res = new int[n];
            for (int i = 0; i < n; i++) res[i] = checked((int)BinaryPrimitives.ReadInt64LittleEndian(RawData.AsSpan(i * 8, 8)));
            return res;
        }
        return [];
    }

    public sbyte[] AsInt8Array()
    {
        sbyte[] res = new sbyte[RawData.Length];
        for (int i = 0; i < RawData.Length; i++) res[i] = unchecked((sbyte)RawData[i]);
        return res;
    }

    public byte[] AsUInt8Array() => [.. RawData];
}
