using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime;

/// <summary>
/// Runtime tensor representation supporting FP32, FP64, native FP16/BF16, FP8, INT64/32, INT8/UINT8, INT4/UINT4, and Bool buffers.
/// Supports in-place zero-allocation reuse via <see cref="ResetForShape"/> and <see cref="BufferPool"/>.
/// </summary>
public sealed class RuntimeTensor
{
    private long[]?[]? _rankShapes;

    public GlacierDataType DataType { get; set; }
    public long[] Shape { get; set; }
    public float[] FloatData { get; set; }
    public long[] Int64Data { get; set; }
    public int[] Int32Data { get; set; }
    public byte[] ByteData { get; set; }
    public double[] DoubleData { get; set; }
    public Half[] HalfData { get; set; }
    public ushort[] UShortData { get; set; }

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

    public Span<float> FloatSpan => FloatData.AsSpan(0, checked((int)ElementCount));
    public Span<long> Int64Span => Int64Data.AsSpan(0, checked((int)ElementCount));
    public Span<int> Int32Span => Int32Data.AsSpan(0, checked((int)ElementCount));
    public Span<double> DoubleSpan => DoubleData.AsSpan(0, checked((int)ElementCount));
    public Span<Half> HalfSpan => HalfData.AsSpan(0, checked((int)ElementCount));
    public Span<ushort> UShortSpan => UShortData.AsSpan(0, checked((int)ElementCount));
    public Span<byte> ByteSpan => ByteData.AsSpan(0, checked((int)DataType.ComputeStorageBytes(ElementCount)));

    public RuntimeTensor(GlacierDataType dataType, long[] shape)
    {
        DataType = dataType;
        Shape = [.. shape];
        int len = checked((int)ElementCount);
        int byteLen = checked((int)dataType.ComputeStorageBytes(len));
        FloatData = dataType == GlacierDataType.Float32 ? new float[len] : [];
        Int64Data = dataType == GlacierDataType.Int64 ? new long[len] : [];
        Int32Data = dataType == GlacierDataType.Int32 ? new int[len] : [];
        ByteData = IsByteBacked(dataType) ? new byte[byteLen] : [];
        DoubleData = dataType == GlacierDataType.Float64 ? new double[len] : [];
        HalfData = dataType == GlacierDataType.Float16 ? new Half[len] : [];
        UShortData = dataType == GlacierDataType.BFloat16 ? new ushort[len] : [];
    }

    internal RuntimeTensor()
    {
        DataType = GlacierDataType.Float32;
        Shape = [];
        FloatData = [];
        Int64Data = [];
        Int32Data = [];
        ByteData = [];
        DoubleData = [];
        HalfData = [];
        UShortData = [];
    }

    private static bool IsByteBacked(GlacierDataType dt) => dt is
        GlacierDataType.Int8 or GlacierDataType.UInt8 or GlacierDataType.Bool or
        GlacierDataType.Int4 or GlacierDataType.UInt4 or
        GlacierDataType.Float8E4M3FN or GlacierDataType.Float8E4M3FNUZ or
        GlacierDataType.Float8E5M2 or GlacierDataType.Float8E5M2FNUZ;

    /// <summary>
    /// Reconfigures this tensor instance in-place for <paramref name="dataType"/> and <paramref name="shape"/>
    /// using <paramref name="pool"/> slot <paramref name="slotId"/> with zero managed heap allocations once warmed.
    /// </summary>
    internal void ResetForShape(GlacierDataType dataType, ReadOnlySpan<long> shape, BufferPool? pool = null, int slotId = -1)
    {
        DataType = dataType;
        if (Shape.Length != shape.Length)
        {
            if (shape.Length <= 8)
            {
                _rankShapes ??= new long[]?[9];
                if (Shape.Length <= 8 && _rankShapes[Shape.Length] is null)
                {
                    _rankShapes[Shape.Length] = Shape;
                }
                Shape = _rankShapes[shape.Length] ??= shape.ToArray();
            }
            else
            {
                Shape = shape.ToArray();
            }
        }
        shape.CopyTo(Shape);

        int len = checked((int)ElementCount);
        switch (dataType)
        {
            case GlacierDataType.Float32:
                if (pool is not null && slotId >= 0)
                {
                    FloatData = pool.RentFloatSlot(slotId, len);
                }
                else if (FloatData.Length < len)
                {
                    FloatData = new float[len];
                }
                break;
            case GlacierDataType.Int64:
                if (pool is not null && slotId >= 0)
                {
                    Int64Data = pool.RentInt64Slot(slotId, len);
                }
                else if (Int64Data.Length < len)
                {
                    Int64Data = new long[len];
                }
                break;
            case GlacierDataType.Int32:
                if (pool is not null && slotId >= 0)
                {
                    Int32Data = pool.RentInt32Slot(slotId, len);
                }
                else if (Int32Data.Length < len)
                {
                    Int32Data = new int[len];
                }
                break;
            case GlacierDataType.Float16:
                if (pool is not null && slotId >= 0)
                {
                    HalfData = pool.RentHalfSlot(slotId, len);
                }
                else if (HalfData.Length < len)
                {
                    HalfData = new Half[len];
                }
                break;
            case GlacierDataType.BFloat16:
                if (pool is not null && slotId >= 0)
                {
                    UShortData = pool.RentUShortSlot(slotId, len);
                }
                else if (UShortData.Length < len)
                {
                    UShortData = new ushort[len];
                }
                break;
            case GlacierDataType.Float64:
                if (pool is not null && slotId >= 0)
                {
                    DoubleData = pool.RentDoubleSlot(slotId, len);
                }
                else if (DoubleData.Length < len)
                {
                    DoubleData = new double[len];
                }
                break;
            default:
                if (IsByteBacked(dataType))
                {
                    int byteLen = checked((int)dataType.ComputeStorageBytes(len));
                    if (pool is not null && slotId >= 0)
                    {
                        ByteData = pool.RentByteSlot(slotId, byteLen);
                    }
                    else if (ByteData.Length < byteLen)
                    {
                        ByteData = new byte[byteLen];
                    }
                }
                break;
        }
    }

    public static RuntimeTensor FromFloats(float[] data, params long[] shape)
        => new(GlacierDataType.Float32, shape.Length == 0 ? [data.Length] : shape) { FloatData = data };

    public static RuntimeTensor FromHalfs(Half[] data, params long[] shape)
        => new(GlacierDataType.Float16, shape.Length == 0 ? [data.Length] : shape) { HalfData = data };

    public static RuntimeTensor FromBFloat16Bits(ushort[] data, params long[] shape)
        => new(GlacierDataType.BFloat16, shape.Length == 0 ? [data.Length] : shape) { UShortData = data };

    public static RuntimeTensor FromInt64s(long[] data, params long[] shape)
        => new(GlacierDataType.Int64, shape.Length == 0 ? [data.Length] : shape) { Int64Data = data };

    public static RuntimeTensor FromInt32s(int[] data, params long[] shape)
        => new(GlacierDataType.Int32, shape.Length == 0 ? [data.Length] : shape) { Int32Data = data };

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

        ReadOnlySpan<byte> raw = t.AsByteSpan();
        switch (t.DataType)
        {
            case GlacierDataType.Float32:
            {
                int n = raw.Length / 4;
                rt.FloatData = new float[n];
                for (int i = 0; i < n; i++) rt.FloatData[i] = BinaryPrimitives.ReadSingleLittleEndian(raw.Slice(i * 4, 4));
                break;
            }
            case GlacierDataType.Float16:
            {
                int n = raw.Length / 2;
                rt.HalfData = new Half[n];
                for (int i = 0; i < n; i++) rt.HalfData[i] = BinaryPrimitives.ReadHalfLittleEndian(raw.Slice(i * 2, 2));
                break;
            }
            case GlacierDataType.BFloat16:
            {
                int n = raw.Length / 2;
                rt.UShortData = new ushort[n];
                for (int i = 0; i < n; i++) rt.UShortData[i] = BinaryPrimitives.ReadUInt16LittleEndian(raw.Slice(i * 2, 2));
                break;
            }
            case GlacierDataType.Float64:
            {
                int n = raw.Length / 8;
                rt.DoubleData = new double[n];
                for (int i = 0; i < n; i++) rt.DoubleData[i] = BinaryPrimitives.ReadDoubleLittleEndian(raw.Slice(i * 8, 8));
                break;
            }
            case GlacierDataType.Int64:
                rt.Int64Data = t.AsInt64Array();
                break;
            case GlacierDataType.Int32:
                rt.Int32Data = t.AsInt32Array();
                break;
            default:
                if (IsByteBacked(t.DataType))
                {
                    rt.ByteData = raw.ToArray();
                }
                break;
        }
        return rt;
    }

    public void CopyFloatsTo(Span<float> destination)
    {
        int n = checked((int)ElementCount);
        if (destination.Length < n)
        {
            throw new ArgumentException($"Destination length ({destination.Length}) < element count ({n}).", nameof(destination));
        }

        switch (DataType)
        {
            case GlacierDataType.Float32:
                FloatData.AsSpan(0, n).CopyTo(destination);
                return;
            case GlacierDataType.Float16:
                for (int i = 0; i < n; i++) destination[i] = (float)HalfData[i];
                return;
            case GlacierDataType.BFloat16:
                for (int i = 0; i < n; i++) destination[i] = GlacierTensor.BFloat16BitsToFloat(UShortData[i]);
                return;
            case GlacierDataType.Float64:
                for (int i = 0; i < n; i++) destination[i] = (float)DoubleData[i];
                return;
            case GlacierDataType.Int32:
                for (int i = 0; i < n; i++) destination[i] = Int32Data[i];
                return;
            case GlacierDataType.Int64:
                for (int i = 0; i < n; i++) destination[i] = Int64Data[i];
                return;
            case GlacierDataType.Int8:
                for (int i = 0; i < n; i++) destination[i] = (sbyte)ByteData[i];
                return;
            case GlacierDataType.UInt8:
            case GlacierDataType.Bool:
                for (int i = 0; i < n; i++) destination[i] = ByteData[i];
                return;
            case GlacierDataType.Float8E4M3FN:
            case GlacierDataType.Float8E4M3FNUZ:
            case GlacierDataType.Float8E5M2:
            case GlacierDataType.Float8E5M2FNUZ:
                for (int i = 0; i < n; i++) destination[i] = GlacierTensor.DecodeFloat8(ByteData[i], DataType);
                return;
            case GlacierDataType.Int4:
                for (int i = 0; i < n; i++)
                {
                    int nib = (ByteData[i >> 1] >> ((i & 1) << 2)) & 0xF;
                    if ((nib & 0x8) != 0) nib -= 16;
                    destination[i] = nib;
                }
                return;
            case GlacierDataType.UInt4:
                for (int i = 0; i < n; i++)
                {
                    destination[i] = (ByteData[i >> 1] >> ((i & 1) << 2)) & 0xF;
                }
                return;
        }
    }

    public float[] AsFloats()
    {
        int n = checked((int)ElementCount);
        if (DataType == GlacierDataType.Float32 && FloatData.Length == n) return FloatData;
        float[] res = new float[n];
        CopyFloatsTo(res);
        return res;
    }

    public long[] AsInt64s()
    {
        int n = checked((int)ElementCount);
        if (DataType == GlacierDataType.Int64 && Int64Data.Length == n) return Int64Data;
        long[] res = new long[n];
        if (DataType == GlacierDataType.Int64) Int64Data.AsSpan(0, n).CopyTo(res);
        else if (DataType == GlacierDataType.Int32) for (int i = 0; i < n; i++) res[i] = Int32Data[i];
        else if (DataType == GlacierDataType.Float32) for (int i = 0; i < n; i++) res[i] = (long)FloatData[i];
        else if (DataType == GlacierDataType.Float16) for (int i = 0; i < n; i++) res[i] = (long)(float)HalfData[i];
        else if (DataType == GlacierDataType.BFloat16) for (int i = 0; i < n; i++) res[i] = (long)GlacierTensor.BFloat16BitsToFloat(UShortData[i]);
        else if (DataType == GlacierDataType.Int8) for (int i = 0; i < n; i++) res[i] = (sbyte)ByteData[i];
        else if (DataType is GlacierDataType.UInt8 or GlacierDataType.Bool) for (int i = 0; i < n; i++) res[i] = ByteData[i];
        return res;
    }

    public int[] AsInt32s()
    {
        int n = checked((int)ElementCount);
        if (DataType == GlacierDataType.Int32 && Int32Data.Length == n) return Int32Data;
        int[] res = new int[n];
        if (DataType == GlacierDataType.Int32) Int32Data.AsSpan(0, n).CopyTo(res);
        else if (DataType == GlacierDataType.Int64) for (int i = 0; i < n; i++) res[i] = (int)Int64Data[i];
        else if (DataType == GlacierDataType.Float32) for (int i = 0; i < n; i++) res[i] = (int)FloatData[i];
        else if (DataType == GlacierDataType.Int8) for (int i = 0; i < n; i++) res[i] = (sbyte)ByteData[i];
        else if (DataType is GlacierDataType.UInt8 or GlacierDataType.Bool) for (int i = 0; i < n; i++) res[i] = ByteData[i];
        return res;
    }

    public RuntimeTensor Clone()
    {
        int len = checked((int)ElementCount);
        int byteLen = checked((int)DataType.ComputeStorageBytes(len));
        var c = new RuntimeTensor(DataType, Shape)
        {
            QuantScales = [.. QuantScales],
            QuantZeroPoints = [.. QuantZeroPoints],
            QuantizedAxis = QuantizedAxis
        };
        if (FloatData.Length >= len && DataType == GlacierDataType.Float32) FloatData.AsSpan(0, len).CopyTo(c.FloatData);
        if (Int64Data.Length >= len && DataType == GlacierDataType.Int64) Int64Data.AsSpan(0, len).CopyTo(c.Int64Data);
        if (Int32Data.Length >= len && DataType == GlacierDataType.Int32) Int32Data.AsSpan(0, len).CopyTo(c.Int32Data);
        if (ByteData.Length >= byteLen && IsByteBacked(DataType)) ByteData.AsSpan(0, byteLen).CopyTo(c.ByteData);
        if (DoubleData.Length >= len && DataType == GlacierDataType.Float64) DoubleData.AsSpan(0, len).CopyTo(c.DoubleData);
        if (HalfData.Length >= len && DataType == GlacierDataType.Float16) HalfData.AsSpan(0, len).CopyTo(c.HalfData);
        if (UShortData.Length >= len && DataType == GlacierDataType.BFloat16) UShortData.AsSpan(0, len).CopyTo(c.UShortData);
        return c;
    }

    /// <summary>
    /// Returns a cloned copy whose backing arrays have exact <see cref="ElementCount"/> length (safe for public dictionary outputs).
    /// </summary>
    internal RuntimeTensor CloneExact() => Clone();
}
