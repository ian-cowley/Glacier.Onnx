using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Glacier.Onnx.Ir;

public sealed class GlacierTensor
{
    private byte[] _rawData = [];
    private MemoryMappedTensorStore? _mappedStore;
    private long _mappedOffset;
    private long _mappedLength;

    public string Name { get; set; } = string.Empty;
    public GlacierDataType DataType { get; set; } = GlacierDataType.Float32;
    public long[] Shape { get; set; } = [];

    public byte[] RawData
    {
        get
        {
            if (_rawData.Length == 0 && _mappedStore is not null && _mappedLength > 0)
            {
                _rawData = _mappedStore.ReadBytes(_mappedOffset, _mappedLength);
            }
            return _rawData;
        }
        set
        {
            _rawData = value ?? [];
            _mappedStore = null;
            _mappedOffset = 0;
            _mappedLength = 0;
        }
    }

    public bool IsMemoryMapped => _mappedStore is not null;
    public long ByteLength => _mappedStore is not null ? _mappedLength : _rawData.LongLength;

    internal void SetMappedBacking(MemoryMappedTensorStore store, long offset, long length)
    {
        _mappedStore = store ?? throw new ArgumentNullException(nameof(store));
        _mappedOffset = offset;
        _mappedLength = length;
        _rawData = [];
    }

    public ReadOnlySpan<byte> AsByteSpan()
    {
        if (_mappedStore is not null)
        {
            return _mappedStore.GetSpan(_mappedOffset, checked((int)_mappedLength));
        }
        return _rawData;
    }

    // Quantization parameters (optional)
    public float[] QuantScales { get; set; } = [];
    public long[] QuantZeroPoints { get; set; } = [];
    public int QuantizedAxis { get; set; } = -1;

    public bool IsQuantized => QuantScales.Length > 0;

    public long ElementCount
    {
        get
        {
            if (Shape.Length == 0) return ByteLength > 0 ? 1 : 0;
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

    public static GlacierTensor FromFloat16s(string name, ReadOnlySpan<Half> data, params long[] shape)
    {
        byte[] raw = new byte[data.Length * 2];
        for (int i = 0; i < data.Length; i++)
        {
            BinaryPrimitives.WriteHalfLittleEndian(raw.AsSpan(i * 2, 2), data[i]);
        }
        return new GlacierTensor { Name = name, DataType = GlacierDataType.Float16, Shape = [.. shape], RawData = raw };
    }

    public static GlacierTensor FromBFloat16s(string name, ReadOnlySpan<float> data, params long[] shape)
    {
        byte[] raw = new byte[data.Length * 2];
        for (int i = 0; i < data.Length; i++)
        {
            ushort bf16 = FloatToBFloat16Bits(data[i]);
            BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(i * 2, 2), bf16);
        }
        return new GlacierTensor { Name = name, DataType = GlacierDataType.BFloat16, Shape = [.. shape], RawData = raw };
    }

    public static GlacierTensor FromPacked4Bit(string name, GlacierDataType dt, ReadOnlySpan<byte> packedBytes, params long[] shape)
    {
        if (dt is not (GlacierDataType.Int4 or GlacierDataType.UInt4))
        {
            throw new ArgumentException($"Expected Int4 or UInt4, got {dt}.", nameof(dt));
        }
        return new GlacierTensor { Name = name, DataType = dt, Shape = [.. shape], RawData = packedBytes.ToArray() };
    }

    public static GlacierTensor FromFloat8(string name, GlacierDataType dt, ReadOnlySpan<byte> encodedBytes, params long[] shape)
    {
        if (dt is not (GlacierDataType.Float8E4M3FN or GlacierDataType.Float8E4M3FNUZ
            or GlacierDataType.Float8E5M2 or GlacierDataType.Float8E5M2FNUZ))
        {
            throw new ArgumentException($"Expected Float8 data type, got {dt}.", nameof(dt));
        }
        return new GlacierTensor { Name = name, DataType = dt, Shape = [.. shape], RawData = encodedBytes.ToArray() };
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort FloatToBFloat16Bits(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        // Round to nearest even
        uint lsb = (bits >> 16) & 1u;
        uint roundingBias = 0x7FFFu + lsb;
        return (ushort)((bits + roundingBias) >> 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float BFloat16BitsToFloat(ushort bits)
        => BitConverter.UInt32BitsToSingle((uint)bits << 16);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float DecodeFloat8(byte raw, GlacierDataType dt)
    {
        switch (dt)
        {
            case GlacierDataType.Float8E4M3FN:
            {
                int sign = (raw >> 7) & 1;
                int exp = (raw >> 3) & 0xF;
                int mant = raw & 0x7;
                if (exp == 0xF && mant == 0x7) return float.NaN;
                float val;
                if (exp == 0)
                {
                    val = mant * (1f / 512f); // 2^-6 * (mant / 8) = mant * 2^-9
                }
                else
                {
                    val = MathF.ScaleB(1f + mant / 8f, exp - 7);
                }
                return sign != 0 ? -val : val;
            }
            case GlacierDataType.Float8E4M3FNUZ:
            {
                if (raw == 0x80) return float.NaN;
                int sign = (raw >> 7) & 1;
                int exp = (raw >> 3) & 0xF;
                int mant = raw & 0x7;
                float val = exp == 0
                    ? MathF.ScaleB(mant / 8f, -7)
                    : MathF.ScaleB(1f + mant / 8f, exp - 8);
                return sign != 0 ? -val : val;
            }
            case GlacierDataType.Float8E5M2:
            {
                int sign = (raw >> 7) & 1;
                int exp = (raw >> 2) & 0x1F;
                int mant = raw & 0x3;
                if (exp == 0x1F)
                {
                    return mant == 0 ? (sign != 0 ? float.NegativeInfinity : float.PositiveInfinity) : float.NaN;
                }
                float val = exp == 0
                    ? MathF.ScaleB(mant / 4f, -14)
                    : MathF.ScaleB(1f + mant / 4f, exp - 15);
                return sign != 0 ? -val : val;
            }
            case GlacierDataType.Float8E5M2FNUZ:
            {
                if (raw == 0x80) return float.NaN;
                int sign = (raw >> 7) & 1;
                int exp = (raw >> 2) & 0x1F;
                int mant = raw & 0x3;
                float val = exp == 0
                    ? MathF.ScaleB(mant / 4f, -15)
                    : MathF.ScaleB(1f + mant / 4f, exp - 16);
                return sign != 0 ? -val : val;
            }
            default:
                return 0f;
        }
    }

    public float[] AsFloatArray()
    {
        ReadOnlySpan<byte> raw = AsByteSpan();
        switch (DataType)
        {
            case GlacierDataType.Float32:
            {
                int n = raw.Length / 4;
                float[] res = new float[n];
                for (int i = 0; i < n; i++) res[i] = BinaryPrimitives.ReadSingleLittleEndian(raw.Slice(i * 4, 4));
                return res;
            }
            case GlacierDataType.Float64:
            {
                int n = raw.Length / 8;
                float[] res = new float[n];
                for (int i = 0; i < n; i++) res[i] = (float)BinaryPrimitives.ReadDoubleLittleEndian(raw.Slice(i * 8, 8));
                return res;
            }
            case GlacierDataType.Float16:
            {
                int n = raw.Length / 2;
                float[] res = new float[n];
                for (int i = 0; i < n; i++) res[i] = (float)BinaryPrimitives.ReadHalfLittleEndian(raw.Slice(i * 2, 2));
                return res;
            }
            case GlacierDataType.BFloat16:
            {
                int n = raw.Length / 2;
                float[] res = new float[n];
                for (int i = 0; i < n; i++)
                {
                    ushort bits = BinaryPrimitives.ReadUInt16LittleEndian(raw.Slice(i * 2, 2));
                    res[i] = BitConverter.UInt32BitsToSingle((uint)bits << 16);
                }
                return res;
            }
            case GlacierDataType.Float8E4M3FN:
            case GlacierDataType.Float8E4M3FNUZ:
            case GlacierDataType.Float8E5M2:
            case GlacierDataType.Float8E5M2FNUZ:
            {
                float[] res = new float[raw.Length];
                for (int i = 0; i < raw.Length; i++) res[i] = DecodeFloat8(raw[i], DataType);
                return res;
            }
            case GlacierDataType.Int4:
            {
                long cnt = ElementCount;
                int n = cnt > 0 ? checked((int)cnt) : raw.Length * 2;
                float[] res = new float[n];
                for (int i = 0; i < n; i++)
                {
                    int nib = (raw[i >> 1] >> ((i & 1) << 2)) & 0xF;
                    if ((nib & 0x8) != 0) nib -= 16;
                    res[i] = nib;
                }
                return res;
            }
            case GlacierDataType.UInt4:
            {
                long cnt = ElementCount;
                int n = cnt > 0 ? checked((int)cnt) : raw.Length * 2;
                float[] res = new float[n];
                for (int i = 0; i < n; i++)
                {
                    res[i] = (raw[i >> 1] >> ((i & 1) << 2)) & 0xF;
                }
                return res;
            }
            case GlacierDataType.Int32:
            {
                int n = raw.Length / 4;
                float[] res = new float[n];
                for (int i = 0; i < n; i++) res[i] = BinaryPrimitives.ReadInt32LittleEndian(raw.Slice(i * 4, 4));
                return res;
            }
            case GlacierDataType.Int64:
            {
                int n = raw.Length / 8;
                float[] res = new float[n];
                for (int i = 0; i < n; i++) res[i] = BinaryPrimitives.ReadInt64LittleEndian(raw.Slice(i * 8, 8));
                return res;
            }
            case GlacierDataType.Int8:
            {
                float[] res = new float[raw.Length];
                for (int i = 0; i < raw.Length; i++) res[i] = (sbyte)raw[i];
                return res;
            }
            case GlacierDataType.UInt8:
            case GlacierDataType.Bool:
            {
                float[] res = new float[raw.Length];
                for (int i = 0; i < raw.Length; i++) res[i] = raw[i];
                return res;
            }
            default:
                return [];
        }
    }

    public long[] AsInt64Array()
    {
        ReadOnlySpan<byte> raw = AsByteSpan();
        if (DataType == GlacierDataType.Int64)
        {
            int n = raw.Length / 8;
            long[] res = new long[n];
            for (int i = 0; i < n; i++) res[i] = BinaryPrimitives.ReadInt64LittleEndian(raw.Slice(i * 8, 8));
            return res;
        }
        if (DataType == GlacierDataType.Int32)
        {
            int n = raw.Length / 4;
            long[] res = new long[n];
            for (int i = 0; i < n; i++) res[i] = BinaryPrimitives.ReadInt32LittleEndian(raw.Slice(i * 4, 4));
            return res;
        }
        if (DataType == GlacierDataType.Int8)
        {
            long[] res = new long[raw.Length];
            for (int i = 0; i < raw.Length; i++) res[i] = (sbyte)raw[i];
            return res;
        }
        if (DataType == GlacierDataType.UInt8)
        {
            long[] res = new long[raw.Length];
            for (int i = 0; i < raw.Length; i++) res[i] = raw[i];
            return res;
        }
        return [];
    }

    public int[] AsInt32Array()
    {
        ReadOnlySpan<byte> raw = AsByteSpan();
        if (DataType == GlacierDataType.Int32)
        {
            int n = raw.Length / 4;
            int[] res = new int[n];
            for (int i = 0; i < n; i++) res[i] = BinaryPrimitives.ReadInt32LittleEndian(raw.Slice(i * 4, 4));
            return res;
        }
        if (DataType == GlacierDataType.Int64)
        {
            int n = raw.Length / 8;
            int[] res = new int[n];
            for (int i = 0; i < n; i++) res[i] = checked((int)BinaryPrimitives.ReadInt64LittleEndian(raw.Slice(i * 8, 8)));
            return res;
        }
        return [];
    }

    public sbyte[] AsInt8Array()
    {
        ReadOnlySpan<byte> raw = AsByteSpan();
        sbyte[] res = new sbyte[raw.Length];
        for (int i = 0; i < raw.Length; i++) res[i] = unchecked((sbyte)raw[i]);
        return res;
    }

    public byte[] AsUInt8Array() => AsByteSpan().ToArray();
}
