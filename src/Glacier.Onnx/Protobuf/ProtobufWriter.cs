using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Text;

namespace Glacier.Onnx.Protobuf;

/// <summary>
/// High-performance, Native AOT compatible zero-dependency binary Protobuf wire writer.
/// </summary>
public sealed class ProtobufWriter
{
    private byte[] _buffer;
    private int _position;

    public ProtobufWriter(int initialCapacity = 4096)
    {
        _buffer = new byte[Math.Max(64, initialCapacity)];
        _position = 0;
    }

    public int Length => _position;

    public ReadOnlySpan<byte> WrittenSpan => _buffer.AsSpan(0, _position);

    public byte[] ToArray() => _buffer.AsSpan(0, _position).ToArray();

    public void Reset() => _position = 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void WriteTag(int fieldNumber, ProtobufWireType wireType)
    {
        uint tag = ((uint)fieldNumber << 3) | (uint)wireType;
        WriteVarint32(tag);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void WriteVarint64(ulong value)
    {
        EnsureCapacity(10);
        while (value >= 0x80ul)
        {
            _buffer[_position++] = (byte)((value & 0x7Ful) | 0x80ul);
            value >>= 7;
        }
        _buffer[_position++] = (byte)value;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void WriteVarint32(uint value) => WriteVarint64(value);

    public void WriteInt32Field(int fieldNumber, int value)
    {
        WriteTag(fieldNumber, ProtobufWireType.Varint);
        WriteVarint64((ulong)(long)value);
    }

    public void WriteInt64Field(int fieldNumber, long value)
    {
        WriteTag(fieldNumber, ProtobufWireType.Varint);
        WriteVarint64((ulong)value);
    }

    public void WriteUInt64Field(int fieldNumber, ulong value)
    {
        WriteTag(fieldNumber, ProtobufWireType.Varint);
        WriteVarint64(value);
    }

    public void WriteBoolField(int fieldNumber, bool value)
    {
        WriteTag(fieldNumber, ProtobufWireType.Varint);
        WriteVarint64(value ? 1ul : 0ul);
    }

    public void WriteSInt32Field(int fieldNumber, int value)
    {
        WriteTag(fieldNumber, ProtobufWireType.Varint);
        uint zigzag = (uint)((value << 1) ^ (value >> 31));
        WriteVarint32(zigzag);
    }

    public void WriteSInt64Field(int fieldNumber, long value)
    {
        WriteTag(fieldNumber, ProtobufWireType.Varint);
        ulong zigzag = (ulong)((value << 1) ^ (value >> 63));
        WriteVarint64(zigzag);
    }

    public void WriteFloatField(int fieldNumber, float value)
    {
        WriteTag(fieldNumber, ProtobufWireType.Fixed32);
        WriteRawFloat(value);
    }

    public void WriteDoubleField(int fieldNumber, double value)
    {
        WriteTag(fieldNumber, ProtobufWireType.Fixed64);
        WriteRawDouble(value);
    }

    public void WriteFixed32Field(int fieldNumber, uint value)
    {
        WriteTag(fieldNumber, ProtobufWireType.Fixed32);
        EnsureCapacity(4);
        BinaryPrimitives.WriteUInt32LittleEndian(_buffer.AsSpan(_position, 4), value);
        _position += 4;
    }

    public void WriteFixed64Field(int fieldNumber, ulong value)
    {
        WriteTag(fieldNumber, ProtobufWireType.Fixed64);
        EnsureCapacity(8);
        BinaryPrimitives.WriteUInt64LittleEndian(_buffer.AsSpan(_position, 8), value);
        _position += 8;
    }

    public void WriteStringField(int fieldNumber, string value)
    {
        WriteTag(fieldNumber, ProtobufWireType.LengthDelimited);
        int byteCount = Encoding.UTF8.GetByteCount(value);
        WriteVarint32((uint)byteCount);
        EnsureCapacity(byteCount);
        Encoding.UTF8.GetBytes(value, _buffer.AsSpan(_position, byteCount));
        _position += byteCount;
    }

    public void WriteBytesField(int fieldNumber, ReadOnlySpan<byte> data)
    {
        WriteTag(fieldNumber, ProtobufWireType.LengthDelimited);
        WriteVarint32((uint)data.Length);
        EnsureCapacity(data.Length);
        data.CopyTo(_buffer.AsSpan(_position, data.Length));
        _position += data.Length;
    }

    public void WriteMessageField(int fieldNumber, Action<ProtobufWriter> writeBody)
    {
        var nested = new ProtobufWriter(256);
        writeBody(nested);
        WriteBytesField(fieldNumber, nested.WrittenSpan);
    }

    public void WritePackedInt64Field(int fieldNumber, ReadOnlySpan<long> values)
    {
        if (values.IsEmpty)
        {
            return;
        }
        var packed = new ProtobufWriter(values.Length * 4);
        for (int i = 0; i < values.Length; i++)
        {
            packed.WriteVarint64((ulong)values[i]);
        }
        WriteBytesField(fieldNumber, packed.WrittenSpan);
    }

    public void WritePackedUInt64Field(int fieldNumber, ReadOnlySpan<ulong> values)
    {
        if (values.IsEmpty)
        {
            return;
        }
        var packed = new ProtobufWriter(values.Length * 4);
        for (int i = 0; i < values.Length; i++)
        {
            packed.WriteVarint64(values[i]);
        }
        WriteBytesField(fieldNumber, packed.WrittenSpan);
    }

    public void WritePackedInt32Field(int fieldNumber, ReadOnlySpan<int> values)
    {
        if (values.IsEmpty)
        {
            return;
        }
        var packed = new ProtobufWriter(values.Length * 4);
        for (int i = 0; i < values.Length; i++)
        {
            packed.WriteVarint64((ulong)(long)values[i]);
        }
        WriteBytesField(fieldNumber, packed.WrittenSpan);
    }

    public void WritePackedFloatField(int fieldNumber, ReadOnlySpan<float> values)
    {
        if (values.IsEmpty)
        {
            return;
        }
        WriteTag(fieldNumber, ProtobufWireType.LengthDelimited);
        WriteVarint32((uint)(values.Length * 4));
        EnsureCapacity(values.Length * 4);
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(_buffer.AsSpan(_position, 4), values[i]);
            _position += 4;
        }
    }

    public void WritePackedDoubleField(int fieldNumber, ReadOnlySpan<double> values)
    {
        if (values.IsEmpty)
        {
            return;
        }
        WriteTag(fieldNumber, ProtobufWireType.LengthDelimited);
        WriteVarint32((uint)(values.Length * 8));
        EnsureCapacity(values.Length * 8);
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteDoubleLittleEndian(_buffer.AsSpan(_position, 8), values[i]);
            _position += 8;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void WriteRawFloat(float value)
    {
        EnsureCapacity(4);
        BinaryPrimitives.WriteSingleLittleEndian(_buffer.AsSpan(_position, 4), value);
        _position += 4;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void WriteRawDouble(double value)
    {
        EnsureCapacity(8);
        BinaryPrimitives.WriteDoubleLittleEndian(_buffer.AsSpan(_position, 8), value);
        _position += 8;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void EnsureCapacity(int additionalBytes)
    {
        int required = _position + additionalBytes;
        if (required <= _buffer.Length)
        {
            return;
        }
        int newSize = Math.Max(required, _buffer.Length * 2);
        Array.Resize(ref _buffer, newSize);
    }
}
