using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Text;

namespace Glacier.Onnx.Protobuf;

/// <summary>
/// High-performance, Native AOT compatible zero-dependency binary Protobuf wire reader over <see cref="ReadOnlySpan{T}"/>.
/// </summary>
public ref struct ProtobufReader
{
    public const int MaxRecursionDepth = 64;

    private readonly ReadOnlySpan<byte> _data;
    private int _offset;

    public ProtobufReader(ReadOnlySpan<byte> data)
    {
        _data = data;
        _offset = 0;
    }

    public readonly int Position => _offset;
    public readonly int Length => _data.Length;
    public readonly int Remaining => _data.Length - _offset;
    public readonly bool IsAtEnd => _offset >= _data.Length;

    /// <summary>
    /// Reads the next field tag (fieldNumber, wireType). Returns false at end of buffer.
    /// </summary>
    public bool TryReadTag(out int fieldNumber, out ProtobufWireType wireType)
    {
        if (_offset >= _data.Length)
        {
            fieldNumber = 0;
            wireType = 0;
            return false;
        }

        uint tag = ReadVarint32();
        fieldNumber = (int)(tag >> 3);
        wireType = (ProtobufWireType)(tag & 0x07u);
        if (fieldNumber == 0)
        {
            throw new InvalidDataException("Invalid Protobuf tag: field number 0.");
        }
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ulong ReadVarint64()
    {
        ulong result = 0;
        int shift = 0;
        while (true)
        {
            if (_offset >= _data.Length)
            {
                throw new InvalidDataException("Truncated Protobuf varint.");
            }
            byte b = _data[_offset++];
            result |= (ulong)(b & 0x7Fu) << shift;
            if ((b & 0x80u) == 0)
            {
                return result;
            }
            shift += 7;
            if (shift >= 70)
            {
                throw new InvalidDataException("Malformed Protobuf varint exceeds 10 bytes.");
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public uint ReadVarint32() => (uint)ReadVarint64();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int ReadInt32() => (int)ReadVarint64();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long ReadInt64() => (long)ReadVarint64();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool ReadBool() => ReadVarint64() != 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int ReadSInt32()
    {
        uint n = ReadVarint32();
        return (int)((n >> 1) ^ (uint)-(int)(n & 1u));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long ReadSInt64()
    {
        ulong n = ReadVarint64();
        return (long)((n >> 1) ^ (ulong)-(long)(n & 1ul));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public uint ReadFixed32()
    {
        EnsureAvailable(4);
        uint value = BinaryPrimitives.ReadUInt32LittleEndian(_data.Slice(_offset, 4));
        _offset += 4;
        return value;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int ReadSFixed32() => (int)ReadFixed32();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float ReadFloat()
    {
        EnsureAvailable(4);
        float value = BinaryPrimitives.ReadSingleLittleEndian(_data.Slice(_offset, 4));
        _offset += 4;
        return value;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ulong ReadFixed64()
    {
        EnsureAvailable(8);
        ulong value = BinaryPrimitives.ReadUInt64LittleEndian(_data.Slice(_offset, 8));
        _offset += 8;
        return value;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long ReadSFixed64() => (long)ReadFixed64();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double ReadDouble()
    {
        EnsureAvailable(8);
        double value = BinaryPrimitives.ReadDoubleLittleEndian(_data.Slice(_offset, 8));
        _offset += 8;
        return value;
    }

    public ReadOnlySpan<byte> ReadBytesSpan()
    {
        ulong rawLen = ReadVarint64();
        if (rawLen > int.MaxValue || rawLen > (ulong)(_data.Length - _offset))
        {
            throw new InvalidDataException($"Invalid Protobuf length-delimited size: {rawLen} ({Remaining} remaining).");
        }
        int length = (int)rawLen;
        ReadOnlySpan<byte> slice = _data.Slice(_offset, length);
        _offset += length;
        return slice;
    }

    public byte[] ReadBytes() => ReadBytesSpan().ToArray();

    public string ReadString()
    {
        ReadOnlySpan<byte> span = ReadBytesSpan();
        return span.IsEmpty ? string.Empty : Encoding.UTF8.GetString(span);
    }

    /// <summary>
    /// Reads packed or unpacked varint int64 values into <paramref name="dest"/>.
    /// </summary>
    public void ReadRepeatedInt64(ProtobufWireType wireType, List<long> dest)
    {
        if (wireType == ProtobufWireType.LengthDelimited)
        {
            var sub = new ProtobufReader(ReadBytesSpan());
            while (!sub.IsAtEnd)
            {
                dest.Add(sub.ReadInt64());
            }
        }
        else if (wireType == ProtobufWireType.Varint)
        {
            dest.Add(ReadInt64());
        }
        else
        {
            throw new InvalidDataException($"Unexpected wire type {wireType} for repeated int64.");
        }
    }

    public void ReadRepeatedUInt64(ProtobufWireType wireType, List<ulong> dest)
    {
        if (wireType == ProtobufWireType.LengthDelimited)
        {
            var sub = new ProtobufReader(ReadBytesSpan());
            while (!sub.IsAtEnd)
            {
                dest.Add(sub.ReadVarint64());
            }
        }
        else if (wireType == ProtobufWireType.Varint)
        {
            dest.Add(ReadVarint64());
        }
        else
        {
            throw new InvalidDataException($"Unexpected wire type {wireType} for repeated uint64.");
        }
    }

    public void ReadRepeatedInt32(ProtobufWireType wireType, List<int> dest)
    {
        if (wireType == ProtobufWireType.LengthDelimited)
        {
            var sub = new ProtobufReader(ReadBytesSpan());
            while (!sub.IsAtEnd)
            {
                dest.Add(sub.ReadInt32());
            }
        }
        else if (wireType == ProtobufWireType.Varint)
        {
            dest.Add(ReadInt32());
        }
        else
        {
            throw new InvalidDataException($"Unexpected wire type {wireType} for repeated int32.");
        }
    }

    public void ReadRepeatedFloat(ProtobufWireType wireType, List<float> dest)
    {
        if (wireType == ProtobufWireType.LengthDelimited)
        {
            var sub = new ProtobufReader(ReadBytesSpan());
            while (!sub.IsAtEnd)
            {
                dest.Add(sub.ReadFloat());
            }
        }
        else if (wireType == ProtobufWireType.Fixed32)
        {
            dest.Add(ReadFloat());
        }
        else
        {
            throw new InvalidDataException($"Unexpected wire type {wireType} for repeated float.");
        }
    }

    public void ReadRepeatedDouble(ProtobufWireType wireType, List<double> dest)
    {
        if (wireType == ProtobufWireType.LengthDelimited)
        {
            var sub = new ProtobufReader(ReadBytesSpan());
            while (!sub.IsAtEnd)
            {
                dest.Add(sub.ReadDouble());
            }
        }
        else if (wireType == ProtobufWireType.Fixed64)
        {
            dest.Add(ReadDouble());
        }
        else
        {
            throw new InvalidDataException($"Unexpected wire type {wireType} for repeated double.");
        }
    }

    public void SkipField(ProtobufWireType wireType) => SkipField(wireType, 0);

    private void SkipField(ProtobufWireType wireType, int depth)
    {
        switch (wireType)
        {
            case ProtobufWireType.Varint:
                _ = ReadVarint64();
                break;
            case ProtobufWireType.Fixed64:
                EnsureAvailable(8);
                _offset += 8;
                break;
            case ProtobufWireType.LengthDelimited:
                ulong rawLen = ReadVarint64();
                if (rawLen > int.MaxValue || rawLen > (ulong)(_data.Length - _offset))
                {
                    throw new InvalidDataException($"Invalid Protobuf length-delimited size: {rawLen} ({Remaining} remaining).");
                }
                _offset += (int)rawLen;
                break;
            case ProtobufWireType.Fixed32:
                EnsureAvailable(4);
                _offset += 4;
                break;
            case ProtobufWireType.StartGroup:
                if (depth >= MaxRecursionDepth)
                {
                    throw new InvalidDataException($"Protobuf StartGroup nesting exceeds maximum depth ({MaxRecursionDepth}).");
                }
                while (TryReadTag(out _, out ProtobufWireType innerType))
                {
                    if (innerType == ProtobufWireType.EndGroup)
                    {
                        break;
                    }
                    SkipField(innerType, depth + 1);
                }
                break;
            case ProtobufWireType.EndGroup:
                break;
            default:
                throw new InvalidDataException($"Unsupported Protobuf wire type: {(int)wireType}");
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private readonly void EnsureAvailable(int count)
    {
        if ((uint)count > (uint)(_data.Length - _offset))
        {
            throw new InvalidDataException($"Unexpected end of Protobuf payload: needed {count} bytes, {Remaining} remaining.");
        }
    }
}
