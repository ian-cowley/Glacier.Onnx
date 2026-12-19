using System.Buffers.Binary;
using System.Text;

namespace Glacier.Onnx.FlatBuffers;

/// <summary>
/// Pure C# Native AOT binary FlatBuffers reader over <see cref="ReadOnlyMemory{T}"/> / <see cref="ReadOnlySpan{T}"/>.
/// </summary>
public sealed class FlatBuffersReader
{
    private readonly byte[] _buffer;

    public FlatBuffersReader(byte[] data)
    {
        if (data.Length < 4)
        {
            throw new InvalidDataException("FlatBuffer payload is smaller than 4 bytes.");
        }
        _buffer = data;
    }

    public ReadOnlySpan<byte> Data => _buffer;

    public bool HasFileIdentifier(string identifier)
    {
        if (identifier.Length != 4 || _buffer.Length < 8)
        {
            return false;
        }
        return _buffer[4] == (byte)identifier[0]
            && _buffer[5] == (byte)identifier[1]
            && _buffer[6] == (byte)identifier[2]
            && _buffer[7] == (byte)identifier[3];
    }

    public string GetFileIdentifier()
    {
        if (_buffer.Length < 8)
        {
            return string.Empty;
        }
        return Encoding.ASCII.GetString(_buffer, 4, 4);
    }

    private void EnsureRange(long offset, long length)
    {
        if (offset < 0 || length < 0 || offset > _buffer.Length || length > _buffer.Length - offset)
        {
            throw new InvalidDataException($"FlatBuffers range [{offset}..+{length}) exceeds buffer length {_buffer.Length}.");
        }
    }

    private int ReadOffsetTarget(int pos)
    {
        EnsureRange(pos, 4);
        uint rel = BinaryPrimitives.ReadUInt32LittleEndian(_buffer.AsSpan(pos, 4));
        long target = (long)pos + rel;
        if (target < 0 || target > _buffer.Length - 4)
        {
            throw new InvalidDataException($"Invalid FlatBuffers relative offset target: {target} (buffer length {_buffer.Length}).");
        }
        return (int)target;
    }

    public int GetRootTableOffset()
    {
        uint rawOffset = BinaryPrimitives.ReadUInt32LittleEndian(_buffer.AsSpan(0, 4));
        if (rawOffset < 4 || rawOffset > (uint)(_buffer.Length - 4))
        {
            throw new InvalidDataException($"Invalid FlatBuffers root offset: {rawOffset}");
        }
        return (int)rawOffset;
    }

    public int GetFieldOffset(int tablePos, int fieldIndex)
    {
        if ((uint)tablePos > (uint)(_buffer.Length - 4))
        {
            throw new InvalidDataException($"Invalid FlatBuffers table position: {tablePos}");
        }
        if (fieldIndex < 0)
        {
            throw new InvalidDataException($"Invalid FlatBuffers field index: {fieldIndex}");
        }
        int soffset = BinaryPrimitives.ReadInt32LittleEndian(_buffer.AsSpan(tablePos, 4));
        long vtablePos = (long)tablePos - soffset;
        if (vtablePos < 0 || vtablePos > _buffer.Length - 4)
        {
            throw new InvalidDataException($"Invalid FlatBuffers vtable position: {vtablePos}");
        }
        ushort vtableLen = BinaryPrimitives.ReadUInt16LittleEndian(_buffer.AsSpan((int)vtablePos, 2));
        if (vtableLen < 4 || vtablePos > _buffer.Length - vtableLen)
        {
            throw new InvalidDataException($"Invalid FlatBuffers vtable length: {vtableLen}");
        }
        long entryOffset = 4L + (long)fieldIndex * 2;
        if (entryOffset + 2 > vtableLen)
        {
            return 0;
        }
        ushort relOffset = BinaryPrimitives.ReadUInt16LittleEndian(_buffer.AsSpan((int)(vtablePos + entryOffset), 2));
        if (relOffset == 0)
        {
            return 0;
        }
        long fieldPos = (long)tablePos + relOffset;
        if (fieldPos < 0 || fieldPos >= _buffer.Length)
        {
            throw new InvalidDataException($"Invalid FlatBuffers field position: {fieldPos}");
        }
        return (int)fieldPos;
    }

    public bool HasField(int tablePos, int fieldIndex) => GetFieldOffset(tablePos, fieldIndex) != 0;

    public byte ReadByte(int tablePos, int fieldIndex, byte defaultValue = 0)
    {
        int pos = GetFieldOffset(tablePos, fieldIndex);
        return pos == 0 ? defaultValue : _buffer[pos];
    }

    public sbyte ReadSByte(int tablePos, int fieldIndex, sbyte defaultValue = 0)
    {
        int pos = GetFieldOffset(tablePos, fieldIndex);
        return pos == 0 ? defaultValue : unchecked((sbyte)_buffer[pos]);
    }

    public bool ReadBool(int tablePos, int fieldIndex, bool defaultValue = false)
    {
        int pos = GetFieldOffset(tablePos, fieldIndex);
        return pos == 0 ? defaultValue : _buffer[pos] != 0;
    }

    public int ReadInt32(int tablePos, int fieldIndex, int defaultValue = 0)
    {
        int pos = GetFieldOffset(tablePos, fieldIndex);
        if (pos == 0) return defaultValue;
        EnsureRange(pos, 4);
        return BinaryPrimitives.ReadInt32LittleEndian(_buffer.AsSpan(pos, 4));
    }

    public uint ReadUInt32(int tablePos, int fieldIndex, uint defaultValue = 0)
    {
        int pos = GetFieldOffset(tablePos, fieldIndex);
        if (pos == 0) return defaultValue;
        EnsureRange(pos, 4);
        return BinaryPrimitives.ReadUInt32LittleEndian(_buffer.AsSpan(pos, 4));
    }

    public long ReadInt64(int tablePos, int fieldIndex, long defaultValue = 0)
    {
        int pos = GetFieldOffset(tablePos, fieldIndex);
        if (pos == 0) return defaultValue;
        EnsureRange(pos, 8);
        return BinaryPrimitives.ReadInt64LittleEndian(_buffer.AsSpan(pos, 8));
    }

    public float ReadFloat(int tablePos, int fieldIndex, float defaultValue = 0f)
    {
        int pos = GetFieldOffset(tablePos, fieldIndex);
        if (pos == 0) return defaultValue;
        EnsureRange(pos, 4);
        return BinaryPrimitives.ReadSingleLittleEndian(_buffer.AsSpan(pos, 4));
    }

    public int ReadTableOffset(int tablePos, int fieldIndex)
    {
        int pos = GetFieldOffset(tablePos, fieldIndex);
        if (pos == 0) return 0;
        return ReadOffsetTarget(pos);
    }

    public string ReadString(int tablePos, int fieldIndex)
    {
        int pos = GetFieldOffset(tablePos, fieldIndex);
        if (pos == 0) return string.Empty;
        return ReadStringAt(ReadOffsetTarget(pos));
    }

    public string ReadStringAt(int strStart)
    {
        EnsureRange(strStart, 4);
        int len = BinaryPrimitives.ReadInt32LittleEndian(_buffer.AsSpan(strStart, 4));
        if (len < 0 || (long)strStart + 4 + len > _buffer.Length)
        {
            throw new InvalidDataException($"Invalid FlatBuffers string length: {len}");
        }
        return len == 0 ? string.Empty : Encoding.UTF8.GetString(_buffer, strStart + 4, len);
    }

    public int GetVectorCount(int tablePos, int fieldIndex, out int dataStart)
    {
        int pos = GetFieldOffset(tablePos, fieldIndex);
        if (pos == 0)
        {
            dataStart = 0;
            return 0;
        }
        int vecStart = ReadOffsetTarget(pos);
        int count = BinaryPrimitives.ReadInt32LittleEndian(_buffer.AsSpan(vecStart, 4));
        if (count < 0)
        {
            throw new InvalidDataException($"Negative FlatBuffers vector count: {count}");
        }
        dataStart = vecStart + 4;
        return count;
    }

    private int GetCheckedVectorCount(int tablePos, int fieldIndex, int elementSize, out int dataStart)
    {
        int count = GetVectorCount(tablePos, fieldIndex, out dataStart);
        if (count > 0)
        {
            long byteLen = (long)count * elementSize;
            if ((long)dataStart + byteLen > _buffer.Length)
            {
                throw new InvalidDataException($"FlatBuffers vector ({count} x {elementSize} B at {dataStart}) exceeds buffer length {_buffer.Length}.");
            }
        }
        return count;
    }

    public byte[] ReadByteVector(int tablePos, int fieldIndex)
    {
        int count = GetCheckedVectorCount(tablePos, fieldIndex, 1, out int start);
        if (count == 0) return [];
        byte[] result = new byte[count];
        _buffer.AsSpan(start, count).CopyTo(result);
        return result;
    }

    public int[] ReadInt32Vector(int tablePos, int fieldIndex)
    {
        int count = GetCheckedVectorCount(tablePos, fieldIndex, 4, out int start);
        if (count == 0) return [];
        int[] result = new int[count];
        for (int i = 0; i < count; i++)
        {
            result[i] = BinaryPrimitives.ReadInt32LittleEndian(_buffer.AsSpan(start + i * 4, 4));
        }
        return result;
    }

    public long[] ReadInt64Vector(int tablePos, int fieldIndex)
    {
        int count = GetCheckedVectorCount(tablePos, fieldIndex, 8, out int start);
        if (count == 0) return [];
        long[] result = new long[count];
        for (int i = 0; i < count; i++)
        {
            result[i] = BinaryPrimitives.ReadInt64LittleEndian(_buffer.AsSpan(start + i * 8, 8));
        }
        return result;
    }

    public float[] ReadFloatVector(int tablePos, int fieldIndex)
    {
        int count = GetCheckedVectorCount(tablePos, fieldIndex, 4, out int start);
        if (count == 0) return [];
        float[] result = new float[count];
        for (int i = 0; i < count; i++)
        {
            result[i] = BinaryPrimitives.ReadSingleLittleEndian(_buffer.AsSpan(start + i * 4, 4));
        }
        return result;
    }

    public int[] ReadTableVectorOffsets(int tablePos, int fieldIndex)
    {
        int count = GetCheckedVectorCount(tablePos, fieldIndex, 4, out int start);
        if (count == 0) return [];
        int[] offsets = new int[count];
        for (int i = 0; i < count; i++)
        {
            int elemPos = start + i * 4;
            offsets[i] = ReadOffsetTarget(elemPos);
        }
        return offsets;
    }

    public string[] ReadStringVector(int tablePos, int fieldIndex)
    {
        int count = GetCheckedVectorCount(tablePos, fieldIndex, 4, out int start);
        if (count == 0) return [];
        string[] result = new string[count];
        for (int i = 0; i < count; i++)
        {
            int elemPos = start + i * 4;
            result[i] = ReadStringAt(ReadOffsetTarget(elemPos));
        }
        return result;
    }
}
