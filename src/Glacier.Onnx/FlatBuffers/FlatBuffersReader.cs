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

    public int GetRootTableOffset()
    {
        int offset = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(_buffer.AsSpan(0, 4)));
        if (offset < 4 || offset >= _buffer.Length)
        {
            throw new InvalidDataException($"Invalid FlatBuffers root offset: {offset}");
        }
        return offset;
    }

    public int GetFieldOffset(int tablePos, int fieldIndex)
    {
        int soffset = BinaryPrimitives.ReadInt32LittleEndian(_buffer.AsSpan(tablePos, 4));
        int vtablePos = tablePos - soffset;
        if (vtablePos < 0 || vtablePos + 4 > _buffer.Length)
        {
            throw new InvalidDataException($"Invalid FlatBuffers vtable position: {vtablePos}");
        }
        ushort vtableLen = BinaryPrimitives.ReadUInt16LittleEndian(_buffer.AsSpan(vtablePos, 2));
        int entryOffset = 4 + fieldIndex * 2;
        if (entryOffset + 2 > vtableLen)
        {
            return 0;
        }
        ushort relOffset = BinaryPrimitives.ReadUInt16LittleEndian(_buffer.AsSpan(vtablePos + entryOffset, 2));
        return relOffset == 0 ? 0 : tablePos + relOffset;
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
        return pos == 0 ? defaultValue : BinaryPrimitives.ReadInt32LittleEndian(_buffer.AsSpan(pos, 4));
    }

    public uint ReadUInt32(int tablePos, int fieldIndex, uint defaultValue = 0)
    {
        int pos = GetFieldOffset(tablePos, fieldIndex);
        return pos == 0 ? defaultValue : BinaryPrimitives.ReadUInt32LittleEndian(_buffer.AsSpan(pos, 4));
    }

    public long ReadInt64(int tablePos, int fieldIndex, long defaultValue = 0)
    {
        int pos = GetFieldOffset(tablePos, fieldIndex);
        return pos == 0 ? defaultValue : BinaryPrimitives.ReadInt64LittleEndian(_buffer.AsSpan(pos, 8));
    }

    public float ReadFloat(int tablePos, int fieldIndex, float defaultValue = 0f)
    {
        int pos = GetFieldOffset(tablePos, fieldIndex);
        return pos == 0 ? defaultValue : BinaryPrimitives.ReadSingleLittleEndian(_buffer.AsSpan(pos, 4));
    }

    public int ReadTableOffset(int tablePos, int fieldIndex)
    {
        int pos = GetFieldOffset(tablePos, fieldIndex);
        if (pos == 0) return 0;
        return pos + checked((int)BinaryPrimitives.ReadUInt32LittleEndian(_buffer.AsSpan(pos, 4)));
    }

    public string ReadString(int tablePos, int fieldIndex)
    {
        int pos = GetFieldOffset(tablePos, fieldIndex);
        if (pos == 0) return string.Empty;
        int strStart = pos + checked((int)BinaryPrimitives.ReadUInt32LittleEndian(_buffer.AsSpan(pos, 4)));
        return ReadStringAt(strStart);
    }

    public string ReadStringAt(int strStart)
    {
        int len = BinaryPrimitives.ReadInt32LittleEndian(_buffer.AsSpan(strStart, 4));
        if (len < 0 || strStart + 4 + len > _buffer.Length)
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
        int vecStart = pos + checked((int)BinaryPrimitives.ReadUInt32LittleEndian(_buffer.AsSpan(pos, 4)));
        int count = BinaryPrimitives.ReadInt32LittleEndian(_buffer.AsSpan(vecStart, 4));
        if (count < 0)
        {
            throw new InvalidDataException($"Negative FlatBuffers vector count: {count}");
        }
        dataStart = vecStart + 4;
        return count;
    }

    public byte[] ReadByteVector(int tablePos, int fieldIndex)
    {
        int count = GetVectorCount(tablePos, fieldIndex, out int start);
        if (count == 0) return [];
        byte[] result = new byte[count];
        _buffer.AsSpan(start, count).CopyTo(result);
        return result;
    }

    public int[] ReadInt32Vector(int tablePos, int fieldIndex)
    {
        int count = GetVectorCount(tablePos, fieldIndex, out int start);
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
        int count = GetVectorCount(tablePos, fieldIndex, out int start);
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
        int count = GetVectorCount(tablePos, fieldIndex, out int start);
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
        int count = GetVectorCount(tablePos, fieldIndex, out int start);
        if (count == 0) return [];
        int[] offsets = new int[count];
        for (int i = 0; i < count; i++)
        {
            int elemPos = start + i * 4;
            offsets[i] = elemPos + checked((int)BinaryPrimitives.ReadUInt32LittleEndian(_buffer.AsSpan(elemPos, 4)));
        }
        return offsets;
    }

    public string[] ReadStringVector(int tablePos, int fieldIndex)
    {
        int count = GetVectorCount(tablePos, fieldIndex, out int start);
        if (count == 0) return [];
        string[] result = new string[count];
        for (int i = 0; i < count; i++)
        {
            int elemPos = start + i * 4;
            int strStart = elemPos + checked((int)BinaryPrimitives.ReadUInt32LittleEndian(_buffer.AsSpan(elemPos, 4)));
            result[i] = ReadStringAt(strStart);
        }
        return result;
    }
}
