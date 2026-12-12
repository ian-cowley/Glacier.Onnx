using System.Buffers.Binary;
using System.Text;

namespace Glacier.Onnx.FlatBuffers;

/// <summary>
/// Pure C# Native AOT binary FlatBuffers builder writing standard little-endian back-to-front tables, vtables, vectors, and strings.
/// </summary>
public sealed class FlatBuffersWriter
{
    private byte[] _buffer;
    private int _space;
    private int _minAlign = 1;
    private int[] _vtable = new int[16];
    private int _vtableSize;
    private bool _nested;
    private int _objectStart;
    private readonly List<int> _vtables = [];

    public FlatBuffersWriter(int initialCapacity = 4096)
    {
        _buffer = new byte[Math.Max(64, initialCapacity)];
        _space = _buffer.Length;
    }

    public int Offset => _buffer.Length - _space;

    private void GrowBuffer()
    {
        int oldSize = _buffer.Length;
        int newSize = oldSize * 2;
        byte[] next = new byte[newSize];
        int used = oldSize - _space;
        Buffer.BlockCopy(_buffer, _space, next, newSize - used, used);
        _buffer = next;
        _space = newSize - used;
    }

    private void Prep(int size, int additionalBytes)
    {
        if (size > _minAlign)
        {
            _minAlign = size;
        }
        int alignSize = ((~(_buffer.Length - _space + additionalBytes)) + 1) & (size - 1);
        while (_space < alignSize + size + additionalBytes)
        {
            GrowBuffer();
        }
        Pad(alignSize);
    }

    private void Pad(int byteSize)
    {
        for (int i = 0; i < byteSize; i++)
        {
            _buffer[--_space] = 0;
        }
    }

    private void PutByte(byte x) => _buffer[--_space] = x;

    private void PutShort(short x)
    {
        _space -= 2;
        BinaryPrimitives.WriteInt16LittleEndian(_buffer.AsSpan(_space, 2), x);
    }

    private void PutUShort(ushort x)
    {
        _space -= 2;
        BinaryPrimitives.WriteUInt16LittleEndian(_buffer.AsSpan(_space, 2), x);
    }

    private void PutInt(int x)
    {
        _space -= 4;
        BinaryPrimitives.WriteInt32LittleEndian(_buffer.AsSpan(_space, 4), x);
    }

    private void PutUInt(uint x)
    {
        _space -= 4;
        BinaryPrimitives.WriteUInt32LittleEndian(_buffer.AsSpan(_space, 4), x);
    }

    private void PutLong(long x)
    {
        _space -= 8;
        BinaryPrimitives.WriteInt64LittleEndian(_buffer.AsSpan(_space, 8), x);
    }

    private void PutFloat(float x)
    {
        _space -= 4;
        BinaryPrimitives.WriteSingleLittleEndian(_buffer.AsSpan(_space, 4), x);
    }

    private void PutOffset(int off)
    {
        Prep(4, 0);
        int rel = Offset - off + 4;
        PutInt(rel);
    }

    public int CreateString(string? s)
    {
        if (string.IsNullOrEmpty(s))
        {
            // Write empty string
            Prep(4, 1);
            PutByte(0);
            PutInt(0);
            return Offset;
        }

        int byteCount = Encoding.UTF8.GetByteCount(s);
        Prep(4, byteCount + 1);
        PutByte(0);
        _space -= byteCount;
        Encoding.UTF8.GetBytes(s, _buffer.AsSpan(_space, byteCount));
        PutInt(byteCount);
        return Offset;
    }

    public int CreateByteVector(ReadOnlySpan<byte> data)
    {
        Prep(4, data.Length);
        _space -= data.Length;
        data.CopyTo(_buffer.AsSpan(_space, data.Length));
        PutInt(data.Length);
        return Offset;
    }

    public int CreateInt32Vector(ReadOnlySpan<int> data)
    {
        Prep(4, data.Length * 4);
        for (int i = data.Length - 1; i >= 0; i--)
        {
            PutInt(data[i]);
        }
        PutInt(data.Length);
        return Offset;
    }

    public int CreateInt64Vector(ReadOnlySpan<long> data)
    {
        Prep(8, data.Length * 8);
        for (int i = data.Length - 1; i >= 0; i--)
        {
            PutLong(data[i]);
        }
        PutInt(data.Length);
        return Offset;
    }

    public int CreateFloatVector(ReadOnlySpan<float> data)
    {
        Prep(4, data.Length * 4);
        for (int i = data.Length - 1; i >= 0; i--)
        {
            PutFloat(data[i]);
        }
        PutInt(data.Length);
        return Offset;
    }

    public int CreateOffsetVector(ReadOnlySpan<int> offsets)
    {
        Prep(4, offsets.Length * 4);
        for (int i = offsets.Length - 1; i >= 0; i--)
        {
            PutOffset(offsets[i]);
        }
        PutInt(offsets.Length);
        return Offset;
    }

    public void StartTable(int numFields)
    {
        if (_nested)
        {
            throw new InvalidOperationException("Nested FlatBuffers tables are not supported without finishing the current table.");
        }
        if (_vtable.Length < numFields)
        {
            _vtable = new int[numFields];
        }
        Array.Clear(_vtable, 0, numFields);
        _vtableSize = numFields;
        _nested = true;
        _objectStart = Offset;
    }

    private void Slot(int fieldIndex) => _vtable[fieldIndex] = Offset;

    public void AddByte(int fieldIndex, byte value, byte defaultValue = 0)
    {
        if (value != defaultValue)
        {
            Prep(1, 0);
            PutByte(value);
            Slot(fieldIndex);
        }
    }

    public void AddSByte(int fieldIndex, sbyte value, sbyte defaultValue = 0)
    {
        if (value != defaultValue)
        {
            Prep(1, 0);
            PutByte(unchecked((byte)value));
            Slot(fieldIndex);
        }
    }

    public void AddBool(int fieldIndex, bool value, bool defaultValue = false)
    {
        if (value != defaultValue)
        {
            Prep(1, 0);
            PutByte(value ? (byte)1 : (byte)0);
            Slot(fieldIndex);
        }
    }

    public void AddInt32(int fieldIndex, int value, int defaultValue = 0)
    {
        if (value != defaultValue)
        {
            Prep(4, 0);
            PutInt(value);
            Slot(fieldIndex);
        }
    }

    public void AddUInt32(int fieldIndex, uint value, uint defaultValue = 0)
    {
        if (value != defaultValue)
        {
            Prep(4, 0);
            PutUInt(value);
            Slot(fieldIndex);
        }
    }

    public void AddInt64(int fieldIndex, long value, long defaultValue = 0)
    {
        if (value != defaultValue)
        {
            Prep(8, 0);
            PutLong(value);
            Slot(fieldIndex);
        }
    }

    public void AddFloat(int fieldIndex, float value, float defaultValue = 0f)
    {
        if (value != defaultValue)
        {
            Prep(4, 0);
            PutFloat(value);
            Slot(fieldIndex);
        }
    }

    public void AddOffset(int fieldIndex, int offset)
    {
        if (offset != 0)
        {
            PutOffset(offset);
            Slot(fieldIndex);
        }
    }

    public int EndTable()
    {
        if (!_nested)
        {
            throw new InvalidOperationException("EndTable called without StartTable.");
        }
        Prep(4, 0);
        PutInt(0); // placeholder for vtable soffset
        int vtableloc = Offset;

        int nonZeroFields = _vtableSize;
        while (nonZeroFields > 0 && _vtable[nonZeroFields - 1] == 0)
        {
            nonZeroFields--;
        }

        for (int i = nonZeroFields - 1; i >= 0; i--)
        {
            ushort off = _vtable[i] != 0 ? checked((ushort)(vtableloc - _vtable[i])) : (ushort)0;
            PutUShort(off);
        }

        const int standardFields = 2;
        PutUShort(checked((ushort)(vtableloc - _objectStart)));
        PutUShort(checked((ushort)((nonZeroFields + standardFields) * 2)));

        int existingVtable = 0;
        int currentVtablePos = _space;
        int currentVtableLen = BinaryPrimitives.ReadUInt16LittleEndian(_buffer.AsSpan(currentVtablePos, 2));

        foreach (int vtOffset in _vtables)
        {
            int vtPos = _buffer.Length - vtOffset;
            ushort vtLen = BinaryPrimitives.ReadUInt16LittleEndian(_buffer.AsSpan(vtPos, 2));
            if (vtLen == currentVtableLen &&
                _buffer.AsSpan(vtPos, vtLen).SequenceEqual(_buffer.AsSpan(currentVtablePos, vtLen)))
            {
                existingVtable = vtOffset;
                break;
            }
        }

        int finalVtableOffset;
        if (existingVtable != 0)
        {
            // Discard newly written vtable
            _space = _buffer.Length - vtableloc;
            finalVtableOffset = existingVtable;
        }
        else
        {
            finalVtableOffset = Offset;
            _vtables.Add(finalVtableOffset);
        }

        int objPos = _buffer.Length - vtableloc;
        BinaryPrimitives.WriteInt32LittleEndian(_buffer.AsSpan(objPos, 4), finalVtableOffset - vtableloc);
        _nested = false;
        return vtableloc;
    }

    public byte[] Finish(int rootTableOffset, string? fileIdentifier = null)
    {
        int align = Math.Max(_minAlign, 4);
        if (fileIdentifier is not null)
        {
            if (fileIdentifier.Length != 4)
            {
                throw new ArgumentException("FlatBuffers file identifier must be exactly 4 ASCII characters.", nameof(fileIdentifier));
            }
            Prep(align, 8);
            for (int i = 3; i >= 0; i--)
            {
                PutByte((byte)fileIdentifier[i]);
            }
        }
        else
        {
            Prep(align, 4);
        }

        int rel = Offset - rootTableOffset + 4;
        PutInt(rel);
        return _buffer.AsSpan(_space).ToArray();
    }
}
