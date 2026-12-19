using System.Buffers.Binary;
using System.Text;
using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Keras;

/// <summary>
/// Pure C# Native AOT HDF5 binary reader supporting Superblock v0/v1 and v2/v3,
/// v1 groups (SNOD/TREE/HEAP) and v2 groups (Link messages), and compact/contiguous datasets.
/// Used to extract weights from Keras .h5 / .keras model.weights.h5 files.
/// </summary>
public static class Hdf5Reader
{
    private const int MaxRecursionDepth = 64;

    private static ReadOnlySpan<byte> Hdf5Signature => [0x89, (byte)'H', (byte)'D', (byte)'F', 0x0D, 0x0A, 0x1A, 0x0A];

    public static bool IsHdf5(ReadOnlySpan<byte> data)
        => data.Length >= 8 && data.Slice(0, 8).SequenceEqual(Hdf5Signature);

    public static Dictionary<string, GlacierTensor> ReadDatasets(ReadOnlySpan<byte> data)
    {
        if (!IsHdf5(data))
        {
            throw new InvalidDataException("Invalid HDF5 signature.");
        }

        byte superblockVersion = data[8];
        int offsetSize;
        int lengthSize;
        ulong rootHeaderAddress;
        ulong rootBTreeAddress = 0;
        ulong rootHeapAddress = 0;

        if (superblockVersion is 0 or 1)
        {
            offsetSize = data[13];
            lengthSize = data[14];
            int pos = 24; // After version/sizes/symtable leaf/internal + consistency flags
            if (superblockVersion == 1)
            {
                pos += 4; // indexed storage internal node k
            }
            // Base address, freespace addr, EOF addr, driver info addr (4 * offsetSize)
            pos += 4 * offsetSize;
            // Root group symbol table entry:
            // link name offset (offsetSize), object header addr (offsetSize), cache type (4), reserved (4), scratchpad (16)
            pos += offsetSize; // skip link name offset
            rootHeaderAddress = ReadOffset(data, pos, offsetSize);
            pos += offsetSize;
            uint cacheType = BinaryPrimitives.ReadUInt32LittleEndian(data.Slice(pos, 4));
            pos += 8; // cacheType + reserved
            if (cacheType == 1)
            {
                rootBTreeAddress = ReadOffset(data, pos, offsetSize);
                rootHeapAddress = ReadOffset(data, pos + offsetSize, offsetSize);
            }
        }
        else if (superblockVersion is 2 or 3)
        {
            offsetSize = data[9];
            lengthSize = data[10];
            // flags (1) + base(off) + superblock_ext(off) + eof(off) + root_group_obj_header(off)
            int pos = 12 + 3 * offsetSize;
            rootHeaderAddress = ReadOffset(data, pos, offsetSize);
        }
        else
        {
            throw new NotSupportedException($"Unsupported HDF5 superblock version {superblockVersion}.");
        }

        var ctx = new Hdf5Context(data.ToArray(), offsetSize, lengthSize);
        var result = new Dictionary<string, GlacierTensor>(StringComparer.Ordinal);
        TraverseGroup(ctx, string.Empty, rootHeaderAddress, rootBTreeAddress, rootHeapAddress, result);
        return result;
    }

    private sealed class Hdf5Context(byte[] data, int offsetSize, int lengthSize)
    {
        public byte[] Data { get; } = data;
        public int OffsetSize { get; } = offsetSize;
        public int LengthSize { get; } = lengthSize;
        public HashSet<long> VisitedGroups { get; } = [];
        public HashSet<long> VisitedContinuations { get; } = [];
    }

    private static void TraverseGroup(
        Hdf5Context ctx,
        string prefix,
        ulong headerAddr,
        ulong btreeAddr,
        ulong heapAddr,
        Dictionary<string, GlacierTensor> result,
        int depth = 0)
    {
        if (depth > MaxRecursionDepth)
        {
            throw new InvalidDataException($"HDF5 group nesting exceeds maximum depth ({MaxRecursionDepth}).");
        }
        if (headerAddr >= (ulong)ctx.Data.Length)
        {
            return;
        }
        if (!ctx.VisitedGroups.Add((long)headerAddr))
        {
            return;
        }

        var info = ReadObjectHeader(ctx, headerAddr);

        // If this is a dataset (has dataspace + datatype + data layout)
        if (info.Shape is not null && info.DataType != GlacierDataType.Unknown && info.RawData is not null)
        {
            string name = prefix.TrimStart('/');
            result[name] = new GlacierTensor
            {
                Name = name,
                DataType = info.DataType,
                Shape = info.Shape,
                RawData = info.RawData
            };
            return;
        }

        if (btreeAddr == 0)
        {
            btreeAddr = info.SymbolTableBTreeAddr;
            heapAddr = info.SymbolTableHeapAddr;
        }

        // Traverse v1 symbol table B-tree if present
        if (btreeAddr != 0 && heapAddr != 0 && !IsUndefinedAddress(btreeAddr, ctx.OffsetSize))
        {
            foreach (var child in ReadV1GroupChildren(ctx, btreeAddr, heapAddr))
            {
                string childPath = string.IsNullOrEmpty(prefix) ? child.Name : $"{prefix}/{child.Name}";
                TraverseGroup(ctx, childPath, child.ObjectHeaderAddr, child.BTreeAddr, child.HeapAddr, result, depth + 1);
            }
        }

        // Traverse v2 Link messages if present
        foreach (var link in info.Links)
        {
            if (link.ObjectHeaderAddr != 0)
            {
                string childPath = string.IsNullOrEmpty(prefix) ? link.Name : $"{prefix}/{link.Name}";
                TraverseGroup(ctx, childPath, link.ObjectHeaderAddr, 0, 0, result, depth + 1);
            }
        }
    }

    private sealed class Hdf5ObjectInfo
    {
        public long[]? Shape;
        public GlacierDataType DataType = GlacierDataType.Unknown;
        public byte[]? RawData;
        public ulong SymbolTableBTreeAddr;
        public ulong SymbolTableHeapAddr;
        public List<(string Name, ulong ObjectHeaderAddr)> Links { get; } = [];
    }

    private static Hdf5ObjectInfo ReadObjectHeader(Hdf5Context ctx, ulong addr)
    {
        var info = new Hdf5ObjectInfo();
        if (addr >= (ulong)ctx.Data.Length) return info;
        int pos = checked((int)addr);

        if (pos + 4 <= ctx.Data.Length && ctx.Data[pos] == (byte)'O' && ctx.Data[pos + 1] == (byte)'H' &&
            ctx.Data[pos + 2] == (byte)'D' && ctx.Data[pos + 3] == (byte)'R')
        {
            // Object Header v2
            byte version = ctx.Data[pos + 4];
            if (version != 2) return info;
            byte flags = ctx.Data[pos + 5];
            pos += 6;
            if ((flags & 0x20) != 0) pos += 16; // timestamps (4 x 4 bytes)
            if ((flags & 0x10) != 0) pos += 4;  // non-default attr phase change
            int chunkSizeBytes = 1 << (flags & 0x03);
            if (pos + chunkSizeBytes > ctx.Data.Length) return info;
            ulong chunk0Size = ReadLength(ctx.Data, pos, chunkSizeBytes);
            pos += chunkSizeBytes;
            int remaining = ctx.Data.Length - pos;
            int end = chunk0Size >= (ulong)remaining ? ctx.Data.Length : pos + (int)chunk0Size;
            ParseV2Messages(ctx, pos, end, (flags & 0x04) != 0, info, depth: 0);
        }
        else
        {
            // Object Header v1
            if (pos + 16 > ctx.Data.Length) return info;
            byte version = ctx.Data[pos];
            if (version != 1) return info;
            ushort numMsgs = BinaryPrimitives.ReadUInt16LittleEndian(ctx.Data.AsSpan(pos + 2, 2));
            uint headerDataSize = BinaryPrimitives.ReadUInt32LittleEndian(ctx.Data.AsSpan(pos + 8, 4));
            pos += 16; // aligned to 8 bytes (12 bytes header + 4 reserved/padding)
            int remaining = ctx.Data.Length - pos;
            int end = headerDataSize >= (uint)remaining ? ctx.Data.Length : pos + (int)headerDataSize;
            ParseV1Messages(ctx, pos, end, numMsgs, info, depth: 0);
        }

        return info;
    }

    private static void ParseV1Messages(Hdf5Context ctx, int pos, int end, int maxMsgs, Hdf5ObjectInfo info, int depth)
    {
        if (depth > MaxRecursionDepth)
        {
            throw new InvalidDataException($"HDF5 v1 object header continuation nesting exceeds maximum depth ({MaxRecursionDepth}).");
        }

        int readCount = 0;
        while (pos + 8 <= end && readCount < maxMsgs)
        {
            ushort type = BinaryPrimitives.ReadUInt16LittleEndian(ctx.Data.AsSpan(pos, 2));
            ushort msgSize = BinaryPrimitives.ReadUInt16LittleEndian(ctx.Data.AsSpan(pos + 2, 2));
            pos += 8;
            if ((long)pos + msgSize > end) break;

            if (type == 0x0010) // Object Header Continuation
            {
                if (ctx.OffsetSize + ctx.LengthSize <= msgSize)
                {
                    ulong contAddr = ReadOffset(ctx.Data, pos, ctx.OffsetSize);
                    ulong contLen = ReadLength(ctx.Data, pos + ctx.OffsetSize, ctx.LengthSize);
                    if (contAddr < (ulong)ctx.Data.Length && ctx.VisitedContinuations.Add((long)contAddr))
                    {
                        int cPos = (int)contAddr;
                        int remaining = ctx.Data.Length - cPos;
                        int cEnd = contLen >= (ulong)remaining ? ctx.Data.Length : cPos + (int)contLen;
                        ParseV1Messages(ctx, cPos, cEnd, maxMsgs - readCount, info, depth + 1);
                    }
                }
            }
            else
            {
                HandleHeaderMessage(ctx, type, pos, msgSize, info);
            }

            int padded = (msgSize + 7) & ~7;
            if (padded > end - pos) break;
            pos += padded;
            readCount++;
        }
    }

    private static void ParseV2Messages(Hdf5Context ctx, int pos, int end, bool creationOrderTracked, Hdf5ObjectInfo info, int depth)
    {
        if (depth > MaxRecursionDepth)
        {
            throw new InvalidDataException($"HDF5 v2 object header continuation nesting exceeds maximum depth ({MaxRecursionDepth}).");
        }

        while (pos + 4 <= end)
        {
            byte type = ctx.Data[pos];
            ushort msgSize = BinaryPrimitives.ReadUInt16LittleEndian(ctx.Data.AsSpan(pos + 1, 2));
            // byte msgFlags = ctx.Data[pos + 3];
            pos += 4;
            if (creationOrderTracked) pos += 2;
            if ((long)pos + msgSize > end) break;

            if (type == 0x10) // Continuation ('OCHK')
            {
                if (ctx.OffsetSize + ctx.LengthSize <= msgSize)
                {
                    ulong contAddr = ReadOffset(ctx.Data, pos, ctx.OffsetSize);
                    ulong contLen = ReadLength(ctx.Data, pos + ctx.OffsetSize, ctx.LengthSize);
                    if (contAddr < (ulong)ctx.Data.Length && ctx.VisitedContinuations.Add((long)contAddr))
                    {
                        int cPos = (int)contAddr;
                        if (cPos + 4 <= ctx.Data.Length && ctx.Data[cPos] == (byte)'O' && ctx.Data[cPos + 1] == (byte)'C')
                        {
                            int remaining = ctx.Data.Length - cPos;
                            int cEnd = contLen >= (ulong)remaining ? ctx.Data.Length : cPos + (int)contLen;
                            if (cPos + 4 <= cEnd - 4)
                            {
                                ParseV2Messages(ctx, cPos + 4, cEnd - 4, creationOrderTracked, info, depth + 1);
                            }
                        }
                    }
                }
            }
            else
            {
                HandleHeaderMessage(ctx, type, pos, msgSize, info);
            }
            pos += msgSize;
        }
    }

    private static void HandleHeaderMessage(Hdf5Context ctx, ushort type, int pos, int size, Hdf5ObjectInfo info)
    {
        switch (type)
        {
            case 0x0001: // Dataspace
                info.Shape = ParseDataspace(ctx, pos);
                break;
            case 0x0003: // Datatype
                info.DataType = ParseDatatype(ctx, pos);
                break;
            case 0x0006: // Link message (v2 groups)
            {
                var link = ParseLinkMessage(ctx, pos, size);
                if (link.HasValue) info.Links.Add(link.Value);
                break;
            }
            case 0x0008: // Data Layout
                info.RawData = ParseDataLayout(ctx, pos, info);
                break;
            case 0x0011: // Symbol Table Message
                info.SymbolTableBTreeAddr = ReadOffset(ctx.Data, pos, ctx.OffsetSize);
                info.SymbolTableHeapAddr = ReadOffset(ctx.Data, pos + ctx.OffsetSize, ctx.OffsetSize);
                break;
        }
    }

    private static long[] ParseDataspace(Hdf5Context ctx, int pos)
    {
        byte version = ctx.Data[pos];
        byte rank = ctx.Data[pos + 1];
        byte flags = ctx.Data[pos + 2];
        int dimPos = version == 1 ? pos + 8 : pos + 4;
        long[] dims = new long[rank];
        for (int i = 0; i < rank; i++)
        {
            dims[i] = checked((long)ReadLength(ctx.Data, dimPos + i * ctx.LengthSize, ctx.LengthSize));
        }
        _ = flags;
        return dims;
    }

    private static GlacierDataType ParseDatatype(Hdf5Context ctx, int pos)
    {
        byte classAndVersion = ctx.Data[pos];
        int dtClass = classAndVersion & 0x0F;
        uint byteSize = BinaryPrimitives.ReadUInt32LittleEndian(ctx.Data.AsSpan(pos + 4, 4));
        if (dtClass == 1) // Floating-point
        {
            return byteSize switch
            {
                2 => GlacierDataType.Float16,
                4 => GlacierDataType.Float32,
                8 => GlacierDataType.Float64,
                _ => GlacierDataType.Unknown
            };
        }
        if (dtClass == 0) // Fixed-point integer
        {
            bool isSigned = (ctx.Data[pos + 1] & 0x08) != 0;
            return (byteSize, isSigned) switch
            {
                (1, true) => GlacierDataType.Int8,
                (1, false) => GlacierDataType.UInt8,
                (2, true) => GlacierDataType.Int16,
                (2, false) => GlacierDataType.UInt16,
                (4, true) => GlacierDataType.Int32,
                (4, false) => GlacierDataType.UInt32,
                (8, true) => GlacierDataType.Int64,
                (8, false) => GlacierDataType.UInt64,
                _ => GlacierDataType.Unknown
            };
        }
        return GlacierDataType.Unknown;
    }

    private static (string Name, ulong ObjectHeaderAddr)? ParseLinkMessage(Hdf5Context ctx, int pos, int size)
    {
        byte version = ctx.Data[pos];
        if (version != 1) return null;
        byte flags = ctx.Data[pos + 1];
        int p = pos + 2;
        if ((flags & 0x08) != 0) p += 1; // link type
        if ((flags & 0x04) != 0) p += 8; // creation order
        if ((flags & 0x10) != 0) p += 1; // charset
        int nameLenSize = 1 << (flags & 0x03);
        int nameLen = checked((int)ReadLength(ctx.Data, p, nameLenSize));
        p += nameLenSize;
        if (p + nameLen > pos + size) return null;
        string name = Encoding.UTF8.GetString(ctx.Data, p, nameLen);
        p += nameLen;
        byte linkType = (flags & 0x08) != 0 ? ctx.Data[pos + 2] : (byte)0;
        if (linkType == 0 && p + ctx.OffsetSize <= pos + size) // Hard link
        {
            ulong targetAddr = ReadOffset(ctx.Data, p, ctx.OffsetSize);
            return (name, targetAddr);
        }
        return null;
    }

    private static byte[]? ParseDataLayout(Hdf5Context ctx, int pos, Hdf5ObjectInfo info)
    {
        byte version = ctx.Data[pos];
        byte layoutClass;
        int p;
        if (version is 1 or 2)
        {
            byte ndims = ctx.Data[pos + 1];
            layoutClass = ctx.Data[pos + 2];
            p = pos + 8; // skip reserved + data address if any
            if (layoutClass == 0) // Compact
            {
                ushort dataSize = BinaryPrimitives.ReadUInt16LittleEndian(ctx.Data.AsSpan(pos + 8 + ndims * 4, 2));
                int dataStart = pos + 8 + ndims * 4 + 2;
                return ctx.Data.AsSpan(dataStart, dataSize).ToArray();
            }
            if (layoutClass == 1) // Contiguous
            {
                ulong addr = ReadOffset(ctx.Data, pos + 8, ctx.OffsetSize);
                if (IsUndefinedAddress(addr, ctx.OffsetSize)) return [];
                long elemCount = 1;
                if (info.Shape is not null)
                {
                    foreach (long d in info.Shape) elemCount *= d;
                }
                int totalBytes = checked((int)(elemCount * info.DataType.ElementSizeBytes()));
                return ctx.Data.AsSpan(checked((int)addr), totalBytes).ToArray();
            }
            _ = p;
        }
        else if (version is 3 or 4)
        {
            layoutClass = ctx.Data[pos + 1];
            p = pos + 2;
            if (layoutClass == 0) // Compact
            {
                ushort dataSize = BinaryPrimitives.ReadUInt16LittleEndian(ctx.Data.AsSpan(p, 2));
                return ctx.Data.AsSpan(p + 2, dataSize).ToArray();
            }
            if (layoutClass == 1) // Contiguous
            {
                ulong addr = ReadOffset(ctx.Data, p, ctx.OffsetSize);
                if (IsUndefinedAddress(addr, ctx.OffsetSize)) return [];
                ulong dataSize = ReadLength(ctx.Data, p + ctx.OffsetSize, ctx.LengthSize);
                return ctx.Data.AsSpan(checked((int)addr), checked((int)dataSize)).ToArray();
            }
        }
        return null;
    }

    private readonly record struct V1GroupEntry(string Name, ulong ObjectHeaderAddr, ulong BTreeAddr, ulong HeapAddr);

    private static List<V1GroupEntry> ReadV1GroupChildren(Hdf5Context ctx, ulong btreeAddr, ulong heapAddr)
    {
        var entries = new List<V1GroupEntry>();
        int heapPos = checked((int)heapAddr);
        if (heapPos + 8 > ctx.Data.Length ||
            ctx.Data[heapPos] != (byte)'H' || ctx.Data[heapPos + 1] != (byte)'E' ||
            ctx.Data[heapPos + 2] != (byte)'A' || ctx.Data[heapPos + 3] != (byte)'P')
        {
            return entries;
        }
        ulong heapDataAddr = ReadOffset(ctx.Data, heapPos + 8 + ctx.LengthSize + ctx.LengthSize, ctx.OffsetSize);
        int heapDataStart = checked((int)heapDataAddr);

        var visitedBTree = new HashSet<ulong>();
        var queue = new Queue<ulong>();
        queue.Enqueue(btreeAddr);
        while (queue.Count > 0)
        {
            ulong cur = queue.Dequeue();
            if (!visitedBTree.Add(cur) || cur >= (ulong)ctx.Data.Length) continue;
            int p = checked((int)cur);
            if (p + 8 > ctx.Data.Length ||
                ctx.Data[p] != (byte)'T' || ctx.Data[p + 1] != (byte)'R' ||
                ctx.Data[p + 2] != (byte)'E' || ctx.Data[p + 3] != (byte)'E')
            {
                continue;
            }
            byte nodeType = ctx.Data[p + 4];
            byte nodeLevel = ctx.Data[p + 5];
            ushort entriesUsed = BinaryPrimitives.ReadUInt16LittleEndian(ctx.Data.AsSpan(p + 6, 2));
            if (nodeType != 0) continue;

            int kPos = p + 8 + 2 * ctx.OffsetSize; // skip left & right sibling
            for (int i = 0; i < entriesUsed; i++)
            {
                // Key (lengthSize) + ChildPointer (offsetSize)
                kPos += ctx.LengthSize;
                ulong childAddr = ReadOffset(ctx.Data, kPos, ctx.OffsetSize);
                kPos += ctx.OffsetSize;

                if (nodeLevel > 0)
                {
                    queue.Enqueue(childAddr);
                }
                else if (childAddr < (ulong)ctx.Data.Length)
                {
                    int snod = checked((int)childAddr);
                    if (snod + 8 <= ctx.Data.Length &&
                        ctx.Data[snod] == (byte)'S' && ctx.Data[snod + 1] == (byte)'N' &&
                        ctx.Data[snod + 2] == (byte)'O' && ctx.Data[snod + 3] == (byte)'D')
                    {
                        ushort numSym = BinaryPrimitives.ReadUInt16LittleEndian(ctx.Data.AsSpan(snod + 6, 2));
                        int ePos = snod + 8;
                        for (int s = 0; s < numSym; s++)
                        {
                            ulong nameOffset = ReadOffset(ctx.Data, ePos, ctx.OffsetSize);
                            ulong objAddr = ReadOffset(ctx.Data, ePos + ctx.OffsetSize, ctx.OffsetSize);
                            uint cacheType = BinaryPrimitives.ReadUInt32LittleEndian(ctx.Data.AsSpan(ePos + 2 * ctx.OffsetSize, 4));
                            ulong bAddr = 0, hAddr = 0;
                            if (cacheType == 1)
                            {
                                bAddr = ReadOffset(ctx.Data, ePos + 2 * ctx.OffsetSize + 8, ctx.OffsetSize);
                                hAddr = ReadOffset(ctx.Data, ePos + 2 * ctx.OffsetSize + 8 + ctx.OffsetSize, ctx.OffsetSize);
                            }
                            string name = ReadNullTerminatedUtf8(ctx.Data, heapDataStart + checked((int)nameOffset));
                            entries.Add(new V1GroupEntry(name, objAddr, bAddr, hAddr));
                            ePos += 2 * ctx.OffsetSize + 8 + 16;
                        }
                    }
                }
            }
        }
        return entries;
    }

    private static string ReadNullTerminatedUtf8(byte[] data, int start)
    {
        if (start < 0 || start >= data.Length) return string.Empty;
        int end = start;
        while (end < data.Length && data[end] != 0) end++;
        return Encoding.UTF8.GetString(data, start, end - start);
    }

    private static ulong ReadOffset(ReadOnlySpan<byte> data, int pos, int size) => ReadLength(data, pos, size);

    private static ulong ReadLength(ReadOnlySpan<byte> data, int pos, int size) => size switch
    {
        1 => data[pos],
        2 => BinaryPrimitives.ReadUInt16LittleEndian(data.Slice(pos, 2)),
        4 => BinaryPrimitives.ReadUInt32LittleEndian(data.Slice(pos, 4)),
        8 => BinaryPrimitives.ReadUInt64LittleEndian(data.Slice(pos, 8)),
        _ => throw new NotSupportedException($"Unsupported HDF5 integer size: {size}")
    };

    private static bool IsUndefinedAddress(ulong addr, int offsetSize) => offsetSize switch
    {
        4 => addr == uint.MaxValue,
        8 => addr == ulong.MaxValue,
        _ => false
    };
}
