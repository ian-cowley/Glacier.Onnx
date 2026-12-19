using System.Buffers.Binary;
using System.IO.Compression;
using Glacier.Onnx.FlatBuffers;
using Glacier.Onnx.Ir;
using Glacier.Onnx.Keras;
using Glacier.Onnx.Protobuf;
using Glacier.Onnx.Runtime;
using Xunit;

namespace Glacier.Onnx.Tests;

public sealed class SecurityAndBoundsHardeningTests
{
    [Fact]
    public void FlatBuffersReader_Rejects_Huge_Vector_Count_Before_Allocation()
    {
        // Build minimal table with 1 field pointing to a vector header claiming count = 0x3FFF_FFFF.
        byte[] buf = new byte[28];
        BinaryPrimitives.WriteUInt32LittleEndian(buf.AsSpan(0, 4), 12); // root table at 12
        // vtable at 4 (len = 6, table size = 8, field0 offset = 4)
        BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(4, 2), 6);
        BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(6, 2), 8);
        BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(8, 2), 4);
        // table at 12: soffset = 12 - 4 = 8; field0 at 16 holds relative offset 4 -> vector at 20
        BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(12, 4), 8);
        BinaryPrimitives.WriteUInt32LittleEndian(buf.AsSpan(16, 4), 4);
        BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(20, 4), 0x3FFF_FFFF);

        var reader = new FlatBuffersReader(buf);
        int root = reader.GetRootTableOffset();

        Assert.Throws<InvalidDataException>(() => reader.ReadByteVector(root, 0));
        Assert.Throws<InvalidDataException>(() => reader.ReadInt32Vector(root, 0));
        Assert.Throws<InvalidDataException>(() => reader.ReadInt64Vector(root, 0));
        Assert.Throws<InvalidDataException>(() => reader.ReadFloatVector(root, 0));
        Assert.Throws<InvalidDataException>(() => reader.ReadTableVectorOffsets(root, 0));
        Assert.Throws<InvalidDataException>(() => reader.ReadStringVector(root, 0));
    }

    [Fact]
    public void FlatBuffersReader_Rejects_OutOfBounds_Table_And_VTable()
    {
        byte[] buf = new byte[12];
        var reader = new FlatBuffersReader(buf);
        Assert.Throws<InvalidDataException>(() => reader.GetFieldOffset(-1, 0));
        Assert.Throws<InvalidDataException>(() => reader.GetFieldOffset(10, 0));
        Assert.Throws<InvalidDataException>(() => reader.GetFieldOffset(100, 0));
        Assert.Throws<InvalidDataException>(() => reader.ReadStringAt(10));
    }

    [Fact]
    public void ProtobufReader_Rejects_Deeply_Nested_StartGroup_Without_StackOverflow()
    {
        const int depth = 1000;
        byte[] payload = new byte[depth];
        Array.Fill(payload, (byte)0x0B); // field 1, wire type 3 (StartGroup)

        Assert.Throws<InvalidDataException>(() =>
        {
            var reader = new ProtobufReader(payload);
            Assert.True(reader.TryReadTag(out _, out ProtobufWireType wt));
            reader.SkipField(wt);
        });
    }

    [Fact]
    public void ProtobufReader_Rejects_Truncated_And_Oversized_Varint_Length_As_InvalidDataException()
    {
        // tf_graphdef_trunc style: field 1 length-delimited with length = 0xFFFF_FFFF (exceeds int.MaxValue & remaining)
        byte[] oversized32 = [0x0A, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F];
        Assert.Throws<InvalidDataException>(() =>
        {
            var reader = new ProtobufReader(oversized32);
            reader.TryReadTag(out _, out _);
            _ = reader.ReadBytesSpan();
        });
        Assert.Throws<InvalidDataException>(() =>
        {
            var reader = new ProtobufReader(oversized32);
            reader.TryReadTag(out _, out ProtobufWireType wt);
            reader.SkipField(wt);
        });

        // 64-bit length varint (0x1_0000_0001) must NOT silently truncate to 1 byte.
        byte[] oversized64 = [0x0A, 0x81, 0x80, 0x80, 0x80, 0x10, 0xAA];
        Assert.Throws<InvalidDataException>(() =>
        {
            var reader = new ProtobufReader(oversized64);
            reader.TryReadTag(out _, out _);
            _ = reader.ReadBytesSpan();
        });
    }

    [Fact]
    public void MemoryMappedTensorStore_Prevents_Offset_Overflow_And_Path_Traversal()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_mm_{Guid.NewGuid():N}");
        string outsideDir = Path.Combine(Path.GetTempPath(), $"glacier_out_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        Directory.CreateDirectory(outsideDir);
        try
        {
            string filePath = Path.Combine(tempDir, "weights.bin");
            File.WriteAllBytes(filePath, [1, 2, 3, 4]);
            using var store = new MemoryMappedTensorStore(filePath);

            Assert.Throws<ArgumentOutOfRangeException>(() => { _ = store.GetSpan(long.MaxValue, 1); });
            Assert.Throws<ArgumentOutOfRangeException>(() => store.CopyTo(long.MaxValue, 1, new byte[4]));
            Assert.Throws<InvalidDataException>(() => MemoryMappedTensorStore.ResolveConfinedPath(tempDir, "../escape.bin"));

            string outsideFile = Path.Combine(outsideDir, "secret.bin");
            File.WriteAllBytes(outsideFile, [9, 9]);
            Assert.Throws<InvalidDataException>(() => MemoryMappedTensorStore.ResolveConfinedPath(tempDir, outsideFile));

            // Attempt symlink escape test if host allows creating symlinks without elevation.
            string linkPath = Path.Combine(tempDir, "escape_link.bin");
            bool linkCreated = false;
            try
            {
                File.CreateSymbolicLink(linkPath, outsideFile);
                linkCreated = true;
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }

            if (linkCreated)
            {
                Assert.Throws<InvalidDataException>(() => MemoryMappedTensorStore.ResolveConfinedPath(tempDir, "escape_link.bin"));
            }
        }
        finally
        {
            Directory.Delete(tempDir, recursive: true);
            Directory.Delete(outsideDir, recursive: true);
        }
    }

    [Fact]
    public void KerasModelLoader_Rejects_Zip_Entry_Exceeding_MaxEntryBytes()
    {
        using var ms = new MemoryStream();
        using (var archive = new ZipArchive(ms, ZipArchiveMode.Create, leaveOpen: true))
        {
            var entry = archive.CreateEntry("config.json", CompressionLevel.Fastest);
            using var es = entry.Open();
            byte[] zeros = new byte[1024 * 1024];
            long written = 0;
            long target = KerasModelLoader.MaxEntryBytes + 1024;
            while (written < target)
            {
                int chunk = (int)Math.Min(zeros.Length, target - written);
                es.Write(zeros, 0, chunk);
                written += chunk;
            }
        }

        ms.Position = 0;
        Assert.Throws<InvalidDataException>(() => KerasModelLoader.Load(ms));
    }

    [Fact]
    public void Hdf5Reader_Handles_V1_Continuation_Cycle_Without_StackOverflow()
    {
        // Superblock v0 pointing to Object Header v1 at offset 96 whose continuation message points back to offset 96.
        byte[] data = new byte[256];
        ReadOnlySpan<byte> sig = [0x89, (byte)'H', (byte)'D', (byte)'F', 0x0D, 0x0A, 0x1A, 0x0A];
        sig.CopyTo(data);
        data[8] = 0;   // superblock v0
        data[13] = 8;  // offset size
        data[14] = 8;  // length size
        // pos = 24 + 4*8 = 56 -> symbol table entry: link name offset (8), obj header addr (8) at 64
        BinaryPrimitives.WriteUInt64LittleEndian(data.AsSpan(64, 8), 96);

        // Object Header v1 at offset 96: version=1, numMsgs=1, headerDataSize=32
        data[96] = 1;
        BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(98, 2), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(104, 4), 32);
        // First message at 96+16=112: type=0x0010 (continuation), msgSize=16
        BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(112, 2), 0x0010);
        BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(114, 2), 16);
        // Payload at 120: contAddr=112 (self-loop), contLen=32
        BinaryPrimitives.WriteUInt64LittleEndian(data.AsSpan(120, 8), 112);
        BinaryPrimitives.WriteUInt64LittleEndian(data.AsSpan(128, 8), 32);

        var datasets = Hdf5Reader.ReadDatasets(data);
        Assert.Empty(datasets);
    }

    [Fact]
    public void Hdf5Reader_Handles_V2_Continuation_Cycle_Without_StackOverflow()
    {
        // Superblock v2 pointing to OHDR v2 at offset 64 containing a self-looping OCHK continuation.
        byte[] data = new byte[256];
        ReadOnlySpan<byte> sig = [0x89, (byte)'H', (byte)'D', (byte)'F', 0x0D, 0x0A, 0x1A, 0x0A];
        sig.CopyTo(data);
        data[8] = 2;   // superblock v2
        data[9] = 8;   // offset size
        data[10] = 8;  // length size
        // pos = 12 + 3*8 = 36 -> root group object header address
        BinaryPrimitives.WriteUInt64LittleEndian(data.AsSpan(36, 8), 64);

        // OHDR v2 at 64: "OHDR", version=2, flags=0 (1-byte chunk0 size), chunk0Size=20
        data[64] = (byte)'O'; data[65] = (byte)'H'; data[66] = (byte)'D'; data[67] = (byte)'R';
        data[68] = 2;
        data[69] = 0;
        data[70] = 20;
        // Message at 71: type=0x10 (continuation), msgSize=16, flags=0
        data[71] = 0x10;
        BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(72, 2), 16);
        // Payload at 75: contAddr=128, contLen=32
        BinaryPrimitives.WriteUInt64LittleEndian(data.AsSpan(75, 8), 128);
        BinaryPrimitives.WriteUInt64LittleEndian(data.AsSpan(83, 8), 32);

        // OCHK at 128 pointing back to 128
        data[128] = (byte)'O'; data[129] = (byte)'C'; data[130] = (byte)'H'; data[131] = (byte)'K';
        data[132] = 0x10;
        BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(133, 2), 16);
        BinaryPrimitives.WriteUInt64LittleEndian(data.AsSpan(136, 8), 128);
        BinaryPrimitives.WriteUInt64LittleEndian(data.AsSpan(144, 8), 32);

        var datasets = Hdf5Reader.ReadDatasets(data);
        Assert.Empty(datasets);
    }

    [Fact]
    public void SimdKernels_And_DataType_And_RuntimeTensorView_Bounds_Validation()
    {
        float[] shortArr = new float[4];
        float[] dst = new float[32];
        Assert.Throws<ArgumentException>(() => SimdKernels.Add(shortArr, dst, dst));
        Assert.Throws<ArgumentException>(() => SimdKernels.Sub(dst, shortArr, dst));
        Assert.Throws<ArgumentException>(() => SimdKernels.Mul(shortArr, shortArr, dst));
        Assert.Throws<ArgumentException>(() => SimdKernels.Div(dst, shortArr, dst));

        Assert.Equal((long.MaxValue / 2) + 1, GlacierDataType.Int4.ComputeStorageBytes(long.MaxValue));
        Assert.Equal((long.MaxValue / 2) + 1, GlacierDataType.UInt4.ComputeStorageBytes(long.MaxValue));
        Assert.Throws<OverflowException>(() => GlacierDataType.Float32.ComputeStorageBytes(long.MaxValue / 2));

        Assert.Throws<ArgumentOutOfRangeException>(() => RuntimeTensorView.FromBytes(GlacierDataType.UInt8, new byte[4], new long[] { 4 }, elementCount: -2));
        Assert.Throws<ArgumentException>(() => RuntimeTensorView.FromBytes(GlacierDataType.Float32, new byte[4], new long[] { 4 }, elementCount: 4));

        Assert.Throws<ArgumentOutOfRangeException>(() => QuantizedKernels.QuantizeByte(1.0f, 0f, 0, GlacierDataType.Int8));
        Assert.Throws<ArgumentOutOfRangeException>(() => QuantizedKernels.QuantizeByte(1.0f, float.NaN, 0, GlacierDataType.Int8));
        Assert.Equal(unchecked((byte)(sbyte)-128), QuantizedKernels.QuantizeByte(-1e30f, 1e-10f, -1, GlacierDataType.Int8));
        Assert.Equal(unchecked((byte)(sbyte)127), QuantizedKernels.QuantizeByte(1e30f, 1e-10f, 1, GlacierDataType.Int8));
        Assert.Equal(unchecked((byte)(sbyte)0), QuantizedKernels.QuantizeByte(float.NaN, 1f, 0, GlacierDataType.Int8));
    }
}
