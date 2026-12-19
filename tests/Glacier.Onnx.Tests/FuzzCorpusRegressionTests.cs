namespace Glacier.Onnx.Tests;

using System;
using System.Buffers.Binary;
using System.Diagnostics;
using System.IO;
using Glacier.Onnx.FlatBuffers;
using Glacier.Onnx.Onnx;
using Glacier.Onnx.TensorFlow;
using Xunit;

/// <summary>
/// Deterministic regression suite committing the ONNX Protobuf, TensorFlow GraphDef, and FlatBuffers
/// adversarial fuzz payloads from the Phase 1 parser audit.
/// </summary>
public sealed class FuzzCorpusRegressionTests
{
    [Fact]
    public void Onnx_Runaway100ByteVarint_ThrowsInvalidDataException()
    {
        byte[] buf = new byte[100];
        Array.Fill(buf, (byte)0x80);

        Assert.Throws<InvalidDataException>(() => OnnxParser.Parse(buf));
    }

    [Fact]
    public void Onnx_LengthDelimitedIntMax_ThrowsInvalidDataException()
    {
        // field 7 (graph), wire type 2 (len-delimited): 0x3A, varint 0x7FFFFFFF
        byte[] buf = { 0x3A, 0xFF, 0xFF, 0xFF, 0xFF, 0x07, 0x01, 0x02 };

        Assert.Throws<InvalidDataException>(() => OnnxParser.Parse(buf));
    }

    [Fact]
    public void Onnx_NestedField7SubmessagesDepth5000_CompletesWithoutStackOverflow()
    {
        const int depth = 5000;
        int[] lengths = new int[depth];
        int curLen = 2; // inner payload: { 0x08, 0x01 }
        for (int i = depth - 1; i >= 0; i--)
        {
            lengths[i] = curLen;
            int hdrLen = 1;
            int tmp = curLen;
            do
            {
                hdrLen++;
                tmp >>= 7;
            }
            while (tmp > 0);
            curLen += hdrLen;
        }

        using var ms = new MemoryStream(curLen);
        for (int i = 0; i < depth; i++)
        {
            ms.WriteByte(0x3A);
            int len = lengths[i];
            while (len >= 0x80)
            {
                ms.WriteByte((byte)((len & 0x7F) | 0x80));
                len >>= 7;
            }
            ms.WriteByte((byte)len);
        }
        ms.WriteByte(0x08);
        ms.WriteByte(0x01);
        byte[] payload = ms.ToArray();

        var sw = Stopwatch.StartNew();
        Exception? ex = Record.Exception(() => OnnxParser.Parse(payload));
        sw.Stop();

        Assert.True(ex is null or InvalidDataException, $"Expected clean parse or InvalidDataException, got {ex?.GetType().Name}: {ex?.Message}");
        Assert.True(sw.ElapsedMilliseconds < 4000, $"Nested ONNX parse took {sw.ElapsedMilliseconds} ms (limit 4000 ms).");
    }

    [Fact]
    public void TfGraphDef_Uint64MaxFieldLength_ThrowsInvalidDataExceptionNotOverflow()
    {
        byte[] buf = { 0x0A, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01 };

        Assert.Throws<InvalidDataException>(() => TfGraphDefParser.ParseGraphDef(buf));
    }

    [Fact]
    public void FlatBuffers_HugeByteVectorCount_ThrowsInvalidDataException()
    {
        byte[] fb = new byte[28];
        BinaryPrimitives.WriteInt32LittleEndian(fb.AsSpan(0, 4), 12);          // root table at 12
        BinaryPrimitives.WriteUInt16LittleEndian(fb.AsSpan(4, 2), 6);          // vtable size
        BinaryPrimitives.WriteUInt16LittleEndian(fb.AsSpan(6, 2), 8);          // table size
        BinaryPrimitives.WriteUInt16LittleEndian(fb.AsSpan(8, 2), 4);          // field 0 at table+4 (pos 16)
        BinaryPrimitives.WriteInt32LittleEndian(fb.AsSpan(12, 4), 8);          // soffset to vtable (12-8=4)
        BinaryPrimitives.WriteInt32LittleEndian(fb.AsSpan(16, 4), 4);          // uoffset to vector (16+4=20)
        BinaryPrimitives.WriteInt32LittleEndian(fb.AsSpan(20, 4), 0x7FFFFFFF); // huge vec len

        var rdr = new FlatBuffersReader(fb);
        int root = rdr.GetRootTableOffset();
        Assert.Throws<InvalidDataException>(() => rdr.ReadByteVector(root, 0));
    }
}
