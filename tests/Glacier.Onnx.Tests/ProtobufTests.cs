using Glacier.Onnx.Protobuf;
using Xunit;

namespace Glacier.Onnx.Tests;

public class ProtobufTests
{
    [Fact]
    public void WireCodec_RoundTripsAllScalarAndRepeatedTypes()
    {
        var w = new ProtobufWriter();
        w.WriteInt32Field(1, -42);
        w.WriteInt64Field(2, 9_876_543_210L);
        w.WriteSInt32Field(3, -123456);
        w.WriteSInt64Field(4, -9_876_543_210L);
        w.WriteBoolField(5, true);
        w.WriteFloatField(6, 3.25f);
        w.WriteDoubleField(7, -123.456789);
        w.WriteFixed32Field(8, 0xDEADBEEFu);
        w.WriteFixed64Field(9, 0x0123456789ABCDEFul);
        w.WriteStringField(10, "glacier-onnx-🚀");
        w.WriteBytesField(11, [1, 2, 3, 250, 255]);
        w.WritePackedInt64Field(12, [10L, -5L, 100000L]);
        w.WritePackedFloatField(13, [1.5f, -2.25f, 42.0f]);
        w.WriteMessageField(14, sub =>
        {
            sub.WriteStringField(1, "nested");
            sub.WriteInt32Field(2, 777);
        });

        byte[] payload = w.ToArray();
        var r = new ProtobufReader(payload);

        int f1 = 0; long f2 = 0; int f3 = 0; long f4 = 0; bool f5 = false;
        float f6 = 0; double f7 = 0; uint f8 = 0; ulong f9 = 0;
        string f10 = ""; byte[] f11 = [];
        var f12 = new List<long>();
        var f13 = new List<float>();
        string nestedStr = ""; int nestedInt = 0;

        while (r.TryReadTag(out int field, out ProtobufWireType wt))
        {
            switch (field)
            {
                case 1: f1 = r.ReadInt32(); break;
                case 2: f2 = r.ReadInt64(); break;
                case 3: f3 = r.ReadSInt32(); break;
                case 4: f4 = r.ReadSInt64(); break;
                case 5: f5 = r.ReadBool(); break;
                case 6: f6 = r.ReadFloat(); break;
                case 7: f7 = r.ReadDouble(); break;
                case 8: f8 = r.ReadFixed32(); break;
                case 9: f9 = r.ReadFixed64(); break;
                case 10: f10 = r.ReadString(); break;
                case 11: f11 = r.ReadBytes(); break;
                case 12: r.ReadRepeatedInt64(wt, f12); break;
                case 13: r.ReadRepeatedFloat(wt, f13); break;
                case 14:
                    var sr = new ProtobufReader(r.ReadBytesSpan());
                    while (sr.TryReadTag(out int sf, out ProtobufWireType swt))
                    {
                        if (sf == 1) nestedStr = sr.ReadString();
                        else if (sf == 2) nestedInt = sr.ReadInt32();
                        else sr.SkipField(swt);
                    }
                    break;
                default: r.SkipField(wt); break;
            }
        }

        Assert.Equal(-42, f1);
        Assert.Equal(9_876_543_210L, f2);
        Assert.Equal(-123456, f3);
        Assert.Equal(-9_876_543_210L, f4);
        Assert.True(f5);
        Assert.Equal(3.25f, f6);
        Assert.Equal(-123.456789, f7, 1e-12);
        Assert.Equal(0xDEADBEEFu, f8);
        Assert.Equal(0x0123456789ABCDEFul, f9);
        Assert.Equal("glacier-onnx-🚀", f10);
        Assert.Equal([1, 2, 3, 250, 255], f11);
        Assert.Equal([10L, -5L, 100000L], f12);
        Assert.Equal([1.5f, -2.25f, 42.0f], f13);
        Assert.Equal("nested", nestedStr);
        Assert.Equal(777, nestedInt);
    }

    [Fact]
    public void WireReader_SkipsUnknownFieldsSafely()
    {
        var w = new ProtobufWriter();
        w.WriteInt32Field(99, 123);
        w.WriteFixed64Field(100, 999);
        w.WriteStringField(101, "ignore_me");
        w.WriteFixed32Field(102, 42);
        w.WriteStringField(1, "target");

        var r = new ProtobufReader(w.ToArray());
        string? target = null;
        while (r.TryReadTag(out int f, out ProtobufWireType wt))
        {
            if (f == 1) target = r.ReadString();
            else r.SkipField(wt);
        }
        Assert.Equal("target", target);
    }
}
