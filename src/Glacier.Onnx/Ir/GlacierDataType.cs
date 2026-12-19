using Glacier.Onnx.Onnx;
using Glacier.Onnx.TensorFlow;
using Glacier.Onnx.TfLite;

namespace Glacier.Onnx.Ir;

public enum GlacierDataType
{
    Unknown = 0,
    Float32 = 1,
    Float64 = 2,
    Float16 = 3,
    BFloat16 = 4,
    Int8 = 5,
    UInt8 = 6,
    Int16 = 7,
    UInt16 = 8,
    Int32 = 9,
    UInt32 = 10,
    Int64 = 11,
    UInt64 = 12,
    Bool = 13,
    String = 14,
    Int4 = 15,
    UInt4 = 16,
    Float8E4M3FN = 17,
    Float8E4M3FNUZ = 18,
    Float8E5M2 = 19,
    Float8E5M2FNUZ = 20
}

public static class GlacierDataTypeExtensions
{
    public static int BitWidth(this GlacierDataType dt) => dt switch
    {
        GlacierDataType.Int4 or GlacierDataType.UInt4 => 4,
        GlacierDataType.Int8 or GlacierDataType.UInt8 or GlacierDataType.Bool
            or GlacierDataType.Float8E4M3FN or GlacierDataType.Float8E4M3FNUZ
            or GlacierDataType.Float8E5M2 or GlacierDataType.Float8E5M2FNUZ => 8,
        GlacierDataType.Float16 or GlacierDataType.BFloat16 or GlacierDataType.Int16 or GlacierDataType.UInt16 => 16,
        GlacierDataType.Float32 or GlacierDataType.Int32 or GlacierDataType.UInt32 => 32,
        GlacierDataType.Float64 or GlacierDataType.Int64 or GlacierDataType.UInt64 => 64,
        _ => 32
    };

    public static long ComputeStorageBytes(this GlacierDataType dt, long elementCount)
    {
        if (elementCount <= 0) return 0;
        if (dt is GlacierDataType.Int4 or GlacierDataType.UInt4)
        {
            return (elementCount / 2) + (elementCount & 1);
        }
        return checked(elementCount * dt.ElementSizeBytes());
    }

    public static int ElementSizeBytes(this GlacierDataType dt) => dt switch
    {
        GlacierDataType.Float32 or GlacierDataType.Int32 or GlacierDataType.UInt32 => 4,
        GlacierDataType.Float64 or GlacierDataType.Int64 or GlacierDataType.UInt64 => 8,
        GlacierDataType.Float16 or GlacierDataType.BFloat16 or GlacierDataType.Int16 or GlacierDataType.UInt16 => 2,
        GlacierDataType.Int8 or GlacierDataType.UInt8 or GlacierDataType.Bool
            or GlacierDataType.Float8E4M3FN or GlacierDataType.Float8E4M3FNUZ
            or GlacierDataType.Float8E5M2 or GlacierDataType.Float8E5M2FNUZ
            or GlacierDataType.Int4 or GlacierDataType.UInt4 => 1,
        _ => 4
    };

    public static string ToSafetensorsDType(this GlacierDataType dt) => dt switch
    {
        GlacierDataType.Float32 => "F32",
        GlacierDataType.Float64 => "F64",
        GlacierDataType.Float16 => "F16",
        GlacierDataType.BFloat16 => "BF16",
        GlacierDataType.Int8 => "I8",
        GlacierDataType.UInt8 => "U8",
        GlacierDataType.Int16 => "I16",
        GlacierDataType.UInt16 => "U16",
        GlacierDataType.Int32 => "I32",
        GlacierDataType.UInt32 => "U32",
        GlacierDataType.Int64 => "I64",
        GlacierDataType.UInt64 => "U64",
        GlacierDataType.Bool => "BOOL",
        GlacierDataType.Int4 => "I4",
        GlacierDataType.UInt4 => "U4",
        GlacierDataType.Float8E4M3FN => "F8_E4M3",
        GlacierDataType.Float8E4M3FNUZ => "F8_E4M3FNUZ",
        GlacierDataType.Float8E5M2 => "F8_E5M2",
        GlacierDataType.Float8E5M2FNUZ => "F8_E5M2FNUZ",
        _ => "F32"
    };

    public static GlacierDataType FromSafetensorsDType(string dtype) => dtype.ToUpperInvariant() switch
    {
        "F32" => GlacierDataType.Float32,
        "F64" => GlacierDataType.Float64,
        "F16" => GlacierDataType.Float16,
        "BF16" => GlacierDataType.BFloat16,
        "I8" => GlacierDataType.Int8,
        "U8" => GlacierDataType.UInt8,
        "I16" => GlacierDataType.Int16,
        "U16" => GlacierDataType.UInt16,
        "I32" => GlacierDataType.Int32,
        "U32" => GlacierDataType.UInt32,
        "I64" => GlacierDataType.Int64,
        "U64" => GlacierDataType.UInt64,
        "BOOL" => GlacierDataType.Bool,
        "I4" => GlacierDataType.Int4,
        "U4" => GlacierDataType.UInt4,
        "F8_E4M3" => GlacierDataType.Float8E4M3FN,
        "F8_E4M3FNUZ" => GlacierDataType.Float8E4M3FNUZ,
        "F8_E5M2" => GlacierDataType.Float8E5M2,
        "F8_E5M2FNUZ" => GlacierDataType.Float8E5M2FNUZ,
        _ => GlacierDataType.Unknown
    };

    public static GlacierDataType FromOnnx(OnnxDataType dt) => dt switch
    {
        OnnxDataType.Float => GlacierDataType.Float32,
        OnnxDataType.Double => GlacierDataType.Float64,
        OnnxDataType.Float16 => GlacierDataType.Float16,
        OnnxDataType.BFloat16 => GlacierDataType.BFloat16,
        OnnxDataType.Int8 => GlacierDataType.Int8,
        OnnxDataType.Uint8 => GlacierDataType.UInt8,
        OnnxDataType.Int16 => GlacierDataType.Int16,
        OnnxDataType.Uint16 => GlacierDataType.UInt16,
        OnnxDataType.Int32 => GlacierDataType.Int32,
        OnnxDataType.Uint32 => GlacierDataType.UInt32,
        OnnxDataType.Int64 => GlacierDataType.Int64,
        OnnxDataType.Uint64 => GlacierDataType.UInt64,
        OnnxDataType.Bool => GlacierDataType.Bool,
        OnnxDataType.String => GlacierDataType.String,
        OnnxDataType.Int4 => GlacierDataType.Int4,
        OnnxDataType.Uint4 => GlacierDataType.UInt4,
        OnnxDataType.Float8E4M3FN => GlacierDataType.Float8E4M3FN,
        OnnxDataType.Float8E4M3FNUZ => GlacierDataType.Float8E4M3FNUZ,
        OnnxDataType.Float8E5M2 => GlacierDataType.Float8E5M2,
        OnnxDataType.Float8E5M2FNUZ => GlacierDataType.Float8E5M2FNUZ,
        _ => GlacierDataType.Unknown
    };

    public static OnnxDataType ToOnnx(this GlacierDataType dt) => dt switch
    {
        GlacierDataType.Float32 => OnnxDataType.Float,
        GlacierDataType.Float64 => OnnxDataType.Double,
        GlacierDataType.Float16 => OnnxDataType.Float16,
        GlacierDataType.BFloat16 => OnnxDataType.BFloat16,
        GlacierDataType.Int8 => OnnxDataType.Int8,
        GlacierDataType.UInt8 => OnnxDataType.Uint8,
        GlacierDataType.Int16 => OnnxDataType.Int16,
        GlacierDataType.UInt16 => OnnxDataType.Uint16,
        GlacierDataType.Int32 => OnnxDataType.Int32,
        GlacierDataType.UInt32 => OnnxDataType.Uint32,
        GlacierDataType.Int64 => OnnxDataType.Int64,
        GlacierDataType.UInt64 => OnnxDataType.Uint64,
        GlacierDataType.Bool => OnnxDataType.Bool,
        GlacierDataType.String => OnnxDataType.String,
        GlacierDataType.Int4 => OnnxDataType.Int4,
        GlacierDataType.UInt4 => OnnxDataType.Uint4,
        GlacierDataType.Float8E4M3FN => OnnxDataType.Float8E4M3FN,
        GlacierDataType.Float8E4M3FNUZ => OnnxDataType.Float8E4M3FNUZ,
        GlacierDataType.Float8E5M2 => OnnxDataType.Float8E5M2,
        GlacierDataType.Float8E5M2FNUZ => OnnxDataType.Float8E5M2FNUZ,
        _ => OnnxDataType.Undefined
    };

    public static GlacierDataType FromTfLite(TfLiteTensorType dt) => dt switch
    {
        TfLiteTensorType.Float32 => GlacierDataType.Float32,
        TfLiteTensorType.Float64 => GlacierDataType.Float64,
        TfLiteTensorType.Float16 => GlacierDataType.Float16,
        TfLiteTensorType.Int8 => GlacierDataType.Int8,
        TfLiteTensorType.UInt8 => GlacierDataType.UInt8,
        TfLiteTensorType.Int16 => GlacierDataType.Int16,
        TfLiteTensorType.UInt16 => GlacierDataType.UInt16,
        TfLiteTensorType.Int32 => GlacierDataType.Int32,
        TfLiteTensorType.UInt32 => GlacierDataType.UInt32,
        TfLiteTensorType.Int64 => GlacierDataType.Int64,
        TfLiteTensorType.UInt64 => GlacierDataType.UInt64,
        TfLiteTensorType.Bool => GlacierDataType.Bool,
        TfLiteTensorType.String => GlacierDataType.String,
        TfLiteTensorType.Int4 => GlacierDataType.Int4,
        _ => GlacierDataType.Unknown
    };

    public static GlacierDataType FromTf(TfDataType dt) => dt switch
    {
        TfDataType.Float => GlacierDataType.Float32,
        TfDataType.Double => GlacierDataType.Float64,
        TfDataType.Half => GlacierDataType.Float16,
        TfDataType.BFloat16 => GlacierDataType.BFloat16,
        TfDataType.Int8 or TfDataType.QInt8 => GlacierDataType.Int8,
        TfDataType.UInt8 or TfDataType.QUInt8 => GlacierDataType.UInt8,
        TfDataType.Int16 or TfDataType.QInt16 => GlacierDataType.Int16,
        TfDataType.UInt16 or TfDataType.QUInt16 => GlacierDataType.UInt16,
        TfDataType.Int32 or TfDataType.QInt32 => GlacierDataType.Int32,
        TfDataType.UInt32 => GlacierDataType.UInt32,
        TfDataType.Int64 => GlacierDataType.Int64,
        TfDataType.UInt64 => GlacierDataType.UInt64,
        TfDataType.Bool => GlacierDataType.Bool,
        TfDataType.String => GlacierDataType.String,
        _ => GlacierDataType.Unknown
    };
}
