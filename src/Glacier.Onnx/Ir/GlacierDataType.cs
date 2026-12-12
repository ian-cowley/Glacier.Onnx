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
    String = 14
}

public static class GlacierDataTypeExtensions
{
    public static int ElementSizeBytes(this GlacierDataType dt) => dt switch
    {
        GlacierDataType.Float32 or GlacierDataType.Int32 or GlacierDataType.UInt32 => 4,
        GlacierDataType.Float64 or GlacierDataType.Int64 or GlacierDataType.UInt64 => 8,
        GlacierDataType.Float16 or GlacierDataType.BFloat16 or GlacierDataType.Int16 or GlacierDataType.UInt16 => 2,
        GlacierDataType.Int8 or GlacierDataType.UInt8 or GlacierDataType.Bool => 1,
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
