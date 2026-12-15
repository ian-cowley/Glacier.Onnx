namespace Glacier.Onnx.Onnx;

/// <summary>
/// ONNX TensorProto.DataType enum matching official onnx.proto3.
/// </summary>
public enum OnnxDataType
{
    Undefined = 0,
    Float = 1,
    Uint8 = 2,
    Int8 = 3,
    Uint16 = 4,
    Int16 = 5,
    Int32 = 6,
    Int64 = 7,
    String = 8,
    Bool = 9,
    Float16 = 10,
    Double = 11,
    Uint32 = 12,
    Uint64 = 13,
    Complex64 = 14,
    Complex128 = 15,
    BFloat16 = 16,
    Float8E4M3FN = 17,
    Float8E4M3FNUZ = 18,
    Float8E5M2 = 19,
    Float8E5M2FNUZ = 20,
    Uint4 = 21,
    Int4 = 22
}

/// <summary>
/// ONNX AttributeProto.AttributeType enum matching official onnx.proto3.
/// </summary>
public enum OnnxAttributeType
{
    Undefined = 0,
    Float = 1,
    Int = 2,
    String = 3,
    Tensor = 4,
    Graph = 5,
    Floats = 6,
    Ints = 7,
    Strings = 8,
    Tensors = 9,
    Graphs = 10,
    SparseTensor = 11,
    SparseTensors = 12,
    TypeProto = 13,
    TypeProtos = 14
}

/// <summary>
/// ONNX TensorProto.DataLocation enum.
/// </summary>
public enum OnnxDataLocation
{
    Default = 0,
    External = 1
}
