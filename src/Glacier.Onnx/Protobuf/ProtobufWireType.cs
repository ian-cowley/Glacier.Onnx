namespace Glacier.Onnx.Protobuf;

/// <summary>
/// Protobuf binary wire types (https://protobuf.dev/programming-guides/encoding/).
/// </summary>
public enum ProtobufWireType : byte
{
    Varint = 0,
    Fixed64 = 1,
    LengthDelimited = 2,
    StartGroup = 3,
    EndGroup = 4,
    Fixed32 = 5
}
