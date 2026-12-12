using Glacier.Onnx.FlatBuffers;

namespace Glacier.Onnx.TfLite;

/// <summary>
/// Pure C# Native AOT .tflite FlatBuffers parser.
/// </summary>
public static class TfLiteParser
{
    public static TfLiteModel ParseFile(string path) => Parse(File.ReadAllBytes(path));

    public static TfLiteModel Parse(byte[] data)
    {
        var reader = new FlatBuffersReader(data);
        int root = reader.GetRootTableOffset();
        var model = new TfLiteModel
        {
            Version = reader.ReadUInt32(root, 0, 3),
            Description = reader.ReadString(root, 3)
        };

        foreach (int opCodePos in reader.ReadTableVectorOffsets(root, 1))
        {
            var code = new TfLiteOperatorCode
            {
                DeprecatedBuiltinCode = reader.ReadSByte(opCodePos, 0),
                CustomCode = reader.ReadString(opCodePos, 1),
                Version = reader.ReadInt32(opCodePos, 2, 1),
                BuiltinCode = (TfLiteBuiltinOperator)reader.ReadInt32(opCodePos, 3)
            };
            model.OperatorCodes.Add(code);
        }

        foreach (int sgPos in reader.ReadTableVectorOffsets(root, 2))
        {
            model.SubGraphs.Add(ParseSubGraph(reader, sgPos));
        }

        foreach (int bufPos in reader.ReadTableVectorOffsets(root, 4))
        {
            model.Buffers.Add(new TfLiteBuffer { Data = reader.ReadByteVector(bufPos, 0) });
        }

        foreach (int metaPos in reader.ReadTableVectorOffsets(root, 6))
        {
            model.Metadata.Add(new TfLiteMetadata
            {
                Name = reader.ReadString(metaPos, 0),
                BufferIndex = reader.ReadUInt32(metaPos, 1)
            });
        }

        return model;
    }

    private static TfLiteSubGraph ParseSubGraph(FlatBuffersReader reader, int sgPos)
    {
        var sg = new TfLiteSubGraph
        {
            Name = reader.ReadString(sgPos, 4)
        };
        if (string.IsNullOrEmpty(sg.Name))
        {
            sg.Name = "main";
        }

        foreach (int tPos in reader.ReadTableVectorOffsets(sgPos, 0))
        {
            sg.Tensors.Add(ParseTensor(reader, tPos));
        }

        sg.Inputs.AddRange(reader.ReadInt32Vector(sgPos, 1));
        sg.Outputs.AddRange(reader.ReadInt32Vector(sgPos, 2));

        foreach (int opPos in reader.ReadTableVectorOffsets(sgPos, 3))
        {
            sg.Operators.Add(ParseOperator(reader, opPos));
        }

        return sg;
    }

    private static TfLiteTensor ParseTensor(FlatBuffersReader reader, int tPos)
    {
        var tensor = new TfLiteTensor
        {
            Type = (TfLiteTensorType)reader.ReadByte(tPos, 1, 0),
            BufferIndex = reader.ReadUInt32(tPos, 2),
            Name = reader.ReadString(tPos, 3),
            IsVariable = reader.ReadBool(tPos, 5)
        };
        tensor.Shape.AddRange(reader.ReadInt32Vector(tPos, 0));
        tensor.ShapeSignature.AddRange(reader.ReadInt32Vector(tPos, 7));

        int qPos = reader.ReadTableOffset(tPos, 4);
        if (qPos != 0)
        {
            var q = new TfLiteQuantParams
            {
                QuantizedDimension = reader.ReadInt32(qPos, 5, 0)
            };
            q.Min.AddRange(reader.ReadFloatVector(qPos, 0));
            q.Max.AddRange(reader.ReadFloatVector(qPos, 1));
            q.Scale.AddRange(reader.ReadFloatVector(qPos, 2));
            q.ZeroPoint.AddRange(reader.ReadInt64Vector(qPos, 3));
            tensor.Quantization = q;
        }
        return tensor;
    }

    private static TfLiteOperator ParseOperator(FlatBuffersReader reader, int opPos)
    {
        var op = new TfLiteOperator
        {
            OpcodeIndex = reader.ReadUInt32(opPos, 0),
            BuiltinOptionsType = (TfLiteBuiltinOptionsType)reader.ReadByte(opPos, 3),
            CustomOptions = reader.ReadByteVector(opPos, 5)
        };
        op.Inputs.AddRange(reader.ReadInt32Vector(opPos, 1));
        op.Outputs.AddRange(reader.ReadInt32Vector(opPos, 2));

        int optPos = reader.ReadTableOffset(opPos, 4);
        if (optPos != 0)
        {
            op.BuiltinOptions = ParseBuiltinOptions(reader, op.BuiltinOptionsType, optPos);
        }
        return op;
    }

    private static TfLiteBuiltinOptions? ParseBuiltinOptions(FlatBuffersReader reader, TfLiteBuiltinOptionsType type, int pos)
    {
        switch (type)
        {
            case TfLiteBuiltinOptionsType.Conv2DOptions:
                return new TfLiteConv2DOptions
                {
                    Padding = (TfLitePadding)reader.ReadByte(pos, 0),
                    StrideW = reader.ReadInt32(pos, 1, 1),
                    StrideH = reader.ReadInt32(pos, 2, 1),
                    FusedActivationFunction = (TfLiteActivationFunctionType)reader.ReadByte(pos, 3),
                    DilationWFactor = reader.ReadInt32(pos, 4, 1),
                    DilationHFactor = reader.ReadInt32(pos, 5, 1)
                };
            case TfLiteBuiltinOptionsType.DepthwiseConv2DOptions:
                return new TfLiteDepthwiseConv2DOptions
                {
                    Padding = (TfLitePadding)reader.ReadByte(pos, 0),
                    StrideW = reader.ReadInt32(pos, 1, 1),
                    StrideH = reader.ReadInt32(pos, 2, 1),
                    DepthMultiplier = reader.ReadInt32(pos, 3, 1),
                    FusedActivationFunction = (TfLiteActivationFunctionType)reader.ReadByte(pos, 4),
                    DilationWFactor = reader.ReadInt32(pos, 5, 1),
                    DilationHFactor = reader.ReadInt32(pos, 6, 1)
                };
            case TfLiteBuiltinOptionsType.Pool2DOptions:
                return new TfLitePool2DOptions
                {
                    Padding = (TfLitePadding)reader.ReadByte(pos, 0),
                    StrideW = reader.ReadInt32(pos, 1, 1),
                    StrideH = reader.ReadInt32(pos, 2, 1),
                    FilterWidth = reader.ReadInt32(pos, 3, 1),
                    FilterHeight = reader.ReadInt32(pos, 4, 1),
                    FusedActivationFunction = (TfLiteActivationFunctionType)reader.ReadByte(pos, 5)
                };
            case TfLiteBuiltinOptionsType.FullyConnectedOptions:
                return new TfLiteFullyConnectedOptions
                {
                    FusedActivationFunction = (TfLiteActivationFunctionType)reader.ReadByte(pos, 0),
                    KeepNumDims = reader.ReadBool(pos, 2)
                };
            case TfLiteBuiltinOptionsType.SoftmaxOptions:
                return new TfLiteSoftmaxOptions
                {
                    Beta = reader.ReadFloat(pos, 0, 1.0f)
                };
            case TfLiteBuiltinOptionsType.ReshapeOptions:
            {
                var opt = new TfLiteReshapeOptions();
                opt.NewShape.AddRange(reader.ReadInt32Vector(pos, 0));
                return opt;
            }
            case TfLiteBuiltinOptionsType.ConcatenationOptions:
                return new TfLiteConcatenationOptions
                {
                    Axis = reader.ReadInt32(pos, 0),
                    FusedActivationFunction = (TfLiteActivationFunctionType)reader.ReadByte(pos, 1)
                };
            case TfLiteBuiltinOptionsType.AddOptions:
            case TfLiteBuiltinOptionsType.MulOptions:
            case TfLiteBuiltinOptionsType.SubOptions:
            case TfLiteBuiltinOptionsType.DivOptions:
                return new TfLiteFusedActivationOptions(type)
                {
                    FusedActivationFunction = (TfLiteActivationFunctionType)reader.ReadByte(pos, 0)
                };
            case TfLiteBuiltinOptionsType.LeakyReluOptions:
                return new TfLiteLeakyReluOptions
                {
                    Alpha = reader.ReadFloat(pos, 0, 0.2f)
                };
            case TfLiteBuiltinOptionsType.SqueezeOptions:
            {
                var opt = new TfLiteSqueezeOptions();
                opt.SqueezeDims.AddRange(reader.ReadInt32Vector(pos, 0));
                return opt;
            }
            case TfLiteBuiltinOptionsType.SplitOptions:
                return new TfLiteSplitOptions
                {
                    NumSplits = reader.ReadInt32(pos, 0, 1)
                };
            case TfLiteBuiltinOptionsType.CastOptions:
                return new TfLiteCastOptions
                {
                    InDataType = (TfLiteTensorType)reader.ReadByte(pos, 0),
                    OutDataType = (TfLiteTensorType)reader.ReadByte(pos, 1)
                };
            case TfLiteBuiltinOptionsType.ReducerOptions:
                return new TfLiteReducerOptions
                {
                    KeepDims = reader.ReadBool(pos, 0)
                };
            case TfLiteBuiltinOptionsType.ResizeBilinearOptions:
            case TfLiteBuiltinOptionsType.ResizeNearestNeighborOptions:
                return new TfLiteResizeOptions(type)
                {
                    AlignCorners = reader.ReadBool(pos, 2),
                    HalfPixelCenters = reader.ReadBool(pos, 3)
                };
            case TfLiteBuiltinOptionsType.TransposeConvOptions:
                return new TfLiteTransposeConvOptions
                {
                    Padding = (TfLitePadding)reader.ReadByte(pos, 0),
                    StrideW = reader.ReadInt32(pos, 1, 1),
                    StrideH = reader.ReadInt32(pos, 2, 1)
                };
            case TfLiteBuiltinOptionsType.StridedSliceOptions:
                return new TfLiteStridedSliceOptions
                {
                    BeginMask = reader.ReadInt32(pos, 0),
                    EndMask = reader.ReadInt32(pos, 1),
                    EllipsisMask = reader.ReadInt32(pos, 2),
                    NewAxisMask = reader.ReadInt32(pos, 3),
                    ShrinkAxisMask = reader.ReadInt32(pos, 4)
                };
            case TfLiteBuiltinOptionsType.BatchMatMulOptions:
                return new TfLiteBatchMatMulOptions
                {
                    AdjX = reader.ReadBool(pos, 0),
                    AdjY = reader.ReadBool(pos, 1)
                };
            case TfLiteBuiltinOptionsType.GeluOptions:
                return new TfLiteGeluOptions
                {
                    Approximate = reader.ReadBool(pos, 0)
                };
            default:
                return null;
        }
    }
}
