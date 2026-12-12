using System.Buffers.Binary;

namespace Glacier.Onnx.TfLite;

public sealed class TfLiteModel
{
    public uint Version { get; set; } = 3;
    public List<TfLiteOperatorCode> OperatorCodes { get; } = [];
    public List<TfLiteSubGraph> SubGraphs { get; } = [];
    public string Description { get; set; } = string.Empty;
    public List<TfLiteBuffer> Buffers { get; } = [];
    public List<TfLiteMetadata> Metadata { get; } = [];
}

public sealed class TfLiteOperatorCode
{
    public sbyte DeprecatedBuiltinCode { get; set; }
    public string CustomCode { get; set; } = string.Empty;
    public int Version { get; set; } = 1;
    public TfLiteBuiltinOperator BuiltinCode { get; set; }

    public TfLiteBuiltinOperator EffectiveBuiltinCode =>
        BuiltinCode != 0 || DeprecatedBuiltinCode == 0
            ? BuiltinCode
            : (TfLiteBuiltinOperator)DeprecatedBuiltinCode;
}

public sealed class TfLiteSubGraph
{
    public List<TfLiteTensor> Tensors { get; } = [];
    public List<int> Inputs { get; } = [];
    public List<int> Outputs { get; } = [];
    public List<TfLiteOperator> Operators { get; } = [];
    public string Name { get; set; } = "main";
}

public sealed class TfLiteTensor
{
    public List<int> Shape { get; } = [];
    public TfLiteTensorType Type { get; set; } = TfLiteTensorType.Float32;
    public uint BufferIndex { get; set; }
    public string Name { get; set; } = string.Empty;
    public TfLiteQuantParams? Quantization { get; set; }
    public bool IsVariable { get; set; }
    public List<int> ShapeSignature { get; } = [];
}

public sealed class TfLiteQuantParams
{
    public List<float> Min { get; } = [];
    public List<float> Max { get; } = [];
    public List<float> Scale { get; } = [];
    public List<long> ZeroPoint { get; } = [];
    public int QuantizedDimension { get; set; }

    public bool IsPerChannel => Scale.Count > 1;
    public bool HasQuantization => Scale.Count > 0;
}

public sealed class TfLiteOperator
{
    public uint OpcodeIndex { get; set; }
    public List<int> Inputs { get; } = [];
    public List<int> Outputs { get; } = [];
    public TfLiteBuiltinOptionsType BuiltinOptionsType { get; set; } = TfLiteBuiltinOptionsType.None;
    public TfLiteBuiltinOptions? BuiltinOptions { get; set; }
    public byte[] CustomOptions { get; set; } = [];
}

public sealed class TfLiteBuffer
{
    public byte[] Data { get; set; } = [];

    public float[] AsFloatArray()
    {
        int count = Data.Length / 4;
        float[] result = new float[count];
        for (int i = 0; i < count; i++)
        {
            result[i] = BinaryPrimitives.ReadSingleLittleEndian(Data.AsSpan(i * 4, 4));
        }
        return result;
    }
}

public sealed class TfLiteMetadata
{
    public string Name { get; set; } = string.Empty;
    public uint BufferIndex { get; set; }
}

public abstract class TfLiteBuiltinOptions
{
    public abstract TfLiteBuiltinOptionsType OptionsType { get; }
}

public sealed class TfLiteConv2DOptions : TfLiteBuiltinOptions
{
    public override TfLiteBuiltinOptionsType OptionsType => TfLiteBuiltinOptionsType.Conv2DOptions;
    public TfLitePadding Padding { get; set; }
    public int StrideW { get; set; } = 1;
    public int StrideH { get; set; } = 1;
    public TfLiteActivationFunctionType FusedActivationFunction { get; set; }
    public int DilationWFactor { get; set; } = 1;
    public int DilationHFactor { get; set; } = 1;
}

public sealed class TfLiteDepthwiseConv2DOptions : TfLiteBuiltinOptions
{
    public override TfLiteBuiltinOptionsType OptionsType => TfLiteBuiltinOptionsType.DepthwiseConv2DOptions;
    public TfLitePadding Padding { get; set; }
    public int StrideW { get; set; } = 1;
    public int StrideH { get; set; } = 1;
    public int DepthMultiplier { get; set; } = 1;
    public TfLiteActivationFunctionType FusedActivationFunction { get; set; }
    public int DilationWFactor { get; set; } = 1;
    public int DilationHFactor { get; set; } = 1;
}

public sealed class TfLitePool2DOptions : TfLiteBuiltinOptions
{
    public override TfLiteBuiltinOptionsType OptionsType => TfLiteBuiltinOptionsType.Pool2DOptions;
    public TfLitePadding Padding { get; set; }
    public int StrideW { get; set; } = 1;
    public int StrideH { get; set; } = 1;
    public int FilterWidth { get; set; } = 1;
    public int FilterHeight { get; set; } = 1;
    public TfLiteActivationFunctionType FusedActivationFunction { get; set; }
}

public sealed class TfLiteFullyConnectedOptions : TfLiteBuiltinOptions
{
    public override TfLiteBuiltinOptionsType OptionsType => TfLiteBuiltinOptionsType.FullyConnectedOptions;
    public TfLiteActivationFunctionType FusedActivationFunction { get; set; }
    public bool KeepNumDims { get; set; }
}

public sealed class TfLiteSoftmaxOptions : TfLiteBuiltinOptions
{
    public override TfLiteBuiltinOptionsType OptionsType => TfLiteBuiltinOptionsType.SoftmaxOptions;
    public float Beta { get; set; } = 1.0f;
}

public sealed class TfLiteReshapeOptions : TfLiteBuiltinOptions
{
    public override TfLiteBuiltinOptionsType OptionsType => TfLiteBuiltinOptionsType.ReshapeOptions;
    public List<int> NewShape { get; } = [];
}

public sealed class TfLiteConcatenationOptions : TfLiteBuiltinOptions
{
    public override TfLiteBuiltinOptionsType OptionsType => TfLiteBuiltinOptionsType.ConcatenationOptions;
    public int Axis { get; set; }
    public TfLiteActivationFunctionType FusedActivationFunction { get; set; }
}

public sealed class TfLiteFusedActivationOptions : TfLiteBuiltinOptions
{
    private readonly TfLiteBuiltinOptionsType _type;
    public TfLiteFusedActivationOptions(TfLiteBuiltinOptionsType type) => _type = type;
    public override TfLiteBuiltinOptionsType OptionsType => _type;
    public TfLiteActivationFunctionType FusedActivationFunction { get; set; }
}

public sealed class TfLiteLeakyReluOptions : TfLiteBuiltinOptions
{
    public override TfLiteBuiltinOptionsType OptionsType => TfLiteBuiltinOptionsType.LeakyReluOptions;
    public float Alpha { get; set; } = 0.2f;
}

public sealed class TfLiteSqueezeOptions : TfLiteBuiltinOptions
{
    public override TfLiteBuiltinOptionsType OptionsType => TfLiteBuiltinOptionsType.SqueezeOptions;
    public List<int> SqueezeDims { get; } = [];
}

public sealed class TfLiteSplitOptions : TfLiteBuiltinOptions
{
    public override TfLiteBuiltinOptionsType OptionsType => TfLiteBuiltinOptionsType.SplitOptions;
    public int NumSplits { get; set; } = 1;
}

public sealed class TfLiteCastOptions : TfLiteBuiltinOptions
{
    public override TfLiteBuiltinOptionsType OptionsType => TfLiteBuiltinOptionsType.CastOptions;
    public TfLiteTensorType InDataType { get; set; }
    public TfLiteTensorType OutDataType { get; set; }
}

public sealed class TfLiteReducerOptions : TfLiteBuiltinOptions
{
    public override TfLiteBuiltinOptionsType OptionsType => TfLiteBuiltinOptionsType.ReducerOptions;
    public bool KeepDims { get; set; }
}

public sealed class TfLiteResizeOptions : TfLiteBuiltinOptions
{
    private readonly TfLiteBuiltinOptionsType _type;
    public TfLiteResizeOptions(TfLiteBuiltinOptionsType type) => _type = type;
    public override TfLiteBuiltinOptionsType OptionsType => _type;
    public bool AlignCorners { get; set; }
    public bool HalfPixelCenters { get; set; }
}

public sealed class TfLiteTransposeConvOptions : TfLiteBuiltinOptions
{
    public override TfLiteBuiltinOptionsType OptionsType => TfLiteBuiltinOptionsType.TransposeConvOptions;
    public TfLitePadding Padding { get; set; }
    public int StrideW { get; set; } = 1;
    public int StrideH { get; set; } = 1;
}

public sealed class TfLiteStridedSliceOptions : TfLiteBuiltinOptions
{
    public override TfLiteBuiltinOptionsType OptionsType => TfLiteBuiltinOptionsType.StridedSliceOptions;
    public int BeginMask { get; set; }
    public int EndMask { get; set; }
    public int EllipsisMask { get; set; }
    public int NewAxisMask { get; set; }
    public int ShrinkAxisMask { get; set; }
}

public sealed class TfLiteBatchMatMulOptions : TfLiteBuiltinOptions
{
    public override TfLiteBuiltinOptionsType OptionsType => TfLiteBuiltinOptionsType.BatchMatMulOptions;
    public bool AdjX { get; set; }
    public bool AdjY { get; set; }
}

public sealed class TfLiteGeluOptions : TfLiteBuiltinOptions
{
    public override TfLiteBuiltinOptionsType OptionsType => TfLiteBuiltinOptionsType.GeluOptions;
    public bool Approximate { get; set; }
}
