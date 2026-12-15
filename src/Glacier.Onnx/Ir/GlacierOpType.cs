namespace Glacier.Onnx.Ir;

public enum GlacierOpType
{
    Unknown = 0,
    Identity,
    Constant,
    Dropout,

    // Linear & Convolution
    MatMul,
    Gemm,
    Conv,
    DepthwiseConv,
    ConvTranspose,

    // Pooling & Normalization
    MaxPool,
    AveragePool,
    GlobalAveragePool,
    GlobalMaxPool,
    BatchNormalization,
    LayerNormalization,

    // Arithmetic
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Abs,
    Sqrt,
    Exp,
    Log,
    Pow,
    Maximum,
    Minimum,

    // Activations
    Relu,
    Relu6,
    LeakyRelu,
    Gelu,
    Sigmoid,
    Tanh,
    Silu,
    HardSwish,
    Softmax,
    Clip,
    Erf,

    // Shape & Indexing
    Reshape,
    Transpose,
    Concat,
    Split,
    Gather,
    Slice,
    Pad,
    Flatten,
    Squeeze,
    Unsqueeze,
    Cast,
    Shape,
    Expand,

    // Reductions
    ReduceMean,
    ReduceSum,
    ReduceMax,
    ArgMax,

    // Recurrent & Spatial
    LSTM,
    GRU,
    Resize,

    // Quantized Ops
    QuantizeLinear,
    DequantizeLinear,
    QLinearMatMul,
    QLinearConv,
    QLinearAdd,
    QRelu,
    QRelu6,
    QLeakyRelu,
    QSigmoid,
    QTanh,
    QSoftmax,
    QMaxPool,
    QAveragePool,
    QLinearGlobalAveragePool,

    // Fused Kernels (Optimizer Output)
    FusedConvRelu,
    FusedConvRelu6,
    FusedConvSilu,
    FusedGemmRelu,
    FusedGemmGelu,
    FusedMatMulAdd,

    // Opset 21-23 Transformer & Block-Quantized Ops
    Attention,
    GroupQueryAttention,
    MultiHeadAttention,
    RotaryEmbedding,
    RMSNormalization,
    GroupNormalization,
    InstanceNormalization,
    MatMulNBits,

    // Vision, Detection & Indexing Ops
    TopK,
    NonMaxSuppression,
    Where,
    Equal,
    Greater,
    Less,
    And,
    Or,
    Not,
    Range,
    Tile,
    ConstantOfShape,
    ScatterND,
    ScatterElements,
    GatherND,
    GatherElements,
    GridSample,
    RoiAlign,
    CumSum,
    Trilu,
    Einsum,

    Custom
}
