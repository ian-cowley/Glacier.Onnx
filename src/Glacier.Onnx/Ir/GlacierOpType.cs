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

    Custom
}
