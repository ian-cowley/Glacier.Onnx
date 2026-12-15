namespace Glacier.Onnx.Ir;

public enum GlacierAttributeKind
{
    Int,
    Float,
    String,
    Ints,
    Floats,
    Strings,
    Tensor,
    Graph
}

public sealed class GlacierAttribute
{
    public GlacierAttributeKind Kind { get; init; }
    public long IntValue { get; init; }
    public float FloatValue { get; init; }
    public string StringValue { get; init; } = string.Empty;
    public long[] IntsValue { get; init; } = [];
    public float[] FloatsValue { get; init; } = [];
    public string[] StringsValue { get; init; } = [];
    public GlacierTensor? TensorValue { get; init; }
    public GlacierGraph? GraphValue { get; init; }

    public static GlacierAttribute Int(long v) => new() { Kind = GlacierAttributeKind.Int, IntValue = v };
    public static GlacierAttribute Float(float v) => new() { Kind = GlacierAttributeKind.Float, FloatValue = v };
    public static GlacierAttribute String(string v) => new() { Kind = GlacierAttributeKind.String, StringValue = v };
    public static GlacierAttribute Ints(params long[] v) => new() { Kind = GlacierAttributeKind.Ints, IntsValue = [.. v] };
    public static GlacierAttribute Floats(params float[] v) => new() { Kind = GlacierAttributeKind.Floats, FloatsValue = [.. v] };
    public static GlacierAttribute Strings(params string[] v) => new() { Kind = GlacierAttributeKind.Strings, StringsValue = [.. v] };
    public static GlacierAttribute Tensor(GlacierTensor t) => new() { Kind = GlacierAttributeKind.Tensor, TensorValue = t };
    public static GlacierAttribute Graph(GlacierGraph g) => new() { Kind = GlacierAttributeKind.Graph, GraphValue = g };
}
