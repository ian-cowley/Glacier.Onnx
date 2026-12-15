namespace Glacier.Onnx.Ir;

public sealed class GlacierNode
{
    public string Name { get; set; } = string.Empty;
    public GlacierOpType OpType { get; set; }
    public string CustomOpName { get; set; } = string.Empty;
    public List<string> Inputs { get; } = [];
    public List<string> Outputs { get; } = [];
    public Dictionary<string, GlacierAttribute> Attributes { get; } = new(StringComparer.Ordinal);

    public long GetInt(string key, long defaultValue = 0)
        => Attributes.TryGetValue(key, out var a) && a.Kind == GlacierAttributeKind.Int ? a.IntValue : defaultValue;

    public float GetFloat(string key, float defaultValue = 0f)
        => Attributes.TryGetValue(key, out var a) && a.Kind == GlacierAttributeKind.Float ? a.FloatValue : defaultValue;

    public string GetString(string key, string defaultValue = "")
        => Attributes.TryGetValue(key, out var a) && a.Kind == GlacierAttributeKind.String ? a.StringValue : defaultValue;

    public long[] GetInts(string key, long[]? defaultValue = null)
        => Attributes.TryGetValue(key, out var a) && a.Kind == GlacierAttributeKind.Ints ? a.IntsValue : (defaultValue ?? []);

    public float[] GetFloats(string key, float[]? defaultValue = null)
        => Attributes.TryGetValue(key, out var a) && a.Kind == GlacierAttributeKind.Floats ? a.FloatsValue : (defaultValue ?? []);
}

public sealed class GlacierValueInfo
{
    public string Name { get; set; } = string.Empty;
    public GlacierDataType DataType { get; set; } = GlacierDataType.Float32;
    public long[] Shape { get; set; } = [];
    public float[] QuantScales { get; set; } = [];
    public long[] QuantZeroPoints { get; set; } = [];
    public int QuantizedAxis { get; set; } = -1;
}

public sealed class GlacierFunction
{
    public string Name { get; set; } = string.Empty;
    public string Domain { get; set; } = string.Empty;
    public List<string> Inputs { get; } = [];
    public List<string> Outputs { get; } = [];
    public List<string> Attributes { get; } = [];
    public List<GlacierNode> Nodes { get; } = [];
}

public sealed class GlacierGraph : IDisposable
{
    private readonly List<IDisposable> _ownedStores = [];

    public string Name { get; set; } = "glacier_graph";
    public string SourceFormat { get; set; } = "glacier";
    public List<GlacierValueInfo> Inputs { get; } = [];
    public List<GlacierValueInfo> Outputs { get; } = [];
    public List<GlacierValueInfo> ValueInfo { get; } = [];
    public Dictionary<string, GlacierTensor> Initializers { get; } = new(StringComparer.Ordinal);
    public List<GlacierNode> Nodes { get; } = [];
    public Dictionary<string, GlacierFunction> Functions { get; } = new(StringComparer.Ordinal);
    public Dictionary<string, string> Metadata { get; } = new(StringComparer.Ordinal);

    internal void RegisterOwnedStore(IDisposable store)
    {
        ArgumentNullException.ThrowIfNull(store);
        _ownedStores.Add(store);
    }

    internal IReadOnlyList<IDisposable> OwnedStores => _ownedStores;

    public long TotalParameterCount()
    {
        long total = 0;
        foreach (var t in Initializers.Values)
        {
            long c = t.ElementCount;
            if (c > 0) total += c;
        }
        return total;
    }

    public long EstimatedWeightBytes()
    {
        long total = 0;
        foreach (var t in Initializers.Values)
        {
            total += t.ByteLength;
        }
        return total;
    }

    public void Dispose()
    {
        foreach (var store in _ownedStores)
        {
            store.Dispose();
        }
        _ownedStores.Clear();
    }
}
