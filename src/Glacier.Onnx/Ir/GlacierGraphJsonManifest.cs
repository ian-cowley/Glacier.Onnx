using System.Text.Json;

namespace Glacier.Onnx.Ir;

/// <summary>
/// Native AOT zero-reflection JSON serializer for GlacierGraph structural manifest
/// paired with .safetensors weights.
/// </summary>
public static class GlacierGraphManifest
{
    public static byte[] WriteJson(GlacierGraph graph)
    {
        using var ms = new MemoryStream();
        using var w = new Utf8JsonWriter(ms, new JsonWriterOptions { Indented = true });
        w.WriteStartObject();
        w.WriteString("name", graph.Name);
        w.WriteString("source_format", graph.SourceFormat);
        w.WriteString("weights_format", "safetensors");

        w.WritePropertyName("metadata");
        w.WriteStartObject();
        foreach (var kvp in graph.Metadata)
        {
            w.WriteString(kvp.Key, kvp.Value);
        }
        w.WriteEndObject();

        WriteValueInfoList(w, "inputs", graph.Inputs);
        WriteValueInfoList(w, "outputs", graph.Outputs);

        w.WritePropertyName("initializers");
        w.WriteStartArray();
        foreach (var kvp in graph.Initializers)
        {
            w.WriteStartObject();
            w.WriteString("name", kvp.Key);
            w.WriteString("dtype", kvp.Value.DataType.ToSafetensorsDType());
            w.WritePropertyName("shape");
            w.WriteStartArray();
            foreach (long d in kvp.Value.Shape) w.WriteNumberValue(d);
            w.WriteEndArray();
            if (kvp.Value.IsQuantized)
            {
                w.WriteNumber("quant_axis", kvp.Value.QuantizedAxis);
                w.WritePropertyName("quant_scales");
                w.WriteStartArray();
                foreach (float s in kvp.Value.QuantScales) w.WriteNumberValue(s);
                w.WriteEndArray();
                w.WritePropertyName("quant_zero_points");
                w.WriteStartArray();
                foreach (long z in kvp.Value.QuantZeroPoints) w.WriteNumberValue(z);
                w.WriteEndArray();
            }
            w.WriteEndObject();
        }
        w.WriteEndArray();

        w.WritePropertyName("nodes");
        w.WriteStartArray();
        foreach (var node in graph.Nodes)
        {
            w.WriteStartObject();
            w.WriteString("name", node.Name);
            w.WriteString("op", node.OpType == GlacierOpType.Custom ? node.CustomOpName : node.OpType.ToString());
            w.WritePropertyName("inputs");
            w.WriteStartArray();
            foreach (string inp in node.Inputs) w.WriteStringValue(inp);
            w.WriteEndArray();
            w.WritePropertyName("outputs");
            w.WriteStartArray();
            foreach (string outp in node.Outputs) w.WriteStringValue(outp);
            w.WriteEndArray();
            w.WritePropertyName("attributes");
            w.WriteStartObject();
            foreach (var kvp in node.Attributes)
            {
                w.WritePropertyName(kvp.Key);
                WriteAttr(w, kvp.Value);
            }
            w.WriteEndObject();
            w.WriteEndObject();
        }
        w.WriteEndArray();

        w.WriteEndObject();
        w.Flush();
        return ms.ToArray();
    }

    public static GlacierGraph ReadJson(ReadOnlySpan<byte> json, IReadOnlyDictionary<string, GlacierTensor>? weights = null)
    {
        using var doc = JsonDocument.Parse(json.ToArray());
        var root = doc.RootElement;
        var graph = new GlacierGraph
        {
            Name = root.TryGetProperty("name", out var n) ? (n.GetString() ?? "glacier_graph") : "glacier_graph",
            SourceFormat = root.TryGetProperty("source_format", out var sf) ? (sf.GetString() ?? "glacier") : "glacier"
        };

        if (root.TryGetProperty("metadata", out var meta) && meta.ValueKind == JsonValueKind.Object)
        {
            foreach (var prop in meta.EnumerateObject())
            {
                graph.Metadata[prop.Name] = prop.Value.GetString() ?? string.Empty;
            }
        }

        if (root.TryGetProperty("inputs", out var ins)) ReadValueInfoList(ins, graph.Inputs);
        if (root.TryGetProperty("outputs", out var outs)) ReadValueInfoList(outs, graph.Outputs);

        if (weights is not null)
        {
            foreach (var kvp in weights)
            {
                graph.Initializers[kvp.Key] = kvp.Value;
            }
        }

        if (root.TryGetProperty("initializers", out var inits) && inits.ValueKind == JsonValueKind.Array)
        {
            foreach (var el in inits.EnumerateArray())
            {
                string name = el.GetProperty("name").GetString() ?? "";
                if (graph.Initializers.TryGetValue(name, out var tensor))
                {
                    if (el.TryGetProperty("quant_axis", out var qa)) tensor.QuantizedAxis = qa.GetInt32();
                    if (el.TryGetProperty("quant_scales", out var qs))
                    {
                        tensor.QuantScales = qs.EnumerateArray().Select(static x => x.GetSingle()).ToArray();
                    }
                    if (el.TryGetProperty("quant_zero_points", out var qz))
                    {
                        tensor.QuantZeroPoints = qz.EnumerateArray().Select(static x => x.GetInt64()).ToArray();
                    }
                }
            }
        }

        if (root.TryGetProperty("nodes", out var nodes) && nodes.ValueKind == JsonValueKind.Array)
        {
            foreach (var el in nodes.EnumerateArray())
            {
                string opStr = el.GetProperty("op").GetString() ?? "Custom";
                bool parsed = Enum.TryParse<GlacierOpType>(opStr, ignoreCase: true, out var opType);
                var node = new GlacierNode
                {
                    Name = el.TryGetProperty("name", out var nn) ? (nn.GetString() ?? "") : "",
                    OpType = parsed ? opType : GlacierOpType.Custom,
                    CustomOpName = parsed ? string.Empty : opStr
                };
                if (el.TryGetProperty("inputs", out var ni))
                {
                    foreach (var s in ni.EnumerateArray()) node.Inputs.Add(s.GetString() ?? "");
                }
                if (el.TryGetProperty("outputs", out var no))
                {
                    foreach (var s in no.EnumerateArray()) node.Outputs.Add(s.GetString() ?? "");
                }
                if (el.TryGetProperty("attributes", out var attrs) && attrs.ValueKind == JsonValueKind.Object)
                {
                    foreach (var ap in attrs.EnumerateObject())
                    {
                        node.Attributes[ap.Name] = ReadAttr(ap.Value);
                    }
                }
                graph.Nodes.Add(node);
            }
        }

        return graph;
    }

    private static void WriteValueInfoList(Utf8JsonWriter w, string propName, List<GlacierValueInfo> list)
    {
        w.WritePropertyName(propName);
        w.WriteStartArray();
        foreach (var vi in list)
        {
            w.WriteStartObject();
            w.WriteString("name", vi.Name);
            w.WriteString("dtype", vi.DataType.ToSafetensorsDType());
            w.WritePropertyName("shape");
            w.WriteStartArray();
            foreach (long d in vi.Shape) w.WriteNumberValue(d);
            w.WriteEndArray();
            w.WriteEndObject();
        }
        w.WriteEndArray();
    }

    private static void ReadValueInfoList(JsonElement arr, List<GlacierValueInfo> dest)
    {
        if (arr.ValueKind != JsonValueKind.Array) return;
        foreach (var el in arr.EnumerateArray())
        {
            var vi = new GlacierValueInfo
            {
                Name = el.TryGetProperty("name", out var n) ? (n.GetString() ?? "") : "",
                DataType = el.TryGetProperty("dtype", out var dt)
                    ? GlacierDataTypeExtensions.FromSafetensorsDType(dt.GetString() ?? "F32")
                    : GlacierDataType.Float32
            };
            if (el.TryGetProperty("shape", out var sh) && sh.ValueKind == JsonValueKind.Array)
            {
                vi.Shape = sh.EnumerateArray().Select(static x => x.GetInt64()).ToArray();
            }
            dest.Add(vi);
        }
    }

    private static void WriteAttr(Utf8JsonWriter w, GlacierAttribute a)
    {
        w.WriteStartObject();
        w.WriteString("kind", a.Kind.ToString());
        switch (a.Kind)
        {
            case GlacierAttributeKind.Int: w.WriteNumber("value", a.IntValue); break;
            case GlacierAttributeKind.Float: w.WriteNumber("value", a.FloatValue); break;
            case GlacierAttributeKind.String: w.WriteString("value", a.StringValue); break;
            case GlacierAttributeKind.Ints:
                w.WritePropertyName("value");
                w.WriteStartArray();
                foreach (long v in a.IntsValue) w.WriteNumberValue(v);
                w.WriteEndArray();
                break;
            case GlacierAttributeKind.Floats:
                w.WritePropertyName("value");
                w.WriteStartArray();
                foreach (float v in a.FloatsValue) w.WriteNumberValue(v);
                w.WriteEndArray();
                break;
            case GlacierAttributeKind.Strings:
                w.WritePropertyName("value");
                w.WriteStartArray();
                foreach (string v in a.StringsValue) w.WriteStringValue(v);
                w.WriteEndArray();
                break;
        }
        w.WriteEndObject();
    }

    private static GlacierAttribute ReadAttr(JsonElement el)
    {
        string kind = el.TryGetProperty("kind", out var k) ? (k.GetString() ?? "String") : "String";
        if (!el.TryGetProperty("value", out var val)) return GlacierAttribute.String("");
        return kind switch
        {
            "Int" => GlacierAttribute.Int(val.GetInt64()),
            "Float" => GlacierAttribute.Float(val.GetSingle()),
            "String" => GlacierAttribute.String(val.GetString() ?? ""),
            "Ints" => GlacierAttribute.Ints(val.EnumerateArray().Select(static x => x.GetInt64()).ToArray()),
            "Floats" => GlacierAttribute.Floats(val.EnumerateArray().Select(static x => x.GetSingle()).ToArray()),
            "Strings" => GlacierAttribute.Strings(val.EnumerateArray().Select(static x => x.GetString() ?? "").ToArray()),
            _ => GlacierAttribute.String("")
        };
    }
}
