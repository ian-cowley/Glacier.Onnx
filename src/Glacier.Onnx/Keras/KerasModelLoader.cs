using System.Buffers;
using System.IO.Compression;
using System.Text.Json;
using Glacier.Onnx.Ir;
using Glacier.Onnx.Safetensors;

namespace Glacier.Onnx.Keras;

/// <summary>
/// Pure C# Native AOT .keras (Keras v3 ZIP + config.json + Safetensors/HDF5 weight map) loader.
/// Uses JsonDocument (zero reflection) for Native AOT compatibility.
/// </summary>
public static class KerasModelLoader
{
    public const long MaxEntryBytes = 256L * 1024 * 1024;
    public const long MaxTotalArchiveBytes = 1024L * 1024 * 1024;

    public static GlacierGraph LoadFile(string path)
    {
        using var fs = File.OpenRead(path);
        return Load(fs);
    }

    public static GlacierGraph Load(byte[] zipBytes)
    {
        using var ms = new MemoryStream(zipBytes, writable: false);
        return Load(ms);
    }

    public static GlacierGraph Load(Stream zipStream)
    {
        using var archive = new ZipArchive(zipStream, ZipArchiveMode.Read, leaveOpen: true);

        ZipArchiveEntry? configEntry = archive.GetEntry("config.json")
            ?? archive.Entries.FirstOrDefault(static e => e.Name.Equals("config.json", StringComparison.OrdinalIgnoreCase));
        if (configEntry is null)
        {
            throw new InvalidDataException("Keras archive does not contain config.json.");
        }

        long totalRead = 0;
        byte[] configBytes = ReadAllBytes(configEntry, ref totalRead);
        Dictionary<string, GlacierTensor> weights = LoadWeightsFromArchive(archive, ref totalRead);

        using var doc = JsonDocument.Parse(configBytes);
        return BuildGraphFromConfig(doc.RootElement, weights);
    }

    public static byte[] CreateKerasArchive(string configJson, IReadOnlyDictionary<string, GlacierTensor> weights, string? metadataJson = null)
    {
        using var ms = new MemoryStream();
        using (var archive = new ZipArchive(ms, ZipArchiveMode.Create, leaveOpen: true))
        {
            var cfgEntry = archive.CreateEntry("config.json");
            using (var s = cfgEntry.Open())
            using (var sw = new StreamWriter(s))
            {
                sw.Write(configJson);
            }

            if (!string.IsNullOrEmpty(metadataJson))
            {
                var metaEntry = archive.CreateEntry("metadata.json");
                using var msMeta = metaEntry.Open();
                using var swMeta = new StreamWriter(msMeta);
                swMeta.Write(metadataJson);
            }

            byte[] stBytes = SafetensorsFile.Write(weights);
            var wEntry = archive.CreateEntry("model.weights.safetensors");
            using (var ws = wEntry.Open())
            {
                ws.Write(stBytes, 0, stBytes.Length);
            }
        }
        return ms.ToArray();
    }

    private static Dictionary<string, GlacierTensor> LoadWeightsFromArchive(ZipArchive archive, ref long totalRead)
    {
        var stEntry = archive.GetEntry("model.weights.safetensors")
            ?? archive.Entries.FirstOrDefault(static e => e.Name.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase));
        if (stEntry is not null)
        {
            var (tensors, _) = SafetensorsFile.Read(ReadAllBytes(stEntry, ref totalRead));
            return tensors;
        }

        var h5Entry = archive.GetEntry("model.weights.h5")
            ?? archive.Entries.FirstOrDefault(static e => e.Name.EndsWith(".h5", StringComparison.OrdinalIgnoreCase) || e.Name.EndsWith(".hdf5", StringComparison.OrdinalIgnoreCase));
        if (h5Entry is not null)
        {
            return Hdf5Reader.ReadDatasets(ReadAllBytes(h5Entry, ref totalRead));
        }

        return new Dictionary<string, GlacierTensor>(StringComparer.Ordinal);
    }

    private static byte[] ReadAllBytes(ZipArchiveEntry entry, ref long totalRead)
    {
        if (entry.Length > MaxEntryBytes)
        {
            throw new InvalidDataException($"Keras archive entry '{entry.FullName}' exceeds maximum allowed size ({MaxEntryBytes} bytes).");
        }

        using var s = entry.Open();
        using var ms = new MemoryStream();
        byte[] buffer = ArrayPool<byte>.Shared.Rent(81920);
        try
        {
            long entryBytes = 0;
            int read;
            while ((read = s.Read(buffer, 0, buffer.Length)) > 0)
            {
                entryBytes += read;
                totalRead += read;
                if (entryBytes > MaxEntryBytes)
                {
                    throw new InvalidDataException($"Keras archive entry '{entry.FullName}' exceeds maximum allowed size ({MaxEntryBytes} bytes).");
                }
                if (totalRead > MaxTotalArchiveBytes)
                {
                    throw new InvalidDataException($"Keras archive exceeds maximum total uncompressed size ({MaxTotalArchiveBytes} bytes).");
                }
                ms.Write(buffer, 0, read);
            }
            return ms.ToArray();
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private static GlacierGraph BuildGraphFromConfig(JsonElement root, Dictionary<string, GlacierTensor> weights)
    {
        var graph = new GlacierGraph { SourceFormat = "keras" };
        if (root.TryGetProperty("config", out var configObj) &&
            configObj.TryGetProperty("name", out var nameProp))
        {
            graph.Name = nameProp.GetString() ?? "keras_model";
        }
        else
        {
            configObj = root;
        }

        foreach (var kvp in weights)
        {
            graph.Initializers[kvp.Key] = kvp.Value;
        }

        string className = root.TryGetProperty("class_name", out var cnProp) ? (cnProp.GetString() ?? "Sequential") : "Sequential";
        if (!configObj.TryGetProperty("layers", out var layersElem) || layersElem.ValueKind != JsonValueKind.Array)
        {
            throw new InvalidDataException("Keras config.json missing config.layers array.");
        }

        string currentTensor = "input_0";
        long[]? inputShape = null;
        if (configObj.TryGetProperty("build_input_shape", out var bis) && bis.ValueKind == JsonValueKind.Array)
        {
            inputShape = ReadShapeArray(bis);
        }

        var layerOutputMap = new Dictionary<string, string>(StringComparer.Ordinal);
        bool isFunctional = className.Equals("Functional", StringComparison.OrdinalIgnoreCase) ||
                            className.Equals("Model", StringComparison.OrdinalIgnoreCase);

        int layerIdx = 0;
        foreach (var layer in layersElem.EnumerateArray())
        {
            string layerClass = layer.TryGetProperty("class_name", out var lcn) ? (lcn.GetString() ?? "") : "";
            var layerCfg = layer.TryGetProperty("config", out var lc) ? lc : layer;
            string layerName = layerCfg.TryGetProperty("name", out var ln) ? (ln.GetString() ?? $"layer_{layerIdx}") : $"layer_{layerIdx}";
            layerIdx++;

            if (layerClass.Equals("InputLayer", StringComparison.OrdinalIgnoreCase))
            {
                long[] shape = [];
                if (layerCfg.TryGetProperty("batch_shape", out var bs) && bs.ValueKind == JsonValueKind.Array)
                {
                    shape = ReadShapeArray(bs);
                }
                else if (layerCfg.TryGetProperty("batch_input_shape", out var bis2) && bis2.ValueKind == JsonValueKind.Array)
                {
                    shape = ReadShapeArray(bis2);
                }
                else if (inputShape is not null)
                {
                    shape = inputShape;
                }
                string inName = layerName;
                graph.Inputs.Add(new GlacierValueInfo
                {
                    Name = inName,
                    DataType = GlacierDataType.Float32,
                    Shape = shape
                });
                layerOutputMap[layerName] = inName;
                currentTensor = inName;
                continue;
            }

            if (graph.Inputs.Count == 0 && !isFunctional)
            {
                graph.Inputs.Add(new GlacierValueInfo
                {
                    Name = currentTensor,
                    DataType = GlacierDataType.Float32,
                    Shape = inputShape ?? [-1]
                });
            }

            List<string> inboundInputs = ResolveInboundInputs(layer, isFunctional, layerOutputMap, currentTensor);
            string outName = $"{layerName}_out";
            EmitKerasLayer(graph, layerClass, layerName, layerCfg, inboundInputs, outName, graph.Initializers);
            layerOutputMap[layerName] = outName;
            currentTensor = outName;
        }

        if (isFunctional && configObj.TryGetProperty("output_layers", out var outLayers) && outLayers.ValueKind == JsonValueKind.Array)
        {
            foreach (var ol in outLayers.EnumerateArray())
            {
                if (ol.ValueKind == JsonValueKind.Array && ol.GetArrayLength() > 0)
                {
                    string ln = ol[0].GetString() ?? "";
                    if (layerOutputMap.TryGetValue(ln, out string? mapped))
                    {
                        graph.Outputs.Add(new GlacierValueInfo { Name = mapped, DataType = GlacierDataType.Float32 });
                    }
                }
            }
        }

        if (graph.Outputs.Count == 0 && !string.IsNullOrEmpty(currentTensor))
        {
            graph.Outputs.Add(new GlacierValueInfo { Name = currentTensor, DataType = GlacierDataType.Float32 });
        }

        return graph;
    }

    private static List<string> ResolveInboundInputs(
        JsonElement layer,
        bool isFunctional,
        Dictionary<string, string> layerOutputMap,
        string fallbackTensor)
    {
        if (!isFunctional || !layer.TryGetProperty("inbound_nodes", out var inbound) || inbound.ValueKind != JsonValueKind.Array)
        {
            return [fallbackTensor];
        }

        var result = new List<string>();
        foreach (var node in inbound.EnumerateArray())
        {
            // Keras v3 format: {"args": [{"class_name": "__keras_tensor__", "config": {"keras_history": ["layer_name", 0, 0]}}]}
            if (node.ValueKind == JsonValueKind.Object && node.TryGetProperty("args", out var args))
            {
                CollectKerasHistory(args, layerOutputMap, result);
            }
            // Keras v2 format: [["layer_name", 0, 0, {}]]
            else if (node.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in node.EnumerateArray())
                {
                    if (item.ValueKind == JsonValueKind.Array && item.GetArrayLength() > 0 && item[0].ValueKind == JsonValueKind.String)
                    {
                        string src = item[0].GetString()!;
                        result.Add(layerOutputMap.TryGetValue(src, out string? mapped) ? mapped : src);
                    }
                }
            }
        }
        return result.Count > 0 ? result : [fallbackTensor];
    }

    private static void CollectKerasHistory(JsonElement elem, Dictionary<string, string> map, List<string> result)
    {
        if (elem.ValueKind == JsonValueKind.Array)
        {
            foreach (var item in elem.EnumerateArray()) CollectKerasHistory(item, map, result);
        }
        else if (elem.ValueKind == JsonValueKind.Object)
        {
            if (elem.TryGetProperty("config", out var cfg) &&
                cfg.TryGetProperty("keras_history", out var hist) &&
                hist.ValueKind == JsonValueKind.Array && hist.GetArrayLength() > 0)
            {
                string src = hist[0].GetString() ?? "";
                if (!string.IsNullOrEmpty(src))
                {
                    result.Add(map.TryGetValue(src, out string? mapped) ? mapped : src);
                }
            }
        }
    }

    private static void EmitKerasLayer(
        GlacierGraph graph,
        string layerClass,
        string layerName,
        JsonElement cfg,
        List<string> inputs,
        string finalOutput,
        Dictionary<string, GlacierTensor> weights)
    {
        string activation = cfg.TryGetProperty("activation", out var actProp) ? (actProp.GetString() ?? "linear") : "linear";
        bool hasActivation = !string.IsNullOrEmpty(activation) && !activation.Equals("linear", StringComparison.OrdinalIgnoreCase);
        string preActOut = hasActivation ? $"{layerName}_preact" : finalOutput;

        switch (layerClass)
        {
            case "Dense":
            {
                string kernelName = FindWeight(weights, layerName, "kernel", "vars/0");
                string? biasName = FindOptionalWeight(weights, layerName, "bias", "vars/1");
                if (biasName is not null)
                {
                    var gemm = new GlacierNode { Name = layerName, OpType = GlacierOpType.Gemm };
                    gemm.Inputs.AddRange([inputs[0], kernelName, biasName]);
                    gemm.Outputs.Add(preActOut);
                    graph.Nodes.Add(gemm);
                }
                else
                {
                    var mm = new GlacierNode { Name = layerName, OpType = GlacierOpType.MatMul };
                    mm.Inputs.AddRange([inputs[0], kernelName]);
                    mm.Outputs.Add(preActOut);
                    graph.Nodes.Add(mm);
                }
                break;
            }
            case "Conv2D":
            case "DepthwiseConv2D":
            {
                bool isDw = layerClass == "DepthwiseConv2D";
                string wKey = isDw ? "depthwise_kernel" : "kernel";
                string wName = FindWeight(weights, layerName, wKey, "vars/0");
                string? bName = FindOptionalWeight(weights, layerName, "bias", "vars/1");

                // Convert Keras HWIO (or HWC_in*M) weights into ONNX OIHW (or (C*M)x1xHxW) if 4D
                if (weights.TryGetValue(wName, out var wt) && wt.Shape.Length == 4)
                {
                    weights[wName] = isDw ? TransposeKerasDepthwiseKernelToOnnx(wt) : TransposeHwioToOihw(wt);
                }

                // Keras uses NHWC by default; wrap with NHWC->NCHW and NCHW->NHWC unless data_format == channels_first
                string dataFormat = cfg.TryGetProperty("data_format", out var df) ? (df.GetString() ?? "channels_last") : "channels_last";
                bool isNhwc = !dataFormat.Equals("channels_first", StringComparison.OrdinalIgnoreCase);

                string convInput = inputs[0];
                string convOut = isNhwc ? $"{layerName}_nchw_out" : preActOut;
                if (isNhwc)
                {
                    var toNchw = new GlacierNode { Name = $"{layerName}_to_nchw", OpType = GlacierOpType.Transpose };
                    toNchw.Inputs.Add(inputs[0]);
                    toNchw.Outputs.Add($"{layerName}_nchw_in");
                    toNchw.Attributes["perm"] = GlacierAttribute.Ints(0, 3, 1, 2);
                    graph.Nodes.Add(toNchw);
                    convInput = $"{layerName}_nchw_in";
                }

                var conv = new GlacierNode
                {
                    Name = layerName,
                    OpType = isDw ? GlacierOpType.DepthwiseConv : GlacierOpType.Conv
                };
                conv.Inputs.Add(convInput);
                conv.Inputs.Add(wName);
                if (bName is not null) conv.Inputs.Add(bName);
                conv.Outputs.Add(convOut);

                if (cfg.TryGetProperty("strides", out var strides) && strides.ValueKind == JsonValueKind.Array)
                {
                    conv.Attributes["strides"] = GlacierAttribute.Ints(ReadShapeArray(strides));
                }
                if (cfg.TryGetProperty("dilation_rate", out var dil) && dil.ValueKind == JsonValueKind.Array)
                {
                    conv.Attributes["dilations"] = GlacierAttribute.Ints(ReadShapeArray(dil));
                }
                string padding = cfg.TryGetProperty("padding", out var pad) ? (pad.GetString() ?? "valid") : "valid";
                conv.Attributes["auto_pad"] = GlacierAttribute.String(padding.Equals("same", StringComparison.OrdinalIgnoreCase) ? "SAME_UPPER" : "VALID");
                if (isDw && weights.TryGetValue(wName, out var dwWeight) && dwWeight.Shape.Length == 4)
                {
                    conv.Attributes["group"] = GlacierAttribute.Int(dwWeight.Shape[0]);
                }
                graph.Nodes.Add(conv);

                if (isNhwc)
                {
                    var toNhwc = new GlacierNode { Name = $"{layerName}_to_nhwc", OpType = GlacierOpType.Transpose };
                    toNhwc.Inputs.Add(convOut);
                    toNhwc.Outputs.Add(preActOut);
                    toNhwc.Attributes["perm"] = GlacierAttribute.Ints(0, 2, 3, 1);
                    graph.Nodes.Add(toNhwc);
                }
                break;
            }
            case "BatchNormalization":
            {
                string gamma = FindWeight(weights, layerName, "gamma", "vars/0");
                string beta = FindWeight(weights, layerName, "beta", "vars/1");
                string mean = FindWeight(weights, layerName, "moving_mean", "vars/2");
                string var = FindWeight(weights, layerName, "moving_variance", "vars/3");
                float eps = cfg.TryGetProperty("epsilon", out var ep) ? ep.GetSingle() : 1e-3f;
                var bn = new GlacierNode { Name = layerName, OpType = GlacierOpType.BatchNormalization };
                bn.Inputs.AddRange([inputs[0], gamma, beta, mean, var]);
                bn.Outputs.Add(preActOut);
                bn.Attributes["epsilon"] = GlacierAttribute.Float(eps);
                graph.Nodes.Add(bn);
                break;
            }
            case "LayerNormalization":
            {
                string gamma = FindWeight(weights, layerName, "gamma", "vars/0");
                string beta = FindWeight(weights, layerName, "beta", "vars/1");
                float eps = cfg.TryGetProperty("epsilon", out var ep) ? ep.GetSingle() : 1e-3f;
                long axis = -1;
                if (cfg.TryGetProperty("axis", out var ax))
                {
                    axis = ax.ValueKind == JsonValueKind.Array ? ax[0].GetInt64() : ax.GetInt64();
                }
                var ln = new GlacierNode { Name = layerName, OpType = GlacierOpType.LayerNormalization };
                ln.Inputs.AddRange([inputs[0], gamma, beta]);
                ln.Outputs.Add(preActOut);
                ln.Attributes["epsilon"] = GlacierAttribute.Float(eps);
                ln.Attributes["axis"] = GlacierAttribute.Int(axis);
                graph.Nodes.Add(ln);
                break;
            }
            case "Flatten":
            {
                var node = new GlacierNode { Name = layerName, OpType = GlacierOpType.Flatten };
                node.Inputs.Add(inputs[0]);
                node.Outputs.Add(preActOut);
                node.Attributes["axis"] = GlacierAttribute.Int(1);
                graph.Nodes.Add(node);
                break;
            }
            case "Reshape":
            {
                long[] target = cfg.TryGetProperty("target_shape", out var ts) ? ReadShapeArray(ts) : [-1];
                long[] fullShape = [-1, .. target];
                string shapeTensorName = $"{layerName}_shape";
                weights[shapeTensorName] = GlacierTensor.FromInt64s(shapeTensorName, fullShape, fullShape.Length);
                var node = new GlacierNode { Name = layerName, OpType = GlacierOpType.Reshape };
                node.Inputs.AddRange([inputs[0], shapeTensorName]);
                node.Outputs.Add(preActOut);
                graph.Nodes.Add(node);
                break;
            }
            case "Dropout":
            {
                var node = new GlacierNode { Name = layerName, OpType = GlacierOpType.Identity };
                node.Inputs.Add(inputs[0]);
                node.Outputs.Add(preActOut);
                graph.Nodes.Add(node);
                break;
            }
            case "Activation":
            {
                var op = MapActivation(activation);
                var node = new GlacierNode { Name = layerName, OpType = op };
                node.Inputs.Add(inputs[0]);
                node.Outputs.Add(finalOutput);
                graph.Nodes.Add(node);
                return;
            }
            case "ReLU":
            {
                var node = new GlacierNode { Name = layerName, OpType = GlacierOpType.Relu };
                node.Inputs.Add(inputs[0]);
                node.Outputs.Add(preActOut);
                graph.Nodes.Add(node);
                break;
            }
            case "LeakyReLU":
            {
                float alpha = cfg.TryGetProperty("negative_slope", out var ns) ? ns.GetSingle()
                    : (cfg.TryGetProperty("alpha", out var al) ? al.GetSingle() : 0.3f);
                var node = new GlacierNode { Name = layerName, OpType = GlacierOpType.LeakyRelu };
                node.Inputs.Add(inputs[0]);
                node.Outputs.Add(preActOut);
                node.Attributes["alpha"] = GlacierAttribute.Float(alpha);
                graph.Nodes.Add(node);
                break;
            }
            case "Softmax":
            {
                long axis = cfg.TryGetProperty("axis", out var ax) ? ax.GetInt64() : -1;
                var node = new GlacierNode { Name = layerName, OpType = GlacierOpType.Softmax };
                node.Inputs.Add(inputs[0]);
                node.Outputs.Add(preActOut);
                node.Attributes["axis"] = GlacierAttribute.Int(axis);
                graph.Nodes.Add(node);
                break;
            }
            case "Add":
            case "Subtract":
            case "Multiply":
            {
                var op = layerClass switch
                {
                    "Add" => GlacierOpType.Add,
                    "Subtract" => GlacierOpType.Sub,
                    _ => GlacierOpType.Mul
                };
                var node = new GlacierNode { Name = layerName, OpType = op };
                node.Inputs.AddRange(inputs);
                node.Outputs.Add(preActOut);
                graph.Nodes.Add(node);
                break;
            }
            case "Concatenate":
            {
                long axis = cfg.TryGetProperty("axis", out var ax) ? ax.GetInt64() : -1;
                var node = new GlacierNode { Name = layerName, OpType = GlacierOpType.Concat };
                node.Inputs.AddRange(inputs);
                node.Outputs.Add(preActOut);
                node.Attributes["axis"] = GlacierAttribute.Int(axis);
                graph.Nodes.Add(node);
                break;
            }
            case "GlobalAveragePooling2D":
            {
                var toNchw = new GlacierNode { Name = $"{layerName}_to_nchw", OpType = GlacierOpType.Transpose };
                toNchw.Inputs.Add(inputs[0]);
                toNchw.Outputs.Add($"{layerName}_nchw");
                toNchw.Attributes["perm"] = GlacierAttribute.Ints(0, 3, 1, 2);
                graph.Nodes.Add(toNchw);

                var gap = new GlacierNode { Name = layerName, OpType = GlacierOpType.GlobalAveragePool };
                gap.Inputs.Add($"{layerName}_nchw");
                gap.Outputs.Add($"{layerName}_gap");
                graph.Nodes.Add(gap);

                var flat = new GlacierNode { Name = $"{layerName}_flat", OpType = GlacierOpType.Flatten };
                flat.Inputs.Add($"{layerName}_gap");
                flat.Outputs.Add(preActOut);
                flat.Attributes["axis"] = GlacierAttribute.Int(1);
                graph.Nodes.Add(flat);
                break;
            }
            default:
            {
                var node = new GlacierNode
                {
                    Name = layerName,
                    OpType = GlacierOpType.Custom,
                    CustomOpName = layerClass
                };
                node.Inputs.AddRange(inputs);
                node.Outputs.Add(preActOut);
                graph.Nodes.Add(node);
                break;
            }
        }

        if (hasActivation)
        {
            var actNode = new GlacierNode
            {
                Name = $"{layerName}_act",
                OpType = MapActivation(activation)
            };
            actNode.Inputs.Add(preActOut);
            actNode.Outputs.Add(finalOutput);
            graph.Nodes.Add(actNode);
        }
    }

    private static GlacierOpType MapActivation(string name) => name.ToLowerInvariant() switch
    {
        "relu" => GlacierOpType.Relu,
        "relu6" => GlacierOpType.Relu6,
        "sigmoid" => GlacierOpType.Sigmoid,
        "tanh" => GlacierOpType.Tanh,
        "softmax" => GlacierOpType.Softmax,
        "gelu" => GlacierOpType.Gelu,
        "swish" or "silu" => GlacierOpType.Silu,
        "hard_swish" => GlacierOpType.HardSwish,
        _ => GlacierOpType.Relu
    };

    private static string FindWeight(Dictionary<string, GlacierTensor> weights, string layerName, string suffix, string altSuffix)
        => FindOptionalWeight(weights, layerName, suffix, altSuffix) ?? $"{layerName}/{suffix}";

    private static string? FindOptionalWeight(Dictionary<string, GlacierTensor> weights, string layerName, string suffix, string altSuffix)
    {
        string[] candidates =
        [
            $"{layerName}/{suffix}",
            $"layers/{layerName}/{altSuffix}",
            $"{layerName}/{altSuffix}",
            $"{layerName}.{suffix}",
            $"{layerName}_{suffix}"
        ];
        foreach (string c in candidates)
        {
            if (weights.ContainsKey(c)) return c;
        }
        return weights.Keys.FirstOrDefault(k =>
            k.Contains(layerName, StringComparison.Ordinal) &&
            (k.EndsWith(suffix, StringComparison.Ordinal) || k.EndsWith(altSuffix, StringComparison.Ordinal)));
    }

    private static long[] ReadShapeArray(JsonElement arr)
    {
        var list = new List<long>();
        foreach (var el in arr.EnumerateArray())
        {
            list.Add(el.ValueKind == JsonValueKind.Number ? el.GetInt64() : -1);
        }
        return [.. list];
    }

    private static GlacierTensor TransposeHwioToOihw(GlacierTensor t)
    {
        float[] src = t.AsFloatArray();
        int kh = (int)t.Shape[0], kw = (int)t.Shape[1], ic = (int)t.Shape[2], oc = (int)t.Shape[3];
        float[] dst = new float[src.Length];
        for (int h = 0; h < kh; h++)
        for (int w = 0; w < kw; w++)
        for (int c = 0; c < ic; c++)
        for (int o = 0; o < oc; o++)
        {
            dst[((o * ic + c) * kh + h) * kw + w] = src[((h * kw + w) * ic + c) * oc + o];
        }
        return GlacierTensor.FromFloats(t.Name, dst, oc, ic, kh, kw);
    }

    private static GlacierTensor TransposeKerasDepthwiseKernelToOnnx(GlacierTensor t)
    {
        // Keras depthwise_kernel: [kH, kW, C_in, depth_mult] -> ONNX [C_in*depth_mult, 1, kH, kW]
        float[] src = t.AsFloatArray();
        int kh = (int)t.Shape[0], kw = (int)t.Shape[1], ic = (int)t.Shape[2], dm = (int)t.Shape[3];
        int oc = ic * dm;
        float[] dst = new float[src.Length];
        for (int h = 0; h < kh; h++)
        for (int w = 0; w < kw; w++)
        for (int c = 0; c < ic; c++)
        for (int m = 0; m < dm; m++)
        {
            int o = c * dm + m;
            dst[(o * kh + h) * kw + w] = src[((h * kw + w) * ic + c) * dm + m];
        }
        return GlacierTensor.FromFloats(t.Name, dst, oc, 1, kh, kw);
    }
}
