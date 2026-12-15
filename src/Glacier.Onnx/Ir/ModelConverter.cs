using System.Buffers.Binary;
using Glacier.Onnx.Keras;
using Glacier.Onnx.Onnx;
using Glacier.Onnx.Safetensors;
using Glacier.Onnx.TensorFlow;
using Glacier.Onnx.TfLite;

namespace Glacier.Onnx.Ir;

/// <summary>
/// Unified model converter converting ONNX (.onnx), TFLite (.tflite), TensorFlow (.pb),
/// and Keras (.keras) models into unified <see cref="GlacierGraph"/> and .safetensors packages.
/// </summary>
public static class ModelConverter
{
    public static GlacierGraph LoadAuto(string path)
    {
        string fullPath = Path.GetFullPath(path);
        string ext = Path.GetExtension(fullPath).ToLowerInvariant();
        string? dir = Path.GetDirectoryName(fullPath);
        return ext switch
        {
            ".onnx" => FromOnnx(OnnxParser.ParseFile(fullPath), dir),
            ".tflite" => FromTfLite(TfLiteParser.ParseFile(fullPath)),
            ".pb" => FromTensorFlow(TfGraphDefParser.ParseAuto(File.ReadAllBytes(fullPath))),
            ".keras" => KerasModelLoader.LoadFile(fullPath),
            ".json" => LoadGlacierPackage(fullPath),
            _ => throw new NotSupportedException($"Unsupported model extension: {ext}")
        };
    }

    public static GlacierGraph LoadGlacierPackage(string manifestJsonPath)
    {
        string dir = Path.GetDirectoryName(manifestJsonPath) ?? ".";
        string baseName = Path.GetFileName(manifestJsonPath);
        if (baseName.EndsWith(".glacier.json", StringComparison.OrdinalIgnoreCase))
        {
            baseName = baseName[..^".glacier.json".Length];
        }
        else
        {
            baseName = Path.GetFileNameWithoutExtension(manifestJsonPath);
        }
        string stPath = Path.Combine(dir, baseName + ".safetensors");
        Dictionary<string, GlacierTensor>? weights = null;
        MemoryMappedTensorStore? mappedStore = null;
        if (File.Exists(stPath))
        {
            var fi = new FileInfo(stPath);
            if (fi.Length > 64 * 1024 * 1024)
            {
                (weights, _, mappedStore) = SafetensorsFile.ReadMappedFile(stPath);
            }
            else
            {
                (weights, _) = SafetensorsFile.ReadFile(stPath);
            }
        }
        var graph = GlacierGraphManifest.ReadJson(File.ReadAllBytes(manifestJsonPath), weights);
        if (mappedStore is not null)
        {
            graph.RegisterOwnedStore(mappedStore);
        }
        return graph;
    }

    public static (string SafetensorsPath, string ManifestPath) ExportSafetensorsPackage(GlacierGraph graph, string outputPrefix)
    {
        string prefix = outputPrefix;
        if (prefix.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            prefix = prefix[..^".safetensors".Length];
        }
        else if (prefix.EndsWith(".glacier.json", StringComparison.OrdinalIgnoreCase))
        {
            prefix = prefix[..^".glacier.json".Length];
        }

        string? dir = Path.GetDirectoryName(prefix);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        string stPath = prefix + ".safetensors";
        string jsonPath = prefix + ".glacier.json";

        var meta = new Dictionary<string, string>(graph.Metadata, StringComparer.Ordinal)
        {
            ["glacier.format"] = "glacier-graph-v1",
            ["glacier.source_format"] = graph.SourceFormat,
            ["glacier.graph_name"] = graph.Name
        };
        SafetensorsFile.WriteFile(stPath, graph.Initializers, meta);
        File.WriteAllBytes(jsonPath, GlacierGraphManifest.WriteJson(graph));
        return (stPath, jsonPath);
    }

    public static GlacierGraph FromOnnx(OnnxModel model, string? modelDirectory = null)
    {
        var g = new GlacierGraph
        {
            Name = string.IsNullOrEmpty(model.Graph.Name) ? "onnx_graph" : model.Graph.Name,
            SourceFormat = "onnx"
        };
        if (model.OpsetImports.Count > 0)
        {
            g.Metadata["onnx.opset"] = model.OpsetImports[0].Version.ToString();
        }
        foreach (var kvp in model.MetadataProps)
        {
            g.Metadata[kvp.Key] = kvp.Value;
        }

        Dictionary<string, MemoryMappedTensorStore>? extStores = null;
        foreach (var init in model.Graph.Initializers)
        {
            var gt = new GlacierTensor
            {
                Name = init.Name,
                DataType = GlacierDataTypeExtensions.FromOnnx(init.DataType),
                Shape = [.. init.Dims]
            };

            if (init.DataLocation == OnnxDataLocation.External && init.ExternalData.TryGetValue("location", out string? loc) && !string.IsNullOrEmpty(loc))
            {
                if (string.IsNullOrEmpty(modelDirectory))
                {
                    throw new InvalidDataException($"Initializer '{init.Name}' uses External data ('{loc}') but no modelDirectory was provided.");
                }
                string fullExtPath = MemoryMappedTensorStore.ResolveConfinedPath(modelDirectory, loc);
                extStores ??= new Dictionary<string, MemoryMappedTensorStore>(StringComparer.OrdinalIgnoreCase);
                if (!extStores.TryGetValue(fullExtPath, out var store))
                {
                    store = new MemoryMappedTensorStore(fullExtPath);
                    extStores[fullExtPath] = store;
                    g.RegisterOwnedStore(store);
                }
                long offset = init.ExternalData.TryGetValue("offset", out string? offStr) && long.TryParse(offStr, out long parsedOff) ? parsedOff : 0L;
                long expectedBytes = gt.DataType.ComputeStorageBytes(gt.ElementCount);
                long length = init.ExternalData.TryGetValue("length", out string? lenStr) && long.TryParse(lenStr, out long parsedLen)
                    ? parsedLen
                    : (expectedBytes > 0 ? expectedBytes : store.Length - offset);
                gt.SetMappedBacking(store, offset, length);
            }
            else
            {
                gt.RawData = init.ToRawBytes();
            }

            g.Initializers[init.Name] = gt;
        }

        foreach (var fn in model.Functions)
        {
            var gf = new GlacierFunction
            {
                Name = fn.Name,
                Domain = fn.Domain
            };
            gf.Inputs.AddRange(fn.Inputs);
            gf.Outputs.AddRange(fn.Outputs);
            gf.Attributes.AddRange(fn.Attributes);
            foreach (var fnode in fn.Nodes)
            {
                gf.Nodes.Add(ConvertOnnxNode(fnode, gf.Nodes.Count, g.Initializers));
            }
            string fnKey = string.IsNullOrEmpty(fn.Domain) ? fn.Name : $"{fn.Domain}::{fn.Name}";
            g.Functions[fnKey] = gf;
            if (!g.Functions.ContainsKey(fn.Name))
            {
                g.Functions[fn.Name] = gf;
            }
        }

        foreach (var vi in model.Graph.Inputs)
        {
            if (g.Initializers.ContainsKey(vi.Name)) continue;
            g.Inputs.Add(ConvertValueInfo(vi));
        }
        foreach (var vo in model.Graph.Outputs)
        {
            g.Outputs.Add(ConvertValueInfo(vo));
        }

        foreach (var node in model.Graph.Nodes)
        {
            g.Nodes.Add(ConvertOnnxNode(node, g.Nodes.Count, g.Initializers));
        }

        return g;
    }

    private static GlacierNode ConvertOnnxNode(OnnxNode node, int index, Dictionary<string, GlacierTensor> initializers)
    {
        var mappedOp = MapOnnxOp(node.OpType);
        var gn = new GlacierNode
        {
            Name = string.IsNullOrEmpty(node.Name) ? $"{node.OpType}_{index}" : node.Name,
            OpType = mappedOp,
            CustomOpName = mappedOp == GlacierOpType.Custom ? node.OpType : string.Empty
        };
        gn.Inputs.AddRange(node.Inputs);
        gn.Outputs.AddRange(node.Outputs);
        foreach (var attr in node.Attributes)
        {
            gn.Attributes[attr.Name] = ConvertOnnxAttr(attr);
        }
        if (node.OpType == "Conv" && gn.GetInt("group", 1) > 1)
        {
            string wName = gn.Inputs.Count > 1 ? gn.Inputs[1] : "";
            if (initializers.TryGetValue(wName, out var wt) && wt.Shape.Length >= 2 && wt.Shape[1] == 1 && gn.GetInt("group", 1) == wt.Shape[0])
            {
                gn.OpType = GlacierOpType.DepthwiseConv;
            }
        }
        return gn;
    }

    public static OnnxModel ToOnnx(GlacierGraph graph, long opsetVersion = 18)
    {
        var model = new OnnxModel
        {
            IrVersion = 9,
            ProducerName = "Glacier.Onnx",
            ProducerVersion = "1.0.0"
        };
        model.OpsetImports.Add(new OnnxOperatorSetId { Domain = "", Version = opsetVersion });
        model.Graph.Name = graph.Name;

        foreach (var vi in graph.Inputs)
        {
            model.Graph.Inputs.Add(OnnxValueInfo.CreateTensor(vi.Name, vi.DataType.ToOnnx(), vi.Shape));
        }
        foreach (var vo in graph.Outputs)
        {
            model.Graph.Outputs.Add(OnnxValueInfo.CreateTensor(vo.Name, vo.DataType.ToOnnx(), vo.Shape));
        }
        foreach (var init in graph.Initializers.Values)
        {
            var ot = new OnnxTensor
            {
                Name = init.Name,
                DataType = init.DataType.ToOnnx(),
                RawData = [.. init.RawData]
            };
            ot.Dims.AddRange(init.Shape);
            model.Graph.Initializers.Add(ot);
        }
        foreach (var node in graph.Nodes)
        {
            var on = new OnnxNode
            {
                Name = node.Name,
                OpType = node.OpType == GlacierOpType.Custom ? node.CustomOpName : ToOnnxOpName(node.OpType)
            };
            on.Inputs.AddRange(node.Inputs);
            on.Outputs.AddRange(node.Outputs);
            foreach (var kvp in node.Attributes)
            {
                on.Attributes.Add(ToOnnxAttr(kvp.Key, kvp.Value));
            }
            model.Graph.Nodes.Add(on);
        }
        return model;
    }

    public static GlacierGraph FromTfLite(TfLiteModel model)
    {
        if (model.SubGraphs.Count == 0)
        {
            throw new InvalidDataException("TFLite model contains no subgraphs.");
        }

        var sg = model.SubGraphs[0];
        var g = new GlacierGraph
        {
            Name = string.IsNullOrEmpty(sg.Name) ? "tflite_graph" : sg.Name,
            SourceFormat = "tflite"
        };
        g.Metadata["tflite.version"] = model.Version.ToString();
        if (!string.IsNullOrEmpty(model.Description))
        {
            g.Metadata["description"] = model.Description;
        }

        string[] tensorNames = new string[sg.Tensors.Count];
        for (int i = 0; i < sg.Tensors.Count; i++)
        {
            var t = sg.Tensors[i];
            string name = string.IsNullOrEmpty(t.Name) ? $"tensor_{i}" : t.Name;
            tensorNames[i] = name;

            byte[] bufData = t.BufferIndex < model.Buffers.Count ? model.Buffers[(int)t.BufferIndex].Data : [];
            if (bufData.Length > 0 && !sg.Inputs.Contains(i))
            {
                var gt = new GlacierTensor
                {
                    Name = name,
                    DataType = GlacierDataTypeExtensions.FromTfLite(t.Type),
                    Shape = t.Shape.Select(static s => (long)s).ToArray(),
                    RawData = [.. bufData]
                };
                if (t.Quantization is { HasQuantization: true } q)
                {
                    gt.QuantScales = [.. q.Scale];
                    gt.QuantZeroPoints = [.. q.ZeroPoint];
                    gt.QuantizedAxis = q.IsPerChannel ? q.QuantizedDimension : -1;
                }
                g.Initializers[name] = gt;
            }
        }

        foreach (int idx in sg.Inputs)
        {
            var t = sg.Tensors[idx];
            var vi = new GlacierValueInfo
            {
                Name = tensorNames[idx],
                DataType = GlacierDataTypeExtensions.FromTfLite(t.Type),
                Shape = t.Shape.Select(static s => (long)s).ToArray()
            };
            if (t.Quantization is { HasQuantization: true } q)
            {
                vi.QuantScales = [.. q.Scale];
                vi.QuantZeroPoints = [.. q.ZeroPoint];
                vi.QuantizedAxis = q.IsPerChannel ? q.QuantizedDimension : -1;
            }
            g.Inputs.Add(vi);
        }

        foreach (int idx in sg.Outputs)
        {
            var t = sg.Tensors[idx];
            var vo = new GlacierValueInfo
            {
                Name = tensorNames[idx],
                DataType = GlacierDataTypeExtensions.FromTfLite(t.Type),
                Shape = t.Shape.Select(static s => (long)s).ToArray()
            };
            if (t.Quantization is { HasQuantization: true } q)
            {
                vo.QuantScales = [.. q.Scale];
                vo.QuantZeroPoints = [.. q.ZeroPoint];
                vo.QuantizedAxis = q.IsPerChannel ? q.QuantizedDimension : -1;
            }
            g.Outputs.Add(vo);
        }

        for (int opIdx = 0; opIdx < sg.Operators.Count; opIdx++)
        {
            var op = sg.Operators[opIdx];
            var code = op.OpcodeIndex < model.OperatorCodes.Count
                ? model.OperatorCodes[(int)op.OpcodeIndex]
                : new TfLiteOperatorCode();
            var builtin = code.EffectiveBuiltinCode;
            string nodeName = $"{builtin}_{opIdx}";

            EmitTfLiteOperator(g, sg, op, builtin, code.CustomCode, nodeName, tensorNames);
        }

        return g;
    }

    private static void EmitTfLiteOperator(
        GlacierGraph g,
        TfLiteSubGraph sg,
        TfLiteOperator op,
        TfLiteBuiltinOperator builtin,
        string customCode,
        string nodeName,
        string[] tensorNames)
    {
        bool isQuantized = op.Inputs.Any(i => i >= 0 && sg.Tensors[i].Type is TfLiteTensorType.Int8 or TfLiteTensorType.UInt8) ||
                           op.Outputs.Any(o => o >= 0 && sg.Tensors[o].Type is TfLiteTensorType.Int8 or TfLiteTensorType.UInt8);

        TfLiteActivationFunctionType fusedAct = TfLiteActivationFunctionType.None;
        var gn = new GlacierNode { Name = nodeName };

        switch (builtin)
        {
            case TfLiteBuiltinOperator.Conv2D:
            case TfLiteBuiltinOperator.DepthwiseConv2D:
            {
                bool isDw = builtin == TfLiteBuiltinOperator.DepthwiseConv2D;
                var cOpt = op.BuiltinOptions as TfLiteConv2DOptions;
                var dwOpt = op.BuiltinOptions as TfLiteDepthwiseConv2DOptions;
                fusedAct = isDw ? (dwOpt?.FusedActivationFunction ?? TfLiteActivationFunctionType.None)
                                : (cOpt?.FusedActivationFunction ?? TfLiteActivationFunctionType.None);
                int strideH = isDw ? (dwOpt?.StrideH ?? 1) : (cOpt?.StrideH ?? 1);
                int strideW = isDw ? (dwOpt?.StrideW ?? 1) : (cOpt?.StrideW ?? 1);
                int dilH = isDw ? (dwOpt?.DilationHFactor ?? 1) : (cOpt?.DilationHFactor ?? 1);
                int dilW = isDw ? (dwOpt?.DilationWFactor ?? 1) : (cOpt?.DilationWFactor ?? 1);
                var pad = isDw ? (dwOpt?.Padding ?? TfLitePadding.Valid) : (cOpt?.Padding ?? TfLitePadding.Valid);

                // TFLite input is NHWC; convert input NHWC->NCHW and weight OHWI (or 1HWO for DW) -> OIHW
                string inName = tensorNames[op.Inputs[0]];
                string wName = tensorNames[op.Inputs[1]];
                string? bName = op.Inputs.Count > 2 && op.Inputs[2] >= 0 ? tensorNames[op.Inputs[2]] : null;
                string outName = tensorNames[op.Outputs[0]];

                if (g.Initializers.TryGetValue(wName, out var wt) && wt.Shape.Length == 4)
                {
                    g.Initializers[wName] = isDw ? TransposeTfLiteDwWeightToOnnx(wt) : TransposeOhwiToOihw(wt);
                }

                string nchwIn = $"{nodeName}_nchw_in";
                var tIn = new GlacierNode { Name = $"{nodeName}_nhwc2nchw", OpType = GlacierOpType.Transpose };
                tIn.Inputs.Add(inName);
                tIn.Outputs.Add(nchwIn);
                tIn.Attributes["perm"] = GlacierAttribute.Ints(0, 3, 1, 2);
                g.Nodes.Add(tIn);

                string convOut = $"{nodeName}_nchw_out";
                gn.OpType = isQuantized ? GlacierOpType.QLinearConv : (isDw ? GlacierOpType.DepthwiseConv : GlacierOpType.Conv);
                gn.Attributes["strides"] = GlacierAttribute.Ints(strideH, strideW);
                gn.Attributes["dilations"] = GlacierAttribute.Ints(dilH, dilW);
                gn.Attributes["auto_pad"] = GlacierAttribute.String(pad == TfLitePadding.Same ? "SAME_UPPER" : "VALID");
                if (isDw && g.Initializers.TryGetValue(wName, out var dwW))
                {
                    gn.Attributes["group"] = GlacierAttribute.Int(dwW.Shape[0]);
                }

                if (isQuantized)
                {
                    AddTfLiteQuantAttributes(gn, sg, op.Inputs[0], op.Inputs[1], op.Outputs[0]);
                    gn.Inputs.Add(nchwIn);
                    gn.Inputs.Add(wName);
                    if (bName is not null) gn.Inputs.Add(bName);
                }
                else
                {
                    gn.Inputs.Add(nchwIn);
                    gn.Inputs.Add(wName);
                    if (bName is not null) gn.Inputs.Add(bName);
                }
                gn.Outputs.Add(convOut);
                g.Nodes.Add(gn);

                string finalOut = fusedAct == TfLiteActivationFunctionType.None ? outName : $"{nodeName}_preact";
                var tOut = new GlacierNode { Name = $"{nodeName}_nchw2nhwc", OpType = GlacierOpType.Transpose };
                tOut.Inputs.Add(convOut);
                tOut.Outputs.Add(finalOut);
                tOut.Attributes["perm"] = GlacierAttribute.Ints(0, 2, 3, 1);
                g.Nodes.Add(tOut);

                if (fusedAct != TfLiteActivationFunctionType.None)
                {
                    EmitFusedActivation(g, nodeName, finalOut, outName, fusedAct, isQuantized, sg.Tensors[op.Outputs[0]]);
                }
                return;
            }

            case TfLiteBuiltinOperator.FullyConnected:
            {
                var fcOpt = op.BuiltinOptions as TfLiteFullyConnectedOptions;
                fusedAct = fcOpt?.FusedActivationFunction ?? TfLiteActivationFunctionType.None;
                string inName = tensorNames[op.Inputs[0]];
                string wName = tensorNames[op.Inputs[1]]; // TFLite FC weight is [out_features, in_features]
                string? bName = op.Inputs.Count > 2 && op.Inputs[2] >= 0 ? tensorNames[op.Inputs[2]] : null;
                string outName = tensorNames[op.Outputs[0]];
                string preAct = fusedAct == TfLiteActivationFunctionType.None ? outName : $"{nodeName}_preact";

                if (isQuantized)
                {
                    gn.OpType = GlacierOpType.QLinearMatMul;
                    gn.Attributes["transB"] = GlacierAttribute.Int(1);
                    AddTfLiteQuantAttributes(gn, sg, op.Inputs[0], op.Inputs[1], op.Outputs[0]);
                    gn.Inputs.Add(inName);
                    gn.Inputs.Add(wName);
                    if (bName is not null) gn.Inputs.Add(bName);
                }
                else
                {
                    gn.OpType = GlacierOpType.Gemm;
                    gn.Attributes["transB"] = GlacierAttribute.Int(1);
                    gn.Inputs.Add(inName);
                    gn.Inputs.Add(wName);
                    if (bName is not null) gn.Inputs.Add(bName);
                }
                gn.Outputs.Add(preAct);
                g.Nodes.Add(gn);

                if (fusedAct != TfLiteActivationFunctionType.None)
                {
                    EmitFusedActivation(g, nodeName, preAct, outName, fusedAct, isQuantized, sg.Tensors[op.Outputs[0]]);
                }
                return;
            }

            case TfLiteBuiltinOperator.MaxPool2D:
            case TfLiteBuiltinOperator.AveragePool2D:
            {
                bool isMax = builtin == TfLiteBuiltinOperator.MaxPool2D;
                var pOpt = op.BuiltinOptions as TfLitePool2DOptions ?? new TfLitePool2DOptions();
                string inName = tensorNames[op.Inputs[0]];
                string outName = tensorNames[op.Outputs[0]];

                string nchwIn = $"{nodeName}_nchw_in";
                var tIn = new GlacierNode { Name = $"{nodeName}_nhwc2nchw", OpType = GlacierOpType.Transpose };
                tIn.Inputs.Add(inName);
                tIn.Outputs.Add(nchwIn);
                tIn.Attributes["perm"] = GlacierAttribute.Ints(0, 3, 1, 2);
                g.Nodes.Add(tIn);

                string nchwOut = $"{nodeName}_nchw_out";
                gn.OpType = isQuantized ? (isMax ? GlacierOpType.QMaxPool : GlacierOpType.QAveragePool)
                                        : (isMax ? GlacierOpType.MaxPool : GlacierOpType.AveragePool);
                gn.Inputs.Add(nchwIn);
                gn.Outputs.Add(nchwOut);
                gn.Attributes["kernel_shape"] = GlacierAttribute.Ints(pOpt.FilterHeight, pOpt.FilterWidth);
                gn.Attributes["strides"] = GlacierAttribute.Ints(pOpt.StrideH, pOpt.StrideW);
                gn.Attributes["auto_pad"] = GlacierAttribute.String(pOpt.Padding == TfLitePadding.Same ? "SAME_UPPER" : "VALID");
                g.Nodes.Add(gn);

                var tOut = new GlacierNode { Name = $"{nodeName}_nchw2nhwc", OpType = GlacierOpType.Transpose };
                tOut.Inputs.Add(nchwOut);
                tOut.Outputs.Add(outName);
                tOut.Attributes["perm"] = GlacierAttribute.Ints(0, 2, 3, 1);
                g.Nodes.Add(tOut);
                return;
            }

            case TfLiteBuiltinOperator.Add:
                gn.OpType = isQuantized ? GlacierOpType.QLinearAdd : GlacierOpType.Add;
                if (isQuantized) AddTfLiteQuantAttributes(gn, sg, op.Inputs[0], op.Inputs[1], op.Outputs[0]);
                break;
            case TfLiteBuiltinOperator.Sub: gn.OpType = GlacierOpType.Sub; break;
            case TfLiteBuiltinOperator.Mul: gn.OpType = GlacierOpType.Mul; break;
            case TfLiteBuiltinOperator.Div: gn.OpType = GlacierOpType.Div; break;
            case TfLiteBuiltinOperator.Relu: gn.OpType = isQuantized ? GlacierOpType.QRelu : GlacierOpType.Relu; break;
            case TfLiteBuiltinOperator.Relu6: gn.OpType = isQuantized ? GlacierOpType.QRelu6 : GlacierOpType.Relu6; break;
            case TfLiteBuiltinOperator.LeakyRelu:
                gn.OpType = isQuantized ? GlacierOpType.QLeakyRelu : GlacierOpType.LeakyRelu;
                if (op.BuiltinOptions is TfLiteLeakyReluOptions lro) gn.Attributes["alpha"] = GlacierAttribute.Float(lro.Alpha);
                break;
            case TfLiteBuiltinOperator.Logistic: gn.OpType = isQuantized ? GlacierOpType.QSigmoid : GlacierOpType.Sigmoid; break;
            case TfLiteBuiltinOperator.Tanh: gn.OpType = isQuantized ? GlacierOpType.QTanh : GlacierOpType.Tanh; break;
            case TfLiteBuiltinOperator.Gelu: gn.OpType = GlacierOpType.Gelu; break;
            case TfLiteBuiltinOperator.HardSwish: gn.OpType = GlacierOpType.HardSwish; break;
            case TfLiteBuiltinOperator.Softmax:
                gn.OpType = isQuantized ? GlacierOpType.QSoftmax : GlacierOpType.Softmax;
                gn.Attributes["axis"] = GlacierAttribute.Int(-1);
                if (op.BuiltinOptions is TfLiteSoftmaxOptions smo) gn.Attributes["beta"] = GlacierAttribute.Float(smo.Beta);
                break;
            case TfLiteBuiltinOperator.Reshape:
                gn.OpType = GlacierOpType.Reshape;
                if (op.BuiltinOptions is TfLiteReshapeOptions rso && rso.NewShape.Count > 0 && op.Inputs.Count == 1)
                {
                    string shapeConst = $"{nodeName}_shape";
                    g.Initializers[shapeConst] = GlacierTensor.FromInt64s(shapeConst, rso.NewShape.Select(static x => (long)x).ToArray(), rso.NewShape.Count);
                    gn.Inputs.Add(tensorNames[op.Inputs[0]]);
                    gn.Inputs.Add(shapeConst);
                    gn.Outputs.Add(tensorNames[op.Outputs[0]]);
                    g.Nodes.Add(gn);
                    return;
                }
                break;
            case TfLiteBuiltinOperator.Transpose: gn.OpType = GlacierOpType.Transpose; break;
            case TfLiteBuiltinOperator.Concatenation:
                gn.OpType = GlacierOpType.Concat;
                if (op.BuiltinOptions is TfLiteConcatenationOptions cco) gn.Attributes["axis"] = GlacierAttribute.Int(cco.Axis);
                break;
            case TfLiteBuiltinOperator.Pad:
            case TfLiteBuiltinOperator.PadV2: gn.OpType = GlacierOpType.Pad; break;
            case TfLiteBuiltinOperator.Squeeze:
                gn.OpType = GlacierOpType.Squeeze;
                if (op.BuiltinOptions is TfLiteSqueezeOptions sqo && sqo.SqueezeDims.Count > 0)
                    gn.Attributes["axes"] = GlacierAttribute.Ints(sqo.SqueezeDims.Select(static x => (long)x).ToArray());
                break;
            case TfLiteBuiltinOperator.Split: gn.OpType = GlacierOpType.Split; break;
            case TfLiteBuiltinOperator.Gather: gn.OpType = GlacierOpType.Gather; break;
            case TfLiteBuiltinOperator.Slice: gn.OpType = GlacierOpType.Slice; break;
            case TfLiteBuiltinOperator.Mean:
                gn.OpType = GlacierOpType.ReduceMean;
                if (op.BuiltinOptions is TfLiteReducerOptions rmo) gn.Attributes["keepdims"] = GlacierAttribute.Int(rmo.KeepDims ? 1 : 0);
                break;
            case TfLiteBuiltinOperator.Sum:
                gn.OpType = GlacierOpType.ReduceSum;
                if (op.BuiltinOptions is TfLiteReducerOptions rso2) gn.Attributes["keepdims"] = GlacierAttribute.Int(rso2.KeepDims ? 1 : 0);
                break;
            case TfLiteBuiltinOperator.Cast:
                gn.OpType = GlacierOpType.Cast;
                if (op.BuiltinOptions is TfLiteCastOptions co)
                    gn.Attributes["to"] = GlacierAttribute.Int((long)GlacierDataTypeExtensions.FromTfLite(co.OutDataType).ToOnnx());
                break;
            case TfLiteBuiltinOperator.Quantize:
            {
                gn.OpType = GlacierOpType.QuantizeLinear;
                var outT = sg.Tensors[op.Outputs[0]];
                if (outT.Quantization is { HasQuantization: true } q)
                {
                    gn.Attributes["scale"] = GlacierAttribute.Float(q.Scale[0]);
                    gn.Attributes["zero_point"] = GlacierAttribute.Int(q.ZeroPoint.Count > 0 ? q.ZeroPoint[0] : 0);
                    gn.Attributes["out_dtype"] = GlacierAttribute.String(GlacierDataTypeExtensions.FromTfLite(outT.Type).ToString());
                }
                break;
            }
            case TfLiteBuiltinOperator.Dequantize:
            {
                gn.OpType = GlacierOpType.DequantizeLinear;
                var inT = sg.Tensors[op.Inputs[0]];
                if (inT.Quantization is { HasQuantization: true } q)
                {
                    gn.Attributes["scale"] = GlacierAttribute.Float(q.Scale[0]);
                    gn.Attributes["zero_point"] = GlacierAttribute.Int(q.ZeroPoint.Count > 0 ? q.ZeroPoint[0] : 0);
                }
                break;
            }
            case TfLiteBuiltinOperator.ResizeBilinear:
                gn.OpType = GlacierOpType.Resize;
                gn.Attributes["mode"] = GlacierAttribute.String("linear");
                break;
            case TfLiteBuiltinOperator.ResizeNearestNeighbor:
                gn.OpType = GlacierOpType.Resize;
                gn.Attributes["mode"] = GlacierAttribute.String("nearest");
                break;
            case TfLiteBuiltinOperator.BatchMatMul:
                gn.OpType = GlacierOpType.MatMul;
                break;
            default:
                gn.OpType = GlacierOpType.Custom;
                gn.CustomOpName = string.IsNullOrEmpty(customCode) ? builtin.ToString() : customCode;
                break;
        }

        foreach (int inp in op.Inputs)
        {
            gn.Inputs.Add(inp >= 0 ? tensorNames[inp] : string.Empty);
        }
        foreach (int outp in op.Outputs)
        {
            gn.Outputs.Add(outp >= 0 ? tensorNames[outp] : string.Empty);
        }
        if (isQuantized && op.Inputs.Count > 0 && op.Inputs[0] >= 0)
        {
            var inT = sg.Tensors[op.Inputs[0]];
            if (inT.Quantization is { HasQuantization: true } iq && !gn.Attributes.ContainsKey("scale"))
            {
                gn.Attributes["scale"] = GlacierAttribute.Float(iq.Scale[0]);
                gn.Attributes["zero_point"] = GlacierAttribute.Int(iq.ZeroPoint.Count > 0 ? iq.ZeroPoint[0] : 0);
            }
        }
        if (isQuantized && op.Outputs.Count > 0 && op.Outputs[0] >= 0)
        {
            var outT = sg.Tensors[op.Outputs[0]];
            if (outT.Quantization is { HasQuantization: true } oq)
            {
                gn.Attributes["y_scale"] = GlacierAttribute.Float(oq.Scale[0]);
                gn.Attributes["y_zero_point"] = GlacierAttribute.Int(oq.ZeroPoint.Count > 0 ? oq.ZeroPoint[0] : 0);
                gn.Attributes["out_dtype"] = GlacierAttribute.String(GlacierDataTypeExtensions.FromTfLite(outT.Type).ToString());
            }
        }
        g.Nodes.Add(gn);
    }

    private static void AddTfLiteQuantAttributes(GlacierNode gn, TfLiteSubGraph sg, int aIdx, int bIdx, int yIdx)
    {
        if (aIdx >= 0 && sg.Tensors[aIdx].Quantization is { HasQuantization: true } aq)
        {
            gn.Attributes["a_scale"] = GlacierAttribute.Float(aq.Scale[0]);
            gn.Attributes["a_zero_point"] = GlacierAttribute.Int(aq.ZeroPoint.Count > 0 ? aq.ZeroPoint[0] : 0);
        }
        if (bIdx >= 0 && sg.Tensors[bIdx].Quantization is { HasQuantization: true } bq)
        {
            if (bq.Scale.Count == 1)
            {
                gn.Attributes["b_scale"] = GlacierAttribute.Float(bq.Scale[0]);
                gn.Attributes["b_zero_point"] = GlacierAttribute.Int(bq.ZeroPoint.Count > 0 ? bq.ZeroPoint[0] : 0);
            }
            else
            {
                gn.Attributes["b_scales"] = GlacierAttribute.Floats([.. bq.Scale]);
                gn.Attributes["b_zero_points"] = GlacierAttribute.Ints([.. bq.ZeroPoint]);
            }
        }
        if (yIdx >= 0 && sg.Tensors[yIdx].Quantization is { HasQuantization: true } yq)
        {
            gn.Attributes["y_scale"] = GlacierAttribute.Float(yq.Scale[0]);
            gn.Attributes["y_zero_point"] = GlacierAttribute.Int(yq.ZeroPoint.Count > 0 ? yq.ZeroPoint[0] : 0);
            gn.Attributes["out_dtype"] = GlacierAttribute.String(GlacierDataTypeExtensions.FromTfLite(sg.Tensors[yIdx].Type).ToString());
        }
    }

    private static void EmitFusedActivation(
        GlacierGraph g,
        string baseName,
        string inputName,
        string outputName,
        TfLiteActivationFunctionType act,
        bool isQuantized,
        TfLiteTensor outTensor)
    {
        var op = act switch
        {
            TfLiteActivationFunctionType.Relu => isQuantized ? GlacierOpType.QRelu : GlacierOpType.Relu,
            TfLiteActivationFunctionType.Relu6 => isQuantized ? GlacierOpType.QRelu6 : GlacierOpType.Relu6,
            TfLiteActivationFunctionType.Tanh => isQuantized ? GlacierOpType.QTanh : GlacierOpType.Tanh,
            _ => GlacierOpType.Relu
        };
        var actNode = new GlacierNode { Name = $"{baseName}_{act}", OpType = op };
        actNode.Inputs.Add(inputName);
        actNode.Outputs.Add(outputName);
        if (isQuantized && outTensor.Quantization is { HasQuantization: true } q)
        {
            actNode.Attributes["scale"] = GlacierAttribute.Float(q.Scale[0]);
            actNode.Attributes["zero_point"] = GlacierAttribute.Int(q.ZeroPoint.Count > 0 ? q.ZeroPoint[0] : 0);
            actNode.Attributes["out_dtype"] = GlacierAttribute.String(GlacierDataTypeExtensions.FromTfLite(outTensor.Type).ToString());
        }
        g.Nodes.Add(actNode);
    }

    public static GlacierGraph FromTensorFlow(TfGraphDef gd)
    {
        var g = new GlacierGraph { Name = "tf_graph", SourceFormat = "tensorflow" };
        g.Metadata["tf.producer_version"] = gd.ProducerVersion.ToString();

        var producers = new HashSet<string>(StringComparer.Ordinal);
        var consumed = new HashSet<string>(StringComparer.Ordinal);

        foreach (var node in gd.Nodes)
        {
            if (node.Op == "Const")
            {
                if (node.Attrs.TryGetValue("value", out var val) && val.TensorValue is { } tp)
                {
                    var dt = GlacierDataTypeExtensions.FromTf(tp.DType);
                    byte[] raw = tp.TensorContent.Length > 0 ? tp.TensorContent : EncodeTfFallbackTensor(tp, dt);
                    g.Initializers[node.Name] = new GlacierTensor
                    {
                        Name = node.Name,
                        DataType = dt,
                        Shape = [.. tp.Shape.Dims],
                        RawData = raw
                    };
                }
                continue;
            }

            if (node.Op == "Placeholder")
            {
                var dt = node.Attrs.TryGetValue("dtype", out var dtAttr) && dtAttr.TypeValue.HasValue
                    ? GlacierDataTypeExtensions.FromTf(dtAttr.TypeValue.Value)
                    : GlacierDataType.Float32;
                long[] shape = node.Attrs.TryGetValue("shape", out var shAttr) && shAttr.ShapeValue is not null
                    ? [.. shAttr.ShapeValue.Dims]
                    : [];
                g.Inputs.Add(new GlacierValueInfo { Name = node.Name, DataType = dt, Shape = shape });
                producers.Add(node.Name);
                continue;
            }

            var gn = new GlacierNode { Name = node.Name, OpType = MapTfOp(node.Op) };
            if (gn.OpType == GlacierOpType.Custom) gn.CustomOpName = node.Op;

            foreach (string rawIn in node.Inputs)
            {
                if (rawIn.StartsWith('^')) continue; // control dependency
                string cleanIn = rawIn.Contains(':') ? rawIn[..rawIn.IndexOf(':')] : rawIn;
                gn.Inputs.Add(cleanIn);
                consumed.Add(cleanIn);
            }
            gn.Outputs.Add(node.Name);
            producers.Add(node.Name);

            // Extract common TF attributes
            if (node.Op is "MatMul" or "BatchMatMul" or "BatchMatMulV2")
            {
                bool transA = (node.Attrs.TryGetValue("transpose_a", out var ta) && ta.BoolValue == true) ||
                              (node.Attrs.TryGetValue("adj_x", out var ax) && ax.BoolValue == true);
                bool transB = (node.Attrs.TryGetValue("transpose_b", out var tb) && tb.BoolValue == true) ||
                              (node.Attrs.TryGetValue("adj_y", out var ay) && ay.BoolValue == true);
                if (transA) gn.Attributes["transA"] = GlacierAttribute.Int(1);
                if (transB) gn.Attributes["transB"] = GlacierAttribute.Int(1);
                if (transA || transB) gn.OpType = GlacierOpType.Gemm;
            }
            else if (node.Op is "Conv2D" or "DepthwiseConv2dNative")
            {
                bool isDw = node.Op == "DepthwiseConv2dNative";
                string df = node.Attrs.TryGetValue("data_format", out var dfa) ? dfa.StringValue : "NHWC";
                long[] strides = node.Attrs.TryGetValue("strides", out var sa) && sa.ListValue is not null ? [.. sa.ListValue.Ints] : [1, 1, 1, 1];
                string padding = node.Attrs.TryGetValue("padding", out var pa) ? pa.StringValue : "VALID";
                long[] dil = node.Attrs.TryGetValue("dilations", out var da) && da.ListValue is not null ? [.. da.ListValue.Ints] : [1, 1, 1, 1];
                bool nhwc = !df.Equals("NCHW", StringComparison.OrdinalIgnoreCase);

                gn.Attributes["strides"] = nhwc && strides.Length == 4
                    ? GlacierAttribute.Ints(strides[1], strides[2])
                    : GlacierAttribute.Ints(strides.Length == 4 ? strides[2] : 1, strides.Length == 4 ? strides[3] : 1);
                gn.Attributes["dilations"] = nhwc && dil.Length == 4
                    ? GlacierAttribute.Ints(dil[1], dil[2])
                    : GlacierAttribute.Ints(dil.Length == 4 ? dil[2] : 1, dil.Length == 4 ? dil[3] : 1);
                gn.Attributes["auto_pad"] = GlacierAttribute.String(padding.Equals("SAME", StringComparison.OrdinalIgnoreCase) ? "SAME_UPPER" : "VALID");

                if (nhwc && gn.Inputs.Count >= 2)
                {
                    string wName = gn.Inputs[1];
                    if (g.Initializers.TryGetValue(wName, out var wt) && wt.Shape.Length == 4)
                    {
                        g.Initializers[wName] = isDw ? TransposeTfDwHwioToOnnx(wt) : TransposeHwioToOihw(wt);
                    }
                    if (isDw && g.Initializers.TryGetValue(wName, out var dwW))
                    {
                        gn.Attributes["group"] = GlacierAttribute.Int(dwW.Shape[0]);
                    }
                    // Wrap with NHWC->NCHW and NCHW->NHWC
                    string nchwIn = $"{node.Name}_nchw_in";
                    var tIn = new GlacierNode { Name = $"{node.Name}_nhwc2nchw", OpType = GlacierOpType.Transpose };
                    tIn.Inputs.Add(gn.Inputs[0]);
                    tIn.Outputs.Add(nchwIn);
                    tIn.Attributes["perm"] = GlacierAttribute.Ints(0, 3, 1, 2);
                    g.Nodes.Add(tIn);

                    gn.Inputs[0] = nchwIn;
                    gn.Outputs[0] = $"{node.Name}_nchw_out";
                    g.Nodes.Add(gn);

                    var tOut = new GlacierNode { Name = $"{node.Name}_nchw2nhwc", OpType = GlacierOpType.Transpose };
                    tOut.Inputs.Add($"{node.Name}_nchw_out");
                    tOut.Outputs.Add(node.Name);
                    tOut.Attributes["perm"] = GlacierAttribute.Ints(0, 2, 3, 1);
                    g.Nodes.Add(tOut);
                    continue;
                }
            }
            else if (node.Op is "MaxPool" or "AvgPool")
            {
                string df = node.Attrs.TryGetValue("data_format", out var dfa) ? dfa.StringValue : "NHWC";
                bool nhwc = !df.Equals("NCHW", StringComparison.OrdinalIgnoreCase);
                long[] ksize = node.Attrs.TryGetValue("ksize", out var ka) && ka.ListValue is not null ? [.. ka.ListValue.Ints] : [1, 2, 2, 1];
                long[] strides = node.Attrs.TryGetValue("strides", out var sa) && sa.ListValue is not null ? [.. sa.ListValue.Ints] : [1, 2, 2, 1];
                string padding = node.Attrs.TryGetValue("padding", out var pa) ? pa.StringValue : "VALID";
                gn.Attributes["kernel_shape"] = nhwc ? GlacierAttribute.Ints(ksize[1], ksize[2]) : GlacierAttribute.Ints(ksize[2], ksize[3]);
                gn.Attributes["strides"] = nhwc ? GlacierAttribute.Ints(strides[1], strides[2]) : GlacierAttribute.Ints(strides[2], strides[3]);
                gn.Attributes["auto_pad"] = GlacierAttribute.String(padding.Equals("SAME", StringComparison.OrdinalIgnoreCase) ? "SAME_UPPER" : "VALID");
                if (nhwc)
                {
                    string nchwIn = $"{node.Name}_nchw_in";
                    var tIn = new GlacierNode { Name = $"{node.Name}_nhwc2nchw", OpType = GlacierOpType.Transpose };
                    tIn.Inputs.Add(gn.Inputs[0]);
                    tIn.Outputs.Add(nchwIn);
                    tIn.Attributes["perm"] = GlacierAttribute.Ints(0, 3, 1, 2);
                    g.Nodes.Add(tIn);

                    gn.Inputs[0] = nchwIn;
                    gn.Outputs[0] = $"{node.Name}_nchw_out";
                    g.Nodes.Add(gn);

                    var tOut = new GlacierNode { Name = $"{node.Name}_nchw2nhwc", OpType = GlacierOpType.Transpose };
                    tOut.Inputs.Add($"{node.Name}_nchw_out");
                    tOut.Outputs.Add(node.Name);
                    tOut.Attributes["perm"] = GlacierAttribute.Ints(0, 2, 3, 1);
                    g.Nodes.Add(tOut);
                    continue;
                }
            }
            else if (node.Op == "LeakyRelu" && node.Attrs.TryGetValue("alpha", out var alphaAttr) && alphaAttr.FloatValue.HasValue)
            {
                gn.Attributes["alpha"] = GlacierAttribute.Float(alphaAttr.FloatValue.Value);
            }
            else if (node.Op == "Softmax" && node.Attrs.TryGetValue("axis", out var axAttr) && axAttr.IntValue.HasValue)
            {
                gn.Attributes["axis"] = GlacierAttribute.Int(axAttr.IntValue.Value);
            }
            else if (node.Op is "Mean" or "Sum")
            {
                if (node.Attrs.TryGetValue("keep_dims", out var kd) && kd.BoolValue.HasValue)
                {
                    gn.Attributes["keepdims"] = GlacierAttribute.Int(kd.BoolValue.Value ? 1 : 0);
                }
            }
            else if (node.Op == "ConcatV2" && gn.Inputs.Count >= 2)
            {
                // In TF ConcatV2, the last input is the axis scalar Const
                string axisName = gn.Inputs[^1];
                if (g.Initializers.TryGetValue(axisName, out var axisT))
                {
                    long[] axVals = axisT.AsInt64Array();
                    if (axVals.Length > 0) gn.Attributes["axis"] = GlacierAttribute.Int(axVals[0]);
                    gn.Inputs.RemoveAt(gn.Inputs.Count - 1);
                }
            }
            else if (node.Op is "FusedBatchNorm" or "FusedBatchNormV3")
            {
                if (node.Attrs.TryGetValue("epsilon", out var eps) && eps.FloatValue.HasValue)
                {
                    gn.Attributes["epsilon"] = GlacierAttribute.Float(eps.FloatValue.Value);
                }
            }

            g.Nodes.Add(gn);
        }

        // Outputs are nodes whose names are not consumed by any downstream node
        foreach (var node in g.Nodes)
        {
            foreach (string outName in node.Outputs)
            {
                if (!consumed.Contains(outName))
                {
                    g.Outputs.Add(new GlacierValueInfo { Name = outName, DataType = GlacierDataType.Float32 });
                }
            }
        }
        if (g.Outputs.Count == 0 && g.Nodes.Count > 0)
        {
            var last = g.Nodes[^1];
            if (last.Outputs.Count > 0)
            {
                g.Outputs.Add(new GlacierValueInfo { Name = last.Outputs[0], DataType = GlacierDataType.Float32 });
            }
        }

        return g;
    }

    private static byte[] EncodeTfFallbackTensor(TfTensorProto tp, GlacierDataType dt)
    {
        float[] floats = tp.ToFloatArray();
        if (dt == GlacierDataType.Int32)
        {
            byte[] b = new byte[floats.Length * 4];
            for (int i = 0; i < floats.Length; i++) BinaryPrimitives.WriteInt32LittleEndian(b.AsSpan(i * 4, 4), (int)floats[i]);
            return b;
        }
        if (dt == GlacierDataType.Int64)
        {
            byte[] b = new byte[floats.Length * 8];
            for (int i = 0; i < floats.Length; i++) BinaryPrimitives.WriteInt64LittleEndian(b.AsSpan(i * 8, 8), (long)floats[i]);
            return b;
        }
        byte[] fb = new byte[floats.Length * 4];
        for (int i = 0; i < floats.Length; i++) BinaryPrimitives.WriteSingleLittleEndian(fb.AsSpan(i * 4, 4), floats[i]);
        return fb;
    }

    private static GlacierTensor TransposeOhwiToOihw(GlacierTensor t)
    {
        int o = (int)t.Shape[0], h = (int)t.Shape[1], w = (int)t.Shape[2], i = (int)t.Shape[3];
        int elemSize = t.DataType.ElementSizeBytes();
        byte[] dst = new byte[t.RawData.Length];
        for (int oc = 0; oc < o; oc++)
        for (int kh = 0; kh < h; kh++)
        for (int kw = 0; kw < w; kw++)
        for (int ic = 0; ic < i; ic++)
        {
            int srcIdx = (((oc * h + kh) * w + kw) * i + ic) * elemSize;
            int dstIdx = (((oc * i + ic) * h + kh) * w + kw) * elemSize;
            t.RawData.AsSpan(srcIdx, elemSize).CopyTo(dst.AsSpan(dstIdx, elemSize));
        }
        return new GlacierTensor
        {
            Name = t.Name,
            DataType = t.DataType,
            Shape = [o, i, h, w],
            RawData = dst,
            QuantScales = t.QuantScales,
            QuantZeroPoints = t.QuantZeroPoints,
            QuantizedAxis = t.IsQuantized && t.QuantScales.Length > 1 ? 0 : t.QuantizedAxis
        };
    }

    private static GlacierTensor TransposeTfLiteDwWeightToOnnx(GlacierTensor t)
    {
        // TFLite DepthwiseConv2D weight: [1, kH, kW, C_out] -> ONNX [C_out, 1, kH, kW]
        int b = (int)t.Shape[0], h = (int)t.Shape[1], w = (int)t.Shape[2], c = (int)t.Shape[3];
        int elemSize = t.DataType.ElementSizeBytes();
        byte[] dst = new byte[t.RawData.Length];
        for (int bi = 0; bi < b; bi++)
        for (int kh = 0; kh < h; kh++)
        for (int kw = 0; kw < w; kw++)
        for (int oc = 0; oc < c; oc++)
        {
            int srcIdx = (((bi * h + kh) * w + kw) * c + oc) * elemSize;
            int dstIdx = ((oc * h + kh) * w + kw) * elemSize;
            t.RawData.AsSpan(srcIdx, elemSize).CopyTo(dst.AsSpan(dstIdx, elemSize));
        }
        return new GlacierTensor
        {
            Name = t.Name,
            DataType = t.DataType,
            Shape = [c, 1, h, w],
            RawData = dst,
            QuantScales = t.QuantScales,
            QuantZeroPoints = t.QuantZeroPoints,
            QuantizedAxis = t.IsQuantized && t.QuantScales.Length > 1 ? 0 : t.QuantizedAxis
        };
    }

    private static GlacierTensor TransposeHwioToOihw(GlacierTensor t)
    {
        int h = (int)t.Shape[0], w = (int)t.Shape[1], i = (int)t.Shape[2], o = (int)t.Shape[3];
        int elemSize = t.DataType.ElementSizeBytes();
        byte[] dst = new byte[t.RawData.Length];
        for (int kh = 0; kh < h; kh++)
        for (int kw = 0; kw < w; kw++)
        for (int ic = 0; ic < i; ic++)
        for (int oc = 0; oc < o; oc++)
        {
            int srcIdx = (((kh * w + kw) * i + ic) * o + oc) * elemSize;
            int dstIdx = (((oc * i + ic) * h + kh) * w + kw) * elemSize;
            t.RawData.AsSpan(srcIdx, elemSize).CopyTo(dst.AsSpan(dstIdx, elemSize));
        }
        return new GlacierTensor { Name = t.Name, DataType = t.DataType, Shape = [o, i, h, w], RawData = dst };
    }

    private static GlacierTensor TransposeTfDwHwioToOnnx(GlacierTensor t)
    {
        int h = (int)t.Shape[0], w = (int)t.Shape[1], i = (int)t.Shape[2], m = (int)t.Shape[3];
        int oc = i * m;
        int elemSize = t.DataType.ElementSizeBytes();
        byte[] dst = new byte[t.RawData.Length];
        for (int kh = 0; kh < h; kh++)
        for (int kw = 0; kw < w; kw++)
        for (int ic = 0; ic < i; ic++)
        for (int dm = 0; dm < m; dm++)
        {
            int o = ic * m + dm;
            int srcIdx = (((kh * w + kw) * i + ic) * m + dm) * elemSize;
            int dstIdx = ((o * h + kh) * w + kw) * elemSize;
            t.RawData.AsSpan(srcIdx, elemSize).CopyTo(dst.AsSpan(dstIdx, elemSize));
        }
        return new GlacierTensor { Name = t.Name, DataType = t.DataType, Shape = [oc, 1, h, w], RawData = dst };
    }

    private static GlacierValueInfo ConvertValueInfo(OnnxValueInfo vi)
    {
        var gvi = new GlacierValueInfo { Name = vi.Name };
        if (vi.Type is not null)
        {
            gvi.DataType = GlacierDataTypeExtensions.FromOnnx(vi.Type.ElemType);
            gvi.Shape = vi.Type.Shape.Select(static d => d.DimValue ?? -1L).ToArray();
        }
        return gvi;
    }

    private static GlacierAttribute ConvertOnnxAttr(OnnxAttribute a) => a.Type switch
    {
        OnnxAttributeType.Int => GlacierAttribute.Int(a.IntValue),
        OnnxAttributeType.Float => GlacierAttribute.Float(a.FloatValue),
        OnnxAttributeType.String => GlacierAttribute.String(a.StringAsUtf8),
        OnnxAttributeType.Ints => GlacierAttribute.Ints([.. a.Ints]),
        OnnxAttributeType.Floats => GlacierAttribute.Floats([.. a.Floats]),
        OnnxAttributeType.Strings => GlacierAttribute.Strings(a.Strings.Select(static b => System.Text.Encoding.UTF8.GetString(b)).ToArray()),
        OnnxAttributeType.Tensor when a.TensorValue is not null => GlacierAttribute.Tensor(new GlacierTensor
        {
            Name = a.TensorValue.Name,
            DataType = GlacierDataTypeExtensions.FromOnnx(a.TensorValue.DataType),
            Shape = [.. a.TensorValue.Dims],
            RawData = a.TensorValue.ToRawBytes()
        }),
        OnnxAttributeType.Graph when a.GraphValue is not null => GlacierAttribute.Graph(FromOnnx(new OnnxModel { Graph = a.GraphValue })),
        _ => GlacierAttribute.String(a.StringAsUtf8)
    };

    private static OnnxAttribute ToOnnxAttr(string name, GlacierAttribute a) => a.Kind switch
    {
        GlacierAttributeKind.Int => OnnxAttribute.Int(name, a.IntValue),
        GlacierAttributeKind.Float => OnnxAttribute.Float(name, a.FloatValue),
        GlacierAttributeKind.String => OnnxAttribute.String(name, a.StringValue),
        GlacierAttributeKind.Ints => OnnxAttribute.IntsList(name, a.IntsValue),
        GlacierAttributeKind.Floats => OnnxAttribute.FloatsList(name, a.FloatsValue),
        GlacierAttributeKind.Strings => OnnxAttribute.StringsList(name, a.StringsValue),
        _ => OnnxAttribute.String(name, a.StringValue)
    };

    private static GlacierOpType MapOnnxOp(string op) => op switch
    {
        "Identity" => GlacierOpType.Identity,
        "Constant" => GlacierOpType.Constant,
        "Dropout" => GlacierOpType.Dropout,
        "MatMul" => GlacierOpType.MatMul,
        "Gemm" => GlacierOpType.Gemm,
        "Conv" => GlacierOpType.Conv,
        "ConvTranspose" => GlacierOpType.ConvTranspose,
        "MaxPool" => GlacierOpType.MaxPool,
        "AveragePool" => GlacierOpType.AveragePool,
        "GlobalAveragePool" => GlacierOpType.GlobalAveragePool,
        "GlobalMaxPool" => GlacierOpType.GlobalMaxPool,
        "BatchNormalization" => GlacierOpType.BatchNormalization,
        "LayerNormalization" => GlacierOpType.LayerNormalization,
        "Add" => GlacierOpType.Add,
        "Sub" => GlacierOpType.Sub,
        "Mul" => GlacierOpType.Mul,
        "Div" => GlacierOpType.Div,
        "Neg" => GlacierOpType.Neg,
        "Abs" => GlacierOpType.Abs,
        "Sqrt" => GlacierOpType.Sqrt,
        "Exp" => GlacierOpType.Exp,
        "Log" => GlacierOpType.Log,
        "Pow" => GlacierOpType.Pow,
        "Max" => GlacierOpType.Maximum,
        "Min" => GlacierOpType.Minimum,
        "Relu" => GlacierOpType.Relu,
        "LeakyRelu" => GlacierOpType.LeakyRelu,
        "Gelu" => GlacierOpType.Gelu,
        "Sigmoid" => GlacierOpType.Sigmoid,
        "Tanh" => GlacierOpType.Tanh,
        "Silu" => GlacierOpType.Silu,
        "HardSwish" => GlacierOpType.HardSwish,
        "Softmax" => GlacierOpType.Softmax,
        "Reshape" => GlacierOpType.Reshape,
        "Transpose" => GlacierOpType.Transpose,
        "Concat" => GlacierOpType.Concat,
        "Split" => GlacierOpType.Split,
        "Gather" => GlacierOpType.Gather,
        "Slice" => GlacierOpType.Slice,
        "Pad" => GlacierOpType.Pad,
        "Flatten" => GlacierOpType.Flatten,
        "Squeeze" => GlacierOpType.Squeeze,
        "Unsqueeze" => GlacierOpType.Unsqueeze,
        "Cast" => GlacierOpType.Cast,
        "Clip" => GlacierOpType.Clip,
        "Shape" => GlacierOpType.Shape,
        "Expand" => GlacierOpType.Expand,
        "Erf" => GlacierOpType.Erf,
        "ReduceMean" => GlacierOpType.ReduceMean,
        "ReduceSum" => GlacierOpType.ReduceSum,
        "ReduceMax" => GlacierOpType.ReduceMax,
        "ArgMax" => GlacierOpType.ArgMax,
        "LSTM" => GlacierOpType.LSTM,
        "GRU" => GlacierOpType.GRU,
        "Resize" => GlacierOpType.Resize,
        "QuantizeLinear" => GlacierOpType.QuantizeLinear,
        "DequantizeLinear" => GlacierOpType.DequantizeLinear,
        "QLinearMatMul" => GlacierOpType.QLinearMatMul,
        "QLinearConv" => GlacierOpType.QLinearConv,
        "QLinearAdd" => GlacierOpType.QLinearAdd,
        "QLinearGlobalAveragePool" => GlacierOpType.QLinearGlobalAveragePool,
        "Attention" => GlacierOpType.Attention,
        "GroupQueryAttention" => GlacierOpType.GroupQueryAttention,
        "MultiHeadAttention" => GlacierOpType.MultiHeadAttention,
        "RotaryEmbedding" => GlacierOpType.RotaryEmbedding,
        "RMSNormalization" or "RMSNorm" or "SimplifiedLayerNormalization" or "SkipSimplifiedLayerNormalization" => GlacierOpType.RMSNormalization,
        "GroupNormalization" => GlacierOpType.GroupNormalization,
        "InstanceNormalization" => GlacierOpType.InstanceNormalization,
        "MatMulNBits" => GlacierOpType.MatMulNBits,
        "TopK" => GlacierOpType.TopK,
        "NonMaxSuppression" => GlacierOpType.NonMaxSuppression,
        "Where" => GlacierOpType.Where,
        "Equal" => GlacierOpType.Equal,
        "Greater" => GlacierOpType.Greater,
        "Less" => GlacierOpType.Less,
        "And" => GlacierOpType.And,
        "Or" => GlacierOpType.Or,
        "Not" => GlacierOpType.Not,
        "Range" => GlacierOpType.Range,
        "Tile" => GlacierOpType.Tile,
        "ConstantOfShape" => GlacierOpType.ConstantOfShape,
        "ScatterND" => GlacierOpType.ScatterND,
        "ScatterElements" => GlacierOpType.ScatterElements,
        "GatherND" => GlacierOpType.GatherND,
        "GatherElements" => GlacierOpType.GatherElements,
        "GridSample" => GlacierOpType.GridSample,
        "RoiAlign" => GlacierOpType.RoiAlign,
        "CumSum" => GlacierOpType.CumSum,
        "Trilu" => GlacierOpType.Trilu,
        "Einsum" => GlacierOpType.Einsum,
        _ => GlacierOpType.Custom
    };

    private static string ToOnnxOpName(GlacierOpType op) => op switch
    {
        GlacierOpType.DepthwiseConv => "Conv",
        GlacierOpType.Maximum => "Max",
        GlacierOpType.Minimum => "Min",
        GlacierOpType.Relu6 => "Clip",
        _ => op.ToString()
    };

    private static GlacierOpType MapTfOp(string op) => op switch
    {
        "Identity" or "StopGradient" => GlacierOpType.Identity,
        "MatMul" or "BatchMatMul" or "BatchMatMulV2" => GlacierOpType.MatMul,
        "BiasAdd" or "Add" or "AddV2" => GlacierOpType.Add,
        "Sub" => GlacierOpType.Sub,
        "Mul" => GlacierOpType.Mul,
        "RealDiv" or "Div" => GlacierOpType.Div,
        "Conv2D" => GlacierOpType.Conv,
        "DepthwiseConv2dNative" => GlacierOpType.DepthwiseConv,
        "Conv2DBackpropInput" => GlacierOpType.ConvTranspose,
        "MaxPool" => GlacierOpType.MaxPool,
        "AvgPool" => GlacierOpType.AveragePool,
        "FusedBatchNorm" or "FusedBatchNormV3" => GlacierOpType.BatchNormalization,
        "Relu" => GlacierOpType.Relu,
        "Relu6" => GlacierOpType.Relu6,
        "LeakyRelu" => GlacierOpType.LeakyRelu,
        "Sigmoid" => GlacierOpType.Sigmoid,
        "Tanh" => GlacierOpType.Tanh,
        "Gelu" => GlacierOpType.Gelu,
        "Softmax" => GlacierOpType.Softmax,
        "Reshape" => GlacierOpType.Reshape,
        "Transpose" => GlacierOpType.Transpose,
        "Concat" or "ConcatV2" => GlacierOpType.Concat,
        "Split" => GlacierOpType.Split,
        "Gather" or "GatherV2" => GlacierOpType.Gather,
        "Slice" => GlacierOpType.Slice,
        "Pad" or "PadV2" => GlacierOpType.Pad,
        "Squeeze" => GlacierOpType.Squeeze,
        "ExpandDims" => GlacierOpType.Unsqueeze,
        "Cast" => GlacierOpType.Cast,
        "ClipByValue" => GlacierOpType.Clip,
        "Mean" => GlacierOpType.ReduceMean,
        "Sum" => GlacierOpType.ReduceSum,
        "Max" => GlacierOpType.ReduceMax,
        "ArgMax" => GlacierOpType.ArgMax,
        "ResizeBilinear" or "ResizeNearestNeighbor" => GlacierOpType.Resize,
        "Shape" => GlacierOpType.Shape,
        "Sqrt" => GlacierOpType.Sqrt,
        "Exp" => GlacierOpType.Exp,
        "Log" => GlacierOpType.Log,
        "Neg" => GlacierOpType.Neg,
        "Abs" => GlacierOpType.Abs,
        _ => GlacierOpType.Custom
    };
}
