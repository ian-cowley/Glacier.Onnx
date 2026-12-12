using System.Diagnostics;
using Glacier.Onnx.Ir;
using Glacier.Onnx.Onnx;
using Glacier.Onnx.Runtime;

namespace Glacier.Onnx.Cli;

public static class Program
{
    public static int Main(string[] args) => Run(args, Console.Out, Console.Error);

    public static int Run(string[] args, TextWriter? stdout = null, TextWriter? stderr = null)
    {
        stdout ??= Console.Out;
        stderr ??= Console.Error;

        if (args.Length == 0 || args[0] is "-h" or "--help" or "help")
        {
            PrintUsage(stdout);
            return 0;
        }

        if (args[0] is "-v" or "--version" or "version")
        {
            stdout.WriteLine("glacier-convert 1.0.0 (Glacier.Onnx Native AOT)");
            return 0;
        }

        string cmd = args[0].ToLowerInvariant();
        try
        {
            return cmd switch
            {
                "convert" => HandleConvert(args.AsSpan(1), stdout, stderr),
                "inspect" => HandleInspect(args.AsSpan(1), stdout, stderr),
                "validate" => HandleValidate(args.AsSpan(1), stdout, stderr),
                "bench" => HandleBench(args.AsSpan(1), stdout, stderr),
                _ => UnknownCommand(cmd, stderr)
            };
        }
        catch (Exception ex)
        {
            stderr.WriteLine($"[glacier-convert] Error: {ex.Message}");
            return 1;
        }
    }

    private static int UnknownCommand(string cmd, TextWriter stderr)
    {
        stderr.WriteLine($"Unknown command '{cmd}'. Run 'glacier-convert --help' for usage.");
        return 2;
    }

    private static void PrintUsage(TextWriter stdout)
    {
        stdout.WriteLine("glacier-convert — Glacier.Onnx Universal Model Converter & Runtime CLI");
        stdout.WriteLine();
        stdout.WriteLine("Usage:");
        stdout.WriteLine("  glacier-convert convert <input> --output <path> [--format safetensors|onnx|glacier]");
        stdout.WriteLine("  glacier-convert inspect <input>");
        stdout.WriteLine("  glacier-convert validate <input>");
        stdout.WriteLine("  glacier-convert bench <input> [--runs <n>]");
        stdout.WriteLine("  glacier-convert --version | --help");
        stdout.WriteLine();
        stdout.WriteLine("Supported inputs: .onnx, .tflite, .pb (TF GraphDef/SavedModel), .keras, .glacier.json");
    }

    private static int HandleConvert(ReadOnlySpan<string> args, TextWriter stdout, TextWriter stderr)
    {
        if (args.Length < 1)
        {
            stderr.WriteLine("Missing <input> path for convert.");
            return 2;
        }

        string inputPath = args[0];
        string? outputPath = null;
        string? format = null;

        for (int i = 1; i < args.Length; i++)
        {
            if ((args[i] == "--output" || args[i] == "-o") && i + 1 < args.Length)
            {
                outputPath = args[++i];
            }
            else if ((args[i] == "--format" || args[i] == "-f") && i + 1 < args.Length)
            {
                format = args[++i].ToLowerInvariant();
            }
        }

        if (string.IsNullOrEmpty(outputPath))
        {
            outputPath = Path.Combine(
                Path.GetDirectoryName(inputPath) ?? ".",
                Path.GetFileNameWithoutExtension(inputPath) + ".glacier");
        }

        format ??= outputPath.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase) ? "onnx" : "safetensors";

        var graph = ModelConverter.LoadAuto(inputPath);

        if (format == "onnx")
        {
            var onnxModel = ModelConverter.ToOnnx(graph);
            OnnxWriter.WriteFile(onnxModel, outputPath);
            stdout.WriteLine($"Converted '{inputPath}' ({graph.SourceFormat}) -> ONNX '{outputPath}' ({graph.Nodes.Count} nodes, {graph.TotalParameterCount()} params).");
        }
        else if (format is "safetensors" or "glacier")
        {
            var (stPath, manifestPath) = ModelConverter.ExportSafetensorsPackage(graph, outputPath);
            stdout.WriteLine($"Converted '{inputPath}' ({graph.SourceFormat}) -> Safetensors '{stPath}' + Manifest '{manifestPath}' ({graph.Nodes.Count} nodes, {graph.Initializers.Count} tensors, {graph.TotalParameterCount()} params).");
        }
        else
        {
            stderr.WriteLine($"Unsupported output format '{format}'. Expected 'safetensors', 'glacier', or 'onnx'.");
            return 2;
        }

        return 0;
    }

    private static int HandleInspect(ReadOnlySpan<string> args, TextWriter stdout, TextWriter stderr)
    {
        if (args.Length < 1)
        {
            stderr.WriteLine("Missing <input> path for inspect.");
            return 2;
        }

        var graph = ModelConverter.LoadAuto(args[0]);
        stdout.WriteLine($"Model: {graph.Name} (source: {graph.SourceFormat})");
        stdout.WriteLine($"Inputs ({graph.Inputs.Count}):");
        foreach (var inp in graph.Inputs)
        {
            stdout.WriteLine($"  - {inp.Name}: {inp.DataType} [{string.Join(", ", inp.Shape)}]");
        }
        stdout.WriteLine($"Outputs ({graph.Outputs.Count}):");
        foreach (var outp in graph.Outputs)
        {
            stdout.WriteLine($"  - {outp.Name}: {outp.DataType} [{string.Join(", ", outp.Shape)}]");
        }
        stdout.WriteLine($"Initializers: {graph.Initializers.Count} ({graph.TotalParameterCount()} parameters)");
        stdout.WriteLine($"Nodes: {graph.Nodes.Count}");
        foreach (var grp in graph.Nodes.GroupBy(static n => n.OpType).OrderByDescending(static g => g.Count()))
        {
            stdout.WriteLine($"  - {grp.Key}: {grp.Count()}");
        }
        int quantCount = graph.Initializers.Values.Count(static t => t.IsQuantized);
        if (quantCount > 0)
        {
            stdout.WriteLine($"Quantized initializers: {quantCount}");
        }
        return 0;
    }

    private static int HandleValidate(ReadOnlySpan<string> args, TextWriter stdout, TextWriter stderr)
    {
        if (args.Length < 1)
        {
            stderr.WriteLine("Missing <input> path for validate.");
            return 2;
        }

        var graph = ModelConverter.LoadAuto(args[0]);
        var session = GraphSession.Compile(graph);
        stdout.WriteLine($"[VALID] '{args[0]}' compiled successfully: {session.ExecutionOrder.Count} runtime ops, {session.FoldedNodeCount} folded ops, {session.TotalBufferSlots} buffer slots (peak live {session.PeakLiveBuffers}).");
        return 0;
    }

    private static int HandleBench(ReadOnlySpan<string> args, TextWriter stdout, TextWriter stderr)
    {
        if (args.Length < 1)
        {
            stderr.WriteLine("Missing <input> path for bench.");
            return 2;
        }

        int runs = 10;
        for (int i = 1; i < args.Length; i++)
        {
            if (args[i] == "--runs" && i + 1 < args.Length && int.TryParse(args[++i], out int parsed))
            {
                runs = Math.Max(1, parsed);
            }
        }

        var graph = ModelConverter.LoadAuto(args[0]);
        var session = GraphSession.Compile(graph);
        var feed = new Dictionary<string, RuntimeTensor>(StringComparer.Ordinal);
        foreach (var inp in graph.Inputs)
        {
            long[] shape = inp.Shape.Length > 0
                ? inp.Shape.Select(static d => d <= 0 ? 1L : d).ToArray()
                : [1];
            feed[inp.Name] = new RuntimeTensor(inp.DataType == GlacierDataType.Unknown ? GlacierDataType.Float32 : inp.DataType, shape);
        }

        // Warmup
        _ = session.Run(feed);
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < runs; i++)
        {
            _ = session.Run(feed);
        }
        sw.Stop();
        double avgMs = sw.Elapsed.TotalMilliseconds / runs;
        stdout.WriteLine($"Benchmarked '{args[0]}' over {runs} runs: avg {avgMs:F3} ms/run.");
        return 0;
    }
}
