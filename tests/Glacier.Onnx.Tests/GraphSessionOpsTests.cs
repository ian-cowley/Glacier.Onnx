using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime;
using Xunit;

namespace Glacier.Onnx.Tests;

public class GraphSessionOpsTests
{
    private static RuntimeTensor EvalSingle(GlacierOpType op, Dictionary<string, RuntimeTensor> feed, string[] inputs, Action<GlacierNode>? configure = null)
    {
        var g = new GlacierGraph { Name = op.ToString() };
        foreach (var kvp in feed)
        {
            g.Inputs.Add(new GlacierValueInfo { Name = kvp.Key, DataType = kvp.Value.DataType, Shape = kvp.Value.Shape });
        }
        var node = new GlacierNode { Name = "n0", OpType = op };
        node.Inputs.AddRange(inputs);
        node.Outputs.Add("out");
        configure?.Invoke(node);
        g.Nodes.Add(node);
        g.Outputs.Add(new GlacierValueInfo { Name = "out", DataType = GlacierDataType.Float32 });

        var session = GraphSession.Compile(g, enableConstantFolding: false);
        return session.Run(feed)["out"];
    }

    [Fact]
    public void ArithmeticAndBroadcastOps_MatchGroundTruth()
    {
        var a = RuntimeTensor.FromFloats([1f, 2f, 3f, 4f], 2, 2);
        var b = RuntimeTensor.FromFloats([10f, 20f], 1, 2);

        Assert.Equal([11f, 22f, 13f, 24f], EvalSingle(GlacierOpType.Add, new() { ["a"] = a, ["b"] = b }, ["a", "b"]).AsFloats());
        Assert.Equal([-9f, -18f, -7f, -16f], EvalSingle(GlacierOpType.Sub, new() { ["a"] = a, ["b"] = b }, ["a", "b"]).AsFloats());
        Assert.Equal([10f, 40f, 30f, 80f], EvalSingle(GlacierOpType.Mul, new() { ["a"] = a, ["b"] = b }, ["a", "b"]).AsFloats());
        Assert.Equal([0.1f, 0.1f, 0.3f, 0.2f], EvalSingle(GlacierOpType.Div, new() { ["a"] = a, ["b"] = b }, ["a", "b"]).AsFloats());
    }

    [Fact]
    public void ActivationOps_MatchGroundTruth()
    {
        var x = RuntimeTensor.FromFloats([-2f, -0.5f, 0f, 1f, 2f, 8f], 2, 3);
        var feed = new Dictionary<string, RuntimeTensor> { ["x"] = x };

        Assert.Equal([0f, 0f, 0f, 1f, 2f, 8f], EvalSingle(GlacierOpType.Relu, feed, ["x"]).AsFloats());
        Assert.Equal([-0.4f, -0.1f, 0f, 1f, 2f, 8f], EvalSingle(GlacierOpType.LeakyRelu, feed, ["x"], n => n.Attributes["alpha"] = GlacierAttribute.Float(0.2f)).AsFloats());
        Assert.Equal([-1f, -0.5f, 0f, 1f, 2f, 3f], EvalSingle(GlacierOpType.Clip, feed, ["x"], n =>
        {
            n.Attributes["min"] = GlacierAttribute.Float(-1f);
            n.Attributes["max"] = GlacierAttribute.Float(3f);
        }).AsFloats());

        float[] sig = EvalSingle(GlacierOpType.Sigmoid, feed, ["x"]).AsFloats();
        Assert.InRange(MathF.Abs(sig[2] - 0.5f), 0f, 1e-6f);

        float[] tanh = EvalSingle(GlacierOpType.Tanh, feed, ["x"]).AsFloats();
        Assert.InRange(MathF.Abs(tanh[3] - MathF.Tanh(1f)), 0f, 1e-6f);

        float[] silu = EvalSingle(GlacierOpType.Silu, feed, ["x"]).AsFloats();
        Assert.InRange(MathF.Abs(silu[3] - (1f / (1f + MathF.Exp(-1f)))), 0f, 1e-6f);

        float[] gelu = EvalSingle(GlacierOpType.Gelu, feed, ["x"]).AsFloats();
        // GELU(1.0) ~= 0.8413447
        Assert.InRange(MathF.Abs(gelu[3] - 0.8413447f), 0f, 1e-4f);

        float[] sm = EvalSingle(GlacierOpType.Softmax, feed, ["x"], n => n.Attributes["axis"] = GlacierAttribute.Int(-1)).AsFloats();
        Assert.InRange(MathF.Abs((sm[0] + sm[1] + sm[2]) - 1f), 0f, 1e-5f);
        Assert.InRange(MathF.Abs((sm[3] + sm[4] + sm[5]) - 1f), 0f, 1e-5f);
    }

    [Fact]
    public void Conv_DepthwiseConv_ConvTranspose_Pooling_MatchGroundTruth()
    {
        // Conv: N=1, C=1, H=3, W=3, K=2x2
        var x = RuntimeTensor.FromFloats([1, 2, 3, 4, 5, 6, 7, 8, 9], 1, 1, 3, 3);
        var w = RuntimeTensor.FromFloats([1, 0, 0, 1], 1, 1, 2, 2);
        var b = RuntimeTensor.FromFloats([10], 1);
        var convOut = EvalSingle(GlacierOpType.Conv, new() { ["x"] = x, ["w"] = w, ["b"] = b }, ["x", "w", "b"]);
        Assert.Equal([1, 1, 2, 2], convOut.Shape);
        // top-left: 1+5+10=16, top-right: 2+6+10=18, bot-left: 4+8+10=22, bot-right: 5+9+10=24
        Assert.Equal([16f, 18f, 22f, 24f], convOut.AsFloats());

        // DepthwiseConv: C=2, group=2, 1x2x2x2
        var xDw = RuntimeTensor.FromFloats([1, 2, 3, 4, 10, 20, 30, 40], 1, 2, 2, 2);
        var wDw = RuntimeTensor.FromFloats([2, 0, 0, 2, 1, 1, 1, 1], 2, 1, 2, 2);
        var dwOut = EvalSingle(GlacierOpType.DepthwiseConv, new() { ["x"] = xDw, ["w"] = wDw }, ["x", "w"], n => n.Attributes["group"] = GlacierAttribute.Int(2));
        Assert.Equal([1, 2, 1, 1], dwOut.Shape);
        Assert.Equal([10f, 100f], dwOut.AsFloats());

        // ConvTranspose: 1x1x2x2 with 1x1x2x2 kernel, stride 2 -> 1x1x4x4
        var xCt = RuntimeTensor.FromFloats([1, 2, 3, 4], 1, 1, 2, 2);
        var wCt = RuntimeTensor.FromFloats([1, 2, 3, 4], 1, 1, 2, 2);
        var ctOut = EvalSingle(GlacierOpType.ConvTranspose, new() { ["x"] = xCt, ["w"] = wCt }, ["x", "w"], n => n.Attributes["strides"] = GlacierAttribute.Ints(2, 2));
        Assert.Equal([1, 1, 4, 4], ctOut.Shape);
        Assert.Equal([1f, 2f, 2f, 4f, 3f, 4f, 6f, 8f, 3f, 6f, 4f, 8f, 9f, 12f, 12f, 16f], ctOut.AsFloats());

        // MaxPool, AveragePool, GlobalAveragePool
        var maxP = EvalSingle(GlacierOpType.MaxPool, new() { ["x"] = x }, ["x"], n => n.Attributes["kernel_shape"] = GlacierAttribute.Ints(2, 2));
        Assert.Equal([5f, 6f, 8f, 9f], maxP.AsFloats());

        var avgP = EvalSingle(GlacierOpType.AveragePool, new() { ["x"] = x }, ["x"], n => n.Attributes["kernel_shape"] = GlacierAttribute.Ints(2, 2));
        Assert.Equal([3f, 4f, 6f, 7f], avgP.AsFloats());

        var gap = EvalSingle(GlacierOpType.GlobalAveragePool, new() { ["x"] = x }, ["x"]);
        Assert.Equal([1, 1, 1, 1], gap.Shape);
        Assert.Equal([5f], gap.AsFloats());
    }

    [Fact]
    public void BatchNorm_And_LayerNorm_MatchGroundTruth()
    {
        var x = RuntimeTensor.FromFloats([1f, 3f, 2f, 4f], 1, 2, 1, 2);
        var scale = RuntimeTensor.FromFloats([2f, 0.5f], 2);
        var bias = RuntimeTensor.FromFloats([1f, -1f], 2);
        var mean = RuntimeTensor.FromFloats([2f, 3f], 2);
        var variance = RuntimeTensor.FromFloats([1f, 1f], 2);

        var bn = EvalSingle(GlacierOpType.BatchNormalization,
            new() { ["x"] = x, ["s"] = scale, ["b"] = bias, ["m"] = mean, ["v"] = variance },
            ["x", "s", "b", "m", "v"],
            n => n.Attributes["epsilon"] = GlacierAttribute.Float(0f));
        // ch0: (1-2)*2+1=-1, (3-2)*2+1=3; ch1: (2-3)*0.5-1=-1.5, (4-3)*0.5-1=-0.5
        Assert.Equal([-1f, 3f, -1.5f, -0.5f], bn.AsFloats());

        var xLn = RuntimeTensor.FromFloats([1f, 3f, 2f, 4f], 2, 2);
        var gLn = RuntimeTensor.FromFloats([1f, 1f], 2);
        var bLn = RuntimeTensor.FromFloats([0f, 0f], 2);
        var ln = EvalSingle(GlacierOpType.LayerNormalization,
            new() { ["x"] = xLn, ["g"] = gLn, ["b"] = bLn },
            ["x", "g", "b"],
            n =>
            {
                n.Attributes["axis"] = GlacierAttribute.Int(-1);
                n.Attributes["epsilon"] = GlacierAttribute.Float(1e-6f);
            });
        Assert.InRange(MathF.Abs(ln.FloatData[0] - (-1f)), 0f, 1e-4f);
        Assert.InRange(MathF.Abs(ln.FloatData[1] - 1f), 0f, 1e-4f);
    }

    [Fact]
    public void TensorManipulationAndReductionOps_MatchGroundTruth()
    {
        var x = RuntimeTensor.FromFloats([1, 2, 3, 4, 5, 6], 2, 3);

        var rs = EvalSingle(GlacierOpType.Reshape, new() { ["x"] = x, ["s"] = RuntimeTensor.FromInt64s([3, -1], 2) }, ["x", "s"]);
        Assert.Equal([3, 2], rs.Shape);

        var tr = EvalSingle(GlacierOpType.Transpose, new() { ["x"] = x }, ["x"], n => n.Attributes["perm"] = GlacierAttribute.Ints(1, 0));
        Assert.Equal([3, 2], tr.Shape);
        Assert.Equal([1f, 4f, 2f, 5f, 3f, 6f], tr.AsFloats());

        var cat = EvalSingle(GlacierOpType.Concat, new() { ["a"] = x, ["b"] = x }, ["a", "b"], n => n.Attributes["axis"] = GlacierAttribute.Int(0));
        Assert.Equal([4, 3], cat.Shape);

        // Split into 2 parts along axis 0
        var splitG = new GlacierGraph();
        splitG.Inputs.Add(new GlacierValueInfo { Name = "x", DataType = GlacierDataType.Float32, Shape = [2, 3] });
        var spNode = new GlacierNode { Name = "sp", OpType = GlacierOpType.Split };
        spNode.Inputs.Add("x");
        spNode.Outputs.AddRange(["o0", "o1"]);
        spNode.Attributes["axis"] = GlacierAttribute.Int(0);
        splitG.Nodes.Add(spNode);
        splitG.Outputs.AddRange([new GlacierValueInfo { Name = "o0" }, new GlacierValueInfo { Name = "o1" }]);
        var spOut = GraphSession.Compile(splitG, enableConstantFolding: false).Run(new Dictionary<string, RuntimeTensor> { ["x"] = x });
        Assert.Equal([1f, 2f, 3f], spOut["o0"].AsFloats());
        Assert.Equal([4f, 5f, 6f], spOut["o1"].AsFloats());

        var gather = EvalSingle(GlacierOpType.Gather, new() { ["x"] = x, ["idx"] = RuntimeTensor.FromInt64s([2, 0], 2) }, ["x", "idx"], n => n.Attributes["axis"] = GlacierAttribute.Int(1));
        Assert.Equal([2, 2], gather.Shape);
        Assert.Equal([3f, 1f, 6f, 4f], gather.AsFloats());

        var slice = EvalSingle(GlacierOpType.Slice, new()
        {
            ["x"] = x,
            ["st"] = RuntimeTensor.FromInt64s([0, 1], 2),
            ["en"] = RuntimeTensor.FromInt64s([2, 3], 2)
        }, ["x", "st", "en"]);
        Assert.Equal([2, 2], slice.Shape);
        Assert.Equal([2f, 3f, 5f, 6f], slice.AsFloats());

        var pad = EvalSingle(GlacierOpType.Pad, new()
        {
            ["x"] = x,
            ["p"] = RuntimeTensor.FromInt64s([0, 1, 0, 1], 4),
            ["v"] = RuntimeTensor.FromFloats([9f], 1)
        }, ["x", "p", "v"]);
        Assert.Equal([2, 5], pad.Shape);
        Assert.Equal([9f, 1f, 2f, 3f, 9f, 9f, 4f, 5f, 6f, 9f], pad.AsFloats());

        var flat = EvalSingle(GlacierOpType.Flatten, new() { ["x"] = RuntimeTensor.FromFloats([1, 2, 3, 4], 1, 2, 2) }, ["x"], n => n.Attributes["axis"] = GlacierAttribute.Int(1));
        Assert.Equal([1, 4], flat.Shape);

        var unsq = EvalSingle(GlacierOpType.Unsqueeze, new() { ["x"] = x, ["ax"] = RuntimeTensor.FromInt64s([0, 3], 2) }, ["x", "ax"]);
        Assert.Equal([1, 2, 3, 1], unsq.Shape);
        var sq = EvalSingle(GlacierOpType.Squeeze, new() { ["x"] = unsq, ["ax"] = RuntimeTensor.FromInt64s([0, 3], 2) }, ["x", "ax"]);
        Assert.Equal([2, 3], sq.Shape);

        var cast = EvalSingle(GlacierOpType.Cast, new() { ["x"] = RuntimeTensor.FromFloats([1.9f, -2.1f], 2) }, ["x"], n => n.Attributes["to"] = GlacierAttribute.Int((long)Onnx.OnnxDataType.Int64));
        Assert.Equal(GlacierDataType.Int64, cast.DataType);
        Assert.Equal([1L, -2L], cast.Int64Data);

        var rSum = EvalSingle(GlacierOpType.ReduceSum, new() { ["x"] = x }, ["x"], n =>
        {
            n.Attributes["axes"] = GlacierAttribute.Ints(1);
            n.Attributes["keepdims"] = GlacierAttribute.Int(0);
        });
        Assert.Equal([6f, 15f], rSum.AsFloats());

        var rMean = EvalSingle(GlacierOpType.ReduceMean, new() { ["x"] = x }, ["x"], n =>
        {
            n.Attributes["axes"] = GlacierAttribute.Ints(1);
            n.Attributes["keepdims"] = GlacierAttribute.Int(1);
        });
        Assert.Equal([2, 1], rMean.Shape);
        Assert.Equal([2f, 5f], rMean.AsFloats());
    }

    [Fact]
    public void Lstm_Gru_And_Resize_MatchAnalyticalGroundTruth()
    {
        // LSTM: seq=2, batch=1, input=1, hidden=1, zero biases, W=[i,o,f,c]=[1,1,0,1], R=0
        // At t=0, x=1: i=sig(1), o=sig(1), f=sig(0)=0.5, c_tilde=tanh(1)
        // C_0 = i * c_tilde, H_0 = o * tanh(C_0)
        var x = RuntimeTensor.FromFloats([1f, 2f], 2, 1, 1);
        var w = RuntimeTensor.FromFloats([1f, 1f, 0f, 1f], 1, 4, 1);
        var r = RuntimeTensor.FromFloats([0f, 0f, 0f, 0f], 1, 4, 1);
        var lstmOut = EvalSingle(GlacierOpType.LSTM, new() { ["x"] = x, ["w"] = w, ["r"] = r }, ["x", "w", "r"],
            n => n.Attributes["hidden_size"] = GlacierAttribute.Int(1));

        float sig1 = 1f / (1f + MathF.Exp(-1f));
        float c0 = sig1 * MathF.Tanh(1f);
        float h0 = sig1 * MathF.Tanh(c0);
        Assert.Equal([2, 1, 1, 1], lstmOut.Shape);
        Assert.InRange(MathF.Abs(lstmOut.FloatData[0] - h0), 0f, 1e-5f);

        // GRU: seq=1, batch=1, input=1, hidden=1, W=[z,r,h]=[0,0,1], R=0 -> z=0.5, h_tilde=tanh(1), H_0=0.5*tanh(1)
        var xGru = RuntimeTensor.FromFloats([1f], 1, 1, 1);
        var wGru = RuntimeTensor.FromFloats([0f, 0f, 1f], 1, 3, 1);
        var rGru = RuntimeTensor.FromFloats([0f, 0f, 0f], 1, 3, 1);
        var gruOut = EvalSingle(GlacierOpType.GRU, new() { ["x"] = xGru, ["w"] = wGru, ["r"] = rGru }, ["x", "w", "r"],
            n => n.Attributes["hidden_size"] = GlacierAttribute.Int(1));
        Assert.InRange(MathF.Abs(gruOut.FloatData[0] - 0.5f * MathF.Tanh(1f)), 0f, 1e-5f);

        // Resize bilinear 1x1x2x2 -> 1x1x4x4 with align_corners
        var img = RuntimeTensor.FromFloats([0f, 3f, 3f, 6f], 1, 1, 2, 2);
        var sizes = RuntimeTensor.FromInt64s([1, 1, 4, 4], 4);
        var resized = EvalSingle(GlacierOpType.Resize, new() { ["x"] = img, ["roi"] = RuntimeTensor.FromFloats([]), ["sc"] = RuntimeTensor.FromFloats([]), ["sz"] = sizes },
            ["x", "", "", "sz"],
            n =>
            {
                n.Attributes["mode"] = GlacierAttribute.String("linear");
                n.Attributes["coordinate_transformation_mode"] = GlacierAttribute.String("align_corners");
            });
        Assert.Equal([1, 1, 4, 4], resized.Shape);
        Assert.InRange(MathF.Abs(resized.FloatData[0] - 0f), 0f, 1e-5f);
        Assert.InRange(MathF.Abs(resized.FloatData[3] - 3f), 0f, 1e-5f);
        Assert.InRange(MathF.Abs(resized.FloatData[15] - 6f), 0f, 1e-5f);
    }
}
