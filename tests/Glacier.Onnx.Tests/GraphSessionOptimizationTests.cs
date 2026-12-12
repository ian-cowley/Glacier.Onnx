using Glacier.Onnx.Ir;
using Glacier.Onnx.Runtime;
using Xunit;

namespace Glacier.Onnx.Tests;

public class GraphSessionOptimizationTests
{
    [Fact]
    public void ConstantFoldingPass_FoldsConstantSubgraph_And_PreservesRuntimeResult()
    {
        var g = new GlacierGraph { Name = "fold_test" };
        g.Inputs.Add(new GlacierValueInfo { Name = "x", DataType = GlacierDataType.Float32, Shape = [1, 2] });
        g.Outputs.Add(new GlacierValueInfo { Name = "y", DataType = GlacierDataType.Float32, Shape = [1, 2] });

        g.Initializers["c1"] = GlacierTensor.FromFloats("c1", [2f, 3f], 1, 2);
        g.Initializers["c2"] = GlacierTensor.FromFloats("c2", [4f, -1f], 1, 2);

        // Constant subgraph: c_sum = Add(c1, c2) -> [6, 2]; c_act = Relu(c_sum) -> [6, 2]
        var n0 = new GlacierNode { Name = "const_add", OpType = GlacierOpType.Add };
        n0.Inputs.AddRange(["c1", "c2"]);
        n0.Outputs.Add("c_sum");

        var n1 = new GlacierNode { Name = "const_relu", OpType = GlacierOpType.Relu };
        n1.Inputs.Add("c_sum");
        n1.Outputs.Add("c_act");

        var n2 = new GlacierNode { Name = "runtime_mul", OpType = GlacierOpType.Mul };
        n2.Inputs.AddRange(["x", "c_act"]);
        n2.Outputs.Add("y");

        // Intentional out-of-order nodes to also test topological sorting!
        g.Nodes.AddRange([n2, n1, n0]);

        var session = GraphSession.Compile(g, enableConstantFolding: true);
        Assert.Equal(2, session.FoldedNodeCount);
        Assert.Single(session.ExecutionOrder);
        Assert.Equal("runtime_mul", session.ExecutionOrder[0].Name);

        var result = session.Run(new Dictionary<string, RuntimeTensor>
        {
            ["x"] = RuntimeTensor.FromFloats([1.5f, -2.0f], 1, 2)
        });
        Assert.Equal([9.0f, -4.0f], result["y"].AsFloats());
    }

    [Fact]
    public void ShapeInference_And_BufferReuse_WorkOnDeepSequentialChain()
    {
        var g = new GlacierGraph { Name = "deep_chain" };
        g.Inputs.Add(new GlacierValueInfo { Name = "x", DataType = GlacierDataType.Float32, Shape = [1, 4] });
        g.Initializers["bias"] = GlacierTensor.FromFloats("bias", [1f, 1f, 1f, 1f], 1, 4);

        string cur = "x";
        for (int i = 0; i < 6; i++)
        {
            string next = $"h_{i}";
            var add = new GlacierNode { Name = $"add_{i}", OpType = GlacierOpType.Add };
            add.Inputs.AddRange([cur, "bias"]);
            add.Outputs.Add(next);
            g.Nodes.Add(add);

            string act = $"relu_{i}";
            var relu = new GlacierNode { Name = $"relu_{i}", OpType = GlacierOpType.Relu };
            relu.Inputs.Add(next);
            relu.Outputs.Add(act);
            g.Nodes.Add(relu);
            cur = act;
        }
        g.Outputs.Add(new GlacierValueInfo { Name = cur, DataType = GlacierDataType.Float32 });

        var session = GraphSession.Compile(g, enableConstantFolding: false);
        Assert.Equal(12, session.ExecutionOrder.Count);
        Assert.Equal([1L, 4L], session.InferredShapes[cur]);

        // 11 intermediate activations reuse just 2 buffer slots!
        Assert.True(session.TotalBufferSlots <= 2, $"Expected <= 2 buffer slots, got {session.TotalBufferSlots}");

        var outMap = session.Run(new Dictionary<string, RuntimeTensor>
        {
            ["x"] = RuntimeTensor.FromFloats([0f, 1f, 2f, 3f], 1, 4)
        });
        Assert.Equal([6f, 7f, 8f, 9f], outMap[cur].AsFloats());
        Assert.True(session.AllocatedPoolSlots <= 2);
    }

    [Fact]
    public void TopologicalSort_ThrowsOnCycle()
    {
        var g = new GlacierGraph();
        var n1 = new GlacierNode { Name = "n1", OpType = GlacierOpType.Relu };
        n1.Inputs.Add("b"); n1.Outputs.Add("a");
        var n2 = new GlacierNode { Name = "n2", OpType = GlacierOpType.Relu };
        n2.Inputs.Add("a"); n2.Outputs.Add("b");
        g.Nodes.AddRange([n1, n2]);

        Assert.Throws<InvalidOperationException>(() => BufferPlanner.TopologicalSort(g));
    }

    private sealed class MockCustomBackend : IGraphBackend
    {
        public int InterceptedCount { get; private set; }
        public string Name => "MockAccelerator";
        public bool CanExecute(GlacierNode node) => node.OpType == GlacierOpType.Relu;
        public bool TryExecute(GlacierNode node, IReadOnlyList<RuntimeTensor?> inputs, RuntimeTensor?[] outputs, GraphExecutionContext context)
        {
            InterceptedCount++;
            float[] src = inputs[0]!.AsFloats();
            var res = new RuntimeTensor(GlacierDataType.Float32, inputs[0]!.Shape);
            for (int i = 0; i < src.Length; i++) res.FloatData[i] = MathF.Max(0f, src[i]) + 100f;
            outputs[0] = res;
            return true;
        }
    }

    [Fact]
    public void IGraphBackend_InterceptsEligibleNodes()
    {
        var g = new GlacierGraph();
        g.Inputs.Add(new GlacierValueInfo { Name = "x", DataType = GlacierDataType.Float32, Shape = [2] });
        g.Outputs.Add(new GlacierValueInfo { Name = "y", DataType = GlacierDataType.Float32, Shape = [2] });
        var n = new GlacierNode { Name = "r", OpType = GlacierOpType.Relu };
        n.Inputs.Add("x"); n.Outputs.Add("y");
        g.Nodes.Add(n);

        var backend = new MockCustomBackend();
        var session = GraphSession.Compile(g, backend);
        var outMap = session.Run(new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats([-5f, 3f], 2) });

        Assert.Equal(1, backend.InterceptedCount);
        Assert.Equal([100f, 103f], outMap["y"].AsFloats());
    }
}
