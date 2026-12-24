using System.Runtime.InteropServices;
using Glacier.Onnx.Gpu;
using Glacier.Onnx.Ir;
using Glacier.Onnx.Onnx;
using Glacier.Onnx.Runtime;
using Glacier.Onnx.Runtime.Operators;
using Xunit;

namespace Glacier.Onnx.Tests;

public sealed class V2DeepUnitAndBoundaryTests
{
    [Fact]
    public void Attention_And_GroupQueryAttention_WithKvCache_AndSoftcap_MatchNaiveReference()
    {
        // Multi-step decode with GroupQueryAttention: 4 Q heads, 2 KV heads, past_seq=2 + new_seq=2 => total_kv=4
        const int batch = 1;
        const int qHeads = 4;
        const int kvHeads = 2;
        const int pastSeq = 2;
        const int newSeq = 2;
        const int totalKv = pastSeq + newSeq;
        const int headDim = 6;
        const float softcap = 20.0f;

        float[] qArr = Enumerable.Range(0, batch * qHeads * newSeq * headDim).Select(i => MathF.Sin(i * 0.29f) * 0.8f).ToArray();
        float[] kNewArr = Enumerable.Range(0, batch * kvHeads * newSeq * headDim).Select(i => MathF.Cos(i * 0.31f) * 0.7f).ToArray();
        float[] vNewArr = Enumerable.Range(0, batch * kvHeads * newSeq * headDim).Select(i => ((i % 9) - 4) * 0.2f).ToArray();
        float[] pastKArr = Enumerable.Range(0, batch * kvHeads * pastSeq * headDim).Select(i => MathF.Sin(i * 0.17f + 0.5f)).ToArray();
        float[] pastVArr = Enumerable.Range(0, batch * kvHeads * pastSeq * headDim).Select(i => ((i % 7) - 3) * 0.15f).ToArray();
        float[] maskArr = Enumerable.Range(0, newSeq * totalKv).Select(i => ((i % 5) - 2) * 0.1f).ToArray();

        // 1. Verify Opset 23 Attention with mask + KV-cache + softcap
        var attnGraph = new GlacierGraph { Name = "opset23_attention_kv" };
        attnGraph.Inputs.Add(new GlacierValueInfo { Name = "q", DataType = GlacierDataType.Float32, Shape = [batch, qHeads, newSeq, headDim] });
        attnGraph.Inputs.Add(new GlacierValueInfo { Name = "k", DataType = GlacierDataType.Float32, Shape = [batch, kvHeads, newSeq, headDim] });
        attnGraph.Inputs.Add(new GlacierValueInfo { Name = "v", DataType = GlacierDataType.Float32, Shape = [batch, kvHeads, newSeq, headDim] });
        attnGraph.Inputs.Add(new GlacierValueInfo { Name = "mask", DataType = GlacierDataType.Float32, Shape = [newSeq, totalKv] });
        attnGraph.Inputs.Add(new GlacierValueInfo { Name = "pk", DataType = GlacierDataType.Float32, Shape = [batch, kvHeads, pastSeq, headDim] });
        attnGraph.Inputs.Add(new GlacierValueInfo { Name = "pv", DataType = GlacierDataType.Float32, Shape = [batch, kvHeads, pastSeq, headDim] });

        var attnNode = new GlacierNode { Name = "attn", OpType = GlacierOpType.Attention };
        attnNode.Inputs.AddRange(["q", "k", "v", "mask", "pk", "pv"]);
        attnNode.Outputs.AddRange(["out", "present_k", "present_v"]);
        attnNode.Attributes["is_causal"] = GlacierAttribute.Int(1);
        attnNode.Attributes["softcap"] = GlacierAttribute.Float(softcap);
        attnGraph.Nodes.Add(attnNode);
        attnGraph.Outputs.Add(new GlacierValueInfo { Name = "out", DataType = GlacierDataType.Float32, Shape = [batch, qHeads, newSeq, headDim] });
        attnGraph.Outputs.Add(new GlacierValueInfo { Name = "present_k", DataType = GlacierDataType.Float32, Shape = [batch, kvHeads, totalKv, headDim] });
        attnGraph.Outputs.Add(new GlacierValueInfo { Name = "present_v", DataType = GlacierDataType.Float32, Shape = [batch, kvHeads, totalKv, headDim] });

        using var attnSession = GraphSession.Compile(attnGraph);
        var attnOut = attnSession.Run(new Dictionary<string, RuntimeTensor>
        {
            ["q"] = RuntimeTensor.FromFloats(qArr, batch, qHeads, newSeq, headDim),
            ["k"] = RuntimeTensor.FromFloats(kNewArr, batch, kvHeads, newSeq, headDim),
            ["v"] = RuntimeTensor.FromFloats(vNewArr, batch, kvHeads, newSeq, headDim),
            ["mask"] = RuntimeTensor.FromFloats(maskArr, newSeq, totalKv),
            ["pk"] = RuntimeTensor.FromFloats(pastKArr, batch, kvHeads, pastSeq, headDim),
            ["pv"] = RuntimeTensor.FromFloats(pastVArr, batch, kvHeads, pastSeq, headDim)
        });

        float[] refOut = ReferenceAttention(
            qArr, kNewArr, vNewArr, pastKArr, pastVArr, maskArr,
            batch, qHeads, kvHeads, newSeq, pastSeq, headDim, isCausal: true, softcap);

        float[] actual = attnOut["out"].AsFloats();
        Assert.Equal(refOut.Length, actual.Length);
        for (int i = 0; i < refOut.Length; i++)
        {
            Assert.True(MathF.Abs(refOut[i] - actual[i]) <= 1e-5f, $"Attention mismatch at {i}: expected {refOut[i]}, got {actual[i]}");
        }

        // Verify present K/V cache concatenation order
        float[] presentK = attnOut["present_k"].AsFloats();
        for (int h = 0; h < kvHeads; h++)
        {
            int headBase = h * totalKv * headDim;
            for (int d = 0; d < pastSeq * headDim; d++)
            {
                Assert.Equal(pastKArr[h * pastSeq * headDim + d], presentK[headBase + d], 5);
            }
            for (int d = 0; d < newSeq * headDim; d++)
            {
                Assert.Equal(kNewArr[h * newSeq * headDim + d], presentK[headBase + pastSeq * headDim + d], 5);
            }
        }

        // 2. Verify GroupQueryAttention graph execution and cache growth
        var gqaGraph = new GlacierGraph { Name = "gqa_kv_step" };
        gqaGraph.Inputs.Add(new GlacierValueInfo { Name = "q", DataType = GlacierDataType.Float32, Shape = [batch, qHeads, newSeq, headDim] });
        gqaGraph.Inputs.Add(new GlacierValueInfo { Name = "k", DataType = GlacierDataType.Float32, Shape = [batch, kvHeads, newSeq, headDim] });
        gqaGraph.Inputs.Add(new GlacierValueInfo { Name = "v", DataType = GlacierDataType.Float32, Shape = [batch, kvHeads, newSeq, headDim] });
        gqaGraph.Inputs.Add(new GlacierValueInfo { Name = "pk", DataType = GlacierDataType.Float32, Shape = [batch, kvHeads, pastSeq, headDim] });
        gqaGraph.Inputs.Add(new GlacierValueInfo { Name = "pv", DataType = GlacierDataType.Float32, Shape = [batch, kvHeads, pastSeq, headDim] });
        var gqaNode = new GlacierNode { Name = "gqa", OpType = GlacierOpType.GroupQueryAttention };
        gqaNode.Inputs.AddRange(["q", "k", "v", "pk", "pv"]);
        gqaNode.Outputs.AddRange(["out", "present_k", "present_v"]);
        gqaNode.Attributes["q_num_heads"] = GlacierAttribute.Int(qHeads);
        gqaNode.Attributes["kv_num_heads"] = GlacierAttribute.Int(kvHeads);
        gqaNode.Attributes["is_causal"] = GlacierAttribute.Int(1);
        gqaGraph.Nodes.Add(gqaNode);
        gqaGraph.Outputs.Add(new GlacierValueInfo { Name = "out", DataType = GlacierDataType.Float32, Shape = [batch, qHeads, newSeq, headDim] });
        gqaGraph.Outputs.Add(new GlacierValueInfo { Name = "present_k", DataType = GlacierDataType.Float32, Shape = [batch, kvHeads, totalKv, headDim] });
        gqaGraph.Outputs.Add(new GlacierValueInfo { Name = "present_v", DataType = GlacierDataType.Float32, Shape = [batch, kvHeads, totalKv, headDim] });

        using var gqaSession = GraphSession.Compile(gqaGraph);
        var gqaOut = gqaSession.Run(new Dictionary<string, RuntimeTensor>
        {
            ["q"] = RuntimeTensor.FromFloats(qArr, batch, qHeads, newSeq, headDim),
            ["k"] = RuntimeTensor.FromFloats(kNewArr, batch, kvHeads, newSeq, headDim),
            ["v"] = RuntimeTensor.FromFloats(vNewArr, batch, kvHeads, newSeq, headDim),
            ["pk"] = RuntimeTensor.FromFloats(pastKArr, batch, kvHeads, pastSeq, headDim),
            ["pv"] = RuntimeTensor.FromFloats(pastVArr, batch, kvHeads, pastSeq, headDim)
        });

        float[] refGqa = ReferenceAttention(
            qArr, kNewArr, vNewArr, pastKArr, pastVArr, null,
            batch, qHeads, kvHeads, newSeq, pastSeq, headDim, isCausal: true, softcap: 0f);
        float[] actualGqa = gqaOut["out"].AsFloats();
        for (int i = 0; i < refGqa.Length; i++)
        {
            Assert.True(MathF.Abs(refGqa[i] - actualGqa[i]) <= 1e-5f, $"GQA mismatch at {i}: expected {refGqa[i]}, got {actualGqa[i]}");
        }
    }

    [Fact]
    public void RotaryEmbedding_Interleaved_PartialDim_And_PositionIds_MatchExactFormulas()
    {
        // 3D input [B=1, S=2, hidden=12] with numHeads=2 => headDim=6, rotaryEmbeddingDim=4 (last 2 dims unrotated)
        float[] xArr = Enumerable.Range(0, 1 * 2 * 12).Select(i => (i + 1) * 0.25f).ToArray();
        // Cache has 4 positions, rotary half = 2
        float[] cosCache = new float[4 * 2];
        float[] sinCache = new float[4 * 2];
        for (int p = 0; p < 4; p++)
        {
            for (int i = 0; i < 2; i++)
            {
                float theta = (p + 1) * (i + 1) * 0.35f;
                cosCache[p * 2 + i] = MathF.Cos(theta);
                sinCache[p * 2 + i] = MathF.Sin(theta);
            }
        }

        var x = RuntimeTensor.FromFloats(xArr, 1, 2, 12);
        var cos = RuntimeTensor.FromFloats(cosCache, 4, 2);
        var sin = RuntimeTensor.FromFloats(sinCache, 4, 2);
        var posIds = RuntimeTensor.FromInt64s([2L, 3L], 1, 2);

        // Interleaved mode (x0, x1 pairs adjacent)
        var rotInterleaved = TransformerOps.RotaryEmbedding(x, cos, sin, posIds, interleaved: 1, numHeads: 2, rotaryEmbeddingDim: 4);
        float[] actual = rotInterleaved.AsFloats();

        for (int s = 0; s < 2; s++)
        {
            int pos = s == 0 ? 2 : 3;
            for (int h = 0; h < 2; h++)
            {
                int baseOff = s * 12 + h * 6;
                for (int i = 0; i < 2; i++)
                {
                    float c = cosCache[pos * 2 + i];
                    float sn = sinCache[pos * 2 + i];
                    float x0 = xArr[baseOff + 2 * i];
                    float x1 = xArr[baseOff + 2 * i + 1];
                    Assert.Equal(x0 * c - x1 * sn, actual[baseOff + 2 * i], 5);
                    Assert.Equal(x0 * sn + x1 * c, actual[baseOff + 2 * i + 1], 5);
                }
                // Unrotated tail dims [4, 5] must pass through verbatim
                Assert.Equal(xArr[baseOff + 4], actual[baseOff + 4], 5);
                Assert.Equal(xArr[baseOff + 5], actual[baseOff + 5], 5);
            }
        }

        // Half-split mode (x[i], x[i + halfRot])
        var rotHalfSplit = TransformerOps.RotaryEmbedding(x, cos, sin, posIds, interleaved: 0, numHeads: 2, rotaryEmbeddingDim: 4);
        float[] hs = rotHalfSplit.AsFloats();
        for (int s = 0; s < 2; s++)
        {
            int pos = s == 0 ? 2 : 3;
            for (int h = 0; h < 2; h++)
            {
                int baseOff = s * 12 + h * 6;
                for (int i = 0; i < 2; i++)
                {
                    float c = cosCache[pos * 2 + i];
                    float sn = sinCache[pos * 2 + i];
                    float x0 = xArr[baseOff + i];
                    float x1 = xArr[baseOff + i + 2];
                    Assert.Equal(x0 * c - x1 * sn, hs[baseOff + i], 5);
                    Assert.Equal(x0 * sn + x1 * c, hs[baseOff + i + 2], 5);
                }
                Assert.Equal(xArr[baseOff + 4], hs[baseOff + 4], 5);
                Assert.Equal(xArr[baseOff + 5], hs[baseOff + 5], 5);
            }
        }
    }

    [Fact]
    public void RMSNormalization_AxisAndScalarScale_MatchMathematicalDefinition()
    {
        float[] xArr = [3f, -4f, 0f, 5f, 1f, 2f, -2f, 1f];
        var x = RuntimeTensor.FromFloats(xArr, 2, 2, 2);
        var scaleVec = RuntimeTensor.FromFloats([1.5f, 0.5f], 2);
        var scaleScalar = RuntimeTensor.FromFloats([2.0f], 1);
        const float eps = 1e-6f;

        // Default axis = -1 (inner size = 2)
        float[] actualVec = TransformerOps.RMSNormalization(x, scaleVec, axis: -1, epsilon: eps).AsFloats();
        for (int row = 0; row < 4; row++)
        {
            float a = xArr[row * 2];
            float b = xArr[row * 2 + 1];
            float invRms = 1f / MathF.Sqrt((a * a + b * b) * 0.5f + eps);
            Assert.Equal(a * invRms * 1.5f, actualVec[row * 2], 5);
            Assert.Equal(b * invRms * 0.5f, actualVec[row * 2 + 1], 5);
        }

        // Axis = 1 (normSize = 4) with scalar broadcast scale
        float[] actualAxis1 = TransformerOps.RMSNormalization(x, scaleScalar, axis: 1, epsilon: eps).AsFloats();
        for (int b = 0; b < 2; b++)
        {
            double sumSq = 0;
            for (int i = 0; i < 4; i++) sumSq += xArr[b * 4 + i] * xArr[b * 4 + i];
            float invRms = 1f / MathF.Sqrt((float)(sumSq / 4.0) + eps);
            for (int i = 0; i < 4; i++)
            {
                Assert.Equal(xArr[b * 4 + i] * invRms * 2.0f, actualAxis1[b * 4 + i], 5);
            }
        }
    }

    [Fact]
    public void MatMulNBits_Int4AndUint4_WithZeroPoints_GIdx_AndBlockwiseQdq_MatchReference()
    {
        // 1. Symmetric INT4 (zeroPoints == null -> default zp=8), N=2, K=4, blockSize=16
        byte[] bInt4 = new byte[2 * 8];
        bInt4[0] = 0xA9; // nibbles 9 (9-8=1), 10 (10-8=2)
        bInt4[1] = 0x78; // nibbles 8 (0), 7 (-1)
        bInt4[8] = 0x89; // nibbles 9 (1), 8 (0)
        bInt4[9] = 0x86; // nibbles 6 (-2), 8 (0)

        var int4Out = BlockQuantizedOps.MatMulNBits(
            RuntimeTensor.FromFloats([1f, 2f, 3f, 4f], 1, 4),
            new RuntimeTensor(GlacierDataType.UInt8, [2, 1, 8]) { ByteData = bInt4 },
            RuntimeTensor.FromFloats([0.5f, 1.0f], 2, 1),
            zeroPoints: null,
            bias: RuntimeTensor.FromFloats([0.25f, -0.5f], 2),
            kDim: 4, nDim: 2, bits: 4, blockSize: 16).AsFloats();
        Assert.Equal(0.75f, int4Out[0], 4);
        Assert.Equal(-5.5f, int4Out[1], 4);

        // 2. Asymmetric UINT4 with explicit packed 4-bit zeroPoints (zp_col0=1, zp_col1=2 => packed 0x21)
        byte[] bUint4 = new byte[2 * 8];
        bUint4[0] = 0x32; // nibbles 2, 3
        bUint4[1] = 0x54; // nibbles 4, 5
        bUint4[8] = 0x22; // nibbles 2, 2
        bUint4[9] = 0x64; // nibbles 4, 6
        var zpPacked = new RuntimeTensor(GlacierDataType.UInt8, [2, 1]) { ByteData = [0x01, 0x02] };
        // Note: raw.Length == 2 == total (2*1), so DecodeZeroPoints reads [1, 2] per col
        var uint4Out = BlockQuantizedOps.MatMulNBits(
            RuntimeTensor.FromFloats([1f, 2f, 3f, 4f], 1, 4),
            new RuntimeTensor(GlacierDataType.UInt8, [2, 1, 8]) { ByteData = bUint4 },
            RuntimeTensor.FromFloats([0.5f, 0.25f], 2, 1),
            zeroPoints: zpPacked,
            kDim: 4, nDim: 2, bits: 4, blockSize: 16).AsFloats();
        // col0: ((2-1)*1 + (3-1)*2 + (4-1)*3 + (5-1)*4) * 0.5 = (1 + 4 + 9 + 16)*0.5 = 15.0
        // col1: ((2-2)*1 + (2-2)*2 + (4-2)*3 + (6-2)*4) * 0.25 = (0 + 0 + 6 + 16)*0.25 = 5.5
        Assert.Equal(15.0f, uint4Out[0], 4);
        Assert.Equal(5.5f, uint4Out[1], 4);

        // 3. Packed 4-bit zeroPoints across 2 blocks/col (N=2, K=32, blockSize=16 => 2 blocks/col, packed 1 byte/col)
        byte[] bTwoBlocks = new byte[2 * 2 * 8];
        Array.Fill(bTwoBlocks, (byte)0x33); // every nibble = 3
        var zp2 = new RuntimeTensor(GlacierDataType.UInt8, [2, 1]) { ByteData = [0x21, 0x12] }; // col0 zp=(1,2), col1 zp=(2,1)
        float[] a32 = Enumerable.Repeat(1f, 32).ToArray();
        var twoBlockOut = BlockQuantizedOps.MatMulNBits(
            RuntimeTensor.FromFloats(a32, 1, 32),
            new RuntimeTensor(GlacierDataType.UInt8, [2, 2, 8]) { ByteData = bTwoBlocks },
            RuntimeTensor.FromFloats([1f, 1f, 1f, 1f], 2, 2),
            zeroPoints: zp2,
            kDim: 32, nDim: 2, bits: 4, blockSize: 16).AsFloats();
        // col0: 16*(3-1) + 16*(3-2) = 48; col1: 16*(3-2) + 16*(3-1) = 48
        Assert.Equal(48.0f, twoBlockOut[0], 4);
        Assert.Equal(48.0f, twoBlockOut[1], 4);

        // 4. Blockwise QuantizeLinear/DequantizeLinear for Int4 and UInt4
        var weights = RuntimeTensor.FromFloats([-3.5f, 0f, 1.5f, 3.0f], 1, 4);
        var scale = RuntimeTensor.FromFloats([0.5f], 1);
        var qI4 = BlockQuantizedOps.QuantizeLinearBlockwise(weights, scale, null, GlacierDataType.Int4);
        var dqI4 = BlockQuantizedOps.DequantizeLinearBlockwise(qI4, scale, null);
        Assert.Equal([-3.5f, 0f, 1.5f, 3.0f], dqI4.AsFloats());

        var zpU4 = RuntimeTensor.FromInt64s([4L], 1);
        var qU4 = BlockQuantizedOps.QuantizeLinearBlockwise(
            RuntimeTensor.FromFloats([0f, 1f, 2f, 3f], 1, 4),
            scale, zpU4, GlacierDataType.UInt4);
        var dqU4 = BlockQuantizedOps.DequantizeLinearBlockwise(qU4, scale, zpU4);
        Assert.Equal([0f, 1f, 2f, 3f], dqU4.AsFloats());
    }

    [Fact]
    public void DetectionAndIndexingOps_TopK_Nms_GridSample_ScatterNd_Einsum_HandleBoundaryCases()
    {
        // TopK: smallest=true, negative axis, tie-breaking by smaller index, k > axisLen clamp
        var (vMin, iMin) = IndexingAndDetectionOps.TopK(
            RuntimeTensor.FromFloats([5f, 2f, 2f, 9f], 1, 4),
            k: 10, axis: -1, largest: false, sorted: true);
        Assert.Equal([2f, 2f, 5f, 9f], vMin.AsFloats());
        Assert.Equal([1L, 2L, 0L, 3L], iMin.AsInt64s());

        // TopK unsorted preserves original index order among top-k elements
        var (vUnsorted, iUnsorted) = IndexingAndDetectionOps.TopK(
            RuntimeTensor.FromFloats([1f, 9f, 3f, 8f], 1, 4),
            k: 2, axis: 1, largest: true, sorted: false);
        Assert.Equal([9f, 8f], vUnsorted.AsFloats());
        Assert.Equal([1L, 3L], iUnsorted.AsInt64s());

        // NonMaxSuppression with centerPointBox=1 [x_center, y_center, w, h]
        var boxes = RuntimeTensor.FromFloats([
            5f, 5f, 10f, 10f,   // box 0: [0..10, 0..10]
            5.5f, 5.5f, 10f, 10f, // box 1: high overlap with box 0
            50f, 50f, 10f, 10f  // box 2: far away
        ], 1, 3, 4);
        var scores = RuntimeTensor.FromFloats([0.95f, 0.85f, 0.40f], 1, 1, 3);
        var nms = IndexingAndDetectionOps.NonMaxSuppression(boxes, scores, maxOutputBoxesPerClass: 5, iouThreshold: 0.5f, scoreThreshold: 0.5f, centerPointBox: 1);
        Assert.Equal([1, 3], nms.Shape);
        Assert.Equal([0L, 0L, 0L], nms.AsInt64s());

        // GridSample: linear & nearest with zeros/border/reflection and alignCorners
        var img = RuntimeTensor.FromFloats([1f, 2f, 3f, 4f], 1, 1, 2, 2);
        var grid = RuntimeTensor.FromFloats([
            -1f, -1f, // top-left corner
             1f,  1f, // bottom-right corner
             2f,  0f, // partially out-of-bounds x (gx = 1.5 => 0.5 * (2+4)/2 = 1.5)
             5f,  0f  // fully out-of-bounds x (gx = 3.0 => 0.0)
        ], 1, 1, 4, 2);
        var gsZeros = IndexingAndDetectionOps.GridSample(img, grid, mode: "linear", paddingMode: "zeros", alignCorners: true).AsFloats();
        Assert.Equal(1f, gsZeros[0], 5);
        Assert.Equal(4f, gsZeros[1], 5);
        Assert.Equal(1.5f, gsZeros[2], 5);
        Assert.Equal(0f, gsZeros[3], 5);

        var gsBorder = IndexingAndDetectionOps.GridSample(img, grid, mode: "nearest", paddingMode: "border", alignCorners: true).AsFloats();
        Assert.Equal([1f, 4f, 2f, 2f], gsBorder);

        var gsReflect = IndexingAndDetectionOps.GridSample(img, RuntimeTensor.FromFloats([-3f, -1f], 1, 1, 1, 2), mode: "nearest", paddingMode: "reflection", alignCorners: true).AsFloats();
        Assert.Equal(2f, gsReflect[0], 5);

        // ScatterND: reduction="add" with negative index
        var data = RuntimeTensor.FromFloats([10f, 20f, 30f, 40f], 4);
        var idx = RuntimeTensor.FromInt64s([-1L, 0L], 2, 1);
        var upd = RuntimeTensor.FromFloats([5f, 2f], 2);
        var scatAdd = IndexingAndDetectionOps.ScatterND(data, idx, upd, reduction: "add").AsFloats();
        Assert.Equal([12f, 20f, 30f, 45f], scatAdd);

        var scatMax = IndexingAndDetectionOps.ScatterND(data, idx, RuntimeTensor.FromFloats([100f, 1f], 2), reduction: "max").AsFloats();
        Assert.Equal([10f, 20f, 30f, 100f], scatMax);

        // Einsum: trace "ii->", outer product "i,j->ij", batched matmul "bij,bjk->bik"
        var trace = IndexingAndDetectionOps.Einsum([RuntimeTensor.FromFloats([2f, 5f, 7f, 9f], 2, 2)], "ii->");
        Assert.Equal([11f], trace.AsFloats());

        var outer = IndexingAndDetectionOps.Einsum([RuntimeTensor.FromFloats([2f, 3f], 2), RuntimeTensor.FromFloats([4f, 5f, 6f], 3)], "i,j->ij");
        Assert.Equal([2, 3], outer.Shape);
        Assert.Equal([8f, 10f, 12f, 12f, 15f, 18f], outer.AsFloats());

        var bmm = IndexingAndDetectionOps.Einsum(
            [RuntimeTensor.FromFloats([1f, 2f, 3f, 4f, 0f, 1f, 1f, 0f], 2, 2, 2),
             RuntimeTensor.FromFloats([5f, 6f, 7f, 8f, 9f, 10f, 11f, 12f], 2, 2, 2)],
            "bij,bjk->bik");
        Assert.Equal([2, 2, 2], bmm.Shape);
        Assert.Equal([19f, 22f, 43f, 50f, 11f, 12f, 9f, 10f], bmm.AsFloats());
    }

    [Fact]
    public void GraphOptimizer_FusedVsUnfused_NumericalParity_Within_1e5()
    {
        var g = new GlacierGraph { Name = "fusion_parity" };
        g.Inputs.Add(new GlacierValueInfo { Name = "x", DataType = GlacierDataType.Float32, Shape = [1, 2, 4, 4] });

        float[] wc = Enumerable.Range(0, 4 * 2 * 3 * 3).Select(i => ((i % 7) - 3) * 0.06f).ToArray();
        g.Initializers["wc"] = GlacierTensor.FromFloats("wc", wc, 4, 2, 3, 3);
        g.Initializers["bc"] = GlacierTensor.FromFloats("bc", [0.1f, -0.1f, 0.05f, 0.15f], 4);
        g.Initializers["bn_s"] = GlacierTensor.FromFloats("bn_s", [1.05f, 0.95f, 1.1f, 0.85f], 4);
        g.Initializers["bn_b"] = GlacierTensor.FromFloats("bn_b", [0.02f, -0.03f, 0.04f, -0.01f], 4);
        g.Initializers["bn_m"] = GlacierTensor.FromFloats("bn_m", [0.05f, -0.05f, 0.1f, -0.1f], 4);
        g.Initializers["bn_v"] = GlacierTensor.FromFloats("bn_v", [0.9f, 1.1f, 1.0f, 0.8f], 4);

        var conv = new GlacierNode { Name = "conv", OpType = GlacierOpType.Conv };
        conv.Inputs.AddRange(["x", "wc", "bc"]);
        conv.Outputs.Add("c1");
        conv.Attributes["strides"] = GlacierAttribute.Ints(1, 1);
        conv.Attributes["pads"] = GlacierAttribute.Ints(1, 1, 1, 1);
        g.Nodes.Add(conv);

        var bn = new GlacierNode { Name = "bn", OpType = GlacierOpType.BatchNormalization };
        bn.Inputs.AddRange(["c1", "bn_s", "bn_b", "bn_m", "bn_v"]);
        bn.Outputs.Add("b1");
        bn.Attributes["epsilon"] = GlacierAttribute.Float(1e-5f);
        g.Nodes.Add(bn);

        var silu = new GlacierNode { Name = "silu", OpType = GlacierOpType.Silu };
        silu.Inputs.Add("b1");
        silu.Outputs.Add("s1");
        g.Nodes.Add(silu);

        var flat = new GlacierNode { Name = "flat", OpType = GlacierOpType.Flatten };
        flat.Inputs.Add("s1");
        flat.Outputs.Add("f1");
        flat.Attributes["axis"] = GlacierAttribute.Int(1);
        g.Nodes.Add(flat);

        // 4 * 4 * 4 = 64 -> 6
        float[] wg = Enumerable.Range(0, 64 * 6).Select(i => ((i % 11) - 5) * 0.025f).ToArray();
        g.Initializers["wg"] = GlacierTensor.FromFloats("wg", wg, 64, 6);
        g.Initializers["bg"] = GlacierTensor.FromFloats("bg", [0.01f, -0.02f, 0.03f, -0.01f, 0.02f, 0.0f], 6);

        var gemm = new GlacierNode { Name = "gemm", OpType = GlacierOpType.Gemm };
        gemm.Inputs.AddRange(["f1", "wg", "bg"]);
        gemm.Outputs.Add("g1");
        g.Nodes.Add(gemm);

        var gelu = new GlacierNode { Name = "gelu", OpType = GlacierOpType.Gelu };
        gelu.Inputs.Add("g1");
        gelu.Outputs.Add("y");
        g.Nodes.Add(gelu);

        g.Outputs.Add(new GlacierValueInfo { Name = "y", DataType = GlacierDataType.Float32, Shape = [1, 6] });

        using var opt = GraphSession.Compile(g, new GraphSessionOptions
        {
            EnableConstantFolding = true,
            EnableOperatorFusion = true,
            EnableTransposeElimination = true,
            EnableBatchNormFolding = true,
            EnableFunctionInlining = true
        });
        using var unopt = GraphSession.Compile(g, new GraphSessionOptions
        {
            EnableConstantFolding = false,
            EnableOperatorFusion = false,
            EnableTransposeElimination = false,
            EnableBatchNormFolding = false,
            EnableFunctionInlining = false
        });

        Assert.Contains(opt.Graph.Nodes, n => n.OpType == GlacierOpType.FusedConvSilu);
        Assert.Contains(opt.Graph.Nodes, n => n.OpType == GlacierOpType.FusedGemmGelu);
        Assert.True(opt.Graph.Nodes.Count < unopt.Graph.Nodes.Count);

        float[] x = Enumerable.Range(0, 1 * 2 * 4 * 4).Select(i => ((i % 13) - 6) * 0.15f).ToArray();
        float[] exp = unopt.Run(new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats(x, 1, 2, 4, 4) })["y"].AsFloats();
        float[] act = opt.Run(new Dictionary<string, RuntimeTensor> { ["x"] = RuntimeTensor.FromFloats(x, 1, 2, 4, 4) })["y"].AsFloats();

        for (int i = 0; i < exp.Length; i++)
        {
            Assert.True(MathF.Abs(exp[i] - act[i]) <= 1e-5f, $"Fused parity violation at {i}: {exp[i]} vs {act[i]}");
        }
    }

    [Fact]
    public void ExternalData_PathTraversal_And_OutOfBoundsSlices_AreStrictlyRejected()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "glacier_onnx_sec_" + Guid.NewGuid().ToString("N"));
        string subDir = Path.Combine(tmpDir, "sub");
        Directory.CreateDirectory(subDir);
        try
        {
            string confinedFile = Path.Combine(subDir, "weights.bin");
            float[] payload = [1.0f, 2.0f, 3.0f, 4.0f];
            File.WriteAllBytes(confinedFile, MemoryMarshal.AsBytes(payload.AsSpan()).ToArray());

            // Valid nested relative path resolves inside tmpDir (macOS canonicalizes /var and /tmp via /private)
            string resolved = MemoryMappedTensorStore.ResolveConfinedPath(tmpDir, Path.Combine("sub", "weights.bin"));
            string expectedPath = Path.GetFullPath(confinedFile);
            if (OperatingSystem.IsMacOS() && string.Equals(resolved, "/private" + expectedPath, StringComparison.Ordinal))
            {
                expectedPath = resolved;
            }
            Assert.Equal(expectedPath, resolved);

            // Escape attempts must fail cleanly
            Assert.Throws<InvalidDataException>(() => MemoryMappedTensorStore.ResolveConfinedPath(tmpDir, "../escape.bin"));
            Assert.Throws<InvalidDataException>(() => MemoryMappedTensorStore.ResolveConfinedPath(tmpDir, Path.Combine("sub", "..", "..", "escape.bin")));
            Assert.Throws<InvalidDataException>(() => MemoryMappedTensorStore.ResolveConfinedPath(tmpDir, Path.GetFullPath(confinedFile)));
            Assert.Throws<ArgumentException>(() => MemoryMappedTensorStore.ResolveConfinedPath(tmpDir, "   "));

            // Out-of-bounds read/slice on mapped store throws ArgumentOutOfRangeException
            using var store = new MemoryMappedTensorStore(resolved);
            Assert.Throws<ArgumentOutOfRangeException>(() => store.GetSpan(12, 8));
            Assert.Throws<ArgumentOutOfRangeException>(() => store.ReadBytes(-1, 4));
            Assert.Throws<ArgumentException>(() => store.CopyTo(0, 16, new byte[4]));

            // ModelConverter.FromOnnx propagates traversal rejection
            var badModel = new OnnxModel { IrVersion = 10 };
            badModel.OpsetImports.Add(new OnnxOperatorSetId { Domain = "", Version = 21 });
            badModel.Graph.Name = "bad_ext";
            var extTensor = new OnnxTensor
            {
                Name = "w",
                DataType = OnnxDataType.Float,
                DataLocation = OnnxDataLocation.External
            };
            extTensor.Dims.AddRange([2L, 2L]);
            extTensor.ExternalData["location"] = "../../outside.bin";
            badModel.Graph.Initializers.Add(extTensor);

            Assert.Throws<InvalidDataException>(() => ModelConverter.FromOnnx(badModel, tmpDir));
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void ExecutionWorkspace_Opset23RmsNormAndMlp_ZeroHeapAllocationsSteadyState()
    {
        var g = new GlacierGraph { Name = "zero_alloc_rmsnorm_mlp" };
        g.Inputs.Add(new GlacierValueInfo { Name = "x", DataType = GlacierDataType.Float32, Shape = [2, 8] });
        g.Initializers["scale"] = GlacierTensor.FromFloats("scale", [1f, 1.1f, 0.9f, 1.2f, 0.8f, 1f, 1.05f, 0.95f], 8);
        g.Initializers["w"] = GlacierTensor.FromFloats("w", Enumerable.Range(0, 8 * 4).Select(i => ((i % 7) - 3) * 0.1f).ToArray(), 8, 4);
        g.Initializers["b"] = GlacierTensor.FromFloats("b", [0.1f, -0.1f, 0.05f, 0.2f], 4);

        var rms = new GlacierNode { Name = "rms", OpType = GlacierOpType.RMSNormalization };
        rms.Inputs.AddRange(["x", "scale"]);
        rms.Outputs.Add("h");
        rms.Attributes["epsilon"] = GlacierAttribute.Float(1e-5f);
        g.Nodes.Add(rms);

        var gemm = new GlacierNode { Name = "gemm", OpType = GlacierOpType.Gemm };
        gemm.Inputs.AddRange(["h", "w", "b"]);
        gemm.Outputs.Add("y");
        g.Nodes.Add(gemm);
        g.Outputs.Add(new GlacierValueInfo { Name = "y", DataType = GlacierDataType.Float32, Shape = [2, 4] });

        using var session = GraphSession.Compile(g);
        var ws = session.CreateWorkspace();

        float[] input = Enumerable.Range(0, 16).Select(i => (i - 7.5f) * 0.2f).ToArray();
        float[] output = new float[8];

        for (int i = 0; i < 5; i++) session.Run(input.AsSpan(), output.AsSpan(), ws);

        long beforeSpan = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 50; i++) session.Run(input.AsSpan(), output.AsSpan(), ws);
        Assert.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - beforeSpan);

        var inViews = new[] { new NamedTensorView("x", RuntimeTensorView.FromFloats(input.AsMemory(), new long[] { 2, 8 })) };
        var outViews = new[] { new NamedTensorView("y", RuntimeTensorView.FromFloats(output.AsMemory(), new long[] { 2, 4 })) };
        session.Run(inViews, outViews, ws);

        long beforeViews = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 50; i++) session.Run(inViews, outViews, ws);
        Assert.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - beforeViews);
    }

    [Fact]
    public void GpuBackend_HonestHardwareErrorContracts_NeverFallBackToCpu()
    {
        if (!OperatingSystem.IsMacOS())
        {
            Assert.Throws<PlatformNotSupportedException>(() => new GlacierGpuGraphBackend(GpuBackendPreference.Metal));
        }
        Assert.Throws<ArgumentOutOfRangeException>(() => new GlacierGpuGraphBackend((GpuBackendPreference)999));
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void GpuBackend_LiveDevice_DisposedBackendThrowsPlatformNotSupported()
    {
        var g = new GlacierGraph { Name = "gpu_contract" };
        g.Inputs.Add(new GlacierValueInfo { Name = "x", DataType = GlacierDataType.Float32, Shape = [2, 4] });
        g.Initializers["scale"] = GlacierTensor.FromFloats("scale", [1f, 1f, 1f, 1f], 4);
        var rms = new GlacierNode { Name = "rms", OpType = GlacierOpType.RMSNormalization };
        rms.Inputs.AddRange(["x", "scale"]);
        rms.Outputs.Add("y");
        g.Nodes.Add(rms);
        g.Outputs.Add(new GlacierValueInfo { Name = "y", DataType = GlacierDataType.Float32, Shape = [2, 4] });

        GlacierGpuGraphBackend backend;
        try
        {
            backend = new GlacierGpuGraphBackend(GpuBackendPreference.Auto);
        }
        catch (PlatformNotSupportedException)
        {
            // No hardware GPU on this host (e.g. GPU-less CI runner): nothing to dispose-check.
            return;
        }
        Assert.True(backend.IsHardwareAvailable);
        using (var session = GraphSession.Compile(g, backend))
        {
            Assert.Equal(1, session.CompiledSubgraphCount);
            float[] res = session.Run(new Dictionary<string, RuntimeTensor>
            {
                ["x"] = RuntimeTensor.FromFloats([1f, 2f, 3f, 4f, -1f, -2f, -3f, -4f], 2, 4)
            })["y"].AsFloats();
            Assert.All(res, v => Assert.True(float.IsFinite(v)));
        }

        // After disposal, backend must report unavailable and GraphSession.Compile must throw instead of silently running on CPU
        backend.Dispose();
        Assert.False(backend.IsHardwareAvailable);
        Assert.Throws<PlatformNotSupportedException>(() => GraphSession.Compile(g, backend));
    }

    private static float[] ReferenceAttention(
        float[] q, float[] kNew, float[] vNew, float[] pastK, float[] pastV, float[]? mask,
        int batch, int qHeads, int kvHeads, int qSeq, int pastSeq, int headDim,
        bool isCausal, float softcap)
    {
        int totalKv = pastSeq + qSeq;
        int groupSize = qHeads / kvHeads;
        float scale = 1f / MathF.Sqrt(headDim);
        float[] output = new float[q.Length];

        for (int b = 0; b < batch; b++)
        {
            for (int qh = 0; qh < qHeads; qh++)
            {
                int kvh = qh / groupSize;
                for (int qs = 0; qs < qSeq; qs++)
                {
                    double[] scores = new double[totalKv];
                    double rowMax = double.NegativeInfinity;
                    int causalLimit = pastSeq + qs;

                    for (int ks = 0; ks < totalKv; ks++)
                    {
                        if (isCausal && ks > causalLimit)
                        {
                            scores[ks] = double.NegativeInfinity;
                            continue;
                        }

                        double dot = 0;
                        int qOff = ((b * qHeads + qh) * qSeq + qs) * headDim;
                        for (int d = 0; d < headDim; d++)
                        {
                            float kvVal = ks < pastSeq
                                ? pastK[((b * kvHeads + kvh) * pastSeq + ks) * headDim + d]
                                : kNew[((b * kvHeads + kvh) * qSeq + (ks - pastSeq)) * headDim + d];
                            dot += (double)q[qOff + d] * kvVal;
                        }

                        double sc = dot * scale;
                        if (softcap > 0f)
                        {
                            sc = softcap * Math.Tanh(sc / softcap);
                        }
                        if (mask is not null)
                        {
                            sc += mask[qs * totalKv + ks];
                        }
                        scores[ks] = sc;
                        if (sc > rowMax) rowMax = sc;
                    }

                    double rowSum = 0;
                    for (int ks = 0; ks < totalKv; ks++)
                    {
                        double w = double.IsNegativeInfinity(scores[ks]) ? 0.0 : Math.Exp(scores[ks] - rowMax);
                        scores[ks] = w;
                        rowSum += w;
                    }

                    int outOff = ((b * qHeads + qh) * qSeq + qs) * headDim;
                    for (int d = 0; d < headDim; d++)
                    {
                        double acc = 0;
                        for (int ks = 0; ks < totalKv; ks++)
                        {
                            if (scores[ks] == 0.0) continue;
                            float vv = ks < pastSeq
                                ? pastV[((b * kvHeads + kvh) * pastSeq + ks) * headDim + d]
                                : vNew[((b * kvHeads + kvh) * qSeq + (ks - pastSeq)) * headDim + d];
                            acc += scores[ks] * vv;
                        }
                        output[outOff + d] = (float)(acc / rowSum);
                    }
                }
            }
        }
        return output;
    }
}
