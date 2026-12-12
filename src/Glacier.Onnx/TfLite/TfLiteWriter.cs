using System.Runtime.InteropServices;
using Glacier.Onnx.FlatBuffers;

namespace Glacier.Onnx.TfLite;

/// <summary>
/// Pure C# Native AOT .tflite FlatBuffers writer ("TFL3" identifier).
/// </summary>
public static class TfLiteWriter
{
    public static byte[] Write(TfLiteModel model)
    {
        var w = new FlatBuffersWriter(8192);

        int descOffset = !string.IsNullOrEmpty(model.Description) ? w.CreateString(model.Description) : 0;

        int[] opCodeOffsets = new int[model.OperatorCodes.Count];
        for (int i = 0; i < model.OperatorCodes.Count; i++)
        {
            var code = model.OperatorCodes[i];
            int customOffset = !string.IsNullOrEmpty(code.CustomCode) ? w.CreateString(code.CustomCode) : 0;
            w.StartTable(4);
            w.AddSByte(0, code.DeprecatedBuiltinCode);
            w.AddOffset(1, customOffset);
            w.AddInt32(2, code.Version, 1);
            w.AddInt32(3, (int)code.BuiltinCode);
            opCodeOffsets[i] = w.EndTable();
        }
        int opCodesVec = w.CreateOffsetVector(opCodeOffsets);

        int[] sgOffsets = new int[model.SubGraphs.Count];
        for (int i = 0; i < model.SubGraphs.Count; i++)
        {
            sgOffsets[i] = WriteSubGraph(w, model.SubGraphs[i]);
        }
        int subGraphsVec = w.CreateOffsetVector(sgOffsets);

        int[] bufOffsets = new int[model.Buffers.Count];
        for (int i = 0; i < model.Buffers.Count; i++)
        {
            int dataVec = model.Buffers[i].Data.Length > 0 ? w.CreateByteVector(model.Buffers[i].Data) : 0;
            w.StartTable(1);
            w.AddOffset(0, dataVec);
            bufOffsets[i] = w.EndTable();
        }
        int buffersVec = w.CreateOffsetVector(bufOffsets);

        int metaVec = 0;
        if (model.Metadata.Count > 0)
        {
            int[] metaOffsets = new int[model.Metadata.Count];
            for (int i = 0; i < model.Metadata.Count; i++)
            {
                int nameOff = w.CreateString(model.Metadata[i].Name);
                w.StartTable(2);
                w.AddOffset(0, nameOff);
                w.AddUInt32(1, model.Metadata[i].BufferIndex);
                metaOffsets[i] = w.EndTable();
            }
            metaVec = w.CreateOffsetVector(metaOffsets);
        }

        w.StartTable(7);
        w.AddUInt32(0, model.Version, 0);
        w.AddOffset(1, opCodesVec);
        w.AddOffset(2, subGraphsVec);
        w.AddOffset(3, descOffset);
        w.AddOffset(4, buffersVec);
        w.AddOffset(6, metaVec);
        int root = w.EndTable();

        return w.Finish(root, "TFL3");
    }

    private static int WriteSubGraph(FlatBuffersWriter w, TfLiteSubGraph sg)
    {
        int nameOff = !string.IsNullOrEmpty(sg.Name) ? w.CreateString(sg.Name) : 0;

        int[] tensorOffsets = new int[sg.Tensors.Count];
        for (int i = 0; i < sg.Tensors.Count; i++)
        {
            tensorOffsets[i] = WriteTensor(w, sg.Tensors[i]);
        }
        int tensorsVec = w.CreateOffsetVector(tensorOffsets);
        int inputsVec = w.CreateInt32Vector(CollectionsMarshal.AsSpan(sg.Inputs));
        int outputsVec = w.CreateInt32Vector(CollectionsMarshal.AsSpan(sg.Outputs));

        int[] opOffsets = new int[sg.Operators.Count];
        for (int i = 0; i < sg.Operators.Count; i++)
        {
            opOffsets[i] = WriteOperator(w, sg.Operators[i]);
        }
        int opsVec = w.CreateOffsetVector(opOffsets);

        w.StartTable(5);
        w.AddOffset(0, tensorsVec);
        w.AddOffset(1, inputsVec);
        w.AddOffset(2, outputsVec);
        w.AddOffset(3, opsVec);
        w.AddOffset(4, nameOff);
        return w.EndTable();
    }

    private static int WriteTensor(FlatBuffersWriter w, TfLiteTensor t)
    {
        int shapeVec = t.Shape.Count > 0 ? w.CreateInt32Vector(CollectionsMarshal.AsSpan(t.Shape)) : 0;
        int shapeSigVec = t.ShapeSignature.Count > 0 ? w.CreateInt32Vector(CollectionsMarshal.AsSpan(t.ShapeSignature)) : 0;
        int nameOff = !string.IsNullOrEmpty(t.Name) ? w.CreateString(t.Name) : 0;

        int quantOff = 0;
        if (t.Quantization is { } q)
        {
            int minVec = q.Min.Count > 0 ? w.CreateFloatVector(CollectionsMarshal.AsSpan(q.Min)) : 0;
            int maxVec = q.Max.Count > 0 ? w.CreateFloatVector(CollectionsMarshal.AsSpan(q.Max)) : 0;
            int scaleVec = q.Scale.Count > 0 ? w.CreateFloatVector(CollectionsMarshal.AsSpan(q.Scale)) : 0;
            int zpVec = q.ZeroPoint.Count > 0 ? w.CreateInt64Vector(CollectionsMarshal.AsSpan(q.ZeroPoint)) : 0;
            w.StartTable(6);
            w.AddOffset(0, minVec);
            w.AddOffset(1, maxVec);
            w.AddOffset(2, scaleVec);
            w.AddOffset(3, zpVec);
            w.AddInt32(5, q.QuantizedDimension);
            quantOff = w.EndTable();
        }

        w.StartTable(8);
        w.AddOffset(0, shapeVec);
        w.AddByte(1, (byte)t.Type);
        w.AddUInt32(2, t.BufferIndex);
        w.AddOffset(3, nameOff);
        w.AddOffset(4, quantOff);
        w.AddBool(5, t.IsVariable);
        w.AddOffset(7, shapeSigVec);
        return w.EndTable();
    }

    private static int WriteOperator(FlatBuffersWriter w, TfLiteOperator op)
    {
        int inputsVec = op.Inputs.Count > 0 ? w.CreateInt32Vector(CollectionsMarshal.AsSpan(op.Inputs)) : 0;
        int outputsVec = op.Outputs.Count > 0 ? w.CreateInt32Vector(CollectionsMarshal.AsSpan(op.Outputs)) : 0;
        int customVec = op.CustomOptions.Length > 0 ? w.CreateByteVector(op.CustomOptions) : 0;
        int optOff = op.BuiltinOptions is not null ? WriteBuiltinOptions(w, op.BuiltinOptions) : 0;

        w.StartTable(6);
        w.AddUInt32(0, op.OpcodeIndex);
        w.AddOffset(1, inputsVec);
        w.AddOffset(2, outputsVec);
        w.AddByte(3, (byte)op.BuiltinOptionsType);
        w.AddOffset(4, optOff);
        w.AddOffset(5, customVec);
        return w.EndTable();
    }

    private static int WriteBuiltinOptions(FlatBuffersWriter w, TfLiteBuiltinOptions opts)
    {
        switch (opts)
        {
            case TfLiteConv2DOptions c:
                w.StartTable(6);
                w.AddByte(0, (byte)c.Padding);
                w.AddInt32(1, c.StrideW, 1);
                w.AddInt32(2, c.StrideH, 1);
                w.AddByte(3, (byte)c.FusedActivationFunction);
                w.AddInt32(4, c.DilationWFactor, 1);
                w.AddInt32(5, c.DilationHFactor, 1);
                return w.EndTable();
            case TfLiteDepthwiseConv2DOptions dw:
                w.StartTable(7);
                w.AddByte(0, (byte)dw.Padding);
                w.AddInt32(1, dw.StrideW, 1);
                w.AddInt32(2, dw.StrideH, 1);
                w.AddInt32(3, dw.DepthMultiplier, 1);
                w.AddByte(4, (byte)dw.FusedActivationFunction);
                w.AddInt32(5, dw.DilationWFactor, 1);
                w.AddInt32(6, dw.DilationHFactor, 1);
                return w.EndTable();
            case TfLitePool2DOptions p:
                w.StartTable(6);
                w.AddByte(0, (byte)p.Padding);
                w.AddInt32(1, p.StrideW, 1);
                w.AddInt32(2, p.StrideH, 1);
                w.AddInt32(3, p.FilterWidth, 1);
                w.AddInt32(4, p.FilterHeight, 1);
                w.AddByte(5, (byte)p.FusedActivationFunction);
                return w.EndTable();
            case TfLiteFullyConnectedOptions fc:
                w.StartTable(3);
                w.AddByte(0, (byte)fc.FusedActivationFunction);
                w.AddBool(2, fc.KeepNumDims);
                return w.EndTable();
            case TfLiteSoftmaxOptions sm:
                w.StartTable(1);
                w.AddFloat(0, sm.Beta, 1.0f);
                return w.EndTable();
            case TfLiteReshapeOptions rs:
                int shapeVec = w.CreateInt32Vector(CollectionsMarshal.AsSpan(rs.NewShape));
                w.StartTable(1);
                w.AddOffset(0, shapeVec);
                return w.EndTable();
            case TfLiteConcatenationOptions cc:
                w.StartTable(2);
                w.AddInt32(0, cc.Axis);
                w.AddByte(1, (byte)cc.FusedActivationFunction);
                return w.EndTable();
            case TfLiteFusedActivationOptions fa:
                w.StartTable(1);
                w.AddByte(0, (byte)fa.FusedActivationFunction);
                return w.EndTable();
            case TfLiteLeakyReluOptions lr:
                w.StartTable(1);
                w.AddFloat(0, lr.Alpha, 0.2f);
                return w.EndTable();
            case TfLiteSqueezeOptions sq:
                int sqVec = w.CreateInt32Vector(CollectionsMarshal.AsSpan(sq.SqueezeDims));
                w.StartTable(1);
                w.AddOffset(0, sqVec);
                return w.EndTable();
            case TfLiteSplitOptions sp:
                w.StartTable(1);
                w.AddInt32(0, sp.NumSplits, 1);
                return w.EndTable();
            case TfLiteCastOptions ca:
                w.StartTable(2);
                w.AddByte(0, (byte)ca.InDataType);
                w.AddByte(1, (byte)ca.OutDataType);
                return w.EndTable();
            case TfLiteReducerOptions rd:
                w.StartTable(1);
                w.AddBool(0, rd.KeepDims);
                return w.EndTable();
            case TfLiteResizeOptions rz:
                w.StartTable(4);
                w.AddBool(2, rz.AlignCorners);
                w.AddBool(3, rz.HalfPixelCenters);
                return w.EndTable();
            case TfLiteTransposeConvOptions tc:
                w.StartTable(3);
                w.AddByte(0, (byte)tc.Padding);
                w.AddInt32(1, tc.StrideW, 1);
                w.AddInt32(2, tc.StrideH, 1);
                return w.EndTable();
            case TfLiteStridedSliceOptions ss:
                w.StartTable(5);
                w.AddInt32(0, ss.BeginMask);
                w.AddInt32(1, ss.EndMask);
                w.AddInt32(2, ss.EllipsisMask);
                w.AddInt32(3, ss.NewAxisMask);
                w.AddInt32(4, ss.ShrinkAxisMask);
                return w.EndTable();
            case TfLiteBatchMatMulOptions bm:
                w.StartTable(2);
                w.AddBool(0, bm.AdjX);
                w.AddBool(1, bm.AdjY);
                return w.EndTable();
            case TfLiteGeluOptions g:
                w.StartTable(1);
                w.AddBool(0, g.Approximate);
                return w.EndTable();
            default:
                return 0;
        }
    }
}
