using System.Runtime.InteropServices;
using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Runtime;

/// <summary>
/// Non-allocating view over managed tensor memory for zero-copy <see cref="GraphSession"/> I/O
/// across <c>Glacier.Vision</c>, <c>Glacier.Mobile</c>, and GPU backends.
/// </summary>
public readonly struct RuntimeTensorView
{
    private readonly ReadOnlyMemory<float> _floatMem;
    private readonly ReadOnlyMemory<byte> _byteMem;
    private readonly ReadOnlyMemory<Half> _halfMem;
    private readonly ReadOnlyMemory<ushort> _ushortMem;
    private readonly ReadOnlyMemory<long> _int64Mem;
    private readonly ReadOnlyMemory<int> _int32Mem;

    public GlacierDataType DataType { get; }
    public ReadOnlyMemory<long> Shape { get; }
    public int ElementCount { get; }

    private RuntimeTensorView(
        GlacierDataType dt,
        ReadOnlyMemory<long> shape,
        int elementCount,
        ReadOnlyMemory<float> floatMem = default,
        ReadOnlyMemory<byte> byteMem = default,
        ReadOnlyMemory<Half> halfMem = default,
        ReadOnlyMemory<ushort> ushortMem = default,
        ReadOnlyMemory<long> int64Mem = default,
        ReadOnlyMemory<int> int32Mem = default)
    {
        DataType = dt;
        Shape = shape;
        ElementCount = elementCount;
        _floatMem = floatMem;
        _byteMem = byteMem;
        _halfMem = halfMem;
        _ushortMem = ushortMem;
        _int64Mem = int64Mem;
        _int32Mem = int32Mem;
    }

    public static RuntimeTensorView FromFloats(ReadOnlyMemory<float> data, ReadOnlyMemory<long> shape)
        => new(GlacierDataType.Float32, shape, data.Length, floatMem: data);

    public static RuntimeTensorView FromPlanarSpan(float[] nchwBacking, int elementCount, ReadOnlyMemory<long> shape)
        => new(GlacierDataType.Float32, shape, elementCount, floatMem: nchwBacking.AsMemory(0, elementCount));

    public static RuntimeTensorView FromHalfs(ReadOnlyMemory<Half> data, ReadOnlyMemory<long> shape)
        => new(GlacierDataType.Float16, shape, data.Length, halfMem: data);

    public static RuntimeTensorView FromBFloat16Bits(ReadOnlyMemory<ushort> data, ReadOnlyMemory<long> shape)
        => new(GlacierDataType.BFloat16, shape, data.Length, ushortMem: data);

    public static RuntimeTensorView FromBytes(GlacierDataType dataType, ReadOnlyMemory<byte> data, ReadOnlyMemory<long> shape, int elementCount = -1)
    {
        if (elementCount < -1)
        {
            throw new ArgumentOutOfRangeException(nameof(elementCount), elementCount, "Element count must be -1 or non-negative.");
        }
        int resolvedCount = elementCount >= 0 ? elementCount : data.Length;
        if (elementCount >= 0)
        {
            long requiredBytes = dataType.ComputeStorageBytes(resolvedCount);
            if (requiredBytes > data.Length)
            {
                throw new ArgumentException($"Byte buffer ({data.Length} B) is smaller than required {requiredBytes} B for {resolvedCount} {dataType} elements.", nameof(data));
            }
        }
        return new(dataType, shape, resolvedCount, byteMem: data);
    }

    public static RuntimeTensorView FromInt64s(ReadOnlyMemory<long> data, ReadOnlyMemory<long> shape)
        => new(GlacierDataType.Int64, shape, data.Length, int64Mem: data);

    public static RuntimeTensorView FromInt32s(ReadOnlyMemory<int> data, ReadOnlyMemory<long> shape)
        => new(GlacierDataType.Int32, shape, data.Length, int32Mem: data);

    public static RuntimeTensorView FromRuntimeTensor(RuntimeTensor t)
    {
        int count = checked((int)t.ElementCount);
        return t.DataType switch
        {
            GlacierDataType.Float32 => FromFloats(t.FloatData.AsMemory(0, count), t.Shape),
            GlacierDataType.Float16 => FromHalfs(t.HalfData.AsMemory(0, count), t.Shape),
            GlacierDataType.BFloat16 => FromBFloat16Bits(t.UShortData.AsMemory(0, count), t.Shape),
            GlacierDataType.Int64 => FromInt64s(t.Int64Data.AsMemory(0, count), t.Shape),
            GlacierDataType.Int32 => FromInt32s(t.Int32Data.AsMemory(0, count), t.Shape),
            _ => FromBytes(t.DataType, t.ByteData.AsMemory(0, checked((int)t.DataType.ComputeStorageBytes(count))), t.Shape, count)
        };
    }

    public ReadOnlySpan<float> AsFloatSpan() => _floatMem.Span;
    public ReadOnlySpan<byte> AsByteSpan() => _byteMem.Span;
    public ReadOnlySpan<Half> AsHalfSpan() => _halfMem.Span;
    public ReadOnlySpan<ushort> AsBFloat16Span() => _ushortMem.Span;
    public ReadOnlySpan<long> AsInt64Span() => _int64Mem.Span;
    public ReadOnlySpan<int> AsInt32Span() => _int32Mem.Span;

    public void CopyTo(RuntimeTensor dst, BufferPool? pool = null, int slotId = -1)
    {
        dst.ResetForShape(DataType, Shape.Span, pool, slotId);
        switch (DataType)
        {
            case GlacierDataType.Float32:
                _floatMem.Span.CopyTo(dst.FloatSpan);
                break;
            case GlacierDataType.Float16:
                _halfMem.Span.CopyTo(dst.HalfSpan);
                break;
            case GlacierDataType.BFloat16:
                _ushortMem.Span.CopyTo(dst.UShortSpan);
                break;
            case GlacierDataType.Int64:
                _int64Mem.Span.CopyTo(dst.Int64Span);
                break;
            case GlacierDataType.Int32:
                _int32Mem.Span.CopyTo(dst.Int32Span);
                break;
            default:
                _byteMem.Span.CopyTo(dst.ByteSpan);
                break;
        }
    }
}

/// <summary>
/// Named tensor view pair for zero-allocation <see cref="GraphSession.Run(ReadOnlySpan{NamedTensorView}, Span{NamedTensorView}, ExecutionWorkspace?)"/>.
/// </summary>
public readonly record struct NamedTensorView(string Name, RuntimeTensorView Tensor);

/// <summary>
/// Reusable per-thread / per-session execution workspace containing pre-allocated tensor slots,
/// pooled activation buffers, and scratch arrays for 0 B steady-state inference.
/// </summary>
public sealed class ExecutionWorkspace
{
    private readonly ExecutionPlan _plan;
    private readonly BufferPool _pool = new();
    private readonly BufferPool _ioPool = new();
    private readonly RuntimeTensor?[] _slots;
    private readonly RuntimeTensor[] _ownedSlotTensors;
    private readonly RuntimeTensor?[][] _stepInputs;
    private readonly RuntimeTensor?[][] _stepOutputs;
    private float[] _scratchIm2Col = [];

    internal BufferPool Pool => _pool;

    internal ExecutionWorkspace(ExecutionPlan plan, IReadOnlyDictionary<string, RuntimeTensor> initializers)
    {
        _plan = plan;
        int total = plan.TotalUnifiedSlots;
        _slots = new RuntimeTensor?[total];
        _ownedSlotTensors = new RuntimeTensor[total];
        for (int i = 0; i < total; i++)
        {
            _ownedSlotTensors[i] = new RuntimeTensor();
        }

        foreach (var kvp in initializers)
        {
            if (plan.UnifiedSlotByName.TryGetValue(kvp.Key, out int idx))
            {
                _slots[idx] = kvp.Value;
            }
        }

        int steps = plan.TopologicalOrder.Count;
        _stepInputs = new RuntimeTensor?[steps][];
        _stepOutputs = new RuntimeTensor?[steps][];
        for (int s = 0; s < steps; s++)
        {
            _stepInputs[s] = new RuntimeTensor?[plan.StepInputSlots[s].Length];
            _stepOutputs[s] = new RuntimeTensor?[Math.Max(1, plan.StepOutputSlots[s].Length)];
        }
    }

    internal void BindExternalInput(int slotIdx, RuntimeTensor tensor)
    {
        _slots[slotIdx] = tensor;
    }

    internal void BindExternalInputView(int slotIdx, in RuntimeTensorView view)
    {
        var rt = _ownedSlotTensors[slotIdx];
        view.CopyTo(rt, slotIdx < _plan.TotalBufferSlots ? _pool : _ioPool, slotIdx);
        _slots[slotIdx] = rt;
    }

    internal RuntimeTensor EnsureInputSlotTensor(int slotIdx, GlacierDataType dt, ReadOnlySpan<long> shape)
    {
        var rt = _ownedSlotTensors[slotIdx];
        rt.ResetForShape(dt, shape, slotIdx < _plan.TotalBufferSlots ? _pool : _ioPool, slotIdx);
        _slots[slotIdx] = rt;
        return rt;
    }

    internal RuntimeTensor RentOutputTensor(int slotIdx, GlacierDataType dt, ReadOnlySpan<long> shape)
    {
        var rt = _ownedSlotTensors[slotIdx];
        rt.ResetForShape(dt, shape, slotIdx < _plan.TotalBufferSlots ? _pool : _ioPool, slotIdx);
        _slots[slotIdx] = rt;
        return rt;
    }

    internal RuntimeTensor?[] PrepareStepInputs(int step)
    {
        int[] indices = _plan.StepInputSlots[step];
        var arr = _stepInputs[step];
        for (int i = 0; i < indices.Length; i++)
        {
            int idx = indices[i];
            if (idx < 0)
            {
                arr[i] = null;
            }
            else
            {
                var t = _slots[idx];
                if (t is null)
                {
                    var node = _plan.TopologicalOrder[step];
                    throw new KeyNotFoundException($"Missing tensor '{node.Inputs[i]}' required by node '{node.Name}' ({node.OpType}).");
                }
                arr[i] = t;
            }
        }
        return arr;
    }

    internal RuntimeTensor?[] GetStepOutputBuffer(int step)
    {
        var arr = _stepOutputs[step];
        Array.Clear(arr);
        return arr;
    }

    internal void BindStepOutputs(int step, RuntimeTensor?[] outputs)
    {
        int[] outIndices = _plan.StepOutputSlots[step];
        for (int i = 0; i < outIndices.Length && i < outputs.Length; i++)
        {
            int idx = outIndices[i];
            if (idx >= 0 && outputs[i] is { } rt)
            {
                _slots[idx] = rt;
            }
        }
    }

    internal RuntimeTensor? GetSlotTensor(int slotIdx)
        => slotIdx >= 0 && slotIdx < _slots.Length ? _slots[slotIdx] : null;

    internal Span<float> RentScratchFloats(int count)
    {
        if (_scratchIm2Col.Length < count)
        {
            _scratchIm2Col = new float[count];
        }
        return _scratchIm2Col.AsSpan(0, count);
    }
}
