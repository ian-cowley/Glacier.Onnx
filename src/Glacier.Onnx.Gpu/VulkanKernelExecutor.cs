using System.Runtime.InteropServices;
using Glacier.Gpu.Engines;

namespace Glacier.Onnx.Gpu;

/// <summary>
/// Real cross-platform Vulkan SPIR-V 1.0 compute executor backed by <see cref="VulkanEngine"/>.
/// Generates SPIR-V 1.0 compute shaders directly into <see cref="uint"/> word modules and
/// executes device-resident storage buffers on real Vulkan hardware without CPU fallbacks.
/// </summary>
internal sealed class VulkanKernelExecutor : IDisposable
{
    private readonly VulkanEngine _engine;
    private readonly VulkanComputePipeline _pipeElemBinary;
    private readonly VulkanComputePipeline _pipeElemUnary;
    private readonly VulkanComputePipeline _pipeGemm;
    private readonly VulkanComputePipeline _pipeConv2D;
    private readonly VulkanComputePipeline _pipeRmsNorm;
    private bool _disposed;

    public string DeviceName => _engine.DeviceInfo.DeviceName;

    public VulkanKernelExecutor()
    {
        _engine = new VulkanEngine();
        _engine.Initialize();

        _pipeElemBinary = _engine.CreateComputePipeline(BuildElemBinarySpirv(), 3, 12);
        _pipeElemUnary = _engine.CreateComputePipeline(BuildElemUnarySpirv(), 2, 12);
        _pipeGemm = _engine.CreateComputePipeline(BuildGemmSpirv(), 4, 36);
        _pipeConv2D = _engine.CreateComputePipeline(BuildConv2DSpirv(), 4, 64);
        _pipeRmsNorm = _engine.CreateComputePipeline(BuildRmsNormSpirv(), 3, 16);
    }

    public VulkanDeviceBuffer AllocFloatBuffer(int floatCount)
        => _engine.AllocateDeviceBuffer<float>(Math.Max(1, floatCount));

    public void UploadFloats(VulkanDeviceBuffer buf, ReadOnlySpan<float> src)
    {
        if (!src.IsEmpty) buf.Upload(src);
    }

    public void DownloadFloats(VulkanDeviceBuffer buf, Span<float> dst)
    {
        if (!dst.IsEmpty) buf.Download(dst);
    }

    public void DispatchElemBinary(VulkanDeviceBuffer a, VulkanDeviceBuffer b, VulkanDeviceBuffer c, int n, int bLen, int op)
    {
        uint gx = (uint)((n + 63) / 64);
        Span<uint> push = [(uint)n, (uint)bLen, (uint)op];
        _engine.DispatchCompute(_pipeElemBinary, [a, b, c], gx, 1, 1, MemoryMarshal.AsBytes(push));
    }

    public void DispatchElemUnary(VulkanDeviceBuffer x, VulkanDeviceBuffer y, int n, int act, float alpha)
    {
        uint gx = (uint)((n + 63) / 64);
        Span<uint> push = [(uint)n, (uint)act, BitConverter.SingleToUInt32Bits(alpha)];
        _engine.DispatchCompute(_pipeElemUnary, [x, y], gx, 1, 1, MemoryMarshal.AsBytes(push));
    }

    public void DispatchGemm(
        VulkanDeviceBuffer a, VulkanDeviceBuffer b, VulkanDeviceBuffer bias, VulkanDeviceBuffer c,
        int m, int k, int n, int transA, int transB,
        float alpha, float beta, int biasLen, int act)
    {
        uint gx = (uint)((n + 15) / 16);
        uint gy = (uint)((m + 15) / 16);
        Span<uint> push =
        [
            (uint)m, (uint)k, (uint)n, (uint)transA,
            (uint)transB, BitConverter.SingleToUInt32Bits(alpha), BitConverter.SingleToUInt32Bits(beta),
            (uint)biasLen, (uint)act
        ];
        _engine.DispatchCompute(_pipeGemm, [a, b, bias, c], gx, gy, 1, MemoryMarshal.AsBytes(push));
    }

    public void DispatchConv2D(
        VulkanDeviceBuffer x, VulkanDeviceBuffer w, VulkanDeviceBuffer bias, VulkanDeviceBuffer y,
        int batch, int inC, int inH, int inW,
        int outC, int kH, int kW, int outH, int outW,
        int sH, int sW, int pT, int pL, int dH, int dW,
        int groups, int hasBias, int act)
    {
        uint gx = (uint)((outW + 15) / 16);
        uint gy = (uint)((outH + 15) / 16);
        uint gz = (uint)(batch * outC);
        Span<uint> push =
        [
            (uint)batch, (uint)inC, (uint)inH, (uint)inW,
            (uint)outC, (uint)kH, (uint)kW, (uint)outH,
            (uint)outW, (uint)sH, (uint)sW, (uint)pT,
            (uint)pL, (uint)dH, (uint)dW,
            (uint)((groups & 0xFFFF) | ((hasBias & 1) << 16) | ((act & 0xFF) << 17))
        ];
        _engine.DispatchCompute(_pipeConv2D, [x, w, bias, y], gx, gy, gz, MemoryMarshal.AsBytes(push));
    }

    public void DispatchRmsNorm(VulkanDeviceBuffer x, VulkanDeviceBuffer scale, VulkanDeviceBuffer y, int outer, int normSize, int scaleLen, float eps)
    {
        Span<uint> push = [(uint)outer, (uint)normSize, (uint)scaleLen, BitConverter.SingleToUInt32Bits(eps)];
        _engine.DispatchCompute(_pipeRmsNorm, [x, scale, y], (uint)outer, 1, 1, MemoryMarshal.AsBytes(push));
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _pipeElemBinary.Dispose();
        _pipeElemUnary.Dispose();
        _pipeGemm.Dispose();
        _pipeConv2D.Dispose();
        _pipeRmsNorm.Dispose();
        _engine.Dispose();
    }

    // Minimal SPIR-V 1.0 builder helper producing spec-compliant structured compute shaders
    private sealed class SpirvBuilder
    {
        private readonly List<uint> _caps = [];
        private readonly List<uint> _exts = [];
        private readonly List<uint> _entry = [];
        private readonly List<uint> _decos = [];
        private readonly List<uint> _types = [];
        private readonly List<uint> _globals = [];
        private readonly List<uint> _body = [];
        private uint _nextId = 1;

        public uint AllocId() => _nextId++;

        public void EmitWord(List<uint> list, ushort op, params uint[] args)
        {
            list.Add((uint)(((args.Length + 1) << 16) | op));
            list.AddRange(args);
        }

        public void EmitString(List<uint> list, ushort op, uint[] prefix, string text, params uint[] suffix)
        {
            byte[] utf8 = System.Text.Encoding.UTF8.GetBytes(text);
            int wordLen = (utf8.Length + 4) / 4;
            uint[] words = new uint[wordLen];
            utf8.CopyTo(MemoryMarshal.AsBytes(words.AsSpan()));
            int total = 1 + prefix.Length + words.Length + suffix.Length;
            list.Add((uint)((total << 16) | op));
            list.AddRange(prefix);
            list.AddRange(words);
            list.AddRange(suffix);
        }

        public void Cap(uint c) => EmitWord(_caps, 17, c); // OpCapability
        public uint Ext(string name) { uint id = AllocId(); EmitString(_exts, 11, [id], name); return id; } // OpExtInstImport

        public void SetupHeader(uint entryId, uint localX, uint localY, uint localZ, uint gidVarId)
        {
            EmitString(_entry, 15, [5 /* GLCompute */, entryId], "main", gidVarId); // OpEntryPoint = 15
            EmitWord(_entry, 16, entryId, 17 /* LocalSize */, localX, localY, localZ); // OpExecutionMode
            EmitWord(_decos, 71, gidVarId, 11 /* BuiltIn */, 28 /* GlobalInvocationId */);
        }

        public uint TypeVoid() { uint id = AllocId(); EmitWord(_types, 19, id); return id; }
        public uint TypeBool() { uint id = AllocId(); EmitWord(_types, 20, id); return id; }
        public uint TypeInt(uint width, uint signed) { uint id = AllocId(); EmitWord(_types, 21, id, width, signed); return id; }
        public uint TypeFloat(uint width) { uint id = AllocId(); EmitWord(_types, 22, id, width); return id; }
        public uint TypeVec(uint compType, uint count) { uint id = AllocId(); EmitWord(_types, 23, id, compType, count); return id; }
        public uint TypeRuntimeArray(uint elemType) { uint id = AllocId(); EmitWord(_types, 29, id, elemType); EmitWord(_decos, 71, id, 6 /* ArrayStride */, 4); return id; }
        public uint TypeFunc(uint retType, params uint[] paramTypes)
        {
            uint id = AllocId();
            uint[] args = new uint[2 + paramTypes.Length];
            args[0] = id; args[1] = retType;
            paramTypes.CopyTo(args, 2);
            EmitWord(_types, 33, args);
            return id;
        }
        public uint TypePointer(uint storageClass, uint type) { uint id = AllocId(); EmitWord(_types, 32, id, storageClass, type); return id; }

        public uint TypeStorageStruct(uint rtArrayType)
        {
            uint id = AllocId();
            EmitWord(_types, 30, id, rtArrayType); // OpTypeStruct
            EmitWord(_decos, 71, id, 3 /* BufferBlock */);
            EmitWord(_decos, 72, id, 0, 35 /* Offset */, 0);
            return id;
        }

        public uint TypePushStruct(int fieldCount, uint uintType)
        {
            uint id = AllocId();
            uint[] args = new uint[1 + fieldCount];
            args[0] = id;
            for (int i = 0; i < fieldCount; i++) args[i + 1] = uintType;
            EmitWord(_types, 30, args);
            EmitWord(_decos, 71, id, 2 /* Block */);
            for (int i = 0; i < fieldCount; i++)
                EmitWord(_decos, 72, id, (uint)i, 35 /* Offset */, (uint)(i * 4));
            return id;
        }

        public uint ConstUInt(uint uintType, uint val) { uint id = AllocId(); EmitWord(_types, 43, uintType, id, val); return id; }
        public uint ConstFloat(uint floatType, float val) { uint id = AllocId(); EmitWord(_types, 43, floatType, id, BitConverter.SingleToUInt32Bits(val)); return id; }
        public uint Var(uint ptrType, uint storageClass)
        {
            uint id = AllocId();
            EmitWord(storageClass == 7 ? _body : _globals, 59, ptrType, id, storageClass);
            return id;
        }

        public void BeginFunction(uint funcId, uint voidType, uint funcType)
        {
            EmitWord(_body, 54 /* OpFunction */, voidType, funcId, 0, funcType);
        }

        public uint AddStorageBuffer(uint structPtrType, uint binding)
        {
            uint v = Var(structPtrType, 2 /* Uniform */);
            EmitWord(_decos, 71, v, 34 /* DescriptorSet */, 0);
            EmitWord(_decos, 71, v, 33 /* Binding */, binding);
            return v;
        }

        public uint Op(ushort opcode, uint resType, params uint[] operands)
        {
            uint id = AllocId();
            uint[] args = new uint[2 + operands.Length];
            args[0] = resType; args[1] = id;
            operands.CopyTo(args, 2);
            EmitWord(_body, opcode, args);
            return id;
        }

        public void OpNoRes(ushort opcode, params uint[] operands) => EmitWord(_body, opcode, operands);

        public uint[] Build(uint glslExt)
        {
            var words = new List<uint>(5 + _caps.Count + _exts.Count + _entry.Count + _decos.Count + _types.Count + _globals.Count + _body.Count);
            words.Add(0x07230203u); // Magic
            words.Add(0x00010000u); // SPIR-V 1.0
            words.Add(0x00474C41u); // Glacier generator ID
            words.Add(_nextId);
            words.Add(0u);
            words.AddRange(_caps);
            words.AddRange(_exts);
            EmitWord(words, 14, 0 /* Logical */, 1 /* GLSL450 */); // OpMemoryModel
            words.AddRange(_entry);
            words.AddRange(_decos);
            words.AddRange(_types);
            words.AddRange(_globals);
            words.AddRange(_body);
            _ = glslExt;
            return [.. words];
        }
    }

    private static uint EmitLoadPushUInt(SpirvBuilder b, uint ptrUIntPush, uint pushVar, uint uintType, uint fieldIdx)
    {
        uint cIdx = b.ConstUInt(uintType, fieldIdx);
        uint ptr = b.Op(65 /* AccessChain */, ptrUIntPush, pushVar, cIdx);
        return b.Op(61 /* Load */, uintType, ptr);
    }

    private static uint EmitLoadStorageFloat(SpirvBuilder b, uint ptrFloatUnif, uint bufVar, uint uintType, uint floatType, uint elemIdx)
    {
        uint cZero = b.ConstUInt(uintType, 0);
        uint ptr = b.Op(65, ptrFloatUnif, bufVar, cZero, elemIdx);
        return b.Op(61, floatType, ptr);
    }

    private static void EmitStoreStorageFloat(SpirvBuilder b, uint ptrFloatUnif, uint bufVar, uint uintType, uint elemIdx, uint val)
    {
        uint cZero = b.ConstUInt(uintType, 0);
        uint ptr = b.Op(65, ptrFloatUnif, bufVar, cZero, elemIdx);
        b.OpNoRes(62 /* Store */, ptr, val);
    }

    internal static uint[] BuildElemBinarySpirv()
    {
        var b = new SpirvBuilder();
        b.Cap(1 /* Shader */);
        uint glsl = b.Ext("GLSL.std.450");
        uint mainId = b.AllocId();

        uint voidT = b.TypeVoid();
        uint boolT = b.TypeBool();
        uint uintT = b.TypeInt(32, 0);
        uint floatT = b.TypeFloat(32);
        uint uvec3T = b.TypeVec(uintT, 3);
        uint rtArrT = b.TypeRuntimeArray(floatT);
        uint sStructT = b.TypeStorageStruct(rtArrT);
        uint pSStruct = b.TypePointer(2, sStructT);
        uint pFloatUnif = b.TypePointer(2, floatT);
        uint pPushStruct = b.TypePushStruct(3, uintT);
        uint pPushVar = b.TypePointer(9 /* PushConstant */, pPushStruct);
        uint pPushUInt = b.TypePointer(9, uintT);
        uint pGid = b.TypePointer(1 /* Input */, uvec3T);
        uint pGidComp = b.TypePointer(1, uintT);
        uint fnType = b.TypeFunc(voidT);

        uint bufA = b.AddStorageBuffer(pSStruct, 0);
        uint bufB = b.AddStorageBuffer(pSStruct, 1);
        uint bufC = b.AddStorageBuffer(pSStruct, 2);
        uint pushVar = b.Var(pPushVar, 9);
        uint gidVar = b.Var(pGid, 1);
        b.SetupHeader(mainId, 64, 1, 1, gidVar);

        uint c0 = b.ConstUInt(uintT, 0);
        uint c1 = b.ConstUInt(uintT, 1);
        uint c2 = b.ConstUInt(uintT, 2);

        b.BeginFunction(mainId, voidT, fnType);
        uint entryLbl = b.AllocId();
        b.OpNoRes(248, entryLbl);

        uint idx = b.Op(61, uintT, b.Op(65, pGidComp, gidVar, c0));
        uint n = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 0);
        uint bLen = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 1);
        uint op = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 2);

        uint inB = b.Op(176 /* ULessThan */, boolT, idx, n);
        uint lWork = b.AllocId(), lEnd = b.AllocId();
        b.OpNoRes(247, lEnd, 0);
        b.OpNoRes(250, inB, lWork, lEnd);
        b.OpNoRes(248, lWork);

        uint av = EmitLoadStorageFloat(b, pFloatUnif, bufA, uintT, floatT, idx);
        uint bIdx = b.Op(169 /* Select */, uintT, b.Op(170, boolT, bLen, c1), c0, b.Op(137 /* UMod */, uintT, idx, bLen));
        uint bv = EmitLoadStorageFloat(b, pFloatUnif, bufB, uintT, floatT, bIdx);

        uint add = b.Op(129, floatT, av, bv);
        uint sub = b.Op(131, floatT, av, bv);
        uint mul = b.Op(133, floatT, av, bv);
        uint div = b.Op(136, floatT, av, bv);

        uint r0 = b.Op(169, floatT, b.Op(170, boolT, op, c0), add, sub);
        uint r1 = b.Op(169, floatT, b.Op(170, boolT, op, c2), mul, div);
        uint res = b.Op(169, floatT, b.Op(176, boolT, op, c2), r0, r1);
        EmitStoreStorageFloat(b, pFloatUnif, bufC, uintT, idx, res);

        b.OpNoRes(249, lEnd);
        b.OpNoRes(248, lEnd);
        b.OpNoRes(253 /* Return */);
        b.OpNoRes(56 /* FunctionEnd */);
        return b.Build(glsl);
    }

    internal static uint[] BuildElemUnarySpirv()
    {
        var b = new SpirvBuilder();
        b.Cap(1);
        uint glsl = b.Ext("GLSL.std.450");
        uint mainId = b.AllocId();

        uint voidT = b.TypeVoid();
        uint boolT = b.TypeBool();
        uint uintT = b.TypeInt(32, 0);
        uint floatT = b.TypeFloat(32);
        uint uvec3T = b.TypeVec(uintT, 3);
        uint rtArrT = b.TypeRuntimeArray(floatT);
        uint sStructT = b.TypeStorageStruct(rtArrT);
        uint pSStruct = b.TypePointer(2, sStructT);
        uint pFloatUnif = b.TypePointer(2, floatT);
        uint pPushStruct = b.TypePushStruct(3, uintT);
        uint pPushVar = b.TypePointer(9, pPushStruct);
        uint pPushUInt = b.TypePointer(9, uintT);
        uint pGid = b.TypePointer(1, uvec3T);
        uint pGidComp = b.TypePointer(1, uintT);
        uint fnType = b.TypeFunc(voidT);

        uint bufX = b.AddStorageBuffer(pSStruct, 0);
        uint bufY = b.AddStorageBuffer(pSStruct, 1);
        uint pushVar = b.Var(pPushVar, 9);
        uint gidVar = b.Var(pGid, 1);
        b.SetupHeader(mainId, 64, 1, 1, gidVar);

        uint c0 = b.ConstUInt(uintT, 0);
        uint c7 = b.ConstUInt(uintT, 7);
        uint f0 = b.ConstFloat(floatT, 0f);
        uint f6 = b.ConstFloat(floatT, 6f);
        uint fHalf = b.ConstFloat(floatT, 0.5f);
        uint f1 = b.ConstFloat(floatT, 1f);
        uint fNeg1 = b.ConstFloat(floatT, -1f);
        uint fGelA = b.ConstFloat(floatT, 0.79788456f);
        uint fGelB = b.ConstFloat(floatT, 0.044715f);

        b.BeginFunction(mainId, voidT, fnType);
        uint entryLbl = b.AllocId();
        b.OpNoRes(248, entryLbl);

        // Must declare Function-scope variables in the first block!
        uint ptrFnFloat = b.TypePointer(7, floatT);
        uint outVar = b.Var(ptrFnFloat, 7);

        uint idx = b.Op(61, uintT, b.Op(65, pGidComp, gidVar, c0));
        uint n = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 0);
        uint act = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 1);
        uint alphaU = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 2);
        uint alphaF = b.Op(124 /* Bitcast */, floatT, alphaU);

        uint inB = b.Op(176, boolT, idx, n);
        uint lWork = b.AllocId(), lEnd = b.AllocId();
        b.OpNoRes(247, lEnd, 0);
        b.OpNoRes(250, inB, lWork, lEnd);
        b.OpNoRes(248, lWork);

        uint xv = EmitLoadStorageFloat(b, pFloatUnif, bufX, uintT, floatT, idx);
        uint isLeaky = b.Op(170, boolT, act, c7);
        uint lLT = b.AllocId(), lLF = b.AllocId(), lLM = b.AllocId();
        b.OpNoRes(247, lLM, 0);
        b.OpNoRes(250, isLeaky, lLT, lLF);
        b.OpNoRes(248, lLT);
        uint leakyRes = b.Op(169, floatT, b.Op(190 /* FOrdGreaterThanEqual */, boolT, xv, f0), xv, b.Op(133, floatT, xv, alphaF));
        b.OpNoRes(62, outVar, leakyRes);
        b.OpNoRes(249, lLM);
        b.OpNoRes(248, lLF);
        uint actRes = EmitApplyActInSubblock(b, glsl, uintT, floatT, boolT, outVar, xv, act, f0, f6, fHalf, f1, fNeg1, fGelA, fGelB);
        b.OpNoRes(62, outVar, actRes);
        b.OpNoRes(249, lLM);
        b.OpNoRes(248, lLM);

        EmitStoreStorageFloat(b, pFloatUnif, bufY, uintT, idx, b.Op(61, floatT, outVar));

        b.OpNoRes(249, lEnd);
        b.OpNoRes(248, lEnd);
        b.OpNoRes(253);
        b.OpNoRes(56);
        return b.Build(glsl);
    }

    private static uint EmitApplyActInSubblock(
        SpirvBuilder b, uint glsl, uint uintT, uint floatT, uint boolT,
        uint tempVar, uint valId, uint actId,
        uint f0, uint f6, uint fHalf, uint f1, uint fNeg1, uint fGelA, uint fGelB)
    {
        // Same logic as EmitApplyAct but reuses caller-hoisted Function variable tempVar (required by SPIR-V spec)
        b.OpNoRes(62, tempVar, valId);

        uint c1 = b.ConstUInt(uintT, 1);
        uint lReluT = b.AllocId(), lReluM = b.AllocId();
        uint condRelu = b.Op(170, boolT, actId, c1);
        b.OpNoRes(247, lReluM, 0);
        b.OpNoRes(250, condRelu, lReluT, lReluM);
        b.OpNoRes(248, lReluT);
        b.OpNoRes(62, tempVar, b.Op(12, floatT, glsl, 40, valId, f0));
        b.OpNoRes(249, lReluM); b.OpNoRes(248, lReluM);

        uint c2 = b.ConstUInt(uintT, 2);
        uint lR6T = b.AllocId(), lR6M = b.AllocId();
        uint condR6 = b.Op(170, boolT, actId, c2);
        b.OpNoRes(247, lR6M, 0);
        b.OpNoRes(250, condR6, lR6T, lR6M);
        b.OpNoRes(248, lR6T);
        b.OpNoRes(62, tempVar, b.Op(12, floatT, glsl, 43, valId, f0, f6));
        b.OpNoRes(249, lR6M); b.OpNoRes(248, lR6M);

        uint c3 = b.ConstUInt(uintT, 3);
        uint lSiluT = b.AllocId(), lSiluM = b.AllocId();
        uint condSilu = b.Op(170, boolT, actId, c3);
        b.OpNoRes(247, lSiluM, 0);
        b.OpNoRes(250, condSilu, lSiluT, lSiluM);
        b.OpNoRes(248, lSiluT);
        uint expNeg = b.Op(12, floatT, glsl, 27, b.Op(127, floatT, valId));
        uint sig = b.Op(136, floatT, f1, b.Op(129, floatT, f1, expNeg));
        b.OpNoRes(62, tempVar, b.Op(133, floatT, valId, sig));
        b.OpNoRes(249, lSiluM); b.OpNoRes(248, lSiluM);

        uint c4 = b.ConstUInt(uintT, 4);
        uint lGeluT = b.AllocId(), lGeluM = b.AllocId();
        uint condGelu = b.Op(170, boolT, actId, c4);
        b.OpNoRes(247, lGeluM, 0);
        b.OpNoRes(250, condGelu, lGeluT, lGeluM);
        b.OpNoRes(248, lGeluT);
        uint v2 = b.Op(133, floatT, valId, valId);
        uint v3 = b.Op(133, floatT, v2, valId);
        uint inner = b.Op(133, floatT, fGelA, b.Op(129, floatT, valId, b.Op(133, floatT, fGelB, v3)));
        uint th = b.Op(12, floatT, glsl, 21, inner);
        b.OpNoRes(62, tempVar, b.Op(133, floatT, b.Op(133, floatT, fHalf, valId), b.Op(129, floatT, f1, th)));
        b.OpNoRes(249, lGeluM); b.OpNoRes(248, lGeluM);

        uint c5 = b.ConstUInt(uintT, 5);
        uint lSigT = b.AllocId(), lSigM = b.AllocId();
        uint condSig = b.Op(170, boolT, actId, c5);
        b.OpNoRes(247, lSigM, 0);
        b.OpNoRes(250, condSig, lSigT, lSigM);
        b.OpNoRes(248, lSigT);
        uint expNegS = b.Op(12, floatT, glsl, 27, b.Op(127, floatT, valId));
        b.OpNoRes(62, tempVar, b.Op(136, floatT, f1, b.Op(129, floatT, f1, expNegS)));
        b.OpNoRes(249, lSigM); b.OpNoRes(248, lSigM);

        uint c6 = b.ConstUInt(uintT, 6);
        uint lTanhT = b.AllocId(), lTanhM = b.AllocId();
        uint condTanh = b.Op(170, boolT, actId, c6);
        b.OpNoRes(247, lTanhM, 0);
        b.OpNoRes(250, condTanh, lTanhT, lTanhM);
        b.OpNoRes(248, lTanhT);
        b.OpNoRes(62, tempVar, b.Op(12, floatT, glsl, 21, valId));
        b.OpNoRes(249, lTanhM); b.OpNoRes(248, lTanhM);

        _ = fNeg1;
        return b.Op(61, floatT, tempVar);
    }

    internal static uint[] BuildGemmSpirv()
    {
        var b = new SpirvBuilder();
        b.Cap(1);
        uint glsl = b.Ext("GLSL.std.450");
        uint mainId = b.AllocId();

        uint voidT = b.TypeVoid();
        uint boolT = b.TypeBool();
        uint uintT = b.TypeInt(32, 0);
        uint floatT = b.TypeFloat(32);
        uint uvec3T = b.TypeVec(uintT, 3);
        uint rtArrT = b.TypeRuntimeArray(floatT);
        uint sStructT = b.TypeStorageStruct(rtArrT);
        uint pSStruct = b.TypePointer(2, sStructT);
        uint pFloatUnif = b.TypePointer(2, floatT);
        uint pPushStruct = b.TypePushStruct(9, uintT);
        uint pPushVar = b.TypePointer(9, pPushStruct);
        uint pPushUInt = b.TypePointer(9, uintT);
        uint pGid = b.TypePointer(1, uvec3T);
        uint pGidComp = b.TypePointer(1, uintT);
        uint fnType = b.TypeFunc(voidT);

        uint bufA = b.AddStorageBuffer(pSStruct, 0);
        uint bufB = b.AddStorageBuffer(pSStruct, 1);
        uint bufBias = b.AddStorageBuffer(pSStruct, 2);
        uint bufC = b.AddStorageBuffer(pSStruct, 3);
        uint pushVar = b.Var(pPushVar, 9);
        uint gidVar = b.Var(pGid, 1);
        b.SetupHeader(mainId, 16, 16, 1, gidVar);

        uint c0 = b.ConstUInt(uintT, 0);
        uint c1 = b.ConstUInt(uintT, 1);
        uint f0 = b.ConstFloat(floatT, 0f);
        uint f6 = b.ConstFloat(floatT, 6f);
        uint fHalf = b.ConstFloat(floatT, 0.5f);
        uint f1 = b.ConstFloat(floatT, 1f);
        uint fNeg1 = b.ConstFloat(floatT, -1f);
        uint fGelA = b.ConstFloat(floatT, 0.79788456f);
        uint fGelB = b.ConstFloat(floatT, 0.044715f);

        b.BeginFunction(mainId, voidT, fnType);
        uint entryLbl = b.AllocId();
        b.OpNoRes(248, entryLbl);

        uint pFnUInt = b.TypePointer(7, uintT);
        uint pFnFloat = b.TypePointer(7, floatT);
        uint kkVar = b.Var(pFnUInt, 7);
        uint accVar = b.Var(pFnFloat, 7);
        uint valVar = b.Var(pFnFloat, 7);
        uint tmpVar = b.Var(pFnFloat, 7);

        uint col = b.Op(61, uintT, b.Op(65, pGidComp, gidVar, c0));
        uint row = b.Op(61, uintT, b.Op(65, pGidComp, gidVar, c1));
        uint m = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 0);
        uint k = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 1);
        uint n = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 2);
        uint transA = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 3);
        uint transB = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 4);
        uint alpha = b.Op(124, floatT, EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 5));
        uint beta = b.Op(124, floatT, EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 6));
        uint biasLen = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 7);
        uint act = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 8);

        uint inB = b.Op(167 /* LogicalAnd */, boolT, b.Op(176, boolT, row, m), b.Op(176, boolT, col, n));
        uint lWork = b.AllocId(), lEnd = b.AllocId();
        b.OpNoRes(247, lEnd, 0);
        b.OpNoRes(250, inB, lWork, lEnd);
        b.OpNoRes(248, lWork);

        b.OpNoRes(62, kkVar, c0);
        b.OpNoRes(62, accVar, f0);
        uint lHead = b.AllocId(), lBody = b.AllocId(), lCont = b.AllocId(), lAfter = b.AllocId();
        b.OpNoRes(249, lHead);
        b.OpNoRes(248, lHead);
        uint kk = b.Op(61, uintT, kkVar);
        uint kkCond = b.Op(176, boolT, kk, k);
        b.OpNoRes(246 /* LoopMerge */, lAfter, lCont, 0);
        b.OpNoRes(250, kkCond, lBody, lAfter);
        b.OpNoRes(248, lBody);

        uint aNormal = b.Op(128 /* IAdd */, uintT, b.Op(132 /* IMul */, uintT, row, k), kk);
        uint aTrans = b.Op(128, uintT, b.Op(132, uintT, kk, m), row);
        uint aIdx = b.Op(169, uintT, b.Op(171 /* INotEqual */, boolT, transA, c0), aTrans, aNormal);
        uint bNormal = b.Op(128, uintT, b.Op(132, uintT, kk, n), col);
        uint bTrans = b.Op(128, uintT, b.Op(132, uintT, col, k), kk);
        uint bIdx = b.Op(169, uintT, b.Op(171, boolT, transB, c0), bTrans, bNormal);

        uint fa = EmitLoadStorageFloat(b, pFloatUnif, bufA, uintT, floatT, aIdx);
        uint fb = EmitLoadStorageFloat(b, pFloatUnif, bufB, uintT, floatT, bIdx);
        uint prod = b.Op(133, floatT, fa, fb);
        b.OpNoRes(62, accVar, b.Op(129, floatT, b.Op(61, floatT, accVar), prod));
        b.OpNoRes(249, lCont);
        b.OpNoRes(248, lCont);
        b.OpNoRes(62, kkVar, b.Op(128, uintT, kk, c1));
        b.OpNoRes(249, lHead);
        b.OpNoRes(248, lAfter);

        uint scaled = b.Op(133, floatT, alpha, b.Op(61, floatT, accVar));
        b.OpNoRes(62, valVar, scaled);

        uint hasB = b.Op(172 /* UGreaterThan */, boolT, biasLen, c0);
        uint lBT = b.AllocId(), lBM = b.AllocId();
        b.OpNoRes(247, lBM, 0);
        b.OpNoRes(250, hasB, lBT, lBM);
        b.OpNoRes(248, lBT);
        uint matIdx = b.Op(128, uintT, b.Op(132, uintT, row, n), col);
        uint biVec = b.Op(169, uintT, b.Op(170, boolT, biasLen, n), col, matIdx);
        uint biIdx = b.Op(169, uintT, b.Op(170, boolT, biasLen, c1), c0, biVec);
        uint bv = EmitLoadStorageFloat(b, pFloatUnif, bufBias, uintT, floatT, biIdx);
        b.OpNoRes(62, valVar, b.Op(129, floatT, b.Op(61, floatT, valVar), b.Op(133, floatT, beta, bv)));
        b.OpNoRes(249, lBM);
        b.OpNoRes(248, lBM);

        uint outV = EmitApplyActInSubblock(b, glsl, uintT, floatT, boolT, tmpVar, b.Op(61, floatT, valVar), act, f0, f6, fHalf, f1, fNeg1, fGelA, fGelB);
        uint cIdx = b.Op(128, uintT, b.Op(132, uintT, row, n), col);
        EmitStoreStorageFloat(b, pFloatUnif, bufC, uintT, cIdx, outV);

        b.OpNoRes(249, lEnd);
        b.OpNoRes(248, lEnd);
        b.OpNoRes(253);
        b.OpNoRes(56);
        return b.Build(glsl);
    }

    internal static uint[] BuildConv2DSpirv()
    {
        var b = new SpirvBuilder();
        b.Cap(1);
        uint glsl = b.Ext("GLSL.std.450");
        uint mainId = b.AllocId();

        uint voidT = b.TypeVoid();
        uint boolT = b.TypeBool();
        uint uintT = b.TypeInt(32, 0);
        uint intT = b.TypeInt(32, 1);
        uint floatT = b.TypeFloat(32);
        uint uvec3T = b.TypeVec(uintT, 3);
        uint rtArrT = b.TypeRuntimeArray(floatT);
        uint sStructT = b.TypeStorageStruct(rtArrT);
        uint pSStruct = b.TypePointer(2, sStructT);
        uint pFloatUnif = b.TypePointer(2, floatT);
        uint pPushStruct = b.TypePushStruct(16, uintT);
        uint pPushVar = b.TypePointer(9, pPushStruct);
        uint pPushUInt = b.TypePointer(9, uintT);
        uint pGid = b.TypePointer(1, uvec3T);
        uint pGidComp = b.TypePointer(1, uintT);
        uint fnType = b.TypeFunc(voidT);

        uint bufX = b.AddStorageBuffer(pSStruct, 0);
        uint bufW = b.AddStorageBuffer(pSStruct, 1);
        uint bufBias = b.AddStorageBuffer(pSStruct, 2);
        uint bufY = b.AddStorageBuffer(pSStruct, 3);
        uint pushVar = b.Var(pPushVar, 9);
        uint gidVar = b.Var(pGid, 1);
        b.SetupHeader(mainId, 16, 16, 1, gidVar);

        uint c0 = b.ConstUInt(uintT, 0);
        uint c1 = b.ConstUInt(uintT, 1);
        uint c2 = b.ConstUInt(uintT, 2);
        uint cMask16 = b.ConstUInt(uintT, 0xFFFFu);
        uint cMask8 = b.ConstUInt(uintT, 0xFFu);
        uint c16 = b.ConstUInt(uintT, 16);
        uint c17 = b.ConstUInt(uintT, 17);
        uint i0 = b.ConstUInt(intT, 0);
        uint f0 = b.ConstFloat(floatT, 0f);
        uint f6 = b.ConstFloat(floatT, 6f);
        uint fHalf = b.ConstFloat(floatT, 0.5f);
        uint f1 = b.ConstFloat(floatT, 1f);
        uint fNeg1 = b.ConstFloat(floatT, -1f);
        uint fGelA = b.ConstFloat(floatT, 0.79788456f);
        uint fGelB = b.ConstFloat(floatT, 0.044715f);

        b.BeginFunction(mainId, voidT, fnType);
        uint entryLbl = b.AllocId();
        b.OpNoRes(248, entryLbl);

        uint pFnUInt = b.TypePointer(7, uintT);
        uint pFnFloat = b.TypePointer(7, floatT);
        uint icVar = b.Var(pFnUInt, 7);
        uint khVar = b.Var(pFnUInt, 7);
        uint kwVar = b.Var(pFnUInt, 7);
        uint sumVar = b.Var(pFnFloat, 7);
        uint tmpVar = b.Var(pFnFloat, 7);

        uint ow = b.Op(61, uintT, b.Op(65, pGidComp, gidVar, c0));
        uint oh = b.Op(61, uintT, b.Op(65, pGidComp, gidVar, c1));
        uint nc = b.Op(61, uintT, b.Op(65, pGidComp, gidVar, c2));

        uint batch = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 0);
        uint inC = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 1);
        uint inH = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 2);
        uint inW = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 3);
        uint outC = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 4);
        uint kH = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 5);
        uint kW = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 6);
        uint outH = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 7);
        uint outW = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 8);
        uint sH = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 9);
        uint sW = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 10);
        uint pT = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 11);
        uint pL = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 12);
        uint dH = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 13);
        uint dW = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 14);
        uint flags = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 15);

        uint oc = b.Op(137, uintT, nc, outC);
        uint ni = b.Op(134 /* UDiv */, uintT, nc, outC);
        uint valid = b.Op(167, boolT,
            b.Op(167, boolT, b.Op(176, boolT, ow, outW), b.Op(176, boolT, oh, outH)),
            b.Op(176, boolT, ni, batch));

        uint lWork = b.AllocId(), lEnd = b.AllocId();
        b.OpNoRes(247, lEnd, 0);
        b.OpNoRes(250, valid, lWork, lEnd);
        b.OpNoRes(248, lWork);

        uint groups = b.Op(199 /* BitwiseAnd */, uintT, flags, cMask16);
        uint hasBias = b.Op(199, uintT, b.Op(194 /* ShiftRightLogical */, uintT, flags, c16), c1);
        uint act = b.Op(199, uintT, b.Op(194, uintT, flags, c17), cMask8);
        uint outCPerG = b.Op(134, uintT, outC, groups);
        uint inCPerG = b.Op(134, uintT, inC, groups);
        uint g = b.Op(134, uintT, oc, outCPerG);
        uint inCStart = b.Op(132, uintT, g, inCPerG);

        b.OpNoRes(62, sumVar, f0);
        uint lBT = b.AllocId(), lBM = b.AllocId();
        uint hasBiasCond = b.Op(171, boolT, hasBias, c0);
        b.OpNoRes(247, lBM, 0);
        b.OpNoRes(250, hasBiasCond, lBT, lBM);
        b.OpNoRes(248, lBT);
        b.OpNoRes(62, sumVar, EmitLoadStorageFloat(b, pFloatUnif, bufBias, uintT, floatT, oc));
        b.OpNoRes(249, lBM); b.OpNoRes(248, lBM);

        // ic loop
        b.OpNoRes(62, icVar, c0);
        uint lIcH = b.AllocId(), lIcB = b.AllocId(), lIcC = b.AllocId(), lIcE = b.AllocId();
        b.OpNoRes(249, lIcH); b.OpNoRes(248, lIcH);
        uint ic = b.Op(61, uintT, icVar);
        uint icCond = b.Op(176, boolT, ic, inCPerG);
        b.OpNoRes(246, lIcE, lIcC, 0);
        b.OpNoRes(250, icCond, lIcB, lIcE);
        b.OpNoRes(248, lIcB);
        uint cIdx = b.Op(128, uintT, inCStart, ic);

        // kh loop
        b.OpNoRes(62, khVar, c0);
        uint lKhH = b.AllocId(), lKhB = b.AllocId(), lKhC = b.AllocId(), lKhE = b.AllocId();
        b.OpNoRes(249, lKhH); b.OpNoRes(248, lKhH);
        uint kh = b.Op(61, uintT, khVar);
        uint khCond = b.Op(176, boolT, kh, kH);
        b.OpNoRes(246, lKhE, lKhC, 0);
        b.OpNoRes(250, khCond, lKhB, lKhE);
        b.OpNoRes(248, lKhB);
        uint ih = b.Op(130 /* ISub */, intT, b.Op(124, intT, b.Op(128, uintT, b.Op(132, uintT, oh, sH), b.Op(132, uintT, kh, dH))), b.Op(124, intT, pT));
        uint ihOk = b.Op(167, boolT, b.Op(175 /* SGreaterThanEqual */, boolT, ih, i0), b.Op(177 /* SLessThan */, boolT, ih, b.Op(124, intT, inH)));
        uint lIhT = b.AllocId(), lIhM = b.AllocId();
        b.OpNoRes(247, lIhM, 0);
        b.OpNoRes(250, ihOk, lIhT, lIhM);
        b.OpNoRes(248, lIhT);

        // kw loop
        b.OpNoRes(62, kwVar, c0);
        uint lKwH = b.AllocId(), lKwB = b.AllocId(), lKwC = b.AllocId(), lKwE = b.AllocId();
        b.OpNoRes(249, lKwH); b.OpNoRes(248, lKwH);
        uint kw = b.Op(61, uintT, kwVar);
        uint kwCond = b.Op(176, boolT, kw, kW);
        b.OpNoRes(246, lKwE, lKwC, 0);
        b.OpNoRes(250, kwCond, lKwB, lKwE);
        b.OpNoRes(248, lKwB);
        uint iw = b.Op(130, intT, b.Op(124, intT, b.Op(128, uintT, b.Op(132, uintT, ow, sW), b.Op(132, uintT, kw, dW))), b.Op(124, intT, pL));
        uint iwOk = b.Op(167, boolT, b.Op(175, boolT, iw, i0), b.Op(177, boolT, iw, b.Op(124, intT, inW)));
        uint lIwT = b.AllocId(), lIwM = b.AllocId();
        b.OpNoRes(247, lIwM, 0);
        b.OpNoRes(250, iwOk, lIwT, lIwM);
        b.OpNoRes(248, lIwT);

        uint xIdx = b.Op(128, uintT, b.Op(132, uintT, b.Op(128, uintT, b.Op(132, uintT, b.Op(128, uintT, b.Op(132, uintT, ni, inC), cIdx), inH), b.Op(124, uintT, ih)), inW), b.Op(124, uintT, iw));
        uint wIdx = b.Op(128, uintT, b.Op(132, uintT, b.Op(128, uintT, b.Op(132, uintT, b.Op(128, uintT, b.Op(132, uintT, oc, inCPerG), ic), kH), kh), kW), kw);
        uint xv = EmitLoadStorageFloat(b, pFloatUnif, bufX, uintT, floatT, xIdx);
        uint wv = EmitLoadStorageFloat(b, pFloatUnif, bufW, uintT, floatT, wIdx);
        b.OpNoRes(62, sumVar, b.Op(129, floatT, b.Op(61, floatT, sumVar), b.Op(133, floatT, xv, wv)));
        b.OpNoRes(249, lIwM); b.OpNoRes(248, lIwM);
        b.OpNoRes(249, lKwC); b.OpNoRes(248, lKwC);
        b.OpNoRes(62, kwVar, b.Op(128, uintT, kw, c1));
        b.OpNoRes(249, lKwH); b.OpNoRes(248, lKwE);

        b.OpNoRes(249, lIhM); b.OpNoRes(248, lIhM);
        b.OpNoRes(249, lKhC); b.OpNoRes(248, lKhC);
        b.OpNoRes(62, khVar, b.Op(128, uintT, kh, c1));
        b.OpNoRes(249, lKhH); b.OpNoRes(248, lKhE);

        b.OpNoRes(249, lIcC); b.OpNoRes(248, lIcC);
        b.OpNoRes(62, icVar, b.Op(128, uintT, ic, c1));
        b.OpNoRes(249, lIcH); b.OpNoRes(248, lIcE);

        uint outV = EmitApplyActInSubblock(b, glsl, uintT, floatT, boolT, tmpVar, b.Op(61, floatT, sumVar), act, f0, f6, fHalf, f1, fNeg1, fGelA, fGelB);
        uint yIdx = b.Op(128, uintT, b.Op(132, uintT, b.Op(128, uintT, b.Op(132, uintT, nc, outH), oh), outW), ow);
        EmitStoreStorageFloat(b, pFloatUnif, bufY, uintT, yIdx, outV);

        b.OpNoRes(249, lEnd); b.OpNoRes(248, lEnd);
        b.OpNoRes(253); b.OpNoRes(56);
        return b.Build(glsl);
    }

    internal static uint[] BuildRmsNormSpirv()
    {
        var b = new SpirvBuilder();
        b.Cap(1);
        uint glsl = b.Ext("GLSL.std.450");
        uint mainId = b.AllocId();

        uint voidT = b.TypeVoid();
        uint boolT = b.TypeBool();
        uint uintT = b.TypeInt(32, 0);
        uint floatT = b.TypeFloat(32);
        uint uvec3T = b.TypeVec(uintT, 3);
        uint rtArrT = b.TypeRuntimeArray(floatT);
        uint sStructT = b.TypeStorageStruct(rtArrT);
        uint pSStruct = b.TypePointer(2, sStructT);
        uint pFloatUnif = b.TypePointer(2, floatT);
        uint pPushStruct = b.TypePushStruct(4, uintT);
        uint pPushVar = b.TypePointer(9, pPushStruct);
        uint pPushUInt = b.TypePointer(9, uintT);
        uint pGid = b.TypePointer(1, uvec3T);
        uint pGidComp = b.TypePointer(1, uintT);
        uint fnType = b.TypeFunc(voidT);

        uint bufX = b.AddStorageBuffer(pSStruct, 0);
        uint bufS = b.AddStorageBuffer(pSStruct, 1);
        uint bufY = b.AddStorageBuffer(pSStruct, 2);
        uint pushVar = b.Var(pPushVar, 9);
        uint gidVar = b.Var(pGid, 1);
        b.SetupHeader(mainId, 1, 1, 1, gidVar);

        uint c0 = b.ConstUInt(uintT, 0);
        uint c1 = b.ConstUInt(uintT, 1);
        uint f0 = b.ConstFloat(floatT, 0f);

        b.BeginFunction(mainId, voidT, fnType);
        uint entryLbl = b.AllocId();
        b.OpNoRes(248, entryLbl);

        uint pFnUInt = b.TypePointer(7, uintT);
        uint pFnFloat = b.TypePointer(7, floatT);
        uint iVar = b.Var(pFnUInt, 7);
        uint sumVar = b.Var(pFnFloat, 7);

        uint row = b.Op(61, uintT, b.Op(65, pGidComp, gidVar, c0));
        uint outer = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 0);
        uint normSize = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 1);
        uint scaleLen = EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 2);
        uint eps = b.Op(124, floatT, EmitLoadPushUInt(b, pPushUInt, pushVar, uintT, 3));

        uint lWork = b.AllocId(), lEnd = b.AllocId();
        uint rowCond = b.Op(176, boolT, row, outer);
        b.OpNoRes(247, lEnd, 0);
        b.OpNoRes(250, rowCond, lWork, lEnd);
        b.OpNoRes(248, lWork);

        uint baseOff = b.Op(132, uintT, row, normSize);
        b.OpNoRes(62, iVar, c0);
        b.OpNoRes(62, sumVar, f0);
        uint lH1 = b.AllocId(), lB1 = b.AllocId(), lC1 = b.AllocId(), lE1 = b.AllocId();
        b.OpNoRes(249, lH1); b.OpNoRes(248, lH1);
        uint i1 = b.Op(61, uintT, iVar);
        uint i1Cond = b.Op(176, boolT, i1, normSize);
        b.OpNoRes(246, lE1, lC1, 0);
        b.OpNoRes(250, i1Cond, lB1, lE1);
        b.OpNoRes(248, lB1);
        uint xv = EmitLoadStorageFloat(b, pFloatUnif, bufX, uintT, floatT, b.Op(128, uintT, baseOff, i1));
        b.OpNoRes(62, sumVar, b.Op(129, floatT, b.Op(61, floatT, sumVar), b.Op(133, floatT, xv, xv)));
        b.OpNoRes(249, lC1); b.OpNoRes(248, lC1);
        b.OpNoRes(62, iVar, b.Op(128, uintT, i1, c1));
        b.OpNoRes(249, lH1); b.OpNoRes(248, lE1);

        uint meanSq = b.Op(136, floatT, b.Op(61, floatT, sumVar), b.Op(112 /* ConvertUToF */, floatT, normSize));
        uint invRms = b.Op(12, floatT, glsl, 32 /* InverseSqrt */, b.Op(129, floatT, meanSq, eps));

        b.OpNoRes(62, iVar, c0);
        uint lH2 = b.AllocId(), lB2 = b.AllocId(), lC2 = b.AllocId(), lE2 = b.AllocId();
        b.OpNoRes(249, lH2); b.OpNoRes(248, lH2);
        uint i2 = b.Op(61, uintT, iVar);
        uint i2Cond = b.Op(176, boolT, i2, normSize);
        b.OpNoRes(246, lE2, lC2, 0);
        b.OpNoRes(250, i2Cond, lB2, lE2);
        b.OpNoRes(248, lB2);
        uint idx2 = b.Op(128, uintT, baseOff, i2);
        uint x2 = EmitLoadStorageFloat(b, pFloatUnif, bufX, uintT, floatT, idx2);
        uint scIdx = b.Op(169, uintT, b.Op(170, boolT, scaleLen, c1), c0, b.Op(137, uintT, i2, scaleLen));
        uint sc = EmitLoadStorageFloat(b, pFloatUnif, bufS, uintT, floatT, scIdx);
        EmitStoreStorageFloat(b, pFloatUnif, bufY, uintT, idx2, b.Op(133, floatT, b.Op(133, floatT, x2, invRms), sc));
        b.OpNoRes(249, lC2); b.OpNoRes(248, lC2);
        b.OpNoRes(62, iVar, b.Op(128, uintT, i2, c1));
        b.OpNoRes(249, lH2); b.OpNoRes(248, lE2);

        b.OpNoRes(249, lEnd); b.OpNoRes(248, lEnd);
        b.OpNoRes(253); b.OpNoRes(56);
        return b.Build(glsl);
    }
}
