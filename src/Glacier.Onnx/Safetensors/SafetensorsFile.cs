using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using Glacier.Onnx.Ir;

namespace Glacier.Onnx.Safetensors;

/// <summary>
/// Pure C# Native AOT .safetensors reader and writer using Utf8JsonReader / Utf8JsonWriter (zero reflection).
/// </summary>
public static class SafetensorsFile
{
    public static void WriteFile(string path, IReadOnlyDictionary<string, GlacierTensor> tensors, IReadOnlyDictionary<string, string>? metadata = null)
    {
        byte[] bytes = Write(tensors, metadata);
        File.WriteAllBytes(path, bytes);
    }

    public static byte[] Write(IReadOnlyDictionary<string, GlacierTensor> tensors, IReadOnlyDictionary<string, string>? metadata = null)
    {
        var ordered = tensors.OrderBy(static k => k.Key, StringComparer.Ordinal).ToList();

        using var jsonMs = new MemoryStream();
        using (var jw = new Utf8JsonWriter(jsonMs))
        {
            jw.WriteStartObject();
            if (metadata is { Count: > 0 })
            {
                jw.WritePropertyName("__metadata__");
                jw.WriteStartObject();
                foreach (var kvp in metadata.OrderBy(static m => m.Key, StringComparer.Ordinal))
                {
                    jw.WriteString(kvp.Key, kvp.Value);
                }
                jw.WriteEndObject();
            }

            long offset = 0;
            foreach (var kvp in ordered)
            {
                var t = kvp.Value;
                long len = t.RawData.LongLength;
                jw.WritePropertyName(kvp.Key);
                jw.WriteStartObject();
                jw.WriteString("dtype", t.DataType.ToSafetensorsDType());
                jw.WritePropertyName("shape");
                jw.WriteStartArray();
                foreach (long dim in t.Shape)
                {
                    jw.WriteNumberValue(dim);
                }
                jw.WriteEndArray();
                jw.WritePropertyName("data_offsets");
                jw.WriteStartArray();
                jw.WriteNumberValue(offset);
                jw.WriteNumberValue(offset + len);
                jw.WriteEndArray();
                jw.WriteEndObject();
                offset += len;
            }
            jw.WriteEndObject();
        }

        byte[] headerBytes = jsonMs.ToArray();
        int pad = (8 - (headerBytes.Length % 8)) % 8;
        int paddedHeaderLen = headerBytes.Length + pad;
        long dataBytesTotal = ordered.Sum(static kvp => kvp.Value.RawData.LongLength);

        byte[] result = new byte[8 + paddedHeaderLen + dataBytesTotal];
        BinaryPrimitives.WriteUInt64LittleEndian(result.AsSpan(0, 8), (ulong)paddedHeaderLen);
        headerBytes.CopyTo(result.AsSpan(8));
        for (int i = 0; i < pad; i++)
        {
            result[8 + headerBytes.Length + i] = (byte)' ';
        }

        int pos = 8 + paddedHeaderLen;
        foreach (var kvp in ordered)
        {
            byte[] raw = kvp.Value.RawData;
            raw.CopyTo(result.AsSpan(pos));
            pos += raw.Length;
        }
        return result;
    }

    public static (Dictionary<string, GlacierTensor> Tensors, Dictionary<string, string> Metadata) ReadFile(string path)
    {
        var fi = new FileInfo(path);
        if (fi.Exists && fi.Length > 64 * 1024 * 1024)
        {
            // Large safetensors: read header and copy/map without single >2GB byte[] array limit
            var store = new MemoryMappedTensorStore(path);
            try
            {
                return ReadFromMappedStore(store, transferOwnershipToFirstTensor: false);
            }
            finally
            {
                store.Dispose();
            }
        }
        return Read(File.ReadAllBytes(path));
    }

    /// <summary>
    /// Opens a large (&gt;2 GB) <c>.safetensors</c> file via memory mapping so tensor weights stay backed on disk
    /// without copying the whole file into managed arrays. Caller owns the returned <see cref="MemoryMappedTensorStore"/>.
    /// </summary>
    public static (Dictionary<string, GlacierTensor> Tensors, Dictionary<string, string> Metadata, MemoryMappedTensorStore Store) ReadMappedFile(string path)
    {
        var store = new MemoryMappedTensorStore(path);
        try
        {
            var (tensors, meta) = ReadFromMappedStore(store, transferOwnershipToFirstTensor: true);
            return (tensors, meta, store);
        }
        catch
        {
            store.Dispose();
            throw;
        }
    }

    private static (Dictionary<string, GlacierTensor> Tensors, Dictionary<string, string> Metadata) ReadFromMappedStore(
        MemoryMappedTensorStore store,
        bool transferOwnershipToFirstTensor)
    {
        if (store.Length < 8)
        {
            throw new InvalidDataException("Safetensors payload is smaller than 8-byte header.");
        }

        ReadOnlySpan<byte> lenSpan = store.GetSpan(0, 8);
        ulong headerLenU64 = BinaryPrimitives.ReadUInt64LittleEndian(lenSpan);
        if (headerLenU64 > (ulong)(store.Length - 8) || headerLenU64 > int.MaxValue)
        {
            throw new InvalidDataException($"Invalid Safetensors header length: {headerLenU64}");
        }

        int headerLen = (int)headerLenU64;
        ReadOnlySpan<byte> headerSpan = store.GetSpan(8, headerLen);
        long bodyBase = 8L + headerLen;
        long bodyLen = store.Length - bodyBase;

        var tensors = new Dictionary<string, GlacierTensor>(StringComparer.Ordinal);
        var metadata = new Dictionary<string, string>(StringComparer.Ordinal);

        var reader = new Utf8JsonReader(headerSpan);
        if (!reader.Read() || reader.TokenType != JsonTokenType.StartObject)
        {
            throw new InvalidDataException("Safetensors header must be a JSON object.");
        }

        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName)
            {
                throw new InvalidDataException("Expected property name in Safetensors header.");
            }
            string key = reader.GetString()!;
            if (!reader.Read() || reader.TokenType != JsonTokenType.StartObject)
            {
                throw new InvalidDataException($"Expected object for Safetensors entry '{key}'.");
            }

            if (key == "__metadata__")
            {
                while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
                {
                    string mk = reader.GetString()!;
                    reader.Read();
                    metadata[mk] = reader.GetString() ?? string.Empty;
                }
                continue;
            }

            string dtype = "F32";
            var shape = new List<long>();
            long beginOffset = 0;
            long endOffset = 0;

            while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
            {
                string prop = reader.GetString()!;
                reader.Read();
                switch (prop)
                {
                    case "dtype":
                        dtype = reader.GetString() ?? "F32";
                        break;
                    case "shape":
                        if (reader.TokenType == JsonTokenType.StartArray)
                        {
                            while (reader.Read() && reader.TokenType != JsonTokenType.EndArray)
                            {
                                shape.Add(reader.GetInt64());
                            }
                        }
                        break;
                    case "data_offsets":
                        if (reader.TokenType == JsonTokenType.StartArray)
                        {
                            if (reader.Read() && reader.TokenType == JsonTokenType.Number) beginOffset = reader.GetInt64();
                            if (reader.Read() && reader.TokenType == JsonTokenType.Number) endOffset = reader.GetInt64();
                            while (reader.TokenType != JsonTokenType.EndArray && reader.Read()) { }
                        }
                        break;
                    default:
                        reader.Skip();
                        break;
                }
            }

            if (beginOffset < 0 || endOffset < beginOffset || endOffset > bodyLen)
            {
                throw new InvalidDataException($"Invalid Safetensors data_offsets [{beginOffset}, {endOffset}] for tensor '{key}'.");
            }

            long byteLen = endOffset - beginOffset;
            var gt = new GlacierTensor
            {
                Name = key,
                DataType = GlacierDataTypeExtensions.FromSafetensorsDType(dtype),
                Shape = [.. shape]
            };
            if (transferOwnershipToFirstTensor)
            {
                gt.SetMappedBacking(store, bodyBase + beginOffset, byteLen);
            }
            else
            {
                gt.RawData = store.ReadBytes(bodyBase + beginOffset, byteLen);
            }
            tensors[key] = gt;
        }

        return (tensors, metadata);
    }

    public static (Dictionary<string, GlacierTensor> Tensors, Dictionary<string, string> Metadata) Read(ReadOnlySpan<byte> data)
    {
        if (data.Length < 8)
        {
            throw new InvalidDataException("Safetensors payload is smaller than 8-byte header.");
        }

        ulong headerLenU64 = BinaryPrimitives.ReadUInt64LittleEndian(data.Slice(0, 8));
        if (headerLenU64 > (ulong)(data.Length - 8) || headerLenU64 > int.MaxValue)
        {
            throw new InvalidDataException($"Invalid Safetensors header length: {headerLenU64}");
        }

        int headerLen = (int)headerLenU64;
        ReadOnlySpan<byte> headerSpan = data.Slice(8, headerLen);
        ReadOnlySpan<byte> bodySpan = data.Slice(8 + headerLen);

        var tensors = new Dictionary<string, GlacierTensor>(StringComparer.Ordinal);
        var metadata = new Dictionary<string, string>(StringComparer.Ordinal);

        var reader = new Utf8JsonReader(headerSpan);
        if (!reader.Read() || reader.TokenType != JsonTokenType.StartObject)
        {
            throw new InvalidDataException("Safetensors header must be a JSON object.");
        }

        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            if (reader.TokenType != JsonTokenType.PropertyName)
            {
                throw new InvalidDataException("Expected property name in Safetensors header.");
            }
            string key = reader.GetString()!;
            if (!reader.Read() || reader.TokenType != JsonTokenType.StartObject)
            {
                throw new InvalidDataException($"Expected object for Safetensors entry '{key}'.");
            }

            if (key == "__metadata__")
            {
                while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
                {
                    string mk = reader.GetString()!;
                    reader.Read();
                    metadata[mk] = reader.GetString() ?? string.Empty;
                }
                continue;
            }

            string dtype = "F32";
            var shape = new List<long>();
            long beginOffset = 0;
            long endOffset = 0;

            while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
            {
                string prop = reader.GetString()!;
                reader.Read();
                switch (prop)
                {
                    case "dtype":
                        dtype = reader.GetString() ?? "F32";
                        break;
                    case "shape":
                        if (reader.TokenType == JsonTokenType.StartArray)
                        {
                            while (reader.Read() && reader.TokenType != JsonTokenType.EndArray)
                            {
                                shape.Add(reader.GetInt64());
                            }
                        }
                        break;
                    case "data_offsets":
                        if (reader.TokenType == JsonTokenType.StartArray)
                        {
                            if (reader.Read() && reader.TokenType == JsonTokenType.Number)
                            {
                                beginOffset = reader.GetInt64();
                            }
                            if (reader.Read() && reader.TokenType == JsonTokenType.Number)
                            {
                                endOffset = reader.GetInt64();
                            }
                            while (reader.TokenType != JsonTokenType.EndArray && reader.Read()) { }
                        }
                        break;
                    default:
                        reader.Skip();
                        break;
                }
            }

            if (beginOffset < 0 || endOffset < beginOffset || endOffset > bodySpan.Length)
            {
                throw new InvalidDataException($"Invalid Safetensors data_offsets [{beginOffset}, {endOffset}] for tensor '{key}'.");
            }

            byte[] raw = bodySpan.Slice((int)beginOffset, (int)(endOffset - beginOffset)).ToArray();
            tensors[key] = new GlacierTensor
            {
                Name = key,
                DataType = GlacierDataTypeExtensions.FromSafetensorsDType(dtype),
                Shape = [.. shape],
                RawData = raw
            };
        }

        return (tensors, metadata);
    }
}
