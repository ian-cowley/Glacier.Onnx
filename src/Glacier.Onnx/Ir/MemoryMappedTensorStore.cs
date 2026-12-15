using System.IO.MemoryMappedFiles;

namespace Glacier.Onnx.Ir;

/// <summary>
/// Manages memory-mapped read-only access to large (>2 GB) external weight blobs
/// (`.onnx_data`, `.safetensors`) with deterministic disposal and path-traversal confinement.
/// </summary>
public sealed unsafe class MemoryMappedTensorStore : IDisposable
{
    private readonly MemoryMappedFile _mmf;
    private readonly MemoryMappedViewAccessor _accessor;
    private readonly byte* _basePtr;
    private readonly long _length;
    private bool _disposed;

    public string FilePath { get; }
    public long Length => _length;

    public MemoryMappedTensorStore(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        string fullPath = Path.GetFullPath(filePath);
        var info = new FileInfo(fullPath);
        if (!info.Exists)
        {
            throw new FileNotFoundException($"External tensor data file not found: '{fullPath}'.", fullPath);
        }

        FilePath = fullPath;
        _length = info.Length;
        if (_length == 0)
        {
            _mmf = MemoryMappedFile.CreateNew(null, 1);
            _accessor = _mmf.CreateViewAccessor(0, 1, MemoryMappedFileAccess.Read);
            byte* p = null;
            _accessor.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
            _basePtr = p;
            return;
        }

        _mmf = MemoryMappedFile.CreateFromFile(fullPath, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        _accessor = _mmf.CreateViewAccessor(0, _length, MemoryMappedFileAccess.Read);
        byte* ptr = null;
        _accessor.SafeMemoryMappedViewHandle.AcquirePointer(ref ptr);
        _basePtr = ptr;
    }

    /// <summary>
    /// Resolves a relative external-data path safely confined inside <paramref name="modelDirectory"/>.
    /// Rejects rooted paths and <c>..</c> directory traversal escapes.
    /// </summary>
    public static string ResolveConfinedPath(string modelDirectory, string relativeLocation)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(relativeLocation);

        if (Path.IsPathRooted(relativeLocation))
        {
            throw new InvalidDataException($"External data location must be relative, got rooted path '{relativeLocation}'.");
        }

        string rootFull = Path.GetFullPath(modelDirectory);
        if (!rootFull.EndsWith(Path.DirectorySeparatorChar))
        {
            rootFull += Path.DirectorySeparatorChar;
        }

        string combined = Path.GetFullPath(Path.Combine(rootFull, relativeLocation));
        if (!combined.StartsWith(rootFull, OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
        {
            throw new InvalidDataException($"External data location '{relativeLocation}' escapes model directory '{modelDirectory}'.");
        }

        return combined;
    }

    public ReadOnlySpan<byte> GetSpan(long offset, int length)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (offset < 0 || length < 0 || offset + length > _length)
        {
            throw new ArgumentOutOfRangeException(nameof(offset), $"Slice [{offset}..{offset + length}) is outside mapped file length {_length}.");
        }
        return new ReadOnlySpan<byte>(_basePtr + offset, length);
    }

    public void CopyTo(long offset, long length, Span<byte> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (offset < 0 || length < 0 || offset + length > _length)
        {
            throw new ArgumentOutOfRangeException(nameof(offset), $"Slice [{offset}..{offset + length}) is outside mapped file length {_length}.");
        }
        if (destination.Length < length)
        {
            throw new ArgumentException($"Destination span ({destination.Length} B) is smaller than {length} B.", nameof(destination));
        }

        fixed (byte* pDst = destination)
        {
            Buffer.MemoryCopy(_basePtr + offset, pDst, destination.Length, length);
        }
    }

    public byte[] ReadBytes(long offset, long length)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int len = checked((int)length);
        byte[] result = new byte[len];
        if (len > 0)
        {
            CopyTo(offset, len, result);
        }
        return result;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_basePtr is not null)
        {
            _accessor.SafeMemoryMappedViewHandle.ReleasePointer();
        }
        _accessor.Dispose();
        _mmf.Dispose();
    }
}
