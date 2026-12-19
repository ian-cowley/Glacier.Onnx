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
    /// Rejects rooted paths, <c>..</c> directory traversal escapes, and symlinks/junctions pointing outside the root.
    /// </summary>
    public static string ResolveConfinedPath(string modelDirectory, string relativeLocation)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(relativeLocation);

        if (Path.IsPathRooted(relativeLocation) || !string.IsNullOrEmpty(Path.GetPathRoot(relativeLocation)))
        {
            throw new InvalidDataException($"External data location must be relative, got rooted path '{relativeLocation}'.");
        }

        StringComparison comparison = OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
        string rootFull = EnsureTrailingSeparator(CanonicalizePathRootDown(Path.GetFullPath(modelDirectory)));
        string combined = Path.GetFullPath(Path.Combine(rootFull, relativeLocation));
        if (!combined.StartsWith(rootFull, comparison))
        {
            throw new InvalidDataException($"External data location '{relativeLocation}' escapes model directory '{modelDirectory}'.");
        }

        string resolvedTarget = CanonicalizePathRootDown(combined);
        if (!resolvedTarget.StartsWith(rootFull, comparison))
        {
            throw new InvalidDataException($"External data location '{relativeLocation}' escapes model directory '{modelDirectory}' via symbolic link or junction.");
        }

        return resolvedTarget;
    }

    private static string EnsureTrailingSeparator(string path)
        => path.EndsWith(Path.DirectorySeparatorChar) ? path : path + Path.DirectorySeparatorChar;

    private static string CanonicalizePathRootDown(string fullPath)
    {
        const int MaxSymlinkHops = 40;
        string normalized = Path.GetFullPath(fullPath);
        string root = Path.GetPathRoot(normalized) ?? string.Empty;
        if (string.IsNullOrEmpty(root) || string.Equals(normalized, root, OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
        {
            return normalized;
        }

        var pending = new Stack<string>();
        string remainder = normalized[root.Length..];
        string[] initialParts = remainder.Split([Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar], StringSplitOptions.RemoveEmptyEntries);
        for (int i = initialParts.Length - 1; i >= 0; i--)
        {
            pending.Push(initialParts[i]);
        }

        string current = root;
        int hops = 0;
        while (pending.Count > 0)
        {
            string segment = pending.Pop();
            if (segment == ".")
            {
                continue;
            }
            if (segment == "..")
            {
                string? parent = Path.GetDirectoryName(current);
                if (!string.IsNullOrEmpty(parent))
                {
                    current = parent;
                }
                continue;
            }

            string candidate = Path.Combine(current, segment);
            string? linkTarget = TryGetImmediateLinkTarget(candidate);
            if (linkTarget is not null)
            {
                if (++hops > MaxSymlinkHops)
                {
                    throw new InvalidDataException($"Too many symbolic link redirections while resolving '{fullPath}'.");
                }

                string targetFull = Path.IsPathRooted(linkTarget)
                    ? Path.GetFullPath(linkTarget)
                    : Path.GetFullPath(Path.Combine(current, linkTarget));
                string targetRoot = Path.GetPathRoot(targetFull) ?? root;
                string[] targetParts = targetFull[targetRoot.Length..].Split([Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar], StringSplitOptions.RemoveEmptyEntries);
                for (int i = targetParts.Length - 1; i >= 0; i--)
                {
                    pending.Push(targetParts[i]);
                }
                current = targetRoot;
                continue;
            }

            current = candidate;
        }

        return Path.GetFullPath(current);
    }

    private static string? TryGetImmediateLinkTarget(string path)
    {
        // Never call ResolveLinkTarget on volume roots (e.g. C:\ or /).
        string? root = Path.GetPathRoot(path);
        if (!string.IsNullOrEmpty(root) &&
            string.Equals(path.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar),
                          root.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar),
                          OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
        {
            return null;
        }

        try
        {
            var attrs = File.GetAttributes(path);
            if ((attrs & FileAttributes.ReparsePoint) == 0)
            {
                return null;
            }

            if ((attrs & FileAttributes.Directory) != 0)
            {
                var dirInfo = new DirectoryInfo(path);
                return dirInfo.LinkTarget;
            }

            var fileInfo = new FileInfo(path);
            return fileInfo.LinkTarget;
        }
        catch (FileNotFoundException)
        {
            return null;
        }
        catch (DirectoryNotFoundException)
        {
            return null;
        }
        catch (IOException)
        {
            return null;
        }
        catch (UnauthorizedAccessException)
        {
            return null;
        }
    }

    public ReadOnlySpan<byte> GetSpan(long offset, int length)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (offset < 0 || length < 0 || offset > _length || length > _length - offset)
        {
            throw new ArgumentOutOfRangeException(nameof(offset), $"Slice (offset={offset}, length={length}) is outside mapped file length {_length}.");
        }
        return new ReadOnlySpan<byte>(_basePtr + offset, length);
    }

    public void CopyTo(long offset, long length, Span<byte> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (offset < 0 || length < 0 || offset > _length || length > _length - offset)
        {
            throw new ArgumentOutOfRangeException(nameof(offset), $"Slice (offset={offset}, length={length}) is outside mapped file length {_length}.");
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
