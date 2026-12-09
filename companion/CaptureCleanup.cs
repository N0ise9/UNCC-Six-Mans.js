using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security.AccessControl;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using Microsoft.Win32.SafeHandles;

namespace NormCompanion
{
    // A database receipt covers an upload batch. A recording can span batches, and one
    // batch can contain several recordings. Keep a digest per confirmed sequence range.
    internal sealed class CaptureCleanup
    {
        private readonly string directory, prefix, matches;
        private readonly RecordingRetention retention;
        private static readonly UTF8Encoding Utf8 = new UTF8Encoding(false, true);
        private int scheduled = 1;
        private DateTime nextSweep;

        internal CaptureCleanup(string directory, string prefix, RecordingRetention retention)
        {
            this.directory = directory;
            this.prefix = prefix;
            this.retention = retention;
            matches = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(directory)), "captures", "matches");
        }
        internal void Schedule() { Interlocked.Exchange(ref scheduled, 1); }

        internal void Run(CancellationToken token)
        {
            if (Interlocked.Exchange(ref scheduled, 0) == 0 && DateTime.UtcNow < nextSweep) return;
            nextSweep = DateTime.UtcNow.AddHours(1);
            try
            {
                foreach (string path in Directory.GetFiles(directory, prefix + "*.committed")
                    .Concat(Directory.GetFiles(directory, prefix + "*.retained")))
                {
                    token.ThrowIfCancellationRequested();
                    try
                    {
                        if (!CaptureOutbox.IsReplay(path)) SaveCommittedRanges(path, token);
                        token.ThrowIfCancellationRequested();
                        File.Delete(path);
                    }
                    catch (InvalidDataException)
                    {
                        // An unreadable committed batch cannot authorize removal of a recording.
                        token.ThrowIfCancellationRequested();
                        File.Delete(path);
                    }
                    catch (IOException) { RetryLater(); }
                    catch (UnauthorizedAccessException) { RetryLater(); }
                }

                var proofs = Directory.GetFiles(directory, prefix + "*.proof")
                    .Select(ParseRange).Where(range => range != null).GroupBy(range => range.Capture);
                foreach (var group in proofs)
                {
                    token.ThrowIfCancellationRequested();
                    var ranges = group.OrderBy(range => range.First).ToList();
                    try
                    {
                        if (CanReleaseProofs(ranges, token))
                            foreach (var range in ranges)
                            {
                                token.ThrowIfCancellationRequested();
                                File.Delete(range.Path);
                            }
                    }
                    catch (IOException) { RetryLater(); } // Includes a recording still open in Collector.
                    catch (UnauthorizedAccessException) { RetryLater(); }
                }
            }
            catch { Schedule(); throw; }
        }
        private void RetryLater()
        {
            var retry = DateTime.UtcNow.AddSeconds(10);
            if (nextSweep > retry) nextSweep = retry;
        }

        private sealed class Range
        {
            internal string Path, Capture;
            internal int First, Last;
            internal bool EndsCapture, Retain;
        }

        private Range ParseRange(string path)
        {
            var parts = Path.GetFileName(path).Substring(prefix.Length).Split('.');
            Guid id;
            int first, last;
            if (parts.Length != 5 || !Guid.TryParseExact(parts[0], "D", out id) ||
                !Int32.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out first) ||
                !Int32.TryParse(parts[2], NumberStyles.None, CultureInfo.InvariantCulture, out last) ||
                first > last || parts[4] != "proof") return null;
            string type = parts[3];
            bool keep = type == "keep-end" || type == "keep-part";
            if (!keep && type != "end" && type != "part") return null;
            return new Range { Path = path, Capture = id.ToString("D"), First = first, Last = last,
                EndsCapture = type == "end" || type == "keep-end", Retain = keep };
        }

        private static bool Unwrap(string line, out string capture, out int seq, out string record)
        {
            const string begin = "{\"capture\":\"";
            const string sequence = "\",\"seq\":";
            const string payload = ",\"record\":";
            capture = record = null;
            seq = -1;
            int sep = begin.Length + 36;
            if (line.Length <= sep + sequence.Length || !line.StartsWith(begin, StringComparison.Ordinal) ||
                String.CompareOrdinal(line, sep, sequence, 0, sequence.Length) != 0 || line[line.Length - 1] != '}') return false;
            Guid id;
            if (!Guid.TryParseExact(line.Substring(begin.Length, 36), "D", out id)) return false;
            int start = sep + sequence.Length;
            int end = line.IndexOf(payload, start, StringComparison.Ordinal);
            if (end < 0 || !Int32.TryParse(line.Substring(start, end - start), NumberStyles.None, CultureInfo.InvariantCulture, out seq)) return false;
            int offset = end + payload.Length;
            capture = id.ToString("D");
            record = line.Substring(offset, line.Length - offset - 1);
            return true;
        }

        private static int HashRecord(HashAlgorithm hash, string record)
        {
            byte[] data = Utf8.GetBytes(record + "\n");
            hash.TransformBlock(data, 0, data.Length, data, 0);
            return data.Length;
        }
        private static byte[] Digest(HashAlgorithm hash)
        {
            hash.TransformFinalBlock(new byte[0], 0, 0);
            return hash.Hash;
        }
        private static bool IsMarker(string record, string kind, string session)
        {
            try
            {
                var marker = new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(record);
                object value;
                return marker != null && marker.TryGetValue("kind", out value) && (value as string) == kind &&
                    (session == null || (marker.TryGetValue("session", out value) && (value as string) == session));
            }
            catch (ArgumentException) { return false; }
            catch (InvalidOperationException) { return false; }
        }
        private void SaveCommittedRanges(string path, CancellationToken token)
        {
            bool keep = Path.GetExtension(path) == ".retained";
            byte[] bytes = CaptureOutbox.ReadBounded(path, CaptureOutbox.MaxPacked);
            using (var packed = new MemoryStream(bytes, false))
            using (var zip = new GZipStream(packed, CompressionMode.Decompress))
            using (var hash = SHA256.Create())
            {
                string active = null, tail = null;
                int first = 0, last = -1, rows = 0, size = 0;
                foreach (string line in Lines(zip))
                {
                    if ((rows & 255) == 0) token.ThrowIfCancellationRequested();
                    size += Utf8.GetByteCount(line) + 1;
                    if (++rows > CaptureOutbox.MaxRows || size > CaptureOutbox.MaxRaw) throw new InvalidDataException();
                    string capture, record;
                    int seq;
                    if (!Unwrap(line, out capture, out seq, out record)) throw new InvalidDataException();
                    if (capture != active || seq != (long)last + 1)
                    {
                        if (active != null) SaveRange(active, first, last, tail, Digest(hash), keep, token);
                        hash.Initialize();
                        active = capture;
                        first = seq;
                    }
                    HashRecord(hash, record);
                    last = seq;
                    tail = record;
                }
                if (active != null) SaveRange(active, first, last, tail, Digest(hash), keep, token);
            }
        }
        private void SaveRange(string capture, int first, int last, string tail, byte[] hash, bool keep, CancellationToken token)
        {
            token.ThrowIfCancellationRequested();
            string name = String.Format(CultureInfo.InvariantCulture, "{0}{1}.{2}.{3}.{4}.proof", prefix, capture,
                first, last, (keep ? "keep-" : "") + (IsMarker(tail, "end", null) ? "end" : "part"));
            string dest = Path.Combine(directory, name);
            if (File.Exists(dest)) return; // Replaying an interrupted committed batch.
            string temp = dest + ".tmp";
            using (var stream = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None))
            {
                stream.Write(hash, 0, hash.Length);
                stream.Flush(true);
            }
            File.Move(temp, dest);
        }

        // Bound memory even if a compressed file is damaged and no longer has newlines.
        private static IEnumerable<string> Lines(Stream input, Action carriageReturn = null)
        {
            using (var reader = new StreamReader(input, Utf8, false, 16384, true))
            {
                var buffer = new char[8192];
                var tail = new StringBuilder();
                while (true)
                {
                    int read;
                    try { read = reader.Read(buffer, 0, buffer.Length); }
                    catch (DecoderFallbackException error) { throw new InvalidDataException("Invalid UTF-8 in capture.", error); }
                    if (read == 0) break;
                    int start = 0;
                    while (start < read)
                    {
                        int newline = Array.IndexOf(buffer, '\n', start, read - start);
                        int length = (newline < 0 ? read : newline) - start;
                        if (tail.Length + length > 8400) throw new InvalidDataException("Oversized capture row.");
                        tail.Append(buffer, start, length);
                        if (newline < 0) break;
                        if (tail.Length > 0 && tail[tail.Length - 1] == '\r')
                        {
                            tail.Length--;
                            if (carriageReturn != null) carriageReturn();
                        }
                        yield return tail.ToString();
                        tail.Clear();
                        start = newline + 1;
                    }
                }
                if (tail.Length != 0) throw new InvalidDataException("Incomplete capture row.");
            }
        }

        private static bool IsLink(string path)
        {
            return (File.GetAttributes(path) & FileAttributes.ReparsePoint) != 0;
        }
        private bool CanReleaseProofs(List<Range> ranges, CancellationToken token)
        {
            string capture = ranges[0].Capture;
            string path = Path.Combine(matches, capture + ".jsonl.gz");
            try
            {
                if (IsLink(Path.GetDirectoryName(matches)) || IsLink(matches) || IsLink(path)) return true;
            }
            catch (FileNotFoundException) { return true; }
            catch (DirectoryNotFoundException) { return true; }

            long next = 0;
            foreach (var range in ranges)
            {
                if (range.First != next) return false;
                next = (long)range.Last + 1;
            }
            if (!ranges[ranges.Count - 1].EndsCapture) return false;
            // A match can span confirmations made under different settings. Keep it if any part was retained.
            if (ranges.Any(range => range.Retain) || retention.Keep) return true;

            // Collector denies delete sharing until its gzip trailer is written and its file is closed.
            // Mark the exact handle we verified for deletion; no path reopen or replacement race.
            using (var file = new FileStream(path, FileMode.Open, FileSystemRights.Read | FileSystemRights.Delete,
                FileShare.Read, 65536, FileOptions.SequentialScan))
            {
                try
                {
                    if (file.Length < 18) return true;
                    file.Seek(-4, SeekOrigin.End);
                    var trailer = new byte[4];
                    if (file.Read(trailer, 0, trailer.Length) != trailer.Length) return true;
                    uint expandedSize = BitConverter.ToUInt32(trailer, 0);
                    file.Position = 0;
                    long verifiedBytes = 0;
                    using (var zip = new GZipStream(file, CompressionMode.Decompress, true))
                    using (var lines = Lines(zip, () => verifiedBytes++).GetEnumerator())
                    using (var hash = SHA256.Create())
                    {
                        foreach (var range in ranges)
                        {
                            byte[] expected = CaptureOutbox.ReadBounded(range.Path, 32);
                            for (long seq = range.First; seq <= range.Last; seq++)
                            {
                                if ((seq & 255) == 0) token.ThrowIfCancellationRequested();
                                if (!lines.MoveNext() || (seq == 0 && !IsMarker(lines.Current, "start", capture)) ||
                                    (seq == next - 1 && !IsMarker(lines.Current, "end", null))) return true;
                                verifiedBytes += HashRecord(hash, lines.Current);
                            }
                            if (!Digest(hash).SequenceEqual(expected)) return true;
                            hash.Initialize();
                        }
                        // Framework's gzip reader can reach EOF on a truncated trailer.
                        if (lines.MoveNext() || unchecked((uint)verifiedBytes) != expandedSize) return true;
                    }
                }
                catch (InvalidDataException) { return true; } // Preserve modified, incomplete and damaged local archives.
                token.ThrowIfCancellationRequested();
                retention.DeleteUnlessKept(() => {
                    byte delete = 1;
                    if (!SetFileInformationByHandle(file.SafeFileHandle, 4, ref delete, 1))
                        throw new IOException("Could not remove confirmed recording.", Marshal.GetHRForLastWin32Error());
                });
            }
            return true;
        }

        [DllImport("kernel32.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool SetFileInformationByHandle(SafeFileHandle handle, int informationClass,
            ref byte disposition, uint size);
    }
}
