using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Security.Cryptography;
using System.Text;

namespace NormCompanion
{
    // Only post-pairing records from Collector enter this directory. Closing a game does not close the batch.
    internal sealed class CaptureOutbox
    {
        internal const int MaxRaw = 32 * 1024 * 1024, MaxPacked = 1024 * 1024, MaxRows = 50000;
        private static readonly UTF8Encoding Utf8 = new UTF8Encoding(false);
        private readonly string directory, prefix;
        private readonly CaptureCleanup cleanup;
        private readonly RecordingRetention retention;
        private readonly TimeSpan window;
        private long next;
        private StreamWriter writer;
        private string open;
        private DateTime opened, lastFlush;
        private int rows, bytes;
        private StreamWriter seriesWriter;
        private string seriesOpen, seriesCapture;
        private DateTime seriesOpened;
        private StreamWriter contextWriter;
        private string contextOpen, contextCapture;
        private DateTime contextOpened;
        private StreamWriter taggedWriter;
        private string taggedOpen, taggedCapture;
        private DateTime taggedOpened;
        internal readonly SortedSet<string> Raw = new SortedSet<string>(StringComparer.Ordinal);
        internal readonly SortedSet<string> Ready = new SortedSet<string>(StringComparer.Ordinal);
        internal readonly SortedSet<string> Sent = new SortedSet<string>(StringComparer.Ordinal);
        internal bool Damaged { get; private set; }
        internal int Rejected { get; private set; }

        internal CaptureOutbox(string directory, string deviceId, TimeSpan window, RecordingRetention retention = null)
        {
            this.directory = directory;
            this.prefix = deviceId + "-";
            this.window = window;
            Directory.CreateDirectory(directory);
            this.retention = retention ?? new RecordingRetention(Path.GetDirectoryName(Path.GetFullPath(directory)));
            cleanup = new CaptureCleanup(directory, prefix, this.retention);
            foreach (string path in Files("tmp")) File.Delete(path); // Interrupted atomic write.
            ImportLegacy();
            foreach (string path in Files("open"))
            {
                var info = new FileInfo(path);
                if (info.Length > MaxRaw) throw new InvalidDataException("Oversized private spool segment.");
                using (var stream = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
                {
                    // Only the unsealed tail can contain an incomplete line after a crash.
                    long size = stream.Length, pos = size;
                    while (pos > 0) { stream.Position = pos - 1; if (stream.ReadByte() == 10) break; pos--; }
                    if (pos < size) { stream.SetLength(pos); stream.Flush(true); Damaged = true; }
                }
                if (new FileInfo(path).Length == 0) File.Delete(path);
                else File.Move(path, Path.ChangeExtension(path, ".raw"));
            }
            foreach (string path in Files("raw")) Raw.Add(path);
            foreach (string path in Files("gz")) Ready.Add(path);
            foreach (string path in Files("sent")) Sent.Add(path);
            Rejected = Files("rejected").Length;
        }

        private string[] Files(string ext) { return Directory.GetFiles(directory, prefix + "*." + ext); }
        internal static string Id(string path)
        {
            string name = Path.GetFileNameWithoutExtension(path);
            return name.Substring(name.Length - 36);
        }
        internal static bool IsReplay(string path)
        {
            return Path.GetFileName(path).IndexOf("-replay-", StringComparison.Ordinal) >= 0;
        }
        internal static bool IsReplaySummary(string path)
        {
            return Path.GetFileName(path).IndexOf("-replay-summary-", StringComparison.Ordinal) >= 0;
        }
        internal static bool IsReplayMechanics(string path)
        {
            return Path.GetFileName(path).IndexOf("-replay-mechanics-", StringComparison.Ordinal) >= 0;
        }
        internal static bool IsReplayBoost(string path)
        {
            return Path.GetFileName(path).IndexOf("-replay-pads-", StringComparison.Ordinal) >= 0;
        }
        internal static bool IsReplayCoaching(string path)
        {
            return Path.GetFileName(path).IndexOf("-replay-review-", StringComparison.Ordinal) >= 0;
        }
        internal static bool IsSeries(string path)
        {
            return Path.GetFileName(path).IndexOf("-replay-series-",StringComparison.Ordinal) >= 0 || IsGuestSeries(path);
        }
        internal static bool IsGuestSeries(string path)
        {
            return Path.GetFileName(path).IndexOf("-replay-guests-",StringComparison.Ordinal) >= 0;
        }
        internal static bool IsReplayContext(string path)
        {
            return Path.GetFileName(path).IndexOf("-replay-spatial-",StringComparison.Ordinal) >= 0;
        }

        internal void QueueReplayContext(string capture, byte[] lines, string revision)
        {
            StageReplay(Path.Combine(directory,prefix+"replay-spatial-"+capture+revision),lines);
        }

        internal static bool IsScoreboardContext(string path)
        {
            string name = Path.GetFileName(path);
            return IsReplayContext(path) && (name.Contains("-full2-") || name.Contains("-header-"));
        }
        internal static bool IsWalkthroughContext(string path)
        {
            return IsReplayContext(path) && Path.GetFileNameWithoutExtension(path).Contains("-walk11");
        }

        internal bool HasReplayContext(string capture,string revision)
        {
            return File.Exists(Path.Combine(directory,prefix+"replay-spatial-"+capture+revision+".replayqueued"));
        }

        internal const string WalkthroughDemoRevision = "-walk11-demos", ScoreboardDemoRevision = "-full2-demos";

        internal ReplayUpload.ContextRows MissingReplayContext(string capture,bool tagged)
        {
            if (HasReplayContext(capture,"-walk11")) return ReplayUpload.ContextRows.Demos;
            // Every newly identifiable player needs their tag throughout the match.
            if (tagged) return ReplayUpload.ContextRows.All;
            if (HasReplayContext(capture,"-full2") || HasReplayContext(capture,"-header")) return ReplayUpload.ContextRows.Demos;
            return HasReplayContext(capture,"") ? ReplayUpload.ContextRows.DemosAndScoreboard : ReplayUpload.ContextRows.All;
        }

        internal void QueueSeriesReplay(string capture, byte[] lines, bool guests = false)
        {
            StageReplay(Path.Combine(directory,prefix + (guests ? "replay-guests-" : "replay-series-") + capture),lines);
        }

        internal void AppendSeries(string capture, string line, DateTime now)
        {
            AppendFrames("series",capture,line,now,ref seriesWriter,ref seriesOpen,ref seriesCapture,ref seriesOpened);
        }
        internal void AppendContext(string capture, string line, DateTime now,bool tagged=false)
        {
            if (tagged) AppendFrames("spatial",capture,line,now,ref taggedWriter,ref taggedOpen,ref taggedCapture,ref taggedOpened,"-walk11");
            else AppendFrames("spatial",capture,line,now,ref contextWriter,ref contextOpen,ref contextCapture,ref contextOpened);
        }
        private void AppendFrames(string kind,string capture,string line,DateTime now,ref StreamWriter stream,
            ref string path,ref string currentCapture,ref DateTime since,string revision="")
        {
            if (stream != null && (currentCapture != capture || now-since >= window ||
                stream.BaseStream.Length + 32768 > MaxRaw)) SealFrames(ref stream,path);
            if (stream == null)
            {
                path = Path.Combine(directory,prefix+"replay-"+kind+"-"+Guid.NewGuid().ToString("D")+revision+".open");
                stream = new StreamWriter(new FileStream(path,FileMode.CreateNew,FileAccess.Write,FileShare.Read),Utf8);
                currentCapture = capture; since = now;
            }
            stream.Write(line);
            stream.Write('\n');
            stream.Flush();
        }

        private void SealSeries()
        {
            SealFrames(ref seriesWriter,seriesOpen);
        }
        private void SealContext()
        {
            SealFrames(ref contextWriter,contextOpen);
            SealFrames(ref taggedWriter,taggedOpen);
        }
        private void SealFrames(ref StreamWriter stream,string path)
        {
            if (stream == null) return;
            stream.Dispose();
            stream = null;
            var raw = Path.ChangeExtension(path,".raw");
            File.Move(path,raw);
            Raw.Add(raw);
        }
        internal static string StableId(string name)
        {
            using (var sha = SHA256.Create())
            {
                var digest = sha.ComputeHash(Utf8.GetBytes("Norm batch v2\n" + name));
                var id = new byte[16];
                Buffer.BlockCopy(digest, 0, id, 0, id.Length);
                id[7] = (byte)((id[7] & 0x0f) | 0x80);
                id[8] = (byte)((id[8] & 0x3f) | 0x80);
                return new Guid(id).ToString("D");
            }
        }

        internal void QueueReplay(string captureId, byte[] lines, bool summary = false)
        {
            string stem = Path.Combine(directory, prefix + (summary ? "replay-summary-" : "replay-") + captureId);
            StageReplay(stem, lines);
        }

        internal void QueueReplayMechanics(string captureId, byte[] lines)
        {
            StageReplay(Path.Combine(directory, prefix + "replay-mechanics-" + captureId), lines);
        }

        internal void QueueReplayBoost(string captureId, byte[] lines)
        {
            StageReplay(Path.Combine(directory, prefix + "replay-pads-" + captureId), lines);
        }
        internal void QueueReplayCoaching(string captureId, byte[] lines)
        {
            StageReplay(Path.Combine(directory, prefix + "replay-review-" + captureId), lines);
        }

        private void StageReplay(string stem, byte[] lines)
        {
            string receipt = stem + ".replayqueued";
            if (File.Exists(receipt)) return;
            string raw = stem + ".raw";
            if (!File.Exists(raw))
            {
                string temp = raw + ".tmp";
                try
                {
                    using (var output = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None))
                    { output.Write(lines, 0, lines.Length); output.Flush(true); }
                    File.Move(temp, raw);
                }
                finally { File.Delete(temp); }
            }
            Raw.Add(raw);
            using (File.Create(receipt)) { }
        }

        private void ImportLegacy()
        {
            // V1 limited the entire queue to 16 MiB and individual files to 47 KiB. Group the old tiny posts
            // before replay. Keep every source until the replacement is durable so a crash can repeat the migration.
            string[] files = Files("batch").OrderBy(p => p, StringComparer.Ordinal).ToArray();
            if (files.Length == 0) return;
            string raw = Path.Combine(directory, prefix + "0000000000000000000-" + StableId(prefix + "legacy") + ".raw");
            if (!File.Exists(raw))
            {
                string temp = raw + ".tmp";
                try
                {
                    using (var output = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None))
                    {
                        foreach (string path in files)
                        {
                            var info = new FileInfo(path);
                            if (info.Length > 64 * 1024 || output.Length + info.Length > MaxRaw)
                                throw new InvalidDataException("Unexpected legacy queue size.");
                            byte[] data = File.ReadAllBytes(path);
                            int len = Array.LastIndexOf(data, (byte)10) + 1;
                            if (len != data.Length) Damaged = true;
                            output.Write(data, 0, len);
                        }
                        output.Flush(true);
                    }
                    File.Move(temp, raw);
                }
                finally { File.Delete(temp); }
            }
            foreach (string path in files) File.Delete(path);
        }

        internal void Append(string session, int seq, string json, DateTime now)
        {
            int lineBytes = Utf8.GetByteCount(json) + 85; // Conservative envelope estimate.
            if (writer != null && (now - opened >= window || rows >= MaxRows || bytes + lineBytes > MaxRaw)) Seal();
            if (writer == null)
            {
                next = Math.Max(now.Ticks, next + 1);
                open = Path.Combine(directory, prefix + next.ToString("D19", CultureInfo.InvariantCulture)
                    + "-" + Guid.NewGuid().ToString("D") + ".open");
                var stream = new FileStream(open, FileMode.CreateNew, FileAccess.Write, FileShare.Read);
                writer = new StreamWriter(stream, Utf8, 64 * 1024);
                opened = lastFlush = now;
                bytes = rows = 0;
            }
            writer.Write("{\"capture\":\""); writer.Write(session); writer.Write("\",\"seq\":");
            writer.Write(seq.ToString(CultureInfo.InvariantCulture)); writer.Write(",\"record\":");
            writer.Write(json); writer.Write("}\n");
            bytes += lineBytes;
            rows++;
            if ((now - lastFlush).TotalSeconds >= 1) { writer.Flush(); lastFlush = now; }
        }

        internal void Tick(DateTime now)
        {
            if (seriesWriter != null && now-seriesOpened >= window) SealSeries();
            if (contextWriter != null && now-contextOpened >= window) SealFrames(ref contextWriter,contextOpen);
            if (taggedWriter != null && now-taggedOpened >= window) SealFrames(ref taggedWriter,taggedOpen);
            if (writer == null) return;
            if (now - opened >= window) Seal();
            else if ((now - lastFlush).TotalSeconds >= 1) { writer.Flush(); lastFlush = now; }
        }
        internal void Seal()
        {
            if (writer == null) return;
            writer.Flush();
            ((FileStream)writer.BaseStream).Flush(true);
            writer.Dispose();
            writer = null;
            string raw = Path.ChangeExtension(open, ".raw");
            File.Move(open, raw);
            Raw.Add(raw);
        }
        internal void Stop()
        {
            SealSeries();
            SealContext();
            if (writer == null) return;
            try { Seal(); }
            finally { if (writer != null) { writer.Dispose(); writer = null; } }
        }

        internal static bool IsMatchContext(string path) { return IsSeries(path) || IsReplayContext(path); }

        internal void DiscardMatchContext()
        {
            SealSeries();
            SealContext();
            foreach (var files in new[] { Raw, Ready, Sent })
                foreach (string path in files.Where(IsMatchContext).ToArray())
                {
                    string tag = IsReplayContext(path) ? "spatial" : IsGuestSeries(path) ? "guests" : "series";
                    string stem = prefix + "replay-" + tag + "-";
                    string name = Path.GetFileNameWithoutExtension(path);
                    Guid capture;
                    if (name.StartsWith(stem,StringComparison.Ordinal) && name.Length >= stem.Length+36 &&
                        Guid.TryParseExact(name.Substring(stem.Length,36),"D",out capture))
                    {
                        var suffix = name.Substring(stem.Length+36);
                        var revision = suffix.StartsWith(WalkthroughDemoRevision,StringComparison.Ordinal) ? WalkthroughDemoRevision :
                            suffix.StartsWith(ScoreboardDemoRevision,StringComparison.Ordinal) ? ScoreboardDemoRevision :
                            suffix.StartsWith("-walk11",StringComparison.Ordinal) ? "-walk11" :
                            suffix.StartsWith("-full2",StringComparison.Ordinal) ? "-full2" :
                            suffix.StartsWith("-header",StringComparison.Ordinal) ? "-header" : "";
                        File.Delete(Path.Combine(directory,stem + capture.ToString("D") + revision + ".replayqueued"));
                    }
                    File.Delete(path);
                    files.Remove(path);
                }
        }

        internal sealed class Packed
        {
            internal string Path;
            internal byte[] Payload;
        }
        internal static byte[] ReadBounded(string path, int maximum)
        {
            using (var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete))
            {
                if (file.Length > maximum) throw new InvalidDataException("Oversized private sync file.");
                byte[] data = new byte[(int)file.Length];
                int pos = 0;
                while (pos < data.Length)
                {
                    int n = file.Read(data, pos, data.Length - pos);
                    if (n == 0) throw new EndOfStreamException();
                    pos += n;
                }
                return data;
            }
        }
        internal static List<Packed> Compress(string raw)
        {
            var result = new List<Packed>();
            byte[] data = ReadBounded(raw, MaxRaw);
            if (data.Length == 0) return result;
            CompressPart(raw, data, 0, data.Length, "", result);
            return result;
        }
        private static void CompressPart(string raw, byte[] data, int start, int count, string part, List<Packed> result)
        {
            int rowCount = 0;
            for (int i = start; i < start + count; i++) if (data[i] == 10) rowCount++;
            if (data[start + count - 1] != 10) throw new InvalidDataException("Incomplete sealed batch.");
            if (rowCount <= MaxRows)
            {
                using (var buffer = new MemoryStream())
                {
                    using (var zip = new GZipStream(buffer, CompressionLevel.Optimal, true))
                        zip.Write(data, start, count);
                    if (buffer.Length <= MaxPacked)
                    {
                        string name = Path.GetFileNameWithoutExtension(raw);
                        // Same split gets the same ID across interrupted rebuilds. Derive from random segment ID.
                        string path = Path.Combine(Path.GetDirectoryName(raw), name + "-" + part
                            + "-" + StableId(name + "/" + part) + ".gz");
                        result.Add(new Packed { Path = path, Payload = buffer.ToArray() });
                        return;
                    }
                }
            }
            int split = Array.IndexOf(data, (byte)10, start + count / 2, count - count / 2) + 1;
            if (split <= start || split >= start + count)
                throw new InvalidDataException("Cannot split a private record.");
            CompressPart(raw, data, start, split - start, part + "0", result);
            CompressPart(raw, data, split, start + count - split, part + "1", result);
        }
        internal static void Stage(List<Packed> parts, System.Threading.CancellationToken token)
        {
            foreach (var part in parts)
            {
                token.ThrowIfCancellationRequested();
                using (var file = new FileStream(part.Path + ".tmp", FileMode.Create, FileAccess.Write, FileShare.Delete))
                { file.Write(part.Payload, 0, part.Payload.Length); file.Flush(true); }
                part.Payload = null;
            }
        }
        internal void Publish(string raw, List<Packed> parts)
        {
            foreach (var part in parts)
            {
                if (Ready.Contains(part.Path) || Sent.Contains(Path.ChangeExtension(part.Path, ".sent")) ||
                    File.Exists(Path.ChangeExtension(part.Path, ".committed")) ||
                    File.Exists(Path.ChangeExtension(part.Path, ".retained")) ||
                    File.Exists(Path.ChangeExtension(part.Path, ".rejected"))) continue;
                if (!File.Exists(part.Path)) File.Move(part.Path + ".tmp", part.Path);
                Ready.Add(part.Path);
            }
            File.Delete(raw);
            Raw.Remove(raw);
        }
        internal void Update(string path, string status)
        {
            if (status == "committed")
            {
                // Persist the choice with the receipt so a restart or a subsequent toggle cannot undo it.
                string committed = Path.ChangeExtension(path, retention.Keep ? ".retained" : ".committed");
                if (File.Exists(committed)) File.Delete(path);
                else File.Move(path, committed);
                Ready.Remove(path);
                Sent.Remove(path);
                cleanup.Schedule();
                return;
            }
            string ext = status == "pending" ? ".sent" : status == "unknown" ? ".gz" : ".rejected";
            string dest = Path.ChangeExtension(path, ext);
            if (path == dest) return;
            File.Move(path, dest);
            Ready.Remove(path);
            Sent.Remove(path);
            if (ext == ".sent") Sent.Add(dest);
            else if (ext == ".gz") Ready.Add(dest);
            else Rejected++;
        }

        internal void CleanupCommitted(System.Threading.CancellationToken token) { cleanup.Run(token); }
    }
}
