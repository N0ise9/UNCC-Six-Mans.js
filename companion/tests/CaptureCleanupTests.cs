using System;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using System.Threading;

namespace NormCompanion
{
    public static class CaptureCleanupTests
    {
        public static string WriteRecording(string profile, string capture, string[] rows)
        {
            string directory = Directory.CreateDirectory(Path.Combine(profile, "captures", "matches")).FullName;
            string path = Path.Combine(directory, capture + ".jsonl.gz");
            WriteGzip(path, rows, Environment.NewLine);
            return path;
        }

        public static void Run(string profile)
        {
            string directory = Directory.CreateDirectory(Path.Combine(profile, "private-sync")).FullName;
            string device = Guid.NewGuid().ToString("N");
            string capture = Guid.NewGuid().ToString("D");
            string[] rows = Records(capture);
            string recording = WriteRecording(profile, capture, rows);
            // Files in this form may have been uploaded before the companion was upgraded.
            string beginning = SentBatch(directory, device, capture, rows, 0);
            string middle = SentBatch(directory, device, capture, rows, 1);
            string ending = SentBatch(directory, device, capture, rows, 2);
            var queue = new CaptureOutbox(directory, device, TimeSpan.FromMinutes(5));
            queue.Update(ending, "committed");
            queue.CleanupCommitted(CancellationToken.None);
            if (!File.Exists(recording)) throw new Exception("End-only receipt deleted a recording");

            queue = new CaptureOutbox(directory, device, TimeSpan.FromMinutes(5));
            queue.Update(beginning, "committed");
            queue.CleanupCommitted(CancellationToken.None);
            if (!File.Exists(recording)) throw new Exception("Missing middle receipt deleted a recording");

            using (File.Open(recording, FileMode.Open, FileAccess.Read, FileShare.Read))
            {
                queue.Update(middle, "committed");
                queue.CleanupCommitted(CancellationToken.None);
                if (!File.Exists(recording)) throw new Exception("Open capture was removed");
            }
            queue = new CaptureOutbox(directory, device, TimeSpan.FromMinutes(5));
            queue.CleanupCommitted(CancellationToken.None);
            if (File.Exists(recording)) throw new Exception("Full confirmation did not survive restart and a file lock");

            capture = Guid.NewGuid().ToString("D");
            rows = Records(capture);
            string[] changed = (string[])rows.Clone();
            changed[1] = changed[1].Replace("\"Goals\":2", "\"Goals\":3");
            recording = WriteRecording(profile, capture, changed);
            string oldContent = SentBatch(directory, device, capture, rows, 0, 1, 2);
            queue = new CaptureOutbox(directory, device, TimeSpan.FromMinutes(5));
            queue.Update(oldContent, "committed");
            queue.CleanupCommitted(CancellationToken.None);
            if (!File.Exists(recording)) throw new Exception("A locally changed recording was deleted");

            capture = Guid.NewGuid().ToString("D");
            rows = Records(capture).Take(2).ToArray();
            recording = WriteRecording(profile, capture, rows);
            queue.Update(SentBatch(directory, device, capture, rows, 0, 1), "committed");
            queue.CleanupCommitted(CancellationToken.None);
            if (!File.Exists(recording)) throw new Exception("A recording without its closing record was deleted");
            CheckRetention(Path.Combine(profile, "retention"));
        }

        private static void CheckRetention(string profile)
        {
            using (var sync = new PrivateSync(profile, null))
            {
                if (sync.KeepSyncedRecordings) throw new Exception("Fresh installs must remove confirmed recordings by default");
                sync.KeepSyncedRecordings = true;
            }
            using (var sync = new PrivateSync(profile, null))
                if (!sync.KeepSyncedRecordings) throw new Exception("Retention changed across an unpaired restart");

            string directory = Path.Combine(profile, "private-sync");
            string device = Guid.NewGuid().ToString("N");
            string capture = Guid.NewGuid().ToString("D");
            string[] rows = Records(capture);
            string kept = WriteRecording(profile, capture, rows);
            byte[] original = File.ReadAllBytes(kept);
            var retention = new RecordingRetention(profile);
            var queue = new CaptureOutbox(directory, device, TimeSpan.FromMinutes(5), retention);
            queue.Update(SentBatch(directory, device, capture, rows, 2), "committed");
            // Turning retention off after acknowledgment (before cleanup) must not undo the player's choice.
            retention.Keep = false;
            queue = new CaptureOutbox(directory, device, TimeSpan.FromMinutes(5));
            queue.CleanupCommitted(CancellationToken.None);
            queue.Update(SentBatch(directory, device, capture, rows, 0, 1), "committed");
            queue.CleanupCommitted(CancellationToken.None);
            if (!File.Exists(kept) || !original.SequenceEqual(File.ReadAllBytes(kept)))
                throw new Exception("A confirmed, retained recording was changed or deleted");
            if (Directory.GetFiles(directory).Length != 0) throw new Exception("Kept recordings should release all sync bookkeeping");

            capture = Guid.NewGuid().ToString("D");
            rows = Records(capture);
            string next = WriteRecording(profile, capture, rows);
            queue.Update(SentBatch(directory, device, capture, rows, 0, 1, 2), "committed");
            queue.CleanupCommitted(CancellationToken.None);
            if (File.Exists(next) || !File.Exists(kept)) throw new Exception("Opting out must only delete newly confirmed recordings");
        }

        private static string[] Records(string capture)
        {
            const string utc = "\"utc\":\"2026-12-08T17:00:00.0000000Z\"";
            return new[] {
                "{\"session\":\"" + capture + "\",\"version\":1,\"kind\":\"start\"," + utc + "}",
                "{\"self\":{\"Goals\":2},\"game\":{},\"kind\":\"sample\"," + utc + "}",
                "{\"reason\":\"left-match\",\"partial\":true,\"kind\":\"end\"," + utc + "}"
            };
        }

        private static string SentBatch(string directory, string device, string capture, string[] rows, params int[] seqs)
        {
            string name = device + "-0000000000000000001-" + Guid.NewGuid() + "--" + Guid.NewGuid() + ".sent";
            string path = Path.Combine(directory, name);
            var envelopes = seqs.Select(seq =>
                "{\"capture\":\"" + capture + "\",\"seq\":" + seq + ",\"record\":" + rows[seq] + "}");
            WriteGzip(path, envelopes.ToArray(), "\n");
            return path;
        }

        private static void WriteGzip(string file, string[] lines, string newline)
        {
            using (var output = File.Create(file))
            using (var zip = new GZipStream(output, CompressionMode.Compress))
            using (var writer = new StreamWriter(zip, new UTF8Encoding(false)))
            {
                writer.NewLine = newline;
                foreach (string line in lines) writer.WriteLine(line);
            }
        }
    }
}
