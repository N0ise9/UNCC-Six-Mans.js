using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace NormCompanion
{
    internal sealed class UnsupportedReplayException : Exception { }

    // Only the parser bundled in the signed companion is executed. Neither names from a replay nor
    // account IDs are command-line arguments; the sole argument is a local file chosen by the user.
    internal static class ReplayReader
    {
        internal const long MaxFile = 32L * 1024 * 1024;
        private const int MaxOutput = 16 * 1024 * 1024;
        private const string Resource = "NormCompanion.ReplayReader.exe";

        internal static string Read(string owner, string file, CancellationToken stop)
        {
            stop.ThrowIfCancellationRequested();
            string scratch = Directory.CreateDirectory(Path.Combine(Path.GetTempPath(), "norm-replay-" + Guid.NewGuid().ToString("N"))).FullName;
            string tool = Path.Combine(scratch, "ReplayReader.exe");
            try
            {
                var assembly = Assembly.GetExecutingAssembly();
                using (var embedded = assembly.GetManifestResourceStream(Resource))
                {
                    if (embedded == null) throw new IOException("Replay reader is unavailable.");
                    using (var output = new FileStream(tool, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                        embedded.CopyTo(output);
                }
                // Keep the verified image closed to writes and replacement throughout the subprocess.
                using (var locked = new FileStream(tool, FileMode.Open, FileAccess.Read, FileShare.Read))
                using (var embedded = assembly.GetManifestResourceStream(Resource))
                using (var hash = SHA256.Create())
                {
                    if (!String.Equals(Convert.ToBase64String(hash.ComputeHash(locked)), Convert.ToBase64String(hash.ComputeHash(embedded)), StringComparison.Ordinal))
                        throw new IOException("Replay reader did not match this release.");
                    return Run(tool, scratch, owner, file, stop);
                }
            }
            finally
            {
                try { File.Delete(tool); Directory.Delete(scratch); }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
        }

        private static string Run(string tool, string scratch, string owner, string file, CancellationToken stop)
        {
            var start = new ProcessStartInfo {
                FileName = tool, Arguments = "\"" + file + "\"", WorkingDirectory = scratch,
                UseShellExecute = false, CreateNoWindow = true, RedirectStandardInput = true,
                RedirectStandardOutput = true, RedirectStandardError = true
            };
            // A replay decoder needs the system libraries and a temp directory, not bot or launcher secrets.
            start.EnvironmentVariables.Clear();
            start.EnvironmentVariables["SystemRoot"] = Environment.GetEnvironmentVariable("SystemRoot");
            start.EnvironmentVariables["PATH"] = Environment.SystemDirectory;
            start.EnvironmentVariables["TEMP"] = scratch;
            start.EnvironmentVariables["TMP"] = scratch;
            using (var process = Process.Start(start))
            using (var deadline = CancellationTokenSource.CreateLinkedTokenSource(stop))
            using (deadline.Token.Register(() => {
                try { process.Kill(); }
                catch (InvalidOperationException) { }
                catch (System.ComponentModel.Win32Exception) { }
            }))
            {
                deadline.CancelAfter(TimeSpan.FromSeconds(90));
                process.StandardInput.WriteLine(owner);
                process.StandardInput.Close();
                var stderr = process.StandardError.BaseStream.CopyToAsync(Stream.Null);
                try
                {
                    var buffer = new byte[32768];
                    using (var output = new MemoryStream())
                    {
                        int n;
                        while ((n = process.StandardOutput.BaseStream.Read(buffer, 0, buffer.Length)) != 0)
                        {
                            if (output.Length + n > MaxOutput) throw new UnsupportedReplayException();
                            output.Write(buffer, 0, n);
                        }
                        process.WaitForExit();
                        stderr.GetAwaiter().GetResult();
                        stop.ThrowIfCancellationRequested();
                        if (deadline.IsCancellationRequested) throw new IOException("Replay reader timed out.");
                        if (process.ExitCode == 3) return null;
                        if (process.ExitCode == 4) throw new UnsupportedReplayException();
                        if (process.ExitCode != 0) throw new IOException("Replay reader could not finish.");
                        return new UTF8Encoding(false, true).GetString(output.GetBuffer(), 0, (int)output.Length);
                    }
                }
                finally
                {
                    if (!process.HasExited) deadline.Cancel();
                    process.WaitForExit();
                    stderr.GetAwaiter().GetResult();
                }
            }
        }
    }
}
