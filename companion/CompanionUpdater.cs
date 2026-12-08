using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Reflection;
using System.Security.Cryptography;
using System.Security.Principal;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;

namespace NormCompanion
{
    internal sealed class CompanionRelease
    {
        internal const int MaxBytes = 25 * 1024 * 1024;
        internal readonly long Build;
        internal readonly int Size;
        internal readonly string Hash;

        private CompanionRelease(long build, int size, string hash) { Build = build; Size = size; Hash = hash; }

        internal static CompanionRelease Verify(string text, string key)
        {
            if (String.IsNullOrEmpty(text) || text.Length > 8192) throw new InvalidDataException("Invalid release manifest.");
            var fields = new JavaScriptSerializer { MaxJsonLength = 8192, RecursionLimit = 4 }
                .Deserialize<Dictionary<string, object>>(text);
            object buildValue, sizeValue, hashValue, signatureValue;
            if (fields == null || fields.Count != 4 || !fields.TryGetValue("build", out buildValue) ||
                !fields.TryGetValue("size", out sizeValue) || !fields.TryGetValue("sha256", out hashValue) ||
                !fields.TryGetValue("signature", out signatureValue) || !(buildValue is long || buildValue is int) ||
                !(sizeValue is int) || !(hashValue is string) || !(signatureValue is string))
                throw new InvalidDataException("Invalid release fields.");
            long build = Convert.ToInt64(buildValue, CultureInfo.InvariantCulture);
            int size = (int)sizeValue;
            string hash = (string)hashValue, encoded = (string)signatureValue;
            if (build <= 0 || build > 9007199254740991L || size <= 0 || size > MaxBytes ||
                !Regex.IsMatch(hash, @"\A[0-9a-f]{64}\z") || encoded.Length != 512)
                throw new InvalidDataException("Invalid release properties.");
            var modulus = Convert.FromBase64String(key);
            var signature = Convert.FromBase64String(encoded);
            if (modulus.Length != 384 || signature.Length != 384 || Convert.ToBase64String(signature) != encoded)
                throw new InvalidDataException("Invalid release signature.");
            byte[] content = Encoding.ASCII.GetBytes(String.Format(CultureInfo.InvariantCulture,
                "Norm Companion App update v1\n{0}\n{1}\n{2}\n", build, size, hash));
            using (var rsa = RSA.Create())
            {
                rsa.ImportParameters(new RSAParameters { Modulus = modulus, Exponent = new byte[] { 1, 0, 1 } });
                if (!rsa.VerifyData(content, signature, HashAlgorithmName.SHA256, RSASignaturePadding.Pkcs1))
                    throw new InvalidDataException("Release signature did not verify.");
            }
            return new CompanionRelease(build, size, hash);
        }

        internal static string HashOf(Stream stream)
        {
            using (var sha = SHA256.Create())
                return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
        }

        internal void CheckFile(Stream stream)
        {
            if (stream.Length != Size || HashOf(stream) != Hash) throw new InvalidDataException("Unexpected release content.");
        }
    }

    internal sealed class PendingCompanionUpdate : IDisposable
    {
        internal readonly string DirectoryPath;
        private bool handedOff;
        internal PendingCompanionUpdate(string directory) { DirectoryPath = directory; }
        internal void HandOff() { handedOff = true; }
        public void Dispose() { if (!handedOff) CompanionUpdater.ClearStage(DirectoryPath); }
    }

    internal sealed class PreparedCompanionInstall : IDisposable
    {
        private readonly PendingCompanionUpdate update;
        private readonly EventWaitHandle commit, cancel;
        private readonly Process helper;
        private bool committed, disposed;

        internal PreparedCompanionInstall(PendingCompanionUpdate pending, EventWaitHandle commit, EventWaitHandle cancel, Process helper)
        {
            update = pending; this.commit = commit; this.cancel = cancel; this.helper = helper;
        }
        internal bool Commit()
        {
            if (disposed || committed || helper.HasExited || !commit.Set()) return false;
            update.HandOff();
            committed = true;
            return true;
        }
        internal bool HasExited { get { return helper.HasExited; } }
        public void Dispose()
        {
            if (disposed) return;
            disposed = true;
            if (!committed) cancel.Set();
            cancel.Dispose(); commit.Dispose(); helper.Dispose();
        }
    }

    internal sealed class CompanionUpdater
    {
        internal const string ApplyArg = "--norm-apply-update";
        private const string ReadyVariable = "NORM_COMPANION_UPDATE_READY";
        private const string EventPrefix = @"Local\NormCompanion.Update.";
        private const string ManifestName = "release.json", CandidateName = "candidate.bin", HelperName = "apply.exe";
        private static readonly string[] StageNames = { ManifestName, CandidateName, HelperName };
        private static readonly UTF8Encoding Utf8 = new UTF8Encoding(false, true);
        private static readonly HttpClient Network = new HttpClient(new HttpClientHandler {
            AllowAutoRedirect = false, UseCookies = false, UseDefaultCredentials = false
        }) { Timeout = TimeSpan.FromMinutes(2) };
        private readonly Uri origin;
        private readonly long build;
        private readonly string key, root;
        private readonly HttpClient client;

        internal CompanionUpdater(Uri origin, long build, string key, string root, HttpClient client)
        {
            this.origin = origin; this.build = build; this.key = key;
            this.root = Path.GetFullPath(root); this.client = client;
        }

        private static string DefaultRoot()
        {
            return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Norm Companion", "updates");
        }
        private static bool Elevated()
        {
            using (var identity = WindowsIdentity.GetCurrent())
                return new WindowsPrincipal(identity).IsInRole(WindowsBuiltInRole.Administrator);
        }
        internal static CompanionUpdater CreateDefault()
        {
            if (Elevated()) return null;
            return FromAssembly(DefaultRoot());
        }
        internal static CompanionUpdater FromAssembly(string root)
        {
            var metadata = typeof(CompanionUpdater).Assembly.GetCustomAttributes<AssemblyMetadataAttribute>()
                .ToDictionary(a => a.Key, a => a.Value);
            Uri origin = BrowserLaunch.VerifiedRelay();
            long version;
            string number, modulus;
            if (origin == null || !metadata.TryGetValue("NormUpdateBuild", out number) ||
                !Int64.TryParse(number, NumberStyles.None, CultureInfo.InvariantCulture, out version) || version <= 0 ||
                !metadata.TryGetValue("NormUpdateKey", out modulus) || String.IsNullOrEmpty(modulus)) return null;
            return new CompanionUpdater(origin, version, modulus, root, Network);
        }

        internal async Task<PendingCompanionUpdate> CheckAsync(CancellationToken token)
        {
            using (var timeout = CancellationTokenSource.CreateLinkedTokenSource(token))
            {
                timeout.CancelAfter(TimeSpan.FromMinutes(2));
                if (Directory.Exists(root)) PruneStages();
                string manifest;
                using (var memory = new MemoryStream())
                {
                    await Download("/download/update.json", memory, 8192, false, timeout.Token).ConfigureAwait(false);
                    manifest = Utf8.GetString(memory.ToArray());
                }
                var release = CompanionRelease.Verify(manifest, key);
                if (release.Build <= build || RecentlyFailed(release.Build)) return null;

                if (!Directory.Exists(root))
                {
                    var ancestor = new DirectoryInfo(root);
                    while (!ancestor.Exists && ancestor.Parent != null) ancestor = ancestor.Parent;
                    RequirePlain(ancestor.FullName);
                    Directory.CreateDirectory(root);
                }
                RequirePlain(root);
                string directory = Path.Combine(root, Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(directory);
                var pending = new PendingCompanionUpdate(directory);
                try
                {
                    RequirePlain(directory);
                    using (var output = new FileStream(Path.Combine(directory, CandidateName), FileMode.CreateNew,
                        FileAccess.ReadWrite, FileShare.None, 65536, true))
                    {
                        await Download("/download/Norm%20Companion%20App.exe", output, release.Size, true, timeout.Token)
                            .ConfigureAwait(false);
                        output.Flush(true); output.Position = 0; release.CheckFile(output);
                    }
                    File.WriteAllText(Path.Combine(directory, ManifestName), manifest, Utf8);
                    return pending;
                }
                catch { pending.Dispose(); throw; }
            }
        }

        private async Task Download(string path, Stream output, int limit, bool exact, CancellationToken token)
        {
            using (var request = new HttpRequestMessage(HttpMethod.Get, new Uri(origin, path)))
            using (var response = await client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, token).ConfigureAwait(false))
            {
                if (response.StatusCode != HttpStatusCode.OK) throw new HttpRequestException("Companion update request failed.");
                long? length = response.Content.Headers.ContentLength;
                if (length.HasValue && (length > limit || (exact && length != limit)))
                    throw new InvalidDataException("Unexpected update download length.");
                // Framework streams can keep a socket read alive after the token was canceled.
                using (token.Register(response.Dispose))
                using (var input = await response.Content.ReadAsStreamAsync().ConfigureAwait(false))
                {
                    var buffer = new byte[16384];
                    int read, total = 0;
                    while ((read = await input.ReadAsync(buffer, 0, buffer.Length, token).ConfigureAwait(false)) != 0)
                    {
                        total += read;
                        if (total > limit) throw new InvalidDataException("Update download is too large.");
                        await output.WriteAsync(buffer, 0, read, token).ConfigureAwait(false);
                    }
                    if (exact && total != limit) throw new InvalidDataException("Update download was incomplete.");
                }
            }
        }

        // None of the install arguments are file paths. The helper only replaces the running old companion it verified.
        internal Task<PreparedCompanionInstall> PrepareInstallAsync(PendingCompanionUpdate update, bool showWindow,
            CancellationToken token)
        {
            return Task.Run(() => Prepare(update, showWindow, token), token);
        }

        private PreparedCompanionInstall Prepare(PendingCompanionUpdate update, bool showWindow, CancellationToken token)
        {
            token.ThrowIfCancellationRequested();
            if (!IsStage(update.DirectoryPath) || RecentlyFailed(ReadRelease(update.DirectoryPath).Build)) return null;
            string helperPath = Path.Combine(update.DirectoryPath, HelperName);
            string self = Assembly.GetEntryAssembly().Location;
            if (!File.Exists(helperPath)) File.Copy(self, helperPath);
            RequirePlain(helperPath);
            if (!SameContents(self, helperPath)) throw new InvalidDataException("Unexpected companion update helper.");
            string nonce = Guid.NewGuid().ToString("N");
            using (var ready = NewEvent(nonce, "prepared"))
            {
                var commit = NewEvent(nonce, "commit");
                var cancel = NewEvent(nonce, "cancel");
                PreparedCompanionInstall ticket = null;
                try
                {
                    using (var parent = Process.GetCurrentProcess())
                    {
                        string arguments = String.Format(CultureInfo.InvariantCulture, "{0} {1} {2} {3} {4}", ApplyArg,
                            parent.Id, parent.StartTime.ToUniversalTime().Ticks, nonce, showWindow ? "open" : "tray");
                        ticket = new PreparedCompanionInstall(update, commit, cancel,
                            Process.Start(StartInfo(helperPath, arguments)));
                    }
                    var waits = new WaitHandle[] { ready, token.WaitHandle };
                    var watch = Stopwatch.StartNew();
                    int signaled;
                    do { signaled = WaitHandle.WaitAny(waits, 125); }
                    while (signaled == WaitHandle.WaitTimeout && !ticket.HasExited && watch.Elapsed < TimeSpan.FromSeconds(15));
                    if (signaled != 0)
                    {
                        token.ThrowIfCancellationRequested();
                        return null;
                    }
                    var result = ticket;
                    ticket = null;
                    return result;
                }
                catch
                {
                    if (ticket == null) { cancel.Dispose(); commit.Dispose(); }
                    throw;
                }
                finally { if (ticket != null) ticket.Dispose(); }
            }
        }

        private static EventWaitHandle NewEvent(string nonce, string purpose)
        {
            return new EventWaitHandle(false, EventResetMode.ManualReset, EventPrefix + nonce + "." + purpose);
        }
        private static EventWaitHandle OpenEvent(string nonce, string purpose)
        {
            return EventWaitHandle.OpenExisting(EventPrefix + nonce + "." + purpose);
        }
        private static ProcessStartInfo StartInfo(string path, string arguments)
        {
            return new ProcessStartInfo(path, arguments) {
                WorkingDirectory = Path.GetDirectoryName(path), UseShellExecute = false, CreateNoWindow = true
            };
        }
        private bool IsStage(string directory)
        {
            Guid id;
            if (!Guid.TryParseExact(Path.GetFileName(directory), "N", out id) ||
                !String.Equals(Path.GetDirectoryName(directory), root, StringComparison.OrdinalIgnoreCase)) return false;
            RequirePlain(directory);
            return true;
        }
        private CompanionRelease ReadRelease(string directory)
        {
            var file = new FileInfo(Path.Combine(directory, ManifestName));
            RequirePlain(file.FullName);
            if (file.Length > 8192) throw new InvalidDataException("Oversized update manifest.");
            var release = CompanionRelease.Verify(File.ReadAllText(file.FullName, Utf8), key);
            if (release.Build <= build) throw new InvalidDataException("Refusing an older companion release.");
            return release;
        }

        internal static bool RunHelperIfRequested(string[] args)
        {
            if (args.Length == 0 || args[0] != ApplyArg) return false;
            if (!Elevated()) RunHelper(args, DefaultRoot());
            return true;
        }
        // Tests can supply an isolated staging root. The production entry point always selects DefaultRoot().
        internal static void RunHelper(string[] args, string root)
        {
            try
            {
                int pid;
                long start;
                Guid id;
                if (args.Length != 5 || args[0] != ApplyArg || !Int32.TryParse(args[1], NumberStyles.None,
                    CultureInfo.InvariantCulture, out pid) || !Int64.TryParse(args[2], NumberStyles.None,
                    CultureInfo.InvariantCulture, out start) || !Guid.TryParseExact(args[3], "N", out id) ||
                    (args[4] != "tray" && args[4] != "open")) return;
                var updater = FromAssembly(root);
                if (updater == null) return;
                updater.Apply(pid, start, id.ToString("N"), args[4] == "open");
            }
            catch (Exception) { /* A revoked ticket or read-only installation leaves the current app usable. */ }
        }
        private void Apply(int pid, long start, string nonce, bool show)
        {
            string helper = Assembly.GetEntryAssembly().Location, directory = Path.GetDirectoryName(helper);
            if (!IsStage(directory) || Path.GetFileName(helper) != HelperName) return;
            var release = ReadRelease(directory);
            using (var parent = Process.GetProcessById(pid))
            using (var ready = OpenEvent(nonce, "prepared"))
            using (var commit = OpenEvent(nonce, "commit"))
            using (var cancel = OpenEvent(nonce, "cancel"))
            {
                if (parent.StartTime.ToUniversalTime().Ticks != start) return;
                string target = parent.MainModule.FileName;
                RequirePlain(target);
                if (!String.Equals(Path.GetExtension(target), ".exe", StringComparison.OrdinalIgnoreCase) ||
                    target.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase) ||
                    !SameContents(target, helper)) return;
                string sibling = Path.Combine(Path.GetDirectoryName(target), ".norm-update-" + nonce);
                string incoming = sibling + ".tmp", backup = sibling + ".previous";
                bool installing = false;
                try
                {
                    string candidate = Path.Combine(directory, CandidateName);
                    RequirePlain(candidate);
                    using (var input = File.OpenRead(candidate))
                    using (var output = new FileStream(incoming, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None))
                    {
                        if (input.Length != release.Size) return;
                        input.CopyTo(output); output.Flush(true); output.Position = 0; release.CheckFile(output);
                    }
                    ready.Set();
                    if (WaitHandle.WaitAny(new WaitHandle[] { cancel, commit }, TimeSpan.FromSeconds(45)) != 1 ||
                        !parent.WaitForExit(90000)) return;
                    installing = true;
                    bool replaced = false;
                    try
                    {
                        RequirePlain(target); RequirePlain(incoming);
                        if (!SameContents(target, helper)) return;
                        using (var check = File.OpenRead(incoming)) release.CheckFile(check);
                        File.Replace(incoming, target, backup);
                        replaced = true;
                        using (var installed = File.OpenRead(target)) release.CheckFile(installed);
                        if (Launch(target, show, nonce))
                        {
                            TryDelete(backup);
                            return;
                        }
                    }
                    catch (Exception) { /* The old process has exited. Restore and relaunch below if safe. */ }
                    RememberFailure(release.Build);
                    if (replaced)
                    {
                        // Never roll back changes made by a newer updater or by the user.
                        using (var current = File.OpenRead(target)) release.CheckFile(current);
                        if (!SameContents(backup, helper)) return;
                        File.Replace(backup, target, null);
                    }
                    if (SameContents(target, helper))
                        using (Process.Start(StartInfo(target, show ? "" : "--norm-updated-tray"))) { }
                }
                finally
                {
                    TryDelete(incoming);
                    if (installing)
                    {
                        // The helper is still running here. PruneStages removes it on a subsequent check.
                        TryDelete(Path.Combine(directory, CandidateName));
                        TryDelete(Path.Combine(directory, ManifestName));
                    }
                }
            }
        }

        private static bool Launch(string target, bool show, string nonce)
        {
            using (var ready = NewEvent(nonce, "running"))
            {
                var info = StartInfo(target, show ? "" : "--norm-updated-tray");
                info.EnvironmentVariables[ReadyVariable] = nonce;
                using (var app = Process.Start(info))
                {
                    var watch = Stopwatch.StartNew();
                    while (watch.Elapsed < TimeSpan.FromSeconds(30))
                    {
                        if (ready.WaitOne(150)) return true;
                        if (app.HasExited) return ready.WaitOne(0);
                    }
                    // A slow or busy live app owns the executable. Never terminate it to roll back.
                    return !app.HasExited;
                }
            }
        }
        internal static void SignalReady()
        {
            string value = Environment.GetEnvironmentVariable(ReadyVariable);
            if (value == null) return;
            Environment.SetEnvironmentVariable(ReadyVariable, null);
            Guid id;
            if (!Guid.TryParseExact(value, "N", out id)) return;
            try { using (var ready = OpenEvent(id.ToString("N"), "running")) ready.Set(); }
            catch (WaitHandleCannotBeOpenedException) { }
            catch (UnauthorizedAccessException) { }
        }

        private bool RecentlyFailed(long version)
        {
            string path = Path.Combine(root, "last-failure");
            if (!File.Exists(path)) return false;
            RequirePlain(path);
            return new FileInfo(path).Length < 64 && File.GetLastWriteTimeUtc(path) > DateTime.UtcNow.AddDays(-1) &&
                File.ReadAllText(path) == version.ToString(CultureInfo.InvariantCulture);
        }
        private void RememberFailure(long version)
        {
            try
            {
                string path = Path.Combine(root, "last-failure");
                if (File.Exists(path)) RequirePlain(path);
                File.WriteAllText(path, version.ToString(CultureInfo.InvariantCulture));
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
        private static bool SameContents(string a, string b)
        {
            using (var left = File.OpenRead(a))
            using (var right = File.OpenRead(b))
                return left.Length == right.Length && CompanionRelease.HashOf(left) == CompanionRelease.HashOf(right);
        }
        // The release helper never follows filesystem links when replacing executables or pruning its own files.
        private static void RequirePlain(string path)
        {
            if (path.StartsWith(@"\\", StringComparison.Ordinal)) throw new IOException("Unsupported update location.");
            for (string item = Path.GetFullPath(path); item != null; item = Path.GetDirectoryName(item))
                if ((File.GetAttributes(item) & FileAttributes.ReparsePoint) != 0) throw new IOException("Linked update location.");
        }
        private void PruneStages()
        {
            RequirePlain(root);
            foreach (var directory in Directory.GetDirectories(root))
            {
                try
                {
                    if (IsStage(directory) && Directory.GetLastWriteTimeUtc(directory) < DateTime.UtcNow.AddDays(-1))
                        ClearStage(directory);
                }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
        }
        internal static void ClearStage(string directory)
        {
            try
            {
                RequirePlain(directory);
                foreach (var name in StageNames) TryDelete(Path.Combine(directory, name));
                Directory.Delete(directory, false);
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
        private static void TryDelete(string path)
        {
            try { if (File.Exists(path)) { RequirePlain(path); File.Delete(path); } }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
    }
}
