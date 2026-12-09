using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace NormCompanion
{
    internal sealed class ReplayImporter : IDisposable
    {
        private readonly object gate = new object();
        private readonly string root, demos;
        private readonly Func<string> owner, pairing;
        private readonly Func<string,string,string,bool> queue;
        private readonly Func<string,string,CancellationToken,string> read;
        private readonly SemaphoreSlim signal = new SemaphoreSlim(0, 1);
        private readonly CancellationTokenSource stop = new CancellationTokenSource();
        private readonly Dictionary<string,DateTime> retry = new Dictionary<string,DateTime>();
        private readonly Task worker;
        private readonly TimeSpan interval;
        private CancellationTokenSource reading;
        private string player, device, scope, status;
        private DateTime? since;

        internal ReplayImporter(string root, string demos, Func<string> owner, Func<string> pairing,
            Func<string,string,string,bool> queue, Func<string,string,CancellationToken,string> read = null,
            TimeSpan? interval = null)
        {
            this.root = Path.Combine(root, "replay-import");
            this.demos = demos;
            this.owner = owner;
            this.pairing = pairing;
            this.queue = queue;
            this.read = read ?? ReplayReader.Read;
            this.interval = interval ?? TimeSpan.FromSeconds(20);
            worker = Task.Run((Func<Task>)RunAsync);
        }

        internal static string DefaultFolder()
        {
            return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), @"My Games\Rocket League\TAGame\Demos");
        }

        internal void Refresh()
        {
            lock (gate)
            {
                // The device changes even if the same Rocket League player pairs with another guild.
                var nextDevice = pairing();
                var nextPlayer = owner();
                if (!Supported(nextPlayer) || String.IsNullOrEmpty(nextDevice) || nextDevice != pairing())
                    nextDevice = nextPlayer = null;
                if (nextDevice == device && nextPlayer == player) return;
                CancelRead();
                device = nextDevice;
                player = nextPlayer;
                scope = device == null ? null : Path.Combine(root, Hash(player + "|" + device));
                status = null;
                since = null;
                retry.Clear();
                if (scope != null)
                {
                    DateTime value;
                    try
                    {
                        var state = File.ReadAllText(Path.Combine(scope, "watch-since"));
                        if (DateTime.TryParseExact(state, "O", CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out value))
                            since = value.ToUniversalTime();
                    }
                    catch (IOException) { }
                    catch (UnauthorizedAccessException) { }
                }
                Wake();
            }
        }

        private static bool Supported(string id)
        {
            if (id == null) return false;
            return System.Text.RegularExpressions.Regex.IsMatch(id, @"\A(?:Steam\|[0-9]{17}|Epic\|[a-fA-F0-9]{32})\|0\z");
        }

        internal bool Available { get { lock (gate) return scope != null; } }
        internal bool Enabled { get { lock (gate) return since.HasValue; } }
        internal string Status
        {
            get { lock (gate) return status ?? (scope == null ? "Pair a Steam or Epic player to import saved replays." :
                since.HasValue ? "Watching for newly saved replays." : "Choose an existing replay or enable automatic import."); }
        }

        internal void SetEnabled(bool enabled)
        {
            Refresh();
            lock (gate)
            {
                if (scope == null || since.HasValue == enabled) return;
                var state = Path.Combine(scope,"watch-since");
                if (enabled)
                {
                    var now = DateTime.UtcNow;
                    Write(state,now.ToString("O",CultureInfo.InvariantCulture));
                    since = now;
                }
                else
                {
                    File.Delete(state);
                    since = null;
                    CancelRead();
                }
                status = null;
                Wake();
            }
        }

        internal void SelectFiles(IEnumerable<string> files)
        {
            Refresh();
            lock (gate)
            {
                if (scope == null) return;
                foreach (var file in files)
                {
                    string path = Path.GetFullPath(file);
                    if (!IsReplay(path)) continue;
                    Write(Path.Combine(scope, "manual", Hash(path.ToUpperInvariant())),path);
                }
                retry.Clear();
                status = "Checking selected replays…";
                Wake();
            }
        }

        private static bool IsReplay(string file)
        {
            return Path.IsPathRooted(file) && String.Equals(Path.GetExtension(file), ".replay", StringComparison.OrdinalIgnoreCase);
        }

        private static string Hash(string text)
        {
            using (var hash = SHA256.Create())
                return BitConverter.ToString(hash.ComputeHash(Encoding.UTF8.GetBytes(text)),0,16).Replace("-", "");
        }

        private static void Write(string target, string value)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(target));
            string temp = Path.Combine(Path.GetDirectoryName(target),Guid.NewGuid().ToString("N")+".tmp");
            try
            {
                File.WriteAllText(temp,value,new UTF8Encoding(false));
                if (File.Exists(target)) File.Replace(temp,target,null);
                else File.Move(temp,target);
            }
            finally { File.Delete(temp); }
        }

        private async Task RunAsync()
        {
            var cancel = stop.Token;
            while (!cancel.IsCancellationRequested)
            {
                try
                {
                    Refresh();
                    string current;
                    DateTime? enabledAt;
                    lock (gate) { current = scope; enabledAt = since; }
                    if (current != null) Scan(current,enabledAt);
                }
                catch (Exception ex)
                {
                    if (!IsFileError(ex) && !(ex is OperationCanceledException)) throw;
                }
                try { await signal.WaitAsync(interval, cancel).ConfigureAwait(false); }
                catch (OperationCanceledException) { break; }
            }
        }

        private void Scan(string current, DateTime? enabledAt)
        {
            string manualDirectory = Path.Combine(current,"manual");
            if (Directory.Exists(manualDirectory))
            {
                foreach (var request in Directory.EnumerateFiles(manualDirectory))
                {
                    if (Path.GetFileName(request).Length != 32) continue;
                    if (!Active(current,false)) return;
                    try
                    {
                        var path = File.ReadAllText(request);
                        if (!IsReplay(path) || !File.Exists(path))
                        {
                            SetStatus(current,"Selected replay could not be found. Choose it again.");
                            File.Delete(request);
                        }
                        else if (TryFile(current,path,true)) File.Delete(request);
                    }
                    catch (Exception ex) { if (!IsFileError(ex)) throw; }
                }
            }
            if (!enabledAt.HasValue || !Directory.Exists(demos)) return;
            foreach (var file in new DirectoryInfo(demos).EnumerateFiles("*.replay",SearchOption.TopDirectoryOnly))
            {
                if (!Active(current,true)) return;
                lock (gate) if (since != enabledAt) return;
                // The watermark survives idle periods and restarts. Older replays require an explicit file choice.
                if (IsReplay(file.FullName) && file.LastWriteTimeUtc >= enabledAt.Value) TryFile(current,file.FullName,false);
            }
        }

        private bool TryFile(string current, string path, bool manual)
        {
            var info = new FileInfo(path);
            string receipt = null;
            try
            {
                if (!info.Exists) return false;
                string revision = Hash(info.FullName.ToUpperInvariant() + "|" + info.Length.ToString(CultureInfo.InvariantCulture) +
                    "|" + info.LastWriteTimeUtc.Ticks.ToString(CultureInfo.InvariantCulture));
                receipt = Path.Combine(current,"receipts",revision);
                if (File.Exists(receipt))
                {
                    if (manual) SetStatus(current,File.ReadAllText(receipt));
                    return true;
                }
                lock (gate)
                {
                    DateTime next;
                    if (retry.TryGetValue(receipt,out next) && DateTime.UtcNow < next) return false;
                }
                if (info.Length == 0 || info.LastWriteTimeUtc > DateTime.UtcNow.AddSeconds(-3)) return false;
                if (info.Length > ReplayReader.MaxFile) throw new UnsupportedReplayException();
                using (var source = new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read))
                using (var cancellation = CancellationTokenSource.CreateLinkedTokenSource(stop.Token))
                {
                    // Hold a read lease through decoding: wait for the game/writer and do not mark an unfinished file.
                    if (source.Length != info.Length || File.GetLastWriteTimeUtc(path) != info.LastWriteTimeUtc) return false;
                    string id, binding;
                    lock (gate)
                    {
                        if (!Active(current,!manual)) return false;
                        reading = cancellation;
                        id = player;
                        binding = device;
                    }
                    try
                    {
                        SetStatus(current,"Reading saved replay…");
                        var json = read(id,path,cancellation.Token);
                        cancellation.Token.ThrowIfCancellationRequested();
                        if (!Active(current,!manual)) return false;
                        if (json != null && !queue(id,binding,json)) throw new IOException("Replay handoff unavailable.");
                        string result = json == null ? "Linked player not found in that replay." : "Replay queued for sync.";
                        Write(receipt,result);
                        SetStatus(current,result);
                        return true;
                    }
                    finally { lock (gate) reading = null; }
                }
            }
            catch (OperationCanceledException) { return false; }
            catch (Exception ex)
            {
                if (!IsFileError(ex) && !(ex is UnsupportedReplayException) && !(ex is InvalidOperationException) &&
                    !(ex is InvalidDataException) && !(ex is FormatException) && !(ex is CryptographicException)) throw;
                SetStatus(current,ex is UnsupportedReplayException ? "Replay format or size is unsupported." : "Replay import will retry.");
                // Unsupported formats can become readable after a companion update. Do not write a permanent receipt.
                if (receipt != null)
                    lock (gate) if (current == scope) retry[receipt] = DateTime.UtcNow.AddMinutes(ex is UnsupportedReplayException ? 60 : 1);
                return false;
            }
        }

        private bool Active(string current,bool automatic)
        {
            lock (gate) return !stop.IsCancellationRequested && current == scope && device == pairing() &&
                player == owner() && (!automatic || since.HasValue);
        }

        private static bool IsFileError(Exception ex)
        {
            return ex is IOException || ex is UnauthorizedAccessException || ex is System.Security.SecurityException ||
                ex is System.ComponentModel.Win32Exception || ex is ArgumentException || ex is NotSupportedException;
        }

        private void SetStatus(string current,string value) { lock (gate) if (current == scope) status = value; }
        private void CancelRead() { if (reading != null) reading.Cancel(); }
        private void Wake() { if (signal.CurrentCount == 0) { try { signal.Release(); } catch (SemaphoreFullException) { } } }
        internal void Stop() { lock (gate) { if (!stop.IsCancellationRequested) stop.Cancel(); CancelRead(); } }
        internal Task Completion { get { return worker; } }
        public void Dispose() { Stop(); worker.GetAwaiter().GetResult(); signal.Dispose(); stop.Dispose(); }
    }
}
