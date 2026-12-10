using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Threading;
using System.Threading.Tasks;

namespace NormCompanion
{
    internal sealed class ReplayImporter : IDisposable
    {
        private readonly object gate = new object();
        private readonly string root;
        private readonly string[] replayFolders;
        private readonly Func<string> owner, pairing;
        private readonly Func<string,string,string,string> queue;
        private readonly Func<string,string,string,DateTime,string> queueWatched;
        private readonly Func<string,string,CancellationToken,string> read;
        private readonly SemaphoreSlim signal = new SemaphoreSlim(0, 1);
        private readonly CancellationTokenSource stop = new CancellationTokenSource();
        private readonly Dictionary<string,DateTime> retry = new Dictionary<string,DateTime>();
        private readonly Task worker;
        private readonly TimeSpan interval;
        private CancellationTokenSource reading;
        private string player, device, scope, status, watchStatus, lastIssue;
        private HashSet<string> pendingUpgrades;
        private bool upgradesWithContext;
        internal const string ContextReceipts = "walkthrough-demo-receipts";
        private DateTime? since, initialWatchFrom;
        private bool preferenceLoaded;

        private readonly Action<string,string,string,string,bool,CancellationToken> seriesImport;
        private readonly Func<string,bool> contextEnabled;
        internal ReplayImporter(string root, IEnumerable<string> demoFolders, Func<string> owner, Func<string> pairing,
            Func<string,string,string,string> queue, Func<string,string,CancellationToken,string> read = null,
            TimeSpan? interval = null, Action<string,string,string,string,bool,CancellationToken> seriesImport = null,
            Func<string,bool> contextEnabled = null, Func<string,string,string,DateTime,string> queueWatched = null)
        {
            this.root = Path.Combine(root, "replay-import");
            var folders = new List<string>();
            var unique = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (var candidate in demoFolders)
            {
                if (String.IsNullOrEmpty(candidate)) continue;
                var folder = Path.GetFullPath(candidate).TrimEnd(Path.DirectorySeparatorChar,Path.AltDirectorySeparatorChar);
                if (!unique.Add(folder)) continue;
                folders.Add(folder);
                if (String.Equals(Path.GetFileName(folder),"Demos",StringComparison.OrdinalIgnoreCase))
                {
                    var epic = Path.Combine(Path.GetDirectoryName(folder),"DemosEpic");
                    if (unique.Add(epic)) folders.Add(epic);
                }
            }
            replayFolders = folders.ToArray();
            this.owner = owner;
            this.pairing = pairing;
            this.queue = queue;
            this.queueWatched = queueWatched;
            this.read = read ?? ReplayReader.Read;
            this.seriesImport = seriesImport;
            this.contextEnabled = contextEnabled ?? (binding => true);
            this.interval = interval ?? TimeSpan.FromSeconds(20);
            worker = Task.Run((Func<Task>)RunAsync);
        }

        internal static string[] DefaultGameFolders()
        {
            var documents = Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments,Environment.SpecialFolderOption.DoNotVerify);
            var profile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            var local = String.IsNullOrEmpty(profile) ? null : Path.Combine(profile,"Documents");
            var folders = new List<string>();
            foreach (var root in new[] {documents,local})
            {
                if (String.IsNullOrEmpty(root)) continue;
                var game = Path.GetFullPath(Path.Combine(root,@"My Games\Rocket League\TAGame"));
                if (!folders.Exists(folder=>String.Equals(folder,game,StringComparison.OrdinalIgnoreCase))) folders.Add(game);
            }
            return folders.ToArray();
        }

        internal string BrowseFolder(bool epic)
        {
            var preferred = epic ? "DemosEpic" : "Demos";
            return Array.Find(replayFolders,folder => String.Equals(Path.GetFileName(folder),preferred,StringComparison.OrdinalIgnoreCase) &&
                Directory.Exists(folder)) ?? Array.Find(replayFolders,Directory.Exists);
        }

        internal void Refresh()
        {
            lock (gate)
            {
                // The device changes even if the same Rocket League player pairs with another guild.
                var nextDevice = pairing();
                var nextPlayer = owner();
                if (!ReplayPreferenceFile.Supported(nextPlayer) || String.IsNullOrEmpty(nextDevice) || nextDevice != pairing())
                    nextDevice = nextPlayer = null;
                if (nextDevice != device || nextPlayer != player)
                {
                    CancelRead();
                    device = nextDevice;
                    player = nextPlayer;
                    scope = device == null ? null : Path.Combine(root, ReplayPreferenceFile.Hash(player + "|" + device));
                    status = null;
                    watchStatus = null;
                    lastIssue = null;
                    pendingUpgrades = null;
                    since = null;
                    preferenceLoaded = false;
                    // Older builds removed the timestamp when switched off and kept the pairing folder.
                    initialWatchFrom = scope != null && !Directory.Exists(scope) ? (DateTime?)DateTime.UtcNow : null;
                    retry.Clear();
                    Wake();
                }
                if (scope == null || preferenceLoaded) return;
                try
                {
                    string state = Path.Combine(scope,"watch-since");
                    string saved = ReplayPreferenceFile.ReadOptional(state);
                    if (saved == null) SavePreference(initialWatchFrom);
                    else since = ReplayPreferenceFile.WatchSince(saved);
                    preferenceLoaded = true;
                    status = null;
                }
                catch (IOException) { status = "Replay import will retry reading your settings."; }
                catch (UnauthorizedAccessException) { status = "Replay import will retry reading your settings."; }
            }
        }

        private void SavePreference(DateTime? from)
        {
            ReplayPreferenceFile.Write(Path.Combine(scope,"watch-since"), from.HasValue ? from.Value.ToString("O",CultureInfo.InvariantCulture) : "off");
            since = from;
        }

        internal bool Available { get { lock (gate) return scope != null; } }
        internal bool Enabled { get { lock (gate) return since.HasValue; } }
        internal string Status
        {
            get { lock (gate) {
                var text = status ?? (scope == null ? "Pair a Steam or Epic player to import saved replays." :
                    since.HasValue ? "Watching for newly saved replays." : "Choose an existing replay or enable automatic import.");
                if (since.HasValue && watchStatus != null) text += Environment.NewLine + watchStatus;
                return lastIssue == null ? text : text + Environment.NewLine + lastIssue;
            } }
        }

        internal void SetEnabled(bool enabled)
        {
            Refresh();
            lock (gate)
            {
                if (scope == null || (preferenceLoaded && since.HasValue == enabled)) return;
                SavePreference(enabled ? (DateTime?)DateTime.UtcNow : null);
                preferenceLoaded = true;
                if (!enabled) CancelRead();
                status = null;
                watchStatus = null;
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
                    ReplayPreferenceFile.Write(Path.Combine(scope, "manual", ReplayPreferenceFile.Hash(path.ToUpperInvariant())),path);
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
            bool foundFolder = false, readError = false;
            try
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
                    catch (Exception ex) { if (!IsFileError(ex)) throw; readError = true; }
                }
            }
            catch (DirectoryNotFoundException) { }
            catch (Exception ex) { if (!IsFileError(ex)) throw; readError = true; }
            bool includeContext = enabledAt.HasValue && seriesImport != null && contextEnabled(pairing());
            var upgrades = Upgrades(current,includeContext);
            if (!enabledAt.HasValue && upgrades.Count == 0) return;
            FileInfo latest = null;
            foreach (string folder in replayFolders)
            {
                try
                {
                    foreach (var file in new DirectoryInfo(folder).EnumerateFiles("*.replay",SearchOption.TopDirectoryOnly))
                    {
                        if (!Active(current,false)) return;
                        lock (gate) if (since != enabledAt) return;
                        try
                        {
                            if (!IsReplay(file.FullName)) continue;
                            if (enabledAt.HasValue && file.LastWriteTimeUtc >= enabledAt.Value)
                            {
                                if (latest == null || file.LastWriteTimeUtc > latest.LastWriteTimeUtc) latest = file;
                                TryFile(current,file.FullName,false);
                            }
                            else if (upgrades.Count != 0)
                            {
                                var selectedRevision = Revision(file);
                                if (upgrades.Contains(selectedRevision)) TryFile(current,file.FullName,true,selectedRevision);
                            }
                        }
                        catch (Exception ex) { if (!IsFileError(ex)) throw; readError = true; }
                    }
                    foundFolder = true;
                }
                catch (DirectoryNotFoundException) { } // A launcher may create its folder after the first save.
                catch (Exception ex) { if (!IsFileError(ex)) throw; readError = true; }
            }
            if (enabledAt.HasValue)
            {
                string observation = latest != null ? "Latest replay file found: " + latest.Name + " (" + latest.LastWriteTime.ToString("g") + ")." :
                    foundFolder ? "No new replay file found since automatic import was enabled." : "No Rocket League replay folder found.";
                if (readError) observation += Environment.NewLine + "Could not read a replay folder. Check folder access. The companion will retry.";
                lock (gate) if (current == scope && since == enabledAt) watchStatus = observation;
            }
        }

        private HashSet<string> Upgrades(string current,bool includeContext)
        {
            lock (gate) if (current == scope && pendingUpgrades != null && upgradesWithContext == includeContext) return pendingUpgrades;
            var remaining = new HashSet<string>(StringComparer.Ordinal);
            bool complete = true;
            const string coaching = "coaching-receipts";
            foreach (var previousName in new[] {"receipts", "scoreboard-receipts", "mechanics-receipts", "pickup-receipts", coaching})
            {
                if (previousName == coaching && !includeContext) continue;
                var previous = Path.Combine(current,previousName);
                try
                {
                    foreach (var receipt in Directory.EnumerateFiles(previous))
                    {
                        string revision = Path.GetFileName(receipt);
                        if (revision.Length != 32) continue;
                        try
                        {
                            bool checkedAlready = previousName == coaching ? ContextChecked(current,revision) :
                                File.Exists(Path.Combine(current,coaching,revision));
                            if (!checkedAlready && File.ReadAllText(receipt).EndsWith("queued for sync.",StringComparison.Ordinal))
                                remaining.Add(revision);
                        }
                        catch (Exception ex) { if (!IsFileError(ex)) throw; complete = false; }
                    }
                }
                catch (DirectoryNotFoundException) { } // Older release receipt folders are optional.
                catch (Exception ex) { if (!IsFileError(ex)) throw; complete = false; }
            }
            // An unreadable historical receipt is retried next scan. New files can proceed now.
            lock (gate) if (current == scope)
            {
                pendingUpgrades = complete ? remaining : null;
                upgradesWithContext = includeContext;
            }
            return remaining;
        }

        private static bool ContextChecked(string current,string revision)
        {
            if (File.Exists(Path.Combine(current,ContextReceipts,revision))) return true;
            // A skipped optional pass remains a deliberate selection when moving to a new reader.
            string old = Path.Combine(current,"walkthrough-context-receipts",revision);
            return File.Exists(old) && File.ReadAllText(old)=="skipped";
        }

        private static string Revision(FileInfo file)
        {
            return ReplayPreferenceFile.Hash(file.FullName.ToUpperInvariant() + "|" + file.Length.ToString(CultureInfo.InvariantCulture) +
                "|" + file.LastWriteTimeUtc.Ticks.ToString(CultureInfo.InvariantCulture));
        }

        private bool TryFile(string current, string path, bool manual,string expectedRevision = null)
        {
            var info = new FileInfo(path);
            string receipt = null;
            try
            {
                if (!info.Exists) return false;
                string revision = Revision(info);
                if (expectedRevision != null && revision != expectedRevision) return false;
                receipt = Path.Combine(current,"coaching-receipts",revision);
                string contextReceipt = Path.Combine(current,ContextReceipts,revision);
                string previousResult = File.Exists(receipt) ? File.ReadAllText(receipt) : null;
                bool checkContext = seriesImport != null && Enabled && contextEnabled(pairing());
                // Recheck only already-imported revisions on upgrade. A deliberate selection can also
                // restore a discarded upload. Completed and opted-out automatic passes stay receipted.
                bool selected = manual && expectedRevision == null;
                bool revisit = previousResult != null && checkContext && previousResult.EndsWith("queued for sync.",StringComparison.Ordinal) &&
                    (selected || !ContextChecked(current,revision));
                if (previousResult != null && !revisit)
                {
                    if (selected) SetStatus(current,previousResult);
                    return true;
                }
                lock (gate)
                {
                    DateTime next;
                    if (retry.TryGetValue(receipt,out next) && DateTime.UtcNow < next) return false;
                }
                if (info.Length == 0 || info.LastWriteTimeUtc > DateTime.UtcNow.AddSeconds(-3)) return false;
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
                        string result, metadata = null;
                        string staged = receipt + ".seriespending";
                        if (File.Exists(staged))
                        {
                            var saved = File.ReadAllLines(staged);
                            if (saved.Length!=2) throw new InvalidDataException("Invalid staged replay handoff.");
                            result = saved[0];
                            metadata = saved[1];
                        }
                        else
                        {
                            SetStatus(current,revisit ? "Checking a previously synced replay for teammate and opponent data…" :
                                "Reading saved replay…");
                            var json = read(id,path,cancellation.Token);
                            cancellation.Token.ThrowIfCancellationRequested();
                            if (!Active(current,!manual)) return false;
                            // A prior scoreboard receipt does not prove the reader extracted positions,
                            // mechanics, boost or coaching. Each available stream has its own durable
                            // outbox receipt, so checking the new decode only stages missing streams.
                            result = json == null ? previousResult ?? "Linked player not found in that replay." :
                                !manual && !revisit && queueWatched != null ? queueWatched(id,binding,json,info.LastWriteTimeUtc) :
                                queue(id,binding,json);
                            if (result == null) throw new IOException("Replay handoff unavailable.");
                            if (json != null && checkContext) metadata = ReplayUpload.SeriesMetadata(json);
                            if (metadata != null) ReplayPreferenceFile.Write(staged,result+"\n"+metadata);
                        }
                        bool checkedContext = false;
                        if (metadata != null && checkContext && Enabled && contextEnabled(binding))
                        {
                            bool originalFolder = Array.Exists(replayFolders,folder => String.Equals(Path.GetFullPath(folder),
                                info.DirectoryName,StringComparison.OrdinalIgnoreCase));
                            try
                            {
                                seriesImport(id,binding,path,metadata,originalFolder,cancellation.Token);
                                checkedContext = true;
                            }
                            catch (ContextSettingChangedException) { } // Personal data was queued independently.
                        }
                        if (seriesImport != null)
                            ReplayPreferenceFile.Write(contextReceipt, checkedContext ? "checked" : "skipped");
                        if (previousResult != result) ReplayPreferenceFile.Write(receipt,result);
                        if (File.Exists(staged)) File.Delete(staged);
                        lock (gate) if (current == scope)
                        {
                            if (pendingUpgrades != null) pendingUpgrades.Remove(revision);
                            if (lastIssue != null && lastIssue.StartsWith(info.Name + " — ",StringComparison.Ordinal)) lastIssue = null;
                        }
                        SetStatus(current,result);
                        return true;
                    }
                    finally { lock (gate) reading = null; }
                }
            }
            catch (OperationCanceledException) { return false; }
            catch (PendingSeriesException pending)
            {
                lock (gate) if (current==scope && receipt!=null)
                {
                    retry[receipt] = pending.RetryAt;
                    status = "Personal replay queued. Checking for a Norm series.";
                }
                return false;
            }
            catch (Exception ex)
            {
                if (!IsFileError(ex) && !(ex is UnsupportedReplayException) && !(ex is InvalidOperationException) &&
                    !(ex is InvalidDataException) && !(ex is FormatException) && !(ex is CryptographicException)) throw;
                var reason = ex is UnsupportedReplayException ? ex.Message :
                    ex is InvalidDataException ? "The decoded match data could not be imported." : "Replay import will retry.";
                lock (gate) if (current == scope)
                {
                    lastIssue = info.Name + " — " + reason;
                    status = "Replay import needs attention.";
                }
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
