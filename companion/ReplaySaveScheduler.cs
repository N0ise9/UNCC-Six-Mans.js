using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace NormCompanion
{
    internal sealed class ReplaySaveScheduler : IDisposable
    {
        private readonly object gate = new object();
        private readonly object statusGate = new object();
        private readonly Stopwatch clock = Stopwatch.StartNew();
        private readonly CancellationTokenSource stop = new CancellationTokenSource();
        private readonly string directory;
        private readonly Func<string> pairing;
        private readonly Func<string,string,Keys> activeKey;
        private readonly Func<Keys,Func<bool>,CancellationToken,ReplayShortcutResult> send;
        private readonly int retryMs;
        private string owner, match, completed, statusDevice;
        private MatchStatus status;
        private long frameAt, nextAttempt;
        private int generation;
        private bool stopped;
        private Task work = Task.FromResult(0);

        internal ReplaySaveScheduler(string root, Func<string> pairing, Func<string,string,Keys> activeKey,
            Func<Keys,Func<bool>,CancellationToken,ReplayShortcutResult> send, int retryMs = 5000)
        {
            directory = Path.Combine(root, "replay-shortcuts");
            this.pairing = pairing;
            this.activeKey = activeKey;
            this.send = send;
            this.retryMs = retryMs;
        }

        internal enum SaveStage { Eligible, Sent, Queued, NoGameWindow, InputBusy, Interrupted, InputRejected, StorageUnavailable, PriorAttempt, Seen }

        internal sealed class MatchStatus
        {
            internal readonly string Game;
            internal readonly SaveStage Stage;
            internal readonly DateTime AtUtc;
            internal MatchStatus(string game, SaveStage stage, DateTime atUtc)
            {
                Game = game;
                Stage = stage;
                AtUtc = atUtc;
            }
        }

        private string StatusPath(string device)
        {
            return Path.Combine(directory, "latest", ReplayPreferenceFile.Hash(device) + ".txt");
        }

        internal MatchStatus LastStatus(string device)
        {
            lock (statusGate)
            {
                if (String.IsNullOrEmpty(device)) return null;
                if (statusDevice == device) return status;
                statusDevice = device;
                status = null;
                try
                {
                    string saved = ReplayPreferenceFile.ReadOptional(StatusPath(device));
                    if (saved == null) return null;
                    string[] parts = saved.Split('\n');
                    Guid id;
                    SaveStage stage;
                    DateTime time;
                    if (parts.Length == 3 && Guid.TryParseExact(parts[0], "D", out id) &&
                        Enum.TryParse(parts[1], out stage) && Enum.IsDefined(typeof(SaveStage), stage) &&
                        DateTime.TryParseExact(parts[2], "o", CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out time) &&
                        time.Kind == DateTimeKind.Utc)
                        status = new MatchStatus(id.ToString("D"), stage, time);
                }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
                return status;
            }
        }

        private void SetStage(string device, string game, SaveStage stage)
        {
            lock (statusGate)
            {
                MatchStatus prior = LastStatus(device);
                bool same = prior != null && prior.Game == game;
                if (!same && stage != SaveStage.Eligible && stage != SaveStage.Seen) return;
                if (same && (stage == prior.Stage || stage == SaveStage.Seen ||
                    (stage == SaveStage.Eligible && prior.Stage != SaveStage.Seen) || prior.Stage == SaveStage.Queued ||
                    (prior.Stage == SaveStage.Sent && stage != SaveStage.Queued))) return;
                status = new MatchStatus(game, stage, DateTime.UtcNow);
                try
                {
                    ReplayPreferenceFile.Write(StatusPath(device), game + "\n" + stage + "\n" +
                        status.AtUtc.ToString("o", CultureInfo.InvariantCulture));
                }
                catch (IOException) { } // Recording a diagnostic must not prevent saving or importing the match.
                catch (UnauthorizedAccessException) { }
            }
        }

        private string VerifiedPath(string device, Keys key)
        {
            return Path.Combine(directory, "verified", ReplayPreferenceFile.Hash(device + "|" + (int)key) + ".txt");
        }

        internal bool BindingVerified(string device, Keys key)
        {
            return !String.IsNullOrEmpty(device) && key != Keys.None && File.Exists(VerifiedPath(device, key));
        }

        internal void RecordQueuedReplay(string device, string gameKey, DateTime? watchedWriteUtc = null)
        {
            Guid id;
            if (String.IsNullOrEmpty(device) || !Guid.TryParseExact(gameKey, "D", out id)) return;
            SetStage(device, id.ToString("D"), SaveStage.Queued);
            if (!watchedWriteUtc.HasValue) return; // Manual imports and historical rescans are not verification.
            try
            {
                string receipt = ReplayPreferenceFile.ReadOptional(Path.Combine(directory, id.ToString("N") + ".sent"));
                if (String.IsNullOrEmpty(receipt)) return; // Reservation, legacy receipt, or failed hold.
                string[] parts = receipt.Split('\n');
                int keyCode;
                DateTime sentAt;
                if (parts.Length != 3 || parts[0] != device ||
                    !Int32.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out keyCode) ||
                    !ReplaySaveKey.IsSupported((Keys)keyCode) ||
                    !DateTime.TryParseExact(parts[2], "o", CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out sentAt) ||
                    sentAt.Kind != DateTimeKind.Utc || watchedWriteUtc.Value < sentAt) return;
                var path = VerifiedPath(device, (Keys)keyCode);
                if (!File.Exists(path)) ReplayPreferenceFile.Write(path, id.ToString("D"));
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }

        internal void RecordMatchSeen(string player, string game)
        {
            string device = pairing();
            Guid id;
            if (device != null && activeKey(player, device) != Keys.None && Guid.TryParseExact(game, "D", out id))
                SetStage(device, id.ToString("D"), SaveStage.Seen);
        }

        // Runs on the collector thread. Only a candidate play window starts a background task.
        internal void Observe(string player, string game)
        {
            lock (gate)
            {
                if (stopped) return;
                long now = clock.ElapsedMilliseconds;
                if (owner != player || match != game)
                {
                    generation++;
                    owner = player;
                    match = game;
                }
                frameAt = now;
                if (game == null || player == null || completed == game || !work.IsCompleted || now < nextAttempt) return;
                int window = generation;
                nextAttempt = now + retryMs;
                work = Task.Run(() => Attempt(window, player, game));
            }
        }

        private bool Live(int window)
        {
            lock (gate) return !stopped && generation == window && clock.ElapsedMilliseconds - frameAt < 850;
        }

        private void Attempt(int window, string player, string game)
        {
            string device = pairing();
            if (device == null || !Live(window)) return;
            Keys key = activeKey(player, device);
            if (key == Keys.None) return;
            Func<bool> allowed = () => Live(window) && pairing() == device && activeKey(player, device) == key;
            Guid id;
            if (!Guid.TryParseExact(game, "D", out id) || !allowed()) return;
            lock (gate)
            {
                if (!Live(window)) return;
                SetStage(device, id.ToString("D"), SaveStage.Eligible);
            }
            // This ID is installation- and owner-specific. When the feed omits a match ID it is
            // the local capture ID, so only that uninterrupted capture can be deduplicated.
            string receipt = Path.Combine(directory, id.ToString("N") + ".sent");
            bool reserved = false, sent = false;
            try
            {
                Directory.CreateDirectory(directory);
                try
                {
                    // Reserve before key-down. After a hard crash an interrupted request is never replayed blindly.
                    using (new FileStream(receipt, FileMode.CreateNew, FileAccess.Write, FileShare.Read)) { }
                    reserved = true;
                }
                catch (IOException)
                {
                    if (File.Exists(receipt))
                    {
                        lock (gate) completed = game;
                        SetStage(device, id.ToString("D"), SaveStage.PriorAttempt);
                    }
                    else SetStage(device, id.ToString("D"), SaveStage.StorageUnavailable);
                    return;
                }
                DateTime holdStarted = DateTime.UtcNow;
                var result = send(key, allowed, stop.Token);
                sent = result == ReplayShortcutResult.Sent;
                if (sent)
                {
                    lock (gate) completed = game;
                    try
                    {
                        ReplayPreferenceFile.Write(receipt, device + "\n" + ((int)key).ToString(CultureInfo.InvariantCulture) +
                            "\n" + holdStarted.ToString("o", CultureInfo.InvariantCulture));
                    }
                    catch (IOException) { }
                    catch (UnauthorizedAccessException) { }
                    SetStage(device, id.ToString("D"), SaveStage.Sent);
                    foreach (var path in Directory.EnumerateFiles(directory, "*.sent"))
                        if (File.GetLastWriteTimeUtc(path) < DateTime.UtcNow.AddDays(-7)) File.Delete(path);
                }
                else
                {
                    SaveStage stage;
                    switch (result)
                    {
                        case ReplayShortcutResult.NoGameWindow: stage = SaveStage.NoGameWindow; break;
                        case ReplayShortcutResult.InputBusy: stage = SaveStage.InputBusy; break;
                        case ReplayShortcutResult.InputRejected: stage = SaveStage.InputRejected; break;
                        default: stage = SaveStage.Interrupted; break;
                    }
                    SetStage(device, id.ToString("D"), stage);
                }
            }
            catch (IOException) { SetStage(device, id.ToString("D"), SaveStage.StorageUnavailable); }
            catch (UnauthorizedAccessException) { SetStage(device, id.ToString("D"), SaveStage.StorageUnavailable); }
            catch (OperationCanceledException) { }
            finally
            {
                if (reserved && !sent)
                {
                    try { File.Delete(receipt); }
                    catch (IOException) { }
                    catch (UnauthorizedAccessException) { }
                }
            }
        }

        internal Task Completion { get { lock (gate) return work; } }
        internal void Stop()
        {
            lock (gate) { if (stopped) return; stopped = true; generation++; }
            stop.Cancel();
        }
        public void Dispose()
        {
            Stop();
            Completion.GetAwaiter().GetResult();
            stop.Dispose();
        }
    }
}
