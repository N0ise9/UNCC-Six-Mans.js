using System;
using System.Diagnostics;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace NormCompanion
{
    internal sealed class ReplaySaveScheduler : IDisposable
    {
        private readonly object gate = new object();
        private readonly Stopwatch clock = Stopwatch.StartNew();
        private readonly CancellationTokenSource stop = new CancellationTokenSource();
        private readonly string directory;
        private readonly Func<string> pairing;
        private readonly Func<string,string,Keys> activeKey;
        private readonly Func<Keys,Func<bool>,CancellationToken,bool> send;
        private readonly int retryMs;
        private string owner, match, completed, lastDevice;
        private DateTime lastSent;
        private long frameAt, nextAttempt;
        private int generation;
        private bool stopped;
        private Task work = Task.FromResult(0);

        internal ReplaySaveScheduler(string root, Func<string> pairing, Func<string,string,Keys> activeKey,
            Func<Keys,Func<bool>,CancellationToken,bool> send, int retryMs = 5000)
        {
            directory = Path.Combine(root, "replay-shortcuts");
            this.pairing = pairing;
            this.activeKey = activeKey;
            this.send = send;
            this.retryMs = retryMs;
        }

        internal DateTime? LastShortcutUtc(string device)
        {
            lock (gate) return device != null && device == lastDevice ? lastSent : (DateTime?)null;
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
                    if (File.Exists(receipt)) lock (gate) completed = game;
                    return;
                }
                sent = send(key, allowed, stop.Token);
                if (sent)
                {
                    lock (gate)
                    {
                        completed = game;
                        lastDevice = device;
                        lastSent = DateTime.UtcNow;
                    }
                    foreach (var path in Directory.EnumerateFiles(directory, "*.sent"))
                        if (File.GetLastWriteTimeUtc(path) < DateTime.UtcNow.AddDays(-7)) File.Delete(path);
                }
            }
            catch (IOException) { /* Storage unavailable: leave it for a later play window. */ }
            catch (UnauthorizedAccessException) { }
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
