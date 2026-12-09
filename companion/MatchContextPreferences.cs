using System;
using System.IO;
using System.Threading;
using System.Windows.Forms;

namespace NormCompanion
{
    public sealed partial class PrivateSync
    {
        private bool contextAllowed, contextNeedsCleanup;
        private long contextEpoch;
        private CancellationTokenSource contextTransfers = new CancellationTokenSource();

        internal long ContextGeneration(string binding)
        {
            lock (gate) return contextAllowed && binding != null && binding == ReplayPairingId ? contextEpoch : 0;
        }
        internal bool ContextEnabled(string binding) { return ContextGeneration(binding) != 0; }

        private string ContextChoicePath(string binding)
        {
            return Path.Combine(directory, binding + ".context-choice");
        }

        internal void SetContextChoice(string binding, bool selected)
        {
            lock (gate)
            {
                if (binding == null || binding != ReplayPairingId)
                    throw new InvalidOperationException("Pair with Discord before changing replay settings.");
                if (!selected) StopContext();
                ReplayPreferenceFile.Write(ContextChoicePath(binding), selected ? "on" : "off");
                RefreshContextPreferences(binding);
            }
        }

        internal void PauseContext(string binding)
        {
            lock (gate) if (binding != null && binding == ReplayPairingId) StopContext();
        }

        // Read the same per-pairing settings before restoring the upload worker, including on a tray-only start.
        internal void RefreshContextPreferences(string binding)
        {
            lock (gate)
            {
                if (binding == null || binding != ReplayPairingId) return;
                bool enabled = false;
                try
                {
                    string profile = ReplayPreferenceFile.Hash(owner + "|" + binding);
                    string root = Path.GetDirectoryName(directory);
                    string folder = Path.Combine(root, "replay-import", profile);
                    string watch = ReplayPreferenceFile.ReadOptional(Path.Combine(folder, "watch-since"));
                    bool importing = watch == null ? !Directory.Exists(folder) : ReplayPreferenceFile.WatchSince(watch).HasValue;
                    string choice = ReplayPreferenceFile.ReadOptional(ContextChoicePath(binding));
                    Keys unused;
                    enabled = importing && (choice == null || choice == "on") &&
                        ReplaySavePreferences.ReadEnabled(Path.Combine(root, "replay-save", profile + ".txt"), out unused);
                }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
                if (!enabled || contextNeedsCleanup) StopContext();
                if (enabled && !contextNeedsCleanup && !contextAllowed)
                {
                    contextEpoch++;
                    contextAllowed = true;
                }
            }
        }

        private void StopContext()
        {
            contextAllowed = false;
            contextTransfers.Cancel();
            contextTransfers.Dispose();
            contextTransfers = new CancellationTokenSource();
            seriesScopes = new SeriesScope[0];
            scopeRefresh = scopesValidThrough = seriesActivity = DateTime.MinValue;
            try
            {
                if (queue != null) queue.DiscardMatchContext();
                contextNeedsCleanup = false;
            }
            catch (IOException) { contextNeedsCleanup = true; }
            catch (UnauthorizedAccessException) { contextNeedsCleanup = true; }
        }
    }
}
