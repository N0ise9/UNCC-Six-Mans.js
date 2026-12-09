using System;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace NormCompanion
{
    internal sealed partial class CompanionWindow
    {
        private readonly CompanionUpdater updater;
        private readonly Button checkForUpdates = new CompanionButton { Name = "checkForUpdates" };
        private readonly System.Windows.Forms.Timer updateTimer = new System.Windows.Forms.Timer();
        private readonly CancellationTokenSource updateStop = new CancellationTokenSource();
        private Task updateWork = Task.FromResult(0);
        private PendingCompanionUpdate pendingUpdate;
        private bool resumeInTray;
        private bool manualUpdateCheck;
        private string updateNotice;
        private DateTime noticeExpiresUtc;
        private const string UpdateReady = "Update found. The companion will restart when idle.";

        protected override bool ShowWithoutActivation { get { return resumeInTray; } }

        private void StartUpdateChecks()
        {
            if (updater == null || exiting) return;
            updateTimer.Tick += (s, e) => StartUpdateCheck(false);
            ScheduleUpdateCheck(TimeSpan.FromSeconds(10));
        }

        private void StartUpdateCheck(bool manual)
        {
            if (exiting || resourcesDisposed) return;
            if (updater == null)
            {
                if (manual) ShowUpdateNotice("Update checks are unavailable in this session.", true);
                return;
            }
            if (manual)
            {
                manualUpdateCheck = true;
                checkForUpdates.Enabled = false;
                ShowUpdateNotice(pendingUpdate == null ? "Checking for updates…" : UpdateReady);
            }
            updateTimer.Stop();
            if (updateWork.IsCompleted) updateWork = PollUpdatesAsync();
        }

        private void ShowUpdateNotice(string message, bool temporary = false)
        {
            updateNotice = message;
            noticeExpiresUtc = temporary ? DateTime.UtcNow.AddSeconds(8) : DateTime.MaxValue;
            RefreshCaptureStatus();
        }

        private void RefreshCaptureStatus()
        {
            if (updateNotice != null && DateTime.UtcNow >= noticeExpiresUtc) updateNotice = null;
            string message = CaptureLines(updateNotice ?? captureStatusText);
            if (status.Text != message) status.Text = message;
        }

        internal static string CaptureLines(string message)
        {
            return System.Text.RegularExpressions.Regex.Replace(message ?? "", @"(?<=[.!?])[ \t]+(?=\S)", Environment.NewLine);
        }

        private void ScheduleUpdateCheck(TimeSpan delay)
        {
            if (updateStop.IsCancellationRequested) return;
            updateTimer.Interval = (int)delay.TotalMilliseconds;
            updateTimer.Start();
        }

        internal bool CanRestartForUpdate(Func<DateTime?> runningGameStart)
        {
            var collector = activeCollector;
            return !exiting && !resourcesDisposed && setupWizard == null && !accountBusy && !changingOwner &&
                pendingHandoff == null && configWork.IsCompleted && chooseConfig.Enabled &&
                !menu.Visible && !players.DroppedDown && !captureRate.DroppedDown && !replayKey.DroppedDown &&
                // Common file pickers and native message boxes disable their owner during their nested message loop.
                IsWindowEnabled(Handle) && (collector == null || !collector.FeedConnected) && !runningGameStart().HasValue;
        }

        [DllImport("user32.dll")]
        private static extern bool IsWindowEnabled(IntPtr window);

        private async Task PollUpdatesAsync()
        {
            var token = updateStop.Token;
            TimeSpan next = TimeSpan.FromHours(6);
            try
            {
                if (pendingUpdate == null) pendingUpdate = await Task.Run(() => updater.CheckAsync(token), token);
                if (token.IsCancellationRequested) return;
                if (pendingUpdate == null)
                {
                    if (manualUpdateCheck) ShowUpdateNotice("No update available to install.", true);
                    return;
                }
                next = TimeSpan.FromMinutes(1);
                tray.Text = "Norm Companion App - Update ready when idle";
                ShowUpdateNotice(UpdateReady);
                if (!CanRestartForUpdate(RocketLeagueFeedDiagnostics.RunningGameStart)) return;
                bool showWindow = Visible;
                if (showWindow)
                {
                    // Give the player time to read the restart notice before handing off.
                    await Task.Delay(TimeSpan.FromSeconds(3), token);
                    if (Visible != showWindow || !CanRestartForUpdate(RocketLeagueFeedDiagnostics.RunningGameStart)) return;
                }
                using (var install = await updater.PrepareInstallAsync(pendingUpdate, showWindow, token))
                {
                    if (token.IsCancellationRequested || Visible != showWindow ||
                        !CanRestartForUpdate(RocketLeagueFeedDiagnostics.RunningGameStart)) return;
                    if (install == null || !install.Commit()) throw new InvalidOperationException("Update helper unavailable.");
                }
                await ExitAsync(true);
            }
            catch (Exception)
            {
                if (!token.IsCancellationRequested)
                {
                    tray.Text = "Norm Companion App - Update check will retry";
                    next = TimeSpan.FromMinutes(15);
                    if (pendingUpdate != null) ShowUpdateNotice("The update couldn't be installed. The companion will try again.", true);
                    else if (manualUpdateCheck) ShowUpdateNotice("Couldn't check for updates. Try again.", true);
                    if (pendingUpdate != null) pendingUpdate.Dispose();
                    pendingUpdate = null;
                }
            }
            finally
            {
                if (token.IsCancellationRequested)
                {
                    if (pendingUpdate != null) pendingUpdate.Dispose();
                    pendingUpdate = null;
                }
                else
                {
                    manualUpdateCheck = false;
                    checkForUpdates.Enabled = true;
                    if (pendingUpdate == null && next == TimeSpan.FromHours(6)) tray.Text = Text;
                    ScheduleUpdateCheck(next);
                }
            }
        }

        private void StopUpdateChecks()
        {
            updateTimer.Stop();
            if (!updateStop.IsCancellationRequested) updateStop.Cancel();
        }

        private void DisposeUpdateChecks()
        {
            StopUpdateChecks();
            if (pendingUpdate != null) pendingUpdate.Dispose();
            pendingUpdate = null;
            updateTimer.Dispose();
            updateStop.Dispose();
        }
    }
}
