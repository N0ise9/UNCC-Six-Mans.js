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
        private readonly System.Windows.Forms.Timer updateTimer = new System.Windows.Forms.Timer();
        private readonly CancellationTokenSource updateStop = new CancellationTokenSource();
        private Task updateWork = Task.FromResult(0);
        private PendingCompanionUpdate pendingUpdate;
        private bool resumeInTray;

        protected override bool ShowWithoutActivation { get { return resumeInTray; } }

        private void StartUpdateChecks()
        {
            if (updater == null || exiting) return;
            updateTimer.Tick += (s, e) =>
            {
                updateTimer.Stop();
                updateWork = PollUpdatesAsync();
            };
            ScheduleUpdateCheck(TimeSpan.FromSeconds(10));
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
                if (token.IsCancellationRequested || pendingUpdate == null) return;
                next = TimeSpan.FromMinutes(1);
                tray.Text = "Norm Companion App - Update ready when idle";
                if (!CanRestartForUpdate(RocketLeagueFeedDiagnostics.RunningGameStart)) return;
                bool showWindow = Visible;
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
