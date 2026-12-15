using System;
using System.Globalization;
using System.IO;
using System.Windows.Forms;

namespace NormCompanion
{
    internal sealed class ReplayLaunchReminder
    {
        private readonly string lastLaunchPath;
        private long lastLaunch;

        internal ReplayLaunchReminder(string settingsDirectory)
        {
            lastLaunchPath = Path.Combine(settingsDirectory, "replay-save", "last-reminder-launch.txt");
        }

        internal bool TryClaim(DateTime? gameStart, ReplaySavePreferences.Settings settings, Func<string, Keys, bool> verified)
        {
            if (!gameStart.HasValue || gameStart.Value == DateTime.MinValue || settings == null || !settings.Enabled ||
                String.IsNullOrEmpty(settings.Player) || String.IsNullOrEmpty(settings.Device)) return false;
            long launch = gameStart.Value.ToUniversalTime().Ticks;
            var key = settings.Override == Keys.None ? settings.Detected : settings.Override;
            if (launch <= lastLaunch || verified(settings.Device, key)) return false;
            try
            {
                long saved;
                if (Int64.TryParse(ReplayPreferenceFile.ReadOptional(lastLaunchPath), NumberStyles.None,
                    CultureInfo.InvariantCulture, out saved) && saved >= launch)
                {
                    lastLaunch = saved;
                    return false;
                }
                ReplayPreferenceFile.Write(lastLaunchPath, launch.ToString(CultureInfo.InvariantCulture));
            }
            catch (IOException) { return false; }
            catch (UnauthorizedAccessException) { return false; }
            // Never repeat on a timer tick or on a Companion restart during the same game process.
            lastLaunch = launch;
            return true;
        }
    }

    internal sealed partial class CompanionWindow
    {
        private readonly Timer replayLaunchTimer = new Timer { Interval = 2000 };
        private readonly ReplayLaunchReminder replayLaunchReminder;
        private Action openSavedReplayOptions;

        private void CheckReplayLaunchReminder()
        {
            if (exiting || accountBusy || changingOwner || replaySaveScheduler == null) return;
            var gameStart = RocketLeagueFeedDiagnostics.RunningGameStart();
            ReportLaunchSettings(gameStart);
            if (gameStart.HasValue && replayLaunchReminder.TryClaim(gameStart, replaySavePreferences.Current(),
                replaySaveScheduler.BindingVerified))
            {
                OpenWindow();
                BringToFront();
                if (replayBindingReminder.Visible) dashboard.ScrollControlIntoView(replayBindingReminder);
                tray.ShowBalloonTip(12000, "Check your Save Replay key",
                    "Replay autosave is on but not verified. In Rocket League: Settings > Controls > View/Change Bindings > Save Replay. Try Backspace if it is free.",
                    ToolTipIcon.Warning);
            }
        }
    }
}
