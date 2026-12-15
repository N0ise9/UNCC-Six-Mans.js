using System;
using System.Globalization;
using System.IO;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace NormCompanion
{
    public sealed partial class PrivateSync
    {
        internal async Task<bool> ReportSettingsAsync(string pairing, long launch, object snapshot, CancellationToken stop)
        {
            Device active;
            CancellationToken token;
            lock (gate)
            {
                if (disposed || device == null || device.Protocol != 2 || device.Id != pairing) return false;
                active = device;
                token = consent.Token;
            }
            string body = new JavaScriptSerializer().Serialize(new { launch, settings = snapshot });
            using (var cancel = CancellationTokenSource.CreateLinkedTokenSource(token, stop))
            using (var reply = await SendAsync(new Uri(active.Origin), "/v2/device/settings", HttpMethod.Post,
                active.Token, body, cancel.Token).ConfigureAwait(false))
            {
                lock (gate) return !disposed && device == active &&
                    (reply.IsSuccessStatusCode || (int)reply.StatusCode == 404);
            }
        }
    }

    internal sealed partial class CompanionWindow
    {
        private readonly CancellationTokenSource stopSettingsReport = new CancellationTokenSource();
        private bool settingsReportBusy;
        private DateTime retrySettingsAfter;
        private string settingsPairing;
        private long reportedSettingsLaunch;

        private string SettingsReportPath(string pairing)
        {
            return Path.Combine(settingsDirectory, "support-settings", ReplayPreferenceFile.Hash(pairing) + ".launch");
        }

        private void RefreshSettingsReportPairing(string paired)
        {
            if (settingsPairing == paired) return;
            settingsPairing = paired;
            reportedSettingsLaunch = 0;
            retrySettingsAfter = DateTime.MinValue;
            if (paired == null) return;
            try
            {
                Int64.TryParse(ReplayPreferenceFile.ReadOptional(SettingsReportPath(paired)), NumberStyles.None,
                    CultureInfo.InvariantCulture, out reportedSettingsLaunch);
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }

        private async void ReportLaunchSettings(DateTime? started)
        {
            if (!started.HasValue || sync == null || settingsReportBusy || replaySavePreferences == null) return;
            RefreshSettingsReportPairing(sync.ReplayPairingId);
            if (settingsPairing == null || DateTime.UtcNow < retrySettingsAfter) return;
            long launch = new DateTimeOffset(started.Value.ToUniversalTime()).ToUnixTimeMilliseconds();
            if (launch <= reportedSettingsLaunch || launch <= 0) return;
            var saved = replaySavePreferences.Current();
            string pairing = settingsPairing;
            if (saved == null || saved.Device != pairing) return;
            var snapshot = new {
                startWithWindows = StartsWithWindows,
                browserLinks = browserLaunch.Checked,
                keepRecordings = sync.KeepSyncedRecordings,
                captureRate = configuredRate,
                replayImport = replays != null && replays.Enabled,
                replayAutosave = saved.Enabled,
                replayKey = saved.Override == Keys.None ? "Use game binding" : ReplaySavePreferences.Label(saved.Override),
                replayAutosaveVerified = replaySaveScheduler != null &&
                    replaySaveScheduler.BindingVerified(pairing, saved.Override == Keys.None ? saved.Detected : saved.Override),
                matchContext = sync.ContextEnabled(pairing)
            };
            settingsReportBusy = true;
            retrySettingsAfter = DateTime.UtcNow.AddMinutes(1);
            try
            {
                if (await sync.ReportSettingsAsync(pairing, launch, snapshot, stopSettingsReport.Token) &&
                    pairing == settingsPairing)
                {
                    reportedSettingsLaunch = launch;
                    ReplayPreferenceFile.Write(SettingsReportPath(pairing), launch.ToString(CultureInfo.InvariantCulture));
                }
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
            catch (HttpRequestException) { }
            catch (OperationCanceledException) { }
            catch (ObjectDisposedException) { }
            finally { settingsReportBusy = false; }
        }
    }
}
