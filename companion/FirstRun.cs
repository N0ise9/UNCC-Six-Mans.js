using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

namespace NormCompanion
{
    internal sealed partial class CompanionWindow
    {
        private readonly Panel dashboard = new Panel { Dock = DockStyle.Fill, AutoScroll = true, TabStop = false, Name = "dashboard" };
        private readonly CheckBox browserLaunch = new CheckBox { Text = "Allow browser links to open this app", AutoSize = true };
        private SetupWizard setupWizard;
        private string pendingHandoff;

        private string SetupPath { get { return Path.Combine(settingsDirectory, "setup-v1.state"); } }

        private void ShowFirstRunIfNeeded()
        {
            try
            {
                if (File.Exists(SetupPath))
                {
                    if (File.ReadAllText(SetupPath).Trim() == "complete") return;
                }
                else
                {
                    // An interrupted new pairing must not be mistaken for an older configured profile.
                    bool existingPlayer = !String.IsNullOrWhiteSpace(playerId);
                    SaveSetupState(existingPlayer ? "complete" : "pending");
                    if (existingPlayer) return;
                }
            }
            catch (Exception ex) { ShowProblem("Could not save setup progress", ex); }

            dashboard.Visible = false;
            Action guide = BrowserLaunch.VerifiedRelay() == null ? null : (Action)OpenSetupGuide;
            setupWizard = new SetupWizard(() => ChooseConfig(this, EventArgs.Empty),
                () => SetBrowserLinks(true), FinishSetup, guide);
            setupWizard.Dock = DockStyle.Fill;
            setupWizard.SetDiscordAvailable(sync != null && browserLaunch.Enabled && BrowserLaunch.VerifiedRelay() != null);
            setupWizard.SetPairState(browserLaunch.Checked, sync != null && sync.PairedPlayerId != null);
            setupWizard.SetGameState(true, false, "Looking for Rocket League…");
            setupWizard.PairingStepOpened += (s, e) => {
                string handoff = pendingHandoff;
                pendingHandoff = null;
                if (handoff != null)
                {
                    setupWizard.SetHandoffWaiting(false);
                    OpenVerification(handoff);
                }
            };
            Controls.Add(setupWizard);
            setupWizard.BringToFront();
        }

        private void SaveSetupState(string state)
        {
            Directory.CreateDirectory(settingsDirectory);
            string temp = SetupPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
            try
            {
                File.WriteAllText(temp, state);
                if (File.Exists(SetupPath)) File.Replace(temp, SetupPath, null);
                else File.Move(temp, SetupPath);
            }
            finally { if (File.Exists(temp)) File.Delete(temp); }
        }

        private async void FinishSetup()
        {
            if (exiting || setupWizard == null || accountBusy) return;
            try { SaveSetupState("complete"); }
            catch (Exception ex) { ShowProblem("Could not finish saving setup", ex); return; }
            pendingHandoff = null;
            var completed = setupWizard;
            setupWizard = null;
            completed.Dispose();
            dashboard.Visible = true;
            UpdateOwner();
            await RestartCollectorAsync();
        }

        private void SetBrowserLinks(bool enabled)
        {
            try
            {
                if (browserRegistry != null)
                    BrowserLaunch.SetEnabled(browserRegistry, Application.ExecutablePath, enabled);
                browserLaunch.Checked = enabled;
            }
            catch (Exception ex)
            {
                browserLaunch.Checked = !enabled;
                if (browserRegistry != null)
                {
                    try
                    {
                        using (var classes = browserRegistry.OpenSubKey(@"Software\Classes"))
                            browserLaunch.Checked = BrowserLaunch.Enabled(classes, Application.ExecutablePath);
                    }
                    catch (Exception readError) { if (!WindowsStartup.RegistryUnavailable(readError)) throw; }
                }
                ShowProblem("Could not update browser launch settings", ex);
            }
            if (setupWizard != null) setupWizard.SetPairState(browserLaunch.Checked, sync != null && sync.PairedPlayerId != null);
        }

        private void OpenSetupGuide()
        {
            Uri origin = BrowserLaunch.VerifiedRelay();
            if (origin == null) return;
            var guide = new Uri(origin, "/companion#first-time-setup");
            try { Process.Start(new ProcessStartInfo(guide.AbsoluteUri) { UseShellExecute = true }); }
            catch (Exception ex) { ShowProblem("Could not open the setup guide", ex); }
        }
    }
}
