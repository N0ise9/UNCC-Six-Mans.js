using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using Microsoft.Win32;
using Json = System.Collections.Generic.Dictionary<string, object>;

namespace NormCompanion
{
    internal static partial class TrayUiTests
    {
        private const BindingFlags Private = BindingFlags.NonPublic | BindingFlags.Instance;

        [STAThread]
        private static int Main()
        {
            var directory = Directory.CreateDirectory(Path.Combine(Path.GetTempPath(), "norm-tray-" + Guid.NewGuid().ToString("N")));
            try
            {
                CheckBrowserLaunch();
                CheckWindowsStartup(directory.FullName);
                ReplaySaveKeyTests.Check();
                UpdateDownloadTests.Run(directory.FullName);
                const string epic = "Epic|00112233445566778899aabbccddeeff|0";
                Expect(MatchCapture.SamePlayer(epic, "Epic|00112233445566778899AABBCCDDEEFF|0"), "Epic UID hex case");
                foreach (var wrong in new[] { epic.Substring(0, epic.Length - 1) + "1", epic.Replace("Epic", "Steam"),
                    epic.Replace("4455", "4465"), "Spectator", null })
                    Expect(!MatchCapture.SamePlayer(epic, wrong), "Selected a different account or seat");
                CheckVerifiedRoster(directory.FullName);
                CheckLiveMatches(directory.FullName);
                CheckSeriesCapture(directory.FullName);
                new LauncherConfigFixture(Path.Combine(directory.FullName, "launcher-discovery")).CheckDiscovery();
                foreach (int rate in new[] { 30, 45, 60, 90, 120 }) CheckFrameRate(directory.FullName, rate);
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                CheckThemePreferences();
                CheckSetupChoices();
                CheckBrowserLinkWindow(directory.FullName);
                CheckExistingPlayerSetup(directory.FullName);
                CheckPairedAccountLayout(directory.FullName);
                ReplayImportTests.Check(directory.FullName);
                ReplaySaveSchedulerTests.Check(directory.FullName);
                ReplayLaunchReminderTests.Check(directory.FullName);
                CheckDualInstallWindow(directory.FullName);
                CheckUpdatePolling(directory.FullName);
                CheckManualUpdates(directory.FullName);
                using (var feed = new FixtureFeed()) CheckWindow(directory.FullName, feed.Port);
                Console.WriteLine("Companion setup wizard, loopback capture, privacy, tray, player selection, restart, shutdown and browser association checks passed.");
                return 0;
            }
            catch (Exception ex) { Console.Error.WriteLine(ex); return 1; }
            finally { directory.Delete(true); }
        }

        private static void Expect(bool condition, string description)
        {
            if (!condition) throw new InvalidOperationException(description);
        }

        private static void CheckVerifiedRoster(string fixture)
        {
            const string verified = "Steam|76561198012345678|0";
            var rows = new System.Collections.Generic.List<string>();
            var capture = new MatchCapture(Path.Combine(fixture, "verified-roster"), r => {}, s => {},
                (id, seq, row) => rows.Add(row), Path.Combine(fixture, "key.dpapi"));
            Func<string, int, Json> player = (id, goals) => new Json { {"Name", "Same name"}, {"PrimaryId", id}, {"Goals", goals} };
            Action<Json[]> state = players => capture.Process(new Json { {"Event", "UpdateState"},
                {"Data", new Json { {"Players", players}, {"Game", new Json {
                    {"PlaylistId",6},{"TimeSeconds",300},{"bHasWinner",false},{"bReplay",false} }} }} }, verified);
            var other = player("Steam|76561198012345000|0", 45);
            other["TeamNum"] = 0;
            capture.Process(new Json { {"Event","MatchInitialized"},{"Data",new Json()} }, verified);
            var guest = player("Steam|76561198012345678|1", 37);
            var own = player(verified, 2);
            own["Shortcut"] = 3;
            own["TeamNum"] = 1;
            state(new[] { other, guest });
            state(new[] { own, guest, own });
            Expect(rows.Count == 0, "Unverified seat, matching name, or duplicate roster entry started a game");
            state(new[] { other, own, guest });
            Action<Json,bool> pickup = (actor,replay) => capture.Process(new Json { {"Event","BoostPickup"},
                {"Data",new Json { {"Player",actor},{"bReplay",replay},{"BoostAmount",12},
                    {"Location",new Json { {"X", 0},{"Y", 1024},{"Z", 73} }} }} }, verified);
            pickup(other, false);
            pickup(own, true);
            pickup(own, false);
            capture.Finish("stopped", null);
            Expect(rows.Count == 4 && rows[2].Contains("\"kind\":\"BoostPickup\"") && rows[2].Contains("\"Y\":1024") &&
                rows[1].Contains("\"Goals\":2") && !rows.Any(r => r.Contains(verified) ||
                r.Contains("Same name") || r.Contains("\"Goals\":37") || r.Contains("\"Goals\":45")), "Verified player roster isolation");
        }

        private static void CheckBrowserLaunch()
        {
            Expect(BrowserLaunch.Accepts(new string[0]), "Normal launch");
            Expect(BrowserLaunch.Accepts(new[] { "normcompanion://open" }), "Browser launch");
            foreach (string invalid in new[] { "", "open", "https://example.invalid", "normcompanion://open/",
                "normcompanion://open?code=x", "normcompanion://open#x", "normcompanion://open/path", "normcompanion://other" })
                Expect(!BrowserLaunch.Accepts(new[] { invalid }), "Unexpected browser command accepted");
            Expect(!BrowserLaunch.Accepts(new[] { "normcompanion://open", "extra" }), "Extra argument accepted");
            const string code = "abc_0123456789-0123456789-0123456789-012345";
            string link = "normcompanion://verify/" + code;
            Expect(BrowserLaunch.Accepts(new[] { link }) && BrowserLaunch.VerifiedHandoff(link) == code, "Verified handoff");
            foreach (var bad in new[] { link + "/", link + "?origin=https://example.invalid", link + "#x",
                link.Substring(0, link.Length - 1), link + " ", link.Replace("_", "%5f"), link.Replace("verify/", "verify@attacker/") })
                Expect(!BrowserLaunch.Accepts(new[] { bad }), "Unexpected verification link accepted");
            string receiver = "norm.verify.test." + Guid.NewGuid().ToString("N");
            using (var received = new AutoResetEvent(false))
            using (var listener = new VerifyLaunchPipe(receiver, handoff => { if (handoff == code) received.Set(); }))
            {
                for (int attempt = 0; attempt < 2; attempt++)
                    Expect(VerifyLaunchPipe.Forward(receiver, code) && received.WaitOne(3500), "Existing tray instance did not receive handoff");
            }

            const string executable = @"C:\Temporary Fixture\Norm Companion App.exe";
            string key = @"Software\NormCompanionTest-" + Guid.NewGuid().ToString("N");
            try
            {
                using (var root = Registry.CurrentUser.CreateSubKey(key))
                {
                    Expect(BrowserLaunch.RestoreEnabled(root, executable), "A clean install must enable browser links on first launch");
                    using (var classes = root.OpenSubKey(@"Software\Classes"))
                    using (var command = classes.OpenSubKey(@"normcompanion\shell\open\command"))
                        Expect((string)command.GetValue("") == "\"" + executable + "\" \"%1\"", "Protocol command quoting");
                    Expect(BrowserLaunch.RestoreEnabled(root, executable), "Browser registration missing on relaunch");
                    BrowserLaunch.SetEnabled(root, executable + ".old", false);
                    using (var classes = root.OpenSubKey(@"Software\Classes"))
                        Expect(BrowserLaunch.Enabled(classes, executable), "Removing a different executable removed this registration");
                    BrowserLaunch.SetEnabled(root, executable, false);
                    const string moved = @"C:\New Folder\Norm companion (1).exe";
                    Expect(!BrowserLaunch.RestoreEnabled(root, executable) && !BrowserLaunch.RestoreEnabled(root, moved),
                        "Turning off browser links must persist after an update or move");
                    using (var classes = root.OpenSubKey(@"Software\Classes"))
                    using (var scheme = classes.OpenSubKey("normcompanion"))
                        Expect(scheme == null, "Browser registration still present");
                    BrowserLaunch.SetEnabled(root, moved, true);
                    Expect(BrowserLaunch.RestoreEnabled(root, moved), "Players must be able to re-enable links from a renamed download");
                    using (var classes = root.OpenSubKey(@"Software\Classes", true)) classes.DeleteSubKeyTree("normcompanion");
                    Expect(!BrowserLaunch.RestoreEnabled(root, moved), "An externally removed browser registration must stay off");
                }
                using (var root = Registry.CurrentUser.CreateSubKey(key + @"\Legacy"))
                using (var classes = root.CreateSubKey(@"Software\Classes"))
                {
                    const string previous = @"C:\Temporary Fixture\NormCompanion.exe";
                    using (var scheme = classes.CreateSubKey("normcompanion"))
                    using (var command = scheme.CreateSubKey(@"shell\open\command"))
                    {
                        scheme.SetValue("", "URL:Norm Companion");
                        scheme.SetValue("URL Protocol", "");
                        command.SetValue("", "\"" + previous + "\" \"%1\"");
                    }
                    Expect(!BrowserLaunch.RestoreEnabled(root, @"C:\Other Fixture\Norm Companion App.exe") &&
                        BrowserLaunch.Enabled(classes, previous), "A different installation took over browser launch");
                    Expect(BrowserLaunch.RestoreEnabled(root, executable) && BrowserLaunch.Enabled(classes, executable) &&
                        !BrowserLaunch.Enabled(classes, previous), "Existing browser opt-in was not upgraded");
                    using (var scheme = classes.OpenSubKey("normcompanion"))
                        Expect((string)scheme.GetValue("") == "URL:Norm Companion App", "Protocol display name");
                }
                using (var root = Registry.CurrentUser.CreateSubKey(key + @"\Foreign"))
                using (var scheme = root.CreateSubKey(@"Software\Classes\normcompanion"))
                using (var command = scheme.CreateSubKey(@"shell\open\command"))
                {
                    const string foreignCommand = "\"C:\\Unknown Handler\\other.exe\" \"%1\"";
                    command.SetValue("", foreignCommand);
                    Expect(!BrowserLaunch.RestoreEnabled(root, executable) && (string)command.GetValue("") == foreignCommand,
                        "Automatic registration overwrote an unrecognized association");
                }
                using (var root = Registry.CurrentUser.CreateSubKey(key + @"\MachineOnly"))
                using (var merged = Registry.CurrentUser.CreateSubKey(key + @"\MergedClasses"))
                using (var scheme = merged.CreateSubKey("normcompanion"))
                {
                    scheme.SetValue("URL Protocol", "");
                    Expect(!BrowserLaunch.RestoreEnabled(root, executable, merged),
                        "Automatic registration must respect a pre-existing machine-wide association");
                    using (var shadow = root.OpenSubKey(@"Software\Classes\normcompanion"))
                        Expect(shadow == null, "An automatic per-user registration shadowed the machine-wide association");
                }
            }
            finally { Registry.CurrentUser.DeleteSubKeyTree(key, false); }
        }

        private static void CheckWindowsStartup(string fixture)
        {
            string key = @"Software\NormCompanionTests\" + Guid.NewGuid().ToString("N");
            string path = Path.Combine(fixture,"A folder with spaces","Norm Companion App.exe");
            using (var root = Registry.CurrentUser.CreateSubKey(key))
            try
            {
                var startup = new WindowsStartup(root,path);
                var moved = new WindowsStartup(root,Path.Combine(fixture,"Other folder","Companion.exe"));
                Expect(!startup.RegisteredForThisCopy(), "Sign-in must ignore stale unregistered launches");
                Expect(startup.Restore() && startup.RegisteredForThisCopy(), "Fresh release must register sign-in startup");
                using (var run = root.OpenSubKey(@"Software\Microsoft\Windows\CurrentVersion\Run",true))
                {
                    Expect((string)run.GetValue("Norm Companion App") == "\"" + path + "\" " + WindowsStartup.SignInArgument,
                        "Windows must launch the quoted executable with exactly the tray startup argument");
                    run.SetValue("Test other app","fixture");
                    Expect(moved.Restore() && !startup.RegisteredForThisCopy() && moved.RegisteredForThisCopy(),
                        "Starting from the new location must refresh an enabled registration");
                    moved.SetEnabled(false);
                    Expect(!moved.RegisteredForThisCopy() && !startup.Restore() && run.GetValue("Test other app") != null,
                        "Turning off startup must survive a relaunch or path change and preserve other registrations");
                    moved.SetEnabled(true);
                    run.DeleteValue("Norm Companion App");
                    Expect(!moved.Restore() && !moved.RegisteredForThisCopy(), "A removed Windows startup entry must stay off");
                }
            }
            finally { Registry.CurrentUser.DeleteSubKeyTree(key,false); }
        }

        private static T Field<T>(Control control, string name)
        {
            return (T)control.GetType().GetField(name, Private).GetValue(control);
        }

        private static T Named<T>(Control root, string name) where T : Control
        {
            return root.Controls.Find(name, true).OfType<T>().Single();
        }

        private static void CheckBrowserLinkWindow(string fixture)
        {
            string profile = Directory.CreateDirectory(Path.Combine(fixture, "browser-links-profile")).FullName;
            string key = @"Software\NormCompanionTest-" + Guid.NewGuid().ToString("N");
            try
            {
                using (var root = Registry.CurrentUser.CreateSubKey(key))
                {
                    using (var first = new CompanionWindow(profile, browserRegistry: root))
                    {
                        var links = Named<CheckBox>(first, "browserLaunch");
                        var wizard = Named<SetupWizard>(first, "setupWizard");
                        using (var classes = root.OpenSubKey(@"Software\Classes"))
                            Expect(links.Checked && Field<bool>(wizard, "linksEnabled") &&
                                BrowserLaunch.Enabled(classes, Application.ExecutablePath),
                                "The fresh dashboard, setup wizard and registered handler must agree that browser links are on");
                        Expect(links.AccessibleDescription.IndexOf("on by default", StringComparison.OrdinalIgnoreCase) >= 0,
                            "The browser preference must explain the enabled default");
                        typeof(CheckBox).GetMethod("OnClick", Private).Invoke(links, new object[] { EventArgs.Empty });
                        Expect(!links.Checked && !Field<bool>(wizard, "linksEnabled"), "Opting out must also update setup");
                    }
                    using (var reopened = new CompanionWindow(profile, browserRegistry: root))
                    {
                        var links = Named<CheckBox>(reopened, "browserLaunch");
                        using (var classes = root.OpenSubKey(@"Software\Classes"))
                            Expect(!links.Checked && !BrowserLaunch.Enabled(classes, Application.ExecutablePath),
                                "Opening the dashboard again must preserve an explicit opt-out");
                        typeof(CheckBox).GetMethod("OnClick", Private).Invoke(links, new object[] { EventArgs.Empty });
                        using (var classes = root.OpenSubKey(@"Software\Classes"))
                            Expect(links.Checked && BrowserLaunch.Enabled(classes, Application.ExecutablePath),
                                "The settings checkbox must be able to turn browser links back on");
                    }
                }
            }
            finally { Registry.CurrentUser.DeleteSubKeyTree(key, false); }
        }

        private static void CheckExistingPlayerSetup(string fixture)
        {
            string directory = Directory.CreateDirectory(Path.Combine(fixture, "pre-wizard-profile")).FullName;
            string marker = Path.Combine(directory, "setup-v1.state");
            File.WriteAllText(Path.Combine(directory, "player-id.txt"), FixtureFeed.Selected);
            using (var upgraded = new CompanionWindow(directory))
            {
                Field<NotifyIcon>(upgraded, "tray").Visible = false;
                Expect(!upgraded.Controls.OfType<SetupWizard>().Any() && File.ReadAllText(marker) == "complete",
                    "An established pre-wizard profile should open its dashboard after an upgrade");
                Expect(upgraded.CanRestartForUpdate(() => null), "An idle dashboard must allow an update");
                Expect(!upgraded.CanRestartForUpdate(() => DateTime.Now), "An open game must defer an update");
                upgraded.Enabled = false;
                Expect(!upgraded.CanRestartForUpdate(() => null), "A disabled dialog owner must defer an update");
            }
            File.WriteAllText(marker, "pending");
            using (var interrupted = new CompanionWindow(directory))
            {
                Field<NotifyIcon>(interrupted, "tray").Visible = false;
                Expect(interrupted.Controls.OfType<SetupWizard>().Any() && File.ReadAllText(marker) == "pending",
                    "An interrupted first-run pairing must still require Finish setup");
                Expect(!interrupted.CanRestartForUpdate(() => null), "An update must wait for first-time setup");
            }
        }

        private sealed class OfflineUpdateFeed : HttpMessageHandler
        {
            private int calls;
            internal int Requests { get { return Volatile.Read(ref calls); } }
            internal volatile bool Cancelled;

            protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken token)
            {
                if (Interlocked.Increment(ref calls) == 1) return new HttpResponseMessage(HttpStatusCode.ServiceUnavailable);
                try { await Task.Delay(Timeout.Infinite, token).ConfigureAwait(false); }
                finally { Cancelled = token.IsCancellationRequested; }
                return new HttpResponseMessage(HttpStatusCode.OK);
            }
        }

        private static void CheckUpdatePolling(string fixture)
        {
            var offline = new OfflineUpdateFeed();
            using (var client = new HttpClient(offline))
            using (var form = new CompanionWindow(Path.Combine(fixture, "updater-profile"), discoverConfig: (launcher, saved, chosen) => null,
                updater: new CompanionUpdater(new Uri("https://fixture.invalid"), 1, "", Path.Combine(fixture, "updates"), client),
                startInTray: true))
            {
                Exception failure = null;
                var tray = Field<NotifyIcon>(form, "tray");
                bool wasVisible = false;
                form.VisibleChanged += (s,e) => wasVisible |= form.Visible;
                form.CompanionStarted += async delegate
                {
                    try
                    {
                        var timer = Field<System.Windows.Forms.Timer>(form, "updateTimer");
                        Expect(!wasVisible && !form.Visible && !IsWindowVisible(form.Handle) && timer.Enabled &&
                            !Field<System.Windows.Forms.Timer>(form, "displayTimer").Enabled,
                            "A hidden companion must check for updates independently of its dashboard");
                        timer.Interval = 1;
                        await Until(() => timer.Enabled && timer.Interval == TimeSpan.FromMinutes(15).TotalMilliseconds,
                            "An unavailable update service did not schedule a retry");
                        timer.Interval = 1;
                        await Until(() => offline.Requests == 2 && !timer.Enabled, "The update check must have only one request in flight");
                    }
                    catch (Exception ex) { failure = ex; }
                    tray.ContextMenuStrip.Items[1].PerformClick();
                };
                form.RunCompanion();
                if (failure != null) throw new InvalidOperationException("Update polling fixture failed", failure);
                Expect(offline.Cancelled && form.IsDisposed, "Explicit tray Close must cancel the check and exit");
            }
        }

        [DllImport("user32.dll")]
        private static extern bool IsWindowVisible(IntPtr window);

        private static void CheckManualUpdates(string fixture)
        {
            string profile = Directory.CreateDirectory(Path.Combine(fixture, "manual-updater-profile")).FullName;
            File.WriteAllText(Path.Combine(profile, "setup-v1.state"), "complete");
            var bytes = Encoding.UTF8.GetBytes("staged fixture payload");
            string digest;
            using (var stream = new MemoryStream(bytes)) digest = CompanionRelease.HashOf(stream);
            var host = new UpdateDownloadTests.ReleaseHost { Candidate = bytes };
            using (var rsa = new RSACryptoServiceProvider(3072) { PersistKeyInCsp = false })
            using (var client = new HttpClient(host))
            using (var form = new CompanionWindow(profile, discoverConfig: (launcher, saved, chosen) => null,
                updater: new CompanionUpdater(new Uri("https://fixture.invalid"), 1,
                    Convert.ToBase64String(rsa.ExportParameters(false).Modulus), Path.Combine(profile, "updates"), client)))
            {
                form.Opacity = 0;
                form.ShowInTaskbar = false;
                var tray = Field<NotifyIcon>(form, "tray");
                tray.Visible = false;
                Exception failure = null;
                form.Shown += async delegate
                {
                    try
                    {
                        var check = Named<Button>(form, "checkForUpdates");
                        var status = Field<Label>(form, "status");
                        var timer = Field<System.Windows.Forms.Timer>(form, "updateTimer");
                        if (BrowserLaunch.VerifiedRelay() != null)
                        {
                            var guide = Named<LinkLabel>(form, "setupGuide");
                            var checkBounds = check.RectangleToScreen(check.ClientRectangle);
                            var guideBounds = guide.RectangleToScreen(guide.ClientRectangle);
                            Expect(IsFullyInView(guide) && checkBounds.Top < guideBounds.Bottom &&
                                guideBounds.Top < checkBounds.Bottom && !guideBounds.IntersectsWith(checkBounds),
                                "Setup guide and update check must be visible side by side");
                        }
                        form.Size = form.MinimumSize;
                        CheckReachable(check);

                        host.Manifest = UpdateDownloadTests.Manifest(rsa, 1, bytes.Length, digest);
                        host.ManifestGate = new TaskCompletionSource<bool>();
                        check.PerformClick();
                        check.PerformClick();
                        await Until(() => host.ManifestRequests == 1 && status.Text.Contains("Checking for updates"),
                            "Clicking Check for updates should immediately start one check and show progress in Game Capture");
                        host.ManifestGate.SetResult(true);
                        await Until(() => timer.Enabled && check.Enabled && status.Text.Contains("No update available"),
                            "Checking the installed version should show that no update is available");
                        Expect(host.ManifestRequests == 1 && host.ExecutableRequests == 0, "Repeated clicks duplicated the check");

                        host.Manifest = "{}";
                        check.PerformClick();
                        await Until(() => timer.Enabled && check.Enabled && status.Text.Contains("Try again"),
                            "An invalid manifest should give a retry message in Game Capture");
                        Expect(host.ExecutableRequests == 0, "An invalid update produced a download");

                        host.Manifest = UpdateDownloadTests.Manifest(rsa, 2, bytes.Length, digest);
                        host.ManifestGate = new TaskCompletionSource<bool>();
                        timer.Interval = 1;
                        await Until(() => host.ManifestRequests == 3, "Scheduled check did not start");
                        check.PerformClick();
                        Expect(status.Text.Contains("Checking for updates"), "Manual click should join a scheduled check already in progress");
                        // A disabled owner simulates an open native dialog. The fixture must never launch an installer.
                        form.Enabled = false;
                        host.ManifestGate.SetResult(true);
                        await Until(() => timer.Enabled && status.Text.Contains("Update found") && status.Text.Contains("restart"),
                            "A verified update should announce the pending restart in Game Capture");
                        Expect(host.ManifestRequests == 3 && host.ExecutableRequests == 1, "Joining a scheduled check downloaded twice");
                        string notice = status.Text;
                        typeof(CompanionWindow).GetField("pendingStatus", Private).SetValue(form, "New capture status");
                        typeof(CompanionWindow).GetMethod("RefreshView", Private).Invoke(form, null);
                        Expect(status.Text == notice, "A capture refresh erased the pending restart notice");
                    }
                    catch (Exception ex) { failure = ex; }
                    finally
                    {
                        if (host.ManifestGate != null) host.ManifestGate.TrySetResult(true);
                        tray.ContextMenuStrip.Items[1].PerformClick();
                    }
                };
                Application.Run(form);
                if (failure != null) throw new InvalidOperationException("Manual update UI fixture failed", failure);
            }
        }

        private static void CheckSetupChoices()
        {
            int fileRequests = 0, linkRequests = 0, finishes = 0, pairingSteps = 0;
            using (var host = new Form { Opacity = 0, ShowInTaskbar = false, ClientSize = new Size(440, 420) })
            using (var wizard = new SetupWizard(() => fileRequests++, () => linkRequests++, () => finishes++, null))
            {
                host.Controls.Add(wizard);
                host.Show();
                wizard.PairingStepOpened += (s, e) => pairingSteps++;
                var next = Named<Button>(wizard, "wizardContinue");
                var later = Named<Button>(wizard, "wizardDeferGame");
                var back = Named<Button>(wizard, "wizardBack");
                var finish = Named<Button>(wizard, "wizardFinish");
                var local = Named<RadioButton>(wizard, "wizardLocal");
                var discord = Named<RadioButton>(wizard, "wizardDiscord");
                var enable = Named<Button>(wizard, "wizardEnableLinks");
                var replayHelp = Named<Label>(wizard, "wizardReplayBindingHelp");
                Expect(!replayHelp.Visible, "Replay setup guidance appeared before pairing");
                Expect(!next.Enabled && !later.Visible, "Detection must finish before setup can continue");
                wizard.SetGameState(false, false, "No game found");
                Named<Button>(wizard, "wizardChooseConfig").PerformClick();
                Expect(fileRequests == 1 && later.Visible, "Missing game must offer manual configuration and explicit deferral");
                later.PerformClick();
                wizard.SetDiscordAvailable(false);
                Expect(!discord.Enabled && local.Enabled && !next.Enabled, "Local setup must remain available without a relay");
                local.PerformClick();
                next.PerformClick();
                Expect(finish.Enabled && !enable.Visible && linkRequests == 0, "Local setup must work without enabling links");
                back.PerformClick();
                wizard.SetDiscordAvailable(true);
                discord.PerformClick();
                next.PerformClick();
                Expect(wizard.IsDiscordPairingStep && pairingSteps == 1 && enable.Visible && !finish.Enabled,
                    "Discord setup must wait for the player to pair");
                enable.PerformClick();
                wizard.SetPairState(true, false);
                Expect(linkRequests == 1 && !enable.Visible && !finish.Enabled, "Browser association alone must not complete pairing");
                var instructions = Field<Label>(wizard, "finalDetail").Text;
                Expect(instructions.Contains("Steam — Run /rl verify by itself. Leave epic_id empty.") &&
                    instructions.Contains("Epic Games — Run /rl verify with your 32-character Epic Account ID in epic_id."),
                    "Discord setup must explain which verify command to use for each launcher");
                wizard.SetPairState(true, true);
                wizard.SetBusy(true);
                Expect(!back.Enabled && !finish.Enabled, "Navigation must wait for the active pairing operation");
                wizard.SetBusy(false);
                Expect(finish.Enabled && finish.Visible, "Confirmed pairing must allow completion");
                Expect(replayHelp.Visible && replayHelp.Text.Contains("Backspace"), "Confirmed pairing must show replay key guidance");
                var finishBrowse = Named<Button>(wizard, "wizardFinishChooseConfig");
                Expect(finishBrowse.Visible && finishBrowse.Enabled, "A paired player can locate a missing install during setup");
                finishBrowse.PerformClick();
                Expect(fileRequests == 2, "The final setup page did not open the config picker");
                wizard.SetGameState(false, true, "Rocket League on Steam is configured.");
                Expect(!finishBrowse.Visible && Field<Label>(wizard, "finalDetail").Text.Contains("Rocket League on Steam"),
                    "Completed pairing must identify which launcher was configured");
                finish.PerformClick();
                Expect(finishes == 1, "Setup must only finish after the player explicitly chooses Finish setup");
            }
        }

        private static async Task Until(Func<bool> condition, string description)
        {
            var elapsed = Stopwatch.StartNew();
            while (!condition())
            {
                if (elapsed.ElapsedMilliseconds > 5000) throw new TimeoutException(description);
                await Task.Delay(20);
            }
        }

        private static string[] Captures(string state)
        {
            string matches = Path.Combine(state, "captures", "matches");
            return Directory.Exists(matches) ? Directory.GetFiles(matches, "*.jsonl.gz") : new string[0];
        }

        private static string[] ReadCapture(string path)
        {
            using (var stream = new GZipStream(File.OpenRead(path), CompressionMode.Decompress))
            using (var reader = new StreamReader(stream))
                return reader.ReadToEnd().Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
        }

        private static void CheckFrameRate(string fixture, int rate)
        {
            int count = rate * 3;
            var state = Path.Combine(fixture, "stream-" + rate);
            int samples = 0, events = 0, nextSeq = 0;
            bool ordered = true;
            using (var done = new ManualResetEventSlim())
            using (var stop = new CancellationTokenSource())
            // Keep coverage for object payloads alongside the exporter's JSON-encoded Data strings.
            using (var feed = new FixtureFeed(rate, count, encodeData: rate != 60))
            {
                var watch = Stopwatch.StartNew();
                var collector = new Collector(Path.Combine(state, "captures"), text => {});
                collector.PlayerId = FixtureFeed.Selected;
                collector.RecordWritten += (id, seq, json) => {
                    ordered &= seq == nextSeq++;
                    if (json.Contains("\"kind\":\"sample\""))
                    {
                        ordered &= json.Contains("\"Goals\":3") && json.Contains("\"ballSpeed\":" + (500 + samples) + ",") &&
                            json.Contains("\"ballTeam\":255");
                        samples++;
                    }
                    if (json.Contains("\"kind\":\"RoundStarted\"")) events++;
                    if (json.Contains("\"kind\":\"end\"")) done.Set();
                };
                var worker = collector.RunAsync(feed.Port, stop.Token);
                bool completed = done.Wait(10000);
                stop.Cancel();
                worker.GetAwaiter().GetResult();
                Expect(completed && samples == count && ordered && events == 35, "Lost or reordered frames/events at " + rate + " Hz");
                string[] lines = ReadCapture(Captures(state).Single());
                Expect(lines.Length == nextSeq && !lines.Any(l => l.Contains(FixtureFeed.Other) || l.Contains("\"Goals\":58")),
                    "Compressed local capture differs from the privacy-filtered stream");
                Console.WriteLine("{0} Hz loopback feed: captured {1}/{2} samples and all {3} burst events in {4:F2}s.",
                    rate, samples, count, events, watch.Elapsed.TotalSeconds);
            }
        }

        private static bool IsFullyInView(Control control)
        {
            var bounds = control.RectangleToScreen(control.ClientRectangle);
            if (!control.Visible || bounds.IsEmpty) return false;
            for (var parent = control.Parent; parent != null; parent = parent.Parent)
                if (!parent.RectangleToScreen(parent.ClientRectangle).Contains(bounds)) return false;
            return true;
        }

        private static void CheckReachable(Control control)
        {
            for (var parent = control.Parent; parent != null; parent = parent.Parent)
            {
                var viewport = parent as ScrollableControl;
                if (viewport == null || !viewport.AutoScroll) continue;
                Expect(!viewport.HorizontalScroll.Visible, "Compact controls should fit without horizontal scrolling");
                viewport.ScrollControlIntoView(control);
            }
            Expect(IsFullyInView(control) && control.TabStop,
                "The control must be reachable at minimum window size: " + control.Name + " " + control.Text);
        }

        private static void CheckWindowLayout(CompanionWindow form)
        {
            string waiting = "Waiting for the local feed." + Environment.NewLine + "Launch or restart Rocket League.";
            Expect(CompanionWindow.CaptureLines("Waiting for the local feed. Launch or restart Rocket League.") == waiting &&
                CompanionWindow.CaptureLines(waiting) == waiting &&
                CompanionWindow.CaptureLines("Receiving 59.9 samples/s. Using TAStatsAPI.ini.") ==
                    "Receiving 59.9 samples/s." + Environment.NewLine + "Using TAStatsAPI.ini.",
                "Each capture sentence should start on its own line and preserve decimals and filenames");
            var disclosure = form.Controls.Find("captureDisclosure", true).OfType<Label>().Single();
            var more = Named<Button>(form, "moreOptions");
            var advanced = Named<TableLayoutPanel>(form, "advancedOptions");
            var browserLaunch = Named<CheckBox>(advanced, "browserLaunch");
            var folder = Named<Button>(advanced, "openCaptureFolder");
            var startup = Named<CheckBox>(advanced, "startWithWindows");
            var retention = Named<CheckBox>(advanced, "keepRecordings");
            var title = Named<Label>(form, "companionTitle");
            var version = Named<Label>(form, "companionVersion");
            Expect(!advanced.Visible && !browserLaunch.Visible && !folder.Visible, "More options must hide browser links and folder actions by default");
            Expect(version.Text == CompanionVersion.Display && version.Text.StartsWith("v") &&
                version.AccessibleDescription == CompanionVersion.BuildDetail && version.AccessibleDescription.Contains("Build ") &&
                IsFullyInView(version) && title.Parent == version.Parent && title.Right <= version.Left &&
                title.Top < version.Bottom && version.Top < title.Bottom,
                "Show the version next to the app name and expose the build identifier");
            Expect(IsFullyInView(disclosure) && disclosure.Text.Contains("sync to your server") && disclosure.Text.Contains("anonymous") &&
                disclosure.Text.Contains("Close") && disclosure.Text.Contains("tray"),
                "The initial view must explain capture and how to exit the tray app");

            var original = form.Size;
            form.Size = form.MinimumSize;
            form.PerformLayout();
            var bannerStatus = Field<Label>(form, "status");
            string originalStatus = bannerStatus.Text;
            bannerStatus.Text = waiting;
            form.PerformLayout();
            int requiredHeight = TextRenderer.MeasureText(waiting, bannerStatus.Font, new Size(bannerStatus.Width, Int32.MaxValue),
                TextFormatFlags.WordBreak | TextFormatFlags.NoPrefix | TextFormatFlags.NoPadding).Height;
            Expect(bannerStatus.Height >= requiredHeight && IsFullyInView(bannerStatus), "Multiline Game capture text must fit at minimum size");
            bannerStatus.Text = originalStatus;
            int textHeight = TextRenderer.MeasureText(disclosure.Text, disclosure.Font,
                new Size(disclosure.ClientSize.Width - disclosure.Padding.Horizontal, Int32.MaxValue),
                TextFormatFlags.WordBreak | TextFormatFlags.NoPrefix | TextFormatFlags.NoPadding).Height;
            Expect(disclosure.ClientSize.Height - disclosure.Padding.Vertical >= textHeight,
                "The disclosure is clipped at minimum width");
            Expect(IsFullyInView(version) && IsFullyInView(title) && title.Right <= version.Left, "Keep the header version legible at minimum width");
            CheckReachable(more);
            more.PerformClick();
            Expect(advanced.Visible, "More options must expand the settings");
            foreach (var control in new Control[] { startup, browserLaunch, retention, folder }) CheckReachable(control);
            Expect(startup.Checked && !retention.Checked && retention.Enabled, "Startup should default on and retention off before pairing");
            var clickCheckbox = typeof(CheckBox).GetMethod("OnClick", Private);
            clickCheckbox.Invoke(retention, new object[] { EventArgs.Empty });
            Expect(retention.Checked && Field<PrivateSync>(form, "sync").KeepSyncedRecordings, "The retention option must save the checked state");
            clickCheckbox.Invoke(retention, new object[] { EventArgs.Empty });
            Expect(!retention.Checked && !Field<PrivateSync>(form, "sync").KeepSyncedRecordings, "The retention option must save the unchecked state");
            clickCheckbox.Invoke(startup, new object[] { EventArgs.Empty });
            Expect(!startup.Checked && !(bool)typeof(CompanionWindow).GetProperty("StartsWithWindows", Private).GetValue(form, null),
                "The startup option must turn off sign-in startup");
            clickCheckbox.Invoke(startup, new object[] { EventArgs.Empty });
            foreach (var control in new Control[] { startup, browserLaunch, retention, Field<Control>(form, "captureRate"),
                Field<Control>(form, "replayKey"), Field<Control>(form, "saveReplays"), Field<Control>(form, "watchReplays") })
                Expect(control.AccessibleDescription.IndexOf("default", StringComparison.OrdinalIgnoreCase) >= 0,
                    "Document the default value for " + control.Name);
            foreach (var field in new[] { "captureRate", "chooseConfig", "saveReplays", "changeReplayKey", "watchReplays", "importReplays", "pair", "forgetPlayer" })
                CheckReachable(Field<Control>(form, field));
            more.PerformClick();
            Expect(!advanced.Visible, "Extra controls should collapse again");
            form.Size = original;
            more.PerformClick();
        }

        private static void CheckDualInstallWindow(string fixture)
        {
            var installs = new LauncherConfigFixture(Path.Combine(fixture, "dual-launcher-window"));
            string state = Directory.CreateDirectory(Path.Combine(fixture, "existing-dual-profile")).FullName;
            File.WriteAllText(Path.Combine(state, "player-id.txt"), LauncherConfigFixture.EpicPlayer);
            File.WriteAllText(Path.Combine(state, "game-config.txt"), installs.EpicDefault);
            using (var relay = new FixtureFeed())
            using (var steamFeed = new FixtureFeed(30, 120, replayPlayer: LauncherConfigFixture.SteamPlayer))
            using (var epicFeed = new FixtureFeed())
            {
                // Restore a verified Steam device even when the older plain-text owner and config both point at Epic.
                string pairDir = Directory.CreateDirectory(Path.Combine(state, "private-sync")).FullName;
                var device = new { Origin = "http://127.0.0.1:" + relay.Port, Token = new string('Q', 43),
                    Owner = LauncherConfigFixture.SteamPlayer, Id = Guid.NewGuid().ToString("N"), Verified = true, Protocol = 2 };
                File.WriteAllBytes(Path.Combine(pairDir, "pair.dpapi"), ProtectedData.Protect(
                    Encoding.UTF8.GetBytes(new JavaScriptSerializer().Serialize(device)), null, DataProtectionScope.CurrentUser));
                CheckDualInstallSelection(installs, state, steamFeed.Port, epicFeed.Port);
            }
        }

        [DllImport("user32.dll", EntryPoint = "SendMessageW")]
        private static extern IntPtr SendWindowMessage(IntPtr control, uint message, IntPtr value, IntPtr parameter);

        [StructLayout(LayoutKind.Sequential)]
        private struct ComboInfo
        {
            public int size;
            public Rectangle item, button;
            public int state;
            public IntPtr combo, edit, list;
        }

        [DllImport("user32.dll")]
        private static extern bool GetComboBoxInfo(IntPtr combo, ref ComboInfo info);

        private static void CheckReplayKeyDropdown(CompanionWindow form, ReplaySavePreferences prefs)
        {
            const uint keyDown = 0x0100, getTopIndex = 0x015B, mouseMove = 0x0200, mouseWheel = 0x020A;
            var combo = Field<ComboBox>(form, "replayKey");
            var more = (Button)form.Controls.Find("moreOptions", true).Single();
            more.PerformClick();
            var change = Field<Button>(form, "changeReplayKey");
            var confirm = Field<Button>(form, "confirmReplayKey");
            var cancel = Field<Button>(form, "cancelReplayKey");
            var active = Field<Label>(form, "activeReplayKey");
            Expect(!combo.Visible && !combo.Enabled && change.Visible, "The replay key editor must start closed.");
            CheckReachable(change);
            var refresh = typeof(CompanionWindow).GetMethod("RefreshView", Private);
            prefs.Change(prefs.Current(), true, Keys.None);
            refresh.Invoke(form, null);
            change.PerformClick();
            CheckReachable(combo);
            try
            {
                combo.DroppedDown = true;
                // Address the popup owned by the fixture. Wheel scrolls it, then hover previews the row under the pointer.
                var info = new ComboInfo { size = Marshal.SizeOf(typeof(ComboInfo)) };
                Expect(GetComboBoxInfo(combo.Handle, ref info) && info.list != IntPtr.Zero, "Missing native keybind list");
                for (int step = 0; step < 18; step++)
                    SendWindowMessage(info.list, mouseWheel, (IntPtr)(-120 << 16), IntPtr.Zero);
                int secondRow = (combo.ItemHeight + 2) << 16 | 4;
                SendWindowMessage(info.list, mouseMove, IntPtr.Zero, (IntPtr)secondRow);
                int top = SendWindowMessage(combo.Handle, getTopIndex, IntPtr.Zero, IntPtr.Zero).ToInt32();
                var browsed = (Keys)combo.SelectedItem;
                Expect(top > 0 && combo.SelectedIndex >= top && combo.DroppedDown && prefs.Current().Override == Keys.None,
                    "Wheel and hover should scroll to an uncommitted replay key");
                for (int i = 0; i < 3; i++) refresh.Invoke(form, null);
                Expect(combo.DroppedDown && Object.Equals(combo.SelectedItem, browsed) &&
                    top == SendWindowMessage(combo.Handle, getTopIndex, IntPtr.Zero, IntPtr.Zero).ToInt32(),
                    "Dashboard refresh moved the open replay-key list away from its browsed row");
                SendWindowMessage(combo.Handle, keyDown, (IntPtr)Keys.Return, IntPtr.Zero);
                refresh.Invoke(form, null);
                Expect(!combo.DroppedDown && prefs.Current().Override == Keys.None &&
                    Object.Equals(combo.SelectedItem, browsed) && active.Text.EndsWith("Use game binding"),
                    "Choosing a replay key in the dropdown must not apply it.");
                confirm.PerformClick();
                Expect(!combo.Visible && prefs.Current().Override == browsed &&
                    active.Text.EndsWith(ReplaySavePreferences.Label(browsed)), "Confirm did not apply the replay key.");
                change.PerformClick();
                combo.SelectedItem = Keys.None;
                cancel.PerformClick();
                refresh.Invoke(form, null);
                Expect(!combo.Visible && prefs.Current().Override == browsed, "Cancelling changed the saved binding.");
            }
            finally { combo.DroppedDown = false; more.PerformClick(); }
        }

        private static void CheckDualInstallSelection(LauncherConfigFixture installs, string state, int steamPort, int epicPort)
        {
            int requests = 0;
            using (var form = new CompanionWindow(state, discoverConfig: installs.Find,
                configureGame: (file, hz) => RocketLeagueSettings.Configure(file, hz, null, true),
                replayKeySender: (key, allowed, stop) => {
                    if (key != Keys.F7 || !allowed() || stop.IsCancellationRequested) return ReplayShortcutResult.Interrupted;
                    Interlocked.Increment(ref requests);
                    return ReplayShortcutResult.Sent;
                }))
            {
                var prefs = Field<ReplaySavePreferences>(form, "replaySavePreferences");
                string steamIni = LauncherConfigFixture.InitialIni.Replace("49124", steamPort.ToString());
                string epicIni = LauncherConfigFixture.InitialIni.Replace("49124", epicPort.ToString());
                File.WriteAllText(installs.SteamUser, steamIni);
                File.WriteAllText(installs.EpicDefault, epicIni);
                var tray = Field<NotifyIcon>(form, "tray");
                tray.Visible = false;
                form.Opacity = 0;
                form.ShowInTaskbar = false;
                Exception failure = null;
                form.Shown += async delegate
                {
                    try
                    {
                        await Until(() => Field<string>(form, "configuredPath") == installs.SteamUser &&
                            Field<object>(form, "workerStop") != null, "Steam player did not repair a saved Epic config on startup");
                        Expect(Field<CheckBox>(form, "watchReplays").Enabled && Field<CheckBox>(form, "watchReplays").Checked &&
                            Field<Control>(form, "importReplays").Enabled, "Newly paired player did not start watching for new saved replays");
                        Expect(Field<CheckBox>(form, "saveReplays").Checked && !Field<ComboBox>(form, "replayKey").Enabled &&
                            Field<Button>(form, "changeReplayKey").Enabled && Field<Label>(form, "activeReplayKey").Text.EndsWith("Use game binding"),
                            "Newly paired player did not use the detected in-game replay save key");
                        var context = Field<CheckBox>(form,"matchContext");
                        var privateSync = Field<PrivateSync>(form,"sync");
                        string binding = privateSync.ReplayPairingId;
                        long firstGeneration = privateSync.ContextGeneration(binding);
                        var save = Field<CheckBox>(form,"saveReplays");
                        var watch = Field<CheckBox>(form,"watchReplays");
                        Action<CheckBox> click = control => typeof(CheckBox).GetMethod("OnClick", Private)
                            .Invoke(control, new object[] { EventArgs.Empty });
                        Expect(context.Checked && context.Enabled && firstGeneration>0, "A new verified pairing should start with match context enabled");
                        click(save);
                        Expect(!context.Checked && !context.Enabled && watch.Checked && !privateSync.ContextEnabled(binding),
                            "Automatic saving must stop collection as well as disabling the checkbox");
                        click(save);
                        Expect(context.Checked && context.Enabled && privateSync.ContextGeneration(binding)>firstGeneration,
                            "Restoring both prerequisites should start a new collection generation");
                        click(context);
                        click(watch);
                        Expect(!context.Checked && !context.Enabled && save.Checked && !privateSync.ContextEnabled(binding),
                            "Automatic importing must gate match context");
                        click(watch);
                        Expect(context.Enabled && !context.Checked,"Changing a prerequisite should preserve an explicit opt-out");
                        click(context);
                        prefs.Change(prefs.Current(), true, Keys.F7);
                        form.Hide();
                        await Until(() => Volatile.Read(ref requests) == 1,
                            "The paired live collector did not request the configured save key while running in the tray");
                        form.OpenWindow();
                        CheckReplayKeyDropdown(form, prefs);
                        string configuredSteam = File.ReadAllText(installs.SteamUser);
                        Expect(configuredSteam.Contains("PacketSendRate=120") && Field<int>(form, "port") == steamPort &&
                            File.ReadAllText(installs.SteamDefault) == LauncherConfigFixture.InitialIni &&
                            File.ReadAllText(installs.EpicDefault) == epicIni && !File.Exists(installs.EpicDefault + ".norm-backup"),
                            "Steam setup must write only the selected Steam INI and listen on its port");
                        await (Task)typeof(CompanionWindow).GetMethod("ChangeOwnerAsync", Private)
                            .Invoke(form, new object[] { LauncherConfigFixture.EpicPlayer });
                        Expect(!Field<Control>(form, "importReplays").Enabled && !Field<CheckBox>(form, "watchReplays").Enabled &&
                            !Field<CheckBox>(form, "saveReplays").Enabled && !Field<ComboBox>(form, "replayKey").Enabled &&
                            !context.Checked && !context.Enabled,
                            "Unpaired player could import from a previous pairing");
                        Expect(Field<string>(form, "configuredPath") == installs.EpicDefault && Field<int>(form, "port") == epicPort &&
                            File.ReadAllText(installs.EpicDefault).Contains("PacketSendRate=120") &&
                            File.ReadAllText(installs.SteamUser) == configuredSteam, "Changing launcher must update the config and feed together");
                        File.Delete(installs.SteamUser);
                        File.Delete(installs.SteamDefault);
                        await (Task)typeof(CompanionWindow).GetMethod("ChangeOwnerAsync", Private)
                            .Invoke(form, new object[] { LauncherConfigFixture.SteamPlayer });
                        Expect(Field<string>(form, "configuredPath") == null && Field<object>(form, "workerStop") == null &&
                            !Field<ComboBox>(form, "captureRate").Enabled, "A missing Steam install must stop the former Epic feed");
                        File.WriteAllText(installs.EpicDefault, epicIni);
                        await (Task)typeof(CompanionWindow).GetMethod("ConfigureAsync", Private)
                            .Invoke(form, new object[] { installs.EpicDefault, null });
                        Expect(Field<string>(form, "configuredPath") == null && Field<object>(form, "workerStop") == null &&
                            File.ReadAllText(installs.EpicDefault) == epicIni, "A Steam user must not edit Epic through the manual picker");
                    }
                    catch (Exception ex) { failure = ex; }
                    tray.ContextMenuStrip.Items[1].PerformClick();
                };
                Application.Run(form);
                if (failure != null) throw new InvalidOperationException("Dual installation window fixture failed", failure);
            }
        }

        private static void CheckWindow(string fixture, int port)
        {
            var config = Directory.CreateDirectory(Path.Combine(fixture, "TAGame", "Config"));
            string ini = Path.Combine(config.FullName, "TAStatsAPI.ini");
            string state = Path.Combine(fixture, "state");
            string ownerFile = Path.Combine(state, "player-id.txt");
            File.WriteAllText(ini, "[TAGame.MatchStatsExporter_TA]\nPacketSendRate=0\nPort=0\nWebPort=" + port);

            const string selectedId = FixtureFeed.Selected;
            // First exit the wizard without finishing, then complete setup and restart the same installation.
            for (int launch = -1; launch < 2; ++launch)
            {
                int blockedTcp = port == 49123 ? 49122 : 49123;
                if (launch == 0)
                    File.WriteAllText(ini, File.ReadAllText(ini).Replace("\nPort=0", "\nPort=" + blockedTcp));
                Exception failure = null;
                var mode = CompanionThemeMode.Light;
                Color? accent = null;
                using (var form = new CompanionWindow(state, launch == -1 ? ini : null,
                    (launcher, saved, chosen) => saved == ini ? ini : null,
                    (path, hz) => RocketLeagueSettings.Configure(path, hz, null, launch != 0, candidate => candidate != blockedTcp),
                    startInTray: launch == 1, detectTheme: () => mode, detectAccent: () => accent))
                {
                    Action<CompanionThemeMode> changeTheme = selected => {
                        mode = selected;
                        SendWindowMessage(form.Handle, 0x001A, IntPtr.Zero, IntPtr.Zero);
                    };
                    if (launch != 1) form.Opacity = 0;
                    form.ShowInTaskbar = false;
                    var tray = Field<NotifyIcon>(form, "tray");
                    Expect(form.Text == "Norm Companion App" && tray.Text == form.Text, "Window and tray product name");
                    tray.Visible = false;
                    bool wasVisible = false;
                    form.VisibleChanged += (s,e) => wasVisible |= form.Visible;
                    form.CompanionStarted += async delegate
                    {
                        try
                        {
                            if (launch == 1)
                            {
                                changeTheme(CompanionThemeMode.Dark);
                                Expect(!wasVisible && !form.Visible && !form.ShowInTaskbar && !IsWindowVisible(form.Handle),
                                    "A tray update must start without ever showing the window");
                                form.OpenWindow();
                                Expect(form.Visible && form.ShowInTaskbar && form.Opacity == 1,
                                    "Tray Open must restore a window after an update");
                                form.Opacity = 0;
                                form.ShowInTaskbar = false;
                            }
                            if (launch <= 0)
                            {
                                var wizard = Named<SetupWizard>(form, "setupWizard");
                                var next = Named<Button>(wizard, "wizardContinue");
                                await Until(() => next.Enabled, "The wizard did not prepare the fixture config");
                                Expect(Field<string>(form, "configuredPath") == ini &&
                                    File.ReadAllText(Path.Combine(state, "game-config.txt")) == ini,
                                    "The manually chosen install must be saved and restored before launcher discovery");
                                if (launch == 0)
                                    Expect(Field<Label>(wizard, "gameDetail").Text.Contains("Restart Rocket League"),
                                        "A repaired stats port must explain the required game restart in setup");
                                Expect(wizard.Visible && Field<object>(form, "workerStop") == null &&
                                    !Named<Panel>(form, "dashboard").Visible && Captures(state).Length == 0,
                                    "Fresh setup must gate the dashboard and collector");
                                string earlyLink = new string('Q', 43);
                                form.OpenVerification(earlyLink);
                                Expect(Field<string>(form, "pendingHandoff") == earlyLink && wizard.Visible,
                                    "An early companion link must wait for the Discord setup step");
                                next.PerformClick();
                                Named<RadioButton>(wizard, "wizardLocal").PerformClick();
                                next.PerformClick();
                                var finish = Named<Button>(wizard, "wizardFinish");
                                Expect(finish.Visible && finish.Enabled && Field<object>(form, "workerStop") == null,
                                    "Local selection alone should not open the dashboard");
                                if (launch == -1)
                                {
                                    changeTheme(CompanionThemeMode.Dark);
                                    Expect(wizard.BackColor == CompanionStyle.Canvas && wizard.BackColor.GetBrightness() < 0.3 &&
                                        Field<Label>(wizard, "finalDetail").ForeColor == CompanionStyle.Muted &&
                                        Named<RadioButton>(wizard, "wizardLocal").Checked && finish.Visible && finish.Enabled,
                                        "A live theme switch must update the wizard without losing setup progress");
                                    form.Close();
                                    Expect(!form.Visible && !form.IsDisposed, "Closing setup must hide it in the tray");
                                    tray.ContextMenuStrip.Items[0].PerformClick();
                                    Expect(finish.Visible && Field<object>(form, "workerStop") == null,
                                        "Reopening from the tray must resume unfinished setup");
                                    tray.ContextMenuStrip.Items[1].PerformClick();
                                    return;
                                }
                                finish.PerformClick();
                            }
                            await Until(() => Field<object>(form, "workerStop") != null, "Listener did not start");
                            Expect(!form.Controls.Find("setupWizard", true).Any(w => w.Visible) &&
                                Named<Panel>(form, "dashboard").Visible && Field<string>(form, "pendingHandoff") == null,
                                "Completed setup must open the dashboard on this and future launches");
                            if (launch == 0)
                            {
                                CheckLiveDashboardThemes(form, changeTheme);
                                accent = Color.Purple;
                                SendWindowMessage(form.Handle, 0x0320, IntPtr.Zero, IntPtr.Zero);
                                Color firstAccent = Named<Button>(form, "serverAnalytics").BackColor;
                                accent = Color.Green;
                                SendWindowMessage(form.Handle, 0x0320, IntPtr.Zero, IntPtr.Zero);
                                Expect(firstAccent != Named<Button>(form, "serverAnalytics").BackColor,
                                    "A Windows accent change must refresh existing buttons even when the mode stays the same");
                            }
                            CheckWindowLayout(form);
                            Expect(Field<Label>(form, "config").Text.Contains("on port " + port), "Configured listener port");
                            var rate = Field<ComboBox>(form, "captureRate");
                            string expectedRate = launch == 0 ? "120 Hz" : "45 Hz";
                            Expect(rate.Enabled && rate.GetItemText(rate.SelectedItem) == expectedRate,
                                "Initial/default or restored capture rate should be " + expectedRate);
                            var players = Field<ComboBox>(form, "players");
                            var use = Field<Button>(form, "usePlayer");
                            var reset = Field<Button>(form, "forgetPlayer");
                            var pair = Field<Button>(form, "pair");
                            if (launch == 0)
                            {
                                foreach (int hz in new[] { 90, 60, 30, 120, 45 })
                                {
                                    string label = hz + " Hz";
                                    rate.SelectedItem = rate.Items.Cast<object>().Single(item => rate.GetItemText(item) == label);
                                    typeof(ComboBox).GetMethod("OnSelectionChangeCommitted", Private)
                                        .Invoke(rate, new object[] { EventArgs.Empty });
                                    await Until(() => rate.Enabled && File.ReadAllLines(ini).Contains("PacketSendRate=" + hz)
                                        && rate.GetItemText(rate.SelectedItem) == label, "The UI did not apply " + label);
                                }
                                await Until(() => players.Items.Count == 2, "The WebSocket roster did not reach the window");
                                Expect(players.SelectedIndex == -1 && !use.Enabled && !reset.Enabled && !pair.Enabled &&
                                    !File.Exists(ownerFile) && Captures(state).Length == 0, "Unselected player was saved or captured");
                                Expect(players.Items[1].ToString().Contains(selectedId), "Wrong live roster identity");
                                players.SelectedIndex = 1;
                                use.PerformClick();
                                await Until(() => reset.Enabled && File.Exists(ownerFile), "Selection was not saved");
                                Expect(File.ReadAllText(ownerFile) == selectedId && pair.Enabled, "Explicit selection must enable pairing");
                                await Until(() => Field<Label>(form, "status").Text.Contains("Recording your"), "Missing first socket capture");
                                Expect(!form.CanRestartForUpdate(() => null), "An active feed must defer an update");
                                form.Close();
                                Expect(!form.Visible && !form.IsDisposed, "X should hide to the tray");
                                tray.ContextMenuStrip.Items[0].PerformClick();
                                Expect(form.Visible && form.WindowState == FormWindowState.Normal, "Tray Open should restore");
                                form.WindowState = FormWindowState.Minimized;
                                await Until(() => !form.Visible, "Minimize should hide to the tray");
                                form.OpenWindow();
                                Expect(form.Visible && form.WindowState == FormWindowState.Normal, "Minimized window did not restore");
                            }
                            else
                            {
                                Expect(reset.Enabled && pair.Enabled &&
                                    Field<Label>(form, "platformId").Text.Contains(selectedId.Split('|')[1]), "Saved player did not survive restart");
                                await Until(() => Field<Label>(form, "status").Text.Contains("Recording your"), "Missing resumed socket capture");
                                reset.PerformClick();
                                await Until(() => !reset.Enabled && !File.Exists(ownerFile), "Reset did not clear the player");
                                await Until(() => players.Items.Count == 2, "Roster did not return after reset");
                                Expect(!pair.Enabled && players.SelectedIndex == -1, "Reset should leave collection unassigned");
                            }
                        }
                        catch (Exception ex) { failure = ex; }
                        tray.ContextMenuStrip.Items[1].PerformClick();
                    };
                    form.RunCompanion();
                    if (failure != null) throw new InvalidOperationException("Window fixture failed", failure);
                    Expect(form.IsDisposed && Field<Task>(form, "worker").IsCompleted, "Tray Close must drain the collector and exit");
                }
            }
            var captures = Captures(state);
            Expect(captures.Length == 2, "Expected just the two explicitly selected captures");
            foreach (string path in captures)
            {
                string[] lines = ReadCapture(path);
                Expect(lines.Length == 3 && lines[0].Contains("\"gameKey\":") && lines[1].Contains("\"Goals\":3") &&
                    lines[1].Contains("\"blueScore\":4") && lines[2].Contains("\"reason\":\"stopped\""),
                    "Capture missing private match key, owner stats, anonymous score, or drained end record");
                foreach (string raw in new[] { selectedId, FixtureFeed.Other, FixtureFeed.MatchId,
                    "First candidate", "Second candidate", "\"Goals\":58" })
                    Expect(!lines.Any(line => line.Contains(raw)), "Raw identities or another player's statistics reached disk");
            }
        }
    }
}
