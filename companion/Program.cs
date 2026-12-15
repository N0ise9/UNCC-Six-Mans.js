using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Win32;

namespace NormCompanion
{
    internal static class Program
    {
        [STAThread]
        private static void Main(string[] args)
        {
            if (CompanionUpdater.RunHelperIfRequested(args)) return;
            bool signIn = args.Length == 1 && args[0] == WindowsStartup.SignInArgument;
            bool startInTray = signIn || (args.Length == 1 && args[0] == "--norm-updated-tray");
            if (!startInTray && !BrowserLaunch.Accepts(args)) return;
            string dataRoot = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Norm Companion");
            if (!startInTray) { RunCompanion(args, dataRoot, false, false); return; }
            try
            {
                // A background launch must not open WinForms' unhandled-exception dialog.
                // Exiting also lets the update helper roll back a build that couldn't start.
                Application.SetUnhandledExceptionMode(UnhandledExceptionMode.ThrowException);
                RunCompanion(args, dataRoot, true, signIn);
            }
            catch (Exception ex)
            {
                Environment.ExitCode = 1;
                try
                {
                    Directory.CreateDirectory(dataRoot);
                    File.WriteAllText(Path.Combine(dataRoot, "last-background-error.txt"),
                        DateTime.UtcNow.ToString("O") + " " + ex.GetType().Name);
                }
                catch (Exception) { /* Startup may have failed because the profile cannot be written. */ }
            }
        }

        private static void RunCompanion(string[] args, string dataRoot, bool startInTray, bool signIn)
        {
            var startup = new WindowsStartup(Registry.CurrentUser, Application.ExecutablePath);
            if (signIn)
            {
                // A stale command can already be queued when the player disables startup or moves the app.
                try { if (!startup.RegisteredForThisCopy()) return; }
                catch (Exception ex) { if (WindowsStartup.RegistryUnavailable(ex)) return; throw; }
            }
            string handoff = args.Length == 1 ? BrowserLaunch.VerifiedHandoff(args[0]) : null;
            bool firstInstance;
            using (var open = new EventWaitHandle(false, EventResetMode.AutoReset, @"Local\NormCompanion.Open"))
            using (var instance = new Mutex(true, @"Local\NormCompanion.Instance", out firstInstance))
            {
                if (!firstInstance)
                {
                    if (!startInTray) open.Set();
                    if (handoff != null && !VerifyLaunchPipe.Forward(VerifyLaunchPipe.Name, handoff))
                        MessageBox.Show("Close the running companion from its tray menu, open the current download, then click the link again.",
                            "Norm Companion App");
                    return;
                }
                try
                {
                    Application.EnableVisualStyles();
                    Application.SetCompatibleTextRenderingDefault(false);
                    using (var window = new CompanionWindow(dataRoot, updater: CompanionUpdater.CreateDefault(), startInTray: startInTray,
                        replayKeySender: ReplaySaveKey.TryHold, startup: startup, fromSignIn: signIn,
                        browserRegistry: Registry.CurrentUser, mergedBrowserClasses: Registry.ClassesRoot))
                    {
                        // Create the handle on the UI thread before a second launch can request the window.
                        if (window.Handle == IntPtr.Zero) return;
                        var wait = ThreadPool.RegisterWaitForSingleObject(open, (state, timedOut) =>
                        {
                            try { window.BeginInvoke(new Action(window.OpenWindow)); }
                            catch (InvalidOperationException) { /* The window has closed. */ }
                        }, null, Timeout.Infinite, false);
                        try
                        {
                            using (var launches = new VerifyLaunchPipe(VerifyLaunchPipe.Name, code =>
                            {
                                try { window.BeginInvoke(new Action(() => window.OpenVerification(code))); }
                                catch (InvalidOperationException) { /* The window has closed. */ }
                            }))
                            {
                                window.CompanionStarted += (s, e) => CompanionUpdater.SignalReady();
                                if (handoff != null) window.CompanionStarted += (s, e) => window.OpenVerification(handoff);
                                window.RunCompanion();
                            }
                        }
                        finally { wait.Unregister(null); }
                    }
                }
                finally { instance.ReleaseMutex(); }
            }
        }
    }

    internal sealed partial class CompanionWindow : WindowsThemeForm
    {
        private const int DefaultPort = 49124;
        private readonly string settingsDirectory;
        private readonly string captureDirectory;
        private readonly string ownerPath;
        private readonly Func<GameLauncher, string, bool, string> discoverConfig;
        private readonly Func<string, int?, ExporterSettings> configureGame;
        private readonly Icon appIcon;
        private readonly NotifyIcon tray;
        private readonly ContextMenuStrip menu = new ContextMenuStrip();
        private readonly System.Windows.Forms.Timer displayTimer = new System.Windows.Forms.Timer();
        private readonly Label status = TextLabel("Starting listener…");
        private string captureStatusText;
        private readonly Label restartNotice = TextLabel("");
        private readonly Label config = TextLabel("Looking for Rocket League settings…");
        private readonly Label owner = TextLabel("");
        private string displayedPlayer, observedPlayerName;
        private readonly ComboBox players = new ComboBox();
        private readonly ComboBox captureRate = new ComboBox();
        private readonly Button chooseConfig = new CompanionButton();
        private readonly Button locateConfig = new CompanionButton();
        private readonly Button usePlayer = new CompanionButton();
        private readonly Button forgetPlayer = new CompanionButton();
        private readonly Button pair = new CompanionButton();
        private readonly Button disconnect = new CompanionButton();
        private readonly Button analytics = new CompanionButton { Name = "serverAnalytics" };
        private bool openingAnalytics;
        private readonly Label syncStatus = TextLabel("");
        private readonly PrivateSync sync;
        private readonly ReplayImporter replays;
        private readonly ReplaySavePreferences replaySavePreferences;
        private readonly ReplaySaveScheduler replaySaveScheduler;

        private readonly object viewLock = new object();
        private string pendingStatus;
        private RosterPlayer[] pendingRoster;
        private RosterPlayer[] roster = new RosterPlayer[0];
        private int generation;
        private int port = DefaultPort;
        private int configuredRate = RocketLeagueSettings.DefaultCaptureRate;
        private string configuredPath;
        private string locatedPath;
        private string playerId;
        private CancellationTokenSource workerStop;
        private Task worker = Task.FromResult(0);
        private volatile Collector activeCollector;
        private Task configWork = Task.FromResult(0);
        private int configRequest;
        private bool exiting;
        private bool canClose;
        private bool changingOwner;
        private bool accountBusy;
        private bool resourcesDisposed;
        private readonly WindowsStartup windowsStartup;
        private readonly RegistryKey browserRegistry;
        private bool StartsWithWindows { get; set; }
        private bool started;
        internal event EventHandler CompanionStarted;

        internal CompanionWindow(string dataRoot, string initialConfigPath = null, Func<GameLauncher, string, bool, string> discoverConfig = null,
            Func<string, int?, ExporterSettings> configureGame = null, CompanionUpdater updater = null, bool startInTray = false,
            Func<Keys,Func<bool>,CancellationToken,ReplayShortcutResult> replayKeySender = null,
            WindowsStartup startup = null, bool fromSignIn = false, RegistryKey browserRegistry = null,
            RegistryKey mergedBrowserClasses = null, Func<CompanionThemeMode> detectTheme = null,
            Func<Color?> detectAccent = null) : base(detectTheme, detectAccent)
        {
            Text = Application.ProductName;
            AutoScaleMode = AutoScaleMode.Font;
            Font = dashboardFont;
            StartPosition = FormStartPosition.CenterScreen;
            this.updater = updater;
            captureStatusText = status.Text;
            resumeInTray = startInTray;
            if (resumeInTray) ShowInTaskbar = false;
            windowsStartup = startup;
            this.browserRegistry = browserRegistry;
            try
            {
                StartsWithWindows = fromSignIn || startup == null || startup.Restore();
            }
            catch (Exception ex) { if (!WindowsStartup.RegistryUnavailable(ex)) throw; }
            ClientSize = new Size(650, 488);
            MinimumSize = SizeFromClientSize(new Size(410, 365));
            settingsDirectory = dataRoot;
            replayLaunchReminder = new ReplayLaunchReminder(settingsDirectory);
            captureDirectory = Path.Combine(settingsDirectory, "captures");
            ownerPath = Path.Combine(settingsDirectory, "player-id.txt");
            this.discoverConfig = discoverConfig ?? RocketLeagueSettings.FindConfig;
            this.configureGame = configureGame ?? RocketLeagueSettings.Configure;
            appIcon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            Icon = appIcon;
            menu.Items.Add("Open", null, (s, e) => OpenWindow());
            menu.Items.Add("Close", null, async (s, e) => await ExitAsync());
            tray = new NotifyIcon { Text = Text, Icon = appIcon, ContextMenuStrip = menu, Visible = true };
            tray.DoubleClick += (s, e) => OpenWindow();
            tray.BalloonTipClicked += (s, e) => {
                OpenWindow();
                if (openSavedReplayOptions != null) openSavedReplayOptions();
            };
            replayLaunchTimer.Tick += (s, e) => CheckReplayLaunchReminder();

            try
            {
                browserLaunch.Checked = browserRegistry == null ||
                    BrowserLaunch.RestoreEnabled(browserRegistry, Application.ExecutablePath, mergedBrowserClasses);
            }
            catch (System.Security.SecurityException) { browserLaunch.Enabled = false; }
            catch (UnauthorizedAccessException) { browserLaunch.Enabled = false; }
            catch (IOException) { browserLaunch.Enabled = false; }
            browserLaunch.Click += (s, e) => SetBrowserLinks(browserLaunch.Checked);
            BuildDashboard(browserLaunch);

            try { if (File.Exists(ownerPath)) playerId = File.ReadAllText(ownerPath).Trim(); }
            catch (Exception ex) { ShowProblem("Could not read your saved player", ex); }
            try
            {
                sync = new PrivateSync(settingsDirectory, playerId);
                playerId = sync.PairedPlayerId ?? playerId;
            }
            catch (Exception) { syncStatus.Text = "Private sync unavailable. Captures stay on this device."; }
            InitializeRetentionOption();
            if (sync != null)
            {
                var gameFolders = ReplayImporter.DefaultGameFolders();
                replaySavePreferences = new ReplaySavePreferences(settingsDirectory, () => sync.PairedPlayerId, () => sync.ReplayPairingId, gameFolders);
                if (replayKeySender != null)
                {
                    replaySaveScheduler = new ReplaySaveScheduler(settingsDirectory, () => sync.ReplayPairingId,
                        replaySavePreferences.ActiveSaveKey, replayKeySender);
                    sync.ReplayFileQueued += replaySaveScheduler.RecordQueuedReplay;
                }
                replays = new ReplayImporter(settingsDirectory, Array.ConvertAll(gameFolders,folder=>Path.Combine(folder,"Demos")),
                    () => sync.PairedPlayerId, () => sync.ReplayPairingId, sync.QueueReplay, seriesImport: sync.ImportSeriesReplay,
                    contextEnabled: sync.ContextEnabled, queueWatched: sync.QueueWatchedReplay);
            }
            ShowFirstRunIfNeeded();
            FollowWindowsTheme(RefreshThemeControls);
            UpdateOwner();
            displayTimer.Interval = 400;
            displayTimer.Tick += (s, e) => RefreshView();
            VisibleChanged += (s, e) => { displayTimer.Enabled = Visible && !exiting; if (Visible) RefreshView(); };
            Shown += (s, e) => StartCompanion();
            CompanionStarted += async (s, e) =>
            {
                StartUpdateChecks();
                if (replaySaveScheduler != null) replayLaunchTimer.Start();
                await ConfigureAsync(initialConfigPath);
                await RestartCollectorAsync();
            };
        }

        private void SetStartsWithWindows(bool selected)
        {
            if (windowsStartup != null) windowsStartup.SetEnabled(selected);
            StartsWithWindows = selected;
        }

        private void StartCompanion()
        {
            if (started || exiting) return;
            started = true;
            if (CompanionStarted != null) CompanionStarted(this, EventArgs.Empty);
        }

        internal void RunCompanion()
        {
            if (!resumeInTray) { Application.Run(this); return; }
            // Application.Run(form) always shows its main form. A tray launch needs only
            // a message loop and a hidden handle for the collector, updater and Open requests.
            using (var context = new ApplicationContext())
            {
                FormClosedEventHandler closed = (s, e) => context.ExitThread();
                FormClosed += closed;
                try
                {
                    if (Handle == IntPtr.Zero) return;
                    BeginInvoke(new Action(StartCompanion));
                    Application.Run(context);
                }
                finally { FormClosed -= closed; }
            }
        }

        private static Label TextLabel(string text)
        {
            return new Label { Text = text, AutoSize = true, Dock = DockStyle.Top, UseMnemonic = false };
        }

        private static void AddRow(TableLayoutPanel layout, Control control)
        {
            layout.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            layout.Controls.Add(control, 0, layout.RowCount++);
        }

        private static void SetButton(Button button, string text, EventHandler onClick, bool primary = false)
        {
            CompanionStyle.StyleButton(button, primary);
            button.Text = text;
            button.Click += onClick;
        }

        internal void OpenWindow()
        {
            if (exiting || IsDisposed) return;
            if (resumeInTray)
            {
                resumeInTray = false;
                ShowInTaskbar = true;
            }
            Show();
            WindowState = FormWindowState.Normal;
            Activate();
        }

        protected override void OnResize(EventArgs e)
        {
            base.OnResize(e);
            if (!exiting && WindowState == FormWindowState.Minimized) Hide();
        }

        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            if (!canClose && e.CloseReason == CloseReason.UserClosing)
            {
                e.Cancel = true;
                Hide();
            }
            else if (!canClose)
            {
                // Shutdown/logoff cannot wait on another window message. The worker never waits for the UI thread.
                BeginExit();
                DrainWorkAsync().GetAwaiter().GetResult();
                canClose = true;
            }
            base.OnFormClosing(e);
        }

        private void BeginExit()
        {
            exiting = true;
            if (replaySaveScheduler != null) replaySaveScheduler.Stop();
            if (replays != null) replays.Stop();
            StopUpdateChecks();
            StopCollector();
            displayTimer.Stop();
            replayLaunchTimer.Stop();
            stopSettingsReport.Cancel();
            tray.Visible = false;
        }

        private async Task ExitAsync(bool applyingUpdate = false)
        {
            if (exiting) return;
            BeginExit();
            if (!applyingUpdate) await updateWork;
            await DrainWorkAsync();
            canClose = true;
            Close();
        }

        private async Task DrainWorkAsync()
        {
            await worker.ConfigureAwait(false);
            if (replaySaveScheduler != null) await replaySaveScheduler.Completion.ConfigureAwait(false);
            if (replays != null) await replays.Completion.ConfigureAwait(false);
            // Finish any active INI discovery or atomic update before letting Windows close the process.
            try { await configWork.ConfigureAwait(false); }
            catch (Exception) { /* ConfigureAsync handles configuration errors. */ }
        }

        protected override void Dispose(bool disposing)
        {
            bool release = disposing && !resourcesDisposed;
            if (release)
            {
                resourcesDisposed = true;
                if (replaySaveScheduler != null) replaySaveScheduler.Dispose();
                if (replays != null) replays.Dispose();
                DisposeUpdateChecks();
                if (sync != null) sync.Dispose();
                displayTimer.Dispose();
                replayLaunchTimer.Dispose();
                stopSettingsReport.Dispose();
                tray.Dispose();
                menu.Dispose();
                if (workerStop != null) workerStop.Dispose();
                appIcon.Dispose();
            }
            base.Dispose(disposing);
            if (release) DisposeDashboardResources();
        }

        private async void ChooseConfig(object sender, EventArgs args)
        {
            using (var picker = new OpenFileDialog
            {
                Title = "Select stats config for " + GameLabel(CurrentLauncher),
                Filter = "Rocket League stats config|TAStatsAPI.ini;DefaultStatsAPI.ini",
                CheckFileExists = true, RestoreDirectory = true
            })
            {
                if (!String.IsNullOrEmpty(locatedPath) && Directory.Exists(Path.GetDirectoryName(locatedPath)))
                {
                    picker.InitialDirectory = Path.GetDirectoryName(locatedPath);
                    picker.FileName = Path.GetFileName(locatedPath);
                }
                if (picker.ShowDialog(this) != DialogResult.OK) return;
                string name = Path.GetFileName(picker.FileName);
                if (!String.Equals(name, "TAStatsAPI.ini", StringComparison.OrdinalIgnoreCase) &&
                    !String.Equals(name, "DefaultStatsAPI.ini", StringComparison.OrdinalIgnoreCase))
                {
                    MessageBox.Show(this, "Choose TAStatsAPI.ini or DefaultStatsAPI.ini.", Text);
                    return;
                }
                await ConfigureAsync(picker.FileName);
            }
        }

        private GameLauncher CurrentLauncher
        {
            get { return RocketLeagueSettings.LauncherForPlayer((sync == null ? null : sync.PairedPlayerId) ?? playerId); }
        }

        private static string GameLabel(GameLauncher launcher)
        {
            return launcher == GameLauncher.Unknown ? "Rocket League" : "Rocket League on " + launcher;
        }

        private string ConfigChoicePath(GameLauncher launcher)
        {
            string suffix = launcher == GameLauncher.Unknown ? "" : "-" + launcher.ToString().ToLowerInvariant();
            return Path.Combine(settingsDirectory, "game-config" + suffix + ".txt");
        }

        private string ReadConfigChoice(GameLauncher launcher)
        {
            try
            {
                string saved = File.ReadAllText(ConfigChoicePath(launcher)).Trim();
                if (Path.IsPathRooted(saved)) return saved;
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
            catch (ArgumentException) { }
            return null;
        }

        private string FindStartupConfig(GameLauncher launcher)
        {
            if (launcher != GameLauncher.Unknown)
            {
                string saved = ReadConfigChoice(launcher);
                if (saved != null)
                {
                    string confirmed = discoverConfig(launcher, RocketLeagueSettings.ResolvePreferredConfig(saved), true);
                    if (confirmed != null) return confirmed;
                }
            }
            return discoverConfig(launcher, ReadConfigChoice(GameLauncher.Unknown), false);
        }

        private async Task ConfigureAsync(string selectedPath, int? requestedRate = null)
        {
            if (exiting) return;
            int request = ++configRequest;
            GameLauncher launcher = CurrentLauncher;
            string game = GameLabel(launcher);
            // A new account must never inherit the previous config, rate control or port.
            if (selectedPath == null)
            {
                configuredPath = locatedPath = null;
                restartNotice.Visible = false;
            }
            if (setupWizard != null) setupWizard.SetGameState(true, false, "Looking for Rocket League…");
            string setupDetail = launcher == GameLauncher.Unknown
                ? "Choose the config from the launcher you play on."
                : "Open the " + launcher + " installation and choose TAStatsAPI.ini or DefaultStatsAPI.ini from TAGame\\Config.";
            bool gameReady = configuredPath != null;
            chooseConfig.Enabled = false;
            locateConfig.Enabled = false;
            captureRate.Enabled = false;
            try
            {
                // Serialize disk writes and ignore a discovery superseded by pairing or another selection.
                try { await configWork; } catch (Exception) { /* The original request reports its error. */ }
                if (exiting || request != configRequest) return;
                var discovery = Task.Run(() => selectedPath == null ? FindStartupConfig(launcher) :
                    discoverConfig(launcher, selectedPath, true));
                configWork = discovery;
                string path = await discovery;
                if (exiting || request != configRequest || launcher != CurrentLauncher) return;
                if (String.IsNullOrEmpty(path))
                {
                    config.Text = setupDetail;
                    return;
                }
                locatedPath = path;
                var enable = Task.Run(() => configureGame(path, requestedRate));
                configWork = enable;
                var settings = await enable;
                if (exiting || request != configRequest || launcher != CurrentLauncher) return;
                int enabledPort = settings.WebPort;
                if (enabledPort < 1 || enabledPort > 65535) throw new InvalidDataException("Invalid port number.");
                gameReady = true;
                setupDetail = settings.Changed ? "Launch or restart " + game + " to apply the settings." :
                    game + " is configured.";
                if (settings.PortsRepaired)
                {
                    setupDetail = "Stats ports updated. Restart " + game + " to connect.";
                    restartNotice.Text = CaptureLines(setupDetail);
                    restartNotice.Visible = true;
                }
                configuredPath = path;
                configuredRate = settings.SamplesPerSecond;
                config.Text = game + " · " + Path.GetFileName(path) + " requests " + settings.SamplesPerSecond + " Hz on port " + enabledPort + "." +
                    (settings.Changed ? " Launch or restart Rocket League to apply the change." : "");
                if (selectedPath != null && !requestedRate.HasValue)
                {
                    try { SaveLocalSetting(ConfigChoicePath(launcher), Path.GetFullPath(path)); }
                    catch (Exception ex)
                    {
                        if (!(ex is IOException) && !(ex is UnauthorizedAccessException)) throw;
                        const string warning = " Select this config again next time. Its location could not be saved.";
                        setupDetail += warning;
                        config.Text += warning;
                    }
                }
                bool reconnect = workerStop != null ? port != enabledPort : selectedPath != null;
                port = enabledPort;
                if (reconnect) await RestartCollectorAsync();
            }
            catch (Exception ex)
            {
                setupDetail = "Could not prepare the game feed. " + ex.Message;
                if (!exiting && request == configRequest) config.Text = "Could not configure " + game + ". " + ex.Message;
            }
            finally
            {
                if (!exiting && request == configRequest)
                {
                    chooseConfig.Enabled = true;
                    locateConfig.Enabled = true;
                    locateConfig.Visible = configuredPath == null;
                    captureRate.SelectedItem = configuredRate;
                    captureRate.Enabled = configuredPath != null;
                    if (setupWizard != null) setupWizard.SetGameState(false, gameReady, setupDetail);
                }
            }
        }

        private async Task ChangeOwnerAsync(string newId)
        {
            if (exiting || accountBusy || String.Equals(newId, playerId, StringComparison.Ordinal)) return;
            GameLauncher previousLauncher = CurrentLauncher;
            changingOwner = true;
            accountBusy = true;
            UpdateButtons();
            try
            {
                StopCollector();
                Task unpaired = sync == null ? Task.FromResult(0) : sync.UnpairAsync();
                await Task.WhenAll(worker, unpaired);
                if (exiting) return;
                SaveSelection(newId);
                if (sync != null) sync.SetOwner(newId);
                playerId = newId;
                if (newId == null) players.SelectedIndex = -1;
                if (previousLauncher != CurrentLauncher) await ConfigureAsync(null);
            }
            catch (Exception ex) { ShowProblem("Could not change your player selection", ex); }
            finally
            {
                changingOwner = false;
                accountBusy = false;
            }
            if (!exiting)
            {
                UpdateOwner();
                await RestartCollectorAsync();
            }
        }

        private void SaveSelection(string id)
        {
            if (id == null) { File.Delete(ownerPath); return; }
            SaveLocalSetting(ownerPath, id);
        }

        private void SaveLocalSetting(string destination, string value)
        {
            Directory.CreateDirectory(settingsDirectory);
            string temp = Path.Combine(settingsDirectory, Guid.NewGuid().ToString("N") + ".tmp");
            try
            {
                File.WriteAllText(temp, value, new UTF8Encoding(false));
                if (File.Exists(destination)) File.Replace(temp, destination, null);
                else File.Move(temp, destination);
            }
            finally { if (File.Exists(temp)) File.Delete(temp); }
        }

        internal async void OpenVerification(string handoff)
        {
            if (exiting || IsDisposed) return;
            OpenWindow();
            if (setupWizard != null && !setupWizard.IsDiscordPairingStep)
            {
                pendingHandoff = handoff;
                setupWizard.SetHandoffWaiting(true);
                return;
            }
            if (accountBusy) return;
            if (sync == null || sync.PairedPlayerId != null)
            {
                MessageBox.Show(this, sync == null ? "Private sync is unavailable." :
                    "This companion is already paired. To switch pairings, choose Disconnect first and reopen your link.", Text);
                return;
            }
            Uri relay = BrowserLaunch.VerifiedRelay();
            if (relay == null)
            {
                MessageBox.Show(this, "Download the companion from the account linking page to connect to this Norm relay.", Text);
                return;
            }
            accountBusy = true;
            UpdateButtons();
            if (setupWizard != null) setupWizard.SetBusy(true);
            syncStatus.Text = "Checking your account link…";
            bool restart = false;
            try
            {
                var confirmed = await sync.PreviewVerifiedAsync(relay, handoff);
                string accountDetails = confirmed.SelfReported ?
                    "Self-reported Epic ID (ownership unverified). Continue only if this ID belongs to you." :
                    "You confirmed this account by signing in with your game provider.";
                if (exiting || MessageBox.Show(this, accountDetails + Environment.NewLine + Environment.NewLine +
                    "Pair this PC with " + confirmed.PlayerId + " and sync future recordings to " +
                    relay.Authority + " when this account appears in a match?" + Environment.NewLine + Environment.NewLine +
                    PairingDialog.SharingNotice + " " +
                    PairingDialog.RecordingNotice(sync.KeepSyncedRecordings), Text, MessageBoxButtons.YesNo,
                    MessageBoxIcon.Question, MessageBoxDefaultButton.Button2) != DialogResult.Yes) return;
                // The previous listener must finish before new device credentials can accept any records.
                changingOwner = true;
                restart = true;
                StopCollector();
                await worker;
                if (exiting) return;
                await sync.RedeemVerifiedAsync(relay, handoff, confirmed);
                playerId = confirmed.PlayerId;
                await ConfigureAsync(null);
                SaveSelection(playerId);
            }
            catch (Exception)
            {
                if (!exiting) MessageBox.Show(this, sync.PairedPlayerId != null ?
                    "Your pairing was saved. The local player selection could not be written to disk." :
                    "This verification link could not be used. Check your connection and reopen /rl verify in Discord.", Text);
            }
            finally
            {
                changingOwner = false;
                accountBusy = false;
                if (!exiting)
                {
                    if (setupWizard != null)
                    {
                        setupWizard.SetBusy(false);
                        setupWizard.SetPairState(browserLaunch.Checked, sync.PairedPlayerId != null);
                    }
                    UpdateOwner();
                }
            }
            if (restart && !exiting) await RestartCollectorAsync();
        }

        private void UpdateOwner()
        {
            bool hasPlayer = !String.IsNullOrEmpty(playerId);
            owner.Text = "Start a match to see your player here.";
            owner.Visible = !hasPlayer && players.Items.Count == 0;
            rosterActions.Visible = players.Items.Count > 0;
            UpdateButtons();
        }

        private void UpdateButtons()
        {
            UpdateAccountDetails();
            RefreshReplayControls();
            var selected = players.SelectedItem as PlayerChoice;
            usePlayer.Enabled = !accountBusy && selected != null && !MatchCapture.SamePlayer(playerId, selected.Id);
            forgetPlayer.Enabled = !accountBusy && !String.IsNullOrEmpty(playerId);
            bool paired = sync != null && !String.IsNullOrEmpty(playerId) && sync.PairedPlayerId == playerId;
            pair.Enabled = !accountBusy && sync != null && !String.IsNullOrEmpty(playerId) && !paired;
            disconnect.Enabled = !accountBusy && paired;
            disconnect.Visible = paired;
            analytics.Visible = paired;
            analytics.Enabled = paired && !accountBusy && !openingAnalytics;
            if (sync != null && !accountBusy)
            {
                string description = sync.StatusMessage;
                if (String.IsNullOrEmpty(description) || description == "Private sync is off.")
                    description = paired ? "Paired with Norm." : "Run /rl verify in Discord to pair this PC.";
                if (syncStatus.Text != description) syncStatus.Text = description;
            }
        }

        private void UpdateAccountDetails()
        {
            bool selected = !String.IsNullOrEmpty(playerId);
            identities.Visible = selected;
            if (displayedPlayer != playerId)
            {
                displayedPlayer = playerId;
                observedPlayerName = null;
            }
            if (!selected)
            {
                platformName.Text = platformId.Text = discordName.Text = discordId.Text = "";
                return;
            }

            var current = roster.FirstOrDefault(p => p != null && MatchCapture.SamePlayer(playerId, p.Id));
            if (current != null) observedPlayerName = PrivateSync.DisplayName(current.Name) ?? observedPlayerName;
            var profile = sync == null ? null : sync.ProfileFor(playerId, Visible, observedPlayerName);
            var parts = playerId.Split('|');
            string login = parts.Length == 3 ? parts[0] : "Game account";
            platformLabel.Text = login == "Epic" ? "Epic Games" : login;
            platformId.Text = "ID  " + (parts.Length == 3 ? parts[1] : playerId) +
                (parts.Length == 3 && parts[2] != "0" ? "  ·  Seat " + parts[2] : "");
            string name = profile == null ? null : profile.PlatformUsername;
            string inGame = observedPlayerName ?? (profile == null ? null : profile.ObservedUsername);
            platformName.Text = name ?? (inGame == null ? "" : inGame + "  ·  In-game");
            platformName.Visible = platformName.Text.Length > 0;
            discordName.Text = profile == null ? "Not linked" : profile.DiscordUsername != null ?
                "@" + profile.DiscordUsername.TrimStart('@') : profile.DiscordId == null ? "Account details pending" : "";
            discordName.Visible = discordName.Text.Length > 0;
            discordId.Text = profile == null || profile.DiscordId == null ? "" : "ID  " + profile.DiscordId;
            discordId.Visible = discordId.Text.Length > 0;
        }

        private async Task PairAsync()
        {
            if (sync == null || accountBusy || String.IsNullOrWhiteSpace(playerId)) return;
            string pairingString = PairingDialog.Prompt(this, sync.KeepSyncedRecordings);
            if (String.IsNullOrWhiteSpace(pairingString) || exiting) return;
            accountBusy = true;
            UpdateButtons();
            syncStatus.Text = "Pairing with Norm…";
            try
            {
                await sync.PairAsync(pairingString, playerId);
                await ConfigureAsync(null);
                if (configuredPath == null || workerStop == null) await RestartCollectorAsync();
            }
            catch (Exception)
            {
                if (!exiting) MessageBox.Show(this, "Pairing failed. Check the relay address and request a fresh code in Discord.", Text);
            }
            finally { accountBusy = false; if (!exiting) UpdateButtons(); }
        }

        private async Task OpenServerAnalyticsAsync()
        {
            if (sync == null || openingAnalytics || exiting) return;
            openingAnalytics = true;
            UpdateButtons();
            try
            {
                var link = await sync.OpenAnalyticsAsync();
                if (!exiting) Process.Start(new ProcessStartInfo(link.AbsoluteUri) { UseShellExecute = true });
            }
            catch (Exception)
            {
                if (!exiting) MessageBox.Show(this, "Could not open server analytics. Try /rl analytics in Discord.", Text);
            }
            finally { openingAnalytics = false; if (!exiting) UpdateButtons(); }
        }

        private async Task DisconnectAsync()
        {
            if (sync == null || accountBusy) return;
            accountBusy = true;
            UpdateButtons();
            syncStatus.Text = "Disconnecting…";
            try { await sync.UnpairAsync(); }
            catch (Exception)
            {
                if (!exiting) MessageBox.Show(this, "Could not finish disconnecting. You can also revoke the pairing in Discord.", Text);
            }
            finally { accountBusy = false; if (!exiting) UpdateButtons(); }
        }

        private int StopCollector()
        {
            int session = Interlocked.Increment(ref generation);
            if (workerStop != null) workerStop.Cancel();
            if (replaySaveScheduler != null)
                lock (viewLock) replaySaveScheduler.Observe(null, null);
            return session;
        }

        private async Task RestartCollectorAsync()
        {
            if (exiting || changingOwner || setupWizard != null) return;
            int session = StopCollector();
            await worker;
            if (exiting || session != generation) return;
            if (workerStop != null) workerStop.Dispose();
            if (configuredPath == null && CurrentLauncher != GameLauncher.Unknown)
            {
                workerStop = null;
                activeCollector = null;
                lock (viewLock)
                {
                    pendingStatus = "Choose the " + CurrentLauncher + " game config to start recording.";
                    pendingRoster = new RosterPlayer[0];
                }
                RefreshView();
                return;
            }
            workerStop = new CancellationTokenSource();
            var token = workerStop.Token;
            int activePort = port;
            string activePlayer = playerId;
            lock (viewLock)
            {
                pendingStatus = "Connecting to Rocket League…";
                pendingRoster = new RosterPlayer[0];
            }
            RefreshView();
            worker = Task.Run(async () =>
            {
                try
                {
                    var collector = new Collector(captureDirectory, text => SetStatus(session, text));
                    activeCollector = collector;
                    if (!String.IsNullOrWhiteSpace(activePlayer)) collector.PlayerId = activePlayer;
                    if (replaySaveScheduler != null && !String.IsNullOrEmpty(activePlayer))
                    {
                        collector.ReplayMatchSeen += (player, game) => {
                            lock (viewLock)
                                if (session == Volatile.Read(ref generation) && !token.IsCancellationRequested)
                                    replaySaveScheduler.RecordMatchSeen(player, game);
                        };
                        collector.ReplaySaveWindow += (player, game) => {
                            lock (viewLock)
                                if (session == Volatile.Read(ref generation) && !token.IsCancellationRequested)
                                    replaySaveScheduler.Observe(player, game);
                        };
                    }
                    if (sync != null && !String.IsNullOrEmpty(activePlayer))
                    {
                        collector.SeriesScopes = sync.ActiveSeriesScopes;
                        collector.ContextGeneration = player => player == sync.PairedPlayerId ? sync.ContextGeneration(sync.ReplayPairingId) : 0;
                        collector.ContextFrame = (id,row,player,stamp) => {
                            try { sync.QueueContextFrame(id,row,player,stamp); }
                            catch (Exception) { SetStatus(session,"Match context could not be queued."); }
                        };
                        collector.SeriesFrame = (id, seq, record, owner) => {
                            try { sync.QueueSeriesFrame(id,seq,record,owner); }
                            catch (Exception) { SetStatus(session,"The series recording could not be queued."); }
                        };
                        collector.RecordWritten += (capture, seq, json) =>
                        {
                            try { sync.RecordWritten(capture, seq, json); }
                            catch (Exception) { SetStatus(session, "Capture saved locally. Private sync could not queue it."); }
                        };
                    }
                    collector.RosterChanged += entries =>
                    {
                        lock (viewLock)
                            if (session == Volatile.Read(ref generation)) pendingRoster = entries ?? new RosterPlayer[0];
                    };
                    await collector.RunAsync(activePort, token).ConfigureAwait(false);
                }
                catch (Exception ex)
                {
                    if (!token.IsCancellationRequested) SetStatus(session, "Listener stopped: " + ex.Message);
                }
            });
        }

        private void SetStatus(int session, string value)
        {
            lock (viewLock)
                if (session == Volatile.Read(ref generation)) pendingStatus = value;
        }

        private void RefreshView()
        {
            string text;
            RosterPlayer[] updated;
            lock (viewLock)
            {
                text = pendingStatus;
                pendingStatus = null;
                updated = pendingRoster;
                if (!players.DroppedDown) pendingRoster = null;
            }
            if (text != null) captureStatusText = text;
            RefreshCaptureStatus();
            if (updated != null && !players.DroppedDown)
            {
                roster = updated;
                if (roster.Length > 0) restartNotice.Visible = false;
                PopulatePlayers();
            }
            UpdateButtons();
        }

        private void PopulatePlayers()
        {
            var previous = players.SelectedItem as PlayerChoice;
            string keep = previous == null ? playerId : previous.Id;
            players.BeginUpdate();
            try
            {
                players.Items.Clear();
                foreach (var player in roster)
                {
                    if (player == null || String.IsNullOrWhiteSpace(player.Id)) continue;
                    int index = players.Items.Add(new PlayerChoice(player.Id, player.Name));
                    if (MatchCapture.SamePlayer(keep, player.Id)) players.SelectedIndex = index;
                }
            }
            finally { players.EndUpdate(); }
            UpdateOwner();
        }

        private sealed class PlayerChoice
        {
            public readonly string Id;
            private readonly string name;
            public PlayerChoice(string id, string name) { Id = id; this.name = name; }
            public override string ToString() { return String.IsNullOrWhiteSpace(name) ? Id : name + " (" + Id + ")"; }
        }

        private void OpenCaptureFolder()
        {
            try
            {
                Directory.CreateDirectory(captureDirectory);
                Process.Start(new ProcessStartInfo(captureDirectory) { UseShellExecute = true });
            }
            catch (Exception ex) { ShowProblem("Could not open the capture folder", ex); }
        }

        private void ShowProblem(string message, Exception ex)
        {
            if (exiting) return;
            if (resumeInTray)
            {
                syncStatus.Text = message + ". " + ex.Message;
                return;
            }
            MessageBox.Show(this, message + Environment.NewLine + ex.Message, Text, MessageBoxButtons.OK, MessageBoxIcon.Warning);
        }
    }
}
