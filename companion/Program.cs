using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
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
            if (!BrowserLaunch.Accepts(args)) return;
            string handoff = args.Length == 1 ? BrowserLaunch.VerifiedHandoff(args[0]) : null;
            bool firstInstance;
            using (var open = new EventWaitHandle(false, EventResetMode.AutoReset, @"Local\NormCompanion.Open"))
            using (var instance = new Mutex(true, @"Local\NormCompanion.Instance", out firstInstance))
            {
                if (!firstInstance)
                {
                    open.Set();
                    if (handoff != null && !VerifyLaunchPipe.Forward(VerifyLaunchPipe.Name, handoff))
                        MessageBox.Show("Close the running companion from its tray menu, open the current download, then click the link again.",
                            "Norm Companion App");
                    return;
                }
                try
                {
                    Application.EnableVisualStyles();
                    Application.SetCompatibleTextRenderingDefault(false);
                    string dataRoot = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Norm Companion");
                    using (var window = new CompanionWindow(dataRoot))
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
                                if (handoff != null) window.Shown += (s, e) => window.OpenVerification(handoff);
                                Application.Run(window);
                            }
                        }
                        finally { wait.Unregister(null); }
                    }
                }
                finally { instance.ReleaseMutex(); }
            }
        }
    }

    internal sealed class CompanionWindow : Form
    {
        private const int DefaultPort = 49124;
        private readonly string settingsDirectory;
        private readonly string captureDirectory;
        private readonly string ownerPath;
        private readonly Icon appIcon;
        private readonly NotifyIcon tray;
        private readonly ContextMenuStrip menu = new ContextMenuStrip();
        private readonly System.Windows.Forms.Timer displayTimer = new System.Windows.Forms.Timer();
        private readonly Label status = TextLabel("Starting listener…");
        private readonly Label config = TextLabel("Looking for Rocket League settings…");
        private readonly Label owner = TextLabel("");
        private readonly ComboBox players = new ComboBox();
        private readonly ComboBox captureRate = new ComboBox();
        private readonly Button chooseConfig = new Button();
        private readonly Button usePlayer = new Button();
        private readonly Button forgetPlayer = new Button();
        private readonly Button pair = new Button();
        private readonly Button disconnect = new Button();
        private readonly Label syncStatus = TextLabel("");
        private readonly PrivateSync sync;

        private readonly object viewLock = new object();
        private string pendingStatus;
        private RosterPlayer[] pendingRoster;
        private RosterPlayer[] roster = new RosterPlayer[0];
        private int generation;
        private int port = DefaultPort;
        private int configuredRate = 120;
        private string configuredPath;
        private string playerId;
        private CancellationTokenSource workerStop;
        private Task worker = Task.FromResult(0);
        private Task configWork = Task.FromResult(0);
        private bool exiting;
        private bool canClose;
        private bool changingOwner;
        private bool accountBusy;
        private bool resourcesDisposed;

        internal CompanionWindow(string dataRoot, string initialConfigPath = null)
        {
            Text = Application.ProductName;
            AutoScaleMode = AutoScaleMode.Font;
            Font = SystemFonts.MessageBoxFont;
            StartPosition = FormStartPosition.CenterScreen;
            ClientSize = new Size(560, 535);
            MinimumSize = SizeFromClientSize(new Size(435, 395));
            settingsDirectory = dataRoot;
            captureDirectory = Path.Combine(settingsDirectory, "captures");
            ownerPath = Path.Combine(settingsDirectory, "player-id.txt");
            appIcon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            Icon = appIcon;
            menu.Items.Add("Open", null, (s, e) => OpenWindow());
            menu.Items.Add("Close", null, async (s, e) => await ExitAsync());
            tray = new NotifyIcon { Text = Text, Icon = appIcon, ContextMenuStrip = menu, Visible = true };
            tray.DoubleClick += (s, e) => OpenWindow();

            var layout = new TableLayoutPanel
            {
                Dock = DockStyle.Fill, ColumnCount = 1, AutoScroll = true, Padding = new Padding(16)
            };
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            Controls.Add(layout);
            AddRow(layout, TextLabel("While running, " + Text + " saves your selected player’s stats and anonymous match context on this PC. Pair with Norm to also sync future matches privately. Closing or minimizing this window keeps it in the tray. Choose Close from the tray menu to stop."));
            AddRow(layout, status);
            AddRow(layout, config);
            SetButton(chooseConfig, "Choose Rocket League config…", ChooseConfig);
            var settingsButtons = new FlowLayoutPanel { AutoSize = true, Dock = DockStyle.Top, WrapContents = true };
            var rateLabel = new Label { Text = "Capture rate", AutoSize = true, Margin = new Padding(6, 8, 0, 0) };
            captureRate.AccessibleName = "Rocket League capture rate";
            captureRate.DropDownStyle = ComboBoxStyle.DropDownList;
            captureRate.Items.AddRange(new object[] { "120 Hz", "60 Hz" });
            captureRate.Width = 78;
            captureRate.SelectedIndex = 0;
            captureRate.Enabled = false;
            captureRate.SelectionChangeCommitted += async (s, e) =>
                await ConfigureAsync(configuredPath, captureRate.SelectedIndex == 1 ? 60 : 120);
            settingsButtons.Controls.AddRange(new Control[] { chooseConfig, rateLabel, captureRate });
            AddRow(layout, settingsButtons);
            AddRow(layout, TextLabel("Your Rocket League player"));
            AddRow(layout, TextLabel("Use /rl verify in Discord to select your linked player automatically. For local recording or manual pairing, choose yourself from the live roster."));
            players.DropDownStyle = ComboBoxStyle.DropDownList;
            players.Dock = DockStyle.Top;
            players.SelectedIndexChanged += (s, e) => UpdateButtons();
            AddRow(layout, players);
            var buttons = new FlowLayoutPanel { AutoSize = true, Dock = DockStyle.Top, WrapContents = true };
            SetButton(usePlayer, "Use selected player", async (s, e) =>
            {
                var selected = players.SelectedItem as PlayerChoice;
                if (selected != null) await ChangeOwnerAsync(selected.Id);
            });
            var refresh = new Button();
            SetButton(refresh, "Refresh roster", (s, e) => { RefreshView(); PopulatePlayers(); });
            SetButton(forgetPlayer, "Reset player", async (s, e) => await ChangeOwnerAsync(null));
            buttons.Controls.AddRange(new Control[] { usePlayer, refresh, forgetPlayer });
            AddRow(layout, buttons);
            AddRow(layout, owner);
            AddRow(layout, syncStatus);
            var syncButtons = new FlowLayoutPanel { AutoSize = true, Dock = DockStyle.Top, WrapContents = true };
            SetButton(pair, "Pair with Norm…", async (s, e) => await PairAsync());
            SetButton(disconnect, "Disconnect", async (s, e) => await DisconnectAsync());
            syncButtons.Controls.AddRange(new Control[] { pair, disconnect });
            AddRow(layout, syncButtons);
            var folder = new Button();
            SetButton(folder, "Open capture folder", (s, e) => OpenCaptureFolder());
            AddRow(layout, folder);
            var browserLaunch = new CheckBox { Text = "Allow browser links to open this app", AutoSize = true };
            try
            {
                using (var classes = Registry.CurrentUser.OpenSubKey(@"Software\Classes", true))
                    browserLaunch.Checked = BrowserLaunch.RestoreEnabled(classes, Application.ExecutablePath);
            }
            catch (System.Security.SecurityException) { browserLaunch.Enabled = false; }
            catch (UnauthorizedAccessException) { browserLaunch.Enabled = false; }
            browserLaunch.Click += (s, e) =>
            {
                try
                {
                    using (var classes = Registry.CurrentUser.CreateSubKey(@"Software\Classes"))
                        BrowserLaunch.SetEnabled(classes, Application.ExecutablePath, browserLaunch.Checked);
                }
                catch (Exception ex)
                {
                    browserLaunch.Checked = !browserLaunch.Checked;
                    ShowProblem("Could not update browser launch settings", ex);
                }
            };
            AddRow(layout, browserLaunch);

            try { if (File.Exists(ownerPath)) playerId = File.ReadAllText(ownerPath).Trim(); }
            catch (Exception ex) { ShowProblem("Could not read your saved player", ex); }
            try
            {
                sync = new PrivateSync(settingsDirectory, playerId);
                playerId = sync.PairedPlayerId ?? playerId;
            }
            catch (Exception) { syncStatus.Text = "Private sync unavailable. Captures stay on this device."; }
            UpdateOwner();
            displayTimer.Interval = 400;
            displayTimer.Tick += (s, e) => RefreshView();
            VisibleChanged += (s, e) => { displayTimer.Enabled = Visible && !exiting; if (Visible) RefreshView(); };
            Shown += async (s, e) =>
            {
                await ConfigureAsync(initialConfigPath);
                await RestartCollectorAsync();
            };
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

        private static void SetButton(Button button, string text, EventHandler onClick)
        {
            button.AutoSize = true;
            button.Text = text;
            button.Click += onClick;
        }

        internal void OpenWindow()
        {
            if (exiting || IsDisposed) return;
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
            Interlocked.Increment(ref generation);
            displayTimer.Stop();
            tray.Visible = false;
            if (workerStop != null) workerStop.Cancel();
        }

        private async Task ExitAsync()
        {
            if (exiting) return;
            BeginExit();
            await DrainWorkAsync();
            canClose = true;
            Close();
        }

        private async Task DrainWorkAsync()
        {
            await worker.ConfigureAwait(false);
            // Finish any active INI discovery or atomic update before letting Windows close the process.
            try { await configWork.ConfigureAwait(false); }
            catch (Exception) { /* ConfigureAsync handles configuration errors. */ }
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing && !resourcesDisposed)
            {
                resourcesDisposed = true;
                if (sync != null) sync.Dispose();
                displayTimer.Dispose();
                tray.Dispose();
                menu.Dispose();
                if (workerStop != null) workerStop.Dispose();
                appIcon.Dispose();
            }
            base.Dispose(disposing);
        }

        private async void ChooseConfig(object sender, EventArgs args)
        {
            using (var picker = new OpenFileDialog
            {
                Title = "Select Rocket League stats config",
                Filter = "Rocket League stats config|TAStatsAPI.ini;DefaultStatsAPI.ini",
                CheckFileExists = true, RestoreDirectory = true
            })
            {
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

        private async Task ConfigureAsync(string selectedPath, int? requestedRate = null)
        {
            if (exiting) return;
            chooseConfig.Enabled = false;
            captureRate.Enabled = false;
            try
            {
                string path = selectedPath;
                if (path == null)
                {
                    var discovery = Task.Run(() => RocketLeagueSettings.FindConfig());
                    configWork = discovery;
                    path = await discovery;
                }
                if (exiting) return;
                if (String.IsNullOrEmpty(path))
                {
                    config.Text = "Config not found. Listening on port " + port + ".";
                    return;
                }
                var enable = Task.Run(() => RocketLeagueSettings.Configure(path, requestedRate));
                configWork = enable;
                var settings = await enable;
                if (exiting) return;
                int enabledPort = settings.WebPort;
                if (enabledPort < 1 || enabledPort > 65535) throw new InvalidDataException("Invalid port number.");
                configuredPath = path;
                configuredRate = settings.SamplesPerSecond;
                config.Text = Path.GetFileName(path) + " requests " + settings.SamplesPerSecond + " Hz on port " + enabledPort + "." +
                    (settings.Changed ? " Launch or restart Rocket League to apply the change." : "");
                if (port != enabledPort)
                {
                    port = enabledPort;
                    if (workerStop != null) await RestartCollectorAsync();
                }
            }
            catch (Exception ex)
            {
                if (!exiting) config.Text = "Listening on port " + port + ". Config error: " + ex.Message;
            }
            finally
            {
                if (!exiting)
                {
                    chooseConfig.Enabled = true;
                    captureRate.SelectedIndex = configuredRate == 60 ? 1 : 0;
                    captureRate.Enabled = configuredPath != null;
                }
            }
        }

        private async Task ChangeOwnerAsync(string newId)
        {
            if (exiting || accountBusy || String.Equals(newId, playerId, StringComparison.Ordinal)) return;
            changingOwner = true;
            accountBusy = true;
            UpdateButtons();
            try
            {
                Interlocked.Increment(ref generation);
                if (workerStop != null) workerStop.Cancel();
                Task unpaired = sync == null ? Task.FromResult(0) : sync.UnpairAsync();
                await Task.WhenAll(worker, unpaired);
                if (exiting) return;
                SaveSelection(newId);
                if (sync != null) sync.SetOwner(newId);
                playerId = newId;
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
            Directory.CreateDirectory(settingsDirectory);
            string temp = Path.Combine(settingsDirectory, Guid.NewGuid().ToString("N") + ".tmp");
            try
            {
                File.WriteAllText(temp, id, new UTF8Encoding(false));
                if (File.Exists(ownerPath)) File.Replace(temp, ownerPath, null);
                else File.Move(temp, ownerPath);
            }
            finally { if (File.Exists(temp)) File.Delete(temp); }
        }

        internal async void OpenVerification(string handoff)
        {
            if (exiting || IsDisposed) return;
            OpenWindow();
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
                    relay.Authority + " when this account appears in a match?", Text, MessageBoxButtons.YesNo,
                    MessageBoxIcon.Question, MessageBoxDefaultButton.Button2) != DialogResult.Yes) return;
                // The previous listener must finish before new device credentials can accept any records.
                changingOwner = true;
                restart = true;
                Interlocked.Increment(ref generation);
                if (workerStop != null) workerStop.Cancel();
                await worker;
                if (exiting) return;
                await sync.RedeemVerifiedAsync(relay, handoff, confirmed);
                playerId = confirmed.PlayerId;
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
                if (!exiting) UpdateOwner();
            }
            if (restart && !exiting) await RestartCollectorAsync();
        }

        private void UpdateOwner()
        {
            owner.Text = String.IsNullOrEmpty(playerId) ? "Saved player: none" : "Saved player: " + playerId;
            UpdateButtons();
        }

        private void UpdateButtons()
        {
            var selected = players.SelectedItem as PlayerChoice;
            usePlayer.Enabled = !accountBusy && selected != null && !MatchCapture.SamePlayer(playerId, selected.Id);
            forgetPlayer.Enabled = !accountBusy && !String.IsNullOrEmpty(playerId);
            bool paired = sync != null && !String.IsNullOrEmpty(playerId) && sync.PairedPlayerId == playerId;
            pair.Enabled = !accountBusy && sync != null && !String.IsNullOrEmpty(playerId) && !paired;
            disconnect.Enabled = !accountBusy && paired;
            if (sync != null && !accountBusy)
            {
                string description = sync.StatusMessage;
                if (String.IsNullOrEmpty(description))
                    description = paired ? "Private sync: paired with Norm." : "Private sync: unpaired. Captures stay on this device.";
                if (syncStatus.Text != description) syncStatus.Text = description;
            }
        }

        private async Task PairAsync()
        {
            if (sync == null || accountBusy || String.IsNullOrWhiteSpace(playerId)) return;
            using (var dialog = new Form
            {
                Text = Text, Icon = appIcon, FormBorderStyle = FormBorderStyle.FixedDialog,
                StartPosition = FormStartPosition.CenterParent, ShowInTaskbar = false, MinimizeBox = false,
                MaximizeBox = false, ClientSize = new Size(415, 119), Font = Font, AutoScaleMode = AutoScaleMode.Font
            })
            {
                var label = TextLabel("Paste the private pairing string from Discord’s /rl pair command.");
                label.Location = new Point(10, 10);
                label.Dock = DockStyle.None;
                var code = new TextBox { Location = new Point(10, 36), Width = 394, UseSystemPasswordChar = true, MaxLength = 4096 };
                var ok = new Button { Text = "Pair", Location = new Point(246, 79), DialogResult = DialogResult.OK };
                var cancel = new Button { Text = "Cancel", Location = new Point(328, 79), DialogResult = DialogResult.Cancel };
                dialog.Controls.AddRange(new Control[] { label, code, ok, cancel });
                dialog.AcceptButton = ok;
                dialog.CancelButton = cancel;
                dialog.ActiveControl = code;
                if (dialog.ShowDialog(this) != DialogResult.OK || String.IsNullOrWhiteSpace(code.Text) || exiting) return;
                string pairingString = code.Text.Trim();
                code.Clear();
                accountBusy = true;
                UpdateButtons();
                syncStatus.Text = "Pairing with Norm…";
                try { await sync.PairAsync(pairingString, playerId); }
                catch (Exception)
                {
                    if (!exiting) MessageBox.Show(this, "Pairing failed. Check the relay address and request a fresh code in Discord.", Text);
                }
                finally { accountBusy = false; if (!exiting) UpdateButtons(); }
            }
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

        private async Task RestartCollectorAsync()
        {
            if (exiting || changingOwner) return;
            int session = Interlocked.Increment(ref generation);
            if (workerStop != null) workerStop.Cancel();
            await worker;
            if (exiting || session != generation) return;
            if (workerStop != null) workerStop.Dispose();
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
                    if (!String.IsNullOrWhiteSpace(activePlayer)) collector.PlayerId = activePlayer;
                    if (sync != null && !String.IsNullOrEmpty(activePlayer))
                        collector.RecordWritten += (capture, seq, json) =>
                        {
                            try { sync.RecordWritten(capture, seq, json); }
                            catch (Exception) { SetStatus(session, "Capture saved locally. Private sync could not queue it."); }
                        };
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
            if (text != null && status.Text != text) status.Text = text;
            if (updated != null && !players.DroppedDown)
            {
                roster = updated;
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
            UpdateButtons();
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
            if (!exiting) MessageBox.Show(this, message + Environment.NewLine + ex.Message, Text, MessageBoxButtons.OK, MessageBoxIcon.Warning);
        }
    }
}
