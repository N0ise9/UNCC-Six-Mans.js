using System;
using System.Drawing;
using System.IO;
using System.Windows.Forms;

namespace NormCompanion
{
    internal sealed partial class CompanionWindow
    {
        private readonly Font dashboardFont = new Font("Segoe UI", 10);
        private readonly Font titleFont = new Font("Segoe UI Semibold", 15, FontStyle.Regular);
        private readonly Font statusFont = new Font("Segoe UI Semibold", 16, FontStyle.Regular);
        private readonly Font sectionFont = new Font("Segoe UI Semibold", 12, FontStyle.Regular);
        private readonly TableLayoutPanel rosterActions = Column();
        private readonly TableLayoutPanel identities = Column();
        private readonly Label platformLabel = TextLabel("");
        private readonly Label platformName = TextLabel("");
        private readonly Label platformId = TextLabel("");
        private readonly Label discordName = TextLabel("");
        private readonly Label discordId = TextLabel("");
        private readonly ToolTip versionTip = new ToolTip();
        private readonly CheckBox keepRecordings = new CheckBox { Name = "keepRecordings", Text = "Keep recordings after sync", AutoSize = true };
        private Bitmap mascot;

        internal void RefreshThemeControls()
        {
            CompanionControls.ApplyTheme(this);
            CompanionControls.ApplyMenuTheme(menu);
        }

        private static TableLayoutPanel Column()
        {
            var column = new TableLayoutPanel {
                AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Dock = DockStyle.Top,
                ColumnCount = 1, Margin = Padding.Empty, TabStop = false
            };
            column.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            return column;
        }

        private static FlowLayoutPanel Actions(params Control[] controls)
        {
            var row = new FlowLayoutPanel {
                AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Dock = DockStyle.Top,
                Margin = Padding.Empty, WrapContents = true, TabStop = false
            };
            foreach (Control control in controls)
            {
                control.Margin = new Padding(0, 4, 8, 3);
                row.Controls.Add(control);
            }
            return row;
        }

        private void AddIdentity(int row, Label service, Label name, Label id)
        {
            service.Margin = new Padding(0, 1, 14, 0);
            service.Tag = ThemeRole.Muted;
            identities.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            identities.Controls.Add(service, 0, row);
            var details = Column();
            details.Margin = new Padding(0, 0, 0, 3);
            name.Margin = id.Margin = Padding.Empty;
            name.Name = row == 0 ? "platformUsername" : "discordUsername";
            id.Name = row == 0 ? "platformAccountId" : "discordAccountId";
            id.Tag = ThemeRole.Muted;
            AddRow(details, name);
            AddRow(details, id);
            identities.Controls.Add(details, 1, row);
        }

        private TableLayoutPanel Section(string name)
        {
            var panel = Column();
            panel.Tag = ThemeRole.Section;
            panel.Padding = new Padding(16, 10, 16, 12);
            panel.Margin = new Padding(0, 0, 0, 8);
            var heading = TextLabel(name);
            heading.Font = sectionFont;
            heading.Margin = new Padding(0, 0, 0, 5);
            AddRow(panel, heading);
            return panel;
        }

        private static void OptionHelp(TableLayoutPanel section, Control control, string text)
        {
            control.AccessibleDescription = text;
            var detail = TextLabel(text);
            detail.Tag = ThemeRole.Muted;
            detail.Margin = new Padding(control is CheckBox ? 20 : 0, 1, 0, 9);
            AddRow(section, detail);
        }

        private TableLayoutPanel Header()
        {
            var brand = new FlowLayoutPanel {
                Name = "companionBrand", AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink,
                WrapContents = false, Anchor = AnchorStyles.Left, Margin = Padding.Empty
            };
            using (Stream stream = typeof(CompanionWindow).Assembly.GetManifestResourceStream("NormCompanion.Mascot.png"))
            using (var source = new Bitmap(stream)) mascot = new Bitmap(source);
            brand.Controls.Add(new PictureBox {
                Image = mascot, SizeMode = PictureBoxSizeMode.Zoom, Size = new Size(36, 36),
                Anchor = AnchorStyles.Left, TabStop = false, Margin = new Padding(0, 0, 7, 0)
            });
            var title = TextLabel(Application.ProductName);
            title.Name = "companionTitle";
            title.Font = titleFont;
            title.Anchor = AnchorStyles.Left;
            title.Margin = Padding.Empty;
            brand.Controls.Add(title);
            var version = TextLabel(CompanionVersion.Display);
            version.Name = "companionVersion";
            version.Tag = ThemeRole.Muted;
            version.Anchor = AnchorStyles.Left;
            version.Margin = new Padding(6, 0, 0, 0);
            version.AccessibleName = "Version " + CompanionVersion.Display;
            version.AccessibleDescription = CompanionVersion.BuildDetail;
            versionTip.SetToolTip(version, CompanionVersion.BuildDetail);
            brand.Controls.Add(version);

            SetButton(checkForUpdates, "Check for updates", (s, e) => StartUpdateCheck(true));
            checkForUpdates.Padding = new Padding(5, 1, 5, 1);
            var links = Actions(checkForUpdates);
            links.Anchor = AnchorStyles.Right;
            links.WrapContents = false;
            checkForUpdates.Margin = Padding.Empty;
            if (BrowserLaunch.VerifiedRelay() != null)
            {
                var guide = new LinkLabel {
                    Name = "setupGuide", Text = "Setup guide", AutoSize = true, Anchor = AnchorStyles.Left,
                    LinkBehavior = LinkBehavior.HoverUnderline,
                    Margin = new Padding(8, 0, 0, 0), TabStop = true
                };
                guide.LinkClicked += (s, e) => OpenSetupGuide();
                links.Controls.Add(guide);
            }
            var bar = Column();
            bar.ColumnCount = 2;
            bar.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
            bar.Margin = new Padding(0, 0, 0, 14);
            bar.Controls.Add(brand, 0, 0);
            bar.Controls.Add(links, 1, 0);
            // Move both actions below the brand as a unit on narrow windows.
            bar.SizeChanged += (s, e) => {
                bool stack = bar.ClientSize.Width < brand.PreferredSize.Width + links.PreferredSize.Width + 10;
                if (stack == (bar.GetRow(links) == 1)) return;
                bar.SuspendLayout();
                if (!stack) bar.SetColumnSpan(brand, 1);
                bar.SetCellPosition(links, new TableLayoutPanelCellPosition(stack ? 0 : 1, stack ? 1 : 0));
                if (stack) bar.SetColumnSpan(brand, 2);
                links.Anchor = stack ? AnchorStyles.Left : AnchorStyles.Right;
                links.Margin = stack ? new Padding(0, 4, 0, 0) : Padding.Empty;
                bar.ResumeLayout(true);
            };
            return bar;
        }

        private TableLayoutPanel GameCapture()
        {
            var banner = new CaptureBanner {
                AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Dock = DockStyle.Top,
                MinimumSize = new Size(0, 105), Padding = new Padding(20, 15, 16, 16),
                Margin = new Padding(0, 0, 0, 12), ColumnCount = 1, TabStop = false
            };
            banner.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            var caption = TextLabel("Game capture");
            caption.BackColor = Color.Transparent;
            caption.Tag = ThemeRole.Caption;
            caption.Margin = new Padding(0, 0, 0, 3);
            status.BackColor = Color.Transparent;
            status.Font = statusFont;
            status.Margin = Padding.Empty;
            AddRow(banner, caption);
            AddRow(banner, status);
            restartNotice.BackColor = Color.Transparent;
            restartNotice.Visible = false;
            AddRow(banner, restartNotice);
            replayBindingReminder = Section("\u26A0 Replay autosave not verified");
            replayBindingReminder.Name = "replayBindingReminder";
            replayBindingReminder.Tag = ThemeRole.Warning;
            replayBindingReminder.Margin = new Padding(0, 10, 0, 0);
            replayBindingReminder.Padding = new Padding(12, 6, 12, 8);
            AddRow(replayBindingReminder, TextLabel("Autosave is on. Already set your Save Replay key? Play one match and let the Companion save it. This warning clears when it finds that replay."));
            AddRow(replayBindingReminder, TextLabel("Still seeing this? In Rocket League, go to Settings > Controls > View/Change Bindings > Save Replay. Use Backspace if it is free. Make sure the key you bind matches the Companion\u0027s Save Replay key under More options > Saved replays."));
            replayBindingReminder.Visible = false;
            AddRow(banner, replayBindingReminder);
            SetButton(locateConfig, "Choose Rocket League config…", ChooseConfig);
            locateConfig.Anchor = AnchorStyles.Left;
            locateConfig.Visible = false;
            AddRow(banner, locateConfig);
            return banner;
        }

        private void BuildDashboard(CheckBox browserLaunch)
        {
            var viewport = dashboard;
            Controls.Add(viewport);
            var page = Column();
            page.Padding = new Padding(18, 14, 18, 12);
            // A scrollbar can wrap labels again before WinForms finishes measuring its scroll range.
            bool layoutPending = false;
            EventHandler syncPageHeight = (s, e) => {
                if (layoutPending || !viewport.IsHandleCreated || viewport.IsDisposed || viewport.Disposing) return;
                layoutPending = true;
                viewport.BeginInvoke(new Action(() => {
                    layoutPending = false;
                    if (viewport.IsDisposed || viewport.AutoScrollMinSize.Height == page.Height) return;
                    viewport.AutoScrollMinSize = new Size(0, page.Height);
                    viewport.PerformLayout();
                }));
            };
            viewport.HandleCreated += syncPageHeight;
            page.SizeChanged += syncPageHeight;
            viewport.Controls.Add(page);
            AddRow(page, Header());
            AddRow(page, GameCapture());

            var disclosure = TextLabel("Walkthroughs name players who sync to your server. Other cars stay anonymous. Exit with Close in the tray.");
            disclosure.Name = "captureDisclosure";
            disclosure.Tag = ThemeRole.Muted;
            disclosure.Margin = new Padding(2, 7, 2, 11);


            var player = Section("Rocket League player");
            owner.Tag = ThemeRole.Muted;
            owner.Margin = new Padding(0, 0, 0, 5);
            AddRow(player, owner);
            identities.Name = "accountDetails";
            identities.ColumnCount = 2;
            identities.ColumnStyles.Clear();
            identities.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
            identities.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            AddIdentity(0, platformLabel, platformName, platformId);
            AddIdentity(1, TextLabel("Discord"), discordName, discordId);
            AddRow(player, identities);
            StyleList(players, "Live player roster");
            players.Dock = DockStyle.Top;
            players.SelectedIndexChanged += (s, e) => UpdateButtons();
            SetButton(usePlayer, "Use selected player", async (s, e) => {
                var selected = players.SelectedItem as PlayerChoice;
                if (selected != null) await ChangeOwnerAsync(selected.Id);
            });
            rosterActions.ColumnCount = 2;
            rosterActions.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
            players.Anchor = AnchorStyles.Left | AnchorStyles.Right;
            players.Dock = DockStyle.None;
            players.Margin = new Padding(0, 0, 8, 0);
            usePlayer.Margin = Padding.Empty;
            rosterActions.Controls.Add(players, 0, 0);
            rosterActions.Controls.Add(usePlayer, 1, 0);
            rosterActions.Visible = false;
            AddRow(player, rosterActions);
            var accounts = new ThemeCard {
                ColumnCount = 1, AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Dock = DockStyle.Top,
                Margin = new Padding(0, 0, 0, 8), Padding = new Padding(16, 5, 16, 5)
            };
            accounts.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            player.Margin = Padding.Empty;
            player.Padding = new Padding(0, 8, 0, 8);
            AddRow(accounts, player);
            AddRow(accounts, new Panel {
                Height = 1, Dock = DockStyle.Top, Tag = ThemeRole.Divider, Margin = Padding.Empty
            });

            var discord = Section("Discord Sync with Norm");
            syncStatus.Tag = ThemeRole.Muted;
            syncStatus.Margin = new Padding(0, 0, 0, 4);
            AddRow(discord, syncStatus);
            SetButton(disconnect, "Disconnect", async (s, e) => await DisconnectAsync());
            SetButton(analytics, "Open server analytics", async (s, e) => await OpenServerAnalyticsAsync(), true);
            analytics.Visible = false;
            disconnect.Anchor = AnchorStyles.Left;
            disconnect.Visible = false;
            AddRow(discord, Actions(analytics, disconnect));
            discord.Margin = Padding.Empty;
            discord.Padding = new Padding(0, 8, 0, 8);
            AddRow(accounts, discord);
            AddRow(page, accounts);

            var options = AdvancedOptions(browserLaunch);
            var more = new CompanionButton { Name = "moreOptions" };
            bool expanded = false;
            SetButton(more, "More options", (s, e) => {
                expanded = !expanded;
                options.Visible = expanded;
                more.Text = expanded ? "Fewer options" : "More options";
                if (expanded) viewport.ScrollControlIntoView(options.GetControlFromPosition(0, 0));
            });
            openSavedReplayOptions = () => {
                if (!expanded) more.PerformClick();
                var savedReplays = options.Controls.Find("savedReplayOptions", true);
                if (savedReplays.Length != 0) viewport.ScrollControlIntoView(savedReplays[0]);
            };
            AddRow(page, Actions(more));
            AddRow(page, options);
            AddRow(page, disclosure);
        }

        private TableLayoutPanel AdvancedOptions(CheckBox browserLaunch)
        {
            var options = Column();
            options.Name = "advancedOptions";
            options.Padding = new Padding(0, 8, 0, 0);
            options.Visible = false;
            var app = Section("Companion settings");
            var startup = new CheckBox {
                Name = "startWithWindows", Text = "Start with Windows", AutoSize = true, Checked = StartsWithWindows
            };
            startup.Click += (s, e) => {
                try { SetStartsWithWindows(startup.Checked); }
                catch (Exception ex)
                {
                    startup.Checked = StartsWithWindows;
                    ShowProblem("Could not change Windows startup", ex);
                }
            };
            AddRow(app, startup);
            OptionHelp(app, startup, "On by default. Opens in the system tray when you sign in to Windows. Double-click the tray icon to open the window.");
            browserLaunch.Name = "browserLaunch";
            AddRow(app, browserLaunch);
            OptionHelp(app, browserLaunch, "On by default. Norm’s pairing links can open the companion from your browser.");
            AddRow(options, app);

            var recordings = Section("Local recordings");
            AddRow(recordings, keepRecordings);
            keepRecordings.Click += (s, e) => {
                try { sync.KeepSyncedRecordings = keepRecordings.Checked; }
                catch (Exception ex)
                {
                    InitializeRetentionOption();
                    ShowProblem("Could not change recording storage", ex);
                }
            };
            OptionHelp(recordings, keepRecordings, "Off by default. The companion removes its local recording after Norm confirms sync. Turn this on to keep a copy in your capture folder.");
            var folder = new CompanionButton { Name = "openCaptureFolder" };
            SetButton(folder, "Open capture folder", (s, e) => OpenCaptureFolder());
            folder.Anchor = AnchorStyles.Left;
            AddRow(recordings, folder);
            OptionHelp(recordings, folder, "Open File Explorer to view, copy or remove the companion’s match recordings. Rocket League keeps its own replay files in the game’s replay folder.");
            AddRow(options, recordings);

            var game = Section("Game settings");
            config.Tag = ThemeRole.Muted;
            config.Margin = new Padding(0, 0, 0, 5);
            AddRow(game, config);
            SetButton(chooseConfig, "Choose Rocket League config…", ChooseConfig);
            StyleList(captureRate, "Rocket League capture rate");
            captureRate.Width = 76;
            captureRate.FormattingEnabled = true;
            captureRate.FormatString = "0' Hz'";
            foreach (int hz in RocketLeagueSettings.CaptureRates) captureRate.Items.Add(hz);
            captureRate.SelectedItem = configuredRate;
            captureRate.Enabled = false;
            captureRate.SelectionChangeCommitted += async (s, e) =>
                await ConfigureAsync(configuredPath, (int)captureRate.SelectedItem);
            var rateLabel = new Label { Text = "Capture rate", AutoSize = true, Anchor = AnchorStyles.Left };
            AddRow(game, Actions(rateLabel, captureRate));
            OptionHelp(game, captureRate, "The default is " + RocketLeagueSettings.DefaultCaptureRate + " Hz. Higher rates request more frequent game samples and can produce larger recordings.");
            chooseConfig.Anchor = AnchorStyles.Left;
            AddRow(game, chooseConfig);
            OptionHelp(game, chooseConfig, "By default the companion looks for the config for your game launcher. Choose it yourself if Rocket League is installed somewhere else.");
            AddRow(options, game);
            AddRow(options, ReplayOptions());
            var manual = Section("Manual player setup");
            var refresh = new CompanionButton();
            SetButton(refresh, "Refresh roster", (s, e) => { RefreshView(); PopulatePlayers(); });
            SetButton(forgetPlayer, "Reset player", async (s, e) => await ChangeOwnerAsync(null));
            SetButton(pair, "Pair with Norm…", async (s, e) => await PairAsync());
            AddRow(manual, Actions(refresh, forgetPlayer, pair));
            OptionHelp(manual, pair, "Refresh the in-game roster to choose a player. Reset player clears your selection and disconnects Discord sync. To pair manually, enter a private code from /rl pair.");
            AddRow(options, manual);
            return options;
        }

        private void InitializeRetentionOption()
        {
            keepRecordings.Enabled = sync != null;
            keepRecordings.Checked = sync != null && sync.KeepSyncedRecordings;
        }

        private static void StyleList(ComboBox list, string name)
        {
            list.AccessibleName = name;
            list.DropDownStyle = ComboBoxStyle.DropDownList;
            list.DrawMode = DrawMode.OwnerDrawFixed;
            list.ItemHeight = list.Font.Height + 4;
            list.DrawItem += (s, e) => {
                bool highlighted = list.Enabled && (e.State & DrawItemState.Selected) != 0;
                Color background = highlighted ? SystemColors.Highlight : list.BackColor;
                Color foreground = !list.Enabled ? CompanionStyle.DisabledInk :
                    highlighted ? SystemColors.HighlightText : list.ForeColor;
                using (var fill = new SolidBrush(background)) e.Graphics.FillRectangle(fill, e.Bounds);
                string item = e.Index >= 0 ? list.GetItemText(list.Items[e.Index]) : "Choose your player";
                TextRenderer.DrawText(e.Graphics, item, list.Font, e.Bounds, foreground,
                    TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPrefix);
                e.DrawFocusRectangle();
            };
        }

        private void DisposeDashboardResources()
        {
            if (mascot != null) mascot.Dispose();
            versionTip.Dispose();
            dashboardFont.Dispose();
            titleFont.Dispose();
            statusFont.Dispose();
            sectionFont.Dispose();
        }
    }
}
