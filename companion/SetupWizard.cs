using System;
using System.Drawing;
using System.Windows.Forms;

namespace NormCompanion
{
    internal sealed class SetupWizard : UserControl
    {
        private enum RecordingChoice { Undecided, Local, Discord }

        private readonly Font titleFont = new Font("Segoe UI Semibold", 19);
        private readonly Font compactTitleFont = new Font("Segoe UI Semibold", 15);
        private readonly Font headingFont = new Font("Segoe UI Semibold", 14);
        private readonly Label progress = Caption("");
        private readonly Label heading = Caption("");
        private readonly Label gameDetail = Caption("");
        private readonly Label finalDetail = Caption("");
        private readonly Label replaySetup = Caption("Set your Save Replay key" + Environment.NewLine + CompanionWindow.ReplayBindingHelp);
        private readonly Label linkDetail = Caption("");
        private readonly Label discordDetail = Caption("");
        private readonly RadioButton local = Choice("wizardLocal", "Record on this PC");
        private readonly RadioButton discord = Choice("wizardDiscord", "Sync with Discord");
        private readonly CompanionButton browse = Button("wizardChooseConfig", "Choose Rocket League config…", true);
        private readonly CompanionButton finishBrowse = Button("wizardFinishChooseConfig", "Choose Rocket League config…", false);
        private readonly CompanionButton enable = Button("wizardEnableLinks", "Allow browser links to open this app", true);
        private readonly CompanionButton later = Button("wizardDeferGame", "Set up the game later", false);
        private readonly CompanionButton back = Button("wizardBack", "Back", false);
        private readonly CompanionButton next = Button("wizardContinue", "Continue", true);
        private readonly CompanionButton done = Button("wizardFinish", "Finish setup", true);
        private readonly TableLayoutPanel gamePage, choicePage, finishPage;
        private readonly Panel viewport;
        private RecordingChoice choice;
        private int step = 1;
        private bool checking = true, configured, paired, linksEnabled, busy, handoffWaiting;
        private bool discordAvailable = true;
        private string gameMessage;

        public bool IsDiscordPairingStep { get { return step == 3 && choice == RecordingChoice.Discord; } }
        public event EventHandler PairingStepOpened;

        internal SetupWizard(Action chooseConfig, Action enableLinks, Action finish, Action openGuide)
        {
            Name = "setupWizard";
            AccessibleName = "First-time setup";
            Dock = DockStyle.Fill;
            viewport = new Panel { Dock = DockStyle.Fill, AutoScroll = true, TabStop = false };
            Controls.Add(viewport);
            var title = Caption("Set up Norm Companion");
            title.Font = titleFont;
            title.BackColor = Color.Transparent;
            title.Margin = Padding.Empty;
            progress.BackColor = Color.Transparent;
            progress.Tag = ThemeRole.Caption;
            progress.Margin = new Padding(0, 0, 0, 3);
            var banner = Stack(new CaptureBanner(), progress, title);
            banner.ColumnCount = 2;
            banner.ColumnStyles[0].Width = 74;
            banner.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 26));
            banner.Padding = new Padding(18, 14, 14, 15);
            banner.MinimumSize = new Size(0, 100);
            banner.Margin = new Padding(0, 0, 0, 12);
            banner.SizeChanged += (s, e) => {
                bool compact = banner.Width < Font.Height * 26;
                title.Font = compact ? compactTitleFont : titleFont;
                banner.MinimumSize = new Size(0, compact ? 78 : 100);
                banner.Padding = compact ? new Padding(14, 8, 10, 8) : new Padding(18, 14, 14, 15);
            };
            heading.Font = headingFont;
            heading.Margin = new Padding(0, 0, 0, 9);

            gamePage = Stack(new TableLayoutPanel(), gameDetail, browse);
            var localDetail = Caption("Keep your match files on this PC.");
            localDetail.Margin = new Padding(23, 0, 0, 12);
            discordDetail.Margin = new Padding(23, 0, 0, 2);
            choicePage = Stack(new TableLayoutPanel(), local, localDetail, discord, discordDetail);
            replaySetup.Name = "wizardReplayBindingHelp";
            finishPage = Stack(new TableLayoutPanel(), finalDetail, replaySetup, finishBrowse, enable, linkDetail);
            foreach (var label in new[] { gameDetail, localDetail, discordDetail, finalDetail, linkDetail })
                label.Tag = ThemeRole.Muted;

            var actions = new FlowLayoutPanel {
                AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Dock = DockStyle.Top,
                WrapContents = true, Margin = new Padding(0, 10, 0, 0), TabStop = false
            };
            actions.Controls.AddRange(new Control[] { back, next, later, done });
            var card = Stack(new ThemeCard(), heading, gamePage, choicePage, finishPage, actions);
            card.Padding = new Padding(18, 15, 18, 13);
            var page = Stack(new TableLayoutPanel(), banner, card);
            if (openGuide != null)
            {
                var guide = new LinkLabel {
                    Name = "wizardGuide", Text = "First-time setup guide", AutoSize = true,
                    Anchor = AnchorStyles.Left, Margin = new Padding(0, 10, 0, 2)
                };
                guide.LinkClicked += (s, e) => openGuide();
                AddRow(page, guide);
            }
            page.Padding = new Padding(21, 17, 21, 12);
            viewport.Controls.Add(page);
            page.SizeChanged += (s, e) => {
                if (viewport.AutoScrollMinSize.Height != page.Height)
                    viewport.AutoScrollMinSize = new Size(0, page.Height);
            };

            browse.Click += (s, e) => chooseConfig();
            finishBrowse.Click += (s, e) => chooseConfig();
            enable.Click += (s, e) => enableLinks();
            local.Click += (s, e) => SelectChoice(RecordingChoice.Local);
            discord.Click += (s, e) => SelectChoice(RecordingChoice.Discord);
            back.Click += (s, e) => GoTo(step - 1);
            later.Click += (s, e) => GoTo(2);
            next.Click += (s, e) => GoTo(step + 1);
            done.Click += (s, e) => finish();
            CompanionControls.ApplyTheme(this);
            Render();
        }

        public void SetGameState(bool isChecking, bool isConfigured, string detail)
        {
            checking = isChecking;
            configured = isConfigured;
            gameMessage = detail;
            Render();
        }

        public void SetPairState(bool browserLinksEnabled, bool isPaired)
        {
            if (linksEnabled == browserLinksEnabled && paired == isPaired) return;
            linksEnabled = browserLinksEnabled;
            paired = isPaired;
            if (paired) choice = RecordingChoice.Discord;
            Render();
        }

        public void SetDiscordAvailable(bool available)
        {
            discordAvailable = available;
            if (!available && !paired && choice == RecordingChoice.Discord)
            {
                choice = RecordingChoice.Undecided;
                if (step == 3) step = 2;
            }
            Render();
        }

        public void SetHandoffWaiting(bool value)
        {
            if (handoffWaiting == value) return;
            handoffWaiting = value;
            Render();
        }

        public void SetBusy(bool value)
        {
            if (busy == value) return;
            busy = value;
            Render();
        }

        private void SelectChoice(RecordingChoice selected)
        {
            choice = selected;
            Render();
        }

        private void GoTo(int number)
        {
            step = number;
            Render();
            viewport.AutoScrollPosition = Point.Empty;
            if (IsDiscordPairingStep && PairingStepOpened != null) PairingStepOpened(this, EventArgs.Empty);
        }

        private void Render()
        {
            progress.Text = "Step " + step + " of 3";
            gamePage.Visible = step == 1;
            choicePage.Visible = step == 2;
            finishPage.Visible = step == 3;
            heading.Text = step == 1 ? "Prepare Rocket League" : step == 2 ? "Choose where to save your stats" :
                IsDiscordPairingStep ? "Connect to Discord" : "Record your first match";

            gameDetail.Text = !String.IsNullOrWhiteSpace(gameMessage) ? gameMessage :
                checking ? "Looking for Rocket League’s stats configuration…" :
                configured ? "Game settings are configured. Finish setup to connect to the game." : "Choose TAStatsAPI.ini or DefaultStatsAPI.ini from your Rocket League installation.";
            if (!checking && !configured && !paired && discordAvailable)
                gameDetail.Text += " To pair first, choose Set up the game later.";
            browse.Visible = !checking && !configured;
            browse.Enabled = !busy;
            local.Checked = choice == RecordingChoice.Local;
            discord.Checked = choice == RecordingChoice.Discord;
            local.Enabled = !busy && !paired;
            discord.Enabled = !busy && (paired || discordAvailable);
            discordDetail.Text = !paired && !discordAvailable ? "For manual pairing, finish local setup and use More options." :
                PairingDialog.SharingNotice + " Local copies are removed after sync by default. You can keep them in More options.";

            bool showGame = choice == RecordingChoice.Local || paired;
            replaySetup.Visible = IsDiscordPairingStep && paired;
            if (showGame)
            {
                string status = paired ? "This PC is paired. " : "";
                if (checking)
                    finalDetail.Text = status + gameDetail.Text;
                else if (!configured)
                    finalDetail.Text = status + (gameMessage ?? "The game feed still needs setup.") +
                        " You can also finish now and choose the config under More options before playing.";
                else
                    finalDetail.Text = status + gameDetail.Text + (paired ?
                        " Play a match with your linked account, then check /rl stats in Discord." :
                        " In your first match, choose yourself from the roster and click Use selected player.");
            }
            else if (handoffWaiting)
                finalDetail.Text = "Check the player ID in the pairing prompt for the Discord link you opened.";
            else if (linksEnabled)
                finalDetail.Text = "On this PC, open the Discord server where you want to sync your stats.\r\n\r\n" +
                    "Steam — Run /rl verify by itself. Leave epic_id empty.\r\n\r\n" +
                    "Epic Games — Run /rl verify with your 32-character Epic Account ID in epic_id.\r\n\r\n" +
                    "Follow the steps in Norm’s private reply.";
            else
                finalDetail.Text = "Browser links are turned off for this copy. Turn them on to open your Discord pairing link.";
            finishBrowse.Visible = showGame && !checking && !configured;
            finishBrowse.Enabled = !busy;
            enable.Visible = IsDiscordPairingStep && !paired && !linksEnabled;
            enable.Enabled = !busy;
            linkDetail.Visible = IsDiscordPairingStep && !paired && linksEnabled;
            linkDetail.Text = "Waiting for pairing…";
            later.Visible = step == 1 && !checking && !configured;
            later.Enabled = !busy;
            back.Visible = step > 1;
            back.Enabled = !busy;
            next.Visible = step == 2 || (step == 1 && (checking || configured));
            next.Enabled = !busy && (step == 1 ? !checking && configured : choice != RecordingChoice.Undecided);
            done.Visible = step == 3;
            done.Enabled = !busy && !checking && showGame;
        }

        private static void AddRow(TableLayoutPanel table, Control child)
        {
            table.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            table.Controls.Add(child, 0, table.RowCount++);
        }

        private static TableLayoutPanel Stack(TableLayoutPanel table, params Control[] contents)
        {
            table.ColumnCount = 1;
            table.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            table.AutoSize = true;
            table.AutoSizeMode = AutoSizeMode.GrowAndShrink;
            table.Dock = DockStyle.Top;
            table.Margin = Padding.Empty;
            table.TabStop = false;
            foreach (var child in contents) AddRow(table, child);
            return table;
        }

        private static Label Caption(string text)
        {
            return new Label { Text = text, AutoSize = true, Dock = DockStyle.Top, UseMnemonic = false, Margin = new Padding(0, 0, 0, 8) };
        }

        private static RadioButton Choice(string name, string text)
        {
            return new ModeOption {
                Name = name, Text = text, AutoSize = true, AutoCheck = false, TabStop = true, Anchor = AnchorStyles.Left,
                Margin = new Padding(0, 2, 0, 2)
            };
        }

        // WinForms sends a synthetic click when a radio gains focus. Tabbing through this choice
        // should let the player read both modes before explicitly selecting one with Space or a click.
        private sealed class ModeOption : RadioButton
        {
            private bool entering;
            protected override void OnEnter(EventArgs e)
            {
                entering = true;
                try { base.OnEnter(e); }
                finally { entering = false; }
            }
            protected override void OnClick(EventArgs e)
            {
                if (!entering) base.OnClick(e);
            }
        }

        private static CompanionButton Button(string name, string text, bool primary)
        {
            var button = new CompanionButton { Name = name, Text = text, Anchor = AnchorStyles.Left, Margin = new Padding(0, 2, 8, 4) };
            CompanionStyle.StyleButton(button, primary);
            return button;
        }

        protected override void Dispose(bool disposing)
        {
            base.Dispose(disposing);
            if (disposing)
            {
                headingFont.Dispose();
                compactTitleFont.Dispose();
                titleFont.Dispose();
            }
        }
    }
}
