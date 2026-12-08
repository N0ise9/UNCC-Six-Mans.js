using System;
using System.Drawing;
using System.IO;
using System.Windows.Forms;

namespace NormCompanion
{
    internal static class CompanionStyle
    {
        public static Color Canvas { get { return SystemInformation.HighContrast ? SystemColors.Window : Color.FromArgb(17, 23, 19); } }
        public static Color Surface { get { return SystemInformation.HighContrast ? SystemColors.Window : Color.FromArgb(28, 38, 31); } }
        public static Color Ink { get { return SystemInformation.HighContrast ? SystemColors.WindowText : Color.FromArgb(242, 244, 235); } }
        public static Color Muted { get { return SystemInformation.HighContrast ? SystemColors.WindowText : Color.FromArgb(184, 198, 186); } }
        public static Color Accent { get { return SystemInformation.HighContrast ? SystemColors.Highlight : Color.FromArgb(200, 243, 99); } }
        public static Color Border { get { return SystemInformation.HighContrast ? SystemColors.WindowText : Color.FromArgb(77, 98, 83); } }

        public static void StyleButton(Button button, bool primary)
        {
            button.AutoSize = true;
            button.AutoSizeMode = AutoSizeMode.GrowAndShrink;
            button.Padding = new Padding(9, 3, 9, 3);
            button.FlatStyle = SystemInformation.HighContrast ? FlatStyle.System : FlatStyle.Flat;
            if (SystemInformation.HighContrast) return;
            button.BackColor = primary ? Accent : Surface;
            button.ForeColor = primary ? Canvas : Ink;
            button.FlatAppearance.BorderColor = primary ? Accent : Border;
            button.FlatAppearance.MouseOverBackColor = primary ? Color.FromArgb(220, 252, 148) : Color.FromArgb(49, 65, 54);
            button.FlatAppearance.MouseDownBackColor = primary ? Color.FromArgb(171, 212, 78) : Color.FromArgb(58, 75, 62);
            // WinForms paints disabled flat-button text with a system gray chosen for light surfaces.
            button.Paint += (s, e) => {
                if (button.Enabled || SystemInformation.HighContrast) return;
                var inside = Rectangle.Inflate(button.ClientRectangle, -1, -1);
                using (var fill = new SolidBrush(Surface)) e.Graphics.FillRectangle(fill, inside);
                TextRenderer.DrawText(e.Graphics, button.Text, button.Font, inside, Muted,
                    TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPrefix);
            };
        }
    }

    internal sealed partial class CompanionWindow
    {
        private readonly Font dashboardFont = new Font("Segoe UI", 10);
        private readonly Font titleFont = new Font("Segoe UI", 23, FontStyle.Bold);
        private readonly Font compactTitleFont = new Font("Segoe UI", 17, FontStyle.Bold);
        private readonly Font sectionFont = new Font("Segoe UI", 13, FontStyle.Bold);
        private readonly TableLayoutPanel rosterActions = Column();
        private Bitmap mascot;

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

        private TableLayoutPanel Section(string name)
        {
            var panel = Column();
            panel.BackColor = CompanionStyle.Surface;
            panel.Padding = new Padding(16, 10, 16, 12);
            panel.Margin = new Padding(0, 0, 0, 8);
            var heading = TextLabel(name);
            heading.Font = sectionFont;
            heading.Margin = new Padding(0, 0, 0, 5);
            AddRow(panel, heading);
            return panel;
        }

        private TableLayoutPanel Header()
        {
            var header = Column();
            header.ColumnCount = 2;
            header.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 88));
            header.RowCount = 1;
            header.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            header.BackColor = SystemInformation.HighContrast ? CompanionStyle.Surface : Color.FromArgb(38, 57, 43);
            header.Padding = new Padding(18, 11, 14, 11);
            var text = Column();
            text.Anchor = AnchorStyles.Left | AnchorStyles.Right;
            text.Dock = DockStyle.None;
            var title = TextLabel(Application.ProductName);
            title.Font = titleFont;
            title.Margin = Padding.Empty;
            status.ForeColor = SystemInformation.HighContrast ? CompanionStyle.Ink : CompanionStyle.Accent;
            status.Margin = new Padding(1, 3, 0, 0);
            AddRow(text, title);
            AddRow(text, status);
            header.Controls.Add(text, 0, 0);
            using (Stream stream = typeof(CompanionWindow).Assembly.GetManifestResourceStream("NormCompanion.Mascot.png"))
            using (var original = new Bitmap(stream))
                mascot = new Bitmap(original);
            var portrait = new PictureBox {
                Image = mascot, SizeMode = PictureBoxSizeMode.Zoom, Size = new Size(84, 76),
                Anchor = AnchorStyles.Right, TabStop = false, Margin = Padding.Empty
            };
            header.Controls.Add(portrait, 1, 0);
            header.SizeChanged += (s, e) => {
                bool compact = header.ClientSize.Width < 29 * dashboardFont.Height;
                title.Font = compact ? compactTitleFont : titleFont;
                header.ColumnStyles[1].Width = compact ? 52 : 88;
                portrait.Size = compact ? new Size(50, 50) : new Size(84, 76);
            };
            return header;
        }

        private void BuildDashboard(CheckBox browserLaunch)
        {
            BackColor = CompanionStyle.Canvas;
            ForeColor = CompanionStyle.Ink;
            var viewport = new Panel { Dock = DockStyle.Fill, AutoScroll = true, TabStop = false };
            Controls.Add(viewport);
            var page = Column();
            page.Padding = new Padding(16, 14, 16, 10);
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

            var disclosure = TextLabel("Saves your stats and anonymous match context locally. To exit, choose Close from the tray.");
            disclosure.Name = "captureDisclosure";
            disclosure.ForeColor = CompanionStyle.Muted;
            disclosure.Margin = new Padding(2, 7, 2, 11);
            AddRow(page, disclosure);

            var player = Section("Rocket League player");
            owner.ForeColor = CompanionStyle.Muted;
            owner.Margin = new Padding(0, 0, 0, 5);
            AddRow(player, owner);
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
            AddRow(page, player);

            var discord = Section("Discord sync");
            syncStatus.ForeColor = CompanionStyle.Muted;
            syncStatus.Margin = new Padding(0, 0, 0, 4);
            AddRow(discord, syncStatus);
            browserLaunch.Name = "browserLaunch";
            browserLaunch.ForeColor = CompanionStyle.Ink;
            browserLaunch.Margin = new Padding(0, 3, 0, 2);
            AddRow(discord, browserLaunch);
            SetButton(disconnect, "Disconnect", async (s, e) => await DisconnectAsync());
            disconnect.Anchor = AnchorStyles.Left;
            disconnect.Visible = false;
            AddRow(discord, disconnect);
            AddRow(page, discord);

            var folder = new Button();
            SetButton(folder, "Open capture folder", (s, e) => OpenCaptureFolder(), true);
            var options = AdvancedOptions();
            var more = new Button { Name = "moreOptions" };
            bool expanded = false;
            SetButton(more, "More options", (s, e) => {
                expanded = !expanded;
                options.Visible = expanded;
                more.Text = expanded ? "Fewer options" : "More options";
                if (expanded) viewport.ScrollControlIntoView(options);
            });
            AddRow(page, Actions(folder, more));
            AddRow(page, options);
        }

        private TableLayoutPanel AdvancedOptions()
        {
            var options = Column();
            options.Name = "advancedOptions";
            options.Padding = new Padding(0, 8, 0, 0);
            options.Visible = false;
            var game = Section("Game settings");
            config.ForeColor = CompanionStyle.Muted;
            config.Margin = new Padding(0, 0, 0, 5);
            AddRow(game, config);
            SetButton(chooseConfig, "Choose Rocket League config…", ChooseConfig);
            StyleList(captureRate, "Rocket League capture rate");
            captureRate.Width = 76;
            captureRate.Items.AddRange(new object[] { "120 Hz", "60 Hz" });
            captureRate.SelectedIndex = 0;
            captureRate.Enabled = false;
            captureRate.SelectionChangeCommitted += async (s, e) =>
                await ConfigureAsync(configuredPath, captureRate.SelectedIndex == 1 ? 60 : 120);
            var rateLabel = new Label { Text = "Capture rate", AutoSize = true, Anchor = AnchorStyles.Left };
            AddRow(game, Actions(rateLabel, captureRate, chooseConfig));
            AddRow(options, game);
            var manual = Section("Manual player setup");
            var refresh = new Button();
            SetButton(refresh, "Refresh roster", (s, e) => { RefreshView(); PopulatePlayers(); });
            SetButton(forgetPlayer, "Reset player", async (s, e) => await ChangeOwnerAsync(null));
            SetButton(pair, "Pair with Norm…", async (s, e) => await PairAsync());
            AddRow(manual, Actions(refresh, forgetPlayer, pair));
            AddRow(options, manual);
            return options;
        }

        private static void StyleList(ComboBox list, string name)
        {
            list.AccessibleName = name;
            list.DropDownStyle = ComboBoxStyle.DropDownList;
            if (SystemInformation.HighContrast) return;
            list.FlatStyle = FlatStyle.Flat;
            list.BackColor = CompanionStyle.Canvas;
            list.ForeColor = CompanionStyle.Ink;
            list.DrawMode = DrawMode.OwnerDrawFixed;
            list.ItemHeight = list.Font.Height + 4;
            list.DrawItem += (s, e) => {
                bool highlighted = (e.State & DrawItemState.Selected) != 0;
                Color background = highlighted ? SystemColors.Highlight : list.BackColor;
                Color foreground = highlighted ? SystemColors.HighlightText : list.ForeColor;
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
            dashboardFont.Dispose();
            titleFont.Dispose();
            compactTitleFont.Dispose();
            sectionFont.Dispose();
        }
    }
}
