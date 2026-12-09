using System;
using System.Drawing;
using System.Windows.Forms;

namespace NormCompanion
{
    internal static class PairingDialog
    {
        internal static string RecordingNotice(bool keepRecordings)
        {
            return (keepRecordings
                ? "After Norm saves a full recording, the companion keeps its copy on this PC."
                : "After Norm saves a full recording, the companion removes its copy from this PC.") +
                " You can change this in More options.";
        }

        internal static string Prompt(Form owner, bool keepRecordings)
        {
            using (var titleFont = new Font(owner.Font.FontFamily, 18F, FontStyle.Bold))
            using (var dialog = new Form
            {
                Text = owner.Text, Icon = owner.Icon, Font = owner.Font,
                AutoScaleMode = AutoScaleMode.Font, AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink,
                FormBorderStyle = FormBorderStyle.FixedDialog, StartPosition = FormStartPosition.CenterParent,
                BackColor = CompanionStyle.Canvas, ForeColor = CompanionStyle.Ink,
                ShowInTaskbar = false, MinimizeBox = false, MaximizeBox = false
            })
            {
                var layout = new TableLayoutPanel
                {
                    AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Dock = DockStyle.Fill,
                    ColumnCount = 1, RowCount = 5, Padding = new Padding(24)
                };
                layout.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 340));
                for (int row = 0; row < layout.RowCount; row++)
                    layout.RowStyles.Add(new RowStyle(SizeType.AutoSize));

                var title = new Label
                {
                    Text = "Pair with Norm", Font = titleFont, AutoSize = true,
                    Margin = new Padding(0, 0, 0, 6)
                };
                var hint = new Label
                {
                    Text = "Paste the code from Norm’s private Discord reply. Anyone in that server can ask about your stats and play style. " +
                        RecordingNotice(keepRecordings),
                    ForeColor = CompanionStyle.Muted, AutoSize = true, Dock = DockStyle.Fill,
                    Margin = new Padding(0, 0, 0, 18), UseMnemonic = false
                };
                var label = new Label
                {
                    Text = "Private pairing code", AutoSize = true, Margin = new Padding(0, 0, 0, 6)
                };
                var input = new TextBox
                {
                    AccessibleName = label.Text, TabIndex = 0, UseSystemPasswordChar = true, MaxLength = 4096,
                    BackColor = SystemInformation.HighContrast ? SystemColors.Window : CompanionStyle.Surface,
                    ForeColor = SystemInformation.HighContrast ? SystemColors.WindowText : CompanionStyle.Ink,
                    BorderStyle = BorderStyle.FixedSingle, Dock = DockStyle.Fill, Margin = Padding.Empty
                };
                var buttons = new FlowLayoutPanel
                {
                    Anchor = AnchorStyles.Right, AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink,
                    WrapContents = false, Margin = new Padding(0, 20, 0, 0), TabIndex = 1
                };
                var pair = new CompanionButton { Text = "Pair", DialogResult = DialogResult.OK, TabIndex = 0 };
                var cancel = new CompanionButton { Text = "Cancel", DialogResult = DialogResult.Cancel, TabIndex = 1 };
                CompanionStyle.StyleButton(pair, true);
                CompanionStyle.StyleButton(cancel, false);
                pair.Margin = new Padding(0, 0, 8, 0);
                cancel.Margin = Padding.Empty;
                buttons.Controls.AddRange(new Control[] { pair, cancel });
                layout.Controls.Add(title, 0, 0);
                layout.Controls.Add(hint, 0, 1);
                layout.Controls.Add(label, 0, 2);
                layout.Controls.Add(input, 0, 3);
                layout.Controls.Add(buttons, 0, 4);
                dialog.Controls.Add(layout);
                dialog.AcceptButton = pair;
                dialog.CancelButton = cancel;
                dialog.ActiveControl = input;
                string code = dialog.ShowDialog(owner) == DialogResult.OK ? input.Text.Trim() : null;
                input.Clear();
                return code;
            }
        }
    }
}
