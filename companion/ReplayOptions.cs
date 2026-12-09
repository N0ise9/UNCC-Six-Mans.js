using System;
using System.IO;
using System.Windows.Forms;

namespace NormCompanion
{
    internal sealed partial class CompanionWindow
    {
        private readonly CheckBox watchReplays = new CheckBox { Name = "watchReplays", Text = "Import new saved replays", AutoSize = true };
        private readonly CompanionButton importReplays = new CompanionButton { Name = "importReplays" };
        private readonly Label replayStatus = TextLabel("");

        private Control ReplayOptions()
        {
            var section = Section("Saved replays");
            watchReplays.ForeColor = CompanionStyle.Ink;
            watchReplays.Click += (s,e) => {
                if (replays == null) return;
                try { replays.SetEnabled(watchReplays.Checked); }
                catch (Exception ex) { ShowProblem("Could not save your replay preference",ex); }
                RefreshReplayControls();
            };
            AddRow(section,watchReplays);
            SetButton(importReplays,"Choose replay files…",ChooseReplays);
            importReplays.Anchor = AnchorStyles.Left;
            AddRow(section,importReplays);
            replayStatus.ForeColor = CompanionStyle.Muted;
            AddRow(section,replayStatus);
            return section;
        }

        private void RefreshReplayControls()
        {
            if (exiting) return;
            if (replays != null) replays.Refresh();
            bool available = !accountBusy && replays != null && replays.Available;
            watchReplays.Enabled = importReplays.Enabled = available;
            watchReplays.Checked = replays != null && replays.Enabled;
            string text = replays == null ? "Pair with Discord to import a replay." : replays.Status;
            if (replayStatus.Text != text) replayStatus.Text = text;
        }

        private void ChooseReplays(object sender,EventArgs e)
        {
            if (exiting || replays == null || !replays.Available) return;
            using (var dialog = new OpenFileDialog {
                CheckFileExists = true, Filter = "Rocket League replays|*.replay",
                Multiselect = true, RestoreDirectory = true, Title = "Import saved Rocket League replays"
            })
            {
                string folder = ReplayImporter.DefaultFolder();
                if (Directory.Exists(folder)) dialog.InitialDirectory = folder;
                if (dialog.ShowDialog(this) != DialogResult.OK) return;
                try { replays.SelectFiles(dialog.FileNames); }
                catch (Exception ex) { ShowProblem("Could not select these replays",ex); }
                RefreshReplayControls();
            }
        }
    }
}
