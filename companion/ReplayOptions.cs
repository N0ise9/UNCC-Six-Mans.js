using System;
using System.Windows.Forms;

namespace NormCompanion
{
    internal sealed partial class CompanionWindow
    {
        private readonly CheckBox watchReplays = new CheckBox { Name = "watchReplays", Text = "Import new saved replays", AutoSize = true };
        private readonly CheckBox saveReplays = new CheckBox { Name = "saveReplays", Text = "Automatically mark matches to save", AutoSize = true };
        private readonly CheckBox matchContext = new CheckBox { Name = "matchContext", Text = "Include other cars in match analysis", AutoSize = true };
        private readonly ComboBox replayKey = new ComboBox { Name = "replayKey", Width = 155 };
        private readonly Label activeReplayKey = TextLabel("");
        private readonly CompanionButton changeReplayKey = new CompanionButton { Name = "changeReplayKey" };
        private readonly CompanionButton confirmReplayKey = new CompanionButton { Name = "confirmReplayKey" };
        private readonly CompanionButton cancelReplayKey = new CompanionButton { Name = "cancelReplayKey" };
        private FlowLayoutPanel replayKeyEditor;
        private ReplaySavePreferences.Settings editingReplayKey;
        internal const string ReplayBindingHelp = "1. In Rocket League, open Settings > Controls > View/Change Bindings.\r\n" +
            "2. Select Save Replay and press Backspace if it is free, even if you play on controller.\r\n" +
            "3. If you use a different key, select it in the Companion under More options > Saved replays.";
        private TableLayoutPanel replayBindingReminder;
        private readonly Label saveStatus = TextLabel("");
        private ReplaySavePreferences.Settings shownSaveSettings;
        private readonly CompanionButton importReplays = new CompanionButton { Name = "importReplays" };
        private readonly Label replayStatus = TextLabel("");

        private Control ReplayOptions()
        {
            var section = Section("Saved replays");
            section.Name = "savedReplayOptions";
            saveReplays.Click += (s,e) => {
                CloseReplayKeyEditor();
                if (shownSaveSettings != null) ChangeSaveSettings(shownSaveSettings, saveReplays.Checked, shownSaveSettings.Override);
            };
            StyleList(replayKey,"In-game Save Replay keyboard binding");
            replayKey.FormattingEnabled = true;
            replayKey.Format += (s,e) => {
                var key = (Keys)e.ListItem;
                e.Value = key == Keys.None ? "Use game binding" : ReplaySavePreferences.Label(key);
            };
            foreach (Keys key in ReplaySavePreferences.Choices()) replayKey.Items.Add(key);
            SetButton(changeReplayKey, "Change", (s,e) => BeginReplayKeyEdit());
            changeReplayKey.AccessibleName = "Change Save Replay key";
            SetButton(confirmReplayKey, "Confirm", (s,e) => ConfirmReplayKeyEdit(), true);
            confirmReplayKey.AccessibleName = "Confirm Save Replay key";
            SetButton(cancelReplayKey, "Cancel", (s,e) => CloseReplayKeyEditor());
            cancelReplayKey.AccessibleName = "Cancel Save Replay key change";
            activeReplayKey.Name = "activeReplayKey";
            activeReplayKey.Dock = DockStyle.None;
            activeReplayKey.Anchor = AnchorStyles.Left;
            replayKeyEditor = Actions(replayKey, confirmReplayKey, cancelReplayKey);
            replayKeyEditor.Visible = false;
            section.VisibleChanged += (s,e) => { if (!section.Visible) CloseReplayKeyEditor(false); };
            AddRow(section,saveReplays);
            OptionHelp(section, saveReplays, "On by default when paired. The companion sends your Save Replay shortcut once per match while Rocket League is in focus.");
            AddRow(section,Actions(activeReplayKey, changeReplayKey));
            AddRow(section,replayKeyEditor);
            OptionHelp(section, replayKey, "Use game binding is the default, but does not guarantee that a key is assigned in Rocket League. Choose your actual Save Replay key here if needed.");
            saveStatus.Tag = ThemeRole.Muted;
            saveStatus.MaximumSize = new System.Drawing.Size(350,0);
            AddRow(section,saveStatus);
            watchReplays.Click += (s,e) => {
                if (replays == null) return;
                string binding = sync.ReplayPairingId;
                if (!watchReplays.Checked) sync.PauseContext(binding);
                try { replays.SetEnabled(watchReplays.Checked); }
                catch (Exception ex) { ShowProblem("Could not save your replay preference",ex); }
                finally { sync.RefreshContextPreferences(binding); }
                RefreshReplayControls();
            };
            AddRow(section,watchReplays);
            OptionHelp(section, watchReplays, "On by default when paired. Import newly saved Rocket League replays to add positioning and other details to your server stats.");
            matchContext.Click += (s,e) => {
                if (sync == null || !matchContext.Enabled) return;
                try { sync.SetContextChoice(sync.ReplayPairingId, matchContext.Checked); }
                catch (Exception ex) { ShowProblem("Could not save your match analysis setting", ex); }
                RefreshReplayControls();
            };
            AddRow(section,matchContext);
            OptionHelp(section, matchContext, "Include other cars’ positions and stats. Players synced to this server can be named and coached. Other cars stay anonymous. Requires automatic replay saving and importing.");
            SetButton(importReplays,"Choose replay files…",ChooseReplays);
            importReplays.Anchor = AnchorStyles.Left;
            AddRow(section,importReplays);
            OptionHelp(section, importReplays, "Choose individual replay files to import, including older matches.");
            replayStatus.Tag = ThemeRole.Muted;
            replayStatus.MaximumSize = new System.Drawing.Size(350,0);
            AddRow(section,replayStatus);
            return section;
        }

        private void BeginReplayKeyEdit()
        {
            if (!changeReplayKey.Enabled || editingReplayKey != null) return;
            editingReplayKey = shownSaveSettings;
            replayKey.SelectedItem = editingReplayKey.Override;
            RefreshReplayControls();
            replayKey.Focus();
        }

        private void CloseReplayKeyEditor(bool returnFocus = true)
        {
            if (editingReplayKey == null) return;
            editingReplayKey = null;
            replayKey.DroppedDown = false;
            replayKeyEditor.Visible = false;
            changeReplayKey.Enabled = !accountBusy && shownSaveSettings != null &&
                shownSaveSettings.Enabled && shownSaveSettings.Device != null;
            if (returnFocus) changeReplayKey.Focus();
        }

        private void ConfirmReplayKeyEdit()
        {
            var draft = editingReplayKey;
            var current = replaySavePreferences == null ? null : replaySavePreferences.Current();
            if (!CanApplyReplayKey(draft, current) || !(replayKey.SelectedItem is Keys)) return;
            Keys selected = (Keys)replayKey.SelectedItem;
            CloseReplayKeyEditor();
            ChangeSaveSettings(current, true, selected);
        }

        private bool CanApplyReplayKey(ReplaySavePreferences.Settings draft, ReplaySavePreferences.Settings current)
        {
            return !accountBusy && draft != null && current != null && current.Enabled && current.Device != null &&
                draft.Device == current.Device && draft.Player == current.Player && draft.Override == current.Override;
        }

        private void ChangeSaveSettings(ReplaySavePreferences.Settings expected, bool enabled, Keys key)
        {
            if (replaySavePreferences == null || expected == null || expected.Device == null || accountBusy) return;
            string binding = expected.Device;
            if (!enabled) sync.PauseContext(binding);
            try { replaySavePreferences.Change(expected,enabled,key); }
            catch (Exception ex) { ShowProblem("Could not save the replay key setting",ex); }
            finally { sync.RefreshContextPreferences(binding); }
            RefreshReplayControls();
        }

        private void RefreshReplayControls()
        {
            if (exiting) return;
            if (replays != null) replays.Refresh();
            bool available = !accountBusy && replays != null && replays.Available;
            var settings = replaySavePreferences == null ? null : replaySavePreferences.Current();
            shownSaveSettings = settings;
            if (editingReplayKey != null && !CanApplyReplayKey(editingReplayKey, settings))
                CloseReplayKeyEditor(false);
            bool saveAvailable = !accountBusy && shownSaveSettings != null && shownSaveSettings.Device != null;
            bool saving = shownSaveSettings != null && shownSaveSettings.Enabled;
            saveReplays.Checked = saving;
            saveReplays.Enabled = saveAvailable;
            bool editing = editingReplayKey != null;
            replayKey.Enabled = confirmReplayKey.Enabled = cancelReplayKey.Enabled = editing;
            replayKeyEditor.Visible = editing;
            changeReplayKey.Enabled = saveAvailable && saving && !editing;
            Keys chosen = shownSaveSettings == null ? Keys.None : shownSaveSettings.Override;
            string activeText = "Active Save Replay key: " +
                (chosen == Keys.None ? "Use game binding" : ReplaySavePreferences.Label(chosen));
            if (activeReplayKey.Text != activeText) activeReplayKey.Text = activeText;
            Keys effective = chosen != Keys.None ? chosen : shownSaveSettings == null ? Keys.None : shownSaveSettings.Detected;
            saveStatus.Visible = saveAvailable && saving;
            replayBindingReminder.Visible = saveAvailable && saving &&
                (replaySaveScheduler == null || !replaySaveScheduler.BindingVerified(shownSaveSettings.Device, effective));
            string saveText = effective == Keys.None ? "Choose the keyboard key bound to Save Replay in Rocket League." :
                "Holds " + ReplaySavePreferences.Label(effective) + " while Rocket League is in focus.";
            if (effective != Keys.None && saveAvailable && saving && replaySaveScheduler != null)
            {
                var last = replaySaveScheduler.LastStatus(shownSaveSettings.Device);
                if (last != null)
                {
                    string time = last.AtUtc.ToLocalTime().ToString("g");
                    if (last.Stage == ReplaySaveScheduler.SaveStage.Queued)
                        saveText += " Matching replay queued for upload at " + time + ".";
                    else if (last.Stage == ReplaySaveScheduler.SaveStage.Sent)
                    {
                        saveText += " Shortcut sent at " + time + ". This does not confirm the game accepted it. Check your in-game Save Replay binding if no new replay appears.";
                        // Only a derived match ID can be recognized again in a saved replay.
                        saveText += last.Game[14] == '8' ? " Waiting for the replay file. After the match, you can save it from Profile → Match History." :
                            " This recording has no match ID for checking the saved file.";
                    }
                    else if (last.Stage == ReplaySaveScheduler.SaveStage.Seen)
                        saveText += " Match detected at " + time + ". No eligible window for the save shortcut has been recorded.";
                    else
                    {
                        string reason;
                        switch (last.Stage)
                        {
                            case ReplaySaveScheduler.SaveStage.NoGameWindow: reason = "Rocket League was not the foreground game window."; break;
                            case ReplaySaveScheduler.SaveStage.InputBusy: reason = "The game window or keyboard was busy."; break;
                            case ReplaySaveScheduler.SaveStage.Interrupted: reason = "The active play window or keyboard hold was interrupted."; break;
                            case ReplaySaveScheduler.SaveStage.InputRejected: reason = "Windows did not accept the full shortcut."; break;
                            case ReplaySaveScheduler.SaveStage.StorageUnavailable: reason = "The companion could not write its local shortcut record."; break;
                            case ReplaySaveScheduler.SaveStage.PriorAttempt: reason = "A previous shortcut attempt was recorded for this match."; break;
                            default: reason = "No completed shortcut hold was recorded."; break;
                        }
                        saveText += " " + reason + " Status recorded at " + time + ".";
                    }
                }
            }
            if (saveStatus.Text != saveText) saveStatus.Text = saveText;
            watchReplays.Enabled = importReplays.Enabled = available;
            watchReplays.Checked = replays != null && replays.Enabled;
            matchContext.Enabled = available && saveAvailable && saving && watchReplays.Checked;
            matchContext.Checked = matchContext.Enabled && sync.ContextEnabled(shownSaveSettings.Device);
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
                bool epic = shownSaveSettings != null && (shownSaveSettings.Player ?? "").StartsWith("Epic|",StringComparison.Ordinal);
                string folder = replays.BrowseFolder(epic);
                if (folder != null) dialog.InitialDirectory = folder;
                if (dialog.ShowDialog(this) != DialogResult.OK) return;
                try { replays.SelectFiles(dialog.FileNames); }
                catch (Exception ex) { ShowProblem("Could not select these replays",ex); }
                RefreshReplayControls();
            }
        }
    }
}
