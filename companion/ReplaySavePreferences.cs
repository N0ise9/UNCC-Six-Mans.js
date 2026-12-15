using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.RegularExpressions;
using System.Windows.Forms;

namespace NormCompanion
{
    internal sealed class ReplaySavePreferences
    {
        internal sealed class Settings
        {
            internal string Player, Device;
            internal bool Enabled;
            internal Keys Override, Detected;
        }

        private static readonly Regex PcBinding = new Regex(@"^\s*([+\-.!]?)PCBindings\s*=",RegexOptions.IgnoreCase);
        private static readonly Regex ReplayAction = new Regex(@"\bAction\s*=\s*""AutoSaveReplay""",RegexOptions.IgnoreCase);
        private static readonly Regex KeyName = new Regex(@"\bKey\s*=\s*""([^""]*)""",RegexOptions.IgnoreCase);
        private readonly object gate = new object();
        private readonly Func<string> owner, pairing;
        private readonly string root;
        private readonly string[] gameFolders;
        private readonly TimeSpan inputInterval;
        private sealed class InputBinding
        {
            public DateTime Modified;
            public long Length;
            public Keys Key;
        }
        private readonly Dictionary<string,InputBinding> inputBindings = new Dictionary<string,InputBinding>(StringComparer.OrdinalIgnoreCase);
        private string player, device, settingsFile;
        private bool enabled, loaded;
        private Keys keyOverride, detected;
        private DateTime nextInputCheck;

        internal ReplaySavePreferences(string root,Func<string> owner,Func<string> pairing,string[] gameFolders = null,TimeSpan? inputInterval = null)
        {
            this.root = Path.Combine(root,"replay-save");
            this.owner = owner;
            this.pairing = pairing;
            this.inputInterval = inputInterval ?? TimeSpan.FromSeconds(10);
            this.gameFolders = gameFolders ?? ReplayImporter.DefaultGameFolders();
        }

        internal Settings Current()
        {
            lock (gate)
            {
                Refresh();
                return new Settings { Player=player, Device=device, Enabled=enabled, Override=keyOverride, Detected=detected };
            }
        }

        internal Keys ActiveSaveKey(string expectedPlayer,string expectedDevice)
        {
            lock (gate)
            {
                Refresh();
                if (expectedDevice == null || expectedDevice != device || expectedPlayer != player || !loaded || !enabled)
                    return Keys.None;
                return keyOverride == Keys.None ? detected : keyOverride;
            }
        }

        internal void Change(Settings expected,bool watch,Keys key)
        {
            if (key != Keys.None && !ReplaySaveKey.IsSupported(key))
                throw new ArgumentException("Choose a supported keyboard key.");
            lock (gate)
            {
                Refresh();
                if (expected == null || device == null || expected.Player != player || expected.Device != device)
                    throw new InvalidOperationException("The paired account changed. Try again.");
                // A separate file keeps automatic saving independent of replay import and its older preferences.
                ReplayPreferenceFile.Write(settingsFile,(watch ? "on" : "off") + "\n" + ((int)key).ToString(CultureInfo.InvariantCulture));
                enabled = watch;
                keyOverride = key;
                loaded = true;
            }
        }

        private void Refresh()
        {
            string currentDevice = pairing(), currentPlayer = owner();
            if (String.IsNullOrEmpty(currentDevice) || !ReplayPreferenceFile.Supported(currentPlayer) || currentDevice != pairing())
                currentDevice = currentPlayer = null;
            if (currentPlayer != player || currentDevice != device)
            {
                player = currentPlayer;
                device = currentDevice;
                loaded = enabled = false;
                keyOverride = detected = Keys.None;
                nextInputCheck = DateTime.MinValue;
                inputBindings.Clear();
                settingsFile = device == null ? null : Path.Combine(root,ReplayPreferenceFile.Hash(player+"|"+device)+".txt");
            }
            if (device == null) return;
            if (!loaded)
            {
                try
                {
                    enabled = ReadEnabled(settingsFile, out keyOverride);
                }
                catch (IOException) { return; }
                catch (UnauthorizedAccessException) { return; }
                loaded = true;
            }
            if (DateTime.UtcNow >= nextInputCheck)
            {
                nextInputCheck = DateTime.UtcNow + inputInterval;
                detected = DetectKey(player.StartsWith("Epic|",StringComparison.Ordinal));
            }
        }

        internal static bool ReadEnabled(string path, out Keys key)
        {
            key = Keys.None;
            string saved = ReplayPreferenceFile.ReadOptional(path);
            if (saved == null) return true;
            using (var reader = new StringReader(saved))
            {
                string state = reader.ReadLine();
                int value;
                if ((state != "on" && state != "off") ||
                    !Int32.TryParse(reader.ReadLine(), NumberStyles.None, CultureInfo.InvariantCulture, out value) ||
                    (value != 0 && !ReplaySaveKey.IsSupported((Keys)value)) || reader.ReadLine() != null) return false;
                key = (Keys)value;
                return state == "on";
            }
        }

        private Keys DetectKey(bool epic)
        {
            // Both launchers commonly use Config. Prefer a launcher-specific file if one is present.
            string[] folders = epic ? new[] {"ConfigEpic","Config"} : new[] {"Config"};
            Keys? found = null;
            foreach (string game in gameFolders)
            {
                foreach (string folder in folders)
                {
                    var binding = ReadInputFile(Path.Combine(game,folder,"TAInput.ini"));
                    if (!binding.HasValue) continue;
                    // If two Documents trees disagree, use the player's explicit key choice.
                    if (found.HasValue && found != binding) return Keys.None;
                    found = binding;
                    break;
                }
            }
            return found ?? Keys.Back;
        }

        private Keys? ReadInputFile(string path)
        {
            try
            {
                using (var file = new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.ReadWrite|FileShare.Delete))
                {
                    if (file.Length > 2 * 1024 * 1024) return Keys.None;
                    var modified = File.GetLastWriteTimeUtc(path);
                    InputBinding cached;
                    if (inputBindings.TryGetValue(path,out cached) && cached.Modified == modified && cached.Length == file.Length)
                        return cached.Key;
                    using (var reader = new StreamReader(file,true))
                    {
                        var binding = ReadBinding(reader);
                        inputBindings[path] = new InputBinding { Modified=modified, Length=file.Length, Key=binding };
                        return binding;
                    }
                }
            }
            catch (FileNotFoundException) { inputBindings.Remove(path); return null; }
            catch (DirectoryNotFoundException) { inputBindings.Remove(path); return null; }
            catch (IOException) { return Keys.None; }
            catch (UnauthorizedAccessException) { return Keys.None; }
        }

        internal static Keys ReadBinding(TextReader input)
        {
            var presets = new Dictionary<string,HashSet<string>>(StringComparer.OrdinalIgnoreCase);
            string section = "", line;
            while ((line = input.ReadLine()) != null)
            {
                line = line.Trim();
                if (line.StartsWith("[",StringComparison.Ordinal) && line.EndsWith("]",StringComparison.Ordinal))
                {
                    section = line;
                    continue;
                }
                var binding = PcBinding.Match(line);
                if (!binding.Success) continue;
                string operation = binding.Groups[1].Value;
                if (operation != "!" && !ReplayAction.IsMatch(line)) continue;
                HashSet<string> bindings;
                if (!presets.TryGetValue(section,out bindings))
                    presets.Add(section,bindings = new HashSet<string>(StringComparer.OrdinalIgnoreCase));
                string name = KeyName.Match(line).Groups[1].Value;
                if (operation == "!") bindings.Clear();
                else if (operation == "-") bindings.Remove(name);
                else bindings.Add(name);
            }
            Keys? found = null;
            foreach (var bindings in presets.Values)
            {
                if (bindings.Count == 0) return Keys.None;
                foreach (string name in bindings)
                {
                    var key = ParseGameKey(name);
                    if (key == Keys.None || (found.HasValue && found.Value != key)) return Keys.None;
                    found = key;
                }
            }
            // A file with no usable action or conflicting presets needs the player's actual in-game binding.
            return found ?? Keys.None;
        }

        private static Keys ParseGameKey(string name)
        {
            if (String.Equals(name,"Backspace",StringComparison.OrdinalIgnoreCase)) return Keys.Back;
            string[] digits = { "Zero","One","Two","Three","Four","Five","Six","Seven","Eight","Nine" };
            for (int i = 0; i < digits.Length; i++)
            {
                if (String.Equals(name,digits[i],StringComparison.OrdinalIgnoreCase) || name == i.ToString(CultureInfo.InvariantCulture))
                    return Keys.D0 + i;
                if (String.Equals(name,"NumPad"+digits[i],StringComparison.OrdinalIgnoreCase)) return Keys.NumPad0 + i;
            }
            Keys key = ReplaySaveKey.ParsePunctuation(name);
            if (key != Keys.None) return key;
            return Enum.TryParse<Keys>(name,true,out key) && String.Equals(key.ToString(),name,StringComparison.OrdinalIgnoreCase) &&
                ReplaySaveKey.IsSupported(key) ? key : Keys.None;
        }

        internal static string Label(Keys key)
        {
            if (key == Keys.Back) return "Backspace";
            if (key >= Keys.D0 && key <= Keys.D9) return ((int)key - (int)Keys.D0).ToString(CultureInfo.InvariantCulture);
            return ReplaySaveKey.PunctuationLabel(key) ?? key.ToString();
        }

        internal static IEnumerable<Keys> Choices()
        {
            yield return Keys.None; // Follow the game's current keyboard binding.
            for (int code=1;code<256;code++)
                if (ReplaySaveKey.IsSupported((Keys)code)) yield return (Keys)code;
        }
    }
}
