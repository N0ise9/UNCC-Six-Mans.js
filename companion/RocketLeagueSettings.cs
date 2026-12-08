using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security;
using System.Text;
using System.Text.RegularExpressions;
using System.Web.Script.Serialization;
using Microsoft.Win32;

namespace NormCompanion
{
    public sealed class ExporterSettings
    {
        public int WebPort { get; private set; }
        public int SamplesPerSecond { get; private set; }
        public bool Changed { get; private set; }

        internal ExporterSettings(int port, int rate, bool changed)
        {
            WebPort = port;
            SamplesPerSecond = rate;
            Changed = changed;
        }
    }

    public static class RocketLeagueSettings
    {
        internal const int DefaultCaptureRate = 120;
        internal static readonly ReadOnlyCollection<int> CaptureRates =
            Array.AsReadOnly(new[] { DefaultCaptureRate, 90, 60, 45, 30 });

        const string Section = "TAGame.MatchStatsExporter_TA";
        const string UserFile = "TAStatsAPI.ini";
        const string DefaultFile = "DefaultStatsAPI.ini";
        static readonly Regex Header = new Regex(@"^[ \t]*\[([^\]\r\n]+)\][ \t]*(?:[;#].*)?$");
        static readonly Regex Setting = new Regex(
            @"^[ \t]*(?<key>PacketSendRate|WebPort|Port)[ \t]*=[ \t]*(?<value>[^;#]*?)[ \t]*(?:[;#].*)?$",
            RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

        public static string FindConfig()
        {
            string programs = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
            string programs86 = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86);
            string manifests = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData),
                @"Epic\EpicGamesLauncher\Data\Manifests");
            var installs = new List<string>();
            if (Directory.Exists(manifests))
            {
                try
                {
                    foreach (string file in Directory.GetFiles(manifests, "*.item"))
                    {
                        var item = ReadEpicManifest(file);
                        if (item != null) installs.Add(item);
                    }
                }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
            installs.Add(Path.Combine(programs, @"Epic Games\rocketleague"));
            installs.Add(Path.Combine(programs86, @"Epic Games\rocketleague"));

            var steam = new HashSet<string>(StringComparer.OrdinalIgnoreCase) {
                Path.Combine(programs86, "Steam"), Path.Combine(programs, "Steam")
            };
            try
            {
                var registered = Registry.GetValue(@"HKEY_CURRENT_USER\Software\Valve\Steam", "SteamPath", null) as string;
                if (!String.IsNullOrWhiteSpace(registered)) steam.Add(registered);
            }
            catch (SecurityException) { }
            catch (UnauthorizedAccessException) { }
            foreach (string root in steam.ToArray())
            {
                string libraries = ReadLauncherFile(Path.Combine(root, @"steamapps\libraryfolders.vdf"));
                foreach (Match entry in Regex.Matches(libraries, "(?im)^\\s*\"(?:path|[0-9]+)\"\\s+\"([^\"\\r\\n]+)\""))
                {
                    string library = entry.Groups[1].Value.Replace(@"\\", @"\");
                    if (Path.IsPathRooted(library)) steam.Add(library);
                }
            }
            foreach (string library in steam)
            {
                string apps = Path.Combine(library, "steamapps");
                string manifest = ReadLauncherFile(Path.Combine(apps, "appmanifest_252950.acf"));
                Match dir = Regex.Match(manifest, "(?im)^\\s*\"installdir\"\\s+\"([^\"\\r\\n]+)\"");
                installs.Add(Path.Combine(apps, "common", dir.Success ? dir.Groups[1].Value : "rocketleague"));
            }
            foreach (string install in installs)
            {
                foreach (string name in new[] { UserFile, DefaultFile })
                {
                    string candidate = Path.Combine(install, "TAGame", "Config", name);
                    if (File.Exists(candidate)) return candidate;
                }
            }
            return null;
        }

        static string ReadLauncherFile(string path)
        {
            try { return File.ReadAllText(path); }
            catch (IOException) { return ""; }
            catch (UnauthorizedAccessException) { return ""; }
        }

        static string ReadEpicManifest(string path)
        {
            try
            {
                var item = new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(ReadLauncherFile(path));
                object exe, name, root;
                if (item == null || !item.TryGetValue("InstallLocation", out root) ||
                    !(root is string) || !Path.IsPathRooted((string)root)) return null;
                bool gameName = item.TryGetValue("DisplayName", out name) && name is string &&
                    String.Equals(((string)name).Trim().TrimEnd('\u00ae'), "Rocket League", StringComparison.OrdinalIgnoreCase);
                bool gameExe = item.TryGetValue("LaunchExecutable", out exe) && exe is string &&
                    String.Equals(Path.GetFileName((string)exe), "RocketLeague.exe", StringComparison.OrdinalIgnoreCase);
                if (gameName || gameExe)
                    return (string)root;
            }
            catch (ArgumentException) { }
            catch (InvalidOperationException) { }
            return null;
        }

        public static int Enable(string configPath)
        {
            return Configure(configPath).WebPort;
        }

        public static ExporterSettings Configure(string configPath, int? requestedRate = null)
        {
            if (requestedRate.HasValue && !CaptureRates.Contains(requestedRate.Value))
                throw new ArgumentOutOfRangeException("requestedRate", "Choose a supported capture rate.");
            var file = new FileInfo(configPath);
            var folder = file.Directory;
            if (folder == null || folder.Parent == null ||
                !String.Equals(folder.Name, "Config", StringComparison.OrdinalIgnoreCase) ||
                !String.Equals(folder.Parent.Name, "TAGame", StringComparison.OrdinalIgnoreCase) ||
                !(String.Equals(file.Name, UserFile, StringComparison.OrdinalIgnoreCase) ||
                  String.Equals(file.Name, DefaultFile, StringComparison.OrdinalIgnoreCase)))
                throw new ArgumentException("Select TAStatsAPI.ini or DefaultStatsAPI.ini in Rocket League's TAGame\\Config folder.");
            if (String.Equals(file.Name, DefaultFile, StringComparison.OrdinalIgnoreCase) &&
                File.Exists(Path.Combine(folder.FullName, UserFile)))
                throw new IOException("Select TAStatsAPI.ini in the same folder. Rocket League uses it in preference to DefaultStatsAPI.ini.");

            byte[] bytes = File.ReadAllBytes(file.FullName);
            // For unmarked single-byte or UTF-8 files a byte-preserving encoding keeps all existing text identical.
            Encoding encoding = Encoding.GetEncoding(28591);
            if (bytes.Length >= 4 && bytes[1] == 0 && bytes[3] == 0) encoding = new UnicodeEncoding(false, false);
            else if (bytes.Length >= 4 && bytes[0] == 0 && bytes[2] == 0) encoding = new UnicodeEncoding(true, false);
            string original;
            using (var reader = new StreamReader(new MemoryStream(bytes), encoding, true))
            {
                original = reader.ReadToEnd();
                encoding = reader.CurrentEncoding;
            }
            var lines = Regex.Matches(original, @"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+\z")
                .Cast<Match>().Select(m => m.Value).ToList();
            var keys = new Dictionary<string, List<int>>(StringComparer.OrdinalIgnoreCase);
            bool inside = false;
            int insertAt = -1;
            for (int i = 0; i < lines.Count; i++)
            {
                string line = lines[i].TrimEnd('\r', '\n');
                Match header = Header.Match(line);
                if (header.Success)
                {
                    inside = String.Equals(header.Groups[1].Value.Trim(), Section, StringComparison.OrdinalIgnoreCase);
                }
                if (!inside) continue;
                insertAt = i + 1;
                Match setting = Setting.Match(line);
                if (!setting.Success) continue;
                string key = setting.Groups["key"].Value;
                if (!keys.ContainsKey(key)) keys[key] = new List<int>();
                keys[key].Add(i);
            }

            int tcpPort, webPort;
            if (!Int32.TryParse(LastValue(keys, lines, "Port"), out tcpPort)) tcpPort = 49123;
            string webText = LastValue(keys, lines, "WebPort");
            if (!Int32.TryParse(webText, out webPort) ||
                webPort < 1 || webPort > 65535 || webPort == tcpPort)
            {
                webPort = tcpPort == 49124 ? 49125 : 49124;
                webText = webPort.ToString(CultureInfo.InvariantCulture);
            }
            string rateText = LastValue(keys, lines, "PacketSendRate");
            double rate;
            Double.TryParse(rateText, NumberStyles.Float, CultureInfo.InvariantCulture, out rate);
            // Keep the player's supported INI rate when reopening the app.
            int selectedRate = requestedRate ?? CaptureRates.Where(hz => hz == rate).DefaultIfEmpty(DefaultCaptureRate).First();
            if (rate != selectedRate) rateText = selectedRate.ToString(CultureInfo.InvariantCulture);

            var added = new List<string>();
            if (insertAt == -1) { insertAt = lines.Count; added.Add("[" + Section + "]"); }
            SetValue(keys, lines, added, "PacketSendRate", rateText);
            SetValue(keys, lines, added, "WebPort", webText);
            if (added.Count > 0)
            {
                Match separator = Regex.Match(original, @"\r\n|\r|\n");
                string eol = separator.Success ? separator.Value : Environment.NewLine;
                bool preserveFinalBreak = original.Length == 0 || original.EndsWith("\n") || original.EndsWith("\r");
                string block = String.Join(eol, added);
                if (insertAt == lines.Count && lines.Count > 0 && !preserveFinalBreak) block = eol + block;
                if (insertAt < lines.Count || preserveFinalBreak) block += eol;
                lines.Insert(insertAt, block);
            }
            string updated = String.Concat(lines);
            if (updated == original) return new ExporterSettings(webPort, selectedRate, false);

            string temp = Path.Combine(folder.FullName, Guid.NewGuid().ToString("N") + ".tmp");
            string backup = file.FullName + ".norm-backup";
            try
            {
                File.WriteAllText(temp, updated, encoding);
                if (!bytes.SequenceEqual(File.ReadAllBytes(file.FullName)))
                    throw new IOException("The settings changed during setup. Open the settings again.");
                if (!File.Exists(backup)) File.Copy(file.FullName, backup, false);
                File.Replace(temp, file.FullName, null);
            }
            finally { File.Delete(temp); }
            return new ExporterSettings(webPort, selectedRate, true);
        }

        static string LastValue(Dictionary<string, List<int>> keys, List<string> lines, string key)
        {
            List<int> records;
            if (!keys.TryGetValue(key, out records)) return null;
            return Setting.Match(lines[records.Last()].TrimEnd('\r', '\n')).Groups["value"].Value;
        }

        static void SetValue(Dictionary<string, List<int>> keys, List<string> lines, List<string> added,
            string key, string value)
        {
            List<int> records;
            if (!keys.TryGetValue(key, out records)) { added.Add(key + "=" + value); return; }
            foreach (int index in records)
            {
                string line = lines[index];
                Group old = Setting.Match(line.TrimEnd('\r', '\n')).Groups["value"];
                lines[index] = line.Substring(0, old.Index) + value + line.Substring(old.Index + old.Length);
            }
        }
    }
}
