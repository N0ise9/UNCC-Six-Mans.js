using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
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
        public bool PortsRepaired { get; private set; }

        internal ExporterSettings(int port, int rate, bool changed, bool portsRepaired = false)
        {
            WebPort = port;
            SamplesPerSecond = rate;
            Changed = changed;
            PortsRepaired = portsRepaired;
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
                string candidate = ResolvePreferredConfig(Path.Combine(install, "TAGame", "Config", DefaultFile));
                if (File.Exists(candidate)) return candidate;
            }
            return null;
        }

        internal static string ResolvePreferredConfig(string configPath)
        {
            if (String.IsNullOrEmpty(configPath)) return configPath;
            string name = Path.GetFileName(configPath);
            if (!String.Equals(name, DefaultFile, StringComparison.OrdinalIgnoreCase) &&
                !String.Equals(name, UserFile, StringComparison.OrdinalIgnoreCase)) return configPath;
            string directory = Path.GetDirectoryName(Path.GetFullPath(configPath));
            foreach (string preferred in new[] { UserFile, DefaultFile })
            {
                string candidate = Path.Combine(directory, preferred);
                if (File.Exists(candidate)) return candidate;
            }
            return configPath;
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
            var game = RocketLeagueFeedDiagnostics.RunningGameStart();
            var diagnostics = RocketLeagueFeedDiagnostics.ReadLatest();
            if (game.HasValue && diagnostics != null && !diagnostics.IsSameLaunch(game.Value)) diagnostics = null;
            return Configure(configPath, requestedRate, diagnostics, game.HasValue);
        }

        internal static ExporterSettings Configure(string configPath, int? requestedRate,
            RocketLeagueFeedDiagnostics diagnostics, bool gameRunning, Func<int, bool> canBind = null)
        {
            if (requestedRate.HasValue && !CaptureRates.Contains(requestedRate.Value))
                throw new ArgumentOutOfRangeException("requestedRate", "Choose a supported capture rate.");
            var file = new FileInfo(ResolvePreferredConfig(configPath));
            var folder = file.Directory;
            if (folder == null || folder.Parent == null ||
                !String.Equals(folder.Name, "Config", StringComparison.OrdinalIgnoreCase) ||
                !String.Equals(folder.Parent.Name, "TAGame", StringComparison.OrdinalIgnoreCase) ||
                !(String.Equals(file.Name, UserFile, StringComparison.OrdinalIgnoreCase) ||
                  String.Equals(file.Name, DefaultFile, StringComparison.OrdinalIgnoreCase)))
                throw new ArgumentException("Select TAStatsAPI.ini or DefaultStatsAPI.ini in Rocket League's TAGame\\Config folder.");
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
            string tcpText = LastValue(keys, lines, "Port");
            bool validTcp = Int32.TryParse(tcpText, out tcpPort) && tcpPort >= 0 && tcpPort <= 65535;
            if (!validTcp) tcpPort = 49123;
            string webText = LastValue(keys, lines, "WebPort");
            bool validWeb = Int32.TryParse(webText, out webPort) && webPort >= 1 && webPort <= 65535;
            if (!validWeb) webPort = 49124;
            int originalTcp = tcpPort, originalWeb = webPort;
            bool failed = diagnostics != null && diagnostics.FailedForConfig(file.FullName, tcpPort, webPort);
            canBind = canBind ?? CanBind;
            // A running game's own listeners are expected to be busy. Only its matching launch log can disqualify them.
            if (tcpPort != 0 && ((failed && diagnostics.TcpBindFailed) || (!gameRunning && !canBind(tcpPort))))
                tcpPort = FindAvailablePort(canBind, originalTcp, originalWeb, 0);
            if (webPort == tcpPort || (failed && diagnostics.WebBindFailed) || (!gameRunning && !canBind(webPort)))
                webPort = FindAvailablePort(canBind, originalTcp, originalWeb, tcpPort);
            if (!validWeb || webPort != originalWeb) webText = webPort.ToString(CultureInfo.InvariantCulture);
            string rateText = LastValue(keys, lines, "PacketSendRate");
            double rate;
            Double.TryParse(rateText, NumberStyles.Float, CultureInfo.InvariantCulture, out rate);
            // Keep the player's supported INI rate when reopening the app.
            int selectedRate = requestedRate ?? CaptureRates.Where(hz => hz == rate).DefaultIfEmpty(DefaultCaptureRate).First();
            if (rate != selectedRate) rateText = selectedRate.ToString(CultureInfo.InvariantCulture);

            var added = new List<string>();
            if (insertAt == -1) { insertAt = lines.Count; added.Add("[" + Section + "]"); }
            if (tcpPort != originalTcp || (!validTcp && tcpText != null))
                SetValue(keys, lines, added, "Port", tcpPort.ToString(CultureInfo.InvariantCulture));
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
            return new ExporterSettings(webPort, selectedRate, true, tcpPort != originalTcp || webPort != originalWeb);
        }

        static bool CanBind(int port)
        {
            using (var socket = new Socket(AddressFamily.InterNetwork, SocketType.Stream, ProtocolType.Tcp))
            {
                socket.ExclusiveAddressUse = true;
                try { socket.Bind(new IPEndPoint(IPAddress.Any, port)); return true; }
                catch (SocketException ex)
                {
                    if (ex.SocketErrorCode == SocketError.AddressAlreadyInUse || ex.SocketErrorCode == SocketError.AccessDenied)
                        return false;
                    throw;
                }
            }
        }

        static int FindAvailablePort(Func<int, bool> canBind, int oldTcp, int oldWeb, int otherPort)
        {
            for (int candidate = 49125; candidate < 49152; candidate++)
                if (candidate != oldTcp && candidate != oldWeb && candidate != otherPort && canBind(candidate))
                    return candidate;
            // Windows may reserve a whole block. Let the OS suggest an available port outside it.
            using (var socket = new Socket(AddressFamily.InterNetwork, SocketType.Stream, ProtocolType.Tcp))
            {
                socket.ExclusiveAddressUse = true;
                socket.Bind(new IPEndPoint(IPAddress.Any, 0));
                int port = ((IPEndPoint)socket.LocalEndPoint).Port;
                if (port != oldTcp && port != oldWeb && port != otherPort) return port;
            }
            throw new IOException("Could not find a free port for the Rocket League stats feed. Close Rocket League and try setup again.");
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
