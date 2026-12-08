using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;

namespace NormCompanion
{
    public sealed class RocketLeagueFeedDiagnostics
    {
        // Rocket League logs the Stats API configuration and bind result during startup.
        private const int MaxStartupBytes = 256 * 1024;
        private const string Header = "Log: Log file open, ";
        private const string BaseDirectory = "Init: Base directory: ";
        private static readonly Regex Config = new Regex(
            @"^\[[\d.]+\] StatsAPI: PacketSendRate=\([\d.]+\) Port=\((\d+)\) WebPort=\((\d+)\)$");
        private string configDirectory;
        public DateTime LaunchTime { get; private set; }
        public int TcpPort { get; private set; }
        public int WebPort { get; private set; }
        public bool TcpBindFailed { get; private set; }
        public bool WebBindFailed { get; private set; }
        public bool ManagersFailed { get; private set; }

        internal static RocketLeagueFeedDiagnostics ReadLatest()
        {
            long previousLength = -1;
            return ReadLatest(ref previousLength);
        }

        internal static RocketLeagueFeedDiagnostics ReadLatest(ref long previousLength)
        {
            string documents = Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments);
            if (String.IsNullOrEmpty(documents)) return null;
            return ReadLog(Path.Combine(documents, @"My Games\Rocket League\TAGame\Logs\Launch.log"), ref previousLength);
        }

        public static RocketLeagueFeedDiagnostics ReadLog(string path)
        {
            long previousLength = -1;
            return ReadLog(path, ref previousLength);
        }

        private static RocketLeagueFeedDiagnostics ReadLog(string path, ref long previousLength)
        {
            try
            {
                using (var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
                {
                    long length = file.Length;
                    if (length == previousLength) return null;
                    previousLength = length;
                    return ReadStartup(file, (int)Math.Min(length, MaxStartupBytes));
                }
            }
            catch (IOException) { return null; }
            catch (UnauthorizedAccessException) { return null; }
            catch (ArgumentException) { return null; }
            catch (NotSupportedException) { return null; }
            catch (System.Security.SecurityException) { return null; }
        }

        private static RocketLeagueFeedDiagnostics ReadStartup(FileStream file, int bytes)
        {
                using (var binary = new BinaryReader(file))
                using (var prefix = new MemoryStream(binary.ReadBytes(bytes)))
                using (var text = new StreamReader(prefix, Encoding.UTF8, true))
                {
                    string line = text.ReadLine();
                    DateTime opened;
                    if (line == null || !line.StartsWith(Header, StringComparison.Ordinal) ||
                        !DateTime.TryParseExact(line.Substring(Header.Length).Trim(), "dd/MM/yyyy HH:mm:ss",
                            CultureInfo.InvariantCulture, DateTimeStyles.AssumeLocal, out opened)) return null;
                    var info = new RocketLeagueFeedDiagnostics { LaunchTime = opened };
                    bool sawConfig = false;
                    while ((line = text.ReadLine()) != null)
                    {
                        if (line.StartsWith(BaseDirectory, StringComparison.Ordinal))
                        {
                            string bin = line.Substring(BaseDirectory.Length).Trim();
                            if (Path.IsPathRooted(bin))
                                info.configDirectory = Path.GetFullPath(Path.Combine(bin, @"..\..\TAGame\Config"));
                        }
                        if (line.IndexOf("StatsAPI: PacketSendRate=", StringComparison.Ordinal) >= 0)
                        {
                            var match = Config.Match(line);
                            int tcp, web;
                            if (!match.Success || !Int32.TryParse(match.Groups[1].Value, out tcp) ||
                                !Int32.TryParse(match.Groups[2].Value, out web)) continue;
                            info.TcpPort = tcp;
                            info.WebPort = web;
                            info.TcpBindFailed = info.WebBindFailed = info.ManagersFailed = false;
                            sawConfig = true;
                        }
                        else if (sawConfig && line.StartsWith("[", StringComparison.Ordinal) &&
                            line.IndexOf("Failed to ", StringComparison.Ordinal) >= 0)
                        {
                            int end = line.IndexOf("] ", StringComparison.Ordinal);
                            if (end < 0) continue;
                            string message = line.Substring(end + 2);
                            if (message == "Warning: Failed to bind listen socket in StatsTcpSocketManager::Init")
                                info.TcpBindFailed = true;
                            else if (message == "Warning: Failed to bind listen socket in StatsWebSocketManager::Init")
                                info.WebBindFailed = true;
                            else if (message == "StatsAPI: Failed to create socket managers.")
                            {
                                info.ManagersFailed = true;
                                break;
                            }
                        }
                    }
                    return sawConfig ? info : null;
                }
        }

        public bool FailedForConfig(string configPath, int tcpPort, int webPort)
        {
            return (TcpBindFailed || WebBindFailed) && tcpPort == TcpPort && webPort == WebPort &&
                configDirectory != null && String.Equals(Path.GetDirectoryName(Path.GetFullPath(configPath)),
                    configDirectory, StringComparison.OrdinalIgnoreCase);
        }

        public bool FailedForLaunch(DateTime processStarted, int webPort)
        {
            return IsSameLaunch(processStarted) && WebPort == webPort && (WebBindFailed || (ManagersFailed && TcpBindFailed));
        }

        public bool IsSameLaunch(DateTime processStarted)
        {
            // Launch.log's local timestamp is rounded down to the second.
            var elapsed = LaunchTime - processStarted;
            return elapsed.TotalSeconds >= -1 && elapsed.TotalMinutes <= 10;
        }

        internal static DateTime? RunningGameStart()
        {
            DateTime? newest = null;
            foreach (var process in Process.GetProcessesByName("RocketLeague"))
            {
                using (process)
                {
                    try { var start = process.StartTime; if (!newest.HasValue || start > newest.Value) newest = start; }
                    catch (InvalidOperationException) { }
                    catch (System.ComponentModel.Win32Exception) { if (!newest.HasValue) newest = DateTime.MinValue; }
                }
            }
            return newest;
        }
    }
}
