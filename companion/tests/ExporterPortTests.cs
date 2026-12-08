using System;
using System.IO;
using System.Net;
using System.Net.Sockets;

namespace NormCompanion
{
    public static class ExporterPortTests
    {
        // The encoding and rate fixtures test the INI writer independently of this PC's port reservations.
        public static ExporterSettings Configure(string file, int? hz)
        {
            return RocketLeagueSettings.Configure(file, hz, null, false, port => true);
        }

        public static int Enable(string file) { return Configure(file, null).WebPort; }

        public static void CheckRepair(string root)
        {
            var config = Directory.CreateDirectory(Path.Combine(root, "install", "TAGame", "Config"));
            string file = Path.Combine(config.FullName, "DefaultStatsAPI.ini");
            string ini = "[TAGame.MatchStatsExporter_TA]\r\nPort=49123\r\nWebPort=49124\r\nPacketSendRate=120";
            string log = Path.Combine(root, "Launch.log");
            string bin = Path.Combine(root, "install", "Binaries", "Win64");
            File.WriteAllLines(log, new[] {
                "Log: Log file open, 08/12/2026 15:30:00",
                "Init: Base directory: " + bin,
                "[0011.28] StatsAPI: PacketSendRate=(120.0000) Port=(49123) WebPort=(49124)",
                "[0011.28] Warning: Failed to bind listen socket in StatsTcpSocketManager::Init",
                "[0011.28] Warning: Failed to bind listen socket in StatsWebSocketManager::Init",
                "[0011.28] StatsAPI: Failed to create socket managers."
            });
            var failed = RocketLeagueFeedDiagnostics.ReadLog(log);
            File.WriteAllText(file, ini);
            Func<int, bool> available = p => p != 49125;
            var repaired = RocketLeagueSettings.Configure(file, null, failed, false, available);
            Expect(repaired.PortsRepaired && repaired.WebPort == 49127 && File.ReadAllText(file).Contains("Port=49126\r"),
                "Both failed sockets must move to distinct available ports");
            Expect(File.ReadAllText(file + ".norm-backup") == ini, "Original config backup");
            Expect(!RocketLeagueSettings.Configure(file, null, failed, false, available).Changed,
                "Past failure must not rotate ports again");
            File.WriteAllText(file, ini);
            Expect(!RocketLeagueSettings.Configure(file, null, null, true,
                p => { throw new Exception("Probed a healthy running game's port"); }).Changed,
                "Opening the companion during a running game must preserve its ports");

            // A real listener models another application already using the selected WebSocket port.
            using (var socket = new Socket(AddressFamily.InterNetwork, SocketType.Stream, ProtocolType.Tcp))
            {
                socket.ExclusiveAddressUse = true;
                socket.Bind(new IPEndPoint(IPAddress.Loopback, 0));
                socket.Listen(1);
                int busy = ((IPEndPoint)socket.LocalEndPoint).Port;
                string userFile = Path.Combine(config.FullName, "TAStatsAPI.ini");
                File.WriteAllText(userFile, ini.Replace("Port=49123", "Port=0").Replace("WebPort=49124", "WebPort=" + busy));
                var chosen = RocketLeagueSettings.Configure(file, 90, null, false);
                Expect(chosen.PortsRepaired && chosen.WebPort != busy && File.ReadAllText(userFile).Contains("Port=0\r"),
                    "Repair a busy WebSocket port while preserving disabled TCP");
                Expect(File.ReadAllText(file) == ini && File.ReadAllText(userFile).Contains("PacketSendRate=90"),
                    "Selecting defaults should use the preferred user INI in that install");
                File.Delete(userFile);
                Expect(RocketLeagueSettings.ResolvePreferredConfig(userFile) == file,
                    "If a saved user INI disappears, fall back within the same installation");
            }
        }

        static void Expect(bool value, string message)
        {
            if (!value) throw new InvalidOperationException(message);
        }
    }
}
