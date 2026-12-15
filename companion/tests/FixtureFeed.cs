using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;

namespace NormCompanion
{
    // An actual RFC 6455 loopback connection, without an HTTP.sys URL reservation or a game installation.
    internal sealed class FixtureFeed : IDisposable
    {
        internal const string MatchId = "f76b77e7-cb11-40dd-a818-9cf2fc41c0d9";
        internal const string Selected = "Steam|test-secondary|0";
        internal const string Other = "Epic|test-first|0";
        private readonly TcpListener listener = new TcpListener(IPAddress.Loopback, 0);
        private readonly object gate = new object();
        private readonly Task server;
        private bool stopping;
        private TcpClient current;
        private readonly int rate, frames;
        private readonly bool encodeData;
        private readonly string replayPlayer;
        internal int Port { get { return ((IPEndPoint)listener.LocalEndpoint).Port; } }

        internal FixtureFeed(int rate = 0, int frames = 1, bool encodeData = true, string replayPlayer = null)
        {
            this.rate = rate;
            this.frames = frames;
            this.encodeData = encodeData;
            this.replayPlayer = replayPlayer;
            listener.Start();
            server = Task.Run((Action)Serve);
        }

        private void Serve()
        {
            for (;;)
            {
                try
                {
                    using (var client = listener.AcceptTcpClient())
                    {
                        client.NoDelay = true;
                        lock (gate) { if (stopping) return; current = client; }
                        using (var stream = client.GetStream())
                        using (var reader = new StreamReader(stream, Encoding.ASCII, false, 1024, true))
                        {
                            string line, key = null, connection = null;
                            int connectionHeaders = 0;
                            while (!String.IsNullOrEmpty(line = reader.ReadLine()))
                            {
                                if (line.StartsWith("Sec-WebSocket-Key:", StringComparison.OrdinalIgnoreCase))
                                    key = line.Substring(line.IndexOf(':') + 1).Trim();
                                else if (line.StartsWith("Connection:", StringComparison.OrdinalIgnoreCase))
                                {
                                    connection = line.Substring("Connection:".Length).Trim();
                                    connectionHeaders++;
                                }
                            }
                            // Rocket League rejects the extra Keep-Alive token sent by .NET Framework's ClientWebSocket.
                            if (key == null || connectionHeaders != 1 ||
                                !String.Equals(connection, "Upgrade", StringComparison.OrdinalIgnoreCase)) continue;
                            string accept;
                            using (var sha = SHA1.Create())
                                accept = Convert.ToBase64String(sha.ComputeHash(Encoding.ASCII.GetBytes(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11")));
                            var headers = Encoding.ASCII.GetBytes("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + accept + "\r\n\r\n");
                            stream.Write(headers, 0, headers.Length);
                            const string state = "{\"MatchGuid\":\"" + MatchId
                                + "\",\"Players\":[{\"PrimaryId\":\"" + Other + "\",\"Name\":\"First candidate\",\"TeamNum\":1,\"Goals\":58},{\"PrimaryId\":\""
                                + Selected + "\",\"Name\":\"Second candidate\",\"TeamNum\":0,\"Goals\":3}],\"Game\":{\"Teams\":[{\"TeamNum\":0,\"Score\":4}],"
                                + "\"PlaylistId\":10,\"TimeSeconds\":180,\"bReplay\":false,\"bHasWinner\":false,"
                                + "\"Ball\":{\"TeamNum\":255,\"Speed\":";
                            // A bad payload must not prevent a later valid roster on the same connection.
                            Send(stream, "{\"Event\":\"UpdateState\",\"Data\":\"{oops\"}");
                            Send(stream, "{\"Event\":\"UpdateState\",\"Data\":\"[]\"}");
                            var serializer = new JavaScriptSerializer();
                            SendEvent(stream, serializer, "RoundStarted", "{}");
                            var runtime = Stopwatch.StartNew();
                            for (int i = 0; i < frames; ++i)
                            {
                                // A late producer wakes up with two or more due frames. The collector must keep all of them.
                                while (rate > 0 && runtime.Elapsed.TotalSeconds < (double)i / rate) Thread.Sleep(1);
                                string tick = replayPlayer == null
                                    ? state + (500 + i).ToString(System.Globalization.CultureInfo.InvariantCulture) + "}}}"
                                    : serializer.Serialize(new { MatchGuid = MatchId, Players = new[] { new {
                                        PrimaryId = replayPlayer, TeamNum = 0 }, new { PrimaryId = Other, TeamNum = 1 } }, Game = new {
                                        PlaylistId = 10, bHasWinner = false, bReplay = false, TimeSeconds = 300 - i / rate } });
                                SendEvent(stream, serializer, "UpdateState", tick);
                            }
                            if (rate > 0)
                            {
                                for (int i = 0; i < 35; i++) SendEvent(stream, serializer, "RoundStarted", "{}");
                                SendEvent(stream, serializer, "MatchEnded", "{\"WinnerTeamNum\":0}");
                            }
                            while (stream.ReadByte() != -1) { }
                        }
                    }
                }
                catch (IOException) { /* Client cancellation aborts the connection. */ }
                catch (SocketException) { lock (gate) if (!stopping) throw; }
                catch (ObjectDisposedException) { lock (gate) if (!stopping) throw; }
                finally { lock (gate) current = null; }
                lock (gate) if (stopping) return;
            }
        }

        private void SendEvent(NetworkStream stream, JavaScriptSerializer serializer, string kind, string payload)
        {
            string data = encodeData ? serializer.Serialize(payload) : payload;
            Send(stream, "{\"Event\":\"" + kind + "\",\"Data\":" + data + "}");
        }

        private static void Send(NetworkStream stream, string message)
        {
            byte[] data = Encoding.UTF8.GetBytes(message);
            byte[] frame = data.Length < 126 ? new byte[] { 0x81, (byte)data.Length } :
                new byte[] { 0x81, 126, (byte)(data.Length >> 8), (byte)data.Length };
            stream.Write(frame, 0, frame.Length);
            stream.Write(data, 0, data.Length);
        }

        public void Dispose()
        {
            lock (gate)
            {
                stopping = true;
                listener.Stop();
                if (current != null) current.Close();
            }
            server.GetAwaiter().GetResult();
        }
    }
}
