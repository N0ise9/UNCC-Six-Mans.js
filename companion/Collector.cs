using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Net.WebSockets;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using Json = System.Collections.Generic.Dictionary<string, object>;

namespace NormCompanion
{
    public sealed class RosterPlayer
    {
        public string Id { get; set; }
        public string Name { get; set; }
    }

    public sealed class Collector
    {
        private const int MaxPacketBytes = 256 * 1024;
        private const string WaitingForFeed = "Waiting for the local feed. Launch or restart Rocket League.";
        private readonly string directory;
        private readonly string gameKeyPath;
        private readonly Action<string> statusChanged;
        private string lastStatus;
        private readonly Stopwatch diagnosticClock = Stopwatch.StartNew();
        private long nextDiagnosticCheck;
        private long lastLogLength = -1;
        private DateTime? lastGameStart;
        private bool checkedStartup;
        private string waitingStatus = WaitingForFeed;
        private volatile string playerId;
        private volatile bool feedConnected;
        internal bool FeedConnected { get { return feedConnected; } }
        public string PlayerId { get { return playerId; } set { playerId = value; } }
        public event Action<RosterPlayer[]> RosterChanged;
        public event Action<string, int, string> RecordWritten;
        internal event Action<string, string> ReplaySaveWindow;
        internal event Action<string, string> ReplayMatchSeen;
        internal Func<string,Guid,DateTime?,SeriesScope[]> SeriesScopes { get; set; }
        internal Action<string,int,Json,string> SeriesFrame { get; set; }
        internal Func<string,long> ContextGeneration { get; set; }
        internal Action<string,Json,string,long> ContextFrame { get; set; }

        public Collector(string dataDirectory, Action<string> statusChanged)
        {
            directory = Path.Combine(dataDirectory, "matches");
            // Keep the installation secret outside the captures folder offered for export.
            gameKeyPath = Path.Combine(Directory.GetParent(Path.GetFullPath(dataDirectory)).FullName, "game-key.dpapi");
            this.statusChanged = statusChanged;
        }

        public Task RunAsync(int webPort, CancellationToken token)
        {
            if (webPort < 1 || webPort > 65535) throw new ArgumentOutOfRangeException("webPort");
            return Task.Run(() => ListenAsync(webPort, token));
        }

        private async Task ListenAsync(int webPort, CancellationToken token)
        {
            while (!token.IsCancellationRequested)
            {
                var capture = new MatchCapture(directory, SetRoster, SetStatus, (id, sequence, json) => {
                    var handler = RecordWritten;
                    if (handler == null) return;
                    try { handler(id, sequence, json); }
                    catch (Exception) { SetStatus("Recording locally. Private sync could not queue this entry."); }
                }, gameKeyPath, ReplaySaveWindow, ReplayMatchSeen) { SeriesScopes = SeriesScopes, SeriesFrame = SeriesFrame,
                    ContextGeneration = ContextGeneration, ContextFrame = ContextFrame };
                try
                {
                    using (var transport = new TcpClient(AddressFamily.InterNetwork))
                    {
                        WebSocket socket;
                        using (var deadline = CancellationTokenSource.CreateLinkedTokenSource(token))
                        {
                            deadline.CancelAfter(TimeSpan.FromSeconds(5));
                            socket = await ConnectGameFeedAsync(transport, webPort, deadline.Token).ConfigureAwait(false);
                        }
                        using (socket)
                        using (token.Register(socket.Abort))
                        {
                            feedConnected = true;
                            SetStatus("Feed connected. Waiting for a Rocket League roster.");
                            await ReceiveAsync(socket, capture, token).ConfigureAwait(false);
                            if (!token.IsCancellationRequested) SetStatus(GetWaitingStatus(webPort));
                        }
                    }
                }
                catch (WebSocketException) { if (!token.IsCancellationRequested) SetStatus(GetWaitingStatus(webPort)); }
                catch (OperationCanceledException) { if (!token.IsCancellationRequested) SetStatus(GetWaitingStatus(webPort)); }
                catch (InvalidDataException) { SetStatus("The local feed sent an unsupported packet. Reconnecting."); }
                catch (IOException) { SetStatus("Could not save a recording. Check the data folder and free space."); }
                catch (UnauthorizedAccessException) { SetStatus("Could not write to the recording folder."); }
                finally
                {
                    try { capture.Finish(token.IsCancellationRequested ? "stopped" : "disconnected", null); }
                    catch (IOException) { SetStatus("Could not finish saving the recording."); }
                    catch (UnauthorizedAccessException) { SetStatus("Could not finish saving the recording."); }
                    feedConnected = false;
                    SetRoster(new RosterPlayer[0]);
                }
                if (token.IsCancellationRequested) break;
                try { await Task.Delay(3000, token).ConfigureAwait(false); }
                catch (OperationCanceledException) { break; }
            }
        }

        // .NET Framework's ClientWebSocket adds Keep-Alive to Connection. The game only accepts a single Upgrade token.
        internal static async Task<WebSocket> ConnectGameFeedAsync(TcpClient transport, int port, CancellationToken token)
        {
            using (token.Register(transport.Close))
            {
                try
                {
                    await transport.ConnectAsync(IPAddress.Loopback, port).ConfigureAwait(false);
                    var stream = transport.GetStream();
                    var nonce = new byte[16];
                    using (var random = RandomNumberGenerator.Create()) random.GetBytes(nonce);
                    string key = Convert.ToBase64String(nonce);
                    var request = Encoding.ASCII.GetBytes("GET / HTTP/1.1\r\nHost: 127.0.0.1:" + port +
                        "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: " + key + "\r\n\r\n");
                    await stream.WriteAsync(request, 0, request.Length, token).ConfigureAwait(false);

                    // Leave the first frame in the stream even if the game sends it together with the headers.
                    var response = new byte[8192];
                    int length = 0;
                    do
                    {
                        if (length == response.Length || await stream.ReadAsync(response, length, 1, token).ConfigureAwait(false) != 1)
                            throw new WebSocketException("Incomplete Rocket League WebSocket handshake.");
                        length++;
                    } while (length < 4 || response[length - 4] != 13 || response[length - 3] != 10 ||
                        response[length - 2] != 13 || response[length - 1] != 10);

                    string[] lines = Encoding.ASCII.GetString(response, 0, length - 4).Split(new[] { "\r\n" }, StringSplitOptions.None);
                    var headers = new WebHeaderCollection();
                    foreach (var line in lines.Skip(1)) headers.Add(line);
                    string expected;
                    using (var hash = SHA1.Create()) expected = Convert.ToBase64String(hash.ComputeHash(
                        Encoding.ASCII.GetBytes(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11")));
                    if (!(lines[0] == "HTTP/1.1 101" || lines[0].StartsWith("HTTP/1.1 101 ", StringComparison.Ordinal)) ||
                        !String.Equals(headers["Upgrade"], "websocket", StringComparison.OrdinalIgnoreCase) ||
                        !(headers["Connection"] ?? "").Split(',').Any(t => String.Equals(t.Trim(), "Upgrade", StringComparison.OrdinalIgnoreCase)) ||
                        headers["Sec-WebSocket-Accept"] != expected || headers["Sec-WebSocket-Extensions"] != null ||
                        headers["Sec-WebSocket-Protocol"] != null)
                        throw new WebSocketException("Rocket League did not accept the WebSocket upgrade.");
                    token.ThrowIfCancellationRequested();
                    return WebSocket.CreateClientWebSocket(stream, null, 8192, 8192, TimeSpan.FromSeconds(30), false,
                        WebSocket.CreateClientBuffer(8192, 8192));
                }
                catch (SocketException ex) { token.ThrowIfCancellationRequested(); throw new WebSocketException("Game feed unavailable.", ex); }
                catch (IOException ex) { token.ThrowIfCancellationRequested(); throw new WebSocketException("Game feed unavailable.", ex); }
                catch (ObjectDisposedException) { token.ThrowIfCancellationRequested(); throw; }
                catch (ArgumentException ex) { throw new WebSocketException("Invalid Rocket League upgrade response.", ex); }
            }
        }

        private async Task ReceiveAsync(WebSocket socket, MatchCapture capture, CancellationToken token)
        {
            var buffer = new byte[8192];
            var utf8 = new UTF8Encoding(false, true);
            var parser = new JavaScriptSerializer { MaxJsonLength = MaxPacketBytes, RecursionLimit = 30 };
            bool sawRoster = false;
            using (var message = new MemoryStream())
            {
                while (socket.State == WebSocketState.Open && !token.IsCancellationRequested)
                {
                    message.SetLength(0);
                    WebSocketReceiveResult part;
                    do
                    {
                        part = await socket.ReceiveAsync(new ArraySegment<byte>(buffer), token).ConfigureAwait(false);
                        if (part.MessageType == WebSocketMessageType.Close) return;
                        if (part.MessageType != WebSocketMessageType.Text || message.Length + part.Count > MaxPacketBytes)
                            throw new InvalidDataException();
                        message.Write(buffer, 0, part.Count);
                    } while (!part.EndOfMessage);

                    var received = capture.Timestamp;
                    Json packet;
                    try
                    {
                        packet = parser.DeserializeObject(utf8.GetString(message.GetBuffer(), 0, (int)message.Length)) as Json;
                        object data;
                        if (packet == null || !packet.TryGetValue("Data", out data)) continue;
                        // The exporter can serialize Data as a JSON string inside the event envelope.
                        if (data is string)
                        {
                            data = parser.DeserializeObject((string)data);
                            packet["Data"] = data;
                        }
                        if (!(data is Json)) continue;
                    }
                    catch (ArgumentException) { continue; }
                    catch (InvalidOperationException) { continue; }
                    object kind;
                    if (!sawRoster && packet.TryGetValue("Event", out kind) && (kind as string) == "UpdateState")
                    {
                        sawRoster = true;
                        lastGameStart = RocketLeagueFeedDiagnostics.RunningGameStart();
                        checkedStartup = true;
                        waitingStatus = WaitingForFeed;
                    }
                    capture.Process(packet, PlayerId, received);
                }
            }
        }

        private string GetWaitingStatus(int webPort)
        {
            if (diagnosticClock.ElapsedMilliseconds < nextDiagnosticCheck) return waitingStatus;
            nextDiagnosticCheck = diagnosticClock.ElapsedMilliseconds + 10000;
            DateTime? running = RocketLeagueFeedDiagnostics.RunningGameStart();
            if (running != lastGameStart)
            {
                lastGameStart = running;
                lastLogLength = -1;
                checkedStartup = false;
                waitingStatus = WaitingForFeed;
            }
            if (running.HasValue && !checkedStartup)
            {
                var startup = RocketLeagueFeedDiagnostics.ReadLatest(ref lastLogLength);
                if (startup != null && startup.FailedForLaunch(running.Value, webPort))
                {
                    waitingStatus = "Rocket League could not open its stats ports. Close the game and choose its config again.";
                    checkedStartup = true;
                }
                else if (DateTime.Now - running.Value > TimeSpan.FromMinutes(3)) checkedStartup = true;
            }
            return waitingStatus;
        }

        private void SetStatus(string status)
        {
            if (status == lastStatus) return;
            lastStatus = status;
            if (statusChanged != null) statusChanged(status);
        }

        private void SetRoster(RosterPlayer[] roster)
        {
            var handler = RosterChanged;
            if (handler != null) handler(roster);
        }
    }

    // Only dictionaries built by the projection below are passed to the file serializer.
    // Source: https://www.rocketleague.com/developer/stats-api
    internal sealed class MatchCapture
    {
        private readonly string directory;
        private readonly Action<RosterPlayer[]> publishRoster;
        private readonly Action<string> status;
        private readonly Action<string, int, string> recordWritten;
        private readonly string gameKeyPath;
        private readonly Action<string, string> replaySaveWindow;
        private readonly Action<string, string> replayMatchSeen;
        private readonly JavaScriptSerializer serializer = new JavaScriptSerializer();
        private readonly DateTime clockOrigin = DateTime.UtcNow;
        private readonly Stopwatch clock = Stopwatch.StartNew();
        internal DateTime Timestamp { get { return clockOrigin + clock.Elapsed; } }
        private static readonly HashSet<string> arenaAssets = new HashSet<string>(StringComparer.Ordinal) {
            "Stadium_P", "Stadium_Foggy_P", "Stadium_Winter_P", "EuroStadium_P", "EuroStadium_Night_P",
            "TrainStation_P", "TrainStation_Dawn_P", "Park_P", "Park_Night_P", "Park_Rainy_P",
            "Wasteland_P", "Wasteland_Night_P", "NeoTokyo_Standard_P", "Underwater_P", "Farm_P",
            "BeckwithPark_P", "UtopiaStadium_P", "UtopiaStadium_Dusk_P", "UtopiaStadium_Snow_P",
            "cs_p", "Beach_P", "Beach_Night_P", "CHN_Stadium_P", "CHN_Stadium_Day_P", "HoopsStadium_P"
        };
        private static readonly string[] Scoreboard = { "Score", "Goals", "Shots", "Assists", "Saves", "Touches", "CarTouches", "Demos" };
        private static readonly string[] CarFlags = { "bHasCar", "bBoosting", "bOnGround", "bOnWall", "bPowersliding", "bDemolished", "bSupersonic" };
        private RosterPlayer[] roster = new RosterPlayer[0];
        private string sourceGuid, owner, ownerName;
        private int? ownerShortcut, ownerTeam;
        private long actorAt, lastFlushAt, rateWindow, nextRosterRefresh;
        private int samplesInWindow;
        private string sessionId;
        private string replayMatchKey;
        private int? replayClock, candidateClock;
        private bool replayPaused, replayCountdown, witnessedKickoff, skipEvents;
        private long clockAdvancedAt = -10000;
        private int sequence;
        private bool ended, historyReplay, goalReplay, postGame;
        internal Func<string,Guid,DateTime?,SeriesScope[]> SeriesScopes;
        internal Action<string,int,Json,string> SeriesFrame;
        internal Func<string,long> ContextGeneration;
        internal Action<string,Json,string,long> ContextFrame;
        private int lastContextSecond = -1;
        private readonly string[][] contextSeats = {new string[8],new string[8]};
        private DateTime gameStarted, nextSeriesFrame;
        private bool witnessedSeriesStart;
        private FileStream file;
        private StreamWriter writer;

        internal MatchCapture(string directory, Action<RosterPlayer[]> publishRoster, Action<string> status,
            Action<string, int, string> recordWritten, string gameKeyPath = null, Action<string, string> replaySaveWindow = null,
            Action<string, string> replayMatchSeen = null)
        {
            this.directory = directory;
            this.publishRoster = publishRoster;
            this.status = status;
            this.recordWritten = recordWritten;
            this.gameKeyPath = gameKeyPath;
            this.replaySaveWindow = replaySaveWindow;
            this.replayMatchSeen = replayMatchSeen;
        }

        internal void Process(Json packet, string selected, DateTime? arrival = null)
        {
            DateTime received = arrival ?? Timestamp;
            string kind = Text(packet, "Event");
            Json data = Object(packet, "Data");
            if (kind == null || data == null) return;
            if (writer != null && owner != selected) Finish("identity-changed", null, received);

            string guid = Text(data, "MatchGuid");
            Guid parsed;
            if (guid != null && guid != sourceGuid && Guid.TryParse(guid, out parsed))
                guid = parsed == Guid.Empty ? null : parsed.ToString("N");
            // Loading a saved game can change the GUID before MatchDestroyed. Handle the
            // playback boundary before filtering stale events from the previous match.
            if (kind == "ReplayCreated")
            {
                Finish("replay-playback", null, received);
                Reset(guid);
                historyReplay = true;
                status("Watching a saved replay. Waiting for a live match.");
                return;
            }
            // Seeking can recreate the teams of the same historical game.
            if (historyReplay && kind == "MatchCreated" &&
                (guid == sourceGuid || (!ended && (guid == null || sourceGuid == null))))
            {
                if (guid != null) sourceGuid = guid;
                return;
            }
            if (kind == "MatchCreated" || (kind == "UpdateState" && guid != null && sourceGuid != null && guid != sourceGuid))
            {
                Finish("match-changed", null, received);
                Reset(guid);
                gameStarted = received;
                witnessedSeriesStart = kind == "MatchCreated";
            }
            if (guid != null && sourceGuid != null && guid != sourceGuid) return;
            if (guid != null) sourceGuid = guid;
            if (kind == "MatchDestroyed")
            {
                Finish("left-match", null, received);
                bool knownReplay = historyReplay && sourceGuid != null;
                Reset(sourceGuid);
                historyReplay = knownReplay;
                ended = true;
                return;
            }
            if (historyReplay) return;
            // These transitions arrive before the next UpdateState (or with no following updates at all).
            if (kind == "MatchInitialized" || kind == "CountdownBegin" || kind == "RoundStarted") witnessedKickoff = true;
            if (kind == "GoalReplayStart") { goalReplay = true; SuspendCapture(); return; }
            if (kind == "GoalReplayEnd" || kind == "CountdownBegin" || kind == "RoundStarted") goalReplay = false;
            if (kind == "CountdownBegin" || kind == "GoalScored")
            {
                replayCountdown = true;
                SuspendReplaySave();
            }
            else if (kind == "RoundStarted") replayCountdown = false;
            else if (kind == "MatchPaused") { replayPaused = true; SuspendReplaySave(); }
            else if (kind == "MatchUnpaused") replayPaused = false;
            else if (kind == "PodiumStart") { postGame = true; SuspendCapture(); }
            if (kind == "UpdateState") { State(data, selected, received); return; }
            if (kind == "MatchEnded")
            {
                Finish("match-ended", Integer(data, "WinnerTeamNum", 0, 1), received);
                ended = true;
                return;
            }
            if (writer == null || postGame) return;
            if (kind == "PlayerLeft" && SamePlayer(owner, Text(data, "PrimaryId")))
            {
                SetRoster(roster.Where(p => !SamePlayer(owner, p.Id)).ToArray());
                Finish("player-left", null, received);
                ended = true;
                return;
            }
            if (ended || (skipEvents && kind != "CountdownBegin" && kind != "RoundStarted")) return;
            var row = new Json();
            switch (kind)
            {
                case "GoalScored":
                    var scorer = Object(data, "Scorer");
                    var team = Integer(scorer, "TeamNum", 0, 1);
                    if (team.HasValue) row["team"] = team.Value;
                    if (IsOwner(scorer))
                    {
                        row["ownGoalScored"] = true;
                        CopyNumber(data, row, "GoalSpeed");
                        CopyPosition(data, row, "ImpactLocation");
                    }
                    if (IsOwner(Object(data, "Assister"))) row["ownAssist"] = true;
                    break;
                case "StatfeedEvent":
                    if (!IsOwner(Object(data, "MainTarget"))) return;
                    switch (Text(data, "EventName"))
                    {
                        case "Demolish": case "Save": case "EpicSave": case "Shot": case "Goal": case "Assist":
                        case "Center": case "Clear": case "AerialGoal": case "FirstTouch": case "HatTrick":
                            row["stat"] = Text(data, "EventName");
                            break;
                        default: return;
                    }
                    break;
                case "BallHit":
                    if (!Items(data, "Players").Any(IsOwner)) return;
                    var ball = Object(data, "Ball");
                    CopyNumber(ball, row, "PreHitSpeed");
                    CopyNumber(ball, row, "PostHitSpeed");
                    CopyPosition(ball, row, "Location");
                    break;
                case "BoostPickup":
                    if (Flag(data, "bReplay") == true || !IsOwner(Object(data, "Player"))) return;
                    CopyNumber(data, row, "BoostAmount");
                    CopyPosition(data, row, "Location");
                    break;
                case "CrossbarHit":
                    if (!IsOwner(Object(Object(data, "BallLastTouch"), "Player"))) return;
                    CopyNumber(data, row, "BallSpeed");
                    CopyPosition(data, row, "BallLocation");
                    break;
                case "CountdownBegin": case "RoundStarted": case "MatchPaused": case "MatchUnpaused":
                    break;
                default: return;
            }
            Write(kind, row, received);
        }

        private void State(Json data, string selected, DateTime received)
        {
            var players = Items(data, "Players").ToArray();
            if (gameStarted == default(DateTime)) gameStarted = received;
            long now = clock.ElapsedMilliseconds;
            if (now >= nextRosterRefresh)
            {
                var current = players.Where(p => Text(p, "PrimaryId") != null)
                    .Select(p => new RosterPlayer { Id = Text(p, "PrimaryId"), Name = Text(p, "Name") ?? "" })
                    .OrderBy(p => p.Id, StringComparer.Ordinal).ToArray();
                SetRoster(current);
                nextRosterRefresh = now + 250;
            }
            var game = Object(data, "Game");
            int? playlist = Integer(game, "PlaylistId", 1, int.MaxValue);
            // Training, workshop, custom training editor, custom training and online free play.
            // Online free play can have players on both teams and a running clock.
            if (playlist == 9 || playlist == 19 || playlist == 20 || playlist == 21 || playlist == 73)
            {
                if (writer != null) { Finish("match-changed", null, received); Reset(null); }
                witnessedKickoff = false;
                SuspendCapture();
                status("Practice session. Waiting for a live match.");
                return;
            }
            if (ended || postGame) return;
            // A reconnect can miss ReplayCreated. Frame and Elapsed are replay-only
            // fields. Keep a real match open across goal replays without recording
            // their samples, temporarily empty rosters or duplicate action events.
            if (goalReplay || Flag(game, "bReplay") != false || Value(game, "Frame") != null || Value(game, "Elapsed") != null)
            {
                SuspendCapture();
                return;
            }
            var matches = players.Where(p => SamePlayer(selected, Text(p, "PrimaryId"))).ToArray();
            if (matches.Length != 1)
            {
                SuspendCapture();
                if (writer != null) { Finish("player-absent", null, received); ended = true; }
                status(String.IsNullOrEmpty(selected) ? "Select yourself from the Rocket League roster." : "Waiting for your player in a match.");
                return;
            }
            var player = matches[0];
            ownerName = Text(player, "Name");
            ownerShortcut = Integer(player, "Shortcut", 0, 255);
            ownerTeam = Integer(player, "TeamNum", 0, 1);
            if (players.Count(MatchesOwnerTuple) != 1) ownerShortcut = null;
            int? seconds = Integer(game, "TimeSeconds", 0, 86400);
            bool? hasWinner = Flag(game, "bHasWinner");
            if (!playlist.HasValue || !seconds.HasValue || !hasWinner.HasValue ||
                !PlayingMatch(game, player, players, selected, hasWinner.Value))
            {
                SuspendCapture();
                if (writer == null) status("Waiting for your player in a live match.");
                return;
            }
            if (writer == null)
            {
                // MatchCreated also fires in waiting rooms. Start on a witnessed
                // kickoff or, when joining mid-game, a ticking regulation or OT clock.
                if (!witnessedKickoff && !ClockAdvanced(candidateClock, seconds.Value))
                {
                    candidateClock = seconds;
                    status("Waiting for kickoff or a running match clock.");
                    return;
                }
                Directory.CreateDirectory(directory);
                sessionId = Guid.NewGuid().ToString("D");
                foreach (var seats in contextSeats) Array.Clear(seats,0,seats.Length);
                sequence = 0;
                file = new FileStream(Path.Combine(directory, sessionId + ".jsonl.gz"), FileMode.CreateNew, FileAccess.Write,
                    FileShare.Read, 32768, FileOptions.SequentialScan);
                writer = new StreamWriter(new GZipStream(file, CompressionLevel.Fastest, true), new UTF8Encoding(false), 16384);
                owner = selected;
                lastFlushAt = rateWindow = clock.ElapsedMilliseconds;
                samplesInWindow = 0;
                var start = new Json { { "session", sessionId }, { "version", 1 } };
                string gameKey = MatchIdentity.Derive(gameKeyPath, selected, sourceGuid);
                replayMatchKey = gameKey ?? sessionId;
                if (gameKey != null) start["gameKey"] = gameKey;
                Write("start", start, received);
                if (replayMatchSeen != null) replayMatchSeen(owner, replayMatchKey);
                status(gameKey == null && !String.IsNullOrWhiteSpace(sourceGuid)
                    ? "Recording locally. Reconnected matches cannot currently be identified."
                    : "Recording your Rocket League stats locally.");
            }
            skipEvents = false;
            actorAt = clock.ElapsedMilliseconds;
            ObserveReplaySave(player, seconds.Value, hasWinner.Value, now);

            var self = ProjectCar(player);
            var context = new Json();
            CopyNumber(game, context, "PlaylistId");
            CopyNumber(game, context, "TimeSeconds");
            var ball = Object(game, "Ball");
            CopyNumber(ball, context, "Speed", "ballSpeed");
            var lastTouch = Integer(ball, "TeamNum", 0, 255);
            if (lastTouch == 0 || lastTouch == 1 || lastTouch == 255) context["ballTeam"] = lastTouch.Value;
            CopyBool(game, context, "bOvertime");
            CopyBool(game, context, "bReplay");
            CopyBool(game, context, "bHasWinner");
            string arena = Text(game, "Arena");
            if (arena != null && arenaAssets.Contains(arena)) context["Arena"] = arena;
            foreach (var team in Items(game, "Teams"))
            {
                var side = Integer(team, "TeamNum", 0, 1);
                var score = Integer(team, "Score", 0, 100000);
                if (side.HasValue && score.HasValue) context[side.Value == 0 ? "blueScore" : "orangeScore"] = score.Value;
            }
            // Preserve every eligible state, including frames delivered together.
            Write("sample", new Json { { "self", self }, { "game", context } }, received);
            int contextSecond = (int)Math.Floor((received-gameStarted).TotalSeconds);
            if (ContextFrame!=null && ContextGeneration!=null && contextSecond>=0 && contextSecond<=86400 && contextSecond>lastContextSecond)
            {
                lastContextSecond=contextSecond;
                long generation=ContextGeneration(owner);
                var completeRoster=Value(data,"Players") as object[];
                if (generation>0 && completeRoster!=null && completeRoster.Length==players.Length &&
                    !replayPaused && !replayCountdown && !hasWinner.Value)
                    RecordPlayerContext(players,player,ball,received,contextSecond,generation);
            }
            // Keep one final scoreboard, then wait for MatchEnded to confirm the finish.
            postGame = hasWinner.Value;
            if (SeriesScopes != null && SeriesFrame != null && (received >= nextSeriesFrame || postGame))
            {
                nextSeriesFrame = received.AddSeconds(1);
                var all = Value(data,"Players") as object[];
                if (all != null && all.Length == players.Length)
                    RecordSeriesFrame(players,context,ball,received,postGame);
            }
            samplesInWindow++;
            if (actorAt - rateWindow >= 2000)
            {
                long hz = samplesInWindow * 1000L / (actorAt - rateWindow);
                status("Recording your Rocket League stats locally. Receiving " + hz + " samples/s.");
                rateWindow = actorAt;
                samplesInWindow = 0;
            }
        }

        private bool PlayingMatch(Json game, Json player, Json[] players, string selected, bool hasWinner)
        {
            if (!ownerTeam.HasValue) return false;
            // An opponent may already have left by the time a forfeit is reported.
            if (hasWinner) return writer != null;
            if (Flag(game, "bHasTarget") == true && !AllowsPlayerTarget(Object(game, "Target"), selected)) return false;
            if (player.ContainsKey("bHasCar") && Flag(player, "bHasCar") != true &&
                (writer == null || Flag(player, "bDemolished") != true)) return false;
            return players.Any(p => Integer(p, "TeamNum", 0, 1) == 1 - ownerTeam.Value);
        }

        private static Json ProjectCar(Json player)
        {
            var car = new Json();
            var team = Integer(player,"TeamNum",0,1);
            if (team.HasValue) car["TeamNum"] = team.Value;
            foreach (string key in Scoreboard) CopyNumber(player,car,key);
            foreach (string key in CarFlags) CopyBool(player,car,key);
            CopyNumber(player,car,"Boost");
            CopyNumber(player,car,"Speed");
            CopyPosition(player,car,"Location");
            CopyPosition(player,car,"Position");
            return car;
        }

        private void RecordSeriesFrame(Json[] players, Json context, Json ball, DateTime received, bool complete)
        {
            Guid guid;
            if (!Guid.TryParse(sourceGuid,out guid) || guid == Guid.Empty || Flag(context,"bReplay") == true) return;
            var scopes = SeriesScopes(sessionId,guid,witnessedSeriesStart ? (DateTime?)gameStarted : null);
            if (scopes.Length == 0 || !witnessedSeriesStart) return;
            var ids = players.Select(p => SeriesScope.Canonical(Text(p,"PrimaryId"))).ToArray();
            var teams = players.Select(p => Integer(p,"TeamNum",0,1) ?? -1).ToArray();
            SeriesScope match = null;
            int[] order = null;
            foreach (var scope in scopes)
            {
                int[] indices;
                if (scope.Closed.HasValue || !scope.Contains(gameStarted,received) || !scope.FullAt(gameStarted) ||
                    !scope.Order(ids,teams,out indices)) continue;
                if (match != null) return;
                match = scope; order = indices;
            }
            if (match == null) return;
            var roster = new List<Json>();
            for (int i = 0; i < order.Length; i++)
            {
                var car = ProjectCar(players[order[i]]);
                car["slot"] = i; car["id"] = match.Digests[i];
                roster.Add(car);
            }
            var game = new Json(context);
            var ballAt = new Json();
            CopyPosition(ball,ballAt,"Location");
            if (ballAt.ContainsKey("Location")) game["BallLocation"] = ballAt["Location"];
            var row = new Json {{"kind","seriesFrame"},{"source","live"},{"series",match.Post},
                {"match",SeriesScope.Digest("norm-series-game-v1",match.Post,guid.ToString("N"))},
                {"startedAt",gameStarted.ToString("o")},{"utc",received.ToString("o")},{"players",roster},{"game",game}};
            if (complete) row["complete"] = true;
            SeriesFrame(sessionId,sequence-1,row,owner);
        }

        private static Json CarObservation(Json car)
        {
            Json position=null;
            if (Flag(car,"bHasCar")!=false && Flag(car,"bDemolished")!=true)
                position=ContextGeometry.Position(Value(car,"Location")) ?? ContextGeometry.Position(Value(car,"Position"));
            var result=position ?? new Json();
            var evidence=ContextGeometry.Car(car);
            if (evidence.Count>0) result["car"]=evidence;
            return result.Count>0 ? result : null;
        }
        private int? ContextSeat(int team,string id)
        {
            if (id==null || Array.IndexOf(contextSeats[1-team],id)>=0) return null;
            var seats=contextSeats[team];
            int existing=Array.IndexOf(seats,id);
            if (existing>=0) return existing;
            var rank=SeriesScope.Digest("norm-context-seat-v1",sessionId,id);
            int first=Convert.ToInt32(rank.Substring(0,2),16)%8;
            for (int i=0;i<seats.Length;i++)
            {
                int slot=(first+i)%seats.Length;
                if (seats[slot]!=null) continue;
                seats[slot]=id;
                return slot;
            }
            return null;
        }
        private void RecordPlayerContext(Json[] players,Json player,Json ball,DateTime received,int second,long generation)
        {
            var self = CarObservation(player);
            if (self==null || !ownerTeam.HasValue || players.Length>16) return;
            var mates = new List<Json>();
            var opponents = new List<Json>();
            var seen = new HashSet<string>(StringComparer.Ordinal);
            int teamSize=0,opponentSize=0;
            foreach (var car in players)
            {
                var team=Integer(car,"TeamNum",0,1);
                if (!team.HasValue) return;
                string primary=Text(car,"PrimaryId");
                bool guest=Flag(car,"bBot")==true || Flag(car,"bIsBot")==true || Flag(car,"bIsGuest")==true ||
                    new[]{"LocalId","LocalID","SplitscreenID"}.Any(field=>Value(car,field)!=null && Integer(car,field,0,0)!=0);
                string account=guest ? null : ContextGeometry.WalkthroughAccount(primary) ?? SeriesScope.Canonical(primary);
                if (account!=null && !seen.Add(account)) return;
                bool same=team==ownerTeam;
                if (same) teamSize++; else opponentSize++;
                if (ReferenceEquals(car,player)) continue;
                var location=CarObservation(car);
                if (location!=null)
                {
                    var slot=ContextSeat(team.Value,account);
                    if (slot.HasValue)
                    {
                        location["slot"]=slot.Value;
                        string tag=ContextGeometry.WalkthroughTag(sessionId,ContextGeometry.WalkthroughAccount(account));
                        if (tag!=null) location["walkthroughTag"]=tag;
                    }
                    (same ? mates : opponents).Add(location);
                }
            }
            if (teamSize>8 || opponentSize<1 || opponentSize>8 || mates.Count+opponents.Count==0) return;
            Func<List<Json>,Json[]> ordered = list => list.OrderBy(p=>Integer(p,"slot",0,7) ?? 8)
                .ThenBy(p=>Convert.ToDouble(Value(p,"X"))).ThenBy(p=>Convert.ToDouble(Value(p,"Y")))
                .ThenBy(p=>Convert.ToDouble(Value(p,"Z"))).ToArray();
            var record=new Json {{"kind","playerContext"},{"source","live"},{"second",second},
                {"utc",received.ToString("o",CultureInfo.InvariantCulture)},{"selfTeam",ownerTeam.Value},{"self",self},
                {"teamSize",teamSize},{"opponentSize",opponentSize},{"teammates",ordered(mates)},{"opponents",ordered(opponents)}};
            var ballAt=ContextGeometry.Position(Value(ball,"Location"));
            if (ballAt!=null) record["ball"]=ballAt;
            if (witnessedSeriesStart && replayMatchKey!=sessionId) record["gameKey"]=replayMatchKey;
            ContextFrame(sessionId,record,owner,generation);
        }

        private void SuspendCapture()
        {
            candidateClock = null;
            skipEvents = true;
            SuspendReplaySave();
        }

        private void SuspendReplaySave()
        {
            replayClock = null;
            clockAdvancedAt = -10000;
            if (replaySaveWindow != null) replaySaveWindow(null, null);
        }

        private static bool ClockAdvanced(int? previous, int seconds)
        {
            return previous.HasValue && seconds != previous && Math.Abs(seconds - previous.Value) <= 2;
        }

        private void ObserveReplaySave(Json player, int seconds, bool hasWinner, long now)
        {
            if (replaySaveWindow == null) return;
            // Player POV can omit the spectator-only bHasCar field.
            if (replayPaused || replayCountdown || hasWinner ||
                (player.ContainsKey("bHasCar") && Flag(player, "bHasCar") != true) || Flag(player, "bDemolished") == true)
            {
                SuspendReplaySave();
                return;
            }
            // An advancing match clock distinguishes play from lobby, kickoff, paused or frozen frames.
            // This also works when a reconnect misses RoundStarted and during a count-up overtime.
            if (ClockAdvanced(replayClock, seconds)) clockAdvancedAt = now;
            replayClock = seconds;
            if (now - clockAdvancedAt <= 1500) replaySaveWindow(owner, replayMatchKey);
            else replaySaveWindow(null, null);
        }

        private bool AllowsPlayerTarget(Json target, string selected)
        {
            if (target == null || !ownerShortcut.HasValue) return false;
            bool noId = !target.ContainsKey("PrimaryId") || object.Equals(Value(target, "PrimaryId"), "");
            if (MatchesOwnerTuple(target)) return noId || SamePlayer(selected, Text(target, "PrimaryId"));
            // The Stats API uses empty name and zero shortcut/team when there is no spectator target.
            // Only accept that explicit tuple with the unique owner established by State().
            return noId && object.Equals(Value(target, "Name"), "") &&
                Integer(target, "Shortcut", 0, 255) == 0 && Integer(target, "TeamNum", 0, 1) == 0;
        }

        private bool MatchesOwnerTuple(Json actor)
        {
            return ownerName != null && ownerShortcut.HasValue && ownerTeam.HasValue && actor != null &&
                ownerName == Text(actor, "Name") && ownerShortcut == Integer(actor, "Shortcut", 0, 255) &&
                ownerTeam == Integer(actor, "TeamNum", 0, 1);
        }

        private bool IsOwner(Json actor)
        {
            return clock.ElapsedMilliseconds - actorAt <= 5000 && MatchesOwnerTuple(actor) &&
                (Text(actor, "PrimaryId") == null || SamePlayer(owner, Text(actor, "PrimaryId")));
        }

        internal static bool SamePlayer(string selected, string candidate)
        {
            if (String.IsNullOrEmpty(selected) || candidate == null) return false;
            if (selected == candidate) return true;
            // Epic Account IDs are hexadecimal. Preserve both the platform and the primary seat.
            if (selected.Length != 39 || candidate.Length != 39 ||
                !selected.StartsWith("Epic|", StringComparison.Ordinal) || !candidate.StartsWith("Epic|", StringComparison.Ordinal) ||
                !selected.EndsWith("|0", StringComparison.Ordinal) || !String.Equals(selected, candidate, StringComparison.OrdinalIgnoreCase))
                return false;
            for (int i = 5; i < 37; i++)
                if (!Uri.IsHexDigit(selected[i])) return false;
            return true;
        }

        private void SetRoster(RosterPlayer[] next)
        {
            if (next.Length == roster.Length && next.Zip(roster, (a, b) => a.Id == b.Id && a.Name == b.Name).All(equal => equal)) return;
            roster = next;
            publishRoster(next.Select(p => new RosterPlayer { Id = p.Id, Name = p.Name }).ToArray());
        }

        private void Reset(string guid)
        {
            sourceGuid = guid;
            gameStarted = default(DateTime);
            witnessedSeriesStart = false;
            nextSeriesFrame = default(DateTime);
            lastContextSecond = -1;
            ended = historyReplay = goalReplay = postGame = false;
            replayPaused = replayCountdown = witnessedKickoff = false;
            SuspendCapture();
            nextRosterRefresh = 0;
            SetRoster(new RosterPlayer[0]);
        }

        internal void Finish(string reason, int? winner, DateTime? arrival = null)
        {
            SuspendCapture();
            if (writer == null) return;
            try
            {
                var row = new Json { { "reason", reason }, { "partial", reason != "match-ended" } };
                if (winner.HasValue) row["winnerTeam"] = winner.Value;
                Write("end", row, arrival ?? Timestamp);
                status(reason == "match-ended" ? "Saved your match recording." : "Saved a partial match recording.");
            }
            finally
            {
                var closing = writer;
                writer = null;
                owner = null;
                ownerShortcut = null;
                try
                {
                    closing.Dispose(); // Finish the gzip stream before flushing the underlying file.
                    file.Flush(true);
                }
                finally { file.Dispose(); }
            }
        }

        private void Write(string kind, Json fields, DateTime received)
        {
            fields["kind"] = kind;
            fields["utc"] = received.ToString("o", System.Globalization.CultureInfo.InvariantCulture);
            string json = serializer.Serialize(fields);
            writer.WriteLine(json);
            if (clock.ElapsedMilliseconds - lastFlushAt >= 1000)
            {
                writer.Flush();
                lastFlushAt = clock.ElapsedMilliseconds;
            }
            recordWritten(sessionId, sequence++, json);
        }

        private static object Value(Json data, string key)
        {
            object value;
            return data != null && data.TryGetValue(key, out value) ? value : null;
        }

        private static Json Object(Json data, string key) { return Value(data, key) as Json; }
        private static IEnumerable<Json> Items(Json data, string key)
        {
            var items = Value(data, key) as object[];
            return items == null ? Enumerable.Empty<Json>() : items.OfType<Json>();
        }
        private static string Text(Json data, string key)
        {
            string s = Value(data, key) as string;
            return String.IsNullOrEmpty(s) || s.Length > 256 ? null : s;
        }
        private static bool? Flag(Json data, string key) { return Value(data, key) as bool?; }
        private static int? Integer(Json data, string key, int min, int max)
        {
            var n = Value(data, key) as int?;
            return n.HasValue && n >= min && n <= max ? n : null;
        }
        private static void CopyBool(Json source, Json dest, string key)
        {
            var value = Flag(source, key);
            if (value.HasValue) dest[key] = value.Value;
        }
        private static void CopyNumber(Json source, Json dest, string key, string outputKey = null)
        {
            var value = Value(source, key);
            if (!(value is int || value is long || value is decimal || value is double)) return;
            double number = Convert.ToDouble(value);
            if (Math.Abs(number) <= 10000000) dest[outputKey ?? key] = value;
        }
        private static void CopyPosition(Json source, Json dest, string key)
        {
            var position = Object(source, key);
            if (position == null) return;
            var vector = new Json();
            foreach (var axis in new[] { "X", "Y", "Z" }) CopyNumber(position, vector, axis);
            if (vector.Count == 3) dest[key] = vector;
        }
    }
}
