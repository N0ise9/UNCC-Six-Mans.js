using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using System.Web.Script.Serialization;

namespace NormCompanion
{
    public sealed partial class PrivateSync
    {
        internal event Action<string,string,DateTime?> ReplayFileQueued;

        internal string ReplayPairingId
        {
            get
            {
                lock (gate) return !disposed && device != null && owner == device.Owner &&
                    VerifiedPlayer.IsMatch(owner ?? "") ? device.Id : null;
            }
        }

        internal string QueueReplay(string expectedPlayerId, string expectedPairingId, string replayJson)
        {
            return QueueReplay(expectedPlayerId, expectedPairingId, replayJson, null);
        }

        internal string QueueWatchedReplay(string player, string pairing, string json, DateTime writtenUtc)
        {
            return QueueReplay(player, pairing, json, writtenUtc);
        }

        private string QueueReplay(string expectedPlayerId, string expectedPairingId, string replayJson, DateTime? watchedWriteUtc)
        {
            lock (gate) if (expectedPairingId == null || expectedPairingId != ReplayPairingId || expectedPlayerId != owner) return null;
            var keyPath = Path.Combine(Path.GetDirectoryName(directory), "game-key.dpapi");
            var archive = ReplayUpload.Encode(expectedPlayerId, replayJson, keyPath);
            lock (gate)
            {
                if (expectedPairingId != ReplayPairingId || expectedPlayerId != owner || queue == null) return null;
                if (archive.Summary != null) queue.QueueReplay(archive.Capture, archive.Summary, true);
                if (archive.Positions.Length > 0) queue.QueueReplay(archive.Capture, archive.Positions);
                if (archive.Boost != null) queue.QueueReplayBoost(archive.Capture, archive.Boost);
                if (archive.Coaching != null) queue.QueueReplayCoaching(archive.Capture, archive.Coaching);
                if (archive.Mechanics != null) queue.QueueReplayMechanics(archive.Capture, archive.Mechanics);
            }
            var queued = ReplayFileQueued;
            if (queued != null && archive.GameKey != null) queued(expectedPairingId, archive.GameKey, watchedWriteUtc);
            if (archive.Mechanics != null)
                return archive.Boost == null ? "Replay stats and mechanics queued for sync." : "Replay stats, mechanics and boost pickups queued for sync.";
            if (archive.Boost != null) return "Replay stats and boost pickups queued for sync.";
            if (archive.Summary == null) return "Positions queued for sync.";
            return archive.Positions.Length > 0 ? "Scoreboard and positions queued for sync." : "Scoreboard queued for sync.";
        }
    }

    // Construct the wire records from an explicit field list. Replay headers, account IDs,
    // actor tables and unrecognized parser properties never enter the upload.
    internal static partial class ReplayUpload
    {
        private const int MaxMs = 21600000;
        private static readonly string[] Vectors = { "Velocity", "AngularVelocity", "BallLocation", "BallVelocity",
            "BallAngularVelocity", "DodgeImpulse", "DodgeTorque", "Rotation", "BallRotation" };
        private static object Field(IDictionary<string,object> row, string name)
        {
            object value;
            return row != null && row.TryGetValue(name, out value) ? value : null;
        }
        private static long Integer(object value, long min, long max)
        {
            if (!(value is int) && !(value is long)) throw new InvalidDataException("Invalid replay integer.");
            long n = Convert.ToInt64(value, CultureInfo.InvariantCulture);
            if (n < min || n > max) throw new InvalidDataException("Replay integer outside bounds.");
            return n;
        }

        private static Dictionary<string,object> Vector(object raw, bool rotation)
        {
            var source = raw as IDictionary<string,object>;
            var result = new Dictionary<string,object>();
            foreach (var key in rotation ? new[] {"X","Y","Z","W"} : new[] {"X","Y","Z"})
            {
                object v = Field(source, key);
                if (!(v is int) && !(v is long) && !(v is decimal) && !(v is double))
                    throw new InvalidDataException("Invalid replay coordinate.");
                double n = Convert.ToDouble(v, CultureInfo.InvariantCulture);
                if (Double.IsNaN(n) || Math.Abs(n) > (rotation ? 1 : 1000000)) throw new InvalidDataException("Replay coordinate outside bounds.");
                result.Add(key, v);
            }
            return result;
        }

        internal static DateTime Start(IDictionary<string,object> replay, long durationMs)
        {
            object epoch = Field(replay, "startEpoch");
            if (epoch != null) return new DateTime(1970,1,1,0,0,0,DateTimeKind.Utc).AddSeconds(Integer(epoch,1420070400,4102444799));
            DateTime saved;
            if (!TrySavedLocal(replay,out saved)) throw new InvalidDataException("Replay has no usable date.");
            // Legacy replays timestamp the local save. Preserve the relative timeline against that approximate clock.
            return DateTime.SpecifyKind(saved,DateTimeKind.Local).ToUniversalTime().AddMilliseconds(-durationMs);
        }
        private static bool TrySavedLocal(IDictionary<string,object> replay, out DateTime saved)
        {
            string[] formats = { "yyyy-MM-dd HH-mm-ss", "yyyy-MM-dd HH:mm:ss", "yyyy-MM-dd:HH-mm-ss" };
            return DateTime.TryParseExact(Field(replay, "date") as string, formats, CultureInfo.InvariantCulture,
                DateTimeStyles.None,out saved) && saved.Year>=2015 && saved.Year<2100;
        }

        internal sealed class Archive
        {
            public string Capture, GameKey;
            public byte[] Positions, Summary, Mechanics, Boost, Coaching;
        }

        private static Dictionary<string,object> BoostSummary(IDictionary<string,object> boost)
        {
            if (boost == null) return null;
            long total = Integer(Field(boost,"pickups"),0,100000);
            var pads = Field(boost,"pads") as IList;
            if (pads == null || pads.Count > 128) throw new InvalidDataException("Invalid replay boost sites.");
            var sites = new List<long[]>();
            var keys = new HashSet<Tuple<long,long,long>>();
            long mapped = 0;
            foreach (var value in pads)
            {
                var pad = value as IList;
                if (pad == null || pad.Count != 4) throw new InvalidDataException("Invalid replay boost site.");
                var site = new[]{Integer(pad[0],0,1), Integer(pad[1],-10000,10000), Integer(pad[2],-10000,10000), Integer(pad[3],1,total)};
                mapped += site[3];
                if (mapped > total || !keys.Add(Tuple.Create(site[0],site[1],site[2])))
                    throw new InvalidDataException("Duplicate or excess replay boost sites.");
                sites.Add(site);
            }
            return new Dictionary<string,object>{{"kind","replayBoost"},{"pickups",total},{"pads",sites}};
        }

        internal static Archive Encode(string player, string json, string keyPath)
        {
            var serializer = new JavaScriptSerializer { MaxJsonLength = 16 * 1024 * 1024, RecursionLimit = 12 };
            var replay = serializer.DeserializeObject(json) as IDictionary<string,object>;
            Guid replayId;
            var points = Field(replay,"points") as IList;
            if (points == null || points.Count > 20000 ||
                !Guid.TryParse(Field(replay,"id") as string, out replayId) || replayId == Guid.Empty)
                throw new InvalidDataException("Unrecognized replay data.");
            var arena = Field(replay,"arena") as string;
            if (arena == null || !(arena == "Unknown" || Regex.IsMatch(arena, @"\A[A-Za-z0-9_]{1,64}_[pP]\z")))
                throw new InvalidDataException("Invalid replay arena.");
            var durationValue = Field(replay,"durationMs");
            if (durationValue == null && points.Count > 0) durationValue = Field(points[points.Count-1] as IDictionary<string,object>,"ms");
            var duration = durationValue == null ? 0 : Integer(durationValue,0,MaxMs);
            if (durationValue == null && Field(replay,"startEpoch") == null)
                throw new InvalidDataException("Replay has no usable start time.");
            var start = Start(replay,duration);
            var capture = CaptureOutbox.StableId("saved-replay/" + player + "/" + replayId.ToString("N"));
            var archive = new Archive { Capture = capture };
            archive.Coaching = Coaching(Field(replay,"coaching") as IList,capture,Field(replay,"matchGuid"),
                start,Field(replay,"startEpoch") != null,duration,serializer);
            var rawSummary = Field(replay, "summary") as IDictionary<string,object>;
            var rawMechanics = Field(replay,"mechanics") as IDictionary<string,object>;
            var counts = new Dictionary<string,object>();
            foreach (var key in new[] {"AirDribble","DoubleTouch","Whiff","OwnGoal","Flick","Wavedash","HalfFlip","SpeedFlip","FlipReset"})
                if (Field(rawMechanics,key) != null) counts.Add(key,Integer(rawMechanics[key],0,100000));
            var scoreboard = new Dictionary<string,object>();
            foreach (var key in new[] {"Score","Goals","Shots","Assists","Saves"})
                if (Field(rawSummary,key) != null) scoreboard.Add(key,Integer(rawSummary[key],0,10000000));
            Guid game;
            var boost = BoostSummary(Field(replay,"boost") as IDictionary<string,object>);
            if (Guid.TryParse(Field(replay,"matchGuid") as string, out game) && game != Guid.Empty)
                archive.GameKey = MatchIdentity.Derive(keyPath,player,game.ToString("D"));
            if (boost != null)
            {
                boost.Add("utc",start.ToString("O",CultureInfo.InvariantCulture));
                boost.Add("Arena",arena);
                if (archive.GameKey != null) boost.Add("gameKey",archive.GameKey);
                archive.Boost = Encoding.UTF8.GetBytes(serializer.Serialize(new {capture, seq = Int32.MaxValue - 2, record=boost}) + "\n");
            }
            if (counts.Count > 0)
            {
                var record = new Dictionary<string,object> {
                    {"kind","replayMechanics"},{"utc", start.ToString("O",CultureInfo.InvariantCulture)},{"counts",counts}
                };
                if (archive.GameKey != null) record.Add("gameKey",archive.GameKey);
                archive.Mechanics = Encoding.UTF8.GetBytes(serializer.Serialize(new {capture, seq = Int32.MaxValue - 1, record}) + "\n");
            }
            if (scoreboard.Count > 0)
            {
                if (Field(rawSummary,"TeamNum") != null) scoreboard.Add("TeamNum",Integer(rawSummary["TeamNum"],0,1));
                var record = new Dictionary<string,object> {
                    {"kind","replaySummary"}, {"utc",start.ToString("O", CultureInfo.InvariantCulture)},
                    {"self",scoreboard}, {"Arena",arena}
                };
                if (durationValue != null) record.Add("durationMs",duration);
                foreach (var key in new[] {"BlueCount","OrangeCount"})
                    if (Field(replay,key) != null) record.Add(key,Integer(replay[key],1,8));
                if (archive.GameKey != null) record.Add("gameKey",archive.GameKey);
                archive.Summary = Encoding.UTF8.GetBytes(serializer.Serialize(new { capture, seq = Int32.MaxValue, record }) + "\n");
            }
            else if (points.Count == 0 && counts.Count == 0 && boost == null) throw new InvalidDataException("Replay has no player stats or positions.");
            long previous = -1;
            using (var buffer = new MemoryStream())
            using (var writer = new StreamWriter(buffer,new UTF8Encoding(false),65536,true))
            {
                for (int seq = 0; seq < points.Count; seq++)
                {
                    var p = points[seq] as IDictionary<string,object>;
                    long ms = Integer(Field(p,"ms"),0,duration);
                    if (ms <= previous) throw new InvalidDataException("Out of order replay samples.");
                    previous = ms;
                    var record = new Dictionary<string,object> {
                        {"kind","replayPosition"}, {"utc",start.AddMilliseconds(ms).ToString("O",CultureInfo.InvariantCulture)},
                        {"TeamNum",Integer(Field(p,"TeamNum"),0,1)}, {"Arena",arena},
                        {"segment",Integer(Field(p,"segment"),0,Int32.MaxValue)}, {"Location",Vector(Field(p,"Location"),false)}
                    };
                    foreach (string key in Vectors)
                        if (Field(p,key) != null) record.Add(key,Vector(p[key],key.EndsWith("Rotation",StringComparison.Ordinal)));
                    foreach (string key in new[] {"Throttle","Steer","CameraPitch","CameraYaw"})
                        if (Field(p,key) != null) record.Add(key,Integer(p[key],0,255));
                    foreach (string key in new[] {"BlueCount","OrangeCount"})
                        if (Field(p,key) != null) record.Add(key,Integer(p[key],1,8));
                    foreach (string key in new[] {"Jump","DoubleJump","Dodge"})
                        if (Field(p,key) is bool) record.Add(key,p[key]);
                    writer.Write(serializer.Serialize(new { capture, seq, record }));
                    writer.Write('\n');
                    if (buffer.Length > CaptureOutbox.MaxRaw) throw new InvalidDataException("Replay is too large to sync.");
                }
                writer.Flush();
                if (buffer.Length > CaptureOutbox.MaxRaw) throw new InvalidDataException("Replay is too large to sync.");
                archive.Positions = buffer.ToArray();
                return archive;
            }
        }
    }
}
