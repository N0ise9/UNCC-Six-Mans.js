using System;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using Row = System.Collections.Generic.Dictionary<string,object>;

namespace NormCompanion
{
    internal static class ReplayUploadTests
    {
        private const string Owner = "Steam|76561198012345678|0";
        private const string Other = "Epic|00112233445566778899aabbccddeeff|0";
        private const string ReplayId = "2537b176-4871-4c4c-8319-93c28e1df6b8";
        private static void Check(bool success, string message)
        {
            if (!success) throw new Exception(message);
        }

        private static string Fixture(long secondOffset, bool epoch)
        {
            var vector = new Row { {"X",23}, {"Y",-205}, {"Z",17}, {"OtherPlayer","private-opponent"} };
            var one = new Row { {"ms",0}, {"segment",0}, {"TeamNum",0}, {"Location",vector},
                {"Velocity",vector}, {"Throttle",255}, {"Jump",true}, {"Name","private-opponent"} };
            var two = new Row { {"ms",secondOffset}, {"segment",1}, {"TeamNum",1}, {"Location",vector} };
            var header = new Row { {"id",ReplayId}, {"arena","Stadium_P"}, {"durationMs",2000},
                {"points",new[]{one,two}}, {"roster",new[]{Owner,Other}} };
            if (epoch) header["startEpoch"] = 1735689600;
            else header["date"] = "2025-02-03:15-16-17";
            return new JavaScriptSerializer().Serialize(header);
        }

        private static Row[] Lines(byte[] bytes)
        {
            var serializer = new JavaScriptSerializer();
            return Encoding.UTF8.GetString(bytes).TrimEnd('\n').Split('\n').Select(serializer.Deserialize<Row>).ToArray();
        }

        private static string Utc(Row line)
        {
            return (string)((Row)line["record"])["utc"];
        }

        internal static void Run(string directory)
        {
            string fixture = Fixture(1500,true);
            var archive = ReplayUpload.Encode(Owner,fixture,null);
            string capture = archive.Capture;
            byte[] bytes = archive.Positions;
            var wire = Encoding.UTF8.GetString(bytes);
            var lines = Lines(bytes);
            var record = (Row)lines[0]["record"];
            Check(lines.Length == 2 && (int)lines[0]["seq"] == 0 && (int)lines[1]["seq"] == 1 &&
                (string)lines[0]["capture"] == capture && (string)lines[1]["capture"] == capture,
                "Replay wire frames lost their capture identity or order.");
            Check(new[]{Owner,Other,ReplayId,"private-opponent","OtherPlayer","Name","roster","startEpoch"}
                .All(s=>!wire.Contains(s)), "Replay contained a header, private account or unlisted field.");
            Check(record.Count == 9 && (string)record["kind"] == "replayPosition" &&
                (string)record["Arena"] == "Stadium_P" && (int)record["TeamNum"] == 0 &&
                (int)record["segment"] == 0 && (bool)record["Jump"] && (int)record["Throttle"] == 255 &&
                ((Row)record["Location"]).Count == 3 && ((Row)record["Velocity"]).Count == 3,
                "Replay lost its allowlisted telemetry.");
            Check(Utc(lines[0]) == "2025-01-01T00:00:00.0000000Z" && Utc(lines[1]) == "2025-01-01T00:00:01.5000000Z",
                "Replay epoch or relative timestamp shifted.");
            var localEnd = new DateTime(2025,2,3,15,16,17,DateTimeKind.Local).ToUniversalTime();
            var saved = ReplayUpload.Encode(Owner,Fixture(1500,false),null);
            var legacy = Lines(saved.Positions);
            Check(Utc(legacy[0]) == localEnd.AddSeconds(-2).ToString("O",CultureInfo.InvariantCulture) &&
                Utc(legacy[1]) == localEnd.AddMilliseconds(-500).ToString("O",CultureInfo.InvariantCulture),
                "Replay header local save time or duration was ignored.");
            Check(capture == saved.Capture && capture != ReplayUpload.Encode(Other,fixture,null).Capture,
                "Replay key was unstable or shared between players.");
            foreach (long offset in new long[]{-1,0,2001})
            {
                try { ReplayUpload.Encode(Owner,Fixture(offset,true),null); }
                catch (InvalidDataException) { continue; }
                throw new Exception("Accepted a reversed, duplicate or out-of-duration replay sample.");
            }

            string device = Guid.NewGuid().ToString("N");
            var window = TimeSpan.FromMinutes(5);
            var queue = new CaptureOutbox(directory,device,window);
            queue.Append(Guid.NewGuid().ToString("D"),0,"{\"kind\":\"start\"}",DateTime.UtcNow);
            queue.QueueReplay(capture,bytes);
            queue.QueueReplay(capture,bytes);
            string raw = queue.Raw.Single();
            Check(CaptureOutbox.IsReplay(raw) && File.ReadAllBytes(raw).SequenceEqual(bytes),
                "Saved replay altered an active live segment or queued twice.");
            queue.Seal();
            string live = queue.Raw.Single(p=>!CaptureOutbox.IsReplay(p));
            Check(!File.ReadAllText(live).Contains("replayPosition"), "Replay data leaked into a live upload.");
            var parts = CaptureOutbox.Compress(raw);
            var part = parts.Single();
            Check(CaptureOutbox.IsReplay(part.Path) && CaptureOutbox.Compress(raw).Single().Path == part.Path,
                "Retry changed the replay upload ID or route.");
            using (var zip = new GZipStream(new MemoryStream(part.Payload),CompressionMode.Decompress))
            using (var reader = new StreamReader(zip))
                Check(reader.ReadToEnd() == wire,"Replay packing altered wire frames.");
            CaptureOutbox.Stage(parts,CancellationToken.None);
            queue.Publish(raw,parts);
            queue.Update(part.Path,"pending");
            queue = new CaptureOutbox(directory,device,window);
            queue.QueueReplay(capture,bytes);
            Check(queue.Raw.SetEquals(new[]{live}) && queue.Sent.Count == 1, "Restart duplicated a pending replay.");
            queue.Update(queue.Sent.Single(),"committed");
            queue.CleanupCommitted(CancellationToken.None);
            queue = new CaptureOutbox(directory,device,window);
            queue.QueueReplay(capture,bytes);
            Check(queue.Raw.SetEquals(new[]{live}) && queue.Ready.Count == 0 && queue.Sent.Count == 0 &&
                Directory.GetFiles(directory,"*.replayqueued").Length == 1, "Committed replay was staged a second time.");

            var serializer = new JavaScriptSerializer();
            var header = serializer.Deserialize<Row>(fixture);
            const string rawGuid = "584ec64f-29a3-4695-b031-4619be3c3604";
            header["matchGuid"] = rawGuid;
            header["summary"] = new Row { {"Score",122}, {"Saves",0}, {"Name","private-opponent"}, {"TeamNum",0} };
            string keyPath = Path.Combine(directory,"game-key.dpapi");
            var upgraded = ReplayUpload.Encode(Owner,serializer.Serialize(header),keyPath);
            Check(upgraded.Capture == capture && bytes.SequenceEqual(upgraded.Positions),
                "Upgrading a replay changed its legacy records.");
            var summary = Lines(upgraded.Summary).Single();
            var report = (Row)summary["record"];
            Check((int)summary["seq"] == Int32.MaxValue && (string)summary["capture"] == capture &&
                (string)report["kind"] == "replaySummary" && (string)report["gameKey"] == MatchIdentity.Derive(keyPath,Owner,rawGuid) &&
                (int)((Row)report["self"])["Saves"] == 0 && ((Row)report["self"]).Count == 3 && !report.ContainsKey("winnerTeam") &&
                !Encoding.UTF8.GetString(upgraded.Summary).Contains(rawGuid), "Summary identity, measured zero or allowlist failed.");
            queue.QueueReplay(capture,upgraded.Positions);
            queue.QueueReplay(capture,upgraded.Summary,true);
            queue.QueueReplay(capture,upgraded.Summary,true);
            var summaryFile = queue.Raw.Single(p=>p.Contains("-replay-summary-"));
            Check(queue.Raw.SetEquals(new[]{live,summaryFile}) && CaptureOutbox.Compress(summaryFile).Single().Path.Contains("-replay-summary-"),
                "An old position receipt suppressed the summary, duplicated a replay or used the wrong route.");
            header["mechanics"] = new Row { {"AirDribble",1}, {"Whiff",0}, {"Name","private-opponent"} };
            var analyzed = ReplayUpload.Encode(Owner,serializer.Serialize(header),keyPath);
            Check(analyzed.Positions.SequenceEqual(upgraded.Positions) && analyzed.Summary.SequenceEqual(upgraded.Summary),
                "Mechanics changed existing scoreboard or position batches.");
            var mechanics = Lines(analyzed.Mechanics).Single();
            var m = (Row)mechanics["record"];
            var counts = (Row)m["counts"];
            Check((int)mechanics["seq"] == Int32.MaxValue - 1 && (string)mechanics["capture"] == capture &&
                (string)m["gameKey"] == (string)report["gameKey"] && m.Count == 4 && (string)m["kind"] == "replayMechanics" &&
                (int)counts["AirDribble"] == 1 && (int)counts["Whiff"] == 0 && counts.Count == 2,
                "Mechanics identity, measured zero or owner-only field allowlist failed.");
            queue.QueueReplayMechanics(capture,analyzed.Mechanics);
            queue.QueueReplayMechanics(capture,analyzed.Mechanics);
            var mechanicsFile = queue.Raw.Single(CaptureOutbox.IsReplayMechanics);
            Check(queue.Raw.Count == 3 && CaptureOutbox.IsReplayMechanics(CaptureOutbox.Compress(mechanicsFile).Single().Path),
                "Mechanics import lost its distinct receipt/route or duplicated records.");
            var pad = new[]{1,-3072,-4096,2};
            header["boost"] = new Row {{"pickups",3}, {"pads",new[]{pad}}, {"OtherPlayer","private-opponent"}};
            var recovered = ReplayUpload.Encode(Owner,serializer.Serialize(header),keyPath);
            Check(recovered.Positions.SequenceEqual(analyzed.Positions) && recovered.Summary.SequenceEqual(analyzed.Summary) &&
                recovered.Mechanics.SequenceEqual(analyzed.Mechanics), "Pad recovery changed existing batches.");
            var boost = Lines(recovered.Boost).Single();
            var pickup = (Row)boost["record"];
            Check((int)boost["seq"] == Int32.MaxValue - 2 && (string)boost["capture"] == capture && (string)pickup["kind"] == "replayBoost" &&
                (int)pickup["pickups"] == 3 && (string)pickup["gameKey"] == (string)report["gameKey"] && (string)pickup["Arena"] == "Stadium_P" &&
                !Encoding.UTF8.GetString(recovered.Boost).Contains("private-opponent"), "Boost recovery must attach only own data to the same game.");
            queue.QueueReplayBoost(capture,recovered.Boost);
            queue.QueueReplayBoost(capture,recovered.Boost);
            Check(queue.Raw.Count == 4 && queue.Raw.Count(CaptureOutbox.IsReplayBoost)==1, "Boost upgrade must use one new batch.");
            header["coaching"] = new object[] {
                new Row {{"event","clock"},{"ms",10},{"seconds",23},{"boost",52}},
                new Row {{"event","kickoff"},{"ms",20},{"TeamNum",0},{"role","cheat"},{"nextTeam",1},{"nextShotTeam",0},{"name","private-opponent"}}
            };
            var coached = ReplayUpload.Encode(Owner,serializer.Serialize(header),keyPath);
            var coachingText = Encoding.UTF8.GetString(coached.Coaching);
            var events = Lines(coached.Coaching).ToArray();
            var anchor = (Row)events[0]["record"];
            Check(coached.Positions.SequenceEqual(recovered.Positions) && coached.Boost.SequenceEqual(recovered.Boost) &&
                events.Length == 3 && (int)events[0]["seq"] == 1000000000 && (int)events[2]["seq"] == 1000000002 &&
                ((string)anchor["sharedGame"]).Length == 64 && (string)anchor["event"] == "start" &&
                (int)((Row)events[2]["record"])["nextShotTeam"]==0 && !coachingText.Contains(rawGuid) &&
                !coachingText.Contains("private-opponent") && !coachingText.Contains(Owner), "Review events exposed private data or changed old archives.");
            queue.QueueReplayCoaching(capture,coached.Coaching);
            queue.QueueReplayCoaching(capture,coached.Coaching);
            Check(queue.Raw.Count == 5 && queue.Raw.Count(CaptureOutbox.IsReplayCoaching)==1,"Replay review duplicated existing batches.");
            header["boost"] = new Row {{"pickups",6}, {"pads",new[]{pad,pad}}};
            bool rejected = false;
            try { ReplayUpload.Encode(Owner,serializer.Serialize(header),keyPath); } catch(InvalidDataException) { rejected=true; }
            Check(rejected, "Accepted duplicate replay boost sites.");
            header.Remove("boost");
            header.Remove("mechanics");
            header.Remove("matchGuid");
            header["points"] = new object[0];
            var only = ReplayUpload.Encode(Owner,serializer.Serialize(header),keyPath);
            Check(only.Positions.Length == 0 && only.Summary.Length > 0 && !Encoding.UTF8.GetString(only.Summary).Contains("gameKey"),
                "Header-only scoreboard was dropped or matched on an unrelated file ID.");
        }

        internal static void CheckPaired(PrivateSync sync)
        {
            string pair = sync.ReplayPairingId;
            string queuedDevice = null, queuedGame = null;
            sync.ReplayFileQueued += (device, game, watchedWriteUtc) => { queuedDevice = device; queuedGame = game; };
            Check(!String.IsNullOrEmpty(pair) && sync.QueueReplay(Other,pair,"invalid fixture") == null &&
                sync.QueueReplay(Owner,null,"invalid fixture") == null && sync.QueueReplay(Owner,"stale-pair","invalid fixture") == null,
                "Stale account or pairing was accepted.");
            string fixture = Fixture(1500,true);
            Check(sync.QueueReplay(Owner,pair,fixture) == "Positions queued for sync." && sync.QueueReplay(Owner,pair,fixture) != null,
                "Expected idempotent replay handoff on the verified pairing.");
            Check(queuedDevice == null, "A file without a match ID was attributed to an autosave request.");
            var serializer = new JavaScriptSerializer();
            var header = serializer.Deserialize<Row>(fixture);
            string match = Guid.NewGuid().ToString("D");
            header["matchGuid"] = match;
            var identified = serializer.Serialize(header);
            Guid gameKey;
            Check(sync.QueueReplay(Owner,pair,identified) != null && queuedDevice == pair &&
                Guid.TryParse(queuedGame,out gameKey) && gameKey.ToString("D") != match,
                "The verified positions-only replay failed to report a private match key to the local save status.");
            sync.SetOwner(Other);
            queuedDevice = null;
            Check(sync.ReplayPairingId == null && sync.QueueReplay(Owner,pair,identified) == null && queuedDevice == null,
                "Revoked pairing could still queue a replay.");
        }
    }
}
