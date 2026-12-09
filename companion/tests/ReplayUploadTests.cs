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
            string capture, duplicate, other;
            string fixture = Fixture(1500,true);
            byte[] bytes = ReplayUpload.Encode(Owner,fixture,out capture);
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
            var legacy = Lines(ReplayUpload.Encode(Owner,Fixture(1500,false),out duplicate));
            Check(Utc(legacy[0]) == localEnd.AddSeconds(-2).ToString("O",CultureInfo.InvariantCulture) &&
                Utc(legacy[1]) == localEnd.AddMilliseconds(-500).ToString("O",CultureInfo.InvariantCulture),
                "Replay header local save time or duration was ignored.");
            ReplayUpload.Encode(Other,fixture,out other);
            Check(capture == duplicate && capture != other, "Replay key was unstable or shared between players.");
            foreach (long offset in new long[]{-1,0,2001})
            {
                try { ReplayUpload.Encode(Owner,Fixture(offset,true),out other); }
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
        }

        internal static void CheckPaired(PrivateSync sync)
        {
            string pair = sync.ReplayPairingId;
            Check(!String.IsNullOrEmpty(pair) && !sync.QueueReplay(Other,pair,"invalid fixture") &&
                !sync.QueueReplay(Owner,null,"invalid fixture") && !sync.QueueReplay(Owner,"stale-pair","invalid fixture"),
                "Stale account or pairing was accepted.");
            string fixture = Fixture(1500,true);
            Check(sync.QueueReplay(Owner,pair,fixture) && sync.QueueReplay(Owner,pair,fixture),
                "Expected idempotent replay handoff on the verified pairing.");
            sync.SetOwner(Other);
            Check(sync.ReplayPairingId == null && !sync.QueueReplay(Owner,pair,fixture),
                "Revoked pairing could still queue a replay.");
        }
    }
}
