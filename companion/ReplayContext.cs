using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using Json = System.Collections.Generic.Dictionary<string,object>;

namespace NormCompanion
{
    public sealed partial class PrivateSync
    {
        internal void QueueContextFrame(string capture,Json record,string player,long generation)
        {
            lock (gate)
            {
                if (queue == null || device == null || player != owner || generation <= 0 ||
                    ContextGeneration(device.Id) != generation) return;
                string line = new JavaScriptSerializer().Serialize(new {capture,record});
                if (line.Length < 16384) queue.AppendContext(capture,line,DateTime.UtcNow,Tagged(record));
            }
        }

        private void ImportPlayerContext(string player,string binding,string path,Json personal,
            int duration,Guid matchId,string capture,long generation,CancellationToken stop)
        {
            lock (gate)
            {
                if (ContextGeneration(binding) != generation || queue == null || queue.HasReplayContext(capture,CaptureOutbox.WalkthroughDemoRevision) ||
                    queue.HasReplayContext(capture,CaptureOutbox.ScoreboardDemoRevision)) return;
            }
            var start = ReplayUpload.Start(personal,duration);
            string input = new JavaScriptSerializer().Serialize(new {context=player,capture});
            var json = ReplayReader.Read(input,path,stop);
            if (json == null) return;
            var key = matchId == Guid.Empty ? null : MatchIdentity.Derive(Path.Combine(Path.GetDirectoryName(directory),
                "game-key.dpapi"),player,matchId.ToString("D"));
            bool tagged;
            var bytes = ReplayUpload.ContextFrames(json,capture,key,start,duration,out tagged,ReplayUpload.ContextRows.All);
            string revision;
            ReplayUpload.ContextRows rows;
            lock (gate)
            {
                if (ContextGeneration(binding)!=generation || queue==null || bytes.Length==0) return;
                revision=tagged ? CaptureOutbox.WalkthroughDemoRevision : CaptureOutbox.ScoreboardDemoRevision;
                rows=queue.MissingReplayContext(capture,tagged);
            }
            if (rows!=ReplayUpload.ContextRows.All) bytes=ReplayUpload.ContextFrames(json,capture,key,start,duration,out tagged,rows);
            lock (gate)
                if (ContextGeneration(binding)==generation && queue!=null && bytes.Length>0)
                    queue.QueueReplayContext(capture,bytes,revision);
        }
        internal static bool Tagged(Json record)
        {
            return new[]{"teammates","opponents"}.Any(field=>((IEnumerable)record[field]).Cast<Json>().Any(car=>car.ContainsKey("walkthroughTag")));
        }
    }

    internal static partial class ReplayUpload
    {
        internal static byte[] ContextFrames(string json,string capture,string key,DateTime start,int duration)
        {
            bool tagged;
            return ContextFrames(json,capture,key,start,duration,out tagged,ContextRows.All);
        }
        internal enum ContextRows { All, Demos, DemosAndScoreboard }
        internal static byte[] ContextFrames(string json,string capture,string key,DateTime start,int duration,out bool tagged,ContextRows rows)
        {
            tagged=false;
            var serializer = new JavaScriptSerializer {MaxJsonLength=16*1024*1024,RecursionLimit=12};
            var frames = serializer.DeserializeObject(json) as IList;
            if (frames == null || frames.Count>21601) throw new InvalidDataException("Invalid replay context.");
            using (var buffer = new MemoryStream())
            using (var writer = new StreamWriter(buffer,new UTF8Encoding(false),65536,true))
            {
                long previous = -1;
                foreach (var item in frames)
                {
                    var frame = item as Json;
                    long second = Integer(Field(frame,"second"),0,duration/1000);
                    long side = Integer(Field(frame,"selfTeam"),0,1);
                    long team = Integer(Field(frame,"teamSize"),1,8);
                    var final = Field(frame,"finalScoreboard") as Json;
                    bool opponentSizeKnown = Field(frame,"opponentSize") != null;
                    long others = opponentSizeKnown ? Integer(frame["opponentSize"],1,8) : 0;
                    var self = ContextGeometry.ObservedCar(Field(frame,"self"),false);
                    var mates = Field(frame,"teammates") as IList;
                    var opponents = Field(frame,"opponents") as IList;
                    if (second<=previous || self==null || mates==null || opponents==null ||
                        mates.Count>=team || opponents.Count>others || mates.Count+opponents.Count==0 ||
                        (!opponentSizeKnown && (final==null || final.ContainsKey("opponentSize"))))
                        throw new InvalidDataException("Invalid replay context geometry.");
                    previous=second;
                    var record = new Json {{"kind","playerContext"},{"source","replay"},{"second",second},
                        {"utc",start.AddSeconds(second).ToString("o",CultureInfo.InvariantCulture)},{"self",self},
                        {"selfTeam",side},{"teamSize",team}};
                    if (opponentSizeKnown) record["opponentSize"]=others;
                    foreach (var field in new[]{"teammates","opponents"})
                    {
                        var positions = (field=="teammates" ? mates : opponents).Cast<object>()
                            .Select(p=>ContextGeometry.ObservedCar(p,true)).ToArray();
                        if (positions.Any(p=>p==null)) throw new InvalidDataException("Invalid car position.");
                        record[field]=positions;
                    }
                    var ball=ContextGeometry.Position(Field(frame,"ball"));
                    if (ball!=null) record["ball"]=ball;
                    if (final != null) record["finalScoreboard"] = FinalScoreboard(final);
                    if (key!=null) record["gameKey"]=key;
                    // The reader emits a measured baseline and increment for each demolition. Keep both
                    // complete observations so an upgrade can enrich the existing second in place.
                    if (rows!=ContextRows.All && !(rows==ContextRows.DemosAndScoreboard && final!=null) &&
                        !HasDemoCount(self) && !((Json[])record["teammates"]).Any(HasDemoCount) &&
                        !((Json[])record["opponents"]).Any(HasDemoCount)) continue;
                    tagged=tagged || PrivateSync.Tagged(record);
                    writer.WriteLine(serializer.Serialize(new {capture,record}));
                    if (buffer.Length>CaptureOutbox.MaxRaw) throw new InvalidDataException("Replay context exceeds sync limit.");
                }
                writer.Flush();
                if (buffer.Length>CaptureOutbox.MaxRaw) throw new InvalidDataException("Replay context exceeds sync limit.");
                return buffer.ToArray();
            }
        }

        private static bool HasDemoCount(Json observation)
        {
            return Field(Field(observation,"car") as Json,"Demos")!=null;
        }

        private static Json FinalScoreboard(Json source)
        {
            var board = new Json {{"selfTeam",Integer(Field(source,"selfTeam"),0,1)},
                {"self",FinalCounters(Field(source,"self"))}};
            foreach (var side in new[]{"teammates","opponents"})
            {
                bool own = side=="teammates";
                string sizeKey = own ? "teamSize" : "opponentSize";
                var cars = Field(source,side) as IList;
                if (cars==null) throw new InvalidDataException("Invalid replay scoreboard roster.");
                if (own || source.ContainsKey(sizeKey) || cars.Count>0)
                {
                    long size = Integer(Field(source,sizeKey),1,8);
                    if (cars.Count>size-(own ? 1 : 0)) throw new InvalidDataException("Invalid replay scoreboard roster.");
                    board[sizeKey] = size;
                }
                board[side] = cars.Cast<object>().Select(FinalCounters).ToArray();
            }
            return board;
        }

        private static Json FinalCounters(object value)
        {
            var car=value as Json;
            var scores=new Json();
            foreach (string field in new[]{"Score","Goals","Assists","Saves","Shots"})
                if (Field(car,field)!=null) scores[field]=Integer(car[field],0,10000000);
            if (scores.Count==0) throw new InvalidDataException("Empty replay scoreboard.");
            return scores;
        }
    }
}
