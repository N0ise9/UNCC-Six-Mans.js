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
                if (line.Length < 16384) queue.AppendContext(capture,line,DateTime.UtcNow);
            }
        }

        private void ImportPlayerContext(string player,string binding,string path,Json personal,
            int duration,Guid matchId,string capture,long generation,CancellationToken stop)
        {
            lock (gate) if (ContextGeneration(binding) != generation || queue == null || queue.HasReplayContext(capture)) return;
            var start = ReplayUpload.Start(personal,duration);
            string input = new JavaScriptSerializer().Serialize(new {context=player});
            var json = ReplayReader.Read(input,path,stop);
            if (json == null) return;
            var key = matchId == Guid.Empty ? null : MatchIdentity.Derive(Path.Combine(Path.GetDirectoryName(directory),
                "game-key.dpapi"),player,matchId.ToString("D"));
            var bytes = ReplayUpload.ContextFrames(json,capture,key,start,duration);
            lock (gate)
                if (ContextGeneration(binding) == generation && queue != null && bytes.Length > 0)
                    queue.QueueReplayContext(capture,bytes);
        }
    }

    internal static partial class ReplayUpload
    {
        internal static byte[] ContextFrames(string json,string capture,string key,DateTime start,int duration)
        {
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
                    long team = Integer(Field(frame,"teamSize"),1,8), others = Integer(Field(frame,"opponentSize"),1,8);
                    var self = ContextGeometry.ObservedCar(Field(frame,"self"),false);
                    var mates = Field(frame,"teammates") as IList;
                    var opponents = Field(frame,"opponents") as IList;
                    if (second<=previous || self==null || mates==null || opponents==null ||
                        mates.Count>=team || opponents.Count>others || mates.Count+opponents.Count==0)
                        throw new InvalidDataException("Invalid replay context geometry.");
                    previous=second;
                    var record = new Json {{"kind","playerContext"},{"source","replay"},{"second",second},
                        {"utc",start.AddSeconds(second).ToString("o",CultureInfo.InvariantCulture)},{"self",self},
                        {"selfTeam",side},{"teamSize",team},{"opponentSize",others}};
                    foreach (var field in new[]{"teammates","opponents"})
                    {
                        var positions = (field=="teammates" ? mates : opponents).Cast<object>()
                            .Select(p=>ContextGeometry.ObservedCar(p,true)).ToArray();
                        if (positions.Any(p=>p==null)) throw new InvalidDataException("Invalid car position.");
                        record[field]=positions;
                    }
                    var ball=ContextGeometry.Position(Field(frame,"ball"));
                    if (ball!=null) record["ball"]=ball;
                    if (key!=null) record["gameKey"]=key;
                    writer.WriteLine(serializer.Serialize(new {capture,record}));
                    if (buffer.Length>CaptureOutbox.MaxRaw) throw new InvalidDataException("Replay context exceeds sync limit.");
                }
                writer.Flush();
                if (buffer.Length>CaptureOutbox.MaxRaw) throw new InvalidDataException("Replay context exceeds sync limit.");
                return buffer.ToArray();
            }
        }
    }
}
