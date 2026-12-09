using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Web.Script.Serialization;

namespace NormCompanion
{
    internal static partial class ReplayUpload
    {
        private static byte[] Coaching(IList rows, string capture, object matchGuid, DateTime start,
            bool exactStart, long duration, JavaScriptSerializer serializer)
        {
            if (rows == null || rows.Count == 0) return null;
            if (rows.Count > 16000) throw new InvalidDataException("Too many replay coaching events.");
            var anchor = new Dictionary<string,object> {{"event","start"},{"exactStart",exactStart}};
            Guid shared;
            if (Guid.TryParse(matchGuid as string,out shared) && shared != Guid.Empty)
            {
                // Join recordings only for shared-game analysis on the bot. No replay or account ID is published.
                using (var hash = SHA256.Create())
                    anchor["sharedGame"] = BitConverter.ToString(hash.ComputeHash(Encoding.UTF8.GetBytes(
                        "norm/coaching/match/v1\0" + shared.ToString("D")))).Replace("-","").ToLowerInvariant();
            }
            using (var buffer = new MemoryStream())
            using (var writer = new StreamWriter(buffer,new UTF8Encoding(false),8192,true))
            {
                Action<IDictionary<string,object>,long,int> write = (record,ms,index) => {
                    record["kind"] = "replayCoach";
                    record["utc"] = start.AddMilliseconds(ms).ToString("O",CultureInfo.InvariantCulture);
                    record["ms"] = ms;
                    writer.WriteLine(serializer.Serialize(new { capture,seq=1000000000+index,record }));
                };
                // Linux and Windows consumers share the same canonical line framing.
                writer.NewLine = "\n";
                write(anchor,0,0);
                long previous = -1;
                for (int i=0; i<rows.Count; i++)
                {
                    var row = rows[i] as IDictionary<string,object>;
                    long ms = Integer(Field(row,"ms"),0,duration);
                    if (ms < previous) throw new InvalidDataException("Unordered coaching events.");
                    previous = ms;
                    string kind = Field(row,"event") as string;
                    var record = new Dictionary<string,object> {{"event",kind}};
                    if (kind == "clock")
                    {
                        record["seconds"] = Integer(Field(row,"seconds"),0,21600);
                        if (Field(row,"boost") != null) record["boost"] = Integer(row["boost"],0,100);
                        if (Field(row,"overtime") is bool) record["overtime"] = row["overtime"];
                    }
                    else
                    {
                        record["TeamNum"] = Integer(Field(row,"TeamNum"),0,1);
                        switch (kind)
                        {
                            case "touch":
                                record["Location"] = Vector(Field(row,"Location"),false);
                                if (Field(row,"nextTeam") != null) record["nextTeam"] = Integer(row["nextTeam"],0,1);
                                break;
                            case "shot":
                                if (Field(row,"Location") != null) record["Location"] = Vector(row["Location"],false);
                                if (Field(row,"scored") is bool) record["scored"] = row["scored"];
                                break;
                            case "goal": break;
                            case "pickup":
                                record["Location"] = Vector(Field(row,"Location"),false);
                                string pad = Field(row,"pad") as string;
                                if (pad != "big" && pad != "small") throw new InvalidDataException("Invalid replay pad size.");
                                record["pad"] = pad;
                                break;
                            case "kickoff":
                                string role = Field(row,"role") as string;
                                if (role!="taker" && role!="cheat" && role!="boost" && role!="other")
                                    throw new InvalidDataException("Invalid replay kickoff role.");
                                record["role"] = role;
                                foreach (string key in new[] {"nextTeam","nextShotTeam"})
                                    if (Field(row,key) != null) record[key] = Integer(row[key],0,1);
                                break;
                            default: throw new InvalidDataException("Invalid coaching event.");
                        }
                    }
                    write(record,ms,i+1);
                }
                writer.Flush();
                return buffer.ToArray();
            }
        }
    }
}
