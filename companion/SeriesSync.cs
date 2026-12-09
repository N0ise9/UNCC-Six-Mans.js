using System;
using System.Collections.Generic;
using System.Collections;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using Json = System.Collections.Generic.Dictionary<string, object>;

namespace NormCompanion
{
    internal sealed class PendingSeriesException : IOException
    {
        internal readonly DateTime RetryAt;
        internal PendingSeriesException(DateTime due) { RetryAt = due; }
    }
    internal sealed class ContextSettingChangedException : OperationCanceledException { }

    public sealed partial class PrivateSync
    {
        private static string StartExtension(Device active, Guid game)
        {
            return "." + CaptureOutbox.StableId("series-start/" + active.Id + "/" + game.ToString("N")) + ".seriesstart";
        }

        internal SeriesScope[] ActiveSeriesScopes(string session, Guid game, DateTime? witnessed)
        {
            lock (gate)
            {
                var now = DateTime.UtcNow;
                if (!contextAllowed || device == null || disposed || device.Owner != owner) return new SeriesScope[0];
                seriesActivity = now.AddMinutes(2);
                if (scopeSession != session && !legacySeriesRelay && now >= scopesFetched.AddSeconds(60))
                    scopeRefresh = DateTime.MinValue;
                if (scopeSession != session && witnessed.HasValue)
                {
                    // Only the paired recorder's observed start and a device-specific opaque game key
                    // are saved. It can later corroborate a replay with no absolute start timestamp.
                    try { SaveDue(device,StartExtension(device,game),witnessed.Value); }
                    catch (IOException) { }
                    catch (UnauthorizedAccessException) { }
                }
                scopeSession = session;
                return scopesValidThrough >= now ? seriesScopes : new SeriesScope[0];
            }
        }

        private async Task RefreshSeriesScopes(Device active, CancellationToken token)
        {
            lock (gate)
            {
                if (!contextAllowed || device != active || disposed || owner != active.Owner || seriesActivity < DateTime.UtcNow ||
                    scopeRefresh > DateTime.UtcNow) return;
                scopeRefresh = DateTime.UtcNow.AddSeconds(60);
            }
            try
            {
                using (var reply = await SendAsync(new Uri(active.Origin),"/v2/series/scopes",HttpMethod.Get,active.Token,null,token).ConfigureAwait(false))
                {
                    var current = new SeriesScope[0];
                    bool unsupported = reply.StatusCode == HttpStatusCode.NotFound || reply.StatusCode == HttpStatusCode.MethodNotAllowed;
                    if (!unsupported)
                    {
                        if (!reply.IsSuccessStatusCode) return;
                        var json = await ResponseJson(reply).ConfigureAwait(false);
                        object value;
                        if (!json.TryGetValue("scopes",out value)) return;
                        current = SeriesScope.Parse(value,active.Owner);
                    }
                    bool cleanup = false;
                    lock (gate)
                    {
                        if (!contextAllowed || device != active || disposed) return;
                        seriesScopes = current;
                        scopesFetched = DateTime.UtcNow;
                        legacySeriesRelay = unsupported;
                        if (DateTime.UtcNow >= lastStartCleanup)
                        {
                            lastStartCleanup = DateTime.UtcNow.AddDays(1);
                            cleanup = true;
                        }
                        scopesValidThrough = scopesFetched.AddSeconds(90);
                        if (unsupported) scopeRefresh = scopesValidThrough = scopesFetched.AddMinutes(15);
                        else if (!current.Any(s => !s.Closed.HasValue))
                            scopeRefresh = scopesValidThrough = scopesFetched.AddMinutes(3);
                    }
                    if (cleanup)
                        foreach (var file in Directory.EnumerateFiles(directory,active.Id + ".*.seriesstart"))
                            if (File.GetLastWriteTimeUtc(file) < DateTime.UtcNow.AddDays(-30)) File.Delete(file);
                }
            }
            catch (Exception ex)
            {
                if (!(ex is HttpRequestException || ex is OperationCanceledException || ex is FormatException ||
                    ex is ArgumentException || ex is IOException || ex is InvalidOperationException || ex is UnauthorizedAccessException)) throw;
            }
        }

        internal void QueueSeriesFrame(string session, int seq, Json record, string expectedOwner)
        {
            lock (gate)
            {
                if (!contextAllowed || device == null || queue == null || disposed || device.Owner != expectedOwner || expectedOwner != owner ||
                    scopesValidThrough < DateTime.UtcNow || !seriesScopes.Any(s => !s.Closed.HasValue && s.Post == (string)record["series"])) return;
                var line = new JavaScriptSerializer().Serialize(new {capture=session, seq, record});
                if (line.Length < 16384) queue.AppendSeries(session,line,DateTime.UtcNow);
            }
        }

        internal void ImportSeriesReplay(string player, string binding, string path, string personalJson, bool originalFolder, CancellationToken stop)
        {
            long generation;
            CancellationTokenSource work;
            lock (gate)
            {
                if (binding == null || binding != ReplayPairingId || player != owner) throw new OperationCanceledException();
                generation=ContextGeneration(binding);
                if (generation==0) throw new ContextSettingChangedException();
                work=CancellationTokenSource.CreateLinkedTokenSource(stop,contextTransfers.Token);
            }
            using (work)
            {
                try { ImportReplayContext(player,binding,path,personalJson,originalFolder,generation,work.Token); }
                catch (OperationCanceledException)
                {
                    if (!stop.IsCancellationRequested && generation!=ContextGeneration(binding)) throw new ContextSettingChangedException();
                    throw;
                }
                if (generation!=ContextGeneration(binding)) throw new ContextSettingChangedException();
            }
        }
        private void ImportReplayContext(string player,string binding,string path,string personalJson,bool originalFolder,long generation,CancellationToken stop)
        {
            var serializer = new JavaScriptSerializer { MaxJsonLength = 16 * 1024 * 1024, RecursionLimit = 12 };
            var personal = serializer.Deserialize<Json>(personalJson);
            object value;
            Guid matchId, replayId;
            if (!personal.TryGetValue("id",out value) || !Guid.TryParse(value as string,out replayId) || replayId == Guid.Empty ||
                !personal.TryGetValue("durationMs",out value) || !(value is int) || (int)value < 0) return;
            int duration = (int)value;
            personal.TryGetValue("matchGuid",out value);
            Guid.TryParse(value as string,out matchId);
            var capture = CaptureOutbox.StableId("saved-replay/" + player + "/" + replayId.ToString("N"));
            ImportPlayerContext(player,binding,path,personal,duration,matchId,capture,generation,stop);
            if (matchId == Guid.Empty || ContextGeneration(binding) != generation) return;
            DateTime start;
            bool estimated = false;
            Device active;
            lock (gate)
            {
                if (binding == null || binding != ReplayPairingId || player != owner) throw new OperationCanceledException();
                active = device;
                var observed = ReadDue(active,StartExtension(active,matchId));
                if (!ReplayUpload.TrySeriesStart(personal,duration,observed,originalFolder,File.GetLastWriteTimeUtc(path),out start,out estimated)) return;
                if (start<DateTime.UtcNow.AddDays(-30)) return;
                seriesActivity = DateTime.UtcNow.AddMinutes(2);
                var end = start.AddMilliseconds(duration);
                var settle = end.AddMinutes(3);
                var now = DateTime.UtcNow;
                bool due = scopesFetched < end || (now >= settle && now < end.AddMinutes(10) && scopesFetched < settle);
                if (!legacySeriesRelay && due && now >= scopesFetched.AddSeconds(60))
                    scopeRefresh = DateTime.MinValue;
            }
            RefreshSeriesScopes(active,stop).GetAwaiter().GetResult();
            SeriesScope[] candidates;
            bool historicalLookup, delayedGrant;
            lock (gate)
            {
                if (active != device || disposed) throw new OperationCanceledException();
                if (scopesValidThrough < DateTime.UtcNow)
                    throw new PendingSeriesException(scopeRefresh > DateTime.UtcNow.AddSeconds(5) ? scopeRefresh : DateTime.UtcNow.AddSeconds(5));
                candidates = seriesScopes.Where(s => s.Contains(start,start) && (!estimated || start.AddMinutes(-1)>=s.Opened)).ToArray();
                historicalLookup = candidates.Length == 0 && seriesScopes.Length == 12 &&
                    start >= DateTime.UtcNow.AddDays(-30) && start <= DateTime.UtcNow;
                // Give the bot time to publish a freshly opened (or just finished) series. Normal
                // uploads already have durable, idempotent queue receipts before this optional pass.
                var end = start.AddMilliseconds(duration);
                delayedGrant = !legacySeriesRelay && end <= DateTime.UtcNow.AddMinutes(1) && DateTime.UtcNow < end.AddMinutes(3);
                if (candidates.Length==0 && !legacySeriesRelay && !historicalLookup && DateTime.UtcNow>=end.AddMinutes(3) &&
                    DateTime.UtcNow<end.AddMinutes(10) && scopesFetched<end.AddMinutes(3))
                    throw new PendingSeriesException(DateTime.UtcNow.AddSeconds(60));
            }
            if (historicalLookup)
            {
                try { candidates = HistoricalSeriesScopes(active,start,stop).GetAwaiter().GetResult()
                    .Where(s => !estimated || start.AddMinutes(-1)>=s.Opened).ToArray(); }
                catch (HttpRequestException ex) { throw new IOException("Historical series lookup unavailable.",ex); }
            }
            if (candidates.Length == 0 && delayedGrant) throw new PendingSeriesException(start.AddMilliseconds(duration).AddMinutes(3));
            byte[] candidate = null;
            bool guests = false;
            foreach (var grant in candidates)
            {
                if (ContextGeneration(binding) != generation) return;
                var scope = grant.AtReplayStart(start,player);
                if (scope == null) continue;
                int maxMs = Math.Min(duration,(int)Math.Min(Int32.MaxValue,((scope.Closed ?? DateTime.UtcNow)-start).TotalMilliseconds));
                if (maxMs < 0) continue;
                var input = serializer.Serialize(new {teams=scope.Teams, match=matchId.ToString("N"), maxMs, duration});
                string json = ReplayReader.Read(input,path,stop);
                if (json == null) continue;
                var bytes = ReplayUpload.SeriesFrames(json,scope,matchId,capture,start,maxMs);
                if (bytes == null) continue;
                if (candidate != null) return; // Two indistinguishable open series cannot be attributed.
                candidate = bytes;
                guests = scope.HasGuests;
            }
            if (candidate == null) return;
            lock (gate)
            {
                if (binding != ReplayPairingId || active != device || queue == null) throw new OperationCanceledException();
                if (ContextGeneration(binding) != generation) return;
                queue.QueueSeriesReplay(capture,candidate,guests);
            }
        }

        private async Task<SeriesScope[]> HistoricalSeriesScopes(Device active, DateTime start, CancellationToken token)
        {
            var path = "/v2/series/scopes?at=" + Uri.EscapeDataString(start.ToString("yyyy-MM-ddTHH:mm:ss.fffZ",CultureInfo.InvariantCulture));
            using (var reply = await SendAsync(new Uri(active.Origin),path,HttpMethod.Get,active.Token,null,token).ConfigureAwait(false))
            {
                if (!reply.IsSuccessStatusCode) throw new IOException("Historical series lookup unavailable.");
                var json = await ResponseJson(reply).ConfigureAwait(false);
                object value;
                if (!json.TryGetValue("scopes",out value)) throw new IOException("Invalid historical series response.");
                return SeriesScope.Parse(value,active.Owner).Where(s => s.Contains(start,start)).ToArray();
            }
        }
    }

    internal static partial class ReplayUpload
    {
        internal static string SeriesMetadata(string json)
        {
            var serializer = new JavaScriptSerializer { MaxJsonLength=16*1024*1024, RecursionLimit=12 };
            var decoded = serializer.Deserialize<Json>(json);
            Guid game;
            if ((!Guid.TryParse(Field(decoded,"matchGuid") as string,out game) || game==Guid.Empty) &&
                (!Guid.TryParse(Field(decoded,"id") as string,out game) || game==Guid.Empty)) return null;
            var metadata = new Json();
            foreach (string key in new[]{"matchGuid","id","durationMs","startEpoch","date"})
                if (Field(decoded,key)!=null) metadata[key]=decoded[key];
            return serializer.Serialize(metadata);
        }
        internal static bool TrySeriesStart(Json personal, int duration, DateTime witnessed, bool originalFolder,
            DateTime modifiedUtc, out DateTime start, out bool estimated)
        {
            estimated = false;
            if (Field(personal,"startEpoch") != null) { start = Start(personal,duration); return true; }
            start = witnessed;
            if (witnessed != DateTime.MinValue) return true;
            // Legacy Date is a local save time without a timezone. Only an original game-directory
            // replay whose independent filesystem timestamp corroborates that local time is eligible.
            if (!originalFolder || duration<=0) return false;
            DateTime saved;
            if (!TrySavedLocal(personal,out saved) || TimeZoneInfo.Local.IsAmbiguousTime(saved) || TimeZoneInfo.Local.IsInvalidTime(saved)) return false;
            var generated = TimeZoneInfo.ConvertTimeToUtc(saved,TimeZoneInfo.Local);
            if (Math.Abs((modifiedUtc-generated).TotalSeconds)>60) return false;
            start = generated.AddMilliseconds(-duration);
            estimated = true;
            return true;
        }
        internal static byte[] SeriesFrames(string json, SeriesScope scope, Guid matchId, string capture, DateTime start, int maxMs)
        {
            var serializer = new JavaScriptSerializer { MaxJsonLength=16*1024*1024, RecursionLimit=12 };
            var frames = serializer.DeserializeObject(json) as IList;
            if (frames == null || frames.Count == 0 || frames.Count > 21602) return null;
            string key = SeriesScope.Digest("norm-series-game-v1",scope.Post,matchId.ToString("N"));
            using (var buffer = new MemoryStream())
            using (var writer = new StreamWriter(buffer,new System.Text.UTF8Encoding(false),65536,true))
            {
                long previous = -1;
                for (int n=0; n<frames.Count; n++)
                {
                    var frame = frames[n] as Json;
                    long ms = Integer(Field(frame,"ms"),0,maxMs);
                    var cars = Field(frame,"players") as IList;
                    if (ms <= previous || cars == null || cars.Count != scope.Players.Length ||
                        (scope.HasGuests && !Object.Equals(Field(frame,"privateMatch"),true)))
                        throw new InvalidDataException("Invalid roster recording.");
                    previous = ms;
                    var players = new List<Json>();
                    int firstTeam = -1;
                    for (int slot=0; slot<cars.Count; slot++)
                    {
                        var raw = cars[slot] as Json;
                        int team = (int)Integer(Field(raw,"TeamNum"),0,1);
                        if (slot==0) firstTeam=team;
                        if (team != (slot<scope.Teams[0].Length ? firstTeam : 1-firstTeam))
                            throw new InvalidDataException("Invalid series sides.");
                        var car = new Json {{"slot",slot},{"id",scope.Digests[slot]},{"TeamNum",team}};
                        foreach (string field in new[] {"Score","Goals","Assists","Saves","Shots","Boost","boostPickups","Throttle","Steer","CameraPitch","CameraYaw"})
                            if (Field(raw,field)!=null) car[field]=Integer(raw[field],0,field=="Boost" ? 100 : 10000000);
                        if (Field(raw,"Speed")!=null)
                        {
                            double speed=Convert.ToDouble(raw["Speed"],CultureInfo.InvariantCulture);
                            if (speed>=0 && speed<=1000) car["Speed"]=speed;
                        }
                        var observed=Field(raw,"mechanics") as Json;
                        if (observed!=null)
                        {
                            var counts=new Json();
                            foreach (string field in new[]{"AirDribble","DoubleTouch","Whiff","OwnGoal","Flick","Wavedash","HalfFlip","SpeedFlip","FlipReset"})
                                if (Field(observed,field)!=null) counts[field]=Integer(observed[field],0,100000);
                            if (counts.Count>0) car["mechanics"]=counts;
                        }
                        foreach (string field in new[] {"Location","Velocity","AngularVelocity","Rotation","DodgeImpulse","DodgeTorque"})
                            if (Field(raw,field)!=null) car[field]=Vector(raw[field],field=="Rotation");
                        foreach (string field in new[] {"Jump","DoubleJump","Dodge"})
                            if (Field(raw,field) is bool) car[field]=raw[field];
                        players.Add(car);
                    }
                    var game = new Json();
                    var context = Field(frame,"game") as Json;
                    foreach (string field in new[] {"TimeSeconds","blueScore","orangeScore"})
                        if (Field(context,field)!=null) game[field]=Integer(context[field],0,100000);
                    foreach (string field in new[] {"BallLocation","BallVelocity"})
                        if (Field(context,field)!=null) game[field]=Vector(context[field],false);
                    var record = new Json {{"kind","seriesFrame"},{"source","replay"},{"series",scope.Post},{"match",key},
                        {"utc",start.AddMilliseconds(ms).ToString("o",CultureInfo.InvariantCulture)},{"startedAt",start.ToString("o",CultureInfo.InvariantCulture)},
                        {"players",players},{"game",game}};
                    if (scope.HasGuests) record["privateMatch"] = true;
                    if (Object.Equals(Field(frame,"complete"),true)) record["complete"]=true;
                    writer.Write(serializer.Serialize(new {capture,seq=n,record})); writer.Write('\n');
                    if (buffer.Length > CaptureOutbox.MaxRaw) throw new InvalidDataException("Series recording exceeds sync limit.");
                }
                writer.Flush();
                if (buffer.Length > CaptureOutbox.MaxRaw) throw new InvalidDataException("Series recording exceeds sync limit.");
                return buffer.ToArray();
            }
        }
    }
}
