using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Web.Script.Serialization;
using Json = System.Collections.Generic.Dictionary<string,object>;

namespace NormCompanion
{
    internal static partial class TrayUiTests
    {
        private static void CheckSeriesCapture(string directory)
        {
            const string a = "Steam|76561198000000000|0", b = "Steam|76561198000000001|0";
            const string c = "Epic|00112233445566778899aabbccddeeff|0", d = "Steam|76561198000000003|0";
            const string post = "123456789012345678", game = "abcd1234-abcd-1234-abcd-1234abcd1234";
            Expect(ContextGeometry.WalkthroughTag(game,ContextGeometry.WalkthroughAccount("XboxOne|000123|0"))==
                "2f6e71d7dd42e855609588595ffc38f38a179691453123143c8df443dc4be6b3" &&
                ContextGeometry.WalkthroughTag(game,ContextGeometry.WalkthroughAccount("PS5|456|0"))==
                "ca9ead313d5c932c56226867eb831a38fca8f7da2550ec03db078f23532e0b65" &&
                ContextGeometry.WalkthroughTag(game,ContextGeometry.WalkthroughAccount(c.ToUpperInvariant().Replace("EPIC","Epic")))==
                "8acee61f35d54c0dfd402bcaf27c2a2853f7c06fa6be9e4f9460c18d205e4521" &&
                new[]{"Local|123|0","PS4|displayName|0","Xbox|123|1","Xbox|0|0","Unknown|123|0"}.All(id=>ContextGeometry.WalkthroughAccount(id)==null),
                "Walkthrough tags use canonical platform account numbers and only the primary seat");
            var start = new DateTime(2026,12,9,17,0,0,DateTimeKind.Utc);
            var grant = new Json {{"series",post},{"openedAt",start.AddMinutes(-1).ToString("o")},{"closedAt",null},
                {"teams",new[] {new[]{a,b},new[]{c,d}}}};
            var grants = SeriesScope.Parse(new[]{grant},a);
            Expect(grants.Length==1 && grants[0].Players.SequenceEqual(new[]{a,b,c,d}), "Preserve authorized slot order");
            Expect(SeriesScope.Parse(new[]{grant},"Steam|76561198000000009|0").Length==0 &&
                SeriesScope.Canonical(c.Replace("aabb","AABB"))==c, "Restrict scopes to the paired account");
            Expect(SeriesScope.Canonical(c.Substring(0,c.Length-1)+"1")==null,"Reject guest seat");
            Expect(SeriesScope.Canonical("XboxOne|12345|0")=="XboxOne|12345|0" &&
                SeriesScope.Canonical("just a name")==null && SeriesScope.Canonical("Epic|displayname|0")==null &&
                SeriesScope.Canonical("Steam|12345|0")==null &&
                SeriesScope.Canonical("SplitScreen|123|0")==null,"Require a full supported primary account");
            int[] order;
            Expect(!grants[0].Order(new[]{a,b,c,c},new[]{0,0,1,1},out order),"A duplicate cannot fill a missing position");
            var partial = new Json(grant);
            partial["teams"]=new[] {new string[]{null,a},new string[]{b,null}};
            var guestGrant=SeriesScope.Parse(new[]{partial},a).Single();
            Expect(guestGrant.HasGuests && guestGrant.Digests[0]==null && guestGrant.Digests[3]==null &&
                !guestGrant.Order(new[]{d,a,b,c},new[]{0,0,1,1},out order),"Unknown members have no identity and cannot enable live series capture");
            partial["teams"]=new[]{new[]{"invalid",a},new[]{b,c}};
            Expect(SeriesScope.Parse(new[]{partial},a).Length==0,"Malformed links cannot be interpreted as anonymous consent");
            partial["teams"]=grant["teams"];
            partial["linkedSince"]=new[]{new[]{start.ToString("o"),start.AddMinutes(1).ToString("o")},new[]{start.ToString("o"),start.ToString("o")}};
            var late=SeriesScope.Parse(new[]{partial},a).Single();
            Expect(!late.FullAt(start) && late.AtReplayStart(start,a).Players[1]==null && late.AtReplayStart(start,b)==null &&
                late.FullAt(start.AddMinutes(1)),"An account linked midseries may only be identified in subsequent games");
            var records = new List<Json>();
            var ordinary = new List<Json>();
            var personal = new List<string>();
            var capture = new MatchCapture(Path.Combine(directory,"series-roster"), r=>{}, s=>{},
                (id,seq,row)=>personal.Add(row),Path.Combine(directory,"series-key.dpapi"));
            capture.SeriesScopes = (id,guid,witnessed) => grants;
            capture.ContextGeneration = id => 9;
            string captureId=null;
            capture.ContextFrame = (id,row,who,stamp) => { if (stamp==9 && who==a) {captureId=id;ordinary.Add(row);} };
            capture.SeriesFrame = (id,seq,row,who) => {
                Expect(who==a && Guid.Parse(id)!=Guid.Empty && seq>0,"Preserve the paired capture identity");
                records.Add(row);
            };
            var serializer = new JavaScriptSerializer();
            Func<string,int,int,Json> car = (id,side,goals) => new Json {
                {"PrimaryId",id},{"TeamNum",side},{"Name","private display name"},{"Goals",goals},{"Boost",0}
            };
            var cars = new[]{car(c,0,3),car(b,1,2),car(d,0,4),car(a,1,1)};
            cars[0]["Location"]=new Json {{"X",300},{"Y",10},{"Z",17},{"Name","hidden"}};
            cars[1]["Position"]=new Json {{"X",400},{"Y",100},{"Z",25}};
            cars[3]["Location"]=new Json {{"X",15},{"Y",10},{"Z",25}};
            Action<Json[],int,bool> state = (items,second,finished) => capture.Process(new Json {
                {"Event","UpdateState"},{"Data",new Json {{"MatchGuid",game},{"Players",items},
                {"Game",new Json {{"PlaylistId",6},{"bHasWinner",finished},{"bReplay",false},{"TimeSeconds",60}}}}}
            },a,start.AddSeconds(second));
            var bot=car("Xbox|123|0",1,9);
            bot["bBot"]=true;
            capture.Process(new Json {{"Event","RoundStarted"},{"Data",new Json {{"MatchGuid",game}}}},a,start);
            state(new[]{cars[3],bot,car("PS4|456|1",0,3),car("Epic|displayname|0",0,3)},0,false);
            Expect(ordinary.Count==1 && !serializer.Serialize(ordinary[0]).Contains("walkthroughTag"),
                "Bots, split seats and display names remain anonymous in live walkthroughs");
            Expect(records.Count==0,"Connecting during a game cannot qualify a series by observation time alone");
            capture.Process(new Json {{"Event","MatchCreated"},{"Data",new Json {{"MatchGuid",game}}}},a,start);
            capture.Process(new Json {{"Event","RoundStarted"},{"Data",new Json {{"MatchGuid",game}}}},a,start);
            state(cars.Take(3).ToArray(),0,false);
            state(cars.Concat(new[]{car("Steam|76561198000000005|0",0,77)}).ToArray(),1,false);
            var wrong=(Json[])cars.Clone(); wrong[0]=car(c,1,3);
            state(wrong,2,false);
            Expect(records.Count==0,"Partial, substituted or incorrectly sided lobbies must stay personal");
            state(cars,3,false);
            state(cars,3,false);
            string regular=serializer.Serialize(ordinary.Last());
            var opponents=(Json[])ordinary.Last()["opponents"];
            Expect(opponents.Any(p=>Object.Equals(p["walkthroughTag"],ContextGeometry.WalkthroughTag(captureId,c))) &&
                opponents.Any(p=>Object.Equals(p["walkthroughTag"],ContextGeometry.WalkthroughTag(captureId,d))) &&
                ((Json[])ordinary.Last()["teammates"]).Single()["walkthroughTag"].Equals(ContextGeometry.WalkthroughTag(captureId,b)) &&
                !((Json)ordinary.Last()["self"]).ContainsKey("walkthroughTag"),"Only guests receive recording-specific exact account tags");
            Expect((int)ordinary.Last()["opponentSize"]==2 && opponents.Length==2 && opponents.Count(p=>p.ContainsKey("X"))==1 &&
                (int)ordinary.Last()["teamSize"]==2 && !regular.Contains("Steam|") && !regular.Contains("Epic|") &&
                regular.Contains("\"Goals\":3") && regular.Contains("\"Boost\":0") && regular.Contains("\"slot\":") &&
                !regular.Contains("hidden") && !regular.Contains("name"),"Ordinary frames preserve actual coverage and anonymous car measurements");
            var live=serializer.Serialize(records.Single());
            var key=SeriesScope.Digest("norm-series-game-v1",post,Guid.Parse(game).ToString("N"));
            Expect((string)records[0]["match"]==key && !live.Contains("Steam|") && !live.Contains("Epic|") &&
                !live.Contains("private display name") && !live.Contains("PrimaryId"),"Strip actor identity and free text from verified games");
            var roster=(List<Json>)records[0]["players"];
            for (int i=0;i<4;i++) Expect((int)roster[i]["Goals"]==i+1 && (string)roster[i]["id"]==grants[0].Digests[i] &&
                (int)roster[i]["slot"]==i && (int)roster[i]["TeamNum"]==(i<2 ? 1 : 0), "Match the full color-swapped roster");
            grants = new[]{grants[0],grants[0]};
            state(cars,4,false);
            grant["closedAt"]=start.AddSeconds(4).ToString("o");
            grants = SeriesScope.Parse(new[]{grant},a);
            state(cars,5,false);
            Expect(records.Count==1 && !grants[0].Contains(start,start.AddSeconds(5)), "Reject ambiguous or closed live grants");
            grant["closedAt"]=null;
            grants = SeriesScope.Parse(new[]{grant},a);
            state(cars,6,true);
            Expect(records.Count==2 && (bool)records[1]["complete"], "Send a confirmed final scoreboard once");
            capture.Finish("stopped",null,start.AddSeconds(7));
            Expect(!personal.Any(s=>s.Contains("private display name") || s.Contains("\"Goals\":4") || s.Contains("\"Goals\":77")),
                "Series participants and substitutes must stay out of the owner's ordinary recording");

            var replayCars = new List<Json>();
            for (int i=0;i<4;i++) replayCars.Add(new Json {{"TeamNum",i<2 ? 1 : 0},{"Score",0},{"Name","private display name"}});
            replayCars[1]["boostPickups"]=3;
            replayCars[1]["mechanics"]=new Json {{"AirDribble",1},{"PrivateField",24}};
            var replay = new[]{new Json {{"ms",950},{"players",replayCars},{"game",new Json {{"blueScore",0},{"Secret","xxxx"}}}}};
            try
            {
                ReplayUpload.SeriesFrames(serializer.Serialize(replay),guestGrant,Guid.Parse(game),Guid.NewGuid().ToString(),start,1000);
                throw new Exception("Anonymous series cannot be uploaded without private-game replay evidence.");
            }
            catch (InvalidDataException) { }
            replay[0]["privateMatch"]=true;
            var guestWire=Encoding.UTF8.GetString(ReplayUpload.SeriesFrames(serializer.Serialize(replay),guestGrant,Guid.Parse(game),
                Guid.NewGuid().ToString(),start,1000));
            Expect(guestWire.Contains("\"id\":null") && guestWire.Contains("\"privateMatch\":true") && !guestWire.Contains("private display name"),
                "Guest gameplay is admitted as a game-local slot without an account or display name");
            var output=Encoding.UTF8.GetString(ReplayUpload.SeriesFrames(serializer.Serialize(replay),grants[0],Guid.Parse(game),
                Guid.NewGuid().ToString(),start,1000));
            Expect(output.Contains(key) && output.Contains(grants[0].Digests[1]) && output.Contains("\"boostPickups\":3") &&
                output.Contains("\"AirDribble\":1") && !output.Contains("Secret") && !output.Contains("PrivateField") &&
                !output.Contains("private display name"),"Replays share the live match and player keys and preserve allowlisted evidence");
            replayCars[2]["TeamNum"]=1;
            try
            {
                ReplayUpload.SeriesFrames(serializer.Serialize(replay),grants[0],Guid.Parse(game),Guid.NewGuid().ToString(),start,1000);
                throw new InvalidOperationException("A malformed replay lineup reached the series queue");
            }
            catch (InvalidDataException) { }
            var savedLocal=new DateTime(2026,12,9,15,12,10,DateTimeKind.Unspecified);
            var savedUtc=TimeZoneInfo.ConvertTimeToUtc(savedLocal,TimeZoneInfo.Local);
            var meta=new Json {{"date","2026-12-09 15-12-10"}};
            DateTime replayStart;
            bool estimated;
            Expect(ReplayUpload.TrySeriesStart(meta,300000,DateTime.MinValue,true,savedUtc.AddSeconds(2),out replayStart,out estimated) &&
                estimated && replayStart==savedUtc.AddMinutes(-5),"Use corroborated original game-directory save time and duration");
            Expect(!ReplayUpload.TrySeriesStart(meta,300000,DateTime.MinValue,false,savedUtc,out replayStart,out estimated) &&
                !ReplayUpload.TrySeriesStart(meta,300000,DateTime.MinValue,true,savedUtc.AddHours(1),out replayStart,out estimated),
                "A copied replay or a foreign clock cannot grant access through a timezone-less date");
            Expect(ReplayUpload.TrySeriesStart(meta,300000,start,false,savedUtc.AddHours(1),out replayStart,out estimated) &&
                replayStart==start && !estimated,"The same observed GUID restores an independent game start after restart");
        }
    }
}
