using System;
using System.IO;
using System.Threading;
using System.Windows.Forms;
using Json = System.Collections.Generic.Dictionary<string, object>;

namespace NormCompanion
{
    internal static class ReplaySaveSchedulerTests
    {
        private const string Owner = "Steam|76561198000000000|0";
        private static void Check(bool ok, string message) { if (!ok) throw new InvalidOperationException(message); }

        internal static void Check(string root)
        {
            CheckMatchWindows(Path.Combine(root, "save-windows"));
            CheckScheduling(Path.Combine(root, "save-requests"));
        }

        private static void CheckMatchWindows(string root)
        {
            string active = null, observedGame = null;
            int records = 0, captures = 0, observedMatches = 0;
            var capture = new MatchCapture(Path.Combine(root,"captures","matches"), r=>{}, s=>{}, (id,n,json)=>{
                records++;
                if (n == 0) captures++;
            },
                null, (p,key) => active = key, (p,key) => {
                    Check(p == Owner && !String.IsNullOrEmpty(key), "Expected a match for the paired player.");
                    observedMatches++;
                    observedGame = key;
                });
            var player = new Json {{"PrimaryId",Owner},{"Name","Fixture"},{"TeamNum",0},{"bHasCar",true}};
            var game = new Json {{"PlaylistId",11},{"TimeSeconds",300},{"bReplay",false},{"bHasWinner",false}};
            var opponent = new Json {{"TeamNum",1}};
            var frame = new Json {{"Game",game},{"Players",new object[]{player,opponent}}};
            Action<string> emit = kind => capture.Process(new Json {{"Event",kind},{"Data",frame}},Owner);
            Action<int> tick = sec => {game["TimeSeconds"]=sec; emit("UpdateState");};
            try
            {
                game["bReplay"] = true;
                for (int seek = 0; seek < 2; seek++)
                {
                    emit("MatchCreated"); tick(248); tick(247); emit("MatchDestroyed");
                }
                Check(records == 0 && active == null && observedMatches == 0,"Opening or seeking in a saved replay created live telemetry.");
                emit("MatchCreated"); tick(230);
                Check(records == 0,"Reconnecting during a goal replay opened a live capture.");
                game["bReplay"] = false;
                emit("CountdownBegin");
                game.Remove("PlaylistId"); tick(300);
                game["PlaylistId"]=11; player["TeamNum"]=255; tick(300);
                Check(observedMatches == 0 && records == 0,"A neutral or spectator frame registered a match.");
                player["TeamNum"]=0; tick(300); tick(299);
                Check(active == null && observedMatches == 1,"The kickoff should register the match before it can request a shortcut.");
                emit("RoundStarted"); tick(299); tick(298);
                string first = active;
                Check(first != null && first == observedGame && observedMatches == 1,"Live owner with an advancing clock did not qualify for the same match.");
                game["bReplay"] = true; tick(297);
                Check(active == null && captures == 1,"A goal replay triggered a shortcut or split the live capture.");
                game["bReplay"] = false;
                emit("MatchPaused"); tick(296); tick(295);
                Check(active == null,"Requested a shortcut in a paused match.");
                emit("MatchUnpaused"); tick(295); tick(294);
                Check(active == first,"Resume lost the match's identity.");
                player["TeamNum"]=255; tick(293);
                Check(active == null,"Spectator team was accepted.");
                player["TeamNum"]=0; player["bHasCar"]=false; tick(292); tick(291);
                Check(active == null,"A player without a car qualified.");
                player.Remove("bHasCar"); tick(291); tick(290);
                Check(active == first,"A playing account's normal feed can omit the spectator-only bHasCar field.");
                player["bDemolished"]=true; tick(290); tick(289);
                Check(active == null,"A demolished player qualified with the car-presence field absent.");
                player.Remove("bDemolished"); player["bHasCar"]="invalid"; tick(289); tick(288);
                Check(active == null,"Malformed car presence was accepted as omitted.");
                player.Remove("bHasCar"); game["bHasTarget"]=true;
                game["Target"]=new Json {{"Name","Another player"},{"TeamNum",1},{"Shortcut",3}};
                tick(290); tick(289);
                Check(active == null,"Someone else's spectator target qualified.");
                player["Shortcut"]=4;
                var camera=new Json {{"Name","Fixture"},{"TeamNum",0},{"Shortcut",4}};
                game["Target"]=camera; tick(289); tick(288);
                Check(active == first,"The paired player's camera target was rejected.");
                camera["Name"]=""; camera["Shortcut"]=0; tick(288); tick(287);
                Check(active == first,"The documented empty spectator target blocked active owner play.");
                camera["PrimaryId"]="Steam|76561198000000001|0"; tick(287);
                Check(active == null,"A camera target with another player's ID was accepted as empty.");
                camera.Remove("PrimaryId"); camera.Remove("Name"); tick(287); tick(286);
                Check(active == null,"A malformed camera target was accepted as an empty target.");
                camera["Name"]=""; frame["Players"]=new object[]{player,opponent,
                    new Json {{"PrimaryId","Steam|76561198000000001|0"},{"Name","Fixture"},{"TeamNum",0},{"Shortcut",4}}};
                tick(286); tick(285);
                Check(active == null,"An ambiguous owner tuple was accepted for an empty camera target.");
                frame["Players"]=new object[]{player,opponent};
                game.Remove("bHasTarget"); tick(289); tick(288);
                Check(active == first,"The active owner was not restored.");
                emit("GoalScored"); tick(287); tick(286);
                Check(active == null,"Requested a shortcut after a goal.");
                emit("RoundStarted"); tick(286); tick(285);
                Check(active == first,"A fresh kickoff became a different match.");
                emit("ReplayCreated"); tick(284); tick(283);
                Check(active == null,"Requested a shortcut watching a saved replay.");
                emit("MatchDestroyed");

                foreach (int playlist in new[]{9,19,20,21,73})
                {
                    emit("MatchCreated"); game["PlaylistId"]=playlist;
                    int beforeTraining=records;
                    tick(0); tick(1); emit("RoundStarted"); tick(2);
                    game.Remove("PlaylistId"); tick(3); tick(4);
                    Check(active == null && observedMatches == 1 && records == beforeTraining,
                        "Training replaced the save target or reached a recording.");
                }
                emit("MatchCreated"); game["PlaylistId"]=6; emit("RoundStarted"); tick(300); tick(299);
                Check(active != null && active != first && active == observedGame && observedMatches == 2,
                    "A private match after training failed to acquire a new save target.");
            }
            finally { capture.Finish("stopped",null); }
        }

        private static void CheckScheduling(string root)
        {
            string match = Guid.NewGuid().ToString("D"), next = Guid.NewGuid().ToString("D");
            string pair = null;
            Keys binding = Keys.Back;
            bool focused = false;
            int attempts = 0, sent = 0;
            Func<string,string,Keys> setting = (p,d) => p == Owner && d == pair ? binding : Keys.None;
            Func<Keys,Func<bool>,CancellationToken,ReplayShortcutResult> key = (k,allowed,stop) => {
                attempts++;
                if (!focused) return ReplayShortcutResult.NoGameWindow;
                if (!allowed() || stop.IsCancellationRequested) return ReplayShortcutResult.Interrupted;
                sent++;
                return ReplayShortcutResult.Sent;
            };
            using (var scheduler = new ReplaySaveScheduler(root,()=>pair,setting,key,0))
            {
                Action<string> tick = id => {scheduler.Observe(Owner,id); scheduler.Completion.GetAwaiter().GetResult();};
                tick(match);
                Check(attempts == 0,"Unpaired device generated input.");
                pair="first"; scheduler.RecordMatchSeen(Owner, match);
                Check(scheduler.LastStatus(pair).Stage == ReplaySaveScheduler.SaveStage.Seen, "A match with no eligible window disappeared.");
                tick(match);
                var waiting = scheduler.LastStatus(pair);
                Check(attempts == 1 && sent == 0 && waiting != null && waiting.Game == match &&
                    waiting.Stage == ReplaySaveScheduler.SaveStage.NoGameWindow,"The missing game window was not reported.");
                tick(match);
                Check(scheduler.LastStatus(pair).AtUtc == waiting.AtUtc,"An identical retry rewrote the status.");
                focused=true; tick(match); tick(match); scheduler.Observe(null,null); tick(match);
                scheduler.RecordMatchSeen(Owner, match);
                Check(sent == 1 && scheduler.LastStatus(pair).Stage == ReplaySaveScheduler.SaveStage.Sent &&
                    scheduler.LastStatus("another") == null,
                    "Repeated frames/reconnect delivered the same match twice or leaked another pairing's status.");
                scheduler.RecordQueuedReplay("another",match);
                scheduler.RecordQueuedReplay(pair,next);
                scheduler.RecordQueuedReplay(pair,null);
                Check(scheduler.LastStatus("another")==null && scheduler.LastStatus(pair).Stage==ReplaySaveScheduler.SaveStage.Sent,
                    "Unrelated replay file or pairing was reported as a match.");
                binding=Keys.None; tick(next);
                Check(sent == 1,"Disabled save preference generated input.");
            }
            using (var resumed = new ReplaySaveScheduler(root,()=>pair,setting,key,0))
            {
                binding=Keys.F8;
                resumed.Observe(Owner,match); resumed.Completion.GetAwaiter().GetResult();
                Check(sent == 1 && resumed.LastStatus(pair).Stage==ReplaySaveScheduler.SaveStage.Sent,
                    "Restart duplicated a successful shortcut or lost its status.");
                Check(!resumed.BindingVerified(pair, Keys.Back), "A shortcut alone verified the binding.");
                resumed.RecordQueuedReplay(pair,match.ToUpperInvariant()); // Manual import.
                resumed.RecordQueuedReplay(pair,match,DateTime.UtcNow.AddDays(-1));
                resumed.RecordQueuedReplay(pair,next,DateTime.UtcNow);
                resumed.RecordQueuedReplay("another",match,DateTime.UtcNow);
                Check(!resumed.BindingVerified(pair, Keys.Back), "Manual, old, or unrelated replays verified the binding.");
                resumed.RecordQueuedReplay(pair,match,DateTime.UtcNow);
                Check(resumed.BindingVerified(pair, Keys.Back) && !resumed.BindingVerified(pair, Keys.F8) &&
                    !resumed.BindingVerified("another", Keys.Back), "Verification was lost or credited to the wrong key or pairing.");
                var verified = resumed.LastStatus(pair);
                Check(verified.Stage==ReplaySaveScheduler.SaveStage.Queued,"A matching file discovered after restart was not recognized.");
                resumed.RecordQueuedReplay(pair,match);
                Check(resumed.LastStatus(pair).AtUtc==verified.AtUtc,"Reimporting replaced the original queue timestamp.");
                resumed.Observe(Owner,next); resumed.Completion.GetAwaiter().GetResult();
                Check(sent == 2,"New game was suppressed by an older game's receipt.");
                resumed.RecordQueuedReplay(pair,match);
                Check(resumed.LastStatus(pair).Game==next && resumed.LastStatus(pair).Stage==ReplaySaveScheduler.SaveStage.Sent,
                    "A late import changed the result for the newer match.");
            }
            using (var started = new ManualResetEventSlim())
            using (var proceed = new ManualResetEventSlim())
            using (var scheduler = new ReplaySaveScheduler(root,()=>pair,setting,(k,allowed,stop) => {
                started.Set(); proceed.Wait(5000);
                return allowed() && !stop.IsCancellationRequested ? ReplayShortcutResult.Sent : ReplayShortcutResult.Interrupted;
            },0))
            {
                string interrupted = Guid.NewGuid().ToString("D");
                scheduler.Observe(Owner,interrupted);
                Check(started.Wait(3000),"Test hold did not start.");
                pair="other";
                proceed.Set(); scheduler.Completion.GetAwaiter().GetResult();
                Check(scheduler.LastStatus("first").Game==interrupted && scheduler.LastStatus("first").Stage==ReplaySaveScheduler.SaveStage.Interrupted && Directory.GetFiles(
                    Path.Combine(root,"replay-shortcuts"),Guid.Parse(interrupted).ToString("N")+".sent").Length == 0,
                    "Pairing change failed to release an incomplete shortcut.");
                scheduler.Stop(); scheduler.Observe(Owner, next);
                Check(scheduler.LastStatus("other")==null,"Stopped scheduler delivered input.");
            }
        }
    }
}
