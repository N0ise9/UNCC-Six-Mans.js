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
            string active = null;
            var capture = new MatchCapture(Path.Combine(root,"captures","matches"), r=>{}, s=>{}, (id,n,json)=>{},
                null, (p,key) => active = key);
            var player = new Json {{"PrimaryId",Owner},{"Name","Fixture"},{"TeamNum",0},{"bHasCar",true}};
            var game = new Json {{"TimeSeconds",300},{"bReplay",false},{"bHasWinner",false}};
            var frame = new Json {{"Game",game},{"Players",new object[]{player}}};
            Action<string> emit = kind => capture.Process(new Json {{"Event",kind},{"Data",frame}},Owner);
            Action<int> tick = sec => {game["TimeSeconds"]=sec; emit("UpdateState");};
            try
            {
                emit("CountdownBegin"); tick(300); tick(299);
                Check(active == null,"Requested a shortcut during kickoff.");
                emit("RoundStarted"); tick(299); tick(298);
                string first = active;
                Check(first != null,"Live owner with an advancing clock did not qualify.");
                game["bReplay"] = true; tick(297);
                Check(active == null,"Requested a shortcut in a goal replay.");
                game["bReplay"] = false;
                emit("MatchPaused"); tick(296); tick(295);
                Check(active == null,"Requested a shortcut in a paused match.");
                emit("MatchUnpaused"); tick(295); tick(294);
                Check(active == first,"Resume lost the match's identity.");
                player["TeamNum"]=255; tick(293);
                Check(active == null,"Spectator team was accepted.");
                player["TeamNum"]=0; player["bHasCar"]=false; tick(292); tick(291);
                Check(active == null,"A player without a car qualified.");
                player["bHasCar"]=true; game["bHasTarget"]=true;
                game["Target"]=new Json {{"Name","Another player"},{"TeamNum",1},{"Shortcut",3}};
                tick(290); tick(289);
                Check(active == null,"Someone else's spectator target qualified.");
                game.Remove("bHasTarget"); tick(289); tick(288);
                Check(active == first,"The active owner was not restored.");
                emit("GoalScored"); tick(287); tick(286);
                Check(active == null,"Requested a shortcut after a goal.");
                emit("RoundStarted"); tick(286); tick(285);
                Check(active == first,"A fresh kickoff became a different match.");
                emit("ReplayCreated"); tick(284); tick(283);
                Check(active == null,"Requested a shortcut watching a saved replay.");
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
            Func<Keys,Func<bool>,CancellationToken,bool> key = (k,allowed,stop) => {
                attempts++;
                if (!focused || !allowed() || stop.IsCancellationRequested) return false;
                sent++;
                return true;
            };
            using (var scheduler = new ReplaySaveScheduler(root,()=>pair,setting,key,0))
            {
                Action<string> tick = id => {scheduler.Observe(Owner,id); scheduler.Completion.GetAwaiter().GetResult();};
                tick(match);
                Check(attempts == 0,"Unpaired device generated input.");
                pair="first"; tick(match);
                Check(attempts == 1 && sent == 0 && scheduler.LastShortcutUtc(pair) == null,"Foreground skip was marked delivered.");
                focused=true; tick(match); tick(match); scheduler.Observe(null,null); tick(match);
                Check(sent == 1 && scheduler.LastShortcutUtc(pair).HasValue && !scheduler.LastShortcutUtc("another").HasValue,
                    "Repeated frames/reconnect delivered the same match twice or leaked another pairing's status.");
                binding=Keys.None; tick(next);
                Check(sent == 1,"Disabled save preference generated input.");
            }
            using (var resumed = new ReplaySaveScheduler(root,()=>pair,setting,key,0))
            {
                binding=Keys.F8;
                resumed.Observe(Owner,match); resumed.Completion.GetAwaiter().GetResult();
                Check(sent == 1,"Restart duplicated a successful shortcut.");
                resumed.Observe(Owner,next); resumed.Completion.GetAwaiter().GetResult();
                Check(sent == 2,"New game was suppressed by an older game's receipt.");
            }
            using (var started = new ManualResetEventSlim())
            using (var proceed = new ManualResetEventSlim())
            using (var scheduler = new ReplaySaveScheduler(root,()=>pair,setting,(k,allowed,stop) => {
                started.Set(); proceed.Wait(5000);
                return allowed() && !stop.IsCancellationRequested;
            },0))
            {
                string interrupted = Guid.NewGuid().ToString("D");
                scheduler.Observe(Owner,interrupted);
                Check(started.Wait(3000),"Test hold did not start.");
                pair="other";
                proceed.Set(); scheduler.Completion.GetAwaiter().GetResult();
                Check(!scheduler.LastShortcutUtc("first").HasValue && Directory.GetFiles(
                    Path.Combine(root,"replay-shortcuts"),Guid.Parse(interrupted).ToString("N")+".sent").Length == 0,
                    "Pairing change failed to release an incomplete shortcut.");
                scheduler.Stop(); scheduler.Observe(Owner, next);
                Check(!scheduler.LastShortcutUtc("other").HasValue,"Stopped scheduler delivered input.");
            }
        }
    }
}
