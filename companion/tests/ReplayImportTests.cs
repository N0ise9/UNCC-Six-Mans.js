using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;

namespace NormCompanion
{
    internal static class ReplayImportTests
    {
        internal static void Check(string fixture)
        {
            const string owner = "Steam|76561198012345678|0";
            string profile = Path.Combine(fixture,"replay-profile");
            string demos = Directory.CreateDirectory(Path.Combine(fixture,"demos")).FullName;
            string older = Replay(demos,"older",true), missing = Replay(demos,"another player",true);
            string slow = Replay(demos,"during identity change",true), fresh = Path.Combine(demos,"new.replay");
            string unavailable = Replay(demos,"retry after a read error",true);
            string device = "fixture-pair-a";
            int queued = 0, reads = 0, attempts = 0;
            using (var started = new ManualResetEventSlim())
            {
                Func<string,string,CancellationToken,string> read = (id,path,cancel) => {
                    Interlocked.Increment(ref reads);
                    if (id != owner) throw new Exception("Replay parser received the wrong account.");
                    if (path == unavailable && Interlocked.Increment(ref attempts) == 1)
                        throw new IOException("Temporary read failure");
                    if (path == slow)
                    {
                        started.Set();
                        cancel.WaitHandle.WaitOne(TimeSpan.FromSeconds(10));
                        cancel.ThrowIfCancellationRequested();
                    }
                    return path == missing ? null : "{}";
                };
                Func<string,string,string,string> queue = (id,pair,json) => {
                    if (id != owner || pair != device || json != "{}") throw new Exception("Handoff escaped original pairing.");
                    Interlocked.Increment(ref queued);
                    return "Scoreboard queued for sync.";
                };
                Func<ReplayImporter> open = () => new ReplayImporter(profile,new[]{demos},()=>owner,()=>device,
                    queue,read,TimeSpan.FromMilliseconds(50));
                using (var importer = open())
                {
                    importer.Refresh();
                    if (!importer.Available || !importer.Enabled) throw new Exception("New pairings must watch newly saved replays by default.");
                    Thread.Sleep(170);
                    if (reads != 0) throw new Exception("Turning on auto import read historical replays.");
                    importer.SelectFiles(new[]{older,missing});
                    Until(()=>Volatile.Read(ref reads)==2 && Volatile.Read(ref queued)==1);
                    File.WriteAllText(fresh,"saved fixture");
                    Until(()=>Volatile.Read(ref queued)==2);
                    importer.SelectFiles(new[]{older,missing,fresh});
                    Thread.Sleep(170);
                    if (reads != 3 || queued != 2) throw new Exception("Completed replay/absent account was parsed again.");
                }
                using (var restored = open())
                {
                    restored.Refresh();
                    if (!restored.Enabled) throw new Exception("Replay preference did not survive restart.");
                    Thread.Sleep(170);
                    if (queued != 2 || reads != 3) throw new Exception("Replay receipts did not survive restart.");
                    restored.SelectFiles(new[]{slow});
                    if (!started.Wait(5000)) throw new Exception("Selected replay was not read.");
                    device = "fixture-pair-b";
                    restored.Refresh();
                    if (!restored.Enabled) throw new Exception("Another pairing did not get its own watching preference.");
                    restored.SelectFiles(new[]{older});
                    Until(()=>Volatile.Read(ref queued)==3);
                    if (reads != 5) throw new Exception("Canceled read or cross-pair receipt lost.");
                    restored.SelectFiles(new[]{unavailable});
                    Until(()=>restored.Status.Contains("retry"));
                    restored.SelectFiles(new[]{unavailable});
                    Until(()=>Volatile.Read(ref queued)==4);
                    if (attempts != 2) throw new Exception("A transient failure was permanently receipted.");
                    device = null;
                    restored.Refresh();
                    restored.SelectFiles(new[]{missing});
                    Thread.Sleep(170);
                    if (restored.Available || reads != 7) throw new Exception("Unpaired importer still read selected replays.");
                }
                if (!File.Exists(fresh) || !File.Exists(older) || !File.Exists(missing) || !File.Exists(slow))
                    throw new Exception("Import removed a user's source replay.");
            }
            CheckPreferenceUpgrade(fixture);
            CheckRedirectedFolders(fixture);
            CheckSeriesRetry(fixture);
            CheckContextReselection(fixture);
            CheckReplayHeader(fixture);
            CheckScoreboardUpgrade(fixture);
            CheckBlockedUpgradeReceipt(fixture);
            CheckImportIssue(fixture);
            ReplaySavePreferencesTests.Check(fixture);
        }

        private static void CheckBlockedUpgradeReceipt(string fixture)
        {
            const string player = "Steam|76561198012345678|0", device = "locked-upgrade";
            string profile = Path.Combine(fixture,"blocked-upgrade");
            string folder = Directory.CreateDirectory(Path.Combine(fixture,"blocked-demos")).FullName;
            var previous = new FileInfo(Replay(folder,"previously queued",true));
            string unrelated = Replay(folder,"unselected historical replay",true);
            string fresh = Replay(folder,"new match",false);
            File.SetLastWriteTimeUtc(fresh,DateTime.UtcNow.AddMinutes(-1));
            string scope = Path.Combine(profile,"replay-import",ReplayPreferenceFile.Hash(player+"|"+device));
            ReplayPreferenceFile.Write(Path.Combine(scope,"watch-since"),DateTime.UtcNow.AddHours(-1).ToString("O"));
            string revision = ReplayPreferenceFile.Hash(previous.FullName.ToUpperInvariant()+"|"+
                previous.Length.ToString(CultureInfo.InvariantCulture)+"|"+previous.LastWriteTimeUtc.Ticks.ToString(CultureInfo.InvariantCulture));
            string receipt = Path.Combine(scope,"receipts",revision);
            ReplayPreferenceFile.Write(receipt,"Replay queued for sync.");
            int newReads = 0, oldReads = 0, otherReads = 0;
            using (var blocked = new FileStream(receipt,FileMode.Open,FileAccess.Read,FileShare.None))
            using (var importer = new ReplayImporter(profile,new[]{folder},()=>player,()=>device,
                (id,pair,json)=>"Scoreboard queued for sync.",(id,path,token)=>{
                    if (path == fresh) Interlocked.Increment(ref newReads);
                    if (path == previous.FullName) Interlocked.Increment(ref oldReads);
                    if (path == unrelated) Interlocked.Increment(ref otherReads);
                    return "{}";
                },TimeSpan.FromMilliseconds(40)))
            {
                Until(()=>Volatile.Read(ref newReads)==1);
                if (Volatile.Read(ref oldReads)!=0) throw new Exception("An unreadable old receipt authorized an upgrade.");
                blocked.Dispose();
                Until(()=>Volatile.Read(ref oldReads)==1);
            }
            if (otherReads!=0 || newReads!=1) throw new Exception("A historical retry changed automatic import selection.");
        }

        private static void CheckScoreboardUpgrade(string fixture)
        {
            const string player = "Steam|76561198012345678|0", device = "upgrade";
            string profile = Path.Combine(fixture,"replay-upgrade");
            string folder = Directory.CreateDirectory(Path.Combine(fixture,"upgrade-demos")).FullName;
            string selected = Replay(folder,"previously queued",true);
            string scored = Replay(folder,"previously scored",true);
            string examined = Replay(folder,"previously analyzed",true);
            string unrelated = Replay(folder,"never selected",true);
            string scope = Path.Combine(profile,"replay-import",ReplayPreferenceFile.Hash(player + "|" + device));
            ReplayPreferenceFile.Write(Path.Combine(scope,"watch-since"),"off");
            var file = new FileInfo(selected);
            string revision = ReplayPreferenceFile.Hash(file.FullName.ToUpperInvariant() + "|" +
                file.Length.ToString(CultureInfo.InvariantCulture) + "|" + file.LastWriteTimeUtc.Ticks.ToString(CultureInfo.InvariantCulture));
            ReplayPreferenceFile.Write(Path.Combine(scope,"receipts",revision),"Replay queued for sync.");
            var scoredFile = new FileInfo(scored);
            string scoredRevision = ReplayPreferenceFile.Hash(scoredFile.FullName.ToUpperInvariant() + "|" +
                scoredFile.Length.ToString(CultureInfo.InvariantCulture) + "|" + scoredFile.LastWriteTimeUtc.Ticks.ToString(CultureInfo.InvariantCulture));
            ReplayPreferenceFile.Write(Path.Combine(scope,"scoreboard-receipts",scoredRevision),"Scoreboard and positions queued for sync.");
            var examinedFile = new FileInfo(examined);
            string examinedRevision = ReplayPreferenceFile.Hash(examinedFile.FullName.ToUpperInvariant() + "|" +
                examinedFile.Length.ToString(CultureInfo.InvariantCulture) + "|" + examinedFile.LastWriteTimeUtc.Ticks.ToString(CultureInfo.InvariantCulture));
            ReplayPreferenceFile.Write(Path.Combine(scope,"pickup-receipts",examinedRevision),"Replay stats and boost pickups queued for sync.");
            int calls = 0;
            Func<ReplayImporter> open = () => new ReplayImporter(profile,new[]{folder},()=>player,()=>device,
                (id,pair,json)=>"Scoreboard queued for sync.",(id,path,token)=>{
                    if (path != selected && path != scored && path != examined) throw new Exception("Upgrade read an unselected replay.");
                    Interlocked.Increment(ref calls); return "{}";
                },TimeSpan.FromMilliseconds(40));
            using (var importer = open())
                Until(()=>File.Exists(Path.Combine(scope,"coaching-receipts",revision)) &&
                    File.Exists(Path.Combine(scope,"coaching-receipts",scoredRevision)) &&
                    File.Exists(Path.Combine(scope,"coaching-receipts",examinedRevision)));
            using (var importer = open()) { importer.Refresh(); Thread.Sleep(140); }
            if (calls != 3 || !File.Exists(unrelated)) throw new Exception("Previously imported replays were not upgraded exactly once.");
        }

        private static void CheckImportIssue(string fixture)
        {
            var folder = Directory.CreateDirectory(Path.Combine(fixture,"issue-demos")).FullName;
            string broken = Replay(folder,"bad format",true), good = Replay(folder,"readable",true);
            int queued = 0;
            using (var importer = new ReplayImporter(Path.Combine(fixture,"issue-profile"),new[]{folder},
                ()=>"Steam|76561198012345678|0",()=>"issue-pair",
                (id,pair,json)=>{ Interlocked.Increment(ref queued); return "Scoreboard queued for sync."; },
                (id,path,token)=>{ if (path == broken) throw UnsupportedReplayException.FromExit(4); return "{}"; },
                TimeSpan.FromMilliseconds(40)))
            {
                importer.SelectFiles(new[] {broken,good});
                Until(()=>Volatile.Read(ref queued)==1 && importer.Status.Contains("bad format.replay") &&
                    importer.Status.Contains("could not be read"));
                if (!File.Exists(broken)) throw new Exception("An unreadable source replay was removed.");
            }
        }

        private static void CheckPreferenceUpgrade(string fixture)
        {
            const string player = "Epic|00001111222233334444555566667777|0";
            string profile = Path.Combine(fixture,"preference-profile"), device = "pair-a";
            string source = Directory.CreateDirectory(Path.Combine(fixture,"watch-folders","Demos")).FullName;
            string epic = Path.Combine(Path.GetDirectoryName(source),"DemosEpic");
            int queued = 0;
            Func<ReplayImporter> open = () => new ReplayImporter(profile,new[]{source},()=>player,()=>device,
                (id,pair,json) => { Interlocked.Increment(ref queued); return "Scoreboard queued for sync."; }, (id,path,token) => "{}",
                TimeSpan.FromMilliseconds(40));

            using (var importer = open())
            {
                importer.Refresh();
                importer.SetEnabled(false);
            }
            string scope = Directory.GetDirectories(Path.Combine(profile,"replay-import"))[0];
            string preference = Path.Combine(scope,"watch-since");
            if (File.ReadAllText(preference) != "off") throw new Exception("Disabling watching was not saved.");
            using (var importer = open())
            {
                importer.Refresh();
                if (importer.Enabled) throw new Exception("Restart lost explicit off.");
            }
            File.Delete(preference); // Existing folder and no timestamp is the legacy off state.
            using (var importer = open())
            {
                importer.Refresh();
                if (importer.Enabled || File.ReadAllText(preference) != "off") throw new Exception("Legacy off preference was not preserved.");
            }
            string earlier = DateTime.UtcNow.AddHours(-2).ToString("O",CultureInfo.InvariantCulture);
            File.WriteAllText(preference,earlier);
            Replay(source,"before previous opt-in",true);
            string during = Replay(source,"saved while offline",false);
            File.SetLastWriteTimeUtc(during,DateTime.UtcNow.AddHours(-1));
            using (var importer = open())
            {
                importer.Refresh();
                if (!importer.Enabled || File.ReadAllText(preference) != earlier) throw new Exception("Legacy watching timestamp changed.");
                Until(()=>Volatile.Read(ref queued)==1);
                Directory.CreateDirectory(epic); // Epic's folder can first appear after the watcher starts.
                string second = Replay(epic,"new Epic save",false);
                File.SetLastWriteTimeUtc(second,DateTime.UtcNow.AddSeconds(-10));
                Until(()=>Volatile.Read(ref queued)==2);
                importer.SetEnabled(false);
                device = "pair-b";
                importer.Refresh();
                if (!importer.Enabled) throw new Exception("A new pairing inherited the previous pairing's off preference.");
                device = "pair-a";
                importer.Refresh();
                if (importer.Enabled) throw new Exception("Switching back to a previous pairing lost its off preference.");
                Thread.Sleep(130);
                if (queued != 2) throw new Exception("A new pairing imported old replay files.");
            }
        }

        private static void CheckRedirectedFolders(string fixture)
        {
            const string player = "Steam|76561198012345678|0", device = "redirected-documents";
            var profile = Path.Combine(fixture,"redirected-profile");
            var known = Path.Combine(profile,"Redirected","Demos");
            var local = Path.Combine(profile,"Local","Demos");
            var epic = Path.Combine(Path.GetDirectoryName(local),"DemosEpic");
            var scope = Path.Combine(profile,"replay-import",ReplayPreferenceFile.Hash(player + "|" + device));
            ReplayPreferenceFile.Write(Path.Combine(scope,"watch-since"),DateTime.UtcNow.AddHours(-2).ToString("O",CultureInfo.InvariantCulture));
            int queued = 0;
            Func<ReplayImporter> open = () => new ReplayImporter(profile,new[]{known,local},()=>player,()=>device,
                (id,pair,json)=>{ Interlocked.Increment(ref queued); return "Replay queued for sync."; },
                (id,path,token)=>{ if (path.Contains("before opt-in")) throw new Exception("Imported an older save."); return "{}"; },
                TimeSpan.FromMilliseconds(40));
            using (var importer = open())
            {
                Until(()=>importer.Status.Contains("No Rocket League replay folder found"));
                Directory.CreateDirectory(Path.GetDirectoryName(known));
                File.WriteAllText(known,"Unreadable as a directory.");
                Directory.CreateDirectory(local);
                Directory.CreateDirectory(epic);
                Replay(local,"before opt-in",true);
                Until(()=>importer.Status.Contains("No new replay file") && importer.Status.Contains("Could not read a replay folder"));
                var steamSave = Replay(local,"Steam match",false);
                File.SetLastWriteTimeUtc(steamSave,DateTime.UtcNow.AddMinutes(-2));
                var epicSave = Replay(epic,"Epic match",false);
                File.SetLastWriteTimeUtc(epicSave,DateTime.UtcNow.AddMinutes(-1));
                Until(()=>Volatile.Read(ref queued)==2 && importer.Status.Contains("Epic match.replay"));
                if (importer.BrowseFolder(true)!=epic || importer.BrowseFolder(false)!=local)
                    throw new Exception("Replay picker did not find the local launcher folders.");
            }
            using (var importer = open())
            {
                Until(()=>importer.Status.Contains("Epic match.replay"));
                if (queued!=2) throw new Exception("Restart duplicated uploads from the local Documents folder.");
                importer.SetEnabled(false);
                if (importer.Status.Contains("Epic match.replay")) throw new Exception("Disabling the watcher retained its old status.");
            }
        }

        private static void CheckSeriesRetry(string fixture)
        {
            var root=Path.Combine(fixture,"series-import");
            var demos=Directory.CreateDirectory(Path.Combine(root,"Demos")).FullName;
            var path=Replay(demos,"pending",true);
            int reads=0,queues=0,checks=0;
            Func<ReplayImporter> open=()=>new ReplayImporter(root,new[]{demos},()=>"Steam|76561198012345678|0",()=>"device",
                (id,binding,json)=>{Interlocked.Increment(ref queues); return "Scoreboard queued.";},
                (id,file,cancel)=>{Interlocked.Increment(ref reads); return "{\"matchGuid\":\"aabbccdd-1111-4444-aaaa-001122334455\",\"points\":[{\"private\":7}],\"durationMs\":300000}";},
                TimeSpan.FromMilliseconds(50),(id,binding,file,meta,original,cancel)=>{
                    if (!original || meta.Contains("points") || meta.Contains("private") || !meta.Contains("matchGuid"))
                        throw new Exception("Series retry stored personal telemetry or lost game metadata");
                    if (Interlocked.Increment(ref checks)==1) throw new PendingSeriesException(DateTime.UtcNow.AddDays(1));
                });
            using(var importer=open())
            {
                importer.Refresh(); importer.SelectFiles(new[]{path});
                Until(()=>importer.Status.Contains("Checking for a Norm series"));
            }
            using(var restored=open())
            {
                restored.Refresh(); Until(()=>Volatile.Read(ref checks)==2);
                if (reads!=1 || queues!=1) throw new Exception("Retrying the series lookup repeated personal replay processing");
            }
        }

        private static string Replay(string parent,string name,bool old)
        {
            var path = Path.Combine(parent,name+".replay");
            File.WriteAllText(path,"fixture");
            if (old) File.SetLastWriteTimeUtc(path,DateTime.UtcNow.AddDays(-1));
            return path;
        }

        private static void CheckContextReselection(string fixture)
        {
            const string owner="Steam|76561198012345678|0",device="optional-context";
            string root=Path.Combine(fixture,"context-upgrade"), folder=Directory.CreateDirectory(Path.Combine(root,"Demos")).FullName;
            var file = new FileInfo(Replay(folder,"old personal recording",true));
            string profile=Path.Combine(root,"replay-import",ReplayPreferenceFile.Hash(owner+"|"+device));
            var revision=ReplayPreferenceFile.Hash(file.FullName.ToUpperInvariant()+"|"+file.Length.ToString(CultureInfo.InvariantCulture)+
                "|"+file.LastWriteTimeUtc.Ticks.ToString(CultureInfo.InvariantCulture));
            var receipt=Path.Combine(profile,"coaching-receipts",revision);
            ReplayPreferenceFile.Write(receipt,"Scoreboard queued for sync.");
            ReplayPreferenceFile.Write(Path.Combine(profile,"walkthrough-context-receipts",revision),"checked");
            var skippedFile=new FileInfo(Replay(folder,"previously skipped optional data",true));
            var skipped=ReplayPreferenceFile.Hash(skippedFile.FullName.ToUpperInvariant()+"|"+skippedFile.Length.ToString(CultureInfo.InvariantCulture)+
                "|"+skippedFile.LastWriteTimeUtc.Ticks.ToString(CultureInfo.InvariantCulture));
            ReplayPreferenceFile.Write(Path.Combine(profile,"coaching-receipts",skipped),"Scoreboard queued for sync.");
            ReplayPreferenceFile.Write(Path.Combine(profile,"walkthrough-context-receipts",skipped),"skipped");
            ReplayPreferenceFile.Write(Path.Combine(profile,"watch-since"),"off");
            Replay(folder,"historical replay that was never imported",true);
            var personal=new CaptureOutbox(Path.Combine(root,"outbox"),device,TimeSpan.FromMinutes(5));
            string capture=Guid.NewGuid().ToString("D");
            personal.QueueReplay(capture,new byte[]{10},true);
            var priorSummary=personal.Raw.Single();
            var packed=CaptureOutbox.Compress(priorSummary);
            CaptureOutbox.Stage(packed,CancellationToken.None);
            personal.Publish(priorSummary,packed);
            personal.Update(packed.Single().Path,"committed");
            int reads=0,checks=0,queues=0,enabled=0;
            Func<ReplayImporter> open=()=>new ReplayImporter(root,new[]{folder},()=>owner,()=>device,
                (id,binding,json)=>{
                    personal.QueueReplay(capture,new byte[]{10},true);
                    personal.QueueReplay(capture,new byte[]{10});
                    Interlocked.Increment(ref queues);
                    return "Scoreboard and positions queued for sync.";
                },
                (id,path,cancel)=>{
                    if (path!=file.FullName) throw new Exception("Context upgrade examined an unselected historical replay");
                    Interlocked.Increment(ref reads);
                    return "{\"id\":\"28d4044c-6e5b-4c8e-85e6-b45c756599ca\",\"durationMs\":100}";
                },
                TimeSpan.FromMilliseconds(50),(id,binding,path,metadata,original,stop)=>{
                    if (Interlocked.Increment(ref checks)==1) throw new ContextSettingChangedException();
                },binding=>Volatile.Read(ref enabled)!=0);
            ReplayPreferenceFile.Write(Path.Combine(profile,"context-receipts",revision),"checked");
            string contextReceipt=Path.Combine(profile,ReplayImporter.ContextReceipts,revision);
            using (var importer = open())
            {
                importer.Refresh();
                importer.SelectFiles(new[]{file.FullName}); Thread.Sleep(180);
                if (reads!=0) throw new Exception("Manual re-selection bypassed context being off.");
                Interlocked.Exchange(ref enabled,1);
                Thread.Sleep(150);
                if (reads!=0) throw new Exception("A disabled replay watcher re-read old personal imports.");
                importer.SetEnabled(true);
                Until(()=>File.Exists(contextReceipt) && File.ReadAllText(contextReceipt)=="skipped");
                Thread.Sleep(150);
                if (reads!=1 || checks!=1 || queues!=1 || personal.Raw.Count!=1 || personal.Raw.Contains(priorSummary))
                    throw new Exception("A canceled context upgrade must preserve only the missing personal stream and respect the opt-out.");
                importer.SelectFiles(new[]{file.FullName});
                Until(()=>File.ReadAllText(contextReceipt)=="checked" && !File.Exists(receipt+".seriespending"));
            }
            using (var restored=open()) { restored.Refresh(); Thread.Sleep(180); }
            if (reads!=2 || checks!=2 || queues!=2 || personal.Raw.Count!=1 || personal.Raw.Contains(priorSummary) ||
                File.ReadAllText(receipt)!="Scoreboard and positions queued for sync.")
                throw new Exception("Context upgrade ignored a durable receipt, duplicated personal telemetry or missed a recovered stream.");
        }

        private static void CheckReplayHeader(string fixture)
        {
            var capture = Guid.NewGuid().ToString("D");
            var self = new { Score=100 };
            var mate = new { Score=0, Goals=0, Name="private guest" };
            var board = new { selfTeam=1, teamSize=2, opponentSize=1, self,
                teammates=new[]{mate},opponents=new[]{new { Saves=1 }} };
            string tag=ContextGeometry.WalkthroughTag(capture,"Xbox|123|0");
            var sample = new { second=7, selfTeam=1,teamSize=2,opponentSize=1,
                self=new { X=12,Y=40,Z=0 },teammates=new[]{new { X=50,Y=0,Z=15,slot=2,walkthroughTag=tag }},
                opponents=new[]{new { car=new { Goals=0 },walkthroughTag="private guest"}},finalScoreboard=board };
            var serializer = new System.Web.Script.Serialization.JavaScriptSerializer();
            bool tagged;
            var bytes = ReplayUpload.ContextFrames(serializer.Serialize(new[]{sample}),capture,null,DateTime.UtcNow,7000,out tagged,ReplayUpload.ContextRows.All);
            var json = System.Text.Encoding.UTF8.GetString(bytes);
            if (!tagged || !json.Contains(tag) || json.Contains("private guest") || !json.Contains("\"Goals\":0") || !json.Contains("\"slot\":2") ||
                !json.Contains("\"finalScoreboard\"") || !json.Contains("\"second\":7"))
                throw new Exception("Final counters lost a zero, exposed a name or replaced the sampled geometry.");
            var partialBoard=new { selfTeam=1,teamSize=2,self,teammates=new[]{mate},opponents=new object[0] };
            var partialRow=new { second=7,selfTeam=1,teamSize=2,self=new { car=self },
                teammates=new[]{new { car=mate }},opponents=new object[0],finalScoreboard=partialBoard };
            var partial=ReplayUpload.ContextFrames(serializer.Serialize(new[]{partialRow}),capture,null,DateTime.UtcNow,7000);
            if (System.Text.Encoding.UTF8.GetString(partial).Contains("opponentSize"))
                throw new Exception("Missing opponents in an end scoreboard acquired a fabricated roster size.");
            var outbox = new CaptureOutbox(Path.Combine(fixture,"header-outbox"),"fixture",TimeSpan.FromMinutes(5));
            outbox.QueueReplayContext(capture,bytes,"-header");
            var parts = CaptureOutbox.Compress(System.Linq.Enumerable.Single(outbox.Raw));
            if (!outbox.HasReplayContext(capture,"-header") || outbox.HasReplayContext(capture,"") ||
                !CaptureOutbox.IsScoreboardContext(parts[0].Path) || CaptureOutbox.IsScoreboardContext("x-replay-spatial-"+capture+"--"+capture+".gz"))
                throw new Exception("A scoreboard upgrade used the old replay receipt or delivery format.");
            outbox.QueueReplayContext(capture,bytes,"-walk11");
            outbox.QueueReplayContext(capture,bytes,"-walk11");
            if (outbox.Raw.Count!=2 || outbox.Raw.Count(CaptureOutbox.IsWalkthroughContext)!=1)
                throw new Exception("Walkthrough enrichment needs one versioned archive per replay.");
            CheckDemoUpgrade(outbox,serializer,capture,sample);
            outbox.DiscardMatchContext();
            if (outbox.HasReplayContext(capture,"-header") || outbox.HasReplayContext(capture,"-walk11") ||
                outbox.HasReplayContext(capture,CaptureOutbox.WalkthroughDemoRevision) || outbox.Raw.Count!=0)
                throw new Exception("Opting out left an anonymous replay upgrade queued.");
        }

        private static void CheckDemoUpgrade(CaptureOutbox outbox,System.Web.Script.Serialization.JavaScriptSerializer serializer,string capture,object scoreboard)
        {
            var before=new { second=2,selfTeam=0,teamSize=1,opponentSize=1,self=new{X=0,Y=1,Z=2},
                teammates=new object[0],opponents=new[]{new{X=3,Y=4,Z=5,slot=0,car=new{Demos=0}}} };
            var after=new { second=3,selfTeam=0,teamSize=1,opponentSize=1,self=new{X=0,Y=1,Z=2},
                teammates=new object[0],opponents=new[]{new{X=4,Y=4,Z=5,slot=0,car=new{Demos=1}}} };
            string json=serializer.Serialize(new[]{before,after,scoreboard});
            bool tagged;
            var only=outbox.MissingReplayContext(capture,true);
            var delta=ReplayUpload.ContextFrames(json,capture,null,DateTime.UtcNow,7000,out tagged,only);
            string lines=System.Text.Encoding.UTF8.GetString(delta);
            if (only!=ReplayUpload.ContextRows.Demos || lines.Count(c=>c=='\n')!=2 || !lines.Contains("\"Demos\":0") ||
                !lines.Contains("\"Demos\":1") || lines.Contains("\"second\":7"))
                throw new Exception("Replay upgrade must send just the measured demolition baseline and change.");
            var empty=ReplayUpload.ContextFrames(serializer.Serialize(new[]{scoreboard}),capture,null,DateTime.UtcNow,7000,out tagged,only);
            if (empty.Length!=0) throw new Exception("A replay without demos was redundantly queued.");
            outbox.QueueReplayContext(capture,delta,CaptureOutbox.WalkthroughDemoRevision);
            outbox.QueueReplayContext(capture,delta,CaptureOutbox.WalkthroughDemoRevision);
            if (outbox.Raw.Count!=3) throw new Exception("Replay demolition enrichment must be idempotent.");
            var older=Guid.NewGuid().ToString("D");
            outbox.QueueReplayContext(older,delta,"");
            var withBoard=outbox.MissingReplayContext(older,false);
            if (withBoard!=ReplayUpload.ContextRows.DemosAndScoreboard ||
                !System.Text.Encoding.UTF8.GetString(ReplayUpload.ContextFrames(json,older,null,DateTime.UtcNow,7000,out tagged,withBoard)).Contains("\"finalScoreboard\""))
                throw new Exception("The oldest position archives still need their final scoreboard.");
            outbox.QueueReplayContext(older,delta,"-full2");
            if (outbox.MissingReplayContext(older,false)!=ReplayUpload.ContextRows.Demos ||
                outbox.MissingReplayContext(older,true)!=ReplayUpload.ContextRows.All)
                throw new Exception("Existing anonymous context should be enriched throughout when player tags become available.");
            outbox.QueueReplayContext(older,delta,CaptureOutbox.ScoreboardDemoRevision);
            var scored=outbox.Raw.Single(p=>p.Contains(CaptureOutbox.ScoreboardDemoRevision));
            if (!CaptureOutbox.IsScoreboardContext(CaptureOutbox.Compress(scored)[0].Path))
                throw new Exception("Anonymous demolition evidence must remain on the scoreboard-capable relay format.");
        }

        private static void Until(Func<bool> complete)
        {
            var sw = Stopwatch.StartNew();
            while (!complete())
            {
                if (sw.ElapsedMilliseconds > 9000) throw new TimeoutException("Replay import did not progress.");
                Thread.Sleep(25);
            }
        }
    }
}
