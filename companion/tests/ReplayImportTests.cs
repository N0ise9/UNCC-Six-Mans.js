using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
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
                Func<string,string,string,bool> queue = (id,pair,json) => {
                    if (id != owner || pair != device || json != "{}") throw new Exception("Handoff escaped original pairing.");
                    Interlocked.Increment(ref queued);
                    return true;
                };
                Func<ReplayImporter> open = () => new ReplayImporter(profile,demos,()=>owner,()=>device,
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
            ReplaySavePreferencesTests.Check(fixture);
        }

        private static void CheckPreferenceUpgrade(string fixture)
        {
            const string player = "Epic|00001111222233334444555566667777|0";
            string profile = Path.Combine(fixture,"preference-profile"), device = "pair-a";
            string source = Directory.CreateDirectory(Path.Combine(fixture,"watch-folders","Demos")).FullName;
            string epic = Path.Combine(Path.GetDirectoryName(source),"DemosEpic");
            int queued = 0;
            Func<ReplayImporter> open = () => new ReplayImporter(profile,source,()=>player,()=>device,
                (id,pair,json) => { Interlocked.Increment(ref queued); return true; }, (id,path,token) => "{}",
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

        private static string Replay(string parent,string name,bool old)
        {
            var path = Path.Combine(parent,name+".replay");
            File.WriteAllText(path,"fixture");
            if (old) File.SetLastWriteTimeUtc(path,DateTime.UtcNow.AddDays(-1));
            return path;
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
