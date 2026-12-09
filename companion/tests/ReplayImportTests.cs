using System;
using System.Diagnostics;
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
                    if (!importer.Available || importer.Enabled) throw new Exception("Replay opt-in must start off.");
                    importer.SetEnabled(true);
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
                    if (restored.Enabled) throw new Exception("Another pairing inherited replay consent.");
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
