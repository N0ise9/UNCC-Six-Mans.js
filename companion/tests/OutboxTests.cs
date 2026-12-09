using System;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;

namespace NormCompanion
{
    public static class OutboxTests
    {
        public static PrivateSync Connect(string directory, string player)
        {
            return new PrivateSync(directory, player, TimeSpan.FromMilliseconds(1100), TimeSpan.FromMilliseconds(250),
                TimeSpan.FromMilliseconds(250), 25);
        }

        public static PrivateSync ConnectBacklog(string directory)
        {
            return new PrivateSync(directory, null, TimeSpan.FromMilliseconds(100), TimeSpan.FromMilliseconds(75),
                TimeSpan.FromMilliseconds(125), 15);
        }

        public static void SeedContextBacklog(string directory, PrivateSync sync)
        {
            string device = sync.ReplayPairingId;
            if (device == null || !sync.ContextEnabled(device)) throw new Exception("Expected a consenting paired fixture");
            for (int i = 0; i < 18; i++)
            {
                string stem = i == 16 ? "replay-summary-" : i == 17 ? "replay-" :
                    "replay-spatial-" + i.ToString("D8",CultureInfo.InvariantCulture) + "-0000-0000-0000-000000000000" +
                    (i < 8 ? "-header-" : "-");
                string file = Path.Combine(directory,device + "-" + stem + Guid.NewGuid().ToString("D") + ".gz");
                using (var stream = File.Create(file))
                using (var zip = new GZipStream(stream, CompressionMode.Compress)) zip.WriteByte(10);
            }
        }

        public static void SeedWalkthroughBacklog(string directory, PrivateSync sync)
        {
            var outbox=new CaptureOutbox(directory,sync.ReplayPairingId,TimeSpan.FromSeconds(1));
            foreach (var revision in new[]{"-walk11","-walk11","-walk11","-full2",""})
                outbox.QueueReplayContext(Guid.NewGuid().ToString("D"),Encoding.UTF8.GetBytes("{}\n"),revision);
        }

        public static void SeedReplayBacklog(string state, string origin)
        {
            string device;
            var relay = new Uri(origin);
            using (var sync = ConnectBacklog(state))
            {
                string code = new string('v', 43);
                var preview = sync.PreviewVerifiedAsync(relay, code).GetAwaiter().GetResult();
                sync.RedeemVerifiedAsync(relay, code, preview).GetAwaiter().GetResult();
                device = sync.ReplayPairingId;
            }
            string directory = Path.Combine(state, "private-sync");
            // Simulate upgrading with a large on-disk position-only backlog and recovered scoreboards.
            for (int i = 0; i < 73; i++)
            {
                string kind = i >= 69 ? "replay-pads-" : i >= 65 ? "replay-mechanics-" : i >= 53 ? "replay-summary-" : "replay-";
                string file = Path.Combine(directory, device + "-" + kind + Guid.NewGuid().ToString("D") + ".gz");
                using (var stream = File.Create(file))
                using (var zip = new GZipStream(stream, CompressionMode.Compress)) zip.WriteByte(10);
            }
            File.WriteAllText(Path.Combine(directory, device + ".pace"), DateTime.UtcNow.AddMinutes(4).Ticks.ToString());
        }

        public static void Verified(string directory, string origin)
        {
            var relay = new Uri(origin);
            string code = new string('v', 43);
            const string player = "Steam|76561198012345678|0";
            using (var sync = Connect(directory, "Steam|some-previous-selection|1"))
            {
                foreach (char invalid in new[] { 'g', 's', 'u' })
                {
                    bool refused = false;
                    try { sync.PreviewVerifiedAsync(relay, new string(invalid, 43)).GetAwaiter().GetResult(); }
                    catch (InvalidOperationException) { refused = true; }
                    if (!refused) throw new Exception("Accepted invalid account or source at preview");
                }
                foreach (char changed in new[] { 'x', 'd' })
                {
                    string handoff = new string(changed, 43);
                    var first = sync.PreviewVerifiedAsync(relay, handoff).GetAwaiter().GetResult();
                    bool refused = false;
                    try { sync.RedeemVerifiedAsync(relay, handoff, first).GetAwaiter().GetResult(); }
                    catch (InvalidOperationException) { refused = true; }
                    if (!refused || sync.PairedPlayerId != null) throw new Exception("Handoff changed account or proof");
                }
                var confirmed = sync.PreviewVerifiedAsync(relay, code).GetAwaiter().GetResult();
                if (confirmed.PlayerId != player || confirmed.SelfReported) throw new Exception("Wrong preview account or source");
                sync.RedeemVerifiedAsync(relay, code, confirmed).GetAwaiter().GetResult();
                if (sync.PairedPlayerId != player) throw new Exception("Bound the old roster choice");
                if (!System.Threading.SpinWait.SpinUntil(() => sync.ProfileFor(player,true).DiscordId != null, 6000))
                    throw new Exception("Paired profile did not load");
                var profile = sync.ProfileFor(player,false);
                if (PrivateSync.DisplayName("🎮\u200d🚀") != "🎮\u200d🚀" || PrivateSync.DisplayName("A\u202eB") != "AB")
                    throw new Exception("Account display should preserve joined emoji and strip directional overrides");
                if (profile.PlatformUsername != "Sample 🎮" || profile.DiscordUsername != "test_account" ||
                    profile.DiscordId != "123456789012345678" || sync.ProfileFor("another player",true) != null)
                    throw new Exception("Wrong account details or unsafe display name");
                string binding = sync.ReplayPairingId;
                if (!sync.ContextEnabled(binding)) throw new Exception("Match context should default on for a new pairing");
                sync.SetContextChoice(binding,false);
                var analytics = sync.OpenAnalyticsAsync().GetAwaiter().GetResult();
                if (analytics.AbsoluteUri != relay.GetLeftPart(UriPartial.Authority) + "/analytics#" + new string('t', 43))
                    throw new Exception("Wrong server analytics link");
                bool refusedAnalytics = false;
                try { sync.OpenAnalyticsAsync().GetAwaiter().GetResult(); }
                catch (InvalidOperationException) { refusedAnalytics = true; }
                if (!refusedAnalytics) throw new Exception("Accepted an analytics link for another site");
                bool failed = false;
                try { sync.RedeemVerifiedAsync(relay, code, confirmed).GetAwaiter().GetResult(); }
                catch (InvalidOperationException) { failed = true; }
                if (!failed || sync.PairedPlayerId != player) throw new Exception("Browser handoff replaced an existing pairing");
            }
            using (var recovered = Connect(directory, null))
            {
                if (recovered.PairedPlayerId != player) throw new Exception("Verified binding did not restore its owner");
                if (recovered.ProfileFor(player,false).DiscordUsername != "test_account")
                    throw new Exception("Linked username did not survive an offline restart");
                if (recovered.ContextEnabled(recovered.ReplayPairingId)) throw new Exception("Forgot match context opt-out on restart");
                ReplayUploadTests.CheckPaired(recovered);
                if (recovered.PairedPlayerId != null) throw new Exception("Manual selection kept old private identity");
                if (recovered.ProfileFor(player,false) != null) throw new Exception("Unpaired profile remained visible");
            }
            string claim = new string('c', 43), claimDirectory = directory + "-claim";
            const string epic = "Epic|00112233445566778899aabbccddeeff|0";
            using (var sync = Connect(claimDirectory, null))
            {
                var preview = sync.PreviewVerifiedAsync(relay, claim).GetAwaiter().GetResult();
                if (preview.PlayerId != epic || !preview.SelfReported) throw new Exception("Unknown self-reported identity");
                sync.RedeemVerifiedAsync(relay, claim, preview).GetAwaiter().GetResult();
                if (sync.PairedPlayerId != epic || !sync.StatusMessage.Contains("self-reported"))
                    throw new Exception("Self-reported pairing was mislabeled");
            }
            using (var recovered = Connect(claimDirectory, null))
            {
                if (recovered.PairedPlayerId != epic || !recovered.StatusMessage.Contains("self-reported"))
                    throw new Exception("Self-reported pairing did not restore correctly");
                if (!recovered.ContextEnabled(recovered.ReplayPairingId)) throw new Exception("Separate pairing inherited match context opt-out");
            }
        }

        public static void Run(string directory)
        {
            ReplayUploadTests.Run(Path.Combine(directory, "replays"));
            CheckContextOptOut(Path.Combine(directory, "context-opt-out"));
            string device = Guid.NewGuid().ToString("N"), capture = Guid.NewGuid().ToString("D");
            var now = DateTime.UtcNow;
            var queue = new CaptureOutbox(directory, device, TimeSpan.FromMinutes(5));
            var entropy = new byte[96];
            var rand = new Random(42);
            for (int i = 0; i < 36000; i++)
            {
                // Artificial high-entropy data stresses the split logic even on a cross-game segment
                // near the maximum supported sample rate. Relay schema validation is exercised separately.
                rand.NextBytes(entropy);
                queue.Append(capture, i, "{\"fixture\":\"" + Convert.ToBase64String(entropy) + "\"}",
                    now.AddTicks((long)i * TimeSpan.TicksPerSecond / 120));
            }
            if (queue.Raw.Count != 0) throw new Exception("A full-rate capture closed before five minutes.");
            queue.Tick(now.AddMinutes(5));
            string raw = queue.Raw.Single();
            var parts = CaptureOutbox.Compress(raw);
            if (parts.Count <= 1 || parts.Any(p => p.Payload.Length > CaptureOutbox.MaxPacked))
                throw new Exception("Gzip payload split failed.");
            var retry = CaptureOutbox.Compress(raw);
            if (!parts.Select(p => p.Path).SequenceEqual(retry.Select(p => p.Path)))
                throw new Exception("Crash recovery changed immutable batch IDs.");
            int seq = 0;
            foreach (var part in parts)
            {
                using (var zip = new GZipStream(new MemoryStream(part.Payload), CompressionMode.Decompress))
                using (var reader = new StreamReader(zip))
                {
                    string line;
                    while ((line = reader.ReadLine()) != null)
                    {
                        if (!line.Contains("\"seq\":" + seq++ + ",\"record\"")) throw new Exception("Lost frame order.");
                    }
                }
            }
            if (seq != 36000) throw new Exception("Lost full-rate samples.");
            CaptureOutbox.Stage(parts, System.Threading.CancellationToken.None);
            queue.Publish(raw, parts);
            if (File.Exists(raw) || queue.Ready.Count != parts.Count) throw new Exception("Could not publish split.");
            string first = queue.Ready.Min;
            queue.Update(first, "pending");
            var restored = new CaptureOutbox(directory, device, TimeSpan.FromMinutes(5));
            string sent = restored.Sent.Single();
            restored.Update(sent, "unknown");
            if (restored.Ready.Min != first) throw new Exception("Expired relay entry could not be resubmitted.");
            restored.Update(first, "committed");
            if (File.Exists(first)) throw new Exception("Committed file survived.");

            string broken = Path.Combine(directory, device + "-0000000000000000001-" + Guid.NewGuid() + ".open");
            File.WriteAllText(broken, "{\"seq\":12}\n{\"seq\":1", new UTF8Encoding(false));
            var recovery = new CaptureOutbox(directory, device, TimeSpan.FromMinutes(5));
            if (!recovery.Damaged || File.ReadAllText(recovery.Raw.Single()) != "{\"seq\":12}\n")
                throw new Exception("Interrupted append lost preceding complete rows.");
            foreach (int hz in new[] { 30, 45, 60, 90, 120 }) MeasureRichCapture(Path.Combine(directory, "rate-" + hz), hz);
        }

        private static void CheckContextOptOut(string directory)
        {
            string device = Guid.NewGuid().ToString("N"), capture = Guid.NewGuid().ToString("D");
            Directory.CreateDirectory(directory);
            string own = Path.Combine(directory,device + "-replay-summary-" + capture + ".gz");
            var pending = new[] {"-replay-series-" + capture + ".gz", "-replay-guests-" + capture + ".sent",
                "-replay-spatial-" + capture + ".raw"}.Select(stem => Path.Combine(directory,device+stem)).ToArray();
            foreach (string file in pending.Concat(new[]{own})) File.WriteAllText(file,"fixture");
            var queue = new CaptureOutbox(directory,device,TimeSpan.FromMinutes(5));
            queue.AppendContext(capture,"{}",DateTime.UtcNow);
            queue.AppendContext(capture,"{}",DateTime.UtcNow,true);
            queue.AppendSeries(capture,"{}",DateTime.UtcNow);
            queue.QueueSeriesReplay(Guid.NewGuid().ToString("D"),Encoding.UTF8.GetBytes("{}\n"),true);
            queue.DiscardMatchContext();
            queue.Stop();
            if (!File.Exists(own) || queue.Ready.Single() != own || queue.Raw.Count != 0 || queue.Sent.Count != 0 ||
                Directory.GetFiles(directory).Any(f=>f!=own))
                throw new Exception("Opt-out must discard open, sealed and pending contextual transfers and preserve personal uploads.");
        }

        // Size the actual NDJSON envelope with a synthetic scoreboard, independently varying spectator car
        // fields, and anonymous ball metrics. This fixture is deliberately more detailed than a playing feed.
        private static void MeasureRichCapture(string directory, int hz)
        {
            var start = new DateTime(2026, 1, 5, 9, 0, 0, DateTimeKind.Utc);
            var random = new Random(12060);
            var q = new CaptureOutbox(directory, Guid.NewGuid().ToString("N"), TimeSpan.FromMinutes(5));
            var capture = Guid.NewGuid().ToString("D");
            for (int i = 0; i < hz * 300; i++)
            {
                var instant = start.AddTicks((long)i * TimeSpan.TicksPerSecond / hz);
                int seconds = i / hz;
                string json = "{\"self\":{\"TeamNum\":0,\"Score\":" + seconds
                    + ",\"Goals\":1,\"Shots\":2,\"Assists\":0,\"Saves\":1,\"Touches\":" + (seconds / 12)
                    + ",\"CarTouches\":3,\"Demos\":0,\"bHasCar\":true,\"bOnWall\":false,\"bDemolished\":false,"
                    + "\"bBoosting\":" + (random.Next(2) == 0 ? "true" : "false")
                    + ",\"bOnGround\":" + (random.Next(2) == 0 ? "true" : "false")
                    + ",\"bPowersliding\":" + (random.Next(2) == 0 ? "true" : "false")
                    + ",\"bSupersonic\":" + (random.Next(2) == 0 ? "true" : "false")
                    + ",\"Boost\":" + random.Next(101) + ",\"Speed\":"
                    + (random.Next(230001) / 100m).ToString(CultureInfo.InvariantCulture)
                    + "},\"game\":{\"PlaylistId\":11,\"Arena\":\"Stadium_P\",\"blueScore\":2,\"orangeScore\":1,"
                    + "\"bOvertime\":false,\"bReplay\":false,\"bHasWinner\":false,\"TimeSeconds\":" + (300 - seconds)
                    + ",\"ballSpeed\":" + (random.Next(600001) / 100m).ToString(CultureInfo.InvariantCulture)
                    + ",\"ballTeam\":" + (i % 2)
                    + "},\"kind\":\"sample\",\"utc\":\"" + instant.ToString("o", CultureInfo.InvariantCulture) + "\"}";
                q.Append(capture, i, json, instant);
            }
            q.Tick(start.AddMinutes(5));
            var packed = CaptureOutbox.Compress(q.Raw.Single());
            if (packed.Count != 1) throw new Exception("The representative five-minute " + hz + " Hz payload split.");
            Console.WriteLine("Synthetic " + hz + " Hz, " + hz * 300 + " records, one "
                + packed[0].Payload.Length + "-byte gzip upload.");
        }
    }
}
