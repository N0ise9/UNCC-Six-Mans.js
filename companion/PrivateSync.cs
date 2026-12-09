using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;

namespace NormCompanion
{
    public sealed partial class PrivateSync : IDisposable
    {
        private static readonly Encoding Utf8 = new UTF8Encoding(false);
        private static readonly Regex Secret = new Regex(@"\A[A-Za-z0-9_-]{43}\z");
        private static readonly Regex VerifiedPlayer = new Regex(@"\A(?:Steam\|[0-9]{17}|Epic\|[0-9a-f]{32})\|0\z");
        private static readonly Regex OriginForm = new Regex(
            @"\Ahttps?://(?:\[[0-9A-Fa-f:.]+\]|[a-zA-Z0-9.-]+)(?::[0-9]{1,5})?/?\z", RegexOptions.IgnoreCase);
        private readonly object gate = new object();
        private readonly object cleanupGate = new object();
        private readonly SemaphoreSlim network = new SemaphoreSlim(1, 1);
        private readonly CancellationTokenSource lifetime = new CancellationTokenSource();
        private readonly HttpClient client;
        private readonly string directory, credentialPath;
        private readonly RecordingRetention retention;
        private CaptureOutbox queue;
        private readonly TimeSpan window, uploadInterval, receiptInterval;
        private const int PendingSummaryLimit = 6, PendingReplayLimit = 8, PendingTotalLimit = 10;
        private readonly int tickMilliseconds;
        private bool localLoss;
        private static readonly char[] Newlines = { '\n', '\r' };
        private readonly Task worker;
        private CancellationTokenSource consent = new CancellationTokenSource();
        private Device device;
        private string receiptCursor;
        private string owner, capture;
        private DateTime nextUpload, lastReceipt, retryAfter, nextSummaryCheck, nextMechanicsCheck, nextBoostCheck, nextCoachingCheck;
        private DateTime dailyUploadReset;
        private bool pairing, disposed;
        private int nextReplayLane;
        private SeriesScope[] seriesScopes = new SeriesScope[0];
        private DateTime scopeRefresh, scopesValidThrough, scopesFetched, seriesActivity, nextSeriesUpload;
        private string scopeSession;
        private bool legacySeriesRelay;
        private DateTime nextContextCheck, nextScoreboardContextCheck, nextWalkthroughContextCheck;
        private bool scoreboardContextConfirmed, walkthroughContextConfirmed;
        private DateTime lastStartCleanup;
        private string message = "Private sync is off.";

        private sealed class Device
        {
            public string Origin { get; set; }
            public string Token { get; set; }
            public string Owner { get; set; }
            public string Id { get; set; }
            public int Protocol { get; set; }
            public bool Verified { get; set; }
            public bool SelfReported { get; set; }
            public string DiscordId { get; set; }
            public string DiscordUsername { get; set; }
            public string PlatformUsername { get; set; }
            public string ObservedUsername { get; set; }
        }

        internal sealed class LinkPreview
        {
            internal readonly string PlayerId;
            internal readonly bool SelfReported;

            internal LinkPreview(string playerId, bool selfReported)
            {
                PlayerId = playerId;
                SelfReported = selfReported;
            }
        }

        public string PairedPlayerId { get { lock (gate) return device == null ? null : device.Owner; } }
        internal bool KeepSyncedRecordings
        {
            get { return retention.Keep; }
            set { retention.Keep = value; }
        }
        public string StatusMessage
        {
            get
            {
                lock (gate)
                {
                    string detail = "";
                    if (queue != null && queue.Ready.Count + queue.Raw.Count > 0)
                    {
                        if (dailyUploadReset > DateTime.UtcNow)
                            detail += " Daily upload limit reached. Uploads resume at " + dailyUploadReset.ToLocalTime().ToString("g") + " local time.";
                        detail += " " + (queue.Ready.Count + queue.Raw.Count) + " queued for upload.";
                    }
                    if (queue != null && queue.Sent.Count > 0)
                        detail += " " + queue.Sent.Count + " awaiting confirmation.";
                    if (queue != null && queue.Rejected > 0)
                        detail += " " + queue.Rejected + " rejected batches retained locally.";
                    if (localLoss || (queue != null && queue.Damaged))
                        detail += " Some records could not be queued. Check available disk space; local captures are separate.";
                    return message + detail;
                }
            }
        }

        public PrivateSync(string stateDirectory, string currentPlayerId)
            : this(stateDirectory, currentPlayerId, TimeSpan.FromMinutes(5), TimeSpan.FromSeconds(8),
                   TimeSpan.FromMinutes(5), 1000) { }

        // Short intervals in native integration tests exercise the same durable on-disk states.
        internal PrivateSync(string stateDirectory, string currentPlayerId, TimeSpan window,
            TimeSpan uploadInterval, TimeSpan receiptInterval, int tickMilliseconds)
        {
            directory = Path.Combine(Path.GetFullPath(stateDirectory), "private-sync");
            retention = new RecordingRetention(Path.GetDirectoryName(directory));
            credentialPath = Path.Combine(directory, "pair.dpapi");
            this.window = window;
            this.uploadInterval = uploadInterval;
            this.receiptInterval = receiptInterval;
            this.tickMilliseconds = tickMilliseconds;
            owner = currentPlayerId;
            client = new HttpClient(new HttpClientHandler { AllowAutoRedirect = false, UseCookies = false }) {
                Timeout = TimeSpan.FromSeconds(20), MaxResponseContentBufferSize = 16 * 1024
            };
            client.DefaultRequestHeaders.UserAgent.ParseAdd("NormCompanionApp/" + typeof(PrivateSync).Assembly.GetName().Version);
            Restore();
            worker = Task.Run((Func<Task>)RunAsync);
        }
        private static Uri Origin(string value)
        {
            Uri uri;
            if (value == null || !OriginForm.IsMatch(value) || !Uri.TryCreate(value, UriKind.Absolute, out uri) ||
                uri.Port == 0 || uri.AbsolutePath != "/" || uri.UserInfo.Length != 0) return null;
            if (uri.Scheme == Uri.UriSchemeHttps) return uri;
            IPAddress ip;
            return uri.Scheme == Uri.UriSchemeHttp && IPAddress.TryParse(uri.DnsSafeHost, out ip) &&
                IPAddress.IsLoopback(ip) ? uri : null;
        }

        public Task PairAsync(string pairingString, string currentPlayerId)
        {
            string[] parts = Regex.Split((pairingString ?? "").Trim(), @"\s+");
            Uri origin = parts.Length == 2 ? Origin(parts[0]) : null;
            if (origin == null || !Secret.IsMatch(parts[1]))
                throw new InvalidOperationException("Enter the complete private pairing string from Norm.");
            return ExchangePairAsync(origin, parts[1], currentPlayerId, null);
        }

        internal async Task<Uri> OpenAnalyticsAsync()
        {
            Device active;
            CancellationToken cancel;
            lock (gate)
            {
                if (disposed || device == null) throw new InvalidOperationException("Pair with your Discord server first.");
                active = device;
                cancel = consent.Token;
            }
            var origin = new Uri(active.Origin);
            using (var reply = await SendAsync(origin, "/v2/analytics/open", HttpMethod.Post, active.Token, "{}", cancel).ConfigureAwait(false))
            {
                if (!reply.IsSuccessStatusCode) throw new InvalidOperationException("Analytics is unavailable on this relay.");
                var data = await ResponseJson(reply).ConfigureAwait(false);
                object link;
                string prefix = origin.GetLeftPart(UriPartial.Authority) + "/analytics#";
                if (!data.TryGetValue("url", out link) || !(link is string) ||
                    !((string)link).StartsWith(prefix, StringComparison.Ordinal) || !Secret.IsMatch(((string)link).Substring(prefix.Length)))
                    throw new InvalidOperationException("Unexpected analytics link.");
                lock (gate)
                {
                    if (disposed || active != device) throw new OperationCanceledException();
                    return new Uri((string)link);
                }
            }
        }

        internal async Task<LinkPreview> PreviewVerifiedAsync(Uri origin, string handoff)
        {
            CheckVerificationInput(origin, handoff);
            lock (gate)
                if (disposed || pairing || device != null) throw new InvalidOperationException("Disconnect your current pairing first.");
            string json = new JavaScriptSerializer().Serialize(new { handoff = handoff, acceptSelfReported = true });
            using (var result = await SendAsync(origin, "/v2/verify/preview", HttpMethod.Post, null, json, lifetime.Token).ConfigureAwait(false))
            {
                if (!result.IsSuccessStatusCode) throw new InvalidOperationException();
                var response = new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(
                    await result.Content.ReadAsStringAsync().ConfigureAwait(false));
                return ReadPreview(response);
            }
        }

        internal Task RedeemVerifiedAsync(Uri origin, string handoff, LinkPreview confirmed)
        {
            CheckVerificationInput(origin, handoff);
            if (confirmed == null) throw new InvalidOperationException("Confirm your account before pairing.");
            return ExchangePairAsync(origin, handoff, confirmed.PlayerId, confirmed);
        }

        private static void CheckVerificationInput(Uri origin, string handoff)
        {
            if (origin == null || Origin(origin.AbsoluteUri) == null || !Secret.IsMatch(handoff ?? ""))
                throw new InvalidOperationException("Invalid verification handoff.");
        }

        private static LinkPreview ReadPreview(Dictionary<string, object> response)
        {
            object player;
            if (response == null || !response.TryGetValue("playerId", out player) || !(player is string) ||
                !VerifiedPlayer.IsMatch((string)player)) throw new InvalidOperationException("Unexpected player ID.");
            object source;
            if (!response.TryGetValue("source", out source) || Object.Equals(source, "provider"))
                return new LinkPreview((string)player, false);
            if (Object.Equals(source, "self-reported") && ((string)player).StartsWith("Epic|", StringComparison.Ordinal))
                return new LinkPreview((string)player, true);
            throw new InvalidOperationException("Unknown account linking method.");
        }

        private async Task ExchangePairAsync(Uri origin, string code, string currentPlayerId, LinkPreview confirmed)
        {
            CancellationToken token;
            bool fromHandoff = confirmed != null;
            lock (gate)
            {
                if (disposed || pairing || device != null || (!fromHandoff && (String.IsNullOrWhiteSpace(owner) || owner != currentPlayerId)))
                    throw new InvalidOperationException("Select your player and disconnect any existing pairing first.");
                pairing = true;
                token = consent.Token;
            }
            try
            {
                var serializer = new JavaScriptSerializer();
                string payload = fromHandoff ? serializer.Serialize(new { handoff = code, acceptSelfReported = true }) :
                    serializer.Serialize(new { code = code, playerId = currentPlayerId });
                using (var result = await SendAsync(origin, fromHandoff ? "/v2/verify/redeem" : "/v1/pair",
                    HttpMethod.Post, null, payload, token).ConfigureAwait(false))
                {
                    if (!result.IsSuccessStatusCode) throw new InvalidOperationException();
                    var response = serializer.Deserialize<Dictionary<string, object>>(
                        await result.Content.ReadAsStringAsync().ConfigureAwait(false));
                    object issued;
                    if (response == null || !response.TryGetValue("token", out issued) ||
                        !(issued is string) || !Secret.IsMatch((string)issued)) throw new InvalidOperationException();
                    object version;
                    int protocol = response.TryGetValue("protocol", out version) && Object.Equals(version, 2) ? 2 : 0;
                    if (fromHandoff)
                    {
                        LinkPreview issuedFor = ReadPreview(response);
                        if (protocol != 2 || issuedFor.PlayerId != confirmed.PlayerId || issuedFor.SelfReported != confirmed.SelfReported)
                            throw new InvalidOperationException();
                    }
                    lock (gate)
                    {
                        token.ThrowIfCancellationRequested();
                        var fresh = new Device { Origin = origin.GetLeftPart(UriPartial.Authority), Token = (string)issued,
                            Owner = currentPlayerId, Id = Guid.NewGuid().ToString("N"), Protocol = protocol,
                            Verified = fromHandoff && !confirmed.SelfReported, SelfReported = fromHandoff && confirmed.SelfReported };
                        var freshQueue = new CaptureOutbox(directory, fresh.Id, window, retention);
                        SaveDevice(fresh);
                        owner = currentPlayerId;
                        capture = null;
                        queue = freshQueue;
                        device = fresh;
                        RefreshContextPreferences(fresh.Id);
                        localLoss = false;
                        message = fresh.SelfReported ? "Paired with your self-reported Epic ID. New captures will be synced." :
                            "Private sync is paired. New captures will be synced.";
                    }
                }
            }
            catch (Exception) { throw new InvalidOperationException("Private pairing failed. Check the connection and get a fresh code from Norm."); }
            finally { lock (gate) if (!token.IsCancellationRequested) pairing = false; }
        }

        public void SetOwner(string currentPlayerId)
        {
            lock (gate)
            {
                if (disposed || owner == currentPlayerId) return;
                owner = currentPlayerId;
                Revoke("Private sync is off for the new player.");
            }
        }

        public async Task UnpairAsync()
        {
            Device old;
            lock (gate)
            {
                if (disposed) return;
                old = device;
                Revoke("Private sync is off.");
            }
            if (old == null) return;
            try
            {
                using (var reply = await SendAsync(new Uri(old.Origin), "/v1/device", HttpMethod.Delete, old.Token,
                    null, lifetime.Token).ConfigureAwait(false))
                    if (!reply.IsSuccessStatusCode && reply.StatusCode != HttpStatusCode.Unauthorized &&
                        reply.StatusCode != HttpStatusCode.Forbidden) throw new HttpRequestException();
            }
            catch (Exception)
            {
                lock (gate) if (device == null && !disposed)
                    message = "Disconnected locally. Use Norm in Discord to confirm remote revocation.";
            }
        }

// Called by Collector only for newly produced filtered records. Historical captures are never imported.
        public void RecordWritten(string session, int seq, string json)
        {
            lock (gate)
            {
                if (disposed || device == null || queue == null || device.Owner != owner || seq < 0 ||
                    String.IsNullOrEmpty(json) || json.Length > 8192 || json.IndexOfAny(Newlines) >= 0) return;
                if (seq == 0)
                {
                    Guid id;
                    if (!Guid.TryParseExact(session, "D", out id)) return;
                    var start = new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(json);
                    object kind, declared;
                    if (start == null || !start.TryGetValue("kind", out kind) || !Object.Equals(kind, "start") ||
                        !start.TryGetValue("session", out declared) || !Object.Equals(declared, session)) return;
                    capture = session;
                }
                if (capture != session) return;
                try { queue.Append(session, seq, json, DateTime.UtcNow); }
                catch (IOException) { localLoss = true; }
                catch (UnauthorizedAccessException) { localLoss = true; }
            }
        }

        private void SaveDevice(Device value)
        {
            byte[] clear = Utf8.GetBytes(new JavaScriptSerializer().Serialize(value));
            string temp = Path.Combine(directory, Guid.NewGuid().ToString("N") + ".tmp");
            try
            {
                byte[] protectedBytes = ProtectedData.Protect(clear, null, DataProtectionScope.CurrentUser);
                using (var file = new FileStream(temp, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                { file.Write(protectedBytes, 0, protectedBytes.Length); file.Flush(true); }
                if (File.Exists(credentialPath)) File.Replace(temp, credentialPath, null);
                else File.Move(temp, credentialPath);
            }
            finally { Array.Clear(clear, 0, clear.Length); File.Delete(temp); }
        }

        private void Restore()
        {
            if (!Directory.Exists(directory)) return;
            try
            {
                if (!File.Exists(credentialPath)) { PurgeFiles(); return; }
                byte[] clear = ProtectedData.Unprotect(File.ReadAllBytes(credentialPath), null, DataProtectionScope.CurrentUser);
                Device saved;
                try { saved = new JavaScriptSerializer().Deserialize<Device>(Utf8.GetString(clear)); }
                finally { Array.Clear(clear, 0, clear.Length); }
                Guid id;
                if (saved == null || (saved.Verified || saved.SelfReported ? !VerifiedPlayer.IsMatch(saved.Owner ?? "") :
                    String.IsNullOrEmpty(owner) || saved.Owner != owner))
                { Revoke("Private sync is off for the selected player."); return; }
                if (saved.SelfReported && (saved.Verified || !saved.Owner.StartsWith("Epic|", StringComparison.Ordinal)))
                    throw new InvalidDataException();
                if (Origin(saved.Origin) == null || !Secret.IsMatch(saved.Token ?? "") ||
                    !Guid.TryParseExact(saved.Id, "N", out id)) throw new InvalidDataException();
                // The protected binding restores the confirmed selection after a crash between file writes.
                owner = saved.Owner;
                device = saved;
                queue = new CaptureOutbox(directory, saved.Id, window, retention);
                RefreshContextPreferences(saved.Id);
                DateTime due = ReadDue(saved, ".pace");
                DateTime maxPace = DateTime.UtcNow + uploadInterval;
                nextUpload = due < maxPace ? due : maxPace; // Migrate the previous four-minute spacing.
                retryAfter = ReadDue(saved, ".backoff");
                dailyUploadReset = ReadDue(saved, ".upload-reset");
                localLoss = File.Exists(Path.Combine(directory, "trimmed"));
                message = saved.SelfReported ? "Paired with your self-reported Epic ID." : "Private sync is paired.";
                if (retryAfter > DateTime.UtcNow) message = RetryMessage();
            }
            catch (Exception)
            {
                message = "Could not restore private sync. Queued data remains on disk. Check storage permissions.";
            }
        }

        private DateTime ReadDue(Device active, string extension)
        {
            string path = Path.Combine(directory, active.Id + extension);
            long ticks;
            return File.Exists(path) && Int64.TryParse(File.ReadAllText(path), out ticks) &&
                ticks > 0 && ticks < DateTime.MaxValue.Ticks ? new DateTime(ticks, DateTimeKind.Utc) : DateTime.MinValue;
        }

        private void SaveDue(Device active, string extension, DateTime due)
        {
            string path = Path.Combine(directory, active.Id + extension);
            string temp = path + ".tmp";
            File.WriteAllText(temp, due.Ticks.ToString(CultureInfo.InvariantCulture));
            if (File.Exists(path)) File.Replace(temp, path, null);
            else File.Move(temp, path);
        }

        private string NextBatch(Device active, DateTime now)
        {
            if (now < retryAfter || now < nextUpload || now < dailyUploadReset || queue.Sent.Count >= PendingTotalLimit) return null;
            // Live filenames start with a timestamp and sort ahead of replay files.
            string candidate = queue.Ready.Min;
            if (candidate == null || !CaptureOutbox.IsReplay(candidate)) return candidate;
            if (queue.Sent.Count >= PendingReplayLimit) return null;
            // Reserve room for live and position traffic while older hosts catch up on optional formats.
            int mechanicsPending = queue.Sent.Count(CaptureOutbox.IsReplayMechanics);
            int boostPending = queue.Sent.Count(CaptureOutbox.IsReplayBoost);
            int coachingPending = queue.Sent.Count(CaptureOutbox.IsReplayCoaching);
            int seriesPending = queue.Sent.Count(CaptureOutbox.IsSeries);
            int contextPending = queue.Sent.Count(CaptureOutbox.IsReplayContext);
            int scoreboardContextPending = queue.Sent.Count(CaptureOutbox.IsScoreboardContext);
            int walkthroughPending = queue.Sent.Count(CaptureOutbox.IsWalkthroughContext);
            int extraPending = queue.Sent.Count(CaptureOutbox.IsReplaySummary) + mechanicsPending + boostPending + coachingPending + seriesPending + contextPending;
            string prefix = Path.Combine(directory, active.Id + "-replay-");
            string[] tags = {"summary-", "", "mechanics-", "pads-", "review-", "series-", "guests-", "spatial-"};
            for (int offset = 0; offset < tags.Length; offset++)
            {
                int lane = (nextReplayLane + offset) % tags.Length;
                if (lane >= 5 && !contextAllowed) continue;
                if (lane != 1 && extraPending >= PendingSummaryLimit) continue;
                if (lane == 0 && now < nextSummaryCheck) continue;
                if (lane == 2 && (now < nextMechanicsCheck || mechanicsPending >= 2)) continue;
                if (lane == 3 && (now < nextBoostCheck || boostPending >= 2)) continue;
                if (lane == 4 && (now < nextCoachingCheck || coachingPending >= 2)) continue;
                if ((lane == 5 || lane == 6) && (now < nextSeriesUpload || seriesPending >= 2)) continue;
                // Leave one optional slot for a scoreboard or another enrichment even if the host is behind.
                if (lane == 7 && contextPending >= PendingSummaryLimit - 1) continue;
                string tag = tags[lane];
                // The capture UUID starts with a lowercase hexadecimal digit on every lane.
                var candidates = queue.Ready.GetViewBetween(prefix + tag + "0", prefix + tag + "g");
                string ready;
                if (lane == 7)
                {
                    bool positions = now >= nextContextCheck;
                    bool scores = now >= nextScoreboardContextCheck && (scoreboardContextConfirmed || scoreboardContextPending < 2);
                    bool walkthrough = now >= nextWalkthroughContextCheck && (walkthroughContextConfirmed || walkthroughPending < 2);
                    if (!positions && !scores && !walkthrough) continue;
                    ready = positions && scores && walkthrough ? candidates.Min : candidates.FirstOrDefault(p =>
                        CaptureOutbox.IsWalkthroughContext(p) ? walkthrough : CaptureOutbox.IsScoreboardContext(p) ? scores : positions);
                }
                else ready = candidates.Min;
                if (ready != null) return ready;
            }
            return null;
        }

        private async Task RunAsync()
        {
            int failures = 0;
            DateTime nextCleanup = DateTime.MinValue;
            while (!lifetime.IsCancellationRequested)
            {
                Device active = null;
                CaptureOutbox activeQueue = null;
                CancellationToken token = lifetime.Token;
                try
                {
                    string raw = null;
                    List<string> sent = null;
                    lock (gate)
                    {
                        active = device;
                        if (active != null && queue != null && !disposed)
                        {
                            token = consent.Token;
                            activeQueue = queue;
                            DateTime now = DateTime.UtcNow;
                            queue.Tick(now);
                            raw = queue.Raw.FirstOrDefault(p => contextAllowed || !CaptureOutbox.IsMatchContext(p));
                            var interval = receiptInterval;
                            if (queue.Raw.Count + queue.Ready.Count > 0 && interval > TimeSpan.FromMinutes(1))
                                interval = TimeSpan.FromMinutes(1);
                            if (now >= retryAfter && now - lastReceipt >= interval && queue.Sent.Count > 0)
                            {
                                // Rotate the cursor so an old still-pending upload cannot starve later receipts.
                                sent = queue.Sent.Where(p => String.CompareOrdinal(p, receiptCursor) > 0)
                                    .Concat(queue.Sent.Where(p => String.CompareOrdinal(p, receiptCursor) <= 0))
                                    .Take(48).ToList();
                                receiptCursor = sent.Last();
                                lastReceipt = now;
                            }
                        }
                    }
                    if (raw != null)
                    {
                        // Compress outside the capture lock; the file is immutable once sealed.
                        List<CaptureOutbox.Packed> parts;
                        try { parts = CaptureOutbox.Compress(raw); }
                        catch (FileNotFoundException)
                        {
                            lock (gate) if (active == device && queue.Raw.Contains(raw)) throw;
                            parts = new List<CaptureOutbox.Packed>(); // Removed by opt-out or unpair during compression.
                        }
                        try
                        {
                            // Expensive writes and disk flushes run outside the 120 Hz capture path.
                            CaptureOutbox.Stage(parts, token);
                            lock (gate) if (device == active && !disposed && queue.Raw.Contains(raw) &&
                                (contextAllowed || !CaptureOutbox.IsMatchContext(raw))) queue.Publish(raw, parts);
                        }
                        finally { foreach (var part in parts) File.Delete(part.Path + ".tmp"); }
                    }
                    if (sent != null)
                    {
                        await ReceiptsAsync(active, sent, token).ConfigureAwait(false);
                    }
                    if (active != null) await RefreshSeriesScopes(active,token).ConfigureAwait(false);
                    string upload = null;
                    CancellationTokenSource contextRequest = null;
                    lock (gate)
                    {
                        DateTime now = DateTime.UtcNow;
                        if (activeQueue != null && active == device && !disposed)
                        {
                            upload = NextBatch(active, now);
                            if (upload != null)
                            {
                                nextUpload = now + uploadInterval;
                                SaveDue(active, ".pace", nextUpload);
                                if (CaptureOutbox.IsMatchContext(upload))
                                    contextRequest = CancellationTokenSource.CreateLinkedTokenSource(token,contextTransfers.Token);
                            }
                        }
                    }
                    if (upload != null)
                    {
                        using (contextRequest)
                        {
                            var transfer = contextRequest == null ? token : contextRequest.Token;
                            try
                            {
                                transfer.ThrowIfCancellationRequested();
                                await UploadAsync(active, upload, transfer).ConfigureAwait(false);
                            }
                            catch (OperationCanceledException) { if (!transfer.IsCancellationRequested) throw; }
                            catch (FileNotFoundException) { if (!transfer.IsCancellationRequested) throw; }
                        }
                    }
                    if (upload != null || sent != null) failures = 0;
                    if (active != null) await RefreshAccountProfile(active, token).ConfigureAwait(false);
                }
                catch (OperationCanceledException) { if (!token.IsCancellationRequested) Retry(active, ++failures); }
                catch (Exception) { Retry(active, ++failures); }

                if (activeQueue != null && DateTime.UtcNow >= nextCleanup)
                {
                    try
                    {
                        // A recording can span several batches. Verify its contents outside the capture lock.
                        lock (cleanupGate)
                        {
                            token.ThrowIfCancellationRequested();
                            activeQueue.CleanupCommitted(token);
                        }
                    }
                    catch (OperationCanceledException) { }
                    catch (Exception)
                    {
                        nextCleanup = DateTime.UtcNow.AddSeconds(30);
                        lock (gate) if (active == device && !disposed)
                            message = "Could not finish local recording cleanup. The companion will retry.";
                    }
                }
                try { await Task.Delay(tickMilliseconds, lifetime.Token).ConfigureAwait(false); }
                catch (OperationCanceledException) { }
            }
        }

        private void Retry(Device active, int failures)
        {
            lock (gate)
            {
                if (active == null || active != device || disposed) return;
                DateTime nextTry = DateTime.UtcNow.AddSeconds(Math.Min(300, 1 << Math.Min(failures, 9)));
                if (nextTry > retryAfter) retryAfter = nextTry;
                try { SaveDue(active, ".backoff", retryAfter); }
                catch (IOException) { /* Keep the in-memory deadline if disk storage is unavailable. */ }
                catch (UnauthorizedAccessException) { }
                message = RetryMessage();
            }
        }

        private string RetryMessage() { return "Sync will retry at " + retryAfter.ToLocalTime().ToString("g") + "."; }

        private void KnownV2(Device active)
        {
            if (active.Protocol == 2) return;
            active.Protocol = 2;
            SaveDevice(active);
        }
        private static async Task<Dictionary<string, object>> ResponseJson(HttpResponseMessage response)
        {
            var json = new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(
                await response.Content.ReadAsStringAsync().ConfigureAwait(false));
            if (json == null) throw new InvalidDataException("Empty private relay response.");
            return json;
        }

        private async Task<bool> HandleStatusAsync(Device active, HttpResponseMessage reply, string uploadPath = null)
        {
            bool invalidDevice = false, dailyUploadLimit = false;
            if (reply.StatusCode == HttpStatusCode.Unauthorized || ((int)reply.StatusCode == 429 && uploadPath != null))
            {
                try
                {
                    var error = await ResponseJson(reply).ConfigureAwait(false);
                    object code, version;
                    if (error.TryGetValue("error", out code))
                    {
                        invalidDevice = Object.Equals(code, "invalid_device") && error.TryGetValue("protocol", out version) && Object.Equals(version, 2);
                        dailyUploadLimit = Object.Equals(code, "daily_upload_limit");
                    }
                }
                catch (Exception) { /* Older relays and intermediaries can return errors without a JSON code. */ }
            }
            lock (gate)
            {
                if (disposed || device != active || (uploadPath != null && !queue.Ready.Contains(uploadPath))) return false;
                if (reply.StatusCode == HttpStatusCode.Forbidden && uploadPath != null && CaptureOutbox.IsSeries(uploadPath))
                {
                    // A missing or expired series grant does not revoke personal recording or its receipts.
                    if (File.GetLastWriteTimeUtc(uploadPath) < DateTime.UtcNow.AddDays(-30))
                    {
                        queue.Update(uploadPath,"rejected");
                        message = "An expired series batch was declined. Its local copy has been retained.";
                    }
                    else nextSeriesUpload = DateTime.UtcNow.AddMinutes(15);
                    return false;
                }
                if ((int)reply.StatusCode == 401 || (int)reply.StatusCode == 403)
                {
                    if (invalidDevice && active.Protocol == 2)
                        Revoke("Private pairing was revoked. Unsent records were cleared.");
                    else
                    {
                        message = "The relay could not confirm your previous pairing. Queued batches remain on this PC.";
                        retryAfter = DateTime.UtcNow.AddMinutes(15);
                    }
                    return false;
                }
                if ((int)reply.StatusCode == 404 || (int)reply.StatusCode == 405 || (int)reply.StatusCode == 426)
                {
                    if (uploadPath != null && CaptureOutbox.IsReplayContext(uploadPath))
                    {
                        if (CaptureOutbox.IsWalkthroughContext(uploadPath)) nextWalkthroughContextCheck = DateTime.UtcNow.AddMinutes(15);
                        else if (CaptureOutbox.IsScoreboardContext(uploadPath)) nextScoreboardContextCheck = DateTime.UtcNow.AddMinutes(15);
                        else nextContextCheck = DateTime.UtcNow.AddMinutes(15);
                        return false;
                    }
                    if (uploadPath != null && CaptureOutbox.IsSeries(uploadPath))
                    {
                        nextSeriesUpload = DateTime.UtcNow.AddMinutes(15);
                        return false;
                    }
                    if (uploadPath != null && CaptureOutbox.IsReplayCoaching(uploadPath))
                    {
                        nextCoachingCheck = DateTime.UtcNow.AddMinutes(15);
                        message = "Replay coaching events are queued until the relay supports them.";
                        return false;
                    }
                    if (uploadPath != null && CaptureOutbox.IsReplayBoost(uploadPath))
                    {
                        nextBoostCheck = DateTime.UtcNow.AddMinutes(15);
                        message = "Replay boost pickups are queued until the relay supports them.";
                        return false;
                    }
                    if (uploadPath != null && CaptureOutbox.IsReplayMechanics(uploadPath))
                    {
                        nextMechanicsCheck = DateTime.UtcNow.AddMinutes(15);
                        message = "Replay mechanics are queued until the relay supports them.";
                        return false;
                    }
                    if (uploadPath != null && CaptureOutbox.IsReplaySummary(uploadPath))
                    {
                        nextSummaryCheck = DateTime.UtcNow.AddMinutes(15);
                        message = "Replay scoreboards are queued until the relay supports them.";
                        return false;
                    }
                    message = "The relay needs a compatible batch endpoint. Queued batches remain on this PC.";
                    retryAfter = DateTime.UtcNow.AddMinutes(15);
                    return false;
                }
                if ((int)reply.StatusCode == 429)
                {
                    var header = reply.Headers.RetryAfter;
                    if (header != null)
                    {
                        var now = DateTimeOffset.UtcNow;
                        TimeSpan delay = header.Delta ?? (header.Date.GetValueOrDefault() - now);
                        if (delay > TimeSpan.Zero)
                        {
                            var due = now.UtcDateTime.AddTicks(Math.Min(delay.Ticks, DateTime.MaxValue.Ticks - now.Ticks - 1));
                            if (dailyUploadLimit)
                            {
                                // This quota applies to new uploads. Receipts for accepted batches can still be collected.
                                dailyUploadReset = due;
                                SaveDue(active, ".upload-reset", due);
                                message = "Private sync connected.";
                                return false;
                            }
                            if (due > retryAfter) retryAfter = due;
                        }
                    }
                }
                return true;
            }
        }

        private async Task UploadAsync(Device active, string path, CancellationToken token)
        {
            var body = new ByteArrayContent(CaptureOutbox.ReadBounded(path, CaptureOutbox.MaxPacked));
            body.Headers.ContentType = new MediaTypeHeaderValue("application/gzip");
            string endpoint = CaptureOutbox.IsReplayContext(path) ?
                (CaptureOutbox.IsWalkthroughContext(path) ? "/v11/context-batches/" :
                    CaptureOutbox.IsScoreboardContext(path) ? "/v10/context-batches/" : "/v9/context-batches/") :
                CaptureOutbox.IsGuestSeries(path) ? "/v8/series-batches/" :
                CaptureOutbox.IsSeries(path) ? "/v7/series-batches/" :
                CaptureOutbox.IsReplayCoaching(path) ? "/v6/replay-batches/" :
                CaptureOutbox.IsReplayBoost(path) ? "/v5/replay-batches/" :
                CaptureOutbox.IsReplayMechanics(path) ? "/v4/replay-batches/" :
                CaptureOutbox.IsReplaySummary(path) ? "/v3/replay-batches/" :
                CaptureOutbox.IsReplay(path) ? "/v2/replay-batches/" : "/v2/batches/";
            using (var reply = await SendContentAsync(new Uri(active.Origin), endpoint + CaptureOutbox.Id(path),
                HttpMethod.Put, active.Token, body, token).ConfigureAwait(false))
            {
                if (!await HandleStatusAsync(active, reply, path).ConfigureAwait(false)) return;
                int http = (int)reply.StatusCode;
                string expected = http == 202 ? "pending" : http == 200 ? "committed" : http == 422 ? "rejected" : null;
                if (expected == null) throw new HttpRequestException("Private upload unavailable.");
                var result = await ResponseJson(reply).ConfigureAwait(false);
                object state;
                if (!result.TryGetValue("status", out state) || !Object.Equals(state, expected))
                    throw new InvalidDataException("Unconfirmed private upload response.");
                lock (gate)
                {
                    if (active != device || disposed || !queue.Ready.Contains(path)) return;
                    KnownV2(active);
                    queue.Update(path, expected);
                    if (expected == "committed" && CaptureOutbox.IsScoreboardContext(path)) scoreboardContextConfirmed = true;
                    if (expected == "committed" && CaptureOutbox.IsWalkthroughContext(path)) walkthroughContextConfirmed = true;
                    if (CaptureOutbox.IsReplay(path))
                        nextReplayLane = CaptureOutbox.IsReplaySummary(path) ? 1 :
                            CaptureOutbox.IsReplayMechanics(path) ? 3 : CaptureOutbox.IsReplayBoost(path) ? 4 :
                            CaptureOutbox.IsReplayCoaching(path) ? 5 : CaptureOutbox.IsGuestSeries(path) ? 7 :
                            CaptureOutbox.IsReplayContext(path) ? 0 :
                            CaptureOutbox.IsSeries(path) ? 6 : 2;
                    if (expected == "pending" && queue.Sent.Count == 1) lastReceipt = DateTime.UtcNow;
                    message = expected == "pending" ? "Batch received by relay. Waiting for Norm to save it." :
                              expected == "committed" ? "Norm confirmed storage of a private batch." :
                              "Norm rejected a batch. Its local copy has been retained.";
                }
            }
        }

        private static void ReadIds(Dictionary<string, object> result, string key, string status,
            Dictionary<string, string> statuses)
        {
            object raw;
            if (!result.TryGetValue(key, out raw) || !(raw is System.Collections.IList))
                throw new InvalidDataException("Invalid receipt list.");
            foreach (object item in (System.Collections.IList)raw)
            {
                var id = item as string;
                string previous;
                if (id == null || !statuses.TryGetValue(id, out previous) || previous != "unknown")
                    throw new InvalidDataException("Unexpected receipt.");
                statuses[id] = status;
            }
        }

        private async Task ReceiptsAsync(Device active, List<string> paths, CancellationToken token)
        {
            var statuses = paths.ToDictionary(CaptureOutbox.Id, p => "unknown", StringComparer.Ordinal);
            string json = new JavaScriptSerializer().Serialize(new { ids = statuses.Keys.ToArray() });
            using (var reply = await SendAsync(new Uri(active.Origin), "/v2/receipts", HttpMethod.Post, active.Token,
                json, token).ConfigureAwait(false))
            {
                if (!await HandleStatusAsync(active, reply).ConfigureAwait(false)) return;
                if (reply.StatusCode != HttpStatusCode.OK) throw new HttpRequestException("Private receipts unavailable.");
                var result = await ResponseJson(reply).ConfigureAwait(false);
                ReadIds(result, "committed", "committed", statuses);
                ReadIds(result, "pending", "pending", statuses);
                ReadIds(result, "rejected", "rejected", statuses);
                lock (gate)
                {
                    if (active != device || disposed) return;
                    KnownV2(active);
                    foreach (string path in paths)
                        if (queue.Sent.Contains(path) && (contextAllowed || !CaptureOutbox.IsMatchContext(path)))
                        {
                            if (statuses[CaptureOutbox.Id(path)] == "committed" && CaptureOutbox.IsScoreboardContext(path))
                                scoreboardContextConfirmed = true;
                            if (statuses[CaptureOutbox.Id(path)] == "committed" && CaptureOutbox.IsWalkthroughContext(path))
                                walkthroughContextConfirmed = true;
                            queue.Update(path, statuses[CaptureOutbox.Id(path)]);
                        }
                    message = queue.Sent.Count > 0 ? "Waiting for Norm to save private batches." : "Private sync connected.";
                }
            }
        }

        private Task<HttpResponseMessage> SendAsync(Uri origin, string path, HttpMethod method, string token,
            string json, CancellationToken cancel)
        {
            HttpContent content = json == null ? null : new StringContent(json, Utf8, "application/json");
            return SendContentAsync(origin, path, method, token, content, cancel);
        }

        private async Task<HttpResponseMessage> SendContentAsync(Uri origin, string path, HttpMethod method, string token,
            HttpContent content, CancellationToken cancel)
        {
            using (content)
            {
                await network.WaitAsync(cancel).ConfigureAwait(false);
                try
                {
                    using (var request = new HttpRequestMessage(method, new Uri(origin, path)))
                    {
                        if (method == HttpMethod.Get && request.RequestUri.AbsolutePath == "/v2/series/scopes")
                            request.Headers.Add("X-Norm-Series-Version","8");
                        if (token != null) request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
                        request.Content = content;
                        return await client.SendAsync(request, cancel).ConfigureAwait(false);
                    }
                }
                finally { network.Release(); }
            }
        }

        private void PurgeFiles()
        {
            if (!Directory.Exists(directory)) return;
            File.Delete(credentialPath);
            File.Delete(Path.Combine(directory, "trimmed"));
            foreach (string ext in new[] { "batch", "open", "raw", "gz", "sent", "rejected", "committed", "retained", "proof", "tmp", "pace", "backoff", "upload-reset", "replayqueued", "seriesstart", "context-choice" })
                foreach (string file in Directory.GetFiles(directory, "*." + ext)) File.Delete(file);
        }

        private void Revoke(string status)
        {
            consent.Cancel();
            consent = new CancellationTokenSource();
            device = null;
            profileRequested = false;
            nextProfileCheck = DateTime.MinValue;
            contextAllowed = contextNeedsCleanup = false;
            seriesScopes = new SeriesScope[0];
            scopesValidThrough = scopeRefresh = scopesFetched = seriesActivity = nextSeriesUpload = nextContextCheck = DateTime.MinValue;
            nextWalkthroughContextCheck = nextScoreboardContextCheck = DateTime.MinValue;
            walkthroughContextConfirmed = scoreboardContextConfirmed = false;
            scopeSession = null;
            legacySeriesRelay = false;
            lastStartCleanup = DateTime.MinValue;
            capture = receiptCursor = null;
            pairing = localLoss = false;
            nextUpload = lastReceipt = retryAfter = nextSummaryCheck = nextMechanicsCheck = nextBoostCheck = nextCoachingCheck = DateTime.MinValue;
            dailyUploadReset = DateTime.MinValue;
            nextReplayLane = 0;
            message = status;
            try
            {
                if (queue != null) queue.Stop();
            }
            finally
            {
                queue = null;
                // Wait for any cleanup using this device's proof files to observe the cancellation.
                try { lock (cleanupGate) PurgeFiles(); }
                catch (IOException) { message = "Private sync stopped. Check permissions to clear saved sync files."; }
                catch (UnauthorizedAccessException) { message = "Private sync stopped. Check permissions to clear saved sync files."; }
            }
        }
        public void Dispose()
        {
            lock (gate)
            {
                if (disposed) return;
                disposed = true;
                lifetime.Cancel();
                consent.Cancel();
                if (queue != null)
                {
                    try { queue.Stop(); }
                    catch (IOException) { localLoss = true; }
                    catch (UnauthorizedAccessException) { localLoss = true; }
                }
            }
            worker.GetAwaiter().GetResult();
            client.Dispose();
        }
    }
}
