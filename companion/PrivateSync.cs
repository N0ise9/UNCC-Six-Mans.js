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
    public sealed class PrivateSync : IDisposable
    {
        private const int MaxBatchBytes = 47 * 1024, MaxBatchRows = 24, MaxBatches = 2000;
        private const long MaxQueueBytes = 16 * 1024 * 1024;
        private static readonly TimeSpan Retention = TimeSpan.FromDays(7);
        private static readonly Encoding Utf8 = new UTF8Encoding(false);
        private static readonly Regex Secret = new Regex(@"\A[A-Za-z0-9_-]{43}\z");
        private static readonly Regex OriginForm = new Regex(
            @"\Ahttps?://(?:\[[0-9A-Fa-f:.]+\]|[a-zA-Z0-9.-]+)(?::[0-9]{1,5})?/?\z", RegexOptions.IgnoreCase);
        private readonly object gate = new object();
        private readonly SemaphoreSlim network = new SemaphoreSlim(1, 1);
        private readonly CancellationTokenSource lifetime = new CancellationTokenSource();
        private readonly HttpClient client;
        private readonly string directory, credentialPath;
        private readonly List<Batch> pending = new List<Batch>();
        private readonly Task worker;
        private CancellationTokenSource consent = new CancellationTokenSource();
        private Device device;
        private Batch tail;
        private string owner, capture;
        private long next, bytes;
        private bool pairing, paused, disposed, lost;
        private string message = "Private sync is off.";

        private sealed class Device
        {
            public string Origin { get; set; }
            public string Token { get; set; }
            public string Owner { get; set; }
            public string Id { get; set; }
        }

        private sealed class Batch
        {
            public string Path;
            public long Bytes;
            public int Rows;
            public DateTime Created;
        }

        public string PairedPlayerId { get { lock (gate) return device == null ? null : device.Owner; } }
        public string StatusMessage
        {
            get { lock (gate) return message + (lost ? " Some older records could not be synced; local captures remain available." : ""); }
        }

        public PrivateSync(string stateDirectory, string currentPlayerId)
        {
            directory = Path.Combine(Path.GetFullPath(stateDirectory), "private-sync");
            credentialPath = Path.Combine(directory, "pair.dpapi");
            owner = currentPlayerId;
            client = new HttpClient(new HttpClientHandler { AllowAutoRedirect = false, UseCookies = false }) {
                Timeout = TimeSpan.FromSeconds(12), MaxResponseContentBufferSize = 16 * 1024
            };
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

        public async Task PairAsync(string pairingString, string currentPlayerId)
        {
            string[] parts = Regex.Split((pairingString ?? "").Trim(), @"\s+");
            Uri origin = parts.Length == 2 ? Origin(parts[0]) : null;
            if (origin == null || !Secret.IsMatch(parts[1]))
                throw new InvalidOperationException("Enter the complete private pairing string from Norm.");
            CancellationToken token;
            lock (gate)
            {
                if (disposed || pairing || device != null || String.IsNullOrWhiteSpace(owner) || owner != currentPlayerId)
                    throw new InvalidOperationException("Select your player and disconnect any existing pairing first.");
                pairing = true;
                token = consent.Token;
            }
            try
            {
                string payload = new JavaScriptSerializer().Serialize(new { code = parts[1], playerId = currentPlayerId });
                using (var result = await SendAsync(origin, "/v1/pair", HttpMethod.Post, null, payload, token).ConfigureAwait(false))
                {
                    if (!result.IsSuccessStatusCode) throw new InvalidOperationException();
                    var response = new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(
                        await result.Content.ReadAsStringAsync().ConfigureAwait(false));
                    object issued;
                    if (response == null || !response.TryGetValue("token", out issued) ||
                        !(issued is string) || !Secret.IsMatch((string)issued)) throw new InvalidOperationException();
                    lock (gate)
                    {
                        token.ThrowIfCancellationRequested();
                        var fresh = new Device { Origin = origin.GetLeftPart(UriPartial.Authority), Token = (string)issued,
                            Owner = currentPlayerId, Id = Guid.NewGuid().ToString("N") };
                        Directory.CreateDirectory(directory);
                        byte[] clear = Utf8.GetBytes(new JavaScriptSerializer().Serialize(fresh));
                        byte[] secret = ProtectedData.Protect(clear, null, DataProtectionScope.CurrentUser);
                        string temp = Path.Combine(directory, Guid.NewGuid().ToString("N") + ".tmp");
                        try { File.WriteAllBytes(temp, secret); File.Move(temp, credentialPath); }
                        finally { Array.Clear(clear, 0, clear.Length); File.Delete(temp); }
                        device = fresh;
                        paused = false;
                        lost = false;
                        message = "Private sync is paired. New captures will be synced.";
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

        // Called only for new, sanitized records emitted by Collector. Never reads the local capture archive.
        public void RecordWritten(string session, int seq, string json)
        {
            lock (gate)
            {
                if (disposed || device == null || device.Owner != owner) return;
                try
                {
                    Guid id;
                    if (!Guid.TryParseExact(session, "D", out id) || seq < 0 || String.IsNullOrEmpty(json) ||
                        json.Length > 8192 || json.IndexOfAny(new[] { '\r', '\n' }) >= 0) return;
                    var record = new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(json);
                    object rawKind;
                    if (record == null || !record.TryGetValue("kind", out rawKind) || !(rawKind is string)) return;
                    string kind = (string)rawKind;
                    if (seq == 0 && kind == "start") capture = session;
                    if (capture != session) return; // Pairing during a match starts syncing with the next capture.
                    string line = "{\"capture\":\"" + id.ToString("D") + "\",\"seq\":" +
                        seq.ToString(CultureInfo.InvariantCulture) + ",\"record\":" + json + "}";
                    byte[] buffer = Utf8.GetBytes(line + "\n");
                    if (tail == null || tail.Bytes + buffer.Length > MaxBatchBytes || tail.Rows >= MaxBatchRows)
                    {
                        next = Math.Max(next + 1, DateTime.UtcNow.Ticks);
                        tail = new Batch { Path = Path.Combine(directory, device.Id + "-" + next.ToString("D19",
                            CultureInfo.InvariantCulture) + ".batch"), Created = DateTime.UtcNow };
                        pending.Add(tail);
                    }
                    using (var output = new FileStream(tail.Path, FileMode.Append, FileAccess.Write, FileShare.Read))
                        output.Write(buffer, 0, buffer.Length);
                    tail.Bytes += buffer.Length;
                    tail.Rows++;
                    bytes += buffer.Length;
                    if (kind == "end") { capture = null; tail = null; }
                    TrimQueue();
                }
                catch (Exception) { lost = true; message = "Private sync could not queue a record. Check available storage."; }
            }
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
                if (saved == null || String.IsNullOrEmpty(owner) || saved.Owner != owner || Origin(saved.Origin) == null ||
                    !Secret.IsMatch(saved.Token ?? "") || !Guid.TryParseExact(saved.Id, "N", out id))
                    throw new InvalidDataException();
                device = saved;
                foreach (string path in Directory.GetFiles(directory, "*.batch").OrderBy(p => p, StringComparer.Ordinal))
                {
                    string name = Path.GetFileNameWithoutExtension(path);
                    long stamp;
                    if (!name.StartsWith(saved.Id + "-", StringComparison.Ordinal) ||
                        !Int64.TryParse(name.Substring(saved.Id.Length + 1), out stamp) ||
                        stamp < 1 || stamp > DateTime.MaxValue.Ticks) { File.Delete(path); continue; }
                    var entry = new Batch { Path = path, Bytes = new FileInfo(path).Length, Created = new DateTime(stamp, DateTimeKind.Utc) };
                    pending.Add(entry);
                    bytes += entry.Bytes;
                    next = Math.Max(next, stamp);
                }
                // An append is committed by its final newline. Keep all earlier complete records after a power loss.
                if (pending.Count > 0)
                {
                    var last = pending[pending.Count - 1];
                    using (var stream = new FileStream(last.Path, FileMode.Open, FileAccess.ReadWrite, FileShare.Read))
                    {
                        long length = stream.Length;
                        while (length > 0)
                        {
                            stream.Position = length - 1;
                            if (stream.ReadByte() == 10) break;
                            length--;
                        }
                        if (length < last.Bytes)
                        {
                            stream.SetLength(length);
                            bytes -= last.Bytes - length;
                            last.Bytes = length;
                            lost = true;
                            File.WriteAllText(Path.Combine(directory, "trimmed"), "");
                        }
                    }
                    if (last.Bytes == 0) Remove(last);
                }
                TrimQueue();
                lost = lost || File.Exists(Path.Combine(directory, "trimmed"));
                message = "Private sync is paired.";
            }
            catch (Exception) { Revoke("Saved pairing could not be restored. Pair again to enable sync."); }
        }

        private void TrimQueue()
        {
            DateTime cutoff = DateTime.UtcNow - Retention;
            while (pending.Count > 0 && (pending.Count > MaxBatches || bytes > MaxQueueBytes || pending[0].Created < cutoff))
            {
                lost = true;
                File.WriteAllText(Path.Combine(directory, "trimmed"), "");
                Remove(pending[0]);
            }
        }

        private void Remove(Batch batch)
        {
            File.Delete(batch.Path);
            if (pending.Remove(batch)) bytes -= batch.Bytes;
            if (tail == batch) tail = null;
        }

        // Segments are immutable as soon as a request picks them up. A crash after a relay acknowledgement
        // can resend a batch with the same (capture, seq) keys, which the relay deduplicates.
        private async Task RunAsync()
        {
            int failures = 0;
            while (!lifetime.IsCancellationRequested)
            {
                Device active = null;
                CancellationToken token = lifetime.Token;
                int delay = 1000;
                try
                {
                    Batch batch;
                    string payload;
                    lock (gate)
                    {
                        active = device;
                        if (active != null && !disposed && pending.Count > 0) TrimQueue();
                        if (disposed || active == null || paused || pending.Count == 0) { batch = null; payload = null; }
                        else
                        {
                            batch = pending.FirstOrDefault();
                            if (batch == tail) tail = null;
                            token = consent.Token;
                            payload = batch == null ? null : "{\"records\":[" + String.Join(",", File.ReadAllLines(batch.Path, Utf8)) + "]}";
                        }
                    }
                    if (batch != null)
                    {
                        using (var reply = await SendAsync(new Uri(active.Origin), "/v1/records", HttpMethod.Post,
                            active.Token, payload, token).ConfigureAwait(false))
                        {
                            lock (gate)
                            {
                                if (active != device || disposed) continue;
                                if (reply.StatusCode == HttpStatusCode.OK)
                                {
                                    Remove(batch);
                                    message = "Private sync is connected.";
                                    failures = 0;
                                    delay = pending.Count == 0 ? 1000 : 20;
                                }
                                else if (reply.StatusCode == HttpStatusCode.Unauthorized || reply.StatusCode == HttpStatusCode.Forbidden)
                                    Revoke("Private pairing was revoked. Pending uploads were cleared.");
                                else if ((int)reply.StatusCode == 429 || (int)reply.StatusCode >= 500 || (int)reply.StatusCode == 408)
                                {
                                    delay = Backoff(++failures);
                                    var after = reply.Headers.RetryAfter;
                                    if (after != null)
                                    {
                                        var wait = after.Delta ?? (after.Date.GetValueOrDefault() - DateTimeOffset.UtcNow);
                                        delay = Math.Max(delay, (int)Math.Min(Int32.MaxValue, Math.Max(0, wait.TotalMilliseconds)));
                                    }
                                    message = "Private relay is busy or unavailable. Queued uploads will retry.";
                                }
                                else
                                {
                                    paused = true;
                                    message = "Private relay rejected the queued data. Sync is paused; local recording continues.";
                                }
                            }
                        }
                    }
                    else failures = 0;
                }
                catch (OperationCanceledException) { if (!token.IsCancellationRequested) delay = Retry(active, ++failures); }
                catch (Exception) { delay = Retry(active, ++failures); }
                try { await Task.Delay(delay, token).ConfigureAwait(false); }
                catch (OperationCanceledException) { }
            }
        }

        private static int Backoff(int failures) { return Math.Min(300000, 1000 << Math.Min(failures, 9)); }

        private int Retry(Device active, int failures)
        {
            lock (gate) if (active != null && active == device)
                message = "Private relay is unreachable. Queued uploads will retry.";
            return Backoff(failures);
        }

        private async Task<HttpResponseMessage> SendAsync(Uri origin, string path, HttpMethod method, string token,
            string json, CancellationToken cancel)
        {
            await network.WaitAsync(cancel).ConfigureAwait(false);
            try
            {
                using (var request = new HttpRequestMessage(method, new Uri(origin, path)))
                {
                    if (token != null) request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
                    if (json != null) request.Content = new StringContent(json, Utf8, "application/json");
                    return await client.SendAsync(request, cancel).ConfigureAwait(false);
                }
            }
            finally { network.Release(); }
        }

        private void PurgeFiles()
        {
            if (!Directory.Exists(directory)) return;
            File.Delete(credentialPath);
            foreach (string path in Directory.GetFiles(directory, "*.batch")) File.Delete(path);
            File.Delete(Path.Combine(directory, "trimmed"));
        }

        private void Revoke(string status)
        {
            consent.Cancel();
            consent = new CancellationTokenSource();
            device = null;
            pairing = false;
            paused = false;
            capture = null;
            pending.Clear();
            tail = null;
            bytes = 0;
            lost = false;
            message = status;
            try { PurgeFiles(); }
            catch (IOException) { message = "Private sync stopped, but saved files could not be cleared. Check storage permissions."; }
            catch (UnauthorizedAccessException) { message = "Private sync stopped, but saved files could not be cleared. Check storage permissions."; }
        }

        public void Dispose()
        {
            lock (gate)
            {
                if (disposed) return;
                disposed = true;
                lifetime.Cancel();
                consent.Cancel();
            }
            worker.GetAwaiter().GetResult();
            client.Dispose();
        }
    }
}
