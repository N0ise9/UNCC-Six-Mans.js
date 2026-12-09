using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;

namespace NormCompanion
{
    internal static class UpdateDownloadTests
    {
        private const long Version = 1750000000001;
        private static readonly Uri Origin = new Uri("https://fixture.invalid");

        internal sealed class ReleaseHost : HttpMessageHandler
        {
            internal string Manifest;
            internal byte[] Candidate;
            internal bool Redirect;
            internal TaskCompletionSource<bool> ManifestGate;
            internal int ManifestRequests;
            internal int ExecutableRequests;

            protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken token)
            {
                if (request.Method != HttpMethod.Get || request.Headers.Authorization != null)
                    throw new InvalidOperationException("Update check must be a credential-free GET.");
                string url = request.RequestUri.AbsoluteUri;
                if (url == "https://fixture.invalid/download/update.json")
                {
                    Interlocked.Increment(ref ManifestRequests);
                    var gate = ManifestGate;
                    if (gate != null) await gate.Task.ConfigureAwait(false);
                    var response = new HttpResponseMessage(Redirect ? HttpStatusCode.Redirect : HttpStatusCode.OK);
                    if (Redirect) response.Headers.Location = new Uri("https://elsewhere.invalid/manifest");
                    response.Content = new StringContent(Manifest);
                    return response;
                }
                if (url != "https://fixture.invalid/download/Norm%20Companion%20App.exe")
                    throw new InvalidOperationException("Unexpected companion download address: " + url);
                ExecutableRequests++;
                return new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(Candidate) };
            }
        }

        internal static string Manifest(RSA rsa, long build, int size, string digest)
        {
            string message = String.Format(CultureInfo.InvariantCulture,
                "Norm Companion App update v1\n{0}\n{1}\n{2}\n", build, size, digest);
            var signature = rsa.SignData(Encoding.ASCII.GetBytes(message), HashAlgorithmName.SHA256, RSASignaturePadding.Pkcs1);
            return new JavaScriptSerializer().Serialize(new Dictionary<string, object> {
                { "build", build }, { "size", size }, { "sha256", digest }, { "signature", Convert.ToBase64String(signature) }
            });
        }

        private static void Rejected(CompanionUpdater updater, ReleaseHost host, bool beforeDownload)
        {
            int before = host.ExecutableRequests;
            try { using (updater.CheckAsync(CancellationToken.None).GetAwaiter().GetResult()) { } }
            catch (Exception ex)
            {
                if (!(ex is InvalidDataException || ex is HttpRequestException))
                    throw;
                if (beforeDownload && host.ExecutableRequests != before)
                    throw new Exception("The app requested executable bytes using an invalid manifest.");
                return;
            }
            throw new Exception("Update check accepted an invalid release.");
        }

        internal static void Run(string scratch)
        {
            string root = Path.Combine(scratch, "update-checks");
            var host = new ReleaseHost();
            var bytes = Encoding.UTF8.GetBytes("fixture payload");
            string digest;
            using (var stream = new MemoryStream(bytes)) digest = CompanionRelease.HashOf(stream);
            using (var rsa = new RSACryptoServiceProvider(3072) { PersistKeyInCsp = false })
            using (var http = new HttpClient(host))
            {
                string key = Convert.ToBase64String(rsa.ExportParameters(false).Modulus);
                var updater = new CompanionUpdater(Origin, Version - 1, key, root, http);
                string manifest = Manifest(rsa, Version, bytes.Length, digest);
                host.Manifest = manifest;
                host.Candidate = bytes;
                using (var release = updater.CheckAsync(CancellationToken.None).GetAwaiter().GetResult())
                    if (release == null || !File.ReadAllBytes(Path.Combine(release.DirectoryPath, "candidate.bin")).SequenceEqual(bytes))
                        throw new Exception("A genuine signed release failed to stage.");
                if (Directory.GetFileSystemEntries(root).Length != 0) throw new Exception("Discarding an update left staged files behind.");
                foreach (long installedBuild in new[] { Version, Version + 1 })
                {
                    var current = new CompanionUpdater(Origin, installedBuild, key, root, http);
                    if (current.CheckAsync(CancellationToken.None).GetAwaiter().GetResult() != null || host.ExecutableRequests != 1)
                        throw new Exception("Current or older releases must not initiate a download.");
                }
                host.Redirect = true;
                Rejected(updater, host, true);
                host.Redirect = false;
                host.Manifest = manifest.Replace(digest, new string('0', 64));
                Rejected(updater, host, true);
                host.Manifest = Manifest(rsa, Version, CompanionRelease.MaxBytes + 1, digest);
                Rejected(updater, host, true);
                host.Manifest = new string(' ', 8193);
                Rejected(updater, host, true);
                host.Manifest = manifest;
                foreach (var damaged in new[] { bytes.Take(bytes.Length - 1).ToArray(), new byte[bytes.Length], new byte[bytes.Length + 1] })
                {
                    host.Candidate = damaged;
                    Rejected(updater, host, false);
                    if (Directory.GetFileSystemEntries(root).Length != 0) throw new Exception("Failed download left a runnable update.");
                }
                File.WriteAllText(Path.Combine(root, "last-failure"), Version.ToString(CultureInfo.InvariantCulture));
                int before = host.ExecutableRequests;
                if (updater.CheckAsync(CancellationToken.None).GetAwaiter().GetResult() != null || host.ExecutableRequests != before)
                    throw new Exception("A release just rolled back would be installed again immediately.");
            }
        }
    }
}
