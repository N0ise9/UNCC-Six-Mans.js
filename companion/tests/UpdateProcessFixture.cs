using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;

namespace NormCompanion
{
    // Two builds of this console fixture use the real update helper without opening the player's app or profile.
    internal static class UpdateProcessFixture
    {
        private sealed class ReleaseHost : HttpMessageHandler
        {
            private readonly string folder;
            internal ReleaseHost(string folder) { this.folder = folder; }

            protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellation)
            {
                string url = request.RequestUri.AbsoluteUri;
                string file;
                if (url == "https://updates.invalid/download/update.json") file = "update.json";
                else if (url == "https://updates.invalid/download/Norm%20Companion%20App.exe") file = "release.exe";
                else throw new InvalidOperationException("Unexpected fixture URL: " + url);
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) {
                    Content = new ByteArrayContent(File.ReadAllBytes(Path.Combine(folder, file)))
                });
            }
        }

        internal static int Main(string[] args)
        {
            string folder = Environment.GetEnvironmentVariable("NORM_UPDATE_PROCESS_FIXTURE");
            if (String.IsNullOrEmpty(folder)) return 2;
            string stage = Path.Combine(folder, "staging");
            if (args.Length > 0 && args[0] == CompanionUpdater.ApplyArg)
            {
                CompanionUpdater.RunHelper(args, stage);
                return 0;
            }
            var metadata = Assembly.GetExecutingAssembly().GetCustomAttributes<AssemblyMetadataAttribute>()
                .ToDictionary(a => a.Key, a => a.Value);
            long build = Int64.Parse(metadata["NormUpdateBuild"], CultureInfo.InvariantCulture);
            if (args.Length == 1 && (args[0] == "--exercise-update" || args[0] == "--cancel-update"))
            {
                using (var http = new HttpClient(new ReleaseHost(folder)))
                {
                    var updater = new CompanionUpdater(BrowserLaunch.VerifiedRelay(), build, metadata["NormUpdateKey"], stage, http);
                    using (var pending = updater.CheckAsync(CancellationToken.None).GetAwaiter().GetResult())
                    using (var prepared = updater.PrepareInstallAsync(pending, false, CancellationToken.None).GetAwaiter().GetResult())
                    {
                        if (prepared == null) return 3;
                        if (args[0] == "--cancel-update") return 0;
                        return prepared.Commit() ? 0 : 3;
                    }
                }
            }
            if (args.Length != 1 || args[0] != "--norm-updated-tray") return 4;
            if (build == 2 && File.Exists(Path.Combine(folder, "simulate-crash"))) return 5;
            CompanionUpdater.SignalReady();
            File.WriteAllText(Path.Combine(folder, "reopened"), build.ToString(CultureInfo.InvariantCulture) + "\n" + Assembly.GetExecutingAssembly().Location);
            return 0;
        }
    }
}
