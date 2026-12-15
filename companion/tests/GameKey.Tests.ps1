$ErrorActionPreference = 'Stop'
$fixture = @'
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Web.Script.Serialization;
using Json = System.Collections.Generic.Dictionary<string, object>;

namespace NormCompanion
{
    public static class GameKeyFixture
    {
        static string Capture(string root, string matchId, string owner)
        {
            var rows = new List<string>();
            var capture = new MatchCapture(Path.Combine(root, "captures", "matches"), r => { }, s => { },
                (id, seq, row) => rows.Add(row), Path.Combine(root, "game-key.dpapi"));
            var data = new Json {
                { "Players", new object[] { new Json { { "PrimaryId", owner }, { "Name", "Private display name" }, { "TeamNum", 0 } },
                    new Json { { "TeamNum", 1 } } } },
                { "Game", new Json { {"PlaylistId",24},{"TimeSeconds",300},{"bReplay",false},{"bHasWinner",false} } }
            };
            if (matchId != null) data["MatchGuid"] = matchId;
            capture.Process(new Json { { "Event", "MatchInitialized" }, { "Data", data } }, owner);
            capture.Process(new Json { { "Event", "UpdateState" }, { "Data", data } }, owner);
            capture.Finish("disconnected", null);
            if (rows.Count < 3 || rows.Any(s => s.Contains(owner) || s.Contains("Private display name") ||
                (matchId != null && s.Contains(matchId))) || rows.Skip(1).Any(s => s.Contains("gameKey")))
                throw new Exception("Unexpected record fields");
            var start = new JavaScriptSerializer().Deserialize<Json>(rows[0]);
            return start.ContainsKey("gameKey") ? (string)start["gameKey"] : null;
        }

        public static void Run(string fixture)
        {
            string a = Path.Combine(fixture, "install-a"), b = Path.Combine(fixture, "install-b");
            string owner = "Steam|private-steam-id|0", match = Guid.NewGuid().ToString("D");
            if (Capture(a, null, owner) != null || Capture(a, Guid.Empty.ToString("N"), owner) != null ||
                File.Exists(Path.Combine(a, "game-key.dpapi")))
                throw new Exception("Local or unidentified matches should not receive a game key");
            string first = Capture(a, match, owner);
            Guid guid;
            if (!Guid.TryParseExact(first, "D", out guid) || first[14] != '8') throw new Exception("Invalid derived game key");
            if (Capture(a, match.ToUpperInvariant(), owner) != first) throw new Exception("Reconnect did not retain game key");
            if (MatchIdentity.Derive(Path.Combine(a, "game-key.dpapi"), owner, new Guid(match).ToString("N")) != first)
                throw new Exception("The replay GUID did not resolve to the live collector's match key");
            if (Capture(a, Guid.NewGuid().ToString("D"), owner) == first || Capture(b, match, owner) == first ||
                Capture(a, match, "Epic|another-player|0") == first) throw new Exception("Game key escaped its scope");
            File.WriteAllBytes(Path.Combine(a, "game-key.dpapi"), new byte[] { 1, 2, 3 });
            if (Capture(a, match, owner) != null) throw new Exception("Unusable secrets must not generate unstable keys");
        }
    }
}
'@
$dir = Join-Path ([IO.Path]::GetTempPath()) ('norm-gamekey-' + [guid]::NewGuid())
try {
    [void][IO.Directory]::CreateDirectory($dir)
    $fixturePath = Join-Path $dir 'GameKeyFixture.cs'
    [IO.File]::WriteAllText($fixturePath, $fixture)
    Add-Type -Path @($fixturePath, (Join-Path $PSScriptRoot '..\Collector.cs'), (Join-Path $PSScriptRoot '..\ContextGeometry.cs'), (Join-Path $PSScriptRoot '..\SeriesScope.cs'), (Join-Path $PSScriptRoot '..\MatchIdentity.cs'), (Join-Path $PSScriptRoot '..\RocketLeagueFeedDiagnostics.cs')) -ReferencedAssemblies System,System.Core,System.Web.Extensions,System.Security
    [NormCompanion.GameKeyFixture]::Run($dir)
    'Private game key fixture checks passed.'
} finally {
    $expected = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\') + '\norm-gamekey-'
    if ([IO.Path]::GetFullPath($dir).StartsWith($expected,[StringComparison]::OrdinalIgnoreCase) -and [IO.Directory]::Exists($dir)) {
        [IO.Directory]::Delete($dir, $true)
    }
}
