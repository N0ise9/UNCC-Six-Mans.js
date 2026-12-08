$ErrorActionPreference = 'Stop'
Add-Type -Path (Join-Path $PSScriptRoot '..\PrivateSync.cs') -ReferencedAssemblies System,System.Core,System.Web.Extensions,System.Security,System.Net.Http
$root = Join-Path ([IO.Path]::GetTempPath()) ('norm-sync-' + [guid]::NewGuid())
[void][IO.Directory]::CreateDirectory($root)
$state = Join-Path $root 'state'
$mode = Join-Path $root 'mode'
$retry = Join-Path $root 'retry-attempted'
$utf8 = New-Object Text.UTF8Encoding($false)
$admin = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')
$owner = 'Epic|fixture-user|0'
$other = 'Steam|other-fixture|0'
$link = [guid]::NewGuid().ToString('D')
$key = Join-Path $state 'private-sync\pair.dpapi'
$server = $null
$sync = $null

function Mode([string]$value) { [IO.File]::WriteAllText($mode, $value, $utf8) }
function Api([string]$path, $data) {
    Invoke-RestMethod -UseBasicParsing -TimeoutSec 5 -Method Post -Uri "$origin/v1/admin/$path" -ContentType 'application/json' -Headers @{ Authorization = "Bearer $admin" } -Body ($data | ConvertTo-Json -Compress)
}
function Code {
    (Api 'enroll' @{link=$link; guild='123456789012345678'; user='123456789012345679'; playerId=$owner}).code
}
function WaitFor([scriptblock]$condition, [string]$description) {
    $deadline = [DateTime]::UtcNow.AddSeconds(15)
    while (-not (& $condition)) {
        if ([DateTime]::UtcNow -ge $deadline) { throw "Timed out waiting for $description" }
        Start-Sleep -Milliseconds 125
    }
}
function Match([string]$id) {
    $utc = [DateTime]::UtcNow.ToString('o')
    $sync.RecordWritten($id, 0, (@{kind='start';session=$id;version=1;utc=$utc} | ConvertTo-Json -Compress))
    $sync.RecordWritten($id, 1, (@{kind='sample';self=@{Goals=2};game=@{blueScore=2};utc=$utc} | ConvertTo-Json -Compress))
    $sync.RecordWritten($id, 2, (@{kind='end';reason='left-match';partial=$true;utc=$utc} | ConvertTo-Json -Compress))
}
function RejectPair([string]$text, [string]$id) {
    $failed = $false
    try { $sync.PairAsync($text, $id).GetAwaiter().GetResult() } catch { $failed = $true }
    if (-not $failed) { throw 'Pairing unexpectedly succeeded' }
}
try {
    Mode 'ok'
    $start = New-Object Diagnostics.ProcessStartInfo
    $start.FileName = (Get-Command node).Source
    $start.Arguments = '"' + (Join-Path $PSScriptRoot 'private-sync-server.mjs') + '" "' + $root + '"'
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardInput = $true
    $start.RedirectStandardOutput = $true
    $start.EnvironmentVariables['NORM_SYNC_FIXTURE_KEY'] = $admin
    $server = [Diagnostics.Process]::Start($start)
    $ready = $server.StandardOutput.ReadLineAsync()
    if (-not $ready.Wait(10000) -or $ready.Result -notmatch '^\d+$') { throw 'Local relay failed to start' }
    $origin = 'http://127.0.0.1:' + $ready.Result
    $sync = [NormCompanion.PrivateSync]::new($state, $owner)
    Match ([guid]::NewGuid().ToString('D'))
    if (Test-Path $state) { throw 'Unpaired capture wrote sync data' }
    $code = Code
    foreach ($bad in @('http://example.invalid','http://localhost','https://example.invalid/path','https://user@example.invalid','https://example.invalid?q=1','https://example.invalid#test')) {
        RejectPair "$bad $code" $owner
    }
    RejectPair "$origin $code" $other
    Mode 'redirect'
    RejectPair "$origin $code" $owner
    if (Test-Path (Join-Path $root 'redirect-followed')) { throw 'Pair request followed a redirect' }
    Mode 'offline'
    $sync.PairAsync("$origin $code", $owner).GetAwaiter().GetResult()
    if ($sync.PairedPlayerId -cne $owner -or -not (Test-Path $key)) { throw 'Pairing did not persist' }
    $first = [guid]::NewGuid().ToString('D')
    Match $first
    WaitFor { Test-Path $retry } 'local relay failure'
    $sync.Dispose()
    $sync = $null
    $batch = @(Get-ChildItem -LiteralPath (Split-Path $key) -Filter '*.batch')[-1]
    [IO.File]::AppendAllText($batch.FullName, '{"partial', $utf8)
    Mode 'ok'
    $sync = [NormCompanion.PrivateSync]::new($state, $owner)
    if ($sync.PairedPlayerId -cne $owner) { throw 'Windows pairing did not restore' }
    WaitFor { @( (Api 'pull' @{}).items ).Count -eq 3 } 'restored batch'
    $rows = @((Api 'pull' @{}).items)
    if (($rows.seq -join ',') -ne '0,1,2' -or $rows[2].record.partial -ne $true -or $rows[1].record.self.Goals -ne 2) {
        throw 'Final sample, early departure or ordering lost'
    }
    [IO.File]::Delete($retry)
    Mode 'busy'
    Match ([guid]::NewGuid().ToString('D'))
    WaitFor { Test-Path $retry } 'rate limit'
    Mode 'ok'
    WaitFor { @((Api 'pull' @{}).items).Count -eq 6 } 'retry after 429'
    [void](Api 'revoke' @{link=$link})
    Match ([guid]::NewGuid().ToString('D'))
    WaitFor { -not $sync.PairedPlayerId } 'revoked pairing to stop'
    if (Test-Path $key) { throw 'Revoked credential survived' }
    Match ([guid]::NewGuid().ToString('D'))
    if (@(Get-ChildItem (Split-Path $key) -Filter '*.batch').Count) { throw 'Revoked queue survived' }

    $link = [guid]::NewGuid().ToString('D')
    $sync.PairAsync("$origin $(Code)", $owner).GetAwaiter().GetResult()
    Mode 'offline'
    Match ([guid]::NewGuid().ToString('D'))
    $sync.Dispose()
    $sync = [NormCompanion.PrivateSync]::new($state, $other)
    if ($sync.PairedPlayerId -or (Test-Path $key) -or @(Get-ChildItem (Split-Path $key) -Filter '*.batch').Count) {
        throw 'Private data carried over to a different selected account'
    }
    $sync.SetOwner($owner)
    Mode 'ok'
    $sync.PairAsync("$origin $(Code)", $owner).GetAwaiter().GetResult()
    $sync.UnpairAsync().GetAwaiter().GetResult()
    if ($sync.PairedPlayerId -or (Test-Path $key)) { throw 'Manual unpair did not clear pairing' }
    'Windows private sync passed against the loopback SQLite relay.'
} finally {
    if ($sync) { $sync.Dispose() }
    if ($server) {
        $server.StandardInput.Close()
        if (-not $server.WaitForExit(5000)) { $server.Kill(); $server.WaitForExit() }
        $server.Dispose()
    }
    $expected = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\') + '\norm-sync-'
    if ([IO.Path]::GetFullPath($root).StartsWith($expected,[StringComparison]::OrdinalIgnoreCase)) {
        [IO.Directory]::Delete($root, $true)
    }
}
