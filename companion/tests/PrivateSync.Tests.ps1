$ErrorActionPreference = 'Stop'
$sources = @(Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot '..') -Filter '*.cs' -File | ForEach-Object FullName)
$sources += 'OutboxTests.cs','CaptureCleanupTests.cs','ReplayUploadTests.cs' | ForEach-Object { Join-Path $PSScriptRoot $_ }
Add-Type -Path $sources -ReferencedAssemblies System,System.Core,System.Web.Extensions,System.Security,System.Net.Http,System.Drawing,System.Windows.Forms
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
function V2([string]$command, $body) {
    Invoke-RestMethod -UseBasicParsing -TimeoutSec 5 -Method Post -Uri "$origin/v2/admin/$command" -ContentType 'application/json' -Headers @{ Authorization = "Bearer $admin" } -Body ($body | ConvertTo-Json -Depth 6 -Compress)
}
function New-TestSync([string]$id) {
    [NormCompanion.OutboxTests]::Connect($state,$id)
}
function BatchFiles([string]$ext) {
    if (Test-Path (Split-Path $key)) { Get-ChildItem -LiteralPath (Split-Path $key) -Filter ("*." + $ext) }
}
function Read-Records($batch) {
    $bytes = [Convert]::FromBase64String($batch.body)
    $stream = [IO.MemoryStream]::new($bytes)
    $zip = [IO.Compression.GZipStream]::new($stream,[IO.Compression.CompressionMode]::Decompress)
    $reader = [IO.StreamReader]::new($zip)
    try { foreach ($line in ($reader.ReadToEnd().Trim() -split "`n")) { $line | ConvertFrom-Json } }
    finally { $reader.Dispose(); $stream.Dispose() }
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
function Match([string]$id, [int]$syncRows = 3) {
    $utc = [DateTime]::UtcNow.ToString('o')
    $rows = @(
        (@{kind='start';session=$id;version=1;utc=$utc} | ConvertTo-Json -Compress)
        (@{kind='sample';self=@{Goals=2};game=@{blueScore=2};utc=$utc} | ConvertTo-Json -Compress)
        (@{kind='end';reason='left-match';partial=$true;utc=$utc} | ConvertTo-Json -Compress)
    )
    [void][NormCompanion.CaptureCleanupTests]::WriteRecording($state, $id, $rows)
    for ($seq=0; $seq -lt $syncRows; $seq++) { $sync.RecordWritten($id, $seq, $rows[$seq]) }
}
function HasRecording([string]$id) { Test-Path -LiteralPath (Join-Path $state "captures\matches\$id.jsonl.gz") }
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
    [NormCompanion.OutboxTests]::Verified((Join-Path $root 'verified-state'), $origin)
    $sync = New-TestSync $owner
    $localOnly = [guid]::NewGuid().ToString('D')
    Match $localOnly
    if (Test-Path (Split-Path $key)) { throw 'Unpaired capture wrote sync data' }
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
    $second = [guid]::NewGuid().ToString('D')
    Match $first
    Match $second
    if (@(BatchFiles 'open').Count -ne 1 -or (Test-Path (Join-Path $root 'puts'))) {
        throw 'Short matches triggered an immediate upload or did not share a segment'
    }
    WaitFor { Test-Path $retry } 'failed remote attempt'
    $sync.Dispose()
    $sync = $null
    if (@(BatchFiles 'gz').Count -ne 1 -or !(HasRecording $first) -or !(HasRecording $second)) {
        throw 'Offline upload lost a batch or recording'
    }
    Mode 'ok'
    $sync = New-TestSync $owner
    if ($sync.PairedPlayerId -cne $owner) { throw 'Windows pairing did not restore' }
    WaitFor { @( (V2 'pull' @{}).items ).Count -eq 1 } 'restored batch on actual relay'
    $batch = @((V2 'pull' @{}).items)[0]
    $rows = @(Read-Records $batch)
    if (($rows.seq -join ',') -ne '0,1,2,0,1,2' -or $rows[2].record.partial -ne $true -or
        $rows[1].record.self.Goals -ne 2 -or $rows[3].capture -ne $second) {
        throw 'Cross-game ordering, final sample or early departure lost'
    }
    WaitFor { @(BatchFiles 'sent').Count -eq 1 } 'disk retention after 202'
    if (!(HasRecording $first) -or !(HasRecording $second)) { throw 'Relay acceptance deleted local recordings' }
    Mode 'badreceipt'
    $sync.Dispose()
    $sync = New-TestSync $owner
    WaitFor { Test-Path (Join-Path $root 'bad-receipt-seen') } 'invalid receipt'
    if (@(BatchFiles 'sent').Count -ne 1 -or !(HasRecording $first) -or !(HasRecording $second)) {
        throw 'Malformed confirmation erased local data'
    }
    [void](V2 'ack' @{items=@(@{id=$batch.id;link=$link;status='committed'})})
    Mode 'ok'
    WaitFor { @(BatchFiles 'sent').Count -eq 0 } 'confirmed PostgreSQL acknowledgement'
    WaitFor { !(HasRecording $first) -and !(HasRecording $second) } 'local cleanup of both committed early departures'
    WaitFor { @(BatchFiles 'committed').Count -eq 0 } 'removal of the confirmed upload payload'
    if (!(HasRecording $localOnly)) { throw 'Pairing deleted a previous local-only recording' }
    [IO.File]::Delete($retry)
    Mode 'busy'
    $rejected = [guid]::NewGuid().ToString('D')
    Match $rejected
    WaitFor { Test-Path $retry } 'rate limit'
    WaitFor { $sync.StatusMessage -like '*will retry*' } 'persisted 429 deadline'
    $sync.Dispose()
    $sync = $null
    Mode 'ok'
    $sync = New-TestSync $owner
    Start-Sleep -Milliseconds 1300
    if (@((V2 'pull' @{}).items).Count -ne 0) { throw 'Restart bypassed the relay Retry-After deadline' }
    WaitFor { @((V2 'pull' @{}).items).Count -eq 1 } 'retry after 429'
    $batch = @((V2 'pull' @{}).items)[0]
    [void](V2 'ack' @{items=@(@{id=$batch.id;link=$link;status='rejected'})})
    WaitFor { @(BatchFiles 'rejected').Count -eq 1 } 'quarantined rejected batch'
    if (!(HasRecording $rejected)) { throw 'A rejected upload deleted the recording' }
    $partlySynced = [guid]::NewGuid().ToString('D')
    Match $partlySynced 2
    WaitFor { @((V2 'pull' @{}).items).Count -eq 1 } 'partially uploaded recording'
    $batch = @((V2 'pull' @{}).items)[0]
    [void](V2 'ack' @{items=@(@{id=$batch.id;link=$link;status='committed'})})
    WaitFor { @(BatchFiles 'proof').Count -gt 0 } 'saved partial confirmation'
    [void](Api 'revoke' @{link=$link})
    Match ([guid]::NewGuid().ToString('D'))
    WaitFor { -not $sync.PairedPlayerId } 'revocation'
    if ((Test-Path $key) -or @(BatchFiles 'rejected').Count -or @(BatchFiles 'proof').Count -or @(BatchFiles 'committed').Count) {
        throw 'Revoked sync data survived'
    }
    if (!(HasRecording $rejected) -or !(HasRecording $partlySynced)) { throw 'Revocation deleted an unconfirmed recording' }

    $link = [guid]::NewGuid().ToString('D')
    $sync.PairAsync("$origin $(Code)", $owner).GetAwaiter().GetResult()
    $sync.Dispose()
    $sync = $null
    $dir = Split-Path $key
    $device = [Text.Encoding]::UTF8.GetString([Security.Cryptography.ProtectedData]::Unprotect(
        [IO.File]::ReadAllBytes($key),$null,[Security.Cryptography.DataProtectionScope]::CurrentUser)) | ConvertFrom-Json
    $device.PSObject.Properties.Remove('Protocol')
    $legacyCredential = [Security.Cryptography.ProtectedData]::Protect(
        $utf8.GetBytes(($device | ConvertTo-Json -Compress)),$null,[Security.Cryptography.DataProtectionScope]::CurrentUser)
    [IO.File]::WriteAllBytes($key,$legacyCredential)
    $legacyId=[guid]::NewGuid().ToString('D')
    foreach($seq in 0..1) {
        $record = @{kind='RoundStarted';utc=[DateTime]::UtcNow.ToString('o')}
        $line = @{seq=$seq;capture=$legacyId;record=$record} | ConvertTo-Json -Depth 5 -Compress
        $file = Join-Path $dir ($device.Id+'-'+([DateTime]::UtcNow.Ticks+$seq).ToString('D19')+'.batch')
        [IO.File]::WriteAllText($file, $line+[char]10+$(if($seq -eq 1){'{"partial'}else{''}), $utf8)
    }
    Mode 'legacy'
    $sync = New-TestSync $owner
    WaitFor { $sync.StatusMessage -like '*previous pairing*' } 'ambiguous old relay response'
    if ($sync.PairedPlayerId -cne $owner -or @(BatchFiles 'gz').Count -ne 1) { throw 'Previous grant/data discarded' }
    $sync.Dispose()
    $sync=$null
    Mode 'ok'
    $sync = New-TestSync $owner
    WaitFor { @((V2 'pull' @{}).items).Count -eq 1 } 'migrated legacy records'
    $legacyRows=@(Read-Records @((V2 'pull' @{}).items)[0])
    if (($legacyRows.seq -join ',') -ne '0,1' -or $legacyRows[1].capture -ne $legacyId) { throw 'Legacy import lost data' }
    $sync.Dispose()
    $sync = New-TestSync $other
    if ($sync.PairedPlayerId -or (Test-Path $key) -or @(BatchFiles 'sent').Count) { throw 'Account switch leaked data' }
    $sync.SetOwner($owner)
    $sync.PairAsync("$origin $(Code)", $owner).GetAwaiter().GetResult()
    $sync.UnpairAsync().GetAwaiter().GetResult()
    if ($sync.PairedPlayerId -or (Test-Path $key)) { throw 'Manual unpair did not clear pairing' }
    $sync.Dispose()
    $sync = $null
    $bulkState = Join-Path $root 'backlog'
    $bulkDir = Join-Path $bulkState 'private-sync'
    $bulkLog = Join-Path $root 'backlog-puts'
    Mode 'backlog-old-relay'
    [NormCompanion.OutboxTests]::SeedReplayBacklog($bulkState,$origin)
    $sync = [NormCompanion.OutboxTests]::ConnectBacklog($bulkState)
    WaitFor { @(Get-ChildItem -LiteralPath $bulkDir -Filter '*.sent').Count -eq 8 } 'bounded replay catch-up'
    Start-Sleep -Milliseconds 350
    if (@(Get-Content $bulkLog).Count -ne 8 -or @(Get-Content (Join-Path $root 'deferred-summary')).Count -ne 1 -or
        @(Get-Content (Join-Path $root 'deferred-mechanics')).Count -ne 1 -or
        @(Get-Content (Join-Path $root 'deferred-pads')).Count -ne 1 -or
        $sync.StatusMessage -notlike '*65 queued for upload*8 awaiting confirmation*') {
        throw 'Replay backlog exceeded its window or reported the wrong pending counts'
    }
    $live = [guid]::NewGuid().ToString('D')
    $sync.RecordWritten($live, 0, (@{kind='start';session=$live;version=1;utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json -Compress))
    WaitFor { @(Get-Content $bulkLog).Count -eq 9 } 'live recording used a reserved slot'
    if (@(Get-Content $bulkLog)[8] -notlike '/v2/batches/*') { throw 'Replay backlog blocked the live recording' }
    $sync.Dispose()
    $sync = $null
    Mode 'backlog-old-host'
    $sync = [NormCompanion.OutboxTests]::ConnectBacklog($bulkState)
    WaitFor {
        $requests = @(Get-Content $bulkLog)
        @($requests -like '/v2/replay-batches/*').Count -eq 53 -and @($requests -like '/v3/replay-batches/*').Count -eq 2 -and
        @($requests -like '/v4/replay-batches/*').Count -eq 2 -and @($requests -like '/v5/replay-batches/*').Count -eq 2
    } 'position uploads drained while the old host left scoreboards and mechanics pending'
    Mode 'backlog-drain'
    WaitFor { @(Get-ChildItem -LiteralPath $bulkDir -File | Where-Object Extension -in '.gz','.sent','.committed').Count -eq 0 } 'all replay batches confirmed'
    $uploads = @(Get-Content $bulkLog)
    if ($uploads.Count -ne 74 -or @($uploads | Sort-Object -Unique).Count -ne 74 -or
        @($uploads -like '/v2/replay-batches/*').Count -ne 53 -or @($uploads -like '/v3/replay-batches/*').Count -ne 12 -or
        @($uploads -like '/v4/replay-batches/*').Count -ne 4 -or @($uploads -like '/v5/replay-batches/*').Count -ne 4) {
        throw 'Replay upgrade lost, misrouted, or duplicated an upload'
    }
    [NormCompanion.OutboxTests]::SeedContextBacklog($bulkDir,$sync)
    $sync.Dispose()
    $sync = $null
    Mode 'backlog-positions-only'
    $sync = [NormCompanion.OutboxTests]::ConnectBacklog($bulkState)
    WaitFor { @(Get-ChildItem -LiteralPath $bulkDir -Filter '*.sent').Count -eq 7 } 'five spatial uploads plus the summary and position lanes'
    $newPuts = @(Get-Content $bulkLog | Select-Object -Skip $uploads.Count)
    if (@($newPuts -like '/v9/context-batches/*').Count -ne 5 -or
        @($newPuts -like '/v3/replay-batches/*').Count -ne 1 -or @($newPuts -like '/v2/replay-batches/*').Count -ne 1 -or
        @(Get-Content (Join-Path $root 'deferred-scoreboard-context')).Count -ne 1) {
        throw 'Spatial backlog unfairly blocked another lane or retried the unsupported endpoint'
    }
    $sync.Dispose()
    $sync = $null
    Mode 'backlog-old-context-host'
    $sync = [NormCompanion.OutboxTests]::ConnectBacklog($bulkState)
    WaitFor { @(Get-Content $bulkLog | Where-Object { $_ -like '/v9/context-batches/*' }).Count -eq 8 -and
        @(Get-ChildItem -LiteralPath $bulkDir -Filter '*.sent').Count -eq 2 } 'unconfirmed new headers left room for older context'
    Mode 'backlog-drain'
    WaitFor { @(Get-ChildItem -LiteralPath $bulkDir -File | Where-Object Extension -in '.gz','.sent','.committed').Count -eq 0 } 'confirmed spatial and header backlog'
    $newPuts = @(Get-Content $bulkLog | Select-Object -Skip $uploads.Count)
    if ($newPuts.Count -ne 18 -or @($newPuts | Sort-Object -Unique).Count -ne 18) { throw 'Lost or duplicated a context batch' }

    $beforeQuota = @(Get-Content $bulkLog).Count
    [NormCompanion.OutboxTests]::SeedContextBacklog($bulkDir,$sync)
    $sync.Dispose()
    Mode 'backlog-daily'
    $sync = [NormCompanion.OutboxTests]::ConnectBacklog($bulkState)
    WaitFor { $sync.StatusMessage -like '*daily upload limit*resume at * local time*17 queued for upload*1 awaiting confirmation*' } 'daily quota with one earlier receipt pending'
    $status = $sync.StatusMessage
    $quotaDetails = $status.Substring($status.IndexOf('Daily upload limit'))
    $sync.Dispose()
    $sync = [NormCompanion.OutboxTests]::ConnectBacklog($bulkState)
    if (-not $sync.StatusMessage.EndsWith($quotaDetails)) { throw 'Restart lost the daily quota explanation or resume time' }
    Mode 'backlog-drain'
    WaitFor { $sync.StatusMessage -like '*daily upload limit*17 queued for upload*' -and
        @(Get-ChildItem -LiteralPath $bulkDir -Filter '*.sent').Count -eq 0 } 'receipt confirmed during daily upload pause'
    WaitFor { @(Get-ChildItem -LiteralPath $bulkDir -File | Where-Object Extension -in '.gz','.sent','.committed').Count -eq 0 } 'automatic uploads after the quota reset'
    $afterQuota = @(Get-Content $bulkLog | Select-Object -Skip $beforeQuota)
    if ((Test-Path (Join-Path $root 'early-quota-put')) -or $afterQuota.Count -ne 18 -or
        @($afterQuota | Sort-Object -Unique).Count -ne 18 -or $sync.StatusMessage -like '*daily upload limit*') {
        throw 'Daily quota recovery uploaded early, lost or duplicated batches, or kept an expired status'
    }
    $beforeWalk = @(Get-Content $bulkLog).Count
    [NormCompanion.OutboxTests]::SeedWalkthroughBacklog($bulkDir,$sync)
    $sync.Dispose()
    Mode 'backlog-legacy-walkthrough'
    $sync = [NormCompanion.OutboxTests]::ConnectBacklog($bulkState)
    WaitFor { (Test-Path (Join-Path $root 'deferred-walkthrough')) -and
        @(Get-ChildItem -LiteralPath $bulkDir -Filter '*.gz').Count -eq 3 -and
        @(Get-Content $bulkLog | Select-Object -Skip $beforeWalk).Count -eq 2 } 'old relay drained v9/v10 while retaining tagged captures'
    if (@(Get-Content (Join-Path $root 'deferred-walkthrough')).Count -ne 1) { throw 'Old relay was retried without backoff' }
    $sync.Dispose()
    Mode 'backlog-drain'
    $sync = [NormCompanion.OutboxTests]::ConnectBacklog($bulkState)
    WaitFor { @(Get-ChildItem -LiteralPath $bulkDir -File | Where-Object Extension -in '.gz','.sent','.committed').Count -eq 0 } 'v11 context uploads recovered'
    $walkPuts=@(Get-Content $bulkLog | Select-Object -Skip $beforeWalk)
    if (@($walkPuts -like '/v11/context-batches/*').Count -ne 3 -or @($walkPuts -like '/v10/context-batches/*').Count -ne 1 -or
        @($walkPuts -like '/v9/context-batches/*').Count -ne 1 -or @($walkPuts | Sort-Object -Unique).Count -ne 5) {
        throw 'Mixed-version context archives were duplicated or routed incorrectly'
    }
    [NormCompanion.OutboxTests]::Run((Join-Path $root 'outbox'))
    [NormCompanion.CaptureCleanupTests]::Run((Join-Path $root 'cleanup'))
    'Windows private sync passed cross-game batching, confirmed recording cleanup, durable receipts, migrations and 120 Hz buffering.'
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
