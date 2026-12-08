$ErrorActionPreference = 'Stop'
$sources = 'RocketLeagueSettings.cs', 'RocketLeagueFeedDiagnostics.cs' | ForEach-Object { Join-Path $PSScriptRoot "..\$_" }
$sources += Join-Path $PSScriptRoot 'ExporterPortTests.cs'
Add-Type -Path $sources -ReferencedAssemblies System,System.Core,System.Web.Extensions
$fixture = Join-Path ([IO.Path]::GetTempPath()) ('norm-settings-' + [guid]::NewGuid())
$gameDir = Join-Path $fixture 'TAGame'
$configDir = Join-Path $gameDir 'Config'
[void][IO.Directory]::CreateDirectory($configDir)
$file = Join-Path $configDir 'TAStatsAPI.ini'
$backup = $file + '.norm-backup'
$section = '[TAGame.MatchStatsExporter_TA]'
try {
    $other = "[Other]`r`nPacketSendRate=0`n; caf$([char]0xe9)`r`n"
    $source = $other + $section + "`nPacketSendRate = 0 ; keep`nPort=49124`r`nWebPort=49124"
    foreach ($encoding in @([Text.Encoding]::UTF8, [Text.Encoding]::Unicode, [Text.Encoding]::BigEndianUnicode,
        (New-Object Text.UTF8Encoding($false)), [Text.Encoding]::GetEncoding(1252))) {
        [IO.File]::WriteAllText($file, $source, $encoding)
        $original = [Convert]::ToBase64String([IO.File]::ReadAllBytes($file))
        if ([NormCompanion.ExporterPortTests]::Enable($file) -ne 49125) { throw 'Conflicting ports' }
        $expected = $source.Replace('PacketSendRate = 0', 'PacketSendRate = 120').Replace('WebPort=49124', 'WebPort=49125')
        $expectedBytes = [byte[]]($encoding.GetPreamble() + $encoding.GetBytes($expected))
        if ([Convert]::ToBase64String([IO.File]::ReadAllBytes($file)) -cne [Convert]::ToBase64String($expectedBytes)) {
            throw "Unexpected changes to encoding, whitespace or fields: $($encoding.WebName)"
        }
        $lastWrite = [IO.File]::GetLastWriteTimeUtc($file)
        if ([NormCompanion.ExporterPortTests]::Enable($file) -ne 49125 -or
            [IO.File]::GetLastWriteTimeUtc($file) -ne $lastWrite) { throw 'Second run changed the file' }
        [IO.File]::WriteAllText($file, $section + "`nWebPort=0")
        [void][NormCompanion.ExporterPortTests]::Enable($file)
        if ([Convert]::ToBase64String([IO.File]::ReadAllBytes($backup)) -cne $original) { throw 'Original backup lost' }
        [IO.File]::Delete($backup)
    }
    [IO.File]::WriteAllText($file, $section + "`nPacketSendRate = 2`nPort=0`nWebPort=052500")
    $configured = [NormCompanion.ExporterPortTests]::Configure($file, $null)
    if ($configured.WebPort -ne 52500 -or $configured.SamplesPerSecond -ne 120 -or !$configured.Changed) {
        throw 'Existing low-rate configuration did not upgrade to 120 Hz'
    }
    foreach ($hz in 90, 60, 45, 30, 120) {
        $configured = [NormCompanion.ExporterPortTests]::Configure($file, $hz)
        if (!$configured.Changed -or $configured.SamplesPerSecond -ne $hz -or
            [IO.File]::ReadAllLines($file) -notcontains "PacketSendRate = $hz") { throw "$hz Hz was not applied" }
        $configured = [NormCompanion.ExporterPortTests]::Configure($file, $null)
        if ($configured.Changed -or $configured.SamplesPerSecond -ne $hz) { throw "Restart reset $hz Hz" }
    }
    $beforeInvalid = [Convert]::ToBase64String([IO.File]::ReadAllBytes($file))
    foreach ($hz in 0, 75, 121) {
        try {
            [void][NormCompanion.ExporterPortTests]::Configure($file, $hz)
            throw "Unsupported $hz Hz setting was accepted"
        } catch [ArgumentOutOfRangeException] {}
    }
    if ([Convert]::ToBase64String([IO.File]::ReadAllBytes($file)) -cne $beforeInvalid) {
        throw 'Invalid capture-rate requests changed the game INI'
    }
    [IO.File]::Delete($backup)
    [IO.File]::WriteAllText($file, $section + "`nPacketSendRate = 120.0`nPort=0`nWebPort=052500")
    if ([NormCompanion.ExporterPortTests]::Enable($file) -ne 52500 -or [IO.File]::Exists($backup)) {
        throw 'Unchanged high-rate settings were rewritten'
    }
    [IO.File]::WriteAllText($file, $other + '[Other2]')
    if ([NormCompanion.ExporterPortTests]::Enable($file) -ne 49124 -or
        ![IO.File]::ReadAllText($file).Contains($section)) { throw 'Missing section' }
    $portFixture = [IO.Directory]::CreateDirectory((Join-Path $fixture 'port-repair'))
    try { [NormCompanion.ExporterPortTests]::CheckRepair($portFixture.FullName) }
    finally { $portFixture.Delete($true) }
    'Rocket League settings fixture checks passed.'
} finally {
    [IO.File]::Delete($file)
    [IO.File]::Delete($backup)
    [IO.Directory]::Delete($configDir)
    [IO.Directory]::Delete($gameDir)
    [IO.Directory]::Delete($fixture)
}
