$ErrorActionPreference = 'Stop'
Add-Type -Path (Join-Path $PSScriptRoot '..\RocketLeagueSettings.cs') -ReferencedAssemblies System,System.Core,System.Web.Extensions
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
        if ([NormCompanion.RocketLeagueSettings]::Enable($file) -ne 49125) { throw 'Conflicting ports' }
        $expected = $source.Replace('PacketSendRate = 0', 'PacketSendRate = 120').Replace('WebPort=49124', 'WebPort=49125')
        $expectedBytes = [byte[]]($encoding.GetPreamble() + $encoding.GetBytes($expected))
        if ([Convert]::ToBase64String([IO.File]::ReadAllBytes($file)) -cne [Convert]::ToBase64String($expectedBytes)) {
            throw "Unexpected changes to encoding, whitespace or fields: $($encoding.WebName)"
        }
        $lastWrite = [IO.File]::GetLastWriteTimeUtc($file)
        if ([NormCompanion.RocketLeagueSettings]::Enable($file) -ne 49125 -or
            [IO.File]::GetLastWriteTimeUtc($file) -ne $lastWrite) { throw 'Second run changed the file' }
        [IO.File]::WriteAllText($file, $section + "`nWebPort=0")
        [void][NormCompanion.RocketLeagueSettings]::Enable($file)
        if ([Convert]::ToBase64String([IO.File]::ReadAllBytes($backup)) -cne $original) { throw 'Original backup lost' }
        [IO.File]::Delete($backup)
    }
    [IO.File]::WriteAllText($file, $section + "`nPacketSendRate = 2`nPort=0`nWebPort=052500")
    $configured = [NormCompanion.RocketLeagueSettings]::Configure($file, $null)
    if ($configured.WebPort -ne 52500 -or $configured.SamplesPerSecond -ne 120 -or !$configured.Changed) {
        throw 'Existing low-rate configuration did not upgrade to 120 Hz'
    }
    $configured = [NormCompanion.RocketLeagueSettings]::Configure($file, 60)
    if (!$configured.Changed -or $configured.SamplesPerSecond -ne 60 -or
        ![IO.File]::ReadAllText($file).Contains('PacketSendRate = 60')) { throw '60 Hz fallback not applied' }
    $configured = [NormCompanion.RocketLeagueSettings]::Configure($file, $null)
    if ($configured.Changed -or $configured.SamplesPerSecond -ne 60) { throw 'Restart reset the fallback' }
    [IO.File]::Delete($backup)
    [IO.File]::WriteAllText($file, $section + "`nPacketSendRate = 120.0`nPort=0`nWebPort=052500")
    if ([NormCompanion.RocketLeagueSettings]::Enable($file) -ne 52500 -or [IO.File]::Exists($backup)) {
        throw 'Unchanged high-rate settings were rewritten'
    }
    [IO.File]::WriteAllText($file, $other + '[Other2]')
    if ([NormCompanion.RocketLeagueSettings]::Enable($file) -ne 49124 -or
        ![IO.File]::ReadAllText($file).Contains($section)) { throw 'Missing section' }
    'Rocket League settings fixture checks passed.'
} finally {
    [IO.File]::Delete($file)
    [IO.File]::Delete($backup)
    [IO.Directory]::Delete($configDir)
    [IO.Directory]::Delete($gameDir)
    [IO.Directory]::Delete($fixture)
}
