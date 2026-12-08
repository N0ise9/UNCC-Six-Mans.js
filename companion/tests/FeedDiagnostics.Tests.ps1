$ErrorActionPreference = 'Stop'
Add-Type -Path (Join-Path $PSScriptRoot '..\RocketLeagueFeedDiagnostics.cs')
$file = [IO.Path]::GetTempFileName()
$base = Join-Path ([IO.Path]::GetTempPath()) 'fixture-game'
$config = Join-Path $base 'TAGame\Config\TAStatsAPI.ini'
$opened = [DateTime]::new(2026, 12, 8, 17, 23, 1)
$header = @(
    'Log: Log file open, 08/12/2026 17:23:01'
    "Init: Base directory: $base\Binaries\Win64\"
    '[0011.28] StatsAPI: PacketSendRate=(120.0000) Port=(49123) WebPort=(49124)'
)
$tcpFailure = '[0011.28] Warning: Failed to bind listen socket in StatsTcpSocketManager::Init'
$webFailure = '[0011.28] Warning: Failed to bind listen socket in StatsWebSocketManager::Init'
$groupFailure = '[0011.28] StatsAPI: Failed to create socket managers.'
try {
    [IO.File]::WriteAllLines($file, $header + $tcpFailure + $webFailure + $groupFailure)
    $result = [NormCompanion.RocketLeagueFeedDiagnostics]::ReadLog($file)
    if (!$result.FailedForConfig($config, 49123, 49124) -or !$result.TcpBindFailed -or !$result.WebBindFailed -or
        !$result.FailedForLaunch($opened.AddSeconds(-2), 49124)) { throw 'A matching launch should report its bind failures' }
    if ($result.FailedForConfig($config, 49123, 52000) -or
        $result.FailedForConfig((Join-Path $base 'other\TAGame\Config\TAStatsAPI.ini'), 49123, 49124) -or
        $result.FailedForLaunch($opened.AddMinutes(1), 49124) -or $result.FailedForLaunch($opened, 52000)) {
        throw 'Log evidence for a different config, port, or launch must be ignored'
    }
    [IO.File]::WriteAllLines($file, $header + $tcpFailure)
    $result = [NormCompanion.RocketLeagueFeedDiagnostics]::ReadLog($file)
    if (!$result.TcpBindFailed -or $result.FailedForLaunch($opened, 49124)) {
        throw 'TCP-only failure does not establish WebSocket failure'
    }
    [IO.File]::WriteAllLines($file, $header + $tcpFailure + $groupFailure)
    $result = [NormCompanion.RocketLeagueFeedDiagnostics]::ReadLog($file)
    if (!$result.FailedForLaunch($opened, 49124)) { throw 'A failed group startup makes the feed unavailable' }
    [IO.File]::WriteAllLines($file, $header + "[0012.00] Chat: $webFailure" + ('x' * 262144) + $webFailure)
    $result = [NormCompanion.RocketLeagueFeedDiagnostics]::ReadLog($file)
    if ($result.FailedForConfig($config, 49123, 49124)) { throw 'Only game startup messages qualify' }
    [IO.File]::WriteAllText($file, 'Unrecognized log')
    if ($null -ne [NormCompanion.RocketLeagueFeedDiagnostics]::ReadLog($file)) { throw 'Unexpected log format' }
    'Rocket League startup diagnostics passed.'
} finally {
    [IO.File]::Delete($file)
}
