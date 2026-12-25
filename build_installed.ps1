param(
    [ValidateSet('bot', 'ai', 'hw', 'dos', 'games', 'apps', 'all', 'test', 'nt', 'check')]
    [string]$Mode = 'bot'
)
$ErrorActionPreference = 'Stop'
$ws = $PSScriptRoot
Set-Location $ws

$sw = [System.Diagnostics.Stopwatch]::StartNew()
switch ($Mode) {
    'check' { cargo check --workspace --tests --bins }
    'test'  { cargo t }
    'nt'    { cargo nt }
    'bot'   { cargo rel-bot }
    'ai'    { cargo rel-ai }
    'hw'    { cargo rel-hw }
    'dos'   { cargo rel-dos }
    'games' { cargo rel-games }
    'apps'  { cargo rel-apps }
    'all' {
        cargo rel-bot
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        cargo rel-apps
    }
}
$rc = $LASTEXITCODE
$sw.Stop()
Write-Output ("ELAPSED_{0}_SEC={1:N2} EXIT={2}" -f $Mode.ToUpper(), $sw.Elapsed.TotalSeconds, $rc)
exit $rc
