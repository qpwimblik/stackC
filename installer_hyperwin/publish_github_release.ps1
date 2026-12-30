param(
    [string]$Tag = '',
    [string]$Repo = 'qpwimblik/stackC',
    [string]$GhPath = 'C:\Users\qpwim\.gemini\config\plugins\github\skills\github\scripts\gh.cmd'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

if (-not $Tag) {
    $builder = Join-Path $PSScriptRoot 'build_hyperwin_msi.ps1'
    $m = Select-String -Path $builder -Pattern "'ProductVersion'\s*=\s*'([^']+)'" | Select-Object -First 1
    if (-not $m) { throw "Could not determine ProductVersion from $builder" }
    $Tag = 'v' + $m.Matches[0].Groups[1].Value
}

$assets = @(
    (Join-Path $root 'HyperWin_Governor_Setup_x64.msi'),
    (Join-Path $root 'hyper_unreal.msi'),
    (Join-Path $root 'wukong_boost.msi'),
    (Join-Path $root 'rust_boost.msi'),
    (Join-Path $root 'blood_booster.msi'),
    (Join-Path $root 'budget_media_player.msi'),
    (Join-Path $root 'HyperDOS4_Setup_x64.msi'),
    (Join-Path $root 'installer\sae_sai_installer.msi'),
    (Join-Path $root 'installer\sc_top_runs_deep_calc.msi'),
    (Join-Path $root 'PTZ_Archiver_Setup_x64.msi'),
    (Join-Path $root 'HyperSing_Studio_Setup_x64.msi'),
    (Join-Path $root 'PNT_3NK_Asymmetric_Quota_Demo.html'),
    (Join-Path $root 'proofs\PNT_3NK_Asymmetric_Quota_Proof.lean')
)
foreach ($a in $assets) {
    if (-not (Test-Path $a)) { throw "Missing release asset: $a" }
}

$shaFile = Join-Path $env:TEMP 'SHA256SUMS.txt'
$shaLines = foreach ($a in $assets) {
    $h = (Get-FileHash $a -Algorithm SHA256).Hash
    $n = Split-Path -Leaf $a
    "$h  $n"
}
Set-Content -Path $shaFile -Value ($shaLines -join "`r`n") -Encoding ASCII
$allAssets = $assets + @($shaFile)

& $GhPath release view $Tag -R $Repo *> $null
if ($LASTEXITCODE -eq 0) {
    Write-Host "Release $Tag already exists — uploading updated assets (--clobber)..."
    & $GhPath release upload $Tag -R $Repo --clobber @allAssets
} else {
    $title = "HyperWin Governor $Tag + stackC Windows x64 MSI Suite"
    $notes = "Direct Windows 10/11 x64 MSI installers for **HyperWin Governor $Tag** (with HyperConverter & HyperRWKV 3B 16M-token coherent memory chat) and the full stackC tool suite.`n`nVerify downloads against ``SHA256SUMS.txt``."
    Write-Host "Creating GitHub Release $Tag on $Repo..."
    & $GhPath release create $Tag -R $Repo --target main --latest --title $title --notes $notes @allAssets
}
if ($LASTEXITCODE -ne 0) { throw "gh release failed ($LASTEXITCODE)" }
Remove-Item $shaFile -Force -ErrorAction SilentlyContinue
Write-Host "RELEASE_PUBLISH_OK|tag=$Tag|repo=$Repo"
