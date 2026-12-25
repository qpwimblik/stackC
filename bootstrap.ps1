# stackC 3-Stage Self-Hosting Bootstrap & Verification Script
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

New-Item -ItemType Directory -Force -Path target\bootstrap | Out-Null

Write-Host '[1/12] Building Stage 0 Rust bootstrap compiler & sc_top_runs.exe...'
cargo build --release --bin stackc --bin sc_top_runs
if ($LASTEXITCODE -ne 0) { throw "Stage 0 cargo build failed with $LASTEXITCODE" }
Copy-Item -Force target\release\stackc.exe target\bootstrap\stackc_stage0.exe
Copy-Item -Force target\release\sc_top_runs.exe .\sc_top_runs.exe

Write-Host '[2/12] Stage 0 -> Stage 1 (compiling selfhost\stackc_self.sc)...'
.\target\bootstrap\stackc_stage0.exe build selfhost\stackc_self.sc -o target\bootstrap\stackc_stage1.exe
if ($LASTEXITCODE -ne 0) { throw "Stage 1 build failed with $LASTEXITCODE" }

Write-Host '[3/12] Stage 1 -> Stage 2 (self-hosting .\stackc.exe)...'
.\target\bootstrap\stackc_stage1.exe build selfhost\stackc_self.sc -o .\stackc.exe
if ($LASTEXITCODE -ne 0) { throw "Stage 2 self-hosted build failed with $LASTEXITCODE" }

Write-Host '[4/12] Proving Stage 2 == Stage 3 Fixed Point (SHA-256 bit-identity)...'
.\target\bootstrap\stackc_stage1.exe emit-rs selfhost\stackc_self.sc -o target\bootstrap\stage2.rs
if ($LASTEXITCODE -ne 0) { throw "Stage 2 emit-rs failed" }
.\stackc.exe emit-rs selfhost\stackc_self.sc -o target\bootstrap\stage3.rs
if ($LASTEXITCODE -ne 0) { throw "Stage 3 emit-rs failed" }

$h2 = (Get-FileHash target\bootstrap\stage2.rs -Algorithm SHA256).Hash
$h3 = (Get-FileHash target\bootstrap\stage3.rs -Algorithm SHA256).Hash
Write-Host "  Stage 2 SHA-256: $h2"
Write-Host "  Stage 3 SHA-256: $h3"
if ($h2 -ne $h3) {
    throw "Bootstrap fixed-point mismatch! Stage 2 ($h2) != Stage 3 ($h3)"
}
Write-Host '  FIXED-POINT VERIFIED: Stage 2 and Stage 3 Rust outputs are bit-identical.'

Write-Host '[5/12] Compiling self-hosted Desktop IDE (selfhost\stackide_self.sc -> .\stackide.exe)...'
.\stackc.exe build selfhost\stackide_self.sc -o .\stackide.exe
if ($LASTEXITCODE -ne 0) { throw "Self-hosted IDE build failed with $LASTEXITCODE" }

Write-Host '[6/12] Running .\stackide.exe --smoke-test...'
$smokeOut = (& .\stackide.exe --smoke-test | Out-String).Trim()
if ($LASTEXITCODE -ne 0) { throw "stackide.exe --smoke-test exited with $LASTEXITCODE ($smokeOut)" }
if ($smokeOut -notmatch 'IDE SMOKE TEST OK') {
    throw "stackide.exe --smoke-test missing 'IDE SMOKE TEST OK'; got: '$smokeOut'"
}
Write-Host "  $smokeOut"

Write-Host '[7/12] Compiling self-hosted SAE Runner (selfhost\sae_runner.sc -> .\sae_runner.exe)...'
.\stackc.exe build selfhost\sae_runner.sc -o .\sae_runner.exe
if ($LASTEXITCODE -ne 0) { throw "Self-hosted sae_runner build failed with $LASTEXITCODE" }

Write-Host '[8/12] Running .\sae_runner.exe --smoke-test...'
$saeSmokeOut = (& .\sae_runner.exe --smoke-test | Out-String).Trim()
if ($LASTEXITCODE -ne 0) { throw "sae_runner.exe --smoke-test exited with $LASTEXITCODE ($saeSmokeOut)" }
if ($saeSmokeOut -notmatch 'SAE RUNNER SMOKE TEST OK') {
    throw "sae_runner.exe --smoke-test missing 'SAE RUNNER SMOKE TEST OK'; got: '$saeSmokeOut'"
}
Write-Host "  $saeSmokeOut"

Write-Host '[9/12] Compiling self-hosted SAE Library Front-End (selfhost\sae_runner_front_end.sc -> .\sae_runner_front_end.exe)...'
.\stackc.exe build selfhost\sae_runner_front_end.sc -o .\sae_runner_front_end.exe
if ($LASTEXITCODE -ne 0) { throw "Self-hosted sae_runner_front_end build failed with $LASTEXITCODE" }

Write-Host '[10/12] Running .\sae_runner_front_end.exe --smoke-test...'
$feSmokeOut = (& .\sae_runner_front_end.exe --smoke-test | Out-String).Trim()
if ($LASTEXITCODE -ne 0) { throw "sae_runner_front_end.exe --smoke-test exited with $LASTEXITCODE ($feSmokeOut)" }
if ($feSmokeOut -notmatch 'SAE FRONT END SMOKE TEST OK') {
    throw "sae_runner_front_end.exe --smoke-test missing 'SAE FRONT END SMOKE TEST OK'; got: '$feSmokeOut'"
}
Write-Host "  $feSmokeOut"

Write-Host '[11/12] Compiling self-hosted SAE System Installer (selfhost\sae_installer.sc -> .\sae_installer.exe)...'
.\stackc.exe build selfhost\sae_installer.sc -o .\sae_installer.exe
if ($LASTEXITCODE -ne 0) { throw "Self-hosted sae_installer build failed with $LASTEXITCODE" }

Write-Host '[12/12] Running .\sae_installer.exe --smoke-test & .\sc_top_runs.exe --smoke-test...'
$instSmokeOut = (& .\sae_installer.exe --smoke-test | Out-String).Trim()
if ($LASTEXITCODE -ne 0) { throw "sae_installer.exe --smoke-test exited with $LASTEXITCODE ($instSmokeOut)" }
if ($instSmokeOut -notmatch 'SAE INSTALLER SMOKE TEST OK') {
    throw "sae_installer.exe --smoke-test missing 'SAE INSTALLER SMOKE TEST OK'; got: '$instSmokeOut'"
}
Write-Host "  $instSmokeOut"

$topSmokeOut = (& .\sc_top_runs.exe --smoke-test | Out-String).Trim()
if ($LASTEXITCODE -ne 0) { throw "sc_top_runs.exe --smoke-test exited with $LASTEXITCODE ($topSmokeOut)" }
if ($topSmokeOut -notmatch 'SC TOP RUNS SMOKE TEST OK') {
    throw "sc_top_runs.exe --smoke-test missing 'SC TOP RUNS SMOKE TEST OK'; got: '$topSmokeOut'"
}
Write-Host "  $topSmokeOut"

$scSize = (Get-Item .\stackc.exe).Length
$ideSize = (Get-Item .\stackide.exe).Length
$saeSize = (Get-Item .\sae_runner.exe).Length
$feSize = (Get-Item .\sae_runner_front_end.exe).Length
$instSize = (Get-Item .\sae_installer.exe).Length
$topSize = (Get-Item .\sc_top_runs.exe).Length
Write-Host ''
Write-Host '=== stackC Self-Hosting Bootstrap COMPLETE ==='
Write-Host "  stackc.exe               : $scSize bytes (compiled by Stage 1 stackc_self.sc)"
Write-Host "  stackide.exe             : $ideSize bytes (compiled by self-hosted stackc.exe)"
Write-Host "  sae_runner.exe           : $saeSize bytes (compiled by self-hosted stackc.exe)"
Write-Host "  sae_runner_front_end.exe : $feSize bytes (compiled by self-hosted stackc.exe)"
Write-Host "  sae_installer.exe        : $instSize bytes (compiled by self-hosted stackc.exe)"
Write-Host "  sc_top_runs.exe          : $topSize bytes (Rust AI multi-run companion)"
Write-Host "  Fixed-Point              : $h2"
