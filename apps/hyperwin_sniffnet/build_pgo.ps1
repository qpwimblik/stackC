param(
    [switch]$Install
)
$ErrorActionPreference = 'Stop'
$snDir = $PSScriptRoot
$rootWs = Split-Path -Parent (Split-Path -Parent $snDir)
Set-Location $snDir

$sysroot = (rustc --print sysroot).Trim()
$profdataExe = Join-Path $sysroot 'lib\rustlib\x86_64-pc-windows-msvc\bin\llvm-profdata.exe'
$lld = Join-Path $sysroot 'lib\rustlib\x86_64-pc-windows-msvc\bin\rust-lld.exe'
if (-not (Test-Path $profdataExe)) {
    throw "llvm-profdata.exe not found at $profdataExe"
}

$pgoData = Join-Path $snDir 'target\pgo-data'
$pgoMerged = Join-Path $pgoData 'merged.profdata'
$genDir = Join-Path $snDir 'target\pgo-gen'
$optDir = Join-Path $snDir 'target\pgo-opt'
if (Test-Path $pgoData) { Remove-Item -Recurse -Force $pgoData }
New-Item -ItemType Directory -Force -Path $pgoData | Out-Null

$baseFlags = "-C target-cpu=native -C linker-flavor=lld-link -C linker=$lld -C link-arg=/OPT:REF -C link-arg=/OPT:ICF"

Write-Output "=== Sniffnet PGO Stage A: Instrumented build ==="
$swA = [System.Diagnostics.Stopwatch]::StartNew()
$env:RUSTFLAGS = "$baseFlags -C profile-generate=$pgoData"
cargo build --release --target-dir $genDir --bin sniffnet
if ($LASTEXITCODE -ne 0) { throw "Sniffnet PGO Stage A failed" }
$swA.Stop()
Write-Output ("STAGE_A_SEC={0:N2}" -f $swA.Elapsed.TotalSeconds)

Write-Output "=== Sniffnet PGO Stage B: Representative workload (--hyperwin-bench + --seal-pcap) ==="
$genExe = Join-Path $genDir 'release\sniffnet.exe'
$env:LLVM_PROFILE_FILE = Join-Path $pgoData 'run-%p-%m.profraw'
$p1 = Start-Process -FilePath $genExe -ArgumentList '--hyperwin-bench' -Wait -NoNewWindow -PassThru
if ($p1.ExitCode -ne 0) { Write-Output "WARN: bench exited $($p1.ExitCode)" }

$tmpPcap = Join-Path $pgoData 'train.pcap'
$buf = New-Object byte[] 262144
for ($i = 0; $i -lt $buf.Length; $i++) { $buf[$i] = [byte]((($i % 64) * 3) -band 0xFF) }
[System.IO.File]::WriteAllBytes($tmpPcap, $buf)
$p2 = Start-Process -FilePath $genExe -ArgumentList '--seal-pcap', $tmpPcap -Wait -NoNewWindow -PassThru
if ($p2.ExitCode -ne 0) { Write-Output "WARN: seal exited $($p2.ExitCode)" }
Remove-Item -Force -ErrorAction SilentlyContinue $tmpPcap, "$tmpPcap.hws", "$tmpPcap.hws.key"

Write-Output "=== Sniffnet PGO Stage C: Merge profiles ==="
$raws = Get-ChildItem -Path $pgoData -Filter '*.profraw'
if ($raws.Count -eq 0) { throw "No .profraw files produced in $pgoData" }
& $profdataExe merge -o $pgoMerged $raws.FullName
if ($LASTEXITCODE -ne 0) { throw "llvm-profdata merge failed" }

Write-Output "=== Sniffnet PGO Stage D: Final PGO + fat-LTO build ==="
$env:RUSTFLAGS = "$baseFlags -C profile-use=$pgoMerged -C llvm-args=-pgo-warn-missing-function=false"
$swD = [System.Diagnostics.Stopwatch]::StartNew()
cargo build --profile release-max --target-dir $optDir --bin sniffnet
$rc = $LASTEXITCODE
$swD.Stop()
Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
Remove-Item Env:LLVM_PROFILE_FILE -ErrorAction SilentlyContinue
if ($rc -ne 0) { throw "Sniffnet PGO Stage D failed" }

$optExe = Join-Path $optDir 'release-max\sniffnet.exe'
$optSz = (Get-Item $optExe).Length
Write-Output ("PGO_SNIFFNET_OK bytes={0} stage_d_sec={1:N2}" -f $optSz, $swD.Elapsed.TotalSeconds)
if ($Install) {
    $dstLocal = Join-Path $snDir 'target\release\sniffnet.exe'
    $dstRoot = Join-Path $rootWs 'target\release\hyperwin_sniffnet.exe'
    Copy-Item -LiteralPath $optExe -Destination $dstLocal -Force
    Copy-Item -LiteralPath $optExe -Destination $dstRoot -Force
    Write-Output "INSTALLED_LOCAL=$dstLocal"
    Write-Output "INSTALLED_ROOT=$dstRoot"
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $genDir, $optDir, $pgoData
    Write-Output "CLEANED_PGO_DIRS=True"
}
