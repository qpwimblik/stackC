param(
    [string]$Package = 'stackc-bot',
    [string]$Bin = 'sc_top_runs',
    [switch]$Install
)
$ErrorActionPreference = 'Stop'
$ws = $PSScriptRoot
Set-Location $ws

$sysroot = (rustc --print sysroot).Trim()
$profdataExe = Join-Path $sysroot 'lib\rustlib\x86_64-pc-windows-msvc\bin\llvm-profdata.exe'
if (-not (Test-Path $profdataExe)) {
    throw "llvm-profdata.exe not found at $profdataExe (run: rustup component add llvm-tools)"
}

$pgoData = Join-Path $ws 'target\pgo-data'
$pgoMerged = Join-Path $pgoData 'merged.profdata'
$genDir = Join-Path $ws 'target\pgo-gen'
$optDir = Join-Path $ws 'target\pgo-opt'
if (Test-Path $pgoData) { Remove-Item -Recurse -Force $pgoData }
New-Item -ItemType Directory -Force -Path $pgoData | Out-Null

$lld = Join-Path $sysroot 'lib\rustlib\x86_64-pc-windows-msvc\bin\rust-lld.exe'
$baseFlags = "-C target-cpu=native -C linker-flavor=lld-link -C linker=$lld -C link-arg=/OPT:REF -C link-arg=/OPT:ICF"

Write-Output "=== PGO Stage A: Instrumented build ($Package / $Bin) ==="
$env:RUSTFLAGS = "$baseFlags -C profile-generate=$pgoData"
cargo build --release --target-dir $genDir -p $Package --bin $Bin
if ($LASTEXITCODE -ne 0) { throw "PGO Stage A build failed" }

Write-Output "=== PGO Stage B: Representative training workload ==="
$genExe = Join-Path $genDir "release\$Bin.exe"
$env:LLVM_PROFILE_FILE = Join-Path $pgoData 'run-%p-%m.profraw'
switch ($Bin) {
    'sc_top_runs' {
        & $genExe --batch 'U:arch(scan);; U:deep(bug_hunt);; A:audit(all);; U:lm4(bench);; U:hw(bench)' | Out-Null
    }
    'stackc' {
        $tmpOut = Join-Path $pgoData 'pgo_emit'
        New-Item -ItemType Directory -Force -Path $tmpOut | Out-Null
        $saeSc = Join-Path $ws 'selfhost\sae_runner.sc'
        if (Test-Path $saeSc) {
            & $genExe check $saeSc | Out-Null
            & $genExe emit-rs $saeSc -o (Join-Path $tmpOut 'sae_runner.rs') | Out-Null
            & $genExe emit-c $saeSc -o (Join-Path $tmpOut 'sae_runner.c') | Out-Null
        }
        $exs = Get-ChildItem -Path (Join-Path $ws 'examples') -Filter '*.sc' -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -First 8
        foreach ($ex in $exs) {
            & $genExe check $ex.FullName | Out-Null
            & $genExe emit-rs $ex.FullName -o (Join-Path $tmpOut ($ex.BaseName + '.rs')) | Out-Null
            & $genExe emit-c $ex.FullName -o (Join-Path $tmpOut ($ex.BaseName + '.c')) | Out-Null
            & $genExe emit-wgsl $ex.FullName -o (Join-Path $tmpOut ($ex.BaseName + '.wgsl')) | Out-Null
            & $genExe run $ex.FullName | Out-Null
        }
        Remove-Item -Recurse -Force $tmpOut -ErrorAction SilentlyContinue
    }
    'sc_top_runs_deep_calc' {
        & $genExe --self-check | Out-Null
        & $genExe --status | Out-Null
    }
    'hyperwin_governor' {
        & $genExe --status | Out-Null
        & $genExe --math-compiler-bench | Out-Null
        & $genExe --aaa-gaming-bench | Out-Null
        & $genExe --itsec-audit | Out-Null
        & $genExe --universal-opt-bench | Out-Null
        & $genExe --stream4k60-bench | Out-Null
    }
    default {
        & $genExe --help | Out-Null
    }
}
if ($LASTEXITCODE -ne 0) { Write-Output "WARN: training workload exited $LASTEXITCODE (continuing with collected profiles)" }

Write-Output "=== PGO Stage C: Merging profile data ==="
$raws = Get-ChildItem -Path $pgoData -Filter '*.profraw'
if ($raws.Count -eq 0) { throw "No .profraw files produced in $pgoData" }
& $profdataExe merge -o $pgoMerged $raws.FullName
if ($LASTEXITCODE -ne 0) { throw "llvm-profdata merge failed" }

Write-Output "=== PGO Stage D: Final PGO + fat-LTO build ==="
$env:RUSTFLAGS = "$baseFlags -C profile-use=$pgoMerged -C llvm-args=-pgo-warn-missing-function=false"
$sw = [System.Diagnostics.Stopwatch]::StartNew()
cargo build --profile release-max --target-dir $optDir -p $Package --bin $Bin
$rc = $LASTEXITCODE
$sw.Stop()
Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
Remove-Item Env:LLVM_PROFILE_FILE -ErrorAction SilentlyContinue
if ($rc -ne 0) { throw "PGO Stage D build failed" }

$optExe = Join-Path $optDir "release-max\$Bin.exe"
$optSz = (Get-Item $optExe).Length
Write-Output ("PGO_BUILD_OK exe={0} bytes={1:N0} sec={2:N2}" -f $optExe, $optSz, $sw.Elapsed.TotalSeconds)
if ($Install) {
    $dst = Join-Path $ws "target\release\$Bin.exe"
    Copy-Item -LiteralPath $optExe -Destination $dst -Force
    Write-Output "PGO_INSTALLED -> $dst"
}
