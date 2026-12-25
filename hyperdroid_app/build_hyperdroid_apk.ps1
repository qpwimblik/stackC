param(
    [switch]$SkipRustTest
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$rustDir = Join-Path $root "rust_core"
$andDir = Join-Path $root "android"
$outDir = Join-Path $root "build"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$sdk = "$env:LOCALAPPDATA\Android\Sdk"
$jdk = (Get-ChildItem "C:\Program Files\Microsoft\jdk-17*","$env:LOCALAPPDATA\Programs\Microsoft\jdk-17*" -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
if (-not $jdk) { throw "OpenJDK 17 not found" }

$ndkDir = (Get-ChildItem "$sdk\ndk" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1).FullName
if (-not $ndkDir) { throw "Android NDK not found under $sdk\ndk" }
$btDir = (Get-ChildItem "$sdk\build-tools" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1).FullName
if (-not $btDir) { throw "Android build-tools not found under $sdk\build-tools" }
$platJar = (Get-ChildItem "$sdk\platforms\android-*\android.jar" -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1).FullName
if (-not $platJar) { throw "android.jar not found under $sdk\platforms" }

$env:JAVA_HOME = $jdk
$env:Path = "$jdk\bin;$sdk\platform-tools;$btDir;$env:Path"

$linker = Get-ChildItem "$ndkDir\toolchains\llvm\prebuilt\*\bin\aarch64-linux-android24-clang.cmd" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $linker) {
    $linker = Get-ChildItem "$ndkDir\toolchains\llvm\prebuilt\*\bin\aarch64-linux-android26-clang.cmd" -ErrorAction SilentlyContinue | Select-Object -First 1
}
if (-not $linker) { throw "aarch64-linux-android clang linker not found in $ndkDir" }

$readelf = Get-ChildItem "$ndkDir\toolchains\llvm\prebuilt\*\bin\llvm-readelf.exe" -ErrorAction SilentlyContinue | Select-Object -First 1

Push-Location $rustDir
try {
    if (-not $SkipRustTest) {
        Write-Host "[1/6] Running host unit tests + Clippy for hyperdroid v5.0 ARM64 core..."
        cargo test --release
        if ($LASTEXITCODE -ne 0) { throw "cargo test failed" }
        $prevEAP = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        cargo clippy --no-deps 2>&1 | Select-Object -Last 20 | ForEach-Object { Write-Host $_ }
        $ErrorActionPreference = $prevEAP
    }
    Write-Host "[2/6] Compiling libhyperdroid.so (aarch64-linux-android, 16KB ELF aligned)..."
    $env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = $linker.FullName
    $env:CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS = "-C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,-z,common-page-size=16384"
    cargo build --release --target aarch64-linux-android
    if ($LASTEXITCODE -ne 0) { throw "ARM64 cargo build failed" }
} finally {
    Pop-Location
}

$soSrc = Join-Path $rustDir "target\aarch64-linux-android\release\libhyperdroid.so"
if (-not (Test-Path $soSrc)) { throw "Missing $soSrc" }

if ($readelf) {
    Write-Host "Checking ELF LOAD segment page alignment..."
    & $readelf.FullName -l $soSrc | Select-String "LOAD" | Select-Object -First 4
}

Write-Host "[3/6] Compiling Android resources with aapt2..."
$resZip = Join-Path $outDir "res_compiled.zip"
$baseApk = Join-Path $outDir "base_unsigned.apk"
$genJava = Join-Path $outDir "gen_java"
$classesDir = Join-Path $outDir "classes"
$dexDir = Join-Path $outDir "dex"
Remove-Item -Recurse -Force $resZip, $baseApk, $genJava, $classesDir, $dexDir -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $genJava, $classesDir, $dexDir | Out-Null

& "$btDir\aapt2.exe" compile --dir "$andDir\res" -o $resZip
if ($LASTEXITCODE -ne 0) { throw "aapt2 compile failed" }

& "$btDir\aapt2.exe" link -o $baseApk -I $platJar --manifest "$andDir\AndroidManifest.xml" --java $genJava -R $resZip --auto-add-overlay
if ($LASTEXITCODE -ne 0) { throw "aapt2 link failed" }

Write-Host "[4/6] Compiling Java sources + generating classes.dex..."
$javaFiles = @(Get-ChildItem "$andDir\src","$genJava" -Recurse -Filter "*.java" | ForEach-Object { $_.FullName })
& "$jdk\bin\javac.exe" --release 11 -classpath $platJar -d $classesDir $javaFiles
if ($LASTEXITCODE -ne 0) { throw "javac failed" }

$classFiles = @(Get-ChildItem $classesDir -Recurse -Filter "*.class" | ForEach-Object { $_.FullName })
& "$btDir\d8.bat" --min-api 26 --lib $platJar --output $dexDir $classFiles
if ($LASTEXITCODE -ne 0) { throw "d8 failed" }

Write-Host "[5/6] Packaging APK with lib/arm64-v8a/libhyperdroid.so..."
$pkgDir = Join-Path $outDir "pkg_stage"
Remove-Item -Recurse -Force $pkgDir -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path "$pkgDir\lib\arm64-v8a" | Out-Null
Copy-Item $baseApk "$pkgDir\tmp_base.zip"
Expand-Archive "$pkgDir\tmp_base.zip" $pkgDir -Force
Remove-Item "$pkgDir\tmp_base.zip"
Copy-Item (Join-Path $dexDir "classes.dex") (Join-Path $pkgDir "classes.dex") -Force
Copy-Item $soSrc (Join-Path $pkgDir "lib\arm64-v8a\libhyperdroid.so") -Force

$unaligned = Join-Path $outDir "unaligned.apk"
$aligned = Join-Path $outDir "aligned.apk"
$finalApk = Join-Path $root "HyperDroid_Governor.apk"
Remove-Item -Force $unaligned, $aligned, $finalApk -ErrorAction SilentlyContinue

& "$jdk\bin\jar.exe" -c0Mf $unaligned -C $pkgDir .
if ($LASTEXITCODE -ne 0) { throw "jar -c0Mf packaging failed" }

Write-Host "[6/6] Zipaligning & signing HyperDroid_Governor.apk v5.0..."
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$zaHelp = & "$btDir\zipalign.exe" 2>&1 | Out-String
$ErrorActionPreference = $prevEAP
if ($zaHelp -match '-P\s*<pagesize_kb>|-P ') {
    & "$btDir\zipalign.exe" -f -P 16 -p 4 $unaligned $aligned
} else {
    & "$btDir\zipalign.exe" -f -p 4 $unaligned $aligned
}
if ($LASTEXITCODE -ne 0) { throw "zipalign failed" }

$ksPass = if ($env:HYPERDROID_KS_PASS) { $env:HYPERDROID_KS_PASS } else { "hyperdroid400" }
$ks = Join-Path $root "hyperdroid_release.jks"
if (-not (Test-Path $ks)) {
    & "$jdk\bin\keytool.exe" -genkeypair -v -keystore $ks -storepass $ksPass -keypass $ksPass -alias hyperdroid -keyalg RSA -keysize 2048 -validity 3650 -dname "CN=HyperDroid Governor, OU=stackC, O=Local, C=US"
    if ($LASTEXITCODE -ne 0) { throw "keytool failed" }
}

& "$btDir\apksigner.bat" sign --ks $ks --ks-key-alias hyperdroid --ks-pass "pass:$ksPass" --key-pass "pass:$ksPass" --out $finalApk $aligned
if ($LASTEXITCODE -ne 0) { throw "apksigner sign failed" }

& "$btDir\apksigner.bat" verify --print-certs $finalApk
if ($LASTEXITCODE -ne 0) { throw "apksigner verify failed" }

$len = (Get-Item $finalApk).Length
Write-Host "HYPERDROID_APK_OK|version=5.0.0|path=$finalApk|bytes=$len"
