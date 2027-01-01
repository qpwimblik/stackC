param([switch]$AllowDynamicCrt, [string]$BuildProfile = 'release-max')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$stage = Join-Path $root 'target\hu_msi_stage'
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force -Path $stage | Out-Null

$icoPath = Join-Path $PSScriptRoot 'HyperUnreal.ico'
& (Join-Path $PSScriptRoot 'generate_hu_icon.ps1') -OutPath $icoPath

$exeSrc = Join-Path $root ('target\' + $BuildProfile + '\hyper_unreal.exe')
$readmeSrc = Join-Path $PSScriptRoot 'README_HYPER_UNREAL.txt'

$payloadDefs = @(
    @{ Id = 'FileHuExe';    Name = 'HUNREAL.EXE|hyper_unreal.exe';         Src = $exeSrc;    Comp = 'CompHuExe';    Attr = 512 },
    @{ Id = 'FileHuIco';    Name = 'HUNREAL.ICO|HyperUnreal.ico';          Src = $icoPath;   Comp = 'CompHuIco';    Attr = 512 },
    @{ Id = 'FileHuReadme'; Name = 'README.TXT|README_HYPER_UNREAL.txt';   Src = $readmeSrc; Comp = 'CompHuReadme'; Attr = 512 }
)
foreach ($p in $payloadDefs) {
    if (-not (Test-Path $p.Src)) { throw ('Missing HyperUnreal payload file: ' + $p.Src) }
}

# Verify PE imports of hyper_unreal.exe (must be static-CRT standalone unless -AllowDynamicCrt)
$peBytes = [IO.File]::ReadAllBytes($exeSrc)
$peOff = [BitConverter]::ToInt32($peBytes, 0x3C)
$peMachine = [BitConverter]::ToUInt16($peBytes, $peOff + 4)
if ($peMachine -ne 0x8664) { throw ('hyper_unreal.exe is not x64 PE (Machine=0x{0:X4})' -f $peMachine) }
Write-Output ('HU_PE_MACHINE=0x{0:X4}' -f $peMachine)
$nSec = [BitConverter]::ToUInt16($peBytes, $peOff + 6)
$optSz = [BitConverter]::ToUInt16($peBytes, $peOff + 20)
$magic = [BitConverter]::ToUInt16($peBytes, $peOff + 24)
$impRva = [BitConverter]::ToUInt32($peBytes, $peOff + 24 + $(if ($magic -eq 0x20B) { 120 } else { 104 }))
$secOff = $peOff + 24 + $optSz
function Convert-RvaToOff([uint32]$rva) {
    for ($i = 0; $i -lt $nSec; $i++) {
        $o = $secOff + $i * 40
        $va = [BitConverter]::ToUInt32($peBytes, $o + 12)
        $vs = [BitConverter]::ToUInt32($peBytes, $o + 8)
        $rp = [BitConverter]::ToUInt32($peBytes, $o + 20)
        $rs = [BitConverter]::ToUInt32($peBytes, $o + 16)
        if ($rva -ge $va -and $rva -lt ($va + [Math]::Max($vs, $rs))) { return ($rp + ($rva - $va)) }
    }
    return -1
}
$impOff = Convert-RvaToOff $impRva
$peDlls = @()
while ($impOff -ge 0) {
    $nameRva = [BitConverter]::ToUInt32($peBytes, $impOff + 12)
    if ($nameRva -eq 0) { break }
    $no = Convert-RvaToOff $nameRva
    if ($no -lt 0) { break }
    $dn = ''
    while ($peBytes[$no] -ne 0) { $dn += [char]$peBytes[$no]; $no++ }
    $peDlls += $dn
    $impOff += 20
}
Write-Output ('HU_PE_IMPORTS=' + ($peDlls -join ','))
if (-not $AllowDynamicCrt) {
    $dynCrt = $peDlls | Where-Object { $_ -match '^(?i)(VCRUNTIME140|MSVCP140|api-ms-win-crt-|ucrtbase\.dll$)' }
    if ($dynCrt) { throw ('hyper_unreal.exe imports dynamic CRT (' + ($dynCrt -join ', ') + '); rebuild with -C target-feature=+crt-static') }
}

$cabPath = Join-Path $stage 'HyperUnreal.cab'
$ddfPath = Join-Path $stage 'HyperUnreal.ddf'
$ddfLines = @(
    '.OPTION EXPLICIT',
    '.Set CabinetNameTemplate=HyperUnreal.cab',
    '.Set DiskDirectory1=.',
    '.Set CompressionType=MSZIP',
    '.Set Cabinet=ON',
    '.Set Compress=ON',
    '.Set MaxDiskSize=0'
)
foreach ($p in $payloadDefs) {
    Copy-Item -Force $p.Src (Join-Path $stage $p.Id)
    $ddfLines += ('"' + $p.Id + '" ' + $p.Id)
}
Set-Content -Path $ddfPath -Value ($ddfLines -join "`r`n") -Encoding ASCII
Push-Location $stage
try {
    & makecab.exe /V0 /F HyperUnreal.ddf | Out-Null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $cabPath)) { throw "makecab failed ($LASTEXITCODE)" }
} finally { Pop-Location }

$msiStage = Join-Path $stage 'hyper_unreal.msi'
$msiLocal = Join-Path $PSScriptRoot 'hyper_unreal.msi'
$msiRoot  = Join-Path $root 'hyper_unreal.msi'
if (Test-Path $msiRoot) { Remove-Item -Force $msiRoot }

$wi = New-Object -ComObject WindowsInstaller.Installer
$db = $wi.OpenDatabase($msiStage, 3)

function Exec-Sql([object]$database, [string]$sql) {
    try {
        $v = $database.OpenView($sql)
        $v.Execute()
        $v.Close()
    } catch {
        throw ('MSI SQL error on: ' + $sql + ' -> ' + $_)
    }
}
function SqlStr([object]$val) {
    if ($null -eq $val) { return 'NULL' }
    return "'" + ([string]$val).Replace("'", "''") + "'"
}

$ddl = @(
    'CREATE TABLE `Property` (`Property` CHAR(72) NOT NULL, `Value` LONGCHAR NOT NULL LOCALIZABLE PRIMARY KEY `Property`)',
    'CREATE TABLE `LaunchCondition` (`Condition` CHAR(255) NOT NULL, `Description` CHAR(255) NOT NULL LOCALIZABLE PRIMARY KEY `Condition`)',
    'CREATE TABLE `Directory` (`Directory` CHAR(72) NOT NULL, `Directory_Parent` CHAR(72), `DefaultDir` CHAR(255) NOT NULL LOCALIZABLE PRIMARY KEY `Directory`)',
    'CREATE TABLE `Feature` (`Feature` CHAR(38) NOT NULL, `Feature_Parent` CHAR(38), `Title` CHAR(64) LOCALIZABLE, `Description` CHAR(255) LOCALIZABLE, `Display` SHORT, `Level` SHORT NOT NULL, `Directory_` CHAR(72), `Attributes` SHORT NOT NULL PRIMARY KEY `Feature`)',
    'CREATE TABLE `Component` (`Component` CHAR(72) NOT NULL, `ComponentId` CHAR(38), `Directory_` CHAR(72) NOT NULL, `Attributes` SHORT NOT NULL, `Condition` CHAR(255), `KeyPath` CHAR(72) PRIMARY KEY `Component`)',
    'CREATE TABLE `FeatureComponents` (`Feature_` CHAR(38) NOT NULL, `Component_` CHAR(72) NOT NULL PRIMARY KEY `Feature_`, `Component_`)',
    'CREATE TABLE `File` (`File` CHAR(72) NOT NULL, `Component_` CHAR(72) NOT NULL, `FileName` CHAR(255) NOT NULL LOCALIZABLE, `FileSize` LONG NOT NULL, `Version` CHAR(72), `Language` CHAR(20), `Attributes` SHORT, `Sequence` SHORT NOT NULL PRIMARY KEY `File`)',
    'CREATE TABLE `Media` (`DiskId` SHORT NOT NULL, `LastSequence` SHORT NOT NULL, `DiskPrompt` CHAR(64) LOCALIZABLE, `Cabinet` CHAR(255), `VolumeLabel` CHAR(32), `Source` CHAR(72) PRIMARY KEY `DiskId`)',
    'CREATE TABLE `Icon` (`Name` CHAR(72) NOT NULL, `Data` OBJECT NOT NULL PRIMARY KEY `Name`)',
    'CREATE TABLE `Registry` (`Registry` CHAR(72) NOT NULL, `Root` SHORT NOT NULL, `Key` CHAR(255) NOT NULL LOCALIZABLE, `Name` CHAR(255) LOCALIZABLE, `Value` LONGCHAR LOCALIZABLE, `Component_` CHAR(72) NOT NULL PRIMARY KEY `Registry`)',
    'CREATE TABLE `Environment` (`Environment` CHAR(72) NOT NULL, `Name` CHAR(255) NOT NULL LOCALIZABLE, `Value` CHAR(255) LOCALIZABLE, `Component_` CHAR(72) NOT NULL PRIMARY KEY `Environment`)',
    'CREATE TABLE `Shortcut` (`Shortcut` CHAR(72) NOT NULL, `Directory_` CHAR(72) NOT NULL, `Name` CHAR(128) NOT NULL LOCALIZABLE, `Component_` CHAR(72) NOT NULL, `Target` CHAR(72) NOT NULL, `Arguments` CHAR(255), `Description` CHAR(255) LOCALIZABLE, `Hotkey` SHORT, `Icon_` CHAR(72), `IconIndex` SHORT, `ShowCmd` SHORT, `WkDir` CHAR(72) PRIMARY KEY `Shortcut`)',
    'CREATE TABLE `CreateFolder` (`Directory_` CHAR(72) NOT NULL, `Component_` CHAR(72) NOT NULL PRIMARY KEY `Directory_`, `Component_`)',
    'CREATE TABLE `RemoveFile` (`FileKey` CHAR(72) NOT NULL, `Component_` CHAR(72) NOT NULL, `FileName` CHAR(255) LOCALIZABLE, `DirProperty` CHAR(72) NOT NULL, `InstallMode` SHORT NOT NULL PRIMARY KEY `FileKey`)',
    'CREATE TABLE `Upgrade` (`UpgradeCode` CHAR(38) NOT NULL, `VersionMin` CHAR(20), `VersionMax` CHAR(20), `Language` CHAR(255), `Attributes` LONG NOT NULL, `Remove` CHAR(255), `ActionProperty` CHAR(72) NOT NULL PRIMARY KEY `UpgradeCode`, `VersionMin`, `VersionMax`, `Language`, `Attributes`)',
    'CREATE TABLE `CustomAction` (`Action` CHAR(72) NOT NULL, `Type` SHORT NOT NULL, `Source` CHAR(72), `Target` CHAR(255) PRIMARY KEY `Action`)',
    'CREATE TABLE `TextStyle` (`TextStyle` CHAR(72) NOT NULL, `FaceName` CHAR(32) NOT NULL, `Size` SHORT NOT NULL, `Color` LONG, `StyleBits` SHORT PRIMARY KEY `TextStyle`)',
    'CREATE TABLE `CheckBox` (`Property` CHAR(72) NOT NULL, `Value` CHAR(64) PRIMARY KEY `Property`)',
    'CREATE TABLE `UIText` (`Key` CHAR(72) NOT NULL, `Text` CHAR(255) LOCALIZABLE PRIMARY KEY `Key`)',
    'CREATE TABLE `ActionText` (`Action` CHAR(72) NOT NULL, `Description` CHAR(255) LOCALIZABLE, `Template` CHAR(255) LOCALIZABLE PRIMARY KEY `Action`)',
    'CREATE TABLE `Error` (`Error` SHORT NOT NULL, `Message` LONGCHAR LOCALIZABLE PRIMARY KEY `Error`)',
    'CREATE TABLE `Dialog` (`Dialog` CHAR(72) NOT NULL, `HCentering` SHORT NOT NULL, `VCentering` SHORT NOT NULL, `Width` SHORT NOT NULL, `Height` SHORT NOT NULL, `Attributes` LONG, `Title` CHAR(128) LOCALIZABLE, `Control_First` CHAR(50) NOT NULL, `Control_Default` CHAR(50), `Control_Cancel` CHAR(50) PRIMARY KEY `Dialog`)',
    'CREATE TABLE `Control` (`Dialog_` CHAR(72) NOT NULL, `Control` CHAR(50) NOT NULL, `Type` CHAR(20) NOT NULL, `X` SHORT NOT NULL, `Y` SHORT NOT NULL, `Width` SHORT NOT NULL, `Height` SHORT NOT NULL, `Attributes` LONG, `Property` CHAR(50), `Text` LONGCHAR LOCALIZABLE, `Control_Next` CHAR(50), `Help` CHAR(50) LOCALIZABLE PRIMARY KEY `Dialog_`, `Control`)',
    'CREATE TABLE `ControlEvent` (`Dialog_` CHAR(72) NOT NULL, `Control_` CHAR(50) NOT NULL, `Event` CHAR(50) NOT NULL, `Argument` CHAR(255) NOT NULL, `Condition` CHAR(255) NOT NULL, `Ordering` SHORT PRIMARY KEY `Dialog_`, `Control_`, `Event`, `Argument`, `Condition`)',
    'CREATE TABLE `EventMapping` (`Dialog_` CHAR(72) NOT NULL, `Control_` CHAR(50) NOT NULL, `Event` CHAR(50) NOT NULL, `Attribute` CHAR(50) NOT NULL PRIMARY KEY `Dialog_`, `Control_`, `Event`)',
    'CREATE TABLE `InstallUISequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)',
    'CREATE TABLE `InstallExecuteSequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)',
    'CREATE TABLE `AdminExecuteSequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)'
)
foreach ($stmt in $ddl) { Exec-Sql $db $stmt }

$si = $db.SummaryInformation(20)
$si.Property(1)  = 1252
$si.Property(2)  = 'HyperUnreal Installation Database'
$si.Property(3)  = 'HyperUnreal v4.1.0 (HyperPath) — UE 5.0-5.7+ Compatibility Edition (AMD & NVIDIA, x64)'
$si.Property(4)  = 'stackC / HyperUnreal Project'
$si.Property(5)  = 'Unreal Engine 5;UE5;TSR;UBT;AMD;NVIDIA;HLSL;E-Graph;Oodle;IoStore;PTZ2;x64'
$si.Property(6)  = 'Cross-vendor AMD & NVIDIA UE5 TSR-Ultra, UBT BuildConfiguration tuner, PrefetchVirtualMemory pre-warmer, drop-in HLSL/C++20 plugin, E-Graph opt-hlsl, and package size suite.'
$si.Property(7)  = 'x64;1033'
$si.Property(9)  = ('{' + [guid]::NewGuid().ToString().ToUpper() + '}')
$si.Property(14) = 500
$si.Property(15) = 10
$si.Property(18) = 'HyperUnreal Native MSI Builder'
$si.Property(19) = 2
$si.Persist()

$props = [ordered]@{
    'ProductCode'            = ('{' + [guid]::NewGuid().ToString().ToUpper() + '}')
    'UpgradeCode'            = '{D95B34A1-8E21-4F77-B3C2-941E72A6D805}'
    'ProductName'            = 'HyperUnreal'
    'ProductVersion'         = '4.1.0'
    'Manufacturer'           = 'stackC / HyperUnreal Project'
    'ProductLanguage'        = '1033'
    'REINSTALLMODE'          = 'amus'
    'ALLUSERS'               = '2'
    'MSIINSTALLPERUSER'      = '1'
    'ADD_STARTMENU'          = '1'
    'ADD_PATH'               = '1'
    'APPLY_UBT_BOOST'        = '1'
    'ARPPRODUCTICON'         = 'HyperUnreal.ico'
    'ARPCOMMENTS'            = 'AMD & NVIDIA UE5 TSR-Ultra, UBT parallel compiler booster, PrefetchVM pre-warmer, drop-in plugin, E-Graph opt-hlsl & package size suite.'
    'DefaultUIFont'          = 'DlgFont8'
    'ErrorDialog'            = 'ErrorDlg'
    'SecureCustomProperties' = 'ADD_STARTMENU;ADD_PATH;APPLY_UBT_BOOST;INSTALLFOLDER;CLI_INSTALLFOLDER;PERUSER_DIR_SET;MSIINSTALLPERUSER;OLD_VERSION_FOUND;NEWER_VERSION_FOUND'
}
foreach ($k in $props.Keys) {
    Exec-Sql $db ('INSERT INTO `Property` (`Property`, `Value`) VALUES ({0}, {1})' -f (SqlStr $k), (SqlStr $props[$k]))
}

$dirs = @(
    @('TARGETDIR',            $null,                   'SourceDir'),
    @('ProgramFiles64Folder', 'TARGETDIR',             '.:PFiles64'),
    @('LocalAppDataFolder',   'TARGETDIR',             '.:LocalApp'),
    @('UserProgramsFolder',   'LocalAppDataFolder',    'Programs'),
    @('INSTALLFOLDER',        'ProgramFiles64Folder',  'HUNREAL|HyperUnreal'),
    @('ProgramMenuFolder',    'TARGETDIR',             '.:Programs'),
    @('StartMenuSubFolder',   'ProgramMenuFolder',     'HUNREAL|HyperUnreal')
)
foreach ($d in $dirs) {
    Exec-Sql $db ('INSERT INTO `Directory` (`Directory`, `Directory_Parent`, `DefaultDir`) VALUES ({0}, {1}, {2})' -f (SqlStr $d[0]), (SqlStr $d[1]), (SqlStr $d[2]))
}

Exec-Sql $db 'INSERT INTO `Feature` (`Feature`, `Feature_Parent`, `Title`, `Description`, `Display`, `Level`, `Directory_`, `Attributes`) VALUES (''HuMain'', NULL, ''HyperUnreal v4.1.0 (64-bit)'', ''Installs hyper_unreal.exe (GUI + CLI), adds it to PATH, and safely tunes UE5 UBT BuildConfiguration.xml.'', 1, 1, ''INSTALLFOLDER'', 16)'

$comps = @(
    @('CompHuExe',         '{D95B0001-8E21-4F77-B3C2-941E72A60001}', 'INSTALLFOLDER',      256, $null,                           'FileHuExe'),
    @('CompHuIco',         '{D95B0002-8E21-4F77-B3C2-941E72A60002}', 'INSTALLFOLDER',      256, $null,                           'FileHuIco'),
    @('CompHuReadme',      '{D95B0003-8E21-4F77-B3C2-941E72A60003}', 'INSTALLFOLDER',      256, $null,                           'FileHuReadme'),
    @('CompHuAppPaths',    '{D95B0004-8E21-4F77-B3C2-941E72A60004}', 'INSTALLFOLDER',      260, $null,                           'RegHuAppPath'),
    @('CompHuStart',       '{D95B0005-8E21-4F77-B3C2-941E72A60005}', 'StartMenuSubFolder', 260, 'ADD_STARTMENU=1',               'RegHuStartFlag'),
    @('CompHuPathMachine', '{D95B0006-8E21-4F77-B3C2-941E72A60006}', 'INSTALLFOLDER',      260, 'ADD_PATH=1 AND ALLUSERS=1',     'RegHuPathFlagMachine'),
    @('CompHuPathUser',    '{D95B0007-8E21-4F77-B3C2-941E72A60007}', 'INSTALLFOLDER',      260, 'ADD_PATH=1 AND NOT ALLUSERS=1', 'RegHuPathFlagUser')
)
foreach ($c in $comps) {
    Exec-Sql $db ('INSERT INTO `Component` (`Component`, `ComponentId`, `Directory_`, `Attributes`, `Condition`, `KeyPath`) VALUES ({0}, {1}, {2}, {3}, {4}, {5})' -f (SqlStr $c[0]), (SqlStr $c[1]), (SqlStr $c[2]), $c[3], (SqlStr $c[4]), (SqlStr $c[5]))
    Exec-Sql $db ('INSERT INTO `FeatureComponents` (`Feature_`, `Component_`) VALUES (''HuMain'', {0})' -f (SqlStr $c[0]))
}

$seq = 1
foreach ($p in $payloadDefs) {
    $sz = (Get-Item $p.Src).Length
    $fv = $wi.FileVersion($p.Src)
    if ([string]::IsNullOrWhiteSpace($fv)) { $fv = $null }
    Exec-Sql $db ('INSERT INTO `File` (`File`, `Component_`, `FileName`, `FileSize`, `Version`, `Language`, `Attributes`, `Sequence`) VALUES ({0}, {1}, {2}, {3}, {4}, NULL, {5}, {6})' -f (SqlStr $p.Id), (SqlStr $p.Comp), (SqlStr $p.Name), $sz, (SqlStr $fv), $p.Attr, $seq)
    $seq++
}
Exec-Sql $db ('INSERT INTO `Media` (`DiskId`, `LastSequence`, `DiskPrompt`, `Cabinet`, `VolumeLabel`, `Source`) VALUES (1, {0}, ''HyperUnreal'', ''#HyperUnreal.cab'', NULL, NULL)' -f $payloadDefs.Count)

$vCab = $db.OpenView('INSERT INTO `_Streams` (`Name`, `Data`) VALUES (''HyperUnreal.cab'', ?)')
$rCab = $wi.CreateRecord(1); $rCab.SetStream(1, $cabPath); $vCab.Execute($rCab); $vCab.Close()
$vIco = $db.OpenView('INSERT INTO `Icon` (`Name`, `Data`) VALUES (''HyperUnreal.ico'', ?)')
$rIco = $wi.CreateRecord(1); $rIco.SetStream(1, $icoPath); $vIco.Execute($rIco); $vIco.Close()

Exec-Sql $db 'INSERT INTO `Environment` (`Environment`, `Name`, `Value`, `Component_`) VALUES (''EnvHuPathMachine'', ''=-*PATH'', ''[~];[INSTALLFOLDER]'', ''CompHuPathMachine'')'
Exec-Sql $db 'INSERT INTO `Environment` (`Environment`, `Name`, `Value`, `Component_`) VALUES (''EnvHuPathUser'', ''=-PATH'', ''[~];[INSTALLFOLDER]'', ''CompHuPathUser'')'

$regs = @(
    @('RegHuAppPath',         -1, 'SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\hyper_unreal.exe', $null, '[INSTALLFOLDER]hyper_unreal.exe', 'CompHuAppPaths'),
    @('RegHuStartFlag',       -1, 'Software\HyperUnreal\Install', 'StartMenuShortcut', '#1', 'CompHuStart'),
    @('RegHuPathFlagMachine',  2, 'Software\HyperUnreal\Install', 'SystemPathAdded',   '#1', 'CompHuPathMachine'),
    @('RegHuPathFlagUser',     1, 'Software\HyperUnreal\Install', 'UserPathAdded',     '#1', 'CompHuPathUser')
)
foreach ($r in $regs) {
    Exec-Sql $db ('INSERT INTO `Registry` (`Registry`, `Root`, `Key`, `Name`, `Value`, `Component_`) VALUES ({0}, {1}, {2}, {3}, {4}, {5})' -f (SqlStr $r[0]), $r[1], (SqlStr $r[2]), (SqlStr $r[3]), (SqlStr $r[4]), (SqlStr $r[5]))
}

Exec-Sql $db 'INSERT INTO `CreateFolder` (`Directory_`, `Component_`) VALUES (''StartMenuSubFolder'', ''CompHuStart'')'
Exec-Sql $db 'INSERT INTO `RemoveFile` (`FileKey`, `Component_`, `FileName`, `DirProperty`, `InstallMode`) VALUES (''RemHuStart'', ''CompHuStart'', NULL, ''StartMenuSubFolder'', 2)'

$shortcuts = @(
    @('ScHuGui',     'StartMenuSubFolder', 'DASH|HyperUnreal Dashboard',   'CompHuStart', '[#FileHuExe]', '--gui',               'Open HyperUnreal v4.1.0 native Win32 dashboard',       'HyperUnreal.ico', 0, 'INSTALLFOLDER'),
    @('ScHuAudit',   'StartMenuSubFolder', 'AUDIT|HyperUnreal Audit',      'CompHuStart', '[#FileHuExe]', 'audit --pause',       'Probe GPU vendor, CPU topology, RAM & UE5 installs',   'HyperUnreal.ico', 0, 'INSTALLFOLDER'),
    @('ScHuDoctor',  'StartMenuSubFolder', 'DOCTOR|HyperUnreal Doctor',    'CompHuStart', '[#FileHuExe]', 'doctor --pause',      'Check UBT, LLD, TSR, IoStore & Defender status',     'HyperUnreal.ico', 0, 'INSTALLFOLDER'),
    @('ScHuBoost',   'StartMenuSubFolder', 'BOOST|Boost UE5 UBT Builds',   'CompHuStart', '[#FileHuExe]', 'boost-ubt --pause',   'Apply RAM-guarded BuildConfiguration.xml',           'HyperUnreal.ico', 0, 'INSTALLFOLDER'),
    @('ScHuRestore', 'StartMenuSubFolder', 'RESTORE|Restore UBT Config',   'CompHuStart', '[#FileHuExe]', 'restore-ubt --pause', 'Restore BuildConfiguration.xml backup',              'HyperUnreal.ico', 0, 'INSTALLFOLDER'),
    @('ScHuReadme',  'StartMenuSubFolder', 'README|User Guide',            'CompHuStart', '[#FileHuReadme]', $null,              'Open HyperUnreal User Guide',                        $null,             0, 'INSTALLFOLDER')
)
foreach ($s in $shortcuts) {
    Exec-Sql $db ('INSERT INTO `Shortcut` (`Shortcut`, `Directory_`, `Name`, `Component_`, `Target`, `Arguments`, `Description`, `Hotkey`, `Icon_`, `IconIndex`, `ShowCmd`, `WkDir`) VALUES ({0}, {1}, {2}, {3}, {4}, {5}, {6}, NULL, {7}, {8}, 1, {9})' -f (SqlStr $s[0]), (SqlStr $s[1]), (SqlStr $s[2]), (SqlStr $s[3]), (SqlStr $s[4]), (SqlStr $s[5]), (SqlStr $s[6]), (SqlStr $s[7]), $s[8], (SqlStr $s[9]))
}

Exec-Sql $db 'INSERT INTO `Upgrade` (`UpgradeCode`, `VersionMin`, `VersionMax`, `Language`, `Attributes`, `Remove`, `ActionProperty`) VALUES (''{D95B34A1-8E21-4F77-B3C2-941E72A6D805}'', ''0.0.0'', ''4.1.0'', NULL, 768, NULL, ''OLD_VERSION_FOUND'')'
Exec-Sql $db 'INSERT INTO `Upgrade` (`UpgradeCode`, `VersionMin`, `VersionMax`, `Language`, `Attributes`, `Remove`, `ActionProperty`) VALUES (''{D95B34A1-8E21-4F77-B3C2-941E72A6D805}'', ''4.1.0'', NULL, NULL, 2, NULL, ''NEWER_VERSION_FOUND'')'
Exec-Sql $db 'INSERT INTO `LaunchCondition` (`Condition`, `Description`) VALUES (''VersionNT64 >= 603'', ''HyperUnreal requires 64-bit Windows 8.1, 10, or 11.'')'
Exec-Sql $db 'INSERT INTO `LaunchCondition` (`Condition`, `Description`) VALUES (''NOT NEWER_VERSION_FOUND'', ''A newer version of HyperUnreal is already installed. Uninstall it before installing v4.1.0.'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`, `Type`, `Source`, `Target`) VALUES (''SaveCliInstallDir'', 51, ''CLI_INSTALLFOLDER'', ''[INSTALLFOLDER]'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`, `Type`, `Source`, `Target`) VALUES (''SetPerUserInstallDir'', 35, ''INSTALLFOLDER'', ''[LocalAppDataFolder]Programs\HyperUnreal'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`, `Type`, `Source`, `Target`) VALUES (''MarkPerUserDirSet'', 51, ''PERUSER_DIR_SET'', ''1'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`, `Type`, `Source`, `Target`) VALUES (''ApplyHyperUnrealOnInstall'', 82, ''FileHuExe'', ''--from-installer'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`, `Type`, `Source`, `Target`) VALUES (''RestoreHyperUnrealOnRemove'', 1106, ''FileHuExe'', ''restore-ubt --quiet'')'

Exec-Sql $db 'INSERT INTO `TextStyle` (`TextStyle`, `FaceName`, `Size`, `Color`, `StyleBits`) VALUES (''DlgFont8'', ''Segoe UI'', 9, 0, 0)'
Exec-Sql $db 'INSERT INTO `TextStyle` (`TextStyle`, `FaceName`, `Size`, `Color`, `StyleBits`) VALUES (''DlgTitle'', ''Segoe UI'', 11, 0, 1)'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''ADD_STARTMENU'', ''1'')'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''ADD_PATH'', ''1'')'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''APPLY_UBT_BOOST'', ''1'')'

foreach ($u in @(@('bytes','bytes'),@('KB','KB'),@('MB','MB'),@('GB','GB'),@('NewFolder','New Folder'),@('SelAbsentLocal','Will not be installed'),@('SelLocalLocal','Will be installed'))) {
    Exec-Sql $db ('INSERT INTO `UIText` (`Key`, `Text`) VALUES ({0}, {1})' -f (SqlStr $u[0]), (SqlStr $u[1]))
}
foreach ($a in @(@('CostFinalize','Computing disk space...',$null),@('InstallValidate','Validating installation...',$null),@('InstallFiles','Installing HyperUnreal...','File: [1]'),@('CreateShortcuts','Creating shortcuts...','Shortcut: [1]'),@('WriteRegistryValues','Registering HyperUnreal...','Key: [1]'),@('WriteEnvironmentStrings','Updating PATH...','Variable: [1]'),@('RemoveFiles','Removing files...','File: [1]'))) {
    Exec-Sql $db ('INSERT INTO `ActionText` (`Action`, `Description`, `Template`) VALUES ({0}, {1}, {2})' -f (SqlStr $a[0]), (SqlStr $a[1]), (SqlStr $a[2]))
}
foreach ($err in @(@(1303,'Access denied creating directory: [2]. Verify permissions or choose another folder.'),@(1310,'Error writing to file: [2]. Verify you have access to that directory.'),@(1324,'The folder path [2] contains an invalid character.'),@(1325,'[2] is not a valid short file name.'),@(1603,'A fatal error occurred during installation.'),@(1707,'Installation completed successfully.'),@(1910,'Could not remove shortcut [2]. Verify the shortcut file exists.'),@(1925,'You do not have sufficient privileges to complete this installation for all users.'),@(2819,'Control [3] on dialog [2] needs a property linked to it.'))) { Exec-Sql $db ('INSERT INTO `Error` (`Error`, `Message`) VALUES ({0}, {1})' -f $err[0], (SqlStr $err[1])) }

$dialogs = @(
    @('SetupDlg',       50, 50, 384, 280, 3, 'HyperUnreal v4.1.0 Setup (x64)', 'InstallFolderEdit', 'InstallBtn', 'CancelBtn'),
    @('BrowseDlg',      50, 50, 370, 250, 3, 'Change Installation Folder',     'PathEdit',          'OKBtn',      'CancelBtn'),
    @('MaintenanceDlg', 50, 50, 360, 180, 3, 'HyperUnreal Maintenance',        'RepairBtn',         'RepairBtn',  'CancelBtn'),
    @('ProgressDlg',    50, 50, 360, 150, 1, 'Installing HyperUnreal...',      'CancelBtn',         'CancelBtn',  'CancelBtn'),
    @('ExitDlg',        50, 50, 360, 150, 3, 'HyperUnreal Setup Complete',     'FinishBtn',         'FinishBtn',  'FinishBtn'),
    @('UserExitDlg',    50, 50, 360, 140, 3, 'Setup Cancelled',                'FinishBtn',         'FinishBtn',  'FinishBtn'),
    @('FatalErrorDlg',  50, 50, 360, 140, 3, 'Setup Error',                    'FinishBtn',         'FinishBtn',  'FinishBtn'),
    @('FilesInUse',     50, 50, 370, 230, 19, 'Files in Use',                'Retry',             'Retry',      'Exit'),
    @('ErrorDlg',       50, 10, 270, 105, 65543, 'Installer Information',      'O',                 'O',          'C')
)
foreach ($dlg in $dialogs) {
    Exec-Sql $db ('INSERT INTO `Dialog` (`Dialog`, `HCentering`, `VCentering`, `Width`, `Height`, `Attributes`, `Title`, `Control_First`, `Control_Default`, `Control_Cancel`) VALUES ({0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9})' -f (SqlStr $dlg[0]), $dlg[1], $dlg[2], $dlg[3], $dlg[4], $dlg[5], (SqlStr $dlg[6]), (SqlStr $dlg[7]), (SqlStr $dlg[8]), (SqlStr $dlg[9]))
}

$controls = @(
    @('SetupDlg', 'TitleBanner',       'Text',       18,  14, 348, 22, 65539, $null,             '{\DlgTitle}HyperUnreal v4.1.0 Setup (x64)', $null, $null),
    @('SetupDlg', 'SubText',           'Text',       18,  38, 348, 30, 65539, $null,             'AMD && NVIDIA UE5 TSR-Ultra, UBT build booster, PrefetchVM pre-warmer, drop-in plugin, E-Graph opt-hlsl && package size suite.', $null, $null),
    @('SetupDlg', 'FolderLbl',         'Text',       18,  76, 300, 14, 65539, $null,             '&Install Location:', $null, $null),
    @('SetupDlg', 'InstallFolderEdit', 'PathEdit',   18,  92, 278, 18, 7,     'INSTALLFOLDER',   $null, 'BrowseBtn', $null),
    @('SetupDlg', 'BrowseBtn',         'PushButton', 302, 91,  64, 19, 3,     $null,             '&Browse...', 'StartMenuChk', $null),
    @('SetupDlg', 'StartMenuChk',      'CheckBox',   22, 128, 340, 18, 3,     'ADD_STARTMENU',   'Add shortcuts to the &Start Menu', 'PathChk', $null),
    @('SetupDlg', 'PathChk',           'CheckBox',   22, 150, 340, 18, 3,     'ADD_PATH',        'Add hyper_unreal.exe to &PATH', 'UbtChk', $null),
    @('SetupDlg', 'UbtChk',            'CheckBox',   22, 172, 346, 18, 3,     'APPLY_UBT_BOOST', '&Apply RAM-guarded UBT BuildConfiguration.xml boost', 'InstallBtn', $null),
    @('SetupDlg', 'BottomLine',        'Line',        0, 234, 384,  2, 3,     $null,             $null, $null, $null),
    @('SetupDlg', 'InstallBtn',        'PushButton', 234,246,  66, 18, 3,     $null,             '&Install', 'CancelBtn', $null),
    @('SetupDlg', 'CancelBtn',         'PushButton', 306,246,  60, 18, 3,     $null,             '&Cancel', 'InstallFolderEdit', $null),

    @('BrowseDlg', 'LookInLbl',  'Text',           16,  14,  54, 14, 65539, $null,             '&Look in:', $null, $null),
    @('BrowseDlg', 'DirCombo',   'DirectoryCombo', 72,  12, 240, 80, 458755,'_BrowseProperty', $null, 'UpBtn', $null),
    @('BrowseDlg', 'UpBtn',      'PushButton',    318,  12,  36, 18, 3,     $null,             'Up', 'DirList', $null),
    @('BrowseDlg', 'DirList',    'DirectoryList',  16,  38, 338,144, 7,     '_BrowseProperty', $null, 'PathEdit', $null),
    @('BrowseDlg', 'FolderLbl',  'Text',           16, 188,  56, 14, 65539, $null,             '&Folder name:', $null, $null),
    @('BrowseDlg', 'PathEdit',   'PathEdit',       74, 186, 280, 18, 3,     '_BrowseProperty', $null, 'OKBtn', $null),
    @('BrowseDlg', 'OKBtn',      'PushButton',    224, 220,  62, 18, 3,     $null,             'OK', 'CancelBtn', $null),
    @('BrowseDlg', 'CancelBtn',  'PushButton',    292, 220,  62, 18, 3,     $null,             'Cancel', 'DirCombo', $null),

    @('MaintenanceDlg', 'MaintTitle', 'Text',       18, 16, 324, 20, 65539, $null, '{\DlgTitle}Repair or Remove HyperUnreal', $null, $null),
    @('MaintenanceDlg', 'MaintDesc',  'Text',       18, 44, 324, 28, 65539, $null, 'HyperUnreal is already installed. Removing automatically restores your UBT config backup.', $null, $null),
    @('MaintenanceDlg', 'RepairBtn',  'PushButton', 120,144, 72, 18, 3,     $null, '&Repair', 'RemoveBtn', $null),
    @('MaintenanceDlg', 'RemoveBtn',  'PushButton', 200,144, 72, 18, 3,     $null, 'R&emove', 'CancelBtn', $null),
    @('MaintenanceDlg', 'CancelBtn',  'PushButton', 280,144, 64, 18, 3,     $null, 'Cancel', 'RepairBtn', $null),

    @('ProgressDlg', 'ProgTitle',  'Text',        18, 16, 324, 20, 65539, $null, '{\DlgTitle}Installing HyperUnreal...', $null, $null),
    @('ProgressDlg', 'StatusLbl',  'Text',        18, 46, 324, 16, 65539, $null, 'Preparing...', $null, $null),
    @('ProgressDlg', 'ProgBar',    'ProgressBar', 18, 70, 324, 16, 65537, $null, 'Progress done', $null, $null),
    @('ProgressDlg', 'CancelBtn',  'PushButton', 280,116,  64, 18, 3,     $null, 'Cancel', 'CancelBtn', $null),

    @('ExitDlg',       'DoneTitle',  'Text',       18, 18, 324, 22, 65539, $null, '{\DlgTitle}HyperUnreal Setup Complete', $null, $null),
    @('ExitDlg',       'DoneText',   'Text',       18, 46, 324, 48, 65539, $null, 'Launch HyperUnreal Dashboard from the Start Menu, or run hyper_unreal --gui / audit / watch / pso-kit.', $null, $null),
    @('ExitDlg',       'FinishBtn',  'PushButton',280,116,  64, 18, 3,     $null, '&Finish', 'FinishBtn', $null),
    @('UserExitDlg',   'UE_Text',    'Text',       18, 22, 324, 48, 65539, $null, 'HyperUnreal Setup was cancelled.', $null, $null),
    @('UserExitDlg',   'FinishBtn',  'PushButton',280,104,  64, 18, 3,     $null, '&Finish', 'FinishBtn', $null),
    @('FatalErrorDlg', 'FE_Text',    'Text',       18, 22, 324, 48, 65539, $null, 'HyperUnreal Setup ended prematurely because of an error.', $null, $null),
    @('FatalErrorDlg', 'FinishBtn',  'PushButton',280,104,  64, 18, 3,     $null, '&Finish', 'FinishBtn', $null),
    @('FilesInUse',    'FIUTitle',   'Text',       18, 12, 334, 18, 65539, $null, '{\DlgTitle}Files in Use', $null, $null),
    @('FilesInUse',    'FIUDesc',    'Text',       18, 32, 334, 28, 65539, $null, 'The following applications are using files that need to be updated. Close them and click Retry.', $null, $null),
    @('FilesInUse',    'FIUList',    'ListBox',    18, 64, 334,120, 7,     'FileInUseProcess', $null, 'Retry', $null),
    @('FilesInUse',    'Retry',      'PushButton',146,196,  64, 18, 3,     $null, '&Retry', 'Ignore', $null),
    @('FilesInUse',    'Ignore',     'PushButton',216,196,  64, 18, 3,     $null, '&Ignore', 'Exit', $null),
    @('FilesInUse',    'Exit',       'PushButton',286,196,  64, 18, 3,     $null, 'E&xit', 'FIUList', $null),
    @('ErrorDlg',      'ErrorText',  'Text',       14, 14, 240, 56, 3,     $null, 'Information text', $null, $null),
    @('ErrorDlg',      'O',          'PushButton', 10, 76,  46, 18, 3,     $null, '&OK', 'Y', $null),
    @('ErrorDlg',      'Y',          'PushButton', 60, 76,  46, 18, 3,     $null, '&Yes', 'N', $null),
    @('ErrorDlg',      'N',          'PushButton',110, 76,  46, 18, 3,     $null, '&No', 'C', $null),
    @('ErrorDlg',      'C',          'PushButton',160, 76,  50, 18, 3,     $null, '&Cancel', 'R', $null),
    @('ErrorDlg',      'R',          'PushButton',214, 76,  46, 18, 3,     $null, '&Retry', 'I', $null),
    @('ErrorDlg',      'I',          'PushButton', 60, 76,  46, 18, 3,     $null, '&Ignore', 'A', $null),
    @('ErrorDlg',      'A',          'PushButton',110, 76,  46, 18, 3,     $null, '&Abort', 'O', $null)
)
foreach ($ct in $controls) {
    Exec-Sql $db ('INSERT INTO `Control` (`Dialog_`, `Control`, `Type`, `X`, `Y`, `Width`, `Height`, `Attributes`, `Property`, `Text`, `Control_Next`, `Help`) VALUES ({0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9}, {10}, {11})' -f (SqlStr $ct[0]), (SqlStr $ct[1]), (SqlStr $ct[2]), $ct[3], $ct[4], $ct[5], $ct[6], $ct[7], (SqlStr $ct[8]), (SqlStr $ct[9]), (SqlStr $ct[10]), (SqlStr $ct[11]))
}

$events = @(
    @('SetupDlg',       'BrowseBtn',  '[_BrowseProperty]', 'INSTALLFOLDER', '1', 1),
    @('SetupDlg',       'BrowseBtn',  'SpawnDialog',       'BrowseDlg',     '1', 2),
    @('SetupDlg',       'InstallBtn', 'SetTargetPath',     'INSTALLFOLDER', '1', 1),
    @('SetupDlg',       'InstallBtn', 'EndDialog',         'Return',        '1', 2),
    @('SetupDlg',       'CancelBtn',  'EndDialog',         'Exit',          '1', 1),
    @('BrowseDlg',      'UpBtn',      'DirectoryListUp',   '0',             '1', 1),
    @('BrowseDlg',      'OKBtn',      'SetTargetPath',     '[_BrowseProperty]', '1', 1),
    @('BrowseDlg',      'OKBtn',      'EndDialog',         'Return',        '1', 2),
    @('BrowseDlg',      'CancelBtn',  'EndDialog',         'Return',        '1', 1),
    @('MaintenanceDlg', 'RepairBtn',  'ReinstallMode',     'ecmus',         '1', 1),
    @('MaintenanceDlg', 'RepairBtn',  'Reinstall',         'ALL',           '1', 2),
    @('MaintenanceDlg', 'RepairBtn',  'EndDialog',         'Return',        '1', 3),
    @('MaintenanceDlg', 'RemoveBtn',  'Remove',            'ALL',           '1', 1),
    @('MaintenanceDlg', 'RemoveBtn',  'EndDialog',         'Return',        '1', 2),
    @('MaintenanceDlg', 'CancelBtn',  'EndDialog',         'Exit',          '1', 1),
    @('ProgressDlg',    'CancelBtn',  'SpawnDialog',       'UserExitDlg',   '1', 1),
    @('ExitDlg',        'FinishBtn',  'EndDialog',         'Return',        '1', 1),
    @('UserExitDlg',    'FinishBtn',  'EndDialog',         'Exit',          '1', 1),
    @('FatalErrorDlg',  'FinishBtn',  'EndDialog',         'Exit',          '1', 1),
    @('FilesInUse',     'Retry',      'EndDialog',         'Retry',         '1', 1),
    @('FilesInUse',     'Ignore',     'EndDialog',         'Ignore',        '1', 1),
    @('FilesInUse',     'Exit',       'EndDialog',         'Exit',          '1', 1),
    @('ErrorDlg',       'O',          'EndDialog',         'ErrorOk',       '1', 1),
    @('ErrorDlg',       'Y',          'EndDialog',         'ErrorYes',      '1', 1),
    @('ErrorDlg',       'N',          'EndDialog',         'ErrorNo',       '1', 1),
    @('ErrorDlg',       'C',          'EndDialog',         'ErrorCancel',   '1', 1),
    @('ErrorDlg',       'R',          'EndDialog',         'ErrorRetry',    '1', 1),
    @('ErrorDlg',       'I',          'EndDialog',         'ErrorIgnore',   '1', 1),
    @('ErrorDlg',       'A',          'EndDialog',         'ErrorAbort',    '1', 1)
)
foreach ($ev in $events) {
    Exec-Sql $db ('INSERT INTO `ControlEvent` (`Dialog_`, `Control_`, `Event`, `Argument`, `Condition`, `Ordering`) VALUES ({0}, {1}, {2}, {3}, {4}, {5})' -f (SqlStr $ev[0]), (SqlStr $ev[1]), (SqlStr $ev[2]), (SqlStr $ev[3]), (SqlStr $ev[4]), $ev[5])
}
Exec-Sql $db 'INSERT INTO `EventMapping` (`Dialog_`, `Control_`, `Event`, `Attribute`) VALUES (''ProgressDlg'', ''StatusLbl'', ''ActionText'', ''Text'')'
Exec-Sql $db 'INSERT INTO `EventMapping` (`Dialog_`, `Control_`, `Event`, `Attribute`) VALUES (''ProgressDlg'', ''ProgBar'', ''SetProgress'', ''Progress'')'

foreach ($q in @(@('FindRelatedProducts',$null,100),@('LaunchConditions',$null,200),@('AppSearch',$null,300),@('SaveCliInstallDir','INSTALLFOLDER',750),@('CostInitialize',$null,800),@('FileCost',$null,900),@('CostFinalize',$null,1000),@('SetPerUserInstallDir','NOT Installed AND NOT ALLUSERS=1 AND NOT CLI_INSTALLFOLDER AND NOT PERUSER_DIR_SET',1050),@('MarkPerUserDirSet','NOT Installed AND NOT ALLUSERS=1 AND NOT PERUSER_DIR_SET',1051),@('SetupDlg','NOT Installed',1200),@('MaintenanceDlg','Installed',1250),@('ProgressDlg',$null,1280),@('ExecuteAction',$null,1300),@('ExitDlg',$null,-1),@('UserExitDlg',$null,-2),@('FatalErrorDlg',$null,-3))) {
    Exec-Sql $db ('INSERT INTO `InstallUISequence` (`Action`, `Condition`, `Sequence`) VALUES ({0}, {1}, {2})' -f (SqlStr $q[0]), (SqlStr $q[1]), $q[2])
}
foreach ($q in @(@('FindRelatedProducts',$null,100),@('LaunchConditions',$null,200),@('SaveCliInstallDir','INSTALLFOLDER',750),@('CostInitialize',$null,800),@('FileCost',$null,900),@('CostFinalize',$null,1000),@('SetPerUserInstallDir','NOT Installed AND NOT ALLUSERS=1 AND NOT CLI_INSTALLFOLDER AND NOT PERUSER_DIR_SET',1050),@('MarkPerUserDirSet','NOT Installed AND NOT ALLUSERS=1 AND NOT PERUSER_DIR_SET',1051),@('InstallValidate',$null,1400),@('InstallInitialize',$null,1500),@('RemoveExistingProducts',$null,1525),@('ProcessComponents',$null,1600),@('UnpublishFeatures',$null,1800),@('RemoveRegistryValues',$null,2600),@('RemoveShortcuts',$null,3200),@('RemoveEnvironmentStrings',$null,3300),@('RestoreHyperUnrealOnRemove','REMOVE="ALL" AND NOT UPGRADINGPRODUCTCODE',3450),@('RemoveFiles',$null,3500),@('RemoveFolders',$null,3600),@('CreateFolders',$null,3700),@('InstallFiles',$null,4000),@('CreateShortcuts',$null,4500),@('WriteRegistryValues',$null,5000),@('WriteEnvironmentStrings',$null,5200),@('RegisterUser',$null,6000),@('RegisterProduct',$null,6100),@('PublishFeatures',$null,6300),@('PublishProduct',$null,6400),@('InstallFinalize',$null,6600),@('ApplyHyperUnrealOnInstall','APPLY_UBT_BOOST=1 AND NOT Installed AND NOT REMOVE~="ALL"',6650))) {
    Exec-Sql $db ('INSERT INTO `InstallExecuteSequence` (`Action`, `Condition`, `Sequence`) VALUES ({0}, {1}, {2})' -f (SqlStr $q[0]), (SqlStr $q[1]), $q[2])
}
foreach ($q in @(@('CostInitialize',$null,800),@('FileCost',$null,900),@('CostFinalize',$null,1000),@('InstallValidate',$null,1400),@('InstallInitialize',$null,1500),@('InstallAdminPackage',$null,3900),@('InstallFiles',$null,4000),@('InstallFinalize',$null,6600))) {
    Exec-Sql $db ('INSERT INTO `AdminExecuteSequence` (`Action`, `Condition`, `Sequence`) VALUES ({0}, {1}, {2})' -f (SqlStr $q[0]), (SqlStr $q[1]), $q[2])
}

$db.Commit()
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($db) | Out-Null
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($wi) | Out-Null
[GC]::Collect()
[GC]::WaitForPendingFinalizers()

Copy-Item -Force $msiStage $msiRoot
try { Copy-Item -Force $msiStage $msiLocal -ErrorAction Stop } catch { Write-Warning "Copy to $msiLocal failed: $_" }
Write-Output ('HU_MSI_BUILD_OK|path=' + $msiRoot + '|bytes=' + (Get-Item $msiRoot).Length)
