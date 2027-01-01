param([switch]$AllowDynamicCrt)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$stage = Join-Path $root 'target\hyperwin_msi_stage'
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force -Path $stage | Out-Null

$icoPath = Join-Path $PSScriptRoot 'HyperWin_Governor.ico'
& (Join-Path $PSScriptRoot 'generate_hyperwin_icon.ps1') -OutPath $icoPath

function Resolve-PayloadExe([string]$name) {
    $rm = Join-Path $root ('target\release-max\' + $name)
    $rl = Join-Path $root ('target\release\' + $name)
    if ((Test-Path $rm) -and (Test-Path $rl)) {
        if ((Get-Item $rm).LastWriteTimeUtc -ge (Get-Item $rl).LastWriteTimeUtc) { return $rm }
        return $rl
    }
    if (Test-Path $rm) { return $rm }
    return $rl
}

$payloadDefs = @(
    @{ Id = 'FileHwExe';       Name = 'HYPRWIN.EXE|hyperwin_governor.exe';  Src = (Resolve-PayloadExe 'hyperwin_governor.exe'); Comp = 'CompHwExe';       Attr = 512 },
    @{ Id = 'FileHwConverter'; Name = 'HCONV.EXE|hyper_converter.exe';      Src = (Resolve-PayloadExe 'hyper_converter.exe');   Comp = 'CompHwConverter'; Attr = 512 },
    @{ Id = 'FileHwRwkvChat';  Name = 'HCHAT.EXE|hyper_rwkv_chat.exe';      Src = (Resolve-PayloadExe 'hyper_rwkv_chat.exe');   Comp = 'CompHwRwkvChat';  Attr = 512 },
    @{ Id = 'FileHwNetShield'; Name = 'NSHIELD.EXE|netshield_boost.exe';    Src = (Resolve-PayloadExe 'netshield_boost.exe');   Comp = 'CompHwNetShield'; Attr = 512 },
    @{ Id = 'FileHwSniffnet';  Name = 'SNIFFNT.EXE|hyperwin_sniffnet.exe';  Src = (Resolve-PayloadExe 'hyperwin_sniffnet.exe'); Comp = 'CompHwSniffnet';  Attr = 512 },
    @{ Id = 'FileHwIco';       Name = 'HYPRWIN.ICO|HyperWin_Governor.ico';  Src = $icoPath;                                       Comp = 'CompHwIco';       Attr = 512 },
    @{ Id = 'FileHwReadme';    Name = 'README.TXT|README_HYPERWIN.txt';     Src = (Join-Path $PSScriptRoot 'README_HYPERWIN.txt'); Comp = 'CompHwReadme';   Attr = 512 }
)
foreach ($p in $payloadDefs) {
    if (-not (Test-Path $p.Src)) { throw ('Missing HyperWin payload file: ' + $p.Src) }
    if ($p.Src -match '\.exe$') {
        $peBytes = [IO.File]::ReadAllBytes($p.Src); $peOff = [BitConverter]::ToInt32($peBytes, 0x3C)
        $peMachine = [BitConverter]::ToUInt16($peBytes, $peOff + 4)
        if ($peMachine -ne 0x8664) { throw ('PE is not x64: ' + $p.Src) }
        $nSec = [BitConverter]::ToUInt16($peBytes, $peOff + 6); $optSz = [BitConverter]::ToUInt16($peBytes, $peOff + 20); $magic = [BitConverter]::ToUInt16($peBytes, $peOff + 24)
        $impRva = [BitConverter]::ToUInt32($peBytes, $peOff + 24 + $(if ($magic -eq 0x20B) { 120 } else { 104 })); $secOff = $peOff + 24 + $optSz
        function Convert-RvaToOff([uint32]$rva) { for ($i=0; $i -lt $nSec; $i++) { $o=$secOff+$i*40; $va=[BitConverter]::ToUInt32($peBytes,$o+12); $vs=[BitConverter]::ToUInt32($peBytes,$o+8); $rp=[BitConverter]::ToUInt32($peBytes,$o+20); $rs=[BitConverter]::ToUInt32($peBytes,$o+16); if ($rva -ge $va -and $rva -lt ($va+[Math]::Max($vs,$rs))) { return ($rp+($rva-$va)) } }; return -1 }
        $impOff = Convert-RvaToOff $impRva; $peDlls = @()
        while ($impOff -ge 0) { $nr=[BitConverter]::ToUInt32($peBytes,$impOff+12); if ($nr -eq 0){break}; $no=Convert-RvaToOff $nr; if ($no -lt 0){break}; $dn=''; while($peBytes[$no] -ne 0){$dn+=[char]$peBytes[$no];$no++}; $peDlls+=$dn; $impOff+=20 }
        if (-not $AllowDynamicCrt) { $dyn = $peDlls | Where-Object { $_ -match '^(?i)(VCRUNTIME140|MSVCP140|api-ms-win-crt-|ucrtbase\.dll$)' }; if ($dyn) { throw ('Dynamic CRT in ' + $p.Src + ': ' + ($dyn -join ',')) } }
    }
}

$cabPath = Join-Path $stage 'HyperWinGovernor.cab'
$ddfPath = Join-Path $stage 'HyperWinGovernor.ddf'
$ddfLines = @(
    '.OPTION EXPLICIT',
    '.Set CabinetNameTemplate=HyperWinGovernor.cab',
    '.Set DiskDirectory1=.',
    '.Set CompressionType=MSZIP',
    '.Set Cabinet=ON',
    '.Set Compress=ON',
    '.Set MaxDiskSize=0'
)
foreach ($p in $payloadDefs) { Copy-Item -Force $p.Src (Join-Path $stage $p.Id); $ddfLines += ('"' + $p.Id + '" ' + $p.Id) }
Set-Content -Path $ddfPath -Value ($ddfLines -join "`r`n") -Encoding Default
Push-Location $stage
try {
    & makecab.exe /V0 /F $ddfPath | Out-Null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $cabPath)) { throw "makecab failed ($LASTEXITCODE)" }
} finally { Pop-Location }

$msiStage = Join-Path $stage 'HyperWin_Governor_Setup_x64.msi'
$msiLocal = Join-Path $PSScriptRoot 'HyperWin_Governor_Setup_x64.msi'
$msiRoot  = Join-Path $root 'HyperWin_Governor_Setup_x64.msi'
if (Test-Path $msiRoot)  { Remove-Item -Force $msiRoot }

$wi = New-Object -ComObject WindowsInstaller.Installer
$db = $wi.OpenDatabase($msiStage, 3)

function Exec-Sql([object]$database, [string]$sql) {
    try {
        $v = $database.OpenView($sql)
        $v.Execute()
        $v.Close()
    } catch {
        throw ('HyperWin MSI SQL error on: ' + $sql + ' -> ' + $_)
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
    'CREATE TABLE `AdminUISequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)',
    'CREATE TABLE `AdminExecuteSequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)',
    'CREATE TABLE `AdvtExecuteSequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)'
)
foreach ($stmt in $ddl) { Exec-Sql $db $stmt }

$si = $db.SummaryInformation(20)
$si.Property(1)  = 1252
$si.Property(2)  = 'HyperWin Governor, HyperConverter & HyperRWKV Installation Database'
$si.Property(3)  = 'HyperWin Governor 4.5 + HyperConverter + HyperRWKV Chat (64-bit)'
$si.Property(4)  = 'HyperWin Governor / stackC Project'
$si.Property(5)  = 'Windows 11;Hybrid CPU;EcoQoS;Optimus;BalTrit64;HyperSAT;WiFi;DNS;VRR;HAGS;DLSS4;ITSec;HyperDroid;VRS;rANS32;DeepCalcAI;x64;Installer'
$si.Property(6)  = '64-bit Hybrid P/E-Core + MemPrio Governor, AAA Perf/W Pacer, Deep Calc AI & RWKV-7/Inkling Inference Optimizer, VRS/VisBuf64 & 32-Way rANS'
$si.Property(7)  = 'x64;1033'
$si.Property(9)  = ('{' + [guid]::NewGuid().ToString().ToUpper() + '}')
$si.Property(14) = 200
$si.Property(15) = 10
$si.Property(18) = 'HyperWin Governor Native MSI Builder'
$si.Property(19) = 2
$si.Persist()

$props = [ordered]@{
    'ProductCode'            = ('{' + [guid]::NewGuid().ToString().ToUpper() + '}')
    'UpgradeCode'            = '{9C42E801-7D3A-4B18-9F11-8811223344FF}'
    'ProductName'            = 'HyperWin Governor'
    'ProductVersion'         = '4.9.0'
    'Manufacturer'           = 'HyperWin Governor / stackC Project'
    'ProductLanguage'        = '1033'
    'REINSTALLMODE'          = 'amus'
    'ALLUSERS'               = '1'
    'MSIINSTALLPERUSER'      = '0'
    'ADD_STARTMENU'          = '1'
    'ADD_DESKTOP'            = '1'
    'ADD_AUTOSTART'          = '1'
    'ADD_PATH'               = '1'
    'LAUNCH_AFTER_INSTALL'   = '1'
    'DOWNLOAD_RWKV'          = '1'
    'ARPPRODUCTICON'         = 'HyperWin_Governor.ico'
    'ARPCOMMENTS'            = '64-bit Windows 10/11 HyperWin Governor, NetShieldBoost DDoS/Timing Shield, HyperConverter 4K/1080p HDR, HyperRWKV 3B & Sniffnet'
    'DefaultUIFont'          = 'DlgFont8'
    'ErrorDialog'            = 'ErrorDlg'
    'SecureCustomProperties' = 'ADD_STARTMENU;ADD_DESKTOP;ADD_AUTOSTART;ADD_PATH;LAUNCH_AFTER_INSTALL;DOWNLOAD_RWKV;INSTALLFOLDER;OLD_VERSION_FOUND;NEWER_VERSION_FOUND;CLI_INSTALLFOLDER;PERUSER_DIR_SET;MSIINSTALLPERUSER'
}
foreach ($k in $props.Keys) {
    Exec-Sql $db ('INSERT INTO `Property` (`Property`, `Value`) VALUES ({0}, {1})' -f (SqlStr $k), (SqlStr $props[$k]))
}

$dirs = @(
    @('TARGETDIR',            $null,                   'SourceDir'),
    @('ProgramFiles64Folder', 'TARGETDIR',             '.:PFiles64'),@('LocalAppDataFolder','TARGETDIR','.:LocalApp'),@('UserProgramsFolder','LocalAppDataFolder','Programs'),
    @('INSTALLFOLDER',        'ProgramFiles64Folder',  'HYPRWIN|HyperWin Governor'),
    @('ProgramMenuFolder',    'TARGETDIR',             '.:Programs'),
    @('StartMenuSubFolder',   'ProgramMenuFolder',     'HYPRWIN|HyperWin Governor'),
    @('DesktopFolder',        'TARGETDIR',             '.:Desktop')
)
foreach ($d in $dirs) {
    Exec-Sql $db ('INSERT INTO `Directory` (`Directory`, `Directory_Parent`, `DefaultDir`) VALUES ({0}, {1}, {2})' -f (SqlStr $d[0]), (SqlStr $d[1]), (SqlStr $d[2]))
}

Exec-Sql $db 'INSERT INTO `Feature` (`Feature`, `Feature_Parent`, `Title`, `Description`, `Display`, `Level`, `Directory_`, `Attributes`) VALUES (''HyperWinMain'', NULL, ''HyperWin Governor 4.5 Suite (64-bit)'', ''64-bit Windows 10/11 Hybrid P/E-Core Governor, HyperConverter 4K/1080p HDR10/DoVi/AV1/HEVC, HyperRWKV 3B Latent Chat (2 GiB memory + RAG), and Sniffnet Network Monitor.'', 1, 1, ''INSTALLFOLDER'', 16)'

$comps = @(
    @('CompHwExe',       '{8D110001-7D3A-4B18-9F11-300000000001}', 'INSTALLFOLDER',      256, $null,             'FileHwExe'),
    @('CompHwConverter', '{8D110010-7D3A-4B18-9F11-300000000010}', 'INSTALLFOLDER',      256, $null,             'FileHwConverter'),
    @('CompHwRwkvChat',  '{8D110011-7D3A-4B18-9F11-300000000011}', 'INSTALLFOLDER',      256, $null,             'FileHwRwkvChat'),
    @('CompHwNetShield', '{8D110012-7D3A-4B18-9F11-300000000012}', 'INSTALLFOLDER',      256, $null,             'FileHwNetShield'),
    @('CompHwSniffnet',  '{8D110009-7D3A-4B18-9F11-300000000009}', 'INSTALLFOLDER',      256, $null,             'FileHwSniffnet'),
    @('CompHwIco',       '{8D110002-7D3A-4B18-9F11-300000000002}', 'INSTALLFOLDER',      256, $null,             'FileHwIco'),
    @('CompHwReadme',    '{8D110003-7D3A-4B18-9F11-300000000003}', 'INSTALLFOLDER',      256, $null,             'FileHwReadme'),
    @('CompHwAppPaths',  '{8D110004-7D3A-4B18-9F11-300000000004}', 'INSTALLFOLDER',      260, $null,             'RegHwAppPath'),
    @('CompHwStart',     '{8D110005-7D3A-4B18-9F11-300000000005}', 'StartMenuSubFolder', 260, 'ADD_STARTMENU=1', 'RegHwStartFlag'),
    @('CompHwDesktop',   '{8D110006-7D3A-4B18-9F11-300000000006}', 'DesktopFolder',      260, 'ADD_DESKTOP=1',   'RegHwDeskFlag'),
    @('CompHwAutostart', '{8D110007-7D3A-4B18-9F11-300000000007}', 'INSTALLFOLDER',      260, 'ADD_AUTOSTART=1', 'RegHwAutostart'),
    @('CompHwPath',      '{8D110008-7D3A-4B18-9F11-300000000008}', 'INSTALLFOLDER',      260, 'ADD_PATH=1',      'RegHwPathFlag')
)
foreach ($c in $comps) {
    Exec-Sql $db ('INSERT INTO `Component` (`Component`, `ComponentId`, `Directory_`, `Attributes`, `Condition`, `KeyPath`) VALUES ({0}, {1}, {2}, {3}, {4}, {5})' -f (SqlStr $c[0]), (SqlStr $c[1]), (SqlStr $c[2]), $c[3], (SqlStr $c[4]), (SqlStr $c[5]))
    Exec-Sql $db ('INSERT INTO `FeatureComponents` (`Feature_`, `Component_`) VALUES (''HyperWinMain'', {0})' -f (SqlStr $c[0]))
}

$seq = 1
foreach ($p in $payloadDefs) {
    $sz = (Get-Item $p.Src).Length
    $fv = $wi.FileVersion($p.Src)
    if ([string]::IsNullOrWhiteSpace($fv)) { $fv = $null }
    Exec-Sql $db ('INSERT INTO `File` (`File`, `Component_`, `FileName`, `FileSize`, `Version`, `Language`, `Attributes`, `Sequence`) VALUES ({0}, {1}, {2}, {3}, {4}, NULL, {5}, {6})' -f (SqlStr $p.Id), (SqlStr $p.Comp), (SqlStr $p.Name), $sz, (SqlStr $fv), $p.Attr, $seq)
    $seq++
}
Exec-Sql $db ('INSERT INTO `Media` (`DiskId`, `LastSequence`, `DiskPrompt`, `Cabinet`, `VolumeLabel`, `Source`) VALUES (1, {0}, ''HyperWin Governor'', ''#HyperWinGovernor.cab'', NULL, NULL)' -f $payloadDefs.Count)

$vCab = $db.OpenView('INSERT INTO `_Streams` (`Name`, `Data`) VALUES (''HyperWinGovernor.cab'', ?)')
$rCab = $wi.CreateRecord(1); $rCab.SetStream(1, $cabPath); $vCab.Execute($rCab); $vCab.Close()
$vIco = $db.OpenView('INSERT INTO `Icon` (`Name`, `Data`) VALUES (''HyperWin_Governor.ico'', ?)')
$rIco = $wi.CreateRecord(1); $rIco.SetStream(1, $icoPath); $vIco.Execute($rIco); $vIco.Close()

Exec-Sql $db 'INSERT INTO `Environment` (`Environment`, `Name`, `Value`, `Component_`) VALUES (''EnvHwPath'', ''=-*PATH'', ''[~];[INSTALLFOLDER]'', ''CompHwPath'')'

$regs = @(
    @('RegHwAppPath',       2, 'SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\hyperwin_governor.exe', $null, '[INSTALLFOLDER]hyperwin_governor.exe', 'CompHwAppPaths'),
    @('RegHcAppPath',       2, 'SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\hyper_converter.exe',   $null, '[INSTALLFOLDER]hyper_converter.exe',   'CompHwAppPaths'),
    @('RegRwkvChatAppPath', 2, 'SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\hyper_rwkv_chat.exe',   $null, '[INSTALLFOLDER]hyper_rwkv_chat.exe',   'CompHwAppPaths'),
    @('RegNsHwAppPath',     2, 'SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\hyperwin_netshield.exe', $null, '[INSTALLFOLDER]netshield_boost.exe',  'CompHwAppPaths'),
    @('RegHwAutostart', 1, 'Software\Microsoft\Windows\CurrentVersion\Run', 'HyperWinGovernor', '"[INSTALLFOLDER]hyperwin_governor.exe" --tray', 'CompHwAutostart'),
    @('RegHwStartFlag', 1, 'Software\HyperWinGovernor\Install', 'StartMenuShortcut', '#1', 'CompHwStart'),
    @('RegHwDeskFlag',  1, 'Software\HyperWinGovernor\Install', 'DesktopShortcut',   '#1', 'CompHwDesktop'),
    @('RegHwPathFlag',  2, 'Software\HyperWinGovernor\Install', 'SystemPathAdded',   '#1', 'CompHwPath')
)
foreach ($r in $regs) {
    Exec-Sql $db ('INSERT INTO `Registry` (`Registry`, `Root`, `Key`, `Name`, `Value`, `Component_`) VALUES ({0}, {1}, {2}, {3}, {4}, {5})' -f (SqlStr $r[0]), $r[1], (SqlStr $r[2]), (SqlStr $r[3]), (SqlStr $r[4]), (SqlStr $r[5]))
}

Exec-Sql $db 'INSERT INTO `CreateFolder` (`Directory_`, `Component_`) VALUES (''StartMenuSubFolder'', ''CompHwStart'')'
Exec-Sql $db 'INSERT INTO `RemoveFile` (`FileKey`, `Component_`, `FileName`, `DirProperty`, `InstallMode`) VALUES (''RemHwStart'', ''CompHwStart'', ''*'', ''StartMenuSubFolder'', 2)'

$shortcuts = @(
    @('ScHwStartApp',        'StartMenuSubFolder', 'HYPRWIN|HyperWin Governor',        'CompHwStart',     '[#FileHwExe]',       $null, 'Windows 10/11 Hybrid P/E-Core & NVIDIA RTX Tray Governor',                                    'HyperWin_Governor.ico', 0, 'INSTALLFOLDER'),
    @('ScHwStartConverter',  'StartMenuSubFolder', 'HCONV|HyperConverter 4K HDR',      'CompHwStart',     '[#FileHwConverter]', $null, 'HyperConverter 4K/1080p HDR10/DoVi/AV1/HEVC (60Hz & Native FPS) + 24/96 FLAC',                'HyperWin_Governor.ico', 0, 'INSTALLFOLDER'),
    @('ScHwStartRwkvChat',   'StartMenuSubFolder', 'HRWKV|HyperRWKV Latent Chat',      'CompHwStart',     '[#FileHwRwkvChat]',  $null, 'Isolated Second RWKV-7 3B Latent-Space Chat (2 GiB Extended Memory + Fixed RAG)',             'HyperWin_Governor.ico', 0, 'INSTALLFOLDER'),
    @('ScHwStartNetShield',  'StartMenuSubFolder', 'NSHIELD|NetShieldBoost Defender',  'CompHwStart',     '[#FileHwNetShield]', '--gui', 'NetShieldBoost Timing Privacy & Stateless LHL DDoS Defender',                                'HyperWin_Governor.ico', 0, 'INSTALLFOLDER'),
    @('ScHwStartSniffnet',   'StartMenuSubFolder', 'SNIFFNT|Sniffnet Network Monitor', 'CompHwSniffnet',  '[#FileHwSniffnet]',  $null, 'HyperWin Sniffnet Network Monitor (rANS32 + RLS-LinUCB + ITSec)',                             'HyperWin_Governor.ico', 0, 'INSTALLFOLDER'),
    @('ScHwStartReadme',     'StartMenuSubFolder', 'README|Quick Start Guide',         'CompHwStart',     '[#FileHwReadme]',    $null, 'Open HyperWin Governor 4.5 Quick Start Guide',                                                $null,                   0, 'INSTALLFOLDER'),
    @('ScHwDesktopApp',      'DesktopFolder',      'HYPRWIN|HyperWin Governor',        'CompHwDesktop',   '[#FileHwExe]',       $null, 'Windows 10/11 Hybrid P/E-Core & NVIDIA RTX Tray Governor',                                    'HyperWin_Governor.ico', 0, 'INSTALLFOLDER'),
    @('ScHwDesktopConverter','DesktopFolder',      'HCONV|HyperConverter 4K HDR',      'CompHwDesktop',   '[#FileHwConverter]', $null, 'HyperConverter 4K/1080p HDR10/DoVi/AV1/HEVC (60Hz & Native FPS) + 24/96 FLAC',                'HyperWin_Governor.ico', 0, 'INSTALLFOLDER'),
    @('ScHwDesktopRwkvChat', 'DesktopFolder',      'HRWKV|HyperRWKV Latent Chat',      'CompHwDesktop',   '[#FileHwRwkvChat]',  $null, 'Isolated Second RWKV-7 3B Latent-Space Chat (2 GiB Extended Memory + Fixed RAG)',             'HyperWin_Governor.ico', 0, 'INSTALLFOLDER')
)
foreach ($s in $shortcuts) {
    Exec-Sql $db ('INSERT INTO `Shortcut` (`Shortcut`, `Directory_`, `Name`, `Component_`, `Target`, `Arguments`, `Description`, `Hotkey`, `Icon_`, `IconIndex`, `ShowCmd`, `WkDir`) VALUES ({0}, {1}, {2}, {3}, {4}, {5}, {6}, NULL, {7}, {8}, 1, {9})' -f (SqlStr $s[0]), (SqlStr $s[1]), (SqlStr $s[2]), (SqlStr $s[3]), (SqlStr $s[4]), (SqlStr $s[5]), (SqlStr $s[6]), (SqlStr $s[7]), $s[8], (SqlStr $s[9]))
}

Exec-Sql $db 'INSERT INTO `Upgrade` (`UpgradeCode`, `VersionMin`, `VersionMax`, `Language`, `Attributes`, `Remove`, `ActionProperty`) VALUES (''{9C42E801-7D3A-4B18-9F11-8811223344FF}'', ''0.0.0'', ''4.9.0'', NULL, 768, NULL, ''OLD_VERSION_FOUND'')'
Exec-Sql $db 'INSERT INTO `LaunchCondition` (`Condition`,`Description`) VALUES (''VersionNT64 >= 603'',''HyperWin requires 64-bit Windows.'')'
Exec-Sql $db 'INSERT INTO `LaunchCondition` (`Condition`,`Description`) VALUES (''NOT NEWER_VERSION_FOUND'',''A newer version of HyperWin is already installed.'')'
Exec-Sql $db 'INSERT INTO `Upgrade` (`UpgradeCode`,`VersionMin`,`VersionMax`,`Language`,`Attributes`,`Remove`,`ActionProperty`) VALUES (''{9C42E801-7D3A-4B18-9F11-8811223344FF}'',''4.9.0'',NULL,NULL,2,NULL,''NEWER_VERSION_FOUND'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`,`Type`,`Source`,`Target`) VALUES (''SaveCliInstallDir'',51,''CLI_INSTALLFOLDER'',''[INSTALLFOLDER]'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`,`Type`,`Source`,`Target`) VALUES (''SetPerUserInstallDir'',35,''INSTALLFOLDER'',''[LocalAppDataFolder]Programs\HyperWin'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`,`Type`,`Source`,`Target`) VALUES (''MarkPerUserDirSet'',51,''PERUSER_DIR_SET'',''1'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`, `Type`, `Source`, `Target`) VALUES (''StopHyperWinDaemon'', 82, ''FileHwExe'', ''--stop-daemon'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`, `Type`, `Source`, `Target`) VALUES (''LaunchHyperWinNow'', 210, ''FileHwExe'', ''--from-installer'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`, `Type`, `Source`, `Target`) VALUES (''LaunchRwkvSetupNow'', 210, ''FileHwRwkvChat'', ''--from-installer'')'

Exec-Sql $db 'INSERT INTO `TextStyle` (`TextStyle`, `FaceName`, `Size`, `Color`, `StyleBits`) VALUES (''DlgFont8'', ''Segoe UI'', 9, 0, 0)'
Exec-Sql $db 'INSERT INTO `TextStyle` (`TextStyle`, `FaceName`, `Size`, `Color`, `StyleBits`) VALUES (''DlgTitle'', ''Segoe UI'', 11, 0, 1)'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''ADD_STARTMENU'', ''1'')'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''ADD_DESKTOP'', ''1'')'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''ADD_AUTOSTART'', ''1'')'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''ADD_PATH'', ''1'')'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''LAUNCH_AFTER_INSTALL'', ''1'')'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''DOWNLOAD_RWKV'', ''1'')'

foreach ($u in @(@('bytes','bytes'),@('KB','KB'),@('MB','MB'),@('GB','GB'),@('NewFolder','New Folder'),@('SelAbsentLocal','Will not be installed'),@('SelLocalLocal','Will be installed'))) {
    Exec-Sql $db ('INSERT INTO `UIText` (`Key`, `Text`) VALUES ({0}, {1})' -f (SqlStr $u[0]), (SqlStr $u[1]))
}
foreach ($a in @(@('CostFinalize','Computing disk space...',$null),@('InstallValidate','Validating installation...',$null),@('InstallFiles','Installing HyperWin Governor files...','File: [1]'),@('CreateShortcuts','Creating shortcuts...','Shortcut: [1]'),@('WriteRegistryValues','Registering autostart & app paths...','Key: [1]'),@('WriteEnvironmentStrings','Adding hyperwin_governor.exe to PATH...','Variable: [1]'),@('RemoveFiles','Removing HyperWin Governor files...','File: [1]'))) {
    Exec-Sql $db ('INSERT INTO `ActionText` (`Action`, `Description`, `Template`) VALUES ({0}, {1}, {2})' -f (SqlStr $a[0]), (SqlStr $a[1]), (SqlStr $a[2]))
}
Exec-Sql $db 'INSERT INTO `Error` (`Error`, `Message`) VALUES (1707, ''Installation completed successfully.'')'

$dialogs = @(
    @('SetupDlg',       50, 50, 384, 314, 3, 'HyperWin Governor 4.5 Suite Setup (64-bit)', 'InstallFolderEdit', 'InstallBtn', 'CancelBtn'),
    @('BrowseDlg',      50, 50, 370, 250, 3, 'Change Installation Folder',         'PathEdit',          'OKBtn',      'CancelBtn'),
    @('MaintenanceDlg', 50, 50, 360, 180, 3, 'HyperWin Governor Maintenance',        'RepairBtn',         'RepairBtn',  'CancelBtn'),
    @('ProgressDlg',    50, 50, 360, 150, 1, 'Installing HyperWin Governor...',      'CancelBtn',         'CancelBtn',  'CancelBtn'),
    @('ExitDlg',        50, 50, 360, 160, 3, 'HyperWin Governor Setup Complete',     'FinishBtn',         'FinishBtn',  'FinishBtn'),
    @('UserExitDlg',    50, 50, 360, 140, 3, 'HyperWin Governor Setup Cancelled',    'FinishBtn',         'FinishBtn',  'FinishBtn'),
    @('FatalErrorDlg',  50, 50, 360, 140, 3, 'HyperWin Governor Setup Error',        'FinishBtn',         'FinishBtn',  'FinishBtn'),
    @('FilesInUse',50,50,370,230,19,'Files in Use','Retry','Retry','Exit'), @('ErrorDlg',       50, 10, 270, 105, 65543, 'Installer Information',            'O','O','C')
)
foreach ($dlg in $dialogs) {
    Exec-Sql $db ('INSERT INTO `Dialog` (`Dialog`, `HCentering`, `VCentering`, `Width`, `Height`, `Attributes`, `Title`, `Control_First`, `Control_Default`, `Control_Cancel`) VALUES ({0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9})' -f (SqlStr $dlg[0]), $dlg[1], $dlg[2], $dlg[3], $dlg[4], $dlg[5], (SqlStr $dlg[6]), (SqlStr $dlg[7]), (SqlStr $dlg[8]), (SqlStr $dlg[9]))
}

$controls = @(
    @('SetupDlg', 'TitleBanner',       'Text',       18,  14, 348, 22, 65539, $null,           '{\DlgTitle}HyperWin Governor 4.5 Suite Setup (x64)', $null, $null),
    @('SetupDlg', 'SubText',           'Text',       18,  38, 348, 32, 65539, $null,           'Installs HyperWin Governor 4.9, NetShieldBoost DDoS/Timing Shield, HyperConverter, HyperRWKV Chat && Sniffnet Monitor.', $null, $null),
    @('SetupDlg', 'FolderLbl',         'Text',       18,  78, 300, 14, 65539, $null,           '&Install Location (64-bit Program Files by default):', $null, $null),
    @('SetupDlg', 'InstallFolderEdit', 'PathEdit',   18,  94, 278, 18, 7,     'INSTALLFOLDER', $null, 'BrowseBtn', $null),
    @('SetupDlg', 'BrowseBtn',         'PushButton', 302, 93,  64, 19, 3,     $null,           '&Browse...', 'StartMenuChk', $null),
    @('SetupDlg', 'OptionsLbl',        'Text',       18, 122, 300, 14, 65539, $null,           'Shortcuts && Windows 11 Startup Options:', $null, $null),
    @('SetupDlg', 'StartMenuChk',      'CheckBox',   22, 140, 340, 18, 3,     'ADD_STARTMENU', 'Add HyperWin Governor to the &Start Menu', 'DesktopChk', $null),
    @('SetupDlg', 'DesktopChk',        'CheckBox',   22, 162, 340, 18, 3,     'ADD_DESKTOP',   'Create a HyperWin Governor shortcut on the &Desktop', 'AutoChk', $null),
    @('SetupDlg', 'AutoChk',           'CheckBox',   22, 184, 340, 18, 3,     'ADD_AUTOSTART', 'Start minimized in System &Tray when signing into Windows', 'PathChk', $null),
    @('SetupDlg', 'PathChk',           'CheckBox',   22, 206, 340, 18, 3,     'ADD_PATH',      'Add hyperwin_governor.exe to System &PATH', 'RwkvChk', $null),
    @('SetupDlg', 'RwkvChk',           'CheckBox',   22, 228, 346, 18, 3,     'DOWNLOAD_RWKV', 'Download && format &RWKV-7 3B Latent Chat model (~1.8 GB) after install', 'InstallBtn', $null),
    @('SetupDlg', 'BottomLine',        'Line',        0, 268, 384,  2, 3,     $null,           $null, $null, $null),
    @('SetupDlg', 'InstallBtn',        'PushButton', 234,280,  66, 18, 3,     $null,           '&Install', 'CancelBtn', $null),
    @('SetupDlg', 'CancelBtn',         'PushButton', 306,280,  60, 18, 3,     $null,           '&Cancel', 'InstallFolderEdit', $null),

    @('BrowseDlg', 'LookInLbl',  'Text',           16,  14,  54, 14, 65539, $null,            '&Look in:', $null, $null),
    @('BrowseDlg', 'DirCombo',   'DirectoryCombo', 72,  12, 240, 80, 458755,'_BrowseProperty', $null, 'UpBtn', $null),
    @('BrowseDlg', 'UpBtn',      'PushButton',    318,  12,  36, 18, 3,     $null,            'Up', 'DirList', $null),
    @('BrowseDlg', 'DirList',    'DirectoryList',  16,  38, 338,144, 7,     '_BrowseProperty', $null, 'PathEdit', $null),
    @('BrowseDlg', 'FolderLbl',  'Text',           16, 188,  56, 14, 65539, $null,            '&Folder name:', $null, $null),
    @('BrowseDlg', 'PathEdit',   'PathEdit',       74, 186, 280, 18, 3,     '_BrowseProperty', $null, 'OKBtn', $null),
    @('BrowseDlg', 'OKBtn',      'PushButton',    224, 220,  62, 18, 3,     $null,            'OK', 'CancelBtn', $null),
    @('BrowseDlg', 'CancelBtn',  'PushButton',    292, 220,  62, 18, 3,     $null,            'Cancel', 'DirCombo', $null),

    @('MaintenanceDlg', 'MaintTitle', 'Text',       18, 16, 324, 20, 65539, $null, '{\DlgTitle}Repair or Remove HyperWin Governor', $null, $null),
    @('MaintenanceDlg', 'MaintDesc',  'Text',       18, 44, 324, 28, 65539, $null, 'HyperWin Governor is already installed on this computer.', $null, $null),
    @('MaintenanceDlg', 'RepairBtn',  'PushButton', 120,144, 72, 18, 3,     $null, '&Repair', 'RemoveBtn', $null),
    @('MaintenanceDlg', 'RemoveBtn',  'PushButton', 200,144, 72, 18, 3,     $null, 'R&emove', 'CancelBtn', $null),
    @('MaintenanceDlg', 'CancelBtn',  'PushButton', 280,144, 64, 18, 3,     $null, 'Cancel', 'RepairBtn', $null),

    @('ProgressDlg', 'ProgTitle',  'Text',        18, 16, 324, 20, 65539, $null, '{\DlgTitle}Installing HyperWin Governor...', $null, $null),
    @('ProgressDlg', 'StatusLbl',  'Text',        18, 46, 324, 16, 65539, $null, 'Preparing...', $null, $null),
    @('ProgressDlg', 'ProgBar',    'ProgressBar', 18, 70, 324, 16, 65537, $null, 'Progress done', $null, $null),
    @('ProgressDlg', 'CancelBtn',  'PushButton', 280,116,  64, 18, 3,     $null, 'Cancel', 'CancelBtn', $null),

    @('ExitDlg',       'DoneTitle',  'Text',       18, 18, 324, 22, 65539, $null, '{\DlgTitle}HyperWin Governor Setup Complete', $null, $null),
    @('ExitDlg',       'DoneText',   'Text',       18, 46, 324, 38, 65539, $null, 'HyperWin Governor 4.5, HyperConverter && HyperRWKV Chat are installed. Click Finish to launch setup.', $null, $null),
    @('ExitDlg',       'LaunchChk',  'CheckBox',   18, 94, 324, 18,     3, 'LAUNCH_AFTER_INSTALL', '&Launch HyperWin Governor now (System Tray Daemon && Dashboard)', 'FinishBtn', $null),
    @('ExitDlg',       'FinishBtn',  'PushButton',280,126,  64, 18,     3, $null, '&Finish', 'LaunchChk', $null),
    @('UserExitDlg',   'UE_Text',    'Text',       18, 22, 324, 48, 65539, $null, 'HyperWin Governor Setup was cancelled.', $null, $null),
    @('UserExitDlg',   'FinishBtn',  'PushButton',280,104,  64, 18, 3,     $null, '&Finish', 'FinishBtn', $null),
    @('FatalErrorDlg', 'FE_Text',    'Text',       18, 22, 324, 48, 65539, $null, 'HyperWin Governor Setup ended prematurely because of an error.', $null, $null),
    @('FatalErrorDlg', 'FinishBtn',  'PushButton',280,104,  64, 18, 3,     $null, '&Finish', 'FinishBtn', $null),
    @('FilesInUse','FIUTitle','Text',18,12,334,18,65539,$null,'{\DlgTitle}Files in Use',$null,$null),@('FilesInUse','FIUDesc','Text',18,32,334,28,65539,$null,'The following applications are using files that need to be updated. Close them and click Retry.',$null,$null),@('FilesInUse','FIUList','ListBox',18,64,334,120,7,'FileInUseProcess',$null,'Retry',$null),@('FilesInUse','Retry','PushButton',146,196,64,18,3,$null,'&Retry','Ignore',$null),@('FilesInUse','Ignore','PushButton',216,196,64,18,3,$null,'&Ignore','Exit',$null),@('FilesInUse','Exit','PushButton',286,196,64,18,3,$null,'E&xit','FIUList',$null), @('ErrorDlg','ErrorText','Text',14,14,240,56,3,$null,'Information text',$null,$null),@('ErrorDlg','O','PushButton',10,76,46,18,3,$null,'&OK','Y',$null),@('ErrorDlg','Y','PushButton',60,76,46,18,3,$null,'&Yes','N',$null),@('ErrorDlg','N','PushButton',110,76,46,18,3,$null,'&No','C',$null),@('ErrorDlg','C','PushButton',160,76,50,18,3,$null,'&Cancel','R',$null),@('ErrorDlg','R','PushButton',214,76,46,18,3,$null,'&Retry','I',$null),@('ErrorDlg','I','PushButton',60,76,46,18,3,$null,'&Ignore','A',$null),@('ErrorDlg','A','PushButton',110,76,46,18,3,$null,'&Abort','O',$null)
)
foreach ($ct in $controls) {
    Exec-Sql $db ('INSERT INTO `Control` (`Dialog_`, `Control`, `Type`, `X`, `Y`, `Width`, `Height`, `Attributes`, `Property`, `Text`, `Control_Next`, `Help`) VALUES ({0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9}, {10}, {11})' -f (SqlStr $ct[0]), (SqlStr $ct[1]), (SqlStr $ct[2]), $ct[3], $ct[4], $ct[5], $ct[6], $ct[7], (SqlStr $ct[8]), (SqlStr $ct[9]), (SqlStr $ct[10]), (SqlStr $ct[11]))
}

$events = @(
    @('SetupDlg',       'BrowseBtn',  '[_BrowseProperty]', 'INSTALLFOLDER',       '1', 1),
    @('SetupDlg',       'BrowseBtn',  'SpawnDialog',       'BrowseDlg',           '1', 2),
    @('SetupDlg',       'InstallBtn', 'EndDialog',         'Return',              '1', 1),
    @('SetupDlg',       'CancelBtn',  'EndDialog',         'Exit',                '1', 1),
    @('BrowseDlg',      'UpBtn',      'DirectoryListUp',   '0',                   '1', 1),
    @('BrowseDlg',      'OKBtn',      'SetTargetPath',     '[_BrowseProperty]',   '1', 1),
    @('BrowseDlg',      'OKBtn',      'EndDialog',         'Return',              '1', 2),
    @('BrowseDlg',      'CancelBtn',  'EndDialog',         'Return',              '1', 1),
    @('MaintenanceDlg', 'RepairBtn',  'ReinstallMode',     'ecmus',               '1', 1),
    @('MaintenanceDlg', 'RepairBtn',  'Reinstall',         'ALL',                 '1', 2),
    @('MaintenanceDlg', 'RepairBtn',  'EndDialog',         'Return',              '1', 3),
    @('MaintenanceDlg', 'RemoveBtn',  'Remove',            'ALL',                 '1', 1),
    @('MaintenanceDlg', 'RemoveBtn',  'EndDialog',         'Return',              '1', 2),
    @('MaintenanceDlg', 'CancelBtn',  'EndDialog',         'Exit',                '1', 1),
    @('ProgressDlg',    'CancelBtn',  'SpawnDialog',       'UserExitDlg',         '1', 1),
    @('ExitDlg',        'FinishBtn',  'DoAction',          'LaunchHyperWinNow',   'LAUNCH_AFTER_INSTALL=1 AND NOT REMOVE~="ALL"', 1),
    @('ExitDlg',        'FinishBtn',  'DoAction',          'LaunchRwkvSetupNow',  'DOWNLOAD_RWKV=1 AND NOT REMOVE~="ALL"', 2),
    @('ExitDlg',        'FinishBtn',  'EndDialog',         'Return',              '1', 3),
    @('UserExitDlg',    'FinishBtn',  'EndDialog',         'Exit',                '1', 1),
    @('FatalErrorDlg',  'FinishBtn',  'EndDialog',         'Exit',                '1', 1),
    @('FilesInUse','Retry','EndDialog','Retry','1',1),@('FilesInUse','Ignore','EndDialog','Ignore','1',1),@('FilesInUse','Exit','EndDialog','Exit','1',1), @('ErrorDlg','O','EndDialog','ErrorOk','1',1),@('ErrorDlg','Y','EndDialog','ErrorYes','1',1),@('ErrorDlg','N','EndDialog','ErrorNo','1',1),@('ErrorDlg','C','EndDialog','ErrorCancel','1',1),@('ErrorDlg','R','EndDialog','ErrorRetry','1',1),@('ErrorDlg','I','EndDialog','ErrorIgnore','1',1),@('ErrorDlg','A','EndDialog','ErrorAbort','1',1)
)
foreach ($ev in $events) {
    Exec-Sql $db ('INSERT INTO `ControlEvent` (`Dialog_`, `Control_`, `Event`, `Argument`, `Condition`, `Ordering`) VALUES ({0}, {1}, {2}, {3}, {4}, {5})' -f (SqlStr $ev[0]), (SqlStr $ev[1]), (SqlStr $ev[2]), (SqlStr $ev[3]), (SqlStr $ev[4]), $ev[5])
}
Exec-Sql $db 'INSERT INTO `EventMapping` (`Dialog_`, `Control_`, `Event`, `Attribute`) VALUES (''ProgressDlg'', ''StatusLbl'', ''ActionText'', ''Text'')'
Exec-Sql $db 'INSERT INTO `EventMapping` (`Dialog_`, `Control_`, `Event`, `Attribute`) VALUES (''ProgressDlg'', ''ProgBar'', ''SetProgress'', ''Progress'')'

foreach ($q in @(@('FindRelatedProducts',$null,100),@('LaunchConditions',$null,200),@('AppSearch',$null,300),@('SaveCliInstallDir','INSTALLFOLDER',750),@('CostInitialize',$null,800),@('FileCost',$null,900),@('CostFinalize',$null,1000),@('SetPerUserInstallDir','NOT Installed AND NOT ALLUSERS=1 AND NOT CLI_INSTALLFOLDER AND NOT PERUSER_DIR_SET',1050),@('MarkPerUserDirSet','NOT Installed AND NOT ALLUSERS=1 AND NOT PERUSER_DIR_SET',1051),@('SetupDlg','NOT Installed',1200),@('MaintenanceDlg','Installed',1250),@('ProgressDlg',$null,1280),@('ExecuteAction',$null,1300),@('ExitDlg',$null,-1),@('UserExitDlg',$null,-2),@('FatalErrorDlg',$null,-3))) {
    Exec-Sql $db ('INSERT INTO `InstallUISequence` (`Action`, `Condition`, `Sequence`) VALUES ({0}, {1}, {2})' -f (SqlStr $q[0]), (SqlStr $q[1]), $q[2])
}
foreach ($q in @(@('FindRelatedProducts',$null,100),@('LaunchConditions',$null,200),@('SaveCliInstallDir','INSTALLFOLDER',750),@('CostInitialize',$null,800),@('FileCost',$null,900),@('CostFinalize',$null,1000),@('SetPerUserInstallDir','NOT Installed AND NOT ALLUSERS=1 AND NOT CLI_INSTALLFOLDER AND NOT PERUSER_DIR_SET',1050),@('MarkPerUserDirSet','NOT Installed AND NOT ALLUSERS=1 AND NOT PERUSER_DIR_SET',1051),@('InstallValidate',$null,1400),@('InstallInitialize',$null,1500),@('RemoveExistingProducts',$null,1525),@('StopHyperWinDaemon','Installed',1350),@('ProcessComponents',$null,1600),@('UnpublishFeatures',$null,1800),@('RemoveRegistryValues',$null,2600),@('RemoveShortcuts',$null,3200),@('RemoveEnvironmentStrings',$null,3300),@('RemoveFiles',$null,3500),@('RemoveFolders',$null,3600),@('CreateFolders',$null,3700),@('InstallFiles',$null,4000),@('CreateShortcuts',$null,4500),@('WriteRegistryValues',$null,5000),@('WriteEnvironmentStrings',$null,5200),@('RegisterUser',$null,6000),@('RegisterProduct',$null,6100),@('PublishFeatures',$null,6300),@('PublishProduct',$null,6400),@('InstallFinalize',$null,6600),@('LaunchHyperWinNow','NOT REMOVE~="ALL" AND UILevel<5',6650),@('LaunchRwkvSetupNow','NOT REMOVE~="ALL" AND UILevel<5 AND DOWNLOAD_RWKV=1',6660))) {
    Exec-Sql $db ('INSERT INTO `InstallExecuteSequence` (`Action`, `Condition`, `Sequence`) VALUES ({0}, {1}, {2})' -f (SqlStr $q[0]), (SqlStr $q[1]), $q[2])
}
foreach ($q in @(@('SaveCliInstallDir','INSTALLFOLDER',750),@('CostInitialize',$null,800),@('FileCost',$null,900),@('CostFinalize',$null,1000),@('SetPerUserInstallDir','NOT Installed AND NOT ALLUSERS=1 AND NOT CLI_INSTALLFOLDER AND NOT PERUSER_DIR_SET',1050),@('MarkPerUserDirSet','NOT Installed AND NOT ALLUSERS=1 AND NOT PERUSER_DIR_SET',1051),@('InstallValidate',$null,1400),@('InstallInitialize',$null,1500),@('InstallAdminPackage',$null,3900),@('InstallFiles',$null,4000),@('InstallFinalize',$null,6600))) {
    Exec-Sql $db ('INSERT INTO `AdminExecuteSequence` (`Action`, `Condition`, `Sequence`) VALUES ({0}, {1}, {2})' -f (SqlStr $q[0]), (SqlStr $q[1]), $q[2])
}

$db.Commit()
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($db) | Out-Null
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($wi) | Out-Null
[GC]::Collect()
[GC]::WaitForPendingFinalizers()

Copy-Item -Force $msiStage $msiRoot
try {
    Copy-Item -Force $msiStage $msiLocal -ErrorAction Stop
} catch {
    Write-Warning ("Could not overwrite locked copy at ${msiLocal}: " + $_)
}
Write-Output ('HYPERWIN_MSI_BUILD_OK|path=' + $msiRoot + '|bytes=' + (Get-Item $msiRoot).Length)
