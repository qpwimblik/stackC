param([switch]$AllowDynamicCrt)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$stage = Join-Path $root 'target\msi_stage'
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force -Path $stage | Out-Null

# 1. Generate multi-res HyperDOS4.ico
$icoPath = Join-Path $PSScriptRoot 'HyperDOS4.ico'
& (Join-Path $PSScriptRoot 'generate_icon.ps1') -OutPath $icoPath

# 2. Verify all 6 payload files exist
$payloadDefs = @(
    @{ Id = 'FileHyperDosExe'; Name = 'HYPDOS4.EXE|hyperdos4.exe';          Src = (Join-Path $root 'target\release\hyperdos4.exe');        Comp = 'CompHyperDosExe'; Attr = 512 },
    @{ Id = 'FileZptStudExe';  Name = 'ZPTSTUD.EXE|zpt_studio.exe';         Src = (Join-Path $root 'target\release\zpt_studio.exe');       Comp = 'CompZptStudExe';  Attr = 512 },
    @{ Id = 'FileZptToolExe';  Name = 'ZPTTOOL.EXE|zpt_tool.exe';           Src = (Join-Path $root 'target\release\zpt_tool.exe');         Comp = 'CompZptToolExe';  Attr = 512 },
    @{ Id = 'FileDefaultCfg';  Name = 'HYPDOS4.CFG|hyperdos4.cfg';          Src = (Join-Path $root 'hyperdos4.cfg');                       Comp = 'CompDefaultCfg';  Attr = 512 },
    @{ Id = 'FileExpertPdf';   Name = 'GUIDE.PDF|HYPERDOS4_EXPERT_GUIDE.pdf'; Src = (Join-Path $root 'HYPERDOS4_EXPERT_GUIDE.pdf');        Comp = 'CompExpertPdf';   Attr = 512 },
    @{ Id = 'FileReadme';      Name = 'README.TXT|README_HYPERDOS4.txt';    Src = (Join-Path $PSScriptRoot 'README_HYPERDOS4.txt');        Comp = 'CompReadme';      Attr = 512 },
    @{ Id = 'FileIcon';        Name = 'HYPDOS4.ICO|HyperDOS4.ico';          Src = $icoPath;                                                Comp = 'CompIcon';        Attr = 512 }
)
foreach ($p in $payloadDefs) {
    if (-not (Test-Path $p.Src)) { throw ('Missing payload file: ' + $p.Src) }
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

# 3. Create embedded cabinet HyperDOS4.cab via makecab.exe
$cabPath = Join-Path $stage 'HyperDOS4.cab'
$ddfPath = Join-Path $stage 'HyperDOS4.ddf'
$ddfLines = @(
    '.OPTION EXPLICIT',
    '.Set CabinetNameTemplate=HyperDOS4.cab',
    '.Set DiskDirectory1=.',
    '.Set CompressionType=MSZIP',
    '.Set Cabinet=ON',
    '.Set Compress=ON',
    '.Set MaxDiskSize=0'
)
foreach ($p in $payloadDefs) { Copy-Item -Force $p.Src (Join-Path $stage $p.Id); $ddfLines += ('"' + $p.Id + '" ' + $p.Id) }
Set-Content -Path $ddfPath -Value ($ddfLines -join "`r`n") -Encoding ASCII
Push-Location $stage
try {
    & makecab.exe /V0 /F $ddfPath | Out-Null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $cabPath)) {
        throw "makecab failed ($LASTEXITCODE)"
    }
} finally {
    Pop-Location
}

# 4. Build x64 MSI Database via WindowsInstaller.Installer COM API
$msiLocal = Join-Path $PSScriptRoot 'HyperDOS4_Setup_x64.msi'
$msiRoot = Join-Path $root 'HyperDOS4_Setup_x64.msi'
if (Test-Path $msiLocal) { Remove-Item -Force $msiLocal }
if (Test-Path $msiRoot) { Remove-Item -Force $msiRoot }

$wi = New-Object -ComObject WindowsInstaller.Installer
$db = $wi.OpenDatabase($msiLocal, 3)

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

# Create MSI Schema Tables (single-quoted strings preserve literal SQL backticks!)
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
    'CREATE TABLE `Shortcut` (`Shortcut` CHAR(72) NOT NULL, `Directory_` CHAR(72) NOT NULL, `Name` CHAR(128) NOT NULL LOCALIZABLE, `Component_` CHAR(72) NOT NULL, `Target` CHAR(72) NOT NULL, `Arguments` CHAR(255), `Description` CHAR(255) LOCALIZABLE, `Hotkey` SHORT, `Icon_` CHAR(72), `IconIndex` SHORT, `ShowCmd` SHORT, `WkDir` CHAR(72) PRIMARY KEY `Shortcut`)',
    'CREATE TABLE `CreateFolder` (`Directory_` CHAR(72) NOT NULL, `Component_` CHAR(72) NOT NULL PRIMARY KEY `Directory_`, `Component_`)',
    'CREATE TABLE `RemoveFile` (`FileKey` CHAR(72) NOT NULL, `Component_` CHAR(72) NOT NULL, `FileName` CHAR(255) LOCALIZABLE, `DirProperty` CHAR(72) NOT NULL, `InstallMode` SHORT NOT NULL PRIMARY KEY `FileKey`)',
    'CREATE TABLE `CustomAction` (`Action` CHAR(72) NOT NULL, `Type` SHORT NOT NULL, `Source` CHAR(72), `Target` CHAR(255) PRIMARY KEY `Action`)',
    'CREATE TABLE `Upgrade` (`UpgradeCode` CHAR(38) NOT NULL, `VersionMin` CHAR(20), `VersionMax` CHAR(20), `Language` CHAR(255), `Attributes` LONG NOT NULL, `Remove` CHAR(255), `ActionProperty` CHAR(72) NOT NULL PRIMARY KEY `UpgradeCode`, `VersionMin`, `VersionMax`, `Language`, `Attributes`)',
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

# SummaryInformation Stream (x64;1033, Schema 200, Compressed WordCount=2)
$si = $db.SummaryInformation(20)
$si.Property(1)  = 1252
$si.Property(2)  = 'HyperDOS 4+ Workstation Installation Database'
$si.Property(3)  = 'HyperDOS 4+ Workstation (64-bit)'
$si.Property(4)  = 'HyperDOS / stackC Project'
$si.Property(5)  = 'DOSBox;MS-DOS4;3dfx;ZPT;x64;Installer'
$si.Property(6)  = '64-bit HyperDOS 4.10+ Retro DOS Workstation & .ZPT Collection Installer'
$si.Property(7)  = 'x64;1033'
$si.Property(9)  = ('{' + [guid]::NewGuid().ToString().ToUpper() + '}')
$si.Property(14) = 200
$si.Property(15) = 10
$si.Property(18) = 'HyperDOS4 Native MSI Builder'
$si.Property(19) = 2
$si.Persist()

# Property Table
$props = [ordered]@{
    'ProductCode'            = '{4F19C82B-9A3D-47E1-8B42-119A55C40423}'
    'UpgradeCode'            = '{8D2E4F1A-7C91-4B52-9A63-5E1F82C4A910}'
    'ProductName'            = 'HyperDOS 4+ Workstation'
    'ProductVersion'         = '4.23.0'
    'Manufacturer'           = 'HyperDOS / stackC Project'
    'ProductLanguage'        = '1033'
    'ALLUSERS'               = '1'
    'MSIINSTALLPERUSER'      = '0'
    'ADD_STARTMENU'          = '1'
    'ADD_DESKTOP'            = '1'
    'ARPPRODUCTICON'         = 'HyperDOS4.ico'
    'ARPCOMMENTS'            = '64-bit MS-DOS 4.10+ Workstation (18 eXoDOS VPCs + 32-var HyperSAT + Hyper-Focal CRT + Live Joypad + .ZPT)'
    'DefaultUIFont'          = 'DlgFont8'
    'ErrorDialog'            = 'ErrorDlg'
    'SecureCustomProperties' = 'ADD_STARTMENU;ADD_DESKTOP;INSTALLFOLDER;OLDPRODUCTS;NEWER_VERSION_FOUND;CLI_INSTALLFOLDER;PERUSER_DIR_SET;MSIINSTALLPERUSER'
    'InstallMode'            = 'Typical'
}
foreach ($k in $props.Keys) {
    Exec-Sql $db ('INSERT INTO `Property` (`Property`, `Value`) VALUES ({0}, {1})' -f (SqlStr $k), (SqlStr $props[$k]))
}
Exec-Sql $db 'INSERT INTO `Upgrade` (`UpgradeCode`, `VersionMin`, `VersionMax`, `Language`, `Attributes`, `Remove`, `ActionProperty`) VALUES (''{8D2E4F1A-7C91-4B52-9A63-5E1F82C4A910}'', ''0.0.0'', ''4.23.0'', NULL, 768, NULL, ''OLDPRODUCTS'')'
Exec-Sql $db 'INSERT INTO `LaunchCondition` (`Condition`,`Description`) VALUES (''VersionNT64 >= 603'',''HyperDOS4 requires 64-bit Windows.'')'
Exec-Sql $db 'INSERT INTO `LaunchCondition` (`Condition`,`Description`) VALUES (''NOT NEWER_VERSION_FOUND'',''A newer version of HyperDOS4 is already installed.'')'
Exec-Sql $db 'INSERT INTO `Upgrade` (`UpgradeCode`,`VersionMin`,`VersionMax`,`Language`,`Attributes`,`Remove`,`ActionProperty`) VALUES (''{8D2E4F1A-7C91-4B52-9A63-5E1F82C4A910}'',''4.23.0'',NULL,NULL,2,NULL,''NEWER_VERSION_FOUND'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`,`Type`,`Source`,`Target`) VALUES (''SaveCliInstallDir'',51,''CLI_INSTALLFOLDER'',''[INSTALLFOLDER]'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`,`Type`,`Source`,`Target`) VALUES (''SetPerUserInstallDir'',35,''INSTALLFOLDER'',''[LocalAppDataFolder]Programs\HyperDOS4'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`,`Type`,`Source`,`Target`) VALUES (''MarkPerUserDirSet'',51,''PERUSER_DIR_SET'',''1'')'

# Directory Table (defaults to C:\Program Files\HyperDOS 4+)
$dirs = @(
    @('TARGETDIR',            $null,                   'SourceDir'),
    @('ProgramFiles64Folder', 'TARGETDIR',             '.:PFiles64'),@('LocalAppDataFolder','TARGETDIR','.:LocalApp'),@('UserProgramsFolder','LocalAppDataFolder','Programs'),
    @('INSTALLFOLDER',        'ProgramFiles64Folder',  'HYPDOS4|HyperDOS 4+'),
    @('ProgramMenuFolder',    'TARGETDIR',             '.:Programs'),
    @('StartMenuSubFolder',   'ProgramMenuFolder',     'HYPDOS4|HyperDOS 4+'),
    @('DesktopFolder',        'TARGETDIR',             '.:Desktop')
)
foreach ($d in $dirs) {
    Exec-Sql $db ('INSERT INTO `Directory` (`Directory`, `Directory_Parent`, `DefaultDir`) VALUES ({0}, {1}, {2})' -f (SqlStr $d[0]), (SqlStr $d[1]), (SqlStr $d[2]))
}

# Feature Table
Exec-Sql $db 'INSERT INTO `Feature` (`Feature`, `Feature_Parent`, `Title`, `Description`, `Display`, `Level`, `Directory_`, `Attributes`) VALUES (''MainFeature'', NULL, ''HyperDOS 4+ Workstation (64-bit)'', ''64-bit HyperDOS 4.10+ Workstation, zpt_tool.exe, config, .zpt association, and Expert PDF Guide.'', 1, 1, ''INSTALLFOLDER'', 16)'

# Component Table (msidbComponentAttributes64bit = 256; +RegistryKeyPath = 4 -> 260)
$comps = @(
    @('CompHyperDosExe', '{1A110001-4B10-4D20-9C01-100000000001}', 'INSTALLFOLDER',      256, $null,              'FileHyperDosExe'),
    @('CompZptStudExe',  '{1A11000A-4B10-4D20-9C01-10000000000A}', 'INSTALLFOLDER',      256, $null,              'FileZptStudExe'),
    @('CompZptToolExe',  '{1A110002-4B10-4D20-9C01-100000000002}', 'INSTALLFOLDER',      256, $null,              'FileZptToolExe'),
    @('CompDefaultCfg',  '{1A110003-4B10-4D20-9C01-100000000003}', 'INSTALLFOLDER',      256, $null,              'FileDefaultCfg'),
    @('CompExpertPdf',   '{1A110004-4B10-4D20-9C01-100000000004}', 'INSTALLFOLDER',      256, $null,              'FileExpertPdf'),
    @('CompReadme',      '{1A110005-4B10-4D20-9C01-100000000005}', 'INSTALLFOLDER',      256, $null,              'FileReadme'),
    @('CompIcon',        '{1A110006-4B10-4D20-9C01-100000000006}', 'INSTALLFOLDER',      256, $null,              'FileIcon'),
    @('CompAppReg',      '{1A110007-4B10-4D20-9C01-100000000007}', 'INSTALLFOLDER',      260, $null,              'RegZptProgId'),
    @('CompStartMenu',   '{1A110008-4B10-4D20-9C01-100000000008}', 'StartMenuSubFolder', 260, 'ADD_STARTMENU=1',  'RegStartMenuFlag'),
    @('CompDesktop',     '{1A110009-4B10-4D20-9C01-100000000009}', 'DesktopFolder',      260, 'ADD_DESKTOP=1',    'RegDesktopFlag')
)
foreach ($c in $comps) {
    Exec-Sql $db ('INSERT INTO `Component` (`Component`, `ComponentId`, `Directory_`, `Attributes`, `Condition`, `KeyPath`) VALUES ({0}, {1}, {2}, {3}, {4}, {5})' -f (SqlStr $c[0]), (SqlStr $c[1]), (SqlStr $c[2]), $c[3], (SqlStr $c[4]), (SqlStr $c[5]))
    Exec-Sql $db ('INSERT INTO `FeatureComponents` (`Feature_`, `Component_`) VALUES (''MainFeature'', {0})' -f (SqlStr $c[0]))
}

# File & Media Tables
$seq = 1
foreach ($p in $payloadDefs) {
    $sz = (Get-Item $p.Src).Length
    Exec-Sql $db ('INSERT INTO `File` (`File`, `Component_`, `FileName`, `FileSize`, `Version`, `Language`, `Attributes`, `Sequence`) VALUES ({0}, {1}, {2}, {3}, NULL, NULL, {4}, {5})' -f (SqlStr $p.Id), (SqlStr $p.Comp), (SqlStr $p.Name), $sz, $p.Attr, $seq)
    $seq++
}
Exec-Sql $db ('INSERT INTO `Media` (`DiskId`, `LastSequence`, `DiskPrompt`, `Cabinet`, `VolumeLabel`, `Source`) VALUES (1, {0}, ''HyperDOS 4+ Workstation'', ''#HyperDOS4.cab'', NULL, NULL)' -f $payloadDefs.Count)

# Embed Cabinet & Icon Streams
$vCab = $db.OpenView('INSERT INTO `_Streams` (`Name`, `Data`) VALUES (''HyperDOS4.cab'', ?)')
$rCab = $wi.CreateRecord(1)
$rCab.SetStream(1, $cabPath)
$vCab.Execute($rCab)
$vCab.Close()

$vIco = $db.OpenView('INSERT INTO `Icon` (`Name`, `Data`) VALUES (''HyperDOS4.ico'', ?)')
$rIco = $wi.CreateRecord(1)
$rIco.SetStream(1, $icoPath)
$vIco.Execute($rIco)
$vIco.Close()

# Registry Entries
$regs = @(
    @('RegAppPathHyper',  2, 'SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\hyperdos4.exe', $null, '[INSTALLFOLDER]hyperdos4.exe', 'CompAppReg'),
    @('RegAppPathZptSt',  2, 'SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\zpt_studio.exe',$null, '[INSTALLFOLDER]zpt_studio.exe','CompAppReg'),
    @('RegAppPathZpt',    2, 'SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\zpt_tool.exe',  $null, '[INSTALLFOLDER]zpt_tool.exe',  'CompAppReg'),
    @('RegZptProgId',     0, 'HyperDOS4.ZptArchive',                    $null, 'HyperDOS4 .ZPT Retro Archive',        'CompAppReg'),
    @('RegZptDefIcon',    0, 'HyperDOS4.ZptArchive\DefaultIcon',        $null, '[INSTALLFOLDER]HyperDOS4.ico,0',      'CompAppReg'),
    @('RegZptOpenCmd',    0, 'HyperDOS4.ZptArchive\shell\open\command', $null, '"[INSTALLFOLDER]hyperdos4.exe" "%1"', 'CompAppReg'),
    @('RegZptStudVerb',   0, 'HyperDOS4.ZptArchive\shell\zptstudio',    $null, 'Inspect / Unpack with HyperDOS .ZPT Studio', 'CompAppReg'),
    @('RegZptStudCmd',    0, 'HyperDOS4.ZptArchive\shell\zptstudio\command', $null, '"[INSTALLFOLDER]zpt_studio.exe" "%1"', 'CompAppReg'),
    @('RegZptExt',        0, '.zpt',                                    $null, 'HyperDOS4.ZptArchive',                'CompAppReg'),
    @('RegZptMime',       0, '.zpt',                                    'Content Type', 'application/x-zpt-archive',    'CompAppReg'),
    @('RegStartMenuFlag', 1, 'Software\HyperDOS4\Install',              'StartMenuShortcut', '#1',                  'CompStartMenu'),
    @('RegDesktopFlag',   1, 'Software\HyperDOS4\Install',              'DesktopShortcut',   '#1',                  'CompDesktop')
)
foreach ($r in $regs) {
    Exec-Sql $db ('INSERT INTO `Registry` (`Registry`, `Root`, `Key`, `Name`, `Value`, `Component_`) VALUES ({0}, {1}, {2}, {3}, {4}, {5})' -f (SqlStr $r[0]), $r[1], (SqlStr $r[2]), (SqlStr $r[3]), (SqlStr $r[4]), (SqlStr $r[5]))
}

# CreateFolder & RemoveFile
Exec-Sql $db 'INSERT INTO `CreateFolder` (`Directory_`, `Component_`) VALUES (''StartMenuSubFolder'', ''CompStartMenu'')'
Exec-Sql $db 'INSERT INTO `RemoveFile` (`FileKey`, `Component_`, `FileName`, `DirProperty`, `InstallMode`) VALUES (''RemStartMenuFiles'', ''CompStartMenu'', ''*'', ''StartMenuSubFolder'', 2)'

# Shortcuts
$shortcuts = @(
    @('ScStartApp',    'StartMenuSubFolder', 'HYPDOS4|HyperDOS 4+',                      'CompStartMenu', '[#FileHyperDosExe]', $null, 'Launch HyperDOS 4.10+ Workstation (8086..Pentium III + 3dfx)', 'HyperDOS4.ico', 0, 'INSTALLFOLDER'),
    @('ScStartZptSt',  'StartMenuSubFolder', 'ZPTSTUD|HyperDOS .ZPT Studio',             'CompStartMenu', '[#FileZptStudExe]',  $null, 'Open HyperDOS .ZPT Studio GUI (Pack, Inspect, Verify & Unpack)', 'HyperDOS4.ico', 0, 'INSTALLFOLDER'),
    @('ScStartPdf',    'StartMenuSubFolder', 'EXPPDF|HyperDOS 4+ Expert Guide (PDF)',    'CompStartMenu', '[#FileExpertPdf]',   $null, 'Open the 8-page HyperDOS 4+ & .ZPT Retro Emulation Manual',   $null,           0, 'INSTALLFOLDER'),
    @('ScStartReadme', 'StartMenuSubFolder', 'README|Quick Start README',                'CompStartMenu', '[#FileReadme]',      $null, 'Open HyperDOS 4+ Workstation Quick Start notes',              $null,           0, 'INSTALLFOLDER'),
    @('ScDesktopApp',  'DesktopFolder',      'HYPDOS4|HyperDOS 4+',                      'CompDesktop',   '[#FileHyperDosExe]', $null, 'Launch HyperDOS 4.10+ Retro DOS Workstation',                 'HyperDOS4.ico', 0, 'INSTALLFOLDER'),
    @('ScDesktopZpt',  'DesktopFolder',      'ZPTSTUD|HyperDOS .ZPT Studio',             'CompDesktop',   '[#FileZptStudExe]',  $null, 'Open HyperDOS .ZPT Studio GUI (Pack & Unpack .zpt)',         'HyperDOS4.ico', 0, 'INSTALLFOLDER')
)
foreach ($s in $shortcuts) {
    Exec-Sql $db ('INSERT INTO `Shortcut` (`Shortcut`, `Directory_`, `Name`, `Component_`, `Target`, `Arguments`, `Description`, `Hotkey`, `Icon_`, `IconIndex`, `ShowCmd`, `WkDir`) VALUES ({0}, {1}, {2}, {3}, {4}, {5}, {6}, NULL, {7}, {8}, 1, {9})' -f (SqlStr $s[0]), (SqlStr $s[1]), (SqlStr $s[2]), (SqlStr $s[3]), (SqlStr $s[4]), (SqlStr $s[5]), (SqlStr $s[6]), (SqlStr $s[7]), $s[8], (SqlStr $s[9]))
}

# UI Tables
Exec-Sql $db 'INSERT INTO `TextStyle` (`TextStyle`, `FaceName`, `Size`, `Color`, `StyleBits`) VALUES (''DlgFont8'', ''Segoe UI'', 9, 0, 0)'
Exec-Sql $db 'INSERT INTO `TextStyle` (`TextStyle`, `FaceName`, `Size`, `Color`, `StyleBits`) VALUES (''DlgTitle'', ''Segoe UI'', 11, 0, 1)'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''ADD_STARTMENU'', ''1'')'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''ADD_DESKTOP'', ''1'')'

$uiTexts = @(
    @('bytes', 'bytes'), @('GB', 'GB'), @('KB', 'KB'), @('MB', 'MB'),
    @('NewFolder', 'New Folder'), @('SelAbsentLocal', 'Will not be installed'),
    @('SelLocalLocal', 'Will be installed on local hard drive')
)
foreach ($u in $uiTexts) {
    Exec-Sql $db ('INSERT INTO `UIText` (`Key`, `Text`) VALUES ({0}, {1})' -f (SqlStr $u[0]), (SqlStr $u[1]))
}

$actTexts = @(
    @('CostFinalize',       'Computing space requirements...', $null),
    @('InstallValidate',    'Validating installation...', $null),
    @('InstallFiles',       'Installing HyperDOS 4+ Workstation files...', 'File: [1], Directory: [9]'),
    @('CreateShortcuts',    'Creating Start Menu & Desktop shortcuts...', 'Shortcut: [1]'),
    @('WriteRegistryValues','Registering .zpt archive file association...', 'Key: [1]'),
    @('RemoveFiles',        'Removing HyperDOS 4+ Workstation files...', 'File: [1]'),
    @('RemoveShortcuts',    'Removing shortcuts...', 'Shortcut: [1]')
)
foreach ($a in $actTexts) {
    Exec-Sql $db ('INSERT INTO `ActionText` (`Action`, `Description`, `Template`) VALUES ({0}, {1}, {2})' -f (SqlStr $a[0]), (SqlStr $a[1]), (SqlStr $a[2]))
}
Exec-Sql $db 'INSERT INTO `Error` (`Error`, `Message`) VALUES (1707, ''Installation completed successfully.'')'

$dialogs = @(
    @('SetupDlg',       50, 50, 380, 260, 3, 'HyperDOS 4+ Workstation Setup (64-bit)', 'InstallFolderEdit', 'InstallBtn', 'CancelBtn'),
    @('BrowseDlg',      50, 50, 370, 250, 3, 'Change Installation Folder',            'PathEdit',          'OKBtn',      'CancelBtn'),
    @('MaintenanceDlg', 50, 50, 360, 180, 3, 'HyperDOS 4+ Workstation Maintenance',   'RepairBtn',         'RepairBtn',  'CancelBtn'),
    @('ProgressDlg',    50, 50, 360, 150, 1, 'Installing HyperDOS 4+ Workstation...', 'CancelBtn',         'CancelBtn',  'CancelBtn'),
    @('ExitDlg',        50, 50, 360, 160, 3, 'HyperDOS 4+ Setup Complete',            'FinishBtn',         'FinishBtn',  'FinishBtn'),
    @('UserExitDlg',    50, 50, 360, 140, 3, 'HyperDOS 4+ Setup Cancelled',           'FinishBtn',         'FinishBtn',  'FinishBtn'),
    @('FatalErrorDlg',  50, 50, 360, 140, 3, 'HyperDOS 4+ Setup Error',               'FinishBtn',         'FinishBtn',  'FinishBtn'),
    @('FilesInUse',50,50,370,230,19,'Files in Use','Retry','Retry','Exit'), @('ErrorDlg',       50, 10, 270, 105, 65543, 'Installer Information',             'O','O','C')
)
foreach ($dlg in $dialogs) {
    Exec-Sql $db ('INSERT INTO `Dialog` (`Dialog`, `HCentering`, `VCentering`, `Width`, `Height`, `Attributes`, `Title`, `Control_First`, `Control_Default`, `Control_Cancel`) VALUES ({0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9})' -f (SqlStr $dlg[0]), $dlg[1], $dlg[2], $dlg[3], $dlg[4], $dlg[5], (SqlStr $dlg[6]), (SqlStr $dlg[7]), (SqlStr $dlg[8]), (SqlStr $dlg[9]))
}

$controls = @(
    @('SetupDlg', 'TitleBanner',      'Text',       18,  14, 344, 22, 65539, $null,           '{\DlgTitle}HyperDOS 4+ Workstation Setup (x64)', $null, $null),
    @('SetupDlg', 'SubText',          'Text',       18,  38, 344, 34, 65539, $null,           'Installs hyperdos4.exe (8086..Pentium III + 3dfx + F11 + Joypad), zpt_studio.exe (.ZPT Pack/Unpack GUI), zpt_tool.exe, hyperdos4.cfg, .zpt association, and the 8-page Expert PDF Guide.', $null, $null),
    @('SetupDlg', 'FolderLbl',        'Text',       18,  80, 300, 14, 65539, $null,           '&Install Location (64-bit Program Files by default):', $null, $null),
    @('SetupDlg', 'InstallFolderEdit','PathEdit',   18,  96, 274, 18, 7,     'INSTALLFOLDER', $null, 'BrowseBtn', $null),
    @('SetupDlg', 'BrowseBtn',        'PushButton', 298, 95,  64, 19, 3,     $null,           '&Browse...', 'StartMenuChk', $null),
    @('SetupDlg', 'ShortcutsLbl',     'Text',       18, 126, 300, 14, 65539, $null,           'Shortcut Options:', $null, $null),
    @('SetupDlg', 'StartMenuChk',     'CheckBox',   22, 144, 320, 18, 3,     'ADD_STARTMENU', 'Add HyperDOS 4+ shortcuts to the &Start Menu', 'DesktopChk', $null),
    @('SetupDlg', 'DesktopChk',       'CheckBox',   22, 166, 320, 18, 3,     'ADD_DESKTOP',   'Create a HyperDOS 4+ shortcut on the &Desktop', 'InstallBtn', $null),
    @('SetupDlg', 'AppDataNote',      'Text',       18, 194, 344, 22, 65539, $null,           'Saves & config are isolated cleanly in %APPDATA%\HyperDOS4 so Program Files works without UAC prompts.', $null, $null),
    @('SetupDlg', 'BottomLine',       'Line',        0, 222, 380,  2, 3,     $null,           $null, $null, $null),
    @('SetupDlg', 'InstallBtn',       'PushButton', 230,232,  66, 18, 3,     $null,           '&Install', 'CancelBtn', $null),
    @('SetupDlg', 'CancelBtn',        'PushButton', 302,232,  60, 18, 3,     $null,           '&Cancel', 'InstallFolderEdit', $null),

    @('BrowseDlg', 'LookInLbl',  'Text',           16,  14,  54, 14, 65539, $null,            '&Look in:', $null, $null),
    @('BrowseDlg', 'DirCombo',   'DirectoryCombo', 72,  12, 240, 80, 458755,'_BrowseProperty', $null, 'UpBtn', $null),
    @('BrowseDlg', 'UpBtn',      'PushButton',    318,  12,  36, 18, 3,     $null,            'Up', 'DirList', $null),
    @('BrowseDlg', 'DirList',    'DirectoryList',  16,  38, 338,144, 7,     '_BrowseProperty', $null, 'PathEdit', $null),
    @('BrowseDlg', 'FolderLbl',  'Text',           16, 188,  56, 14, 65539, $null,            '&Folder name:', $null, $null),
    @('BrowseDlg', 'PathEdit',   'PathEdit',       74, 186, 280, 18, 3,     '_BrowseProperty', $null, 'OKBtn', $null),
    @('BrowseDlg', 'OKBtn',      'PushButton',    224, 220,  62, 18, 3,     $null,            'OK', 'CancelBtn', $null),
    @('BrowseDlg', 'CancelBtn',  'PushButton',    292, 220,  62, 18, 3,     $null,            'Cancel', 'DirCombo', $null),

    @('MaintenanceDlg', 'MaintTitle', 'Text',       18, 16, 324, 20, 65539, $null, '{\DlgTitle}Modify, Repair or Remove HyperDOS 4+', $null, $null),
    @('MaintenanceDlg', 'MaintDesc',  'Text',       18, 44, 324, 28, 65539, $null, 'HyperDOS 4+ Workstation is already installed on this computer. Choose Repair or Remove below.', $null, $null),
    @('MaintenanceDlg', 'RepairBtn',  'PushButton', 120,144, 72, 18, 3,     $null, '&Repair', 'RemoveBtn', $null),
    @('MaintenanceDlg', 'RemoveBtn',  'PushButton', 200,144, 72, 18, 3,     $null, 'R&emove', 'CancelBtn', $null),
    @('MaintenanceDlg', 'CancelBtn',  'PushButton', 280,144, 64, 18, 3,     $null, 'Cancel', 'RepairBtn', $null),

    @('ProgressDlg', 'ProgTitle',  'Text',        18, 16, 324, 20, 65539, $null, '{\DlgTitle}Installing HyperDOS 4+ Workstation...', $null, $null),
    @('ProgressDlg', 'StatusLbl',  'Text',        18, 46, 324, 16, 65539, $null, 'Preparing installation...', $null, $null),
    @('ProgressDlg', 'ProgBar',    'ProgressBar', 18, 70, 324, 16, 65537, $null, 'Progress done', $null, $null),
    @('ProgressDlg', 'CancelBtn',  'PushButton', 280,116,  64, 18, 3,     $null, 'Cancel', 'CancelBtn', $null),

    @('ExitDlg',       'DoneTitle',  'Text',       18, 18, 324, 22, 65539, $null, '{\DlgTitle}HyperDOS 4+ Workstation Setup Complete', $null, $null),
    @('ExitDlg',       'DoneText',   'Text',       18, 48, 324, 48, 65539, $null, 'HyperDOS 4+ Workstation, zpt_tool.exe, and the 8-page Expert PDF Guide have been installed cleanly. Click Finish to exit Setup.', $null, $null),
    @('ExitDlg',       'FinishBtn',  'PushButton',280,126,  64, 18, 3,     $null, '&Finish', 'FinishBtn', $null),
    @('UserExitDlg',   'UE_Text',    'Text',       18, 22, 324, 48, 65539, $null, 'HyperDOS 4+ Workstation Setup was cancelled before completion. No files were permanently modified.', $null, $null),
    @('UserExitDlg',   'FinishBtn',  'PushButton',280,104,  64, 18, 3,     $null, '&Finish', 'FinishBtn', $null),
    @('FatalErrorDlg', 'FE_Text',    'Text',       18, 22, 324, 48, 65539, $null, 'HyperDOS 4+ Workstation Setup ended prematurely because of an error.', $null, $null),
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
    @('ExitDlg',        'FinishBtn',  'EndDialog',         'Return',              '1', 1),
    @('UserExitDlg',    'FinishBtn',  'EndDialog',         'Exit',                '1', 1),
    @('FatalErrorDlg',  'FinishBtn',  'EndDialog',         'Exit',                '1', 1),
    @('FilesInUse','Retry','EndDialog','Retry','1',1),@('FilesInUse','Ignore','EndDialog','Ignore','1',1),@('FilesInUse','Exit','EndDialog','Exit','1',1), @('ErrorDlg','O','EndDialog','ErrorOk','1',1),@('ErrorDlg','Y','EndDialog','ErrorYes','1',1),@('ErrorDlg','N','EndDialog','ErrorNo','1',1),@('ErrorDlg','C','EndDialog','ErrorCancel','1',1),@('ErrorDlg','R','EndDialog','ErrorRetry','1',1),@('ErrorDlg','I','EndDialog','ErrorIgnore','1',1),@('ErrorDlg','A','EndDialog','ErrorAbort','1',1)
)
foreach ($ev in $events) {
    Exec-Sql $db ('INSERT INTO `ControlEvent` (`Dialog_`, `Control_`, `Event`, `Argument`, `Condition`, `Ordering`) VALUES ({0}, {1}, {2}, {3}, {4}, {5})' -f (SqlStr $ev[0]), (SqlStr $ev[1]), (SqlStr $ev[2]), (SqlStr $ev[3]), (SqlStr $ev[4]), $ev[5])
}
Exec-Sql $db 'INSERT INTO `EventMapping` (`Dialog_`, `Control_`, `Event`, `Attribute`) VALUES (''ProgressDlg'', ''StatusLbl'', ''ActionText'', ''Text'')'
Exec-Sql $db 'INSERT INTO `EventMapping` (`Dialog_`, `Control_`, `Event`, `Attribute`) VALUES (''ProgressDlg'', ''ProgBar'', ''SetProgress'', ''Progress'')'

$uiSeq = @(
    @('FindRelatedProducts',$null,100),@('LaunchConditions',$null,200),
    @('AppSearch',        $null,             300),
    @('CostInitialize',   $null,             800),
    @('FileCost',         $null,             900),
    @('CostFinalize',     $null,            1000),
    @('SetupDlg',         'NOT Installed',  1200),
    @('MaintenanceDlg',   'Installed',      1250),
    @('ProgressDlg',      $null,            1280),
    @('ExecuteAction',    $null,            1300),
    @('ExitDlg',          $null,             -1),
    @('UserExitDlg',      $null,             -2),
    @('FatalErrorDlg',    $null,             -3)
)
foreach ($q in $uiSeq) {
    Exec-Sql $db ('INSERT INTO `InstallUISequence` (`Action`, `Condition`, `Sequence`) VALUES ({0}, {1}, {2})' -f (SqlStr $q[0]), (SqlStr $q[1]), $q[2])
}

$execSeq = @(
    @('FindRelatedProducts',$null,100),@('LaunchConditions',$null,200),
    @('CostInitialize',      $null, 800),
    @('FileCost',            $null, 900),
    @('CostFinalize',        $null, 1000),
    @('InstallValidate',     $null, 1400),
    @('InstallInitialize',   $null, 1500),
    @('RemoveExistingProducts',$null, 1525),
    @('ProcessComponents',   $null, 1600),
    @('UnpublishFeatures',   $null, 1800),
    @('RemoveRegistryValues',$null, 2600),
    @('RemoveShortcuts',     $null, 3200),
    @('RemoveFiles',         $null, 3500),
    @('RemoveFolders',       $null, 3600),
    @('CreateFolders',       $null, 3700),
    @('InstallFiles',        $null, 4000),
    @('CreateShortcuts',     $null, 4500),
    @('WriteRegistryValues', $null, 5000),
    @('RegisterUser',        $null, 6000),
    @('RegisterProduct',     $null, 6100),
    @('PublishFeatures',     $null, 6300),
    @('PublishProduct',      $null, 6400),
    @('InstallFinalize',     $null, 6600)
)
foreach ($q in $execSeq) {
    Exec-Sql $db ('INSERT INTO `InstallExecuteSequence` (`Action`, `Condition`, `Sequence`) VALUES ({0}, {1}, {2})' -f (SqlStr $q[0]), (SqlStr $q[1]), $q[2])
}

$admExecSeq = @(
    @('CostInitialize',      $null,  800),
    @('FileCost',            $null,  900),
    @('CostFinalize',        $null, 1000),
    @('InstallValidate',     $null, 1400),
    @('InstallInitialize',   $null, 1500),
    @('InstallAdminPackage', $null, 3900),
    @('InstallFiles',        $null, 4000),
    @('InstallFinalize',     $null, 6600)
)
foreach ($q in $admExecSeq) {
    Exec-Sql $db ('INSERT INTO `AdminExecuteSequence` (`Action`, `Condition`, `Sequence`) VALUES ({0}, {1}, {2})' -f (SqlStr $q[0]), (SqlStr $q[1]), $q[2])
}

$db.Commit()
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($si) | Out-Null
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($db) | Out-Null
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($wi) | Out-Null
[GC]::Collect()
[GC]::WaitForPendingFinalizers()

Copy-Item -Force $msiLocal $msiRoot
$msiBytes = (Get-Item $msiRoot).Length
Write-Output ('MSI_BUILD_OK|path=' + $msiRoot + '|bytes=' + $msiBytes)
