param([switch]$AllowDynamicCrt)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$stage = Join-Path $root 'target\ptz_msi_stage'
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force -Path $stage | Out-Null

$icoPath = Join-Path $PSScriptRoot 'PTZ_Archiver.ico'
& (Join-Path $PSScriptRoot 'generate_ptz_icon.ps1') -OutPath $icoPath

$payloadDefs = @(
    @{ Id = 'FilePtzGuiExe'; Name = 'PTZ_GUI.EXE|ptz_gui.exe';       Src = (Join-Path $root 'target\release\ptz_gui.exe'); Comp = 'CompPtzGuiExe'; Attr = 512 },
    @{ Id = 'FilePtzCliExe'; Name = 'PTZ.EXE|ptz.exe';               Src = (Join-Path $root 'target\release\ptz.exe');     Comp = 'CompPtzCliExe'; Attr = 512 },
    @{ Id = 'FilePtzIco';    Name = 'PTZARCH.ICO|PTZ_Archiver.ico';  Src = $icoPath;                                       Comp = 'CompPtzIco';    Attr = 512 },
    @{ Id = 'FilePtzReadme'; Name = 'README.TXT|README_PTZ.txt';     Src = (Join-Path $PSScriptRoot 'README_PTZ.txt');     Comp = 'CompPtzReadme'; Attr = 512 }
)
foreach ($p in $payloadDefs) {
    if (-not (Test-Path $p.Src)) { throw ('Missing PTZ payload file: ' + $p.Src) }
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

$cabPath = Join-Path $stage 'PTZArchiver.cab'
$ddfPath = Join-Path $stage 'PTZArchiver.ddf'
$ddfLines = @(
    '.OPTION EXPLICIT',
    '.Set CabinetNameTemplate=PTZArchiver.cab',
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
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $cabPath)) { throw "makecab failed ($LASTEXITCODE)" }
} finally { Pop-Location }

$msiLocal = Join-Path $PSScriptRoot 'PTZ_Archiver_Setup_x64.msi'
$msiRoot  = Join-Path $root 'PTZ_Archiver_Setup_x64.msi'
if (Test-Path $msiLocal) { Remove-Item -Force $msiLocal }
if (Test-Path $msiRoot)  { Remove-Item -Force $msiRoot }

$wi = New-Object -ComObject WindowsInstaller.Installer
$db = $wi.OpenDatabase($msiLocal, 3)

function Exec-Sql([object]$database, [string]$sql) {
    try {
        $v = $database.OpenView($sql)
        $v.Execute()
        $v.Close()
    } catch {
        throw ('PTZ MSI SQL error on: ' + $sql + ' -> ' + $_)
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

$si = $db.SummaryInformation(20)
$si.Property(1)  = 1252
$si.Property(2)  = 'PTZ Archiver Installation Database'
$si.Property(3)  = 'PTZ Archiver 2.2 (64-bit)'
$si.Property(4)  = 'PTZ Archiver / stackC Project'
$si.Property(5)  = 'PTZ;PTZ2;Compression;Archiver;ZIP;x64;Installer'
$si.Property(6)  = '64-bit Solid PTZ2 File & Folder Compressor / Extractor with Native Windows Shell Integration'
$si.Property(7)  = 'x64;1033'
$si.Property(9)  = ('{' + [guid]::NewGuid().ToString().ToUpper() + '}')
$si.Property(14) = 200
$si.Property(15) = 10
$si.Property(18) = 'PTZ Archiver Native MSI Builder'
$si.Property(19) = 2
$si.Persist()

$props = [ordered]@{
    'ProductCode'            = '{7B24A910-5E1C-4F08-A312-908172635422}'
    'UpgradeCode'            = '{9E31B820-6F2D-4A19-B423-9081726354FF}'
    'ProductName'            = 'PTZ Archiver'
    'ProductVersion'         = '2.2.0'
    'Manufacturer'           = 'PTZ Archiver / stackC Project'
    'ProductLanguage'        = '1033'
    'ALLUSERS'               = '1'
    'MSIINSTALLPERUSER'      = '0'
    'ADD_STARTMENU'          = '1'
    'ADD_DESKTOP'            = '1'
    'ADD_EXPLORER'           = '1'
    'ADD_PATH'               = '1'
    'ARPPRODUCTICON'         = 'PTZ_Archiver.ico'
    'ARPCOMMENTS'            = '64-bit Solid PTZ2 Archiver (PTZ-LZ2, SA-IS BWT, 5-Model Context Mixing & SHA-256)'
    'DefaultUIFont'          = 'DlgFont8'
    'ErrorDialog'            = 'ErrorDlg'
    'SecureCustomProperties' = 'ADD_STARTMENU;ADD_DESKTOP;ADD_EXPLORER;ADD_PATH;INSTALLFOLDER;OLD_VERSION_FOUND;NEWER_VERSION_FOUND;CLI_INSTALLFOLDER;PERUSER_DIR_SET;MSIINSTALLPERUSER'
}
foreach ($k in $props.Keys) {
    Exec-Sql $db ('INSERT INTO `Property` (`Property`, `Value`) VALUES ({0}, {1})' -f (SqlStr $k), (SqlStr $props[$k]))
}
Exec-Sql $db 'INSERT INTO `Upgrade` (`UpgradeCode`, `VersionMin`, `VersionMax`, `Language`, `Attributes`, `Remove`, `ActionProperty`) VALUES (''{9E31B820-6F2D-4A19-B423-9081726354FF}'', ''0.0.0'', ''2.2.0'', NULL, 768, NULL, ''OLD_VERSION_FOUND'')'
Exec-Sql $db 'INSERT INTO `LaunchCondition` (`Condition`,`Description`) VALUES (''VersionNT64 >= 603'',''PTZ requires 64-bit Windows.'')'
Exec-Sql $db 'INSERT INTO `LaunchCondition` (`Condition`,`Description`) VALUES (''NOT NEWER_VERSION_FOUND'',''A newer version of PTZ is already installed.'')'
Exec-Sql $db 'INSERT INTO `Upgrade` (`UpgradeCode`,`VersionMin`,`VersionMax`,`Language`,`Attributes`,`Remove`,`ActionProperty`) VALUES (''{9E31B820-6F2D-4A19-B423-9081726354FF}'',''2.2.0'',NULL,NULL,2,NULL,''NEWER_VERSION_FOUND'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`,`Type`,`Source`,`Target`) VALUES (''SaveCliInstallDir'',51,''CLI_INSTALLFOLDER'',''[INSTALLFOLDER]'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`,`Type`,`Source`,`Target`) VALUES (''SetPerUserInstallDir'',35,''INSTALLFOLDER'',''[LocalAppDataFolder]Programs\PTZ'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`,`Type`,`Source`,`Target`) VALUES (''MarkPerUserDirSet'',51,''PERUSER_DIR_SET'',''1'')'

$dirs = @(
    @('TARGETDIR',            $null,                   'SourceDir'),
    @('ProgramFiles64Folder', 'TARGETDIR',             '.:PFiles64'),@('LocalAppDataFolder','TARGETDIR','.:LocalApp'),@('UserProgramsFolder','LocalAppDataFolder','Programs'),
    @('INSTALLFOLDER',        'ProgramFiles64Folder',  'PTZARCH|PTZ Archiver'),
    @('ProgramMenuFolder',    'TARGETDIR',             '.:Programs'),
    @('StartMenuSubFolder',   'ProgramMenuFolder',     'PTZARCH|PTZ Archiver'),
    @('DesktopFolder',        'TARGETDIR',             '.:Desktop'),
    @('SendToFolder',         'TARGETDIR',             '.:SendTo')
)
foreach ($d in $dirs) {
    Exec-Sql $db ('INSERT INTO `Directory` (`Directory`, `Directory_Parent`, `DefaultDir`) VALUES ({0}, {1}, {2})' -f (SqlStr $d[0]), (SqlStr $d[1]), (SqlStr $d[2]))
}

Exec-Sql $db 'INSERT INTO `Feature` (`Feature`, `Feature_Parent`, `Title`, `Description`, `Display`, `Level`, `Directory_`, `Attributes`) VALUES (''PtzMainFeature'', NULL, ''PTZ Archiver 2.2 (64-bit)'', ''64-bit PTZ Archiver GUI (ptz_gui.exe), ptz.exe CLI (with PZR1 32-way rANS & BC7), .ptz association, Send To, System PATH, and Explorer menus.'', 1, 1, ''INSTALLFOLDER'', 16)'

$comps = @(
    @('CompPtzGuiExe',   '{2B110001-5E1C-4F08-A312-200000000001}', 'INSTALLFOLDER',      256, $null,             'FilePtzGuiExe'),
    @('CompPtzCliExe',   '{2B110002-5E1C-4F08-A312-200000000002}', 'INSTALLFOLDER',      256, $null,             'FilePtzCliExe'),
    @('CompPtzIco',      '{2B110003-5E1C-4F08-A312-200000000003}', 'INSTALLFOLDER',      256, $null,             'FilePtzIco'),
    @('CompPtzReadme',   '{2B110004-5E1C-4F08-A312-200000000004}', 'INSTALLFOLDER',      256, $null,             'FilePtzReadme'),
    @('CompPtzAppPaths', '{2B110005-5E1C-4F08-A312-200000000005}', 'INSTALLFOLDER',      260, $null,             'RegPtzGuiPath'),
    @('CompExplorer',    '{2B110006-5E1C-4F08-A312-200000000006}', 'INSTALLFOLDER',      260, 'ADD_EXPLORER=1',  'RegPtzProgId'),
    @('CompStartMenu',   '{2B110007-5E1C-4F08-A312-200000000007}', 'StartMenuSubFolder', 260, 'ADD_STARTMENU=1', 'RegPtzStartFlag'),
    @('CompDesktop',     '{2B110008-5E1C-4F08-A312-200000000008}', 'DesktopFolder',      260, 'ADD_DESKTOP=1',   'RegPtzDeskFlag'),
    @('CompPtzPath',     '{2B110009-5E1C-4F08-A312-200000000009}', 'INSTALLFOLDER',      260, 'ADD_PATH=1',      'RegPtzPathFlag'),
    @('CompSendTo',      '{2B11000A-5E1C-4F08-A312-20000000000A}', 'SendToFolder',       260, 'ADD_EXPLORER=1',  'RegPtzSendToFlag')
)
foreach ($c in $comps) {
    Exec-Sql $db ('INSERT INTO `Component` (`Component`, `ComponentId`, `Directory_`, `Attributes`, `Condition`, `KeyPath`) VALUES ({0}, {1}, {2}, {3}, {4}, {5})' -f (SqlStr $c[0]), (SqlStr $c[1]), (SqlStr $c[2]), $c[3], (SqlStr $c[4]), (SqlStr $c[5]))
    Exec-Sql $db ('INSERT INTO `FeatureComponents` (`Feature_`, `Component_`) VALUES (''PtzMainFeature'', {0})' -f (SqlStr $c[0]))
}

$seq = 1
foreach ($p in $payloadDefs) {
    $sz = (Get-Item $p.Src).Length
    Exec-Sql $db ('INSERT INTO `File` (`File`, `Component_`, `FileName`, `FileSize`, `Version`, `Language`, `Attributes`, `Sequence`) VALUES ({0}, {1}, {2}, {3}, NULL, NULL, {4}, {5})' -f (SqlStr $p.Id), (SqlStr $p.Comp), (SqlStr $p.Name), $sz, $p.Attr, $seq)
    $seq++
}
Exec-Sql $db ('INSERT INTO `Media` (`DiskId`, `LastSequence`, `DiskPrompt`, `Cabinet`, `VolumeLabel`, `Source`) VALUES (1, {0}, ''PTZ Archiver'', ''#PTZArchiver.cab'', NULL, NULL)' -f $payloadDefs.Count)

$vCab = $db.OpenView('INSERT INTO `_Streams` (`Name`, `Data`) VALUES (''PTZArchiver.cab'', ?)')
$rCab = $wi.CreateRecord(1); $rCab.SetStream(1, $cabPath); $vCab.Execute($rCab); $vCab.Close()
$vIco = $db.OpenView('INSERT INTO `Icon` (`Name`, `Data`) VALUES (''PTZ_Archiver.ico'', ?)')
$rIco = $wi.CreateRecord(1); $rIco.SetStream(1, $icoPath); $vIco.Execute($rIco); $vIco.Close()

Exec-Sql $db 'INSERT INTO `Environment` (`Environment`, `Name`, `Value`, `Component_`) VALUES (''EnvPtzPath'', ''=*PATH'', ''[~];[INSTALLFOLDER]'', ''CompPtzPath'')'

$regs = @(
    @('RegPtzGuiPath',   2, 'SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\ptz_gui.exe', $null, '[INSTALLFOLDER]ptz_gui.exe', 'CompPtzAppPaths'),
    @('RegPtzCliPath',   2, 'SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\ptz.exe',     $null, '[INSTALLFOLDER]ptz.exe',     'CompPtzAppPaths'),

    # Native .ptz compressed file metadata + OpenWith + Applications registration
    @('RegPtzExt',       0, '.ptz',                                    $null,              'PTZArchiver.Archive',       'CompExplorer'),
    @('RegPtzMime',      0, '.ptz',                                    'Content Type',     'application/x-ptz-archive', 'CompExplorer'),
    @('RegPtzPerceived', 0, '.ptz',                                    'PerceivedType',    'compressed',                'CompExplorer'),
    @('RegPtzOpenWith',  0, '.ptz\OpenWithProgids',                    'PTZArchiver.Archive', '',                        'CompExplorer'),
    @('RegPtzAppName',   0, 'Applications\ptz_gui.exe',                'FriendlyAppName',  'PTZ Archiver',              'CompExplorer'),
    @('RegPtzAppSupp',   0, 'Applications\ptz_gui.exe\SupportedTypes', '.ptz',             '',                          'CompExplorer'),
    @('RegPtzAppOpen',   0, 'Applications\ptz_gui.exe\shell\open\command', $null,         '"[INSTALLFOLDER]ptz_gui.exe" "%1"', 'CompExplorer'),

    # ProgId + native Extract All... verb + cascading PTZ Archiver (.ptz) submenu
    @('RegPtzProgId',    0, 'PTZArchiver.Archive',                     $null,              'PTZ Compressed Archive',    'CompExplorer'),
    @('RegPtzFriendlyT', 0, 'PTZArchiver.Archive',                     'FriendlyTypeName', 'PTZ Compressed Archive',    'CompExplorer'),
    @('RegPtzInfoTip',   0, 'PTZArchiver.Archive',                     'InfoTip',          'prop:System.ItemTypeText;System.Size;System.DateModified', 'CompExplorer'),
    @('RegPtzIcon',      0, 'PTZArchiver.Archive\DefaultIcon',         $null,              '[INSTALLFOLDER]PTZ_Archiver.ico,0', 'CompExplorer'),
    @('RegPtzOpen',      0, 'PTZArchiver.Archive\shell\open\command',  $null,              '"[INSTALLFOLDER]ptz_gui.exe" "%1"', 'CompExplorer'),
    @('RegPtzExtAll',    0, 'PTZArchiver.Archive\shell\extract_all',   $null,              'Extract All...',            'CompExplorer'),
    @('RegPtzExtAllI',   0, 'PTZArchiver.Archive\shell\extract_all',   'Icon',             '[INSTALLFOLDER]PTZ_Archiver.ico,0', 'CompExplorer'),
    @('RegPtzExtAllC',   0, 'PTZArchiver.Archive\shell\extract_all\command', $null,       '"[INSTALLFOLDER]ptz_gui.exe" --extract-dialog "%1"', 'CompExplorer'),

    @('RegPtzArcMenu',   0, 'PTZArchiver.Archive\shell\ptzmenu',                 'MUIVerb',     'PTZ Archiver (.ptz)',              'CompExplorer'),
    @('RegPtzArcMenuI',  0, 'PTZArchiver.Archive\shell\ptzmenu',                 'Icon',        '[INSTALLFOLDER]PTZ_Archiver.ico,0', 'CompExplorer'),
    @('RegPtzArcMenuS',  0, 'PTZArchiver.Archive\shell\ptzmenu',                 'SubCommands', '',                                  'CompExplorer'),
    @('RegPtzArc01',     0, 'PTZArchiver.Archive\shell\ptzmenu\shell\01_here',   $null,         'Extract Here',                      'CompExplorer'),
    @('RegPtzArc01C',    0, 'PTZArchiver.Archive\shell\ptzmenu\shell\01_here\command', $null,   '"[INSTALLFOLDER]ptz_gui.exe" --quick-extract-here "%1"', 'CompExplorer'),
    @('RegPtzArc02',     0, 'PTZArchiver.Archive\shell\ptzmenu\shell\02_folder', $null,         'Extract to Archive Folder',         'CompExplorer'),
    @('RegPtzArc02C',    0, 'PTZArchiver.Archive\shell\ptzmenu\shell\02_folder\command', $null, '"[INSTALLFOLDER]ptz_gui.exe" --quick-extract-folder "%1"', 'CompExplorer'),
    @('RegPtzArc03',     0, 'PTZArchiver.Archive\shell\ptzmenu\shell\03_verify', $null,         'Verify SHA-256 Integrity',          'CompExplorer'),
    @('RegPtzArc03C',    0, 'PTZArchiver.Archive\shell\ptzmenu\shell\03_verify\command', $null, '"[INSTALLFOLDER]ptz_gui.exe" --verify "%1"', 'CompExplorer'),
    @('RegPtzArc04',     0, 'PTZArchiver.Archive\shell\ptzmenu\shell\04_open',   $null,         'Open in PTZ Archiver',              'CompExplorer'),
    @('RegPtzArc04C',    0, 'PTZArchiver.Archive\shell\ptzmenu\shell\04_open\command', $null,   '"[INSTALLFOLDER]ptz_gui.exe" "%1"', 'CompExplorer'),

    # Cascading context menu for any file (*)
    @('RegPtzFileMenu',  0, '*\shell\PTZArchiver',                      'MUIVerb',          'PTZ Archiver (.ptz)',              'CompExplorer'),
    @('RegPtzFileMenuI', 0, '*\shell\PTZArchiver',                      'Icon',             '[INSTALLFOLDER]PTZ_Archiver.ico,0', 'CompExplorer'),
    @('RegPtzFileMenuS', 0, '*\shell\PTZArchiver',                      'SubCommands',      '',                                  'CompExplorer'),
    @('RegPtzFileMenuM', 0, '*\shell\PTZArchiver',                      'MultiSelectModel', 'Player',                            'CompExplorer'),
    @('RegPtzFile01',    0, '*\shell\PTZArchiver\shell\01_fast',        $null,              'Compress to .ptz (Instant)',        'CompExplorer'),
    @('RegPtzFile01C',   0, '*\shell\PTZArchiver\shell\01_fast\command',$null,              '"[INSTALLFOLDER]ptz_gui.exe" --quick-compress --level fast "%1"', 'CompExplorer'),
    @('RegPtzFile02',    0, '*\shell\PTZArchiver\shell\02_max',         $null,              'Compress to .ptz (Max Ratio)',      'CompExplorer'),
    @('RegPtzFile02C',   0, '*\shell\PTZArchiver\shell\02_max\command', $null,              '"[INSTALLFOLDER]ptz_gui.exe" --quick-compress --level max "%1"', 'CompExplorer'),
    @('RegPtzFile03',    0, '*\shell\PTZArchiver\shell\03_stage',       $null,              'Compress with PTZ Archiver...',     'CompExplorer'),
    @('RegPtzFile03C',   0, '*\shell\PTZArchiver\shell\03_stage\command',$null,             '"[INSTALLFOLDER]ptz_gui.exe" --stage "%1"', 'CompExplorer'),

    # Cascading context menu for folders (Directory)
    @('RegPtzDirMenu',   0, 'Directory\shell\PTZArchiver',              'MUIVerb',          'PTZ Archiver (.ptz)',              'CompExplorer'),
    @('RegPtzDirMenuI',  0, 'Directory\shell\PTZArchiver',              'Icon',             '[INSTALLFOLDER]PTZ_Archiver.ico,0', 'CompExplorer'),
    @('RegPtzDirMenuS',  0, 'Directory\shell\PTZArchiver',              'SubCommands',      '',                                  'CompExplorer'),
    @('RegPtzDir01',     0, 'Directory\shell\PTZArchiver\shell\01_fast',$null,              'Compress Folder to .ptz (Instant)', 'CompExplorer'),
    @('RegPtzDir01C',    0, 'Directory\shell\PTZArchiver\shell\01_fast\command',$null,      '"[INSTALLFOLDER]ptz_gui.exe" --quick-compress --level fast "%1"', 'CompExplorer'),
    @('RegPtzDir02',     0, 'Directory\shell\PTZArchiver\shell\02_max', $null,              'Compress Folder to .ptz (Max Ratio)', 'CompExplorer'),
    @('RegPtzDir02C',    0, 'Directory\shell\PTZArchiver\shell\02_max\command',$null,       '"[INSTALLFOLDER]ptz_gui.exe" --quick-compress --level max "%1"', 'CompExplorer'),
    @('RegPtzDir03',     0, 'Directory\shell\PTZArchiver\shell\03_stage',$null,             'Compress Folder with PTZ Archiver...', 'CompExplorer'),
    @('RegPtzDir03C',    0, 'Directory\shell\PTZArchiver\shell\03_stage\command',$null,     '"[INSTALLFOLDER]ptz_gui.exe" --stage "%1"', 'CompExplorer'),

    # Folder Background context menu
    @('RegPtzBgMenu',    0, 'Directory\Background\shell\PTZArchiver',               'MUIVerb',     'PTZ Archiver (.ptz)',       'CompExplorer'),
    @('RegPtzBgMenuI',   0, 'Directory\Background\shell\PTZArchiver',               'Icon',        '[INSTALLFOLDER]PTZ_Archiver.ico,0', 'CompExplorer'),
    @('RegPtzBgMenuS',   0, 'Directory\Background\shell\PTZArchiver',               'SubCommands', '',                           'CompExplorer'),
    @('RegPtzBg01',      0, 'Directory\Background\shell\PTZArchiver\shell\01_here', $null,         'Compress Current Folder to .ptz', 'CompExplorer'),
    @('RegPtzBg01C',     0, 'Directory\Background\shell\PTZArchiver\shell\01_here\command',$null,  '"[INSTALLFOLDER]ptz_gui.exe" --quick-compress "%V"', 'CompExplorer'),
    @('RegPtzBg02',      0, 'Directory\Background\shell\PTZArchiver\shell\02_open', $null,         'Open PTZ Archiver',         'CompExplorer'),
    @('RegPtzBg02C',     0, 'Directory\Background\shell\PTZArchiver\shell\02_open\command',$null,  '"[INSTALLFOLDER]ptz_gui.exe" --workdir "%V"', 'CompExplorer'),

    @('RegPtzStartFlag', 1, 'Software\PTZArchiver\Install', 'StartMenuShortcut', '#1', 'CompStartMenu'),
    @('RegPtzDeskFlag',  1, 'Software\PTZArchiver\Install', 'DesktopShortcut',   '#1', 'CompDesktop'),
    @('RegPtzSendToFlag',1, 'Software\PTZArchiver\Install', 'SendToShortcut',    '#1', 'CompSendTo'),
    @('RegPtzPathFlag',  2, 'Software\PTZArchiver\Install', 'SystemPathAdded',   '#1', 'CompPtzPath')
)
foreach ($r in $regs) {
    Exec-Sql $db ('INSERT INTO `Registry` (`Registry`, `Root`, `Key`, `Name`, `Value`, `Component_`) VALUES ({0}, {1}, {2}, {3}, {4}, {5})' -f (SqlStr $r[0]), $r[1], (SqlStr $r[2]), (SqlStr $r[3]), (SqlStr $r[4]), (SqlStr $r[5]))
}

Exec-Sql $db 'INSERT INTO `CreateFolder` (`Directory_`, `Component_`) VALUES (''StartMenuSubFolder'', ''CompStartMenu'')'
Exec-Sql $db 'INSERT INTO `RemoveFile` (`FileKey`, `Component_`, `FileName`, `DirProperty`, `InstallMode`) VALUES (''RemPtzStart'', ''CompStartMenu'', ''*'', ''StartMenuSubFolder'', 2)'

$shortcuts = @(
    @('ScPtzStartApp',    'StartMenuSubFolder', 'PTZARCH|PTZ Archiver',            'CompStartMenu', '[#FilePtzGuiExe]', $null,      'Compress & extract .ptz archives (files and folders)', 'PTZ_Archiver.ico', 0, 'INSTALLFOLDER'),
    @('ScPtzStartReadme', 'StartMenuSubFolder', 'README|PTZ Quick Start',          'CompStartMenu', '[#FilePtzReadme]', $null,      'Open PTZ Archiver 2.2 CLI & GUI Quick Start Guide',    $null,              0, 'INSTALLFOLDER'),
    @('ScPtzDesktopApp',  'DesktopFolder',      'PTZARCH|PTZ Archiver',            'CompDesktop',   '[#FilePtzGuiExe]', $null,      'Compress & extract .ptz archives',                     'PTZ_Archiver.ico', 0, 'INSTALLFOLDER'),
    @('ScPtzSendTo',      'SendToFolder',       'CMPRPTZ|Compressed (.ptz) folder','CompSendTo',    '[#FilePtzGuiExe]', '--sendto', 'Compress selected files or folders into a .ptz archive','PTZ_Archiver.ico', 0, 'INSTALLFOLDER')
)
foreach ($s in $shortcuts) {
    Exec-Sql $db ('INSERT INTO `Shortcut` (`Shortcut`, `Directory_`, `Name`, `Component_`, `Target`, `Arguments`, `Description`, `Hotkey`, `Icon_`, `IconIndex`, `ShowCmd`, `WkDir`) VALUES ({0}, {1}, {2}, {3}, {4}, {5}, {6}, NULL, {7}, {8}, 1, {9})' -f (SqlStr $s[0]), (SqlStr $s[1]), (SqlStr $s[2]), (SqlStr $s[3]), (SqlStr $s[4]), (SqlStr $s[5]), (SqlStr $s[6]), (SqlStr $s[7]), $s[8], (SqlStr $s[9]))
}

Exec-Sql $db 'INSERT INTO `TextStyle` (`TextStyle`, `FaceName`, `Size`, `Color`, `StyleBits`) VALUES (''DlgFont8'', ''Segoe UI'', 9, 0, 0)'
Exec-Sql $db 'INSERT INTO `TextStyle` (`TextStyle`, `FaceName`, `Size`, `Color`, `StyleBits`) VALUES (''DlgTitle'', ''Segoe UI'', 11, 0, 1)'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''ADD_STARTMENU'', ''1'')'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''ADD_DESKTOP'', ''1'')'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''ADD_EXPLORER'', ''1'')'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''ADD_PATH'', ''1'')'

foreach ($u in @(@('bytes','bytes'),@('KB','KB'),@('MB','MB'),@('GB','GB'),@('NewFolder','New Folder'),@('SelAbsentLocal','Will not be installed'),@('SelLocalLocal','Will be installed'))) {
    Exec-Sql $db ('INSERT INTO `UIText` (`Key`, `Text`) VALUES ({0}, {1})' -f (SqlStr $u[0]), (SqlStr $u[1]))
}
foreach ($a in @(@('CostFinalize','Computing disk space...',$null),@('InstallValidate','Validating installation...',$null),@('InstallFiles','Installing PTZ Archiver files...','File: [1]'),@('CreateShortcuts','Creating shortcuts...','Shortcut: [1]'),@('WriteRegistryValues','Registering .ptz association & Explorer menus...','Key: [1]'),@('WriteEnvironmentStrings','Adding ptz.exe CLI to System PATH...','Variable: [1]'),@('RemoveFiles','Removing PTZ Archiver files...','File: [1]'))) {
    Exec-Sql $db ('INSERT INTO `ActionText` (`Action`, `Description`, `Template`) VALUES ({0}, {1}, {2})' -f (SqlStr $a[0]), (SqlStr $a[1]), (SqlStr $a[2]))
}
Exec-Sql $db 'INSERT INTO `Error` (`Error`, `Message`) VALUES (1707, ''Installation completed successfully.'')'

$dialogs = @(
    @('SetupDlg',       50, 50, 384, 292, 3, 'PTZ Archiver 2.2 Setup (64-bit)',      'InstallFolderEdit', 'InstallBtn', 'CancelBtn'),
    @('BrowseDlg',      50, 50, 370, 250, 3, 'Change Installation Folder',           'PathEdit',          'OKBtn',      'CancelBtn'),
    @('MaintenanceDlg', 50, 50, 360, 180, 3, 'PTZ Archiver Maintenance',             'RepairBtn',         'RepairBtn',  'CancelBtn'),
    @('ProgressDlg',    50, 50, 360, 150, 1, 'Installing PTZ Archiver...',           'CancelBtn',         'CancelBtn',  'CancelBtn'),
    @('ExitDlg',        50, 50, 360, 160, 3, 'PTZ Archiver Setup Complete',          'FinishBtn',         'FinishBtn',  'FinishBtn'),
    @('UserExitDlg',    50, 50, 360, 140, 3, 'PTZ Archiver Setup Cancelled',         'FinishBtn',         'FinishBtn',  'FinishBtn'),
    @('FatalErrorDlg',  50, 50, 360, 140, 3, 'PTZ Archiver Setup Error',             'FinishBtn',         'FinishBtn',  'FinishBtn'),
    @('FilesInUse',50,50,370,230,19,'Files in Use','Retry','Retry','Exit'), @('ErrorDlg',       50, 10, 270, 105, 65543, 'Installer Information',            'O','O','C')
)
foreach ($dlg in $dialogs) {
    Exec-Sql $db ('INSERT INTO `Dialog` (`Dialog`, `HCentering`, `VCentering`, `Width`, `Height`, `Attributes`, `Title`, `Control_First`, `Control_Default`, `Control_Cancel`) VALUES ({0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9})' -f (SqlStr $dlg[0]), $dlg[1], $dlg[2], $dlg[3], $dlg[4], $dlg[5], (SqlStr $dlg[6]), (SqlStr $dlg[7]), (SqlStr $dlg[8]), (SqlStr $dlg[9]))
}

$controls = @(
    @('SetupDlg', 'TitleBanner',       'Text',       18,  14, 348, 22, 65539, $null,           '{\DlgTitle}PTZ Archiver 2.2 Setup (x64)', $null, $null),
    @('SetupDlg', 'SubText',           'Text',       18,  38, 348, 32, 65539, $null,           'Installs PTZ Archiver (PTZ2 solid compression engine with PTZ-LZ2, SA-IS BWT, Context Mixing, Send To, and Explorer right-click integration).', $null, $null),
    @('SetupDlg', 'FolderLbl',         'Text',       18,  78, 300, 14, 65539, $null,           '&Install Location (64-bit Program Files by default):', $null, $null),
    @('SetupDlg', 'InstallFolderEdit', 'PathEdit',   18,  94, 278, 18, 7,     'INSTALLFOLDER', $null, 'BrowseBtn', $null),
    @('SetupDlg', 'BrowseBtn',         'PushButton', 302, 93,  64, 19, 3,     $null,           '&Browse...', 'StartMenuChk', $null),
    @('SetupDlg', 'OptionsLbl',        'Text',       18, 122, 300, 14, 65539, $null,           'Shortcuts && Windows Shell Integration:', $null, $null),
    @('SetupDlg', 'StartMenuChk',      'CheckBox',   22, 140, 340, 18, 3,     'ADD_STARTMENU', 'Add PTZ Archiver to the &Start Menu', 'DesktopChk', $null),
    @('SetupDlg', 'DesktopChk',        'CheckBox',   22, 162, 340, 18, 3,     'ADD_DESKTOP',   'Create a PTZ Archiver shortcut on the &Desktop', 'ExplorerChk', $null),
    @('SetupDlg', 'ExplorerChk',       'CheckBox',   22, 184, 340, 18, 3,     'ADD_EXPLORER',  'Associate .ptz files, Send To && cascading Explorer &menus', 'PathChk', $null),
    @('SetupDlg', 'PathChk',           'CheckBox',   22, 206, 340, 18, 3,     'ADD_PATH',      'Add ptz.exe CLI command to System &PATH', 'InstallBtn', $null),
    @('SetupDlg', 'BottomLine',        'Line',        0, 248, 384,  2, 3,     $null,           $null, $null, $null),
    @('SetupDlg', 'InstallBtn',        'PushButton', 234,260,  66, 18, 3,     $null,           '&Install', 'CancelBtn', $null),
    @('SetupDlg', 'CancelBtn',         'PushButton', 306,260,  60, 18, 3,     $null,           '&Cancel', 'InstallFolderEdit', $null),

    @('BrowseDlg', 'LookInLbl',  'Text',           16,  14,  54, 14, 65539, $null,            '&Look in:', $null, $null),
    @('BrowseDlg', 'DirCombo',   'DirectoryCombo', 72,  12, 240, 80, 458755,'_BrowseProperty', $null, 'UpBtn', $null),
    @('BrowseDlg', 'UpBtn',      'PushButton',    318,  12,  36, 18, 3,     $null,            'Up', 'DirList', $null),
    @('BrowseDlg', 'DirList',    'DirectoryList',  16,  38, 338,144, 7,     '_BrowseProperty', $null, 'PathEdit', $null),
    @('BrowseDlg', 'FolderLbl',  'Text',           16, 188,  56, 14, 65539, $null,            '&Folder name:', $null, $null),
    @('BrowseDlg', 'PathEdit',   'PathEdit',       74, 186, 280, 18, 3,     '_BrowseProperty', $null, 'OKBtn', $null),
    @('BrowseDlg', 'OKBtn',      'PushButton',    224, 220,  62, 18, 3,     $null,            'OK', 'CancelBtn', $null),
    @('BrowseDlg', 'CancelBtn',  'PushButton',    292, 220,  62, 18, 3,     $null,            'Cancel', 'DirCombo', $null),

    @('MaintenanceDlg', 'MaintTitle', 'Text',       18, 16, 324, 20, 65539, $null, '{\DlgTitle}Repair or Remove PTZ Archiver', $null, $null),
    @('MaintenanceDlg', 'MaintDesc',  'Text',       18, 44, 324, 28, 65539, $null, 'PTZ Archiver is already installed on this computer.', $null, $null),
    @('MaintenanceDlg', 'RepairBtn',  'PushButton', 120,144, 72, 18, 3,     $null, '&Repair', 'RemoveBtn', $null),
    @('MaintenanceDlg', 'RemoveBtn',  'PushButton', 200,144, 72, 18, 3,     $null, 'R&emove', 'CancelBtn', $null),
    @('MaintenanceDlg', 'CancelBtn',  'PushButton', 280,144, 64, 18, 3,     $null, 'Cancel', 'RepairBtn', $null),

    @('ProgressDlg', 'ProgTitle',  'Text',        18, 16, 324, 20, 65539, $null, '{\DlgTitle}Installing PTZ Archiver...', $null, $null),
    @('ProgressDlg', 'StatusLbl',  'Text',        18, 46, 324, 16, 65539, $null, 'Preparing...', $null, $null),
    @('ProgressDlg', 'ProgBar',    'ProgressBar', 18, 70, 324, 16, 65537, $null, 'Progress done', $null, $null),
    @('ProgressDlg', 'CancelBtn',  'PushButton', 280,116,  64, 18, 3,     $null, 'Cancel', 'CancelBtn', $null),

    @('ExitDlg',       'DoneTitle',  'Text',       18, 18, 324, 22, 65539, $null, '{\DlgTitle}PTZ Archiver Setup Complete', $null, $null),
    @('ExitDlg',       'DoneText',   'Text',       18, 48, 324, 48, 65539, $null, 'PTZ Archiver 2.2 (ptz_gui.exe && ptz.exe) has been installed cleanly. Click Finish to exit.', $null, $null),
    @('ExitDlg',       'FinishBtn',  'PushButton',280,126,  64, 18, 3,     $null, '&Finish', 'FinishBtn', $null),
    @('UserExitDlg',   'UE_Text',    'Text',       18, 22, 324, 48, 65539, $null, 'PTZ Archiver Setup was cancelled.', $null, $null),
    @('UserExitDlg',   'FinishBtn',  'PushButton',280,104,  64, 18, 3,     $null, '&Finish', 'FinishBtn', $null),
    @('FatalErrorDlg', 'FE_Text',    'Text',       18, 22, 324, 48, 65539, $null, 'PTZ Archiver Setup ended prematurely because of an error.', $null, $null),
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

foreach ($q in @(@('FindRelatedProducts',$null,100),@('LaunchConditions',$null,200),@('AppSearch',$null,300),@('SaveCliInstallDir','INSTALLFOLDER',750),@('CostInitialize',$null,800),@('FileCost',$null,900),@('CostFinalize',$null,1000),@('SetPerUserInstallDir','NOT Installed AND NOT ALLUSERS=1 AND NOT CLI_INSTALLFOLDER AND NOT PERUSER_DIR_SET',1050),@('MarkPerUserDirSet','NOT Installed AND NOT ALLUSERS=1 AND NOT PERUSER_DIR_SET',1051),@('SetupDlg','NOT Installed',1200),@('MaintenanceDlg','Installed',1250),@('ProgressDlg',$null,1280),@('ExecuteAction',$null,1300),@('ExitDlg',$null,-1),@('UserExitDlg',$null,-2),@('FatalErrorDlg',$null,-3))) {
    Exec-Sql $db ('INSERT INTO `InstallUISequence` (`Action`, `Condition`, `Sequence`) VALUES ({0}, {1}, {2})' -f (SqlStr $q[0]), (SqlStr $q[1]), $q[2])
}
foreach ($q in @(@('FindRelatedProducts',$null,100),@('LaunchConditions',$null,200),@('SaveCliInstallDir','INSTALLFOLDER',750),@('CostInitialize',$null,800),@('FileCost',$null,900),@('CostFinalize',$null,1000),@('SetPerUserInstallDir','NOT Installed AND NOT ALLUSERS=1 AND NOT CLI_INSTALLFOLDER AND NOT PERUSER_DIR_SET',1050),@('MarkPerUserDirSet','NOT Installed AND NOT ALLUSERS=1 AND NOT PERUSER_DIR_SET',1051),@('InstallValidate',$null,1400),@('InstallInitialize',$null,1500),@('RemoveExistingProducts',$null,1525),@('ProcessComponents',$null,1600),@('UnpublishFeatures',$null,1800),@('RemoveRegistryValues',$null,2600),@('RemoveShortcuts',$null,3200),@('RemoveEnvironmentStrings',$null,3300),@('RemoveFiles',$null,3500),@('RemoveFolders',$null,3600),@('CreateFolders',$null,3700),@('InstallFiles',$null,4000),@('CreateShortcuts',$null,4500),@('WriteRegistryValues',$null,5000),@('WriteEnvironmentStrings',$null,5200),@('RegisterUser',$null,6000),@('RegisterProduct',$null,6100),@('PublishFeatures',$null,6300),@('PublishProduct',$null,6400),@('InstallFinalize',$null,6600))) {
    Exec-Sql $db ('INSERT INTO `InstallExecuteSequence` (`Action`, `Condition`, `Sequence`) VALUES ({0}, {1}, {2})' -f (SqlStr $q[0]), (SqlStr $q[1]), $q[2])
}
foreach ($q in @(@('SaveCliInstallDir','INSTALLFOLDER',750),@('CostInitialize',$null,800),@('FileCost',$null,900),@('CostFinalize',$null,1000),@('SetPerUserInstallDir','NOT Installed AND NOT ALLUSERS=1 AND NOT CLI_INSTALLFOLDER AND NOT PERUSER_DIR_SET',1050),@('MarkPerUserDirSet','NOT Installed AND NOT ALLUSERS=1 AND NOT PERUSER_DIR_SET',1051),@('InstallValidate',$null,1400),@('InstallInitialize',$null,1500),@('InstallAdminPackage',$null,3900),@('InstallFiles',$null,4000),@('InstallFinalize',$null,6600))) {
    Exec-Sql $db ('INSERT INTO `AdminExecuteSequence` (`Action`, `Condition`, `Sequence`) VALUES ({0}, {1}, {2})' -f (SqlStr $q[0]), (SqlStr $q[1]), $q[2])
}

$db.Commit()
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($si) | Out-Null
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($db) | Out-Null
[System.Runtime.InteropServices.Marshal]::ReleaseComObject($wi) | Out-Null
[GC]::Collect()
[GC]::WaitForPendingFinalizers()

Copy-Item -Force $msiLocal $msiRoot
Write-Output ('PTZ_MSI_BUILD_OK|path=' + $msiRoot + '|bytes=' + (Get-Item $msiRoot).Length)
