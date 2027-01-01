param([switch]$AllowDynamicCrt)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$stage = Join-Path $root 'target\nx_msi_stage'
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force -Path $stage | Out-Null

$icoPath = Join-Path $PSScriptRoot 'NeuralXRay.ico'
& (Join-Path $PSScriptRoot 'generate_nx_icon.ps1') -OutPath $icoPath

$exeSrc    = Join-Path $root 'target\release\neural_xray.exe'
$readmeSrc = Join-Path $PSScriptRoot 'README_NEURAL_XRAY.txt'
$htmlSrc   = Join-Path $root 'Neural_XRay_Model_Auditor.html'
$leanSrc   = Join-Path $root 'proofs\Neural_XRay_Monitor_Proof.lean'

$payloadDefs = @(
    @{ Id = 'FileNxExe';    Name = 'NXRAY.EXE|neural_xray.exe';                 Src = $exeSrc;    Comp = 'CompNxExe';    Attr = 512 },
    @{ Id = 'FileNxIco';    Name = 'NXRAY.ICO|NeuralXRay.ico';                  Src = $icoPath;   Comp = 'CompNxIco';    Attr = 512 },
    @{ Id = 'FileNxReadme'; Name = 'README.TXT|README_NEURAL_XRAY.txt';         Src = $readmeSrc; Comp = 'CompNxReadme'; Attr = 512 },
    @{ Id = 'FileNxHtml';   Name = 'NXAUD.HTM|Neural_XRay_Model_Auditor.html';  Src = $htmlSrc;   Comp = 'CompNxHtml';   Attr = 512 },
    @{ Id = 'FileNxLean';   Name = 'NXPRF.LEA|Neural_XRay_Monitor_Proof.lean';  Src = $leanSrc;   Comp = 'CompNxLean';   Attr = 512 }
)
foreach ($p in $payloadDefs) {
    if (-not (Test-Path $p.Src)) { throw ('Missing Neural X-Ray payload file: ' + $p.Src) }
}

# Verify PE imports of neural_xray.exe (must be static-CRT standalone unless -AllowDynamicCrt)
$peBytes = [IO.File]::ReadAllBytes($exeSrc)
$peOff = [BitConverter]::ToInt32($peBytes, 0x3C)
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
Write-Output ('NX_PE_IMPORTS=' + ($peDlls -join ','))
if (-not $AllowDynamicCrt) {
    $dynCrt = $peDlls | Where-Object { $_ -match '^(?i)(VCRUNTIME140|MSVCP140|api-ms-win-crt-)' }
    if ($dynCrt) { throw ('neural_xray.exe imports dynamic CRT (' + ($dynCrt -join ', ') + '); rebuild with -C target-feature=+crt-static') }
}

$cabPath = Join-Path $stage 'NeuralXRay.cab'
$ddfPath = Join-Path $stage 'NeuralXRay.ddf'
$ddfLines = @(
    '.OPTION EXPLICIT',
    '.Set CabinetNameTemplate=NeuralXRay.cab',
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

$msiStage = Join-Path $stage 'neural_xray.msi'
$msiLocal = Join-Path $PSScriptRoot 'neural_xray.msi'
$msiRoot  = Join-Path $root 'neural_xray.msi'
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
    'CREATE TABLE `AdminExecuteSequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)'
)
foreach ($stmt in $ddl) { Exec-Sql $db $stmt }

$si = $db.SummaryInformation(20)
$si.Property(1)  = 1252
$si.Property(2)  = 'Neural X-Ray Workshop Suite Installation Database'
$si.Property(3)  = 'Neural X-Ray Workshop Suite v1.0.0 â€” GGUF Auditor, 5-Tab HTML5 Workbench & Lean 4.37.1 Proof'
$si.Property(4)  = 'stackC / Neural X-Ray Project'
$si.Property(5)  = 'Neural;XRay;GGUF;Interpretability;Lean4;HyperSAT;MUS;ModelAuditor;Offline;x64'
$si.Property(6)  = 'Standalone offline Neural X-Ray Workshop Suite: zero-dependency GGUF auditor/differ CLI, interactive 5-tab HTML5 workbench, and 31-theorem Lean 4.37.1 proof.'
$si.Property(7)  = 'x64;1033'
$si.Property(9)  = ('{' + [guid]::NewGuid().ToString().ToUpper() + '}')
$si.Property(14) = 500
$si.Property(15) = 10
$si.Property(18) = 'Neural X-Ray Native MSI Builder'
$si.Property(19) = 2
$si.Persist()

$upgradeGuid = '{D51E82B9-4A73-4C61-9B40-63F7A2E91044}'
$props = [ordered]@{
    'ProductCode'            = ('{' + [guid]::NewGuid().ToString().ToUpper() + '}')
    'UpgradeCode'            = $upgradeGuid
    'ProductName'            = 'Neural X-Ray Workshop Suite'
    'ProductVersion'         = '1.0.0'
    'Manufacturer'           = 'stackC / Neural X-Ray Project'
    'ProductLanguage'        = '1033'
    'REINSTALLMODE'          = 'amus'
    'ALLUSERS'               = '2'; 'MSIINSTALLPERUSER'='1'
    'ADD_STARTMENU'          = '1'
    'ADD_DESKTOP'            = '1'
    'ADD_PATH'               = '1'
    'ARPPRODUCTICON'         = 'NeuralXRay.ico'
    'ARPCOMMENTS'            = 'Offline Neural X-Ray Workshop Suite: GGUF model auditor CLI, 5-tab HTML5 workbench, and 31-theorem Lean 4.37.1 proof.'
    'DefaultUIFont'          = 'DlgFont8'
    'ErrorDialog'            = 'ErrorDlg'
    'SecureCustomProperties' = 'ADD_STARTMENU;ADD_DESKTOP;ADD_PATH;INSTALLFOLDER;MSIINSTALLPERUSER;OLD_VERSION_FOUND;NEWER_VERSION_FOUND;CLI_INSTALLFOLDER;PERUSER_DIR_SET'
}
foreach ($k in $props.Keys) {
    Exec-Sql $db ('INSERT INTO `Property` (`Property`, `Value`) VALUES ({0}, {1})' -f (SqlStr $k), (SqlStr $props[$k]))
}

Exec-Sql $db 'INSERT INTO `LaunchCondition` (`Condition`, `Description`) VALUES (''VersionNT64 >= 603'', ''Neural X-Ray Workshop Suite requires 64-bit Windows 8.1, 10, or 11.'')'

$dirs = @(
    @('TARGETDIR',            $null,                  'SourceDir'),
    @('ProgramFiles64Folder', 'TARGETDIR',            '.:PFiles64'),@('LocalAppDataFolder','TARGETDIR','.:LocalApp'),@('UserProgramsFolder','LocalAppDataFolder','Programs'),
    @('INSTALLFOLDER',        'ProgramFiles64Folder', 'NXRAY|NeuralXRay'),
    @('ProgramMenuFolder',    'TARGETDIR',            '.:Programs'),
    @('StartMenuSubFolder',   'ProgramMenuFolder',    'NXRAY|Neural X-Ray Workshop'),
    @('DesktopFolder',        'TARGETDIR',            '.:Desktop')
)
foreach ($d in $dirs) {
    Exec-Sql $db ('INSERT INTO `Directory` (`Directory`, `Directory_Parent`, `DefaultDir`) VALUES ({0}, {1}, {2})' -f (SqlStr $d[0]), (SqlStr $d[1]), (SqlStr $d[2]))
}

Exec-Sql $db 'INSERT INTO `Feature` (`Feature`, `Feature_Parent`, `Title`, `Description`, `Display`, `Level`, `Directory_`, `Attributes`) VALUES (''NxMain'', NULL, ''Neural X-Ray Workshop Suite v1.0.0 (64-bit)'', ''Installs neural_xray.exe CLI, offline 5-tab HTML5 workbench, Lean 4.37.1 proof, shortcuts, and PATH.'', 1, 1, ''INSTALLFOLDER'', 16)'

$comps = @(
    @('CompNxExe',         '{D51E0001-4A73-4C61-9B40-63F7A2E91001}', 'INSTALLFOLDER',      256, $null,                           'FileNxExe'),
    @('CompNxIco',         '{D51E0002-4A73-4C61-9B40-63F7A2E91002}', 'INSTALLFOLDER',      256, $null,                           'FileNxIco'),
    @('CompNxReadme',      '{D51E0003-4A73-4C61-9B40-63F7A2E91003}', 'INSTALLFOLDER',      256, $null,                           'FileNxReadme'),
    @('CompNxHtml',        '{D51E0004-4A73-4C61-9B40-63F7A2E91004}', 'INSTALLFOLDER',      256, $null,                           'FileNxHtml'),
    @('CompNxLean',        '{D51E0005-4A73-4C61-9B40-63F7A2E91005}', 'INSTALLFOLDER',      256, $null,                           'FileNxLean'),
    @('CompNxAppPaths',    '{D51E0006-4A73-4C61-9B40-63F7A2E91006}', 'INSTALLFOLDER',      260, $null,                           'RegNxAppPath'),
    @('CompNxStart',       '{D51E0007-4A73-4C61-9B40-63F7A2E91007}', 'StartMenuSubFolder', 260, 'ADD_STARTMENU=1',               'RegNxStartFlag'),
    @('CompNxDesktop',     '{D51E0008-4A73-4C61-9B40-63F7A2E91008}', 'DesktopFolder',      260, 'ADD_DESKTOP=1',                 'RegNxDesktopFlag'),
    @('CompNxPathMachine', '{D51E0009-4A73-4C61-9B40-63F7A2E91009}', 'INSTALLFOLDER',      260, 'ADD_PATH=1 AND ALLUSERS=1',     'RegNxPathFlagMachine'),
    @('CompNxPathUser',    '{D51E0010-4A73-4C61-9B40-63F7A2E91010}', 'INSTALLFOLDER',      260, 'ADD_PATH=1 AND NOT ALLUSERS=1', 'RegNxPathFlagUser')
)
foreach ($c in $comps) {
    Exec-Sql $db ('INSERT INTO `Component` (`Component`, `ComponentId`, `Directory_`, `Attributes`, `Condition`, `KeyPath`) VALUES ({0}, {1}, {2}, {3}, {4}, {5})' -f (SqlStr $c[0]), (SqlStr $c[1]), (SqlStr $c[2]), $c[3], (SqlStr $c[4]), (SqlStr $c[5]))
    Exec-Sql $db ('INSERT INTO `FeatureComponents` (`Feature_`, `Component_`) VALUES (''NxMain'', {0})' -f (SqlStr $c[0]))
}

$seq = 1
foreach ($p in $payloadDefs) {
    $sz = (Get-Item $p.Src).Length
    $fv = $wi.FileVersion($p.Src)
    if ([string]::IsNullOrWhiteSpace($fv)) { $fv = $null }
    Exec-Sql $db ('INSERT INTO `File` (`File`, `Component_`, `FileName`, `FileSize`, `Version`, `Language`, `Attributes`, `Sequence`) VALUES ({0}, {1}, {2}, {3}, {4}, NULL, {5}, {6})' -f (SqlStr $p.Id), (SqlStr $p.Comp), (SqlStr $p.Name), $sz, (SqlStr $fv), $p.Attr, $seq)
    $seq++
}
Exec-Sql $db ('INSERT INTO `Media` (`DiskId`, `LastSequence`, `DiskPrompt`, `Cabinet`, `VolumeLabel`, `Source`) VALUES (1, {0}, ''Neural X-Ray'', ''#NeuralXRay.cab'', NULL, NULL)' -f $payloadDefs.Count)

$vCab = $db.OpenView('INSERT INTO `_Streams` (`Name`, `Data`) VALUES (''NeuralXRay.cab'', ?)')
$rCab = $wi.CreateRecord(1); $rCab.SetStream(1, $cabPath); $vCab.Execute($rCab); $vCab.Close()
$vIco = $db.OpenView('INSERT INTO `Icon` (`Name`, `Data`) VALUES (''NeuralXRay.ico'', ?)')
$rIco = $wi.CreateRecord(1); $rIco.SetStream(1, $icoPath); $vIco.Execute($rIco); $vIco.Close()

Exec-Sql $db 'INSERT INTO `Environment` (`Environment`, `Name`, `Value`, `Component_`) VALUES (''EnvNxPathMachine'', ''=*PATH'', ''[~];[INSTALLFOLDER]'', ''CompNxPathMachine'')'
Exec-Sql $db 'INSERT INTO `Environment` (`Environment`, `Name`, `Value`, `Component_`) VALUES (''EnvNxPathUser'', ''=PATH'', ''[~];[INSTALLFOLDER]'', ''CompNxPathUser'')'

$regs = @(
    @('RegNxAppPath',         -1, 'SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\neural_xray.exe', $null, '[INSTALLFOLDER]neural_xray.exe', 'CompNxAppPaths'),
    @('RegNxStartFlag',       -1, 'Software\NeuralXRay\Install', 'StartMenuShortcut', '#1', 'CompNxStart'),
    @('RegNxDesktopFlag',     -1, 'Software\NeuralXRay\Install', 'DesktopShortcut',   '#1', 'CompNxDesktop'),
    @('RegNxPathFlagMachine',  2, 'Software\NeuralXRay\Install', 'SystemPathAdded',   '#1', 'CompNxPathMachine'),
    @('RegNxPathFlagUser',     1, 'Software\NeuralXRay\Install', 'UserPathAdded',     '#1', 'CompNxPathUser')
)
foreach ($r in $regs) {
    Exec-Sql $db ('INSERT INTO `Registry` (`Registry`, `Root`, `Key`, `Name`, `Value`, `Component_`) VALUES ({0}, {1}, {2}, {3}, {4}, {5})' -f (SqlStr $r[0]), $r[1], (SqlStr $r[2]), (SqlStr $r[3]), (SqlStr $r[4]), (SqlStr $r[5]))
}

Exec-Sql $db 'INSERT INTO `CreateFolder` (`Directory_`, `Component_`) VALUES (''StartMenuSubFolder'', ''CompNxStart'')'
Exec-Sql $db 'INSERT INTO `RemoveFile` (`FileKey`, `Component_`, `FileName`, `DirProperty`, `InstallMode`) VALUES (''RemNxStart'', ''CompNxStart'', ''*'', ''StartMenuSubFolder'', 2)'

$shortcuts = @(
    @('ScNxHtml',    'StartMenuSubFolder', 'WORK|Launch Neural X-Ray Workshop',        'CompNxStart',   '[#FileNxHtml]',   $null,                                                'Open interactive 5-tab Neural X-Ray HTML5 workbench',  'NeuralXRay.ico', 0, 'INSTALLFOLDER'),
    @('ScNxDemo',    'StartMenuSubFolder', 'DEMO|Run Demo Model Audit',                'CompNxStart',   '[#FileNxExe]',    'demo-audit --pause',                                 'Run synthetic model audit with neural_xray CLI',       'NeuralXRay.ico', 0, 'INSTALLFOLDER'),
    @('ScNxTrace',   'StartMenuSubFolder', 'TRACE|Trace Activation X-Ray',             'CompNxStart',   '[#FileNxExe]',    'trace-activations --steps=16 --inject-anomaly=9 --pause', 'Run activation trajectory X-ray monitor',          'NeuralXRay.ico', 0, 'INSTALLFOLDER'),
    @('ScNxCons',    'StartMenuSubFolder', 'CONS|Check Belief Consistency (MUS)',      'CompNxStart',   '[#FileNxExe]',    'check-consistency --contradiction --pause',          'Run HyperSAT belief-consistency MUS check',            'NeuralXRay.ico', 0, 'INSTALLFOLDER'),
    @('ScNxLean',    'StartMenuSubFolder', 'LEAN|Lean 4.37.1 Proof',                   'CompNxStart',   '[#FileNxLean]',   $null,                                                'Open 31-theorem Neural_XRay_Monitor_Proof.lean',       $null,            0, 'INSTALLFOLDER'),
    @('ScNxReadme',  'StartMenuSubFolder', 'README|Workshop Guide',                    'CompNxStart',   '[#FileNxReadme]', $null,                                                'Open Neural X-Ray Workshop Suite User Guide',          $null,            0, 'INSTALLFOLDER'),
    @('ScNxDesktop', 'DesktopFolder',      'NXRAY|Neural X-Ray Workshop',              'CompNxDesktop', '[#FileNxHtml]',   $null,                                                'Open interactive 5-tab Neural X-Ray HTML5 workbench',  'NeuralXRay.ico', 0, 'INSTALLFOLDER')
)
foreach ($s in $shortcuts) {
    Exec-Sql $db ('INSERT INTO `Shortcut` (`Shortcut`, `Directory_`, `Name`, `Component_`, `Target`, `Arguments`, `Description`, `Hotkey`, `Icon_`, `IconIndex`, `ShowCmd`, `WkDir`) VALUES ({0}, {1}, {2}, {3}, {4}, {5}, {6}, NULL, {7}, {8}, 1, {9})' -f (SqlStr $s[0]), (SqlStr $s[1]), (SqlStr $s[2]), (SqlStr $s[3]), (SqlStr $s[4]), (SqlStr $s[5]), (SqlStr $s[6]), (SqlStr $s[7]), $s[8], (SqlStr $s[9]))
}

Exec-Sql $db ('INSERT INTO `Upgrade` (`UpgradeCode`, `VersionMin`, `VersionMax`, `Language`, `Attributes`, `Remove`, `ActionProperty`) VALUES ({0}, ''0.0.0'', ''1.0.0'', NULL, 768, NULL, ''OLD_VERSION_FOUND'')' -f (SqlStr $upgradeGuid))
Exec-Sql $db 'INSERT INTO `LaunchCondition` (`Condition`,`Description`) VALUES (''NOT NEWER_VERSION_FOUND'',''A newer version of NeuralXRay is already installed.'')'
Exec-Sql $db 'INSERT INTO `Upgrade` (`UpgradeCode`,`VersionMin`,`VersionMax`,`Language`,`Attributes`,`Remove`,`ActionProperty`) VALUES (''{D51E82B9-4A73-4C61-9B40-63F7A2E91044}'',''1.0.0'',NULL,NULL,2,NULL,''NEWER_VERSION_FOUND'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`,`Type`,`Source`,`Target`) VALUES (''SaveCliInstallDir'',51,''CLI_INSTALLFOLDER'',''[INSTALLFOLDER]'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`,`Type`,`Source`,`Target`) VALUES (''SetPerUserInstallDir'',35,''INSTALLFOLDER'',''[LocalAppDataFolder]Programs\NeuralXRay'')'
Exec-Sql $db 'INSERT INTO `CustomAction` (`Action`,`Type`,`Source`,`Target`) VALUES (''MarkPerUserDirSet'',51,''PERUSER_DIR_SET'',''1'')'
Exec-Sql $db 'INSERT INTO `TextStyle` (`TextStyle`, `FaceName`, `Size`, `Color`, `StyleBits`) VALUES (''DlgFont8'', ''Segoe UI'', 9, 0, 0)'
Exec-Sql $db 'INSERT INTO `TextStyle` (`TextStyle`, `FaceName`, `Size`, `Color`, `StyleBits`) VALUES (''DlgTitle'', ''Segoe UI'', 11, 0, 1)'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''ADD_STARTMENU'', ''1'')'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''ADD_DESKTOP'', ''1'')'
Exec-Sql $db 'INSERT INTO `CheckBox` (`Property`, `Value`) VALUES (''ADD_PATH'', ''1'')'

foreach ($u in @(@('bytes','bytes'),@('KB','KB'),@('MB','MB'),@('GB','GB'),@('NewFolder','New Folder'),@('SelAbsentLocal','Will not be installed'),@('SelLocalLocal','Will be installed'))) {
    Exec-Sql $db ('INSERT INTO `UIText` (`Key`, `Text`) VALUES ({0}, {1})' -f (SqlStr $u[0]), (SqlStr $u[1]))
}
foreach ($a in @(@('CostFinalize','Computing disk space...',$null),@('InstallValidate','Validating installation...',$null),@('InstallFiles','Installing Neural X-Ray Workshop...','File: [1]'),@('CreateShortcuts','Creating shortcuts...','Shortcut: [1]'),@('WriteRegistryValues','Registering Neural X-Ray...','Key: [1]'),@('WriteEnvironmentStrings','Updating PATH...','Variable: [1]'),@('RemoveFiles','Removing files...','File: [1]'))) {
    Exec-Sql $db ('INSERT INTO `ActionText` (`Action`, `Description`, `Template`) VALUES ({0}, {1}, {2})' -f (SqlStr $a[0]), (SqlStr $a[1]), (SqlStr $a[2]))
}
Exec-Sql $db 'INSERT INTO `Error` (`Error`, `Message`) VALUES (1707, ''Installation completed successfully.'')'

$dialogs = @(
    @('SetupDlg',       50, 50, 384, 270, 3, 'Neural X-Ray Workshop Suite v1.0.0', 'InstallFolderEdit', 'InstallBtn', 'CancelBtn'),
    @('BrowseDlg',      50, 50, 370, 250, 3, 'Change Installation Folder',         'PathEdit',          'OKBtn',      'CancelBtn'),
    @('MaintenanceDlg', 50, 50, 360, 180, 3, 'Neural X-Ray Maintenance',           'RepairBtn',         'RepairBtn',  'CancelBtn'),
    @('ProgressDlg',    50, 50, 360, 150, 1, 'Installing Neural X-Ray...',         'CancelBtn',         'CancelBtn',  'CancelBtn'),
    @('ExitDlg',        50, 50, 360, 150, 3, 'Neural X-Ray Setup Complete',        'FinishBtn',         'FinishBtn',  'FinishBtn'),
    @('UserExitDlg',    50, 50, 360, 140, 3, 'Setup Cancelled',                    'FinishBtn',         'FinishBtn',  'FinishBtn'),
    @('FatalErrorDlg',  50, 50, 360, 140, 3, 'Setup Error',                        'FinishBtn',         'FinishBtn',  'FinishBtn'),
    @('FilesInUse',50,50,370,230,19,'Files in Use','Retry','Retry','Exit'), @('ErrorDlg',       50, 10, 270, 105, 65543, 'Installer Information',          'O','O','C')
)
foreach ($dlg in $dialogs) {
    Exec-Sql $db ('INSERT INTO `Dialog` (`Dialog`, `HCentering`, `VCentering`, `Width`, `Height`, `Attributes`, `Title`, `Control_First`, `Control_Default`, `Control_Cancel`) VALUES ({0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9})' -f (SqlStr $dlg[0]), $dlg[1], $dlg[2], $dlg[3], $dlg[4], $dlg[5], (SqlStr $dlg[6]), (SqlStr $dlg[7]), (SqlStr $dlg[8]), (SqlStr $dlg[9]))
}

$controls = @(
    @('SetupDlg', 'TitleBanner',       'Text',       18,  14, 348, 22, 65539, $null,           '{\DlgTitle}Neural X-Ray Workshop Suite v1.0.0', $null, $null),
    @('SetupDlg', 'SubText',           'Text',       18,  38, 348, 32, 65539, $null,           'Installs the offline 5-tab HTML5 Model Auditor workbench, zero-dependency GGUF auditor/differ CLI (neural_xray.exe), and 31-theorem Lean 4.37.1 proof.', $null, $null),
    @('SetupDlg', 'FolderLbl',         'Text',       18,  76, 300, 14, 65539, $null,           '&Install Location:', $null, $null),
    @('SetupDlg', 'InstallFolderEdit', 'PathEdit',   18,  92, 278, 18, 7,     'INSTALLFOLDER', $null, 'BrowseBtn', $null),
    @('SetupDlg', 'BrowseBtn',         'PushButton', 302, 91,  64, 19, 3,     $null,           '&Browse...', 'StartMenuChk', $null),
    @('SetupDlg', 'StartMenuChk',      'CheckBox',   22, 124, 340, 18, 3,     'ADD_STARTMENU', 'Add shortcuts to the &Start Menu', 'DesktopChk', $null),
    @('SetupDlg', 'DesktopChk',        'CheckBox',   22, 145, 340, 18, 3,     'ADD_DESKTOP',   'Add shortcut to the &Desktop', 'PathChk', $null),
    @('SetupDlg', 'PathChk',           'CheckBox',   22, 166, 340, 18, 3,     'ADD_PATH',      'Add neural_xray.exe to &PATH', 'InstallBtn', $null),
    @('SetupDlg', 'BottomLine',        'Line',        0, 224, 384,  2, 3,     $null,           $null, $null, $null),
    @('SetupDlg', 'InstallBtn',        'PushButton', 234,236,  66, 18, 3,     $null,           '&Install', 'CancelBtn', $null),
    @('SetupDlg', 'CancelBtn',         'PushButton', 306,236,  60, 18, 3,     $null,           '&Cancel', 'InstallFolderEdit', $null),
    @('BrowseDlg', 'LookInLbl',  'Text',           16,  14,  54, 14, 65539, $null,             '&Look in:', $null, $null),
    @('BrowseDlg', 'DirCombo',   'DirectoryCombo', 72,  12, 240, 80, 458755,'_BrowseProperty', $null, 'UpBtn', $null),
    @('BrowseDlg', 'UpBtn',      'PushButton',    318,  12,  36, 18, 3,     $null,             'Up', 'DirList', $null),
    @('BrowseDlg', 'DirList',    'DirectoryList',  16,  38, 338,144, 7,     '_BrowseProperty', $null, 'PathEdit', $null),
    @('BrowseDlg', 'FolderLbl',  'Text',           16, 188,  56, 14, 65539, $null,             '&Folder name:', $null, $null),
    @('BrowseDlg', 'PathEdit',   'PathEdit',       74, 186, 280, 18, 3,     '_BrowseProperty', $null, 'OKBtn', $null),
    @('BrowseDlg', 'OKBtn',      'PushButton',    224, 220,  62, 18, 3,     $null,             'OK', 'CancelBtn', $null),
    @('BrowseDlg', 'CancelBtn',  'PushButton',    292, 220,  62, 18, 3,     $null,             'Cancel', 'DirCombo', $null),
    @('MaintenanceDlg', 'MaintTitle', 'Text',       18, 16, 324, 20, 65539, $null, '{\DlgTitle}Repair or Remove Neural X-Ray', $null, $null),
    @('MaintenanceDlg', 'MaintDesc',  'Text',       18, 44, 324, 28, 65539, $null, 'Neural X-Ray Workshop Suite is already installed.', $null, $null),
    @('MaintenanceDlg', 'RepairBtn',  'PushButton', 120,144, 72, 18, 3,     $null, '&Repair', 'RemoveBtn', $null),
    @('MaintenanceDlg', 'RemoveBtn',  'PushButton', 200,144, 72, 18, 3,     $null, 'R&emove', 'CancelBtn', $null),
    @('MaintenanceDlg', 'CancelBtn',  'PushButton', 280,144, 64, 18, 3,     $null, 'Cancel', 'RepairBtn', $null),
    @('ProgressDlg', 'ProgTitle',  'Text',        18, 16, 324, 20, 65539, $null, '{\DlgTitle}Installing Neural X-Ray...', $null, $null),
    @('ProgressDlg', 'StatusLbl',  'Text',        18, 46, 324, 16, 65539, $null, 'Preparing...', $null, $null),
    @('ProgressDlg', 'ProgBar',    'ProgressBar', 18, 70, 324, 16, 65537, $null, 'Progress done', $null, $null),
    @('ProgressDlg', 'CancelBtn',  'PushButton', 280,116,  64, 18, 3,     $null, 'Cancel', 'CancelBtn', $null),
    @('ExitDlg',       'DoneTitle',  'Text',       18, 18, 324, 22, 65539, $null, '{\DlgTitle}Neural X-Ray Setup Complete', $null, $null),
    @('ExitDlg',       'DoneText',   'Text',       18, 46, 324, 48, 65539, $null, 'Launch "Neural X-Ray Workshop" from Desktop/Start Menu, or run neural_xray audit-gguf / diff-gguf / trace-activations / check-consistency.', $null, $null),
    @('ExitDlg',       'FinishBtn',  'PushButton',280,116,  64, 18, 3,     $null, '&Finish', 'FinishBtn', $null),
    @('UserExitDlg',   'UE_Text',    'Text',       18, 22, 324, 48, 65539, $null, 'Neural X-Ray Setup was cancelled.', $null, $null),
    @('UserExitDlg',   'FinishBtn',  'PushButton',280,104,  64, 18, 3,     $null, '&Finish', 'FinishBtn', $null),
    @('FatalErrorDlg', 'FE_Text',    'Text',       18, 22, 324, 48, 65539, $null, 'Neural X-Ray Setup ended prematurely because of an error.', $null, $null),
    @('FatalErrorDlg', 'FinishBtn',  'PushButton',280,104,  64, 18, 3,     $null, '&Finish', 'FinishBtn', $null),
    @('FilesInUse','FIUTitle','Text',18,12,334,18,65539,$null,'{\DlgTitle}Files in Use',$null,$null),@('FilesInUse','FIUDesc','Text',18,32,334,28,65539,$null,'The following applications are using files that need to be updated. Close them and click Retry.',$null,$null),@('FilesInUse','FIUList','ListBox',18,64,334,120,7,'FileInUseProcess',$null,'Retry',$null),@('FilesInUse','Retry','PushButton',146,196,64,18,3,$null,'&Retry','Ignore',$null),@('FilesInUse','Ignore','PushButton',216,196,64,18,3,$null,'&Ignore','Exit',$null),@('FilesInUse','Exit','PushButton',286,196,64,18,3,$null,'E&xit','FIUList',$null), @('ErrorDlg','ErrorText','Text',14,14,240,56,3,$null,'Information text',$null,$null),@('ErrorDlg','O','PushButton',10,76,46,18,3,$null,'&OK','Y',$null),@('ErrorDlg','Y','PushButton',60,76,46,18,3,$null,'&Yes','N',$null),@('ErrorDlg','N','PushButton',110,76,46,18,3,$null,'&No','C',$null),@('ErrorDlg','C','PushButton',160,76,50,18,3,$null,'&Cancel','R',$null),@('ErrorDlg','R','PushButton',214,76,46,18,3,$null,'&Retry','I',$null),@('ErrorDlg','I','PushButton',60,76,46,18,3,$null,'&Ignore','A',$null),@('ErrorDlg','A','PushButton',110,76,46,18,3,$null,'&Abort','O',$null)
)
foreach ($ct in $controls) {
    Exec-Sql $db ('INSERT INTO `Control` (`Dialog_`, `Control`, `Type`, `X`, `Y`, `Width`, `Height`, `Attributes`, `Property`, `Text`, `Control_Next`, `Help`) VALUES ({0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9}, {10}, {11})' -f (SqlStr $ct[0]), (SqlStr $ct[1]), (SqlStr $ct[2]), $ct[3], $ct[4], $ct[5], $ct[6], $ct[7], (SqlStr $ct[8]), (SqlStr $ct[9]), (SqlStr $ct[10]), (SqlStr $ct[11]))
}

$events = @(
    @('SetupDlg',       'BrowseBtn',  '[_BrowseProperty]', 'INSTALLFOLDER', '1', 1),
    @('SetupDlg',       'BrowseBtn',  'SpawnDialog',       'BrowseDlg',     '1', 2),
    @('SetupDlg',       'InstallBtn', 'EndDialog',         'Return',        '1', 1),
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
    @('FilesInUse','Retry','EndDialog','Retry','1',1),@('FilesInUse','Ignore','EndDialog','Ignore','1',1),@('FilesInUse','Exit','EndDialog','Exit','1',1), @('ErrorDlg','O','EndDialog','ErrorOk','1',1),@('ErrorDlg','Y','EndDialog','ErrorYes','1',1),@('ErrorDlg','N','EndDialog','ErrorNo','1',1),@('ErrorDlg','C','EndDialog','ErrorCancel','1',1),@('ErrorDlg','R','EndDialog','ErrorRetry','1',1),@('ErrorDlg','I','EndDialog','ErrorIgnore','1',1),@('ErrorDlg','A','EndDialog','ErrorAbort','1',1)
)
foreach ($ev in $events) {
    Exec-Sql $db ('INSERT INTO `ControlEvent` (`Dialog_`, `Control_`, `Event`, `Argument`, `Condition`, `Ordering`) VALUES ({0}, {1}, {2}, {3}, {4}, {5})' -f (SqlStr $ev[0]), (SqlStr $ev[1]), (SqlStr $ev[2]), (SqlStr $ev[3]), (SqlStr $ev[4]), $ev[5])
}
Exec-Sql $db 'INSERT INTO `EventMapping` (`Dialog_`, `Control_`, `Event`, `Attribute`) VALUES (''ProgressDlg'', ''StatusLbl'', ''ActionText'', ''Text'')'
Exec-Sql $db 'INSERT INTO `EventMapping` (`Dialog_`, `Control_`, `Event`, `Attribute`) VALUES (''ProgressDlg'', ''ProgBar'', ''SetProgress'', ''Progress'')'

foreach ($q in @(@('FindRelatedProducts',$null,100),@('LaunchConditions',$null,200),@('SaveCliInstallDir','INSTALLFOLDER',750),@('CostInitialize',$null,800),@('FileCost',$null,900),@('CostFinalize',$null,1000),@('SetPerUserInstallDir','NOT Installed AND NOT ALLUSERS=1 AND NOT CLI_INSTALLFOLDER AND NOT PERUSER_DIR_SET',1050),@('MarkPerUserDirSet','NOT Installed AND NOT ALLUSERS=1 AND NOT PERUSER_DIR_SET',1051),@('SetupDlg','NOT Installed',1200),@('MaintenanceDlg','Installed',1250),@('ProgressDlg',$null,1280),@('ExecuteAction',$null,1300),@('ExitDlg',$null,-1),@('UserExitDlg',$null,-2),@('FatalErrorDlg',$null,-3))) {
    Exec-Sql $db ('INSERT INTO `InstallUISequence` (`Action`, `Condition`, `Sequence`) VALUES ({0}, {1}, {2})' -f (SqlStr $q[0]), (SqlStr $q[1]), $q[2])
}
foreach ($q in @(@('FindRelatedProducts',$null,100),@('LaunchConditions',$null,200),@('SaveCliInstallDir','INSTALLFOLDER',750),@('CostInitialize',$null,800),@('FileCost',$null,900),@('CostFinalize',$null,1000),@('SetPerUserInstallDir','NOT Installed AND NOT ALLUSERS=1 AND NOT CLI_INSTALLFOLDER AND NOT PERUSER_DIR_SET',1050),@('MarkPerUserDirSet','NOT Installed AND NOT ALLUSERS=1 AND NOT PERUSER_DIR_SET',1051),@('InstallValidate',$null,1400),@('InstallInitialize',$null,1500),@('RemoveExistingProducts',$null,1525),@('ProcessComponents',$null,1600),@('UnpublishFeatures',$null,1800),@('RemoveRegistryValues',$null,2600),@('RemoveShortcuts',$null,3200),@('RemoveEnvironmentStrings',$null,3300),@('RemoveFiles',$null,3500),@('RemoveFolders',$null,3600),@('CreateFolders',$null,3700),@('InstallFiles',$null,4000),@('CreateShortcuts',$null,4500),@('WriteRegistryValues',$null,5000),@('WriteEnvironmentStrings',$null,5200),@('RegisterUser',$null,6000),@('RegisterProduct',$null,6100),@('PublishFeatures',$null,6300),@('PublishProduct',$null,6400),@('InstallFinalize',$null,6600))) {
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
try { Copy-Item -Force $msiStage $msiLocal -ErrorAction Stop } catch { Write-Warning "Copy to $msiLocal failed: $_" }
Write-Output ('NX_MSI_BUILD_OK|path=' + $msiRoot + '|bytes=' + (Get-Item $msiRoot).Length)
