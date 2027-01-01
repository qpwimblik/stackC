param([Parameter(Mandatory=$true)][string]$OutPath)
$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName System.Drawing
function New-TkIcon([int]$sz) {
    $bmp = New-Object System.Drawing.Bitmap($sz, $sz); $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias; $g.Clear([System.Drawing.Color]::Transparent)
    $pad = [int]($sz * 0.06)
    $bg = New-Object System.Drawing.Drawing2D.LinearGradientBrush((New-Object System.Drawing.Point(0,0)), (New-Object System.Drawing.Point($sz,$sz)), [System.Drawing.Color]::FromArgb(255,14,22,42), [System.Drawing.Color]::FromArgb(255,18,62,56))
    $g.FillEllipse($bg, $pad, $pad, $sz - 2*$pad, $sz - 2*$pad)
    $ring = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255,245,196,67), [math]::Max(1,[int]($sz*0.065)))
    $g.DrawEllipse($ring, $pad, $pad, $sz - 2*$pad, $sz - 2*$pad)
    $sb = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255,80,230,175))
    $g.FillRectangle($sb, [float]($sz*0.22), [float]($sz*0.48), [float]($sz*0.56), [float]($sz*0.18))
    $gb = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255,245,196,67))
    $g.FillEllipse($gb, [float]($sz*0.58), [float]($sz*0.20), [float]($sz*0.22), [float]($sz*0.22))
    $wb = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255,20,24,36))
    $g.FillEllipse($wb, [float]($sz*0.24), [float]($sz*0.60), [float]($sz*0.18), [float]($sz*0.18))
    $g.FillEllipse($wb, [float]($sz*0.58), [float]($sz*0.60), [float]($sz*0.18), [float]($sz*0.18))
    $wb.Dispose(); $gb.Dispose(); $sb.Dispose(); $ring.Dispose(); $bg.Dispose(); $g.Dispose()
    $ms = New-Object IO.MemoryStream; $bmp.Save($ms, [Drawing.Imaging.ImageFormat]::Png); $bmp.Dispose(); return ,$ms.ToArray()
}
$sizes=@(16,32,48,64); $pngs=@(); foreach($s in $sizes){$pngs+=,(New-TkIcon $s)}
$fs=[IO.File]::Open($OutPath,[IO.FileMode]::Create); $bw=New-Object IO.BinaryWriter($fs)
$bw.Write([uint16]0); $bw.Write([uint16]1); $bw.Write([uint16]$sizes.Count); $off=6+16*$sizes.Count
for($i=0;$i -lt $sizes.Count;$i++){$s=$sizes[$i];$b=$pngs[$i];$bw.Write([byte]$s);$bw.Write([byte]$s);$bw.Write([byte]0);$bw.Write([byte]0);$bw.Write([uint16]1);$bw.Write([uint16]32);$bw.Write([uint32]$b.Length);$bw.Write([uint32]$off);$off+=$b.Length}
for($i=0;$i -lt $sizes.Count;$i++){$bw.Write($pngs[$i])}; $bw.Close(); $fs.Close()
Write-Output ('TK_ICON_OK|bytes=' + (Get-Item $OutPath).Length)