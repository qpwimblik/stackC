param([Parameter(Mandatory=$true)][string]$OutPath)
$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName System.Drawing
function New-NsIcon([int]$sz) {
    $bmp = New-Object System.Drawing.Bitmap($sz, $sz); $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias; $g.Clear([System.Drawing.Color]::Transparent)
    $pad = [int]($sz * 0.06)
    $bg = New-Object System.Drawing.Drawing2D.LinearGradientBrush((New-Object System.Drawing.Point(0,0)), (New-Object System.Drawing.Point($sz,$sz)), [System.Drawing.Color]::FromArgb(255,14,32,64), [System.Drawing.Color]::FromArgb(255,20,76,128))
    $g.FillEllipse($bg, $pad, $pad, $sz - 2*$pad, $sz - 2*$pad)
    $ring = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255,96,204,255), [math]::Max(1,[int]($sz*0.065)))
    $g.DrawEllipse($ring, $pad, $pad, $sz - 2*$pad, $sz - 2*$pad)
    $cx = $sz * 0.50
    $sh = [System.Drawing.PointF[]]@((New-Object System.Drawing.PointF $cx,($sz*0.20)), (New-Object System.Drawing.PointF ($sz*0.74),($sz*0.30)), (New-Object System.Drawing.PointF ($sz*0.69),($sz*0.58)), (New-Object System.Drawing.PointF $cx,($sz*0.80)), (New-Object System.Drawing.PointF ($sz*0.31),($sz*0.58)), (New-Object System.Drawing.PointF ($sz*0.26),($sz*0.30)))
    $sb = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255,96,220,255))
    $g.FillPolygon($sb, $sh)
    $lp = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255,12,28,56), [math]::Max(2,[int]($sz*0.08)))
    $g.DrawLine($lp, [float]($sz*0.50), [float]($sz*0.36), [float]($sz*0.50), [float]($sz*0.64))
    $g.DrawLine($lp, [float]($sz*0.38), [float]($sz*0.50), [float]($sz*0.62), [float]($sz*0.50))
    $lp.Dispose(); $sb.Dispose(); $ring.Dispose(); $bg.Dispose(); $g.Dispose()
    $ms = New-Object IO.MemoryStream; $bmp.Save($ms, [Drawing.Imaging.ImageFormat]::Png); $bmp.Dispose(); return ,$ms.ToArray()
}
$sizes=@(16,32,48,64); $pngs=@(); foreach($s in $sizes){$pngs+=,(New-NsIcon $s)}
$fs=[IO.File]::Open($OutPath,[IO.FileMode]::Create); $bw=New-Object IO.BinaryWriter($fs)
$bw.Write([uint16]0); $bw.Write([uint16]1); $bw.Write([uint16]$sizes.Count); $off=6+16*$sizes.Count
for($i=0;$i -lt $sizes.Count;$i++){$s=$sizes[$i];$b=$pngs[$i];$bw.Write([byte]$s);$bw.Write([byte]$s);$bw.Write([byte]0);$bw.Write([byte]0);$bw.Write([uint16]1);$bw.Write([uint16]32);$bw.Write([uint32]$b.Length);$bw.Write([uint32]$off);$off+=$b.Length}
for($i=0;$i -lt $sizes.Count;$i++){$bw.Write($pngs[$i])}; $bw.Close(); $fs.Close()
Write-Output ('NS_ICON_OK|bytes=' + (Get-Item $OutPath).Length)
