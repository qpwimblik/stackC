param([Parameter(Mandatory=$true)][string]$OutPath)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
function New-EbIcon([int]$sz) {
    $bmp = New-Object System.Drawing.Bitmap($sz, $sz)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::Transparent)
    $pad = [int]($sz * 0.06)
    $bg = New-Object System.Drawing.Drawing2D.LinearGradientBrush((New-Object System.Drawing.Point(0,0)), (New-Object System.Drawing.Point($sz,$sz)), [System.Drawing.Color]::FromArgb(255,14,34,48), [System.Drawing.Color]::FromArgb(255,22,88,112))
    $g.FillEllipse($bg, $pad, $pad, $sz - 2*$pad, $sz - 2*$pad)
    $ring = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255,88,236,204), [math]::Max(1,[int]($sz*0.065)))
    $g.DrawEllipse($ring, $pad, $pad, $sz - 2*$pad, $sz - 2*$pad)
    $b1 = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255,250,204,88))
    $b2 = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255,88,236,204))
    $d = [math]::Max(2,[int]($sz*0.14))
    $g.FillEllipse($b1, [int]($sz*0.26), [int]($sz*0.26), $d, $d)
    $g.FillEllipse($b2, [int]($sz*0.60), [int]($sz*0.26), $d, $d)
    $g.FillEllipse($b2, [int]($sz*0.26), [int]($sz*0.60), $d, $d)
    $g.FillEllipse($b1, [int]($sz*0.60), [int]($sz*0.60), $d, $d)
    $g.FillEllipse($b2, [int]($sz*0.43), [int]($sz*0.43), $d, $d)
    $b2.Dispose(); $b1.Dispose(); $ring.Dispose(); $bg.Dispose(); $g.Dispose()
    $ms = New-Object System.IO.MemoryStream; $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png); $bmp.Dispose()
    return ,$ms.ToArray()
}
$sizes = @(16,32,48,64); $pngs = @(); foreach ($s in $sizes) { $pngs += ,(New-EbIcon $s) }
$fs = [IO.File]::Open($OutPath, [IO.FileMode]::Create); $bw = New-Object IO.BinaryWriter($fs)
$bw.Write([uint16]0); $bw.Write([uint16]1); $bw.Write([uint16]$sizes.Count); $off = 6 + 16*$sizes.Count
for ($i=0; $i -lt $sizes.Count; $i++) { $s=$sizes[$i]; $b=$pngs[$i]; $bw.Write([byte]$s); $bw.Write([byte]$s); $bw.Write([byte]0); $bw.Write([byte]0); $bw.Write([uint16]1); $bw.Write([uint16]32); $bw.Write([uint32]$b.Length); $bw.Write([uint32]$off); $off += $b.Length }
for ($i=0; $i -lt $sizes.Count; $i++) { $bw.Write($pngs[$i]) }
$bw.Close(); $fs.Close()
Write-Output ('EB_ICON_OK|bytes=' + (Get-Item $OutPath).Length)
