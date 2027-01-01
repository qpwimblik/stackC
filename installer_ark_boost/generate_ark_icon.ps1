param([Parameter(Mandatory=$true)][string]$OutPath)
$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName System.Drawing
function New-ArkIcon([int]$sz) {
    $bmp = New-Object System.Drawing.Bitmap($sz, $sz); $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias; $g.Clear([System.Drawing.Color]::Transparent)
    $pad = [int]($sz * 0.06)
    $bg = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
        (New-Object System.Drawing.Point(0, 0)),
        (New-Object System.Drawing.Point($sz, $sz)),
        [System.Drawing.Color]::FromArgb(255, 8, 24, 34),
        [System.Drawing.Color]::FromArgb(255, 10, 56, 54)
    )
    $g.FillEllipse($bg, $pad, $pad, $sz - 2*$pad, $sz - 2*$pad)
    $ring = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255, 62, 234, 198), [math]::Max(1, [int]($sz*0.06)))
    $g.DrawEllipse($ring, $pad, $pad, $sz - 2*$pad, $sz - 2*$pad)
    # Central obelisk / crystal silhouette
    $pts = [System.Drawing.PointF[]]@(
        (New-Object System.Drawing.PointF ([float]($sz*0.50)), ([float]($sz*0.18))),
        (New-Object System.Drawing.PointF ([float]($sz*0.68)), ([float]($sz*0.52))),
        (New-Object System.Drawing.PointF ([float]($sz*0.50)), ([float]($sz*0.80))),
        (New-Object System.Drawing.PointF ([float]($sz*0.32)), ([float]($sz*0.52)))
    )
    $ob = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
        (New-Object System.Drawing.Point(0, [int]($sz*0.18))),
        (New-Object System.Drawing.Point(0, [int]($sz*0.80))),
        [System.Drawing.Color]::FromArgb(255, 120, 255, 224),
        [System.Drawing.Color]::FromArgb(255, 16, 178, 148)
    )
    $g.FillPolygon($ob, $pts)
    $core = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 250, 214, 96))
    $g.FillEllipse($core, [float]($sz*0.43), [float]($sz*0.44), [float]($sz*0.14), [float]($sz*0.14))
    $core.Dispose(); $ob.Dispose(); $ring.Dispose(); $bg.Dispose(); $g.Dispose()
    $ms = New-Object IO.MemoryStream; $bmp.Save($ms, [Drawing.Imaging.ImageFormat]::Png); $bmp.Dispose(); return ,$ms.ToArray()
}
$sizes = @(16, 32, 48, 64); $pngs = @(); foreach ($s in $sizes) { $pngs += ,(New-ArkIcon $s) }
$fs = [IO.File]::Open($OutPath, [IO.FileMode]::Create); $bw = New-Object IO.BinaryWriter($fs)
$bw.Write([uint16]0); $bw.Write([uint16]1); $bw.Write([uint16]$sizes.Count); $off = 6 + 16*$sizes.Count
for ($i = 0; $i -lt $sizes.Count; $i++) {
    $s = $sizes[$i]; $b = $pngs[$i]
    $bw.Write([byte]$s); $bw.Write([byte]$s); $bw.Write([byte]0); $bw.Write([byte]0)
    $bw.Write([uint16]1); $bw.Write([uint16]32); $bw.Write([uint32]$b.Length); $bw.Write([uint32]$off)
    $off += $b.Length
}
for ($i = 0; $i -lt $sizes.Count; $i++) { $bw.Write($pngs[$i]) }; $bw.Close(); $fs.Close()
Write-Output ('ARK_ICON_OK|bytes=' + (Get-Item $OutPath).Length)
