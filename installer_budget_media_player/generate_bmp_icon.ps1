param(
    [Parameter(Mandatory=$true)][string]$OutPath
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

function New-BmpIconImage([int]$sz) {
    $bmp = New-Object System.Drawing.Bitmap($sz, $sz)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::Transparent)

    $bgBrush = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
        (New-Object System.Drawing.Point(0, 0)),
        (New-Object System.Drawing.Point($sz, $sz)),
        [System.Drawing.Color]::FromArgb(255, 14, 24, 48),
        [System.Drawing.Color]::FromArgb(255, 12, 92, 138)
    )
    $pad = [int]($sz * 0.06)
    $g.FillEllipse($bgBrush, $pad, $pad, $sz - 2 * $pad, $sz - 2 * $pad)

    $pen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255, 64, 214, 255), [math]::Max(1, [int]($sz * 0.06)))
    $g.DrawEllipse($pen, $pad, $pad, $sz - 2 * $pad, $sz - 2 * $pad)

    $pts = [System.Drawing.PointF[]]@(
        (New-Object System.Drawing.PointF(($sz * 0.37), ($sz * 0.27))),
        (New-Object System.Drawing.PointF(($sz * 0.37), ($sz * 0.73))),
        (New-Object System.Drawing.PointF(($sz * 0.75), ($sz * 0.50)))
    )
    $playBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 255, 210, 74))
    $g.FillPolygon($playBrush, $pts)

    $playBrush.Dispose(); $pen.Dispose(); $bgBrush.Dispose(); $g.Dispose()
    $ms = New-Object System.IO.MemoryStream
    $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
    return ,$ms.ToArray()
}

$sizes = @(16, 32, 48, 64)
$pngs = @()
foreach ($s in $sizes) { $pngs += ,(New-BmpIconImage $s) }

$fs = [System.IO.File]::Open($OutPath, [System.IO.FileMode]::Create)
$bw = New-Object System.IO.BinaryWriter($fs)
$bw.Write([uint16]0); $bw.Write([uint16]1); $bw.Write([uint16]$sizes.Count)
$offset = 6 + 16 * $sizes.Count
for ($i = 0; $i -lt $sizes.Count; $i++) {
    $s = $sizes[$i]; $bytes = $pngs[$i]
    $bw.Write([byte]$s); $bw.Write([byte]$s); $bw.Write([byte]0); $bw.Write([byte]0)
    $bw.Write([uint16]1); $bw.Write([uint16]32)
    $bw.Write([uint32]$bytes.Length); $bw.Write([uint32]$offset)
    $offset += $bytes.Length
}
for ($i = 0; $i -lt $sizes.Count; $i++) { $bw.Write($pngs[$i]) }
$bw.Close(); $fs.Close()
Write-Output ('BMP_ICON_OK|path=' + $OutPath + '|bytes=' + (Get-Item $OutPath).Length)
