param(
    [Parameter(Mandatory=$true)][string]$OutPath
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

function New-HcIconImage([int]$sz) {
    $bmp = New-Object System.Drawing.Bitmap($sz, $sz)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::Transparent)

    $pad = [int]($sz * 0.06)
    $bgBrush = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
        (New-Object System.Drawing.Point(0, 0)),
        (New-Object System.Drawing.Point($sz, $sz)),
        [System.Drawing.Color]::FromArgb(255, 18, 22, 54),
        [System.Drawing.Color]::FromArgb(255, 22, 118, 168)
    )
    $g.FillEllipse($bgBrush, $pad, $pad, $sz - 2 * $pad, $sz - 2 * $pad)

    # Soft cyan-gold rim representing light-wrap cutout halo
    $pen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255, 92, 228, 255), [math]::Max(1, [int]($sz * 0.06)))
    $g.DrawEllipse($pen, $pad, $pad, $sz - 2 * $pad, $sz - 2 * $pad)

    # Layered person silhouette (head + shoulders)
    $fgBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 255, 214, 92))
    $headD = $sz * 0.28
    $g.FillEllipse($fgBrush, ($sz - $headD) * 0.5, $sz * 0.22, $headD, $headD)
    $g.FillEllipse($fgBrush, $sz * 0.24, $sz * 0.52, $sz * 0.52, $sz * 0.34)

    # Foreground Layer 2 green accent bar (representing 3-layer depth plane)
    $l2Brush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(215, 72, 232, 142))
    $g.FillRectangle($l2Brush, $sz * 0.16, $sz * 0.72, $sz * 0.68, [math]::Max(2, $sz * 0.10))

    $l2Brush.Dispose(); $fgBrush.Dispose(); $pen.Dispose(); $bgBrush.Dispose(); $g.Dispose()
    $ms = New-Object System.IO.MemoryStream
    $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
    return ,$ms.ToArray()
}

$sizes = @(16, 32, 48, 64)
$pngs = @()
foreach ($s in $sizes) { $pngs += ,(New-HcIconImage $s) }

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
Write-Output ('HC_ICON_OK|path=' + $OutPath + '|bytes=' + (Get-Item $OutPath).Length)
