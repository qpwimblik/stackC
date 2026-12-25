param(
    [string]$OutPath = "$PSScriptRoot\HyperDOS4.ico"
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

function New-HyperDosBitmap([int]$size) {
    $bmp = New-Object System.Drawing.Bitmap($size, $size, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::Transparent)

    $pad = [float]([Math]::Max(1, [Math]::Round($size * 0.06)))
    $w = [float]$size - 2.0 * $pad
    $bgRect = New-Object System.Drawing.RectangleF($pad, $pad, $w, $w)
    $bgBrush = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
        $bgRect,
        [System.Drawing.Color]::FromArgb(255, 22, 34, 62),
        [System.Drawing.Color]::FromArgb(255, 10, 14, 26),
        45.0
    )
    $g.FillRectangle($bgBrush, $bgRect)
    $pen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255, 86, 178, 255), [float][Math]::Max(1.0, $size * 0.06))
    $g.DrawRectangle($pen, $pad, $pad, $w, $w)

    # Amber-gold classic prompt bar at bottom
    $barH = [float][Math]::Max(2.0, $size * 0.14)
    $barBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 255, 198, 72))
    $g.FillRectangle($barBrush, [float]($pad + $size * 0.10), [float]($size - $pad - $barH - $size * 0.08), [float]($w - $size * 0.20), [float]($barH * 0.65))

    # Crisp cyan "4+" emblem
    $fontSize = [float][Math]::Max(7.0, $size * 0.42)
    $font = New-Object System.Drawing.Font('Consolas', $fontSize, [System.Drawing.FontStyle]::Bold, [System.Drawing.GraphicsUnit]::Pixel)
    $sf = New-Object System.Drawing.StringFormat
    $sf.Alignment = [System.Drawing.StringAlignment]::Center
    $sf.LineAlignment = [System.Drawing.StringAlignment]::Center
    $txtRect = New-Object System.Drawing.RectangleF([float]0.0, [float](-$size * 0.04), [float]$size, [float]($size * 0.88))
    $txtBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 128, 245, 215))
    $g.DrawString('4+', $font, $txtBrush, $txtRect, $sf)

    $font.Dispose(); $sf.Dispose(); $txtBrush.Dispose(); $barBrush.Dispose(); $pen.Dispose(); $bgBrush.Dispose(); $g.Dispose()
    return $bmp
}

$sizes = @(16, 32, 48, 256)
$pngBlobs = @()
foreach ($sz in $sizes) {
    $bmp = New-HyperDosBitmap $sz
    $ms = New-Object System.IO.MemoryStream
    $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
    $pngBlobs += ,($ms.ToArray())
    $ms.Dispose()
    $bmp.Dispose()
}

$fs = [System.IO.File]::Create($OutPath)
$bw = New-Object System.IO.BinaryWriter($fs)
# ICONDIR header (6 bytes)
$bw.Write([uint16]0)
$bw.Write([uint16]1)
$bw.Write([uint16]$sizes.Count)

$offset = 6 + 16 * $sizes.Count
for ($i = 0; $i -lt $sizes.Count; $i++) {
    $sz = $sizes[$i]
    $dimByte = if ($sz -ge 256) { [byte]0 } else { [byte]$sz }
    $bytes = $pngBlobs[$i]
    $bw.Write($dimByte)
    $bw.Write($dimByte)
    $bw.Write([byte]0)
    $bw.Write([byte]0)
    $bw.Write([uint16]1)
    $bw.Write([uint16]32)
    $bw.Write([uint32]$bytes.Length)
    $bw.Write([uint32]$offset)
    $offset += $bytes.Length
}
foreach ($blob in $pngBlobs) {
    $bw.Write($blob)
}
$bw.Flush()
$bw.Dispose()
$fs.Dispose()
Write-Output ("ICON_OK|path=" + $OutPath + "|bytes=" + (Get-Item $OutPath).Length)
