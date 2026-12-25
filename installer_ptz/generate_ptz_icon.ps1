param(
    [string]$OutPath = "$PSScriptRoot\PTZ_Archiver.ico"
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

function New-PtzBitmap([int]$size) {
    $bmp = New-Object System.Drawing.Bitmap($size, $size, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::Transparent)

    $pad = [float]([Math]::Max(1, [Math]::Round($size * 0.06)))
    $w = [float]$size - 2.0 * $pad
    $bgRect = New-Object System.Drawing.RectangleF($pad, $pad, $w, $w)
    $bgBrush = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
        $bgRect,
        [System.Drawing.Color]::FromArgb(255, 16, 78, 66),
        [System.Drawing.Color]::FromArgb(255, 10, 24, 34),
        45.0
    )
    $g.FillRectangle($bgBrush, $bgRect)
    $pen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255, 86, 232, 178), [float][Math]::Max(1.0, $size * 0.06))
    $g.DrawRectangle($pen, $pad, $pad, $w, $w)

    # Golden zipper teeth band at top
    $toothBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 246, 198, 72))
    $teeth = 4
    $tw = [float]([Math]::Max(1.0, ($w * 0.65) / ($teeth * 2)))
    $th = [float][Math]::Max(1.5, $size * 0.08)
    for ($t = 0; $t -lt $teeth; $t++) {
        $tx = [float]($pad + $w * 0.18 + $t * $tw * 2.0)
        $g.FillRectangle($toothBrush, $tx, [float]($pad + $size * 0.12), $tw, $th)
    }

    $fontSize = [float][Math]::Max(6.0, $size * 0.34)
    $font = New-Object System.Drawing.Font('Consolas', $fontSize, [System.Drawing.FontStyle]::Bold, [System.Drawing.GraphicsUnit]::Pixel)
    $sf = New-Object System.Drawing.StringFormat
    $sf.Alignment = [System.Drawing.StringAlignment]::Center
    $sf.LineAlignment = [System.Drawing.StringAlignment]::Center
    $txtRect = New-Object System.Drawing.RectangleF([float]0.0, [float]($size * 0.16), [float]$size, [float]($size * 0.78))
    $txtBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 224, 255, 244))
    $g.DrawString('PTZ', $font, $txtBrush, $txtRect, $sf)

    $font.Dispose(); $sf.Dispose(); $txtBrush.Dispose(); $toothBrush.Dispose(); $pen.Dispose(); $bgBrush.Dispose(); $g.Dispose()
    return $bmp
}

$sizes = @(16, 32, 48, 256)
$pngBlobs = @()
foreach ($sz in $sizes) {
    $bmp = New-PtzBitmap $sz
    $ms = New-Object System.IO.MemoryStream
    $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
    $pngBlobs += ,($ms.ToArray())
    $ms.Dispose()
    $bmp.Dispose()
}

$fs = [System.IO.File]::Create($OutPath)
$bw = New-Object System.IO.BinaryWriter($fs)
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
foreach ($blob in $pngBlobs) { $bw.Write($blob) }
$bw.Flush(); $bw.Dispose(); $fs.Dispose()
Write-Output ("PTZ_ICON_OK|path=" + $OutPath + "|bytes=" + (Get-Item $OutPath).Length)
