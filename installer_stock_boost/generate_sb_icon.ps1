param(
    [Parameter(Mandatory=$true)][string]$OutPath
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

function New-SbIconImage([int]$sz) {
    $bmp = New-Object System.Drawing.Bitmap($sz, $sz)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::Transparent)

    $pad = [int]($sz * 0.06)
    $bg = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
        (New-Object System.Drawing.Point(0, 0)),
        (New-Object System.Drawing.Point($sz, $sz)),
        [System.Drawing.Color]::FromArgb(255, 10, 40, 38),
        [System.Drawing.Color]::FromArgb(255, 16, 98, 76)
    )
    $g.FillEllipse($bg, $pad, $pad, $sz - 2 * $pad, $sz - 2 * $pad)

    $ringPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255, 86, 224, 168), [math]::Max(1, [int]($sz * 0.065)))
    $g.DrawEllipse($ringPen, $pad, $pad, $sz - 2 * $pad, $sz - 2 * $pad)

    # Isometric warehouse cube outline in crisp white/gold
    $cx = $sz * 0.50
    $cy = $sz * 0.52
    $r  = $sz * 0.27
    $top    = New-Object System.Drawing.PointF $cx, ($cy - $r)
    $right  = New-Object System.Drawing.PointF ($cx + $r * 0.87), ($cy - $r * 0.45)
    $left   = New-Object System.Drawing.PointF ($cx - $r * 0.87), ($cy - $r * 0.45)
    $botR   = New-Object System.Drawing.PointF ($cx + $r * 0.87), ($cy + $r * 0.45)
    $botL   = New-Object System.Drawing.PointF ($cx - $r * 0.87), ($cy + $r * 0.45)
    $bottom = New-Object System.Drawing.PointF $cx, ($cy + $r * 0.95)

    $topFill = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 250, 204, 88))
    $leftFill = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 198, 138, 36))
    $rightFill = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 232, 174, 62))
    $g.FillPolygon($topFill,   [System.Drawing.PointF[]]@($top, $right, (New-Object System.Drawing.PointF $cx, $cy), $left))
    $g.FillPolygon($leftFill,  [System.Drawing.PointF[]]@($left, (New-Object System.Drawing.PointF $cx, $cy), $bottom, $botL))
    $g.FillPolygon($rightFill, [System.Drawing.PointF[]]@($right, $botR, $bottom, (New-Object System.Drawing.PointF $cx, $cy)))

    $linePen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255, 12, 34, 30), [math]::Max(1, [int]($sz * 0.04)))
    $g.DrawPolygon($linePen, [System.Drawing.PointF[]]@($top, $right, $botR, $bottom, $botL, $left))

    $linePen.Dispose(); $topFill.Dispose(); $leftFill.Dispose(); $rightFill.Dispose()
    $ringPen.Dispose(); $bg.Dispose(); $g.Dispose()
    $ms = New-Object System.IO.MemoryStream
    $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
    return ,$ms.ToArray()
}

$sizes = @(16, 32, 48, 64)
$pngs = @()
foreach ($s in $sizes) { $pngs += ,(New-SbIconImage $s) }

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
Write-Output ('SB_ICON_OK|path=' + $OutPath + '|bytes=' + (Get-Item $OutPath).Length)
