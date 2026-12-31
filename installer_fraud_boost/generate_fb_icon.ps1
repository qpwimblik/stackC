param(
    [Parameter(Mandatory=$true)][string]$OutPath
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

function New-FbIconImage([int]$sz) {
    $bmp = New-Object System.Drawing.Bitmap($sz, $sz)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::Transparent)

    $pad = [int]($sz * 0.06)
    $bg = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
        (New-Object System.Drawing.Point(0, 0)),
        (New-Object System.Drawing.Point($sz, $sz)),
        [System.Drawing.Color]::FromArgb(255, 42, 16, 22),
        [System.Drawing.Color]::FromArgb(255, 118, 24, 38)
    )
    $g.FillEllipse($bg, $pad, $pad, $sz - 2 * $pad, $sz - 2 * $pad)

    $ringPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255, 250, 204, 88), [math]::Max(1, [int]($sz * 0.065)))
    $g.DrawEllipse($ringPen, $pad, $pad, $sz - 2 * $pad, $sz - 2 * $pad)

    # Golden forensic shield + emerald checkmark
    $cx = $sz * 0.50
    $shield = [System.Drawing.PointF[]]@(
        (New-Object System.Drawing.PointF $cx, ($sz * 0.20)),
        (New-Object System.Drawing.PointF ($sz * 0.74), ($sz * 0.30)),
        (New-Object System.Drawing.PointF ($sz * 0.70), ($sz * 0.58)),
        (New-Object System.Drawing.PointF $cx, ($sz * 0.80)),
        (New-Object System.Drawing.PointF ($sz * 0.30), ($sz * 0.58)),
        (New-Object System.Drawing.PointF ($sz * 0.26), ($sz * 0.30))
    )
    $sBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 245, 198, 72))
    $g.FillPolygon($sBrush, $shield)
    $cPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255, 26, 28, 34), [math]::Max(2, [int]($sz * 0.085)))
    $cPen.StartCap = [System.Drawing.Drawing2D.LineCap]::Round
    $cPen.EndCap = [System.Drawing.Drawing2D.LineCap]::Round
    $cPen.LineJoin = [System.Drawing.Drawing2D.LineJoin]::Round
    $g.DrawLines($cPen, [System.Drawing.PointF[]]@(
        (New-Object System.Drawing.PointF ($sz * 0.38), ($sz * 0.50)),
        (New-Object System.Drawing.PointF ($sz * 0.47), ($sz * 0.60)),
        (New-Object System.Drawing.PointF ($sz * 0.63), ($sz * 0.41))
    ))

    $cPen.Dispose(); $sBrush.Dispose(); $ringPen.Dispose(); $bg.Dispose(); $g.Dispose()
    $ms = New-Object System.IO.MemoryStream
    $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
    return ,$ms.ToArray()
}

$sizes = @(16, 32, 48, 64)
$pngs = @()
foreach ($s in $sizes) { $pngs += ,(New-FbIconImage $s) }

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
Write-Output ('FB_ICON_OK|path=' + $OutPath + '|bytes=' + (Get-Item $OutPath).Length)
