param(
    [Parameter(Mandatory=$true)][string]$OutPath
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

function New-NxIconImage([int]$sz) {
    $bmp = New-Object System.Drawing.Bitmap($sz, $sz)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::Transparent)

    $pad = [int]($sz * 0.06)
    $bg = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
        (New-Object System.Drawing.Point(0, 0)),
        (New-Object System.Drawing.Point($sz, $sz)),
        [System.Drawing.Color]::FromArgb(255, 16, 18, 48),
        [System.Drawing.Color]::FromArgb(255, 42, 24, 92)
    )
    $g.FillEllipse($bg, $pad, $pad, $sz - 2 * $pad, $sz - 2 * $pad)

    $ringPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255, 56, 224, 245), [math]::Max(1, [int]($sz * 0.065)))
    $g.DrawEllipse($ringPen, $pad, $pad, $sz - 2 * $pad, $sz - 2 * $pad)

    # Stylized X-ray neural lattice (4 nodes + glowing edges)
    $edgePen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(220, 120, 236, 255), [math]::Max(1, [int]($sz * 0.05)))
    $p1 = New-Object System.Drawing.PointF ($sz * 0.30), ($sz * 0.32)
    $p2 = New-Object System.Drawing.PointF ($sz * 0.70), ($sz * 0.32)
    $p3 = New-Object System.Drawing.PointF ($sz * 0.30), ($sz * 0.68)
    $p4 = New-Object System.Drawing.PointF ($sz * 0.70), ($sz * 0.68)
    $pm = New-Object System.Drawing.PointF ($sz * 0.50), ($sz * 0.50)
    $g.DrawLine($edgePen, $p1, $p2)
    $g.DrawLine($edgePen, $p3, $p4)
    $g.DrawLine($edgePen, $p1, $p4)
    $g.DrawLine($edgePen, $p2, $p3)

    $nodeBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 250, 204, 88))
    $coreBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 90, 240, 255))
    $r = [math]::Max(2.0, $sz * 0.08)
    foreach ($pt in @($p1, $p2, $p3, $p4)) {
        $g.FillEllipse($nodeBrush, $pt.X - $r, $pt.Y - $r, $r * 2, $r * 2)
    }
    $rc = [math]::Max(2.5, $sz * 0.095)
    $g.FillEllipse($coreBrush, $pm.X - $rc, $pm.Y - $rc, $rc * 2, $rc * 2)

    $coreBrush.Dispose(); $nodeBrush.Dispose(); $edgePen.Dispose()
    $ringPen.Dispose(); $bg.Dispose(); $g.Dispose()
    $ms = New-Object System.IO.MemoryStream
    $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
    return ,$ms.ToArray()
}

$sizes = @(16, 32, 48, 64)
$pngs = @()
foreach ($s in $sizes) { $pngs += ,(New-NxIconImage $s) }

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
Write-Output ('NX_ICON_OK|path=' + $OutPath + '|bytes=' + (Get-Item $OutPath).Length)
