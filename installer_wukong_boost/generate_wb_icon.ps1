param(
    [Parameter(Mandatory=$true)][string]$OutPath
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

function New-WbIconImage([int]$sz) {
    $bmp = New-Object System.Drawing.Bitmap($sz, $sz)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::Transparent)

    $pad = [int]($sz * 0.06)
    $bg = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
        (New-Object System.Drawing.Point(0, 0)),
        (New-Object System.Drawing.Point($sz, $sz)),
        [System.Drawing.Color]::FromArgb(255, 22, 16, 12),
        [System.Drawing.Color]::FromArgb(255, 92, 46, 12)
    )
    $g.FillEllipse($bg, $pad, $pad, $sz - 2 * $pad, $sz - 2 * $pad)

    $ringPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255, 255, 198, 56), [math]::Max(1, [int]($sz * 0.075)))
    $g.DrawEllipse($ringPen, $pad, $pad, $sz - 2 * $pad, $sz - 2 * $pad)

    # Stylized golden staff & W glyph representing WukongBoost
    $wPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255, 255, 224, 112), [math]::Max(2, [int]($sz * 0.095)))
    $wPen.StartCap = [System.Drawing.Drawing2D.LineCap]::Round
    $wPen.EndCap = [System.Drawing.Drawing2D.LineCap]::Round
    $wPen.LineJoin = [System.Drawing.Drawing2D.LineJoin]::Round
    $pts = [System.Drawing.PointF[]]@(
        (New-Object System.Drawing.PointF ($sz * 0.24), ($sz * 0.32)),
        (New-Object System.Drawing.PointF ($sz * 0.36), ($sz * 0.70)),
        (New-Object System.Drawing.PointF ($sz * 0.50), ($sz * 0.44)),
        (New-Object System.Drawing.PointF ($sz * 0.64), ($sz * 0.70)),
        (New-Object System.Drawing.PointF ($sz * 0.76), ($sz * 0.32))
    )
    $g.DrawLines($wPen, $pts)

    $wPen.Dispose(); $ringPen.Dispose(); $bg.Dispose(); $g.Dispose()
    $ms = New-Object System.IO.MemoryStream
    try {
        $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
        return ,$ms.ToArray()
    } finally {
        $ms.Dispose()
        $bmp.Dispose()
    }
}

$OutPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutPath)
$parentDir = Split-Path -Parent $OutPath
if ($parentDir -and -not (Test-Path $parentDir)) { New-Item -ItemType Directory -Force -Path $parentDir | Out-Null }

$sizes = @(16, 32, 48, 64, 256)
$pngs = @()
foreach ($s in $sizes) { $pngs += ,(New-WbIconImage $s) }

$fs = [System.IO.File]::Open($OutPath, [System.IO.FileMode]::Create)
$bw = New-Object System.IO.BinaryWriter($fs)
try {
    $bw.Write([uint16]0); $bw.Write([uint16]1); $bw.Write([uint16]$sizes.Count)
    $offset = 6 + 16 * $sizes.Count
    for ($i = 0; $i -lt $sizes.Count; $i++) {
        $s = $sizes[$i]; $bytes = $pngs[$i]
        $dim = if ($s -ge 256) { [byte]0 } else { [byte]$s }
        $bw.Write($dim); $bw.Write($dim); $bw.Write([byte]0); $bw.Write([byte]0)
        $bw.Write([uint16]1); $bw.Write([uint16]32)
        $bw.Write([uint32]$bytes.Length); $bw.Write([uint32]$offset)
        $offset += $bytes.Length
    }
    for ($i = 0; $i -lt $sizes.Count; $i++) { $bw.Write($pngs[$i]) }
} finally {
    $bw.Dispose()
    $fs.Dispose()
}
Write-Output ('WB_ICON_OK|path=' + $OutPath + '|bytes=' + (Get-Item $OutPath).Length)
