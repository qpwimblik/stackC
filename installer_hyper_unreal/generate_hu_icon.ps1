param(
    [Parameter(Mandatory=$true)][string]$OutPath
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

function New-HuIconImage([int]$sz) {
    $bmp = New-Object System.Drawing.Bitmap($sz, $sz)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::Transparent)

    $bg = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
        (New-Object System.Drawing.Point(0, 0)),
        (New-Object System.Drawing.Point($sz, $sz)),
        [System.Drawing.Color]::FromArgb(255, 18, 22, 34),
        [System.Drawing.Color]::FromArgb(255, 14, 78, 128)
    )
    $pad = [int]($sz * 0.06)
    $g.FillEllipse($bg, $pad, $pad, $sz - 2 * $pad, $sz - 2 * $pad)

    $pen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255, 72, 228, 255), [math]::Max(1, [int]($sz * 0.07)))
    $g.DrawEllipse($pen, $pad, $pad, $sz - 2 * $pad, $sz - 2 * $pad)

    # Stylized U-glyph representing Unreal acceleration
    $uPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255, 255, 196, 68), [math]::Max(2, [int]($sz * 0.11)))
    $uPen.StartCap = [System.Drawing.Drawing2D.LineCap]::Round
    $uPen.EndCap = [System.Drawing.Drawing2D.LineCap]::Round
    $g.DrawArc($uPen, [int]($sz * 0.28), [int]($sz * 0.28), [int]($sz * 0.44), [int]($sz * 0.46), 0, 180)
    $g.DrawLine($uPen, [int]($sz * 0.28), [int]($sz * 0.28), [int]($sz * 0.28), [int]($sz * 0.52))
    $g.DrawLine($uPen, [int]($sz * 0.72), [int]($sz * 0.28), [int]($sz * 0.72), [int]($sz * 0.52))

    $uPen.Dispose(); $pen.Dispose(); $bg.Dispose(); $g.Dispose()
    $ms = New-Object System.IO.MemoryStream
    $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
    return ,$ms.ToArray()
}

$sizes = @(16, 32, 48, 64)
$pngs = @()
foreach ($s in $sizes) { $pngs += ,(New-HuIconImage $s) }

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
Write-Output ('HU_ICON_OK|path=' + $OutPath + '|bytes=' + (Get-Item $OutPath).Length)
