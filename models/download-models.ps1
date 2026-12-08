param(
    [ValidateSet("all", "generalist-base-v2", "strong-guy")]
    [string]$Model = "all",
    [string]$ResearchRoot = (Split-Path -Parent $PSScriptRoot),
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$baseUrl = "https://github.com/QingXu51820/snapbot-research/releases/download/models-v1.0.1"
$packages = [ordered]@{
    "generalist-base-v2" = [ordered]@{
        File = "generalist-base-v2-model-v1.zip"
        Sha256 = "6C67D29A6105C9423BCC95AED54DC62D9E729C549B9550A9B4CB983008AF3691"
    }
    "strong-guy" = [ordered]@{
        File = "strong-guy-model-v1.zip"
        Sha256 = "8B752F5258F121FE1ED08899C9AEFD2DF75E6EBA8B4E634075D147DBD752149F"
    }
}

$selected = if ($Model -eq "all") { @($packages.Keys) } else { @($Model) }
$downloadRoot = Join-Path $ResearchRoot "runs\model-downloads"
New-Item -ItemType Directory -Path $downloadRoot -Force | Out-Null

foreach ($name in $selected) {
    $package = $packages[$name]
    $archive = Join-Path $downloadRoot $package.File
    Write-Host "正在下载 $($package.File)..."
    Invoke-WebRequest -Uri "$baseUrl/$($package.File)" -OutFile $archive

    $actual = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash
    if ($actual -ne $package.Sha256) {
        Remove-Item -LiteralPath $archive -Force
        throw "$($package.File) 的 SHA-256 校验失败"
    }

    $extractRoot = Join-Path $downloadRoot "$name-$([guid]::NewGuid().ToString('N'))"
    Expand-Archive -LiteralPath $archive -DestinationPath $extractRoot
    $installer = Join-Path $extractRoot "$name\install.ps1"
    & $installer -ResearchRoot $ResearchRoot -Force:$Force
}
