param(
    [ValidateSet("all", "generalist-base-v2", "strong-guy")]
    [string]$Model = "all",
    [string]$ResearchRoot = (Split-Path -Parent $PSScriptRoot),
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$baseUrl = "https://github.com/QingXu51820/snapbot-research/releases/download/models-v1.0.0"
$packages = [ordered]@{
    "generalist-base-v2" = [ordered]@{
        File = "generalist-base-v2-model-v1.zip"
        Sha256 = "18500EB048C8E0A4A2A35C8AFBE97B376AE3E73690E457FD2F8328774F6F8806"
    }
    "strong-guy" = [ordered]@{
        File = "strong-guy-model-v1.zip"
        Sha256 = "5A8420ADBF808F5895F277376FA97EFC041275DE27A5BD4F991799ACA797D408"
    }
}

$selected = if ($Model -eq "all") { @($packages.Keys) } else { @($Model) }
$downloadRoot = Join-Path $ResearchRoot "runs\model-downloads"
New-Item -ItemType Directory -Path $downloadRoot -Force | Out-Null

foreach ($name in $selected) {
    $package = $packages[$name]
    $archive = Join-Path $downloadRoot $package.File
    Write-Host "Downloading $($package.File)..."
    Invoke-WebRequest -Uri "$baseUrl/$($package.File)" -OutFile $archive

    $actual = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash
    if ($actual -ne $package.Sha256) {
        Remove-Item -LiteralPath $archive -Force
        throw "SHA-256 mismatch for $($package.File)"
    }

    $extractRoot = Join-Path $downloadRoot "$name-$([guid]::NewGuid().ToString('N'))"
    Expand-Archive -LiteralPath $archive -DestinationPath $extractRoot
    $installer = Join-Path $extractRoot "$name\install.ps1"
    & $installer -ResearchRoot $ResearchRoot -Force:$Force
}
