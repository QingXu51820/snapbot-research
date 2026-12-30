[CmdletBinding()]
param(
    [switch]$RefreshCatalog
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$runRoot = Join-Path $projectRoot "runs\new-sabah-dump"
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$latest = Join-Path $runRoot "cube\latest.pt"

$running = @(
    Get-CimInstance Win32_Process |
        Where-Object {
            $_.Name -eq "python.exe" -and
            $_.CommandLine -match "train-ppo" -and
            $_.CommandLine -match "new-sabah-dump"
        }
)
if ($running.Count -gt 0) {
    [pscustomobject]@{
        action = "already_running"
        pids = @($running.ProcessId)
    } | ConvertTo-Json -Compress
    exit 0
}

if (-not (Test-Path -LiteralPath $latest)) {
    [pscustomobject]@{
        action = "blocked"
        reason = "latest checkpoint not found"
    } | ConvertTo-Json -Compress
    exit 2
}

if ($RefreshCatalog) {
    & $python -m snapbot.cli catalog-sync
    if ($LASTEXITCODE -ne 0) {
        [pscustomobject]@{
            action = "blocked"
            reason = "catalogue sync did not activate a runnable snapshot"
        } | ConvertTo-Json -Compress
        exit 3
    }
}

$stamp = Get-Date -Format "yyyyMMdd-HHmmssfff"
foreach ($name in @("cube-evidence.stdout.log", "cube-evidence.stderr.log")) {
    $source = Join-Path $runRoot $name
    if (Test-Path -LiteralPath $source) {
        $archive = Join-Path $runRoot (
            $name -replace "\.log$", ".before-recovery-$stamp.log"
        )
        Move-Item -LiteralPath $source -Destination $archive
    }
}

$arguments = @(
    "-m", "snapbot.cli", "train-ppo",
    "--out", "runs/new-sabah-dump/cube",
    "--deck", "runs/new-sabah-dump.deck.json",
    "--deck-strategy", "runs/new-sabah-dump.strategy.json",
    "--opponent-library", "configs/opponent-libraries/new-sabah-dump-v1.json",
    "--training-profile", "evidence",
    "--updates", "8000",
    "--matches", "128",
    "--parallel-envs", "8",
    "--parallel-rollout-workers", "0",
    "--eval-every", "80",
    "--eval-matches", "1000",
    "--snapshot-every", "100",
    "--curriculum-stage", "cube",
    "--block-snap",
    "--allow-end-turn-with-play",
    "--resume", "runs/new-sabah-dump/cube/latest.pt",
    "--seed", "20261216",
    "--validation-seed", "20261217",
    "--min-lr", "1e-5",
    "--lr-decay", "0.7",
    "--minibatch", "256",
    "--device", "cuda",
    "--critic-device", "cuda",
    "--opponent-device", "cpu",
    "--phase-log"
)

$process = Start-Process `
    -FilePath $python `
    -ArgumentList $arguments `
    -WorkingDirectory $projectRoot `
    -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $runRoot "cube-evidence.stdout.log") `
    -RedirectStandardError (Join-Path $runRoot "cube-evidence.stderr.log") `
    -PassThru

Start-Sleep -Seconds 5
$alive = Get-Process -Id $process.Id -ErrorAction SilentlyContinue
[pscustomobject]@{
    action = "started"
    pid = $process.Id
    alive = [bool]$alive
} | ConvertTo-Json -Compress
if (-not $alive) {
    exit 4
}
