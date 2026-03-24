param(
    [int]$Episodes = 10,
    [int]$MaxAttempts = 40,
    [string]$Out = "datasets\local_grasp_raw\can_clean",
    [switch]$KeepExisting
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

if (-not $KeepExisting -and (Test-Path $Out)) {
    Remove-Item -Recurse -Force $Out
}

$recordArgs = @(
    "models\grasp_local\record_local_demos.py",
    "--object", "can",
    "--episodes", "$Episodes",
    "--max-attempts", "$MaxAttempts",
    "--max-time", "2.0",
    "--vision-backend", "sim_state",
    "--quality-mode", "relaxed",
    "--stagnation-timeout", "0.45",
    "--descend-stall-timeout", "0.20",
    "--object-xy-jitter", "0.06",
    "--base-xy-jitter", "0.0",
    "--out", $Out
)

Write-Host "[RUN] Collect tuned can demos -> $Out"
& python @recordArgs

Write-Host "[RUN] Inspect dataset -> $Out"
& python "models\grasp_local\inspect_local_dataset.py" "--src" $Out
