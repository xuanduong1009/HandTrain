param(
    [string]$Objects = "can,milk,bread,lemon",
    [string]$Device = "cuda",
    [string]$ResetPhase = "direct_close",
    [int]$Updates = 30,
    [string]$Config = "configs\\grasp\\ppo_close_lift_vision_multi.json",
    [string]$OutputDir = "",
    [switch]$KeepExisting
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$configData = Get-Content $Config -Raw | ConvertFrom-Json
$evalMaxTime = [double]$configData.env.max_time

$sanitizedObjects = (($Objects -replace "[^A-Za-z0-9,_-]", "").Trim(",") -replace ",", "_")
if ([string]::IsNullOrWhiteSpace($sanitizedObjects)) {
    $sanitizedObjects = "multi"
}
if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $outputDir = Join-Path "outputs\grasp_ppo" "${sanitizedObjects}_close_lift_vision_${ResetPhase}"
} else {
    $outputDir = $OutputDir
}

if (-not $KeepExisting) {
    if (Test-Path $outputDir) {
        Remove-Item -Recurse -Force $outputDir
    }
}

Write-Host "[RUN] train local vision PPO close-lift policy -> $outputDir"
$trainArgs = @(
    "-u",
    "scripts\train_local_grasp_ppo.py",
    "--config", $Config,
    "--output-dir", $outputDir,
    "--device", $Device,
    "--object", $Objects,
    "--reset-phase", $ResetPhase,
    "--updates", $Updates
)
$resumeCheckpoint = Join-Path $outputDir "latest.pt"
if ($KeepExisting -and (Test-Path $resumeCheckpoint)) {
    Write-Host "[RUN] resume checkpoint -> $resumeCheckpoint"
    $trainArgs += @("--resume", $resumeCheckpoint)
}
python @trainArgs

$checkpoint = Join-Path $outputDir "best_eval.pt"
if (-not (Test-Path $checkpoint)) {
    $checkpoint = Join-Path $outputDir "latest.pt"
}

Write-Host "[RUN] quick rollout eval -> $checkpoint"
python -u models\grasp_local\eval_rollouts.py `
    --checkpoint $checkpoint `
    --config $Config `
    --episodes 4 `
    --max-time $evalMaxTime `
    --reset-phase $ResetPhase `
    --device $Device

Write-Host "[DONE] local vision PPO close-lift pipeline complete"
