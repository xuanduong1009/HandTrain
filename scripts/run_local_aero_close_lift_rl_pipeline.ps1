param(
    [string]$Object = "can",
    [string]$Device = "cpu",
    [string]$ResetPhase = "direct_insert",
    [int]$Updates = 40,
    [string]$Config = "configs\\grasp\\ppo_close_lift_lowdim.json",
    [switch]$KeepExisting
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$configData = Get-Content $Config -Raw | ConvertFrom-Json
$evalMaxTime = [double]$configData.env.max_time

$outputDir = Join-Path "outputs\grasp_ppo" "${Object}_close_lift_${ResetPhase}"

if (-not $KeepExisting) {
    if (Test-Path $outputDir) {
        Remove-Item -Recurse -Force $outputDir
    }
}

Write-Host "[RUN] train local PPO close-lift policy -> $outputDir"
python -u scripts\train_local_grasp_ppo.py `
    --config $Config `
    --output-dir $outputDir `
    --device $Device `
    --object $Object `
    --reset-phase $ResetPhase `
    --updates $Updates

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
    --object $Object `
    --vision-backend sim_state `
    --reset-phase $ResetPhase `
    --warmstart-max-time 1.5 `
    --device $Device

Write-Host "[DONE] local PPO close-lift pipeline complete"
