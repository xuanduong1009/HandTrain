param(
    [string]$Objects = "can,milk,bread,lemon",
    [string]$Device = "cuda",
    [string]$Config = "configs\\grasp\\ppo_camera_grasp_strong.json",
    [string]$OutputDir = "outputs\\grasp_ppo\\camera_grasp_strong",
    [switch]$KeepExisting,
    [switch]$RunEndToEndDemo,
    [string]$DemoObject = "can",
    [string]$LocalPolicyDevice = "cpu"
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
if (-not $env:OMP_NUM_THREADS) {
    $env:OMP_NUM_THREADS = "1"
}

$autocurriculum = Join-Path $PSScriptRoot "run_local_aero_vision_autocurriculum.ps1"
$demoScript = Join-Path $PSScriptRoot "run_end_to_end_camera_policy_pick_demo.ps1"

$autoParams = @{
    Objects = $Objects
    Device = $Device
    Config = $Config
    OutputDir = $OutputDir
    CloseChunkUpdates = 24
    InsertChunkUpdates = 24
    OrientChunkUpdates = 32
    CloseMaxUpdates = 192
    InsertMaxUpdates = 192
    OrientMaxUpdates = 256
    CloseSuccessThreshold = 0.80
    CloseHoldThreshold = 0.65
    InsertSuccessThreshold = 0.65
    InsertHoldThreshold = 0.50
    OrientSuccessThreshold = 0.40
    OrientHoldThreshold = 0.30
}

if ($KeepExisting) {
    $autoParams["KeepExisting"] = $true
}

& $autocurriculum @autoParams

$checkpoint = Join-Path $OutputDir "best_eval.pt"
if (-not (Test-Path $checkpoint)) {
    $checkpoint = Join-Path $OutputDir "latest.pt"
}
if (-not (Test-Path $checkpoint)) {
    throw "Could not find best_eval.pt or latest.pt in $OutputDir"
}

Write-Host "[CHECKPOINT] $checkpoint"
Write-Host "[VIEW] python scripts\\view_local_grasp_policy.py --checkpoint $checkpoint --config $Config --reset-phase direct_orient --device $LocalPolicyDevice --camera robot_right_hand_pick_zoom --print-obs"
Write-Host "[EVAL] python models\\grasp_local\\eval_rollouts.py --checkpoint $checkpoint --config $Config --episodes 8 --reset-phase direct_orient --device $LocalPolicyDevice"
Write-Host "[DEMO] powershell -ExecutionPolicy Bypass -File .\\scripts\\run_end_to_end_camera_policy_pick_demo.ps1 -Checkpoint $checkpoint -Object $DemoObject -LocalPolicyDevice $LocalPolicyDevice"

if ($RunEndToEndDemo) {
    & $demoScript -Checkpoint $checkpoint -Object $DemoObject -LocalPolicyDevice $LocalPolicyDevice
}
