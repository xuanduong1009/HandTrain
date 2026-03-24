param(
    [string]$Objects = "can",
    [string]$Device = "cuda",
    [string]$Config = "configs\\grasp\\ppo_close_lift_vision_multi.json",
    [string]$OutputDir = "outputs\\grasp_ppo\\vision_pick_curriculum",
    [int]$CloseUpdates = 80,
    [int]$InsertUpdates = 80,
    [int]$OrientUpdates = 60,
    [switch]$KeepExisting
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$pipeline = Join-Path $PSScriptRoot "run_local_aero_close_lift_vision_rl_pipeline.ps1"
if (-not (Test-Path $pipeline)) {
    throw "Missing pipeline script: $pipeline"
}

function Run-Stage {
    param(
        [string]$StageName,
        [string]$ResetPhase,
        [int]$Updates,
        [switch]$Resume
    )
    if ($Updates -le 0) {
        Write-Host "[SKIP] $StageName updates <= 0"
        return
    }
    Write-Host "[CURRICULUM] stage=$StageName reset_phase=$ResetPhase updates=$Updates output=$OutputDir"
    $params = @{
        Objects = $Objects
        Device = $Device
        ResetPhase = $ResetPhase
        Updates = $Updates
        Config = $Config
        OutputDir = $OutputDir
    }
    if ($Resume) {
        $params["KeepExisting"] = $true
    }
    & $pipeline @params
}

Run-Stage -StageName "close" -ResetPhase "direct_close" -Updates $CloseUpdates -Resume:$KeepExisting
Run-Stage -StageName "insert" -ResetPhase "direct_insert" -Updates $InsertUpdates -Resume
Run-Stage -StageName "orient" -ResetPhase "direct_orient" -Updates $OrientUpdates -Resume

$best = Join-Path $OutputDir "best_eval.pt"
$latest = Join-Path $OutputDir "latest.pt"
$checkpoint = if (Test-Path $best) { $best } else { $latest }

Write-Host "[DONE] curriculum complete"
Write-Host "[CHECKPOINT] $checkpoint"
Write-Host "[NEXT] local policy viewer:"
Write-Host "python scripts\\view_local_grasp_policy.py --checkpoint $checkpoint --config $Config --reset-phase direct_orient --device $Device --print-obs"
Write-Host "[NOTE] end-to-end policy_pick still uses the newer direct approach stack before local handoff; validate the local skill first."
