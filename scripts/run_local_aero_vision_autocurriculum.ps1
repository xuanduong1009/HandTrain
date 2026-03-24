param(
    [string]$Objects = "can,milk,bread,lemon",
    [string]$Device = "cuda",
    [string]$Config = "configs\\grasp\\ppo_close_lift_vision_pc.json",
    [string]$OutputDir = "outputs\\grasp_ppo\\vision_autocurriculum",
    [int]$CloseChunkUpdates = 20,
    [int]$InsertChunkUpdates = 20,
    [int]$OrientChunkUpdates = 20,
    [int]$CloseMaxUpdates = 160,
    [int]$InsertMaxUpdates = 160,
    [int]$OrientMaxUpdates = 200,
    [double]$CloseSuccessThreshold = 0.75,
    [double]$CloseHoldThreshold = 0.60,
    [double]$InsertSuccessThreshold = 0.60,
    [double]$InsertHoldThreshold = 0.45,
    [double]$OrientSuccessThreshold = 0.35,
    [double]$OrientHoldThreshold = 0.25,
    [switch]$KeepExisting
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$pipeline = Join-Path $PSScriptRoot "run_local_aero_close_lift_vision_rl_pipeline.ps1"
$historyPath = Join-Path $OutputDir "history.jsonl"

function Get-LatestEvalMetrics {
    if (-not (Test-Path $historyPath)) {
        return $null
    }
    $lines = Get-Content $historyPath -Tail 400
    [array]::Reverse($lines)
    foreach ($line in $lines) {
        if ([string]::IsNullOrWhiteSpace($line)) {
            continue
        }
        $obj = $line | ConvertFrom-Json
        if ($null -ne $obj.eval_success_rate) {
            return $obj
        }
    }
    return $null
}

function Invoke-StageLoop {
    param(
        [string]$StageName,
        [string]$ResetPhase,
        [int]$ChunkUpdates,
        [int]$MaxUpdates,
        [double]$SuccessThreshold,
        [double]$HoldThreshold,
        [bool]$ResumeExisting
    )
    if ($ChunkUpdates -le 0 -or $MaxUpdates -le 0) {
        Write-Host "[SKIP] stage=$StageName invalid chunk/max updates"
        return
    }
    $spent = 0
    $resume = $ResumeExisting
    while ($spent -lt $MaxUpdates) {
        $remaining = $MaxUpdates - $spent
        $updates = [Math]::Min($ChunkUpdates, $remaining)
        Write-Host "[AUTO] stage=$StageName reset_phase=$ResetPhase updates=$updates spent=$spent/$MaxUpdates"
        $params = @{
            Objects = $Objects
            Device = $Device
            ResetPhase = $ResetPhase
            Updates = $updates
            Config = $Config
            OutputDir = $OutputDir
        }
        if ($resume) {
            $params["KeepExisting"] = $true
        }
        & $pipeline @params
        $spent += $updates
        $resume = $true

        $metrics = Get-LatestEvalMetrics
        if ($null -eq $metrics) {
            Write-Host "[AUTO] stage=$StageName no eval metrics yet; continuing"
            continue
        }

        $success = [double]$metrics.eval_success_rate
        $hold = [double]$metrics.eval_hold_rate
        $avgReturn = [double]$metrics.eval_avg_return
        $update = [int]$metrics.update
        Write-Host "[AUTO] stage=$StageName update=$update eval_success=$success eval_hold=$hold eval_return=$avgReturn"
        if ($success -ge $SuccessThreshold -and $hold -ge $HoldThreshold) {
            Write-Host "[AUTO] stage=$StageName passed thresholds"
            return
        }
    }
    Write-Host "[AUTO] stage=$StageName reached max updates without passing thresholds"
}

Invoke-StageLoop -StageName "close" -ResetPhase "direct_close" -ChunkUpdates $CloseChunkUpdates -MaxUpdates $CloseMaxUpdates -SuccessThreshold $CloseSuccessThreshold -HoldThreshold $CloseHoldThreshold -ResumeExisting:$KeepExisting
Invoke-StageLoop -StageName "insert" -ResetPhase "direct_insert" -ChunkUpdates $InsertChunkUpdates -MaxUpdates $InsertMaxUpdates -SuccessThreshold $InsertSuccessThreshold -HoldThreshold $InsertHoldThreshold -ResumeExisting:$true
Invoke-StageLoop -StageName "orient" -ResetPhase "direct_orient" -ChunkUpdates $OrientChunkUpdates -MaxUpdates $OrientMaxUpdates -SuccessThreshold $OrientSuccessThreshold -HoldThreshold $OrientHoldThreshold -ResumeExisting:$true

$best = Join-Path $OutputDir "best_eval.pt"
$latest = Join-Path $OutputDir "latest.pt"
$checkpoint = if (Test-Path $best) { $best } else { $latest }

Write-Host "[DONE] auto curriculum complete"
Write-Host "[CHECKPOINT] $checkpoint"
Write-Host "[TENSORBOARD] tensorboard --logdir $OutputDir\\tb"
Write-Host "[VIEW] python scripts\\view_local_grasp_policy.py --checkpoint $checkpoint --config $Config --reset-phase direct_orient --device $Device --print-obs"
