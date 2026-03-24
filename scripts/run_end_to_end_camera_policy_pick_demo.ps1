param(
    [string]$Checkpoint = "",
    [string]$Object = "can",
    [string]$LocalPolicyDevice = "cpu",
    [string]$VisionBackend = "segmentation",
    [string]$VisionHeadCamera = "robot_head_pick_zoom",
    [string]$VisionHandCamera = "robot_right_hand_pick_zoom",
    [string]$ViewerCamera = "overview",
    [double]$MaxTime = 45.0,
    [switch]$Headless,
    [switch]$PrintOnly
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
if (-not $env:OMP_NUM_THREADS) {
    $env:OMP_NUM_THREADS = "1"
}

if ([string]::IsNullOrWhiteSpace($Checkpoint)) {
    $defaultBest = "outputs\grasp_ppo\camera_grasp_strong\best_eval.pt"
    $defaultLatest = "outputs\grasp_ppo\camera_grasp_strong\latest.pt"
    if (Test-Path $defaultBest) {
        $Checkpoint = $defaultBest
    } elseif (Test-Path $defaultLatest) {
        $Checkpoint = $defaultLatest
    } else {
        Write-Host "[BOOTSTRAP] no strong checkpoint found; generating a minimal local checkpoint first"
        python scripts\ensure_runtime_assets.py --skip-yolo --device $LocalPolicyDevice --bootstrap-updates 1
        if (Test-Path $defaultBest) {
            $Checkpoint = $defaultBest
        } elseif (Test-Path $defaultLatest) {
            $Checkpoint = $defaultLatest
        } else {
            throw "No checkpoint provided and no default strong checkpoint found under outputs\grasp_ppo\camera_grasp_strong."
        }
    }
}

$argsList = @(
    "demo_pick_table_object.py",
    "--object", $Object,
    "--pick-mode", "policy_pick",
    "--local-policy-checkpoint", $Checkpoint,
    "--local-policy-device", $LocalPolicyDevice,
    "--vision-backend", $VisionBackend,
    "--vision-head-camera", $VisionHeadCamera,
    "--vision-hand-camera", $VisionHandCamera,
    "--camera", $ViewerCamera,
    "--max-time", "$MaxTime",
    "--enable-env-contacts"
)

if ($Headless) {
    $argsList += "--headless"
}

Write-Host "[RUN] python $($argsList -join ' ')"
if (-not $PrintOnly) {
    python @argsList
}
