# Ghost Detection Pro — Automated Quality, Static Check & Release Acceptance Runner
$ErrorActionPreference = "Stop"
$AppRoot = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $AppRoot "runtime\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }

Write-Host "=== 1. Python Syntax & Bytecode Compilation Check ===" -ForegroundColor Cyan
& $Py -m compileall -q (Join-Path $AppRoot "ai_engine") (Join-Path $AppRoot "scripts")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 2. Optional Ruff Static Analysis ===" -ForegroundColor Cyan
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$hasRuff = $false
try {
    & $Py -c "import ruff" 2>$null
    if ($LASTEXITCODE -eq 0) { $hasRuff = $true }
} catch {}
$ErrorActionPreference = $prevEap

if ($hasRuff) {
    & $Py -m ruff check (Join-Path $AppRoot "ai_engine\version.py") `
        (Join-Path $AppRoot "ai_engine\auth_rbac.py") `
        (Join-Path $AppRoot "ai_engine\license_manager.py") `
        (Join-Path $AppRoot "ai_engine\backup_restore.py") `
        (Join-Path $AppRoot "ai_engine\update_manager.py") `
        (Join-Path $AppRoot "ai_engine\health_monitor.py") `
        (Join-Path $AppRoot "ai_engine\calibration_advisor.py") `
        (Join-Path $AppRoot "ai_engine\fleet_manager.py") `
        (Join-Path $AppRoot "ai_engine\video_lab.py") `
        (Join-Path $AppRoot "ai_engine\server.py") `
        (Join-Path $AppRoot "ai_engine\routers")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "ruff kurulu degil (opsiyonel); compileall ile devam edildi." -ForegroundColor Yellow
}

$Tests = @(
    "ai_engine\test_v2_architecture.py",
    "ai_engine\test_v21_product.py",
    "ai_engine\test_v21_fast_rule.py",
    "ai_engine\test_accuracy_pipeline.py",
    "ai_engine\test_v23_platform.py",
    "ai_engine\test_v24_live_feedback.py",
    "ai_engine\test_v25_own_items.py",
    "ai_engine\test_v26_clip_ai.py",
    "ai_engine\test_v26_every_theft.py",
    "ai_engine\test_v26_private_pictures.py",
    "ai_engine\test_v26_camera_trial.py",
    "ai_engine\test_v26_kvkk.py",
    "ai_engine\test_v26_licence.py",
    "ai_engine\test_retail_advanced.py",
    "ai_engine\test_object_tracker.py",
    "ai_engine\test_multi_thief.py",
    "ai_engine\test_detection_boosters.py",
    "ai_engine\test_bottlenecks.py",
    "ai_engine\test_pilot_store_features.py",
    "scripts\windows_acceptance_check.py"
)

foreach ($t in $Tests) {
    Write-Host "=== Running $t ===" -ForegroundColor Cyan
    & $Py (Join-Path $AppRoot $t)
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $t (exit $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

Write-Host "`nALL QUALITY, PLATFORM & WINDOWS ACCEPTANCE CHECKS PASSED!" -ForegroundColor Green
