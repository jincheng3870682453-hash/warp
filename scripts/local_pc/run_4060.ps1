# Run 4060-calibrated experiments after setup_windows.ps1.
# Examples:
#   powershell -ExecutionPolicy Bypass -File scripts\local_pc\run_4060.ps1 -Preset quick
#   powershell -ExecutionPolicy Bypass -File scripts\local_pc\run_4060.ps1 -Preset full
#   powershell -ExecutionPolicy Bypass -File scripts\local_pc\run_4060.ps1 -Preset quick -CpuRepro

param(
    [ValidateSet("smoke", "quick", "full", "expanded")][string]$Preset = "quick",
    [int]$Workers = 4,
    [switch]$SkipBench,
    [switch]$CpuRepro,
    [switch]$TrainMnistCnn
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RepoRoot
. (Join-Path $PSScriptRoot "env_local.ps1")
$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) { $VenvPy = "python" }

$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"

Write-Host "==> [1/2] GPU benchmark on this exact 4060 (measures ms/step and estimates grid ETA)" -ForegroundColor Cyan
if (-not $SkipBench) {
    & $VenvPy -m research.physics.visual_phase_crystallization --bench --device cuda --amp
}

Write-Host "==> [2/2] Visual crystallization & nucleation grid: preset=$Preset (bf16 AMP on CUDA, auto-resume)" -ForegroundColor Cyan
& $VenvPy -m research.physics.visual_phase_crystallization --preset $Preset --device cuda --amp --resume --workers $Workers
if ($LASTEXITCODE -ne 0) { throw "Visual phase grid failed." }

if ($CpuRepro) {
    Write-Host "==> CPU linear-phase reproduction on i5-12400F (5 workers x 1 thread)" -ForegroundColor Cyan
    $env:OMP_NUM_THREADS = "1"
    $env:MKL_NUM_THREADS = "1"
    & $VenvPy -m research.physics.jepa_phase_physics --part forces,random_base,crystal,nucleation `
        --workers 5 --mp-context spawn `
        --ckpt-dir results/phase_ckpts --out-dir results/local_cpu_repro
}

if ($TrainMnistCnn) {
    Write-Host "==> MNIST CNN-JEPA on 4060 (downloads MNIST into ./data on first run)" -ForegroundColor Cyan
    & $VenvPy -m research.vision.real_image_jepa_cnn --device cuda --amp --epochs 20 --data-dir data
}

Write-Host "All requested runs finished. Results are under results\visual_phase\ and results\" -ForegroundColor Green
