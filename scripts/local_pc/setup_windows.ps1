# One-click Windows setup for WARP / JEPA phase experiments on RTX 4060.
# Usage (in PowerShell, from anywhere):
#   powershell -ExecutionPolicy Bypass -File <repo>\scripts\local_pc\setup_windows.ps1
# Optional: -Cuda cu121 (if cu124 has issues) or -SkipTests

param(
    [string]$Cuda = "cu124",
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RepoRoot
. (Join-Path $PSScriptRoot "env_local.ps1")
Write-Host "==> Repo root: $RepoRoot (caches kept inside repo)" -ForegroundColor Cyan

# Prefer workspace-bundled Python 3.11, then py launcher, then python on PATH.
$PyCmd = $null
$PyArgs = @()
$LocalPy311 = Join-Path $RepoRoot "runtime\python311\python.exe"
if (Test-Path $LocalPy311) { $PyCmd = $LocalPy311 }
elseif (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.11 --version 2>$null
    if ($LASTEXITCODE -eq 0) { $PyCmd = "py"; $PyArgs = @("-3.11") }
}
if (-not $PyCmd) {
    if (-not $PyCmd) {
    $PyCmd = "python"
    Write-Host "Using 'python' on PATH. Recommended: Python 3.11 (64-bit)." -ForegroundColor Yellow
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "==> Creating virtual environment .venv" -ForegroundColor Cyan
    if ($PyArgs.Count -gt 0) { & $PyCmd @PyArgs -m venv .venv } else { & $PyCmd -m venv .venv }
}
$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"

Write-Host "==> Upgrading pip" -ForegroundColor Cyan
& $VenvPy -m pip install --upgrade pip

Write-Host "==> Installing PyTorch + torchvision from CUDA index ($Cuda)" -ForegroundColor Cyan
& $VenvPy -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$Cuda"
if ($LASTEXITCODE -ne 0) {
    throw "PyTorch CUDA install failed. Try re-running with -Cuda cu121 or check network/proxy."
}

Write-Host "==> Installing numpy / scipy / scikit-learn / matplotlib" -ForegroundColor Cyan
& $VenvPy -m pip install -r requirements-local.txt

Write-Host "==> Checking CUDA availability and GPU" -ForegroundColor Cyan
& $VenvPy -c "import torch, torchvision; print('torch:', torch.__version__, 'cuda:', torch.version.cuda); print('cuda available:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'); x=torch.randn(2048,2048,device='cuda' if torch.cuda.is_available() else 'cpu'); print('matmul ok:', float((x@x).sum()))"

if (-not $SkipTests) {
    Write-Host "==> Running unit tests (CPU; ~30s)" -ForegroundColor Cyan
    $env:OMP_NUM_THREADS = "2"
    $env:MKL_NUM_THREADS = "2"
    & $VenvPy -m unittest discover -s tests -p "test_*.py" -v
    if ($LASTEXITCODE -ne 0) { throw "Unit tests failed." }
    & $VenvPy -m research.cawm.verify_p1
    & $VenvPy -m research.cawm.verify_p2
}

Write-Host ""
Write-Host "Setup complete! Next commands (PowerShell):" -ForegroundColor Green
Write-Host "  cd `"$RepoRoot`"" -ForegroundColor White
Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor White
Write-Host "  python -m research.physics.visual_phase_crystallization --bench --device cuda --amp" -ForegroundColor White
Write-Host "  powershell -ExecutionPolicy Bypass -File scripts\local_pc\run_4060.ps1 -Preset quick" -ForegroundColor White
