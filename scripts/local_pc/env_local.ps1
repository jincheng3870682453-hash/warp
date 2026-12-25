# Workspace-local cache & temp paths so experiments never write to C:.
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$CacheRoot = Join-Path $RepoRoot ".cache"
$dirs = @(
    $CacheRoot,
    (Join-Path $CacheRoot "tmp"),
    (Join-Path $CacheRoot "pip"),
    (Join-Path $CacheRoot "matplotlib"),
    (Join-Path $CacheRoot "torch"),
    (Join-Path $CacheRoot "hf")
)
foreach ($d in $dirs) { New-Item -ItemType Directory -Force -Path $d | Out-Null }

$env:TMP = Join-Path $CacheRoot "tmp"
$env:TEMP = $env:TMP
$env:TMPDIR = $env:TMP
$env:PIP_CACHE_DIR = Join-Path $CacheRoot "pip"
$env:MPLCONFIGDIR = Join-Path $CacheRoot "matplotlib"
$env:TORCH_HOME = Join-Path $CacheRoot "torch"
$env:HF_HOME = Join-Path $CacheRoot "hf"
$env:XDG_CACHE_HOME = $CacheRoot
$env:PYTHONDONTWRITEBYTECODE = "1"
