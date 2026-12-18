# Standalone Proxy-TV on the saved validation subset, with IoU/geometry every step and configurable mask saving.
[CmdletBinding()]
param(
    [string]$Python = '',
    [Parameter(Mandatory = $true)][string]$SftRunDir,
    [string]$ProxyCheckpoint = '',
    [Parameter(Mandatory = $true)][string]$TargetDir,
    [string]$Device = 'cuda:0',
    [ValidateRange(0, 2147483647)][int]$MaxSamples = 10,
    [ValidateRange(1, 2147483647)][int]$MaxIterations = 150,
    [ValidateRange(1, 2147483647)][int]$SaveEvery = 1,
    [double]$TvWeight = 0.01,
    [double]$BinaryWeight = 0.001,
    [double]$AreaWeight = 0.08,
    [string]$OutputDir = '',
    [bool]$SaveImages = $true,
    [switch]$AllowProxyBasisMismatch,
    [switch]$Run
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$opticsRoot = $repoRoot
if (!$Python) { $Python = 'python' }
$Python = (Get-Command -Name $Python -CommandType Application | Select-Object -First 1).Source
if (!$ProxyCheckpoint) { $ProxyCheckpoint = Join-Path $opticsRoot 'Hopkins_surrogate/models/k8_cnn_default.pt' }
if (!$OutputDir) { $OutputDir = Join-Path $PSScriptRoot ('runs/proxy-tv-trace-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')) }
$OutputDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir)
$logFile = "$OutputDir.log"
if ($Run) {
    foreach ($inputDir in @($SftRunDir, $TargetDir, (Split-Path -Parent $ProxyCheckpoint))) {
        $resolvedInput = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($inputDir).TrimEnd('\', '/')
        if ($OutputDir -eq $resolvedInput -or $OutputDir.StartsWith($resolvedInput + '\', [StringComparison]::OrdinalIgnoreCase) -or
            $resolvedInput.StartsWith($OutputDir.TrimEnd('\', '/') + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Output must be separate from input directories.'
        }
    }
    if ((Test-Path -LiteralPath $logFile) -or
        ((Test-Path -LiteralPath $OutputDir) -and (Get-ChildItem -LiteralPath $OutputDir -Force))) {
        throw 'Output or log already exists. Choose a fresh -OutputDir.'
    }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $OutputDir) | Out-Null
}
$pythonArgs = @('-u', '-m', 'ilt_flowdps.benchmark.trace_proxy_tv',
    '--sft-run-dir', $SftRunDir, '--proxy-checkpoint', $ProxyCheckpoint,
    '--target-dir', $TargetDir, '--device', $Device, '--max-samples', "$MaxSamples",
    '--max-iterations', "$MaxIterations", '--save-every', "$SaveEvery", '--tv-weight', "$TvWeight",
    '--binary-weight', "$BinaryWeight", '--area-weight', "$AreaWeight", '--output', $OutputDir)
if ($SaveImages) { $pythonArgs += '--save-images' }
if ($AllowProxyBasisMismatch) { $pythonArgs += '--allow-proxy-basis-mismatch' }
if ($Run) { $pythonArgs += '--run' }
$previous = @{}
foreach ($key in @('PYTHONPATH','PYTHONDONTWRITEBYTECODE','MPLBACKEND')) {
    $previous[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
}
try {
    $env:PYTHONPATH = @((Join-Path $PSScriptRoot 'src'), (Join-Path $opticsRoot 'Hopkins'),
        (Join-Path $opticsRoot 'Hopkins_surrogate'), (Join-Path $opticsRoot 'ILT')) -join [IO.Path]::PathSeparator
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:MPLBACKEND = 'Agg'
    if ($Run) {
        "Results: $OutputDir"
        "Log: $logFile"
        $oldErrorPreference = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            & $Python @pythonArgs 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $logFile
            $runExitCode = $LASTEXITCODE
        } finally { $ErrorActionPreference = $oldErrorPreference }
    } else {
        & $Python @pythonArgs
        $runExitCode = $LASTEXITCODE
    }
    if ($runExitCode -ne 0) { throw "Proxy-TV trace failed (exit $runExitCode)." }
} finally {
    foreach ($key in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previous[$key], 'Process')
    }
}
