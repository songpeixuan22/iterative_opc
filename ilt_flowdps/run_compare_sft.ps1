# Original RF EMA, SFT EMA, and standalone Proxy-TV (fixed 150 Adam steps).
[CmdletBinding()]
param(
    [string]$Python = '',
    [Parameter(Mandatory = $true)][string]$SftRunDir,
    [string]$OriginalCheckpoint = '',
    [string]$SftCheckpoint = '',
    [string]$ProxyCheckpoint = '',
    [Parameter(Mandatory = $true)][string]$TargetDir,
    [string]$Device = 'cuda:0',
    [ValidateNotNullOrEmpty()]
    [ValidateSet('original', 'sft', 'proxy-tv')]
    [string[]]$Methods = @('original', 'sft', 'proxy-tv'),
    [ValidateRange(0, 2147483647)][int]$FlowSteps = 0,
    [ValidateRange(0, 2147483647)][int]$InnerSteps = 0,
    [string]$ReuseResultsDir = '',
    [Parameter(HelpMessage = 'Validation pairs per model: default 10; 0 uses the full saved split.')]
    [ValidateRange(0, 2147483647)][int]$MaxSamples = 10,
    [string]$OutputDir = '',
    [ValidateRange(1, 2147483647)][int]$ReportEvery = 1,
    [bool]$SaveImages = $true,
    [switch]$AllowProxyBasisMismatch,
    [switch]$Run
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$opticsRoot = $repoRoot
$Methods = @($Methods | ForEach-Object { $_.ToLowerInvariant() })
if (@($Methods | Sort-Object -Unique).Count -ne $Methods.Count) { throw 'Pass each method once in -Methods.' }
if (!$Python) { $Python = 'python' }
$Python = (Get-Command -Name $Python -CommandType Application | Select-Object -First 1).Source
if (!$OriginalCheckpoint) { $OriginalCheckpoint = Join-Path $PSScriptRoot 'checkpoints/rf_latest.pt' }
if (!$SftCheckpoint) { $SftCheckpoint = Join-Path $SftRunDir 'best.pt' }
if (!$ProxyCheckpoint) { $ProxyCheckpoint = Join-Path $opticsRoot 'Hopkins_surrogate/models/k8_cnn_default.pt' }
if (!$OutputDir) { $OutputDir = Join-Path $PSScriptRoot ('runs/compare-sft-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')) }
$OutputDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir)
$logFile = "$OutputDir.log"
if ($Run) {
    $protectedDirs = @($SftRunDir, $TargetDir, (Split-Path -Parent $OriginalCheckpoint),
        (Split-Path -Parent $SftCheckpoint), (Split-Path -Parent $ProxyCheckpoint))
    if ($ReuseResultsDir) { $protectedDirs += $ReuseResultsDir }
    foreach ($inputDir in $protectedDirs) {
        $resolvedInput = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($inputDir).TrimEnd('\', '/')
        if ($OutputDir -eq $resolvedInput -or $OutputDir.StartsWith($resolvedInput + '\', [StringComparison]::OrdinalIgnoreCase) -or
            $resolvedInput.StartsWith($OutputDir.TrimEnd('\', '/') + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Output must be separate from input and reused-result directories.'
        }
    }
    if ((Test-Path -LiteralPath $logFile) -or
        ((Test-Path -LiteralPath $OutputDir) -and (Get-ChildItem -LiteralPath $OutputDir -Force))) {
        throw 'Output or log already exists. Choose a fresh -OutputDir.'
    }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $OutputDir) | Out-Null
}
$pythonArgs = @('-u', '-m', 'ilt_flowdps.benchmark.compare_sft',
    '--sft-run-dir', $SftRunDir, '--original-checkpoint', $OriginalCheckpoint,
    '--sft-checkpoint', $SftCheckpoint, '--proxy-checkpoint', $ProxyCheckpoint,
    '--target-dir', $TargetDir, '--device', $Device, '--max-samples', "$MaxSamples",
    '--output', $OutputDir, '--report-every', "$ReportEvery", '--flow-steps', "$FlowSteps", '--inner-steps', "$InnerSteps")
$pythonArgs += '--methods'
$pythonArgs += $Methods
if ($ReuseResultsDir) { $pythonArgs += @('--reuse-results-dir', $ReuseResultsDir) }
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
    if ($runExitCode -ne 0) { throw "Comparison failed (exit $runExitCode)." }
} finally {
    foreach ($key in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previous[$key], 'Process')
    }
}
