param(
    [ValidateSet("all", "dense", "spatial", "v4", "nnz")]
    [string]$Mode = "all",
    [ValidateSet("native", "avx2", "scalar")]
    [string]$Backend = "native",
    [switch]$NoBurn,
    [string]$JsonOut = "",
    [string]$ExportFixtures = "",
    [switch]$RunParityTests
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Push-Location $RepoRoot
try {
    $prevRustFlags = $env:RUSTFLAGS
    if ($Backend -eq "native") {
        $env:RUSTFLAGS = "-C target-cpu=native"
    }

    if ($RunParityTests) {
        cargo test --release -p cortex-nn --test wave46_fixture_parity
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        if (-not $NoBurn) {
            cargo test --release -p cortex-nn --features burn-ndarray --test wave46_fixture_parity
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
    }

    $cargoArgs = @("run", "--release", "-p", "cortex-nn")
    if (-not $NoBurn) {
        $cargoArgs += @("--features", "burn-ndarray")
    }
    $cargoArgs += @("--example", "wave46_compete", "--", "--mode", $Mode, "--backend", $Backend)
    if ($JsonOut -ne "") {
        $cargoArgs += @("--json-out", $JsonOut)
    }
    if ($ExportFixtures -ne "") {
        $cargoArgs += @("--export-fixtures", $ExportFixtures)
    }

    & cargo @cargoArgs
    exit $LASTEXITCODE
}
finally {
    $env:RUSTFLAGS = $prevRustFlags
    Pop-Location
}
