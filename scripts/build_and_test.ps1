param(
    [switch]$DisableCuda,
    [string]$CudaArchitectures = "75;80;86;89"
)

$ErrorActionPreference = "Stop"

if ($DisableCuda) {
    $env:CURUST_ENABLE_CUDA = "OFF"
    Write-Host "CuRust: CUDA disabled for this run."
} else {
    $env:CURUST_CUDA_ARCHITECTURES = $CudaArchitectures
}

Write-Host "Running Cargo check and workspace tests..."
cargo test --workspace
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Running hybrid_vector_ops example..."
cargo run -p curust-sdk --example hybrid_vector_ops
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
