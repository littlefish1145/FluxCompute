#Requires -Version 7.0
param([string] $Python = 'python')

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$target = Join-Path $root 'target'
$build = Join-Path $target 'torch-flux'
$package = Join-Path $PSScriptRoot 'torch_flux'

$torch = & $Python -c 'import pathlib, struct, sys, torch; assert sys.platform == "win32" and sys.version_info[:2] == (3, 12) and struct.calcsize("P") == 8 and torch.__version__ == "2.9.1+cu128", (sys.version, torch.__version__); print(pathlib.Path(torch.__file__).parent)'
if ($LASTEXITCODE -ne 0) { throw 'CPython 3.12 x64 and the pinned PyTorch 2.9.1+cu128 wheel are required' }

$compiler = (Get-Command cl.exe -ErrorAction Stop).Source
& cargo build --locked --release --manifest-path (Join-Path $root 'Cargo.toml') --target-dir $target -p fluxcompute-ffi
if ($LASTEXITCODE -ne 0) { throw 'FluxCompute Rust library build failed' }

[void][IO.Directory]::CreateDirectory($build)
Push-Location -LiteralPath $build
try {
    $flags = @(
        '/nologo', '/std:c++17', '/EHsc', '/MD', '/O2', '/bigobj', '/utf-8', '/LD',
        "/I$torch/include", "/I$root/crates/fluxcompute-ffi/include",
        (Join-Path $PSScriptRoot 'cpp/backend.cpp'), "/Fe$build/torch_flux_native.dll",
        '/link', "/LIBPATH:$torch/lib", 'torch_cpu.lib', 'c10.lib',
        (Join-Path $target 'release/fluxcompute_ffi.dll.lib')
    )
    & $compiler @flags
    if ($LASTEXITCODE -ne 0) { throw 'FluxCompute ATen adapter build failed' }
    Copy-Item -LiteralPath (Join-Path $target 'release/fluxcompute_ffi.dll') -Destination $package
    Copy-Item -LiteralPath (Join-Path $build 'torch_flux_native.dll') -Destination $package
} finally {
    Pop-Location
}
