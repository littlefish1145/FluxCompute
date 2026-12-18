#Requires -Version 7.0
param(
    [ValidateRange(1, 1000000000)] [int] $Elements = 10000000,
    [ValidateRange(1, 10000)] [int] $Samples = 51,
    [switch] $Cuda,
    [string] $OutputPath = (Join-Path $PSScriptRoot 'baseline.json')
)

$ErrorActionPreference = 'Stop'
$OutputPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputPath)
$root = Split-Path -Parent $PSScriptRoot
$settings = @{
    FLUXCOMPUTE_BENCH_TSV = '1'
    FLUXCOMPUTE_VK_VALIDATION = $null
    VK_INSTANCE_LAYERS = $null
    VK_LOADER_LAYERS_DISABLE = '~implicit~,*validation*'
}
$previous = @{}
$invariant = [Globalization.CultureInfo]::InvariantCulture

function Measure-Benchmark([string] $Name, [string[]] $Arguments) {
    $cases = [ordered]@{}
    $configuration = [System.Collections.Generic.List[string]]::new()
    & cargo bench --locked --bench $Name @Arguments | ForEach-Object {
        $fields = $_ -split "`t"
        if ($fields[0] -in 'FLUX_SAMPLE', 'FLUX_COUNTER') {
            $case = $fields[1]
            $metric = $fields[2]
            if (!$cases.Contains($case)) { $cases[$case] = [ordered]@{} }
            if ($cases[$case].Contains($metric)) { throw "Duplicate metric $Name/$case/$metric" }
            $cases[$case][$metric] = if ($fields[0] -eq 'FLUX_SAMPLE') {
                [ordered]@{
                    samples = [int]$fields[3]
                    p50 = [double]::Parse($fields[4], $invariant)
                    p95 = [double]::Parse($fields[5], $invariant)
                    min = [double]::Parse($fields[6], $invariant)
                    max = [double]::Parse($fields[7], $invariant)
                }
            } else {
                [double]::Parse($fields[3], $invariant)
            }
        } else {
            if ($_ -match '\| .*samples|^FP16=') { $configuration.Add($_) }
            Write-Host $_
        }
    }
    if ($LASTEXITCODE -ne 0 -or $cases.Count -eq 0) { throw "Benchmark failed for $Name" }
    return [ordered]@{ configuration = $configuration; cases = $cases }
}

Push-Location -LiteralPath $root
try {
    foreach ($name in $settings.Keys) {
        $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        if ($null -eq $settings[$name]) {
            Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
        } else {
            Set-Item -LiteralPath "Env:$name" -Value $settings[$name]
        }
    }

    $files = @('Cargo.toml', 'Cargo.lock') + @(
        Get-ChildItem -File -Recurse src, macros, shaders, benches |
            ForEach-Object { [IO.Path]::GetRelativePath($root, $_.FullName).Replace('\', '/') }
    )
    $manifest = ($files | Sort-Object -CaseSensitive | ForEach-Object {
        "$((Get-FileHash -LiteralPath $_).Hash.ToLowerInvariant()) $_"
    }) -join "`n"
    $sha = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData(
        [Text.Encoding]::UTF8.GetBytes($manifest)
    )).ToLowerInvariant()

    $commit = $null
    if (Get-Command git -ErrorAction SilentlyContinue) {
        $head = & git rev-parse --verify HEAD 2>$null
        if ($LASTEXITCODE -eq 0) { $commit = $head }
    }
    $arguments = @('--', "$Elements", "$Samples")
    if ($Cuda) { $arguments += '--cuda' }
    $baseline = [ordered]@{
        schema_version = 1
        measured_at_utc = [DateTime]::UtcNow.ToString('o')
        source = [ordered]@{
            git_head = $commit
            benchmark_source_sha256 = $sha
        }
        environment = [ordered]@{
            os = [Environment]::OSVersion.VersionString
            rustc = (& rustc -V)
            validation_enabled = $false
        }
        vector_add_input = [ordered]@{
            elements = $Elements
            dtype = 'f32'
            measured_samples = $Samples
            warmup_samples = 5
            cuda_driver_comparison = [bool]$Cuda
        }
        vector_add = (Measure-Benchmark vector_add $arguments)
        submission_modes = (Measure-Benchmark submission_modes @())
    }
    $baseline | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $OutputPath -Encoding utf8
    Write-Host "Wrote $OutputPath"
} finally {
    foreach ($name in $previous.Keys) {
        if ($null -eq $previous[$name]) {
            Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
        } else {
            Set-Item -LiteralPath "Env:$name" -Value $previous[$name]
        }
    }
    Pop-Location
}
