#Requires -Version 7.0
param([string] $VulkanLayerPath = $env:VK_LAYER_PATH)

$ErrorActionPreference = 'Stop'
$settings = @{
    FLUXCOMPUTE_VK_VALIDATION = '1'
    FLUXCOMPUTE_REQUIRE_VULKAN = '1'
    VK_LAYER_VALIDATE_SYNC = '1'
    VK_LOADER_LAYERS_DISABLE = '~implicit~'
}
if ($VulkanLayerPath) { $settings.VK_LAYER_PATH = $VulkanLayerPath }
$previous = @{}

function Test-Cargo([string[]] $Arguments) {
    $validationErrors = [System.Collections.Generic.List[string]]::new()
    & cargo test --locked --workspace @Arguments 2>&1 | ForEach-Object {
        $line = $_.ToString()
        if ($line -match 'Validation Error:|SYNC-HAZARD|VUID-') { $validationErrors.Add($line) }
        Write-Host $line
    }
    if ($LASTEXITCODE -ne 0 -or $validationErrors.Count -gt 0) {
        throw "Cargo test or Vulkan validation failed for $Arguments"
    }
}

Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    foreach ($name in $settings.Keys) {
        $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        Set-Item -LiteralPath "Env:$name" -Value $settings[$name]
    }
    Test-Cargo @('--all-targets', '--', '--nocapture')
    Test-Cargo @('--doc')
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
