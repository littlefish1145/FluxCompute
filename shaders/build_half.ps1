$ErrorActionPreference = 'Stop'
foreach ($variant in 'generic','cooperative','blocked') {
    $argsList = @('-V','--target-env','vulkan1.2','-Os')
    if ($variant -eq 'blocked') { $argsList += '-DBLOCK32=1' }
    if ($variant -ne 'generic') { $argsList += '-DCOOPERATIVE=1' }
    $dest = Join-Path $PSScriptRoot "half_gemm_$variant.spv"
    & glslangValidator @argsList "$PSScriptRoot/half_gemm.comp" -o $dest
    if ($LASTEXITCODE) { throw 'GLSL compilation failed' }
    & spirv-val --target-env vulkan1.2 $dest
    if ($LASTEXITCODE) { throw 'SPIR-V validation failed' }
}
