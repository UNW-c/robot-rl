$ErrorActionPreference = 'Stop'
$sdk = $env:MUJOCO_HOME
if (!$sdk) { $sdk = [Environment]::GetEnvironmentVariable('MUJOCO_HOME', 'User') }
if (!$sdk) { throw 'Set MUJOCO_HOME to the MuJoCo SDK directory.' }

$compiler = Get-Command gcc.exe -CommandType Application
$originalPath = $env:Path
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    # Prefer the compiler's own runtime DLLs for this process only.
    $compilerDir = Split-Path -Parent $compiler.Source
    $env:Path = "$compilerDir;$sdk\bin;$originalPath"
    if (!(Test-Path -LiteralPath 'build')) { New-Item -ItemType Directory -Path 'build' | Out-Null }
    $exe = '.\build\passive_baseline.exe'
    & $compiler.Source -std=c11 -Wall -Wextra -O2 -I "$sdk\include" `
        test/passive_baseline.c "$sdk\bin\mujoco.dll" -o $exe
    if ($LASTEXITCODE -ne 0) { throw "GCC failed: $LASTEXITCODE" }
    & $exe models/bm50_r4/self_rising_bm50.xml models/bm50_r4/self_rising_bm50_peak.xml
    if ($LASTEXITCODE -ne 0) { throw "Baseline failed: $LASTEXITCODE" }
} finally {
    $env:Path = $originalPath
    Pop-Location
}
