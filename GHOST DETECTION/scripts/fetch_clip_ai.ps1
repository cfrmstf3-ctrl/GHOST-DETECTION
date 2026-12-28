<#
.SYNOPSIS
    Ghost Detection Pro — puts the ready-made AI that watches the clips (ai_engine\clip_ai.py) into clip_ai\.

    Program: llama.cpp b13723 (MIT). Model: MiniCPM-V 4.6 by OpenBMB (Apache-2.0). Both come from their official pages, and
    every file is compared with its known SHA-256. About 1.7 GB are downloaded once and kept in dist\_build_cache.

.EXAMPLE
    .\scripts\fetch_clip_ai.ps1
#>

param(
    [string]$Cache = ""
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Target = Join-Path $Root "clip_ai"
if (-not $Cache) { $Cache = Join-Path $Root "dist\_build_cache" }
New-Item -ItemType Directory -Force -Path $Cache, $Target | Out-Null

$Llama = "https://github.com/ggml-org/llama.cpp/releases/download/b13723"
$Model = "https://huggingface.co/openbmb/MiniCPM-V-4.6-gguf/resolve/ac0c3e0252360919973176bf63a2dbffdc67d6bd"
$Downloads = @{
    "llama-b13723-bin-win-vulkan-x64.zip" = @("$Llama/llama-b13723-bin-win-vulkan-x64.zip", "739307E99597EFA807D3690D4A3EAD65D5A2239006B55F6073B507B4A58776A0")
    "MiniCPM-V-4_6-Q4_K_M.gguf"           = @("$Model/MiniCPM-V-4_6-Q4_K_M.gguf", "6B0C74962C44BC6BF4B655B9B02C13EDA9D5A0491543AE976D1AC18E4B7892E2")
    "mmproj-model-f16.gguf"               = @("$Model/mmproj-model-f16.gguf", "CA931D861D0801D9003E50697CD764721A334107C0E0415A51168EE1938462DE")
}
# Made here from mmproj-model-f16.gguf: 8 bits instead of 16 where that is possible, a third smaller
$EyesHash = "9802D189CE73BB347746C5063053750DFBBD8C81B44E9015F8593AF59058EDA3"
$Programs = @(
    "llama-server.exe", "llama-server-impl.dll", "llama-common.dll", "llama.dll", "mtmd.dll", "ggml.dll", "ggml-base.dll", "ggml-vulkan.dll",
    "ggml-cpu-*.dll", "libomp.dll"
)

function Test-Sum([string]$File, [string]$Sum) {
    return (Test-Path $File) -and (Get-FileHash $File -Algorithm SHA256).Hash -eq $Sum
}

foreach ($name in $Downloads.Keys) {
    $file, $url, $sum = (Join-Path $Cache $name), $Downloads[$name][0], $Downloads[$name][1]
    if (Test-Sum $file $sum) { continue }
    Write-Host "Downloading $name ..." -ForegroundColor Yellow
    Invoke-WebRequest -Uri $url -OutFile "$file.part" -UseBasicParsing
    if (-not (Test-Sum "$file.part" $sum)) {
        Remove-Item "$file.part" -Force
        throw "$name is not the expected file (SHA-256 differs). Nothing was changed."
    }
    Move-Item "$file.part" $file -Force
}

$Unpacked = Join-Path $Cache "llama-b13723"
if (Test-Path $Unpacked) { Remove-Item -Recurse -Force $Unpacked }
Expand-Archive -Path (Join-Path $Cache "llama-b13723-bin-win-vulkan-x64.zip") -DestinationPath $Unpacked
Get-ChildItem -Path $Target -File | Where-Object { $_.Extension -in ".dll", ".exe" } | Remove-Item -Force
foreach ($pattern in $Programs) { Copy-Item -Path (Join-Path $Unpacked $pattern) -Destination $Target -Force }
Copy-Item -Path (Join-Path $Unpacked "LICENSE-LLVM-OpenMP") -Destination $Target -Force

Copy-Item -Path (Join-Path $Cache "MiniCPM-V-4_6-Q4_K_M.gguf") -Destination (Join-Path $Target "model.gguf") -Force
$Eyes = Join-Path $Target "mmproj.gguf"
if (-not (Test-Sum $Eyes $EyesHash)) {
    & (Join-Path $Unpacked "llama-quantize.exe") (Join-Path $Cache "mmproj-model-f16.gguf") $Eyes Q8_0
    if ($LASTEXITCODE -ne 0) { throw "llama-quantize.exe failed with exit code $LASTEXITCODE" }
    if (-not (Test-Sum $Eyes $EyesHash)) { throw "mmproj.gguf differs from the one that was measured." }
}
$sizeMb = [Math]::Round((Get-ChildItem $Target -File | Measure-Object Length -Sum).Sum / 1MB)
Write-Host "clip_ai\ is ready ($sizeMb MB)." -ForegroundColor Green
