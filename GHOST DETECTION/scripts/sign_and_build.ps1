<#
.SYNOPSIS
  Ghost Detection Pro — Signed Windows Release Builder (Eliminates SmartScreen Warning).
.DESCRIPTION
  Signs native binaries (`core_engine.exe`, `updater_service.exe`, `ghost_native_core.dll`)
  and builds + signs the final Inno Setup installer using an EV/OV USB Token, Certum Cloud
  SimplySign, or PFX certificate, then outputs `SHA256SUMS.txt`.

  Examples:
    # Auto-pick installed EV/OV USB Token or Certum SimplySign cert from Windows Cert Store:
    .\sign_and_build.ps1

    # Use a PFX certificate file:
    .\sign_and_build.ps1 -PfxPath "C:\certs\ghost_ov.pfx" -PfxPassword "SECRET"

    # Build unsigned with SHA256SUMS only (pilot / dev):
    .\sign_and_build.ps1 -SkipSign
#>
param(
    [string]$PfxPath = "",
    [string]$PfxPassword = "",
    [string]$CertSha1 = "",
    [string]$TimestampUrl = "http://timestamp.digicert.com",
    [switch]$SkipSign
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$IssPath = Join-Path $Root "installer\GhostDetection.iss"
$DistDir = Join-Path $Root "dist"

function Find-SignTool {
    $cmd = Get-Command signtool.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $kits = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin\*\x64\signtool.exe" -ErrorAction SilentlyContinue | Sort-Object FullName -Descending
    if ($kits) { return $kits[0].FullName }
    return $null
}

function Find-ISCC {
    foreach ($p in @(
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe"
    )) {
        if (Test-Path $p) { return $p }
    }
    throw "Inno Setup 6 (ISCC.exe) bulunamadi."
}

function Invoke-CodeSign([string]$SignTool, [string]$FilePath) {
    if (-not (Test-Path $FilePath)) { return }
    $args = @("sign", "/fd", "SHA256", "/tr", $TimestampUrl, "/td", "SHA256")
    if ($PfxPath) {
        $args += @("/f", $PfxPath)
        if ($PfxPassword) { $args += @("/p", $PfxPassword) }
    } elseif ($CertSha1) {
        $args += @("/sha1", $CertSha1)
    } else {
        $args += @("/a")
    }
    $args += $FilePath
    Write-Host "[SIGN] $FilePath" -ForegroundColor Cyan
    & $SignTool @args
    if ($LASTEXITCODE -ne 0) { throw "Kod imzalama basarisiz: $FilePath (exit=$LASTEXITCODE)" }
}

$iscc = Find-ISCC
$signTool = $null
if (-not $SkipSign) {
    $signTool = Find-SignTool
    if (-not $signTool) { throw "signtool.exe bulunamadi (Windows SDK kurun veya -SkipSign kullanin)." }
    foreach ($bin in @(
        (Join-Path $Root "core_engine.exe"),
        (Join-Path $Root "updater_service.exe"),
        (Join-Path $Root "ai_engine\ghost_native_core.dll")
    )) {
        Invoke-CodeSign $signTool $bin
    }
}

Write-Host "[BUILD] Inno Setup derleniyor..." -ForegroundColor Green
& $iscc $IssPath
if ($LASTEXITCODE -ne 0) { throw "ISCC derleme hatasi: $LASTEXITCODE" }

$setupExe = Join-Path $DistDir "GhostDetection_Setup.exe"
if (-not $SkipSign -and $signTool) {
    Invoke-CodeSign $signTool $setupExe
    & $signTool verify /pa /v $setupExe
    if ($LASTEXITCODE -ne 0) { throw "Imza dogrulama hatasi!" }
}

$hash = (Get-FileHash $setupExe -Algorithm SHA256).Hash
$sumLine = "$hash  GhostDetection_Setup.exe"
$sumPath = Join-Path $DistDir "SHA256SUMS.txt"
Set-Content -Path $sumPath -Value $sumLine -Encoding ascii
Write-Host ""
Write-Host "✅ HAZIR: $setupExe" -ForegroundColor Green
Write-Host "   SHA-256: $hash"
Write-Host "   Manifest: $sumPath"
