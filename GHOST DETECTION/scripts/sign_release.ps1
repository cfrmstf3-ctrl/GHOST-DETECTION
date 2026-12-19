<#
.SYNOPSIS
  Ghost Detection Pro — Windows Authenticode Code Signing Pipeline
.DESCRIPTION
  Signs all shipped Windows binaries (core_engine.exe, updater_service.exe,
  GhostDetection.exe, ghost_native_core.dll) and dist\GhostDetection_Setup.exe
  using SHA-256 Authenticode + RFC 3161 timestamping.

  Modes:
    1. Commercial PFX (OV / EV / Certum / Sectigo / DigiCert):
       .\sign_release.ps1 -PfxPath "C:\certs\ghost.pfx" -PfxPassword "SECRET"
       (or set env vars GHOST_SIGN_PFX and GHOST_SIGN_PASSWORD)

    2. Hardware EV USB Token / Windows Certificate Store:
       .\sign_release.ps1 -Thumbprint "ABCDEF123456..."
       (or set env var GHOST_SIGN_THUMBPRINT)

    3. Pilot / Internal Self-Signed Certificate (NOT for public SmartScreen):
       .\sign_release.ps1 -CreateSelfSigned

    4. Verify current signatures only:
       .\sign_release.ps1 -VerifyOnly
#>

[CmdletBinding()]
param(
    [string]$PfxPath = $env:GHOST_SIGN_PFX,
    [string]$PfxPassword = $env:GHOST_SIGN_PASSWORD,
    [string]$Thumbprint = $env:GHOST_SIGN_THUMBPRINT,
    [string]$TimestampUrl = "http://timestamp.digicert.com",
    [switch]$CreateSelfSigned,
    [switch]$VerifyOnly
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

function Find-SignTool {
    $cmd = Get-Command signtool.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $kits = "C:\Program Files (x86)\Windows Kits\10\bin"
    if (Test-Path $kits) {
        $found = Get-ChildItem -Path $kits -Filter "signtool.exe" -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match "\\x64\\signtool\.exe$" } |
            Sort-Object FullName -Descending |
            Select-Object -First 1
        if ($found) { return $found.FullName }
    }
    throw "signtool.exe bulunamadi. Windows 10/11 SDK kurulu olmalidir."
}

$Targets = @(
    (Join-Path $ProjectRoot "ghost_detection_cpp\build\core_engine.exe"),
    (Join-Path $ProjectRoot "ghost_detection_cpp\build\updater_service.exe"),
    (Join-Path $ProjectRoot "ghost_detection_cpp\build\GhostDetection.exe"),
    (Join-Path $ProjectRoot "ai_engine\ghost_native_core.dll"),
    (Join-Path $ProjectRoot "dist\GhostDetection_Setup.exe")
) | Where-Object { Test-Path $_ }

if ($Targets.Count -eq 0) {
    throw "Imzalanacak ikili dosya bulunamadi ($ProjectRoot)."
}

if ($VerifyOnly) {
    Write-Host "=== Ghost Detection Pro — Imza Dogrulama ===" -ForegroundColor Cyan
    foreach ($f in $Targets) {
        $sig = Get-AuthenticodeSignature -FilePath $f
        $subj = if ($sig.SignerCertificate) { $sig.SignerCertificate.Subject } else { "Yok" }
        Write-Host ("{0,-32} | {1,-14} | {2}" -f (Split-Path -Leaf $f), $sig.Status, $subj)
    }
    exit 0
}

$SignTool = Find-SignTool
Write-Host "SignTool: $SignTool" -ForegroundColor Gray

if ($CreateSelfSigned) {
    Write-Warning "UYARI: Yerel (self-signed) sertifika yalnizca pilot/ic test icindir; kamuya acik PC'lerde Windows SmartScreen uyarisini kaldirmaz."
    $existing = Get-ChildItem Cert:\CurrentUser\My | Where-Object {
        $_.Subject -eq "CN=Ghost Detection Security" -and $_.EnhancedKeyUsageList.ObjectId -contains "1.3.6.1.5.5.7.3.3"
    } | Sort-Object NotAfter -Descending | Select-Object -First 1

    if (-not $existing) {
        $existing = New-SelfSignedCertificate `
            -Type CodeSigningCert `
            -Subject "CN=Ghost Detection Security" `
            -CertStoreLocation "Cert:\CurrentUser\My" `
            -KeyAlgorithm RSA -KeyLength 3072 -HashAlgorithm SHA256 `
            -NotAfter (Get-Date).AddYears(3)
        Write-Host "Yeni yerel Code Signing sertifikasi olusturuldu: $($existing.Thumbprint)" -ForegroundColor Green
    }
    $Thumbprint = $existing.Thumbprint
    $cerOut = Join-Path $ProjectRoot "dist\GhostDetection_PilotRoot.cer"
    Export-Certificate -Cert $existing -FilePath $cerOut -Force | Out-Null
    Write-Host "Pilot kok sertifikasi disari aktarildi: $cerOut" -ForegroundColor Cyan
}

if (-not $PfxPath -and -not $Thumbprint) {
    Write-Host ""
    Write-Host "HATA: Imzalama sertifikasi belirtilmedi." -ForegroundColor Red
    Write-Host "  Ticari PFX : .\sign_release.ps1 -PfxPath C:\certs\ghost.pfx -PfxPassword <SIFRE>"
    Write-Host "  EV/Store   : .\sign_release.ps1 -Thumbprint <THUMBPRINT>"
    Write-Host "  Pilot Test : .\sign_release.ps1 -CreateSelfSigned"
    Write-Host "  Dogrulama  : .\sign_release.ps1 -VerifyOnly"
    exit 2
}

foreach ($file in $Targets) {
    Write-Host "Imzalaniyor: $(Split-Path -Leaf $file) ..." -ForegroundColor Yellow
    $argsList = @("sign", "/fd", "SHA256", "/d", "Ghost Detection Pro", "/du", "https://ghost-detection-pro.vercel.app")
    if ($PfxPath) {
        $argsList += @("/f", $PfxPath)
        if ($PfxPassword) { $argsList += @("/p", $PfxPassword) }
    } else {
        $argsList += @("/sha1", $Thumbprint)
    }
    if ($TimestampUrl -and -not $CreateSelfSigned) {
        $argsList += @("/tr", $TimestampUrl, "/td", "SHA256")
    }
    $argsList += $file

    & $SignTool @argsList
    if ($LASTEXITCODE -ne 0) {
        throw "SignTool basarisiz oldu ($LASTEXITCODE): $file"
    }
}

Write-Host "`n=== Imza Sonuclari ===" -ForegroundColor Green
foreach ($file in $Targets) {
    $sig = Get-AuthenticodeSignature -FilePath $file
    Write-Host ("{0,-32} | {1}" -f (Split-Path -Leaf $file), $sig.Status)
}
