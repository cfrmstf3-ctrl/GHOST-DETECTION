<#
.SYNOPSIS
  Ghost Detection Pro — Windows Authenticode Code Signing Pipeline (v2.3.0)
.DESCRIPTION
  Signs all shipped Windows binaries (core_engine.exe, updater_service.exe,
  GhostDetection.exe, ghost_native_core.dll) and dist\GhostDetection_Setup.exe
  using SHA-256 Authenticode + multi-server RFC 3161 timestamping.

  Supported Modes:
    1. Certum SimplySign Cloud / EV USB Token (Windows Certificate Store):
       .\sign_release.ps1 -Thumbprint "ABCDEF123456..."
       .\sign_release.ps1 -SubjectName "Ghost Detection"
       (env: GHOST_SIGN_THUMBPRINT or GHOST_SIGN_SUBJECT)

    2. Commercial PFX / P12 (OV / EV):
       .\sign_release.ps1 -PfxPath "C:\certs\ghost.pfx" -PfxPassword "SECRET"
       (env: GHOST_SIGN_PFX, GHOST_SIGN_PASSWORD)

    3. Pilot / Internal Self-Signed Certificate (only for your own pilot PCs,
       generates dist\GhostDetection_PilotRoot.cer + dist\Pilot_Sertifika_Kur.bat):
       .\sign_release.ps1 -CreateSelfSigned

    4. Sign inner binaries only (used by build_release.ps1 before Inno Setup):
       .\sign_release.ps1 -Thumbprint "..." -InnerOnly

    5. Verify current signatures:
       .\sign_release.ps1 -VerifyOnly
#>

[CmdletBinding()]
param(
    [string]$PfxPath = $(if ($env:GHOST_SIGN_PFX) { $env:GHOST_SIGN_PFX } else { $env:GHOST_SIGN_PFX_PATH }),
    [string]$PfxPassword = $(if ($env:GHOST_SIGN_PASSWORD) { $env:GHOST_SIGN_PASSWORD } else { $env:GHOST_SIGN_PFX_PASSWORD }),
    [string]$Thumbprint = $env:GHOST_SIGN_THUMBPRINT,
    [string]$SubjectName = $env:GHOST_SIGN_SUBJECT,
    [string]$SingleTarget = "",
    [string[]]$TimestampUrls = @(
        "http://timestamp.digicert.com",
        "http://time.certum.pl",
        "http://timestamp.sectigo.com"
    ),
    [switch]$InnerOnly,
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
    throw "signtool.exe bulunamadi. Windows 10/11 SDK (Signing Tools) kurulu olmalidir."
}

if ($SingleTarget) {
    if (-not (Test-Path $SingleTarget)) {
        throw "Hedef dosya bulunamadi: $SingleTarget"
    }
    $Targets = @((Resolve-Path $SingleTarget).Path)
} else {
    $InnerTargets = @(
        (Join-Path $ProjectRoot "ghost_detection_cpp\build\core_engine.exe"),
        (Join-Path $ProjectRoot "ghost_detection_cpp\build\updater_service.exe"),
        (Join-Path $ProjectRoot "ghost_detection_cpp\build\GhostDetection.exe"),
        (Join-Path $ProjectRoot "ai_engine\ghost_native_core.dll")
    )
    $SetupCandidates = @(
        (Join-Path $ProjectRoot "dist\GhostDetection_Setup.exe"),
        (Join-Path $ProjectRoot "dist\GhostDetection_Setup_2.3.0.exe")
    )
    $AllCandidates = if ($InnerOnly) { $InnerTargets } else { $InnerTargets + $SetupCandidates }
    $Targets = $AllCandidates | Where-Object { Test-Path $_ } | Select-Object -Unique
}

if ($Targets.Count -eq 0) {
    throw "Imzalanacak ikili dosya bulunamadi ($ProjectRoot)."
}

if ($VerifyOnly) {
    Write-Host "=== Ghost Detection Pro — Authenticode Imza Dogrulama ===" -ForegroundColor Cyan
    $allValid = $true
    foreach ($f in $Targets) {
        $sig = Get-AuthenticodeSignature -FilePath $f
        $subj = if ($sig.SignerCertificate) { $sig.SignerCertificate.Subject } else { "Yok" }
        $ts = if ($sig.TimeStamperCertificate) { "Timestamp:OK" } else { "Timestamp:Yok" }
        Write-Host ("{0,-34} | {1,-14} | {2,-13} | {3}" -f (Split-Path -Leaf $f), $sig.Status, $ts, $subj)
        if ($sig.Status -ne "Valid") { $allValid = $false }
    }
    if (-not $allValid) { exit 1 }
    exit 0
}

$SignTool = Find-SignTool
Write-Host "SignTool: $SignTool" -ForegroundColor Gray

if ($CreateSelfSigned) {
    Write-Warning "UYARI: Yerel (self-signed) sertifika yalnizca bizzat kurulum yaptiginiz pilot PC'ler icindir."
    Write-Warning "Kamuya acik musterilerde Windows SmartScreen uyarisini kaldirmak icin Certum SimplySign / EV-OV sertifikasi gerekir."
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
    $distDir = Join-Path $ProjectRoot "dist"
    New-Item -ItemType Directory -Force -Path $distDir | Out-Null
    $cerOut = Join-Path $distDir "GhostDetection_PilotRoot.cer"
    Export-Certificate -Cert $existing -FilePath $cerOut -Force | Out-Null

    $batOut = Join-Path $distDir "Pilot_Sertifika_Kur.bat"
    $batContent = @(
        "@echo off",
        "echo Ghost Detection Pilot Kok Sertifikasi yukleniyor (Yonetici olarak calistirin)...",
        "certutil -addstore -f Root ""%~dp0GhostDetection_PilotRoot.cer""",
        "certutil -addstore -f TrustedPublisher ""%~dp0GhostDetection_PilotRoot.cer""",
        "if %ERRORLEVEL% EQU 0 (",
        "  echo BASARILI: Bu pilot PC artik Ghost Detection kurulumunu guvenli olarak tanir.",
        ") else (",
        "  echo HATA: Lutfen bu dosyaya sag tiklayip 'Yonetici olarak calistir' secin.",
        ")",
        "pause"
    ) -join "`r`n"
    Set-Content -Path $batOut -Value $batContent -Encoding ASCII
    Write-Host "Pilot kok sertifikasi + kurulum betigi hazir: $cerOut , $batOut" -ForegroundColor Cyan
}

if (-not $PfxPath -and -not $Thumbprint -and -not $SubjectName) {
    Write-Host ""
    Write-Host "HATA: Imzalama sertifikasi belirtilmedi." -ForegroundColor Red
    Write-Host "  Certum SimplySign / EV Token : .\sign_release.ps1 -Thumbprint <THUMBPRINT>"
    Write-Host "  Konu Adi ile (Cert Store)    : .\sign_release.ps1 -SubjectName ""Ghost Detection"""
    Write-Host "  Ticari PFX                   : .\sign_release.ps1 -PfxPath C:\certs\ghost.pfx -PfxPassword <SIFRE>"
    Write-Host "  Pilot Test (Sadece ic PC)    : .\sign_release.ps1 -CreateSelfSigned"
    Write-Host "  Dogrulama                    : .\sign_release.ps1 -VerifyOnly"
    exit 2
}

function Invoke-SignFile {
    param([string]$FilePath)
    Write-Host "Imzalaniyor: $(Split-Path -Leaf $FilePath) ..." -ForegroundColor Yellow

    $baseArgs = @(
        "sign", "/fd", "SHA256",
        "/d", "Ghost Detection Pro",
        "/du", "https://cfrmstf3-ctrl.github.io/GHOST-DETECTION/"
    )
    if ($PfxPath) {
        if (-not (Test-Path $PfxPath)) { throw "PFX bulunamadi: $PfxPath" }
        $baseArgs += @("/f", $PfxPath)
        if ($PfxPassword) { $baseArgs += @("/p", $PfxPassword) }
    } elseif ($Thumbprint) {
        $baseArgs += @("/sha1", $Thumbprint)
    } else {
        $baseArgs += @("/n", $SubjectName, "/a")
    }

    if ($CreateSelfSigned) {
        & $SignTool @($baseArgs + $FilePath)
        if ($LASTEXITCODE -ne 0) { throw "SignTool basarisiz oldu ($LASTEXITCODE): $FilePath" }
        return
    }

    $signed = $false
    foreach ($tsUrl in $TimestampUrls) {
        $tryArgs = $baseArgs + @("/tr", $tsUrl, "/td", "SHA256", $FilePath)
        & $SignTool @tryArgs
        if ($LASTEXITCODE -eq 0) {
            $signed = $true
            break
        }
        Write-Warning "Zaman damgasi sunucusu yanit vermedi ($tsUrl), yedek sunucu deneniyor..."
    }
    if (-not $signed) {
        throw "Tum zaman damgasi sunuculari basarisiz oldu: $FilePath"
    }
}

foreach ($file in $Targets) {
    Invoke-SignFile -FilePath $file
}

Write-Host "`n=== Imza Sonuclari ===" -ForegroundColor Green
foreach ($file in $Targets) {
    $sig = Get-AuthenticodeSignature -FilePath $file
    Write-Host ("{0,-34} | {1}" -f (Split-Path -Leaf $file), $sig.Status)
}
