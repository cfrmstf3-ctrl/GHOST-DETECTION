<#
.SYNOPSIS
    Ghost Detection v2.1.0 - Windows Code Signing Helper (Authenticode).
    Sahte/self-signed sertifika uretmez; yalniz gercek bir kod imzalama sertifikasi
    verildiginde signtool.exe cagirir.

.EXAMPLE
    .\scripts\sign.ps1 -Target "dist\GhostDetection_Setup.exe" -Thumbprint "ABCDEF1234..."
    .\scripts\sign.ps1 -Target "dist\GhostDetection_Setup.exe" -PfxPath "C:\certs\company.pfx" -PfxPassword $env:SIGN_PFX_PASS
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$Target,

    [string]$Thumbprint = $env:GHOST_SIGN_THUMBPRINT,
    [string]$PfxPath = $env:GHOST_SIGN_PFX_PATH,
    [string]$PfxPassword = $env:GHOST_SIGN_PFX_PASSWORD,
    [string]$TimestampUrl = "http://timestamp.digicert.com"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $Target)) {
    Write-Error "Imzalanacak dosya bulunamadi: $Target"
    exit 2
}

$signtool = Get-Command signtool.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $signtool) {
    $kitPaths = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin\*\x64\signtool.exe" -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending
    if ($kitPaths) { $signtool = $kitPaths[0].FullName }
}

if (-not $signtool) {
    Write-Warning "signtool.exe bulunamadi (Windows 10/11 SDK kurulu degil). Dosya imzasiz birakildi."
    exit 1
}

if (-not $Thumbprint -and -not $PfxPath) {
    Write-Warning "Gecerli kod imzalama sertifikasi belirtilmedi (-Thumbprint veya -PfxPath / ortam degiskeni)."
    Write-Warning "Guvenlik geregi sahte (self-signed) sertifika uretilmez. Dosya imzasiz birakildi: $Target"
    exit 1
}

$argsList = @("sign", "/fd", "SHA256", "/tr", $TimestampUrl, "/td", "SHA256")
if ($PfxPath) {
    if (-not (Test-Path $PfxPath)) {
        Write-Error "PFX dosyasi bulunamadi: $PfxPath"
        exit 2
    }
    $argsList += @("/f", $PfxPath)
    if ($PfxPassword) {
        $argsList += @("/p", $PfxPassword)
    }
} else {
    $argsList += @("/sha1", $Thumbprint)
}
$argsList += $Target

Write-Host "Imzalaniyor: $Target"
& $signtool @argsList
if ($LASTEXITCODE -ne 0) {
    Write-Error "signtool.exe basarisiz oldu (kod: $LASTEXITCODE)."
    exit $LASTEXITCODE
}
Write-Host "Imzalama basarili: $Target"
exit 0
