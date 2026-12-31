<#
.SYNOPSIS
    Ghost Detection Pro — 1-Click Windows Release & Installer Packager.
    Prepares embedded CPython 3.12 runtime/, installs lean OpenVINO+ONNX+FastAPI deps,
    fetches ffmpeg.exe, cloudflared.exe (0 TL tunnel) & the AI that watches the clips (clip_ai\), optionally rebuilds C++ EXEs,
    makes sure that no theft is missed that was caught before (scripts\theft_exam.py; -SkipExam leaves that out),
    compiles dist\GhostDetection_Setup.exe via Inno Setup 6, and optionally signs it.

.EXAMPLE
    .\scripts\build_release.ps1
    .\scripts\build_release.ps1 -RebuildCpp -SignThumbprint "ABCDEF1234..."
#>

param(
    [switch]$RebuildCpp,
    [switch]$SkipRuntimeDownload,
    [switch]$SkipCloudflared,
    [switch]$SkipFfmpeg,
    [switch]$SkipExam,
    [string]$PythonVersion = "3.12.10",
    [string]$SignThumbprint = $env:GHOST_SIGN_THUMBPRINT,
    [string]$SignSubject = $env:GHOST_SIGN_SUBJECT,
    [string]$SignPfxPath = $env:GHOST_SIGN_PFX_PATH,
    [string]$SignPfxPassword = $env:GHOST_SIGN_PFX_PASSWORD
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RuntimeDir = Join-Path $Root "runtime"
$AiDir = Join-Path $Root "ai_engine"
$CppDir = Join-Path $Root "ghost_detection_cpp"
$CppBuild = Join-Path $CppDir "build"
$DistDir = Join-Path $Root "dist"
$IssPath = Join-Path $Root "installer\GhostDetection.iss"
$TempDir = Join-Path $Root "dist\_build_cache"

New-Item -ItemType Directory -Force -Path $RuntimeDir, $DistDir, $TempDir | Out-Null

$AppVerFile = Join-Path $Root "VERSION"
$AppVer = if (Test-Path $AppVerFile) { (Get-Content $AppVerFile -Raw).Trim() } else { "2.3.0" }
Write-Host "=== Ghost Detection Pro v$AppVer Release Packager ===" -ForegroundColor Cyan
Write-Host "Root: $Root"

# ---------------------------------------------------------------------------
# 1. C++ Native Service & Launcher Binaries (core_engine.exe, updater_service.exe)
# ---------------------------------------------------------------------------
$reqExes = @("core_engine.exe", "updater_service.exe")
$missingExe = $reqExes | Where-Object { -not (Test-Path (Join-Path $CppBuild $_)) }
if ($RebuildCpp -or $missingExe.Count -gt 0) {
    Write-Host "`n[1/5] Building native SSE2 x64 C++ binaries..." -ForegroundColor Yellow
    Push-Location $CppDir
    try {
        & cmd.exe /c ".\build.bat"
        if ($LASTEXITCODE -ne 0) { throw "ghost_detection_cpp\build.bat failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
} else {
    Write-Host "`n[1/5] Native C++ binaries already present in ghost_detection_cpp\build\." -ForegroundColor Green
}

# ---------------------------------------------------------------------------
# 2. Embedded Python 3.12 Runtime + Lean AI Dependencies (Zero system Python required)
# ---------------------------------------------------------------------------
$PyExe = Join-Path $RuntimeDir "python.exe"
if (-not $SkipRuntimeDownload -and -not (Test-Path $PyExe)) {
    Write-Host "`n[2/5] Downloading Embedded CPython $PythonVersion (amd64)..." -ForegroundColor Yellow
    $pyZipUrl = "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-embed-amd64.zip"
    $pyZip = Join-Path $TempDir "python-$PythonVersion-embed-amd64.zip"
    Invoke-WebRequest -Uri $pyZipUrl -OutFile $pyZip -UseBasicParsing
    Expand-Archive -Path $pyZip -DestinationPath $RuntimeDir -Force

    # Enable site-packages & ai_engine search path in python312._pth
    $pthFile = Get-ChildItem -Path $RuntimeDir -Filter "python*._pth" | Select-Object -First 1
    if ($pthFile) {
        $pthLines = Get-Content $pthFile.FullName
        $updated = @()
        foreach ($ln in $pthLines) {
            if ($ln -match "^\s*#\s*import\s+site") {
                $updated += "import site"
            } else {
                $updated += $ln
            }
        }
        if ($updated -notcontains "..\ai_engine") { $updated += "..\ai_engine" }
        if ($updated -notcontains "Lib\site-packages") { $updated += "Lib\site-packages" }
        Set-Content -Path $pthFile.FullName -Value $updated -Encoding ASCII
    }

    # Bootstrap pip inside embedded Python
    Write-Host "Bootstrapping pip into embedded runtime..." -ForegroundColor Yellow
    $getPip = Join-Path $TempDir "get-pip.py"
    Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $getPip -UseBasicParsing
    & $PyExe $getPip --no-warn-script-location
    if ($LASTEXITCODE -ne 0) { throw "get-pip.py failed" }
}

if (-not $SkipRuntimeDownload) {
    Write-Host "Installing lean production requirements (requirements_runtime.txt)..." -ForegroundColor Yellow
    $ReqFile = Join-Path $AiDir "requirements_runtime.txt"
    & $PyExe -m pip install --upgrade --no-cache-dir --no-warn-script-location -r $ReqFile
    if ($LASTEXITCODE -ne 0) { throw "pip install requirements_runtime.txt failed" }
    # Remove test caches to keep installer slim
    Get-ChildItem -Path $RuntimeDir -Include "__pycache__" -Recurse -Directory -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
} else {
    Write-Host "`n[2/5] Skipping embedded Python runtime download (-SkipRuntimeDownload)." -ForegroundColor DarkYellow
}

# ---------------------------------------------------------------------------
# 3. FFmpeg (10s MP4 clip encoding & RTSP resilience)
# ---------------------------------------------------------------------------
$FfmpegDst = Join-Path $RuntimeDir "ffmpeg.exe"
if (-not $SkipFfmpeg -and -not (Test-Path $FfmpegDst)) {
    Write-Host "`n[3/5] Downloading FFmpeg Essentials (Windows x64)..." -ForegroundColor Yellow
    $ffZip = Join-Path $TempDir "ffmpeg-essentials.zip"
    Invoke-WebRequest -Uri "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" -OutFile $ffZip -UseBasicParsing
    $ffExtract = Join-Path $TempDir "ffmpeg_extract"
    if (Test-Path $ffExtract) { Remove-Item -Recurse -Force $ffExtract }
    Expand-Archive -Path $ffZip -DestinationPath $ffExtract -Force
    $foundFf = Get-ChildItem -Path $ffExtract -Filter "ffmpeg.exe" -Recurse | Select-Object -First 1
    if (-not $foundFf) { throw "ffmpeg.exe not found inside archive" }
    Copy-Item -Path $foundFf.FullName -Destination $FfmpegDst -Force
    Write-Host "Bundled ffmpeg.exe -> $FfmpegDst" -ForegroundColor Green
} else {
    Write-Host "`n[3/5] ffmpeg.exe ready (or skipped)." -ForegroundColor Green
}

# ---------------------------------------------------------------------------
# 4. Cloudflare Tunnel (cloudflared.exe — 0 TL remote 4G/5G clip streaming)
# ---------------------------------------------------------------------------
$CfDst = Join-Path $Root "cloudflared.exe"
if (-not $SkipCloudflared -and -not (Test-Path $CfDst)) {
    Write-Host "`n[4/5] Downloading cloudflared-windows-amd64.exe (0 TL Tunnel)..." -ForegroundColor Yellow
    Invoke-WebRequest -Uri "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe" -OutFile $CfDst -UseBasicParsing
    Write-Host "Bundled cloudflared.exe -> $CfDst" -ForegroundColor Green
} else {
    Write-Host "`n[4/5] cloudflared.exe ready (or skipped)." -ForegroundColor Green
}

# Microsoft's C++ runtime, without which nothing of ours starts on a new Windows. It must not be older than the compiler that built
# our programs: the newest of what lies here and in Visual Studio. The installer runs it only where it is missing or older.
$VcRuntime = Join-Path $Root "vc_redist.x64.exe"
$InVisualStudio = "Microsoft Visual Studio\*\*\VC\Redist\MSVC\*\vc_redist.x64.exe"
$NewestRuntime = Get-Item $VcRuntime, (Join-Path $env:ProgramFiles $InVisualStudio), (Join-Path ${env:ProgramFiles(x86)} $InVisualStudio) -ErrorAction SilentlyContinue |
    Sort-Object { [version]$_.VersionInfo.FileVersion } | Select-Object -Last 1
if (-not $NewestRuntime) {
    throw "vc_redist.x64.exe yok. https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist adresinden indirip $Root klasorune koyun."
}
if ($NewestRuntime.FullName -ne $VcRuntime) { Copy-Item $NewestRuntime.FullName $VcRuntime -Force }

# Ready-made AI that watches the 10 s clip of an alert (llama.cpp + MiniCPM-V 4.6, 1.7 GB are downloaded the first time)
$ClipAiFiles = "llama-server.exe", "model.gguf", "mmproj.gguf" | ForEach-Object { Join-Path $Root "clip_ai\$_" }
if (($ClipAiFiles | Where-Object { -not (Test-Path $_) }).Count -gt 0) {
    & (Join-Path $PSScriptRoot "fetch_clip_ai.ps1") -Cache $TempDir
}

# The detection exam: no installer for a version that catches less than the one before (passes where the clips are not at hand)
if (-not $SkipExam) {
    Write-Host "`nTespit sinavi: etiketli goruntulerde hirsizliklar hala yakalaniyor mu? (dakikalar surer)" -ForegroundColor Yellow
    & $PyExe (Join-Path $PSScriptRoot "theft_exam.py")
    if ($LASTEXITCODE -ne 0) { throw "Tespit sinavi gecilemedi, kurulum dosyasi hazirlanmadi." }
}

# ---------------------------------------------------------------------------
# 5. Pre-sign Inner Binaries & Compile Inno Setup Installer -> dist\GhostDetection_Setup.exe
# ---------------------------------------------------------------------------
$hasSigningCert = [bool]($SignThumbprint -or $SignSubject -or $SignPfxPath)
$signReleaseScript = Join-Path $PSScriptRoot "sign_release.ps1"

if ($hasSigningCert -and (Test-Path $signReleaseScript)) {
    Write-Host "`n[5a/5] Signing inner Windows binaries (core_engine, updater_service, GhostDetection, DLL)..." -ForegroundColor Yellow
    $innerArgs = @{ InnerOnly = $true }
    if ($SignPfxPath) {
        $innerArgs["PfxPath"] = $SignPfxPath
        if ($SignPfxPassword) { $innerArgs["PfxPassword"] = $SignPfxPassword }
    } elseif ($SignThumbprint) {
        $innerArgs["Thumbprint"] = $SignThumbprint
    } elseif ($SignSubject) {
        $innerArgs["SubjectName"] = $SignSubject
    }
    & $signReleaseScript @innerArgs
}

Write-Host "`n[5/5] Compiling Inno Setup installer..." -ForegroundColor Yellow
$IsccCandidates = @(
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "C:\Program Files\Inno Setup 6\ISCC.exe"
)
$Iscc = $IsccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Iscc) {
    $cmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($cmd) { $Iscc = $cmd.Source }
}
if (-not $Iscc) {
    throw "Inno Setup 6 (ISCC.exe) bulunamadi. https://jrsoftware.org/isdl.php adresinden kurun."
}

$isccArgs = @()
if ($hasSigningCert) {
    # Pass certificate env vars so Inno Setup can sign both uninstaller and setup EXE
    if ($SignThumbprint) { $env:GHOST_SIGN_THUMBPRINT = $SignThumbprint }
    if ($SignSubject) { $env:GHOST_SIGN_SUBJECT = $SignSubject }
    if ($SignPfxPath) { $env:GHOST_SIGN_PFX = $SignPfxPath }
    if ($SignPfxPassword) { $env:GHOST_SIGN_PASSWORD = $SignPfxPassword }
    $signCmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$signReleaseScript`" -SingleTarget `$f"
    $isccArgs += "/DEnableSignTool"
    $isccArgs += "/Sghostsign=$signCmd"
}
$isccArgs += $IssPath

& $Iscc @isccArgs
if ($LASTEXITCODE -ne 0) { throw "ISCC.exe failed with exit code $LASTEXITCODE" }

$SetupExe = Join-Path $DistDir "GhostDetection_Setup.exe"
if (-not (Test-Path $SetupExe)) { throw "Expected installer not produced: $SetupExe" }

if ($hasSigningCert -and (Test-Path $signReleaseScript)) {
    Write-Host "Verifying Authenticode signatures on all binaries & setup..." -ForegroundColor Cyan
    & $signReleaseScript -VerifyOnly
}

$sizeMb = [Math]::Round((Get-Item $SetupExe).Length / 1MB, 1)
Write-Host "`n=== BASARILI! Kurulum paketi hazir: $SetupExe ($sizeMb MB) ===" -ForegroundColor Green
