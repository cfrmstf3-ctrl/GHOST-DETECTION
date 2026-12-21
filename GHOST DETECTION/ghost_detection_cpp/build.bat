@echo off
setlocal
rem MSVC ortamini bul: once Build Tools varsayilan yolu, yoksa vswhere ile (GitHub Actions / Community / Enterprise)
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if exist "%VCVARS%" goto have_vcvars
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
if exist "%VCVARS%" goto have_vcvars
echo MSVC vcvars64.bat bulunamadi. Visual Studio 2022 Build Tools kurun.
exit /b 1
:have_vcvars
call "%VCVARS%"
if errorlevel 1 exit /b 1

if not exist build mkdir build

cl /nologo /O2 /Oi /Ot /GL /Gy /fp:fast /MD /DNDEBUG /W3 /c src\alert_sound.c /Fobuild\alert_sound.obj
if errorlevel 1 exit /b 1

rem 1) Background Windows Service Supervisor (core_engine.exe)
cl /nologo /O2 /Oi /Ot /GL /Gy /fp:fast /MD /EHsc /std:c++17 /DNDEBUG /W3 src\service_host.cpp src\http_client.cpp /Fe:build\core_engine.exe /link /LTCG /OPT:REF /OPT:ICF /SUBSYSTEM:CONSOLE advapi32.lib shlwapi.lib winhttp.lib crypt32.lib user32.lib wtsapi32.lib
if errorlevel 1 exit /b 1

rem 2) Health Watchdog, Service Launcher & Browser Setup Opener (updater_service.exe)
cl /nologo /O2 /Oi /Ot /GL /Gy /fp:fast /MD /EHsc /std:c++17 /DNDEBUG /W3 src\updater_service.cpp src\http_client.cpp /Fe:build\updater_service.exe /link /LTCG /OPT:REF /OPT:ICF /SUBSYSTEM:WINDOWS advapi32.lib shlwapi.lib shell32.lib winhttp.lib crypt32.lib user32.lib
if errorlevel 1 exit /b 1

rem 3) Optional Native Desktop Shell (GhostDetection.exe)
cl /nologo /O2 /Oi /Ot /GL /Gy /fp:fast /MD /EHsc /std:c++17 /DNDEBUG /W3 src\main.cpp src\http_client.cpp build\alert_sound.obj /Fe:build\GhostDetection.exe /link /LTCG /OPT:REF /OPT:ICF /SUBSYSTEM:WINDOWS user32.lib gdi32.lib gdiplus.lib winhttp.lib crypt32.lib bcrypt.lib advapi32.lib comctl32.lib comdlg32.lib shlwapi.lib shell32.lib ole32.lib winmm.lib
if errorlevel 1 exit /b 1

echo BUILD SUCCESS: build\core_engine.exe, build\updater_service.exe, build\GhostDetection.exe
