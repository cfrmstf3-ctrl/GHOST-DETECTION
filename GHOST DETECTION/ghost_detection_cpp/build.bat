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

rem 1) Background Windows Service Supervisor (core_engine.exe)
cl /nologo /utf-8 /O2 /Oi /Ot /GL /Gy /fp:fast /MD /EHsc /std:c++17 /DNDEBUG /W3 src\service_host.cpp src\http_client.cpp /Fe:build\core_engine.exe /link /LTCG /OPT:REF /OPT:ICF /SUBSYSTEM:CONSOLE advapi32.lib shlwapi.lib winhttp.lib crypt32.lib user32.lib wtsapi32.lib
if errorlevel 1 exit /b 1

rem 2) Health Watchdog, Service Launcher & Browser Setup Opener (updater_service.exe)
cl /nologo /utf-8 /O2 /Oi /Ot /GL /Gy /fp:fast /MD /EHsc /std:c++17 /DNDEBUG /W3 src\updater_service.cpp src\http_client.cpp /Fe:build\updater_service.exe /link /LTCG /OPT:REF /OPT:ICF /SUBSYSTEM:WINDOWS advapi32.lib shlwapi.lib shell32.lib winhttp.lib crypt32.lib user32.lib
if errorlevel 1 exit /b 1

rem src\main.cpp (old native window) is no longer built or shipped: the panel in the browser replaced it, and it
rem showed faces close up and opened the recordings past the rules of the engine (KVKK).

echo BUILD SUCCESS: build\core_engine.exe, build\updater_service.exe
