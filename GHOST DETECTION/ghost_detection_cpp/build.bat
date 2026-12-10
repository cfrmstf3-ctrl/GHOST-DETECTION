@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1

if not exist build mkdir build

cl /nologo /O2 /Oi /Ot /GL /Gy /arch:AVX2 /fp:fast /openmp /MD /DNDEBUG /W3 /c src\alert_sound.c /Fobuild\alert_sound.obj
if errorlevel 1 exit /b 1

cl /nologo /O2 /Oi /Ot /GL /Gy /arch:AVX2 /fp:fast /openmp /MD /EHsc /std:c++17 /DNDEBUG /W3 src\main.cpp src\http_client.cpp build\alert_sound.obj /Fe:build\GhostDetection.exe /link /LTCG /OPT:REF /OPT:ICF /SUBSYSTEM:WINDOWS user32.lib gdi32.lib gdiplus.lib winhttp.lib crypt32.lib bcrypt.lib advapi32.lib comctl32.lib shlwapi.lib shell32.lib ole32.lib
if errorlevel 1 exit /b 1

echo BUILD SUCCESS: build\GhostDetection.exe
