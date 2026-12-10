@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1

cl /nologo /O2 /Oi /Ot /GL /arch:AVX2 /fp:fast /EHsc /std:c++17 /DNDEBUG /W3 /LD ghost_native_core.cpp /Fe:..\ghost_native_core.dll /link /LTCG /OPT:REF /OPT:ICF
if errorlevel 1 exit /b 1

del /q ghost_native_core.obj ..\ghost_native_core.exp ..\ghost_native_core.lib 2>nul
echo NATIVE CORE BUILD SUCCESS: ..\ghost_native_core.dll
