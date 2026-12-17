@echo off
setlocal
cd /d "%~dp0"
echo ======================================================
echo   GHOST DETECTION - HAREKET MODELI EGITIMI (RTX 5060)
echo   Durdurursaniz tekrar calistirin, kaldigi yerden devam eder.
echo ======================================================

if not exist "..\test_videolar\paket_5000\" (
    echo HATA: test_videolar\paket_5000 klasoru yok.
    echo Videolari bu bilgisayara kopyalayip tekrar deneyin.
    goto :son
)

set "PY=.venv_gpu\Scripts\python.exe"
if exist ".venv_gpu\kurulum_tamam" goto :egit

echo [1/2] Kurulum yapiliyor, internet gerekir...
if not exist "%PY%" python -m venv .venv_gpu
if not exist "%PY%" (
    echo HATA: Python bulunamadi. python.org adresinden Python 3.12 kurun.
    goto :son
)
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto :kurulamadi
"%PY%" -m pip install numpy opencv-python onnx onnxruntime
if errorlevel 1 goto :kurulamadi
"%PY%" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
    echo HATA: Ekran karti gorulmuyor. NVIDIA surucusunu guncelleyip tekrar deneyin.
    goto :son
)
echo tamam> ".venv_gpu\kurulum_tamam"

:egit
echo [2/2] Videolar hazirlaniyor ve egitim basliyor...
"%PY%" train.py %*
if errorlevel 1 (
    echo HATA: Egitim yarida kaldi. Yukaridaki mesaji gonderin.
    goto :son
)
echo.
echo BITTI. Su iki dosyayi gonderin:
echo   %~dp0cikti\ghost_motion.onnx
echo   %~dp0cikti\rapor.json
goto :son

:kurulamadi
echo HATA: Kurulum tamamlanamadi. Interneti kontrol edip tekrar deneyin.

:son
pause
