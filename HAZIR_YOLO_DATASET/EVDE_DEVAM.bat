@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================================
echo   GHOST DETECTION - EVDE RTX 5060 DEVAM
echo   Bu PC'de yarim kalan egitimi last.pt uzerinden surdurur
echo ========================================================

if not exist "runs\detect\ghost_shoplifting\weights\last.pt" (
    echo.
    echo last.pt yok. Laptopta en az 1 epoch bitmeden devam edilemez.
    echo Epoch bitmeden geldiysen RTX5060_EGITIMI_BASLAT.bat ile sifirdan baslat.
    pause
    exit /b 1
)

if not exist ".venv_gpu\Scripts\python.exe" (
    echo [1/2] RTX 5060 icin CUDA 12.8 PyTorch kuruluyor...
    python -m venv .venv_gpu
    .venv_gpu\Scripts\pip.exe install --upgrade pip
    .venv_gpu\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    .venv_gpu\Scripts\pip.exe install ultralytics
)

echo [2/2] Egitim kaldigi epoch'tan devam ediyor...
.venv_gpu\Scripts\yolo.exe detect train resume model="runs\detect\ghost_shoplifting\weights\last.pt" data=data.yaml device=0 batch=16 workers=8

if exist "runs\detect\ghost_shoplifting\weights\best.pt" (
    copy /Y "runs\detect\ghost_shoplifting\weights\best.pt" "shoplifting_model.pt" >nul
    echo.
    echo Bitti. shoplifting_model.pt hazir.
    echo Bunu Ghost Detection\ai_engine\ icine kopyala.
)

pause
