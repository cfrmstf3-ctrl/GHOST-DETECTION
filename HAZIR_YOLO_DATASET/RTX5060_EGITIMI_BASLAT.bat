@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================================
echo   GHOST DETECTION - RTX 5060 YOLOv8 EGITIM BASLATICI
echo   Veri Seti: 95.314 fotograf (normal / suspicious / shoplifting)
echo ========================================================

if not exist ".venv_gpu\Scripts\python.exe" (
    echo [1/3] Sanal ortam olusturuluyor...
    python -m venv .venv_gpu
    echo [2/3] RTX 5060 icin CUDA 12.8 PyTorch ve Ultralytics kuruluyor...
    .venv_gpu\Scripts\pip.exe install --upgrade pip
    .venv_gpu\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    .venv_gpu\Scripts\pip.exe install ultralytics
)

echo [3/3] YOLOv8 Egitimi basliyor (GPU: device=0)...
.venv_gpu\Scripts\yolo.exe detect train data=data.yaml model=yolov8s.pt epochs=40 imgsz=640 batch=32 device=0 workers=4 patience=10 name=ghost_shoplifting_5060

if exist "runs\detect\ghost_shoplifting_5060\weights\best.pt" (
    copy /Y "runs\detect\ghost_shoplifting_5060\weights\best.pt" "shoplifting_model.pt" >nul
    echo.
    echo ========================================================
    echo   EGITIM TAMAMLANDI!
    echo   Yeni modeliniz hazir: %~dp0shoplifting_model.pt
    echo   Bu dosyayi Ghost Detection\ai_engine\ icine atin!
    echo ========================================================
)

pause
