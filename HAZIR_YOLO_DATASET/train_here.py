"""Start Ghost Detection training on this PC. Home GPU continues from last.pt."""
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
BASE = Path(r"C:\Users\PC\Desktop\GHOST DETECTION\ai_engine\yolov8n.pt")

model = YOLO(str(BASE))
model.train(
    data=str(ROOT / "data.yaml"),
    epochs=40,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=0,
    patience=15,
    cache=False,
    amp=False,
    pretrained=True,
    project=str(ROOT / "runs" / "detect"),
    name="ghost_shoplifting",
    exist_ok=True,
    plots=True,
    save=True,
)
print("Egitim bitti:", ROOT / "runs" / "detect" / "ghost_shoplifting" / "weights" / "best.pt")
