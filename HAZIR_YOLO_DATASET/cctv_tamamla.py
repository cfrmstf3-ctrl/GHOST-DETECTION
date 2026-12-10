"""Finish the CCTV pose run: 19 more epochs, no early stop."""

from ultralytics import YOLO

def main() -> None:
    YOLO("runs/pose/cctv_pose/weights/last.pt").train(
    data="ek_extracted/cctv/CCTV_Shoplifting_Dataset/data.yaml",
    epochs=19,
    patience=0,
    imgsz=640,
    batch=0.75,
    device=0,
    workers=2,
    cache=False,
    amp=True,
    project="/home/kpojk/Masaüstü/ghost_5060/HAZIR_YOLO_DATASET/runs/pose",
    name="cctv_pose_tam",
    exist_ok=True,
    verbose=True,
)
    print("CCTV_TAM_BITTI")


if __name__ == "__main__":
    main()
