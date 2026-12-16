# Model Dosyalarını Üretme ve Güncelleme (Geliştirici)

Kurulum paketi `ultralytics` ve `torch` içermez. Canlı sistem yalnızca OpenVINO IR ve ONNX dosyalarını yükler (`ai_engine/fast_backend.py`). Bu dosyalar geliştirici makinesinde bir kez üretilir ve depoya konur.

## Gönderilen YOLO26 dosyaları

| Dosya | Kullanan | Biçim |
| --- | --- | --- |
| `yolo26n-pose_openvino_model/` | Canlı poz ağı (ana tespit) | Dinamik OpenVINO IR, uçtan uca başlık, çıktı `(N, 57)` |
| `yolo26n.onnx` | Aday 2. ağ (256 px) ve kalabalık taraması | Dinamik ONNX, uçtan uca başlık, çıktı `(300, 6)` |
| `shoplifting_model_openvino_model/` | Kişi kırpıntısı ürün/gizleme modeli (256 px) | **Dinamik** OpenVINO IR (YOLOv8s, klasik başlık) |

`.pt` ağırlıkları paketlenmez; yalnızca export ve geliştirici scriptleri için gerekir.

## Ortam

```bash
python -m venv ~/.venvs/ghost-detection
~/.venvs/ghost-detection/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
~/.venvs/ghost-detection/bin/pip install ultralytics onnx onnxslim onnxruntime openvino opencv-python
```

## Üretme

```bash
cd "GHOST DETECTION/ai_engine"
GHOST_DEV_ULTRALYTICS=1 python export_cpu_models.py --object   # yolo26n.pt -> yolo26n.onnx
GHOST_DEV_ULTRALYTICS=1 python export_cpu_models.py --pose     # yolo26n-pose.pt -> yolo26n-pose_openvino_model/
```

`yolo26n.pt` ve `yolo26n-pose.pt` yoksa önce indirin: `python -c "from ultralytics import YOLO; YOLO('yolo26n.pt'); YOLO('yolo26n-pose.pt')"` (Ultralytics GitHub sürümlerinden çalışma klasörüne iner).

## Üç tuzak

1. **`nms=False` şart.** Ultralytics 8.4 export'u bu parametre olmadan YOLO26'nın uçtan uca başlığını kapatır ve klasik `(84, anchors)` çıktısı üretir. `fast_backend` bu durumda kutuları eski yoldan çözmeye çalışır. `export_for_this_machine` ve `export_cpu_models.py` artık `nms=False` geçirir. Kontrol: ONNX çıktısı `(1, 300, 6)` olmalı, metadata'da `end2end: True`.
2. **Poz modeli ONNX olarak gönderilmez.** YOLO26 poz başlığının ONNX grafiği OpenVINO'da derlenmiyor (`GatherElements` şekil kontrolü; onnxslim açık/kapalı, opset 17/18 hepsi aynı). Üstelik `ai_engine/` içinde `yolo26n-pose.onnx` bulunursa `resolve_weights` onu OpenVINO klasörüne tercih eder ve **canlı poz ağı yüklenemez**. Bu yüzden `--pose` doğrudan dinamik OpenVINO IR üretir. `ai_engine/` içinde `yolo26n-pose.onnx` bırakmayın.
3. **Modeller dinamik dışa aktarılmalı.** Statik bir IR yükleme anında yeniden boyutlandırılamaz; kod 256 isterken `shoplifting_model` sabit 480'de çalıştı (yaklaşık 3,5 kat işlem, 4 kamerada %20–35 kapasite kaybı) ve hata sessizce yutuldu. Artık `export_for_this_machine` OpenVINO'ya `dynamic=True` geçirir ve boyutlandırılamayan model `engine.log`'a uyarı yazar. Ürün modelini değiştirirseniz kapı eşikleri (`models/alarm_gate.json` → `thresholds`) yeniden ölçülmeli: 256'ya geçişte skorlar aşağı kaydı, eşikler 0,88/0,70/0,40'tan 0,60/0,40/0,20'ye alındı (bkz. VERIFICATION_REPORT 1.2).

## Doğrulama

```bash
cd "GHOST DETECTION/ai_engine"
python -c "from test_v2_architecture import test_compression_artifacts as t; t()"
python canli_yol_olcum.py --set "kisa=<klasor>/shoplifting:<klasor>/normal" --out rapor.json
```

İlki gönderilen tüm modellerin var olduğunu ve `yolo26n.onnx`'in uçtan uca çıktı verdiğini kontrol eder. İkincisi canlı `pose` yolunun klip bazlı yakalama / yanlış alarm oranını ölçer; model değiştiyse `VERIFICATION_REPORT.md` bu çıktıyla güncellenmelidir.

## Eğitim scriptleri

`HAZIR_YOLO_DATASET/` altındaki sıfırdan eğitim (`train_5060.py`, `train_ek.py`, `train_here.py`) ve etiketleme yardımcıları YOLO26 ağırlıklarından başlar. `ince_ayar_cvat.py` ve `ek_internet_egit.py` mevcut `ghost_5060/weights/best.pt` (YOLOv8s) üzerinden ince ayar yapar; `train_5060.py` YOLO26s ile yeniden çalıştırılmadan bu taban değişmez. YOLO26 tabanlı yeni bir `shoplifting_model` eğitilirse `fast_backend` uçtan uca algılama çıktısını zaten okur, ancak canlı yoldaki eşikler yeni modelle yeniden ölçülmelidir.
