# RetailS Ticari Kullanım İzni Talebi

RetailS veri setinin sayfasında lisans yazmıyor; ticari kullanım için UNC Charlotte'un teknoloji transfer ofisine yazılması isteniyor. RetailS ile eğitilen iskelet modeli (`checkpoints/skeleton_stgcn_retails_candidate.onnx`), gerçek mağaza hırsızlıklarında yakalamayı 5/35'ten 23/35'e çıkardı (`retails_skeleton_report.json`). Bu modeli ürüne koymadan önce izin alınmalı.

- **Kime:** invent@charlotte.edu
- **Bilgi (CC):** nrashvan@charlotte.edu, syao@charlotte.edu
- **Konu:** Commercial license inquiry – RetailS shoplifting pose dataset

```
Dear UNC Charlotte Office of Innovation & Partnerships,

I am an independent developer from Türkiye building "Ghost Detection", a small on-premise
loss-prevention software for local retail stores. It runs on the store's own PC, does not
use face recognition, and does not send video to the cloud.

I evaluated the RetailS dataset (Rashvand et al., "From Offline to Periodic Adaptation for
Pose-Based Shoplifting Detection in Real-world Retail Security", IEEE IoT Journal, 2026) for
research purposes. Training our pose-based (ST-GCN) model on RetailS greatly improved
detection on your real-world test set, so I would like to ask about a license to:

  1. use RetailS pose data to train the skeleton model shipped in our product, and
  2. distribute only the trained model weights (no RetailS data) to our customers.

Could you please let me know whether this is possible, and under which terms and fees?
The product is at an early stage with a free pilot, so a startup / small-business license
option would be very helpful. I am happy to cite the paper and the dataset in our
documentation.

Since I am under 18, my parent/legal guardian [VELİ AD SOYAD] is copied and will sign any
agreement on my behalf.

Thank you for releasing this dataset.

Best regards,
[AD SOYAD]
[E-POSTA] – [TELEFON]
Ghost Detection, Türkiye
```

**Not:** UCF-Crime (DCSASS ve UCF klipleri buradan geliyor) da yalnızca araştırma amaçlı yayımlanmıştır. Satıştan önce mevcut modellerin eğitim verisi lisansları için de bir hukukçuya danışın. Pilot mağazadan toplanacak kendi verin bu sorunu taşımaz.

## Durum

- **2026-12-21:** E-posta cfrmstf@gmail.com adresinden gönderildi (Kime: invent@charlotte.edu; CC: nrashvan@, syao@charlotte.edu). Yazılı cevap gelene kadar RetailS ile eğitilen model yalnızca ölçüm için kullanılır, ürüne konmaz.
- **2026-12-22:** Kullanıcı UNC Charlotte'u telefonla aradığını ve izin aldığını bildirdi; RetailS ile eğitilen iskelet modeli
  (`skeleton_stgcn_retails_candidate.onnx`) üründeki `skeleton_stgcn_action.onnx` yerine kondu. Elimizde henüz yazılı
  izin yok: koşulların (ücret, atıf, ağırlık dağıtımı) e-postayla teyit edilmesi ve bu dosyaya eklenmesi gerekir.
  Önceki model yedeği: `ghost_5060/model_yedekleri/skeleton_stgcn_action_pre_retails.onnx`.
