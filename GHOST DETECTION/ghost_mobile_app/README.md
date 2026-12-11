# Ghost Detection Pro — Personel Mobil Uygulaması (Flutter Android & iOS)

Sıfır sunucu ve sıfır video bant genişliği maliyetli mağaza personeli bildirim uygulaması.

## Mimari (0 TL Altyapı)
- **Push Bildirimi (Firebase FCM HTTP v1 — Ücretsiz):** Telefon kilitli ve uygulama kapalıyken bile ekranı uyandırır.
- **Eşleşme & Durum (Firestore Spark — Ücretsiz):** Cihaz kaydı ve *"Ben İlgileniyorum"* durumunu senkronize eder.
- **Video İzleme (Doğrudan Mağaza PC'si — 0 TL):**
  - Mağaza Wi-Fi'ında: `http://<YEREL_IP>:8080/clips/<id>.mp4`
  - Mağaza dışında (4G/5G): Ücretsiz Cloudflare Tunnel (`https://*.trycloudflare.com/clips/<id>.mp4`)

## 3 Ekranlı Sade Akış
1. **QR Kurulum (`qr_setup_screen.dart`):** Kayıt/şifre yok, tek butonla mağaza QR kodunu okut.
2. **Canlı Alarm Akışı (`live_feed_screen.dart`):** 10 sn yeşil odak videosu (sessiz döngülü, dokununca tam ekran) + **Ben İlgileniyorum** (kart tüm çalışanlarda yeşile döner) + **Yanlış Alarm**.
3. **Vaka Geçmişi (`cases_history_screen.dart`):** Doğrulanmış vakalar + **Videoyu İndir / WhatsApp ile Paylaş**.

## Derleme (Android APK / iOS)
Firebase (`ghost-detection-d7425`, paket adı `com.ghostdetection.mobile`) SDK yapılandırma dosyaları (`android/app/google-services.json`, `ios/Runner/GoogleService-Info.plist`, `lib/firebase_options.dart`) projeye **hazır olarak eklendi**.

```bash
cd ghost_mobile_app
flutter create . --platforms=android,ios --org com.ghostdetection --project-name mobile
flutter pub get
flutter build apk --release
```
