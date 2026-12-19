# Ghost Detection Pro — Windows Kod İmzalama (SmartScreen Kaldırma) Rehberi

Windows'un **"Windows bilgisayarınızı korudu / Bilinmeyen Yayımcı"** (SmartScreen) uyarısı, kurulum paketinin (`ghosttt.exe` / `GhostDetection_Setup.exe`) Microsoft tarafından tanınan bir **Sertifika Otoritesi (CA)** tarafından dijital olarak imzalanmamasından kaynaklanır.

> **Önemli gerçek:** Kendi kendine üretilen (*self-signed*) sertifikalar internetteki tanımadığın müşterilerin PC'lerinde SmartScreen'i **kaldırmaz**. Gerçek kurumsal dağıtım için kimliği doğrulanmış bir CA sertifikası şarttır.

---

## 1. Türkiye'den En Mantıklı Sertifika Seçenekleri (2025–2026)

| Seçenek | Kimler Alabilir? | Yaklaşık Maliyet | SmartScreen Etkisi | Kurulum Şekli |
| :--- | :--- | :---: | :--- | :--- |
| **Certum SimplySign Cloud (Standard / OV)** *(Önerilen Başlangıç)* | **Bireysel** veya Şirket (TR destekli) | ~\$100 – \$209 / yıl | Yayımcı adını hemen gösterir; birkaç kurulum + Microsoft bildirimiyle uyarı kalkar | **Bulut HSM** (kargo/USB yok, telefondan OTP ile anında imzalama) |
| **Certum SimplySign Cloud (EV)** *(Kurumsal / En Hızlı)* | Şirket (Şahıs / Ltd / AŞ) | ~\$299 – \$415 / yıl | SmartScreen güvenini çok hızlı kazanır + **Ghost Defender** Windows sürücü (WHQL) yolunu açar | **Bulut HSM** (USB kargo yok) |
| **Microsoft Azure Trusted Signing** | *(TR bireysel desteklenmiyor)* | \$9.99 / ay | Anında güven | Şu an bireysel için yalnızca ABD/Kanada'da açık |
| **Ücretsiz Pilot Sertifikası (Sadece kendi kurduğun PC'ler)** | Herkes | **0 TL** | Yalnızca senin elinle kök sertifika yüklediğin pilot mağaza PC'lerinde uyarıyı kaldırır | `scripts\sign_release.ps1 -CreateSelfSigned` |

---

## 2. Certum SimplySign Cloud Alınca Tek Komutla İmzalama (Hazır Altyapı)

Projedeki `installer/GhostDetection.iss`, `scripts/sign_release.ps1` ve `scripts/build_release.ps1` **tamamen hazır** hale getirildi:
- Paketlemeden önce iç EXE ve DLL'leri (`core_engine.exe`, `updater_service.exe`, `GhostDetection.exe`, `ghost_native_core.dll`) imzalar,
- Inno Setup içinden **kaldırma aracını (`unins000.exe`)** ve son **`GhostDetection_Setup.exe`** kurulum dosyasını çift zaman damgası (DigiCert + Certum + Sectigo yedeği) ile imzalar.

### Adım Adım (Windows'ta):
1. Certum'dan **SimplySign Cloud Code Signing** (OV veya EV) satın alıp kimlik/şirket doğrulamasını tamamlayın.
2. Windows PC'ye **SimplySign Desktop** uygulamasını kurup telefonunuzdaki SimplySign OTP koduyla giriş yapın (sertifika otomatik olarak Windows `Cert:\CurrentUser\My` deposunda görünür).
3. Sertifikanın parmak izini (Thumbprint) alın:
   ```powershell
   Get-ChildItem Cert:\CurrentUser\My -CodeSigningCert | Format-List Subject, Thumbprint, NotAfter
   ```
4. Tek komutla **tam imzalı** kurulum paketini üretin:
   ```powershell
   cd "GHOST DETECTION"
   .\scripts\build_release.ps1 -SignThumbprint "SERTIFIKA_THUMBPRINT_BURAYA"
   ```
   *(Sadece var olan EXE'leri imzalamak için: `.\scripts\sign_release.ps1 -Thumbprint "SERTIFIKA_THUMBPRINT_BURAYA"`)*
5. İmzayı doğrulayın:
   ```powershell
   .\scripts\sign_release.ps1 -VerifyOnly
   ```

---

## 3. Her Sürümde Mutlaka Yapılacak Ücretsiz Adım (0 TL — Microsoft SmartScreen Beyaz Liste)

Sertifika alsan da almasan da yeni bir sürüm çıkardığında `GhostDetection_Setup.exe` dosyasını Microsoft'a **"Software Developer"** olarak bildir:

1. Adres: https://www.microsoft.com/en-us/wdsi/filesubmission
2. **"Software developer"** seçeneğini seç.
3. `GhostDetection_Setup.exe` dosyasını (veya SHA-256 özetini) yükle, *"Incorrectly detected as malware / SmartScreen warning"* olarak gönder.
4. Microsoft genelde 24–48 saat içinde inceleyip temiz onayı verir; bu işlem hem **Windows Defender yanlış alarmını** hem de **SmartScreen itibar sürecini** ciddi biçimde hızlandırır.

---

## 4. İlk 1–5 Pilot Mağaza İçin Hemen Kullanabileceğin Ücretsiz Yöntem

İlk pilot kurulumları mağaza PC'sine kendin (veya AnyDesk ile) yapıyorsan:
1. Windows'ta bir kez çalıştır:
   ```powershell
   .\scripts\sign_release.ps1 -CreateSelfSigned
   ```
2. `dist\` klasöründe iki dosya oluşur:
   - `GhostDetection_PilotRoot.cer`
   - `Pilot_Sertifika_Kur.bat`
3. Pilot mağaza bilgisayarında `Pilot_Sertifika_Kur.bat` dosyasına sağ tıklayıp **"Yönetici olarak çalıştır"** dediğinde, o bilgisayar artık `GhostDetection_Setup.exe`'yi *"Ghost Detection Security"* imzalı güvenilir uygulama olarak açar.
