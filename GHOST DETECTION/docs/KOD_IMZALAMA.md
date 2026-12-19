# Ghost Detection Pro — Windows Kod İmzalama (Code Signing) Rehberi

Windows SmartScreen (*"Windows bilgisayarınızı korudu / Bilinmeyen yayıncı"*) uyarısını müşteri bilgisayarlarında tamamen kaldırmak için yürütülebilir dosyaların Microsoft tarafından güvenilen bir **OV / EV** veya **Azure Trusted Signing** sertifikasıyla imzalanması gerekir.

> **Önemli:** Yerel (self-signed) sertifikalar yalnızca kendi pilot cihazlarınızda test içindir; rastgele müşteri bilgisayarlarında SmartScreen uyarısını kaldırmaz.

## 1. Sertifika Seçenekleri (Önerilen)
1. **Microsoft Azure Trusted Signing** *(En hızlı ve ekonomik — aylık ~\$9,99, SmartScreen itibarı anında oturur)*
2. **Certum / Sectigo / DigiCert OV veya EV Kod İmzalama Sertifikası** *(Yıllık lisans, şirket veya şahıs doğrulamalı)*

## 2. Tüm İkili Dosyaları Tek Komutla İmzalama

`scripts/sign_release.ps1` betiği `core_engine.exe`, `updater_service.exe`, `GhostDetection.exe`, `ghost_native_core.dll` ve `dist\GhostDetection_Setup.exe` dosyalarını **SHA-256 + RFC 3161 zaman damgası** ile imzalar ve doğrular:

```powershell
# Seçenek A — Ticari PFX sertifikası ile:
.\scripts\sign_release.ps1 -PfxPath "C:\certs\ghost.pfx" -PfxPassword "SIFRENIZ"

# Seçenek B — EV USB Token / Windows Sertifika Deposu ile:
.\scripts\sign_release.ps1 -Thumbprint "SERTIFIKA_THUMBPRINT"

# Mevcut imzaları kontrol etme:
.\scripts\sign_release.ps1 -VerifyOnly
```

## 3. Inno Setup Kurulum ve Kaldırıcıyı (`unins000.exe`) Birlikte İmzalama

```powershell
& "C:\Users\PC\AppData\Local\Programs\Inno Setup 6\ISCC.exe" `
  /DGHOST_SIGNTOOL `
  "/Sghostsign=signtool.exe sign /fd SHA256 /f C:\certs\ghost.pfx /p SIFRENIZ /tr http://timestamp.digicert.com /td SHA256 $f" `
  "installer\GhostDetection.iss"
```
