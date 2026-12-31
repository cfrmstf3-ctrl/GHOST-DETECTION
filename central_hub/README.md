# Merkez sunucu (Ghost Central Hub)

Mağazalardaki programların bağlandığı küçük sunucu: ikinci kontrol sorularını Gemini'ye iletir, lisansları ve hangi mağazanın
açık olduğunu tutar, isteyen mağazanın alarm videolarını yedekler. Sunucu kapanırsa mağazalarda tespit sürer; yalnız ikinci
kontrol başka adresten yapılır.

## Güncelleme

Bilgisayarında, bu klasörde:

```powershell
powershell -ExecutionPolicy Bypass -File SUNUCUYU-YUKLE.ps1
```

Sunucunun şifresini SSH sorar. Betik dosyaları gönderir, eski sürümü yedekler, yenisini başlatıp dener; yeni sürüm çalışmazsa ya
da verilerin tamamı yerinde değilse eskisine döner. Bağlantı koparsa işi kendi başına bitirir; komutu yeniden çalıştırmak
zararsızdır. Güvenlik duvarı (ufw) açıksa panel için 443 numaralı kapıyı açar.

## Neler şifreli

| Ne | Nasıl |
|---|---|
| Mağaza ile sunucu arası | TLS. Program, lisansları imzalayan anahtarın onayladığı sertifikayı tanır; başka sunucuya resim, video, lisans anahtarı göndermez. Şifresiz yalnız eski programların "açığım" bildirimi kabul edilir |
| Alarm videoları ve resimleri | Dosya dosya AES-256-GCM |
| Veritabanı | Lisans anahtarı, mağaza adı, e-posta, IP adresi, kamera adı, alarm nedeni, komutlar, Telegram bilgileri ayrı ayrı AES-256-GCM. Lisans ve bilgisayar numaraları açık, sunucu onlarla arama yapıyor |
| Ayarlar | `ayar.cred`: yalnız bu makinede açılır (systemd-creds). Yönetici şifresinin sadece özeti durur |
| Gemini'ye giden resimler | TLS ile iletilir, sunucuda saklanmaz ve günlüğe yazılmaz |

Şifreleme, diskin ya da bir yedeğin çalınmasına karşı korur. Sunucuyu ele geçiren (root şifresini bilen) biri anahtara da
ulaşır: şifre güçlü olmalı, daha iyisi SSH anahtarı kullanmak ve şifreyle girişi kapatmaktır.

## Ne kadar saklanır

Yedek videolar mağazanın seçtiği sürede, en geç 30 günde silinir. İletilen komutlar 30, günlük soru sayıları 90, yönetici
işlemleri 365 gün durur. 90 gün bağlanmayan mağazanın kaydı kendiliğinden silinir. Panelden silinen mağazanın yedekleri de silinir.

## Lisansı iptal etme

Panelde **Lisanslar** bölümünde **İptal Et** denen lisansı mağazadaki program günde bir kez sorduğunda öğrenir: haber verir, bir
gün sonra kameraları izlemeyi bırakır. **Aktif Et** denince en geç bir saat içinde yeniden başlar. **Askıya Al** yalnız bu
sunucunun hizmetlerini (ikinci kontrol, yedek) keser. Listede olmayan lisans önce altı karakterlik numarasıyla kaydedilir.
Mağazalar sunucuya ancak `GHOST_LICENSE_PRIVATE_KEY_HEX` ayarı girilmişse inanır.

## Ayar değiştirme

```sh
ssh -t root@93.177.102.28 /opt/ghost-hub/ayar.sh                  # hangi ayarlar var
ssh -t root@93.177.102.28 /opt/ghost-hub/ayar.sh GEMINI_API_KEY   # yeni değeri sorar
```

## Başka sunucuya taşıma

`ayar.cred` başka makinede açılmaz, veriler de `HUB_DATA_KEY` olmadan okunmaz. Taşımadan önce eski sunucuda
`systemd-creds decrypt --name=ghost-hub-ayar /opt/ghost-hub/ayar.cred -` çıktısını yeni sunucudaki `/opt/ghost-hub/.env` dosyasına
yaz, `data` klasörünü kopyala, `kur.sh` çalıştır.

## Testler

`python test_hub.py` ve `python test_kur.py` (ikincisi bir `sh` ister; Windows'ta `GHOST_SH` ile gösterilir).
