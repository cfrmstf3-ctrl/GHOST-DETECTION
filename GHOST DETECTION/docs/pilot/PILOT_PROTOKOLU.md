# Ücretsiz Pilot Kullanım ve Veri İşleme Protokolü

**Tarih:** [GG.AA.YYYY]

## 1. Taraflar

**Mağaza (Veri Sorumlusu)**
- Unvan: [İŞLETME UNVANI]
- Vergi Dairesi / No: [VERGİ DAİRESİ / NO]
- Adres: [ADRES]
- Yetkili: [AD SOYAD], Tel: [TELEFON], E-posta: [E-POSTA]

**Geliştirici (Veri İşleyen)**
- Ad Soyad: [GELİŞTİRİCİ AD SOYAD], T.C. No: [T.C. NO]
- Adres: [ADRES], Tel: [TELEFON], E-posta: [E-POSTA]
- Geliştirici 18 yaşından küçükse, bu protokolü onun adına kanuni temsilcisi (velisi) imzalar:
  Veli Ad Soyad: [VELİ AD SOYAD], T.C. No: [VELİ T.C. NO]

## 2. Konu

Geliştiricinin yazdığı **Ghost Detection** mağaza kayıp önleme yazılımının ("Yazılım") mağazada **ücretsiz** olarak denenmesi ve mağaza kameralarından elde edilen, personelce etiketlenmiş olay kliplerinin **yalnızca Yazılımın tespit doğruluğunu geliştirmek** amacıyla kullanılması.

## 3. Süre

Pilot [BAŞLANGIÇ TARİHİ] tarihinde başlar ve [8] hafta sürer. Taraflardan biri 7 gün önceden yazılı (e-posta veya mesaj yeterli) bildirimle pilotu sona erdirebilir.

## 4. Ücret

Pilot süresince Yazılım için hiçbir ücret alınmaz, mağaza da Geliştiriciye hiçbir ödeme yapmaz. Pilot sonunda ücretli kullanıma geçmek tamamen mağazanın tercihidir ve ayrı bir sözleşme gerektirir.

## 5. Yazılımın Niteliği ve Sorumluluk

1. Yazılım **deneme aşamasındadır**. Uyarılar şüpheli hareketlere dikkat çekmek içindir; tek başına suç isnadı, müşteri durdurma, üst araması veya gözaltı için gerekçe **değildir**.
2. Personel, bir uyarı üzerine müşteriye yaklaşmadan önce görüntüyü kendisi değerlendirir. Müşteriyle ilgili her karar ve işlem mağazanın sorumluluğundadır.
3. Geliştirici, Yazılımın her hırsızlığı yakalayacağını veya yanlış alarm vermeyeceğini taahhüt etmez. Yazılım bazı olayları kaçırır, bazen de yanlış uyarı verir. Pilotun amacı bunun mağazada ne sıklıkta olduğunu görmek ve azaltmaktır.
4. Mağaza mevcut güvenlik önlemlerini (personel, kamera kaydı, alarm) pilot boyunca sürdürür.
5. Yazılımın ve tüm kaynak kodunun, modellerin ve pilot sonucunda geliştirilen yeni model sürümlerinin fikrî mülkiyeti **Geliştiriciye** aittir. Mağaza Yazılımı kopyalayamaz, satamaz, başkasına veremez.

## 6. Kişisel Verilerin İşlenmesi (KVKK)

1. Kamera görüntülerinin **veri sorumlusu mağazadır**. Mağaza, girişte ve kasa yanında hem genel KVKK tabelasını hem de [PILOT_KVKK_EK_AYDINLATMA.md](PILOT_KVKK_EK_AYDINLATMA.md) ek metnini görünür biçimde asar ve çalışanlarını yazılı olarak bilgilendirir.
2. Yazılım mağazadaki yerel bilgisayarda çalışır. Canlı görüntü internete gönderilmez. Mağaza kurulumda izin verirse, emin olunamayan bir ana ait en çok 10 küçük resim, herkesin başı kapatılarak, ikinci kontrol için Google Gemini hizmetine sorulur. Yazılım **yüz tanıma veya kimlik tespiti yapmaz.**
3. Geliştiriciye yalnızca **eğitim paketi** verilir. Paket ancak mağaza *Ayarlar → Gizlilik → Eğitim için kopya sakla* seçeneğini açtıysa dolar; mağaza yöneticisi yönetim panelinden (*Eğitim paketini indir*) kendisi oluşturur. Paket şunları içerir:
   - personelin "Doğru" veya "Yanlış" dediği uyarıların kısa video klipleri ve resimleri;
   - personelin bildirdiği, sistemin kaçırdığı olayların kamera ve saat bilgisi.

   Kliplerde ve resimlerde başlar kapatılır. **Arada bir yüz açık kalabilir;** paket bu yüzden kişisel veri gibi korunur.
4. Geliştirici (Veri İşleyen) eğitim paketini:
   - yalnızca Yazılımın tespit modellerini eğitmek ve ölçmek için kullanır;
   - kişileri tanımlamaya, izlemeye veya başka bir amaçla kullanmaya çalışmaz;
   - üçüncü kişilerle paylaşmaz, internette yayımlamaz, yurt dışındaki bir sunucuya yüklemez;
   - parola korumalı, şifreli bir diskte saklar. Teslim, şifreli USB bellekle elden veya mağazanın onayladığı şifreli bir kanalla yapılır;
   - eğitimde kullanıldıktan sonra en geç **12 ay** içinde ya da mağazanın yazılı talebiyle derhâl siler ve silindiğini yazılı olarak bildirir;
   - bir veri ihlali fark ederse mağazaya **24 saat** içinde bildirir.
5. Eğitilmiş model dosyaları kişisel veri içermez. Bu modeller pilot sonrasında Geliştiricinin diğer müşterilerine sunduğu sürümlerde kullanılabilir.
6. Sahnelenmiş hırsızlık çekimlerine yalnızca [GONULLU_ACIK_RIZA_FORMU.md](GONULLU_ACIK_RIZA_FORMU.md) formunu imzalamış gönüllüler katılır. Çekimler müşteri yokken veya müşterilerin görüntüye girmeyeceği şekilde yapılır.

## 7. Pilot Bitişi

Pilot sona erdiğinde:
- Geliştirici Yazılımı mağaza bilgisayarından kaldırır veya mağaza ücretli kullanıma geçer;
- mağaza bilgisayarındaki uyarı kayıtları mağazanın *Ayarlar → Gizlilik* bölümünde seçtiği sürede silinir; Yazılım kaldırılacaksa mağaza önce kayıtları siler;
- Geliştiricideki eğitim paketleri 6.4 maddesine göre silinir.

## 8. Diğer

Bu protokolde yazmayan konularda Türkiye Cumhuriyeti hukuku uygulanır. Protokol 2 nüsha olarak düzenlenmiş, taraflarca okunup imzalanmıştır.

| Mağaza Yetkilisi | Geliştirici | Geliştiricinin Velisi (18 yaş altıysa) |
| --- | --- | --- |
| Ad Soyad: | Ad Soyad: | Ad Soyad: |
| Kaşe / İmza: | İmza: | İmza: |
