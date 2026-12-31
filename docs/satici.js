/*
 * Satıcı bilgileri. Sitedeki "İletişim" başlığında, satış sözleşmesinde, gizlilik metninde ve lisans e-postasında görünür.
 * İnternetten satış için bu bilgilerin sitede yazması zorunludur; boş alan varken siteden satış kapalı kalır.
 */
const SATICI = {
  unvan: "",        // şirketin ticaret unvanı; esnafta ad ve soyad
  adres: "",        // iş yerinin açık adresi
  vergi: "",        // vergi dairesi ve vergi kimlik numarası
  mersis: "",       // şirketler için zorunlu: MERSİS numarası
  telefon: "",
  eposta: "",       // iade ve kişisel veri başvuruları da buraya gelir
  kep: "",          // varsa
  oda: "",          // varsa bağlı olunan meslek odası
  satisAcik: false, // ödeme, deneme anahtarlarıyla baştan sona denendikten sonra true yapılır
  dolarIleSatis: false, // Stripe hesabı ister; Stripe Türkiye'deki firmalara hesap açmıyor (stripe.com/global)
};

/* satis.html'deki "Son güncelleme" günü. Alıcının hangi metni onayladığı siparişle birlikte saklanır. */
const SOZLESME_TARIHI = "31 Aralık 2026";

function saticiHazir() {
  return Boolean(SATICI.satisAcik && SATICI.unvan && SATICI.adres && (SATICI.vergi || SATICI.mersis) && SATICI.telefon && SATICI.eposta);
}

function saticiSatirlari() {
  if (!SATICI.unvan) {
    return ["Satıcının adı ve adresi henüz eklenmedi, bu yüzden siteden satış kapalı. Sorularınız için WhatsApp'tan yazabilirsiniz."];
  }
  const adlar = { unvan: "Satıcı", adres: "Adres", vergi: "Vergi dairesi ve no", mersis: "MERSİS", telefon: "Telefon", eposta: "E-posta", kep: "KEP", oda: "Meslek odası" };
  return Object.keys(adlar).filter(alan => SATICI[alan]).map(alan => `${adlar[alan]}: ${SATICI[alan]}`);
}

if (typeof document === "undefined") {
  module.exports = { SATICI, SOZLESME_TARIHI, saticiHazir, saticiSatirlari };
} else {
  document.querySelectorAll("[data-dolar]").forEach(parca => { parca.hidden = !SATICI.dolarIleSatis; });
  document.querySelectorAll("[data-satici]").forEach(kutu => {
    saticiSatirlari().forEach(satir => {
      const p = document.createElement("p");
      p.textContent = satir;
      kutu.append(p);
    });
  });
}
