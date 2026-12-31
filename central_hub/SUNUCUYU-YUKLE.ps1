# Sunucudaki Ghost Central Hub'ı bu klasördeki sürümle günceller: dosyaları SSH ile gönderir, orada kur.sh'i çalıştırır,
# sonra dışarıdan dener. Sunucunun şifresini SSH sorar; bu betik onu görmez ve saklamaz.
#
#   $env:GHOST_HUB_HOST = "hub.alanadin.com"
#   powershell -ExecutionPolicy Bypass -File SUNUCUYU-YUKLE.ps1
param([string]$Sunucu = $env:GHOST_HUB_HOST, [string]$Kullanici = "root", [int]$SshKapisi = 22)
$ErrorActionPreference = "Stop"
$OutputEncoding = New-Object Text.ASCIIEncoding
if (-not $Sunucu) { throw "Sunucu adresi gerekli: -Sunucu <IP_veya_alan_adi> parametresi verin veya GHOST_HUB_HOST ortam degiskenini ayarlayin." }

$dosyalar = "hub_server.py", "hub_db.py", "hub_tls.py", "hub_ui.py", "hub_vault.py", "license_crypto.py", "backup_hub.py", "enable_domain_tls.sh", "kur.sh", "ayar.sh"
Write-Host "`nSunucu: $Sunucu"
Write-Host "Güncelleme sırasında sunucu programı kısa bir süre durur; mağazalardaki tespit çalışmaya devam eder."
Write-Host "Yeni sürüm çalışmazsa sunucu kendiliğinden eski sürüme döner.`n"

$adres = ""
if ($Sunucu -match '^\d+(\.\d+){3}$') {
    Write-Host "Yönetim paneli tarayıcıda uyarısız açılsın diye ücretsiz bir Let's Encrypt sertifikası da alınabilir."
    Write-Host "E dersen sunucuya certbot kurulur ve şu şartları kabul etmiş olursun: https://letsencrypt.org/repository/"
    if ((Read-Host "Sertifika alınsın mı? (E/H)") -match '^\s*[eE]') { $adres = $Sunucu }
}

$paket = [IO.Path]::GetTempFileName()
try {
    tar.exe -C $PSScriptRoot -czf $paket $dosyalar
    if ($LASTEXITCODE -ne 0) { throw "Dosyalar paketlenemedi." }
    $veri = [Convert]::ToBase64String([IO.File]::ReadAllBytes($paket))
} finally { Remove-Item $paket -Force }

Write-Host "`nŞimdi SSH sunucunun şifresini soracak (yazarken ekranda görünmez).`n"
$uzakta = 'umask 077; d=$(mktemp -d) && tr -cd ''A-Za-z0-9+/='' | base64 -d | tar -xz -C $d && sed -i ''s/\r$//'' $d/* && sh $d/kur.sh ' + $adres + '; s=$?; rm -rf $d; exit $s'
$veri | ssh.exe -p $SshKapisi "$Kullanici@$Sunucu" $uzakta
if ($LASTEXITCODE -ne 0) {
    Write-Host "`nYÜKLENEMEDİ. Yukarıdaki satırlar nedenini söylüyor."
    exit 1
}

# Buradan, yani dışarıdan da çalışıyor mu? (-k: sunucunun kendi sertifikasını tarayıcılar tanımaz, mağazalar tanır.)
$saglik = "$(curl.exe -k -s -m 15 "https://${Sunucu}:80/health")"
if ($saglik -match '"proof": ?"') { Write-Host "`nDışarıdan da denendi: bağlantı şifreli ve sunucu kimliğini kanıtlıyor." }
else { Write-Host "`nDİKKAT: sunucu dışarıdan şifreli cevap vermedi. Gelen: $saglik" }
$panel = if ("$(curl.exe -k -s -m 10 "https://$Sunucu/health")" -match '"ok"') { "https://$Sunucu/" } else { "https://${Sunucu}:80/" }
Write-Host "Yönetim paneli artık yalnız bu adreste: $panel"
