# GEMINI Proje Standartlari (Vibe Coding Contract)

Bu belge, "Antigravity-only" projesinde yazilim ekibinin hizli, kontrollu ve
catismasiz (conflict-free) calismasi icin zorunlu kurallari ve entegrasyon
sozlesmelerini icerir.

---

## 1. Zorunlu Kurallar ve Oncelikler (Hard Rules)

### 1.1. En Ust Oncelikler
1. **Gizlilik:** Proje verileri ve kodlari ekip disina cikamaz.
2. **Tekrarlanabilirlik:** Kurulum ve calistirma her ortamda ayni sonucu
   vermelidir (lock dosyalari zorunludur).
3. **Contract Uyumu:** Moduller arasi iletisim sozlesmelerine tam uyum
   saglanmalidir.
4. **Mimari Once:** Mimari (modul sinirlari, veri akisi, sorumluluklar)
   yazili olarak belirlenmeden kod yazilmaz.

### 1.2. Zorunlu Kurallar
5. **Guvenlik (Failsafe):**
   - Manuel modda sinyal kaybinda 10 sn icinde gaz kes + tam sag
     dumen/kanatcik.
   - Otonom modda sinyal kaybinda RTL (Return-to-Launch) ve daire.
6. **Otonomi Sartı:** Musabaka suresinin en az %75’i otonom uculmalidir.
7. **Hiz Siniri:** Telemetri paketleri 1–2 Hz araliginda gonderilir.
   2 Hz uzeri hata (Error 3).
8. **Modul Ayrimi:** Her kod yalnizca kendi modulunun sorumlulugunda
   is yapar; baska modulun isine girmez.

### 1.3. Yasaklar
* **Yikici Komutlar:** `git push --force` vb. ekip onayi olmadan kullanilamaz.
* **Uydurma:** Test, log veya veri setlerinde manipulasyon yasaktir.
* **Turkce Karakter:** Kod, dosya, degisken, fonksiyon veya sinif
  isimlerinde kullanilamaz.
* **Fiziksel Mudahale:** Rakip IHA’lara fiziksel temas yasaktir.
* **Hazir Yazilim:** Otopilot donanimi hazir olabilir; gorev yazilimlari
  (gudum, kilitlenme, kacinma) ozgun gelistirilmelidir.
* **Kontrolsuz Vibe Coding:** Mimariyi, modul sinirlarini veya
  haberlesmeyi agent’a yazdirmak yasaktir.

---

## 2. Kodlama ve Isimlendirme Standartlari

| Oge | Kural | Ornek | Conflict Onleme Amaci |
| --- | --- | --- | --- |
| Degisken/Nesne | `lowerCamelCase` | `sensorData`, `hedefKoordinat` | Tutarlilik |
| Fonksiyon | `lowerCamelCase` + fiil | `calculatePosition()` | Amac netligi |
| Sinif | `PascalCase` | `TelemetryPacket` | Tip ayrimi |
| Sabit | `UPPER_SNAKE_CASE` | `MAX_SPEED` | Sabit netligi |
| Dosya | `snake_case` | `hss_kacinma.py` | OS uyumu |
| Klasor | kucuk harf | `utils` | OS uyumu |

### 2.1. Python Standartlari
* Girinti: 4 bosluk
* Satir Uzunlugu: maks. 88 karakter

---

## 3. Modul Sozlesmesi ve Entegrasyon

Moduller dogrudan script cagrimi ile degil, tanimli bir sozlesme uzerinden
haberlesir.

### 3.1. Modul Sorumluluklari

#### `goruntu_isleme`
* Rakip IHA tespiti
* Bounding box ve kilitlenme verisi
* **Karar vermez, manevra yapmaz**

#### `otonom`
* Kacinma, kilitlenme, kamikaze state
* HSS ve gudum karar mekanizmalari
* **Goruntu islemez**

#### `yer_istasyonu`
* Sunucu haberlesmesi
* Telemetri gonderimi
* Log ve kayit

### 3.2. Iletisim Mekanizmasi
* Tercih: **ZeroMQ (ZMQ)** veya **MQTT**
* Alternatif: **gRPC**

### 3.3. Paylasilan Protokol
* Konum: `shared/protocol/`
* Format: JSON Schema veya Protobuf
* Versiyonlama: `v1`, `v2` (geri uyumluluk korunur)

### 3.4. Contract Test
* Her modul, bagimli oldugu protokole karsi test icerir.
* CI uzerinde zorunludur.

---

## 4. Vibe Coding ve Agent Kullanim Kurallari

### 4.1. Nerede Kullanilabilir
* Yardimci fonksiyonlar
* Boilerplate kodlar
* Test taslaklari

### 4.2. Nerede Kullanilamaz
* Mimari kurulum
* Modul sinirlari
* Thread/async/state yonetimi
* Yarismaya giden API entegrasyonu

### 4.3. Agent Ciktisi
* Agent ile uretilen kod:
  1. Insan tarafindan okunur
  2. Gerekirse bastan yazilir
  3. Ondan sonra commit edilir

---

## 5. Bagimlilik Yonetimi (Dependency Governance)

Tek kaynak lock politikasi zorunludur.

| Dil | Arac | Kilit Dosyasi |
| --- | --- | --- |
| Python | Poetry veya uv | `poetry.lock` |
| C++ | vcpkg veya Conan | `vcpkg.json` |

### 5.1. Python Modul Bazli Kurulum
```bash
poetry install --sync -E ground --with dev

### 5.2. Code Review Kurallari
* Her pull request en az **1 ekip uyesi** tarafindan incelenmelidir.
* Review eden kisi:
  - Modul sinirlarinin ihlal edilmedigini
  - Sozlesme (contract) uyumunu
  - Yan etki (side-effect) risklerini
  kontrol eder.
* “LGTM” yorumu atmadan once kod **yerelde calistirilmis** olmalidir.

### 5.3. CI/CD Zorunluluklari
* Her branch icin otomatik:
  - Lint
  - Unit test
  - Contract test
  calismalidir.
* CI basarisiz olan branch **merge edilemez**.
* CI konfigurasyonu `scripts/ci/` altinda tutulur.

### 5.4. Loglama ve Telemetri Kurallari
* Log seviyeleri:
  - `DEBUG`: Gelistirme asamasi
  - `INFO`: Normal calisma
  - `WARN`: Anormal ama kritik olmayan durum
  - `ERROR`: Gorev etkileyen hata
* Telemetri ile log **ayri kanallar** uzerinden tutulur.
* Loglar:
  - Zaman damgali
  - Modul etiketli
  olmak zorundadir.

---

## 6. Test Stratejisi

### 6.1. Unit Test
* Her kritik fonksiyon icin unit test yazilmalidir.
* Goruntu isleme ve otonom modullerinde:
  - Matematiksel hesap
  - State gecisleri
  test edilir.

### 6.2. Entegrasyon Testi
* Modul–modul iletisimleri test edilir.
* Gercek donanim gerektirmeyen senaryolar mock ile calistirilir.

### 6.3. Simulasyon Testleri
* Ucus ve gorev senaryolari simulasyon ortaminda denenir.
* Simulasyon sonucu:
  - Log
  - Telemetri
  kaydi alinmalidir.

---

## 7. Dokumantasyon Kurallari

### 7.1. Modul README
Her modul kendi klasoru icinde `README.md` icermelidir:
* Modulun amaci
* Giris / cikis verileri
* Bagimli oldugu moduller
* Calistirma sekli

### 7.2. Mimari Dokuman
* Genel mimari `docs/architecture.md` altinda tutulur.
* Modul diyagramlari guncel tutulur.
* Mimari degisikliklerinde dokuman guncellenmeden kod merge edilmez.

---

## 8. Yarisma Oncesi Kilit (Freeze) Kurallari

* Yarisma oncesi belirlenen tarihte:
  - Yeni feature eklenmez
  - Sadece kritik bugfix yapilir
* Freeze sonrasinda:
  - Branch acmak ekip lideri onayina tabidir
  - Her degisiklik loglanir

---

## 9. Acil Durum Proseduru

* Kritik hata tespitinde:
  1. Gorev durdurulur
  2. Ekip bilgilendirilir
  3. Son stabil commit’e donulur
* “Hizli cozum” adina mimari ihlal **yapilmaz**.
