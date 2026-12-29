# Yapay Zekâ ile Ürün Takibine Dayalı Mağaza Hırsızlığı Tespiti

**Product Tracking-Based Shoplifting Detection with Artificial Intelligence**

Güvenlik kamerası görüntülerinden mağazadaki yüksek değerli ürünleri izleyen ve alınan her ürünün akıbetini belirleyen bir adli video analizi sistemi. Sistem kimseyi doğrudan suçlamaz; yalnızca şüpheli olayları zaman damgalı bir kanıt zinciriyle insan incelemesine sunar.

> Adli Bilişim dersi dönem projesi.

---

## Hızlı başlangıç

Kendi videolarınızla denemenin en kolay yolu: **[`demo_colab.ipynb`](demo_colab.ipynb)** dosyasını Google Colab'da açın,
T4 GPU seçin ve hücreleri sırayla çalıştırın (kurulum gerektirmez).

Kendi bilgisayarınızda ya da sunucuda:

```bash
git clone https://github.com/eraycubukcu/product-tracking-shoplifting-detection
cd product-tracking-shoplifting-detection
pip install -r requirements.txt

python analiz.py --video videom.mp4                 # tek video
python analiz.py --video videolar/ --cikti sonuclar  # klasördeki tüm videolar
python dogrula.py --sonuclar sonuclar/reyon_sonuclar.csv --videolar videolar/   # SHA-256 doğrulaması
python degerlendir.py --sonuclar sonuclar/reyon_sonuclar.csv --etiketler etiketler.csv

python urun_tespit.py --goruntu raf.jpg            # raf fotoğrafında ürün tespiti ve sayımı (M1)
```

Modeller (YOLO11-seg, YOLO11-pose) ilk çalıştırmada otomatik indirilir. GPU varsa otomatik kullanılır; CPU'da da çalışır
(daha yavaş). Çıktılar: `reyon_sonuclar.csv` (olay, kişi, alınma anı, gerekçe, SHA-256), `kanit/` (önce / temas / sonra
görselleri) ve `<video>_sonuc.mp4` (işaretli video).

**İyi sonuç için video önerileri:** sabit kamera; video boş rafla başlayıp boş rafla bitsin; ürünü alan kişinin omzu ve
kolu görünsün; alınan ürünün arkasında aynı üründen olmasın.

### Eğitilmiş model

Ürün tespit modeli (YOLO11n, SKU-110K alt kümesiyle 30 epoch eğitildi; test mAP@0,5 = 0,875) ve ürün tanıma ayarları
**[Release v1.0](https://github.com/eraycubukcu/product-tracking-shoplifting-detection/releases/tag/v1.0)** altında
paylaşılmıştır. `urun_tespit.py` modeli ilk çalıştırmada otomatik indirir ve SHA-256 özetini doğrular.

| Dosya | Açıklama | SHA-256 |
| --- | --- | --- |
| `urun_tespit_best.pt` | YOLO11n ürün tespit ağırlıkları (tek sınıf: ürün), 5,5 MB | `443e043a…bd099b` |
| `urun_tanima_ayar.json` | Ürün tanıma: seçilen model (CLIP + DINOv2), "bilinmeyen ürün" eşiği 0,78, 5 kayıt fotoğrafı | – |

Model, SKU-110K veri kümesinin kullanım koşulları çerçevesinde yalnızca eğitim ve araştırma amaçlıdır.

## Problem

Mevcut hırsızlık tespit sistemlerinin çoğu kişinin **hareketine** bakarak karar verir. Bu yaklaşım ürünün sonunda nereye gittiğini bilmediği için, ürünü inceleyip başka bir rafa bırakan ya da vazgeçip geri koyan **masum müşterileri yanlışlıkla şüpheli** olarak işaretleyebilir.

Bu proje odağı kişinin hareketinden **ürünün yolculuğuna** kaydırır. Vitrinden alınan her ürün için şu soruyu yanıtlar:

| Ürün alındıktan sonra… | Sistemin kararı |
| --- | --- |
| Kasada okutuldu | ✅ Satıldı |
| Vitrine geri kondu | ✅ Geri kondu |
| Mağazada başka bir yerde bırakıldı | ⚠️ Yanlış yerde – personele uyarı, hırsızlık alarmı yok |
| Kasaya uğramadan çıkışa götürüldü | 🚨 Şüpheli olay – adli rapor üretilir, insan incelemesine gider |

## Nasıl çalışır?

```mermaid
flowchart TD
    V[Kamera videosu] --> M12[M1–M2 Ürünü bul ve tanı<br/>YOLO11 + CLIP/DINOv2]
    F[Ürün kayıt fotoğrafları] --> M12
    V --> M45[M4–M5 Kişi takibi<br/>YOLO11-pose + ByteTrack<br/>kol hareketiyle atama]
    V --> M6[M6 Başka yere bırakma<br/>arka plan çıkarma + CLIP]
    M12 --> M3[M3 Vitrin/raf durumu<br/>hizalama + yuva / önce-sonra farkı]
    M3 --> M7{{M7 Karar<br/>durum makinesi}}
    M45 --> M7
    M6 --> M7
    K[Kasa kaydı] --> M7
    M7 --> S1[Satıldı]
    M7 --> S2[Geri kondu]
    M7 --> S3[Yanlış yerde]
    M7 --> S4[Şüpheli olay]
    S4 --> M8[M8 Adli rapor<br/>zaman damgası, kanıt kareleri, SHA-256]
```

| # | Modül | Teknik |
| --- | --- | --- |
| M1 | Ürün tespiti | YOLO11, tek sınıf, SKU-110K ile eğitilmiş |
| M2 | Ürün tanıma | CLIP + DINOv2 birleşik embedding + kosinüs benzerliği (yeni ürün yeniden eğitim olmadan birkaç fotoğrafla eklenir) |
| M3 | Vitrin/raf durumu | Görüntü hizalama (ORB + RANSAC homografi) · sabit vitrinde yuva eşleştirme (NCC + histerezis) · rafta kişi maskeli (YOLO11-seg) önce/sonra farkı |
| M4 | Kişi takibi | YOLO11-pose + ByteTrack |
| M5 | Ürünü alanı bulma | **En yakındaki kişi değil, kolunu yuvaya uzatan kişi:** bilek bölgede + kol açıklığı (omuz–bilek / kol boyu) + temas ile ürünün kaybolma anının örtüşmesi. Kimse uzanmadıysa sonuç "belirsiz" |
| M6 | Başka yere bırakma | Arka plan çıkarma (MOG2) + sabit nesne tespiti + CLIP eşleştirme *(planlandı, uygulanmadı)* |
| M7 | Karar | Ürün başına sonlu durum makinesi |
| M8 | Adli rapor | Önce / temas / sonra kanıt görselleri, zaman damgası, video ve kanıtlar için SHA-256 |

## Örnek çıktılar

**Ürün tespiti (M1):** SKU-110K ile eğitilen YOLO11n modelinin bir test görüntüsündeki tespitleri. Görüntü SKU-110K test kümesindendir.

<img src="docs/urun_tespiti_ornek.jpg" width="420" alt="Raftaki ürünlerin YOLO11n ile tespiti">

**Ürün alma tespiti (M3 + M5):** Sabit kamerayla çekilen market reyonu videosu. Kişi takip edilir, kolunu rafa uzattığı anda ürün yuvası yeşil, ürün raftan ayrıldığında kırmızı olur ve olay alan kişiye atanır. Kişinin yüzü gizlilik için bulanıklaştırılmıştır.

<img src="docs/reyon_ornek.gif" width="480" alt="Reyondan ürün alma tespiti">

**Kanıt görseli (M8):** Her olay için ürünün alınmadan önceki hâli, elin ürüne temas ettiği an ve sonrası tek görselde, zaman damgası ve kişi numarasıyla kaydedilir.

<img src="docs/kanit_ornek.jpg" width="720" alt="Önce / temas / sonra kanıt görseli">

## Depo yapısı

| Not defteri | İçerik | Durum |
| --- | --- | --- |
| `analiz.py` | Komut satırı aracı: videoları işler, sonuç tablosu, kanıt görselleri ve işaretli video üretir | ✅ |
| `urun_tespit.py` | Raf görüntülerinde ürün tespiti ve sayımı (M1); eğitilmiş modeli Release'ten indirir | ✅ |
| `ayarlar/urun_tanima_ayar.json` | Ürün tanıma ayarları (M2) | ✅ |
| `dogrula.py` | Delil bütünlüğü: video ve kanıtların SHA-256 özetlerini doğrular (D7) | ✅ |
| `degerlendir.py` | Sonuçları beklenen olaylarla karşılaştırır (D4) | ✅ |
| `urun_takip/` | Python paketi: `cekirdek.py` (hizalama, kişi maskesi, boşalan bölge, NCC, kol açıklığı, atama, SHA-256), `analiz.py` (akış), `cizim.py` (görseller) | ✅ |
| `demo_colab.ipynb` | Kurulumsuz Colab demosu: video yükle → sonuçlar | ✅ |
| `00_veri_hazirligi.ipynb` | Veri setlerini indirir, alt kümeleri ayıklar, Drive'a kaydeder | ✅ |
| `01_urun_tespiti.ipynb` | M1 eğitimi ve değerlendirmesi (D1) | ✅ |
| `02_urun_tanima.ipynb` | M2 ürün tanıma (D3) | ✅ |
| `03_vitrin_sayimi.ipynb` | M3 ilk yöntem: tespit tabanlı vitrin sayımı (D2 karşılaştırma) | ✅ |
| `04_kisi_takibi.ipynb` | M3 yuva yöntemi + M4–M5 kişi takibi + M7 karar (kasa/çıkış bölgeleri) | ✅ sentetik test |
| `04b_reyon_alma_tespiti.ipynb` | Gerçek market reyonu videolarında M3 + M5 + kanıt görselleri ve SHA-256 (D4) | ✅ |
| `05_anlik_goruntu_karsilastirma.ipynb` | Anlık görüntü karşılaştırma yöntemleriyle karşılaştırma (D6) | ✅ |

`urun_takip/` paketi ve `analiz.py`, raporda verilen sonuçları üreten `04b` not defterindeki kodun aynısını kullanır
(varsayılan parametreler aynıdır).

## Deneyleri yeniden üretme (not defterleri)

Deney not defterleri **Google Colab** üzerinde çalışır; veriler **Google Drive**'da tutulur.

1. Not defterini Colab'da açın (GitHub sekmesinden ya da "Not defteri yükle" ile).
2. `00_veri_hazirligi.ipynb` ile veri setlerini bir kez hazırlayın. Veriler `MyDrive/proje/data/` altına kaydedilir.
3. Diğer not defterlerini sırayla çalıştırın. Eğitim için **T4 GPU** çalışma zamanı seçin.

Her not defteri, bağlantı koptuğunda kaldığı yerden devam edecek ve tamamlanmış adımları atlayacak şekilde yazılmıştır.

**Kaggle erişimi:** RPC veri seti için bir Kaggle API token'ı gerekir. Token'ı yalnızca Colab oturumunda kullanın; not defterine yazılı olarak bırakmayın ve depoya göndermeyin.

## Veri setleri

Veri setleri **lisansları gereği bu depoda paylaşılmaz**. `00_veri_hazirligi.ipynb` onları kaynaklarından indirip yalnızca gereken alt kümeleri kullanır.

| Veri seti | Kullanım | Kullanılan alt küme |
| --- | --- | --- |
| [SKU-110K](https://github.com/eg4000/SKU110K_CVPR19) | Ürün tespiti eğitimi | 2000 eğitim, 200 doğrulama, 500 test görüntüsü |
| [RPC](https://rpc-dataset.github.io) | Ürün tanıma testi | 30 ürün × (5 kayıt + 20 test) kesit |
| [ABODA](https://github.com/kevinlin311tw/ABODA) | Bırakılan nesne tespiti testi (M6) | Planlandı; M6 uygulanmadığı için kullanılmadı |
| Kendi demo videolarımız | Uçtan uca test | Masa vitrini: 11 video · Market reyonu 1. çekim: 18 video (elde, yakın) · 2. çekim: 20 video (sabit, çapraz açı) · kişisel veri içerdiği için paylaşılmaz |

## Değerlendirme

D1: YOLO11n, 2000 SKU-110K görüntüsüyle 30 epoch eğitildi; test görüntülerinde görüntü başına ortalama ~149 ürün bulunur (en fazla 533). Değerlendirmede `max_det=300` kullanıldığı için ürün sayısı 300'ü aşan birkaç görüntüde duyarlılık bu sınırdan etkilenir.

D3: RPC'de 30 ürün, ürün başına 5 kayıt + 20 test kesiti. Kayıt fotoğrafı sayısı 1 → 5'e çıkınca top-1 0,513 → 0,800 (birleşik model). Hatalar çoğunlukla aynı kategorideki benzer ambalajlı ürünler arasında.

D2: İlk yöntemde vitrindeki ürünler her karede YOLO ile sayıldı; masa videolarında **0/10** doğru sonuç alındı. Nedenler: (1) SKU-110K raf görüntüsünden masa vitrinine alan kayması (model kupa/kutu gibi ürünleri düşük güvenle buluyor; aynı model internetten alınan bir raf fotoğrafında 156 ürün buldu), (2) öndeki ürün alınınca arkadaki ürünün görünmesi sayımı düzeltiyor, (3) kameranın hafif titremesi. Bu nedenle sayım yerine **yuva** yöntemine geçildi: ilk karelerde ürün yuvaları bir kez bulunur, sonra her yuvanın ilk hâline benzerliği izlenir; kamera titremesi ORB + RANSAC hizalama ile giderilir. Sentetik testte (titremeli, örtülmeli) yalnızca alınan yuva doğru zamanda "alındı" işaretlendi.

D4 (reyon, 1. çekim): Market reyonunda elde çekilmiş 18 videonun her birinde bir ürün alındı. Kamera sürekli hareket ettiği için yuva yerine kişi maskeli önce/sonra farkı kullanıldı.

| Sonuç | Video |
| --- | --- |
| Ürün alındı – alınan ürünün yeri doğru bulundu | 11/18 (%61) |
| Kaçırıldı ama kol uzanması görüldüğü için İNCELEME'ye düştü | 7/18 |
| Hiç fark edilmeden kaçırılan | 0/18 |
| Yanlış "ürün alındı" (yanlış bölge) | 0 |
| Alma olaylarında kişinin kol hareketiyle atanması | 4/11 |

İncelemeye düşen videoların nedenleri: videonun kol rafa uzanmışken başlaması (ürünün alınmadan önceki hâli hiç görünmüyor) ve alınan ürünün arkasında aynı üründen bulunması (raf önce ve sonra aynı görünüyor). Kişi atanamayan almalar yakın çekimlerdir: kadrajda yalnızca el bulunduğu için omuz–dirsek–bilek iskeleti çıkarılamadı. Tavana monte, geniş açılı mağaza kamerasında bu kısıtın büyük ölçüde ortadan kalkması beklenir. Kişi maskesi eklenmeden önceki sürümde kişinin gövdesi 8 kez "değişen bölge" sanılmıştı; maskeleme bu yanlış bölgelerin tamamını giderdi.

D4 (reyon, 2. çekim): 1. çekimdeki hataların çoğu çekim koşullarından kaynaklandığı için videolar yeniden çekildi: telefon sabit, reyona çapraz ve göz hizasının biraz üstünde; her video boş rafla başlayıp boş rafla bitiyor; kişinin üst vücudu görünüyor. 20 videonun her birinde bir ürün alındı. Kanıt görsellerinin tamamı tek tek kontrol edildi.

| Sonuç | 1. çekim (elde, yakın) | 2. çekim (sabit, çapraz) |
| --- | --- | --- |
| Ürün alındı – alınan ürünün yeri doğru bulundu | 11/18 (%61) | **18/20 (%90)** |
| Kaçırıldı ama İNCELEME'ye düştü | 7/18 | 2/20 |
| Hiç fark edilmeden kaçırılan | 0 | 0 |
| Yanlış "ürün alındı" | 0 | 0 |
| Alma olaylarında kişinin kol hareketiyle atanması | 4/11 (%36) | **17/18 (%94)** |
| Gereksiz İNCELEME kaydı (alma dışı bölge) | – | 6 (4 videoda) |

- 2. çekim, kişi atamada bir iyileştirme de içeren sonraki kod sürümüyle çalıştırıldı (iskeleti bölgede görülemeyen almalar, zamanı örtüşen kol uzanmasına atanır). Bu yüzden kişi atamadaki artışın bir kısmı koddan, bir kısmı çekim koşullarından gelir.
- Kaçan 2 videoda (0931, 0935) alınan ürünler kameraya uzak ve küçüktü (değişen bölge ~860 piksel, en küçük bölge eşiği ~2.070 piksel). Eşik düşürülünce iki video da doğru tespit edildi; ancak bu ayar 20 videonun tamamında denenmediği için sonuçlara dahil edilmedi.
- Gereksiz İNCELEME kayıtlarının çoğu, yürürken aşağı sarkan kolun "uzanma" sanılmasından kaynaklanır; olay kaçırmaya ya da yanlış suçlamaya yol açmaz, inceleme yükünü artırır.
- Takipçi aynı kişiye zaman zaman yeni numara veriyor (ör. tek kişilik videoda "kişi 10"); atama doğru, numaralar tutarsız.

| Deney | Ölçüt | Hedef | Sonuç |
| --- | --- | --- | --- |
| D1 Ürün tespiti | mAP@0,5 (SKU-110K test, 500 görüntü) | Raporlanacak | mAP@0,5 = 0,875 · mAP@0,5:0,95 = 0,524 · P = 0,885 · R = 0,807 |
| D2 Vitrin sayımı | Doğru sayım oranı | ≥ %95 | Tespit tabanlı sayım: 0/10 (masa videoları) → yuva yöntemine geçildi; sentetik testte doğru |
| D3 Ürün tanıma | Top-1 doğruluk (5 kayıt fotoğrafı) | Demo ürünlerinde ≥ %90 | RPC (30 ürün): CLIP 0,762 · DINOv2 0,735 · **CLIP+DINOv2 0,800**. Demo ürünleri: bekliyor |
| D4 Olay doğruluğu | Alma olayının ve alanın bulunması | ≥ %85 | Reyon 2. çekim (20 video, sabit kamera): alma **18/20 (%90)** · sessiz kaçırma 0 · yanlış alma 0 · kişi atama 17/18. 1. çekim (18 video, elde): 11/18 · kişi atama 4/11 |
| D5 Yanlış alarm | Masum müşterinin şüpheli işaretlenme oranı | Raporlanacak | İki reyon çekiminde (38 video) yanlış "ürün alındı" sonucu 0. Hiçbir şey alınmayan videolarla ayrıca ölçülmedi |
| D6 Karşılaştırma | Anlık görüntü karşılaştırma yöntemlerine göre bulma oranı ve yanlış alarm | Raporlanacak | Art arda görüntüler: en fazla %50 bulma, video başına 3–11 yanlış alarm · Kişisiz görüntüler: %78, 0,2–0,3 yanlış alarm, 1–2 sn gecikme · Önerilen: yanlış alarm 0, ürünü alan kişi belirlenir (bkz. 05 not defteri) |
| D7 Rapor bütünlüğü | Hash doğrulaması | %100 | `dogrula.py` ile video ve kanıt dosyalarının SHA-256 özetleri doğrulanır; değiştirilen dosya `DEĞİŞMİŞ` olarak raporlanır |

## Etik, gizlilik ve sınırlılıklar

- Sistem **karar vermez**; yalnızca şüpheli olayları kanıtlarıyla birlikte insan incelemesine sunar. Yapay zekâ çıktısı tek başına delil değildir.
- **Yüz tanıma yapılmaz**; kişiler yalnızca takip numarasıyla izlenir.
- Demo videolarında yalnızca izin veren katılımcılar yer alır; videolar KVKK gereği depoda paylaşılmaz.
- Sınırlılıklar: tek kamera, sahnelenmiş ve elde çekilmiş demo videoları, benzetilmiş kasa kaydı; reyon videolarında kasa ve çıkış kadrajda olmadığı için satıldı/şüpheli kararı yalnızca sentetik testlerle doğrulandı; arkasında aynı ürün bulunan ürünlerin alınması görüntüden ayırt edilemez (insan incelemesine gönderilir). Sistem yüksek değerli ürün vitrinine bakan sabit ve yakın bir kamera için tasarlanmıştır; genel amaçlı tavan kameralarında küçük ürünler, kalabalık ve tepeden görünüm nedeniyle başarımın düşmesi beklenir (sürekli güncellenen raf arka planı ve tepeden görünüm için öğrenen bir uzanma modeli gerekir).

## Kaynaklar

1. W. Sultani, C. Chen, M. Shah, "Real-world anomaly detection in surveillance videos," CVPR, 2018.
2. I. Muneer, M. Saddique, Z. Habib, H. G. Mohamed, "Shoplifting detection using hybrid neural network CNN-BiLSMT and development of benchmark dataset," Applied Sciences, 2023.
3. N. Rashvand vd., "Exploring pose-based anomaly detection for retail security: A real-world shoplifting dataset and benchmark," WACV, 2025.
4. E. Goldman vd., "Precise detection in densely packed scenes," CVPR, 2019.
5. M. Naphade vd., "The 6th AI City Challenge," CVPR Workshops, 2022.
6. P. Follmann vd., "MVTec D2S: Densely segmented supermarket dataset," ECCV, 2018.
7. X.-S. Wei vd., "RPC: A large-scale retail product checkout dataset," arXiv:1901.07249, 2019.
8. K. Lin vd., "Abandoned object detection via temporal consistency modeling and back-tracing verification for visual surveillance," IEEE TIFS, 2015.
9. Y. Zhang vd., "ByteTrack: Multi-object tracking by associating every detection box," ECCV, 2022.
10. A. Radford vd., "Learning transferable visual models from natural language supervision," ICML, 2021.
