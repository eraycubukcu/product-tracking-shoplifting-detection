# Yapay Zekâ ile Ürün Takibine Dayalı Mağaza Hırsızlığı Tespiti

**Product Tracking-Based Shoplifting Detection with Artificial Intelligence**

Güvenlik kamerası görüntülerinden mağazadaki yüksek değerli ürünleri izleyen ve alınan her ürünün akıbetini belirleyen bir adli video analizi sistemi. Sistem kimseyi doğrudan suçlamaz; yalnızca şüpheli olayları zaman damgalı bir kanıt zinciriyle insan incelemesine sunar.

> Adli Bilişim dersi dönem projesi.

---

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
    V --> M45[M4–M5 Kişi takibi<br/>YOLO11 + ByteTrack + pose]
    V --> M6[M6 Başka yere bırakma<br/>arka plan çıkarma + CLIP]
    M12 --> M3[M3 Vitrin durumu<br/>alındı / geri kondu]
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
| M3 | Vitrin durumu | Raf yuvası eşleştirme + zamansal yumuşatma |
| M4 | Kişi takibi | YOLO11 kişi tespiti + ByteTrack |
| M5 | Ürünü alanı bulma | YOLO11-pose bilek noktaları |
| M6 | Başka yere bırakma | Arka plan çıkarma (MOG2) + sabit nesne tespiti + CLIP eşleştirme |
| M7 | Karar | Ürün başına sonlu durum makinesi |
| M8 | Adli rapor | Zaman damgalı HTML/PDF rapor, SHA-256 ile delil bütünlüğü |

## Depo yapısı

| Not defteri | İçerik | Durum |
| --- | --- | --- |
| `00_veri_hazirligi.ipynb` | Veri setlerini indirir, alt kümeleri ayıklar, Drive'a kaydeder | ✅ |
| `01_urun_tespiti.ipynb` | M1 eğitimi ve değerlendirmesi (D1) | ✅ |
| `02_urun_tanima.ipynb` | M2 ürün tanıma (D3) | ✅ |
| `03_kisi_takibi.ipynb` | M4–M5 kişi takibi ve ürünü alanı bulma | ⏳ |
| `04_karar_ve_rapor.ipynb` | M3, M6, M7, M8 ve uçtan uca çalışma | ⏳ |
| `05_degerlendirme.ipynb` | D2, D4–D7 deneyleri | ⏳ |

## Kurulum ve çalıştırma

Proje tamamen **Google Colab** üzerinde çalışır; veriler **Google Drive**'da tutulur.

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
| [ABODA](https://github.com/kevinlin311tw/ABODA) | Bırakılan nesne tespiti testi | Tamamı (11 video) |
| Kendi demo videolarımız | Uçtan uca test | 5 senaryo, ~25 video (kişisel veri içerdiği için paylaşılmaz) |

## Değerlendirme

D1: YOLO11n, 2000 SKU-110K görüntüsüyle 30 epoch eğitildi; test görüntülerinde görüntü başına ortalama ~149 ürün bulunur (en fazla 533, değerlendirmede `max_det=533`).

D3: RPC'de 30 ürün, ürün başına 5 kayıt + 20 test kesiti. Kayıt fotoğrafı sayısı 1 → 5'e çıkınca top-1 0,513 → 0,800 (birleşik model). Hatalar çoğunlukla aynı kategorideki benzer ambalajlı ürünler arasında.

| Deney | Ölçüt | Hedef | Sonuç |
| --- | --- | --- | --- |
| D1 Ürün tespiti | mAP@0,5 (SKU-110K test, 500 görüntü) | Raporlanacak | mAP@0,5 = 0,875 · mAP@0,5:0,95 = 0,524 · P = 0,885 · R = 0,807 |
| D2 Vitrin sayımı | Doğru sayım oranı | ≥ %95 | – |
| D3 Ürün tanıma | Top-1 doğruluk (5 kayıt fotoğrafı) | Demo ürünlerinde ≥ %90 | RPC (30 ürün): CLIP 0,762 · DINOv2 0,735 · **CLIP+DINOv2 0,800**. Demo ürünleri: bekliyor |
| D4 Olay doğruluğu | 4 sınıflı doğru sonuç oranı | ≥ %85 | – |
| D5 Yanlış alarm | Masum müşterinin şüpheli işaretlenme oranı | Raporlanacak | – |
| D6 Karşılaştırma | Ürün akıbetine bakmayan basit kurala göre yanlış alarm farkı | Raporlanacak | – |
| D7 Rapor bütünlüğü | Hash doğrulaması | %100 | – |

## Etik, gizlilik ve sınırlılıklar

- Sistem **karar vermez**; yalnızca şüpheli olayları kanıtlarıyla birlikte insan incelemesine sunar. Yapay zekâ çıktısı tek başına delil değildir.
- **Yüz tanıma yapılmaz**; kişiler yalnızca takip numarasıyla izlenir.
- Demo videolarında yalnızca izin veren katılımcılar yer alır; videolar KVKK gereği depoda paylaşılmaz.
- Sınırlılıklar: tek kamera, sahnelenmiş demo videoları, benzetilmiş kasa kaydı, kalabalık ve örtülme durumları.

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
