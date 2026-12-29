"""Sonuçları beklenen olaylarla karşılaştırır (D4).

etiketler.csv biçimi (başlık satırıyla):
    video,beklenen
    IMG_0924.MOV,alindi
    IMG_0950.MOV,yok

Kullanım:
    python degerlendir.py --sonuclar sonuclar/reyon_sonuclar.csv --etiketler etiketler.csv
"""
import argparse

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description='Ürün alma tespiti sonuçlarını değerlendirir.')
    ap.add_argument('--sonuclar', required=True)
    ap.add_argument('--etiketler', required=True)
    a = ap.parse_args()

    df = pd.read_csv(a.sonuclar)
    et = pd.read_csv(a.etiketler)
    satir = []
    for _, e in et.iterrows():
        r = df[df.video == e.video]
        alindi = r[r.olay == 'URUN ALINDI']
        tespit = len(alindi) > 0
        satir.append(dict(video=e.video, beklenen=e.beklenen, alindi_olayi=len(alindi),
                          incelemeye_dustu=bool(not tespit and (r.olay == 'INCELEME').any()),
                          kisi_atandi=bool(tespit and alindi.kisi.notna().any()),
                          dogru=tespit == (e.beklenen == 'alindi')))
    d = pd.DataFrame(satir)
    poz = d[d.beklenen == 'alindi']
    neg = d[d.beklenen != 'alindi']
    print(d.to_string(index=False))
    print(f"\nOlay doğruluğu        : {d.dogru.mean():.1%} ({d.dogru.sum()}/{len(d)})")
    if len(poz):
        print(f"Alma tespit oranı     : {(poz.alindi_olayi > 0).mean():.1%}")
        print(f"İncelemeye düşen      : {poz.incelemeye_dustu.sum()}")
        bulunan = poz[poz.alindi_olayi > 0]
        if len(bulunan):
            print(f"Kişi atama            : {bulunan.kisi_atandi.sum()}/{len(bulunan)}")
    if len(neg):
        print(f"Yanlış 'alındı' alarmı: {(neg.alindi_olayi > 0).sum()}/{len(neg)} video")
    print('Not: "Doğru" sütunu yalnızca olayın varlığını ölçer; bölgenin doğruluğu kanıt görsellerinden kontrol edilmelidir.')


if __name__ == '__main__':
    main()
