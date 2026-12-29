"""Reyon videolarında ürün alma tespiti – komut satırı aracı.

Örnekler:
    python analiz.py --video ornek.mp4
    python analiz.py --video videolar/ --cikti sonuclar/
    python analiz.py --video videolar/ --min-alan 0.0008      # uzaktaki küçük ürünler için

Çıktılar (--cikti klasörü):
    reyon_sonuclar.csv         her olay: video, bölge, olay, kişi, alınma anı, temas, gerekçe, SHA-256
    kanit/<video>_bolgeN.jpg   önce / temas / sonra kanıt görseli
    <video>_sonuc.mp4          işaretli sonuç videosu
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from urun_takip import cekirdek
from urun_takip.analiz import analiz_et

UZANTILAR = {'.mp4', '.mov', '.avi', '.mkv'}


def main():
    ap = argparse.ArgumentParser(description='Reyondan ürün alma tespiti (ürün, alınma anı, ürünü alan kişi).')
    ap.add_argument('--video', required=True, help='Video dosyası ya da videoların bulunduğu klasör')
    ap.add_argument('--cikti', default='sonuclar', help='Çıktı klasörü (varsayılan: sonuclar)')
    ap.add_argument('--seg-model', default='yolo11n-seg.pt', help='Kişi maskesi modeli')
    ap.add_argument('--pose-model', default='yolo11n-pose.pt', help='Poz modeli')
    ap.add_argument('--min-alan', type=float, default=cekirdek.MIN_ALAN,
                    help=f'En küçük değişen bölge, kare alanına oranı (varsayılan {cekirdek.MIN_ALAN})')
    ap.add_argument('--fark-esik', type=float, default=cekirdek.FARK_ESIK,
                    help=f'Önce/sonra renk farkı eşiği (varsayılan {cekirdek.FARK_ESIK})')
    ap.add_argument('--video-yok', action='store_true', help='İşaretli sonuç videosunu yazma (daha hızlı)')
    a = ap.parse_args()

    cekirdek.MIN_ALAN = a.min_alan
    cekirdek.FARK_ESIK = a.fark_esik

    kaynak = Path(a.video)
    videolar = sorted(p for p in kaynak.iterdir() if p.suffix.lower() in UZANTILAR) if kaynak.is_dir() else [kaynak]
    if not videolar or not videolar[0].exists():
        sys.exit(f'Video bulunamadı: {kaynak}')

    from ultralytics import YOLO
    seg = YOLO(a.seg_model)
    cikti = Path(a.cikti); cikti.mkdir(parents=True, exist_ok=True)

    satirlar = []
    for v in videolar:
        t0 = time.time()
        try:
            satirlar += analiz_et(v, cikti, seg, a.pose_model, video_kaydet=not a.video_yok)
        except Exception as e:   # bir video bozuksa diğerleri işlensin
            print(f'  HATA ({v.name}): {e}')
            continue
        print(f'  bitti ({time.time() - t0:.0f} sn)')

    SUTUNLAR = ['video', 'bolge', 'olay', 'kisi', 'alinma_sn', 'temas', 'gerekce', 'durum',
                'kanit', 'kanit_sha256', 'video_sha256']
    df = pd.DataFrame(satirlar, columns=SUTUNLAR)
    df.to_csv(cikti / 'reyon_sonuclar.csv', index=False)
    pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 80)
    if len(df):
        print(df[['video', 'bolge', 'olay', 'kisi', 'alinma_sn', 'temas']].to_string(index=False))
    print(f'\nSonuçlar: {cikti.resolve()}')


if __name__ == '__main__':
    main()
