"""Delil bütünlüğü doğrulaması: video ve kanıt dosyalarının SHA-256 özetlerini sonuç tablosuyla karşılaştırır.

Kullanım:
    python dogrula.py --sonuclar sonuclar/reyon_sonuclar.csv --videolar videolar/
"""
import argparse
from pathlib import Path

import pandas as pd

from urun_takip.cekirdek import sha256


def main():
    ap = argparse.ArgumentParser(description='Kanıt ve videoların SHA-256 doğrulaması.')
    ap.add_argument('--sonuclar', required=True)
    ap.add_argument('--videolar', required=True, help='Analiz edilen videoların klasörü (ya da tek video)')
    a = ap.parse_args()

    df = pd.read_csv(a.sonuclar)
    kanit_klasoru = Path(a.sonuclar).parent / 'kanit'
    vk = Path(a.videolar)
    hata = 0
    for video, h in df.drop_duplicates('video')[['video', 'video_sha256']].itertuples(index=False):
        yol = vk / video if vk.is_dir() else vk
        durum = 'YOK' if not yol.exists() else ('TAMAM' if sha256(yol) == h else 'DEĞİŞMİŞ')
        hata += durum != 'TAMAM'
        print(f'[{durum:8}] video  {video}')
    for kanit, h in df.dropna(subset=['kanit'])[['kanit', 'kanit_sha256']].itertuples(index=False):
        yol = kanit_klasoru / kanit
        durum = 'YOK' if not yol.exists() else ('TAMAM' if sha256(yol) == h else 'DEĞİŞMİŞ')
        hata += durum != 'TAMAM'
        print(f'[{durum:8}] kanıt  {kanit}')
    print('\nTüm dosyalar doğrulandı.' if hata == 0 else f'\n{hata} dosya doğrulanamadı.')


if __name__ == '__main__':
    main()
