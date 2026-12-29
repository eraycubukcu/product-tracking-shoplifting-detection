"""Raf görüntülerinde ürün tespiti ve sayımı (M1) – eğitilmiş YOLO11n modeliyle.

Model SKU-110K alt kümesiyle eğitilmiştir (test: mAP@0,5 = 0,875). Model dosyası yoksa GitHub Release'ten indirilir.

Örnekler:
    python urun_tespit.py --goruntu raf.jpg
    python urun_tespit.py --goruntu fotograflar/ --cikti tespit_sonuclari/
    python urun_tespit.py --goruntu video.mp4      # videonun ilk karesi
"""
import argparse
import hashlib
import urllib.request
from pathlib import Path

import cv2
import pandas as pd

MODEL_URL = ('https://github.com/eraycubukcu/product-tracking-shoplifting-detection/'
             'releases/download/v1.0/urun_tespit_best.pt')
MODEL_SHA256 = '443e043aa789fd09bdc98e5e2da79895241968616db29fcd6e3f4eebe6bd099b'
RESIM = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
VIDEO = {'.mp4', '.mov', '.avi', '.mkv'}


def model_hazirla(yol):
    yol = Path(yol)
    if not yol.exists():
        yol.parent.mkdir(parents=True, exist_ok=True)
        print(f'Model indiriliyor: {MODEL_URL}')
        urllib.request.urlretrieve(MODEL_URL, yol)
    h = hashlib.sha256(yol.read_bytes()).hexdigest()
    if h != MODEL_SHA256:
        print(f'UYARI: model dosyasının SHA-256 özeti beklenenden farklı ({h[:12]}…)')
    return yol


def goruntu_oku(yol):
    if yol.suffix.lower() in VIDEO:
        c = cv2.VideoCapture(str(yol)); ok, kare = c.read(); c.release()
        return kare if ok else None
    return cv2.imread(str(yol))


def ciz(kare, kutular, guvenler):
    k = kare.copy()
    kalinlik = max(2, k.shape[1] // 600)
    for (x1, y1, x2, y2), g in zip(kutular.astype(int), guvenler):
        renk = (0, 200, 0) if g >= 0.5 else (0, 200, 255)
        cv2.rectangle(k, (x1, y1), (x2, y2), renk, kalinlik)
    metin = f'Urun sayisi: {len(kutular)}'
    olcek = k.shape[1] / 1200
    (w, h), _ = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, olcek, 2 * kalinlik)
    cv2.rectangle(k, (0, 0), (w + 20, h + 24), (0, 0, 0), -1)
    cv2.putText(k, metin, (10, h + 12), cv2.FONT_HERSHEY_SIMPLEX, olcek, (255, 255, 255), 2 * kalinlik, cv2.LINE_AA)
    return k


def main():
    ap = argparse.ArgumentParser(description='Raf görüntülerinde ürün tespiti ve sayımı.')
    ap.add_argument('--goruntu', required=True, help='Görüntü / video dosyası ya da klasör')
    ap.add_argument('--cikti', default='tespit_sonuclari')
    ap.add_argument('--model', default='modeller/urun_tespit_best.pt')
    ap.add_argument('--conf', type=float, default=0.25, help='En düşük güven (varsayılan 0,25)')
    ap.add_argument('--max-det', type=int, default=300, help='Görüntü başına en fazla tespit')
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(str(model_hazirla(a.model)))

    kaynak = Path(a.goruntu)
    dosyalar = sorted(p for p in kaynak.iterdir() if p.suffix.lower() in RESIM | VIDEO) if kaynak.is_dir() else [kaynak]
    cikti = Path(a.cikti); cikti.mkdir(parents=True, exist_ok=True)
    satirlar = []
    for p in dosyalar:
        kare = goruntu_oku(p)
        if kare is None:
            print(f'Okunamadı: {p}'); continue
        r = model.predict(kare, conf=a.conf, max_det=a.max_det, verbose=False)[0]
        kutular = r.boxes.xyxy.cpu().numpy(); guven = r.boxes.conf.cpu().numpy()
        cv2.imwrite(str(cikti / f'{p.stem}_tespit.jpg'), ciz(kare, kutular, guven))
        satirlar.append(dict(dosya=p.name, urun_sayisi=len(kutular),
                             ort_guven=round(float(guven.mean()), 3) if len(guven) else None))
        print(f'{p.name}: {len(kutular)} ürün')
    pd.DataFrame(satirlar).to_csv(cikti / 'urun_sayilari.csv', index=False)
    print(f'\nSonuçlar: {cikti.resolve()}')


if __name__ == '__main__':
    main()
