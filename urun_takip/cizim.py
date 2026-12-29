"""İşaretli video ve kanıt görseli çizimi."""
import cv2
import numpy as np

from .cekirdek import KP_CONF

ISKELET = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12)]

def kutu_cokgen(b, H):
    """İlk karedeki kutuyu o anki kareye geri taşır."""
    k = np.float32([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(k, np.linalg.inv(H)).astype(np.int32)

def yazi(k, metin, org, renk, olcek=0.8, kalinlik=2):
    """Okunaklı olsun diye arkasında yarı saydam siyah kutu olan yazı."""
    (w, h), t = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, olcek, kalinlik)
    x, y = int(org[0]), int(org[1])
    x = max(0, min(x, k.shape[1] - w - 8)); y = max(h + 8, min(y, k.shape[0] - 4))
    alt = k[y - h - 8:y + t, x:x + w + 8]
    alt[:] = (alt * 0.35).astype(np.uint8)
    cv2.putText(k, metin, (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, kalinlik, cv2.LINE_AA)
    return h + t + 10

def ciz(f, H, olaylar, kisiler, t_sn):
    k = f.copy()
    for j, o in enumerate(olaylar, start=1):
        alindi = o['alinma_sn'] is not None and t_sn >= o['alinma_sn']
        renk = (0, 0, 255) if alindi else ((0, 165, 255) if o['olay'] == 'INCELEME' else (0, 200, 0))
        pol = kutu_cokgen(o['kutu'], H)
        cv2.polylines(k, [pol], True, renk, 3)
        yazi(k, str(j), (pol[:, 0, 0].min(), pol[:, 0, 1].min() - 4), renk, 0.7)
    gosterilen = set()
    for p in kisiler:
        kp = p['kp']
        for a, b in ISKELET:
            if kp[a, 2] >= KP_CONF and kp[b, 2] >= KP_CONF:
                cv2.line(k, (int(kp[a, 0]), int(kp[a, 1])), (int(kp[b, 0]), int(kp[b, 1])), (255, 255, 0), 2)
        for j in (9, 10):
            if kp[j, 2] >= KP_CONF:
                cv2.circle(k, (int(kp[j, 0]), int(kp[j, 1])), 7, (0, 255, 255), -1)
        if kp[6, 2] >= KP_CONF and p['id'] not in gosterilen:
            gosterilen.add(p['id'])
            yazi(k, f"Kisi {p['id']}", (kp[6, 0], kp[6, 1] - 20), (255, 255, 0), 0.7)
    # Olay paneli: sol üstte alt alta
    y = 10
    for j, o in enumerate(olaylar, start=1):
        kim = f"Kisi {o['kisi']}" if o['kisi'] is not None else 'kisi belirsiz'
        if o['olay'] == 'URUN ALINDI' and o['alinma_sn'] is not None and t_sn >= o['alinma_sn']:
            y += yazi(k, f"[{j}] URUN ALINDI - {kim} ({o['alinma_sn']:.2f} sn)", (10, y + 30), (0, 0, 255), 0.8)
        elif o['olay'] == 'INCELEME' and o['temas'] is not None and t_sn >= o['temas'][1]:
            y += yazi(k, f"[{j}] INCELEME - {kim}", (10, y + 30), (0, 165, 255), 0.8)
    yazi(k, f"{t_sn:.2f} sn", (10, k.shape[0] - 10), (255, 255, 255), 0.7)
    return k

def kanit_gorseli(once, sonra, temas_kare, b, baslik):
    x1, y1, x2, y2 = b.astype(int); w, h = x2 - x1, y2 - y1
    X1, Y1 = max(0, x1 - w), max(0, y1 - h // 2); X2, Y2 = min(once.shape[1], x2 + w), min(once.shape[0], y2 + h // 2)
    parcalar = []
    for ad, img in (('ONCE', once), ('TEMAS', temas_kare), ('SONRA', sonra)):
        p = img[Y1:Y2, X1:X2].copy()
        cv2.rectangle(p, (x1 - X1, y1 - Y1), (x2 - X1, y2 - Y1), (0, 0, 255), 2)
        p = cv2.resize(p, (int(p.shape[1] * 300 / p.shape[0]), 300))
        cv2.putText(p, ad, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        parcalar.append(p)
    panel = np.hstack(parcalar)
    ust = np.full((40, panel.shape[1], 3), 255, np.uint8)
    olcek = 0.7
    while olcek > 0.35 and cv2.getTextSize(baslik, cv2.FONT_HERSHEY_SIMPLEX, olcek, 2)[0][0] > panel.shape[1] - 16:
        olcek -= 0.05
    cv2.putText(ust, baslik, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, olcek, (0, 0, 0), 2, cv2.LINE_AA)
    return np.vstack([ust, panel])