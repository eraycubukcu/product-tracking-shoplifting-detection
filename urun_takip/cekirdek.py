"""Çekirdek fonksiyonlar: hizalama, kişi maskesi, boşalan bölge, el teması, kişi atama, SHA-256.

Bu dosyadaki kod, raporda verilen sonuçları üreten 04b_reyon_alma_tespiti.ipynb not defterindeki kodla aynıdır.
Parametreler modül düzeyindedir; analiz.py komut satırından değiştirilebilir.
"""
import cv2, numpy as np, hashlib

GENISLIK = 960          # işleme çözünürlüğü (genişlik)
FARK_ESIK = 60          # önce/sonra renk farkı eşiği (LAB toplamı)
MIN_ALAN = 0.004        # boşalan bölge en az kare alanının bu oranı kadar olmalı
UC_KARE = 10            # "önce" ve "sonra" görüntüsü için baştan/sondan kaç kare
UZANMA_MIN_SN = 0.3     # kolun uzanmış kalması gereken en kısa süre
ONCE_ESIK = 0.85        # bölge "önceki hâline benziyor" eşiği (NCC)
SONRA_ESIK = 0.90       # bölge "son hâline benziyor" eşiği (NCC)
BILEK_PAY = 0.25        # bilek bölgenin bu oran kadar genişletilmiş kutusunda ise temas
KP_CONF = 0.3
KOL_ACIKLIK_ESIK = 0.85 # omuz–bilek / (omuz–dirsek + dirsek–bilek): 1'e yakın = kol uzanmış

_orb = cv2.ORB_create(4000)
_bf = cv2.BFMatcher(cv2.NORM_HAMMING)


def video_oku(yol):
    c = cv2.VideoCapture(str(yol)); fps = c.get(cv2.CAP_PROP_FPS) or 30; K = []
    while True:
        ok, f = c.read()
        if not ok: break
        K.append(cv2.resize(f, (GENISLIK, int(f.shape[0] * GENISLIK / f.shape[1]))))
    return K, fps


def hizala(kareler):
    """Her kareyi ilk kareye homografi ile hizalar (elde çekim titremesi / kayması)."""
    g0 = cv2.cvtColor(kareler[0], cv2.COLOR_BGR2GRAY); kp0, d0 = _orb.detectAndCompute(g0, None)
    hiz, Hs = [], []
    for f in kareler:
        H = np.eye(3)
        kp, d = _orb.detectAndCompute(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None)
        if d is not None and len(kp) > 20:
            es = [a for a, b in (p for p in _bf.knnMatch(d, d0, k=2) if len(p) == 2) if a.distance < 0.75 * b.distance]
            if len(es) >= 20:
                s = np.float32([kp[m.queryIdx].pt for m in es]); t = np.float32([kp0[m.trainIdx].pt for m in es])
                H2, _ = cv2.findHomography(s, t, cv2.RANSAC, 3)
                if H2 is not None: H = H2
        Hs.append(H)
        hiz.append(cv2.warpPerspective(f, H, (f.shape[1], f.shape[0])))
    return hiz, Hs


def _lab(x):
    return cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_BGR2LAB), (9, 9), 0).astype(np.int16)


def kisi_maskeleri(kareler, Hs, seg):
    """Kişi maskelerini (YOLO11-seg) çıkarır ve ilk kare koordinatlarına taşır."""
    M = []
    for f, H in zip(kareler, Hs):
        r = seg.predict(f, classes=[0], verbose=False, retina_masks=True)[0]
        m = np.zeros(f.shape[:2], np.uint8)
        if r.masks is not None:
            m = (r.masks.data.cpu().numpy().max(0) > 0.5).astype(np.uint8)
            m = cv2.resize(m, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_NEAREST)
        m = cv2.dilate(m, np.ones((25, 25), np.uint8))
        M.append(cv2.warpPerspective(m, H, (f.shape[1], f.shape[0]), flags=cv2.INTER_NEAREST))
    return M


def _temiz_ortanca(kareler, maskeler):
    """Kişinin kapatmadığı piksellerin ortancası (kişi arka plandan silinir)."""
    st = np.stack(kareler).astype(np.float32)
    gizli = np.stack([(m > 0) | (f.sum(2) == 0) for f, m in zip(kareler, maskeler)])
    st[gizli] = np.nan
    ort = np.nanmedian(st, 0)
    gorunur = ~np.isnan(ort[..., 0])
    return np.nan_to_num(ort).astype(np.uint8), gorunur


def bosalan_bolgeler(hiz, maskeler=None):
    """Videonun başı ile sonu arasında kalıcı olarak değişen (ürünü alınan) bölgeleri bulur.
    Kişi maskeleri verilirse kişinin kendisi değişim sayılmaz."""
    if maskeler is None:
        maskeler = [np.zeros(f.shape[:2], np.uint8) for f in hiz]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        once, g1 = _temiz_ortanca(hiz[:UC_KARE], maskeler[:UC_KARE])
        sonra, g2 = _temiz_ortanca(hiz[-UC_KARE:], maskeler[-UC_KARE:])
    gecerli = cv2.erode((g1 & g2).astype(np.uint8), np.ones((21, 21), np.uint8))
    d = np.abs(_lab(once) - _lab(sonra)).sum(2) * gecerli
    m = (d > FARK_ESIK).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    alan = once.shape[0] * once.shape[1]
    bolgeler = [np.array([x, y, x + w, y + h], float) for x, y, w, h, a in st[1:] if a >= MIN_ALAN * alan]
    return bolgeler, once, sonra, d


def uzanmalar(kisiler_kare, Hs, fps):
    """Kolun uzandığı aralıklar (kişi, başlangıç, bitiş, bileğin raftaki ortalama konumu)."""
    kayit = {}
    for t, (kisiler, H) in enumerate(zip(kisiler_kare, Hs)):
        for k in kisiler:
            for taraf, j in (('sol', 9), ('sag', 10)):
                if np.nan_to_num(kol_acikligi(k['kp'], taraf)) >= KOL_ACIKLIK_ESIK:
                    p = cv2.perspectiveTransform(k['kp'][j, :2].reshape(1, 1, 2).astype(np.float32), H)[0, 0]
                    kayit.setdefault(k['id'], []).append((t, p))
                    break
    sonuc = []
    for i, liste in kayit.items():
        grup = [liste[0]]
        for a in liste[1:] + [(10 ** 9, None)]:
            if a[0] - grup[-1][0] <= max(3, int(0.5 * fps)):
                grup.append(a); continue
            if (grup[-1][0] - grup[0][0]) / fps >= UZANMA_MIN_SN:
                sonuc.append(dict(kisi=i, bas_sn=grup[0][0] / fps, bit_sn=grup[-1][0] / fps,
                                  nokta=np.mean([g[1] for g in grup], 0)))
            grup = [a]
    return sonuc


def _ncc_hazirla(f, b):
    x1, y1, x2, y2 = b.astype(int)
    g = cv2.GaussianBlur(cv2.cvtColor(f[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 0)
    return (g - g.mean()) / (g.std() + 1e-6)


def zaman_cizelgesi(hiz, b, once, sonra, maskeler=None):
    """Bölgenin her karede önceki ve son hâline benzerliği. Kişinin kapattığı karelerde NaN (bilinmiyor)."""
    r0, r1 = _ncc_hazirla(once, b), _ncc_hazirla(sonra, b)
    x1, y1, x2, y2 = b.astype(int)
    s0, s1 = [], []
    for t, f in enumerate(hiz):
        if maskeler is not None and (maskeler[t][y1:y2, x1:x2] > 0).mean() > 0.3:
            s0.append(np.nan); s1.append(np.nan); continue
        c = _ncc_hazirla(f, b); s0.append(float((c * r0).mean())); s1.append(float((c * r1).mean()))
    return np.array(s0), np.array(s1)


def temas_ve_alinma(s0, s1, fps):
    """Alınma: bölgenin kalıcı olarak son hâline geçtiği an (kişinin kapattığı kareler sayılmaz).
    Temas: bölgenin önceki hâlini son gösterdiği an ile alınma arası (el/kol önünde)."""
    gecerli = ~np.isnan(s1)
    ok = np.where(gecerli, s1 >= SONRA_ESIK, False)
    alinma = None
    for i in np.flatnonzero(ok):
        kalan = gecerli[i:]
        if ok[i:][kalan].mean() > 0.9:
            alinma = int(i); break
    once_ok = np.flatnonzero(np.nan_to_num(s0, nan=-1) >= ONCE_ESIK)
    once_ok = once_ok[once_ok < alinma] if alinma is not None else once_ok
    once_bitis = int(once_ok[-1]) if len(once_ok) else 0
    temas = (once_bitis / fps, alinma / fps) if alinma is not None and alinma - once_bitis >= 2 else None
    return (alinma / fps if alinma is not None else None), temas


def _uzak(a, b):
    return float(np.hypot(*(a[:2] - b[:2])))


def kol_acikligi(kp, taraf):
    o, d, b = (5, 7, 9) if taraf == 'sol' else (6, 8, 10)
    if min(kp[o, 2], kp[d, 2], kp[b, 2]) < KP_CONF: return np.nan
    return _uzak(kp[o], kp[b]) / (_uzak(kp[o], kp[d]) + _uzak(kp[d], kp[b]) + 1e-6)


def kisileri_cikar(sonuc):
    if sonuc.boxes is None or sonuc.boxes.id is None or sonuc.keypoints is None: return []
    ids = sonuc.boxes.id.int().cpu().numpy(); kps = sonuc.keypoints.data.cpu().numpy()
    return [{'id': int(i), 'kp': k} for i, k in zip(ids, kps)]


def bilek_temaslari(kisiler_kare, Hs, b, fps):
    """Bilekleri ilk kare koordinatlarına taşır; bölgeye giren bilekleri kişi bazında toplar."""
    w, h = b[2] - b[0], b[3] - b[1]
    gb = np.array([b[0] - BILEK_PAY * w, b[1] - BILEK_PAY * h, b[2] + BILEK_PAY * w, b[3] + BILEK_PAY * h])
    kayit = {}
    for t, (kisiler, H) in enumerate(zip(kisiler_kare, Hs)):
        for k in kisiler:
            for taraf, j in (('sol', 9), ('sag', 10)):
                if k['kp'][j, 2] < KP_CONF: continue
                p = cv2.perspectiveTransform(k['kp'][j, :2].reshape(1, 1, 2).astype(np.float32), H)[0, 0]
                if gb[0] <= p[0] <= gb[2] and gb[1] <= p[1] <= gb[3]:
                    r = kayit.setdefault(k['id'], {'kareler': [], 'aciklik': []})
                    r['kareler'].append(t); r['aciklik'].append(kol_acikligi(k['kp'], taraf))
    return {i: {'bas_sn': min(r['kareler']) / fps, 'bit_sn': max(r['kareler']) / fps,
                'kare_sayisi': len(r['kareler']),
                'max_aciklik': float(np.nanmax(r['aciklik'])) if not np.all(np.isnan(r['aciklik'])) else np.nan}
            for i, r in kayit.items()}


def karar(alinma_sn, temas, bilekler):
    """Ürünü alan kişi: bileği bölgeye giren ve eli ürün alındığı sırada orada olan kişi."""
    if alinma_sn is None:
        return None, 'INCELEME', 'bölgede değişim var ama kalıcı değil'
    adaylar = {i: r for i, r in bilekler.items()
               if r['bas_sn'] <= alinma_sn + 0.3 and r['bit_sn'] >= alinma_sn - 1.0}
    if adaylar:
        i = max(adaylar, key=lambda k: (np.nan_to_num(adaylar[k]['max_aciklik']), adaylar[k]['kare_sayisi']))
        r = adaylar[i]
        return i, 'URUN ALINDI', (f"kişi {i} bileği {r['bas_sn']:.2f}–{r['bit_sn']:.2f} sn bölgede, "
                                  f"kol açıklığı {r['max_aciklik']:.2f}; ürün {alinma_sn:.2f} sn'de raftan ayrıldı")
    if temas is not None:
        return None, 'URUN ALINDI', (f"el teması {temas[0]:.2f}–{temas[1]:.2f} sn (görüntüden), "
                                     f"kişi iskeleti bulunamadı; inceleme önerilir")
    return None, 'INCELEME', 'ürün yok oldu ama el teması görülmedi (ışık/kamera hatası olabilir)'


def sha256(yol):
    h = hashlib.sha256()
    with open(yol, 'rb') as f:
        for p in iter(lambda: f.read(1 << 20), b''): h.update(p)
    return h.hexdigest()
